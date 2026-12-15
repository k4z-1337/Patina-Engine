//! A scene with authored dynamic physics (`engine.rigid_body_2d` and the `engine.joint_2d`
//! hinge) that Studio's Play steps exports through the one export Studio's Export window and
//! MCP's `scene_export` share, with the player built with dynamics (hub #2977). A body or hinge
//! the solver would drop is refused before anything is written, in the words validation and
//! the solver report it with.
//!
//! The scene is testdata's crate yard (`testdata/dynamics/yard`): a fixed floor, two crates
//! (one turned) that fall onto it, a ball thrown left, and a bob hung by a hinge from a fixed
//! pin that swings it down. `testdata/dynamics/yard/digests.json` pins the solver's digest after
//! each second of steps, which Studio's Play, MCP's `debug_session` and the exported game's
//! `PATINA_DYNAMICS` lines (`tools/export_verify`) all match.
use super::destruction::stub_players;
use super::uncompilable_script::{export_error, mcp_problems, studio_problems};
use super::*;
use engine_scene::SceneDocument;
use engine_scene::preview::DYNAMICS_DROPPED;
use engine_sprite::project::export::{
    ExportTarget, export_scene, player_for_scene, preflight_export,
};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

const SCENE: &str = "yard.scene.json";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/dynamics/yard")
}

/// A copy of the crate yard in `root`, as Studio and MCP open it.
pub(super) fn yard(root: &Path) -> SceneDocument {
    let from = fixture();
    fs::create_dir_all(root.join("art")).unwrap();
    for e in fs::read_dir(from.join("art")).unwrap() {
        let e = e.unwrap();
        fs::copy(e.path(), root.join("art").join(e.file_name())).unwrap();
    }
    fs::copy(from.join(SCENE), root.join(SCENE)).unwrap();
    SceneDocument::load_from_path(&root.join(SCENE)).unwrap()
}

/// Every file under `dir` but the lock files a tool leaves, for checking that a refusal wrote
/// nothing.
fn tree(dir: &Path) -> Vec<String> {
    let mut files = super::destruction::tree(dir);
    files.retain(|f| !f.ends_with(".lock"));
    files
}

/// The pinned digests: `(steps, digest)`, each second of steps for ten seconds.
fn pinned() -> Vec<(u64, String)> {
    let v: Value =
        serde_json::from_slice(&fs::read(fixture().join("digests.json")).unwrap()).unwrap();
    v["digests"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, d)| (k.parse().unwrap(), d.as_str().unwrap().to_owned()))
        .collect::<std::collections::BTreeMap<u64, String>>()
        .into_iter()
        .collect()
}

/// Studio with `doc` open in the project at `root`, validated.
fn studio_at(root: &Path, doc: &SceneDocument) -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.doc = doc.clone();
    studio.files.project_root = Some(root.to_owned());
    studio.refresh_validation();
    studio
}

/// patina-mcp on the project at `root`, with its tests (`debug_session`) allowed.
fn mcp_at(root: &Path, env: &[(&'static str, PathBuf)]) -> Client {
    let mut cmd = command(root, SCENE, true);
    cmd.arg("--execute");
    for (k, v) in env {
        cmd.env(k, v);
    }
    Client::launch(cmd)
}

/// The reproduction: the yard plays in Studio, where its bob swings down on its hinge and its
/// crates fall, and exports from Studio and MCP alike with the player built with dynamics,
/// which carries neither the plain player nor destruction. Before hub #2977, export refused it
/// ("Scene entity 2 uses engine.rigid_body_2d, which needs a game-specific engine entry
/// point.").
#[test]
fn a_scene_with_bodies_and_a_hinge_plays_in_studio_and_exports_from_studio_and_mcp_alike() {
    let root = tempfile::tempdir().unwrap();
    let players = tempfile::tempdir().unwrap();
    let env = stub_players(players.path());
    let player = |name: &str| env.iter().find(|(k, _)| *k == name).unwrap().1.clone();
    let doc = yard(root.path());

    // Studio's Play steps the bodies: the bob swings down and the crates fall.
    let mut studio = studio_at(root.path(), &doc);
    assert_eq!(
        studio
            .problems
            .iter()
            .filter(|p| p.severity.as_str() == "error")
            .count(),
        0,
        "{:?}",
        studio.problems
    );
    studio.start_play().unwrap();
    studio.step_play(1.0 / 60.0, glam::Vec2::ZERO);
    let at = |s: &StudioState, id: &str| s.play_dynamics().unwrap().state(id).unwrap().position;
    let crate_a = at(&studio, "crate-a");
    let mut lowest = f32::MIN;
    for _ in 0..59 {
        studio.step_play(1.0 / 60.0, glam::Vec2::ZERO);
        // The hinge holds the bob 32 px from the pin as it swings.
        let bob = at(&studio, "bob");
        let reach = (bob[0] - 240.0).hypot(bob[1] - 40.0);
        assert!(
            (reach - 32.0).abs() < 1.0,
            "the hinge holds the bob: {reach}"
        );
        if bob[1] > lowest {
            lowest = bob[1];
        }
    }
    assert!(lowest > 70.0, "the bob swings down under the pin: {lowest}");
    assert!(at(&studio, "bob")[0] < 240.0, "and up the far side");
    assert!(
        at(&studio, "crate-a")[1] > crate_a[1] + 100.0,
        "the crate falls"
    );
    studio.stop_play();

    let mut c = mcp_at(root.path(), &env);
    // An agent finds that bodies and hinges export, and with which player.
    let found = c.call("docs_search", json!({"query":"dynamics player"}), true);
    for component in ["engine.rigid_body_2d", "engine.joint_2d"] {
        assert!(found.to_string().contains(component), "{found}");
    }
    let plan = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0","dry_run":true}),
        true,
    );
    assert_eq!(
        (plan["ready"].as_bool(), &plan["warnings"]),
        (Some(true), &json!([])),
        "{plan}"
    );
    let dynamics = player("PATINA_WEB_PLAYER_DYNAMICS");
    let shell: u64 = fs::read_dir(&dynamics)
        .unwrap()
        .map(|e| e.unwrap().metadata().unwrap().len())
        .sum();
    assert!(plan["estimated_bytes"].as_u64().unwrap() > shell, "{plan}");
    let mcp = c.call(
        "scene_export",
        json!({"target":"web","expected_revision":"0"}),
        true,
    );
    let files = mcp["files"].as_object().unwrap();
    assert!(
        files.contains_key("authored_scene_dynamics_bg.wasm"),
        "{mcp}"
    );
    assert!(files.contains_key("authored_scene_dynamics.js"));
    assert!(!files.contains_key("authored_scene_bg.wasm"));
    assert!(!files.contains_key("authored_scene_destruction_bg.wasm"));
    for art in ["floor", "crate", "ball", "bob", "pin"] {
        assert!(
            files.contains_key(&format!("assets/art/{art}.png")),
            "{art}"
        );
    }
    // The game carries the bodies and the hinge as authored.
    let dir = root.path().join(mcp["directory"].as_str().unwrap());
    let game: Value =
        serde_json::from_slice(&fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
    for (id, record) in &doc.entities {
        for name in ["engine.rigid_body_2d", "engine.joint_2d"] {
            assert_eq!(
                game["scene"]["entities"][id.0.to_string()]["components"].get(name),
                record.components.get(name),
                "{id:?} {name}"
            );
        }
    }

    // Studio's Export window picks the same player and makes the same game.
    assert_eq!(
        player_for_scene(&doc, &studio.registry, &studio.prefabs),
        "authored_scene_dynamics"
    );
    let receipt = export_scene(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        &dynamics,
    )
    .unwrap();
    assert_eq!(receipt, mcp, "Studio and MCP export the same game");
    let studio_plan = preflight_export(
        root.path(),
        Some(""),
        &doc,
        &studio.registry,
        &studio.prefabs,
        ExportTarget::Web,
        Ok(&dynamics),
    )
    .unwrap();
    let mut mcp_plan = plan.clone();
    mcp_plan.as_object_mut().unwrap().remove("dry_run");
    assert_eq!(serde_json::to_value(studio_plan).unwrap(), mcp_plan);

    // The desktop game alike.
    // A Linux game is built on Linux; elsewhere it is refused, plainly.
    let native = c.call(
        "scene_export",
        json!({"target":"linux","expected_revision":"0","dry_run":true}),
        cfg!(target_os = "linux"),
    );
    if !cfg!(target_os = "linux") {
        assert_eq!(native["code"], "unsupported_target", "{native}");
    }
    if cfg!(target_os = "linux") {
        assert_eq!(native["ready"], true, "{native}");
        let studio_native = preflight_export(
            root.path(),
            Some(""),
            &doc,
            &studio.registry,
            &studio.prefabs,
            ExportTarget::Linux,
            Ok(&player("PATINA_NATIVE_PLAYER_DYNAMICS")),
        )
        .unwrap();
        let mut mcp_native = native.clone();
        mcp_native.as_object_mut().unwrap().remove("dry_run");
        assert_eq!(serde_json::to_value(studio_native).unwrap(), mcp_native);
    }

    // The wrong player is refused, and changes nothing.
    let before = tree(root.path());
    let refuse = |doc: &SceneDocument, target: ExportTarget, with: &str| {
        export_scene(
            root.path(),
            Some(""),
            doc,
            &studio.registry,
            &studio.prefabs,
            target,
            &player(with),
        )
        .unwrap_err()
        .message
    };
    let e = refuse(&doc, ExportTarget::Web, "PATINA_WEB_PLAYER");
    assert_eq!(
        e,
        "This scene has 7 rigid bod(ies) or hinge joint(s), which only the player built with dynamics runs; export it with authored_scene_dynamics."
    );
    // The desktop player alike, where a Linux game can be built at all.
    let linux = |refusal: &str| {
        ExportTarget::Linux
            .unavailable_reason()
            .unwrap_or(refusal)
            .to_owned()
    };
    assert_eq!(
        refuse(&doc, ExportTarget::Linux, "PATINA_NATIVE_PLAYER"),
        linux(&e),
        "the desktop player alike"
    );
    assert_eq!(
        refuse(&doc, ExportTarget::Web, "PATINA_WEB_PLAYER_DESTRUCTION"),
        "This scene has no destructibles; export it with the authored_scene_dynamics player, which carries no destruction code."
    );
    // A scene without bodies or hinges never carries the solver.
    let mut plain = doc.clone();
    for record in plain.entities.values_mut() {
        record.components.remove("engine.rigid_body_2d");
        record.components.remove("engine.joint_2d");
    }
    assert_eq!(
        player_for_scene(&plain, &studio.registry, &studio.prefabs),
        "authored_scene"
    );
    assert_eq!(
        refuse(&plain, ExportTarget::Web, "PATINA_WEB_PLAYER_DYNAMICS"),
        "This scene has no rigid bodies or hinge joints; export it with the authored_scene player, which carries no physics solver."
    );
    assert_eq!(
        refuse(&plain, ExportTarget::Linux, "PATINA_NATIVE_PLAYER_DYNAMICS"),
        linux(
            "This scene has no rigid bodies or hinge joints; export it with the authored_scene player, which carries no physics solver."
        )
    );
    assert_eq!(tree(root.path()), before, "refusals write nothing");
}

/// Studio's Play and MCP's `debug_session` at 60 Hz step the yard alike, one solver step per
/// fixed tick, to the digests testdata pins, which the exported game's `PATINA_DYNAMICS` lines
/// are checked against too (`tools/export_verify`).
#[test]
fn studio_play_and_mcp_debug_session_step_the_yard_to_the_pinned_digests() {
    let root = tempfile::tempdir().unwrap();
    let doc = yard(root.path());
    let pins = pinned();
    assert_eq!(pins.len(), 10);

    let mut studio = studio_at(root.path(), &doc);
    studio.start_play().unwrap();
    let mut c = mcp_at(root.path(), &[]);
    c.call("debug_session", json!({"op":"start","hz":60}), true);
    let mut steps = 0;
    let mut got = Vec::new();
    for (at, _) in &pins {
        while steps < *at {
            studio.step_play(1.0 / 60.0, glam::Vec2::ZERO);
            steps += 1;
        }
        let sim = studio.play_dynamics().unwrap();
        assert_eq!(sim.tick, *at, "one solver step per Play tick");
        let mcp = c.call(
            "debug_session",
            json!({"op":"step","ticks": at - pins.iter().take_while(|(s, _)| s < at).last().map_or(0, |p| p.0)}),
            true,
        );
        assert_eq!(
            mcp["dynamics"],
            json!({"steps": at.to_string(), "bodies": 6, "digest": format!("{:016x}", sim.digest())}),
            "Studio's Play and MCP's debug_session after {at} steps"
        );
        got.push((*at, format!("{:#018x}", sim.digest())));
    }
    assert_eq!(got, pins, "the pinned digests");
    let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
    assert_eq!(inspect["dynamics_issues"], json!([]), "{inspect}");
    assert_eq!(inspect["dynamics"]["digest"], pins[9].1[2..], "{inspect}");
}

/// What the solver would drop is refused before anything is written, with the same words in
/// MCP's `scene_validate`, Studio's Problems list, preflight (MCP's dry run, Studio's Export
/// window) and export, which are the solver's own words in MCP's `debug_session`.
#[test]
fn a_body_or_hinge_the_solver_would_drop_is_refused_in_its_words_everywhere() {
    let players = tempfile::tempdir().unwrap();
    let env = stub_players(players.path());
    let web = env
        .iter()
        .find(|(k, _)| *k == "PATINA_WEB_PLAYER_DYNAMICS")
        .unwrap()
        .1
        .clone();
    fn body(doc: &mut SceneDocument, id: u64) -> &mut Value {
        doc.entities
            .get_mut(&engine_scene::SceneEntityId(id))
            .unwrap()
            .components
            .get_mut("engine.rigid_body_2d")
            .unwrap()
    }
    fn swing(doc: &mut SceneDocument) -> &mut Value {
        doc.entities
            .get_mut(&engine_scene::SceneEntityId(8))
            .unwrap()
            .components
            .get_mut("engine.joint_2d")
            .unwrap()
    }
    // (name, edit, the export refusal, the findings (entity, code, path) validation reports,
    // the solver's issues).
    type Edit = Box<dyn Fn(&mut SceneDocument)>;
    type Found = Vec<(u64, &'static str, &'static str)>;
    type Case = (&'static str, Edit, &'static str, Found, Vec<&'static str>);
    let cases: Vec<Case> = vec![
        (
            "duplicate body",
            Box::new(|d| body(d, 4)["settings"]["id"] = json!("crate-a")),
            "Scene entity 3 component engine.rigid_body_2d: duplicate body ID crate-a (dynamics.duplicate_body at scene/entities/3/components/engine.rigid_body_2d/settings/id, expected a body ID no other rigid body in the scene uses, got crate-a). Give each rigid body its own ID: Play drops every body that shares one.",
            vec![
                (
                    3,
                    "dynamics.duplicate_body",
                    "scene/entities/3/components/engine.rigid_body_2d/settings/id",
                ),
                (
                    4,
                    "dynamics.duplicate_body",
                    "scene/entities/4/components/engine.rigid_body_2d/settings/id",
                ),
            ],
            vec!["duplicate body ID crate-a"],
        ),
        (
            "duplicate joint",
            Box::new(|d| {
                let joint = d.entities[&engine_scene::SceneEntityId(8)].clone();
                let id = d.allocate_entity_id();
                let mut copy = joint;
                copy.id = id;
                d.entities.insert(id, copy);
            }),
            "Scene entity 8 component engine.joint_2d: duplicate joint swing (dynamics.duplicate_joint at scene/entities/8/components/engine.joint_2d/settings/id, expected a joint ID no other hinge joint in the scene uses, got swing). Give each hinge joint its own ID: Play drops every joint that shares one.",
            vec![
                (
                    8,
                    "dynamics.duplicate_joint",
                    "scene/entities/8/components/engine.joint_2d/settings/id",
                ),
                (
                    9,
                    "dynamics.duplicate_joint",
                    "scene/entities/9/components/engine.joint_2d/settings/id",
                ),
            ],
            vec!["duplicate joint swing"],
        ),
        (
            "missing endpoint",
            Box::new(|d| swing(d)["settings"]["second"] = json!("nobody")),
            "Scene entity 8 component engine.joint_2d: swing: missing second joint endpoint (dynamics.missing_endpoint at scene/entities/8/components/engine.joint_2d/settings/second, expected the ID of a rigid body standing in this scene, got nobody). Name a rigid body that has a position and an ID of its own: Play attaches no hinge to any other.",
            vec![(
                8,
                "dynamics.missing_endpoint",
                "scene/entities/8/components/engine.joint_2d/settings/second",
            )],
            vec!["swing: missing second joint endpoint"],
        ),
        (
            "no transform",
            Box::new(|d| {
                d.entities
                    .get_mut(&engine_scene::SceneEntityId(7))
                    .unwrap()
                    .components
                    .remove("engine.transform");
            }),
            "Scene entity 7 component engine.rigid_body_2d: physics body bob has no transform (dynamics.no_transform at scene/entities/7/components/engine.transform, expected an engine.transform, got none). Give it a position: Play skips a body with none.",
            vec![
                (
                    7,
                    "dynamics.no_transform",
                    "scene/entities/7/components/engine.transform",
                ),
                (
                    8,
                    "dynamics.missing_endpoint",
                    "scene/entities/8/components/engine.joint_2d/settings/second",
                ),
            ],
            vec![
                "physics body bob has no transform",
                "swing: missing second joint endpoint",
            ],
        ),
    ];
    for (name, edit, refusal, findings, issues) in cases {
        let root = tempfile::tempdir().unwrap();
        let mut doc = yard(root.path());
        edit(&mut doc);
        doc.save_to_path(&root.path().join(SCENE)).unwrap();
        let studio = studio_at(root.path(), &doc);
        let mut c = mcp_at(root.path(), &env);

        // Validation: the same problems in Studio and MCP, each in the refusal's words.
        let dropped = |problems: Vec<Value>| -> Vec<Value> {
            problems
                .into_iter()
                .filter(|p| p["code"] == DYNAMICS_DROPPED)
                .collect()
        };
        let mcp = dropped(mcp_problems(&mut c));
        assert_eq!(mcp, dropped(studio_problems(&studio)), "{name}");
        let got: Vec<(u64, &str, &str)> = mcp
            .iter()
            .map(|p| {
                (
                    p["entity"].as_str().unwrap().parse().unwrap(),
                    p["finding"]["code"].as_str().unwrap(),
                    p["finding"]["path"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(got, findings, "{name}");
        assert_eq!(mcp[0]["severity"], "error", "{name}");
        let tail = refusal.split_once(": ").unwrap().1;
        assert!(
            mcp[0]["message"].as_str().unwrap().ends_with(tail),
            "{name}: {}",
            mcp[0]["message"]
        );

        // Preflight and export refuse with the first, writing nothing.
        let before = tree(root.path());
        assert_eq!(export_error(&mut c).as_deref(), Some(refusal), "{name}");
        let err = c.call(
            "scene_export",
            json!({"target":"web","expected_revision":"0"}),
            false,
        );
        assert_eq!(err["message"], refusal, "{name}");
        assert_eq!(
            preflight_export(
                root.path(),
                Some(""),
                &doc,
                &studio.registry,
                &studio.prefabs,
                ExportTarget::Web,
                Ok(&web),
            )
            .unwrap_err()
            .message,
            refusal,
            "{name}"
        );
        assert_eq!(
            export_scene(
                root.path(),
                Some(""),
                &doc,
                &studio.registry,
                &studio.prefabs,
                ExportTarget::Web,
                &web,
            )
            .unwrap_err()
            .message,
            refusal,
            "{name}"
        );
        assert_eq!(tree(root.path()), before, "{name}: refusals write nothing");

        // The solver Play and debug_session step drops the same, in the same words.
        c.call("debug_session", json!({"op":"start","hz":60}), true);
        c.call("debug_session", json!({"op":"step","ticks":1}), true);
        let inspect = c.call("debug_session", json!({"op":"inspect"}), true);
        let reported: Vec<&str> = inspect["dynamics_issues"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i.as_str().unwrap())
            .collect();
        for issue in issues {
            assert!(reported.contains(&issue), "{name}: {issue} in {reported:?}");
        }
    }
}

/// Settings the component's own judgement refuses come first, in its words, as for every
/// component export carries; the hinge to the refused body is then reported by validation.
#[test]
fn invalid_body_settings_are_refused_in_the_components_words_first() {
    let players = tempfile::tempdir().unwrap();
    let env = stub_players(players.path());
    let root = tempfile::tempdir().unwrap();
    let mut doc = yard(root.path());
    doc.entities
        .get_mut(&engine_scene::SceneEntityId(7))
        .unwrap()
        .components
        .get_mut("engine.rigid_body_2d")
        .unwrap()["settings"]["collider"]["shape"]["half"] = json!([-1.0, 6.0]);
    doc.save_to_path(&root.path().join(SCENE)).unwrap();
    let studio = studio_at(root.path(), &doc);
    let mut c = mcp_at(root.path(), &env);
    let e = export_error(&mut c).unwrap();
    assert!(
        e.starts_with("Scene entity 7 component engine.rigid_body_2d: "),
        "{e}"
    );
    assert!(e.contains("bob"), "{e}");
    let problems = mcp_problems(&mut c);
    assert_eq!(problems, studio_problems(&studio));
    let detail = e.split_once(": ").unwrap().1;
    assert!(
        problems
            .iter()
            .any(|p| p["entity"] == "7" && p["message"].as_str().unwrap().contains(detail)),
        "{problems:?}"
    );
    assert!(
        problems.iter().any(|p| p["code"] == DYNAMICS_DROPPED
            && p["finding"]["code"] == "dynamics.missing_endpoint"),
        "{problems:?}"
    );
}
