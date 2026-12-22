//! Asset and scene checks shared by export planning and publishing.
#![cfg(all(feature = "import-authoring", not(target_family = "wasm")))]

use engine_scene::{ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument};
use engine_sprite::project::export::{ExportIssue, ExportTarget, export_scene, preflight_export};
use glam::IVec2;
use serde_json::json;
use std::{fs, path::Path};

fn painted() -> SceneDocument {
    let mut doc = SceneDocument::new_template("Docks", 16);
    doc.layer_mut("Ground")
        .unwrap()
        .set_tile(IVec2::ZERO, 1)
        .unwrap();
    doc
}

fn own_tiles(root: &Path) -> SceneDocument {
    let mut doc = painted();
    let mut png = png::Encoder::new(fs::File::create(root.join("tiles.png")).unwrap(), 48, 32);
    png.set_color(png::ColorType::Rgba);
    png.write_header()
        .unwrap()
        .write_image_data(&[255; 48 * 32 * 4])
        .unwrap();
    doc.layer_mut("Ground").unwrap().tileset_rel_path = Some("tiles.png".into());
    doc
}

fn select_tiles(doc: &mut SceneDocument, layer: &str, tile: i32) {
    let id = doc.allocate_entity_id();
    let selection = json!({"target":"painted_map", "layer":layer, "tile_id":tile});
    doc.entities.insert(
        id,
        EntityRecord {
            id,
            prefab: None,
            components: [(engine_scene::material::TILE_FILTER.to_owned(), selection)].into(),
            extra: Default::default(),
        },
    );
}

#[test]
fn painted_filters_accept_all_and_every_cell_up_to_the_last_image_cell() {
    for tile in -1..=5 {
        let root = tempfile::tempdir().unwrap();
        let mut doc = own_tiles(root.path());
        select_tiles(&mut doc, "Ground", tile);
        let player = web_player();
        preflight_export(
            root.path(),
            Some(""),
            &doc,
            &ComponentRegistry::with_engine_defaults(),
            &PrefabRegistry::default(),
            ExportTarget::Web,
            Ok(player.path()),
        )
        .unwrap();
        assert!(!root.path().join("exports").exists());
    }
}

#[test]
fn painted_filter_refuses_the_first_cell_past_the_image() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = own_tiles(root.path());
    select_tiles(&mut doc, "Ground", 6);
    let issue = refused(root.path(), &doc, "export_tile_filter_out_of_range");
    assert_eq!(issue.got, "6");
    assert_eq!(issue.entity.as_deref(), Some("1"));
}

#[test]
fn painted_filter_refuses_missing_starter_and_undrawn_layers() {
    for (layer, reason) in [
        ("", "empty_layer"),
        ("  ", "empty_layer"),
        ("Unlisted", "unknown_layer"),
        ("Ground", "starter"),
        ("Collision", "not_drawn"),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut doc = painted();
        select_tiles(&mut doc, layer, 0);
        refused(root.path(), &doc, &format!("export_tile_filter_{reason}"));
    }
    for hidden in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut doc = own_tiles(root.path());
        let layer = doc.layer_mut("Ground").unwrap();
        if hidden {
            layer.visible = false;
        } else {
            layer.chunks.clear();
        }
        doc.layer_mut("Decor")
            .unwrap()
            .set_tile(IVec2::ZERO, 1)
            .unwrap();
        select_tiles(&mut doc, "Ground", -1);
        refused(root.path(), &doc, "export_tile_filter_not_drawn");
    }
}

#[test]
fn painted_filter_refuses_a_second_owner_even_on_a_different_layer() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = own_tiles(root.path());
    let decor = doc.layer_mut("Decor").unwrap();
    decor.tileset_rel_path = Some("tiles.png".into());
    decor.set_tile(IVec2::ZERO, 3).unwrap();
    select_tiles(&mut doc, "Ground", 0);
    select_tiles(&mut doc, "Decor", 2);
    let issue = refused(root.path(), &doc, "export_tile_filter_duplicate");
    assert_eq!(issue.entity.as_deref(), Some("2"));
    assert!(issue.message.contains("entity 1"));
}

fn web_player() -> tempfile::TempDir {
    let player = tempfile::tempdir().unwrap();
    for file in [
        "index.html",
        "authored_scene.js",
        "icon-192.png",
        "icon-512.png",
        "manifest.webmanifest",
    ] {
        fs::write(player.path().join(file), file).unwrap();
    }
    fs::write(
        player.path().join("authored_scene_bg.wasm"),
        b"\0asm\x01\0\0\0",
    )
    .unwrap();
    player
}

fn check(issue: &ExportIssue, code: &str) {
    assert_eq!(issue.code, code, "{issue:?}");
    for text in [
        &issue.path,
        &issue.message,
        &issue.hint,
        &issue.expected,
        &issue.got,
    ] {
        assert!(!text.trim().is_empty(), "{issue:?}");
    }
    if let Some(id) = &issue.entity {
        assert_eq!(&id.parse::<u64>().unwrap().to_string(), id);
        assert_eq!(issue.path, format!("scene/entities/{id}"));
    }
}

#[test]
fn interrupted_upgrades_block_export_and_play_identity_until_recovery() {
    use engine_upgrade::fs::{self as upgrade, Fault};

    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    let manifest = root.join("patina.project.json");
    fs::write(&manifest, r#"{"default_scene":"main.scene.json"}"#).unwrap();
    let doc = painted();
    fs::write(root.join("main.scene.json"), doc.to_json_pretty().unwrap()).unwrap();
    let registry = engine_scene::upgrade::project_registry().unwrap();
    let plan = upgrade::inspect(root, &registry).unwrap().plan;
    upgrade::apply_with_fault(
        root,
        &registry,
        &plan.plan_id,
        "test",
        Fault::StopAfterRenames(1),
    )
    .unwrap();
    let issue = refused(root, &doc, "upgrade.interrupted");
    let digest = || {
        engine_sprite::project::export::play_content_digest(
            root,
            Some(""),
            &doc,
            &ComponentRegistry::with_engine_defaults(),
            &PrefabRegistry::default(),
        )
    };
    assert_eq!(*digest().unwrap_err(), issue);
    let id = upgrade::inspect(root, &registry).unwrap().interrupted[0].id;
    upgrade::restore(root, id, "test").unwrap();
    digest().unwrap();
}

fn refused(root: &Path, doc: &SceneDocument, code: &str) -> ExportIssue {
    let player = web_player();
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::default();
    let plan = preflight_export(
        root,
        Some(""),
        doc,
        &registry,
        &prefabs,
        ExportTarget::Web,
        Ok(player.path()),
    );
    assert!(!root.join("exports").exists());
    assert!(!root.join(".patina-sprite.lock").exists());
    let published = export_scene(
        root,
        Some(""),
        doc,
        &registry,
        &prefabs,
        ExportTarget::Web,
        player.path(),
    );
    assert_eq!((plan.is_err(), published.is_err()), (true, true));
    let plan = plan.unwrap_err();
    let published = published.unwrap_err();
    check(&plan, code);
    assert_eq!(published, plan);
    assert!(!root.join("exports").exists());
    *plan
}

const BELL: &[u8] = include_bytes!("../../../testdata/timeline/audio/gate-bell.wav");
const TRACK: &str = "sounds/gate.wav";
const SIDECAR: &str = "sounds/gate.wav.meta.json";
const VALID_META: &[u8] = br#"{"volume_db":-3,"unknown":true,"version":99}"#;
const BAD_META: [&str; 2] = ["{", r#"{"loop_start_samples":"bad"}"#];

fn harbor_menu() -> SceneDocument {
    let mut doc = painted();
    let menu = include_str!("../../../testdata/accessibility/menu.json");
    doc.properties.insert(
        "accessible_menu".into(),
        serde_json::from_str(menu).unwrap(),
    );
    doc.properties
        .insert("menu_cue_sounds".into(), json!({"bell": TRACK}));
    doc
}

#[test]
fn menu_cue_sound_problems_and_play_recheck_the_sidecar() {
    use engine_scene::preview::MENU_SOUND_UNUSABLE;
    use engine_sprite::project_checks::{ImportChecks, asset_problems, menu_sound};

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let doc = harbor_menu();
    fs::create_dir(root.join("sounds")).unwrap();
    fs::write(root.join(TRACK), BELL).unwrap();
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::default();
    let mut checks = ImportChecks::default();
    let mut problems = || {
        let mut out = Vec::new();
        asset_problems(root, &doc, &registry, &prefabs, &mut checks, &mut out);
        out
    };
    assert!(menu_sound(root, TRACK).unwrap().loop_meta.is_none());
    assert!(problems().is_empty());
    for bad in BAD_META {
        fs::write(root.join(SIDECAR), bad).unwrap();
        let audio = menu_sound(root, TRACK);
        let issues = problems();
        assert_eq!((audio.is_err(), issues.len()), (true, 1));
        let reason = audio.unwrap_err();
        assert!(
            reason.contains(SIDECAR) && reason.contains("line 1 column"),
            "{reason}"
        );
        let problem = &issues[0];
        assert_eq!(problem.code, Some(MENU_SOUND_UNUSABLE));
        assert_eq!(problem.asset_ref.as_deref(), Some(TRACK));
        assert_eq!(
            problem.finding.as_ref().unwrap().path,
            "scene/properties/menu_cue_sounds/bell"
        );
        assert!(
            problem.message.contains("bell") && problem.message.contains(&reason),
            "{}",
            problem.message
        );

        fs::write(root.join(SIDECAR), VALID_META).unwrap();
        assert!(problems().is_empty());
        let meta = menu_sound(root, TRACK).unwrap().loop_meta.unwrap();
        assert_eq!(meta.version, 99);
        assert_eq!(meta.volume_db, Some(-3.0));
    }
}

#[test]
fn menu_cue_sound_and_sidecar_ship_without_an_emitter() {
    let doc = harbor_menu();
    check_sound_export(&doc, None);
    for bad in BAD_META {
        check_sound_export(&doc, Some(bad));
    }
}

#[test]
fn emitter_sound_sidecar_is_checked_and_copied_on_repair() {
    let mut doc = painted();
    let id = doc.allocate_entity_id();
    let emitter = engine_core::AudioEmitterConfig2d {
        sound: TRACK.into(),
        ..Default::default()
    };
    doc.entities.insert(
        id,
        EntityRecord {
            id,
            prefab: None,
            components: [("engine.audio_emitter_2d".into(), json!(emitter))].into(),
            extra: Default::default(),
        },
    );
    check_sound_export(&doc, None);
    for bad in BAD_META {
        check_sound_export(&doc, Some(bad));
    }
}

fn check_sound_export(doc: &SceneDocument, bad: Option<&str>) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let menu = doc.properties.contains_key("menu_cue_sounds");
    let player = web_player();
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::default();
    fs::create_dir(root.join("sounds")).unwrap();
    fs::write(root.join(TRACK), BELL).unwrap();
    if let Some(bad) = bad {
        fs::write(root.join(SIDECAR), bad).unwrap();
        let issue = refused(root, doc, "export_asset_invalid");
        if menu {
            assert_eq!(issue.path, "scene/properties/menu_cue_sounds/bell");
            assert!(issue.message.contains("bell"), "{issue}");
        } else {
            assert_eq!(issue.component.as_deref(), Some("engine.audio_emitter_2d"));
            assert!(issue.entity.is_some());
        }
        assert_eq!(issue.asset.as_deref(), Some(SIDECAR));
        for part in [SIDECAR, "line 1 column"] {
            assert!(issue.message.contains(part), "{issue}");
        }
        fs::write(root.join(SIDECAR), VALID_META).unwrap();
    }
    let target = ExportTarget::Web;
    let plan = preflight_export(
        root,
        Some("scenes"),
        doc,
        &registry,
        &prefabs,
        target,
        Ok(player.path()),
    )
    .unwrap();
    let receipt = export_scene(
        root,
        Some("scenes"),
        doc,
        &registry,
        &prefabs,
        target,
        player.path(),
    )
    .unwrap();
    let assets = root
        .join(receipt["directory"].as_str().unwrap())
        .join("assets");
    let payload: serde_json::Value =
        serde_json::from_slice(&fs::read(assets.join("scene.json")).unwrap()).unwrap();
    if menu {
        assert_eq!(
            payload["scene"]["properties"]["menu_cue_sounds"]["bell"],
            TRACK
        );
    }
    let files = &payload["manifest"]["files"];
    assert_eq!(files[TRACK], TRACK);
    assert_eq!(fs::read(assets.join(TRACK)).unwrap(), BELL);
    if bad.is_some() {
        assert_eq!(files[SIDECAR], SIDECAR);
        assert_eq!(fs::read(assets.join(SIDECAR)).unwrap(), VALID_META);
        assert_eq!(plan.asset_count, 3); // Starter atlas, sound and sidecar.
    } else {
        assert!(files.get(SIDECAR).is_none());
        assert!(!assets.join(SIDECAR).exists());
        assert_eq!(plan.asset_count, 2);
    }
}

#[test]
fn menu_cue_sound_refusals_name_the_cue_and_asset() {
    let doc = harbor_menu();
    let check_cue = |code, asset, recording: Option<&[u8]>| {
        // Each publication takes a project lock. Start each preflight with a fresh project.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join("sounds")).unwrap();
        if let Some(bytes) = recording {
            fs::write(root.join("sounds/gate.wav"), bytes).unwrap();
        }
        if asset == "sounds/gate.wav.meta.json" {
            fs::create_dir(root.join(asset)).unwrap();
        }
        let issue = refused(root, &doc, code);
        assert_eq!(issue.path, "scene/properties/menu_cue_sounds/bell");
        assert_eq!(issue.asset.as_deref(), Some(asset));
        assert!(issue.message.contains("bell"), "{issue}");
        assert!(issue.entity.is_none());
    };
    check_cue("export_asset_missing", "sounds/gate.wav", None);
    #[cfg(feature = "sound-loop")]
    check_cue(
        "export_menu_sound_invalid",
        "sounds/gate.wav",
        Some(b"not a WAV"),
    );
    check_cue(
        "export_asset_bad_path",
        "sounds/gate.wav.meta.json",
        Some(BELL),
    );
}

#[test]
fn unresolved_prefab_preserves_the_instance_id_beyond_json_integer_precision() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    doc.next_entity_id = u64::MAX - 1;
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            id,
            prefab: Some("prop.absent".into()),
            components: Default::default(),
            extra: Default::default(),
        },
    );
    let issue = refused(root.path(), &doc, "export_prefab_resolution");
    assert_eq!(issue.entity, Some(id.0.to_string()));
    assert!(issue.message.contains("prop.absent"));
}

#[test]
fn invalid_starter_grid_is_reported_before_publication() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    doc.tile_size = 24;
    let issue = refused(root.path(), &doc, "export_starter_tiles");
    assert!(issue.message.contains("24 px"));
    assert!(issue.entity.is_none());
}

#[test]
fn excessive_painted_span_refuses_planning_and_publication_before_writing() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    doc.layer_mut("Ground")
        .unwrap()
        .set_tile(IVec2::new(i32::MAX, 0), 1)
        .unwrap();
    let issue = refused(root.path(), &doc, "export_starter_tiles");
    assert!(issue.message.contains("1048576"));
    assert_eq!(issue.path, "scene/tile_layers");
}

#[test]
fn scene_payload_cap_counts_serialized_bytes() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    // The escaped tabs alone take 8 MiB of the JSON payload.
    doc.name = "\t".repeat(4 << 20);
    let issue = refused(root.path(), &doc, "export_scene_too_large");
    assert!(issue.entity.is_none());
}

#[test]
fn missing_project_is_not_created_by_either_operation() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("absent");
    let issue = refused(&root, &painted(), "export_project_unreadable");
    assert_eq!(issue.path, "project");
    assert!(!root.exists());
}

#[test]
fn player_scene_path_cannot_be_shadowed_by_a_project_asset() {
    let root = tempfile::tempdir().unwrap();
    let mut doc = painted();
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            id,
            prefab: None,
            components: [(
                "engine.particle_emitter_2d".into(),
                json!({"image":"scene.json"}),
            )]
            .into_iter()
            .collect(),
            extra: Default::default(),
        },
    );
    fs::write(root.path().join("scene.json"), b"project asset").unwrap();
    let issue = refused(root.path(), &doc, "export_path_reserved");
    assert_eq!(issue.asset.as_deref(), Some("scene.json"));
    assert_eq!(
        fs::read(root.path().join("scene.json")).unwrap(),
        b"project asset"
    );
}

#[test]
fn preflight_counts_the_player_in_the_total_without_reading_the_module() {
    let root = tempfile::tempdir().unwrap();
    let player = web_player();
    let doc = painted();
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::default();
    let plan = || {
        preflight_export(
            root.path(),
            Some(""),
            &doc,
            &registry,
            &prefabs,
            ExportTarget::Web,
            Ok(player.path()),
        )
    };
    let baseline = plan().unwrap();
    assert!(baseline.ready);
    let module = fs::OpenOptions::new()
        .write(true)
        .open(player.path().join("authored_scene_bg.wasm"))
        .unwrap();
    let cap = 768u64 << 20;
    let shell = baseline
        .estimated_bytes
        .checked_sub(module.metadata().unwrap().len())
        .unwrap();
    let at_limit = cap.checked_sub(shell).unwrap();
    module.set_len(at_limit).unwrap();
    assert_eq!(plan().unwrap().estimated_bytes, cap);
    module.set_len(at_limit.checked_add(1).unwrap()).unwrap();
    check(&plan().unwrap_err(), "export_too_large");
    assert!(!root.path().join("exports").exists());
}

/// A 3D scene is judged as one: a model file it draws must exist, and nothing 2D, nor that it
/// cannot be exported yet, is reported as a fault of the scene.
#[test]
fn a_3d_scene_reports_a_missing_model_and_no_2d_problem() {
    use engine_sprite::project_checks::{ImportChecks, ScenePlace, scene_problems};
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir(dir.path().join("models")).unwrap();
    fs::write(dir.path().join("models/here.glb"), b"glTF").unwrap();
    let mut doc = SceneDocument::new_3d("Yard");
    let mut missing = Vec::new();
    for (mesh, faulty) in [
        (json!({"source": "glb", "glb": "models/here.glb"}), false),
        (json!({"source": "glb", "glb": "models/gone.glb"}), true),
        // The path of the model a built-in shape replaced.
        (json!({"source": "box", "glb": "models/gone.glb"}), false),
    ] {
        let id = doc.allocate_entity_id();
        doc.entities.insert(
            id,
            EntityRecord {
                id,
                prefab: None,
                components: [("engine.mesh3d".to_owned(), mesh)].into(),
                extra: Default::default(),
            },
        );
        if faulty {
            missing.push((Some(id), Some("models/gone.glb".to_owned()), Some("glb")));
        }
    }
    let problems = scene_problems(
        ScenePlace {
            root: Some(dir.path()),
            folder: Some(""),
        },
        &doc,
        &ComponentRegistry::with_engine_defaults(),
        &PrefabRegistry::new(),
        &[&engine_scene::starter::StarterSceneValidator],
        &|_| None,
        &mut ImportChecks::default(),
    );
    let (models, others): (Vec<_>, Vec<_>) = problems
        .into_iter()
        .partition(|p| p.code == Some(engine_scene::preview::ASSET_MISSING));
    assert_eq!(
        models
            .into_iter()
            .map(|p| (p.entity, p.asset_ref, p.asset_kind))
            .collect::<Vec<_>>(),
        missing
    );
    // A build without the 3D components calls them unregistered; a build with 3D components
    // reports only the 3D camera/light readiness findings (and never a 2D problem).
    assert!(
        others.iter().all(|p| {
            p.message.contains("engine.mesh3d")
                || matches!(p.code, Some("no_active_camera" | "no_active_light"))
        }),
        "{others:?}"
    );
}
