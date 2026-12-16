//! ADR-0014 Scenario A, end to end: Studio hosts its open map and a real
//! `patina-mcp --stdio --write` agent shares it. Each sees the other's edits at once in one
//! document and one history; a stale edit is refused naming who changed what and where; each
//! undoes the other's entries by ID; Studio's Ctrl+Z takes back only its own, asking first
//! when an agent's entry builds on it; and a save by either is the other's save.
use super::studio_hosts::{MAIN, agent, pump_while, revision, studio_sharing_meadowbrook, xy};
use engine_scene::SceneEntityId;
use serde_json::{Value, json};
use std::process::Stdio;

const XY: &str = "/entities/2/components/engine.transform/xy";

fn set_xy(expected: &Value, to: [f64; 2], dry_run: bool) -> Value {
    json!({"expected_revision": expected, "label": "Move Rowan", "dry_run": dry_run,
        "edits": [{"op": "component.set", "entity": "2", "component": "engine.transform",
            "field": "xy", "value": to}]})
}

/// The person drags Rowan to `to` in one gesture, and lets go.
fn drag(studio: &mut engine_editor::StudioState, to: [f32; 2]) -> u64 {
    let g = studio.start_gesture();
    studio
        .move_entity_to(SceneEntityId(2), glam::Vec2::from(to), Some(g))
        .unwrap();
    studio.undo.end_gesture(g);
    studio.undo.entries().last().unwrap().id
}

fn listed(v: &Value) -> Vec<(String, Option<String>)> {
    v["listed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e["entry"].as_str().unwrap().to_owned(),
                e["actor"].as_str().map(str::to_owned),
            )
        })
        .collect()
}

#[test]
fn scenario_a_a_person_and_an_agent_share_one_map() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();

    // 1. One revision, and each sees who shares the map.
    let (c, (info, r0)) = agent(&mut studio, c, |c| {
        (c.call("session_info", json!({}), true), revision(c))
    });
    let me = info["actor"].as_str().unwrap().to_owned();
    assert!(me.starts_with("stdio:"), "{info}");
    assert_eq!(r0, studio.undo.revision().to_string());
    assert_eq!(info["hosted_by"], "studio");
    let actors: Vec<&str> = info["session"]["actors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["actor"].as_str().unwrap())
        .collect();
    assert_eq!(actors, ["studio", me.as_str()]);

    // 2. The person drags Rowan.
    let h1 = drag(&mut studio, [96.0, 96.0]);
    let r1 = studio.undo.revision();
    assert_eq!(
        studio.undo.entries().last().unwrap().actor,
        Some(engine_scene::actor::STUDIO)
    );
    let dragged = xy(&studio, 2);

    // 3. The agent's edit planned at R0 is refused: who, which entry, where. Nothing changes.
    let before = (
        studio.doc.clone(),
        studio.undo.revision(),
        studio.undo.undo_len(),
    );
    let (c, refused) = agent(&mut studio, c, |c| {
        c.call(
            "transaction_apply",
            set_xy(&r0, [200.0, 200.0], false),
            false,
        )
    });
    assert_eq!(refused["code"], "revision_conflict", "{refused}");
    assert_eq!(refused["path"], "expected_revision");
    assert_eq!(refused["document"], MAIN);
    assert_eq!(refused["expected"], r0);
    assert_eq!(refused["actual"], r1.to_string());
    assert_eq!(
        refused["by"],
        json!({"actor": "studio", "entry": h1.to_string(), "change": "edit"})
    );
    assert!(refused["hint"].as_str().is_some_and(|h| !h.is_empty()));
    assert_eq!(refused["conflict_path"], XY);
    assert_eq!(
        (
            studio.doc.clone(),
            studio.undo.revision(),
            studio.undo.undo_len()
        ),
        before
    );

    // 4. A dry run at R1 changes nothing; the edit lands in Studio's map at once, the agent's.
    let r1 = json!(r1.to_string());
    let (c, (dry, applied)) = agent(&mut studio, c, |c| {
        (
            c.call("transaction_apply", set_xy(&r1, [200.0, 200.0], true), true),
            c.call(
                "transaction_apply",
                set_xy(&r1, [200.0, 200.0], false),
                true,
            ),
        )
    });
    assert_eq!(dry["revision"], r1, "{dry}");
    let h2 = studio.undo.entries().last().unwrap().id;
    assert_eq!(applied["revision"], studio.undo.revision().to_string());
    assert_eq!(
        studio.undo.entries().last().unwrap().actor,
        Some(me.as_str())
    );
    assert_eq!(xy(&studio, 2), json!([200.0, 200.0]));

    // 5. The person undoes the agent's entry by ID from the Undo History panel.
    studio.request_map_history_step(h2, true);
    assert!(studio.history_prompt.is_none());
    assert_eq!(xy(&studio, 2), dragged);
    let undone = studio.undo.log().next_back().unwrap();
    assert_eq!(
        (undone.kind, undone.entry, undone.actor.as_deref()),
        (engine_scene::ChangeKind::Undo, h2, Some("studio"))
    );

    // 6. The agent undoes the person's entry by ID: a change, not a new entry.
    let entries = studio.undo.undo_len();
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call(
            "undo",
            json!({"expected_revision": expected, "entry": h1.to_string()}),
            true,
        )
    });
    assert_eq!(studio.undo.undo_len(), entries - 1);
    assert_ne!(xy(&studio, 2), dragged);
    let undone = studio.undo.log().next_back().unwrap();
    assert_eq!(
        (undone.kind, undone.entry, undone.actor.as_deref()),
        (engine_scene::ChangeKind::Undo, h1, Some(me.as_str()))
    );

    // The person drags again: a new entry of the person's. The agent moves Rowan on top of
    // it. Ctrl+Z skips the agent's newer entry, finds the person's, and asks first, since the
    // agent's builds on it; confirmed, both go as one change.
    let h3 = drag(&mut studio, [160.0, 32.0]);
    assert_ne!(h3, h2);
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call(
            "transaction_apply",
            set_xy(&expected, [8.0, 8.0], false),
            true,
        )
    });
    let h4 = studio.undo.entries().last().unwrap().id;
    let (revision_before, entries_before) = (studio.undo.revision(), studio.undo.undo_len());
    studio.undo().unwrap();
    let prompt = studio.history_prompt.as_ref().unwrap();
    assert_eq!(prompt.entry, h3, "Ctrl+Z skips the agent's newest entry");
    assert_eq!(prompt.with.iter().map(|e| e.id).collect::<Vec<_>>(), [h4]);
    assert_eq!(studio.undo.revision(), revision_before, "nothing yet");
    studio.confirm_history_prompt();
    assert_eq!(studio.undo.revision(), revision_before + 1, "one change");
    assert_eq!(studio.undo.undo_len(), entries_before - 2);

    // 7. The agent reads the one history: entries, what can be redone, and every change by
    // whom.
    let (c, history) = agent(&mut studio, c, |c| c.call("history_list", json!({}), true));
    let redo = listed(&history["redo_entries"]);
    for (id, actor) in [(h3, "studio"), (h4, me.as_str())] {
        assert!(
            redo.contains(&(id.to_string(), Some(actor.to_owned()))),
            "{history}"
        );
    }
    let changes: Vec<(String, String, String)> = history["changes"]["listed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                c["change"].as_str().unwrap().to_owned(),
                c["entry"].as_str().unwrap().to_owned(),
                c["actor"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let tail = &changes[changes.len() - 6..];
    assert_eq!(
        tail,
        [
            ("edit", h2, me.as_str()),
            ("undo", h2, "studio"),
            ("undo", h1, me.as_str()),
            ("edit", h3, "studio"),
            ("edit", h4, me.as_str()),
            ("undo", h3, "studio"),
        ]
        .map(|(k, e, a)| (k.to_owned(), e.to_string(), a.to_owned())),
        "{history}"
    );

    // 8. The agent's save is Studio's save: the bytes are Studio's map. Studio saves after it
    // without a conflict, and the agent again without an external change.
    let (c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), true)
    });
    assert_eq!(
        std::fs::read_to_string(root.join(MAIN)).unwrap(),
        studio.doc.to_json_pretty().unwrap()
    );
    assert!(!studio.undo.is_dirty());
    studio.save_scene().unwrap();
    let (mut c, _) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call("scene_save", json!({"expected_revision": expected}), true)
    });

    // A revision is a decimal string end to end, past what a JSON number holds exactly.
    let huge = (u64::MAX - 1).to_string();
    let far = pump_while(&mut studio, || {
        c.call(
            "transaction_apply",
            set_xy(&json!(huge), [1.0, 1.0], false),
            false,
        )
    });
    assert_eq!(far["code"], "revision_conflict", "{far}");
    assert_eq!(far["expected"], huge);

    // Another writer cannot take the project while Studio shares it.
    let held = std::process::Command::new(env!("CARGO_BIN_EXE_patina-mcp"))
        .args(["--host", "--write", "--scene", MAIN, "--project"])
        .arg(&root)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!held.status.success());

    // The person stops sharing: the agent is told the session has gone.
    studio.stop_sharing();
    let gone = c.rpc(
        "tools/call",
        json!({"name": "session_info", "arguments": {}}),
    );
    assert_eq!(gone["error"]["data"]["code"], "session_host_gone", "{gone}");
}

#[test]
fn document_open_refuses_busy_or_dirty_studio_without_changing_either_map() {
    const NORTH: &str = "scenes/north.scene.json";
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let files = || [MAIN, NORTH].map(|p| std::fs::read(root.join(p)).unwrap());
    let disk = files();
    let before = studio.undo.revision();
    let open = |c: &mut super::Client, code: &str| {
        let expected = revision(c);
        let out = c.call(
            "project_file_edit",
            json!({"op":"open","path":NORTH,"expected_revision":expected,"dry_run":false}),
            false,
        );
        assert_eq!(out["code"], code, "{out}");
        assert_eq!(revision(c), expected);
        assert_eq!(c.call("session_info", json!({}), true)["scene"], MAIN);
    };
    let g = studio.start_gesture();
    let (c, ()) = agent(&mut studio, c, |c| open(c, "document_busy"));
    studio.undo.end_gesture(g);
    studio.start_play().unwrap();
    let (c, ()) = agent(&mut studio, c, |c| open(c, "document_busy"));
    assert!(studio.pie.is_some());
    studio.stop_play();
    let (c, ()) = agent(&mut studio, c, |c| {
        let held = c.call(
            "session_lease",
            json!({"op":"acquire","dry_run":false}),
            true,
        );
        open(c, "lease_held");
        c.call(
            "session_lease",
            json!({"op":"release","lease_id":held["lease"]["lease_id"],
            "dry_run":false}),
            true,
        );
    });
    assert_eq!(studio.undo.revision(), before);
    assert_eq!(files(), disk);
    drag(&mut studio, [96.0, 96.0]);
    let dirty = studio.doc.clone();
    let (c, ()) = agent(&mut studio, c, |c| open(c, "document_dirty"));
    assert_eq!(studio.doc, dirty);
    assert_eq!(files(), disk);
    studio.undo().unwrap();
    // A refusal must not replace North's remembered baseline with the external edit.
    let mut external = studio.doc.clone();
    external.name = "Changed outside Studio".to_owned();
    external.save_to_path(&root.join(NORTH)).unwrap();
    let changed = files();
    assert_ne!(changed, disk);
    let (c, ()) = agent(&mut studio, c, |c| {
        open(c, "external_change");
        open(c, "external_change");
    });
    assert_eq!(files(), changed);
    assert_eq!(studio.sharing_status().unwrap().map, MAIN);
    std::fs::write(root.join(NORTH), &disk[1]).unwrap();
    let (_c, opened) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        c.call(
            "project_file_edit",
            json!({"op":"open","path":NORTH,
            "expected_revision":expected,"dry_run":false}),
            true,
        )
    });
    assert_eq!(opened["scene"], NORTH);
    assert_eq!(files(), disk);
}

#[test]
fn document_open_refuses_another_attached_bridge_even_if_it_only_reads() {
    let (_p, s, root, mut studio, c) = studio_sharing_meadowbrook();
    let mut cmd = super::command(&root, MAIN, false);
    cmd.env(engine_session::SESSION_DIR_ENV, s.path().join("s"));
    let reader = pump_while(&mut studio, || super::Client::launch_as(cmd, "observer"));
    let (_c, ()) = agent(&mut studio, c, |c| {
        let expected = revision(c);
        let out = c.call(
            "project_file_edit",
            json!({"op":"open","path":"scenes/north.scene.json",
            "expected_revision":expected,"dry_run":false}),
            false,
        );
        assert_eq!(out["code"], "document_busy", "{out}");
        assert_eq!(revision(c), expected);
    });
    let (_reader, info) = agent(&mut studio, reader, |c| {
        c.call("session_info", json!({}), true)
    });
    assert_eq!(info["scene"], MAIN);
    assert_eq!(studio.sharing_status().unwrap().map, MAIN);
}

#[test]
fn hosted_viewport_respects_live_gestures_and_the_writers_map_lease() {
    use engine_editor::{CommandAction, GridProjection};
    let (_p, sessions, root, mut studio, owner) = studio_sharing_meadowbrook();
    let mut cmd = super::command(&root, MAIN, true);
    cmd.env(engine_session::SESSION_DIR_ENV, sessions.path().join("s"));
    let other = pump_while(&mut studio, || super::Client::launch_as(cmd, "second"));
    let disk = std::fs::read(root.join(MAIN)).unwrap();
    let doc = studio.doc.clone();
    let initial = studio.undo.revision();
    let set = |dry_run| {
        json!({
            "expected_revision":initial.to_string(),"expected_view_revision":"0","dry_run":dry_run,
            "ops":[{"op":"viewport.set_projection","projection":"isometric_2_to_1"}]
        })
    };
    let gesture = studio.start_gesture();
    let (owner, flat) = agent(&mut studio, owner, |c| {
        let flat = c.call("viewport", json!({}), true);
        assert_eq!(flat["scene"], MAIN);
        assert!(!flat["display"].is_null());
        assert_eq!(
            c.call("viewport", set(true), true)["projection"],
            "isometric_2_to_1"
        );
        assert_eq!(
            c.call("viewport", set(false), false)["code"],
            "document_busy"
        );
        assert_eq!(c.call("viewport", json!({}), true), flat);
        flat
    });
    assert!(studio.undo.has_live_gesture());
    studio.undo.end_gesture(gesture);
    let acquire = json!({"op":"acquire","dry_run":false});
    let (owner, lease) = agent(&mut studio, owner, |c| {
        c.call("session_lease", acquire.clone(), true)["lease"].clone()
    });
    studio.execute_command_action(CommandAction::ToggleProjection);
    assert!(
        studio
            .last_error_banner
            .as_deref()
            .unwrap()
            .contains(lease["holder"].as_str().unwrap())
    );
    assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
    let (other, ()) = agent(&mut studio, other, |c| {
        assert_eq!(
            c.call("viewport", set(true), true)["projection"],
            "isometric_2_to_1"
        );
        let refused = c.call("viewport", set(false), false);
        assert_eq!(refused["code"], "lease_held");
        assert_eq!(refused["lease_id"], lease["lease_id"]);
        assert_eq!(c.call("viewport", json!({}), true), flat);
    });
    let (_owner, ()) = agent(&mut studio, owner, |c| {
        c.call(
            "session_lease",
            json!({"op":"release","lease_id":lease["lease_id"],"dry_run":false}),
            true,
        );
    });
    let (other, ()) = agent(&mut studio, other, |c| {
        c.call("session_lease", acquire, true);
        let changed = c.call("viewport", set(false), true);
        assert_eq!(changed["view_revision"], "1");
        assert_eq!(changed["audit"][0]["actor"], "stdio:second");
    });
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    drop(other);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !studio.lease_info().is_null() {
        assert!(
            std::time::Instant::now() < deadline,
            "lease survived disconnect"
        );
        studio.pump_shared_session();
        std::thread::yield_now();
    }
    studio.set_projection(GridProjection::Orthogonal).unwrap();
    assert_eq!(studio.view_revision(), 2);
    assert_eq!(studio.undo.revision(), initial);
    assert!(!studio.undo.is_dirty());
    assert_eq!(studio.doc, doc);
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), disk);
}

#[test]
fn hosted_map_lease_protects_active_and_parked_studio_edits() {
    use engine_editor::state::CommandAction;
    const NORTH: &str = "scenes/north.scene.json";
    const GUIDE: &str = "behaviors/guide.pscript";
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let files = || [MAIN, NORTH, GUIDE].map(|p| std::fs::read(root.join(p)).unwrap());
    let disk = files();
    let first = drag(&mut studio, [96.0, 96.0]);
    drag(&mut studio, [64.0, 64.0]);
    studio.undo().unwrap();
    let before = studio.doc.clone();
    let revision = studio.undo.revision();
    let recovery = before.write_autosave(&root.join(MAIN)).unwrap();
    let sidecar = std::fs::read(&recovery).unwrap();
    // A gesture already in progress must check the lease on every update.
    let g = studio.start_gesture();
    let (c, lease) = agent(&mut studio, c, |c| {
        c.call(
            "session_lease",
            json!({"op":"acquire","dry_run":false}),
            true,
        )["lease"]
            .clone()
    });
    assert_eq!(lease["path"], MAIN);
    assert_eq!(lease["mine"], true);
    let holder = lease["holder"].as_str().unwrap();
    let person = studio.lease_info();
    assert_eq!(person["mine"], false);
    for key in ["path", "lease_id", "holder"] {
        assert_eq!(person[key], lease[key]);
    }
    assert!(
        studio
            .move_entity_to(SceneEntityId(2), glam::Vec2::splat(48.0), Some(g))
            .is_err()
    );
    studio.undo.end_gesture(g);
    for action in [
        CommandAction::Undo,
        CommandAction::Redo,
        CommandAction::SaveScene,
    ] {
        studio.last_error_banner = None;
        studio.execute_command_action(action);
        assert!(
            studio
                .last_error_banner
                .as_deref()
                .unwrap()
                .contains(holder)
        );
    }
    studio.request_map_history_step(first, true);
    assert!(
        studio
            .last_error_banner
            .as_deref()
            .unwrap()
            .contains(holder)
    );
    assert!(studio.save_scene().is_err());
    let copy = root.join("scenes/copy.scene.json");
    assert!(studio.save_scene_to(&copy).is_err());
    assert!(!copy.exists());
    assert!(studio.open_scene_from(&root.join(MAIN)).is_err());
    studio.request_recover_autosave().unwrap();
    assert!(studio.confirm_save_and_continue().is_err());
    assert!(studio.confirm_discard_and_continue().is_err());
    studio.cancel_modal();
    assert_eq!(std::fs::read(&recovery).unwrap(), sidecar);
    assert_eq!(studio.doc, before);

    // The other tab is editable, but Save All must refuse before saving either.
    studio.open_project_file(NORTH);
    drag(&mut studio, [32.0, 32.0]);
    studio.execute_command_action(CommandAction::SaveAll);
    assert!(
        studio
            .last_error_banner
            .as_deref()
            .unwrap()
            .contains(holder)
    );
    assert!(studio.is_project_path_dirty(NORTH));
    let tab = studio
        .files
        .open_tabs
        .iter()
        .position(|t| t.canonical_path() == MAIN)
        .unwrap();
    assert!(studio.confirm_save_and_close_tab(tab).is_err());
    studio.force_discard_and_close_tab(tab);
    assert_eq!(studio.files.open_tabs[tab].canonical_path(), MAIN);
    assert!(studio.is_project_path_dirty(MAIN));
    assert!(studio.rename_project_file(GUIDE, "mentor").is_err());
    assert!(studio.rename_project_file(MAIN, "village").is_err());
    assert!(studio.files.file_undo_stack.is_empty());
    assert_eq!(files(), disk);
    studio.open_project_file(MAIN);
    assert_eq!(studio.doc, before);
    assert_eq!(studio.undo.revision(), revision);
    assert_eq!((studio.undo.undo_len(), studio.undo.redo_len()), (1, 1));
    assert!(studio.undo.is_dirty());
    let (_c, _) = agent(&mut studio, c, |c| {
        c.call(
            "session_lease",
            json!({"op":"release","lease_id":lease["lease_id"],"dry_run":false}),
            true,
        )
    });
    studio.redo().unwrap();
    assert_eq!(xy(&studio, 2), json!([64.0, 64.0]));
}

#[test]
fn hosted_map_lease_release_cannot_make_a_clean_shared_map_trashable() {
    const NORTH: &str = "scenes/north.scene.json";
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let bytes = std::fs::read(root.join(MAIN)).unwrap();
    let rev = studio.undo.revision().to_string();
    studio.open_project_file(NORTH);
    assert!(studio.scene_path.ends_with(NORTH));
    assert!(!studio.is_project_path_dirty(MAIN));
    let (mut c, held) = agent(&mut studio, c, |c| {
        c.call(
            "session_lease",
            json!({"op":"acquire","dry_run":false}),
            true,
        )["lease"]
            .clone()
    });
    for leased in [true, false] {
        if !leased {
            (c, _) = agent(&mut studio, c, |c| {
                c.call(
                    "session_lease",
                    json!({"op":"release","lease_id":held["lease_id"],"dry_run":false}),
                    true,
                )
            });
        }
        (c, _) = agent(&mut studio, c, |c| {
            for path in [MAIN, "scenes"] {
                for dry_run in [true, false] {
                    let refusal = c.call(
                        "project_file_edit",
                        json!({
                            "op":"trash","path":path,"expected_revision":rev,"dry_run":dry_run
                        }),
                        false,
                    );
                    assert_eq!(refusal["code"], "file_is_shared_map", "{refusal}");
                    assert_eq!(refusal["path"], "path");
                    assert!(refusal["message"].as_str().unwrap().contains(MAIN));
                    assert!(refusal["hint"].as_str().unwrap().contains("stop sharing"));
                }
            }
            assert_eq!(revision(c), rev);
        });
        for path in [MAIN, "scenes"] {
            let refusal = studio.trash_project_file(path).unwrap_err().to_string();
            assert!(
                refusal.contains(MAIN) && refusal.contains("Stop sharing"),
                "{refusal}"
            );
            assert!(
                studio
                    .last_error_banner
                    .as_deref()
                    .unwrap()
                    .contains("Stop sharing")
            );
        }
        assert_eq!(studio.lease_info().is_null(), !leased);
        assert_eq!(studio.sharing_status().unwrap().map, MAIN);
        assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), bytes);
        assert!(studio.files.file_undo_stack.is_empty());
    }
    // The map really can be trashed once it is no longer shared.
    studio.stop_sharing();
    studio.trash_project_file(MAIN).unwrap();
    assert!(!root.join(MAIN).exists());
}

#[test]
fn hosted_map_lease_from_before_studio_restarted_sharing_is_stale() {
    let (_p, sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    studio.lease_command("acquire", None, false).unwrap();
    let (c, old) = agent(&mut studio, c, |c| {
        c.call("session_info", json!({}), true)["lease"]["lease_id"].clone()
    });
    let old = old.as_str().unwrap();
    studio.stop_sharing();
    drop(c);
    let dir = sessions.path().join("s");
    studio
        .start_sharing(Some(&dir), std::sync::Arc::new(|| {}))
        .unwrap();
    assert!(studio.lease_info().is_null());
    let held = studio.lease_command("acquire", None, false).unwrap();
    let current = held["lease"]["lease_id"].as_str().unwrap();
    assert_ne!(current, old);
    let mut command = super::command(&root, MAIN, true);
    command.env(engine_session::SESSION_DIR_ENV, dir);
    let c = pump_while(&mut studio, || super::Client::launch(command));
    for dry in [true, false] {
        let refusal = studio.lease_command("release", Some(old), dry).unwrap_err();
        assert_eq!(refusal["code"], "lease_changed");
        assert_eq!(refusal["path"], "lease_id");
    }
    let (_c, ()) = agent(&mut studio, c, |c| {
        for dry in [true, false] {
            let refusal = c.call(
                "session_lease",
                json!({"op":"break","lease_id":old,"dry_run":dry}),
                false,
            );
            assert_eq!(refusal["code"], "lease_changed");
            assert_eq!(refusal["path"], "lease_id");
        }
        assert_eq!(
            c.call("session_info", json!({}), true)["lease"]["lease_id"],
            current
        );
    });
    assert_eq!(studio.lease_info()["lease_id"], current);
    studio
        .lease_command("release", Some(current), false)
        .unwrap();
    assert!(studio.lease_info().is_null());
}

#[test]
fn hosted_map_lease_break_is_explicit_audited_and_never_transfers_ownership() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let before = studio.doc.clone();
    let initial = studio.undo.revision();
    let (c, lease) = agent(&mut studio, c, |c| {
        c.call(
            "session_lease",
            json!({"op":"acquire","dry_run":false}),
            true,
        )["lease"]
            .clone()
    });
    let id = lease["lease_id"].as_str().unwrap();
    let refused = studio.lease_command("acquire", None, false).unwrap_err();
    assert_eq!(refused["code"], "lease_held");
    let preview = studio.lease_command("break", Some(id), true).unwrap();
    assert_eq!(preview["tier"], "destructive");
    assert_eq!(studio.lease_info()["lease_id"], id);
    studio.lease_command("break", Some(id), false).unwrap();
    assert!(studio.lease_info().is_null());
    studio.lease_command("acquire", None, true).unwrap();
    assert!(studio.lease_info().is_null());
    let held = studio.lease_command("acquire", None, false).unwrap();
    let mine = held["lease"]["lease_id"].as_str().unwrap();
    assert_ne!(mine, id);
    assert_eq!(held["lease"]["mine"], true);
    assert!(studio.lease_command("break", Some(id), false).is_err());
    assert!(studio.rename_project_file(MAIN, "village").is_err());
    assert!(root.join(MAIN).is_file());
    assert_eq!(studio.undo.revision(), initial);
    assert_eq!(studio.doc, before);
    assert!(!studio.undo.is_dirty());
    let base = json!(initial.to_string());
    let (c, _) = agent(&mut studio, c, |c| {
        let info = c.call("session_info", json!({}), true);
        assert_eq!(info["lease"]["mine"], false);
        assert_eq!(info["lease"]["holder"], "studio");
        assert_eq!(info["lease"]["lease_id"], mine);
        let history = c.call("history_list", json!({}), true);
        assert!(
            history["actions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|a| a["command"] == "session.lease.break"
                    && a["tier"] == "destructive"
                    && a["actor"] == "studio"
                    && a["holder"] == lease["holder"]
                    && a["lease_id"] == id
                    && a["path"] == MAIN),
            "{history}"
        );
        c.call("transaction_apply", set_xy(&base, [48.0, 48.0], true), true);
        let denial = c.call(
            "transaction_apply",
            set_xy(&base, [48.0, 48.0], false),
            false,
        );
        assert_eq!(denial["code"], "lease_held");
        assert_eq!(denial["lease_id"], mine);
    });
    assert_eq!(studio.doc, before);
    drag(&mut studio, [96.0, 96.0]);
    studio.lease_command("release", Some(mine), false).unwrap();
    let (_c, _) = agent(&mut studio, c, |c| {
        let stale = c.call(
            "transaction_apply",
            set_xy(&base, [48.0, 48.0], false),
            false,
        );
        assert_eq!(stale["code"], "revision_conflict");
        let latest = revision(c);
        c.call(
            "transaction_apply",
            set_xy(&latest, [48.0, 48.0], false),
            true,
        );
    });
    assert_eq!(xy(&studio, 2), json!([48.0, 48.0]));
}

#[test]
fn attached_agent_reads_animator_drafts_by_map_when_entity_ids_match() {
    use engine_core::animator::Definition;
    use engine_editor::StudioState;

    const NORTH: &str = "scenes/north.scene.json";
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let id = SceneEntityId(2);
    let definition = |clip: &str| {
        let mut def = Definition::default();
        def.states.get_mut("idle").unwrap().clip = clip.into();
        serde_json::to_value(def).unwrap()
    };
    let edit = |studio: &mut StudioState, clip: &str| {
        let applied = &studio.doc.entities[&id].components["engine.animator"]["definition"];
        studio.animator_drafts.select(id, applied).unwrap();
        studio
            .animator_drafts
            .draft_mut()
            .states
            .get_mut("idle")
            .unwrap()
            .clip = clip.into();
    };
    let read = |c: &mut super::Client| c.call("unsaved_drafts", json!({}), true)["drafts"].clone();
    for (map, clip) in [(MAIN, "walk"), (NORTH, "run")] {
        studio.open_project_file(map);
        studio
            .set_entity_property(
                id,
                "engine.animator",
                "definition",
                definition("rest"),
                None,
            )
            .unwrap();
        edit(&mut studio, clip);
    }
    // Meadowbrook is shared but parked. Both maps have Rowan at the same local ID.
    let expected = json!([
        {"kind":"animator","path":MAIN,"entity":"2","definition":definition("walk")},
        {"kind":"animator","path":NORTH,"entity":"2","definition":definition("run")}
    ]);
    let (c, listed) = agent(&mut studio, c, |c| {
        assert_eq!(
            c.call("session_info", json!({}), true)["hosted_by"],
            "studio"
        );
        read(c)
    });
    assert_eq!(listed, expected);
    studio.open_project_file(MAIN);
    let (c, listed) = agent(&mut studio, c, read);
    assert_eq!(
        listed, expected,
        "sorting follows map paths across tab switches"
    );

    studio.open_project_file(NORTH);
    studio.save_unsaved_drafts().unwrap();
    assert_eq!(studio.scene_path, root.join(NORTH));
    assert_eq!(
        studio.doc.entities[&id].components["engine.animator"]["definition"],
        definition("run")
    );
    let (c, shared) = agent(&mut studio, c, |c| {
        assert_eq!(read(c), json!([]));
        c.call("entity_get", json!({"entity":"2"}), true)
    });
    assert_eq!(
        shared["components"]["engine.animator"]["definition"],
        definition("walk")
    );

    edit(&mut studio, "jump");
    studio.open_project_file(MAIN);
    edit(&mut studio, "wave");
    let (c, listed) = agent(&mut studio, c, |c| {
        let info = c.call("session_info", json!({}), true);
        assert_eq!(info["dirty"], true);
        let denied = c.call(
            "project_file_edit",
            json!({"op":"open","path":NORTH,
            "expected_revision":info["revision"],"dry_run":true}),
            false,
        );
        assert_eq!(denied["code"], "document_dirty");
        read(c)
    });
    assert_eq!(listed.as_array().unwrap().len(), 2);
    studio.discard_unsaved_drafts();
    let (_c, listed) = agent(&mut studio, c, read);
    assert_eq!(listed, json!([]));
    for (map, clip) in [(MAIN, "walk"), (NORTH, "run")] {
        studio.open_project_file(map);
        assert_eq!(
            studio.doc.entities[&id].components["engine.animator"]["definition"],
            definition(clip)
        );
    }
}

const WATER: &str = include_str!("../../../../testdata/materials/water.material.json");
const SHADER: &str = include_str!("../../../../testdata/materials/water.wgsl");
const PNG: &[u8] =
    include_bytes!("../../../engine_aseprite/tests/fixtures/current/indexed-opacity-rgba.png");

/// While Studio hosts, the agent's material and sprite edits are Studio's unsaved drafts, and
/// the person's are the agent's: each sees the other's, and either saves them. An applying
/// edit, undo or redo is refused while the person holds unapplied changes to that file, which
/// it would drop; a dry run is still answered, and the agent reads what the person typed.
#[test]
fn the_person_and_an_agent_share_unsaved_material_and_sprite_drafts() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    std::fs::write(root.join("water.wgsl"), SHADER).unwrap();
    std::fs::create_dir_all(root.join("Materials")).unwrap();
    std::fs::write(root.join("idle.png"), PNG).unwrap();
    let path = "Materials/fountain.material.json";
    let water: Value = serde_json::from_str(WATER).unwrap();
    let edit = |revision: &str, dry_run: bool| {
        json!({"path": path, "expected_revision": revision, "dry_run": dry_run,
            "edit": {"op": "material.replace", "definition": water}})
    };

    // The agent's edit is a draft in Studio, unsaved, under the key Studio's editor uses.
    let (c, _) = agent(&mut studio, c, |c| {
        c.call("material_edit", edit("0", false), true)
    });
    assert_eq!(studio.material_drafts.unsaved(), [path]);
    let draft = studio.material_drafts.get_mut(&root, path).unwrap();
    assert_eq!(draft.document().revision(), 1);

    // The person types without applying: the agent reads it, and cannot drop it.
    let typed = draft.text().replace("\"water\"", "\"fountain\"");
    draft.set_text(typed.clone());
    let (c, (drafts, refused, undo, dry)) = agent(&mut studio, c, |c| {
        (
            c.call("unsaved_drafts", json!({}), true),
            c.call("material_edit", edit("1", false), false),
            c.call(
                "material_undo",
                json!({"path": path, "expected_revision": "1"}),
                false,
            ),
            c.call("material_edit", edit("1", true), true),
        )
    });
    assert!(drafts.to_string().contains("fountain"), "{drafts}");
    for r in [&refused, &undo] {
        assert_eq!(r["code"], "unapplied_edits", "{r}");
        assert_eq!(r["path"], path);
    }
    assert_eq!(dry["dry_run"], true);
    let draft = studio.material_drafts.get_mut(&root, path).unwrap();
    assert_eq!(draft.text(), typed, "the person's text is kept");
    assert_eq!(draft.document().revision(), 1);

    // The person applies; the agent saves it, and Studio has nothing left unsaved.
    draft.apply(false).unwrap();
    let (c, _) = agent(&mut studio, c, |c| {
        c.call(
            "material_persist",
            json!({"path": path, "expected_revision": "2"}),
            true,
        )
    });
    assert!(studio.material_drafts.unsaved().is_empty());
    let saved = std::fs::read_to_string(root.join(path)).unwrap();
    assert!(saved.contains("\"fountain\""), "{saved}");

    // A sprite source the agent stages is Studio's draft too, and the person's unapplied
    // settings stop the agent's applying edit.
    let (c, staged) = agent(&mut studio, c, |c| {
        c.call(
            "sprite_import_stage",
            json!({"name": "sailor", "paths": ["idle.png"]}),
            true,
        )
    });
    let source = staged["source"].as_str().unwrap().to_owned();
    assert_eq!(
        studio.sprite_drafts.unsaved(),
        std::slice::from_ref(&source)
    );
    let definition = staged["definition"].clone();
    let sprite = studio.sprite_drafts.get_mut(&root, &source).unwrap();
    sprite.definition_mut()["clips"] = json!([{"id": "persons", "name": "Theirs", "frames": []}]);
    assert!(sprite.unapplied());
    let (_c, refused) = agent(&mut studio, c, |c| {
        c.call(
            "sprite_import_edit",
            json!({"source": source, "expected_revision": "0", "dry_run": false,
                "edit": {"op": "replace", "definition": definition}}),
            false,
        )
    });
    assert_eq!(refused["code"], "unapplied_edits", "{refused}");
    assert!(
        studio
            .sprite_drafts
            .get_mut(&root, &source)
            .unwrap()
            .unapplied()
    );
}

/// While Studio hosts, the agent's script edits are Studio's own drafts and the person's are
/// the agent's: one revision, one undo, one record of the file. The agent's stale revision is
/// refused; an edit it makes hot-reloads into Play and shows in the Console; and its save leaves
/// Studio's next save unrefused, as the person's own save would.
#[test]
fn the_person_and_an_agent_share_unsaved_script_drafts() {
    const GUIDE: &str = "behaviors/guide.pscript";
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let held = |s: &engine_editor::StudioState| s.scripts.drafts.documents[GUIDE].clone();
    let (c, read) = agent(&mut studio, c, |c| {
        c.call("script_read", json!({"path": GUIDE}), true)
    });
    let doc = held(&studio);
    assert_eq!(
        read["draft"]["revision"],
        doc.draft_rev.to_string(),
        "Studio's own draft"
    );

    // The agent's edit, in Play, of a script the person does not have open: Studio's draft,
    // hot-reloaded and logged.
    studio.scripts.active_script = None;
    studio.start_play().unwrap();
    let say = doc
        .cards
        .iter()
        .flat_map(|g| &g.cards)
        .find_map(|c| match &c.kind {
            engine_script::ScriptCardKind::If { then_cards, .. } => {
                then_cards.iter().find_map(|c| match &c.kind {
                    engine_script::ScriptCardKind::Say { literal_span, .. } => *literal_span,
                    _ => None,
                })
            }
            _ => None,
        })
        .unwrap();
    let (c, edited) = agent(&mut studio, c, |c| {
        c.call(
            "script_edit",
            json!({"path": GUIDE, "expected_revision": read["draft"]["revision"], "dry_run": false,
                "op": "card_say", "start": say.start, "end": say.end, "text": "Hello from an agent"}),
            true,
        )
    });
    let doc = held(&studio);
    assert!(doc.source.contains("Hello from an agent"));
    assert_eq!(edited["revision"], doc.draft_rev.to_string());
    assert_eq!(
        studio.pie.as_ref().unwrap().running_script_revs.get(GUIDE),
        Some(&doc.draft_rev),
        "the agent's edit runs in Play"
    );
    assert!(studio.console.iter().any(|e| {
        e.text
            .contains("An agent edited script `behaviors/guide.pscript`")
    }));
    studio.stop_play();

    // The person's edit: the agent reads it, and its stale revision is refused.
    studio.open_project_file(GUIDE);
    let person = doc
        .source
        .replace("Hello from an agent", "Hello from the person");
    studio.update_active_script_source(person.clone());
    let (c, (read, stale)) = agent(&mut studio, c, |c| {
        (
            c.call("script_read", json!({"path": GUIDE}), true),
            c.call(
                "script_edit",
                json!({"path": GUIDE, "expected_revision": edited["revision"], "dry_run": false, "op": "undo"}),
                false,
            ),
        )
    });
    assert_eq!(read["draft"]["text"], person.as_str());
    assert_eq!(stale["code"], "revision_conflict", "{stale}");

    // One undo: the agent takes back the person's edit, and the person's Undo the agent's.
    let (c, undone) = agent(&mut studio, c, |c| {
        c.call(
            "script_edit",
            json!({"path": GUIDE, "expected_revision": read["draft"]["revision"], "dry_run": false, "op": "undo"}),
            true,
        )
    });
    assert!(
        held(&studio).source.contains("Hello from an agent"),
        "{undone}"
    );

    // The agent saves; the person's next save is not refused, as it was the same draft's.
    let (_c, saved) = agent(&mut studio, c, |c| {
        c.call(
            "script_edit",
            json!({"path": GUIDE, "expected_revision": undone["revision"], "dry_run": false, "op": "save"}),
            true,
        )
    });
    assert_eq!(saved["saved_as"], "written");
    assert!(!held(&studio).is_dirty(), "Studio's draft is saved");
    let again = held(&studio).source.replace("an agent", "both");
    studio.update_active_script_source(again.clone());
    studio.execute_command_action(engine_editor::CommandAction::SaveAll);
    assert_eq!(studio.last_error_banner, None);
    assert_eq!(std::fs::read_to_string(root.join(GUIDE)).unwrap(), again);
}

/// While Studio hosts, a prefab the agent opens and edits is Studio's own draft, and the
/// person's edits are the agent's: one revision, one undo, one save. The agent's stale revision
/// is refused; its save makes the prefab the map's defaults in Studio and is shown in the
/// Console; and the person's next save is not refused for it.
#[test]
fn the_person_and_an_agent_share_unsaved_prefab_drafts() {
    use super::prefab_edit::{CRATE, write_crate};
    use engine_scene::drafts::PrefabOp;
    let (_p, _s, root, mut studio, c) =
        super::studio_hosts::studio_sharing_meadowbrook_with(|root| {
            write_crate(root);
        });
    let logged = |s: &engine_editor::StudioState, text: &str| {
        s.console.iter().any(|e| e.text.contains(text))
    };
    let sensor = json!({"path": CRATE, "dry_run": false, "op": "field",
        "component": "engine.collider2d", "field": "sensor", "value": true});
    let (c, (read, edited)) = agent(&mut studio, c, |c| {
        let read = c.call("prefab_read", json!({"path": CRATE}), true);
        let mut args = sensor.clone();
        args["expected_revision"] = read["revision"].clone();
        (read, c.call("prefab_edit", args, true))
    });
    assert_eq!(read["saved"], true, "{read}");
    let draft = studio.prefab_drafts.get(CRATE).expect("Studio's own draft");
    assert_eq!(edited["revision"], draft.revision().to_string());
    assert_eq!(
        draft.value().components["engine.collider2d"]["sensor"],
        true
    );
    assert!(draft.dirty());
    assert!(logged(
        &studio,
        "An agent opened prefab `prefabs/crate.prefab.json`"
    ));
    assert!(logged(
        &studio,
        "An agent edited prefab `prefabs/crate.prefab.json`"
    ));

    // The person edits in the tab: the agent reads it, and its stale revision is refused.
    studio.open_project_file(CRATE);
    let registry = studio.registry.clone();
    studio
        .prefab_drafts
        .apply(
            CRATE,
            None,
            PrefabOp::Category("People".into()),
            &registry,
            None,
            false,
        )
        .unwrap();
    let (c, (stale, now)) = agent(&mut studio, c, |c| {
        let stale = c.call(
            "prefab_edit",
            json!({"path": CRATE, "expected_revision": edited["revision"], "dry_run": false,
                "op": "undo"}),
            false,
        );
        (stale, c.call("prefab_read", json!({"path": CRATE}), true))
    });
    assert_eq!(stale["code"], "revision_conflict", "{stale}");
    assert_eq!(now["definition"]["category"], "People");
    assert_eq!(
        now["undo"], "2",
        "one history: the agent's edit and the person's"
    );

    // One undo: the agent takes back the person's edit, then saves.
    let (c, saved) = agent(&mut studio, c, |c| {
        let undone = c.call(
            "prefab_edit",
            json!({"path": CRATE, "expected_revision": now["revision"], "dry_run": false,
                "op": "undo"}),
            true,
        );
        c.call(
            "prefab_edit",
            json!({"path": CRATE, "expected_revision": undone["revision"], "dry_run": false,
                "op": "save"}),
            true,
        )
    });
    assert_eq!(saved["saved_as"], "written", "{saved}");
    let draft = studio.prefab_drafts.get(CRATE).unwrap();
    assert!(!draft.dirty(), "Studio's draft is saved");
    assert_eq!(
        draft.value().category,
        "Props",
        "the person's edit was undone"
    );
    assert_eq!(
        studio.prefabs.get("prop.crate").unwrap().components["engine.collider2d"]["sensor"],
        true,
        "the saved prefab is the map's defaults in Studio"
    );
    assert!(logged(
        &studio,
        "An agent saved prefab `prefabs/crate.prefab.json`"
    ));

    // The person's next save is not refused: it was the same draft's.
    studio
        .prefab_drafts
        .apply(
            CRATE,
            None,
            PrefabOp::Category("Mine".into()),
            &registry,
            None,
            false,
        )
        .unwrap();
    studio.execute_command_action(engine_editor::CommandAction::SaveAll);
    assert_eq!(studio.last_error_banner, None);
    let file: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(CRATE)).unwrap()).unwrap();
    assert_eq!(file["category"], "Mine");
    assert_eq!(file["components"]["engine.collider2d"]["sensor"], true);

    // An agent unsets the person's stored field. The person can undo it.
    let revision = studio
        .prefab_drafts
        .get(CRATE)
        .unwrap()
        .revision()
        .to_string();
    let (_c, unset) = agent(&mut studio, c, |c| {
        c.call(
            "prefab_edit",
            json!({"path": CRATE, "expected_revision": revision, "dry_run": false,
                "op": "unset_field", "component":"engine.collider2d", "field":"sensor"}),
            true,
        )
    });
    let draft = studio.prefab_drafts.get(CRATE).unwrap();
    assert_eq!(unset["revision"], draft.revision().to_string());
    assert!(
        draft.value().components["engine.collider2d"]
            .get("sensor")
            .is_none()
    );
    studio
        .prefab_drafts
        .apply(CRATE, None, PrefabOp::Undo, &registry, None, false)
        .unwrap();
    assert!(!studio.prefab_drafts.get(CRATE).unwrap().dirty());
}

#[test]
fn an_agent_reloads_studios_prefab_and_the_person_can_undo() {
    use super::prefab_edit::{CRATE, write_crate};
    use engine_scene::drafts::PrefabOp;
    let (_p, _s, root, mut studio, c) =
        super::studio_hosts::studio_sharing_meadowbrook_with(|root| {
            write_crate(root);
        });
    studio.open_project_file(CRATE);
    let registry = studio.registry.clone();
    let edit = studio
        .prefab_drafts
        .apply(
            CRATE,
            None,
            PrefabOp::Category("Person".into()),
            &registry,
            None,
            false,
        )
        .unwrap();
    let file = root.join(CRATE);
    let mut disk: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    disk["category"] = json!("Disk");
    std::fs::write(&file, serde_json::to_vec(&disk).unwrap()).unwrap();
    let revision = edit.draft.revision().to_string();
    let go = |c: &mut super::Client, dry| {
        c.call(
            "prefab_edit",
            json!({"path": CRATE, "expected_revision":revision, "op":"reload","dry_run":dry}),
            true,
        )
    };
    let (c, preview) = agent(&mut studio, c, |c| go(c, true));
    assert_eq!(preview["definition"], disk);
    assert_eq!(studio.prefabs.get("prop.crate").unwrap().category, "Props");
    let (_c, outcome) = agent(&mut studio, c, |c| go(c, false));
    assert_eq!(outcome["saved"], true);
    assert_eq!(studio.prefabs.get("prop.crate").unwrap().category, "Disk");
    assert!(
        studio
            .console
            .iter()
            .any(|e| e.text.contains("An agent reloaded prefab"))
    );
    let undone = studio
        .prefab_drafts
        .apply(CRATE, None, PrefabOp::Undo, &registry, None, false)
        .unwrap();
    assert_eq!(undone.draft.value().category, "Person");
    assert!(undone.draft.dirty());
    studio.execute_command_action(engine_editor::CommandAction::SaveAll);
    assert_eq!(studio.last_error_banner, None);
    let written: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    assert_eq!(written["category"], "Person");
    assert_eq!(written["x_tool"], disk["x_tool"]);
}

#[test]
fn shared_trash_undo_restores_dirty_prefabs_without_overwriting_the_file() {
    use super::prefab_edit::{CRATE, write_crate};
    use engine_scene::drafts::PrefabOp;
    let (_p, _s, root, mut studio, c) =
        super::studio_hosts::studio_sharing_meadowbrook_with(|root| {
            write_crate(root);
        });
    let file = root.join(CRATE);
    let bytes = std::fs::read(&file).unwrap();
    let action = |c: &mut super::Client, trash: bool, ok| {
        let mut args = json!({"op":"undo","expected_revision":revision(c),"dry_run":false});
        if trash {
            args["op"] = json!("trash");
            args["path"] = json!(CRATE);
        }
        c.call("project_file_edit", args, ok)
    };
    // An agent's draft is held by Studio even when the person has no prefab tab.
    let (c, _) = agent(&mut studio, c, |c| {
        let draft = c.call("prefab_read", json!({"path":CRATE}), true);
        c.call(
            "prefab_edit",
            json!({"op":"category","text":"Agent","path":CRATE,
            "expected_revision":draft["revision"],"dry_run":false}),
            true,
        );
        action(c, true, true)
    });
    assert!(!studio.prefab_drafts.contains(CRATE));
    assert!(!file.exists());
    studio.undo_file_operation().unwrap();
    assert_eq!(
        studio.prefab_drafts.get(CRATE).unwrap().value().category,
        "Agent"
    );
    assert!(studio.is_project_path_dirty(CRATE));
    studio.open_project_file(CRATE);
    let (c, refused) = agent(&mut studio, c, |c| action(c, true, false));
    assert_eq!(refused["code"], "file_open_in_studio");
    studio.tick_autosave(61.0);
    let sidecar = engine_scene::document::autosave_path_for(&file);
    let copy = std::fs::read(&sidecar).unwrap();
    let registry = studio.registry.clone();
    studio
        .prefab_drafts
        .apply(
            CRATE,
            None,
            PrefabOp::Category("Person".into()),
            &registry,
            None,
            false,
        )
        .unwrap();
    studio.trash_project_file(CRATE).unwrap();
    assert!(!studio.prefab_drafts.contains(CRATE));
    assert_eq!(std::fs::read(&sidecar).unwrap(), copy);
    // A newly occupied destination refuses undo, without consuming the record.
    std::fs::write(&file, b"other").unwrap();
    assert!(studio.undo_file_operation().is_err());
    assert_eq!(std::fs::read(&file).unwrap(), b"other");
    std::fs::rename(&file, root.join("other.txt")).unwrap();
    let (_c, restored) = agent(&mut studio, c, |c| {
        action(c, false, true);
        c.call("prefab_read", json!({"path":CRATE}), true)
    });
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
    assert_eq!(restored["definition"]["category"], "Person");
    assert_eq!(restored["saved"], false);
    assert_eq!(std::fs::read(&sidecar).unwrap(), copy);
    // The restored draft still protects even formatting-only changes.
    let mut formatted = bytes.clone();
    formatted.push(b' ');
    std::fs::write(&file, &formatted).unwrap();
    let drafts = &mut studio.prefab_drafts;
    assert_eq!(
        drafts
            .save(&root, CRATE, None, &registry, false)
            .unwrap_err()
            .code,
        "prefab_changed_on_disk"
    );
    assert_eq!(std::fs::read(&file).unwrap(), formatted);
    assert_eq!(std::fs::read(&sidecar).unwrap(), copy);
    std::fs::write(&file, &bytes).unwrap();
    drafts.save(&root, CRATE, None, &registry, false).unwrap();
    assert!(!sidecar.exists());
}

const BELL: &str = "sounds/bell.wav";

#[test]
fn a_person_and_an_agent_share_unsaved_loop_points() {
    let (_p, _s, root, mut studio, c) =
        super::studio_hosts::studio_sharing_meadowbrook_with(|root| {
            std::fs::create_dir_all(root.join("sounds")).unwrap();
            std::fs::write(root.join(BELL), super::sound_loop::wav(8)).unwrap();
        });
    let side = root.join(BELL).with_added_extension("meta.json");
    let (c, edited) = agent(&mut studio, c, |c| {
        let tools = c.rpc("tools/list", json!({}));
        let tool = tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == "sound_loop")
            .unwrap();
        assert!(
            tool["inputSchema"]["properties"]["op"]["enum"]
                .as_array()
                .unwrap()
                .contains(&json!("save"))
        );
        let read = bell(c);
        let mut args = json!({"op":"set","path":BELL,"loop":[1,6],"expected_revision":read["revision"],"dry_run":true});
        let preview = c.call("sound_loop", args.clone(), true);
        assert_eq!(preview["loop"], json!([1, 6]));
        assert_eq!(bell(c), read);
        args["dry_run"] = json!(false);
        c.call("sound_loop", args, true)
    });
    assert!(
        !side.exists(),
        "a hosted set must leave the unsaved edit in Studio"
    );
    assert!(studio.is_project_path_dirty(BELL));
    let draft = &studio.loop_drafts[BELL];
    assert_eq!(draft.range(), [1, 6]);
    assert_eq!(edited["revision"], draft.revision().to_string());
    assert_eq!(edited["saved"], false);
    assert_eq!(draft.history(), (1, 0));
    studio.open_project_file(BELL);
    assert_eq!(studio.undo().unwrap().as_deref(), Some("Edit loop points"));
    assert!(!studio.is_project_path_dirty(BELL));
    let (c, after_undo) = agent(&mut studio, c, bell);
    assert_eq!(after_undo["loop"], json!([0, 8]));
    assert_eq!(after_undo["redo"], "1");

    // One drag in the tab, one undo by the agent. Preview and stale writes
    // must leave the recovery file alone.
    let d = studio.loop_drafts.get_mut(BELL).unwrap();
    d.edit(0, 2, true);
    d.edit(0, 3, true);
    d.finish_drag();
    let revision = d.revision().to_string();
    studio.tick_autosave(61.0);
    let copy = engine_scene::document::autosave_path_for(&side);
    assert!(copy.is_file());
    let listed = serde_json::to_value(studio.unsaved_drafts()).unwrap();
    let (c, undone) = agent(&mut studio, c, |c| {
        let now = bell(c);
        assert_eq!(now["loop"], json!([3, 8]));
        assert_eq!(now["revision"], revision);
        assert_eq!(now["undo"], "1");
        assert_eq!(c.call("unsaved_drafts", json!({}), true)["drafts"], listed);
        assert_eq!(listed[0]["kind"], "sound_loop");
        let stale = loop_op(c, &edited, "undo", false, false);
        assert_eq!(stale["code"], "revision_conflict");
        assert_eq!(stale["actual"], revision);
        let preview = loop_op(c, &now, "undo", true, true);
        assert_eq!(preview["loop"], json!([0, 8]));
        assert!(copy.is_file());
        assert_eq!(bell(c), now);
        loop_op(c, &now, "undo", false, true)
    });
    assert_eq!(studio.loop_drafts[BELL].range(), [0, 8]);
    assert!(!copy.exists() && !side.exists());
    let (c, redone) = agent(&mut studio, c, |c| loop_op(c, &undone, "redo", false, true));
    assert_eq!(studio.loop_drafts[BELL].range(), [3, 8]);
    studio.tick_autosave(61.0);
    assert!(copy.is_file());
    let (c, saved) = agent(&mut studio, c, |c| {
        loop_op(c, &redone, "save", true, true);
        assert!(copy.is_file() && !side.exists());
        let saved = loop_op(c, &redone, "save", false, true);
        let history = c.call("history_list", json!({}), true);
        let actions: Vec<_> = history["actions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|a| a["tool"] == "sound_loop")
            .collect();
        assert_eq!(actions.len(), 4, "{actions:?}");
        assert!(
            actions
                .iter()
                .all(|a| a["tier"] == "write" && a["actor"].is_string())
        );
        saved
    });
    for action in ["opened", "edited", "saved"] {
        let message = format!("An agent {action} loop points for `{BELL}`.");
        assert!(
            studio.console.iter().any(|e| e.text == message),
            "{message}"
        );
    }
    assert!(side.exists() && !copy.exists());
    assert_eq!(saved["saved"], true);
    assert!(!studio.is_project_path_dirty(BELL));
    assert_eq!(
        engine_sprite::project::sound_loop::read(&root, BELL)
            .unwrap()
            .range(),
        [3, 8]
    );
    // A save from the other side uses the very same disk baseline.
    let draft = studio.loop_drafts.get_mut(BELL).unwrap();
    draft.edit(1, 7, false);
    draft.save().unwrap();
    let (_, now) = agent(&mut studio, c, bell);
    assert_eq!(now["saved"], true);
    assert_eq!(now["loop"], json!([3, 7]));
}

fn bell(c: &mut super::Client) -> Value {
    c.call("sound_loop", json!({"op":"read","path":BELL}), true)
}

fn loop_op(c: &mut super::Client, draft: &Value, op: &str, dry: bool, ok: bool) -> Value {
    c.call(
        "sound_loop",
        json!({"op":op,"path":BELL,"expected_revision":draft["revision"],"dry_run":dry}),
        ok,
    )
}

#[test]
fn hosted_loop_recovery_survives_failed_saves() {
    use std::fs;
    let (_p, _s, root, mut studio, c) =
        super::studio_hosts::studio_sharing_meadowbrook_with(|root| {
            fs::create_dir_all(root.join("sounds")).unwrap();
            let path = root.join(BELL);
            fs::write(&path, super::sound_loop::wav(8)).unwrap();
            let side = path.with_added_extension("meta.json");
            fs::write(&side, r#"{"volume_db":-2,"extra":42}"#).unwrap();
            fs::write(
                engine_scene::document::autosave_path_for(&side),
                r#"{"loop_start_samples":1,"loop_end_samples":7}"#,
            )
            .unwrap();
        });
    let path = root.join(BELL);
    let side = path.with_added_extension("meta.json");
    let copy = engine_scene::document::autosave_path_for(&side);
    let original = fs::read(&side).unwrap();
    let (c, opened) = agent(&mut studio, c, bell);
    assert_eq!(opened["recovered"], true);
    assert_eq!(opened["loop"], json!([1, 7]));
    assert_eq!(opened["undo"], "1");
    let (c, ()) = agent(&mut studio, c, |c| {
        for range in [[2, 2], [1, 9]] {
            let err=c.call("sound_loop",json!({"op":"set","path":BELL,"loop":range,"expected_revision":opened["revision"],"dry_run":false}),false);
            assert_eq!(err["code"], "sound_loop_refused");
        }
        fs::write(&path, super::sound_loop::wav(4)).unwrap();
        for dry in [true, false] {
            assert_eq!(
                loop_op(c, &opened, "save", dry, false)["code"],
                "sound_loop_refused"
            );
        }
        assert_eq!(fs::read(&side).unwrap(), original);
        fs::write(&path, super::sound_loop::wav(8)).unwrap();
        fs::write(&side, b"{}").unwrap();
        assert_eq!(
            loop_op(c, &opened, "save", false, false)["code"],
            "sound_loop_refused"
        );
        assert_eq!(fs::read(&side).unwrap(), b"{}");
        assert_eq!(bell(c)["revision"], opened["revision"]);
    });
    assert!(copy.is_file() && studio.is_project_path_dirty(BELL));
    fs::write(&side, original).unwrap();
    let _ = agent(&mut studio, c, |c| loop_op(c, &opened, "save", false, true));
    let metadata: Value = serde_json::from_slice(&fs::read(&side).unwrap()).unwrap();
    assert_eq!(metadata["extra"], 42);
    assert_eq!(metadata["loop_end_samples"], 7);
    assert!(!copy.exists());
}

#[test]
fn event_cursor_includes_studio_commits_between_lends_and_reports_a_gap() {
    let (_p, _s, _root, mut studio, c) = studio_sharing_meadowbrook();
    let (c, start) = agent(&mut studio, c, |c| {
        c.call("session_info", json!({}), true)["events"].clone()
    });
    let since = |v: &Value| json!({"since":v["cursor"],"epoch":v["epoch"]});
    let entry = drag(&mut studio, [96.0, 96.0]);
    let rev = studio.undo.revision();
    let (c, seen) = agent(&mut studio, c, |c| {
        let feed = c.call("session_info", since(&start), true)["events"].clone();
        assert_eq!(feed["entries"][0]["actor"], "studio");
        assert_eq!(feed["entries"][0]["entry"], entry.to_string());
        assert_eq!(feed["entries"][0]["revision"], rev.to_string());
        assert_eq!(feed["cursor"], "1");
        c.call(
            "transaction_apply",
            set_xy(&json!(rev.to_string()), [110.0, 80.0], true),
            true,
        );
        assert_eq!(
            c.call("session_info", since(&feed), true)["events"]["entries"],
            json!([])
        );
        c.call(
            "transaction_apply",
            set_xy(&json!(rev.to_string()), [110.0, 80.0], false),
            true,
        );
        feed
    });
    let (c, current) = agent(&mut studio, c, |c| {
        let info = c.call("session_info", since(&seen), true);
        assert_eq!(info["events"]["entries"][0]["actor"], info["actor"]);
        info["events"].clone()
    });
    for n in 0..=engine_scene::commands::LOG_LIMIT {
        drag(&mut studio, [if n % 2 == 0 { 112.0 } else { 128.0 }, 80.0]);
    }
    let (_c, ()) = agent(&mut studio, c, |c| {
        let feed = c.call("session_info", since(&current), true)["events"].clone();
        assert_eq!(feed["gap"], "truncated");
        assert_eq!(feed["entries"].as_array().unwrap().len(), 16);
        assert_eq!(feed["entries"][15]["cursor"], feed["cursor"]);
        assert_eq!(
            feed["cursor"],
            (u64::try_from(engine_scene::commands::LOG_LIMIT).unwrap() + 3).to_string()
        );
        let refreshed = c.call("session_info", since(&feed), true);
        assert_eq!(refreshed["events"]["entries"], json!([]));
        assert!(refreshed["events"]["gap"].is_null());
    });
}

#[test]
fn event_cursor_clips_merged_drags_and_skips_the_destination_tabs_old_history() {
    const NORTH: &str = "scenes/north.scene.json";
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let (c, start) = agent(&mut studio, c, |c| {
        c.call("session_info", json!({}), true)["events"].clone()
    });
    let gesture = studio.start_gesture();
    let move_to = |studio: &mut engine_editor::StudioState, x| {
        studio
            .move_entity_to(SceneEntityId(2), glam::Vec2::new(x, 64.0), Some(gesture))
            .unwrap();
    };
    move_to(&mut studio, 96.0);
    let (c, mid) = agent(&mut studio, c, |c| {
        c.call(
            "session_info",
            json!({"epoch":start["epoch"],"since":start["cursor"]}),
            true,
        )["events"]
            .clone()
    });
    move_to(&mut studio, 112.0);
    move_to(&mut studio, 128.0);
    studio.undo.end_gesture(gesture);
    studio.save_scene().unwrap();
    let outgoing = studio.undo.revision();
    studio.open_project_file(NORTH);
    let parked = drag(&mut studio, [144.0, 80.0]);
    studio.open_project_file(MAIN);
    let (_c, ()) = agent(&mut studio, c, |c| {
        let opened = c.call(
            "project_file_edit",
            json!({"op":"open","path":NORTH,
            "expected_revision":outgoing.to_string(),"dry_run":false}),
            true,
        );
        let edit = c.call(
            "transaction_apply",
            set_xy(&opened["revision"], [160.0, 96.0], false),
            true,
        );
        let events = c.call(
            "session_info",
            json!({"epoch":mid["epoch"],"since":mid["cursor"]}),
            true,
        )["events"]
            .clone();
        assert_eq!(events["cursor"], "5");
        assert!(events["gap"].is_null());
        let entries = events["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 4);
        for row in &entries[..2] {
            assert_eq!(row["actor"], "studio");
            assert_eq!(row["entry"], mid["entries"][0]["entry"]);
        }
        assert_eq!(entries[1]["revision"], outgoing.to_string());
        assert_eq!(entries[2]["kind"], "document.open");
        assert_eq!(entries[2]["revision"], opened["revision"]);
        assert_eq!(entries[2]["scene"], NORTH);
        assert_eq!(entries[3]["entry"], edit["entry"]);
        assert_ne!(entries[3]["entry"], parked.to_string());
        assert!(!events.to_string().contains(root.to_str().unwrap()));
    });
}

#[test]
fn selection_presence_updates_for_a_reader_without_an_edit_or_event() {
    let (_p, sessions, root, mut studio, _writer) = studio_sharing_meadowbrook();
    let mut cmd = super::command(&root, MAIN, false);
    cmd.env(engine_session::SESSION_DIR_ENV, sessions.path().join("s"));
    let reader = pump_while(&mut studio, || super::Client::launch_as(cmd, "observer"));
    studio.select_entity(None, false);
    let (reader, start) = agent(&mut studio, reader, |c| {
        c.call("session_info", json!({}), true)
    });
    assert_eq!(start["permission"], "read");
    let empty = json!({"ids":[],"total":0,"truncated":false});
    assert_eq!(start["selection"], empty);
    studio.select_entity(Some(SceneEntityId(1)), false);
    studio.select_entity(Some(SceneEntityId(2)), true);
    let (reader, info) = agent(&mut studio, reader, |c| {
        let events = &start["events"];
        c.call(
            "session_info",
            json!({"epoch":events["epoch"],"since":events["cursor"]}),
            true,
        )
    });
    assert_eq!(
        info["selection"],
        json!({"ids":["2","1"],"total":2,"truncated":false})
    );
    assert_eq!(info["revision"], start["revision"]);
    assert_eq!(info["events"], start["events"]);
    assert_eq!(info["dirty"], start["dirty"]);
    studio.select_entity(None, false);
    let (_reader, ()) = agent(&mut studio, reader, |c| {
        let error = c.call("session_info", json!({"selection":["2"]}), false);
        assert_eq!(error["code"], "invalid_arguments");
        assert_eq!(c.call("session_info", json!({}), true)["selection"], empty);
    });
}

#[test]
fn selection_presence_follows_the_shared_history_even_when_parked() {
    const NORTH: &str = "scenes/north.scene.json";
    let (_p, _s, _root, mut studio, c) = studio_sharing_meadowbrook();
    studio.select_entity(Some(SceneEntityId(2)), false);
    studio.open_project_file(NORTH);
    studio.select_entity(Some(SceneEntityId(1)), false);
    let (c, ()) = agent(&mut studio, c, |c| {
        let info = c.call("session_info", json!({}), true);
        assert_eq!(info["scene"], MAIN);
        assert_eq!(info["selection"]["ids"], json!(["2"]));
        c.call(
            "project_file_edit",
            json!({"op":"open","path":NORTH,
            "expected_revision":info["revision"],"dry_run":false}),
            true,
        );
        assert_eq!(
            c.call("session_info", json!({}), true)["selection"]["ids"],
            json!(["1"])
        );
    });
    studio.open_project_file(MAIN);
    studio.select_entity(Some(SceneEntityId(1)), true);
    let (_c, ()) = agent(&mut studio, c, |c| {
        let info = c.call("session_info", json!({}), true);
        assert_eq!(info["scene"], NORTH);
        assert_eq!(info["selection"]["ids"], json!(["1"]));
        // The parked tab can still remember a deleted ID until reactivation.
        c.call(
            "transaction_apply",
            json!({"expected_revision":info["revision"],
            "label":"Delete","dry_run":false,"edits":[{"op":"entity.delete","entity":"1"}]}),
            true,
        );
        assert_eq!(
            c.call("session_info", json!({}), true)["selection"],
            json!({"ids":[],"total":0,"truncated":false})
        );
    });
    assert_eq!(studio.selected_entities().len(), 2);
}

#[test]
fn selection_presence_bounds_the_list_and_preserves_large_primary_ids() {
    const BIG: u64 = u64::MAX - 1;
    let (_p, _s, _root, mut studio, c) =
        super::studio_hosts::studio_sharing_meadowbrook_with(|root| {
            super::file_caps::edit_json(root, MAIN, |map| {
                for id in (100..164).chain([BIG]) {
                    map["entities"][id.to_string()] = json!({"id":id,"components":{}});
                }
                map["next_entity_id"] = json!(u64::MAX);
            });
        });
    studio.select_entity(None, false);
    for id in (100..164).rev() {
        studio.select_entity(Some(SceneEntityId(id)), true);
    }
    let (c, info) = agent(&mut studio, c, |c| c.call("session_info", json!({}), true));
    let ids: Vec<_> = (100..164).map(|id| id.to_string()).collect();
    assert_eq!(
        info["selection"],
        json!({"ids":ids,"total":64,"truncated":false})
    );
    studio.select_entity(Some(SceneEntityId(BIG)), true);
    let (_c, info) = agent(&mut studio, c, |c| c.call("session_info", json!({}), true));
    let ids: Vec<_> = [BIG]
        .into_iter()
        .chain(100..163)
        .map(|id| id.to_string())
        .collect();
    assert_eq!(
        info["selection"],
        json!({"ids":ids,"total":65,"truncated":true})
    );
}

fn active_selection_after_removal(undo_creation: bool) {
    let (_p, sessions, root, mut studio, writer) = studio_sharing_meadowbrook();
    let mut cmd = super::command(&root, MAIN, false);
    cmd.env(engine_session::SESSION_DIR_ENV, sessions.path().join("s"));
    let reader = pump_while(&mut studio, || super::Client::launch_as(cmd, "observer"));
    let (writer, created) = agent(&mut studio, writer, |c| {
        let expected = revision(c);
        c.call(
            "transaction_apply",
            json!({"expected_revision":expected,"dry_run":false,
            "label":"Spawn","edits":[{"op":"entity.spawn","position":[48,32]}]}),
            true,
        )
    });
    let id = &created["created_entities"][0];
    let primary = SceneEntityId(id.as_str().unwrap().parse().unwrap());
    studio.select_entity(Some(SceneEntityId(1)), false);
    studio.select_entity(Some(primary), true);
    let read = |c: &mut super::Client| c.call("session_info", json!({}), true);
    let (reader, before) = agent(&mut studio, reader, read);
    assert_eq!(before["permission"], "read");
    assert_eq!(
        before["selection"],
        json!({"ids":[id,"1"],"total":2,"truncated":false})
    );
    let (_writer, removed) = agent(&mut studio, writer, |c| {
        if undo_creation {
            let undo = c.call(
                "undo",
                json!({"expected_revision":created["revision"],"entry":created["entry"]}),
                true,
            );
            assert_eq!(undo["entry"], created["entry"]);
            undo
        } else {
            c.call(
                "transaction_apply",
                json!({"expected_revision":created["revision"],
                "label":"Delete","dry_run":false,"edits":[{"op":"entity.delete","entity":id}]}),
                true,
            )
        }
    });
    assert!(!studio.doc.entities.contains_key(&primary));
    assert!(studio.doc.entities.contains_key(&SceneEntityId(1)));
    assert_eq!(studio.selected_entity, None);
    assert!(studio.selected_entities().is_empty());
    let (_reader, after) = agent(&mut studio, reader, read);
    assert_eq!(after["revision"], removed["revision"]);
    assert_eq!(
        after["selection"],
        json!({"ids":[],"total":0,"truncated":false})
    );
}

#[test]
fn selection_presence_active_primary_deleted_by_agent() {
    active_selection_after_removal(false);
}

#[test]
fn selection_presence_active_primary_creation_undone_by_agent() {
    active_selection_after_removal(true);
}

#[test]
fn selection_presence_parked_primary_removal_keeps_other_ids_without_promoting_one() {
    let (_p, _s, _root, mut studio, c) = studio_sharing_meadowbrook();
    studio.select_entity(Some(SceneEntityId(2)), false);
    studio.select_entity(Some(SceneEntityId(1)), true);
    studio.select_entity(Some(SceneEntityId(3)), true);
    studio.open_project_file("scenes/north.scene.json");
    let (c, ()) = agent(&mut studio, c, |c| {
        let info = c.call("session_info", json!({}), true);
        assert_eq!(info["selection"]["ids"], json!(["3", "1", "2"]));
        c.call(
            "transaction_apply",
            json!({"expected_revision":info["revision"],
            "label":"Delete","dry_run":false,"edits":[{"op":"entity.delete","entity":"3"}]}),
            true,
        );
    });
    let read = |c: &mut super::Client| c.call("session_info", json!({}), true)["selection"].clone();
    let (c, parked) = agent(&mut studio, c, read);
    assert_eq!(parked, json!({"ids":["1","2"],"total":2,"truncated":false}));
    studio.open_project_file(MAIN);
    assert_eq!(studio.selected_entity, None);
    assert_eq!(agent(&mut studio, c, read).1, parked);
}

#[test]
fn studio_change_feed_matches_agent_polls_through_undo_overflow_and_restart() {
    let (_p, sessions, root, mut studio, c) = studio_sharing_meadowbrook();
    let first = studio.shared_changes().unwrap().unwrap();
    assert!(first.window.entries.is_empty());
    assert!(!first.window.truncated && !first.epoch_changed);
    let epoch = first.window.epoch.to_owned();
    let poll = |c: &mut super::Client| {
        c.call("session_info", json!({"epoch":epoch,"since":"0"}), true)["events"].clone()
    };
    let (c, actor) = agent(&mut studio, c, |c| {
        let rev = revision(c);
        let edit = c.call(
            "transaction_apply",
            set_xy(&rev, [112.0, 80.0], false),
            true,
        );
        let undo = c.call("undo", json!({"expected_revision":edit["revision"]}), true);
        c.call("redo", json!({"expected_revision":undo["revision"]}), true);
        c.call("history_list", json!({}), true)["you"].clone()
    });
    let entry = drag(&mut studio, [144.0, 96.0]);
    let view = studio.shared_changes().unwrap().unwrap();
    let rows = json!(view.window.entries);
    assert_eq!(rows.as_array().unwrap().len(), 4);
    for (i, kind) in ["edit", "undo", "redo", "edit"].iter().enumerate() {
        assert_eq!(rows[i]["kind"], *kind);
        assert_eq!(
            rows[i]["cursor"],
            (u64::try_from(i).unwrap() + 1).to_string()
        );
    }
    assert_eq!(rows[0]["actor"], actor);
    assert_eq!(rows[3]["actor"], "studio");
    assert_eq!(rows[3]["entry"], entry.to_string());
    assert_eq!(rows[3]["revision"], studio.undo.revision().to_string());
    let (c, seen) = agent(&mut studio, c, poll);
    assert_eq!(seen["entries"], rows);
    assert_eq!(
        json!(studio.shared_changes().unwrap().unwrap().window.entries),
        rows
    );
    for i in 0..13 {
        drag(&mut studio, [if i % 2 == 0 { 96.0 } else { 128.0 }, 80.0]);
    }
    let (c, suffix) = agent(&mut studio, c, poll);
    let view = studio.shared_changes().unwrap().unwrap();
    assert!(view.window.truncated);
    assert!(!view.epoch_changed);
    assert_eq!(view.window.entries.len(), 16);
    assert_eq!(view.window.entries[0]["cursor"], "2");
    assert_eq!(suffix["gap"], "truncated");
    assert_eq!(json!(view.window.entries), suffix["entries"]);

    studio.stop_sharing();
    drop(c);
    assert!(studio.shared_changes().unwrap().is_none());
    let dir = sessions.path().join("s");
    studio
        .start_sharing(Some(&dir), std::sync::Arc::new(|| {}))
        .unwrap();
    let mut command = super::command(&root, MAIN, true);
    command.env(engine_session::SESSION_DIR_ENV, dir);
    let c = pump_while(&mut studio, || super::Client::launch(command));
    let (_c, restarted) = agent(&mut studio, c, poll);
    let view = studio.shared_changes().unwrap().unwrap();
    assert!(view.epoch_changed);
    assert!(view.window.entries.is_empty() && !view.window.truncated);
    assert_eq!(restarted["gap"], "epoch_changed");
    assert_eq!(restarted["epoch"], view.window.epoch);
}

#[test]
fn studio_change_feed_tracks_the_shared_tab_across_document_open() {
    const NORTH: &str = "scenes/north.scene.json";
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    // No viewer has opened History and no agent has polled since sharing started.
    let entry = drag(&mut studio, [96.0, 96.0]);
    studio.save_scene().unwrap();
    let expected = studio.undo.revision().to_string();
    studio.open_project_file(NORTH);
    drag(&mut studio, [112.0, 96.0]);
    let (c, opened) = agent(&mut studio, c, |c| {
        c.call(
            "project_file_edit",
            json!({"op":"open","path":NORTH,
            "expected_revision":expected,"dry_run":false}),
            true,
        )
    });
    studio.open_project_file(MAIN);
    drag(&mut studio, [128.0, 80.0]);
    let (c, edit) = agent(&mut studio, c, |c| {
        c.call(
            "transaction_apply",
            set_xy(&opened["revision"], [144.0, 80.0], false),
            true,
        )
    });
    let view = studio.shared_changes().unwrap().unwrap();
    assert!(!view.epoch_changed && !view.window.truncated);
    let rows = json!(view.window.entries);
    assert_eq!(rows.as_array().unwrap().len(), 3);
    assert_eq!(rows[0]["entry"], entry.to_string());
    assert_eq!(rows[0]["actor"], "studio");
    assert_eq!(rows[1]["kind"], "document.open");
    assert_eq!(rows[1]["scene"], NORTH);
    assert_eq!(rows[1]["revision"], opened["revision"]);
    assert_eq!(rows[2]["entry"], edit["entry"]);
    assert_eq!(rows[2]["revision"], edit["revision"]);
    assert!(!rows.to_string().contains(root.to_str().unwrap()));
    let args = json!({"epoch":view.window.epoch, "since":"0"});
    let (_c, info) = agent(&mut studio, c, |c| c.call("session_info", args, true));
    assert_eq!(info["events"]["entries"], rows);
    assert_eq!(studio.scene_path, root.join(MAIN));
}
