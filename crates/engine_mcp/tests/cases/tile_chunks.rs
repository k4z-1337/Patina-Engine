//! Tile chunks that are not 16 by 16 (`TILE_CHUNK_SIDE` squared cells): Studio and MCP refuse
//! the same maps, in the same words, with one judgement
//! (`engine_scene::document::check_tile_chunks`). On ordinary open: MCP's session, Studio's
//! project open, map open, map tab and the revert Discard runs. On recovery: Studio's offer
//! and recovery, and MCP's `session_info` offer and `scene_recover`. A refusal changes nothing:
//! not the map held, its history or revision, not the map file or the recovery copy. Nothing
//! is padded, truncated or repaired.
use super::meadowbrook::{meadowbrook_copy, open};
use engine_editor::{OpenTabKind, StudioState};
use engine_scene::SceneDocument;
use glam::IVec2;
use serde_json::{Value, json};
use std::{fs, path::Path, process::Stdio};

const MAIN: &str = "scenes/meadowbrook.scene.json";
const OTHER: &str = "scenes/other.scene.json";
const COPY: &str = "scenes/meadowbrook.scene.json.autosave.json";

/// Each map tried: what it is, and the refusal both hosts give, or `None` when both accept it.
/// Meadowbrook paints three layers, in order: Ground (four chunks), Decor and Collision.
const CASES: [(&str, Option<&str>); 7] = [
    ("valid 16 by 16", None),
    ("no tile chunks", None),
    ("a short chunk", Some("invalid tile chunk length in Ground")),
    ("a long chunk", Some("invalid tile chunk length in Ground")),
    (
        "an empty chunk",
        Some("invalid tile chunk length in Ground"),
    ),
    (
        "one bad layer of three",
        Some("invalid tile chunk length in Decor"),
    ),
    (
        "two bad layers, the first named",
        Some("invalid tile chunk length in Decor"),
    ),
];

/// Layer `layer`'s first painted chunk.
fn first<'a>(doc: &'a mut SceneDocument, layer: &str) -> &'a mut Vec<i32> {
    let layer = doc.tile_layers.iter_mut().find(|l| l.name == layer);
    layer.unwrap().chunks.values_mut().next().unwrap()
}

/// Layer `layer`'s last painted chunk: a bad chunk need not be a layer's first.
fn last<'a>(doc: &'a mut SceneDocument, layer: &str) -> &'a mut Vec<i32> {
    let layer = doc.tile_layers.iter_mut().find(|l| l.name == layer);
    layer.unwrap().chunks.values_mut().next_back().unwrap()
}

/// Meadowbrook's map as `what` describes, as text.
fn map(root: &Path, what: &str) -> String {
    let mut doc = SceneDocument::load_from_path(&root.join(MAIN)).unwrap();
    doc.name = format!("Meadowbrook, {what}");
    match what {
        "valid 16 by 16" => {}
        "no tile chunks" => doc.tile_layers.iter_mut().for_each(|l| l.chunks.clear()),
        "a short chunk" => drop(first(&mut doc, "Ground").pop()),
        "a long chunk" => last(&mut doc, "Ground").push(0),
        "an empty chunk" => first(&mut doc, "Ground").clear(),
        "one bad layer of three" => drop(first(&mut doc, "Decor").pop()),
        _ => {
            first(&mut doc, "Decor").clear();
            first(&mut doc, "Collision").push(7);
        }
    }
    doc.to_json_pretty().unwrap()
}

/// What Studio holds: the map, its revision and whether it is unsaved.
fn held(studio: &StudioState) -> (SceneDocument, u64, bool) {
    (
        studio.doc.clone(),
        studio.undo.revision(),
        studio.undo.is_dirty(),
    )
}

/// What the MCP session holds: revision, unsaved state and history depth.
fn session(c: &mut super::Client) -> (Value, Value, Value) {
    let info = c.call("session_info", json!({}), true);
    let history = c.call("history_list", json!({}), true);
    (
        info["revision"].clone(),
        info["dirty"].clone(),
        history["undo_count"].clone(),
    )
}

/// Studio with Meadowbrook open and one unsaved painted tile.
fn edited(root: &Path) -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.open_project_file(MAIN);
    let opened = studio.undo.revision();
    studio
        .paint_specific_tile_at("Collision", IVec2::new(3, 1), 8, None)
        .unwrap();
    assert_eq!(
        (studio.undo.revision(), studio.undo.is_dirty()),
        (opened + 1, true)
    );
    studio
}

/// Opening such a map: MCP's session refuses to start, and Studio's project open, map open,
/// map tab and Discard's revert all refuse it with the same words, leaving the map held, its
/// history and the files as they were. Studio and MCP accept the same maps, and hold them as
/// written: a valid map, one with no tile chunks.
#[test]
fn studio_and_mcp_refuse_the_same_tile_chunks_when_opening_a_map() {
    for (what, refusal) in CASES {
        let project = meadowbrook_copy();
        let root = project.path();
        let valid = fs::read(root.join(MAIN)).unwrap();
        let text = map(root, what);
        let written = SceneDocument::from_json(&text).unwrap();

        // MCP opens the map itself.
        fs::write(root.join(MAIN), &text).unwrap();
        let out = super::command(root, MAIN, true)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        match refusal {
            Some(reason) => {
                assert!(!out.status.success(), "{what}: MCP refuses it");
                assert!(
                    stderr.contains(&format!("{reason:?}")),
                    "{what}: MCP's words: {stderr}"
                );
            }
            None => assert!(out.status.success(), "{what}: MCP opens it: {stderr}"),
        }

        // Studio opens the project with the map.
        let mut studio = StudioState::new_with_sample();
        let opened = studio
            .open_project_directory(root)
            .map_err(|e| e.to_string());
        match refusal {
            Some(reason) => assert_eq!(opened, Err(reason.to_owned()), "{what}: project open"),
            None => {
                assert_eq!(opened, Ok(()), "{what}: project open");
                assert_eq!(studio.doc, written, "{what}: held as written");
            }
        }
        drop(studio);

        // With Meadowbrook valid, open and edited, the map is opened beside it: from File >
        // Open, then as a tab.
        fs::write(root.join(MAIN), &valid).unwrap();
        fs::write(root.join(OTHER), &text).unwrap();
        let other = root.join(OTHER);
        for how in ["map open", "map tab"] {
            let mut studio = edited(root);
            let before = held(&studio);
            let files = (
                fs::read(root.join(MAIN)).unwrap(),
                fs::read(&other).unwrap(),
            );
            let result = if how == "map open" {
                studio.open_scene_from(&other).map_err(|e| e.to_string())
            } else {
                studio.open_project_file(OTHER);
                studio.last_error_banner.clone().map_or(Ok(()), Err)
            };
            match refusal {
                Some(reason) => {
                    let words = if how == "map open" {
                        studio.last_error_banner.clone().unwrap()
                    } else {
                        result.clone().unwrap_err()
                    };
                    let expected = if how == "map open" {
                        format!("Failed to open `{}`: {reason}", other.display())
                    } else {
                        format!("Failed to open {OTHER}: {reason}")
                    };
                    assert_eq!(words, expected, "{what}: {how}");
                    if how == "map open" {
                        assert_eq!(result, Err(reason.to_owned()), "{what}: {how}");
                    }
                    assert!(held(&studio) == before, "{what}: {how} changes nothing");
                    assert_eq!(
                        studio.scene_path,
                        root.join(MAIN),
                        "{what}: {how} stays on the map"
                    );
                }
                None => {
                    assert_eq!(result, Ok(()), "{what}: {how}");
                    assert_eq!(studio.doc, written, "{what}: {how} holds it as written");
                }
            }
            assert_eq!(
                (
                    fs::read(root.join(MAIN)).unwrap(),
                    fs::read(&other).unwrap()
                ),
                files,
                "{what}: {how} writes nothing"
            );
        }

        // Discard reverts the edited map to the file on disk, which has become this one.
        let mut studio = edited(root);
        fs::write(root.join(MAIN), &text).unwrap();
        let before = held(&studio);
        let tab = studio
            .files
            .open_tabs
            .iter()
            .position(|t| matches!(t, OpenTabKind::MapScene { rel_path } if rel_path == MAIN))
            .unwrap();
        studio.force_discard_and_close_tab(tab);
        match refusal {
            Some(reason) => {
                assert_eq!(
                    studio.last_error_banner.as_deref(),
                    Some(
                        format!(
                            "I/O error: Failed restoring map `{}`: {reason}",
                            studio.scene_path.display()
                        )
                        .as_str()
                    ),
                    "{what}: Discard's revert"
                );
                assert!(
                    held(&studio) == before,
                    "{what}: the revert changes nothing"
                );
            }
            None => {
                assert_eq!(studio.last_error_banner, None, "{what}: Discard's revert");
                assert_eq!(studio.doc, written, "{what}: reverted as written");
            }
        }
        assert_eq!(fs::read_to_string(root.join(MAIN)).unwrap(), text);
    }
}

/// A recovery copy that is such a map: Studio's offer and MCP's `session_info` do not offer
/// it, and Studio's recovery and `scene_recover` (previewed or not) refuse it, all in the same
/// words, leaving the unsaved edit, its history and revision, the map file and the copy as they
/// were. A copy that is a valid map, or one with no tile chunks, is offered and recovered by
/// both.
#[test]
fn studio_and_mcp_refuse_the_same_tile_chunks_in_a_recovery_copy() {
    for (what, refusal) in CASES {
        let project = meadowbrook_copy();
        let root = project.path();
        let copy = root.join(COPY);
        let text = map(root, what);
        fs::write(&copy, &text).unwrap();
        let files = (
            fs::read(root.join(MAIN)).unwrap(),
            text.clone().into_bytes(),
        );
        let on_disk = || (fs::read(root.join(MAIN)).unwrap(), fs::read(&copy).unwrap());

        let mut studio = edited(root);
        let before = held(&studio);
        let offer = studio.autosave_recovery();
        let recovered = studio.recover_autosave().map_err(|e| e.to_string());
        match refusal {
            Some(reason) => {
                // Studio names the copy beside the map as it holds it.
                let held_copy = engine_scene::document::autosave_path_for(&studio.scene_path);
                let words = format!("Failed to recover `{}`: {reason}", held_copy.display());
                assert_eq!(offer, Some(Err(words.clone())), "{what}: Studio's offer");
                assert!(!studio.has_autosave_recovery(), "{what}: not offered");
                assert_eq!(recovered, Err(reason.to_owned()), "{what}: Studio recovers");
                assert_eq!(studio.last_error_banner, Some(words), "{what}: Studio says");
                assert!(
                    held(&studio) == before,
                    "{what}: Studio's refusal changes nothing"
                );
            }
            None => {
                assert_eq!(offer, Some(Ok(())), "{what}: Studio's offer");
                assert_eq!(recovered, Ok(()), "{what}: Studio recovers");
                assert_eq!(studio.doc, SceneDocument::from_json(&text).unwrap());
                // The recovery is one more entry on the edited map's history.
                assert_eq!(
                    (studio.undo.revision(), studio.undo.is_dirty()),
                    (before.1 + 1, true)
                );
            }
        }
        assert_eq!(on_disk(), files, "{what}: Studio writes nothing");
        drop(studio);

        let mut c = open(root, true);
        let edit = json!({"op": "tile.paint", "layer": "Collision", "cell": [3, 1], "tile": 8});
        c.call(
            "transaction_apply",
            json!({"expected_revision": "0", "label": "Unsaved", "edits": [edit], "dry_run": false}),
            true,
        );
        let unsaved = session(&mut c);
        assert_eq!(unsaved, (json!("1"), json!(true), json!(1)));
        let offer = c.call("session_info", json!({}), true)["recovery"].clone();
        match refusal {
            Some(reason) => {
                assert_eq!(
                    offer,
                    json!({"copy": COPY, "offered": false, "reason": reason}),
                    "{what}: session_info's offer"
                );
                for dry_run in [true, false] {
                    let v = c.call(
                        "scene_recover",
                        json!({"expected_revision": "1", "dry_run": dry_run}),
                        false,
                    );
                    assert_eq!(
                        (&v["code"], &v["message"]),
                        (&json!("recovery_refused"), &json!(reason)),
                        "{what}: scene_recover (dry run {dry_run})"
                    );
                }
                assert_eq!(
                    session(&mut c),
                    unsaved,
                    "{what}: MCP's refusal changes nothing"
                );
            }
            None => {
                assert_eq!(offer, json!({"copy": COPY, "offered": true}), "{what}");
                let v = c.call(
                    "scene_recover",
                    json!({"expected_revision": "1", "dry_run": false}),
                    true,
                );
                assert_eq!(v["revision"], "2", "{what}: scene_recover");
            }
        }
        assert_eq!(on_disk(), files, "{what}: MCP writes nothing");
    }
}
