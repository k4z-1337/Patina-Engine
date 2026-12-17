//! `scene_recover`: Studio's Recover Crash Autosave over MCP. The copy is read again when
//! recovering, with the read Studio's recovery uses (`engine_scene::document::recover_map`),
//! and installed as one undoable entry (`RecoverMapCommand`), as Studio does. A refusal is in
//! recovery's own words and changes nothing; the copy is never written.
use super::meadowbrook::{meadowbrook_copy, open};
use engine_editor::StudioState;
use engine_scene::SceneDocument;
use serde_json::{Value, json};
use std::{fs, path::Path};

const MAIN: &str = "scenes/meadowbrook.scene.json";
const COPY: &str = "scenes/meadowbrook.scene.json.autosave.json";

/// The map renamed, as a recovery copy's text.
fn renamed(root: &Path) -> String {
    let mut doc = SceneDocument::load_from_path(&root.join(MAIN)).unwrap();
    doc.name = "Meadowbrook Recovered".into();
    doc.to_json_pretty().unwrap()
}

fn recover(c: &mut super::Client, revision: &str, dry_run: bool, success: bool) -> Value {
    c.call(
        "scene_recover",
        json!({"expected_revision": revision, "dry_run": dry_run}),
        success,
    )
}

/// What the session holds: revision, unsaved state and history depth.
fn held(c: &mut super::Client) -> (Value, Value, Value) {
    let info = c.call("session_info", json!({}), true);
    let history = c.call("history_list", json!({}), true);
    (
        info["revision"].clone(),
        info["dirty"].clone(),
        history["undo_count"].clone(),
    )
}

/// A good copy recovered over MCP is exactly Studio's recovery of it, as one undoable entry: a
/// read session may preview but not recover, a preview changes nothing, the revision advances
/// (so one from before is refused), the audit log records it, undo brings the map back and redo
/// recovers again. The copy and the map file stay byte for byte until the map is saved, and
/// the save then clears the copy.
#[test]
fn mcp_recovers_a_map_copy_as_studio_does_as_one_undoable_entry() {
    let project = meadowbrook_copy();
    let root = project.path();
    let copy = root.join(COPY);
    fs::write(&copy, renamed(root)).unwrap();
    let (copy_bytes, map_bytes) = (fs::read(&copy).unwrap(), fs::read(root.join(MAIN)).unwrap());

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.open_project_file(MAIN);
    studio.recover_autosave().unwrap();
    let studio_doc = studio.doc.clone();
    drop(studio);

    let mut read = open(root, false);
    assert_eq!(
        recover(&mut read, "0", false, false)["code"],
        "permission_denied"
    );
    assert_eq!(
        recover(&mut read, "0", true, true),
        json!({"dry_run": true, "revision": "0", "copy": COPY})
    );
    drop(read);

    let mut c = open(root, true);
    assert_eq!(
        recover(&mut c, "0", true, true),
        json!({"dry_run": true, "revision": "0", "copy": COPY})
    );
    assert_eq!(
        held(&mut c),
        (json!("0"), json!(false), json!(0)),
        "a preview"
    );
    assert_eq!(
        recover(&mut c, "0", false, true),
        json!({"dry_run": false, "revision": "1", "dirty": true, "copy": COPY})
    );
    assert_eq!(held(&mut c), (json!("1"), json!(true), json!(1)));
    assert_eq!(fs::read(&copy).unwrap(), copy_bytes, "the copy stays");
    assert_eq!(
        fs::read(root.join(MAIN)).unwrap(),
        map_bytes,
        "the map stays"
    );

    for tool in ["undo", "scene_save"] {
        let v = c.call(tool, json!({"expected_revision": "0"}), false);
        assert_eq!(
            v["code"], "revision_conflict",
            "{tool}: a revision from before"
        );
    }
    assert_eq!(
        recover(&mut c, "0", false, false)["code"],
        "revision_conflict"
    );
    let actions = c.call("history_list", json!({}), true)["actions"].clone();
    let last = actions.as_array().unwrap().last().unwrap().clone();
    assert_eq!(
        (&last["tool"], &last["label"], &last["revision"]),
        (
            &json!("scene_recover"),
            &json!("Recover crash autosave"),
            &json!("1")
        )
    );

    let undone = c.call("undo", json!({"expected_revision": "1"}), true);
    assert_eq!(
        (&undone["label"], &undone["revision"]),
        (&json!("Recover crash autosave"), &json!("2"))
    );
    assert!(undone["entry"].is_string(), "{undone}");
    assert_eq!(
        held(&mut c),
        (json!("2"), json!(false), json!(0)),
        "the map as it was"
    );
    assert_eq!(
        c.call("redo", json!({"expected_revision": "2"}), true)["revision"],
        "3"
    );
    assert_eq!(held(&mut c), (json!("3"), json!(true), json!(1)));
    c.call("scene_save", json!({"expected_revision": "3"}), true);
    assert_eq!(
        SceneDocument::load_from_path(&root.join(MAIN)).unwrap(),
        studio_doc,
        "Studio's recovery, exactly"
    );
    // Saving clears the copy, as Studio's save does (hub #2734).
    assert!(
        fs::symlink_metadata(&copy).is_err(),
        "the save clears the copy"
    );
}

/// Each copy recovery refuses is refused over MCP in recovery's words, previewed or not, and
/// nothing changes: not the unsaved edit and its history, not the map file, not the copy (byte
/// for byte; a folder and a FIFO by type, length and time). Also a copy that was offered and
/// then changed, which recovery reads again; and one whose tile chunks are not 16 by 16, which
/// Studio and MCP both refuse, as both refuse to open such a map. session_info's
/// `recovery` reports each refusal in the same words, so it never offers what MCP refuses.
#[cfg(unix)]
#[test]
fn mcp_refuses_a_copy_recovery_refuses_and_changes_nothing() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let project = meadowbrook_copy();
    let root = project.path();
    let copy = root.join(COPY);
    let good = renamed(root);
    let limit = usize::try_from(engine_scene::document::MAX_MAP_RECOVERY_BYTES).unwrap();
    let mut bad_chunk = SceneDocument::load_from_path(&root.join(MAIN)).unwrap();
    let layer = bad_chunk
        .tile_layers
        .iter_mut()
        .find(|l| !l.chunks.is_empty())
        .expect("a painted layer");
    let layer_name = layer.name.clone();
    layer.chunks.values_mut().next().unwrap().pop();
    let bad_chunk = bad_chunk.to_json_pretty().unwrap();

    let mut c = open(root, true);
    let edit = json!({"op": "tile.paint", "layer": "Collision", "cell": [3, 1], "tile": 8});
    c.call(
        "transaction_apply",
        json!({"expected_revision": "0", "label": "Unsaved", "edits": [edit], "dry_run": false}),
        true,
    );
    let unsaved = held(&mut c);
    assert_eq!(unsaved, (json!("1"), json!(true), json!(1)));
    let map = fs::read(root.join(MAIN)).unwrap();

    let chunk_reason = format!("invalid tile chunk length in {layer_name}");
    let cases = [
        ("no copy", "I/O error: it no longer exists"),
        (
            "over the limit",
            "I/O error: it is larger than 33554432 bytes",
        ),
        ("a folder", "I/O error: it is not a regular file"),
        ("a symlink", "I/O error: it is not a regular file"),
        ("a FIFO", "I/O error: it is not a regular file"),
        ("not UTF-8", "I/O error: stream did not contain valid UTF-8"),
        (
            "not a scene",
            "JSON error: expected value at line 1 column 1",
        ),
        ("unreadable", "I/O error: Permission denied (os error 13)"),
        (
            "changed after it was offered",
            "JSON error: expected value at line 1 column 1",
        ),
        ("tile chunks not 16 by 16", chunk_reason.as_str()),
    ];
    for (what, reason) in cases {
        if fs::symlink_metadata(&copy).is_ok_and(|m| m.is_dir()) {
            fs::remove_dir(&copy).unwrap();
        } else {
            let _ = fs::remove_file(&copy);
        }
        let mut bytes: Option<Vec<u8>> = None;
        match what {
            "no copy" => {}
            "over the limit" => {
                let mut text = good.clone();
                text.extend(std::iter::repeat_n(' ', limit + 1 - good.len()));
                fs::write(&copy, &text).unwrap();
                bytes = Some(text.into_bytes());
            }
            "a folder" => fs::create_dir(&copy).unwrap(),
            "a symlink" => {
                let real = root.join("scenes/elsewhere.json");
                fs::write(&real, &good).unwrap();
                symlink(real, &copy).unwrap();
            }
            "a FIFO" => {
                let made = std::process::Command::new("mkfifo").arg(&copy).status();
                assert!(made.unwrap().success());
            }
            "not UTF-8" => {
                fs::write(&copy, [0xff, 0xfe]).unwrap();
                bytes = Some(vec![0xff, 0xfe]);
            }
            "not a scene" => {
                fs::write(&copy, b"broken JSON").unwrap();
                bytes = Some(b"broken JSON".to_vec());
            }
            "unreadable" => {
                fs::write(&copy, &good).unwrap();
                fs::set_permissions(&copy, fs::Permissions::from_mode(0o000)).unwrap();
                if fs::read(&copy).is_ok() {
                    // Running as a user that reads anything: nothing to refuse.
                    continue;
                }
            }
            "changed after it was offered" => {
                fs::write(&copy, &good).unwrap();
                let offer = c.call("session_info", json!({}), true)["recovery"].clone();
                assert_eq!(offer, json!({"copy": COPY, "offered": true}));
                fs::write(&copy, b"broken JSON").unwrap();
                bytes = Some(b"broken JSON".to_vec());
            }
            _ => {
                fs::write(&copy, &bad_chunk).unwrap();
                bytes = Some(bad_chunk.clone().into_bytes());
                let mut studio = StudioState::new_with_sample();
                studio.open_project_directory(root).unwrap();
                studio.open_project_file(MAIN);
                let refused = studio.recover_autosave().unwrap_err();
                assert_eq!(refused.to_string(), reason, "Studio refuses it too");
            }
        }
        let state = |p: &Path| {
            fs::symlink_metadata(p).ok().map(|m| {
                (
                    m.len(),
                    m.modified().unwrap(),
                    m.file_type(),
                    fs::read_link(p).ok(),
                )
            })
        };
        let before = state(&copy);
        for dry_run in [true, false] {
            let v = recover(&mut c, "1", dry_run, false);
            assert_eq!(
                v,
                json!({"code": "recovery_refused", "message": reason, "path": "scene",
                    "hint": "Read session_info's recovery; replace or remove the copy on disk, then try again.",
                    "copy": COPY, "offender":"scene", "mutated":false,
                    "expected":"a readable autosave for this unchanged scene", "got":reason,
                    "alternatives":["a readable autosave for this unchanged scene"],
                    "repair":{"tool":"session_info","arguments":{}}}),
                "{what} (dry run {dry_run})"
            );
        }
        // session_info's offer is the same judgement, in the same words.
        let offer = c.call("session_info", json!({}), true)["recovery"].clone();
        let judged = if what == "no copy" {
            Value::Null
        } else {
            json!({"copy": COPY, "offered": false, "reason": reason})
        };
        assert_eq!(offer, judged, "{what}: session_info's recovery");
        assert_eq!(
            held(&mut c),
            unsaved,
            "{what}: the unsaved edit and its history"
        );
        assert_eq!(
            fs::read(root.join(MAIN)).unwrap(),
            map,
            "{what}: the map stays"
        );
        assert_eq!(state(&copy), before, "{what}: the copy stays");
        if what == "unreadable" {
            fs::set_permissions(&copy, fs::Permissions::from_mode(0o644)).unwrap();
            bytes = Some(good.clone().into_bytes());
        }
        if let Some(bytes) = bytes {
            assert!(fs::read(&copy).unwrap() == bytes, "{what}: byte for byte");
        }
    }
}
