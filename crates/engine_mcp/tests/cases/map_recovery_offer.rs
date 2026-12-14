//! The open map's crash-recovery copy, as Studio offers it and as MCP's `session_info` reports
//! it: one judgement (`engine_scene::document::map_recovery_offer`), so both say the same, in the
//! same words, and neither touches the copy.
#[cfg(unix)]
use super::meadowbrook::{meadowbrook_copy, open};
#[cfg(unix)]
use engine_editor::StudioState;
#[cfg(unix)]
use serde_json::{Value, json};
#[cfg(unix)]
use std::fs;

#[cfg(unix)]
const MAIN: &str = "scenes/meadowbrook.scene.json";
#[cfg(unix)]
const COPY: &str = "scenes/meadowbrook.scene.json.autosave.json";

/// No copy; a good one and one of exactly 32 MiB, offered; and each copy recovering would
/// refuse, not offered, with the reason recovering gives. Studio's reason is MCP's, word for
/// word, and asking leaves the copy byte for byte.
#[cfg(unix)]
#[test]
fn studio_and_mcp_say_alike_whether_a_map_recovery_copy_is_offered() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let project = meadowbrook_copy();
    let root = project.path();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.open_project_file(MAIN);
    let mut c = open(root, false);
    let copy = root.join(COPY);
    let mcp = |c: &mut super::Client| c.call("session_info", json!({}), true)["recovery"].clone();

    assert_eq!(mcp(&mut c), Value::Null, "no copy");
    assert_eq!(studio.autosave_recovery(), None, "no copy");

    let map = fs::read_to_string(root.join(MAIN)).unwrap();
    let good = map.clone();
    let limit = usize::try_from(engine_scene::document::MAX_MAP_RECOVERY_BYTES).unwrap();
    let padded = |len: usize| {
        let mut text = good.clone();
        text.extend(std::iter::repeat_n(' ', len - good.len()));
        text
    };
    for (what, len) in [("a good copy", good.len()), ("exactly 32 MiB", limit)] {
        fs::write(&copy, padded(len)).unwrap();
        assert_eq!(
            mcp(&mut c),
            json!({"copy": COPY, "offered": true}),
            "{what}"
        );
        assert_eq!(studio.autosave_recovery(), Some(Ok(())), "{what}");
        assert_eq!(fs::read_to_string(&copy).unwrap(), padded(len), "{what}");
    }

    let refused = [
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
    ];
    for (what, reason) in refused {
        if fs::symlink_metadata(&copy).is_ok_and(|m| m.is_dir()) {
            fs::remove_dir(&copy).unwrap();
        } else {
            let _ = fs::remove_file(&copy);
        }
        match what {
            "over the limit" => fs::write(&copy, padded(limit + 1)).unwrap(),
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
            "not UTF-8" => fs::write(&copy, [0xff, 0xfe]).unwrap(),
            "not a scene" => fs::write(&copy, b"broken JSON").unwrap(),
            _ => {
                fs::write(&copy, &good).unwrap();
                fs::set_permissions(&copy, fs::Permissions::from_mode(0o000)).unwrap();
                if fs::read(&copy).is_ok() {
                    // Running as a user that reads anything: nothing to judge.
                    continue;
                }
            }
        }
        let state = |p: &std::path::Path| {
            let m = fs::symlink_metadata(p).unwrap();
            (
                m.len(),
                m.modified().unwrap(),
                m.file_type(),
                fs::read_link(p).ok(),
            )
        };
        let before = state(&copy);
        assert_eq!(
            mcp(&mut c),
            json!({"copy": COPY, "offered": false, "reason": reason}),
            "{what}"
        );
        let studio_copy = engine_scene::document::autosave_path_for(&studio.scene_path);
        let said = format!("Failed to recover `{}`: {reason}", studio_copy.display());
        assert_eq!(studio.autosave_recovery(), Some(Err(said)), "{what}");
        assert!(!studio.has_autosave_recovery(), "{what}");
        assert_eq!(state(&copy), before, "{what}: the copy stays");
        if what == "unreadable" {
            fs::set_permissions(&copy, fs::Permissions::from_mode(0o644)).unwrap();
            assert_eq!(
                fs::read_to_string(&copy).unwrap(),
                good,
                "{what}: byte for byte"
            );
        }
        if what == "not a scene" {
            assert_eq!(
                fs::read(&copy).unwrap(),
                b"broken JSON",
                "{what}: byte for byte"
            );
        }
    }
}
