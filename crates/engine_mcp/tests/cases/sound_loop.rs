//! `sound_loop` is Studio's loop tab over MCP: it reads, checks and saves loop points with the
//! code the loop tab runs (`engine_sprite::project::sound_loop`, which the tab's load and save
//! call), so both read the same loop from the same sidecar, refuse the same files in the same
//! words, and write nothing on a refusal. The symlinked and unreadable files are Unix only:
//! `std` sets permission bits only there, and a link elsewhere needs a privilege a test cannot
//! count on. The rest runs everywhere.
use super::meadowbrook::{meadowbrook_copy, open};
use engine_sprite::project::sound_loop;
use serde_json::{Value, json};
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::Path;

const TRACK: &str = "sounds/bell.wav";
const SIDE: &str = "sounds/bell.wav.meta.json";
const VOLUME: &str = r#"{"volume_db":-2}"#;
/// The most export reads of a sound, and so of a track the loop tab or `sound_loop` opens.
const TRACK_LIMIT: u64 = 64 << 20;

/// A 16-bit PCM WAV of `frames` silent stereo frames at 8 kHz.
pub(super) fn wav(frames: u32) -> Vec<u8> {
    let data = frames * 4;
    let mut out = Vec::new();
    out.extend(b"RIFF");
    out.extend((36 + data).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(8000u32.to_le_bytes());
    out.extend(32000u32.to_le_bytes());
    out.extend(4u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(data.to_le_bytes());
    out.resize(out.len() + usize::try_from(data).unwrap(), 0);
    out
}

/// Meadowbrook with an eight-frame track and, unless `None`, its sidecar text.
fn project(side: Option<&str>) -> (tempfile::TempDir, std::path::PathBuf) {
    let p = meadowbrook_copy();
    let root = p.path().canonicalize().unwrap();
    fs::create_dir_all(root.join("sounds")).unwrap();
    fs::write(root.join(TRACK), wav(8)).unwrap();
    if let Some(text) = side {
        fs::write(root.join(SIDE), text).unwrap();
    }
    (p, root)
}

fn read(c: &mut super::Client, success: bool) -> Value {
    c.call("sound_loop", json!({"op": "read", "path": TRACK}), success)
}

fn set(c: &mut super::Client, range: [u64; 2], revision: &str, dry_run: bool, ok: bool) -> Value {
    c.call(
        "sound_loop",
        json!({"op": "set", "path": TRACK, "loop": range, "expected_revision": revision, "dry_run": dry_run}),
        ok,
    )
}

/// The sidecar's bytes, or `None` when there is none.
fn side(root: &Path) -> Option<Vec<u8>> {
    fs::read(root.join(SIDE)).ok()
}

/// What Studio's loop tab opens the track with: its loop and frame count.
fn studio(root: &Path) -> ([u64; 2], u64) {
    let track = sound_loop::read(root, TRACK).unwrap();
    (track.range(), track.sound.frames())
}

/// Loop points set over MCP are the ones Studio's loop tab opens with, other metadata is
/// kept, a dry run writes nothing, a stale revision is refused, and undo restores the
/// sidecar's bytes, newest first, removing one the set created.
#[test]
fn loop_points_set_over_mcp_are_the_ones_studio_opens_and_undo_restores_them() {
    let (_p, root) = project(Some(VOLUME));
    let mut c = open(&root, true);
    let first = read(&mut c, true);
    assert_eq!(
        (
            &first["loop"],
            &first["frames"],
            &first["sample_rate"],
            &first["channels"]
        ),
        (&json!([0, 8]), &json!(8), &json!(8000), &json!(2))
    );
    assert_eq!(studio(&root), ([0, 8], 8));
    let rev = first["revision"].as_str().unwrap().to_owned();
    assert_eq!(rev, sound_loop::revision(Some(VOLUME)));

    let plan = set(&mut c, [2, 6], &rev, true, true);
    assert_eq!(
        (&plan["before"], &plan["loop"], &plan["dry_run"]),
        (&json!([0, 8]), &json!([2, 6]), &json!(true))
    );
    assert_eq!(
        side(&root).as_deref(),
        Some(VOLUME.as_bytes()),
        "a dry run writes nothing"
    );

    let done = set(&mut c, [2, 6], &rev, false, true);
    let saved: Value = serde_json::from_slice(&side(&root).unwrap()).unwrap();
    assert_eq!(
        saved,
        json!({"version": 1, "volume_db": -2, "loop_start_samples": 2, "loop_end_samples": 6})
    );
    assert_eq!(studio(&root), ([2, 6], 8), "Studio opens what MCP set");
    let now = read(&mut c, true);
    assert_eq!(
        (&now["loop"], &now["revision"]),
        (&json!([2, 6]), &done["revision"])
    );

    // The old revision no longer matches: refused, nothing written.
    let stale = set(&mut c, [1, 3], &rev, false, false);
    assert_eq!(stale["code"], "revision_conflict");
    assert_eq!(studio(&root), ([2, 6], 8));

    assert_eq!(
        c.call("sound_loop", json!({"op": "undo", "dry_run": true}), true)["dry_run"],
        true
    );
    assert_eq!(studio(&root), ([2, 6], 8), "a dry-run undo writes nothing");
    let undone = c.call("sound_loop", json!({"op": "undo"}), true);
    assert_eq!(undone["revision"], json!(rev));
    assert_eq!(
        side(&root).as_deref(),
        Some(VOLUME.as_bytes()),
        "the bytes come back"
    );
    assert_eq!(
        c.call("sound_loop", json!({"op": "undo"}), false)["code"],
        "nothing_to_undo"
    );

    // A set on a track with no sidecar creates one; undoing it removes it.
    fs::remove_file(root.join(SIDE)).unwrap();
    let none = read(&mut c, true)["revision"].as_str().unwrap().to_owned();
    assert_eq!(none, "none");
    set(&mut c, [0, 4], &none, false, true);
    assert_eq!(studio(&root), ([0, 4], 8));
    c.call("sound_loop", json!({"op": "undo"}), true);
    assert_eq!(side(&root), None);
}

#[test]
fn standalone_discard_and_reload_refuse_preview_and_commit_and_preserve_the_last_save() {
    let (_p, root) = project(Some(VOLUME));
    let mut c = open(&root, true);
    let first = read(&mut c, true);
    let done = set(
        &mut c,
        [2, 6],
        first["revision"].as_str().unwrap(),
        false,
        true,
    );
    let saved = side(&root).unwrap();
    for op in ["discard", "reload"] {
        for dry_run in [true, false] {
            let refused = c.call(
                "sound_loop",
                json!({"op": op, "path": TRACK, "expected_revision": done["revision"], "dry_run": dry_run}),
                false,
            );
            assert_eq!(refused["code"], "sound_loop_not_hosted", "{refused}");
            assert_eq!(side(&root).unwrap(), saved);
        }
    }
    c.call("sound_loop", json!({"op": "undo"}), true);
    assert_eq!(side(&root).as_deref(), Some(VOLUME.as_bytes()));
}

/// Loop points Studio's loop tab saved (its save is `sound_loop::save`), or wrote in seconds,
/// are read over MCP as the tab reads them, and a set over MCP replaces seconds with frames.
#[test]
fn loop_points_studio_saved_are_read_over_mcp() {
    let (_p, root) = project(Some(VOLUME));
    let studio_saved = sound_loop::save(&root, TRACK, Some(VOLUME), [1, 7]).unwrap();
    let mut c = open(&root, true);
    let got = read(&mut c, true);
    assert_eq!(got["loop"], json!([1, 7]));
    assert_eq!(
        got["revision"],
        json!(sound_loop::revision(Some(&studio_saved)))
    );

    fs::write(
        root.join(SIDE),
        r#"{"loop_start_secs":0.0005,"loop_end_secs":0.00075}"#,
    )
    .unwrap();
    let secs = read(&mut c, true);
    assert_eq!(secs["loop"], json!([4, 6]));
    assert_eq!(studio(&root).0, [4, 6]);
    set(
        &mut c,
        [3, 5],
        secs["revision"].as_str().unwrap(),
        false,
        true,
    );
    let saved: Value = serde_json::from_slice(&side(&root).unwrap()).unwrap();
    assert_eq!(
        saved,
        json!({"version": 1, "loop_start_samples": 3, "loop_end_samples": 5})
    );
}

type Make<'a> = &'a dyn Fn(&Path);

/// Every file the loop tab refuses, MCP refuses in the tab's words, for a read and a set alike,
/// and writes nothing: the track, its sidecar and Studio's held-loop recovery file stay as
/// they were. A loop outside the track is refused in the tab's words too.
#[test]
fn refused_tracks_metadata_and_loops_write_nothing() {
    let over = |p: &Path| {
        fs::remove_file(p).ok();
        fs::File::create(p)
            .unwrap()
            .set_len(TRACK_LIMIT + 1)
            .unwrap();
    };
    #[cfg(unix)]
    let real = |p: &Path| {
        let to = p.with_file_name("real.bin");
        fs::rename(p, &to).ok();
        if !to.exists() {
            fs::write(&to, VOLUME).unwrap();
        }
        symlink(to, p).unwrap();
    };
    let folder = |p: &Path| {
        fs::remove_file(p).ok();
        fs::create_dir(p).unwrap();
    };
    #[cfg(unix)]
    let locked = |p: &Path| fs::set_permissions(p, fs::Permissions::from_mode(0o000)).unwrap();
    let cases: Vec<(&str, &str, Make, String)> = vec![
        (
            "track over the limit",
            TRACK,
            &over,
            format!("{TRACK} exceeds the 67108864-byte sprite import limit"),
        ),
        (
            "track missing",
            TRACK,
            &|p| fs::remove_file(p).unwrap(),
            format!("missing or invalid sprite file: {TRACK}"),
        ),
        (
            "track a folder",
            TRACK,
            &folder,
            format!("missing or invalid sprite file: {TRACK}"),
        ),
        #[cfg(unix)]
        (
            "track a symlink",
            TRACK,
            &real,
            format!("sprite project paths may not contain symlinks: {TRACK}"),
        ),
        #[cfg(unix)]
        (
            "track unreadable",
            TRACK,
            &locked,
            format!("{TRACK}: Permission denied (os error 13)"),
        ),
        (
            "metadata over the limit",
            SIDE,
            &|p| {
                let len = u64::try_from(engine_sprite_import::MAX_RECIPE_BYTES).unwrap() + 1;
                fs::File::create(p).unwrap().set_len(len).unwrap();
            },
            format!("{SIDE} exceeds the 1048576-byte sprite import limit"),
        ),
        (
            "metadata malformed",
            SIDE,
            &|p| fs::write(p, "{ x").unwrap(),
            format!("{SIDE}: key must be a string at line 1 column 3"),
        ),
        (
            "metadata not UTF-8",
            SIDE,
            &|p| fs::write(p, [0xff, 0xfe]).unwrap(),
            format!("{SIDE}: expected value at line 1 column 1"),
        ),
        #[cfg(unix)]
        (
            "metadata a symlink",
            SIDE,
            &real,
            format!("sprite project paths may not contain symlinks: {SIDE}"),
        ),
        #[cfg(unix)]
        (
            "metadata unreadable",
            SIDE,
            &locked,
            format!("{SIDE}: Permission denied (os error 13)"),
        ),
    ];
    for (what, file, make, words) in cases {
        let (_p, root) = project(Some(VOLUME));
        let recovery = engine_scene::document::autosave_path_for(&root.join(SIDE));
        fs::write(
            &recovery,
            r#"{"loop_start_samples":1,"loop_end_samples":2}"#,
        )
        .unwrap();
        make(&root.join(file));
        let before = |root: &Path| {
            [TRACK, SIDE].map(|f| {
                fs::symlink_metadata(root.join(f))
                    .ok()
                    .map(|m| (m.len(), m.modified().unwrap()))
            })
        };
        let was = before(&root);
        assert_eq!(
            sound_loop::read(&root, TRACK).err(),
            Some(words.clone()),
            "{what}: the tab's words"
        );
        let mut c = open(&root, true);
        let got = read(&mut c, false);
        assert_eq!(
            (&got["code"], &got["message"]),
            (&json!("sound_loop_refused"), &json!(words)),
            "{what}"
        );
        let refused = set(
            &mut c,
            [1, 3],
            &sound_loop::revision(Some(VOLUME)),
            false,
            false,
        );
        assert_eq!(
            refused["message"],
            json!(words),
            "{what}: a set is refused alike"
        );
        drop(c);
        assert_eq!(before(&root), was, "{what}: nothing written");
        assert_eq!(
            fs::read_to_string(&recovery).unwrap(),
            r#"{"loop_start_samples":1,"loop_end_samples":2}"#,
            "{what}: Studio's held loop stays"
        );
        #[cfg(unix)]
        {
            let p = root.join(file);
            if p.is_file() && !p.is_symlink() {
                fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).unwrap();
            }
        }
    }

    let (_p, root) = project(Some(VOLUME));
    let mut c = open(&root, true);
    let rev = read(&mut c, true)["revision"].as_str().unwrap().to_owned();
    for range in [[6, 2], [3, 3], [0, 9]] {
        let got = set(&mut c, range, &rev, false, false);
        assert_eq!(
            (&got["message"], &got["path"]),
            (
                &json!("Choose a positive loop within the track"),
                &json!("loop")
            ),
            "{range:?}"
        );
    }
    assert_eq!(side(&root).as_deref(), Some(VOLUME.as_bytes()));
    // The whole track and a loop ending on its last frame are good.
    set(&mut c, [0, 8], &rev, true, true);
    set(&mut c, [7, 8], &rev, true, true);
}

/// A read-only session reads and previews loop points but cannot save or undo them, and the
/// tool is discoverable in both, marked read-only where it cannot write.
#[test]
fn a_read_only_session_reads_and_previews_but_cannot_write() {
    let (_p, root) = project(Some(VOLUME));
    let mut c = open(&root, false);
    let tools = c.rpc("tools/list", json!({}));
    let tool = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "sound_loop")
        .cloned()
        .expect("sound_loop is listed");
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    assert!(
        tool["inputSchema"]["properties"]["op"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("discard"))
    );
    let rev = read(&mut c, true)["revision"].as_str().unwrap().to_owned();
    set(&mut c, [2, 6], &rev, true, true);
    assert_eq!(
        set(&mut c, [2, 6], &rev, false, false)["code"],
        "permission_denied"
    );
    assert_eq!(
        c.call("sound_loop", json!({"op": "undo"}), false)["code"],
        "permission_denied"
    );
    assert_eq!(side(&root).as_deref(), Some(VOLUME.as_bytes()));
    let found = c.call("docs_search", json!({"query": "loop tab"}), true);
    assert!(
        found["matches"].as_array().unwrap().iter().any(|hit| {
            hit["tool"] == "sound_loop"
                && hit["details"]
                    .as_str()
                    .is_some_and(|details| details.contains("discard"))
        }),
        "{found}"
    );

    drop(c);
    let mut w = open(&root, true);
    let listed = w.rpc("tools/list", json!({}));
    assert!(listed.to_string().contains(r#""name":"sound_loop""#));
    set(&mut w, [2, 6], &rev, false, true);
    let audit = w.call("history_list", json!({}), true);
    assert!(
        audit
            .to_string()
            .contains("Edit loop points · sounds/bell.wav"),
        "{audit}"
    );
}

/// A sidecar from a newer Patina, including a version past `u32`, is refused over MCP and in
/// Studio's loop tab in the same plain words, and a set leaves it untouched.
#[test]
fn a_newer_sidecar_is_refused_alike_and_left_untouched() {
    for version in ["2", "4294967296"] {
        let text =
            format!(r#"{{"version": {version}, "loop_start_samples": 0, "loop_end_samples": 4}}"#);
        let (_p, root) = project(Some(&text));
        let mut c = open(&root, true);
        let refused = read(&mut c, false);
        let words = format!("saved by a newer Patina (version {version}");
        assert!(refused.to_string().contains(&words), "{refused}");
        let studio = sound_loop::read(&root, TRACK).err().unwrap();
        assert!(studio.contains(&words), "{studio}");
        set(&mut c, [1, 3], "none", false, false);
        assert_eq!(side(&root).as_deref(), Some(text.as_bytes()));
    }
}
