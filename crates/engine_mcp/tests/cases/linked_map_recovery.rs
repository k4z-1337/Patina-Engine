//! A map opened through a link, and its crash-recovery copy. Studio keeps, offers, recovers
//! and clears the copy beside the map as it opened it (`scene_path`), a link included; MCP's
//! `session_info`, `scene_recover` and `scene_save` use the same path, the map as opened, and
//! never the copy beside the map the link points to, which belongs to that map.
#![cfg(unix)]
use super::meadowbrook::meadowbrook_copy;
use engine_editor::StudioState;
use engine_scene::SceneDocument;
use serde_json::{Value, json};
use std::{fs, os::unix::fs::symlink, path::Path};

const MAIN: &str = "scenes/meadowbrook.scene.json";
const MAIN_COPY: &str = "scenes/meadowbrook.scene.json.autosave.json";
const LINK: &str = "scenes/link.scene.json";
const LINK_COPY: &str = "scenes/link.scene.json.autosave.json";

/// The map renamed `name`, as a recovery copy's text.
fn named(root: &Path, name: &str) -> String {
    let mut doc = SceneDocument::load_from_path(&root.join(MAIN)).unwrap();
    doc.name = name.into();
    doc.to_json_pretty().unwrap()
}

/// A project with `scenes/link.scene.json` linking to the map, and the given copies: beside
/// the link (`link`) and beside the map it points to (`main`).
fn linked(link: Option<&str>, main: Option<&str>) -> tempfile::TempDir {
    let project = meadowbrook_copy();
    let root = project.path();
    symlink("meadowbrook.scene.json", root.join(LINK)).unwrap();
    if let Some(text) = link {
        fs::write(root.join(LINK_COPY), text).unwrap();
    }
    if let Some(text) = main {
        fs::write(root.join(MAIN_COPY), text).unwrap();
    }
    project
}

fn open_link(root: &Path) -> super::Client {
    super::Client::launch(super::command(root, LINK, true))
}

fn recovery(c: &mut super::Client) -> Value {
    c.call("session_info", json!({}), true)["recovery"].clone()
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

/// Studio opening the link with File > Open (its Files panel does not list a linked map).
fn studio_on_link(root: &Path) -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.open_scene_from(&root.join(LINK)).unwrap();
    assert_eq!(studio.scene_path, root.join(LINK));
    studio
}

/// With a copy beside the link and another beside the map it points to, MCP names, offers and
/// recovers the link's copy, as Studio does for the same state, and leaves the other map's copy
/// byte for byte. Recovery is still one undoable entry. Saving then clears the link's copy, and
/// the other map's copy is not offered in its place.
#[test]
fn mcp_offers_and_recovers_the_links_own_copy_as_studio_does() {
    let probe = meadowbrook_copy();
    let (theirs, ours) = (
        named(probe.path(), "The map's own copy"),
        named(probe.path(), "The link's copy"),
    );
    let project = linked(Some(&ours), Some(&theirs));
    let root = project.path();

    let mut studio = studio_on_link(root);
    assert_eq!(studio.autosave_recovery(), Some(Ok(())));
    studio.recover_autosave().unwrap();
    assert_eq!(studio.doc.name, "The link's copy");
    let studio_doc = studio.doc.clone();
    drop(studio);

    let mut c = open_link(root);
    assert_eq!(
        recovery(&mut c),
        json!({"copy": LINK_COPY, "offered": true})
    );
    assert_eq!(
        c.call(
            "scene_recover",
            json!({"expected_revision": "0", "dry_run": false}),
            true
        ),
        json!({"dry_run": false, "revision": "1", "dirty": true, "copy": LINK_COPY})
    );
    assert_eq!(
        c.call("undo", json!({"expected_revision": "1"}), true)["revision"],
        "2"
    );
    assert_eq!(held(&mut c), (json!("2"), json!(false), json!(0)));
    assert_eq!(
        c.call("redo", json!({"expected_revision": "2"}), true)["revision"],
        "3"
    );
    assert_eq!(fs::read_to_string(root.join(LINK_COPY)).unwrap(), ours);
    assert_eq!(fs::read_to_string(root.join(MAIN_COPY)).unwrap(), theirs);

    c.call("scene_save", json!({"expected_revision": "3"}), true);
    assert_eq!(
        SceneDocument::load_from_path(&root.join(LINK)).unwrap(),
        studio_doc,
        "the link's copy, exactly as Studio recovered it"
    );
    assert!(fs::symlink_metadata(root.join(LINK_COPY)).is_err());
    assert_eq!(fs::read_to_string(root.join(MAIN_COPY)).unwrap(), theirs);
    assert_eq!(
        recovery(&mut c),
        Value::Null,
        "the other map's copy is not offered"
    );
}

/// With only one of the two copies present, MCP offers what Studio offers for the same state:
/// the link's copy alone is offered and recovered; the other map's copy alone is not the link's,
/// so nothing is offered, `scene_recover` says there is no copy, and nothing changes.
#[test]
fn with_one_copy_mcp_offers_what_studio_offers() {
    let probe = meadowbrook_copy();
    let text = named(probe.path(), "A copy");

    let project = linked(Some(&text), None);
    let root = project.path();
    assert_eq!(studio_on_link(root).autosave_recovery(), Some(Ok(())));
    let mut c = open_link(root);
    assert_eq!(
        recovery(&mut c),
        json!({"copy": LINK_COPY, "offered": true})
    );
    c.call(
        "scene_recover",
        json!({"expected_revision": "0", "dry_run": false}),
        true,
    );
    drop(c);

    let project = linked(None, Some(&text));
    let root = project.path();
    assert_eq!(studio_on_link(root).autosave_recovery(), None);
    let mut c = open_link(root);
    assert_eq!(recovery(&mut c), Value::Null);
    let v = c.call(
        "scene_recover",
        json!({"expected_revision": "0", "dry_run": false}),
        false,
    );
    assert_eq!(
        (&v["code"], &v["message"], &v["copy"]),
        (
            &json!("recovery_refused"),
            &json!("I/O error: it no longer exists"),
            &json!(LINK_COPY)
        )
    );
    assert_eq!(held(&mut c), (json!("0"), json!(false), json!(0)));
    assert_eq!(fs::read_to_string(root.join(MAIN_COPY)).unwrap(), text);
}

/// A link's copy recovery refuses is refused in recovery's words, even with a good copy beside
/// the map the link points to, and nothing changes: the unsaved edit and its history, the map,
/// and both copies byte for byte. Studio refuses the same copy in the same words. That covers
/// one that is not a scene, one over the limit, and one changed after it was offered.
#[test]
fn a_links_copy_recovery_refuses_is_refused_with_the_other_copy_untouched() {
    let probe = meadowbrook_copy();
    let good = named(probe.path(), "The map's own copy");
    let limit = usize::try_from(engine_scene::document::MAX_MAP_RECOVERY_BYTES).unwrap();
    let mut over = named(probe.path(), "Too big");
    over.extend(std::iter::repeat_n(' ', limit + 1 - over.len()));
    for (what, reason) in [
        (
            "not a scene",
            "JSON error: expected value at line 1 column 1",
        ),
        (
            "over the limit",
            "I/O error: it is larger than 33554432 bytes",
        ),
        (
            "changed after it was offered",
            "JSON error: expected value at line 1 column 1",
        ),
    ] {
        let first = match what {
            "not a scene" => "broken JSON",
            "over the limit" => over.as_str(),
            _ => good.as_str(),
        };
        let project = linked(Some(first), Some(&good));
        let root = project.path();
        let mut c = open_link(root);
        let paint = json!({"op": "tile.paint", "layer": "Collision", "cell": [3, 1], "tile": 8});
        c.call(
            "transaction_apply",
            json!({"expected_revision": "0", "label": "Unsaved", "edits": [paint], "dry_run": false}),
            true,
        );
        if what == "changed after it was offered" {
            assert_eq!(
                recovery(&mut c),
                json!({"copy": LINK_COPY, "offered": true})
            );
            fs::write(root.join(LINK_COPY), "broken JSON").unwrap();
        }
        let (map, link_copy) = (
            fs::read(root.join(MAIN)).unwrap(),
            fs::read(root.join(LINK_COPY)).unwrap(),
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
                "{what}"
            );
        }
        assert_eq!(
            recovery(&mut c),
            json!({"copy": LINK_COPY, "offered": false, "reason": reason}),
            "{what}"
        );
        assert_eq!(held(&mut c), (json!("1"), json!(true), json!(1)), "{what}");
        assert_eq!(fs::read(root.join(MAIN)).unwrap(), map, "{what}: the map");
        assert!(
            fs::read(root.join(LINK_COPY)).unwrap() == link_copy,
            "{what}: the link's copy"
        );
        assert_eq!(
            fs::read_to_string(root.join(MAIN_COPY)).unwrap(),
            good,
            "{what}: the other copy"
        );
        drop(c);
        let studio = studio_on_link(root);
        assert_eq!(
            studio.autosave_recovery(),
            Some(Err(format!(
                "Failed to recover `{}`: {reason}",
                root.join(LINK_COPY).display()
            ))),
            "{what}: Studio"
        );
    }
}

/// A scene whose folder leads out of the project through a link is refused when opened, as a
/// scene that resolves outside it is, even when the map it names links back inside: its copy,
/// beside the map as opened, would be outside the project, and MCP never reads, recovers or
/// removes a file there.
#[test]
fn a_scene_whose_folder_leads_outside_the_project_is_not_opened() {
    let project = meadowbrook_copy();
    let root = project.path();
    let outside = tempfile::tempdir().unwrap();
    symlink(root.join(MAIN), outside.path().join("map.scene.json")).unwrap();
    let copy = outside.path().join("map.scene.json.autosave.json");
    fs::write(&copy, named(root, "Outside the project")).unwrap();
    symlink(outside.path(), root.join("away")).unwrap();
    let before = fs::read(&copy).unwrap();

    let mut cmd = super::command(root, "away/map.scene.json", true);
    let out = cmd.stdin(std::process::Stdio::null()).output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(
        stderr.contains("scene resolves outside the project"),
        "{stderr}"
    );
    assert_eq!(fs::read(&copy).unwrap(), before, "the outside file stays");
}

/// A folder link in the scene's path retargeted after the session opened, to a folder holding
/// a map of the same name and its own copy: in the project (another map), or outside it (with a
/// link back to the opened map, so the map itself still resolves the same). MCP follows links
/// again on each use, so it notices. It offers nothing, `scene_recover` and `scene_save` are
/// refused as a scene changed on disk, and nothing is read in, written or removed: the session
/// keeps its unsaved edit and history, and the map and both copies stay byte for byte.
#[test]
fn a_folder_link_retargeted_after_opening_reads_recovers_and_removes_nothing() {
    const OPENED: &str = "levels/meadowbrook.scene.json";
    const OPENED_COPY: &str = "levels/meadowbrook.scene.json.autosave.json";
    const CHANGED: &str = "The launched scene on disk changed since opening or saving";
    for into in [
        "another folder in the project",
        "a folder outside the project",
    ] {
        let project = meadowbrook_copy();
        let root = project.path();
        let outside = tempfile::tempdir().unwrap();
        let (ours, theirs) = (
            named(root, "The opened map's copy"),
            named(root, "Another map's copy"),
        );
        fs::write(root.join(MAIN_COPY), &ours).unwrap();
        symlink("scenes", root.join("levels")).unwrap();
        let elsewhere = if into.contains("outside") {
            symlink(
                root.join(MAIN),
                outside.path().join("meadowbrook.scene.json"),
            )
            .unwrap();
            outside.path().to_owned()
        } else {
            let other = root.join("other");
            fs::create_dir(&other).unwrap();
            fs::copy(root.join(MAIN), other.join("meadowbrook.scene.json")).unwrap();
            other
        };
        let their_copy = elsewhere.join("meadowbrook.scene.json.autosave.json");
        fs::write(&their_copy, &theirs).unwrap();

        let mut c = super::Client::launch(super::command(root, OPENED, true));
        assert_eq!(
            recovery(&mut c),
            json!({"copy": OPENED_COPY, "offered": true}),
            "{into}"
        );
        let paint = json!({"op": "tile.paint", "layer": "Collision", "cell": [3, 1], "tile": 8});
        c.call(
            "transaction_apply",
            json!({"expected_revision": "0", "label": "Unsaved", "edits": [paint], "dry_run": false}),
            true,
        );
        fs::remove_file(root.join("levels")).unwrap();
        symlink(&elsewhere, root.join("levels")).unwrap();
        let map = fs::read(root.join(MAIN)).unwrap();

        assert_eq!(
            recovery(&mut c),
            json!({"copy": OPENED_COPY, "offered": false, "reason": CHANGED}),
            "{into}"
        );
        for dry_run in [true, false] {
            let v = c.call(
                "scene_recover",
                json!({"expected_revision": "1", "dry_run": dry_run}),
                false,
            );
            assert_eq!(
                (&v["code"], &v["message"]),
                (&json!("recovery_refused"), &json!(CHANGED)),
                "{into}"
            );
        }
        let v = c.call("scene_save", json!({"expected_revision": "1"}), false);
        assert_eq!(
            (&v["code"], &v["message"]),
            (&json!("external_change"), &json!(CHANGED)),
            "{into}"
        );
        assert_eq!(held(&mut c), (json!("1"), json!(true), json!(1)), "{into}");
        assert_eq!(fs::read(root.join(MAIN)).unwrap(), map, "{into}: the map");
        assert_eq!(
            fs::read_to_string(root.join(MAIN_COPY)).unwrap(),
            ours,
            "{into}"
        );
        assert_eq!(fs::read_to_string(&their_copy).unwrap(), theirs, "{into}");
    }
}
