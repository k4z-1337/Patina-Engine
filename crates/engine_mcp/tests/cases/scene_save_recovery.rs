//! `scene_save` and the open map's crash-recovery copy. Studio's map save
//! (`SceneDocument::save_to_path`) writes the map, then clears its recovery copy
//! (`engine_scene::document::clear_map_recovery`); an MCP save does the same, after the same
//! write, so the two leave a project in the same state. A refused save clears nothing.
use super::meadowbrook::{meadowbrook_copy, open};
use engine_editor::StudioState;
use engine_scene::SceneDocument;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

const MAIN: &str = "scenes/meadowbrook.scene.json";
const COPY: &str = "scenes/meadowbrook.scene.json.autosave.json";

/// The map renamed, as a recovery copy's text.
fn renamed(root: &Path) -> String {
    let mut doc = SceneDocument::load_from_path(&root.join(MAIN)).unwrap();
    doc.name = "Meadowbrook Recovered".into();
    doc.to_json_pretty().unwrap()
}

/// One unsaved edit over MCP, at revision 0.
fn edit(c: &mut super::Client) {
    let paint = json!({"op": "tile.paint", "layer": "Collision", "cell": [3, 1], "tile": 8});
    c.call(
        "transaction_apply",
        json!({"expected_revision": "0", "label": "Unsaved", "edits": [paint], "dry_run": false}),
        true,
    );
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

/// Every entry in the project, without MCP's own writer lock: a file's bytes, a link's target
/// (never followed), and anything else (a folder, a FIFO) by its type.
fn files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_owned()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.file_name().is_some_and(|n| n == ".patina-mcp.lock") {
                continue;
            }
            let kind = fs::symlink_metadata(&path).unwrap().file_type();
            let what = if kind.is_symlink() {
                format!("link to {}", fs::read_link(&path).unwrap().display()).into_bytes()
            } else if kind.is_dir() {
                stack.push(path.clone());
                b"folder".to_vec()
            } else if kind.is_file() {
                fs::read(&path).unwrap()
            } else {
                format!("{kind:?}").into_bytes()
            };
            out.insert(path.strip_prefix(root).unwrap().to_owned(), what);
        }
    }
    out
}

/// Studio saving `doc` as the open map of the project at `root`.
fn studio_save(root: &Path, doc: SceneDocument) {
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.open_project_file(MAIN);
    studio.doc = doc;
    studio.save_scene().unwrap();
}

/// A successful MCP save clears the map's recovery copy, as Studio's save of the same map does:
/// both projects end with the same files, byte for byte, and the saved map is the bytes a save
/// writes with no copy beside it. Afterwards nothing is offered, `scene_recover` says there is
/// no copy, and the save reports and audits as before.
#[test]
fn a_successful_mcp_save_clears_the_recovery_copy_as_studios_save_does() {
    let (agent, studio, control) = (meadowbrook_copy(), meadowbrook_copy(), meadowbrook_copy());
    for project in [&agent, &studio] {
        fs::write(project.path().join(COPY), renamed(project.path())).unwrap();
    }

    let mut c = open(agent.path(), true);
    assert_eq!(
        c.call("session_info", json!({}), true)["recovery"],
        json!({"copy": COPY, "offered": true})
    );
    edit(&mut c);
    assert_eq!(
        c.call("scene_save", json!({"expected_revision": "1"}), true),
        json!({"revision": "1", "dirty": false})
    );
    assert!(
        fs::symlink_metadata(agent.path().join(COPY)).is_err(),
        "the copy is cleared"
    );
    assert_eq!(held(&mut c), (json!("1"), json!(false), json!(1)));
    let actions = c.call("history_list", json!({}), true)["actions"].clone();
    let last = actions.as_array().unwrap().last().unwrap().clone();
    assert_eq!(
        (&last["tool"], &last["label"], &last["revision"]),
        (&json!("scene_save"), &json!("Save scene"), &json!("1"))
    );
    assert_eq!(
        c.call("session_info", json!({}), true)["recovery"],
        Value::Null
    );
    let refused = c.call(
        "scene_recover",
        json!({"expected_revision": "1", "dry_run": false}),
        false,
    );
    assert_eq!(
        (&refused["code"], &refused["message"]),
        (
            &json!("recovery_refused"),
            &json!("I/O error: it no longer exists")
        )
    );
    drop(c);

    // The same edit saved with no copy beside the map: the same bytes.
    let mut c = open(control.path(), true);
    edit(&mut c);
    c.call("scene_save", json!({"expected_revision": "1"}), true);
    drop(c);
    let saved = fs::read(agent.path().join(MAIN)).unwrap();
    assert_eq!(saved, fs::read(control.path().join(MAIN)).unwrap());

    // Studio saving the same map, with the same copy beside it.
    studio_save(
        studio.path(),
        SceneDocument::load_from_path(&agent.path().join(MAIN)).unwrap(),
    );
    assert_eq!(
        files(studio.path()),
        files(agent.path()),
        "the same project"
    );
}

/// A save MCP refuses clears nothing: a read session's, one at a stale revision, one over a map
/// changed on disk (which stays as changed), and, where this user cannot write a read-only file,
/// one whose write fails. The map and the copy stay byte for byte, the copy is still offered,
/// and the session keeps its unsaved edit and history. A save that then succeeds clears the
/// copy. A save refused as too large is not set up here: like these, it returns before the
/// write, and the copy is cleared only after it.
#[cfg(unix)]
#[test]
fn a_refused_mcp_save_leaves_the_map_and_its_recovery_copy() {
    use std::os::unix::fs::PermissionsExt;
    let project = meadowbrook_copy();
    let root = project.path();
    let (map_path, copy_path) = (root.join(MAIN), root.join(COPY));
    fs::write(&copy_path, renamed(root)).unwrap();
    let copy = fs::read(&copy_path).unwrap();
    let map = fs::read(&map_path).unwrap();

    let mut c = open(root, true);
    edit(&mut c);
    let unsaved = (json!("1"), json!(true), json!(1));
    let check = |c: &mut super::Client, what: &str| {
        assert_eq!(fs::read(&map_path).unwrap(), map, "{what}: the map stays");
        assert_eq!(
            fs::read(&copy_path).unwrap(),
            copy,
            "{what}: the copy stays"
        );
        assert_eq!(
            c.call("session_info", json!({}), true)["recovery"],
            json!({"copy": COPY, "offered": true}),
            "{what}: still offered"
        );
        assert_eq!(held(c), unsaved, "{what}: the unsaved edit and its history");
    };

    let mut read = open(root, false);
    let v = read.call("scene_save", json!({"expected_revision": "0"}), false);
    assert_eq!(v["code"], "permission_denied");
    drop(read);
    check(&mut c, "a read session");

    let v = c.call("scene_save", json!({"expected_revision": "0"}), false);
    assert_eq!(v["code"], "revision_conflict");
    check(&mut c, "a stale revision");

    let mut changed = map.clone();
    changed.push(b'\n');
    fs::write(&map_path, &changed).unwrap();
    let v = c.call("scene_save", json!({"expected_revision": "1"}), false);
    assert_eq!(v["code"], "external_change");
    assert_eq!(
        fs::read(&map_path).unwrap(),
        changed,
        "the changed map stays"
    );
    assert_eq!(fs::read(&copy_path).unwrap(), copy, "an external change");
    fs::write(&map_path, &map).unwrap();
    check(&mut c, "an external change");

    fs::set_permissions(&map_path, fs::Permissions::from_mode(0o444)).unwrap();
    if fs::OpenOptions::new().write(true).open(&map_path).is_err() {
        let v = c.call("scene_save", json!({"expected_revision": "1"}), false);
        assert_eq!(v["code"], "save_failed", "{v}");
        fs::set_permissions(&map_path, fs::Permissions::from_mode(0o644)).unwrap();
        check(&mut c, "a failed write");
    } else {
        // Running as a user that writes anything: the write cannot be made to fail this way.
        eprintln!("skipped a failed write: this user can write a read-only file");
        fs::set_permissions(&map_path, fs::Permissions::from_mode(0o644)).unwrap();
    }

    c.call("scene_save", json!({"expected_revision": "1"}), true);
    assert!(
        fs::symlink_metadata(&copy_path).is_err(),
        "cleared on success"
    );
}

/// A recovery sibling that is not a plain file is treated as Studio's save treats it, with the
/// same shared rule: a link is removed itself and what it points to stays; a FIFO is removed
/// without being opened; a folder cannot be removed as a file and stays; a dangling link is
/// not seen as a copy and stays. Each is set up in two projects, saved by MCP in one and by
/// Studio in the other, and both end the same.
#[cfg(unix)]
#[test]
fn an_mcp_save_treats_an_odd_recovery_sibling_as_studios_save_does() {
    use std::os::unix::fs::symlink;
    let target = "elsewhere.json";
    for (what, kept) in [
        ("a link to a file", false),
        ("a FIFO", false),
        ("a folder", true),
        ("a dangling link", true),
    ] {
        let (agent, studio) = (meadowbrook_copy(), meadowbrook_copy());
        let linked = renamed(agent.path());
        for project in [&agent, &studio] {
            let root = project.path();
            let copy = root.join(COPY);
            match what {
                "a link to a file" => {
                    fs::write(root.join("scenes").join(target), &linked).unwrap();
                    symlink(target, &copy).unwrap();
                }
                "a FIFO" => {
                    let made = std::process::Command::new("mkfifo").arg(&copy).status();
                    assert!(made.unwrap().success());
                }
                "a folder" => fs::create_dir(&copy).unwrap(),
                _ => symlink("missing.json", &copy).unwrap(),
            }
        }
        let mut c = open(agent.path(), true);
        edit(&mut c);
        c.call("scene_save", json!({"expected_revision": "1"}), true);
        drop(c);
        studio_save(
            studio.path(),
            SceneDocument::load_from_path(&agent.path().join(MAIN)).unwrap(),
        );
        let sibling = |root: &Path| {
            fs::symlink_metadata(root.join(COPY))
                .ok()
                .map(|m| (m.file_type(), fs::read_link(root.join(COPY)).ok()))
        };
        assert_eq!(sibling(agent.path()).is_some(), kept, "{what}: MCP");
        assert_eq!(
            sibling(agent.path()),
            sibling(studio.path()),
            "{what}: as Studio"
        );
        assert_eq!(
            files(agent.path()),
            files(studio.path()),
            "{what}: the same files, a link's target included"
        );
        if what == "a link to a file" {
            let elsewhere = agent.path().join("scenes").join(target);
            assert_eq!(fs::read_to_string(elsewhere).unwrap(), linked);
        }
    }
}

/// A map opened through a link: Studio keeps and clears the recovery copy beside the link it
/// opened, so an MCP save of the link clears the link's own copy, and the copy beside the
/// map it points to, a map of its own, stays byte for byte. MCP and Studio end the same.
#[cfg(unix)]
#[test]
fn an_mcp_save_of_a_linked_map_clears_the_links_own_copy_as_studios_save_does() {
    use std::os::unix::fs::symlink;
    const LINK: &str = "scenes/link.scene.json";
    const LINK_COPY: &str = "scenes/link.scene.json.autosave.json";
    let (agent, studio) = (meadowbrook_copy(), meadowbrook_copy());
    let theirs = renamed(agent.path()).replace("Meadowbrook Recovered", "The map's own copy");
    for project in [&agent, &studio] {
        let root = project.path();
        symlink("meadowbrook.scene.json", root.join(LINK)).unwrap();
        fs::write(root.join(LINK_COPY), renamed(root)).unwrap();
        fs::write(root.join(COPY), &theirs).unwrap();
    }
    let mut c = super::Client::launch(super::command(agent.path(), LINK, true));
    edit(&mut c);
    c.call("scene_save", json!({"expected_revision": "1"}), true);
    drop(c);
    assert!(
        fs::symlink_metadata(agent.path().join(LINK_COPY)).is_err(),
        "the link's copy is cleared"
    );
    assert_eq!(
        fs::read_to_string(agent.path().join(COPY)).unwrap(),
        theirs,
        "the linked map's own copy stays"
    );

    let mut s = StudioState::new_with_sample();
    s.open_project_directory(studio.path()).unwrap();
    // The Files panel does not list a linked map; File > Open opens it by the path given.
    s.open_scene_from(&studio.path().join(LINK)).unwrap();
    assert_eq!(s.scene_path, studio.path().join(LINK));
    s.doc = SceneDocument::load_from_path(&agent.path().join(LINK)).unwrap();
    s.save_scene().unwrap();
    assert_eq!(files(agent.path()), files(studio.path()), "as Studio");
}
