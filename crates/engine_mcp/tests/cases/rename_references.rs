//! A script rename re-points every project map, in Studio and over MCP alike: the maps a host
//! holds as unsaved scene edits, every other map rewritten on disk, and Undo File Action puts all
//! of them back. A map that cannot be read or parsed refuses the rename and nothing changes.
use super::Client;
use super::meadowbrook::{meadowbrook_copy, open};
use engine_editor::StudioState;
use engine_scene::SceneSdkError;
use engine_scene::file_ops;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

const GUIDE: &str = "behaviors/guide.pscript";
const MENTOR: &str = "behaviors/mentor.pscript";
const MAIN: &str = "scenes/meadowbrook.scene.json";
const NORTH: &str = "scenes/north.scene.json";
const SOUTH: &str = "scenes/south.scene.json";

/// Meadowbrook with two more maps whose Rowan (entity 2) uses `guide.pscript` too.
fn three_maps() -> (tempfile::TempDir, std::path::PathBuf) {
    let project = meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    let main = std::fs::read_to_string(root.join(MAIN)).unwrap();
    std::fs::write(root.join(NORTH), &main).unwrap();
    std::fs::write(root.join(SOUTH), &main).unwrap();
    (project, root)
}

/// Every file under `root` with its bytes, except the MCP writer lock.
pub(super) fn tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                stack.push(path);
            } else if kind.is_file() && entry.file_name() != ".patina-mcp.lock" {
                let rel = path
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, std::fs::read(&path).unwrap());
            }
        }
    }
    out
}

/// The paths whose bytes differ between two trees.
pub(super) fn differ(a: &BTreeMap<String, Vec<u8>>, b: &BTreeMap<String, Vec<u8>>) -> Vec<String> {
    let mut paths: Vec<String> = a.keys().chain(b.keys()).cloned().collect();
    paths.sort();
    paths.dedup();
    paths.retain(|p| a.get(p) != b.get(p));
    paths
}

fn on_disk(root: &Path, map: &str) -> String {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(root.join(map)).unwrap()).unwrap();
    v["entities"]["2"]["components"]["patina.behavior"]["asset"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// Studio on the project with Meadowbrook open and North open in another tab.
fn studio(root: &Path) -> StudioState {
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(root).unwrap();
    s.open_project_file(NORTH);
    s.open_project_file(MAIN);
    assert_eq!(s.files.open_tabs.len(), 2);
    s
}

/// Rowan's script in `map` as Studio holds it, switching tabs to read it and back.
fn in_studio(s: &mut StudioState, map: &str) -> String {
    s.open_project_file(map);
    let asset =
        s.doc.entities[&engine_scene::SceneEntityId(2)].components["patina.behavior"]["asset"]
            .as_str()
            .unwrap()
            .to_owned();
    s.open_project_file(MAIN);
    asset
}

fn studio_save(s: &mut StudioState, map: &str) {
    s.open_project_file(map);
    s.save_scene().unwrap();
    s.open_project_file(MAIN);
}

/// `(map, entities, on disk)` for each map, from MCP's result or Studio's preview.
fn mcp_maps(out: &Value) -> Vec<(String, Vec<String>, bool)> {
    out["maps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            let ids = m["entities"].as_array().unwrap();
            (
                m["map"].as_str().unwrap().to_owned(),
                ids.iter().map(|i| i.as_str().unwrap().to_owned()).collect(),
                m["on_disk"] == true,
            )
        })
        .collect()
}

fn studio_maps(
    maps: &[engine_scene::project_files::MapReferences],
) -> Vec<(String, Vec<String>, bool)> {
    maps.iter()
        .map(|m| {
            (
                m.map.clone(),
                m.entities.iter().map(u64::to_string).collect(),
                m.disk.is_some(),
            )
        })
        .collect()
}

fn entry(map: &str, on_disk: bool) -> (String, Vec<String>, bool) {
    (map.to_owned(), vec!["2".to_owned()], on_disk)
}

fn edit(c: &mut Client, rev: &mut u64, op: Value, ok: bool) -> Value {
    let mut args = op;
    args["expected_revision"] = json!(rev.to_string());
    args["dry_run"] = json!(false);
    let out = c.call("project_file_edit", args, ok);
    if ok {
        *rev = out["revision"].as_str().unwrap().parse().unwrap();
    }
    out
}

fn rename() -> Value {
    json!({"op":"rename","path":GUIDE,"new_name":"mentor"})
}

#[test]
fn a_script_rename_repoints_every_map_in_studio_and_over_mcp_and_undo_puts_them_back() {
    let ((_a, ra), (_b, rb)) = (three_maps(), three_maps());
    let original = tree(&rb);
    let south = String::from_utf8(original[SOUTH].clone()).unwrap();
    let mut s = studio(&ra);
    let mut c = open(&rb, true);

    // The dry run lists every map and reference and changes nothing. Studio holds North in a
    // tab, so it gets an unsaved edit there; MCP holds only its open map.
    let preview = file_ops::preview_references(&mut s, GUIDE, MENTOR).unwrap();
    assert_eq!(
        studio_maps(&preview.maps),
        [entry(MAIN, false), entry(NORTH, false), entry(SOUTH, true)]
    );
    let plan = c.call(
        "project_file_edit",
        json!({"expected_revision":"0","dry_run":true,"op":"rename","path":GUIDE,"new_name":"mentor"}),
        true,
    );
    assert_eq!(
        mcp_maps(&plan),
        [entry(MAIN, false), entry(NORTH, true), entry(SOUTH, true)]
    );
    assert_eq!(plan["references"], json!(["2"]));
    assert_eq!(tree(&ra), original);
    assert_eq!(differ(&tree(&rb), &original), Vec::<String>::new());
    assert!(!s.is_project_path_dirty(NORTH));

    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    let renamed = edit(&mut c, &mut rev, rename(), true);
    assert_eq!(mcp_maps(&renamed), mcp_maps(&plan));
    // The maps a host holds are re-pointed as unsaved scene edits, one undo step each.
    assert!(s.is_project_path_dirty(MAIN) && s.is_project_path_dirty(NORTH));
    assert_eq!(in_studio(&mut s, NORTH), MENTOR);
    assert_eq!(in_studio(&mut s, MAIN), MENTOR);
    assert_eq!(
        on_disk(&ra, NORTH),
        GUIDE,
        "Studio saves nothing behind the user's back"
    );
    assert_eq!(on_disk(&ra, MAIN), GUIDE);
    assert_eq!(on_disk(&rb, MAIN), GUIDE);
    assert_eq!(c.call("session_info", json!({}), true)["dirty"], true);
    // Every other map is rewritten on disk, in the references' text only.
    let rewritten = south.replace(&format!("\"{GUIDE}\""), &format!("\"{MENTOR}\""));
    assert_ne!(rewritten, south);
    for root in [&ra, &rb] {
        assert_eq!(
            std::fs::read_to_string(root.join(SOUTH)).unwrap(),
            rewritten
        );
    }
    assert_eq!(std::fs::read_to_string(rb.join(NORTH)).unwrap(), rewritten);
    // The same files on both, but for North, which Studio holds unsaved: the same reference.
    assert_eq!(differ(&tree(&ra), &tree(&rb)), [NORTH]);
    assert_eq!(in_studio(&mut s, NORTH), on_disk(&rb, NORTH));
    let listing = |s: &StudioState| -> Vec<String> { s.files.entries.keys().cloned().collect() };
    let mcp_listing: Vec<String> = c.call("project_files", json!({}), true)["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["path"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(mcp_listing, listing(&s));

    // Undo File Action re-points every map back on both.
    let summary = s.undo_file_operation().unwrap();
    let undone = edit(&mut c, &mut rev, json!({"op":"undo"}), true);
    assert_eq!(undone["summary"].as_str(), summary.as_deref());
    assert_eq!(in_studio(&mut s, MAIN), GUIDE);
    assert_eq!(in_studio(&mut s, NORTH), GUIDE);
    // A map rewritten on disk and unchanged since gets its bytes back: both projects are the
    // template again, byte for byte.
    assert_eq!(differ(&tree(&ra), &original), Vec::<String>::new());
    assert_eq!(differ(&tree(&rb), &original), Vec::<String>::new());
    // Studio's saved map points back too.
    studio_save(&mut s, NORTH);
    assert_eq!(on_disk(&ra, NORTH), GUIDE);
}

#[test]
fn undo_re_points_a_map_edited_since_and_keeps_the_edit() {
    let ((_a, ra), (_b, rb)) = (three_maps(), three_maps());
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    edit(&mut c, &mut rev, rename(), true);
    // Someone edits South after the rename wrote it.
    for root in [&ra, &rb] {
        let text = std::fs::read_to_string(root.join(SOUTH)).unwrap();
        let edited = text.replace("\"Meadowbrook Sample\"", "\"South Edited\"");
        assert_ne!(edited, text);
        std::fs::write(root.join(SOUTH), edited).unwrap();
    }
    s.undo_file_operation().unwrap();
    edit(&mut c, &mut rev, json!({"op":"undo"}), true);
    for root in [&ra, &rb] {
        assert_eq!(on_disk(root, SOUTH), GUIDE);
        assert!(
            std::fs::read_to_string(root.join(SOUTH))
                .unwrap()
                .contains("\"South Edited\"")
        );
    }
    assert_eq!(tree(&ra)[SOUTH], tree(&rb)[SOUTH]);
}

/// Whether Studio and MCP refused the rename with `code` naming `map`, changing nothing.
fn refused_alike(ra: &Path, rb: &Path, code: &str, map: &str) {
    let (before_a, before_b) = (tree(ra), tree(rb));
    let mut s = studio(ra);
    let mut c = open(rb, true);
    let mut rev = 0;
    let preview = c.call(
        "project_file_edit",
        json!({"expected_revision":"0","dry_run":true,"op":"rename","path":GUIDE,"new_name":"mentor"}),
        false,
    );
    assert_eq!(preview["code"], code, "{preview}");
    let out = edit(&mut c, &mut rev, rename(), false);
    assert_eq!(out["code"], code, "{out}");
    assert_eq!(out["map"], map);
    assert!(out["message"].as_str().unwrap().contains(map), "{out}");
    match s.rename_project_file(GUIDE, "mentor") {
        Err(SceneSdkError::MapReference {
            code: got, map: m, ..
        }) => {
            assert_eq!((got, m.as_str()), (code, map));
        }
        other => panic!("Studio did not refuse: {other:?}"),
    }
    assert!(s.last_error_banner.as_deref().unwrap().contains(map));
    // Nothing changed: files, open maps, undo records.
    assert_eq!(tree(ra), before_a);
    assert_eq!(tree(rb), before_b);
    assert!(!s.is_project_path_dirty(MAIN) && !s.is_project_path_dirty(NORTH));
    assert_eq!(in_studio(&mut s, NORTH), GUIDE);
    assert!(s.files.file_undo_stack.is_empty());
    assert_eq!(c.call("session_info", json!({}), true)["dirty"], false);
    assert_eq!(
        c.call("project_files", json!({}), true)["undo"],
        Value::Null
    );
}

#[test]
fn a_map_that_mentions_the_script_but_cannot_be_parsed_refuses_the_rename() {
    let ((_a, ra), (_b, rb)) = (three_maps(), three_maps());
    for root in [&ra, &rb] {
        std::fs::write(root.join(SOUTH), format!("{{\"half written\": \"{GUIDE}\"")).unwrap();
    }
    refused_alike(&ra, &rb, file_ops::MAP_UNPARSEABLE, SOUTH);
}

#[test]
fn a_map_from_a_newer_patina_is_never_rewritten() {
    let ((_a, ra), (_b, rb)) = (three_maps(), three_maps());
    for root in [&ra, &rb] {
        let text = std::fs::read_to_string(root.join(SOUTH)).unwrap();
        let newer = text.replacen(
            &format!("\"schema_version\": {}", engine_scene::SCENE_SCHEMA_VERSION),
            "\"schema_version\": 99",
            1,
        );
        assert_ne!(newer, text);
        std::fs::write(root.join(SOUTH), newer).unwrap();
    }
    refused_alike(&ra, &rb, file_ops::MAP_UNPARSEABLE, SOUTH);
}

#[cfg(unix)]
#[test]
fn a_map_that_cannot_be_read_refuses_the_rename() {
    use std::os::unix::fs::PermissionsExt;
    let ((_a, ra), (_b, rb)) = (three_maps(), three_maps());
    for root in [&ra, &rb] {
        std::fs::set_permissions(root.join(SOUTH), std::fs::Permissions::from_mode(0o000)).unwrap();
    }
    if std::fs::read(ra.join(SOUTH)).is_ok() {
        eprintln!("skipped: this user can read a file with no permissions");
        return;
    }
    let refuse = || {
        // `tree` reads every file, so compare after giving the permission back.
        let mut s = studio(&ra);
        let mut c = open(&rb, true);
        let mut rev = 0;
        let out = edit(&mut c, &mut rev, rename(), false);
        assert_eq!(out["code"], file_ops::MAP_UNREADABLE, "{out}");
        assert!(matches!(
            s.rename_project_file(GUIDE, "mentor"),
            Err(SceneSdkError::MapReference {
                code: file_ops::MAP_UNREADABLE,
                ..
            })
        ));
        assert!(!s.is_project_path_dirty(MAIN) && s.files.file_undo_stack.is_empty());
    };
    refuse();
    for root in [&ra, &rb] {
        std::fs::set_permissions(root.join(SOUTH), std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(root.join(GUIDE).is_file(), "the script did not move");
        assert_eq!(on_disk(root, NORTH), GUIDE);
        assert_eq!(on_disk(root, SOUTH), GUIDE);
    }
}

#[test]
fn a_broken_map_that_does_not_mention_the_script_does_not_block_it() {
    let ((_a, ra), (_b, rb)) = (three_maps(), three_maps());
    for root in [&ra, &rb] {
        std::fs::write(root.join(SOUTH), "{ not a scene").unwrap();
    }
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    let out = edit(&mut c, &mut rev, rename(), true);
    assert_eq!(mcp_maps(&out), [entry(MAIN, false), entry(NORTH, true)]);
    for root in [&ra, &rb] {
        assert_eq!(
            std::fs::read_to_string(root.join(SOUTH)).unwrap(),
            "{ not a scene"
        );
    }
}
