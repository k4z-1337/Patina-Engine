//! The map an MCP session opens is keyed by the one spelling `project_files` lists, however
//! `--scene` or a manifest's `default_scene` spells its path with an empty or `.` segment: one
//! `project_files` row, the active map's trash refusal, rename planning, recovery and save all
//! follow it, as they do through the plain spelling. Studio keys a manifest's default map alike.
use super::meadowbrook::meadowbrook_copy;
use engine_scene::SceneDocument;
use serde_json::{Value, json};
use std::path::Path;

const MAIN: &str = "scenes/meadowbrook.scene.json";
const SECOND: &str = "scenes/second.scene.json";
const TRASHED_OPEN_MAP: &str = "Cannot delete the currently active map scene.";

/// The recovery copy of the map `map`.
fn copy_of(map: &str) -> String {
    format!("{map}.autosave.json")
}

/// Meadowbrook with a second map, `scenes/second.scene.json` (a copy of the first), and a
/// recovery copy of each map renamed "Recovered".
fn project() -> tempfile::TempDir {
    let project = meadowbrook_copy();
    let root = project.path();
    std::fs::copy(root.join(MAIN), root.join(SECOND)).unwrap();
    let mut doc = SceneDocument::load_from_path(&root.join(MAIN)).unwrap();
    doc.name = "Recovered".into();
    for map in [MAIN, SECOND] {
        std::fs::write(root.join(copy_of(map)), doc.to_json_pretty().unwrap()).unwrap();
    }
    project
}

/// The name of the map at `map` on disk.
fn name_on_disk(root: &Path, map: &str) -> Value {
    json!(SceneDocument::load_from_path(&root.join(map)).unwrap().name)
}

/// The project's manifest naming `named` as its default scene in place of the main map.
fn name_default(root: &Path, named: &str) {
    let manifest = root.join("patina.project.json");
    let text = std::fs::read_to_string(&manifest).unwrap();
    let text = text.replace(&format!("\"{MAIN}\""), &format!("\"{named}\""));
    assert!(text.contains(named));
    std::fs::write(&manifest, text).unwrap();
}

/// A `project_file_edit` dry run's result, whether it succeeded or was refused.
fn file_edit(c: &mut super::Client, op: Value) -> (Value, Value) {
    let mut args = op;
    args["expected_revision"] = json!("0");
    args["dry_run"] = json!(true);
    let r = c.rpc(
        "tools/call",
        json!({"name": "project_file_edit", "arguments": args}),
    );
    (
        r["result"]["isError"].clone(),
        r["result"]["structuredContent"].clone(),
    )
}

/// Everything a session on `root` opened as `scene` (or, with `None`, the manifest's default
/// map), the map `map`, says about it: its key and recovery offer, the `project_files`
/// listing, a dry-run trash of the map's file and rename of the guide script, recovering the
/// copy and saving the map; then on disk, the name of each map and whether the copy is left.
fn session(root: &Path, scene: Option<&str>, map: &str) -> Vec<(&'static str, Value)> {
    let command = match scene {
        Some(scene) => super::command(root, scene, true),
        None => {
            let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
            command
                .arg("--stdio")
                .arg("--project")
                .arg(root)
                .arg("--write");
            command
        }
    };
    let mut c = super::Client::launch(command);
    let info = c.call("session_info", json!({}), true);
    let listing = c.call("project_files", json!({"limit": 200}), true);
    let trash = file_edit(&mut c, json!({"op": "trash", "path": map}));
    let rename = file_edit(
        &mut c,
        json!({"op": "rename", "path": "behaviors/guide.pscript", "new_name": "mentor"}),
    );
    let recovered = c.call(
        "scene_recover",
        json!({"expected_revision": "0", "dry_run": false}),
        true,
    );
    let saved = c.call(
        "scene_save",
        json!({"expected_revision": recovered["revision"]}),
        true,
    );
    drop(c);
    vec![
        ("scene", info["scene"].clone()),
        ("recovery", info["recovery"].clone()),
        ("project_files", listing),
        ("trash", json!([trash.0, trash.1])),
        ("rename", json!([rename.0, rename.1])),
        ("recovered", recovered),
        ("saved", saved),
        ("main map name", name_on_disk(root, MAIN)),
        ("second map name", name_on_disk(root, SECOND)),
        ("copy left", json!(root.join(copy_of(map)).exists())),
    ]
}

/// The value named `key` in a session's record.
fn field<'a>(record: &'a [(&str, Value)], key: &str) -> &'a Value {
    &record.iter().find(|(k, _)| *k == key).unwrap().1
}

/// The `*.scene.json` paths a `project_files` listing gives.
fn listed_maps(listing: &Value) -> Vec<String> {
    listing["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["path"].as_str().unwrap().to_owned())
        .filter(|p| engine_scene::project_path::has_scene_json_suffix(p))
        .collect()
}

/// `--scene` through an empty or `.` segment opens the map as its plain spelling does. It used
/// to key the map as written (`./scenes/meadowbrook.scene.json`, say): `project_files` listed
/// the map twice, a dry-run trash of its own file was not refused, and a script rename was
/// refused for a recovery copy whose path had the `.` segment.
#[test]
fn a_scene_spelled_with_a_dot_or_empty_segment_opens_as_its_plain_spelling_does() {
    let plain = project();
    let expected = session(plain.path(), Some(MAIN), MAIN);
    assert_eq!(field(&expected, "scene"), MAIN);
    assert_eq!(
        field(&expected, "recovery"),
        &json!({"copy": copy_of(MAIN), "offered": true})
    );
    assert_eq!(
        listed_maps(field(&expected, "project_files")),
        [MAIN, SECOND]
    );
    let trash = field(&expected, "trash");
    assert_eq!(trash[0], true);
    assert_eq!(trash[1]["message"], TRASHED_OPEN_MAP);
    let rename = field(&expected, "rename");
    assert_eq!(rename[0], false);
    assert_eq!(rename[1]["scene"], MAIN);
    assert_eq!(field(&expected, "main map name"), "Recovered");
    assert_ne!(field(&expected, "second map name"), "Recovered");
    assert_eq!(field(&expected, "copy left"), false);

    for spelled in [
        "./scenes/meadowbrook.scene.json",
        "scenes/./meadowbrook.scene.json",
        "scenes//meadowbrook.scene.json",
        ".//scenes/.//meadowbrook.scene.json",
    ] {
        let project = project();
        let got = session(project.path(), Some(spelled), MAIN);
        for ((key, want), (_, value)) in expected.iter().zip(&got) {
            assert_eq!(value, want, "{spelled}: {key}");
        }
    }

    // Through a link to the map's folder, a `.` segment is dropped too, and the map keeps the
    // link's spelling, as that spelling does ([`other_scene_paths_open_as_before`]).
    #[cfg(unix)]
    {
        let project = project();
        let root = project.path();
        std::os::unix::fs::symlink(root.join("scenes"), root.join("levels")).unwrap();
        let mut c = super::Client::launch(super::command(
            root,
            "./levels/./meadowbrook.scene.json",
            false,
        ));
        let info = c.call("session_info", json!({}), true);
        assert_eq!(info["scene"], "levels/meadowbrook.scene.json");
    }
}

/// A manifest whose `default_scene` (here the second map, so Studio's fallback map is not it)
/// has an empty or `.` segment between names, which its plain names check lets through: MCP,
/// opened with no `--scene`, keys the map as `project_files` lists it, as for the plain name,
/// and Studio holds it under that key and spelling, one Files row, refusing to trash it.
#[test]
fn a_manifest_default_scene_with_a_dot_or_empty_segment_is_keyed_as_files_lists_it() {
    let plain = project();
    name_default(plain.path(), SECOND);
    let expected = session(plain.path(), None, SECOND);
    assert_eq!(field(&expected, "scene"), SECOND);
    assert_eq!(field(&expected, "trash")[1]["message"], TRASHED_OPEN_MAP);
    assert_eq!(field(&expected, "second map name"), "Recovered");
    assert_ne!(field(&expected, "main map name"), "Recovered");
    for named in ["scenes/./second.scene.json", "scenes//second.scene.json"] {
        let project = project();
        let root = project.path();
        name_default(root, named);

        let mut studio = engine_editor::StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        let tabs: Vec<&str> = studio
            .files
            .open_tabs
            .iter()
            .map(|t| t.canonical_path())
            .collect();
        assert_eq!(tabs, [SECOND], "{named}");
        // Compared as text: path equality would skip the segments.
        assert_eq!(
            studio.scene_path.to_string_lossy(),
            root.join(SECOND).to_string_lossy(),
            "{named}"
        );
        let rows: Vec<&str> = studio
            .files
            .entries
            .values()
            .map(|e| e.rel_path.as_str())
            .filter(|p| engine_scene::project_path::has_scene_json_suffix(p))
            .collect();
        assert_eq!(rows, [MAIN, SECOND], "{named}");
        assert_eq!(
            studio.trash_project_file(SECOND).map_err(|e| e.to_string()),
            Err(format!("I/O error: {TRASHED_OPEN_MAP}")),
            "{named}"
        );
        drop(studio);

        let got = session(root, None, SECOND);
        for ((key, want), (_, value)) in expected.iter().zip(&got) {
            assert_eq!(value, want, "{named}: {key}");
        }
    }
}

/// The scenes MCP refuses, and the spellings it keeps as written, are as before: a `..`
/// segment and a map or folder that resolves outside the project are refused in the same
/// words, a missing map and a separator after the file name fail (Studio opens its fallback
/// map for such a manifest), another map is keyed as itself (and the main map's file can be
/// trashed), a map file that is itself a link keeps its own name, and a map reached through a
/// link to a folder inside the project keeps the link's spelling (Studio holds a manifest's
/// map named that way under it too).
#[cfg(unix)]
#[test]
fn other_scene_paths_open_as_before() {
    let refused = |root: &Path, scene: &str| {
        let out = super::command(root, scene, true)
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .output()
            .unwrap();
        assert!(!out.status.success(), "{scene}");
        String::from_utf8_lossy(&out.stderr).trim().to_owned()
    };
    let project = project();
    let root = project.path();
    let outside = tempfile::tempdir().unwrap();
    std::fs::copy(
        root.join(MAIN),
        outside.path().join("meadowbrook.scene.json"),
    )
    .unwrap();
    std::os::unix::fs::symlink(outside.path(), root.join("out")).unwrap();
    std::os::unix::fs::symlink(root.join("scenes"), root.join("levels")).unwrap();
    std::os::unix::fs::symlink(root, root.join("inner")).unwrap();
    std::os::unix::fs::symlink(
        "meadowbrook.scene.json",
        root.join("scenes/link.scene.json"),
    )
    .unwrap();
    let words = "Error: \"scene must be a relative *.scene.json inside the project\"";
    for scene in [
        "scenes/../scenes/meadowbrook.scene.json",
        "../meadowbrook.scene.json",
        "./../scenes/meadowbrook.scene.json",
    ] {
        assert_eq!(refused(root, scene), words, "{scene}");
    }
    assert_eq!(
        refused(root, "out/meadowbrook.scene.json"),
        "Error: \"scene resolves outside the project\""
    );
    assert!(
        refused(root, "./scenes/gone.scene.json").contains("No such file or directory"),
        "a missing map"
    );
    for scene in [
        "scenes/meadowbrook.scene.json/",
        "scenes/meadowbrook.scene.json/.",
    ] {
        assert!(
            refused(root, scene).contains("Not a directory"),
            "{scene}: a separator after the file name"
        );
    }

    let opened = |scene: &str| {
        let mut c = super::Client::launch(super::command(root, scene, false));
        let key = c.call("session_info", json!({}), true)["scene"].clone();
        let maps = listed_maps(&c.call("project_files", json!({"limit": 200}), true));
        let trash = file_edit(&mut c, json!({"op": "trash", "path": MAIN}));
        (key, maps, trash.1["message"].clone())
    };
    let (key, maps, trash) = opened(SECOND);
    assert_eq!(key, SECOND);
    assert_eq!(maps, [MAIN, SECOND]);
    assert_eq!(trash, Value::Null, "another map's file can be trashed");
    for scene in [
        "scenes/link.scene.json",
        "levels/meadowbrook.scene.json",
        "inner/scenes/meadowbrook.scene.json",
    ] {
        let (key, maps, trash) = opened(scene);
        assert_eq!(key, scene);
        assert_eq!(maps, [scene, MAIN, SECOND]);
        assert_eq!(trash, Value::Null, "{scene}");
    }

    // Studio holds a manifest's map named through a link to its folder under the link's name.
    name_default(root, "levels/meadowbrook.scene.json");
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    assert_eq!(
        studio.scene_path.to_string_lossy(),
        root.join("levels/meadowbrook.scene.json").to_string_lossy()
    );
    // A manifest naming the second map with a separator after its file name: Studio opens its
    // fallback map, as for a default scene the project lacks.
    let manifest = root.join("patina.project.json");
    let text = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(
        &manifest,
        text.replace(
            "\"levels/meadowbrook.scene.json\"",
            &format!("\"{SECOND}/\""),
        ),
    )
    .unwrap();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    assert_eq!(
        studio.scene_path.to_string_lossy(),
        root.join(MAIN).to_string_lossy()
    );
}

#[test]
fn document_open_preview_alias_and_invalid_targets_leave_the_binding_intact() {
    let p = project();
    let root = p.path();
    let mut c = super::Client::launch(super::command(root, MAIN, false));
    let open = |path: &str, dry_run: bool| json!({"op":"open","expected_revision":"0","path":path,"dry_run":dry_run});
    let before = c.call("session_info", json!({}), true);
    let preview = c.call("project_file_edit", open(SECOND, true), true);
    assert_eq!(preview["changed"], true);
    assert_eq!(preview["scene"], SECOND);
    assert_eq!(
        c.call("project_file_edit", open(SECOND, false), false)["code"],
        "permission_denied"
    );
    assert_eq!(c.call("session_info", json!({}), true), before);
    drop(c);
    let mut c = super::Client::launch(super::command(root, MAIN, true));
    let before = c.call("session_info", json!({}), true);
    let alias = c.call(
        "project_file_edit",
        open("scenes/./meadowbrook.scene.json", false),
        true,
    );
    assert_eq!(alias["changed"], false);
    assert_eq!(alias["revision"], "0");
    assert_eq!(alias["scene"], MAIN);
    let bytes = std::fs::read(root.join(MAIN)).unwrap();
    let recovery = std::fs::read(root.join(copy_of(SECOND))).unwrap();
    std::fs::write(root.join(SECOND), b"{").unwrap();
    for path in [
        SECOND,
        "../outside.scene.json",
        "scenes",
        "patina.project.json",
    ] {
        let err = c.call("project_file_edit", open(path, false), false);
        assert_eq!(err["code"], "document_invalid", "{err}");
        assert!(!err.to_string().contains(root.to_str().unwrap()));
    }
    std::fs::File::create(root.join(SECOND))
        .unwrap()
        .set_len(32 * 1024 * 1024 + 1)
        .unwrap();
    assert_eq!(
        c.call("project_file_edit", open(SECOND, true), false)["code"],
        "document_invalid"
    );
    assert_eq!(c.call("session_info", json!({}), true), before);
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), bytes);
    assert_eq!(std::fs::read(root.join(copy_of(SECOND))).unwrap(), recovery);
}

#[cfg(unix)]
#[test]
fn document_open_resolves_aliases_and_refuses_escape() {
    let p = project();
    let other = project();
    let root = p.path();
    let alias = "scenes/alias.scene.json";
    std::os::unix::fs::symlink(root.join(MAIN), root.join(alias)).unwrap();
    let mut c = super::Client::launch(super::command(root, MAIN, true));
    let args = json!({"op":"open","path":alias,"expected_revision":"0","dry_run":false});
    assert_eq!(
        c.call("project_file_edit", args.clone(), true)["changed"],
        false
    );
    std::fs::remove_file(root.join(alias)).unwrap();
    std::os::unix::fs::symlink(other.path().join(SECOND), root.join(alias)).unwrap();
    assert_eq!(
        c.call("project_file_edit", args, false)["code"],
        "document_invalid"
    );
    assert_eq!(c.call("session_info", json!({}), true)["scene"], MAIN);
}

#[cfg(unix)]
#[test]
fn document_open_refuses_ambiguous_project_keys() {
    let p = project();
    let root = p.path();
    let bad = r"scenes\second.scene.json";
    std::fs::copy(root.join(SECOND), root.join(bad)).unwrap();
    let mut c = super::Client::launch(super::command(root, MAIN, true));
    let args = json!({"op":"open","path":bad,"expected_revision":"0","dry_run":false});
    assert_eq!(
        c.call("project_file_edit", args, false)["code"],
        "document_invalid"
    );
    assert_eq!(c.call("session_info", json!({}), true)["scene"], MAIN);
}

#[test]
fn document_open_preserves_a_running_pair_until_explicit_stop() {
    let root = tempfile::tempdir().unwrap();
    for name in ["map.scene.json", "other.scene.json"] {
        SceneDocument::new_template(name, 16)
            .save_to_path(&root.path().join(name))
            .unwrap();
    }
    let mut c = super::Client::with_permissions(root.path(), true, true);
    let pair = |revision: &str, op: &str| json!({"op":"pair","commands":[{"op":op}],"expected_revision":revision,"dry_run":false});
    c.call("net_preset", pair("0", "start"), true);
    let read = json!({"op":"pair_status"});
    let status = c.call("net_preset", read.clone(), true);
    let open =
        |dry| json!({"op":"open","path":"other.scene.json","expected_revision":"0","dry_run":dry});
    for dry in [true, false] {
        assert_eq!(
            c.call("project_file_edit", open(dry), false)["code"],
            "document_busy"
        );
        assert_eq!(c.call("net_preset", read.clone(), true), status);
    }
    c.call("net_preset", pair("1", "stop"), true);
    c.call("project_file_edit", open(false), true);
    assert_eq!(c.call("net_preset", read, true)["revision"], "0");
}

#[test]
fn document_open_recovery_save_and_undo_follow_only_the_target() {
    let p = project();
    let root = p.path();
    let original =
        [MAIN.to_owned(), copy_of(MAIN)].map(|path| std::fs::read(root.join(path)).unwrap());
    let mut c = super::Client::launch(super::command(root, MAIN, true));
    let opened = c.call(
        "project_file_edit",
        json!({"op":"open","path":SECOND,"expected_revision":"0","dry_run":false}),
        true,
    );
    let info = c.call("session_info", json!({}), true);
    assert_eq!(info["recovery"], opened["recovery"]);
    assert_eq!(info["recovery"]["copy"], copy_of(SECOND));
    assert_eq!(info["recovery"]["offered"], true);
    let recover = c.call(
        "scene_recover",
        json!({"expected_revision":opened["revision"],"dry_run":false}),
        true,
    );
    let undone = c.call(
        "undo",
        json!({"expected_revision":recover["revision"]}),
        true,
    );
    let redone = c.call(
        "redo",
        json!({"expected_revision":undone["revision"]}),
        true,
    );
    c.call(
        "scene_save",
        json!({"expected_revision":redone["revision"]}),
        true,
    );
    assert_eq!(name_on_disk(root, SECOND), "Recovered");
    assert!(!root.join(copy_of(SECOND)).exists());
    assert_eq!(
        original,
        [MAIN.to_owned(), copy_of(MAIN)].map(|path| std::fs::read(root.join(path)).unwrap())
    );
    assert!(engine_scene::project::take_writer_lock(root).is_err());
    let back = c.call(
        "project_file_edit",
        json!({"op":"open","path":MAIN,
        "expected_revision":redone["revision"],"dry_run":false}),
        true,
    );
    assert_eq!(back["recovery"]["copy"], copy_of(MAIN));
    assert_eq!(c.call("history_list", json!({}), true)["undo_count"], 0);
}
