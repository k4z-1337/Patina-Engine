//! A script rename re-points the prefabs that use it, in Studio and over MCP alike: prefab files
//! rewritten on disk in the reference's text only, a prefab Studio holds as a draft re-pointed in
//! memory and left unsaved, and Undo File Action puts them all back. A prefab that cannot be read
//! or parsed refuses the rename and nothing changes.
use super::Client;
use super::meadowbrook::{meadowbrook_copy, open};
use super::rename_references::{differ, tree};
use engine_editor::{CommandAction, StudioState};
use engine_scene::file_ops;
use engine_scene::project_files::ScriptReferences;
use engine_scene::{PrefabDocument, SceneEntityId, SceneSdkError};
use serde_json::{Value, json};
use std::path::Path;

pub(super) const GUIDE: &str = "behaviors/guide.pscript";
pub(super) const MENTOR: &str = "behaviors/mentor.pscript";
pub(super) const MAIN: &str = "scenes/meadowbrook.scene.json";
/// A prefab file Studio does not hold; entity 12 in the open map is an instance of it.
pub(super) const KIT: &str = "prefabs/guide_kit.prefab.json";
/// A prefab file Studio holds as a draft (its tab is open).
pub(super) const HELD: &str = "prefabs/held_kit.prefab.json";

/// A prefab using `GUIDE`, with a key this Patina does not know, written as Patina writes it.
pub(super) fn kit(id: &str) -> String {
    let v = json!({
        "schema_version": engine_scene::PREFAB_SCHEMA_VERSION, "prefab_id": id, "display_name": "Guide Kit",
        "category": "Characters", "thumbnail": null,
        "components": {
            "engine.name": {"value": "Kit"},
            "patina.behavior": {"asset": GUIDE}
        },
        "x_tool": {"made_by": "prefab-kit", "rev": [1, 2]}
    });
    PrefabDocument::from_json(&v.to_string())
        .unwrap()
        .to_json_pretty()
        .unwrap()
}

/// Meadowbrook with two prefab files that use `guide.pscript`, and an instance of the first
/// (entity 12) in the open map that takes its script from the prefab.
pub(super) fn with_prefabs() -> (tempfile::TempDir, std::path::PathBuf) {
    let project = meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    std::fs::create_dir_all(root.join("prefabs")).unwrap();
    std::fs::write(root.join(KIT), kit("npc.guide_kit")).unwrap();
    std::fs::write(root.join(HELD), kit("npc.held_kit")).unwrap();
    let mut map: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
    map["entities"]["12"] = json!({"id": 12, "prefab": "npc.guide_kit",
        "components": {"engine.transform": {"xy": [-96.0, 32.0]}}});
    map["next_entity_id"] = json!(13);
    std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&map).unwrap()).unwrap();
    (project, root)
}

fn asset(text: &str) -> String {
    let v: Value = serde_json::from_str(text).unwrap();
    v["components"]["patina.behavior"]["asset"]
        .as_str()
        .unwrap()
        .to_owned()
}

fn on_disk(root: &Path, rel: &str) -> String {
    asset(&std::fs::read_to_string(root.join(rel)).unwrap())
}

/// `text` with its reference to `GUIDE` pointed at `to`, and nothing else.
fn pointed(text: &str, to: &str) -> String {
    let out = text.replace(&format!("\"{GUIDE}\""), &format!("\"{to}\""));
    assert_ne!(out, text);
    out
}

/// Studio on the project with the held prefab open in a tab and Meadowbrook active.
fn studio(root: &Path) -> StudioState {
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(root).unwrap();
    s.open_project_file(HELD);
    s.open_project_file(MAIN);
    s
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

/// `(prefab, on disk)` for each prefab, from MCP's result or Studio's preview.
fn mcp_prefabs(out: &Value) -> Vec<(String, bool)> {
    out["prefabs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            (
                p["prefab"].as_str().unwrap().to_owned(),
                p["on_disk"] == true,
            )
        })
        .collect()
}

fn studio_prefabs(found: &ScriptReferences) -> Vec<(String, bool)> {
    found
        .prefabs
        .iter()
        .map(|p| (p.prefab.clone(), p.disk.is_some()))
        .collect()
}

fn listed(entries: &[(&str, bool)]) -> Vec<(String, bool)> {
    entries.iter().map(|(p, d)| ((*p).to_owned(), *d)).collect()
}

/// The script entity 12, an instance of the kit, resolves in Studio.
fn instance_script(s: &StudioState) -> String {
    s.doc.entities[&SceneEntityId(12)]
        .resolve_components(&s.registry, &s.prefabs)
        .unwrap()["patina.behavior"]["asset"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// Save the held prefab's draft in Studio, as Save does with its tab active.
fn save_held(s: &mut StudioState) {
    s.open_project_file(HELD);
    s.execute_command_action(CommandAction::SaveScene);
    assert!(!s.is_project_path_dirty(HELD), "{:?}", s.last_error_banner);
    s.open_project_file(MAIN);
}

#[test]
fn a_script_rename_repoints_prefab_files_and_held_drafts_alike_and_undo_puts_them_back() {
    let ((_a, ra), (_b, rb)) = (with_prefabs(), with_prefabs());
    let original = tree(&rb);
    let mut s = studio(&ra);
    let mut c = open(&rb, true);

    // The dry run lists every prefab and changes nothing. Studio holds the held kit as a draft,
    // so it gets an unsaved edit there; MCP holds no prefab, so it rewrites both on disk.
    let preview = file_ops::preview_references(&mut s, GUIDE, MENTOR).unwrap();
    assert_eq!(
        studio_prefabs(&preview),
        listed(&[(KIT, true), (HELD, false)])
    );
    let plan = c.call(
        "project_file_edit",
        json!({"expected_revision":"0","dry_run":true,"op":"rename","path":GUIDE,"new_name":"mentor"}),
        true,
    );
    assert_eq!(mcp_prefabs(&plan), listed(&[(KIT, true), (HELD, true)]));
    assert_eq!(differ(&tree(&ra), &original), Vec::<String>::new());
    assert_eq!(differ(&tree(&rb), &original), Vec::<String>::new());
    assert!(!s.is_project_path_dirty(HELD));

    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    let renamed = edit(&mut c, &mut rev, rename(), true);
    assert_eq!(mcp_prefabs(&renamed), mcp_prefabs(&plan));
    // A prefab file is the same text with only the reference changed, its unknown key intact.
    let kit_text = String::from_utf8(original[KIT].clone()).unwrap();
    let held_text = String::from_utf8(original[HELD].clone()).unwrap();
    for root in [&ra, &rb] {
        assert_eq!(
            std::fs::read_to_string(root.join(KIT)).unwrap(),
            pointed(&kit_text, MENTOR)
        );
        let v: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(KIT)).unwrap()).unwrap();
        assert_eq!(v["x_tool"], json!({"made_by": "prefab-kit", "rev": [1, 2]}));
    }
    assert_eq!(
        std::fs::read_to_string(rb.join(HELD)).unwrap(),
        pointed(&held_text, MENTOR)
    );
    // Studio's draft is re-pointed and left unsaved: nothing is written behind its back.
    assert!(s.is_project_path_dirty(HELD));
    assert_eq!(on_disk(&ra, HELD), GUIDE);
    assert_eq!(differ(&tree(&ra), &tree(&rb)), [HELD]);
    let log = s.console.last().unwrap().text.clone();
    assert!(log.contains(KIT) && log.contains(HELD), "{log}");
    // The kit's instance now resolves the moved script: Play starts and the export plans.
    assert_eq!(instance_script(&s), MENTOR);
    s.start_play().unwrap();
    s.stop_play();
    c.call(
        "scene_export",
        json!({"expected_revision": rev.to_string(), "target": "web", "dry_run": true}),
        true,
    );
    // Saving the draft writes what MCP wrote.
    save_held(&mut s);
    assert_eq!(differ(&tree(&ra), &tree(&rb)), Vec::<String>::new());

    // Undo File Action puts every prefab back on both: a file unchanged since the rename gets
    // its bytes back, and the held draft is re-pointed back, unsaved.
    let summary = s.undo_file_operation().unwrap();
    let undone = edit(&mut c, &mut rev, json!({"op":"undo"}), true);
    assert_eq!(undone["summary"].as_str(), summary.as_deref());
    assert_eq!(differ(&tree(&rb), &original), Vec::<String>::new());
    assert_eq!(differ(&tree(&ra), &original), [HELD]);
    assert!(s.is_project_path_dirty(HELD));
    assert_eq!(instance_script(&s), GUIDE);
    save_held(&mut s);
    assert_eq!(differ(&tree(&ra), &original), Vec::<String>::new());
}

#[test]
fn undo_re_points_a_prefab_edited_since_and_keeps_the_edit() {
    let ((_a, ra), (_b, rb)) = (with_prefabs(), with_prefabs());
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    let quests = "behaviors/quests/guide.pscript";
    s.move_project_file(GUIDE, "behaviors/quests").unwrap();
    let moved = edit(
        &mut c,
        &mut rev,
        json!({"op":"move","path":GUIDE,"folder":"behaviors/quests"}),
        true,
    );
    assert_eq!(mcp_prefabs(&moved), listed(&[(KIT, true), (HELD, true)]));
    // Someone edits the kit after the move wrote it.
    for root in [&ra, &rb] {
        assert_eq!(on_disk(root, KIT), quests);
        let text = std::fs::read_to_string(root.join(KIT)).unwrap();
        let edited = text.replace("\"Guide Kit\"", "\"Kit Edited\"");
        assert_ne!(edited, text);
        std::fs::write(root.join(KIT), edited).unwrap();
    }
    s.undo_file_operation().unwrap();
    edit(&mut c, &mut rev, json!({"op":"undo"}), true);
    for root in [&ra, &rb] {
        assert_eq!(on_disk(root, KIT), GUIDE);
        assert!(
            std::fs::read_to_string(root.join(KIT))
                .unwrap()
                .contains("\"Kit Edited\"")
        );
    }
    assert_eq!(tree(&ra)[KIT], tree(&rb)[KIT]);
}

/// A held draft is re-pointed through its own undo history, and a rename validates no
/// component: a field Studio's prefab save refuses (`UnknownField`) does not block it.
#[test]
fn a_held_draft_is_re_pointed_through_its_own_undo_and_no_component_is_validated() {
    let ((_a, ra), (_b, rb)) = (with_prefabs(), with_prefabs());
    for root in [&ra, &rb] {
        for prefab in [KIT, HELD] {
            let text = std::fs::read_to_string(root.join(prefab)).unwrap();
            let with_field = text.replace(
                "\"value\": \"Kit\"",
                "\"value\": \"Kit\",\n      \"x_mood\": 1",
            );
            assert_ne!(with_field, text);
            std::fs::write(root.join(prefab), with_field).unwrap();
        }
    }
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    edit(&mut c, &mut rev, rename(), true);
    for root in [&ra, &rb] {
        assert_eq!(on_disk(root, KIT), MENTOR);
    }
    assert_eq!(on_disk(&rb, HELD), MENTOR);
    assert!(s.is_project_path_dirty(HELD));
    // Undo in the prefab's tab takes the re-point back, Redo brings it again.
    s.open_project_file(HELD);
    s.undo().unwrap();
    assert!(!s.is_project_path_dirty(HELD));
    s.redo().unwrap();
    assert!(s.is_project_path_dirty(HELD));
}

/// Whether Studio and MCP refused the rename with `code` naming the kit, changing nothing.
fn refused_alike(ra: &Path, rb: &Path, code: &str) {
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
    assert_eq!(out["prefab"], KIT);
    assert!(out["message"].as_str().unwrap().contains(KIT), "{out}");
    match s.rename_project_file(GUIDE, "mentor") {
        Err(SceneSdkError::PrefabReference {
            code: got, prefab, ..
        }) => assert_eq!((got, prefab.as_str()), (code, KIT)),
        other => panic!("Studio did not refuse: {other:?}"),
    }
    assert!(s.last_error_banner.as_deref().unwrap().contains(KIT));
    // Nothing changed: files, the open map, the held draft, undo records.
    assert_eq!(tree(ra), before_a);
    assert_eq!(tree(rb), before_b);
    assert!(!s.is_project_path_dirty(MAIN) && !s.is_project_path_dirty(HELD));
    assert!(s.files.file_undo_stack.is_empty());
    assert_eq!(c.call("session_info", json!({}), true)["dirty"], false);
    assert_eq!(
        c.call("project_files", json!({}), true)["undo"],
        Value::Null
    );
}

fn write_kit(ra: &Path, rb: &Path, change: impl Fn(&str) -> String) {
    for root in [ra, rb] {
        let text = std::fs::read_to_string(root.join(KIT)).unwrap();
        let changed = change(&text);
        assert_ne!(changed, text);
        std::fs::write(root.join(KIT), changed).unwrap();
    }
}

#[test]
fn a_prefab_that_mentions_the_script_but_cannot_be_parsed_refuses_the_rename() {
    let ((_a, ra), (_b, rb)) = (with_prefabs(), with_prefabs());
    write_kit(&ra, &rb, |_| format!("{{\"half written\": \"{GUIDE}\""));
    refused_alike(&ra, &rb, file_ops::PREFAB_UNPARSEABLE);
}

#[test]
fn a_prefab_from_a_newer_patina_is_never_rewritten() {
    let ((_a, ra), (_b, rb)) = (with_prefabs(), with_prefabs());
    write_kit(&ra, &rb, |t| {
        t.replacen("\"schema_version\": 3", "\"schema_version\": 99", 1)
    });
    refused_alike(&ra, &rb, file_ops::PREFAB_UNPARSEABLE);
}

#[test]
fn a_prefab_reference_written_with_escapes_is_refused_not_guessed() {
    let ((_a, ra), (_b, rb)) = (with_prefabs(), with_prefabs());
    write_kit(&ra, &rb, |t| t.replace(GUIDE, "behaviors\\/guide.pscript"));
    refused_alike(&ra, &rb, file_ops::MAP_REFERENCE_NOT_LOCATED);
}

#[cfg(unix)]
#[test]
fn a_prefab_that_cannot_be_read_refuses_the_rename() {
    use std::os::unix::fs::PermissionsExt;
    let ((_a, ra), (_b, rb)) = (with_prefabs(), with_prefabs());
    for root in [&ra, &rb] {
        std::fs::set_permissions(root.join(KIT), std::fs::Permissions::from_mode(0o000)).unwrap();
    }
    if std::fs::read(ra.join(KIT)).is_ok() {
        eprintln!("skipped: this user can read a file with no permissions");
        return;
    }
    {
        // `tree` reads every file, so compare after giving the permission back.
        let mut s = studio(&ra);
        let mut c = open(&rb, true);
        let mut rev = 0;
        let out = edit(&mut c, &mut rev, rename(), false);
        assert_eq!(out["code"], file_ops::PREFAB_UNREADABLE, "{out}");
        assert_eq!(out["prefab"], KIT);
        assert!(matches!(
            s.rename_project_file(GUIDE, "mentor"),
            Err(SceneSdkError::PrefabReference {
                code: file_ops::PREFAB_UNREADABLE,
                ..
            })
        ));
        assert!(!s.is_project_path_dirty(HELD) && s.files.file_undo_stack.is_empty());
    }
    for root in [&ra, &rb] {
        std::fs::set_permissions(root.join(KIT), std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(root.join(GUIDE).is_file(), "the script did not move");
        assert_eq!(on_disk(root, KIT), GUIDE);
        assert_eq!(on_disk(root, HELD), GUIDE);
    }
}

#[test]
fn a_broken_prefab_that_does_not_mention_the_script_does_not_block_it() {
    let ((_a, ra), (_b, rb)) = (with_prefabs(), with_prefabs());
    write_kit(&ra, &rb, |_| "{ not a prefab".to_owned());
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    let out = edit(&mut c, &mut rev, rename(), true);
    assert_eq!(mcp_prefabs(&out), listed(&[(HELD, true)]));
    for root in [&ra, &rb] {
        assert_eq!(
            std::fs::read_to_string(root.join(KIT)).unwrap(),
            "{ not a prefab"
        );
    }
}

/// A rename of anything but a script touches no prefab.
#[test]
fn renaming_a_map_touches_no_prefab() {
    let ((_a, ra), (_b, rb)) = (with_prefabs(), with_prefabs());
    let original = tree(&rb);
    let mut c = open(&rb, true);
    let mut rev = 0;
    let other = "scenes/other.scene.json";
    std::fs::copy(rb.join(MAIN), rb.join(other)).unwrap();
    drop(c);
    c = open(&rb, true);
    let out = edit(
        &mut c,
        &mut rev,
        json!({"op":"rename","path":other,"new_name":"renamed"}),
        true,
    );
    assert_eq!(out["prefabs"], json!([]));
    for prefab in [KIT, HELD] {
        assert_eq!(tree(&rb)[prefab], original[prefab]);
    }
    let _ = ra;
}
