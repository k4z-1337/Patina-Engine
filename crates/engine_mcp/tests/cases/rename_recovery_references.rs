//! A script rename re-points the crash-recovery copies (`.autosave.json`) of maps and prefabs,
//! in Studio and over MCP alike, and keeps each copy exactly as recoverable as it was: a copy that
//! is offered back stays offered and brings back the new path, one that is not offered is never
//! touched and never blocks the rename.
use super::Client;
use super::meadowbrook::open;
use super::rename_prefab_references::{GUIDE, HELD, KIT, MAIN, MENTOR, kit, with_prefabs};
use super::rename_references::{differ, tree};
use engine_editor::StudioState;
use engine_scene::{SceneEntityId, SceneSdkError, file_ops};
use serde_json::{Value, json};
use std::path::Path;
use std::time::{Duration, SystemTime};

const MAIN_COPY: &str = "scenes/meadowbrook.scene.json.autosave.json";
const KIT_COPY: &str = "prefabs/guide_kit.prefab.json.autosave.json";

/// The prefab fixture with an unsaved recovery copy of the open map (renamed) and of the kit
/// (renamed, with its unknown key), each written after its file, as Studio's autosave leaves
/// them.
fn with_recovery() -> (tempfile::TempDir, std::path::PathBuf) {
    let (project, root) = with_prefabs();
    let map = std::fs::read_to_string(root.join(MAIN)).unwrap();
    let edited = map.replacen("\"Meadowbrook Sample\"", "\"Meadowbrook Recovered\"", 1);
    assert_ne!(edited, map);
    std::fs::write(root.join(MAIN_COPY), edited).unwrap();
    let draft = kit("npc.guide_kit").replace("\"Guide Kit\"", "\"Kit Recovered\"");
    std::fs::write(root.join(KIT_COPY), draft).unwrap();
    (project, root)
}

fn read(root: &Path, rel: &str) -> String {
    std::fs::read_to_string(root.join(rel)).unwrap()
}

fn map_asset(root: &Path, rel: &str) -> String {
    let v: Value = serde_json::from_str(&read(root, rel)).unwrap();
    v["entities"]["2"]["components"]["patina.behavior"]["asset"]
        .as_str()
        .unwrap()
        .to_owned()
}

fn prefab_asset(root: &Path, rel: &str) -> String {
    let v: Value = serde_json::from_str(&read(root, rel)).unwrap();
    v["components"]["patina.behavior"]["asset"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// `text` with its references to `GUIDE` pointed at `to`, and nothing else.
fn pointed(text: &str, to: &str) -> String {
    let out = text.replace(&format!("\"{GUIDE}\""), &format!("\"{to}\""));
    assert_ne!(out, text);
    out
}

fn age(root: &Path, rel: &str, by: Duration) {
    std::fs::File::options()
        .write(true)
        .open(root.join(rel))
        .unwrap()
        .set_modified(SystemTime::now() - by)
        .unwrap();
}

fn modified(root: &Path, rel: &str) -> SystemTime {
    std::fs::metadata(root.join(rel))
        .unwrap()
        .modified()
        .unwrap()
}

/// A copy of the project at `root` in `to`, every file keeping its modification time.
fn copy_tree(root: &Path, to: &Path) {
    for entry in std::fs::read_dir(root).unwrap() {
        let entry = entry.unwrap();
        let (from, dest) = (entry.path(), to.join(entry.file_name()));
        if entry.file_type().unwrap().is_dir() {
            std::fs::create_dir_all(&dest).unwrap();
            copy_tree(&from, &dest);
        } else {
            std::fs::copy(&from, &dest).unwrap();
            let when = std::fs::metadata(&from).unwrap().modified().unwrap();
            std::fs::File::options()
                .write(true)
                .open(&dest)
                .unwrap()
                .set_modified(when)
                .unwrap();
        }
    }
}

/// Whether a Studio opening the project now is offered the kit's recovery copy, and the
/// recovered kit's display name and script when it is. Probes a copy of the project, so the
/// project itself is not changed.
fn kit_recovery_offered(root: &Path) -> Option<(String, String)> {
    let scratch = tempfile::tempdir().unwrap();
    let copy = scratch.path().canonicalize().unwrap();
    copy_tree(root, &copy);
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(&copy).unwrap();
    s.open_project_file(KIT);
    if !s.is_project_path_dirty(KIT) {
        return None;
    }
    s.execute_command_action(engine_editor::CommandAction::SaveScene);
    let v: Value = serde_json::from_str(&read(&copy, KIT)).unwrap();
    Some((
        v["display_name"].as_str().unwrap().to_owned(),
        v["components"]["patina.behavior"]["asset"]
            .as_str()
            .unwrap()
            .to_owned(),
    ))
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

fn mcp_recovery(out: &Value) -> Vec<(String, String)> {
    out["recovery"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["recovery"].as_str().unwrap().to_owned(),
                r["file"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

fn copies(entries: &[(&str, &str)]) -> Vec<(String, String)> {
    entries
        .iter()
        .map(|(c, f)| ((*c).to_owned(), (*f).to_owned()))
        .collect()
}

#[test]
fn a_script_rename_repoints_recovery_copies_alike_and_keeps_them_recoverable() {
    let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
    let original = tree(&rb);
    let expected = copies(&[(KIT_COPY, KIT), (MAIN_COPY, MAIN)]);
    let mut s = studio(&ra);
    let mut c = open(&rb, true);

    // The dry run lists the same recovery copies and changes nothing.
    let preview = file_ops::preview_references(&mut s, GUIDE, MENTOR).unwrap();
    let studio_copies: Vec<(String, String)> = preview
        .recovery
        .iter()
        .map(|r| (r.recovery.clone(), r.file.clone()))
        .collect();
    assert_eq!(studio_copies, expected);
    let plan = c.call(
        "project_file_edit",
        json!({"expected_revision":"0","dry_run":true,"op":"rename","path":GUIDE,"new_name":"mentor"}),
        true,
    );
    assert_eq!(mcp_recovery(&plan), expected);
    assert_eq!(differ(&tree(&ra), &original), Vec::<String>::new());
    assert_eq!(differ(&tree(&rb), &original), Vec::<String>::new());

    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    let renamed = edit(&mut c, &mut rev, rename(), true);
    assert_eq!(mcp_recovery(&renamed), expected);
    let log = s.console.last().unwrap().text.clone();
    assert!(log.contains(MAIN_COPY) && log.contains(KIT_COPY), "{log}");
    // Each copy is its text with only the reference changed, unknown keys intact, on both.
    for root in [&ra, &rb] {
        for copy in [MAIN_COPY, KIT_COPY] {
            let before = String::from_utf8(original[copy].clone()).unwrap();
            assert_eq!(read(root, copy), pointed(&before, MENTOR), "{copy}");
        }
        let v: Value = serde_json::from_str(&read(root, KIT_COPY)).unwrap();
        assert_eq!(v["x_tool"], json!({"made_by": "prefab-kit", "rev": [1, 2]}));
        // The kit was rewritten after its copy, and the copy is still at least as recent.
        assert!(modified(root, KIT_COPY) >= modified(root, KIT));
    }
    // The same files on both, but for the prefab Studio holds unsaved.
    assert_eq!(differ(&tree(&ra), &tree(&rb)), [HELD]);

    // After a crash, recovery brings back the new path: the map plays and exports, and the
    // kit's unsaved edit is still offered.
    for root in [&ra, &rb] {
        let mut next = StudioState::new_with_sample();
        next.open_project_directory(root).unwrap();
        assert!(next.has_autosave_recovery());
        next.recover_autosave().unwrap();
        assert_eq!(next.doc.name, "Meadowbrook Recovered");
        assert_eq!(
            next.doc.entities[&SceneEntityId(2)].components["patina.behavior"]["asset"],
            MENTOR
        );
        next.start_play().unwrap();
        next.stop_play();
        let players = tempfile::tempdir().unwrap();
        let env = super::destruction::stub_players(players.path());
        let web = &env
            .iter()
            .find(|(k, _)| *k == "PATINA_WEB_PLAYER")
            .unwrap()
            .1;
        engine_sprite::project::export::preflight_export(
            root,
            Some(""),
            &next.doc,
            &next.registry,
            &next.prefabs,
            engine_sprite::project::export::ExportTarget::Web,
            Ok(Path::new(web)),
        )
        .unwrap();
        assert_eq!(
            kit_recovery_offered(root),
            Some(("Kit Recovered".to_owned(), MENTOR.to_owned()))
        );
    }

    // Undo File Action puts every copy back, byte for byte, still offered.
    let summary = s.undo_file_operation().unwrap();
    let undone = edit(&mut c, &mut rev, json!({"op":"undo"}), true);
    assert_eq!(undone["summary"].as_str(), summary.as_deref());
    assert_eq!(differ(&tree(&rb), &original), Vec::<String>::new());
    assert_eq!(differ(&tree(&ra), &original), Vec::<String>::new());
    for root in [&ra, &rb] {
        assert_eq!(
            kit_recovery_offered(root),
            Some(("Kit Recovered".to_owned(), GUIDE.to_owned()))
        );
    }
}

/// A copy that does not use the script stays offered when its prefab is rewritten.
#[test]
fn a_recovery_copy_that_does_not_use_the_script_stays_offered_when_its_prefab_is_rewritten() {
    let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
    for root in [&ra, &rb] {
        // The unsaved edit moved the kit to another script.
        let text = read(root, KIT_COPY).replace(GUIDE, "behaviors/other.pscript");
        std::fs::write(root.join(KIT_COPY), text).unwrap();
    }
    let before = tree(&rb)[KIT_COPY].clone();
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    let out = edit(&mut c, &mut rev, rename(), true);
    assert_eq!(mcp_recovery(&out), copies(&[(MAIN_COPY, MAIN)]));
    for root in [&ra, &rb] {
        assert_eq!(prefab_asset(root, KIT), MENTOR, "the kit was rewritten");
        assert_eq!(tree(root)[KIT_COPY], before, "its copy keeps its bytes");
        assert_eq!(
            kit_recovery_offered(root),
            Some((
                "Kit Recovered".to_owned(),
                "behaviors/other.pscript".to_owned()
            ))
        );
    }
    s.undo_file_operation().unwrap();
    edit(&mut c, &mut rev, json!({"op":"undo"}), true);
    for root in [&ra, &rb] {
        assert_eq!(prefab_asset(root, KIT), GUIDE);
        assert!(
            kit_recovery_offered(root).is_some(),
            "still offered after Undo"
        );
    }
}

#[test]
fn undo_re_points_a_recovery_copy_edited_since_and_keeps_the_edit() {
    let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    let quests = "behaviors/quests/guide.pscript";
    s.move_project_file(GUIDE, "behaviors/quests").unwrap();
    edit(
        &mut c,
        &mut rev,
        json!({"op":"move","path":GUIDE,"folder":"behaviors/quests"}),
        true,
    );
    // Studio autosaves again after the move: the copy changes.
    for root in [&ra, &rb] {
        assert_eq!(map_asset(root, MAIN_COPY), quests);
        let text = read(root, MAIN_COPY);
        let edited = text.replace("\"Meadowbrook Recovered\"", "\"Autosaved Again\"");
        assert_ne!(edited, text);
        std::fs::write(root.join(MAIN_COPY), edited).unwrap();
    }
    s.undo_file_operation().unwrap();
    edit(&mut c, &mut rev, json!({"op":"undo"}), true);
    for root in [&ra, &rb] {
        assert_eq!(map_asset(root, MAIN_COPY), GUIDE);
        assert!(read(root, MAIN_COPY).contains("\"Autosaved Again\""));
    }
    assert_eq!(tree(&ra)[MAIN_COPY], tree(&rb)[MAIN_COPY]);
}

/// A prefab copy Studio would not offer (older than its prefab, or unreadable) is never
/// touched and never blocks the rename, even when it mentions the script and does not parse;
/// it stays not offered.
#[test]
fn a_recovery_copy_that_is_not_offered_is_left_alone_and_does_not_block() {
    let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
    for root in [&ra, &rb] {
        std::fs::write(
            root.join(KIT_COPY),
            format!("{{\"half written\": \"{GUIDE}\""),
        )
        .unwrap();
        age(root, KIT_COPY, Duration::from_secs(3600));
    }
    let before = tree(&rb)[KIT_COPY].clone();
    let when = [modified(&ra, KIT_COPY), modified(&rb, KIT_COPY)];
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    let out = edit(&mut c, &mut rev, rename(), true);
    assert_eq!(mcp_recovery(&out), copies(&[(MAIN_COPY, MAIN)]));
    s.undo_file_operation().unwrap();
    edit(&mut c, &mut rev, json!({"op":"undo"}), true);
    for (root, when) in [&ra, &rb].into_iter().zip(when) {
        assert_eq!(tree(root)[KIT_COPY], before);
        assert_eq!(modified(root, KIT_COPY), when, "not touched");
        assert_eq!(kit_recovery_offered(root), None, "still not offered");
    }
}

#[cfg(unix)]
#[test]
fn an_unreadable_prefab_copy_is_not_offered_and_does_not_block() {
    use std::os::unix::fs::PermissionsExt;
    let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
    for root in [&ra, &rb] {
        std::fs::set_permissions(root.join(KIT_COPY), std::fs::Permissions::from_mode(0o000))
            .unwrap();
    }
    if std::fs::read(ra.join(KIT_COPY)).is_ok() {
        eprintln!("skipped: this user can read a file with no permissions");
        return;
    }
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    let out = edit(&mut c, &mut rev, rename(), true);
    assert_eq!(mcp_recovery(&out), copies(&[(MAIN_COPY, MAIN)]));
    for root in [&ra, &rb] {
        std::fs::set_permissions(root.join(KIT_COPY), std::fs::Permissions::from_mode(0o644))
            .unwrap();
        assert_eq!(prefab_asset(root, KIT_COPY), GUIDE, "left as it was");
    }
}

/// Whether Studio and MCP refused the rename with `code` naming `copy`, changing nothing.
fn refused_alike(ra: &Path, rb: &Path, code: &str, copy: &str) {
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
    assert_eq!(out["recovery"], copy);
    assert!(out["message"].as_str().unwrap().contains(copy), "{out}");
    match s.rename_project_file(GUIDE, "mentor") {
        Err(SceneSdkError::RecoveryReference {
            code: got,
            recovery,
            ..
        }) => assert_eq!((got, recovery.as_str()), (code, copy)),
        other => panic!("Studio did not refuse: {other:?}"),
    }
    assert!(s.last_error_banner.as_deref().unwrap().contains(copy));
    assert_eq!(tree(ra), before_a);
    assert_eq!(tree(rb), before_b);
    assert!(!s.is_project_path_dirty(MAIN) && !s.is_project_path_dirty(HELD));
    assert!(s.files.file_undo_stack.is_empty());
    assert_eq!(c.call("session_info", json!({}), true)["dirty"], false);
}

fn write_copy(ra: &Path, rb: &Path, copy: &str, change: impl Fn(&str) -> String) {
    for root in [ra, rb] {
        let text = read(root, copy);
        let changed = change(&text);
        assert_ne!(changed, text);
        std::fs::write(root.join(copy), changed).unwrap();
    }
}

#[test]
fn an_offered_copy_that_mentions_the_script_but_cannot_be_parsed_refuses_the_rename() {
    for copy in [MAIN_COPY, KIT_COPY] {
        let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
        write_copy(&ra, &rb, copy, |_| {
            format!("{{\"half written\": \"{GUIDE}\"")
        });
        refused_alike(&ra, &rb, file_ops::RECOVERY_UNPARSEABLE, copy);
    }
}

#[test]
fn an_offered_copy_from_a_newer_patina_is_never_rewritten() {
    for copy in [MAIN_COPY, KIT_COPY] {
        let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
        write_copy(&ra, &rb, copy, |t| {
            let version = if copy == MAIN_COPY {
                engine_scene::SCENE_SCHEMA_VERSION
            } else {
                engine_scene::PREFAB_SCHEMA_VERSION
            };
            t.replacen(
                &format!("\"schema_version\": {version}"),
                "\"schema_version\": 99",
                1,
            )
        });
        refused_alike(&ra, &rb, file_ops::RECOVERY_UNPARSEABLE, copy);
    }
}

#[test]
fn an_offered_copy_with_an_escaped_reference_is_refused_not_guessed() {
    let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
    write_copy(&ra, &rb, MAIN_COPY, |t| {
        t.replace(GUIDE, "behaviors\\/guide.pscript")
    });
    refused_alike(&ra, &rb, file_ops::MAP_REFERENCE_NOT_LOCATED, MAIN_COPY);
}

/// A map's copy is offered whenever it exists, so one that cannot be read refuses the rename.
#[cfg(unix)]
#[test]
fn a_map_copy_that_cannot_be_read_refuses_the_rename() {
    use std::os::unix::fs::PermissionsExt;
    let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
    for root in [&ra, &rb] {
        std::fs::set_permissions(root.join(MAIN_COPY), std::fs::Permissions::from_mode(0o000))
            .unwrap();
    }
    if std::fs::read(ra.join(MAIN_COPY)).is_ok() {
        eprintln!("skipped: this user can read a file with no permissions");
        return;
    }
    {
        let mut s = studio(&ra);
        let mut c = open(&rb, true);
        let mut rev = 0;
        let out = edit(&mut c, &mut rev, rename(), false);
        assert_eq!(out["code"], file_ops::RECOVERY_UNREADABLE, "{out}");
        assert_eq!(out["recovery"], MAIN_COPY);
        assert!(matches!(
            s.rename_project_file(GUIDE, "mentor"),
            Err(SceneSdkError::RecoveryReference {
                code: file_ops::RECOVERY_UNREADABLE,
                ..
            })
        ));
        assert!(s.files.file_undo_stack.is_empty());
    }
    for root in [&ra, &rb] {
        std::fs::set_permissions(root.join(MAIN_COPY), std::fs::Permissions::from_mode(0o644))
            .unwrap();
        assert!(root.join(GUIDE).is_file(), "the script did not move");
        assert_eq!(prefab_asset(root, KIT), GUIDE);
        assert_eq!(prefab_asset(root, KIT_COPY), GUIDE);
    }
}

/// A rename of anything but a script touches no recovery copy.
#[test]
fn renaming_a_prefab_touches_no_recovery_copy() {
    let (_b, rb) = with_recovery();
    let original = tree(&rb);
    let mut c = open(&rb, true);
    let mut rev = 0;
    let out = edit(
        &mut c,
        &mut rev,
        json!({"op":"rename","path":HELD,"new_name":"renamed_kit"}),
        true,
    );
    assert_eq!(out["recovery"], json!([]));
    for copy in [MAIN_COPY, KIT_COPY] {
        assert_eq!(tree(&rb)[copy], original[copy]);
    }
}

/// An Undo refused because a re-pointed recovery copy can no longer be read keeps its record in
/// both hosts, changes nothing, and works once the copy is readable again.
#[test]
fn an_undo_refused_by_a_recovery_copy_keeps_the_record() {
    let ((_a, ra), (_b, rb)) = (with_recovery(), with_recovery());
    let original = tree(&rb);
    let mut s = studio(&ra);
    let mut c = open(&rb, true);
    let mut rev = 0;
    s.rename_project_file(GUIDE, "mentor").unwrap();
    edit(&mut c, &mut rev, rename(), true);
    let renamed = read(&rb, MAIN_COPY);
    write_copy(&ra, &rb, MAIN_COPY, |_| {
        format!("{{\"half written\": \"{MENTOR}\"")
    });
    let (before_a, before_b) = (tree(&ra), tree(&rb));
    let out = edit(&mut c, &mut rev, json!({"op":"undo"}), false);
    assert_eq!(out["code"], file_ops::RECOVERY_UNPARSEABLE, "{out}");
    assert_eq!(out["recovery"], MAIN_COPY);
    assert!(matches!(
        s.undo_file_operation(),
        Err(SceneSdkError::RecoveryReference {
            code: file_ops::RECOVERY_UNPARSEABLE,
            ..
        })
    ));
    assert_eq!(tree(&ra), before_a);
    assert_eq!(tree(&rb), before_b);
    assert_eq!(s.files.file_undo_stack.len(), 1, "the record is kept");
    // Readable again: Undo goes through and every file is as it was.
    for root in [&ra, &rb] {
        std::fs::write(root.join(MAIN_COPY), &renamed).unwrap();
    }
    s.undo_file_operation().unwrap();
    edit(&mut c, &mut rev, json!({"op":"undo"}), true);
    assert_eq!(differ(&tree(&rb), &original), Vec::<String>::new());
    assert_eq!(differ(&tree(&ra), &original), Vec::<String>::new());
}
