//! The orchestrator with synthetic formats: adjacent chains, every blocking case, and applying,
//! rolling back, interrupting and restoring on a real folder.

use engine_upgrade::{
    FileStatus, Format, FormatInfo, PlanStatus, Registry, Step, StepContext, StepNotes,
    fs::{self, Fault},
    version_field,
};
use serde_json::{Value, json};
use std::path::Path;

/// `*.note.json`, version 3. v1 -> v2 renames `text` to `body`; v2 -> v3 adds `tags`.
struct Notes;
impl Format for Notes {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "test.note",
            name: "Note",
            current: 3,
        }
    }
    fn owns(&self, path: &str) -> bool {
        path.ends_with(".note.json")
    }
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        version_field(doc, "version", 1)
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        doc["version"] = json!(version);
    }
    fn steps(&self) -> Vec<Step> {
        vec![
            Step {
                from: 2,
                summary: "Add tags.",
                apply: |doc, _| {
                    doc["tags"] = json!([]);
                    Ok(StepNotes::change("Added an empty tag list."))
                },
            },
            Step {
                from: 1,
                summary: "Rename text to body.",
                apply: |doc, _| {
                    let obj = doc.as_object_mut().ok_or("not an object")?;
                    if obj.get("text").is_some_and(|t| t == "FAIL") {
                        return Err("this note cannot be upgraded".into());
                    }
                    if obj.get("text").is_some_and(|t| t == "ASK") {
                        return Ok(StepNotes {
                            decisions: vec!["Choose who owns this note.".into()],
                            ..StepNotes::default()
                        });
                    }
                    let text = obj.remove("text").unwrap_or(json!(""));
                    obj.insert("body".into(), text);
                    Ok(StepNotes::change("Renamed text to body."))
                },
            },
        ]
    }
    fn advise(&self, doc: &Value) -> Vec<String> {
        if doc.get("body").is_some_and(|b| b == "ADVISE") {
            vec!["This note asks for advice.".into()]
        } else {
            Vec::new()
        }
    }
    fn finish(&self, doc: Value) -> Result<String, String> {
        if doc.get("body").is_some_and(|b| b == "INVALID") {
            return Err("body is invalid".into());
        }
        engine_upgrade::pretty_json(&doc)
    }
}

/// `game.json` at the root, version 1, created when missing.
struct Settings;
impl Format for Settings {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "test.settings",
            name: "Settings",
            current: 1,
        }
    }
    fn owns(&self, path: &str) -> bool {
        path == "game.json"
    }
    fn required_path(&self) -> Option<&'static str> {
        Some("game.json")
    }
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        version_field(doc, "v", 0)
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        doc["v"] = json!(version);
    }
    fn steps(&self) -> Vec<Step> {
        vec![Step {
            from: 0,
            summary: "Record the settings version.",
            apply: |doc, ctx: &StepContext<'_>| {
                let notes = ctx
                    .project_files
                    .iter()
                    .filter(|f| f.ends_with(".note.json"));
                doc["note_count"] = json!(notes.count());
                Ok(StepNotes::default())
            },
        }]
    }
}

fn registry() -> Registry {
    let mut r = Registry::new();
    r.register(Box::new(Notes)).unwrap();
    r.register(Box::new(Settings)).unwrap();
    r
}

fn plan_of(files: &[(&str, &str)]) -> engine_upgrade::UpgradePlan {
    let paths: Vec<String> = files.iter().map(|(p, _)| (*p).to_owned()).collect();
    registry().plan(&paths, &mut |p| {
        files
            .iter()
            .find(|(q, _)| *q == p)
            .map(|(_, t)| t.as_bytes().to_vec())
            .ok_or_else(|| "missing".to_owned())
    })
}

#[test]
fn registration_refuses_bad_chains() {
    struct Bad(Vec<u32>, u32);
    impl Format for Bad {
        fn info(&self) -> FormatInfo {
            FormatInfo {
                id: "bad",
                name: "Bad",
                current: self.1,
            }
        }
        fn owns(&self, _: &str) -> bool {
            false
        }
        fn version_of(&self, _: &Value) -> Result<u32, String> {
            Ok(0)
        }
        fn set_version(&self, _: &mut Value, _: u32) {}
        fn steps(&self) -> Vec<Step> {
            self.0
                .iter()
                .map(|from| Step {
                    from: *from,
                    summary: "",
                    apply: |_, _| Ok(StepNotes::default()),
                })
                .collect()
        }
    }
    let code = |steps: Vec<u32>, current| {
        Registry::new()
            .register(Box::new(Bad(steps, current)))
            .err()
            .map(|e| e.code)
    };
    assert_eq!(code(vec![1, 2], 3), None);
    assert_eq!(
        code(vec![], 3),
        None,
        "no steps: only the current version is read"
    );
    assert_eq!(code(vec![1, 3], 4), Some("upgrade.missing_step"));
    assert_eq!(code(vec![1, 1], 3), Some("upgrade.duplicate_step"));
    assert_eq!(code(vec![3], 3), Some("upgrade.bad_step"));
    let mut r = registry();
    assert_eq!(
        r.register(Box::new(Notes)).unwrap_err().code,
        "upgrade.duplicate_format"
    );
    let notes = &r.formats()[0];
    assert_eq!((notes.oldest_upgradable, notes.current), (1, 3));
    assert_eq!(notes.steps[0].from, 1, "steps are listed in order");
}

#[test]
fn a_chain_runs_in_order_and_keeps_unknown_keys() {
    let plan = plan_of(&[
        ("a.note.json", r#"{"text":"hi","mood":{"kept":true}}"#),
        ("game.json", r#"{"v":1}"#),
    ]);
    assert_eq!(plan.status, PlanStatus::Ready);
    let f = &plan.files[0];
    assert_eq!(f.path, "a.note.json");
    assert_eq!(
        (f.found, f.current, f.status),
        (Some(1), 3, FileStatus::Upgrade)
    );
    assert_eq!(
        f.steps.iter().map(|s| (s.from, s.to)).collect::<Vec<_>>(),
        [(1, 2), (2, 3)]
    );
    let text = &plan.writes()["a.note.json"].text;
    let out: Value = serde_json::from_str(text).unwrap();
    assert_eq!(
        out,
        json!({"body":"hi","mood":{"kept":true},"tags":[],"version":3})
    );
    assert_eq!(plan.files[1].status, FileStatus::Current);
    assert!(!plan.writes().contains_key("game.json"));
    assert!(plan.to_text().contains("1 -> 2: Rename text to body."));
}

/// A file with a crash-recovery copy beside it needs a decision: upgraded, the copy would no
/// longer be recovered over it. A current file with a copy, and a copy alone, change nothing.
#[test]
fn a_file_with_a_recovery_copy_needs_a_decision() {
    let plan = plan_of(&[
        ("a.note.json", r#"{"text":"hi"}"#),
        ("a.note.json.autosave.json", r#"{"text":"unsaved"}"#),
        ("b.note.json", r#"{"version":3,"body":"x"}"#),
        ("b.note.json.autosave.json", "{}"),
    ]);
    assert_eq!(plan.status, PlanStatus::Blocked);
    let a = plan.files.iter().find(|f| f.path == "a.note.json").unwrap();
    assert_eq!(a.status, FileStatus::NeedsDecision);
    assert!(
        a.decisions[0].contains("`a.note.json.autosave.json`"),
        "{:?}",
        a.decisions
    );
    let b = plan.files.iter().find(|f| f.path == "b.note.json").unwrap();
    assert_eq!(b.status, FileStatus::Current);
    assert_eq!(engine_upgrade::RECOVERY_COPY_SUFFIX, ".autosave.json");
}

#[test]
fn a_document_part_way_along_runs_only_the_rest() {
    let plan = plan_of(&[("b.note.json", r#"{"version":2,"body":"x"}"#)]);
    let f = &plan.files[0];
    assert_eq!(f.steps.len(), 1);
    assert_eq!((f.steps[0].from, f.steps[0].to), (2, 3));
}

#[test]
fn a_missing_required_file_is_created_only_in_a_project() {
    let plan = plan_of(&[("a.note.json", r#"{"version":3}"#)]);
    let settings = plan.files.iter().find(|f| f.path == "game.json").unwrap();
    assert!(settings.creates);
    assert_eq!(
        (settings.found, settings.status),
        (None, FileStatus::Upgrade)
    );
    let made: Value = serde_json::from_str(&plan.writes()["game.json"].text).unwrap();
    assert_eq!(made, json!({"note_count":1,"v":1}));
    assert_eq!(plan.writes()["game.json"].original, None);
    let empty = plan_of(&[("readme.txt", "hello")]);
    assert_eq!((empty.status, empty.files.len()), (PlanStatus::Current, 0));
}

#[test]
fn every_blocking_case_is_reported_and_blocks() {
    let cases: [(&str, FileStatus, &str); 7] = [
        (
            r#"{"version":9}"#,
            FileStatus::Future,
            "upgrade.future_version",
        ),
        (r#"{"version":0}"#, FileStatus::TooOld, "upgrade.too_old"),
        ("{not json", FileStatus::Unreadable, "upgrade.not_json"),
        (
            r#"{"version":"two"}"#,
            FileStatus::Unreadable,
            "upgrade.bad_version",
        ),
        (
            r#"{"text":"FAIL"}"#,
            FileStatus::Failed,
            "upgrade.step_failed",
        ),
        (
            r#"{"text":"INVALID"}"#,
            FileStatus::Failed,
            "upgrade.result_invalid",
        ),
        (
            r#"{"version":99999999999}"#,
            FileStatus::Future,
            "upgrade.future_version",
        ),
    ];
    for (text, status, code) in cases {
        let plan = plan_of(&[
            ("a.note.json", text),
            ("ok.note.json", r#"{"text":"fine"}"#),
            ("game.json", r#"{"v":1}"#),
        ]);
        let f = &plan.files[0];
        assert_eq!(
            (f.status, f.issue.as_ref().map(|i| i.code)),
            (status, Some(code)),
            "{text}"
        );
        assert!(status.blocks());
        assert_eq!(plan.status, PlanStatus::Blocked, "{text}");
        assert!(!plan.writes().contains_key("a.note.json"), "{text}");
        assert_eq!(plan.counts.blocked, 1);
        assert_eq!(
            plan.files[2].status,
            FileStatus::Upgrade,
            "others are still planned"
        );
    }
    let asked = plan_of(&[
        ("a.note.json", r#"{"text":"ASK"}"#),
        ("game.json", r#"{"v":1}"#),
    ]);
    assert_eq!(asked.files[0].status, FileStatus::NeedsDecision);
    assert_eq!(asked.files[0].decisions, ["Choose who owns this note."]);
    assert_eq!(asked.status, PlanStatus::Blocked);
    let future = plan_of(&[
        ("a.note.json", r#"{"version":4}"#),
        ("game.json", r#"{"v":1}"#),
    ]);
    assert!(future.to_text().contains("Made by a newer Patina"));
}

#[test]
fn the_plan_id_names_exactly_the_reviewed_plan() {
    let a = plan_of(&[
        ("a.note.json", r#"{"text":"hi"}"#),
        ("game.json", r#"{"v":1}"#),
    ]);
    let again = plan_of(&[
        ("a.note.json", r#"{"text":"hi"}"#),
        ("game.json", r#"{"v":1}"#),
    ]);
    let other = plan_of(&[
        ("a.note.json", r#"{"text":"ho"}"#),
        ("game.json", r#"{"v":1}"#),
    ]);
    assert_eq!(a.plan_id, again.plan_id);
    assert_ne!(a.plan_id, other.plan_id);
    assert_eq!(a.plan_id.len(), 64);
}

fn write(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

fn read(root: &Path, rel: &str) -> Option<String> {
    std::fs::read_to_string(root.join(rel)).ok()
}

fn old_project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "notes/a.note.json", r#"{"text":"a"}"#);
    write(
        dir.path(),
        "notes/b.note.json",
        r#"{"version":3,"body":"b","tags":[]}"#,
    );
    write(
        dir.path(),
        "notes/c.note.json",
        r#"{"version":2,"body":"c"}"#,
    );
    write(dir.path(), ".hidden/x.note.json", r#"{"text":"skipped"}"#);
    write(
        dir.path(),
        "exports/web/y.note.json",
        r#"{"text":"skipped"}"#,
    );
    dir
}

#[test]
fn applying_backs_up_writes_and_reruns_as_current() {
    let dir = old_project();
    let root = dir.path();
    let reg = registry();
    let inspection = fs::inspect(root, &reg).unwrap();
    let plan = inspection.plan;
    assert_eq!(
        plan.files
            .iter()
            .map(|f| f.path.as_str())
            .collect::<Vec<_>>(),
        [
            "game.json",
            "notes/a.note.json",
            "notes/b.note.json",
            "notes/c.note.json"
        ],
        "dot folders and exports are not scanned"
    );
    assert!(
        read(root, "game.json").is_none(),
        "inspecting writes nothing"
    );
    let receipt = fs::apply(root, &reg, &plan.plan_id, "tester").unwrap();
    assert_eq!(
        receipt.files,
        ["game.json", "notes/a.note.json", "notes/c.note.json"]
    );
    assert_eq!(receipt.backup, ".patina-upgrade/1");
    assert_eq!(
        read(root, ".patina-upgrade/1/before/notes/a.note.json").unwrap(),
        r#"{"text":"a"}"#
    );
    assert!(read(root, ".patina-upgrade/1/before/game.json").is_none());
    assert!(
        read(root, ".patina-upgrade/1/report.txt")
            .unwrap()
            .contains("notes/a.note.json")
    );
    let record = fs::read_record(root, 1).unwrap();
    assert_eq!(
        (record["status"].as_str(), record["actor"].as_str()),
        (Some("applied"), Some("tester"))
    );
    assert_eq!(record["report"]["plan_id"], json!(plan.plan_id));
    let a: Value = serde_json::from_str(&read(root, "notes/a.note.json").unwrap()).unwrap();
    assert_eq!(a["version"], json!(3));
    assert_eq!(
        read(root, "notes/b.note.json").unwrap(),
        r#"{"version":3,"body":"b","tags":[]}"#,
        "a current file is never rewritten"
    );
    let rerun = fs::inspect(root, &reg).unwrap().plan;
    assert_eq!(rerun.status, PlanStatus::Current);
    let again = fs::apply(root, &reg, &rerun.plan_id, "tester").unwrap_err();
    assert_eq!(again.code, "upgrade.nothing_to_do");
    let history = fs::history(root).unwrap();
    assert_eq!(history.len(), 1);
    assert_eq!((history[0].id, history[0].files), (1, 3));
}

#[test]
fn apply_refuses_a_stale_or_blocked_plan_and_writes_nothing() {
    let dir = old_project();
    let root = dir.path();
    let reg = registry();
    let plan = fs::inspect(root, &reg).unwrap().plan;
    write(root, "notes/a.note.json", r#"{"text":"edited"}"#);
    assert_eq!(
        fs::apply(root, &reg, &plan.plan_id, "t").unwrap_err().code,
        "upgrade.stale_plan"
    );
    write(root, "notes/d.note.json", r#"{"version":7}"#);
    let blocked = fs::inspect(root, &reg).unwrap().plan;
    assert_eq!(blocked.status, PlanStatus::Blocked);
    assert_eq!(
        fs::apply(root, &reg, &blocked.plan_id, "t")
            .unwrap_err()
            .code,
        "upgrade.blocked"
    );
    assert_eq!(
        read(root, "notes/a.note.json").unwrap(),
        r#"{"text":"edited"}"#
    );
    assert_eq!(
        read(root, "notes/d.note.json").unwrap(),
        r#"{"version":7}"#,
        "a future file is untouched"
    );
    assert!(read(root, "game.json").is_none());
    assert!(fs::history(root).unwrap().is_empty());
}

#[test]
fn a_failed_write_puts_every_original_back() {
    let dir = old_project();
    let root = dir.path();
    let reg = registry();
    let before: Vec<Option<String>> = ["notes/a.note.json", "notes/c.note.json", "game.json"]
        .iter()
        .map(|p| read(root, p))
        .collect();
    let plan = fs::inspect(root, &reg).unwrap().plan;
    let err =
        fs::apply_with_fault(root, &reg, &plan.plan_id, "t", Fault::FailRenameAt(2)).unwrap_err();
    assert_eq!(err.code, "upgrade.write_failed");
    assert!(
        err.hint.contains("Every original was put back"),
        "{}",
        err.hint
    );
    let after: Vec<Option<String>> = ["notes/a.note.json", "notes/c.note.json", "game.json"]
        .iter()
        .map(|p| read(root, p))
        .collect();
    assert_eq!(
        before, after,
        "originals byte for byte; the created file removed"
    );
    assert!(
        !fs::scan(root)
            .unwrap()
            .iter()
            .any(|f| f.ends_with(".patina-upgrade-tmp"))
    );
    assert_eq!(
        fs::read_record(root, 1).unwrap()["status"],
        json!("rolled_back")
    );
    let retry = fs::inspect(root, &reg).unwrap();
    assert!(retry.interrupted.is_empty());
    assert_eq!(
        retry.plan.plan_id, plan.plan_id,
        "the same upgrade can be applied again"
    );
    fs::apply(root, &reg, &retry.plan.plan_id, "t").unwrap();
}

#[test]
fn an_interrupted_upgrade_is_reported_and_restored() {
    let dir = old_project();
    let root = dir.path();
    let reg = registry();
    let a_before = read(root, "notes/a.note.json");
    let plan = fs::inspect(root, &reg).unwrap().plan;
    fs::apply_with_fault(root, &reg, &plan.plan_id, "t", Fault::StopAfterRenames(2)).unwrap();
    assert!(
        read(root, "game.json").is_some(),
        "the first two files were placed"
    );
    let inspection = fs::inspect(root, &reg).unwrap();
    assert_eq!(inspection.interrupted.len(), 1);
    assert_eq!(inspection.interrupted[0].status, "applying");
    let next = inspection.plan.plan_id;
    assert_eq!(
        fs::apply(root, &reg, &next, "t").unwrap_err().code,
        "upgrade.interrupted"
    );
    let receipt = fs::restore(root, 1, "t").unwrap();
    assert_eq!(receipt.removed, ["game.json"]);
    assert_eq!(receipt.restored, ["notes/a.note.json"]);
    assert_eq!(
        receipt.unchanged,
        ["notes/c.note.json"],
        "never placed, so already the original"
    );
    assert_eq!(read(root, "notes/a.note.json"), a_before);
    assert!(read(root, "game.json").is_none());
    assert!(
        !fs::scan(root)
            .unwrap()
            .iter()
            .any(|f| f.ends_with(".patina-upgrade-tmp"))
    );
    let after = fs::inspect(root, &reg).unwrap();
    assert!(after.interrupted.is_empty());
    assert_eq!(after.plan.plan_id, plan.plan_id);
}

#[test]
fn restore_undoes_an_upgrade_but_never_overwrites_later_edits() {
    let dir = old_project();
    let root = dir.path();
    let reg = registry();
    let plan = fs::inspect(root, &reg).unwrap().plan;
    fs::apply(root, &reg, &plan.plan_id, "t").unwrap();
    let upgraded_c = read(root, "notes/c.note.json").unwrap();
    write(
        root,
        "notes/c.note.json",
        r#"{"version":3,"body":"my edit","tags":[]}"#,
    );
    let err = fs::restore(root, 1, "t").unwrap_err();
    assert_eq!(err.code, "upgrade.changed_since_upgrade");
    assert!(err.message.contains("notes/c.note.json"));
    assert!(
        read(root, "game.json").is_some(),
        "nothing restored while one file is edited"
    );
    write(root, "notes/c.note.json", &upgraded_c);
    let receipt = fs::restore(root, 1, "studio").unwrap();
    assert_eq!(receipt.restored, ["notes/a.note.json", "notes/c.note.json"]);
    assert_eq!(read(root, "notes/a.note.json").unwrap(), r#"{"text":"a"}"#);
    assert_eq!(
        read(root, "notes/c.note.json").unwrap(),
        r#"{"version":2,"body":"c"}"#
    );
    assert!(read(root, "game.json").is_none());
    let record = fs::read_record(root, 1).unwrap();
    assert_eq!(
        (record["status"].as_str(), record["restored_by"].as_str()),
        (Some("restored"), Some("studio"))
    );
    assert_eq!(
        fs::restore(root, 1, "t").unwrap_err().code,
        "upgrade.nothing_to_restore"
    );
    assert_eq!(
        fs::inspect(root, &reg).unwrap().plan.plan_id,
        plan.plan_id,
        "the upgrade can be redone"
    );
}

#[test]
fn restore_refuses_a_damaged_backup() {
    let dir = old_project();
    let root = dir.path();
    let reg = registry();
    let plan = fs::inspect(root, &reg).unwrap().plan;
    fs::apply(root, &reg, &plan.plan_id, "t").unwrap();
    write(
        root,
        ".patina-upgrade/1/before/notes/a.note.json",
        "tampered",
    );
    assert_eq!(
        fs::restore(root, 1, "t").unwrap_err().code,
        "upgrade.backup_damaged"
    );
    assert_eq!(
        fs::restore(root, 9, "t").unwrap_err().code,
        "upgrade.no_record"
    );
}

#[test]
fn a_save_landing_mid_apply_is_kept_and_the_upgrade_rolls_back() {
    let dir = old_project();
    let root = dir.path();
    let reg = registry();
    let plan = fs::inspect(root, &reg).unwrap().plan;
    let edit = r#"{"text":"saved by someone else"}"#;
    let err = fs::apply_with_fault(
        root,
        &reg,
        &plan.plan_id,
        "t",
        Fault::EditBeforeRenameAt(1, edit),
    )
    .unwrap_err();
    assert_eq!(
        (err.code, err.path.as_deref()),
        ("upgrade.stale_plan", Some("notes/a.note.json"))
    );
    assert_eq!(
        read(root, "notes/a.note.json").unwrap(),
        edit,
        "the later save is never replaced"
    );
    assert!(
        read(root, "game.json").is_none(),
        "the file placed first was taken back out"
    );
    assert_eq!(
        fs::read_record(root, 1).unwrap()["status"],
        json!("rolled_back")
    );
    assert!(fs::inspect(root, &reg).unwrap().interrupted.is_empty());
}

#[test]
fn one_upgrade_at_a_time_and_a_stopped_patinas_lock_is_taken_over() {
    let dir = old_project();
    let root = dir.path();
    let reg = registry();
    let plan = fs::inspect(root, &reg).unwrap().plan;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    write(root, ".patina-upgrade/lock", &format!("studio {now}\n"));
    assert_eq!(
        fs::apply(root, &reg, &plan.plan_id, "t").unwrap_err().code,
        "upgrade.busy"
    );
    assert_eq!(fs::restore(root, 1, "t").unwrap_err().code, "upgrade.busy");
    assert!(read(root, "game.json").is_none());
    let old = now - fs::LOCK_STALE_AFTER_S - 1;
    write(root, ".patina-upgrade/lock", &format!("studio {old}\n"));
    fs::apply(root, &reg, &plan.plan_id, "t").unwrap();
    assert!(
        read(root, ".patina-upgrade/lock").is_none(),
        "the lock is released"
    );
}

#[test]
fn a_required_file_that_is_a_folder_blocks_instead_of_being_created() {
    let dir = old_project();
    let root = dir.path();
    std::fs::create_dir(root.join("game.json")).unwrap();
    let reg = registry();
    let plan = fs::inspect(root, &reg).unwrap().plan;
    let settings = plan.files.iter().find(|f| f.path == "game.json").unwrap();
    assert_eq!(settings.status, FileStatus::Unreadable);
    assert!(!settings.creates);
    assert_eq!(plan.status, PlanStatus::Blocked);
    assert_eq!(
        fs::apply(root, &reg, &plan.plan_id, "t").unwrap_err().code,
        "upgrade.blocked"
    );
    assert!(
        fs::history(root).unwrap().is_empty(),
        "no record for a refused apply"
    );
}

#[test]
fn a_stopped_upgrade_that_placed_nothing_closes_without_touching_later_edits() {
    let dir = old_project();
    let root = dir.path();
    let reg = registry();
    let plan = fs::inspect(root, &reg).unwrap().plan;
    fs::apply_with_fault(root, &reg, &plan.plan_id, "t", Fault::StopAfterRenames(0)).unwrap();
    assert_eq!(fs::inspect(root, &reg).unwrap().interrupted.len(), 1);
    write(
        root,
        "notes/c.note.json",
        r#"{"version":2,"body":"kept working"}"#,
    );
    let receipt = fs::restore(root, 1, "t").unwrap();
    assert_eq!(receipt.status, "abandoned");
    assert!(receipt.restored.is_empty() && receipt.removed.is_empty());
    assert_eq!(
        read(root, "notes/c.note.json").unwrap(),
        r#"{"version":2,"body":"kept working"}"#
    );
    assert!(
        !fs::scan(root)
            .unwrap()
            .iter()
            .any(|f| f.ends_with(".patina-upgrade-tmp"))
    );
    let after = fs::inspect(root, &reg).unwrap();
    assert!(after.interrupted.is_empty());
    assert_eq!(
        fs::read_record(root, 1).unwrap()["status"],
        json!("abandoned")
    );
}

#[test]
fn the_scan_reads_art_folders_and_notes_what_it_cannot_read() {
    let dir = old_project();
    let root = dir.path();
    write(root, "art/source.note.json", r#"{"version":9}"#);
    write(root, "sprites/hd/big.note.json", r#"{"version":9}"#);
    // Apple file systems keep names as UTF-8 and refuse any other name with EILSEQ (92 on
    // Apple platforms), so there is no such file to skip. Elsewhere any failure still fails.
    #[cfg(unix)]
    let unreadable_name = {
        use std::os::unix::ffi::OsStrExt;
        let name = std::ffi::OsStr::from_bytes(b"bad\xffname.note.json");
        match std::fs::write(root.join("notes").join(name), "{}") {
            Ok(()) => true,
            Err(e) if cfg!(target_vendor = "apple") && e.raw_os_error() == Some(92) => false,
            Err(e) => panic!("could not create a file whose name is not UTF-8: {e}"),
        }
    };
    #[cfg(not(unix))]
    let unreadable_name = false;
    let inspection = fs::inspect(root, &registry()).unwrap();
    for path in ["art/source.note.json", "sprites/hd/big.note.json"] {
        let f = inspection.plan.files.iter().find(|f| f.path == path);
        assert_eq!(
            f.map(|f| f.status),
            Some(FileStatus::Future),
            "files in source-art folders are read: {path}"
        );
    }
    assert_eq!(inspection.plan.status, PlanStatus::Blocked);
    assert_eq!(inspection.skipped_count, u64::from(unreadable_name));
    if unreadable_name {
        assert!(inspection.skipped[0].reason.contains("not UTF-8"));
    }
}

#[test]
fn advice_is_reported_without_changing_a_file_status_or_version() {
    let current = r#"{"version": 3, "body": "ADVISE", "tags": []}"#;
    let plan = plan_of(&[("game.json", r#"{"v": 1}"#), ("a.note.json", current)]);
    assert_eq!(
        plan.status,
        PlanStatus::Current,
        "advice never makes anything to apply"
    );
    let note = plan.files.iter().find(|f| f.path == "a.note.json").unwrap();
    assert_eq!(note.status, FileStatus::Current);
    assert_eq!(note.warnings, ["This note asks for advice."]);
    let text = plan.to_text();
    assert!(
        text.contains(
            "a.note.json (Note): version 3 [current]\n  Warning: This note asks for advice."
        ),
        "{text}"
    );
    assert!(text.contains("Already current: game.json\n"), "{text}");

    // Advice on what an upgrade produces joins the step's report.
    let older = plan_of(&[
        ("game.json", r#"{"v": 1}"#),
        ("b.note.json", r#"{"text": "ADVISE"}"#),
    ]);
    let note = older
        .files
        .iter()
        .find(|f| f.path == "b.note.json")
        .unwrap();
    assert_eq!(note.status, FileStatus::Upgrade);
    assert_eq!(note.warnings, ["This note asks for advice."]);
}
