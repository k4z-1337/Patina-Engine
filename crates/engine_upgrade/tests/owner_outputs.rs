//! An independent annotated format and binary companions, exercised on native and WASI.
use engine_core::digest::sha256_hex;
use engine_upgrade::{
    Companion, EncodedDocument, FileStatus, Format, FormatInfo, Issue, PlanStatus, Registry, Step,
    StepContext, StepNotes, UpgradePlan, version_field,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

const MAP: &str = "a.map";
const RAW: &str = "b.raw";
const DEP: &str = "palette.map";
const CREATE: &str = "parts/new.bin";
const REPLACE: &str = "parts/tiles.bin";
const RETIRE: &str = "parts/legacy.bin";
const ORIGINAL: &str = "# 雪 \"v\" : 1\r\n{ \"v\" : 1, \"unknown\": [2.5000, \"⛄\"] }\r\n";
const EDITED: &str = "# 雪 \"v\" : 1\r\n{ \"v\" : 2, \"unknown\": [2.5000, \"⛄\"] }\r\n";
const CURRENT: &[u8] = b"# ochre\r\n{\"v\" : 2}\r\n";
const COMMENT: &[u8] = b"# umber\r\n{\"v\" : 2}\r\n";
const OLD: &[u8] = b"\xfa\0old";
const OBSOLETE: &[u8] = b"\0\xfdlegacy";

// The publication order is independent of both directory order and owner emission order.
type Transition = (&'static str, Option<&'static [u8]>, Option<&'static [u8]>);
const OUTPUTS: [Transition; 5] = [
    (CREATE, None, Some(b"\xff\0new")),
    (REPLACE, Some(OLD), Some(b"\0tiles\xfe")),
    (MAP, Some(ORIGINAL.as_bytes()), Some(EDITED.as_bytes())),
    (RAW, Some(b"\xff\x01\0\x80"), Some(b"\xff\x02\0\x80")),
    (RETIRE, Some(OBSOLETE), None),
];
type Image = BTreeMap<&'static str, &'static [u8]>;

fn image(published: usize) -> Image {
    let mut files = Image::from([(DEP, CURRENT)]);
    for (i, (path, before, after)) in OUTPUTS.into_iter().enumerate() {
        let bytes = if i < published { after } else { before };
        if let Some(bytes) = bytes {
            files.insert(path, bytes);
        }
    }
    files
}

struct Owner {
    extra: Option<String>,
}

impl Format for Owner {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "test.board",
            name: "Board",
            current: 2,
        }
    }

    fn owns(&self, path: &str) -> bool {
        path.ends_with(".map") || path == RAW
    }

    fn owns_companion(&self, owner: &str, path: &str) -> bool {
        owner.ends_with(".map") && path != "foreign.bin"
    }

    fn decode(&self, path: &str, bytes: &[u8]) -> Result<Value, Issue> {
        let invalid = || Issue::new("board.invalid", path, "Restore the board header.");
        if path == RAW {
            let [0xff, version, ..] = bytes else {
                return Err(invalid());
            };
            return Ok(json!({"v":version}));
        }
        let (_, body) = std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.split_once("\r\n"))
            .ok_or_else(invalid)?;
        serde_json::from_str(body).map_err(|_| invalid())
    }

    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        version_field(doc, "v", 0)
    }

    fn set_version(&self, doc: &mut Value, version: u32) {
        doc["v"] = json!(version);
    }

    fn steps(&self) -> Vec<Step> {
        vec![Step {
            from: 1,
            summary: "Update the board.",
            apply: |_, _| Ok(StepNotes::change("Use revision 2.")),
        }]
    }

    fn encode(
        &self,
        ctx: &StepContext<'_>,
        original: Option<&[u8]>,
        doc: Value,
    ) -> Result<EncodedDocument, String> {
        let bytes = original.ok_or("missing board")?;
        if ctx.path == RAW {
            let mut raw = bytes.to_vec();
            raw[1] = u8::try_from(self.version_of(&doc)?).map_err(|_| "bad version")?;
            return Ok(EncodedDocument::binary(raw));
        }
        if doc["break_encoder"] == true {
            return Ok(EncodedDocument::text("invalid".into()));
        }
        // Edit only the version token in the body. The annotation repeats that token.
        let (note, body) = std::str::from_utf8(bytes)
            .map_err(|_| "bad text")?
            .split_once("\r\n")
            .ok_or("missing annotation")?;
        let (left, right) = body.split_once("\"v\" : 1").ok_or("missing token")?;
        let mut out = EncodedDocument::text(format!("{note}\r\n{left}\"v\" : {}{right}", doc["v"]));
        out.companions = vec![
            Companion::Retire {
                path: RETIRE.into(),
                expected_sha256: sha256_hex(OBSOLETE),
            },
            Companion::Replace {
                path: REPLACE.into(),
                expected_sha256: sha256_hex(OLD),
                bytes: b"\0tiles\xfe".to_vec(),
            },
            Companion::Create {
                path: CREATE.into(),
                bytes: b"\xff\0new".to_vec(),
            },
        ];
        if let Some(path) = &self.extra {
            out.companions.push(Companion::Create {
                path: path.clone(),
                bytes: vec![0xff],
            });
        }
        Ok(out)
    }
}

fn registry(extra: Option<&str>) -> Registry {
    let mut registry = Registry::new();
    registry
        .register(Box::new(Owner {
            extra: extra.map(str::to_owned),
        }))
        .unwrap();
    registry
}

fn plan(files: &Image, extra: Option<&str>) -> UpgradePlan {
    let paths: Vec<_> = files.keys().rev().map(|p| (*p).to_owned()).collect();
    registry(extra).plan(&paths, &mut |p| {
        files.get(p).map(|b| b.to_vec()).ok_or_else(|| p.into())
    })
}

#[test]
fn reviewed_bytes_include_annotations_binary_outputs_and_absence() {
    let source = image(0);
    let review = plan(&source, None);
    assert_eq!(review.status, PlanStatus::Ready, "{}", review.to_text());
    let paths: Vec<_> = source.keys().map(|p| (*p).to_owned()).collect();
    assert_eq!(
        review,
        registry(None).plan(&paths, &mut |p| Ok(source[p].to_vec()))
    );
    assert_eq!(review.writes().len(), 1);
    assert_eq!(review.writes()[MAP].text, EDITED);
    let fingerprint = |bytes: &[u8]| {
        json!({
            "sha256":sha256_hex(bytes), "bytes":u64::try_from(bytes.len()).unwrap()
        })
    };
    let inputs = [MAP, RAW, DEP, RETIRE, CREATE, REPLACE]
        .map(|path| json!({"path":path, "before":source.get(path).copied().map(fingerprint)}));
    let mut expected = Vec::new();
    for (path, before, after) in OUTPUTS {
        assert_eq!(review.output_bytes(path), after, "{path}");
        let action = match (before, after) {
            (None, _) => "create",
            (_, None) => "retire",
            _ => "replace",
        };
        let owner = if path == RAW { RAW } else { MAP };
        let encoding = if path == MAP { "text" } else { "binary" };
        expected.push(json!({
            "path":path, "owner":owner, "action":action, "encoding":encoding,
            "before":before.map(fingerprint), "after":after.map(fingerprint)
        }));
    }
    let report = review.to_json();
    assert_eq!(report["inputs"], json!(inputs));
    assert_eq!(report["outputs"], json!(expected));
    // Text is 56 UTF-8 bytes. Both generations carry the 4-byte raw primary.
    assert_eq!(
        report["storage"],
        json!({"backup_bytes":73,"staged_bytes":72})
    );
    assert_eq!(review.output_bytes(DEP), None);
    assert_eq!(
        review.plan_id,
        "f65ce2c9521e707e3d965bd63a3f67d81ac09f2653f1150919b6622872cea6d9"
    );
    let mut changed = source;
    changed.insert(DEP, COMMENT);
    let saved = plan(&changed, None);
    assert_eq!(saved.outputs, review.outputs);
    assert_ne!(saved.plan_id, review.plan_id);
    let reopened = plan(&image(OUTPUTS.len()), None);
    assert_eq!(reopened.status, PlanStatus::Current);
    assert!(reopened.outputs.is_empty());
}

fn blocked(review: UpgradePlan, owner: &str, code: &str) {
    assert_eq!(review.status, PlanStatus::Blocked, "{}", review.to_text());
    let report = review.files.iter().find(|f| f.path == owner).unwrap();
    let issue = report.issue.as_ref().unwrap();
    assert_eq!(issue.code, code, "{issue:?}");
    assert!(!issue.hint.is_empty());
    assert!(review.outputs.iter().all(|o| o.owner != owner));
}

#[test]
fn reject_collisions_unsafe_names_and_unowned_companions() {
    for path in [
        CREATE,
        "parts/NEW.bin",
        "parts/new.bin/tail",
        "parts",
        MAP,
        RAW,
    ] {
        blocked(plan(&image(0), Some(path)), MAP, "upgrade.output_conflict");
    }
    for path in [
        "../outside",
        "/absolute",
        "parts\\tile",
        ".patina-upgrade/lock",
        "target/file",
        "parts/new.bin.autosave.json",
        "parts/NUL.bin",
    ] {
        blocked(
            plan(&image(0), Some(path)),
            MAP,
            "upgrade.invalid_output_path",
        );
    }
    blocked(
        plan(&image(0), Some("foreign.bin")),
        MAP,
        "upgrade.unowned_output",
    );
    let mut source = image(0);
    source.insert("second.map", ORIGINAL.as_bytes());
    let collision = plan(&source, None);
    assert_eq!(collision.status, PlanStatus::Blocked);
    assert!(collision.files.iter().any(|f| {
        f.issue
            .as_ref()
            .is_some_and(|i| i.code == "upgrade.output_conflict" && i.message.contains("parts/"))
    }));
}

#[test]
fn companion_requires_expected_presence_and_exact_original_hash() {
    for path in [CREATE, REPLACE, RETIRE] {
        let mut source = image(0);
        source.insert(path, b"");
        blocked(plan(&source, None), MAP, "upgrade.stale_output");
        if path != CREATE {
            source.remove(path);
            blocked(plan(&source, None), MAP, "upgrade.stale_output");
        }
    }
    let mut recovery = image(0);
    recovery.insert("parts/legacy.bin.autosave.json", b"unsaved");
    let review = plan(&recovery, None);
    assert_eq!(review.status, PlanStatus::Blocked);
    let owner = review.files.iter().find(|f| f.path == MAP).unwrap();
    assert_eq!(owner.status, FileStatus::NeedsDecision);
    assert!(owner.decisions.iter().any(|d| d.contains(RETIRE)));
}

#[test]
fn bad_input_bad_output_and_future_versions_never_migrate() {
    let mut source = image(0);
    source.insert(MAP, b"broken");
    blocked(plan(&source, None), MAP, "board.invalid");
    source.insert(MAP, b"# note\r\n{\"v\" : 1, \"break_encoder\":true}");
    blocked(plan(&source, None), MAP, "upgrade.result_invalid");
    source.insert(MAP, b"# future\r\n{\"v\":4294967297}");
    source.insert(RAW, b"\xff\x03\0");
    let future = plan(&source, None);
    assert_eq!(future.status, PlanStatus::Blocked);
    for path in [MAP, RAW] {
        let report = future.files.iter().find(|f| f.path == path).unwrap();
        assert_eq!(report.status, FileStatus::Future);
        assert!(report.steps.is_empty());
    }
    assert!(future.outputs.is_empty());
}

#[cfg(not(target_family = "wasm"))]
mod native {
    use super::*;
    use engine_upgrade::fs::{self, Fault, UpgradeError};
    use std::{fs as disk, path::Path};

    const ACTOR: &str = "board tests";
    const EDIT: &str = "another save";

    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (path, bytes) in image(0) {
            let dest = dir.path().join(path);
            disk::create_dir_all(dest.parent().unwrap()).unwrap();
            disk::write(dest, bytes).unwrap();
        }
        dir
    }

    fn check(root: &Path, expected: Image) {
        let paths: Vec<_> = expected.keys().copied().collect();
        assert_eq!(fs::scan(root).unwrap(), paths);
        for (path, bytes) in expected {
            assert_eq!(disk::read(root.join(path)).unwrap(), bytes, "{path}");
        }
    }

    fn original(root: &Path) {
        check(root, image(0));
        let seen = fs::inspect(root, &registry(None)).unwrap();
        assert!(seen.interrupted.is_empty());
        assert_eq!(seen.plan, plan(&image(0), None));
        fs::with_project_read(root, || ()).unwrap();
    }

    fn publications(restoring: bool) -> impl Iterator<Item = (usize, Transition)> {
        let mut order = OUTPUTS;
        if restoring {
            order.reverse();
        }
        order.into_iter().enumerate()
    }

    // Always pass the ID reviewed on the original bytes, even for stale-input cases.
    fn run(root: &Path, restoring: bool, fault: Fault) -> Result<u64, UpgradeError> {
        let id = plan(&image(0), None).plan_id;
        let first = if restoring { Fault::None } else { fault };
        let record = fs::apply_with_fault(root, &registry(None), &id, ACTOR, first)?.record;
        if restoring {
            let receipt = fs::restore_with_fault(root, record, ACTOR, fault)?;
            if matches!(fault, Fault::StopAfterRenames(_)) {
                assert_eq!(receipt.status, "restoring");
            }
        }
        Ok(record)
    }

    #[test]
    fn exact_backup_apply_reopen_and_restore() {
        let dir = project();
        let root = dir.path();
        let reg = registry(None);
        let before = fs::inspect(root, &reg).unwrap().plan;
        assert_eq!(before, plan(&image(0), None));
        check(root, image(0));
        let receipt = fs::apply(root, &reg, &before.plan_id, ACTOR).unwrap();
        assert_eq!(receipt.files, OUTPUTS.map(|(path, _, _)| path));
        let backup = root.join(receipt.backup).join("before");
        for (path, old, _) in OUTPUTS {
            let saved = backup.join(path);
            match old {
                Some(bytes) => assert_eq!(disk::read(saved).unwrap(), bytes),
                None => assert!(!saved.try_exists().unwrap()),
            }
        }
        check(root, image(OUTPUTS.len()));
        let current = fs::inspect(root, &registry(None)).unwrap().plan;
        assert_eq!(current.status, PlanStatus::Current);
        assert!(current.outputs.is_empty());
        assert_eq!(
            fs::apply(root, &reg, &current.plan_id, ACTOR)
                .unwrap_err()
                .code,
            "upgrade.nothing_to_do"
        );
        let restored = fs::restore(root, receipt.record, ACTOR).unwrap();
        assert_eq!(restored.status, "restored");
        assert_eq!(restored.removed, [CREATE]);
        assert!(restored.restored.iter().any(|p| p == RETIRE));
        original(root);
    }

    #[test]
    fn new_directories_are_undone_only_while_empty() {
        const EXTRA: &str = "added/inner/chunk.bin";
        let reg = registry(Some(EXTRA));
        for fault in [
            Fault::FailRenameAt(1),
            Fault::StopAfterRenames(1),
            Fault::None,
        ] {
            let dir = project();
            let root = dir.path();
            let reviewed = fs::inspect(root, &reg).unwrap().plan;
            assert_eq!(reviewed.outputs[0].path, EXTRA);
            let applied = fs::apply_with_fault(root, &reg, &reviewed.plan_id, ACTOR, fault);
            let mut expected = image(0);
            if matches!(fault, Fault::FailRenameAt(_)) {
                assert_eq!(applied.unwrap_err().code, "upgrade.write_failed");
            } else {
                let id = applied.unwrap().record;
                assert_eq!(disk::read(root.join(EXTRA)).unwrap(), [0xff]);
                if fault == Fault::None {
                    disk::write(root.join("added/note"), b"later").unwrap();
                    expected.insert("added/note", b"later");
                }
                fs::restore(root, id, ACTOR).unwrap();
            }
            check(root, expected);
            assert!(!root.join("added/inner").try_exists().unwrap());
            if fault != Fault::None {
                assert!(!root.join("added").try_exists().unwrap());
                assert_eq!(fs::inspect(root, &reg).unwrap().plan, reviewed);
            }
        }
    }

    #[test]
    fn saves_before_and_during_apply_invalidate_the_review() {
        for (path, bytes) in [
            (DEP, COMMENT),
            (CREATE, b"occupied"),
            (REPLACE, b"edited"),
            (RETIRE, b"edited"),
        ] {
            let dir = project();
            let root = dir.path();
            disk::write(root.join(path), bytes).unwrap();
            let stale = run(root, false, Fault::None).unwrap_err();
            assert_eq!(stale.code, "upgrade.stale_plan", "{path}");
            assert!(fs::history(root).unwrap().is_empty());
            let mut expected = image(0);
            expected.insert(path, bytes);
            check(root, expected);
        }

        let dir = project();
        let root = dir.path();
        let fault = Fault::EditPathBeforeRenameAt(OUTPUTS.len() - 1, DEP, COMMENT);
        let stale = run(root, false, fault).unwrap_err();
        assert_eq!(
            (stale.code, stale.path.as_deref()),
            ("upgrade.stale_plan", Some(DEP))
        );
        let mut expected = image(0);
        expected.insert(DEP, COMMENT);
        check(root, expected);
    }

    #[test]
    fn damaged_retired_backup_blocks_the_whole_restore() {
        let dir = project();
        let root = dir.path();
        let id = run(root, false, Fault::None).unwrap();
        let path = root
            .join(fs::UPGRADE_DIR)
            .join(id.to_string())
            .join("before")
            .join(RETIRE);
        disk::write(path, b"\xffdamaged").unwrap();
        let error = fs::restore(root, id, ACTOR).unwrap_err();
        assert_eq!(error.code, "upgrade.backup_damaged");
        check(root, image(OUTPUTS.len()));
    }

    #[test]
    fn every_interrupted_prefix_excludes_readers_and_recovers() {
        for restoring in [false, true] {
            for n in 0..=OUTPUTS.len() {
                let dir = project();
                let root = dir.path();
                let id = run(root, restoring, Fault::StopAfterRenames(n)).unwrap();
                check(root, image(if restoring { OUTPUTS.len() - n } else { n }));
                let seen = fs::inspect(root, &registry(None)).unwrap();
                let status = if restoring { "restoring" } else { "applying" };
                assert_eq!(seen.interrupted.len(), 1);
                assert_eq!(seen.interrupted[0].status, status);
                let read: Result<(), _> =
                    fs::with_project_read(root, || panic!("read a mixed generation"));
                assert_eq!(read.unwrap_err().code, "upgrade.interrupted");
                let error =
                    fs::apply(root, &registry(None), &seen.plan.plan_id, ACTOR).unwrap_err();
                assert_eq!(error.code, "upgrade.interrupted");
                fs::restore(root, id, ACTOR).unwrap();
                original(root);
            }
        }
    }

    #[test]
    fn fail_each_publication_and_verify_every_staged_write_in_both_directions() {
        for restoring in [false, true] {
            let code = if restoring {
                "upgrade.restore_failed"
            } else {
                "upgrade.write_failed"
            };
            for (i, (_, before, after)) in publications(restoring) {
                let write = if restoring { before } else { after };
                for fault in [Fault::FailRenameAt(i), Fault::CorruptStageAt(i)] {
                    if write.is_none() && matches!(fault, Fault::CorruptStageAt(_)) {
                        continue;
                    }
                    let dir = project();
                    let root = dir.path();
                    let error = run(root, restoring, fault).unwrap_err();
                    assert_eq!(error.code, code, "{restoring} {fault:?} {error}");
                    if restoring {
                        check(root, image(OUTPUTS.len()));
                        let id = fs::history(root).unwrap()[0].id;
                        fs::restore(root, id, ACTOR).unwrap();
                    }
                    original(root);
                }
            }
        }
    }

    #[test]
    fn competing_save_at_every_publication_survives_rollback() {
        for restoring in [false, true] {
            for (i, (path, _, _)) in publications(restoring) {
                let dir = project();
                let root = dir.path();
                let fault = Fault::EditBeforeRenameAt(i, EDIT);
                let error = run(root, restoring, fault).unwrap_err();
                let code = if restoring {
                    "upgrade.changed_since_upgrade"
                } else {
                    "upgrade.stale_plan"
                };
                assert_eq!((error.code, error.path.as_deref()), (code, Some(path)));
                let mut expected = image(if restoring { OUTPUTS.len() } else { 0 });
                expected.insert(path, EDIT.as_bytes());
                check(root, expected);
            }
        }
    }

    #[test]
    fn rollback_preserves_a_later_edit_to_an_already_published_file() {
        for (restoring, path) in [(false, CREATE), (true, RETIRE)] {
            let dir = project();
            let root = dir.path();
            let fault = Fault::EditPathBeforeRenameAt(OUTPUTS.len() - 1, path, EDIT.as_bytes());
            let error = run(root, restoring, fault).unwrap_err();
            assert_eq!(
                (error.code, error.path.as_deref()),
                ("upgrade.rollback_incomplete", Some(path))
            );
            assert!(!error.hint.is_empty());
            let mut expected = image(if restoring { OUTPUTS.len() } else { 0 });
            expected.insert(path, EDIT.as_bytes());
            check(root, expected);
            assert_eq!(
                fs::inspect(root, &registry(None))
                    .unwrap()
                    .interrupted
                    .len(),
                1
            );
        }
    }
}
