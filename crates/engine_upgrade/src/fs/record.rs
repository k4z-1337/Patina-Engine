//! Recovery journals have their own registry. They live under the excluded
//! backup directory and never appear as authoring inputs in a project's plan.

#[cfg(not(target_family = "wasm"))]
use super::{UPGRADE_DIR, UpgradeError, read_capped, unix_seconds};
#[cfg(not(target_family = "wasm"))]
use crate::{Edit, UpgradePlan};
use crate::{
    Format, FormatInfo, PlanStatus, Registry, Step, StepNotes,
    output::{Paths, valid_output_path, valid_recorded_path},
};
use engine_core::digest::sha256_hex;
use serde_json::{Value, json};
use std::collections::BTreeSet;
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

const FORMAT: &str = "patina.upgrade_record";
const VERSION: u32 = 2;
const NAME: &str = "record.json";

#[cfg(not(target_family = "wasm"))]
pub(super) fn damaged(message: impl Into<String>) -> UpgradeError {
    UpgradeError::new(
        "upgrade.backup_damaged",
        message,
        "Keep your project and backup. Recover the original journal and backup files before retrying.",
    )
}

/// The publication order is also the reverse of the order in which we restore.
pub(super) struct Entry {
    pub path: String,
    pub before: Option<String>,
    pub after: Option<String>,
}

fn digest(file: &Value, key: &str) -> Result<Option<String>, String> {
    match file.get(key) {
        Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) => {
            Ok(Some(s.clone()))
        }
        _ => Err(format!("Invalid {key} in an upgrade file entry.")),
    }
}

fn files(
    doc: &Value,
    legacy: bool,
    mut accept_path: impl FnMut(&str, bool) -> bool,
) -> Result<Vec<Entry>, String> {
    let rows = doc["files"]
        .as_array()
        .filter(|r| !r.is_empty())
        .ok_or("The upgrade record has no file entries.")?;
    let mut paths = BTreeSet::new();
    let mut entries = Vec::new();
    for file in rows {
        let path = file["path"].as_str().ok_or("Missing upgrade file path.")?;
        let before = digest(file, "before_sha256")?;
        let after = digest(file, "after_sha256")?;
        // A v2 journal may be a converted v1 journal. Its name inventory must
        // survive a move to another host, including while restore is interrupted.
        if !accept_path(path, before.is_some() && after.is_some()) || !paths.insert(path) {
            return Err(format!("Unsafe or duplicate upgrade path {path}."));
        }
        if file["existed"].as_bool() != Some(before.is_some())
            || (after.is_none() && (legacy || before.is_none()))
        {
            return Err(format!("Inconsistent presence or hashes for {path}."));
        }
        entries.push(Entry {
            path: path.to_owned(),
            before,
            after,
        });
    }
    Ok(entries)
}

#[cfg(not(target_family = "wasm"))]
fn backslash_path(doc: &Value) -> Option<&str> {
    doc["files"]
        .as_array()?
        .iter()
        .filter_map(|row| row["path"].as_str())
        .find(|path| path.contains('\\'))
}

/// Keep Preview 2's restore restriction on every host, before conversion.
#[cfg(not(target_family = "wasm"))]
pub(super) fn check_original_restore_paths(doc: &Value) -> Result<(), UpgradeError> {
    if let Some(path) = backslash_path(doc) {
        return Err(UpgradeError::new(
            "upgrade.unsafe_path",
            format!("The recorded name {path} contains a literal backslash and is only readable as history."),
            "Keep the journal and recover the original file manually from the backup on the original Unix filesystem.",
        ).at(path));
    }
    Ok(())
}

fn windows_conflict(entries: &[Entry]) -> Option<&str> {
    // Check destinations against one another without treating any existing
    // project file as authorization to use a nonportable spelling.
    let mut names = Paths::default();
    entries
        .iter()
        .find(|entry| {
            !names
                .claim_windows_restore(&entry.path, entry.before.is_some() && entry.after.is_some())
        })
        .map(|entry| entry.path.as_str())
}

/// Check the whole destination set before opening even one recorded path.
#[cfg(not(target_family = "wasm"))]
pub(super) fn check_restore_paths(entries: &[Entry]) -> Result<(), UpgradeError> {
    if cfg!(windows)
        && let Some(path) = windows_conflict(entries)
    {
        return Err(UpgradeError::new(
            "upgrade.unsafe_path",
            format!("Windows cannot restore the recorded name {path} as a distinct project file."),
            "Restore the project and its backup on the original filesystem, then rename the file there.",
        ).at(path));
    }
    Ok(())
}

// Hash only the immutable transaction fields. JSON tuples have an unambiguous
// order, including across builds with different JSON object ordering features.
fn checksum(doc: &Value, entries: &[Entry]) -> Result<String, String> {
    let files: Vec<_> = entries
        .iter()
        .map(|e| (&e.path, &e.before, &e.after))
        .collect();
    let bytes = serde_json::to_vec(&(
        doc["id"].as_u64(),
        doc["plan_id"].as_str(),
        files,
        &doc["created_dirs"],
    ))
    .map_err(|e| e.to_string())?;
    Ok(sha256_hex(&bytes))
}

fn validate(doc: &Value, legacy: bool) -> Result<Vec<Entry>, String> {
    let entries = files(doc, legacy, valid_recorded_path)?;
    if !legacy {
        let dirs = doc["created_dirs"]
            .as_array()
            .ok_or("Missing directory inventory.")?;
        for value in dirs {
            let dir = value.as_str().ok_or("Invalid directory path.")?;
            if !valid_output_path(dir)
                || !entries
                    .iter()
                    .any(|e| e.path.strip_prefix(dir).is_some_and(|s| s.starts_with('/')))
            {
                return Err(format!("Invalid created directory {dir}."));
            }
        }
        if doc["files_sha256"] != checksum(doc, &entries)? {
            return Err("The journal paths or hashes changed.".into());
        }
    }
    Ok(entries)
}

struct Journal;

impl Format for Journal {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: FORMAT,
            name: "Upgrade record",
            current: VERSION,
        }
    }
    fn owns(&self, path: &str) -> bool {
        path == NAME
    }
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        if doc["format"] != FORMAT {
            return Err("Expected a Patina upgrade record.".into());
        }
        crate::version_field(doc, "format_version", 0)
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        doc["format_version"] = json!(version);
    }
    fn steps(&self) -> Vec<Step> {
        vec![Step {
            from: 1,
            summary: "Protect the original publication order and allow resumable restore.",
            apply: |doc, _| {
                let entries = validate(doc, true)?;
                for key in ["files_sha256", "created_dirs"] {
                    if doc.get(key).is_some() {
                        return Err(format!("A version 1 extension already uses {key}."));
                    }
                }
                doc["created_dirs"] = json!([]);
                doc["files_sha256"] = json!(checksum(doc, &entries)?);
                Ok(StepNotes::change(
                    "Recorded the file checksum. Version 1 did not track new directories.",
                ))
            },
        }]
    }
    fn finish(&self, doc: Value) -> Result<String, String> {
        validate(&doc, false)?;
        crate::pretty_json(&doc)
    }
}

fn registry() -> Result<Registry, String> {
    let mut registry = Registry::new();
    registry
        .register(Box::new(Journal))
        .map_err(|e| e.to_string())?;
    Ok(registry)
}

/// Only an explicitly requested restore updates an old journal. Status and
/// history reads return the original document without writing or migrating it.
pub(super) fn for_restore(doc: Value) -> Result<(Value, Vec<Entry>), String> {
    let current = if doc["format_version"] == 1 {
        let bytes = serde_json::to_vec(&doc).map_err(|e| e.to_string())?;
        let plan = registry()?.plan(&[NAME.to_owned()], &mut |_| Ok(bytes.clone()));
        if plan.status != PlanStatus::Ready {
            return Err(plan.to_text());
        }
        let write = plan
            .output_bytes(NAME)
            .ok_or("Missing journal migration.")?;
        serde_json::from_slice(write).map_err(|e| e.to_string())?
    } else {
        doc
    };
    let entries = validate(&current, false)?;
    Ok((current, entries))
}

#[cfg(not(target_family = "wasm"))]
pub(super) fn new(
    id: u64,
    actor: &str,
    plan: &UpgradePlan,
    edits: &[Edit<'_>],
    dirs: &[String],
) -> Result<Value, UpgradeError> {
    for (i, edit) in edits.iter().enumerate() {
        let in_place = edit.before.is_some()
            && edit.after.is_some()
            && plan
                .outputs
                .get(i)
                .is_some_and(|o| o.owner == edit.path && o.path == edit.path);
        if !in_place && !valid_output_path(edit.path) {
            return Err(damaged(format!("Invalid new output path {}.", edit.path)).at(edit.path));
        }
    }
    let mut doc = json!({
        "format":FORMAT, "format_version":VERSION, "id":id, "plan_id":plan.plan_id,
        "actor":actor, "created_unix_s":unix_seconds(), "status":"applying", "error":null,
        "files":edits.iter().map(|edit| json!({
            "path":edit.path, "existed":edit.before.is_some(),
            "before_sha256":edit.before.map(sha256_hex), "after_sha256":edit.after.map(sha256_hex)
        })).collect::<Vec<_>>(),
        "created_dirs":dirs, "report":plan.to_json(),
    });
    let entries = files(&doc, false, valid_recorded_path).map_err(damaged)?;
    check_restore_paths(&entries)?;
    doc["files_sha256"] = json!(checksum(&doc, &entries).map_err(damaged)?);
    validate(&doc, false).map_err(damaged)?;
    Ok(doc)
}

#[cfg(not(target_family = "wasm"))]
pub(super) fn read(root: &Path, id: u64) -> Result<Value, UpgradeError> {
    let rel = format!("{UPGRADE_DIR}/{id}/{NAME}");
    let bytes = read_capped(root, &rel).map_err(|e| {
        UpgradeError::new(
            "upgrade.no_record",
            format!("Upgrade {id} has no readable record. {e}"),
            "List the project's upgrades and use one of their IDs.",
        )
        .at(&rel)
    })?;
    let doc: Value = serde_json::from_slice(&bytes)
        .map_err(|e| damaged(format!("Invalid JSON in upgrade {id}. {e}")).at(&rel))?;
    let version = Journal.version_of(&doc).map_err(|e| damaged(e).at(&rel))?;
    if version > VERSION {
        return Err(UpgradeError::new(
            "upgrade.future_record",
            format!(
                "Upgrade {id} uses version {version}. This build reads up to version {VERSION}."
            ),
            "Restore it with the Patina that applied it.",
        )
        .at(&rel));
    }
    if version == 0
        || doc["id"].as_u64() != Some(id)
        || !matches!(
            doc["status"].as_str(),
            Some("applying" | "applied" | "rolled_back" | "abandoned" | "restored")
        ) && !(version == VERSION && doc["status"] == "restoring")
    {
        return Err(damaged(format!("Invalid version, ID or status for upgrade {id}.")).at(&rel));
    }
    if version == 1
        && matches!(
            doc["status"].as_str(),
            Some("applied" | "rolled_back" | "abandoned" | "restored")
        )
        && backslash_path(&doc).is_some()
    {
        // Preview 2 recorded Unix filenames verbatim. Check the alternate
        // separator interpretation for traversal and aliases only. Retain
        // the original bytes and never use a normalized name for I/O.
        let mut names = Paths::default();
        files(&doc, true, |path, in_place| {
            if path.contains('\\') {
                in_place && names.claim_windows_restore(&path.replace('\\', "/"), false)
            } else {
                names.claim_windows_restore(path, in_place)
            }
        })
    } else {
        validate(&doc, version == 1)
    }
    .map_err(|e| damaged(e).at(&rel))?;
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pretty_json;

    const V1: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/upgrade/constructed/upgrade-record-v1/record.json"
    ));
    const HISTORICAL: [&str; 3] = [
        "scenes/aux.scene.json",
        "scenes/Act 1: Start.scene.json",
        "scenes/LPT².scene.json",
    ];
    const DOT_LEAF: &str = "scenes/.draft.scene.json";
    #[cfg(not(target_family = "wasm"))]
    const BACKSLASH: &str = r"scenes/chapter\intro.scene.json";

    fn completed_v1(path: &str) -> Value {
        let mut record: Value = serde_json::from_slice(V1).unwrap();
        record["status"] = json!("applied");
        record["files"][0]["path"] = json!(path);
        record["report"]["files"][0]["path"] = json!(path);
        record
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn closed_v1_backslash_names_are_history_only() {
        use super::super::{history, read_record, with_project_read};
        use std::fs;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let dir = root.join(UPGRADE_DIR).join("1");
        fs::create_dir_all(&dir).unwrap();
        for status in ["applied", "rolled_back", "abandoned", "restored"] {
            let mut old = completed_v1(BACKSLASH);
            old["status"] = json!(status);
            let bytes = serde_json::to_vec(&old).unwrap();
            fs::write(dir.join(NAME), &bytes).unwrap();
            with_project_read(root, || ()).unwrap();
            assert_eq!(history(root).unwrap()[0].status, status);
            let observed = read_record(root, 1).unwrap();
            assert_eq!(observed, old);
            let error = check_original_restore_paths(&observed).unwrap_err();
            assert_eq!(error.code, "upgrade.unsafe_path");
            assert_eq!(error.path.as_deref(), Some(BACKSLASH));
            assert!(for_restore(observed).is_err());
            if status == "applied" {
                let target = root.join("scenes/chapter/intro.scene.json");
                fs::create_dir_all(target.parent().unwrap()).unwrap();
                fs::write(&target, b"separate file").unwrap();
                #[cfg(unix)]
                fs::write(root.join(BACKSLASH), b"original name").unwrap();
                let refused = super::super::restore(root, 1, "reviewer").unwrap_err();
                assert_eq!(refused, error);
                assert_eq!(fs::read(target).unwrap(), b"separate file");
                #[cfg(unix)]
                assert_eq!(fs::read(root.join(BACKSLASH)).unwrap(), b"original name");
                assert!(!dir.join("record-v1.json").exists());
            }
            assert_eq!(fs::read(dir.join(NAME)).unwrap(), bytes);
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn closed_v1_history_refuses_ambiguous_backslash_paths() {
        use std::fs;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let dir = root.join(UPGRADE_DIR).join("1");
        fs::create_dir_all(&dir).unwrap();
        let refused = |doc: Value| {
            let bytes = serde_json::to_vec(&doc).unwrap();
            fs::write(dir.join(NAME), &bytes).unwrap();
            assert_eq!(read(root, 1).unwrap_err().code, "upgrade.backup_damaged");
            assert_eq!(fs::read(dir.join(NAME)).unwrap(), bytes);
        };
        for path in [
            r"scenes\..\outside",
            r"scenes\.\intro",
            r"\absolute",
            r"\\share\x",
            r"C:\absolute",
            r"scenes\sub\\intro",
            r".patina-upgrade\1\record.json",
            r"scenes\NUL.scene.json",
            r"scenes\intro:stream",
            r"scenes\intro.autosave.json",
        ] {
            refused(completed_v1(path));
        }
        let mut old = completed_v1(BACKSLASH);
        let mut alias = old["files"][0].clone();
        alias["path"] = json!("scenes/chapter/INTRO.scene.json");
        old["files"].as_array_mut().unwrap().push(alias);
        refused(old);
        let mut interrupted = completed_v1(BACKSLASH);
        interrupted["status"] = json!("applying");
        refused(interrupted);
        let mut created = completed_v1(BACKSLASH);
        created["files"][0]["existed"] = json!(false);
        created["files"][0]["before_sha256"] = Value::Null;
        refused(created);

        // Even with a matching checksum, a migrated journal must stay strict.
        let (mut current, mut entries) =
            for_restore(completed_v1("scenes/intro.scene.json")).unwrap();
        entries[0].path = BACKSLASH.to_owned();
        current["files"][0]["path"] = json!(BACKSLASH);
        current["files_sha256"] = json!(checksum(&current, &entries).unwrap());
        assert!(for_restore(current.clone()).is_err());
        refused(current);
    }

    #[test]
    fn old_case_distinct_names_cannot_alias_on_windows_restore() {
        for path in ["scenes/frost.scene.json", "Scenes/thaw.scene.json"] {
            let mut old = completed_v1("scenes/Frost.scene.json");
            let mut second = old["files"][0].clone();
            second["path"] = json!(path);
            old["files"].as_array_mut().unwrap().push(second);
            let (_, entries) = for_restore(old).unwrap();
            assert_eq!(windows_conflict(&entries), Some(path));
        }
    }

    #[test]
    fn historical_dot_leaf_is_an_existing_file_only() {
        let mut old = completed_v1(DOT_LEAF);
        let (converted, entries) = for_restore(old.clone()).unwrap();
        assert_eq!(windows_conflict(&entries), None);
        assert_eq!(for_restore(converted).unwrap().1[0].path, DOT_LEAF);
        old["files"][0]["existed"] = json!(false);
        old["files"][0]["before_sha256"] = Value::Null;
        assert!(for_restore(old).is_err());
    }

    #[test]
    fn historical_paths_survive_journal_conversion_and_remain_checksummed() {
        for path in HISTORICAL {
            let old = completed_v1(path);
            let (mut current, entries) = for_restore(old.clone()).unwrap();
            assert_eq!(entries[0].path, path);
            assert_eq!(windows_conflict(&entries), Some(path));
            assert_eq!(current["files"], old["files"]);
            assert_eq!(current["format_version"], 2);
            assert_eq!(for_restore(current.clone()).unwrap().0, current);
            current["files"][0]["path"] = json!("scenes/other.scene.json");
            assert!(for_restore(current).is_err());
        }
        for path in [
            "../outside",
            "scenes/../outside",
            "scenes/.",
            "scenes/..",
            "scenes/.private/.draft.scene.json",
            "scenes/.draft.autosave.json",
            "scenes/.draft.patina-upgrade-tmp",
            ".patina-mcp.lock",
            ".git",
            ".git.config",
            ".env.local",
            "/absolute",
            "C:/absolute",
            "scenes\\..\\outside",
            ".PATINA-UPGRADE/1/record.json",
        ] {
            assert!(for_restore(completed_v1(path)).is_err(), "{path}");
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn completed_v1_history_opens_and_restores_only_on_compatible_hosts() {
        use super::super::{
            Fault, history, read_record, restore, restore_with_fault, with_project_read,
        };
        use std::fs;
        for path in HISTORICAL.into_iter().chain([DOT_LEAF]) {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();
            let dir = root.join(UPGRADE_DIR).join("1");
            fs::create_dir_all(&dir).unwrap();
            let old = completed_v1(path);
            let bytes = pretty_json(&old).unwrap();
            fs::write(dir.join(NAME), &bytes).unwrap();
            with_project_read(root, || ()).unwrap();
            assert_eq!(history(root).unwrap()[0].status, "applied");
            assert_eq!(read_record(root, 1).unwrap(), old);
            assert_eq!(fs::read_to_string(dir.join(NAME)).unwrap(), bytes);

            if cfg!(windows) && path != DOT_LEAF {
                // Refuse before trying to open a device or an alternate data stream.
                for doc in [old.clone(), for_restore(old).unwrap().0] {
                    fs::write(dir.join(NAME), pretty_json(&doc).unwrap()).unwrap();
                    with_project_read(root, || ()).unwrap();
                    let error = restore(root, 1, "reviewer").unwrap_err();
                    assert_eq!(error.code, "upgrade.unsafe_path");
                    assert_eq!(error.path.as_deref(), Some(path));
                    assert!(error.hint.contains("original"));
                    assert_eq!(read_record(root, 1).unwrap(), doc);
                }
                continue;
            }

            fs::create_dir_all(dir.join("before/scenes")).unwrap();
            fs::create_dir(root.join("scenes")).unwrap();
            let (before, after) = v1_contents();
            fs::write(dir.join("before").join(path), before).unwrap();
            fs::write(root.join(path), after).unwrap();
            let stopped =
                restore_with_fault(root, 1, "reviewer", Fault::StopAfterRenames(0)).unwrap();
            assert_eq!(stopped.status, "restoring");
            let migrated = read_record(root, 1).unwrap();
            assert_eq!(migrated["format_version"], 2);
            assert_eq!(migrated["files"], old["files"]);
            assert_eq!(
                fs::read_to_string(dir.join("record-v1.json")).unwrap(),
                bytes
            );
            assert_eq!(restore(root, 1, "reviewer").unwrap().restored, [path]);
            assert_eq!(fs::read_to_string(root.join(path)).unwrap(), before);
            assert_eq!(read_record(root, 1).unwrap()["status"], "restored");
            with_project_read(root, || ()).unwrap();
        }
    }

    #[test]
    fn v1_record_has_one_adjacent_step_and_stable_v2_bytes() {
        assert_eq!(
            sha256_hex(V1),
            "1544b2c99ab683f56fad6e51cc96c1829a6f846f6e0cccfc6b67fe96109bbf4f"
        );
        let reg = registry().unwrap();
        let paths = [NAME.to_owned()];
        let plan = reg.plan(&paths, &mut |_| Ok(V1.to_vec()));
        assert_eq!(plan.status, PlanStatus::Ready, "{}", plan.to_text());
        let steps = &plan.files[0].steps;
        assert_eq!(steps.len(), 1);
        assert_eq!((steps[0].from, steps[0].to), (1, 2));
        let bytes = plan.output_bytes(NAME).unwrap();
        assert_eq!(
            sha256_hex(bytes),
            "cc2eec8588fe48d2868894262a464cde5262807fc4ccc73071b26c8c27a82848"
        );
        let (current, entries) = for_restore(serde_json::from_slice(V1).unwrap()).unwrap();
        assert_eq!(current["format_version"], 2);
        assert_eq!(entries.len(), 1);
        assert_eq!(pretty_json(&current).unwrap().as_bytes(), bytes);
        assert_eq!(
            reg.plan(&paths, &mut |_| Ok(bytes.to_vec())).status,
            PlanStatus::Current
        );
    }

    #[test]
    fn preserve_extensions_and_refuse_reserved_names_and_future_versions() {
        let mut old: Value = serde_json::from_slice(V1).unwrap();
        old["owner_note"] = json!({"x": 9007199254740993_u64});
        old["files"][0]["tool_key"] = json!(true);
        let (current, _) = for_restore(old.clone()).unwrap();
        assert_eq!(current["owner_note"], old["owner_note"]);
        assert_eq!(current["files"][0]["tool_key"], true);
        for key in ["created_dirs", "files_sha256"] {
            let mut conflict = old.clone();
            conflict[key] = json!("retained by its owner");
            assert!(for_restore(conflict).is_err());
        }
        let mut bad = current.clone();
        bad["files"][0]["path"] = json!("other.json");
        assert!(for_restore(bad).is_err());
        let mut future = current;
        future["format_version"] = json!(3);
        let reg = registry().unwrap();
        let plan = reg.plan(&[NAME.to_owned()], &mut |_| {
            Ok(serde_json::to_vec(&future).unwrap())
        });
        assert_eq!(plan.files[0].status, crate::FileStatus::Future);
        assert!(plan.outputs.is_empty());
    }

    #[cfg(not(target_family = "wasm"))]
    fn v1_contents() -> (&'static str, String) {
        let before = "{\n  \"composer\": \"Rowan Vale\",\n  \"loop_end_samples\": 18000,\n  \"loop_start_samples\": 2000,\n  \"volume_db\": -3.0\n}";
        let mut after: Value = serde_json::from_str(before).unwrap();
        after["version"] = json!(1);
        (before, pretty_json(&after).unwrap())
    }

    #[cfg(not(target_family = "wasm"))]
    fn interrupted_v1() -> tempfile::TempDir {
        use std::fs;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let dir = root.join(UPGRADE_DIR).join("1");
        fs::create_dir_all(dir.join("before/sounds")).unwrap();
        fs::create_dir_all(root.join("sounds")).unwrap();
        let path = "sounds/bell.wav.meta.json";
        let (before, bytes) = v1_contents();
        fs::write(root.join(path), &bytes).unwrap();
        fs::write(dir.join("before").join(path), before).unwrap();
        fs::write(dir.join(NAME), V1).unwrap();
        temp
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn short_v1_backup_is_completed_from_the_unchanged_journal() {
        use super::super::{read_record, restore};
        use std::fs;

        // The last case stopped after the copy, before publishing the v2 journal.
        for prefix in [&V1[..0], &V1[..V1.len() / 2], V1] {
            let temp = interrupted_v1();
            let root = temp.path();
            let copy = root.join(UPGRADE_DIR).join("1/record-v1.json");
            fs::write(&copy, prefix).unwrap();
            assert_eq!(restore(root, 1, "reviewer").unwrap().status, "restored");
            assert_eq!(fs::read(copy).unwrap(), V1);
            assert_eq!(read_record(root, 1).unwrap()["format_version"], 2);
            assert_eq!(
                fs::read_to_string(root.join("sounds/bell.wav.meta.json")).unwrap(),
                v1_contents().0
            );
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn completing_a_short_v1_backup_preserves_its_hard_linked_alias() {
        use super::super::restore;
        use std::fs;

        for prefix in [&V1[..0], &V1[..V1.len() / 2]] {
            let temp = interrupted_v1();
            let root = temp.path();
            let copy = root.join(UPGRADE_DIR).join("1/record-v1.json");
            let alias = root.join("unrelated.bin");
            fs::write(&alias, prefix).unwrap();
            fs::hard_link(&alias, &copy).unwrap();
            assert_eq!(restore(root, 1, "reviewer").unwrap().status, "restored");
            assert_eq!(fs::read(copy).unwrap(), V1);
            assert_eq!(fs::read(alias).unwrap(), prefix);
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn unrelated_v1_backup_is_never_replaced() {
        use super::super::restore;
        use std::fs;

        let mut other = V1.to_vec();
        other[0] ^= 1;
        for mismatch in [&other[..V1.len() / 2], other.as_slice()] {
            let temp = interrupted_v1();
            let root = temp.path();
            let dir = root.join(UPGRADE_DIR).join("1");
            let copy = dir.join("record-v1.json");
            fs::write(&copy, mismatch).unwrap();
            let error = restore(root, 1, "reviewer").unwrap_err();
            assert_eq!(error.code, "upgrade.backup_damaged");
            assert_eq!(
                error.path.as_deref(),
                Some(".patina-upgrade/1/record-v1.json")
            );
            assert_eq!(fs::read(copy).unwrap(), mismatch);
            assert_eq!(fs::read(dir.join(NAME)).unwrap(), V1);
            assert_eq!(
                fs::read_to_string(root.join("sounds/bell.wav.meta.json")).unwrap(),
                v1_contents().1
            );
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn recover_a_v1_stop_only_on_explicit_restore_and_preserve_the_journal() {
        use super::super::{read_record, restore, with_project_read};
        use std::fs;

        let temp = interrupted_v1();
        let root = temp.path();
        let dir = root.join(UPGRADE_DIR).join("1");
        let path = "sounds/bell.wav.meta.json";
        let (before, _) = v1_contents();
        assert_eq!(read_record(root, 1).unwrap()["format_version"], 1);
        assert_eq!(
            with_project_read(root, || ()).unwrap_err().code,
            "upgrade.interrupted"
        );
        assert_eq!(fs::read(dir.join(NAME)).unwrap(), V1);
        let receipt = restore(root, 1, "reviewer").unwrap();
        assert_eq!(receipt.restored, [path]);
        assert_eq!(fs::read_to_string(root.join(path)).unwrap(), before);
        assert_eq!(fs::read(dir.join("record-v1.json")).unwrap(), V1);
        let record = read_record(root, 1).unwrap();
        assert_eq!(record["format_version"], 2);
        assert_eq!(record["status"], "restored");
        with_project_read(root, || ()).unwrap();

        let mut future = record;
        future["format_version"] = json!(3);
        let raw = pretty_json(&future).unwrap();
        fs::write(dir.join(NAME), &raw).unwrap();
        assert_eq!(
            with_project_read(root, || ()).unwrap_err().code,
            "upgrade.future_record"
        );
        assert_eq!(
            restore(root, 1, "reviewer").unwrap_err().code,
            "upgrade.future_record"
        );
        assert_eq!(fs::read_to_string(dir.join(NAME)).unwrap(), raw);
        assert_eq!(fs::read_to_string(root.join(path)).unwrap(), before);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_v1_stop_during_backup_with_no_publication_can_be_abandoned() {
        use super::super::{restore, with_project_read};
        use std::fs;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let dir = root.join(UPGRADE_DIR).join("1");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(NAME), V1).unwrap();
        let path = root.join("sounds/bell.wav.meta.json");
        fs::create_dir(root.join("sounds")).unwrap();
        fs::write(&path, "a later save").unwrap();
        assert_eq!(restore(root, 1, "reviewer").unwrap().status, "abandoned");
        assert_eq!(fs::read_to_string(path).unwrap(), "a later save");
        with_project_read(root, || ()).unwrap();
    }
}
