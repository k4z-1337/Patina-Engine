//! Recovery journals have their own registry. They live under the excluded
//! backup directory and never appear as authoring inputs in a project's plan.

#[cfg(not(target_family = "wasm"))]
use super::{UPGRADE_DIR, UpgradeError, read_capped, unix_seconds};
#[cfg(not(target_family = "wasm"))]
use crate::{Edit, UpgradePlan};
use crate::{Format, FormatInfo, PlanStatus, Registry, Step, StepNotes, output::valid_output_path};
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

fn files(doc: &Value, legacy: bool) -> Result<Vec<Entry>, String> {
    let rows = doc["files"]
        .as_array()
        .filter(|r| !r.is_empty())
        .ok_or("The upgrade record has no file entries.")?;
    let mut paths = BTreeSet::new();
    let mut entries = Vec::new();
    for file in rows {
        let path = file["path"].as_str().ok_or("Missing upgrade file path.")?;
        if !valid_output_path(path) || !paths.insert(path) {
            return Err(format!("Unsafe or duplicate upgrade path {path}."));
        }
        let before = digest(file, "before_sha256")?;
        let after = digest(file, "after_sha256")?;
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
    let entries = files(doc, legacy)?;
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
    let mut doc = json!({
        "format":FORMAT, "format_version":VERSION, "id":id, "plan_id":plan.plan_id,
        "actor":actor, "created_unix_s":unix_seconds(), "status":"applying", "error":null,
        "files":edits.iter().map(|edit| json!({
            "path":edit.path, "existed":edit.before.is_some(),
            "before_sha256":edit.before.map(sha256_hex), "after_sha256":edit.after.map(sha256_hex)
        })).collect::<Vec<_>>(),
        "created_dirs":dirs, "report":plan.to_json(),
    });
    let entries = files(&doc, false).map_err(damaged)?;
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
    validate(&doc, version == 1).map_err(|e| damaged(e).at(&rel))?;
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
    #[test]
    fn recover_a_v1_stop_only_on_explicit_restore_and_preserve_the_journal() {
        use super::super::{read_record, restore, with_project_read};
        use std::fs;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let dir = root.join(UPGRADE_DIR).join("1");
        fs::create_dir_all(dir.join("before/sounds")).unwrap();
        fs::create_dir_all(root.join("sounds")).unwrap();
        let path = "sounds/bell.wav.meta.json";
        let before = "{\n  \"composer\": \"Rowan Vale\",\n  \"loop_end_samples\": 18000,\n  \"loop_start_samples\": 2000,\n  \"volume_db\": -3.0\n}";
        let mut after: Value = serde_json::from_str(before).unwrap();
        after["version"] = json!(1);
        let bytes = pretty_json(&after).unwrap();
        fs::write(root.join(path), &bytes).unwrap();
        fs::write(dir.join("before").join(path), before).unwrap();
        fs::write(dir.join(NAME), V1).unwrap();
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
