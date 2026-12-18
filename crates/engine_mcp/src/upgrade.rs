//! `project_upgrade`: Studio's project upgrade over MCP, through the same `engine_upgrade`
//! operations and the same registry (`engine_sprite::upgrade::project_registry`).
use crate::{
    schema::{Access, Tool},
    session::{arguments, failure},
};
use engine_upgrade::fs::{self, UpgradeError};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

pub(crate) fn tool() -> Tool {
    Tool {
        name: "project_upgrade",
        description: "Upgrade with backup.",
        access: Access::PreviewOrWrite,
        input: json!({"type":"object","properties":{
            "operation":{"enum":["status","dry_run","apply","restore","history","report"]},
            "plan_id":{"type":"string","pattern":"^[0-9a-f]{64}$"},
            "record":{"type":"string","pattern":"^[1-9][0-9]{0,19}$"}},
            "required":["operation"],"additionalProperties":false}),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    operation: Operation,
    plan_id: Option<String>,
    record: Option<String>,
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Status,
    DryRun,
    Apply,
    Restore,
    History,
    Report,
}

/// What a call did to the project's files.
#[derive(Clone, PartialEq, Eq)]
pub(crate) enum Effect {
    None,
    /// Files were rewritten, created or removed; a host holding documents reopens them. They
    /// changed through destructive command `command` (its stable ID), described for the
    /// session's audit by `label`.
    FilesChanged {
        command: &'static str,
        label: String,
    },
}

/// A destructive command's tier, as its result reports it.
fn tier(command: &str) -> &'static str {
    engine_scene::tier::of_change(command).as_str()
}

/// The destructive commands this tool runs ([`engine_scene::tier::DESTRUCTIVE_COMMANDS`]).
const APPLY: &str = "project.upgrade.apply";
const RESTORE: &str = "project.upgrade.restore";

/// The project bytes and journal together determine the outcome. Even if the
/// bytes were put back, an unresolved record can still require recovery.
pub(crate) fn uncertain_outcome(code: &str) -> bool {
    matches!(
        code,
        "upgrade.rollback_incomplete"
            | "upgrade.restore_failed"
            | "upgrade.recovery_required"
            | "upgrade.record_unconfirmed"
    )
}

pub(crate) fn upgrade_failure(e: UpgradeError) -> Value {
    let mut error = failure(
        e.code,
        e.message,
        e.path.as_deref().unwrap_or("project"),
        &e.hint,
    );
    if let Some(check) = e.comparison {
        error["expected"] = json!(check.expected);
        error["got"] = json!(check.got);
    }
    error
}

fn registry() -> Result<engine_upgrade::Registry, Value> {
    engine_sprite::upgrade::project_registry().map_err(|e| {
        failure(
            e.code,
            e.to_string(),
            "project",
            "This is an engine bug; report it.",
        )
    })
}

/// Upgrade records as MCP lists them: the ID as the decimal string `restore` and `report` take.
fn records(list: &[fs::RecordSummary]) -> Value {
    json!(
        list.iter()
            .map(|r| json!({"record": r.id.to_string(), "status": r.status,
        "actor": r.actor, "created_unix_s": r.created_unix_s, "files": r.files,
        "plan_id": r.plan_id}))
            .collect::<Vec<_>>()
    )
}

fn record_id(record: Option<&str>) -> Result<u64, Value> {
    record
        .and_then(|r| {
            r.parse::<u64>()
                .ok()
                .filter(|n| n.to_string() == r && *n > 0)
        })
        .ok_or_else(|| {
            failure(
                "invalid_record",
                "Expected an upgrade record ID, a decimal number from history.",
                "record",
                "Read project_upgrade with operation history.",
            )
        })
}

/// Runs one `project_upgrade` call on the project at `root`. `unsaved` names work the host
/// holds unsaved, which applying or restoring would leave out of date; they are refused then.
pub(crate) fn call(
    root: &Path,
    args: Value,
    writable: bool,
    actor: &str,
    unsaved: Option<String>,
) -> Result<(Value, Effect), Value> {
    let a: Args = arguments(args)?;
    let mutating = matches!(a.operation, Operation::Apply | Operation::Restore);
    if mutating {
        if !writable {
            return Err(failure(
                "permission_denied",
                "Applying or restoring an upgrade requires --write.",
                "operation",
                "Read the dry_run report, or start a writable session.",
            ));
        }
        if let Some(what) = unsaved {
            return Err(failure(
                "unsaved_changes",
                format!("Save or discard {what} first; the upgrade rewrites project files."),
                "project",
                "Save with scene_save (or discard the drafts), then try again.",
            ));
        }
    }
    // Held for the apply or restore: no Studio window holds unsaved work meanwhile.
    let _no_studio_edits = if mutating {
        Some(match engine_scene::project::exclude_unsaved_work(root) {
            Ok(Ok(lock)) => lock,
            Ok(Err(why)) => {
                return Err(failure(
                    "studio_unsaved_changes",
                    format!(
                        "Not upgrading: {why}, and the upgrade would rewrite the files it holds."
                    ),
                    "project",
                    "Ask the person using Patina Studio to save or discard their edits, then try again.",
                ));
            }
            // The project can disappear while this session holds its writer
            // lease. Preserve permission and draft refusals above and only
            // classify a confirmed missing folder as a disconnect.
            Err(_) if matches!(root.try_exists(), Ok(false)) => {
                return Err(upgrade_failure(UpgradeError::missing_project()));
            }
            Err(e) => {
                return Err(failure(
                    "upgrade.lock_failed",
                    format!("Could not check for unsaved work in Patina Studio: {e}"),
                    engine_scene::project::UNSAVED_LOCK,
                    "Check access and filesystem locking support. If locking is unavailable, copy the complete project and journal to a local volume with locking.",
                ));
            }
        })
    } else {
        None
    };
    let registry = registry()?;
    let value = match a.operation {
        Operation::Status => {
            let i = fs::inspect(root, &registry).map_err(upgrade_failure)?;
            json!({"status": i.plan.status, "counts": i.plan.counts, "plan_id": i.plan.plan_id,
                "storage": i.plan.storage, "interrupted": records(&i.interrupted), "skipped_count": i.skipped_count})
        }
        Operation::DryRun => {
            let i = fs::inspect(root, &registry).map_err(upgrade_failure)?;
            let mut v = i.to_json();
            v["interrupted"] = records(&i.interrupted);
            v["report_text"] = json!(i.plan.to_text());
            v["formats"] = json!(registry.formats());
            // What applying this plan would be.
            v["tier"] = json!(tier(APPLY));
            v
        }
        Operation::Apply => {
            let plan_id = a.plan_id.ok_or_else(|| {
                failure(
                    "missing_plan_id",
                    "Applying needs the plan_id of the dry run you reviewed.",
                    "plan_id",
                    "Run project_upgrade with operation dry_run and pass its plan_id.",
                )
            })?;
            let r = fs::apply(root, &registry, &plan_id, actor).map_err(upgrade_failure)?;
            let v = json!({"status": "applied", "tier": tier(APPLY),
                "record": r.record.to_string(), "backup": r.backup,
                "plan_id": r.plan.plan_id, "storage": r.plan.storage,
                "files": r.files, "report_text": r.plan.to_text()});
            let label = format!("Apply upgrade {}", r.record);
            return Ok((
                v,
                Effect::FilesChanged {
                    command: APPLY,
                    label,
                },
            ));
        }
        Operation::Restore => {
            let id = record_id(a.record.as_deref())?;
            let r = fs::restore(root, id, actor).map_err(upgrade_failure)?;
            let v = json!({"status": r.status, "tier": tier(RESTORE), "record": id.to_string(),
                "restored": r.restored, "removed": r.removed, "unchanged": r.unchanged});
            let label = format!("Restore upgrade {id}");
            return Ok((
                v,
                Effect::FilesChanged {
                    command: RESTORE,
                    label,
                },
            ));
        }
        Operation::History => {
            json!({"upgrades": records(&fs::history(root).map_err(upgrade_failure)?)})
        }
        Operation::Report => {
            let id = record_id(a.record.as_deref())?;
            fs::read_record(root, id).map_err(upgrade_failure)?
        }
    };
    Ok((value, Effect::None))
}

/// Whether the folder holds a project with something to upgrade (or an upgrade to restore).
/// A new or empty folder, and a current project, offer none.
pub(crate) fn offers_upgrade(root: &Path) -> bool {
    let Ok(registry) = engine_sprite::upgrade::project_registry() else {
        return false;
    };
    fs::inspect(root, &registry).is_ok_and(|i| {
        i.plan.status != engine_upgrade::PlanStatus::Current || !i.interrupted.is_empty()
    })
}
