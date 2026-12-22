//! Prefabs over MCP: `prefab_read` and `prefab_edit`, on the same draft store and edit path as
//! Studio's prefab tab ([`engine_scene::drafts::PrefabDrafts`]).
use crate::{
    schema::{Access, Tool},
    session::{arguments, decimal, failure},
};
use engine_scene::drafts::prefab::SaveOutcome;
use engine_scene::drafts::{PrefabDraft, PrefabDraftError, PrefabDrafts, PrefabOp};
use engine_scene::{ComponentRegistry, PrefabRegistry};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// A shared-store refusal as MCP's structured error. A typed field refusal adds its detail,
/// component, field and axis, points `path` at the value (`value[k]` for an edit, the field's
/// JSON pointer `/components/<component>/<field>/<k>` for a save, an unset or a component
/// added or removed, without the field when the whole component is refused), and makes `expected` the
/// field's schema object rather than a string; `actual` stays the legacy string. A save's
/// `hint` is the detail's, followed by the save's own advice (Unset).
pub(crate) fn refusal(e: PrefabDraftError) -> Value {
    let mut v = failure(e.code, e.message, &e.field, e.hint);
    if let Some(expected) = e.expected {
        v["expected"] = json!(expected);
    }
    if let Some(r) = e.refusal {
        let mut path = if e.field == "value" {
            "value".to_owned()
        } else {
            let component = format!("/components/{}", pointer(&r.component));
            if r.field.is_empty() {
                component
            } else {
                format!("{component}/{}", pointer(&r.field))
            }
        };
        if let Some(k) = r.index {
            path.push_str(&if e.field == "value" {
                format!("[{k}]")
            } else {
                format!("/{k}")
            });
        }
        let got = r.got.clone();
        crate::session::field_invalid(&mut v, &r, path, got);
        if e.field != "value" {
            // The detail's repair, then the operation's own advice, as Studio shows it.
            v["hint"] = json!(format!("{} {}", r.detail.hint(), e.hint));
        }
    }
    if let Some(actual) = e.actual {
        v["actual"] = json!(actual);
    }
    v
}

/// `key` escaped as one JSON pointer token.
fn pointer(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

/// A count as a decimal string, as every MCP count that may grow is sent.
fn count(n: usize) -> String {
    u64::try_from(n).map_or_else(|_| u64::MAX.to_string(), |n| n.to_string())
}

/// The held draft as `prefab_read` and `prefab_edit` return it.
pub(crate) fn draft_json(draft: &PrefabDraft, registry: &ComponentRegistry) -> Value {
    let (undo, redo) = draft.history();
    let space = draft.value().space().unwrap_or_default();
    let mut out = json!({
        "revision": draft.revision().to_string(),
        "space": space,
        "saved": !draft.dirty(),
        "new_file": !draft.existed_on_disk(),
        "undo": count(undo),
        "redo": count(redo),
        "definition": draft.value(),
    });
    if let Some(angles) = crate::schema::rotations(registry, space, &draft.value().components) {
        out["euler_yxz_deg"] = angles;
    }
    out
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    path: String,
}

/// `prefab_read`: opens prefab `path` as Studio's prefab tab does (with unsaved edits from its
/// crash-recovery copy as an undoable edit) and returns the draft. Disk is untouched.
pub(crate) fn read(
    drafts: &mut PrefabDrafts,
    files: &engine_scene::project_files::ProjectExplorerState,
    root: &Path,
    prefabs: &PrefabRegistry,
    registry: &ComponentRegistry,
    args: Value,
) -> Result<Value, Value> {
    let a: Read = arguments(args)?;
    let path = a.path.replace('\\', "/");
    let mut recovered = false;
    if !drafts.contains(&path) {
        let entry = files
            .entries
            .get(&path)
            .filter(|e| e.kind == engine_scene::project_files::ProjectItemKind::Prefab)
            .ok_or_else(|| {
                failure(
                    "not_a_prefab",
                    format!("`{path}` is not a prefab the project lists."),
                    "path",
                    "Choose a path project_files lists with kind `prefab`.",
                )
            })?;
        let id = entry
            .placeable_prefab
            .clone()
            .unwrap_or_else(|| path.clone());
        recovered = drafts
            .open(root, &path, prefabs, &id)
            .map_err(refusal)?
            .recovered;
    }
    let draft = drafts.get(&path).ok_or_else(|| refusal_not_open(&path))?;
    let mut out = draft_json(draft, registry);
    out["path"] = json!(path);
    out["recovered"] = json!(recovered);
    Ok(out)
}

fn refusal_not_open(path: &str) -> Value {
    failure(
        "prefab_not_open",
        format!("Prefab `{path}` is not open."),
        "path",
        "Read it with prefab_read first.",
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum Op {
    DisplayName,
    Category,
    Thumbnail,
    Field,
    FieldEulerYxzDeg,
    UnsetField,
    AddComponent,
    RemoveComponent,
    Undo,
    Redo,
    Reload,
    Save,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    path: String,
    expected_revision: String,
    dry_run: bool,
    op: Op,
    text: Option<String>,
    component: Option<String>,
    field: Option<String>,
    value: Option<Value>,
}

fn missing(field: &'static str, op: &str) -> Value {
    failure(
        "invalid_arguments",
        format!("`{op}` needs `{field}`."),
        field,
        "Read the tool's input schema in docs_search(\"prefab_edit\").",
    )
}

/// What `prefab_edit` returns, its audit-log line when it changed something, and the prefab
/// it saved or reloaded, for the session to use as the map's defaults.
pub(crate) struct Edited {
    pub(crate) result: Value,
    pub(crate) label: Option<String>,
    pub(crate) refresh_defaults: bool,
}

/// `prefab_edit`: one op on held prefab `path`, through the shared edit path.
pub(crate) fn edit(
    drafts: &mut PrefabDrafts,
    registry: &ComponentRegistry,
    root: &Path,
    args: Value,
    writable: bool,
) -> Result<Edited, Value> {
    let a: Edit = arguments(args)?;
    if !a.dry_run && !writable {
        return Err(failure(
            "permission_denied",
            "Read-only session",
            "prefab",
            "Launch with --write to commit prefab edits.",
        ));
    }
    let rel = a.path.replace('\\', "/");
    let expected = Some(decimal(&a.expected_revision, "expected_revision")?);
    let name = match a.op {
        Op::DisplayName => "display_name",
        Op::Category => "category",
        Op::Thumbnail => "thumbnail",
        Op::Field => "field",
        Op::FieldEulerYxzDeg => "field_euler_yxz_deg",
        Op::UnsetField => "unset_field",
        Op::AddComponent => "add_component",
        Op::RemoveComponent => "remove_component",
        Op::Undo => "undo",
        Op::Redo => "redo",
        Op::Reload => "reload",
        Op::Save => "save",
    };
    let component = || {
        a.component
            .clone()
            .ok_or_else(|| missing("component", name))
    };
    let text = || a.text.clone().ok_or_else(|| missing("text", name));
    let (mut result, changed, refresh_defaults) = if let Op::Reload = a.op {
        let applied = drafts
            .reload(root, &rel, expected, a.dry_run)
            .map_err(refusal)?;
        (
            draft_json(&applied.draft, registry),
            applied.changed,
            applied.changed && !a.dry_run,
        )
    } else if let Op::Save = a.op {
        let outcome = drafts
            .save(root, &rel, expected, registry, a.dry_run)
            .map_err(refusal)?;
        let draft = drafts.get(&rel).ok_or_else(|| refusal_not_open(&rel))?;
        let mut v = draft_json(draft, registry);
        v["saved_as"] = json!(outcome.as_str());
        let wrote = outcome == SaveOutcome::Written && !a.dry_run;
        (v, wrote, wrote)
    } else {
        let op = match a.op {
            Op::DisplayName => PrefabOp::DisplayName(text()?),
            Op::Category => PrefabOp::Category(text()?),
            // An empty or absent `text` clears the thumbnail, as emptying Studio's box does.
            Op::Thumbnail => PrefabOp::Thumbnail(a.text.clone().filter(|t| !t.is_empty())),
            Op::Field => PrefabOp::Field {
                component: component()?,
                field: a.field.clone().ok_or_else(|| missing("field", name))?,
                value: a.value.clone().ok_or_else(|| missing("value", name))?,
            },
            Op::FieldEulerYxzDeg => {
                let value = a.value.clone().ok_or_else(|| missing("value", name))?;
                let euler_yxz_deg = serde_json::from_value(value.clone()).map_err(|_| {
                    let mut error = failure(
                        "prefab_field_invalid",
                        format!("`{name}` needs three numbers."),
                        "value",
                        "Send [yaw, pitch, roll] in degrees.",
                    );
                    error["got"] = value;
                    error
                })?;
                PrefabOp::Rotation {
                    component: component()?,
                    field: a.field.clone().ok_or_else(|| missing("field", name))?,
                    euler_yxz_deg,
                }
            }
            Op::UnsetField => PrefabOp::UnsetField {
                component: component()?,
                field: a.field.clone().ok_or_else(|| missing("field", name))?,
            },
            Op::AddComponent => PrefabOp::AddComponent(component()?),
            Op::RemoveComponent => PrefabOp::RemoveComponent(component()?),
            Op::Undo => PrefabOp::Undo,
            _ => PrefabOp::Redo,
        };
        let applied = drafts
            .apply(&rel, expected, op, registry, None, a.dry_run)
            .map_err(|e| {
                let mut error = refusal(e);
                // Show the angles the agent sent, not the quaternion made from them.
                if matches!(a.op, Op::FieldEulerYxzDeg) && error["path"] == "value" {
                    error["got"] = json!(a.value);
                }
                error
            })?;
        (draft_json(&applied.draft, registry), applied.changed, false)
    };
    result["path"] = json!(rel);
    result["dry_run"] = json!(a.dry_run);
    result["changed"] = json!(changed);
    let label = (changed && !a.dry_run).then(|| {
        format!(
            "{rel} · prefab {name} · revision {}",
            result["revision"].as_str().unwrap_or("")
        )
    });
    Ok(Edited {
        result,
        label,
        refresh_defaults,
    })
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "prefab_read",
            description: "Read prefab draft.",
            access: Access::Read,
            input: json!({"type":"object","properties":{"path":{"type":"string"}},
                "required":["path"],"additionalProperties":false}),
        },
        Tool {
            name: "prefab_edit",
            description: "Edit or save prefab.",
            access: Access::PreviewOrWrite,
            input: json!({"type":"object","properties":{
                "path":{"type":"string"},
                "expected_revision":{"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"},
                "dry_run":{"type":"boolean"},
                "op":{"enum":["display_name","category","thumbnail","field","field_euler_yxz_deg","unset_field","add_component","remove_component","undo","redo","reload","save"]},
                "text":{"type":"string"},
                "component":{"type":"string"},
                "field":{"type":"string"},
                "value":{}},
                "required":["path","expected_revision","dry_run","op"],"additionalProperties":false}),
        },
    ]
}
