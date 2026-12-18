//! Fill in missing troubleshooting information at the common tool boundary.
//! Keep domain diagnostics, conflict evidence and typed repairs intact. Never
//! echo an entire request (it may include scripts, assets or game data).
use crate::{project::Host, schema::Access};
use serde_json::{Value, json};

fn read(tool: &str, args: Value) -> Value {
    json!({"tool":tool,"arguments":args})
}

fn short(value: &Value) -> Value {
    match value {
        Value::Object(_) => json!({"type":"object"}),
        Value::Array(_) => json!({"type":"array"}),
        Value::String(s) if s.len() > 256 => json!({"type":"string","truncated":true}),
        _ => value.clone(),
    }
}

/// Prefer an enum's legal values or the actual numeric bounds over a
/// restatement of the rejected value. These are alternatives for one field.
pub(crate) fn alternatives(expected: &Value) -> Value {
    if let Some(values) = expected["enum"].as_array() {
        return Value::Array(values.iter().take(16).map(short).collect());
    }
    if expected.get("minimum").is_some() || expected.get("maximum").is_some() {
        return json!([{"minimum":expected["minimum"],"maximum":expected["maximum"]}]);
    }
    if let Some(value) = expected.get("const") {
        return json!([short(value)]);
    }
    if expected.is_object() {
        return json!([expected]);
    }
    if expected.is_null() {
        return json!([]);
    }
    json!([short(expected)])
}

fn offending_field<'a>(schema: &'a Value, args: &'a Value) -> Option<&'a str> {
    if let Some(required) = schema["required"].as_array()
        && let Some(key) = required
            .iter()
            .filter_map(Value::as_str)
            .find(|key| args.get(*key).is_none())
    {
        return Some(key);
    }
    let properties = schema["properties"].as_object()?;
    let fields = args.as_object()?;
    if schema["additionalProperties"] == false {
        for key in fields.keys() {
            if !properties.contains_key(key) && key.len() <= 128 {
                return Some(key);
            }
        }
    }
    fields
        .keys()
        .filter(|key| key.len() <= 128)
        .find(|key| {
            let v = &args[key.as_str()];
            let spec = &schema["properties"][key.as_str()];
            if let Some(allowed) = spec["enum"].as_array() {
                return !allowed.contains(v);
            }
            match spec["type"].as_str() {
                Some("string") => !v.is_string(),
                Some("integer") => !v.is_i64() && !v.is_u64(),
                Some("number") => !v.is_number(),
                Some("object") => !v.is_object(),
                Some("array") => !v.is_array(),
                Some("boolean") => !v.is_boolean(),
                _ => false,
            }
        })
        .map(String::as_str)
}

fn repair(name: &str, code: &str, path: &str, edit: &Value, cold: bool) -> Value {
    if matches!(code, "upgrade.lock_failed" | "upgrade_lock_failed") {
        // Status and history both need a working filesystem lock. Embedded
        // documentation remains readable while the project is inaccessible.
        return read("docs_search", json!({"query":"project_upgrade"}));
    }
    if matches!(
        code,
        "upgrade.generation_changed" | "upgrade.project_missing" | "upgrade.refresh_failed"
    ) {
        return read("project_upgrade", json!({"operation":"status"}));
    }
    // The recovery workspace has project_upgrade even before it can open a scene.
    if code == "upgrade.interrupted"
        || (name == "project_upgrade"
            && matches!(
                code,
                "upgrade.stale_plan" | "missing_plan_id" | "upgrade.blocked"
            ))
    {
        return read("project_upgrade", json!({"operation":"dry_run"}));
    }
    if name == "project_upgrade"
        && (matches!(code, "invalid_record" | "upgrade.no_record")
            || crate::upgrade::uncertain_outcome(code))
    {
        return read("project_upgrade", json!({"operation":"history"}));
    }
    if cold {
        return read("docs_search", json!({"query":name}));
    }
    match code {
        "revision_conflict"
        | "lease_held"
        | "permission_denied"
        | "external_change"
        | "session_hosted_by_studio"
        | "recovery_refused"
        | "game_frame_unavailable" => read("session_info", json!({})),
        "export_nothing_to_draw" => read("scene_summary", json!({})),
        "undo_conflict" | "redo_conflict" | "empty_history" | "unknown_entry" => {
            read("history_list", json!({}))
        }
        "review_rejected" | "nothing_to_change" | "export_asset_missing" => {
            read("scene_validate", json!({}))
        }
        "upgrade_required" => read("project_upgrade", json!({"operation":"dry_run"})),
        "invalid_edit" if edit["op"] == "scene.property.set" => read("scene_properties", json!({})),
        "invalid_edit" if edit["component"].as_str().is_some_and(|s| s.len() <= 256) => read(
            "schema_describe",
            json!({"component":short(&edit["component"])}),
        ),
        "invalid_edit" | "unknown_entity" | "unknown_layer" => read("scene_summary", json!({})),
        "invalid_navigation" => read("scene_properties", json!({})),
        _ if path == "component" => read("schema_describe", json!({})),
        _ => read("tool_search", json!({"name":name})),
    }
}

/// JSON-RPC retains its standard invalid-params error. This data offers the
/// same recovery path to a caller that guessed an unavailable specialist and
/// to a batch that misspelled one. Only suggest names visible to this client.
pub(crate) fn unknown_tool(host: &Host, name: &Value) -> Value {
    let grants = super::permissions(host);
    let alternatives = host
        .tools()
        .iter()
        .filter(|t| host.is_cold() || super::WORKFLOW.contains(&t.name))
        .filter(|t| super::listed(t, grants).is_some())
        .map(|t| t.name)
        .collect::<Vec<_>>();
    let repair = if host.is_cold() {
        read("docs_search", json!({"query":""}))
    } else {
        read("tool_search", json!({}))
    };
    json!({"code":"unknown_tool","message":"Unknown tool name","path":"name","offender":"name",
        "expected":"a registered tool name in the current workspace","got":short(name),"alternatives":alternatives,
        "hint":"List the available tools and look up specialists before calling them.","repair":repair,"mutated":false})
}

pub(crate) fn argument_shape(host: &Host, name: &str, value: &Value) -> Value {
    let repair = repair(
        name,
        "invalid_arguments",
        "arguments",
        &Value::Null,
        host.is_cold(),
    );
    json!({"code":"invalid_arguments","path":"arguments","offender":"arguments",
        "message":"Tool arguments must be an object","expected":{"type":"object"},"got":short(value),
        "alternatives":[{"type":"object"}],"repair":repair,"mutated":false,
        "hint":"Use the published input schema and pass a JSON object."})
}

pub(crate) fn tool_error(
    host: &Host,
    name: &str,
    access: Access,
    args: &Value,
    mut error: Value,
) -> Value {
    if !error.is_object() {
        error =
            json!({"code":"tool_failed","message":"Tool refused the request.","got":short(&error)});
    }
    let code = error["code"].as_str().unwrap_or("tool_failed").to_owned();
    let path = error["path"].as_str().unwrap_or("arguments").to_owned();
    let input = host
        .tools()
        .iter()
        .find(|t| t.name == name)
        .map(|t| &t.input)
        .unwrap_or(&Value::Null);
    let field = if path == "arguments" {
        offending_field(input, args).unwrap_or(&path)
    } else {
        &path
    };
    let edit = error["index"]
        .as_u64()
        .and_then(|i| usize::try_from(i).ok())
        .and_then(|i| args["edits"].get(i))
        .unwrap_or(&Value::Null);
    let Some(output) = error.as_object_mut() else {
        return error;
    };
    output.entry("code").or_insert_with(|| json!(code));
    output.entry("path").or_insert_with(|| json!(path));
    output
        .entry("hint")
        .or_insert_with(|| json!("Read the indicated tool schema before retrying."));
    let denied = code == "permission_denied";
    let permission = if matches!(access, Access::Execute)
        || output["hint"]
            .as_str()
            .is_some_and(|s| s.contains("--execute"))
    {
        "execute"
    } else {
        "write"
    };
    let shape = &input["properties"][field];
    let offender = output
        .get("conflict_path")
        .filter(|p| p.is_string())
        .cloned()
        .unwrap_or_else(|| json!(field));
    output.entry("offender").or_insert(offender);
    output.entry("expected").or_insert_with(|| {
        if denied {
            return json!(permission);
        }
        if code == "upgrade.stale_plan" {
            return json!("the plan_id of a fresh dry_run on unchanged input files");
        }
        if code == "upgrade.project_missing" {
            return json!("the open project folder at its original path");
        }
        if !shape.is_null() {
            return shape.clone();
        }
        if code == "invalid_arguments" && field != "arguments" {
            let keys = input["properties"]
                .as_object()
                .into_iter()
                .flat_map(|o| o.keys())
                .take(16)
                .collect::<Vec<_>>();
            return json!({"enum":keys});
        }
        match code.as_str() {
            "invalid_id" => json!("canonical decimal ID"),
            "game_frame_unavailable" => json!("shared Studio map"),
            "lease_held" => json!("available writer lease"),
            "invalid_edit" => json!("a valid scene edit"),
            "recovery_refused" => json!("a readable autosave for this unchanged scene"),
            _ => json!({"tool":name,"schema":"inputSchema"}),
        }
    });
    if !output.contains_key("got") {
        let got = if let Some(actual) = output.get("actual") {
            actual.clone()
        } else if denied {
            json!({"write":host.writable(),"execute":host.executable()})
        } else if code == "upgrade.stale_plan" {
            short(&args["plan_id"])
        } else if code == "upgrade.project_missing" {
            json!("project folder missing")
        } else if code == "invalid_arguments" && field != "arguments" && shape.is_null() {
            json!(field)
        } else if let Some(value) = args.get(field) {
            short(value)
        } else if code == "invalid_arguments" && field != "arguments" {
            Value::Null
        } else if let Some(value) = edit.get("op") {
            short(value)
        } else if let Some(holder) = output.get("holder") {
            short(holder)
        } else {
            output.get("message").map(short).unwrap_or(Value::Null)
        };
        output.insert("got".into(), got);
    }
    if !output.contains_key("alternatives") {
        let options = if code == "revision_conflict" {
            json!([output["got"]])
        } else if denied && input["properties"].get("dry_run").is_some() {
            json!([{"dry_run":true}])
        } else {
            alternatives(&output["expected"])
        };
        output.insert("alternatives".into(), options);
    }
    if !output.contains_key("repair") {
        let action = output
            .get("offender")
            .and_then(|p| p.get("repair"))
            .cloned()
            .unwrap_or_else(|| repair(name, &code, &path, edit, host.is_cold()));
        output.insert("repair".into(), action);
    }
    // Project mutation is independent of audit logging, isolated simulation
    // or diagnostics. A failed reopen can follow a successful publication.
    if code == "rollback_incomplete" || crate::upgrade::uncertain_outcome(&code) {
        output
            .entry("mutation")
            .or_insert(json!("possibly_partial"));
        output.entry("mutated").or_insert(Value::Null);
    } else {
        output
            .entry("mutated")
            .or_insert(json!(code == "reopen_failed"));
    }
    error
}

#[test]
fn upgrade_diagnostics_keep_evidence_and_offer_readable_repairs() {
    use engine_upgrade::{Comparison, fs::UpgradeError};

    // Exercise the smaller set of tools available before a scene can open.
    let root = tempfile::tempdir().unwrap();
    std::fs::write(
        root.path().join(engine_scene::project::MANIFEST),
        br#"{"name":"Mapless"}"#,
    )
    .unwrap();
    let mut host = Host::open(
        root.path(),
        None,
        None,
        crate::Permissions::default(),
        engine_scene::ComponentRegistry::new(),
    )
    .unwrap();
    for (code, hint) in [
        ("upgrade.recovery_required", "Recover the record."),
        ("upgrade.record_unconfirmed", "Check the record."),
        ("upgrade.lock_failed", "Use a filesystem with locking."),
    ] {
        let path = if code == "upgrade.lock_failed" {
            "."
        } else {
            ".patina-upgrade/1/record.json"
        };
        let error = crate::upgrade::upgrade_failure(UpgradeError {
            code,
            message: "Project access failed.".into(),
            path: Some(path.into()),
            hint: hint.into(),
            comparison: Some(Box::new(Comparison {
                expected: "reviewed state".into(),
                got: "unconfirmed state".into(),
            })),
        });
        let out = tool_error(
            &host,
            "project_upgrade",
            Access::PreviewOrWrite,
            &json!({"operation":"restore","record":"1"}),
            error,
        );
        assert_eq!(out["code"], code);
        assert_eq!(out["path"], path);
        assert_eq!(out["expected"], "reviewed state");
        assert_eq!(out["got"], "unconfirmed state");
        assert_eq!(out["hint"], hint);
        let repair = &out["repair"];
        let tool = if code == "upgrade.lock_failed" {
            assert_eq!(out["mutated"], false);
            assert_eq!(repair["arguments"], json!({"query":"project_upgrade"}));
            "docs_search"
        } else {
            assert_eq!(out["mutation"], "possibly_partial");
            assert_eq!(out.get("mutated"), Some(&Value::Null));
            assert_eq!(repair["arguments"], json!({"operation":"history"}));
            "project_upgrade"
        };
        assert_eq!(repair["tool"], tool);
        host.call(tool, Access::Read, repair["arguments"].clone())
            .unwrap();
    }
}
