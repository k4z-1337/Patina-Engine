//! The Studio Problems rows stay byte-for-byte comparable to Studio. Supply
//! actionable diagnostics in the same order, including an explicit omission
//! count when either the original page or this companion list is full.
use engine_scene::preview;
use serde_json::{Value, json};

const MAX_BYTES: u64 = 32 * 1024;

pub(super) fn collect(problems: &[Value], revision: u64) -> Vec<Value> {
    let mut rows = Vec::new();
    let mut remaining = MAX_BYTES - 2; // brackets
    for p in problems {
        let row = details(p, revision);
        let bytes = super::count(row.to_string().len());
        let Some(rest) = remaining
            .checked_sub(bytes)
            .and_then(|left| left.checked_sub(u64::from(!rows.is_empty())))
        else {
            break;
        };
        rows.push(row);
        remaining = rest;
    }
    rows
}

fn details(p: &Value, revision: u64) -> Value {
    if p.get("repair").is_some() {
        return p.clone();
    }
    let code = p["code"].as_str().unwrap_or(if p["severity"] == "warning" {
        "scene.warning"
    } else {
        "scene.error"
    });
    let entity = p["entity"].as_str();
    let mut path = entity.map_or_else(|| "scene".to_owned(), |id| format!("scene/entities/{id}"));
    let mut repair = entity.map_or_else(
        || json!({"tool":"scene_summary","arguments":{}}),
        |id| json!({"tool":"entity_get","arguments":{"entity":id}}),
    );
    let asset = &p["asset_ref"];
    let mut offender = asset.as_str().or(entity).unwrap_or("scene");
    let (expected, got, hint) = if let Some(f) = p.get("finding") {
        path = f["path"].as_str().unwrap_or(&path).to_owned();
        offender = f["code"].as_str().unwrap_or(offender);
        (f["expected"].clone(), f["got"].clone(), f["hint"].clone())
    } else if let Some(param) = p.get("parameter") {
        let key = param["name"].as_str().unwrap_or("");
        path.push_str("/components/patina.behavior/params/");
        path.push_str(&key.replace('~', "~0").replace('/', "~1"));
        offender = key;
        let expected = param["expected"]
            .as_str()
            .unwrap_or("a declared script parameter");
        (
            json!(expected),
            param["got"].clone(),
            json!("Use the script's stable parameter ID and declared type."),
        )
    } else if let Some(size) = p.get("size") {
        (
            json!({"max_bytes":size["cap"]}),
            json!({"bytes":size["bytes"]}),
            json!("Reduce or replace the asset and validate again."),
        )
    } else if let Some(fix) = p.get("fix") {
        // Only offer an executable preview of the already registered repair.
        repair = json!({"tool":fix["tool"],"arguments":{"expected_revision":revision.to_string(),
            "label":fix["label"],"edits":fix["edits"],"dry_run":true}});
        (
            json!("project path with forward slashes"),
            asset.clone(),
            json!("Review the proposed path repair in a dry run."),
        )
    } else if code == preview::SCRIPT_UNCOMPILABLE {
        path.push_str("/components/patina.behavior/asset");
        repair = json!({"tool":"script_read","arguments":{"path":asset}});
        (
            json!("a compiled behavior"),
            p["diagnostic"].clone(),
            json!("Inspect the script at the reported compiler location."),
        )
    } else if matches!(
        code,
        preview::SCRIPT_MISSING | preview::ASSET_MISSING | preview::MATERIAL_FILE_MISSING
    ) {
        if code == preview::SCRIPT_MISSING {
            path.push_str("/components/patina.behavior/asset");
        }
        repair = json!({"tool":"project_files","arguments":{"limit":32}});
        (
            json!("an existing project file"),
            asset.clone(),
            json!("Restore the file or point this reference at a matching project asset."),
        )
    } else {
        (
            json!("a scene that passes the reported check"),
            p["message"].clone(),
            json!("Inspect the affected record and preview a correction with transaction_apply."),
        )
    };
    json!({
        "code":code,"severity":p["severity"],"message":p["message"],"path":path,
        "offender":offender,"expected":expected,"got":got,"alternatives":crate::discovery::alternatives(&expected),
        "repair":repair,"hint":hint,"mutated":false
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_large_problem_list_stays_aligned_and_counts_only_the_rows_it_sent() {
        let problems = vec![
            json!({"severity":"error","entity":"4294967300","message":"broken".repeat(120)});
            256
        ];
        let rows = collect(&problems, 8);
        assert!(!rows.is_empty() && rows.len() < problems.len());
        assert!(super::super::count(json!(rows).to_string().len()) <= MAX_BYTES);
        assert_eq!(rows[0]["path"], "scene/entities/4294967300");
        assert_eq!(rows[0]["repair"]["arguments"]["entity"], "4294967300");
    }
    #[test]
    fn suggested_command_is_always_a_preview_with_the_matching_revision() {
        let p = json!({"severity":"warning","asset_ref":"small","fix":{
            "tool":"transaction_apply","label":"Paths","edits":[{"op":"asset_paths.use_slash"}]
        }});
        let row = details(&p, u64::MAX);
        assert_eq!(row["repair"]["arguments"]["dry_run"], true);
        assert_eq!(
            row["repair"]["arguments"]["expected_revision"],
            u64::MAX.to_string()
        );
    }
}
