//! A writable agent gets the same actionable issue when planning and publishing.
use super::Client;
use super::file_caps::sparse;
use super::meadowbrook::{meadowbrook_copy, open};
use super::rename_prefab_references::GUIDE;
use super::rename_references::{differ, tree};
use engine_script::scene_play::MAX_SCRIPT_BYTES;
use serde_json::{Value, json};
use std::{fs, path::Path};

fn web(client: &mut Client, dry_run: bool, success: bool) -> Value {
    client.call(
        "scene_export",
        json!({"expected_revision":"0", "target":"web", "dry_run":dry_run}),
        success,
    )
}

pub(super) fn check_issue(issue: &Value, code: &str) {
    assert_eq!(issue["code"], code, "{issue}");
    for key in ["path", "message", "hint", "expected", "got"] {
        assert!(
            issue[key].as_str().is_some_and(|s| !s.trim().is_empty()),
            "{key}: {issue}"
        );
    }
    for key in ["entity", "component", "asset"] {
        let value = issue
            .get(key)
            .unwrap_or_else(|| panic!("missing {key}: {issue}"));
        assert!(value.is_null() || value.is_string(), "{key}: {issue}");
    }
    if let Some(id) = issue["entity"].as_str() {
        assert_eq!(id.parse::<u64>().unwrap().to_string(), id);
        assert_eq!(issue["path"], format!("scene/entities/{id}"), "{issue}");
    }
}

pub(super) fn refusal(root: &Path, client: &mut Client, code: &str) -> Value {
    let plan = web(client, true, false);
    assert!(!root.join("exports").exists(), "{plan}");
    let actual = web(client, false, false);
    assert!(!root.join("exports").exists(), "{actual}");
    check_issue(&plan, code);
    assert_eq!(actual, plan);
    plan
}

#[test]
fn script_issues_distinguish_missing_large_non_text_and_bad_source() {
    let project = meadowbrook_copy();
    let root = project.path();
    let path = root.join(GUIDE);
    let source = fs::read(&path).unwrap();
    let mut client = open(root, true);
    fs::remove_file(&path).unwrap();
    let mut check = |code| {
        let issue = refusal(root, &mut client, code);
        assert_eq!(issue["entity"], "2", "{issue}");
        assert_eq!(issue["component"], "patina.behavior", "{issue}");
        assert_eq!(issue["asset"], GUIDE, "{issue}");
    };
    check("export_asset_missing");
    sparse(root, GUIDE, MAX_SCRIPT_BYTES + 1);
    check("export_asset_too_large");
    fs::write(&path, [0xff]).unwrap();
    check("export_script_encoding");
    fs::write(&path, "object Broken\n  on oops(\nend\n").unwrap();
    check("export_script_compile");

    fs::write(&path, source).unwrap();
    let before = tree(root);
    let plan = web(&mut client, true, true);
    assert_eq!(plan["ready"], true, "{plan}");
    assert!(!root.join("exports").exists());
    assert!(differ(&before, &tree(root)).is_empty());
    let receipt = web(&mut client, false, true);
    let dir = root.join(receipt["directory"].as_str().unwrap());
    assert!(dir.join("assets/scene.json").is_file());
}
