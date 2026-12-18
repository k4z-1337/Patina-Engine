//! The same bounds, script draft and undo commands as the Studio workspace.
use super::meadowbrook::{meadowbrook_copy, open};
use serde_json::json;

#[test]
fn the_sentry_script_is_discoverable_checked_previewed_and_undoable() {
    let project = meadowbrook_copy();
    let mut client = open(project.path(), true);
    let docs = client.call("docs_search", json!({"query":"player_in_area"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["signature"]
                == "patina.player_in_area(left: Int, top: Int, right: Int, bottom: Int) -> Bool"),
        "{docs}"
    );
    let path = "behaviors/guide.pscript";
    let read = json!({"path":path});
    let before = client.call("script_read", read.clone(), true);
    let original = &before["draft"];
    let source =
        include_str!("../../../../tools/distribution/recipes/combat/behaviors/sentry.pscript");
    let change = |text: &str, dry: bool| {
        json!({
            "op":"text", "path":path, "text":text, "expected_revision":original["revision"],
            "dry_run":dry
        })
    };
    let invalid = source.replacen("top: -1", "top: true", 1);
    let refused = client.call("script_edit", change(&invalid, true), true);
    assert!(
        refused["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == "PS0104"),
        "{refused}"
    );
    let preview = client.call("script_edit", change(source, true), true);
    assert_eq!(preview["diagnostics"], json!([]));
    assert_eq!(
        &client.call("script_read", read.clone(), true)["draft"],
        original
    );
    let applied = client.call("script_edit", change(source, false), true);
    assert_eq!(applied["diagnostics"], json!([]));
    assert_eq!(
        client.call("script_read", read.clone(), true)["draft"]["text"],
        source
    );
    let undo = client.call(
        "script_edit",
        json!({"path":path, "op":"undo",
        "dry_run":false,"expected_revision":applied["revision"]}),
        true,
    );
    assert_eq!(undo["sha256"], original["sha256"]);
    assert_eq!(
        client.call("script_read", read, true)["draft"]["text"],
        original["text"]
    );
}
