//! Use the same generic component commands as Studio's Inspector.
use super::meadowbrook::{meadowbrook_copy, open};
use serde_json::json;

const MOTOR: &str = "sample.platformer";

#[test]
fn jumping_is_discoverable_checked_previewed_and_undoable() {
    let project = meadowbrook_copy();
    let mut c = open(project.path(), true);
    let schema = c.call("schema_describe", json!({"component": MOTOR}), true);
    assert_eq!(schema["component"], MOTOR);
    assert_eq!(schema["fields"].as_array().unwrap().len(), 2);
    let hits = c.call("docs_search", json!({"query":"jump_speed"}), true);
    assert!(hits.to_string().contains(MOTOR), "{hits}");
    let read = |c: &mut super::Client| {
        c.call("entity_get", json!({"entity":"3"}), true)["components"].clone()
    };
    let initial = read(&mut c);
    assert!(initial.get(MOTOR).is_none());
    let edit = |speed: i32, dry: bool| {
        json!({
            "label":"Give the player a jump", "expected_revision":"0", "dry_run":dry,
            "edits":[{"op":"component.set","entity":"3","component":MOTOR,"field":"gravity","value":900},
                     {"op":"component.set","entity":"3","component":MOTOR,"field":"jump_speed","value":speed}],
            "review":{"require_valid":true,"diff":true}
        })
    };
    let refused = c.call("transaction_apply", edit(-1, false), false);
    assert_eq!(refused["code"], "invalid_edit", "{refused}");
    assert!(refused["path"].as_str().unwrap().contains("jump_speed"));
    // The cottage must not become a second player, even in an otherwise valid batch.
    let mut bad = edit(360, false);
    bad["edits"][0]["entity"] = json!("1");
    let error = c.call("transaction_apply", bad, false);
    assert_eq!(error["code"], "review_rejected");
    assert_eq!(error["offender"]["code"], "platformer.player");
    let mut bad = edit(360, false);
    bad["edits"].as_array_mut().unwrap().push(json!({
        "op":"scene.property.set","field":"game_projection","value":"isometric_2_to_1"
    }));
    assert_eq!(
        c.call("transaction_apply", bad, false)["code"],
        "review_rejected"
    );
    assert_eq!(read(&mut c), initial);
    let preview = c.call("transaction_apply", edit(360, true), true);
    assert_eq!(preview["revision"], "0");
    assert_eq!(read(&mut c), initial);
    let applied = c.call("transaction_apply", edit(360, false), true);
    assert_eq!(applied["review"]["diff"], preview["review"]["diff"]);
    assert_eq!(read(&mut c)[MOTOR]["jump_speed"].as_f64(), Some(360.0));
    assert_eq!(c.call("scene_validate", json!({}), true)["errors"], 0);
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(read(&mut c), initial);
    assert_eq!(c.call("history_list", json!({}), true)["undo_count"], 0);
}
