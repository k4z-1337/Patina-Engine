//! A scene's `space` is creation-only: over MCP, every `scene.property.set` or
//! `scene.property.remove` of `space` is refused with the same typed `invalid_edit` Studio's
//! shared bus raises, previewed or applied, and nothing changes.
use super::{
    Client,
    meadowbrook::{meadowbrook_copy, open},
};
use serde_json::{Value, json};
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";
const HINT: &str = "Leave properties.space as it is: a scene's space is chosen when the scene is created. To work in another space, create a new scene.";

fn expected_schema() -> Value {
    json!({"type":"string","enum":["2d","3d"],"readOnly":true,"x-patina-creation-only":true})
}

fn transaction(edits: Value, dry_run: bool) -> Value {
    json!({"expected_revision":"0","label":"Change the scene's space","dry_run":dry_run,"edits":edits})
}

/// `edits` refused at `index`, with `got` as the value the agent sent there.
fn assert_refused(c: &mut Client, edits: &Value, index: u32, got: &Value) {
    for dry_run in [true, false] {
        let error = c.call(
            "transaction_apply",
            transaction(edits.clone(), dry_run),
            false,
        );
        assert_eq!(error["code"], "invalid_edit", "{error}");
        assert_eq!(error["index"], index, "{error}");
        assert_eq!(
            error["path"],
            format!("edits[{index}].scene.properties.space"),
            "{error}"
        );
        assert_eq!(error["component"], "scene.properties");
        assert_eq!(error["field"], "space");
        assert!(error.get("axis").is_none(), "{error}");
        assert_eq!(error["detail"], json!({"code":"scene_space_immutable"}));
        assert_eq!(error["expected"], expected_schema());
        assert_eq!(error["expected"]["readOnly"], true);
        assert_eq!(&error["got"], got, "{error}");
        assert_eq!(error["hint"], HINT);
        assert_eq!(error["alternatives"], json!([]), "{error}");
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains("a scene's space is chosen when it is created"),
            "{error}"
        );
    }
}

#[test]
fn space_edits_are_refused_typed_previewed_or_applied_and_change_nothing() {
    let project = meadowbrook_copy();
    let path = project.path().join(MAP);
    let before = fs::read(&path).unwrap();
    let mut c = open(project.path(), true);
    let initial = c.call("scene_properties", json!({}), true);
    assert!(initial["properties"].get("space").is_none());
    // Reserved until the scene format stores it: not offered as a property to add.
    assert!(
        initial["fields"]
            .as_array()
            .unwrap()
            .iter()
            .all(|f| f["key"] != "space")
    );

    for value in [json!("3d"), json!("2d"), Value::Null] {
        let edits = json!([{"op":"scene.property.set","field":"space","value":value}]);
        assert_refused(&mut c, &edits, 0, &value);
    }
    assert_refused(
        &mut c,
        &json!([{"op":"scene.property.remove","field":"space"}]),
        0,
        &Value::Null,
    );
    // After a valid edit in the same batch, the refusal is the space edit's own and the
    // whole batch is refused.
    assert_refused(
        &mut c,
        &json!([
            {"op":"scene.property.set","field":"game_projection","value":"isometric_2_to_1"},
            {"op":"scene.property.set","field":"space","value":"3d"}
        ]),
        1,
        &json!("3d"),
    );

    assert_eq!(c.call("scene_properties", json!({}), true), initial);
    let history = c.call("history_list", json!({}), true);
    assert_eq!(history["undo_count"], 0);
    assert_eq!(c.call("session_info", json!({}), true)["revision"], "0");
    assert_eq!(fs::read(&path).unwrap(), before);

    // Discoverable: the code, and the creation-only schema form.
    let docs = c.call(
        "docs_search",
        json!({"query":"scene_space_immutable"}),
        true,
    );
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hit| hit["tool"] == "transaction_apply"
                && hit["description"]
                    .as_str()
                    .unwrap()
                    .contains("scene_space_immutable")),
        "{docs}"
    );
    let form = c.call(
        "docs_search",
        json!({"query":"x-patina-creation-only","kind":"schema"}),
        true,
    );
    assert!(
        form["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hit| hit["edit_policy"] == "creation_only"
                && hit["schema"]["readOnly"] == true
                && hit["schema"]["x-patina-creation-only"] == true),
        "{form}"
    );
}

#[test]
fn a_stored_space_opens_and_stays_as_it_is() {
    let project = meadowbrook_copy();
    let path = project.path().join(MAP);
    let mut scene: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    scene["properties"]["space"] = json!("2d");
    let stored = serde_json::to_vec_pretty(&scene).unwrap();
    fs::write(&path, &stored).unwrap();
    let mut c = open(project.path(), true);
    assert_eq!(
        c.call("scene_properties", json!({}), true)["properties"]["space"],
        "2d"
    );
    assert_eq!(c.call("scene_validate", json!({}), true)["errors"], 0);
    assert_refused(
        &mut c,
        &json!([{"op":"scene.property.remove","field":"space"}]),
        0,
        &Value::Null,
    );
    assert_refused(
        &mut c,
        &json!([{"op":"scene.property.set","field":"space","value":"2d"}]),
        0,
        &json!("2d"),
    );
    assert_eq!(
        c.call("scene_properties", json!({}), true)["properties"]["space"],
        "2d"
    );
    assert_eq!(fs::read(&path).unwrap(), stored);
}
