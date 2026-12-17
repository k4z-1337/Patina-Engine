#![cfg(not(target_family = "wasm"))]
use engine_scene::{
    ComponentDescriptor, ComponentRegistry, EntityRecord, FieldKind, FieldSpec, SceneDocument,
};
use serde_json::{Value, json};
use std::path::Path;

/// This type belongs to the test game. The MCP server has no knowledge of its component or fields.
struct Charges(u8);
fn charges_descriptor() -> ComponentDescriptor {
    static FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "remaining",
        label: "Remaining",
        tooltip: "Lantern charges before refilling.",
        category: "Equipment",
        default_value: || json!(4),
        step: Some(1.0),
        hidden: false,
        kind: FieldKind::Int {
            min: Some(0),
            max: Some(12),
        },
    }];
    ComponentDescriptor {
        stable_id: "fixture.charges",
        display_name: "Lantern charges",
        category: "Equipment",
        fields: FIELDS,
        default_json: || json!({"remaining":4}),
        serialize_entity: |world, entity| {
            world
                .get::<&Charges>(entity)
                .ok()
                .map(|c| json!({"remaining":c.0}))
        },
        apply_to_entity: |world, entity, object| {
            let count = object["remaining"]
                .as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .ok_or("Invalid lantern charge count")?;
            world
                .insert_one(entity, Charges(count))
                .map_err(|e| e.to_string())
        },
    }
}
#[test]
fn custom_game_type_flows_through_discovery_docs_validation_history_and_readback() {
    let temp = tempfile::tempdir().unwrap();
    let scene = Path::new("map.scene.json");
    let mut doc = SceneDocument::new_template("Cave", 16);
    let id = doc.allocate_entity_id();
    doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: Default::default(),
        },
    );
    doc.save_to_path(&temp.path().join(scene)).unwrap();
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(charges_descriptor());
    let set = |value: u32, dry_run: bool| json!({"label":"Fill lantern","expected_revision":"0","dry_run":dry_run,"edits":[{"op":"component.set","entity":id.0.to_string(),"component":"fixture.charges","field":"remaining","value":value}]});
    let read = json!({"entity":id.0.to_string()});
    let params = [
        ("schema_describe", json!({})),
        ("schema_describe", json!({"component":"fixture.charges"})),
        ("docs_search", json!({"query":"lantern"})),
        ("transaction_apply", set(13, true)),
        ("transaction_apply", set(7, true)),
        ("entity_get", read.clone()),
        ("transaction_apply", set(7, false)),
        ("entity_get", read.clone()),
        ("undo", json!({"expected_revision":"1"})),
        ("entity_get", read),
        ("tool_search", json!({"name":"entity_get"})),
    ];
    let mut input = vec![
        json!({"jsonrpc":"2.0","method":"initialize","id":"init","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test-game","version":"1"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
    ];
    for (id, (name, args)) in params.into_iter().enumerate() {
        input.push(json!({"jsonrpc":"2.0","method":"tools/call","id":u32::try_from(id).unwrap(),"params":{"name":name,"arguments":args}}));
    }
    let stream = input.iter().map(|v| format!("{v}\n")).collect::<String>();
    let mut output = Vec::new();
    engine_mcp::serve_scene(
        temp.path(),
        scene,
        true,
        registry,
        stream.as_bytes(),
        &mut output,
    )
    .unwrap();
    let replies = std::str::from_utf8(&output)
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| serde_json::from_str::<Value>(l).unwrap()["result"].clone())
        .collect::<Vec<_>>();
    let data = |i: usize| &replies[i]["structuredContent"];
    assert!(
        data(0)["components"]
            .as_array()
            .unwrap()
            .contains(&json!("fixture.charges"))
    );
    assert_eq!(
        data(1)["fields"][0]["schema"],
        json!({"type":"integer","minimum":0,"maximum":12})
    );
    assert_eq!(data(2)["matches"][0]["field"], "remaining");
    assert_eq!(replies[3]["isError"], true);
    assert_eq!(data(3)["expected"]["maximum"], 12);
    assert_eq!(data(3)["got"], 13);
    assert_eq!(data(3)["alternatives"], json!([{"minimum":0,"maximum":12}]));
    assert_eq!(
        data(3)["repair"],
        json!({"tool":"schema_describe","arguments":{"component":"fixture.charges"}})
    );
    assert_eq!(data(3)["mutated"], false);
    assert_eq!(data(4)["revision"], "0");
    assert!(data(4)["changes"][0].get("before").is_none());
    assert_eq!(data(5)["components"], json!({}));
    assert_eq!(data(6)["revision"], "1");
    assert_eq!(data(7)["components"]["fixture.charges"]["remaining"], 7);
    assert_eq!(data(8)["label"], "Fill lantern");
    assert_eq!(data(9)["components"], json!({}));
    assert_eq!(data(10)["matches"][0]["name"], "entity_get");
    assert_eq!(data(10)["matches"][0]["annotations"]["readOnlyHint"], true);
}
