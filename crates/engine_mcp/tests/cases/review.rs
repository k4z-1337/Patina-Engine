//! The command bus reviews the final staged document before one publication.
use super::{
    Client,
    meadowbrook::{meadowbrook_copy, open},
    shared_session::{client, host},
};
use serde_json::{Value, json};
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";

fn move_guide(dry_run: bool) -> Value {
    let step = |x: i32| json!({"op":"component.set","entity":"2","component":"engine.transform","field":"xy","value":[x,32]});
    json!({"label":"Move guide closer", "expected_revision":"0","dry_run":dry_run,
        "edits":[step(-144),step(-128)],
        "review":{"diff":true,"require_valid":true}})
}

#[test]
fn final_values_only_one_inverse_and_no_lost_updates() {
    let root = meadowbrook_copy();
    let dir = tempfile::tempdir().unwrap();
    let sessions = dir.path().join("sessions");
    let _host = host(root.path(), &sessions);
    let open_agent =
        |name: &str, write| Client::launch_as(client(root.path(), &sessions, write), name);
    let mut alice = open_agent("alice", true);
    let mut bob = open_agent("bob", true);
    let mut reader = open_agent("reader", false);
    let lease = alice.call(
        "session_lease",
        json!({"op":"acquire","dry_run":false}),
        true,
    );
    let expected = json!([{"path":"/entities/2/components/engine.transform/xy","before":[-160.0,32.0],"after":[-128,32]}]);
    for client in [&mut alice, &mut bob, &mut reader] {
        let result = client.call("transaction_apply", move_guide(true), true);
        assert_eq!(result["review"]["diff"], expected);
        assert_eq!(result["review"]["validation"]["errors"], 0);
        assert_eq!(result["revision"], "0");
    }
    assert_eq!(
        reader.call("transaction_apply", move_guide(false), false)["code"],
        "permission_denied"
    );
    assert_eq!(
        bob.call("transaction_apply", move_guide(false), false)["code"],
        "lease_held"
    );
    let mut edit = move_guide(false);
    edit["idempotency_key"] = json!("move-guide");
    let commit = alice.call("transaction_apply", edit.clone(), true);
    assert_eq!(commit["review"]["diff"], expected);
    assert_eq!(commit["revision"], "1");
    assert_eq!(alice.call("transaction_apply", edit, true), commit);
    alice.call(
        "session_lease",
        json!({"op":"release","dry_run":false,"lease_id":lease["lease"]["lease_id"]}),
        true,
    );
    let stale = bob.call("transaction_apply", move_guide(false), false);
    assert_eq!(stale["code"], "revision_conflict");
    assert_eq!(stale["conflict_path"], expected[0]["path"]);
    let history = bob.call("history_list", json!({}), true);
    assert_eq!(history["undo_count"], 1);
    assert!(history["entries"].to_string().contains("Move guide closer"));
    assert!(history["actions"].to_string().contains("alice"));
    assert_eq!(
        bob.call("entity_get", json!({"entity":"2"}), true)["components"]["engine.transform"]["xy"],
        json!([-128, 32])
    );
    alice.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(
        bob.call("entity_get", json!({"entity":"2"}), true)["components"]["engine.transform"]["xy"],
        json!([-160.0, 32.0])
    );
}

#[test]
fn a_broken_import_vetoes_the_entire_batch_and_the_repair_can_reuse_the_key() {
    let root = meadowbrook_copy();
    let original = fs::read(root.path().join(MAP)).unwrap();
    let mut c = open(root.path(), true);
    let prior = c.call("history_list", json!({}), true);
    let mut request = move_guide(false);
    request["idempotency_key"] = json!("fix-art");
    request["review"]["no_new_problems"] = json!(true);
    request["edits"].as_array_mut().unwrap().push(json!({
        "op":"entity.spawn","name":"Ghost","position":[32,32],
        "components":{"engine.sprite_source":{"source":"art/missing.aseprite","sheet":"main","clip":"idle"}}
    }));
    for dry in [true, false] {
        request["dry_run"] = json!(dry);
        let refusal = c.call("transaction_apply", request.clone(), false);
        assert_eq!(refusal["code"], "review_rejected", "{refusal}");
        assert_eq!(refusal["mutated"], false);
        assert_eq!(refusal["revision"], "0");
        assert!(
            refusal["validation"]["problems"]
                .to_string()
                .contains("art/missing.aseprite")
        );
        assert_eq!(refusal["review"]["diff"].as_array().unwrap().len(), 2);
        assert_eq!(c.call("history_list", json!({}), true), prior);
        assert_eq!(c.call("scene_validate", json!({}), true)["total"], 0);
        assert_eq!(c.call("session_info", json!({}), true)["dirty"], false);
        assert_eq!(fs::read(root.path().join(MAP)).unwrap(), original);
    }
    request["edits"].as_array_mut().unwrap().pop();
    assert_eq!(c.call("transaction_apply", request, true)["revision"], "1");
    c.call("undo", json!({"expected_revision":"1"}), true);
    assert_eq!(fs::read(root.path().join(MAP)).unwrap(), original);
}

#[test]
fn a_blocked_or_inconclusive_route_discards_all_staged_edits() {
    let root = tempfile::tempdir().unwrap();
    engine_scene::SceneDocument::new_template("Gate", 8)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut c = Client::new(root.path(), true);
    let mut request = json!({"label":"Open a path","dry_run":false,"expected_revision":"0",
        "edits":[{"op":"scene.property.set","field":"navigation","value":{
            "min":[-1,0],"max":[1,0],"layers":[{"name":"Collision","solid":[1]}]}},
            {"op":"tile.paint","layer":"Collision","cell":[0,0],"tile":1}],
        "review":{"diff":true,"routes":[{"from":[-1,0],"to":[1,0]}]}});
    let before = c.call("history_list", json!({}), true);
    for (tile, expansions, code) in [
        (1, 100, "journey.unreachable_goal"),
        (0, 1, "journey.reachability_inconclusive"),
    ] {
        request["edits"][1]["tile"] = json!(tile);
        request["review"]["routes"][0]["max_expansions"] = json!(expansions);
        let result = c.call("transaction_apply", request.clone(), false);
        assert_eq!(result["code"], "review_rejected", "{result}");
        assert_eq!(result["offender"]["code"], code);
        assert_eq!(result["path"], "review.routes");
        assert_eq!(result["mutated"], false);
        assert_eq!(c.call("history_list", json!({}), true), before);
        assert!(
            c.call("scene_properties", json!({}), true)["properties"]
                .get("navigation")
                .is_none()
        );
    }
    request["review"]["routes"][0]["max_expansions"] = json!(100);
    let ok = c.call("transaction_apply", request, true);
    assert_eq!(ok["review"]["validation"]["routes"][0]["status"], "found");
    assert_eq!(ok["revision"], "1");
}
