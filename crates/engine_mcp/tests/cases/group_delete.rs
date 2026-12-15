//! `entities.delete` over MCP: Studio's Delete of a multi-selection as one serializable edit.
//! It is destructive, as `entity.delete` is (hub #3006); all or nothing; past the 256-edit
//! batch cap; one undo entry restoring the exact records; and the same map bytes as Studio's.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use serde_json::{Value, json};
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

fn tx(c: &mut Client, edits: Value, dry_run: bool, ok: bool) -> Value {
    let rev = revision(c);
    c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Delete selection","dry_run":dry_run,"edits":edits}),
        ok,
    )
}

fn count(c: &mut Client) -> Value {
    c.call("scene_summary", json!({}), true)["entity_count"].clone()
}

#[test]
fn an_agent_deletes_a_group_as_studio_does() {
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let hits = c.call("docs_search", json!({"query":"entities.delete"}), true)["matches"].clone();
    assert!(
        hits.as_array()
            .unwrap()
            .iter()
            .any(|h| h["tool"] == "transaction_apply"),
        "{hits}"
    );
    let ids: Vec<String> = c.call("scene_summary", json!({}), true)["entities"]
        .as_array()
        .unwrap()
        .iter()
        .take(3)
        .map(|e| e.as_str().unwrap().to_owned())
        .collect();
    let records: Vec<Value> = ids
        .iter()
        .map(|id| c.call("entity_get", json!({"entity":id}), true))
        .collect();
    let initial = count(&mut c);
    let group = json!([{"op":"entities.delete","entities":ids}]);

    let preview = tx(&mut c, group.clone(), true, true);
    assert_eq!(preview["tier"], "destructive", "{preview}");
    assert_eq!(
        preview["changes"][0]["before"][1]["id"],
        json!(ids[1].parse::<u64>().unwrap())
    );
    assert_eq!(count(&mut c), initial, "a dry run deletes nothing");

    // All or nothing, naming the field sent.
    let missing = format!("{}", u64::MAX);
    for (entities, path, got) in [
        (
            json!([ids[0], missing]),
            "edits[0].entities[1]",
            json!(missing),
        ),
        (
            json!([ids[0], ids[0]]),
            "edits[0].entities",
            json!([ids[0], ids[0]]),
        ),
        (json!([]), "edits[0].entities", json!([])),
    ] {
        let refused = tx(
            &mut c,
            json!([{"op":"entities.delete","entities":entities}]),
            false,
            false,
        );
        assert_eq!(
            (&refused["code"], &refused["path"], &refused["got"]),
            (&json!("invalid_edit"), &json!(path), &got),
            "{refused}"
        );
    }
    assert_eq!(
        (count(&mut c), revision(&mut c)),
        (initial.clone(), json!("0"))
    );

    let applied = tx(&mut c, group, false, true);
    assert_eq!(
        (&applied["applied"], &applied["tier"]),
        (&json!(1), &json!("destructive"))
    );
    let history = c.call("history_list", json!({}), true);
    assert_eq!(
        history["actions"].as_array().unwrap().last().unwrap()["tier"],
        "destructive"
    );
    assert_eq!(
        history["entries"]["listed"][0]["touched"],
        json!(
            ids.iter()
                .map(|id| format!("/entities/{id}"))
                .collect::<Vec<_>>()
        )
    );
    assert_eq!(count(&mut c), initial.as_u64().unwrap() - 3);
    let rev = revision(&mut c);
    c.call("undo", json!({"expected_revision": rev}), true);
    for (id, record) in ids.iter().zip(&records) {
        let mut back = c.call("entity_get", json!({"entity":id}), true);
        back["revision"] = record["revision"].clone();
        assert_eq!(&back, record, "undo restores the exact record");
    }
    let rev = revision(&mut c);
    c.call("redo", json!({"expected_revision": rev}), true);
    let rev = revision(&mut c);
    c.call("scene_save", json!({"expected_revision": rev}), true);

    // An entity the batch deletes is not held to a material binding it set first, as with
    // entity.delete: the two are the same operation (hub #3006).
    let spawned = tx(
        &mut c,
        json!([{"op":"entity.spawn","position":[0.0, 800.0]}]),
        false,
        true,
    )["created_entities"][0]
        .clone();
    for delete in [
        json!({"op":"entity.delete","entity":spawned}),
        json!({"op":"entities.delete","entities":[spawned]}),
    ] {
        let bind = json!({"op":"component.set","entity":spawned,"component":"engine.material2d",
            "field":"material","value":"Materials/missing.material.json"});
        let both = tx(&mut c, json!([bind, delete]), true, true);
        assert_eq!(both["changes"].as_array().unwrap().len(), 2, "{both}");
    }
    let rev = revision(&mut c);
    c.call("undo", json!({"expected_revision": rev}), true);

    // Past the 256-edit batch cap: 300 spawned entities deleted in one edit, undone in one step.
    let mut spawned = Vec::new();
    for _ in 0..2 {
        let spawns: Vec<_> = (0..150)
            .map(|i| json!({"op":"entity.spawn","position":[f64::from(i), 900.0]}))
            .collect();
        let made = tx(&mut c, json!(spawns), false, true);
        spawned.extend(made["created_entities"].as_array().unwrap().iter().cloned());
    }
    let before = count(&mut c);
    tx(
        &mut c,
        json!([{"op":"entities.delete","entities":spawned}]),
        false,
        true,
    );
    assert_eq!(count(&mut c), before.as_u64().unwrap() - 300);
    let rev = revision(&mut c);
    c.call("undo", json!({"expected_revision": rev}), true);
    assert_eq!(count(&mut c), before);
    drop(c);

    // Studio's Delete of the same selection saves the same map.
    let studio_copy = meadowbrook_copy();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(studio_copy.path()).unwrap();
    studio
        .open_scene_from(&studio_copy.path().join(MAP))
        .unwrap();
    let id = |s: &String| engine_scene::SceneEntityId(s.parse().unwrap());
    studio.select_entity(Some(id(&ids[0])), false);
    for other in &ids[1..] {
        studio.select_entity(Some(id(other)), true);
    }
    studio.delete_selected_entity().unwrap();
    let entries: Vec<_> = studio.undo.entries().collect();
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].touched.len(),
        3,
        "the shared edit's touched paths"
    );
    studio.save_scene().unwrap();
    assert_eq!(
        fs::read_to_string(studio_copy.path().join(MAP)).unwrap(),
        fs::read_to_string(project.path().join(MAP)).unwrap()
    );
}
