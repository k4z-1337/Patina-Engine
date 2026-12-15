//! Studio's prefab placement, single-entity drag and Delete are `entity.spawn`, `component.set`
//! and `entity.delete`: the same map bytes as an agent's edits, one undo entry each (a drag's
//! frames merged), each undone back to the map as opened.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use serde_json::{Value, json};
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

fn tx(c: &mut Client, edits: Value) -> Value {
    let rev = revision(c);
    c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Edit","dry_run":false,"edits":edits}),
        true,
    )
}

#[test]
fn studio_entity_edits_save_what_an_agent_s_edits_save() {
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let victim = c.call("scene_summary", json!({}), true)["entities"][0]
        .as_str()
        .unwrap()
        .to_owned();
    let placed = tx(
        &mut c,
        json!([{"op":"entity.spawn","position":[48.0,32.0],"prefab":"npc.villager"}]),
    )["created_entities"][0]
        .clone();
    tx(
        &mut c,
        json!([{"op":"component.set","entity":placed,"component":"engine.transform","field":"xy","value":[80.0,64.0]}]),
    );
    tx(&mut c, json!([{"op":"entity.delete","entity":victim}]));
    let rev = revision(&mut c);
    c.call("scene_save", json!({"expected_revision": rev}), true);
    drop(c);

    let studio_copy = meadowbrook_copy();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(studio_copy.path()).unwrap();
    studio
        .open_scene_from(&studio_copy.path().join(MAP))
        .unwrap();
    studio.snap_to_grid = false;
    let opened = studio.doc.clone();
    let id = studio
        .place_prefab_at("npc.villager", glam::Vec2::new(48.0, 32.0))
        .unwrap();
    assert_eq!(
        json!(id.0.to_string()),
        placed,
        "the ID an agent's spawn took"
    );
    // Two frames of one drag are one entry.
    for x in [70.0, 80.0] {
        studio
            .move_entity_to(id, glam::Vec2::new(x, 64.0), Some(5))
            .unwrap();
    }
    studio.select_entity(
        Some(engine_scene::SceneEntityId(victim.parse().unwrap())),
        false,
    );
    studio.delete_selected_entity().unwrap();
    let entries: Vec<_> = studio
        .undo
        .entries()
        .map(|e| (e.label, e.touched))
        .collect();
    assert_eq!(entries.len(), 3, "{entries:?}");
    assert_eq!(
        entries[1].1,
        [format!("/entities/{}/components/engine.transform/xy", id.0)],
        "the drag is the shared component.set"
    );
    studio.save_scene().unwrap();
    assert_eq!(
        fs::read_to_string(studio_copy.path().join(MAP)).unwrap(),
        fs::read_to_string(project.path().join(MAP)).unwrap()
    );
    // Undo walks back all three, to the map as opened.
    for _ in 0..3 {
        studio.undo().unwrap();
    }
    // An undone placement keeps its ID taken, so a redo restores it and nothing reuses it; the
    // rest of the map is as opened.
    assert_eq!(studio.doc.next_entity_id, id.0 + 1);
    let mut back = studio.doc.clone();
    back.next_entity_id = opened.next_entity_id;
    assert_eq!(back, opened);
}
