//! Studio's Undo History panel undoes any map entry by its ID, as an agent's `undo` with
//! `entry` does: one that a later entry builds on asks first, and confirming undoes both as
//! one change. Both hosts save the same map bytes.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use engine_scene::SceneEntityId;
use serde_json::{Value, json};
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

fn move_to(c: &mut Client, entity: u64, xy: [f64; 2]) -> Value {
    let rev = revision(c);
    c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Move","dry_run":false,"edits":[
            {"op":"component.set","entity":entity.to_string(),"component":"engine.transform","field":"xy","value":xy}
        ]}),
        true,
    );
    c.call("history_list", json!({}), true)["entries"]["listed"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["entry"]
        .clone()
}

#[test]
fn studio_undoes_any_entry_by_id_as_an_agent_does() {
    // Three moves: the guide (2), entity 3, the guide again. The first move of the guide has the
    // second on top of it; entity 3's move has nothing on top of it.
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let first = move_to(&mut c, 2, [10.0, 20.0]);
    let middle = move_to(&mut c, 3, [30.0, 40.0]);
    let last = move_to(&mut c, 2, [50.0, 60.0]);
    let rev = revision(&mut c);
    c.call(
        "undo",
        json!({"expected_revision": rev, "entry": middle}),
        true,
    );
    let rev = revision(&mut c);
    let refused = c.call(
        "undo",
        json!({"expected_revision": rev, "entry": first}),
        false,
    );
    assert_eq!(refused["code"], "undo_conflict");
    assert_eq!(refused["dependents"][0]["entry"], last);
    let rev = revision(&mut c);
    c.call(
        "undo",
        json!({"expected_revision": rev, "entry": first, "cascade": true}),
        true,
    );
    let rev = revision(&mut c);
    c.call("scene_save", json!({"expected_revision": rev}), true);
    drop(c);

    let studio_copy = meadowbrook_copy();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(studio_copy.path()).unwrap();
    studio
        .open_scene_from(&studio_copy.path().join(MAP))
        .unwrap();
    let mut ids = Vec::new();
    for (entity, xy) in [(2, [10.0, 20.0]), (3, [30.0, 40.0]), (2, [50.0, 60.0])] {
        studio
            .set_entity_property(
                SceneEntityId(entity),
                "engine.transform",
                "xy",
                json!(xy),
                None,
            )
            .unwrap();
        ids.push(studio.map_history_rows().0[0].id);
    }
    let guide = |s: &engine_editor::StudioState| {
        s.doc.entity(SceneEntityId(2)).unwrap().components["engine.transform"]["xy"].clone()
    };

    // The middle entry goes at once; the panel lists it as undone.
    studio.request_map_history_step(ids[1], true);
    assert_eq!(studio.history_prompt, None);
    assert_eq!(studio.map_history_rows().1[0].id, ids[1]);
    assert_eq!(guide(&studio), json!([50.0, 60.0]));

    // The first asks, naming the entry on top of it; Cancel changes nothing.
    studio.request_map_history_step(ids[0], true);
    let prompt = studio.history_prompt.clone().expect("a prompt");
    assert_eq!(
        (
            prompt.undo,
            prompt.entry,
            prompt.with[0].id,
            prompt.with.len()
        ),
        (true, ids[0], ids[2], 1)
    );
    studio.history_prompt = None;
    assert_eq!(guide(&studio), json!([50.0, 60.0]));
    studio.request_map_history_step(ids[0], true);
    studio.confirm_history_prompt();
    assert_eq!(studio.history_prompt, None);
    assert_eq!(studio.map_history_rows().1.len(), 3);
    studio.save_scene().unwrap();
    assert_eq!(
        fs::read_to_string(studio_copy.path().join(MAP)).unwrap(),
        fs::read_to_string(project.path().join(MAP)).unwrap()
    );

    // Redo of the last needs the first back; confirming redoes both, and Ctrl+Z still takes
    // the newest entry.
    studio.request_map_history_step(ids[2], false);
    let prompt = studio.history_prompt.clone().expect("a prompt");
    assert_eq!((prompt.undo, prompt.with[0].id), (false, ids[0]));
    studio.confirm_history_prompt();
    assert_eq!(guide(&studio), json!([50.0, 60.0]));
    assert!(studio.undo().unwrap().is_some());
    assert_eq!(guide(&studio), json!([10.0, 20.0]));
}
