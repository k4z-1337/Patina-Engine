//! Studio's behaviour attach and detach are `component.remove` and `component.set` of
//! `patina.behavior`: re-attaching drops the old behaviour's params, as Studio always did, and
//! saves the same map bytes as an agent's edits.
use super::{Client, command, meadowbrook::meadowbrook_copy};
use serde_json::{Value, json};
use std::fs;

const MAP: &str = "scenes/meadowbrook.scene.json";
const GUIDE: &str = "behaviors/guide.pscript";

fn revision(c: &mut Client) -> Value {
    c.call("history_list", json!({}), true)["revision"].clone()
}

fn tx(c: &mut Client, edits: Value) {
    let rev = revision(c);
    c.call(
        "transaction_apply",
        json!({"expected_revision":rev,"label":"Behaviour","dry_run":false,"edits":edits}),
        true,
    );
}

#[test]
fn studio_behaviour_attach_and_detach_save_what_an_agent_s_edits_save() {
    // Meadowbrook's guide (entity 2) has a behaviour; give it params first, in both hosts.
    let params = json!({"greeting":"hello"});
    let other = "3";
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    tx(
        &mut c,
        json!([{"op":"component.set","entity":"2","component":"patina.behavior","field":"params","value":params}]),
    );
    // Re-attach on the guide (its params dropped), attach on another entity, detach the guide.
    tx(
        &mut c,
        json!([
            {"op":"component.remove","entity":"2","component":"patina.behavior"},
            {"op":"component.set","entity":"2","component":"patina.behavior","field":"asset","value":GUIDE}
        ]),
    );
    tx(
        &mut c,
        json!([{"op":"component.set","entity":other,"component":"patina.behavior","field":"asset","value":GUIDE}]),
    );
    tx(
        &mut c,
        json!([{"op":"component.remove","entity":"2","component":"patina.behavior"}]),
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
    let id = |n: u64| engine_scene::SceneEntityId(n);
    studio
        .set_entity_property(id(2), "patina.behavior", "params", params, None)
        .unwrap();
    studio.attach_existing_behavior(id(2), GUIDE).unwrap();
    assert_eq!(
        studio.doc.entity(id(2)).unwrap().components["patina.behavior"],
        json!({"asset": GUIDE}),
        "re-attaching drops the old params"
    );
    studio
        .attach_existing_behavior(id(other.parse().unwrap()), GUIDE)
        .unwrap();
    studio.detach_behavior_from_entity(id(2)).unwrap();
    let depth = studio.undo.entries().len();
    studio.detach_behavior_from_entity(id(2)).unwrap();
    assert_eq!(
        studio.undo.entries().len(),
        depth,
        "removing a behaviour the entity lacks records nothing"
    );
    let labels: Vec<_> = studio.undo.entries().map(|e| e.label.to_owned()).collect();
    assert_eq!(
        labels[1..],
        [
            format!("Attach behavior `{GUIDE}` to #2"),
            format!("Attach behavior `{GUIDE}` to #{other}"),
            "Remove behavior from #2".to_owned()
        ]
    );
    studio.save_scene().unwrap();
    assert_eq!(
        fs::read_to_string(studio_copy.path().join(MAP)).unwrap(),
        fs::read_to_string(project.path().join(MAP)).unwrap()
    );
    // The re-attach undoes in one step, params and all.
    for _ in 0..2 {
        studio.undo().unwrap();
    }
    assert_eq!(
        studio.doc.entity(id(2)).unwrap().components["patina.behavior"]["asset"],
        GUIDE
    );
    studio.undo().unwrap();
    assert_eq!(
        studio.doc.entity(id(2)).unwrap().components["patina.behavior"]["params"],
        json!({"greeting":"hello"})
    );
}
