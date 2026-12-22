//! `entities.move` over MCP: Studio's drag of a multi-selection as one serializable edit,
//! one undo entry however many entities it lists, refused plainly, and saved to the same map
//! bytes Studio's group move saves.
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
        json!({"expected_revision":rev,"label":"Move selection","dry_run":dry_run,"edits":edits}),
        ok,
    )
}

fn xy(c: &mut Client, entity: &str) -> Value {
    c.call("entity_get", json!({"entity":entity}), true)["components"]["engine.transform"]["xy"]
        .clone()
}

#[test]
fn an_agent_moves_a_group_as_studio_does() {
    let project = meadowbrook_copy();
    let mut c = Client::launch(command(project.path(), MAP, true));
    let hits = c.call("docs_search", json!({"query":"entities.move"}), true)["matches"].clone();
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
    assert_eq!(ids.len(), 3);
    // Each entity's own transform position (null when it takes its prefab's).
    let own: Vec<Value> = ids.iter().map(|id| xy(&mut c, id)).collect();
    let group = json!([{"op":"entities.move","entities":ids,"delta":[16.0,-8.0]}]);

    // The preview gives each entity's effective position, its own or its prefab's.
    let preview = tx(&mut c, group.clone(), true, true);
    let starts: Vec<Value> = ids
        .iter()
        .map(|id| preview["changes"][0]["before"][id].clone())
        .collect();
    assert!(starts.iter().all(Value::is_array), "{preview}");
    assert_eq!(xy(&mut c, &ids[0]), own[0], "a dry run moves nothing");

    // Refused plainly, naming the field sent, with nothing changed.
    let missing = format!("{}", u64::MAX);
    for (edits, path, got) in [
        (
            json!([{"op":"entities.move","entities":[ids[0], missing],"delta":[1.0,0.0]}]),
            "edits[0].entities[1]",
            json!(missing),
        ),
        (
            json!([{"op":"entities.move","entities":[ids[0], ids[0]],"delta":[1.0,0.0]}]),
            "edits[0].entities",
            json!([ids[0], ids[0]]),
        ),
        (
            json!([{"op":"entities.move","entities":[],"delta":[1.0,0.0]}]),
            "edits[0].entities",
            json!([]),
        ),
    ] {
        let refused = tx(&mut c, edits, false, false);
        assert_eq!(
            (&refused["code"], &refused["path"], &refused["got"]),
            (&json!("invalid_edit"), &json!(path), &got),
            "{refused}"
        );
    }
    // A third number is a 3D scene's: refused where it was sent, in a preview too.
    for (edit, field, got) in [
        (
            json!({"op":"entities.move","entities":[ids[0]],"delta":[0.0,0.0,1.0]}),
            "delta",
            json!([0.0, 0.0, 1.0]),
        ),
        (
            json!({"op":"entity.spawn","position":[1.0,2.0,3.0]}),
            "position",
            json!([1.0, 2.0, 3.0]),
        ),
    ] {
        for dry_run in [true, false] {
            let refused = tx(&mut c, json!([edit]), dry_run, false);
            assert_eq!(
                (&refused["path"], &refused["got"], &refused["detail"]),
                (
                    &json!(format!("edits[0].{field}")),
                    &got,
                    &json!({"code":"position_arity","space":"2d","count":2})
                ),
                "{refused}"
            );
        }
    }
    // A zero move is refused for the same reasons, never accepted unchecked.
    let zero = tx(
        &mut c,
        json!([{"op":"entities.move","entities":[missing],"delta":[0.0,0.0]}]),
        true,
        false,
    );
    assert_eq!(
        (&zero["path"], &zero["got"]),
        (&json!("edits[0].entities[0]"), &json!(missing)),
        "{zero}"
    );
    assert!(zero["hint"].as_str().unwrap().contains("scene_summary"));
    let still = tx(
        &mut c,
        json!([{"op":"entities.move","entities":[ids[0]],"delta":[0.0,0.0]}]),
        false,
        true,
    );
    assert_eq!(still["applied"], 0, "a zero move records nothing");
    assert_eq!(revision(&mut c), "0");

    let applied = tx(&mut c, group, false, true);
    assert_eq!(applied["applied"], 1, "{applied}");
    let moved: Vec<Value> = ids.iter().map(|id| xy(&mut c, id)).collect();
    for (start, now) in starts.iter().zip(&moved) {
        let s = |v: &Value, i: usize| v[i].as_f64().unwrap();
        assert_eq!(
            (s(now, 0), s(now, 1)),
            (s(start, 0) + 16.0, s(start, 1) - 8.0)
        );
    }
    let entry = &c.call("history_list", json!({}), true)["entries"]["listed"][0];
    assert_eq!(entry["touched"].as_array().unwrap().len(), 3, "{entry}");

    let rev = revision(&mut c);
    c.call("undo", json!({"expected_revision": rev}), true);
    assert_eq!(xy(&mut c, &ids[2]), own[2]);
    let rev = revision(&mut c);
    c.call("redo", json!({"expected_revision": rev}), true);
    assert_eq!(xy(&mut c, &ids[2]), moved[2]);
    let rev = revision(&mut c);
    c.call("scene_save", json!({"expected_revision": rev}), true);
    drop(c);

    // Studio's drag of the same selection, by the same delta, in two frames of one gesture.
    let studio_copy = meadowbrook_copy();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(studio_copy.path()).unwrap();
    studio
        .open_scene_from(&studio_copy.path().join(MAP))
        .unwrap();
    studio.snap_to_grid = false;
    let id = |s: &String| engine_scene::SceneEntityId(s.parse().unwrap());
    studio.select_entity(Some(id(&ids[0])), false);
    for other in &ids[1..] {
        studio.select_entity(Some(id(other)), true);
    }
    let lead =
        |v: &Value| glam::Vec2::new(v[0].as_f64().unwrap() as f32, v[1].as_f64().unwrap() as f32);
    let start = lead(&starts[0]);
    for step in [glam::Vec2::new(10.0, -3.0), glam::Vec2::new(16.0, -8.0)] {
        studio
            .move_entity_to(id(&ids[0]), start + step, Some(7))
            .unwrap();
    }
    let entries: Vec<_> = studio.undo.entries().collect();
    assert_eq!(entries.len(), 1, "one drag is one entry");
    // The shared edit's touched paths, not a whole-document Studio-only command's.
    assert_eq!(
        entries[0].touched,
        ids.iter()
            .map(|id| format!("/entities/{id}/components/engine.transform/xy"))
            .collect::<Vec<_>>()
    );
    studio.save_scene().unwrap();
    assert_eq!(
        fs::read_to_string(studio_copy.path().join(MAP)).unwrap(),
        fs::read_to_string(project.path().join(MAP)).unwrap()
    );
}
