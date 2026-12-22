//! The 3D components in a 2D map, which cannot use them: an agent finds them and reads that
//! they are for 3D scenes, every door that could add one refuses it with the same code and
//! changes nothing, and one a file already holds is reported, stops Play and export, and can
//! be removed and put back. Studio refuses in the same words.
use super::export_components::{play, with_component};
use super::export_transforms::{export, studio_export};
use super::file_caps::edit_json;
use super::meadowbrook::open;
use super::preflight_files::studio_preflight;
use super::rename_prefab_references::{KIT, MAIN, with_prefabs};
use super::uncompilable_script::{mcp_problems, studio, studio_problems};
use engine_scene::{SceneEntityId, command_bus::SceneEdit};
use serde_json::{Value, json};

const ALL: [&str; 4] = [
    "engine.camera3d",
    "engine.light3d",
    "engine.linear_motion3d",
    "engine.mesh3d",
];
const MESH: &str = "engine.mesh3d";
const WHY: &str =
    "Invalid edit of `engine.mesh3d`: it is used only in 3d documents, and this one is 2d";

fn detail() -> Value {
    json!({"code":"space_unsupported","space":"2d","supported":"3d"})
}

#[test]
fn an_agent_finds_each_component_and_reads_that_it_is_for_3d_scenes() {
    let (_project, root) = with_prefabs();
    let mut c = open(&root, false);
    let listed = c.call("schema_describe", json!({}), true);
    assert_eq!(listed["space"], "2d", "{listed}");
    assert_eq!(listed["unavailable"], json!(ALL), "{listed}");
    for id in ALL {
        assert!(
            listed["components"]
                .as_array()
                .unwrap()
                .contains(&json!(id))
        );
        let schema = c.call("schema_describe", json!({"component": id}), true);
        assert_eq!(schema["space"], "3d", "{schema}");
        for field in schema["fields"].as_array().unwrap() {
            assert_eq!(field["space"], "3d", "{field}");
            assert_ne!(field["description"], "", "{field}");
            assert_ne!(field["default"], Value::Null, "{field}");
        }
        let docs = c.call("docs_search", json!({"query": id, "kind": "schema"}), true);
        let hit = &docs["matches"][0];
        assert_eq!(
            (&hit["component"], &hit["space"]),
            (&json!(id), &json!("3d"))
        );
    }
    let field = |schema: &Value, key: &str| {
        let fields = schema["fields"].as_array().unwrap();
        fields.iter().find(|f| f["key"] == key).unwrap().clone()
    };
    let camera = c.call("schema_describe", json!({"component": ALL[0]}), true);
    assert_eq!(
        field(&camera, "msaa_samples")["schema"],
        json!({"type":"integer","enum":[1,4]})
    );
    let light = c.call("schema_describe", json!({"component": ALL[1]}), true);
    assert_eq!(
        field(&light, "direction")["schema"]["x-patina-unit-vector"],
        json!({"squared_norm_tolerance": 1e-4})
    );
    // One transform for both: which fields each space uses, and the 3D bounds.
    let transform = c.call(
        "schema_describe",
        json!({"component":"engine.transform"}),
        true,
    );
    assert!(transform.get("space").is_none(), "{transform}");
    for (key, space) in [
        ("rotation_deg", "2d"),
        ("rotation_xyzw", "3d"),
        ("scale_z", "3d"),
    ] {
        assert_eq!(field(&transform, key)["space"], space, "{transform}");
    }
    let xy = field(&transform, "xy");
    assert_eq!(
        xy["schema"],
        json!({"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2})
    );
    assert_eq!(
        xy["schema_3d"]["items"],
        json!({"type":"number","minimum":-10000.0,"maximum":10000.0})
    );
    assert!(xy.get("space").is_none(), "{xy}");
    // A 2D component and the scene's properties say so too.
    let collider = c.call(
        "schema_describe",
        json!({"component":"engine.collider2d"}),
        true,
    );
    assert_eq!(collider["space"], "2d");
    let properties = c.call("scene_properties", json!({}), true);
    for property in properties["fields"].as_array().unwrap() {
        let used = if property["key"] == "scene_id" || property["key"] == "space" {
            None
        } else {
            Some(&json!("2d")).cloned()
        };
        assert_eq!(property.get("space").cloned(), used, "{property}");
    }
}

#[test]
fn a_2d_map_and_prefab_refuse_each_component_and_the_3d_transform_fields() {
    let (_project, root) = with_prefabs();
    let mut c = open(&root, true);
    let before = c.call("entity_get", json!({"entity":"2"}), true);
    let mut refuse = |edit: Value, path: &str| {
        for dry_run in [true, false] {
            let error = c.call(
                "transaction_apply",
                json!({"label":"Add","expected_revision":"0","dry_run":dry_run,"edits":[edit]}),
                false,
            );
            assert_eq!(error["code"], "invalid_edit", "{error}");
            assert_eq!(error["path"], path, "{error}");
            assert_eq!(error["detail"], detail(), "{error}");
            assert_eq!(error["mutated"], false, "{error}");
        }
    };
    for (id, field, value) in [
        (ALL[0], "active", json!(true)),
        (ALL[1], "intensity", json!(1.0)),
        (ALL[2], "duration_ticks", json!(60)),
        (ALL[3], "source", json!("box")),
    ] {
        refuse(
            json!({"op":"component.set","entity":"2","component":id,"field":field,"value":value}),
            &format!("edits[0].{id}"),
        );
        refuse(
            json!({"op":"entity.spawn","position":[0.0,0.0],"components":{id:{field:value}}}),
            &format!("edits[0].components.{id}"),
        );
    }
    for (field, value) in [
        ("rotation_xyzw", json!([0.0, 0.0, 0.0, 1.0])),
        ("scale_z", json!(1.0)),
    ] {
        refuse(
            json!({"op":"component.set","entity":"2","component":"engine.transform","field":field,"value":value}),
            &format!("edits[0].engine.transform.{field}"),
        );
    }
    let draft = c.call("prefab_read", json!({"path": KIT}), true);
    for id in ALL {
        let error = c.call(
            "prefab_edit",
            json!({"path":KIT,"expected_revision":draft["revision"],"dry_run":false,"op":"add_component","component":id}),
            false,
        );
        assert_eq!(error["detail"], detail(), "{error}");
        assert_eq!(error["path"], format!("/components/{id}"), "{error}");
    }
    assert_eq!(c.call("entity_get", json!({"entity":"2"}), true), before);
    assert_eq!(
        c.call("history_list", json!({}), true)["undo_count"],
        json!(0)
    );
    drop(c);

    // Studio's own edit of the open map is the same command, refused in the same words.
    let mut s = studio(&root);
    let edit = SceneEdit::Set {
        entity: SceneEntityId(2),
        component: MESH.into(),
        field: "source".into(),
        value: json!("box"),
    };
    let error = SceneEdit::execute_all(
        &[edit],
        "Add",
        &mut s.undo,
        &mut s.doc,
        &s.registry,
        &s.prefabs,
        None,
    )
    .unwrap_err();
    assert!(error.to_string().contains(WHY), "{error}");
}

#[test]
fn a_stored_one_is_reported_stops_play_and_export_and_can_be_removed_and_put_back() {
    let (_project, root) = with_component(MAIN, "2", MESH, json!({"source":"sphere"}));
    edit_json(&root, MAIN, |m| m["schema_version"] = json!(4));
    let map = std::fs::read(root.join(MAIN)).unwrap();
    let reported = |problems: &[Value]| {
        problems.iter().any(|p| {
            p["entity"] == "2" && p["code"] == "space_unsupported" && p["message"] == json!(WHY)
        })
    };
    let want = format!("Scene entity 2: {WHY}");
    let mut c = open(&root, true);
    assert!(
        reported(&mcp_problems(&mut c)),
        "{:?}",
        mcp_problems(&mut c)
    );
    for dry_run in [true, false] {
        let error = export(&mut c, "0", dry_run);
        assert_eq!(error["message"], json!(want), "{error}");
        assert_eq!(error["code"], "export_component_unsupported", "{error}");
        assert_eq!(error["component"], MESH, "{error}");
        assert_eq!(error["refusal"]["component"], MESH, "{error}");
        assert_eq!(error["refusal"]["detail"], detail(), "{error}");
    }
    drop(c);
    assert!(reported(&studio_problems(&studio(&root))));
    assert_eq!(play(&root), Err(WHY.to_owned()));
    assert_eq!(studio_preflight(&root), Some(want.clone()));
    assert_eq!(studio_export(&root), Err(want));
    assert!(!root.join("exports").exists());

    let mut c = open(&root, true);
    let removal = |dry_run: bool| {
        json!({"label":"Remove","expected_revision":"0","dry_run":dry_run,"edits":[
            {"op":"component.remove","entity":"2","component":MESH}]})
    };
    c.call("transaction_apply", removal(true), true);
    assert!(reported(&mcp_problems(&mut c)), "a preview changes nothing");
    c.call("transaction_apply", removal(false), true);
    assert!(!reported(&mcp_problems(&mut c)));
    assert_eq!(export(&mut c, "1", true)["message"], Value::Null);
    c.call("undo", json!({"expected_revision":"1"}), true);
    let entity = c.call("entity_get", json!({"entity":"2"}), true);
    assert_eq!(entity["components"][MESH], json!({"source":"sphere"}));
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), map);
}
