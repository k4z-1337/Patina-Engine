use super::*;
use engine_scene::material::project::{MaterialEdit, ProjectMaterial};
const WATER: &str = include_str!("../../../../testdata/materials/water.material.json");
const SHADER: &str = include_str!("../../../../testdata/materials/water.wgsl");
fn fixture(root: &Path) {
    initial()
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();
    fs::write(root.join("water.wgsl"), SHADER).unwrap();
    fs::create_dir(root.join("Materials")).unwrap();
    fs::write(root.join("Materials/water.material.json"), WATER).unwrap();
}
#[test]
fn shader_validated_asset_creation_matches_studio_command_and_survives_undo_redo() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let mut client = Client::new(tmp.path(), true);
    let path = "Materials/fountain.material.json";
    let read = json!({"path":path});
    let asset: Value = serde_json::from_str(WATER).unwrap();
    let request = |dry_run| json!({"path":path,"expected_revision":"0","dry_run":dry_run,"edit":{"op":"material.replace","definition":asset}});
    let ver = |r: u64| json!({"path":path,"expected_revision":r.to_string()});
    assert_eq!(
        client.call("material_list", json!({}), true)["assets"],
        json!(["Materials/water.material.json"])
    );
    let empty = client.call("material_read", read.clone(), true);
    assert!(empty["definition"].is_null());
    assert!(empty["schema"]["properties"]["uniforms"].is_object());
    assert!(
        client
            .call("docs_search", json!({"query":"material_edit"}), true)
            .to_string()
            .contains("WebGL2")
    );
    let preview = client.call("material_edit", request(true), true);
    assert_eq!(preview["revision"], "0");
    assert_eq!(preview["changes"]["after"]["id"], "water");
    assert!(!tmp.path().join(path).exists());
    let mut ui_doc = ProjectMaterial::open(tmp.path(), path).unwrap();
    let edit = serde_json::from_value::<MaterialEdit>(request(false)["edit"].clone()).unwrap();
    assert_eq!(
        ui_doc.edit(0, edit.clone(), true).unwrap(),
        preview["changes"]
    );
    ui_doc.edit(0, edit, false).unwrap();
    let commit = client.call("material_edit", request(false), true);
    assert_eq!(ui_doc.inspect()["definition"], commit["definition"]);
    assert_eq!(commit["revision"], "1");
    assert_eq!(
        client.call("material_read", read.clone(), true)["shader_source"],
        SHADER
    );
    assert_eq!(
        client.call("material_edit", request(false), false)["code"],
        "revision_conflict"
    );
    client.call("material_persist", ver(1), true);
    // The file records its version; the definition MCP and Studio edit carries none.
    let mut saved: Value =
        serde_json::from_slice(&fs::read(tmp.path().join(path)).unwrap()).unwrap();
    assert_eq!(
        saved.as_object_mut().unwrap().remove("version"),
        Some(json!(1))
    );
    assert_eq!(saved, commit["definition"]);
    assert!(ui_doc.save(1).unwrap_err().contains("changed on disk"));
    client.call("material_undo", ver(1), true);
    client.call("material_persist", ver(2), true);
    assert!(!tmp.path().join(path).exists());
    client.call("material_redo", ver(2), true);
    client.call("material_persist", ver(3), true);
    assert_eq!(
        client.call("material_list", json!({}), true)["assets"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    fs::write(tmp.path().join(path), WATER).unwrap();
    assert!(
        client.call("material_persist", ver(3), false)["message"]
            .as_str()
            .unwrap()
            .contains("changed on disk")
    );
}
#[test]
fn scene_instances_validate_final_parameter_types_scope_and_real_wgsl_over_stdio() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let path = "Materials/water.material.json";
    let asset: Value = serde_json::from_str(WATER).unwrap();
    let mut reader = Client::new(tmp.path(), false);
    let edit = |d: Value, dry_run: bool| json!({"path":path,"expected_revision":"0","dry_run":dry_run,"edit":{"op":"material.replace","definition":d}});
    assert_eq!(
        reader.call("material_edit", edit(asset.clone(), false), false)["code"],
        "permission_denied"
    );
    assert_eq!(
        reader.call("material_edit", edit(asset.clone(), true), true)["revision"],
        "0"
    );
    assert_eq!(
        reader.call(
            "material_read",
            json!({"path":"../other.material.json"}),
            false
        )["code"],
        "material_error"
    );
    fs::write(tmp.path().join("invalid.wgsl"), "fn broken( not WGSL").unwrap();
    let mut bad = asset;
    bad["shader"] = json!("invalid.wgsl");
    let result = reader.call("material_edit", edit(bad, true), false);
    assert!(result["message"].as_str().unwrap().contains("invalid.wgsl"));
    #[cfg(unix)]
    {
        let outside = tempfile::tempdir().unwrap();
        let real = outside.path().join("external.wgsl");
        fs::write(&real, SHADER).unwrap();
        std::os::unix::fs::symlink(&real, tmp.path().join("escape.wgsl")).unwrap();
        let mut bad: Value = serde_json::from_str(WATER).unwrap();
        bad["shader"] = json!("escape.wgsl");
        assert!(
            reader.call("material_edit", edit(bad, true), false)["message"]
                .as_str()
                .unwrap()
                .contains("inside the project")
        );
    }
    let mut client = Client::new(tmp.path(), true);
    let id = (u64::MAX - 1).to_string();
    let set = |field: &str, value: Value| json!({"op":"component.set","entity":id,"component":"engine.material2d","field":field,"value":value});
    let mut tx = batch(json!([
        set("overrides", json!({"shift":4})),
        set("material", json!(path))
    ]));
    tx["dry_run"] = json!(true);
    let mut wrong = tx.clone();
    wrong["edits"][0]["value"] = json!({"shift":[1,2]});
    assert_eq!(
        client.call("transaction_apply", wrong, false)["code"],
        "invalid_edit"
    );
    let mut missing = tx.clone();
    missing["edits"][1]["value"] = json!("Materials/missing.material.json");
    assert_eq!(
        client.call("transaction_apply", missing, false)["code"],
        "invalid_edit"
    );
    assert_eq!(
        client.call("transaction_apply", tx.clone(), true)["revision"],
        "0"
    );
    tx["dry_run"] = json!(false);
    client.call("transaction_apply", tx, true);
    let mut studio = StudioState::new_with_sample();
    studio.doc = initial();
    studio.prefabs.load_project_prefabs(tmp.path());
    let entity = SceneEntityId(u64::MAX - 1);
    studio
        .set_entity_property(entity, "engine.material2d", "material", json!(path), None)
        .unwrap();
    studio
        .set_entity_property(
            entity,
            "engine.material2d",
            "overrides",
            json!({"shift":4}),
            None,
        )
        .unwrap();
    let queried = client.call("entity_get", json!({"entity":id}), true);
    assert_eq!(
        queried["components"]["engine.material2d"],
        studio.resolve_effective_components(entity).unwrap()["engine.material2d"]
    );
    client.call("undo", revision(1), true);
    assert!(
        client.call("entity_get", json!({"entity":id}), true)["components"]
            .get("engine.material2d")
            .is_none()
    );
}

#[test]
fn authored_surface_and_tile_selection_match_studio_and_survive_undo() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    const PATH: &str = "Materials/ink.material.json";
    fs::write(
        tmp.path().join(PATH),
        include_str!("../../../../testdata/materials/ink.material.json"),
    )
    .unwrap();
    fs::write(
        tmp.path().join("ink.wgsl"),
        include_str!("../../../../testdata/materials/ink.wgsl"),
    )
    .unwrap();
    let mut client = Client::new(tmp.path(), true);
    let info = client.call("material_read", json!({"path":PATH}), true);
    assert_eq!(info["definition"]["stage"], "surface");
    assert!(
        info["schema"]["properties"]["stage"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("surface"))
    );
    let id = SceneEntityId(u64::MAX - 1);
    let fields = [
        ("engine.material2d", "material", json!(PATH)),
        (
            "engine.material2d",
            "overrides",
            json!({"color":[0.25,0.75,1,1],"mirror":1}),
        ),
        ("engine.tile_surface_filter", "layer", json!("Weave")),
        ("engine.tile_surface_filter", "tile_id", json!(1)),
    ];
    let edits = fields.iter().map(|(component,field,value)|json!({"op":"component.set","entity":id.0.to_string(),"component":component,"field":field,"value":value})).collect::<Vec<_>>();
    let mut studio = StudioState::new_with_sample();
    studio.doc = initial();
    studio.prefabs.load_project_prefabs(tmp.path());
    for (component, field, value) in fields {
        studio
            .set_entity_property(id, component, field, value, None)
            .unwrap();
    }
    client.call("transaction_apply", batch(json!(edits)), true);
    let entity = json!({"entity":id.0.to_string()});
    let committed = client.call("entity_get", entity.clone(), true);
    let expected = studio.resolve_effective_components(id).unwrap();
    // entity_get exposes stored overrides. The default target belongs to the schema,
    // so setting only layer and tile_id must not override an inherited target.
    assert_eq!(
        committed["components"],
        json!(studio.doc.entities[&id].components)
    );
    let filter = "engine.tile_surface_filter";
    assert_eq!(
        committed["components"][filter],
        json!({"layer":"Weave","tile_id":1})
    );
    let schema = client.call("schema_describe", json!({"component":filter}), true);
    let default_target = schema["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["key"] == "target")
        .unwrap()["default"]
        .clone();
    assert_eq!(default_target, "entity");
    let mut resolved = committed["components"][filter].clone();
    resolved["target"] = default_target;
    assert_eq!(resolved, expected[filter]);
    assert_eq!(
        committed["components"]["engine.material2d"],
        expected["engine.material2d"]
    );
    client.call("undo", revision(1), true);
    let reverted = client.call("entity_get", entity, true);
    assert!(
        reverted["components"]
            .get("engine.tile_surface_filter")
            .is_none()
    );
    assert!(reverted["components"].get("engine.material2d").is_none());
}

#[test]
fn unsaved_material_drafts_read_as_studio_reads_them_and_clear_on_persist() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let path = "Materials/fountain.material.json";
    let asset: Value = serde_json::from_str(WATER).unwrap();
    let request = |dry_run| json!({"path":path,"expected_revision":"0","dry_run":dry_run,"edit":{"op":"material.replace","definition":asset}});
    let ver = |r: u64| json!({"path":path,"expected_revision":r.to_string()});
    let mut client = Client::new(tmp.path(), true);
    assert!(
        client
            .call("docs_search", json!({"query":"unsaved_drafts"}), true)
            .to_string()
            .contains("unsaved-changes prompt")
    );
    assert_eq!(
        client.call("unsaved_drafts", json!({}), true)["drafts"],
        json!([])
    );
    client.call("material_edit", request(true), true);
    assert_eq!(
        client.call("unsaved_drafts", json!({}), true)["drafts"],
        json!([]),
        "a dry run leaves nothing unsaved"
    );
    client.call("material_edit", request(false), true);
    let drafts = client.call("unsaved_drafts", json!({}), true)["drafts"].clone();
    assert_eq!(drafts[0]["kind"], "material");
    assert_eq!(drafts[0]["path"], path);
    assert_eq!(drafts[0]["revision"], "1");
    assert_eq!(drafts[0]["unapplied"], false);

    // Studio's state, given the same edit, reads the same draft through the same store.
    let mut studio = engine_editor::StudioState::new_with_sample();
    let edit = serde_json::from_value::<MaterialEdit>(request(false)["edit"].clone()).unwrap();
    studio
        .material_drafts
        .open(tmp.path(), path)
        .unwrap()
        .edit_at(0, edit, false)
        .unwrap();
    assert_eq!(drafts, json!(studio.unsaved_drafts()));
    assert!(studio.has_any_unsaved_changes());
    assert!(
        studio.unsaved_drafts()[0]
            == engine_scene::drafts::UnsavedDraft::Material {
                path: path.into(),
                text: studio
                    .material_drafts
                    .get_mut(tmp.path(), path)
                    .unwrap()
                    .text()
                    .into(),
                unapplied: false,
                revision: 1,
            }
    );

    client.call("material_persist", ver(1), true);
    assert_eq!(
        client.call("unsaved_drafts", json!({}), true)["drafts"],
        json!([])
    );
    client.call("material_undo", ver(1), true);
    assert_eq!(
        client.call("unsaved_drafts", json!({}), true)["drafts"][0]["revision"],
        "2"
    );

    // The read is read-tier: a read-only session lists its (empty) drafts.
    let mut reader = Client::new(tmp.path(), false);
    assert_eq!(
        reader.call("unsaved_drafts", json!({}), true)["drafts"],
        json!([])
    );
    assert_eq!(
        reader.call("unsaved_drafts", json!({"extra":1}), false)["code"],
        "invalid_arguments"
    );
}

/// A material from a newer Patina is refused over MCP in plain words and left untouched, as
/// Studio's editor refuses it; the definition an edit gives carries no version, so a `version`
/// key in one is refused as unknown rather than dropped.
#[test]
fn a_newer_material_is_refused_and_an_edit_carries_no_version() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let path = tmp.path().join("Materials/water.material.json");
    let newer = WATER.replacen('{', "{\n  \"version\": 2,", 1);
    fs::write(&path, &newer).unwrap();
    let mut client = Client::new(tmp.path(), true);
    let refused = client.call(
        "material_read",
        json!({"path":"Materials/water.material.json"}),
        false,
    );
    assert!(
        refused
            .to_string()
            .contains("saved by a newer Patina (material version 2"),
        "{refused}"
    );
    let studio = ProjectMaterial::open(tmp.path(), "Materials/water.material.json")
        .err()
        .unwrap();
    assert!(studio.contains("newer Patina"), "{studio}");

    let mut definition: Value = serde_json::from_str(WATER).unwrap();
    definition["version"] = json!(1);
    let edit = json!({"path":"Materials/new.material.json","expected_revision":"0",
        "dry_run":false,"edit":{"op":"material.replace","definition":definition}});
    let refused = client.call("material_edit", edit, false);
    assert!(refused.to_string().contains("version"), "{refused}");
    assert_eq!(fs::read_to_string(&path).unwrap(), newer);
    assert!(!tmp.path().join("Materials/new.material.json").exists());
}

#[test]
fn attached_material_history_preserves_unapplied_text_in_both_directions() {
    use super::studio_hosts::{agent, studio_sharing_meadowbrook};
    let (_project, _sessions, root, mut studio, client) = studio_sharing_meadowbrook();
    fs::write(root.join("water.wgsl"), SHADER).unwrap();
    let path = "river.material.json";
    let draft = studio.material_drafts.open(&root, path).unwrap();
    draft.set_text(WATER.into());
    draft.apply(false).unwrap();
    draft.set_text(WATER.replace("2.0", "3.0"));
    draft.apply(false).unwrap();
    draft.history(false).unwrap();
    let rev = draft.document().revision().to_string();
    let before = draft.document().inspect();
    draft.set_text("unfinished text".into());

    let (client, ()) = agent(&mut studio, client, |c| {
        for tool in ["material_undo", "material_redo"] {
            let result = c.call(tool, json!({"path": path, "expected_revision": rev}), false);
            assert_eq!(result["code"], "unapplied_edits", "{result}");
            assert_eq!(result["path"], path);
        }
    });
    let draft = studio.material_drafts.get_mut(&root, path).unwrap();
    assert_eq!(draft.document().inspect(), before);
    assert_eq!(draft.text(), "unfinished text");
    draft.reset();
    agent(&mut studio, client, |c| {
        c.call(
            "material_redo",
            json!({"path": path, "expected_revision": rev}),
            true,
        );
    });
}
