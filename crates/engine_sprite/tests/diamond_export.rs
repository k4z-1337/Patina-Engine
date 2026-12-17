//! Exercise the saved projection through both exporters and the checks used by Studio and MCP.
#![cfg(all(feature = "import-authoring", not(target_family = "wasm")))]

use engine_core::{
    GridProjection::{Isometric2to1, Orthogonal},
    World,
};
use engine_scene::{
    ComponentRegistry, PrefabRegistry, ProblemSeverity, SceneDocument, UndoStack,
    command_bus::SceneEdit,
};
use engine_sprite::{
    project::export::{
        ExportIssue, ExportTarget, check_projection, export_scene, preflight_export,
    },
    project_checks::{ImportChecks, ScenePlace, scene_problems},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn authoring() -> (ComponentRegistry, PrefabRegistry) {
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::new();
    engine_script::register_authoring(&mut registry, &mut prefabs);
    (registry, prefabs)
}

fn targets() -> impl Iterator<Item = ExportTarget> {
    std::iter::once(ExportTarget::Web).chain(ExportTarget::host_desktop())
}

// The stdio export tests use these synthetic player signatures. Reopen and instantiate the data here.
fn template(dir: &Path, target: ExportTarget) -> PathBuf {
    let header: &[u8] = match target {
        ExportTarget::Web => {
            for name in [
                "index.html",
                "authored_scene.js",
                "icon-192.png",
                "icon-512.png",
                "manifest.webmanifest",
            ] {
                fs::write(dir.join(name), name).unwrap();
            }
            fs::write(dir.join("authored_scene_bg.wasm"), b"\0asm\x01\0\0\0").unwrap();
            return dir.to_owned();
        }
        ExportTarget::Linux => b"\x7fELF",
        ExportTarget::Windows => b"MZ",
        ExportTarget::MacOs => b"\xCF\xFA\xED\xFE",
    };
    let path = dir.join("patina-player");
    fs::write(&path, header).unwrap();
    path
}

fn package(root: &Path, doc: &SceneDocument) -> Vec<u8> {
    let (registry, prefabs) = authoring();
    let mut web = None;
    for target in targets() {
        let player = tempfile::tempdir().unwrap();
        let path = template(player.path(), target);
        let plan =
            preflight_export(root, Some(""), doc, &registry, &prefabs, target, Ok(&path)).unwrap();
        assert!(plan.ready, "{plan:?}");
        let receipt =
            export_scene(root, Some(""), doc, &registry, &prefabs, target, &path).unwrap();
        let assets = if target == ExportTarget::MacOs {
            root.join(receipt["entry"].as_str().unwrap())
                .join("Contents/Resources/assets")
        } else {
            root.join(receipt["directory"].as_str().unwrap())
                .join("assets")
        };
        let bytes = fs::read(assets.join("scene.json")).unwrap();
        #[derive(serde::Deserialize)]
        struct Project {
            scene: SceneDocument,
        }
        let shipped = serde_json::from_slice::<Project>(&bytes).unwrap().scene;
        assert_eq!(shipped.properties, doc.properties);
        assert_eq!(
            shipped.game_projection().unwrap(),
            doc.game_projection().unwrap()
        );
        assert_eq!(shipped.tile_layers, doc.tile_layers);
        for (id, actor) in &doc.entities {
            let packaged = &shipped.entities[id];
            assert!(packaged.prefab.is_none());
            assert_eq!(
                packaged.components["engine.transform"]["xy"],
                actor.components["engine.transform"]["xy"]
            );
        }
        shipped
            .instantiate(&mut World::new(), &registry, &PrefabRegistry::new())
            .unwrap();
        if let Some(first) = &web {
            assert!(
                first == &bytes,
                "Web and desktop must carry identical map data"
            );
        } else {
            web = Some(bytes);
        }
    }
    web.unwrap()
}

#[test]
fn old_maps_stay_top_down_and_an_authored_diamond_survives_save_and_export() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    fs::create_dir(root.join("behaviors")).unwrap();
    fs::write(
        root.join("behaviors/guide.pscript"),
        include_bytes!("../../../testdata/upgrade/preview1/meadowbrook/behaviors/guide.pscript"),
    )
    .unwrap();
    let legacy = |file: &str, source: &str| {
        let path = root.join(file);
        fs::write(&path, source).unwrap();
        let doc = SceneDocument::load_from_path(&path).unwrap();
        assert_eq!(doc.game_projection().unwrap(), Orthogonal);
        assert!(!doc.properties.contains_key("game_projection"));
        let bytes = package(root, &doc);
        assert_eq!(fs::read_to_string(path).unwrap(), source);
        (doc, bytes)
    };
    let (_, first) = legacy(
        "v1.scene.json",
        include_str!(
            "../../../testdata/upgrade/preview1/meadowbrook/scenes/meadowbrook.scene.json"
        ),
    );
    let (mut doc, second) = legacy(
        "v2.scene.json",
        include_str!(
            "../../../testdata/upgrade/constructed/game-projection-v2/scenes/meadowbrook.scene.json"
        ),
    );
    assert!(
        first == second,
        "Both maps should export the same scene payload"
    );

    let (registry, prefabs) = authoring();
    SceneEdit::SetSceneProperty {
        field: "game_projection".into(),
        value: json!(Isometric2to1),
    }
    .execute(&mut UndoStack::new(), &mut doc, &registry, &prefabs, None)
    .unwrap();
    let path = root.join("diamond.scene.json");
    doc.save_to_path(&path).unwrap();
    let saved = SceneDocument::load_from_path(&path).unwrap();
    assert_eq!(saved.game_projection().unwrap(), Isometric2to1);
    assert!(package(root, &saved) != second);
}

// Model raw input from a host, including combinations that an inspector would never offer.
fn fixture(projection: Value, components: Value) -> SceneDocument {
    serde_json::from_value(json!({
        "schema_version": 3, "name":"Ferry", "tile_size":32, "next_entity_id":4294967298_u64,
        "properties":{"game_projection":projection}, "tile_layers":[],
        "entities":{
            "1":{"id":1, "prefab":"player.spawn", "components":{}},
            "4294967297":{"id":4294967297_u64, "components":components}
        }
    }))
    .unwrap()
}

fn refusal(doc: &SceneDocument, code: &str, path: &str) -> Box<ExportIssue> {
    let (registry, prefabs) = authoring();
    let issue = check_projection(doc, &registry, &prefabs).unwrap_err();
    assert_eq!(issue.code, code, "{issue:?}");
    assert_eq!(issue.path, path);
    assert!(!issue.expected.is_empty() && !issue.got.is_empty() && !issue.hint.is_empty());
    let problems = scene_problems(
        ScenePlace::default(),
        doc,
        &registry,
        &prefabs,
        &[],
        &|_| None,
        &mut ImportChecks::default(),
    );
    let problem = problems.iter().find(|p| p.code == Some(code)).unwrap();
    assert_eq!(problem.severity, ProblemSeverity::Error);
    assert_eq!(problem.entity.map(|id| id.0.to_string()), issue.entity);
    let finding = problem.finding.as_ref().unwrap();
    assert_eq!(finding.path, issue.path);
    assert_eq!(finding.hint, issue.hint);
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    for target in targets() {
        let player = tempfile::tempdir().unwrap();
        let path = template(player.path(), target);
        let plan = preflight_export(root, Some(""), doc, &registry, &prefabs, target, Ok(&path));
        assert_eq!(plan.unwrap_err(), issue);
        let result = export_scene(root, Some(""), doc, &registry, &prefabs, target, &path);
        assert_eq!(result.unwrap_err(), issue);
        assert!(!root.join("exports").exists());
    }
    issue
}

#[test]
fn bad_particle_image_is_actionable_before_play_or_export_and_repair_clears_the_cache() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    let (registry, prefabs) = authoring();
    let doc = fixture(
        json!(Isometric2to1),
        json!({
            "engine.transform":{"xy":[16,16]},
            "engine.particle_emitter_2d":{"image":"spark.png"}
        }),
    );
    fs::write(root.join("spark.png"), b"broken png").unwrap();
    let mut checks = ImportChecks::default();
    let mut problems = || {
        scene_problems(
            ScenePlace {
                root: Some(root),
                folder: Some(""),
            },
            &doc,
            &registry,
            &prefabs,
            &[],
            &|_| None,
            &mut checks,
        )
    };
    let code = "scene.isometric_particle_image";
    let before = problems();
    let problem = before.iter().find(|p| p.code == Some(code)).unwrap();
    assert_eq!(problem.severity, ProblemSeverity::Error);
    assert_eq!(problem.asset_ref.as_deref(), Some("spark.png"));
    assert_eq!(problem.asset_kind, Some("image"));
    let finding = problem.finding.as_ref().unwrap();
    assert_eq!(
        finding.path,
        "scene/entities/4294967297/components/engine.particle_emitter_2d/image"
    );
    for target in targets() {
        let player = tempfile::tempdir().unwrap();
        let path = template(player.path(), target);
        let issue = preflight_export(root, Some(""), &doc, &registry, &prefabs, target, Ok(&path))
            .unwrap_err();
        assert_eq!(issue.code, code);
        assert_eq!(issue.asset, problem.asset_ref);
        assert_eq!(issue.path, finding.path);
        assert_eq!(issue.hint, finding.hint);
        assert_eq!(issue.got, finding.got);
        assert_eq!(
            export_scene(root, Some(""), &doc, &registry, &prefabs, target, &path).unwrap_err(),
            issue
        );
        assert!(!root.join("exports").exists());
    }
    fs::write(
        root.join("spark.png"),
        include_bytes!("../../../testdata/animator/courier.png"),
    )
    .unwrap();
    assert!(!problems().iter().any(|p| p.code == Some(code)));
    for target in targets() {
        let player = tempfile::tempdir().unwrap();
        let path = template(player.path(), target);
        export_scene(root, Some(""), &doc, &registry, &prefabs, target, &path).unwrap();
    }
}

#[test]
fn diamond_refusals_name_the_resolved_offender_and_leave_top_down_alone() {
    let (registry, prefabs) = authoring();
    for (name, components) in [
        ("engine.rig_2d", json!({"engine.rig_2d":{}})),
        (
            "engine.spline_terrain_2d",
            json!({"engine.spline_terrain_2d":{}}),
        ),
        ("engine.destructible", json!({"engine.destructible":{}})),
        ("engine.sprite_mask", json!({"engine.sprite_mask":{}})),
        (
            "engine.sprite_mask_interaction",
            json!({"engine.sprite_mask_interaction":{"mode":"visible_inside_mask"}}),
        ),
        ("sample.prop", json!({"sample.npc":{}, "sample.prop":{}})),
        (
            "sample.npc",
            json!({"engine.sprite_source":{}, "sample.npc":{}}),
        ),
        ("sample.player_spawn", json!({"sample.player_spawn":{}})),
    ] {
        let doc = fixture(json!(Isometric2to1), components.clone());
        let issue = refusal(
            &doc,
            "scene.isometric_unsupported",
            &format!("scene/entities/4294967297/components/{name}"),
        );
        assert_eq!(issue.entity.as_deref(), Some("4294967297"));
        assert_eq!(issue.component.as_deref(), Some(name));
        check_projection(&fixture(json!(Orthogonal), components), &registry, &prefabs).unwrap();
    }
    let disabled = fixture(
        json!(Isometric2to1),
        json!({
            "engine.sprite_mask":{"enabled":false}, "engine.sprite_mask_interaction":{"mode":"none"}
        }),
    );
    check_projection(&disabled, &registry, &prefabs).unwrap();
}

#[test]
fn invalid_projection_and_unreadable_collision_have_map_level_fixes() {
    let doc = fixture(json!("diamond"), json!({}));
    let issue = refusal(
        &doc,
        "scene.invalid_game_projection",
        "scene/properties/game_projection",
    );
    assert!(issue.expected.contains("orthogonal") && issue.expected.contains("isometric_2_to_1"));
    assert!(issue.got.contains("diamond"));
    let mut broken = fixture(json!(Isometric2to1), json!({}));
    broken
        .tile_layers
        .push(engine_scene::TileLayerDoc::new_int_grid("Collision", 0.0));
    broken.layer_mut("Collision").unwrap().int_grid_size = Some(0);
    refusal(
        &broken,
        "scene.isometric_collision",
        "scene/tile_layers/Collision",
    );
}

#[test]
fn only_a_painted_starter_layer_needs_the_scene_grid() {
    let mut doc = fixture(json!(Isometric2to1), json!({}));
    let (registry, prefabs) = authoring();
    let mut ground = engine_scene::TileLayerDoc::new("Sand", 0.0);
    ground.int_grid_size = Some(16);
    doc.tile_layers.push(ground);
    check_projection(&doc, &registry, &prefabs).unwrap();
    doc.tile_layers[0].set_tile(glam::IVec2::ZERO, 1).unwrap();
    let issue = refusal(
        &doc,
        "scene.isometric_starter_grid",
        "scene/tile_layers/Sand/int_grid_size",
    );
    assert_eq!(issue.expected, "32");
    assert_eq!(issue.got, "16");
    doc.tile_layers[0].tileset_rel_path = Some("forest.png".into());
    check_projection(&doc, &registry, &prefabs).unwrap();
}
