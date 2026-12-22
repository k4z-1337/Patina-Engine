#![forbid(unsafe_code)]
//! E1 Public Scene & Editor SDK (`editor-sdk-v1` / `EDITOR_DESIGN.md`):
//! - `ComponentRegistry`, `ComponentDescriptor`, `FieldSpec`, and `FieldKind` (`S1`)
//! - Versioned `SceneDocument` (`*.scene.json`) and `PrefabDocument` (`*.prefab.json`) (`S2`, `S3`)
//! - Reversible `EditorCommand`s and `UndoStack` with drag coalescing (`merge_with`) (`S7`)
//! - Isolated Play-In-Editor `PreviewSession` snapshot fork (`S4`) and `SceneValidator` (`S9`).

pub mod actor;
#[cfg(feature = "animator")]
pub mod animator;
pub mod asset_paths;
pub mod audio_emitter;
#[cfg(feature = "ai")]
pub mod brain;
pub mod camera_shakes;
#[cfg(feature = "mesh3d")]
pub mod clock3d;
mod collider;
pub mod command_bus;
pub mod commands;
pub mod coords;
#[cfg(feature = "destruction")]
pub mod destruction;
pub mod document;
pub mod drafts;
#[cfg(feature = "dynamic-physics")]
pub mod dynamics;
#[cfg(feature = "project-files")]
pub mod file_ops;
#[cfg(all(feature = "project-files", not(target_family = "wasm")))]
pub mod file_relocation;
pub mod first_steps;
pub mod group;
pub mod history_path;
pub mod ldtk;
pub mod lights2d;
mod localized_text;
#[cfg(feature = "project-files")]
pub mod map_creation;
#[cfg(feature = "materials")]
pub mod material;
#[cfg(feature = "accessibility")]
pub mod menu_access;
pub mod menu_cue_sounds;
pub mod metadata;
#[cfg(feature = "nav")]
pub mod navigation;
#[cfg(feature = "net")]
pub mod net;
pub mod particles;
#[cfg(feature = "save")]
pub mod persistence;
#[cfg(feature = "mesh3d")]
pub mod play3d;
pub mod preview;
#[cfg(not(target_family = "wasm"))]
pub mod project;
#[cfg(feature = "project-files")]
pub mod project_files;
pub mod project_path;
#[cfg(not(target_family = "wasm"))]
mod project_prefabs;
mod proxy;
pub mod registry;
#[cfg(feature = "mesh3d")]
mod render3d;
pub mod review;
pub mod rig2d;
pub mod rotation;
pub mod rules;
#[cfg(feature = "save")]
pub mod save_edit;
#[cfg(feature = "mesh3d")]
pub mod scene3d;
pub mod sorting_mask;
pub mod spawn;
pub mod spline_terrain;
#[cfg(feature = "sprite-source")]
pub mod sprite_source;
pub mod starter;
#[cfg(feature = "starter-art")]
pub mod starter_art;
#[cfg(feature = "terrain")]
pub mod terrain;
pub mod tier;
#[cfg(feature = "timeline")]
pub mod timeline;
pub mod tween;
pub mod upgrade;
pub mod viewport;
#[cfg(feature = "mesh3d")]
mod world_digest_3d;
pub use proxy::SceneProxySource;

#[cfg(feature = "mesh3d")]
pub use clock3d::{
    LinearMotion3d, PaceReport3d, SCENE_HZ_3D, SceneClock, ScenePacer3d, freeze_scene_3d,
    propagate_scene_3d, step_scene_3d,
};
#[cfg(feature = "mesh3d")]
pub use play3d::{
    FrozenModels3d, NO_ACTIVE_CAMERA_3D, NO_ACTIVE_LIGHT_3D, Play3dRefusal, Play3dRun,
    Play3dWarning, Refused3d, ResolvedPlayScene3d, camera_and_light_problems_3d,
    check_cameras_and_lights_3d, mesh_requests_3d, prepare_play_scene_3d_with, resolve_scene_3d,
};
#[cfg(all(feature = "mesh3d", not(target_family = "wasm")))]
pub use play3d::{prepare_play_scene_3d, read_confined_project_glb_bytes_3d};
#[cfg(feature = "mesh3d")]
pub use render3d::{
    ActiveCamera3d, authored_3d_render_resources, editor_camera_3d, has_active_light_3d,
    select_active_camera_3d,
};
#[cfg(feature = "mesh3d")]
pub use world_digest_3d::{
    DigestEntity3d, MAX_WORLD_DIGEST_BYTES, WORLD_DIGEST_3D, WorldDigestError3d,
    collect_digest_entities_3d, world_bytes_3d, world_digest_3d, world_digest_3d_hex,
};

pub use commands::{
    Change, ChangeKind, ConflictPath, DeleteEntityCommand, EditorCommand, EntryRef,
    FLOOD_FILL_AHEAD, FLOOD_FILL_BEHIND, FloodFillCommand, HistoryEntry, HistoryRefusal,
    PaintTileCommand, PlaceEntityCommand, RecoverMapCommand, RemoveComponentCommand,
    SetPropertyCommand, SetTilesetCommand, UndoStack, check_tileset_path, flood_fill_cells,
};
pub use coords::Coords;
pub use document::{
    EntityRecord, InstantiatedScene, PREFAB_SCHEMA_VERSION, PrefabDocument, PrefabRegistry,
    SCENE_SCHEMA_VERSION, SceneDocument, SceneEntityId, SceneLayerKind, TILE_CHUNK_SIDE,
    TileLayerDoc,
};
pub use ldtk::{LdtkEntityMeta, builtin_ldtk_entity_descriptor};
pub use preview::{
    BuiltInSceneValidator, PlayActor, PreviewSession, ProblemSeverity, SceneValidator,
    ValidationProblem, validate_scene,
};
pub use registry::{ComponentDescriptor, ComponentRegistry, FieldKind, FieldSpec, SceneSdkError};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{Entity, Transform, World};
    use glam::IVec2;
    use serde::{Deserialize, Serialize};
    use serde_json::{Value, json};

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct SampleNpc {
        display_name: String,
        walk_speed: f32,
        patrol_mode: String,
    }

    fn default_npc_name() -> Value {
        json!("Villager")
    }
    fn default_walk_speed() -> Value {
        json!(2.0)
    }
    fn default_patrol() -> Value {
        json!("idle")
    }

    static NPC_FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "display_name",
            label: "NPC Name",
            tooltip: "Name shown above dialogue box.",
            category: "Character",
            default_value: default_npc_name,
            step: None,
            hidden: false,
            kind: FieldKind::String,
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "walk_speed",
            label: "Walk Speed",
            tooltip: "Tiles per second in overworld.",
            category: "Movement",
            default_value: default_walk_speed,
            step: Some(0.25),
            hidden: false,
            kind: FieldKind::Float {
                min: Some(0.0),
                max: Some(12.0),
            },
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "patrol_mode",
            label: "Patrol Mode",
            tooltip: "AI behaviour pattern.",
            category: "Movement",
            default_value: default_patrol,
            step: None,
            hidden: false,
            kind: FieldKind::Enum(&["idle", "loop", "ping_pong"]),
            ..FieldSpec::BASE
        },
    ];

    fn sample_npc_descriptor() -> ComponentDescriptor {
        ComponentDescriptor {
            stable_id: "sample.npc",
            display_name: "Sample NPC",
            category: "Gameplay",
            fields: NPC_FIELDS,
            default_json: || {
                json!({
                    "display_name": "Villager",
                    "walk_speed": 2.0,
                    "patrol_mode": "idle"
                })
            },
            serialize_entity: |world: &World, entity: Entity| {
                let npc = world.get::<&SampleNpc>(entity).ok()?;
                serde_json::to_value(&*npc).ok()
            },
            apply_to_entity: |world: &mut World, entity: Entity, val: &Value| {
                let npc: SampleNpc =
                    serde_json::from_value(val.clone()).map_err(|e| e.to_string())?;
                let _ = world.insert_one(entity, npc);
                Ok(())
            },
            ..ComponentDescriptor::BASE
        }
    }

    #[test]
    fn e1_full_workflow_paint_place_edit_failed_edit_undo_redo_save_and_pie() {
        let mut registry = ComponentRegistry::with_engine_defaults();
        registry.register(sample_npc_descriptor());

        let mut prefabs = PrefabRegistry::new();
        prefabs.register(
            PrefabDocument::new("npc.villager", "Town Villager", "Characters")
                .with_component("engine.transform", json!({ "xy": [0.0, 0.0], "z": 0.0 }))
                .with_component(
                    "sample.npc",
                    json!({
                        "display_name": "Villager",
                        "walk_speed": 2.0,
                        "patrol_mode": "idle"
                    }),
                ),
        );

        let mut doc = SceneDocument::new_template("Willowstep Sample", 64);
        let mut undo = UndoStack::new();
        assert!(!undo.is_dirty());

        // 1. Paint 5 tiles in a single stroke_group=1 -> coalesces into ONE undo entry!
        for x in 0..5 {
            undo.execute(
                &mut doc,
                &registry,
                &prefabs,
                PaintTileCommand::single("Ground", IVec2::new(x, 0), 7, Some(1)),
            )
            .unwrap();
        }
        assert_eq!(doc.layer("Ground").unwrap().painted_tile_count(), 5);
        assert_eq!(undo.undo_len(), 1);
        assert!(undo.is_dirty());

        // 2. Place an NPC from prefab -> stable SceneEntityId(1)
        let mut place = PlaceEntityCommand::from_prefab("npc.villager", [128.0, 64.0]);
        place.apply(&mut doc, &registry, &prefabs).unwrap();
        let npc_id = place.entity_id().unwrap();
        place.undo(&mut doc, &registry, &prefabs).unwrap();
        undo.execute(&mut doc, &registry, &prefabs, place).unwrap();
        assert_eq!(npc_id, SceneEntityId(1));

        // 3. Edit NPC name and walk_speed
        undo.execute(
            &mut doc,
            &registry,
            &prefabs,
            SetPropertyCommand::new(npc_id, "sample.npc", "display_name", json!("Bram"), None),
        )
        .unwrap();
        undo.execute(
            &mut doc,
            &registry,
            &prefabs,
            SetPropertyCommand::new(npc_id, "sample.npc", "walk_speed", json!(4.5), None),
        )
        .unwrap();

        // 4. Attempt a FAILED edit (negative walk_speed violates min: 0.0) -> rejected cleanly!
        let snapshot_before_bad_edit = doc.clone();
        let undo_len_before = undo.undo_len();
        let bad_res = undo.execute(
            &mut doc,
            &registry,
            &prefabs,
            SetPropertyCommand::new(npc_id, "sample.npc", "walk_speed", json!(-3.0), None),
        );
        assert!(bad_res.is_err());
        assert_eq!(doc, snapshot_before_bad_edit);
        assert_eq!(undo.undo_len(), undo_len_before);

        // 5. Undo one step (reverts walk_speed 4.5 back to prefab's 2.0) and Redo it back to 4.5!
        undo.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(
            doc.get_effective_property(npc_id, "sample.npc", "walk_speed", &registry, &prefabs)
                .unwrap(),
            Some(json!(2.0))
        );
        undo.redo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(
            doc.get_effective_property(npc_id, "sample.npc", "walk_speed", &registry, &prefabs)
                .unwrap(),
            Some(json!(4.5))
        );

        // 6. Validate scene (0 problems), Save to JSON, mark saved, and Reopen!
        assert!(validate_scene(&doc, &registry, &prefabs, &[]).is_empty());
        let saved_json = doc.to_json_pretty().unwrap();
        assert!(saved_json.contains("\"sample.npc\""));
        undo.mark_saved();
        assert!(!undo.is_dirty());

        let reopened = SceneDocument::from_json(&saved_json).unwrap();
        assert_eq!(reopened, doc);

        // 7. Play-In-Editor (PIE): fork isolated PreviewSession, mutate runtime Transform & NPC, Stop -> authoring doc unchanged!
        let preview = PreviewSession::start(&reopened, &registry, &prefabs).unwrap();
        let live_entity = preview.map.scene_to_ecs[&npc_id];
        {
            let mut tf = preview.world().get::<&mut Transform>(live_entity).unwrap();
            tf.position.x = 999.0;
        }
        preview.stop();

        assert_eq!(
            reopened
                .get_effective_property(npc_id, "engine.transform", "xy", &registry, &prefabs)
                .unwrap(),
            Some(json!([128.0, 64.0]))
        );
    }
}
