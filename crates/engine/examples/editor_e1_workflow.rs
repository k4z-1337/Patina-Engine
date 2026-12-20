#![forbid(unsafe_code)]
//! Runnable E1 Editor SDK verification example (`T-15` / `EDITOR_DESIGN.md` Sec 2):
//! Demonstrates painting 5 tiles (coalesced stroke), placing a prefab NPC, editing properties,
//! rejecting an out-of-range edit cleanly, undo/redo, JSON save/reopen with stable string IDs,
//! and Play-In-Editor (`PreviewSession`) preserving the authoring scene on Stop.

use engine::core::{Entity, Transform, World};
use engine::glam::IVec2;
use engine::scene_sdk::{
    ComponentDescriptor, ComponentRegistry, FieldKind, FieldSpec, PaintTileCommand,
    PlaceEntityCommand, PrefabDocument, PrefabRegistry, PreviewSession, SceneDocument,
    SetPropertyCommand, UndoStack, validate_scene,
};

#[derive(Debug, Clone)]
struct NpcController {
    name: String,
    walk_speed: f32,
}

fn default_name() -> serde_json::Value {
    serde_json::json!("Guide")
}
fn default_speed() -> serde_json::Value {
    serde_json::json!(2.5)
}

static NPC_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "name",
        label: "Display Name",
        tooltip: "Character label shown in dialogue.",
        category: "Identity",
        default_value: default_name,
        step: None,
        hidden: false,
        kind: FieldKind::String,
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "walk_speed",
        label: "Walk Speed",
        tooltip: "Movement speed in tiles/sec (0.0 to 10.0).",
        category: "Movement",
        default_value: default_speed,
        step: Some(0.5),
        hidden: false,
        kind: FieldKind::Float {
            min: Some(0.0),
            max: Some(10.0),
        },
        ..FieldSpec::BASE
    },
];

fn npc_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "example.npc_controller",
        display_name: "NPC Controller",
        category: "Gameplay",
        fields: NPC_FIELDS,
        default_json: || serde_json::json!({ "name": "Guide", "walk_speed": 2.5 }),
        serialize_entity: |world: &World, entity: Entity| {
            let c = world.get::<&NpcController>(entity).ok()?;
            Some(serde_json::json!({ "name": c.name, "walk_speed": c.walk_speed }))
        },
        apply_to_entity: |world: &mut World, entity: Entity, val: &serde_json::Value| {
            let name = val
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("Guide")
                .to_owned();
            let walk_speed = val
                .get("walk_speed")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(2.5) as f32;
            let _ = world.insert_one(entity, NpcController { name, walk_speed });
            Ok(())
        },
        ..ComponentDescriptor::BASE
    }
}

fn main() {
    engine::core::init_logging();

    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(npc_descriptor());

    let mut prefabs = PrefabRegistry::new();
    prefabs.register(
        PrefabDocument::new("prefab.guide_npc", "Village Guide", "Characters")
            .with_component(
                "engine.transform",
                serde_json::json!({ "xy": [0.0, 0.0], "z": 0.0 }),
            )
            .with_component(
                "example.npc_controller",
                serde_json::json!({ "name": "Guide", "walk_speed": 2.5 }),
            ),
    );

    let mut doc = SceneDocument::new_template("E1 Starter Meadow", 64);
    let mut undo = UndoStack::new();

    // 1. Paint 5 ground tiles as a single coalesced brush drag (stroke_group = Some(1)).
    for x in 0..5 {
        undo.execute(
            &mut doc,
            &registry,
            &prefabs,
            PaintTileCommand::single("Ground", IVec2::new(x, 0), 1, Some(1)),
        )
        .expect("paint tile");
    }

    // 2. Place prefab NPC at (192, 64).
    let place = PlaceEntityCommand::from_prefab("prefab.guide_npc", [192.0, 64.0]);
    undo.execute(&mut doc, &registry, &prefabs, place)
        .expect("place prefab");
    let npc_id = *doc.entities.keys().next().expect("placed entity");

    // 3. Edit NPC name & walk_speed.
    undo.execute(
        &mut doc,
        &registry,
        &prefabs,
        SetPropertyCommand::new(
            npc_id,
            "example.npc_controller",
            "name",
            serde_json::json!("Mira"),
            None,
        ),
    )
    .expect("set name");
    undo.execute(
        &mut doc,
        &registry,
        &prefabs,
        SetPropertyCommand::new(
            npc_id,
            "example.npc_controller",
            "walk_speed",
            serde_json::json!(4.0),
            None,
        ),
    )
    .expect("set speed");

    // 4. Verify invalid property edit (speed = 99.0 > max 10.0) fails cleanly without state change.
    let invalid = undo.execute(
        &mut doc,
        &registry,
        &prefabs,
        SetPropertyCommand::new(
            npc_id,
            "example.npc_controller",
            "walk_speed",
            serde_json::json!(99.0),
            None,
        ),
    );
    assert!(invalid.is_err(), "out-of-range speed must fail validation");

    // 5. Undo one step (walk_speed -> 2.5), then Redo (walk_speed -> 4.0).
    let _ = undo.undo(&mut doc, &registry, &prefabs).expect("undo");
    let _ = undo.redo(&mut doc, &registry, &prefabs).expect("redo");

    // 6. Save & reopen JSON, verifying zero validation problems.
    let problems = validate_scene(&doc, &registry, &prefabs, &[]);
    assert!(problems.is_empty(), "expected zero validation problems");
    let json_text = doc.to_json_pretty().expect("serialize scene");
    undo.mark_saved();
    let reopened = SceneDocument::from_json(&json_text).expect("reopen scene");
    assert_eq!(reopened, doc);

    // 7. Play-In-Editor fork -> simulate movement -> Stop -> authoring doc stays untouched!
    let mut preview = PreviewSession::start(&reopened, &registry, &prefabs).expect("start PIE");
    let fork_us = preview.fork_duration_us;
    let runtime_npc = preview.map.scene_to_ecs[&npc_id];
    {
        let mut tf = preview
            .world_mut()
            .get::<&mut Transform>(runtime_npc)
            .expect("runtime transform");
        tf.position.x += 64.0 * 3.0;
    }
    preview.stop();

    let authoring_xy = reopened
        .get_effective_property(npc_id, "engine.transform", "xy", &registry, &prefabs)
        .expect("read authoring xy");
    assert_eq!(authoring_xy, Some(serde_json::json!([192.0, 64.0])));

    log::info!(
        "E1 workflow verified: tiles={}, entities={}, undo_steps={}, pie_fork={}us",
        reopened.layer("Ground").unwrap().painted_tile_count(),
        reopened.entities.len(),
        undo.undo_len(),
        fork_us
    );
    println!(
        "E1 SDK OK | painted_tiles={} | entity={:?} | undo_history={:?} | pie_fork_us={}",
        reopened.layer("Ground").unwrap().painted_tile_count(),
        npc_id,
        undo.history_labels(),
        fork_us
    );
}
