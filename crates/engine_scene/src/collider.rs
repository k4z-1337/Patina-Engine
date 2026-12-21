//! Scene/prefab descriptor for fixed-step axis-aligned colliders and trigger areas.
use crate::{ComponentDescriptor, FieldKind, FieldSpec};
use engine_ecs::physics2d::{Aabb2d, Collider2d, CollisionKind};
use glam::Vec2;
use serde_json::json;

pub(crate) fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.collider2d",
        display_name: "2D collider",
        category: "Physics",
        fields: &[
            FieldSpec {
                name: "offset",
                label: "Top-left offset",
                tooltip: "World pixels relative to the root pivot.",
                category: "Physics",
                default_value: || json!([0, 0]),
                step: Some(1.),
                hidden: false,
                kind: FieldKind::Vec2,
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "size",
                label: "Size",
                tooltip: "Width and height in world pixels.",
                category: "Physics",
                default_value: || json!([16, 16]),
                step: Some(1.),
                hidden: false,
                kind: FieldKind::Vec2,
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "sensor",
                label: "Trigger area",
                tooltip: "Report crossings and allow passage.",
                category: "Physics",
                default_value: || json!(false),
                step: None,
                hidden: false,
                kind: FieldKind::Bool,
                ..FieldSpec::BASE
            },
        ],
        default_json: || json!({"offset":[0,0],"size":[16,16],"sensor":false}),
        serialize_entity: |world, id| {
            let c = world.get::<&Collider2d>(id).ok()?;
            Some(
                json!({"offset":c.bounds.min().to_array(),"size":(c.bounds.max()-c.bounds.min()).to_array(),"sensor":c.kind==CollisionKind::Sensor}),
            )
        },
        apply_to_entity: |world, id, value| {
            let min: Vec2 = serde_json::from_value(
                value
                    .get("offset")
                    .cloned()
                    .unwrap_or_else(|| json!([0, 0])),
            )
            .map_err(|e| e.to_string())?;
            let size: Vec2 = serde_json::from_value(
                value
                    .get("size")
                    .cloned()
                    .unwrap_or_else(|| json!([16, 16])),
            )
            .map_err(|e| e.to_string())?;
            let bounds = Aabb2d::new(min, min + size)
                .ok_or("Expected a positive width and height within the world coordinate range")?;
            let kind = if value
                .get("sensor")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                CollisionKind::Sensor
            } else {
                CollisionKind::Solid
            };
            world
                .insert_one(id, Collider2d { bounds, kind })
                .map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}
