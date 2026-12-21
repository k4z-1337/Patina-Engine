//! Named, fixed-tick animation controller shared by scenes, prefabs, Studio and MCP.
use crate::{ComponentDescriptor, FieldKind, FieldSpec, registry::JsonField};
use engine_core::animator::{Controller, Definition};
use serde_json::{Value, json};
pub const COMPONENT: &str = "engine.animator";
fn default_value() -> Value {
    json!(Definition::default())
}
pub fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: COMPONENT,
        display_name: "Sprite animator",
        category: "Animation",
        fields: &[FieldSpec {
            name: "definition",
            label: "State machine",
            category: "Animation",
            tooltip: "Named sprite states, clip IDs, typed parameters and priority-ordered fixed-tick transitions.",
            default_value,
            step: None,
            hidden: false,
            kind: FieldKind::ValidatedJson(&JsonField {
                id: "engine.animator.definition",
                schema: || serde_json::from_str(include_str!("definition.schema.json")).unwrap(),
                validate: |v| {
                    serde_json::from_value::<Definition>(v.clone())
                        .map_err(|e| e.to_string())?
                        .validate()
                },
            }),
            ..FieldSpec::BASE
        }],
        default_json: || json!({"definition":default_value()}),
        serialize_entity: |world, id| {
            Some(json!({"definition":world.get::<&Controller>(id).ok()?.definition()}))
        },
        apply_to_entity: |world, id, v| {
            let def = serde_json::from_value(v["definition"].clone()).map_err(|e| e.to_string())?;
            world
                .insert_one(id, Controller::new(def)?)
                .map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}
