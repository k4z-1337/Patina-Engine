//! A portable ECS message for 2D labels and map text. Its Fluent catalog is a game asset.
use crate::{ComponentDescriptor, FieldKind, FieldSpec, registry::JsonField};
use engine_core::message::{Argument, Message};
use serde_json::json;
use std::collections::BTreeMap;

const ARGS: JsonField = JsonField {
    id: "engine.localized_text.args",
    schema: || json!({"type":"object","additionalProperties":{"type":["string","number"]}}),
    validate: |value| {
        serde_json::from_value::<BTreeMap<String, Argument>>(value.clone())
            .map(|_| ())
            .map_err(|e| e.to_string())
    },
};

pub(crate) fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.localized_text",
        display_name: "Localized text",
        category: "Text",
        fields: &[
            FieldSpec {
                name: "key",
                label: "Message key",
                tooltip: "Fluent message identifier in the game's catalog.",
                category: "Text",
                default_value: || json!("message"),
                step: None,
                hidden: false,
                kind: FieldKind::String,
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "args",
                label: "Arguments",
                tooltip: "Named text and number values for selectors and substitution.",
                category: "Text",
                default_value: || json!({}),
                step: None,
                hidden: false,
                kind: FieldKind::ValidatedJson(&ARGS),
                ..FieldSpec::BASE
            },
        ],
        default_json: || json!({"key":"message","args":{}}),
        serialize_entity: |world, entity| {
            serde_json::to_value(&*world.get::<&Message>(entity).ok()?).ok()
        },
        apply_to_entity: |world, entity, value| {
            let message: Message =
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            world.insert_one(entity, message).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ComponentRegistry;
    use engine_core::World;

    #[test]
    fn authored_message_round_trips_and_rejects_invalid_arguments() {
        let registry = ComponentRegistry::with_engine_defaults();
        let desc = registry.get("engine.localized_text").unwrap();
        let message = json!({"key":"room-visitors","args":{"count":3.0, "guest":"Sam"}});
        let mut world = World::new();
        let entity = world.spawn(());
        (desc.apply_to_entity)(&mut world, entity, &message).unwrap();
        assert_eq!((desc.serialize_entity)(&world, entity), Some(message));
        let field = desc.field("args").unwrap();
        assert!(
            field
                .validate(desc.stable_id, &json!({"count":[]}))
                .is_err()
        );
    }
}
