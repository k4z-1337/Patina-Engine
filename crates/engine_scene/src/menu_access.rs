//! The game menu is editable through both the scene Inspector and generic scene transactions.
use crate::{FieldKind, FieldSpec, registry::JsonField};
use engine_core::accessible_menu::MenuDef;
use serde_json::{Value, json};
pub const PROPERTY: FieldSpec = FieldSpec {
    name: "accessible_menu",
    label: "Game menu",
    category: "Accessibility",
    tooltip: "Retained menu pages, labelled controls, editable fields, dialogue captions and theme palette.",
    default_value: || json!({"title":"Menu","start":"main","foreground":[255,255,255],"background":[0,0,0],"pages":{"main":{"heading":"Menu","items":[]}}}),
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "scene.accessible_menu",
        schema: || {
            serde_json::from_str(include_str!("menu_access.schema.json")).expect("menu schema")
        },
        validate: |v: &Value| {
            serde_json::from_value::<MenuDef>(v.clone())
                .map_err(|e| e.to_string())?
                .validate()
        },
    }),
    ..FieldSpec::BASE
};
