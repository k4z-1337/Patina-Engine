//! Authored reference to a sprite's lighting sidecar, independent of runtime asset handles.
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{ComponentDescriptor, FieldKind, FieldSpec};

/// Reference stored in scene and prefab documents as `engine.proxy_sidecar`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneProxySource {
    /// Logical path resolved through the asset manifest.
    pub sidecar: String,
    /// Key in the v1 sidecar's `objects` map.
    pub object: String,
}

pub(crate) fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.proxy_sidecar",
        display_name: "Sprite light proxy",
        category: "Lighting",
        fields: &[
            FieldSpec {
                name: "sidecar",
                label: "Proxy sidecar",
                tooltip: "Logical path to a v1 lighting sidecar.",
                category: "Lighting",
                default_value: || json!(""),
                step: None,
                hidden: false,
                kind: FieldKind::Asset {
                    kind: "proxy_sidecar",
                },
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "object",
                label: "Object",
                tooltip: "Object name in the sidecar.",
                category: "Lighting",
                default_value: || json!(""),
                step: None,
                hidden: false,
                kind: FieldKind::String,
                ..FieldSpec::BASE
            },
        ],
        default_json: || json!({"sidecar": "", "object": ""}),
        serialize_entity: |world, entity| {
            serde_json::to_value(&*world.get::<&SceneProxySource>(entity).ok()?).ok()
        },
        apply_to_entity: |world, entity, value| {
            let source: SceneProxySource =
                serde_json::from_value(value.clone()).map_err(|err| err.to_string())?;
            world
                .insert_one(entity, source)
                .map_err(|err| err.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}
