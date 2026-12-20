//! Reflected scene-level networking session preset & configuration (`scene.properties.network_session`).
use crate::{FieldKind, FieldSpec, registry::JsonField};
use engine_net::{Net, NetPresetConfig};
use serde_json::json;

pub mod pair;

pub const FIELD: &str = "network_session";

pub const PROPERTY: FieldSpec = FieldSpec {
    name: FIELD,
    label: "Networking preset & session",
    category: "Networking",
    tooltip: "Independently selectable networking mode, wire transport, hosting topology, player caps, interest limits, and security acknowledgements.",
    default_value: || json!(Net::single()),
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "scene.properties.network_session",
        schema: || {
            let mut schema: serde_json::Value =
                serde_json::from_str(include_str!("net.schema.json")).expect("net schema");
            // An annotation for session commands, outside the saved preset's properties.
            schema["x-patina-preview"] = json!({
                "id":"network_session.pair",
                "tier":crate::tier::Tier::Execute.as_str(),
                "commands":{"type":"array","minItems":1,"maxItems":pair::MAX_PAIR_COMMANDS,
                            "items":pair::op_schema()}
            });
            schema
        },
        validate: |v| {
            serde_json::from_value::<NetPresetConfig>(v.clone())
                .map_err(|e| e.to_string())?
                .validate()
        },
    }),
    ..FieldSpec::BASE
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ComponentRegistry, PrefabRegistry, SceneDocument, UndoStack,
        command_bus::{SceneEdit, SceneTransaction},
    };

    #[test]
    fn network_session_scene_property_validates_switches_and_undoes() {
        let reg = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("NetStage", 16);
        let mut history = UndoStack::new();

        let coop = Net::coop().players(6).dedicated();
        let set_edit = SceneEdit::SetSceneProperty {
            field: FIELD.to_owned(),
            value: json!(coop),
        };
        SceneTransaction {
            expected_revision: 0,
            label: "Set Co-op networking preset",
            edits: std::slice::from_ref(&set_edit),
        }
        .run(&mut doc, &mut history, &reg, &prefabs, false)
        .unwrap();

        let stored: NetPresetConfig =
            serde_json::from_value(doc.properties[FIELD].clone()).unwrap();
        assert_eq!(stored.max_players, 6);
        assert_eq!(stored.hosting, engine_net::HostingKind::Dedicated);

        // Reject offline hosting paired with non-in_process transport.
        let mut bad = Net::single();
        bad.transport = engine_net::TransportKind::AutoQuicWebTransport;
        let bad_edit = SceneEdit::SetSceneProperty {
            field: FIELD.to_owned(),
            value: json!(bad),
        };
        assert!(
            SceneTransaction {
                expected_revision: 1,
                label: "Invalid offline transport",
                edits: std::slice::from_ref(&bad_edit),
            }
            .run(&mut doc, &mut history, &reg, &prefabs, false)
            .is_err()
        );

        // Undo removes the property cleanly.
        history.undo(&mut doc, &reg, &prefabs).unwrap();
        assert!(!doc.properties.contains_key(FIELD));
    }
}
