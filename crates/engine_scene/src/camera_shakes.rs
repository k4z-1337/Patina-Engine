//! The scene's named camera shakes (`scene.properties.camera_shakes`), which a script plays with
//! `patina.camera_shake(to: player, preset: name)`. Studio's Play and the exported game play
//! them on the player's camera through `engine_camera::ScreenShake`; Studio's Inspector and MCP's
//! generic scene property edits author them, checked by the same [`PROPERTY`].
use crate::{FieldKind, FieldSpec, SceneDocument, registry::JsonField};
use engine_camera::ShakeProfile;
use serde_json::{Value, json};

/// The property's name.
pub const FIELD: &str = "camera_shakes";

pub const PROPERTY: FieldSpec = FieldSpec {
    name: FIELD,
    label: "Camera shakes",
    category: "Camera",
    tooltip: "Named shakes a script plays on the player's camera with patina.camera_shake(to: player, preset: \"name\"). A kick holds whole-pixel offsets for hold_ticks each; a rumble is noise that decays from trauma by decay_per_tick. Ticks are script ticks, 20 a second. The shake moves only the view.",
    default_value: || {
        json!({"tremor": {"kind": "rumble", "trauma": 1.0, "max_offset_px": [3.0, 2.0],
                          "decay_per_tick": 0.05, "step_ticks": 4}})
    },
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "scene.properties.camera_shakes",
        schema: || {
            serde_json::from_str(include_str!("camera_shakes.schema.json"))
                .expect("camera shakes schema")
        },
        validate: |v: &Value| parse(v).map(|_| ()),
    }),
    ..FieldSpec::BASE
};

fn parse(v: &Value) -> Result<ShakeProfile, String> {
    let profile: ShakeProfile = serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
    profile.check()?;
    Ok(profile)
}

/// The document's camera shakes; none when it has no `camera_shakes`.
///
/// # Errors
/// The property's value is not a profile [`PROPERTY`] accepts (a file edited by hand).
pub fn profile(doc: &SceneDocument) -> Result<ShakeProfile, String> {
    doc.properties
        .get(FIELD)
        .map_or_else(|| Ok(ShakeProfile::default()), parse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ComponentRegistry, PrefabRegistry, SceneSdkError, UndoStack,
        command_bus::{SceneEdit, SceneTransaction, TransactionError},
    };

    #[test]
    fn camera_shakes_validate_apply_and_undo() {
        let reg = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Shakes", 16);
        let mut history = UndoStack::new();
        assert_eq!(profile(&doc), Ok(ShakeProfile::default()));
        let set = |doc: &mut SceneDocument,
                   history: &mut UndoStack,
                   value: Value,
                   revision: u64|
         -> Result<(), TransactionError> {
            let edit = SceneEdit::SetSceneProperty {
                field: FIELD.into(),
                value,
            };
            SceneTransaction {
                expected_revision: revision,
                label: "Set camera shakes",
                edits: std::slice::from_ref(&edit),
            }
            .run(doc, history, &reg, &prefabs, false)
            .map(|_| ())
        };
        set(&mut doc, &mut history, (PROPERTY.default_value)(), 0).unwrap();
        assert!(profile(&doc).unwrap().get("tremor").is_some());
        // A value the shake would clamp is refused, naming the shake and the field.
        let Err(TransactionError::InvalidEdit {
            source: SceneSdkError::ValidationFailed { field, reason, .. },
            ..
        }) = set(
            &mut doc,
            &mut history,
            json!({"bump": {"kind": "kick", "x": [2], "hold_ticks": 1}}),
            1,
        )
        else {
            panic!("expected a refusal");
        };
        assert_eq!(field, FIELD);
        assert!(
            reason.contains("shake \"bump\": hold_ticks is 1"),
            "{reason}"
        );
        assert!(profile(&doc).unwrap().get("tremor").is_some());
        history.undo(&mut doc, &reg, &prefabs).unwrap();
        assert!(!doc.properties.contains_key(FIELD));
        // A hand-edited file's bad value is reported, not played.
        doc.properties
            .insert(FIELD.into(), json!({"x": {"kind": "wobble"}}));
        assert!(profile(&doc).unwrap_err().contains("wobble"));
    }

    #[test]
    fn the_schema_matches_the_checks_limits() {
        let schema = (PROPERTY.default_value)();
        assert!(parse(&schema).is_ok());
        let s: Value = serde_json::from_str(include_str!("camera_shakes.schema.json")).unwrap();
        assert_eq!(s["maxProperties"], engine_camera::MAX_NAMED_SHAKES);
        assert_eq!(
            s["propertyNames"]["maxLength"],
            engine_camera::MAX_SHAKE_NAME_BYTES
        );
        let kick = &s["additionalProperties"]["oneOf"][0]["properties"];
        assert_eq!(kick["x"]["maxItems"], engine_camera::MAX_KICK_LEN);
        assert_eq!(
            kick["hold_ticks"]["minimum"],
            engine_camera::MIN_KICK_HOLD_TICKS
        );
        let rumble = &s["additionalProperties"]["oneOf"][1]["properties"];
        assert_eq!(
            rumble["step_ticks"]["minimum"],
            engine_camera::MIN_RUMBLE_STEP_TICKS
        );
        assert_eq!(
            rumble["exponent"]["maximum"],
            engine_camera::MAX_RUMBLE_EXPONENT
        );
    }
}
