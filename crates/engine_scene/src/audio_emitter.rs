//! Reflected scene and prefab descriptor for authored 2D spatial audio emitters
//! (`engine.audio_emitter_2d`).

use crate::{ComponentDescriptor, FieldKind, FieldSpec};
use engine_core::{AudioEmitterConfig2d, MAX_AUDIO_EMITTER_POLYPHONY};
use serde_json::{Value, json};

/// Stable component identifier for authored 2D spatial audio emitters.
pub const COMPONENT: &str = "engine.audio_emitter_2d";

const BUS_KINDS: &[&str] = &["master", "music", "sfx", "voice"];
const MAX_POLY_I64: i64 = MAX_AUDIO_EMITTER_POLYPHONY as i64;

const fn field(
    name: &'static str,
    label: &'static str,
    tooltip: &'static str,
    kind: FieldKind,
    default_value: fn() -> Value,
    step: Option<f64>,
) -> FieldSpec {
    FieldSpec {
        name,
        label,
        tooltip,
        category: "Audio",
        kind,
        default_value,
        step,
        hidden: false,
        ..FieldSpec::BASE
    }
}

const FIELDS: &[FieldSpec] = &[
    field(
        "enabled",
        "Enabled",
        "Enable or mute this audio emitter.",
        FieldKind::Bool,
        || json!(true),
        None,
    ),
    field(
        "sound",
        "Sound asset",
        "Project-relative .ogg or .wav audio asset path.",
        FieldKind::Asset { kind: "audio" },
        || json!(""),
        None,
    ),
    field(
        "bus",
        "Bus",
        "Mixer bus routing (master, music, sfx, or voice).",
        FieldKind::Enum(BUS_KINDS),
        || json!("sfx"),
        None,
    ),
    field(
        "volume",
        "Volume",
        "Linear gain multiplier (0.0 to 2.0).",
        FieldKind::Float {
            min: Some(0.0),
            max: Some(2.0),
        },
        || json!(1.0),
        Some(0.05),
    ),
    field(
        "pitch",
        "Pitch",
        "Base playback speed and pitch ratio (0.25 to 4.0).",
        FieldKind::Float {
            min: Some(0.25),
            max: Some(4.0),
        },
        || json!(1.0),
        Some(0.05),
    ),
    field(
        "pitch_variation",
        "Pitch variation",
        "Random playback pitch spread in semitones (0.0 to 12.0).",
        FieldKind::Float {
            min: Some(0.0),
            max: Some(12.0),
        },
        || json!(0.0),
        Some(0.25),
    ),
    field(
        "autoplay",
        "Autoplay",
        "Start playback automatically when the scene opens or Play starts.",
        FieldKind::Bool,
        || json!(true),
        None,
    ),
    field(
        "spatial",
        "Spatial 2D",
        "Attenuate with distance and pan stereo relative to the 2D listener.",
        FieldKind::Bool,
        || json!(true),
        None,
    ),
    field(
        "near_px",
        "Near radius (px)",
        "Full-volume radius around the emitter in world pixels.",
        FieldKind::Float {
            min: Some(0.0),
            max: None,
        },
        || json!(32.0),
        Some(4.0),
    ),
    field(
        "far_px",
        "Far radius (px)",
        "Silence attenuation radius in world pixels (must exceed near_px).",
        FieldKind::Float {
            min: Some(1.0),
            max: None,
        },
        || json!(240.0),
        Some(8.0),
    ),
    field(
        "height_offset",
        "Height offset (H)",
        "Emitter elevation offset in world pixels.",
        FieldKind::Float {
            min: None,
            max: None,
        },
        || json!(0.0),
        Some(1.0),
    ),
    field(
        "max_polyphony",
        "Max polyphony",
        "Maximum simultaneous voices for this emitter (1 to 16).",
        FieldKind::Int {
            min: Some(1),
            max: Some(MAX_POLY_I64),
        },
        || json!(2),
        Some(1.0),
    ),
];

/// Returns the reflected descriptor for `engine.audio_emitter_2d`.
pub fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: COMPONENT,
        display_name: "2D Audio Emitter",
        category: "Audio",
        fields: FIELDS,
        default_json: || {
            serde_json::to_value(AudioEmitterConfig2d::default())
                .expect("serialize default AudioEmitterConfig2d")
        },
        serialize_entity: |world, entity| {
            let cfg = world.get::<&AudioEmitterConfig2d>(entity).ok()?;
            serde_json::to_value(&*cfg).ok()
        },
        apply_to_entity: |world, entity, value| {
            let cfg: AudioEmitterConfig2d =
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            cfg.validate()?;
            world.insert_one(entity, cfg).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument, SetPropertyCommand,
        UndoStack,
    };
    use engine_core::{AudioBusKind, World};
    use std::collections::BTreeMap;

    #[test]
    fn audio_emitter_reflects_validates_instantiates_and_undoes() {
        let reg = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let desc = reg.get(COMPONENT).expect("registered audio emitter");
        assert!(desc.validate_object(&(desc.default_json)()).is_ok());

        let mut doc = SceneDocument::new_template("SoundStage", 16);
        let id = doc.allocate_entity_id();
        let mut components = BTreeMap::new();
        components.insert("engine.transform".to_owned(), json!({"xy": [64.0, 32.0]}));
        components.insert(COMPONENT.to_owned(), (desc.default_json)());
        doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components,
            },
        );

        let mut undo = UndoStack::new();
        undo.execute(
            &mut doc,
            &reg,
            &prefabs,
            SetPropertyCommand::new(id, COMPONENT, "bus", json!("music"), None),
        )
        .unwrap();
        undo.execute(
            &mut doc,
            &reg,
            &prefabs,
            SetPropertyCommand::new(id, COMPONENT, "sound", json!("sfx/fire.wav"), None),
        )
        .unwrap();

        let mut world = World::new();
        let map = doc.instantiate(&mut world, &reg, &prefabs).unwrap();
        let ecs = map.scene_to_ecs[&id];
        let live = world.get::<&AudioEmitterConfig2d>(ecs).unwrap();
        assert_eq!(live.bus, AudioBusKind::Music);
        assert_eq!(live.sound, "sfx/fire.wav");
        drop(live);

        undo.undo(&mut doc, &reg, &prefabs).unwrap();
        assert_eq!(
            doc.entity(id).unwrap().components[COMPONENT]["sound"],
            json!("")
        );

        assert!(
            reg.validate_property(COMPONENT, "bus", &json!("ambient"))
                .is_err()
        );

        let mut bad_doc = doc.clone();
        bad_doc
            .entities
            .get_mut(&id)
            .unwrap()
            .components
            .get_mut(COMPONENT)
            .unwrap()["near_px"] = json!(200.0);
        bad_doc
            .entities
            .get_mut(&id)
            .unwrap()
            .components
            .get_mut(COMPONENT)
            .unwrap()["far_px"] = json!(100.0);
        assert!(
            bad_doc
                .instantiate(&mut World::new(), &reg, &prefabs)
                .is_err()
        );
    }
}
