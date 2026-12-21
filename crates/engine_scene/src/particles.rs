//! Reflected scene and prefab descriptor for authored 2D GPU particle emitters
//! (`engine.particle_emitter_2d`).

use crate::{ComponentDescriptor, FieldKind, FieldSpec};
use engine_core::{
    MAX_EMITTER_INITIAL_BURST, MAX_EMITTER_INTERVAL_TICKS, MAX_EMITTER_PER_INTERVAL,
    ParticleEmitterConfig2d,
};
use serde_json::{Value, json};

/// Stable component identifier for authored 2D GPU particle emitters.
pub const COMPONENT: &str = "engine.particle_emitter_2d";

const BLEND_MODES: &[&str] = &["alpha", "additive"];
const I16_MIN: i64 = i16::MIN as i64;
const I16_MAX: i64 = i16::MAX as i64;
const U16_MAX: i64 = u16::MAX as i64;
const MAX_INTERVAL_I64: i64 = MAX_EMITTER_INTERVAL_TICKS as i64;
const MAX_PER_INTERVAL_I64: i64 = MAX_EMITTER_PER_INTERVAL as i64;
const MAX_BURST_I64: i64 = MAX_EMITTER_INITIAL_BURST as i64;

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
        category: "Effects",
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
        "Enable or pause periodic and burst particle emission.",
        FieldKind::Bool,
        || json!(true),
        None,
    ),
    field(
        "blend",
        "Blend mode",
        "Compositing mode: straight alpha or glowing additive RGB.",
        FieldKind::Enum(BLEND_MODES),
        || json!("alpha"),
        None,
    ),
    field(
        "layer",
        "Layer",
        "Sort order relative to other 2D particle emitters.",
        FieldKind::Int {
            min: Some(I16_MIN),
            max: Some(I16_MAX),
        },
        || json!(0),
        Some(1.0),
    ),
    field(
        "seed",
        "Seed",
        "Deterministic PRNG seed for particle spawn spread and lifetimes.",
        FieldKind::Int {
            min: Some(0),
            max: Some(i64::MAX),
        },
        || json!(1),
        Some(1.0),
    ),
    field(
        "image",
        "Particle image",
        "Optional relative PNG asset path; leave empty for crisp procedural quads.",
        FieldKind::Asset { kind: "image" },
        || json!(""),
        None,
    ),
    field(
        "lifetime_min_ticks",
        "Min lifetime (ticks)",
        "Minimum particle lifetime in fixed simulation ticks.",
        FieldKind::Int {
            min: Some(1),
            max: Some(U16_MAX),
        },
        || json!(30),
        Some(1.0),
    ),
    field(
        "lifetime_max_ticks",
        "Max lifetime (ticks)",
        "Maximum particle lifetime in fixed simulation ticks (>= min).",
        FieldKind::Int {
            min: Some(1),
            max: Some(U16_MAX),
        },
        || json!(60),
        Some(1.0),
    ),
    field(
        "interval_ticks",
        "Interval (ticks)",
        "Fixed ticks between periodic emissions (0 disables periodic emission).",
        FieldKind::Int {
            min: Some(0),
            max: Some(MAX_INTERVAL_I64),
        },
        || json!(4),
        Some(1.0),
    ),
    field(
        "per_interval",
        "Per interval",
        "Particles spawned each periodic emission interval.",
        FieldKind::Int {
            min: Some(0),
            max: Some(MAX_PER_INTERVAL_I64),
        },
        || json!(2),
        Some(1.0),
    ),
    field(
        "initial_burst",
        "Initial burst",
        "One-shot particles emitted when the emitter becomes active.",
        FieldKind::Int {
            min: Some(0),
            max: Some(MAX_BURST_I64),
        },
        || json!(0),
        Some(1.0),
    ),
    field(
        "offset",
        "Offset XY",
        "Emitter origin offset [x, y] in world pixels.",
        FieldKind::Vec2,
        || json!([0.0, 0.0]),
        Some(1.0),
    ),
    field(
        "height_offset",
        "Height offset (H)",
        "Emitter origin height in world pixels (+H lifts upward).",
        FieldKind::Float {
            min: None,
            max: None,
        },
        || json!(0.0),
        Some(1.0),
    ),
    field(
        "position_spread",
        "Position spread XY",
        "Uniform half-width spawn spread [x, y] in world pixels.",
        FieldKind::Vec2,
        || json!([4.0, 4.0]),
        Some(1.0),
    ),
    field(
        "height_spread",
        "Height spread (H)",
        "Uniform half-width vertical spawn spread in world pixels.",
        FieldKind::Float {
            min: Some(0.0),
            max: None,
        },
        || json!(0.0),
        Some(1.0),
    ),
    field(
        "velocity",
        "Velocity XY",
        "Mean initial particle velocity [vx, vy] in world pixels per second.",
        FieldKind::Vec2,
        || json!([0.0, 0.0]),
        Some(1.0),
    ),
    field(
        "height_velocity",
        "Height velocity (H)",
        "Mean initial vertical speed in pixels per second (+H rises).",
        FieldKind::Float {
            min: None,
            max: None,
        },
        || json!(24.0),
        Some(1.0),
    ),
    field(
        "velocity_spread",
        "Velocity spread XY",
        "Uniform half-width velocity jitter [vx, vy] in pixels per second.",
        FieldKind::Vec2,
        || json!([12.0, 6.0]),
        Some(1.0),
    ),
    field(
        "height_velocity_spread",
        "Height velocity spread",
        "Uniform half-width vertical speed jitter in pixels per second.",
        FieldKind::Float {
            min: Some(0.0),
            max: None,
        },
        || json!(8.0),
        Some(1.0),
    ),
    field(
        "acceleration",
        "Acceleration XY",
        "Constant horizontal acceleration [ax, ay] in pixels per second squared.",
        FieldKind::Vec2,
        || json!([0.0, 0.0]),
        Some(1.0),
    ),
    field(
        "height_acceleration",
        "Height acceleration (H)",
        "Constant vertical acceleration in pixels per second squared (negative falls).",
        FieldKind::Float {
            min: None,
            max: None,
        },
        || json!(-18.0),
        Some(1.0),
    ),
    field(
        "wind_response",
        "Wind response",
        "Scale factor for Environment weather wind advection.",
        FieldKind::Float {
            min: Some(-8.0),
            max: Some(8.0),
        },
        || json!(0.25),
        Some(0.05),
    ),
    field(
        "size_start",
        "Size at birth",
        "Particle quad [width, height] in world pixels at birth.",
        FieldKind::Vec2,
        || json!([4.0, 4.0]),
        Some(0.5),
    ),
    field(
        "size_mid",
        "Size at half-life",
        "Particle quad [width, height] in world pixels at half-life.",
        FieldKind::Vec2,
        || json!([3.0, 3.0]),
        Some(0.5),
    ),
    field(
        "size_end",
        "Size at death",
        "Particle quad [width, height] in world pixels at death.",
        FieldKind::Vec2,
        || json!([1.0, 1.0]),
        Some(0.5),
    ),
    field(
        "color_start",
        "Color at birth",
        "sRGB RGBA tint at birth.",
        FieldKind::Color,
        || json!([1.0, 0.92, 0.55, 1.0]),
        None,
    ),
    field(
        "color_mid",
        "Color at half-life",
        "sRGB RGBA tint at half-life.",
        FieldKind::Color,
        || json!([1.0, 0.52, 0.22, 0.85]),
        None,
    ),
    field(
        "color_end",
        "Color at death",
        "sRGB RGBA tint at death.",
        FieldKind::Color,
        || json!([0.35, 0.16, 0.12, 0.0]),
        None,
    ),
];

/// Returns the reflected descriptor for `engine.particle_emitter_2d`.
pub fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: COMPONENT,
        display_name: "2D Particle Emitter",
        category: "Effects",
        fields: FIELDS,
        default_json: || {
            serde_json::to_value(ParticleEmitterConfig2d::default())
                .expect("serialize default ParticleEmitterConfig2d")
        },
        serialize_entity: |world, entity| {
            let cfg = world.get::<&ParticleEmitterConfig2d>(entity).ok()?;
            serde_json::to_value(&*cfg).ok()
        },
        apply_to_entity: |world, entity, value| {
            let cfg: ParticleEmitterConfig2d =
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
    use engine_core::{ParticleBlendMode, World};
    use std::collections::BTreeMap;

    #[test]
    fn particle_emitter_reflects_validates_instantiates_and_undoes() {
        let reg = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let desc = reg.get(COMPONENT).expect("registered particle emitter");
        assert!(desc.validate_object(&(desc.default_json)()).is_ok());

        let mut doc = SceneDocument::new_template("Campfire", 16);
        let id = doc.allocate_entity_id();
        let mut components = BTreeMap::new();
        components.insert("engine.transform".to_owned(), json!({"xy": [32.0, 48.0]}));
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
            SetPropertyCommand::new(id, COMPONENT, "blend", json!("additive"), None),
        )
        .unwrap();

        let mut world = World::new();
        let map = doc.instantiate(&mut world, &reg, &prefabs).unwrap();
        let ecs = map.scene_to_ecs[&id];
        let live = world.get::<&ParticleEmitterConfig2d>(ecs).unwrap();
        assert_eq!(live.blend, ParticleBlendMode::Additive);
        assert_eq!(live.height_velocity, 24.0);
        drop(live);

        // Undo reverts blend back to alpha.
        undo.undo(&mut doc, &reg, &prefabs).unwrap();
        assert_eq!(
            doc.entity(id).unwrap().components[COMPONENT]["blend"],
            json!("alpha")
        );

        // Invalid blend enum is rejected by schema validation.
        assert!(
            reg.validate_property(COMPONENT, "blend", &json!("multiply"))
                .is_err()
        );

        // Inverted lifetime range is caught on instantiation validation.
        let mut bad_doc = doc.clone();
        bad_doc
            .entities
            .get_mut(&id)
            .unwrap()
            .components
            .get_mut(COMPONENT)
            .unwrap()["lifetime_min_ticks"] = json!(90);
        bad_doc
            .entities
            .get_mut(&id)
            .unwrap()
            .components
            .get_mut(COMPONENT)
            .unwrap()["lifetime_max_ticks"] = json!(30);
        assert!(
            bad_doc
                .instantiate(&mut World::new(), &reg, &prefabs)
                .is_err()
        );
    }
}
