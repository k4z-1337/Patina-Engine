//! Reflected scene/prefab descriptors for 2D render layers, Y-sorting, atomic sorting groups,
//! and hardware stencil sprite masks.

use crate::{ComponentDescriptor, FieldKind, FieldSpec};
use engine_core::{
    MAX_MASK_CHANNEL, MaskInteraction, RenderLayer, SortingGroup, SpriteMask,
    SpriteMaskInteraction, YSort,
};
use serde_json::{Value, json};

pub const RENDER_LAYER_COMPONENT: &str = "engine.render_layer";
pub const YSORT_COMPONENT: &str = "engine.ysort";
pub const SORTING_GROUP_COMPONENT: &str = "engine.sorting_group";
pub const SPRITE_MASK_COMPONENT: &str = "engine.sprite_mask";
pub const SPRITE_MASK_INTERACTION_COMPONENT: &str = "engine.sprite_mask_interaction";

const MASK_MODES: &[&str] = &["none", "visible_inside_mask", "visible_outside_mask"];
const I16_MIN: i64 = i16::MIN as i64;
const I16_MAX: i64 = i16::MAX as i64;
const U32_MAX: i64 = u32::MAX as i64;
const MAX_CHANNEL_I64: i64 = MAX_MASK_CHANNEL as i64;

fn parse_i16(value: &Value, field: &str, default: i16) -> Result<i16, String> {
    match value.get(field) {
        None => Ok(default),
        Some(v) => v
            .as_i64()
            .and_then(|n| i16::try_from(n).ok())
            .ok_or_else(|| format!("{field} must be an integer in {}..={}", i16::MIN, i16::MAX)),
    }
}

fn parse_u32(value: &Value, field: &str, default: u32) -> Result<u32, String> {
    match value.get(field) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("{field} must be an unsigned 32-bit integer")),
    }
}

fn parse_channel(value: &Value, field: &str, default: u8) -> Result<u8, String> {
    match value.get(field) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .filter(|&c| c <= MAX_MASK_CHANNEL)
            .ok_or_else(|| format!("{field} must be an integer in 0..={MAX_MASK_CHANNEL}")),
    }
}

fn parse_f32(value: &Value, field: &str, default: f32) -> Result<f32, String> {
    match value.get(field) {
        None => Ok(default),
        Some(v) => {
            let num = v
                .as_f64()
                .ok_or_else(|| format!("{field} must be a finite number"))?;
            let out = num as f32;
            if !out.is_finite() {
                return Err(format!("{field} must be a finite number"));
            }
            Ok(out)
        }
    }
}

fn parse_bool(value: &Value, field: &str, default: bool) -> Result<bool, String> {
    match value.get(field) {
        None => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("{field} must be a boolean")),
    }
}

pub(crate) fn render_layer_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: RENDER_LAYER_COMPONENT,
        display_name: "Render Layer",
        category: "Rendering",
        fields: &[FieldSpec {
            name: "layer",
            label: "Layer",
            tooltip: "Coarse 2D render layer (-20 parallax, -10 ground, 0 actors, 10 overhead, 20 VFX).",
            category: "Rendering",
            default_value: || json!(0),
            step: Some(1.0),
            hidden: false,
            kind: FieldKind::Int {
                min: Some(I16_MIN),
                max: Some(I16_MAX),
            },
            ..FieldSpec::BASE
        }],
        default_json: || json!({"layer": 0}),
        serialize_entity: |world, id| {
            let layer = world.get::<&RenderLayer>(id).ok()?;
            Some(json!({"layer": layer.0}))
        },
        apply_to_entity: |world, id, value| {
            let layer = parse_i16(value, "layer", 0)?;
            world
                .insert_one(id, RenderLayer(layer))
                .map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

pub(crate) fn ysort_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: YSORT_COMPONENT,
        display_name: "Y-Sort",
        category: "Rendering",
        fields: &[
            FieldSpec {
                name: "foot_offset_y",
                label: "Foot offset Y",
                tooltip: "Local pixel offset from Transform.y to the ground contact foot line.",
                category: "Rendering",
                default_value: || json!(0.0),
                step: Some(1.0),
                hidden: false,
                kind: FieldKind::Float {
                    min: Some(-1_000_000.0),
                    max: Some(1_000_000.0),
                },
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "elevation",
                label: "Elevation",
                tooltip: "Bridge/ledge elevation tier (higher sorts above lower).",
                category: "Rendering",
                default_value: || json!(0.0),
                step: Some(1.0),
                hidden: false,
                kind: FieldKind::Float {
                    min: Some(-32_768.0),
                    max: Some(32_767.0),
                },
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "z_bias",
                label: "Z bias",
                tooltip: "Tie-breaker bias within identical layer, elevation and foot Y.",
                category: "Rendering",
                default_value: || json!(0),
                step: Some(1.0),
                hidden: false,
                kind: FieldKind::Int {
                    min: Some(I16_MIN),
                    max: Some(I16_MAX),
                },
                ..FieldSpec::BASE
            },
        ],
        default_json: || json!({"foot_offset_y": 0.0, "elevation": 0.0, "z_bias": 0}),
        serialize_entity: |world, id| {
            let ys = world.get::<&YSort>(id).ok()?;
            Some(json!({
                "foot_offset_y": ys.foot_offset_y,
                "elevation": ys.elevation,
                "z_bias": ys.z_bias,
            }))
        },
        apply_to_entity: |world, id, value| {
            let ysort = YSort {
                foot_offset_y: parse_f32(value, "foot_offset_y", 0.0)?,
                elevation: parse_f32(value, "elevation", 0.0)?,
                z_bias: parse_i16(value, "z_bias", 0)?,
            };
            world.insert_one(id, ysort).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

pub(crate) fn sorting_group_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: SORTING_GROUP_COMPONENT,
        display_name: "Sorting Group",
        category: "Rendering",
        fields: &[
            FieldSpec {
                name: "layer",
                label: "Layer",
                tooltip: "Outer render layer where this atomic sorting group is placed.",
                category: "Rendering",
                default_value: || json!(0),
                step: Some(1.0),
                hidden: false,
                kind: FieldKind::Int {
                    min: Some(I16_MIN),
                    max: Some(I16_MAX),
                },
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "order",
                label: "Order in layer",
                tooltip: "Outer tie-breaking order among sorting groups sharing layer and Y.",
                category: "Rendering",
                default_value: || json!(0),
                step: Some(1.0),
                hidden: false,
                kind: FieldKind::Int {
                    min: Some(I16_MIN),
                    max: Some(I16_MAX),
                },
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "group_id",
                label: "Group ID",
                tooltip: "0 scopes to this entity's hierarchy; non-zero joins all entities with the same Group ID into one atomic draw block.",
                category: "Rendering",
                default_value: || json!(0),
                step: Some(1.0),
                hidden: false,
                kind: FieldKind::Int {
                    min: Some(0),
                    max: Some(U32_MAX),
                },
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "sort_at_root",
                label: "Sort at root",
                tooltip: "Pin all group members to the group root/anchor Y so outside sprites cannot split the group.",
                category: "Rendering",
                default_value: || json!(true),
                step: None,
                hidden: false,
                kind: FieldKind::Bool,
                ..FieldSpec::BASE
            },
        ],
        default_json: || json!({"layer": 0, "order": 0, "group_id": 0, "sort_at_root": true}),
        serialize_entity: |world, id| {
            let group = world.get::<&SortingGroup>(id).ok()?;
            Some(json!({
                "layer": group.layer.0,
                "order": group.order,
                "group_id": group.group_id,
                "sort_at_root": group.sort_at_root,
            }))
        },
        apply_to_entity: |world, id, value| {
            let group = SortingGroup {
                layer: RenderLayer(parse_i16(value, "layer", 0)?),
                order: parse_i16(value, "order", 0)?,
                group_id: parse_u32(value, "group_id", 0)?,
                sort_at_root: parse_bool(value, "sort_at_root", true)?,
            };
            world.insert_one(id, group).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

pub(crate) fn sprite_mask_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: SPRITE_MASK_COMPONENT,
        display_name: "Sprite Mask",
        category: "Rendering",
        fields: &[
            FieldSpec {
                name: "alpha_cutoff",
                label: "Alpha cutoff",
                tooltip: "Texels with alpha strictly above this threshold write to the stencil mask (0.0..=1.0).",
                category: "Rendering",
                default_value: || json!(0.5),
                step: Some(0.05),
                hidden: false,
                kind: FieldKind::Float {
                    min: Some(0.0),
                    max: Some(1.0),
                },
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "channel",
                label: "Mask channel",
                tooltip: "Independent stencil mask bit channel (0..=7).",
                category: "Rendering",
                default_value: || json!(0),
                step: Some(1.0),
                hidden: false,
                kind: FieldKind::Int {
                    min: Some(0),
                    max: Some(MAX_CHANNEL_I64),
                },
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "enabled",
                label: "Enabled",
                tooltip: "Write this sprite's cutout into the stencil mask buffer.",
                category: "Rendering",
                default_value: || json!(true),
                step: None,
                hidden: false,
                kind: FieldKind::Bool,
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "draw_sprite",
                label: "Draw sprite",
                tooltip: "When false, writes stencil mask only; when true, also draws the sprite's color pixels.",
                category: "Rendering",
                default_value: || json!(false),
                step: None,
                hidden: false,
                kind: FieldKind::Bool,
                ..FieldSpec::BASE
            },
        ],
        default_json: || json!({"alpha_cutoff": 0.5, "channel": 0, "enabled": true, "draw_sprite": false}),
        serialize_entity: |world, id| {
            let mask = world.get::<&SpriteMask>(id).ok()?;
            Some(json!({
                "alpha_cutoff": mask.alpha_cutoff,
                "channel": mask.channel,
                "enabled": mask.enabled,
                "draw_sprite": mask.draw_sprite,
            }))
        },
        apply_to_entity: |world, id, value| {
            let alpha_cutoff = parse_f32(value, "alpha_cutoff", 0.5)?;
            if !(0.0..=1.0).contains(&alpha_cutoff) {
                return Err("alpha_cutoff must be within 0.0..=1.0".into());
            }
            let mask = SpriteMask {
                alpha_cutoff,
                channel: parse_channel(value, "channel", 0)?,
                enabled: parse_bool(value, "enabled", true)?,
                draw_sprite: parse_bool(value, "draw_sprite", false)?,
            };
            world.insert_one(id, mask).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

pub(crate) fn sprite_mask_interaction_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: SPRITE_MASK_INTERACTION_COMPONENT,
        display_name: "Sprite Mask Interaction",
        category: "Rendering",
        fields: &[
            FieldSpec {
                name: "mode",
                label: "Mask mode",
                tooltip: "Choose whether this sprite ignores masks, renders only inside a mask, or renders only outside a mask.",
                category: "Rendering",
                default_value: || json!("none"),
                step: None,
                hidden: false,
                kind: FieldKind::Enum(MASK_MODES),
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "channel",
                label: "Mask channel",
                tooltip: "Stencil mask channel bit to test against (0..=7).",
                category: "Rendering",
                default_value: || json!(0),
                step: Some(1.0),
                hidden: false,
                kind: FieldKind::Int {
                    min: Some(0),
                    max: Some(MAX_CHANNEL_I64),
                },
                ..FieldSpec::BASE
            },
        ],
        default_json: || json!({"mode": "none", "channel": 0}),
        serialize_entity: |world, id| {
            let inter = world.get::<&SpriteMaskInteraction>(id).ok()?;
            let mode = match inter.mode {
                MaskInteraction::None => "none",
                MaskInteraction::VisibleInsideMask => "visible_inside_mask",
                MaskInteraction::VisibleOutsideMask => "visible_outside_mask",
            };
            Some(json!({"mode": mode, "channel": inter.channel}))
        },
        apply_to_entity: |world, id, value| {
            let mode = match value.get("mode").and_then(Value::as_str).unwrap_or("none") {
                "none" => MaskInteraction::None,
                "visible_inside_mask" => MaskInteraction::VisibleInsideMask,
                "visible_outside_mask" => MaskInteraction::VisibleOutsideMask,
                other => return Err(format!("unknown mask mode `{other}`")),
            };
            let inter = SpriteMaskInteraction {
                mode,
                channel: parse_channel(value, "channel", 0)?,
            };
            world.insert_one(id, inter).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument, SceneEntityId};
    use engine_core::World;

    #[test]
    fn sorting_group_and_sprite_mask_components_validate_instantiate_and_round_trip() {
        let reg = ComponentRegistry::with_engine_defaults();
        for id in [
            RENDER_LAYER_COMPONENT,
            YSORT_COMPONENT,
            SORTING_GROUP_COMPONENT,
            SPRITE_MASK_COMPONENT,
            SPRITE_MASK_INTERACTION_COMPONENT,
        ] {
            assert!(reg.get(id).is_some(), "missing descriptor {id}");
        }

        // Validation rejects out-of-range channel and alpha_cutoff.
        assert!(
            reg.get(SPRITE_MASK_COMPONENT)
                .unwrap()
                .validate_object(&json!({"channel": 8}))
                .is_err()
        );
        assert!(
            reg.get(SPRITE_MASK_COMPONENT)
                .unwrap()
                .validate_object(&json!({"alpha_cutoff": 1.25}))
                .is_err()
        );
        assert!(
            reg.get(SPRITE_MASK_INTERACTION_COMPONENT)
                .unwrap()
                .validate_object(&json!({"mode": "invalid"}))
                .is_err()
        );

        let mut doc = SceneDocument::new_template("Masks", 16);
        let id = SceneEntityId(1);
        let mut rec = EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: Default::default(),
        };
        rec.components
            .insert(RENDER_LAYER_COMPONENT.into(), json!({"layer": 10}));
        rec.components.insert(
            YSORT_COMPONENT.into(),
            json!({"foot_offset_y": 12.0, "elevation": 2.0, "z_bias": -3}),
        );
        rec.components.insert(
            SORTING_GROUP_COMPONENT.into(),
            json!({"layer": 0, "order": 4, "group_id": 7, "sort_at_root": true}),
        );
        rec.components.insert(
            SPRITE_MASK_COMPONENT.into(),
            json!({"alpha_cutoff": 0.25, "channel": 2, "enabled": true, "draw_sprite": false}),
        );
        rec.components.insert(
            SPRITE_MASK_INTERACTION_COMPONENT.into(),
            json!({"mode": "visible_inside_mask", "channel": 2}),
        );
        doc.entities.insert(id, rec);

        let mut world = World::new();
        let live = doc
            .instantiate(&mut world, &reg, &PrefabRegistry::default())
            .unwrap();
        let entity = live.scene_to_ecs[&id];
        assert_eq!(*world.get::<&RenderLayer>(entity).unwrap(), RenderLayer(10));
        assert_eq!(
            *world.get::<&YSort>(entity).unwrap(),
            YSort {
                foot_offset_y: 12.0,
                elevation: 2.0,
                z_bias: -3
            }
        );
        assert_eq!(
            *world.get::<&SortingGroup>(entity).unwrap(),
            SortingGroup::shared(7, RenderLayer::ACTORS, 4)
        );
        assert_eq!(
            *world.get::<&SpriteMask>(entity).unwrap(),
            SpriteMask::new(2).with_alpha_cutoff(0.25)
        );
        assert_eq!(
            *world.get::<&SpriteMaskInteraction>(entity).unwrap(),
            SpriteMaskInteraction::visible_inside(2)
        );

        let round =
            (reg.get(SORTING_GROUP_COMPONENT).unwrap().serialize_entity)(&world, entity).unwrap();
        assert_eq!(round["group_id"], json!(7));
        let round_mask =
            (reg.get(SPRITE_MASK_COMPONENT).unwrap().serialize_entity)(&world, entity).unwrap();
        assert_eq!(round_mask["channel"], json!(2));
        let round_inter = (reg
            .get(SPRITE_MASK_INTERACTION_COMPONENT)
            .unwrap()
            .serialize_entity)(&world, entity)
        .unwrap();
        assert_eq!(round_inter["mode"], json!("visible_inside_mask"));
    }
}
