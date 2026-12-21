//! Editable scene and prefab descriptors for local ADR-0007 lighting.
use crate::{ComponentDescriptor, FieldKind, FieldSpec};
use engine_core::{
    Color,
    lights2d::{PointLight2d, SpotLight},
};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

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
        category: "Lighting",
        kind,
        default_value,
        step,
        hidden: false,
        ..FieldSpec::BASE
    }
}
const fn float(min: Option<f64>, max: Option<f64>) -> FieldKind {
    FieldKind::Float { min, max }
}
const COLOR: FieldSpec = field(
    "color",
    "Colour",
    "sRGB colour.",
    FieldKind::Color,
    || json!([1, 1, 1, 1]),
    None,
);
const RADIUS: FieldSpec = field(
    "radius",
    "Radius",
    "Reach in world pixels.",
    float(Some(0.), None),
    || json!(48),
    Some(1.),
);
const INTENSITY: FieldSpec = field(
    "intensity",
    "Intensity",
    "Linear light intensity.",
    float(Some(0.), None),
    || json!(1),
    Some(0.05),
);
const BANDS: FieldSpec = field(
    "bands",
    "Bands",
    "Radial brightness steps.",
    FieldKind::Int {
        min: Some(1),
        max: Some(u32::MAX as i64),
    },
    || json!(4),
    Some(1.),
);

#[derive(Deserialize, Serialize)]
#[serde(default)]
struct Lamp {
    radius: f32,
    color: [f32; 4],
    intensity: f32,
    bands: u32,
}
impl Default for Lamp {
    fn default() -> Self {
        Self {
            radius: 48.,
            color: [1.; 4],
            intensity: 1.,
            bands: 4,
        }
    }
}
impl Lamp {
    fn color(&self) -> Color {
        let [r, g, b, a] = self.color;
        Color::rgba(r, g, b, a)
    }
    fn from_light(color: Color, radius: f32, intensity: f32, bands: u32) -> Self {
        Self {
            color: color.to_array(),
            radius,
            intensity,
            bands,
        }
    }
}
#[derive(Deserialize, Serialize)]
#[serde(default)]
struct Cone {
    #[serde(flatten)]
    lamp: Lamp,
    height: f32,
    direction: Vec3,
    inner_deg: f32,
    outer_deg: f32,
}
impl Default for Cone {
    fn default() -> Self {
        Self {
            lamp: Default::default(),
            height: 0.,
            direction: Vec3::NEG_Z,
            inner_deg: 20.,
            outer_deg: 30.,
        }
    }
}
/// Decode exactly the point component a scene will instantiate, including missing-field defaults.
pub fn point_light(value: &Value) -> Result<PointLight2d, String> {
    let l: Lamp = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    Ok(PointLight2d::new(l.color(), l.radius)
        .with_intensity(l.intensity)
        .with_bands(l.bands))
}
/// Decode the scene cone and normalize its authored axis in lighting space.
pub fn spot_light(value: &Value) -> Result<SpotLight, String> {
    let c: Cone = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    let axis = c
        .direction
        .try_normalize()
        .ok_or("The cone needs a nonzero direction")?;
    if !(c.outer_deg > 0. && c.outer_deg <= 180. && c.inner_deg >= 0. && c.inner_deg <= c.outer_deg)
    {
        return Err("Cone half-angles must satisfy 0 ≤ inner ≤ outer ≤ 180 and outer > 0.".into());
    }
    Ok(SpotLight::new(c.lamp.color(), c.lamp.radius, axis)
        .with_height(c.height)
        .with_intensity(c.lamp.intensity)
        .with_bands(c.lamp.bands)
        .with_cone(c.inner_deg, c.outer_deg))
}
pub(crate) fn point_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.point_light2d",
        display_name: "Point light",
        category: "Lighting",
        fields: &[COLOR, RADIUS, INTENSITY, BANDS],
        default_json: || json!(Lamp::default()),
        serialize_entity: |w, id| {
            let l = w.get::<&PointLight2d>(id).ok()?;
            Some(json!(Lamp::from_light(
                l.color,
                l.radius,
                l.intensity,
                l.bands
            )))
        },
        apply_to_entity: |w, id, value| {
            w.insert_one(id, point_light(value)?)
                .map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}
const SPOT_FIELDS: &[FieldSpec] = &[
    COLOR,
    RADIUS,
    INTENSITY,
    BANDS,
    field(
        "direction",
        "Direction (X, Y, H)",
        "Axis in lighting space.",
        FieldKind::Json,
        || json!([0, 0, -1]),
        None,
    ),
    field(
        "height",
        "Height",
        "World pixels above the ground.",
        float(None, None),
        || json!(0),
        Some(1.),
    ),
    field(
        "inner_deg",
        "Inner angle",
        "Full-intensity half-angle in degrees.",
        float(Some(0.), Some(180.)),
        || json!(20),
        Some(1.),
    ),
    field(
        "outer_deg",
        "Outer angle",
        "Cutoff half-angle in degrees.",
        float(Some(0.), Some(180.)),
        || json!(30),
        Some(1.),
    ),
];
pub(crate) fn spot_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.spot_light2d",
        display_name: "Spot light",
        category: "Lighting",
        fields: SPOT_FIELDS,
        default_json: || json!(Cone::default()),
        serialize_entity: |w, id| {
            let l = w.get::<&SpotLight>(id).ok()?;
            Some(json!(Cone {
                lamp: Lamp::from_light(l.color, l.radius, l.intensity, l.bands),
                height: l.height,
                direction: l.direction,
                inner_deg: l.inner_deg,
                outer_deg: l.outer_deg
            }))
        },
        apply_to_entity: |w, id, value| {
            w.insert_one(id, spot_light(value)?)
                .map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}
