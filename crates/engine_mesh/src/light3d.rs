//! GPU-free authored lights in right-handed, Y-up metres. The complete source
//! survives kind changes. Only [`Light3d::from_authored`] constructs a runtime light.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use glam::{Quat, Vec3};
use serde::{Deserialize, Deserializer, Serialize, de};
use serde_json::{Value, json};
use thiserror::Error;

use crate::srgb_channel_to_linear;

const UNIT_SQUARED_TOLERANCE: f64 = 1e-4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", try_from = "String")]
pub enum LightKind3d {
    Directional,
    Point,
    Spot,
}

impl TryFrom<String> for LightKind3d {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "directional" => Ok(Self::Directional),
            "point" => Ok(Self::Point),
            "spot" => Ok(Self::Spot),
            _ => Err("expected directional, point or spot"),
        }
    }
}

/// Unvalidated authoring input. Check the entire value with [`Light3d::from_authored`]
/// before use, even when only one property changed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AuthoredLight3d {
    pub kind: LightKind3d,
    /// Opaque sRGB, including the explicit unit alpha channel.
    pub color: [f64; 4],
    pub intensity: f64,
    pub radius_m: f64,
    /// Local unit vector toward the directional light, or outward along a spot cone.
    pub direction: [f64; 3],
    /// Inner and outer half-angles in degrees.
    pub inner_deg: f64,
    pub outer_deg: f64,
    /// Retained for every kind. Only directional lights can cast shadows.
    pub shadows: bool,
}

impl Default for AuthoredLight3d {
    fn default() -> Self {
        Self {
            kind: LightKind3d::Directional,
            color: [1.; 4],
            intensity: 1.,
            radius_m: 4.,
            direction: [0., 1., 0.],
            inner_deg: 15.,
            outer_deg: 30.,
            shadows: true,
        }
    }
}

// Require a named object. Serde's struct visitor alone also accepts a positional array.
impl<'de> Deserialize<'de> for AuthoredLight3d {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        fn default_shadows() -> bool {
            AuthoredLight3d::default().shadows
        }

        #[derive(Deserialize)]
        #[serde(remote = "AuthoredLight3d", deny_unknown_fields)]
        struct Fields {
            kind: LightKind3d,
            color: [f64; 4],
            intensity: f64,
            radius_m: f64,
            direction: [f64; 3],
            inner_deg: f64,
            outer_deg: f64,
            #[serde(default = "default_shadows")]
            shadows: bool,
        }

        struct Object;
        impl<'de> de::Visitor<'de> for Object {
            type Value = AuthoredLight3d;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a named 3D light object")
            }

            fn visit_map<M: de::MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                Fields::deserialize(de::value::MapAccessDeserializer::new(map))
            }
        }
        deserializer.deserialize_map(Object)
    }
}

/// A scalar, indexed channel or whole-vector error. Non-finite inputs use a
/// string in `got` because JSON cannot represent them as numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Error)]
#[error("{code} at {field}: expected {expected}, got {got}. {hint}")]
pub struct Light3dError {
    pub code: &'static str,
    pub field: &'static str,
    pub index: Option<u32>,
    pub expected: String,
    pub got: Value,
    pub hint: &'static str,
}

fn narrow(field: &'static str, index: Option<u32>, value: f64) -> Result<f32, Light3dError> {
    if !value.is_finite() {
        return Err(Light3dError {
            code: "non_finite",
            field,
            index,
            expected: "a finite number".into(),
            got: value.to_string().into(),
            hint: "Supply a finite numeric value.",
        });
    }
    // Round once to the nearest renderer value. Rust rounds overflow to
    // infinity, which is rejected immediately, including on inactive fields.
    #[allow(clippy::cast_possible_truncation)]
    let rounded = value as f32;
    if !rounded.is_finite() {
        return Err(Light3dError {
            code: "f32_overflow",
            field,
            index,
            expected: "a finite f32".into(),
            got: value.into(),
            hint: "Reduce the magnitude to fit the renderer.",
        });
    }
    Ok(rounded)
}

fn bounded(
    field: &'static str,
    index: Option<u32>,
    value: f64,
    expected: &'static str,
    valid: impl FnOnce(f64, f32) -> bool,
) -> Result<f32, Light3dError> {
    let rounded = narrow(field, index, value)?;
    if !valid(value, rounded) {
        return Err(Light3dError {
            code: "out_of_range",
            field,
            index,
            expected: expected.into(),
            got: value.into(),
            hint: "Use the inclusive range before and after conversion to f32.",
        });
    }
    Ok(rounded)
}

/// Validated inputs and their renderer values. Keep the original authored
/// numbers for inspection and capture, including any inactive parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light3d {
    authored: AuthoredLight3d,
    linear_rgb: Vec3,
    intensity: f32,
    radius_m: f32,
    local_direction: Vec3,
    cone_cosines: (f32, f32),
}

impl Light3d {
    pub fn from_authored(authored: AuthoredLight3d) -> Result<Self, Light3dError> {
        let [r, g, b, alpha] = authored.color;
        let channel = |i, value| {
            bounded("color", Some(i), value, "sRGB channel in [0, 1]", |x, y| {
                (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)
            })
        };
        let rgb = [channel(0, r)?, channel(1, g)?, channel(2, b)?];
        bounded("color", Some(3), alpha, "opaque alpha exactly 1", |x, y| {
            x == 1. && y == 1.
        })?;
        let intensity = bounded(
            "intensity",
            None,
            authored.intensity,
            "at least 0",
            |x, y| x >= 0. && y >= 0.,
        )?;
        let radius_m = bounded(
            "radius_m",
            None,
            authored.radius_m,
            "at least 0.001 m",
            |x, y| x >= 0.001 && y >= 0.001,
        )?;
        let [x, y, z] = authored.direction;
        let direction = [
            narrow("direction", Some(0), x)?,
            narrow("direction", Some(1), y)?,
            narrow("direction", Some(2), z)?,
        ];
        for (stage, [x, y, z]) in [
            ("input", authored.direction),
            ("f32", direction.map(f64::from)),
        ] {
            let squared = x * x + y * y + z * z;
            if (squared - 1.).abs() > UNIT_SQUARED_TOLERANCE {
                return Err(Light3dError {
                    code: "vec3_not_unit",
                    field: "direction",
                    index: None,
                    expected: format!("squared length 1 ± 0.0001 ({stage})"),
                    got: json!(authored.direction),
                    hint: "Supply a local unit direction at both precisions.",
                });
            }
        }
        let outer = bounded(
            "outer_deg",
            None,
            authored.outer_deg,
            "half-angle in [0.01, 180] degrees",
            |x, y| (0.01..=180.).contains(&x) && (0.01..=180.).contains(&y),
        )?;
        let inner = bounded(
            "inner_deg",
            None,
            authored.inner_deg,
            "half-angle in [0, 180] degrees",
            |x, y| (0.0..=180.).contains(&x) && (0.0..=180.).contains(&y),
        )?;
        if authored.inner_deg > authored.outer_deg || inner > outer {
            return Err(Light3dError {
                code: "field_order_violation",
                field: "inner_deg",
                index: None,
                expected: format!(
                    "inner_deg ≤ outer_deg ({}) at both precisions",
                    authored.outer_deg
                ),
                got: authored.inner_deg.into(),
                hint: "Decrease the inner half-angle or increase the outer one.",
            });
        }
        // Domain and ordering checks precede this legacy conversion. Its
        // repair branches cannot turn an invalid authored light into a valid one.
        let cone_cosines =
            sanitize_spot_cone_cosines(inner, outer).ok_or_else(|| Light3dError {
                code: "non_finite",
                field: "outer_deg",
                index: None,
                expected: "finite cone cosines".into(),
                got: json!([inner, outer]),
                hint: "Use ordered finite cone half-angles in degrees.",
            })?;
        Ok(Self {
            authored,
            linear_rgb: Vec3::from_array(rgb.map(srgb_channel_to_linear)),
            intensity,
            radius_m,
            local_direction: Vec3::from_array(direction),
            cone_cosines,
        })
    }

    #[must_use]
    pub fn authored(&self) -> &AuthoredLight3d {
        &self.authored
    }

    #[must_use]
    pub fn kind(&self) -> LightKind3d {
        self.authored.kind
    }

    /// Decoded once, before multiplication by intensity.
    #[must_use]
    pub fn linear_rgb(&self) -> Vec3 {
        self.linear_rgb
    }

    #[must_use]
    pub fn intensity(&self) -> f32 {
        self.intensity
    }

    #[must_use]
    pub fn radius_m(&self) -> f32 {
        self.radius_m
    }

    /// The rounded local input before world rotation or normalization.
    #[must_use]
    pub fn local_direction(&self) -> Vec3 {
        self.local_direction
    }

    /// Apply the accepted entity rotation without translation or scale. The
    /// derived world direction is normalized, leaving the local input intact.
    pub fn world_direction(&self, rotation: Quat) -> Result<Vec3, Light3dError> {
        let values = rotation.to_array();
        for (index, value) in (0_u32..).zip(values) {
            if !value.is_finite() {
                return Err(Light3dError {
                    code: "non_finite",
                    field: "rotation_xyzw",
                    index: Some(index),
                    expected: "a finite number".into(),
                    got: value.to_string().into(),
                    hint: "Supply a finite unit rotation.",
                });
            }
        }
        let [x, y, z, w] = values.map(f64::from);
        let squared = x * x + y * y + z * z + w * w;
        if (squared - 1.).abs() > UNIT_SQUARED_TOLERANCE {
            return Err(Light3dError {
                code: "quat_not_unit",
                field: "rotation_xyzw",
                index: None,
                expected: "squared length 1 ± 0.0001".into(),
                got: json!(values),
                hint: "Use a unit [x,y,z,w] rotation.",
            });
        }
        Ok((rotation.normalize() * self.local_direction).normalize())
    }

    /// Inner and outer cosine, respectively.
    #[must_use]
    pub fn cone_cosines(&self) -> (f32, f32) {
        self.cone_cosines
    }

    #[must_use]
    pub fn casts_shadows(&self) -> bool {
        self.kind() == LightKind3d::Directional && self.authored.shadows
    }

    /// Unbanded local-light radial term before spot or intensity factors.
    /// Absent for directional lights and non-physical distances.
    #[must_use]
    pub fn radial_attenuation(&self, distance_m: f32) -> Option<f32> {
        if self.kind() == LightKind3d::Directional || !distance_m.is_finite() || distance_m < 0. {
            return None;
        }
        let radius = self.radius_m.max(0.0001);
        Some(if distance_m >= radius {
            0.
        } else {
            (1. - distance_m / radius).clamp(0., 1.)
        })
    }
}

/// Panic-free spot-cone half-angle sanitizer (`ADR-0010` `M5`):
/// - Rejects any non-finite (`NaN`, `±Inf`) `inner_deg` or `outer_deg` and any zero-volume
///   `outer_deg <= 0.0` (`None`), never invoking `f32::clamp(lo, hi)`.
/// - Clamps `outer_deg` to `(0.0, 180.0]` and `inner_deg` into `[0.0, outer_clamped]` (so inverted
///   `inner_deg > outer_deg` collapses cleanly to a crisp step cone `cos_inner == cos_outer`),
///   evaluating cosines in `f64` and guaranteeing `1.0 >= cos_inner >= cos_outer >= -1.0`.
// Cosines of finite bounded angles are in [-1, 1], rounded once for the renderer.
#[allow(clippy::cast_possible_truncation)]
#[inline]
pub fn sanitize_spot_cone_cosines(inner_deg: f32, outer_deg: f32) -> Option<(f32, f32)> {
    if !(inner_deg.is_finite() && outer_deg.is_finite() && outer_deg > 0.0) {
        return None;
    }
    let outer_clamped = if outer_deg > 180.0 { 180.0 } else { outer_deg };
    let inner_nonneg = if inner_deg < 0.0 { 0.0 } else { inner_deg };
    let inner_clamped = if inner_nonneg > outer_clamped {
        outer_clamped
    } else {
        inner_nonneg
    };
    let cos_inner = f64::from(inner_clamped).to_radians().cos() as f32;
    let cos_outer = f64::from(outer_clamped).to_radians().cos() as f32;
    if !(cos_inner.is_finite() && cos_outer.is_finite()) {
        return None;
    }
    let (ci, co) = if cos_inner < cos_outer {
        (cos_outer, cos_outer)
    } else {
        (cos_inner, cos_outer)
    };
    Some((ci, co))
}
