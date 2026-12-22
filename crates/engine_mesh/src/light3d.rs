//! The light as a scene stores it, in right-handed, Y-up metres. It keeps every setting,
//! including those its kind leaves unused, so switching the kind back restores them. Only
//! [`Light3d::from_authored`] makes a runtime light.

use crate::authored::{
    Authored3dError, Authored3dProblem, UNIT_VEC3_TOLERANCE, not_unit, refused, scalar,
};
use crate::srgb_channel_to_linear;
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

/// What a light illuminates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightKind3d {
    /// Everything, from one direction, like the sun.
    Directional,
    /// Everything within `radius_m`.
    Point,
    /// A cone within `radius_m`.
    Spot,
}

/// The complete `engine.light3d` component. Decoding fills a missing field with its default
/// and checks only shape: [`Light3d::from_authored`] checks the values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AuthoredLight3d {
    /// What the light illuminates.
    pub kind: LightKind3d,
    /// sRGB RGBA; alpha is 1.
    pub color: [f64; 4],
    /// Linear brightness.
    pub intensity: f64,
    /// Reach of a point or spot light, metres.
    pub radius_m: f64,
    /// Local unit vector: toward a directional light, or the way a spot light shines.
    pub direction: [f64; 3],
    /// Half-angle of a spot's full-brightness cone, degrees.
    pub inner_deg: f64,
    /// Half-angle of a spot's whole cone, degrees.
    pub outer_deg: f64,
    /// Kept for every kind; only a directional light casts shadows.
    pub shadows: bool,
}

impl Default for AuthoredLight3d {
    fn default() -> Self {
        Self {
            kind: LightKind3d::Directional,
            color: [1.0; 4],
            intensity: 1.0,
            radius_m: 4.0,
            direction: [0.0, 1.0, 0.0],
            inner_deg: 15.0,
            outer_deg: 30.0,
            shadows: true,
        }
    }
}

/// A checked light: the authored settings and the renderer's values, derived once.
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
    /// Checks every setting, including those the kind leaves unused, and derives the
    /// renderer's values.
    ///
    /// # Errors
    /// The first setting refused, in declaration order, then the cone angles together.
    pub fn from_authored(authored: AuthoredLight3d) -> Result<Self, Authored3dError> {
        let [r, g, b, alpha] = authored.color;
        let channel = |i, value| scalar("color", Some(i), value, Some(0.0), Some(1.0));
        let rgb = [channel(0, r)?, channel(1, g)?, channel(2, b)?];
        channel(3, alpha)?;
        if alpha < 1.0 {
            return Err(refused("color", Some(3), Authored3dProblem::AlphaNotOpaque));
        }
        let intensity = scalar("intensity", None, authored.intensity, Some(0.0), None)?;
        let radius_m = scalar("radius_m", None, authored.radius_m, Some(0.001), None)?;
        let [x, y, z] = authored.direction;
        let axis = |i, value| scalar("direction", Some(i), value, None, None);
        let direction = [axis(0, x)?, axis(1, y)?, axis(2, z)?];
        for (vector, after_f32) in [
            (authored.direction, false),
            (direction.map(f64::from), true),
        ] {
            if let Some(squared_norm) = not_unit(vector) {
                return Err(refused(
                    "direction",
                    None,
                    Authored3dProblem::NotUnit {
                        squared_norm,
                        tolerance: UNIT_VEC3_TOLERANCE,
                        after_f32,
                    },
                ));
            }
        }
        let inner = scalar(
            "inner_deg",
            None,
            authored.inner_deg,
            Some(0.0),
            Some(180.0),
        )?;
        let outer = scalar(
            "outer_deg",
            None,
            authored.outer_deg,
            Some(0.01),
            Some(180.0),
        )?;
        // Rounding keeps order, so the rounded angles cannot be reversed either.
        if authored.inner_deg > authored.outer_deg {
            return Err(refused(
                "outer_deg",
                None,
                Authored3dProblem::OrderViolation {
                    other: "inner_deg",
                    at_least: authored.inner_deg,
                    after_f32: false,
                },
            ));
        }
        // The checks above come first, so this can repair nothing silently.
        let cone_cosines = sanitize_spot_cone_cosines(inner, outer)
            .ok_or_else(|| refused("outer_deg", None, Authored3dProblem::NonFinite))?;
        Ok(Self {
            authored,
            linear_rgb: Vec3::from_array(rgb.map(srgb_channel_to_linear)),
            intensity,
            radius_m,
            local_direction: Vec3::from_array(direction),
            cone_cosines,
        })
    }

    /// The settings as authored.
    #[must_use]
    pub fn authored(&self) -> &AuthoredLight3d {
        &self.authored
    }

    /// What the light illuminates.
    #[must_use]
    pub fn kind(&self) -> LightKind3d {
        self.authored.kind
    }

    /// The colour in linear RGB, before `intensity`.
    #[must_use]
    pub fn linear_rgb(&self) -> Vec3 {
        self.linear_rgb
    }

    /// Linear brightness.
    #[must_use]
    pub fn intensity(&self) -> f32 {
        self.intensity
    }

    /// Reach of a point or spot light, metres.
    #[must_use]
    pub fn radius_m(&self) -> f32 {
        self.radius_m
    }

    /// The authored direction, rounded, before the entity's rotation.
    #[must_use]
    pub fn local_direction(&self) -> Vec3 {
        self.local_direction
    }

    /// Cosines of the inner and outer half-angles.
    #[must_use]
    pub fn cone_cosines(&self) -> (f32, f32) {
        self.cone_cosines
    }

    /// Whether the light casts shadows: only a directional one can.
    #[must_use]
    pub fn casts_shadows(&self) -> bool {
        self.kind() == LightKind3d::Directional && self.authored.shadows
    }

    /// Apply the accepted entity rotation without translation or scale. The
    /// derived world direction is normalized, leaving the local input intact.
    ///
    /// # Errors
    /// Refuses a non-finite or non-unit quaternion.
    pub fn world_direction(&self, rotation: Quat) -> Result<Vec3, Authored3dError> {
        let values = rotation.to_array();
        for (index, value) in (0_u32..).zip(values) {
            if !value.is_finite() {
                return Err(refused(
                    "rotation_xyzw",
                    Some(index),
                    Authored3dProblem::NonFinite,
                ));
            }
        }
        let [x, y, z, w] = values.map(f64::from);
        let squared = (x * x + y * y) + (z * z + w * w);
        if (squared - 1.0).abs() > UNIT_VEC3_TOLERANCE {
            return Err(refused(
                "rotation_xyzw",
                None,
                Authored3dProblem::NotUnit {
                    squared_norm: squared,
                    tolerance: UNIT_VEC3_TOLERANCE,
                    after_f32: false,
                },
            ));
        }
        Ok((rotation.normalize() * self.local_direction).normalize())
    }

    /// Unbanded local-light radial term before spot or intensity factors.
    /// Absent for directional lights and non-physical distances.
    #[must_use]
    pub fn radial_attenuation(&self, distance_m: f32) -> Option<f32> {
        if self.kind() == LightKind3d::Directional || !distance_m.is_finite() || distance_m < 0.0 {
            return None;
        }
        let radius = self.radius_m.max(0.0001);
        Some(if distance_m >= radius {
            0.0
        } else {
            (1.0 - distance_m / radius).clamp(0.0, 1.0)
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
