//! Map pixels stay in a logical XY plane for gameplay and storage. At extraction,
//! project the ground basis once, keep upright art anchored to it and apply any
//! camera shake in view pixels. Height above ground always points up the screen.

use glam::{DVec2, Mat2, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// The two projections of a 2D map.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub enum GridProjection {
    #[default]
    #[serde(rename = "orthogonal")]
    Orthogonal,
    #[serde(rename = "isometric_2_to_1")]
    Isometric2to1,
}

// Derived externally tagged unit variants would also admit {"orthogonal":null}.
impl TryFrom<String> for GridProjection {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "orthogonal" => Ok(Self::Orthogonal),
            "isometric_2_to_1" => Ok(Self::Isometric2to1),
            _ => Err("expected orthogonal or isometric_2_to_1"),
        }
    }
}

impl GridProjection {
    /// Follow a camera target in one coordinate space. Preserve each stationary
    /// axis exactly. The two products in a lerp can otherwise move a still
    /// camera by an f32 step at a pixel boundary as frame time changes.
    pub fn follow_center(from: Vec2, target: Vec2, alpha: f32) -> Vec2 {
        Vec2::select(from.cmpeq(target), target, from.lerp(target, alpha))
    }

    /// Columns are the projected steps along logical X and Y, independent of tile size.
    #[must_use]
    pub const fn matrix(self) -> Mat2 {
        match self {
            Self::Orthogonal => Mat2::IDENTITY,
            Self::Isometric2to1 => Mat2::from_cols(Vec2::new(0.5, 0.25), Vec2::new(-0.5, 0.25)),
        }
    }

    /// Project a logical point or displacement in map pixels.
    #[must_use]
    pub fn to_view(self, logical: Vec2) -> Vec2 {
        match self {
            Self::Orthogonal => logical,
            Self::Isometric2to1 => self.matrix() * logical,
        }
    }

    /// Inverse for trusted, in-range view pixels. Check external inputs with
    /// [`Self::logical_center`] before using them to move a camera or edit a map.
    #[must_use]
    pub fn to_logical(self, view: Vec2) -> Vec2 {
        match self {
            Self::Orthogonal => view,
            Self::Isometric2to1 => self.matrix().inverse() * view,
        }
    }

    /// The vertical component here is height, never the Transform depth key.
    #[must_use]
    pub fn to_plane(self, xyh: Vec3) -> Vec2 {
        crate::world_space::to_plane(self.to_view(xyh.truncate()).extend(xyh.z))
    }

    /// Convert a user-facing direction to logical movement once, before collision.
    /// Preserve analog magnitude and cap diagonal keyboard input to a unit vector.
    #[must_use]
    pub fn logical_direction(self, input: Vec2) -> Vec2 {
        match self {
            Self::Orthogonal => input,
            Self::Isometric2to1 => {
                self.to_logical(input).normalize_or_zero() * input.length().min(1.0)
            }
        }
    }

    /// Project all four corners, including the two off-diagonal extrema.
    #[must_use]
    pub fn project_bounds(self, min: Vec2, max: Vec2) -> (Vec2, Vec2) {
        bounds(min, max, |point| self.to_view(point))
    }

    /// The conservative logical AABB of a projected camera rectangle.
    #[must_use]
    pub fn logical_bounds(self, min: Vec2, max: Vec2) -> (Vec2, Vec2) {
        bounds(min, max, |point| self.to_logical(point))
    }

    /// Widen before transforming near the f32 limit. Refuse an out-of-range inverse.
    pub fn logical_center(self, center_world: Vec2) -> Result<Vec2, ViewError> {
        checked_center(self.matrix().inverse().as_dmat2() * center_world.as_dvec2())
    }

    pub fn project(self, logical: Vec2) -> Result<Vec2, ViewError> {
        checked_center(self.matrix().as_dmat2() * logical.as_dvec2())
    }
}

fn bounds(min: Vec2, max: Vec2, project: impl Fn(Vec2) -> Vec2) -> (Vec2, Vec2) {
    let a = project(min);
    let b = project(max);
    let c = project(Vec2::new(min.x, max.y));
    let d = project(Vec2::new(max.x, min.y));
    (a.min(b).min(c).min(d), a.max(b).max(c).max(d))
}

#[derive(Debug, thiserror::Error, Serialize)]
#[error("{code} at {path}. Expected {expected}, got {got}. {hint}")]
pub struct ViewError {
    pub code: &'static str,
    pub path: &'static str,
    pub expected: String,
    pub got: String,
    pub hint: &'static str,
}

fn checked_center(center: DVec2) -> Result<Vec2, ViewError> {
    if !center.is_finite() || center.abs().max_element() > f64::from(f32::MAX) {
        return Err(ViewError {
            code: "invalid_view_center",
            path: "center",
            expected: "two finite coordinates in the f32 range".into(),
            got: center.to_string(),
            hint: "Move the center within the representable range.",
        });
    }
    Ok(center.as_vec2())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follow_does_not_nudge_a_stationary_axis() {
        let start = Vec2::new(96., -96.);
        for i in 0..=1000_u16 {
            let alpha = f32::from(i) / 1000.;
            for target in [start, Vec2::new(96., 80.), Vec2::new(-40., -96.)] {
                let p = GridProjection::follow_center(start, target, alpha);
                let moving = start.lerp(target, alpha);
                for axis in 0..2 {
                    let expected = if start[axis] == target[axis] {
                        target[axis]
                    } else {
                        moving[axis]
                    };
                    assert_eq!(p[axis].to_bits(), expected.to_bits());
                }
            }
        }
    }
    use GridProjection::{Isometric2to1 as ISO, Orthogonal as FLAT};

    #[test]
    fn projection_round_trips_both_sides_of_the_origin_and_keeps_height_vertical() {
        for basis in [ISO, FLAT] {
            for x in [-8_000_000.0, -32.25, 0.0, 0.25, 888.0] {
                for y in [-1024.0, -1.0, 0.0, 0.5, 10_000.0] {
                    let p = Vec2::new(x, y);
                    let q = basis.project(p).unwrap();
                    assert_eq!(q, basis.matrix() * p);
                    assert_eq!(basis.to_view(p), q);
                    assert_eq!(basis.to_logical(q), p);
                    assert_eq!(basis.logical_center(q).unwrap(), p);
                    assert_eq!(basis.to_plane(p.extend(5.0)), q - 5.0 * Vec2::Y);
                }
            }
            assert!(basis.project(Vec2::NAN).is_err());
            assert!(basis.logical_center(Vec2::INFINITY).is_err());
        }
        let large = Vec2::new(f32::MAX, -f32::MAX);
        assert_eq!(ISO.project(large).unwrap(), Vec2::new(f32::MAX, 0.0));
        assert_eq!(
            ISO.logical_center(Vec2::splat(f32::MAX)).unwrap_err().code,
            "invalid_view_center"
        );
    }

    #[test]
    fn bounds_include_mixed_corners_in_each_direction() {
        let view = ISO.project_bounds(Vec2::new(-8., 0.), Vec2::new(24., 32.));
        assert_eq!(view, (Vec2::new(-20., -2.), Vec2::new(12., 14.)));
        let logical = ISO.logical_bounds(Vec2::new(-160., -90.), Vec2::new(160., 90.));
        assert_eq!(logical, (Vec2::splat(-340.), Vec2::splat(340.)));
    }

    #[test]
    fn input_keeps_screen_direction_and_analog_strength() {
        assert_eq!(ISO.logical_direction(Vec2::ZERO), Vec2::ZERO);
        for input in [Vec2::X, Vec2::NEG_Y, Vec2::ONE, Vec2::new(-0.25, 0.5)] {
            let logical = ISO.logical_direction(input);
            assert!((logical.length() - input.length().min(1.0)).abs() < 1e-6);
            assert!(
                ISO.to_view(logical)
                    .normalize()
                    .abs_diff_eq(input.normalize(), 1e-6)
            );
            assert_eq!(FLAT.logical_direction(input), input);
        }
    }

    #[test]
    fn particle_ground_moves_with_the_map_and_height_stays_screen_vertical() {
        let cfg = crate::ParticleEmitterConfig2d {
            initial_burst: 1,
            interval_ticks: 0,
            position_spread: [0.0; 2],
            height_offset: 9.0,
            ..Default::default()
        };
        let origin = Vec2::new(64.0, 32.0);
        let flat = cfg.sample_preview_particles(origin, 0.0, 1);
        let iso = cfg.sample_projected_particles(origin, 0.0, 1, ISO);
        assert_eq!(flat[0].center_plane, Vec2::new(64., 23.));
        assert_eq!(iso[0].center_plane, Vec2::new(16., 15.));
        assert_eq!(flat[0].color, iso[0].color);
    }
}
