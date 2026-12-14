//! Shared 3D-ready `(X, Y, H)` 2D lighting/oblique world-space contract (`ADR-0008` + `ADR-0010` §2.2),
//! mirroring `engine_core::world_space` with zero `glam` or `wgpu` dependency.
//!
//! # Axes & Units
//! - **`X`** (`p[0]`): world east / screen right (`+X`), in world pixels.
//! - **`Y`** (`p[1]`): ground depth (`+Y` south / toward viewer / screen down), in world pixels.
//! - **`H`** (`p[2]`): height above ground (`+H` up), in world pixels. Never conflated with
//!   [`crate::YSort2d::elevation`] (which is a draw-order tier only).
//!
//! # Camera Contract
//! - A point `(X, Y, H)` projects onto the 2D world plane at `(X, Y - H)` ([`to_plane_2d`]).
//! - A texel drawn at plane `y_s` with height `H` has ground `Y = y_s + H` ([`ground_under_2d`]).
//! - The oblique depth key is `Y + H`; larger means nearer the viewer ([`depth_key_2d`]).

use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

/// Flat 2D z-order depth span (`engine_render::DEPTH_RANGE`).
pub const DEPTH_RANGE_2D: f32 = 65_536.0;

/// Maximum oblique world height above or below the view (`4096.0` world pixels = `16`-bit height
/// range at `1/16` px; `engine_render::OBLIQUE_HEIGHT_RANGE`).
pub const OBLIQUE_HEIGHT_RANGE_2D: f32 = 4096.0;

/// Symmetric axis-swap reflection matrix `P` (column-major `[[f32; 3]; 3]`) between left-handed
/// 2D lighting space `(X, Y, H)` and glTF 2.0 right-handed 3D Y-up space `(x_east, y_up, z_south)`:
/// `det(P) == -1`, `P⁻¹ = Pᵀ = P` (`ADR-0010` §2.2).
pub const XYH_YUP_REFLECTION_MATRIX_2D: [[f32; 3]; 3] =
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];

/// Projects a lighting-space `(X, Y, H)` point onto the 2D world plane (`+Y` down): `(X, Y - H)`.
#[inline]
#[must_use]
pub const fn to_plane_2d(p: [f32; 3]) -> [f32; 2] {
    [p[0], p[1] - p[2]]
}

/// Lifts a 2D world-plane point `(x, y)` at known height `h` into `(X, Y, H)`: `(x, y + h, h)`.
#[inline]
#[must_use]
pub const fn from_plane_2d(plane: [f32; 2], h: f32) -> [f32; 3] {
    [plane[0], plane[1] + h, h]
}

/// Ground point `(X, Y)` directly beneath a texel drawn at `plane` with height `h`: `(x, y + h)`.
#[inline]
#[must_use]
pub const fn ground_under_2d(plane: [f32; 2], h: f32) -> [f32; 2] {
    [plane[0], plane[1] + h]
}

/// Oblique depth key `Y + H` of a lighting-space point (larger = nearer the viewer).
/// Points along one camera ray `(x, y_s + t, t)` share plane position `(x, y_s)` and differ
/// strictly in `depth_key_2d`.
#[inline]
#[must_use]
pub const fn depth_key_2d(p: [f32; 3]) -> f32 {
    p[1] + p[2]
}

/// Places a 2D world-plane point `plane_px` into `(X, Y, H)` so it projects to `plane_px`
/// (`Y - H == plane_px[1]`) while sorting at exact `depth_target` (`Y + H == depth_target`)
/// (`engine_render::oblique_sync` parity).
#[inline]
#[must_use]
pub fn oblique_point_for_order_2d(plane_px: [f32; 2], depth_target: f32) -> [f32; 3] {
    let x = if plane_px[0].is_finite() {
        plane_px[0]
    } else {
        0.0
    };
    let py = if plane_px[1].is_finite() {
        f64::from(plane_px[1])
    } else {
        0.0
    };
    let dt = if depth_target.is_finite() {
        f64::from(depth_target)
    } else {
        0.0
    };
    let y = (0.5 * (dt + py)).clamp(-f64::from(f32::MAX), f64::from(f32::MAX));
    let h = (0.5 * (dt - py)).clamp(-f64::from(f32::MAX), f64::from(f32::MAX));
    #[allow(clippy::cast_possible_truncation)]
    let (yf, hf) = (y as f32, h as f32);
    [
        if x == 0.0 { 0.0 } else { x },
        if yf == 0.0 { 0.0 } else { yf },
        if hf == 0.0 { 0.0 } else { hf },
    ]
}

/// Unit vector **toward** a light at compass `azimuth_deg` (clockwise from screen-up north:
/// `0°` = north `-Y`, `90°` = east `+X`, `180°` = south `+Y`, `270°` = west `-X`) and
/// `elevation_deg` above the ground: `(sin a · cos e, -cos a · cos e, sin e)`.
#[must_use]
pub fn light_direction_2d(azimuth_deg: f32, elevation_deg: f32) -> [f32; 3] {
    if !azimuth_deg.is_finite() || !elevation_deg.is_finite() {
        return [0.0, 0.0, 1.0];
    }
    let (sa, ca) = f64::from(azimuth_deg).to_radians().sin_cos();
    let (se, ce) = f64::from(elevation_deg).to_radians().sin_cos();
    let canon = |v: f32| if v == 0.0 { 0.0 } else { v };
    #[allow(clippy::cast_possible_truncation)]
    [
        canon((sa * ce) as f32),
        canon((-ca * ce) as f32),
        canon(se as f32),
    ]
}

/// Unit vector **toward** a light whose ground shadows fall `deg_below_horizontal` clockwise below
/// the screen's `+X` axis (turning toward `+Y`) at `elevation_deg`:
/// `(-cos θ · cos e, -sin θ · cos e, sin e)` (identical to `light_direction_2d(270.0 + θ, e)`).
#[must_use]
pub fn from_shadow_screen_angle_2d(deg_below_horizontal: f32, elevation_deg: f32) -> [f32; 3] {
    if !deg_below_horizontal.is_finite() || !elevation_deg.is_finite() {
        return [0.0, 0.0, 1.0];
    }
    let (st, ct) = f64::from(deg_below_horizontal).to_radians().sin_cos();
    let (se, ce) = f64::from(elevation_deg).to_radians().sin_cos();
    let canon = |v: f32| if v == 0.0 { 0.0 } else { v };
    #[allow(clippy::cast_possible_truncation)]
    [
        canon((-ct * ce) as f32),
        canon((-st * ce) as f32),
        canon(se as f32),
    ]
}

/// Compass azimuth in degrees (`[0.0, 360.0)`) of a direction `toward_light` (inverse of
/// [`light_direction_2d`]; returns `0.0` for vertical, zero, or non-finite vectors).
#[must_use]
pub fn light_azimuth_deg_2d(toward_light: [f32; 3]) -> f32 {
    let lx = f64::from(toward_light[0]);
    let ly = f64::from(toward_light[1]);
    let lz = f64::from(toward_light[2]);
    if !(lx.is_finite() && ly.is_finite() && lz.is_finite()) {
        return 0.0;
    }
    let len = (lx * lx + ly * ly + lz * lz).sqrt();
    let horizontal = lx.hypot(ly);
    if horizontal <= f64::from(f32::EPSILON) * len {
        return 0.0;
    }
    #[allow(clippy::cast_possible_truncation)]
    let deg = lx.atan2(-ly).to_degrees().rem_euclid(360.0) as f32;
    if deg >= 360.0 { 0.0 } else { deg }
}

/// Elevation in degrees (`[-90.0, 90.0]`) of a direction `toward_light` (returns `0.0` for zero
/// or non-finite vectors).
#[must_use]
pub fn light_elevation_deg_2d(toward_light: [f32; 3]) -> f32 {
    let lx = f64::from(toward_light[0]);
    let ly = f64::from(toward_light[1]);
    let lz = f64::from(toward_light[2]);
    let len = (lx * lx + ly * ly + lz * lz).sqrt();
    if !(lx.is_finite() && ly.is_finite() && lz.is_finite()) || len == 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        (lz / len).clamp(-1.0, 1.0).asin().to_degrees() as f32
    }
}

/// Ground shadow offset per unit height `d = -(L.x, L.y) / L.z` for a light in direction
/// `toward_light`. Returns `None` when the light is at or below the horizon (`L.z <= 0.0`) or
/// non-finite.
#[must_use]
pub fn shadow_offset_per_height_2d(toward_light: [f32; 3]) -> Option<[f32; 2]> {
    let lx = f64::from(toward_light[0]);
    let ly = f64::from(toward_light[1]);
    let lz = f64::from(toward_light[2]);
    if !(lx.is_finite() && ly.is_finite() && lz.is_finite()) || lz <= 0.0 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let (dx, dy) = ((-lx / lz) as f32, (-ly / lz) as f32);
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    Some([
        if dx == 0.0 { 0.0 } else { dx },
        if dy == 0.0 { 0.0 } else { dy },
    ])
}

/// Ground point `(X + H · d.x, Y + H · d.y)` where the shadow of lighting-space point `p` lands.
#[inline]
#[must_use]
pub fn shadow_ground_point_2d(p: [f32; 3], offset_per_height: [f32; 2]) -> [f32; 2] {
    let px = if p[0].is_finite() { p[0] } else { 0.0 };
    let py = if p[1].is_finite() { p[1] } else { 0.0 };
    if !p[2].is_finite() || p[2] == 0.0 {
        return [
            if px == 0.0 { 0.0 } else { px },
            if py == 0.0 { 0.0 } else { py },
        ];
    }
    let dx = if offset_per_height[0].is_finite() {
        f64::from(offset_per_height[0])
    } else {
        0.0
    };
    let dy = if offset_per_height[1].is_finite() {
        f64::from(offset_per_height[1])
    } else {
        0.0
    };
    let gx =
        (f64::from(px) + f64::from(p[2]) * dx).clamp(-f64::from(f32::MAX), f64::from(f32::MAX));
    let gy =
        (f64::from(py) + f64::from(p[2]) * dy).clamp(-f64::from(f32::MAX), f64::from(f32::MAX));
    #[allow(clippy::cast_possible_truncation)]
    let (gxf, gyf) = (gx as f32, gy as f32);
    [
        if gxf == 0.0 { 0.0 } else { gxf },
        if gyf == 0.0 { 0.0 } else { gyf },
    ]
}

/// Reflects a left-handed 2D lighting-space `(X, Y, H)` vector into glTF 2.0 right-handed 3D
/// Y-up coordinates `(x_east, y_up, z_south)`: `(X, H, Y)` (`ADR-0010` §2.2, `det = -1`).
#[inline]
#[must_use]
pub const fn xyh_to_yup_2d(xyh: [f32; 3]) -> [f32; 3] {
    [xyh[0], xyh[2], xyh[1]]
}

/// Reflects a right-handed 3D Y-up vector `(x_east, y_up, z_south)` into left-handed 2D lighting
/// space `(X, Y, H)`: `(x, z, y)`. Bit-exact self-inverse of [`xyh_to_yup_2d`].
#[inline]
#[must_use]
pub const fn yup_to_xyh_2d(yup: [f32; 3]) -> [f32; 3] {
    [yup[0], yup[2], yup[1]]
}

/// Conjugates a rotation quaternion `[x, y, z, w]` from left-handed `(X, Y, H)` into right-handed
/// 3D Y-up across `P` (`R_yup = P * R_xyh * P`): `[-q.x, -q.z, -q.y, q.w]`.
#[inline]
#[must_use]
pub fn quat_xyh_to_yup_2d(q: [f32; 4]) -> [f32; 4] {
    let neg = |v: f32| {
        let n = -v;
        if n == 0.0 { 0.0 } else { n }
    };
    let pos = |v: f32| if v == 0.0 { 0.0 } else { v };
    [neg(q[0]), neg(q[2]), neg(q[1]), pos(q[3])]
}

/// Conjugates a rotation quaternion `[x, y, z, w]` from right-handed 3D Y-up into left-handed
/// `(X, Y, H)` across `P`. Bit-exact self-inverse of [`quat_xyh_to_yup_2d`].
#[inline]
#[must_use]
pub fn quat_yup_to_xyh_2d(q: [f32; 4]) -> [f32; 4] {
    quat_xyh_to_yup_2d(q)
}

/// Power-of-two scale bridge between 3D Y-up metres (`1.0 == 1.0 m`) and 2D `(X, Y, H)` world
/// pixels (`ADR-0010` §2.2; exact IEEE-754 binary exponent shift, zero mantissa rounding drift).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct PixelsPerMeter2d(NonZeroU32);

impl PixelsPerMeter2d {
    /// Default scale (`32` world pixels per metre).
    pub const DEFAULT: Self = match NonZeroU32::new(32) {
        Some(v) => Self(v),
        None => unreachable!(),
    };

    /// Constructs a [`PixelsPerMeter2d`] strictly when `px > 0 && px.is_power_of_two()`.
    #[inline]
    #[must_use]
    pub const fn new(px: u32) -> Option<Self> {
        if px.is_power_of_two()
            && let Some(nz) = NonZeroU32::new(px)
        {
            return Some(Self(nz));
        }
        None
    }

    /// Underlying power-of-two pixel count per metre.
    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// Scale factor `pixels / metre` as `f32` (exact power of two).
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn as_f32(self) -> f32 {
        self.0.get() as f32
    }

    /// Inverse scale factor `metres / pixel` as `f32` (exact reciprocal power of two).
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn meters_per_pixel(self) -> f32 {
        1.0 / (self.0.get() as f32)
    }

    /// Converts `(X, Y, H)` world pixels into right-handed 3D Y-up metres.
    #[inline]
    #[must_use]
    pub fn xyh_to_yup_meters(self, xyh_px: [f32; 3]) -> [f32; 3] {
        let s = self.meters_per_pixel();
        let yup = xyh_to_yup_2d(xyh_px);
        [yup[0] * s, yup[1] * s, yup[2] * s]
    }

    /// Converts right-handed 3D Y-up metres into `(X, Y, H)` world pixels.
    #[inline]
    #[must_use]
    pub fn yup_meters_to_xyh(self, yup_meters: [f32; 3]) -> [f32; 3] {
        let s = self.as_f32();
        yup_to_xyh_2d([yup_meters[0] * s, yup_meters[1] * s, yup_meters[2] * s])
    }
}

impl Default for PixelsPerMeter2d {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl From<PixelsPerMeter2d> for u32 {
    #[inline]
    fn from(ppm: PixelsPerMeter2d) -> Self {
        ppm.get()
    }
}

impl TryFrom<u32> for PixelsPerMeter2d {
    type Error = &'static str;

    fn try_from(px: u32) -> Result<Self, Self::Error> {
        Self::new(px).ok_or("PixelsPerMeter2d must be a non-zero power of two")
    }
}

/// Converts `(X, Y, H)` world pixels into 3D Y-up metres using `pixels_per_meter`.
#[inline]
#[must_use]
pub fn xyh_to_yup_meters_2d(xyh_px: [f32; 3], pixels_per_meter: PixelsPerMeter2d) -> [f32; 3] {
    pixels_per_meter.xyh_to_yup_meters(xyh_px)
}

/// Converts 3D Y-up metres back into `(X, Y, H)` world pixels using `pixels_per_meter`.
#[inline]
#[must_use]
pub fn yup_meters_to_xyh_2d(yup_meters: [f32; 3], pixels_per_meter: PixelsPerMeter2d) -> [f32; 3] {
    pixels_per_meter.yup_meters_to_xyh(yup_meters)
}

/// Unit vector **toward** a light at compass `azimuth_deg` and `elevation_deg` expressed in the
/// right-handed 3D Y-up frame (`xyh_to_yup_2d(light_direction_2d(azimuth_deg, elevation_deg))`).
#[inline]
#[must_use]
pub fn light_direction_yup_2d(azimuth_deg: f32, elevation_deg: f32) -> [f32; 3] {
    xyh_to_yup_2d(light_direction_2d(azimuth_deg, elevation_deg))
}
