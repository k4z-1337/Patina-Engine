//! Shared 2D `(X, Y, H)` world-pixel <-> 3D glTF `Y`-up metre coordinate, rotation, light, and
//! oblique camera bridge (`ADR-0008` + `ADR-0010` §2.2).
//!
//! # Coordinate Contract
//! - **2D `(X, Y, H)` world pixels (left-handed):** `+X` east (screen right), `+Y` south (ground
//!   depth toward viewer / screen down), `+H` height above ground (up).
//! - **3D `(x, y, z)` metres (right-handed glTF 2.0 `Y`-up):** `+x` east (`X / ppm`), `+y` up
//!   (`H / ppm`), `+z` south (`Y / ppm`), related by the symmetric reflection
//!   `P = [[1, 0, 0], [0, 0, 1], [0, 1, 0]]` (`det(P) = -1`, `P⁻¹ = Pᵀ = P`) scaled by
//!   `1 / ppm`.
//! - All world-position conversions run in `f64` so `+100 km` (`3_200_000.0 px` at `32 ppm`)
//!   round-trips and projects with zero single-precision drift.

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::camera3d::{
    Camera3d, DirectionalLight3d, OBLIQUE_HEIGHT_RANGE_3D, PointLight3d, ProjectionMode3d,
};
use crate::capture3d::PinSample3d;
use crate::selection3d::GpuObjectPick3d;

/// `ADR-0010` Route A1 + `ADR-0011` `S4` bridge converting a 3D [`PinSample3d`] into
/// `+100 km`-exact `f64` 2.5D `(plane_px, world_xyh_px)` world-pixel coordinates for unified
/// 2D + 3D shared-depth pin resolution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HybridPin2p5d {
    /// Sampled viewport pixel `[x, y]` (`(0, 0)` = top-left).
    pub pixel_px: [u32; 2],
    /// `true` when 3D geometry wrote depth at `[x, y]`.
    pub hit_geometry: bool,
    /// Decoded 3D object, instanced-batch instance, or destruction debris chunk at `[x, y]`.
    pub picked_object: Option<GpuObjectPick3d>,
    /// WebGPU `[0.0, 1.0]` NDC depth (`1.0` on sky/background).
    pub ndc_depth: f64,
    /// `+100 km`-exact `f64` 3D right-handed `Y`-up world position `[x_m, y_m, z_m]`.
    pub world_yup_m: [f64; 3],
    /// `+100 km`-exact `f64` 2.5D left-handed `(X, Y, H)` world-pixel position.
    pub world_xyh_px: [f64; 3],
    /// `+100 km`-exact `f64` projected 2D oblique plane pixel `[X, Y - H]`.
    pub plane_px: [f64; 2],
}

/// Symmetric axis-swap reflection matrix `P` (column-major `[[f32; 3]; 3]`) between 2D `(X, Y, H)`
/// and 3D right-handed `Y`-up `(x_east, y_up, z_south)`: `det(P) == -1`, `P⁻¹ = Pᵀ = P`.
pub const XYH_YUP_REFLECTION_MATRIX_3D: [[f32; 3]; 3] =
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];

#[inline]
fn canon_f64(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canon_f32(v: f32) -> f32 {
    if !v.is_finite() || v == 0.0 { 0.0 } else { v }
}

/// Strictly positive world-pixels-per-metre scale factor bridging 2D `(X, Y, H)` pixel space and
/// 3D `Y`-up metre space (`32.0 px/m` default per `ADR-0010` §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PixelsPerMeter3d(f64);

impl Default for PixelsPerMeter3d {
    fn default() -> Self {
        Self::DEFAULT_32
    }
}

impl PixelsPerMeter3d {
    /// Standard `32.0` world pixels per 3D metre (`1` tile = `32 px` = `1.0 m`).
    pub const DEFAULT_32: Self = Self(32.0);

    /// Validates a finite, strictly positive `ppm > 0.0` scale factor.
    #[must_use]
    pub fn new(ppm: f64) -> Option<Self> {
        (ppm.is_finite() && ppm > 0.0).then_some(Self(ppm))
    }

    /// Underlying `f64` pixels-per-metre scale factor (`> 0.0`).
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// Converts a `f64` 2D `(X, Y, H)` world-pixel position into 3D right-handed `Y`-up metres
    /// `[X / ppm, H / ppm, Y / ppm]`.
    #[inline]
    #[must_use]
    pub fn xyh_px_to_yup_meters(self, xyh_px: [f64; 3]) -> [f64; 3] {
        let inv = 1.0 / self.0;
        [
            canon_f64(xyh_px[0] * inv),
            canon_f64(xyh_px[2] * inv),
            canon_f64(xyh_px[1] * inv),
        ]
    }

    /// Converts a `f64` 3D right-handed `Y`-up metre position `[x_east, y_up, z_south]` back into
    /// 2D `(X, Y, H)` world pixels `[x * ppm, z * ppm, y * ppm]`.
    #[inline]
    #[must_use]
    pub fn yup_meters_to_xyh_px(self, yup_m: [f64; 3]) -> [f64; 3] {
        let s = self.0;
        [
            canon_f64(yup_m[0] * s),
            canon_f64(yup_m[2] * s),
            canon_f64(yup_m[1] * s),
        ]
    }

    /// Converts a 2D `(X, Y, H)` local point light (position and falloff radius in world pixels)
    /// into a camera-relative `f64` [`PointLight3d`] in 3D `Y`-up metres.
    #[must_use]
    pub fn point_light_from_xyh_px(
        self,
        pos_xyh_px: [f64; 3],
        radius_px: f32,
        color: [f32; 3],
        intensity: f32,
        casts_shadow: bool,
    ) -> PointLight3d {
        let r_px = if radius_px.is_finite() && radius_px > 0.0 {
            f64::from(radius_px)
        } else {
            self.0
        };
        #[allow(clippy::cast_possible_truncation)]
        let radius_m = ((r_px / self.0) as f32).clamp(0.05, 1.0e6);
        PointLight3d {
            position_world: self.xyh_px_to_yup_meters(pos_xyh_px),
            color: color.map(|c| canon_f32(c).max(0.0)),
            intensity: canon_f32(intensity).max(0.0),
            radius: radius_m,
            casts_shadow,
            ..PointLight3d::default()
        }
    }

    /// Builds an exact `+100 km`-safe `f64` [`Camera3d`] + [`ProjectionMode3d::Oblique2p5d`] pair
    /// aligned with a 2D view centred on `center_xy_px` at ground elevation `ground_h_px`,
    /// viewport height `viewport_h_px`, and `zoom` (`> 0.0`).
    ///
    /// One metre (`ppm` pixels) of `+y_up` (`+H`) projects upward on screen by the exact same
    /// pixel distance that one metre of `+z_south` (`+Y`) projects downward on screen.
    #[must_use]
    pub fn oblique_camera_from_2d_view(
        self,
        center_xy_px: [f64; 2],
        ground_h_px: f64,
        viewport_h_px: u32,
        zoom: f32,
    ) -> (Camera3d, ProjectionMode3d) {
        let z = if zoom.is_finite() && zoom > 0.0 {
            f64::from(zoom).clamp(1.0e-3, 1.0e4)
        } else {
            1.0
        };
        let target_world =
            self.xyh_px_to_yup_meters([center_xy_px[0], center_xy_px[1], ground_h_px]);
        let vh_m = (f64::from(viewport_h_px.max(1)) / (z * self.0)).clamp(0.05, 1.0e6);
        let h_range_m = (f64::from(OBLIQUE_HEIGHT_RANGE_3D) / self.0).clamp(1.0, 1.0e6);
        // Place camera eye south (+Z) and above (+Y) `target_world` by a clean finite offset so
        // `oblique_ground_frame()` establishes `f_north = -Z`, `r_east = +X`, `s_south = +Z`
        // with zero `f64` cancellation at +100 km+.
        let eye_offset_m = (vh_m * 2.0).clamp(16.0, 4096.0);
        let position_world = [
            target_world[0],
            target_world[1] + eye_offset_m,
            target_world[2] + eye_offset_m,
        ];
        #[allow(clippy::cast_possible_truncation)]
        let (vertical_size, height_range_meters, far_m) = (
            vh_m as f32,
            h_range_m as f32,
            (h_range_m * 4.0 + vh_m * 2.0).clamp(64.0, 1.0e7) as f32,
        );
        let camera = Camera3d {
            position_world,
            target_world,
            up: Vec3::Y.to_array(),
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.1,
            far: far_m,
        };
        let proj = ProjectionMode3d::Oblique2p5d {
            vertical_size,
            height_range_meters,
        };
        (camera, proj)
    }

    /// Builds an exact `+100 km`-safe [`Camera3d`] + [`ProjectionMode3d::Oblique2p5d`] pair aligned
    /// texel-for-texel and Z-for-Z with the oblique 2D `SceneTarget` grid of the removed lean 2D
    /// renderer's `Lit2dPass`
    /// (`target_size_texels = [W*D + 2, H*D + 2]`, `target_origin_texels`, `art_zoom`, `density`)
    /// for `ADR-0010` §4.1.1 Route A1 (`Opaque3dRoute2d::ObliqueSharedDepth`).
    #[must_use]
    pub fn oblique_camera_for_scene_target_2d(
        self,
        target_size_texels: [u32; 2],
        target_origin_texels: [i64; 2],
        art_zoom: u32,
        density: u32,
    ) -> (Camera3d, ProjectionMode3d) {
        let target_w = target_size_texels[0].max(1);
        let target_h = target_size_texels[1].max(1);
        let scene_zoom_u64 = u64::from(art_zoom.max(1)).saturating_mul(u64::from(density.max(1)));
        let scene_zoom_i64 = i64::try_from(scene_zoom_u64).unwrap_or(i64::MAX).max(1);
        #[allow(clippy::cast_precision_loss)]
        let scene_zoom_f64 = (scene_zoom_u64.max(1)) as f64;

        let w0_x = target_origin_texels[0].div_euclid(scene_zoom_i64);
        let w0_y = target_origin_texels[1].div_euclid(scene_zoom_i64);
        let rem_x = target_origin_texels[0].rem_euclid(scene_zoom_i64);
        let rem_y = target_origin_texels[1].rem_euclid(scene_zoom_i64);
        #[allow(clippy::cast_precision_loss)]
        let center_x_px =
            (w0_x as f64) + ((rem_x as f64) + 0.5 * f64::from(target_w)) / scene_zoom_f64;
        #[allow(clippy::cast_precision_loss)]
        let center_y_px =
            (w0_y as f64) + ((rem_y as f64) + 0.5 * f64::from(target_h)) / scene_zoom_f64;

        let target_world = self.xyh_px_to_yup_meters([center_x_px, center_y_px, 0.0]);
        let vh_m = (f64::from(target_h) / (scene_zoom_f64 * self.0)).clamp(0.05, 1.0e6);
        let h_range_m = (f64::from(OBLIQUE_HEIGHT_RANGE_3D) / self.0).clamp(1.0, 1.0e6);
        // Small exact power-of-two camera eye offset (`4.0 m`) minimizes `f32` ULP magnitude on
        // `rel_pos = p_world - position_world` while keeping `rel_target = [0, -4, -4]` exact in `f32`.
        let eye_offset_m = 4.0_f64;
        let position_world = [
            target_world[0],
            target_world[1] + eye_offset_m,
            target_world[2] + eye_offset_m,
        ];
        #[allow(clippy::cast_possible_truncation)]
        let (vertical_size, height_range_meters, far_m) = (
            vh_m as f32,
            h_range_m as f32,
            (h_range_m * 4.0 + vh_m * 2.0).clamp(64.0, 1.0e7) as f32,
        );
        let camera = Camera3d {
            position_world,
            target_world,
            up: Vec3::Y.to_array(),
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.1,
            far: far_m,
        };
        let proj = ProjectionMode3d::Oblique2p5d {
            vertical_size,
            height_range_meters,
        };
        (camera, proj)
    }

    /// Evaluates the exact WebGPU `[0, 1]` `(Y + H)` oblique NDC depth matching
    /// the removed lean 2D renderer's `Lit2dPass` (`@builtin(frag_depth)` and
    /// `ObliqueMeshCameraUniform2d`) on a
    /// `SceneTarget` of `target_size_texels` at `target_origin_texels`, `art_zoom`, and `density`.
    #[must_use]
    pub fn oblique_depth_ndc_for_xyh_px(
        self,
        xyh_px: [f64; 3],
        target_size_texels: [u32; 2],
        target_origin_texels: [i64; 2],
        art_zoom: u32,
        density: u32,
    ) -> f32 {
        let _ = self;
        let target_h = target_size_texels[1].max(1);
        let scene_zoom_u64 = u64::from(art_zoom.max(1)).saturating_mul(u64::from(density.max(1)));
        let scene_zoom_i64 = i64::try_from(scene_zoom_u64).unwrap_or(i64::MAX).max(1);
        #[allow(clippy::cast_precision_loss)]
        let scene_zoom_f64 = (scene_zoom_u64.max(1)) as f64;

        let w0_y = target_origin_texels[1].div_euclid(scene_zoom_i64);
        let rem_y = target_origin_texels[1].rem_euclid(scene_zoom_i64);
        #[allow(clippy::cast_precision_loss)]
        let top_rel = (rem_y as f64) / scene_zoom_f64;
        let view_h_world = f64::from(target_h) / scene_zoom_f64;
        let reach = 2.0 * f64::from(OBLIQUE_HEIGHT_RANGE_3D);
        let near_rel = top_rel + view_h_world + reach;
        let span = view_h_world + 2.0 * reach;
        #[allow(clippy::cast_precision_loss)]
        let y_rel = xyh_px[1] - (w0_y as f64);
        let h_px = xyh_px[2];
        #[allow(clippy::cast_possible_truncation)]
        let z = ((near_rel - (y_rel + h_px)) / span) as f32;
        canon_f32(z.clamp(0.0, 1.0))
    }

    /// Converts a 3D [`PinSample3d`] (`ADR-0011` §3.4 `S4`) into `+100 km`-exact `f64` 2.5D
    /// `(plane_px, world_xyh_px)` world-pixel coordinates (`plane_px = [X, Y - H]`) so hybrid
    /// `ADR-0010` Route A1 2D + 3D views share one exact pin coordinate space.
    #[must_use]
    pub fn pin_sample_to_2p5d_px(self, sample: &PinSample3d) -> HybridPin2p5d {
        let world_yup_m = sample.world_pos_m.map(canon_f64);
        let world_xyh_px = self.yup_meters_to_xyh_px(world_yup_m);
        let plane_px = [
            canon_f64(world_xyh_px[0]),
            canon_f64(world_xyh_px[1] - world_xyh_px[2]),
        ];
        HybridPin2p5d {
            pixel_px: sample.pixel_px,
            hit_geometry: sample.hit_geometry,
            picked_object: sample.picked_object,
            ndc_depth: canon_f64(sample.ndc_depth),
            world_yup_m,
            world_xyh_px,
            plane_px,
        }
    }
}

/// Conjugates a unit quaternion `[qx, qy, qz, qw]` (`xyz` vector, `w` scalar) from left-handed 2D
/// `(X, Y, H)` basis into right-handed 3D `Y`-up `(x_east, y_up, z_south)` basis (`R_yup = P R_xyh P`
/// => `[-qx, -qz, -qy, qw]`, normalized in `f64`).
#[must_use]
pub fn quat_xyh_to_yup(q_xyh: [f32; 4]) -> [f32; 4] {
    if !q_xyh.iter().all(|v| v.is_finite()) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let rx = -f64::from(q_xyh[0]);
    let ry = -f64::from(q_xyh[2]);
    let rz = -f64::from(q_xyh[1]);
    let rw = f64::from(q_xyh[3]);
    let max_abs = rx.abs().max(ry.abs()).max(rz.abs()).max(rw.abs());
    if max_abs <= 0.0 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let (sx, sy, sz, sw) = (rx / max_abs, ry / max_abs, rz / max_abs, rw / max_abs);
    let len = (sx * sx + sy * sy + sz * sz + sw * sw).sqrt();
    if !len.is_finite() || len <= 1.0e-12 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    #[allow(clippy::cast_possible_truncation)]
    [
        canon_f32((sx / len) as f32),
        canon_f32((sy / len) as f32),
        canon_f32((sz / len) as f32),
        canon_f32((sw / len) as f32),
    ]
}

/// Conjugates a unit quaternion `[qx, qy, qz, qw]` from right-handed 3D `Y`-up basis back into
/// left-handed 2D `(X, Y, H)` basis (exact self-inverse involution of [`quat_xyh_to_yup`]).
#[inline]
#[must_use]
pub fn quat_yup_to_xyh(q_yup: [f32; 4]) -> [f32; 4] {
    quat_xyh_to_yup(q_yup)
}

/// Builds a 3D [`DirectionalLight3d`] from 2D compass `azimuth_deg` (`0°` = north `-Z`,
/// `90°` = east `+X`, `180°` = south `+Z`, `270°` = west `-X`) and `elevation_deg` above ground,
/// matching the removed lean 2D renderer's `light_direction_2d` reflected into `Y`-up `[sin a·cos e, sin e, -cos a·cos e]`
/// so 2D sprites and 3D meshes cast ground shadows along the identical screen vector.
#[must_use]
pub fn directional_light_from_2d_az_el(
    azimuth_deg: f32,
    elevation_deg: f32,
    color: [f32; 3],
    intensity: f32,
    shadow_focus_world: [f64; 3],
) -> DirectionalLight3d {
    let dir = if azimuth_deg.is_finite() && elevation_deg.is_finite() {
        let (sa, ca) = f64::from(azimuth_deg).to_radians().sin_cos();
        let (se, ce) = f64::from(elevation_deg).to_radians().sin_cos();
        #[allow(clippy::cast_possible_truncation)]
        [
            canon_f32((sa * ce) as f32),
            canon_f32(se as f32),
            canon_f32((-ca * ce) as f32),
        ]
    } else {
        [0.0, 1.0, 0.0]
    };
    DirectionalLight3d {
        direction_to_light: dir,
        color: color.map(|c| canon_f32(c).max(0.0)),
        intensity: canon_f32(intensity).max(0.0),
        shadow_focus_world: shadow_focus_world.map(canon_f64),
        ..DirectionalLight3d::default()
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat3, Quat, Vec3, Vec4};

    use super::*;

    #[test]
    fn pixels_per_meter_roundtrips_at_100km_and_rejects_invalid_scales() {
        assert!(PixelsPerMeter3d::new(0.0).is_none());
        assert!(PixelsPerMeter3d::new(-32.0).is_none());
        assert!(PixelsPerMeter3d::new(f64::NAN).is_none());
        assert!(PixelsPerMeter3d::new(f64::INFINITY).is_none());

        let ppm = PixelsPerMeter3d::DEFAULT_32;
        assert_eq!(ppm.get(), 32.0);
        // +100 km east & south (`3_200_000.0 px` at `32 ppm`), `+64 px` (`2.0 m`) height.
        let xyh_px = [3_200_000.25, -3_200_000.5, 64.0];
        let yup_m = ppm.xyh_px_to_yup_meters(xyh_px);
        assert_eq!(yup_m, [100_000.007_812_5, 2.0, -100_000.015_625]);
        assert_eq!(ppm.yup_meters_to_xyh_px(yup_m), xyh_px);
    }

    #[test]
    fn quat_reflection_satisfies_exact_p_r_p_conjugation_and_involution() {
        let p = Mat3::from_cols_array_2d(&XYH_YUP_REFLECTION_MATRIX_3D);
        assert!((p.determinant() - (-1.0)).abs() < 1e-6);

        let q_xyh = Quat::from_axis_angle(Vec3::new(0.37, -0.81, 0.45).normalize(), 1.13);
        let q_yup_arr = quat_xyh_to_yup(q_xyh.to_array());
        let q_yup = Quat::from_array(q_yup_arr);

        let r_xyh = Mat3::from_quat(q_xyh);
        let r_yup = Mat3::from_quat(q_yup);
        let expected = p * r_xyh * p;
        for col in 0..3 {
            let diff = (r_yup.col(col) - expected.col(col)).length();
            assert!(diff < 1e-5, "col {col} mismatch: {diff}");
        }
        let roundtrip = Quat::from_array(quat_yup_to_xyh(q_yup_arr));
        assert!((roundtrip - q_xyh).length() < 1e-5);
    }

    #[test]
    fn directional_light_and_oblique_camera_align_screen_vectors_at_100km() {
        let ppm = PixelsPerMeter3d::DEFAULT_32;
        // Light in south-west (`azimuth = 225°`, `elevation = 45°`):
        // toward_light has -X (west), +Z (south), +Y (up), so ground shadow falls +X (east) and -Z (north / screen up).
        let sun = directional_light_from_2d_az_el(225.0, 45.0, [1.0, 0.95, 0.85], 2.2, [0.0; 3]);
        let d = sun.normalized_direction();
        assert!(d.x < -0.49 && d.y > 0.70 && d.z > 0.49, "dir={d:?}");

        // Compare oblique projection at origin vs +100 km (`3_200_000 px`).
        let (cam0, mode0) = ppm.oblique_camera_from_2d_view([0.0, 0.0], 0.0, 360, 2.0);
        let (cam_far, mode_far) =
            ppm.oblique_camera_from_2d_view([3_200_000.0, 3_200_000.0], 0.0, 360, 2.0);
        assert_eq!(mode0, mode_far);

        let vp0 = cam0.view_proj_camera_relative_with_projection(16.0 / 9.0, mode0);
        let vp_far = cam_far.view_proj_camera_relative_with_projection(16.0 / 9.0, mode_far);

        // A point (+32 px east, +32 px south, +32 px high) has `Y - H == 0`, so its screen Y
        // matches `(0, 0, 0)` (`ndc_y == 0`) while its screen X is positive (`+1 m` east)!
        let rel0 = cam0.relative_position(ppm.xyh_px_to_yup_meters([32.0, 32.0, 32.0]));
        let rel_far =
            cam_far.relative_position(ppm.xyh_px_to_yup_meters([3_200_032.0, 3_200_032.0, 32.0]));
        let clip0 = vp0 * Vec4::new(rel0.x, rel0.y, rel0.z, 1.0);
        let clip_far = vp_far * Vec4::new(rel_far.x, rel_far.y, rel_far.z, 1.0);
        assert!((clip0 - clip_far).length() < 1e-6);
        assert!(clip0.x > 0.0 && clip0.y.abs() < 1e-6, "clip0={clip0:?}");
    }

    #[test]
    fn oblique_camera_for_scene_target_2d_matches_lit2d_ndc_xyz_at_origin_and_100km() {
        let ppm = PixelsPerMeter3d::DEFAULT_32;
        let target_size = [322_u32, 182_u32]; // (320 + 2) x (180 + 2) margined SceneTarget
        let art_zoom = 2_u32;
        let density = 1_u32;
        #[allow(clippy::cast_precision_loss)]
        let aspect = (target_size[0] as f32) / (target_size[1] as f32);

        for origin_texels in [[3_i64, -5_i64], [6_400_003_i64, -6_400_005_i64]] {
            let (cam, proj) = ppm.oblique_camera_for_scene_target_2d(
                target_size,
                origin_texels,
                art_zoom,
                density,
            );
            let vp = cam.view_proj_camera_relative_with_projection(aspect, proj);

            let scene_zoom = i64::from(art_zoom * density);
            let w0_x = origin_texels[0].div_euclid(scene_zoom);
            let w0_y = origin_texels[1].div_euclid(scene_zoom);
            let rem_x = origin_texels[0].rem_euclid(scene_zoom);
            let rem_y = origin_texels[1].rem_euclid(scene_zoom);

            for local_xyh in [
                [0.0_f64, 0.0, 0.0],
                [80.5, 45.25, 0.0],
                [80.5, 64.0, 24.0],
                [159.75, 89.5, 96.0],
            ] {
                #[allow(clippy::cast_precision_loss)]
                let world_xyh = [
                    (w0_x as f64) + local_xyh[0],
                    (w0_y as f64) + local_xyh[1],
                    local_xyh[2],
                ];
                let yup_m = ppm.xyh_px_to_yup_meters(world_xyh);
                let rel = cam.relative_position(yup_m);
                let clip_3d = vp * Vec4::new(rel.x, rel.y, rel.z, 1.0);

                // Exact Lit2dPass ObliqueMeshCameraUniform2d projection:
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let ndc_x_2d = ((2.0 * (local_xyh[0] * 2.0 - (rem_x as f64)))
                    / f64::from(target_size[0])
                    - 1.0) as f32;
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let ndc_y_2d = (1.0
                    - (2.0 * ((local_xyh[1] - local_xyh[2]) * 2.0 - (rem_y as f64)))
                        / f64::from(target_size[1])) as f32;
                let ndc_z_2d = ppm.oblique_depth_ndc_for_xyh_px(
                    world_xyh,
                    target_size,
                    origin_texels,
                    art_zoom,
                    density,
                );

                assert!(
                    (clip_3d.x - ndc_x_2d).abs() <= 2.0e-6
                        && (clip_3d.y - ndc_y_2d).abs() <= 2.0e-6
                        && (clip_3d.z - ndc_z_2d).abs() <= 2.0e-6,
                    "3D Oblique2p5d diverged from 2D Lit2dPass at origin={origin_texels:?}, local={local_xyh:?}: 3d={clip_3d:?} vs 2d=({ndc_x_2d}, {ndc_y_2d}, {ndc_z_2d})"
                );
            }
        }
    }
}
