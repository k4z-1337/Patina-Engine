//! Right-handed Y-up `[0, 1]`-depth 3D projections ([`Projection3d`], [`Camera3d`]), 6-plane
//! Gribb-Hartmann frustum culling ([`Frustum3d`]), 3D ray picking ([`Ray3d`]), orbit/fly camera
//! controller, and 2.5D oblique projection helpers (`ADR-0010` §2.2 & §3.1).

use engine_core::world_space::PixelsPerMeter;
use engine_core::{Color, Transform};
use glam::{Mat4, Quat, UVec2, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use super::vertex::{Aabb3d, BoundingSphere3d};

/// Height half-range (in world pixels) used by the 2.5D oblique projection depth mapping,
/// matching `engine_render::math::OBLIQUE_HEIGHT_RANGE` (`4_096.0` px).
pub const OBLIQUE_HEIGHT_RANGE_3D: f32 = 4_096.0;

/// 3D camera projection mapping right-handed Y-up view space (`−Z` forward) onto WebGPU `[0, 1]`
/// clip depth (`z_ndc = 0` at `near`, `z_ndc = 1` at `far`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Projection3d {
    /// Symmetric perspective frustum (`Mat4::perspective_rh`).
    Perspective {
        /// Vertical field of view in radians (clamped to `(0.01, π - 0.01)`).
        fov_y_radians: f32,
        /// Near clip distance in metres (`> 0`).
        near: f32,
        /// Far clip distance in metres (`> near`).
        far: f32,
    },
    /// Symmetric orthographic frustum (`Mat4::orthographic_rh`).
    Orthographic {
        /// Full vertical frustum height in metres (`> 0`).
        vertical_size: f32,
        /// Near clip distance in metres.
        near: f32,
        /// Far clip distance in metres (`> near`).
        far: f32,
    },
}

impl Default for Projection3d {
    fn default() -> Self {
        Self::Perspective {
            fov_y_radians: 50.0f32.to_radians(),
            near: 0.1,
            far: 250.0,
        }
    }
}

impl Projection3d {
    /// Builds the deterministic right-handed `[0, 1]`-depth projection matrix for
    /// `aspect = width / height` (evaluated in `f64` via `libm::tan`).
    pub fn matrix(&self, aspect: f32) -> Mat4 {
        let safe_aspect = if aspect.is_finite() && aspect > 1e-4 {
            f64::from(aspect)
        } else {
            1.0
        };
        match *self {
            Self::Perspective { fov_y_radians, .. } => {
                let fov = f64::from(fov_y_radians.clamp(0.01, std::f32::consts::PI - 0.01));
                let (near, far) = self.near_far();
                let (n, f) = (f64::from(near), f64::from(far));
                let g = 1.0 / libm::tan(fov * 0.5);
                let inv_nf = 1.0 / (n - f);
                Mat4::from_cols(
                    Vec4::new((g / safe_aspect) as f32, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, g as f32, 0.0, 0.0),
                    Vec4::new(0.0, 0.0, (f * inv_nf) as f32, -1.0),
                    Vec4::new(0.0, 0.0, (n * f * inv_nf) as f32, 0.0),
                )
            }
            Self::Orthographic {
                vertical_size,
                near,
                far,
            } => {
                let half_h = f64::from(vertical_size.abs().max(1e-4)) * 0.5;
                let half_w = half_h * safe_aspect;
                let n = f64::from(near);
                let f = if far > near + 1e-4 {
                    f64::from(far)
                } else {
                    n + 1.0
                };
                let inv_fn = 1.0 / (f - n);
                Mat4::from_cols(
                    Vec4::new((1.0 / half_w) as f32, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, (1.0 / half_h) as f32, 0.0, 0.0),
                    Vec4::new(0.0, 0.0, (-inv_fn) as f32, 0.0),
                    Vec4::new(0.0, 0.0, (-n * inv_fn) as f32, 1.0),
                )
            }
        }
    }

    /// `(near, far)` clip distances in metres.
    #[inline]
    pub fn near_far(&self) -> (f32, f32) {
        match *self {
            Self::Perspective { near, far, .. } => {
                let n = near.max(1e-4);
                // The authored metre gap was checked in f64. Repeating the
                // addition in f32 can round past a valid narrowed far plane.
                let f = if far > n { far } else { n + 1e-3 };
                (n, f)
            }
            Self::Orthographic { near, far, .. } => {
                let f = if far > near + 1e-4 { far } else { near + 1.0 };
                (near, f)
            }
        }
    }
}

/// Target render-resolution mode for a [`Camera3d`] (`ADR-0010` §4 Route A & Route B).
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RenderResolution3d {
    /// Renders into the low-resolution integer-upscaled `SceneTarget` (`M2`–`M6` pixel-3D route).
    #[default]
    PixelArtSceneTarget,
    /// Render at a scale of the physical output size. Each scaled edge rounds
    /// to the nearest pixel (minimum one). At matching dimensions the colour
    /// goes straight to the single-sample `PostTarget`. Other sizes use one
    /// bilinear resampling pass. Edges beyond the device limit are rejected.
    /// Multisampled depth is a discarded render attachment on both web backends.
    Native {
        /// Render-scale multiplier. Accepted range `0.25..=2.0` (`1.0` = full window resolution).
        scale_factor: f32,
        /// Request `1` or `4`. The renderer reports a single-sample fallback when needed.
        msaa_samples: u32,
    },
}

impl RenderResolution3d {
    /// Returns the requested sample count before device negotiation.
    /// Pixel art always uses one sample. Native requests other than one or
    /// four return `None`. This checks only the count. A valid 4× request can
    /// still fall back to 1× if colour resolve or depth support is missing.
    #[inline]
    pub const fn checked_msaa_samples(&self) -> Option<u32> {
        match *self {
            Self::PixelArtSceneTarget => Some(1),
            Self::Native {
                msaa_samples: count @ (1 | 4),
                ..
            } => Some(count),
            Self::Native { .. } => None,
        }
    }
}

/// Background clear / sky evaluation mode for a [`Camera3d`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SkyMode3d {
    /// Procedural Rayleigh/Mie sky dome driven by `DirectionalLight` + `SkyLight` (`M6`).
    #[default]
    ProceduralAtmosphere,
    /// Clears to a solid sRGB colour.
    SolidColor(Color),
    /// Preserves / clears transparent alpha (`0.0`) for hybrid 2D/3D compositing.
    Transparent,
}

/// ECS 3D camera component attached to an entity whose [`Transform`] is in right-handed Y-up metres.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Camera3d {
    /// Perspective or orthographic projection.
    pub projection: Projection3d,
    /// `PixelArtSceneTarget` (`M2`) vs `Native` (`M7`) resolution route.
    pub resolution: RenderResolution3d,
    /// Sky dome / clear behaviour.
    pub sky_mode: SkyMode3d,
    /// Linear exposure multiplier before tone-mapping (`1.0` default).
    pub exposure: f32,
    /// Enables rendering from this camera when `true`.
    pub active: bool,
    /// Deterministic camera sort priority (lower renders first).
    pub order: i32,
}

impl Default for Camera3d {
    fn default() -> Self {
        Self {
            projection: Projection3d::default(),
            resolution: RenderResolution3d::PixelArtSceneTarget,
            sky_mode: SkyMode3d::ProceduralAtmosphere,
            exposure: 1.0,
            active: true,
            order: 0,
        }
    }
}

impl Camera3d {
    /// Right-handed world-to-view matrix derived from the camera entity's `transform`
    /// (`+X` camera right, `+Y` camera up, `−Z` camera forward; ignores non-rigid scale).
    pub fn view_matrix(transform: &Transform) -> Mat4 {
        let rot = transform.rotation.normalize();
        let right = rot * Vec3::X;
        let up = rot * Vec3::Y;
        let back = rot * Vec3::Z;
        let eye = transform.position;
        Mat4::from_cols(
            Vec4::new(right.x, up.x, back.x, 0.0),
            Vec4::new(right.y, up.y, back.y, 0.0),
            Vec4::new(right.z, up.z, back.z, 0.0),
            Vec4::new(-right.dot(eye), -up.dot(eye), -back.dot(eye), 1.0),
        )
    }

    /// Projection matrix for `aspect = width / height`.
    #[inline]
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        self.projection.matrix(aspect)
    }

    /// Combined `proj * view` matrix (`[0, 1]` WebGPU clip depth).
    #[inline]
    pub fn view_proj(&self, transform: &Transform, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect) * Self::view_matrix(transform)
    }

    /// Unprojects a viewport pixel coordinate `cursor_px` (`(0, 0)` top-left, `+Y` down) inside
    /// `viewport_size` into a world-space [`Ray3d`].
    pub fn screen_to_ray(
        &self,
        transform: &Transform,
        cursor_px: Vec2,
        viewport_size: Vec2,
    ) -> Ray3d {
        let w = viewport_size.x.max(1.0);
        let h = viewport_size.y.max(1.0);
        let ndc_x = (cursor_px.x / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (cursor_px.y / h) * 2.0;
        let inv_vp = self.view_proj(transform, w / h).inverse();

        let near_h = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near_ws = near_h.truncate() / near_h.w.max(1e-7);
        let far_ws = far_h.truncate() / far_h.w.max(1e-7);
        let dir = (far_ws - near_ws)
            .try_normalize()
            .unwrap_or_else(|| transform.rotation * Vec3::NEG_Z);
        Ray3d {
            origin: near_ws,
            direction: dir,
        }
    }
}

/// World-space 3D ray (`origin` in metres, unit `direction`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ray3d {
    /// Ray origin in metres.
    pub origin: Vec3,
    /// Unit ray direction.
    pub direction: Vec3,
}

impl Ray3d {
    /// Evaluates `origin + direction * t`.
    #[inline]
    pub fn point_at(&self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }

    /// Intersects `self` against the plane through `plane_origin` with normal `plane_normal`,
    /// returning `Some(t >= 0.0)` when the ray hits in front of `origin`.
    pub fn intersect_plane(&self, plane_origin: Vec3, plane_normal: Vec3) -> Option<f32> {
        let denom = plane_normal.dot(self.direction);
        if denom.abs() <= 1e-7 {
            return None;
        }
        let t = (plane_origin - self.origin).dot(plane_normal) / denom;
        (t >= 0.0).then_some(t)
    }

    /// Kay-Kajiya slab intersection test against `aabb`, returning `Some((t_enter, t_exit))` with
    /// `t_exit >= t_enter.max(0.0)` on hit.
    pub fn intersect_aabb(&self, aabb: &Aabb3d) -> Option<(f32, f32)> {
        if !aabb.is_valid() {
            return None;
        }
        let mut t_min = 0.0f32;
        let mut t_max = f32::INFINITY;
        for axis in 0..3 {
            let o = self.origin[axis];
            let d = self.direction[axis];
            let b_min = aabb.min[axis];
            let b_max = aabb.max[axis];
            if d.abs() < 1e-8 {
                if o < b_min || o > b_max {
                    return None;
                }
            } else {
                let inv_d = 1.0 / d;
                let mut t1 = (b_min - o) * inv_d;
                let mut t2 = (b_max - o) * inv_d;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                t_min = t_min.max(t1);
                t_max = t_max.min(t2);
                if t_min > t_max {
                    return None;
                }
            }
        }
        Some((t_min, t_max))
    }
}

/// Normalized inward-pointing frustum half-space plane (`normal · p + d >= 0` is inside).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrustumPlane3d {
    /// Unit inward plane normal.
    pub normal: Vec3,
    /// Signed offset `d` in `normal · p + d >= 0`.
    pub d: f32,
}

impl FrustumPlane3d {
    /// Normalizes raw homogeneous plane equation `ax + by + cz + w >= 0`.
    pub fn from_vec4(raw: Vec4) -> Self {
        let n = raw.truncate();
        let len = n.length();
        if len > 1e-12 {
            Self {
                normal: n / len,
                d: raw.w / len,
            }
        } else {
            Self {
                normal: Vec3::Z,
                d: 0.0,
            }
        }
    }

    /// Signed distance from `point` to the plane (`>= 0` inside the frustum half-space).
    #[inline]
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        self.normal.dot(point) + self.d
    }
}

/// 6-plane Gribb-Hartmann frustum extracted from a WebGPU `[0, 1]`-depth `view_proj` matrix
/// (`[left, right, bottom, top, near, far]`).
///
/// Note the **near** plane uses `row_2` directly (`z_clip >= 0`), NOT OpenGL's `row_3 + row_2`
/// (`z_clip >= -w_clip`), matching WebGPU / Vulkan / Metal `[0, 1]` NDC depth!
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Frustum3d {
    /// `[left, right, bottom, top, near, far]` inward-pointing planes.
    pub planes: [FrustumPlane3d; 6],
}

impl Frustum3d {
    /// Extracts the 6 normalized inward frustum planes from `view_proj` (`z_ndc ∈ [0, 1]`).
    pub fn from_view_proj(view_proj: Mat4) -> Self {
        let r0 = view_proj.row(0);
        let r1 = view_proj.row(1);
        let r2 = view_proj.row(2);
        let r3 = view_proj.row(3);
        Self {
            planes: [
                FrustumPlane3d::from_vec4(r3 + r0), // Left:   x_clip + w_clip >= 0
                FrustumPlane3d::from_vec4(r3 - r0), // Right:  w_clip - x_clip >= 0
                FrustumPlane3d::from_vec4(r3 + r1), // Bottom: y_clip + w_clip >= 0
                FrustumPlane3d::from_vec4(r3 - r1), // Top:    w_clip - y_clip >= 0
                FrustumPlane3d::from_vec4(r2),      // Near:   z_clip >= 0  (WebGPU [0, 1] depth!)
                FrustumPlane3d::from_vec4(r3 - r2), // Far:    w_clip - z_clip >= 0
            ],
        }
    }

    /// Returns `true` when `point` lies inside or on all 6 planes.
    #[inline]
    pub fn contains_point(&self, point: Vec3) -> bool {
        self.planes
            .iter()
            .all(|pl| pl.signed_distance(point) >= -1e-5)
    }

    /// Conservative sphere-frustum intersection test (`false` = guaranteed outside).
    #[inline]
    pub fn intersects_sphere(&self, sphere: BoundingSphere3d) -> bool {
        let r = sphere.radius.max(0.0);
        self.planes
            .iter()
            .all(|pl| pl.signed_distance(sphere.center) >= -r)
    }

    /// Positive-vertex (`p-vertex`) AABB-frustum intersection test (`false` = guaranteed outside).
    pub fn intersects_aabb(&self, aabb: &Aabb3d) -> bool {
        if !aabb.is_valid() {
            return false;
        }
        for pl in &self.planes {
            let p_vertex = Vec3::new(
                if pl.normal.x >= 0.0 {
                    aabb.max.x
                } else {
                    aabb.min.x
                },
                if pl.normal.y >= 0.0 {
                    aabb.max.y
                } else {
                    aabb.min.y
                },
                if pl.normal.z >= 0.0 {
                    aabb.max.z
                } else {
                    aabb.min.z
                },
            );
            if pl.signed_distance(p_vertex) < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Deterministic orbit + free-fly camera controller in right-handed Y-up metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbitFlyCameraController {
    /// Orbit pivot target in metres.
    pub target: Vec3,
    /// Arm distance from `target` in metres (`>= 0.05`).
    pub distance: f32,
    /// Yaw around `+Y` in radians (`0.0` = camera sits at `+Z` looking north along `−Z`).
    pub yaw_rad: f32,
    /// Pitch in radians (clamped to `±89°`).
    pub pitch_rad: f32,
}

impl Default for OrbitFlyCameraController {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            distance: 6.0,
            yaw_rad: 0.4,
            pitch_rad: -0.45,
        }
    }
}

impl OrbitFlyCameraController {
    const MAX_PITCH: f32 = 1.553_343; // ~89 degrees

    /// Rotates yaw and pitch (clamping pitch away from gimbal poles).
    pub fn orbit(&mut self, delta_yaw_rad: f32, delta_pitch_rad: f32) {
        self.yaw_rad += delta_yaw_rad;
        self.pitch_rad =
            (self.pitch_rad + delta_pitch_rad).clamp(-Self::MAX_PITCH, Self::MAX_PITCH);
    }

    /// Adjusts arm distance (`> 0.05` m).
    pub fn dolly(&mut self, delta_distance: f32) {
        self.distance = (self.distance + delta_distance).max(0.05);
    }

    /// Computes camera [`Transform`] in right-handed Y-up metres.
    pub fn to_transform(&self) -> Transform {
        let q_yaw = quat_axis_y(self.yaw_rad);
        let q_pitch = quat_axis_x(self.pitch_rad);
        let rotation = (q_yaw * q_pitch).normalize();
        let eye = self.target + rotation * Vec3::new(0.0, 0.0, self.distance.max(0.05));
        Transform {
            position: eye,
            rotation,
            scale: Vec3::ONE,
        }
    }
}

#[inline]
fn quat_axis_x(angle: f32) -> Quat {
    let (s, c) = libm::sincos(f64::from(angle) * 0.5);
    Quat::from_xyzw(s as f32, 0.0, 0.0, c as f32)
}

#[inline]
fn quat_axis_y(angle: f32) -> Quat {
    let (s, c) = libm::sincos(f64::from(angle) * 0.5);
    Quat::from_xyzw(0.0, s as f32, 0.0, c as f32)
}

/// Exact GPU-free equivalent of `engine_render::math::SceneView::view_proj_oblique` mapping
/// `ADR-0008` `(X, Y, H)` world pixels onto `[0, 1]` clip space for a target of `logical_size`
/// (with `SceneTarget`'s `+2` texel margin) centred on `camera_xy_px` at integer `zoom`.
pub fn oblique_view_proj_xyh(camera_xy_px: Vec2, zoom: u32, logical_size: UVec2) -> Mat4 {
    let z = zoom.max(1);
    let logical = logical_size.max(UVec2::ONE);
    let half = (logical / 2).as_vec2();
    let texel_pos = camera_xy_px * (z as f32) - half;
    let texel_origin = glam::IVec2::new(
        libm::floorf(texel_pos.x) as i32 - 1,
        libm::floorf(texel_pos.y) as i32 - 1,
    );
    let target_size = logical + UVec2::splat(2);

    let size_x = f64::from(target_size.x);
    let size_y = f64::from(target_size.y);
    let orig_x = f64::from(texel_origin.x);
    let orig_y = f64::from(texel_origin.y);
    let zf = f64::from(z);

    let sx = (2.0 * zf / size_x) as f32;
    let sy = (-2.0 * zf / size_y) as f32;
    let tx = (-2.0 * orig_x / size_x - 1.0) as f32;
    let ty = (2.0 * orig_y / size_y + 1.0) as f32;

    let top = orig_y / zf;
    let bottom = (orig_y + size_y) / zf;
    let reach = 2.0 * f64::from(OBLIQUE_HEIGHT_RANGE_3D);
    let near = bottom + reach;
    let span = (bottom - top) + 2.0 * reach;
    let dz = (-1.0 / span) as f32;

    Mat4::from_cols(
        Vec4::new(sx, 0.0, 0.0, 0.0),
        Vec4::new(0.0, sy, dz, 0.0),
        Vec4::new(0.0, -sy, dz, 0.0),
        Vec4::new(tx, ty, (near / span) as f32, 1.0),
    )
}

/// Composes [`oblique_view_proj_xyh`] with the right-handed Y-up metres -> `(X, Y, H)` reflection
/// and [`PixelsPerMeter`] scale (`ADR-0010` §2.2 Mode 2), projecting Y-up mesh vertices directly
/// into `SceneTarget` `[0, 1]` clip space while preserving `FrontFace::Ccw` NDC winding.
pub fn oblique_view_proj_yup_meters(
    camera_xy_px: Vec2,
    zoom: u32,
    logical_size: UVec2,
    ppm: PixelsPerMeter,
) -> Mat4 {
    let s = ppm.as_f32();
    // Map Y-up metres (x, y, z, 1) -> XYH pixels (s*x, s*z, s*y, 1):
    // col 0 (x_yup) -> (s, 0, 0, 0)
    // col 1 (y_yup) -> (0, 0, s, 0)
    // col 2 (z_yup) -> (0, s, 0, 0)
    let yup_to_xyh_px = Mat4::from_cols(
        Vec4::new(s, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, s, 0.0),
        Vec4::new(0.0, s, 0.0, 0.0),
        Vec4::W,
    );
    oblique_view_proj_xyh(camera_xy_px, zoom, logical_size) * yup_to_xyh_px
}

/// Twice the signed 2D area (`(b.x - a.x)*(c.y - a.y) - (b.y - a.y)*(c.x - a.x)`) of a projected
/// triangle in NDC (`+X` right, `+Y` up). Strictly positive (`> 0.0`) iff the triangle is
/// counter-clockwise (`FrontFace::Ccw`) in NDC.
#[inline]
pub fn ndc_triangle_signed_area(ndc_a: Vec2, ndc_b: Vec2, ndc_c: Vec2) -> f32 {
    let ab = ndc_b - ndc_a;
    let ac = ndc_c - ndc_a;
    ab.x * ac.y - ab.y * ac.x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{box_mesh, capsule, cylinder, icosphere, plane, torus, uv_sphere};
    use crate::vertex::{MeshAsset, is_mirrored_winding};
    use engine_core::world_space::{quat_xyh_to_yup, yup_to_xyh};

    #[test]
    fn requested_samples_reject_invalid_counts_without_rounding() {
        assert_eq!(
            RenderResolution3d::PixelArtSceneTarget.checked_msaa_samples(),
            Some(1)
        );
        for (msaa_samples, expected) in [
            (0, None),
            (1, Some(1)),
            (2, None),
            (3, None),
            (4, Some(4)),
            (5, None),
            (8, None),
            (u32::MAX, None),
        ] {
            let resolution = RenderResolution3d::Native {
                scale_factor: 0.5,
                msaa_samples,
            };
            assert_eq!(resolution.checked_msaa_samples(), expected);
        }
    }

    #[test]
    fn perspective_preserves_valid_narrowed_depth_planes() {
        let near = 0.004_f32;
        let far = 0.005_f32;
        assert!(near + 0.001_f32 > far);
        let projection = Projection3d::Perspective {
            fov_y_radians: 1.0,
            near,
            far,
        };
        assert_eq!(projection.near_far(), (near, far));
        let projected = projection.matrix(1.0);
        let depth = f64::from(far) / (f64::from(near) - f64::from(far));
        // Both operands are known constants with bounded depth near -5.
        assert_eq!(projected.z_axis.z.to_bits(), (depth as f32).to_bits());
        let reversed = Projection3d::Perspective {
            fov_y_radians: 1.0,
            near,
            far: 0.0,
        };
        assert_eq!(reversed.near_far(), (near, near + 0.001_f32));
    }

    #[test]
    fn perspective_and_frustum_enforce_webgpu_zero_to_one_depth() {
        let proj = Projection3d::Perspective {
            fov_y_radians: 60.0f32.to_radians(),
            near: 0.5,
            far: 100.0,
        };
        let cam = Camera3d {
            projection: proj,
            ..Camera3d::default()
        };
        let tf = Transform::default(); // origin looking along -Z
        let vp = cam.view_proj(&tf, 16.0 / 9.0);

        // Exact near plane z = -0.5 maps to NDC z == 0.0; exact far plane z = -100.0 maps to NDC z == 1.0!
        let clip_near = vp * Vec4::new(0.0, 0.0, -0.5, 1.0);
        assert!((clip_near.z / clip_near.w).abs() < 1e-5, "{clip_near:?}");
        let clip_far = vp * Vec4::new(0.0, 0.0, -100.0, 1.0);
        assert!(
            ((clip_far.z / clip_far.w) - 1.0).abs() < 1e-5,
            "{clip_far:?}"
        );

        let frustum = Frustum3d::from_view_proj(vp);
        // Inside [0.5, 100.0] along -Z:
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, -0.51)));
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, -50.0)));
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, -99.9)));
        // Just in front of near plane (z = -0.45 -> OpenGL [-1,1] bug would wrongly accept this if r3+r2 were used!):
        assert!(
            !frustum.contains_point(Vec3::new(0.0, 0.0, -0.45)),
            "point closer than near=0.5 must be rejected by [0, 1] near plane!"
        );
        assert!(!frustum.contains_point(Vec3::new(0.0, 0.0, -101.0)));
        assert!(!frustum.contains_point(Vec3::new(0.0, 0.0, 5.0)));

        // AABB & sphere culling checks
        let hit_box = Aabb3d::new(Vec3::new(-1.0, -1.0, -10.0), Vec3::new(1.0, 1.0, -8.0));
        assert!(frustum.intersects_aabb(&hit_box));
        assert!(frustum.intersects_sphere(hit_box.bounding_sphere()));

        let near_culled_box = Aabb3d::new(Vec3::new(-0.2, -0.2, -0.4), Vec3::new(0.2, 0.2, -0.1));
        assert!(!frustum.intersects_aabb(&near_culled_box));
    }

    #[test]
    fn screen_to_ray_hits_ground_plane_and_aabb_accurately() {
        let orbit = OrbitFlyCameraController {
            target: Vec3::ZERO,
            yaw_rad: 0.0,
            pitch_rad: -0.6,
            distance: 8.0,
        };
        let tf = orbit.to_transform();
        let cam = Camera3d::default();

        // Viewport centre ray must pass directly through `orbit.target` (origin)!
        let center_ray = cam.screen_to_ray(&tf, Vec2::new(640.0, 360.0), Vec2::new(1280.0, 720.0));
        let t_ground = center_ray
            .intersect_plane(Vec3::ZERO, Vec3::Y)
            .expect("must hit y=0 ground plane");
        let hit = center_ray.point_at(t_ground);
        assert!(
            hit.length() < 1e-4,
            "centre ray hit {hit:?}, expected (0,0,0)"
        );

        let unit_box = Aabb3d::new(Vec3::splat(-0.5), Vec3::splat(0.5));
        let (t0, t1) = center_ray.intersect_aabb(&unit_box).expect("must hit box");
        assert!(t1 > t0 && t0 > 0.0);
    }

    fn verify_front_faces_project_ccw_in_ndc(
        mesh: &MeshAsset,
        model: Mat4,
        vp_perspective: Mat4,
        eye_ws: Vec3,
        vp_oblique: Mat4,
        oblique_toward_viewer_yup: Vec3,
    ) {
        let mirrored = is_mirrored_winding(model);
        let expected_sign = if mirrored { -1.0f32 } else { 1.0f32 };
        let idx = mesh.indices.to_u32_vec();

        let mut checked_persp = 0usize;
        let mut checked_oblique = 0usize;

        for tri in idx.as_chunks::<3>().0 {
            let p0 =
                model.transform_point3(Vec3::from_array(mesh.vertices[tri[0] as usize].position));
            let p1 =
                model.transform_point3(Vec3::from_array(mesh.vertices[tri[1] as usize].position));
            let p2 =
                model.transform_point3(Vec3::from_array(mesh.vertices[tri[2] as usize].position));

            let geom_cross = (p1 - p0).cross(p2 - p0) * expected_sign;
            let len = geom_cross.length();
            if len < 1e-7 {
                continue;
            }
            let outward_n = geom_cross / len;
            let centroid = (p0 + p1 + p2) / 3.0;

            // Mode 1: Perspective NDC winding check on clearly front-facing triangles
            let to_eye = (eye_ws - centroid).normalize();
            if outward_n.dot(to_eye) > 0.15 {
                let c0 = vp_perspective * p0.extend(1.0);
                let c1 = vp_perspective * p1.extend(1.0);
                let c2 = vp_perspective * p2.extend(1.0);
                let n0 = c0.truncate().truncate() / c0.w;
                let n1 = c1.truncate().truncate() / c1.w;
                let n2 = c2.truncate().truncate() / c2.w;
                let area = ndc_triangle_signed_area(n0, n1, n2);
                assert!(
                    area * expected_sign > 0.0,
                    "Mode 1 Perspective winding mismatch on {:?} (mirrored={mirrored}): area={area}",
                    mesh.label
                );
                checked_persp += 1;
            }

            // Mode 2: 2.5D Oblique NDC winding check!
            // In oblique projection, plane_xy = (X, Y - H) = (x_yup, z_yup - y_yup), so the
            // viewing ray direction toward the viewer in Y-up is normalize((0, +1, +1))!
            if outward_n.dot(oblique_toward_viewer_yup) > 0.15 {
                let c0 = vp_oblique * p0.extend(1.0);
                let c1 = vp_oblique * p1.extend(1.0);
                let c2 = vp_oblique * p2.extend(1.0);
                let n0 = c0.truncate().truncate() / c0.w;
                let n1 = c1.truncate().truncate() / c1.w;
                let n2 = c2.truncate().truncate() / c2.w;
                let area = ndc_triangle_signed_area(n0, n1, n2);
                assert!(
                    area * expected_sign > 0.0,
                    "Mode 2 Oblique winding mismatch on {:?} (mirrored={mirrored}): area={area}",
                    mesh.label
                );
                checked_oblique += 1;
            }
        }
        assert!(
            checked_persp > 0,
            "no perspective front faces tested for {:?}",
            mesh.label
        );
        assert!(
            checked_oblique > 0,
            "no oblique front faces tested for {:?}",
            mesh.label
        );
    }

    #[test]
    fn front_faces_stay_ndc_ccw_in_both_perspective_and_oblique_and_across_quat_xyh_to_yup() {
        let orbit = OrbitFlyCameraController {
            yaw_rad: 0.35,
            pitch_rad: -0.5,
            distance: 7.0,
            ..OrbitFlyCameraController::default()
        };
        let cam_tf = orbit.to_transform();
        let cam = Camera3d::default();
        let vp_persp = cam.view_proj(&cam_tf, 16.0 / 9.0);

        let ppm = PixelsPerMeter::new(32).unwrap();
        let vp_oblique = oblique_view_proj_yup_meters(Vec2::ZERO, 1, UVec2::new(640, 360), ppm);
        let oblique_view_dir = Vec3::new(0.0, 1.0, 1.0).normalize();

        // Also check depth ordering in Mode 2 oblique: larger depth_key (Y + H = z_yup + y_yup) -> smaller NDC z!
        let near_pt = Vec3::new(0.0, 1.0, 1.0); // Y + H = 64 px
        let far_pt = Vec3::new(0.0, 0.0, -1.0); // Y + H = -32 px
        assert!(
            engine_core::world_space::depth_key(yup_to_xyh(near_pt * ppm.as_f32()))
                > engine_core::world_space::depth_key(yup_to_xyh(far_pt * ppm.as_f32()))
        );
        let z_near = (vp_oblique * near_pt.extend(1.0)).z;
        let z_far = (vp_oblique * far_pt.extend(1.0)).z;
        assert!(z_near < z_far && (0.0..=1.0).contains(&z_near) && (0.0..=1.0).contains(&z_far));

        let meshes = [
            box_mesh(Vec3::new(1.2, 0.9, 1.4)),
            uv_sphere(0.8, 12, 8),
            icosphere(0.85, 1),
            cylinder(0.6, 1.4, 12),
            capsule(0.45, 0.9, 12, 3),
            torus(0.9, 0.3, 14, 10),
            plane(Vec2::new(2.0, 2.0)),
        ];

        // Test identity, arbitrary XYH-conjugated rotation (`quat_xyh_to_yup`), and mirrored scale (-1, 1, 1)!
        let q_xyh = Quat::from_axis_angle(Vec3::new(0.25, -0.6, 0.75).normalize(), 0.25);
        let q_yup = quat_xyh_to_yup(q_xyh);
        let models = [
            Mat4::IDENTITY,
            Mat4::from_rotation_translation(q_yup, Vec3::new(0.3, -0.1, 0.2)),
            Mat4::from_scale_rotation_translation(Vec3::new(-1.0, 1.0, 1.0), q_yup, Vec3::ZERO),
        ];

        for mesh in &meshes {
            for &model in &models {
                verify_front_faces_project_ccw_in_ndc(
                    mesh,
                    model,
                    vp_persp,
                    cam_tf.position,
                    vp_oblique,
                    oblique_view_dir,
                );
            }
        }
    }

    #[test]
    fn oblique_view_proj_xyh_matches_scene_view_reference_equations_bit_exact() {
        // Exact mirror of `engine_render::math::SceneView::{new, view_proj, view_proj_oblique, oblique_depth}`
        // (`crates/engine_render/src/math.rs:330-409`) verified across negative/fractional cameras,
        // integer zooms, and odd/even logical viewport dimensions.
        let scene_view_ref =
            |camera_pos: Vec2, zoom: u32, logical_size: UVec2| -> (Mat4, glam::IVec2, UVec2) {
                let z = zoom.max(1);
                let target_size = logical_size.max(UVec2::ONE) + UVec2::splat(2);
                let half = (logical_size.max(UVec2::ONE) / 2).as_vec2();
                let raw = camera_pos * (z as f32) - half;
                let cam_int =
                    glam::IVec2::new(libm::floorf(raw.x) as i32, libm::floorf(raw.y) as i32);
                let origin = cam_int - glam::IVec2::ONE;

                let size = target_size.as_dvec2();
                let orig_d = origin.as_dvec2();
                let zf = f64::from(z);
                let sx = 2.0 * zf / size.x;
                let sy = -2.0 * zf / size.y;
                let tx = -2.0 * orig_d.x / size.x - 1.0;
                let ty = 2.0 * orig_d.y / size.y + 1.0;
                let sz_2d = -0.5 / 4096.0;
                let mut m = Mat4::from_cols(
                    Vec4::new(sx as f32, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, sy as f32, 0.0, 0.0),
                    Vec4::new(0.0, 0.0, sz_2d as f32, 0.0),
                    Vec4::new(tx as f32, ty as f32, 0.5, 1.0),
                );
                let top = orig_d.y / zf;
                let bottom = (orig_d.y + size.y) / zf;
                let reach = 2.0 * 4096.0;
                let near = bottom + reach;
                let span = (bottom - top) + 2.0 * reach;
                let dz = (-1.0 / span) as f32;
                m.y_axis.z = dz;
                m.z_axis = Vec4::new(0.0, -m.y_axis.y, dz, 0.0);
                m.w_axis.z = (near / span) as f32;
                (m, origin, target_size)
            };

        let cameras = [
            Vec2::ZERO,
            Vec2::new(-137.35, 84.90),
            Vec2::new(1024.75, -512.25),
            Vec2::new(0.4999, -0.5001),
        ];
        let viewports = [
            UVec2::new(320, 180),
            UVec2::new(640, 360),
            UVec2::new(569, 321),
        ];
        for cam in cameras {
            for vp in viewports {
                for zoom in [1u32, 2, 3, 4] {
                    let got = oblique_view_proj_xyh(cam, zoom, vp);
                    let (expected, orig, tsize) = scene_view_ref(cam, zoom, vp);
                    assert_eq!(
                        got.to_cols_array().map(f32::to_bits),
                        expected.to_cols_array().map(f32::to_bits),
                        "bit mismatch for cam={cam:?}, vp={vp:?}, zoom={zoom}"
                    );
                    // Also verify depth key `Y + H` matches `SceneView::oblique_depth(Y + H)`!
                    let zf = f64::from(zoom);
                    let top = f64::from(orig.y) / zf;
                    let bottom = (f64::from(orig.y) + f64::from(tsize.y)) / zf;
                    let near = bottom + 8192.0;
                    let span = (bottom - top) + 16384.0;
                    for p_xyh in [
                        Vec3::new(cam.x, cam.y, 0.0),
                        Vec3::new(cam.x + 24.0, cam.y - 18.0, 48.0),
                        Vec3::new(cam.x - 40.0, cam.y + 33.0, -16.0),
                    ] {
                        let clip = got * p_xyh.extend(1.0);
                        let expected_depth = ((near - f64::from(p_xyh.y + p_xyh.z)) / span) as f32;
                        assert!(
                            (clip.z - expected_depth).abs() < 1e-6,
                            "depth mismatch at {p_xyh:?}: {} vs {expected_depth}",
                            clip.z
                        );
                    }
                }
            }
        }
    }
}
