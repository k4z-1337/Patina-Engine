//! Camera-relative `f64` 3D raycasting, viewport projection/unprojection, and scene picking.
//!
//! Designed for both Patina Studio / MCP viewport selection & drag gizmos and gameplay raycasts:
//! - **Camera-relative `f64` precision:** ray-to-object translations are subtracted in `f64`
//!   before narrowing to `f32` local-space math, so picking at `+100_000.0` m from the world
//!   origin produces bit-identical distances, normals, and triangle hits to picking near origin.
//! - **Droppable CPU colliders:** [`MeshCollider3d`] is built on demand from [`MeshData3d`] and
//!   kept separate from GPU vertex/index buffers so runtime games can drop CPU copies when memory
//!   is tight (especially on `wasm32`).
//! - **Full scene coverage:** [`pick_scene_3d`] and [`pick_scene_all_3d`] intersect both
//!   [`crate::DrawItem3d`] entries and [`crate::InstancedBatch3d`] instances while honoring
//!   [`crate::Material3d::double_sided`] backface culling.

use glam::{Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::camera3d::{Camera3d, ProjectionMode3d};
use crate::debris3d::{DebrisBatchPool3d, DebrisChunkInput3d, DebrisMaterialEntry3d};
use crate::geometry::MeshData3d;
use crate::renderer3d::{MeshHandle3d, Scene3d};

/// Sentinel [`RayHit3d::triangle_index`] used for analytic hits (spheres, AABBs, planes).
pub const ANALYTIC_TRIANGLE_INDEX: u32 = u32::MAX;

/// World-space 3D ray with double-precision origin and normalized single-precision direction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ray3d {
    /// Ray origin in double-precision world coordinates.
    pub origin_world: [f64; 3],
    /// Unit direction vector in world space.
    pub direction: [f32; 3],
}

#[inline]
fn normalize_vec3_f64_or_picking(raw: [f32; 3], fallback: Vec3) -> Vec3 {
    if !raw.iter().all(|c| c.is_finite()) {
        return fallback;
    }
    let dv = glam::DVec3::new(f64::from(raw[0]), f64::from(raw[1]), f64::from(raw[2]));
    let len = dv.length();
    if !len.is_finite() || len <= 1e-12 {
        return fallback;
    }
    let dn = dv / len;
    #[allow(clippy::cast_possible_truncation)]
    Vec3::new(dn.x as f32, dn.y as f32, dn.z as f32)
}

impl Ray3d {
    /// Constructs a [`Ray3d`] and normalizes `direction` (falling back to `-Z` if degenerate).
    #[must_use]
    pub fn new(origin_world: [f64; 3], direction: [f32; 3]) -> Self {
        let dir = normalize_vec3_f64_or_picking(direction, Vec3::NEG_Z);
        let clean_origin = origin_world.map(|v| if v.is_finite() { v } else { 0.0 });
        Self {
            origin_world: clean_origin,
            direction: dir.to_array(),
        }
    }

    /// Evaluates `origin_world + direction * t` in double precision.
    #[must_use]
    pub fn point_at(&self, t: f64) -> [f64; 3] {
        let o = self
            .origin_world
            .map(|v| if v.is_finite() { v } else { 0.0 });
        if !t.is_finite() {
            return o;
        }
        let d = normalize_vec3_f64_or_picking(self.direction, Vec3::NEG_Z).to_array();
        [0, 1, 2].map(|i| {
            let v = o[i] + f64::from(d[i]) * t;
            if v.is_nan() { o[i] } else { v }
        })
    }

    /// Converts this ray into single-precision coordinates relative to `camera.position_world`.
    #[must_use]
    pub fn to_camera_relative(&self, camera: &Camera3d) -> (Vec3, Vec3) {
        (
            camera.relative_position(self.origin_world),
            normalize_vec3_f64_or_picking(self.direction, Vec3::NEG_Z),
        )
    }
}

/// Local-space axis-aligned bounding box (`min <= max` on all axes).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb3d {
    /// Minimum corner `[x, y, z]`.
    pub min: [f32; 3],
    /// Maximum corner `[x, y, z]`.
    pub max: [f32; 3],
}

impl Aabb3d {
    /// Builds an [`Aabb3d`] enclosing finite points in `points`, or `None` if no finite point exists.
    #[must_use]
    pub fn from_points(points: &[[f32; 3]]) -> Option<Self> {
        let mut iter = points
            .iter()
            .copied()
            .filter(|p| p.iter().all(|v| v.is_finite()));
        let first = iter.next()?;
        let mut min = Vec3::from_array(first);
        let mut max = min;
        for p in iter {
            let v = Vec3::from_array(p);
            min = min.min(v);
            max = max.max(v);
        }
        Some(Self {
            min: min.to_array(),
            max: max.to_array(),
        })
    }

    /// Builds an [`Aabb3d`] enclosing all finite vertices of `mesh`, or `None` if no finite vertex exists.
    #[must_use]
    pub fn from_mesh(mesh: &MeshData3d) -> Option<Self> {
        let mut iter = mesh
            .vertices
            .iter()
            .map(|v| v.position)
            .filter(|p| p.iter().all(|v| v.is_finite()));
        let first = iter.next()?;
        let mut min = Vec3::from_array(first);
        let mut max = min;
        for p in iter {
            let v = Vec3::from_array(p);
            min = min.min(v);
            max = max.max(v);
        }
        Some(Self {
            min: min.to_array(),
            max: max.to_array(),
        })
    }

    /// Center point `(min + max) * 0.5`.
    #[must_use]
    pub fn center(&self) -> [f32; 3] {
        [0, 1, 2].map(|i| {
            let a = if self.min[i].is_finite() {
                f64::from(self.min[i])
            } else {
                0.0
            };
            let b = if self.max[i].is_finite() {
                f64::from(self.max[i])
            } else {
                0.0
            };
            #[allow(clippy::cast_possible_truncation)]
            {
                (0.5 * (a + b)).clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        })
    }

    /// Non-negative half-extents `(max - min) * 0.5`.
    #[must_use]
    pub fn half_extents(&self) -> [f32; 3] {
        [0, 1, 2].map(|i| {
            if !self.min[i].is_finite() || !self.max[i].is_finite() {
                return 0.0;
            }
            let span = (f64::from(self.max[i]) - f64::from(self.min[i])).max(0.0);
            #[allow(clippy::cast_possible_truncation)]
            {
                (0.5 * span).min(f64::from(f32::MAX)) as f32
            }
        })
    }
}

/// Droppable CPU-side triangle collider for exact mesh raycasting and viewport picking.
///
/// Built from [`MeshData3d`] with precomputed local AABB and bounding sphere for fast
/// broad-phase rejection before Möller–Trumbore triangle intersection.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshCollider3d {
    local_aabb: Aabb3d,
    local_bound_center: [f32; 3],
    local_bound_radius: f32,
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

impl MeshCollider3d {
    /// Builds a [`MeshCollider3d`] from CPU mesh geometry.
    #[must_use]
    pub fn from_mesh(mesh: &MeshData3d) -> Self {
        let local_aabb = Aabb3d::from_mesh(mesh).unwrap_or(Aabb3d {
            min: [0.0; 3],
            max: [0.0; 3],
        });
        let (local_bound_center, local_bound_radius) = mesh.bounding_sphere();
        let positions = mesh.vertices.iter().map(|v| v.position).collect();
        let indices = mesh.indices.clone();
        Self {
            local_aabb,
            local_bound_center,
            local_bound_radius,
            positions,
            indices,
        }
    }

    /// Precomputed local-space bounding box.
    #[must_use]
    pub const fn local_aabb(&self) -> Aabb3d {
        self.local_aabb
    }

    /// Precomputed local-space bounding sphere `(center, radius)`.
    #[must_use]
    pub const fn local_bounding_sphere(&self) -> ([f32; 3], f32) {
        (self.local_bound_center, self.local_bound_radius)
    }

    /// Number of triangles stored in this collider.
    #[must_use]
    pub fn triangle_count(&self) -> u32 {
        u32::try_from(self.indices.len() / 3).unwrap_or(u32::MAX)
    }
}

/// Geometric ray intersection result in camera-relative-safe `f64` world coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RayHit3d {
    /// Non-negative hit distance along the ray in world meters.
    pub distance: f32,
    /// Double-precision world-space intersection point (`ray.point_at(distance)`).
    pub point_world: [f64; 3],
    /// Unit surface normal in world space (oriented to face the incoming ray on back-face hits).
    pub normal_world: [f32; 3],
    /// Zero-based triangle index in the mesh, or [`ANALYTIC_TRIANGLE_INDEX`] for analytic shapes.
    pub triangle_index: u32,
    /// Barycentric `(u, v)` coordinates inside the hit triangle (`w = 1 - u - v`), or `[0, 0]`.
    pub barycentric: [f32; 2],
    /// `true` when the ray struck the back face of a `double_sided` surface.
    pub back_face: bool,
}

/// Identifies which entry in [`Scene3d`] was picked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PickTarget3d {
    /// Regular item at `Scene3d::items[item_index]`.
    Item {
        /// Zero-based index into [`Scene3d::items`].
        item_index: u32,
    },
    /// Hardware-instanced item at `Scene3d::instanced_batches[batch_index].instances[instance_index]`.
    Instance {
        /// Zero-based index into [`Scene3d::instanced_batches`].
        batch_index: u32,
        /// Zero-based index into [`crate::InstancedBatch3d::instances`].
        instance_index: u32,
    },
    /// Hardware-instanced 3D destruction debris chunk prepared by [`crate::DebrisBatchPool3d`].
    ///
    /// Pass this target to [`crate::DebrisBatchPool3d::resolve_cpu_pick`] (or
    /// `pool.accepted_piece_key(admitted_index)`) to obtain `Some(PieceKey)` for authoritative
    /// structural/rubble chunks or `None` for local cosmetic shards.
    Debris {
        /// Zero-based debris draw bucket index (`(material_slot << 1) | lod`, `0..16`).
        bucket_index: u32,
        /// Admitted chunk index inside [`crate::DebrisBatchPool3d`] (`0..2_048`).
        admitted_index: u32,
    },
}

impl PickTarget3d {
    /// Returns `true` when this target belongs to a 3D destruction debris chunk.
    #[must_use]
    pub const fn is_debris(&self) -> bool {
        matches!(self, Self::Debris { .. })
    }
}

/// Result of picking a [`Scene3d`] object with a world-space [`Ray3d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScenePickHit3d {
    /// Which scene item or instanced batch element was struck.
    pub target: PickTarget3d,
    /// Mesh handle belonging to the struck item/batch.
    pub mesh: MeshHandle3d,
    /// Exact surface intersection details (`f64` world point, normal, distance, triangle).
    pub hit: RayHit3d,
}

impl Camera3d {
    /// Builds a world-space picking [`Ray3d`] from normalized device coordinates
    /// (`ndc_x in [-1, 1]` left-to-right, `ndc_y in [-1, 1]` bottom-to-top) and viewport `aspect`.
    #[must_use]
    pub fn ndc_to_ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> Ray3d {
        self.ndc_to_ray_with_projection(ndc_x, ndc_y, aspect, ProjectionMode3d::Perspective)
    }

    /// Builds a world-space picking [`Ray3d`] from normalized device coordinates for `mode`
    /// (`Perspective` diverging rays vs `Orthographic` / `Oblique2p5d` parallel rays whose origins
    /// vary across the near clip plane).
    #[must_use]
    pub fn ndc_to_ray_with_projection(
        &self,
        ndc_x: f32,
        ndc_y: f32,
        aspect: f32,
        mode: ProjectionMode3d,
    ) -> Ray3d {
        let nx = if ndc_x.is_finite() {
            f64::from(ndc_x)
        } else {
            0.0
        };
        let ny = if ndc_y.is_finite() {
            f64::from(ndc_y)
        } else {
            0.0
        };
        let clean_aspect = if aspect.is_finite() {
            aspect.clamp(0.05, 100.0)
        } else {
            1.0
        };
        let to_dvec3 = |v: Vec3| glam::DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
        let norm_dvec3_to_f32 = |d: glam::DVec3, fallback: Vec3| -> Vec3 {
            let max_abs = d.abs().max_element();
            if !max_abs.is_finite() || max_abs <= 0.0 {
                return fallback;
            }
            let scaled = d / max_abs;
            let len = scaled.length();
            if !len.is_finite() || len <= 0.0 {
                return fallback;
            }
            let u = scaled / len;
            #[allow(clippy::cast_possible_truncation)]
            Vec3::new(u.x as f32, u.y as f32, u.z as f32)
        };
        match mode {
            ProjectionMode3d::Perspective => {
                let (right, up, forward) = self.basis_vectors();
                let (tan_x, tan_y) = self.frustum_tangents(clean_aspect);
                let raw_d = to_dvec3(forward)
                    + to_dvec3(right) * (nx * f64::from(tan_x))
                    + to_dvec3(up) * (ny * f64::from(tan_y));
                let dir = norm_dvec3_to_f32(raw_d, forward);
                Ray3d {
                    origin_world: self.position_world,
                    direction: dir.to_array(),
                }
            }
            ProjectionMode3d::Orthographic { vertical_size } => {
                let (right, up, forward) = self.basis_vectors();
                let (near, _far) = self.safe_clip_planes();
                let half_h = 0.5
                    * f64::from(ProjectionMode3d::sanitized_ortho_vertical_size(
                        vertical_size,
                    ));
                let half_w = half_h * f64::from(clean_aspect);
                let rel_origin = to_dvec3(right) * (nx * half_w)
                    + to_dvec3(up) * (ny * half_h)
                    + to_dvec3(forward) * f64::from(near);
                Ray3d {
                    origin_world: [
                        self.position_world[0] + rel_origin.x,
                        self.position_world[1] + rel_origin.y,
                        self.position_world[2] + rel_origin.z,
                    ],
                    direction: forward.to_array(),
                }
            }
            ProjectionMode3d::Oblique2p5d {
                vertical_size,
                height_range_meters,
            } => {
                let (v_size, h_range) =
                    ProjectionMode3d::sanitized_oblique_params(vertical_size, height_range_meters);
                let half_h = 0.5 * f64::from(v_size);
                let half_w = half_h * f64::from(clean_aspect);
                let reach_m = 2.0 * f64::from(h_range);
                let near_m = half_h + reach_m;
                let (rel_target, r_east, f_north) = self.oblique_ground_frame();
                let s_south = -to_dvec3(f_north);
                let x0 = nx * half_w;
                let y0 = 0.5 * (ny * half_h + near_m);
                let z0 = 0.5 * (near_m - ny * half_h);
                let rel_origin = to_dvec3(rel_target)
                    + to_dvec3(r_east) * x0
                    + glam::DVec3::Y * y0
                    + s_south * z0;
                let dir = (-Vec3::Y + f_north).normalize_or(Vec3::NEG_Z);
                Ray3d {
                    origin_world: [
                        self.position_world[0] + rel_origin.x,
                        self.position_world[1] + rel_origin.y,
                        self.position_world[2] + rel_origin.z,
                    ],
                    direction: dir.to_array(),
                }
            }
        }
    }

    /// Builds a world-space picking [`Ray3d`] from top-left screen pixel coordinates
    /// (`pixel_x in [0, viewport_width]`, `pixel_y in [0, viewport_height]`).
    ///
    /// Follows WebGPU/Vulkan/GL fragment convention where pixel `(x, y)` has center
    /// `(x + 0.5, y + 0.5)`.
    #[must_use]
    pub fn screen_pixel_to_ray(
        &self,
        pixel_x: f32,
        pixel_y: f32,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Ray3d {
        self.screen_pixel_to_ray_with_projection(
            pixel_x,
            pixel_y,
            viewport_width,
            viewport_height,
            ProjectionMode3d::Perspective,
        )
    }

    /// Builds a world-space picking [`Ray3d`] from top-left screen pixel coordinates for `mode`.
    #[must_use]
    pub fn screen_pixel_to_ray_with_projection(
        &self,
        pixel_x: f32,
        pixel_y: f32,
        viewport_width: u32,
        viewport_height: u32,
        mode: ProjectionMode3d,
    ) -> Ray3d {
        // Positive u32 pixel counts round cleanly through f64 -> f32 without u16::MAX truncation.
        #[allow(clippy::cast_possible_truncation)]
        let w = (f64::from(viewport_width.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let h = (f64::from(viewport_height.max(1)) as f32).max(1.0);
        let ndc_x = (pixel_x / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (pixel_y / h) * 2.0;
        self.ndc_to_ray_with_projection(ndc_x, ndc_y, w / h, mode)
    }

    /// Projects an `f64` world-space point into top-left viewport pixel coordinates and WebGPU
    /// `[0, 1]` NDC depth: `Some([pixel_x, pixel_y, ndc_z])`, or `None` if behind the camera.
    ///
    /// Exact camera-relative inverse of [`Camera3d::screen_pixel_to_ray`].
    #[must_use]
    pub fn project_world_to_screen(
        &self,
        world_pos: [f64; 3],
        viewport_width: u32,
        viewport_height: u32,
    ) -> Option<[f32; 3]> {
        self.project_world_to_screen_with_projection(
            world_pos,
            viewport_width,
            viewport_height,
            ProjectionMode3d::Perspective,
        )
    }

    /// Projects an `f64` world-space point into top-left viewport pixel coordinates and WebGPU
    /// `[0, 1]` NDC depth for `mode`: `Some([pixel_x, pixel_y, ndc_z])`, or `None` if clipped by
    /// the active camera's `[near, far]` depth volume (`clip.w <= 0`, `ndc_z < 0`, or `ndc_z > 1`)
    /// across [`ProjectionMode3d::Perspective`], [`ProjectionMode3d::Orthographic`], and
    /// [`ProjectionMode3d::Oblique2p5d`].
    #[must_use]
    pub fn project_world_to_screen_with_projection(
        &self,
        world_pos: [f64; 3],
        viewport_width: u32,
        viewport_height: u32,
        mode: ProjectionMode3d,
    ) -> Option<[f32; 3]> {
        if !world_pos.iter().all(|c| c.is_finite())
            || !self.position_world.iter().all(|c| c.is_finite())
        {
            return None;
        }
        let w_d = f64::from(viewport_width.max(1));
        let h_d = f64::from(viewport_height.max(1));
        let rel_d = glam::DVec4::new(
            world_pos[0] - self.position_world[0],
            world_pos[1] - self.position_world[1],
            world_pos[2] - self.position_world[2],
            1.0,
        );
        let clip = self.view_proj_camera_relative_f64(w_d / h_d, mode) * rel_d;
        if !clip.w.is_finite() || clip.w <= 1.0e-9 {
            return None;
        }
        let inv_w = 1.0 / clip.w;
        let ndc_x = clip.x * inv_w;
        let ndc_y = clip.y * inv_w;
        let ndc_z = clip.z * inv_w;
        if !ndc_z.is_finite()
            || !ndc_x.is_finite()
            || !ndc_y.is_finite()
            || ndc_z < -1.0e-6
            || ndc_z > 1.0 + 1.0e-6
        {
            return None;
        }
        let pixel_x_d = (ndc_x * 0.5 + 0.5) * w_d;
        let pixel_y_d = (0.5 - ndc_y * 0.5) * h_d;
        #[allow(clippy::cast_possible_truncation)]
        let (pixel_x, pixel_y, ndc_z_f32) = (
            pixel_x_d as f32,
            pixel_y_d as f32,
            ndc_z.clamp(0.0, 1.0) as f32,
        );
        if !pixel_x.is_finite() || !pixel_y.is_finite() || !ndc_z_f32.is_finite() {
            return None;
        }
        Some([pixel_x, pixel_y, ndc_z_f32])
    }
}

/// Slab-method ray-AABB intersection in local space.
///
/// Returns `Some((t_enter, t_exit))` clamped to `[0.0, max_t]` when the ray intersects `aabb`,
/// safely handling rays parallel to any slab axis without producing `NaN`.
#[must_use]
pub fn ray_intersect_aabb_local(
    origin: Vec3,
    dir: Vec3,
    aabb: Aabb3d,
    max_t: f32,
) -> Option<(f32, f32)> {
    if !origin.is_finite() || !dir.is_finite() || !max_t.is_finite() || max_t < 0.0 {
        return None;
    }
    for axis in 0..3 {
        if !aabb.min[axis].is_finite()
            || !aabb.max[axis].is_finite()
            || aabb.min[axis] > aabb.max[axis]
        {
            return None;
        }
    }
    let mut t_min = 0.0_f32;
    let mut t_max = max_t.max(0.0);
    let o = origin.to_array();
    let d = dir.to_array();
    for axis in 0..3 {
        let da = d[axis];
        if da.abs() < 1e-12 {
            if o[axis] < aabb.min[axis] || o[axis] > aabb.max[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / da;
            let mut t0 = (aabb.min[axis] - o[axis]) * inv;
            let mut t1 = (aabb.max[axis] - o[axis]) * inv;
            if !t0.is_finite() || !t1.is_finite() {
                return None;
            }
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_max = t_max.min(t1);
            if t_max < t_min {
                return None;
            }
        }
    }
    Some((t_min, t_max))
}

fn try_normalize_ray_dir_f64(dir: [f32; 3]) -> Option<(Vec3, glam::DVec3)> {
    if !dir.iter().all(|v| v.is_finite()) {
        return None;
    }
    let raw = glam::DVec3::new(f64::from(dir[0]), f64::from(dir[1]), f64::from(dir[2]));
    let max_abs = raw.abs().max_element();
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return None;
    }
    let scaled = raw / max_abs;
    let len = scaled.length();
    if !len.is_finite() || len <= 0.0 {
        return None;
    }
    let dn = scaled / len;
    #[allow(clippy::cast_possible_truncation)]
    let vf = Vec3::new(dn.x as f32, dn.y as f32, dn.z as f32);
    if !vf.is_finite() {
        return None;
    }
    Some((vf, dn))
}

fn ray_intersect_aabb_local_f64(
    origin: glam::DVec3,
    dir: glam::DVec3,
    aabb: Aabb3d,
    max_t: f64,
) -> Option<(f64, f64)> {
    if !origin.is_finite() || !dir.is_finite() || !max_t.is_finite() || max_t < 0.0 {
        return None;
    }
    for axis in 0..3 {
        if !aabb.min[axis].is_finite()
            || !aabb.max[axis].is_finite()
            || aabb.min[axis] > aabb.max[axis]
        {
            return None;
        }
    }
    let mut t_min = 0.0_f64;
    let mut t_max = max_t.max(0.0);
    let o = origin.to_array();
    let d = dir.to_array();
    for axis in 0..3 {
        let da = d[axis];
        let lo = f64::from(aabb.min[axis]);
        let hi = f64::from(aabb.max[axis]);
        if da.abs() < 1e-18 {
            if o[axis] < lo || o[axis] > hi {
                return None;
            }
        } else {
            let inv = 1.0 / da;
            let mut t0 = (lo - o[axis]) * inv;
            let mut t1 = (hi - o[axis]) * inv;
            if !t0.is_finite() || !t1.is_finite() {
                return None;
            }
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_max = t_max.min(t1);
            if t_max < t_min {
                return None;
            }
        }
    }
    Some((t_min, t_max))
}

fn ray_intersect_triangle_local_f64(
    origin: glam::DVec3,
    dir: glam::DVec3,
    v0: glam::DVec3,
    v1: glam::DVec3,
    v2: glam::DVec3,
    double_sided: bool,
    max_t: f64,
) -> Option<(f64, [f32; 2], glam::DVec3, bool)> {
    const EPS: f64 = 1e-12;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if !double_sided && det < EPS {
        return None;
    }
    if det.abs() < EPS {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(-1e-9..=1.0 + 1e-9).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < -1e-9 || u + v > 1.0 + 1e-9 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if !(0.0..=max_t).contains(&t) {
        return None;
    }
    let back_face = det < 0.0;
    let geo_n = e1.cross(e2).try_normalize().unwrap_or(glam::DVec3::Y);
    let oriented_n = if back_face { -geo_n } else { geo_n };
    #[allow(clippy::cast_possible_truncation)]
    let bary = [u.clamp(0.0, 1.0) as f32, v.clamp(0.0, 1.0) as f32];
    Some((t, bary, oriented_n, back_face))
}

/// Intersects a world-space [`Ray3d`] with a world-space sphere in camera-relative-safe `f64` math.
#[must_use]
pub fn ray_intersect_sphere(
    ray: &Ray3d,
    center_world: [f64; 3],
    radius: f32,
    max_distance: f32,
) -> Option<RayHit3d> {
    let eff_max_distance = sanitize_pick_max_distance_3d(max_distance)?;
    if !radius.is_finite()
        || radius <= 0.0
        || !center_world.iter().all(|v| v.is_finite())
        || !ray.origin_world.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let (dir, dir_d) = try_normalize_ray_dir_f64(ray.direction)?;
    // Hearn-Baker orthogonal projection in `f64` eliminates `b^2 - c` catastrophic cancellation
    // when `|origin - center| >> radius` (e.g., 32 km..100 km) while staying bit-identical across shifts.
    let oc_d = glam::DVec3::new(
        ray.origin_world[0] - center_world[0],
        ray.origin_world[1] - center_world[1],
        ray.origin_world[2] - center_world[2],
    );
    let r_d = f64::from(radius);
    let b = oc_d.dot(dir_d);
    let perp_d = oc_d - dir_d * b;
    let disc = r_d * r_d - perp_d.length_squared();
    if !disc.is_finite() || disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let t_near = -b - sqrt_d;
    let t_far = -b + sqrt_d;
    let (t_d, back_face) = if t_near >= 0.0 {
        (t_near, false)
    } else if t_far >= 0.0 {
        (t_far, true)
    } else {
        return None;
    };
    if !t_d.is_finite() || t_d > f64::from(eff_max_distance) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let t = t_d as f32;
    if !(0.0..=eff_max_distance).contains(&t) {
        return None;
    }
    let rel_hit_d = oc_d + dir_d * t_d;
    let hit_len = rel_hit_d.length();
    let mut normal = if hit_len.is_finite() && hit_len > 1e-12 {
        let nd = rel_hit_d / hit_len;
        #[allow(clippy::cast_possible_truncation)]
        Vec3::new(nd.x as f32, nd.y as f32, nd.z as f32)
    } else {
        -dir
    };
    if back_face {
        normal = -normal;
    }
    Some(RayHit3d {
        distance: t,
        point_world: ray.point_at(t_d),
        normal_world: normal.to_array(),
        triangle_index: ANALYTIC_TRIANGLE_INDEX,
        barycentric: [0.0, 0.0],
        back_face,
    })
}

/// Intersects a world-space [`Ray3d`] with an infinite plane defined by `plane_point_world` and
/// `plane_normal` (essential for Studio XZ/XY/YZ translation & rotation gizmos).
#[must_use]
pub fn ray_intersect_plane(
    ray: &Ray3d,
    plane_point_world: [f64; 3],
    plane_normal: [f32; 3],
    double_sided: bool,
    max_distance: f32,
) -> Option<RayHit3d> {
    let eff_max_distance = sanitize_pick_max_distance_3d(max_distance)?;
    if !plane_point_world.iter().all(|v| v.is_finite())
        || !ray.origin_world.iter().all(|v| v.is_finite())
        || !plane_normal.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let (_dir, dir_d) = try_normalize_ray_dir_f64(ray.direction)?;
    let n = normalize_vec3_f64_or_picking(plane_normal, Vec3::Y);
    let n_d = if plane_normal.iter().all(|v| v.is_finite()) {
        let raw = glam::DVec3::new(
            f64::from(plane_normal[0]),
            f64::from(plane_normal[1]),
            f64::from(plane_normal[2]),
        );
        let max_abs = raw.abs().max_element();
        if max_abs > 1e-12 {
            (raw / max_abs).try_normalize().unwrap_or(glam::DVec3::Y)
        } else {
            glam::DVec3::Y
        }
    } else {
        glam::DVec3::Y
    };
    let denom_d = dir_d.dot(n_d);
    if !denom_d.is_finite() || denom_d.abs() < 1e-7 {
        return None;
    }
    let back_face = denom_d > 0.0;
    if back_face && !double_sided {
        return None;
    }
    let diff_d =
        glam::DVec3::from_array(plane_point_world) - glam::DVec3::from_array(ray.origin_world);
    let t_d = diff_d.dot(n_d) / denom_d;
    if !t_d.is_finite() || !(0.0..=f64::from(eff_max_distance)).contains(&t_d) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let t = t_d as f32;
    if !(0.0..=eff_max_distance).contains(&t) {
        return None;
    }
    let oriented_n = if back_face { -n } else { n };
    Some(RayHit3d {
        distance: t,
        point_world: ray.point_at(t_d),
        normal_world: oriented_n.to_array(),
        triangle_index: ANALYTIC_TRIANGLE_INDEX,
        barycentric: [0.0, 0.0],
        back_face,
    })
}

/// Exact Möller–Trumbore ray-triangle intersection in local mesh space.
///
/// Returns `Some((t_local, [u, v], geometric_normal, back_face))` for hits in `[0.0, max_t]`.
/// Front faces follow counter-clockwise `(v0, v1, v2)` winding matching WebGPU `FrontFace::Ccw`.
#[must_use]
pub fn ray_intersect_triangle_local(
    origin: Vec3,
    dir: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    double_sided: bool,
    max_t: f32,
) -> Option<(f32, [f32; 2], Vec3, bool)> {
    const EPS: f32 = 1e-7;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    // In RH CCW coordinates, det > 0 means ray approaches the front (+normal) side.
    if !double_sided && det < EPS {
        return None;
    }
    if det.abs() < EPS {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if !(0.0..=max_t).contains(&t) {
        return None;
    }
    let back_face = det < 0.0;
    let geo_n = e1.cross(e2).normalize_or(Vec3::Y);
    let oriented_n = if back_face { -geo_n } else { geo_n };
    Some((
        t,
        [u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)],
        oriented_n,
        back_face,
    ))
}

/// Exact ray-vs-transformed-mesh intersection using `f64` relative translation, local AABB
/// broad-phase culling, and Möller–Trumbore triangle narrow-phase intersection.
#[must_use]
pub fn ray_intersect_mesh(
    ray: &Ray3d,
    collider: &MeshCollider3d,
    position_world: [f64; 3],
    rotation_y_radians: f32,
    scale: [f32; 3],
    double_sided: bool,
    max_distance: f32,
) -> Option<RayHit3d> {
    if !rotation_y_radians.is_finite() || !scale.iter().all(|v| v.is_finite()) {
        return None;
    }
    let rot_scale =
        Mat4::from_rotation_y(rotation_y_radians) * Mat4::from_scale(Vec3::from_array(scale));
    ray_intersect_mesh_rot_scale(
        ray,
        collider,
        position_world,
        rot_scale,
        double_sided,
        max_distance,
    )
}

/// Exact ray-vs-quaternion-transformed-mesh intersection using `f64` relative translation
/// (`+100 km` bit-identical), arbitrary 3D tumbling orientation `rotation_quat` (`[x, y, z, w]`),
/// local AABB broad-phase culling, and Möller–Trumbore triangle narrow-phase intersection.
#[must_use]
pub fn ray_intersect_mesh_quat(
    ray: &Ray3d,
    collider: &MeshCollider3d,
    position_world: [f64; 3],
    rotation_quat: [f32; 4],
    scale: [f32; 3],
    double_sided: bool,
    max_distance: f32,
) -> Option<RayHit3d> {
    if !scale.iter().all(|v| v.is_finite()) {
        return None;
    }
    let q_norm = if rotation_quat.iter().all(|v| v.is_finite()) {
        let dq = glam::DVec4::new(
            f64::from(rotation_quat[0]),
            f64::from(rotation_quat[1]),
            f64::from(rotation_quat[2]),
            f64::from(rotation_quat[3]),
        );
        let max_abs = dq.abs().max_element();
        if max_abs.is_finite() && max_abs > 0.0 {
            let scaled = dq / max_abs;
            let len = scaled.length();
            if len.is_finite() && len > 0.0 {
                let dn = scaled / len;
                #[allow(clippy::cast_possible_truncation)]
                Quat::from_xyzw(dn.x as f32, dn.y as f32, dn.z as f32, dn.w as f32)
            } else {
                Quat::IDENTITY
            }
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };
    let rot_scale = Mat4::from_quat(q_norm) * Mat4::from_scale(Vec3::from_array(scale));
    ray_intersect_mesh_rot_scale(
        ray,
        collider,
        position_world,
        rot_scale,
        double_sided,
        max_distance,
    )
}

#[inline]
fn sanitize_pick_max_distance_3d(max_distance: f32) -> Option<f32> {
    if max_distance.is_nan() || max_distance <= 0.0 {
        None
    } else if max_distance == f32::INFINITY {
        Some(f32::MAX)
    } else {
        Some(max_distance)
    }
}

/// Exact ray-vs-linear-3x3-transformed-mesh intersection using `f64` relative translation
/// (`+100 km` bit-identical), arbitrary `3x3` orientation/non-uniform-scale/shear/mirrored basis
/// (`upper3x3(rot_scale)`), local AABB broad-phase culling, and Möller–Trumbore narrow-phase
/// intersection.
///
/// When `det(upper3x3) < 0.0` (mirrored negative scale), transforming the ray by `upper3x3^-1`
/// reflects world `FrontFace::Cw` triangles back into local `FrontFace::Ccw` `(p0, p1, p2)` order,
/// matching [`crate::Renderer3d`]'s `FrontFace::Cw` pipeline selection and preserving exact
/// `(tri[0], tri[1], tri[2])` barycentric coordinates.
#[must_use]
pub fn ray_intersect_mesh_rot_scale(
    ray: &Ray3d,
    collider: &MeshCollider3d,
    position_world: [f64; 3],
    rot_scale: Mat4,
    double_sided: bool,
    max_distance: f32,
) -> Option<RayHit3d> {
    let eff_max_distance = sanitize_pick_max_distance_3d(max_distance)?;
    if collider.indices.len() < 3
        || !position_world.iter().all(|v| v.is_finite())
        || !ray.origin_world.iter().all(|v| v.is_finite())
        || !rot_scale.is_finite()
    {
        return None;
    }
    let (world_dir, world_dir_d) = try_normalize_ray_dir_f64(ray.direction)?;
    // Subtract ray origin and object position in f64 and invert the 3x3 basis in f64 with
    // scale-normalized rank check so millimeter-authored (`1e-4`) and vista-scaled meshes stay pickable!
    let rel_origin_d =
        glam::DVec3::from_array(ray.origin_world) - glam::DVec3::from_array(position_world);
    let upper = Mat3::from_mat4(rot_scale);
    let c0 = glam::DVec3::new(
        f64::from(upper.x_axis.x),
        f64::from(upper.x_axis.y),
        f64::from(upper.x_axis.z),
    );
    let c1 = glam::DVec3::new(
        f64::from(upper.y_axis.x),
        f64::from(upper.y_axis.y),
        f64::from(upper.y_axis.z),
    );
    let c2 = glam::DVec3::new(
        f64::from(upper.z_axis.x),
        f64::from(upper.z_axis.y),
        f64::from(upper.z_axis.z),
    );
    let l0 = c0.length();
    let l1 = c1.length();
    let l2 = c2.length();
    if !l0.is_finite()
        || !l1.is_finite()
        || !l2.is_finite()
        || l0 < 1e-20
        || l1 < 1e-20
        || l2 < 1e-20
    {
        return None;
    }
    let upper_d = glam::DMat3::from_cols(c0, c1, c2);
    let det_d = upper_d.determinant();
    let vol_scale = l0 * l1 * l2;
    if !det_d.is_finite() || !vol_scale.is_finite() || det_d.abs() < 1e-12 * vol_scale {
        return None;
    }
    let inv_upper_d = upper_d.inverse();
    let local_origin_d = inv_upper_d * rel_origin_d;
    let local_dir_raw_d = inv_upper_d * world_dir_d;
    let local_dir_len_d = local_dir_raw_d.length();
    if !local_dir_len_d.is_finite() || local_dir_len_d < 1e-20 {
        return None;
    }
    let local_dir_d = local_dir_raw_d / local_dir_len_d;
    // Distance conversion: world_t = local_t / local_dir_len_d, so max_local_t = eff_max_distance * local_dir_len_d.
    let mut best_local_t_d = f64::from(eff_max_distance) * local_dir_len_d;
    if !best_local_t_d.is_finite() {
        best_local_t_d = f64::MAX * 0.5;
    }

    // Fast broad-phase local AABB rejection in exact `f64` (preserving sub-millimeter accuracy at 20,000+ km).
    let (aabb_enter_d, _) = ray_intersect_aabb_local_f64(
        local_origin_d,
        local_dir_d,
        collider.local_aabb,
        best_local_t_d,
    )?;
    if aabb_enter_d > best_local_t_d {
        return None;
    }

    // Note: `inv_upper` already reflects mirrored (`det < 0.0`, world `FrontFace::Cw`) rays back
    // into local `FrontFace::Ccw` `(p0, p1, p2)` winding; keeping `(p0, p1, p2)` unswapped matches
    // GPU `FrontFace::Cw` back-face culling and preserves `(tri[0], tri[1], tri[2])` barycentrics.
    let mut best: Option<(f64, [f32; 2], glam::DVec3, u32, bool)> = None;
    for (tri_i, tri) in collider.indices.as_chunks::<3>().0.iter().enumerate() {
        let Some(&p0) = collider
            .positions
            .get(usize::try_from(tri[0]).unwrap_or(usize::MAX))
        else {
            continue;
        };
        let Some(&p1) = collider
            .positions
            .get(usize::try_from(tri[1]).unwrap_or(usize::MAX))
        else {
            continue;
        };
        let Some(&p2) = collider
            .positions
            .get(usize::try_from(tri[2]).unwrap_or(usize::MAX))
        else {
            continue;
        };
        let v0 = glam::DVec3::new(f64::from(p0[0]), f64::from(p0[1]), f64::from(p0[2]));
        let v1 = glam::DVec3::new(f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2]));
        let v2 = glam::DVec3::new(f64::from(p2[0]), f64::from(p2[1]), f64::from(p2[2]));
        if let Some((t_local_d, bary, local_n_d, back_face)) = ray_intersect_triangle_local_f64(
            local_origin_d,
            local_dir_d,
            v0,
            v1,
            v2,
            double_sided,
            best_local_t_d,
        ) && if best.is_none() {
            t_local_d <= best_local_t_d
        } else {
            t_local_d < best_local_t_d
        } {
            best_local_t_d = t_local_d;
            let tri_u32 = u32::try_from(tri_i).unwrap_or(u32::MAX);
            best = Some((t_local_d, bary, local_n_d, tri_u32, back_face));
        }
    }

    let (t_local_d, barycentric, local_n_d, triangle_index, back_face) = best?;
    let world_t_d = t_local_d / local_dir_len_d;
    if !world_t_d.is_finite() || !(0.0..=f64::from(eff_max_distance)).contains(&world_t_d) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let world_t = world_t_d as f32;
    if !(0.0..=eff_max_distance).contains(&world_t) {
        return None;
    }
    let _ = world_dir;
    let world_n_raw_d = inv_upper_d.transpose() * local_n_d;
    let wn_max = world_n_raw_d.abs().max_element();
    let mut world_n = if wn_max.is_finite() && wn_max > 0.0 {
        (world_n_raw_d / wn_max)
            .try_normalize()
            .map(|u| {
                #[allow(clippy::cast_possible_truncation)]
                Vec3::new(u.x as f32, u.y as f32, u.z as f32)
            })
            .unwrap_or(-world_dir)
    } else {
        -world_dir
    };
    // Ensure normal faces the incoming ray even under mirrored scales.
    if world_n.dot(world_dir) > 0.0 {
        world_n = -world_n;
    }
    Some(RayHit3d {
        distance: world_t,
        point_world: ray.point_at(world_t_d),
        normal_world: world_n.to_array(),
        triangle_index,
        barycentric,
        back_face,
    })
}

/// Picks the closest struck [`Scene3d`] item or instanced batch element along `ray`.
///
/// Honors [`crate::Material3d::double_sided`] and resolves ties deterministically by
/// [`PickTarget3d`] ordering.
#[must_use]
pub fn pick_scene_3d<'a>(
    ray: &Ray3d,
    scene: &Scene3d,
    colliders: impl Fn(MeshHandle3d) -> Option<&'a MeshCollider3d>,
    max_distance: f32,
) -> Option<ScenePickHit3d> {
    pick_scene_with_debris_3d(ray, scene, None, colliders, max_distance)
}

/// Picks the closest struck [`Scene3d`] item, instanced batch element, or admitted 3D destruction
/// debris chunk (`debris`) along `ray`.
///
/// Resolve debris hits to `Option<PieceKey>` via [`crate::DebrisBatchPool3d::resolve_cpu_pick`]
/// (`Some(PieceKey)` for structural/rubble chunks, `None` for local cosmetic shards).
#[must_use]
pub fn pick_scene_with_debris_3d<'a>(
    ray: &Ray3d,
    scene: &Scene3d,
    debris: Option<(
        &DebrisBatchPool3d,
        &[DebrisMaterialEntry3d],
        &[DebrisChunkInput3d],
    )>,
    colliders: impl Fn(MeshHandle3d) -> Option<&'a MeshCollider3d>,
    max_distance: f32,
) -> Option<ScenePickHit3d> {
    let mut best: Option<ScenePickHit3d> = None;
    let mut best_dist = sanitize_pick_max_distance_3d(max_distance)?;

    for (item_i, item) in scene.items.iter().enumerate() {
        let Some(collider) = colliders(item.mesh) else {
            continue;
        };
        let rot_scale = scene.item_rot_scale_mat4(item_i);
        if let Some(hit) = ray_intersect_mesh_rot_scale(
            ray,
            collider,
            item.position_world,
            rot_scale,
            item.material.double_sided,
            best_dist,
        ) && if best.is_none() {
            hit.distance <= best_dist
        } else {
            hit.distance < best_dist
        } {
            best_dist = hit.distance;
            best = Some(ScenePickHit3d {
                target: PickTarget3d::Item {
                    item_index: u32::try_from(item_i).unwrap_or(u32::MAX),
                },
                mesh: item.mesh,
                hit,
            });
        }
    }

    for (batch_i, batch) in scene.instanced_batches.iter().enumerate() {
        let Some(collider) = colliders(batch.mesh) else {
            continue;
        };
        let batch_u32 = u32::try_from(batch_i).unwrap_or(u32::MAX);
        for (inst_i, inst) in batch.instances.iter().enumerate() {
            let rot_scale = scene.batch_instance_rot_scale_mat4(batch_i, inst_i);
            if let Some(hit) = ray_intersect_mesh_rot_scale(
                ray,
                collider,
                inst.position_world,
                rot_scale,
                batch.material.double_sided,
                best_dist,
            ) && if best.is_none() {
                hit.distance <= best_dist
            } else {
                hit.distance < best_dist
            } {
                best_dist = hit.distance;
                best = Some(ScenePickHit3d {
                    target: PickTarget3d::Instance {
                        batch_index: batch_u32,
                        instance_index: u32::try_from(inst_i).unwrap_or(u32::MAX),
                    },
                    mesh: batch.mesh,
                    hit,
                });
            }
        }
    }

    if let Some((pool, materials, chunks)) = debris {
        let buckets = pool.buckets();
        let admitted_len = u32::try_from(pool.accepted_count()).unwrap_or(0);
        for admitted_idx in 0..admitted_len {
            let Some(bucket_idx) = pool.accepted_bucket_index(admitted_idx) else {
                continue;
            };
            let Ok(b_usize) = usize::try_from(bucket_idx) else {
                continue;
            };
            let Some(bucket) = buckets.get(b_usize) else {
                continue;
            };
            if bucket.visible_count == 0 {
                continue;
            }
            let Some(entry) = materials.get(usize::from(bucket.material_slot)) else {
                continue;
            };
            let Some(input_idx) = pool.accepted_input_index(admitted_idx) else {
                continue;
            };
            let Some(chunk) = chunks.get(usize::try_from(input_idx).unwrap_or(usize::MAX)) else {
                continue;
            };
            let mesh = if bucket.lod == 0 {
                entry.lod0_mesh
            } else {
                entry.lod1_mesh
            };
            let Some(collider) = colliders(mesh) else {
                continue;
            };
            let clean_s = |s: f32| -> f32 {
                if s.is_finite() {
                    s.clamp(0.01, 1.0e4)
                } else {
                    1.0
                }
            };
            let scale = [
                clean_s(chunk.scale[0]),
                clean_s(chunk.scale[1]),
                clean_s(chunk.scale[2]),
            ];
            if let Some(hit) = ray_intersect_mesh_quat(
                ray,
                collider,
                chunk.position_world,
                chunk.rotation_quat,
                scale,
                entry.material.double_sided,
                best_dist,
            ) && if best.is_none() {
                hit.distance <= best_dist
            } else {
                hit.distance < best_dist
            } {
                best_dist = hit.distance;
                best = Some(ScenePickHit3d {
                    target: PickTarget3d::Debris {
                        bucket_index: bucket_idx,
                        admitted_index: admitted_idx,
                    },
                    mesh,
                    hit,
                });
            }
        }
    }

    best
}

/// Returns **all** struck [`Scene3d`] items and instanced batch elements along `ray`, sorted
/// deterministically nearest-first (`distance`, then [`PickTarget3d`]).
///
/// Useful for cycle-picking through overlapping or transparent objects in Studio and MCP tools.
#[must_use]
pub fn pick_scene_all_3d<'a>(
    ray: &Ray3d,
    scene: &Scene3d,
    colliders: impl Fn(MeshHandle3d) -> Option<&'a MeshCollider3d>,
    max_distance: f32,
) -> Vec<ScenePickHit3d> {
    pick_scene_all_with_debris_3d(ray, scene, None, colliders, max_distance)
}

/// Returns **all** struck [`Scene3d`] items, instanced batch elements, and admitted 3D destruction
/// debris chunks (`debris`) along `ray`, sorted deterministically nearest-first (`distance`, then
/// [`PickTarget3d`]).
#[must_use]
pub fn pick_scene_all_with_debris_3d<'a>(
    ray: &Ray3d,
    scene: &Scene3d,
    debris: Option<(
        &DebrisBatchPool3d,
        &[DebrisMaterialEntry3d],
        &[DebrisChunkInput3d],
    )>,
    colliders: impl Fn(MeshHandle3d) -> Option<&'a MeshCollider3d>,
    max_distance: f32,
) -> Vec<ScenePickHit3d> {
    let Some(limit) = sanitize_pick_max_distance_3d(max_distance) else {
        return Vec::new();
    };
    let mut hits = Vec::new();

    for (item_i, item) in scene.items.iter().enumerate() {
        let Some(collider) = colliders(item.mesh) else {
            continue;
        };
        let rot_scale = scene.item_rot_scale_mat4(item_i);
        if let Some(hit) = ray_intersect_mesh_rot_scale(
            ray,
            collider,
            item.position_world,
            rot_scale,
            item.material.double_sided,
            limit,
        ) {
            hits.push(ScenePickHit3d {
                target: PickTarget3d::Item {
                    item_index: u32::try_from(item_i).unwrap_or(u32::MAX),
                },
                mesh: item.mesh,
                hit,
            });
        }
    }

    for (batch_i, batch) in scene.instanced_batches.iter().enumerate() {
        let Some(collider) = colliders(batch.mesh) else {
            continue;
        };
        let batch_u32 = u32::try_from(batch_i).unwrap_or(u32::MAX);
        for (inst_i, inst) in batch.instances.iter().enumerate() {
            let rot_scale = scene.batch_instance_rot_scale_mat4(batch_i, inst_i);
            if let Some(hit) = ray_intersect_mesh_rot_scale(
                ray,
                collider,
                inst.position_world,
                rot_scale,
                batch.material.double_sided,
                limit,
            ) {
                hits.push(ScenePickHit3d {
                    target: PickTarget3d::Instance {
                        batch_index: batch_u32,
                        instance_index: u32::try_from(inst_i).unwrap_or(u32::MAX),
                    },
                    mesh: batch.mesh,
                    hit,
                });
            }
        }
    }

    if let Some((pool, materials, chunks)) = debris {
        let buckets = pool.buckets();
        let admitted_len = u32::try_from(pool.accepted_count()).unwrap_or(0);
        for admitted_idx in 0..admitted_len {
            let Some(bucket_idx) = pool.accepted_bucket_index(admitted_idx) else {
                continue;
            };
            let Ok(b_usize) = usize::try_from(bucket_idx) else {
                continue;
            };
            let Some(bucket) = buckets.get(b_usize) else {
                continue;
            };
            if bucket.visible_count == 0 {
                continue;
            }
            let Some(entry) = materials.get(usize::from(bucket.material_slot)) else {
                continue;
            };
            let Some(input_idx) = pool.accepted_input_index(admitted_idx) else {
                continue;
            };
            let Some(chunk) = chunks.get(usize::try_from(input_idx).unwrap_or(usize::MAX)) else {
                continue;
            };
            let mesh = if bucket.lod == 0 {
                entry.lod0_mesh
            } else {
                entry.lod1_mesh
            };
            let Some(collider) = colliders(mesh) else {
                continue;
            };
            let clean_s = |s: f32| -> f32 {
                if s.is_finite() {
                    s.clamp(0.01, 1.0e4)
                } else {
                    1.0
                }
            };
            let scale = [
                clean_s(chunk.scale[0]),
                clean_s(chunk.scale[1]),
                clean_s(chunk.scale[2]),
            ];
            if let Some(hit) = ray_intersect_mesh_quat(
                ray,
                collider,
                chunk.position_world,
                chunk.rotation_quat,
                scale,
                entry.material.double_sided,
                limit,
            ) {
                hits.push(ScenePickHit3d {
                    target: PickTarget3d::Debris {
                        bucket_index: bucket_idx,
                        admitted_index: admitted_idx,
                    },
                    mesh,
                    hit,
                });
            }
        }
    }

    hits.sort_by(|a, b| {
        a.hit
            .distance
            .total_cmp(&b.hit.distance)
            .then_with(|| a.target.cmp(&b.target))
    });
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{generate_box, generate_ground_plane, generate_uv_sphere};
    use crate::renderer3d::{DrawItem3d, InstancedBatch3d, Material3d, MeshInstance3d};

    #[test]
    fn screen_pixel_to_ray_and_project_world_to_screen_are_exact_inverses() {
        let cam = Camera3d {
            position_world: [2.5, 3.0, 8.0],
            target_world: [-1.0, 0.75, -2.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 48.0_f32.to_radians(),
            near: 0.1,
            far: 200.0,
        };
        let (w, h) = (640u32, 360u32);
        for &(px, py) in &[
            (320.0, 180.0),
            (64.5, 42.5),
            (590.25, 310.75),
            (180.0, 290.0),
        ] {
            let ray = cam.screen_pixel_to_ray(px, py, w, h);
            let p_world = ray.point_at(12.5);
            let proj = cam
                .project_world_to_screen(p_world, w, h)
                .expect("point along forward ray must project in front of camera");
            assert!(
                (proj[0] - px).abs() < 1e-3 && (proj[1] - py).abs() < 1e-3,
                "roundtrip mismatch at ({px},{py}): got {proj:?}"
            );
            assert!(
                (0.0..=1.0).contains(&proj[2]),
                "ndc z out of range: {}",
                proj[2]
            );
        }
        // Point directly behind camera returns None.
        let behind = [2.5, 3.0, 20.0];
        assert!(cam.project_world_to_screen(behind, w, h).is_none());
    }

    #[test]
    fn analytic_sphere_plane_and_aabb_intersections_and_100km_invariance() {
        let shift = [100_000.0, -25_000.0, 100_000.0];
        let ray0 = Ray3d::new([0.0, 2.0, 6.0], [0.0, -0.25, -1.0]);
        let ray_far = Ray3d::new(
            [shift[0], 2.0 + shift[1], 6.0 + shift[2]],
            [0.0, -0.25, -1.0],
        );

        let s0 = ray_intersect_sphere(&ray0, [0.0, 0.5, 0.0], 1.0, 50.0).expect("sphere hit");
        let sf = ray_intersect_sphere(&ray_far, [shift[0], 0.5 + shift[1], shift[2]], 1.0, 50.0)
            .expect("far sphere hit");
        assert_eq!(s0.distance.to_bits(), sf.distance.to_bits());
        assert_eq!(s0.normal_world, sf.normal_world);
        assert_eq!(s0.triangle_index, ANALYTIC_TRIANGLE_INDEX);

        let p0 = ray_intersect_plane(&ray0, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], false, 50.0)
            .expect("ground plane hit");
        let pf = ray_intersect_plane(&ray_far, shift, [0.0, 1.0, 0.0], false, 50.0)
            .expect("far ground plane hit");
        assert_eq!(p0.distance.to_bits(), pf.distance.to_bits());
        assert!((p0.point_world[1]).abs() < 1e-5);
        assert!((pf.point_world[1] - shift[1]).abs() < 1e-5);

        // Single-sided plane viewed from underneath misses; double-sided hits with flipped normal.
        let up_ray = Ray3d::new([0.0, -2.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(
            ray_intersect_plane(&up_ray, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], false, 10.0).is_none()
        );
        let ds_hit = ray_intersect_plane(&up_ray, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], true, 10.0)
            .expect("double-sided underside hit");
        assert!(ds_hit.back_face);
        assert_eq!(ds_hit.normal_world, [0.0, -1.0, 0.0]);

        // Axis-aligned ray parallel to two AABB faces still intersects cleanly with no NaN.
        let aabb = Aabb3d {
            min: [-1.0, -1.0, -1.0],
            max: [1.0, 1.0, 1.0],
        };
        let (t0, t1) = ray_intersect_aabb_local(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, aabb, 20.0)
            .expect("axis-parallel AABB hit");
        assert!((t0 - 4.0).abs() < 1e-5 && (t1 - 6.0).abs() < 1e-5);
    }

    #[test]
    fn pick_scene_handles_items_instances_double_sided_and_100km_invariance() {
        let box_mesh = generate_box([0.5, 0.5, 0.5]);
        let sphere_mesh = generate_uv_sphere(0.6, 16, 12);
        let plane_mesh = generate_ground_plane(2.0, 2.0);
        let box_col = MeshCollider3d::from_mesh(&box_mesh);
        let sphere_col = MeshCollider3d::from_mesh(&sphere_mesh);
        let plane_col = MeshCollider3d::from_mesh(&plane_mesh);

        let build_scene = |offset: [f64; 3], plane_ds: bool| -> Scene3d {
            let mut plane_mat = Material3d::pbr([0.8, 0.8, 0.8], 0.0, 0.5);
            plane_mat.double_sided = plane_ds;
            Scene3d {
                camera: Camera3d {
                    position_world: [offset[0], offset[1] + 1.5, offset[2] + 6.0],
                    target_world: [offset[0], offset[1] + 0.5, offset[2]],
                    ..Camera3d::default()
                },
                items: vec![
                    DrawItem3d {
                        mesh: MeshHandle3d(0),
                        position_world: [offset[0], offset[1] + 0.5, offset[2] + 1.0],
                        rotation_y_radians: 0.45,
                        scale: [1.4, 1.0, 0.8],
                        material: Material3d::pbr([0.9, 0.2, 0.2], 0.1, 0.4),
                        casts_shadow: true,
                        skin_joint_base: None,
                    },
                    DrawItem3d {
                        mesh: MeshHandle3d(2),
                        position_world: [offset[0], offset[1] - 0.5, offset[2]],
                        rotation_y_radians: 0.0,
                        scale: [1.0, 1.0, 1.0],
                        material: plane_mat,
                        casts_shadow: false,
                        skin_joint_base: None,
                    },
                ],
                instanced_batches: vec![InstancedBatch3d {
                    mesh: MeshHandle3d(1),
                    material: Material3d::pbr([0.2, 0.9, 0.3], 0.1, 0.4),
                    casts_shadow: true,
                    instances: vec![
                        MeshInstance3d::new(
                            [offset[0] - 2.5, offset[1] + 0.5, offset[2]],
                            0.0,
                            [1.0, 1.0, 1.0],
                            [1.0, 1.0, 1.0],
                        ),
                        MeshInstance3d::new(
                            [offset[0], offset[1] + 0.5, offset[2] - 2.0],
                            0.0,
                            [1.0, 1.0, 1.0],
                            [1.0, 1.0, 1.0],
                        ),
                    ],
                }],
                ..Scene3d::default()
            }
        };

        let lookup = |h: MeshHandle3d| match h.0 {
            0 => Some(&box_col),
            1 => Some(&sphere_col),
            2 => Some(&plane_col),
            _ => None,
        };

        let near_scene = build_scene([0.0, 0.0, 0.0], false);
        let far_scene = build_scene([100_000.0, 0.0, 100_000.0], false);

        // Center ray hits rotated/scaled Item(0) first, and behind it Instance(0, 1)!
        let ray_near = near_scene.camera.screen_pixel_to_ray(160.0, 90.0, 320, 180);
        let ray_far = far_scene.camera.screen_pixel_to_ray(160.0, 90.0, 320, 180);

        let hit_near = pick_scene_3d(&ray_near, &near_scene, lookup, 100.0).expect("near hit");
        let hit_far = pick_scene_3d(&ray_far, &far_scene, lookup, 100.0).expect("far hit");
        assert_eq!(hit_near.target, PickTarget3d::Item { item_index: 0 });
        assert_eq!(hit_near.target, hit_far.target);
        assert_eq!(
            hit_near.hit.distance.to_bits(),
            hit_far.hit.distance.to_bits()
        );
        assert_eq!(hit_near.hit.normal_world, hit_far.hit.normal_world);
        assert_eq!(hit_near.hit.triangle_index, hit_far.hit.triangle_index);

        // pick_scene_all_3d returns both foreground box AND background instanced sphere in sorted order.
        let all_hits = pick_scene_all_3d(&ray_near, &near_scene, lookup, 100.0);
        assert!(
            all_hits.len() >= 2,
            "expected >= 2 collinear hits, got {}",
            all_hits.len()
        );
        assert_eq!(all_hits[0].target, PickTarget3d::Item { item_index: 0 });
        assert_eq!(
            all_hits[1].target,
            PickTarget3d::Instance {
                batch_index: 0,
                instance_index: 1,
            }
        );
        assert!(all_hits[0].hit.distance < all_hits[1].hit.distance);

        // Ray aimed directly at left instanced sphere hits Instance(0, 0).
        let proj_inst = near_scene
            .camera
            .project_world_to_screen([-2.5, 0.5, 0.0], 320, 180)
            .expect("instance projects on screen");
        let inst_ray = near_scene
            .camera
            .screen_pixel_to_ray(proj_inst[0], proj_inst[1], 320, 180);
        let inst_hit = pick_scene_3d(&inst_ray, &near_scene, lookup, 100.0).expect("inst hit");
        assert_eq!(
            inst_hit.target,
            PickTarget3d::Instance {
                batch_index: 0,
                instance_index: 0,
            }
        );

        // Underside ray against single-sided plane misses; double-sided plane hits with back_face=true.
        let under_ray = Ray3d::new([0.0, -2.0, 0.0], [0.0, 1.0, 0.0]);
        let ds_scene = build_scene([0.0, 0.0, 0.0], true);
        let single_under = pick_scene_3d(&under_ray, &near_scene, lookup, 10.0);
        assert!(
            !matches!(
                single_under.map(|h| h.target),
                Some(PickTarget3d::Item { item_index: 1 })
            ),
            "single-sided plane must cull underside ray"
        );
        let ds_under =
            pick_scene_3d(&under_ray, &ds_scene, lookup, 10.0).expect("ds underside hit");
        assert_eq!(ds_under.target, PickTarget3d::Item { item_index: 1 });
        assert!(ds_under.hit.back_face);
        assert!(ds_under.hit.normal_world[1] < -0.99);
    }

    #[test]
    fn quaternion_debris_ray_picking_resolves_piece_keys_and_is_100km_invariant() {
        use crate::culling::FrustumPlanes3d;
        use crate::debris3d::{
            Chunk3Input3d, DebrisBudget3d, DebrisClass3d, DebrisMaterialEntry3d, PieceKey,
            PieceState3d, generate_fractured_chunk_lod0, generate_fractured_chunk_lod1,
        };

        let lod0_col = MeshCollider3d::from_mesh(&generate_fractured_chunk_lod0([1.0, 1.0, 1.0]));
        let lod1_col = MeshCollider3d::from_mesh(&generate_fractured_chunk_lod1([1.0, 1.0, 1.0]));
        let h_lod0 = MeshHandle3d(10);
        let h_lod1 = MeshHandle3d(11);
        let lookup = |h: MeshHandle3d| -> Option<&MeshCollider3d> {
            match h.0 {
                10 => Some(&lod0_col),
                11 => Some(&lod1_col),
                _ => None,
            }
        };
        let mats = [DebrisMaterialEntry3d {
            material: Material3d::pbr([0.8, 0.78, 0.72], 0.0, 0.8),
            lod0_mesh: h_lod0,
            lod1_mesh: h_lod1,
        }];

        let struct_key = PieceKey::new(0x0001_0000_0000_0001, 42);
        let rubble_key = PieceKey::new(0x0002_0000_0000_0002, 7);
        let q_tumbled = Quat::from_euler(glam::EulerRot::YXZ, 0.65, -0.48, 0.92).to_array();

        let build_case = |off: [f64; 3]| {
            let scene = Scene3d {
                camera: Camera3d {
                    position_world: [off[0], off[1] + 2.0, off[2] + 8.0],
                    target_world: [off[0], off[1] + 1.5, off[2]],
                    up: [0.0, 1.0, 0.0],
                    fov_y_radians: 45.0_f32.to_radians(),
                    near: 0.1,
                    far: 200.0,
                },
                ..Scene3d::default()
            };
            let structural = Chunk3Input3d {
                key: struct_key,
                state: PieceState3d::Falling,
                position_world: [off[0] - 1.6, off[1] + 1.8, off[2]],
                rotation: q_tumbled,
                half_m: [0.55, 0.45, 0.50],
            }
            .to_unit_half_extent_debris_chunk(0, 0.0, 0.0, false)
            .expect("structural");
            let rubble = Chunk3Input3d {
                key: rubble_key,
                state: PieceState3d::Rubble,
                position_world: [off[0], off[1] + 0.7, off[2]],
                rotation: Quat::from_rotation_y(0.37).to_array(),
                half_m: [0.60, 0.40, 0.55],
            }
            .to_unit_half_extent_debris_chunk(0, 0.0, 0.0, false)
            .expect("rubble");
            let cosmetic = DebrisChunkInput3d {
                key: None,
                class: DebrisClass3d::CosmeticShard,
                material_slot: 0,
                position_world: [off[0] + 1.7, off[1] + 1.5, off[2]],
                rotation_quat: q_tumbled,
                scale: [0.50, 0.45, 0.50],
                tint: [1.0, 1.0, 1.0],
                bounding_radius_local: 3.0_f32.sqrt(),
            };
            let chunks = vec![cosmetic, rubble, structural];
            let frustum =
                FrustumPlanes3d::from_view_proj(scene.camera.view_proj_camera_relative(16.0 / 9.0));
            let mut pool = DebrisBatchPool3d::with_capacity(64);
            let budget = DebrisBudget3d::desktop_webgpu();
            let _ = pool.prepare_frame(&scene.camera, &frustum, mats.len(), &chunks, &budget, 0);
            (scene, pool, chunks)
        };

        let (near_scene, near_pool, near_chunks) = build_case([0.0, 0.0, 0.0]);
        let (far_scene, far_pool, far_chunks) = build_case([100_000.0, -5_000.0, 100_000.0]);

        for (target_near, target_far, expected_key) in [
            (
                [-1.6, 1.8, 0.0],
                [99_998.4, -4_998.2, 100_000.0],
                Some(struct_key),
            ),
            (
                [0.0, 0.7, 0.0],
                [100_000.0, -4_999.3, 100_000.0],
                Some(rubble_key),
            ),
            ([1.7, 1.5, 0.0], [100_001.7, -4_998.5, 100_000.0], None),
        ] {
            let px_n = near_scene
                .camera
                .project_world_to_screen(target_near, 320, 180)
                .expect("near screen");
            let px_f = far_scene
                .camera
                .project_world_to_screen(target_far, 320, 180)
                .expect("far screen");
            let ray_n = near_scene
                .camera
                .screen_pixel_to_ray(px_n[0], px_n[1], 320, 180);
            let ray_f = far_scene
                .camera
                .screen_pixel_to_ray(px_f[0], px_f[1], 320, 180);
            let hit_n = pick_scene_with_debris_3d(
                &ray_n,
                &near_scene,
                Some((&near_pool, &mats, &near_chunks)),
                lookup,
                100.0,
            )
            .expect("near debris hit");
            let hit_f = pick_scene_with_debris_3d(
                &ray_f,
                &far_scene,
                Some((&far_pool, &mats, &far_chunks)),
                lookup,
                100.0,
            )
            .expect("far debris hit");

            assert!(hit_n.target.is_debris());
            assert_eq!(hit_n.target, hit_f.target);
            assert_eq!(near_pool.resolve_cpu_pick(hit_n.target), expected_key);
            assert_eq!(far_pool.resolve_cpu_pick(hit_f.target), expected_key);
            assert_eq!(hit_n.hit.distance.to_bits(), hit_f.hit.distance.to_bits());
            assert_eq!(hit_n.hit.normal_world, hit_f.hit.normal_world);
            assert_eq!(hit_n.hit.triangle_index, hit_f.hit.triangle_index);
        }
    }

    #[test]
    fn orthographic_and_oblique_screen_rays_are_parallel_invert_exact_and_invariant_at_100km() {
        let shift = [100_000.0, -5_000.0, 100_000.0];
        let cam_near = Camera3d {
            position_world: [0.0, 2.2, 6.2],
            target_world: [0.0, 0.85, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.25,
            far: 60.0,
        };
        let cam_far = Camera3d {
            position_world: [
                cam_near.position_world[0] + shift[0],
                cam_near.position_world[1] + shift[1],
                cam_near.position_world[2] + shift[2],
            ],
            target_world: [
                cam_near.target_world[0] + shift[0],
                cam_near.target_world[1] + shift[1],
                cam_near.target_world[2] + shift[2],
            ],
            ..cam_near
        };
        let modes = [
            ProjectionMode3d::Orthographic { vertical_size: 9.0 },
            ProjectionMode3d::Oblique2p5d {
                vertical_size: 11.25,
                height_range_meters: 128.0,
            },
        ];
        for mode in modes {
            let center_ray =
                cam_near.screen_pixel_to_ray_with_projection(160.0, 90.0, 320, 180, mode);
            for (px, py) in [(16.5_f32, 12.5_f32), (160.0, 90.0), (299.5, 162.5)] {
                let ray_n = cam_near.screen_pixel_to_ray_with_projection(px, py, 320, 180, mode);
                let ray_f = cam_far.screen_pixel_to_ray_with_projection(px, py, 320, 180, mode);
                // Parallel direction across all pixels and bit-identical at +100 km!
                assert_eq!(ray_n.direction, center_ray.direction);
                assert_eq!(ray_n.direction, ray_f.direction);

                for t in [0.0_f64, 4.5, 18.0] {
                    let pt_n = ray_n.point_at(t);
                    let pt_f = ray_f.point_at(t);
                    let proj_n = cam_near
                        .project_world_to_screen_with_projection(pt_n, 320, 180, mode)
                        .expect("in-frustum ray point must project");
                    let proj_f = cam_far
                        .project_world_to_screen_with_projection(pt_f, 320, 180, mode)
                        .expect("in-frustum +100 km ray point must project");
                    assert!(
                        (proj_n[0] - px).abs() < 1e-3 && (proj_n[1] - py).abs() < 1e-3,
                        "mode {mode:?} roundtrip mismatch: got {:?}, expected ({px}, {py})",
                        proj_n
                    );
                    assert!(proj_n[2] >= -1e-5 && proj_n[2] <= 1.0 + 1e-5);
                    assert!(
                        (proj_n[0] - proj_f[0]).abs() < 1e-4
                            && (proj_n[1] - proj_f[1]).abs() < 1e-4
                            && (proj_n[2] - proj_f[2]).abs() < 1e-5,
                        "+100 km drift under {mode:?}: {proj_n:?} vs {proj_f:?}"
                    );
                }
            }
            // Point behind the near clip plane (t = -2.0 along ray) MUST be rejected!
            let behind = center_ray.point_at(-2.0);
            assert_eq!(
                cam_near.project_world_to_screen_with_projection(behind, 320, 180, mode),
                None,
                "point behind near plane must return None under {mode:?}"
            );
        }
    }

    #[test]
    fn mirrored_negative_scale_mesh_picking_preserves_front_face_and_barycentrics() {
        use crate::geometry::{MeshData3d, Vertex3d};

        // Single +Z-facing triangle `(0,0,0), (2,0,0), (0,2,0)` (local CCW `+Z` front face).
        let tri_mesh = MeshData3d {
            vertices: vec![
                Vertex3d {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    joints_packed: 0,
                    weights: [255, 0, 0, 0],
                },
                Vertex3d {
                    position: [2.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    joints_packed: 0,
                    weights: [255, 0, 0, 0],
                },
                Vertex3d {
                    position: [0.0, 2.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    joints_packed: 0,
                    weights: [255, 0, 0, 0],
                },
            ],
            indices: vec![0, 1, 2],
        };
        let collider = MeshCollider3d::from_mesh(&tri_mesh);

        // Under X-mirror `[-1, 1, 1]`, local `(u=0.25, v=0.5)` -> local `(0.5, 1.0, 0.0)` -> world `(-0.5, 1.0, 0.0)`.
        // Shooting from `+Z` (`[0, 0, -1]`) hits the `FrontFace::Cw` front face (`double_sided = false`),
        // whereas shooting from `-Z` (`[0, 0, +1]`) hits the back face and MUST return `None` when `double_sided = false`!
        let front_ray = Ray3d::new([-0.5, 1.0, 3.0], [0.0, 0.0, -1.0]);
        let hit = ray_intersect_mesh(
            &front_ray,
            &collider,
            [0.0, 0.0, 0.0],
            0.0,
            [-1.0, 1.0, 1.0],
            false,
            20.0,
        )
        .expect("single-sided mirrored [-1, 1, 1] front face must be pickable");
        assert!(!hit.back_face);
        assert!((hit.distance - 3.0).abs() < 1e-5);
        assert!((hit.normal_world[2] - 1.0).abs() < 1e-5);
        assert!(
            (hit.barycentric[0] - 0.25).abs() < 1e-5 && (hit.barycentric[1] - 0.5).abs() < 1e-5,
            "expected exact unswapped (u=0.25, v=0.5) barycentrics, got {:?}",
            hit.barycentric
        );

        let back_ray = Ray3d::new([-0.5, 1.0, -3.0], [0.0, 0.0, 1.0]);
        assert!(
            ray_intersect_mesh(
                &back_ray,
                &collider,
                [0.0, 0.0, 0.0],
                0.0,
                [-1.0, 1.0, 1.0],
                false,
                20.0,
            )
            .is_none(),
            "single-sided mirrored [-1, 1, 1] back face must be culled"
        );
        let ds_back_hit = ray_intersect_mesh(
            &back_ray,
            &collider,
            [0.0, 0.0, 0.0],
            0.0,
            [-1.0, 1.0, 1.0],
            true,
            20.0,
        )
        .expect("double-sided mirrored back face must hit");
        assert!(ds_back_hit.back_face);
        assert!((ds_back_hit.normal_world[2] + 1.0).abs() < 1e-5);
    }

    #[test]
    fn non_finite_max_distance_and_inf_transforms_reject_cleanly() {
        let ray = Ray3d::new([0.0, 0.0, 5.0], [0.0, 0.0, -1.0]);
        assert!(
            ray_intersect_sphere(&ray, [0.0, 0.0, 0.0], 1.0, f32::NAN).is_none(),
            "ray_intersect_sphere must reject NaN max_distance"
        );
        assert!(
            ray_intersect_sphere(&ray, [0.0, 0.0, 0.0], f32::INFINITY, f32::INFINITY).is_none(),
            "ray_intersect_sphere must reject infinite radius"
        );
        assert!(
            ray_intersect_plane(&ray, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], true, f32::NAN).is_none(),
            "ray_intersect_plane must reject NaN max_distance"
        );

        let box_mesh = crate::geometry::generate_box([1.0, 1.0, 1.0]);
        let col = MeshCollider3d::from_mesh(&box_mesh);
        assert!(
            ray_intersect_mesh_quat(
                &ray,
                &col,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [f32::NAN, 1.0, 1.0],
                true,
                20.0,
            )
            .is_none()
        );
        assert!(
            ray_intersect_mesh_rot_scale(
                &ray,
                &col,
                [0.0, 0.0, 0.0],
                Mat4::from_scale(Vec3::splat(f32::INFINITY)),
                true,
                f32::NAN,
            )
            .is_none()
        );
    }
}
