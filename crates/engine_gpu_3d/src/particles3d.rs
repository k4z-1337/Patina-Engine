//! Camera-relative `f64` 3D billboards, view-aligned ribbon trails, and deterministic fixed-tick
//! 3D particle pools rendered inside the Forward+ HDR MSAA pass.
//!
//! - **Camera-relative `f64` world positions:** billboards, trails, and particle emitters are
//!   authored in double-precision world space and translated relative to [`Camera3d::position_world`]
//!   before building `f32` quad vertices, preserving bit-exact rendering at `+100_000.0` m.
//! - **Depth-tested HDR MSAA compositing:** renders directly inside `forward_plus_hdr_3d` with
//!   `depth_write: false` and `CompareOp::LessEqual`, so particles occlude properly behind 3D
//!   geometry, inherit MSAA 4×/1×, and drive HDR Bloom when `color_hdr` exceeds `1.0`.
//! - **Zero-allocation fixed-tick determinism:** [`ParticlePool3d`] uses a fixed-width `u64`
//!   Xorshift64* PRNG and exposes [`ParticlePool3d::state_digest_u64`] matching bit-for-bit
//!   across 32-bit Wasm and 64-bit native targets.

use bytemuck::{Pod, Zeroable};
use engine_gpu::{VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode};
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::camera3d::{Camera3d, ProjectionMode3d};

/// Maximum billboard/trail quads emitted per frame into the per-frame `DynamicBufferRing`
/// (`1024` quads × `6` verts × `40` bytes = `245,760` bytes `<= 256 KiB`).
pub const MAX_BILLBOARD_QUADS_3D: u32 = 1024;

/// Blend mode for 3D billboards, particles, and ribbon trails.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BillboardBlend3d {
    /// Premultiplied alpha blending sorted back-to-front (smoke, dust, foliage, water, decals).
    #[default]
    Alpha,
    /// Additive HDR light/glow blending (fire, sparks, magic, trails; naturally triggers Bloom).
    Additive,
}

/// Camera-facing axis alignment for a [`Billboard3d`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BillboardOrientation3d {
    /// Full spherical billboard aligned to camera right and camera up axes.
    #[default]
    Spherical,
    /// Cylindrical Y-locked billboard facing the camera horizontally while staying upright (`+Y`).
    CylindricalY,
}

/// Procedural fragment shape evaluated by [`BILLBOARD_3D_WGSL`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BillboardShape3d {
    /// Crisp full quad (ideal for solid UI tags or hard-edged ribbons).
    SolidQuad,
    /// Smooth radial Gaussian-like soft disk (smoke, fire, orbs, soft aura).
    #[default]
    SoftDisk,
    /// Bright circular core with 4-point star flare (sparks, stars, hit flashes).
    SparkStar,
    /// Smooth hollow radial shockwave ring.
    Ring,
}

impl BillboardShape3d {
    #[must_use]
    const fn as_f32(self) -> f32 {
        match self {
            Self::SolidQuad => 0.0,
            Self::SoftDisk => 1.0,
            Self::SparkStar => 2.0,
            Self::Ring => 3.0,
        }
    }
}

/// One camera-facing 3D billboard quad in double-precision world coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Billboard3d {
    /// World-space center in `f64` meters.
    pub position_world: [f64; 3],
    /// World-space `[width, height]` in meters.
    pub size: [f32; 2],
    /// In-plane roll rotation in radians around the view axis.
    pub rotation_rad: f32,
    /// Linear HDR RGB color (`> 1.0` blooms) and opacity alpha (`0.0..=1.0`).
    pub color_hdr: [f32; 4],
    /// Spherical or cylindrical Y-axis camera alignment.
    pub orientation: BillboardOrientation3d,
    /// Procedural alpha/glow falloff profile.
    pub shape: BillboardShape3d,
    /// Alpha or additive HDR blending.
    pub blend: BillboardBlend3d,
}

impl Default for Billboard3d {
    fn default() -> Self {
        Self {
            position_world: [0.0, 0.0, 0.0],
            size: [0.5, 0.5],
            rotation_rad: 0.0,
            color_hdr: [1.0, 1.0, 1.0, 1.0],
            orientation: BillboardOrientation3d::Spherical,
            shape: BillboardShape3d::SoftDisk,
            blend: BillboardBlend3d::Alpha,
        }
    }
}

/// One control vertex along a view-aligned 3D [`RibbonTrail3d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrailPoint3d {
    /// World-space sample position in `f64` meters.
    pub position_world: [f64; 3],
    /// Full ribbon width in world meters at this point.
    pub width: f32,
    /// Linear HDR RGB color and opacity alpha at this point.
    pub color_hdr: [f32; 4],
}

/// View-aligned extruded 3D ribbon trail (weapon arcs, projectiles, vehicle contrails).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RibbonTrail3d {
    /// Ordered trail spine points (oldest to newest; requires `>= 2` points to emit quads).
    pub points: Vec<TrailPoint3d>,
    /// Alpha or additive HDR blending.
    pub blend: BillboardBlend3d,
    /// When `true`, softens cross-width ribbon edges with a smooth sine profile.
    pub soft_edges: bool,
}

/// Per-frame container of 3D billboards and ribbon trails submitted on [`crate::Scene3d::billboards`].
#[derive(Debug, Default, Clone, PartialEq)]
pub struct BillboardBatch3d {
    /// Individual camera-facing billboards / particle quads.
    pub quads: Vec<Billboard3d>,
    /// View-aligned extruded 3D ribbon trails.
    pub trails: Vec<RibbonTrail3d>,
}

impl BillboardBatch3d {
    /// Removes all queued billboards and trails.
    pub fn clear(&mut self) {
        self.quads.clear();
        self.trails.clear();
    }

    /// Returns `true` when no billboards or ribbon trails are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.quads.is_empty() && self.trails.is_empty()
    }

    /// Appends a single [`Billboard3d`] to the frame batch.
    pub fn push_billboard(&mut self, billboard: Billboard3d) {
        self.quads.push(billboard);
    }

    /// Appends a [`RibbonTrail3d`] to the frame batch.
    pub fn push_trail(&mut self, trail: RibbonTrail3d) {
        self.trails.push(trail);
    }

    /// Builds camera-relative GPU vertices `(alpha_verts, additive_verts)` up to `max_quads`
    /// assuming [`ProjectionMode3d::Perspective`].
    ///
    /// Alpha billboards are deterministically sorted back-to-front by planar depth; additive
    /// billboards preserve submission order.
    #[must_use]
    pub fn build_vertices(
        &self,
        camera: &Camera3d,
        max_quads: usize,
    ) -> (Vec<BillboardVertex3d>, Vec<BillboardVertex3d>) {
        self.build_vertices_with_projection(camera, ProjectionMode3d::Perspective, max_quads)
    }

    /// Projection-aware builder for camera-relative GPU vertices `(alpha_verts, additive_verts)`
    /// up to `max_quads` across [`ProjectionMode3d::Perspective`],
    /// [`ProjectionMode3d::Orthographic`], and [`ProjectionMode3d::Oblique2p5d`].
    #[must_use]
    pub fn build_vertices_with_projection(
        &self,
        camera: &Camera3d,
        projection: ProjectionMode3d,
        max_quads: usize,
    ) -> (Vec<BillboardVertex3d>, Vec<BillboardVertex3d>) {
        let is_perspective = matches!(projection, ProjectionMode3d::Perspective);
        let (cam_right, cam_up, cam_fwd) = match projection {
            ProjectionMode3d::Perspective | ProjectionMode3d::Orthographic { .. } => {
                camera.basis_vectors()
            }
            ProjectionMode3d::Oblique2p5d { .. } => {
                let (_, r_east, f_north) = camera.oblique_ground_frame();
                let parallel_fwd = (f_north - Vec3::Y).normalize_or(Vec3::NEG_Z);
                (r_east, Vec3::Y, parallel_fwd)
            }
        };
        let mut alpha_order: Vec<(usize, f64)> = Vec::new();
        let mut additive_indices: Vec<usize> = Vec::new();
        let cam_fwd_d = glam::DVec3::new(
            f64::from(cam_fwd.x),
            f64::from(cam_fwd.y),
            f64::from(cam_fwd.z),
        );
        let cam_pos_sort_d = glam::DVec3::from_array(camera.position_world);
        for (i, bb) in self.quads.iter().enumerate() {
            if !bb.position_world.iter().all(|c| c.is_finite()) {
                continue;
            }
            match bb.blend {
                BillboardBlend3d::Alpha => {
                    let rel_d = glam::DVec3::from_array(bb.position_world) - cam_pos_sort_d;
                    let planar_depth = rel_d.dot(cam_fwd_d);
                    alpha_order.push((
                        i,
                        if planar_depth.is_finite() {
                            planar_depth
                        } else {
                            0.0
                        },
                    ));
                }
                BillboardBlend3d::Additive => additive_indices.push(i),
            }
        }
        // Back-to-front deterministic sort for alpha quads.
        alpha_order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut alpha_verts = Vec::new();
        let mut additive_verts = Vec::new();
        let mut emitted_quads = 0usize;

        let sanitize_color_hdr = |c: [f32; 4]| -> [f32; 4] {
            [
                if c[0].is_finite() {
                    c[0].clamp(0.0, 1.0e5)
                } else {
                    0.0
                },
                if c[1].is_finite() {
                    c[1].clamp(0.0, 1.0e5)
                } else {
                    0.0
                },
                if c[2].is_finite() {
                    c[2].clamp(0.0, 1.0e5)
                } else {
                    0.0
                },
                if c[3].is_finite() {
                    c[3].clamp(0.0, 1.0)
                } else {
                    1.0
                },
            ]
        };
        let mut alpha_quad_items: Vec<(f64, usize, [BillboardVertex3d; 6])> = Vec::new();
        let mut next_alpha_seq = 0usize;
        let push_billboard_quad_verts = |bb: &Billboard3d| -> [BillboardVertex3d; 6] {
            let center = camera.relative_position(bb.position_world);
            let (base_r, base_u) = match bb.orientation {
                BillboardOrientation3d::Spherical => (cam_right, cam_up),
                BillboardOrientation3d::CylindricalY => {
                    let fwd_xz = if is_perspective {
                        let dx = camera.position_world[0] - bb.position_world[0];
                        let dz = camera.position_world[2] - bb.position_world[2];
                        let max_xz = dx.abs().max(dz.abs());
                        if max_xz.is_finite() && max_xz > 1e-12 {
                            let sx = dx / max_xz;
                            let sz = dz / max_xz;
                            let len = sx.hypot(sz);
                            if len.is_finite() && len > 0.0 {
                                #[allow(clippy::cast_possible_truncation)]
                                Vec3::new((sx / len) as f32, 0.0, (sz / len) as f32)
                            } else {
                                Vec3::new(-cam_fwd.x, 0.0, -cam_fwd.z).normalize_or(Vec3::Z)
                            }
                        } else {
                            Vec3::new(-cam_fwd.x, 0.0, -cam_fwd.z).normalize_or(Vec3::Z)
                        }
                    } else {
                        Vec3::new(-cam_fwd.x, 0.0, -cam_fwd.z).normalize_or(Vec3::Z)
                    };
                    let right_xz = Vec3::Y.cross(fwd_xz).normalize_or(cam_right);
                    (right_xz, Vec3::Y)
                }
            };
            let rot = if bb.rotation_rad.is_finite() {
                bb.rotation_rad
            } else {
                0.0
            };
            let (s, c) = rot.sin_cos();
            let sx = if bb.size[0].is_finite() {
                bb.size[0].clamp(0.001, 1.0e5)
            } else {
                0.1
            };
            let sy = if bb.size[1].is_finite() {
                bb.size[1].clamp(0.001, 1.0e5)
            } else {
                0.1
            };
            let axis_r = (base_r * c + base_u * s) * (sx * 0.5);
            let axis_u = (-base_r * s + base_u * c) * (sy * 0.5);

            let p00 = center - axis_r - axis_u;
            let p10 = center + axis_r - axis_u;
            let p11 = center + axis_r + axis_u;
            let p01 = center - axis_r + axis_u;
            let shape = bb.shape.as_f32();
            let col = sanitize_color_hdr(bb.color_hdr);

            let v00 = BillboardVertex3d {
                position: p00.to_array(),
                uv_shape: [0.0, 1.0, shape],
                color_hdr: col,
            };
            let v10 = BillboardVertex3d {
                position: p10.to_array(),
                uv_shape: [1.0, 1.0, shape],
                color_hdr: col,
            };
            let v11 = BillboardVertex3d {
                position: p11.to_array(),
                uv_shape: [1.0, 0.0, shape],
                color_hdr: col,
            };
            let v01 = BillboardVertex3d {
                position: p01.to_array(),
                uv_shape: [0.0, 0.0, shape],
                color_hdr: col,
            };
            [v00, v10, v11, v00, v11, v01]
        };

        for (i, depth) in alpha_order {
            if emitted_quads >= max_quads {
                break;
            }
            alpha_quad_items.push((
                depth,
                next_alpha_seq,
                push_billboard_quad_verts(&self.quads[i]),
            ));
            next_alpha_seq += 1;
            emitted_quads += 1;
        }
        for i in additive_indices {
            if emitted_quads >= max_quads {
                break;
            }
            additive_verts.extend_from_slice(&push_billboard_quad_verts(&self.quads[i]));
            emitted_quads += 1;
        }

        // Extrude view-aligned ribbon trails.
        for trail in &self.trails {
            if trail.points.len() < 2 || emitted_quads >= max_quads {
                continue;
            }
            let mut valid_points: Vec<&TrailPoint3d> = Vec::with_capacity(trail.points.len());
            for pt in &trail.points {
                if !pt.position_world.iter().all(|c| c.is_finite()) {
                    continue;
                }
                if let Some(prev) = valid_points.last() {
                    let dp = glam::DVec3::from_array(pt.position_world)
                        - glam::DVec3::from_array(prev.position_world);
                    if !dp.is_finite() || dp.length_squared() <= 1.0e-12 {
                        continue;
                    }
                }
                valid_points.push(pt);
            }
            if valid_points.len() < 2 {
                continue;
            }
            let shape = if trail.soft_edges { 4.0 } else { 0.0 };
            let rel_pts: Vec<Vec3> = valid_points
                .iter()
                .map(|p| camera.relative_position(p.position_world))
                .collect();
            let seg_total = valid_points.len() - 1;
            #[allow(clippy::cast_precision_loss)]
            let inv_segs = 1.0 / (seg_total.max(1) as f64);
            let norm_dvec3_or = |d: glam::DVec3, fallback: Vec3| -> Vec3 {
                let max_abs = d.abs().max_element();
                if !max_abs.is_finite() || max_abs <= 1e-9 {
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
            let cam_pos_d = glam::DVec3::from_array(camera.position_world);
            let mut side_offsets = Vec::with_capacity(rel_pts.len());
            for i in 0..rel_pts.len() {
                let tangent_d = if i == 0 {
                    glam::DVec3::from_array(valid_points[1].position_world)
                        - glam::DVec3::from_array(valid_points[0].position_world)
                } else if i + 1 == rel_pts.len() {
                    glam::DVec3::from_array(valid_points[i].position_world)
                        - glam::DVec3::from_array(valid_points[i - 1].position_world)
                } else {
                    glam::DVec3::from_array(valid_points[i + 1].position_world)
                        - glam::DVec3::from_array(valid_points[i - 1].position_world)
                };
                let t_dir = norm_dvec3_or(tangent_d, cam_right);
                let to_cam = if is_perspective {
                    let to_cam_d =
                        cam_pos_d - glam::DVec3::from_array(valid_points[i].position_world);
                    norm_dvec3_or(to_cam_d, -cam_fwd)
                } else {
                    (-cam_fwd).normalize_or(Vec3::Z)
                };
                let side = t_dir
                    .cross(to_cam)
                    .try_normalize()
                    .unwrap_or_else(|| t_dir.cross(cam_up).normalize_or(cam_right));
                let pw = if valid_points[i].width.is_finite() {
                    valid_points[i].width.clamp(0.002, 1.0e5)
                } else {
                    0.05
                };
                side_offsets.push(side * (pw * 0.5));
            }

            for i in 0..seg_total {
                if emitted_quads >= max_quads {
                    break;
                }
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let u0 = ((i as f64) * inv_segs) as f32;
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let u1 = (((i + 1) as f64) * inv_segs) as f32;
                let p0_l = rel_pts[i] - side_offsets[i];
                let p0_r = rel_pts[i] + side_offsets[i];
                let p1_l = rel_pts[i + 1] - side_offsets[i + 1];
                let p1_r = rel_pts[i + 1] + side_offsets[i + 1];
                let c0 = sanitize_color_hdr(valid_points[i].color_hdr);
                let c1 = sanitize_color_hdr(valid_points[i + 1].color_hdr);

                let v0l = BillboardVertex3d {
                    position: p0_l.to_array(),
                    uv_shape: [u0, 0.0, shape],
                    color_hdr: c0,
                };
                let v0r = BillboardVertex3d {
                    position: p0_r.to_array(),
                    uv_shape: [u0, 1.0, shape],
                    color_hdr: c0,
                };
                let v1r = BillboardVertex3d {
                    position: p1_r.to_array(),
                    uv_shape: [u1, 1.0, shape],
                    color_hdr: c1,
                };
                let v1l = BillboardVertex3d {
                    position: p1_l.to_array(),
                    uv_shape: [u1, 0.0, shape],
                    color_hdr: c1,
                };
                let seg_verts = [v0l, v0r, v1r, v0l, v1r, v1l];
                match trail.blend {
                    BillboardBlend3d::Alpha => {
                        let mid_world_d = 0.5
                            * (glam::DVec3::from_array(valid_points[i].position_world)
                                + glam::DVec3::from_array(valid_points[i + 1].position_world));
                        let seg_depth = (mid_world_d - cam_pos_sort_d).dot(cam_fwd_d);
                        let clean_depth = if seg_depth.is_finite() {
                            seg_depth
                        } else {
                            0.0
                        };
                        alpha_quad_items.push((clean_depth, next_alpha_seq, seg_verts));
                        next_alpha_seq += 1;
                    }
                    BillboardBlend3d::Additive => {
                        additive_verts.extend_from_slice(&seg_verts);
                    }
                }
                emitted_quads += 1;
            }
        }
        // Unified deterministic back-to-front depth sort across all Alpha billboards and Alpha ribbon segments!
        alpha_quad_items.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        alpha_verts.reserve(alpha_quad_items.len() * 6);
        for (_, _, verts) in alpha_quad_items {
            alpha_verts.extend_from_slice(&verts);
        }

        (alpha_verts, additive_verts)
    }
}

/// GPU vertex for 3D billboards and ribbon trails (`40` bytes, `Pod`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct BillboardVertex3d {
    /// Camera-relative 3D world position.
    pub position: [f32; 3],
    /// `[u, v, shape_id]` (`0`=SolidQuad, `1`=SoftDisk, `2`=SparkStar, `3`=Ring, `4`=SoftRibbonEdge).
    pub uv_shape: [f32; 3],
    /// Linear HDR RGB color and opacity alpha.
    pub color_hdr: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<BillboardVertex3d>() == 40);
};

impl BillboardVertex3d {
    /// Vertex buffer layout matching [`BILLBOARD_3D_WGSL`] `@location(0..=2)`.
    #[must_use]
    pub fn layout() -> VertexBufferLayout {
        VertexBufferLayout {
            array_stride: 40,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: VertexFormat::Float32x4,
                },
            ],
        }
    }
}

/// Configuration for a deterministic fixed-tick 3D [`ParticlePool3d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParticleEmitter3dConfig {
    /// Emitter origin in double-precision world coordinates.
    pub origin_world: [f64; 3],
    /// Spawn radius around `origin_world` in meters.
    pub spawn_radius: f32,
    /// Primary emission cone axis (normalized automatically).
    pub direction: [f32; 3],
    /// Half-angle of the emission cone in radians (`0.0..=PI`).
    pub cone_half_angle_rad: f32,
    /// `[min_speed, max_speed]` in meters/second.
    pub speed_range: [f32; 2],
    /// Constant world-space acceleration (e.g. `[0.0, -9.81, 0.0]` or buoyant `[0.0, 2.5, 0.0]`).
    pub gravity: [f32; 3],
    /// Linear velocity damping factor per second (`>= 0.0`).
    pub drag: f32,
    /// `[min_lifetime_s, max_lifetime_s]` in seconds.
    pub lifetime_range_s: [f32; 2],
    /// `[start_size, end_size]` in world meters.
    pub size_range: [f32; 2],
    /// Starting linear HDR RGBA color.
    pub start_color_hdr: [f32; 4],
    /// Ending linear HDR RGBA color.
    pub end_color_hdr: [f32; 4],
    /// Procedural particle shape.
    pub shape: BillboardShape3d,
    /// Particle blend mode (`Alpha` or `Additive`).
    pub blend: BillboardBlend3d,
}

impl Default for ParticleEmitter3dConfig {
    fn default() -> Self {
        Self {
            origin_world: [0.0, 0.0, 0.0],
            spawn_radius: 0.15,
            direction: [0.0, 1.0, 0.0],
            cone_half_angle_rad: 0.45,
            speed_range: [1.5, 3.2],
            gravity: [0.0, -3.5, 0.0],
            drag: 0.4,
            lifetime_range_s: [0.6, 1.3],
            size_range: [0.22, 0.04],
            start_color_hdr: [2.4, 1.1, 0.25, 0.95],
            end_color_hdr: [0.9, 0.18, 0.04, 0.0],
            shape: BillboardShape3d::SoftDisk,
            blend: BillboardBlend3d::Additive,
        }
    }
}

/// One live simulated 3D particle inside [`ParticlePool3d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Particle3d {
    /// Current double-precision world position.
    pub position_world: [f64; 3],
    /// Current velocity in meters/second.
    pub velocity: [f32; 3],
    /// Elapsed age in seconds.
    pub age_s: f32,
    /// Total lifetime in seconds.
    pub lifetime_s: f32,
    /// Current in-plane roll angle in radians.
    pub rotation_rad: f32,
    /// Angular spin velocity in radians/second.
    pub spin_rad_s: f32,
}

const DEFAULT_NONZERO_SEED_3D: u64 = 0x9e37_79b9_7f4a_7c15;

fn finite_or_3d(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[derive(Deserialize)]
struct ParticlePool3dWire {
    config: ParticleEmitter3dConfig,
    max_particles: u32,
    rng_state: u64,
    tick: u64,
    particles: Vec<Particle3d>,
}

impl From<ParticlePool3dWire> for ParticlePool3d {
    fn from(wire: ParticlePool3dWire) -> Self {
        let cap = wire.max_particles.min(MAX_BILLBOARD_QUADS_3D);
        let cap_usize = usize::try_from(cap).unwrap_or(64);
        let particles: Vec<Particle3d> = wire
            .particles
            .into_iter()
            .filter(|p| {
                p.position_world.iter().all(|v| v.is_finite())
                    && p.velocity.iter().all(|v| v.is_finite())
                    && p.age_s.is_finite()
                    && p.lifetime_s.is_finite()
                    && p.lifetime_s > 0.0
                    && p.age_s < p.lifetime_s
                    && p.rotation_rad.is_finite()
                    && p.spin_rad_s.is_finite()
            })
            .take(cap_usize)
            .collect();
        let age_exact_s: Vec<f64> = particles.iter().map(|p| f64::from(p.age_s)).collect();
        Self {
            config: wire.config,
            max_particles: cap,
            rng_state: if wire.rng_state == 0 {
                DEFAULT_NONZERO_SEED_3D
            } else {
                wire.rng_state
            },
            tick: wire.tick,
            particles,
            age_exact_s,
        }
    }
}

/// Deterministic fixed-tick 3D particle emitter & pool using a fixed-width `u64` Xorshift64* PRNG.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "ParticlePool3dWire")]
pub struct ParticlePool3d {
    /// Emitter configuration.
    pub config: ParticleEmitter3dConfig,
    max_particles: u32,
    rng_state: u64,
    tick: u64,
    particles: Vec<Particle3d>,
    #[serde(skip)]
    age_exact_s: Vec<f64>,
}

impl PartialEq for ParticlePool3d {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.max_particles == other.max_particles
            && self.rng_state == other.rng_state
            && self.tick == other.tick
            && self.particles == other.particles
    }
}

impl ParticlePool3d {
    /// Creates a bounded deterministic [`ParticlePool3d`] with `seed` and `max_particles` cap.
    #[must_use]
    pub fn new(config: ParticleEmitter3dConfig, max_particles: u32, seed: u64) -> Self {
        let cap = max_particles.min(MAX_BILLBOARD_QUADS_3D);
        let safe_seed = if seed == 0 {
            DEFAULT_NONZERO_SEED_3D
        } else {
            seed
        };
        let cap_usize = usize::try_from(cap).unwrap_or(64);
        Self {
            config,
            max_particles: cap,
            rng_state: safe_seed,
            tick: 0,
            particles: Vec::with_capacity(cap_usize),
            age_exact_s: Vec::with_capacity(cap_usize),
        }
    }

    /// Number of currently active particles.
    #[must_use]
    pub fn active_count(&self) -> u32 {
        u32::try_from(self.particles.len()).unwrap_or(u32::MAX)
    }

    /// Total fixed simulation ticks stepped so far.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Read-only slice of live particles.
    #[must_use]
    pub fn particles(&self) -> &[Particle3d] {
        &self.particles
    }

    fn next_u64(&mut self) -> u64 {
        if self.rng_state == 0 {
            self.rng_state = DEFAULT_NONZERO_SEED_3D;
        }
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn next_unit_f32(&mut self) -> f32 {
        // Upper 24 bits -> exact uniform [0.0, 1.0) IEEE-754 mantissa across 32/64-bit targets.
        let top24 = u32::try_from(self.next_u64() >> 40).unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        let val = (top24 as f32) * (1.0 / 16_777_216.0);
        val
    }

    fn next_range(&mut self, lo: f32, hi: f32) -> f32 {
        let lo_f = finite_or_3d(lo, 0.0);
        let hi_f = finite_or_3d(hi, lo_f);
        let a = f64::from(lo_f.min(hi_f));
        let b = f64::from(lo_f.max(hi_f));
        let u = f64::from(self.next_unit_f32());
        let val = (a + (b - a) * u).clamp(-f64::from(f32::MAX), f64::from(f32::MAX));
        #[allow(clippy::cast_possible_truncation)]
        {
            val as f32
        }
    }

    /// Advances all live particles by `dt_s` seconds and spawns up to `emit_count` new particles.
    pub fn step_tick(&mut self, dt_s: f32, emit_count: u32) {
        let dt = if dt_s.is_finite() {
            dt_s.clamp(0.0, 0.25)
        } else {
            0.0
        };
        self.tick = self.tick.wrapping_add(1);
        let drag = if self.config.drag.is_finite() {
            self.config.drag.max(0.0)
        } else {
            0.0
        };
        let damp = (1.0 - drag * dt).clamp(0.0, 1.0);
        let grav = [
            finite_or_3d(self.config.gravity[0], 0.0),
            finite_or_3d(self.config.gravity[1], 0.0),
            finite_or_3d(self.config.gravity[2], 0.0),
        ];

        if self.age_exact_s.len() != self.particles.len() {
            self.age_exact_s = self.particles.iter().map(|p| f64::from(p.age_s)).collect();
        }
        let dt_d = f64::from(dt);
        let mut write = 0usize;
        for read in 0..self.particles.len() {
            let mut p = self.particles[read];
            let mut age_d = self.age_exact_s[read];
            if !p.age_s.is_finite()
                || !age_d.is_finite()
                || !p.lifetime_s.is_finite()
                || p.lifetime_s <= 0.0
            {
                continue;
            }
            age_d += dt_d;
            if !age_d.is_finite() || age_d >= f64::from(p.lifetime_s) {
                continue;
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                p.age_s = age_d as f32;
            }
            p.velocity[0] = (p.velocity[0] + grav[0] * dt) * damp;
            p.velocity[1] = (p.velocity[1] + grav[1] * dt) * damp;
            p.velocity[2] = (p.velocity[2] + grav[2] * dt) * damp;
            p.position_world[0] += f64::from(p.velocity[0]) * dt_d;
            p.position_world[1] += f64::from(p.velocity[1]) * dt_d;
            p.position_world[2] += f64::from(p.velocity[2]) * dt_d;
            #[allow(clippy::cast_possible_truncation)]
            {
                p.rotation_rad = (f64::from(p.rotation_rad) + f64::from(p.spin_rad_s) * dt_d)
                    .rem_euclid(std::f64::consts::TAU) as f32;
            }
            if p.position_world.iter().all(|v| v.is_finite())
                && p.velocity.iter().all(|v| v.is_finite())
                && p.rotation_rad.is_finite()
            {
                self.particles[write] = p;
                self.age_exact_s[write] = age_d;
                write += 1;
            }
        }
        self.particles.truncate(write);
        self.age_exact_s.truncate(write);

        let cap = usize::try_from(self.max_particles.min(MAX_BILLBOARD_QUADS_3D)).unwrap_or(64);
        if cap == 0 {
            return;
        }
        let raw_dir = glam::DVec3::new(
            f64::from(finite_or_3d(self.config.direction[0], 0.0)),
            f64::from(finite_or_3d(self.config.direction[1], 1.0)),
            f64::from(finite_or_3d(self.config.direction[2], 0.0)),
        );
        let max_dir_abs = raw_dir.abs().max_element();
        let axis = if max_dir_abs.is_finite() && max_dir_abs > 0.0 {
            let scaled = raw_dir / max_dir_abs;
            let len = scaled.length();
            if len.is_finite() && len > 0.0 {
                let dn = scaled / len;
                #[allow(clippy::cast_possible_truncation)]
                Vec3::new(dn.x as f32, dn.y as f32, dn.z as f32)
            } else {
                Vec3::Y
            }
        } else {
            Vec3::Y
        };
        let helper = if axis.y.abs() < 0.99 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let tangent = helper.cross(axis).normalize_or(Vec3::X);
        let bitangent = axis.cross(tangent).normalize_or(Vec3::Z);
        let max_cone = if self.config.cone_half_angle_rad.is_finite() {
            self.config
                .cone_half_angle_rad
                .clamp(0.0, std::f32::consts::PI)
        } else {
            0.0
        };
        let spawn_r = if self.config.spawn_radius.is_finite() {
            self.config.spawn_radius.clamp(0.0, 1_000.0)
        } else {
            0.0
        };
        let ox = if self.config.origin_world[0].is_finite() {
            self.config.origin_world[0]
        } else {
            0.0
        };
        let oy = if self.config.origin_world[1].is_finite() {
            self.config.origin_world[1]
        } else {
            0.0
        };
        let oz = if self.config.origin_world[2].is_finite() {
            self.config.origin_world[2]
        } else {
            0.0
        };

        for _ in 0..emit_count {
            if self.particles.len() >= cap {
                break;
            }
            let az = self.next_unit_f32() * std::f32::consts::TAU;
            let tilt = self.next_unit_f32().sqrt() * max_cone;
            let (st, ct) = tilt.sin_cos();
            let (sa, ca) = az.sin_cos();
            let dir = (axis * ct + (tangent * ca + bitangent * sa) * st).normalize_or(axis);
            let speed = self
                .next_range(self.config.speed_range[0], self.config.speed_range[1])
                .clamp(-1.0e6, 1.0e6);
            let r_off = self.next_unit_f32() * spawn_r;
            let off_az = self.next_unit_f32() * std::f32::consts::TAU;
            let (os, oc) = off_az.sin_cos();
            let spawn_off = (tangent * oc + bitangent * os) * r_off;
            let lifetime_s = self
                .next_range(
                    self.config.lifetime_range_s[0],
                    self.config.lifetime_range_s[1],
                )
                .clamp(0.05, 1.0e6);
            let rot = self.next_unit_f32() * std::f32::consts::TAU;
            let spin = self.next_range(-2.5, 2.5);
            self.age_exact_s.push(0.0);
            self.particles.push(Particle3d {
                position_world: [
                    ox + f64::from(spawn_off.x),
                    oy + f64::from(spawn_off.y),
                    oz + f64::from(spawn_off.z),
                ],
                velocity: (dir * speed).to_array(),
                age_s: 0.0,
                lifetime_s,
                rotation_rad: rot,
                spin_rad_s: spin,
            });
        }
    }

    /// Emits all currently active particles into `out` as [`Billboard3d`] quads.
    pub fn emit_billboards(&self, out: &mut BillboardBatch3d) {
        let clean = |v: f32, lo: f32, hi: f32, fallback: f32| -> f32 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let s0 = clean(self.config.size_range[0], 0.005, 1.0e4, 0.2);
        let s1 = clean(self.config.size_range[1], 0.005, 1.0e4, s0);
        let c0 = [
            clean(self.config.start_color_hdr[0], 0.0, 1.0e4, 1.0),
            clean(self.config.start_color_hdr[1], 0.0, 1.0e4, 1.0),
            clean(self.config.start_color_hdr[2], 0.0, 1.0e4, 1.0),
            clean(self.config.start_color_hdr[3], 0.0, 1.0, 1.0),
        ];
        let c1 = [
            clean(self.config.end_color_hdr[0], 0.0, 1.0e4, 0.0),
            clean(self.config.end_color_hdr[1], 0.0, 1.0e4, 0.0),
            clean(self.config.end_color_hdr[2], 0.0, 1.0e4, 0.0),
            clean(self.config.end_color_hdr[3], 0.0, 1.0, 0.0),
        ];
        for p in &self.particles {
            let life = if p.lifetime_s.is_finite() {
                p.lifetime_s.max(1e-5)
            } else {
                1.0
            };
            let age = if p.age_s.is_finite() {
                p.age_s.max(0.0)
            } else {
                0.0
            };
            let t = (age / life).clamp(0.0, 1.0);
            let sz = s0 + (s1 - s0) * t;
            let color_hdr = [
                c0[0] + (c1[0] - c0[0]) * t,
                c0[1] + (c1[1] - c0[1]) * t,
                c0[2] + (c1[2] - c0[2]) * t,
                (c0[3] + (c1[3] - c0[3]) * t).clamp(0.0, 1.0),
            ];
            out.push_billboard(Billboard3d {
                position_world: p.position_world,
                size: [sz, sz],
                rotation_rad: if p.rotation_rad.is_finite() {
                    p.rotation_rad
                } else {
                    0.0
                },
                color_hdr,
                orientation: BillboardOrientation3d::Spherical,
                shape: self.config.shape,
                blend: self.config.blend,
            });
        }
    }

    /// Pointer-width-independent 64-bit FNV-1a digest of the simulation state.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_bytes = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let canon_f64 = |v: f64| -> u64 {
            if v.is_nan() {
                0x7ff8_0000_0000_0000
            } else if v == 0.0 {
                0
            } else {
                v.to_bits()
            }
        };
        let canon_f32 = |v: f32| -> u32 {
            if v.is_nan() {
                0x7fc0_0000
            } else if v == 0.0 {
                0
            } else {
                v.to_bits()
            }
        };

        mix_bytes(&mut h, &self.max_particles.to_le_bytes());
        for &coord in &self.config.origin_world {
            mix_bytes(&mut h, &canon_f64(coord).to_le_bytes());
        }
        for f in [
            self.config.spawn_radius,
            self.config.direction[0],
            self.config.direction[1],
            self.config.direction[2],
            self.config.cone_half_angle_rad,
            self.config.speed_range[0],
            self.config.speed_range[1],
            self.config.gravity[0],
            self.config.gravity[1],
            self.config.gravity[2],
            self.config.drag,
            self.config.lifetime_range_s[0],
            self.config.lifetime_range_s[1],
            self.config.size_range[0],
            self.config.size_range[1],
            self.config.start_color_hdr[0],
            self.config.start_color_hdr[1],
            self.config.start_color_hdr[2],
            self.config.start_color_hdr[3],
            self.config.end_color_hdr[0],
            self.config.end_color_hdr[1],
            self.config.end_color_hdr[2],
            self.config.end_color_hdr[3],
        ] {
            mix_bytes(&mut h, &canon_f32(f).to_le_bytes());
        }
        mix_bytes(&mut h, &[self.config.shape as u8, self.config.blend as u8]);
        mix_bytes(&mut h, &self.tick.to_le_bytes());
        mix_bytes(&mut h, &self.rng_state.to_le_bytes());
        mix_bytes(&mut h, &self.active_count().to_le_bytes());
        for p in &self.particles {
            for &coord in &p.position_world {
                mix_bytes(&mut h, &canon_f64(coord).to_le_bytes());
            }
            for f in [
                p.velocity[0],
                p.velocity[1],
                p.velocity[2],
                p.age_s,
                p.lifetime_s,
                p.rotation_rad,
                p.spin_rad_s,
            ] {
                mix_bytes(&mut h, &canon_f32(f).to_le_bytes());
            }
        }
        h
    }
}

/// Camera-relative HDR 3D billboard & ribbon trail shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
///
/// Outputs premultiplied HDR color `(rgb * alpha * hdr_encode_scale, alpha)` so a single fragment
/// shader cleanly drives both `BlendMode::PremultipliedAlpha` and `BlendMode::Additive`.
pub const BILLBOARD_3D_WGSL: &str = r#"
struct FrameUniform3d {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_projs: array<mat4x4<f32>, 4>,
    sun_dir_intensity: vec4<f32>,
    sun_color_shadow: vec4<f32>,
    sky_horizon_near: vec4<f32>,
    sky_zenith_far: vec4<f32>,
    ground_ambient_hdr_scale: vec4<f32>,
    viewport_cluster: vec4<f32>,
    counts: vec4<u32>,
    debug_params: vec4<f32>,
    csm_params: vec4<f32>,
    sh_irradiance: array<vec4<f32>, 9>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    fog_sun_scatter: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;

struct BillboardVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv_shape: vec3<f32>,
    @location(1) color_hdr: vec4<f32>,
};

@vertex
fn vs_billboard_3d(
    @location(0) position: vec3<f32>,
    @location(1) uv_shape: vec3<f32>,
    @location(2) color_hdr: vec4<f32>,
) -> BillboardVsOut {
    var out: BillboardVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(position, 1.0);
    out.uv_shape = uv_shape;
    out.color_hdr = color_hdr;
    return out;
}

@fragment
fn fs_billboard_3d(in: BillboardVsOut) -> @location(0) vec4<f32> {
    let uv = in.uv_shape.xy;
    let shape = in.uv_shape.z;
    let p = uv * 2.0 - vec2<f32>(1.0, 1.0);
    let r = length(p);

    var mask = 1.0;
    if (shape > 3.5) {
        // SoftRibbonEdge (4.0): smooth sine profile across ribbon width uv.y.
        mask = sin(clamp(uv.y, 0.0, 1.0) * 3.14159265);
    } else if (shape > 2.5) {
        // Ring (3.0): smooth hollow shockwave band around radius 0.72.
        let band = abs(r - 0.72);
        mask = 1.0 - smoothstep(0.06, 0.24, band);
    } else if (shape > 1.5) {
        // SparkStar (2.0): hot circular core + 4-axis flare rays.
        let core = pow(clamp(1.0 - r * 1.15, 0.0, 1.0), 2.2);
        let ray_x = clamp(1.0 - abs(p.y) * 5.0, 0.0, 1.0) * clamp(1.0 - abs(p.x), 0.0, 1.0);
        let ray_y = clamp(1.0 - abs(p.x) * 5.0, 0.0, 1.0) * clamp(1.0 - abs(p.y), 0.0, 1.0);
        mask = clamp(max(core, (ray_x + ray_y) * 0.75), 0.0, 1.0);
    } else if (shape > 0.5) {
        // SoftDisk (1.0): smooth radial falloff disk.
        let edge = clamp(1.0 - r, 0.0, 1.0);
        mask = edge * edge * (3.0 - 2.0 * edge);
    }

    let alpha = clamp(in.color_hdr.a * mask, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard;
    }
    let hdr_scale = max(frame.ground_ambient_hdr_scale.w, 1e-4);
    let rgb = max(in.color_hdr.rgb, vec3<f32>(0.0)) * (alpha * hdr_scale);
    return vec4<f32>(rgb, alpha);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_pool_is_deterministic_bounded_and_100km_billboard_invariant() {
        let cfg = ParticleEmitter3dConfig::default();
        let mut pool_a = ParticlePool3d::new(cfg, 64, 0xCAFE_BABE_1234_5678);
        let mut pool_b = ParticlePool3d::new(cfg, 64, 0xCAFE_BABE_1234_5678);
        for _ in 0..45 {
            pool_a.step_tick(1.0 / 60.0, 3);
            pool_b.step_tick(1.0 / 60.0, 3);
        }
        assert_eq!(pool_a.tick(), 45);
        assert_eq!(pool_a.active_count(), pool_b.active_count());
        assert!(pool_a.active_count() > 20 && pool_a.active_count() <= 64);
        assert_eq!(pool_a.state_digest_u64(), pool_b.state_digest_u64());

        // Shifted +100 km camera & billboards produce bit-identical GPU vertices!
        let shift = [100_000.0, -5_000.0, 100_000.0];
        let cam0 = Camera3d::default();
        let cam_far = Camera3d {
            position_world: [
                cam0.position_world[0] + shift[0],
                cam0.position_world[1] + shift[1],
                cam0.position_world[2] + shift[2],
            ],
            target_world: [
                cam0.target_world[0] + shift[0],
                cam0.target_world[1] + shift[1],
                cam0.target_world[2] + shift[2],
            ],
            ..cam0
        };

        let mut batch0 = BillboardBatch3d::default();
        let mut batch_far = BillboardBatch3d::default();
        batch0.push_billboard(Billboard3d {
            position_world: [0.0, 1.0, 0.0],
            size: [0.8, 0.8],
            color_hdr: [0.2, 0.8, 1.0, 0.7],
            blend: BillboardBlend3d::Alpha,
            ..Billboard3d::default()
        });
        batch_far.push_billboard(Billboard3d {
            position_world: [shift[0], 1.0 + shift[1], shift[2]],
            size: [0.8, 0.8],
            color_hdr: [0.2, 0.8, 1.0, 0.7],
            blend: BillboardBlend3d::Alpha,
            ..Billboard3d::default()
        });
        batch0.push_trail(RibbonTrail3d {
            points: vec![
                TrailPoint3d {
                    position_world: [-1.0, 0.5, 0.0],
                    width: 0.25,
                    color_hdr: [1.0, 0.4, 0.1, 0.9],
                },
                TrailPoint3d {
                    position_world: [0.0, 1.2, 0.0],
                    width: 0.18,
                    color_hdr: [1.5, 0.8, 0.2, 0.9],
                },
                TrailPoint3d {
                    position_world: [1.0, 0.7, 0.0],
                    width: 0.08,
                    color_hdr: [2.0, 1.2, 0.4, 0.5],
                },
            ],
            blend: BillboardBlend3d::Additive,
            soft_edges: true,
        });
        batch_far.push_trail(RibbonTrail3d {
            points: vec![
                TrailPoint3d {
                    position_world: [-1.0 + shift[0], 0.5 + shift[1], shift[2]],
                    width: 0.25,
                    color_hdr: [1.0, 0.4, 0.1, 0.9],
                },
                TrailPoint3d {
                    position_world: [shift[0], 1.2 + shift[1], shift[2]],
                    width: 0.18,
                    color_hdr: [1.5, 0.8, 0.2, 0.9],
                },
                TrailPoint3d {
                    position_world: [1.0 + shift[0], 0.7 + shift[1], shift[2]],
                    width: 0.08,
                    color_hdr: [2.0, 1.2, 0.4, 0.5],
                },
            ],
            blend: BillboardBlend3d::Additive,
            soft_edges: true,
        });

        let (a0, add0) = batch0.build_vertices(&cam0, 1024);
        let (af, addf) = batch_far.build_vertices(&cam_far, 1024);
        assert_eq!(a0.len(), 6);
        assert_eq!(add0.len(), 12);
        assert_eq!(a0, af);
        assert_eq!(add0, addf);
    }
}
