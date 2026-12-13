//! Camera-relative `f64` projected 3D box decals for `engine_gpu_3d`.
//!
//! Renders oriented 3D projection volumes (`Decal3d`) seamlessly onto arbitrary opaque scene
//! geometry (floors, walls, curved spheres, and heightfield terrain) across all `engine_gpu`
//! tiers (`Tier0WebGl2Compat` GLSL ES 3.00 through `Tier3NativeModern`, MSAA 1x & 4x):
//! - **Zero camera-clip pop-out:** draws unit-cube back faces (`CullMode::Front`, depth test off)
//!   so decals never vanish when the camera moves inside the projection box.
//! - **Exact full-resolution depth & normal reconstruction:** reconstructs camera-relative
//!   view-space position & normal from the full-resolution packed linear-depth prepass, transforms
//!   into local `[-1, 1]^3` box space via `inv_mv`, discards outside fragments, and fades out on
//!   steep perpendicular surfaces (`normal_fade`) to eliminate wall/cliff smearing.
//! - **Procedural SDF + Textured decals:** supports `SolidRect`, `SoftCircle`, `Ring`, `Crosshair`,
//!   `ScorchBurst`, and `Textured` (reusing uploaded `MaterialTexturesHandle3d` albedo maps), in
//!   both `Alpha` and `Additive` HDR glow blend modes (feeding SSR and HDR Bloom automatically).
//! - **100% `+100 km` bit-identical:** decal world centers are authored in `f64` and translated
//!   relative to [`Camera3d::position_world`] before narrowing to GPU matrices.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::camera3d::Camera3d;
use crate::renderer3d::MaterialTexturesHandle3d;

/// Maximum projected 3D decals submitted per frame (`64 * 192 = 12,288` bytes UBO, WebGL2-safe).
pub const MAX_DECALS_3D: u32 = 64;

/// Procedural SDF or texture-projected pattern for a [`Decal3d`].
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecalShape3d {
    /// Crisp axis-aligned rectangle inside decal UV `[0, 1]^2` with soft border feathering.
    SolidRect,
    /// Smooth radial disk with configurable edge softness.
    #[default]
    SoftCircle,
    /// Crisp hollow ring (e.g. AoE spell indicator or target marker) controlled by `ring_inner`.
    Ring,
    /// Tactical target reticle combining an outer ring with 4 cardinal tick marks.
    Crosshair,
    /// Organic multi-lobe scorch / crater impact burst.
    ScorchBurst,
    /// Samples the albedo texture of [`Decal3d::textures`] tiled by `uv_scale`.
    Textured,
}

impl DecalShape3d {
    /// Numeric shader discriminator (`0.0..=5.0`).
    #[must_use]
    pub const fn as_f32(self) -> f32 {
        match self {
            Self::SolidRect => 0.0,
            Self::SoftCircle => 1.0,
            Self::Ring => 2.0,
            Self::Crosshair => 3.0,
            Self::ScorchBurst => 4.0,
            Self::Textured => 5.0,
        }
    }

    const fn digest_u8(self) -> u8 {
        match self {
            Self::SolidRect => 0,
            Self::SoftCircle => 1,
            Self::Ring => 2,
            Self::Crosshair => 3,
            Self::ScorchBurst => 4,
            Self::Textured => 5,
        }
    }
}

/// HDR compositing blend mode for a [`Decal3d`].
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecalBlend3d {
    /// Standard alpha compositing onto the resolved HDR scene (scorch marks, paint, cracks).
    #[default]
    Alpha,
    /// Additive linear HDR glow onto the resolved HDR scene (magic runes, lava cracks, AoE glow).
    Additive,
}

impl DecalBlend3d {
    const fn digest_u8(self) -> u8 {
        match self {
            Self::Alpha => 0,
            Self::Additive => 1,
        }
    }
}

/// Oriented 3D box decal projected along its local `-Y` axis onto opaque scene geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Decal3d {
    /// World-space box center in double precision (`f64` camera-relative).
    pub position_world: [f64; 3],
    /// Unit orientation quaternion `[x, y, z, w]` (identity projects downward along `-Y`).
    pub rotation: [f32; 4],
    /// Half-extents `(hx, hy, hz)` in meters (`hy` is half the projection depth thickness).
    pub half_extents: [f32; 3],
    /// Linear RGB albedo + opacity alpha (`0.0..=1.0`).
    pub color: [f32; 4],
    /// Linear HDR emissive RGB (unattenuated by scene lighting, feeds HDR Bloom & SSR).
    pub emissive: [f32; 3],
    /// Procedural SDF mask or `Textured` albedo sampling mode.
    pub shape: DecalShape3d,
    /// HDR compositing blend mode (`Alpha` or `Additive`).
    pub blend: DecalBlend3d,
    /// Uploaded material texture set whose albedo is sampled when `shape == DecalShape3d::Textured`.
    pub textures: MaterialTexturesHandle3d,
    /// Cosine angle cutoff (`0.0..=0.95`, default `0.30`) fading decals on perpendicular walls.
    pub normal_fade: f32,
    /// Smooth edge feathering width (`0.01..=0.5`, default `0.08`).
    pub edge_softness: f32,
    /// Inner radius ratio for `Ring` and `Crosshair` (`0.1..=0.95`, default `0.72`).
    pub ring_inner: f32,
    /// UV tiling multiplier for `Textured` decals (default `1.0`).
    pub uv_scale: f32,
    /// When `true`, bypasses directional sun + ambient shading so `color` renders directly.
    pub unlit: bool,
    /// Painter draw order (lower values render first; ties broken deterministically by submit index).
    pub sort_order: i32,
}

impl Default for Decal3d {
    fn default() -> Self {
        Self {
            position_world: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            half_extents: [1.0, 0.6, 1.0],
            color: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0, 0.0, 0.0],
            shape: DecalShape3d::SoftCircle,
            blend: DecalBlend3d::Alpha,
            textures: MaterialTexturesHandle3d::DEFAULT,
            normal_fade: 0.30,
            edge_softness: 0.08,
            ring_inner: 0.72,
            uv_scale: 1.0,
            unlit: false,
            sort_order: 0,
        }
    }
}

impl Decal3d {
    /// Convenience constructor for a horizontal ground/terrain ring decal (e.g. spell AoE or marker).
    #[must_use]
    pub fn ground_ring(
        position_world: [f64; 3],
        radius: f32,
        depth_half: f32,
        color: [f32; 4],
        emissive: [f32; 3],
    ) -> Self {
        let clean_pos = [
            if position_world[0].is_finite() {
                position_world[0]
            } else {
                0.0
            },
            if position_world[1].is_finite() {
                position_world[1]
            } else {
                0.0
            },
            if position_world[2].is_finite() {
                position_world[2]
            } else {
                0.0
            },
        ];
        let r = if radius.is_finite() {
            radius.clamp(0.05, 1_000.0)
        } else {
            0.5
        };
        let dh = if depth_half.is_finite() {
            depth_half.clamp(0.05, 1_000.0)
        } else {
            0.5
        };
        let clean_c = [
            if color[0].is_finite() {
                color[0].clamp(0.0, 64.0)
            } else {
                0.0
            },
            if color[1].is_finite() {
                color[1].clamp(0.0, 64.0)
            } else {
                0.0
            },
            if color[2].is_finite() {
                color[2].clamp(0.0, 64.0)
            } else {
                0.0
            },
            if color[3].is_finite() {
                color[3].clamp(0.0, 1.0)
            } else {
                1.0
            },
        ];
        let clean_e = [
            if emissive[0].is_finite() {
                emissive[0].clamp(0.0, 64.0)
            } else {
                0.0
            },
            if emissive[1].is_finite() {
                emissive[1].clamp(0.0, 64.0)
            } else {
                0.0
            },
            if emissive[2].is_finite() {
                emissive[2].clamp(0.0, 64.0)
            } else {
                0.0
            },
        ];
        Self {
            position_world: clean_pos,
            half_extents: [r, dh, r],
            color: clean_c,
            emissive: clean_e,
            shape: DecalShape3d::Ring,
            blend: if clean_e[0] + clean_e[1] + clean_e[2] > 0.01 {
                DecalBlend3d::Additive
            } else {
                DecalBlend3d::Alpha
            },
            ring_inner: 0.70,
            edge_softness: 0.06,
            ..Self::default()
        }
    }

    /// Convenience constructor for an alpha-blended charred impact scorch decal on ground/terrain.
    #[must_use]
    pub fn scorch(position_world: [f64; 3], radius: f32, depth_half: f32, opacity: f32) -> Self {
        let clean_pos = [
            if position_world[0].is_finite() {
                position_world[0]
            } else {
                0.0
            },
            if position_world[1].is_finite() {
                position_world[1]
            } else {
                0.0
            },
            if position_world[2].is_finite() {
                position_world[2]
            } else {
                0.0
            },
        ];
        let r = if radius.is_finite() {
            radius.clamp(0.05, 1_000.0)
        } else {
            0.5
        };
        let dh = if depth_half.is_finite() {
            depth_half.clamp(0.05, 1_000.0)
        } else {
            0.5
        };
        let op = if opacity.is_finite() {
            opacity.clamp(0.0, 1.0)
        } else {
            0.85
        };
        Self {
            position_world: clean_pos,
            half_extents: [r, dh, r],
            color: [0.04, 0.035, 0.03, op],
            emissive: [0.0, 0.0, 0.0],
            shape: DecalShape3d::ScorchBurst,
            blend: DecalBlend3d::Alpha,
            edge_softness: 0.14,
            ..Self::default()
        }
    }

    /// Creates a decal aligned to an arbitrary surface normal (e.g. vertical wall `[0, 0, 1]`
    /// or tilted slope) with an in-plane `yaw_radians` spin around `surface_normal`.
    #[must_use]
    pub fn on_surface(
        position_world: [f64; 3],
        surface_normal: [f32; 3],
        yaw_radians: f32,
        half_extents: [f32; 3],
        shape: DecalShape3d,
        color: [f32; 4],
    ) -> Self {
        let clean_pos = [
            if position_world[0].is_finite() {
                position_world[0]
            } else {
                0.0
            },
            if position_world[1].is_finite() {
                position_world[1]
            } else {
                0.0
            },
            if position_world[2].is_finite() {
                position_world[2]
            } else {
                0.0
            },
        ];
        let n_d = if surface_normal.iter().all(|v| v.is_finite()) {
            let nx = f64::from(surface_normal[0]);
            let ny = f64::from(surface_normal[1]);
            let nz = f64::from(surface_normal[2]);
            let max_abs = nx.abs().max(ny.abs()).max(nz.abs());
            if max_abs > 0.0 {
                let (sx, sy, sz) = (nx / max_abs, ny / max_abs, nz / max_abs);
                let len = (sx * sx + sy * sy + sz * sz).sqrt();
                if len.is_finite() && len > 0.0 {
                    glam::DVec3::new(sx / len, sy / len, sz / len)
                } else {
                    glam::DVec3::Y
                }
            } else {
                glam::DVec3::Y
            }
        } else {
            glam::DVec3::Y
        };
        let align = if n_d.y < -0.999_999_999_999 {
            glam::DQuat::from_axis_angle(glam::DVec3::X, std::f64::consts::PI)
        } else {
            let half = (glam::DVec3::Y + n_d).normalize();
            let cr = glam::DVec3::Y.cross(half);
            glam::DQuat::from_xyzw(cr.x, cr.y, cr.z, glam::DVec3::Y.dot(half)).normalize()
        };
        let clean_yaw = if yaw_radians.is_finite() {
            f64::from(yaw_radians).rem_euclid(std::f64::consts::TAU)
        } else {
            0.0
        };
        let spin = glam::DQuat::from_axis_angle(n_d, clean_yaw);
        let q_d = (spin * align).normalize();
        #[allow(clippy::cast_possible_truncation)]
        let q = Quat::from_xyzw(q_d.x as f32, q_d.y as f32, q_d.z as f32, q_d.w as f32);
        let clean_ext = |v: f32| -> f32 {
            if v.is_finite() {
                v.clamp(0.02, 1_000.0)
            } else {
                0.5
            }
        };
        let clean_c = [
            if color[0].is_finite() {
                color[0].clamp(0.0, 64.0)
            } else {
                0.0
            },
            if color[1].is_finite() {
                color[1].clamp(0.0, 64.0)
            } else {
                0.0
            },
            if color[2].is_finite() {
                color[2].clamp(0.0, 64.0)
            } else {
                0.0
            },
            if color[3].is_finite() {
                color[3].clamp(0.0, 1.0)
            } else {
                1.0
            },
        ];
        Self {
            position_world: clean_pos,
            rotation: q.to_array(),
            half_extents: [
                clean_ext(half_extents[0]),
                clean_ext(half_extents[1]),
                clean_ext(half_extents[2]),
            ],
            color: clean_c,
            shape,
            ..Self::default()
        }
    }

    /// Normalized orientation quaternion (safe against zero, non-finite, or `f32::MAX`-overflowing input).
    #[must_use]
    pub fn unit_rotation(&self) -> Quat {
        if !self.rotation.iter().all(|v| v.is_finite()) {
            return Quat::IDENTITY;
        }
        let (qx, qy, qz, qw) = (
            f64::from(self.rotation[0]),
            f64::from(self.rotation[1]),
            f64::from(self.rotation[2]),
            f64::from(self.rotation[3]),
        );
        let max_abs = qx.abs().max(qy.abs()).max(qz.abs()).max(qw.abs());
        if max_abs <= 0.0 {
            return Quat::IDENTITY;
        }
        let (sx, sy, sz, sw) = (qx / max_abs, qy / max_abs, qz / max_abs, qw / max_abs);
        let len = (sx * sx + sy * sy + sz * sz + sw * sw).sqrt();
        if len.is_finite() && len > 0.0 {
            #[allow(clippy::cast_possible_truncation)]
            let n = Quat::from_xyzw(
                (sx / len) as f32,
                (sy / len) as f32,
                (sz / len) as f32,
                (sw / len) as f32,
            );
            if n.is_finite() { n } else { Quat::IDENTITY }
        } else {
            Quat::IDENTITY
        }
    }

    /// Safe positive box half-extents clamped to `0.02..=1_000.0` m (non-finite defaults to `0.5` m).
    #[must_use]
    pub fn safe_half_extents(&self) -> Vec3 {
        let clean = |v: f32| -> f32 {
            if v.is_finite() {
                v.clamp(0.02, 1_000.0)
            } else {
                0.5
            }
        };
        Vec3::new(
            clean(self.half_extents[0]),
            clean(self.half_extents[1]),
            clean(self.half_extents[2]),
        )
    }

    /// Builds the camera-relative `model` matrix mapping unit cube `[-1, 1]^3` into world space.
    #[must_use]
    pub fn model_matrix_camera_relative(&self, camera: &Camera3d) -> Mat4 {
        let rel = camera.relative_position(self.position_world);
        let rot = self.unit_rotation();
        let ext = self.safe_half_extents();
        Mat4::from_scale_rotation_translation(ext, rot, rel)
    }

    /// Conservative camera-relative bounding sphere `(center_rel, radius)` for frustum culling.
    #[must_use]
    pub fn bounding_sphere_camera_relative(&self, camera: &Camera3d) -> ([f32; 3], f32) {
        let rel = camera.relative_position(self.position_world);
        let ext = self.safe_half_extents();
        (rel.to_array(), ext.length() * 1.02)
    }

    /// Packs this decal into its 192-byte GPU record [`DecalGpu3d`] for `camera` and `view`.
    #[must_use]
    pub fn to_gpu(&self, camera: &Camera3d, view: Mat4) -> DecalGpu3d {
        self.to_gpu_with_inv_basis(camera, view, view)
    }

    /// Packs this decal into its 192-byte GPU record [`DecalGpu3d`], using `inv_space_matrix`
    /// (`view` on `Perspective` / `Orthographic`, `view_proj` on `Oblique2p5d`) for `inv_mv` while
    /// keeping `view` for view-space normal-angle fading.
    #[must_use]
    pub fn to_gpu_with_inv_basis(
        &self,
        camera: &Camera3d,
        view: Mat4,
        inv_space_matrix: Mat4,
    ) -> DecalGpu3d {
        let clean_pos = |v: f32, hi: f32, fallback: f32| -> f32 {
            if v.is_finite() {
                v.clamp(0.0, hi)
            } else {
                fallback
            }
        };
        let clean_range = |v: f32, lo: f32, hi: f32, fallback: f32| -> f32 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let model = self.model_matrix_camera_relative(camera);
        let cull_safe_inv = Mat4::from_translation(Vec3::splat(1.0e9));
        let inv_mv = {
            let rel_d = glam::DVec3::new(
                if self.position_world[0].is_finite() && camera.position_world[0].is_finite() {
                    self.position_world[0] - camera.position_world[0]
                } else {
                    0.0
                },
                if self.position_world[1].is_finite() && camera.position_world[1].is_finite() {
                    self.position_world[1] - camera.position_world[1]
                } else {
                    0.0
                },
                if self.position_world[2].is_finite() && camera.position_world[2].is_finite() {
                    self.position_world[2] - camera.position_world[2]
                } else {
                    0.0
                },
            );
            let q = self.unit_rotation();
            let q_d = glam::DQuat::from_xyzw(
                f64::from(q.x),
                f64::from(q.y),
                f64::from(q.z),
                f64::from(q.w),
            )
            .normalize();
            let ext = self.safe_half_extents();
            let inv_scale_d = glam::DMat4::from_scale(glam::DVec3::new(
                1.0 / f64::from(ext.x),
                1.0 / f64::from(ext.y),
                1.0 / f64::from(ext.z),
            ));
            let inv_rot_d = glam::DMat4::from_quat(q_d.conjugate());
            let inv_trans_d = glam::DMat4::from_translation(-rel_d);
            let inv_model_d = inv_scale_d * inv_rot_d * inv_trans_d;
            let view_cols = inv_space_matrix.to_cols_array();
            if view_cols.iter().all(|v| v.is_finite()) {
                let view_d = glam::DMat4::from_cols_array(&view_cols.map(f64::from));
                let det_v = view_d.determinant();
                if det_v.is_finite() && det_v.abs() > 1.0e-24 {
                    let inv_mv_d = inv_model_d * view_d.inverse();
                    let cols_d = inv_mv_d.to_cols_array();
                    if cols_d.iter().all(|v| v.is_finite()) {
                        let clamp_f32 = |v: f64| -> f32 {
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                v.clamp(f64::from(f32::MIN) * 0.5, f64::from(f32::MAX) * 0.5) as f32
                            }
                        };
                        Mat4::from_cols_array(&cols_d.map(clamp_f32))
                    } else {
                        cull_safe_inv
                    }
                } else {
                    cull_safe_inv
                }
            } else {
                cull_safe_inv
            }
        };
        let axis_world = self.unit_rotation() * Vec3::Y;
        let raw_av = view.transform_vector3(axis_world);
        let axis_view = if raw_av.is_finite() {
            let ax = f64::from(raw_av.x);
            let ay = f64::from(raw_av.y);
            let az = f64::from(raw_av.z);
            let len = (ax * ax + ay * ay + az * az).sqrt();
            if len > 1e-18 {
                #[allow(clippy::cast_possible_truncation)]
                Vec3::new((ax / len) as f32, (ay / len) as f32, (az / len) as f32)
            } else {
                Vec3::Y
            }
        } else {
            Vec3::Y
        };
        DecalGpu3d {
            model: model.to_cols_array_2d(),
            inv_mv: inv_mv.to_cols_array_2d(),
            color_alpha: [
                clean_pos(self.color[0], 64.0, 0.0),
                clean_pos(self.color[1], 64.0, 0.0),
                clean_pos(self.color[2], 64.0, 0.0),
                clean_range(self.color[3], 0.0, 1.0, 1.0),
            ],
            emissive_shape: [
                clean_pos(self.emissive[0], 64.0, 0.0),
                clean_pos(self.emissive[1], 64.0, 0.0),
                clean_pos(self.emissive[2], 64.0, 0.0),
                self.shape.as_f32(),
            ],
            axis_view_fade: [
                axis_view.x,
                axis_view.y,
                axis_view.z,
                clean_range(self.normal_fade, 0.0, 0.98, 0.25),
            ],
            params: [
                clean_range(self.edge_softness, 0.005, 0.5, 0.1),
                clean_range(self.ring_inner, 0.05, 0.96, 0.65),
                clean_range(self.uv_scale, 0.01, 1_000.0, 1.0),
                if self.unlit { 1.0 } else { 0.0 },
            ],
        }
    }
}

/// Ordered collection of projected 3D decals submitted in [`crate::Scene3d::decals`].
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecalBatch3d {
    /// Decals to project onto opaque scene geometry this frame (up to [`MAX_DECALS_3D`]).
    pub decals: Vec<Decal3d>,
}

impl DecalBatch3d {
    /// Creates an empty decal batch.
    #[must_use]
    pub const fn new() -> Self {
        Self { decals: Vec::new() }
    }

    /// Appends a decal to this batch.
    pub fn push(&mut self, decal: Decal3d) {
        self.decals.push(decal);
    }

    /// Clears all queued decals.
    pub fn clear(&mut self) {
        self.decals.clear();
    }

    /// Returns `true` when no decals are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.decals.is_empty()
    }

    /// Number of queued decals.
    #[must_use]
    pub fn len(&self) -> usize {
        self.decals.len()
    }

    /// Deterministic pointer-width-independent FNV-1a 64-bit state digest over all queued decals.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let mix_f64 = |h: &mut u64, v: f64| {
            let bits = if v == 0.0 {
                0.0_f64.to_bits()
            } else if v.is_nan() {
                0x7ff8_0000_0000_0000_u64
            } else {
                v.to_bits()
            };
            mix(h, &bits.to_le_bytes());
        };
        let mix_f32 = |h: &mut u64, v: f32| {
            let bits = if v == 0.0 {
                0.0_f32.to_bits()
            } else if v.is_nan() {
                0x7fc0_0000_u32
            } else {
                v.to_bits()
            };
            mix(h, &bits.to_le_bytes());
        };
        let count = u64::try_from(self.decals.len()).unwrap_or(0);
        mix(&mut h, &count.to_le_bytes());
        for d in &self.decals {
            for v in d.position_world {
                mix_f64(&mut h, v);
            }
            for v in d.rotation {
                mix_f32(&mut h, v);
            }
            for v in d.half_extents {
                mix_f32(&mut h, v);
            }
            for v in d.color {
                mix_f32(&mut h, v);
            }
            for v in d.emissive {
                mix_f32(&mut h, v);
            }
            mix(
                &mut h,
                &[d.shape.digest_u8(), d.blend.digest_u8(), u8::from(d.unlit)],
            );
            mix(&mut h, &d.textures.index().to_le_bytes());
            mix_f32(&mut h, d.normal_fade);
            mix_f32(&mut h, d.edge_softness);
            mix_f32(&mut h, d.ring_inner);
            mix_f32(&mut h, d.uv_scale);
            mix(&mut h, &d.sort_order.to_le_bytes());
        }
        h
    }
}

/// Per-frame decal pass projection parameters (`32` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DecalPassUniform3d {
    /// `[1.0 / width, 1.0 / height, far_plane, hdr_encode_scale]`.
    pub inv_wh_far_scale: [f32; 4],
    /// `[tan_half_fov_x, tan_half_fov_y, ambient_r, ambient_g]`.
    pub tan_xy_amb_rg: [f32; 4],
}

/// Per-decal GPU projection record (`192` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DecalGpu3d {
    /// Camera-relative box model matrix (`[-1, 1]^3 -> camera-relative world`).
    pub model: [[f32; 4]; 4],
    /// Inverse of `view * model` (`view space -> decal local [-1, 1]^3`).
    pub inv_mv: [[f32; 4]; 4],
    /// Linear RGB albedo + opacity alpha.
    pub color_alpha: [f32; 4],
    /// Linear HDR emissive RGB + [`DecalShape3d::as_f32`].
    pub emissive_shape: [f32; 4],
    /// Unit view-space projection axis `xyz` + `normal_fade` cosine threshold.
    pub axis_view_fade: [f32; 4],
    /// `[edge_softness, ring_inner, uv_scale, unlit_flag]`.
    pub params: [f32; 4],
}

/// Fixed-capacity projected decal table (`64 * 192 = 12,288` bytes, WebGL2 `16 KiB` UBO-safe).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DecalTable3d {
    /// Per-decal GPU projection records.
    pub items: [DecalGpu3d; 64],
}

impl Default for DecalTable3d {
    fn default() -> Self {
        Self {
            items: [DecalGpu3d::default(); 64],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<DecalPassUniform3d>() == 32);
    assert!(std::mem::size_of::<DecalGpu3d>() == 192);
    assert!(std::mem::size_of::<DecalTable3d>() == 12_288);
};

/// Returns the 8 corner vertices and 36 outward CCW triangle indices of the `[-1, 1]^3` unit cube
/// used to rasterize projected decal box back faces (`CullMode::Front`).
#[must_use]
pub const fn decal_unit_cube_geometry() -> ([[f32; 3]; 8], [u32; 36]) {
    let vertices = [
        [-1.0, -1.0, 1.0],  // 0: L B F
        [1.0, -1.0, 1.0],   // 1: R B F
        [1.0, 1.0, 1.0],    // 2: R T F
        [-1.0, 1.0, 1.0],   // 3: L T F
        [-1.0, -1.0, -1.0], // 4: L B K
        [1.0, -1.0, -1.0],  // 5: R B K
        [1.0, 1.0, -1.0],   // 6: R T K
        [-1.0, 1.0, -1.0],  // 7: L T K
    ];
    let indices = [
        0, 1, 2, 0, 2, 3, // +Z front (CCW outward)
        5, 4, 7, 5, 7, 6, // -Z back
        1, 5, 6, 1, 6, 2, // +X right
        4, 0, 3, 4, 3, 7, // -X left
        3, 2, 6, 3, 6, 7, // +Y top
        4, 5, 1, 4, 1, 0, // -Y bottom
    ];
    (vertices, indices)
}

/// Projected 3D box decal WGSL shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
///
/// Renders unit-cube back faces (`CullMode::Front`), reconstructs full-resolution camera-relative
/// view-space depth & normal from `decal_prepass_tex`, projects into local `[-1, 1]^3` box space,
/// applies normal-angle fade and SDF/texture masking, and shades/blends onto `hdr_color_tex`.
pub const DECAL_3D_WGSL: &str = r#"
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

struct DecalPassUniform3d {
    inv_wh_far_scale: vec4<f32>,
    tan_xy_amb_rg: vec4<f32>,
};

struct DecalGpu3d {
    model: mat4x4<f32>,
    inv_mv: mat4x4<f32>,
    color_alpha: vec4<f32>,
    emissive_shape: vec4<f32>,
    axis_view_fade: vec4<f32>,
    params: vec4<f32>,
};

struct DecalTable3d {
    items: array<DecalGpu3d, 64>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(0) @binding(1) var decal_prepass_tex: texture_2d<f32>;
@group(0) @binding(2) var decal_nearest_sampler: sampler;
@group(0) @binding(3) var<uniform> decal_pass: DecalPassUniform3d;
@group(0) @binding(4) var<uniform> decals: DecalTable3d;

@group(1) @binding(0) var decal_albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var decal_linear_sampler: sampler;

struct DecalVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) decal_idx: u32,
};

@vertex
fn vs_decal(
    @location(0) position: vec3<f32>,
    @location(1) decal_index: u32,
) -> DecalVsOut {
    let idx = min(decal_index, 63u);
    let d = decals.items[idx];
    let rel_world = d.model * vec4<f32>(position, 1.0);
    var out: DecalVsOut;
    out.clip_pos = frame.view_proj * rel_world;
    out.decal_idx = idx;
    return out;
}

fn oct_decode_decal_n(uv: vec2<f32>) -> vec3<f32> {
    let fx = uv.x * 2.0 - 1.0;
    let fy = uv.y * 2.0 - 1.0;
    let z = 1.0 - abs(fx) - abs(fy);
    var x = fx;
    var y = fy;
    if (z < 0.0) {
        let sx = select(-1.0, 1.0, fx >= 0.0);
        let sy = select(-1.0, 1.0, fy >= 0.0);
        x = (1.0 - abs(fy)) * sx;
        y = (1.0 - abs(fx)) * sy;
    }
    return normalize(vec3<f32>(x, y, z));
}

fn eval_decal(in: DecalVsOut) -> vec4<f32> {
    let d = decals.items[in.decal_idx];
    let screen_uv = in.clip_pos.xy * decal_pass.inv_wh_far_scale.xy;
    // Unconditional textureSampleLevel keeps control flow 100% uniform on WebGPU and WebGL2.
    let pre = textureSampleLevel(decal_prepass_tex, decal_nearest_sampler, screen_uv, 0.0);
    let d_norm = pre.b + pre.a / 255.0;

    let linear_z = d_norm * decal_pass.inv_wh_far_scale.z;
    let ndc_x = screen_uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - screen_uv.y * 2.0;
    let xy_depth = select(linear_z, 1.0, frame.debug_params.y > 0.5);
    let z_coord = select(-linear_z, d_norm, frame.debug_params.y > 1.5);
    let p_view = vec3<f32>(
        ndc_x * decal_pass.tan_xy_amb_rg.x * xy_depth,
        ndc_y * decal_pass.tan_xy_amb_rg.y * xy_depth,
        z_coord,
    );
    let p_local = (d.inv_mv * vec4<f32>(p_view, 1.0)).xyz;
    let uv = p_local.xz * 0.5 + vec2<f32>(0.5);
    let tex_sample = textureSampleLevel(
        decal_albedo_tex,
        decal_linear_sampler,
        uv * d.params.z,
        0.0,
    );

    if (d_norm >= 0.994
        || abs(p_local.x) > 1.0
        || abs(p_local.y) > 1.0
        || abs(p_local.z) > 1.0)
    {
        discard;
    }

    // Smoothly attenuate near top/bottom projection box faces to prevent hard slab clipping.
    let depth_fade = 1.0 - smoothstep(0.72, 1.0, abs(p_local.y));

    // Normal-angle fade prevents top-down decals from stretching down vertical cliffs/walls.
    let n_view = oct_decode_decal_n(pre.rg);
    let ndot = abs(dot(n_view, normalize(d.axis_view_fade.xyz)));
    let fade_cut = d.axis_view_fade.w;
    var angle_fade: f32 = 1.0;
    if (fade_cut > 0.001) {
        angle_fade = smoothstep(fade_cut * 0.5, fade_cut, ndot);
    }

    let soft = max(d.params.x, 0.005);
    let ring_in = d.params.y;
    let shape_id = d.emissive_shape.w;
    let r = length(p_local.xz);
    var mask: f32 = 1.0;
    var albedo_mul: vec3<f32> = vec3<f32>(1.0);

    if (shape_id < 0.5) {
        // 0: SolidRect
        let edge = max(abs(p_local.x), abs(p_local.z));
        mask = 1.0 - smoothstep(1.0 - soft, 1.0, edge);
    } else if (shape_id < 1.5) {
        // 1: SoftCircle
        mask = 1.0 - smoothstep(1.0 - soft, 1.0, r);
    } else if (shape_id < 2.5) {
        // 2: Ring
        let outer_m = 1.0 - smoothstep(1.0 - soft, 1.0, r);
        let inner_m = smoothstep(ring_in - soft, ring_in, r);
        mask = outer_m * inner_m;
    } else if (shape_id < 3.5) {
        // 3: Crosshair
        let outer_m = (1.0 - smoothstep(1.0 - soft, 1.0, r))
            * smoothstep(ring_in - soft, ring_in, r);
        let bar_w = max(soft * 1.1, 0.05);
        let h_bar = (1.0 - smoothstep(bar_w * 0.5, bar_w, abs(p_local.z)))
            * (1.0 - smoothstep(0.92, 1.0, abs(p_local.x)))
            * smoothstep(0.22, 0.30, abs(p_local.x));
        let v_bar = (1.0 - smoothstep(bar_w * 0.5, bar_w, abs(p_local.x)))
            * (1.0 - smoothstep(0.92, 1.0, abs(p_local.z)))
            * smoothstep(0.22, 0.30, abs(p_local.z));
        mask = max(outer_m, max(h_bar, v_bar));
    } else if (shape_id < 4.5) {
        // 4: ScorchBurst
        let safe_x = select(1.0, p_local.x, abs(p_local.x) + abs(p_local.z) > 1e-5);
        let ang = atan2(p_local.z, safe_x);
        let lobes = 0.80 + 0.14 * sin(ang * 7.0) + 0.06 * cos(ang * 13.0);
        mask = 1.0 - smoothstep(lobes - soft * 1.8, lobes, r);
    } else {
        // 5: Textured
        albedo_mul = tex_sample.rgb;
        let edge = max(abs(p_local.x), abs(p_local.z));
        mask = tex_sample.a * (1.0 - smoothstep(1.0 - soft, 1.0, edge));
    }

    let alpha = clamp(d.color_alpha.a * mask * depth_fade * angle_fade, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard;
    }

    // Reconstruct world-space normal via transpose of orthonormal upper-3x3 view matrix.
    let n_world = normalize(vec3<f32>(
        frame.view[0].x * n_view.x + frame.view[0].y * n_view.y + frame.view[0].z * n_view.z,
        frame.view[1].x * n_view.x + frame.view[1].y * n_view.y + frame.view[1].z * n_view.z,
        frame.view[2].x * n_view.x + frame.view[2].y * n_view.y + frame.view[2].z * n_view.z,
    ));
    let sun_dir = normalize(frame.sun_dir_intensity.xyz);
    let ndotl = max(dot(n_world, sun_dir), 0.0);
    let amb = vec3<f32>(
        decal_pass.tan_xy_amb_rg.z,
        decal_pass.tan_xy_amb_rg.w,
        frame.ground_ambient_hdr_scale.z,
    ) + frame.sky_horizon_near.rgb * 0.22;
    let sun_lit = frame.sun_color_shadow.rgb * (frame.sun_dir_intensity.w * ndotl * 0.55);
    let base_rgb = d.color_alpha.rgb * albedo_mul;
    let lit_base = mix(base_rgb * (amb + sun_lit), base_rgb, d.params.w);
    let hdr_rgb = (lit_base + d.emissive_shape.xyz) * decal_pass.inv_wh_far_scale.w;
    return vec4<f32>(hdr_rgb, alpha);
}

@fragment
fn fs_decal_alpha(in: DecalVsOut) -> @location(0) vec4<f32> {
    return eval_decal(in);
}

@fragment
fn fs_decal_additive(in: DecalVsOut) -> @location(0) vec4<f32> {
    let res = eval_decal(in);
    return vec4<f32>(res.rgb * res.a, 0.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decal_matrices_are_100km_bit_identical_and_project_local_box_accurately() {
        let cam_origin = Camera3d {
            position_world: [0.0, 3.0, 5.0],
            target_world: [0.0, 0.0, 0.0],
            ..Camera3d::default()
        };
        let shift = [100_000.0, -4_500.0, 100_000.0];
        let cam_far = Camera3d {
            position_world: [
                cam_origin.position_world[0] + shift[0],
                cam_origin.position_world[1] + shift[1],
                cam_origin.position_world[2] + shift[2],
            ],
            target_world: [
                cam_origin.target_world[0] + shift[0],
                cam_origin.target_world[1] + shift[1],
                cam_origin.target_world[2] + shift[2],
            ],
            ..cam_origin
        };

        let d_origin = Decal3d::on_surface(
            [1.2, 0.0, -0.5],
            [0.0, 0.0, 1.0],
            0.35,
            [1.5, 0.4, 1.2],
            DecalShape3d::Crosshair,
            [0.9, 0.2, 0.1, 0.95],
        );
        let mut d_far = d_origin;
        d_far.position_world = [
            d_origin.position_world[0] + shift[0],
            d_origin.position_world[1] + shift[1],
            d_origin.position_world[2] + shift[2],
        ];

        let gpu_origin = d_origin.to_gpu(&cam_origin, cam_origin.view_matrix_camera_relative());
        let gpu_far = d_far.to_gpu(&cam_far, cam_far.view_matrix_camera_relative());
        assert_eq!(
            bytemuck::bytes_of(&gpu_origin),
            bytemuck::bytes_of(&gpu_far),
            "decal GPU record must be bit-identical at +100 km world shift"
        );

        // Verify inv_mv maps the camera-relative surface point back to local (0, 0, 0)!
        let view = cam_origin.view_matrix_camera_relative();
        let center_view =
            view.transform_point3(cam_origin.relative_position(d_origin.position_world));
        let inv_mv = Mat4::from_cols_array_2d(&gpu_origin.inv_mv);
        let p_local = inv_mv.transform_point3(center_view);
        assert!(
            p_local.length() < 1e-5,
            "inv_mv must map decal center to local origin, got {p_local:?}"
        );
    }

    #[test]
    fn decal_unit_cube_has_outward_ccw_winding_and_deterministic_batch_digest() {
        let (verts, indices) = decal_unit_cube_geometry();
        for tri in indices.as_chunks::<3>().0 {
            let p0 = Vec3::from_array(verts[usize::try_from(tri[0]).unwrap()]);
            let p1 = Vec3::from_array(verts[usize::try_from(tri[1]).unwrap()]);
            let p2 = Vec3::from_array(verts[usize::try_from(tri[2]).unwrap()]);
            let n = (p1 - p0).cross(p2 - p0);
            let centroid = (p0 + p1 + p2) / 3.0;
            assert!(
                n.dot(centroid) > 0.0,
                "decal cube triangle {tri:?} must have outward CCW winding"
            );
        }

        let mut b1 = DecalBatch3d::new();
        b1.push(Decal3d::ground_ring(
            [0.0, 0.0, 0.0],
            2.0,
            0.5,
            [0.1, 0.9, 1.0, 0.9],
            [0.2, 2.0, 2.5],
        ));
        b1.push(Decal3d::scorch([1.5, 0.0, -1.0], 1.2, 0.4, 0.85));
        let mut b2 = b1.clone();
        assert_eq!(b1.state_digest_u64(), b2.state_digest_u64());
        b2.decals[0].ring_inner = 0.55;
        assert_ne!(b1.state_digest_u64(), b2.state_digest_u64());
    }
}
