//! Smooth bone-weighted 2D skeletal mesh skinning (`SkinnedMesh2d`) and Live2D/Spine-style
//! free-form lattice cage deformation (`MeshCage2d`) for `engine_gpu_2d`.
//!
//! - Eliminates rigid cutout limb gaps at elbows, knees, waists, tails, and capes by smoothly
//!   blending up to 4 [`crate::Rig2d`] bone transforms per vertex via Linear-Blend Skinning (LBS).
//! - Emits standard [`Mesh2d`] geometry directly into [`crate::Renderer2d::render_scene_2d_complete`]
//!   so skinned meshes participate automatically in Y-sorting, `SpriteSwapTable2d` runtime gear
//!   swaps, `flip_x` horizontal mirroring, dynamic 2D lighting + shadows, planar 2D water
//!   reflections, screen-space distortions, and 2D bloom.
//! - Pairs with [`MeshCage2d`] for smooth C¹ free-form lattice warping (breathing torsos,
//!   squash-and-stretch, billowing banners, facial expression deformation).

use engine_gpu::{BlendMode, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::mesh2d::{Mesh2d, Vertex2d};
use crate::rig::{BoneTransform2d, BoneWorld2d, Rig2d, SpriteSwapTable2d};
use crate::sort_key::Layer2d;

/// Maximum grid subdivisions per axis for [`SkinnedMesh2d::from_grid`].
pub const MAX_SKINNED_GRID_SUBDIV_2D: u32 = 64;

/// Maximum control-cell subdivisions per axis for [`MeshCage2d`].
pub const MAX_MESH_CAGE_CELLS_2D: u32 = 16;

/// One vertex of a bone-weighted [`SkinnedMesh2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkinnedVertex2d {
    /// Rest/bind-pose position in local rig pixel coordinates (`root_pos = [0, 0]`, `flip_x = false`).
    pub bind_pos_px: [f32; 2],
    /// Normalized texture coordinates `(u, v)` inside [`SkinnedMesh2d::uv_rect`].
    pub uv: [f32; 2],
    /// Per-vertex linear RGBA tint multiplier.
    pub color: [f32; 4],
    /// Up to 4 influencing bone indices into [`Rig2d::bones`].
    pub bone_indices: [u32; 4],
    /// Normalized blend weights corresponding to `bone_indices` (sum to `1.0`).
    pub bone_weights: [f32; 4],
}

impl Default for SkinnedVertex2d {
    fn default() -> Self {
        Self {
            bind_pos_px: [0.0, 0.0],
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
            bone_indices: [0, 0, 0, 0],
            bone_weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Compact 2D affine matrix `[m00, m01, m10, m11, tx, ty]` representing
/// `x' = m00*x + m01*y + tx`, `y' = m10*x + m11*y + ty`.
#[inline]
fn affine_from_bone(bone: BoneWorld2d) -> [f32; 6] {
    let (s, c) = bone.rotation_rad.sin_cos();
    let sx = bone.scale[0];
    let sy = bone.scale[1];
    [
        c * sx,
        -s * sy,
        s * sx,
        c * sy,
        bone.origin_px[0],
        bone.origin_px[1],
    ]
}

#[inline]
fn clamp_f64_to_f32_finite(v: f64) -> f32 {
    if v.is_finite() {
        #[allow(clippy::cast_possible_truncation)]
        {
            v.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32
        }
    } else {
        0.0
    }
}

#[inline]
fn affine_inverse(m: [f32; 6]) -> [f32; 6] {
    if !m.iter().all(|v| v.is_finite()) {
        return [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    }
    let (m0, m1, m2, m3, m4, m5) = (
        f64::from(m[0]),
        f64::from(m[1]),
        f64::from(m[2]),
        f64::from(m[3]),
        f64::from(m[4]),
        f64::from(m[5]),
    );
    let max_lin = m0.abs().max(m1.abs()).max(m2.abs()).max(m3.abs());
    if max_lin <= 0.0 {
        return [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    }
    let (s0, s1, s2, s3) = (m0 / max_lin, m1 / max_lin, m2 / max_lin, m3 / max_lin);
    let det_scaled = s0 * s3 - s1 * s2;
    if !det_scaled.is_finite() || det_scaled.abs() < 1e-12 {
        return [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    }
    let inv_scaled = 1.0 / (det_scaled * max_lin);
    let a = s3 * inv_scaled;
    let b = -s1 * inv_scaled;
    let c = -s2 * inv_scaled;
    let d = s0 * inv_scaled;
    let tx = -(a * m4 + b * m5);
    let ty = -(c * m4 + d * m5);
    let out = [a, b, c, d, tx, ty];
    if out
        .iter()
        .all(|&v| v.is_finite() && v.abs() <= f64::from(f32::MAX))
    {
        #[allow(clippy::cast_possible_truncation)]
        [a as f32, b as f32, c as f32, d as f32, tx as f32, ty as f32]
    } else {
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    }
}

#[inline]
fn affine_transform_point(m: [f32; 6], p: [f32; 2]) -> [f32; 2] {
    let px = f64::from(p[0]);
    let py = f64::from(p[1]);
    [
        clamp_f64_to_f32_finite(f64::from(m[0]) * px + f64::from(m[1]) * py + f64::from(m[4])),
        clamp_f64_to_f32_finite(f64::from(m[2]) * px + f64::from(m[3]) * py + f64::from(m[5])),
    ]
}

#[inline]
fn point_to_segment_dist_sq_f64(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f64 {
    let fin = |v: f32| -> f64 { if v.is_finite() { f64::from(v) } else { 0.0 } };
    let (px, py) = (fin(p[0]), fin(p[1]));
    let (ax, ay) = (fin(a[0]), fin(a[1]));
    let (bx, by) = (fin(b[0]), fin(b[1]));
    let abx = bx - ax;
    let aby = by - ay;
    let apx = px - ax;
    let apy = py - ay;
    let ab_len_sq = abx * abx + aby * aby;
    let t = if ab_len_sq > 1e-12 && ab_len_sq.is_finite() {
        ((apx * abx + apy * aby) / ab_len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = ax + abx * t;
    let cy = ay + aby * t;
    let dx = px - cx;
    let dy = py - cy;
    let d2 = dx * dx + dy * dy;
    if d2.is_finite() && d2 >= 0.0 {
        d2
    } else {
        f64::MAX
    }
}

/// A bone-weighted 2D mesh that smoothly deforms with a [`Rig2d`] and emits [`Mesh2d`] geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinnedMesh2d {
    /// Named slot used by [`SpriteSwapTable2d`] for runtime texture/UV/tint overrides.
    pub slot_name: String,
    /// Bind-pose weighted vertices.
    pub vertices: Vec<SkinnedVertex2d>,
    /// Triangle index buffer (`3` indices per triangle).
    pub indices: Vec<u32>,
    /// Optional sprite texture slot (`None` renders pure vertex colors).
    pub texture: Option<TextureSlotHandle>,
    /// Base normalized atlas UV rectangle `[u0, v0, u1, v1]` used to remap UVs on swaps.
    pub uv_rect: [f32; 4],
    /// Alpha or additive blend mode.
    pub blend: BlendMode,
    /// Target 2D render layer.
    pub layer: Layer2d,
    /// Optional Y-sort offset added to the rig's `sort_y`.
    pub sort_y_offset: f32,
    /// Deterministic tie-breaker ID.
    pub stable_id: u64,
    /// Precomputed inverse bind-pose 2D affine matrices (`[m00, m01, m10, m11, tx, ty]`) per bone.
    pub inverse_bind_poses: Vec<[f32; 6]>,
}

impl Default for SkinnedMesh2d {
    fn default() -> Self {
        Self {
            slot_name: String::new(),
            vertices: Vec::new(),
            indices: Vec::new(),
            texture: None,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            blend: BlendMode::AlphaBlend,
            layer: Layer2d::ACTORS,
            sort_y_offset: 0.0,
            stable_id: 0,
            inverse_bind_poses: Vec::new(),
        }
    }
}

impl SkinnedMesh2d {
    /// Builds a clean subdivided `cols × rows` triangulated sprite grid in rest rig coordinates
    /// covering `[rect_min_px .. rect_min_px + size_px]`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_grid(
        slot_name: impl Into<String>,
        cols: u32,
        rows: u32,
        rect_min_px: [f32; 2],
        size_px: [f32; 2],
        uv_rect: [f32; 4],
        texture: Option<TextureSlotHandle>,
        layer: Layer2d,
    ) -> Self {
        let cx = cols.clamp(1, MAX_SKINNED_GRID_SUBDIV_2D);
        let ry = rows.clamp(1, MAX_SKINNED_GRID_SUBDIV_2D);
        let vx = cx + 1;
        let vy = ry + 1;

        let cx_f = f64::from(cx);
        let ry_f = f64::from(ry);
        let fin_f64 = |v: f32, fallback: f64| -> f64 {
            if v.is_finite() {
                f64::from(v)
            } else {
                fallback
            }
        };
        let rmin = [fin_f64(rect_min_px[0], 0.0), fin_f64(rect_min_px[1], 0.0)];
        let rsize = [fin_f64(size_px[0], 0.0), fin_f64(size_px[1], 0.0)];
        let clean_uv_rect = [
            if uv_rect[0].is_finite() {
                uv_rect[0]
            } else {
                0.0
            },
            if uv_rect[1].is_finite() {
                uv_rect[1]
            } else {
                0.0
            },
            if uv_rect[2].is_finite() {
                uv_rect[2]
            } else {
                1.0
            },
            if uv_rect[3].is_finite() {
                uv_rect[3]
            } else {
                1.0
            },
        ];
        let uv0 = [f64::from(clean_uv_rect[0]), f64::from(clean_uv_rect[1])];
        let uv1 = [f64::from(clean_uv_rect[2]), f64::from(clean_uv_rect[3])];

        let v_count = usize::try_from(vx.saturating_mul(vy)).unwrap_or(0);
        let i_count = usize::try_from(cx.saturating_mul(ry).saturating_mul(6)).unwrap_or(0);
        let mut vertices = Vec::with_capacity(v_count);
        let mut indices = Vec::with_capacity(i_count);

        for iy in 0..vy {
            let fy = f64::from(iy) / ry_f;
            let py = clamp_f64_to_f32_finite(rmin[1] + rsize[1] * fy);
            let v = clamp_f64_to_f32_finite(uv0[1] + (uv1[1] - uv0[1]) * fy);
            for ix in 0..vx {
                let fx = f64::from(ix) / cx_f;
                let px = clamp_f64_to_f32_finite(rmin[0] + rsize[0] * fx);
                let u = clamp_f64_to_f32_finite(uv0[0] + (uv1[0] - uv0[0]) * fx);
                vertices.push(SkinnedVertex2d {
                    bind_pos_px: [px, py],
                    uv: [u, v],
                    color: [1.0, 1.0, 1.0, 1.0],
                    bone_indices: [0, 0, 0, 0],
                    bone_weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }

        for iy in 0..ry {
            for ix in 0..cx {
                let tl = iy * vx + ix;
                let tr = tl + 1;
                let bl = (iy + 1) * vx + ix;
                let br = bl + 1;
                // Alternating diagonal split avoids directional fold bias under bending!
                if (ix + iy).is_multiple_of(2) {
                    indices.extend_from_slice(&[tl, tr, br, tl, br, bl]);
                } else {
                    indices.extend_from_slice(&[tl, tr, bl, tr, br, bl]);
                }
            }
        }

        Self {
            slot_name: slot_name.into(),
            vertices,
            indices,
            texture,
            uv_rect: clean_uv_rect,
            blend: BlendMode::AlphaBlend,
            layer,
            sort_y_offset: 0.0,
            stable_id: 0,
            inverse_bind_poses: Vec::new(),
        }
    }

    /// Recomputes and caches exact rest-pose inverse bind matrices for all bones of `rig`.
    pub fn bake_inverse_bind_poses(&mut self, rig: &Rig2d) {
        let rest_pose = rig.rest_pose();
        let rest_world = rig.evaluate_world_bones([0.0, 0.0], false, &rest_pose);
        self.inverse_bind_poses = rest_world
            .into_iter()
            .map(|b| affine_inverse(affine_from_bone(b)))
            .collect();
    }

    /// Automatically assigns smooth top-4 bone weights to every vertex based on capsule-segment
    /// distance to the listed `bone_indices` (or all rig bones if `bone_indices` is empty) in
    /// `rig`'s rest pose, and bakes [`Self::inverse_bind_poses`].
    ///
    /// Smaller `falloff_px` produces tighter joint hinges; larger `falloff_px` produces softer,
    /// rubbery bends across joints.
    pub fn auto_bind_to_rig(&mut self, rig: &Rig2d, bone_indices: &[u32], falloff_px: f32) {
        if rig.bones.is_empty() {
            self.inverse_bind_poses.clear();
            return;
        }
        let rest_pose = rig.rest_pose();
        let rest_world = rig.evaluate_world_bones([0.0, 0.0], false, &rest_pose);
        self.inverse_bind_poses = rest_world
            .iter()
            .copied()
            .map(|b| affine_inverse(affine_from_bone(b)))
            .collect();

        let candidate_bones: Vec<u32> = if bone_indices.is_empty() {
            (0..u32::try_from(rig.bones.len()).unwrap_or(0)).collect()
        } else {
            let mut deduped = Vec::with_capacity(bone_indices.len());
            for &bi in bone_indices {
                if usize::try_from(bi).is_ok_and(|i| i < rig.bones.len()) && !deduped.contains(&bi)
                {
                    deduped.push(bi);
                }
            }
            deduped
        };
        if candidate_bones.is_empty() {
            return;
        }

        // Build rest-pose line segments `[origin -> tip]` for each candidate bone.
        let segments: Vec<(u32, [f32; 2], [f32; 2])> = candidate_bones
            .iter()
            .map(|&bi| {
                let idx = usize::try_from(bi).unwrap_or(0);
                let bw = rest_world[idx];
                let m = affine_from_bone(bw);
                let a = bw.origin_px;
                let len = rig.bones[idx].length_px.max(0.0);
                let b = affine_transform_point(m, [len, 0.0]);
                (bi, a, b)
            })
            .collect();

        let sigma = if falloff_px.is_finite() {
            f64::from(falloff_px).clamp(1.0, 1.0e12)
        } else {
            24.0
        };
        let sigma_sq = sigma * sigma;

        for v in &mut self.vertices {
            let mut scored: Vec<(u32, f64)> = segments
                .iter()
                .map(|&(bi, a, b)| {
                    let d2 = point_to_segment_dist_sq_f64(v.bind_pos_px, a, b);
                    let ratio = (d2 / sigma_sq).min(1.0e12);
                    let denom = ratio + 0.05;
                    let w = 1.0 / (denom * denom);
                    let clean_w = if w.is_finite() && w >= 0.0 { w } else { 0.0 };
                    (bi, clean_w)
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scored.truncate(4);

            let mut bi_out = [candidate_bones[0]; 4];
            let mut bw_f64 = [0.0_f64; 4];
            let mut sum = 0.0_f64;
            for (slot, &(bi, w)) in scored.iter().enumerate() {
                bi_out[slot] = bi;
                bw_f64[slot] = w;
                sum += w;
            }
            let bw_out = if sum > 1e-300 && sum.is_finite() {
                #[allow(clippy::cast_possible_truncation)]
                let norm = bw_f64.map(|w| ((w / sum) as f32).clamp(0.0, 1.0));
                norm
            } else {
                [1.0, 0.0, 0.0, 0.0]
            };
            v.bone_indices = bi_out;
            v.bone_weights = bw_out;
        }
    }

    /// Evaluates Linear-Blend Skinning (LBS) against `rig` and `local_poses` at `root_pos_px`
    /// (with full `flip_x` horizontal mirroring and optional [`SpriteSwapTable2d`] overrides),
    /// returning a ready-to-render [`Mesh2d`].
    #[must_use]
    pub fn deform(
        &self,
        rig: &Rig2d,
        local_poses: &[BoneTransform2d],
        root_pos_px: [f32; 2],
        flip_x: bool,
        swaps: Option<&SpriteSwapTable2d>,
        sort_y: f32,
    ) -> Mesh2d {
        // Evaluate bone hierarchy in rig-local space (`root = [0.0, 0.0]`) and multiply/blend in
        // `f64` before adding `clean_root` once at final `[f32; 2]` vertex emission so `+100 km`
        // (`1.0e8 px`) world coordinates never suffer multi-stage `f32` bone-origin quantization,
        // and non-finite `inverse_bind_poses` fall back cleanly to `fallback_pos` instead of `(0, 0)`.
        let local_bones = rig.evaluate_world_bones([0.0, 0.0], flip_x, local_poses);
        let bone_count = local_bones.len();

        let fallback_inv = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut skin_mats_f64: Vec<Option<[f64; 6]>> = Vec::with_capacity(bone_count);
        for (idx, &bw) in local_bones.iter().enumerate() {
            let inv_bind = self
                .inverse_bind_poses
                .get(idx)
                .copied()
                .unwrap_or(fallback_inv);
            if !bw.origin_px[0].is_finite()
                || !bw.origin_px[1].is_finite()
                || !bw.rotation_rad.is_finite()
                || !bw.scale[0].is_finite()
                || !bw.scale[1].is_finite()
                || !inv_bind.iter().all(|v| v.is_finite())
            {
                skin_mats_f64.push(None);
                continue;
            }
            let (s, c) = f64::from(bw.rotation_rad)
                .rem_euclid(std::f64::consts::TAU)
                .sin_cos();
            let sx = f64::from(bw.scale[0]);
            let sy = f64::from(bw.scale[1]);
            let l0 = c * sx;
            let l1 = -s * sy;
            let l2 = s * sx;
            let l3 = c * sy;
            let l4 = f64::from(bw.origin_px[0]);
            let l5 = f64::from(bw.origin_px[1]);
            let (r0, r1, r2, r3, r4, r5) = (
                f64::from(inv_bind[0]),
                f64::from(inv_bind[1]),
                f64::from(inv_bind[2]),
                f64::from(inv_bind[3]),
                f64::from(inv_bind[4]),
                f64::from(inv_bind[5]),
            );
            let m = [
                l0 * r0 + l1 * r2,
                l0 * r1 + l1 * r3,
                l2 * r0 + l3 * r2,
                l2 * r1 + l3 * r3,
                l0 * r4 + l1 * r5 + l4,
                l2 * r4 + l3 * r5 + l5,
            ];
            if m.iter().all(|v| v.is_finite()) {
                skin_mats_f64.push(Some(m));
            } else {
                skin_mats_f64.push(None);
            }
        }

        let ov = swaps.and_then(|s| s.overrides.get(&self.slot_name));
        let texture = ov.map_or(self.texture, |o| Some(o.texture));
        let raw_src_uv = self.uv_rect;
        let src_uv = [
            if raw_src_uv[0].is_finite() {
                f64::from(raw_src_uv[0])
            } else {
                0.0
            },
            if raw_src_uv[1].is_finite() {
                f64::from(raw_src_uv[1])
            } else {
                0.0
            },
            if raw_src_uv[2].is_finite() {
                f64::from(raw_src_uv[2])
            } else {
                1.0
            },
            if raw_src_uv[3].is_finite() {
                f64::from(raw_src_uv[3])
            } else {
                1.0
            },
        ];
        let raw_dst_uv = ov.map_or(raw_src_uv, |o| o.uv_rect);
        let dst_uv = [
            if raw_dst_uv[0].is_finite() {
                f64::from(raw_dst_uv[0])
            } else {
                0.0
            },
            if raw_dst_uv[1].is_finite() {
                f64::from(raw_dst_uv[1])
            } else {
                0.0
            },
            if raw_dst_uv[2].is_finite() {
                f64::from(raw_dst_uv[2])
            } else {
                1.0
            },
            if raw_dst_uv[3].is_finite() {
                f64::from(raw_dst_uv[3])
            } else {
                1.0
            },
        ];
        let ov_tint = ov.and_then(|o| o.tint).unwrap_or([1.0, 1.0, 1.0, 1.0]);
        let src_du = src_uv[2] - src_uv[0];
        let src_dv = src_uv[3] - src_uv[1];
        let remap_uv = ov.is_some();

        let clean_root = [
            if root_pos_px[0].is_finite() {
                root_pos_px[0]
            } else {
                0.0
            },
            if root_pos_px[1].is_finite() {
                root_pos_px[1]
            } else {
                0.0
            },
        ];
        let mut out_verts = Vec::with_capacity(self.vertices.len());
        for sv in &self.vertices {
            let bind_pos = [
                if sv.bind_pos_px[0].is_finite() {
                    sv.bind_pos_px[0]
                } else {
                    0.0
                },
                if sv.bind_pos_px[1].is_finite() {
                    sv.bind_pos_px[1]
                } else {
                    0.0
                },
            ];
            let mut px = 0.0_f64;
            let mut py = 0.0_f64;
            let mut w_sum = 0.0_f64;

            for slot in 0..4 {
                let w = sv.bone_weights[slot];
                if !w.is_finite() || w <= 0.0 {
                    continue;
                }
                if let Ok(b_idx) = usize::try_from(sv.bone_indices[slot])
                    && let Some(Some(m)) = skin_mats_f64.get(b_idx)
                {
                    let bx = f64::from(bind_pos[0]);
                    let by = f64::from(bind_pos[1]);
                    let tp_x = m[0] * bx + m[1] * by + m[4];
                    let tp_y = m[2] * bx + m[3] * by + m[5];
                    if tp_x.is_finite() && tp_y.is_finite() {
                        let wf = f64::from(w);
                        px += tp_x * wf;
                        py += tp_y * wf;
                        w_sum += wf;
                    }
                }
            }

            let sign_x = if flip_x { -1.0_f64 } else { 1.0_f64 };
            let root_x = f64::from(clean_root[0]);
            let root_y = f64::from(clean_root[1]);
            #[allow(clippy::cast_possible_truncation)]
            let fallback_pos = [
                (root_x + f64::from(bind_pos[0]) * sign_x) as f32,
                (root_y + f64::from(bind_pos[1])) as f32,
            ];
            let pos_px = if w_sum.is_finite() && w_sum > 1e-6 {
                #[allow(clippy::cast_possible_truncation)]
                let cand = [(root_x + px / w_sum) as f32, (root_y + py / w_sum) as f32];
                if cand[0].is_finite() && cand[1].is_finite() {
                    cand
                } else {
                    fallback_pos
                }
            } else {
                fallback_pos
            };

            let raw_uv = [
                if sv.uv[0].is_finite() { sv.uv[0] } else { 0.0 },
                if sv.uv[1].is_finite() { sv.uv[1] } else { 0.0 },
            ];
            let uv = if remap_uv {
                let fx = if src_du.abs() > 1.0e-9 {
                    ((f64::from(raw_uv[0]) - src_uv[0]) / src_du).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let fy = if src_dv.abs() > 1.0e-9 {
                    ((f64::from(raw_uv[1]) - src_uv[1]) / src_dv).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                [
                    clamp_f64_to_f32_finite(dst_uv[0] + (dst_uv[2] - dst_uv[0]) * fx),
                    clamp_f64_to_f32_finite(dst_uv[1] + (dst_uv[3] - dst_uv[1]) * fy),
                ]
            } else {
                raw_uv
            };

            let mul_chan = |a: f32, b: f32| -> f32 {
                let ca = if a.is_finite() { f64::from(a) } else { 1.0 };
                let cb = if b.is_finite() { f64::from(b) } else { 1.0 };
                clamp_f64_to_f32_finite(ca * cb)
            };
            out_verts.push(Vertex2d {
                pos_px: [
                    clamp_f64_to_f32_finite(f64::from(pos_px[0])),
                    clamp_f64_to_f32_finite(f64::from(pos_px[1])),
                ],
                uv,
                color: [
                    mul_chan(sv.color[0], ov_tint[0]),
                    mul_chan(sv.color[1], ov_tint[1]),
                    mul_chan(sv.color[2], ov_tint[2]),
                    mul_chan(sv.color[3], ov_tint[3]),
                ],
            });
        }

        // Preserve consistent triangle winding when horizontally mirrored.
        let mut out_indices = self.indices.clone();
        if flip_x {
            for tri in out_indices.as_chunks_mut::<3>().0 {
                tri.swap(1, 2);
            }
        }

        let clean_sort_y = clamp_f64_to_f32_finite(
            (if sort_y.is_finite() {
                f64::from(sort_y)
            } else {
                0.0
            }) + (if self.sort_y_offset.is_finite() {
                f64::from(self.sort_y_offset)
            } else {
                0.0
            }),
        );
        Mesh2d {
            vertices: out_verts,
            indices: out_indices,
            texture,
            blend: self.blend,
            layer: self.layer,
            sort_y: clean_sort_y,
            clip_rect_px: None,
            stable_id: self.stable_id,
        }
    }

    /// Fixed-width cross-platform FNV-1a 64-bit digest over deformed vertices (`pos_px`, `uv`,
    /// `color`) and triangle `indices`.
    #[must_use]
    pub fn deformed_digest_u64(
        &self,
        rig: &Rig2d,
        local_poses: &[BoneTransform2d],
        root_pos_px: [f32; 2],
        flip_x: bool,
    ) -> u64 {
        let mesh = self.deform(rig, local_poses, root_pos_px, flip_x, None, 0.0);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let canon_f32 = |val: f32| -> [u8; 4] {
            let bits = if val.is_nan() {
                0x7fc0_0000_u32
            } else if val == 0.0 {
                0_u32
            } else {
                val.to_bits()
            };
            bits.to_le_bytes()
        };
        let v_len = u64::try_from(mesh.vertices.len()).unwrap_or(0);
        mix(&mut h, &v_len.to_le_bytes());
        for v in &mesh.vertices {
            for val in [
                v.pos_px[0],
                v.pos_px[1],
                v.uv[0],
                v.uv[1],
                v.color[0],
                v.color[1],
                v.color[2],
                v.color[3],
            ] {
                mix(&mut h, &canon_f32(val));
            }
        }
        let i_len = u64::try_from(mesh.indices.len()).unwrap_or(0);
        mix(&mut h, &i_len.to_le_bytes());
        for &idx in &mesh.indices {
            mix(&mut h, &idx.to_le_bytes());
        }
        h
    }
}

#[derive(Deserialize)]
struct MeshCage2dRaw {
    cols: u32,
    rows: u32,
    bounds_min_px: [f32; 2],
    bounds_size_px: [f32; 2],
    offsets_px: Vec<[f32; 2]>,
}

impl TryFrom<MeshCage2dRaw> for MeshCage2d {
    type Error = &'static str;

    fn try_from(raw: MeshCage2dRaw) -> Result<Self, Self::Error> {
        if raw.cols == 0
            || raw.rows == 0
            || raw.cols > MAX_MESH_CAGE_CELLS_2D
            || raw.rows > MAX_MESH_CAGE_CELLS_2D
        {
            return Err("MeshCage2d cols/rows must be within 1..=MAX_MESH_CAGE_CELLS_2D");
        }
        if !raw.bounds_min_px[0].is_finite()
            || !raw.bounds_min_px[1].is_finite()
            || !raw.bounds_size_px[0].is_finite()
            || !raw.bounds_size_px[1].is_finite()
            || raw.bounds_size_px[0] <= 0.0
            || raw.bounds_size_px[1] <= 0.0
            || !raw
                .offsets_px
                .iter()
                .all(|o| o[0].is_finite() && o[1].is_finite())
        {
            return Err(
                "MeshCage2d bounds and offsets must be finite with positive bounds_size_px",
            );
        }
        let expected = u64::from(raw.cols + 1) * u64::from(raw.rows + 1);
        if u64::try_from(raw.offsets_px.len()).ok() != Some(expected) {
            return Err("MeshCage2d offsets_px length must equal (cols + 1) * (rows + 1)");
        }
        Ok(Self {
            cols: raw.cols,
            rows: raw.rows,
            bounds_min_px: raw.bounds_min_px,
            bounds_size_px: raw.bounds_size_px,
            offsets_px: raw.offsets_px,
        })
    }
}

/// Live2D / Spine-style free-form 2D lattice deformation cage (`(cols+1) × (rows+1)` control points).
///
/// Applies smooth C¹ Hermite-weighted displacement deltas across any [`Mesh2d`] (including
/// outputs of [`SkinnedMesh2d::deform`]) for breathing torsos, squash-and-stretch, wind-billowing
/// banners, and expressive character warps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "MeshCage2dRaw")]
pub struct MeshCage2d {
    cols: u32,
    rows: u32,
    bounds_min_px: [f32; 2],
    bounds_size_px: [f32; 2],
    offsets_px: Vec<[f32; 2]>,
}

impl MeshCage2d {
    /// Creates an identity deformation cage spanning `[bounds_min_px .. bounds_min_px + bounds_size_px]`.
    #[must_use]
    pub fn new(cols: u32, rows: u32, bounds_min_px: [f32; 2], bounds_size_px: [f32; 2]) -> Self {
        let c = cols.clamp(1, MAX_MESH_CAGE_CELLS_2D);
        let r = rows.clamp(1, MAX_MESH_CAGE_CELLS_2D);
        let count = usize::try_from((c + 1).saturating_mul(r + 1)).unwrap_or(4);
        let clean_min = [
            if bounds_min_px[0].is_finite() {
                bounds_min_px[0]
            } else {
                0.0
            },
            if bounds_min_px[1].is_finite() {
                bounds_min_px[1]
            } else {
                0.0
            },
        ];
        let clean_size = [
            if bounds_size_px[0].is_finite() && bounds_size_px[0] > 0.0 {
                bounds_size_px[0].max(1e-3)
            } else {
                1.0
            },
            if bounds_size_px[1].is_finite() && bounds_size_px[1] > 0.0 {
                bounds_size_px[1].max(1e-3)
            } else {
                1.0
            },
        ];
        Self {
            cols: c,
            rows: r,
            bounds_min_px: clean_min,
            bounds_size_px: clean_size,
            offsets_px: vec![[0.0, 0.0]; count],
        }
    }

    /// Number of horizontal lattice cells (`cols + 1` control points across X).
    #[must_use]
    pub const fn cols(&self) -> u32 {
        self.cols
    }

    /// Number of vertical lattice cells (`rows + 1` control points across Y).
    #[must_use]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    /// Sets the displacement delta (in pixels) of control point `(ix, iy)`.
    pub fn set_offset(&mut self, ix: u32, iy: u32, delta_px: [f32; 2]) {
        if !delta_px[0].is_finite() || !delta_px[1].is_finite() {
            return;
        }
        if ix <= self.cols
            && iy <= self.rows
            && let Ok(idx) = usize::try_from(iy * (self.cols + 1) + ix)
            && let Some(slot) = self.offsets_px.get_mut(idx)
        {
            *slot = delta_px;
        }
    }

    /// Returns the displacement delta of control point `(ix, iy)`.
    #[must_use]
    pub fn offset(&self, ix: u32, iy: u32) -> [f32; 2] {
        let cx = ix.min(self.cols);
        let cy = iy.min(self.rows);
        usize::try_from(cy * (self.cols + 1) + cx)
            .ok()
            .and_then(|idx| self.offsets_px.get(idx).copied())
            .unwrap_or([0.0, 0.0])
    }

    /// Evaluates the smooth Hermite-interpolated cage displacement at `pos_px`.
    #[must_use]
    pub fn sample_displacement(&self, pos_px: [f32; 2]) -> [f32; 2] {
        if !pos_px[0].is_finite()
            || !pos_px[1].is_finite()
            || !self.bounds_min_px[0].is_finite()
            || !self.bounds_min_px[1].is_finite()
            || !self.bounds_size_px[0].is_finite()
            || !self.bounds_size_px[1].is_finite()
            || self.bounds_size_px[0] <= 0.0
            || self.bounds_size_px[1] <= 0.0
        {
            return [0.0, 0.0];
        }
        let u = ((f64::from(pos_px[0]) - f64::from(self.bounds_min_px[0]))
            / f64::from(self.bounds_size_px[0]))
        .clamp(0.0, 1.0);
        let v = ((f64::from(pos_px[1]) - f64::from(self.bounds_min_px[1]))
            / f64::from(self.bounds_size_px[1]))
        .clamp(0.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let (u, v) = (u as f32, v as f32);

        let cols_f = f32::from(u16::try_from(self.cols).unwrap_or(1));
        let rows_f = f32::from(u16::try_from(self.rows).unwrap_or(1));

        let gx = u * cols_f;
        let gy = v * rows_f;
        let x0_f = gx.floor();
        let y0_f = gy.floor();
        // Bounded to 0.0..=MAX_MESH_CAGE_CELLS_2D (<= 16.0).
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ix0 = (x0_f as u32).min(self.cols);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let iy0 = (y0_f as u32).min(self.rows);
        let ix1 = (ix0 + 1).min(self.cols);
        let iy1 = (iy0 + 1).min(self.rows);

        let tx_lin = (gx - x0_f).clamp(0.0, 1.0);
        let ty_lin = (gy - y0_f).clamp(0.0, 1.0);
        let tx = tx_lin * tx_lin * (3.0 - 2.0 * tx_lin);
        let ty = ty_lin * ty_lin * (3.0 - 2.0 * ty_lin);

        let d00 = self.offset(ix0, iy0);
        let d10 = self.offset(ix1, iy0);
        let d01 = self.offset(ix0, iy1);
        let d11 = self.offset(ix1, iy1);

        let lerp64 = |a: f32, b: f32, t: f32| -> f64 {
            let af = if a.is_finite() { f64::from(a) } else { 0.0 };
            let bf = if b.is_finite() { f64::from(b) } else { 0.0 };
            let tf = if t.is_finite() {
                f64::from(t).clamp(0.0, 1.0)
            } else {
                0.0
            };
            af + (bf - af) * tf
        };
        let top_x = lerp64(d00[0], d10[0], tx);
        let top_y = lerp64(d00[1], d10[1], tx);
        let bot_x = lerp64(d01[0], d11[0], tx);
        let bot_y = lerp64(d01[1], d11[1], tx);
        let ty_f = if ty.is_finite() {
            f64::from(ty).clamp(0.0, 1.0)
        } else {
            0.0
        };
        [
            clamp_f64_to_f32_finite(top_x + (bot_x - top_x) * ty_f),
            clamp_f64_to_f32_finite(top_y + (bot_y - top_y) * ty_f),
        ]
    }

    /// Applies the cage displacement field in place to every vertex of `mesh`.
    pub fn warp_mesh(&self, mesh: &mut Mesh2d) {
        for v in &mut mesh.vertices {
            let d = self.sample_displacement(v.pos_px);
            let vx = if v.pos_px[0].is_finite() {
                f64::from(v.pos_px[0])
            } else {
                0.0
            };
            let vy = if v.pos_px[1].is_finite() {
                f64::from(v.pos_px[1])
            } else {
                0.0
            };
            v.pos_px[0] = clamp_f64_to_f32_finite(vx + f64::from(d[0]));
            v.pos_px[1] = clamp_f64_to_f32_finite(vy + f64::from(d[1]));
        }
    }

    /// Deterministic cross-width FNV-1a 64-bit digest over cage dimensions, bounds, and control offsets.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_f32 = |state: &mut u64, f: f32| {
            let bits = if f == 0.0 {
                0u32
            } else if f.is_nan() {
                0x7fc0_0000u32
            } else {
                f.to_bits()
            };
            *state ^= u64::from(bits);
            *state = state.wrapping_mul(0x0100_0000_01b3);
        };
        for val in [u64::from(self.cols), u64::from(self.rows)] {
            h ^= val;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for f in [
            self.bounds_min_px[0],
            self.bounds_min_px[1],
            self.bounds_size_px[0],
            self.bounds_size_px[1],
        ] {
            mix_f32(&mut h, f);
        }
        for &[dx, dy] in &self.offsets_px {
            mix_f32(&mut h, dx);
            mix_f32(&mut h, dy);
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::{Bone2d, FabrikIk2d, solve_fabrik_ik_2d};

    fn make_chain_rig() -> Rig2d {
        Rig2d {
            bones: vec![
                Bone2d {
                    name: "seg0".to_owned(),
                    parent: None,
                    length_px: 20.0,
                    rest_local: BoneTransform2d::default(),
                },
                Bone2d {
                    name: "seg1".to_owned(),
                    parent: Some(0),
                    length_px: 20.0,
                    rest_local: BoneTransform2d {
                        pos_px: [20.0, 0.0],
                        ..BoneTransform2d::default()
                    },
                },
                Bone2d {
                    name: "seg2".to_owned(),
                    parent: Some(1),
                    length_px: 20.0,
                    rest_local: BoneTransform2d {
                        pos_px: [20.0, 0.0],
                        ..BoneTransform2d::default()
                    },
                },
                Bone2d {
                    name: "tip_end".to_owned(),
                    parent: Some(2),
                    length_px: 0.0,
                    rest_local: BoneTransform2d {
                        pos_px: [20.0, 0.0],
                        ..BoneTransform2d::default()
                    },
                },
            ],
            attachments: Vec::new(),
        }
    }

    #[test]
    fn rest_pose_skinning_is_exact_identity_and_bent_ik_deforms_tip_smoothly() {
        let rig = make_chain_rig();
        let mut sm = SkinnedMesh2d::from_grid(
            "tail",
            12,
            2,
            [0.0, -5.0],
            [60.0, 10.0],
            [0.0, 0.0, 1.0, 1.0],
            None,
            Layer2d::ACTORS,
        );
        sm.auto_bind_to_rig(&rig, &[0, 1, 2], 6.0);

        let rest = rig.rest_pose();
        let rest_mesh = sm.deform(&rig, &rest, [40.0, 50.0], false, None, 50.0);
        for (sv, dv) in sm.vertices.iter().zip(rest_mesh.vertices.iter()) {
            assert!((dv.pos_px[0] - (40.0 + sv.bind_pos_px[0])).abs() < 1e-4);
            assert!((dv.pos_px[1] - (50.0 + sv.bind_pos_px[1])).abs() < 1e-4);
        }

        // Bend the chain smoothly up-and-left via FABRIK IK!
        let mut bent_pose = rest.clone();
        let ik = FabrikIk2d {
            chain_bones: vec![0, 1, 2, 3],
            target_world_px: [68.0, 18.0],
            bend_hint_clockwise: Some(false),
            max_iterations: 20,
            tolerance_px: 0.05,
            weight: 1.0,
        };
        let res = solve_fabrik_ik_2d(&rig, [40.0, 50.0], false, &mut bent_pose, &ik);
        assert!(
            res.solved && res.residual_error_px < 0.25,
            "FABRIK solved={} err={}",
            res.solved,
            res.residual_error_px
        );

        let bent_mesh = sm.deform(&rig, &bent_pose, [40.0, 50.0], false, None, 50.0);
        // Middle-right tip vertex (row 1, col 12) should move cleanly to the IK target!
        let tip_idx = 13 + 12; // row 1 (vy=3, vx=13) col 12
        let tip = bent_mesh.vertices[tip_idx].pos_px;
        let tip_dist = ((tip[0] - 68.0).powi(2) + (tip[1] - 18.0).powi(2)).sqrt();
        assert!(
            tip_dist < 1.5,
            "skinned tip vertex must follow FABRIK IK tip within 1.5 px, got {tip:?} (dist={tip_dist})"
        );

        // Horizontal mirror flip_x reflects tip across root_x = 40.0 cleanly!
        let flipped_mesh = sm.deform(&rig, &bent_pose, [40.0, 50.0], true, None, 50.0);
        let tip_flip = flipped_mesh.vertices[tip_idx].pos_px;
        assert!(
            (tip_flip[0] - (80.0 - tip[0])).abs() < 0.05 && (tip_flip[1] - tip[1]).abs() < 0.05,
            "flip_x must mirror deformed vertex across root_x: orig={tip:?} flip={tip_flip:?}"
        );
        assert_ne!(
            sm.deformed_digest_u64(&rig, &rest, [40.0, 50.0], false),
            sm.deformed_digest_u64(&rig, &bent_pose, [40.0, 50.0], false)
        );
    }

    #[test]
    fn mesh_cage_2d_warps_interior_smoothly_and_leaves_pinned_corners_exact() {
        let mut mesh = SkinnedMesh2d::from_grid(
            "flag",
            4,
            4,
            [10.0, 20.0],
            [40.0, 40.0],
            [0.0, 0.0, 1.0, 1.0],
            None,
            Layer2d::ACTORS,
        )
        .deform(
            &Rig2d {
                bones: vec![],
                attachments: vec![],
            },
            &[],
            [0.0, 0.0],
            false,
            None,
            0.0,
        );

        let mut cage = MeshCage2d::new(2, 2, [10.0, 20.0], [40.0, 40.0]);
        cage.set_offset(1, 1, [8.0, -10.0]); // Pull center control point!
        let before_corner = mesh.vertices[0].pos_px;
        let before_center = mesh.vertices[12].pos_px; // (2,2) in 5x5 grid
        cage.warp_mesh(&mut mesh);

        assert_eq!(mesh.vertices[0].pos_px, before_corner);
        assert!((mesh.vertices[12].pos_px[0] - (before_center[0] + 8.0)).abs() < 1e-4);
        assert!((mesh.vertices[12].pos_px[1] - (before_center[1] - 10.0)).abs() < 1e-4);
    }
}
