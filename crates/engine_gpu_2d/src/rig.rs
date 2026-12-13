//! Deterministic 2D cutout skeletal rigging, runtime sprite swaps, fixed-tick crossfade blending,
//! and analytic 2-bone 2D Inverse Kinematics (`solve_two_bone_ik_2d`) for `engine_gpu_2d`.
//!
//! Emits standard [`Sprite2d`] instances directly into [`crate::Renderer2d`] so skeletal
//! characters participate automatically in `NativeBindingArray` single-draw batching, Y-sorting,
//! pixel-perfect cameras, and dynamic 2D lighting with raycast shadows.

use std::collections::BTreeMap;

use engine_gpu::{BlendMode, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::renderer::Sprite2d;
use crate::sort_key::Layer2d;

/// Shortest-arc angle interpolation in radians (wraps delta into `[-π, π]`).
#[must_use]
pub fn lerp_angle_rad(a: f32, b: f32, t: f32) -> f32 {
    let a_clean = if a.is_finite() { a } else { 0.0 };
    let w = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if w <= 0.0 || !b.is_finite() {
        return a_clean;
    }
    let delta_f64 = (f64::from(b) - f64::from(a_clean)).rem_euclid(std::f64::consts::TAU);
    let signed_delta = if delta_f64 > std::f64::consts::PI {
        delta_f64 - std::f64::consts::TAU
    } else {
        delta_f64
    };
    #[allow(clippy::cast_possible_truncation)]
    let out = (f64::from(a_clean) + signed_delta * f64::from(w)) as f32;
    if out.is_finite() { out } else { a_clean }
}

/// Local 2D bone transform relative to its parent bone (Y-down pixel coordinates).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoneTransform2d {
    /// Local offset from parent origin in pixels.
    pub pos_px: [f32; 2],
    /// Local rotation in radians (clockwise in Y-down screen space, matching [`Sprite2d::rotation_rad`]).
    pub rotation_rad: f32,
    /// Local scale factor (`[1.0, 1.0]` default).
    pub scale: [f32; 2],
}

impl Default for BoneTransform2d {
    fn default() -> Self {
        Self {
            pos_px: [0.0, 0.0],
            rotation_rad: 0.0,
            scale: [1.0, 1.0],
        }
    }
}

impl BoneTransform2d {
    /// Smoothly blends `self` toward `other` by `weight` (`0.0..=1.0`) with shortest-arc rotation.
    #[must_use]
    pub fn blend(self, other: Self, weight: f32) -> Self {
        let fin = |v: f32, default: f32| if v.is_finite() { v } else { default };
        let lerp_fin = |a: f32, b: f32, t: f32, default: f32| -> f32 {
            let ca = fin(a, default);
            let cb = fin(b, ca);
            let r = f64::from(ca) + (f64::from(cb) - f64::from(ca)) * f64::from(t);
            #[allow(clippy::cast_possible_truncation)]
            let out = r as f32;
            fin(out, ca)
        };
        let w = if weight.is_finite() {
            weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            pos_px: [
                lerp_fin(self.pos_px[0], other.pos_px[0], w, 0.0),
                lerp_fin(self.pos_px[1], other.pos_px[1], w, 0.0),
            ],
            rotation_rad: lerp_angle_rad(self.rotation_rad, other.rotation_rad, w),
            scale: [
                lerp_fin(self.scale[0], other.scale[0], w, 1.0),
                lerp_fin(self.scale[1], other.scale[1], w, 1.0),
            ],
        }
    }
}

/// Resolved world-space 2D bone transform produced by [`Rig2d::evaluate_world_bones`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneWorld2d {
    /// World-space bone origin in pixels.
    pub origin_px: [f32; 2],
    /// World-space rotation in radians.
    pub rotation_rad: f32,
    /// Cumulative world-space scale (`scale[0] < 0.0` indicates horizontal mirror).
    pub scale: [f32; 2],
}

/// One bone in a 2D cutout [`Rig2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bone2d {
    /// Human-readable bone name (e.g. `"torso"`, `"upper_arm"`, `"forearm"`, `"hand"`).
    pub name: String,
    /// Optional parent bone index (`0..bones.len()`).
    pub parent: Option<u32>,
    /// Visual/kinematic bone length along local `+X` in pixels (informational for editors/gizmos).
    pub length_px: f32,
    /// Default bind/rest local transform.
    pub rest_local: BoneTransform2d,
}

/// A sprite limb/part attached to one bone of a [`Rig2d`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpriteAttachment2d {
    /// Named slot used by [`SpriteSwapTable2d`] for runtime gear/expression swaps (e.g. `"weapon"`).
    pub slot_name: String,
    /// Index into [`Rig2d::bones`].
    pub bone_index: u32,
    /// Default sprite texture slot handle.
    pub texture: TextureSlotHandle,
    /// Normalized atlas UV `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Unscaled sprite dimensions in logical pixels.
    pub size_px: [f32; 2],
    /// Pivot point inside the sprite (`[0.5, 0.5]` = center, `[0.0, 0.5]` = left-middle joint pivot).
    pub pivot_uv: [f32; 2],
    /// Local offset from the bone origin before bone rotation.
    pub local_offset_px: [f32; 2],
    /// Additional rotation offset relative to the bone angle (radians).
    pub rotation_offset_rad: f32,
    /// Linear RGBA tint multiplier.
    pub tint: [f32; 4],
    /// Intra-rig draw order (smaller draws behind larger).
    pub z_order: i16,
    /// Horizontal UV mirror flag.
    pub flip_x: bool,
    /// Vertical UV mirror flag.
    pub flip_y: bool,
}

/// Runtime sprite override applied to one named attachment slot via [`SpriteSwapTable2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteSwapOverride2d {
    /// Replacement texture slot handle.
    pub texture: TextureSlotHandle,
    /// Replacement normalized UV rect `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Optional replacement RGBA tint.
    pub tint: Option<[f32; 4]>,
    /// Optional replacement sprite pixel dimensions.
    pub size_px: Option<[f32; 2]>,
}

/// Deterministic `BTreeMap`-backed runtime sprite swap table (`slot_name -> override`).
///
/// Allows swapping weapons, armor, hats, or facial expressions on a [`Rig2d`] without cloning
/// skeletons or animation clips.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SpriteSwapTable2d {
    /// Named slot overrides in deterministic sorted order.
    pub overrides: BTreeMap<String, SpriteSwapOverride2d>,
}

impl SpriteSwapTable2d {
    /// Inserts or replaces a runtime sprite swap for `slot_name`.
    pub fn set_slot(&mut self, slot_name: impl Into<String>, ov: SpriteSwapOverride2d) {
        self.overrides.insert(slot_name.into(), ov);
    }

    /// Removes a runtime override so `slot_name` reverts to its default attachment sprite.
    pub fn clear_slot(&mut self, slot_name: &str) {
        self.overrides.remove(slot_name);
    }
}

/// Articulated 2D cutout skeletal rig with named sprite attachments.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Rig2d {
    /// Ordered bone hierarchy (safe against unsorted parents or accidental cycles).
    pub bones: Vec<Bone2d>,
    /// Sprite parts attached to bones.
    pub attachments: Vec<SpriteAttachment2d>,
}

#[inline]
fn rotate_2d(v: [f32; 2], rad: f32) -> [f32; 2] {
    let (s, c) = rad.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

impl Rig2d {
    /// Returns the rest-pose local transforms for every bone.
    #[must_use]
    pub fn rest_pose(&self) -> Vec<BoneTransform2d> {
        self.bones.iter().map(|b| b.rest_local).collect()
    }

    /// Evaluates rig-root-relative `f64` bone transforms `(rel_origin_px, rotation_rad, scale, parent_handedness)`
    /// so `+100 km` (`1.0e8 px`) world offsets never lose sub-pixel bone lengths in IK or world evaluation.
    fn evaluate_rel_bones_f64(
        &self,
        flip_x: bool,
        local_poses: &[BoneTransform2d],
    ) -> Vec<([f64; 2], f64, [f64; 2], f32)> {
        let count = self.bones.len();
        let root_scale_x = if flip_x { -1.0_f64 } else { 1.0_f64 };
        let clean_pos = |p: [f32; 2]| -> [f64; 2] {
            [
                if p[0].is_finite() {
                    f64::from(p[0])
                } else {
                    0.0
                },
                if p[1].is_finite() {
                    f64::from(p[1])
                } else {
                    0.0
                },
            ]
        };
        let clean_rot = |r: f32| -> f64 { if r.is_finite() { f64::from(r) } else { 0.0 } };
        let clean_scale = |s: [f32; 2]| -> [f64; 2] {
            [
                if s[0].is_finite() {
                    f64::from(s[0].clamp(-1.0e6, 1.0e6))
                } else {
                    1.0
                },
                if s[1].is_finite() {
                    f64::from(s[1].clamp(-1.0e6, 1.0e6))
                } else {
                    1.0
                },
            ]
        };
        type RelBoneStateF64 = ([f64; 2], f64, [f64; 2], f32);
        let clamp_f64 = |v: f64, fb: f64| -> f64 { if v.is_finite() { v } else { fb } };
        let mut resolved: Vec<Option<RelBoneStateF64>> = vec![None; count];
        let mut stack = Vec::new();

        for start in 0..count {
            if resolved[start].is_some() {
                continue;
            }
            stack.clear();
            let mut cur = start;
            for _ in 0..=count {
                if resolved[cur].is_some() {
                    break;
                }
                stack.push(cur);
                if let Some(p_u32) = self.bones[cur].parent
                    && let Ok(p) = usize::try_from(p_u32)
                    && p < count
                    && p != cur
                    && !stack.contains(&p)
                {
                    cur = p;
                } else {
                    break;
                }
            }

            while let Some(idx) = stack.pop() {
                let raw_local = local_poses
                    .get(idx)
                    .copied()
                    .unwrap_or(self.bones[idx].rest_local);
                let l_pos = clean_pos(raw_local.pos_px);
                let l_rot = clean_rot(raw_local.rotation_rad);
                let l_scale = clean_scale(raw_local.scale);
                let (p_orig, p_rot, p_scale) = self.bones[idx]
                    .parent
                    .and_then(|p| usize::try_from(p).ok())
                    .and_then(|p| resolved.get(p).copied().flatten())
                    .map_or(([0.0, 0.0], 0.0, [root_scale_x, 1.0]), |(o, r, s, _)| {
                        (o, r, s)
                    });
                let sx = clamp_f64(l_pos[0] * p_scale[0], 0.0);
                let sy = clamp_f64(l_pos[1] * p_scale[1], 0.0);
                let (sin_r, cos_r) = p_rot.rem_euclid(std::f64::consts::TAU).sin_cos();
                let rx = clamp_f64(sx * cos_r - sy * sin_r, 0.0);
                let ry = clamp_f64(sx * sin_r + sy * cos_r, 0.0);
                let parent_handed = if (p_scale[0] * p_scale[1]) < 0.0 {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                let next_scale = [
                    clamp_f64(p_scale[0] * l_scale[0], 1.0).clamp(-1.0e12, 1.0e12),
                    clamp_f64(p_scale[1] * l_scale[1], 1.0).clamp(-1.0e12, 1.0e12),
                ];
                resolved[idx] = Some((
                    [
                        clamp_f64(p_orig[0] + rx, 0.0),
                        clamp_f64(p_orig[1] + ry, 0.0),
                    ],
                    clamp_f64(p_rot + l_rot * f64::from(parent_handed), 0.0),
                    next_scale,
                    parent_handed,
                ));
            }
        }

        let root_handed = if flip_x { -1.0_f32 } else { 1.0_f32 };
        resolved
            .into_iter()
            .map(|b| b.unwrap_or(([0.0, 0.0], 0.0, [root_scale_x, 1.0], root_handed)))
            .collect()
    }

    /// Evaluates world-space transforms for every bone safely (cycle-guarded and parent-order agnostic).
    #[must_use]
    pub fn evaluate_world_bones(
        &self,
        root_pos_px: [f32; 2],
        flip_x: bool,
        local_poses: &[BoneTransform2d],
    ) -> Vec<BoneWorld2d> {
        let rx = if root_pos_px[0].is_finite() {
            f64::from(root_pos_px[0])
        } else {
            0.0
        };
        let ry = if root_pos_px[1].is_finite() {
            f64::from(root_pos_px[1])
        } else {
            0.0
        };
        let fin_f32 = |v: f64, fb: f32| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            let c = v as f32;
            if c.is_finite() { c } else { fb }
        };
        self.evaluate_rel_bones_f64(flip_x, local_poses)
            .into_iter()
            .map(|(rel, rot, sc, _)| BoneWorld2d {
                origin_px: [fin_f32(rx + rel[0], 0.0), fin_f32(ry + rel[1], 0.0)],
                rotation_rad: fin_f32(rot, 0.0),
                scale: [
                    fin_f32(sc[0].clamp(-1.0e6, 1.0e6), 1.0),
                    fin_f32(sc[1].clamp(-1.0e6, 1.0e6), 1.0),
                ],
            })
            .collect()
    }

    /// Emits all posed & sprite-swapped [`Sprite2d`] attachments into `out` in deterministic
    /// `(z_order, attachment_index)` order.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_sprites(
        &self,
        root_pos_px: [f32; 2],
        flip_x: bool,
        local_poses: &[BoneTransform2d],
        swaps: Option<&SpriteSwapTable2d>,
        layer: Layer2d,
        sort_y: f32,
        stable_id_base: u64,
        out: &mut Vec<Sprite2d>,
    ) {
        let world_bones = self.evaluate_world_bones(root_pos_px, flip_x, local_poses);
        let mut order: Vec<(i16, usize)> = self
            .attachments
            .iter()
            .enumerate()
            .map(|(i, a)| (a.z_order, i))
            .collect();
        order.sort_by_key(|&(z, i)| (z, i));

        for (seq, (_, att_idx)) in order.into_iter().enumerate() {
            let att = &self.attachments[att_idx];
            let Ok(b_idx) = usize::try_from(att.bone_index) else {
                continue;
            };
            let Some(&bone) = world_bones.get(b_idx) else {
                continue;
            };
            let ov = swaps.and_then(|s| s.overrides.get(&att.slot_name));
            let texture = ov.map_or(att.texture, |o| o.texture);
            let uv_rect = ov.map_or(att.uv_rect, |o| o.uv_rect);
            let tint = ov.and_then(|o| o.tint).unwrap_or(att.tint);
            let base_size = ov.and_then(|o| o.size_px).unwrap_or(att.size_px);

            let fin = |v: f32, default: f32| if v.is_finite() { v } else { default };
            let sx = fin(bone.scale[0], 1.0).clamp(-1.0e4, 1.0e4);
            let sy = fin(bone.scale[1], 1.0).clamp(-1.0e4, 1.0e4);
            let bs_w = fin(base_size[0], 1.0).clamp(0.0, 1.0e5);
            let bs_h = fin(base_size[1], 1.0).clamp(0.0, 1.0e5);
            let eff_w = (bs_w * sx.abs()).clamp(0.5, 1.0e6);
            let eff_h = (bs_h * sy.abs()).clamp(0.5, 1.0e6);
            let b_rot = fin(bone.rotation_rad, 0.0);
            let b_ox = fin(bone.origin_px[0], 0.0);
            let b_oy = fin(bone.origin_px[1], 0.0);

            let local_center = [
                (fin(att.local_offset_px[0], 0.0) + (0.5 - fin(att.pivot_uv[0], 0.5)) * bs_w) * sx,
                (fin(att.local_offset_px[1], 0.0) + (0.5 - fin(att.pivot_uv[1], 0.5)) * bs_h) * sy,
            ];
            let world_offset = rotate_2d(local_center, b_rot);
            let center_px = [
                fin(b_ox + world_offset[0], b_ox),
                fin(b_oy + world_offset[1], b_oy),
            ];
            let handedness = if (sx * sy) < 0.0 { -1.0 } else { 1.0 };

            let seq_u64 = u64::try_from(seq).unwrap_or(0);
            out.push(Sprite2d {
                texture,
                normal_texture: None,
                pos_px: [center_px[0] - eff_w * 0.5, center_px[1] - eff_h * 0.5],
                size_px: [eff_w, eff_h],
                uv_rect: uv_rect.map(|u| fin(u, 0.0)),
                tint: tint.map(|c| fin(c, 1.0)),
                layer,
                blend: BlendMode::AlphaBlend,
                sort_y: fin(sort_y, 0.0) + f32::from(att.z_order) * 0.001,
                rotation_rad: b_rot + fin(att.rotation_offset_rad, 0.0) * handedness,
                sway_shear_x: 0.0,
                pivot_uv: [0.5, 0.5],
                flip_x: att.flip_x ^ (sx < 0.0),
                flip_y: att.flip_y ^ (sy < 0.0),
                fx: crate::renderer::SpriteFx2d::default(),
                mask_interaction: crate::renderer::SpriteMaskInteraction::NONE,
                clip_rect_px: None,
                render_layer: None,
                ysort: None,
                sorting_group: None,
                stable_id: stable_id_base.saturating_add(seq_u64),
            });
        }
    }
}

/// Keyframe channel animating one bone of a [`Rig2d`].
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoneChannel2d {
    /// Target bone index in [`Rig2d::bones`].
    pub bone_index: u32,
    /// Monotonically non-decreasing position timestamps (seconds).
    pub pos_times: Vec<f32>,
    /// Local pixel positions matching `pos_times`.
    pub positions: Vec<[f32; 2]>,
    /// Monotonically non-decreasing rotation timestamps (seconds).
    pub rot_times: Vec<f32>,
    /// Local rotations in radians matching `rot_times`.
    pub rotations: Vec<f32>,
    /// Monotonically non-decreasing scale timestamps (seconds).
    pub scale_times: Vec<f32>,
    /// Local scales matching `scale_times`.
    pub scales: Vec<[f32; 2]>,
}

/// Deterministic 2D skeletal animation clip.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigClip2d {
    /// Human-readable clip name.
    pub name: String,
    /// Total duration in seconds (`>= 0.0`).
    pub duration_secs: f32,
    /// Per-bone animation channels.
    pub channels: Vec<BoneChannel2d>,
}

fn find_sorted_seg<T: Copy>(
    times: &[f32],
    values: &[T],
    mut is_valid: impl FnMut(&T) -> bool,
    t: f32,
) -> Option<(T, T, f32)> {
    if times.len() != values.len() || times.is_empty() || !t.is_finite() {
        return None;
    }
    let mut keys: Vec<(f32, T)> = times
        .iter()
        .copied()
        .zip(values.iter().copied())
        .filter(|(ts, val)| ts.is_finite() && is_valid(val))
        .collect();
    if keys.is_empty() {
        return None;
    }
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    if t <= keys[0].0 || keys.len() == 1 {
        return Some((keys[0].1, keys[0].1, 0.0));
    }
    for pair in keys.windows(2) {
        let (t0, v0) = pair[0];
        let (t1, v1) = pair[1];
        if t <= t1 {
            let dt = f64::from(t1) - f64::from(t0);
            if !dt.is_finite() || dt <= 1e-6 {
                return Some((v1, v1, 0.0));
            }
            #[allow(clippy::cast_possible_truncation)]
            let alpha = ((f64::from(t) - f64::from(t0)) / dt).clamp(0.0, 1.0) as f32;
            return Some((v0, v1, if alpha.is_finite() { alpha } else { 0.0 }));
        }
    }
    let last = keys[keys.len() - 1].1;
    Some((last, last, 0.0))
}

impl RigClip2d {
    /// Evaluates the local pose of `rig` at `time_secs` safely.
    #[must_use]
    pub fn sample_pose(&self, rig: &Rig2d, time_secs: f32, looping: bool) -> Vec<BoneTransform2d> {
        let mut pose = rig.rest_pose();
        let clean_t = if time_secs.is_finite() {
            time_secs.max(0.0)
        } else {
            0.0
        };
        let t = if self.duration_secs.is_finite() && self.duration_secs > 1e-6 {
            if looping {
                clean_t.rem_euclid(self.duration_secs)
            } else {
                clean_t.min(self.duration_secs)
            }
        } else {
            0.0
        };
        let lerp_fin = |a: f32, b: f32, alpha: f32, fallback: f32| -> f32 {
            let ca = if a.is_finite() { a } else { fallback };
            let cb = if b.is_finite() { b } else { ca };
            #[allow(clippy::cast_possible_truncation)]
            let out = (f64::from(ca) + (f64::from(cb) - f64::from(ca)) * f64::from(alpha)) as f32;
            if out.is_finite() { out } else { ca }
        };

        for ch in &self.channels {
            let Ok(idx) = usize::try_from(ch.bone_index) else {
                continue;
            };
            let Some(dst) = pose.get_mut(idx) else {
                continue;
            };
            let rest = dst.pos_px;
            let rest_scale = dst.scale;
            if let Some((p0, p1, a)) = find_sorted_seg(
                &ch.pos_times,
                &ch.positions,
                |p| p[0].is_finite() || p[1].is_finite(),
                t,
            ) {
                dst.pos_px = [
                    lerp_fin(p0[0], p1[0], a, rest[0]),
                    lerp_fin(p0[1], p1[1], a, rest[1]),
                ];
            }
            if let Some((r0, r1, a)) =
                find_sorted_seg(&ch.rot_times, &ch.rotations, |r| r.is_finite(), t)
            {
                dst.rotation_rad = lerp_angle_rad(r0, r1, a);
            }
            if let Some((s0, s1, a)) = find_sorted_seg(
                &ch.scale_times,
                &ch.scales,
                |s| s[0].is_finite() || s[1].is_finite(),
                t,
            ) {
                dst.scale = [
                    lerp_fin(s0[0], s1[0], a, rest_scale[0]),
                    lerp_fin(s0[1], s1[1], a, rest_scale[1]),
                ];
            }
        }
        pose
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct RigCrossfade2d {
    clip_index: u32,
    tick: u64,
    looping: bool,
    elapsed_ticks: u64,
    duration_ticks: u64,
}

/// Fixed-tick `u64` deterministic 2D skeletal animation crossfader.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RigBlender2d {
    /// Fixed tick rate in Hz (default `60`).
    pub tick_rate_hz: u32,
    /// Active primary clip index.
    pub active_clip: u32,
    /// Fixed-tick playback cursor.
    pub active_tick: u64,
    /// Whether `active_clip` loops.
    pub active_looping: bool,
    previous: Option<RigCrossfade2d>,
}

impl RigBlender2d {
    /// Creates a new deterministic 2D rig animator on `initial_clip`.
    #[must_use]
    pub fn new(initial_clip: u32, looping: bool, tick_rate_hz: u32) -> Self {
        Self {
            tick_rate_hz: tick_rate_hz.max(1),
            active_clip: initial_clip,
            active_tick: 0,
            active_looping: looping,
            previous: None,
        }
    }

    /// Crossfades smoothly to `next_clip` over `duration_ticks` (`0` snaps immediately).
    pub fn crossfade_to(&mut self, next_clip: u32, looping: bool, duration_ticks: u64) {
        if duration_ticks == 0 || next_clip == self.active_clip {
            self.active_clip = next_clip;
            self.active_tick = 0;
            self.active_looping = looping;
            self.previous = None;
            return;
        }
        self.previous = Some(RigCrossfade2d {
            clip_index: self.active_clip,
            tick: self.active_tick,
            looping: self.active_looping,
            elapsed_ticks: 0,
            duration_ticks,
        });
        self.active_clip = next_clip;
        self.active_tick = 0;
        self.active_looping = looping;
    }

    /// Advances playback and any active crossfade by `delta_ticks`.
    pub fn advance_ticks(&mut self, delta_ticks: u64) {
        self.active_tick = self.active_tick.saturating_add(delta_ticks);
        if let Some(mut prev) = self.previous {
            prev.tick = prev.tick.saturating_add(delta_ticks);
            prev.elapsed_ticks = prev.elapsed_ticks.saturating_add(delta_ticks);
            if prev.elapsed_ticks >= prev.duration_ticks {
                self.previous = None;
            } else {
                self.previous = Some(prev);
            }
        }
    }

    /// Returns the current crossfade factor (`0.0..=1.0`) if transitioning.
    #[must_use]
    pub fn crossfade_alpha(&self) -> Option<f32> {
        let prev = self.previous?;
        let denom = u128::from(prev.duration_ticks.max(1));
        let num = u128::from(prev.elapsed_ticks.min(prev.duration_ticks.max(1)));
        let ppm = u32::try_from(num.saturating_mul(1_000_000) / denom).unwrap_or(1_000_000);
        #[allow(clippy::cast_possible_truncation)]
        let alpha = (f64::from(ppm) / 1_000_000.0) as f32;
        Some(alpha.clamp(0.0, 1.0))
    }

    fn clip_time_at_tick(&self, tick: u64, duration_secs: f32, looping: bool) -> f32 {
        if !duration_secs.is_finite() || duration_secs <= 1e-6 {
            return 0.0;
        }
        let dur = f64::from(duration_secs);
        let hz_u64 = u64::from(self.tick_rate_hz.max(1));
        let hz = f64::from(self.tick_rate_hz.max(1));
        let whole_s = tick / hz_u64;
        let frac_ticks = tick % hz_u64;
        if looping {
            let mut rem_s = 0.0_f64;
            for shift in [48_u32, 32, 16, 0] {
                let limb = f64::from(u16::try_from((whole_s >> shift) & 0xFFFF).unwrap_or(0));
                rem_s = (rem_s * 65_536.0 + limb).rem_euclid(dur);
            }
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let wrapped = (rem_s + (frac_ticks as f64) / hz).rem_euclid(dur) as f32;
            wrapped
        } else {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let clamped = ((whole_s as f64) + (frac_ticks as f64) / hz).min(dur) as f32;
            clamped
        }
    }

    /// Evaluates the blended local bone pose for `rig`.
    #[must_use]
    pub fn evaluate_pose(&self, rig: &Rig2d, clips: &[RigClip2d]) -> Vec<BoneTransform2d> {
        let sample = |idx: u32, tick: u64, looping: bool| -> Vec<BoneTransform2d> {
            usize::try_from(idx)
                .ok()
                .and_then(|i| clips.get(i))
                .map_or_else(
                    || rig.rest_pose(),
                    |c| {
                        let t = self.clip_time_at_tick(tick, c.duration_secs, looping);
                        c.sample_pose(rig, t, false)
                    },
                )
        };
        let active = sample(self.active_clip, self.active_tick, self.active_looping);
        if let Some(prev) = self.previous {
            let prev_pose = sample(prev.clip_index, prev.tick, prev.looping);
            let alpha = self.crossfade_alpha().unwrap_or(1.0);
            prev_pose
                .iter()
                .zip(active.iter())
                .map(|(a, b)| a.blend(*b, alpha))
                .collect()
        } else {
            active
        }
    }

    /// Deterministic fixed-width 64-bit FNV-1a digest of the blender state.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&self.tick_rate_hz.to_le_bytes());
        mix(&self.active_clip.to_le_bytes());
        mix(&self.active_tick.to_le_bytes());
        mix(&[u8::from(self.active_looping)]);
        if let Some(p) = self.previous {
            mix(&[1]);
            mix(&p.clip_index.to_le_bytes());
            mix(&p.tick.to_le_bytes());
            mix(&[u8::from(p.looping)]);
            mix(&p.elapsed_ticks.to_le_bytes());
            mix(&p.duration_ticks.to_le_bytes());
        } else {
            mix(&[0]);
        }
        h
    }
}

/// Parameters for analytic 2-bone 2D Inverse Kinematics ([`solve_two_bone_ik_2d`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwoBoneIk2d {
    /// Upper limb root bone index (e.g. shoulder or hip).
    pub root_bone: u32,
    /// Middle hinge bone index (e.g. elbow or knee; child of `root_bone`).
    pub mid_bone: u32,
    /// End-effector bone index (e.g. hand or foot; child of `mid_bone`).
    pub end_bone: u32,
    /// Desired world-space pixel target for `end_bone`.
    pub target_world_px: [f32; 2],
    /// Hinge bend direction in unflipped Y-down screen space (`true` = clockwise bend).
    pub bend_clockwise: bool,
    /// Blend weight (`0.0..=1.0`).
    pub weight: f32,
}

/// Outcome returned by [`solve_two_bone_ik_2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoBoneIkResult2d {
    /// `true` when the 3-bone chain was valid and non-degenerate.
    pub solved: bool,
    /// Final world-space position of `end_bone` in pixels.
    pub end_pos_px: [f32; 2],
    /// Euclidean pixel distance between `end_pos_px` and `target_world_px`.
    pub residual_error_px: f32,
}

/// Solves analytic Law-of-Cosines 2-bone 2D Inverse Kinematics in place on `local_poses`.
///
/// Respects arbitrary rotated parent chains and horizontal rig mirroring (`flip_x`), clamping
/// unreachable targets cleanly with zero `NaN`s.
pub fn solve_two_bone_ik_2d(
    rig: &Rig2d,
    root_pos_px: [f32; 2],
    flip_x: bool,
    local_poses: &mut [BoneTransform2d],
    params: TwoBoneIk2d,
) -> TwoBoneIkResult2d {
    let weight = if params.weight.is_finite() {
        params.weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (Ok(root_i), Ok(mid_i), Ok(end_i)) = (
        usize::try_from(params.root_bone),
        usize::try_from(params.mid_bone),
        usize::try_from(params.end_bone),
    ) else {
        return TwoBoneIkResult2d {
            solved: false,
            end_pos_px: [0.0, 0.0],
            residual_error_px: 0.0,
        };
    };

    let count = rig.bones.len().min(local_poses.len());
    if root_i >= count
        || mid_i >= count
        || end_i >= count
        || root_i == mid_i
        || mid_i == end_i
        || root_i == end_i
        || !params.target_world_px[0].is_finite()
        || !params.target_world_px[1].is_finite()
    {
        return TwoBoneIkResult2d {
            solved: false,
            end_pos_px: [0.0, 0.0],
            residual_error_px: 0.0,
        };
    }

    let root_world_f64 = [
        if root_pos_px[0].is_finite() {
            f64::from(root_pos_px[0])
        } else {
            0.0
        },
        if root_pos_px[1].is_finite() {
            f64::from(root_pos_px[1])
        } else {
            0.0
        },
    ];
    let target_rel = [
        f64::from(params.target_world_px[0]) - root_world_f64[0],
        f64::from(params.target_world_px[1]) - root_world_f64[1],
    ];
    let to_world_f32 = |rel: [f64; 2]| -> [f32; 2] {
        #[allow(clippy::cast_possible_truncation)]
        let wx = (root_world_f64[0] + rel[0]) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let wy = (root_world_f64[1] + rel[1]) as f32;
        [
            if wx.is_finite() { wx } else { 0.0 },
            if wy.is_finite() { wy } else { 0.0 },
        ]
    };
    let rel_0 = rig.evaluate_rel_bones_f64(flip_x, local_poses);
    let p_root = rel_0[root_i].0;
    let p_mid = rel_0[mid_i].0;
    let p_end = rel_0[end_i].0;
    if !p_root[0].is_finite()
        || !p_root[1].is_finite()
        || !p_mid[0].is_finite()
        || !p_mid[1].is_finite()
        || !p_end[0].is_finite()
        || !p_end[1].is_finite()
        || !target_rel[0].is_finite()
        || !target_rel[1].is_finite()
    {
        return TwoBoneIkResult2d {
            solved: false,
            end_pos_px: [0.0, 0.0],
            residual_error_px: 0.0,
        };
    }

    let dist_2d_f64 = |a: [f64; 2], b: [f64; 2]| -> f64 { (b[0] - a[0]).hypot(b[1] - a[1]) };
    let safe_err_f32 = |a: [f64; 2], b: [f64; 2]| -> f32 {
        #[allow(clippy::cast_possible_truncation)]
        let d = (dist_2d_f64(a, b) as f32).min(f32::MAX);
        if d.is_finite() { d } else { f32::MAX }
    };
    if weight <= 0.0 {
        return TwoBoneIkResult2d {
            solved: true,
            end_pos_px: to_world_f32(p_end),
            residual_error_px: safe_err_f32(p_end, target_rel),
        };
    }

    let l1 = dist_2d_f64(p_root, p_mid);
    let l2 = dist_2d_f64(p_mid, p_end);
    if !l1.is_finite() || !l2.is_finite() || l1 < 1e-4 || l2 < 1e-4 {
        return TwoBoneIkResult2d {
            solved: false,
            end_pos_px: to_world_f32(p_end),
            residual_error_px: safe_err_f32(p_end, target_rel),
        };
    }

    let dx = target_rel[0] - p_root[0];
    let dy = target_rel[1] - p_root[1];
    let raw_d = dx.hypot(dy);
    let min_d = (l1 - l2).abs() + 1e-3;
    let max_d = (l1 + l2 - 1e-3).max(min_d);
    let d = raw_d.clamp(min_d, max_d);
    let base_angle = if raw_d > 1e-5 {
        dy.atan2(dx)
    } else {
        (p_mid[1] - p_root[1]).atan2(p_mid[0] - p_root[0])
    };

    let denom = 2.0 * l1 * d;
    if !denom.is_finite() || denom <= 1e-12 {
        return TwoBoneIkResult2d {
            solved: false,
            end_pos_px: to_world_f32(p_end),
            residual_error_px: safe_err_f32(p_end, target_rel),
        };
    }
    let cos_alpha = ((l1 * l1 + d * d - l2 * l2) / denom).clamp(-1.0, 1.0);
    let alpha = cos_alpha.acos();
    let bend_sign = if params.bend_clockwise ^ flip_x {
        1.0_f64
    } else {
        -1.0_f64
    };
    let desired_upper_world_angle = base_angle + bend_sign * alpha;

    // 1. Update `root_bone` local rotation so the upper bone points along `desired_upper_world_angle`.
    let cur_upper_world_angle = (p_mid[1] - p_root[1]).atan2(p_mid[0] - p_root[0]);
    let root_handed = rel_0[root_i].3;
    #[allow(clippy::cast_possible_truncation)]
    let raw_delta_root = (desired_upper_world_angle - cur_upper_world_angle) as f32;
    let delta_root_world = lerp_angle_rad(0.0, raw_delta_root, 1.0);
    let prev_root_rot = if local_poses[root_i].rotation_rad.is_finite() {
        local_poses[root_i].rotation_rad
    } else {
        0.0
    };
    let new_root_local = prev_root_rot + delta_root_world * root_handed;
    if new_root_local.is_finite() {
        local_poses[root_i].rotation_rad = lerp_angle_rad(prev_root_rot, new_root_local, weight);
    }

    // 2. Re-evaluate chain, then rotate `mid_bone` so the lower bone points to `desired_end`.
    let rel_1 = rig.evaluate_rel_bones_f64(flip_x, local_poses);
    let p_mid1 = rel_1[mid_i].0;
    let p_end1 = rel_1[end_i].0;
    if p_mid1[0].is_finite()
        && p_mid1[1].is_finite()
        && p_end1[0].is_finite()
        && p_end1[1].is_finite()
    {
        let desired_end = [
            p_root[0] + base_angle.cos() * d,
            p_root[1] + base_angle.sin() * d,
        ];
        let cur_lower_world_angle = (p_end1[1] - p_mid1[1]).atan2(p_end1[0] - p_mid1[0]);
        let des_lower_world_angle = (desired_end[1] - p_mid1[1]).atan2(desired_end[0] - p_mid1[0]);
        let mid_handed = rel_1[mid_i].3;
        #[allow(clippy::cast_possible_truncation)]
        let raw_delta_mid = (des_lower_world_angle - cur_lower_world_angle) as f32;
        let delta_mid_world = lerp_angle_rad(0.0, raw_delta_mid, 1.0);
        let prev_mid_rot = if local_poses[mid_i].rotation_rad.is_finite() {
            local_poses[mid_i].rotation_rad
        } else {
            0.0
        };
        let new_mid_local = prev_mid_rot + delta_mid_world * mid_handed;
        if new_mid_local.is_finite() {
            local_poses[mid_i].rotation_rad = lerp_angle_rad(prev_mid_rot, new_mid_local, weight);
        }
    }

    let rel_final = rig.evaluate_rel_bones_f64(flip_x, local_poses);
    let final_end_rel = rel_final[end_i].0;
    TwoBoneIkResult2d {
        solved: true,
        end_pos_px: to_world_f32(final_end_rel),
        residual_error_px: safe_err_f32(final_end_rel, target_rel),
    }
}

/// Parameters for multi-bone 2D FABRIK Inverse Kinematics ([`solve_fabrik_ik_2d`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FabrikIk2d {
    /// Ordered bone indices from chain root (`chain_bones[0]`) to end-effector (`chain_bones[n - 1]`).
    /// Must contain at least 2 distinct valid bones.
    pub chain_bones: Vec<u32>,
    /// Desired world-space pixel target for the end-effector bone.
    pub target_world_px: [f32; 2],
    /// Optional bend direction bias (`Some(true)` = clockwise in unflipped Y-down screen space)
    /// used to break straight-line collinearity.
    pub bend_hint_clockwise: Option<bool>,
    /// Maximum reaching iterations (`1..=64`, default `16`).
    pub max_iterations: u32,
    /// Convergence tolerance in pixels (`>= 1e-4`, default `0.05`).
    pub tolerance_px: f32,
    /// Blend weight (`0.0..=1.0`, default `1.0`).
    pub weight: f32,
}

impl Default for FabrikIk2d {
    fn default() -> Self {
        Self {
            chain_bones: Vec::new(),
            target_world_px: [0.0, 0.0],
            bend_hint_clockwise: None,
            max_iterations: 16,
            tolerance_px: 0.05,
            weight: 1.0,
        }
    }
}

/// Outcome returned by [`solve_fabrik_ik_2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabrikIkResult2d {
    /// `true` when the chain was valid and solved cleanly.
    pub solved: bool,
    /// Number of forward-backward iterations executed.
    pub iterations_used: u32,
    /// Final world-space pixel position of the end-effector bone.
    pub end_pos_px: [f32; 2],
    /// Euclidean pixel distance between `end_pos_px` and `target_world_px`.
    pub residual_error_px: f32,
}

/// Solves multi-bone 2D FABRIK Inverse Kinematics in place on `local_poses` for an arbitrary
/// `N`-bone chain (`N >= 2`), honoring horizontal mirroring (`flip_x`) and clamping out-of-reach
/// targets smoothly without `NaN`s.
pub fn solve_fabrik_ik_2d(
    rig: &Rig2d,
    root_pos_px: [f32; 2],
    flip_x: bool,
    local_poses: &mut [BoneTransform2d],
    params: &FabrikIk2d,
) -> FabrikIkResult2d {
    let weight = if params.weight.is_finite() {
        params.weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let count = rig.bones.len().min(local_poses.len());
    if params.chain_bones.len() < 2
        || params.chain_bones.len() > 64
        || !params.target_world_px[0].is_finite()
        || !params.target_world_px[1].is_finite()
    {
        return FabrikIkResult2d {
            solved: false,
            iterations_used: 0,
            end_pos_px: [0.0, 0.0],
            residual_error_px: 0.0,
        };
    }

    let mut chain = Vec::with_capacity(params.chain_bones.len());
    for &b in &params.chain_bones {
        let Ok(idx) = usize::try_from(b) else {
            return FabrikIkResult2d {
                solved: false,
                iterations_used: 0,
                end_pos_px: [0.0, 0.0],
                residual_error_px: 0.0,
            };
        };
        if idx >= count || chain.contains(&idx) {
            return FabrikIkResult2d {
                solved: false,
                iterations_used: 0,
                end_pos_px: [0.0, 0.0],
                residual_error_px: 0.0,
            };
        }
        chain.push(idx);
    }

    let root_world_f64 = [
        if root_pos_px[0].is_finite() {
            f64::from(root_pos_px[0])
        } else {
            0.0
        },
        if root_pos_px[1].is_finite() {
            f64::from(root_pos_px[1])
        } else {
            0.0
        },
    ];
    let to_world_f32 = |rel: [f64; 2]| -> [f32; 2] {
        #[allow(clippy::cast_possible_truncation)]
        let wx = (root_world_f64[0] + rel[0]) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let wy = (root_world_f64[1] + rel[1]) as f32;
        [
            if wx.is_finite() { wx } else { 0.0 },
            if wy.is_finite() { wy } else { 0.0 },
        ]
    };
    let rel_0 = rig.evaluate_rel_bones_f64(flip_x, local_poses);
    let n = chain.len();
    let orig_pts: Vec<[f64; 2]> = chain.iter().map(|&idx| rel_0[idx].0).collect();
    let target_f64 = [
        f64::from(params.target_world_px[0]) - root_world_f64[0],
        f64::from(params.target_world_px[1]) - root_world_f64[1],
    ];
    if !orig_pts
        .iter()
        .all(|p| p[0].is_finite() && p[1].is_finite())
        || !target_f64[0].is_finite()
        || !target_f64[1].is_finite()
    {
        return FabrikIkResult2d {
            solved: false,
            iterations_used: 0,
            end_pos_px: [0.0, 0.0],
            residual_error_px: 0.0,
        };
    }
    let mut pts: Vec<[f64; 2]> = orig_pts.clone();
    let root_origin = pts[0];
    let dist_2d = |a: [f64; 2], b: [f64; 2]| -> f64 { (b[0] - a[0]).hypot(b[1] - a[1]) };
    let safe_err_f32 = |a: [f64; 2], b: [f64; 2]| -> f32 {
        #[allow(clippy::cast_possible_truncation)]
        let d = (dist_2d(a, b) as f32).min(f32::MAX);
        if d.is_finite() { d } else { f32::MAX }
    };

    if weight <= 0.0 {
        return FabrikIkResult2d {
            solved: true,
            iterations_used: 0,
            end_pos_px: to_world_f32(orig_pts[n - 1]),
            residual_error_px: safe_err_f32(orig_pts[n - 1], target_f64),
        };
    }

    let mut lengths = Vec::with_capacity(n - 1);
    let mut total_reach = 0.0_f64;
    for i in 0..(n - 1) {
        let len = dist_2d(pts[i], pts[i + 1]);
        if !len.is_finite() || len < 1e-4 {
            return FabrikIkResult2d {
                solved: false,
                iterations_used: 0,
                end_pos_px: to_world_f32(orig_pts[n - 1]),
                residual_error_px: safe_err_f32(orig_pts[n - 1], target_f64),
            };
        }
        lengths.push(len);
        total_reach += len;
    }
    if !total_reach.is_finite() {
        return FabrikIkResult2d {
            solved: false,
            iterations_used: 0,
            end_pos_px: to_world_f32(orig_pts[n - 1]),
            residual_error_px: safe_err_f32(orig_pts[n - 1], target_f64),
        };
    }

    let dx_t = target_f64[0] - root_origin[0];
    let dy_t = target_f64[1] - root_origin[1];
    let dist_t = dx_t.hypot(dy_t);
    let dir_t = if dist_t > 1e-5 {
        [dx_t / dist_t, dy_t / dist_t]
    } else {
        let sx = pts[1][0] - pts[0][0];
        let sy = pts[1][1] - pts[0][1];
        let sl = sx.hypot(sy).max(1e-5);
        [sx / sl, sy / sl]
    };

    let bend_cw = params.bend_hint_clockwise.unwrap_or(true) ^ flip_x;
    let perp = if bend_cw {
        [-dir_t[1], dir_t[0]]
    } else {
        [dir_t[1], -dir_t[0]]
    };

    let mut iterations_used = 0u32;
    if dist_t >= total_reach - 1e-3 {
        for i in 0..(n - 1) {
            pts[i + 1] = [
                pts[i][0] + dir_t[0] * lengths[i],
                pts[i][1] + dir_t[1] * lengths[i],
            ];
        }
        iterations_used = 1;
    } else {
        if n >= 3 {
            let max_off = pts[1..(n - 1)]
                .iter()
                .map(|p| {
                    let vx = p[0] - root_origin[0];
                    let vy = p[1] - root_origin[1];
                    (vx * perp[0] + vy * perp[1]).abs()
                })
                .fold(0.0_f64, f64::max);
            if params.bend_hint_clockwise.is_some() {
                for (i, p) in pts.iter_mut().enumerate().take(n - 1).skip(1) {
                    let frac = f64::from(u16::try_from(i).unwrap_or(1))
                        / f64::from(u16::try_from(n - 1).unwrap_or(1));
                    let arch = (frac * std::f64::consts::PI).sin() * total_reach * 0.35;
                    p[0] = root_origin[0] + dir_t[0] * (dist_t * frac) + perp[0] * arch;
                    p[1] = root_origin[1] + dir_t[1] * (dist_t * frac) + perp[1] * arch;
                }
            } else if max_off < 0.05 {
                for (i, p) in pts.iter_mut().enumerate().take(n - 1).skip(1) {
                    let frac = f64::from(u16::try_from(i).unwrap_or(1))
                        / f64::from(u16::try_from(n - 1).unwrap_or(1));
                    let arch = (frac * std::f64::consts::PI).sin() * total_reach * 0.12;
                    p[0] += perp[0] * arch;
                    p[1] += perp[1] * arch;
                }
            }
        }

        let max_iters = params.max_iterations.clamp(1, 64);
        let tol = f64::from(if params.tolerance_px.is_finite() {
            params.tolerance_px.max(1e-4)
        } else {
            0.05
        });
        for iter in 0..max_iters {
            iterations_used = iter + 1;
            // Forward reaching
            pts[n - 1] = target_f64;
            for i in (0..(n - 1)).rev() {
                let vx = pts[i][0] - pts[i + 1][0];
                let vy = pts[i][1] - pts[i + 1][1];
                let vl = vx.hypot(vy);
                let (ux, uy) = if vl > 1e-5 {
                    (vx / vl, vy / vl)
                } else {
                    (-dir_t[0], -dir_t[1])
                };
                pts[i] = [
                    pts[i + 1][0] + ux * lengths[i],
                    pts[i + 1][1] + uy * lengths[i],
                ];
            }
            // Backward reaching
            pts[0] = root_origin;
            for i in 0..(n - 1) {
                let vx = pts[i + 1][0] - pts[i][0];
                let vy = pts[i + 1][1] - pts[i][1];
                let vl = vx.hypot(vy);
                let (ux, uy) = if vl > 1e-5 {
                    (vx / vl, vy / vl)
                } else {
                    (dir_t[0], dir_t[1])
                };
                pts[i + 1] = [pts[i][0] + ux * lengths[i], pts[i][1] + uy * lengths[i]];
            }
            if dist_2d(pts[n - 1], target_f64) <= tol {
                break;
            }
        }
    }

    for i in 0..(n - 1) {
        let b_idx = chain[i];
        let next_idx = chain[i + 1];
        let rel_cur = rig.evaluate_rel_bones_f64(flip_x, local_poses);
        let p_cur = rel_cur[b_idx].0;
        let p_next = rel_cur[next_idx].0;
        if !p_cur[0].is_finite()
            || !p_cur[1].is_finite()
            || !p_next[0].is_finite()
            || !p_next[1].is_finite()
            || !pts[i][0].is_finite()
            || !pts[i][1].is_finite()
            || !pts[i + 1][0].is_finite()
            || !pts[i + 1][1].is_finite()
        {
            continue;
        }
        let cur_ang = (p_next[1] - p_cur[1]).atan2(p_next[0] - p_cur[0]);
        let des_ang = (pts[i + 1][1] - pts[i][1]).atan2(pts[i + 1][0] - pts[i][0]);
        let handed = rel_cur[b_idx].3;
        #[allow(clippy::cast_possible_truncation)]
        let raw_delta = (des_ang - cur_ang) as f32;
        let delta_world = lerp_angle_rad(0.0, raw_delta, 1.0);
        let prev_rot = if local_poses[b_idx].rotation_rad.is_finite() {
            local_poses[b_idx].rotation_rad
        } else {
            0.0
        };
        let new_local = prev_rot + delta_world * handed;
        if new_local.is_finite() {
            local_poses[b_idx].rotation_rad = lerp_angle_rad(prev_rot, new_local, weight);
        }
    }

    let rel_final = rig.evaluate_rel_bones_f64(flip_x, local_poses);
    let final_end_rel = rel_final[chain[n - 1]].0;
    FabrikIkResult2d {
        solved: true,
        iterations_used,
        end_pos_px: to_world_f32(final_end_rel),
        residual_error_px: safe_err_f32(final_end_rel, target_f64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_arm_rig() -> Rig2d {
        Rig2d {
            bones: vec![
                Bone2d {
                    name: "torso".to_owned(),
                    parent: None,
                    length_px: 14.0,
                    rest_local: BoneTransform2d::default(),
                },
                Bone2d {
                    name: "upper_arm".to_owned(),
                    parent: Some(0),
                    length_px: 12.0,
                    rest_local: BoneTransform2d {
                        pos_px: [4.0, -4.0],
                        ..BoneTransform2d::default()
                    },
                },
                Bone2d {
                    name: "forearm".to_owned(),
                    parent: Some(1),
                    length_px: 10.0,
                    rest_local: BoneTransform2d {
                        pos_px: [12.0, 0.0],
                        ..BoneTransform2d::default()
                    },
                },
                Bone2d {
                    name: "hand".to_owned(),
                    parent: Some(2),
                    length_px: 4.0,
                    rest_local: BoneTransform2d {
                        pos_px: [10.0, 0.0],
                        ..BoneTransform2d::default()
                    },
                },
            ],
            attachments: vec![
                SpriteAttachment2d {
                    slot_name: "torso".to_owned(),
                    bone_index: 0,
                    texture: TextureSlotHandle::invalid(),
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    size_px: [10.0, 14.0],
                    pivot_uv: [0.5, 0.5],
                    local_offset_px: [0.0, 0.0],
                    rotation_offset_rad: 0.0,
                    tint: [1.0, 1.0, 1.0, 1.0],
                    z_order: 0,
                    flip_x: false,
                    flip_y: false,
                },
                SpriteAttachment2d {
                    slot_name: "weapon".to_owned(),
                    bone_index: 3,
                    texture: TextureSlotHandle::invalid(),
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    size_px: [12.0, 4.0],
                    pivot_uv: [0.0, 0.5],
                    local_offset_px: [0.0, 0.0],
                    rotation_offset_rad: 0.0,
                    tint: [0.85, 0.88, 0.94, 1.0],
                    z_order: 2,
                    flip_x: false,
                    flip_y: false,
                },
            ],
        }
    }

    #[test]
    fn two_bone_ik_2d_converges_both_normal_and_horizontally_flipped() {
        let rig = sample_arm_rig();
        let root_pos = [50.0, 40.0];

        // Normal (facing right): shoulder at (54, 36), l1 = 12, l2 = 10 -> target (66, 48) dist ~= 16.97 < 22
        let mut pose = rig.rest_pose();
        let res = solve_two_bone_ik_2d(
            &rig,
            root_pos,
            false,
            &mut pose,
            TwoBoneIk2d {
                root_bone: 1,
                mid_bone: 2,
                end_bone: 3,
                target_world_px: [66.0, 48.0],
                bend_clockwise: false,
                weight: 1.0,
            },
        );
        assert!(res.solved);
        assert!(
            res.residual_error_px < 0.01,
            "2D IK must converge within 0.01px, got err={} pos={:?}",
            res.residual_error_px,
            res.end_pos_px
        );

        // Horizontally flipped (facing left): shoulder at (46, 36) -> target (34, 48)
        let mut pose_flip = rig.rest_pose();
        let res_flip = solve_two_bone_ik_2d(
            &rig,
            root_pos,
            true,
            &mut pose_flip,
            TwoBoneIk2d {
                root_bone: 1,
                mid_bone: 2,
                end_bone: 3,
                target_world_px: [34.0, 48.0],
                bend_clockwise: false,
                weight: 1.0,
            },
        );
        assert!(res_flip.solved);
        assert!(
            res_flip.residual_error_px < 0.01,
            "flipped 2D IK must converge within 0.01px, got err={} pos={:?}",
            res_flip.residual_error_px,
            res_flip.end_pos_px
        );
    }

    #[test]
    fn rig_blender_crossfade_and_sprite_swaps_are_deterministic() {
        let rig = sample_arm_rig();
        let idle = RigClip2d {
            name: "idle".to_owned(),
            duration_secs: 1.0,
            channels: Vec::new(),
        };
        let raise = RigClip2d {
            name: "raise".to_owned(),
            duration_secs: 1.0,
            channels: vec![BoneChannel2d {
                bone_index: 1,
                rot_times: vec![0.0, 1.0],
                rotations: vec![-1.2, -1.2],
                ..BoneChannel2d::default()
            }],
        };
        let clips = [idle, raise];

        let mut blender = RigBlender2d::new(0, true, 60);
        blender.crossfade_to(1, true, 60);
        blender.advance_ticks(30); // alpha = 0.5 -> rotation ~= -0.6 rad
        let pose = blender.evaluate_pose(&rig, &clips);
        assert!((pose[1].rotation_rad - (-0.6)).abs() < 1e-4);

        let mut swaps = SpriteSwapTable2d::default();
        swaps.set_slot(
            "weapon",
            SpriteSwapOverride2d {
                texture: TextureSlotHandle::invalid(),
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                tint: Some([1.0, 0.2, 0.2, 1.0]),
                size_px: Some([16.0, 5.0]),
            },
        );
        let mut sprites = Vec::new();
        rig.emit_sprites(
            [40.0, 40.0],
            false,
            &pose,
            Some(&swaps),
            Layer2d::ACTORS,
            40.0,
            100,
            &mut sprites,
        );
        assert_eq!(sprites.len(), 2);
        // z_order=0 torso first, z_order=2 swapped weapon second
        assert_eq!(sprites[1].tint, [1.0, 0.2, 0.2, 1.0]);
        assert_eq!(sprites[1].size_px, [16.0, 5.0]);
        assert_ne!(blender.state_digest_u64(), 0);
    }

    #[test]
    fn fabrik_ik_2d_converges_5_bone_tentacle_normal_and_flipped() {
        // 5-bone chain (4 segments x 12px = 48px reach)
        let rig = Rig2d {
            bones: (0..5u32)
                .map(|i| Bone2d {
                    name: format!("seg_{i}"),
                    parent: i.checked_sub(1),
                    length_px: 12.0,
                    rest_local: BoneTransform2d {
                        pos_px: [if i == 0 { 0.0 } else { 12.0 }, 0.0],
                        ..BoneTransform2d::default()
                    },
                })
                .collect(),
            attachments: Vec::new(),
        };
        let root_pos = [30.0, 45.0];

        // Reachable target at (58, 22) (dist ~ 36.2px <= 48px)
        let mut pose = rig.rest_pose();
        let res = solve_fabrik_ik_2d(
            &rig,
            root_pos,
            false,
            &mut pose,
            &FabrikIk2d {
                chain_bones: vec![0, 1, 2, 3, 4],
                target_world_px: [58.0, 22.0],
                bend_hint_clockwise: Some(true),
                max_iterations: 24,
                tolerance_px: 0.05,
                weight: 1.0,
            },
        );
        assert!(res.solved);
        assert!(
            res.residual_error_px < 0.15,
            "5-bone 2D FABRIK must converge within 0.15px, got err={} pos={:?}",
            res.residual_error_px,
            res.end_pos_px
        );

        // Horizontally flipped target at (6, 25)
        let mut pose_flip = rig.rest_pose();
        let res_flip = solve_fabrik_ik_2d(
            &rig,
            root_pos,
            true,
            &mut pose_flip,
            &FabrikIk2d {
                chain_bones: vec![0, 1, 2, 3, 4],
                target_world_px: [6.0, 25.0],
                bend_hint_clockwise: Some(false),
                max_iterations: 24,
                tolerance_px: 0.05,
                weight: 1.0,
            },
        );
        assert!(res_flip.solved);
        assert!(
            res_flip.residual_error_px < 0.15,
            "flipped 5-bone 2D FABRIK must converge within 0.15px, got err={}",
            res_flip.residual_error_px
        );
    }
}
