//! Deterministic 3D skeleton hierarchy, TRS + quaternion SLERP animation playback,
//! and GPU linear-blend skinning palette (`MAX_JOINTS_3D = 64`, 4 KiB UBO).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::geometry::{MeshData3d, Vertex3d};

/// Maximum joints stored in one GPU [`SkinPalette3d`] uniform block (`64 * 64 = 4,096` bytes).
pub const MAX_JOINTS_3D: u32 = 64;

/// Local joint TRS transform (`translation`, unit `rotation` quaternion `xyzw`, `scale`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JointTransform3d {
    /// Local translation relative to parent joint.
    pub translation: [f32; 3],
    /// Local unit quaternion rotation `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// Local scale factor.
    pub scale: [f32; 3],
}

impl Default for JointTransform3d {
    fn default() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

fn norm_quat(q: Quat) -> Quat {
    let arr = q.to_array();
    if !arr.iter().all(|v| v.is_finite()) {
        return Quat::IDENTITY;
    }
    let max_abs = arr[0]
        .abs()
        .max(arr[1].abs())
        .max(arr[2].abs())
        .max(arr[3].abs());
    if max_abs <= 0.0 {
        return Quat::IDENTITY;
    }
    let inv_max = 1.0 / f64::from(max_abs);
    let sx = f64::from(arr[0]) * inv_max;
    let sy = f64::from(arr[1]) * inv_max;
    let sz = f64::from(arr[2]) * inv_max;
    let sw = f64::from(arr[3]) * inv_max;
    let len = (sx * sx + sy * sy + sz * sz + sw * sw).sqrt();
    if !len.is_finite() || len <= 0.0 {
        return Quat::IDENTITY;
    }
    let inv_len = 1.0 / len;
    #[allow(clippy::cast_possible_truncation)]
    Quat::from_xyzw(
        (sx * inv_len) as f32,
        (sy * inv_len) as f32,
        (sz * inv_len) as f32,
        (sw * inv_len) as f32,
    )
}

fn clean_vec3(v: [f32; 3], fallback: f32) -> Vec3 {
    Vec3::new(
        if v[0].is_finite() { v[0] } else { fallback },
        if v[1].is_finite() { v[1] } else { fallback },
        if v[2].is_finite() { v[2] } else { fallback },
    )
}

impl JointTransform3d {
    /// Converts TRS into a column-major `Mat4` (`T * R * S`).
    #[must_use]
    pub fn to_mat4(self) -> Mat4 {
        let q = norm_quat(Quat::from_array(self.rotation));
        Mat4::from_scale_rotation_translation(
            clean_vec3(self.scale, 1.0),
            q,
            clean_vec3(self.translation, 0.0),
        )
    }

    /// Blends `self` toward `other` by `weight` (`0.0..=1.0`) using linear T/S and shortest-path SLERP.
    #[must_use]
    pub fn blend(self, other: Self, weight: f32) -> Self {
        let w = if weight.is_finite() {
            weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ta = clean_vec3(self.translation, 0.0);
        let tb = clean_vec3(other.translation, 0.0);
        let sa = clean_vec3(self.scale, 1.0);
        let sb = clean_vec3(other.scale, 1.0);
        let t = lerp_vec3_f64(ta, tb, w, 0.0);
        let s = lerp_vec3_f64(sa, sb, w, 1.0);
        let qa = norm_quat(Quat::from_array(self.rotation));
        let qb = norm_quat(Quat::from_array(other.rotation));
        let qb_aligned = if qa.dot(qb) < 0.0 { -qb } else { qb };
        let r = norm_quat(qa.slerp(qb_aligned, w));
        Self {
            translation: t,
            rotation: r.to_array(),
            scale: s,
        }
    }

    /// Applies an additive pose delta (`additive - reference`) scaled by `weight` onto `self`.
    #[must_use]
    pub fn add_relative(self, reference: Self, additive: Self, weight: f32) -> Self {
        let w = if weight.is_finite() {
            weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let base_t = clean_vec3(self.translation, 0.0);
        let base_s = clean_vec3(self.scale, 1.0);
        if w <= 0.0 {
            return Self {
                translation: base_t.to_array(),
                rotation: norm_quat(Quat::from_array(self.rotation)).to_array(),
                scale: base_s.to_array(),
            };
        }
        let add_t = clean_vec3(additive.translation, 0.0).to_array();
        let ref_t = clean_vec3(reference.translation, 0.0).to_array();
        let add_s = clean_vec3(additive.scale, 1.0).to_array();
        let ref_s = clean_vec3(reference.scale, 1.0).to_array();
        let wd = f64::from(w);
        let clamp_f32 = |v: f64| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        };
        let base_t_arr = base_t.to_array();
        let base_s_arr = base_s.to_array();
        let out_t = [0, 1, 2].map(|i| {
            clamp_f32(f64::from(base_t_arr[i]) + (f64::from(add_t[i]) - f64::from(ref_t[i])) * wd)
        });
        let out_s = [0, 1, 2].map(|i| {
            clamp_f32(f64::from(base_s_arr[i]) + (f64::from(add_s[i]) - f64::from(ref_s[i])) * wd)
        });
        let q_ref = norm_quat(Quat::from_array(reference.rotation));
        let q_add = norm_quat(Quat::from_array(additive.rotation));
        let mut q_delta = norm_quat(q_ref.conjugate() * q_add);
        if q_delta.w < 0.0 {
            q_delta = -q_delta;
        }
        let q_scaled = norm_quat(Quat::IDENTITY.slerp(q_delta, w));
        let q_out = norm_quat(norm_quat(Quat::from_array(self.rotation)) * q_scaled);
        Self {
            translation: clean_vec3(out_t, 0.0).to_array(),
            rotation: q_out.to_array(),
            scale: clean_vec3(out_s, 1.0).to_array(),
        }
    }
}

/// One bone/joint in a [`Skeleton3d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Joint3d {
    /// Human-readable joint name.
    pub name: String,
    /// Optional parent joint index (`0..joints.len()`).
    pub parent: Option<u32>,
    /// Bind/rest-pose local TRS transform.
    pub rest_local: JointTransform3d,
    /// Column-major inverse bind matrix mapping mesh space into joint space.
    pub inverse_bind_matrix: [[f32; 4]; 4],
}

/// Articulated 3D skeleton hierarchy supporting arbitrary parent ordering safely.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct Skeleton3d {
    /// Ordered joints (`0..MAX_JOINTS_3D`).
    pub joints: Vec<Joint3d>,
}

impl Skeleton3d {
    /// Returns the rest-pose local transforms for every joint.
    #[must_use]
    pub fn rest_pose(&self) -> Vec<JointTransform3d> {
        self.joints.iter().map(|j| j.rest_local).collect()
    }

    /// Evaluates model-space world matrices for each joint safely (cycle-guarded and
    /// independent of parent-before-child ordering).
    #[must_use]
    pub fn evaluate_world_matrices(&self, local_poses: &[JointTransform3d]) -> Vec<Mat4> {
        let count = self.joints.len();
        let locals: Vec<Mat4> = (0..count)
            .map(|i| {
                local_poses
                    .get(i)
                    .copied()
                    .unwrap_or(self.joints[i].rest_local)
                    .to_mat4()
            })
            .collect();

        let mut resolved: Vec<Option<Mat4>> = vec![None; count];
        let mut stack = Vec::new();
        for start in 0..count {
            if resolved[start].is_some() {
                continue;
            }
            stack.clear();
            let mut cur = start;
            // Walk up parent chain bounded by `count` to prevent cycles from looping infinitely.
            for _ in 0..=count {
                if resolved[cur].is_some() {
                    break;
                }
                stack.push(cur);
                if let Some(p_u32) = self.joints[cur].parent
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
                let parent_mat = self.joints[idx]
                    .parent
                    .and_then(|p| usize::try_from(p).ok())
                    .and_then(|p| resolved.get(p).copied().flatten())
                    .unwrap_or(Mat4::IDENTITY);
                let prod = parent_mat * locals[idx];
                resolved[idx] = Some(if prod.is_finite() {
                    prod
                } else {
                    Mat4::IDENTITY
                });
            }
        }
        resolved
            .into_iter()
            .map(|m| m.unwrap_or(Mat4::IDENTITY))
            .collect()
    }

    /// Writes `world[j] * inverse_bind[j]` matrices into `out` starting at `base_slot`.
    pub fn compute_skin_palette(
        &self,
        local_poses: &[JointTransform3d],
        out: &mut SkinPalette3d,
        base_slot: u32,
    ) {
        let world_mats = self.evaluate_world_matrices(local_poses);
        let max_slots = usize::try_from(MAX_JOINTS_3D).unwrap_or(64);
        let base = usize::try_from(base_slot).unwrap_or(0);
        for (j, world) in world_mats.iter().enumerate() {
            let dst = base.saturating_add(j);
            if dst >= max_slots {
                break;
            }
            let raw_ibm = Mat4::from_cols_array_2d(&self.joints[j].inverse_bind_matrix);
            let ibm = if raw_ibm.is_finite() {
                raw_ibm
            } else {
                Mat4::IDENTITY
            };
            let prod = *world * ibm;
            let safe_mat = if prod.is_finite() {
                prod
            } else {
                Mat4::IDENTITY
            };
            out.joints[dst] = safe_mat.to_cols_array_2d();
        }
    }
}

/// Keyframe track interpolation mode for [`JointChannel3d`] (glTF 2.0 `LINEAR` vs `STEP`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrackInterpolation3d {
    /// Continuous linear (`VEC3`) or shortest-path quaternion SLERP (`VEC4`) interpolation.
    #[default]
    Linear,
    /// Constant step hold on `[t_k, t_{k+1})` jumping instantaneously to `v_{k+1}` at `t == t_{k+1}`.
    Step,
}

impl TrackInterpolation3d {
    /// Returns `true` when `self` is [`Self::Linear`].
    #[must_use]
    pub const fn is_linear(&self) -> bool {
        matches!(self, Self::Linear)
    }
}

/// Keyframe channel animating one joint's translation, rotation, and/or scale.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointChannel3d {
    /// Target joint index in [`Skeleton3d::joints`].
    pub joint_index: u32,
    /// Monotonically non-decreasing translation keyframe timestamps (seconds).
    pub translation_times: Vec<f32>,
    /// Translation values matching `translation_times`.
    pub translations: Vec<[f32; 3]>,
    /// Interpolation mode for `translations` (defaults to [`TrackInterpolation3d::Linear`]).
    #[serde(default, skip_serializing_if = "TrackInterpolation3d::is_linear")]
    pub translation_interpolation: TrackInterpolation3d,
    /// Monotonically non-decreasing rotation keyframe timestamps (seconds).
    pub rotation_times: Vec<f32>,
    /// Unit quaternion `[x, y, z, w]` values matching `rotation_times`.
    pub rotations: Vec<[f32; 4]>,
    /// Interpolation mode for `rotations` (defaults to [`TrackInterpolation3d::Linear`]).
    #[serde(default, skip_serializing_if = "TrackInterpolation3d::is_linear")]
    pub rotation_interpolation: TrackInterpolation3d,
    /// Monotonically non-decreasing scale keyframe timestamps (seconds).
    pub scale_times: Vec<f32>,
    /// Scale values matching `scale_times`.
    pub scales: Vec<[f32; 3]>,
    /// Interpolation mode for `scales` (defaults to [`TrackInterpolation3d::Linear`]).
    #[serde(default, skip_serializing_if = "TrackInterpolation3d::is_linear")]
    pub scale_interpolation: TrackInterpolation3d,
}

/// Deterministic keyframe skeletal animation clip with linear + quaternion SLERP sampling.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimationClip3d {
    /// Clip name.
    pub name: String,
    /// Total duration in seconds (`>= 0.0`).
    pub duration_secs: f32,
    /// Per-joint animation channels.
    pub channels: Vec<JointChannel3d>,
}

fn lerp_vec3_f64(a: Vec3, b: Vec3, weight: f32, default: f32) -> [f32; 3] {
    let wd = if weight.is_finite() {
        f64::from(weight.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let aa = a.to_array();
    let bb = b.to_array();
    let out = [0, 1, 2].map(|i| {
        let v = (1.0 - wd) * f64::from(aa[i]) + wd * f64::from(bb[i]);
        #[allow(clippy::cast_possible_truncation)]
        {
            v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
        }
    });
    clean_vec3(out, default).to_array()
}

fn find_step_keyframe_index(times: &[f32], t: f32) -> Option<usize> {
    if times.is_empty() || !t.is_finite() {
        return None;
    }
    let mut valid: Vec<(f32, usize)> = times
        .iter()
        .enumerate()
        .filter_map(|(idx, &ts)| ts.is_finite().then_some((ts, idx)))
        .collect();
    if valid.is_empty() {
        return None;
    }
    valid.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let pos = valid.partition_point(|&(ts, _)| ts <= t);
    Some(valid[pos.saturating_sub(1)].1)
}

fn find_keyframe_segment(times: &[f32], t: f32) -> Option<(usize, usize, f32)> {
    if times.is_empty() || !t.is_finite() {
        return None;
    }
    let mut valid: Vec<(f32, usize)> = times
        .iter()
        .enumerate()
        .filter_map(|(idx, &ts)| ts.is_finite().then_some((ts, idx)))
        .collect();
    if valid.is_empty() {
        return None;
    }
    valid.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if t <= valid[0].0 {
        return Some((valid[0].1, valid[0].1, 0.0));
    }
    for pair in valid.windows(2) {
        let (t0, i0) = pair[0];
        let (t1, i1) = pair[1];
        if t <= t1 {
            let dt = (f64::from(t1) - f64::from(t0)).max(1e-6);
            #[allow(clippy::cast_possible_truncation)]
            let alpha = ((f64::from(t) - f64::from(t0)) / dt).clamp(0.0, 1.0) as f32;
            return Some((i0, i1, if alpha.is_finite() { alpha } else { 0.0 }));
        }
    }
    let &(_, last_idx) = valid.last().unwrap_or(&valid[0]);
    Some((last_idx, last_idx, 0.0))
}

impl AnimationClip3d {
    fn effective_duration_secs(&self) -> f32 {
        if self.duration_secs.is_finite() && self.duration_secs > 1e-6 {
            return self.duration_secs;
        }
        let mut max_t = 0.0_f32;
        for ch in &self.channels {
            for &ts in ch
                .translation_times
                .iter()
                .chain(ch.rotation_times.iter())
                .chain(ch.scale_times.iter())
            {
                if ts.is_finite() && ts > max_t {
                    max_t = ts;
                }
            }
        }
        max_t
    }

    /// Evaluates the pose for `skeleton` at `time_secs` (sanitizing non-finite or negative times).
    #[must_use]
    pub fn sample_pose(
        &self,
        skeleton: &Skeleton3d,
        time_secs: f32,
        looping: bool,
    ) -> Vec<JointTransform3d> {
        let mut pose = skeleton.rest_pose();
        let clean_t = if time_secs.is_finite() {
            time_secs.max(0.0)
        } else {
            0.0
        };
        let eff_dur = self.effective_duration_secs();
        let t = if eff_dur.is_finite() && eff_dur > 1e-6 {
            if looping {
                clean_t.rem_euclid(eff_dur)
            } else {
                clean_t.min(eff_dur)
            }
        } else {
            0.0
        };

        for ch in &self.channels {
            let Ok(idx) = usize::try_from(ch.joint_index) else {
                continue;
            };
            let Some(joint_trs) = pose.get_mut(idx) else {
                continue;
            };
            if !ch.translation_times.is_empty()
                && ch.translation_times.len() == ch.translations.len()
            {
                match ch.translation_interpolation {
                    TrackInterpolation3d::Step => {
                        if let Some(k) = find_step_keyframe_index(&ch.translation_times, t) {
                            joint_trs.translation = clean_vec3(ch.translations[k], 0.0).to_array();
                        }
                    }
                    TrackInterpolation3d::Linear => {
                        if let Some((i0, i1, alpha)) =
                            find_keyframe_segment(&ch.translation_times, t)
                        {
                            let a = clean_vec3(ch.translations[i0], 0.0);
                            let b = clean_vec3(ch.translations[i1], 0.0);
                            joint_trs.translation = lerp_vec3_f64(a, b, alpha, 0.0);
                        }
                    }
                }
            }
            if !ch.rotation_times.is_empty() && ch.rotation_times.len() == ch.rotations.len() {
                match ch.rotation_interpolation {
                    TrackInterpolation3d::Step => {
                        if let Some(k) = find_step_keyframe_index(&ch.rotation_times, t) {
                            joint_trs.rotation =
                                norm_quat(Quat::from_array(ch.rotations[k])).to_array();
                        }
                    }
                    TrackInterpolation3d::Linear => {
                        if let Some((i0, i1, alpha)) = find_keyframe_segment(&ch.rotation_times, t)
                        {
                            let a = norm_quat(Quat::from_array(ch.rotations[i0]));
                            let b = norm_quat(Quat::from_array(ch.rotations[i1]));
                            // Shortest-path SLERP avoids 360-degree flip when dot < 0.
                            let b_aligned = if a.dot(b) < 0.0 { -b } else { b };
                            joint_trs.rotation = norm_quat(a.slerp(b_aligned, alpha)).to_array();
                        }
                    }
                }
            }
            if !ch.scale_times.is_empty() && ch.scale_times.len() == ch.scales.len() {
                match ch.scale_interpolation {
                    TrackInterpolation3d::Step => {
                        if let Some(k) = find_step_keyframe_index(&ch.scale_times, t) {
                            joint_trs.scale = clean_vec3(ch.scales[k], 1.0).to_array();
                        }
                    }
                    TrackInterpolation3d::Linear => {
                        if let Some((i0, i1, alpha)) = find_keyframe_segment(&ch.scale_times, t) {
                            let a = clean_vec3(ch.scales[i0], 1.0);
                            let b = clean_vec3(ch.scales[i1], 1.0);
                            joint_trs.scale = lerp_vec3_f64(a, b, alpha, 1.0);
                        }
                    }
                }
            }
        }
        pose
    }
}

/// GPU linear-blend skinning matrix palette (`64` `mat4x4<f32>` = `4,096` bytes UBO).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SkinPalette3d {
    /// Skinning matrices (`world_joint * inverse_bind`) in column-major order.
    pub joints: [[[f32; 4]; 4]; 64],
}

impl Default for SkinPalette3d {
    fn default() -> Self {
        Self {
            joints: [Mat4::IDENTITY.to_cols_array_2d(); 64],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<SkinPalette3d>() == 4096);
};

/// Packs 4 joint indices (`0..=63`) into one `u32` (`j0 | j1<<8 | j2<<16 | j3<<24`).
#[must_use]
pub const fn pack_joint_indices(j0: u8, j1: u8, j2: u8, j3: u8) -> u32 {
    (j0 as u32) | ((j1 as u32) << 8) | ((j2 as u32) << 16) | ((j3 as u32) << 24)
}

/// Quantizes 4 non-negative skinning weights to `[u8; 4]` summing to `255`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[must_use]
pub fn pack_joint_weights(w: [f32; 4]) -> [u8; 4] {
    let clean = |v: f32| -> f64 {
        if v.is_finite() {
            f64::from(v.max(0.0))
        } else {
            0.0
        }
    };
    let c = [clean(w[0]), clean(w[1]), clean(w[2]), clean(w[3])];
    let sum = c[0] + c[1] + c[2] + c[3];
    if !sum.is_finite() || sum <= 1e-12 {
        return [255, 0, 0, 0];
    }
    let inv = 255.0 / sum;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut q = [
        (c[0] * inv).round().clamp(0.0, 255.0) as u8,
        (c[1] * inv).round().clamp(0.0, 255.0) as u8,
        (c[2] * inv).round().clamp(0.0, 255.0) as u8,
        (c[3] * inv).round().clamp(0.0, 255.0) as u8,
    ];
    let total: u16 = u16::from(q[0]) + u16::from(q[1]) + u16::from(q[2]) + u16::from(q[3]);
    if total != 255 {
        let mut best = 0usize;
        for i in 1..4 {
            if q[i] > q[best] {
                best = i;
            }
        }
        let adjusted = i32::from(q[best]) + (255 - i32::from(total));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            q[best] = adjusted.clamp(0, 255) as u8;
        }
    }
    q
}

/// Generates a smooth 3-bone articulated column/totem with linear-blend skinning weights,
/// orthonormal tangents, outward CCW winding, and a bending keyframe [`AnimationClip3d`].
#[must_use]
pub fn generate_articulated_pillar(
    height: f32,
    radius: f32,
    segments: u32,
    rings: u32,
) -> (MeshData3d, Skeleton3d, AnimationClip3d) {
    let segments = segments.clamp(8, 64);
    let rings = rings.clamp(6, 48);
    let h = if height.is_finite() {
        height.clamp(0.5, 1.0e5)
    } else {
        3.0
    };
    let r_base = if radius.is_finite() {
        radius.clamp(0.08, 1.0e4)
    } else {
        0.35
    };
    let stride = segments + 1;

    let mut vertices =
        Vec::with_capacity(usize::try_from((rings + 1).saturating_mul(stride)).unwrap_or(0));
    let mut indices = Vec::with_capacity(
        usize::try_from(rings.saturating_mul(segments).saturating_mul(6)).unwrap_or(0),
    );

    let seg_f = f64::from(segments);
    let ring_f = f64::from(rings);
    for ring in 0..=rings {
        let v = f64::from(ring) / ring_f;
        let y = crate::camera3d::f64_to_f32_camera_rel(v) * h;
        // Gently tapered cylinder rounded near top & bottom
        let taper = 1.0 - 0.25 * crate::camera3d::f64_to_f32_camera_rel(v);
        let r = r_base * taper;

        // Smooth linear-blend weights across 3 vertical bones (0=base, 1=mid, 2=tip):
        let t_f = crate::camera3d::f64_to_f32_camera_rel(v);
        let (joints_packed, weights) = if t_f <= 0.5 {
            let w1 = (t_f * 2.0).clamp(0.0, 1.0);
            (
                pack_joint_indices(0, 1, 0, 0),
                pack_joint_weights([1.0 - w1, w1, 0.0, 0.0]),
            )
        } else {
            let w2 = ((t_f - 0.5) * 2.0).clamp(0.0, 1.0);
            (
                pack_joint_indices(1, 2, 0, 0),
                pack_joint_weights([1.0 - w2, w2, 0.0, 0.0]),
            )
        };

        for seg in 0..=segments {
            let u = f64::from(seg) / seg_f;
            let theta = u * std::f64::consts::TAU;
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            let nx = crate::camera3d::f64_to_f32_camera_rel(cos_t);
            let nz = crate::camera3d::f64_to_f32_camera_rel(sin_t);
            let tx = crate::camera3d::f64_to_f32_camera_rel(-sin_t);
            let tz = crate::camera3d::f64_to_f32_camera_rel(cos_t);
            vertices.push(Vertex3d {
                position: [nx * r, y, nz * r],
                normal: [nx, 0.0, nz],
                uv: [
                    crate::camera3d::f64_to_f32_camera_rel(u),
                    crate::camera3d::f64_to_f32_camera_rel(1.0 - v),
                ],
                tangent: [tx, 0.0, tz, -1.0],
                joints_packed,
                weights,
            });
        }
    }

    for ring in 0..rings {
        for seg in 0..segments {
            let a = ring * stride + seg;
            let b = (ring + 1) * stride + seg;
            let c = ring * stride + seg + 1;
            let d = (ring + 1) * stride + seg + 1;
            // Ring increases upward (+Y), theta increases clockwise from +Y (+Z at theta=0):
            // (b - a) = +Y, (c - a) = +Z -> (b - a) x (c - a) = +X (outward!).
            indices.extend_from_slice(&[a, b, c, c, b, d]);
        }
    }

    let half_h = h * 0.5;
    let skeleton = Skeleton3d {
        joints: vec![
            Joint3d {
                name: "root".to_owned(),
                parent: None,
                rest_local: JointTransform3d::default(),
                inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            },
            Joint3d {
                name: "mid".to_owned(),
                parent: Some(0),
                rest_local: JointTransform3d {
                    translation: [0.0, half_h, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: Mat4::from_translation(Vec3::new(0.0, -half_h, 0.0))
                    .to_cols_array_2d(),
            },
            Joint3d {
                name: "tip".to_owned(),
                parent: Some(1),
                rest_local: JointTransform3d {
                    translation: [0.0, half_h, 0.0],
                    ..JointTransform3d::default()
                },
                inverse_bind_matrix: Mat4::from_translation(Vec3::new(0.0, -h, 0.0))
                    .to_cols_array_2d(),
            },
        ],
    };

    let q_ident = Quat::IDENTITY.to_array();
    let q_mid_bend = Quat::from_rotation_z(-0.70).to_array();
    let q_tip_bend = Quat::from_rotation_z(-0.65).to_array();
    let clip = AnimationClip3d {
        name: "sway_bend".to_owned(),
        duration_secs: 1.0,
        channels: vec![
            JointChannel3d {
                joint_index: 1,
                rotation_times: vec![0.0, 0.5, 1.0],
                rotations: vec![q_ident, q_mid_bend, q_ident],
                ..JointChannel3d::default()
            },
            JointChannel3d {
                joint_index: 2,
                rotation_times: vec![0.0, 0.5, 1.0],
                rotations: vec![q_ident, q_tip_bend, q_ident],
                ..JointChannel3d::default()
            },
        ],
    };

    (MeshData3d { vertices, indices }, skeleton, clip)
}

/// Blends pose `a` toward pose `b` by `weight` (`0.0..=1.0`), optionally modulated per joint by
/// `joint_mask` (`0.0..=1.0`; missing entries default to `1.0`).
#[must_use]
pub fn blend_poses(
    a: &[JointTransform3d],
    b: &[JointTransform3d],
    weight: f32,
    joint_mask: Option<&[f32]>,
) -> Vec<JointTransform3d> {
    let base_w = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let len = a.len().max(b.len());
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let ta = a.get(i).copied().unwrap_or_default();
        let tb = b.get(i).copied().unwrap_or(ta);
        let mask_w = joint_mask.and_then(|m| m.get(i).copied()).map_or(1.0, |v| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
        out.push(ta.blend(tb, base_w * mask_w));
    }
    out
}

/// Applies an additive pose delta (`additive - reference`) onto `base` in place, modulated by
/// `weight` and an optional per-joint `joint_mask`.
pub fn apply_additive_pose(
    base: &mut [JointTransform3d],
    reference: &[JointTransform3d],
    additive: &[JointTransform3d],
    weight: f32,
    joint_mask: Option<&[f32]>,
) {
    let base_w = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    for (i, dst) in base.iter_mut().enumerate() {
        let Some(&add) = additive.get(i) else {
            continue;
        };
        let ref_t = reference.get(i).copied().unwrap_or_default();
        let mask_w = joint_mask.and_then(|m| m.get(i).copied()).map_or(1.0, |v| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
        *dst = dst.add_relative(ref_t, add, base_w * mask_w);
    }
}

/// How a secondary [`AnimationLayer3d`] composites onto the base state-machine pose.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlendLayerMode3d {
    /// Overrides masked joints toward the layer clip by `weight * mask[j]`.
    #[default]
    Override,
    /// Adds `layer_pose - rest_pose` delta onto masked joints (recoil, breathing, look-at).
    Additive,
}

/// Secondary skeletal animation layer evaluated on top of [`AnimationBlender3d`]'s base crossfade.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimationLayer3d {
    /// Clip index into the caller's `&[AnimationClip3d]` slice.
    pub clip_index: u32,
    /// Fixed-tick playback cursor in ticks (`tick_rate_hz`).
    pub tick: u64,
    /// Whether this layer loops its clip.
    pub looping: bool,
    /// Overall layer blend weight (`0.0..=1.0`).
    pub weight: f32,
    /// Override or additive composition mode.
    pub mode: BlendLayerMode3d,
    /// Optional per-joint mask (`0.0..=1.0`; empty means all joints = `1.0`).
    pub joint_mask: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct CrossfadeFrom3d {
    clip_index: u32,
    tick: u64,
    looping: bool,
    elapsed_ticks: u64,
    duration_ticks: u64,
}

/// Fixed-tick deterministic 3D skeletal animation crossfader & layered pose blender.
///
/// Advances strictly in integer `u64` ticks (`tick_rate_hz`), avoiding floating-point time drift
/// so pose evaluation and [`Self::state_digest_u64`] are bit-identical across 64-bit native and
/// 32-bit Wasm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimationBlender3d {
    /// Fixed simulation tick rate in Hz (default `60`).
    pub tick_rate_hz: u32,
    /// Currently active primary clip index.
    pub active_clip: u32,
    /// Fixed-tick cursor for `active_clip`.
    pub active_tick: u64,
    /// Whether `active_clip` loops.
    pub active_looping: bool,
    previous: Option<CrossfadeFrom3d>,
    /// Optional ordered secondary override / additive layers (e.g. upper-body aim or breathing).
    pub layers: Vec<AnimationLayer3d>,
}

impl AnimationBlender3d {
    /// Creates a new deterministic blender starting on `initial_clip` at tick `0`.
    #[must_use]
    pub fn new(initial_clip: u32, looping: bool, tick_rate_hz: u32) -> Self {
        Self {
            tick_rate_hz: tick_rate_hz.max(1),
            active_clip: initial_clip,
            active_tick: 0,
            active_looping: looping,
            previous: None,
            layers: Vec::new(),
        }
    }

    /// Initiates a smooth linear crossfade from the current primary clip to `next_clip` over
    /// `duration_ticks` (`0` snaps immediately).
    pub fn crossfade_to(&mut self, next_clip: u32, looping: bool, duration_ticks: u64) {
        if duration_ticks == 0 || next_clip == self.active_clip {
            self.active_clip = next_clip;
            self.active_tick = 0;
            self.active_looping = looping;
            self.previous = None;
            return;
        }
        self.previous = Some(CrossfadeFrom3d {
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

    /// Advances the active clip, active crossfade, and all secondary layers by `delta_ticks`.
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
        for layer in &mut self.layers {
            layer.tick = layer.tick.saturating_add(delta_ticks);
        }
    }

    /// Returns the current crossfade progress (`0.0..1.0`) when transitioning, or `None` when settled.
    #[must_use]
    pub fn crossfade_alpha(&self) -> Option<f32> {
        let prev = self.previous?;
        let denom = u128::from(prev.duration_ticks.max(1));
        let num = u128::from(prev.elapsed_ticks.min(prev.duration_ticks.max(1)));
        let ppm = u32::try_from(num.saturating_mul(1_000_000) / denom).unwrap_or(1_000_000);
        Some(crate::camera3d::f64_to_f32_camera_rel(f64::from(ppm) / 1_000_000.0).clamp(0.0, 1.0))
    }

    fn sample_tick_phase(&self, clip: &AnimationClip3d, tick: u64, looping: bool) -> f32 {
        let hz = u64::from(self.tick_rate_hz.max(1));
        let whole_s = tick / hz;
        let rem_ticks = tick % hz;
        #[allow(clippy::cast_precision_loss)]
        let sub_s = (rem_ticks as f64) / (hz as f64);
        let eff_dur = f64::from(clip.effective_duration_secs());
        if looping && eff_dur.is_finite() && eff_dur > 1e-6 {
            let mut rem_s = 0.0_f64;
            for shift in [48_u32, 32, 16, 0] {
                let chunk = f64::from(u16::try_from((whole_s >> shift) & 0xFFFF).unwrap_or(0));
                rem_s = (rem_s * 65_536.0 + chunk).rem_euclid(eff_dur);
            }
            crate::camera3d::f64_to_f32_camera_rel((rem_s + sub_s).rem_euclid(eff_dur))
        } else {
            #[allow(clippy::cast_precision_loss)]
            let raw = (whole_s as f64) + sub_s;
            crate::camera3d::f64_to_f32_camera_rel(raw)
        }
    }

    /// Evaluates the blended local joint pose for `skeleton` from `clips`.
    #[must_use]
    pub fn evaluate_pose(
        &self,
        skeleton: &Skeleton3d,
        clips: &[AnimationClip3d],
    ) -> Vec<JointTransform3d> {
        let sample_or_rest = |clip_idx: u32, tick: u64, looping: bool| -> Vec<JointTransform3d> {
            usize::try_from(clip_idx)
                .ok()
                .and_then(|i| clips.get(i))
                .map_or_else(
                    || skeleton.rest_pose(),
                    |clip| {
                        clip.sample_pose(
                            skeleton,
                            self.sample_tick_phase(clip, tick, looping),
                            false,
                        )
                    },
                )
        };

        let active_pose = sample_or_rest(self.active_clip, self.active_tick, self.active_looping);
        let mut pose = if let Some(prev) = self.previous {
            let prev_pose = sample_or_rest(prev.clip_index, prev.tick, prev.looping);
            let alpha = self.crossfade_alpha().unwrap_or(1.0);
            blend_poses(&prev_pose, &active_pose, alpha, None)
        } else {
            active_pose
        };

        if !self.layers.is_empty() {
            let rest_pose = skeleton.rest_pose();
            for layer in &self.layers {
                let mask = (!layer.joint_mask.is_empty()).then_some(layer.joint_mask.as_slice());
                let layer_pose = sample_or_rest(layer.clip_index, layer.tick, layer.looping);
                match layer.mode {
                    BlendLayerMode3d::Override => {
                        pose = blend_poses(&pose, &layer_pose, layer.weight, mask);
                    }
                    BlendLayerMode3d::Additive => {
                        apply_additive_pose(&mut pose, &rest_pose, &layer_pose, layer.weight, mask);
                    }
                }
            }
        }
        pose
    }

    /// Fixed-width 64-bit FNV-1a digest of the blender's deterministic state.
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
        if let Some(prev) = self.previous {
            mix(&[1]);
            mix(&prev.clip_index.to_le_bytes());
            mix(&prev.tick.to_le_bytes());
            mix(&[u8::from(prev.looping)]);
            mix(&prev.elapsed_ticks.to_le_bytes());
            mix(&prev.duration_ticks.to_le_bytes());
        } else {
            mix(&[0]);
        }
        let canon_bits = |v: f32| -> u32 {
            if v.is_nan() {
                0x7fc0_0000
            } else if v == 0.0 {
                0
            } else {
                v.to_bits()
            }
        };
        let layer_count = u32::try_from(self.layers.len()).unwrap_or(u32::MAX);
        mix(&layer_count.to_le_bytes());
        for layer in &self.layers {
            mix(&layer.clip_index.to_le_bytes());
            mix(&layer.tick.to_le_bytes());
            mix(&[u8::from(layer.looping)]);
            mix(&canon_bits(layer.weight).to_le_bytes());
            mix(&[match layer.mode {
                BlendLayerMode3d::Override => 0,
                BlendLayerMode3d::Additive => 1,
            }]);
            let mask_len = u32::try_from(layer.joint_mask.len()).unwrap_or(u32::MAX);
            mix(&mask_len.to_le_bytes());
            for &m in &layer.joint_mask {
                mix(&canon_bits(m).to_le_bytes());
            }
        }
        h
    }
}

/// Parameters for analytic 2-bone Inverse Kinematics ([`solve_two_bone_ik`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwoBoneIk3d {
    /// Upper-limb root joint index (e.g. hip or shoulder).
    pub root_joint: u32,
    /// Middle hinge joint index (e.g. knee or elbow; child of `root_joint`).
    pub mid_joint: u32,
    /// End-effector joint index (e.g. ankle, wrist, or tip; child of `mid_joint`).
    pub end_joint: u32,
    /// Desired end-effector position in skeleton model space.
    pub target_model_space: [f32; 3],
    /// Pole hint position in skeleton model space steering the hinge bend direction.
    pub pole_model_space: [f32; 3],
    /// Blend factor (`0.0` = no change, `1.0` = full analytic IK solve).
    pub weight: f32,
}

/// Diagnostic outcome returned by [`solve_two_bone_ik`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoBoneIkResult3d {
    /// `true` when the 3-joint chain was valid and non-degenerate.
    pub solved: bool,
    /// Final model-space position of `end_joint` after applying IK.
    pub end_position_model: [f32; 3],
    /// Euclidean distance between `end_position_model` and `target_model_space`.
    pub residual_error: f32,
}

fn quat_from_unit_vecs(from: Vec3, to: Vec3, fallback_axis: Vec3) -> Quat {
    let f = from.normalize_or(Vec3::Y);
    let t = to.normalize_or(Vec3::Y);
    let d = f.dot(t).clamp(-1.0, 1.0);
    if d > 0.999_999 {
        return Quat::IDENTITY;
    }
    if d < -0.999_999 {
        let axis = fallback_axis.normalize_or(if f.x.abs() < 0.9 { Vec3::X } else { Vec3::Z });
        return Quat::from_axis_angle(axis, std::f32::consts::PI);
    }
    Quat::from_rotation_arc(f, t)
}

fn is_strict_ancestor(skeleton: &Skeleton3d, ancestor: usize, descendant: usize) -> bool {
    let count = skeleton.joints.len();
    if ancestor >= count || descendant >= count || ancestor == descendant {
        return false;
    }
    let mut cur = descendant;
    for _ in 0..count {
        let Some(p_u32) = skeleton.joints[cur].parent else {
            return false;
        };
        let Ok(p) = usize::try_from(p_u32) else {
            return false;
        };
        if p >= count || p == cur {
            return false;
        }
        if p == ancestor {
            return true;
        }
        cur = p;
    }
    false
}

fn dvec3_unit_or(v: glam::DVec3, fallback: Vec3) -> Vec3 {
    let max_abs = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return fallback;
    }
    let scaled = v / max_abs;
    let len = scaled.length();
    if len.is_finite() && len > 0.0 {
        (scaled / len).as_vec3()
    } else {
        fallback
    }
}

fn dist_f64_clamped_f32(a: Vec3, b: Vec3) -> f32 {
    let d = (a.as_dvec3() - b.as_dvec3()).length();
    if d.is_finite() {
        #[allow(clippy::cast_possible_truncation)]
        {
            d.min(f64::from(f32::MAX)) as f32
        }
    } else {
        f32::MAX
    }
}

fn world_parent_rotation(
    skeleton: &Skeleton3d,
    worlds: &[Mat4],
    local_poses: &[JointTransform3d],
    joint_idx: usize,
) -> Quat {
    let Some(parent_u32) = skeleton.joints.get(joint_idx).and_then(|j| j.parent) else {
        return Quat::IDENTITY;
    };
    let Ok(parent_idx) = usize::try_from(parent_u32) else {
        return Quat::IDENTITY;
    };
    if let Some(&parent_mat) = worlds.get(parent_idx) {
        let det = parent_mat.determinant();
        let lx = parent_mat.x_axis.truncate().length_squared();
        let ly = parent_mat.y_axis.truncate().length_squared();
        let lz = parent_mat.z_axis.truncate().length_squared();
        if parent_mat.is_finite()
            && det.is_finite()
            && det > 1e-8
            && lx > 1e-10
            && ly > 1e-10
            && lz > 1e-10
        {
            let (_, rot, _) = parent_mat.to_scale_rotation_translation();
            return norm_quat(rot);
        }
    }
    // Singular / zero-scale / mirrored ancestor fallback: compose ancestor local unit quaternions
    // directly from root to `parent_idx` (cycle-guarded) without dividing by zero scale axes.
    let count = skeleton.joints.len();
    let mut chain = Vec::new();
    let mut cur = Some(parent_idx);
    while let Some(idx) = cur {
        if idx >= count || chain.contains(&idx) {
            break;
        }
        chain.push(idx);
        cur = skeleton.joints[idx]
            .parent
            .and_then(|p| usize::try_from(p).ok());
    }
    let mut acc = Quat::IDENTITY;
    for &idx in chain.iter().rev() {
        let tr = local_poses
            .get(idx)
            .copied()
            .unwrap_or(skeleton.joints[idx].rest_local);
        acc = norm_quat(acc * norm_quat(Quat::from_array(tr.rotation)));
    }
    acc
}

/// Solves analytic Law-of-Cosines 2-bone Inverse Kinematics in place on `local_poses`.
///
/// Updates `root_joint` and `mid_joint` local rotations (accounting for arbitrary rotated parent
/// chains) so `end_joint` reaches `params.target_model_space` while `mid_joint` bends toward
/// `params.pole_model_space`. Clamps unreachable distances cleanly without `NaN`s.
pub fn solve_two_bone_ik(
    skeleton: &Skeleton3d,
    local_poses: &mut [JointTransform3d],
    params: TwoBoneIk3d,
) -> TwoBoneIkResult3d {
    let target = Vec3::from_array(params.target_model_space);
    let pole = Vec3::from_array(params.pole_model_space);
    let weight = if params.weight.is_finite() {
        params.weight.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let (Ok(root_i), Ok(mid_i), Ok(end_i)) = (
        usize::try_from(params.root_joint),
        usize::try_from(params.mid_joint),
        usize::try_from(params.end_joint),
    ) else {
        return TwoBoneIkResult3d {
            solved: false,
            end_position_model: [0.0; 3],
            residual_error: 0.0,
        };
    };

    let count = skeleton.joints.len().min(local_poses.len());
    if root_i >= count
        || mid_i >= count
        || end_i >= count
        || root_i == mid_i
        || mid_i == end_i
        || root_i == end_i
        || !target.is_finite()
        || !pole.is_finite()
        || !is_strict_ancestor(skeleton, root_i, mid_i)
        || !is_strict_ancestor(skeleton, mid_i, end_i)
    {
        return TwoBoneIkResult3d {
            solved: false,
            end_position_model: [0.0; 3],
            residual_error: 0.0,
        };
    }

    let worlds_0 = skeleton.evaluate_world_matrices(local_poses);
    let p_root = worlds_0[root_i].transform_point3(Vec3::ZERO);
    let p_mid = worlds_0[mid_i].transform_point3(Vec3::ZERO);
    let p_end = worlds_0[end_i].transform_point3(Vec3::ZERO);
    if !p_root.is_finite() || !p_mid.is_finite() || !p_end.is_finite() {
        return TwoBoneIkResult3d {
            solved: false,
            end_position_model: [0.0; 3],
            residual_error: 0.0,
        };
    }

    if weight <= 0.0 {
        return TwoBoneIkResult3d {
            solved: true,
            end_position_model: p_end.to_array(),
            residual_error: dist_f64_clamped_f32(p_end, target),
        };
    }

    let p_root_d = p_root.as_dvec3();
    let p_mid_d = p_mid.as_dvec3();
    let p_end_d = p_end.as_dvec3();
    let l1_d = (p_mid_d - p_root_d).length();
    let l2_d = (p_end_d - p_mid_d).length();
    if !l1_d.is_finite() || !l2_d.is_finite() || l1_d < 1e-5 || l2_d < 1e-5 {
        return TwoBoneIkResult3d {
            solved: false,
            end_position_model: p_end.to_array(),
            residual_error: dist_f64_clamped_f32(p_end, target),
        };
    }

    let to_target_d = target.as_dvec3() - p_root_d;
    let raw_dist_d = to_target_d.length();
    let min_reach_d = (l1_d - l2_d).abs() + 1e-4;
    let max_reach_d = (l1_d + l2_d - 1e-4).max(min_reach_d);
    let d_d = raw_dist_d.clamp(min_reach_d, max_reach_d);
    let t_dir = if raw_dist_d.is_finite() && raw_dist_d > 1e-6 {
        (to_target_d / raw_dist_d).as_vec3()
    } else {
        dvec3_unit_or(p_mid_d - p_root_d, Vec3::Y)
    };

    // Orthonormal pole-plane direction perpendicular to `t_dir` (evaluated in `f64` for large coordinates).
    let t_dir_d = t_dir.as_dvec3();
    let pole_vec_d = pole.as_dvec3() - p_root_d;
    let pole_proj_d = pole_vec_d - t_dir_d * pole_vec_d.dot(t_dir_d);
    let pole_proj_len = pole_proj_d.length();
    let bend_dir = if pole_proj_len.is_finite() && pole_proj_len > 1e-6 {
        (pole_proj_d / pole_proj_len).as_vec3()
    } else {
        let fallback = if t_dir.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        (fallback - t_dir * fallback.dot(t_dir)).normalize_or(Vec3::Z)
    };
    let bend_dir_d = bend_dir.as_dvec3();

    // Law of Cosines for exact hinge angle at `root_joint` (evaluated in `f64` so wide limbs never overflow `l1 * l1`).
    let cos_alpha_d =
        ((l1_d * l1_d + d_d * d_d - l2_d * l2_d) / (2.0 * l1_d * d_d)).clamp(-1.0, 1.0);
    let sin_alpha_d = (1.0 - cos_alpha_d * cos_alpha_d).max(0.0).sqrt();
    let desired_mid_d =
        p_root_d + t_dir_d * (l1_d * cos_alpha_d) + bend_dir_d * (l1_d * sin_alpha_d);
    let desired_end_d = p_root_d + t_dir_d * d_d;

    // 1. Rotate `root_joint` to point upper limb at `desired_mid`.
    let u_cur = dvec3_unit_or(p_mid_d - p_root_d, Vec3::Y);
    let u_des = dvec3_unit_or(desired_mid_d - p_root_d, Vec3::Y);
    let q_root_delta_world = quat_from_unit_vecs(u_cur, u_des, bend_dir);
    let parent_rot_root = world_parent_rotation(skeleton, &worlds_0, local_poses, root_i);
    let q_root_local_old = norm_quat(Quat::from_array(local_poses[root_i].rotation));
    let q_root_local_new = norm_quat(
        parent_rot_root.conjugate() * q_root_delta_world * parent_rot_root * q_root_local_old,
    );
    let q_root_aligned = if q_root_local_old.dot(q_root_local_new) < 0.0 {
        -q_root_local_new
    } else {
        q_root_local_new
    };
    local_poses[root_i].rotation =
        norm_quat(q_root_local_old.slerp(q_root_aligned, weight)).to_array();

    // 2. Re-evaluate chain after root rotation, then rotate `mid_joint` to reach `desired_end`.
    let worlds_1 = skeleton.evaluate_world_matrices(local_poses);
    let p_mid1 = worlds_1[mid_i].transform_point3(Vec3::ZERO);
    let p_end1 = worlds_1[end_i].transform_point3(Vec3::ZERO);
    let l_cur = dvec3_unit_or(p_end1.as_dvec3() - p_mid1.as_dvec3(), Vec3::Y);
    let l_des = dvec3_unit_or(desired_end_d - p_mid1.as_dvec3(), Vec3::Y);
    let q_mid_delta_world = quat_from_unit_vecs(l_cur, l_des, bend_dir);
    let parent_rot_mid = world_parent_rotation(skeleton, &worlds_1, local_poses, mid_i);
    let q_mid_local_old = norm_quat(Quat::from_array(local_poses[mid_i].rotation));
    let q_mid_local_new = norm_quat(
        parent_rot_mid.conjugate() * q_mid_delta_world * parent_rot_mid * q_mid_local_old,
    );
    let q_mid_aligned = if q_mid_local_old.dot(q_mid_local_new) < 0.0 {
        -q_mid_local_new
    } else {
        q_mid_local_new
    };
    local_poses[mid_i].rotation =
        norm_quat(q_mid_local_old.slerp(q_mid_aligned, weight)).to_array();

    let worlds_final = skeleton.evaluate_world_matrices(local_poses);
    let final_end = worlds_final[end_i].transform_point3(Vec3::ZERO);
    TwoBoneIkResult3d {
        solved: true,
        end_position_model: final_end.to_array(),
        residual_error: dist_f64_clamped_f32(final_end, target),
    }
}

/// Parameters for multi-joint 3D FABRIK (Forward And Backward Reaching Inverse Kinematics,
/// [`solve_fabrik_ik`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FabrikIk3d {
    /// Ordered joint indices from chain root (`chain_joints[0]`) to end-effector (`chain_joints[n - 1]`).
    /// Must contain at least 2 distinct valid joints (up to [`MAX_JOINTS_3D`]).
    pub chain_joints: Vec<u32>,
    /// Desired end-effector position in skeleton model space.
    pub target_model_space: [f32; 3],
    /// Optional pole hint position in model space steering intermediate joints out of collinear lock.
    pub pole_model_space: Option<[f32; 3]>,
    /// Maximum reaching iterations (`1..=64`, default `16`).
    pub max_iterations: u32,
    /// Convergence distance tolerance in meters (`>= 1e-5`, default `1e-3`).
    pub tolerance: f32,
    /// Blend factor (`0.0` = no change, `1.0` = full FABRIK solve).
    pub weight: f32,
}

impl Default for FabrikIk3d {
    fn default() -> Self {
        Self {
            chain_joints: Vec::new(),
            target_model_space: [0.0, 0.0, 0.0],
            pole_model_space: None,
            max_iterations: 16,
            tolerance: 1e-3,
            weight: 1.0,
        }
    }
}

/// Diagnostic outcome returned by [`solve_fabrik_ik`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabrikIkResult3d {
    /// `true` when the chain was valid and solved cleanly.
    pub solved: bool,
    /// Number of forward-backward iterations executed.
    pub iterations_used: u32,
    /// Final model-space position of the chain end-effector.
    pub end_position_model: [f32; 3],
    /// Euclidean distance between `end_position_model` and `target_model_space`.
    pub residual_error: f32,
}

/// Solves multi-joint 3D FABRIK Inverse Kinematics in place on `local_poses` for an arbitrary
/// `N`-joint chain (`N >= 2`), accounting for rotated parent hierarchies and clamping unreachable
/// targets smoothly without `NaN`s.
pub fn solve_fabrik_ik(
    skeleton: &Skeleton3d,
    local_poses: &mut [JointTransform3d],
    params: &FabrikIk3d,
) -> FabrikIkResult3d {
    let target = Vec3::from_array(params.target_model_space);
    let weight = if params.weight.is_finite() {
        params.weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let count = skeleton.joints.len().min(local_poses.len());
    let max_chain = usize::try_from(MAX_JOINTS_3D).unwrap_or(64);
    if params.chain_joints.len() < 2 || params.chain_joints.len() > max_chain || !target.is_finite()
    {
        return FabrikIkResult3d {
            solved: false,
            iterations_used: 0,
            end_position_model: [0.0; 3],
            residual_error: 0.0,
        };
    }

    let mut chain = Vec::with_capacity(params.chain_joints.len());
    for &j in &params.chain_joints {
        let Ok(idx) = usize::try_from(j) else {
            return FabrikIkResult3d {
                solved: false,
                iterations_used: 0,
                end_position_model: [0.0; 3],
                residual_error: 0.0,
            };
        };
        if idx >= count || chain.contains(&idx) {
            return FabrikIkResult3d {
                solved: false,
                iterations_used: 0,
                end_position_model: [0.0; 3],
                residual_error: 0.0,
            };
        }
        chain.push(idx);
    }
    if !chain
        .windows(2)
        .all(|w| is_strict_ancestor(skeleton, w[0], w[1]))
    {
        return FabrikIkResult3d {
            solved: false,
            iterations_used: 0,
            end_position_model: [0.0; 3],
            residual_error: 0.0,
        };
    }

    let worlds_0 = skeleton.evaluate_world_matrices(local_poses);
    let n = chain.len();
    let pts_f32: Vec<Vec3> = chain
        .iter()
        .map(|&idx| worlds_0[idx].transform_point3(Vec3::ZERO))
        .collect();
    if !pts_f32.iter().all(|p| p.is_finite()) {
        return FabrikIkResult3d {
            solved: false,
            iterations_used: 0,
            end_position_model: [0.0; 3],
            residual_error: 0.0,
        };
    }
    let mut pts: Vec<glam::DVec3> = pts_f32.iter().map(|p| p.as_dvec3()).collect();
    let root_origin_d = pts[0];
    let target_d = target.as_dvec3();

    if weight <= 0.0 {
        let end_p = pts_f32[n - 1];
        return FabrikIkResult3d {
            solved: true,
            iterations_used: 0,
            end_position_model: end_p.to_array(),
            residual_error: dist_f64_clamped_f32(end_p, target),
        };
    }

    let mut lengths = Vec::with_capacity(n - 1);
    let mut total_reach_d = 0.0_f64;
    for i in 0..(n - 1) {
        let len_d = (pts[i + 1] - pts[i]).length();
        if !len_d.is_finite() || len_d < 1e-5 {
            return FabrikIkResult3d {
                solved: false,
                iterations_used: 0,
                end_position_model: pts_f32[n - 1].to_array(),
                residual_error: dist_f64_clamped_f32(pts_f32[n - 1], target),
            };
        }
        lengths.push(len_d);
        total_reach_d += len_d;
    }

    let to_target_d = target_d - root_origin_d;
    let dist_to_target_d = to_target_d.length();
    let t_dir = if dist_to_target_d.is_finite() && dist_to_target_d > 1e-6 {
        (to_target_d / dist_to_target_d).as_vec3()
    } else {
        dvec3_unit_or(pts[1] - pts[0], Vec3::Y)
    };

    // Determine optional pole bend plane direction perpendicular to root->target (evaluated in `f64`).
    let t_dir_d = t_dir.as_dvec3();
    let pole_bend_dir = params
        .pole_model_space
        .map(Vec3::from_array)
        .filter(|p| p.is_finite())
        .map(|pole| {
            let pv = pole.as_dvec3() - root_origin_d;
            let proj = pv - t_dir_d * pv.dot(t_dir_d);
            let len = proj.length();
            if len.is_finite() && len > 1e-6 {
                (proj / len).as_vec3()
            } else {
                let helper = if t_dir.y.abs() < 0.9 {
                    Vec3::Y
                } else {
                    Vec3::X
                };
                (helper - t_dir * helper.dot(t_dir)).normalize_or(Vec3::Z)
            }
        });

    let mut iterations_used = 0u32;
    if dist_to_target_d >= total_reach_d - 1e-4 {
        // Out of reach: stretch straight along t_dir preserving exact segment lengths.
        for i in 0..(n - 1) {
            pts[i + 1] = pts[i] + t_dir_d * lengths[i];
        }
        iterations_used = 1;
    } else {
        // Seed bend plane once before reaching (breaks straight-line collinearity AND aligns pole).
        if n >= 3 {
            let max_off_axis = pts[1..(n - 1)]
                .iter()
                .map(|&p| {
                    let v = p - root_origin_d;
                    (v - t_dir_d * v.dot(t_dir_d)).length()
                })
                .fold(0.0_f64, f64::max);
            if let Some(bend) = pole_bend_dir {
                let bend_d = bend.as_dvec3();
                for (i, p) in pts.iter_mut().enumerate().take(n - 1).skip(1) {
                    let frac = f64::from(u16::try_from(i).unwrap_or(1))
                        / f64::from(u16::try_from(n - 1).unwrap_or(1));
                    let arch = (frac * std::f64::consts::PI).sin();
                    *p = root_origin_d
                        + t_dir_d * (dist_to_target_d * frac)
                        + bend_d * (total_reach_d * 0.35 * arch);
                }
            } else if max_off_axis < 1e-3 {
                let helper = if t_dir.y.abs() < 0.9 {
                    Vec3::Y
                } else {
                    Vec3::X
                };
                let nudge_dir_d = (helper - t_dir * helper.dot(t_dir))
                    .normalize_or(Vec3::Z)
                    .as_dvec3();
                for (i, p) in pts.iter_mut().enumerate().take(n - 1).skip(1) {
                    let frac = f64::from(u16::try_from(i).unwrap_or(1))
                        / f64::from(u16::try_from(n - 1).unwrap_or(1));
                    let arch = (frac * std::f64::consts::PI).sin();
                    *p += nudge_dir_d * (total_reach_d * 0.12 * arch);
                }
            }
        }

        let max_iters = params.max_iterations.clamp(1, 64);
        let tol_d = if params.tolerance.is_finite() {
            f64::from(params.tolerance).clamp(1e-5, 1.0e9)
        } else {
            1e-3
        };
        for iter in 0..max_iters {
            iterations_used = iter + 1;
            // Forward reaching: place end-effector on target, pull backwards toward root.
            pts[n - 1] = target_d;
            for i in (0..(n - 1)).rev() {
                let dir = dvec3_unit_or(pts[i] - pts[i + 1], -t_dir).as_dvec3();
                pts[i] = pts[i + 1] + dir * lengths[i];
            }
            // Backward reaching: re-pin root, push forward preserving exact bone lengths.
            pts[0] = root_origin_d;
            for i in 0..(n - 1) {
                let dir = dvec3_unit_or(pts[i + 1] - pts[i], t_dir).as_dvec3();
                pts[i + 1] = pts[i] + dir * lengths[i];
            }
            if (pts[n - 1] - target_d).length() <= tol_d {
                break;
            }
        }
    }

    // Apply incremental local joint rotations from root to chain[n - 2].
    let fallback_axis = pole_bend_dir.unwrap_or(Vec3::Z);
    for i in 0..(n - 1) {
        let j_idx = chain[i];
        let next_idx = chain[i + 1];
        let worlds_cur = skeleton.evaluate_world_matrices(local_poses);
        let p_cur = worlds_cur[j_idx].transform_point3(Vec3::ZERO);
        let p_next = worlds_cur[next_idx].transform_point3(Vec3::ZERO);
        let cur_dir = dvec3_unit_or(p_next.as_dvec3() - p_cur.as_dvec3(), Vec3::Y);
        let des_dir = dvec3_unit_or(pts[i + 1] - pts[i], cur_dir);
        let q_delta_world = quat_from_unit_vecs(cur_dir, des_dir, fallback_axis);
        let parent_rot = world_parent_rotation(skeleton, &worlds_cur, local_poses, j_idx);
        let q_local_old = norm_quat(Quat::from_array(local_poses[j_idx].rotation));
        let q_local_new =
            norm_quat(parent_rot.conjugate() * q_delta_world * parent_rot * q_local_old);
        let q_aligned = if q_local_old.dot(q_local_new) < 0.0 {
            -q_local_new
        } else {
            q_local_new
        };
        local_poses[j_idx].rotation = norm_quat(q_local_old.slerp(q_aligned, weight)).to_array();
    }

    let worlds_final = skeleton.evaluate_world_matrices(local_poses);
    let final_end = worlds_final[chain[n - 1]].transform_point3(Vec3::ZERO);
    FabrikIkResult3d {
        solved: true,
        iterations_used,
        end_position_model: final_end.to_array(),
        residual_error: dist_f64_clamped_f32(final_end, target),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rest_pose_produces_exact_identity_skin_palette_and_bent_pose_deforms_tip() {
        let (mesh, skel, clip) = generate_articulated_pillar(2.0, 0.25, 16, 12);
        assert!(!mesh.vertices.is_empty());

        // 1. Rest pose must yield identity skinning matrices (world * inverse_bind == I).
        let mut palette = SkinPalette3d::default();
        skel.compute_skin_palette(&skel.rest_pose(), &mut palette, 0);
        for (j, joint) in palette.joints.iter().enumerate().take(3) {
            let m = Mat4::from_cols_array_2d(joint);
            for (a, b) in m
                .to_cols_array()
                .iter()
                .zip(Mat4::IDENTITY.to_cols_array().iter())
            {
                assert!((a - b).abs() < 1e-5, "joint {j} rest skin matrix != I");
            }
        }

        // 2. Sampled bend pose at t=0.5s must deflect the tip vertex significantly in +X!
        let bent_pose = clip.sample_pose(&skel, 0.5, true);
        skel.compute_skin_palette(&bent_pose, &mut palette, 0);
        let tip_mat = Mat4::from_cols_array_2d(&palette.joints[2]);
        let deformed_tip = tip_mat.transform_point3(Vec3::new(0.0, 2.0, 0.0));
        assert!(
            deformed_tip.x > 0.5,
            "expected bent pillar tip to deflect strongly in +X, got {deformed_tip:?}"
        );
    }

    #[test]
    fn unsorted_joint_parent_order_and_cycles_never_panic_or_loop() {
        // Put child BEFORE parent intentionally!
        let skel = Skeleton3d {
            joints: vec![
                Joint3d {
                    name: "child".to_owned(),
                    parent: Some(1),
                    rest_local: JointTransform3d {
                        translation: [0.0, 2.0, 0.0],
                        ..JointTransform3d::default()
                    },
                    inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
                },
                Joint3d {
                    name: "parent".to_owned(),
                    parent: None,
                    rest_local: JointTransform3d {
                        translation: [3.0, 0.0, 0.0],
                        ..JointTransform3d::default()
                    },
                    inverse_bind_matrix: Mat4::IDENTITY.to_cols_array_2d(),
                },
            ],
        };
        let worlds = skel.evaluate_world_matrices(&skel.rest_pose());
        let child_pos = worlds[0].transform_point3(Vec3::ZERO);
        assert!((child_pos - Vec3::new(3.0, 2.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn animation_blender_crossfades_and_layers_deterministically() {
        let (_, skel, bend_clip) = generate_articulated_pillar(2.0, 0.25, 12, 8);
        let idle_clip = AnimationClip3d {
            name: "idle".to_owned(),
            duration_secs: 1.0,
            channels: Vec::new(),
        };
        let additive_tilt = AnimationClip3d {
            name: "tilt_layer".to_owned(),
            duration_secs: 1.0,
            channels: vec![JointChannel3d {
                joint_index: 2,
                rotation_times: vec![0.0, 1.0],
                rotations: vec![
                    Quat::from_rotation_x(0.45).to_array(),
                    Quat::from_rotation_x(0.45).to_array(),
                ],
                ..JointChannel3d::default()
            }],
        };
        let clips = [idle_clip, bend_clip, additive_tilt];

        let mut blender = AnimationBlender3d::new(0, true, 60);
        blender.crossfade_to(1, true, 60);
        blender.advance_ticks(30); // halfway through 1-second crossfade -> t = 0.5s, alpha = 0.5!
        assert!((blender.crossfade_alpha().unwrap_or(0.0) - 0.5).abs() < 1e-5);

        let blended_pose = blender.evaluate_pose(&skel, &clips);
        let full_bend_pose = clips[1].sample_pose(&skel, 0.5, true);
        let w_rest =
            skel.evaluate_world_matrices(&skel.rest_pose())[2].transform_point3(Vec3::ZERO);
        let w_blend = skel.evaluate_world_matrices(&blended_pose)[2].transform_point3(Vec3::ZERO);
        let w_full = skel.evaluate_world_matrices(&full_bend_pose)[2].transform_point3(Vec3::ZERO);
        assert!(
            w_blend.x > w_rest.x + 0.15 && w_blend.x < w_full.x - 0.10,
            "50% crossfade tip X must sit strictly between rest and full bend: rest={w_rest:?} blend={w_blend:?} full={w_full:?}"
        );

        // Add an additive tip-tilt layer masked strictly to joint 2 (leaving joints 0 & 1 untouched).
        blender.layers.push(AnimationLayer3d {
            clip_index: 2,
            tick: 0,
            looping: true,
            weight: 1.0,
            mode: BlendLayerMode3d::Additive,
            joint_mask: vec![0.0, 0.0, 1.0],
        });
        let layered_pose = blender.evaluate_pose(&skel, &clips);
        assert_eq!(layered_pose[0], blended_pose[0]);
        assert_eq!(layered_pose[1], blended_pose[1]);
        assert_ne!(layered_pose[2], blended_pose[2]);

        // Advance past crossfade completion -> settles cleanly on clip 1.
        let digest_mid = blender.state_digest_u64();
        blender.advance_ticks(30);
        assert!(blender.crossfade_alpha().is_none());
        assert_ne!(digest_mid, blender.state_digest_u64());
    }

    #[test]
    fn two_bone_ik_converges_precisely_and_respects_pole_and_reach_limits() {
        let (_, skel, _) = generate_articulated_pillar(2.0, 0.25, 12, 8);
        // Reachable target within l1 + l2 = 1.0 + 1.0 = 2.0 m
        let target = [0.85, 1.25, 0.35];
        let pole = [0.0, 1.0, 2.0];
        let mut pose = skel.rest_pose();
        let res = solve_two_bone_ik(
            &skel,
            &mut pose,
            TwoBoneIk3d {
                root_joint: 0,
                mid_joint: 1,
                end_joint: 2,
                target_model_space: target,
                pole_model_space: pole,
                weight: 1.0,
            },
        );
        assert!(res.solved);
        assert!(
            res.residual_error < 1e-3,
            "reachable 2-bone IK target must converge within 1mm, got err={} pos={:?}",
            res.residual_error,
            res.end_position_model
        );
        let worlds = skel.evaluate_world_matrices(&pose);
        let mid_pos = worlds[1].transform_point3(Vec3::ZERO);
        assert!(
            mid_pos.z > 0.2,
            "mid joint must bend toward +Z pole vector, got mid={mid_pos:?}"
        );

        // Out-of-reach target (5m away > 2m max limb reach) clamps smoothly with zero NaN.
        let mut stretch_pose = skel.rest_pose();
        let far_res = solve_two_bone_ik(
            &skel,
            &mut stretch_pose,
            TwoBoneIk3d {
                root_joint: 0,
                mid_joint: 1,
                end_joint: 2,
                target_model_space: [5.0, 0.0, 0.0],
                pole_model_space: [0.0, 1.0, 0.0],
                weight: 1.0,
            },
        );
        assert!(far_res.solved);
        assert!(far_res.residual_error.is_finite());
        assert!(
            (far_res.end_position_model[0] - 2.0).abs() < 0.01,
            "out-of-reach IK must extend straight toward target (~2.0m), got {:?}",
            far_res.end_position_model
        );
    }

    #[test]
    fn fabrik_ik_converges_5_joint_chain_with_pole_and_clamps_out_of_reach() {
        // 5-joint vertical chain (4 segments x 0.75m = 3.0m total reach).
        let seg_len = 0.75_f32;
        let joints: Vec<Joint3d> = (0..5u32)
            .map(|i| {
                let y_off = if i == 0 { 0.0 } else { seg_len };
                let world_y = f32::from(u16::try_from(i).unwrap_or(0)) * seg_len;
                Joint3d {
                    name: format!("seg_{i}"),
                    parent: i.checked_sub(1),
                    rest_local: JointTransform3d {
                        translation: [0.0, y_off, 0.0],
                        ..JointTransform3d::default()
                    },
                    inverse_bind_matrix: Mat4::from_translation(Vec3::new(0.0, -world_y, 0.0))
                        .to_cols_array_2d(),
                }
            })
            .collect();
        let skel = Skeleton3d { joints };

        // Reachable target off to (+1.5, +1.8, +0.6) with +Z pole hint.
        let mut pose = skel.rest_pose();
        let target = [1.5, 1.8, 0.6];
        let res = solve_fabrik_ik(
            &skel,
            &mut pose,
            &FabrikIk3d {
                chain_joints: vec![0, 1, 2, 3, 4],
                target_model_space: target,
                pole_model_space: Some([0.0, 1.5, 3.0]),
                max_iterations: 24,
                tolerance: 1e-3,
                weight: 1.0,
            },
        );
        assert!(res.solved);
        assert!(
            res.residual_error < 5e-3,
            "5-joint FABRIK must converge within 5mm, got err={} iters={} pos={:?}",
            res.residual_error,
            res.iterations_used,
            res.end_position_model
        );
        let worlds = skel.evaluate_world_matrices(&pose);
        let mid_pos = worlds[2].transform_point3(Vec3::ZERO);
        assert!(
            mid_pos.z > 0.25,
            "pole must bias mid-chain toward +Z, got {mid_pos:?}"
        );

        // Out-of-reach target (6m along +X > 3m reach) extends cleanly to ~3.0m with zero NaN.
        let mut far_pose = skel.rest_pose();
        let far_res = solve_fabrik_ik(
            &skel,
            &mut far_pose,
            &FabrikIk3d {
                chain_joints: vec![0, 1, 2, 3, 4],
                target_model_space: [6.0, 0.0, 0.0],
                pole_model_space: None,
                max_iterations: 16,
                tolerance: 1e-3,
                weight: 1.0,
            },
        );
        assert!(far_res.solved);
        assert!((far_res.end_position_model[0] - 3.0).abs() < 0.01);
        assert!(far_res.residual_error.is_finite());
    }
}
