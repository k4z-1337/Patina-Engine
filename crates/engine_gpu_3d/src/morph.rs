//! Deterministic 3D morph targets (blend shapes) and fixed-tick weight animation clips.
//!
//! Morph targets apply weighted position, normal, and tangent deltas over a base [`MeshData3d`]
//! while preserving UVs, tangent handedness (`w`), skeletal skin weights, and triangle indices so
//! blend shapes compose cleanly with GPU linear-blend skinning, tangent-space normal maps,
//! directional shadows, SSAO, SSR, and cel ink outlines.
//!
//! Updated vertex buffers can be streamed straight to the GPU without reallocating buffers via
//! [`crate::Renderer3d::update_mesh_vertices`].

use serde::{Deserialize, Serialize};

use crate::geometry::{MeshData3d, Vertex3d};

/// Hardened policy cap on morph targets per primitive/mesh (enforced by both [`MorphMesh3d`] and
/// the `.glb` importer/encoder).
pub const MAX_MORPH_TARGETS_3D: u32 = 64;

/// One additive morph target (blend shape) storing per-vertex deltas relative to a base mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphTarget3d {
    /// Human-readable morph target name (e.g. `"smile"`, `"blink_left"`, `"inflate"`).
    pub name: String,
    /// Per-vertex local position deltas (`dx, dy, dz`); empty means zero position delta.
    pub position_deltas: Vec<[f32; 3]>,
    /// Optional per-vertex local normal deltas (`dnx, dny, dnz`); empty means zero normal delta.
    pub normal_deltas: Vec<[f32; 3]>,
    /// Optional per-vertex local tangent XYZ deltas (`dtx, dty, dtz`); handedness `w` is preserved.
    pub tangent_deltas: Vec<[f32; 3]>,
}

impl MorphTarget3d {
    /// Builds a position-only morph target with zero normal and tangent deltas.
    #[must_use]
    pub fn from_positions(name: impl Into<String>, position_deltas: Vec<[f32; 3]>) -> Self {
        Self {
            name: name.into(),
            position_deltas,
            normal_deltas: Vec::new(),
            tangent_deltas: Vec::new(),
        }
    }

    /// Computes an exact position + normal + tangent delta target from a topology-matched
    /// `(base, deformed)` mesh pair.
    ///
    /// Returns `None` if `base.vertices.len() != deformed.vertices.len()`.
    #[must_use]
    pub fn from_mesh_delta(
        name: impl Into<String>,
        base: &MeshData3d,
        deformed: &MeshData3d,
    ) -> Option<Self> {
        if base.vertices.len() != deformed.vertices.len() {
            return None;
        }
        let mut position_deltas = Vec::with_capacity(base.vertices.len());
        let mut normal_deltas = Vec::with_capacity(base.vertices.len());
        let mut tangent_deltas = Vec::with_capacity(base.vertices.len());
        let diff_f32 = |a: f32, b: f32| -> f32 {
            if !a.is_finite() || !b.is_finite() {
                0.0
            } else {
                #[allow(clippy::cast_possible_truncation)]
                {
                    (f64::from(a) - f64::from(b)).clamp(f64::from(f32::MIN), f64::from(f32::MAX))
                        as f32
                }
            }
        };
        for (b, d) in base.vertices.iter().zip(deformed.vertices.iter()) {
            position_deltas.push([
                diff_f32(d.position[0], b.position[0]),
                diff_f32(d.position[1], b.position[1]),
                diff_f32(d.position[2], b.position[2]),
            ]);
            normal_deltas.push([
                diff_f32(d.normal[0], b.normal[0]),
                diff_f32(d.normal[1], b.normal[1]),
                diff_f32(d.normal[2], b.normal[2]),
            ]);
            tangent_deltas.push([
                diff_f32(d.tangent[0], b.tangent[0]),
                diff_f32(d.tangent[1], b.tangent[1]),
                diff_f32(d.tangent[2], b.tangent[2]),
            ]);
        }
        Some(Self {
            name: name.into(),
            position_deltas,
            normal_deltas,
            tangent_deltas,
        })
    }
}

/// Base 3D mesh paired with additive [`MorphTarget3d`] blend shapes and default glTF weights.
#[derive(Debug, Clone, PartialEq)]
pub struct MorphMesh3d {
    /// Undeformed rest-pose mesh geometry.
    pub base_mesh: MeshData3d,
    /// Ordered additive morph targets (capped at [`MAX_MORPH_TARGETS_3D`]).
    pub targets: Vec<MorphTarget3d>,
    /// Default target weights authored in glTF `mesh.weights` (empty = all `0.0`).
    pub default_weights: Vec<f32>,
}

impl MorphMesh3d {
    /// Creates a [`MorphMesh3d`] with all default weights initialized to `0.0`.
    #[must_use]
    pub fn new(base_mesh: MeshData3d, targets: Vec<MorphTarget3d>) -> Self {
        let count = targets
            .len()
            .min(usize::try_from(MAX_MORPH_TARGETS_3D).unwrap_or(64));
        let mut trimmed = targets;
        trimmed.truncate(count);
        Self {
            base_mesh,
            targets: trimmed,
            default_weights: vec![0.0; count],
        }
    }

    /// Number of blend shape targets attached to this mesh.
    #[must_use]
    pub fn target_count(&self) -> u32 {
        u32::try_from(self.targets.len()).unwrap_or(u32::MAX)
    }

    /// Finds the zero-based target index matching `name`.
    #[must_use]
    pub fn target_index(&self, name: &str) -> Option<u32> {
        self.targets
            .iter()
            .position(|t| t.name == name)
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Evaluates weighted morph targets into a reusable vertex buffer (`out_vertices`) with zero
    /// per-frame heap allocation once `out_vertices` has sufficient capacity.
    ///
    /// Preserves UVs, tangent handedness `w`, and skeletal skin weights, and Gram-Schmidt
    /// re-orthogonalizes morphed normals and tangents.
    pub fn evaluate_into(&self, weights: &[f32], out_vertices: &mut Vec<Vertex3d>) {
        out_vertices.clear();
        out_vertices.extend_from_slice(&self.base_mesh.vertices);

        let max_targets = usize::try_from(MAX_MORPH_TARGETS_3D).unwrap_or(64);
        let active_targets: Vec<(usize, f64)> = self
            .targets
            .iter()
            .take(max_targets)
            .enumerate()
            .filter_map(|(k, _)| {
                let w = weights.get(k).copied().unwrap_or(0.0);
                (w.is_finite() && w.abs() > 1e-7).then_some((k, f64::from(w)))
            })
            .collect();

        if active_targets.is_empty() {
            return;
        }

        let any_normal_or_tangent_delta = active_targets.iter().any(|&(k, _)| {
            let t = &self.targets[k];
            !t.normal_deltas.is_empty() || !t.tangent_deltas.is_empty()
        });
        let round_f32 = |base: f32, acc_d: f64| -> f32 {
            if !base.is_finite() {
                return base;
            }
            let sum = f64::from(base) + acc_d;
            #[allow(clippy::cast_possible_truncation)]
            let f = sum.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
            if f.is_finite() { f } else { base }
        };
        for (vi, v) in out_vertices.iter_mut().enumerate() {
            let mut dp_acc = [0.0_f64; 3];
            let mut dn_acc = [0.0_f64; 3];
            let mut dt_acc = [0.0_f64; 3];
            for &(k, wd) in &active_targets {
                let target = &self.targets[k];
                if let Some(dp) = target.position_deltas.get(vi) {
                    for c in 0..3 {
                        if dp[c].is_finite() {
                            dp_acc[c] += f64::from(dp[c]) * wd;
                        }
                    }
                }
                if let Some(dn) = target.normal_deltas.get(vi) {
                    for c in 0..3 {
                        if dn[c].is_finite() {
                            dn_acc[c] += f64::from(dn[c]) * wd;
                        }
                    }
                }
                if let Some(dt) = target.tangent_deltas.get(vi) {
                    for c in 0..3 {
                        if dt[c].is_finite() {
                            dt_acc[c] += f64::from(dt[c]) * wd;
                        }
                    }
                }
            }
            for c in 0..3 {
                v.position[c] = round_f32(v.position[c], dp_acc[c]);
                v.normal[c] = round_f32(v.normal[c], dn_acc[c]);
                v.tangent[c] = round_f32(v.tangent[c], dt_acc[c]);
            }
        }

        if any_normal_or_tangent_delta {
            let norm_f64 = |v: [f32; 3], fallback: glam::DVec3| -> glam::DVec3 {
                if !v.iter().all(|c| c.is_finite()) {
                    return fallback;
                }
                let dv = glam::DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
                let max_abs = dv.abs().max_element();
                if !max_abs.is_finite() || max_abs <= 1e-30 {
                    return fallback;
                }
                let scaled = dv / max_abs;
                let len = scaled.length();
                if len.is_finite() && len > 0.0 {
                    scaled / len
                } else {
                    fallback
                }
            };
            for (v, base) in out_vertices.iter_mut().zip(self.base_mesh.vertices.iter()) {
                let base_n = norm_f64(base.normal, glam::DVec3::Y);
                let n_d = norm_f64(v.normal, base_n);
                let raw_t_d = if v.tangent[0].is_finite()
                    && v.tangent[1].is_finite()
                    && v.tangent[2].is_finite()
                {
                    glam::DVec3::new(
                        f64::from(v.tangent[0]),
                        f64::from(v.tangent[1]),
                        f64::from(v.tangent[2]),
                    )
                } else {
                    glam::DVec3::ZERO
                };
                let proj_t = raw_t_d - n_d * n_d.dot(raw_t_d);
                let proj_len = proj_t.length();
                let ortho_d = if proj_len.is_finite() && proj_len > 1e-9 {
                    proj_t / proj_len
                } else {
                    let helper = if n_d.y.abs() < 0.99 {
                        glam::DVec3::Y
                    } else {
                        glam::DVec3::X
                    };
                    let c = helper.cross(n_d);
                    let cl = c.length();
                    if cl > 1e-12 { c / cl } else { glam::DVec3::X }
                };
                let n = n_d.as_vec3();
                let ortho_t = ortho_d.as_vec3();
                let sign = if base.tangent[3].is_finite() && base.tangent[3] < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                v.normal = n.to_array();
                v.tangent = [ortho_t.x, ortho_t.y, ortho_t.z, sign];
            }
        }
    }

    /// Evaluates weighted morph targets and returns a complete [`MeshData3d`] sharing base indices.
    #[must_use]
    pub fn evaluate(&self, weights: &[f32]) -> MeshData3d {
        let mut vertices = Vec::with_capacity(self.base_mesh.vertices.len());
        self.evaluate_into(weights, &mut vertices);
        MeshData3d {
            vertices,
            indices: self.base_mesh.indices.clone(),
        }
    }

    /// Evaluates using [`Self::default_weights`].
    #[must_use]
    pub fn evaluate_default(&self) -> MeshData3d {
        self.evaluate(&self.default_weights)
    }

    /// Pointer-width-independent 64-bit FNV-1a digest of the evaluated morphed vertex & index stream.
    #[must_use]
    pub fn state_digest_u64(&self, weights: &[f32]) -> u64 {
        let mut vertices = Vec::with_capacity(self.base_mesh.vertices.len());
        self.evaluate_into(weights, &mut vertices);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let count_u64 = u64::try_from(vertices.len()).unwrap_or(0);
        mix(&mut h, &count_u64.to_le_bytes());
        for v in &vertices {
            for f in [
                v.position[0],
                v.position[1],
                v.position[2],
                v.normal[0],
                v.normal[1],
                v.normal[2],
                v.uv[0],
                v.uv[1],
                v.tangent[0],
                v.tangent[1],
                v.tangent[2],
                v.tangent[3],
            ] {
                // Canonicalize -0.0 and NaN payloads for deterministic cross-target digests.
                let bits = if f.is_nan() {
                    0x7fc0_0000_u32
                } else if f == 0.0 {
                    0_u32
                } else {
                    f.to_bits()
                };
                mix(&mut h, &bits.to_le_bytes());
            }
            mix(&mut h, &v.joints_packed.to_le_bytes());
            mix(&mut h, &v.weights);
        }
        let idx_len = u64::try_from(self.base_mesh.indices.len()).unwrap_or(0);
        mix(&mut h, &idx_len.to_le_bytes());
        for &idx in &self.base_mesh.indices {
            mix(&mut h, &idx.to_le_bytes());
        }
        h
    }
}

/// One morph-weight keyframe in a [`MorphClip3d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphWeightKeyframe3d {
    /// Timestamp in seconds (`>= 0.0`).
    pub time_s: f32,
    /// Target weight values at this keyframe.
    pub weights: Vec<f32>,
}

/// Deterministic linear-interpolated morph-target weight animation clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphClip3d {
    /// Clip debug name.
    pub name: String,
    /// Total duration in seconds (`> 0.0`).
    pub duration_s: f32,
    /// Number of morph targets driven by this clip.
    pub target_count: u32,
    /// Keyframes ordered by ascending `time_s`.
    pub keyframes: Vec<MorphWeightKeyframe3d>,
}

impl MorphClip3d {
    /// Samples linearly interpolated morph target weights at `time_s` (seconds).
    #[must_use]
    pub fn sample_weights(&self, time_s: f32, looping: bool) -> Vec<f32> {
        self.sample_weights_f64(f64::from(time_s), looping)
    }

    fn sample_weights_f64(&self, time_s: f64, looping: bool) -> Vec<f32> {
        let count = usize::try_from(self.target_count.min(MAX_MORPH_TARGETS_3D)).unwrap_or(0);
        if count == 0 || self.keyframes.is_empty() {
            return vec![0.0; count];
        }
        let mut sorted_kfs: Vec<&MorphWeightKeyframe3d> = self
            .keyframes
            .iter()
            .filter(|kf| kf.time_s.is_finite())
            .collect();
        if sorted_kfs.is_empty() {
            return vec![0.0; count];
        }
        sorted_kfs.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));

        let clean_w = |w: f32| if w.is_finite() { w } else { 0.0 };
        let max_kf_time = sorted_kfs
            .last()
            .map_or(0.0_f64, |kf| f64::from(kf.time_s.max(0.0)));
        let duration = if self.duration_s.is_finite() {
            f64::from(self.duration_s.max(0.0))
        } else {
            max_kf_time
        };
        let t = if !time_s.is_finite() {
            0.0
        } else if looping && duration > 1e-6 {
            let r = time_s.rem_euclid(duration);
            if r.is_finite() { r } else { 0.0 }
        } else if duration > 0.0 {
            time_s.clamp(0.0, duration)
        } else {
            0.0
        };
        if sorted_kfs.len() == 1 || t <= f64::from(sorted_kfs[0].time_s) {
            return (0..count)
                .map(|i| clean_w(sorted_kfs[0].weights.get(i).copied().unwrap_or(0.0)))
                .collect();
        }
        let last = sorted_kfs[sorted_kfs.len() - 1];
        if t >= f64::from(last.time_s) {
            return (0..count)
                .map(|i| clean_w(last.weights.get(i).copied().unwrap_or(0.0)))
                .collect();
        }
        let mut idx = 0usize;
        for w in sorted_kfs.windows(2) {
            if t >= f64::from(w[0].time_s) && t <= f64::from(w[1].time_s) {
                break;
            }
            idx += 1;
        }
        let k0 = sorted_kfs[idx.min(sorted_kfs.len() - 1)];
        let k1 = sorted_kfs[(idx + 1).min(sorted_kfs.len() - 1)];
        let t0 = f64::from(k0.time_s);
        let t1 = f64::from(k1.time_s);
        let span = (t1 - t0).max(1e-6);
        let raw_alpha = (t - t0) / span;
        let alpha = if raw_alpha.is_finite() {
            raw_alpha.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (0..count)
            .map(|i| {
                let a = f64::from(clean_w(k0.weights.get(i).copied().unwrap_or(0.0)));
                let b = f64::from(clean_w(k1.weights.get(i).copied().unwrap_or(0.0)));
                let v = (1.0 - alpha) * a + alpha * b;
                if v.is_finite() {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        clean_w(v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32)
                    }
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Samples morph target weights deterministically at a fixed simulation `tick` (`u64`).
    #[must_use]
    pub fn sample_at_tick(&self, tick: u64, tick_rate_hz: u32, looping: bool) -> Vec<f32> {
        let hz = u64::from(tick_rate_hz.max(1));
        let whole_ticks = tick / hz;
        let rem_ticks = tick % hz;
        #[allow(clippy::cast_precision_loss)]
        let sub_s = (rem_ticks as f64) / (hz as f64);
        let eff_dur = if self.duration_s.is_finite() {
            f64::from(self.duration_s.max(0.0))
        } else {
            self.keyframes
                .iter()
                .filter(|kf| kf.time_s.is_finite())
                .fold(0.0_f64, |acc, kf| acc.max(f64::from(kf.time_s.max(0.0))))
        };
        let time_f64 = if looping && eff_dur > 1e-6 {
            let mut rem_s = 0.0_f64;
            for shift in [48_u32, 32, 16, 0] {
                let chunk = f64::from(u16::try_from((whole_ticks >> shift) & 0xFFFF).unwrap_or(0));
                rem_s = (rem_s * 65_536.0 + chunk).rem_euclid(eff_dur);
            }
            (rem_s + sub_s).rem_euclid(eff_dur)
        } else {
            #[allow(clippy::cast_precision_loss)]
            let raw = (whole_ticks as f64) + sub_s;
            raw
        };
        self.sample_weights_f64(time_f64, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::generate_box;
    use glam::Vec3;

    #[test]
    fn morph_mesh_blends_positions_reorthogonalizes_tbn_and_preserves_skin_and_uvs() {
        let mut base = generate_box([0.5, 0.5, 0.5]);
        // Tag vertices with synthetic skin weights so we verify skinning attributes stay untouched.
        for (i, v) in base.vertices.iter_mut().enumerate() {
            v.joints_packed = u32::try_from(i % 4).unwrap_or(0);
            v.weights = [200, 55, 0, 0];
        }

        let mut stretched = base.clone();
        for v in &mut stretched.vertices {
            if v.position[1] > 0.0 {
                v.position[1] += 1.2;
                v.position[0] *= 1.4;
                v.normal = Vec3::new(v.normal[0] + 0.3, v.normal[1] + 0.6, v.normal[2])
                    .normalize()
                    .to_array();
            }
        }
        let target = MorphTarget3d::from_mesh_delta("stretch_top", &base, &stretched)
            .expect("matching topology");
        let morph = MorphMesh3d::new(base.clone(), vec![target]);
        assert_eq!(morph.target_count(), 1);
        assert_eq!(morph.target_index("stretch_top"), Some(0));

        // Zero weight is bit-identical to rest pose.
        let rest = morph.evaluate(&[0.0]);
        assert_eq!(rest, base);

        // Half weight interpolates top vertices halfway and preserves orthonormal TBN + skin weights.
        let half = morph.evaluate(&[0.5]);
        for (hv, bv) in half.vertices.iter().zip(base.vertices.iter()) {
            if bv.position[1] > 0.0 {
                assert!((hv.position[1] - (bv.position[1] + 0.6)).abs() < 1e-5);
            } else {
                assert_eq!(hv.position, bv.position);
            }
            assert_eq!(hv.uv, bv.uv);
            assert_eq!(hv.joints_packed, bv.joints_packed);
            assert_eq!(hv.weights, bv.weights);
            assert_eq!(hv.tangent[3], bv.tangent[3]);
            let n = Vec3::from_array(hv.normal);
            let t = Vec3::new(hv.tangent[0], hv.tangent[1], hv.tangent[2]);
            assert!((n.length() - 1.0).abs() < 1e-4);
            assert!((t.length() - 1.0).abs() < 1e-4);
            assert!(n.dot(t).abs() < 1e-4);
        }

        // Fixed-tick clip sampling + deterministic digest.
        let clip = MorphClip3d {
            name: "breathe".to_owned(),
            duration_s: 2.0,
            target_count: 1,
            keyframes: vec![
                MorphWeightKeyframe3d {
                    time_s: 0.0,
                    weights: vec![0.0],
                },
                MorphWeightKeyframe3d {
                    time_s: 1.0,
                    weights: vec![1.0],
                },
                MorphWeightKeyframe3d {
                    time_s: 2.0,
                    weights: vec![0.0],
                },
            ],
        };
        let w_mid = clip.sample_at_tick(30, 60, true);
        assert!((w_mid[0] - 0.5).abs() < 1e-5);
        assert_eq!(
            morph.state_digest_u64(&[0.5]),
            morph.state_digest_u64(&w_mid)
        );
        assert_ne!(
            morph.state_digest_u64(&[0.0]),
            morph.state_digest_u64(&[0.5])
        );
    }
}
