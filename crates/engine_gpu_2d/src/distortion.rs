//! Screen-space 2D refraction, shockwave rings, rising heat-haze, gravitational vortex swirls,
//! and concentric force-field ripple waves.
//!
//! Renders up to [`MAX_DISTORTIONS_2D`] instanced distortion volumes in **1 draw call** right
//! after dynamic 2D lighting and planar 2D water (and before 2D bloom/post-FX and `Layer2d::UI`,
//! keeping HUD elements crisp and undistorted).
//!
//! - **Zero overhead when unused:** lazy `Distortion2dResources` allocates zero textures, buffers,
//!   or pipelines until at least one [`Distortion2d`] is submitted.
//! - **Cross-tier portable:** [`DISTORTION_2D_WGSL`] validates as `ShaderTier::WebGl2Compat`
//!   (GLSL ES 3.00 clean, 4 instance attributes, 5 inter-stage varyings, trig-free deterministic
//!   noise hash, uniform `textureSampleLevel`), producing bit-identical refraction across Mesa
//!   Vulkan, Mesa GL, Chromium WebGPU, and Chromium WebGL2.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Maximum instanced 2D screen-space distortion lenses drawn per frame.
pub const MAX_DISTORTIONS_2D: u32 = 64;

/// Geometric refraction profile of a [`Distortion2d`] lens.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum DistortionShape2d {
    /// Expanding circular blast / sword-slam shockwave ring with optional chromatic split & glow rim.
    #[default]
    ShockwaveRing = 0,
    /// Rising animated trig-free value-noise heat shimmer (torches, campfires, lava, engines).
    HeatHaze = 1,
    /// Tangential rotational vortex / portal lens twisting pixels smoothly around the center.
    VortexSwirl = 2,
    /// Concentric animated radial sine-ripple waves (force fields, sonar pulses, portals).
    RippleWave = 3,
}

impl DistortionShape2d {
    #[must_use]
    const fn as_f32(self) -> f32 {
        match self {
            Self::ShockwaveRing => 0.0,
            Self::HeatHaze => 1.0,
            Self::VortexSwirl => 2.0,
            Self::RippleWave => 3.0,
        }
    }
}

/// World-space 2D screen-space distortion / refraction volume.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Distortion2d {
    /// World-space center `(x, y)` in logical scene pixels.
    pub center_px: [f32; 2],
    /// World-space half-extents `(half_w, half_h)` in logical scene pixels (quad covers `2 * half_size`).
    pub half_size_px: [f32; 2],
    /// Refraction pattern shape.
    pub shape: DistortionShape2d,
    /// Peak UV displacement amplitude in logical scene pixels (`0.0` = no warp).
    pub strength_px: f32,
    /// Extra RGB chromatic-aberration fringe offset in pixels along the displacement vector (`0.0` = off).
    pub chromatic_aberration_px: f32,
    /// Normalized ring radius in `[0.0, 1.0]` for [`DistortionShape2d::ShockwaveRing`].
    pub ring_radius: f32,
    /// Normalized ring half-width in `(0.0, 1.0]` for [`DistortionShape2d::ShockwaveRing`].
    pub ring_thickness: f32,
    /// Pattern spatial frequency (noise cells for `HeatHaze`, radians twist for `VortexSwirl`, wave cycles for `RippleWave`).
    pub frequency: f32,
    /// Animation speed multiplier for time-varying patterns.
    pub speed: f32,
    /// Deterministic animation clock in seconds.
    pub time_secs: f32,
    /// Optional luminous energy rim tint `(r, g, b)` blended along peak distortion regions.
    pub rim_tint: [f32; 3],
    /// Strength of `rim_tint` overlay (`0.0` = pure transparent refraction).
    pub rim_strength: f32,
}

impl Default for Distortion2d {
    fn default() -> Self {
        Self::shockwave_ring([0.0, 0.0], 48.0, 0.55, 10.0)
    }
}

#[inline]
fn sanitize_distortion_f32(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
fn sanitize_distortion_coord(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

impl Distortion2d {
    /// Creates an expanding circular shockwave ring centered at `center_px` with outer radius `radius_px`.
    ///
    /// `progress_0_to_1` controls the normalized ring radius (`0.1..=0.9`); `strength_px` controls
    /// peak radial refraction in scene pixels.
    #[must_use]
    pub fn shockwave_ring(
        center_px: [f32; 2],
        radius_px: f32,
        progress_0_to_1: f32,
        strength_px: f32,
    ) -> Self {
        let r = sanitize_distortion_f32(radius_px, 1.0, 1.0e6, 16.0);
        Self {
            center_px: center_px.map(sanitize_distortion_coord),
            half_size_px: [r, r],
            shape: DistortionShape2d::ShockwaveRing,
            strength_px: sanitize_distortion_f32(strength_px, -512.0, 512.0, 0.0),
            chromatic_aberration_px: 2.5,
            ring_radius: sanitize_distortion_f32(progress_0_to_1, 0.05, 0.92, 0.5),
            ring_thickness: 0.22,
            frequency: 1.0,
            speed: 1.0,
            time_secs: 0.0,
            rim_tint: [0.85, 0.96, 1.0],
            rim_strength: 0.22,
        }
    }

    /// Creates a rising animated heat-haze shimmer volume (e.g., over torches, campfires, or lava).
    #[must_use]
    pub fn heat_haze(
        center_px: [f32; 2],
        half_size_px: [f32; 2],
        strength_px: f32,
        time_secs: f32,
    ) -> Self {
        Self {
            center_px: center_px.map(sanitize_distortion_coord),
            half_size_px: [
                sanitize_distortion_f32(half_size_px[0], 1.0, 1.0e6, 16.0),
                sanitize_distortion_f32(half_size_px[1], 1.0, 1.0e6, 16.0),
            ],
            shape: DistortionShape2d::HeatHaze,
            strength_px: sanitize_distortion_f32(strength_px, -512.0, 512.0, 0.0),
            chromatic_aberration_px: 0.0,
            ring_radius: 0.5,
            ring_thickness: 0.5,
            frequency: 6.5,
            speed: 2.2,
            time_secs: sanitize_distortion_coord(time_secs),
            rim_tint: [1.0, 0.62, 0.20],
            rim_strength: 0.0,
        }
    }

    /// Creates a tangential rotational vortex / magic portal lens centered at `center_px`.
    #[must_use]
    pub fn vortex_swirl(
        center_px: [f32; 2],
        radius_px: f32,
        strength_px: f32,
        time_secs: f32,
    ) -> Self {
        let r = sanitize_distortion_f32(radius_px, 1.0, 1.0e6, 16.0);
        Self {
            center_px: center_px.map(sanitize_distortion_coord),
            half_size_px: [r, r],
            shape: DistortionShape2d::VortexSwirl,
            strength_px: sanitize_distortion_f32(strength_px, -512.0, 512.0, 0.0),
            chromatic_aberration_px: 1.8,
            ring_radius: 0.45,
            ring_thickness: 0.45,
            frequency: 2.4,
            speed: 1.6,
            time_secs: sanitize_distortion_coord(time_secs),
            rim_tint: [0.65, 0.40, 1.0],
            rim_strength: 0.16,
        }
    }

    /// Creates concentric expanding radial ripple waves (sonar, force field, spell impact).
    #[must_use]
    pub fn ripple_wave(
        center_px: [f32; 2],
        radius_px: f32,
        strength_px: f32,
        time_secs: f32,
    ) -> Self {
        let r = sanitize_distortion_f32(radius_px, 1.0, 1.0e6, 16.0);
        Self {
            center_px: center_px.map(sanitize_distortion_coord),
            half_size_px: [r, r],
            shape: DistortionShape2d::RippleWave,
            strength_px: sanitize_distortion_f32(strength_px, -512.0, 512.0, 0.0),
            chromatic_aberration_px: 1.0,
            ring_radius: 0.5,
            ring_thickness: 0.5,
            frequency: 18.0,
            speed: 5.0,
            time_secs: sanitize_distortion_coord(time_secs),
            rim_tint: [0.50, 0.90, 1.0],
            rim_strength: 0.08,
        }
    }

    /// Packs this distortion lens into its 64-byte instanced GPU record.
    #[must_use]
    pub fn to_gpu(&self) -> GpuDistortion2d {
        let fin = |v: f32, default: f32| {
            let c = if v.is_finite() { v } else { default };
            if c == 0.0 { 0.0 } else { c }
        };
        let clamp_fin = |v: f32, default: f32, lo: f32, hi: f32| {
            let c = fin(v, default).clamp(lo, hi);
            if c == 0.0 { 0.0 } else { c }
        };
        let t64 = f64::from(fin(self.time_secs, 0.0)).rem_euclid(3600.0);
        #[allow(clippy::cast_possible_truncation)]
        let mut t = if t64.is_finite() && (0.0..3600.0).contains(&t64) {
            t64 as f32
        } else {
            0.0
        };
        if !(0.0..3600.0).contains(&t) || t == 0.0 {
            t = 0.0;
        }
        GpuDistortion2d {
            rect: [
                fin(self.center_px[0], 0.0),
                fin(self.center_px[1], 0.0),
                clamp_fin(self.half_size_px[0], 16.0, 1.0, 1.0e6),
                clamp_fin(self.half_size_px[1], 16.0, 1.0, 1.0e6),
            ],
            params0: [
                self.shape.as_f32(),
                clamp_fin(self.strength_px, 0.0, -512.0, 512.0),
                clamp_fin(self.chromatic_aberration_px, 0.0, 0.0, 128.0),
                t,
            ],
            params1: [
                clamp_fin(self.ring_radius, 0.5, 0.01, 0.98),
                clamp_fin(self.ring_thickness, 0.2, 0.02, 1.0),
                clamp_fin(self.frequency, 8.0, 0.1, 1024.0),
                clamp_fin(self.speed, 0.0, -256.0, 256.0),
            ],
            tint_rim: [
                clamp_fin(self.rim_tint[0], 0.0, 0.0, 16.0),
                clamp_fin(self.rim_tint[1], 0.0, 0.0, 16.0),
                clamp_fin(self.rim_tint[2], 0.0, 0.0, 16.0),
                clamp_fin(self.rim_strength, 0.0, 0.0, 1.0),
            ],
        }
    }

    /// Evaluates the CPU mirror of radial envelope mask in `[0.0, 1.0]` at normalized local
    /// coordinates `local_xy` in `[-1.0, 1.0]^2` (useful for tests & hit-bounds queries).
    #[must_use]
    pub fn evaluate_mask_local(&self, local_xy: [f32; 2]) -> f32 {
        if !local_xy[0].is_finite() || !local_xy[1].is_finite() {
            return 0.0;
        }
        let dist = (local_xy[0] * local_xy[0] + local_xy[1] * local_xy[1]).sqrt();
        if !dist.is_finite() || dist >= 1.0 {
            return 0.0;
        }
        match self.shape {
            DistortionShape2d::ShockwaveRing => {
                let rad = if self.ring_radius.is_finite() {
                    self.ring_radius.clamp(0.01, 0.98)
                } else {
                    0.5
                };
                let thick = if self.ring_thickness.is_finite() {
                    self.ring_thickness.clamp(0.02, 1.0)
                } else {
                    0.2
                };
                let d_ring = (dist - rad).abs();
                let ring = 1.0 - smoothstep(0.0, thick, d_ring);
                let edge_fade = 1.0 - smoothstep(0.84, 1.0, dist);
                (ring * edge_fade).clamp(0.0, 1.0)
            }
            DistortionShape2d::HeatHaze
            | DistortionShape2d::VortexSwirl
            | DistortionShape2d::RippleWave => (1.0 - smoothstep(0.75, 1.0, dist)).clamp(0.0, 1.0),
        }
    }

    /// Deterministic cross-width `u64` FNV-1a state digest over all authored fields.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_bytes = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let mix_f32 = |state: &mut u64, v: f32| {
            let bits = if v == 0.0 {
                0_u32
            } else if v.is_nan() {
                0x7fc0_0000_u32
            } else {
                v.to_bits()
            };
            mix_bytes(state, &bits.to_le_bytes());
        };
        let shape_tag: u8 = match self.shape {
            DistortionShape2d::ShockwaveRing => 0,
            DistortionShape2d::HeatHaze => 1,
            DistortionShape2d::VortexSwirl => 2,
            DistortionShape2d::RippleWave => 3,
        };
        mix_bytes(&mut h, &[shape_tag]);
        for v in [
            self.center_px[0],
            self.center_px[1],
            self.half_size_px[0],
            self.half_size_px[1],
            self.strength_px,
            self.chromatic_aberration_px,
            self.ring_radius,
            self.ring_thickness,
            self.frequency,
            self.speed,
            self.time_secs,
            self.rim_tint[0],
            self.rim_tint[1],
            self.rim_tint[2],
            self.rim_strength,
        ] {
            mix_f32(&mut h, v);
        }
        h
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Per-instance GPU record for [`DISTORTION_2D_WGSL`] (`64` bytes = `4 × vec4<f32>`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuDistortion2d {
    /// `[center_x, center_y, half_w, half_h]` in world pixels. The renderer uploads the center
    /// relative to the camera origin, subtracted in `f64`.
    pub rect: [f32; 4],
    /// `[shape_id, strength_px, chromatic_aberration_px, time_secs]`.
    pub params0: [f32; 4],
    /// `[ring_radius, ring_thickness, frequency, speed]`.
    pub params1: [f32; 4],
    /// `[rim_r, rim_g, rim_b, rim_strength]`.
    pub tint_rim: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<GpuDistortion2d>() == 64);
};

/// Instanced screen-space 2D distortion / refraction WGSL shader (`ShaderTier::WebGl2Compat`,
/// GLSL ES 3.00 clean, 4 instance attributes, 5 inter-stage varyings, uniform `textureSampleLevel`).
pub const DISTORTION_2D_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(1) @binding(0) var world_tex: texture_2d<f32>;
@group(1) @binding(1) var dist_samp: sampler;

struct InstIn {
    @location(0) rect: vec4<f32>,
    @location(1) params0: vec4<f32>,
    @location(2) params1: vec4<f32>,
    @location(3) tint_rim: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_xy: vec2<f32>,
    @location(1) screen_uv: vec2<f32>,
    @location(2) params0: vec4<f32>,
    @location(3) params1: vec4<f32>,
    @location(4) tint_rim: vec4<f32>,
    @location(5) inv_vp: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let local = corners[vid];
    // `rect.xy` arrives camera-relative (subtracted in f64 on the CPU); see `WATER_2D_WGSL`.
    let rel_px = inst.rect.xy + local * inst.rect.zw;
    let screen_uv = rel_px * camera.origin_inv_size.zw;
    let ndc_x = screen_uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - screen_uv.y * 2.0;

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local_xy = local;
    out.screen_uv = screen_uv;
    out.params0 = inst.params0;
    out.params1 = inst.params1;
    out.tint_rim = inst.tint_rim;
    out.inv_vp = camera.origin_inv_size.zw;
    return out;
}

fn dist_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, vec3<f32>(p3.y, p3.z, p3.x) + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn dist_value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (vec2<f32>(3.0) - f * 2.0);
    let a = dist_hash21(i);
    let b = dist_hash21(i + vec2<f32>(1.0, 0.0));
    let c = dist_hash21(i + vec2<f32>(0.0, 1.0));
    let d = dist_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dist = length(in.local_xy);
    let shape_id = in.params0.x;
    let strength_px = in.params0.y;
    let chroma_px = in.params0.z;
    let time_s = in.params0.w;
    let ring_r = in.params1.x;
    let ring_t = max(in.params1.y, 0.02);
    let freq = max(in.params1.z, 0.1);
    let spd = in.params1.w;

    let radial_dir = in.local_xy / max(dist, 1e-4);
    let edge_fade = 1.0 - smoothstep(0.75, 1.0, dist);

    var offset_px = vec2<f32>(0.0, 0.0);
    var mask = 0.0;
    var rim_energy = 0.0;

    if (shape_id < 0.5) {
        // 0: ShockwaveRing — outward/inward S-wave lens across the expanding ring perimeter.
        let delta = dist - ring_r;
        let d_abs = abs(delta);
        let ring_env = 1.0 - smoothstep(0.0, ring_t, d_abs);
        let ring_fade = 1.0 - smoothstep(0.84, 1.0, dist);
        mask = ring_env * ring_fade;
        let signed_slope = clamp(delta / ring_t, -1.0, 1.0);
        offset_px = radial_dir * (sin(signed_slope * 3.14159265) * strength_px * mask);
        rim_energy = mask * mask;
    } else if (shape_id < 1.5) {
        // 1: HeatHaze — rising trig-free 2-octave value-noise UV shimmer.
        let n_uv = in.local_xy * freq + vec2<f32>(time_s * spd * 0.35, time_s * spd);
        let nx = dist_value_noise(n_uv) * 2.0 - 1.0;
        let ny = dist_value_noise(n_uv + vec2<f32>(17.3, 9.1)) * 2.0 - 1.0;
        mask = edge_fade;
        offset_px = vec2<f32>(nx, ny * 0.65) * (strength_px * mask);
        rim_energy = mask * 0.35;
    } else if (shape_id < 2.5) {
        // 2: VortexSwirl — smooth tangential rotation around the portal center.
        let swirl_env = (1.0 - smoothstep(0.0, 1.0, dist)) * edge_fade;
        let tang = vec2<f32>(-radial_dir.y, radial_dir.x);
        let pulse = 0.85 + 0.15 * sin(dist * freq * 3.14159265 - time_s * spd);
        mask = edge_fade;
        offset_px = tang * (strength_px * swirl_env * pulse);
        rim_energy = smoothstep(0.25, 0.72, dist) * (1.0 - smoothstep(0.72, 0.98, dist));
    } else {
        // 3: RippleWave — concentric animated radial ripples.
        let wave = sin(dist * freq - time_s * spd);
        mask = edge_fade;
        offset_px = radial_dir * (wave * strength_px * mask);
        rim_energy = abs(wave) * mask * 0.5;
    }

    let inv_vp = in.inv_vp;
    let disp_uv = offset_px * inv_vp;
    let chroma_dir = select(radial_dir, normalize(offset_px), length(offset_px) > 1e-4);
    let chroma_uv = chroma_dir * (chroma_px * mask) * inv_vp;

    let uv_r = clamp(in.screen_uv + disp_uv + chroma_uv, vec2<f32>(0.001), vec2<f32>(0.999));
    let uv_g = clamp(in.screen_uv + disp_uv, vec2<f32>(0.001), vec2<f32>(0.999));
    let uv_b = clamp(in.screen_uv + disp_uv - chroma_uv, vec2<f32>(0.001), vec2<f32>(0.999));

    let r = textureSampleLevel(world_tex, dist_samp, uv_r, 0.0).r;
    let g = textureSampleLevel(world_tex, dist_samp, uv_g, 0.0).g;
    let b = textureSampleLevel(world_tex, dist_samp, uv_b, 0.0).b;

    let rim_col = in.tint_rim.xyz * (in.tint_rim.w * rim_energy);
    let final_rgb = clamp(vec3<f32>(r, g, b) + rim_col, vec3<f32>(0.0), vec3<f32>(1.0));
    let alpha = select(0.0, clamp(mask * 3.0, 0.0, 1.0), dist < 1.0 && mask > 0.002);
    return vec4<f32>(final_rgb, alpha);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distortion_builders_masks_and_digest_are_deterministic() {
        let ring = Distortion2d::shockwave_ring([80.0, 45.0], 30.0, 0.5, 10.0);
        assert!(
            ring.evaluate_mask_local([0.5, 0.0]) > 0.9,
            "peak on ring perimeter"
        );
        assert!(
            ring.evaluate_mask_local([0.0, 0.0]) < 0.01,
            "calm inside shockwave eye"
        );
        assert_eq!(
            ring.evaluate_mask_local([1.05, 0.0]),
            0.0,
            "zero outside quad radius"
        );

        let haze = Distortion2d::heat_haze([40.0, 40.0], [18.0, 24.0], 4.0, 1.25);
        assert!(haze.evaluate_mask_local([0.0, 0.0]) > 0.99);
        assert_eq!(haze.evaluate_mask_local([1.0, 0.0]), 0.0);

        let swirl = Distortion2d::vortex_swirl([120.0, 45.0], 26.0, 12.0, 0.5);
        let ripple = Distortion2d::ripple_wave([60.0, 60.0], 28.0, 6.0, 0.5);
        assert_eq!(ring.state_digest_u64(), ring.state_digest_u64());
        assert_ne!(ring.state_digest_u64(), haze.state_digest_u64());
        assert_ne!(swirl.state_digest_u64(), ripple.state_digest_u64());
        assert_eq!(std::mem::size_of::<GpuDistortion2d>(), 64);
    }
}
