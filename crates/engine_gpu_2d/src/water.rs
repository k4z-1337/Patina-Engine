//! Screen-space planar reflective 2D water & animated wave ripples for `engine_gpu_2d`.
//!
//! Renders instanced 2D water bodies (`Water2dRegion`) over the rendered (and optionally
//! dynamically lit) 2D world using a zero-re-render GPU texture snapshot:
//! - **Planar mirror reflection:** mirrors the lit 2D scene above the shoreline (`pos_px[1]`)
//!   vertically downward into the water body, anchored cleanly to the shoreline bank.
//! - **Animated dual-harmonic horizontal ripples:** displaces both the reflection and the
//!   submerged riverbed smoothly as `time_sec` advances (envelope = `0` at the shoreline edge).
//! - **Depth tint, shoreline foam & wave-crest glints:** grades from shallow `tint_rgba` to
//!   `deep_tint_rgb`, draws an animated foam crest along the top bank, and adds subtle
//!   specular water shimmer — 100% `GLSL ES 3.00`, WebGPU, and Vulkan portable.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Maximum reflective 2D water regions batched per frame.
pub const MAX_WATER_REGIONS_2D: u32 = 64;

/// Authored rectangular 2D reflective water body (pond, river, shoreline, puddle).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Water2dRegion {
    /// Top-left shoreline origin in world pixels (`pos_px[1]` is the mirror shoreline axis).
    pub pos_px: [f32; 2],
    /// Width & height of the water body in world pixels.
    pub size_px: [f32; 2],
    /// Shallow water linear RGB + body opacity (`0.0..=1.0`, controls riverbed visibility).
    pub tint_rgba: [f32; 4],
    /// Deep water linear RGB blended smoothly toward the bottom of the water region.
    pub deep_tint_rgb: [f32; 3],
    /// Shoreline foam & shimmer highlight linear RGB (default bright seafoam).
    pub foam_color_rgb: [f32; 3],
    /// Planar mirror reflection blend factor (`0.0..=1.0`, default `0.72`).
    pub reflection_strength: f32,
    /// Vertical reflection stretch factor (`1.0` = 1:1 exact mirror, `< 1.0` = stretched).
    pub reflection_scale_y: f32,
    /// Horizontal ripple wave amplitude in screen pixels (default `2.5`).
    pub wave_amplitude_px: f32,
    /// Vertical wave frequency in radians across the water height (default `22.0`).
    pub wave_frequency: f32,
    /// Wave phase speed in radians per second (default `2.6`).
    pub wave_speed: f32,
    /// Deterministic simulation time in seconds driving ripple animation.
    pub time_sec: f32,
    /// Shoreline foam band thickness in world pixels along the top edge (`0.0` = disabled).
    pub foam_thickness_px: f32,
    /// Subtle animated specular glint intensity (`0.0..=1.0`, default `0.14`).
    pub shimmer_strength: f32,
    /// Horizontal underwater riverbed refraction amplitude in pixels (default `1.2`).
    pub refraction_px: f32,
}

impl Default for Water2dRegion {
    fn default() -> Self {
        Self {
            pos_px: [0.0, 48.0],
            size_px: [160.0, 42.0],
            tint_rgba: [0.08, 0.28, 0.42, 0.65],
            deep_tint_rgb: [0.03, 0.11, 0.22],
            foam_color_rgb: [0.88, 0.96, 1.0],
            reflection_strength: 0.72,
            reflection_scale_y: 1.0,
            wave_amplitude_px: 2.5,
            wave_frequency: 22.0,
            wave_speed: 2.6,
            time_sec: 0.0,
            foam_thickness_px: 2.0,
            shimmer_strength: 0.14,
            refraction_px: 1.2,
        }
    }
}

impl Water2dRegion {
    /// Creates a reflective water body spanning `pos_px..pos_px + size_px` at `time_sec`.
    #[must_use]
    pub fn new(pos_px: [f32; 2], size_px: [f32; 2], time_sec: f32) -> Self {
        Self {
            pos_px,
            size_px,
            time_sec,
            ..Self::default()
        }
    }

    /// Packs this water body into its 96-byte GPU instance record [`GpuWater2d`].
    #[must_use]
    pub fn to_gpu(&self) -> GpuWater2d {
        let fin = |v: f32, default: f32| {
            let c = if v.is_finite() { v } else { default };
            if c == 0.0 { 0.0 } else { c }
        };
        let clamp_fin = |v: f32, default: f32, lo: f32, hi: f32| {
            let c = fin(v, default).clamp(lo, hi);
            if c == 0.0 { 0.0 } else { c }
        };
        let phase_f64 = f64::from(fin(self.time_sec, 0.0)) * f64::from(fin(self.wave_speed, 0.0));
        // Exact common period of `sin(1.0 * phase)`, `sin(1.41 * phase)`, and `sin(1.1 * phase)`
        // in `WATER_2D_WGSL` is `200 * PI`, keeping wave animation smooth across arbitrary uptimes.
        #[allow(clippy::cast_possible_truncation)]
        let phase = if phase_f64.is_finite() {
            fin(
                phase_f64.rem_euclid(200.0 * std::f64::consts::PI) as f32,
                0.0,
            )
        } else {
            0.0
        };
        GpuWater2d {
            pos_size: [
                fin(self.pos_px[0], 0.0),
                fin(self.pos_px[1], 0.0),
                clamp_fin(self.size_px[0], 1.0, 1.0, 1.0e7),
                clamp_fin(self.size_px[1], 1.0, 1.0, 1.0e7),
            ],
            tint_rgba: [
                clamp_fin(self.tint_rgba[0], 0.0, 0.0, 1.0),
                clamp_fin(self.tint_rgba[1], 0.0, 0.0, 1.0),
                clamp_fin(self.tint_rgba[2], 0.0, 0.0, 1.0),
                clamp_fin(self.tint_rgba[3], 0.0, 0.0, 1.0),
            ],
            deep_refl: [
                clamp_fin(self.deep_tint_rgb[0], 0.0, 0.0, 1.0),
                clamp_fin(self.deep_tint_rgb[1], 0.0, 0.0, 1.0),
                clamp_fin(self.deep_tint_rgb[2], 0.0, 0.0, 1.0),
                clamp_fin(self.reflection_strength, 0.0, 0.0, 1.0),
            ],
            foam_thick: [
                clamp_fin(self.foam_color_rgb[0], 0.0, 0.0, 1.0),
                clamp_fin(self.foam_color_rgb[1], 0.0, 0.0, 1.0),
                clamp_fin(self.foam_color_rgb[2], 0.0, 0.0, 1.0),
                clamp_fin(self.foam_thickness_px, 0.0, 0.0, 1024.0),
            ],
            wave_params: [
                clamp_fin(self.wave_amplitude_px, 0.0, 0.0, 1024.0),
                clamp_fin(self.wave_frequency, 0.5, 0.5, 1024.0),
                phase,
                clamp_fin(self.reflection_scale_y, 1.0, 0.1, 4.0),
            ],
            fx_params: [
                clamp_fin(self.shimmer_strength, 0.0, 0.0, 1.0),
                clamp_fin(self.refraction_px, 0.0, 0.0, 1024.0),
                0.0,
                0.0,
            ],
        }
    }

    /// Deterministic pointer-width-independent 64-bit FNV-1a digest of all authored fields of this water region.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix_f32 = |v: f32| {
            let bits = if v.is_nan() {
                0x7fc0_0000
            } else if v == 0.0 {
                0
            } else {
                v.to_bits()
            };
            for b in bits.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for v in [
            self.pos_px[0],
            self.pos_px[1],
            self.size_px[0],
            self.size_px[1],
            self.tint_rgba[0],
            self.tint_rgba[1],
            self.tint_rgba[2],
            self.tint_rgba[3],
            self.deep_tint_rgb[0],
            self.deep_tint_rgb[1],
            self.deep_tint_rgb[2],
            self.foam_color_rgb[0],
            self.foam_color_rgb[1],
            self.foam_color_rgb[2],
            self.reflection_strength,
            self.reflection_scale_y,
            self.wave_amplitude_px,
            self.wave_frequency,
            self.wave_speed,
            self.time_sec,
            self.foam_thickness_px,
            self.shimmer_strength,
            self.refraction_px,
        ] {
            mix_f32(v);
        }
        h
    }
}

/// GPU per-instance 2D reflective water payload (`96` bytes, `VertexStepMode::Instance`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuWater2d {
    /// `[pos_x, pos_y, width_px, height_px]` in world pixels. The renderer uploads `pos` relative
    /// to the camera origin, subtracted in `f64`.
    pub pos_size: [f32; 4],
    /// Shallow water linear RGBA `[r, g, b, opacity]`.
    pub tint_rgba: [f32; 4],
    /// `[deep_r, deep_g, deep_b, reflection_strength]`.
    pub deep_refl: [f32; 4],
    /// `[foam_r, foam_g, foam_b, foam_thickness_px]`.
    pub foam_thick: [f32; 4],
    /// `[wave_amplitude_px, wave_frequency, wave_phase, reflection_scale_y]`.
    pub wave_params: [f32; 4],
    /// `[shimmer_strength, refraction_px, 0.0, 0.0]`.
    pub fx_params: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<GpuWater2d>() == 96);
};

/// Screen-space planar reflective 2D water & wave-ripple WGSL shader (`ShaderTier::WebGl2Compat`,
/// GLSL ES 3.00 clean, 6 instance attributes, 7 inter-stage varyings, uniform `textureSampleLevel`).
pub const WATER_2D_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(1) @binding(0) var world_tex: texture_2d<f32>;
@group(1) @binding(1) var water_samp: sampler;

struct InstIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) tint_rgba: vec4<f32>,
    @location(2) deep_refl: vec4<f32>,
    @location(3) foam_thick: vec4<f32>,
    @location(4) wave_params: vec4<f32>,
    @location(5) fx_params: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) screen_uv: vec2<f32>,
    @location(2) tint_rgba: vec4<f32>,
    @location(3) deep_refl: vec4<f32>,
    @location(4) foam_thick: vec4<f32>,
    @location(5) wave_params: vec4<f32>,
    @location(6) shore_amp: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    // `pos_size.xy` arrives camera-relative (subtracted in f64 on the CPU), so no large world
    // coordinates cancel here. Metal's fast math may reassociate `(a - b) + c`.
    let rel_px = inst.pos_size.xy + corner * inst.pos_size.zw;
    let screen_uv = rel_px * camera.origin_inv_size.zw;
    let ndc_x = screen_uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - screen_uv.y * 2.0;

    let shore_uv_y = inst.pos_size.y * camera.origin_inv_size.w;
    let amp_uv_x = inst.wave_params.x * camera.origin_inv_size.z;
    let refr_uv_x = inst.fx_params.y * camera.origin_inv_size.z;

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local_uv = corner;
    out.screen_uv = screen_uv;
    out.tint_rgba = inst.tint_rgba;
    out.deep_refl = inst.deep_refl;
    out.foam_thick = inst.foam_thick;
    out.wave_params = vec4<f32>(
        inst.pos_size.w,
        inst.wave_params.y,
        inst.wave_params.z,
        inst.wave_params.w,
    );
    out.shore_amp = vec4<f32>(shore_uv_y, amp_uv_x, refr_uv_x, inst.fx_params.x);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let depth_t = clamp(in.local_uv.y, 0.0, 1.0);
    let ripple_env = smoothstep(0.0, 0.16, depth_t);
    let freq = max(in.wave_params.y, 0.5);
    let phase = in.wave_params.z;

    let w1 = sin(depth_t * freq + phase);
    let w2 = sin(depth_t * (freq * 1.87) - phase * 1.41 + in.local_uv.x * 11.0);
    let wave = w1 * 0.68 + w2 * 0.32;

    let dx_refl = wave * in.shore_amp.y * ripple_env;
    let dx_refr = wave * in.shore_amp.z * ripple_env;

    let dy = max(in.screen_uv.y - in.shore_amp.x, 0.0);
    let refl_y_raw = in.shore_amp.x - dy * max(in.wave_params.w, 0.1);
    let refl_in_bounds = smoothstep(-0.02, 0.04, refl_y_raw);

    let refl_uv = vec2<f32>(
        clamp(in.screen_uv.x + dx_refl, 0.001, 0.999),
        clamp(refl_y_raw, 0.001, 0.999),
    );
    let refr_uv = vec2<f32>(
        clamp(in.screen_uv.x + dx_refr, 0.001, 0.999),
        clamp(in.screen_uv.y, 0.001, 0.999),
    );

    // Unconditional textureSampleLevel keeps control flow 100% uniform on WebGPU and WebGL2.
    let bg_col = textureSampleLevel(world_tex, water_samp, refr_uv, 0.0).rgb;
    let refl_col = textureSampleLevel(world_tex, water_samp, refl_uv, 0.0).rgb;

    let water_tint = mix(in.tint_rgba.rgb, in.deep_refl.rgb, depth_t);
    let body_mix = clamp(in.tint_rgba.a * (0.45 + 0.55 * depth_t), 0.0, 1.0);
    let base_water = mix(bg_col, water_tint, body_mix);

    let refl_k = clamp(in.deep_refl.w, 0.0, 1.0) * refl_in_bounds * (1.0 - depth_t * 0.25);
    var rgb = mix(base_water, refl_col, refl_k);

    let glint = pow(max(wave * 0.5 + 0.5, 0.0), 6.0) * max(in.shore_amp.w, 0.0) * ripple_env;
    rgb = min(rgb + in.foam_thick.rgb * glint, vec3<f32>(1.0));

    let foam_w = max(in.foam_thick.w, 0.0);
    if (foam_w > 0.01) {
        let px_from_shore = depth_t * max(in.wave_params.x, 1.0);
        let shore_wobble = 0.72 + 0.28 * sin(in.local_uv.x * 16.0 + phase * 1.1);
        let eff_w = foam_w * shore_wobble;
        let foam_m = 1.0 - smoothstep(eff_w * 0.45, eff_w, px_from_shore);
        rgb = mix(rgb, in.foam_thick.rgb, foam_m * 0.92);
    }

    return vec4<f32>(rgb, 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_region_packs_deterministically_and_clamps_bounds() {
        let mut w = Water2dRegion::new([0.0, 50.0], [160.0, 40.0], 1.25);
        w.reflection_strength = 1.5; // clamped to 1.0
        w.wave_amplitude_px = -2.0; // clamped to 0.0
        let g = w.to_gpu();
        assert_eq!(g.deep_refl[3], 1.0);
        assert_eq!(g.wave_params[0], 0.0);
        assert!((g.wave_params[2] - 1.25 * w.wave_speed).abs() < 1e-5);

        let d1 = w.state_digest_u64();
        assert_eq!(d1, w.state_digest_u64());
        w.time_sec += 0.5;
        assert_ne!(d1, w.state_digest_u64());
    }
}
