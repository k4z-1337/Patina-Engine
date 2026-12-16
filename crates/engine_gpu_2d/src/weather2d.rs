//! Lazy Single-Pass GPU 2D Weather, Parallax Mist & Diagonal Volumetric Light Shafts for
//! [`crate::Renderer2d`].
//!
//! - **Zero overhead when unused:** `Weather2dSettings::default()` has `enabled: false`; no GPU
//!   buffers, shaders, or pipelines are allocated until enabled.
//! - **Zero viewport-sized offscreen textures:** renders directly onto the active world target via
//!   `BlendMode::PremultipliedAlpha` (pure additive volumetric light shafts + smooth alpha-blended
//!   falling rain streaks, drifting snowflakes/spores, and ground mist) BEFORE 2D Post-FX Bloom and
//!   `Layer2d::UI` so golden sunbeams feed bloom while HUD overlays stay 100% crisp on top.
//! - **World-locked camera scrolling:** evaluates every rain streak, snowflake, mist wisp, and sun
//!   shaft in world pixel space so atmospheric layers track camera motion cleanly without
//!   screen-glued swimming across Vulkan, WebGPU, GL, and WebGL2 (`GLSL ES 3.00`). Each layer's
//!   camera phase is wrapped on the CPU in `f64`; the shader adds only camera-relative pixels.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Uniform block for [`WEATHER_2D_WGSL`] (`176` bytes, `Pod`).
///
/// The `cam_*` lanes carry each layer's camera phase, wrapped on the CPU in `f64` by
/// [`Weather2dSettings::to_uniform_at_camera`]. The shader adds only small camera-relative terms to
/// them, so no fast-math reassociation (as on Metal) can cancel a large camera term against a
/// per-pixel term far from the origin.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuWeather2dUniform {
    /// `[time_secs, wind_px_per_sec, rain_intensity (0..1), snow_intensity (0..1)]`.
    pub time_wind_rain_snow: [f32; 4],
    /// `[shaft_intensity (0..1), shaft_dir_x, shaft_dir_y, shaft_frequency]`.
    pub shaft_params: [f32; 4],
    /// `[fog_intensity (0..1), fog_height_fraction (0.05..1), rain_scale, snow_scale]`.
    pub fog_scales: [f32; 4],
    /// Rain streak linear RGB + alpha multiplier.
    pub rain_rgba: [f32; 4],
    /// Snowflake / spore linear RGB + alpha multiplier.
    pub snow_rgba: [f32; 4],
    /// Volumetric light shaft RGB (`.xyz`) + ground mist RGB encoded cleanly via `mist_rgba`?
    /// Wait: keep shafts and mist colors separate — total 112 bytes (`7 x vec4`)!
    pub shaft_rgba: [f32; 4],
    /// Ground mist linear RGB + alpha multiplier.
    pub mist_rgba: [f32; 4],
    /// Mist noise camera phases `[octave0.x, octave0.y, octave1.x, octave1.y]`, each in `[0, 1024)`.
    pub cam_mist: [f32; 4],
    /// Rain cell camera phases `[layer0.skew, layer0.y, layer1.skew, layer1.y]`, each in `[0, 1024)`.
    pub cam_rain: [f32; 4],
    /// Snow cell camera phases `[layer0.x, layer0.y, layer1.x, layer1.y]`, each in `[0, 1024)`.
    pub cam_snow: [f32; 4],
    /// `[shaft projection phase in [0, 1024), snow sway turns in [0, 1), 0, 0]`.
    pub cam_shaft_sway: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<GpuWeather2dUniform>() == 176);
};

/// `v` wrapped into `[0, period)` in `f64`, as the shader's former `wrap1024`/`fract` did in `f32`.
/// A non-finite input gives 0.
fn wrap_phase(v: f64, period: f64) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let w = v.rem_euclid(period);
    // `rem_euclid` can round up to exactly `period` for a tiny negative `v`.
    let w = if w >= period { 0.0 } else { w };
    // Bounded to `[0, period)` with `period <= 1024`, so the narrowing keeps ~2^-14 precision.
    #[allow(clippy::cast_possible_truncation)]
    let w = w as f32;
    w
}

impl GpuWeather2dUniform {
    /// Fills the `cam_*` lanes from the camera's world origin, reading the already-packed rates
    /// (wind, cell sizes, shaft direction and frequency) so CPU and shader agree on every factor.
    fn set_camera_phases(&mut self, camera_origin_world: [f64; 2]) {
        let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
        let cx = fin(camera_origin_world[0]);
        let cy = fin(camera_origin_world[1]);
        let wind = self.time_wind_rain_snow[1];

        self.cam_mist = [
            wrap_phase(cx * f64::from(0.025_f32), 1024.0),
            wrap_phase(cy * f64::from(0.035_f32), 1024.0),
            wrap_phase(cx * f64::from(0.055_f32), 1024.0),
            wrap_phase(cy * f64::from(0.065_f32), 1024.0),
        ];

        // Same `f32` factors as the shader's `eval_rain_layer` calls (speeds 240 and 165).
        let rain_layer = |inv_cell: f32, speed_y: f32| {
            let slant = f64::from(wind / speed_y.max(20.0));
            let inv = f64::from(inv_cell);
            [
                wrap_phase((cx - cy * slant) * inv, 1024.0),
                wrap_phase(cy * inv * f64::from(0.45_f32), 1024.0),
            ]
        };
        let rain_inv = self.fog_scales[2];
        let [r0x, r0y] = rain_layer(rain_inv, 240.0);
        let [r1x, r1y] = rain_layer(rain_inv * 1.45, 165.0);
        self.cam_rain = [r0x, r0y, r1x, r1y];

        let snow_inv = self.fog_scales[3];
        let snow_inv1 = snow_inv * 1.45;
        self.cam_snow = [
            wrap_phase(cx * f64::from(snow_inv), 1024.0),
            wrap_phase(cy * f64::from(snow_inv), 1024.0),
            wrap_phase(cx * f64::from(snow_inv1), 1024.0),
            wrap_phase(cy * f64::from(snow_inv1), 1024.0),
        ];

        let c_a = f64::from(self.shaft_params[1]);
        let s_a = f64::from(self.shaft_params[2]);
        let freq = f64::from(self.shaft_params[3]);
        self.cam_shaft_sway = [
            wrap_phase((cx * c_a - cy * s_a) * freq, 1024.0),
            wrap_phase(cy * (0.06 / std::f64::consts::TAU), 1.0),
            0.0,
            0.0,
        ];
    }
}

/// Authoring settings for GPU 2D dynamic weather, drifting ground mist, and volumetric light shafts.
///
/// Defaults to `enabled: false` (zero GPU allocations or passes).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Weather2dSettings {
    /// Master enable switch (`false` by default).
    pub enabled: bool,
    /// Animation time in seconds (drive deterministically from `tick as f32 / 60.0` for lockstep).
    pub time_secs: f32,
    /// Horizontal wind velocity in logical pixels per second (positive blows right, negative left).
    pub wind_px_per_sec: f32,
    /// Multi-layer slanted falling rain streak density & intensity (`0.0..=1.0`).
    pub rain_intensity: f32,
    /// Rain streak RGBA color.
    pub rain_color: [f32; 4],
    /// Rain tile cell size in world pixels (`8.0..=64.0`, default `22.0`).
    pub rain_cell_px: f32,
    /// Multi-layer drifting snowflake / forest spore intensity (`0.0..=1.0`).
    pub snow_intensity: f32,
    /// Snowflake / spore RGBA color.
    pub snow_color: [f32; 4],
    /// Snowflake tile cell size in world pixels (`8.0..=64.0`, default `24.0`).
    pub snow_cell_px: f32,
    /// Diagonal 2D volumetric sun/moon light shaft intensity (`0.0..=1.0`).
    pub shaft_intensity: f32,
    /// Light shaft slant angle in radians (`0.0` = straight down, `+0.45` = slanted down-right).
    pub shaft_angle_rad: f32,
    /// Spatial frequency of light shafts across world space (`0.01..=0.25`, default `0.055`).
    pub shaft_frequency: f32,
    /// Additive volumetric light shaft RGB + strength multiplier.
    pub shaft_color: [f32; 4],
    /// Drifting bottom-anchored atmospheric ground mist intensity (`0.0..=1.0`).
    pub mist_intensity: f32,
    /// Fraction of viewport height covered by ground mist from the bottom (`0.05..=1.0`, default `0.45`).
    pub mist_height_fraction: f32,
    /// Ground mist RGBA color.
    pub mist_color: [f32; 4],
}

impl Default for Weather2dSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            time_secs: 0.0,
            wind_px_per_sec: 35.0,
            rain_intensity: 0.0,
            rain_color: [0.74, 0.88, 1.0, 0.85],
            rain_cell_px: 22.0,
            snow_intensity: 0.0,
            snow_color: [0.96, 0.98, 1.0, 0.92],
            snow_cell_px: 24.0,
            shaft_intensity: 0.0,
            shaft_angle_rad: 0.42,
            shaft_frequency: 0.055,
            shaft_color: [1.0, 0.92, 0.62, 0.72],
            mist_intensity: 0.0,
            mist_height_fraction: 0.45,
            mist_color: [0.68, 0.78, 0.90, 0.55],
        }
    }
}

impl Weather2dSettings {
    /// Heavy windy 2D rainstorm with slanted blue-white rain streaks and low ground mist.
    #[must_use]
    pub fn rain_storm(time_secs: f32) -> Self {
        Self {
            enabled: true,
            time_secs,
            wind_px_per_sec: 55.0,
            rain_intensity: 0.95,
            mist_intensity: 0.35,
            ..Self::default()
        }
    }

    /// Crisp winter snowfall with gently swaying multi-layer parallax snowflakes.
    #[must_use]
    pub fn snowfall(time_secs: f32) -> Self {
        Self {
            enabled: true,
            time_secs,
            wind_px_per_sec: 16.0,
            snow_intensity: 0.95,
            mist_intensity: 0.25,
            ..Self::default()
        }
    }

    /// Warm diagonal golden forest canopy sunbeams with gentle floating pollen/fireflies.
    #[must_use]
    pub fn forest_sunbeams(time_secs: f32) -> Self {
        Self {
            enabled: true,
            time_secs,
            wind_px_per_sec: 8.0,
            shaft_intensity: 0.90,
            shaft_angle_rad: 0.44,
            shaft_frequency: 0.06,
            shaft_color: [1.0, 0.90, 0.56, 0.78],
            snow_intensity: 0.35,
            snow_color: [1.0, 0.95, 0.65, 0.75],
            ..Self::default()
        }
    }

    /// Cool drifting nocturnal ground mist with soft silver moonlight shafts.
    #[must_use]
    pub fn moonlit_mist(time_secs: f32) -> Self {
        Self {
            enabled: true,
            time_secs,
            wind_px_per_sec: 12.0,
            shaft_intensity: 0.45,
            shaft_angle_rad: -0.35,
            shaft_color: [0.68, 0.80, 1.0, 0.55],
            mist_intensity: 0.85,
            mist_height_fraction: 0.50,
            mist_color: [0.55, 0.68, 0.88, 0.68],
            ..Self::default()
        }
    }

    /// Returns `true` when at least one atmospheric channel is active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        let active_lane = |v: f32| v.is_finite() && v > 0.001;
        self.enabled
            && (active_lane(self.rain_intensity)
                || active_lane(self.snow_intensity)
                || active_lane(self.shaft_intensity)
                || active_lane(self.mist_intensity))
    }

    /// Packs authoring settings into the 176-byte [`GpuWeather2dUniform`] for a camera at the world
    /// origin. Use [`Self::to_uniform_at_camera`] when the camera's world origin is known.
    #[must_use]
    pub fn to_uniform(&self) -> GpuWeather2dUniform {
        self.to_uniform_at_camera([0.0, 0.0])
    }

    /// Packs authoring settings into the 176-byte [`GpuWeather2dUniform`], with every layer's camera
    /// phase computed in `f64` from `camera_origin_world` (the camera's top-left world pixel, as
    /// uploaded in `Camera2dUniform.origin_inv_size.xy`). A non-finite origin coordinate counts as 0.
    #[must_use]
    pub fn to_uniform_at_camera(&self, camera_origin_world: [f64; 2]) -> GpuWeather2dUniform {
        let fin = |v: f32, default: f32| {
            let c = if v.is_finite() { v } else { default };
            if c == 0.0 { 0.0 } else { c }
        };
        let clamp_fin = |v: f32, default: f32, lo: f32, hi: f32| {
            let c = fin(v, default).clamp(lo, hi);
            if c == 0.0 { 0.0 } else { c }
        };
        let ang = clamp_fin(self.shaft_angle_rad, 0.0, -1.25, 1.25);
        // Wrap time smoothly into `[0, 3600)` in `f64` so negative subnormals never round to `3600.0`.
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
        let mut u = GpuWeather2dUniform {
            time_wind_rain_snow: [
                t,
                clamp_fin(self.wind_px_per_sec, 0.0, -400.0, 400.0),
                clamp_fin(self.rain_intensity, 0.0, 0.0, 1.0),
                clamp_fin(self.snow_intensity, 0.0, 0.0, 1.0),
            ],
            shaft_params: [
                clamp_fin(self.shaft_intensity, 0.0, 0.0, 1.0),
                fin(ang.cos(), 1.0),
                fin(ang.sin(), 0.0),
                clamp_fin(self.shaft_frequency, 0.05, 0.005, 0.35),
            ],
            fog_scales: [
                clamp_fin(self.mist_intensity, 0.0, 0.0, 1.0),
                clamp_fin(self.mist_height_fraction, 0.35, 0.05, 1.0),
                1.0 / clamp_fin(self.rain_cell_px, 24.0, 8.0, 64.0),
                1.0 / clamp_fin(self.snow_cell_px, 28.0, 8.0, 64.0),
            ],
            rain_rgba: [
                clamp_fin(self.rain_color[0], 0.0, 0.0, 2.0),
                clamp_fin(self.rain_color[1], 0.0, 0.0, 2.0),
                clamp_fin(self.rain_color[2], 0.0, 0.0, 2.0),
                clamp_fin(self.rain_color[3], 0.0, 0.0, 1.0),
            ],
            snow_rgba: [
                clamp_fin(self.snow_color[0], 0.0, 0.0, 2.0),
                clamp_fin(self.snow_color[1], 0.0, 0.0, 2.0),
                clamp_fin(self.snow_color[2], 0.0, 0.0, 2.0),
                clamp_fin(self.snow_color[3], 0.0, 0.0, 1.0),
            ],
            shaft_rgba: [
                clamp_fin(self.shaft_color[0], 0.0, 0.0, 2.0),
                clamp_fin(self.shaft_color[1], 0.0, 0.0, 2.0),
                clamp_fin(self.shaft_color[2], 0.0, 0.0, 2.0),
                clamp_fin(self.shaft_color[3], 0.0, 0.0, 1.0),
            ],
            mist_rgba: [
                clamp_fin(self.mist_color[0], 0.0, 0.0, 2.0),
                clamp_fin(self.mist_color[1], 0.0, 0.0, 2.0),
                clamp_fin(self.mist_color[2], 0.0, 0.0, 2.0),
                clamp_fin(self.mist_color[3], 0.0, 0.0, 1.0),
            ],
            cam_mist: [0.0; 4],
            cam_rain: [0.0; 4],
            cam_snow: [0.0; 4],
            cam_shaft_sway: [0.0; 4],
        };
        u.set_camera_phases(camera_origin_world);
        u
    }

    /// Deterministic cross-width `u64` FNV-1a digest over all authored settings fields.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, &[u8::from(self.enabled)]);
        for lane in [
            self.time_secs,
            self.wind_px_per_sec,
            self.rain_intensity,
            self.rain_color[0],
            self.rain_color[1],
            self.rain_color[2],
            self.rain_color[3],
            self.rain_cell_px,
            self.snow_intensity,
            self.snow_color[0],
            self.snow_color[1],
            self.snow_color[2],
            self.snow_color[3],
            self.snow_cell_px,
            self.shaft_intensity,
            self.shaft_angle_rad,
            self.shaft_frequency,
            self.shaft_color[0],
            self.shaft_color[1],
            self.shaft_color[2],
            self.shaft_color[3],
            self.mist_intensity,
            self.mist_height_fraction,
            self.mist_color[0],
            self.mist_color[1],
            self.mist_color[2],
            self.mist_color[3],
        ] {
            let bits = if lane.is_nan() {
                0x7fc0_0000
            } else if lane == 0.0 {
                0
            } else {
                lane.to_bits()
            };
            mix(&mut h, &bits.to_le_bytes());
        }
        h
    }
}

/// Single-pass premultiplied-alpha GPU 2D weather, mist & volumetric light shaft shader
/// (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean, trig-free deterministic hash).
pub const WEATHER_2D_WGSL: &str = r#"
struct Camera2d {
    origin_inv_size: vec4<f32>,
};

struct GpuWeather2dUniform {
    time_wind_rain_snow: vec4<f32>,
    shaft_params: vec4<f32>,
    fog_scales: vec4<f32>,
    rain_rgba: vec4<f32>,
    snow_rgba: vec4<f32>,
    shaft_rgba: vec4<f32>,
    mist_rgba: vec4<f32>,
    cam_mist: vec4<f32>,
    cam_rain: vec4<f32>,
    cam_snow: vec4<f32>,
    cam_shaft_sway: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: Camera2d;
@group(1) @binding(0) var<uniform> w_u: GpuWeather2dUniform;

struct WeatherVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) rel_px: vec2<f32>,
};

@vertex
fn vs_weather_2d(@builtin(vertex_index) vid: u32) -> WeatherVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    let uv = uvs[vid];
    var out: WeatherVsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uv;
    out.rel_px = vec2<f32>(
        uv.x / max(cam.origin_inv_size.z, 1e-6),
        uv.y / max(cam.origin_inv_size.w, 1e-6),
    );
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(0.1031, 0.1030));
    q = q + vec2<f32>(dot(q, q.yx + vec2<f32>(33.33, 33.33)));
    return fract((q.x + q.y) * q.x);
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0, 3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn eval_rain_layer(
    cam_phase: vec2<f32>,
    rel_px: vec2<f32>,
    time: f32,
    wind: f32,
    inv_cell: f32,
    speed_y: f32,
    seed_offset: vec2<f32>,
    intensity: f32,
) -> f32 {
    let slant = wind / max(speed_y, 20.0);
    let rel_skew = (rel_px.x - rel_px.y * slant) * inv_cell;
    let p = vec2<f32>(
        cam_phase.x + rel_skew + seed_offset.x,
        cam_phase.y + (rel_px.y - time * speed_y) * inv_cell * 0.45 + seed_offset.y,
    );
    let cell = floor(p);
    let local = fract(p);
    let rnd_x = hash21(cell + vec2<f32>(11.7, 3.1));
    let rnd_y = hash21(cell + vec2<f32>(29.3, 17.9));
    let present = step(1.0 - intensity * 0.85, hash21(cell + vec2<f32>(5.3, 41.1)));
    let cx = 0.18 + rnd_x * 0.64;
    let dx = abs(local.x - cx);
    let streak_w = 0.09;
    let x_mask = 1.0 - smoothstep(streak_w * 0.35, streak_w, dx);
    let y_head = fract(local.y + rnd_y);
    let y_mask = smoothstep(0.08, 0.55, y_head) * (1.0 - smoothstep(0.68, 0.96, y_head));
    return present * x_mask * y_mask;
}

fn eval_snow_layer(
    cam_phase: vec2<f32>,
    sway_turns: f32,
    rel_px: vec2<f32>,
    time: f32,
    wind: f32,
    inv_cell: f32,
    speed_y: f32,
    seed_offset: vec2<f32>,
    intensity: f32,
) -> f32 {
    let sway = sin(sway_turns * 6.2831853 + rel_px.y * 0.06 + time * 1.9 + seed_offset.x) * 5.0;
    let p = vec2<f32>(
        cam_phase.x + (rel_px.x - time * wind * 0.45 + sway) * inv_cell + seed_offset.x,
        cam_phase.y + (rel_px.y - time * speed_y) * inv_cell + seed_offset.y,
    );
    let cell = floor(p);
    let local = fract(p);
    let rnd_x = hash21(cell + vec2<f32>(7.1, 13.7));
    let rnd_y = hash21(cell + vec2<f32>(19.9, 23.3));
    let present = step(1.0 - intensity * 0.78, hash21(cell + vec2<f32>(37.3, 2.9)));
    let center = vec2<f32>(0.22 + rnd_x * 0.56, 0.22 + rnd_y * 0.56);
    let dist = length(local - center);
    let radius = 0.10 + hash21(cell + vec2<f32>(53.1, 9.7)) * 0.11;
    let flake = 1.0 - smoothstep(radius * 0.35, radius, dist);
    return present * flake;
}

@fragment
fn fs_weather_2d(in: WeatherVsOut) -> @location(0) vec4<f32> {
    let time = w_u.time_wind_rain_snow.x;
    let wind = w_u.time_wind_rain_snow.y;
    let rain_i = w_u.time_wind_rain_snow.z;
    let snow_i = w_u.time_wind_rain_snow.w;
    let shaft_i = w_u.shaft_params.x;
    let mist_i = w_u.fog_scales.x;

    var out_rgb = vec3<f32>(0.0, 0.0, 0.0);
    var out_a: f32 = 0.0;

    // 1. Bottom-anchored drifting 2-octave atmospheric ground mist
    if (mist_i > 0.001) {
        let h_frac = max(w_u.fog_scales.y, 0.05);
        let y_from_bottom = clamp(1.0 - in.uv.y, 0.0, 1.0);
        let v_mask = 1.0 - smoothstep(0.0, h_frac, y_from_bottom);
        let m_p0 = vec2<f32>(
            w_u.cam_mist.x + (in.rel_px.x - time * (wind * 0.35 + 8.0)) * 0.025,
            w_u.cam_mist.y + in.rel_px.y * 0.035,
        );
        let m_p1 = vec2<f32>(
            w_u.cam_mist.z + (in.rel_px.x - time * (wind * 0.18 + 4.0)) * 0.055 + 17.3,
            w_u.cam_mist.w + in.rel_px.y * 0.065 + 4.1,
        );
        let n = value_noise_2d(m_p0) * 0.65 + value_noise_2d(m_p1) * 0.35;
        let mist_a = clamp(v_mask * (0.45 + 0.55 * n) * mist_i * w_u.mist_rgba.a, 0.0, 0.85);
        out_rgb = out_rgb + w_u.mist_rgba.rgb * mist_a;
        out_a = clamp(out_a + mist_a, 0.0, 0.92);
    }

    // 2. Diagonal 2D volumetric sun/moon light shafts (pure additive -> zero scene darkening!)
    if (shaft_i > 0.001) {
        let c_a = w_u.shaft_params.y;
        let s_a = w_u.shaft_params.z;
        let freq = w_u.shaft_params.w;
        let proj = w_u.cam_shaft_sway.x + (in.rel_px.x * c_a - in.rel_px.y * s_a) * freq;
        let b0 = 0.5 + 0.5 * sin(proj * 6.2831853 + time * 0.45);
        let b1 = 0.5 + 0.5 * sin(proj * 10.7 - time * 0.28 + 1.4);
        let beam = pow(clamp(b0 * 0.65 + b1 * 0.35, 0.0, 1.0), 2.2);
        let top_fade = 1.0 - smoothstep(0.15, 1.0, in.uv.y);
        let shaft_v = beam * top_fade * shaft_i * w_u.shaft_rgba.a;
        out_rgb = out_rgb + w_u.shaft_rgba.rgb * shaft_v;
    }

    // 3. Two-layer parallax slanted falling rain streaks
    if (rain_i > 0.001) {
        let inv_cell = w_u.fog_scales.z;
        let r0 = eval_rain_layer(w_u.cam_rain.xy, in.rel_px, time, wind, inv_cell, 240.0, vec2<f32>(0.0, 0.0), rain_i);
        let r1 = eval_rain_layer(w_u.cam_rain.zw, in.rel_px, time, wind, inv_cell * 1.45, 165.0, vec2<f32>(31.4, 17.8), rain_i * 0.85) * 0.65;
        let rain_a = clamp((r0 + r1) * w_u.rain_rgba.a, 0.0, 0.90);
        out_rgb = out_rgb + w_u.rain_rgba.rgb * rain_a;
        out_a = clamp(out_a + rain_a * 0.55, 0.0, 0.92);
    }

    // 4. Two-layer parallax swaying snowflakes / fireflies / spores
    if (snow_i > 0.001) {
        let inv_cell = w_u.fog_scales.w;
        let s0 = eval_snow_layer(w_u.cam_snow.xy, w_u.cam_shaft_sway.y, in.rel_px, time, wind, inv_cell, 26.0, vec2<f32>(2.1, 7.4), snow_i);
        let s1 = eval_snow_layer(w_u.cam_snow.zw, w_u.cam_shaft_sway.y, in.rel_px, time, wind, inv_cell * 1.45, 17.0, vec2<f32>(43.7, 19.2), snow_i * 0.9) * 0.65;
        let snow_a = clamp((s0 + s1) * w_u.snow_rgba.a, 0.0, 0.95);
        out_rgb = out_rgb + w_u.snow_rgba.rgb * snow_a;
        out_a = clamp(out_a + snow_a * 0.80, 0.0, 0.95);
    }

    return vec4<f32>(out_rgb, out_a);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Distance between two phases on a circle of `period`.
    fn circular_gap(a: f64, b: f64, period: f64) -> f64 {
        let d = (a - b).rem_euclid(period);
        d.min(period - d)
    }

    /// Every camera phase with the rate it advances per world pixel of camera x and y motion.
    fn phases_with_rates(u: &GpuWeather2dUniform) -> Vec<(f32, f64, f64, f64)> {
        let wind = u.time_wind_rain_snow[1];
        let rain = |inv: f32, speed: f32| {
            let slant = f64::from(wind / speed.max(20.0));
            (
                f64::from(inv),
                -slant * f64::from(inv),
                f64::from(inv) * f64::from(0.45_f32),
            )
        };
        let (r0x, r0xy, r0y) = rain(u.fog_scales[2], 240.0);
        let (r1x, r1xy, r1y) = rain(u.fog_scales[2] * 1.45, 165.0);
        let s0 = f64::from(u.fog_scales[3]);
        let s1 = f64::from(u.fog_scales[3] * 1.45);
        let (c_a, s_a, freq) = (
            f64::from(u.shaft_params[1]),
            f64::from(u.shaft_params[2]),
            f64::from(u.shaft_params[3]),
        );
        vec![
            (u.cam_mist[0], f64::from(0.025_f32), 0.0, 1024.0),
            (u.cam_mist[1], 0.0, f64::from(0.035_f32), 1024.0),
            (u.cam_mist[2], f64::from(0.055_f32), 0.0, 1024.0),
            (u.cam_mist[3], 0.0, f64::from(0.065_f32), 1024.0),
            (u.cam_rain[0], r0x, r0xy, 1024.0),
            (u.cam_rain[1], 0.0, r0y, 1024.0),
            (u.cam_rain[2], r1x, r1xy, 1024.0),
            (u.cam_rain[3], 0.0, r1y, 1024.0),
            (u.cam_snow[0], s0, 0.0, 1024.0),
            (u.cam_snow[1], 0.0, s0, 1024.0),
            (u.cam_snow[2], s1, 0.0, 1024.0),
            (u.cam_snow[3], 0.0, s1, 1024.0),
            (u.cam_shaft_sway[0], c_a * freq, -s_a * freq, 1024.0),
            (u.cam_shaft_sway[1], 0.0, 0.06 / std::f64::consts::TAU, 1.0),
        ]
    }

    #[test]
    fn camera_phases_track_small_camera_moves_exactly_at_100_km() {
        let base = [100_000_000.0_f64, 100_000_000.0_f64];
        let moved = [base[0] + 7.0, base[1] - 5.0];
        for preset in [
            Weather2dSettings::rain_storm(0.25),
            Weather2dSettings::snowfall(0.25),
            Weather2dSettings::forest_sunbeams(0.25),
            Weather2dSettings::moonlit_mist(0.25),
        ] {
            let a = preset.to_uniform_at_camera(base);
            let b = preset.to_uniform_at_camera(moved);
            assert_eq!(a.time_wind_rain_snow, b.time_wind_rain_snow);
            for ((pa, rx, ry, period), (pb, ..)) in
                phases_with_rates(&a).into_iter().zip(phases_with_rates(&b))
            {
                assert!(
                    (0.0..period).contains(&f64::from(pa)),
                    "{pa} outside [0, {period})"
                );
                let want = (f64::from(pa) + 7.0 * rx - 5.0 * ry).rem_euclid(period);
                let gap = circular_gap(f64::from(pb), want, period);
                assert!(
                    gap < 2e-4,
                    "phase moved by {gap} too much or too little at 100 km"
                );
            }
        }

        // The old shader formed these phases in `f32` from the `f32` camera origin. At 100 km that
        // loses the move entirely in at least one lane, which is why this test can fail.
        let u = Weather2dSettings::rain_storm(0.25).to_uniform();
        #[allow(clippy::cast_possible_truncation)]
        let f32_phase = |c: f64| {
            let v = (c as f32) * u.fog_scales[2];
            v - (v * (1.0 / 1024.0)).floor() * 1024.0
        };
        let f32_move = f64::from(f32_phase(base[0] + 7.0) - f32_phase(base[0]));
        let exact_move = 7.0 * f64::from(u.fog_scales[2]);
        assert!(
            (f32_move - exact_move).abs() > 0.05,
            "f32 phases unexpectedly kept a 7 px move at 100 km"
        );
    }

    #[test]
    fn camera_phases_are_zero_at_the_origin_and_for_non_finite_cameras() {
        let rain = Weather2dSettings::rain_storm(0.25);
        assert_eq!(rain.to_uniform(), rain.to_uniform_at_camera([0.0, 0.0]));
        for cam in [
            [0.0, 0.0],
            [f64::NAN, f64::INFINITY],
            [f64::NEG_INFINITY, -0.0],
        ] {
            let u = rain.to_uniform_at_camera(cam);
            for lane in [u.cam_mist, u.cam_rain, u.cam_snow, u.cam_shaft_sway] {
                assert_eq!(lane, [0.0; 4], "camera {cam:?}");
            }
        }
        // A tiny negative origin must wrap below 1024, never to it.
        let u = rain.to_uniform_at_camera([-1e-30, -1e-30]);
        for lane in [u.cam_mist, u.cam_rain, u.cam_snow] {
            assert!(lane.iter().all(|v| (0.0..1024.0).contains(v)), "{lane:?}");
        }
        assert!((0.0..1.0).contains(&u.cam_shaft_sway[1]));
    }

    #[test]
    fn the_weather_shader_never_scales_the_camera_origin() {
        let fs = WEATHER_2D_WGSL;
        assert!(
            !fs.contains("origin_inv_size.xy"),
            "shader reads the camera origin"
        );
        assert!(
            !fs.contains("wrap1024"),
            "shader still wraps a camera term itself"
        );
        for lane in ["cam_mist", "cam_rain", "cam_snow", "cam_shaft_sway"] {
            assert!(fs.contains(&format!("w_u.{lane}")), "shader ignores {lane}");
        }
    }

    #[test]
    fn weather2d_default_is_inactive_and_presets_pack_deterministically() {
        let def = Weather2dSettings::default();
        assert!(!def.is_active());

        let rain = Weather2dSettings::rain_storm(1.25);
        let snow = Weather2dSettings::snowfall(1.25);
        let shafts = Weather2dSettings::forest_sunbeams(1.25);
        let mist = Weather2dSettings::moonlit_mist(1.25);

        assert!(rain.is_active());
        assert!(snow.is_active());
        assert!(shafts.is_active());
        assert!(mist.is_active());

        assert_ne!(rain.state_digest_u64(), snow.state_digest_u64());
        assert_ne!(shafts.state_digest_u64(), mist.state_digest_u64());
        assert_eq!(
            rain.state_digest_u64(),
            Weather2dSettings::rain_storm(1.25).state_digest_u64()
        );
        // Time wrapping every 3600s preserves precision without drifting into NaN/Inf.
        assert_eq!(
            Weather2dSettings::rain_storm(1.25).to_uniform(),
            Weather2dSettings::rain_storm(3601.25).to_uniform()
        );
    }
}
