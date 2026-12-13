//! 2D Look stack color-grading (`2 <= N <= 45` dual-LUT time-of-day crossfade + `meadow_day_rgb_2d`),
//! WCAG photosensitivity-limited screen transitions (`Fade`, `Wipe`, `Mosaic`, `Flash`,
//! `FlashLimiter2d`), tileable smoothstep `fog_noise_value_2d`, and backend-aware `LookQuality2d`
//! (`engine_render::{grade, transitions, fog, look}` parity, WebGL2 `GLSL ES 3.00` and WebGPU
//! portable, zero GPU cost when unused).

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode, BufferDesc, BufferHandle,
    BufferUsage, ColorTargetState, CullMode, GpuDevice, GpuError, PrimitiveTopology,
    RenderPipelineDesc, RenderPipelineHandle, ShaderDesc, ShaderHandle, ShaderStages, TextureDesc,
    TextureFormat, TextureHandle, TextureUsage,
};
use serde::{Deserialize, Serialize};

/// Default 3D grade LUT cube edge (`32³`, stored as a `1024 × 32` RGBA8 strip).
pub const GRADE_LUT_DEFAULT_SIZE_2D: u32 = 32;

/// Maximum accepted 3D grade LUT cube edge (`45 * 45 = 2025 <= 2048` WebGL2 texture limit).
pub const GRADE_LUT_MAX_SIZE_2D: u32 = 45;

/// Minimum onset interval (`333,333,334` ns) enforced by [`FlashLimiter2d`], permitting at most
/// 3 screen-flash onsets in any rolling 1-second window (WCAG 2.3.1 photosensitivity budget).
pub const FLASH_MIN_ONSET_INTERVAL_NS_2D: u64 = 333_333_334;

/// Hardened policy cap on `fog_noise_value_2d` width/height (`1024` texels).
pub const MAX_FOG_NOISE_DIM_2D: u32 = 1024;

/// Look-stack quality tier (`engine_render::look::LookQuality` parity).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum LookQuality2d {
    /// Disables all optional Look passes.
    Off,
    /// Enables low-cost passes (shadows, LUT grade, sway, palette cycling).
    Low,
    /// Enables medium-cost passes (`Low` + lights, drifting fog, vignette).
    Medium,
    /// Enables all Look passes (`Medium` + multi-tap bloom).
    #[default]
    High,
}

impl LookQuality2d {
    /// Resolves effective GPU Look quality, capping GL/WebGL2 fallback devices at `gl_quality_cap`
    /// while leaving WebGPU / native Vulkan uncapped (`LookSettings::gpu_quality` parity).
    #[must_use]
    pub fn resolve_for_backend(self, gl_quality_cap: Self, is_gl_backend: bool) -> Self {
        if is_gl_backend {
            self.min(gl_quality_cap)
        } else {
            self
        }
    }
}

/// Generational handle referencing a [`GradeLut2d`] strip uploaded to [`crate::Renderer2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GradeLutHandle2d {
    index: u32,
    generation: u32,
}

impl GradeLutHandle2d {
    pub(crate) const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Invalid placeholder handle (`generation == 0`).
    #[must_use]
    pub const fn invalid() -> Self {
        Self {
            index: 0,
            generation: 0,
        }
    }

    /// Fixed-width slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Fixed-width slot generation.
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Exact sRGB byte coordinate of node `i` (`0..n`) along an `n`-node LUT axis:
/// `round(i * 255 / (n - 1))` with ties rounded up (`engine_render::grade::grade_lut_node` parity).
#[must_use]
pub fn grade_lut_node_2d(i: u32, n: u32) -> u8 {
    if n < 2 {
        return 0;
    }
    let i_clamped = i.min(n - 1);
    let num = u64::from(i_clamped) * 510 + u64::from(n - 1);
    let den = 2 * u64::from(n - 1);
    u8::try_from((num / den).min(255)).unwrap_or(255)
}

/// Arbitrary `N` (`2 <= N <= 45`) 3D color-grading LUT stored as an `N² × N` RGBA8 strip
/// (`texel (b * N + r, g)` holds the output for node `(r, g, b)`; `engine_render::grade` parity).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeLut2d {
    /// Strip width in texels (`N * N`).
    pub width: u32,
    /// Strip height in texels (`N`, `2 <= N <= GRADE_LUT_MAX_SIZE_2D`).
    pub height: u32,
    /// Tightly packed RGBA8 bytes (`N * N * N * 4`).
    pub rgba8: Vec<u8>,
}

impl GradeLut2d {
    /// Returns `Some(N)` when this strip is a valid `N² × N` RGBA8 grade LUT with
    /// `2 <= N <= GRADE_LUT_MAX_SIZE_2D` (`engine_render::grade::grade_lut_size` parity).
    #[must_use]
    pub fn cube_size(&self) -> Option<u32> {
        let n = self.height;
        if !(2..=GRADE_LUT_MAX_SIZE_2D).contains(&n) || self.width != n * n {
            return None;
        }
        let expected = usize::try_from(u64::from(n) * u64::from(n) * u64::from(n) * 4).ok()?;
        (self.rgba8.len() == expected).then_some(n)
    }

    /// Bakes an `n`-node (`2 <= n <= GRADE_LUT_MAX_SIZE_2D`) grade strip from `f` evaluated at
    /// every sRGB byte node (`engine_render::grade::grade_lut_from_fn` parity; returns `None` if
    /// `n` is outside `2..=45`).
    #[must_use]
    pub fn from_fn(n: u32, f: impl Fn([u8; 3]) -> [u8; 3]) -> Option<Self> {
        if !(2..=GRADE_LUT_MAX_SIZE_2D).contains(&n) {
            return None;
        }
        let cap = usize::try_from(u64::from(n) * u64::from(n) * u64::from(n) * 4).ok()?;
        let mut rgba8 = Vec::with_capacity(cap);
        for g in 0..n {
            let gy = grade_lut_node_2d(g, n);
            for b in 0..n {
                let bz = grade_lut_node_2d(b, n);
                for r in 0..n {
                    let rx = grade_lut_node_2d(r, n);
                    let [or, og, ob] = f([rx, gy, bz]);
                    rgba8.extend_from_slice(&[or, og, ob, 255]);
                }
            }
        }
        Some(Self {
            width: n * n,
            height: n,
            rgba8,
        })
    }

    /// Neutral identity `N² × N` LUT strip (`grade_lut_identity` parity).
    #[must_use]
    pub fn identity(n: u32) -> Option<Self> {
        Self::from_fn(n, |rgb| rgb)
    }

    /// Outdoor daylight `meadow_day` `N² × N` LUT strip (`GRADE_LUT_DEFAULT_SIZE_2D = 32` yields
    /// `1024 × 32` with pinned checksum `1_483_411_827_710`).
    #[must_use]
    pub fn meadow_day(n: u32) -> Option<Self> {
        Self::from_fn(n, meadow_day_rgb_2d)
    }
}

/// Outdoor daylight `meadow_day` color-grading curve (warm highlights, cool shadows, contrast ×1.08),
/// byte-exact with Pillow's Rec. 601 `RGB -> L`, `Image.composite` DIV255 blend, and contrast curve
/// across all `2²⁴` sRGB inputs (`engine_render::grade::meadow_day_rgb` parity).
#[must_use]
pub fn meadow_day_rgb_2d([r, g, b]: [u8; 3]) -> [u8; 3] {
    let luma = (u32::from(r) * 19595 + u32::from(g) * 38470 + u32::from(b) * 7471 + 0x8000) >> 16;
    let m = if luma > 120 {
        255
    } else {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (f64::from(luma) * 2.1) as u32
        }
    };
    let lin = |v: u8, k: f64, add: f64| -> u32 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            ((f64::from(v) * k + add) as u32).min(255)
        }
    };
    let warm = [lin(r, 1.04, 4.0), lin(g, 1.02, 2.0), lin(b, 0.96, 0.0)];
    let cool = [lin(r, 0.90, 0.0), lin(g, 0.95, 0.0), lin(b, 1.06, 6.0)];
    let mix = |c: u32, w: u32| -> u32 {
        let x = c * (255 - m) + w * m + 128;
        ((x >> 8) + x) >> 8
    };
    let contrast = |v: u32| -> u8 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (((f64::from(v) - 128.0) * 1.08 + 128.0) as i32).clamp(0, 255) as u8
        }
    };
    [0, 1, 2].map(|k| contrast(mix(cool[k], warm[k])))
}

/// CPU mirror of a single-LUT lookup at `strength = 1.0` (`engine_render::grade::grade_lut_lookup` parity).
#[must_use]
pub fn grade_lut_lookup_2d(lut: &GradeLut2d, rgb: [u8; 3]) -> Option<[u8; 3]> {
    grade_apply_cpu_2d(lut, None, 0.0, 1.0, rgb)
}

/// CPU mirror of [`GRADE_2D_WGSL`] (`engine_render::grade::grade_apply` parity).
///
/// `lut_b` is ignored unless `blend > 0.0` and `lut_b.cube_size() == lut_a.cube_size()`.
#[must_use]
pub fn grade_apply_cpu_2d(
    lut_a: &GradeLut2d,
    lut_b: Option<&GradeLut2d>,
    blend: f32,
    strength: f32,
    rgb: [u8; 3],
) -> Option<[u8; 3]> {
    let n_u32 = lut_a.cube_size()?;
    let blend_c = if blend.is_finite() {
        blend.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let strength_c = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let lut_b_valid = lut_b.filter(|b| blend_c > 0.0 && b.cube_size() == Some(n_u32));
    let n = i32::try_from(n_u32).ok()?;
    let v = rgb.map(i32::from);
    let axes = [
        lut_axis_2d(v[0], n),
        lut_axis_2d(v[1], n),
        lut_axis_2d(v[2], n),
    ];
    let mut graded = trilinear_lut_2d(lut_a, n, axes);
    if let Some(b) = lut_b_valid {
        graded = lerp3_2d(graded, trilinear_lut_2d(b, n, axes), blend_c);
    }
    let orig = [
        f32::from(rgb[0]) / 255.0,
        f32::from(rgb[1]) / 255.0,
        f32::from(rgb[2]) / 255.0,
    ];
    let mixed = lerp3_2d(orig, graded, strength_c);
    Some(mixed.map(|c| {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (c.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
        }
    }))
}

/// Applies [`grade_apply_cpu_2d`] in place across an RGBA8 pixel buffer (preserving alpha).
pub fn grade_apply_buffer_cpu_2d(
    rgba8: &mut [u8],
    lut_a: &GradeLut2d,
    lut_b: Option<&GradeLut2d>,
    blend: f32,
    strength: f32,
) {
    if lut_a.cube_size().is_none() {
        return;
    }
    for px in rgba8.as_chunks_mut::<4>().0 {
        if let Some([r, g, b]) =
            grade_apply_cpu_2d(lut_a, lut_b, blend, strength, [px[0], px[1], px[2]])
        {
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
    }
}

fn lut_axis_2d(v: i32, n: i32) -> (i32, f32) {
    let i0 = (v * (n - 1) / 255).min(n - 2);
    let node = |i: i32| (i * 510 + (n - 1)) / (2 * (n - 1));
    let (x0, x1) = (node(i0), node(i0 + 1));
    let denom = (x1 - x0).max(1);
    #[allow(clippy::cast_precision_loss)]
    let f = ((v - x0) as f32) / (denom as f32);
    (i0, f)
}

fn lerp3_2d(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| a[k] * (1.0 - t) + b[k] * t)
}

fn trilinear_lut_2d(
    lut: &GradeLut2d,
    n: i32,
    [(r, fr), (g, fg), (b, fb)]: [(i32, f32); 3],
) -> [f32; 3] {
    let w_u64 = u64::from(lut.width);
    let at = |rx: i32, gy: i32, bz: i32| -> [f32; 3] {
        let col = u64::try_from(bz * n + rx).unwrap_or(0);
        let row = u64::try_from(gy).unwrap_or(0);
        let idx = usize::try_from((row * w_u64 + col) * 4).unwrap_or(0);
        if idx + 2 < lut.rgba8.len() {
            [
                f32::from(lut.rgba8[idx]) / 255.0,
                f32::from(lut.rgba8[idx + 1]) / 255.0,
                f32::from(lut.rgba8[idx + 2]) / 255.0,
            ]
        } else {
            [0.0; 3]
        }
    };
    let c00 = lerp3_2d(at(r, g, b), at(r + 1, g, b), fr);
    let c10 = lerp3_2d(at(r, g + 1, b), at(r + 1, g + 1, b), fr);
    let c01 = lerp3_2d(at(r, g, b + 1), at(r + 1, g, b + 1), fr);
    let c11 = lerp3_2d(at(r, g + 1, b + 1), at(r + 1, g + 1, b + 1), fr);
    lerp3_2d(lerp3_2d(c00, c10, fg), lerp3_2d(c01, c11, fg), fb)
}

/// Scene-resolution 3D-LUT color-grading settings (`engine_render::look::GradeSettings` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GradeSettings2d {
    /// Master enable switch (`false` by default — zero GPU passes when disabled).
    pub enabled: bool,
    /// Primary LUT strip registered via [`crate::Renderer2d::register_grade_lut`].
    pub lut_a: Option<GradeLutHandle2d>,
    /// Optional secondary LUT strip of the same cube size `N` for time-of-day / biome crossfades.
    pub lut_b: Option<GradeLutHandle2d>,
    /// Crossfade factor (`0.0` = `lut_a`, `1.0` = `lut_b`, clamped).
    pub blend: f32,
    /// Grade strength (`0.0` = ungraded bypass, `1.0` = full grade, clamped).
    pub strength: f32,
}

impl Default for GradeSettings2d {
    fn default() -> Self {
        Self {
            enabled: false,
            lut_a: None,
            lut_b: None,
            blend: 0.0,
            strength: 1.0,
        }
    }
}

impl GradeSettings2d {
    /// Returns `true` when grading is enabled with a primary LUT handle and positive finite strength.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.enabled && self.lut_a.is_some() && self.strength.is_finite() && self.strength > 0.0
    }
}

/// Built-in 2D screen transition shapes (`engine_render::transitions::TransitionKind` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionKind2d {
    /// Full-frame uniform alpha crossfade toward `color_rgba`.
    Fade,
    /// Left-to-right hard texel wipe (`uv.x < coverage`).
    Wipe,
    /// Pixel-art mosaic block pixelation + color crossfade (`block_px` maximum block size).
    Mosaic {
        /// Maximum mosaic block edge in scene texels (`>= 1`).
        block_px: u32,
    },
    /// Instantaneous onset flash decaying once from `1.0 -> 0.0` (gated by [`FlashLimiter2d`]).
    Flash,
}

/// Direction of a [`ScreenTransition2d`] (`engine_render::transitions::TransitionDirection` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionDirection2d {
    /// Progresses from `0.0` (uncovered) to `1.0` (fully covered).
    Cover,
    /// Progresses from `1.0` (fully covered) to `0.0` (fully revealed).
    Reveal,
}

/// Fixed-width (`u64` nanoseconds) deterministic 2D screen transition state
/// (`engine_render::transitions::ScreenTransition` parity; runs in scene texels before UI overlay).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenTransition2d {
    /// Transition visual shape (`Fade`, `Wipe`, `Mosaic`, or `Flash`).
    pub kind: TransitionKind2d,
    /// Target sRGB color + alpha multiplier (`[r, g, b, a]` in `0.0..=1.0`).
    pub color_rgba: [f32; 4],
    /// Monotonic request ID used by [`FlashLimiter2d`] to distinguish continuous decays from new onsets.
    pub id: u64,
    /// Cover (`0 -> 1`) vs Reveal (`1 -> 0`; `Flash` always decays `1 -> 0`).
    pub direction: TransitionDirection2d,
    /// Elapsed transition time in fixed-width nanoseconds.
    pub elapsed_ns: u64,
    /// Total transition duration in fixed-width nanoseconds (`0` = immediate terminal state).
    pub duration_ns: u64,
}

impl ScreenTransition2d {
    /// Creates a new transition starting at `elapsed_ns = 0`.
    #[must_use]
    pub const fn new(
        id: u64,
        kind: TransitionKind2d,
        color_rgba: [f32; 4],
        direction: TransitionDirection2d,
        duration_ns: u64,
    ) -> Self {
        Self {
            kind,
            color_rgba,
            id,
            direction,
            elapsed_ns: 0,
            duration_ns,
        }
    }

    /// Convenience constructor taking duration in milliseconds (`u64`).
    #[must_use]
    pub const fn new_ms(
        id: u64,
        kind: TransitionKind2d,
        color_rgba: [f32; 4],
        direction: TransitionDirection2d,
        duration_ms: u64,
    ) -> Self {
        Self::new(
            id,
            kind,
            color_rgba,
            direction,
            duration_ms.saturating_mul(1_000_000),
        )
    }

    /// Advances `elapsed_ns` by `delta_ns`, saturating at `duration_ns`.
    pub fn advance_ns(&mut self, delta_ns: u64) {
        self.elapsed_ns = self
            .elapsed_ns
            .saturating_add(delta_ns)
            .min(self.duration_ns);
    }

    /// Returns `true` once `elapsed_ns >= duration_ns`.
    #[must_use]
    pub const fn finished(&self) -> bool {
        self.elapsed_ns >= self.duration_ns
    }

    /// Instantaneous coverage in `0.0..=1.0` (`Flash` and `Reveal` decay `1.0 -> 0.0`; `Cover`
    /// advances `0.0 -> 1.0`; `duration_ns == 0` yields `0.0` for `Flash`/`Reveal` and `1.0` for `Cover`).
    #[must_use]
    pub fn coverage(&self) -> f32 {
        let t = if self.finished() {
            1.0_f32
        } else {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let ratio = ((self.elapsed_ns as f64) / (self.duration_ns as f64)) as f32;
            ratio.clamp(0.0, 1.0)
        };
        if matches!(self.kind, TransitionKind2d::Flash)
            || self.direction == TransitionDirection2d::Reveal
        {
            1.0 - t
        } else {
            t
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FlashFrame2d {
    id: u64,
    coverage: f32,
    accepted: bool,
}

/// Sliding-window photosensitivity flash onset limiter (`<= 3` onsets per rolling second,
/// [`FLASH_MIN_ONSET_INTERVAL_NS_2D`] = `333,333,334` ns; `engine_render::transitions::FlashLimiter` parity).
#[derive(Debug, Default, Clone, Copy)]
pub struct FlashLimiter2d {
    last_onset_ns: Option<u64>,
    request: Option<FlashFrame2d>,
}

impl FlashLimiter2d {
    /// Creates an idle [`FlashLimiter2d`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_onset_ns: None,
            request: None,
        }
    }

    /// Marks an intervening non-flash frame, ending continuity for any active flash ID.
    pub fn interrupt(&mut self) {
        self.request = None;
    }

    /// Evaluates whether a flash request `(id, coverage)` at monotonic timestamp `now_ns` is
    /// permitted to render (`flash_enabled == false` suppresses flashes per accessibility preferences).
    ///
    /// A flash only decays (`coverage <= previous.coverage`); restoring an earlier snapshot with higher
    /// coverage or resuming after [`Self::interrupt`] must re-satisfy [`FLASH_MIN_ONSET_INTERVAL_NS_2D`].
    pub fn allow(&mut self, id: u64, coverage: f32, now_ns: u64, flash_enabled: bool) -> bool {
        if !coverage.is_finite() {
            self.request = Some(FlashFrame2d {
                id,
                coverage: 0.0,
                accepted: false,
            });
            return false;
        }
        let cov = coverage.clamp(0.0, 1.0);
        let accepted = match self.request {
            Some(prev) if prev.id == id && cov <= prev.coverage => prev.accepted && flash_enabled,
            _ => {
                let ready = self.last_onset_ns.is_none_or(|last| {
                    now_ns.saturating_sub(last) >= FLASH_MIN_ONSET_INTERVAL_NS_2D
                });
                if flash_enabled && ready {
                    self.last_onset_ns = Some(now_ns);
                    true
                } else {
                    false
                }
            }
        };
        self.request = Some(FlashFrame2d {
            id,
            coverage: cov,
            accepted,
        });
        accepted
    }
}

/// Pure-Rust CPU reference oracle for [`SCREEN_TRANSITION_2D_WGSL`] (`Fade`, `Wipe`, `Mosaic`,
/// `Flash`) inside optional aperture `rect_px = [x, y, w, h]`.
pub fn screen_transition_cpu_2d(
    canvas_rgba8: &mut [u8],
    width: u32,
    height: u32,
    rect_px: Option<[u32; 4]>,
    kind: TransitionKind2d,
    coverage: f32,
    color_rgba: [f32; 4],
) {
    if width == 0 || height == 0 || !coverage.is_finite() {
        return;
    }
    let Some(total_px_u64) = u64::from(width).checked_mul(u64::from(height)) else {
        return;
    };
    let Some(total_bytes) = total_px_u64
        .checked_mul(4)
        .and_then(|b| usize::try_from(b).ok())
    else {
        return;
    };
    if canvas_rgba8.len() < total_bytes {
        return;
    }
    let strength = coverage.clamp(0.0, 1.0);
    if strength <= 0.0 {
        return;
    }
    let [rx, ry, rw, rh] = rect_px.unwrap_or([0, 0, width, height]);
    if rx >= width || ry >= height || rw == 0 || rh == 0 {
        return;
    }
    let cw = rw.min(width - rx);
    let ch = rh.min(height - ry);
    if cw == 0 || ch == 0 {
        return;
    }
    let cr = if color_rgba[0].is_finite() {
        color_rgba[0].clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cg = if color_rgba[1].is_finite() {
        color_rgba[1].clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cb = if color_rgba[2].is_finite() {
        color_rgba[2].clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ca = if color_rgba[3].is_finite() {
        color_rgba[3].clamp(0.0, 1.0)
    } else {
        1.0
    };

    let src_copy = canvas_rgba8[..total_bytes].to_vec();
    #[allow(clippy::cast_precision_loss)]
    let cw_f = cw as f32;
    let quant = |v: f32| -> u8 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
        }
    };

    for py in ry..(ry + ch) {
        for px in rx..(rx + cw) {
            #[allow(clippy::cast_precision_loss)]
            let uv_x = ((px - rx) as f32 + 0.5) / cw_f;
            let (src_x, src_y, amount) = match kind {
                TransitionKind2d::Fade | TransitionKind2d::Flash => (px, py, strength),
                TransitionKind2d::Wipe => (px, py, if uv_x < strength { 1.0 } else { 0.0 }),
                TransitionKind2d::Mosaic { block_px } => {
                    #[allow(clippy::cast_precision_loss)]
                    let max_b = block_px.clamp(1, 1024) as f32;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let cell = ((strength * max_b).round() as u32).max(1);
                    let sx = (rx + ((px - rx) / cell) * cell).min(rx + cw - 1);
                    let sy = (ry + ((py - ry) / cell) * cell).min(ry + ch - 1);
                    (sx, sy, strength)
                }
            };
            let Ok(si) =
                usize::try_from((u64::from(src_y) * u64::from(width) + u64::from(src_x)) * 4)
            else {
                continue;
            };
            let Ok(di) = usize::try_from((u64::from(py) * u64::from(width) + u64::from(px)) * 4)
            else {
                continue;
            };
            let sr = f32::from(src_copy[si]) / 255.0;
            let sg = f32::from(src_copy[si + 1]) / 255.0;
            let sb = f32::from(src_copy[si + 2]) / 255.0;
            let t = amount * ca;
            canvas_rgba8[di] = quant(sr * (1.0 - t) + cr * t);
            canvas_rgba8[di + 1] = quant(sg * (1.0 - t) + cg * t);
            canvas_rgba8[di + 2] = quant(sb * (1.0 - t) + cb * t);
            canvas_rgba8[di + 3] = src_copy[di + 3];
        }
    }
}

/// Deterministic tileable smoothstep value-noise RGBA8 generator (`R = G = B`, `A = 255`,
/// `cells` lattice cells per tile; `engine_render::fog::fog_noise_value` parity, capped at
/// [`MAX_FOG_NOISE_DIM_2D`]).
#[must_use]
pub fn fog_noise_value_2d(size: u32, cells: u32, seed: u32) -> (u32, u32, Vec<u8>) {
    let dim = size.clamp(1, MAX_FOG_NOISE_DIM_2D);
    let cell_count = cells.clamp(1, dim);
    let hash = |x: u32, y: u32| -> f32 {
        let mut h = x.wrapping_mul(0x8da6_b343)
            ^ y.wrapping_mul(0xd816_3841)
            ^ seed.wrapping_mul(0xcb1a_b31f);
        h ^= h >> 13;
        h = h.wrapping_mul(0x5bd1_e995);
        h ^= h >> 15;
        #[allow(clippy::cast_precision_loss)]
        {
            ((h & 0xffff) as f32) / 65535.0
        }
    };
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    #[allow(clippy::cast_precision_loss)]
    let cell = (dim as f32) / (cell_count as f32);
    let byte_len = usize::try_from(u64::from(dim) * u64::from(dim) * 4).unwrap_or(0);
    let mut rgba8 = Vec::with_capacity(byte_len);
    for y in 0..dim {
        #[allow(clippy::cast_precision_loss)]
        let fy = ((y as f32) + 0.5) / cell;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y0 = (fy.floor() as u32) % cell_count;
        let y1 = (y0 + 1) % cell_count;
        let ty = smooth(fy.fract());
        for x in 0..dim {
            #[allow(clippy::cast_precision_loss)]
            let fx = ((x as f32) + 0.5) / cell;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let x0 = (fx.floor() as u32) % cell_count;
            let x1 = (x0 + 1) % cell_count;
            let tx = smooth(fx.fract());
            let top = hash(x0, y0) * (1.0 - tx) + hash(x1, y0) * tx;
            let bottom = hash(x0, y1) * (1.0 - tx) + hash(x1, y1) * tx;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let v = ((top * (1.0 - ty) + bottom * ty) * 255.0).round() as u8;
            rgba8.extend_from_slice(&[v, v, v, 255]);
        }
    }
    (dim, dim, rgba8)
}

/// WebGL2 (`GLSL ES 3.00`) and WebGPU portable arbitrary-`N` (`2 <= N <= 45`) dual-LUT trilinear
/// color-grading shader (`engine_render` `grade.wgsl` parity).
pub const GRADE_2D_WGSL: &str = r#"
struct GradeUniform {
    blend_strength_size_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> grade: GradeUniform;
@group(0) @binding(1) var src_scene: texture_2d<f32>;
@group(0) @binding(2) var lut_a: texture_2d<f32>;
@group(0) @binding(3) var lut_b: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct LutAxis {
    i0: i32,
    f: f32,
};

@vertex
fn vs_grade(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn lut_node(i: i32, n: i32) -> i32 {
    return (i * 510 + (n - 1)) / (2 * (n - 1));
}

fn lut_axis(v: i32, n: i32) -> LutAxis {
    let i0 = min(v * (n - 1) / 255, n - 2);
    let x0 = lut_node(i0, n);
    let x1 = lut_node(i0 + 1, n);
    var axis: LutAxis;
    axis.i0 = i0;
    axis.f = f32(v - x0) / f32(max(x1 - x0, 1));
    return axis;
}

fn lerp3(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    return a * (1.0 - t) + b * t;
}

fn load_a(r: i32, g: i32, b: i32, n: i32) -> vec3<f32> {
    return textureLoad(lut_a, vec2<i32>(b * n + r, g), 0).rgb;
}

fn load_b(r: i32, g: i32, b: i32, n: i32) -> vec3<f32> {
    return textureLoad(lut_b, vec2<i32>(b * n + r, g), 0).rgb;
}

fn sample_a(r: LutAxis, g: LutAxis, b: LutAxis, n: i32) -> vec3<f32> {
    let c00 = lerp3(load_a(r.i0, g.i0, b.i0, n), load_a(r.i0 + 1, g.i0, b.i0, n), r.f);
    let c10 = lerp3(load_a(r.i0, g.i0 + 1, b.i0, n), load_a(r.i0 + 1, g.i0 + 1, b.i0, n), r.f);
    let c01 = lerp3(load_a(r.i0, g.i0, b.i0 + 1, n), load_a(r.i0 + 1, g.i0, b.i0 + 1, n), r.f);
    let c11 = lerp3(load_a(r.i0, g.i0 + 1, b.i0 + 1, n), load_a(r.i0 + 1, g.i0 + 1, b.i0 + 1, n), r.f);
    return lerp3(lerp3(c00, c10, g.f), lerp3(c01, c11, g.f), b.f);
}

fn sample_b(r: LutAxis, g: LutAxis, b: LutAxis, n: i32) -> vec3<f32> {
    let c00 = lerp3(load_b(r.i0, g.i0, b.i0, n), load_b(r.i0 + 1, g.i0, b.i0, n), r.f);
    let c10 = lerp3(load_b(r.i0, g.i0 + 1, b.i0, n), load_b(r.i0 + 1, g.i0 + 1, b.i0, n), r.f);
    let c01 = lerp3(load_b(r.i0, g.i0, b.i0 + 1, n), load_b(r.i0 + 1, g.i0, b.i0 + 1, n), r.f);
    let c11 = lerp3(load_b(r.i0, g.i0 + 1, b.i0 + 1, n), load_b(r.i0 + 1, g.i0 + 1, b.i0 + 1, n), r.f);
    return lerp3(lerp3(c00, c10, g.f), lerp3(c01, c11, g.f), b.f);
}

@fragment
fn fs_grade(in: VsOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(max(textureDimensions(src_scene), vec2<u32>(1u)));
    let texel = clamp(vec2<i32>(floor(in.uv * vec2<f32>(size))), vec2<i32>(0), size - vec2<i32>(1));
    let src = textureLoad(src_scene, texel, 0);
    let v = vec3<i32>(floor(src.rgb * 255.0 + vec3<f32>(0.5)));
    let n = max(i32(round(grade.blend_strength_size_pad.z)), 2);
    let r = lut_axis(v.x, n);
    let g = lut_axis(v.y, n);
    let b = lut_axis(v.z, n);
    var graded = sample_a(r, g, b, n);
    let blend = clamp(grade.blend_strength_size_pad.x, 0.0, 1.0);
    if (blend > 0.0) {
        graded = lerp3(graded, sample_b(r, g, b, n), blend);
    }
    let strength = clamp(grade.blend_strength_size_pad.y, 0.0, 1.0);
    let mixed = lerp3(vec3<f32>(v) / 255.0, graded, strength);
    let bytes = floor(clamp(mixed, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + vec3<f32>(0.5));
    return vec4<f32>(bytes / 255.0, src.a);
}
"#;

/// WebGL2 (`GLSL ES 3.00`) and WebGPU portable 2D screen transition shader (`Fade`, `Wipe`,
/// `Mosaic`, `Flash`; `engine_render` `screen_effects.wgsl` parity using top-down `in.uv`).
pub const SCREEN_TRANSITION_2D_WGSL: &str = r#"
struct TransitionUniform {
    color: vec4<f32>,
    mode_strength_block_pad: vec4<f32>,
    rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> effect: TransitionUniform;
@group(0) @binding(1) var input_color: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_transition(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn source_pixel(pixel: vec2<i32>, lo: vec2<i32>, hi: vec2<i32>) -> vec4<f32> {
    return textureLoad(input_color, clamp(pixel, lo, hi), 0);
}

@fragment
fn fs_transition(in: VsOut) -> @location(0) vec4<f32> {
    let dim = vec2<i32>(max(textureDimensions(input_color), vec2<u32>(1u)));
    let pixel = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dim))), vec2<i32>(0), dim - vec2<i32>(1));
    let lo = vec2<i32>(effect.rect.xy);
    let span = max(vec2<i32>(effect.rect.zw), vec2<i32>(1));
    let hi = lo + span - vec2<i32>(1);
    let original = textureLoad(input_color, pixel, 0);
    if (pixel.x < lo.x || pixel.x > hi.x || pixel.y < lo.y || pixel.y > hi.y) {
        return original;
    }
    let uv = (vec2<f32>(pixel - lo) + vec2<f32>(0.5)) / vec2<f32>(span);
    let mode = i32(round(effect.mode_strength_block_pad.x));
    let strength = clamp(effect.mode_strength_block_pad.y, 0.0, 1.0);
    var amount = strength;
    var src = original;
    if (mode == 1) {
        amount = select(0.0, 1.0, uv.x < strength);
    } else if (mode == 2) {
        let cell = max(i32(round(strength * effect.mode_strength_block_pad.z)), 1);
        let snapped = lo + ((pixel - lo) / cell) * cell;
        src = source_pixel(snapped, lo, hi);
    }
    let t = amount * clamp(effect.color.a, 0.0, 1.0);
    let mixed = src.rgb * (1.0 - t) + effect.color.rgb * t;
    let bytes = floor(clamp(mixed, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + vec3<f32>(0.5));
    return vec4<f32>(bytes / 255.0, original.a);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GradeUniformGpu {
    pub(crate) blend_strength_size_pad: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct TransitionUniformGpu {
    pub(crate) color: [f32; 4],
    pub(crate) mode_strength_block_pad: [f32; 4],
    pub(crate) rect: [f32; 4],
}

pub(crate) struct GradeLutSlot2d {
    pub(crate) generation: u32,
    pub(crate) live: Option<(TextureHandle, u32)>,
}

pub(crate) struct Look2dGpuResources {
    pub(crate) snapshot_tex: TextureHandle,
    pub(crate) grade_ubo: BufferHandle,
    pub(crate) grade_bgl: BindGroupLayoutHandle,
    pub(crate) grade_shader: ShaderHandle,
    pub(crate) grade_pipe: RenderPipelineHandle,
    pub(crate) grade_bgs: BTreeMap<(u32, u32), BindGroupHandle>,
    pub(crate) trans_ubo: BufferHandle,
    pub(crate) trans_bgl: BindGroupLayoutHandle,
    pub(crate) trans_bg: BindGroupHandle,
    pub(crate) trans_shader: ShaderHandle,
    pub(crate) trans_pipe: RenderPipelineHandle,
}

impl Look2dGpuResources {
    pub(crate) fn new(gpu: &mut GpuDevice, width: u32, height: u32) -> Result<Self, GpuError> {
        let snapshot_tex = gpu.create_texture(&TextureDesc {
            label: "renderer2d_look_snapshot".to_owned(),
            width: width.max(1),
            height: height.max(1),
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;

        let grade_ubo = match gpu.create_buffer(&BufferDesc {
            label: "renderer2d_grade_ubo".to_owned(),
            size_bytes: 16,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        }) {
            Ok(b) => b,
            Err(e) => {
                let _ = gpu.destroy_texture(snapshot_tex);
                return Err(e);
            }
        };

        let grade_bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "renderer2d_grade_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
            ],
        }) {
            Ok(l) => l,
            Err(e) => {
                let _ = gpu.destroy_buffer(grade_ubo);
                let _ = gpu.destroy_texture(snapshot_tex);
                return Err(e);
            }
        };

        let grade_shader = match gpu.create_shader(&ShaderDesc {
            label: "renderer2d_grade_wgsl".to_owned(),
            wgsl: GRADE_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(e) => {
                let _ = gpu.destroy_bind_group_layout(grade_bgl);
                let _ = gpu.destroy_buffer(grade_ubo);
                let _ = gpu.destroy_texture(snapshot_tex);
                return Err(e);
            }
        };

        let grade_pipe = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_grade_pipe".to_owned(),
            shader: grade_shader,
            vertex_entry: "vs_grade".to_owned(),
            fragment_entry: Some("fs_grade".to_owned()),
            bind_group_layouts: vec![grade_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_shader(grade_shader);
                let _ = gpu.destroy_bind_group_layout(grade_bgl);
                let _ = gpu.destroy_buffer(grade_ubo);
                let _ = gpu.destroy_texture(snapshot_tex);
                return Err(e);
            }
        };

        let trans_ubo = match gpu.create_buffer(&BufferDesc {
            label: "renderer2d_transition_ubo".to_owned(),
            size_bytes: 48,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        }) {
            Ok(b) => b,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(grade_pipe);
                let _ = gpu.destroy_shader(grade_shader);
                let _ = gpu.destroy_bind_group_layout(grade_bgl);
                let _ = gpu.destroy_buffer(grade_ubo);
                let _ = gpu.destroy_texture(snapshot_tex);
                return Err(e);
            }
        };

        let trans_bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "renderer2d_transition_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
            ],
        }) {
            Ok(l) => l,
            Err(e) => {
                let _ = gpu.destroy_buffer(trans_ubo);
                let _ = gpu.destroy_render_pipeline(grade_pipe);
                let _ = gpu.destroy_shader(grade_shader);
                let _ = gpu.destroy_bind_group_layout(grade_bgl);
                let _ = gpu.destroy_buffer(grade_ubo);
                let _ = gpu.destroy_texture(snapshot_tex);
                return Err(e);
            }
        };

        let trans_bg = match Self::build_trans_bg(gpu, trans_bgl, trans_ubo, snapshot_tex) {
            Ok(bg) => bg,
            Err(e) => {
                let _ = gpu.destroy_bind_group_layout(trans_bgl);
                let _ = gpu.destroy_buffer(trans_ubo);
                let _ = gpu.destroy_render_pipeline(grade_pipe);
                let _ = gpu.destroy_shader(grade_shader);
                let _ = gpu.destroy_bind_group_layout(grade_bgl);
                let _ = gpu.destroy_buffer(grade_ubo);
                let _ = gpu.destroy_texture(snapshot_tex);
                return Err(e);
            }
        };

        let trans_shader = match gpu.create_shader(&ShaderDesc {
            label: "renderer2d_transition_wgsl".to_owned(),
            wgsl: SCREEN_TRANSITION_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(e) => {
                let _ = gpu.destroy_bind_group(trans_bg);
                let _ = gpu.destroy_bind_group_layout(trans_bgl);
                let _ = gpu.destroy_buffer(trans_ubo);
                let _ = gpu.destroy_render_pipeline(grade_pipe);
                let _ = gpu.destroy_shader(grade_shader);
                let _ = gpu.destroy_bind_group_layout(grade_bgl);
                let _ = gpu.destroy_buffer(grade_ubo);
                let _ = gpu.destroy_texture(snapshot_tex);
                return Err(e);
            }
        };

        let trans_pipe = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_transition_pipe".to_owned(),
            shader: trans_shader,
            vertex_entry: "vs_transition".to_owned(),
            fragment_entry: Some("fs_transition".to_owned()),
            bind_group_layouts: vec![trans_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_shader(trans_shader);
                let _ = gpu.destroy_bind_group(trans_bg);
                let _ = gpu.destroy_bind_group_layout(trans_bgl);
                let _ = gpu.destroy_buffer(trans_ubo);
                let _ = gpu.destroy_render_pipeline(grade_pipe);
                let _ = gpu.destroy_shader(grade_shader);
                let _ = gpu.destroy_bind_group_layout(grade_bgl);
                let _ = gpu.destroy_buffer(grade_ubo);
                let _ = gpu.destroy_texture(snapshot_tex);
                return Err(e);
            }
        };

        Ok(Self {
            snapshot_tex,
            grade_ubo,
            grade_bgl,
            grade_shader,
            grade_pipe,
            grade_bgs: BTreeMap::new(),
            trans_ubo,
            trans_bgl,
            trans_bg,
            trans_shader,
            trans_pipe,
        })
    }

    fn build_trans_bg(
        gpu: &mut GpuDevice,
        bgl: BindGroupLayoutHandle,
        ubo: BufferHandle,
        snapshot_tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        gpu.create_bind_group(&BindGroupDesc {
            label: "renderer2d_transition_bg".to_owned(),
            layout: bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(snapshot_tex),
                },
            ],
        })
    }

    pub(crate) fn grade_bind_group_for_pair(
        &mut self,
        gpu: &mut GpuDevice,
        key: (u32, u32),
        lut_a_tex: TextureHandle,
        lut_b_tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        if let Some(&bg) = self.grade_bgs.get(&key) {
            return Ok(bg);
        }
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "renderer2d_grade_bg".to_owned(),
            layout: self.grade_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: self.grade_ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(self.snapshot_tex),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Texture(lut_a_tex),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Texture(lut_b_tex),
                },
            ],
        })?;
        self.grade_bgs.insert(key, bg);
        Ok(bg)
    }

    pub(crate) fn invalidate_lut_slot(&mut self, gpu: &mut GpuDevice, slot: u32) {
        let keys: Vec<(u32, u32)> = self
            .grade_bgs
            .keys()
            .copied()
            .filter(|&(a, b)| a == slot || b == slot)
            .collect();
        for k in keys {
            if let Some(bg) = self.grade_bgs.remove(&k) {
                let _ = gpu.destroy_bind_group(bg);
            }
        }
    }

    pub(crate) fn resize(
        &mut self,
        gpu: &mut GpuDevice,
        new_w: u32,
        new_h: u32,
    ) -> Result<(), GpuError> {
        let new_tex = gpu.create_texture(&TextureDesc {
            label: "renderer2d_look_snapshot".to_owned(),
            width: new_w.max(1),
            height: new_h.max(1),
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        let new_trans_bg = match Self::build_trans_bg(gpu, self.trans_bgl, self.trans_ubo, new_tex)
        {
            Ok(bg) => bg,
            Err(e) => {
                let _ = gpu.destroy_texture(new_tex);
                return Err(e);
            }
        };
        for (_, bg) in std::mem::take(&mut self.grade_bgs) {
            gpu.destroy_bind_group(bg)?;
        }
        let old_trans_bg = std::mem::replace(&mut self.trans_bg, new_trans_bg);
        let old_tex = std::mem::replace(&mut self.snapshot_tex, new_tex);
        gpu.destroy_bind_group(old_trans_bg)?;
        gpu.destroy_texture(old_tex)?;
        Ok(())
    }

    pub(crate) fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        for (_, bg) in self.grade_bgs {
            gpu.destroy_bind_group(bg)?;
        }
        gpu.destroy_render_pipeline(self.trans_pipe)?;
        gpu.destroy_shader(self.trans_shader)?;
        gpu.destroy_bind_group(self.trans_bg)?;
        gpu.destroy_bind_group_layout(self.trans_bgl)?;
        gpu.destroy_buffer(self.trans_ubo)?;
        gpu.destroy_render_pipeline(self.grade_pipe)?;
        gpu.destroy_shader(self.grade_shader)?;
        gpu.destroy_bind_group_layout(self.grade_bgl)?;
        gpu.destroy_buffer(self.grade_ubo)?;
        gpu.destroy_texture(self.snapshot_tex)?;
        Ok(())
    }
}
