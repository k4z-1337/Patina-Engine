//! `ADR-0007` 2.5D CPU lighting & tie-margin oracle (`contact`, `occlusion`, `receive`,
//! `SpotLampRig2d`, `SpriteEmissive2d`, `LitMode2d`, and `LitSurface2d`), achieving bit-exact
//! parity with `engine_render::lighting::{components, cpu}` while staying `wgpu`-free,
//! `glam`-free, `#![forbid(unsafe_code)]`, and pointer-width clean.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::light_proxy2d::{
    CARD_NORMAL_2D, ExitGroup2d, LightingSettings2d, PaintedLightingRig2d, PartShape2d,
    PointLampRig2d, ProxyPart2d, ShadeIn2d, ShadeOut2d, UP_NORMAL_2D, band_2d, dot3_2d, e_ref_2d,
    exit_height_2d, light_band_2d, luma709_2d, np_clip_2d, np_max_2d, np_min_2d, part_aabb_2d,
    part_interval_2d, reconstruct_proxy_2d, sky_term_2d, srgb_decode_2d, srgb_encode_2d,
    srgb_tables_2d, unit_tint_2d, wrap_2d,
};
use crate::shadow2d::{ShadowSettings2d, pillow_ellipse_rows_2d};
use crate::sort_key::RenderLayer2d;
use crate::world_space::from_plane_2d;

/// A geometry decision within this world-pixel distance of flipping is flagged as a tie (`ADR-0007` §10).
pub const TIE_EPS_GEOM_PX_2D: f32 = 1.0 / 1024.0;

/// A band, light-band, AO-band, or sRGB encode decision within this many steps of flipping is a tie.
pub const TIE_EPS_BAND_2D: f32 = 1.0 / 4096.0;

/// Occlusion-map depth steps per world pixel (`16`-bit depth at `1/16` px).
pub const ZMAX_STEPS_PER_PX_2D: f32 = 16.0;

/// Uniform chord samples per carved part and ground texel (`ADR-0007` §4).
pub const N_CHORD_2D: u32 = 8;

/// Policy cap on CPU contact/occlusion map cell count (`4096 × 4096 = 16,777,216` cells) enforced in `u64`
/// before narrowing to `usize`.
pub const MAX_OCCLUSION_MAP_CELLS_2D: u64 = 16_777_216;

#[inline]
fn normalize_guarded_2d(v: [f32; 3], floor: f32) -> [f32; 3] {
    let len = dot3_2d(v, v).sqrt();
    let m = np_max_2d(len, floor);
    [v[0] / m, v[1] / m, v[2] / m]
}

#[inline]
fn clamp_f64_to_i32(v: f64) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
    }
}

/// Half-open integer rectangle `x0..x1 × y0..y1` in world pixels (`engine_render::lighting::cpu::IRect` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IRect2d {
    /// Inclusive left X bound in world pixels.
    pub x0: i32,
    /// Inclusive top Y bound in world pixels.
    pub y0: i32,
    /// Exclusive right X bound in world pixels.
    pub x1: i32,
    /// Exclusive bottom Y bound in world pixels.
    pub y1: i32,
}

impl IRect2d {
    /// Constructs a half-open integer rectangle `x0..x1 × y0..y1`.
    #[must_use]
    pub const fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    /// Width `(x1 - x0).max(0)` computed in `i64` without overflow.
    #[must_use]
    pub fn width(&self) -> u32 {
        let span = (i64::from(self.x1) - i64::from(self.x0)).max(0);
        u32::try_from(span).unwrap_or(u32::MAX)
    }

    /// Height `(y1 - y0).max(0)` computed in `i64` without overflow.
    #[must_use]
    pub fn height(&self) -> u32 {
        let span = (i64::from(self.y1) - i64::from(self.y0)).max(0);
        u32::try_from(span).unwrap_or(u32::MAX)
    }

    /// Total cell count `width * height` in `u64`.
    #[must_use]
    pub fn cell_count_u64(&self) -> u64 {
        u64::from(self.width()) * u64::from(self.height())
    }

    /// Row-major index of texel `(x, y)`, or `None` when outside `self` or beyond `usize`.
    #[must_use]
    pub fn index(&self, x: i64, y: i64) -> Option<usize> {
        let x0 = i64::from(self.x0);
        let y0 = i64::from(self.y0);
        let x1 = i64::from(self.x1);
        let y1 = i64::from(self.y1);
        if x < x0 || y < y0 || x >= x1 || y >= y1 {
            return None;
        }
        let w = u64::try_from(x1 - x0).ok()?;
        let dx = u64::try_from(x - x0).ok()?;
        let dy = u64::try_from(y - y0).ok()?;
        let idx_u64 = dy.checked_mul(w)?.checked_add(dx)?;
        usize::try_from(idx_u64).ok()
    }
}

// ============================================================================
// Components: LightAnchor2d, LightHeight2d, LightGlow2d, SpotLampRig2d,
//             LitMode2d, LitSurface2d, EmissiveRect2d, SpriteEmissive2d
// ============================================================================

/// Where a light's 2D world-plane position sits relative to its 3D `(X, Y, H)` center
/// (`engine_render::lighting::LightAnchor` parity).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightAnchor2d {
    /// Entity position is where the light **appears** on screen: `center = from_plane_2d(pos, height) = [x, y + height, height]`.
    #[default]
    Screen,
    /// Entity position is the ground point directly beneath the light: `center = [x, y, height]`.
    Ground,
}

/// Height `H` and anchor mode of a local 2D point/spot light (`engine_render::lighting::LightHeight` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightHeight2d {
    /// Height in world pixels above the ground plane.
    pub height: f32,
    /// Screen vs ground anchor semantics.
    pub anchor: LightAnchor2d,
}

impl LightHeight2d {
    /// `height` above the point where the light appears on the 2D plane ([`LightAnchor2d::Screen`]).
    #[must_use]
    pub const fn screen(height: f32) -> Self {
        Self {
            height,
            anchor: LightAnchor2d::Screen,
        }
    }

    /// `height` above the entity position treated as a ground point ([`LightAnchor2d::Ground`]).
    #[must_use]
    pub const fn ground(height: f32) -> Self {
        Self {
            height,
            anchor: LightAnchor2d::Ground,
        }
    }

    /// Resolves the 3D `(X, Y, H)` lighting-space center for an entity at 2D plane position `plane_pos`.
    #[must_use]
    pub const fn center(&self, plane_pos: [f32; 2]) -> [f32; 3] {
        match self.anchor {
            LightAnchor2d::Screen => from_plane_2d(plane_pos, self.height),
            LightAnchor2d::Ground => [plane_pos[0], plane_pos[1], self.height],
        }
    }
}

/// Visible post-grade halo parameters for a local light source (`engine_render::lighting::LightGlow` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightGlow2d {
    /// Halo intensity (`0.55` default).
    pub intensity: f32,
    /// Halo radius in world pixels (`9.0` default).
    pub radius: f32,
    /// Radial quantization bands (`>= 1`, `3` default).
    pub bands: u32,
}

impl Default for LightGlow2d {
    fn default() -> Self {
        Self {
            intensity: 0.55,
            radius: 9.0,
            bands: 3,
        }
    }
}

impl LightGlow2d {
    /// Creates a `3`-band halo of `radius` world pixels at `intensity`.
    #[must_use]
    pub fn new(intensity: f32, radius: f32) -> Self {
        Self {
            intensity,
            radius,
            ..Self::default()
        }
    }

    /// Sets [`Self::bands`], clamping `0` up to `1`.
    #[must_use]
    pub fn with_bands(mut self, bands: u32) -> Self {
        self.bands = bands.max(1);
        self
    }
}

/// Spot light in 3D `(X, Y, H)` lighting space with cubic Hermite cone falloff
/// (`ADR-0007` §2 & `irradiance.wgsl` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpotLampRig2d {
    /// Position `[X, Y, H]` in world pixels.
    pub pos: [f32; 3],
    /// Unit cone axis pointing **away** from the light source in `(X, Y, H)`.
    pub dir: [f32; 3],
    /// Linear RGB color.
    pub color: [f32; 3],
    /// Linear intensity multiplier.
    pub intensity: f32,
    /// Radial falloff radius in world pixels.
    pub radius: f32,
    /// Radial quantization bands (`>= 1`).
    pub bands: u32,
    /// Cosine of inner full-strength half-angle.
    pub cos_inner: f32,
    /// Cosine of outer cutoff half-angle (`cos_outer <= cos_inner`).
    pub cos_outer: f32,
}

impl SpotLampRig2d {
    /// Constructs a [`SpotLampRig2d`] from inner/outer cone half-angles `cone_deg = [inner_deg, outer_deg]`
    /// in degrees (`[20.0, 30.0]` default on `SpotLight`).
    #[must_use]
    pub fn from_degrees(
        pos: [f32; 3],
        dir: [f32; 3],
        color: [f32; 3],
        intensity: f32,
        radius: f32,
        bands: u32,
        cone_deg: [f32; 2],
    ) -> Self {
        let [inner_deg, outer_deg] = cone_deg;
        let dx = f64::from(dir[0]);
        let dy = f64::from(dir[1]);
        let dz = f64::from(dir[2]);
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let unit_dir = if len.is_finite() && len > 1e-12 {
            [(dx / len) as f32, (dy / len) as f32, (dz / len) as f32]
        } else {
            [0.0, 0.0, -1.0]
        };
        let outer_clamped = if outer_deg.is_finite() {
            f64::from(outer_deg).clamp(0.0, 180.0)
        } else {
            30.0
        };
        let inner_clamped = if inner_deg.is_finite() {
            f64::from(inner_deg).clamp(0.0, outer_clamped)
        } else {
            20.0_f64.min(outer_clamped)
        };
        #[allow(clippy::cast_possible_truncation)]
        let cos_inner = inner_clamped.to_radians().cos() as f32;
        #[allow(clippy::cast_possible_truncation)]
        let cos_outer = outer_clamped.to_radians().cos() as f32;
        Self {
            pos,
            dir: unit_dir,
            color,
            intensity,
            radius,
            bands: bands.max(1),
            cos_inner,
            cos_outer,
        }
    }

    /// Evaluates smooth Hermite cone attenuation for unit vector `toward_light_l` (pointing from
    /// receiver texel toward the light, matching `irradiance.wgsl`).
    #[must_use]
    pub fn cone_attenuation(&self, toward_light_l: [f32; 3]) -> f32 {
        let neg_l = [-toward_light_l[0], -toward_light_l[1], -toward_light_l[2]];
        let cosine = dot3_2d(neg_l, self.dir);
        if self.cos_inner <= self.cos_outer + 1e-5 {
            if cosine >= self.cos_outer { 1.0 } else { 0.0 }
        } else {
            let t = np_clip_2d(
                (cosine - self.cos_outer) / (self.cos_inner - self.cos_outer),
                0.0,
                1.0,
            );
            t * t * (3.0 - 2.0 * t)
        }
    }
}

/// How a 2D sprite receives lighting (`engine_render::lighting::LitMode` parity).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LitMode2d {
    /// Automatically resolved from [`RenderLayer2d`] and proxy presence via [`Self::resolve`].
    #[default]
    Auto,
    /// Flat receiver at [`LitSurface2d::base_height`] with [`UP_NORMAL_2D`].
    Ground,
    /// Upright card receiver (`H = max(0, -sy)`, [`CARD_NORMAL_2D`]).
    Card,
    /// 2.5D height and normal reconstructed from [` crate::light_proxy2d::LightProxy2d`].
    Proxy,
    /// Lit by `N·L` against an up-facing reference (`E_ref(UP)`).
    Absolute,
    /// Unlit (`ratio = 1`, never darkened).
    Unlit,
}

impl LitMode2d {
    /// Resolves effective [`LitMode2d`] (never returns [`LitMode2d::Auto`]; explicit `Proxy`
    /// without a proxy falls back to `Card`).
    #[must_use]
    pub fn resolve(
        self,
        layer: RenderLayer2d,
        has_proxy: bool,
        settings: &LightingSettings2d,
    ) -> Self {
        match self {
            Self::Auto if layer < settings.ground_layers_below => Self::Ground,
            Self::Auto if layer >= settings.unlit_from => Self::Unlit,
            Self::Auto | Self::Proxy if has_proxy => Self::Proxy,
            Self::Auto | Self::Proxy => Self::Card,
            other => other,
        }
    }
}

/// Per-sprite receiver surface settings (`engine_render::lighting::LitSurface` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LitSurface2d {
    /// Requested lighting mode.
    pub mode: LitMode2d,
    /// Ground height `H` in world pixels for [`LitMode2d::Ground`] receivers (raised floors).
    pub base_height: f32,
    /// Minimum directional visibility (`0.0..=1.0`) keeping shadowed actors readable.
    pub readability_floor: f32,
}

impl Default for LitSurface2d {
    fn default() -> Self {
        Self {
            mode: LitMode2d::Auto,
            base_height: 0.0,
            readability_floor: 0.0,
        }
    }
}

impl LitSurface2d {
    /// Creates a [`LitSurface2d`] with `mode`, `base_height = 0.0`, and `readability_floor = 0.0`.
    #[must_use]
    pub fn new(mode: LitMode2d) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }

    /// Sets [`Self::base_height`].
    #[must_use]
    pub const fn with_base_height(mut self, base_height: f32) -> Self {
        self.base_height = base_height;
        self
    }

    /// Sets [`Self::readability_floor`].
    #[must_use]
    pub const fn with_readability_floor(mut self, floor: f32) -> Self {
        self.readability_floor = floor;
        self
    }
}

/// Half-open rectangle `min.x..max.x × min.y..max.y` in world pixels relative to the sprite pivot
/// in the unflipped frame (`engine_render::lighting::EmissiveRect` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EmissiveRect2d {
    /// Inclusive `[x_min, y_min]` offset from pivot in world pixels.
    pub min: [i32; 2],
    /// Exclusive `[x_max, y_max]` offset from pivot in world pixels.
    pub max: [i32; 2],
}

impl EmissiveRect2d {
    /// Constructs a half-open [`EmissiveRect2d`].
    #[must_use]
    pub const fn new(min: [i32; 2], max: [i32; 2]) -> Self {
        Self { min, max }
    }

    /// Half-open containment of a world-pixel offset `[x, y]` from the pivot.
    #[must_use]
    pub fn contains(&self, offset: [f32; 2]) -> bool {
        #[allow(clippy::cast_precision_loss)]
        let (min_x, min_y, max_x, max_y) = (
            self.min[0] as f32,
            self.min[1] as f32,
            self.max[0] as f32,
            self.max[1] as f32,
        );
        min_x <= offset[0] && offset[0] < max_x && min_y <= offset[1] && offset[1] < max_y
    }
}

/// Self-lit regions of a sprite (`engine_render::lighting::SpriteEmissive` parity; `ADR-0007` §2).
#[derive(Debug, Clone, PartialEq)]
pub struct SpriteEmissive2d {
    /// Half-open world-pixel rectangles relative to the sprite pivot.
    pub rects: Arc<[EmissiveRect2d]>,
    /// Emissive multiplier (`e = strength * lamp_scale`, `1.0` default).
    pub strength: f32,
    /// Optional sRGB tint `[r, g, b]` (`None` selects the untinted ratio floor rule).
    pub tint_srgb: Option<[u8; 3]>,
    /// World pixels per texture texel (`1.0` default; `0.5` for `2×` HD art).
    pub texel_scale: f32,
}

impl SpriteEmissive2d {
    /// Creates a [`SpriteEmissive2d`] with `strength = 1.0`, `tint_srgb = None`, and `texel_scale = 1.0`.
    #[must_use]
    pub fn new(rects: impl Into<Arc<[EmissiveRect2d]>>) -> Self {
        Self {
            rects: rects.into(),
            strength: 1.0,
            tint_srgb: None,
            texel_scale: 1.0,
        }
    }

    /// Sets [`Self::strength`].
    #[must_use]
    pub const fn with_strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }

    /// Sets [`Self::tint_srgb`].
    #[must_use]
    pub const fn with_tint_srgb(mut self, tint_srgb: [u8; 3]) -> Self {
        self.tint_srgb = Some(tint_srgb);
        self
    }

    /// Sets [`Self::texel_scale`].
    #[must_use]
    pub const fn with_texel_scale(mut self, texel_scale: f32) -> Self {
        self.texel_scale = texel_scale;
        self
    }

    /// Tests whether texture texel `texel_offset = [col - pivot.x, row - pivot.y]` (unflipped frame)
    /// lies inside any emissive rectangle after scaling by `texel_scale`.
    #[must_use]
    pub fn contains_texel(&self, texel_offset: [i32; 2]) -> bool {
        if !self.texel_scale.is_finite() || self.texel_scale <= 0.0 {
            return false;
        }
        let scale_d = f64::from(self.texel_scale);
        let ox = f64::from(texel_offset[0]) * scale_d;
        let oy = f64::from(texel_offset[1]) * scale_d;
        if !ox.is_finite() || !oy.is_finite() {
            return false;
        }
        #[allow(clippy::cast_possible_truncation)]
        let offset = [ox as f32, oy as f32];
        offset[0].is_finite()
            && offset[1].is_finite()
            && self.rects.iter().any(|r| r.contains(offset))
    }
}

/// Opaque occluder group key shared across multi-sprite composite objects (such as split tree trunks
/// and canopies) so card texels never shadow their own composite object (`ADR-0007` §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LightGroup2d(pub u32);

// ============================================================================
// Exact Margin Helpers & Extended Shade (Point + Spot Lamps)
// ============================================================================

/// Forward ray coverage `(hit, max(t0, 0), t1)` preserving `max(t0, 0)` even on a miss
/// (`engine_render::lighting::cpu::shapes::part_cover_raw` parity).
#[must_use]
pub fn part_cover_raw_2d(shape: &PartShape2d, o: [f32; 3], d: [f32; 3]) -> (bool, f32, f32) {
    let iv = part_interval_2d(shape, o, d);
    let t0c = np_max_2d(iv.t0, 0.0);
    (iv.hit && iv.t1 >= t0c, t0c, iv.t1)
}

/// Distance of linear value `v` to the nearest sRGB half-step threshold around byte `b`, measured in
/// units of the local threshold spacing (`engine_render::lighting::cpu::srgb::encode_margin` parity).
#[must_use]
pub fn encode_margin_2d(v: f32, b: u8) -> f32 {
    let thr = &srgb_tables_2d().thresholds;
    let at = |i: i64| {
        let clamped = usize::try_from(i.clamp(0, 254)).unwrap_or(0);
        thr[clamped]
    };
    let bi = i64::from(b);
    let lo = at(bi - 1);
    let hi = at(bi);
    let sp_lo = if bi >= 2 { lo - at(bi - 2) } else { thr[0] };
    let sp_hi = if bi <= 253 { at(bi + 1) - hi } else { hi - lo };
    let m_lo = if bi > 0 {
        (v - lo) / np_max_2d(sp_lo, 1e-12)
    } else {
        f32::INFINITY
    };
    let m_hi = if bi < 255 {
        (hi - v) / np_max_2d(sp_hi, 1e-12)
    } else {
        f32::INFINITY
    };
    np_min_2d(m_lo, m_hi)
}

/// Distance of unclamped `u * s` to the nearest ceiling step `k in 0..s-1` in band steps
/// (`engine_render::lighting::cpu::shade::band_margin` parity).
#[inline]
#[must_use]
pub fn band_margin_2d(u: f32, s: u32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let y = u * (s as f32);
    #[allow(clippy::cast_precision_loss)]
    let hi = (s.max(1) - 1) as f32;
    let k = np_clip_2d(y.round_ties_even(), 0.0, hi);
    (y - k).abs()
}

/// Margin of [`light_band_2d`]'s ceiling step (`|yb - kb|` with `yb = (1 - dist / max(radius, 1e-4)) * bands`;
/// `engine_render::lighting::cpu::shade::light_band_margin` parity).
#[inline]
#[must_use]
pub fn light_band_margin_2d(dist: f32, radius: f32, bands: u32) -> f32 {
    let b = bands.max(1);
    #[allow(clippy::cast_precision_loss)]
    let bf = b as f32;
    #[allow(clippy::cast_precision_loss)]
    let hi = (b - 1) as f32;
    let yb = (1.0 - dist / np_max_2d(radius, 1e-4)) * bf;
    let kb = np_clip_2d(yb.round_ties_even(), 0.0, hi);
    (yb - kb).abs()
}

/// Combined [`ShadeOut2d`] and per-term tie-oracle margins (`ADR-0007` §10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadeMargins2d {
    /// Shaded output bytes, passthrough flag, ratio, linear RGB, and lamp share.
    pub shade: ShadeOut2d,
    /// Minimum directional sun-band ceiling margin.
    pub band_margin: f32,
    /// Minimum point/spot lamp band ceiling margin.
    pub lamp_margin: f32,
    /// Contact sky-AO band ceiling margin (`+∞` outside contact ellipses).
    pub ao_margin: f32,
    /// Minimum sRGB half-step threshold margin across R, G, B (`+∞` on passthrough).
    pub encode_margin: f32,
}

/// Evaluates `ADR-0007` §2 painted-art shading with tie margins and optional [`SpotLampRig2d`]
/// cone lights (`engine_render::lighting::cpu::shade::shade` + `irradiance.wgsl` spot parity).
#[must_use]
pub fn shade_painted_art_with_margins_2d(
    i: &ShadeIn2d<'_>,
    rig: &PaintedLightingRig2d,
    point_lamps: &[PointLampRig2d],
    spot_lamps: &[SpotLampRig2d],
    settings: &LightingSettings2d,
) -> ShadeMargins2d {
    let clean_n = if i.n.iter().all(|v| v.is_finite()) {
        i.n
    } else {
        UP_NORMAL_2D
    };
    let clean_p = i.p.map(|v| if v.is_finite() { v } else { 0.0 });
    let clean_h = if i.h.is_finite() { i.h } else { 0.0 };
    let clean_wrap = if i.wrap.is_finite() { i.wrap } else { 0.5 };
    let clean_emissive = if i.emissive.is_finite() {
        i.emissive.max(0.0)
    } else {
        0.0
    };
    let clean_floor = if i.floor.is_finite() {
        i.floor.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let clean_tint = i
        .tint_unit
        .map(|t| t.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 }));
    let sb = settings.sun_bands.max(1);
    let wrap_denom = (1.0 + clean_wrap).max(1e-6);
    let mut e_dir = [0.0_f32; 3];
    let mut bmarg = f32::INFINITY;
    for (k, l) in rig.lights.iter().enumerate() {
        let raw_v = i.vis.get(k).copied().unwrap_or(1.0);
        let v = if raw_v.is_finite() {
            raw_v.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let ve = if clean_floor > 0.0 {
            np_max_2d(v, clean_floor)
        } else {
            v
        };
        let ndl = dot3_2d(clean_n, l.l);
        let vb = ve * band_2d(wrap_2d(ndl, clean_wrap), sb);
        for (ec, ci) in e_dir.iter_mut().zip(l.ci) {
            *ec += ci * vb;
        }
        bmarg = np_min_2d(bmarg, band_margin_2d((ndl + clean_wrap) / wrap_denom, sb));
    }

    let ao = settings.ao;
    let reach_safe = if ao.reach.is_finite() {
        ao.reach.max(1e-4)
    } else {
        7.75
    };
    let ao_str = if ao.strength.is_finite() {
        ao.strength.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let hu = 1.0 - clean_h / reach_safe;
    let ao_t = if i.ao_contact && ao_str > 0.0 {
        ao_str * band_2d(np_max_2d(0.0, hu), ao.bands)
    } else {
        0.0
    };
    let ao_margin = if i.ao_contact {
        band_margin_2d(hu, ao.bands)
    } else {
        f32::INFINITY
    };
    let sky = sky_term_2d(&rig.sky, clean_n);
    let one_minus_ao = 1.0 - ao_t;
    let e_env = [
        e_dir[0] + sky[0] * one_minus_ao,
        e_dir[1] + sky[1] * one_minus_ao,
        e_dir[2] + sky[2] * one_minus_ao,
    ];

    let mut e_l = [0.0_f32; 3];
    let mut reach = false;
    let mut lamp_margin = f32::INFINITY;
    let g = if rig.lamp_scale.is_finite() {
        rig.lamp_scale.max(0.0)
    } else {
        0.0
    };
    if g > 0.0 {
        for lt in point_lamps {
            let dv = [
                lt.pos[0] - clean_p[0],
                lt.pos[1] - clean_p[1],
                lt.pos[2] - clean_p[2],
            ];
            let dist = dot3_2d(dv, dv).sqrt();
            let lb = light_band_2d(dist, lt.radius, lt.bands);
            lamp_margin = np_min_2d(lamp_margin, light_band_margin_2d(dist, lt.radius, lt.bands));
            if lb <= 0.0 {
                continue;
            }
            let dm = np_max_2d(dist, 1e-6);
            let l = [dv[0] / dm, dv[1] / dm, dv[2] / dm];
            let ndl = dot3_2d(clean_n, l);
            lamp_margin = np_min_2d(
                lamp_margin,
                band_margin_2d((ndl + clean_wrap) / wrap_denom, sb),
            );
            let lbb = lb * band_2d(wrap_2d(ndl, clean_wrap), sb);
            for (ec, col) in e_l.iter_mut().zip(lt.color) {
                *ec += ((g * col) * lt.intensity) * lbb;
            }
            reach = true;
        }
        for sp in spot_lamps {
            let dv = [
                sp.pos[0] - clean_p[0],
                sp.pos[1] - clean_p[1],
                sp.pos[2] - clean_p[2],
            ];
            let dist = dot3_2d(dv, dv).sqrt();
            let lb = light_band_2d(dist, sp.radius, sp.bands);
            lamp_margin = np_min_2d(lamp_margin, light_band_margin_2d(dist, sp.radius, sp.bands));
            if lb <= 0.0 {
                continue;
            }
            let dm = np_max_2d(dist, 1e-6);
            let l = [dv[0] / dm, dv[1] / dm, dv[2] / dm];
            let cone = sp.cone_attenuation(l);
            if cone <= 0.0 {
                continue;
            }
            let ndl = dot3_2d(clean_n, l);
            lamp_margin = np_min_2d(
                lamp_margin,
                band_margin_2d((ndl + clean_wrap) / wrap_denom, sb),
            );
            let lbb = (lb * cone) * band_2d(wrap_2d(ndl, clean_wrap), sb);
            for (ec, col) in e_l.iter_mut().zip(sp.color) {
                *ec += ((g * col) * sp.intensity) * lbb;
            }
            reach = true;
        }
    }

    let e = [e_env[0] + e_l[0], e_env[1] + e_l[1], e_env[2] + e_l[2]];
    let er = e_ref_2d(
        &rig.reference,
        if i.relative { clean_n } else { UP_NORMAL_2D },
        clean_wrap,
        sb,
    );
    let clean_exp = if rig.exposure.is_finite() && rig.exposure > 0.0 {
        rig.exposure
    } else {
        1.0
    };
    let den = [er[0] * clean_exp, er[1] * clean_exp, er[2] * clean_exp];
    let max_gain = if settings.max_gain.is_finite() {
        settings.max_gain.max(0.0)
    } else {
        4.0
    };
    let safe_ratio = |num: f32, d: f32| -> f32 {
        if !num.is_finite() || num <= 0.0 {
            0.0
        } else if d.is_finite() && d > 0.0 {
            np_min_2d(num / d, max_gain)
        } else {
            max_gain
        }
    };
    let r0 = [
        safe_ratio(e[0], den[0]),
        safe_ratio(e[1], den[1]),
        safe_ratio(e[2], den[2]),
    ];
    let a = [
        srgb_decode_2d(i.albedo[0]),
        srgb_decode_2d(i.albedo[1]),
        srgb_decode_2d(i.albedo[2]),
    ];
    let clean_tint_gain = if settings.emissive_tint_gain.is_finite() {
        settings.emissive_tint_gain.max(0.0)
    } else {
        1.0
    };
    let (ratio, lin, e_mix, emis_ok) = match clean_tint {
        None => {
            let ratio = [
                np_max_2d(r0[0], clean_emissive),
                np_max_2d(r0[1], clean_emissive),
                np_max_2d(r0[2], clean_emissive),
            ];
            (
                ratio,
                [a[0] * ratio[0], a[1] * ratio[1], a[2] * ratio[2]],
                0.0,
                clean_emissive <= 1.0,
            )
        }
        Some(t) => {
            let e_mix = np_clip_2d(clean_emissive, 0.0, 1.0);
            let la = clean_tint_gain * luma709_2d(a);
            let keep = 1.0 - e_mix;
            let f = |c: usize| (a[c] * r0[c]) * keep + (la * t[c]) * e_mix;
            (r0, [f(0), f(1), f(2)], e_mix, clean_emissive == 0.0)
        }
    };
    let all_vis = i
        .vis
        .iter()
        .all(|&v| if v.is_finite() { v == 1.0 } else { true });
    let passthrough = rig.is_reference && i.relative && all_vis && ao_t == 0.0 && !reach && emis_ok;
    let enc = [
        srgb_encode_2d(lin[0]),
        srgb_encode_2d(lin[1]),
        srgb_encode_2d(lin[2]),
    ];
    let out = if passthrough { i.albedo } else { enc };
    let env_r = [
        safe_ratio(e_env[0], den[0]),
        safe_ratio(e_env[1], den[1]),
        safe_ratio(e_env[2], den[2]),
    ];
    let mut share = np_clip_2d(
        1.0 - luma709_2d(env_r) / np_max_2d(luma709_2d(ratio), 1e-6),
        0.0,
        1.0,
    );
    if clean_tint.is_some() && e_mix > 0.0 {
        let lum_env =
            luma709_2d([a[0] * env_r[0], a[1] * env_r[1], a[2] * env_r[2]]) * (1.0 - e_mix);
        share = np_clip_2d(1.0 - lum_env / np_max_2d(luma709_2d(lin), 1e-6), 0.0, 1.0);
    }
    if passthrough {
        share = 0.0;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let share8 = (share.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
    let encode_margin = if passthrough {
        f32::INFINITY
    } else {
        np_min_2d(
            np_min_2d(
                encode_margin_2d(lin[0], enc[0]),
                encode_margin_2d(lin[1], enc[1]),
            ),
            encode_margin_2d(lin[2], enc[2]),
        )
    };
    ShadeMargins2d {
        shade: ShadeOut2d {
            out,
            passthrough,
            ao_t,
            lamp_reach: reach,
            ratio,
            lin,
            share: share8,
        },
        band_margin: bmarg,
        lamp_margin,
        ao_margin,
        encode_margin,
    }
}

// ============================================================================
// Contact Shadows & Sky-Occlusion Ellipses (contact.rs Parity, ADR-0007 §6)
// ============================================================================

/// Integer contact-ellipse geometry (`engine_render::lighting::cpu::contact::ContactGeometry` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContactGeometry2d {
    /// Horizontal width padding in world pixels (half on each side; `8` default).
    pub pad: i32,
    /// Ellipse vertical height in world pixels (`>= 2`, `10` default).
    pub height: u32,
    /// Top row offset relative to the foot line (`-6` default).
    pub offset_y: i32,
}

impl ContactGeometry2d {
    /// Reference contact geometry (`pad = 8`, `height = 10`, `offset_y = -6`).
    pub const REFERENCE: Self = Self {
        pad: 8,
        height: 10,
        offset_y: -6,
    };

    /// Extracts integer contact geometry from [`ShadowSettings2d`], returning `None` if any of
    /// `contact_pad_x`, `contact_height`, or `contact_offset_y` is non-integer or `contact_height < 2.0`.
    #[must_use]
    pub fn from_shadow_settings(s: &ShadowSettings2d) -> Option<Self> {
        let whole = |v: f32| v.is_finite() && v.fract() == 0.0 && v.abs() < 1.0e6;
        if !(whole(s.contact_pad_x) && whole(s.contact_height) && whole(s.contact_offset_y)) {
            return None;
        }
        if s.contact_height < 2.0 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Some(Self {
            pad: s.contact_pad_x as i32,
            height: s.contact_height as u32,
            offset_y: s.contact_offset_y as i32,
        })
    }
}

/// Top-left world-pixel placement and dimensions of a contact-occlusion ellipse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContactSpec2d {
    /// Leftmost texel column.
    pub left: i32,
    /// Topmost texel row.
    pub top: i32,
    /// Ellipse width in texels.
    pub width: u32,
    /// Ellipse height in texels.
    pub height: u32,
}

/// Returns `true` when `shape` intersects or touches the `H = 0` ground plane (`ADR-0007` §6).
#[must_use]
pub fn touches_ground_2d(shape: &PartShape2d) -> bool {
    match *shape {
        PartShape2d::Box { min, .. } => min[2] <= 0.0,
        PartShape2d::Silhouette { h, .. }
        | PartShape2d::Cylinder { h, .. }
        | PartShape2d::Capsule { h, .. } => h[0] <= 0.0,
        PartShape2d::Gable { .. } => true,
        PartShape2d::Ellipsoid { center, radii } => {
            f64::from(center[2]) - f64::from(radii[2]) <= 0.0
        }
    }
}

/// Iterator over shadow-casting parts touching `H = 0` (`F_contact`).
pub fn footprint_parts_2d(parts: &[ProxyPart2d]) -> impl Iterator<Item = &ProxyPart2d> {
    parts
        .iter()
        .filter(|p| p.casts && touches_ground_2d(&p.shape))
}

/// Horizontal `(x_min, x_max)` footprint extent in `f64` across ground-touching casting parts,
/// or `None` when no casting part touches `H = 0`.
#[must_use]
pub fn footprint_x_2d(parts: &[ProxyPart2d]) -> Option<(f64, f64)> {
    let f = f64::from;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut any = false;
    for p in footprint_parts_2d(parts) {
        let (a, b) = match p.shape {
            PartShape2d::Box { min, max } => (f(min[0]), f(max[0])),
            PartShape2d::Silhouette { x, .. } => (f(x[0]), f(x[1])),
            PartShape2d::Gable { min, max, .. } => (f(min[0]), f(max[0])),
            PartShape2d::Cylinder { center, radii, .. } => {
                (f(center[0]) - f(radii[0]), f(center[0]) + f(radii[0]))
            }
            PartShape2d::Capsule { center, radius, .. } => {
                (f(center[0]) - f(radius), f(center[0]) + f(radius))
            }
            PartShape2d::Ellipsoid { center, radii } => {
                (f(center[0]) - f(radii[0]), f(center[0]) + f(radii[0]))
            }
        };
        lo = lo.min(a);
        hi = hi.max(b);
        any = true;
    }
    any.then_some((lo, hi))
}

/// Contact ellipse specification of a proxy object from its `footprint_x_2d` span
/// (`round_ties_even(x1 - x0) + pad`, `left = floor(foot.x + x0) - div_euclid(pad, 2)`).
#[must_use]
pub fn contact_from_footprint_2d(
    x: (f64, f64),
    foot: [i32; 2],
    g: &ContactGeometry2d,
) -> ContactSpec2d {
    let w = clamp_f64_to_i32((x.1 - x.0).round_ties_even()).saturating_add(g.pad);
    let left_base = clamp_f64_to_i32((f64::from(foot[0]) + x.0).floor());
    ContactSpec2d {
        left: left_base.saturating_sub(g.pad.div_euclid(2)),
        top: foot[1].saturating_add(g.offset_y),
        width: u32::try_from(w.max(0)).unwrap_or(0),
        height: g.height,
    }
}

/// Contact ellipse specification of a flat (proxy-less) object from its opaque bounding-box width
/// (`width = bbox_w + pad`, `left = trunc(foot.x - bbox_w / 2) - div_euclid(pad, 2)`).
#[must_use]
pub fn contact_from_bbox_2d(bbox_w: i32, foot: [i32; 2], g: &ContactGeometry2d) -> ContactSpec2d {
    let left_base = clamp_f64_to_i32((f64::from(foot[0]) - f64::from(bbox_w) / 2.0).trunc());
    let w = bbox_w.saturating_add(g.pad).max(0);
    ContactSpec2d {
        left: left_base.saturating_sub(g.pad.div_euclid(2)),
        top: foot[1].saturating_add(g.offset_y),
        width: u32::try_from(w).unwrap_or(0),
        height: g.height,
    }
}

/// Row-major boolean contact-occlusion mask over [`IRect2d`] (`engine_render::lighting::cpu::contact::ContactMaskCpu` parity).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContactMaskCpu2d {
    /// Covered world-pixel rectangle.
    pub rect: IRect2d,
    /// Row-major occupancy (`true` inside the union of all contact ellipses).
    pub mask: Vec<bool>,
}

impl ContactMaskCpu2d {
    /// Rasterizes `specs` into `rect` using exact Pillow filled-ellipse scanlines ([`pillow_ellipse_rows_2d`]).
    /// If `rect.cell_count_u64() > MAX_OCCLUSION_MAP_CELLS_2D`, returns an empty `0×0` mask.
    #[must_use]
    pub fn new(specs: &[ContactSpec2d], rect: IRect2d) -> Self {
        let cells = rect.cell_count_u64();
        if cells > MAX_OCCLUSION_MAP_CELLS_2D {
            return Self {
                rect: IRect2d::new(rect.x0, rect.y0, rect.x0, rect.y0),
                mask: Vec::new(),
            };
        }
        let Some(n) = usize::try_from(cells).ok() else {
            return Self {
                rect: IRect2d::new(rect.x0, rect.y0, rect.x0, rect.y0),
                mask: Vec::new(),
            };
        };
        let mut mask = vec![false; n];
        for s in specs {
            let rows = pillow_ellipse_rows_2d(s.width, s.height);
            for (r, (a, b)) in rows.into_iter().enumerate() {
                let Ok(r_i64) = i64::try_from(r) else {
                    continue;
                };
                let y = i64::from(s.top) + r_i64;
                for x in a..=b {
                    if let Some(idx) = rect.index(i64::from(s.left) + i64::from(x), y) {
                        mask[idx] = true;
                    }
                }
            }
        }
        Self { rect, mask }
    }

    /// Queries contact occupancy at world texel `(x, y)` (`None` outside `self.rect`).
    #[must_use]
    pub fn get(&self, x: i64, y: i64) -> Option<bool> {
        self.rect
            .index(x, y)
            .and_then(|i| self.mask.get(i).copied())
    }

    /// Packs `self.mask` into an `R8Unorm` byte buffer (`255` = occluded, `0` = clear).
    #[must_use]
    pub fn pack_r8_2d(&self) -> Vec<u8> {
        self.mask.iter().map(|&v| if v { 255 } else { 0 }).collect()
    }
}

// ============================================================================
// Carved Ground Projection & 16-Bit Occlusion Map (occlusion.rs Parity, ADR-0007 §4)
// ============================================================================

/// Row-major sprite alpha channel with foot pivot in texel coordinates
/// (`engine_render::lighting::cpu::occlusion::SpriteAlpha` parity).
#[derive(Debug, Clone, Copy)]
pub struct SpriteAlpha2d<'a> {
    /// Row-major `width × height` alpha bytes.
    pub alpha: &'a [u8],
    /// Texture width in texels.
    pub width: u32,
    /// Texture height in texels.
    pub height: u32,
    /// Foot pivot `[px, py]` in texel coordinates.
    pub pivot: [i32; 2],
}

/// Alpha carving test at screen point `(x, s)` relative to the foot: texel `floor(pivot + (x, s))`
/// is in bounds and `alpha / 255.0 > cutoff` (`engine_render::lighting::cpu::occlusion::carve_ok` parity).
#[must_use]
pub fn carve_ok_2d(a: &SpriteAlpha2d<'_>, x: f32, s: f32, cutoff: f32) -> bool {
    #[allow(clippy::cast_precision_loss)]
    let fx = (a.pivot[0] as f32) + x;
    #[allow(clippy::cast_precision_loss)]
    let fy = (a.pivot[1] as f32) + s;
    if !(fx.is_finite() && fy.is_finite()) {
        return false;
    }
    #[allow(clippy::cast_possible_truncation)]
    let ix = fx.floor() as i64;
    #[allow(clippy::cast_possible_truncation)]
    let iy = fy.floor() as i64;
    if ix < 0 || iy < 0 || ix >= i64::from(a.width) || iy >= i64::from(a.height) {
        return false;
    }
    let Some(idx) = usize::try_from(iy * i64::from(a.width) + ix).ok() else {
        return false;
    };
    a.alpha
        .get(idx)
        .is_some_and(|&v| f32::from(v) / 255.0 > cutoff)
}

/// Effective carving alpha cutoff of `part` (`PartShape2d::Silhouette` uses its own; all other
/// shapes use `proxy_cutoff`).
#[must_use]
pub const fn part_cutoff_2d(part: &ProxyPart2d, proxy_cutoff: f32) -> f32 {
    match part.shape {
        PartShape2d::Silhouette { alpha_cutoff, .. } => alpha_cutoff,
        _ => proxy_cutoff,
    }
}

/// Maximum casting height `zmax` of `shape` above ground point `(x, y)` (relative to foot) along
/// shadow offset `d`: light ray is `(x, y, 0) + t · (-d.x, -d.y, 1)`.
/// Uncarved parts return `t1`; carved parts test [`N_CHORD_2D`] (`8`) chord midpoints and return
/// the largest opaque sample height (`-∞` on miss; `engine_render::lighting::cpu::occlusion::ground_zmax` parity).
#[must_use]
pub fn ground_zmax_2d(
    shape: &PartShape2d,
    d: [f32; 2],
    x: f32,
    y: f32,
    carve: Option<(&SpriteAlpha2d<'_>, f32)>,
) -> f32 {
    let dir = [-d[0], -d[1], 1.0];
    let (ok, t0, t1) = part_cover_raw_2d(shape, [x, y, 0.0], dir);
    let Some((sprite, cutoff)) = carve else {
        return if ok { t1 } else { f32::NEG_INFINITY };
    };
    let mut z = f32::NEG_INFINITY;
    if !ok {
        return z;
    }
    for i in 0..N_CHORD_2D {
        #[allow(clippy::cast_possible_truncation)]
        let frac = ((f64::from(i) + 0.5) / f64::from(N_CHORD_2D)) as f32;
        let ti = t0 + (t1 - t0) * frac;
        let px = x + ti * dir[0];
        let py = y + ti * dir[1];
        if carve_ok_2d(sprite, px, py - ti, cutoff) {
            z = np_max_2d(z, ti);
        }
    }
    z
}

/// Conservative ground bounding box `[x0, y0, x1, y1]` (relative to foot) of `shape`'s shadow
/// projection along `d` (`f64`, `floor - 1` / `ceil + 2`; `part_shadow_bbox` parity).
#[must_use]
pub fn part_shadow_bbox_2d(shape: &PartShape2d, d: [f32; 2]) -> [i32; 4] {
    let (mn, mx) = part_aabb_2d(shape);
    let (dx, dy) = (f64::from(d[0]), f64::from(d[1]));
    let xs = [
        mn[0] + mn[2] * dx,
        mn[0] + mx[2] * dx,
        mx[0] + mn[2] * dx,
        mx[0] + mx[2] * dx,
    ];
    let ys = [
        mn[1] + mn[2] * dy,
        mn[1] + mx[2] * dy,
        mx[1] + mn[2] * dy,
        mx[1] + mx[2] * dy,
    ];
    let min4 = |v: &[f64; 4]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let max4 = |v: &[f64; 4]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    [
        clamp_f64_to_i32(min4(&xs).floor()).saturating_sub(1),
        clamp_f64_to_i32(min4(&ys).floor()).saturating_sub(1),
        clamp_f64_to_i32(max4(&xs).ceil()).saturating_add(2),
        clamp_f64_to_i32(max4(&ys).ceil()).saturating_add(2),
    ]
}

/// Asymmetric world-pixel occlusion-map region covering `view` for receivers up to height `h_max`
/// above their foot (`ADR-0007` §4 `map_rect` parity).
#[must_use]
pub fn occlusion_map_rect_2d(d: [f32; 2], h_max: f64, view: IRect2d) -> IRect2d {
    let (dx, dy) = (f64::from(d[0]), f64::from(d[1]));
    let x0 = f64::from(view.x0) + 0.0_f64.min(h_max * dx);
    let x1 = f64::from(view.x1) + 0.0_f64.max(h_max * dx);
    let y0 = f64::from(view.y0) + 0.0_f64.min(h_max * dy);
    let y1 = f64::from(view.y1) + h_max * (1.0 + 0.0_f64.max(dy));
    IRect2d::new(
        clamp_f64_to_i32(x0.floor()),
        clamp_f64_to_i32(y0.floor()),
        clamp_f64_to_i32(x1.ceil()),
        clamp_f64_to_i32(y1.ceil()),
    )
}

/// Quantizes `z` to `16`-bit `1/16`-px fixed point: `clip(floor(z * 16 + 0.5), 0, 65535) / 16` (`ADR-0007` R8).
#[inline]
#[must_use]
pub fn quantise_zmax_2d(z: f32) -> f32 {
    np_clip_2d((z * ZMAX_STEPS_PER_PX_2D + 0.5).floor(), 0.0, 65535.0) / ZMAX_STEPS_PER_PX_2D
}

/// Distance in world pixels of raw `zmax` to its nearest `1/16`-px rounding boundary (`+∞` when
/// `!(raw.is_finite() && raw > 0.0)`).
#[must_use]
pub fn round_margin_2d(raw: f32) -> f32 {
    let ok = raw.is_finite() && raw > 0.0;
    let v = (if ok { raw } else { 0.0 }) * ZMAX_STEPS_PER_PX_2D;
    let fr = v - v.floor();
    if ok {
        (fr - 0.5).abs() / ZMAX_STEPS_PER_PX_2D
    } else {
        f32::INFINITY
    }
}

/// One shadow-casting sprite instance for [`OcclusionMapCpu2d::build`].
#[derive(Debug, Clone, Copy)]
pub struct CpuCaster2d<'a> {
    /// Whole world-pixel foot (pivot) position `[fx, fy]`.
    pub foot: [i32; 2],
    /// Dense 16-bit caster group ID (`1..=0xfffe`; `0` = background, `0xffff` = oblique mesh).
    pub group: u16,
    /// Proxy parts (parts with `casts == false` are skipped).
    pub parts: &'a [ProxyPart2d],
    /// Source sprite alpha for carved parts.
    pub alpha: SpriteAlpha2d<'a>,
    /// Proxy-wide carving alpha cutoff (`Silhouette` parts override with their own).
    pub alpha_cutoff: f32,
}

/// Build options for [`OcclusionMapCpu2d::build`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapBuild2d {
    /// Apply sprite-alpha carving to carved parts (`true` default).
    pub carve: bool,
    /// Round `zmax` to `1/16`-px (`true` default, matching GPU `Rgba8Unorm` map).
    pub quantise: bool,
    /// Sub-texel sample offset from texel center (`[0.0, 0.0]` default; `±2^-10` for tie perturbation).
    pub offset: [f32; 2],
}

impl Default for MapBuild2d {
    fn default() -> Self {
        Self {
            carve: true,
            quantise: true,
            offset: [0.0, 0.0],
        }
    }
}

/// Sample read from [`OcclusionMapCpu2d::lookup`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapSample2d {
    /// Quantized (or unquantized when `quantise == false`) height `zq` (`0.0` outside or unoccluded).
    pub zq: f32,
    /// Dense 16-bit caster group ID (`0` outside or unoccluded).
    pub id: u16,
    /// Unquantized raw `zmax` (`-∞` outside or unoccluded).
    pub raw: f32,
    /// Integer map texel `floor(Q)` queried.
    pub texel: [i64; 2],
    /// `true` iff `texel` fell inside `map.rect`.
    pub in_bounds: bool,
}

/// CPU 2.5D directional height-occlusion map (`engine_render::lighting::cpu::occlusion::OcclusionMapCpu` parity).
#[derive(Debug, Clone, PartialEq)]
pub struct OcclusionMapCpu2d {
    /// World-pixel map domain.
    pub rect: IRect2d,
    /// Row-major `zq` values (`1/16`-px quantized when `opts.quantise == true`).
    pub zq: Vec<f32>,
    /// Row-major 16-bit caster group IDs (`0` where `zq == 0`).
    pub id: Vec<u16>,
    /// Row-major unquantized `zmax` (`-∞` where no casting part hit).
    pub raw: Vec<f32>,
}

impl OcclusionMapCpu2d {
    /// Rasterizes every casting part of `casters` in deterministic order (`z > raw[i]` strict
    /// comparison so earlier casters/parts keep equal-height ties and their `group` ID).
    /// Returns an empty `0×0` map if `rect.cell_count_u64() > MAX_OCCLUSION_MAP_CELLS_2D`.
    #[must_use]
    pub fn build(
        casters: &[CpuCaster2d<'_>],
        d: [f32; 2],
        rect: IRect2d,
        opts: &MapBuild2d,
    ) -> Self {
        let cells = rect.cell_count_u64();
        if cells > MAX_OCCLUSION_MAP_CELLS_2D {
            return Self {
                rect: IRect2d::new(rect.x0, rect.y0, rect.x0, rect.y0),
                zq: Vec::new(),
                id: Vec::new(),
                raw: Vec::new(),
            };
        }
        let Some(n) = usize::try_from(cells).ok() else {
            return Self {
                rect: IRect2d::new(rect.x0, rect.y0, rect.x0, rect.y0),
                zq: Vec::new(),
                id: Vec::new(),
                raw: Vec::new(),
            };
        };
        let Some(w) = usize::try_from(rect.width()).ok() else {
            return Self {
                rect: IRect2d::new(rect.x0, rect.y0, rect.x0, rect.y0),
                zq: Vec::new(),
                id: Vec::new(),
                raw: Vec::new(),
            };
        };
        let mut raw = vec![f32::NEG_INFINITY; n];
        let mut id = vec![0_u16; n];
        for c in casters {
            for p in c.parts.iter().filter(|p| p.casts) {
                let bb = part_shadow_bbox_2d(&p.shape, d);
                let gx0 = rect.x0.max(c.foot[0].saturating_add(bb[0]));
                let gy0 = rect.y0.max(c.foot[1].saturating_add(bb[1]));
                let gx1 = rect.x1.min(c.foot[0].saturating_add(bb[2]));
                let gy1 = rect.y1.min(c.foot[1].saturating_add(bb[3]));
                if gx1 <= gx0 || gy1 <= gy0 {
                    continue;
                }
                let carve = (opts.carve && p.is_carved())
                    .then_some((&c.alpha, part_cutoff_2d(p, c.alpha_cutoff)));
                for gy in gy0..gy1 {
                    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                    let y = (((i64::from(gy) - i64::from(c.foot[1])) as f64 + 0.5)
                        + f64::from(opts.offset[1])) as f32;
                    let Ok(dy_u) = usize::try_from(i64::from(gy) - i64::from(rect.y0)) else {
                        continue;
                    };
                    let row = dy_u * w;
                    for gx in gx0..gx1 {
                        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                        let x = (((i64::from(gx) - i64::from(c.foot[0])) as f64 + 0.5)
                            + f64::from(opts.offset[0])) as f32;
                        let z = ground_zmax_2d(&p.shape, d, x, y, carve);
                        let Ok(dx_u) = usize::try_from(i64::from(gx) - i64::from(rect.x0)) else {
                            continue;
                        };
                        let idx = row + dx_u;
                        if z > raw[idx] {
                            raw[idx] = z;
                            id[idx] = c.group;
                        }
                    }
                }
            }
        }
        let mut zq = vec![0.0_f32; n];
        for i in 0..n {
            let z = raw[i];
            if z.is_finite() && z > 0.0 {
                zq[i] = if opts.quantise {
                    quantise_zmax_2d(z)
                } else {
                    z
                };
            } else {
                id[i] = 0;
            }
        }
        Self { rect, zq, id, raw }
    }

    /// Reads the map texel at `floor(q)` (`(0.0, 0, -∞)` outside `self.rect`).
    #[must_use]
    pub fn lookup(&self, q: [f32; 2]) -> MapSample2d {
        self.lookup_f64([f64::from(q[0]), f64::from(q[1])])
    }

    /// Reads the map texel at `floor(q)` with `f64` world-pixel precision so `+100 km`
    /// coordinates preserve sub-texel parity with near-origin coordinates.
    #[must_use]
    pub fn lookup_f64(&self, q: [f64; 2]) -> MapSample2d {
        if !(q[0].is_finite() && q[1].is_finite()) {
            return MapSample2d {
                zq: 0.0,
                id: 0,
                raw: f32::NEG_INFINITY,
                texel: [0, 0],
                in_bounds: false,
            };
        }
        #[allow(clippy::cast_possible_truncation)]
        let tx = q[0].floor() as i64;
        #[allow(clippy::cast_possible_truncation)]
        let ty = q[1].floor() as i64;
        match self.rect.index(tx, ty) {
            Some(i) => MapSample2d {
                zq: self.zq[i],
                id: self.id[i],
                raw: self.raw[i],
                texel: [tx, ty],
                in_bounds: true,
            },
            None => MapSample2d {
                zq: 0.0,
                id: 0,
                raw: f32::NEG_INFINITY,
                texel: [tx, ty],
                in_bounds: false,
            },
        }
    }

    /// Returns the 16-bit depth word `round(zq * 16)` of cell `i` (`0` if out of range).
    #[must_use]
    pub fn zq_bits(&self, i: usize) -> u16 {
        let Some(&v) = self.zq.get(i) else {
            return 0;
        };
        if !(v.is_finite() && v > 0.0) {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (v * ZMAX_STEPS_PER_PX_2D).round().clamp(0.0, 65535.0) as u16
        }
    }

    /// Packs `self` into the exact GPU `Rgba8Unorm` occlusion-map byte layout:
    /// `[z_lo, z_hi, id_lo, id_hi]` per texel (little-endian `u16` height in `1/16` px + `u16` group ID).
    #[must_use]
    pub fn pack_rgba8_2d(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.zq.len().saturating_mul(4));
        for i in 0..self.zq.len() {
            let z_u16 = self.zq_bits(i);
            let g_u16 = self.id[i];
            let zb = z_u16.to_le_bytes();
            let gb = g_u16.to_le_bytes();
            out.extend_from_slice(&[zb[0], zb[1], gb[0], gb[1]]);
        }
        out
    }
}

/// Evaluates the `LightingTier2d::ProxyMask` boolean ground shadow mask (`zmax > bias`, unquantized;
/// `engine_render::lighting::cpu::occlusion::proxy_mask` parity).
#[must_use]
pub fn proxy_mask_cpu_2d(
    casters: &[CpuCaster2d<'_>],
    d: [f32; 2],
    rect: IRect2d,
    bias: f32,
    offset: [f32; 2],
) -> Vec<bool> {
    let m = OcclusionMapCpu2d::build(
        casters,
        d,
        rect,
        &MapBuild2d {
            carve: true,
            quantise: false,
            offset,
        },
    );
    m.zq.iter().map(|&z| z > bias).collect()
}

// ============================================================================
// Directional Height/Normal Receive & Tie-Margin Oracle (receive.rs Parity, ADR-0007 §5 & §10)
// ============================================================================

/// Per-part exit-group membership sets (receiver-only parts included; a part with `exit_group: None`
/// forms a singleton set containing only itself).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExitSets2d {
    sets: Vec<Vec<u8>>,
}

impl ExitSets2d {
    /// Builds [`ExitSets2d`] for `parts`.
    #[must_use]
    pub fn new(parts: &[ProxyPart2d]) -> Self {
        let sets = parts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let i_u8 = u8::try_from(i).unwrap_or(u8::MAX);
                match p.exit_group {
                    None => vec![i_u8],
                    Some(g) => parts
                        .iter()
                        .enumerate()
                        .filter(|(_, q)| q.exit_group == Some(g))
                        .filter_map(|(j, _)| u8::try_from(j).ok())
                        .collect(),
                }
            })
            .collect();
        Self { sets }
    }

    /// Exit-group part indices for `part` (`&[]` if out of range).
    #[must_use]
    pub fn of(&self, part: u8) -> &[u8] {
        self.sets.get(usize::from(part)).map_or(&[], Vec::as_slice)
    }
}

/// Per-texel decision margins and 7-bit tie classification (`ADR-0007` §10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TexelMargins2d {
    /// Minimum shadow-depth margin in world pixels across directional lights.
    pub geom: f32,
    /// `true` when the shadow or AO decision flips across a `±2^-10`-px sample or texel-edge perturbation.
    pub geom_flip: bool,
    /// Directional sun-band ceiling margin.
    pub band: f32,
    /// Local point/spot lamp band ceiling margin.
    pub lamp: f32,
    /// Contact sky-AO band ceiling margin.
    pub ao: f32,
    /// sRGB encode half-step threshold margin.
    pub encode: f32,
    /// `true` when camera-ray part reconstruction changes under a `±2^-10`-px texel-center nudge.
    pub reconstruction: bool,
}

impl TexelMargins2d {
    /// Packs the 7 tie categories into a bitmask:
    /// `1` depth margin, `2` flip/edge, `4` sun band, `8` lamp band, `16` AO band, `32` encode, `64` reconstruction.
    #[must_use]
    pub fn tie_code(&self) -> u8 {
        u8::from(self.geom.abs() < TIE_EPS_GEOM_PX_2D)
            | (u8::from(self.geom_flip) << 1)
            | (u8::from(self.band < TIE_EPS_BAND_2D) << 2)
            | (u8::from(self.lamp < TIE_EPS_BAND_2D) << 3)
            | (u8::from(self.ao < TIE_EPS_BAND_2D) << 4)
            | (u8::from(self.encode < TIE_EPS_BAND_2D) << 5)
            | (u8::from(self.reconstruction) << 6)
    }

    /// `true` iff any tie bit in [`Self::tie_code`] is non-zero.
    #[must_use]
    pub fn is_tie(&self) -> bool {
        self.tie_code() != 0
    }
}

/// One shaded receiver texel produced by [`light_ground_cpu_2d`] or [`light_sprite_cpu_2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LitTexel2d {
    /// Column index within the ground grid or sprite texture.
    pub col: u32,
    /// Row index within the ground grid or sprite texture.
    pub row: u32,
    /// Reconstructed height `H` above ground (`0.0` for ground receivers).
    pub h: f32,
    /// Reconstructed proxy part index (`None` for ground or card texels).
    pub part: Option<u8>,
    /// Unit shading normal in `(X, Y, H)`.
    pub normal: [f32; 3],
    /// Bit `k` is set when directional rig light `k` is shadowed.
    pub shadowed: u8,
    /// Bit `k` is set when directional rig light `k`'s ground sample `Q` fell outside its occlusion map.
    pub q_outside: u8,
    /// `true` when the texel's ground point lies inside [`ContactMaskCpu2d`].
    pub ao_contact: bool,
    /// `true` when the texel lies inside a [`SpriteEmissive2d`] rectangle.
    pub emissive_rect: bool,
    /// Shaded sRGB output, passthrough status, ratio, linear RGB, and lamp share.
    pub shade: ShadeOut2d,
    /// Decision margins and tie flags.
    pub margins: TexelMargins2d,
}

/// Frame-wide inputs shared across all CPU 2.5D receivers (`engine_render::lighting::cpu::receive::LitFrameCpu` parity).
#[derive(Debug, Clone, Copy)]
pub struct LitFrameCpu2d<'a> {
    /// Active painted-art lighting rig (`E` + `E_ref`).
    pub rig: &'a PaintedLightingRig2d,
    /// Optional occlusion map per directional rig light (`None` = unshadowed directional light).
    pub maps: &'a [Option<&'a OcclusionMapCpu2d>],
    /// Optional `±2^-10`-px perturbed maps per directional rig light for tie detection (`&[]` = disabled).
    pub perturbed: &'a [&'a [OcclusionMapCpu2d]],
    /// Contact sky-occlusion mask.
    pub contact: &'a ContactMaskCpu2d,
    /// Active 3D `(X, Y, H)` point lamps.
    pub lamps: &'a [PointLampRig2d],
    /// Active 3D `(X, Y, H)` spot lamps.
    pub spot_lamps: &'a [SpotLampRig2d],
    /// Lighting v1 settings (`sun_bands`, `wrap`, `shadow_bias_px`, `ao`, `max_gain`, `emissive_tint_gain`).
    pub settings: &'a LightingSettings2d,
}

impl LitFrameCpu2d<'_> {
    fn map(&self, k: usize) -> Option<&OcclusionMapCpu2d> {
        self.maps.get(k).copied().flatten()
    }

    fn perturbed(&self, k: usize) -> &[OcclusionMapCpu2d] {
        self.perturbed.get(k).copied().unwrap_or(&[])
    }
}

/// Pre-decoded emissive attachment for [`SpriteReceiver2d`].
#[derive(Debug, Clone, Copy)]
pub struct CpuEmissive2d<'a> {
    /// Authored sprite emissive rectangles and strength.
    pub emissive: &'a SpriteEmissive2d,
    /// Precomputed unit-luma linear RGB tint (`unit_tint_2d`), or `None` for untinted floor mode.
    pub tint_unit: Option<[f32; 3]>,
}

impl<'a> CpuEmissive2d<'a> {
    /// Wraps `emissive`, decoding [`SpriteEmissive2d::tint_srgb`] through [`unit_tint_2d`].
    #[must_use]
    pub fn from_emissive(emissive: &'a SpriteEmissive2d) -> Self {
        Self {
            emissive,
            tint_unit: emissive.tint_srgb.map(unit_tint_2d),
        }
    }
}

/// Receiver geometry mode of a sprite (`ADR-0007` §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiverMode2d {
    /// Flat prop on the ground (`H = 0`, `N = UP_NORMAL_2D`).
    Ground,
    /// Upright card or 3D proxy-reconstructed sprite (with `&[]` parts, every texel is a card).
    Proxy,
}

/// Pre-sampled boolean receiver mask (`inside[row * width + col]`) splitting an exit group.
#[derive(Debug, Clone, Copy)]
pub struct ReceiverMaskCpu2d<'a> {
    /// Row-major inside flags (`red > 127`).
    pub inside: &'a [bool],
    /// Partitioned exit group.
    pub group: ExitGroup2d,
}

/// Sprite receiver parameters (`engine_render::lighting::cpu::receive::SpriteReceiver` parity).
#[derive(Debug, Clone, Copy)]
pub struct SpriteReceiver2d<'a> {
    /// Whole world-pixel foot position `[fx, fy]`.
    pub foot: [i32; 2],
    /// Pivot `[px, py]` in sprite texels.
    pub pivot: [i32; 2],
    /// Sprite width in texels.
    pub width: u32,
    /// Sprite height in texels.
    pub height: u32,
    /// Dense 16-bit caster group ID of this sprite (for the card self-shadow exclusion rule).
    pub group: u16,
    /// Ground vs proxy/card receiver mode.
    pub mode: ReceiverMode2d,
    /// Convex proxy parts (`&[]` for pure card sprites).
    pub parts: &'a [ProxyPart2d],
    /// Precomputed exit-group sets for `parts`.
    pub exits: &'a ExitSets2d,
    /// Optional inside/outside receiver mask.
    pub mask: Option<ReceiverMaskCpu2d<'a>>,
    /// Blend weight (`0.0..=1.0`) from base normal toward reconstructed part normal.
    pub normal_strength: f32,
    /// Directional wrap (`LightProxy2d::wrap`, or `LightingSettings2d::wrap` without a proxy).
    pub wrap: f32,
    /// Minimum directional visibility floor (`0.0..=1.0`).
    pub readability_floor: f32,
    /// Optional self-lit emissive regions.
    pub emissive: Option<CpuEmissive2d<'a>>,
}

/// Returns `true` when camera-ray part reconstruction at `(sx, sy)` changes under a `±2^-10`-px
/// move of the texel center.
#[must_use]
pub fn reconstruction_tie_2d(
    parts: &[ProxyPart2d],
    ground: bool,
    mask: Option<(bool, ExitGroup2d)>,
    sx: f32,
    sy: f32,
) -> bool {
    if ground || parts.is_empty() {
        return false;
    }
    let p0 = reconstruct_proxy_2d(parts, ground, mask, sx, sy).part;
    let e = TIE_EPS_GEOM_PX_2D;
    [(e, 0.0), (-e, 0.0), (0.0, e), (0.0, -e)]
        .iter()
        .any(|&(dx, dy)| reconstruct_proxy_2d(parts, ground, mask, sx + dx, sy + dy).part != p0)
}

/// Shades row-major ground texels over `grid` (`H = 0`, `N = UP_NORMAL_2D`, relative mode,
/// `settings.wrap`; `engine_render::lighting::cpu::receive::light_ground` parity).
#[must_use]
pub fn light_ground_cpu_2d(
    albedo: &[[u8; 3]],
    grid: IRect2d,
    f: &LitFrameCpu2d<'_>,
) -> Vec<LitTexel2d> {
    let s = f.settings;
    let bias = s.shadow_bias_px;
    let nl = f.rig.lights.len();
    let mut out = Vec::with_capacity(albedo.len());
    let mut vis = vec![1.0_f32; nl];
    let grid_w = u64::from(grid.width());
    for y in grid.y0..grid.y1 {
        for x in grid.x0..grid.x1 {
            let Ok(dx) = u64::try_from(i64::from(x) - i64::from(grid.x0)) else {
                continue;
            };
            let Ok(dy) = u64::try_from(i64::from(y) - i64::from(grid.y0)) else {
                continue;
            };
            let Some(i) = dy
                .checked_mul(grid_w)
                .and_then(|v| v.checked_add(dx))
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            let Some(&alb) = albedo.get(i) else {
                return out;
            };
            let p_d = [f64::from(x) + 0.5, f64::from(y) + 0.5];
            #[allow(clippy::cast_possible_truncation)]
            let p = [p_d[0] as f32, p_d[1] as f32, 0.0];
            let mut gm = f32::INFINITY;
            let mut flip = false;
            let mut shadowed = 0_u8;
            let mut q_outside = 0_u8;
            for (k, v) in vis.iter_mut().enumerate() {
                *v = 1.0;
                let Some(m) = f.map(k) else { continue };
                let smp = m.lookup_f64(p_d);
                let sh = smp.zq > 0.0 + bias;
                let bit = if k < 8 { 1_u8 << k } else { 0 };
                if sh {
                    *v = 0.0;
                    shadowed |= bit;
                }
                if !smp.in_bounds {
                    q_outside |= bit;
                }
                let g = if smp.raw.is_finite() {
                    (smp.raw - bias).abs()
                } else {
                    f32::INFINITY
                };
                gm = np_min_2d(gm, g);
                for pm in f.perturbed(k) {
                    flip |= (pm.lookup_f64(p_d).zq > bias) != sh;
                }
            }
            let ao_contact = f.contact.get(i64::from(x), i64::from(y)).unwrap_or(false);
            let sm = shade_painted_art_with_margins_2d(
                &ShadeIn2d {
                    albedo: alb,
                    n: UP_NORMAL_2D,
                    p,
                    h: 0.0,
                    vis: &vis,
                    ao_contact,
                    wrap: s.wrap,
                    emissive: 0.0,
                    floor: 0.0,
                    relative: true,
                    tint_unit: None,
                },
                f.rig,
                f.lamps,
                f.spot_lamps,
                s,
            );
            out.push(LitTexel2d {
                col: u32::try_from(dx).unwrap_or(0),
                row: u32::try_from(dy).unwrap_or(0),
                h: 0.0,
                part: None,
                normal: UP_NORMAL_2D,
                shadowed,
                q_outside,
                ao_contact,
                emissive_rect: false,
                shade: sm.shade,
                margins: TexelMargins2d {
                    geom: gm,
                    geom_flip: flip,
                    band: sm.band_margin,
                    lamp: sm.lamp_margin,
                    ao: sm.ao_margin,
                    encode: sm.encode_margin,
                    reconstruction: false,
                },
            });
        }
    }
    out
}

/// Shades every non-transparent texel (`alpha > 0`) of sprite receiver `r` in row-major order
/// (`engine_render::lighting::cpu::receive::light_sprite` bit-exact parity).
#[must_use]
pub fn light_sprite_cpu_2d(
    r: &SpriteReceiver2d<'_>,
    rgba: &[u8],
    f: &LitFrameCpu2d<'_>,
) -> Vec<LitTexel2d> {
    let s = f.settings;
    let bias = s.shadow_bias_px;
    let eps = TIE_EPS_GEOM_PX_2D;
    let step = 1.0 / ZMAX_STEPS_PER_PX_2D;
    let ground = r.mode == ReceiverMode2d::Ground;
    let nb = if ground { UP_NORMAL_2D } else { CARD_NORMAL_2D };
    let ns = r.normal_strength;
    #[allow(clippy::cast_possible_truncation)]
    let w_keep = (1.0 - f64::from(ns)) as f32;
    let nl = f.rig.lights.len();
    #[allow(clippy::cast_possible_truncation)]
    let emis_value = r
        .emissive
        .map(|e| (f64::from(e.emissive.strength) * f64::from(f.rig.lamp_scale)) as f32);
    let mut out = Vec::new();
    let mut vis = vec![1.0_f32; nl];
    let width_u64 = u64::from(r.width);
    for row in 0..r.height {
        for col in 0..r.width {
            let Some(ti) = u64::from(row)
                .checked_mul(width_u64)
                .and_then(|v| v.checked_add(u64::from(col)))
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            let Some(px4) = ti.checked_mul(4).and_then(|b| rgba.get(b..b + 4)) else {
                return out;
            };
            if px4[3] == 0 {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let sx = (col as f32 + 0.5) - (r.pivot[0] as f32);
            #[allow(clippy::cast_precision_loss)]
            let sy = (row as f32 + 0.5) - (r.pivot[1] as f32);
            let mask = r
                .mask
                .and_then(|m| m.inside.get(ti).copied().map(|ins| (ins, m.group)));
            let rec = reconstruct_proxy_2d(r.parts, ground, mask, sx, sy);
            let hit = rec.part.is_some();
            let h = rec.h;
            let n = if hit && ns > 0.0 {
                let m = [
                    nb[0] * w_keep + rec.normal[0] * ns,
                    nb[1] * w_keep + rec.normal[1] * ns,
                    nb[2] * w_keep + rec.normal[2] * ns,
                ];
                normalize_guarded_2d(m, 1e-9)
            } else {
                nb
            };
            let p_d = [
                f64::from(r.foot[0]) + f64::from(sx),
                f64::from(r.foot[1]) + f64::from(sy) + f64::from(h),
            ];
            #[allow(clippy::cast_possible_truncation)]
            let p = [p_d[0] as f32, p_d[1] as f32, h];
            let card = !hit;
            let decide = |zq: f32, id: u16, thr: f32| {
                if ground {
                    zq > thr
                } else if card {
                    zq > thr && id != r.group
                } else {
                    zq > thr
                }
            };
            let thr_of = |q: [i64; 2], d: [f32; 2]| -> f32 {
                if ground {
                    return 0.0 + bias;
                }
                match rec.part {
                    None => h + bias,
                    Some(part_idx) => {
                        np_max_2d(
                            h,
                            exit_height_2d(r.parts, r.exits.of(part_idx), q, r.foot, d),
                        ) + bias
                    }
                }
            };
            let eps_d = f64::from(eps);
            let mut gm = f32::INFINITY;
            let mut flip = false;
            let mut shadowed = 0_u8;
            let mut q_outside = 0_u8;
            for (k, v) in vis.iter_mut().enumerate() {
                *v = 1.0;
                let Some(m) = f.map(k) else { continue };
                let d = f.rig.lights[k].d;
                let q_d = [
                    p_d[0] + f64::from(d[0]) * f64::from(h),
                    p_d[1] + f64::from(d[1]) * f64::from(h),
                ];
                let smp = m.lookup_f64(q_d);
                let bit = if k < 8 { 1_u8 << k } else { 0 };
                if !smp.in_bounds {
                    q_outside |= bit;
                }
                let thr = thr_of(smp.texel, d);
                let sh = decide(smp.zq, smp.id, thr);
                if sh {
                    *v = 0.0;
                    shadowed |= bit;
                }
                let m1 = if smp.zq > 0.0 {
                    (smp.zq - thr).abs()
                } else {
                    f32::INFINITY
                };
                let g = if m1 <= step + eps {
                    np_min_2d(m1, round_margin_2d(smp.raw))
                } else {
                    m1
                };
                gm = np_min_2d(gm, g);
                for ax in 0..2 {
                    let fr = q_d[ax] - q_d[ax].round_ties_even();
                    if fr.abs() < eps_d {
                        let nudge = if fr >= 0.0 { -2.0 * eps_d } else { 2.0 * eps_d };
                        let mut q2_d = q_d;
                        q2_d[ax] = q_d[ax].round_ties_even() + nudge;
                        let s2 = m.lookup_f64(q2_d);
                        if decide(s2.zq, s2.id, thr_of(s2.texel, d)) != sh {
                            flip = true;
                        }
                    }
                }
                for pm in f.perturbed(k) {
                    let s3 = pm.lookup_f64(q_d);
                    if decide(s3.zq, s3.id, thr) != sh {
                        flip = true;
                    }
                }
            }
            #[allow(clippy::cast_possible_truncation)]
            let gx = p_d[0].floor() as i64;
            #[allow(clippy::cast_possible_truncation)]
            let gy = p_d[1].floor() as i64;
            let ao_here = f.contact.get(gx, gy);
            let ao_contact = ao_here.unwrap_or(false);
            let fpy = p_d[1] - p_d[1].round_ties_even();
            if fpy.abs() < eps_d && ao_here.is_some() {
                let ry = p_d[1].round_ties_even();
                #[allow(clippy::cast_possible_truncation)]
                let g2y = (if fpy >= 0.0 { ry - 0.5 } else { ry + 0.5 }).floor() as i64;
                if let Some(v2) = f.contact.get(gx, g2y)
                    && v2 != ao_contact
                {
                    flip = true;
                }
            }
            let col_i32 = i32::try_from(col).unwrap_or(i32::MAX);
            let row_i32 = i32::try_from(row).unwrap_or(i32::MAX);
            let emissive_rect = r.emissive.is_some_and(|e| {
                e.emissive.contains_texel([
                    col_i32.saturating_sub(r.pivot[0]),
                    row_i32.saturating_sub(r.pivot[1]),
                ])
            });
            let emissive = if emissive_rect {
                emis_value.unwrap_or(0.0)
            } else {
                0.0
            };
            let albedo = [px4[0], px4[1], px4[2]];
            let sm = shade_painted_art_with_margins_2d(
                &ShadeIn2d {
                    albedo,
                    n,
                    p,
                    h,
                    vis: &vis,
                    ao_contact,
                    wrap: r.wrap,
                    emissive,
                    floor: r.readability_floor,
                    relative: true,
                    tint_unit: r.emissive.and_then(|e| e.tint_unit),
                },
                f.rig,
                f.lamps,
                f.spot_lamps,
                s,
            );
            out.push(LitTexel2d {
                col,
                row,
                h,
                part: rec.part,
                normal: n,
                shadowed,
                q_outside,
                ao_contact,
                emissive_rect,
                shade: sm.shade,
                margins: TexelMargins2d {
                    geom: gm,
                    geom_flip: flip,
                    band: sm.band_margin,
                    lamp: sm.lamp_margin,
                    ao: sm.ao_margin,
                    encode: sm.encode_margin,
                    reconstruction: reconstruction_tie_2d(r.parts, ground, mask, sx, sy),
                },
            });
        }
    }
    out
}

/// Bakes [`light_sprite_cpu_2d`] directly into a `width × height × 4` RGBA8 sprite buffer,
/// preserving source alpha bytes (and leaving `alpha == 0` texels `[0, 0, 0, 0]`).
#[must_use]
pub fn bake_lit_sprite_rgba8_2d(
    r: &SpriteReceiver2d<'_>,
    rgba: &[u8],
    f: &LitFrameCpu2d<'_>,
) -> Vec<u8> {
    let total_px = u64::from(r.width) * u64::from(r.height);
    if total_px > MAX_OCCLUSION_MAP_CELLS_2D {
        return Vec::new();
    }
    let Some(total_bytes) = total_px
        .checked_mul(4)
        .and_then(|b| usize::try_from(b).ok())
    else {
        return Vec::new();
    };
    let mut out = vec![0_u8; total_bytes];
    let lit = light_sprite_cpu_2d(r, rgba, f);
    let width_u64 = u64::from(r.width);
    for t in &lit {
        let Some(base) = u64::from(t.row)
            .checked_mul(width_u64)
            .and_then(|v| v.checked_add(u64::from(t.col)))
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| usize::try_from(v).ok())
        else {
            continue;
        };
        if let (Some(dst), Some(src)) = (out.get_mut(base..base + 4), rgba.get(base..base + 4)) {
            dst[0] = t.shade.out[0];
            dst[1] = t.shade.out[1];
            dst[2] = t.shade.out[2];
            dst[3] = src[3];
        }
    }
    out
}

/// Returns `true` when `n` is unit length within `f32` rounding (`|dot(n, n) - 1| < 1e-5`).
#[must_use]
pub fn is_unit_normal_2d(n: [f32; 3]) -> bool {
    (dot3_2d(n, n) - 1.0).abs() < 1e-5
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light_proxy2d::{DirectionalRigLight2d, ReferenceRig2d, SkyRig2d};

    #[test]
    fn irect_index_is_row_major_half_open_and_overflow_safe() {
        let r = IRect2d::new(-2, 3, 2, 5);
        assert_eq!((r.width(), r.height()), (4, 2));
        assert_eq!(r.index(-2, 3), Some(0));
        assert_eq!(r.index(1, 4), Some(7));
        assert_eq!(r.index(2, 4), None);
        assert_eq!(r.index(-3, 4), None);

        let extreme = IRect2d::new(i32::MIN, 0, i32::MAX, 1);
        assert_eq!(extreme.width(), u32::MAX);
    }

    #[test]
    fn components_resolve_lit_mode_spot_cone_and_emissive_rects() {
        let s = LightingSettings2d::default();
        assert_eq!(
            LitMode2d::Auto.resolve(RenderLayer2d::GROUND, false, &s),
            LitMode2d::Ground
        );
        assert_eq!(
            LitMode2d::Auto.resolve(RenderLayer2d::ACTORS, true, &s),
            LitMode2d::Proxy
        );
        assert_eq!(
            LitMode2d::Auto.resolve(RenderLayer2d::ACTORS, false, &s),
            LitMode2d::Card
        );
        assert_eq!(
            LitMode2d::Auto.resolve(RenderLayer2d::VFX, true, &s),
            LitMode2d::Unlit
        );
        assert_eq!(
            LitMode2d::Proxy.resolve(RenderLayer2d::GROUND, false, &s),
            LitMode2d::Card
        );

        assert_eq!(
            LightHeight2d::screen(6.0).center([10.0, 20.0]),
            [10.0, 26.0, 6.0]
        );
        assert_eq!(
            LightHeight2d::ground(6.0).center([10.0, 20.0]),
            [10.0, 20.0, 6.0]
        );

        let spot = SpotLampRig2d::from_degrees(
            [0.0, 0.0, 20.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.9, 0.7],
            1.0,
            48.0,
            4,
            [15.0, 30.0],
        );
        assert_eq!(spot.cone_attenuation([0.0, 0.0, 1.0]), 1.0);
        assert_eq!(spot.cone_attenuation([1.0, 0.0, 0.0]), 0.0);

        let rect = EmissiveRect2d::new([-3, -10], [2, -4]);
        let emis = SpriteEmissive2d::new(vec![rect]);
        assert!(emis.contains_texel([-3, -10]));
        assert!(emis.contains_texel([1, -5]));
        assert!(!emis.contains_texel([2, -5]));
        let hd = emis
            .with_texel_scale(0.5)
            .with_strength(1.5)
            .with_tint_srgb([255, 190, 110]);
        assert!(hd.contains_texel([3, -9]));
        assert!(!hd.contains_texel([4, -9]));
    }

    #[test]
    fn encode_and_band_margins_match_adr0007_reference() {
        let t = srgb_tables_2d();
        let v = t.thresholds[100];
        assert_eq!(srgb_encode_2d(v), 101);
        assert_eq!(encode_margin_2d(v, 101), 0.0);
        assert!(encode_margin_2d(srgb_decode_2d(100), 100) > 0.3);
        let edge = t.thresholds[0] / (t.thresholds[1] - t.thresholds[0]);
        assert_eq!(encode_margin_2d(0.0, 0), edge);

        let u = 1.0_f32 / 3.0 + 0.01;
        assert_eq!(band_margin_2d(u, 3), u * 3.0 - 1.0);
        assert_eq!(light_band_margin_2d(14.0, 28.0, 4), 0.0);
    }

    #[test]
    fn contact_width_rounds_half_to_even_and_skips_floating_or_receiver_only_parts() {
        let g = ContactGeometry2d::REFERENCE;
        let s = contact_from_footprint_2d((-11.5, 11.0), [100, 50], &g);
        assert_eq!((s.left, s.top, s.width, s.height), (84, 44, 30, 10));
        assert_eq!(
            contact_from_footprint_2d((-12.0, 10.5), [100, 50], &g).width,
            30
        );
        assert_eq!(
            contact_from_footprint_2d((-12.0, 11.5), [100, 50], &g).width,
            32
        );
        let flat = contact_from_bbox_2d(41, [100, 50], &g);
        assert_eq!((flat.left, flat.width), (75, 49));

        let parts = [
            ProxyPart2d::new(PartShape2d::Cylinder {
                center: [0.0, -4.0],
                radii: [5.0, 3.0],
                h: [0.0, 20.0],
            }),
            ProxyPart2d::new(PartShape2d::Ellipsoid {
                center: [0.0, -4.0, 40.0],
                radii: [30.0, 10.0, 15.0],
            }),
            ProxyPart2d::new(PartShape2d::Box {
                min: [-40.0, -5.0, 0.0],
                max: [40.0, 0.0, 1.0],
            })
            .receiver_only(),
        ];
        assert_eq!(footprint_x_2d(&parts), Some((-5.0, 5.0)));
        assert_eq!(footprint_x_2d(&parts[1..]), None);

        assert_eq!(
            ContactGeometry2d::from_shadow_settings(&ShadowSettings2d::default()),
            Some(ContactGeometry2d::REFERENCE)
        );
        assert_eq!(
            ContactGeometry2d::from_shadow_settings(&ShadowSettings2d {
                contact_pad_x: 7.5,
                ..ShadowSettings2d::default()
            }),
            None
        );
        assert_eq!(
            ContactGeometry2d::from_shadow_settings(&ShadowSettings2d {
                contact_pad_x: 0.0,
                contact_height: 1.0,
                ..ShadowSettings2d::default()
            }),
            None
        );
    }

    #[test]
    fn contact_mask_clips_to_rect() {
        let spec = ContactSpec2d {
            left: -3,
            top: 0,
            width: 8,
            height: 4,
        };
        let m = ContactMaskCpu2d::new(&[spec], IRect2d::new(0, 0, 4, 4));
        let rows = pillow_ellipse_rows_2d(8, 4);
        for (y, &(a, b)) in rows.iter().enumerate() {
            let y_i64 = i64::try_from(y).unwrap();
            for x in 0..4_i64 {
                let inside = x + 3 >= i64::from(a) && x + 3 <= i64::from(b);
                assert_eq!(m.get(x, y_i64), Some(inside));
            }
        }
        assert_eq!(m.get(4, 0), None);
    }

    fn crate_box() -> ProxyPart2d {
        ProxyPart2d::new(PartShape2d::Box {
            min: [-4.0, -3.0, 0.0],
            max: [4.0, 0.0, 6.0],
        })
    }

    #[test]
    fn ground_zmax_carving_quantisation_and_tie_order_match_origin_main() {
        let p = crate_box();
        assert_eq!(ground_zmax_2d(&p.shape, [0.5, 0.25], 1.0, -1.0, None), 6.0);
        assert_eq!(
            ground_zmax_2d(&p.shape, [0.5, 0.25], 30.0, 30.0, None),
            f32::NEG_INFINITY
        );

        let carved = crate_box().carved();
        let mut alpha = vec![0_u8; 64];
        for x in 0..8 {
            alpha[7 * 8 + x] = 255;
        }
        let a = SpriteAlpha2d {
            alpha: &alpha,
            width: 8,
            height: 8,
            pivot: [4, 8],
        };
        assert_eq!(
            ground_zmax_2d(&carved.shape, [0.0, 0.0], 0.5, -0.5, Some((&a, 0.03))),
            6.0 * (0.5 / 8.0)
        );
        let all = vec![255_u8; 64];
        let a_all = SpriteAlpha2d { alpha: &all, ..a };
        assert_eq!(
            ground_zmax_2d(&carved.shape, [0.0, 0.0], 0.5, -0.5, Some((&a_all, 0.03))),
            6.0 * (7.5 / 8.0)
        );

        let bias = 15.0_f32 / 32.0;
        let mut z = 0.0_f32;
        while z < 2.0 {
            let zq = quantise_zmax_2d(z);
            assert_eq!(zq > bias, z >= bias, "z = {z}");
            z += 1.0 / 512.0;
        }

        let parts = [p, p];
        let one_alpha = [255_u8];
        let sa = SpriteAlpha2d {
            alpha: &one_alpha,
            width: 1,
            height: 1,
            pivot: [0, 0],
        };
        let c1 = CpuCaster2d {
            foot: [10, 10],
            group: 1,
            parts: &parts,
            alpha: sa,
            alpha_cutoff: 0.03,
        };
        let c2 = CpuCaster2d { group: 2, ..c1 };
        let rect = IRect2d::new(0, 0, 24, 24);
        let m = OcclusionMapCpu2d::build(&[c1, c2], [0.0, 0.0], rect, &MapBuild2d::default());
        let smp = m.lookup([10.5, 9.5]);
        assert!(smp.in_bounds);
        assert_eq!((smp.zq, smp.id), (6.0, 1));
        let out = m.lookup([-1.0, 3.0]);
        assert_eq!((out.zq, out.id, out.in_bounds), (0.0, 0, false));

        let view = IRect2d::new(0, 0, 640, 360);
        assert_eq!(
            occlusion_map_rect_2d([0.5, 0.25], 100.0, view),
            IRect2d::new(0, 0, 690, 485)
        );
        assert_eq!(
            occlusion_map_rect_2d([-0.5, -0.25], 100.0, view),
            IRect2d::new(-50, -25, 640, 460)
        );
        assert_eq!(round_margin_2d(1.0), 0.5 / 16.0);
        assert_eq!(round_margin_2d(1.0 + 1.0 / 32.0), 0.0);
        assert_eq!(round_margin_2d(0.0), f32::INFINITY);
    }

    fn test_rig(reference: bool) -> PaintedLightingRig2d {
        let l = DirectionalRigLight2d {
            l: [-0.4, -0.1, 0.91],
            d: [0.44, 0.11],
            ci: [0.6, 0.6, 0.6],
        };
        let sky = SkyRig2d {
            sky: [0.3, 0.3, 0.4],
            bounce: [0.2, 0.2, 0.2],
        };
        PaintedLightingRig2d {
            lights: vec![l],
            sky,
            lamp_scale: 0.0,
            exposure: 1.0,
            is_reference: reference,
            reference: ReferenceRig2d {
                lights: vec![l],
                sky,
            },
        }
    }

    fn post_part() -> ProxyPart2d {
        ProxyPart2d::new(PartShape2d::Box {
            min: [-3.0, -4.0, 0.0],
            max: [3.0, 0.0, 20.0],
        })
        .in_exit_group(ExitGroup2d(0))
    }

    fn cap_part() -> ProxyPart2d {
        ProxyPart2d::new(PartShape2d::Box {
            min: [-6.0, -6.0, 20.0],
            max: [6.0, 2.0, 24.0],
        })
        .in_exit_group(ExitGroup2d(0))
    }

    fn make_receiver<'a>(
        parts: &'a [ProxyPart2d],
        exits: &'a ExitSets2d,
        group: u16,
    ) -> SpriteReceiver2d<'a> {
        SpriteReceiver2d {
            foot: [50, 60],
            pivot: [20, 36],
            width: 40,
            height: 40,
            group,
            mode: ReceiverMode2d::Proxy,
            parts,
            exits,
            mask: None,
            normal_strength: 0.0,
            wrap: 0.5,
            readability_floor: 0.0,
            emissive: None,
        }
    }

    fn light_fixture(
        recv: &SpriteReceiver2d<'_>,
        cast_parts: &[ProxyPart2d],
        cast_group: u16,
        rig: &PaintedLightingRig2d,
    ) -> Vec<LitTexel2d> {
        let rgba = vec![255_u8; 40 * 40 * 4];
        let alpha = vec![255_u8; 40 * 40];
        let caster = CpuCaster2d {
            foot: [50, 60],
            group: cast_group,
            parts: cast_parts,
            alpha: SpriteAlpha2d {
                alpha: &alpha,
                width: 40,
                height: 40,
                pivot: [20, 36],
            },
            alpha_cutoff: 0.03,
        };
        let rect = IRect2d::new(0, 0, 120, 120);
        let map =
            OcclusionMapCpu2d::build(&[caster], rig.lights[0].d, rect, &MapBuild2d::default());
        let contact = ContactMaskCpu2d::new(&[], rect);
        let settings = LightingSettings2d::default();
        let maps = [Some(&map)];
        let f = LitFrameCpu2d {
            rig,
            maps: &maps,
            perturbed: &[],
            contact: &contact,
            lamps: &[],
            spot_lamps: &[],
            settings: &settings,
        };
        light_sprite_cpu_2d(recv, &rgba, &f)
    }

    #[test]
    fn exit_group_self_shadow_immunity_card_fallback_and_tie_bits_match_origin_main() {
        let parts_three = [
            post_part(),
            ProxyPart2d::new(PartShape2d::Box {
                min: [0.0; 3],
                max: [1.0; 3],
            }),
            cap_part().receiver_only(),
        ];
        let e3 = ExitSets2d::new(&parts_three);
        assert_eq!(e3.of(0), &[0, 2]);
        assert_eq!(e3.of(1), &[1]);
        assert_eq!(e3.of(2), &[0, 2]);

        let shared_parts = [post_part(), cap_part()];
        let mut lone_parts = shared_parts;
        lone_parts[0].exit_group = None;
        lone_parts[1].exit_group = None;
        let shared_exits = ExitSets2d::new(&shared_parts);
        let lone_exits = ExitSets2d::new(&lone_parts);
        let r = test_rig(false);
        let a = light_fixture(
            &make_receiver(&shared_parts, &shared_exits, 1),
            &shared_parts,
            1,
            &r,
        );
        let b = light_fixture(
            &make_receiver(&lone_parts, &lone_exits, 1),
            &lone_parts,
            1,
            &r,
        );
        let on_post = |v: &[LitTexel2d]| {
            v.iter()
                .filter(|t| t.part == Some(0) && t.h > 10.0 && t.h < 19.0 && (t.shadowed & 1) != 0)
                .count()
        };
        assert_eq!(
            on_post(&a),
            0,
            "shared ExitGroup2d must prevent cap from shadowing post"
        );
        assert!(on_post(&b) > 0, "unshared parts allow cap to shadow post");

        // Own part never self-shadows & preserves structural passthrough at reference hour.
        let single_post = [post_part()];
        let single_exits = ExitSets2d::new(&single_post);
        let lit_ref = light_fixture(
            &make_receiver(&single_post, &single_exits, 1),
            &single_post,
            1,
            &test_rig(true),
        );
        let on_part: Vec<_> = lit_ref.iter().filter(|t| t.part.is_some()).collect();
        assert!(!on_part.is_empty());
        assert!(
            on_part
                .iter()
                .all(|t| t.shadowed == 0 && t.shade.passthrough)
        );

        // Card fallback ignores own group ID and receives shadows from other group IDs.
        let no_parts: [ProxyPart2d; 0] = [];
        let empty_exits = ExitSets2d::new(&no_parts);
        let own = light_fixture(
            &make_receiver(&no_parts, &empty_exits, 7),
            &shared_parts,
            7,
            &r,
        );
        let other = light_fixture(
            &make_receiver(&no_parts, &empty_exits, 8),
            &shared_parts,
            7,
            &r,
        );
        assert!(own.iter().all(|t| t.part.is_none() && t.shadowed == 0));
        assert!(other.iter().any(|t| t.shadowed != 0));

        // Tie code bits.
        let m = TexelMargins2d {
            geom: f32::INFINITY,
            geom_flip: false,
            band: 1.0,
            lamp: f32::INFINITY,
            ao: f32::INFINITY,
            encode: 0.4,
            reconstruction: false,
        };
        assert!(!m.is_tie());
        assert_eq!(TexelMargins2d { encode: 1e-5, ..m }.tie_code(), 32);
        assert_eq!(TexelMargins2d { geom: -1e-4, ..m }.tie_code(), 1);
        assert_eq!(
            TexelMargins2d {
                reconstruction: true,
                ..m
            }
            .tie_code(),
            64
        );
        assert!(is_unit_normal_2d(CARD_NORMAL_2D));
    }
}
