//! Convex 3D `LightProxy2d` parts (`Box`, `Gable`, `Cylinder`, `Ellipsoid`, `Capsule`,
//! `Silhouette`), camera-ray `(X, Y, H)` height/normal reconstruction, exact `f64`-rounded sRGB
//! tables, and `ADR-0007` painted-art relative irradiance (`engine_render::lighting` parity,
//! zero `wgpu` or `glam` dependency, pointer-width clean).

use std::fmt;
use std::sync::{Arc, OnceLock};

use engine_gpu::TextureSlotHandle;
use serde::{Deserialize, Serialize};

use crate::look2d::LookQuality2d;
use crate::sort_key::RenderLayer2d;

/// Maximum convex parts per [`LightProxy2d`] (`8` fixed-size part loops on GPU).
pub const MAX_PROXY_PARTS_2D: u32 = 8;

/// Default carving alpha cutoff (`8.5 / 255`: halfway between byte `8` and `9`).
#[allow(clippy::cast_possible_truncation)]
pub const DEFAULT_PROXY_ALPHA_CUTOFF_2D: f32 = (8.5_f64 / 255.0) as f32;

/// Default shadow depth bias in world pixels (`15 / 32 = 0.468_75`, half a `1/16`-px step below `0.5`).
pub const SHADOW_BIAS_PX_DEFAULT_2D: f32 = 15.0 / 32.0;

/// Shading normal of an un-proxied upright 2D card texel (`[0.0, 0.6, 0.8]`, unit length).
pub const CARD_NORMAL_2D: [f32; 3] = [0.0, 0.6, 0.8];

/// Ground / upward `+H` normal (`[0.0, 0.0, 1.0]`).
pub const UP_NORMAL_2D: [f32; 3] = [0.0, 0.0, 1.0];

/// Rec. 709 linear RGB luma weights (`[0.2126, 0.7152, 0.0722]`).
pub const LUMA709_2D: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Oblique camera ray direction from ground `(sx, sy, 0)` upward (`to_plane([sx, sy + t, t]) == [sx, sy]`).
pub const CAMERA_RAY_DIR_2D: [f32; 3] = [0.0, 1.0, 1.0];

/// numpy-compatible `maximum`: propagates `NaN`; returns `b` when `a == b` (signed-zero exact).
#[inline]
#[must_use]
pub fn np_max_2d(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

/// numpy-compatible `minimum`: propagates `NaN`; returns `b` when `a == b` (signed-zero exact).
#[inline]
#[must_use]
pub fn np_min_2d(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a < b {
        a
    } else {
        b
    }
}

/// numpy-compatible `clip(x, lo, hi)` (`minimum(maximum(x, lo), hi)` with `NaN` passthrough).
#[inline]
#[must_use]
pub fn np_clip_2d(x: f32, lo: f32, hi: f32) -> f32 {
    np_min_2d(np_max_2d(x, lo), hi)
}

/// Left-to-right 3-term sum starting from `+0.0` (`((0.0 + a0) + a1) + a2`; `ADR-0007` R2).
#[inline]
#[must_use]
pub fn sum3_2d(a: [f32; 3]) -> f32 {
    ((0.0 + a[0]) + a[1]) + a[2]
}

/// Left-to-right 3-term dot product starting from `+0.0` (`((0.0 + a0*b0) + a1*b1) + a2*b2`; never fused).
#[inline]
#[must_use]
pub fn dot3_2d(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((0.0 + a[0] * b[0]) + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn normalize_guarded_2d(v: [f32; 3], floor: f32) -> [f32; 3] {
    let len = dot3_2d(v, v).sqrt();
    let m = np_max_2d(len, floor);
    [v[0] / m, v[1] / m, v[2] / m]
}

/// Exit group ID of a [`ProxyPart2d`] (`ADR-0007` §5: interpenetrating parts in the same exit
/// group never shadow one another).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExitGroup2d(pub u8);

/// Ridge orientation of a [`PartShape2d::Gable`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GableAxis2d {
    /// Ridge runs along `Y` (gable end faces viewer; roof slopes in `X`).
    #[default]
    Y,
    /// Ridge runs along `X` (roof slopes in `Y`).
    X,
}

/// One convex 3D stand-in shape in `(X, Y, H)` world pixels relative to a sprite's foot pivot
/// (`ADR-0007` §3 + `ADR-0008` §1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartShape2d {
    /// Axis-aligned box `min..=max` in `(X, Y, H)`.
    Box {
        /// Minimum `[X, Y, H]`.
        min: [f32; 3],
        /// Maximum `[X, Y, H]`.
        max: [f32; 3],
    },
    /// Walls `min..max × 0..eave` plus two pitched roof planes meeting at `ridge` along `axis`.
    Gable {
        /// Minimum ground `[X, Y]`.
        min: [f32; 2],
        /// Maximum ground `[X, Y]`.
        max: [f32; 2],
        /// Wall eave height `H`.
        eave: f32,
        /// Roof ridge height `H` (`>= eave`).
        ridge: f32,
        /// Ridge axis (`Y` or `X`).
        axis: GableAxis2d,
    },
    /// Elliptic vertical cylinder with flat caps at `h[0]` and `h[1]`.
    Cylinder {
        /// Ground center `[X, Y]`.
        center: [f32; 2],
        /// Ground semi-axes `[rx, ry]` (`> 0`).
        radii: [f32; 2],
        /// Height span `[h_min, h_max]`.
        h: [f32; 2],
    },
    /// Ellipsoid centered at `center` with semi-axes `radii` (`> 0`).
    Ellipsoid {
        /// Center `[X, Y, H]`.
        center: [f32; 3],
        /// Semi-axes `[rx, ry, rh]` (`> 0`).
        radii: [f32; 3],
    },
    /// Vertical capsule with flat sole at `h[0]` and rounded hemisphere top reaching `h[1]`.
    Capsule {
        /// Ground center `[X, Y]`.
        center: [f32; 2],
        /// Cylinder & cap radius (`> 0`).
        radius: f32,
        /// Height span `[h_min, h_max]`.
        h: [f32; 2],
    },
    /// Thin alpha-carved slab `x[0]..=x[1] × (plane_y - thickness)..=plane_y × h[0]..=h[1]`.
    Silhouette {
        /// Front face `Y` relative to foot.
        plane_y: f32,
        /// Depth thickness along `-Y` (`>= 0`).
        thickness: f32,
        /// Horizontal `[x_min, x_max]` span.
        x: [f32; 2],
        /// Vertical `[h_min, h_max]` span.
        h: [f32; 2],
        /// Alpha threshold (`alpha > alpha_cutoff`).
        alpha_cutoff: f32,
    },
}

/// One convex part of a [`LightProxy2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProxyPart2d {
    /// Convex shape in `(X, Y, H)` relative to the sprite pivot.
    pub shape: PartShape2d,
    /// Whether the sprite's source alpha carves this part while casting shadows.
    pub carve: bool,
    /// `false` makes this a receiver-only part (shapes height/normal reconstruction without casting).
    pub casts: bool,
    /// Optional shared exit group preventing self-shadowing across interpenetrating parts.
    pub exit_group: Option<ExitGroup2d>,
}

impl ProxyPart2d {
    /// Creates an uncarved, shadow-casting part with no exit group.
    #[must_use]
    pub const fn new(shape: PartShape2d) -> Self {
        Self {
            shape,
            carve: false,
            casts: true,
            exit_group: None,
        }
    }

    /// Marks this part as alpha-carved by the sprite's texture.
    #[must_use]
    pub const fn carved(mut self) -> Self {
        self.carve = true;
        self
    }

    /// Marks this part as receiver-only (`casts = false`).
    #[must_use]
    pub const fn receiver_only(mut self) -> Self {
        self.casts = false;
        self
    }

    /// Assigns this part to `group`.
    #[must_use]
    pub const fn in_exit_group(mut self, group: ExitGroup2d) -> Self {
        self.exit_group = Some(group);
        self
    }

    /// Returns `true` when the sprite's alpha gates this part (`Silhouette` is always carved).
    #[must_use]
    pub const fn is_carved(&self) -> bool {
        self.carve || matches!(self.shape, PartShape2d::Silhouette { .. })
    }
}

/// Optional per-sprite greyscale/R8 mask splitting receiver texels (`red > 127`) into an inside
/// [`ExitGroup2d`] vs outside parts (`ADR-0007` §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiverMask2d {
    /// Registered mask texture slot (`red > 127` = inside `group`).
    pub texture: TextureSlotHandle,
    /// Exit group tested first for inside texels and excluded for outside texels.
    pub group: ExitGroup2d,
}

impl ReceiverMask2d {
    /// Creates a [`ReceiverMask2d`] pairing `texture` with `group`.
    #[must_use]
    pub const fn new(texture: TextureSlotHandle, group: ExitGroup2d) -> Self {
        Self { texture, group }
    }

    /// Evaluates whether pixel `(x, y)` of an RGBA8 mask (`width × height`) is inside (`red > 127`).
    #[must_use]
    pub fn texel_inside_rgba8(
        width: u32,
        height: u32,
        rgba8: &[u8],
        x: u32,
        y: u32,
    ) -> Option<bool> {
        if x >= width || y >= height {
            return None;
        }
        let idx = usize::try_from((u64::from(y) * u64::from(width) + u64::from(x)) * 4).ok()?;
        rgba8.get(idx).map(|&r| r > 127)
    }
}

/// Validation failure returned by [`LightProxy2d::validate`] (`engine_render::lighting::ProxyError` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxyError2d {
    /// More than [`MAX_PROXY_PARTS_2D`] parts were supplied (`fixed-width` count).
    TooManyParts(u32),
    /// Part `part` contains a `NaN` or `±Inf` parameter.
    NonFinite {
        /// Zero-based part index.
        part: u8,
    },
    /// Part `part` has an empty/reversed interval, non-positive radius, or zero-span gable.
    BadInterval {
        /// Zero-based part index.
        part: u8,
    },
    /// `texel_scale` is not finite and strictly positive.
    BadTexelScale,
    /// `wrap`, `normal_strength`, or `alpha_cutoff` is non-finite.
    NonFiniteSetting,
    /// `receiver_mask`'s group holds either `0` parts or *every* part of the proxy.
    BadReceiverMask,
}

impl fmt::Display for ProxyError2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyParts(n) => {
                write!(f, "light proxy has {n} parts (max {MAX_PROXY_PARTS_2D})")
            }
            Self::NonFinite { part } => write!(f, "light proxy part {part} is not finite"),
            Self::BadInterval { part } => {
                write!(f, "light proxy part {part} has an empty or reversed extent")
            }
            Self::BadTexelScale => write!(f, "light proxy texel_scale must be finite and > 0"),
            Self::NonFiniteSetting => write!(f, "light proxy settings must be finite"),
            Self::BadReceiverMask => write!(
                f,
                "light proxy receiver mask group must hold some but not all parts"
            ),
        }
    }
}

impl std::error::Error for ProxyError2d {}

/// 3D convex stand-in attached to a 2D sprite for height/normal reconstruction, oblique mesh
/// depth comparison, and shadow casting (`ADR-0007` §3).
#[derive(Debug, Clone, PartialEq)]
pub struct LightProxy2d {
    /// Convex parts (at most [`MAX_PROXY_PARTS_2D`]).
    pub parts: Arc<[ProxyPart2d]>,
    /// Master shadow-casting flag (`false` makes every part receiver-only).
    pub casts: bool,
    /// Directional wrap factor (`0.5` default).
    pub wrap: f32,
    /// Blend weight (`0.0..=1.0`, default `0.0`) from [`CARD_NORMAL_2D`] toward the part normal.
    pub normal_strength: f32,
    /// Carving alpha cutoff for non-`Silhouette` parts ([`DEFAULT_PROXY_ALPHA_CUTOFF_2D`]).
    pub alpha_cutoff: f32,
    /// World pixels per texture texel (`1.0` default; `0.5` for `2×` HD art drawn at half scale).
    pub texel_scale: f32,
    /// Optional receiver mask splitting inside/outside part groups.
    pub receiver_mask: Option<ReceiverMask2d>,
}

impl LightProxy2d {
    /// Creates a casting [`LightProxy2d`] with `wrap = 0.5`, `normal_strength = 0.0`,
    /// `alpha_cutoff = DEFAULT_PROXY_ALPHA_CUTOFF_2D`, `texel_scale = 1.0`, and no receiver mask.
    #[must_use]
    pub fn new(parts: impl Into<Arc<[ProxyPart2d]>>) -> Self {
        Self {
            parts: parts.into(),
            casts: true,
            wrap: 0.5,
            normal_strength: 0.0,
            alpha_cutoff: DEFAULT_PROXY_ALPHA_CUTOFF_2D,
            texel_scale: 1.0,
            receiver_mask: None,
        }
    }

    /// Sets [`Self::casts`].
    #[must_use]
    pub const fn with_casts(mut self, casts: bool) -> Self {
        self.casts = casts;
        self
    }

    /// Sets [`Self::wrap`].
    #[must_use]
    pub const fn with_wrap(mut self, wrap: f32) -> Self {
        self.wrap = wrap;
        self
    }

    /// Sets [`Self::normal_strength`].
    #[must_use]
    pub const fn with_normal_strength(mut self, normal_strength: f32) -> Self {
        self.normal_strength = normal_strength;
        self
    }

    /// Sets [`Self::alpha_cutoff`].
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.alpha_cutoff = alpha_cutoff;
        self
    }

    /// Sets [`Self::texel_scale`].
    #[must_use]
    pub const fn with_texel_scale(mut self, texel_scale: f32) -> Self {
        self.texel_scale = texel_scale;
        self
    }

    /// Attaches a [`ReceiverMask2d`].
    #[must_use]
    pub const fn with_receiver_mask(mut self, mask: ReceiverMask2d) -> Self {
        self.receiver_mask = Some(mask);
        self
    }

    /// Validates part count (`<= MAX_PROXY_PARTS_2D`), finiteness, non-empty intervals, positive
    /// `texel_scale`, and receiver-mask partition invariants.
    pub fn validate(&self) -> Result<(), ProxyError2d> {
        let len_u32 = u32::try_from(self.parts.len()).unwrap_or(u32::MAX);
        if len_u32 > MAX_PROXY_PARTS_2D {
            return Err(ProxyError2d::TooManyParts(len_u32));
        }
        if ![self.wrap, self.normal_strength, self.alpha_cutoff]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(ProxyError2d::NonFiniteSetting);
        }
        if !(self.texel_scale.is_finite() && self.texel_scale > 0.0) {
            return Err(ProxyError2d::BadTexelScale);
        }
        for (i, part) in self.parts.iter().enumerate() {
            let idx = u8::try_from(i).unwrap_or(u8::MAX);
            validate_part_shape_2d(&part.shape, idx)?;
        }
        if let Some(mask) = &self.receiver_mask {
            let inside = self
                .parts
                .iter()
                .filter(|p| p.exit_group == Some(mask.group))
                .count();
            if inside == 0 || inside == self.parts.len() {
                return Err(ProxyError2d::BadReceiverMask);
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_part_shape_2d(shape: &PartShape2d, part: u8) -> Result<(), ProxyError2d> {
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
    let (ok_finite, ok_interval) = match *shape {
        PartShape2d::Box { min, max } => (
            finite(&min) && finite(&max),
            min[0] <= max[0] && min[1] <= max[1] && min[2] <= max[2],
        ),
        PartShape2d::Gable {
            min,
            max,
            eave,
            ridge,
            axis,
        } => {
            let span = match axis {
                GableAxis2d::Y => max[0] > min[0],
                GableAxis2d::X => max[1] > min[1],
            };
            (
                finite(&[min[0], min[1], max[0], max[1], eave, ridge]),
                min[0] <= max[0] && min[1] <= max[1] && span && eave >= 0.0 && eave <= ridge,
            )
        }
        PartShape2d::Cylinder { center, radii, h } => (
            finite(&[center[0], center[1], radii[0], radii[1], h[0], h[1]]),
            radii[0] > 0.0 && radii[1] > 0.0 && h[0] <= h[1],
        ),
        PartShape2d::Ellipsoid { center, radii } => (
            finite(&center) && finite(&radii),
            radii[0] > 0.0 && radii[1] > 0.0 && radii[2] > 0.0,
        ),
        PartShape2d::Capsule { center, radius, h } => (
            finite(&[center[0], center[1], radius, h[0], h[1]]),
            radius > 0.0 && h[0] <= h[1],
        ),
        PartShape2d::Silhouette {
            plane_y,
            thickness,
            x,
            h,
            alpha_cutoff,
        } => (
            finite(&[plane_y, thickness, x[0], x[1], h[0], h[1], alpha_cutoff]),
            thickness >= 0.0 && x[0] <= x[1] && h[0] <= h[1],
        ),
    };
    if !ok_finite {
        Err(ProxyError2d::NonFinite { part })
    } else if !ok_interval {
        Err(ProxyError2d::BadInterval { part })
    } else {
        Ok(())
    }
}

/// Ray–convex-part intersection interval `[t0, t1]` along `P(t) = O + t · D` (`engine_render::lighting::cpu::shapes::Interval` parity).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartInterval2d {
    /// `true` iff the line intersects the convex part.
    pub hit: bool,
    /// Entry parameter along `O + t · D`.
    pub t0: f32,
    /// Exit parameter along `O + t · D`.
    pub t1: f32,
    /// Unit outward normal at exit `t1`.
    pub n1: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
struct HalfPlane2d {
    n: [f32; 3],
    c: f32,
    unit: [f32; 3],
}

impl HalfPlane2d {
    fn new(n: [f32; 3], c: f32) -> Self {
        let len = dot3_2d(n, n).sqrt();
        Self {
            n,
            c,
            unit: [n[0] / len, n[1] / len, n[2] / len],
        }
    }
}

#[inline]
fn neg_pos_zero(v: f32) -> f32 {
    0.0 - v
}

fn box_planes_2d(mn: [f32; 3], mx: [f32; 3]) -> [HalfPlane2d; 6] {
    [
        HalfPlane2d::new([1.0, 0.0, 0.0], mx[0]),
        HalfPlane2d::new([-1.0, 0.0, 0.0], neg_pos_zero(mn[0])),
        HalfPlane2d::new([0.0, 1.0, 0.0], mx[1]),
        HalfPlane2d::new([0.0, -1.0, 0.0], neg_pos_zero(mn[1])),
        HalfPlane2d::new([0.0, 0.0, 1.0], mx[2]),
        HalfPlane2d::new([0.0, 0.0, -1.0], neg_pos_zero(mn[2])),
    ]
}

fn gable_planes_2d(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    eave: f32,
    ridge: f32,
    axis: GableAxis2d,
) -> [HalfPlane2d; 7] {
    let (x0d, y0d, x1d, y1d) = (f64::from(x0), f64::from(y0), f64::from(x1), f64::from(y1));
    let (e, r) = (f64::from(eave), f64::from(ridge));
    let (c, half) = match axis {
        GableAxis2d::Y => ((x0d + x1d) / 2.0, (x1d - x0d) / 2.0),
        GableAxis2d::X => ((y0d + y1d) / 2.0, (y1d - y0d) / 2.0),
    };
    let k = (r - e) / half;
    #[allow(clippy::cast_possible_truncation)]
    let kf = k as f32;
    let (front, back) = match axis {
        GableAxis2d::Y => ([kf, 0.0, 1.0], [-kf, 0.0, 1.0]),
        GableAxis2d::X => ([0.0, kf, 1.0], [0.0, -kf, 1.0]),
    };
    #[allow(clippy::cast_possible_truncation)]
    let (c_front, c_back) = ((r + k * c) as f32, (r - k * c) as f32);
    [
        HalfPlane2d::new([1.0, 0.0, 0.0], x1),
        HalfPlane2d::new([-1.0, 0.0, 0.0], neg_pos_zero(x0)),
        HalfPlane2d::new([0.0, 1.0, 0.0], y1),
        HalfPlane2d::new([0.0, -1.0, 0.0], neg_pos_zero(y0)),
        HalfPlane2d::new([0.0, 0.0, -1.0], 0.0),
        HalfPlane2d::new(front, c_front),
        HalfPlane2d::new(back, c_back),
    ]
}

fn poly_interval_2d(o: [f32; 3], d: [f32; 3], planes: &[HalfPlane2d]) -> PartInterval2d {
    let mut t0 = f32::NEG_INFINITY;
    let mut t1 = f32::INFINITY;
    let mut n1 = [0.0_f32; 3];
    let mut ok = true;
    for p in planes {
        let nd = dot3_2d(d, p.n);
        let no = dot3_2d(o, p.n);
        if nd > 0.0 {
            let t = (p.c - no) / nd;
            if t < t1 {
                t1 = t;
                n1 = p.unit;
            }
        } else if nd < 0.0 {
            let t = (p.c - no) / nd;
            if t > t0 {
                t0 = t;
            }
        } else if no > p.c {
            ok = false;
        }
    }
    PartInterval2d {
        hit: ok && t0 <= t1,
        t0,
        t1,
        n1,
    }
}

#[inline]
fn quad_roots_2d(a: f32, b: f32, c: f32) -> (bool, f32, f32) {
    let disc = b * b - 4.0 * a * c;
    let s = np_max_2d(disc, 0.0).sqrt();
    (disc >= 0.0, (-b - s) / (2.0 * a), (-b + s) / (2.0 * a))
}

fn ellipsoid_interval_2d(o: [f32; 3], d: [f32; 3], c: [f32; 3], r: [f32; 3]) -> PartInterval2d {
    let oo = [
        (o[0] - c[0]) / r[0],
        (o[1] - c[1]) / r[1],
        (o[2] - c[2]) / r[2],
    ];
    let dd = [d[0] / r[0], d[1] / r[1], d[2] / r[2]];
    let a = dot3_2d(dd, dd);
    let b = 2.0 * dot3_2d(oo, dd);
    let cc = dot3_2d(oo, oo) - 1.0;
    let (ok, t0, t1) = quad_roots_2d(a, b, cc);
    let p = [o[0] + t1 * d[0], o[1] + t1 * d[1], o[2] + t1 * d[2]];
    let g = [
        (p[0] - c[0]) / (r[0] * r[0]),
        (p[1] - c[1]) / (r[1] * r[1]),
        (p[2] - c[2]) / (r[2] * r[2]),
    ];
    PartInterval2d {
        hit: ok,
        t0,
        t1,
        n1: normalize_guarded_2d(g, 1e-9),
    }
}

fn cylinder_interval_2d(
    o: [f32; 3],
    d: [f32; 3],
    c: [f32; 2],
    r: [f32; 2],
    h0: f32,
    h1: f32,
) -> PartInterval2d {
    let oo = [(o[0] - c[0]) / r[0], (o[1] - c[1]) / r[1]];
    let dd = [d[0] / r[0], d[1] / r[1]];
    let a = dd[0] * dd[0] + dd[1] * dd[1];
    let b = 2.0 * ((0.0 + oo[0] * dd[0]) + oo[1] * dd[1]);
    let cc = (oo[0] * oo[0] + oo[1] * oo[1]) - 1.0;
    let vert = a <= 1e-12;
    let (okq, ta, tb) = if vert {
        let inside = cc <= 0.0;
        let (lo, hi) = if inside {
            (f32::NEG_INFINITY, f32::INFINITY)
        } else {
            (f32::INFINITY, f32::NEG_INFINITY)
        };
        (inside, lo, hi)
    } else {
        quad_roots_2d(a, b, cc)
    };
    let dh = d[2];
    let (hl, hh) = if dh == 0.0 {
        if o[2] >= h0 && o[2] <= h1 {
            (f32::NEG_INFINITY, f32::INFINITY)
        } else {
            (f32::INFINITY, f32::NEG_INFINITY)
        }
    } else {
        let u0 = (h0 - o[2]) / dh;
        let u1 = (h1 - o[2]) / dh;
        (np_min_2d(u0, u1), np_max_2d(u0, u1))
    };
    let t0 = np_max_2d(ta, hl);
    let t1 = np_min_2d(tb, hh);
    let tp = if t1.is_finite() { t1 } else { 0.0 };
    let p = [o[0] + tp * d[0], o[1] + tp * d[1], o[2] + tp * d[2]];
    let n = if tb <= hh {
        [
            (p[0] - c[0]) / (r[0] * r[0]),
            (p[1] - c[1]) / (r[1] * r[1]),
            0.0,
        ]
    } else {
        [0.0, 0.0, if dh >= 0.0 { 1.0 } else { -1.0 }]
    };
    PartInterval2d {
        hit: okq && t0 <= t1,
        t0,
        t1,
        n1: normalize_guarded_2d(n, 1e-9),
    }
}

fn capsule_interval_2d(
    o: [f32; 3],
    d: [f32; 3],
    c: [f32; 2],
    r: f32,
    h: [f32; 2],
) -> PartInterval2d {
    let a = f64::from(h[1]) - f64::from(r);
    let h0 = f64::from(h[0]);
    #[allow(clippy::cast_possible_truncation)]
    let af = a as f32;
    let cyl = (a > h0).then(|| cylinder_interval_2d(o, d, c, [r, r], h[0], af));
    let s = ellipsoid_interval_2d(o, d, [c[0], c[1], af], [r, r, r]);
    #[allow(clippy::cast_possible_truncation)]
    let lo = a.max(h0) as f32;
    let dh = d[2];
    let u = (lo - o[2]) / dh;
    let t0s = if dh > 0.0 { np_max_2d(s.t0, u) } else { s.t0 };
    let sole_clamped_exit = dh < 0.0 && u < s.t1;
    let t1s = if sole_clamped_exit { u } else { s.t1 };
    let n1s = if sole_clamped_exit {
        [0.0, 0.0, -1.0]
    } else {
        s.n1
    };
    let oks = s.hit && t0s <= t1s && !(dh == 0.0 && o[2] < lo);
    let Some(cy) = cyl else {
        return PartInterval2d {
            hit: oks,
            t0: t0s,
            t1: t1s,
            n1: n1s,
        };
    };
    let okc = cy.hit;
    let (t0, t1) = if okc && oks {
        (np_min_2d(cy.t0, t0s), np_max_2d(cy.t1, t1s))
    } else if okc {
        (cy.t0, cy.t1)
    } else {
        (t0s, t1s)
    };
    let use_s = oks && (!okc || t1s >= cy.t1);
    PartInterval2d {
        hit: okc || oks,
        t0,
        t1,
        n1: if use_s { n1s } else { cy.n1 },
    }
}

/// Closed-form interval `[t0, t1]` + exit normal `n1` of line `O + t · D` through `shape`
/// (`engine_render::lighting::cpu::shapes::part_interval` bit-exact parity).
#[must_use]
pub fn part_interval_2d(shape: &PartShape2d, o: [f32; 3], d: [f32; 3]) -> PartInterval2d {
    match *shape {
        PartShape2d::Box { min, max } => poly_interval_2d(o, d, &box_planes_2d(min, max)),
        PartShape2d::Silhouette {
            plane_y,
            thickness,
            x,
            h,
            ..
        } => {
            #[allow(clippy::cast_possible_truncation)]
            let y0 = (f64::from(plane_y) - f64::from(thickness)) as f32;
            poly_interval_2d(
                o,
                d,
                &box_planes_2d([x[0], y0, h[0]], [x[1], plane_y, h[1]]),
            )
        }
        PartShape2d::Gable {
            min,
            max,
            eave,
            ridge,
            axis,
        } => poly_interval_2d(
            o,
            d,
            &gable_planes_2d(min[0], min[1], max[0], max[1], eave, ridge, axis),
        ),
        PartShape2d::Ellipsoid { center, radii } => ellipsoid_interval_2d(o, d, center, radii),
        PartShape2d::Cylinder { center, radii, h } => {
            cylinder_interval_2d(o, d, center, radii, h[0], h[1])
        }
        PartShape2d::Capsule { center, radius, h } => capsule_interval_2d(o, d, center, radius, h),
    }
}

/// Forward ray coverage `Some((max(t0, 0), t1))` iff `O + t · D` (`t >= 0`) meets `shape`.
#[must_use]
pub fn part_cover_2d(shape: &PartShape2d, o: [f32; 3], d: [f32; 3]) -> Option<(f32, f32)> {
    let iv = part_interval_2d(shape, o, d);
    let t0c = np_max_2d(iv.t0, 0.0);
    (iv.hit && iv.t1 >= t0c).then_some((t0c, iv.t1))
}

/// Axis-aligned `(min, max)` bounds of `shape` in `f64` with bottom clamped to `H >= 0.0`.
#[must_use]
pub fn part_aabb_2d(shape: &PartShape2d) -> ([f64; 3], [f64; 3]) {
    let f = f64::from;
    let (mut mn, mx) = match *shape {
        PartShape2d::Box { min, max } => (
            [f(min[0]), f(min[1]), f(min[2])],
            [f(max[0]), f(max[1]), f(max[2])],
        ),
        PartShape2d::Silhouette {
            plane_y,
            thickness,
            x,
            h,
            ..
        } => (
            [f(x[0]), f(plane_y) - f(thickness), f(h[0])],
            [f(x[1]), f(plane_y), f(h[1])],
        ),
        PartShape2d::Gable {
            min,
            max,
            eave,
            ridge,
            ..
        } => (
            [f(min[0]), f(min[1]), 0.0],
            [f(max[0]), f(max[1]), f(ridge).max(f(eave))],
        ),
        PartShape2d::Cylinder { center, radii, h } => (
            [
                f(center[0]) - f(radii[0]),
                f(center[1]) - f(radii[1]),
                f(h[0]),
            ],
            [
                f(center[0]) + f(radii[0]),
                f(center[1]) + f(radii[1]),
                f(h[1]),
            ],
        ),
        PartShape2d::Ellipsoid { center, radii } => (
            [
                f(center[0]) - f(radii[0]),
                f(center[1]) - f(radii[1]),
                f(center[2]) - f(radii[2]),
            ],
            [
                f(center[0]) + f(radii[0]),
                f(center[1]) + f(radii[1]),
                f(center[2]) + f(radii[2]),
            ],
        ),
        PartShape2d::Capsule { center, radius, h } => (
            [f(center[0]) - f(radius), f(center[1]) - f(radius), f(h[0])],
            [f(center[0]) + f(radius), f(center[1]) + f(radius), f(h[1])],
        ),
    };
    mn[2] = mn[2].max(0.0);
    (mn, mx)
}

/// Reconstructed `(H, own_part, normal)` of a sprite receiver texel at `(sx, sy)` relative to its foot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProxyReconstruction2d {
    /// Reconstructed height `H` above the sprite's ground base (`0.0` for ground receivers;
    /// `max(0, -sy)` on card fallback).
    pub h: f32,
    /// Front-most hit part index (`None` = upright card fallback).
    pub part: Option<u8>,
    /// Outward surface normal of `part` (`[0.0; 3]` on card/ground fallback).
    pub normal: [f32; 3],
}

/// Front-most convex part hit by the oblique camera ray `O = [sx, sy, 0], D = [0, 1, 1]` over
/// `subset` in order (`t1 > best` keeps earlier part on ties).
#[must_use]
pub fn raycast_camera_proxy_2d(
    parts: &[ProxyPart2d],
    subset: impl IntoIterator<Item = u8>,
    sx: f32,
    sy: f32,
) -> Option<(f32, u8, [f32; 3])> {
    let mut best = f32::NEG_INFINITY;
    let mut hit = None;
    for i in subset {
        let Some(part) = parts.get(usize::from(i)) else {
            continue;
        };
        let iv = part_interval_2d(&part.shape, [sx, sy, 0.0], CAMERA_RAY_DIR_2D);
        if iv.hit && iv.t1 >= np_max_2d(iv.t0, 0.0) && iv.t1 > best {
            best = iv.t1;
            hit = Some((iv.t1, i, iv.n1));
        }
    }
    hit
}

/// Reconstructs height `H`, hit part index, and outward normal for a sprite texel at `(sx, sy)`
/// relative to its foot (`engine_render::lighting::cpu::receive::reconstruct` parity).
#[must_use]
pub fn reconstruct_proxy_2d(
    parts: &[ProxyPart2d],
    ground: bool,
    mask: Option<(bool, ExitGroup2d)>,
    sx: f32,
    sy: f32,
) -> ProxyReconstruction2d {
    let card = ProxyReconstruction2d {
        h: np_max_2d(0.0, 0.0 - sy),
        part: None,
        normal: [0.0; 3],
    };
    if ground {
        return ProxyReconstruction2d { h: 0.0, ..card };
    }
    let count_u8 = u8::try_from(parts.len().min(usize::from(u8::MAX))).unwrap_or(0);
    if count_u8 == 0 {
        return card;
    }
    let all = || 0..count_u8;
    let found = match mask {
        None => raycast_camera_proxy_2d(parts, all(), sx, sy),
        Some((true, g)) => raycast_camera_proxy_2d(
            parts,
            all().filter(|&j| parts[usize::from(j)].exit_group == Some(g)),
            sx,
            sy,
        )
        .or_else(|| raycast_camera_proxy_2d(parts, all(), sx, sy)),
        Some((false, g)) => raycast_camera_proxy_2d(
            parts,
            all().filter(|&j| parts[usize::from(j)].exit_group != Some(g)),
            sx,
            sy,
        ),
    };
    match found {
        Some((t, part, n)) => ProxyReconstruction2d {
            h: t,
            part: Some(part),
            normal: n,
        },
        None => card,
    }
}

/// Highest exit `t1` of light ray `((q + 0.5) - foot, 0) + t · (-d.x, -d.y, 1)` through `set`
/// (`-∞` when no part in `set` is crossed; `ADR-0007` §5 exit-group self-shadow rule).
#[must_use]
pub fn exit_height_2d(
    parts: &[ProxyPart2d],
    set: &[u8],
    q_texel: [i64; 2],
    foot_px: [i32; 2],
    shadow_offset_d: [f32; 2],
) -> f32 {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let o = [
        ((q_texel[0].saturating_sub(i64::from(foot_px[0]))) as f64 + 0.5) as f32,
        ((q_texel[1].saturating_sub(i64::from(foot_px[1]))) as f64 + 0.5) as f32,
        0.0,
    ];
    let dir = [-shadow_offset_d[0], -shadow_offset_d[1], 1.0];
    let mut ex = f32::NEG_INFINITY;
    for &j in set {
        if let Some(part) = parts.get(usize::from(j)) {
            let iv = part_interval_2d(&part.shape, o, dir);
            if iv.hit && iv.t1 >= np_max_2d(iv.t0, 0.0) {
                ex = np_max_2d(ex, iv.t1);
            }
        }
    }
    ex
}

// ============================================================================
// Lighting v1 Settings, Tiers, Exact f64-Rounded sRGB Tables & Relative Shade
// ============================================================================

/// Contact sky-occlusion settings (`engine_render::lighting::AoSettings` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AoSettings2d {
    /// Vertical reach in world pixels above `H = 0` (`7.75` default).
    pub reach: f32,
    /// Maximum sky occlusion fraction (`0.5` default).
    pub strength: f32,
    /// Quantization steps (`2` default).
    pub bands: u32,
}

impl Default for AoSettings2d {
    fn default() -> Self {
        Self {
            reach: 7.75,
            strength: 0.5,
            bands: 2,
        }
    }
}

/// Active 2D lighting tier (`engine_render::lighting::LightingTier` parity).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum LightingTier2d {
    /// Lighting v1 disabled (zero GPU cost).
    #[default]
    Off,
    /// Low-quality proxy shadow mask only (`LookQuality2d::Low`).
    ProxyMask,
    /// Full directional + hemispherical sky + point/spot relative painted-art lighting (`Medium`/`High`).
    Lit,
}

/// Lighting v1 settings (`engine_render::lighting::LightingSettings` parity; `enabled = false` by default).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightingSettings2d {
    /// Master switch (`false` by default — zero GPU cost when unused).
    pub enabled: bool,
    /// Highest tier permitted regardless of `LookQuality2d` (`LightingTier2d::Lit` default).
    pub mode_cap: LightingTier2d,
    /// Directional sun/moon quantization bands (`3` default).
    pub sun_bands: u32,
    /// Wrap factor `w` for ground/card receivers (`0.5` default).
    pub wrap: f32,
    /// Divides `E / E_ref` (`1.0` default).
    pub exposure: f32,
    /// Upper clamp on `E / (E_ref * exposure)` (`4.0` default).
    pub max_gain: f32,
    /// Shadow depth bias in world pixels (`15.0 / 32.0 = 0.468_75` default).
    pub shadow_bias_px: f32,
    /// Minimum shadow-casting light elevation in degrees (`50.0` default).
    pub min_shadow_elevation_deg: f32,
    /// Shadow direction quantization step in degrees (`1.0` default).
    pub shadow_step_deg: f32,
    /// Contact sky occlusion settings.
    pub ao: AoSettings2d,
    /// Emissive tint luma gain `G_t` (`2.5` default).
    pub emissive_tint_gain: f32,
    /// Default height `H` in world pixels for `PointLight2d` without explicit height (`16.0` default).
    pub default_point_height: f32,
    /// Layers strictly `< ground_layers_below` resolve `Auto` to `Ground` (`RenderLayer2d::ACTORS`).
    pub ground_layers_below: RenderLayer2d,
    /// Layers `>= unlit_from` resolve `Auto` to `Unlit` (`RenderLayer2d::VFX`).
    pub unlit_from: RenderLayer2d,
    /// Maximum point/spot lights per lit instance (`32`, clamped to `32`).
    pub max_lights: u32,
    /// How far lamp-dominated texels bypass the color-grade LUT (`1.0` default).
    pub light_grade_bypass: f32,
}

impl Default for LightingSettings2d {
    fn default() -> Self {
        Self {
            enabled: false,
            mode_cap: LightingTier2d::Lit,
            sun_bands: 3,
            wrap: 0.5,
            exposure: 1.0,
            max_gain: 4.0,
            shadow_bias_px: SHADOW_BIAS_PX_DEFAULT_2D,
            min_shadow_elevation_deg: 50.0,
            shadow_step_deg: 1.0,
            ao: AoSettings2d::default(),
            emissive_tint_gain: 2.5,
            default_point_height: 16.0,
            ground_layers_below: RenderLayer2d::ACTORS,
            unlit_from: RenderLayer2d::VFX,
            max_lights: 32,
            light_grade_bypass: 1.0,
        }
    }
}

impl LightingSettings2d {
    /// Resolves effective [`LightingTier2d`] for `quality`, capped by [`Self::mode_cap`].
    #[must_use]
    pub fn tier(&self, quality: LookQuality2d) -> LightingTier2d {
        if !self.enabled {
            return LightingTier2d::Off;
        }
        let by_quality = match quality {
            LookQuality2d::Off => LightingTier2d::Off,
            LookQuality2d::Low => LightingTier2d::ProxyMask,
            LookQuality2d::Medium | LookQuality2d::High => LightingTier2d::Lit,
        };
        by_quality.min(self.mode_cap)
    }

    /// `max_lights` clamped to `32` (one 32-bit light mask per instance).
    #[must_use]
    pub fn max_lights_clamped(&self) -> u32 {
        self.max_lights.min(32)
    }
}

/// Exact `f64`-rounded 256-entry sRGB decode table and 255-entry half-step encode thresholds (`ADR-0007` §10).
#[derive(Debug, Clone, PartialEq)]
pub struct SrgbTables2d {
    /// `decode[b] = f32(srgb_to_linear(b / 255))`.
    pub decode: [f32; 256],
    /// `thresholds[b] = f32(srgb_to_linear((b + 0.5) / 255))`.
    pub thresholds: [f32; 255],
}

/// IEC 61966-2-1 sRGB electro-optical transfer function evaluated in `f64`.
#[must_use]
pub fn srgb_decode_f64_2d(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Process-wide [`SrgbTables2d`] computed once in `f64` and rounded once to `f32`.
#[must_use]
pub fn srgb_tables_2d() -> &'static SrgbTables2d {
    static TABLES: OnceLock<SrgbTables2d> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut decode = [0.0_f32; 256];
        let mut thresholds = [0.0_f32; 255];
        for (i, d) in decode.iter_mut().enumerate() {
            let idx = u32::try_from(i).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            {
                *d = srgb_decode_f64_2d(f64::from(idx) / 255.0) as f32;
            }
        }
        for (i, t) in thresholds.iter_mut().enumerate() {
            let idx = u32::try_from(i).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            {
                *t = srgb_decode_f64_2d((f64::from(idx) + 0.5) / 255.0) as f32;
            }
        }
        SrgbTables2d { decode, thresholds }
    })
}

/// Linear `f32` value of sRGB byte `b` (`srgb_tables_2d().decode[b]`).
#[inline]
#[must_use]
pub fn srgb_decode_2d(b: u8) -> f32 {
    srgb_tables_2d().decode[usize::from(b)]
}

/// Encodes linear `f32` value `v` to sRGB byte via binary search over `srgb_tables_2d().thresholds`.
#[inline]
#[must_use]
pub fn srgb_encode_2d(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    let idx = srgb_tables_2d().thresholds.partition_point(|&t| t <= v);
    u8::try_from(idx.min(255)).unwrap_or(255)
}

/// Rec. 709 linear RGB luma `((c0 * 0.2126) + (c1 * 0.7152)) + (c2 * 0.0722)`.
#[inline]
#[must_use]
pub fn luma709_2d(c: [f32; 3]) -> f32 {
    (c[0] * LUMA709_2D[0] + c[1] * LUMA709_2D[1]) + c[2] * LUMA709_2D[2]
}

/// Unit-luma linear RGB tint decoded from sRGB bytes `rgb8` (`decode(c) / luma709(decode(c))`).
#[must_use]
pub fn unit_tint_2d(rgb8: [u8; 3]) -> [f32; 3] {
    let tl = [
        srgb_decode_2d(rgb8[0]),
        srgb_decode_2d(rgb8[1]),
        srgb_decode_2d(rgb8[2]),
    ];
    let l = np_max_2d(luma709_2d(tl), 1e-12);
    [tl[0] / l, tl[1] / l, tl[2] / l]
}

/// Directional wrap curve `clamp((x + w) / (1 + w), 0, 1)`.
#[inline]
#[must_use]
pub fn wrap_2d(x: f32, w: f32) -> f32 {
    if !x.is_finite() || !w.is_finite() {
        return 0.0;
    }
    if w <= -1.0 {
        return if x >= 1.0 { 1.0 } else { 0.0 };
    }
    np_clip_2d((x + w) / (1.0 + w), 0.0, 1.0)
}

/// Quantized ceiling step `ceil(x * s) / s`.
#[inline]
#[must_use]
pub fn band_2d(x: f32, s: u32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let sf = s.max(1) as f32;
    (x * sf).ceil() / sf
}

/// Quantized radial point-light falloff `ceil(clamp(1 - distance / max(radius, 1e-4), 0, 1) * bands) / bands`.
#[inline]
#[must_use]
pub fn light_band_2d(distance: f32, radius: f32, bands: u32) -> f32 {
    let t = (1.0 - distance / radius.max(1e-4)).clamp(0.0, 1.0);
    #[allow(clippy::cast_precision_loss)]
    let b = bands.max(1) as f32;
    (t * b).ceil() / b
}

/// Normalized directional light term in a [`PaintedLightingRig2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DirectionalRigLight2d {
    /// Unit vector **toward** the light in `(X, Y, H)`.
    pub l: [f32; 3],
    /// Ground shadow offset per unit height `-(l.x, l.y) / l.z`.
    pub d: [f32; 2],
    /// Linear RGB `color * intensity` after reference rig normalization.
    pub ci: [f32; 3],
}

/// Hemispherical sky + ground-bounce irradiance (`Sky(N) = mix(bounce, sky, 0.5 + 0.5 * N.h)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkyRig2d {
    /// Zenith `+H` sky irradiance.
    pub sky: [f32; 3],
    /// Nadir `-H` ground-bounce irradiance.
    pub bounce: [f32; 3],
}

/// Reference lighting rig representing the painted daylight hour (`E_ref`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceRig2d {
    /// Reference directional light(s).
    pub lights: Vec<DirectionalRigLight2d>,
    /// Reference sky + bounce irradiance.
    pub sky: SkyRig2d,
}

/// Active painted-art lighting rig (`ADR-0007` §2 & §9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaintedLightingRig2d {
    /// Active directional lights (sun/moon).
    pub lights: Vec<DirectionalRigLight2d>,
    /// Active sky + ground bounce.
    pub sky: SkyRig2d,
    /// Global local-lamp & emissive scale `g` (`0.0` at the painted reference hour).
    pub lamp_scale: f32,
    /// Exposure divisor (`1.0` at the reference hour).
    pub exposure: f32,
    /// `true` when this rig equals `reference` at `exposure == 1.0` (enables structural byte passthrough).
    pub is_reference: bool,
    /// Reference painted-art rig (`E_ref`).
    pub reference: ReferenceRig2d,
}

/// Point light in `(X, Y, H)` lighting space with linear RGB `color`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointLampRig2d {
    /// Position `[X, Y, H]` in world pixels.
    pub pos: [f32; 3],
    /// Linear RGB color.
    pub color: [f32; 3],
    /// Linear intensity multiplier.
    pub intensity: f32,
    /// Falloff radius in world pixels.
    pub radius: f32,
    /// Radial quantization bands.
    pub bands: u32,
}

/// Calibrated reference sky solved from a target shadow ratio `r` (`ADR-0007` §9 `calibrate`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceFromRatio2d {
    /// Un-normalized `r * sun_up / (1 - r)`.
    pub sky_raw: [f32; 3],
    /// Un-normalized `sky_raw * bounce_over_sky`.
    pub bounce_raw: [f32; 3],
    /// Un-normalized `sun_up + sky_raw` on up-facing ground.
    pub e_ref_up: [f32; 3],
    /// `luma709_2d(e_ref_up)` divisor normalizing `E_ref(UP)` to unit luma.
    pub normalisation: f32,
}

/// Solves for the reference sky making a fully shadowed up-facing texel read `r` of its lit value:
/// `sky = r * sun_up / (1 - r)` (`engine_render::lighting::cpu::rig::reference_from_ratio` parity).
#[must_use]
pub fn reference_from_ratio_2d(
    r: [f32; 3],
    sun: [f32; 3],
    l_ref_z: f32,
    wrap_w: f32,
    sun_bands: u32,
    bounce_over_sky: f32,
) -> ReferenceFromRatio2d {
    let band_up = band_2d(wrap_2d(l_ref_z, wrap_w), sun_bands);
    let sun_up = [sun[0] * band_up, sun[1] * band_up, sun[2] * band_up];
    let sky = |c: usize| (r[c] * sun_up[c]) / (1.0 - r[c]);
    let sky_raw = [sky(0), sky(1), sky(2)];
    let bounce_raw = [
        sky_raw[0] * bounce_over_sky,
        sky_raw[1] * bounce_over_sky,
        sky_raw[2] * bounce_over_sky,
    ];
    let e_ref_up = [
        sun_up[0] + sky_raw[0],
        sun_up[1] + sky_raw[1],
        sun_up[2] + sky_raw[2],
    ];
    ReferenceFromRatio2d {
        sky_raw,
        bounce_raw,
        e_ref_up,
        normalisation: luma709_2d(e_ref_up),
    }
}

/// Divides an authored light intensity by `norm` in `f64` and rounds once to `f32`.
#[must_use]
pub fn normalise_intensity_2d(raw: f64, norm: f32) -> f32 {
    #[allow(clippy::cast_possible_truncation)]
    {
        (raw / f64::from(norm)) as f32
    }
}

/// Divides sky/bounce terms `v` by `norm`.
#[must_use]
pub const fn normalise_terms_2d(v: [f32; 3], norm: f32) -> [f32; 3] {
    [v[0] / norm, v[1] / norm, v[2] / norm]
}

/// Hemispherical sky irradiance `mix(bounce, sky, 0.5 + 0.5 * n[2])`.
#[inline]
#[must_use]
pub fn sky_term_2d(s: &SkyRig2d, n: [f32; 3]) -> [f32; 3] {
    let w = 0.5 + 0.5 * n[2];
    let f = |c: usize| s.bounce[c] * (1.0 - w) + s.sky[c] * w;
    [f(0), f(1), f(2)]
}

/// Reference irradiance `E_ref(n)` (sky term first, then every unshadowed reference directional light).
#[must_use]
pub fn e_ref_2d(r: &ReferenceRig2d, n: [f32; 3], wrap_w: f32, sun_bands: u32) -> [f32; 3] {
    let mut e = sky_term_2d(&r.sky, n);
    for l in &r.lights {
        let b = band_2d(wrap_2d(dot3_2d(n, l.l), wrap_w), sun_bands);
        for (ec, ci) in e.iter_mut().zip(l.ci) {
            *ec += ci * b;
        }
    }
    e
}

/// Unshadowed up-facing ground ratio `k_p = E(UP) / E_ref(UP)` of `rig`.
#[must_use]
pub fn ground_ratio_2d(rig: &PaintedLightingRig2d, wrap_w: f32, sun_bands: u32) -> [f32; 3] {
    let mut e = sky_term_2d(&rig.sky, UP_NORMAL_2D);
    for l in &rig.lights {
        let b = band_2d(wrap_2d(dot3_2d(UP_NORMAL_2D, l.l), wrap_w), sun_bands);
        for (ec, ci) in e.iter_mut().zip(l.ci) {
            *ec += ci * b;
        }
    }
    let er = e_ref_2d(&rig.reference, UP_NORMAL_2D, wrap_w, sun_bands);
    [e[0] / er[0], e[1] / er[1], e[2] / er[2]]
}

/// Exposure derived from `k_p` (`max(k[0], k[1], k[2])`).
#[must_use]
pub fn exposure_from_ratio_2d(k: [f32; 3]) -> f32 {
    np_max_2d(np_max_2d(k[0], k[1]), k[2])
}

/// Per-texel input to [`shade_painted_art_2d`] (`engine_render::lighting::cpu::shade::ShadeIn` parity).
#[derive(Debug, Clone, Copy)]
pub struct ShadeIn2d<'a> {
    /// Painted sRGB byte albedo `[r, g, b]`.
    pub albedo: [u8; 3],
    /// Unit shading normal in `(X, Y, H)`.
    pub n: [f32; 3],
    /// Lighting-space position `(X, Y, H)` in world pixels.
    pub p: [f32; 3],
    /// Height `H` above ground contact for AO attenuation.
    pub h: f32,
    /// Visibility factor per directional rig light (`1.0` lit, `0.0` shadowed).
    pub vis: &'a [f32],
    /// Whether the texel's ground projection lies inside a contact-shadow ellipse.
    pub ao_contact: bool,
    /// Directional wrap parameter `w`.
    pub wrap: f32,
    /// Emissive strength `e = strength * lamp_scale` (`0.0` when non-emissive).
    pub emissive: f32,
    /// Minimum directional visibility floor (`0.0` = none).
    pub floor: f32,
    /// `true` = Relative painted-art mode (`E_ref(n)`); `false` = Absolute 3D/oblique mesh mode (`E_ref(UP)`).
    pub relative: bool,
    /// Optional unit-luma linear RGB tint for tinted emissive texels.
    pub tint_unit: Option<[f32; 3]>,
}

/// Per-texel output of [`shade_painted_art_2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadeOut2d {
    /// Shaded sRGB bytes `[r, g, b]` (exact `albedo` when `passthrough == true`).
    pub out: [u8; 3],
    /// `true` when structural painted-art passthrough preserved `albedo` byte-for-byte.
    pub passthrough: bool,
    /// Applied contact sky-occlusion factor.
    pub ao_t: f32,
    /// `true` when at least one point lamp reached this texel (`light_band_2d > 0`).
    pub lamp_reach: bool,
    /// Clamped irradiance ratio `[r, g, b]`.
    pub ratio: [f32; 3],
    /// Linear RGB value prior to sRGB encoding.
    pub lin: [f32; 3],
    /// Lamp luminance share byte (`0..=255`, used by `light_grade_bypass`; `0` on passthrough).
    pub share: u8,
}

/// Evaluates the `ADR-0007` §2 relative/absolute painted-art lighting equation for one texel
/// (`engine_render::lighting::cpu::shade::shade` bit-exact parity).
#[must_use]
pub fn shade_painted_art_2d(
    i: &ShadeIn2d<'_>,
    rig: &PaintedLightingRig2d,
    lamps: &[PointLampRig2d],
    settings: &LightingSettings2d,
) -> ShadeOut2d {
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
    let mut e_dir = [0.0_f32; 3];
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
    let ao_t = if i.ao_contact && ao_str > 0.0 {
        let hu = 1.0 - clean_h / reach_safe;
        let hf = np_max_2d(0.0, hu);
        ao_str * band_2d(hf, ao.bands)
    } else {
        0.0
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
    let g = if rig.lamp_scale.is_finite() {
        rig.lamp_scale.max(0.0)
    } else {
        0.0
    };
    if g > 0.0 {
        for lt in lamps {
            let dv = [
                lt.pos[0] - clean_p[0],
                lt.pos[1] - clean_p[1],
                lt.pos[2] - clean_p[2],
            ];
            let dist = dot3_2d(dv, dv).sqrt();
            let lb = light_band_2d(dist, lt.radius, lt.bands);
            if lb <= 0.0 {
                continue;
            }
            let dm = np_max_2d(dist, 1e-6);
            let l = [dv[0] / dm, dv[1] / dm, dv[2] / dm];
            let ndl = dot3_2d(clean_n, l);
            let lbb = lb * band_2d(wrap_2d(ndl, clean_wrap), sb);
            for (ec, col) in e_l.iter_mut().zip(lt.color) {
                *ec += ((g * col) * lt.intensity) * lbb;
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
    ShadeOut2d {
        out,
        passthrough,
        ao_t,
        lamp_reach: reach,
        ratio,
        lin,
        share: share8,
    }
}
