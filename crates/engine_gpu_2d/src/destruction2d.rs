//! Optional zero-dependency 2D destruction `ArtQuad` batching, digest-keyed texture cache,
//! untextured fallback gizmo emitter, and CPU `rasterize` reference oracle for `engine_gpu_2d`.
//!
//! Mirrors `engine_destruction_2d::art` (`Art`, `ArtQuad`, `crop`, `stress_tint`, `rasterize`)
//! and `engine_destruction_2d` (`PieceState`, `DrawBox`, `DrawBody`, `SAG_DRAW_M`) with **zero**
//! dependency on `engine_destruction*` or `rapier2d`:
//! - **Zero cost when disabled or empty:** [`DestructionBatch2d`] allocates zero GPU resources
//!   until art is uploaded, and [`DestructionBatch2d::prepare_art_quads`] returns immediately
//!   with zero allocations when disabled or empty.
//! - **Zero extra draw calls during collapse:** all pieces of a destructible share their
//!   structure's uploaded [`Art`] texture slot (cached by 64-bit FNV-1a [`Art::digest`]) and emit
//!   standard instanced [`Sprite2d`] quads on a shared layer/sort band, adding `0` extra
//!   `sprite_draw_calls` across standing, peak-collapse, and settled-rubble phases (and `1`
//!   merged draw call across multiple distinct destructibles on `NativeBindingArray`).
//! - **Play-end cleanup:** [`DestructionArtCache2d::drop_all`] unregisters and destroys all
//!   cached GPU textures when Play ends.

use std::collections::BTreeMap;
use std::fmt;

use engine_gpu::{BlendMode, GpuDevice, GpuError, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::renderer::{Renderer2d, Sprite2d};
use crate::shapes::{SdfShapeKind2d, VectorShape2d};
use crate::sort_key::Layer2d;

/// Policy cap on width or height of destructible sprite art (`4096` px).
pub const MAX_ART_SIDE: u32 = 4096;

/// Visual-only sag distance in metres (`0.15` m) for a joint nearing failure; never feeds simulation.
pub const SAG_DRAW_M: f64 = 0.15;

/// Stable two-part piece key matching `engine_destruction::PieceKey` (`{"structure": u64, "piece": u32}`).
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct PieceKey {
    /// Stable structure identifier (`StructureId(u64)` on the solver side).
    pub structure: u64,
    /// Stable piece identifier within `structure` (`PieceId(u32)` on the solver side).
    pub piece: u32,
}

impl PieceKey {
    /// Constructs a [`PieceKey`] from raw `(structure, piece)` IDs.
    #[must_use]
    pub const fn new(structure: u64, piece: u32) -> Self {
        Self { structure, piece }
    }

    /// Packs `(structure, piece)` deterministically into a 64-bit sprite `stable_id` tie-breaker
    /// while preserving ascending `(structure, piece)` order for typical 32-bit structure IDs.
    #[must_use]
    pub fn stable_sort_id(self) -> u64 {
        (self.structure << 32) ^ u64::from(self.piece)
    }
}

/// Validation failure returned by [`Art::new`] (`code == "destruction.bad_art"`).
#[derive(Debug, Clone, PartialEq)]
pub enum ArtError2d {
    /// Width or height was `0` or exceeded [`MAX_ART_SIDE`].
    InvalidDimensions {
        /// Provided width.
        width: u32,
        /// Provided height.
        height: u32,
    },
    /// `rgba8.len()` did not equal `width * height * 4`.
    ByteLengthMismatch {
        /// Expected byte length (`width * height * 4`).
        expected: u64,
        /// Actual byte length.
        actual: u64,
    },
    /// `pivot` contained `NaN` or `±Inf`.
    NonFinitePivot {
        /// Provided non-finite pivot.
        pivot: [f32; 2],
    },
}

impl ArtError2d {
    /// Diagnostic code matching `engine_destruction_2d::art::Art::new`.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        "destruction.bad_art"
    }
}

impl fmt::Display for ArtError2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => write!(
                f,
                "destruction.bad_art: expected 1..={MAX_ART_SIDE} px per side, got {width}x{height}"
            ),
            Self::ByteLengthMismatch { expected, actual } => write!(
                f,
                "destruction.bad_art: expected {expected} RGBA8 bytes, got {actual}"
            ),
            Self::NonFinitePivot { pivot } => {
                write!(f, "destruction.bad_art: non-finite pivot {pivot:?}")
            }
        }
    }
}

impl std::error::Error for ArtError2d {}

/// Reason why a destructible fell back to untextured debug boxes (`destruction.art_fallback`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArtFallbackReason2d {
    /// Entity transform is rotated or non-uniformly scaled so intact frame crops do not align.
    SpriteNotCut,
    /// Sprite source has not been loaded into the art cache.
    SpriteNotLoaded,
    /// Sprite frame failed [`Art::new`] validation.
    BadArt,
}

impl ArtFallbackReason2d {
    /// Exact snake_case diagnostic label reported under `destruction.art_fallback`.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::SpriteNotCut => "sprite_not_cut",
            Self::SpriteNotLoaded => "sprite_not_loaded",
            Self::BadArt => "bad_art",
        }
    }
}

/// A destructible's still frame: straight-alpha RGBA8 pixels, pivot from top-left sitting at the
/// structure origin, and 64-bit FNV-1a content digest for GPU upload caching.
#[derive(Debug, Clone, PartialEq)]
pub struct Art {
    /// Frame width in pixels (`1..=MAX_ART_SIDE`).
    pub width: u32,
    /// Frame height in pixels (`1..=MAX_ART_SIDE`).
    pub height: u32,
    /// Straight-alpha RGBA8 pixel bytes (`width * height * 4`).
    pub rgba8: Vec<u8>,
    /// Pixel coordinates from top-left sitting at the structure's world origin.
    pub pivot: [f32; 2],
    /// Deterministic 64-bit FNV-1a digest of `width || height || rgba8`.
    pub digest: u64,
}

impl Art {
    /// Validates and wraps a still frame, computing its cross-width 64-bit FNV-1a `digest`.
    pub fn new(
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
        pivot: [f32; 2],
    ) -> Result<Self, ArtError2d> {
        if !(1..=MAX_ART_SIDE).contains(&width) || !(1..=MAX_ART_SIDE).contains(&height) {
            return Err(ArtError2d::InvalidDimensions { width, height });
        }
        let want = u64::from(width) * u64::from(height) * 4;
        let got = u64::try_from(rgba8.len()).unwrap_or(u64::MAX);
        if got != want {
            return Err(ArtError2d::ByteLengthMismatch {
                expected: want,
                actual: got,
            });
        }
        if !pivot.iter().all(|v| v.is_finite()) {
            return Err(ArtError2d::NonFinitePivot { pivot });
        }
        let digest = compute_art_digest(width, height, &rgba8);
        Ok(Self {
            width,
            height,
            rgba8,
            pivot,
            digest,
        })
    }

    /// Re-validates dimensions, byte count, and pivot finiteness (guards hand-built structs).
    pub fn validate(&self) -> Result<(), ArtError2d> {
        if !(1..=MAX_ART_SIDE).contains(&self.width) || !(1..=MAX_ART_SIDE).contains(&self.height) {
            return Err(ArtError2d::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        let want = u64::from(self.width) * u64::from(self.height) * 4;
        let got = u64::try_from(self.rgba8.len()).unwrap_or(u64::MAX);
        if got != want {
            return Err(ArtError2d::ByteLengthMismatch {
                expected: want,
                actual: got,
            });
        }
        if !self.pivot.iter().all(|v| v.is_finite()) {
            return Err(ArtError2d::NonFinitePivot { pivot: self.pivot });
        }
        Ok(())
    }
}

#[must_use]
fn compute_art_digest(width: u32, height: u32, rgba8: &[u8]) -> u64 {
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    for b in width
        .to_le_bytes()
        .iter()
        .chain(&height.to_le_bytes())
        .chain(rgba8)
    {
        digest = (digest ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
    }
    digest
}

/// One piece drawn from its structure's still-frame [`Art`] (`engine_destruction_2d::ArtQuad`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArtQuad {
    /// Owning structure ID (`StructureId(u64)`).
    pub structure: u64,
    /// Piece ID within `structure` (`PieceId(u32)`).
    pub piece: u32,
    /// World-pixel centre `[x, y]` of the drawn crop (`y` down).
    pub centre: [f32; 2],
    /// Drawn half-extents `[hx, hy]` in world pixels.
    pub half: [f32; 2],
    /// Clockwise rotation in radians (`y` down).
    pub rotation: f32,
    /// Source crop rectangle `[x, y, width, height]` in art texels.
    pub src: [u32; 4],
    /// Straight-alpha RGBA8 multiplier (`[255; 4]` untinted, or red-shifted by [`stress_tint`]).
    pub tint: [u8; 4],
}

impl ArtQuad {
    /// Returns the two-part [`PieceKey`] identifying this quad.
    #[must_use]
    pub const fn key(&self) -> PieceKey {
        PieceKey {
            structure: self.structure,
            piece: self.piece,
        }
    }
}

/// Computes the texel crop `[x, y, width, height]` of a frame `size` with `pivot` at the
/// structure origin for an intact piece at `centre` with half-size `half` (`y` down), returning
/// `(src_rect, piece_centre_inside_crop)` or `None` if outside the frame or non-finite.
#[must_use]
pub fn crop(
    size: [u32; 2],
    pivot: [f32; 2],
    centre: [f32; 2],
    half: [f32; 2],
) -> Option<([u32; 4], [f32; 2])> {
    if size[0] == 0 || size[1] == 0 {
        return None;
    }
    let c = [pivot[0] + centre[0], pivot[1] + centre[1]];
    if !c.iter().chain(&half).all(|v| v.is_finite()) || half[0] <= 0.0 || half[1] <= 0.0 {
        return None;
    }
    let mut rect = [0u32; 4];
    let mut at = [0.0f32; 2];
    for a in 0..2 {
        // Bounded to 1..=MAX_ART_SIDE (4096), exact in f32.
        #[allow(clippy::cast_precision_loss)]
        let side = size[a].min(MAX_ART_SIDE) as f32;
        let lo = (c[a] - half[a]).round().max(0.0);
        let hi = (c[a] + half[a]).round().min(side);
        if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
            return None;
        }
        // Bounded to 0.0..=4096.0 and rounded above.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (l, w) = (lo as u32, (hi - lo) as u32);
        rect[a] = l;
        rect[a + 2] = w;
        at[a] = c[a] - lo;
    }
    Some((rect, at))
}

/// White `[255, 255, 255, 255]` up to `stress <= 0.5`, shading linearly toward red
/// `[255, 89, 89, 255]` at `stress >= 1.0`. Non-finite `stress` returns `[255; 4]`.
#[must_use]
pub fn stress_tint(stress: f32) -> [u8; 4] {
    if !stress.is_finite() {
        return [255, 255, 255, 255];
    }
    let k = ((stress - 0.5) * 2.0).clamp(0.0, 1.0);
    // Bounded to 89.0..=255.0 after clamping `k` to 0.0..=1.0.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let gb = (255.0 - 166.0 * k).round() as u8;
    [255, gb, gb, 255]
}

/// Lifecycle state of a 2D destructible piece (`engine_destruction_2d::PieceState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PieceState2d {
    /// Part of the standing structure (fixed body).
    Intact,
    /// Detached island waiting for an active dynamic-body slot (still fixed).
    Waiting,
    /// Part of an active falling dynamic compound section.
    Falling,
    /// Asleep settled fixed rubble section.
    Rubble,
    /// Removed under a zero-body cosmetic cap (no longer drawn or collided).
    Gone,
}

impl PieceState2d {
    /// Debug gizmo / fallback box colour matching `engine_destruction_2d::PieceState::debug_colour`.
    #[must_use]
    pub const fn debug_colour(self) -> [u8; 4] {
        match self {
            Self::Intact => [168, 168, 160, 255],
            Self::Waiting => [230, 180, 60, 255],
            Self::Falling => [250, 120, 40, 255],
            Self::Rubble | Self::Gone => [130, 96, 64, 255],
        }
    }
}

/// Most authoritative moving bodies `MultiplayerSafe` keeps active in 2D and 3D
/// (`engine_destruction::MULTIPLAYER_SAFE_BODIES`).
pub const MULTIPLAYER_SAFE_BODIES_2D: u32 = 64;

/// Provisional structural analysis budget per fixed tick on desktop and WebGPU
/// (`engine_destruction::DEFAULT_ANALYSIS_UNITS_PER_TICK`).
pub const DEFAULT_ANALYSIS_UNITS_PER_TICK_2D: u32 = 4096;

/// Provisional structural analysis budget per fixed tick on WebGL2 and weak devices
/// (`engine_destruction::WEAK_DEVICE_ANALYSIS_UNITS_PER_TICK`).
pub const WEAK_DEVICE_ANALYSIS_UNITS_PER_TICK_2D: u32 = 2048;

/// Policy cap on explosive section throw speed (`engine_destruction::MAX_BLAST_SPEED_MPS`).
pub const MAX_BLAST_SPEED_MPS_2D: f32 = 30.0;

/// Explosive section push parameters (`engine_destruction::BlastPush`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlastPush2d {
    /// Share of the charge's energy transferred to a section at distance `0`.
    pub fraction: f32,
    /// Distance in metres at which the blast push falls to zero.
    pub radius_m: f32,
    /// Upward share added to the outward vector before normalization.
    pub lift: f32,
    /// Policy speed ceiling in metres per second.
    pub max_speed_mps: f32,
}

/// Default blast push shared by all presets with gameplay bodies (`engine_destruction::DEFAULT_BLAST_PUSH`).
pub const DEFAULT_BLAST_PUSH_2D: BlastPush2d = BlastPush2d {
    fraction: 0.01,
    radius_m: 3.0,
    lift: 0.3,
    max_speed_mps: MAX_BLAST_SPEED_MPS_2D,
};

impl BlastPush2d {
    /// Launch speed in `m/s` imparted to a loose section of `mass_kg` at `distance_m` from an
    /// explosive charge of `amount_j` Joules (`0.0` out of range, massless, or non-finite).
    #[must_use]
    pub fn speed_mps(&self, amount_j: f64, distance_m: f64, mass_kg: f64) -> f64 {
        let radius = f64::from(self.radius_m);
        let fraction = f64::from(self.fraction);
        let max_speed = f64::from(self.max_speed_mps);
        if !(radius.is_finite()
            && radius > 0.0
            && fraction.is_finite()
            && fraction > 0.0
            && max_speed.is_finite()
            && max_speed > 0.0
            && distance_m.is_finite()
            && mass_kg.is_finite()
            && mass_kg > 0.0
            && amount_j.is_finite()
            && amount_j > 0.0)
        {
            return 0.0;
        }
        let d = distance_m.max(0.0);
        let falloff = 1.0 - d / radius;
        if !(falloff.is_finite() && falloff > 0.0) {
            return 0.0;
        }
        let energy = fraction * amount_j * falloff;
        let speed = (2.0 * energy / mass_kg).sqrt();
        if speed.is_finite() {
            speed.min(max_speed)
        } else {
            0.0
        }
    }
}

/// 2D side-view active-body and analysis budgets for a [`DestructionPreset2d`]
/// (`engine_destruction::Budgets`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DestructionPresetBudgets2d {
    /// Maximum active authoritative bodies (`None` for `Cover` and `Custom` in 2D).
    pub active_bodies: Option<u32>,
    /// Structural analysis work units per fixed tick (`0` for non-structural presets).
    pub analysis_units_per_tick: u32,
}

/// Named 2D destruction presets mirroring `engine_destruction::Preset` wire-for-wire (`snake_case`)
/// without linking `engine_destruction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DestructionPreset2d {
    /// Local cracks, chips, and debris particles only (`0` gameplay bodies).
    Cosmetic,
    /// Breakable props/panels (`None` open 2D body cap; non-structural).
    Cover,
    /// Load-bearing 2D side-view collapse (`256` active bodies desktop/WebGPU, `128` weak/WebGL2).
    Structural,
    /// High-budget chain-reaction collapse (`512` active bodies desktop/WebGPU, `256` weak/WebGL2).
    FullCollapse,
    /// Server-authoritative bandwidth-bounded destruction (`64` active bodies desktop, `32` weak/WebGL2).
    MultiplayerSafe,
    /// Creator-specified custom numbers (`None` preset override).
    Custom,
}

impl DestructionPreset2d {
    /// Every preset in `engine_destruction::Preset::ALL` order.
    pub const ALL: [Self; 6] = [
        Self::Cosmetic,
        Self::Cover,
        Self::Structural,
        Self::FullCollapse,
        Self::MultiplayerSafe,
        Self::Custom,
    ];

    /// Stable `snake_case` scene/MCP wire identifier (`engine_destruction::Preset::as_str`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cosmetic => "cosmetic",
            Self::Cover => "cover",
            Self::Structural => "structural",
            Self::FullCollapse => "full_collapse",
            Self::MultiplayerSafe => "multiplayer_safe",
            Self::Custom => "custom",
        }
    }

    /// Whether the preset runs the support-and-stress graph (`!matches!(Cosmetic | Cover)`).
    #[must_use]
    pub const fn structural(self) -> bool {
        !matches!(self, Self::Cosmetic | Self::Cover)
    }

    /// Active 2D authoritative body cap matching `engine_destruction::Preset::budgets_2d(weak_device).active_bodies`.
    #[must_use]
    pub const fn active_bodies_2d(self, weak_device: bool) -> Option<u32> {
        let desktop = match self {
            Self::Cosmetic => Some(0),
            Self::Structural => Some(256),
            Self::FullCollapse => Some(512),
            Self::MultiplayerSafe => Some(MULTIPLAYER_SAFE_BODIES_2D),
            Self::Cover | Self::Custom => None,
        };
        match desktop {
            Some(n) => Some(if weak_device { n / 2 } else { n }),
            None => None,
        }
    }

    /// Full 2D preset budgets matching `engine_destruction::Preset::budgets_2d(weak_device)`.
    #[must_use]
    pub const fn budgets_2d(self, weak_device: bool) -> DestructionPresetBudgets2d {
        let units = if weak_device {
            WEAK_DEVICE_ANALYSIS_UNITS_PER_TICK_2D
        } else {
            DEFAULT_ANALYSIS_UNITS_PER_TICK_2D
        };
        DestructionPresetBudgets2d {
            active_bodies: self.active_bodies_2d(weak_device),
            analysis_units_per_tick: if self.structural() { units } else { 0 },
        }
    }

    /// Explosive blast push (`None` for `Cosmetic`, `Some(DEFAULT_BLAST_PUSH_2D)` otherwise).
    #[must_use]
    pub const fn blast_push(self) -> Option<BlastPush2d> {
        match self {
            Self::Cosmetic => None,
            Self::Cover
            | Self::Structural
            | Self::FullCollapse
            | Self::MultiplayerSafe
            | Self::Custom => Some(DEFAULT_BLAST_PUSH_2D),
        }
    }
}

/// One piece box inside a [`DrawBody2d`], with half-extents and local offset in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DrawBox2d {
    /// Piece ID within the owning structure.
    pub piece: u32,
    /// Box half-extents `[hx, hy]` in pixels.
    pub half: [f32; 2],
    /// Local offset `[ox, oy]` from the body's `position` in pixels.
    pub offset: [f32; 2],
}

/// Solver-posed 2D body descriptor for `ArtQuad` extraction or untextured debug-box fallback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawBody2d {
    /// Stable solver body identifier (`destruct-{structure}-p{piece}` or `-c{lowest_piece}`).
    pub id: String,
    /// Lifecycle state (`Intact`, `Waiting`, `Falling`, `Rubble`, or `Gone`).
    pub state: PieceState2d,
    /// Piece ID for single-piece intact/waiting bodies.
    pub piece: Option<u32>,
    /// World-pixel body centre `[x, y]` (`y` down).
    pub position: [f32; 2],
    /// Clockwise body rotation in radians (`y` down).
    pub rotation: f32,
    /// Constituent piece boxes.
    pub boxes: Vec<DrawBox2d>,
    /// Peak joint utilisation (`0.0..=1.0+`; tints red above `0.5` when cues are enabled).
    pub stress: f32,
    /// Visual-only downward sag offset in pixels (`0.0` in game mode or without strained joints).
    pub sag_px: f32,
}

impl DrawBody2d {
    /// Fallback debug box colour: [`PieceState2d::debug_colour`], ramping toward `[230, 60, 40]`
    /// for stressed `Intact` pieces (`stress > 0.5`).
    #[must_use]
    pub fn colour(&self) -> [u8; 4] {
        let base = self.state.debug_colour();
        if self.state != PieceState2d::Intact || !self.stress.is_finite() || self.stress <= 0.5 {
            return base;
        }
        let t = ((self.stress - 0.5) * 2.0).clamp(0.0, 1.0);
        let red = [230.0f32, 60.0, 40.0];
        let mut out = base;
        for i in 0..3 {
            // Blend of two 0..=255 channels clamped to 0.0..=255.0.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                out[i] = (f32::from(base[i]) + (red[i] - f32::from(base[i])) * t)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
        out
    }
}

#[inline]
fn rotate_2d(v: [f32; 2], radians: f32) -> [f32; 2] {
    let (s, c) = f64::from(radians).sin_cos();
    let x = f64::from(v[0]);
    let y = f64::from(v[1]);
    #[allow(clippy::cast_possible_truncation)]
    [(x * c - y * s) as f32, (x * s + y * c) as f32]
}

/// Builds sorted [`ArtQuad`]s for `structure`'s `bodies` from an art frame of `size` and `pivot`,
/// matching `SideView2d::art_quads`.
///
/// When `apply_cues` is `true` (Studio Play & MCP `capture`), applies visual `body.sag_px`
/// downward offset and [`stress_tint`]; when `false` (game runtime), draws untinted `[255; 4]`
/// at exact solver pose. `PieceState2d::Gone` bodies and pieces outside the art frame are omitted.
#[must_use]
pub fn art_quads_for_bodies<F>(
    structure: u64,
    bodies: &[DrawBody2d],
    size: [u32; 2],
    pivot: [f32; 2],
    apply_cues: bool,
    piece_frame_px: F,
) -> Vec<ArtQuad>
where
    F: Fn(u32) -> Option<([f32; 2], [f32; 2])>,
{
    let mut out = Vec::new();
    for body in bodies {
        if body.state == PieceState2d::Gone
            || !body.position[0].is_finite()
            || !body.position[1].is_finite()
            || !body.rotation.is_finite()
        {
            continue;
        }
        let sag = if apply_cues && body.sag_px.is_finite() {
            f64::from(body.sag_px)
        } else {
            0.0
        };
        let at_d = [
            f64::from(body.position[0]),
            f64::from(body.position[1]) + sag,
        ];
        let tint = if apply_cues {
            stress_tint(body.stress)
        } else {
            [255, 255, 255, 255]
        };
        for b in &body.boxes {
            if !b.offset[0].is_finite() || !b.offset[1].is_finite() {
                continue;
            }
            let Some((centre, half)) = piece_frame_px(b.piece) else {
                continue;
            };
            let Some((src, inside)) = crop(size, pivot, centre, half) else {
                continue;
            };
            // Crop dimensions are bounded to 1..=MAX_ART_SIDE (4096), exact in f32.
            #[allow(clippy::cast_precision_loss)]
            let crop_size = [src[2] as f32, src[3] as f32];
            let from_piece = [
                crop_size[0] * 0.5 - inside[0],
                crop_size[1] * 0.5 - inside[1],
            ];
            let o = rotate_2d(
                [b.offset[0] + from_piece[0], b.offset[1] + from_piece[1]],
                body.rotation,
            );
            #[allow(clippy::cast_possible_truncation)]
            let centre_out = [
                (at_d[0] + f64::from(o[0])).clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32,
                (at_d[1] + f64::from(o[1])).clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32,
            ];
            out.push(ArtQuad {
                structure,
                piece: b.piece,
                centre: centre_out,
                half: [crop_size[0] * 0.5, crop_size[1] * 0.5],
                rotation: body.rotation,
                src,
                tint,
            });
        }
    }
    out.sort_by_key(|q| q.piece);
    out
}

/// CPU reference rasterizer matching `engine_destruction_2d::art::rasterize` (nearest-texel
/// straight-alpha Porter-Duff source-over onto an opaque RGBA8 `canvas` of `width × height`
/// anchored at world-pixel top-left `origin`).
pub fn rasterize<'a>(
    quads: &[ArtQuad],
    art: impl Fn(u64) -> Option<&'a Art>,
    canvas: &mut [u8],
    width: u32,
    height: u32,
    origin: [f32; 2],
) {
    let (Ok(w), Ok(h)) = (usize::try_from(width), usize::try_from(height)) else {
        return;
    };
    let Some(expected_canvas) = w.checked_mul(h).and_then(|px| px.checked_mul(4)) else {
        return;
    };
    if canvas.len() != expected_canvas || !origin[0].is_finite() || !origin[1].is_finite() {
        return;
    }
    for q in quads {
        if !q.centre[0].is_finite()
            || !q.centre[1].is_finite()
            || !q.half[0].is_finite()
            || !q.half[1].is_finite()
            || q.half[0] <= 0.0
            || q.half[1] <= 0.0
            || !q.rotation.is_finite()
        {
            continue;
        }
        let Some(a) = art(q.structure) else {
            continue;
        };
        if a.validate().is_err() {
            continue;
        }
        let (s_d, c_d) = f64::from(q.rotation).sin_cos();
        #[allow(clippy::cast_possible_truncation)]
        let (s, c) = (s_d as f32, c_d as f32);
        let ex = q.half[0] * c.abs() + q.half[1] * s.abs();
        let ey = q.half[0] * s.abs() + q.half[1] * c.abs();
        let cx = q.centre[0] - origin[0];
        let cy = q.centre[1] - origin[1];
        let span = |lo: f32, hi: f32, n: usize| -> (usize, usize) {
            #[allow(clippy::cast_precision_loss)]
            let nf = n as f32;
            // Clamped to 0.0..=nf before usize cast.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            (
                lo.floor().clamp(0.0, nf) as usize,
                hi.ceil().clamp(0.0, nf) as usize,
            )
        };
        let (x0, x1) = span(cx - ex, cx + ex, w);
        let (y0, y1) = span(cy - ey, cy + ey, h);
        for y in y0..y1 {
            for x in x0..x1 {
                #[allow(clippy::cast_precision_loss)]
                let (px, py) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                let lx = px * c + py * s + q.half[0];
                let ly = -px * s + py * c + q.half[1];
                if !(0.0..q.half[0] * 2.0).contains(&lx) || !(0.0..q.half[1] * 2.0).contains(&ly) {
                    continue;
                }
                // Non-negative and bounded below `2 * half` (<= 2 * MAX_ART_SIDE).
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let (tx, ty) = (lx as u32, ly as u32);
                let (sx, sy) = (q.src[0].saturating_add(tx), q.src[1].saturating_add(ty));
                if sx >= a.width || sy >= a.height {
                    continue;
                }
                let Ok(si) =
                    usize::try_from((u64::from(sy) * u64::from(a.width) + u64::from(sx)) * 4)
                else {
                    continue;
                };
                let texel = &a.rgba8[si..si + 4];
                let alpha = u32::from(texel[3]) * u32::from(q.tint[3]) / 255;
                if alpha == 0 {
                    continue;
                }
                let di = (y * w + x) * 4;
                for k in 0..3 {
                    let src = u32::from(texel[k]) * u32::from(q.tint[k]) / 255;
                    let dst = u32::from(canvas[di + k]);
                    canvas[di + k] =
                        u8::try_from((src * alpha + dst * (255 - alpha)) / 255).unwrap_or(255);
                }
                canvas[di + 3] = 255;
            }
        }
    }
}

/// Lossless 96-bit [`PieceKey`] picking result for 2D [`ArtQuad`]s ([`pick_art_quads_2d`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArtQuadPickHit2d {
    /// Full 96-bit `(structure: u64, piece: u32)` piece identifier.
    pub key: PieceKey,
    /// Zero-based index into the submitted `quads` slice.
    pub quad_index: u32,
    /// Local normalized crop coordinates `[u, v]` in `[0.0, 1.0]`.
    pub local_uv: [f32; 2],
    /// Sampled straight-alpha texel `[r, g, b, a]` multiplied by `quad.tint` (`quad.tint` when no
    /// [`Art`] lookup is supplied).
    pub tinted_texel_rgba: [u8; 4],
}

/// Lossless 96-bit [`PieceKey`] picking result for untextured fallback [`DrawBody2d`] boxes
/// ([`pick_draw_bodies_2d`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawBodyPickHit2d {
    /// Full 96-bit `(structure: u64, piece: u32)` piece identifier.
    pub key: PieceKey,
    /// Zero-based index into the submitted `bodies` slice.
    pub body_index: u32,
    /// Zero-based index into `bodies[body_index].boxes`.
    pub box_index: u32,
    /// Lifecycle state of the struck body.
    pub state: PieceState2d,
}

/// Studio / gameplay 2D destructible piece selection wireframe settings
/// ([`emit_art_quad_selection_gizmos_2d`], [`emit_draw_body_selection_gizmos_2d`]).
///
/// Defaults to `enabled: false` (zero emitted shapes, zero overhead).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PieceSelection2dSettings {
    /// Master enable switch (`false` by default).
    pub enabled: bool,
    /// Specific 96-bit [`PieceKey`]s (`{ structure: u64, piece: u32 }`) to highlight individually.
    pub selected_piece_keys: Vec<PieceKey>,
    /// Owning destructible `structure: u64` IDs whose visible pieces should all be highlighted.
    pub selected_structures: Vec<u64>,
    /// Linear RGBA outline stroke color (default Studio orange `[1.0, 0.62, 0.10, 1.0]`).
    pub outline_rgba: [f32; 4],
    /// Optional subtle linear RGBA interior highlight fill (`alpha = 0.0` = wireframe only).
    pub fill_rgba: [f32; 4],
    /// Wireframe stroke width in world pixels (default `1.5`).
    pub stroke_width_px: f32,
    /// Target 2D render layer (default [`Layer2d::UI`] so outlines render unlit on top of 2D lighting).
    pub layer: Layer2d,
}

impl Default for PieceSelection2dSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            selected_piece_keys: Vec::new(),
            selected_structures: Vec::new(),
            outline_rgba: [1.0, 0.62, 0.10, 1.0],
            fill_rgba: [1.0, 0.65, 0.15, 0.14],
            stroke_width_px: 1.5,
            layer: Layer2d::UI,
        }
    }
}

impl PieceSelection2dSettings {
    /// Creates an enabled 2D selection highlight targeting `selected_piece_keys`.
    #[must_use]
    pub fn piece_keys(selected_piece_keys: Vec<PieceKey>) -> Self {
        Self {
            enabled: true,
            selected_piece_keys,
            ..Self::default()
        }
    }

    /// Creates an enabled 2D selection highlight targeting all pieces of `selected_structures`.
    #[must_use]
    pub fn structures(selected_structures: Vec<u64>) -> Self {
        Self {
            enabled: true,
            selected_structures,
            ..Self::default()
        }
    }

    /// Returns `true` when at least one [`PieceKey`] or `structure` filter is active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.enabled
            && (!self.selected_piece_keys.is_empty() || !self.selected_structures.is_empty())
    }

    /// Returns `true` when `key` matches [`Self::selected_piece_keys`] or [`Self::selected_structures`].
    #[must_use]
    pub fn is_selected(&self, key: PieceKey) -> bool {
        self.is_active()
            && (self.selected_piece_keys.contains(&key)
                || self.selected_structures.contains(&key.structure))
    }
}

/// Picks all [`ArtQuad`]s at `world_px` in **front-to-back** reverse painter order, preserving the
/// full lossless 96-bit [`PieceKey`] (`{ structure: u64, piece: u32 }`).
///
/// When `art` is `Some(lookup)`, tests the exact nearest-neighbor source texel matching
/// [`rasterize`] and skips transparent crop pixels whose tinted alpha is `< min_alpha.max(1)` so
/// clicking a transparent corner of a rotated foreground shard passes cleanly through to solid
/// pieces behind it.
#[must_use]
pub fn pick_art_quads_2d<'a>(
    world_px: [f32; 2],
    quads: &[ArtQuad],
    art: Option<&dyn Fn(u64) -> Option<&'a Art>>,
    min_alpha: u8,
) -> Vec<ArtQuadPickHit2d> {
    if !world_px[0].is_finite() || !world_px[1].is_finite() {
        return Vec::new();
    }
    let alpha_floor = u32::from(min_alpha.max(1));
    let mut hits = Vec::new();
    for (idx, q) in quads.iter().enumerate().rev() {
        if q.tint[3] == 0
            || !q.centre[0].is_finite()
            || !q.centre[1].is_finite()
            || !q.half[0].is_finite()
            || !q.half[1].is_finite()
            || q.half[0] <= 0.0
            || q.half[1] <= 0.0
            || !q.rotation.is_finite()
            || q.src[2] == 0
            || q.src[3] == 0
        {
            continue;
        }
        let Ok(quad_index) = u32::try_from(idx) else {
            continue;
        };
        let dx = f64::from(world_px[0]) - f64::from(q.centre[0]);
        let dy = f64::from(world_px[1]) - f64::from(q.centre[1]);
        let (s, c) = f64::from(q.rotation).sin_cos();
        let hx = f64::from(q.half[0]);
        let hy = f64::from(q.half[1]);
        let lx = dx * c + dy * s + hx;
        let ly = -dx * s + dy * c + hy;
        let w = hx * 2.0;
        let h = hy * 2.0;
        if !(0.0..w).contains(&lx) || !(0.0..h).contains(&ly) {
            continue;
        }
        let tinted_texel_rgba = if let Some(lookup) = art {
            let Some(a) = lookup(q.structure) else {
                continue;
            };
            if a.validate().is_err() {
                continue;
            }
            // Non-negative and bounded below `2 * half` (checked against `q.src[2..4]`).
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let (tx, ty) = (
                lx.min(f64::from(u32::MAX)) as u32,
                ly.min(f64::from(u32::MAX)) as u32,
            );
            if tx >= q.src[2] || ty >= q.src[3] {
                continue;
            }
            let sx = q.src[0].saturating_add(tx);
            let sy = q.src[1].saturating_add(ty);
            if sx >= a.width || sy >= a.height {
                continue;
            }
            let Ok(si) = usize::try_from((u64::from(sy) * u64::from(a.width) + u64::from(sx)) * 4)
            else {
                continue;
            };
            let texel = &a.rgba8[si..si + 4];
            let eff_a = u32::from(texel[3]) * u32::from(q.tint[3]) / 255;
            if eff_a < alpha_floor {
                continue;
            }
            [
                u8::try_from(u32::from(texel[0]) * u32::from(q.tint[0]) / 255).unwrap_or(255),
                u8::try_from(u32::from(texel[1]) * u32::from(q.tint[1]) / 255).unwrap_or(255),
                u8::try_from(u32::from(texel[2]) * u32::from(q.tint[2]) / 255).unwrap_or(255),
                u8::try_from(eff_a).unwrap_or(255),
            ]
        } else {
            if u32::from(q.tint[3]) < alpha_floor {
                continue;
            }
            q.tint
        };
        #[allow(clippy::cast_possible_truncation)]
        let local_uv = [
            ((lx / w) as f32).clamp(0.0, 1.0),
            ((ly / h) as f32).clamp(0.0, 1.0),
        ];
        hits.push(ArtQuadPickHit2d {
            key: q.key(),
            quad_index,
            local_uv,
            tinted_texel_rgba,
        });
    }
    hits
}

/// Returns the single topmost [`ArtQuad`] at `world_px` (honoring `art` texel alpha when supplied).
#[must_use]
pub fn pick_top_art_quad_2d<'a>(
    world_px: [f32; 2],
    quads: &[ArtQuad],
    art: Option<&dyn Fn(u64) -> Option<&'a Art>>,
    min_alpha: u8,
) -> Option<ArtQuadPickHit2d> {
    pick_art_quads_2d(world_px, quads, art, min_alpha)
        .into_iter()
        .next()
}

/// Picks all untextured fallback [`DrawBody2d`] piece boxes for `structure` containing `world_px`
/// in **front-to-back** reverse submission order (`PieceState2d::Gone` bodies are skipped).
#[must_use]
pub fn pick_draw_bodies_2d(
    world_px: [f32; 2],
    structure: u64,
    bodies: &[DrawBody2d],
    apply_cues: bool,
) -> Vec<DrawBodyPickHit2d> {
    if !world_px[0].is_finite() || !world_px[1].is_finite() {
        return Vec::new();
    }
    let mut hits = Vec::new();
    for (body_idx, body) in bodies.iter().enumerate().rev() {
        if body.state == PieceState2d::Gone
            || !body.position[0].is_finite()
            || !body.position[1].is_finite()
            || !body.rotation.is_finite()
        {
            continue;
        }
        let Ok(body_index) = u32::try_from(body_idx) else {
            continue;
        };
        let sag = if apply_cues && body.sag_px.is_finite() {
            f64::from(body.sag_px)
        } else {
            0.0
        };
        let at_x = f64::from(body.position[0]);
        let at_y = f64::from(body.position[1]) + sag;
        let (s, c) = f64::from(body.rotation).sin_cos();
        for (box_idx, b) in body.boxes.iter().enumerate().rev() {
            if !b.offset[0].is_finite()
                || !b.offset[1].is_finite()
                || !b.half[0].is_finite()
                || !b.half[1].is_finite()
                || b.half[0] <= 0.0
                || b.half[1] <= 0.0
            {
                continue;
            }
            let Ok(box_index) = u32::try_from(box_idx) else {
                continue;
            };
            let ox_f = f64::from(b.offset[0]);
            let oy_f = f64::from(b.offset[1]);
            let rot_ox = ox_f * c - oy_f * s;
            let rot_oy = ox_f * s + oy_f * c;
            let dx = (f64::from(world_px[0]) - at_x) - rot_ox;
            let dy = (f64::from(world_px[1]) - at_y) - rot_oy;
            let lx = dx * c + dy * s;
            let ly = -dx * s + dy * c;
            if lx.abs() <= f64::from(b.half[0]) && ly.abs() <= f64::from(b.half[1]) {
                hits.push(DrawBodyPickHit2d {
                    key: PieceKey::new(structure, b.piece),
                    body_index,
                    box_index,
                    state: body.state,
                });
            }
        }
    }
    hits
}

/// Returns the single topmost untextured fallback [`DrawBody2d`] piece box at `world_px`.
#[must_use]
pub fn pick_top_draw_body_2d(
    world_px: [f32; 2],
    structure: u64,
    bodies: &[DrawBody2d],
    apply_cues: bool,
) -> Option<DrawBodyPickHit2d> {
    pick_draw_bodies_2d(world_px, structure, bodies, apply_cues)
        .into_iter()
        .next()
}

/// Emits rotated [`VectorShape2d`] Studio selection outlines (`SdfShapeKind2d::RoundedRect`) into
/// `out` for every [`ArtQuad`] matching `selection` (`0` shapes emitted when `!selection.is_active()`).
pub fn emit_art_quad_selection_gizmos_2d(
    quads: &[ArtQuad],
    selection: &PieceSelection2dSettings,
    base_stable_id: u64,
    out: &mut Vec<VectorShape2d>,
) -> u32 {
    if !selection.is_active() {
        return 0;
    }
    let stroke_w = if selection.stroke_width_px.is_finite() {
        selection.stroke_width_px.clamp(0.5, 16.0)
    } else {
        1.5
    };
    let mut emitted = 0u32;
    for (i, q) in quads.iter().enumerate() {
        if !selection.is_selected(q.key())
            || q.tint[3] == 0
            || !q.centre[0].is_finite()
            || !q.centre[1].is_finite()
            || !q.half[0].is_finite()
            || !q.half[1].is_finite()
            || q.half[0] <= 0.0
            || q.half[1] <= 0.0
            || !q.rotation.is_finite()
        {
            continue;
        }
        out.push(VectorShape2d {
            kind: SdfShapeKind2d::RoundedRect,
            center_px: q.centre,
            half_extents_px: q.half,
            rotation_rad: q.rotation,
            param_px: 0.0,
            stroke_width_px: stroke_w,
            aa_width_px: 0.0,
            fill_rgba: selection.fill_rgba,
            stroke_rgba: selection.outline_rgba,
            shadow_rgba: [0.0; 4],
            shadow_offset_px: [0.0; 2],
            shadow_blur_px: 0.0,
            layer: selection.layer,
            blend: BlendMode::AlphaBlend,
            sort_y: q.centre[1] + q.half[1],
            clip_rect_px: None,
            stable_id: base_stable_id.saturating_add(u64::try_from(i).unwrap_or(0)),
        });
        emitted = emitted.saturating_add(1);
    }
    emitted
}

/// Emits rotated [`VectorShape2d`] Studio selection outlines into `out` for every untextured
/// fallback [`DrawBody2d`] piece box of `structure` matching `selection`.
pub fn emit_draw_body_selection_gizmos_2d(
    structure: u64,
    bodies: &[DrawBody2d],
    apply_cues: bool,
    selection: &PieceSelection2dSettings,
    base_stable_id: u64,
    out: &mut Vec<VectorShape2d>,
) -> u32 {
    if !selection.is_active() {
        return 0;
    }
    let stroke_w = if selection.stroke_width_px.is_finite() {
        selection.stroke_width_px.clamp(0.5, 16.0)
    } else {
        1.5
    };
    let mut emitted = 0u32;
    let mut seq = 0u64;
    for body in bodies {
        if body.state == PieceState2d::Gone
            || !body.position[0].is_finite()
            || !body.position[1].is_finite()
            || !body.rotation.is_finite()
        {
            continue;
        }
        let sag = if apply_cues && body.sag_px.is_finite() {
            body.sag_px
        } else {
            0.0
        };
        let at = [body.position[0], body.position[1] + sag];
        for b in &body.boxes {
            let key = PieceKey::new(structure, b.piece);
            if !selection.is_selected(key)
                || !b.offset[0].is_finite()
                || !b.offset[1].is_finite()
                || !b.half[0].is_finite()
                || !b.half[1].is_finite()
                || b.half[0] <= 0.0
                || b.half[1] <= 0.0
            {
                continue;
            }
            let o = rotate_2d(b.offset, body.rotation);
            let center = [at[0] + o[0], at[1] + o[1]];
            out.push(VectorShape2d {
                kind: SdfShapeKind2d::RoundedRect,
                center_px: center,
                half_extents_px: b.half,
                rotation_rad: body.rotation,
                param_px: 0.0,
                stroke_width_px: stroke_w,
                aa_width_px: 0.0,
                fill_rgba: selection.fill_rgba,
                stroke_rgba: selection.outline_rgba,
                shadow_rgba: [0.0; 4],
                shadow_offset_px: [0.0; 2],
                shadow_blur_px: 0.0,
                layer: selection.layer,
                blend: BlendMode::AlphaBlend,
                sort_y: center[1] + b.half[1],
                clip_rect_px: None,
                stable_id: base_stable_id.saturating_add(seq),
            });
            seq = seq.saturating_add(1);
            emitted = emitted.saturating_add(1);
        }
    }
    emitted
}

#[derive(Debug, Clone, Copy)]
struct CachedArtTexture2d {
    slot: TextureSlotHandle,
    size: [u32; 2],
}

#[derive(Debug, Clone, Copy)]
struct BoundAtlasSubframe2d {
    slot: TextureSlotHandle,
    atlas_size: [u32; 2],
    frame_rect_px: [u32; 4],
}

/// Digest-keyed GPU texture cache for 2D destructible art in [`Renderer2d`].
///
/// Allocates **zero** GPU resources until an [`Art`] frame or fallback debug box is uploaded,
/// shares a single [`TextureSlotHandle`] across all structures with identical `Art::digest`,
/// supports zero-copy sub-frame binding into an existing caller-owned sprite sheet/atlas via
/// [`Self::bind_atlas_subframe`] (matching `engine::destruction2d::DestructionSprites`),
/// and drops owned GPU textures cleanly via [`Self::drop_all`] when Play ends.
#[derive(Debug, Default)]
pub struct DestructionArtCache2d {
    by_digest: BTreeMap<u64, CachedArtTexture2d>,
    structure_digest: BTreeMap<u64, u64>,
    structure_subframes: BTreeMap<u64, BoundAtlasSubframe2d>,
    fallback_white_slot: Option<TextureSlotHandle>,
}

impl DestructionArtCache2d {
    /// Creates an empty zero-overhead art cache (`0` GPU allocations).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            by_digest: BTreeMap::new(),
            structure_digest: BTreeMap::new(),
            structure_subframes: BTreeMap::new(),
            fallback_white_slot: None,
        }
    }

    /// Number of distinct [`Art::digest`] textures currently uploaded to GPU.
    #[must_use]
    pub fn uploaded_texture_count(&self) -> u32 {
        u32::try_from(self.by_digest.len()).unwrap_or(u32::MAX)
    }

    /// Binds `structure` to `art`, uploading `art` to `renderer` only if `art.digest` is not
    /// already cached. Returns the shared [`TextureSlotHandle`].
    pub fn upload_or_bind_art(
        &mut self,
        renderer: &mut Renderer2d,
        gpu: &mut GpuDevice,
        structure: u64,
        art: &Art,
    ) -> Result<TextureSlotHandle, GpuError> {
        if let Err(err) = art.validate() {
            return Err(GpuError::InvalidDescriptor {
                field: "destruction_art",
                detail: err.to_string(),
            });
        }
        let entry = if let Some(&cached) = self.by_digest.get(&art.digest) {
            cached
        } else {
            let label = format!("destruct2d_art_{:016x}", art.digest);
            let slot =
                renderer.register_rgba8_texture(gpu, &label, art.width, art.height, &art.rgba8)?;
            let created = CachedArtTexture2d {
                slot,
                size: [art.width, art.height],
            };
            self.by_digest.insert(art.digest, created);
            created
        };
        self.structure_subframes.remove(&structure);
        self.structure_digest.insert(structure, art.digest);
        Ok(entry.slot)
    }

    /// Binds `structure` directly to a sub-rectangle `frame_rect_px` (`[x, y, width, height]`)
    /// inside an already-uploaded caller-owned atlas or sprite-sheet `slot` of dimensions
    /// `atlas_size_px` (`[atlas_w, atlas_h]`), matching `engine::destruction2d::DestructionSprites`.
    ///
    /// - Uploads **zero** new GPU textures and enables multiple destructibles sharing one atlas
    ///   slot to coalesce into a single instanced draw call even on WebGL2 (`CompatBatched`).
    /// - Because `slot` is caller-owned, [`Self::drop_all`] clears the binding without
    ///   unregistering `slot`.
    pub fn bind_atlas_subframe(
        &mut self,
        structure: u64,
        slot: TextureSlotHandle,
        atlas_size_px: [u32; 2],
        frame_rect_px: [u32; 4],
    ) -> Result<(), GpuError> {
        if slot == TextureSlotHandle::invalid() {
            return Err(GpuError::InvalidDescriptor {
                field: "bind_atlas_subframe.slot",
                detail: "atlas TextureSlotHandle is invalid".to_owned(),
            });
        }
        if !(1..=MAX_ART_SIDE).contains(&atlas_size_px[0])
            || !(1..=MAX_ART_SIDE).contains(&atlas_size_px[1])
        {
            return Err(GpuError::InvalidDescriptor {
                field: "bind_atlas_subframe.atlas_size_px",
                detail: format!(
                    "atlas dimensions {}x{} must be within 1..={MAX_ART_SIDE}",
                    atlas_size_px[0], atlas_size_px[1]
                ),
            });
        }
        let [fx, fy, fw, fh] = frame_rect_px;
        let end_x = fx.checked_add(fw);
        let end_y = fy.checked_add(fh);
        if fw == 0
            || fh == 0
            || end_x.is_none_or(|ex| ex > atlas_size_px[0])
            || end_y.is_none_or(|ey| ey > atlas_size_px[1])
        {
            return Err(GpuError::InvalidDescriptor {
                field: "bind_atlas_subframe.frame_rect_px",
                detail: format!(
                    "subframe [{fx}, {fy}, {fw}, {fh}] exceeds {}x{} atlas bounds",
                    atlas_size_px[0], atlas_size_px[1]
                ),
            });
        }
        self.structure_digest.remove(&structure);
        self.structure_subframes.insert(
            structure,
            BoundAtlasSubframe2d {
                slot,
                atlas_size: atlas_size_px,
                frame_rect_px,
            },
        );
        Ok(())
    }

    /// Resolves `(TextureSlotHandle, [frame_width, frame_height])` for `structure` if bound.
    #[must_use]
    pub fn resolve_structure(&self, structure: u64) -> Option<(TextureSlotHandle, [u32; 2])> {
        let (slot, _, [_, _, fw, fh]) = self.resolve_structure_crop(structure)?;
        Some((slot, [fw, fh]))
    }

    /// Resolves `(TextureSlotHandle, [atlas_width, atlas_height], [frame_x, frame_y, frame_w, frame_h])`
    /// for `structure` whether bound via [`Self::upload_or_bind_art`] or [`Self::bind_atlas_subframe`].
    #[must_use]
    pub fn resolve_structure_crop(
        &self,
        structure: u64,
    ) -> Option<(TextureSlotHandle, [u32; 2], [u32; 4])> {
        if let Some(sub) = self.structure_subframes.get(&structure) {
            return Some((sub.slot, sub.atlas_size, sub.frame_rect_px));
        }
        let digest = *self.structure_digest.get(&structure)?;
        let entry = self.by_digest.get(&digest)?;
        Some((entry.slot, entry.size, [0, 0, entry.size[0], entry.size[1]]))
    }

    /// Lazily allocates and caches a `1×1` opaque white texture slot for untextured debug-box
    /// fallback rendering (`destruction.art_fallback`).
    pub fn ensure_fallback_white_slot(
        &mut self,
        renderer: &mut Renderer2d,
        gpu: &mut GpuDevice,
    ) -> Result<TextureSlotHandle, GpuError> {
        if let Some(slot) = self.fallback_white_slot {
            return Ok(slot);
        }
        let slot = renderer.register_rgba8_texture(
            gpu,
            "destruct2d_fallback_white",
            1,
            1,
            &[255, 255, 255, 255],
        )?;
        self.fallback_white_slot = Some(slot);
        Ok(slot)
    }

    /// Unregisters and destroys all cache-owned destructible art textures (and any fallback white
    /// slot) from `renderer` and `gpu`, clearing any caller-owned [`Self::bind_atlas_subframe`]
    /// bindings without destroying the caller's shared atlas textures.
    pub fn drop_all(
        &mut self,
        renderer: &mut Renderer2d,
        gpu: &mut GpuDevice,
    ) -> Result<u32, GpuError> {
        let mut dropped = 0u32;
        let mut first_err: Option<GpuError> = None;
        self.structure_digest.clear();
        self.structure_subframes.clear();
        for (_, entry) in std::mem::take(&mut self.by_digest) {
            match renderer.unregister_rgba8_texture(gpu, entry.slot) {
                Ok(()) => dropped = dropped.saturating_add(1),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(white) = self.fallback_white_slot.take() {
            match renderer.unregister_rgba8_texture(gpu, white) {
                Ok(()) => dropped = dropped.saturating_add(1),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(dropped)
        }
    }
}

/// Per-frame telemetry emitted by [`DestructionBatch2d::prepare_art_quads`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DestructionPrepareReport2d {
    /// Whether the 2D destruction batcher was enabled.
    pub enabled: bool,
    /// Number of input [`ArtQuad`]s inspected.
    pub submitted_quads: u32,
    /// Number of instanced [`Sprite2d`] quads emitted.
    pub emitted_sprites: u32,
    /// Number of untextured fallback box quads emitted.
    pub fallback_boxes_emitted: u32,
    /// Number of quads skipped due to missing art, invalid crop, zero alpha, or non-finite pose.
    pub skipped_quads: u32,
    /// Number of distinct [`TextureSlotHandle`]s referenced by emitted sprites.
    pub distinct_textures: u32,
    /// Number of heap reallocations during this `prepare` call (`0` in steady state).
    pub steady_state_reallocations: u32,
}

/// Preallocated zero-allocation steady-state 2D destruction sprite batcher.
///
/// Converts [`ArtQuad`]s (and optional untextured [`DrawBody2d`] fallback boxes) into instanced
/// [`Sprite2d`] entries sharing a constant `(layer, blend, sort_y)` band so pieces of the same
/// destructible texture coalesce into **one** instanced draw call on all tiers (and **one**
/// draw call across all destructible textures on `NativeBindingArray`).
#[derive(Debug)]
pub struct DestructionBatch2d {
    enabled: bool,
    /// Target 2D render layer (default [`Layer2d::ACTORS`]).
    pub layer: Layer2d,
    /// Blend mode (default [`BlendMode::AlphaBlend`]).
    pub blend: BlendMode,
    /// Shared Y-sort band so multi-piece collapses never fracture sprite batching across pieces.
    pub sort_y: f32,
    sprites: Vec<Sprite2d>,
    fallback_log: Vec<(u64, ArtFallbackReason2d)>,
}

impl Default for DestructionBatch2d {
    fn default() -> Self {
        Self::new(0)
    }
}

impl DestructionBatch2d {
    /// Creates a batcher pre-sized for `prealloc_quads` (`0` allocates nothing when unused,
    /// disabled by default per Patina's optional destruction rule).
    #[must_use]
    pub fn new(prealloc_quads: usize) -> Self {
        Self {
            enabled: false,
            layer: Layer2d::ACTORS,
            blend: BlendMode::AlphaBlend,
            sort_y: 100.0,
            sprites: if prealloc_quads == 0 {
                Vec::new()
            } else {
                Vec::with_capacity(prealloc_quads)
            },
            fallback_log: Vec::new(),
        }
    }

    /// Enables or disables 2D destruction rendering. Disabling clears active sprites immediately.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.sprites.clear();
            self.fallback_log.clear();
        }
    }

    /// Whether 2D destruction batching is currently enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Ensures internal sprite capacity is at least `min_capacity` ahead of steady-state ticks.
    pub fn reserve_capacity(&mut self, min_capacity: usize) {
        if self.sprites.capacity() < min_capacity {
            self.sprites.reserve(min_capacity - self.sprites.len());
        }
    }

    /// Current pre-allocated sprite capacity (`0` when disabled/unused).
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.sprites.capacity()
    }

    /// Prepared instanced [`Sprite2d`] slice ready to pass (or append) into [`Renderer2d::render`].
    #[must_use]
    pub fn sprites(&self) -> &[Sprite2d] {
        &self.sprites
    }

    /// Recorded `(structure_id, ArtFallbackReason2d)` fallback diagnostics for the current frame.
    #[must_use]
    pub fn fallbacks(&self) -> &[(u64, ArtFallbackReason2d)] {
        &self.fallback_log
    }

    /// Converts `quads` into batched [`Sprite2d`] instances in place with zero steady-state
    /// allocations, ordered deterministically by `(PieceKey::structure, PieceKey::piece)` when
    /// `sort_by_piece_key` is `true` (or preserving caller painter order when `false`).
    pub fn prepare_art_quads(
        &mut self,
        cache: &DestructionArtCache2d,
        quads: &[ArtQuad],
    ) -> DestructionPrepareReport2d {
        self.sprites.clear();
        self.fallback_log.clear();
        if !self.enabled || quads.is_empty() {
            return DestructionPrepareReport2d {
                enabled: self.enabled,
                ..DestructionPrepareReport2d::default()
            };
        }

        let cap_before = self.sprites.capacity();
        let mut skipped = 0u32;
        let mut last_slot: Option<TextureSlotHandle> = None;
        let mut seen_slots: [Option<TextureSlotHandle>; 32] = [None; 32];
        let mut distinct_textures = 0u32;

        for q in quads {
            if q.tint[3] == 0
                || !q.centre[0].is_finite()
                || !q.centre[1].is_finite()
                || !q.half[0].is_finite()
                || !q.half[1].is_finite()
                || q.half[0] <= 0.0
                || q.half[1] <= 0.0
                || !q.rotation.is_finite()
                || q.src[2] == 0
                || q.src[3] == 0
            {
                skipped = skipped.saturating_add(1);
                continue;
            }
            let Some((slot, [atlas_w, atlas_h], [frame_x, frame_y, frame_w, frame_h])) =
                cache.resolve_structure_crop(q.structure)
            else {
                skipped = skipped.saturating_add(1);
                continue;
            };
            if q.src[0].checked_add(q.src[2]).is_none_or(|ex| ex > frame_w)
                || q.src[1].checked_add(q.src[3]).is_none_or(|ey| ey > frame_h)
            {
                skipped = skipped.saturating_add(1);
                continue;
            }
            let (Some(src_x), Some(src_y)) =
                (frame_x.checked_add(q.src[0]), frame_y.checked_add(q.src[1]))
            else {
                skipped = skipped.saturating_add(1);
                continue;
            };
            let (Some(end_x), Some(end_y)) =
                (src_x.checked_add(q.src[2]), src_y.checked_add(q.src[3]))
            else {
                skipped = skipped.saturating_add(1);
                continue;
            };
            if end_x > atlas_w || end_y > atlas_h {
                skipped = skipped.saturating_add(1);
                continue;
            }

            if last_slot != Some(slot) {
                last_slot = Some(slot);
                let mut known = false;
                for s in seen_slots
                    .iter()
                    .take(usize::try_from(distinct_textures).unwrap_or(0))
                {
                    if *s == Some(slot) {
                        known = true;
                        break;
                    }
                }
                if !known {
                    if let Ok(idx) = usize::try_from(distinct_textures)
                        && idx < seen_slots.len()
                    {
                        seen_slots[idx] = Some(slot);
                    }
                    distinct_textures = distinct_textures.saturating_add(1);
                }
            }

            let inv_w = 1.0 / f64::from(atlas_w.max(1));
            let inv_h = 1.0 / f64::from(atlas_h.max(1));
            #[allow(clippy::cast_possible_truncation)]
            let uv_rect = [
                (f64::from(src_x) * inv_w) as f32,
                (f64::from(src_y) * inv_h) as f32,
                (f64::from(end_x) * inv_w) as f32,
                (f64::from(end_y) * inv_h) as f32,
            ];
            let tint = [
                f32::from(q.tint[0]) / 255.0,
                f32::from(q.tint[1]) / 255.0,
                f32::from(q.tint[2]) / 255.0,
                f32::from(q.tint[3]) / 255.0,
            ];
            #[allow(clippy::cast_possible_truncation)]
            let size_px = [
                (f64::from(q.half[0]) * 2.0).min(f64::from(f32::MAX)) as f32,
                (f64::from(q.half[1]) * 2.0).min(f64::from(f32::MAX)) as f32,
            ];
            #[allow(clippy::cast_possible_truncation)]
            let pos_px = [
                (f64::from(q.centre[0]) - f64::from(q.half[0]))
                    .clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32,
                (f64::from(q.centre[1]) - f64::from(q.half[1]))
                    .clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32,
            ];

            let mut sp = Sprite2d::new(slot, pos_px, size_px);
            sp.uv_rect = uv_rect;
            sp.tint = tint;
            sp.layer = self.layer;
            sp.blend = self.blend;
            sp.sort_y = self.sort_y;
            sp.rotation_rad = q.rotation;
            sp.stable_id = u64::try_from(self.sprites.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1);
            self.sprites.push(sp);
        }

        let reallocs = u32::from(cap_before > 0 && self.sprites.capacity() > cap_before);
        DestructionPrepareReport2d {
            enabled: true,
            submitted_quads: u32::try_from(quads.len()).unwrap_or(u32::MAX),
            emitted_sprites: u32::try_from(self.sprites.len()).unwrap_or(u32::MAX),
            fallback_boxes_emitted: 0,
            skipped_quads: skipped,
            distinct_textures,
            steady_state_reallocations: reallocs,
        }
    }

    /// Appends untextured debug-box [`Sprite2d`] quads for a destructible whose art is rotated,
    /// scaled, missing, or invalid (`destruction.art_fallback`), recording `reason` and omitting
    /// [`PieceState2d::Gone`] bodies.
    pub fn append_fallback_bodies(
        &mut self,
        cache: &mut DestructionArtCache2d,
        renderer: &mut Renderer2d,
        gpu: &mut GpuDevice,
        structure: u64,
        reason: ArtFallbackReason2d,
        bodies: &[DrawBody2d],
    ) -> Result<u32, GpuError> {
        if !self.enabled {
            return Ok(0);
        }
        self.fallback_log.push((structure, reason));
        let white_slot = cache.ensure_fallback_white_slot(renderer, gpu)?;
        let mut emitted = 0u32;
        for body in bodies {
            if body.state == PieceState2d::Gone
                || !body.position[0].is_finite()
                || !body.position[1].is_finite()
                || !body.rotation.is_finite()
            {
                continue;
            }
            let sag = if body.sag_px.is_finite() {
                f64::from(body.sag_px)
            } else {
                0.0
            };
            let base_pos_d = [
                f64::from(body.position[0]),
                f64::from(body.position[1]) + sag,
            ];
            let col = body.colour();
            let tint = [
                f32::from(col[0]) / 255.0,
                f32::from(col[1]) / 255.0,
                f32::from(col[2]) / 255.0,
                f32::from(col[3]) / 255.0,
            ];
            for b in &body.boxes {
                if !b.half[0].is_finite()
                    || !b.half[1].is_finite()
                    || b.half[0] <= 0.0
                    || b.half[1] <= 0.0
                    || !b.offset[0].is_finite()
                    || !b.offset[1].is_finite()
                {
                    continue;
                }
                let o = rotate_2d(b.offset, body.rotation);
                let centre_d = [
                    base_pos_d[0] + f64::from(o[0]),
                    base_pos_d[1] + f64::from(o[1]),
                ];
                #[allow(clippy::cast_possible_truncation)]
                let size_px = [
                    (f64::from(b.half[0]) * 2.0).min(f64::from(f32::MAX)) as f32,
                    (f64::from(b.half[1]) * 2.0).min(f64::from(f32::MAX)) as f32,
                ];
                #[allow(clippy::cast_possible_truncation)]
                let pos_px = [
                    (centre_d[0] - f64::from(b.half[0]))
                        .clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32,
                    (centre_d[1] - f64::from(b.half[1]))
                        .clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32,
                ];
                let mut sp = Sprite2d::new(white_slot, pos_px, size_px);
                sp.tint = tint;
                sp.layer = self.layer;
                sp.blend = self.blend;
                sp.sort_y = self.sort_y;
                sp.rotation_rad = body.rotation;
                sp.stable_id = u64::try_from(self.sprites.len())
                    .unwrap_or(u64::MAX)
                    .saturating_add(1);
                self.sprites.push(sp);
                emitted = emitted.saturating_add(1);
            }
        }
        Ok(emitted)
    }
}

/// Collapse lifecycle phase for the deterministic 2D destruction verification fixtures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CollapsePhase2d {
    /// Whole standing structure before joint failure (`1:1` pixel match with source [`Art`]).
    Standing,
    /// Mid-collapse after blast / support failure (sagging red-stressed lintel + rotated falling sections).
    PeakCollapse,
    /// Post-collapse settled rubble pile on the floor.
    SettledRubble,
}

/// Deterministically synthesizes the `4.0 m × 2.0 m` (`128 × 64` px at `32 px/m`, pivot `[64, 64]`)
/// 210-brick running-bond masonry wall fixture (`10` even courses of `10` full `12×3`/`13×3` px
/// bricks + `10` odd courses of `9` full + `2` half-end bricks = `210` bricks) matching
/// `crates/engine_destruction_2d/tests/runtime.rs`.
#[must_use]
pub fn generate_brick_wall_210_fixture(
    structure: u64,
    origin_world_px: [f32; 2],
    phase: CollapsePhase2d,
    apply_cues: bool,
) -> (Art, Vec<ArtQuad>) {
    const W: u32 = 128;
    const H: u32 = 64;
    let pivot = [64.0f32, 64.0f32];
    let mut rgba8 = vec![0u8; (W * H * 4) as usize];

    // Paint crisp running-bond terracotta masonry with mortar lines and subtle course shading.
    for y in 0..H {
        let course = (H - 1 - y) * 20 / H;
        let is_mortar_y = (y * 20) % H < 14;
        for x in 0..W {
            let stagger = if (course & 1) != 0 { 6u32 } else { 0u32 };
            let bx = (x + stagger) % 13;
            let is_mortar_x = bx == 0;
            let hash = ((course
                .wrapping_mul(1103515245)
                .wrapping_add((x + stagger) / 13 * 12345))
                >> 8)
                & 0x1F;
            let shade = i32::try_from(hash).unwrap_or(0) - 15;
            let px = if is_mortar_y || is_mortar_x {
                [188, 178, 164, 255]
            } else {
                let r = u8::try_from((196 + shade).clamp(140, 235)).unwrap_or(196);
                let g = u8::try_from((92 + shade / 2).clamp(60, 130)).unwrap_or(92);
                let b = u8::try_from((66 + shade / 3).clamp(44, 100)).unwrap_or(66);
                [r, g, b, 255]
            };
            let off = ((y * W + x) * 4) as usize;
            rgba8[off..off + 4].copy_from_slice(&px);
        }
    }
    let art = Art::new(W, H, rgba8, pivot).expect("valid 128x64 brick wall art");

    // Partition 128x64 cleanly into 20 courses totaling 210 exact integer-pixel brick rectangles:
    // 16 rows of 3 px + 4 rows of 4 px = 64 px vertically;
    // even course (10 bricks): 8 bricks of 13 px + 2 bricks of 12 px = 128 px;
    // odd course (11 bricks): 2 end half-bricks of 7 px + 9 bricks of 12 px + 6 px adjust ->
    //   let's make 6 bricks of 13 px + 3 bricks of 12 px + 2 end half-bricks of 7 px = 78 + 36 + 14 = 128 px!
    struct IntactBrick2d {
        id: u32,
        centre: [f32; 2],
        half: [f32; 2],
        course: u32,
        col: u32,
    }
    let mut intact_pieces: Vec<IntactBrick2d> = Vec::with_capacity(210);
    let mut y_cursor = H;
    let mut pid = 1u32;
    for course in 0..20u32 {
        let row_h = if course % 5 == 0 { 4u32 } else { 3u32 };
        y_cursor -= row_h;
        let widths: &[u32] = if (course & 1) == 0 {
            &[13, 13, 13, 13, 12, 12, 13, 13, 13, 13] // 10 bricks, sum = 128
        } else {
            &[7, 13, 13, 13, 12, 12, 12, 13, 13, 13, 7] // 11 bricks, sum = 128
        };
        let mut x_cursor = 0u32;
        for (col_i, &bw) in widths.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let cx = (x_cursor as f32) + (bw as f32) * 0.5 - pivot[0];
            #[allow(clippy::cast_precision_loss)]
            let cy = (y_cursor as f32) + (row_h as f32) * 0.5 - pivot[1];
            #[allow(clippy::cast_precision_loss)]
            let half = [(bw as f32) * 0.5, (row_h as f32) * 0.5];
            intact_pieces.push(IntactBrick2d {
                id: pid,
                centre: [cx, cy],
                half,
                course,
                col: u32::try_from(col_i).unwrap_or(0),
            });
            x_cursor += bw;
            pid += 1;
        }
    }
    debug_assert_eq!(intact_pieces.len(), 210);
    debug_assert_eq!(y_cursor, 0);

    let piece_lookup = |piece_id: u32| -> Option<([f32; 2], [f32; 2])> {
        let idx = usize::try_from(piece_id.checked_sub(1)?).ok()?;
        let p = intact_pieces.get(idx)?;
        Some((p.centre, p.half))
    };

    let mut bodies = Vec::with_capacity(210);
    for p in &intact_pieces {
        let (piece_id, centre, half, course, col) = (p.id, p.centre, p.half, p.course, p.col);
        let base_world = [
            origin_world_px[0] + centre[0],
            origin_world_px[1] + centre[1],
        ];
        let (state, position, rotation, stress, sag_px) = match phase {
            CollapsePhase2d::Standing => (PieceState2d::Intact, base_world, 0.0, 0.0, 0.0),
            CollapsePhase2d::PeakCollapse => {
                // Left-side charge breach (col <= 3, course 2..14): thrown outward and rotated;
                // overhanging upper-left arch (col 4..=5, course 10..20): intact but heavily stressed & sagging!
                if col <= 3 && (2..15).contains(&course) {
                    #[allow(clippy::cast_precision_loss)]
                    let cf = course as f32;
                    #[allow(clippy::cast_precision_loss)]
                    let col_f = col as f32;
                    let dx = -14.0 - (3.0 - col_f) * 3.5;
                    let dy = 8.0 + (14.0 - cf) * 0.8;
                    let rot = -0.35 + (cf * 0.04);
                    (
                        PieceState2d::Falling,
                        [base_world[0] + dx, base_world[1] + dy],
                        rot,
                        0.0,
                        0.0,
                    )
                } else if (4..=6).contains(&col) && course >= 8 {
                    // Sagging & red-stressed overhang (`SAG_DRAW_M * 32 px/m = 4.8 px` at full capacity)
                    (PieceState2d::Intact, base_world, 0.0, 0.95, 4.0)
                } else {
                    (PieceState2d::Intact, base_world, 0.0, 0.15, 0.0)
                }
            }
            CollapsePhase2d::SettledRubble => {
                if col <= 4 && course >= 2 {
                    #[allow(clippy::cast_precision_loss)]
                    let pile_y = origin_world_px[1] - half[1] - ((course % 3) as f32) * 3.0;
                    #[allow(clippy::cast_precision_loss)]
                    let pile_x = base_world[0] - 10.0 + ((course % 5) as f32 - 2.0) * 2.0;
                    let rot = if (piece_id & 1) == 0 { 0.12 } else { -0.10 };
                    (PieceState2d::Rubble, [pile_x, pile_y], rot, 0.0, 0.0)
                } else {
                    (PieceState2d::Intact, base_world, 0.0, 0.25, 0.0)
                }
            }
        };
        bodies.push(DrawBody2d {
            id: format!("destruct-{structure}-p{piece_id}"),
            state,
            piece: Some(piece_id),
            position,
            rotation,
            boxes: vec![DrawBox2d {
                piece: piece_id,
                half,
                offset: [0.0, 0.0],
            }],
            stress,
            sag_px,
        });
    }

    let quads = art_quads_for_bodies(
        structure,
        &bodies,
        [art.width, art.height],
        art.pivot,
        apply_cues,
        piece_lookup,
    );
    (art, quads)
}

/// Deterministically synthesizes the 2-storey concrete dollhouse fixture (`26` structural column
/// and floor-slab pieces + `PieceId(0)` anchor = `27`-piece structure matching
/// `crates/engine_destruction_2d/tests/dollhouse.rs`) at `16 px/m` (`80 × 72` px art, pivot `[40, 72]`).
#[must_use]
pub fn generate_dollhouse_27_fixture(
    structure: u64,
    origin_world_px: [f32; 2],
    phase: CollapsePhase2d,
    apply_cues: bool,
) -> (Art, Vec<ArtQuad>) {
    const W: u32 = 80;
    const H: u32 = 72;
    const PPM: f32 = 16.0;
    let pivot = [40.0f32, 72.0f32];
    let mut rgba8 = vec![0u8; (W * H * 4) as usize];

    // Architectural concrete frame + warm lit interior windows so crops are visually distinct.
    for y in 0..H {
        for x in 0..W {
            let border = !(3..W - 3).contains(&x) || y < 4 || (34..=38).contains(&y);
            let px = if border {
                [172, 178, 186, 255]
            } else if (12..28).contains(&x) || (52..68).contains(&x) {
                [234, 194, 112, 255]
            } else {
                [132, 140, 152, 255]
            };
            let off = ((y * W + x) * 4) as usize;
            rgba8[off..off + 4].copy_from_slice(&px);
        }
    }
    let art = Art::new(W, H, rgba8, pivot).expect("valid 80x72 dollhouse art");

    // 2 storeys x (8 column segments + 5 slab segments) = 26 structural pieces (IDs 1..=26; ID 0 is anchor).
    struct DollhousePiece2d {
        id: u32,
        centre: [f32; 2],
        half: [f32; 2],
        storey: u32,
        left_wing: bool,
    }
    let mut pieces: Vec<DollhousePiece2d> = Vec::with_capacity(26);
    let mut pid = 1u32;
    let mut base_m = 0.0f32;
    for storey in 0..2u32 {
        for x_m in [-2.2f32, 2.2f32] {
            for k in 0..4u32 {
                #[allow(clippy::cast_precision_loss)]
                let y_m = base_m + 0.25 + 0.5 * (k as f32);
                let cx = (x_m * PPM).round();
                let cy = -(y_m * PPM).round();
                pieces.push(DollhousePiece2d {
                    id: pid,
                    centre: [cx, cy],
                    half: [3.0, 4.0],
                    storey,
                    left_wing: x_m < 0.0,
                });
                pid += 1;
            }
        }
        let slab_y_m = base_m + 2.1;
        for i in 0..5i32 {
            #[allow(clippy::cast_precision_loss)]
            let x_m = -2.0 + (i as f32);
            let cx = (x_m * PPM).round();
            let cy = -(slab_y_m * PPM).round();
            pieces.push(DollhousePiece2d {
                id: pid,
                centre: [cx, cy],
                half: [8.0, 2.0],
                storey,
                left_wing: i < 2,
            });
            pid += 1;
        }
        base_m += 2.2;
    }
    debug_assert_eq!(pieces.len(), 26);

    let piece_lookup = |piece_id: u32| -> Option<([f32; 2], [f32; 2])> {
        let idx = usize::try_from(piece_id.checked_sub(1)?).ok()?;
        let p = pieces.get(idx)?;
        Some((p.centre, p.half))
    };

    let mut bodies = Vec::with_capacity(26);
    for p in &pieces {
        let (piece_id, centre, half, storey, left_wing) =
            (p.id, p.centre, p.half, p.storey, p.left_wing);
        let base_world = [
            origin_world_px[0] + centre[0],
            origin_world_px[1] + centre[1],
        ];
        let (state, position, rotation, stress, sag_px) = match phase {
            CollapsePhase2d::Standing => (PieceState2d::Intact, base_world, 0.0, 0.0, 0.0),
            CollapsePhase2d::PeakCollapse => {
                if left_wing && storey == 1 {
                    // Upper-left slab & column pancake downward as a tilted compound section!
                    (
                        PieceState2d::Falling,
                        [base_world[0] - 4.0, base_world[1] + 10.0],
                        -0.28,
                        0.0,
                        0.0,
                    )
                } else if storey == 1 {
                    (PieceState2d::Intact, base_world, 0.0, 0.92, 2.5)
                } else {
                    (PieceState2d::Intact, base_world, 0.0, 0.40, 0.0)
                }
            }
            CollapsePhase2d::SettledRubble => {
                if left_wing {
                    (
                        PieceState2d::Rubble,
                        [base_world[0] - 6.0, origin_world_px[1] - half[1]],
                        0.08,
                        0.0,
                        0.0,
                    )
                } else {
                    (PieceState2d::Intact, base_world, 0.0, 0.30, 0.0)
                }
            }
        };
        bodies.push(DrawBody2d {
            id: format!("destruct-{structure}-p{piece_id}"),
            state,
            piece: Some(piece_id),
            position,
            rotation,
            boxes: vec![DrawBox2d {
                piece: piece_id,
                half,
                offset: [0.0, 0.0],
            }],
            stress,
            sag_px,
        });
    }

    let quads = art_quads_for_bodies(
        structure,
        &bodies,
        [art.width, art.height],
        art.pivot,
        apply_cues,
        piece_lookup,
    );
    (art, quads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_and_art_validation_match_origin_main_contract() {
        let (rect, at) = crop([128, 64], [64.0, 64.0], [-56.0, -4.0], [8.0, 4.0]).unwrap();
        assert_eq!(rect, [0, 56, 16, 8]);
        assert_eq!(at, [8.0, 4.0]);

        let (rect_clip, at_clip) =
            crop([128, 64], [64.0, 64.0], [-64.0, -4.0], [8.0, 4.0]).unwrap();
        assert_eq!((rect_clip[0], rect_clip[2]), (0, 8));
        assert_eq!(at_clip, [0.0, 4.0]);

        assert!(crop([128, 64], [64.0, 64.0], [-200.0, -4.0], [8.0, 4.0]).is_none());
        assert!(crop([128, 64], [f32::NAN, 64.0], [0.0, 0.0], [8.0, 4.0]).is_none());
        assert!(crop([0, 64], [0.0, 0.0], [0.0, 0.0], [4.0, 4.0]).is_none());

        assert_eq!(
            Art::new(0, 1, vec![], [0.0; 2]).unwrap_err().code(),
            "destruction.bad_art"
        );
        assert_eq!(
            Art::new(4097, 1, vec![0; 4097 * 4], [0.0; 2])
                .unwrap_err()
                .code(),
            "destruction.bad_art"
        );
        assert_eq!(
            Art::new(2, 2, vec![0; 15], [0.0; 2]).unwrap_err().code(),
            "destruction.bad_art"
        );
        assert_eq!(
            Art::new(1, 1, vec![0; 4], [f32::INFINITY, 0.0])
                .unwrap_err()
                .code(),
            "destruction.bad_art"
        );
        let a = Art::new(1, 1, vec![1, 2, 3, 4], [0.0; 2]).unwrap();
        let b = Art::new(1, 1, vec![1, 2, 3, 5], [0.0; 2]).unwrap();
        assert_ne!(a.digest, b.digest);
    }

    #[test]
    fn stress_tint_and_draw_body_colour_match_origin_main_ramps() {
        assert_eq!(stress_tint(0.0), [255; 4]);
        assert_eq!(stress_tint(0.5), [255; 4]);
        assert_eq!(stress_tint(0.75), [255, 172, 172, 255]);
        assert_eq!(stress_tint(1.0), [255, 89, 89, 255]);
        assert_eq!(stress_tint(9.0), [255, 89, 89, 255]);
        assert_eq!(stress_tint(f32::NAN), [255; 4]);

        let intact = DrawBody2d {
            id: "destruct-1-p1".to_owned(),
            state: PieceState2d::Intact,
            piece: Some(1),
            position: [0.0, 0.0],
            rotation: 0.0,
            boxes: Vec::new(),
            stress: 1.0,
            sag_px: 0.0,
        };
        assert_eq!(intact.colour(), [230, 60, 40, 255]);
        let falling = DrawBody2d {
            state: PieceState2d::Falling,
            ..intact
        };
        assert_eq!(falling.colour(), [250, 120, 40, 255]);
    }

    #[test]
    fn cpu_rasterize_matches_origin_main_oracle_and_standing_wall_reconstructs_art_bit_for_bit() {
        // 1. Exact engine_destruction_2d::art 4x2 red/blue half-quad rotation & tint oracle test
        let mut px = Vec::new();
        for _ in 0..2 {
            for x in 0..4 {
                px.extend(if x < 2 {
                    [200, 0, 0, 255]
                } else {
                    [0, 0, 200, 255]
                });
            }
        }
        let art = Art::new(4, 2, px, [0.0, 0.0]).unwrap();
        let make_q = |rotation: f32, tint: [u8; 4]| ArtQuad {
            structure: 1,
            piece: 0,
            centre: [5.0, 5.0],
            half: [2.0, 1.0],
            rotation,
            src: [0, 0, 4, 2],
            tint,
        };
        let at = |c: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 10 + x) * 4;
            [c[i], c[i + 1], c[i + 2], c[i + 3]]
        };
        let mut flat = vec![0u8; 10 * 10 * 4];
        rasterize(
            &[make_q(0.0, [255; 4])],
            |_| Some(&art),
            &mut flat,
            10,
            10,
            [0.0, 0.0],
        );
        assert_eq!(at(&flat, 3, 4), [200, 0, 0, 255]);
        assert_eq!(at(&flat, 6, 5), [0, 0, 200, 255]);

        let mut up = vec![0u8; 10 * 10 * 4];
        rasterize(
            &[make_q(std::f32::consts::FRAC_PI_2, [255; 4])],
            |_| Some(&art),
            &mut up,
            10,
            10,
            [0.0, 0.0],
        );
        assert_eq!(at(&up, 4, 3), [200, 0, 0, 255]);
        assert_eq!(at(&up, 5, 6), [0, 0, 200, 255]);

        let mut red = vec![0u8; 10 * 10 * 4];
        rasterize(
            &[make_q(0.0, stress_tint(1.0))],
            |_| Some(&art),
            &mut red,
            10,
            10,
            [0.0, 0.0],
        );
        assert_eq!(at(&red, 6, 5), [0, 0, 69, 255]);

        // 2. Standing 210-brick wall reconstructs its own 128x64 source Art pixel-for-pixel!
        let (wall_art, wall_quads) =
            generate_brick_wall_210_fixture(5, [64.0, 64.0], CollapsePhase2d::Standing, true);
        assert_eq!(wall_quads.len(), 210);
        let mut wall_canvas = vec![0u8; 128 * 64 * 4];
        rasterize(
            &wall_quads,
            |id| (id == 5).then_some(&wall_art),
            &mut wall_canvas,
            128,
            64,
            [0.0, 0.0],
        );
        assert_eq!(
            wall_canvas, wall_art.rgba8,
            "standing 210-brick wall ArtQuads must reconstruct source Art pixel for pixel"
        );
    }

    #[test]
    fn disabled_or_empty_batch_is_zero_cost_and_steady_state_prep_has_zero_reallocations() {
        let mut batch = DestructionBatch2d::new(0);
        assert!(!batch.is_enabled());
        assert_eq!(batch.capacity(), 0);

        let cache = DestructionArtCache2d::new();
        assert_eq!(cache.uploaded_texture_count(), 0);

        let (_, wall_quads) =
            generate_brick_wall_210_fixture(5, [80.0, 76.0], CollapsePhase2d::PeakCollapse, true);
        let rep_disabled = batch.prepare_art_quads(&cache, &wall_quads);
        assert!(!rep_disabled.enabled);
        assert_eq!(rep_disabled.emitted_sprites, 0);
        assert_eq!(batch.capacity(), 0);
    }

    #[test]
    fn lossless_96bit_art_quad_and_draw_body_picking_and_selection_gizmos_honor_alpha_and_rotation()
    {
        // Two 96-bit structures whose `(structure << 32) ^ piece` would collide if packed lossily!
        let struct_hi_a: u64 = 0x0001_0000_0000_0000;
        let struct_hi_b: u64 = 0x0002_0000_0000_0000;
        let key_back = PieceKey::new(struct_hi_a, 77);
        let key_front = PieceKey::new(struct_hi_b, 77);
        assert_eq!(
            key_back.stable_sort_id(),
            key_front.stable_sort_id(),
            "demonstrate why 64-bit stable_sort_id is only a tie-breaker while PieceKey is lossless 96-bit"
        );

        // 4x4 art where left half (x < 2) is transparent (alpha=0) and right half (x >= 2) is opaque red!
        let mut rgba = vec![0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 2..4usize {
                let i = (y * 4 + x) * 4;
                rgba[i..i + 4].copy_from_slice(&[220, 40, 30, 255]);
            }
        }
        let art_front = Art::new(4, 4, rgba, [2.0, 2.0]).unwrap();
        let art_back = Art::new(4, 4, [40, 180, 240, 255].repeat(16), [2.0, 2.0]).unwrap();

        let quads = [
            ArtQuad {
                structure: key_back.structure,
                piece: key_back.piece,
                centre: [20.0, 20.0],
                half: [2.0, 2.0],
                rotation: 0.0,
                src: [0, 0, 4, 4],
                tint: [255; 4],
            },
            ArtQuad {
                structure: key_front.structure,
                piece: key_front.piece,
                centre: [20.0, 20.0],
                half: [2.0, 2.0],
                rotation: 0.0,
                src: [0, 0, 4, 4],
                tint: [255; 4],
            },
        ];
        let lookup = |sid: u64| -> Option<&Art> {
            if sid == key_front.structure {
                Some(&art_front)
            } else if sid == key_back.structure {
                Some(&art_back)
            } else {
                None
            }
        };

        // Clicking left half (18.5, 20.0) hits transparent texels on `front` -> passes through to `key_back`!
        let hit_left =
            pick_top_art_quad_2d([18.5, 20.0], &quads, Some(&lookup), 1).expect("left hit");
        assert_eq!(hit_left.key, key_back);

        // Clicking right half (21.5, 20.0) hits opaque texels on `front` -> returns lossless 96-bit `key_front`!
        let hit_right =
            pick_top_art_quad_2d([21.5, 20.0], &quads, Some(&lookup), 1).expect("right hit");
        assert_eq!(hit_right.key, key_front);

        // Selection gizmos: default disabled emits 0 shapes; selecting `key_front` emits 1 rotated UI shape.
        let mut shapes = Vec::new();
        assert_eq!(
            emit_art_quad_selection_gizmos_2d(
                &quads,
                &PieceSelection2dSettings::default(),
                100,
                &mut shapes
            ),
            0
        );
        assert!(shapes.is_empty());

        let sel = PieceSelection2dSettings::piece_keys(vec![key_front]);
        assert_eq!(
            emit_art_quad_selection_gizmos_2d(&quads, &sel, 100, &mut shapes),
            1
        );
        assert_eq!(shapes.len(), 1);
        assert_eq!(shapes[0].layer, Layer2d::UI);

        // Untextured fallback DrawBody2d rotated picking + selection gizmo emission (Gone skipped, sag honored).
        let bodies = [
            DrawBody2d {
                id: "b0".to_owned(),
                state: PieceState2d::Intact,
                piece: Some(3),
                position: [50.0, 40.0],
                rotation: std::f32::consts::FRAC_PI_4,
                boxes: vec![DrawBox2d {
                    piece: 3,
                    half: [6.0, 2.0],
                    offset: [0.0, 0.0],
                }],
                stress: 0.8,
                sag_px: 4.0,
            },
            DrawBody2d {
                id: "gone".to_owned(),
                state: PieceState2d::Gone,
                piece: Some(4),
                position: [50.0, 44.0],
                rotation: 0.0,
                boxes: vec![DrawBox2d {
                    piece: 4,
                    half: [10.0, 10.0],
                    offset: [0.0, 0.0],
                }],
                stress: 0.0,
                sag_px: 0.0,
            },
        ];
        // With apply_cues=true, body 0 sags by +4.0 px to (50, 44); Gone body 1 is ignored!
        let b_hit = pick_top_draw_body_2d([50.0, 44.0], struct_hi_a, &bodies, true)
            .expect("sagged rotated fallback body hit");
        assert_eq!(b_hit.key, PieceKey::new(struct_hi_a, 3));
        let mut fb_shapes = Vec::new();
        assert_eq!(
            emit_draw_body_selection_gizmos_2d(
                struct_hi_a,
                &bodies,
                true,
                &PieceSelection2dSettings::structures(vec![struct_hi_a]),
                200,
                &mut fb_shapes,
            ),
            1
        );
        assert!((fb_shapes[0].center_px[1] - 44.0).abs() < 1e-5);
    }
}
