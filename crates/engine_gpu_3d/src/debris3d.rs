//! Solver-independent instanced 3D destruction debris batching, LOD selection, and zero-allocation
//! steady-state staging pool for [`crate::Renderer3d`].
//!
//! # Phase 0 Seam Contract (for `engine_destruction`)
//!
//! This module intentionally contains **NO physics solver, NO `rapier3d`, NO fracture library, and
//! NO competing destruction graph/data model**. It defines only the minimal render-facing input
//! seam so an external destruction runtime (e.g. `engine_destruction`) can feed chunk transforms
//! cleanly into Patina's lean 3D renderer:
//!
//! - **Classes ([`DebrisClass3d`]):** `StructuralPiece`, `SettledRubble`, and `CosmeticShard` are
//!   kept strictly separate. Under budget pressure, `CosmeticShard` chunks are dropped FIRST;
//!   `StructuralPiece` chunks are never sacrificed to satisfy cosmetic counters.
//! - **Piece key contract ([`PieceKey`]):** matches `engine_destruction::PieceKey`
//!   (`{ structure: u64, piece: u32 }`, serializing as `{"structure": u64, "piece": u32}`) without
//!   linking `engine_destruction`. Never packed into a single `u64`, because a `u64` structure ID
//!   plus a `u32` piece ID (`96` bits) do not fit in `64` bits without loss. Authoritative
//!   `StructuralPiece` and `SettledRubble` chunks carry `Some(PieceKey)`; local `CosmeticShard`
//!   chunks carry `None`.
//! - **Per-chunk input ([`DebrisChunkInput3d`]):**
//!   - `key: Option<PieceKey>` (`Some(PieceKey { structure: u64, piece: u32 })` for
//!     `StructuralPiece` and `SettledRubble`; `None` for `CosmeticShard`)
//!   - `class: DebrisClass3d`
//!   - `material_slot: u16` (`0..MAX_DEBRIS_MATERIAL_SLOTS`, indexing [`DebrisMaterialEntry3d`])
//!   - `position_world: [f64; 3]` (camera-relative `f64` exact at `+100 km`)
//!   - `rotation_quat: [f32; 4]` (`[x, y, z, w]` full 3D tumbling orientation)
//!   - `scale: [f32; 3]`
//!   - `tint: [f32; 3]` (linear RGB multiplier, e.g. scorch/soot darkening)
//!   - `bounding_radius_local: f32` (conservative local sphere radius for frustum culling)
//! - **Per-material entry ([`DebrisMaterialEntry3d`]):**
//!   - `material: Material3d` (standard PBR or Cel material, textures, clearcoat, etc.)
//!   - `lod0_mesh: MeshHandle3d` (near detailed fractured piece mesh)
//!   - `lod1_mesh: MeshHandle3d` (far simplified rubble/box mesh)
//! - **Hard budgets ([`DebrisBudget3d`]):**
//!   - `DebrisBudget3d::desktop_webgpu()` targets Patina destruction plan section 7 (`< 50` added
//!     draws for a 1,024-chunk reference collapse).
//!   - `DebrisBudget3d::webgl2_compat()` targets the WebGL2 / weak-device tier (`< 30` added draws,
//!     half-tier chunk caps, zero compute assumption).
//! - **Zero cost when disabled or empty:** when `!budget.enabled` or `chunks.is_empty()`,
//!   [`crate::Renderer3d`] allocates zero GPU buffers, issues zero draw calls, and produces
//!   bit-identical pixels to non-destruction scenes.

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::camera3d::Camera3d;
use crate::culling::FrustumPlanes3d;
use crate::geometry::{MeshData3d, Vertex3d, generate_box};
use crate::renderer3d::{InstanceGpu3d, Material3d, MeshHandle3d};

/// Hard cap on total debris chunk instances uploaded in one persistent GPU vertex buffer (`2,048`).
pub const MAX_DEBRIS_CHUNKS_3D: u32 = 2_048;
/// Hard cap on distinct debris material slots in one collapse scene (`8` materials × `2` LODs = `16` buckets).
pub const MAX_DEBRIS_MATERIAL_SLOTS_3D: u32 = 8;
/// Total `(material_slot, lod)` instanced draw buckets (`8 × 2 = 16`).
pub const MAX_DEBRIS_BUCKETS_3D: usize = 16;
/// Maximum drawn-only vertical sag cue (`0.15` meters along `-Y`) applied to intact 3D structural
/// pieces at peak strain (`strain = 1.0`), matching `engine_destruction_3d::SAG_DRAW_M`.
pub const SAG_DRAW_M_3D: f64 = 0.15;
/// Base `pick_batch_id` (`64`) assigned to debris buckets `0..16` (`64..80`) in [`OBJECT_ID_3D_WGSL`](crate::OBJECT_ID_3D_WGSL),
/// encoding `R = 192..=207` so GPU pixel picking distinguishes regular items (`1..=64`),
/// instanced batches (`128..=191`), and destruction debris chunks (`192..=207`) with zero extra buffers.
pub const DEBRIS_PICK_BATCH_BASE_3D: u32 = 64;

/// Three strictly separated destruction debris lifecycle classes (never merged into one pool).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DebrisClass3d {
    /// Authoritative detached/falling gameplay structural piece (highest render & shadow priority).
    StructuralPiece,
    /// Frozen/settled static rubble chunk (medium priority; transitions to LOD1 at distance).
    SettledRubble,
    /// Local-only visual shard/chip (lowest priority; cut FIRST under budget pressure, no shadows).
    CosmeticShard,
}

/// Render-seam piece identifier matching `engine_destruction::PieceKey`
/// (`{"structure": u64, "piece": u32}`) without linking `engine_destruction`.
///
/// Names one cooked piece across the world by its owning structure (`u64` scene-entity ID) and its
/// cooked piece ID (`u32`) within that structure. Never packed into a single `u64`, because a `u64`
/// structure ID plus a `u32` piece ID (`96` bits) do not fit in `64` bits without loss.
/// Authoritative [`DebrisClass3d::StructuralPiece`] and [`DebrisClass3d::SettledRubble`] chunks
/// carry `Some(PieceKey)`; local [`DebrisClass3d::CosmeticShard`] chunks carry `None`.
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct PieceKey {
    /// Stable owning structure / scene-entity identifier (`engine_destruction::StructureId(u64)`).
    pub structure: u64,
    /// Cooked piece identifier unique within `structure` (`engine_destruction::PieceId(u32)`).
    pub piece: u32,
}

impl PieceKey {
    /// Constructs a [`PieceKey`] from `(structure: u64, piece: u32)`.
    #[must_use]
    pub const fn new(structure: u64, piece: u32) -> Self {
        Self { structure, piece }
    }
}

impl From<(u64, u32)> for PieceKey {
    fn from((structure, piece): (u64, u32)) -> Self {
        Self { structure, piece }
    }
}

/// Lifecycle state of a cooked 3D destruction piece, mirroring `engine_destruction::PieceState`
/// without linking `engine_destruction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PieceState3d {
    /// Still attached to its supporting structure (`DebrisClass3d::StructuralPiece`).
    Intact,
    /// Support lost and queued to detach (`DebrisClass3d::StructuralPiece`).
    Waiting,
    /// Actively falling/tumbling (`DebrisClass3d::StructuralPiece`).
    Falling,
    /// Settled/frozen on the ground (`DebrisClass3d::SettledRubble`).
    Rubble,
    /// Removed or despawned (omitted from rendering).
    Gone,
}

impl PieceState3d {
    /// Maps this piece state onto its render lifecycle class (`None` when [`Self::Gone`]).
    #[must_use]
    pub const fn debris_class(self) -> Option<DebrisClass3d> {
        match self {
            Self::Intact | Self::Waiting | Self::Falling => Some(DebrisClass3d::StructuralPiece),
            Self::Rubble => Some(DebrisClass3d::SettledRubble),
            Self::Gone => None,
        }
    }

    /// Untextured debug-box sRGB colour matching `engine_destruction::PieceState::debug_colour`.
    #[must_use]
    pub const fn debug_colour_rgba8(self) -> [u8; 4] {
        match self {
            Self::Intact => [168, 168, 160, 255],
            Self::Waiting => [230, 180, 60, 255],
            Self::Falling => [250, 120, 40, 255],
            Self::Rubble | Self::Gone => [130, 96, 64, 255],
        }
    }
}

/// Computes the Studio/debug sRGB red stress tint (`[255, gb, gb, 255]`) for `stress` in `[0.0, 1.0]`,
/// matching `engine_destruction_2d::art::stress_tint` / `engine_destruction_3d`.
///
/// Below `0.5` returns pure neutral white `[255, 255, 255, 255]`; from `0.5` to `1.0` ramps
/// green/blue linearly down to `89` (`[255, 89, 89, 255]`). Non-finite inputs return neutral white.
#[must_use]
pub fn stress_tint_rgba8(stress: f32) -> [u8; 4] {
    if !stress.is_finite() || stress <= 0.5 {
        return [255, 255, 255, 255];
    }
    let t = ((stress - 0.5) * 2.0).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let gb = (255.0 - 166.0 * t).round().clamp(0.0, 255.0) as u8;
    [255, gb, gb, 255]
}

/// Converts a single 8-bit sRGB channel (`0..=255`) to linear `[0.0, 1.0]`.
#[must_use]
pub fn srgb_u8_to_linear_f32(c: u8) -> f32 {
    if c == 255 {
        return 1.0;
    }
    if c == 0 {
        return 0.0;
    }
    let s = f32::from(c) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts [`stress_tint_rgba8`] into linear RGB `[f32; 3]` suitable for [`DebrisChunkInput3d::tint`].
#[must_use]
pub fn stress_tint_linear_rgb(stress: f32) -> [f32; 3] {
    let [r, g, b, _] = stress_tint_rgba8(stress);
    [
        srgb_u8_to_linear_f32(r),
        srgb_u8_to_linear_f32(g),
        srgb_u8_to_linear_f32(b),
    ]
}

/// Computes the untextured debug-box sRGB colour for `state`, lerping stressed
/// [`PieceState3d::Intact`] pieces (`stress > 0.5`) from `[168, 168, 160]` toward `[230, 60, 40]`
/// in exact parity with `engine_destruction_2d::DrawBody::colour`.
#[must_use]
pub fn debug_piece_colour_rgba8(state: PieceState3d, stress: f32) -> [u8; 4] {
    let base = state.debug_colour_rgba8();
    if state != PieceState3d::Intact || !stress.is_finite() || stress <= 0.5 {
        return base;
    }
    let t = ((stress - 0.5) * 2.0).clamp(0.0, 1.0);
    let red = [230.0_f32, 60.0, 40.0];
    let mut out = base;
    for i in 0..3 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            out[i] = (f32::from(base[i]) + (red[i] - f32::from(base[i])) * t)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Solver-independent 3D cooked/simulated piece snapshot mirroring `engine_destruction_3d::Chunk3`
/// (`key`, `state`, `position`, `rotation`, `half_m`) with `f64` world coordinates for `+100 km`
/// camera-relative precision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Chunk3Input3d {
    /// Authoritative piece key (`{ structure: u64, piece: u32 }`).
    pub key: PieceKey,
    /// Current piece lifecycle state ([`PieceState3d::Gone`] is omitted from rendering).
    pub state: PieceState3d,
    /// World-space piece center in `f64` meters (`+100 km` camera-relative safe).
    pub position_world: [f64; 3],
    /// Unit orientation quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// Half-extents `[hx, hy, hz]` in meters.
    pub half_m: [f32; 3],
}

impl Chunk3Input3d {
    /// Converts this 3D piece snapshot into a [`DebrisChunkInput3d`] for a mesh authored with
    /// symmetric `mesh_half_extent` (`1.0` for `generate_fractured_chunk_lod0([1.0, 1.0, 1.0])`,
    /// `0.5` for a `1 m` cube).
    ///
    /// - Returns `None` when `self.state == PieceState3d::Gone`.
    /// - When `apply_cues` is `true` and `self.state == PieceState3d::Intact`, applies drawn-only
    ///   vertical sag (`-strain.clamp(0.0, 1.0) * SAG_DRAW_M_3D` on `Y`, never mutating physics
    ///   bodies) and [`stress_tint_linear_rgb`].
    #[must_use]
    pub fn to_debris_chunk(
        &self,
        material_slot: u16,
        mesh_half_extent: f32,
        stress: f32,
        strain: f32,
        apply_cues: bool,
    ) -> Option<DebrisChunkInput3d> {
        let class = self.state.debris_class()?;
        let mhe = if mesh_half_extent.is_finite() && mesh_half_extent > 1e-4 {
            mesh_half_extent
        } else {
            1.0
        };
        let hx = if self.half_m[0].is_finite() {
            self.half_m[0].max(0.01)
        } else {
            0.05
        };
        let hy = if self.half_m[1].is_finite() {
            self.half_m[1].max(0.01)
        } else {
            0.05
        };
        let hz = if self.half_m[2].is_finite() {
            self.half_m[2].max(0.01)
        } else {
            0.05
        };
        let sag_m = if apply_cues && self.state == PieceState3d::Intact && strain.is_finite() {
            f64::from(strain.clamp(0.0, 1.0)) * SAG_DRAW_M_3D
        } else {
            0.0
        };
        let tint = if apply_cues && self.state == PieceState3d::Intact {
            stress_tint_linear_rgb(stress)
        } else {
            [1.0, 1.0, 1.0]
        };
        #[allow(clippy::cast_possible_truncation)]
        let sx = (f64::from(hx) / f64::from(mhe)).clamp(0.01, 1.0e4) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let sy = (f64::from(hy) / f64::from(mhe)).clamp(0.01, 1.0e4) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let sz = (f64::from(hz) / f64::from(mhe)).clamp(0.01, 1.0e4) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let bound_r = (f64::from(mhe) * 3.0_f64.sqrt()).clamp(0.05, 1.0e4) as f32;
        Some(DebrisChunkInput3d {
            key: Some(self.key),
            class,
            material_slot,
            position_world: [
                self.position_world[0],
                self.position_world[1] - sag_m,
                self.position_world[2],
            ],
            rotation_quat: self.rotation,
            scale: [sx, sy, sz],
            tint,
            bounding_radius_local: bound_r,
        })
    }

    /// Convenience wrapper around [`Self::to_debris_chunk`] for unit-half-extent meshes
    /// (`mesh_half_extent = 1.0`, e.g. `generate_fractured_chunk_lod0([1.0, 1.0, 1.0])`).
    #[must_use]
    pub fn to_unit_half_extent_debris_chunk(
        &self,
        material_slot: u16,
        stress: f32,
        strain: f32,
        apply_cues: bool,
    ) -> Option<DebrisChunkInput3d> {
        self.to_debris_chunk(material_slot, 1.0, stress, strain, apply_cues)
    }
}

/// Most authoritative moving bodies `MultiplayerSafe` keeps active in 2D and 3D
/// (`engine_destruction::MULTIPLAYER_SAFE_BODIES`).
pub const MULTIPLAYER_SAFE_BODIES_3D: u32 = 64;

/// Provisional structural analysis budget per fixed tick on desktop and WebGPU
/// (`engine_destruction::DEFAULT_ANALYSIS_UNITS_PER_TICK`).
pub const DEFAULT_ANALYSIS_UNITS_PER_TICK_3D: u32 = 4096;

/// Provisional structural analysis budget per fixed tick on WebGL2 and weak devices
/// (`engine_destruction::WEAK_DEVICE_ANALYSIS_UNITS_PER_TICK`).
pub const WEAK_DEVICE_ANALYSIS_UNITS_PER_TICK_3D: u32 = 2048;

/// Policy cap on explosive section throw speed (`engine_destruction::MAX_BLAST_SPEED_MPS`).
pub const MAX_BLAST_SPEED_MPS_3D: f32 = 30.0;

/// Explosive section push parameters (`engine_destruction::BlastPush`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlastPush3d {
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
pub const DEFAULT_BLAST_PUSH_3D: BlastPush3d = BlastPush3d {
    fraction: 0.01,
    radius_m: 3.0,
    lift: 0.3,
    max_speed_mps: MAX_BLAST_SPEED_MPS_3D,
};

impl BlastPush3d {
    /// Launch speed in `m/s` imparted to a loose section of `mass_kg` at `distance_m` from an
    /// explosive charge of `amount_j` Joules (`0.0` out of range, massless, or non-finite).
    #[must_use]
    pub fn speed_mps(&self, amount_j: f64, distance_m: f64, mass_kg: f64) -> f64 {
        if !self.radius_m.is_finite()
            || !self.fraction.is_finite()
            || !self.max_speed_mps.is_finite()
            || !amount_j.is_finite()
            || !distance_m.is_finite()
            || !mass_kg.is_finite()
        {
            return 0.0;
        }
        let radius = f64::from(self.radius_m);
        let frac = f64::from(self.fraction);
        let max_spd = f64::from(self.max_speed_mps);
        if radius <= 0.0 || frac <= 0.0 || max_spd <= 0.0 || amount_j <= 0.0 || mass_kg <= 0.0 {
            return 0.0;
        }
        let clamped_dist = distance_m.max(0.0);
        let falloff = 1.0 - clamped_dist / radius;
        if !(falloff > 0.0 && falloff.is_finite()) {
            return 0.0;
        }
        let energy = frac * amount_j * falloff;
        let speed = (2.0 * energy / mass_kg).sqrt();
        if speed.is_finite() {
            speed.min(max_spd)
        } else {
            0.0
        }
    }
}

/// 3D active-body and structural-analysis budgets for a [`DestructionPreset3d`]
/// (`engine_destruction::Budgets`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DestructionPresetBudgets3d {
    /// Maximum active authoritative bodies (`None` for `Custom`).
    pub active_bodies: Option<u32>,
    /// Structural analysis work units per fixed tick (`0` for non-structural presets).
    pub analysis_units_per_tick: u32,
}

/// Named 3D destruction budget presets mirroring `engine_destruction::Preset` wire-for-wire
/// (`snake_case`) without linking `engine_destruction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DestructionPreset3d {
    /// Local visual chips/shards only (`0` active structural/rubble bodies).
    Cosmetic,
    /// Destructible cover props (`128` active 3D bodies desktop/WebGPU, `64` weak/WebGL2).
    Cover,
    /// Multi-room structural breaches (`512` active 3D bodies desktop/WebGPU, `256` weak/WebGL2).
    Structural,
    /// Full-building collapse (`1,024` active 3D bodies desktop/WebGPU, `512` weak/WebGL2).
    FullCollapse,
    /// Bandwidth-bounded replicated destruction (`64` active 3D bodies desktop, `32` weak/WebGL2).
    MultiplayerSafe,
    /// Caller-supplied custom limits (`None` preset cap override).
    Custom,
}

impl DestructionPreset3d {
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

    /// Active 3D physics/render body cap matching `engine_destruction::Preset::budgets_3d(weak_device).active_bodies`.
    #[must_use]
    pub const fn active_bodies_3d(self, weak_device: bool) -> Option<u32> {
        match self {
            Self::Cosmetic => Some(0),
            Self::Cover => Some(if weak_device { 64 } else { 128 }),
            Self::Structural => Some(if weak_device { 256 } else { 512 }),
            Self::FullCollapse => Some(if weak_device { 512 } else { 1_024 }),
            Self::MultiplayerSafe => Some(if weak_device {
                MULTIPLAYER_SAFE_BODIES_3D / 2
            } else {
                MULTIPLAYER_SAFE_BODIES_3D
            }),
            Self::Custom => None,
        }
    }

    /// Full 3D preset budgets matching `engine_destruction::Preset::budgets_3d(weak_device)`.
    #[must_use]
    pub const fn budgets_3d(self, weak_device: bool) -> DestructionPresetBudgets3d {
        let units = if weak_device {
            WEAK_DEVICE_ANALYSIS_UNITS_PER_TICK_3D
        } else {
            DEFAULT_ANALYSIS_UNITS_PER_TICK_3D
        };
        DestructionPresetBudgets3d {
            active_bodies: self.active_bodies_3d(weak_device),
            analysis_units_per_tick: if self.structural() { units } else { 0 },
        }
    }

    /// Explosive blast push (`None` for `Cosmetic`, `Some(DEFAULT_BLAST_PUSH_3D)` otherwise).
    #[must_use]
    pub const fn blast_push(self) -> Option<BlastPush3d> {
        match self {
            Self::Cosmetic => None,
            Self::Cover
            | Self::Structural
            | Self::FullCollapse
            | Self::MultiplayerSafe
            | Self::Custom => Some(DEFAULT_BLAST_PUSH_3D),
        }
    }
}

/// Solver-independent per-chunk render transform and class record.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DebrisChunkInput3d {
    /// Authoritative piece key `Some(PieceKey { structure: u64, piece: u32 })` for
    /// [`DebrisClass3d::StructuralPiece`] and [`DebrisClass3d::SettledRubble`], or `None` for local
    /// [`DebrisClass3d::CosmeticShard`] chunks (which are seeded from journal events and never saved
    /// or replicated).
    pub key: Option<PieceKey>,
    /// Debris lifecycle class governing culling, shadow eligibility, and budget shedding order.
    pub class: DebrisClass3d,
    /// Zero-based material index into the submitted `&[DebrisMaterialEntry3d]` slice (`0..8`).
    pub material_slot: u16,
    /// World-space chunk center in `f64` meters (camera-relative safe at `+100 km`).
    pub position_world: [f64; 3],
    /// Unit orientation quaternion `[x, y, z, w]` for arbitrary 3D tumbling.
    pub rotation_quat: [f32; 4],
    /// Non-uniform local chunk scale `[sx, sy, sz]`.
    pub scale: [f32; 3],
    /// Linear RGB albedo tint multiplier (e.g. soot/scorch darkening `[1.0, 1.0, 1.0]` neutral).
    pub tint: [f32; 3],
    /// Conservative local-space bounding sphere radius before `scale` (meters).
    pub bounding_radius_local: f32,
}

impl DebrisChunkInput3d {
    /// Returns `true` when `key` satisfies the class seam contract (`Some` for
    /// [`DebrisClass3d::StructuralPiece`] and [`DebrisClass3d::SettledRubble`]; `None` for
    /// [`DebrisClass3d::CosmeticShard`]).
    #[must_use]
    pub const fn has_valid_piece_key(&self) -> bool {
        match self.class {
            DebrisClass3d::StructuralPiece | DebrisClass3d::SettledRubble => self.key.is_some(),
            DebrisClass3d::CosmeticShard => self.key.is_none(),
        }
    }
}

/// Material and dual-LOD mesh pair bound to one `material_slot` (`0..8`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebrisMaterialEntry3d {
    /// PBR or Cel shading material for chunks using this slot.
    pub material: Material3d,
    /// High-detail fractured mesh used when distance `<= budget.lod0_max_distance`.
    pub lod0_mesh: MeshHandle3d,
    /// Simplified low-poly mesh used for distant chunks (`> budget.lod0_max_distance`).
    pub lod1_mesh: MeshHandle3d,
}

/// Tier-aware hard budgets and LOD distances for instanced destruction debris rendering.
///
/// Defaults to `enabled: false` (zero GPU allocations, zero passes, bit-identical output).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DebrisBudget3d {
    /// Master enable switch (`false` by default -> strict zero-cost gate).
    pub enabled: bool,
    /// Maximum rendered `StructuralPiece` chunks per frame.
    pub max_structural_chunks: u32,
    /// Maximum rendered `SettledRubble` chunks per frame.
    pub max_rubble_chunks: u32,
    /// Maximum rendered `CosmeticShard` chunks per frame (cut FIRST under tight budgets).
    pub max_cosmetic_chunks: u32,
    /// Hard upper bound on combined Forward+ and Shadow debris draw calls (`< 50` WebGPU, `< 30` WebGL2).
    pub max_total_draws: u32,
    /// Camera distance threshold (meters) switching chunks from `lod0_mesh` to `lod1_mesh`.
    pub lod0_max_distance: f32,
    /// Camera distance beyond which `CosmeticShard` chunks are culled immediately.
    pub cosmetic_cull_distance: f32,
    /// Number of CSM directional shadow cascades (`0..=4`) receiving debris shadows (`2` desktop, `1` WebGL2).
    pub shadow_cascade_count: u32,
    /// Whether `SettledRubble` chunks cast directional shadows (structural always casts if `shadow_cascade_count > 0`).
    pub shadow_cast_rubble: bool,
    /// Whether `CosmeticShard` chunks cast directional shadows (`false` by default).
    pub shadow_cast_cosmetic: bool,
}

impl Default for DebrisBudget3d {
    fn default() -> Self {
        Self {
            enabled: false,
            max_structural_chunks: 512,
            max_rubble_chunks: 512,
            max_cosmetic_chunks: 1_024,
            max_total_draws: 48,
            lod0_max_distance: 16.0,
            cosmetic_cull_distance: 32.0,
            shadow_cascade_count: 2,
            shadow_cast_rubble: true,
            shadow_cast_cosmetic: false,
        }
    }
}

impl DebrisBudget3d {
    /// Desktop & WebGPU budget targeting Patina destruction plan section 7 (`< 50` added draws).
    #[must_use]
    pub const fn desktop_webgpu() -> Self {
        Self {
            enabled: true,
            max_structural_chunks: 512,
            max_rubble_chunks: 512,
            max_cosmetic_chunks: 1_024,
            max_total_draws: 48,
            lod0_max_distance: 16.0,
            cosmetic_cull_distance: 36.0,
            shadow_cascade_count: 2,
            shadow_cast_rubble: true,
            shadow_cast_cosmetic: false,
        }
    }

    /// WebGL2 / weak-device fallback budget targeting plan section 7 (`< 30` added draws, half caps,
    /// zero compute assumption).
    #[must_use]
    pub const fn webgl2_compat() -> Self {
        Self {
            enabled: true,
            max_structural_chunks: 256,
            max_rubble_chunks: 256,
            max_cosmetic_chunks: 256,
            max_total_draws: 24,
            lod0_max_distance: 11.0,
            cosmetic_cull_distance: 22.0,
            shadow_cascade_count: 1,
            shadow_cast_rubble: false,
            shadow_cast_cosmetic: false,
        }
    }

    /// Builds an enabled [`DebrisBudget3d`] matching [`DestructionPreset3d`] and device tier
    /// (`weak_device = true` for `Tier0WebGl2Compat` / weak mobile adapters).
    ///
    /// Note that [`DebrisBudget3d::default()`] remains `enabled: false` so scenes that do not opt
    /// into destruction pay zero cost.
    #[must_use]
    pub const fn for_preset_3d(preset: DestructionPreset3d, weak_device: bool) -> Self {
        let base = if weak_device {
            Self::webgl2_compat()
        } else {
            Self::desktop_webgpu()
        };
        match preset {
            DestructionPreset3d::Cosmetic => Self {
                max_structural_chunks: 0,
                max_rubble_chunks: 0,
                max_cosmetic_chunks: if weak_device { 128 } else { 256 },
                shadow_cascade_count: 0,
                ..base
            },
            DestructionPreset3d::Cover => {
                let cap = if weak_device { 64 } else { 128 };
                Self {
                    max_structural_chunks: cap,
                    max_rubble_chunks: cap,
                    max_cosmetic_chunks: if weak_device { 128 } else { 256 },
                    ..base
                }
            }
            DestructionPreset3d::Structural => {
                let cap = if weak_device { 256 } else { 512 };
                Self {
                    max_structural_chunks: cap,
                    max_rubble_chunks: cap,
                    ..base
                }
            }
            DestructionPreset3d::FullCollapse => {
                let cap = if weak_device { 512 } else { 1_024 };
                Self {
                    max_structural_chunks: cap,
                    max_rubble_chunks: cap,
                    ..base
                }
            }
            DestructionPreset3d::MultiplayerSafe => {
                let cap = if weak_device { 32 } else { 64 };
                Self {
                    max_structural_chunks: cap,
                    max_rubble_chunks: cap,
                    max_cosmetic_chunks: if weak_device { 64 } else { 128 },
                    ..base
                }
            }
            DestructionPreset3d::Custom => base,
        }
    }
}

/// One contiguous hardware-instanced draw slice inside [`DebrisBatchPool3d`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DebrisDrawBucket3d {
    /// Material entry index (`0..8`).
    pub material_slot: u16,
    /// `0` = LOD0 high-detail mesh, `1` = LOD1 simplified mesh.
    pub lod: u8,
    /// Starting instance index inside `visible_instances`.
    pub visible_offset: u32,
    /// Number of visible instances in this Forward+ draw call (`0` = skipped).
    pub visible_count: u32,
    /// Starting instance index inside `shadow_instances`.
    pub shadow_offset: u32,
    /// Number of shadow-casting instances in this Shadow draw call (`0` = skipped).
    pub shadow_count: u32,
}

/// Telemetry produced by [`DebrisBatchPool3d::prepare_frame`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebrisPrepareReport3d {
    /// Total chunks examined from input slice.
    pub input_chunks: u32,
    /// Rendered `StructuralPiece` instances.
    pub structural_drawn: u32,
    /// Rendered `SettledRubble` instances.
    pub rubble_drawn: u32,
    /// Rendered `CosmeticShard` instances.
    pub cosmetic_drawn: u32,
    /// `CosmeticShard` instances dropped due to cosmetic cap or cosmetic cull distance.
    pub cosmetic_dropped: u32,
    /// Non-cosmetic or cosmetic chunks rejected by camera frustum culling.
    pub frustum_culled: u32,
    /// Chunks rejected because `key` violated the class contract (`None` on structural/rubble or
    /// `Some(_)` on cosmetic shards).
    pub invalid_key_rejected: u32,
    /// Authoritative structural/rubble chunks rejected because their `PieceKey` duplicated an
    /// already-submitted piece in the same frame.
    pub duplicate_key_rejected: u32,
    /// Rendered instances using `lod0_mesh`.
    pub lod0_drawn: u32,
    /// Rendered instances using `lod1_mesh`.
    pub lod1_drawn: u32,
    /// Number of non-empty Forward+ instanced draw calls scheduled.
    pub planned_forward_draws: u32,
    /// Number of non-empty CSM shadow instanced draw calls scheduled (across active cascades).
    pub planned_shadow_draws: u32,
    /// Cumulative number of steady-state CPU buffer reallocations since pool creation (must stay `0`).
    pub steady_state_reallocations: u64,
}

#[derive(Debug, Default, Clone, Copy)]
struct AcceptedChunkMeta {
    key: Option<PieceKey>,
    bucket_idx: u8,
    casts_shadow: bool,
    use_lod1: bool,
    class_prio: u8,
    input_idx: u32,
}

#[derive(Debug, Default, Clone, Copy)]
struct CandidateChunkMeta {
    order_key: PieceKey,
    bucket_idx: u8,
    casts_shadow: bool,
    use_lod1: bool,
    input_idx: u32,
}

/// Pre-allocated, reusable CPU staging pool for zero-allocation steady-state debris batching.
///
/// Uses a deterministic 2-pass counting sort over fixed `MAX_DEBRIS_BUCKETS_3D = 16` buckets
/// (`8 materials × 2 LODs`) and orders authoritative `StructuralPiece` / `SettledRubble` chunks by
/// [`PieceKey`] (`(structure: u64, piece: u32)`) in-place so steady-state frames perform **zero
/// heap allocations** and remain order-independent across multi-structure submissions.
#[derive(Debug)]
pub struct DebrisBatchPool3d {
    capacity: usize,
    visible_instances: Vec<InstanceGpu3d>,
    shadow_instances: Vec<InstanceGpu3d>,
    accepted: Vec<AcceptedChunkMeta>,
    candidates: Vec<CandidateChunkMeta>,
    seen_keys: Vec<PieceKey>,
    buckets: [DebrisDrawBucket3d; MAX_DEBRIS_BUCKETS_3D],
    steady_state_reallocations: u64,
}

impl DebrisBatchPool3d {
    /// Pre-allocates a reusable staging pool sized for `max_chunks` (clamped to [`MAX_DEBRIS_CHUNKS_3D`]).
    #[must_use]
    pub fn with_capacity(max_chunks: u32) -> Self {
        let cap = usize::try_from(max_chunks.clamp(16, MAX_DEBRIS_CHUNKS_3D)).unwrap_or(2_048);
        let cand_cap = usize::try_from(MAX_DEBRIS_CHUNKS_3D).unwrap_or(2_048);
        Self {
            capacity: cap,
            visible_instances: Vec::with_capacity(cap),
            shadow_instances: Vec::with_capacity(cap),
            accepted: Vec::with_capacity(cap),
            candidates: Vec::with_capacity(cand_cap),
            seen_keys: Vec::with_capacity(cand_cap),
            buckets: [DebrisDrawBucket3d::default(); MAX_DEBRIS_BUCKETS_3D],
            steady_state_reallocations: 0,
        }
    }

    /// Maximum chunk capacity pre-allocated inside this staging pool.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Cumulative steady-state reallocation counter (guaranteed `0` when staying within `capacity`).
    #[must_use]
    pub const fn steady_state_reallocations(&self) -> u64 {
        self.steady_state_reallocations
    }

    /// Number of chunks admitted during the most recent [`Self::prepare_frame`] call.
    #[must_use]
    pub fn accepted_count(&self) -> usize {
        self.accepted.len()
    }

    /// Resolves the authoritative [`PieceKey`] for an admitted debris `instance_index` (`Some` for
    /// structural/rubble chunks, `None` for cosmetic shards or out-of-range indices).
    #[must_use]
    pub fn accepted_piece_key(&self, admitted_index: u32) -> Option<PieceKey> {
        let idx = usize::try_from(admitted_index).ok()?;
        self.accepted.get(idx)?.key
    }

    /// Resolves the caller's original slice index for an admitted debris `instance_index`.
    #[must_use]
    pub fn accepted_input_index(&self, admitted_index: u32) -> Option<u32> {
        let idx = usize::try_from(admitted_index).ok()?;
        Some(self.accepted.get(idx)?.input_idx)
    }

    /// Resolves the `(material_slot << 1) | lod` draw bucket (`0..16`) for an admitted debris
    /// `instance_index`.
    #[must_use]
    pub fn accepted_bucket_index(&self, admitted_index: u32) -> Option<u32> {
        let idx = usize::try_from(admitted_index).ok()?;
        Some(u32::from(self.accepted.get(idx)?.bucket_idx))
    }

    /// Resolves a GPU Object-ID pixel hit ([`crate::GpuObjectPick3d`]) to its authoritative
    /// [`PieceKey`] (`Some(PieceKey)` for structural/rubble chunks, `None` for cosmetic shards or
    /// non-debris scene items).
    #[must_use]
    pub fn resolve_gpu_pick(&self, pick: crate::selection3d::GpuObjectPick3d) -> Option<PieceKey> {
        match pick {
            crate::selection3d::GpuObjectPick3d::Debris { admitted_index, .. } => {
                self.accepted_piece_key(admitted_index)
            }
            crate::selection3d::GpuObjectPick3d::Item { .. }
            | crate::selection3d::GpuObjectPick3d::Instance { .. } => None,
        }
    }

    /// Resolves a CPU raycast target ([`crate::PickTarget3d`]) to its authoritative [`PieceKey`]
    /// (`Some(PieceKey)` for structural/rubble chunks, `None` for cosmetic shards or non-debris
    /// scene items).
    #[must_use]
    pub fn resolve_cpu_pick(&self, target: crate::picking::PickTarget3d) -> Option<PieceKey> {
        match target {
            crate::picking::PickTarget3d::Debris { admitted_index, .. } => {
                self.accepted_piece_key(admitted_index)
            }
            crate::picking::PickTarget3d::Item { .. }
            | crate::picking::PickTarget3d::Instance { .. } => None,
        }
    }

    /// Packed visible `InstanceGpu3d` records sorted contiguously by `(material_slot, lod)`.
    #[must_use]
    pub fn visible_instances(&self) -> &[InstanceGpu3d] {
        &self.visible_instances
    }

    /// Packed shadow-casting `InstanceGpu3d` records sorted contiguously by `(material_slot, lod)`.
    #[must_use]
    pub fn shadow_instances(&self) -> &[InstanceGpu3d] {
        &self.shadow_instances
    }

    /// Prepared draw buckets (`MAX_DEBRIS_BUCKETS_3D = 16`).
    #[must_use]
    pub const fn buckets(&self) -> &[DebrisDrawBucket3d; MAX_DEBRIS_BUCKETS_3D] {
        &self.buckets
    }

    /// Builds instanced draw buckets for one frame with zero steady-state heap allocations.
    ///
    /// - Enforces the [`PieceKey`] seam contract (`Some(PieceKey { structure: u64, piece: u32 })`
    ///   for `StructuralPiece` and `SettledRubble`; `None` for `CosmeticShard`), rejecting
    ///   mismatched or duplicate piece keys cleanly without panicking or allocating.
    /// - Orders authoritative `StructuralPiece` and `SettledRubble` chunks deterministically by
    ///   [`PieceKey`] so multi-structure / hash-map submission order never alters instance output
    ///   or budget shedding.
    /// - Enforces class separation (`StructuralPiece` -> `SettledRubble` -> `CosmeticShard`):
    ///   cosmetic shards are ALWAYS shed first under tight budgets or distance limits.
    /// - Frustum-culls chunks in camera-relative `f64` world space (`+100 km` bit-identical).
    /// - Selects `LOD0` vs `LOD1` per chunk from camera distance.
    /// - Enforces `budget.max_total_draws` hard ceiling (dropping shadow draws on LOD1/rubble first,
    ///   then lowest-priority cosmetic/far buckets if ever needed).
    pub fn prepare_frame(
        &mut self,
        camera: &Camera3d,
        frustum: &FrustumPlanes3d,
        material_count: usize,
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
        object_slot_base: u32,
    ) -> DebrisPrepareReport3d {
        self.prepare_frame_with_selection(
            camera,
            frustum,
            material_count,
            chunks,
            budget,
            object_slot_base,
            None,
        )
    }

    /// Builds instanced draw buckets for one frame while marking chunks matching `selection`
    /// (`selected_piece_keys` or `selected_structures`) via `InstanceGpu3d::tint_flag[3] = 2.0` so
    /// [`crate::OBJECT_ID_3D_WGSL`] / [`crate::SELECTION_OUTLINE_3D_WGSL`] highlight individual
    /// picked [`PieceKey`] chunks or structures with zero extra GPU buffers or passes.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_frame_with_selection(
        &mut self,
        camera: &Camera3d,
        frustum: &FrustumPlanes3d,
        material_count: usize,
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
        object_slot_base: u32,
        selection: Option<&crate::selection3d::SelectionOutline3dSettings>,
    ) -> DebrisPrepareReport3d {
        let vis_cap_before = self.visible_instances.capacity();
        let shd_cap_before = self.shadow_instances.capacity();
        let acc_cap_before = self.accepted.capacity();
        let cand_cap_before = self.candidates.capacity();

        self.visible_instances.clear();
        self.shadow_instances.clear();
        self.accepted.clear();
        self.candidates.clear();
        self.seen_keys.clear();
        for (idx, b) in self.buckets.iter_mut().enumerate() {
            *b = DebrisDrawBucket3d {
                material_slot: u16::try_from(idx >> 1).unwrap_or(0),
                lod: u8::try_from(idx & 1).unwrap_or(0),
                visible_offset: 0,
                visible_count: 0,
                shadow_offset: 0,
                shadow_count: 0,
            };
        }

        let mut report = DebrisPrepareReport3d {
            input_chunks: u32::try_from(chunks.len()).unwrap_or(u32::MAX),
            steady_state_reallocations: self.steady_state_reallocations,
            ..DebrisPrepareReport3d::default()
        };

        let mat_cap =
            material_count.min(usize::try_from(MAX_DEBRIS_MATERIAL_SLOTS_3D).unwrap_or(8));
        if !budget.enabled || chunks.is_empty() || mat_cap == 0 {
            return report;
        }

        let clean_dist = |d: f32, lo: f32| -> f32 {
            let v = if d.is_finite() { d.max(lo) } else { lo };
            let sq = f64::from(v) * f64::from(v);
            #[allow(clippy::cast_possible_truncation)]
            {
                sq.min(f64::from(f32::MAX)) as f32
            }
        };
        let lod0_dist_sq = clean_dist(budget.lod0_max_distance, 0.5);
        let cos_dist_sq = clean_dist(budget.cosmetic_cull_distance, 1.0);
        let hard_cap = self
            .capacity
            .min(usize::try_from(MAX_DEBRIS_CHUNKS_3D).unwrap_or(2_048));
        let cand_cap = self.candidates.capacity();
        let shadows_allowed = budget.shadow_cascade_count > 0;

        // Pass 1: admit chunks in strict class priority order (Structural -> Rubble -> Cosmetic)
        // so cosmetic shards can NEVER evict structural gameplay pieces!
        let mut vis_counts = [0u32; MAX_DEBRIS_BUCKETS_3D];
        let mut shd_counts = [0u32; MAX_DEBRIS_BUCKETS_3D];

        for target_class in [DebrisClass3d::StructuralPiece, DebrisClass3d::SettledRubble] {
            let class_limit = match target_class {
                DebrisClass3d::StructuralPiece => budget.max_structural_chunks,
                DebrisClass3d::SettledRubble => budget.max_rubble_chunks,
                DebrisClass3d::CosmeticShard => 0,
            };
            self.candidates.clear();

            for (raw_idx, chunk) in chunks.iter().enumerate() {
                if chunk.class != target_class {
                    continue;
                }
                let Some(piece_key) = chunk.key else {
                    report.invalid_key_rejected = report.invalid_key_rejected.saturating_add(1);
                    continue;
                };
                let m_slot = usize::from(chunk.material_slot);
                if m_slot >= mat_cap {
                    continue;
                }
                // Record & reject duplicate `PieceKey`s across BOTH `StructuralPiece` and
                // `SettledRubble` BEFORE frustum culling or `max_structural_chunks` shedding so
                // off-frustum or budget-shed authoritative structural pieces still prevent stale
                // duplicate rubble with the same `PieceKey` from being drawn (`0` heap allocations).
                if self.seen_keys.last().is_none_or(|&last| last < piece_key) {
                    if self.seen_keys.len() < cand_cap {
                        self.seen_keys.push(piece_key);
                    }
                } else {
                    match self.seen_keys.binary_search(&piece_key) {
                        Ok(_) => {
                            report.duplicate_key_rejected =
                                report.duplicate_key_rejected.saturating_add(1);
                            continue;
                        }
                        Err(insert_pos) => {
                            if self.seen_keys.len() < cand_cap {
                                self.seen_keys.insert(insert_pos, piece_key);
                            }
                        }
                    }
                }
                let Ok(input_idx) = u32::try_from(raw_idx) else {
                    continue;
                };
                if !chunk.position_world.iter().all(|v| v.is_finite()) {
                    report.frustum_culled = report.frustum_culled.saturating_add(1);
                    continue;
                }
                let rel = camera.relative_position(chunk.position_world);
                let dist_sq = rel.length_squared();
                let clean_s = |v: f32| {
                    if v.is_finite() {
                        v.clamp(0.01, 1.0e4)
                    } else {
                        1.0
                    }
                };
                let max_scale = clean_s(chunk.scale[0])
                    .max(clean_s(chunk.scale[1]))
                    .max(clean_s(chunk.scale[2]));
                let local_r = if chunk.bounding_radius_local.is_finite() {
                    chunk.bounding_radius_local.clamp(0.05, 1.0e4)
                } else {
                    0.5
                };
                let world_r = local_r * max_scale;

                if !frustum.sphere_visible([rel.x, rel.y, rel.z], world_r) {
                    report.frustum_culled = report.frustum_culled.saturating_add(1);
                    continue;
                }

                let use_lod1 = dist_sq > lod0_dist_sq;
                let lod_bit = usize::from(use_lod1);
                let bucket_idx = (m_slot << 1) | lod_bit;
                let Ok(b_u8) = u8::try_from(bucket_idx) else {
                    continue;
                };
                let casts_shadow = shadows_allowed
                    && match target_class {
                        DebrisClass3d::StructuralPiece => true,
                        DebrisClass3d::SettledRubble => budget.shadow_cast_rubble && !use_lod1,
                        DebrisClass3d::CosmeticShard => false,
                    };

                let cand = CandidateChunkMeta {
                    order_key: piece_key,
                    bucket_idx: b_u8,
                    casts_shadow,
                    use_lod1,
                    input_idx,
                };
                if self.candidates.len() == cand_cap && cand_cap > 0 {
                    // Compact duplicate PieceKeys in-place before evicting any unique candidate.
                    self.candidates
                        .sort_unstable_by_key(|c| (c.order_key, c.input_idx));
                    self.candidates.dedup_by(|b, a| {
                        if a.order_key == b.order_key {
                            report.duplicate_key_rejected =
                                report.duplicate_key_rejected.saturating_add(1);
                            true
                        } else {
                            false
                        }
                    });
                }
                if self.candidates.len() < cand_cap {
                    self.candidates.push(cand);
                } else if cand_cap > 0 {
                    // Bounded zero-allocation retention of the lowest PieceKeys if an input slice
                    // ever exceeds MAX_DEBRIS_CHUNKS_3D visible chunks of a single class.
                    if self.candidates.iter().any(|c| c.order_key == piece_key) {
                        report.duplicate_key_rejected =
                            report.duplicate_key_rejected.saturating_add(1);
                    } else if let Some((max_i, max_c)) = self
                        .candidates
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, c)| (c.order_key, c.input_idx))
                        && piece_key < max_c.order_key
                    {
                        self.candidates[max_i] = cand;
                    }
                }
            }

            let is_strictly_sorted = self
                .candidates
                .windows(2)
                .all(|w| w[0].order_key < w[1].order_key);
            if !is_strictly_sorted {
                self.candidates
                    .sort_unstable_by_key(|c| (c.order_key, c.input_idx));
            }

            let mut class_admitted = 0u32;
            let mut last_key: Option<PieceKey> = None;
            for cand in &self.candidates {
                if last_key == Some(cand.order_key) {
                    report.duplicate_key_rejected = report.duplicate_key_rejected.saturating_add(1);
                    continue;
                }
                last_key = Some(cand.order_key);
                if class_admitted >= class_limit || self.accepted.len() >= hard_cap {
                    if is_strictly_sorted {
                        break;
                    }
                    continue;
                }

                let b_usize = usize::from(cand.bucket_idx);
                vis_counts[b_usize] = vis_counts[b_usize].saturating_add(1);
                if cand.casts_shadow {
                    shd_counts[b_usize] = shd_counts[b_usize].saturating_add(1);
                }
                let class_prio = match target_class {
                    DebrisClass3d::StructuralPiece => 3,
                    DebrisClass3d::SettledRubble => 2,
                    DebrisClass3d::CosmeticShard => 1,
                };
                self.accepted.push(AcceptedChunkMeta {
                    key: Some(cand.order_key),
                    bucket_idx: cand.bucket_idx,
                    casts_shadow: cand.casts_shadow,
                    use_lod1: cand.use_lod1,
                    class_prio,
                    input_idx: cand.input_idx,
                });
                class_admitted = class_admitted.saturating_add(1);
                match target_class {
                    DebrisClass3d::StructuralPiece => {
                        report.structural_drawn = report.structural_drawn.saturating_add(1);
                    }
                    DebrisClass3d::SettledRubble => {
                        report.rubble_drawn = report.rubble_drawn.saturating_add(1);
                    }
                    DebrisClass3d::CosmeticShard => {}
                }
                if cand.use_lod1 {
                    report.lod1_drawn = report.lod1_drawn.saturating_add(1);
                } else {
                    report.lod0_drawn = report.lod0_drawn.saturating_add(1);
                }
            }
        }

        // Cosmetic shards have no PieceKey (`None`) and are always shed FIRST under budget pressure.
        let mut cosmetic_admitted = 0u32;
        for (raw_idx, chunk) in chunks.iter().enumerate() {
            if chunk.class != DebrisClass3d::CosmeticShard {
                continue;
            }
            if chunk.key.is_some() {
                report.invalid_key_rejected = report.invalid_key_rejected.saturating_add(1);
                continue;
            }
            let m_slot = usize::from(chunk.material_slot);
            if m_slot >= mat_cap {
                continue;
            }
            if !chunk.position_world.iter().all(|v| v.is_finite()) {
                report.frustum_culled = report.frustum_culled.saturating_add(1);
                continue;
            }
            let rel = camera.relative_position(chunk.position_world);
            let dist_sq = rel.length_squared();
            let clean_s = |v: f32| {
                if v.is_finite() {
                    v.clamp(0.01, 1.0e4)
                } else {
                    1.0
                }
            };
            let max_scale = clean_s(chunk.scale[0])
                .max(clean_s(chunk.scale[1]))
                .max(clean_s(chunk.scale[2]));
            let local_r = if chunk.bounding_radius_local.is_finite() {
                chunk.bounding_radius_local.clamp(0.05, 1.0e4)
            } else {
                0.5
            };
            let world_r = local_r * max_scale;

            if !frustum.sphere_visible([rel.x, rel.y, rel.z], world_r) {
                report.frustum_culled = report.frustum_culled.saturating_add(1);
                continue;
            }
            if dist_sq > cos_dist_sq {
                report.cosmetic_dropped = report.cosmetic_dropped.saturating_add(1);
                continue;
            }
            if cosmetic_admitted >= budget.max_cosmetic_chunks || self.accepted.len() >= hard_cap {
                report.cosmetic_dropped = report.cosmetic_dropped.saturating_add(1);
                continue;
            }

            // Cosmetic shards always prefer LOD1 beyond half lod0 distance for speed.
            let use_lod1 = dist_sq > (lod0_dist_sq * 0.35);
            let lod_bit = usize::from(use_lod1);
            let bucket_idx = (m_slot << 1) | lod_bit;
            let casts_shadow = shadows_allowed && budget.shadow_cast_cosmetic;

            let Ok(input_idx) = u32::try_from(raw_idx) else {
                continue;
            };
            let Ok(b_u8) = u8::try_from(bucket_idx) else {
                continue;
            };
            vis_counts[bucket_idx] = vis_counts[bucket_idx].saturating_add(1);
            if casts_shadow {
                shd_counts[bucket_idx] = shd_counts[bucket_idx].saturating_add(1);
            }
            self.accepted.push(AcceptedChunkMeta {
                key: None,
                bucket_idx: b_u8,
                casts_shadow,
                use_lod1,
                class_prio: 1,
                input_idx,
            });
            cosmetic_admitted = cosmetic_admitted.saturating_add(1);
            report.cosmetic_drawn = report.cosmetic_drawn.saturating_add(1);
            if use_lod1 {
                report.lod1_drawn = report.lod1_drawn.saturating_add(1);
            } else {
                report.lod0_drawn = report.lod0_drawn.saturating_add(1);
            }
        }

        // Enforce hard draw-call ceiling (`budget.max_total_draws`) BEFORE building GPU slices so
        // CosmeticShard buckets are ALWAYS shed ahead of SettledRubble and StructuralPiece buckets,
        // and dropped chunks are cleanly reconciled across `self.accepted` and `report`.
        let mut bucket_top_prio = [0_u8; MAX_DEBRIS_BUCKETS_3D];
        for meta in &self.accepted {
            let b_i = usize::from(meta.bucket_idx);
            bucket_top_prio[b_i] = bucket_top_prio[b_i].max(meta.class_prio);
        }
        let cascades = budget.shadow_cascade_count.min(4);
        let casc_usize = usize::try_from(cascades).unwrap_or(0);
        let max_draws = usize::try_from(budget.max_total_draws).unwrap_or(48);
        let mut fwd_draws = vis_counts.iter().filter(|&&c| c > 0).count();
        let mut shd_buckets = shd_counts.iter().filter(|&&c| c > 0).count();
        let mut shed_shd = [false; MAX_DEBRIS_BUCKETS_3D];
        let mut shed_fwd = [false; MAX_DEBRIS_BUCKETS_3D];

        if fwd_draws + shd_buckets * casc_usize > max_draws && casc_usize > 0 {
            for prio in [1_u8, 2, 3] {
                for pass_lod in [1_usize, 0] {
                    for b_idx in (0..MAX_DEBRIS_BUCKETS_3D).rev() {
                        if fwd_draws + shd_buckets * casc_usize <= max_draws {
                            break;
                        }
                        if bucket_top_prio[b_idx] == prio
                            && (b_idx & 1) == pass_lod
                            && shd_counts[b_idx] > 0
                        {
                            shd_counts[b_idx] = 0;
                            shed_shd[b_idx] = true;
                            shd_buckets = shd_buckets.saturating_sub(1);
                        }
                    }
                }
            }
        }
        if fwd_draws > max_draws {
            for prio in [1_u8, 2, 3] {
                for pass_lod in [1_usize, 0] {
                    for b_idx in (0..MAX_DEBRIS_BUCKETS_3D).rev() {
                        if fwd_draws <= max_draws {
                            break;
                        }
                        if bucket_top_prio[b_idx] == prio
                            && (b_idx & 1) == pass_lod
                            && vis_counts[b_idx] > 0
                        {
                            vis_counts[b_idx] = 0;
                            shed_fwd[b_idx] = true;
                            fwd_draws = fwd_draws.saturating_sub(1);
                            if shd_counts[b_idx] > 0 {
                                shd_counts[b_idx] = 0;
                                shed_shd[b_idx] = true;
                                shd_buckets = shd_buckets.saturating_sub(1);
                            }
                        }
                    }
                }
            }
        }
        if shed_fwd.iter().any(|&v| v) || shed_shd.iter().any(|&v| v) {
            self.accepted.retain_mut(|meta| {
                let b_i = usize::from(meta.bucket_idx);
                if shed_fwd[b_i] {
                    match meta.class_prio {
                        3 => report.structural_drawn = report.structural_drawn.saturating_sub(1),
                        2 => report.rubble_drawn = report.rubble_drawn.saturating_sub(1),
                        _ => {
                            report.cosmetic_drawn = report.cosmetic_drawn.saturating_sub(1);
                            report.cosmetic_dropped = report.cosmetic_dropped.saturating_add(1);
                        }
                    }
                    if meta.use_lod1 {
                        report.lod1_drawn = report.lod1_drawn.saturating_sub(1);
                    } else {
                        report.lod0_drawn = report.lod0_drawn.saturating_sub(1);
                    }
                    false
                } else {
                    if shed_shd[b_i] {
                        meta.casts_shadow = false;
                    }
                    true
                }
            });
        }

        // Prefix sum bucket offsets into pre-allocated flat Vecs (zero allocations!).
        let mut vis_total = 0u32;
        let mut shd_total = 0u32;
        let mut vis_cursors = [0usize; MAX_DEBRIS_BUCKETS_3D];
        let mut shd_cursors = [0usize; MAX_DEBRIS_BUCKETS_3D];
        for i in 0..MAX_DEBRIS_BUCKETS_3D {
            self.buckets[i].visible_offset = vis_total;
            self.buckets[i].visible_count = vis_counts[i];
            vis_cursors[i] = usize::try_from(vis_total).unwrap_or(0);
            vis_total = vis_total.saturating_add(vis_counts[i]);

            self.buckets[i].shadow_offset = shd_total;
            self.buckets[i].shadow_count = shd_counts[i];
            shd_cursors[i] = usize::try_from(shd_total).unwrap_or(0);
            shd_total = shd_total.saturating_add(shd_counts[i]);
        }

        let vis_total_usize = usize::try_from(vis_total).unwrap_or(0);
        let shd_total_usize = usize::try_from(shd_total).unwrap_or(0);
        self.visible_instances
            .resize(vis_total_usize, InstanceGpu3d::default());
        self.shadow_instances
            .resize(shd_total_usize, InstanceGpu3d::default());

        // Pass 2: scatter camera-relative f64 quaternion matrices straight into bucket slices!
        let clean_s = |v: f32| {
            if v.is_finite() {
                v.clamp(0.01, 1.0e4)
            } else {
                1.0
            }
        };
        let clean_quat = |raw: [f32; 4]| -> Quat {
            if !raw.iter().all(|v| v.is_finite()) {
                return Quat::IDENTITY;
            }
            let max_abs = f64::from(raw[0])
                .abs()
                .max(f64::from(raw[1]).abs())
                .max(f64::from(raw[2]).abs())
                .max(f64::from(raw[3]).abs());
            if max_abs <= 0.0 {
                return Quat::IDENTITY;
            }
            let inv_max = 1.0 / max_abs;
            let sx = f64::from(raw[0]) * inv_max;
            let sy = f64::from(raw[1]) * inv_max;
            let sz = f64::from(raw[2]) * inv_max;
            let sw = f64::from(raw[3]) * inv_max;
            let len = (sx * sx + sy * sy + sz * sz + sw * sw).sqrt();
            if len.is_finite() && len > 1e-12 {
                #[allow(clippy::cast_possible_truncation)]
                Quat::from_xyzw(
                    (sx / len) as f32,
                    (sy / len) as f32,
                    (sz / len) as f32,
                    (sw / len) as f32,
                )
            } else {
                Quat::IDENTITY
            }
        };
        for (admitted_idx, meta) in self.accepted.iter().enumerate() {
            let b_idx = usize::from(meta.bucket_idx);
            let chunk = &chunks[usize::try_from(meta.input_idx).unwrap_or(0)];
            let rel = camera.relative_position(chunk.position_world);
            let q_norm = clean_quat(chunk.rotation_quat);
            let s = Vec3::new(
                clean_s(chunk.scale[0]),
                clean_s(chunk.scale[1]),
                clean_s(chunk.scale[2]),
            );
            let clean_tint = chunk.tint.map(|c| if c.is_finite() { c } else { 1.0 });
            let model = Mat4::from_scale_rotation_translation(s, q_norm, rel);
            let obj_slot = object_slot_base.saturating_add(u32::from(chunk.material_slot));
            let pick_batch_id =
                DEBRIS_PICK_BATCH_BASE_3D.saturating_add(u32::from(meta.bucket_idx));
            let pick_instance_id = u32::try_from(admitted_idx).unwrap_or(u32::MAX);
            let is_selected = selection.is_some_and(|sel| sel.is_piece_key_selected(meta.key));
            let rec = InstanceGpu3d::batched_with_pick_id_and_selection(
                obj_slot,
                pick_batch_id,
                pick_instance_id,
                model,
                clean_tint,
                is_selected,
            );
            let vc = vis_cursors[b_idx];
            if vc < self.visible_instances.len() {
                self.visible_instances[vc] = rec;
                vis_cursors[b_idx] = vc + 1;
            }
            if meta.casts_shadow {
                let sc = shd_cursors[b_idx];
                if sc < self.shadow_instances.len() {
                    self.shadow_instances[sc] = rec;
                    shd_cursors[b_idx] = sc + 1;
                }
            }
        }

        if self.visible_instances.capacity() > vis_cap_before
            || self.shadow_instances.capacity() > shd_cap_before
            || self.accepted.capacity() > acc_cap_before
            || self.candidates.capacity() > cand_cap_before
        {
            self.steady_state_reallocations = self.steady_state_reallocations.saturating_add(1);
        }

        report.planned_forward_draws = u32::try_from(fwd_draws).unwrap_or(0);
        report.planned_shadow_draws =
            u32::try_from(shd_buckets.saturating_mul(casc_usize)).unwrap_or(0);
        report.steady_state_reallocations = self.steady_state_reallocations;
        report
    }
}

/// Generates a beveled, faceted 3D fractured masonry/concrete chunk mesh (`LOD0`) with outward
/// CCW winding and orthonormal tangent vectors.
#[must_use]
pub fn generate_fractured_chunk_lod0(half_extents: [f32; 3]) -> MeshData3d {
    // 14-vertex beveled octahedron-box hybrid (24 crisp faceted triangles -> authentic rubble silhouette)
    let clean_ext = |v: f32| {
        if v.is_finite() {
            v.clamp(0.05, 1.0e4)
        } else {
            0.5
        }
    };
    let hx = clean_ext(half_extents[0]);
    let hy = clean_ext(half_extents[1]);
    let hz = clean_ext(half_extents[2]);
    let c = 0.72;
    let pts: [[f32; 3]; 14] = [
        [0.0, hy, 0.0],              // 0 top apex
        [0.0, -hy, 0.0],             // 1 bottom apex
        [-hx * c, hy * c, hz * c],   // 2 upper front-left
        [hx * c, hy * c, hz * c],    // 3 upper front-right
        [hx * c, hy * c, -hz * c],   // 4 upper back-right
        [-hx * c, hy * c, -hz * c],  // 5 upper back-left
        [-hx, 0.0, 0.0],             // 6 mid left
        [hx, 0.0, 0.0],              // 7 mid right
        [0.0, 0.0, hz],              // 8 mid front
        [0.0, 0.0, -hz],             // 9 mid back
        [-hx * c, -hy * c, hz * c],  // 10 lower front-left
        [hx * c, -hy * c, hz * c],   // 11 lower front-right
        [hx * c, -hy * c, -hz * c],  // 12 lower back-right
        [-hx * c, -hy * c, -hz * c], // 13 lower back-left
    ];
    let tris: [[usize; 3]; 24] = [
        // Top cap
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 5],
        [0, 5, 2],
        // Upper equatorial bevels
        [2, 8, 3],
        [3, 7, 4],
        [4, 9, 5],
        [5, 6, 2],
        // Side diamonds
        [2, 6, 10],
        [2, 10, 8],
        [3, 8, 11],
        [3, 11, 7],
        [4, 7, 12],
        [4, 12, 9],
        [5, 9, 13],
        [5, 13, 6],
        // Lower equatorial bevels
        [8, 10, 11],
        [7, 11, 12],
        [9, 12, 13],
        [6, 13, 10],
        // Bottom cap
        [1, 11, 10],
        [1, 12, 11],
        [1, 13, 12],
        [1, 10, 13],
    ];
    let mut vertices = Vec::with_capacity(tris.len() * 3);
    let mut indices = Vec::with_capacity(tris.len() * 3);
    for [i0, i1, i2] in tris {
        let p0 = Vec3::from_array(pts[i0]);
        let p1 = Vec3::from_array(pts[i1]);
        let p2 = Vec3::from_array(pts[i2]);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        let n = if n.length_squared() < 1e-6 {
            Vec3::Y
        } else {
            n
        };
        let ref_up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let t = n.cross(ref_up).normalize_or_zero();
        let base = u32::try_from(vertices.len()).unwrap_or(0);
        for (p, uv) in [(p0, [0.0, 0.0]), (p1, [1.0, 0.0]), (p2, [0.5, 1.0])] {
            vertices.push(Vertex3d {
                position: p.to_array(),
                normal: n.to_array(),
                uv,
                tangent: [t.x, t.y, t.z, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    MeshData3d { vertices, indices }
}

/// Generates a compact low-poly chunk box (`LOD1`, 12 triangles) for distant debris & cosmetic shards.
#[must_use]
pub fn generate_fractured_chunk_lod1(half_extents: [f32; 3]) -> MeshData3d {
    let clean_ext = |v: f32| {
        if v.is_finite() {
            v.clamp(0.05, 1.0e4)
        } else {
            0.5
        }
    };
    generate_box([
        clean_ext(half_extents[0]),
        clean_ext(half_extents[1]),
        clean_ext(half_extents[2]),
    ])
}

/// Deterministic seeded generator producing synthetic tumbling structural pieces, settled rubble,
/// and cosmetic shards for an active building-collapse proof (ZERO physics solver dependency!).
///
/// Shifts all positions cleanly in `f64` by `world_offset` so `+100 km` invariance is exact.
#[must_use]
pub fn generate_reference_collapse_chunks(
    seed: u64,
    tick: u64,
    structural_count: u32,
    rubble_count: u32,
    cosmetic_count: u32,
    world_offset: [f64; 3],
) -> Vec<DebrisChunkInput3d> {
    let total = usize::try_from(
        structural_count
            .saturating_add(rubble_count)
            .saturating_add(cosmetic_count),
    )
    .unwrap_or(0);
    let mut out = Vec::with_capacity(total);
    let mut rng = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u64 = || -> u64 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut next_f32 = |lo: f32, hi: f32| -> f32 {
        let u = (next_u64() >> 40) as u32;
        #[allow(clippy::cast_precision_loss)]
        let t = (u as f32) / 16_777_215.0;
        lo + (hi - lo) * t
    };

    #[allow(clippy::cast_precision_loss)]
    let t_sec = (tick as f32) * (1.0 / 60.0);
    // Split authoritative pieces across two distinct 64-bit structure IDs (matching the Phase 1
    // house + tower proof shape, > u32::MAX so a packed u64 ID could never hold both cleanly).
    const HOUSE_STRUCTURE_ID: u64 = 0x0001_0000_0000_0001;
    const TOWER_STRUCTURE_ID: u64 = 0x0002_0000_0000_0002;
    let struct_split = structural_count / 2;
    let rubble_split = rubble_count / 2;

    // 1. Structural pieces: large tumbling masonry slabs, beams & corner blocks collapsing mid-air!
    for i in 0..structural_count {
        let structure_id = if i < struct_split {
            HOUSE_STRUCTURE_ID
        } else {
            TOWER_STRUCTURE_ID
        };
        let piece_id = if i < struct_split {
            i
        } else {
            i - struct_split
        };
        let mat_slot = u16::try_from(i % 4).unwrap_or(0);
        let base_x = next_f32(-6.5, 6.5);
        let base_y = next_f32(1.2, 7.8);
        let base_z = next_f32(-5.0, 3.0);
        let vx = next_f32(-2.2, 2.2);
        let vy0 = next_f32(-0.5, 2.5);
        let vz = next_f32(-1.8, 1.8);
        let y_fall = (base_y + vy0 * t_sec - 4.9 * t_sec * t_sec).max(0.35);
        let x_now = base_x + vx * t_sec.min(1.4);
        let z_now = base_z + vz * t_sec.min(1.4);
        let spin_x = next_f32(-3.0, 3.0) * t_sec + next_f32(0.0, std::f32::consts::TAU);
        let spin_y = next_f32(-3.0, 3.0) * t_sec + next_f32(0.0, std::f32::consts::TAU);
        let spin_z = next_f32(-3.0, 3.0) * t_sec;
        let q = Quat::from_euler(glam::EulerRot::YXZ, spin_y, spin_x, spin_z);
        let sx = next_f32(0.32, 0.72);
        let sy = next_f32(0.24, 0.56);
        let sz = next_f32(0.28, 0.65);
        let soot = next_f32(0.76, 1.0);
        out.push(DebrisChunkInput3d {
            key: Some(PieceKey::new(structure_id, piece_id)),
            class: DebrisClass3d::StructuralPiece,
            material_slot: mat_slot,
            position_world: [
                world_offset[0] + f64::from(x_now),
                world_offset[1] + f64::from(y_fall),
                world_offset[2] + f64::from(z_now),
            ],
            rotation_quat: q.to_array(),
            scale: [sx, sy, sz],
            tint: [soot, soot * 0.98, soot * 0.95],
            bounding_radius_local: 1.0,
        });
    }

    // 2. Settled rubble: resting debris mound spread from foreground (LOD0) to far street (LOD1)!
    for i in 0..rubble_count {
        let structure_id = if i < rubble_split {
            HOUSE_STRUCTURE_ID
        } else {
            TOWER_STRUCTURE_ID
        };
        let piece_id = structural_count.saturating_add(if i < rubble_split {
            i
        } else {
            i - rubble_split
        });
        let mat_slot = u16::try_from(i % 4).unwrap_or(0);
        let far_band = (i % 3) == 2;
        let x = next_f32(-9.0, 9.0);
        let z = if far_band {
            next_f32(-22.0, -10.5)
        } else {
            next_f32(-6.5, 3.5)
        };
        let mound = (1.0 - (x * x + z * z).sqrt() / 12.0).max(0.0) * 1.1;
        let y = 0.16 + mound + next_f32(0.0, 0.25);
        let q = Quat::from_euler(
            glam::EulerRot::YXZ,
            next_f32(0.0, std::f32::consts::TAU),
            next_f32(-0.4, 0.4),
            next_f32(-0.4, 0.4),
        );
        let s = next_f32(0.20, 0.46);
        let dust = next_f32(0.68, 0.95);
        out.push(DebrisChunkInput3d {
            key: Some(PieceKey::new(structure_id, piece_id)),
            class: DebrisClass3d::SettledRubble,
            material_slot: mat_slot,
            position_world: [
                world_offset[0] + f64::from(x),
                world_offset[1] + f64::from(y),
                world_offset[2] + f64::from(z),
            ],
            rotation_quat: q.to_array(),
            scale: [s * 1.15, s * 0.72, s],
            tint: [dust, dust * 0.96, dust * 0.92],
            bounding_radius_local: 1.0,
        });
    }

    // 3. Cosmetic shards: small fast-flying splinters, chips & glass shards scattered outward!
    // Cosmetic shards carry `key: None` (seeded locally from journal events, never saved or sent).
    for i in 0..cosmetic_count {
        let mat_slot = u16::try_from(i % 4).unwrap_or(0);
        let x = next_f32(-8.5, 8.5) + next_f32(-2.0, 2.0) * t_sec.min(1.5);
        let y = (next_f32(0.5, 6.5) + next_f32(0.0, 3.5) * t_sec - 4.9 * t_sec * t_sec).max(0.08);
        let z = next_f32(-14.0, 4.5);
        let q = Quat::from_euler(
            glam::EulerRot::YXZ,
            next_f32(0.0, std::f32::consts::TAU) + t_sec * 5.0,
            next_f32(0.0, std::f32::consts::TAU) + t_sec * 4.0,
            next_f32(0.0, std::f32::consts::TAU),
        );
        let s = next_f32(0.07, 0.16);
        out.push(DebrisChunkInput3d {
            key: None,
            class: DebrisClass3d::CosmeticShard,
            material_slot: mat_slot,
            position_world: [
                world_offset[0] + f64::from(x),
                world_offset[1] + f64::from(y),
                world_offset[2] + f64::from(z),
            ],
            rotation_quat: q.to_array(),
            scale: [s * 1.6, s * 0.5, s * 0.8],
            tint: [1.0, 0.96, 0.90],
            bounding_radius_local: 1.0,
        });
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debris_pool_zero_steady_state_allocations_cosmetic_first_shedding_and_100km_identity() {
        let mut pool = DebrisBatchPool3d::with_capacity(1_024);
        let cam_origin = Camera3d {
            position_world: [0.0, 5.2, 14.0],
            target_world: [0.0, 2.0, -2.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 48.0_f32.to_radians(),
            near: 0.1,
            far: 80.0,
        };
        let vp_origin = cam_origin.view_proj_camera_relative(16.0 / 9.0);
        let frustum = FrustumPlanes3d::from_view_proj(vp_origin);
        let budget_webgpu = DebrisBudget3d::desktop_webgpu();
        let budget_webgl2 = DebrisBudget3d::webgl2_compat();

        // 1. Disabled budget produces zero work and zero draws.
        let sample_chunks = generate_reference_collapse_chunks(42, 18, 256, 256, 512, [0.0; 3]);
        let off_report = pool.prepare_frame(
            &cam_origin,
            &frustum,
            4,
            &sample_chunks,
            &DebrisBudget3d::default(),
            4,
        );
        assert_eq!(off_report.planned_forward_draws, 0);
        assert_eq!(off_report.planned_shadow_draws, 0);
        assert!(pool.visible_instances().is_empty());

        // 2. 60 steady-state collapse ticks must produce ZERO steady-state reallocations and stay well under plan draw caps!
        let mut last_report = DebrisPrepareReport3d::default();
        for tick in 0..60u64 {
            let chunks = generate_reference_collapse_chunks(7, tick, 256, 256, 512, [0.0; 3]);
            last_report = pool.prepare_frame(&cam_origin, &frustum, 4, &chunks, &budget_webgpu, 4);
            assert_eq!(
                last_report.steady_state_reallocations, 0,
                "tick {tick} triggered unexpected steady-state heap reallocation"
            );
            assert!(
                last_report.planned_forward_draws + last_report.planned_shadow_draws < 50,
                "WebGPU reference collapse must stay under 50 draws (got {})",
                last_report.planned_forward_draws + last_report.planned_shadow_draws
            );
        }
        assert!(last_report.structural_drawn > 200);
        assert!(last_report.rubble_drawn > 180);
        assert!(last_report.cosmetic_drawn > 200);
        assert!(last_report.lod0_drawn > 0 && last_report.lod1_drawn > 0);

        // 3. WebGL2 fallback budget strictly stays < 30 draws and sheds cosmetic shards FIRST while keeping structural pieces!
        let gl_report =
            pool.prepare_frame(&cam_origin, &frustum, 4, &sample_chunks, &budget_webgl2, 4);
        assert!(
            gl_report.planned_forward_draws + gl_report.planned_shadow_draws < 30,
            "WebGL2 reference collapse must stay strictly under 30 draws (got {})",
            gl_report.planned_forward_draws + gl_report.planned_shadow_draws
        );
        assert!(
            gl_report.cosmetic_dropped > 0,
            "WebGL2 tighter cosmetic budget must shed excess cosmetic shards first"
        );
        assert!(
            gl_report.structural_drawn >= 200,
            "structural pieces must be preserved ahead of cosmetic shards ({})",
            gl_report.structural_drawn
        );

        // 4. +100 km camera-relative f64 bit-identity on packed GPU InstanceGpu3d bytes!
        let far_off = [100_000.0, -5_000.0, 100_000.0];
        let mut cam_far = cam_origin;
        cam_far.position_world = [
            cam_origin.position_world[0] + far_off[0],
            cam_origin.position_world[1] + far_off[1],
            cam_origin.position_world[2] + far_off[2],
        ];
        cam_far.target_world = [
            cam_origin.target_world[0] + far_off[0],
            cam_origin.target_world[1] + far_off[1],
            cam_origin.target_world[2] + far_off[2],
        ];
        let chunks_far = generate_reference_collapse_chunks(42, 18, 256, 256, 512, far_off);
        let mut pool_a = DebrisBatchPool3d::with_capacity(1_024);
        let mut pool_b = DebrisBatchPool3d::with_capacity(1_024);
        pool_a.prepare_frame(&cam_origin, &frustum, 4, &sample_chunks, &budget_webgpu, 4);
        let frustum_far =
            FrustumPlanes3d::from_view_proj(cam_far.view_proj_camera_relative(16.0 / 9.0));
        pool_b.prepare_frame(&cam_far, &frustum_far, 4, &chunks_far, &budget_webgpu, 4);
        assert_eq!(
            bytemuck::cast_slice::<InstanceGpu3d, u8>(pool_a.visible_instances()),
            bytemuck::cast_slice::<InstanceGpu3d, u8>(pool_b.visible_instances()),
            "debris GPU instance stream must be 100% bit-identical at +100 km"
        );
    }

    fn test_camera_and_frustum() -> (Camera3d, FrustumPlanes3d) {
        let cam = Camera3d {
            position_world: [0.0, 5.2, 14.0],
            target_world: [0.0, 2.0, -2.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 48.0_f32.to_radians(),
            near: 0.1,
            far: 80.0,
        };
        let frustum = FrustumPlanes3d::from_view_proj(cam.view_proj_camera_relative(16.0 / 9.0));
        (cam, frustum)
    }

    fn make_chunk(
        key: Option<PieceKey>,
        class: DebrisClass3d,
        material_slot: u16,
        pos: [f64; 3],
    ) -> DebrisChunkInput3d {
        DebrisChunkInput3d {
            key,
            class,
            material_slot,
            position_world: pos,
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [0.4, 0.4, 0.4],
            tint: [1.0, 0.95, 0.9],
            bounding_radius_local: 1.0,
        }
    }

    #[test]
    fn piece_key_json_wire_format_and_96bit_distinctness_match_engine_destruction_contract() {
        // 1. Exact JSON wire compatibility with `engine_destruction::PieceKey`:
        //    `{"structure": u64, "piece": u32}` across full 64-bit + 32-bit boundaries.
        let max_key = PieceKey::new(u64::MAX - 5, u32::MAX - 3);
        let json_str = serde_json::to_string(&max_key).expect("PieceKey serialize");
        assert_eq!(
            json_str,
            format!(
                "{{\"structure\":{},\"piece\":{}}}",
                u64::MAX - 5,
                u32::MAX - 3
            )
        );
        let decoded: PieceKey = serde_json::from_str(&json_str).expect("PieceKey deserialize");
        assert_eq!(decoded, max_key);

        // 2. Four keys chosen so ANY single-`u64` packing scheme (low-32 shift, high-32 mask, XOR,
        //    or ignoring `piece`) collides on at least one pair, while 96-bit `PieceKey` keeps all
        //    four distinct and catches only true `(structure, piece)` duplicates.
        let k0 = PieceKey::new(0x0000_0001_0000_0007, 0xDEAD_BEEF);
        let k1 = PieceKey::new(0x0000_0002_0000_0007, 0xDEAD_BEEF); // same low-32 structure + piece
        let k2 = PieceKey::new(0xCAFE_BABE_0000_0001, 0x8000_0001);
        let k3 = PieceKey::new(0xCAFE_BABE_0000_0002, 0x8000_0001); // same high-32 structure + piece
        let k4 = PieceKey::new(0xCAFE_BABE_0000_0002, 0x8000_0002); // same 64-bit structure, next piece

        let chunks = vec![
            make_chunk(
                Some(k0),
                DebrisClass3d::StructuralPiece,
                0,
                [-2.0, 2.0, -2.0],
            ),
            make_chunk(
                Some(k1),
                DebrisClass3d::StructuralPiece,
                0,
                [-1.0, 2.0, -2.0],
            ),
            make_chunk(
                Some(k2),
                DebrisClass3d::StructuralPiece,
                1,
                [0.0, 2.0, -2.0],
            ),
            make_chunk(
                Some(k3),
                DebrisClass3d::StructuralPiece,
                1,
                [1.0, 2.0, -2.0],
            ),
            make_chunk(
                Some(k4),
                DebrisClass3d::StructuralPiece,
                2,
                [2.0, 2.0, -2.0],
            ),
            // True duplicate within StructuralPiece -> must be rejected.
            make_chunk(
                Some(k2),
                DebrisClass3d::StructuralPiece,
                1,
                [0.5, 2.5, -2.0],
            ),
            // Cross-class duplicate in SettledRubble -> must also be rejected.
            make_chunk(Some(k1), DebrisClass3d::SettledRubble, 0, [-1.0, 0.4, -2.0]),
            // Distinct rubble key -> must be admitted.
            make_chunk(
                Some(PieceKey::new(0xCAFE_BABE_0000_0002, 0xFFFF_FFFF)),
                DebrisClass3d::SettledRubble,
                3,
                [1.5, 0.4, -2.0],
            ),
        ];

        let (cam, frustum) = test_camera_and_frustum();
        let mut pool = DebrisBatchPool3d::with_capacity(64);
        let rep = pool.prepare_frame(
            &cam,
            &frustum,
            4,
            &chunks,
            &DebrisBudget3d::desktop_webgpu(),
            1,
        );
        assert_eq!(rep.invalid_key_rejected, 0);
        assert_eq!(rep.duplicate_key_rejected, 2);
        assert_eq!(rep.structural_drawn, 5);
        assert_eq!(rep.rubble_drawn, 1);
        assert_eq!(pool.accepted_count(), 6);
        assert_eq!(pool.accepted_piece_key(0), Some(k0));
        assert_eq!(pool.accepted_piece_key(1), Some(k1));
        assert_eq!(pool.accepted_piece_key(2), Some(k2));
        assert_eq!(pool.accepted_piece_key(3), Some(k3));
        assert_eq!(pool.accepted_piece_key(4), Some(k4));
        assert_eq!(
            pool.accepted_piece_key(5),
            Some(PieceKey::new(0xCAFE_BABE_0000_0002, 0xFFFF_FFFF))
        );
        assert_eq!(rep.steady_state_reallocations, 0);
    }

    #[test]
    fn piece_key_class_contract_rejects_missing_authoritative_keys_and_keyed_cosmetic_shards() {
        let (cam, frustum) = test_camera_and_frustum();
        let mut pool = DebrisBatchPool3d::with_capacity(64);
        let chunks = vec![
            // Invalid: StructuralPiece without PieceKey
            make_chunk(None, DebrisClass3d::StructuralPiece, 0, [-1.0, 2.0, -2.0]),
            // Invalid: SettledRubble without PieceKey
            make_chunk(None, DebrisClass3d::SettledRubble, 1, [0.0, 0.4, -2.0]),
            // Invalid: CosmeticShard carrying a PieceKey
            make_chunk(
                Some(PieceKey::new(9, 1)),
                DebrisClass3d::CosmeticShard,
                2,
                [1.0, 1.5, -2.0],
            ),
            // Valid structural, rubble, and cosmetic entries
            make_chunk(
                Some(PieceKey::new(0x1_0000_0001, 7)),
                DebrisClass3d::StructuralPiece,
                0,
                [-0.5, 2.0, -2.0],
            ),
            make_chunk(
                Some(PieceKey::new(0x1_0000_0001, 8)),
                DebrisClass3d::SettledRubble,
                1,
                [0.5, 0.4, -2.0],
            ),
            make_chunk(None, DebrisClass3d::CosmeticShard, 2, [0.0, 1.2, -2.0]),
        ];

        let rep = pool.prepare_frame(
            &cam,
            &frustum,
            4,
            &chunks,
            &DebrisBudget3d::desktop_webgpu(),
            1,
        );
        assert_eq!(rep.invalid_key_rejected, 3);
        assert_eq!(rep.duplicate_key_rejected, 0);
        assert_eq!(rep.structural_drawn, 1);
        assert_eq!(rep.rubble_drawn, 1);
        assert_eq!(rep.cosmetic_drawn, 1);
        assert_eq!(
            pool.accepted_piece_key(0),
            Some(PieceKey::new(0x1_0000_0001, 7))
        );
        assert_eq!(
            pool.accepted_piece_key(1),
            Some(PieceKey::new(0x1_0000_0001, 8))
        );
        assert_eq!(pool.accepted_piece_key(2), None);
        assert_eq!(rep.steady_state_reallocations, 0);
    }

    #[test]
    fn piece_key_orders_multi_structure_submissions_and_sheds_deterministically_with_zero_allocs() {
        let (cam, frustum) = test_camera_and_frustum();
        let baseline = generate_reference_collapse_chunks(17, 12, 64, 64, 32, [0.0; 3]);

        // Reverse all authoritative chunks (simulating arbitrary multi-structure hash-map order)
        // while keeping local seed-ordered cosmetic shards at the tail.
        let mut reversed_auth: Vec<DebrisChunkInput3d> = baseline
            .iter()
            .copied()
            .filter(|c| c.class != DebrisClass3d::CosmeticShard)
            .collect();
        reversed_auth.reverse();
        let cosmetics: Vec<DebrisChunkInput3d> = baseline
            .iter()
            .copied()
            .filter(|c| c.class == DebrisClass3d::CosmeticShard)
            .collect();
        let mut permuted = reversed_auth;
        permuted.extend_from_slice(&cosmetics);

        // Interleave structural and rubble across structures out-of-order.
        let mut interleaved = Vec::with_capacity(baseline.len());
        for step in [3usize, 1, 2, 0] {
            for (idx, chunk) in baseline.iter().enumerate() {
                if chunk.class != DebrisClass3d::CosmeticShard && (idx % 4) == step {
                    interleaved.push(*chunk);
                }
            }
        }
        interleaved.extend_from_slice(&cosmetics);

        let mut tight_budget = DebrisBudget3d::webgl2_compat();
        tight_budget.max_structural_chunks = 24;
        tight_budget.max_rubble_chunks = 20;
        tight_budget.max_cosmetic_chunks = 16;

        let mut pool_orig = DebrisBatchPool3d::with_capacity(256);
        let mut pool_rev = DebrisBatchPool3d::with_capacity(256);
        let mut pool_int = DebrisBatchPool3d::with_capacity(256);

        // Warm once, then run steady-state check on all three permutations across both full and tight budgets.
        for budget in [DebrisBudget3d::desktop_webgpu(), tight_budget] {
            let r_orig = pool_orig.prepare_frame(&cam, &frustum, 4, &baseline, &budget, 2);
            let r_rev = pool_rev.prepare_frame(&cam, &frustum, 4, &permuted, &budget, 2);
            let r_int = pool_int.prepare_frame(&cam, &frustum, 4, &interleaved, &budget, 2);

            assert_eq!(r_orig, r_rev);
            assert_eq!(r_orig, r_int);
            assert_eq!(r_orig.steady_state_reallocations, 0);
            assert_eq!(r_rev.steady_state_reallocations, 0);
            assert_eq!(r_int.steady_state_reallocations, 0);
            assert_eq!(
                bytemuck::cast_slice::<InstanceGpu3d, u8>(pool_orig.visible_instances()),
                bytemuck::cast_slice::<InstanceGpu3d, u8>(pool_rev.visible_instances()),
                "visible GPU instance bytes must be 100% independent of authoritative submission order"
            );
            assert_eq!(
                bytemuck::cast_slice::<InstanceGpu3d, u8>(pool_orig.visible_instances()),
                bytemuck::cast_slice::<InstanceGpu3d, u8>(pool_int.visible_instances()),
                "interleaved multi-structure chunks must produce identical visible GPU instance bytes"
            );
            assert_eq!(
                bytemuck::cast_slice::<InstanceGpu3d, u8>(pool_orig.shadow_instances()),
                bytemuck::cast_slice::<InstanceGpu3d, u8>(pool_rev.shadow_instances()),
                "shadow GPU instance bytes must be 100% independent of authoritative submission order"
            );
        }
    }

    #[test]
    fn chunk3_cues_gone_omission_and_preset_budgets_match_origin_main_contract() {
        assert!(!DebrisBudget3d::default().enabled);

        // Exact Preset::budgets_3d caps across normal and weak/WebGL2 tiers.
        assert_eq!(
            DestructionPreset3d::Cosmetic.active_bodies_3d(false),
            Some(0)
        );
        assert_eq!(
            DestructionPreset3d::Cosmetic.active_bodies_3d(true),
            Some(0)
        );
        assert_eq!(
            DestructionPreset3d::Cover.active_bodies_3d(false),
            Some(128)
        );
        assert_eq!(DestructionPreset3d::Cover.active_bodies_3d(true), Some(64));
        assert_eq!(
            DestructionPreset3d::Structural.active_bodies_3d(false),
            Some(512)
        );
        assert_eq!(
            DestructionPreset3d::Structural.active_bodies_3d(true),
            Some(256)
        );
        assert_eq!(
            DestructionPreset3d::FullCollapse.active_bodies_3d(false),
            Some(1_024)
        );
        assert_eq!(
            DestructionPreset3d::FullCollapse.active_bodies_3d(true),
            Some(512)
        );
        assert_eq!(
            DestructionPreset3d::MultiplayerSafe.active_bodies_3d(false),
            Some(64)
        );
        assert_eq!(
            DestructionPreset3d::MultiplayerSafe.active_bodies_3d(true),
            Some(32)
        );
        assert_eq!(DestructionPreset3d::Custom.active_bodies_3d(false), None);

        let cosmetic_b = DebrisBudget3d::for_preset_3d(DestructionPreset3d::Cosmetic, false);
        assert!(cosmetic_b.enabled);
        assert_eq!(cosmetic_b.max_structural_chunks, 0);
        assert_eq!(cosmetic_b.max_rubble_chunks, 0);
        assert!(cosmetic_b.max_cosmetic_chunks > 0);

        let mp_weak = DebrisBudget3d::for_preset_3d(DestructionPreset3d::MultiplayerSafe, true);
        assert_eq!(mp_weak.max_structural_chunks, 32);
        assert_eq!(mp_weak.max_rubble_chunks, 32);
        assert_eq!(mp_weak.max_total_draws, 24);

        let full_desk = DebrisBudget3d::for_preset_3d(DestructionPreset3d::FullCollapse, false);
        assert_eq!(full_desk.max_structural_chunks, 1_024);
        assert_eq!(full_desk.max_rubble_chunks, 1_024);
        assert_eq!(full_desk.max_total_draws, 48);

        // Stress tint & debug colours match engine_destruction_2d::DrawBody::colour ramps and guard NaN.
        assert_eq!(stress_tint_rgba8(f32::NAN), [255, 255, 255, 255]);
        assert_eq!(stress_tint_rgba8(0.5), [255, 255, 255, 255]);
        assert_eq!(stress_tint_rgba8(0.75), [255, 172, 172, 255]);
        assert_eq!(stress_tint_rgba8(1.0), [255, 89, 89, 255]);
        assert_eq!(stress_tint_linear_rgb(0.4), [1.0, 1.0, 1.0]);
        let peak_lin = stress_tint_linear_rgb(1.0);
        assert!((peak_lin[0] - 1.0).abs() < 1e-6);
        assert!(peak_lin[1] < 0.12 && peak_lin[1] > 0.08);
        assert_eq!(peak_lin[1], peak_lin[2]);
        assert_eq!(
            debug_piece_colour_rgba8(PieceState3d::Intact, 0.0),
            [168, 168, 160, 255]
        );
        assert_eq!(
            debug_piece_colour_rgba8(PieceState3d::Intact, 1.0),
            [230, 60, 40, 255]
        );
        assert_eq!(
            debug_piece_colour_rgba8(PieceState3d::Rubble, 1.0),
            [130, 96, 64, 255]
        );
        assert_eq!(PieceState3d::Gone.debug_colour_rgba8(), [130, 96, 64, 255]);
        for p in DestructionPreset3d::ALL {
            let val = serde_json::to_value(p).unwrap();
            assert_eq!(val, p.as_str());
            let rt: DestructionPreset3d = serde_json::from_value(val).unwrap();
            assert_eq!(rt, p);
        }
        assert_eq!(DestructionPreset3d::Cosmetic.blast_push(), None);
        assert_eq!(
            DestructionPreset3d::Structural.blast_push(),
            Some(DEFAULT_BLAST_PUSH_3D)
        );
        assert_eq!(
            DEFAULT_BLAST_PUSH_3D.speed_mps(1.0e30, 0.0, 45.0),
            f64::from(MAX_BLAST_SPEED_MPS_3D)
        );
        assert_eq!(DEFAULT_BLAST_PUSH_3D.speed_mps(60_000.0, 3.0, 45.0), 0.0);
        assert_eq!(DEFAULT_BLAST_PUSH_3D.speed_mps(f64::NAN, 0.0, 45.0), 0.0);

        // Gone pieces are omitted; Intact pieces receive drawn-only 0.15 m sag & red tint only when apply_cues=true.
        let key = PieceKey::new(0x0001_0000_0000_0042, 7);
        let gone = Chunk3Input3d {
            key,
            state: PieceState3d::Gone,
            position_world: [10.0, 4.0, -2.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            half_m: [0.4, 0.25, 0.3],
        };
        assert!(
            gone.to_unit_half_extent_debris_chunk(0, 1.0, 1.0, true)
                .is_none()
        );

        let intact = Chunk3Input3d {
            state: PieceState3d::Intact,
            ..gone
        };
        let game_chunk = intact
            .to_unit_half_extent_debris_chunk(1, 1.0, 1.0, false)
            .expect("intact chunk emitted");
        assert_eq!(game_chunk.key, Some(key));
        assert_eq!(game_chunk.class, DebrisClass3d::StructuralPiece);
        assert_eq!(game_chunk.position_world, [10.0, 4.0, -2.0]);
        assert_eq!(game_chunk.tint, [1.0, 1.0, 1.0]);

        let cue_chunk = intact
            .to_unit_half_extent_debris_chunk(1, 1.0, 1.0, true)
            .expect("intact chunk with cues emitted");
        assert!((cue_chunk.position_world[1] - (4.0 - SAG_DRAW_M_3D)).abs() < 1e-12);
        assert_eq!(cue_chunk.tint, peak_lin);

        // Falling & Rubble never receive Intact sag/stress tint even when apply_cues=true.
        let rubble = Chunk3Input3d {
            state: PieceState3d::Rubble,
            ..gone
        };
        let rubble_chunk = rubble
            .to_debris_chunk(2, 0.5, 1.0, 1.0, true)
            .expect("rubble chunk emitted");
        assert_eq!(rubble_chunk.class, DebrisClass3d::SettledRubble);
        assert_eq!(rubble_chunk.position_world, [10.0, 4.0, -2.0]);
        assert_eq!(rubble_chunk.tint, [1.0, 1.0, 1.0]);
        assert_eq!(rubble_chunk.scale, [0.8, 0.5, 0.6]);
    }
}
