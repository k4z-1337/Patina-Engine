//! Optional local cosmetic destruction effects seeded from destruction journal events.
//!
//! `docs/destruction.md` on `origin/main` says cosmetic debris is not replicated: the journal
//! event's seed is enough, and cosmetic shards have no stable piece ID and are never saved or
//! sent. This module turns those events into render-only effects for the existing passes:
//!
//! - **Shards** become [`DebrisChunkInput3d`] with `class: CosmeticShard` and `key: None`, so
//!   [`crate::DebrisBatchPool3d`] sheds them first under budget pressure.
//! - **Dust** becomes alpha [`Billboard3d`] soft disks; **sparks** become additive star billboards
//!   (metal hits and explosions).
//! - **Scorch** becomes one [`Decal3d::scorch`] per explosive hit, oriented to the hit surface.
//!
//! The event types mirror `engine_destruction::journal::{DamageKind, JournalEvent}` and
//! `engine_destruction::material::MaterialPreset` field for field (same serde names and
//! tags, `StructureId`/`PieceId`/`BondId` as their transparent `u64`/`u32`), without linking
//! `engine_destruction`.
//!
//! **Off by default, zero cost when unused:** [`CosmeticFxBudget3d::default`] is disabled, and a
//! disabled pool allocates nothing and ignores every event.
//!
//! **Deterministic across widths:** seeds hash fixed-width event fields; the simulation uses
//! fixed ticks and only `+ - * /` and `sqrt` on `f32` (no `sin`/`cos`), and positions are kept
//! as `f64` offsets from the structure origin, so [`CosmeticFxPool3d::state_digest_u64`] is the
//! same on 64-bit native and `wasm32` and does not depend on where the structure sits.

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::debris3d::{DebrisChunkInput3d, DebrisClass3d, MAX_DEBRIS_CHUNKS_3D};
use crate::decals::{Decal3d, DecalBatch3d, MAX_DECALS_3D};
use crate::particles3d::{
    Billboard3d, BillboardBatch3d, BillboardBlend3d, BillboardOrientation3d, BillboardShape3d,
    MAX_BILLBOARD_QUADS_3D,
};

/// Fixed simulation step for cosmetic effects (`1/60` s).
pub const COSMETIC_FX_TICK_SECONDS: f32 = 1.0 / 60.0;

/// What kind of damage an event applies (`engine_destruction::journal::DamageKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DamageKind3d {
    /// Sledgehammers and melee: focused impulse, local cracking.
    Melee,
    /// Chips and holes in light cover.
    Bullet,
    /// Pressure over an area.
    Explosive,
    /// Vehicles and heavy impacts.
    Impact,
    /// Falling debris feeding back into the graph.
    Debris,
    /// An extension damage type with a game-chosen number.
    Custom(u16),
}

impl DamageKind3d {
    /// Wire code matching `engine_destruction` (`1..=5`, custom kinds `0x8000 | (n & 0x7fff)`).
    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::Melee => 1,
            Self::Bullet => 2,
            Self::Explosive => 3,
            Self::Impact => 4,
            Self::Debris => 5,
            Self::Custom(n) => 0x8000 | (n & 0x7fff),
        }
    }

    /// Decodes a `PDJ1` wire damage code (`1..=5`, or `0x8000 | n` -> `Custom(n & 0x7fff)`).
    #[must_use]
    pub const fn from_code(code: u16) -> Option<Self> {
        Some(match code {
            1 => Self::Melee,
            2 => Self::Bullet,
            3 => Self::Explosive,
            4 => Self::Impact,
            5 => Self::Debris,
            n if (n & 0x8000) != 0 => Self::Custom(n & 0x7fff),
            _ => return None,
        })
    }
}

/// 4-byte magic prefix of `engine_destruction::encode_journal` (`b"PDJ1"`).
pub const FX_JOURNAL_MAGIC_3D: &[u8; 4] = b"PDJ1";
/// Binary format version of `engine_destruction::encode_journal` (`1`).
pub const FX_JOURNAL_FORMAT_VERSION_3D: u8 = 1;
/// Hard policy cap on events per `PDJ1` binary journal (`engine_destruction::MAX_EVENTS = 4096`).
pub const MAX_FX_JOURNAL_EVENTS_3D: u32 = 4096;
/// Hard policy cap on detached island piece IDs (`engine_destruction::MAX_PIECES = 65_536`).
pub const MAX_FX_JOURNAL_ISLAND_PIECES_3D: u32 = 65_536;

/// Structured actionable error returned by [`encode_fx_journal_pdj1`] and [`decode_fx_journal_pdj1`],
/// matching `engine_destruction::Issue` error codes and `AGENTS.md` Rule #9.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FxJournalWireError3d {
    /// Stable error code (`"destruction.encode_too_large"`, `"destruction.decode_header"`, etc.).
    pub code: &'static str,
    /// Structured field path where validation failed.
    pub path: String,
    /// Expected format/bound.
    pub expected: String,
    /// Actual encountered data.
    pub got: String,
    /// Actionable fix hint for agents.
    pub hint: &'static str,
}

impl std::fmt::Display for FxJournalWireError3d {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{}] {}: expected {}, got {} ({})",
            self.code, self.path, self.expected, self.got, self.hint
        )
    }
}

impl std::error::Error for FxJournalWireError3d {}

/// Encodes [`FxJournalEvent3d`] items into the exact cross-width little-endian `PDJ1` v1 binary
/// wire format produced by `engine_destruction::encode_journal`.
pub fn encode_fx_journal_pdj1(
    events: &[FxJournalEvent3d],
) -> Result<Vec<u8>, FxJournalWireError3d> {
    let count_u32 = u32::try_from(events.len())
        .ok()
        .filter(|&n| n <= MAX_FX_JOURNAL_EVENTS_3D)
        .ok_or_else(|| FxJournalWireError3d {
            code: "destruction.encode_too_large",
            path: "events".to_owned(),
            expected: format!("at most {MAX_FX_JOURNAL_EVENTS_3D}"),
            got: events.len().to_string(),
            hint: "Split the data across messages.",
        })?;
    let mut out = Vec::with_capacity(9 + events.len().saturating_mul(21));
    out.extend_from_slice(FX_JOURNAL_MAGIC_3D);
    out.push(FX_JOURNAL_FORMAT_VERSION_3D);
    out.extend_from_slice(&count_u32.to_le_bytes());
    for ev in events {
        match ev {
            FxJournalEvent3d::Damage {
                tick,
                structure,
                piece,
                kind,
                amount,
                position,
                direction,
                source,
            } => {
                out.push(1);
                out.extend_from_slice(&tick.to_le_bytes());
                out.extend_from_slice(&structure.to_le_bytes());
                out.extend_from_slice(&piece.to_le_bytes());
                out.extend_from_slice(&kind.code().to_le_bytes());
                out.extend_from_slice(&amount.to_bits().to_le_bytes());
                for v in position.iter().chain(direction.iter()) {
                    out.extend_from_slice(&v.to_bits().to_le_bytes());
                }
                out.extend_from_slice(&source.to_le_bytes());
            }
            FxJournalEvent3d::BondBroken {
                tick,
                structure,
                bond,
            } => {
                out.push(2);
                out.extend_from_slice(&tick.to_le_bytes());
                out.extend_from_slice(&structure.to_le_bytes());
                out.extend_from_slice(&bond.to_le_bytes());
            }
            FxJournalEvent3d::Detached {
                tick,
                structure,
                island,
            } => {
                let island_u32 = u32::try_from(island.len())
                    .ok()
                    .filter(|&n| n <= MAX_FX_JOURNAL_ISLAND_PIECES_3D)
                    .ok_or_else(|| FxJournalWireError3d {
                        code: "destruction.encode_too_large",
                        path: "island".to_owned(),
                        expected: format!("at most {MAX_FX_JOURNAL_ISLAND_PIECES_3D}"),
                        got: island.len().to_string(),
                        hint: "Split the data across messages.",
                    })?;
                out.push(3);
                out.extend_from_slice(&tick.to_le_bytes());
                out.extend_from_slice(&structure.to_le_bytes());
                out.extend_from_slice(&island_u32.to_le_bytes());
                for &p in island {
                    out.extend_from_slice(&p.to_le_bytes());
                }
            }
            FxJournalEvent3d::Reset { tick, structure } => {
                out.push(4);
                out.extend_from_slice(&tick.to_le_bytes());
                out.extend_from_slice(&structure.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Decodes a `PDJ1` v1 binary journal produced by `engine_destruction::encode_journal` or
/// [`encode_fx_journal_pdj1`], enforcing remaining-byte pre-checks before allocation and refusing
/// truncated, oversized, unknown, or trailing bytes cleanly.
pub fn decode_fx_journal_pdj1(bytes: &[u8]) -> Result<Vec<FxJournalEvent3d>, FxJournalWireError3d> {
    struct Pdj1Reader<'a> {
        bytes: &'a [u8],
        at: usize,
    }
    impl<'a> Pdj1Reader<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], FxJournalWireError3d> {
            let Some(end) = self.at.checked_add(n).filter(|&e| e <= self.bytes.len()) else {
                return Err(FxJournalWireError3d {
                    code: "destruction.decode_truncated",
                    path: format!("journal@{}", self.at),
                    expected: format!("{n} more bytes"),
                    got: format!("{} left", self.bytes.len() - self.at),
                    hint: "The data was cut short; request it again.",
                });
            };
            let s = &self.bytes[self.at..end];
            self.at = end;
            Ok(s)
        }
        fn u8(&mut self) -> Result<u8, FxJournalWireError3d> {
            Ok(self.take(1)?[0])
        }
        fn u16(&mut self) -> Result<u16, FxJournalWireError3d> {
            let s = self.take(2)?;
            Ok(u16::from_le_bytes([s[0], s[1]]))
        }
        fn u32(&mut self) -> Result<u32, FxJournalWireError3d> {
            let s = self.take(4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        }
        fn u64(&mut self) -> Result<u64, FxJournalWireError3d> {
            let s = self.take(8)?;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        }
        fn f32(&mut self) -> Result<f32, FxJournalWireError3d> {
            Ok(f32::from_bits(self.u32()?))
        }
        fn v3(&mut self) -> Result<[f32; 3], FxJournalWireError3d> {
            Ok([self.f32()?, self.f32()?, self.f32()?])
        }
        fn count(
            &mut self,
            cap: u32,
            min_item_bytes: u64,
            field: &'static str,
        ) -> Result<usize, FxJournalWireError3d> {
            let n = self.u32()?;
            let left = u64::try_from(self.bytes.len() - self.at).unwrap_or(u64::MAX);
            let need = u64::from(n).checked_mul(min_item_bytes);
            if n > cap || need.is_none_or(|req| req > left) {
                return Err(FxJournalWireError3d {
                    code: "destruction.decode_count",
                    path: format!("journal.{field}"),
                    expected: format!("at most {cap}, and no more than the bytes left"),
                    got: n.to_string(),
                    hint: "The data is corrupt or from an incompatible build.",
                });
            }
            usize::try_from(n).map_err(|_| FxJournalWireError3d {
                code: "destruction.decode_count",
                path: format!("journal.{field}"),
                expected: "a count this target can hold".to_owned(),
                got: n.to_string(),
                hint: "The data is too large for this target.",
            })
        }
    }

    let mut r = Pdj1Reader { bytes, at: 0 };
    let magic = r.take(4)?;
    let version = r.u8()?;
    if magic != FX_JOURNAL_MAGIC_3D || version != FX_JOURNAL_FORMAT_VERSION_3D {
        return Err(FxJournalWireError3d {
            code: "destruction.decode_header",
            path: "journal".to_owned(),
            expected: "PDJ1 version 1 to 1".to_owned(),
            got: format!("{} version {version}", String::from_utf8_lossy(magic)),
            hint: "Load it with the build that wrote it, or migrate it.",
        });
    }
    let n = r.count(MAX_FX_JOURNAL_EVENTS_3D, 17, "events")?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let tag = r.u8()?;
        let tick = r.u64()?;
        let structure = r.u64()?;
        let ev = match tag {
            1 => {
                let piece = r.u32()?;
                let code = r.u16()?;
                let kind = DamageKind3d::from_code(code).ok_or_else(|| FxJournalWireError3d {
                    code: "destruction.decode_damage_kind",
                    path: "journal.events.kind".to_owned(),
                    expected: "1-5, or a custom kind with the high bit set".to_owned(),
                    got: code.to_string(),
                    hint: "The data is from an incompatible build.",
                })?;
                FxJournalEvent3d::Damage {
                    tick,
                    structure,
                    piece,
                    kind,
                    amount: r.f32()?,
                    position: r.v3()?,
                    direction: r.v3()?,
                    source: r.u64()?,
                }
            }
            2 => FxJournalEvent3d::BondBroken {
                tick,
                structure,
                bond: r.u32()?,
            },
            3 => {
                let len = r.count(MAX_FX_JOURNAL_ISLAND_PIECES_3D, 4, "island")?;
                let mut island = Vec::with_capacity(len);
                for _ in 0..len {
                    island.push(r.u32()?);
                }
                FxJournalEvent3d::Detached {
                    tick,
                    structure,
                    island,
                }
            }
            4 => FxJournalEvent3d::Reset { tick, structure },
            other => {
                return Err(FxJournalWireError3d {
                    code: "destruction.decode_event",
                    path: "journal.events".to_owned(),
                    expected: "an event tag 1-4".to_owned(),
                    got: other.to_string(),
                    hint: "The data is from an incompatible build.",
                });
            }
        };
        out.push(ev);
    }
    if r.at != bytes.len() {
        return Err(FxJournalWireError3d {
            code: "destruction.decode_trailing",
            path: format!("journal@{}", r.at),
            expected: "the end of the data".to_owned(),
            got: format!("{} more bytes", bytes.len() - r.at),
            hint: "The data is corrupt or from an incompatible build.",
        });
    }
    Ok(out)
}

/// One destruction journal event (`engine_destruction::journal::JournalEvent`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum FxJournalEvent3d {
    /// Damage the server accepted.
    Damage {
        /// Fixed simulation tick.
        tick: u64,
        /// Owning structure (`StructureId`).
        structure: u64,
        /// Hit piece (`PieceId`).
        piece: u32,
        /// Damage kind.
        kind: DamageKind3d,
        /// Damage amount.
        amount: f32,
        /// Hit position in structure-local metres.
        position: [f32; 3],
        /// Hit direction (travel direction of the damage).
        direction: [f32; 3],
        /// Who or what caused it.
        source: u64,
    },
    /// A bond broke.
    BondBroken {
        /// Fixed simulation tick.
        tick: u64,
        /// Owning structure (`StructureId`).
        structure: u64,
        /// Broken bond (`BondId`).
        bond: u32,
    },
    /// A connected island of pieces came loose as one body.
    Detached {
        /// Fixed simulation tick.
        tick: u64,
        /// Owning structure (`StructureId`).
        structure: u64,
        /// Pieces of the island (`PieceId`s).
        island: Vec<u32>,
    },
    /// The structure went back to its cooked state.
    Reset {
        /// Fixed simulation tick.
        tick: u64,
        /// Owning structure (`StructureId`).
        structure: u64,
    },
}

impl FxJournalEvent3d {
    /// Owning structure of the event.
    #[must_use]
    pub const fn structure(&self) -> u64 {
        match self {
            Self::Damage { structure, .. }
            | Self::BondBroken { structure, .. }
            | Self::Detached { structure, .. }
            | Self::Reset { structure, .. } => *structure,
        }
    }

    /// Deterministic cross-width 64-bit seed hashed from every fixed-width field of the event.
    #[must_use]
    pub fn seed_u64(&self) -> u64 {
        let mut h = Fnv64::new();
        match self {
            Self::Damage {
                tick,
                structure,
                piece,
                kind,
                amount,
                position,
                direction,
                source,
            } => {
                h.u8(1);
                h.u64(*tick);
                h.u64(*structure);
                h.u32(*piece);
                h.u16(kind.code());
                h.f32(*amount);
                for v in position.iter().chain(direction.iter()) {
                    h.f32(*v);
                }
                h.u64(*source);
            }
            Self::BondBroken {
                tick,
                structure,
                bond,
            } => {
                h.u8(2);
                h.u64(*tick);
                h.u64(*structure);
                h.u32(*bond);
            }
            Self::Detached {
                tick,
                structure,
                island,
            } => {
                h.u8(3);
                h.u64(*tick);
                h.u64(*structure);
                h.u64(u64::try_from(island.len()).unwrap_or(u64::MAX));
                for p in island {
                    h.u32(*p);
                }
            }
            Self::Reset { tick, structure } => {
                h.u8(4);
                h.u64(*tick);
                h.u64(*structure);
            }
        }
        h.finish()
    }
}

/// Built-in structural material (`engine_destruction::material::MaterialPreset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialPreset3d {
    /// Heavy, strong in compression, brittle in tension.
    Concrete,
    /// Between concrete and wood.
    Brick,
    /// Heavier and stronger than brick.
    Rock,
    /// Light and splintery.
    Wood,
    /// Sparks rather than dust.
    Metal,
    /// Fragile; many small shards, little dust.
    Glass,
}

impl MaterialPreset3d {
    const fn code(self) -> u8 {
        match self {
            Self::Concrete => 0,
            Self::Brick => 1,
            Self::Rock => 2,
            Self::Wood => 3,
            Self::Metal => 4,
            Self::Glass => 5,
        }
    }

    /// Linear RGB dust colour for this material.
    #[must_use]
    pub const fn dust_rgb(self) -> [f32; 3] {
        match self {
            Self::Concrete => [0.62, 0.60, 0.57],
            Self::Brick => [0.60, 0.36, 0.26],
            Self::Rock => [0.50, 0.48, 0.45],
            Self::Wood => [0.55, 0.42, 0.28],
            Self::Metal => [0.45, 0.47, 0.50],
            Self::Glass => [0.80, 0.85, 0.90],
        }
    }

    /// Linear RGB tint applied to this material's shards.
    #[must_use]
    pub const fn shard_tint(self) -> [f32; 3] {
        match self {
            Self::Concrete => [0.86, 0.85, 0.82],
            Self::Brick => [0.92, 0.62, 0.50],
            Self::Rock => [0.78, 0.76, 0.72],
            Self::Wood => [0.82, 0.64, 0.42],
            Self::Metal => [0.70, 0.72, 0.76],
            Self::Glass => [0.88, 0.94, 1.0],
        }
    }

    /// `(shards, dust, sparks)` count multipliers in eighths.
    const fn counts_x8(self) -> (u32, u32, u32) {
        match self {
            Self::Concrete | Self::Rock => (8, 8, 0),
            Self::Brick => (8, 10, 0),
            Self::Wood => (10, 4, 0),
            Self::Metal => (4, 2, 8),
            Self::Glass => (14, 2, 0),
        }
    }
}

/// Where an event happens in the world, and what it is made of.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FxEventContext3d {
    /// The structure's world origin in `f64` metres (event positions are local to it).
    pub origin_world: [f64; 3],
    /// Material of the hit piece, bond or island.
    pub material: MaterialPreset3d,
    /// Debris material slot used for this event's shards (see [`crate::DebrisMaterialEntry3d`]).
    pub material_slot: u16,
    /// Structure-local point for events that carry no position (`BondBroken`, `Detached`).
    /// When `None`, those events spawn nothing rather than guess a position.
    pub anchor_local: Option<[f32; 3]>,
}

#[derive(Deserialize)]
struct CosmeticFxBudget3dRaw {
    enabled: bool,
    max_shards: u32,
    max_dust: u32,
    max_sparks: u32,
    max_scorch: u32,
    shard_lifetime_ticks: u32,
    dust_lifetime_ticks: u32,
    spark_lifetime_ticks: u32,
}

impl From<CosmeticFxBudget3dRaw> for CosmeticFxBudget3d {
    fn from(raw: CosmeticFxBudget3dRaw) -> Self {
        Self {
            enabled: raw.enabled,
            max_shards: raw.max_shards,
            max_dust: raw.max_dust,
            max_sparks: raw.max_sparks,
            max_scorch: raw.max_scorch,
            shard_lifetime_ticks: raw.shard_lifetime_ticks,
            dust_lifetime_ticks: raw.dust_lifetime_ticks,
            spark_lifetime_ticks: raw.spark_lifetime_ticks,
        }
        .clamped()
    }
}

/// Caps for cosmetic destruction effects. Disabled by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "CosmeticFxBudget3dRaw")]
pub struct CosmeticFxBudget3d {
    /// Master switch (`false` by default: zero allocations, every event ignored).
    pub enabled: bool,
    /// Live cosmetic shards (`<= MAX_DEBRIS_CHUNKS_3D`).
    pub max_shards: u32,
    /// Live dust puffs.
    pub max_dust: u32,
    /// Live sparks (`max_dust + max_sparks <= MAX_BILLBOARD_QUADS_3D`).
    pub max_sparks: u32,
    /// Live scorch decals (`<= MAX_DECALS_3D`; the oldest is replaced when full).
    pub max_scorch: u32,
    /// Shard lifetime in fixed ticks.
    pub shard_lifetime_ticks: u32,
    /// Dust lifetime in fixed ticks.
    pub dust_lifetime_ticks: u32,
    /// Spark lifetime in fixed ticks.
    pub spark_lifetime_ticks: u32,
}

impl Default for CosmeticFxBudget3d {
    /// Desktop caps with `enabled: false`, so an unused pool costs nothing.
    fn default() -> Self {
        let mut b = Self::desktop_webgpu();
        b.enabled = false;
        b
    }
}

impl CosmeticFxBudget3d {
    /// Desktop / WebGPU caps.
    #[must_use]
    pub const fn desktop_webgpu() -> Self {
        Self {
            enabled: true,
            max_shards: 512,
            max_dust: 384,
            max_sparks: 256,
            max_scorch: 32,
            shard_lifetime_ticks: 120,
            dust_lifetime_ticks: 150,
            spark_lifetime_ticks: 30,
        }
    }

    /// WebGL2 / weak-device caps (roughly a quarter of the desktop counts).
    #[must_use]
    pub const fn webgl2_compat() -> Self {
        Self {
            enabled: true,
            max_shards: 128,
            max_dust: 96,
            max_sparks: 64,
            max_scorch: 16,
            shard_lifetime_ticks: 90,
            dust_lifetime_ticks: 110,
            spark_lifetime_ticks: 24,
        }
    }

    /// The budget clamped to the render passes' hard caps (lifetimes at least one tick).
    #[must_use]
    pub fn clamped(self) -> Self {
        let max_dust = self.max_dust.min(MAX_BILLBOARD_QUADS_3D);
        Self {
            enabled: self.enabled,
            max_shards: self.max_shards.min(MAX_DEBRIS_CHUNKS_3D),
            max_dust,
            max_sparks: self
                .max_sparks
                .min(MAX_BILLBOARD_QUADS_3D.saturating_sub(max_dust)),
            max_scorch: self.max_scorch.min(MAX_DECALS_3D),
            shard_lifetime_ticks: self.shard_lifetime_ticks.clamp(1, 3_600),
            dust_lifetime_ticks: self.dust_lifetime_ticks.clamp(1, 3_600),
            spark_lifetime_ticks: self.spark_lifetime_ticks.clamp(1, 3_600),
        }
    }
}

/// Telemetry from [`CosmeticFxPool3d::ingest`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FxIngestReport3d {
    /// Shards spawned.
    pub shards_spawned: u32,
    /// Dust puffs spawned.
    pub dust_spawned: u32,
    /// Sparks spawned.
    pub sparks_spawned: u32,
    /// Scorch decals placed.
    pub scorch_spawned: u32,
    /// Spawns dropped because a cap was full.
    pub dropped: u32,
    /// Effects removed by a `Reset` event.
    pub reset_removed: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct FxShard {
    structure: u64,
    origin: [f64; 3],
    offset: [f64; 3],
    vel: [f32; 3],
    rot: [f32; 4],
    spin: [f32; 3],
    scale: [f32; 3],
    tint: [f32; 3],
    material_slot: u16,
    age: u32,
    life: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct FxPuff {
    structure: u64,
    origin: [f64; 3],
    offset: [f64; 3],
    vel: [f32; 3],
    size: [f32; 2],
    color: [f32; 4],
    roll: f32,
    age: u32,
    life: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct FxScorch {
    structure: u64,
    origin: [f64; 3],
    offset: [f64; 3],
    normal: [f32; 3],
    radius: f32,
}

/// Fixed-capacity, zero-steady-state-allocation pool of local cosmetic destruction effects.
#[derive(Debug, Clone)]
pub struct CosmeticFxPool3d {
    budget: CosmeticFxBudget3d,
    shards: Vec<FxShard>,
    dust: Vec<FxPuff>,
    sparks: Vec<FxPuff>,
    scorch: Vec<FxScorch>,
    tick: u64,
    events_ingested: u64,
    steady_state_reallocations: u64,
}

impl Default for CosmeticFxPool3d {
    fn default() -> Self {
        Self::new(CosmeticFxBudget3d::default())
    }
}

impl CosmeticFxPool3d {
    /// Creates a pool for `budget` (clamped to the render caps). A disabled budget allocates
    /// nothing.
    #[must_use]
    pub fn new(budget: CosmeticFxBudget3d) -> Self {
        let budget = budget.clamped();
        let cap = |n: u32| {
            if budget.enabled {
                usize::try_from(n).unwrap_or(0)
            } else {
                0
            }
        };
        Self {
            budget,
            shards: Vec::with_capacity(cap(budget.max_shards)),
            dust: Vec::with_capacity(cap(budget.max_dust)),
            sparks: Vec::with_capacity(cap(budget.max_sparks)),
            scorch: Vec::with_capacity(cap(budget.max_scorch)),
            tick: 0,
            events_ingested: 0,
            steady_state_reallocations: 0,
        }
    }

    /// The active (clamped) budget.
    #[must_use]
    pub const fn budget(&self) -> &CosmeticFxBudget3d {
        &self.budget
    }

    /// Whether the pool spawns effects.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.budget.enabled
    }

    /// Live `(shards, dust, sparks, scorch)` counts.
    #[must_use]
    pub fn live_counts(&self) -> [u32; 4] {
        let n = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        [
            n(self.shards.len()),
            n(self.dust.len()),
            n(self.sparks.len()),
            n(self.scorch.len()),
        ]
    }

    /// Total heap bytes reserved by the pool's effect buffers (`0` when disabled).
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        let b = |cap: usize, size: usize| {
            u64::try_from(cap)
                .unwrap_or(u64::MAX)
                .saturating_mul(u64::try_from(size).unwrap_or(u64::MAX))
        };
        b(self.shards.capacity(), std::mem::size_of::<FxShard>())
            .saturating_add(b(self.dust.capacity(), std::mem::size_of::<FxPuff>()))
            .saturating_add(b(self.sparks.capacity(), std::mem::size_of::<FxPuff>()))
            .saturating_add(b(self.scorch.capacity(), std::mem::size_of::<FxScorch>()))
    }

    /// Fixed ticks stepped so far.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Cumulative steady-state buffer reallocations (stays `0`).
    #[must_use]
    pub const fn steady_state_reallocations(&self) -> u64 {
        self.steady_state_reallocations
    }

    /// Removes every live effect (e.g. when Play ends) without releasing capacity.
    pub fn clear(&mut self) {
        self.shards.clear();
        self.dust.clear();
        self.sparks.clear();
        self.scorch.clear();
    }

    /// Spawns the cosmetic effects for one journal event. Ignored entirely when disabled.
    pub fn ingest(&mut self, event: &FxJournalEvent3d, ctx: &FxEventContext3d) -> FxIngestReport3d {
        let mut report = FxIngestReport3d::default();
        if !self.budget.enabled {
            return report;
        }
        self.events_ingested = self.events_ingested.saturating_add(1);
        if !ctx.origin_world.iter().all(|v| v.is_finite()) {
            return report;
        }
        let caps_before = self.capacities();
        let mut rng = SplitMix64(event.seed_u64() ^ (u64::from(ctx.material.code()) << 56));
        let structure = event.structure();
        let (ms, md, mk) = ctx.material.counts_x8();

        match event {
            FxJournalEvent3d::Damage {
                kind,
                amount,
                position,
                direction,
                ..
            } => {
                if !position.iter().all(|v| v.is_finite()) {
                    return report;
                }
                let dir = finite_unit_or(*direction, [0.0, 0.0, -1.0]);
                let back = [-dir[0], -dir[1], -dir[2]];
                let (base_s, base_d, base_k, speed) = match kind {
                    DamageKind3d::Melee => (6, 4, 0, 3.0),
                    DamageKind3d::Bullet => (3, 2, 2, 4.5),
                    DamageKind3d::Explosive => (18, 10, 10, 7.0),
                    DamageKind3d::Impact => (10, 7, 2, 4.0),
                    DamageKind3d::Debris => (4, 4, 0, 2.0),
                    DamageKind3d::Custom(_) => (6, 4, 0, 3.0),
                };
                let amount_boost = if amount.is_finite() && *amount > 0.0 {
                    1.0 + (amount.min(10_000.0)).sqrt() * 0.02
                } else {
                    1.0
                };
                let extra_sparks = if matches!(kind, DamageKind3d::Explosive) {
                    6
                } else {
                    0
                };
                self.spawn_shards(
                    &mut rng,
                    &mut report,
                    structure,
                    ctx,
                    *position,
                    back,
                    base_s * ms / 8,
                    speed * amount_boost,
                );
                self.spawn_dust(
                    &mut rng,
                    &mut report,
                    structure,
                    ctx,
                    *position,
                    back,
                    base_d * md / 8,
                );
                self.spawn_sparks(
                    &mut rng,
                    &mut report,
                    structure,
                    ctx,
                    *position,
                    back,
                    base_k * mk / 8 + extra_sparks,
                );
                if matches!(kind, DamageKind3d::Explosive) {
                    let radius = (0.45 + amount_boost * 0.35).clamp(0.4, 3.0);
                    self.place_scorch(&mut report, structure, ctx, *position, back, radius);
                }
            }
            FxJournalEvent3d::BondBroken { .. } => {
                if let Some(anchor) = ctx.anchor_local.filter(|a| a.iter().all(|v| v.is_finite())) {
                    self.spawn_shards(
                        &mut rng,
                        &mut report,
                        structure,
                        ctx,
                        anchor,
                        [0.0, 1.0, 0.0],
                        ms / 8 + 1,
                        1.5,
                    );
                    self.spawn_dust(
                        &mut rng,
                        &mut report,
                        structure,
                        ctx,
                        anchor,
                        [0.0, 1.0, 0.0],
                        2 * md / 8 + 1,
                    );
                }
            }
            FxJournalEvent3d::Detached { island, .. } => {
                if let Some(anchor) = ctx.anchor_local.filter(|a| a.iter().all(|v| v.is_finite())) {
                    let n = u32::try_from(island.len().min(16)).unwrap_or(16);
                    self.spawn_dust(
                        &mut rng,
                        &mut report,
                        structure,
                        ctx,
                        anchor,
                        [0.0, 1.0, 0.0],
                        (n / 2 + 2) * md / 8 + 1,
                    );
                }
            }
            FxJournalEvent3d::Reset { .. } => {
                let before =
                    self.shards.len() + self.dust.len() + self.sparks.len() + self.scorch.len();
                self.shards.retain(|s| s.structure != structure);
                self.dust.retain(|s| s.structure != structure);
                self.sparks.retain(|s| s.structure != structure);
                self.scorch.retain(|s| s.structure != structure);
                let after =
                    self.shards.len() + self.dust.len() + self.sparks.len() + self.scorch.len();
                report.reset_removed = u32::try_from(before - after).unwrap_or(u32::MAX);
            }
        }
        self.note_reallocations(caps_before);
        report
    }

    /// Advances every live effect by one fixed tick ([`COSMETIC_FX_TICK_SECONDS`]) and removes
    /// expired ones. No allocation.
    pub fn step_tick(&mut self) {
        if !self.budget.enabled {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        let dt = COSMETIC_FX_TICK_SECONDS;
        let g = -9.81_f32;

        self.shards.retain_mut(|s| {
            s.age = s.age.saturating_add(1);
            if s.age >= s.life {
                return false;
            }
            s.vel[1] += g * dt;
            for a in 0..3 {
                s.vel[a] *= 0.995;
                s.offset[a] += f64::from(s.vel[a] * dt);
            }
            s.rot = integrate_rotation(s.rot, s.spin, dt);
            true
        });
        self.dust.retain_mut(|p| {
            p.age = p.age.saturating_add(1);
            if p.age >= p.life {
                return false;
            }
            p.vel[1] += 0.35 * dt;
            for a in 0..3 {
                p.vel[a] *= 0.96;
                p.offset[a] += f64::from(p.vel[a] * dt);
            }
            p.size[0] += 0.9 * dt;
            p.size[1] += 0.9 * dt;
            true
        });
        self.sparks.retain_mut(|p| {
            p.age = p.age.saturating_add(1);
            if p.age >= p.life {
                return false;
            }
            p.vel[1] += g * dt;
            for a in 0..3 {
                p.vel[a] *= 0.985;
                p.offset[a] += f64::from(p.vel[a] * dt);
            }
            true
        });
    }

    /// Appends one [`DebrisChunkInput3d`] (`CosmeticShard`, `key: None`) per live shard.
    pub fn emit_debris_chunks(&self, out: &mut Vec<DebrisChunkInput3d>) -> u32 {
        let mut n = 0u32;
        for s in &self.shards {
            out.push(DebrisChunkInput3d {
                key: None,
                class: DebrisClass3d::CosmeticShard,
                material_slot: s.material_slot,
                position_world: add_world(s.origin, s.offset),
                rotation_quat: s.rot,
                scale: s.scale,
                tint: s.tint,
                bounding_radius_local: 1.733,
            });
            n = n.saturating_add(1);
        }
        n
    }

    /// Appends dust (alpha soft disks) and sparks (additive stars) billboards.
    pub fn emit_billboards(&self, out: &mut BillboardBatch3d) -> u32 {
        let mut n = 0u32;
        for p in &self.dust {
            let fade = 1.0 - ratio(p.age, p.life);
            out.push_billboard(Billboard3d {
                position_world: add_world(p.origin, p.offset),
                size: p.size,
                rotation_rad: p.roll,
                color_hdr: [p.color[0], p.color[1], p.color[2], p.color[3] * fade],
                orientation: BillboardOrientation3d::Spherical,
                shape: BillboardShape3d::SoftDisk,
                blend: BillboardBlend3d::Alpha,
            });
            n = n.saturating_add(1);
        }
        for p in &self.sparks {
            let fade = 1.0 - ratio(p.age, p.life);
            out.push_billboard(Billboard3d {
                position_world: add_world(p.origin, p.offset),
                size: p.size,
                rotation_rad: p.roll,
                color_hdr: [
                    p.color[0] * fade,
                    p.color[1] * fade,
                    p.color[2] * fade,
                    p.color[3],
                ],
                orientation: BillboardOrientation3d::Spherical,
                shape: BillboardShape3d::SparkStar,
                blend: BillboardBlend3d::Additive,
            });
            n = n.saturating_add(1);
        }
        n
    }

    /// Appends one scorch decal per live scorch mark, oriented to the hit surface.
    pub fn emit_decals(&self, out: &mut DecalBatch3d) -> u32 {
        let mut n = 0u32;
        for s in &self.scorch {
            let mut d = Decal3d::scorch(
                add_world(s.origin, s.offset),
                s.radius,
                (s.radius * 0.5).max(0.25),
                0.85,
            );
            let normal = Vec3::from_array(s.normal).normalize_or(Vec3::Y);
            d.rotation = Quat::from_rotation_arc(Vec3::Y, normal).to_array();
            out.push(d);
            n = n.saturating_add(1);
        }
        n
    }

    /// Deterministic cross-width 64-bit FNV-1a digest of the live effects. Positions are
    /// hashed as offsets from each structure origin, so moving a structure does not change it.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h = Fnv64::new();
        h.u8(u8::from(self.budget.enabled));
        for cap in [
            self.budget.max_shards,
            self.budget.max_dust,
            self.budget.max_sparks,
            self.budget.max_scorch,
            self.budget.shard_lifetime_ticks,
            self.budget.dust_lifetime_ticks,
            self.budget.spark_lifetime_ticks,
        ] {
            h.u32(cap);
        }
        h.u64(self.tick);
        h.u64(self.events_ingested);
        for len in [
            self.shards.len(),
            self.dust.len(),
            self.sparks.len(),
            self.scorch.len(),
        ] {
            h.u64(u64::try_from(len).unwrap_or(u64::MAX));
        }
        for s in &self.shards {
            h.u64(s.structure);
            h.u16(s.material_slot);
            h.u32(s.age);
            h.u32(s.life);
            for v in s.offset {
                h.f64(v);
            }
            for v in s
                .vel
                .iter()
                .chain(&s.rot)
                .chain(&s.spin)
                .chain(&s.scale)
                .chain(&s.tint)
            {
                h.f32(*v);
            }
        }
        for p in self.dust.iter().chain(self.sparks.iter()) {
            h.u64(p.structure);
            h.u32(p.age);
            h.u32(p.life);
            for v in p.offset {
                h.f64(v);
            }
            for v in p
                .vel
                .iter()
                .chain(&p.size)
                .chain(&p.color)
                .chain(std::iter::once(&p.roll))
            {
                h.f32(*v);
            }
        }
        for s in &self.scorch {
            h.u64(s.structure);
            for v in s.offset {
                h.f64(v);
            }
            for v in s.normal.iter().chain(std::iter::once(&s.radius)) {
                h.f32(*v);
            }
        }
        h.finish()
    }

    fn capacities(&self) -> [usize; 4] {
        [
            self.shards.capacity(),
            self.dust.capacity(),
            self.sparks.capacity(),
            self.scorch.capacity(),
        ]
    }

    fn note_reallocations(&mut self, before: [usize; 4]) {
        if self.capacities() != before {
            self.steady_state_reallocations = self.steady_state_reallocations.saturating_add(1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_shards(
        &mut self,
        rng: &mut SplitMix64,
        report: &mut FxIngestReport3d,
        structure: u64,
        ctx: &FxEventContext3d,
        at: [f32; 3],
        bias: [f32; 3],
        count: u32,
        speed: f32,
    ) {
        let cap = usize::try_from(self.budget.max_shards).unwrap_or(0);
        let tint = ctx.material.shard_tint();
        for _ in 0..count {
            if self.shards.len() >= cap {
                report.dropped = report.dropped.saturating_add(1);
                continue;
            }
            let d = biased_dir(rng, bias, 0.6);
            let v = speed * rng.range(0.45, 1.0);
            let s = rng.range(0.05, 0.16);
            let life_jitter = rng.below(self.budget.shard_lifetime_ticks / 4 + 1);
            self.shards.push(FxShard {
                structure,
                origin: ctx.origin_world,
                offset: [f64::from(at[0]), f64::from(at[1]), f64::from(at[2])],
                vel: [d[0] * v, d[1] * v + 1.5, d[2] * v],
                rot: [0.0, 0.0, 0.0, 1.0],
                spin: [
                    rng.range(-9.0, 9.0),
                    rng.range(-9.0, 9.0),
                    rng.range(-9.0, 9.0),
                ],
                scale: [s, s * rng.range(0.4, 1.0), s * rng.range(0.5, 1.2)],
                tint,
                material_slot: ctx.material_slot,
                age: 0,
                life: self
                    .budget
                    .shard_lifetime_ticks
                    .saturating_sub(life_jitter)
                    .max(1),
            });
            report.shards_spawned = report.shards_spawned.saturating_add(1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_dust(
        &mut self,
        rng: &mut SplitMix64,
        report: &mut FxIngestReport3d,
        structure: u64,
        ctx: &FxEventContext3d,
        at: [f32; 3],
        bias: [f32; 3],
        count: u32,
    ) {
        let cap = usize::try_from(self.budget.max_dust).unwrap_or(0);
        let rgb = ctx.material.dust_rgb();
        for _ in 0..count {
            if self.dust.len() >= cap {
                report.dropped = report.dropped.saturating_add(1);
                continue;
            }
            let d = biased_dir(rng, bias, 0.3);
            let v = rng.range(0.3, 1.4);
            let s = rng.range(0.35, 0.8);
            let life_jitter = rng.below(self.budget.dust_lifetime_ticks / 3 + 1);
            self.dust.push(FxPuff {
                structure,
                origin: ctx.origin_world,
                offset: [f64::from(at[0]), f64::from(at[1]), f64::from(at[2])],
                vel: [d[0] * v, d[1] * v + 0.3, d[2] * v],
                size: [s, s],
                color: [rgb[0], rgb[1], rgb[2], rng.range(0.45, 0.75)],
                roll: rng.range(0.0, std::f32::consts::TAU),
                age: 0,
                life: self
                    .budget
                    .dust_lifetime_ticks
                    .saturating_sub(life_jitter)
                    .max(1),
            });
            report.dust_spawned = report.dust_spawned.saturating_add(1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_sparks(
        &mut self,
        rng: &mut SplitMix64,
        report: &mut FxIngestReport3d,
        structure: u64,
        ctx: &FxEventContext3d,
        at: [f32; 3],
        bias: [f32; 3],
        count: u32,
    ) {
        let cap = usize::try_from(self.budget.max_sparks).unwrap_or(0);
        for _ in 0..count {
            if self.sparks.len() >= cap {
                report.dropped = report.dropped.saturating_add(1);
                continue;
            }
            let d = biased_dir(rng, bias, 0.5);
            let v = rng.range(4.0, 9.0);
            let s = rng.range(0.06, 0.14);
            let life_jitter = rng.below(self.budget.spark_lifetime_ticks / 3 + 1);
            self.sparks.push(FxPuff {
                structure,
                origin: ctx.origin_world,
                offset: [f64::from(at[0]), f64::from(at[1]), f64::from(at[2])],
                vel: [d[0] * v, d[1] * v + 1.0, d[2] * v],
                size: [s, s],
                color: [5.0, 2.6, 0.7, 1.0],
                roll: rng.range(0.0, std::f32::consts::TAU),
                age: 0,
                life: self
                    .budget
                    .spark_lifetime_ticks
                    .saturating_sub(life_jitter)
                    .max(1),
            });
            report.sparks_spawned = report.sparks_spawned.saturating_add(1);
        }
    }

    fn place_scorch(
        &mut self,
        report: &mut FxIngestReport3d,
        structure: u64,
        ctx: &FxEventContext3d,
        at: [f32; 3],
        normal: [f32; 3],
        radius: f32,
    ) {
        let cap = usize::try_from(self.budget.max_scorch).unwrap_or(0);
        if cap == 0 {
            report.dropped = report.dropped.saturating_add(1);
            return;
        }
        if self.scorch.len() >= cap {
            // Persistent marks: replace the oldest so the newest hit always shows.
            self.scorch.remove(0);
        }
        self.scorch.push(FxScorch {
            structure,
            origin: ctx.origin_world,
            offset: [f64::from(at[0]), f64::from(at[1]), f64::from(at[2])],
            normal,
            radius,
        });
        report.scorch_spawned = report.scorch_spawned.saturating_add(1);
    }
}

/// Golden digest of [`cosmetic_fx_golden_digest`], pinned identical on 64-bit native and `wasm32`.
pub const EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_3D: u64 = 0x99b6_0c2f_2ed1_2a00;

/// Runs a fixed journal script through a desktop-budget pool for 45 ticks and returns its digest
/// (used to prove cross-width determinism natively and in the browser).
#[must_use]
pub fn cosmetic_fx_golden_digest() -> u64 {
    let mut pool = CosmeticFxPool3d::new(CosmeticFxBudget3d::desktop_webgpu());
    for (ev, ctx) in golden_script() {
        let _ = pool.ingest(&ev, &ctx);
    }
    for _ in 0..45 {
        pool.step_tick();
    }
    pool.state_digest_u64()
}

fn golden_script() -> Vec<(FxJournalEvent3d, FxEventContext3d)> {
    let ctx = |material, slot, anchor| FxEventContext3d {
        origin_world: [12.0, 0.0, -4.0],
        material,
        material_slot: slot,
        anchor_local: anchor,
    };
    vec![
        (
            FxJournalEvent3d::Damage {
                tick: 10,
                structure: 0x0001_0000_0000_0001,
                piece: 7,
                kind: DamageKind3d::Explosive,
                amount: 900.0,
                position: [0.5, 1.2, 0.3],
                direction: [0.0, -0.2, -1.0],
                source: 42,
            },
            ctx(MaterialPreset3d::Concrete, 0, None),
        ),
        (
            FxJournalEvent3d::Damage {
                tick: 11,
                structure: 0x0002_0000_0000_0002,
                piece: 3,
                kind: DamageKind3d::Bullet,
                amount: 30.0,
                position: [-1.0, 0.8, 0.0],
                direction: [1.0, 0.0, 0.0],
                source: 43,
            },
            ctx(MaterialPreset3d::Metal, 1, None),
        ),
        (
            FxJournalEvent3d::BondBroken {
                tick: 12,
                structure: 0x0001_0000_0000_0001,
                bond: 19,
            },
            ctx(MaterialPreset3d::Brick, 0, Some([0.0, 2.0, 0.0])),
        ),
        (
            FxJournalEvent3d::Detached {
                tick: 13,
                structure: 0x0001_0000_0000_0001,
                island: vec![7, 8, 9, 12],
            },
            ctx(MaterialPreset3d::Glass, 2, Some([0.3, 1.5, 0.1])),
        ),
    ]
}

fn add_world(origin: [f64; 3], offset: [f64; 3]) -> [f64; 3] {
    [
        origin[0] + offset[0],
        origin[1] + offset[1],
        origin[2] + offset[2],
    ]
}

fn ratio(age: u32, life: u32) -> f32 {
    // Ages and lifetimes are capped at 3,600 ticks, exact in f32.
    #[allow(clippy::cast_precision_loss)]
    let r = age as f32 / life.max(1) as f32;
    r.clamp(0.0, 1.0)
}

fn finite_unit_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    if !v.iter().all(|c| c.is_finite()) {
        return fallback;
    }
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq.is_finite() && len_sq > 1e-12 {
        let inv = 1.0 / len_sq.sqrt();
        return [v[0] * inv, v[1] * inv, v[2] * inv];
    }
    let max_abs = f64::from(v[0])
        .abs()
        .max(f64::from(v[1]).abs())
        .max(f64::from(v[2]).abs());
    if max_abs <= 0.0 {
        return fallback;
    }
    let dv = glam::DVec3::new(
        f64::from(v[0]) / max_abs,
        f64::from(v[1]) / max_abs,
        f64::from(v[2]) / max_abs,
    );
    let len = dv.length();
    if !(len > 1e-12 && len.is_finite()) {
        return fallback;
    }
    let dn = dv / len;
    #[allow(clippy::cast_possible_truncation)]
    [dn.x as f32, dn.y as f32, dn.z as f32]
}

/// Random unit direction biased toward `bias` (rejection sampling, `sqrt` only).
fn biased_dir(rng: &mut SplitMix64, bias: [f32; 3], spread: f32) -> [f32; 3] {
    let mut r = [0.0f32, 1.0, 0.0];
    for _ in 0..8 {
        let c = [
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        ];
        let l = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        if l > 1e-4 && l <= 1.0 {
            let inv = 1.0 / l.sqrt();
            r = [c[0] * inv, c[1] * inv, c[2] * inv];
            break;
        }
    }
    let mixed = [
        bias[0] * (1.0 - spread) + r[0] * spread,
        bias[1] * (1.0 - spread) + r[1] * spread,
        bias[2] * (1.0 - spread) + r[2] * spread,
    ];
    finite_unit_or(mixed, [0.0, 1.0, 0.0])
}

/// First-order quaternion integration `q += 0.5 * dt * (omega ⊗ q)`, renormalized by `sqrt`.
fn integrate_rotation(q: [f32; 4], w: [f32; 3], dt: f32) -> [f32; 4] {
    let [x, y, z, qw] = q;
    let h = 0.5 * dt;
    let nx = x + h * (w[0] * qw + w[1] * z - w[2] * y);
    let ny = y + h * (w[1] * qw + w[2] * x - w[0] * z);
    let nz = z + h * (w[2] * qw + w[0] * y - w[1] * x);
    let nw = qw + h * (-w[0] * x - w[1] * y - w[2] * z);
    let len_sq = nx * nx + ny * ny + nz * nz + nw * nw;
    if !(len_sq > 1e-12 && len_sq.is_finite()) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / len_sq.sqrt();
    [nx * inv, ny * inv, nz * inv, nw * inv]
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        let top24 = u32::try_from(self.next() >> 40).unwrap_or(0);
        // 24-bit integer, exact in f32.
        #[allow(clippy::cast_precision_loss)]
        let v = top24 as f32 / 16_777_216.0;
        v
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    fn below(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        u32::try_from(self.next() % u64::from(n)).unwrap_or(0)
    }
}

struct Fnv64(u64);

impl Fnv64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= u64::from(x);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn u8(&mut self, v: u8) {
        self.bytes(&[v]);
    }
    fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        let bits = if v.is_nan() {
            0x7fc0_0000
        } else if v == 0.0 {
            0
        } else {
            v.to_bits()
        };
        self.u32(bits);
    }
    fn f64(&mut self, v: f64) {
        let bits = if v.is_nan() {
            0x7ff8_0000_0000_0000
        } else if v == 0.0 {
            0
        } else {
            v.to_bits()
        };
        self.u64(bits);
    }
    const fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn explosive(structure: u64, tick: u64) -> FxJournalEvent3d {
        FxJournalEvent3d::Damage {
            tick,
            structure,
            piece: 5,
            kind: DamageKind3d::Explosive,
            amount: 400.0,
            position: [0.0, 1.0, 0.0],
            direction: [0.0, 0.0, -1.0],
            source: 1,
        }
    }

    fn ctx_at(origin: [f64; 3], material: MaterialPreset3d) -> FxEventContext3d {
        FxEventContext3d {
            origin_world: origin,
            material,
            material_slot: 0,
            anchor_local: None,
        }
    }

    #[test]
    fn journal_event_json_and_codes_match_engine_destruction_wire_format() {
        let ev = FxJournalEvent3d::Damage {
            tick: 7,
            structure: 4_294_967_297,
            piece: 3,
            kind: DamageKind3d::Custom(12),
            amount: 2.5,
            position: [1.0, 2.0, 3.0],
            direction: [0.0, 0.0, -1.0],
            source: 99,
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert_eq!(
            json,
            r#"{"event":"damage","tick":7,"structure":4294967297,"piece":3,"kind":{"custom":12},"amount":2.5,"position":[1.0,2.0,3.0],"direction":[0.0,0.0,-1.0],"source":99}"#
        );
        assert_eq!(serde_json::from_str::<FxJournalEvent3d>(&json).unwrap(), ev);
        let reset: FxJournalEvent3d =
            serde_json::from_str(r#"{"event":"reset","tick":3,"structure":9}"#).unwrap();
        assert_eq!(reset.structure(), 9);
        let det: FxJournalEvent3d =
            serde_json::from_str(r#"{"event":"detached","tick":4,"structure":9,"island":[1,2]}"#)
                .unwrap();
        assert!(matches!(det, FxJournalEvent3d::Detached { .. }));
        assert_eq!(
            serde_json::to_string(&MaterialPreset3d::Glass).unwrap(),
            r#""glass""#
        );
        let codes: Vec<u16> = [
            DamageKind3d::Melee,
            DamageKind3d::Bullet,
            DamageKind3d::Explosive,
            DamageKind3d::Impact,
            DamageKind3d::Debris,
            DamageKind3d::Custom(0x7fff),
        ]
        .iter()
        .map(|k| k.code())
        .collect();
        assert_eq!(codes, vec![1, 2, 3, 4, 5, 0xffff]);
    }

    #[test]
    fn disabled_pool_allocates_nothing_and_ignores_events() {
        let mut pool = CosmeticFxPool3d::default();
        assert!(!pool.is_enabled());
        assert_eq!(pool.reserved_bytes(), 0);
        let r = pool.ingest(
            &explosive(1, 1),
            &ctx_at([0.0; 3], MaterialPreset3d::Concrete),
        );
        assert_eq!(r, FxIngestReport3d::default());
        pool.step_tick();
        assert_eq!(pool.live_counts(), [0, 0, 0, 0]);
        assert_eq!(pool.tick(), 0);
        let (mut chunks, mut bb, mut decals) = (
            Vec::new(),
            BillboardBatch3d::default(),
            DecalBatch3d::default(),
        );
        assert_eq!(pool.emit_debris_chunks(&mut chunks), 0);
        assert_eq!(pool.emit_billboards(&mut bb), 0);
        assert_eq!(pool.emit_decals(&mut decals), 0);
        assert_eq!(pool.reserved_bytes(), 0);
    }

    #[test]
    fn effects_are_deterministic_bounded_reset_scoped_and_origin_independent() {
        let run = |origin: [f64; 3]| {
            let mut pool = CosmeticFxPool3d::new(CosmeticFxBudget3d::webgl2_compat());
            for t in 0..40u64 {
                let _ = pool.ingest(
                    &explosive(1, t),
                    &ctx_at(origin, MaterialPreset3d::Concrete),
                );
                let _ = pool.ingest(
                    &FxJournalEvent3d::Damage {
                        tick: t,
                        structure: 2,
                        piece: 1,
                        kind: DamageKind3d::Bullet,
                        amount: 10.0,
                        position: [1.0, 0.5, 0.0],
                        direction: [1.0, 0.0, 0.0],
                        source: 2,
                    },
                    &ctx_at(origin, MaterialPreset3d::Metal),
                );
                pool.step_tick();
            }
            pool
        };
        let a = run([0.0, 0.0, 0.0]);
        let b = run([0.0, 0.0, 0.0]);
        let far = run([100_000.0, -5_000.0, 100_000.0]);
        assert_eq!(a.state_digest_u64(), b.state_digest_u64());
        assert_eq!(
            a.state_digest_u64(),
            far.state_digest_u64(),
            "digest must not depend on where the structure sits"
        );
        let budget = *a.budget();
        let live = a.live_counts();
        assert!(live[0] > 0 && live[0] <= budget.max_shards);
        assert!(live[1] > 0 && live[1] <= budget.max_dust);
        assert!(live[2] > 0 && live[2] <= budget.max_sparks);
        assert!(live[3] > 0 && live[3] <= budget.max_scorch);
        assert_eq!(a.steady_state_reallocations(), 0);

        // A different event changes the digest.
        let mut c = run([0.0, 0.0, 0.0]);
        let _ = c.ingest(
            &explosive(1, 999),
            &ctx_at([0.0; 3], MaterialPreset3d::Concrete),
        );
        assert_ne!(c.state_digest_u64(), a.state_digest_u64());

        // Reset removes only its own structure's effects.
        let mut d = run([0.0, 0.0, 0.0]);
        let rep = d.ingest(
            &FxJournalEvent3d::Reset {
                tick: 100,
                structure: 1,
            },
            &ctx_at([0.0; 3], MaterialPreset3d::Concrete),
        );
        assert!(rep.reset_removed > 0);
        assert!(d.scorch.is_empty(), "structure 1 owned every scorch mark");
        assert!(d.shards.iter().all(|s| s.structure == 2));
        assert!(
            !d.sparks.is_empty(),
            "metal hits on structure 2 keep their sparks"
        );

        // Events without a position spawn nothing unless the caller gives an anchor.
        let mut e = CosmeticFxPool3d::new(CosmeticFxBudget3d::desktop_webgpu());
        let bond = FxJournalEvent3d::BondBroken {
            tick: 1,
            structure: 3,
            bond: 4,
        };
        assert_eq!(
            e.ingest(&bond, &ctx_at([0.0; 3], MaterialPreset3d::Brick)),
            FxIngestReport3d::default()
        );
        let mut with_anchor = ctx_at([0.0; 3], MaterialPreset3d::Brick);
        with_anchor.anchor_local = Some([0.0, 2.0, 0.0]);
        assert!(e.ingest(&bond, &with_anchor).dust_spawned > 0);

        // Non-finite inputs never poison the pool.
        let mut f = CosmeticFxPool3d::new(CosmeticFxBudget3d::desktop_webgpu());
        let _ = f.ingest(
            &FxJournalEvent3d::Damage {
                tick: 1,
                structure: 4,
                piece: 0,
                kind: DamageKind3d::Explosive,
                amount: f32::NAN,
                position: [0.0, 0.0, 0.0],
                direction: [f32::NAN, f32::INFINITY, 0.0],
                source: 0,
            },
            &ctx_at([0.0; 3], MaterialPreset3d::Metal),
        );
        for _ in 0..10 {
            f.step_tick();
        }
        let mut chunks = Vec::new();
        f.emit_debris_chunks(&mut chunks);
        assert!(
            chunks
                .iter()
                .all(|c| c.position_world.iter().all(|v| v.is_finite())
                    && c.rotation_quat.iter().all(|v| v.is_finite()))
        );
        assert!(
            chunks
                .iter()
                .all(|c| c.key.is_none() && c.has_valid_piece_key())
        );
    }

    #[test]
    fn golden_digest_is_pinned_across_pointer_widths() {
        assert_eq!(
            cosmetic_fx_golden_digest(),
            EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_3D,
            "cosmetic FX golden digest mismatch on {}-bit target",
            usize::BITS
        );
    }

    #[test]
    fn pdj1_binary_wire_roundtrips_and_rejects_malformed_or_trailing_bytes() {
        let events = vec![
            FxJournalEvent3d::Damage {
                tick: 12,
                structure: 0x0102_0304_0506_0708,
                piece: 9,
                kind: DamageKind3d::Explosive,
                amount: 450.0,
                position: [1.0, 2.0, -0.5],
                direction: [0.0, 1.0, 0.0],
                source: 77,
            },
            FxJournalEvent3d::BondBroken {
                tick: 13,
                structure: 0x0102_0304_0506_0708,
                bond: 4,
            },
            FxJournalEvent3d::Detached {
                tick: 14,
                structure: 0x0102_0304_0506_0708,
                island: vec![3, 5, 8],
            },
            FxJournalEvent3d::Damage {
                tick: 15,
                structure: 0x0102_0304_0506_0708,
                piece: 2,
                kind: DamageKind3d::Custom(19),
                amount: 25.0,
                position: [0.0, 0.5, 0.0],
                direction: [1.0, 0.0, 0.0],
                source: 1,
            },
            FxJournalEvent3d::Reset {
                tick: 20,
                structure: 0x0102_0304_0506_0708,
            },
        ];
        let encoded = encode_fx_journal_pdj1(&events).unwrap();
        assert_eq!(&encoded[0..4], b"PDJ1");
        assert_eq!(encoded[4], 1);
        let decoded = decode_fx_journal_pdj1(&encoded).unwrap();
        assert_eq!(decoded, events);

        let mut trailing = encoded.clone();
        trailing.push(0xff);
        assert_eq!(
            decode_fx_journal_pdj1(&trailing).unwrap_err().code,
            "destruction.decode_trailing"
        );
        assert_eq!(
            decode_fx_journal_pdj1(&encoded[..encoded.len() - 2])
                .unwrap_err()
                .code,
            "destruction.decode_truncated"
        );
        let mut huge_count = Vec::from(&b"PDJ1\x01"[..]);
        huge_count.extend_from_slice(&4095u32.to_le_bytes());
        assert_eq!(
            decode_fx_journal_pdj1(&huge_count).unwrap_err().code,
            "destruction.decode_count"
        );
    }
}
