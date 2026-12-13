//! Optional local 2D cosmetic destruction effects seeded from destruction journal events.
//!
//! Mirrors `engine_destruction::journal::{DamageKind, JournalEvent}` and
//! `engine_destruction::material::MaterialPreset` wire-for-wire (`snake_case` tags and variants,
//! transparent `u64`/`u32` IDs) with **zero** dependency on `engine_destruction`, `rapier2d`,
//! `glam`, or `wgpu`.
//!
//! - **Off by default, zero cost when unused:** [`CosmeticFxBudget2d::default`] is disabled, and
//!   a disabled [`CosmeticFxPool2d`] reserves `0` heap bytes and ignores every event.
//! - **Cross-width deterministic & trig-free:** [`FxJournalEvent2d::seed_u64`] hashes fixed-width
//!   event fields identically to 3D; fixed-tick kinematics run in structure-local `f64` 2D metres
//!   (`+X` right, `+Y` up, matching `SideView2d`) using only `+ - * /` and `f32::sqrt` (zero
//!   `sin`/`cos`/`atan2`), projecting to `+Y`-down world pixels only during render emission.
//!   [`CosmeticFxPool2d::state_digest_u64`] is bit-identical on 64-bit native and 32-bit `wasm32`
//!   and invariant to `origin_world_px` (`+0 px` vs `+100,000 px`).
//! - **Feeds existing 2D passes (zero new shaders):**
//!   - [`CosmeticFxPool2d::emit_art_quads`] -> textured sub-cropped [`ArtQuad`] chips for
//!     [`crate::DestructionBatch2d::prepare_art_quads`] and [`crate::rasterize`].
//!   - [`CosmeticFxPool2d::emit_sprites`] -> untextured [`Sprite2d`] chips, buoyant alpha dust
//!     puffs, and additive bloom sparks.
//!   - [`CosmeticFxPool2d::emit_shapes`] -> persistent analytic SDF [`VectorShape2d`] `Circle`
//!     scorch marks & `Capsule` radial crack spokes (plus optional zero-texture transient FX).

use engine_gpu::{BlendMode, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::destruction2d::ArtQuad;
use crate::particles::MAX_PARTICLES_2D;
use crate::renderer::Sprite2d;
use crate::shapes::{MAX_SDF_SHAPES_2D, SdfShapeKind2d, VectorShape2d};
use crate::sort_key::Layer2d;

/// Fixed simulation step for 2D cosmetic destruction effects (`1/60` s).
pub const COSMETIC_FX_2D_TICK_SECONDS: f32 = 1.0 / 60.0;

/// Hard policy cap on live 2D cosmetic shards (`2,048`).
pub const MAX_FX_SHARDS_2D: u32 = 2_048;

/// Hard policy cap on persistent 2D scorch + crack SDF cues (`256 <= MAX_SDF_SHAPES_2D`).
pub const MAX_FX_CUES_2D: u32 = 256;

const _: () = {
    assert!(MAX_FX_CUES_2D <= MAX_SDF_SHAPES_2D);
};

/// What kind of damage an event applies (`engine_destruction::journal::DamageKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DamageKind2d {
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

impl DamageKind2d {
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
pub const FX_JOURNAL_MAGIC_2D: &[u8; 4] = b"PDJ1";
/// Binary format version of `engine_destruction::encode_journal` (`1`).
pub const FX_JOURNAL_FORMAT_VERSION_2D: u8 = 1;
/// Hard policy cap on events per `PDJ1` binary journal (`engine_destruction::MAX_EVENTS = 4096`).
pub const MAX_FX_JOURNAL_EVENTS_2D: u32 = 4096;
/// Hard policy cap on detached island piece IDs (`engine_destruction::MAX_PIECES = 65_536`).
pub const MAX_FX_JOURNAL_ISLAND_PIECES_2D: u32 = 65_536;

/// Structured actionable error returned by [`encode_fx_journal_pdj1`] and [`decode_fx_journal_pdj1`],
/// matching `engine_destruction::Issue` error codes and `AGENTS.md` Rule #9.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FxJournalWireError2d {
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

impl std::fmt::Display for FxJournalWireError2d {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{}] {}: expected {}, got {} ({})",
            self.code, self.path, self.expected, self.got, self.hint
        )
    }
}

impl std::error::Error for FxJournalWireError2d {}

/// Encodes [`FxJournalEvent2d`] items into the exact cross-width little-endian `PDJ1` v1 binary
/// wire format produced by `engine_destruction::encode_journal`.
pub fn encode_fx_journal_pdj1(
    events: &[FxJournalEvent2d],
) -> Result<Vec<u8>, FxJournalWireError2d> {
    let count_u32 = u32::try_from(events.len())
        .ok()
        .filter(|&n| n <= MAX_FX_JOURNAL_EVENTS_2D)
        .ok_or_else(|| FxJournalWireError2d {
            code: "destruction.encode_too_large",
            path: "events".to_owned(),
            expected: format!("at most {MAX_FX_JOURNAL_EVENTS_2D}"),
            got: events.len().to_string(),
            hint: "Split the data across messages.",
        })?;
    let mut out = Vec::with_capacity(9 + events.len().saturating_mul(21));
    out.extend_from_slice(FX_JOURNAL_MAGIC_2D);
    out.push(FX_JOURNAL_FORMAT_VERSION_2D);
    out.extend_from_slice(&count_u32.to_le_bytes());
    for ev in events {
        match ev {
            FxJournalEvent2d::Damage {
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
            FxJournalEvent2d::BondBroken {
                tick,
                structure,
                bond,
            } => {
                out.push(2);
                out.extend_from_slice(&tick.to_le_bytes());
                out.extend_from_slice(&structure.to_le_bytes());
                out.extend_from_slice(&bond.to_le_bytes());
            }
            FxJournalEvent2d::Detached {
                tick,
                structure,
                island,
            } => {
                let island_u32 = u32::try_from(island.len())
                    .ok()
                    .filter(|&n| n <= MAX_FX_JOURNAL_ISLAND_PIECES_2D)
                    .ok_or_else(|| FxJournalWireError2d {
                        code: "destruction.encode_too_large",
                        path: "island".to_owned(),
                        expected: format!("at most {MAX_FX_JOURNAL_ISLAND_PIECES_2D}"),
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
            FxJournalEvent2d::Reset { tick, structure } => {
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
pub fn decode_fx_journal_pdj1(bytes: &[u8]) -> Result<Vec<FxJournalEvent2d>, FxJournalWireError2d> {
    struct Pdj1Reader<'a> {
        bytes: &'a [u8],
        at: usize,
    }
    impl<'a> Pdj1Reader<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], FxJournalWireError2d> {
            let Some(end) = self.at.checked_add(n).filter(|&e| e <= self.bytes.len()) else {
                return Err(FxJournalWireError2d {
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
        fn u8(&mut self) -> Result<u8, FxJournalWireError2d> {
            Ok(self.take(1)?[0])
        }
        fn u16(&mut self) -> Result<u16, FxJournalWireError2d> {
            let s = self.take(2)?;
            Ok(u16::from_le_bytes([s[0], s[1]]))
        }
        fn u32(&mut self) -> Result<u32, FxJournalWireError2d> {
            let s = self.take(4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        }
        fn u64(&mut self) -> Result<u64, FxJournalWireError2d> {
            let s = self.take(8)?;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        }
        fn f32(&mut self) -> Result<f32, FxJournalWireError2d> {
            Ok(f32::from_bits(self.u32()?))
        }
        fn v3(&mut self) -> Result<[f32; 3], FxJournalWireError2d> {
            Ok([self.f32()?, self.f32()?, self.f32()?])
        }
        fn count(
            &mut self,
            cap: u32,
            min_item_bytes: u64,
            field: &'static str,
        ) -> Result<usize, FxJournalWireError2d> {
            let n = self.u32()?;
            let left = u64::try_from(self.bytes.len() - self.at).unwrap_or(u64::MAX);
            let need = u64::from(n).checked_mul(min_item_bytes);
            if n > cap || need.is_none_or(|req| req > left) {
                return Err(FxJournalWireError2d {
                    code: "destruction.decode_count",
                    path: format!("journal.{field}"),
                    expected: format!("at most {cap}, and no more than the bytes left"),
                    got: n.to_string(),
                    hint: "The data is corrupt or from an incompatible build.",
                });
            }
            usize::try_from(n).map_err(|_| FxJournalWireError2d {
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
    if magic != FX_JOURNAL_MAGIC_2D || version != FX_JOURNAL_FORMAT_VERSION_2D {
        return Err(FxJournalWireError2d {
            code: "destruction.decode_header",
            path: "journal".to_owned(),
            expected: "PDJ1 version 1 to 1".to_owned(),
            got: format!("{} version {version}", String::from_utf8_lossy(magic)),
            hint: "Load it with the build that wrote it, or migrate it.",
        });
    }
    let n = r.count(MAX_FX_JOURNAL_EVENTS_2D, 17, "events")?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let tag = r.u8()?;
        let tick = r.u64()?;
        let structure = r.u64()?;
        let ev = match tag {
            1 => {
                let piece = r.u32()?;
                let code = r.u16()?;
                let kind = DamageKind2d::from_code(code).ok_or_else(|| FxJournalWireError2d {
                    code: "destruction.decode_damage_kind",
                    path: "journal.events.kind".to_owned(),
                    expected: "1-5, or a custom kind with the high bit set".to_owned(),
                    got: code.to_string(),
                    hint: "The data is from an incompatible build.",
                })?;
                FxJournalEvent2d::Damage {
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
            2 => FxJournalEvent2d::BondBroken {
                tick,
                structure,
                bond: r.u32()?,
            },
            3 => {
                let len = r.count(MAX_FX_JOURNAL_ISLAND_PIECES_2D, 4, "island")?;
                let mut island = Vec::with_capacity(len);
                for _ in 0..len {
                    island.push(r.u32()?);
                }
                FxJournalEvent2d::Detached {
                    tick,
                    structure,
                    island,
                }
            }
            4 => FxJournalEvent2d::Reset { tick, structure },
            other => {
                return Err(FxJournalWireError2d {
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
        return Err(FxJournalWireError2d {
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
pub enum FxJournalEvent2d {
    /// Damage the server accepted.
    Damage {
        /// Fixed simulation tick.
        tick: u64,
        /// Owning structure (`StructureId`).
        structure: u64,
        /// Hit piece (`PieceId`).
        piece: u32,
        /// Damage kind.
        kind: DamageKind2d,
        /// Damage amount.
        amount: f32,
        /// Hit position in structure-local metres (`[x_m, y_m, 0.0]`, `+Y` up).
        position: [f32; 3],
        /// Hit travel direction (`[dx, dy, dz]`; 2D Studio/MCP Z-clicks send `[0, 0, -1]`).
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

impl FxJournalEvent2d {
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

    /// Deterministic cross-width 64-bit seed hashed from every fixed-width field of the event
    /// (identical byte sequence to `engine_gpu_3d::FxJournalEvent3d::seed_u64`).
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
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialPreset2d {
    /// Heavy, strong in compression, brittle in tension.
    #[default]
    Concrete,
    /// Between concrete and wood.
    Brick,
    /// Heavier and stronger than brick.
    Rock,
    /// Light and splintery.
    Wood,
    /// Sparks rather than dust.
    Metal,
    /// Fragile; many small translucent shards, little dust.
    Glass,
}

impl MaterialPreset2d {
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

    /// Linear RGB dust puff colour for this material.
    #[must_use]
    pub const fn dust_rgb(self) -> [f32; 3] {
        match self {
            Self::Concrete => [0.62, 0.60, 0.57],
            Self::Brick => [0.64, 0.38, 0.28],
            Self::Rock => [0.50, 0.48, 0.45],
            Self::Wood => [0.56, 0.42, 0.28],
            Self::Metal => [0.46, 0.48, 0.52],
            Self::Glass => [0.82, 0.88, 0.94],
        }
    }

    /// RGBA8 tint applied to this material's 2D chips (`Glass` is translucent).
    #[must_use]
    pub const fn chip_rgba8(self) -> [u8; 4] {
        match self {
            Self::Concrete => [218, 214, 206, 255],
            Self::Brick => [232, 152, 122, 255],
            Self::Rock => [196, 190, 180, 255],
            Self::Wood => [210, 162, 106, 255],
            Self::Metal => [180, 186, 198, 255],
            Self::Glass => [220, 240, 255, 168],
        }
    }

    /// `(shards, dust, sparks)` count multipliers in eighths.
    const fn counts_x8(self) -> (u32, u32, u32) {
        match self {
            Self::Concrete | Self::Rock => (8, 8, 2),
            Self::Brick => (8, 10, 2),
            Self::Wood => (10, 4, 0),
            Self::Metal => (4, 2, 10),
            Self::Glass => (14, 2, 3),
        }
    }

    /// Number of radial crack spokes emitted on structural hits (`0` for malleable metal unless explosive).
    const fn crack_spokes(self, kind: DamageKind2d) -> u32 {
        match self {
            Self::Concrete | Self::Brick | Self::Rock => match kind {
                DamageKind2d::Explosive => 4,
                DamageKind2d::Impact | DamageKind2d::Melee => 3,
                DamageKind2d::Bullet => 2,
                DamageKind2d::Debris | DamageKind2d::Custom(_) => 0,
            },
            Self::Glass => match kind {
                DamageKind2d::Explosive | DamageKind2d::Impact => 4,
                DamageKind2d::Bullet | DamageKind2d::Melee => 3,
                DamageKind2d::Debris | DamageKind2d::Custom(_) => 1,
            },
            Self::Wood => match kind {
                DamageKind2d::Explosive | DamageKind2d::Impact | DamageKind2d::Melee => 2,
                DamageKind2d::Bullet | DamageKind2d::Debris | DamageKind2d::Custom(_) => 0,
            },
            Self::Metal => {
                if matches!(kind, DamageKind2d::Explosive) {
                    2
                } else {
                    0
                }
            }
        }
    }
}

/// 2D world placement and material context for ingesting an [`FxJournalEvent2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FxEventContext2d {
    /// Structure origin in 2D world pixels (`+X` right, `+Y` down; `f64` for `+100,000 px` invariance).
    pub origin_world_px: [f64; 2],
    /// Pixels per structure-local metre (`> 0.0`, sanitized to `32.0` if non-finite or `<= 0.0`).
    pub pixels_per_metre: f32,
    /// Material preset of the hit piece, bond, or detached island.
    pub material: MaterialPreset2d,
    /// Optional texel sub-rect `[x, y, w, h]` inside the structure's cached [`crate::Art`].
    /// When `Some` (`w > 0 && h > 0`), spawned chips sub-crop inside this rect for [`CosmeticFxPool2d::emit_art_quads`].
    pub art_crop_src: Option<[u32; 4]>,
    /// Optional structure-local `[x_m, y_m]` (`+Y` up) anchor for `BondBroken` / `Detached`.
    /// When `None`, those positionless events spawn nothing rather than guessing a point.
    pub anchor_local_m: Option<[f32; 2]>,
}

impl Default for FxEventContext2d {
    fn default() -> Self {
        Self {
            origin_world_px: [0.0, 0.0],
            pixels_per_metre: 32.0,
            material: MaterialPreset2d::Concrete,
            art_crop_src: None,
            anchor_local_m: None,
        }
    }
}

#[derive(Deserialize)]
struct CosmeticFxBudget2dRaw {
    enabled: bool,
    max_shards: u32,
    max_dust: u32,
    max_sparks: u32,
    max_cues: u32,
    shard_lifetime_ticks: u32,
    dust_lifetime_ticks: u32,
    spark_lifetime_ticks: u32,
}

/// Caps for 2D cosmetic destruction effects. Disabled by default (`0` bytes reserved).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "CosmeticFxBudget2dRaw")]
pub struct CosmeticFxBudget2d {
    /// Master switch (`false` by default: zero allocations, every event ignored).
    pub enabled: bool,
    /// Live cosmetic chips (`<= MAX_FX_SHARDS_2D`).
    pub max_shards: u32,
    /// Live dust puffs (`<= MAX_PARTICLES_2D`).
    pub max_dust: u32,
    /// Live additive sparks (`<= MAX_PARTICLES_2D`).
    pub max_sparks: u32,
    /// Live persistent scorch + crack cues (`<= MAX_FX_CUES_2D`; oldest FIFO-evicted when full).
    pub max_cues: u32,
    /// Chip lifetime in fixed ticks (`1..=3_600`).
    pub shard_lifetime_ticks: u32,
    /// Dust lifetime in fixed ticks (`1..=3_600`).
    pub dust_lifetime_ticks: u32,
    /// Spark lifetime in fixed ticks (`1..=3_600`).
    pub spark_lifetime_ticks: u32,
}

impl From<CosmeticFxBudget2dRaw> for CosmeticFxBudget2d {
    fn from(raw: CosmeticFxBudget2dRaw) -> Self {
        Self {
            enabled: raw.enabled,
            max_shards: raw.max_shards,
            max_dust: raw.max_dust,
            max_sparks: raw.max_sparks,
            max_cues: raw.max_cues,
            shard_lifetime_ticks: raw.shard_lifetime_ticks,
            dust_lifetime_ticks: raw.dust_lifetime_ticks,
            spark_lifetime_ticks: raw.spark_lifetime_ticks,
        }
        .clamped()
    }
}

impl Default for CosmeticFxBudget2d {
    /// Desktop caps with `enabled: false`, so an unused pool reserves `0` bytes.
    fn default() -> Self {
        let mut b = Self::desktop_webgpu();
        b.enabled = false;
        b
    }
}

impl CosmeticFxBudget2d {
    /// Desktop / WebGPU 2D cosmetic budget (`enabled: true`).
    #[must_use]
    pub const fn desktop_webgpu() -> Self {
        Self {
            enabled: true,
            max_shards: 256,
            max_dust: 256,
            max_sparks: 192,
            max_cues: 48,
            shard_lifetime_ticks: 75,
            dust_lifetime_ticks: 45,
            spark_lifetime_ticks: 22,
        }
    }

    /// WebGL2 / mobile fallback 2D cosmetic budget (`enabled: true`, quartered counts).
    #[must_use]
    pub const fn webgl2_compat() -> Self {
        Self {
            enabled: true,
            max_shards: 64,
            max_dust: 64,
            max_sparks: 48,
            max_cues: 16,
            shard_lifetime_ticks: 50,
            dust_lifetime_ticks: 32,
            spark_lifetime_ticks: 16,
        }
    }

    /// Toggles `enabled` on this budget.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Clamps counts and lifetimes to the 2D render passes' hard policy caps.
    #[must_use]
    pub fn clamped(self) -> Self {
        let max_dust = self.max_dust.min(MAX_PARTICLES_2D);
        Self {
            enabled: self.enabled,
            max_shards: self.max_shards.min(MAX_FX_SHARDS_2D),
            max_dust,
            max_sparks: self
                .max_sparks
                .min(MAX_PARTICLES_2D.saturating_sub(max_dust)),
            max_cues: self.max_cues.min(MAX_FX_CUES_2D),
            shard_lifetime_ticks: self.shard_lifetime_ticks.clamp(1, 3_600),
            dust_lifetime_ticks: self.dust_lifetime_ticks.clamp(1, 3_600),
            spark_lifetime_ticks: self.spark_lifetime_ticks.clamp(1, 3_600),
        }
    }
}

/// Telemetry from [`CosmeticFxPool2d::ingest`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FxIngestReport2d {
    /// Chips spawned.
    pub shards_spawned: u32,
    /// Dust puffs spawned.
    pub dust_spawned: u32,
    /// Sparks spawned.
    pub sparks_spawned: u32,
    /// Persistent scorch / crack cues placed.
    pub cues_spawned: u32,
    /// Spawns dropped because a cap was full.
    pub dropped: u32,
    /// Effects removed by a structure-scoped `Reset` event.
    pub reset_removed: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct FxShard2d {
    structure: u64,
    seq: u32,
    origin_px: [f64; 2],
    ppm: f32,
    offset_m: [f64; 2],
    vel_mps: [f32; 2],
    half_m: [f32; 2],
    rot_rad: f32,
    spin_rad_per_s: f32,
    tint_rgba8: [u8; 4],
    art_src: Option<[u32; 4]>,
    age: u32,
    life: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct FxPuff2d {
    structure: u64,
    origin_px: [f64; 2],
    ppm: f32,
    offset_m: [f64; 2],
    vel_mps: [f32; 2],
    radius_m: f32,
    rot_rad: f32,
    spin_rad_per_s: f32,
    color_rgba: [f32; 4],
    age: u32,
    life: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum FxCueKind2d {
    Scorch {
        radius_m: f32,
    },
    CrackSpoke {
        half_len_m: f32,
        half_thick_m: f32,
        angle_rad: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct FxCue2d {
    structure: u64,
    origin_px: [f64; 2],
    ppm: f32,
    offset_m: [f64; 2],
    kind: FxCueKind2d,
    color_rgba: [f32; 4],
}

/// Fixed-capacity, zero-steady-state-allocation pool of 2D cosmetic destruction effects.
#[derive(Debug, Clone)]
pub struct CosmeticFxPool2d {
    budget: CosmeticFxBudget2d,
    shards: Vec<FxShard2d>,
    dust: Vec<FxPuff2d>,
    sparks: Vec<FxPuff2d>,
    cues: Vec<FxCue2d>,
    tick: u64,
    next_seq: u32,
    events_ingested: u64,
    steady_state_reallocations: u64,
}

impl Default for CosmeticFxPool2d {
    fn default() -> Self {
        Self::new(CosmeticFxBudget2d::default())
    }
}

impl CosmeticFxPool2d {
    /// Creates a 2D cosmetic FX pool for `budget` (clamped to render caps). A disabled budget
    /// reserves `0` bytes.
    #[must_use]
    pub fn new(budget: CosmeticFxBudget2d) -> Self {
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
            cues: Vec::with_capacity(cap(budget.max_cues)),
            tick: 0,
            next_seq: 1,
            events_ingested: 0,
            steady_state_reallocations: 0,
        }
    }

    /// Active (clamped) budget.
    #[must_use]
    pub const fn budget(&self) -> &CosmeticFxBudget2d {
        &self.budget
    }

    /// Whether the pool actively spawns effects.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.budget.enabled
    }

    /// Updates the budget; disabling drops all live effects and releases reserved heap capacity back to `0`.
    pub fn set_budget(&mut self, budget: CosmeticFxBudget2d) {
        let budget = budget.clamped();
        self.budget = budget;
        if !budget.enabled {
            self.shards = Vec::new();
            self.dust = Vec::new();
            self.sparks = Vec::new();
            self.cues = Vec::new();
            return;
        }
        let cap = |n: u32| usize::try_from(n).unwrap_or(0);
        let c_shards = cap(budget.max_shards);
        if self.shards.len() > c_shards {
            self.shards.drain(0..self.shards.len() - c_shards);
        }
        let c_dust = cap(budget.max_dust);
        if self.dust.len() > c_dust {
            self.dust.drain(0..self.dust.len() - c_dust);
        }
        let c_sparks = cap(budget.max_sparks);
        if self.sparks.len() > c_sparks {
            self.sparks.drain(0..self.sparks.len() - c_sparks);
        }
        let c_cues = cap(budget.max_cues);
        if self.cues.len() > c_cues {
            self.cues.drain(0..self.cues.len() - c_cues);
        }
        if self.shards.capacity() < cap(budget.max_shards) {
            self.shards
                .reserve_exact(cap(budget.max_shards) - self.shards.len());
        }
        if self.dust.capacity() < cap(budget.max_dust) {
            self.dust
                .reserve_exact(cap(budget.max_dust) - self.dust.len());
        }
        if self.sparks.capacity() < cap(budget.max_sparks) {
            self.sparks
                .reserve_exact(cap(budget.max_sparks) - self.sparks.len());
        }
        if self.cues.capacity() < cap(budget.max_cues) {
            self.cues
                .reserve_exact(cap(budget.max_cues) - self.cues.len());
        }
    }

    /// Live `(shards, dust, sparks, cues)` counts.
    #[must_use]
    pub fn live_counts(&self) -> [u32; 4] {
        let n = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        [
            n(self.shards.len()),
            n(self.dust.len()),
            n(self.sparks.len()),
            n(self.cues.len()),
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
        b(self.shards.capacity(), std::mem::size_of::<FxShard2d>())
            .saturating_add(b(self.dust.capacity(), std::mem::size_of::<FxPuff2d>()))
            .saturating_add(b(self.sparks.capacity(), std::mem::size_of::<FxPuff2d>()))
            .saturating_add(b(self.cues.capacity(), std::mem::size_of::<FxCue2d>()))
    }

    /// Fixed ticks stepped so far.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Total journal events processed while enabled.
    #[must_use]
    pub const fn events_ingested(&self) -> u64 {
        self.events_ingested
    }

    /// Cumulative steady-state buffer reallocations (`0`).
    #[must_use]
    pub const fn steady_state_reallocations(&self) -> u64 {
        self.steady_state_reallocations
    }

    /// Clears all live effects (e.g. when Play ends) without releasing reserved capacity.
    pub fn clear(&mut self) {
        self.shards.clear();
        self.dust.clear();
        self.sparks.clear();
        self.cues.clear();
    }

    /// Ingests one destruction journal event. Returns an empty report immediately when disabled.
    pub fn ingest(&mut self, event: &FxJournalEvent2d, ctx: &FxEventContext2d) -> FxIngestReport2d {
        let mut report = FxIngestReport2d::default();
        if !self.budget.enabled {
            return report;
        }
        self.events_ingested = self.events_ingested.saturating_add(1);
        if !ctx.origin_world_px[0].is_finite() || !ctx.origin_world_px[1].is_finite() {
            return report;
        }
        let ppm = clean_ppm(ctx.pixels_per_metre);
        let caps_before = self.capacities();
        let mut rng = SplitMix64(event.seed_u64() ^ (u64::from(ctx.material.code()) << 56));
        let structure = event.structure();
        let (ms, md, mk) = ctx.material.counts_x8();

        match event {
            FxJournalEvent2d::Damage {
                kind,
                amount,
                position,
                direction,
                ..
            } => {
                if !position[0].is_finite() || !position[1].is_finite() {
                    return report;
                }
                let at = [position[0], position[1]];
                // 2D Studio/MCP Z-clicks pass `[0, 0, -1]`, whose XY projection is `[0, 0]`;
                // fallback `[0, -1]` gives `back = [0, +1]` (upward spray in `+Y`-up local metres).
                let dir = finite_unit_or_2d([direction[0], direction[1]], [0.0, -1.0]);
                let back = [-dir[0], -dir[1]];
                let (base_s, base_d, base_k, speed) = match kind {
                    DamageKind2d::Melee => (5, 4, 0, 2.8),
                    DamageKind2d::Bullet => (3, 2, 3, 4.2),
                    DamageKind2d::Explosive => (14, 10, 10, 6.2),
                    DamageKind2d::Impact => (8, 6, 2, 3.6),
                    DamageKind2d::Debris => (4, 4, 0, 1.8),
                    DamageKind2d::Custom(_) => (5, 4, 0, 2.8),
                };
                let amount_boost = if amount.is_finite() && *amount > 0.0 {
                    1.0 + (amount.min(10_000.0)).sqrt() * 0.02
                } else {
                    1.0
                };
                let extra_sparks = if matches!(kind, DamageKind2d::Explosive) {
                    5
                } else {
                    0
                };
                self.spawn_shards(
                    &mut rng,
                    &mut report,
                    structure,
                    ctx,
                    ppm,
                    at,
                    back,
                    base_s * ms / 8,
                    speed * amount_boost,
                );
                self.spawn_dust(
                    &mut rng,
                    &mut report,
                    structure,
                    ctx,
                    ppm,
                    at,
                    back,
                    base_d * md / 8,
                );
                self.spawn_sparks(
                    &mut rng,
                    &mut report,
                    structure,
                    ctx,
                    ppm,
                    at,
                    back,
                    base_k * mk / 8 + extra_sparks,
                );
                if matches!(kind, DamageKind2d::Explosive) {
                    let scorch_r = (0.30 + amount_boost * 0.22).clamp(0.25, 1.8);
                    self.push_cue(
                        &mut report,
                        FxCue2d {
                            structure,
                            origin_px: ctx.origin_world_px,
                            ppm,
                            offset_m: [f64::from(at[0]), f64::from(at[1])],
                            kind: FxCueKind2d::Scorch { radius_m: scorch_r },
                            color_rgba: [0.05, 0.04, 0.035, 0.72],
                        },
                    );
                }
                let spokes = ctx.material.crack_spokes(*kind);
                for _ in 0..spokes {
                    let half_len_m = rng.range(0.12, 0.34) * amount_boost.min(2.2);
                    let half_thick_m = rng.range(0.015, 0.032);
                    let angle_rad = rng.range(0.0, std::f32::consts::TAU);
                    self.push_cue(
                        &mut report,
                        FxCue2d {
                            structure,
                            origin_px: ctx.origin_world_px,
                            ppm,
                            offset_m: [f64::from(at[0]), f64::from(at[1])],
                            kind: FxCueKind2d::CrackSpoke {
                                half_len_m,
                                half_thick_m,
                                angle_rad,
                            },
                            color_rgba: [0.07, 0.06, 0.06, 0.82],
                        },
                    );
                }
            }
            FxJournalEvent2d::BondBroken { .. } => {
                if let Some(anchor) = ctx
                    .anchor_local_m
                    .filter(|a| a[0].is_finite() && a[1].is_finite())
                {
                    self.spawn_shards(
                        &mut rng,
                        &mut report,
                        structure,
                        ctx,
                        ppm,
                        anchor,
                        [0.0, 1.0],
                        ms / 8 + 1,
                        1.4,
                    );
                    self.spawn_dust(
                        &mut rng,
                        &mut report,
                        structure,
                        ctx,
                        ppm,
                        anchor,
                        [0.0, 1.0],
                        2 * md / 8 + 1,
                    );
                    if !matches!(ctx.material, MaterialPreset2d::Metal) {
                        self.push_cue(
                            &mut report,
                            FxCue2d {
                                structure,
                                origin_px: ctx.origin_world_px,
                                ppm,
                                offset_m: [f64::from(anchor[0]), f64::from(anchor[1])],
                                kind: FxCueKind2d::CrackSpoke {
                                    half_len_m: rng.range(0.10, 0.24),
                                    half_thick_m: 0.02,
                                    angle_rad: rng.range(0.0, std::f32::consts::TAU),
                                },
                                color_rgba: [0.07, 0.06, 0.06, 0.78],
                            },
                        );
                    }
                }
            }
            FxJournalEvent2d::Detached { island, .. } => {
                if let Some(anchor) = ctx
                    .anchor_local_m
                    .filter(|a| a[0].is_finite() && a[1].is_finite())
                {
                    let n = u32::try_from(island.len().min(16)).unwrap_or(16);
                    self.spawn_dust(
                        &mut rng,
                        &mut report,
                        structure,
                        ctx,
                        ppm,
                        anchor,
                        [0.0, 1.0],
                        (n / 2 + 2) * md / 8 + 1,
                    );
                }
            }
            FxJournalEvent2d::Reset { .. } => {
                let before =
                    self.shards.len() + self.dust.len() + self.sparks.len() + self.cues.len();
                self.shards.retain(|s| s.structure != structure);
                self.dust.retain(|d| d.structure != structure);
                self.sparks.retain(|k| k.structure != structure);
                self.cues.retain(|c| c.structure != structure);
                let after =
                    self.shards.len() + self.dust.len() + self.sparks.len() + self.cues.len();
                report.reset_removed = u32::try_from(before - after).unwrap_or(u32::MAX);
            }
        }
        self.note_reallocations(caps_before);
        report
    }

    /// Advances every live 2D cosmetic effect by one fixed tick ([`COSMETIC_FX_2D_TICK_SECONDS`])
    /// using purely `+ - * /` arithmetic (zero trigonometry, zero allocations).
    pub fn step_tick(&mut self) {
        if !self.budget.enabled {
            return;
        }
        let caps_before = self.capacities();
        self.tick = self.tick.wrapping_add(1);
        let dt = COSMETIC_FX_2D_TICK_SECONDS;
        let tau = std::f32::consts::TAU;

        for s in &mut self.shards {
            s.age = s.age.saturating_add(1);
            s.vel_mps[1] -= 9.81 * dt;
            s.vel_mps[0] *= 0.992;
            s.vel_mps[1] *= 0.992;
            s.offset_m[0] += f64::from(s.vel_mps[0] * dt);
            s.offset_m[1] += f64::from(s.vel_mps[1] * dt);
            s.rot_rad += s.spin_rad_per_s * dt;
            if s.rot_rad >= tau {
                s.rot_rad -= tau;
            } else if s.rot_rad < 0.0 {
                s.rot_rad += tau;
            }
        }
        self.shards.retain(|s| s.age < s.life);

        for d in &mut self.dust {
            d.age = d.age.saturating_add(1);
            d.vel_mps[1] += 0.45 * dt;
            d.vel_mps[0] *= 0.93;
            d.vel_mps[1] *= 0.93;
            d.offset_m[0] += f64::from(d.vel_mps[0] * dt);
            d.offset_m[1] += f64::from(d.vel_mps[1] * dt);
            d.rot_rad += d.spin_rad_per_s * dt;
        }
        self.dust.retain(|d| d.age < d.life);

        for k in &mut self.sparks {
            k.age = k.age.saturating_add(1);
            k.vel_mps[1] -= 6.5 * dt;
            k.vel_mps[0] *= 0.96;
            k.vel_mps[1] *= 0.96;
            k.offset_m[0] += f64::from(k.vel_mps[0] * dt);
            k.offset_m[1] += f64::from(k.vel_mps[1] * dt);
            k.rot_rad += k.spin_rad_per_s * dt;
        }
        self.sparks.retain(|k| k.age < k.life);

        self.note_reallocations(caps_before);
    }

    /// Emits `art_crop_src`-backed cosmetic chips as [`ArtQuad`]s (for
    /// [`crate::DestructionBatch2d::prepare_art_quads`] and [`crate::rasterize`]).
    ///
    /// Piece IDs carry high bit `0x8000_0000` (`cosmetic`), keeping them distinct from
    /// authoritative structural pieces.
    pub fn emit_art_quads(&self, out: &mut Vec<ArtQuad>) -> u32 {
        self.emit_art_quads_relative([0.0, 0.0], out)
    }

    /// Camera-origin-recentered variant of [`Self::emit_art_quads`]: subtracts `render_origin_px`
    /// in `f64` before casting to `f32`, preserving sub-texel identity at `+100 km` (`3,200,000 px`).
    pub fn emit_art_quads_relative(
        &self,
        render_origin_px: [f64; 2],
        out: &mut Vec<ArtQuad>,
    ) -> u32 {
        if !self.budget.enabled {
            return 0;
        }
        let mut emitted = 0u32;
        for s in &self.shards {
            let Some(src) = s.art_src else {
                continue;
            };
            let world_px = local_m_to_world_px(s.origin_px, render_origin_px, s.offset_m, s.ppm);
            let t = ratio(s.age, s.life);
            let fade = if t > 0.75 {
                (1.0 - (t - 0.75) * 4.0).clamp(0.0, 1.0)
            } else {
                1.0
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let alpha = (f32::from(s.tint_rgba8[3]) * fade)
                .round()
                .clamp(0.0, 255.0) as u8;
            if alpha == 0 {
                continue;
            }
            out.push(ArtQuad {
                structure: s.structure,
                piece: 0x8000_0000 | (s.seq & 0x7fff_ffff),
                centre: world_px,
                half: [
                    (s.half_m[0] * s.ppm).max(0.5),
                    (s.half_m[1] * s.ppm).max(0.5),
                ],
                rotation: -s.rot_rad,
                src,
                tint: [s.tint_rgba8[0], s.tint_rgba8[1], s.tint_rgba8[2], alpha],
            });
            emitted = emitted.saturating_add(1);
        }
        emitted
    }

    /// Emits untextured chips (when `include_untextured_shards`), alpha dust puffs, and additive
    /// bloom sparks as batched [`Sprite2d`] quads using `texture` (e.g. a soft radial or `1×1` white slot).
    pub fn emit_sprites(
        &self,
        texture: TextureSlotHandle,
        base_stable_id: u64,
        include_untextured_shards: bool,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        self.emit_sprites_relative(
            [0.0, 0.0],
            texture,
            base_stable_id,
            include_untextured_shards,
            out,
        )
    }

    /// Camera-origin-recentered variant of [`Self::emit_sprites`] (`f64` subtraction before `f32`).
    pub fn emit_sprites_relative(
        &self,
        render_origin_px: [f64; 2],
        texture: TextureSlotHandle,
        base_stable_id: u64,
        include_untextured_shards: bool,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        if !self.budget.enabled {
            return 0;
        }
        let mut emitted = 0u32;
        let mut sid = base_stable_id;
        if include_untextured_shards {
            for s in &self.shards {
                if s.art_src.is_some() {
                    continue;
                }
                let center = local_m_to_world_px(s.origin_px, render_origin_px, s.offset_m, s.ppm);
                let w = (s.half_m[0] * 2.0 * s.ppm).max(1.0);
                let h = (s.half_m[1] * 2.0 * s.ppm).max(1.0);
                let t = ratio(s.age, s.life);
                let fade = if t > 0.75 {
                    (1.0 - (t - 0.75) * 4.0).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let mut sp =
                    Sprite2d::new(texture, [center[0] - w * 0.5, center[1] - h * 0.5], [w, h]);
                sp.layer = Layer2d::ACTORS;
                sp.blend = BlendMode::AlphaBlend;
                sp.rotation_rad = -s.rot_rad;
                sp.tint = [
                    f32::from(s.tint_rgba8[0]) / 255.0,
                    f32::from(s.tint_rgba8[1]) / 255.0,
                    f32::from(s.tint_rgba8[2]) / 255.0,
                    (f32::from(s.tint_rgba8[3]) / 255.0) * fade,
                ];
                sp.stable_id = sid;
                sid = sid.saturating_add(1);
                out.push(sp);
                emitted = emitted.saturating_add(1);
            }
        }
        for d in &self.dust {
            let t = ratio(d.age, d.life);
            let inv = 1.0 - t;
            let alpha = d.color_rgba[3] * inv * inv;
            if alpha <= 0.005 {
                continue;
            }
            let center = local_m_to_world_px(d.origin_px, render_origin_px, d.offset_m, d.ppm);
            let diam = (2.0 * d.radius_m * (1.0 + 1.35 * t) * d.ppm).max(1.5);
            let mut sp = Sprite2d::new(
                texture,
                [center[0] - diam * 0.5, center[1] - diam * 0.5],
                [diam, diam],
            );
            sp.layer = Layer2d::FX;
            sp.blend = BlendMode::AlphaBlend;
            sp.rotation_rad = -d.rot_rad;
            sp.tint = [d.color_rgba[0], d.color_rgba[1], d.color_rgba[2], alpha];
            sp.stable_id = sid;
            sid = sid.saturating_add(1);
            out.push(sp);
            emitted = emitted.saturating_add(1);
        }
        for k in &self.sparks {
            let t = ratio(k.age, k.life);
            let inv = 1.0 - t;
            if inv <= 0.01 {
                continue;
            }
            let center = local_m_to_world_px(k.origin_px, render_origin_px, k.offset_m, k.ppm);
            let len_px = (k.radius_m * 3.2 * k.ppm).max(1.5);
            let thick_px = (k.radius_m * 1.1 * k.ppm).max(1.0);
            let mut sp = Sprite2d::new(
                texture,
                [center[0] - len_px * 0.5, center[1] - thick_px * 0.5],
                [len_px, thick_px],
            );
            sp.layer = Layer2d::FX;
            sp.blend = BlendMode::Additive;
            sp.rotation_rad = -k.rot_rad;
            sp.tint = [
                k.color_rgba[0] * inv,
                k.color_rgba[1] * inv,
                k.color_rgba[2] * inv,
                inv,
            ];
            sp.stable_id = sid;
            sid = sid.saturating_add(1);
            out.push(sp);
            emitted = emitted.saturating_add(1);
        }
        emitted
    }

    /// Emits persistent analytic SDF [`VectorShape2d`] scorch circles & crack capsules
    /// (`Layer2d::PROPS`), plus optional zero-texture transient chips/dust/sparks when
    /// `include_transient_fx` is `true`.
    pub fn emit_shapes(
        &self,
        base_stable_id: u64,
        include_transient_fx: bool,
        out: &mut Vec<VectorShape2d>,
    ) -> u32 {
        self.emit_shapes_relative([0.0, 0.0], base_stable_id, include_transient_fx, out)
    }

    /// Camera-origin-recentered variant of [`Self::emit_shapes`] (`f64` subtraction before `f32`).
    pub fn emit_shapes_relative(
        &self,
        render_origin_px: [f64; 2],
        base_stable_id: u64,
        include_transient_fx: bool,
        out: &mut Vec<VectorShape2d>,
    ) -> u32 {
        if !self.budget.enabled {
            return 0;
        }
        let max_shapes = usize::try_from(MAX_SDF_SHAPES_2D).unwrap_or(1024);
        let mut emitted = 0u32;
        let mut sid = base_stable_id;
        for c in &self.cues {
            if out.len() >= max_shapes {
                break;
            }
            let center = local_m_to_world_px(c.origin_px, render_origin_px, c.offset_m, c.ppm);
            let shape = match c.kind {
                FxCueKind2d::Scorch { radius_m } => {
                    let r_px = (radius_m * c.ppm).max(2.0);
                    let mut sh = VectorShape2d::circle(center, r_px, c.color_rgba);
                    sh.aa_width_px = (r_px * 0.45).max(1.5);
                    sh.layer = Layer2d::PROPS;
                    sh.sort_y = center[1];
                    sh.stable_id = sid;
                    sh
                }
                FxCueKind2d::CrackSpoke {
                    half_len_m,
                    half_thick_m,
                    angle_rad,
                } => {
                    let hl_px = (half_len_m * c.ppm).max(1.5);
                    let ht_px = (half_thick_m * c.ppm).max(0.6);
                    VectorShape2d {
                        kind: SdfShapeKind2d::Capsule,
                        center_px: center,
                        half_extents_px: [hl_px, ht_px],
                        rotation_rad: -angle_rad,
                        param_px: 0.0,
                        stroke_width_px: 0.0,
                        aa_width_px: 1.0,
                        fill_rgba: c.color_rgba,
                        stroke_rgba: [0.0; 4],
                        shadow_rgba: [0.0; 4],
                        shadow_offset_px: [0.0; 2],
                        shadow_blur_px: 0.0,
                        layer: Layer2d::PROPS,
                        blend: BlendMode::AlphaBlend,
                        sort_y: center[1] + 0.01,
                        clip_rect_px: None,
                        stable_id: sid,
                    }
                }
            };
            sid = sid.saturating_add(1);
            out.push(shape);
            emitted = emitted.saturating_add(1);
        }
        if include_transient_fx {
            for d in &self.dust {
                if out.len() >= max_shapes {
                    break;
                }
                let t = ratio(d.age, d.life);
                let inv = 1.0 - t;
                let alpha = d.color_rgba[3] * inv * inv;
                if alpha <= 0.005 {
                    continue;
                }
                let center = local_m_to_world_px(d.origin_px, render_origin_px, d.offset_m, d.ppm);
                let r_px = (d.radius_m * (1.0 + 1.35 * t) * d.ppm).max(1.0);
                let mut sh = VectorShape2d::circle(
                    center,
                    r_px,
                    [d.color_rgba[0], d.color_rgba[1], d.color_rgba[2], alpha],
                );
                sh.aa_width_px = (r_px * 0.5).max(1.0);
                sh.layer = Layer2d::FX;
                sh.stable_id = sid;
                sid = sid.saturating_add(1);
                out.push(sh);
                emitted = emitted.saturating_add(1);
            }
            for k in &self.sparks {
                if out.len() >= max_shapes {
                    break;
                }
                let t = ratio(k.age, k.life);
                let inv = 1.0 - t;
                if inv <= 0.01 {
                    continue;
                }
                let center = local_m_to_world_px(k.origin_px, render_origin_px, k.offset_m, k.ppm);
                let hl = (k.radius_m * 1.8 * k.ppm).max(1.0);
                let ht = (k.radius_m * 0.6 * k.ppm).max(0.6);
                out.push(VectorShape2d {
                    kind: SdfShapeKind2d::Capsule,
                    center_px: center,
                    half_extents_px: [hl, ht],
                    rotation_rad: -k.rot_rad,
                    param_px: 0.0,
                    stroke_width_px: 0.0,
                    aa_width_px: 0.8,
                    fill_rgba: [
                        (k.color_rgba[0] * inv).min(1.0),
                        (k.color_rgba[1] * inv).min(1.0),
                        (k.color_rgba[2] * inv).min(1.0),
                        inv,
                    ],
                    stroke_rgba: [0.0; 4],
                    shadow_rgba: [0.0; 4],
                    shadow_offset_px: [0.0; 2],
                    shadow_blur_px: 0.0,
                    layer: Layer2d::FX,
                    blend: BlendMode::Additive,
                    sort_y: center[1],
                    clip_rect_px: None,
                    stable_id: sid,
                });
                sid = sid.saturating_add(1);
                emitted = emitted.saturating_add(1);
            }
        }
        emitted
    }

    /// Fixed-width cross-platform FNV-1a 64-bit state digest over all structure-local simulation
    /// state (excluding `origin_world_px` so `+0 px` and `+100,000 px` produce identical digests).
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h = Fnv64::new();
        h.u8(u8::from(self.budget.enabled));
        h.u64(self.tick);
        h.u32(self.next_seq);
        h.u64(u64::try_from(self.shards.len()).unwrap_or(u64::MAX));
        for s in &self.shards {
            h.u64(s.structure);
            h.u32(s.seq);
            h.f32(s.ppm);
            for v in s.offset_m {
                h.f64(v);
            }
            for v in s.vel_mps.iter().chain(s.half_m.iter()) {
                h.f32(*v);
            }
            h.f32(s.rot_rad);
            h.f32(s.spin_rad_per_s);
            h.bytes(&s.tint_rgba8);
            match s.art_src {
                Some(r) => {
                    h.u8(1);
                    for c in r {
                        h.u32(c);
                    }
                }
                None => h.u8(0),
            }
            h.u32(s.age);
            h.u32(s.life);
        }
        for list in [&self.dust, &self.sparks] {
            h.u64(u64::try_from(list.len()).unwrap_or(u64::MAX));
            for p in list {
                h.u64(p.structure);
                h.f32(p.ppm);
                for v in p.offset_m {
                    h.f64(v);
                }
                for v in p.vel_mps.iter().chain(p.color_rgba.iter()) {
                    h.f32(*v);
                }
                h.f32(p.radius_m);
                h.f32(p.rot_rad);
                h.f32(p.spin_rad_per_s);
                h.u32(p.age);
                h.u32(p.life);
            }
        }
        h.u64(u64::try_from(self.cues.len()).unwrap_or(u64::MAX));
        for c in &self.cues {
            h.u64(c.structure);
            h.f32(c.ppm);
            for v in c.offset_m {
                h.f64(v);
            }
            match c.kind {
                FxCueKind2d::Scorch { radius_m } => {
                    h.u8(1);
                    h.f32(radius_m);
                }
                FxCueKind2d::CrackSpoke {
                    half_len_m,
                    half_thick_m,
                    angle_rad,
                } => {
                    h.u8(2);
                    h.f32(half_len_m);
                    h.f32(half_thick_m);
                    h.f32(angle_rad);
                }
            }
            for v in c.color_rgba {
                h.f32(v);
            }
        }
        h.finish()
    }

    fn capacities(&self) -> [usize; 4] {
        [
            self.shards.capacity(),
            self.dust.capacity(),
            self.sparks.capacity(),
            self.cues.capacity(),
        ]
    }

    fn note_reallocations(&mut self, before: [usize; 4]) {
        let after = self.capacities();
        for (b, a) in before.into_iter().zip(after) {
            if a != b {
                self.steady_state_reallocations = self.steady_state_reallocations.saturating_add(1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_shards(
        &mut self,
        rng: &mut SplitMix64,
        report: &mut FxIngestReport2d,
        structure: u64,
        ctx: &FxEventContext2d,
        ppm: f32,
        at: [f32; 2],
        bias: [f32; 2],
        count: u32,
        speed: f32,
    ) {
        let cap = usize::try_from(self.budget.max_shards).unwrap_or(0);
        let base_tint = ctx.material.chip_rgba8();
        for _ in 0..count {
            if self.shards.len() >= cap {
                report.dropped = report.dropped.saturating_add(1);
                continue;
            }
            let d = biased_dir_2d(rng, bias, 0.72);
            let v = speed * rng.range(0.45, 1.25);
            let jx = rng.range(-0.08, 0.08);
            let jy = rng.range(-0.08, 0.08);
            let hw = rng.range(0.04, 0.11);
            let hh = if matches!(ctx.material, MaterialPreset2d::Wood) {
                hw * rng.range(0.35, 0.6)
            } else {
                rng.range(0.035, 0.10)
            };
            let art_src = ctx.art_crop_src.and_then(|[cx, cy, cw, ch]| {
                if cw == 0 || ch == 0 {
                    return None;
                }
                let sw = (cw / 3).clamp(1, cw);
                let sh = (ch / 3).clamp(1, ch);
                let ox = rng.below(cw - sw + 1);
                let oy = rng.below(ch - sh + 1);
                Some([cx.saturating_add(ox), cy.saturating_add(oy), sw, sh])
            });
            let life_jitter = rng.below(self.budget.shard_lifetime_ticks / 4 + 1);
            let seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1).max(1);
            self.shards.push(FxShard2d {
                structure,
                seq,
                origin_px: ctx.origin_world_px,
                ppm,
                offset_m: [f64::from(at[0] + jx), f64::from(at[1] + jy)],
                vel_mps: [d[0] * v, d[1] * v + 1.1],
                half_m: [hw, hh],
                rot_rad: rng.range(0.0, std::f32::consts::TAU),
                spin_rad_per_s: rng.range(-9.0, 9.0),
                tint_rgba8: base_tint,
                art_src,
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
        report: &mut FxIngestReport2d,
        structure: u64,
        ctx: &FxEventContext2d,
        ppm: f32,
        at: [f32; 2],
        bias: [f32; 2],
        count: u32,
    ) {
        let cap = usize::try_from(self.budget.max_dust).unwrap_or(0);
        let rgb = ctx.material.dust_rgb();
        for _ in 0..count {
            if self.dust.len() >= cap {
                report.dropped = report.dropped.saturating_add(1);
                continue;
            }
            let d = biased_dir_2d(rng, bias, 0.85);
            let v = rng.range(0.5, 2.2);
            let r = rng.range(0.10, 0.26);
            let life_jitter = rng.below(self.budget.dust_lifetime_ticks / 4 + 1);
            self.dust.push(FxPuff2d {
                structure,
                origin_px: ctx.origin_world_px,
                ppm,
                offset_m: [
                    f64::from(at[0] + rng.range(-0.10, 0.10)),
                    f64::from(at[1] + rng.range(-0.10, 0.10)),
                ],
                vel_mps: [d[0] * v, d[1] * v + 0.3],
                radius_m: r,
                rot_rad: rng.range(0.0, std::f32::consts::TAU),
                spin_rad_per_s: rng.range(-1.5, 1.5),
                color_rgba: [rgb[0], rgb[1], rgb[2], rng.range(0.42, 0.72)],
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
        report: &mut FxIngestReport2d,
        structure: u64,
        ctx: &FxEventContext2d,
        ppm: f32,
        at: [f32; 2],
        bias: [f32; 2],
        count: u32,
    ) {
        let cap = usize::try_from(self.budget.max_sparks).unwrap_or(0);
        for _ in 0..count {
            if self.sparks.len() >= cap {
                report.dropped = report.dropped.saturating_add(1);
                continue;
            }
            let d = biased_dir_2d(rng, bias, 0.55);
            let v = rng.range(3.5, 8.2);
            let r = rng.range(0.035, 0.08);
            let life_jitter = rng.below(self.budget.spark_lifetime_ticks / 3 + 1);
            let spark_rgba = if matches!(ctx.material, MaterialPreset2d::Glass) {
                [0.85, 0.95, 1.0, 1.0]
            } else {
                [1.0, 0.72, 0.22, 1.0]
            };
            self.sparks.push(FxPuff2d {
                structure,
                origin_px: ctx.origin_world_px,
                ppm,
                offset_m: [f64::from(at[0]), f64::from(at[1])],
                vel_mps: [d[0] * v, d[1] * v + 0.9],
                radius_m: r,
                rot_rad: rng.range(0.0, std::f32::consts::TAU),
                spin_rad_per_s: rng.range(-6.0, 6.0),
                color_rgba: spark_rgba,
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

    fn push_cue(&mut self, report: &mut FxIngestReport2d, cue: FxCue2d) {
        let cap = usize::try_from(self.budget.max_cues).unwrap_or(0);
        if cap == 0 {
            report.dropped = report.dropped.saturating_add(1);
            return;
        }
        if self.cues.len() >= cap {
            self.cues.remove(0);
        }
        self.cues.push(cue);
        report.cues_spawned = report.cues_spawned.saturating_add(1);
    }
}

/// Golden digest of [`cosmetic_fx_golden_digest_2d`], pinned identical on 64-bit native and 32-bit `wasm32`.
pub const EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_2D: u64 = 0x717e_4583_1da6_1ce8;

/// Runs a fixed 4-event 2D destruction journal script through a desktop-budget pool for 45 ticks
/// and returns its 64-bit digest (proving cross-width native + `wasm32` determinism).
#[must_use]
pub fn cosmetic_fx_golden_digest_2d() -> u64 {
    let mut pool = CosmeticFxPool2d::new(CosmeticFxBudget2d::desktop_webgpu());
    for (ev, ctx) in golden_script_2d() {
        let _ = pool.ingest(&ev, &ctx);
    }
    for _ in 0..45 {
        pool.step_tick();
    }
    pool.state_digest_u64()
}

fn golden_script_2d() -> Vec<(FxJournalEvent2d, FxEventContext2d)> {
    let ctx = |material, art_crop_src, anchor_local_m| FxEventContext2d {
        origin_world_px: [96.0, 78.0],
        pixels_per_metre: 32.0,
        material,
        art_crop_src,
        anchor_local_m,
    };
    vec![
        (
            FxJournalEvent2d::Damage {
                tick: 10,
                structure: 0x0001_0000_0000_0005,
                piece: 7,
                kind: DamageKind2d::Explosive,
                amount: 900.0,
                position: [0.5, 1.2, 0.0],
                direction: [0.0, 0.0, -1.0], // Studio/MCP Z-click (`XY = [0, 0]`)
                source: 42,
            },
            ctx(MaterialPreset2d::Brick, Some([0, 0, 24, 12]), None),
        ),
        (
            FxJournalEvent2d::Damage {
                tick: 11,
                structure: 0x0002_0000_0000_002a,
                piece: 3,
                kind: DamageKind2d::Bullet,
                amount: 30.0,
                position: [-0.8, 0.9, 0.0],
                direction: [1.0, 0.0, 0.0],
                source: 43,
            },
            ctx(MaterialPreset2d::Metal, None, None),
        ),
        (
            FxJournalEvent2d::BondBroken {
                tick: 12,
                structure: 0x0001_0000_0000_0005,
                bond: 19,
            },
            ctx(
                MaterialPreset2d::Brick,
                Some([8, 4, 16, 8]),
                Some([0.0, 1.8]),
            ),
        ),
        (
            FxJournalEvent2d::Detached {
                tick: 13,
                structure: 0x0002_0000_0000_002a,
                island: vec![7, 8, 9, 12],
            },
            ctx(MaterialPreset2d::Glass, None, Some([0.3, 1.4])),
        ),
    ]
}

fn clean_ppm(ppm: f32) -> f32 {
    if ppm.is_finite() && ppm > 0.0 {
        ppm.clamp(1.0, 4_096.0)
    } else {
        32.0
    }
}

fn local_m_to_world_px(
    origin_px: [f64; 2],
    render_origin_px: [f64; 2],
    offset_m: [f64; 2],
    ppm: f32,
) -> [f32; 2] {
    let scale = f64::from(ppm);
    #[allow(clippy::cast_possible_truncation)]
    let wx = ((origin_px[0] - render_origin_px[0]) + offset_m[0] * scale) as f32;
    #[allow(clippy::cast_possible_truncation)]
    let wy = ((origin_px[1] - render_origin_px[1]) - offset_m[1] * scale) as f32;
    [wx, wy]
}

fn ratio(age: u32, life: u32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let r = age as f32 / life.max(1) as f32;
    r.clamp(0.0, 1.0)
}

fn finite_unit_or_2d(v: [f32; 2], fallback: [f32; 2]) -> [f32; 2] {
    if !v[0].is_finite() || !v[1].is_finite() {
        return fallback;
    }
    let len_sq = v[0] * v[0] + v[1] * v[1];
    if !(len_sq > 1e-12 && len_sq.is_finite()) {
        return fallback;
    }
    let inv = 1.0 / len_sq.sqrt();
    [v[0] * inv, v[1] * inv]
}

/// Trig-free 2D direction biased toward `bias` (`+ - * /` and `sqrt` only).
fn biased_dir_2d(rng: &mut SplitMix64, bias: [f32; 2], spread: f32) -> [f32; 2] {
    let mut r = [0.0f32, 1.0];
    for _ in 0..8 {
        let cx = rng.range(-1.0, 1.0);
        let cy = rng.range(-1.0, 1.0);
        let l = cx * cx + cy * cy;
        if l > 1e-4 && l <= 1.0 {
            let inv = 1.0 / l.sqrt();
            r = [cx * inv, cy * inv];
            break;
        }
    }
    let mixed = [
        bias[0] * (1.0 - spread) + r[0] * spread,
        bias[1] * (1.0 - spread) + r[1] * spread,
    ];
    finite_unit_or_2d(mixed, [0.0, 1.0])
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
        let bits = if v == 0.0 {
            0
        } else if v.is_nan() {
            0x7fc0_0000_u32
        } else {
            v.to_bits()
        };
        self.u32(bits);
    }
    fn f64(&mut self, v: f64) {
        let bits = if v == 0.0 {
            0
        } else if v.is_nan() {
            0x7ff8_0000_0000_0000_u64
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

    #[test]
    fn disabled_by_default_reserves_zero_bytes_and_ignores_events() {
        let mut pool = CosmeticFxPool2d::default();
        assert!(!pool.is_enabled());
        assert_eq!(pool.reserved_bytes(), 0);
        let rep = pool.ingest(
            &FxJournalEvent2d::Damage {
                tick: 1,
                structure: 7,
                piece: 1,
                kind: DamageKind2d::Explosive,
                amount: 500.0,
                position: [0.0, 1.0, 0.0],
                direction: [0.0, 0.0, -1.0],
                source: 1,
            },
            &FxEventContext2d::default(),
        );
        assert_eq!(rep, FxIngestReport2d::default());
        pool.step_tick();
        assert_eq!(pool.tick(), 0);
        assert_eq!(pool.live_counts(), [0, 0, 0, 0]);
        assert_eq!(pool.reserved_bytes(), 0);
    }

    #[test]
    fn wire_json_matches_engine_destruction_and_deserialized_budget_clamps_caps() {
        let dmg_json = r#"{
            "event": "damage",
            "tick": 15,
            "structure": 99,
            "piece": 4,
            "kind": {"custom": 12},
            "amount": 45.0,
            "position": [1.0, 2.0, 0.0],
            "direction": [0.0, 0.0, -1.0],
            "source": 7
        }"#;
        let ev: FxJournalEvent2d = serde_json::from_str(dmg_json).unwrap();
        assert_eq!(ev.structure(), 99);
        let rt: FxJournalEvent2d =
            serde_json::from_str(&serde_json::to_string(&ev).unwrap()).unwrap();
        assert_eq!(rt, ev);

        for (raw, expected) in [
            (r#""concrete""#, MaterialPreset2d::Concrete),
            (r#""brick""#, MaterialPreset2d::Brick),
            (r#""rock""#, MaterialPreset2d::Rock),
            (r#""wood""#, MaterialPreset2d::Wood),
            (r#""metal""#, MaterialPreset2d::Metal),
            (r#""glass""#, MaterialPreset2d::Glass),
        ] {
            let parsed: MaterialPreset2d = serde_json::from_str(raw).unwrap();
            assert_eq!(parsed, expected);
        }

        let huge_budget: CosmeticFxBudget2d = serde_json::from_str(
            r#"{"enabled":true,"max_shards":4294967295,"max_dust":4294967295,"max_sparks":4294967295,"max_cues":4294967295,"shard_lifetime_ticks":0,"dust_lifetime_ticks":999999,"spark_lifetime_ticks":0}"#,
        )
        .unwrap();
        assert!(huge_budget.max_shards <= MAX_FX_SHARDS_2D);
        assert!(huge_budget.max_dust <= MAX_PARTICLES_2D);
        assert!(huge_budget.max_sparks <= MAX_PARTICLES_2D);
        assert!(huge_budget.max_cues <= MAX_FX_CUES_2D);
        assert_eq!(huge_budget.shard_lifetime_ticks, 1);
        assert_eq!(huge_budget.dust_lifetime_ticks, 3_600);
        assert_eq!(huge_budget.spark_lifetime_ticks, 1);
    }

    #[test]
    fn golden_digest_origin_invariance_structure_scoped_reset_and_pass_emission() {
        let got = cosmetic_fx_golden_digest_2d();
        assert_eq!(
            got, EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_2D,
            "2D cosmetic FX golden digest 0x{got:016x} != expected 0x{EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_2D:016x}"
        );

        // +100,000 px world origin produces bit-identical state digest and zero steady-state reallocs.
        let mut near_pool = CosmeticFxPool2d::new(CosmeticFxBudget2d::desktop_webgpu());
        let mut far_pool = CosmeticFxPool2d::new(CosmeticFxBudget2d::desktop_webgpu());
        for (ev, mut ctx) in golden_script_2d() {
            near_pool.ingest(&ev, &ctx);
            ctx.origin_world_px[0] += 100_000.0;
            ctx.origin_world_px[1] -= 100_000.0;
            far_pool.ingest(&ev, &ctx);
        }
        for _ in 0..10 {
            near_pool.step_tick();
            far_pool.step_tick();
        }
        assert_eq!(near_pool.state_digest_u64(), far_pool.state_digest_u64());
        assert_eq!(near_pool.steady_state_reallocations(), 0);

        let mut art_quads = Vec::new();
        let mut sprites = Vec::new();
        let mut shapes = Vec::new();
        assert!(near_pool.emit_art_quads(&mut art_quads) > 0);
        assert!(near_pool.emit_sprites(TextureSlotHandle::invalid(), 100, true, &mut sprites) > 0);
        assert!(near_pool.emit_shapes(500, false, &mut shapes) > 0);
        assert!(art_quads.iter().all(|q| (q.piece & 0x8000_0000) != 0));

        // Reset on structure 5 evicts ONLY structure 5 while preserving structure 42 (0x2a).
        let rep = near_pool.ingest(
            &FxJournalEvent2d::Reset {
                tick: 30,
                structure: 0x0001_0000_0000_0005,
            },
            &FxEventContext2d::default(),
        );
        assert!(rep.reset_removed > 0);
        assert!(near_pool.live_counts().iter().any(|&c| c > 0));
        let rep2 = near_pool.ingest(
            &FxJournalEvent2d::Reset {
                tick: 31,
                structure: 0x0002_0000_0000_002a,
            },
            &FxEventContext2d::default(),
        );
        assert!(rep2.reset_removed > 0);
        assert_eq!(near_pool.live_counts(), [0, 0, 0, 0]);
        assert_eq!(near_pool.steady_state_reallocations(), 0);
    }

    #[test]
    fn pdj1_binary_wire_roundtrips_all_events_and_rejects_malformed_or_trailing_bytes() {
        let events: Vec<FxJournalEvent2d> = golden_script_2d()
            .into_iter()
            .map(|(ev, _)| ev)
            .chain(std::iter::once(FxJournalEvent2d::Damage {
                tick: 99,
                structure: 0x1234_5678_9abc_def0,
                piece: 11,
                kind: DamageKind2d::Custom(42),
                amount: 125.5,
                position: [1.25, 2.5, 0.0],
                direction: [0.0, 0.0, -1.0],
                source: 77,
            }))
            .chain(std::iter::once(FxJournalEvent2d::Reset {
                tick: 100,
                structure: 0x1234_5678_9abc_def0,
            }))
            .collect();
        let bytes = encode_fx_journal_pdj1(&events).expect("PDJ1 encode must succeed");
        assert_eq!(&bytes[0..4], b"PDJ1");
        assert_eq!(bytes[4], 1);
        let decoded = decode_fx_journal_pdj1(&bytes).expect("PDJ1 decode must roundtrip");
        assert_eq!(decoded, events);

        // Trailing byte must fail with destruction.decode_trailing.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert_eq!(
            decode_fx_journal_pdj1(&trailing).unwrap_err().code,
            "destruction.decode_trailing"
        );
        // Truncated slice must fail cleanly.
        assert_eq!(
            decode_fx_journal_pdj1(&bytes[..bytes.len() - 3])
                .unwrap_err()
                .code,
            "destruction.decode_truncated"
        );
        // Huge claimed event count without backing bytes must fail before allocating!
        let mut huge_count = Vec::from(&b"PDJ1\x01"[..]);
        huge_count.extend_from_slice(&4000u32.to_le_bytes());
        assert_eq!(
            decode_fx_journal_pdj1(&huge_count).unwrap_err().code,
            "destruction.decode_count"
        );
        // Bad magic/version must fail with destruction.decode_header.
        assert_eq!(
            decode_fx_journal_pdj1(b"BAD!\x01\x00\x00\x00\x00")
                .unwrap_err()
                .code,
            "destruction.decode_header"
        );
    }
}
