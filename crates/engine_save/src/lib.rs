//! Portable progress snapshots for a game. Preferences use `engine_core::storage::LocalStorage`.
#![forbid(unsafe_code)]

mod archive;
pub use archive::{MAX_SAVE_BYTES, SaveArchive, SaveHeader, Thumbnail};
mod migrations;
pub use migrations::Migrations;

use serde::{Deserialize, Serialize};
use serde_json::Value;
mod slots;
pub use slots::{Generation, LoadOutcome, SaveSlot, SlotCopies, StorageBackend};
#[cfg(not(target_family = "wasm"))]
mod native;
#[cfg(not(target_family = "wasm"))]
pub use native::NativeSlots;

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod web;
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub use web::IndexedDbSlots;

use std::collections::BTreeMap;
use thiserror::Error;

fn generation_prefix(generation: Option<Generation>) -> &'static str {
    match generation {
        Some(Generation::Primary) => "primary generation: ",
        Some(Generation::Backup) => "backup generation: ",
        None => "",
    }
}

#[derive(Debug, Error)]
pub enum SaveError {
    #[error(
        "{generation:?} generation exceeds the bounded read ({bytes} bytes); export the intact generation to a fresh slot"
    )]
    OversizedGeneration { generation: Generation, bytes: u64 },
    #[error("invalid progress snapshot: {0}")]
    Format(String),
    #[error("save checksum mismatch")]
    Checksum,
    #[error(
        "{}unsupported save format version {version}",
        generation_prefix(*.generation)
    )]
    UnsupportedFormat {
        /// The copy blocking a slot write. Absent for archive validation and loads.
        generation: Option<Generation>,
        version: u32,
    },
    #[error(
        "{}progress schema {found} is newer than supported schema {supported}",
        generation_prefix(*.generation)
    )]
    FutureSchema {
        /// The copy blocking a slot write. Absent for archive validation and loads.
        generation: Option<Generation>,
        found: u32,
        supported: u32,
    },
    #[error("no migration from schema {0} to its successor")]
    MissingMigration(u32),
    #[error("migration from schema {from} failed: {message}")]
    Migration { from: u32, message: String },
    #[error("{}expected game {expected}, found {found}", generation_prefix(*.generation))]
    WrongGame {
        /// The copy blocking a slot write. Absent for archive validation and loads.
        generation: Option<Generation>,
        expected: String,
        found: String,
    },
    #[error("progress changed since this slot was read")]
    Conflict,
    #[error("storage: {0}")]
    Storage(String),
    #[error("JSON: {0}")]
    Json(#[from] serde_json::Error),
}

pub type ComponentState = BTreeMap<String, Value>;
pub type AreaDeltas = BTreeMap<String, BTreeMap<String, AreaDelta>>;

/// Full reflected state for a changed or newly created persistent entity. Removed IDs are
/// tombstones that survive unloading their base scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum EntityChange {
    Removed,
    Set { components: ComponentState },
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AreaDelta {
    pub entities: BTreeMap<u64, EntityChange>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldSnapshot {
    /// Fixed simulation tick. Serialize in decimal so browser clients preserve all bits.
    #[serde(with = "decimal")]
    pub ticks: u64,
    pub active_area: String,
    /// Persistent game-owned state, including deterministic RNG state when required.
    pub state: Value,
    /// Authored area ID, then logical scene path. Never persist runtime ECS handles here.
    pub areas: AreaDeltas,
}
impl WorldSnapshot {
    pub fn digest(&self) -> Result<String, SaveError> {
        let bytes = engine_core::digest::canonical_bytes(serde_json::to_value(self)?)?;
        Ok(engine_core::digest::sha256_hex(&bytes))
    }
}
mod decimal {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};
    pub fn serialize<S: Serializer>(value: &u64, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_str(value)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<u64, D::Error> {
        let text = String::deserialize(de)?;
        let value: u64 = text.parse().map_err(D::Error::custom)?;
        if text != value.to_string() {
            return Err(D::Error::custom("noncanonical decimal tick"));
        }
        Ok(value)
    }
}
