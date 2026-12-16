use crate::{Migrations, SaveArchive, SaveError};

/// Portable identifier. A lowercase spelling keeps slot identity stable on case-insensitive disks.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SaveSlot(String);
impl SaveSlot {
    pub fn new(id: impl Into<String>) -> Result<Self, SaveError> {
        let id = id.into();
        if id.is_empty()
            || id.len() > 64
            || !id
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
        {
            return Err(SaveError::Format(
                "slot ID requires 1..64 lowercase ASCII letters, digits, dashes or underscores"
                    .into(),
            ));
        }
        Ok(Self(id))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Generation {
    Primary,
    Backup,
}

/// These bytes form an optimistic concurrency token as well as the exact portable export.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotCopies {
    pub primary: Option<Vec<u8>>,
    pub backup: Option<Vec<u8>>,
    /// These records exceeded the bounded read and are distinct from missing records.
    pub oversized: std::collections::BTreeMap<Generation, u64>,
}
#[derive(Debug)]
pub enum LoadOutcome {
    Empty,
    Primary(SaveArchive),
    Recovered {
        archive: SaveArchive,
        primary_error: SaveError,
    },
}
impl SlotCopies {
    pub(crate) fn comparable(&self) -> Result<(), SaveError> {
        match self.oversized.first_key_value() {
            None => Ok(()),
            Some((&generation, &bytes)) => {
                Err(SaveError::OversizedGeneration { generation, bytes })
            }
        }
    }
    pub fn load(&self, migrations: &Migrations) -> Result<LoadOutcome, SaveError> {
        let error = match self.primary.as_deref() {
            None if self.oversized.contains_key(&Generation::Primary) => {
                SaveError::OversizedGeneration {
                    generation: Generation::Primary,
                    bytes: self.oversized[&Generation::Primary],
                }
            }
            None if self.backup.is_none() => {
                self.comparable()?;
                return Ok(LoadOutcome::Empty);
            }
            None => SaveError::Format("primary save is missing".into()),
            Some(bytes) => match migrations.load(bytes) {
                Ok(save) => return Ok(LoadOutcome::Primary(save)),
                Err(error @ (SaveError::Checksum | SaveError::Format(_) | SaveError::Json(_))) => {
                    error
                }
                Err(other) => return Err(other),
            },
        };
        match self.backup.as_deref() {
            Some(bytes) => Ok(LoadOutcome::Recovered {
                archive: migrations.load(bytes)?,
                primary_error: error,
            }),
            None => Err(error),
        }
    }
}

/// Raw storage operations. Implementations compare the previous primary and publish the primary
/// and backup as one logical write. Browser futures run on the single-threaded JS event loop.
#[allow(async_fn_in_trait)]
pub trait StorageBackend {
    async fn list(&self) -> Result<Vec<SaveSlot>, SaveError>;
    async fn read(&self, slot: &SaveSlot) -> Result<SlotCopies, SaveError>;
    async fn commit(
        &self,
        slot: &SaveSlot,
        observed: &SlotCopies,
        bytes: &[u8],
        rotate: bool,
    ) -> Result<(), SaveError>;
    /// Write a local capture or an imported archive. A broken primary never replaces the last
    /// complete backup. Both generations are protected against writes from a different game
    /// or an older schema or container format.
    async fn save(
        &self,
        slot: &SaveSlot,
        observed: &SlotCopies,
        archive: &SaveArchive,
    ) -> Result<(), SaveError> {
        observed.comparable()?;
        // A write can hide the only recoverable backup even before a later rotation erases it.
        let mut rotate = false;
        for (generation, copy) in [
            (Generation::Primary, &observed.primary),
            (Generation::Backup, &observed.backup),
        ] {
            let Some(bytes) = copy else { continue };
            let old = match SaveArchive::decode(bytes) {
                Ok(old) => old.header,
                Err(SaveError::Checksum | SaveError::Format(_) | SaveError::Json(_)) => continue,
                Err(SaveError::UnsupportedFormat { version, .. }) => {
                    return Err(SaveError::UnsupportedFormat {
                        generation: Some(generation),
                        version,
                    });
                }
                Err(error) => return Err(error),
            };
            if old.game_id != archive.header.game_id {
                return Err(SaveError::WrongGame {
                    generation: Some(generation),
                    expected: archive.header.game_id.clone(),
                    found: old.game_id,
                });
            }
            if old.schema_version > archive.header.schema_version {
                return Err(SaveError::FutureSchema {
                    generation: Some(generation),
                    found: old.schema_version,
                    supported: archive.header.schema_version,
                });
            }
            if generation == Generation::Primary {
                rotate = true;
            }
        }
        let bytes = archive.encode()?;
        self.commit(slot, observed, &bytes, rotate).await
    }
}
