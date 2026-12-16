use crate::{SaveArchive, SaveError, WorldSnapshot};
use std::collections::BTreeMap;

type Step = fn(&mut WorldSnapshot) -> Result<(), String>;
/// Per-game adjacent schema transforms. Loading migrates a private copy, leaving slot bytes intact.
pub struct Migrations {
    game_id: String,
    version: u32,
    steps: BTreeMap<u32, Step>,
}
impl Migrations {
    pub fn new(game_id: impl Into<String>, version: u32) -> Self {
        Self {
            game_id: game_id.into(),
            version,
            steps: BTreeMap::new(),
        }
    }
    pub fn register(&mut self, from: u32, step: Step) -> Result<(), SaveError> {
        if from >= self.version || self.steps.contains_key(&from) {
            return Err(SaveError::Format(format!(
                "invalid or duplicate migration from schema {from}"
            )));
        }
        self.steps.insert(from, step);
        Ok(())
    }
    pub fn load(&self, bytes: &[u8]) -> Result<SaveArchive, SaveError> {
        let mut archive = SaveArchive::decode(bytes)?;
        if archive.header.game_id != self.game_id {
            return Err(SaveError::WrongGame {
                generation: None,
                expected: self.game_id.clone(),
                found: archive.header.game_id,
            });
        }
        if archive.header.schema_version > self.version {
            return Err(SaveError::FutureSchema {
                generation: None,
                found: archive.header.schema_version,
                supported: self.version,
            });
        }
        while archive.header.schema_version < self.version {
            let from = archive.header.schema_version;
            let step = self
                .steps
                .get(&from)
                .ok_or(SaveError::MissingMigration(from))?;
            step(&mut archive.world).map_err(|message| SaveError::Migration { from, message })?;
            archive.header.schema_version += 1;
        }
        Ok(archive)
    }
}
