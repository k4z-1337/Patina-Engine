//! Permission tiers for commands, shared by Studio, MCP and the tests (ADR-0014 (e)).
//!
//! Each command declares a tier. `read` changes nothing. `write` changes a document or shared
//! session. `destructive` removes or rewrites work or breaks a map lease. `execute` runs code.
//! ADR-0014 records which commands are destructive.
//!
//! Until proposals exist (ADR-0014 Phase 3), a destructive command runs under the same launch
//! grant as a write; the tier is declared, reported with each result and audited, and MCP
//! clients see it as `destructiveHint`.

use serde::{Deserialize, Serialize};

/// A command's permission tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Read,
    Write,
    Destructive,
    Execute,
}

impl Tier {
    /// The tier's stable spelling, as results, audit entries and docs give it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Destructive => "destructive",
            Self::Execute => "execute",
        }
    }
}

/// A destructive command: its stable ID and what it does, for docs and audits.
pub struct DestructiveCommand {
    pub id: &'static str,
    pub description: &'static str,
}

/// Today's destructive commands (ADR-0014 (e), as Peter accepted it in hub #2995; restoring an
/// upgrade added by his ruling in hub #2999). Restoring an upgrade is the ADR's "overwriting a
/// file": it writes the backed-up originals over the project's files. No save is: every save
/// writes only its own document and refuses a file changed on disk since it was read.
/// `debug_pin.trash` added by Peter's ruling in hub #4836: destructive on both doors equally,
/// as information and audit, under the same write grant.
pub const DESTRUCTIVE_COMMANDS: &[DestructiveCommand] = &[
    DestructiveCommand {
        id: "debug_pin.trash",
        description: "Moves a local DBG-* debug pin to its session's Trash (the Comments dock's Move to Trash). Restore or Undo brings it back.",
    },
    DestructiveCommand {
        id: "entity.delete",
        description: "Deletes an entity from the open map (a scene edit; Studio's Delete). entities.delete, which deletes a list at once, carries this tier.",
    },
    DestructiveCommand {
        id: "file.trash",
        description: "Moves a project file to Trash (the Files panel's Trash).",
    },
    DestructiveCommand {
        id: "project.upgrade.apply",
        description: "Rewrites project files to the current format, with a backup (Project upgrade's Apply).",
    },
    DestructiveCommand {
        id: "project.upgrade.restore",
        description: "Writes an upgrade's backed-up originals back over the project's files (Project upgrade's Restore).",
    },
    DestructiveCommand {
        id: "session.lease.break",
        description: "Ends the observed map lease without transferring ownership. The map and its undo history stay unchanged.",
    },
    DestructiveCommand {
        id: "sound_loop.discard",
        description: "Discards unsaved loop points and the hosted draft's own recovery copy. A clean draft without an owned copy stays open. The saved track and metadata stay unchanged.",
    },
];

/// What destructive command `id` does, for Studio and docs: `None` when `id` is not destructive.
#[must_use]
pub fn description(id: &str) -> Option<&'static str> {
    DESTRUCTIVE_COMMANDS
        .iter()
        .find(|c| c.id == id)
        .map(|c| c.description)
}

/// The tier of the command with stable ID `id` that is known to change something: destructive
/// when [`DESTRUCTIVE_COMMANDS`] lists it, otherwise write.
#[must_use]
pub fn of_change(id: &str) -> Tier {
    if DESTRUCTIVE_COMMANDS.iter().any(|c| c.id == id) {
        Tier::Destructive
    } else {
        Tier::Write
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Moving a debug pin to Trash is destructive on every door (Peter, hub #4836), and its
    /// way back is not.
    #[test]
    fn debug_pin_trash_is_destructive() {
        assert_eq!(of_change("debug_pin.trash"), Tier::Destructive);
        assert!(description("debug_pin.trash").is_some_and(|d| d.contains("Trash")));
        for id in [
            "debug_pin.create",
            "debug_pin.create_live",
            "debug_pin.edit",
            "debug_pin.restore",
            "debug_pin.undo",
            "debug_pin.redo",
        ] {
            assert_eq!(of_change(id), Tier::Write, "{id}");
        }
        let ids: Vec<_> = DESTRUCTIVE_COMMANDS.iter().map(|c| c.id).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        assert_eq!(ids, sorted, "the list stays alphabetical");
    }
}
