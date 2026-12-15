//! Studio hosts the shared live session for one of its maps (ADR-0014 Phase 2).
//!
//! While Studio shares a map, agents that start `patina-mcp --stdio` on the project attach to
//! Studio instead of opening a copy of their own. Their requests are answered on Studio's UI
//! thread against the map Studio holds, through the same commands and the same history Studio's
//! own edits use ([`engine_mcp::embed`]): an agent's edit is in Studio's map at once and in its
//! Undo History under the agent's name, and an `expected_revision` that Studio's own edit made
//! stale is refused, naming `studio`.
//!
//! Sharing is the person's decision. An agent cannot start or stop it; that is a security
//! boundary, not a missing tool. Sharing ends when the person stops it, closes the window, or
//! no longer holds the shared map (another map opened in its place, or its tab closed).
use crate::state::{LogLevel, StudioState};
use engine_mcp::{
    Permissions,
    embed::{EmbeddedHost, LentMap, PumpReport},
};
use engine_scene::ChangeKind;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

/// How long one pump may keep Studio's UI thread, and how many requests it answers at most,
/// before Studio draws a frame again.
const PUMP_BUDGET: Duration = Duration::from_millis(4);
const PUMP_MAX: u32 = 32;

/// The session Studio hosts while it shares.
pub(crate) struct Sharing {
    host: EmbeddedHost,
    /// The shared map, as Studio held it when sharing started.
    map: PathBuf,
    /// The origin of the shared map's history ([`engine_scene::UndoStack::origin`]): a map
    /// reloaded or discarded at the same path has a new history, and agents are not editing it.
    origin: u64,
    /// The map's project-relative path, `/`-separated.
    relative: String,
    /// Requests were still waiting when the last pump ended.
    more: bool,
}

/// What Studio shares, for its panels and for MCP's readers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharingStatus {
    /// The shared map, project-relative and `/`-separated.
    pub map: String,
}

/// Whether `a` and `b` name the same file: the same spelling, or the same file resolved.
fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

impl StudioState {
    /// Starts sharing the open map with agents on this computer. `wake` is called, from another
    /// thread, when agent requests arrive: the window should then call
    /// [`Self::pump_shared_session`] on its UI thread. The session folder is the user's own
    /// unless `session_dir` names one; sharing again from the Command Palette or the History
    /// panel uses the same folder.
    ///
    /// # Errors
    /// Refused, with nothing changed, when Studio already shares; when no project is open or
    /// the map is not saved inside it; or when another program holds the project for writing
    /// (an agent's `patina-mcp --stdio --write` session, a `patina-mcp --host`, or another
    /// Studio window sharing it). The message says what to do.
    pub fn start_sharing(
        &mut self,
        session_dir: Option<&Path>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<(), String> {
        let refused = |studio: &mut Self, words: String| {
            studio.last_error_banner = Some(words.clone());
            studio.log(LogLevel::Warn, words.clone());
            Err(words)
        };
        if let Some(s) = &self.sharing {
            let words = format!("Studio already shares `{}`.", s.relative);
            return refused(self, words);
        }
        let Some(root) = self
            .files
            .project_root
            .as_ref()
            .and_then(|r| r.canonicalize().ok())
        else {
            let words = "Open a project before sharing a map with agents.".to_owned();
            return refused(self, words);
        };
        let relative = self
            .scene_path
            .canonicalize()
            .ok()
            .and_then(|map| map.strip_prefix(&root).ok().map(Path::to_owned));
        let Some(relative) = relative else {
            let words = "Save the map inside the project before sharing it with agents.".to_owned();
            return refused(self, words);
        };
        let writer = match engine_scene::project::take_writer_lock(&root) {
            Ok(w) => w,
            Err(e) => {
                let words = format!(
                    "Cannot share: another program holds this project for writing ({e}). It is an \
                     agent's `patina-mcp --stdio --write` session, a `patina-mcp --host`, or \
                     another Studio window sharing it; stop it, then share again."
                );
                return refused(self, words);
            }
        };
        let grant = Permissions {
            write: true,
            execute: true,
        };
        let host = match EmbeddedHost::start(&root, &relative, writer, grant, session_dir, wake) {
            Ok(h) => h,
            Err(e) => {
                let words = format!("Cannot share: {} {}", e.error.message, e.error.hint);
                return refused(self, words);
            }
        };
        let relative = relative.to_string_lossy().replace('\\', "/");
        self.session_dir = session_dir.map(Path::to_path_buf);
        self.log(
            LogLevel::Info,
            format!(
                "Sharing `{relative}` with agents on this computer: `patina-mcp --stdio` on this project now joins Studio."
            ),
        );
        self.last_error_banner = None;
        self.sharing = Some(Sharing {
            host,
            map: self.scene_path.clone(),
            origin: self.undo.origin(),
            relative,
            more: false,
        });
        Ok(())
    }

    /// Sets what wakes Studio's window when agent requests arrive, for sharing started from
    /// the Command Palette.
    pub fn set_session_wake(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.session_wake = Some(wake);
    }

    /// The Command Palette's "Share Map with Agents / Stop Sharing": stops sharing when Studio
    /// shares, else shares the open map in the user's session folder. A refusal is on the
    /// banner and in the Console.
    pub fn toggle_sharing(&mut self) {
        // A share whose map Studio no longer holds has already ended: the command shares the
        // map open now.
        self.end_sharing_if_map_gone();
        if self.sharing.is_some() {
            self.stop_sharing();
        } else {
            let wake = self.session_wake.clone().unwrap_or_else(|| Arc::new(|| {}));
            let dir = self.session_dir.clone();
            let _ = self.start_sharing(dir.as_deref(), wake);
        }
    }

    /// Stops sharing: connected agents are told the session has gone, and the project's
    /// writer lock is let go. Nothing happens when Studio does not share.
    pub fn stop_sharing(&mut self) {
        if let Some(sharing) = self.sharing.take() {
            drop(sharing.host.stop());
            self.log(
                LogLevel::Info,
                format!("Stopped sharing `{}` with agents.", sharing.relative),
            );
        }
    }

    /// Whether Studio still holds the shared map, with the history agents are editing, active
    /// or in a map tab. Another spelling of the same file counts, and is remembered so the next
    /// check is a plain comparison.
    fn holds_shared_map(&mut self) -> bool {
        let Some(sharing) = self.sharing.as_mut() else {
            return false;
        };
        let origin = sharing.origin;
        let held = std::iter::once((&self.scene_path, self.undo.origin()))
            .chain(
                self.parked_maps
                    .values()
                    .map(|tab| (&tab.scene_path, tab.undo.origin())),
            )
            .filter(|(_, o)| *o == origin)
            .map(|(path, _)| path);
        if held.clone().any(|path| *path == sharing.map) {
            return true;
        }
        if let Some(path) = held.into_iter().find(|path| same_file(path, &sharing.map)) {
            sharing.map = path.clone();
            return true;
        }
        false
    }

    /// Stops sharing when Studio no longer holds the shared map: it opened another map in its
    /// place, saved it under another name, closed its tab, reloaded or discarded it (a new
    /// history at the same path), or opened another project. Agents are
    /// told the session has gone, and the banner says why. Called every frame.
    pub fn end_sharing_if_map_gone(&mut self) {
        if self.sharing.is_some() && !self.holds_shared_map() {
            self.end_sharing_of_map_gone();
        }
    }

    fn end_sharing_of_map_gone(&mut self) {
        let Some(map) = self.sharing.as_ref().map(|s| s.relative.clone()) else {
            return;
        };
        self.stop_sharing();
        self.last_error_banner = Some(format!(
            "Stopped sharing `{map}`: Studio no longer holds the map agents were editing (closed, replaced or reloaded). Share it again to let agents back in."
        ));
    }

    /// What Studio shares, if it shares.
    pub fn sharing_status(&self) -> Option<SharingStatus> {
        self.sharing.as_ref().map(|s| SharingStatus {
            map: s.relative.clone(),
        })
    }

    /// Whether agent requests were still waiting when the last pump ended: pump again soon.
    pub fn shared_session_has_more(&self) -> bool {
        self.sharing.as_ref().is_some_and(|s| s.more)
    }

    /// Answers waiting agent requests against the shared map, on Studio's UI thread, and brings
    /// Studio's view up to date with what they changed. The shared map is lent wherever Studio
    /// holds it: the active map, or one in another tab. When Studio no longer holds it, sharing
    /// stops and the banner says why. `None` when Studio does not share.
    pub fn pump_shared_session(&mut self) -> Option<PumpReport> {
        // A map reloaded at the same path must not be lent as the one agents were editing.
        self.end_sharing_if_map_gone();
        let sharing = self.sharing.as_mut()?;
        let active = same_file(&self.scene_path, &sharing.map);
        let report = if active {
            sharing.host.pump(
                LentMap {
                    doc: &mut self.doc,
                    history: &mut self.undo,
                    registry: &mut self.registry,
                    prefabs: &mut self.prefabs,
                    known: &mut self.known_maps,
                    scene_path: &self.scene_path,
                },
                PUMP_BUDGET,
                PUMP_MAX,
            )
        } else if let Some(tab) = self
            .parked_maps
            .values_mut()
            .find(|t| same_file(&t.scene_path, &sharing.map))
        {
            sharing.host.pump(
                LentMap {
                    doc: &mut tab.doc,
                    history: &mut tab.undo,
                    registry: &mut self.registry,
                    prefabs: &mut self.prefabs,
                    known: &mut self.known_maps,
                    scene_path: &tab.scene_path,
                },
                PUMP_BUDGET,
                PUMP_MAX,
            )
        } else {
            // Not held any more: the pump lends nothing and says so.
            sharing.host.pump(
                LentMap {
                    doc: &mut self.doc,
                    history: &mut self.undo,
                    registry: &mut self.registry,
                    prefabs: &mut self.prefabs,
                    known: &mut self.known_maps,
                    scene_path: &self.scene_path,
                },
                PUMP_BUDGET,
                PUMP_MAX,
            )
        };
        sharing.more = report.more;
        if report.closed {
            self.end_sharing_of_map_gone();
            return Some(report);
        }
        self.after_foreign_change(&report, active);
        Some(report)
    }

    /// Brings Studio up to date with what agents changed in a pump: a recovered map is adopted,
    /// a selection that no longer exists is cleared, validation catches up, a stale Undo History
    /// prompt is dropped, and the Console names each change and who made it.
    fn after_foreign_change(&mut self, report: &PumpReport, active: bool) {
        if report.foreign.is_empty() && !report.saved {
            return;
        }
        let label = |studio: &Self, entry: u64| {
            studio
                .undo
                .entries()
                .chain(studio.undo.redo_entries())
                .find(|e| e.id == entry)
                .map(|e| e.label.to_owned())
        };
        let mut lines = Vec::new();
        let mut recovered = false;
        for change in &report.foreign {
            let what = if active {
                label(self, change.entry)
            } else {
                None
            }
            .unwrap_or_else(|| format!("entry {}", change.entry));
            recovered |= what == engine_scene::RecoverMapCommand::LABEL;
            let verb = match change.kind {
                ChangeKind::Edit => "",
                ChangeKind::Undo => "Undo: ",
                ChangeKind::Redo => "Redo: ",
            };
            let actor = change.actor.as_deref().unwrap_or("an agent");
            lines.push(format!("{actor}: {verb}{what}"));
        }
        // A cascade that moved a recovery entry replaces the whole map (the empty path) under
        // another entry's name.
        recovered |= report.touched.iter().any(String::is_empty)
            && self
                .undo
                .entries()
                .chain(self.undo.redo_entries())
                .any(|e| e.label == engine_scene::RecoverMapCommand::LABEL);
        if active {
            if recovered {
                self.adopt_replaced_map();
            }
            if let Some(sel) = self.selected_entity
                && !self.doc.entities.contains_key(&sel)
            {
                self.secondary_selection.clear();
                self.selected_entity = None;
            }
            self.refresh_validation();
            self.drop_stale_history_prompt();
            if report.saved {
                self.autosave_timer_secs = 0.0;
            }
        }
        if report.saved {
            lines.push("An agent saved the shared map.".to_owned());
        }
        for line in lines {
            self.log(LogLevel::Info, line);
        }
    }
}
