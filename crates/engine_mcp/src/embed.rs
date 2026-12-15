//! Hosting the shared live session inside a program that holds the map itself: Patina Studio
//! (ADR-0014 Phase 2).
//!
//! The program keeps its own document, history, registries and map-file tracker. For each batch
//! of agent requests it lends them to an [`EmbeddedHost`] with [`EmbeddedHost::pump`], on the
//! thread that owns them. The requests are answered against the lent map exactly as a
//! `patina-mcp --host` answers them against its own, and the map is handed back with its history
//! naming the program (`studio`) again, also if answering panics. Agents attach with
//! `patina-mcp --stdio` as they attach to any shared session.
//!
//! An agent cannot stop the program's hosting: that is the person's decision, a security
//! boundary rather than a missing tool. `project_upgrade` and `project_file_edit` are refused
//! with `session_hosted_by_studio`, naming what to ask the person to do.
use crate::{
    Permissions,
    project::Host,
    session::Session,
    shared::{Admission, Event, Hub},
};
use engine_scene::{
    ChangeKind, ComponentRegistry, PrefabRegistry, SceneDocument, UndoStack,
    document::KnownMapFiles, project::LockGuard,
};
use engine_session::{Endpoint, SessionError};
use std::{
    collections::BTreeSet,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

/// The map a program lends for one [`EmbeddedHost::pump`]: everything a request may read or
/// change. All of it is the program's own, and all of it is handed back.
pub struct LentMap<'a> {
    pub doc: &'a mut SceneDocument,
    pub history: &'a mut UndoStack,
    pub registry: &'a mut ComponentRegistry,
    pub prefabs: &'a mut PrefabRegistry,
    /// The program's map-file tracker: an agent's save goes through it, so the program's next
    /// save knows it, and the reverse.
    pub known: &'a mut KnownMapFiles,
    /// The file the program holds `doc` as now. A pump lends nothing when it is not the map
    /// hosting started on (the program opened or saved another map since): see
    /// [`PumpReport::closed`].
    pub scene_path: &'a Path,
}

/// One change an agent made to the lent map during a pump.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForeignChange {
    /// The revision it made (the last, for a drag's merged frames).
    pub revision: u64,
    pub actor: Option<String>,
    /// The entry it made, undid or redid.
    pub entry: u64,
    pub kind: ChangeKind,
    /// The paths the entry touched, when it is still in the history.
    pub touched: Vec<String>,
}

/// What one [`EmbeddedHost::pump`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PumpReport {
    /// Requests and notifications answered.
    pub answered: u32,
    pub revision_before: u64,
    pub revision_after: u64,
    /// An agent saved the map.
    pub saved: bool,
    /// The changes agents made, oldest first.
    pub foreign: Vec<ForeignChange>,
    /// Every path an agent's change touched during the pump: of the entries agents made, and
    /// of every entry an undo or redo moved, a cascade's included. Sorted, without repeats.
    pub touched: Vec<String>,
    /// The map lent is not the map hosting started on, so nothing was lent or answered: stop
    /// hosting ([`EmbeddedHost::stop`]), and start again on the map now held to share it.
    pub closed: bool,
    /// The pump stopped at its budget with work still waiting: pump again soon. The wake is not
    /// called again for that work.
    pub more: bool,
}

/// Why [`EmbeddedHost::start`] could not host. The writer lock is handed back.
pub struct StartError {
    pub error: SessionError,
    pub writer: LockGuard,
}

/// The shared session of one map, hosted by the program that holds the map.
pub struct EmbeddedHost {
    hub: Hub,
    host: Host,
}

impl EmbeddedHost {
    /// Starts hosting map `scene` (project-relative, as `--scene` names it) of project `root`,
    /// which the program holds and will lend. `writer` is the project's writer lock, which the
    /// program took; [`Self::stop`] hands it back. The endpoint is published in `session_dir`
    /// (the user's own session folder when `None`). `wake` is called, from another thread, when
    /// agent requests arrive and the program should [`Self::pump`].
    ///
    /// # Errors
    /// The map's path is not a map inside the project, another host already serves the
    /// project, or the endpoint cannot be published.
    pub fn start(
        root: &Path,
        scene: &Path,
        writer: LockGuard,
        permissions: Permissions,
        session_dir: Option<&Path>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Self, StartError> {
        let fail = |error: SessionError, writer: LockGuard| StartError { error, writer };
        let mut session = match Session::lent(root, scene, permissions) {
            Ok(s) => s,
            Err(e) => {
                let why = SessionError::new(
                    "session_map_unusable",
                    format!("Could not host this map: {e}"),
                    "Save the map inside the project folder, then start sharing again.",
                );
                return Err(fail(why, writer));
            }
        };
        let bound = match session_dir {
            Some(dir) => Endpoint::bind_in(dir, session.root()),
            None => Endpoint::bind(session.root()),
        };
        let endpoint = match bound {
            Ok(e) => e,
            Err(why) => return Err(fail(why, writer)),
        };
        let admission = Admission {
            scene: session.scene_path(),
            grant: permissions,
        };
        session.adopt_writer(Some(writer));
        Ok(Self {
            hub: Hub::start(endpoint, admission, wake),
            host: Host::lent(session, permissions),
        })
    }

    /// Answers waiting agent requests against `lent`, in arrival order, until none is waiting,
    /// `max` are answered, or `budget` has passed. Everything lent is handed back before this
    /// returns, also if answering panics, with the history's actor `studio` again.
    pub fn pump(&mut self, mut lent: LentMap<'_>, budget: Duration, max: u32) -> PumpReport {
        let start = Instant::now();
        let before = lent.history.revision();
        let mut report = PumpReport {
            revision_before: before,
            revision_after: before,
            ..PumpReport::default()
        };
        // Lending another map would answer agents about it as the hosted one, and their save
        // would write it over the hosted map's file.
        let hosted = self
            .host
            .session_mut()
            .is_some_and(|s| same_file(s.opened(), lent.scene_path));
        if !hosted {
            report.closed = true;
            return report;
        }
        let sides = Sides::of(lent.history);
        let hub = &mut self.hub;
        with_lent(&mut self.host, &mut lent, |host| {
            loop {
                if report.answered >= max || start.elapsed() >= budget {
                    report.more = true;
                    break;
                }
                let Some(event) = hub.try_recv() else {
                    break;
                };
                let frame = matches!(event, Event::Frame(..));
                // A stop never comes here: only the program stops its hosting.
                hub.handle(event, host);
                if frame {
                    report.answered = report.answered.saturating_add(1);
                }
            }
            report.saved = host.session_mut().is_some_and(Session::take_saved);
        });
        report.revision_after = lent.history.revision();
        report.foreign = foreign_changes(lent.history, before);
        report.touched = touched(lent.history, &report.foreign, &sides);
        report
    }

    /// Stops hosting: agents are disconnected (each request still waiting is answered
    /// `session_host_gone`), the endpoint is withdrawn, and the writer lock is handed back.
    pub fn stop(mut self) -> Option<LockGuard> {
        let writer = self.host.session_mut().and_then(Session::take_writer);
        self.hub.close();
        writer
    }
}

/// Runs `f` with `lent` swapped into `host`'s session, and swaps it back however `f` ends
/// (a panic included), leaving the history's actor `studio`.
fn with_lent<R>(host: &mut Host, lent: &mut LentMap<'_>, f: impl FnOnce(&mut Host) -> R) -> R {
    struct Lend<'h, 'l, 'a> {
        host: &'h mut Host,
        lent: &'l mut LentMap<'a>,
    }
    impl Lend<'_, '_, '_> {
        fn swap(&mut self) {
            if let Some(s) = self.host.session_mut() {
                s.swap_lent(
                    self.lent.doc,
                    self.lent.history,
                    self.lent.registry,
                    self.lent.prefabs,
                    self.lent.known,
                );
            }
        }
    }
    impl Drop for Lend<'_, '_, '_> {
        fn drop(&mut self) {
            self.swap();
            // The session names each request's client on the lent history; the program's own
            // edits after the lend are the program's.
            self.lent.history.set_actor(engine_scene::actor::STUDIO);
        }
    }
    let mut lend = Lend { host, lent };
    lend.swap();
    f(lend.host)
}

/// Whether `a` and `b` name the same file: the same spelling, or the same file resolved.
fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Which entries were live and which undone before a pump.
struct Sides {
    done: BTreeSet<u64>,
    undone: BTreeSet<u64>,
}

impl Sides {
    fn of(history: &UndoStack) -> Self {
        Self {
            done: history.summaries().iter().map(|e| e.id).collect(),
            undone: history.redo_summaries().iter().map(|e| e.id).collect(),
        }
    }
}

/// The paths agents' changes touched: of the entries they made, and of every entry that moved
/// between live and undone during the pump (all of a cascade, whoever made each entry).
fn touched(history: &UndoStack, foreign: &[ForeignChange], before: &Sides) -> Vec<String> {
    if foreign.is_empty() {
        return Vec::new();
    }
    let after = Sides::of(history);
    let moved = after
        .done
        .intersection(&before.undone)
        .chain(after.undone.intersection(&before.done));
    let made = foreign
        .iter()
        .filter(|c| c.kind == ChangeKind::Edit)
        .map(|c| &c.entry);
    let ids: BTreeSet<u64> = moved.chain(made).copied().collect();
    let paths: BTreeSet<String> = ids
        .into_iter()
        .filter_map(|id| history.touched_of(id))
        .flatten()
        .collect();
    paths.into_iter().collect()
}

/// The changes since revision `before` that the program did not make, oldest first.
fn foreign_changes(history: &UndoStack, before: u64) -> Vec<ForeignChange> {
    let touched = |id: u64| history.touched_of(id).unwrap_or_default();
    history
        .log()
        .filter(|c| c.revision > before && c.actor.as_deref() != Some(engine_scene::actor::STUDIO))
        .map(|c| ForeignChange {
            revision: c.revision,
            actor: c.actor.as_deref().map(str::to_owned),
            entry: c.entry,
            kind: c.kind,
            touched: touched(c.entry),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::PaintTileCommand;
    use glam::IVec2;

    /// A project holding one saved map, `scenes/a.scene.json`.
    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("scenes")).unwrap();
        let doc = SceneDocument::new_template("A", 32);
        std::fs::write(
            dir.path().join("scenes/a.scene.json"),
            doc.to_json_pretty().unwrap(),
        )
        .unwrap();
        dir
    }

    /// A panic while the map is lent hands everything back, with the history's actor `studio`.
    #[test]
    fn a_panic_while_lent_hands_the_map_back() {
        let dir = project();
        let session = Session::lent(
            dir.path(),
            Path::new("scenes/a.scene.json"),
            Permissions {
                write: true,
                execute: true,
            },
        )
        .unwrap();
        let mut host = Host::lent(session, Permissions::default());
        let mut doc = SceneDocument::new_template("Studio's", 32);
        let mut history = UndoStack::new();
        history.set_actor(engine_scene::actor::STUDIO);
        let (mut registry, mut prefabs) = (ComponentRegistry::new(), PrefabRegistry::new());
        let mut known = KnownMapFiles::default();
        let original = doc.clone();
        let path = dir.path().join("scenes/a.scene.json");
        let mut lent = LentMap {
            doc: &mut doc,
            history: &mut history,
            registry: &mut registry,
            prefabs: &mut prefabs,
            known: &mut known,
            scene_path: &path,
        };
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_lent(&mut host, &mut lent, |host| {
                let s = host.session_mut().unwrap();
                s.set_actor("stdio:agent-a");
                panic!("answering failed");
            })
        }));
        assert!(unwound.is_err());
        assert_eq!(*lent.doc, original, "the document is back");
        // An edit now is Studio's, not the agent's the lend named last.
        lent.history
            .execute(
                lent.doc,
                lent.registry,
                lent.prefabs,
                PaintTileCommand::single("Ground", IVec2::ZERO, 3, None),
            )
            .unwrap();
        assert_eq!(
            lent.history.entries().last().unwrap().actor,
            Some(engine_scene::actor::STUDIO)
        );
        let s = host.session_mut().unwrap();
        assert_eq!(
            s.call(
                "session_info",
                crate::schema::Access::Read,
                serde_json::json!({})
            )
            .unwrap_err()["code"],
            "session_map_not_lent",
            "nothing is lent now"
        );
    }
}
