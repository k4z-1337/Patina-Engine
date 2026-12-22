//! Studio hosts the shared live session for one of its maps (ADR-0014 Phase 2).
//!
//! While Studio shares a map, agents that start `patina-mcp --stdio` on the project attach to
//! Studio instead of opening a copy of their own. Their requests are answered on Studio's UI
//! thread against the map Studio holds, through the same commands and the same history Studio's
//! own edits use ([`engine_mcp::embed`]): an agent's edit is in Studio's map at once and in its
//! Undo History under the agent's name, and an `expected_revision` that Studio's own edit made
//! stale is refused, naming `studio`. An agent's file action (create, rename, move, Trash, Undo
//! File Action) runs against Studio's own project, as its Files panel runs it, so the maps,
//! scripts and prefabs Studio holds open follow, and a rename of the shared map takes the
//! session with it.
//!
//! Sharing is the person's decision. An agent cannot start or stop it; that is a security
//! boundary, not a missing tool. Sharing ends when the person stops it, closes the window, or
//! no longer holds the shared map (another map opened in its place, or its tab closed).
use crate::{
    project_files::OpenTabKind,
    state::{LogLevel, MapTabState, StudioState},
};
use engine_mcp::{
    Permissions,
    embed::{EmbeddedHost, Lender, LentFiles, LentMap, MapTarget, OpenedMap, PumpReport},
};
use engine_scene::{
    ChangeKind, SceneEntityId, SceneSdkError, UndoStack, file_ops::ProjectFileHost,
};
use serde_json::{Value, json};

pub(crate) mod interface;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

/// How long one pump may keep Studio's UI thread, and how many requests it answers at most,
/// before Studio draws a frame again.
const PUMP_BUDGET: Duration = Duration::from_millis(4);
const PUMP_MAX: u32 = 32;

type FrameResult = Result<engine_debug::RgbaImage, crate::observation::FrameError>;

/// Borrowed for one pump only. Ordinary requests never render or allocate a frame.
pub(crate) trait SharedRenderHost {
    fn render_game_frame(&mut self, moment: crate::observation::Moment<'_>) -> FrameResult;

    fn supports_3d_game_frame(&self) -> bool {
        false
    }

    fn supports_capture_3d(&self) -> bool {
        false
    }

    fn render_capture_3d(
        &mut self,
        _studio: &StudioState,
        _is_active_tab: bool,
        _call: engine_mcp::embed::Capture3dCall<'_>,
    ) -> Result<
        (
            engine_mcp::renderer3d::Capture3dRaw,
            engine_scene::viewport::Camera3dState,
        ),
        Value,
    > {
        Err(engine_mcp::embed::capture_3d_unavailable(
            "no renderer in this pump",
        ))
    }
}

impl<F> SharedRenderHost for F
where
    F: FnMut(&StudioState) -> Result<engine_debug::RgbaImage, String>,
{
    fn render_game_frame(&mut self, moment: crate::observation::Moment<'_>) -> FrameResult {
        Ok(self(moment.studio)?)
    }
}

/// The session Studio hosts while it shares.
pub(crate) struct Sharing {
    host: EmbeddedHost,
    /// Canonical project folder this sharing session serves.
    root: PathBuf,
    /// The shared map, as Studio holds it.
    map: PathBuf,
    /// The origin of the shared map's history ([`engine_scene::UndoStack::origin`]): a map
    /// reloaded or discarded at the same path has a new history, and agents are not editing it.
    origin: u64,
    /// The map's project-relative path, `/`-separated.
    relative: String,
    /// Requests were still waiting when the last pump ended.
    more: bool,
    next_heartbeat: Instant,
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
        let Some(folder) = &self.files.project_root else {
            let words = "Agents join Studio through a project folder, and this map is not in one. Save it as a project, or open a project, then share it.".to_owned();
            return refused(self, words);
        };
        let root = match folder.canonicalize() {
            Ok(root) => root,
            Err(e) => {
                let words = if e.kind() == std::io::ErrorKind::NotFound {
                    crate::project_upgrade::missing_project(folder)
                } else {
                    format!("Cannot open the project folder {}: {e}", folder.display())
                };
                return refused(self, words);
            }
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
        // An open Studio window may predate an upgrade by another host. Check
        // after taking the writer lock and before lending any retained documents.
        let _generation = match self.active_project_read() {
            Ok(read) => read,
            Err(error) => return refused(self, error.to_string()),
        };
        let grant = Permissions {
            write: true,
            execute: true,
        };
        let mut host = match EmbeddedHost::start(&root, &relative, writer, grant, session_dir, wake)
        {
            Ok(h) => h,
            Err(e) => {
                let words = format!("Cannot share: {} {}", e.error.message, e.error.hint);
                return refused(self, words);
            }
        };
        if let Some(gpu) = &self.host_gpu {
            host.set_host_gpu(gpu.clone());
        }
        if let Some((audit_root, audit)) = self.carried_session_audit.take()
            && same_file(&audit_root, &root)
        {
            host.continue_audit(audit);
        }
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
            root,
            map: self.scene_path.clone(),
            origin: self.undo.origin(),
            relative,
            more: false,
            next_heartbeat: Instant::now() + Duration::from_secs(10),
        });
        self.first_steps.note_opened();
        Ok(())
    }

    /// Records the GPU Studio's window draws with, once its device is chosen, so agents can
    /// read it in `session_info.host_gpu`: now, if Studio shares, and in every later share.
    pub fn set_host_gpu(&mut self, backend: &str, adapter: &str) {
        let gpu = engine_mcp::embed::HostGpu {
            backend: backend.to_owned(),
            adapter: adapter.to_owned(),
        };
        if let Some(sharing) = &mut self.sharing {
            sharing.host.set_host_gpu(gpu.clone());
        }
        self.host_gpu = Some(gpu);
    }

    /// Sets what wakes Studio's window when agent requests arrive, for sharing started from
    /// the Command Palette.
    pub fn set_session_wake(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.session_wake = Some(wake);
    }

    /// The Command Palette's "Share Map with Agents / Stop Sharing": stops sharing when Studio
    /// shares, else shares the open map in the user's session folder. A refusal is on the
    /// banner and in the Console. With no project open it opens the MCP menu, which says why
    /// one is needed and offers to save the map as one.
    pub fn toggle_sharing(&mut self) {
        // A share whose map Studio no longer holds has already ended: the command shares the
        // map open now.
        self.end_sharing_if_map_gone();
        if self.sharing.is_some() {
            self.stop_sharing();
        } else if self.files.project_root.is_none() {
            self.show_mcp_menu();
        } else {
            let wake = self.session_wake.clone().unwrap_or_else(|| Arc::new(|| {}));
            let dir = self.session_dir.clone();
            let _ = self.start_sharing(dir.as_deref(), wake);
        }
    }

    /// Opens the toolbar's MCP menu.
    pub(crate) fn show_mcp_menu(&mut self) {
        self.set_workspace(engine_scene::viewport::studio::StudioPatch {
            mcp: Some(true),
            ..Default::default()
        });
    }

    /// Stops sharing: connected agents are told the session has gone, and the project's
    /// writer lock is let go. Nothing happens when Studio does not share.
    pub fn stop_sharing(&mut self) {
        if let Some(sharing) = self.sharing.take() {
            let (_writer, audit) = sharing.host.stop_with_audit();
            if !audit.is_empty()
                && self
                    .files
                    .project_root
                    .as_deref()
                    .is_some_and(|current| same_file(current, &sharing.root))
            {
                self.carried_session_audit = Some((sharing.root, audit));
            }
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

    pub(crate) fn sharing_activity(&self) -> Option<engine_mcp::embed::HostActivity> {
        self.sharing.as_ref().map(|s| s.host.activity())
    }

    pub(crate) fn shared_history(&self) -> &UndoStack {
        self.history_of(
            self.sharing
                .as_ref()
                .map_or(self.undo.origin(), |s| s.origin),
        )
    }

    /// Point the live session at another map through the same document.open command
    /// as an attached writer. The viewport and the person's tab selection stay put.
    pub fn share_map_instead(
        &mut self,
        path: &str,
        expected_revision: &str,
        dry_run: bool,
    ) -> Result<Value, Value> {
        self.end_sharing_if_map_gone();
        let Some(mut sharing) = self.sharing.take() else {
            return Err(json!({"code":"session_unavailable","path":"session",
                "message":"Studio is not sharing a map","hint":"Share a saved map first."}));
        };
        let activity = sharing.host.activity();
        let result = sharing.host.open_map(
            &mut SharedMap {
                studio: self,
                origin: sharing.origin,
                activity,
                host: None,
            },
            path,
            expected_revision,
            dry_run,
        );
        if let Ok(answer) = &result
            && !dry_run
            && answer["changed"] == true
            && let Some(origin) = answer["origin"].as_str().and_then(|s| s.parse().ok())
            && let Some(relative) = answer["scene"].as_str()
        {
            self.retarget_sharing(&mut sharing, relative, origin);
        }
        self.sharing = Some(sharing);
        if let Err(error) = &result {
            self.last_error_banner = Some(lease_message(error));
        } else if !dry_run {
            self.last_error_banner = None;
        }
        result
    }

    fn retarget_sharing(&mut self, sharing: &mut Sharing, relative: &str, origin: u64) {
        sharing.origin = origin;
        relative.clone_into(&mut sharing.relative);
        let (path, history) = if self.undo.origin() == origin {
            (&self.scene_path, &mut self.undo)
        } else if let Some(tab) = self
            .parked_maps
            .values_mut()
            .find(|t| t.undo.origin() == origin)
        {
            (&tab.scene_path, &mut tab.undo)
        } else {
            // Fail closed at the next holds_shared_map check. Never substitute
            // the history of the map in the viewport for a missing origin.
            return;
        };
        sharing.map = path.clone();
        sharing.host.sync_lease(history);
        self.log(
            LogLevel::Info,
            format!("Now sharing `{relative}` with agents."),
        );
    }

    fn history_of(&self, origin: u64) -> &UndoStack {
        if self.undo.origin() == origin {
            return &self.undo;
        }
        self.parked_maps
            .values()
            .find(|t| t.undo.origin() == origin)
            .map_or(&self.undo, |t| &t.undo)
    }

    /// The shared map's live lease as seen by Studio, even when its tab is parked.
    pub fn lease_info(&mut self) -> Value {
        self.sharing
            .as_mut()
            .map_or(Value::Null, |s| s.host.lease_info())
    }

    /// The History panel and attached agents use the same session_lease commands.
    pub fn lease_command(
        &mut self,
        op: &str,
        lease_id: Option<&str>,
        dry_run: bool,
    ) -> Result<Value, Value> {
        let result = match &mut self.sharing {
            Some(s) => {
                // A local edit since the last pump may have advanced the audit revision.
                if self.undo.origin() == s.origin {
                    s.host.sync_lease(&mut self.undo);
                } else if let Some(tab) = self
                    .parked_maps
                    .values_mut()
                    .find(|t| t.undo.origin() == s.origin)
                {
                    s.host.sync_lease(&mut tab.undo);
                }
                s.host.lease_command(op, lease_id, dry_run)
            }
            None => Err(json!({"code":"lease_unavailable","path":"session",
                "message":"Only a shared map can be leased","hint":"Share a saved map first."})),
        };
        if let Err(error) = &result {
            self.last_error_banner = Some(lease_message(error));
        } else if !dry_run {
            self.last_error_banner = None;
        }
        result
    }

    pub(crate) fn check_shared_lease(&mut self, replacing: bool) -> Result<(), SceneSdkError> {
        if let Some(sharing) = &mut self.sharing
            && let Err(error) = sharing.host.check_lease(replacing)
        {
            let message = lease_message(&error);
            self.last_error_banner = Some(message.clone());
            return Err(SceneSdkError::Io(message));
        }
        Ok(())
    }

    /// A different tab can be edited normally. Saving it over the shared file (including
    /// through an alias) would replace the map even if the person owns the lease.
    pub(crate) fn check_active_lease(
        &mut self,
        target: Option<&Path>,
        replacing: bool,
    ) -> Result<(), SceneSdkError> {
        let Some(s) = &self.sharing else {
            return Ok(());
        };
        let active = self.undo.origin() == s.origin;
        let same = target.is_none_or(|p| same_file(p, &s.map));
        if active || (target.is_some() && same) {
            self.check_shared_lease(replacing || !active || !same)?;
        }
        Ok(())
    }

    pub(crate) fn check_tab_lease(
        &mut self,
        path: &str,
        replacing: bool,
    ) -> Result<(), SceneSdkError> {
        if self.sharing.as_ref().is_some_and(|s| {
            s.relative == path
                || (self.undo.origin() == s.origin && self.current_map_path() == path)
                || self
                    .parked_maps
                    .get(path)
                    .is_some_and(|t| t.undo.origin() == s.origin)
        }) {
            self.check_shared_lease(replacing)?;
        }
        Ok(())
    }

    pub(crate) fn check_file_lease(
        &mut self,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<(), SceneSdkError> {
        if let Some(s) = &mut self.sharing
            && !s.host.lease_info().is_null()
        {
            let map = s.relative.clone();
            if let Some(replacing) = engine_mcp::embed::lease_file_impact(self, &map, from, to) {
                self.check_shared_lease(replacing)?;
            }
        }
        Ok(())
    }

    pub(crate) fn next_lease_heartbeat(&self) -> Option<Instant> {
        self.sharing.as_ref().map(|s| s.next_heartbeat)
    }

    /// Whether agent requests were still waiting when the last pump ended: pump again soon.
    pub fn shared_session_has_more(&self) -> bool {
        self.sharing.as_ref().is_some_and(|s| s.more)
    }

    /// Answers waiting agent requests against the shared map, on Studio's UI thread, and brings
    /// Studio's view up to date with what they changed. The shared map is lent wherever Studio
    /// holds it: the active map, or one in another tab. When Studio no longer holds it, sharing
    /// stops and the banner says why. `None` when Studio does not share.
    /// Hosts with a GPU use [`Self::pump_shared_session_with_renderer`] for game frame reads.
    pub fn pump_shared_session(&mut self) -> Option<PumpReport> {
        self.pump_with_host(None)
    }

    /// [`Self::pump_shared_session`] for a host that draws the 640 × 360 game frame itself (an
    /// offscreen or software renderer): `render` is called only when an agent reads the game
    /// frame or pins the paused Play moment. Studio's window uses
    /// [`Self::pump_shared_session_with_renderer`].
    pub fn pump_shared_session_with_frames(
        &mut self,
        render: &mut dyn FnMut(&StudioState) -> Result<engine_debug::RgbaImage, String>,
    ) -> Option<PumpReport> {
        let mut adapter = |s: &StudioState| render(s);
        self.pump_with_host(Some(&mut adapter))
    }

    pub(crate) fn pump_with_host(
        &mut self,
        host: Option<&mut dyn SharedRenderHost>,
    ) -> Option<PumpReport> {
        // A map reloaded at the same path must not be lent as the one agents were editing.
        self.end_sharing_if_map_gone();
        // Taken out for the pump, so Studio itself can be lent: its map, and its project for an
        // agent's file action.
        let mut sharing = self.sharing.take()?;
        let now = Instant::now();
        if now >= sharing.next_heartbeat {
            sharing.host.renew_studio_lease();
            sharing.next_heartbeat = now + Duration::from_secs(10);
        }
        let scripts = self.script_revisions();
        let prefabs = self.prefab_revisions();
        let loops = self.loop_revisions();
        let origin = sharing.origin;
        let active = self.undo.origin() == origin;
        let activity = sharing.host.activity();
        let report = sharing.host.pump_with(
            &mut SharedMap {
                studio: self,
                origin,
                activity,
                host,
            },
            PUMP_BUDGET,
            PUMP_MAX,
        );
        // An agent's hosted pin change shows in Studio's console with its actor.
        self.log_pin_changes();
        if let Some(moved) = &report.moved_to {
            // An agent renamed or moved the shared map: Studio's tab and the session moved with it.
            sharing.relative = moved.clone();
            if let Some(path) = self.held_path_of(origin) {
                sharing.map = path;
            }
        }
        // This pump's report describes the outgoing history. Only subsequent
        // requests lend the destination, even when it was already a dirty tab.
        if let Some((relative, new_origin)) = &report.opened {
            self.retarget_sharing(&mut sharing, relative, *new_origin);
        }
        self.sharing = Some(sharing);
        let sharing = self.sharing.as_mut()?;
        sharing.more = report.more;
        if report.closed {
            self.end_sharing_of_map_gone();
            return Some(report);
        }
        if active {
            sharing.host.note_gesture_changes(&mut self.undo, &report);
        }
        self.after_foreign_change(&report, active, origin);
        self.after_foreign_scripts(&scripts);
        self.after_foreign_prefabs(&prefabs);
        self.after_foreign_loops(loops, &report);
        Some(report)
    }

    // Loop panels read the shared draft each frame. Keep only the revision and
    // the two saved endpoints here, never the sidecar text or decoded audio,
    // and how many drafts had been discarded.
    fn loop_revisions(&self) -> (BTreeMap<String, (u64, [u64; 2])>, u64) {
        let drafts = self
            .loop_drafts
            .iter()
            .map(|(path, d)| (path.clone(), (d.revision(), d.saved_range())))
            .collect();
        (drafts, self.loop_drafts.discard_count())
    }

    fn after_foreign_loops(
        &mut self,
        (mut before, discards): (BTreeMap<String, (u64, [u64; 2])>, u64),
        report: &PumpReport,
    ) {
        // Loop revisions increase across all drafts. Replay each baseline in
        // commit order so a reload cannot hide a save earlier in this pump.
        let mut commits: Vec<_> = report
            .loop_saves
            .iter()
            .map(|entry| (entry, "saved"))
            .chain(report.loop_reloads.iter().map(|entry| (entry, "reloaded")))
            .collect();
        commits.sort_unstable_by_key(|((_, revision, _), _)| *revision);
        for ((path, revision, saved), action) in commits {
            self.log(
                LogLevel::Info,
                format!("An agent {action} loop points for `{path}`."),
            );
            before.insert(path.clone(), (*revision, *saved));
        }

        // A draft an agent discarded and read again in the pump is a new one.
        let discarded: Vec<String> = self
            .loop_drafts
            .discarded_since(discards)
            .map(str::to_owned)
            .collect();
        for path in &discarded {
            self.log(
                LogLevel::Info,
                format!("An agent discarded loop points for `{path}`."),
            );
        }
        let (now, _) = self.loop_revisions();
        for (path, (rev, saved)) in now {
            let held = before.get(&path).filter(|_| !discarded.contains(&path));
            let actions: &[&str] = match held {
                Some((old, _)) if *old == rev => continue,
                Some((_, old)) if *old != saved => &["saved"],
                Some(_) => &["edited"],
                None if before.values().any(|(old, _)| *old == rev) => continue,
                // Autosave runs outside the pump. A new draft can already
                // be dirty from an agent's set without any recovery file.
                None if self.loop_drafts[&path].recovered() => &["recovered"],
                None if self.loop_drafts[&path].dirty() => &["opened", "edited"],
                None => &["opened"],
            };
            for action in actions {
                self.log(
                    LogLevel::Info,
                    format!("An agent {action} loop points for `{path}`."),
                );
            }
        }
    }

    /// Each open prefab's revision and what it was last saved as, to tell what a pump changed.
    fn prefab_revisions(&self) -> BTreeMap<String, (u64, engine_scene::PrefabDocument, bool)> {
        self.prefab_drafts
            .iter()
            .map(|(rel, d)| {
                (
                    rel.clone(),
                    (d.revision(), d.saved().clone(), d.existed_on_disk()),
                )
            })
            .collect()
    }

    /// Brings Studio up to date with what agents did to its prefab drafts in a pump (`before`
    /// is [`Self::prefab_revisions`] from before it): the Console says which prefabs an agent
    /// opened, edited or saved, and validation catches up with a save, which made the saved
    /// prefab the map's defaults in Studio's own lent registry. The prefab tabs read the draft
    /// every frame.
    fn after_foreign_prefabs(
        &mut self,
        before: &BTreeMap<String, (u64, engine_scene::PrefabDocument, bool)>,
    ) {
        let now = self.prefab_revisions();
        if &now == before {
            return;
        }
        let mut lines = Vec::new();
        for (rel, (rev, saved, on_disk)) in &now {
            let Some((old, was_saved, was_on_disk)) = before.get(rel) else {
                // Revisions are unique: one held before under another path is a moved draft.
                if !before.values().any(|(old, ..)| old == rev) {
                    lines.push(format!("An agent opened prefab `{rel}`."));
                    // The agent's edit can land in the pump that opened the draft. Edits read
                    // back from a crash-recovery copy are not the agent's.
                    if self
                        .prefab_drafts
                        .get(rel)
                        .is_some_and(|d| d.dirty() && !d.has_recovery_copy())
                    {
                        lines.push(format!("An agent edited prefab `{rel}`."));
                    }
                }
                continue;
            };
            if old != rev
                && self
                    .prefab_drafts
                    .get(rel)
                    .is_some_and(|draft| draft.reloaded())
            {
                lines.push(format!("An agent reloaded prefab `{rel}`."));
                continue;
            }
            if old != rev {
                lines.push(format!("An agent edited prefab `{rel}`."));
            }
            if (was_saved, was_on_disk) != (saved, on_disk) {
                lines.push(format!("An agent saved prefab `{rel}`."));
            }
        }
        self.refresh_validation();
        for line in lines {
            self.log(LogLevel::Info, line);
        }
    }

    /// Brings Studio up to date with what agents did to its script drafts in a pump (`before`
    /// is [`Self::script_revisions`] from before it): a script an agent edited hot-reloads into
    /// Play as the person's own edit does, its problems are shown, validation catches up, and
    /// the Console says what changed. The script boxes catch up by themselves, as they key on
    /// the draft's revision.
    fn after_foreign_scripts(&mut self, before: &BTreeMap<String, (u64, Option<u64>)>) {
        let now = self.script_revisions();
        if &now == before {
            return;
        }
        let mut lines = Vec::new();
        for (rel, &(rev, saved)) in &now {
            let was = before.get(rel);
            // Revisions are unique: one held before under another path is a moved draft (the
            // Files action says so itself), and a new one with no path before was opened.
            let moved = was.is_none() && before.values().any(|&(old, _)| old == rev);
            if !moved && was.is_none_or(|&(old, _)| old != rev) {
                if self.scripts.active_script.as_deref() == Some(rel.as_str()) {
                    self.sync_active_script_after_edit(rel);
                } else {
                    self.hot_reload_script(rel);
                }
                lines.push(if was.is_some() {
                    format!("An agent edited script `{rel}`.")
                } else {
                    format!("An agent opened script `{rel}`.")
                });
            }
            if saved.is_some() && saved == Some(rev) && was.is_some_and(|&(_, s)| s != saved) {
                lines.push(format!("An agent saved script `{rel}`."));
            }
        }
        self.refresh_validation();
        for line in lines {
            self.log(LogLevel::Info, line);
        }
    }

    /// `path` relative to the open project, `/`-separated; `None` outside it.
    pub(crate) fn project_relative(&self, path: &Path) -> Option<String> {
        let root = self.files.project_root.as_ref()?;
        let rel = path
            .strip_prefix(root)
            .ok()
            .map(Path::to_path_buf)
            .or_else(|| {
                let (p, r) = (path.canonicalize().ok()?, root.canonicalize().ok()?);
                p.strip_prefix(&r).ok().map(Path::to_path_buf)
            })?;
        Some(rel.to_string_lossy().replace('\\', "/"))
    }

    /// The person renamed or moved project file `old` to `new` (its Files panel, or an undo of
    /// a rename): when it is the shared map, sharing and the session follow it.
    pub(crate) fn shared_map_relocated(&mut self, old: &str, new: &str) {
        let root = self.files.project_root.clone();
        let Some(sharing) = self.sharing.as_mut() else {
            return;
        };
        if sharing.relative != old {
            return;
        }
        sharing.relative = new.to_owned();
        if let Some(root) = root {
            sharing.map = root.join(new);
        }
        sharing.host.follow_map(new);
        self.log(
            LogLevel::Info,
            format!("Sharing follows the map to `{new}`."),
        );
    }

    /// Where Studio holds the map whose history began at `origin`.
    fn held_path_of(&self, origin: u64) -> Option<PathBuf> {
        if self.undo.origin() == origin {
            return Some(self.scene_path.clone());
        }
        self.parked_maps
            .values()
            .find(|t| t.undo.origin() == origin)
            .map(|t| t.scene_path.clone())
    }

    /// Brings Studio up to date with what agents changed in a pump: a recovered map is adopted,
    /// a selection that no longer exists is cleared, validation catches up, a stale Undo History
    /// prompt is dropped, and the Console names each change and who made it.
    fn after_foreign_change(&mut self, report: &PumpReport, active: bool, origin: u64) {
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
                self.autosave_owned = None;
                self.accepted_recovery = None;
            }
        } else if report.saved
            && let Some(tab) = self
                .parked_maps
                .values_mut()
                .find(|t| t.undo.origin() == origin)
        {
            tab.autosave_timer_secs = 0.0;
            tab.autosave_owned = None;
            tab.accepted_recovery = None;
        }
        if report.saved {
            lines.push("An agent saved the shared map.".to_owned());
        }
        for line in lines {
            self.log(LogLevel::Info, line);
        }
    }
}

fn lease_message(error: &Value) -> String {
    if error["code"] == "lease_held" {
        return format!(
            "{} ({}) · lease #{}. Wait for release or expiry, or review the lease in the Undo history drawer.",
            error["message"].as_str().unwrap_or("Map leased"),
            error["path"].as_str().unwrap_or("shared map"),
            error["lease_id"].as_str().unwrap_or_default()
        );
    }
    format!(
        "{} ({}). {}",
        error["message"].as_str().unwrap_or("Lease refused"),
        error["path"].as_str().unwrap_or("session"),
        error["hint"].as_str().unwrap_or_default()
    )
}

/// Studio, lent for one pump: the shared map wherever Studio holds it (found by its history's
/// origin, which a rename does not change), and Studio's project for an agent's file action.
struct SharedMap<'a, 'h> {
    activity: engine_mcp::embed::HostActivity,
    studio: &'a mut StudioState,
    origin: u64,
    host: Option<&'a mut (dyn SharedRenderHost + 'h)>,
}

impl LentFiles for SharedMap<'_, '_> {
    fn studio_stats(&self) -> Option<Value> {
        self.display()?
            .stats
            .wire()
            .map_err(|e| log::error!("Studio measurement encoding failed: {e}"))
            .ok()
    }

    fn studio_interface(&self) -> Option<Value> {
        let display = self.display()?;
        Some(display.interface(self.studio, &self.activity))
    }

    fn studio_first_steps(&self) -> Option<Value> {
        Some(self.studio.first_steps.wire())
    }

    fn note_played(&mut self) {
        self.studio.first_steps.note_played();
    }

    fn held_map(&self, path: &Path) -> Option<PathBuf> {
        let held = std::iter::once(&self.studio.scene_path)
            .chain(self.studio.parked_maps.values().map(|tab| &tab.scene_path))
            .find(|held| same_file(held, path))?;
        // MCP uses an absolute project root. Resolve only that prefix: the
        // tab's spelling inside it determines where its recovery copy lives.
        let absolute = self.studio.files.project_root.as_ref().and_then(|root| {
            Some(
                root.canonicalize()
                    .ok()?
                    .join(held.strip_prefix(root).ok()?),
            )
        });
        Some(absolute.unwrap_or_else(|| held.clone()))
    }

    fn open_map(&mut self, target: MapTarget<'_>, dry_run: bool) -> Result<OpenedMap, Value> {
        let studio = &mut *self.studio;
        let refused = |code: &str, message: &str, hint: &str| {
            json!({"code":code, "path":"path", "message":message, "hint":hint,
                "expected":"a saved, idle shared map and an unchanged destination", "actual":message})
        };
        if studio.pie.is_some()
            || studio.play_pair.running()
            || studio.undo.has_live_gesture()
            || studio
                .parked_maps
                .values()
                .any(|tab| tab.play_pair.running() || tab.undo.has_live_gesture())
        {
            return Err(refused(
                "document_busy",
                "Studio is playing or editing a map",
                "Stop Play and finish the current gesture before changing the shared map.",
            ));
        }
        let (outgoing, dirty) = if studio.undo.origin() == self.origin {
            (&studio.scene_path, studio.active_map_dirty())
        } else if let Some(tab) = studio
            .parked_maps
            .values()
            .find(|tab| tab.undo.origin() == self.origin)
        {
            (&tab.scene_path, tab.dirty())
        } else {
            return Err(refused(
                "document_busy",
                "Studio no longer holds the shared map",
                "Share a saved map and retry.",
            ));
        };
        if dirty {
            return Err(refused(
                "document_dirty",
                "The shared map has unsaved edits",
                "Save its map and animator edits before switching.",
            ));
        }
        let drift = || {
            refused(
                "external_change",
                "A map has changed on disk",
                "Review the changes in Studio before switching the shared map.",
            )
        };
        if !studio.known_maps.matches_bytes(outgoing, target.outgoing) {
            return Err(drift());
        }
        let path = studio
            .files
            .project_root
            .as_ref()
            .ok_or_else(drift)?
            .join(target.relative);
        if !same_file(&path, target.path) {
            return Err(drift());
        }

        // Reuse the exact spelling chosen by held_map, including a dirty
        // destination's redo stack, animator drafts and unsaved map contents.
        let held = if studio.scene_path == path {
            let dirty = studio.active_map_dirty();
            Some((&mut studio.undo, dirty))
        } else {
            studio
                .parked_maps
                .values_mut()
                .find(|tab| tab.scene_path == path)
                .map(|tab| {
                    let dirty = tab.dirty();
                    (&mut tab.undo, dirty)
                })
        };
        if let Some((history, dirty)) = held {
            if !studio.known_maps.matches_bytes(target.path, target.bytes) {
                return Err(drift());
            }
            let revision = if dry_run {
                history.revision()
            } else {
                history.rebind_revision().map_err(|e| {
                    refused(
                        "revision_exhausted",
                        &e.to_string(),
                        "Save your work and restart Studio.",
                    )
                })?
            };
            let opened = OpenedMap {
                origin: history.origin(),
                revision,
                dirty,
            };
            if !dry_run {
                studio.first_steps.note_opened();
            }
            return Ok(opened);
        }

        // A new map joins the tab bar in the background. Never load into a
        // held tab or take a new baseline during a preview.
        if studio.parked_maps.contains_key(target.relative)
            || studio
                .files
                .open_tabs
                .iter()
                .any(|tab| tab.canonical_path() == target.relative)
        {
            return Err(drift());
        }
        if dry_run {
            return Ok(OpenedMap {
                origin: 0,
                revision: 0,
                dirty: false,
            });
        }
        let mut tab = MapTabState::new(target.doc, path);
        let revision = tab.undo.rebind_revision().map_err(|e| {
            refused(
                "revision_exhausted",
                &e.to_string(),
                "Save your work and restart Studio.",
            )
        })?;
        let opened = OpenedMap {
            origin: tab.undo.origin(),
            revision,
            dirty: false,
        };
        studio.known_maps.remember(target.path, target.bytes);
        if !studio.files.entries.contains_key(target.relative) {
            studio.files.register_map_entry(target.relative);
        }
        studio.files.open_tabs.push(OpenTabKind::MapScene {
            rel_path: target.relative.to_owned(),
        });
        studio.parked_maps.insert(target.relative.to_owned(), tab);
        studio.first_steps.note_opened();
        Ok(opened)
    }

    fn files(&mut self) -> &mut dyn ProjectFileHost {
        self.studio
    }

    fn has_map_drafts(&self) -> bool {
        if self.studio.undo.origin() == self.origin {
            return self.studio.animator_drafts.is_dirty();
        }
        self.studio
            .parked_maps
            .values()
            .any(|tab| tab.undo.origin() == self.origin && tab.dirty())
    }

    fn pick_entity(
        &self,
        view_px: glam::Vec2,
    ) -> Result<Option<engine_scene::SceneEntityId>, engine_scene::viewport::ViewError> {
        self.studio.pick_lent_entity(self.origin, view_px)
    }

    fn viewport(
        &mut self,
        edit: Option<engine_mcp::embed::ViewEdit<'_>>,
    ) -> Result<engine_mcp::embed::LentView<'_>, engine_scene::viewport::ViewError> {
        // Count every map's edits first, so `display.studio.first_steps` includes the agent
        // calls this pump answered before this read.
        self.studio.first_steps();
        self.studio.lend_view(self.origin, edit)
    }

    fn history(&self) -> &UndoStack {
        self.studio.history_of(self.origin)
    }

    fn shared_map(&self) -> Option<String> {
        let path = self.studio.held_path_of(self.origin)?;
        self.studio.project_relative(&path)
    }

    fn take_play_start(&mut self) -> Option<Result<Vec<Value>, Value>> {
        let started = self.studio.play_start_3d.take()?;
        Some(match started {
            Ok(warnings) => Ok(warnings.iter().map(|w| json!(w)).collect()),
            Err(refused) => Err(engine_mcp::embed::play_3d_reply(&refused)),
        })
    }

    fn step_play(&mut self, call: engine_mcp::embed::LivePlayStep<'_>) -> Result<Value, Value> {
        if self.studio.undo.origin() != self.origin {
            return Err(engine_mcp::embed::studio_play_step_unavailable(
                "shared map is parked",
            ));
        }
        self.studio.step_live_play(call)
    }

    fn capture_3d(
        &mut self,
        call: engine_mcp::embed::Capture3dCall<'_>,
    ) -> Result<
        (
            engine_mcp::renderer3d::Capture3dRaw,
            engine_scene::viewport::Camera3dState,
        ),
        Value,
    > {
        use engine_mcp::embed::capture_3d_unavailable;
        let host = self
            .host
            .as_mut()
            .filter(|h| h.supports_capture_3d())
            .ok_or_else(|| capture_3d_unavailable("no renderer in this pump"))?;
        let studio = &mut *self.studio;
        let capture = |s: &StudioState, is_active_tab: bool, h: &mut dyn SharedRenderHost| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                h.render_capture_3d(s, is_active_tab, call)
            }))
            .unwrap_or_else(|_| {
                Err(json!({
                    "code": "capture_3d_failed",
                    "path": "capture_3d",
                    "mutated": false,
                    "message": "Studio's 3D renderer stopped during capture.",
                    "expected": "a valid 3D screenshot from Studio's renderer",
                    "got": "renderer panic during capture_3d",
                    "hint": "Check Studio's GPU and scene assets, then retry viewport capture_3d."
                }))
            })
        };
        if studio.undo.origin() == self.origin {
            return capture(studio, true, &mut **host);
        }

        // Borrow the parked shared map tab synchronously inside `catch_unwind`, restoring the
        // person's active tab, stamp_corner, and any live `pie` Play session unconditionally.
        let key = studio
            .parked_maps
            .iter()
            .find(|(_, tab)| tab.undo.origin() == self.origin)
            .map(|(key, _)| key.clone())
            .ok_or_else(|| capture_3d_unavailable("shared map closed"))?;
        let mut tab = studio
            .parked_maps
            .remove(&key)
            .ok_or_else(|| capture_3d_unavailable("shared map closed"))?;
        let playing = studio.pie.take();
        let stamp = studio.stamp_corner;
        tab.swap_with_active(studio);
        let outcome = capture(studio, false, &mut **host);
        tab.swap_with_active(studio);
        studio.stamp_corner = stamp;
        studio.pie = playing;
        studio.parked_maps.insert(key, tab);
        outcome
    }

    fn set_actor(&mut self, actor: &str) {
        self.studio.undo.set_actor(actor);
        for tab in self.studio.parked_maps.values_mut() {
            tab.undo.set_actor(actor);
        }
    }
}

impl Lender for SharedMap<'_, '_> {
    fn game_frame(&mut self) -> Result<Vec<u8>, Value> {
        self.observe_game_frame(Default::default())
            .map(|frame| frame.png)
    }

    fn observe_game_frame(
        &mut self,
        request: engine_mcp::embed::GameFrameRequest,
    ) -> Result<engine_mcp::embed::GameFrame, Value> {
        use engine_mcp::embed::game_frame_unavailable;
        let host = self
            .host
            .as_mut()
            .ok_or_else(|| game_frame_unavailable("no renderer in this pump"))?;
        let supports_3d = host.supports_3d_game_frame();
        let mut capture = |s: &StudioState| {
            if engine_scene::viewport::gizmo3d::document_space(&s.doc)
                == engine_scene::document::Space::ThreeD
                && !supports_3d
            {
                return Err(game_frame_unavailable("no 3D renderer in this pump"));
            }
            crate::observation::live(s, request, &mut |moment| host.render_game_frame(moment))
        };
        let studio = &mut *self.studio;
        if studio.undo.origin() == self.origin {
            return capture(studio);
        }

        // Lend the parked tab only for this synchronous read. Activating it
        // normally would stop Play, refresh drafts and change the person's UI.
        let key = studio
            .parked_maps
            .iter()
            .find(|(_, tab)| tab.undo.origin() == self.origin)
            .map(|(key, _)| key.clone())
            .ok_or_else(|| game_frame_unavailable("shared map closed"))?;
        let mut tab = studio
            .parked_maps
            .remove(&key)
            .ok_or_else(|| game_frame_unavailable("shared map closed"))?;
        let playing = studio.pie.take();
        let stamp = studio.stamp_corner;
        tab.swap_with_active(studio);
        let frame = capture(studio);
        tab.swap_with_active(studio);
        studio.stamp_corner = stamp;
        studio.pie = playing;
        studio.parked_maps.insert(key, tab);
        frame
    }

    fn unsaved_animators(&self) -> Vec<engine_scene::drafts::UnsavedDraft> {
        self.studio.unsaved_animators()
    }

    fn live_pin(&mut self, call: engine_mcp::embed::LivePinCall<'_>) -> Result<Value, Value> {
        use crate::play_pins::{LivePinRequest, PinTarget};
        use engine_mcp::embed::{game_frame_unavailable, studio_play_unavailable};
        let studio = &mut *self.studio;
        // Play runs on the active tab: a parked shared map is never swapped in for a pin.
        if studio.undo.origin() != self.origin {
            return Err(studio.no_parked_pin(self.origin, "source").map_or_else(
                || studio_play_unavailable("shared map is parked"),
                |refused| refused.wire(),
            ));
        }
        let request = LivePinRequest {
            target: call
                .entity
                .map_or(PinTarget::Player, |id| PinTarget::Entity(SceneEntityId(id))),
            note: call.note.to_owned(),
            category: call.category,
            expected_tick: call.expected_tick,
        };
        // The person's selection, note draft, category, drawer, focus and pause stay theirs.
        let plan = studio.plan_live_pin(&request).map_err(|e| e.wire())?;
        // Checked before a dry run answers, so a plan is approved only where it can be written.
        let host = self
            .host
            .as_mut()
            .ok_or_else(|| game_frame_unavailable("no renderer in this pump"))?;
        if call.dry_run {
            return Ok(plan.wire(None, studio.pins_revision(), call.actor));
        }
        // The frame the person's Save captures: the paused game, as the renderer draws it.
        let frame =
            crate::observation::still(studio, &mut |moment| host.render_game_frame(moment))?;
        // Never the person's system clipboard.
        let clipboard = engine_debug::MemoryClipboard::new();
        let receipt = studio
            .commit_live_pin(plan.clone(), &frame, &clipboard, call.actor)
            .map_err(|e| e.wire())?;
        Ok(plan.wire(Some(&receipt), receipt.pins_revision, call.actor))
    }

    fn pin_data_root(&self) -> Option<PathBuf> {
        Some(self.studio.pin_data_root())
    }

    fn shared_map_autosave_owned(&self) -> bool {
        let s = &*self.studio;
        let (path, owned) = if s.undo.origin() == self.origin {
            (&s.scene_path, s.autosave_owned.as_deref())
        } else if let Some(t) = s
            .parked_maps
            .values()
            .find(|t| t.undo.origin() == self.origin)
        {
            (&t.scene_path, t.autosave_owned.as_deref())
        } else {
            return false;
        };
        owned.is_some_and(|sha| {
            engine_scene::document::map_recovery_digest(path).as_deref() == Some(sha)
        })
    }

    fn shared_map_accepted_recovery(&self) -> Option<(u64, u64, u64, String)> {
        let s = &*self.studio;
        let rec = if s.undo.origin() == self.origin {
            s.accepted_recovery.as_ref()
        } else {
            s.parked_maps
                .values()
                .find(|t| t.undo.origin() == self.origin)
                .and_then(|t| t.accepted_recovery.as_ref())
        }?;
        Some((self.origin, rec.0, rec.1, rec.2.clone()))
    }

    fn lend(&mut self) -> LentMap<'_> {
        let s = &mut *self.studio;
        // A backstop, as on tab activation: the locks lent index the lent map's own layers.
        if s.undo.origin() == self.origin {
            s.sync_layers();
        } else {
            s.sync_parked_layers(self.origin);
        }
        let active_locks = s.locked_layers();
        if s.undo.origin() != self.origin
            && let Some(tab) = s
                .parked_maps
                .values_mut()
                .find(|t| t.undo.origin() == self.origin)
        {
            let locked_layers = tab.locked_layers();
            return LentMap {
                doc: &mut tab.doc,
                history: &mut tab.undo,
                play_pair: &mut tab.play_pair,
                registry: &mut s.registry,
                prefabs: &mut s.prefabs,
                known: &mut s.known_maps,
                materials: &mut s.material_drafts,
                sprites: &mut s.sprite_drafts,
                scripts: &mut s.scripts.drafts,
                prefab_drafts: &mut s.prefab_drafts,
                loop_drafts: &mut s.loop_drafts,
                pins: &mut s.pin_history,
                scene_path: &tab.scene_path,
                locked_layers,
            };
        }
        // The active map; when it is not the shared one, the pump lends nothing and says so.
        LentMap {
            doc: &mut s.doc,
            history: &mut s.undo,
            play_pair: &mut s.play_pair,
            registry: &mut s.registry,
            prefabs: &mut s.prefabs,
            known: &mut s.known_maps,
            materials: &mut s.material_drafts,
            sprites: &mut s.sprite_drafts,
            scripts: &mut s.scripts.drafts,
            prefab_drafts: &mut s.prefab_drafts,
            loop_drafts: &mut s.loop_drafts,
            pins: &mut s.pin_history,
            scene_path: &s.scene_path,
            locked_layers: active_locks,
        }
    }
}

#[test]
fn game_frame_failure_returns_the_parked_tab_and_keeps_the_current_play_session() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&root).unwrap();
    let active = studio.scene_path.clone();
    let parked = active.with_file_name("parked.scene.json");
    studio.save_scene_to(&parked).unwrap();
    let origin = studio.undo.origin();
    studio.open_project_file("scenes/meadowbrook.scene.json");
    studio.start_play().unwrap();
    let active_origin = studio.undo.origin();
    assert_ne!(active_origin, origin);
    let mut fail_capture = |held: &StudioState| {
        assert!(held.pie.is_none());
        assert_eq!(held.scene_path, parked);
        Err("GPU readback failed".into())
    };
    let mut lender = SharedMap {
        studio: &mut studio,
        origin,
        activity: Default::default(),
        host: Some(&mut fail_capture),
    };
    let error = lender.game_frame().unwrap_err();
    assert_eq!(error["code"], "game_frame_failed");
    assert_eq!(error["got"], "GPU readback failed");
    assert_eq!(lender.lend().scene_path, parked);
    assert_eq!(studio.scene_path, active);
    assert_eq!(studio.undo.origin(), active_origin);
    assert!(studio.pie.is_some());
}

#[test]
fn a_3d_map_game_frame_requires_a_3d_capable_host() {
    let mut studio = StudioState::new_with_sample();
    studio.doc = engine_scene::starter::maps::blank_3d("Yard", &studio.registry).unwrap();
    let origin = studio.undo.origin();
    let mut never_2d_only = |_: &StudioState| panic!("2D closure cannot draw a 3D game frame");
    let error = SharedMap {
        studio: &mut studio,
        origin,
        activity: Default::default(),
        host: Some(&mut never_2d_only),
    }
    .game_frame()
    .unwrap_err();
    assert_eq!(error["code"], "game_frame_unavailable", "{error}");
}

#[cfg(test)]
mod loop_tests {
    use super::*;
    use engine_sprite::project::sound_loop::LoopDraft;

    const SOUND: &str = "bell.wav";

    fn log_new_loop(draft: LoopDraft) -> Vec<String> {
        let mut studio = StudioState::new_with_sample();
        studio.console.clear();
        studio.loop_drafts.insert(SOUND.into(), draft);
        studio.after_foreign_loops((BTreeMap::new(), 0), &PumpReport::default());
        studio.console.into_iter().map(|entry| entry.text).collect()
    }

    #[test]
    fn loop_opened_and_edited_in_one_pump_is_not_recovery() {
        let root = tempfile::tempdir().unwrap();
        let mut draft = LoopDraft::new([0, 8], 8, None, root.path(), SOUND);
        assert!(!draft.recover());
        draft.set([1, 6]).unwrap();
        assert_eq!(
            log_new_loop(draft),
            [
                "An agent opened loop points for `bell.wav`.",
                "An agent edited loop points for `bell.wav`.",
            ]
        );
    }

    /// Runs `agent` as one pump's requests on a Studio holding a dirty draft of [`SOUND`].
    fn log_pump(root: &std::path::Path, agent: impl FnOnce(&mut StudioState)) -> Vec<String> {
        let mut studio = StudioState::new_with_sample();
        let (draft, _) = studio
            .loop_drafts
            .open(SOUND, || LoopDraft::new([0, 8], 8, None, root, SOUND));
        draft.set([1, 6]).unwrap();
        studio.console.clear();
        let before = studio.loop_revisions();
        agent(&mut studio);
        studio.after_foreign_loops(before, &PumpReport::default());
        studio.console.into_iter().map(|entry| entry.text).collect()
    }

    fn reopen(studio: &mut StudioState, root: &std::path::Path) {
        studio
            .loop_drafts
            .open(SOUND, || LoopDraft::new([0, 8], 8, None, root, SOUND));
    }

    #[test]
    fn a_save_then_reload_in_one_pump_logs_both_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut studio = StudioState::new_with_sample();
        let (draft, _) = studio
            .loop_drafts
            .open(SOUND, || LoopDraft::new([0, 8], 8, None, &root, SOUND));
        draft.set([1, 6]).unwrap();
        let before = studio.loop_revisions();
        studio.console.clear();

        // A longer recording accepts the save. Only reload adopts its new frame count.
        std::fs::write(
            root.join(SOUND),
            engine_audio::encode_wav(&[0.; 12], 1, 8000),
        )
        .unwrap();
        let draft = studio.loop_drafts.get_mut(SOUND).unwrap();
        let mut report = PumpReport::default();
        draft.save().unwrap();
        report
            .loop_saves
            .push((SOUND.into(), draft.revision(), draft.saved_range()));
        assert!(draft.reload(false).unwrap().1);
        report
            .loop_reloads
            .push((SOUND.into(), draft.revision(), draft.saved_range()));
        studio.after_foreign_loops(before, &report);
        let lines: Vec<_> = studio
            .console
            .iter()
            .map(|entry| entry.text.as_str())
            .collect();
        assert_eq!(
            lines,
            [
                "An agent saved loop points for `bell.wav`.",
                "An agent reloaded loop points for `bell.wav`.",
            ]
        );
    }

    #[test]
    fn a_reload_then_save_in_one_pump_logs_both_in_revision_order() {
        // The pump reports saves and reloads in separate lists. Studio replays them by
        // revision, so a reload followed by an edited save logs each once, reload first.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .loop_drafts
            .open(SOUND, || LoopDraft::new([0, 8], 8, None, &root, SOUND));
        let before = studio.loop_revisions();
        studio.console.clear();

        std::fs::write(
            root.join(SOUND),
            engine_audio::encode_wav(&[0.; 12], 1, 8000),
        )
        .unwrap();
        let draft = studio.loop_drafts.get_mut(SOUND).unwrap();
        let mut report = PumpReport::default();
        assert!(draft.reload(false).unwrap().1);
        report
            .loop_reloads
            .push((SOUND.into(), draft.revision(), draft.saved_range()));
        draft.set([1, 6]).unwrap();
        draft.save().unwrap();
        report
            .loop_saves
            .push((SOUND.into(), draft.revision(), draft.saved_range()));
        studio.after_foreign_loops(before, &report);
        let lines: Vec<_> = studio
            .console
            .iter()
            .map(|entry| entry.text.as_str())
            .collect();
        assert_eq!(
            lines,
            [
                "An agent reloaded loop points for `bell.wav`.",
                "An agent saved loop points for `bell.wav`.",
            ]
        );
    }

    #[test]
    fn an_agent_discarding_loop_points_is_logged() {
        let root = tempfile::tempdir().unwrap();
        let log = log_pump(root.path(), |studio| {
            assert!(studio.loop_drafts.discard(SOUND, false).unwrap());
        });
        assert_eq!(log, ["An agent discarded loop points for `bell.wav`."]);
    }

    #[test]
    fn a_discard_then_read_in_one_pump_is_logged_as_discarded_then_opened() {
        let root = tempfile::tempdir().unwrap();
        let log = log_pump(root.path(), |studio| {
            assert!(studio.loop_drafts.discard(SOUND, false).unwrap());
            reopen(studio, root.path());
        });
        assert_eq!(
            log,
            [
                "An agent discarded loop points for `bell.wav`.",
                "An agent opened loop points for `bell.wav`.",
            ]
        );
    }

    #[test]
    fn only_a_discard_in_the_pump_is_logged_as_one() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path();
        // Studio's own discard before the pump is not the agent's.
        let mut studio = StudioState::new_with_sample();
        let (draft, _) = studio
            .loop_drafts
            .open(SOUND, || LoopDraft::new([0, 8], 8, None, path, SOUND));
        draft.set([1, 6]).unwrap();
        studio.loop_drafts.discard(SOUND, false).unwrap();
        reopen(&mut studio, path);
        studio.console.clear();
        let before = studio.loop_revisions();
        studio.after_foreign_loops(before, &PumpReport::default());
        assert!(studio.console.is_empty());
        // A clean draft's discard changes nothing, and a closed tab is not a discard.
        let clean = log_pump(path, |studio| {
            let draft = studio.loop_drafts.get_mut(SOUND).unwrap();
            draft.set([0, 8]).unwrap();
            assert!(!studio.loop_drafts.discard(SOUND, false).unwrap());
        });
        assert_eq!(clean, ["An agent edited loop points for `bell.wav`."]);
        assert!(
            log_pump(path, |studio| {
                studio.loop_drafts.remove(SOUND);
            })
            .is_empty()
        );
    }

    #[test]
    fn loop_opened_from_recovery_reports_recovery() {
        let root = tempfile::tempdir().unwrap();
        let open = || LoopDraft::new([0, 8], 8, None, root.path(), SOUND);
        let mut previous = open();
        previous.set([1, 6]).unwrap();
        previous.write_recovery().unwrap();

        let mut draft = open();
        assert!(draft.recover());
        assert_eq!(draft.range(), [1, 6]);
        assert_eq!(
            log_new_loop(draft),
            ["An agent recovered loop points for `bell.wav`."]
        );
    }
}

#[cfg(test)]
mod prefab_tests {
    use super::*;
    use engine_scene::{
        PrefabDocument, PrefabRegistry,
        drafts::{PrefabDrafts, PrefabOp},
    };

    const CRATE: &str = "prefabs/crate.prefab.json";

    fn crate_prefab(studio: &StudioState) -> PrefabDocument {
        let collider = studio.registry.get("engine.collider2d").unwrap();
        PrefabDocument::new("prop.crate", "Crate", "Props")
            .with_component("engine.collider2d", (collider.default_json)())
    }

    fn sensor(drafts: &mut PrefabDrafts, studio: &StudioState) {
        let op = PrefabOp::Field {
            component: "engine.collider2d".into(),
            field: "sensor".into(),
            value: json!(true),
        };
        drafts
            .apply(CRATE, None, op, &studio.registry, None, false)
            .unwrap();
    }

    /// The Console lines for prefab drafts that appeared in one pump, as `drafts` holds them.
    fn log_new_prefabs(
        studio: &mut StudioState,
        open: impl FnOnce(&mut PrefabDrafts, &StudioState),
    ) -> Vec<String> {
        let mut drafts = PrefabDrafts::new();
        open(&mut drafts, studio);
        studio.prefab_drafts = drafts;
        studio.console.clear();
        studio.after_foreign_prefabs(&BTreeMap::new());
        std::mem::take(&mut studio.console)
            .into_iter()
            .map(|entry| entry.text)
            .collect()
    }

    /// An agent that opens and edits a prefab in one pump is shown doing both, however its
    /// requests fell between Studio's frames.
    #[test]
    fn prefab_opened_and_edited_in_one_pump_logs_both() {
        let mut studio = StudioState::new_with_sample();
        let opened = log_new_prefabs(&mut studio, |drafts, studio| {
            drafts.hold(CRATE, crate_prefab(studio), false);
        });
        assert_eq!(
            opened,
            ["An agent opened prefab `prefabs/crate.prefab.json`."]
        );
        let edited = log_new_prefabs(&mut studio, |drafts, studio| {
            drafts.hold(CRATE, crate_prefab(studio), false);
            sensor(drafts, studio);
        });
        assert_eq!(
            edited,
            [
                "An agent opened prefab `prefabs/crate.prefab.json`.",
                "An agent edited prefab `prefabs/crate.prefab.json`.",
            ]
        );
    }

    /// Unsaved edits read back from a crash-recovery copy are not called the agent's.
    #[test]
    fn prefab_opened_from_recovery_is_not_an_agent_edit() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut studio = StudioState::new_with_sample();
        let file = root.join(CRATE);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        crate_prefab(&studio).save_to_path(&file).unwrap();
        let mut previous = PrefabDrafts::new();
        previous
            .open(root, CRATE, &PrefabRegistry::new(), "prop.crate")
            .unwrap();
        sensor(&mut previous, &studio);
        assert!(previous.write_recovery_under(root).is_empty());

        let lines = log_new_prefabs(&mut studio, |drafts, _| {
            let opened = drafts
                .open(root, CRATE, &PrefabRegistry::new(), "prop.crate")
                .unwrap();
            assert!(opened.recovered);
            assert!(drafts.get(CRATE).unwrap().dirty());
        });
        assert_eq!(
            lines,
            ["An agent opened prefab `prefabs/crate.prefab.json`."]
        );
    }
}
