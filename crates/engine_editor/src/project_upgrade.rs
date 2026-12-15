//! Studio's project upgrade: the offer when an older project opens, and the Project upgrade
//! window (dry-run report, apply, history, restore). It runs the same `engine_upgrade`
//! operations with the same registry as MCP's `project_upgrade` tool, so both write the same
//! files and read each other's records.
use crate::StudioState;
use engine_upgrade::{
    PlanStatus, Registry,
    fs::{self, ApplyReceipt, Inspection, RecordSummary, RestoreReceipt, UpgradeError},
};
use std::path::PathBuf;

/// Who Studio's upgrade records name.
pub const STUDIO_ACTOR: &str = engine_scene::actor::STUDIO;

fn message(e: UpgradeError) -> String {
    format!("{} {}", e.message, e.hint)
}

fn registry() -> Result<Registry, String> {
    engine_sprite::upgrade::project_registry().map_err(|e| e.to_string())
}

impl StudioState {
    fn upgrade_root(&self) -> Result<PathBuf, String> {
        self.files
            .project_root
            .clone()
            .ok_or_else(|| "Open a project folder first.".to_owned())
    }

    /// Judges the open project again after it opened: an offer is kept when something needs
    /// upgrading or an earlier upgrade stopped part-way, and the window is asked to show it.
    /// A project that cannot be judged opens the window too, which then shows why.
    pub(crate) fn refresh_project_upgrade_offer(&mut self) {
        match self.inspect_project_upgrade() {
            Ok(i) => {
                let offer = i.plan.status != PlanStatus::Current || !i.interrupted.is_empty();
                self.upgrade_prompt = offer;
                self.upgrade_offer = offer.then_some(i);
            }
            Err(_) => {
                self.upgrade_offer = None;
                self.upgrade_prompt = true;
            }
        }
    }

    /// What the open project would need upgraded, as found when it opened. `None` when it is
    /// current (or no project folder is open).
    pub fn project_upgrade_offer(&self) -> Option<&Inspection> {
        self.upgrade_offer.as_ref()
    }

    /// Whether the window should open on its own for a fresh offer; asking clears it.
    pub(crate) fn take_project_upgrade_prompt(&mut self) -> bool {
        std::mem::take(&mut self.upgrade_prompt)
    }

    /// The dry run: what upgrading the open project would change, with its `plan_id`.
    /// Nothing is written.
    pub fn inspect_project_upgrade(&self) -> Result<Inspection, String> {
        fs::inspect(&self.upgrade_root()?, &registry()?).map_err(message)
    }

    /// Applies the reviewed plan `plan_id` with a backup, then reopens the project from disk.
    /// Refused while anything is unsaved: the upgrade rewrites project files.
    pub fn apply_project_upgrade(&mut self, plan_id: &str) -> Result<ApplyReceipt, String> {
        let root = self.upgrade_root()?;
        self.refuse_upgrade_while_sharing()?;
        self.refuse_upgrade_with_unsaved_work()?;
        // This window is clean now; it lets its own lock go at once rather than next frame.
        self.sync_unsaved_lock();
        let _writer = take_writer_lock(&root)?;
        let _no_edits = exclude_unsaved_work(&root)?;
        let receipt = fs::apply(&root, &registry()?, plan_id, STUDIO_ACTOR).map_err(message)?;
        let done = format!(
            "Upgrade {} was applied ({} file(s); the originals are in {}),",
            receipt.record,
            receipt.files.len(),
            receipt.backup
        );
        self.reopen_after_upgrade(&root, &done)?;
        Ok(receipt)
    }

    /// Restores (undoes) upgrade `record`, then reopens the project from disk.
    pub fn restore_project_upgrade(&mut self, record: u64) -> Result<RestoreReceipt, String> {
        let root = self.upgrade_root()?;
        self.refuse_upgrade_while_sharing()?;
        self.refuse_upgrade_with_unsaved_work()?;
        // This window is clean now; it lets its own lock go at once rather than next frame.
        self.sync_unsaved_lock();
        let _writer = take_writer_lock(&root)?;
        let _no_edits = exclude_unsaved_work(&root)?;
        let receipt = fs::restore(&root, record, STUDIO_ACTOR).map_err(message)?;
        let done = format!("Upgrade {record} was {},", receipt.status);
        self.reopen_after_upgrade(&root, &done)?;
        Ok(receipt)
    }

    /// Refused while Studio shares its map with agents: the upgrade rewrites and reopens the
    /// map they are editing, and Studio holds the project's writer lock for them.
    fn refuse_upgrade_while_sharing(&self) -> Result<(), String> {
        match self.sharing_status() {
            Some(s) => Err(format!(
                "Not upgrading: Studio shares `{}` with agents, and the upgrade would rewrite the \
                 map they are editing. Stop sharing (Command Palette: Share Map with Agents / \
                 Stop Sharing), then upgrade again.",
                s.map
            )),
            None => Ok(()),
        }
    }

    /// The open project's upgrades, oldest first.
    pub fn project_upgrade_history(&self) -> Result<Vec<RecordSummary>, String> {
        fs::history(&self.upgrade_root()?).map_err(message)
    }

    /// Upgrade `record`'s full record: its report, files and backup hashes.
    pub fn project_upgrade_report(&self, record: u64) -> Result<serde_json::Value, String> {
        fs::read_record(&self.upgrade_root()?, record).map_err(message)
    }

    fn refuse_upgrade_with_unsaved_work(&self) -> Result<(), String> {
        if self.has_any_unsaved_changes() {
            return Err(
                "Save or discard the project's unsaved edits first; the upgrade rewrites project files."
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// Reads the project again from the rewritten files. If it cannot be reopened, it stays
    /// open as it was, so the upgrade can still be restored from this window.
    fn reopen_after_upgrade(&mut self, root: &std::path::Path, done: &str) -> Result<(), String> {
        // The upgrade rewrote files Studio may hold clean drafts of (materials); unsaved ones
        // were refused before it ran.
        self.material_drafts.close_saved(root);
        self.files.project_root = None;
        self.open_project_directory(root).map_err(|e| {
            self.files.project_root = Some(root.to_owned());
            format!(
                "{done} but the project could not be reopened: {e}. Studio still shows it as it was before; open the project again."
            )
        })
    }
}

/// The Project upgrade window.
#[derive(Default)]
pub(crate) struct Panel {
    open: bool,
    /// The project the window last read; another project opening refreshes it.
    root: Option<PathBuf>,
    inspection: Option<Inspection>,
    history: Vec<RecordSummary>,
    show_report: bool,
    note: Option<String>,
}

impl Panel {
    /// Opens the window (File menu) with a fresh dry run.
    pub(crate) fn open(&mut self, studio: &StudioState) {
        self.open = true;
        self.note = None;
        self.refresh(studio);
    }

    /// Reads the open project again. A note already shown (such as an apply's outcome) is kept.
    fn refresh(&mut self, studio: &StudioState) {
        self.root = studio.files.project_root.clone();
        match studio.inspect_project_upgrade() {
            Ok(i) => self.inspection = Some(i),
            Err(e) => {
                self.inspection = None;
                self.note.get_or_insert(e);
            }
        }
        self.history = studio.project_upgrade_history().unwrap_or_default();
    }

    pub(crate) fn show(&mut self, ctx: &egui::Context, studio: &mut StudioState) {
        if studio.take_project_upgrade_prompt() {
            self.open(studio);
        }
        if !self.open {
            return;
        }
        if self.root != studio.files.project_root {
            self.note = None;
            self.show_report = false;
            self.refresh(studio);
        }
        let mut open = true;
        let mut close = false;
        egui::Window::new("Project upgrade")
            .open(&mut open)
            .default_width(560.0)
            .show(ctx, |ui| {
                close = self.contents(ui, studio);
            });
        self.open = open && !close;
    }

    /// Draws the window's contents. Returns whether "Not now" closed it.
    fn contents(&mut self, ui: &mut egui::Ui, studio: &mut StudioState) -> bool {
        let mut close = false;
        let mut action: Option<Action> = None;
        if let Some(i) = &self.inspection {
            let c = &i.plan.counts;
            ui.label(match i.plan.status {
                PlanStatus::Current => "This project is current: nothing to upgrade.".to_owned(),
                PlanStatus::Ready => format!(
                    "This project was made with an older Patina. {} file(s) to upgrade, {} already current. \
                     A backup is kept and the upgrade can be restored.",
                    c.upgrade, c.current
                ),
                PlanStatus::Blocked => format!(
                    "{} file(s) cannot be upgraded by this Patina; nothing will be written. Read the report.",
                    c.blocked
                ),
            });
            for r in &i.interrupted {
                ui.label(format!(
                    "Upgrade {} stopped part-way. Restore it before upgrading again.",
                    r.id
                ));
                if ui.button(format!("Restore upgrade {}", r.id)).clicked() {
                    action = Some(Action::Restore(r.id));
                }
            }
            ui.horizontal(|ui| {
                let ready = i.plan.status == PlanStatus::Ready && i.interrupted.is_empty();
                if ui
                    .add_enabled(ready, egui::Button::new("Upgrade"))
                    .clicked()
                {
                    action = Some(Action::Apply(i.plan.plan_id.clone()));
                }
                if ui.button("Review report").clicked() {
                    self.show_report = !self.show_report;
                }
                if ui.button("Check again").clicked() {
                    action = Some(Action::Refresh);
                }
                if ui.button("Not now").clicked() {
                    close = true;
                }
            });
            if i.plan.status == PlanStatus::Ready {
                ui.label(destructive("project.upgrade.apply"));
            }
            if self.show_report {
                egui::ScrollArea::vertical()
                    .max_height(280.0)
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(
                            egui::RichText::new(i.plan.to_text()).monospace(),
                        ));
                    });
            }
            if i.skipped_count > 0 {
                let listed: Vec<String> = i
                    .skipped
                    .iter()
                    .take(5)
                    .map(|n| format!("{} ({})", n.path, n.reason))
                    .collect();
                ui.label(format!(
                    "{} entr(ies) could not be looked into, so nothing in them is upgraded: {}{}",
                    i.skipped_count,
                    listed.join(", "),
                    if i.skipped_count > 5 { ", …" } else { "" }
                ));
            }
        } else if ui.button("Check again").clicked() {
            action = Some(Action::Refresh);
        }
        let restorable = self
            .inspection
            .as_ref()
            .is_some_and(|i| !i.interrupted.is_empty())
            || self.history.iter().any(|r| r.status == "applied");
        if !self.history.is_empty() {
            ui.separator();
            ui.label("Earlier upgrades");
            for r in &self.history {
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "Upgrade {}: {} by {}, {} file(s)",
                        r.id, r.status, r.actor, r.files
                    ));
                    if r.status == "applied"
                        && ui.button(format!("Restore upgrade {}", r.id)).clicked()
                    {
                        action = Some(Action::Restore(r.id));
                    }
                });
            }
        }
        if restorable {
            ui.label(destructive("project.upgrade.restore"));
        }
        if let Some(note) = &self.note {
            ui.separator();
            ui.label(note);
        }
        match action {
            Some(Action::Apply(plan_id)) => {
                self.note = Some(match studio.apply_project_upgrade(&plan_id) {
                    Ok(r) => format!(
                        "Upgraded {} file(s). The originals are in {}; restore upgrade {} to undo.",
                        r.files.len(),
                        r.backup,
                        r.record
                    ),
                    Err(e) => e,
                });
                studio.take_project_upgrade_prompt();
                self.refresh(studio);
            }
            Some(Action::Restore(id)) => {
                self.note = Some(match studio.restore_project_upgrade(id) {
                    Ok(r) => format!(
                        "Upgrade {id} {}: {} file(s) put back, {} removed.",
                        r.status,
                        r.restored.len(),
                        r.removed.len()
                    ),
                    Err(e) => e,
                });
                studio.take_project_upgrade_prompt();
                self.refresh(studio);
            }
            Some(Action::Refresh) => {
                self.note = None;
                self.refresh(studio);
            }
            None => {}
        }
        close
    }
}

enum Action {
    Apply(String),
    Restore(u64),
    Refresh,
}

/// The window's line for destructive command `id`: the shared description MCP's `docs_search`
/// gives, so Studio and agents describe the same commands alike.
fn destructive(id: &str) -> String {
    format!(
        "Destructive: {}",
        engine_scene::tier::description(id).unwrap_or_default()
    )
}

/// Keeps every Studio window from holding unsaved work in the project for the upgrade's run:
/// refused while another window has some, as the upgrade would rewrite files under it.
/// (This window has none, and has just let its own lock go with `sync_unsaved_lock`.)
fn exclude_unsaved_work(
    root: &std::path::Path,
) -> Result<engine_scene::project::LockGuard, String> {
    match engine_scene::project::exclude_unsaved_work(root) {
        Ok(Ok(lock)) => Ok(lock),
        Ok(Err(why)) => Err(format!(
            "Not upgrading: another {why}, and the upgrade would rewrite the files it holds. \
             Save or discard those edits in that window, then upgrade again."
        )),
        Err(e) => Err(format!(
            "Could not check for unsaved work in Patina Studio: {e}"
        )),
    }
}

/// Takes the project's writer lock for an upgrade's apply or restore and its reopen: refused
/// while an agent's writable MCP session holds it, as the upgrade would rewrite the map that
/// session holds, and held meanwhile so no writable session starts mid-upgrade.
fn take_writer_lock(root: &std::path::Path) -> Result<engine_scene::project::LockGuard, String> {
    engine_scene::project::take_writer_lock(root).map_err(|e| {
        format!(
            "Not upgrading: an agent's MCP session can write this project ({e}), and the \
             upgrade would rewrite the files it holds. Save and close that session (stop its \
             `patina-mcp --write`), then upgrade again."
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn preview_meadowbrook() -> tempfile::TempDir {
        fn copy(from: &Path, to: &Path) {
            std::fs::create_dir_all(to).unwrap();
            for entry in std::fs::read_dir(from).unwrap() {
                let entry = entry.unwrap();
                let target = to.join(entry.file_name());
                if entry.file_type().unwrap().is_dir() {
                    copy(&entry.path(), &target);
                } else {
                    std::fs::copy(entry.path(), target).unwrap();
                }
            }
        }
        let dir = tempfile::tempdir().unwrap();
        copy(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/upgrade/preview1/meadowbrook"),
            dir.path(),
        );
        dir
    }

    /// Draws the window headless and clicks controls by their accessible names.
    struct Harness {
        ctx: egui::Context,
        panel: Panel,
        time: f64,
        /// Each drawn node's accessible name and value, and where it is.
        nodes: Vec<(String, egui::Rect)>,
    }

    impl Harness {
        fn new() -> Self {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            Self {
                ctx,
                panel: Panel::default(),
                time: 0.0,
                nodes: Vec::new(),
            }
        }

        fn frame(&mut self, studio: &mut StudioState, events: Vec<egui::Event>) {
            self.time += 0.1;
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(900.0, 900.0),
                )),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            let ctx = self.ctx.clone();
            let panel = &mut self.panel;
            let mut out = ctx.run_ui(input, |ui| panel.show(ui.ctx(), studio));
            out.textures_delta.clear();
            self.nodes = out
                .platform_output
                .accesskit_update
                .map(|u| {
                    u.nodes
                        .iter()
                        .filter_map(|(_, n)| {
                            let b = n.bounds()?;
                            // AccessKit widens egui's f32 rectangles to f64; narrowing is exact.
                            Some((
                                format!(
                                    "{}{}",
                                    n.label().unwrap_or_default(),
                                    n.value().unwrap_or_default()
                                ),
                                egui::Rect::from_min_max(
                                    egui::pos2(b.x0 as f32, b.y0 as f32),
                                    egui::pos2(b.x1 as f32, b.y1 as f32),
                                ),
                            ))
                        })
                        .collect()
                })
                .unwrap_or_default();
        }

        fn shows(&self, text: &str) -> bool {
            self.nodes.iter().any(|(l, _)| l.contains(text))
        }

        fn click(&mut self, studio: &mut StudioState, label: &str) {
            let pos = self
                .nodes
                .iter()
                .find(|(l, _)| l == label)
                .unwrap_or_else(|| panic!("no {label}: {:?}", self.nodes))
                .1
                .center();
            let press = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            self.frame(studio, vec![egui::Event::PointerMoved(pos), press(true)]);
            self.frame(studio, vec![press(false)]);
            self.frame(studio, Vec::new());
        }
    }

    /// Opening Preview 1's Meadowbrook offers the upgrade; the window's report, Upgrade and
    /// Restore run the shared operations, and the project reopens from disk after each.
    #[test]
    fn studio_offers_applies_and_restores_a_preview_project_upgrade() {
        let project = preview_meadowbrook();
        let root = project.path();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        assert!(studio.project_upgrade_offer().is_some());
        let mut w = Harness::new();
        w.frame(&mut studio, Vec::new());
        w.frame(&mut studio, Vec::new());
        assert!(w.shows("made with an older Patina"), "{:?}", w.nodes);
        w.click(&mut studio, "Review report");
        assert!(w.shows("Created patina.project.json"), "{:?}", w.nodes);
        assert!(
            !root.join("patina.project.json").exists(),
            "reviewing writes nothing"
        );

        assert!(
            w.shows("Destructive: Rewrites project files"),
            "{:?}",
            w.nodes
        );
        assert!(
            !w.shows("Destructive: Writes an upgrade"),
            "nothing to restore yet"
        );
        w.click(&mut studio, "Upgrade");
        assert!(w.shows("Upgraded 1 file(s)"), "{:?}", w.nodes);
        assert!(
            w.shows("Destructive: Writes an upgrade's backed-up originals"),
            "{:?}",
            w.nodes
        );
        assert!(root.join("patina.project.json").is_file());
        assert!(w.shows("This project is current"), "{:?}", w.nodes);
        assert!(
            studio.project_upgrade_offer().is_none(),
            "the reopened project is current"
        );
        assert_eq!(studio.files.project_root.as_deref(), Some(root));
        let history = studio.project_upgrade_history().unwrap();
        assert_eq!(
            (history[0].id, history[0].actor.as_str()),
            (1, STUDIO_ACTOR)
        );

        w.click(&mut studio, "Restore upgrade 1");
        assert!(w.shows("Upgrade 1 restored"), "{:?}", w.nodes);
        assert!(!root.join("patina.project.json").exists());
        assert!(
            studio.project_upgrade_offer().is_some(),
            "the old project is offered again"
        );
    }

    /// The window left open while another project opens reads that project, not the last one.
    #[test]
    fn the_window_reads_the_project_now_open() {
        let old = preview_meadowbrook();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(old.path()).unwrap();
        let mut w = Harness::new();
        w.frame(&mut studio, Vec::new());
        w.frame(&mut studio, Vec::new());
        assert!(w.shows("made with an older Patina"), "{:?}", w.nodes);
        let current = preview_meadowbrook();
        std::fs::write(
            current.path().join("patina.project.json"),
            engine_scene::project::sample_manifest_text(),
        )
        .unwrap();
        studio.open_project_directory(current.path()).unwrap();
        w.frame(&mut studio, Vec::new());
        w.frame(&mut studio, Vec::new());
        assert!(w.shows("This project is current"), "{:?}", w.nodes);
        assert!(!w.shows("Restore upgrade"), "{:?}", w.nodes);
    }

    #[test]
    fn studio_refuses_to_upgrade_with_unsaved_edits_and_current_projects_offer_nothing() {
        let project = preview_meadowbrook();
        let root = project.path();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        let plan = studio.project_upgrade_offer().unwrap().plan.plan_id.clone();
        let layer = studio.doc.tile_layers[0].name.clone();
        let cell = glam::IVec2::new(-40, -40);
        let tile = if studio.doc.tile_layers[0].get_tile(cell) == 5 {
            6
        } else {
            5
        };
        studio
            .paint_specific_tile_at(&layer, cell, tile, None)
            .unwrap();
        assert!(studio.has_any_unsaved_changes());
        let refused = studio.apply_project_upgrade(&plan).unwrap_err();
        assert!(refused.contains("unsaved edits"), "{refused}");
        assert!(!root.join("patina.project.json").exists());

        let current = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(current.path().join("scenes")).unwrap();
        std::fs::copy(
            root.join("scenes/meadowbrook.scene.json"),
            current.path().join("scenes/meadowbrook.scene.json"),
        )
        .unwrap();
        std::fs::write(
            current.path().join("patina.project.json"),
            engine_scene::project::sample_manifest_text(),
        )
        .unwrap();
        let mut fresh = StudioState::new_with_sample();
        fresh.open_project_directory(current.path()).unwrap();
        assert!(fresh.project_upgrade_offer().is_none());
        assert!(!fresh.take_project_upgrade_prompt());
    }

    /// A material Studio opened, unedited, before an upgrade or a restore rewrote it reopens
    /// from the rewritten file: editing and saving it then works, with no "changed on disk"
    /// refusal from a draft still holding the old text.
    #[test]
    fn a_clean_material_draft_reopens_after_an_upgrade_or_its_restore() {
        fn project_with_water() -> (tempfile::TempDir, StudioState) {
            let project = preview_meadowbrook();
            let src = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/upgrade/preview1/materials");
            for f in ["water.material.json", "water.wgsl"] {
                std::fs::copy(src.join(f), project.path().join(f)).unwrap();
            }
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(project.path()).unwrap();
            (project, studio)
        }
        fn open_water(studio: &mut StudioState) -> &mut engine_scene::drafts::MaterialDraft {
            let root = studio.files.project_root.clone().unwrap();
            studio
                .material_drafts
                .open(&root, "water.material.json")
                .unwrap()
        }
        fn upgrade(studio: &mut StudioState) {
            let plan = studio.project_upgrade_offer().unwrap().plan.plan_id.clone();
            studio.apply_project_upgrade(&plan).unwrap();
        }
        fn edit_and_save(studio: &mut StudioState) -> Result<(), String> {
            let draft = open_water(studio);
            let text = draft.text().replacen("2.0", "3.0", 1);
            draft.set_text(text);
            draft.save()
        }

        // Opened before the upgrade (Preview 1 text), saved after it.
        let (project, mut studio) = project_with_water();
        open_water(&mut studio);
        upgrade(&mut studio);
        edit_and_save(&mut studio).unwrap();
        let saved = std::fs::read_to_string(project.path().join("water.material.json")).unwrap();
        assert!(
            saved.contains("\"version\": 1") && saved.contains("3.0"),
            "{saved}"
        );

        // Opened after the upgrade (version 1 text), saved after its restore.
        let (project, mut studio) = project_with_water();
        upgrade(&mut studio);
        open_water(&mut studio);
        let record = studio.project_upgrade_history().unwrap()[0].id;
        studio.restore_project_upgrade(record).unwrap();
        edit_and_save(&mut studio).unwrap();
        let saved = std::fs::read_to_string(project.path().join("water.material.json")).unwrap();
        assert!(saved.contains("3.0"), "{saved}");
    }
}
