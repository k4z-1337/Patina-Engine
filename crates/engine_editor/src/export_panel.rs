//! Unified Studio export menu listing Web, Windows, macOS and Linux targets.
//! Native desktop builds run on their matching host OS; other desktop targets stay visible
//! and disabled with a plain host-OS explanation.
//!
//! The window checks the scene with the same [`preflight_export`] MCP `scene_export` runs
//! with `dry_run`, and exports with the same [`export_scene`]. Both run on a worker thread,
//! so hashing and copying a large player never freezes Studio.
use crate::StudioState;
use engine_sprite::project::export::{
    ExportIssue, ExportTarget, available_targets, export_scene, preflight_export,
    template_for_scene,
};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    sync::mpsc,
    time::Duration,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Check,
    Export,
}

type ExportResult = Result<Value, Box<ExportIssue>>;

fn generation_issue(error: engine_upgrade::fs::UpgradeError) -> Box<ExportIssue> {
    let mut issue = ExportIssue::new(
        error.code,
        error.path.unwrap_or_else(|| "project".into()),
        error.message,
        error.hint,
    );
    if let Some(comparison) = error.comparison {
        issue.expected = comparison.expected;
        issue.got = comparison.got;
        return issue;
    }
    // Keep the original filesystem diagnostic as the observed value when
    // the guard provides no more specific comparison.
    match issue.code {
        "upgrade.generation_changed" => {
            issue.expected = "the project generation loaded in Studio".into();
            issue.got = "a different project generation on disk".into();
        }
        "upgrade.project_missing" => {
            issue.expected = "the open project folder at its original path".into();
            issue.got = "project folder missing".into();
        }
        "upgrade.interrupted" => {
            issue.expected = "a completed upgrade or restore".into();
            issue.got = format!("unfinished apply or restore recorded in {}", issue.path);
        }
        "upgrade.busy" => issue.expected = "a project available for shared reading".into(),
        _ => issue.expected = "a readable project and upgrade journal".into(),
    }
    issue
}

struct Job {
    kind: Kind,
    rx: mpsc::Receiver<ExportResult>,
    obsolete: bool,
}

/// A generation identifies upgrades, not a particular project. Save As
/// can also change the map's folder without an edit or a new revision.
struct ExportSource {
    target: ExportTarget,
    project: Option<PathBuf>,
    scene: PathBuf,
    origin: u64,
    revision: u64,
    generation: Option<String>,
}

impl ExportSource {
    fn matches(&self, studio: &StudioState, target: ExportTarget) -> bool {
        // Studio holds the resolved spelling of each map. Path equality
        // compares normalized components without consulting the filesystem.
        self.target == target
            && self.project == studio.files.project_root
            && self.scene == studio.scene_path
            && self.origin == studio.undo.origin()
            && self.revision == studio.undo.revision()
            && self.generation.as_deref() == studio.loaded_generation_id()
    }
}

pub(super) struct Panel {
    open: bool,
    target: ExportTarget,
    receipt: Option<Value>,
    error: Option<Box<ExportIssue>>,
    /// The latest check of the current target, from [`preflight_export`].
    plan: Option<ExportResult>,
    source: Option<ExportSource>,
    checked: bool,
    job: Option<Job>,
}

impl Default for Panel {
    fn default() -> Self {
        Self {
            open: false,
            target: ExportTarget::host_desktop().unwrap_or(ExportTarget::Web),
            receipt: None,
            error: None,
            plan: None,
            source: None,
            checked: false,
            job: None,
        }
    }
}

impl Panel {
    pub(super) fn open(&mut self) {
        self.open = true;
        self.error = None;
        self.checked = false;
        if !self.target.host_supported() {
            self.target = ExportTarget::host_desktop().unwrap_or(ExportTarget::Web);
        }
    }

    fn select_source(&mut self, studio: &StudioState, target: ExportTarget) {
        if self
            .source
            .as_ref()
            .is_some_and(|source| source.matches(studio, target))
        {
            return;
        }
        self.source = Some(ExportSource {
            target,
            project: studio.files.project_root.clone(),
            scene: studio.scene_path.clone(),
            origin: studio.undo.origin(),
            revision: studio.undo.revision(),
            generation: studio.loaded_generation_id().map(str::to_owned),
        });
        self.checked = false;
        self.plan = None;
        self.error = None;
        self.receipt = None;
        if let Some(job) = &mut self.job {
            // Let the worker finish under its own guard, but never present
            // its result as belonging to a different project or map.
            job.obsolete = true;
        }
    }

    /// Run `kind` for `target` on a worker thread with the player `template`.
    fn spawn(
        &mut self,
        studio: &StudioState,
        kind: Kind,
        target: ExportTarget,
        template: impl FnOnce() -> Result<PathBuf, String>,
    ) -> Result<(), Box<ExportIssue>> {
        let root = studio.files.project_root.clone().ok_or_else(|| {
            ExportIssue::new(
                "export_project_required",
                "project",
                "Open a project folder before exporting.",
                "Choose a project directory in Studio.",
            )
        })?;
        engine_sprite::project::export::check_space(&studio.doc)?;
        // Validate the retained documents before selecting a player or
        // snapshotting any of them. Keep this pin through the worker's
        // last operation, even if the window closes or Studio opens a new map.
        let generation = studio
            .project_generation_guard_typed()
            .and_then(|pin| pin.map_or_else(|| engine_upgrade::fs::project_read(&root), Ok))
            .map_err(generation_issue)?;
        let template = template();
        let (doc, registry, prefabs) = (
            studio.doc.clone(),
            studio.registry.clone(),
            studio.prefabs.clone(),
        );
        // The map's tileset paths are relative to its folder; `None` outside the project.
        let folder = studio.scene_folder();
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("patina-export".into())
            .spawn(move || {
                let out = match kind {
                    Kind::Check => preflight_export(
                        &root,
                        folder.as_deref(),
                        &doc,
                        &registry,
                        &prefabs,
                        target,
                        template.as_deref().map_err(String::as_str),
                    )
                    .and_then(|plan| {
                        serde_json::to_value(plan).map_err(|e| {
                            ExportIssue::new(
                                "internal",
                                "plan",
                                e.to_string(),
                                "Report this export plan bug.",
                            )
                        })
                    }),
                    Kind::Export => {
                        template
                            .map_err(ExportIssue::player_unavailable)
                            .and_then(|template| {
                                export_scene(
                                    &root,
                                    folder.as_deref(),
                                    &doc,
                                    &registry,
                                    &prefabs,
                                    target,
                                    &template,
                                )
                            })
                    }
                };
                drop(generation);
                // The window may have been closed; nobody is waiting then.
                let _ = tx.send(out);
            })
            .map_err(|e| {
                ExportIssue::new(
                    "export_worker_unavailable",
                    "export",
                    format!("Could not start the export: {e}"),
                    "Close other tasks and retry the export.",
                )
            })?;
        self.job = Some(Job {
            kind,
            rx,
            obsolete: false,
        });
        Ok(())
    }

    /// Check the scene for `target` in the background, as MCP `scene_export` `dry_run` does.
    pub(super) fn start_check(&mut self, studio: &StudioState, target: ExportTarget) {
        self.start_check_with(studio, target, || {
            template_for_scene(target, &studio.doc, &studio.registry, &studio.prefabs)
        });
    }

    fn start_check_with(
        &mut self,
        studio: &StudioState,
        target: ExportTarget,
        template: impl FnOnce() -> Result<PathBuf, String>,
    ) {
        self.select_source(studio, target);
        self.checked = true;
        self.plan = None;
        if self
            .error
            .as_ref()
            .is_some_and(|e| e.code.starts_with("upgrade."))
        {
            self.error = None;
        }
        if let Some(reason) = target.unavailable_reason() {
            self.plan = Some(Err(ExportIssue::unsupported_target(reason)));
            return;
        }
        if let Err(e) = self.spawn(studio, Kind::Check, target, template) {
            self.receipt = None;
            self.plan = Some(Err(e));
        }
    }

    /// Export for `target` in the background with the installed player.
    pub(super) fn start_export(
        &mut self,
        studio: &StudioState,
        target: ExportTarget,
    ) -> Result<(), Box<ExportIssue>> {
        self.start_export_with(studio, target, || {
            template_for_scene(target, &studio.doc, &studio.registry, &studio.prefabs)
        })
    }

    /// Export for `target` in the background with the player `template`.
    fn start_export_with(
        &mut self,
        studio: &StudioState,
        target: ExportTarget,
        template: impl FnOnce() -> Result<PathBuf, String>,
    ) -> Result<(), Box<ExportIssue>> {
        self.target = target;
        self.select_source(studio, target);
        self.receipt = None;
        let started = match target.unavailable_reason() {
            Some(reason) => Err(ExportIssue::unsupported_target(reason)),
            None => self.spawn(studio, Kind::Export, target, template),
        };
        self.error = started.as_ref().err().cloned();
        if let Err(error) = &started
            && error.code.starts_with("upgrade.")
        {
            // A previously successful preflight can no longer authorize export.
            self.plan = Some(Err(error.clone()));
        }
        started
    }

    /// Whether a check or export is still running.
    pub(super) fn busy(&self) -> bool {
        self.job.is_some()
    }

    /// Collect a finished check or export, if one finished.
    pub(super) fn poll(&mut self) {
        let Some(job) = &self.job else {
            return;
        };
        let out = match job.rx.try_recv() {
            Ok(out) => out,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => Err(ExportIssue::new(
                "export_worker_stopped",
                "export",
                "The export stopped unexpectedly.",
                "Retry the export and report the problem if it persists.",
            )),
        };
        let kind = job.kind;
        let obsolete = job.obsolete;
        self.job = None;
        if obsolete {
            return;
        }
        match kind {
            Kind::Check => self.plan = Some(out),
            Kind::Export => match out {
                Ok(receipt) => {
                    self.error = None;
                    self.receipt = Some(receipt);
                }
                Err(e) => {
                    self.error = Some(e);
                    self.receipt = None;
                }
            },
        }
    }

    pub(super) fn show(&mut self, ctx: &egui::Context, studio: &StudioState) {
        if !self.open {
            return;
        }
        self.select_source(studio, self.target);
        self.poll();
        if !self.busy() && studio.files.project_root.is_some() && !self.checked {
            self.start_check(studio, self.target);
        }
        if self.busy() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        let mut opened = true;
        egui::Window::new("Export game")
            .open(&mut opened)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.label("Choose a platform target for this scene.");
                ui.add_space(4.0);
                for info in available_targets() {
                    ui.horizontal(|ui| {
                        ui.add_enabled_ui(info.available && !self.busy(), |ui| {
                            if ui
                                .radio_value(&mut self.target, info.target, info.label)
                                .changed()
                            {
                                self.select_source(studio, self.target);
                            }
                        });
                        if let Some(reason) = info.reason {
                            ui.weak(reason);
                        }
                    });
                }
                ui.add_space(6.0);
                if studio.files.project_root.is_none() {
                    ui.weak("Open or create a project directory before exporting.");
                }
                self.show_plan(ui);
                let ready = self
                    .plan
                    .as_ref()
                    .is_some_and(|p| p.as_ref().is_ok_and(|p| p["ready"] == true));
                let can_export = self.target.host_supported()
                    && studio.files.project_root.is_some()
                    && !self.busy()
                    && ready;
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(can_export, egui::Button::new("Export"))
                        .clicked()
                    {
                        let _ = self.start_export(studio, self.target);
                    }
                    if self.busy() {
                        ui.spinner();
                        ui.weak(match self.job.as_ref().map(|j| j.kind) {
                            Some(Kind::Export) => "Exporting…",
                            _ => "Checking the scene…",
                        });
                    }
                });
                if let Some(receipt) = &self.receipt {
                    let dir = receipt["directory"].as_str().unwrap_or_default();
                    let entry = receipt["entry"].as_str().unwrap_or_default();
                    let target = receipt["target"].as_str().unwrap_or_default();
                    let root = studio
                        .files
                        .project_root
                        .as_deref()
                        .unwrap_or_else(|| Path::new("."));
                    ui.separator();
                    ui.label(format!(
                        "Exported {target} build: {}",
                        root.join(dir).display()
                    ));
                    ui.label(format!("Entry: {entry}"));
                    if target == "web" {
                        ui.weak("Serve the exported directory over HTTP to play in a browser.");
                    } else {
                        ui.weak("Run or distribute the exported directory standalone.");
                    }
                }
                if let Some(error) = &self.error {
                    Self::show_issue(ui, error);
                }
            });
        self.open &= opened;
    }

    /// The latest check: what the export holds, or what stops it.
    fn show_plan(&self, ui: &mut egui::Ui) {
        match &self.plan {
            Some(Err(problem)) if self.error.as_ref() != Some(problem) => {
                Self::show_issue(ui, problem);
            }
            None | Some(Err(_)) => {}
            Some(Ok(plan)) => {
                let scripts = plan["scripts"].as_array().map_or(0, Vec::len);
                // Sizes are shown to a tenth of a MiB; precision beyond that does not matter.
                #[allow(clippy::cast_precision_loss, reason = "display only")]
                let mib = plan["estimated_bytes"].as_u64().unwrap_or(0) as f64 / 1_048_576.0;
                ui.label(format!(
                    "{} entities, {} painted tile layers, {} scripts, {} asset files, about {mib:.1} MiB.",
                    plan["entities"], plan["tile_layers"], scripts, plan["asset_count"],
                ));
                for warning in plan["warnings"].as_array().into_iter().flatten() {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        warning.as_str().unwrap_or_default(),
                    );
                }
            }
        }
    }

    fn show_issue(ui: &mut egui::Ui, issue: &ExportIssue) {
        ui.separator();
        ui.colored_label(ui.visuals().error_fg_color, &issue.message);
        ui.monospace(issue.code);
        ui.label(format!("Path  {}", issue.path));
        for (label, value) in [
            ("Entity", &issue.entity),
            ("Component", &issue.component),
            ("Asset", &issue.asset),
        ] {
            if let Some(value) = value {
                ui.label(format!("{label}  {value}"));
            }
        }
        ui.label(format!("Expected  {}", issue.expected));
        ui.label(format!("Got  {}", issue.got));
        ui.strong(&issue.hint);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::sprite_source::SpriteSource;
    use engine_sprite::project::{Edit, SourceFile, SpriteDocument};
    use serde_json::json;

    const PNG: &[u8] = include_bytes!("../../../testdata/aseprite/basic-16x16.png");

    #[test]
    fn export_panel_lists_all_four_targets_and_gates_non_host_desktop_targets() {
        let targets = available_targets();
        assert_eq!(targets.len(), 4);
        assert!(
            targets
                .iter()
                .any(|t| t.target == ExportTarget::Web && t.available && t.reason.is_none())
        );
        for info in &targets {
            if info.available {
                assert!(info.reason.is_none());
            } else {
                assert!(
                    info.reason
                        .is_some_and(|r| r.starts_with("Build this target on "))
                );
            }
        }
        let mut panel = Panel::default();
        panel.open();
        let studio = StudioState::new_with_sample();
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(Default::default(), |ui| panel.show(ui.ctx(), &studio));
        out.textures_delta.clear();

        for info in targets {
            if !info.available {
                let err = panel.start_export(&studio, info.target).unwrap_err();
                assert!(!panel.busy());
                assert_eq!(err.code, "unsupported_target");
                assert_eq!(Some(err.message.as_str()), info.reason);
            }
        }
    }

    #[test]
    fn export_panel_exports_host_desktop_and_web_builds_from_an_authored_project() {
        let project = tempfile::tempdir().unwrap();
        let mut doc = SpriteDocument::stage(
            project.path(),
            "pilot",
            vec![SourceFile {
                name: "actor.png".into(),
                bytes: PNG.to_vec(),
            }],
        )
        .unwrap();
        let def = doc.definition().unwrap();
        doc.edit(0, Edit::Replace { definition: def }, false, None)
            .unwrap();
        doc.save(1).unwrap();

        let mut studio = StudioState::new_with_sample();
        studio.doc = engine_scene::SceneDocument::new_template("Paper Town", 16);
        studio.files.project_root = Some(project.path().to_owned());
        let edit = engine_sprite::project::place_sprite(
            project.path(),
            [32.0, 24.0],
            SpriteSource {
                source: "sprites/pilot/pilot.sprite.json".into(),
                sheet: "merged".into(),
                clip: "default".into(),
            },
        )
        .unwrap();
        engine_scene::command_bus::SceneTransaction {
            expected_revision: studio.undo.revision(),
            label: "Place pilot",
            edits: &[edit],
        }
        .run(
            &mut studio.doc,
            &mut studio.undo,
            &studio.registry,
            &studio.prefabs,
            false,
        )
        .unwrap();

        // Exercise export_scene directly with deterministic synthetic player templates so
        // this unit test does not depend on prebuilt target artifacts.
        let templates = tempfile::tempdir().unwrap();
        let web_dir = templates.path().join("web");
        std::fs::create_dir(&web_dir).unwrap();
        for name in [
            "index.html",
            "authored_scene.js",
            "icon-192.png",
            "icon-512.png",
            "manifest.webmanifest",
        ] {
            std::fs::write(web_dir.join(name), name).unwrap();
        }
        std::fs::write(
            web_dir.join("authored_scene_bg.wasm"),
            b"\0asm\x01\0\0\0test",
        )
        .unwrap();
        let web_receipt = export_scene(
            project.path(),
            Some(""),
            &studio.doc,
            &studio.registry,
            &studio.prefabs,
            ExportTarget::Web,
            &web_dir,
        )
        .unwrap();
        assert_eq!(web_receipt["target"], json!("web"));
        assert!(
            project
                .path()
                .join(web_receipt["entry"].as_str().unwrap())
                .is_file()
        );

        if let Some(desktop) = ExportTarget::host_desktop() {
            let bin = templates.path().join("player");
            let magic: &[u8] = match desktop {
                ExportTarget::Linux => b"\x7fELFdummy",
                ExportTarget::Windows => b"MZdummy",
                ExportTarget::MacOs => b"\xCF\xFA\xED\xFEdummy",
                ExportTarget::Web => unreachable!(),
            };
            std::fs::write(&bin, magic).unwrap();
            let desk_receipt = export_scene(
                project.path(),
                Some(""),
                &studio.doc,
                &studio.registry,
                &studio.prefabs,
                desktop,
                &bin,
            )
            .unwrap();
            assert_eq!(desk_receipt["target"], json!(desktop.as_str()));
            let entry = project.path().join(desk_receipt["entry"].as_str().unwrap());
            assert!(entry.exists());
            let dir = project
                .path()
                .join(desk_receipt["directory"].as_str().unwrap());
            let assets = if desktop == ExportTarget::MacOs {
                entry.join("Contents/Resources/assets")
            } else {
                dir.join("assets")
            };
            assert!(assets.join("scene.json").is_file());
            assert!(assets.join("sprites/pilot/actor.png").is_file());
        }
    }

    fn copy(from: &std::path::Path, to: &std::path::Path) {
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

    /// A stand-in web player in a new folder.
    fn web_player() -> tempfile::TempDir {
        let web = tempfile::tempdir().unwrap();
        for name in [
            "index.html",
            "authored_scene.js",
            "icon-192.png",
            "icon-512.png",
            "manifest.webmanifest",
        ] {
            std::fs::write(web.path().join(name), name).unwrap();
        }
        std::fs::write(
            web.path().join("authored_scene_bg.wasm"),
            b"\0asm\x01\0\0\0test",
        )
        .unwrap();
        web
    }

    /// The Export window reads a layer's tileset from the map's own folder (`scenes/`), so the
    /// game carries `tiles/props.png` for Decor's `../tiles/props.png` and its scene names it so.
    #[test]
    fn the_window_exports_a_layer_drawn_from_its_own_tileset() {
        let project = meadowbrook();
        std::fs::create_dir_all(project.path().join("tiles")).unwrap();
        let mut bytes = Vec::new();
        // 3 x 2 cells: Meadowbrook's Decor already paints tiles up to 6.
        let mut enc = png::Encoder::new(&mut bytes, 96, 64);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()
            .unwrap()
            .write_image_data(&[200; 96 * 64 * 4])
            .unwrap();
        std::fs::write(project.path().join("tiles/props.png"), bytes).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(project.path()).unwrap();
        studio.active_layer = "Decor".into();
        studio.set_layer_tileset("../tiles/props.png").unwrap();
        studio
            .paint_specific_tile_at("Decor", glam::IVec2::new(0, 0), 2, None)
            .unwrap();
        let web = web_player();
        let mut panel = Panel {
            target: ExportTarget::Web,
            ..Panel::default()
        };
        panel
            .start_export_with(&studio, ExportTarget::Web, || Ok(web.path().to_owned()))
            .unwrap();
        wait(&mut panel);
        assert_eq!(panel.error, None);
        let receipt = panel.receipt.clone().unwrap();
        let dir = project.path().join(receipt["directory"].as_str().unwrap());
        assert!(dir.join("assets/tiles/props.png").is_file());
        let game: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
        let decor = game["scene"]["tile_layers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|l| l["name"] == "Decor")
            .unwrap();
        assert_eq!(decor["tileset_rel_path"], "tiles/props.png");
    }

    fn meadowbrook() -> tempfile::TempDir {
        let project = tempfile::tempdir().unwrap();
        copy(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tools/distribution/templates/Meadowbrook"),
            project.path(),
        );
        project
    }

    fn mcp_export(project: &Path, target: ExportTarget, dry_run: bool) -> Value {
        let calls = json!([{
            "name": "scene_export",
            "arguments": {"target": target, "dry_run": dry_run, "expected_revision": "0"}
        }]);
        let mut out = Vec::new();
        engine_mcp::run_batch(
            project,
            Path::new("scenes/meadowbrook.scene.json"),
            engine_mcp::Permissions {
                write: !dry_run,
                execute: false,
            },
            calls.to_string().as_bytes(),
            &mut out,
        )
        .unwrap();
        let [result]: [Value; 1] = serde_json::from_slice(&out).unwrap();
        result
    }

    fn wait(panel: &mut Panel) {
        let start = std::time::Instant::now();
        while panel.busy() {
            assert!(
                start.elapsed().as_secs() < 120,
                "export work did not finish"
            );
            std::thread::sleep(Duration::from_millis(10));
            panel.poll();
        }
    }

    fn frame(panel: &mut Panel, studio: &StudioState, ctx: &egui::Context) {
        let mut out = ctx.run_ui(Default::default(), |ui| panel.show(ui.ctx(), studio));
        out.textures_delta.clear();
    }

    fn preview_project() -> (tempfile::TempDir, StudioState) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("project");
        copy(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/upgrade/preview1/meadowbrook"),
            &root,
        );
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(&root).unwrap();
        (dir, studio)
    }

    fn refused_generation(
        panel: &mut Panel,
        studio: &StudioState,
        code: &str,
        expected: &str,
        got: &str,
        hint: &str,
    ) {
        let target = ExportTarget::Web;
        panel.start_check_with(studio, target, || {
            panic!("selected a player from a stale map")
        });
        assert!(!panel.busy());
        let issue = panel.plan.as_ref().unwrap().as_ref().unwrap_err().clone();
        assert_eq!(issue.code, code);
        assert_eq!(issue.expected, expected);
        assert_eq!(issue.got, got);
        assert!(issue.hint.contains(hint), "{issue:?}");
        assert_eq!(panel.start_export(studio, target).unwrap_err(), issue);
        assert_eq!(panel.error, Some(issue));
        assert!(!panel.busy() && panel.receipt.is_none());
        assert!(
            !studio
                .files
                .project_root
                .as_ref()
                .unwrap()
                .join("exports")
                .exists()
        );
    }

    #[test]
    fn export_preflight_follows_save_as_without_a_new_revision() {
        let project = meadowbrook();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(project.path()).unwrap();
        let web = web_player();
        let mut panel = Panel {
            target: ExportTarget::Web,
            ..Panel::default()
        };
        panel.open();
        panel.start_check_with(&studio, ExportTarget::Web, || Ok(web.path().to_owned()));
        wait(&mut panel);
        assert_eq!(
            panel.plan.as_ref().unwrap().as_ref().unwrap()["ready"],
            true
        );

        let revision = studio.undo.revision();
        let generation = studio.loaded_generation_id().unwrap().to_owned();
        studio
            .save_scene_to(&project.path().join("other/map.scene.json"))
            .unwrap();
        assert_eq!(studio.undo.revision(), revision);
        assert_eq!(studio.loaded_generation_id(), Some(generation.as_str()));
        assert_eq!(studio.scene_folder().as_deref(), Some("other"));

        // Give a fresh preflight an observable outcome independent of when
        // the worker finishes. Reusing the first plan would still say ready.
        std::fs::remove_file(project.path().join("behaviors/guide.pscript")).unwrap();
        let ctx = egui::Context::default();
        frame(&mut panel, &studio, &ctx);
        wait(&mut panel);
        assert_eq!(
            panel.plan.as_ref().unwrap().as_ref().unwrap_err().code,
            "export_asset_missing"
        );
        frame(&mut panel, &studio, &ctx);
        assert!(!panel.busy(), "the new identity is stable");
    }

    #[test]
    fn export_result_in_flight_is_never_shown_under_a_different_project() {
        let first = meadowbrook();
        let second = meadowbrook();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(first.path()).unwrap();
        let generation = studio.loaded_generation_id().unwrap().to_owned();
        let web = web_player();
        let mut panel = Panel {
            target: ExportTarget::Web,
            ..Panel::default()
        };
        panel.open();
        panel
            .start_export_with(&studio, ExportTarget::Web, || Ok(web.path().to_owned()))
            .unwrap();
        // Switch before polling, including when the worker has already sent its receipt.
        studio.open_project_directory(second.path()).unwrap();
        assert_eq!(studio.loaded_generation_id(), Some(generation.as_str()));
        std::fs::remove_file(second.path().join("behaviors/guide.pscript")).unwrap();
        let ctx = egui::Context::default();
        frame(&mut panel, &studio, &ctx);
        wait(&mut panel);
        // If the first job was still running on that frame, the next frame
        // starts the preflight for the second project after it finishes.
        frame(&mut panel, &studio, &ctx);
        wait(&mut panel);
        assert!(first.path().join("exports").is_dir());
        assert!(!second.path().join("exports").exists());
        assert!(panel.receipt.is_none() && panel.error.is_none());
        assert_eq!(
            panel.plan.unwrap().unwrap_err().code,
            "export_asset_missing"
        );
    }

    #[test]
    fn stale_export_and_preflight_preserve_drafts_until_a_clean_reopen() {
        use engine_upgrade::fs::apply;
        let (dir, mut studio) = preview_project();
        let root = dir.path().join("project");
        let guide = "behaviors/guide.pscript";
        studio.open_project_file(guide);
        let registry = engine_sprite::upgrade::project_registry().unwrap();
        let id = studio.project_upgrade_offer().unwrap().plan.plan_id.clone();
        let web = web_player();
        let target = ExportTarget::Web;
        let mut panel = Panel {
            target,
            ..Panel::default()
        };
        panel.open();
        panel.start_check_with(&studio, target, || {
            // The snapshot and even player selection must use the same generation.
            assert_eq!(
                apply(&root, &registry, &id, "other").unwrap_err().code,
                "upgrade.busy"
            );
            Ok(web.path().to_owned())
        });
        wait(&mut panel);
        assert_eq!(
            panel.plan.as_ref().unwrap().as_ref().unwrap()["ready"],
            true
        );
        apply(&root, &registry, &id, "other").unwrap();
        let loaded = studio.loaded_generation_id().unwrap().to_owned();
        let current = engine_upgrade::fs::project_read(&root)
            .unwrap()
            .generation()
            .to_owned();
        assert_ne!(loaded, current);
        // Export must recheck a previously green plan.
        let issue = panel
            .start_export_with(&studio, target, || Ok(web.path().to_owned()))
            .unwrap_err();
        assert_eq!(issue.code, "upgrade.generation_changed");
        assert_eq!(issue.expected, loaded);
        assert_eq!(issue.got, current);
        assert!(issue.hint.contains("Reopen"));
        assert_eq!(panel.plan, Some(Err(issue)));
        let draft = "# unsaved guide";
        studio.update_active_script_source(draft.into());
        let doc = studio.doc.clone();
        let revision = studio.undo.revision();
        refused_generation(
            &mut panel,
            &studio,
            "upgrade.generation_changed",
            &loaded,
            &current,
            "Save Scene As",
        );
        assert_eq!(studio.scripts.drafts.documents[guide].source, draft);
        assert_eq!(studio.doc, doc);
        assert_eq!(studio.undo.revision(), revision);
        assert!(studio.undo_script());
        studio.open_project_directory(&root).unwrap();
        // The window stays open. Reopening must refresh a failed preflight
        // even when the undo revision is unchanged.
        let ctx = egui::Context::default();
        frame(&mut panel, &studio, &ctx);
        assert!(panel.busy());
        wait(&mut panel);
        assert!(panel.plan.as_ref().unwrap().is_ok(), "{:?}", panel.plan);
        assert!(panel.error.is_none());
        frame(&mut panel, &studio, &ctx);
        assert!(!panel.busy());
        panel
            .start_export_with(&studio, target, || Ok(web.path().to_owned()))
            .unwrap();
        wait(&mut panel);
        assert_eq!(panel.error, None);
        assert!(
            root.join(panel.receipt.unwrap()["entry"].as_str().unwrap())
                .is_file()
        );
    }

    #[test]
    fn export_busy_project_keeps_the_lock_path_and_reason() {
        let (dir, studio) = preview_project();
        let root = dir.path().join("project");
        let marker = ".patina-upgrade/lock";
        std::fs::create_dir_all(root.join(".patina-upgrade")).unwrap();
        std::fs::write(root.join(marker), b"").unwrap();
        let Err(busy) = engine_upgrade::fs::project_read(&root) else {
            panic!("a fresh upgrade lock must block project reads");
        };
        assert_eq!(busy.code, "upgrade.busy");
        let mut panel = Panel::default();
        refused_generation(
            &mut panel,
            &studio,
            busy.code,
            "a project available for shared reading",
            &busy.message,
            &busy.hint,
        );
        assert_eq!(panel.error.unwrap().path, marker);
    }

    #[test]
    fn export_distinguishes_a_disconnected_folder_from_an_interrupted_upgrade() {
        use engine_upgrade::fs::{Fault, apply_with_fault};
        let (dir, studio) = preview_project();
        let root = dir.path().join("project");
        let offline = dir.path().join("offline");
        let mut panel = Panel::default();
        std::fs::rename(&root, &offline).unwrap();
        refused_generation(
            &mut panel,
            &studio,
            "upgrade.project_missing",
            "the open project folder at its original path",
            "project folder missing",
            "Reconnect",
        );
        assert!(!root.exists());
        std::fs::rename(&offline, &root).unwrap();
        let registry = engine_sprite::upgrade::project_registry().unwrap();
        let plan = &studio.project_upgrade_offer().unwrap().plan;
        apply_with_fault(
            &root,
            &registry,
            &plan.plan_id,
            "other",
            Fault::StopAfterRenames(1),
        )
        .unwrap();
        refused_generation(
            &mut panel,
            &studio,
            "upgrade.interrupted",
            "a completed upgrade or restore",
            "unfinished apply or restore recorded in .patina-upgrade/1/record.json",
            "Restore upgrade 1",
        );
        assert_eq!(panel.error.unwrap().path, ".patina-upgrade/1/record.json");
    }

    #[test]
    fn missing_script_matches_in_the_window_export_and_mcp_preflight() {
        let project = meadowbrook();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(project.path()).unwrap();
        let asset = "behaviors/guide.pscript";
        std::fs::remove_file(project.path().join(asset)).unwrap();

        let web = web_player();
        let mut panel = Panel {
            target: ExportTarget::Web,
            ..Panel::default()
        };
        panel.open();
        panel.start_check_with(&studio, ExportTarget::Web, || Ok(web.path().to_owned()));
        wait(&mut panel);
        let issue = panel.plan.as_ref().unwrap().as_ref().unwrap_err().clone();
        assert_eq!(issue.code, "export_asset_missing");
        assert_eq!(issue.entity.as_deref(), Some("2"));
        assert_eq!(issue.component.as_deref(), Some("patina.behavior"));
        assert_eq!(issue.asset.as_deref(), Some(asset));
        assert!(!project.path().join("exports").exists());

        // Render the window headlessly and inspect the text exposed to assistive technology.
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        frame(&mut panel, &studio, &ctx);
        let out = ctx.run_ui(Default::default(), |ui| panel.show(ui.ctx(), &studio));
        let tree = out.platform_output.accesskit_update.unwrap();
        let labels: Vec<_> = tree
            .nodes
            .iter()
            .flat_map(|(_, n)| [n.label(), n.value()])
            .flatten()
            .collect();
        for text in [
            issue.code,
            &issue.message,
            &issue.hint,
            &format!("Path  {}", issue.path),
            "Entity  2",
            "Component  patina.behavior",
            &format!("Asset  {asset}"),
            &format!("Expected  {}", issue.expected),
            &format!("Got  {}", issue.got),
        ] {
            assert!(labels.contains(&text), "missing {text:?} in {labels:?}");
        }

        // MCP preflight requires no installed player and returns the same structured issue.
        let input = concat!(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}"#,
            "\n",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"scene_export","arguments":{"target":"web","dry_run":true,"expected_revision":"0"}}}"#,
            "\n",
        );
        let mut output = Vec::new();
        engine_mcp::serve_scene(
            project.path(),
            Path::new("scenes/meadowbrook.scene.json"),
            false,
            engine_scene::ComponentRegistry::with_engine_defaults(),
            input.as_bytes(),
            &mut output,
        )
        .unwrap();
        let replies = std::str::from_utf8(&output).unwrap();
        let reply: Value = serde_json::from_str(replies.lines().next_back().unwrap()).unwrap();
        assert_eq!(reply["result"]["isError"], true, "{reply}");
        // The complete window issue is preserved. MCP adds the actionable
        // refusal fields that every stdio caller receives on this path.
        let mut expected = json!(issue);
        expected["mutated"] = json!(false);
        expected["offender"] = json!(issue.path);
        expected["alternatives"] = json!([issue.expected]);
        expected["repair"] = json!({"tool":"scene_validate","arguments":{}});
        assert_eq!(reply["result"]["structuredContent"], expected);

        panel
            .start_export_with(&studio, ExportTarget::Web, || Ok(web.path().to_owned()))
            .unwrap();
        wait(&mut panel);
        assert_eq!(panel.error, Some(issue));
        assert!(panel.receipt.is_none());
        assert!(!project.path().join("exports").exists());
    }

    /// A read-only MCP client and Studio's window should give the same answer even when
    /// a player has not been built yet. Use separate projects so neither can reuse an export.
    fn checked_panel(studio: &StudioState, agent: &Path, target: ExportTarget) -> Panel {
        let mut panel = Panel {
            target,
            ..Panel::default()
        };
        panel.open();
        let ctx = egui::Context::default();
        frame(&mut panel, studio, &ctx);
        assert!(panel.busy(), "the check runs off the UI thread");
        wait(&mut panel);
        let plan = panel.plan.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(plan["scripts"], json!(["behaviors/guide.pscript"]));
        assert_eq!(plan["entities"], 11);
        assert_eq!(plan["tile_layers"], 3);
        let mut preview = mcp_export(agent, target, true);
        assert_eq!(
            preview.as_object_mut().unwrap().remove("dry_run"),
            Some(json!(true))
        );
        assert_eq!(plan, &preview);
        for root in [studio.files.project_root.as_deref().unwrap(), agent] {
            assert!(!root.join("exports").exists());
        }
        frame(&mut panel, studio, &ctx);
        assert!(!panel.busy(), "an unchanged scene is not checked again");
        panel
    }

    /// Studio's Export game window exports the bundled Meadowbrook starter with the same
    /// shared `export_scene` MCP uses, carrying its starter art and the guide's script.
    #[test]
    fn studio_exports_the_meadowbrook_starter_with_its_script() {
        let project = meadowbrook();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(project.path()).unwrap();
        assert_eq!(studio.doc.name, "Meadowbrook Sample");
        let web = web_player();
        let mut panel = checked_panel(&studio, meadowbrook().path(), ExportTarget::Web);
        panel
            .start_export_with(&studio, ExportTarget::Web, || Ok(web.path().to_owned()))
            .unwrap();
        frame(&mut panel, &studio, &egui::Context::default());
        wait(&mut panel);
        assert_eq!(panel.error, None);
        let receipt = panel.receipt.clone().unwrap();
        // The same shared export MCP runs: a repeat gives the same digest.
        let again = export_scene(
            project.path(),
            studio.scene_folder().as_deref(),
            &studio.doc,
            &studio.registry,
            &studio.prefabs,
            ExportTarget::Web,
            web.path(),
        )
        .unwrap();
        assert_eq!(receipt["sha256"], again["sha256"]);
        let dir = project.path().join(receipt["directory"].as_str().unwrap());
        let scene: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("assets/scene.json")).unwrap()).unwrap();
        assert!(scene["scripts"]["behaviors/guide.pscript"].is_string());
        assert!(dir.join("assets/patina/starter_atlas.png").is_file());
    }

    /// Run with PATINA_NATIVE_PLAYER and PATINA_WEB_PLAYER pointing at the built
    /// authored_scene executable and web directory. Ordinary CI needs no built players.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the Linux and Web authored_scene players"]
    fn installed_players_export_meadowbrook_identically_in_studio_and_mcp() {
        for target in [ExportTarget::Linux, ExportTarget::Web] {
            let project = meadowbrook();
            let agent = meadowbrook();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(project.path()).unwrap();
            let mut panel = checked_panel(&studio, agent.path(), target);
            let plan = panel.plan.as_ref().unwrap().as_ref().unwrap();
            assert_eq!(plan["ready"], true, "{plan}");
            // Use the Export button's installed-player lookup and worker.
            panel.start_export(&studio, target).unwrap();
            frame(&mut panel, &studio, &egui::Context::default());
            wait(&mut panel);
            assert_eq!(panel.error, None);
            let receipt = panel.receipt.unwrap();
            let mcp = mcp_export(agent.path(), target, false);
            assert_eq!(receipt, mcp);
            assert_eq!(receipt["target"], target.as_str());
            let digest = receipt["sha256"].as_str().unwrap();
            assert_eq!(digest.len(), 64);
            let files = receipt["files"].as_object().unwrap();
            assert!(files.contains_key("assets/scene.json"));
            assert!(files.contains_key("assets/patina/starter_atlas.png"));
            let dir = receipt["directory"].as_str().unwrap();
            let entry = Path::new(receipt["entry"].as_str().unwrap())
                .strip_prefix(dir)
                .unwrap();
            assert!(files.contains_key(entry.to_str().unwrap()));
            for path in files.keys() {
                let bytes = |root: &Path| std::fs::read(root.join(dir).join(path)).unwrap();
                assert!(
                    bytes(project.path()) == bytes(agent.path()),
                    "{target:?} {path}"
                );
            }
            println!("{target:?} Meadowbrook {digest} ({} files)", files.len());
        }
    }

    /// Neither a check nor an export of a 3D map looks for a player: with none installed the
    /// reason is still that the map is 3D.
    #[test]
    fn a_3d_map_is_refused_before_a_player_is_looked_for() {
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.files.project_root = Some(project.path().to_owned());
        studio.doc = engine_scene::starter::maps::blank_3d("Yard", &studio.registry).unwrap();
        let mut panel = Panel::default();
        let target = ExportTarget::Web;
        panel.start_check_with(&studio, target, || unreachable!());
        let checked = panel.plan.clone().unwrap().unwrap_err();
        let exported = panel
            .start_export_with(&studio, target, || unreachable!())
            .unwrap_err();
        assert_eq!(checked, exported);
        assert_eq!(checked.code, "scene_space_unsupported");
        assert!(!panel.busy());
        assert_eq!(std::fs::read_dir(project.path()).unwrap().count(), 0);
    }
}
