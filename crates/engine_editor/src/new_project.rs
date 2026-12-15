//! Studio's native project folder dialog and shared cold-start creation draft.
use crate::StudioState;
use engine_scene::project::{EmptyProject, ProjectDraft, ProjectHistory, check_destination};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::{path::Path, process::Command};

/// What a folder picker returns: the chosen path, `None` if cancelled, or why it failed.
type PickResult = Result<Option<String>, String>;

#[derive(Default)]
pub(super) struct Panel {
    open: bool,
    create: bool,
    directory: String,
    name: String,
    tile_size: u32,
    draft: ProjectDraft,
    error: Option<String>,
    /// The folder picker running on its own thread, if one is open.
    browsing: Option<Receiver<PickResult>>,
}

impl Panel {
    /// Run the folder `pick`er on a background thread: the desktop dialogs are separate
    /// programs that block until the user closes them, which on the UI thread would freeze
    /// Studio for as long as the dialog is open.
    fn start_browse(&mut self, pick: impl FnOnce() -> PickResult + Send + 'static) {
        if self.browsing.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        match std::thread::Builder::new()
            .name("patina-folder-picker".into())
            .spawn(move || {
                let _ = tx.send(pick());
            }) {
            Ok(_) => self.browsing = Some(rx),
            Err(e) => {
                self.error = Some(format!(
                    "Enter the directory path here. The folder picker could not start: {e}"
                ));
            }
        }
    }

    /// Apply a finished folder picker's result. Returns whether one is still open.
    fn poll_browse(&mut self) -> bool {
        let Some(rx) = &self.browsing else {
            return false;
        };
        let result = match rx.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return true,
            Err(TryRecvError::Disconnected) => {
                Err("The folder picker stopped without an answer. Enter the path here.".into())
            }
        };
        self.browsing = None;
        match result {
            Ok(Some(path)) => {
                self.directory = path;
                self.error = None;
            }
            Ok(None) => {}
            Err(e) => self.error = Some(e),
        }
        false
    }

    pub(super) fn begin(&mut self, create: bool) {
        *self = Self {
            open: true,
            create,
            name: "Untitled Project".into(),
            tile_size: 16,
            ..Self::default()
        };
    }
    pub(super) fn show(&mut self, ctx: &egui::Context, studio: &mut StudioState) {
        if !self.open {
            return;
        }
        if self.poll_browse() {
            // Look again shortly: Studio otherwise sleeps until the next input event.
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        let mut opened = true;
        let title = if self.create {
            "New empty project"
        } else {
            "Open project"
        };
        egui::Window::new(title)
            .open(&mut opened)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.label(if self.create {
                    "New or empty project directory"
                } else {
                    "Project directory"
                });
                ui.horizontal(|ui| {
                    ui.text_edit_singleline(&mut self.directory);
                    let browsing = self.browsing.is_some();
                    let label = if browsing { "Choosing…" } else { "Browse…" };
                    if ui
                        .add_enabled(!browsing, egui::Button::new(label))
                        .clicked()
                    {
                        self.start_browse(choose_directory);
                    }
                });
                let root = Path::new(self.directory.trim());
                if self.create {
                    let info = self.draft.inspect();
                    let staged = !info["project"].is_null();
                    ui.add_enabled_ui(!staged, |ui| {
                        ui.label("Project name");
                        ui.text_edit_singleline(&mut self.name);
                        ui.horizontal(|ui| {
                            ui.label("Tile size (pixels)");
                            ui.add(egui::DragValue::new(&mut self.tile_size).range(1..=256));
                        });
                    });
                    if staged {
                        ui.label(format!("Main · {} px tiles · 0 entities", self.tile_size));
                        if ui.button("Undo creation").clicked() {
                            self.error = self
                                .draft
                                .history(
                                    self.draft.revision(),
                                    ProjectHistory::Undo,
                                    engine_scene::actor::STUDIO,
                                )
                                .err();
                        }
                        if ui.button("Save and open project").clicked() {
                            self.error = studio.open_staged_project(root, &self.draft).err();
                            self.open = self.error.is_some();
                        }
                    } else {
                        if ui.button("Stage empty project").clicked() {
                            self.error = check_destination(root)
                                .map_err(|e| e.to_string())
                                .and_then(|()| {
                                    self.draft.create(
                                        self.draft.revision(),
                                        EmptyProject {
                                            name: self.name.clone(),
                                            tile_size: self.tile_size,
                                        },
                                        false,
                                        engine_scene::actor::STUDIO,
                                    )
                                })
                                .err();
                        }
                        if info["can_redo"] == true && ui.button("Redo creation").clicked() {
                            match self.draft.history(
                                self.draft.revision(),
                                ProjectHistory::Redo,
                                engine_scene::actor::STUDIO,
                            ) {
                                Ok(receipt) => {
                                    if let Ok(project) = serde_json::from_value::<EmptyProject>(
                                        receipt["project"].clone(),
                                    ) {
                                        self.name = project.name;
                                        self.tile_size = project.tile_size;
                                        self.error = None;
                                    }
                                }
                                Err(e) => self.error = Some(e),
                            }
                        }
                    }
                } else if ui.button("Open project").clicked() {
                    self.error = studio
                        .open_project_directory(root)
                        .err()
                        .map(|e| e.to_string());
                    self.open = self.error.is_some();
                }
                if let Some(error) = &self.error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
            });
        self.open &= opened;
    }
}

impl StudioState {
    /// Publish a staged blank project, then replace the active scene with its saved default.
    pub fn open_staged_project(&mut self, root: &Path, draft: &ProjectDraft) -> Result<(), String> {
        if self.has_any_unsaved_changes() {
            return Err(
                "Save or discard the current project's edits before creating another project."
                    .into(),
            );
        }
        draft.persist(draft.revision(), root)?;
        self.open_project_directory(root).map_err(|e| e.to_string())
    }
}

fn choose_directory() -> PickResult {
    #[cfg(target_os = "linux")]
    let dialogs: &[(&str, &[&str])] = &[
        (
            "zenity",
            &[
                "--file-selection",
                "--directory",
                "--title=Choose a project directory",
            ],
        ),
        (
            "kdialog",
            &[
                "--getexistingdirectory",
                ".",
                "--title",
                "Choose a project directory",
            ],
        ),
    ];
    #[cfg(target_os = "windows")]
    let dialogs: &[(&str, &[&str])] = &[(
        "powershell.exe",
        &[
            "-NoProfile",
            "-STA",
            "-Command",
            "Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.FolderBrowserDialog; if ($f.ShowDialog() -eq 'OK') { [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false); [Console]::Write($f.SelectedPath) }",
        ],
    )];
    #[cfg(target_os = "macos")]
    let dialogs: &[(&str, &[&str])] = &[(
        "osascript",
        &[
            "-e",
            "POSIX path of (choose folder with prompt \"Choose a project directory\")",
        ],
    )];
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    let dialogs: &[(&str, &[&str])] = &[];
    for (program, args) in dialogs {
        match Command::new(program).args(*args).output() {
            Ok(output) if output.status.success() => {
                let path = String::from_utf8(output.stdout).map_err(|e| e.to_string())?;
                let path = path.trim_end_matches(['\r', '\n']);
                return Ok((!path.is_empty()).then(|| path.to_owned()));
            }
            Ok(output) if output.status.code() == Some(1) => return Ok(None),
            _ => {}
        }
    }
    Err("Enter the directory path here. The desktop folder picker is unavailable.".into())
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn the_folder_picker_runs_off_the_ui_thread() {
        let mut panel = Panel::default();
        panel.begin(false);
        let (release, wait) = std::sync::mpsc::channel::<()>();
        // A picker that stays open until the test closes it, like a real dialog.
        panel.start_browse(move || {
            let _ = wait.recv();
            Ok(Some("/projects/meadow".into()))
        });
        // Returned at once; the dialog is still open and the panel knows it.
        assert!(panel.poll_browse());
        assert_eq!(panel.directory, "");
        release.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while panel.poll_browse() {
            assert!(
                std::time::Instant::now() < deadline,
                "picker result never arrived"
            );
            std::thread::yield_now();
        }
        assert_eq!(panel.directory, "/projects/meadow");
        assert!(panel.error.is_none());
        // A picker that fails reports why.
        panel.start_browse(|| Err("no dialog".into()));
        while panel.poll_browse() {
            std::thread::yield_now();
        }
        assert_eq!(panel.error.as_deref(), Some("no dialog"));
    }
}
