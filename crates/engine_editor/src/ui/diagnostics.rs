//! Live Studio diagnostics. Both views read one completed observation. Only an
//! explicit export resolves a destination or formats the plain text report.
use crate::state::StudioTheme;
use crate::theme::{paint_focus_ring, palette_for, semibold};
use egui::{Button, Frame, Label, Margin, RichText, ScrollArea, Stroke, Ui};
use engine_debug::studio_stats::{Frames, Snapshot};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

fn theme(ui: &Ui) -> StudioTheme {
    if ui.visuals().dark_mode {
        StudioTheme::PatinaDark
    } else {
        StudioTheme::PatinaLight
    }
}

fn readings(frame: Frames) -> [String; 3] {
    fn duration(label: &str, ms: Option<f32>) -> String {
        match ms {
            Some(value) if value > 0. && value < 0.01 => format!("{label} <0.01 ms"),
            Some(value) => format!("{label} {value:.2} ms"),
            None => format!("{label} —"),
        }
    }
    let fps = match frame.fps {
        Some(value) if value > 0. && value < 0.1 => "<0.1 FPS".into(),
        Some(value) => format!("{value:.1} FPS"),
        None => "FPS —".into(),
    };
    [
        fps,
        duration("Last", frame.last_ms),
        duration("p95", frame.p95_ms),
    ]
}

/// Compact readout for the viewport in either mode. Do not request continuous
/// redraws in Edit or the readout itself would change the measured cadence.
pub(super) fn summary(ui: &mut Ui, snapshot: Option<&Snapshot>) {
    let p = palette_for(theme(ui));
    Frame::new()
        .fill(p.bg_overlay)
        .corner_radius(6)
        .inner_margin(Margin::symmetric(8, 4))
        .stroke(Stroke::new(1., p.border_default))
        .show(ui, |ui| {
            let Some(s) = snapshot else {
                ui.label(RichText::new("Waiting for a frame").color(p.text_secondary));
                return;
            };
            let accent = if s.playing { p.copper_text } else { p.accent_text };
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 10.;
                let [fps, last, p95] = readings(s.frame);
                for (text, color) in [(fps, accent), (last, p.text_primary), (p95, p.text_primary)] {
                    let value = RichText::new(text).monospace().size(13.).color(color);
                    ui.add(Label::new(value).extend().selectable(false));
                }
            });
        })
        .response
        .on_hover_text("FPS covers recent intervals between presented frames. Last shows the latest interval. p95 is the nearest-rank 95th percentile.");
}

/// The surrounding dock or window owns mode switching and the panel title.
pub(super) fn panel(
    ui: &mut Ui,
    snapshot: Option<&Snapshot>,
    origin: u64,
    project_root: Option<&Path>,
    compact: bool,
    compact_controls: impl FnOnce(&mut Ui),
) {
    let theme = theme(ui);
    let p = palette_for(theme);
    // A reopened map gets a new history, even at the same path.
    let notice = ui.make_persistent_id(("diagnostics_export", origin));
    let frame_info = |ui: &mut Ui| {
        if let Some(s) = snapshot {
            let (mode, accent) = if s.playing {
                ("Play", p.copper_text)
            } else {
                ("Edit", p.accent_text)
            };
            ui.label(semibold(mode, 14.).color(accent));
            ui.label(RichText::new(format!("Frame {}", s.frame_id)).color(p.text_primary));
        }
    };
    ui.horizontal_wrapped(|ui| {
        if compact {
            ui.spacing_mut().button_padding.x = 4.;
        }
        let button = ui.add_enabled(snapshot.is_some(), Button::new("Export log"));
        paint_focus_ring(ui, &button, theme);
        if button
            .on_hover_text("Save this frame as a plain text file in your Patina logs folder.")
            .clicked()
            && let Some(s) = snapshot
        {
            let result = match export_log(s, project_root) {
                Ok(receipt) => (
                    true,
                    format!(
                        "Saved frame {} ({} bytes) to {}",
                        s.frame_id,
                        receipt.bytes,
                        log_directory().join(receipt.file_name).display()
                    ),
                ),
                Err(e) => (
                    false,
                    format!(
                        "Frame {}. {} {} ({})",
                        s.frame_id, e.message, e.hint, e.code
                    ),
                ),
            };
            ui.data_mut(|data| data.insert_temp(notice, result));
        }
        if compact {
            compact_controls(ui);
        } else {
            frame_info(ui);
        }
    });
    ScrollArea::vertical()
        .id_salt("diagnostics_rows")
        .min_scrolled_height(1.)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.;
            if compact {
                ui.horizontal_wrapped(frame_info);
            }
            if let Some((saved, text)) = ui.data(|data| data.get_temp::<(bool, String)>(notice)) {
                let color = if saved { p.success } else { p.error };
                ui.add(Label::new(RichText::new(text).color(color)).wrap());
            }
            let Some(s) = snapshot else {
                ui.label("Measurements will appear after the first frame is presented.");
                return;
            };
            ui.add(Label::new(RichText::new(&s.scene).color(p.text_primary)).wrap());
            ui.label(
                RichText::new(format!("Captured Unix ms {}", s.captured_unix_ms))
                    .size(13.)
                    .color(p.text_secondary),
            );
            if s.frame.samples == 0 {
                ui.label("FPS and frame times need two consecutive presentations.");
            }
            for (heading, rows) in s.sections() {
                ui.add_space(5.);
                ui.separator();
                ui.label(semibold(heading, 15.).color(p.accent_text));
                if rows.is_empty() {
                    ui.label(RichText::new("Unavailable").color(p.text_secondary));
                }
                for (key, value) in rows {
                    if compact {
                        ui.add(
                            Label::new(RichText::new(key).size(13.).color(p.text_secondary)).wrap(),
                        );
                        ui.add(
                            Label::new(RichText::new(value).size(14.).color(p.text_primary)).wrap(),
                        );
                        continue;
                    }
                    ui.columns_const(|[label, reading]| {
                        label.add(
                            Label::new(RichText::new(key).size(14.).color(p.text_secondary)).wrap(),
                        );
                        reading.add(
                            Label::new(RichText::new(value).size(14.).color(p.text_primary)).wrap(),
                        );
                    });
                }
            }
        });
}

/// Only this leaf and byte count are returned to the caller. Local folders,
/// private project paths and underlying filesystem errors stay off the wire.
#[derive(Clone, Debug)]
pub(crate) struct LogReceipt {
    pub(crate) file_name: String,
    pub(crate) bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LogError {
    pub(crate) code: &'static str,
    pub(crate) message: &'static str,
    pub(crate) hint: &'static str,
}

const LOCATION: LogError = LogError {
    code: "studio.log_location_invalid",
    message: "The logs folder could not be confirmed outside the project.",
    hint: "Reconnect the project and use an absolute user data folder outside it.",
};
const WRITE: LogError = LogError {
    code: "studio.log_write_failed",
    message: "Studio could not save the diagnostics log.",
    hint: "Check free space and write access to the Patina logs folder.",
};

fn log_directory() -> PathBuf {
    engine_debug::debug_pins::resolve_default_data_root().join("logs")
}

/// The panel writes to the local logs folder, outside the project. Agents
/// can save the same formatted report from `display.stats.log_text`.
fn export_log(snapshot: &Snapshot, project_root: Option<&Path>) -> Result<LogReceipt, LogError> {
    write_log(snapshot, project_root, &log_directory())
}

/// Exercise the same log writer without changing global user-directory settings.
#[cfg(test)]
pub(crate) fn export_test_log(
    snapshot: &Snapshot,
    project_root: &Path,
    directory: &tempfile::TempDir,
) -> LogReceipt {
    write_log(snapshot, Some(project_root), directory.path()).unwrap()
}

fn write_log(
    snapshot: &Snapshot,
    project_root: Option<&Path>,
    dir: &Path,
) -> Result<LogReceipt, LogError> {
    if !dir.is_absolute() || dir.components().any(|part| part == Component::ParentDir) {
        return Err(LOCATION);
    }
    let project = project_root
        .map(Path::canonicalize)
        .transpose()
        .map_err(|_| LOCATION)?;
    if let Some(root) = &project {
        // Check the existing prefix before creating even an empty directory.
        for ancestor in dir.ancestors() {
            match ancestor.canonicalize() {
                Ok(path) if path.starts_with(root) => return Err(LOCATION),
                Ok(_) => break,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return Err(LOCATION),
            }
        }
    }
    std::fs::create_dir_all(dir).map_err(|_| WRITE)?;
    let dir = dir.canonicalize().map_err(|_| LOCATION)?;
    if project.is_some_and(|root| dir.starts_with(root)) {
        return Err(LOCATION);
    }
    let text = snapshot.log_text();
    let bytes = u64::try_from(text.len()).map_err(|_| WRITE)?;
    let prefix = format!(
        "studio-{}-{}-",
        snapshot.captured_unix_ms, snapshot.frame_id
    );
    // Exclusive creation handles concurrent exports of the same observation.
    // An incomplete file is removed on drop unless all the writes succeeded.
    let mut file = tempfile::Builder::new()
        .prefix(&prefix)
        .suffix(".txt")
        .tempfile_in(dir)
        .map_err(|_| WRITE)?;
    let file_name = file
        .path()
        .file_name()
        .and_then(|leaf| leaf.to_str())
        .ok_or(WRITE)?
        .to_owned();
    file.write_all(text.as_bytes()).map_err(|_| WRITE)?;
    file.as_file().sync_all().map_err(|_| WRITE)?;
    file.keep().map_err(|_| WRITE)?;
    Ok(LogReceipt { file_name, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_debug::studio_stats::{Adapter, Resolution};

    fn sample() -> Snapshot {
        Snapshot {
            version: 1,
            frame_id: (1_u64 << 32) + 3,
            captured_unix_ms: 1_800_000_000_000,
            scene: "Firefly Crossing".into(),
            playing: false,
            adapter: Adapter {
                name: "Local adapter".into(),
                driver: None,
                driver_info: None,
                backend: "Gl".into(),
            },
            resolution: Resolution {
                window_px: [1280, 800],
                viewport_px: None,
            },
            frame: Frames::default(),
            cpu: Default::default(),
            gpu: Default::default(),
            memory: Default::default(),
            render: Default::default(),
            world: Default::default(),
            network: Default::default(),
        }
    }

    #[test]
    fn export_notices_stay_with_the_map_history_that_created_them() {
        let ctx = egui::Context::default();
        let snapshot = sample();
        // Two histories of a map have the same scene name and path. Seed
        // receipts without writing to the developer's actual logs folder.
        let render = |origin: u64, result: Option<(bool, &str)>| {
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                if let Some((ok, text)) = result {
                    let notice = ui.make_persistent_id(("diagnostics_export", origin));
                    ui.data_mut(|data| data.insert_temp(notice, (ok, text.to_owned())));
                }
                panel(ui, Some(&snapshot), origin, None, false, |_| {});
            });
            output.textures_delta.clear();
            output
                .shapes
                .into_iter()
                .find_map(|shape| match shape.shape {
                    egui::Shape::Text(text) if text.galley.text().starts_with("Receipt ") => {
                        Some(text.galley.text().to_owned())
                    }
                    _ => None,
                })
        };
        assert_eq!(
            render(1, Some((true, "Receipt A"))).as_deref(),
            Some("Receipt A")
        );
        assert_eq!(render(2, None), None);
        assert_eq!(
            render(2, Some((false, "Receipt B"))).as_deref(),
            Some("Receipt B")
        );
        assert_eq!(render(1, None).as_deref(), Some("Receipt A"));
        assert_eq!(render(3, None), None);
    }

    #[test]
    fn consecutive_exports_preserve_exact_log_bytes_and_only_return_leaf_names() {
        let root = tempfile::tempdir().unwrap();
        let project = root.path().join("project");
        std::fs::create_dir(&project).unwrap();
        let logs = root.path().join("user").join("logs");
        let s = sample();
        let first = write_log(&s, Some(&project), &logs).unwrap();
        let next = write_log(&s, Some(&project), &logs).unwrap();
        assert_ne!(first.file_name, next.file_name);
        let text = s.log_text();
        for receipt in [first, next] {
            assert_eq!(
                Path::new(&receipt.file_name).file_name().unwrap(),
                receipt.file_name.as_str()
            );
            assert!(receipt.file_name.ends_with(".txt"));
            assert_eq!(receipt.bytes, u64::try_from(text.len()).unwrap());
            assert_eq!(
                std::fs::read(logs.join(receipt.file_name)).unwrap(),
                text.as_bytes()
            );
        }
        assert!(!text.contains("GPU timestamps"));
        assert!(!text.contains("FPS"));
        assert_eq!(std::fs::read_dir(project).unwrap().count(), 0);
    }

    #[test]
    fn an_invalid_log_location_never_creates_a_project_folder() {
        let root = tempfile::tempdir().unwrap();
        let logs = root.path().join("user").join("logs");
        let error = write_log(&sample(), Some(root.path()), &logs).unwrap_err();
        assert_eq!(error.code, "studio.log_location_invalid");
        assert!(!root.path().join("user").exists());
        std::fs::write(root.path().join("user"), b"preserve").unwrap();
        let error = write_log(&sample(), None, &logs).unwrap_err();
        assert_eq!(error.code, "studio.log_write_failed");
        assert_eq!(
            std::fs::read(root.path().join("user")).unwrap(),
            b"preserve"
        );
    }

    #[test]
    fn compact_views_show_measured_or_absent_values_in_both_palettes() {
        for theme in [StudioTheme::PatinaDark, StudioTheme::PatinaLight] {
            let ctx = egui::Context::default();
            crate::theme::install_studio_fonts(&ctx);
            crate::theme::apply_studio_theme(&ctx, theme);
            let mut snapshot = sample();
            for playing in [false, true] {
                snapshot.playing = playing;
                if playing {
                    snapshot.frame = Frames {
                        samples: 20,
                        fps: Some(60.),
                        last_ms: Some(16.75),
                        p95_ms: Some(25.),
                        ..Default::default()
                    };
                    snapshot.render.viewport_draw_calls = Some(0);
                }
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(320., 1600.),
                    )),
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |ui| {
                    summary(ui, Some(&snapshot));
                    panel(ui, Some(&snapshot), 1, None, false, |_| {});
                    assert!(ui.min_rect().width() <= 321.);
                });
                output.textures_delta.clear();
                let labels: Vec<_> = output
                    .shapes
                    .iter()
                    .filter_map(|shape| match &shape.shape {
                        egui::Shape::Text(text) => Some(text.galley.text()),
                        _ => None,
                    })
                    .collect();
                for (heading, rows) in snapshot.sections() {
                    assert!(labels.contains(&heading), "{labels:?}");
                    for (key, value) in rows {
                        assert!(
                            labels.contains(&key) && labels.contains(&value.as_str()),
                            "{labels:?}"
                        );
                    }
                }
                let summary = if playing {
                    ["Play", "60.0 FPS", "Last 16.75 ms", "p95 25.00 ms"]
                } else {
                    ["Edit", "FPS —", "Last —", "p95 —"]
                };
                assert!(
                    summary.iter().all(|text| labels.contains(text)),
                    "{labels:?}"
                );
                assert!(labels.contains(&"Unavailable"));
                assert!(!labels.contains(&"Viewport ms"));
            }
        }
    }
}
