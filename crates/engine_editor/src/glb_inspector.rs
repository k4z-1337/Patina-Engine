//! **Patina Studio** `.glb` 3D Model Inspector (`E4`, `#5451`).
//!
//! Shares the exact GPU-free `engine_mesh::inspect_authored_glb_with_document` validation and
//! inspection model with MCP `glb_inspect`, enforcing project-path confinement, regular-file
//! checks, and `MAX_GLB_FILE_BYTES` before reading.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use egui::{
    CentralPanel, Color32, CornerRadius, Frame, Margin, PointerButton, Pos2, RichText, ScrollArea,
    Sense, Stroke, StrokeKind, Ui, vec2,
};
use engine_mesh::gltf_loader::{
    GlbInspectFailure, GlbInspectionReport, MAX_GLB_FILE_BYTES, WEBGL2_SAFE_IMAGE_DIMENSION,
    check_glb_file_bytes, extract_wireframe_segments, inspect_authored_glb_with_document,
};
use engine_scene::project_path::confined_join;
use glam::DVec3;

use crate::gizmo3d_ui::{CameraRig3d, draw_segment_3d, rig_pan_points, rig_view3d};
use crate::state::StudioState;
use crate::theme::{paint_focus_ring, palette_for, semibold};
use crate::ui::StudioUiInteraction;

/// Maximum wireframe line segments extracted for the GPU-free 3D `.glb` preview canvas.
pub const MAX_PREVIEW_WIREFRAME_SEGMENTS: u32 = 4_096;

/// Loaded `.glb` report plus GPU-free wireframe preview edges.
#[derive(Debug, Clone)]
pub struct LoadedGlbPreview {
    /// Structured fixed-width inspection report (identical to MCP `glb_inspect`).
    pub report: GlbInspectionReport,
    /// Bounded world-space wireframe line segments `(a_m, b_m, mesh_index)` in metres.
    pub wireframe_segments: Vec<([f32; 3], [f32; 3], u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileStamp {
    full_path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev_ino: (u64, u64),
}

impl FileStamp {
    fn from_meta(full_path: PathBuf, meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        let dev_ino = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino())
        };
        Self {
            full_path,
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            dev_ino,
        }
    }
}

/// Cached `.glb` inspection state inside `StudioUiInteraction`.
#[derive(Debug, Default, Clone)]
pub struct GlbInspectorState {
    stamp: Option<FileStamp>,
    rel_path: String,
    outcome: Option<Result<LoadedGlbPreview, GlbInspectFailure>>,
    inline_cache: BTreeMap<
        String,
        (
            Option<FileStamp>,
            Result<GlbInspectionReport, GlbInspectFailure>,
        ),
    >,
    /// Interactive orbit/zoom 3D camera rig for the `.glb` wireframe & bounds preview.
    pub preview_rig: CameraRig3d,
}

impl GlbInspectorState {
    /// Invalidates the cached file stamp so the next draw reloads from disk.
    pub fn invalidate(&mut self) {
        self.stamp = None;
        self.outcome = None;
        self.inline_cache.clear();
    }

    /// Returns the currently cached inspection outcome, if any.
    pub fn cached_outcome(&self) -> Option<&Result<LoadedGlbPreview, GlbInspectFailure>> {
        self.outcome.as_ref()
    }
}

/// Confines `rel_path` inside `project_root`, verifies it is a regular `.glb` file within
/// `MAX_GLB_FILE_BYTES`, and runs `inspect_authored_glb_with_document`.
pub fn load_project_glb_preview(
    project_root: &Path,
    rel_path: &str,
) -> Result<LoadedGlbPreview, GlbInspectFailure> {
    let full_path = confined_join(project_root, rel_path).map_err(|reason| GlbInspectFailure {
        code: "path_outside_project",
        message: format!("Project files stay inside the project: {reason}.").into_boxed_str(),
        path: rel_path.into(),
        expected: "a project-relative .glb path inside the project folder".into(),
        got: rel_path.into(),
        hint: "Use a project-relative path without `..`, an absolute root or a link out of the project.",
    })?;

    if !rel_path.to_ascii_lowercase().ends_with(".glb") {
        return Err(GlbInspectFailure {
            code: "not_a_glb_file",
            message: format!("`{rel_path}` does not have a `.glb` extension.").into_boxed_str(),
            path: rel_path.into(),
            expected: "a binary glTF 2.0 path ending in `.glb`".into(),
            got: rel_path.into(),
            hint: "Pass a `.glb` asset path listed by `project_files`.",
        });
    }

    let meta = fs::symlink_metadata(&full_path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            GlbInspectFailure {
                code: "glb_not_found",
                message: format!("`.glb` file `{rel_path}` was not found in the project.")
                    .into_boxed_str(),
                path: rel_path.into(),
                expected: "an existing `.glb` file inside the project".into(),
                got: "missing".into(),
                hint: "Check `project_files` for available `.glb` assets.",
            }
        } else {
            GlbInspectFailure {
                code: "glb_unreadable",
                message: format!("Could not read metadata for `{rel_path}`: {err}")
                    .into_boxed_str(),
                path: rel_path.into(),
                expected: "a readable regular `.glb` file".into(),
                got: err.to_string().into_boxed_str(),
                hint: "Verify file permissions and retry.",
            }
        }
    })?;

    let ft = meta.file_type();
    if ft.is_symlink() || !ft.is_file() {
        let kind_label = if ft.is_symlink() {
            "symlink"
        } else if ft.is_dir() {
            "directory"
        } else {
            "non-regular file"
        };
        return Err(GlbInspectFailure {
            code: "glb_not_regular_file",
            message: format!(
                "`{rel_path}` is a {kind_label}; `.glb` inspection requires a regular file."
            )
            .into_boxed_str(),
            path: rel_path.into(),
            expected: "a regular `.glb` file".into(),
            got: kind_label.into(),
            hint: "Replace the entry with a regular `.glb` file inside the project.",
        });
    }

    if let Err(err) = check_glb_file_bytes(meta.len()) {
        return Err(GlbInspectFailure::from_gltf_error(&err));
    }

    let file = fs::File::open(&full_path).map_err(|err| GlbInspectFailure {
        code: "glb_unreadable",
        message: format!("Could not open `{rel_path}`: {err}").into_boxed_str(),
        path: rel_path.into(),
        expected: "a readable regular `.glb` file".into(),
        got: err.to_string().into_boxed_str(),
        hint: "Verify file permissions and retry.",
    })?;

    let open_meta = file.metadata().map_err(|err| GlbInspectFailure {
        code: "glb_unreadable",
        message: format!("Could not inspect open file `{rel_path}`: {err}").into_boxed_str(),
        path: rel_path.into(),
        expected: "a regular `.glb` file".into(),
        got: err.to_string().into_boxed_str(),
        hint: "Verify file permissions and retry.",
    })?;
    if !open_meta.is_file() || !engine_scene::document::same_file(&meta, &open_meta) {
        return Err(GlbInspectFailure {
            code: "glb_not_regular_file",
            message: format!("`{rel_path}` changed while opening or is not a regular file.")
                .into_boxed_str(),
            path: rel_path.into(),
            expected: "a stable regular `.glb` file inside the project".into(),
            got: "replaced or non-regular file".into(),
            hint: "Replace the entry with a regular `.glb` file inside the project and retry.",
        });
    }
    if let Err(err) = check_glb_file_bytes(open_meta.len()) {
        return Err(GlbInspectFailure::from_gltf_error(&err));
    }

    let cap_plus_one = MAX_GLB_FILE_BYTES.saturating_add(1);
    let initial_cap = usize::try_from(open_meta.len().min(MAX_GLB_FILE_BYTES)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(initial_cap);
    file.take(cap_plus_one)
        .read_to_end(&mut bytes)
        .map_err(|err| GlbInspectFailure {
            code: "glb_unreadable",
            message: format!("Failed reading `{rel_path}`: {err}").into_boxed_str(),
            path: rel_path.into(),
            expected: "readable `.glb` bytes".into(),
            got: err.to_string().into_boxed_str(),
            hint: "Verify the `.glb` file on disk and retry.",
        })?;

    let (authored, report) = inspect_authored_glb_with_document(&bytes)?;
    let wireframe_segments =
        extract_wireframe_segments(&authored.document, MAX_PREVIEW_WIREFRAME_SEGMENTS);
    Ok(LoadedGlbPreview {
        report,
        wireframe_segments,
    })
}

fn resolve_project_root(studio: &StudioState) -> PathBuf {
    studio
        .files
        .project_root
        .clone()
        .unwrap_or_else(|| crate::ScriptWorkspaceState::project_root_for_scene(&studio.scene_path))
}

fn probe_stamp(root: &Path, rel_path: &str) -> Option<FileStamp> {
    let full = confined_join(root, rel_path).ok()?;
    let m = fs::symlink_metadata(&full).ok()?;
    if m.file_type().is_symlink() || !m.file_type().is_file() {
        return None;
    }
    Some(FileStamp::from_meta(full, &m))
}

fn ensure_cached(studio: &StudioState, cache: &mut GlbInspectorState, rel_path: &str) {
    let root = resolve_project_root(studio);
    let current_stamp = probe_stamp(&root, rel_path);

    let needs_reload =
        cache.outcome.is_none() || cache.rel_path != rel_path || cache.stamp != current_stamp;

    if needs_reload {
        let outcome = load_project_glb_preview(&root, rel_path);
        if let Ok(loaded) = &outcome {
            fit_rig_to_report(&mut cache.preview_rig, &loaded.report);
        } else {
            cache.preview_rig = CameraRig3d::default();
        }
        cache.rel_path = rel_path.to_owned();
        cache.stamp = current_stamp;
        cache.outcome = Some(outcome);
    }
}

fn fit_rig_to_report(rig: &mut CameraRig3d, report: &GlbInspectionReport) {
    *rig = CameraRig3d::default();
    if let Some(b) = &report.scene_bounds {
        let c = b.center_m;
        let half = DVec3::new(
            f64::from(b.size_m[0]) * 0.5,
            f64::from(b.size_m[1]) * 0.5,
            f64::from(b.size_m[2]) * 0.5,
        );
        let r = half.length().max(0.4);
        rig.frame_sphere([f64::from(c[0]), f64::from(c[1]), f64::from(c[2])], r);
    }
}

/// Draws the central `.glb` 3D Model Inspector tab (`surfaces.rs` `(ProjectItemKind::Model3d, false)`).
pub fn draw_tab(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    rel_path: &str,
) {
    ui_state.visible_panels.push("glb_inspector");
    ensure_cached(studio, &mut ui_state.glb_inspector, rel_path);

    let p = palette_for(studio.theme);
    CentralPanel::default()
        .frame(Frame::NONE.fill(p.bg_app).inner_margin(Margin::same(16)))
        .show(root_ui, |ui| {
            // Header bar
            let mut request_reload = false;
            let mut request_fit = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    semibold(format!("{rel_path}  ·  3D Model (.glb)"), 17.0).color(p.text_primary),
                );
                if let Some(Ok(loaded)) = ui_state.glb_inspector.cached_outcome() {
                    let badge_col = if loaded.report.totals.webgl2_2048_safe {
                        p.success
                    } else {
                        p.warning
                    };
                    let badge_txt = if loaded.report.totals.webgl2_2048_safe {
                        format!(
                            "{} B  ·  WebGL2-safe (<= {} px)",
                            loaded.report.file_bytes, WEBGL2_SAFE_IMAGE_DIMENSION
                        )
                    } else {
                        format!(
                            "{} B  ·  Texture exceeds {} px WebGL2 cap",
                            loaded.report.file_bytes, WEBGL2_SAFE_IMAGE_DIMENSION
                        )
                    };
                    ui.label(RichText::new(badge_txt).size(12.5).color(badge_col));
                    let fit_btn = ui.button("Fit 3D Preview");
                    paint_focus_ring(ui, &fit_btn, studio.theme);
                    if fit_btn.clicked() {
                        request_fit = true;
                    }
                }
                let reload_btn = ui.button("Reload");
                paint_focus_ring(ui, &reload_btn, studio.theme);
                if reload_btn.clicked() {
                    request_reload = true;
                }
                crate::renderer3d_ui::draw_inspector_header_button(
                    ui,
                    studio,
                    &mut ui_state.renderer3d_ui,
                );
            });

            if request_reload {
                ui_state.glb_inspector.invalidate();
                ensure_cached(studio, &mut ui_state.glb_inspector, rel_path);
            }
            if request_fit && let Some(Ok(loaded)) = ui_state.glb_inspector.outcome.clone() {
                fit_rig_to_report(&mut ui_state.glb_inspector.preview_rig, &loaded.report);
            }

            ui.add_space(10.0);

            let Some(outcome) = ui_state.glb_inspector.outcome.clone() else {
                return;
            };

            match outcome {
                Err(failure) => draw_refusal_card(ui, studio, rel_path, &failure),
                Ok(loaded) => {
                    ScrollArea::vertical()
                        .id_salt(("glb_inspector_scroll", rel_path))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            draw_preview_canvas_3d(ui, studio, ui_state, rel_path, &loaded);
                            ui.add_space(12.0);
                            draw_report_sections(ui, studio, &loaded.report);
                        });
                }
            }
        });
}

/// Draws a compact `.glb` summary + `"Inspect .glb"` button under an entity's `Asset` property
/// in the right-hand Inspector panel when the path ends in `.glb`, caching by `FileStamp` so
/// disk reads only occur when the file changes. Returns `true` when `"Inspect .glb"` is clicked.
pub fn draw_inline_asset_card(
    ui: &mut Ui,
    studio: &StudioState,
    cache: &mut GlbInspectorState,
    asset_rel: &str,
) -> bool {
    let trimmed = asset_rel.trim();
    if !trimmed.to_ascii_lowercase().ends_with(".glb") {
        return false;
    }
    let p = palette_for(studio.theme);
    let root = resolve_project_root(studio);
    let stamp = probe_stamp(&root, trimmed);
    let needs_load = cache
        .inline_cache
        .get(trimmed)
        .is_none_or(|(cached_stamp, _)| *cached_stamp != stamp);
    if needs_load {
        if cache.inline_cache.len() >= 64 {
            cache.inline_cache.clear();
        }
        let res = load_project_glb_preview(&root, trimmed).map(|p| p.report);
        cache.inline_cache.insert(trimmed.to_owned(), (stamp, res));
    }
    let summary = &cache.inline_cache.get(trimmed).expect("just cached").1;
    let mut open_clicked = false;

    Frame::NONE
        .fill(p.bg_raised)
        .corner_radius(CornerRadius::same(6))
        .stroke(Stroke::new(
            1.0,
            if summary.is_ok() {
                p.border_default
            } else {
                p.error
            },
        ))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                match summary {
                    Ok(report) => {
                        let t = &report.totals;
                        let size_txt = report.scene_bounds.as_ref().map_or_else(
                            || "empty bounds".to_owned(),
                            |b| {
                                format!(
                                    "[{:.2}×{:.2}×{:.2} m]",
                                    b.size_m[0], b.size_m[1], b.size_m[2]
                                )
                            },
                        );
                        ui.label(
                            RichText::new(format!(
                                ".glb · {} mesh(es) · {} tris · {} mat(s) · {size_txt}",
                                t.meshes, t.triangles, t.materials,
                            ))
                            .size(12.0)
                            .color(p.text_secondary),
                        );
                    }
                    Err(err) => {
                        ui.label(
                            RichText::new(format!(".glb error ({}) · {}", err.code, err.message))
                                .size(12.0)
                                .color(p.error),
                        );
                    }
                }
                let btn = ui.small_button("Inspect .glb");
                paint_focus_ring(ui, &btn, studio.theme);
                if btn
                    .on_hover_text("Open this 3D model in the .glb Inspector tab")
                    .clicked()
                {
                    open_clicked = true;
                }
            });
        });
    open_clicked
}

fn draw_refusal_card(
    ui: &mut Ui,
    studio: &StudioState,
    rel_path: &str,
    failure: &GlbInspectFailure,
) {
    let p = palette_for(studio.theme);
    Frame::NONE
        .fill(p.bg_panel)
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.5, p.error))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.label(
                semibold(
                    format!("Refused `.glb` Model ({}) — {}", failure.code, rel_path),
                    15.5,
                )
                .color(p.error),
            );
            ui.add_space(6.0);
            ui.label(
                RichText::new(failure.message.as_ref())
                    .size(13.5)
                    .color(p.text_primary),
            );
            ui.add_space(8.0);
            for (k, v) in [
                ("Code", failure.code),
                ("Path", failure.path.as_ref()),
                ("Expected", failure.expected.as_ref()),
                ("Got", failure.got.as_ref()),
                ("Fix hint", failure.hint),
            ] {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("{k}:"))
                            .strong()
                            .size(12.5)
                            .color(p.text_secondary),
                    );
                    ui.label(
                        RichText::new(v)
                            .monospace()
                            .size(12.5)
                            .color(p.text_primary),
                    );
                });
            }
        });
}

fn draw_preview_canvas_3d(
    ui: &mut Ui,
    studio: &StudioState,
    ui_state: &mut StudioUiInteraction,
    rel_path: &str,
    loaded: &LoadedGlbPreview,
) {
    let p = palette_for(studio.theme);
    let desired_h = 230.0_f32.min((ui.available_height() * 0.42).max(150.0));
    let (rect, response) = ui.allocate_exact_size(
        vec2(ui.available_width().max(180.0), desired_h),
        Sense::click_and_drag(),
    );

    let rig = &mut ui_state.glb_inspector.preview_rig;
    if response.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.5 {
            rig.dolly(if scroll_y > 0.0 { 0.88 } else { 1.14 });
        }
    }
    if response.dragged_by(PointerButton::Middle) {
        let d = response.drag_delta();
        rig_pan_points(rig, rect, f64::from(d.x), f64::from(d.y));
    } else if response.dragged_by(PointerButton::Primary)
        || response.dragged_by(PointerButton::Secondary)
    {
        let d = response.drag_delta();
        rig.orbit(-f64::from(d.x) * 0.008, -f64::from(d.y) * 0.008);
    }
    let rig_snapshot = *rig;

    let ppp = ui.ctx().pixels_per_point().max(0.5);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        let raw_w = f64::from(rect.width()) * f64::from(ppp);
        let raw_h = f64::from(rect.height()) * f64::from(ppp);
        let px_w = if raw_w.is_finite() {
            raw_w.round().clamp(1.0, 65_535.0) as u32
        } else {
            64
        };
        let px_h = if raw_h.is_finite() {
            raw_h.round().clamp(1.0, 65_535.0) as u32
        } else {
            64
        };
        ui_state.renderer3d_pixel_size = [px_w, px_h];
    }
    ui_state.renderer3d_glb_target = Some((rel_path.to_owned(), rig_snapshot));

    let painter = ui.painter().with_clip_rect(rect);
    if let Some(tex_id) = ui_state.renderer3d_tex_id {
        painter.image(
            tex_id,
            rect,
            egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        painter.rect_filled(rect, CornerRadius::same(8), p.bg_canvas);
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(1.0, p.border_default),
        StrokeKind::Inside,
    );

    let view = rig_view3d(&rig_snapshot, rect);
    let Ok(displayed) = view.displayed() else {
        return;
    };

    let show_wireframe =
        studio.renderer_3d().wireframe_overlay || ui_state.renderer3d_tex_id.is_none();

    if show_wireframe {
        // Origin +X/+Y/+Z 1 m triad
        draw_segment_3d(
            &painter,
            &displayed,
            DVec3::ZERO,
            DVec3::X,
            Stroke::new(1.6, Color32::from_rgb(240, 100, 84)),
        );
        draw_segment_3d(
            &painter,
            &displayed,
            DVec3::ZERO,
            DVec3::Y,
            Stroke::new(1.6, Color32::from_rgb(92, 199, 119)),
        );
        draw_segment_3d(
            &painter,
            &displayed,
            DVec3::ZERO,
            DVec3::Z,
            Stroke::new(1.6, Color32::from_rgb(88, 166, 242)),
        );

        // Wireframe mesh edges
        let edge_stroke = Stroke::new(1.15, p.accent_text);
        for &(a, b, _mesh_idx) in &loaded.wireframe_segments {
            draw_segment_3d(
                &painter,
                &displayed,
                DVec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2])),
                DVec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2])),
                edge_stroke,
            );
        }

        // Scene AABB bounds box
        if let Some(b) = &loaded.report.scene_bounds {
            let min = DVec3::new(
                f64::from(b.min_m[0]),
                f64::from(b.min_m[1]),
                f64::from(b.min_m[2]),
            );
            let max = DVec3::new(
                f64::from(b.max_m[0]),
                f64::from(b.max_m[1]),
                f64::from(b.max_m[2]),
            );
            let corners = [
                DVec3::new(min.x, min.y, min.z),
                DVec3::new(max.x, min.y, min.z),
                DVec3::new(max.x, max.y, min.z),
                DVec3::new(min.x, max.y, min.z),
                DVec3::new(min.x, min.y, max.z),
                DVec3::new(max.x, min.y, max.z),
                DVec3::new(max.x, max.y, max.z),
                DVec3::new(min.x, max.y, max.z),
            ];
            const EDGES: [(usize, usize); 12] = [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ];
            let box_stroke = Stroke::new(1.2, p.copper.gamma_multiply(0.85));
            for (i, j) in EDGES {
                draw_segment_3d(&painter, &displayed, corners[i], corners[j], box_stroke);
            }
        }
    }

    painter.text(
        Pos2::new(rect.left() + 10.0, rect.bottom() - 10.0),
        egui::Align2::LEFT_BOTTOM,
        format!(
            "Drag to orbit · Middle-drag to pan · Wheel to zoom  ({} wireframe edges)",
            loaded.wireframe_segments.len()
        ),
        egui::FontId::proportional(11.5),
        p.text_secondary,
    );
}

fn section_card(ui: &mut Ui, studio: &StudioState, title: &str, body: impl FnOnce(&mut Ui)) {
    let p = palette_for(studio.theme);
    Frame::NONE
        .fill(p.bg_panel)
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0, p.border_default))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.label(semibold(title, 14.5).color(p.text_primary));
            ui.add_space(6.0);
            body(ui);
        });
    ui.add_space(10.0);
}

fn draw_report_sections(ui: &mut Ui, studio: &StudioState, report: &GlbInspectionReport) {
    let p = palette_for(studio.theme);
    let t = &report.totals;

    // 1. Summary & Scene Bounds
    section_card(ui, studio, "Summary & Scene Bounds (metres)", |ui| {
        let short_sha: String = report.sha256.chars().take(12).collect();
        ui.horizontal_wrapped(|ui| {
            for (label, val) in [
                ("SHA-256", short_sha),
                ("Meshes", t.meshes.to_string()),
                ("Primitives", t.primitives.to_string()),
                ("Vertices", t.vertices.to_string()),
                ("Triangles", t.triangles.to_string()),
                ("Materials", t.materials.to_string()),
                (
                    "Textures",
                    format!("{} ({} B RGBA8)", t.images, t.decoded_rgba_bytes),
                ),
                (
                    "Nodes",
                    format!("{} ({} instances)", t.nodes, t.scene_instances),
                ),
            ] {
                ui.label(
                    RichText::new(format!("{label}:"))
                        .size(12.5)
                        .color(p.text_secondary),
                );
                ui.label(
                    RichText::new(val)
                        .monospace()
                        .size(12.5)
                        .color(p.text_primary),
                );
                ui.add_space(6.0);
            }
        });
        ui.add_space(4.0);
        if let Some(b) = &report.scene_bounds {
            ui.label(
                RichText::new(format!(
                    "AABB min [{:.3}, {:.3}, {:.3}] m  ·  max [{:.3}, {:.3}, {:.3}] m  ·  size [{:.3} × {:.3} × {:.3}] m",
                    b.min_m[0], b.min_m[1], b.min_m[2],
                    b.max_m[0], b.max_m[1], b.max_m[2],
                    b.size_m[0], b.size_m[1], b.size_m[2],
                ))
                .monospace()
                .size(12.5)
                .color(p.text_primary),
            );
            ui.label(
                RichText::new(format!(
                    "Center [{:.3}, {:.3}, {:.3}] m  ·  Scene roots: {}",
                    b.center_m[0], b.center_m[1], b.center_m[2], t.scene_roots,
                ))
                .monospace()
                .size(12.5)
                .color(p.text_secondary),
            );
        } else {
            ui.label(
                RichText::new("Bounds: empty geometry (no active scene mesh instances)")
                    .color(p.text_secondary),
            );
        }
    });

    // 2. Non-fatal glTF diagnostics (ignored features)
    if !report.diagnostics.is_empty() {
        section_card(
            ui,
            studio,
            &format!("Diagnostics ({})", report.diagnostics.len()),
            |ui| {
                for d in &report.diagnostics {
                    ui.label(
                        RichText::new(format!("[{}] {} at {}", d.code, d.feature, d.path))
                            .monospace()
                            .size(12.5)
                            .color(p.warning),
                    );
                }
            },
        );
    }

    // 3. Meshes & Primitives
    section_card(
        ui,
        studio,
        &format!("Meshes & Primitives ({})", report.meshes.len()),
        |ui| {
            if report.meshes.is_empty() {
                ui.label(RichText::new("No meshes in document.").color(p.text_secondary));
            }
            for mesh in &report.meshes {
                let title = mesh.name.as_deref().map_or_else(
                    || format!("Mesh #{}", mesh.index),
                    |n| format!("Mesh #{} · {n}", mesh.index),
                );
                ui.label(
                    RichText::new(format!(
                        "{title}  ({} verts, {} tris, {}, {} prims, r={:.3} m)",
                        mesh.vertices,
                        mesh.triangles,
                        mesh.index_type,
                        mesh.primitives.len(),
                        mesh.bounding_sphere.radius_m,
                    ))
                    .strong()
                    .size(13.0)
                    .color(p.text_primary),
                );
                for prim in &mesh.primitives {
                    let mat_label = prim
                        .material_index
                        .and_then(|idx| {
                            report
                                .materials
                                .iter()
                                .find(|m| m.index == idx)
                                .and_then(|m| m.name.clone())
                                .or_else(|| Some(format!("mat #{idx}")))
                        })
                        .unwrap_or_else(|| "default".to_owned());
                    ui.label(
                        RichText::new(format!(
                            "  prim #{} · {} tris · mat: {mat_label} · size [{:.2}×{:.2}×{:.2} m]",
                            prim.index,
                            prim.triangles,
                            prim.bounds.size_m[0],
                            prim.bounds.size_m[1],
                            prim.bounds.size_m[2],
                        ))
                        .monospace()
                        .size(12.0)
                        .color(p.text_secondary),
                    );
                }
                ui.add_space(4.0);
            }
        },
    );

    // 4. Materials & Textures
    section_card(
        ui,
        studio,
        &format!(
            "Materials ({}) & Decoded Images ({})",
            report.materials.len(),
            report.images.len()
        ),
        |ui| {
            let chan_u8 = |v: f32| -> u8 {
                let clamped = if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                // `clamped * 255.0` is finite in `[0.0, 255.0]`, so `round()` fits in `0..=255`.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    (clamped * 255.0).round() as u8
                }
            };
            for mat in &report.materials {
                ui.horizontal_wrapped(|ui| {
                    let c = mat.base_color_srgb;
                    let swatch_col = Color32::from_rgba_unmultiplied(
                        chan_u8(c[0]),
                        chan_u8(c[1]),
                        chan_u8(c[2]),
                        chan_u8(c[3]),
                    );
                    let (sw, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
                    ui.painter()
                        .rect_filled(sw, CornerRadius::same(3), swatch_col);
                    ui.painter().rect_stroke(
                        sw,
                        CornerRadius::same(3),
                        Stroke::new(1.0, p.border_control),
                        StrokeKind::Inside,
                    );
                    let name = mat.name.as_deref().unwrap_or("unnamed");
                    ui.label(
                        RichText::new(format!(
                            "Mat #{} · {name} · alpha:{} · metallic:{:.2} · roughness:{:.2}{}{}",
                            mat.index,
                            mat.alpha_mode,
                            mat.metallic,
                            mat.roughness,
                            if mat.double_sided {
                                " · double-sided"
                            } else {
                                ""
                            },
                            if mat.unlit { " · unlit" } else { "" },
                        ))
                        .monospace()
                        .size(12.0)
                        .color(p.text_primary),
                    );
                });
            }
            if !report.images.is_empty() {
                ui.add_space(6.0);
                for img in &report.images {
                    let col = if img.webgl2_2048_safe {
                        p.text_secondary
                    } else {
                        p.warning
                    };
                    ui.label(
                        RichText::new(format!(
                            "Image #{} · image/png · {}×{} px · {} B RGBA8{}",
                            img.index,
                            img.width,
                            img.height,
                            img.rgba_bytes,
                            if img.webgl2_2048_safe {
                                ""
                            } else {
                                " · (> 2048 px WebGL2 safe cap)"
                            },
                        ))
                        .monospace()
                        .size(12.0)
                        .color(col),
                    );
                }
            }
        },
    );

    // 5. Node Hierarchy
    section_card(
        ui,
        studio,
        &format!("Node Hierarchy ({})", report.nodes.len()),
        |ui| {
            for node in &report.nodes {
                let name = node.name.as_deref().unwrap_or("unnamed");
                let mesh_str = node
                    .mesh_index
                    .map_or_else(String::new, |m| format!(" · mesh #{m}"));
                ui.label(
                    RichText::new(format!(
                        "Node #{} · {name}{mesh_str} · T[{:.2}, {:.2}, {:.2}] · S[{:.2}, {:.2}, {:.2}] · children:{:?}",
                        node.index,
                        node.translation_m[0],
                        node.translation_m[1],
                        node.translation_m[2],
                        node.scale[0],
                        node.scale[1],
                        node.scale[2],
                        node.children,
                    ))
                    .monospace()
                    .size(12.0)
                    .color(p.text_secondary),
                );
            }
        },
    );
}
