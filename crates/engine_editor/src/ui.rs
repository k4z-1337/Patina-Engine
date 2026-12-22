//! Studio's native shell delegates placement to the workspace composer.
//! Document changes use the same controllers as the agent and command palette.
pub(crate) mod diagnostics;
mod first_steps;
pub(crate) mod icons;
mod launch;
mod mcp;
mod scenes;
mod title_bar;
mod workspace;
pub(crate) use workspace::focus_files;

#[path = "ai_preview.rs"]
mod ai_preview;
#[path = "animator_panel.rs"]
mod animator_panel;
#[path = "destruction_panel.rs"]
mod destruction_panel;
#[path = "export_panel.rs"]
mod export_panel;
#[path = "game_menu_ui.rs"]
mod game_menu_ui;
#[path = "material_editor.rs"]
mod material_editor;
#[path = "menu_access.rs"]
mod menu_access;
#[path = "net_panel.rs"]
mod net_panel;
#[path = "new_project.rs"]
mod new_project;
#[path = "timeline_preview.rs"]
mod timeline_preview;

use egui::accesskit::Role;
use egui::{
    Align, Color32, CornerRadius, Frame, Id, Key, Layout, Margin, MenuBar, Panel, Pos2, Rect,
    RichText, Sense, Stroke, StrokeKind, Ui, WidgetInfo, vec2,
};
use engine_scene::document::Space;
use engine_scene::viewport::gizmo3d::document_space;
use engine_scene::{FieldKind, FieldSpec, ProblemSeverity, SceneEntityId};
use glam::{IVec2, Vec2};
use serde_json::{Value, json};

use crate::project_files::OpenTabKind;
use crate::sample::STUDIO_TILE_PALETTE;
use crate::script_workspace::WorkspaceSurface;
use crate::state::{
    BottomTab, CommandAction, GridProjection, LogLevel, PendingDestructiveAction, STUDIO_COMMANDS,
    SimpleTab, StudioModal, StudioState, StudioTheme, StudioTool, UiMode, extract_xy,
};
use crate::theme::{
    ALERT_CORAL, PATINA_TEAL, PLAY_EMERALD, StudioIcon, WARN_AMBER, apply_studio_theme,
    paint_focus_ring, paint_studio_icon_in, palette_for, semibold,
};
use crate::viewport_gpu::{AtlasUv, atlas_uvs};

#[derive(Clone, Copy, Default)]
pub(crate) struct WindowStatus {
    pub maximized: bool,
    pub minimized: Option<bool>,
    pub focused: bool,
}

/// Transient per-gesture interaction tracking for `egui` pointer drags, focus restoration, and viewport layout.
#[derive(Default)]
pub struct StudioUiInteraction {
    pub(crate) window: WindowStatus,
    /// Both the OS and title button can ask to close before a focused editor sees input.
    pub(crate) close_requested: bool,
    /// A close waiting one frame for a focused field to blur and save first.
    blur_before_close: bool,
    pub(crate) visible_panels: Vec<&'static str>,
    pub(crate) drawn_surface: Option<&'static str>,
    pub(crate) compact: bool,
    pending_connection_copy: Option<(Id, bool)>,
    brand: Option<Result<egui::TextureHandle, ()>>,
    /// Active stroke/drag group ID while primary mouse button is held in Viewport or Inspector sliders.
    pub active_pointer_group: Option<u64>,
    /// The Inspector text or number field being typed in, and its gesture: one while it keeps focus, so
    /// its keystrokes are one entry, checked against others' changes from the first on.
    pub focus_group: Option<(Id, u64)>,
    /// Last tile painted during the current brush/eraser drag to avoid redundant commands per frame.
    pub last_painted_tile: Option<(i32, i32)>,
    /// Entity currently being dragged in Viewport (`Move` tool).
    pub dragging_entity: Option<SceneEntityId>,
    drag_offset: Vec2,
    pub(crate) pad_movement: Vec2,
    /// Prefab ID currently being dragged from the Prefab Browser into the Viewport.
    pub dragging_prefab: Option<String>,
    /// World coordinate under the mouse cursor inside the Viewport (used for GPU hover ghost).
    pub hovered_world_pos: Option<Vec2>,
    viewport_rect: Option<egui::Rect>,
    crash_inspector: super::crash_inspector::Panel,
    /// Physical pixel size `(width, height)` of the central Viewport image widget on the latest frame.
    pub viewport_pixel_size: [u32; 2],
    /// Category filter in the Tile Palette (`"All"`, `"Ground"`, `"Decor"`, `"Collision"`).
    pub tile_category_filter: String,
    /// Optional `icons@2x.png` v2 icon sheet texture handle (`T-25`).
    pub icon_tex_id: Option<egui::TextureId>,
    /// Widget `Id` that held focus right before `Play` started, restored on `Stop` (`T-28`).
    pub focused_before_play: Option<Id>,
    /// Widget `Id` that held focus right before a modal (`ControlsHelp` / `StartScreen`) opened, restored on close.
    pub focused_before_modal: Option<Id>,
    /// Programmatic request to move keyboard focus onto the Map Viewport canvas.
    pub request_map_keyboard_focus: bool,
    /// Whether the `16`-variant grid in `Tiles` is expanded in compact mode.
    pub variants_expanded_compact: bool,
    pub(super) return_to_start_screen: bool,
    export_panel: export_panel::Panel,
    destruction: destruction_panel::Panel,
    new_project: new_project::Panel,
    project_upgrade: crate::project_upgrade::Panel,
    ai_preview: ai_preview::Panel,
    animator_panel: animator_panel::Panel,
    menu_access: menu_access::Panel,
    net_panel: net_panel::Panel,
    timeline_preview: timeline_preview::Panel,
    materials: material_editor::MaterialEditor,
    media_preview: crate::media_editor::MediaPreview,
    lighting_gizmos: crate::lighting_gizmos::LightingGizmos,
    physics_gizmos: crate::physics_gizmos::PhysicsGizmos,
    rig_gizmos: crate::rig_gizmos::RigGizmos,
    spline_gizmos: crate::spline_gizmos::SplineGizmos,
    pub(crate) comments: crate::comments::StudioComments,
    pub(crate) sprite_import: crate::sprite_import::SpriteImportWizard,
    /// Transient 3D viewport gizmo hover, active drag gesture, and live readout state (`E4`).
    pub gizmo3d: crate::gizmo3d_ui::GizmoUiState3d,
    /// Cached `.glb` 3D model inspector preview state (`E4`).
    pub glb_inspector: crate::glb_inspector::GlbInspectorState,
    /// Studio **3D Renderer** floating controls panel & slider gesture coalescer (`#5507`).
    pub renderer3d_ui: crate::renderer3d_ui::Renderer3dUiState,
    /// Registered `egui::TextureId` for the embedded M7 3D preview renderer (`None` in CPU-only tests).
    pub renderer3d_tex_id: Option<egui::TextureId>,
    /// Size `[width, height]` of the shown 3D viewport or `.glb` preview in physical pixels, not
    /// rounded.
    pub renderer3d_pixel_size: [f64; 2],
    /// When `Some((rel_path, preview_rig))`, `StudioRenderer3d` renders the `.glb` Inspector preview.
    pub renderer3d_glb_target: Option<(String, crate::state::CameraRig3d)>,
    /// Last applied theme so we only re-style `egui::Context` when changed.
    applied_theme: Option<StudioTheme>,
}

impl StudioUiInteraction {
    fn draw_gizmos(
        &mut self,
        ui: &Ui,
        studio: &StudioState,
        rect: Rect,
        vp_px_vec: Vec2,
        ppp: f32,
    ) {
        let controls = studio.controls();
        if controls.lighting_gizmos && studio.pie.is_none() {
            self.lighting_gizmos.draw(ui, studio, rect, vp_px_vec, ppp);
        }
        if controls.physics_gizmos {
            self.physics_gizmos.draw(ui, studio, rect, vp_px_vec, ppp);
        }
        if controls.spline_gizmos {
            self.spline_gizmos.draw(ui, studio, rect, vp_px_vec, ppp);
        }
        if controls.rig_gizmos {
            self.rig_gizmos.draw(ui, studio, rect, vp_px_vec, ppp);
        }
    }

    pub(crate) fn network_stats(&self, origin: u64) -> engine_debug::studio_stats::Network {
        self.net_panel.measured(origin)
    }

    pub(crate) fn project_modal(&self) -> Option<&'static str> {
        self.new_project.modal_name()
    }

    pub(crate) fn viewport_bounds(&self, studio: &StudioState) -> Option<(i32, i32, u32, u32)> {
        let rect = self.viewport_rect?;
        let scale = studio.camera().pixels_per_point;
        fn offset(value: f32) -> Option<i32> {
            let n = value.round();
            if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&f64::from(n)) {
                return None;
            }
            // The rounded physical coordinate has been checked against both limits.
            #[expect(
                clippy::cast_possible_truncation,
                reason = "finite integral i32 in range"
            )]
            Some(n as i32)
        }
        // The displayed canvas can stretch a capped offscreen texture.
        // Round the physical edges separately to match the composited image.
        let x = offset(rect.left() * scale)?;
        let y = offset(rect.top() * scale)?;
        let right = offset(rect.right() * scale)?;
        let bottom = offset(rect.bottom() * scale)?;
        Some((
            x,
            y,
            u32::try_from(i64::from(right) - i64::from(x)).ok()?,
            u32::try_from(i64::from(bottom) - i64::from(y)).ok()?,
        ))
    }

    /// Save every panel's unsaved edits, as the prompt's Save does.
    pub fn save_unsaved_drafts(&mut self, studio: &mut StudioState) -> Result<(), String> {
        studio.save_unsaved_drafts()
    }

    /// Drop every panel's unsaved edits, as the prompt's Discard does.
    pub fn discard_unsaved_drafts(&mut self, studio: &mut StudioState) {
        studio.discard_unsaved_drafts();
        self.sprite_import.forget_dropped(&studio.sprite_drafts);
    }

    /// Panels rendered during the most recent `draw_studio_ui` frame.
    pub fn visible_panels(&self) -> &[&'static str] {
        &self.visible_panels
    }

    /// Creates fresh UI interaction state.
    pub fn new() -> Self {
        Self {
            viewport_pixel_size: [960, 560],
            tile_category_filter: "All".to_owned(),
            ..Self::default()
        }
    }
}

fn draw_atlas_thumb(ui: &mut Ui, atlas_tex_id: egui::TextureId, uv: AtlasUv, size: egui::Vec2) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    paint_atlas_in_rect(ui, rect, atlas_tex_id, uv);
}

fn paint_atlas_in_rect(ui: &Ui, rect: Rect, atlas_tex_id: egui::TextureId, uv: AtlasUv) {
    let aspect = uv.px_size[0].max(1) as f32 / uv.px_size[1].max(1) as f32;
    let fit_size = if rect.width() / rect.height().max(1.0) > aspect {
        vec2(rect.height() * aspect, rect.height())
    } else {
        vec2(rect.width(), rect.width() / aspect)
    };
    let dst = Rect::from_center_size(rect.center(), fit_size);
    ui.painter().image(
        atlas_tex_id,
        dst,
        Rect::from_min_max(
            Pos2::new(uv.min[0], uv.min[1]),
            Pos2::new(uv.max[0], uv.max[1]),
        ),
        Color32::WHITE,
    );
}

/// Paints a `16x16` base starter icon (`32x32` atlas cell) at exact `2x` whole-number integer
/// pixel dimensions (`32.0 x 32.0`, pixel-snapped `min`) inside a Start Screen template header (`T-104` / `#845`).
fn paint_start_template_icon_2x(ui: &Ui, rect: Rect, atlas_tex_id: egui::TextureId, uv: AtlasUv) {
    let dst = if uv.px_size == [32, 32] {
        let min = Pos2::new(
            (rect.center().x - 16.0).round(),
            (rect.center().y - 16.0).round(),
        );
        Rect::from_min_size(min, vec2(32.0, 32.0))
    } else {
        let inner = rect.shrink2(vec2(8.0, 2.0));
        let aspect = uv.px_size[0].max(1) as f32 / uv.px_size[1].max(1) as f32;
        let fit = if inner.width() / inner.height().max(1.0) > aspect {
            vec2(
                (inner.height() * aspect).round().max(1.0),
                inner.height().round().max(1.0),
            )
        } else {
            vec2(
                inner.width().round().max(1.0),
                (inner.width() / aspect).round().max(1.0),
            )
        };
        let min = Pos2::new(
            (inner.center().x - fit.x * 0.5).round(),
            (inner.center().y - fit.y * 0.5).round(),
        );
        Rect::from_min_size(min, fit)
    };
    ui.painter().image(
        atlas_tex_id,
        dst,
        Rect::from_min_max(
            Pos2::new(uv.min[0], uv.min[1]),
            Pos2::new(uv.max[0], uv.max[1]),
        ),
        Color32::WHITE,
    );
}

/// Draws the entire Patina Studio desktop frame inside `root_ui` (`egui 0.37` root `Ui`).
pub fn draw_studio_ui(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    viewport_tex_id: egui::TextureId,
    atlas_tex_id: egui::TextureId,
    dt_secs: f32,
) {
    let confirming_close = matches!(
        studio.modal,
        Some(StudioModal::UnsavedChangesPrompt {
            pending: PendingDestructiveAction::CloseWindow,
        })
    );
    // Blur before any widget runs, so a field that saves on blur sees it lose focus this frame.
    let blurred = std::mem::take(&mut ui_state.blur_before_close);
    if blurred && let Some(id) = root_ui.ctx().memory(|m| m.focused()) {
        root_ui.ctx().memory_mut(|m| m.surrender_focus(id));
    }
    draw_studio_ui_frame(
        root_ui,
        studio,
        ui_state,
        viewport_tex_id,
        atlas_tex_id,
        dt_secs,
    );
    // An operating-system close (Alt+F4, the taskbar) arrives without the click that would
    // blur a field that saves on blur, so its typed text is not yet unsaved. Blur it at the
    // start of the next frame and decide then, once.
    if ui_state.close_requested
        && !confirming_close
        && !studio.should_exit_app
        && !blurred
        && root_ui.ctx().memory(|m| m.focused()).is_some()
        && !studio.has_any_unsaved_changes()
    {
        ui_state.blur_before_close = true;
        root_ui.ctx().request_repaint();
        return;
    }
    // All editors have now processed this frame's input. A duplicate close
    // request during confirmation must respect the user's answer, including Cancel.
    if std::mem::take(&mut ui_state.close_requested)
        && !confirming_close
        && !studio.should_exit_app
        && !studio.request_close_window()
    {
        root_ui.ctx().request_repaint();
    }
}

fn draw_studio_ui_frame(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    viewport_tex_id: egui::TextureId,
    atlas_tex_id: egui::TextureId,
    dt_secs: f32,
) {
    let ctx = root_ui.ctx().clone();
    if ui_state.applied_theme != Some(studio.theme) {
        apply_studio_theme(&ctx, studio.theme);
        ui_state.applied_theme = Some(studio.theme);
    }

    studio.set_pixels_per_point(ctx.pixels_per_point());
    let window_logical_width = root_ui.available_width();
    let compact_width = window_logical_width < 1180.0;
    ui_state.compact = compact_width;
    ui_state.visible_panels.clear();
    ui_state.drawn_surface = None;
    ui_state.renderer3d_glb_target = None;
    // Count both doors' edits every frame, whether or not the checklist is on screen.
    studio.first_steps();
    if studio.digest_banner_preview {
        ui_state.viewport_rect = None;
        ui_state.drawn_surface = Some("digest");
        ui_state.visible_panels.push("digest");
        draw_reconnect_digest_game_frame_preview(root_ui, studio, ui_state, viewport_tex_id);
        end_gestures_off_screen(&ctx, studio, ui_state);
        return;
    }

    let media_active = studio.pie.is_none()
        && studio.files.project_root.is_some()
        && matches!(
            studio.files.open_tabs.get(studio.files.active_tab),
            Some(OpenTabKind::AssetPreview {
                kind: crate::ProjectItemKind::Sprite | crate::ProjectItemKind::Sound,
                is_missing: false,
                ..
            })
        );
    if !media_active {
        ui_state.media_preview.leave();
    }

    handle_global_shortcuts(&ctx, studio, ui_state, compact_width);

    // Restore keyboard focus to the pre-Play control immediately after `Stop` (`T-28`)!
    if studio.restore_focus_after_stop {
        studio.restore_focus_after_stop = false;
        let fallback_id = Id::unique("patina_primary_play_stop_btn");
        let target_id = ui_state.focused_before_play.take().unwrap_or(fallback_id);
        ctx.memory_mut(|m| m.request_focus(target_id));
    }
    if studio.restore_focus_after_modal {
        studio.restore_focus_after_modal = false;
        if let Some(target_id) = ui_state.focused_before_modal.take() {
            ctx.memory_mut(|m| m.request_focus(target_id));
        }
    }

    if studio.pie.is_some() {
        if ctx.input(|i| i.key_pressed(Key::F9)) && studio.modal.is_none() {
            ui_state.comments.toggle(studio);
        }
        if document_space(&studio.doc) == Space::ThreeD {
            studio.advance_play(dt_secs, Vec2::ZERO, false);
        } else {
            let editing = ctx.egui_wants_keyboard_input() || studio.workspace.mcp;
            let movement = if editing {
                Vec2::ZERO
            } else {
                let keyboard = gather_play_movement_input(&ctx);
                if keyboard == Vec2::ZERO && studio.modal.is_none() && !studio.command_palette_open
                {
                    ui_state.pad_movement
                } else {
                    keyboard
                }
            };
            let interact = !editing
                && ctx.input(|i| {
                    i.key_pressed(Key::Space)
                        || (i.key_pressed(Key::E) && !(i.modifiers.command && i.modifiers.shift))
                });
            studio.advance_play(dt_secs, movement, interact);
        }
        ctx.request_repaint();
    } else {
        ui_state.comments.stop();
        studio.tick_autosave_at(web_time::Instant::now());
    }
    // Whichever drawer tab shows: a running Verify replay reports, or stops for another
    // project's pins.
    if studio.has_open_workspace() {
        ui_state.return_to_start_screen = false;
    }
    ui_state.comments.tick(&ctx, studio);
    // During Play too: editors such as materials stay editable while the game runs.
    #[cfg(not(target_family = "wasm"))]
    {
        studio.sync_unsaved_lock();
        // Sharing ends as soon as Studio no longer holds the shared map, not at the next
        // agent request.
        studio.end_sharing_if_map_gone();
    }

    draw_title_menu_bar(root_ui, studio, ui_state);
    let drop_world = if studio.view_3d_active() && studio.pie.is_none() {
        ui_state.viewport_rect.and_then(|rect| {
            ctx.input(|i| i.pointer.latest_pos()).and_then(|p| {
                crate::gizmo3d_ui::project_pointer_to_2d_plane_in_3d_view(studio, rect, p)
            })
        })
    } else {
        ui_state
            .viewport_rect
            .and_then(|rect| {
                ctx.input(|i| i.pointer.latest_pos())
                    .filter(|p| rect.contains(*p))
                    .map(|p| {
                        let scale = ctx.pixels_per_point();
                        studio.camera().screen_to_world(
                            Vec2::new(p.x - rect.min.x, p.y - rect.min.y) * scale,
                            Vec2::new(rect.width(), rect.height()) * scale,
                            studio.doc.tile_size.max(1) as f32,
                        )
                    })
            })
            .or(ui_state.hovered_world_pos)
    };
    ui_state
        .sprite_import
        .show(&ctx, studio, dt_secs, drop_world);

    // Over the map's top-right corner, where it was drawn last frame, clear of every panel.
    first_steps::card(&ctx, studio, ui_state);
    ui_state.viewport_rect = None;
    ui_state.net_panel.update(&ctx, studio);
    #[cfg(not(target_family = "wasm"))]
    if let Some(follow_up) = studio.pending_unrooted_save.take() {
        let return_to_welcome = studio.should_return_to_welcome();
        ui_state
            .new_project
            .begin_save_current_session(studio, follow_up, return_to_welcome);
    }
    #[cfg(not(target_family = "wasm"))]
    if let Some(picker) = studio.pending_project_picker.take() {
        let return_to_welcome = studio.should_return_to_welcome();
        match picker {
            crate::state::QueuedProjectPicker::Open => {
                ui_state
                    .new_project
                    .begin_from_welcome(false, return_to_welcome);
            }
            crate::state::QueuedProjectPicker::Create { template, sample } => {
                if let Some(template) = template {
                    ui_state
                        .new_project
                        .begin_template_from_welcome(template, return_to_welcome);
                } else if let Some(sample) = sample {
                    ui_state
                        .new_project
                        .begin_sample(sample, None, return_to_welcome);
                } else {
                    ui_state
                        .new_project
                        .begin_from_welcome(true, return_to_welcome);
                }
            }
        }
    }
    ui_state.new_project.show(&ctx, studio);
    ui_state.project_upgrade.show(&ctx, studio);
    ui_state.export_panel.show(&ctx, studio);
    ui_state.materials.show(&ctx, studio);
    crate::renderer3d_ui::draw_renderer3d_window(
        &ctx,
        studio,
        &mut ui_state.renderer3d_ui,
        &mut ui_state.visible_panels,
    );
    ui_state
        .crash_inspector
        .show(&ctx, studio.files.project_root.as_deref());

    if matches!(studio.modal, Some(StudioModal::StartScreen)) || studio.should_return_to_welcome() {
        let welcome_interactive = matches!(studio.modal, Some(StudioModal::StartScreen))
            && !ui_state.new_project.is_open();
        if !welcome_interactive {
            studio.start_screen_just_opened = false;
        }
        root_ui.add_enabled_ui(welcome_interactive, |root_ui| {
            workspace::start_bar(root_ui, studio, ui_state);
            launch::draw(root_ui, &ctx, studio, ui_state, atlas_tex_id, compact_width);
        });
        if !studio.should_return_to_welcome() {
            draw_command_palette(&ctx, studio, ui_state);
        }
        draw_active_modal(&ctx, studio, ui_state);
        end_gestures_off_screen(&ctx, studio, ui_state);
        return;
    }

    let status = workspace::draw(
        root_ui,
        studio,
        ui_state,
        viewport_tex_id,
        atlas_tex_id,
        dt_secs,
    );
    draw_command_palette(&ctx, studio, ui_state);
    draw_active_modal(&ctx, studio, ui_state);
    crate::files_ui::draw_dirty_tab_close_modal(&ctx, studio);

    settle_gestures(&ctx, studio, ui_state);
    if ctx.input(|i| !i.pointer.any_down()) {
        crate::gizmo3d_ui::finish_gizmo_drag_3d(studio, ui_state);
        if let Some(gesture) = ui_state.active_pointer_group.take() {
            studio.undo.end_gesture(gesture);
        }
        ui_state.last_painted_tile = None;
        ui_state.dragging_entity = None;
        if let Some(pid) = ui_state.dragging_prefab.take() {
            let in_3d = document_space(&studio.doc) == Space::ThreeD;
            let ground = in_3d
                .then(|| {
                    let at = ctx.input(|i| i.pointer.latest_pos())?;
                    crate::gizmo3d_ui::ground_under_pointer(studio, ui_state.viewport_rect?, at)
                })
                .flatten();
            let drop_pos = if studio.view_3d_active() && studio.pie.is_none() {
                ui_state.hovered_world_pos.or_else(|| {
                    let rect = ui_state.viewport_rect?;
                    let p = ctx.input(|i| i.pointer.latest_pos())?;
                    crate::gizmo3d_ui::project_pointer_to_2d_plane_in_3d_view(studio, rect, p)
                })
            } else {
                ui_state.hovered_world_pos
            };
            if let Some(ground) = ground {
                if let Err(error) = studio.place_prefab_on_ground(&pid, ground) {
                    studio.last_error_banner = Some(error.to_string());
                }
            } else if let Some(world_pos) = drop_pos {
                if let Err(error) = studio.place_prefab_at(&pid, world_pos) {
                    studio.last_error_banner = Some(error.to_string());
                }
            } else if studio.view_3d_active()
                && ui_state.viewport_rect.is_some_and(|r| {
                    ctx.input(|i| i.pointer.latest_pos().is_some_and(|p| r.contains(p)))
                })
            {
                let space = document_space(&studio.doc);
                let refused = studio
                    .prefabs
                    .get(&pid)
                    .and_then(|prefab| prefab.require_space(space).err());
                studio.last_error_banner = Some(match refused {
                    Some(error) => error.to_string(),
                    None if in_3d => {
                        "Point at the ground (y = 0) within ±10,000 m to drop a prefab.".to_owned()
                    }
                    None => "Point the 3D camera ray at the XY plane (z = 0) within ±10,000 to drop a prefab.".to_owned(),
                });
            }
        }
    }
    status.finish(studio, ui_state);
}

fn gather_play_movement_input(ctx: &egui::Context) -> Vec2 {
    if ctx.egui_wants_keyboard_input() {
        return Vec2::ZERO;
    }
    ctx.input(|i| {
        let mut v = Vec2::ZERO;
        if i.key_down(Key::A) || i.key_down(Key::ArrowLeft) {
            v.x -= 1.0;
        }
        if i.key_down(Key::D) || i.key_down(Key::ArrowRight) {
            v.x += 1.0;
        }
        if i.key_down(Key::W) || i.key_down(Key::ArrowUp) {
            v.y -= 1.0;
        }
        if i.key_down(Key::S) || i.key_down(Key::ArrowDown) {
            v.y += 1.0;
        }
        v
    })
}

fn start_play_saving_focus(
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
) {
    ui_state.focused_before_play = ctx.memory(|m| m.focused());
    studio.execute_command_action(CommandAction::TogglePlayStop);
}

fn handle_global_shortcuts(
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    compact_width: bool,
) {
    if ui_state.new_project.is_open() || studio.workspace.mcp {
        return;
    }
    // Note: Tab and Shift+Tab are NEVER intercepted here so egui/AccessKit focus navigation works everywhere!
    let (ctrl_p, ctrl_shift_f, ctrl_shift_e, ctrl_shift_i, ctrl_f1, esc, f5, f1, f4, f11) = ctx
        .input(|i| {
            (
                i.modifiers.command && i.key_pressed(Key::P),
                i.modifiers.command && i.modifiers.shift && i.key_pressed(Key::F),
                i.modifiers.command && i.modifiers.shift && i.key_pressed(Key::E),
                i.modifiers.command && i.modifiers.shift && i.key_pressed(Key::I),
                i.modifiers.command && i.key_pressed(Key::F1),
                i.key_pressed(Key::Escape),
                i.key_pressed(Key::F5),
                !i.modifiers.command && i.key_pressed(Key::F1),
                i.key_pressed(Key::F4),
                i.key_pressed(Key::F11),
            )
        });

    if ui_state.new_project.is_open() {
        return;
    }

    if esc {
        if crate::gizmo3d_ui::cancel_gizmo_drag_3d(studio, ui_state) {
            return;
        }
        if studio.command_palette_open {
            set_command_palette(studio, false);
        } else if matches!(studio.modal, Some(StudioModal::StartScreen)) {
            if !studio.should_return_to_welcome() {
                studio.cancel_modal();
            }
        } else if studio.modal.is_some() {
            let reopen_start = (ui_state.return_to_start_screen
                || studio.should_return_to_welcome())
                && !studio.has_open_workspace();
            studio.cancel_modal();
            if reopen_start {
                ui_state.return_to_start_screen = false;
                studio.open_modal(StudioModal::StartScreen);
            }
        } else if studio.pie.is_some() {
            studio.execute_command_action(CommandAction::TogglePlayStop);
        } else if studio.focus_map_view {
            studio.execute_command_action(CommandAction::ToggleFocusView);
        }
        return;
    }

    // While any modal is open, only allow F1 to close ControlsHelp itself (or cold-start
    // project shortcuts on cold StartScreen / ControlsHelp) — never let F1/F5/Ctrl+P bypass UnsavedChangesPrompt (`#195`)!
    if studio.modal.is_some() {
        if f1 && matches!(studio.modal, Some(StudioModal::ControlsHelp)) {
            ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::F1));
            let reopen_start = (ui_state.return_to_start_screen
                || studio.should_return_to_welcome())
                && !studio.has_open_workspace();
            studio.cancel_modal();
            if reopen_start {
                ui_state.return_to_start_screen = false;
                studio.open_modal(StudioModal::StartScreen);
            }
            return;
        }
        if studio.should_return_to_welcome()
            && matches!(
                studio.modal,
                Some(StudioModal::StartScreen | StudioModal::ControlsHelp)
            )
        {
            let (ldtk, ctrl_o, ctrl_n) = ctx.input_mut(|i| {
                (
                    i.consume_key(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, Key::I),
                    i.consume_key(egui::Modifiers::COMMAND, Key::O),
                    i.consume_key(egui::Modifiers::COMMAND, Key::N),
                )
            });
            if ldtk || ctrl_shift_i {
                studio.dismiss_modal_for_picker();
                ui_state.new_project.begin_for_ldtk_from_welcome(true);
                return;
            }
            if ctrl_o {
                studio.dismiss_modal_for_picker();
                ui_state.new_project.begin_from_welcome(false, true);
                return;
            }
            if ctrl_n {
                studio.dismiss_modal_for_picker();
                ui_state.new_project.begin_blank_from_welcome(true);
                return;
            }
        }
        return;
    }

    if ctrl_p {
        let open = !studio.command_palette_open;
        set_command_palette(studio, open);
        return;
    }

    if studio.command_palette_open {
        return;
    }

    if ctrl_shift_f {
        focus_files(ctx, studio, CommandAction::FindProjectFile);
        return;
    }
    if ctrl_shift_e {
        focus_files(ctx, studio, CommandAction::ToggleProjectFiles);
        return;
    }
    if ctrl_shift_i {
        studio.execute_command_action(CommandAction::ImportLdtkModal);
        return;
    }

    if f5 {
        if studio.pie.is_some() {
            studio.execute_command_action(CommandAction::TogglePlayStop);
        } else {
            start_play_saving_focus(ctx, studio, ui_state);
        }
        return;
    }
    if f4 {
        studio.execute_command_action(CommandAction::ToggleUiMode);
        return;
    }
    if f11 {
        studio.execute_command_action(CommandAction::ToggleFocusView);
        return;
    }
    if ctrl_f1 {
        if studio.scripts.surface == WorkspaceSurface::Script {
            studio.scripts.set_help_open(true);
            ctx.memory_mut(|m| m.request_focus(crate::script_ui::help_search_input_id()));
        } else {
            ui_state.focused_before_modal = ctx.memory(|m| m.focused());
            studio.open_modal(StudioModal::ControlsHelp);
        }
        return;
    }
    // In Play, F1 is the scene's game menu, as Esc or Start is in the exported game.
    if f1 && studio.pie.as_ref().is_some_and(|p| p.game_menu.is_some()) {
        studio.game_menu_key();
        return;
    }
    if f1 {
        if studio.scripts.surface == WorkspaceSurface::Script {
            crate::script_ui::toggle_help(ctx, studio, compact_width);
        } else {
            ui_state.focused_before_modal = ctx.memory(|m| m.focused());
            studio.open_modal(StudioModal::ControlsHelp);
        }
        return;
    }

    if studio.scripts.surface == WorkspaceSurface::Script {
        let wants_kb = ctx.egui_wants_keyboard_input();
        ctx.input(|i| {
            if i.modifiers.command && i.modifiers.alt && i.key_pressed(Key::S) {
                studio.execute_command_action(CommandAction::SaveAll);
            } else if i.modifiers.command && i.modifiers.shift && i.key_pressed(Key::S) {
                studio.execute_command_action(CommandAction::SaveSceneAsModal);
            } else if i.modifiers.command && i.key_pressed(Key::S) {
                studio.execute_command_action(CommandAction::SaveScene);
            } else if !wants_kb {
                if i.modifiers.command && i.modifiers.shift && i.key_pressed(Key::Z) {
                    let _ = studio.redo_script();
                } else if i.modifiers.command && !i.modifiers.shift && i.key_pressed(Key::Z) {
                    let _ = studio.undo_script();
                } else if i.modifiers.command && i.key_pressed(Key::Y) {
                    let _ = studio.redo_script();
                }
            }
        });
        return;
    }

    let map_canvas_focused =
        ctx.memory(|m| m.focused() == Some(Id::unique("patina_map_viewport_canvas")));
    let files_tree_focused =
        ctx.memory(|m| m.focused() == Some(Id::unique("patina_files_tree_keyboard_host")));
    let wants_text_kb = ctx.egui_wants_keyboard_input();

    let unrooted_clean = !studio.has_open_workspace() && !studio.has_any_unsaved_changes();
    let mut open_blank_project = false;
    ctx.input(|i| {
        if i.modifiers.command && i.modifiers.alt && i.key_pressed(Key::S) {
            studio.execute_command_action(CommandAction::SaveAll);
        } else if i.modifiers.command && i.modifiers.shift && i.key_pressed(Key::S) {
            studio.execute_command_action(CommandAction::SaveSceneAsModal);
        } else if i.modifiers.command && i.key_pressed(Key::S) {
            studio.execute_command_action(CommandAction::SaveScene);
        } else if i.modifiers.command && i.key_pressed(Key::O) {
            studio.execute_command_action(CommandAction::OpenSceneModal);
        } else if i.modifiers.command && i.key_pressed(Key::N) {
            if unrooted_clean {
                open_blank_project = true;
            } else {
                studio.execute_command_action(CommandAction::NewBlankScene);
            }
        } else if !(wants_text_kb && !map_canvas_focused) && !files_tree_focused {
            if i.modifiers.command && i.modifiers.shift && i.key_pressed(Key::Z) {
                studio.execute_command_action(CommandAction::Redo);
            } else if i.modifiers.command && i.key_pressed(Key::Z) {
                studio.execute_command_action(CommandAction::Undo);
            } else if i.modifiers.command && i.key_pressed(Key::Y) {
                studio.execute_command_action(CommandAction::Redo);
            } else if i.modifiers.alt && !i.modifiers.command {
                if i.key_pressed(Key::Num1) {
                    studio.execute_command_action(CommandAction::SelectLayerGround);
                } else if i.key_pressed(Key::Num2) {
                    studio.execute_command_action(CommandAction::SelectLayerDecor);
                } else if i.key_pressed(Key::Num3) {
                    studio.execute_command_action(CommandAction::SelectLayerCollision);
                } else if i.key_pressed(Key::S) {
                    studio.execute_command_action(CommandAction::ToggleSnapToGrid);
                }
            } else if studio.pie.is_none() && !i.modifiers.command && !i.modifiers.alt {
                if i.key_pressed(Key::V) {
                    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Select));
                } else if i.key_pressed(Key::W) {
                    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Move));
                } else if i.key_pressed(Key::R) {
                    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Rotate));
                } else if i.key_pressed(Key::T) {
                    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Scale));
                } else if i.key_pressed(Key::X) {
                    studio.execute_command_action(CommandAction::ToggleGizmoSpace);
                } else if i.key_pressed(Key::B) {
                    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Brush));
                } else if i.key_pressed(Key::E) {
                    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Eraser));
                } else if i.key_pressed(Key::G) {
                    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Fill));
                } else if i.key_pressed(Key::I) {
                    studio.execute_command_action(CommandAction::ToggleProjection);
                } else if i.key_pressed(Key::H) {
                    studio.execute_command_action(CommandAction::ToggleGrid);
                } else if i.key_pressed(Key::C) {
                    studio.execute_command_action(CommandAction::ToggleCollisionOverlay);
                } else if i.key_pressed(Key::Home) {
                    studio.execute_command_action(CommandAction::ResetCameraView);
                } else if map_canvas_focused
                    && (i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace))
                {
                    let _ = studio.delete_selected_entity();
                } else if map_canvas_focused
                    && !studio.view_3d_active()
                    && i.key_pressed(Key::ArrowLeft)
                {
                    studio.move_cursor_tile(IVec2::new(-1, 0));
                } else if map_canvas_focused
                    && !studio.view_3d_active()
                    && i.key_pressed(Key::ArrowRight)
                {
                    studio.move_cursor_tile(IVec2::new(1, 0));
                } else if map_canvas_focused
                    && !studio.view_3d_active()
                    && i.key_pressed(Key::ArrowUp)
                {
                    studio.move_cursor_tile(IVec2::new(0, -1));
                } else if map_canvas_focused
                    && !studio.view_3d_active()
                    && i.key_pressed(Key::ArrowDown)
                {
                    studio.move_cursor_tile(IVec2::new(0, 1));
                } else if map_canvas_focused
                    && !studio.view_3d_active()
                    && i.key_pressed(Key::Enter)
                {
                    let _ = studio.apply_keyboard_map_action();
                } else if !studio.view_3d_active() {
                    for (k, tid) in [
                        (Key::Num1, 1),
                        (Key::Num2, 2),
                        (Key::Num3, 3),
                        (Key::Num4, 4),
                        (Key::Num5, 5),
                        (Key::Num6, 6),
                        (Key::Num7, 7),
                        (Key::Num8, 8),
                    ] {
                        if i.key_pressed(k) {
                            studio.stamp_enabled = false;
                            studio.selected_tile_id = tid;
                            studio.execute_command_action(CommandAction::SelectTool(
                                StudioTool::Brush,
                            ));
                        }
                    }
                }
            }
        }
    });
    if open_blank_project {
        ui_state
            .new_project
            .begin_blank_from_welcome(studio.should_return_to_welcome());
    }
}

// ---------------- Row 1: Title & Menu Bar (`bg_app`) ----------------

fn draw_title_menu_bar(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
) {
    title_bar::draw(root_ui, studio, ui_state);
}

fn draw_app_menus(ui: &mut Ui, studio: &mut StudioState, ui_state: &mut StudioUiInteraction) {
    let p = palette_for(studio.theme);
    MenuBar::new().ui(ui, |ui| {
        ui.menu_button("File", |ui| {
            let cold_welcome = studio.should_return_to_welcome();
            let unrooted = !studio.has_open_workspace();
            let unrooted_clean = unrooted && !studio.has_any_unsaved_changes();
            let unrooted_dirty = unrooted && studio.has_any_unsaved_changes();
            if ui.button("New project…").clicked() {
                if unrooted_dirty {
                    studio.open_modal(StudioModal::UnsavedChangesPrompt {
                        pending: PendingDestructiveAction::NewProject {
                            template: None,
                            sample: None,
                        },
                    });
                } else {
                    if studio.modal.is_some() {
                        studio.dismiss_modal_for_picker();
                    }
                    ui_state.new_project.begin_from_welcome(true, cold_welcome);
                }
                ui.close();
            }
            if ui.button("Open project directory…").clicked() {
                if unrooted_dirty {
                    studio.open_modal(StudioModal::UnsavedChangesPrompt {
                        pending: PendingDestructiveAction::OpenProject { path: None },
                    });
                } else {
                    if studio.modal.is_some() {
                        studio.dismiss_modal_for_picker();
                    }
                    ui_state.new_project.begin_from_welcome(false, cold_welcome);
                }
                ui.close();
            }
            let no_game = studio.no_game_reason();
            if ui
                .add_enabled(!unrooted, egui::Button::new("Project upgrade…"))
                .clicked()
            {
                ui_state.project_upgrade.open(studio);
                ui.close();
            }
            if ui
                .add_enabled(!unrooted, egui::Button::new("2D materials…"))
                .clicked()
            {
                ui_state.materials.open = true;
                ui.close();
            }
            let mut export = ui.add_enabled(
                !unrooted && no_game.is_none(),
                egui::Button::new("Export game…"),
            );
            if let Some(reason) = no_game {
                export = export.on_disabled_hover_text(reason);
            }
            if export.clicked() {
                ui_state.export_panel.open();
                ui.close();
            }
            if ui
                .add_enabled(!unrooted, egui::Button::new("Import sprite…"))
                .clicked()
            {
                ui_state.sprite_import.open = true;
                ui.close();
            }
            if ui.button("Welcome / Start Screen...").clicked() {
                ui_state.new_project.close_without_reopen();
                ui_state.focused_before_modal = ui.ctx().memory(|m| m.focused());
                studio.open_modal(StudioModal::StartScreen);
                ui.close();
            }
            if ui.button("Open Sample Scene").clicked() {
                if cold_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    ui_state.new_project.begin_sample(
                        engine_scene::starter::maps::Sample::MeadowbrookSample,
                        None,
                        cold_welcome,
                    );
                } else {
                    studio.request_open_sample();
                }
                ui.close();
            }
            if ui.button("New from Template...  (Ctrl+N)").clicked() {
                if cold_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    ui_state.new_project.begin_blank_from_welcome(cold_welcome);
                } else {
                    studio.execute_command_action(CommandAction::NewBlankScene);
                }
                ui.close();
            }
            if ui
                .add_enabled(
                    !cold_welcome,
                    egui::Button::new("Open Scene File...  (Ctrl+O)"),
                )
                .clicked()
            {
                studio.execute_command_action(CommandAction::OpenSceneModal);
                ui.close();
            }
            if ui.button("Import LDtk Level...  (Ctrl+Shift+I)").clicked() {
                if cold_welcome || unrooted_clean {
                    studio.dismiss_modal_for_picker();
                    ui_state
                        .new_project
                        .begin_for_ldtk_from_welcome(cold_welcome);
                } else {
                    studio.execute_command_action(CommandAction::ImportLdtkModal);
                }
                ui.close();
            }
            ui.separator();
            if ui
                .add_enabled(
                    !cold_welcome,
                    egui::Button::new("Save Active Document  (Ctrl+S)"),
                )
                .clicked()
            {
                studio.execute_command_action(CommandAction::SaveScene);
                ui.close();
            }
            if ui
                .add_enabled(!cold_welcome, egui::Button::new("Save All  (Ctrl+Alt+S)"))
                .clicked()
            {
                studio.execute_command_action(CommandAction::SaveAll);
                ui.close();
            }
            if ui
                .add_enabled(
                    !cold_welcome,
                    egui::Button::new("Save Scene As...  (Ctrl+Shift+S)"),
                )
                .clicked()
            {
                studio.execute_command_action(CommandAction::SaveSceneAsModal);
                ui.close();
            }
            match studio.autosave_recovery() {
                Some(Ok(())) => {
                    ui.separator();
                    if ui
                        .button(RichText::new("Recover Crash Autosave").color(p.warning))
                        .clicked()
                    {
                        let _ = studio.request_recover_autosave();
                        ui.close();
                    }
                }
                // Not offered: recovering it would be refused. Why stays shown.
                Some(Err(why)) => {
                    ui.separator();
                    ui.add_enabled(false, egui::Button::new("Recover Crash Autosave"))
                        .on_disabled_hover_text(why);
                }
                None => {}
            }
        });

        ui.menu_button("Edit", |ui| {
            let cold_welcome = studio.should_return_to_welcome()
                || (ui_state.new_project.is_open() && !studio.has_open_workspace());
            let undo_lbl = format!("Undo ({})  (Ctrl+Z)", studio.document_history_counts().0);
            if ui
                .add_enabled(
                    !cold_welcome && studio.document_history_counts().0 > 0,
                    egui::Button::new(undo_lbl),
                )
                .clicked()
            {
                studio.execute_command_action(CommandAction::Undo);
                ui.close();
            }
            let redo_lbl = format!("Redo ({})  (Ctrl+Y)", studio.document_history_counts().1);
            if ui
                .add_enabled(
                    !cold_welcome && studio.document_history_counts().1 > 0,
                    egui::Button::new(redo_lbl),
                )
                .clicked()
            {
                studio.execute_command_action(CommandAction::Redo);
                ui.close();
            }
            ui.separator();
            if ui
                .add_enabled(
                    !cold_welcome && studio.selected_entity.is_some(),
                    egui::Button::new("Delete Selected Entity  (Delete)"),
                )
                .clicked()
            {
                let _ = studio.delete_selected_entity();
                ui.close();
            }
            ui.separator();
            if ui
                .add_enabled(
                    !cold_welcome,
                    egui::Button::new("Find Project File...  (Ctrl+Shift+F)"),
                )
                .clicked()
            {
                focus_files(ui.ctx(), studio, CommandAction::FindProjectFile);
                ui.close();
            }
            if ui
                .add_enabled(
                    !cold_welcome,
                    egui::Button::new("Command Palette...  (Ctrl+P)"),
                )
                .clicked()
            {
                set_command_palette(studio, true);
                ui.close();
            }
        });

        ui.menu_button("View", |ui| {
            let cold_welcome = studio.should_return_to_welcome()
                || (ui_state.new_project.is_open() && !studio.has_open_workspace());
            if ui
                .add_enabled(!cold_welcome, egui::Button::new("Comments (#DBG)"))
                .clicked()
                && crate::comments::open_dock(studio)
            {
                ui.close();
            }
            if ui
                .add_enabled(
                    !cold_welcome,
                    egui::Button::new("Project Files Explorer  (Ctrl+Shift+E)"),
                )
                .clicked()
            {
                focus_files(ui.ctx(), studio, CommandAction::ToggleProjectFiles);
                ui.close();
            }
            ui.separator();
            for (mode, label) in [
                (UiMode::Simple, "Simple Mode  (F4)"),
                (UiMode::Advanced, "Advanced Dock Mode  (F4)"),
            ] {
                let selected = studio.ui_mode == mode;
                if ui.selectable_label(selected, label).clicked() {
                    if !selected {
                        studio.execute_command_action(CommandAction::ToggleUiMode);
                    }
                    ui.close();
                }
            }
            ui.separator();
            let mut focus = studio.focus_map_view;
            if ui.checkbox(&mut focus, "Focus Map View  (F11)").changed() {
                studio.execute_command_action(CommandAction::ToggleFocusView);
                ui.close();
            }
            let space = document_space(&studio.doc);
            if space == Space::TwoD {
                let mut view_3d = studio.view_3d_active();
                if ui.checkbox(&mut view_3d, "3D Gizmo Viewport").changed() {
                    studio.execute_command_action(CommandAction::ToggleView3d);
                    ui.close();
                }
            }
            if ui
                .add_enabled(!cold_welcome, egui::Button::new("3D Renderer…"))
                .clicked()
            {
                ui_state.renderer3d_ui.open = !ui_state.renderer3d_ui.open;
                ui.close();
            }
            let frame_label = match studio.gizmo_space {
                engine_scene::viewport::studio::GizmoSpace::Local => {
                    "Switch 3D Gizmo Frame to World  (X)"
                }
                engine_scene::viewport::studio::GizmoSpace::World => {
                    "Switch 3D Gizmo Frame to Local  (X)"
                }
            };
            if ui.button(frame_label).clicked() {
                studio.execute_command_action(CommandAction::ToggleGizmoSpace);
                ui.close();
            }
            // These draw over the 2D view only.
            if space == Space::TwoD {
                let current = studio.controls();
                let mut toggle = |label: &str, mut enabled: bool| {
                    ui.checkbox(&mut enabled, label)
                        .changed()
                        .then_some(enabled)
                };
                let gizmos = engine_scene::viewport::studio::StudioPatch {
                    lighting_gizmos: toggle("Lighting gizmos", current.lighting_gizmos),
                    physics_gizmos: toggle("Physics gizmos", current.physics_gizmos),
                    rig_gizmos: toggle("Rig gizmos", current.rig_gizmos),
                    spline_gizmos: toggle("Spline gizmos", current.spline_gizmos),
                    ..Default::default()
                };
                if !gizmos.is_empty() {
                    studio.set_workspace(gizmos);
                }
            }
            for (label, mut visible, action) in [
                (
                    if space == Space::ThreeD {
                        "Ground Grid  (H)"
                    } else {
                        "Tile Grid  (H)"
                    },
                    studio.camera().show_grid,
                    CommandAction::ToggleGrid,
                ),
                (
                    "Collision Overlay  (C)",
                    studio.camera().show_collision,
                    CommandAction::ToggleCollisionOverlay,
                ),
                (
                    "Entity bounds",
                    studio.camera().show_bounds,
                    CommandAction::ToggleBounds,
                ),
                (
                    "320×180 Game Camera Frame",
                    studio.camera().show_camera_frame,
                    CommandAction::ToggleCameraFrame,
                ),
            ] {
                if action.needs_2d_map() && space == Space::ThreeD {
                    continue;
                }
                if ui.checkbox(&mut visible, label).changed() {
                    studio.execute_command_action(action);
                }
            }
            ui.separator();
            let theme_label = match studio.theme {
                StudioTheme::PatinaDark => "Switch to Patina Light Theme",
                StudioTheme::PatinaLight => "Switch to Patina Dark Theme",
            };
            if ui.button(theme_label).clicked() {
                studio.execute_command_action(CommandAction::ToggleTheme);
                ui.close();
            }
        });

        ui.menu_button("Map", |ui| {
            let cold_welcome = studio.should_return_to_welcome()
                || (ui_state.new_project.is_open() && !studio.has_open_workspace());
            ui.add_enabled_ui(!cold_welcome, |ui| {
                if ui.button("Fit Map in Viewport  (Home)").clicked() {
                    studio.execute_command_action(CommandAction::ResetCameraView);
                    ui.close();
                }
                ui.separator();
                let space = document_space(&studio.doc);
                if space == Space::TwoD {
                    draw_game_projection_menu(ui, studio);
                    ui.separator();
                }
                draw_projection_menu(ui, studio);
                if space == Space::ThreeD {
                    return;
                }
                ui.separator();
                if ui.button("Edit Ground Layer  (Alt+1)").clicked() {
                    studio.execute_command_action(CommandAction::SelectLayerGround);
                    ui.close();
                }
                if ui.button("Edit Decor Layer  (Alt+2)").clicked() {
                    studio.execute_command_action(CommandAction::SelectLayerDecor);
                    ui.close();
                }
                if ui.button("Edit Collision Layer  (Alt+3)").clicked() {
                    studio.execute_command_action(CommandAction::SelectLayerCollision);
                    ui.close();
                }
            });
        });

        ui.menu_button("Help", |ui| {
            if ui.button("Inspect local crash replay…").clicked() {
                ui_state.crash_inspector.open = true;
                ui.close();
            }
            if ui.button("Controls & Quick Tour  (F1)").clicked() {
                ui_state.new_project.close_without_reopen();
                if studio.should_return_to_welcome() {
                    ui_state.return_to_start_screen = true;
                }
                ui_state.focused_before_modal = ui.ctx().memory(|m| m.focused());
                studio.open_modal(StudioModal::ControlsHelp);
                ui.close();
            }
            let open = studio.workspace.first_steps;
            if ui
                .button(if open {
                    "Close first steps checklist"
                } else {
                    "First steps checklist"
                })
                .clicked()
            {
                studio.set_workspace(engine_scene::viewport::studio::StudioPatch {
                    first_steps: Some(!open),
                    ..Default::default()
                });
                ui.close();
            }
            if ui.button("Welcome / Start Screen").clicked() {
                ui_state.new_project.close_without_reopen();
                ui_state.focused_before_modal = ui.ctx().memory(|m| m.focused());
                studio.open_modal(StudioModal::StartScreen);
                ui.close();
            }
        });
    });
}

// ---------------- Row 2: Document Header (`#185` / `T-25`) ----------------

fn draw_tiles_tab_content(
    ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    atlas: egui::TextureId,
    compact: bool,
) {
    let p = palette_for(studio.theme);
    ui.horizontal(|ui| {
        ui.label(semibold("Tile palette", 15.).color(p.text_primary));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(format!("{} px", studio.doc.tile_size))
                    .size(12.5)
                    .color(p.text_secondary),
            );
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().button_padding = vec2(5., 3.);
        ui.spacing_mut().item_spacing.x = 3.;
        for category in ["All", "Ground", "Decor", "Collision"] {
            if ui
                .selectable_label(
                    ui_state.tile_category_filter == category,
                    RichText::new(category).size(12.5),
                )
                .clicked()
            {
                category.clone_into(&mut ui_state.tile_category_filter);
            }
        }
    });
    let width = (ui.available_width() - 6.) * 0.5;
    let tiles: Vec<_> = STUDIO_TILE_PALETTE
        .iter()
        .filter(|tile| {
            ui_state.tile_category_filter == "All"
                || tile.layer_hint == ui_state.tile_category_filter
        })
        .collect();
    for pair in tiles.chunks(2) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.;
            for tile in pair {
                let active = tile.id == studio.selected_tile_id && !studio.stamp_enabled;
                let height = if compact { 34. } else { 43. };
                let (rect, response) = ui.allocate_exact_size(vec2(width, height), Sense::click());
                response.widget_info(|| {
                    WidgetInfo::selected(
                        Role::RadioButton,
                        true,
                        active,
                        format!("Terrain: {}", tile.name),
                    )
                });
                let ink = if active {
                    p.accent_text
                } else {
                    p.text_primary
                };
                ui.painter().rect_filled(
                    rect,
                    4.,
                    if active {
                        p.bg_selected
                    } else if response.hovered() {
                        p.bg_hover
                    } else {
                        p.bg_sunken
                    },
                );
                let h = height - 8.;
                let thumb = Rect::from_min_size(rect.min + vec2(4., 4.), vec2(h, h));
                paint_atlas_in_rect(ui, thumb, atlas, atlas_uvs::palette_tile(tile.id));
                let title = if compact {
                    match tile.id {
                        1 => "Grass",
                        2 => "Tall grass",
                        3 => "Path",
                        4 => "Sand",
                        5 => "Water",
                        6 => "Flowers",
                        7 => "Timber",
                        8 => "Collision",
                        _ => tile.name,
                    }
                } else {
                    tile.name
                };
                let caption = Rect::from_min_max(
                    thumb.right_top() + vec2(7., 0.),
                    rect.right_bottom() - vec2(3., 4.),
                );
                ui.painter()
                    .with_clip_rect(caption.intersect(ui.clip_rect()))
                    .text(
                        caption.left_center(),
                        egui::Align2::LEFT_CENTER,
                        title,
                        egui::FontId::proportional(13.),
                        ink,
                    );
                if active {
                    ui.painter().rect_stroke(
                        rect,
                        4.,
                        Stroke::new(1.4, p.accent),
                        StrokeKind::Inside,
                    );
                }
                paint_focus_ring(ui, &response, studio.theme);
                if response
                    .on_hover_text(format!(
                        "{}  ·  {}  ·  press {}",
                        tile.name, tile.layer_hint, tile.shortcut_digit
                    ))
                    .clicked()
                {
                    select_palette_tile(studio, tile.id);
                }
            }
        });
    }
    let variants = match studio.selected_tile_id {
        2 => Some("Tall grass edges"),
        3 => Some("Dirt path edges"),
        _ => None,
    };
    if let Some(name) = variants {
        let reveal = ui_state.variants_expanded_compact;
        ui.horizontal(|ui| {
            let (area, _) = ui.allocate_exact_size(vec2(15., 15.), Sense::hover());
            icons::draw(ui.painter(), area, icons::Glyph::Chevron, p.text_secondary);
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(format!("{name}  ·  16"))
                            .size(13.)
                            .color(p.text_secondary),
                    )
                    .frame(false),
                )
                .on_hover_text("Studio picks the matching edge automatically")
                .clicked()
            {
                ui_state.variants_expanded_compact = !reveal;
            }
        });
        if ui_state.variants_expanded_compact {
            draw_variant_and_extra_swatches(ui, studio, atlas);
        }
    }
    ui.separator();
    ui.label(semibold("Brush size", 14.).color(p.text_primary));
    draw_footprint_selector(ui, studio);
}

fn draw_variant_and_extra_swatches(
    ui: &mut Ui,
    studio: &mut StudioState,
    atlas_tex_id: egui::TextureId,
) {
    let p = palette_for(studio.theme);
    let order = [6usize, 9, 3, 11, 1, 7, 10, 2, 5, 4, 14, 15, 8, 0, 13, 12];
    let side = ((ui.available_width() - 28.) / 8.).clamp(16., 28.);
    egui::Grid::new("wang_16_variants_grid")
        .num_columns(8)
        .spacing([4.0, 4.0])
        .show(ui, |ui| {
            for (pos, &v_idx) in order.iter().enumerate() {
                let uv = if studio.selected_tile_id == 2 {
                    atlas_uvs::tall_variant(v_idx)
                } else {
                    atlas_uvs::path_variant(v_idx)
                };
                let (r_box, _) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
                let resp = ui.interact(r_box, Id::unique(("wang_var", pos)), Sense::click());
                resp.widget_info(|| {
                    WidgetInfo::labeled(Role::Button, true, format!("Tile variant {}", v_idx + 1))
                });
                paint_atlas_in_rect(ui, r_box, atlas_tex_id, uv);
                ui.painter().rect_stroke(
                    r_box,
                    CornerRadius::same(3),
                    Stroke::new(1.0, p.border_default),
                    StrokeKind::Inside,
                );
                if resp.clicked() {
                    if studio.selected_tile_id != 2 {
                        studio.stamp_enabled = false;
                        studio.selected_tile_id = 3;
                    }
                    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Brush));
                }
                if pos % 8 == 7 {
                    ui.end_row();
                }
            }
        });
}

fn select_palette_tile(studio: &mut StudioState, tile_id: i32) {
    studio.stamp_enabled = false;
    studio.selected_tile_id = tile_id;
    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Brush));
    if let Some(entry) = STUDIO_TILE_PALETTE.iter().find(|e| e.id == tile_id) {
        if tile_id == 8 {
            studio.active_layer = "Collision".to_owned();
        } else if tile_id == 2 || tile_id == 6 {
            studio.active_layer = "Decor".to_owned();
        } else if studio.active_layer == "Collision" {
            studio.active_layer = entry.layer_hint.to_owned();
        }
    }
}

fn draw_footprint_selector(ui: &mut Ui, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    Frame::NONE
        .fill(p.bg_sunken)
        .corner_radius(CornerRadius::same(7))
        .stroke(Stroke::new(1.0, p.border_default))
        .inner_margin(Margin::same(3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let w = ((ui.available_width() - 12.0) / 3.0).clamp(48.0, 92.0);
                for (fp, lbl) in [(1u8, "1 × 1"), (2, "2 × 2"), (3, "3 × 3")] {
                    let active = studio.brush_footprint == fp;
                    let btn = egui::Button::new(RichText::new(lbl).size(13.0).color(if active {
                        p.text_primary
                    } else {
                        p.text_secondary
                    }))
                    .fill(if active {
                        p.bg_raised
                    } else {
                        Color32::TRANSPARENT
                    })
                    .stroke(if active {
                        Stroke::new(1.0, p.border_control)
                    } else {
                        Stroke::NONE
                    })
                    .min_size(vec2(w, 26.0));
                    let r = ui.add(btn);
                    r.widget_info(|| {
                        WidgetInfo::selected(
                            Role::RadioButton,
                            true,
                            active,
                            format!("Brush footprint {lbl}"),
                        )
                    });
                    paint_focus_ring(ui, &r, studio.theme);
                    if r.clicked() {
                        studio.stamp_enabled = false;
                        studio.brush_footprint = fp;
                        studio.execute_command_action(CommandAction::SelectTool(StudioTool::Brush));
                    }
                }
            });
        });
    egui::CollapsingHeader::new("Tile stamp")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("Mark stamp corner")
                    .on_hover_text("Use the map cursor as the first corner of a tile rectangle")
                    .clicked()
                {
                    studio.stamp_corner = Some(studio.cursor_tile);
                }
                if ui
                    .add_enabled(
                        studio.stamp_corner.is_some(),
                        egui::Button::new("Copy to cursor"),
                    )
                    .clicked()
                    && let Some(from) = studio.stamp_corner.take()
                {
                    studio.last_error_banner = studio
                        .copy_tile_stamp(from, studio.cursor_tile)
                        .err()
                        .map(|e| e.to_string());
                }
                if let Some(stamp) = &studio.tile_stamp {
                    ui.checkbox(
                        &mut studio.stamp_enabled,
                        format!("Stamp {} × {}", stamp.size.x, stamp.size.y),
                    );
                }
            });
        });
}

// ---------------- Contextual Layers Panel (`Decor`, `Ground`, `Collision`) ----------------

fn layer_visual(name: &str) -> (Color32, bool) {
    match name {
        "Decor" => (Color32::from_rgb(218, 138, 82), false),
        "Collision" => (Color32::from_rgb(108, 127, 147), true),
        _ => (Color32::from_rgb(122, 199, 79), false),
    }
}

fn draw_contextual_layers_panel(ui: &mut Ui, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Layers")
                .strong()
                .size(15.0)
                .color(p.text_primary),
        );
    });
    ui.add_space(3.0);

    let mut ordered_layers: Vec<String> = studio
        .doc
        .tile_layers
        .iter()
        .rev()
        .map(|l| l.name.clone())
        .collect();
    if ordered_layers.len() == 3
        && ordered_layers.contains(&"Decor".to_owned())
        && ordered_layers.contains(&"Ground".to_owned())
        && ordered_layers.contains(&"Collision".to_owned())
    {
        ordered_layers = vec![
            "Decor".to_owned(),
            "Ground".to_owned(),
            "Collision".to_owned(),
        ];
    }

    let flags = studio.layer_flags();
    for layer_name_str in &ordered_layers {
        let layer_name = layer_name_str.as_str();
        // The index every tile edit on this name resolves to; `None` past the cap, where the
        // row has no eye or lock.
        let index = engine_scene::viewport::layers::layer_index(&studio.doc, layer_name)
            .filter(|&i| i < engine_scene::viewport::MAX_VIEW_LAYERS);
        let is_editing = studio.active_layer == layer_name;
        let is_collision = layer_name == engine_scene::viewport::layers::COLLISION_LAYER;
        let is_visible = if is_collision {
            studio.camera().show_collision
        } else {
            !index.is_some_and(|i| flags.hidden.contains(i))
        };
        let is_locked = index.is_some_and(|i| flags.locked.contains(i));

        let row_fill = if is_editing {
            p.bg_selected
        } else {
            Color32::TRANSPARENT
        };
        let row_stroke = if is_editing {
            Stroke::new(1.0, p.accent)
        } else {
            Stroke::new(1.0, Color32::TRANSPARENT)
        };

        Frame::NONE
            .fill(row_fill)
            .corner_radius(CornerRadius::same(7))
            .stroke(row_stroke)
            .inner_margin(Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (swatch_col, hatched) = layer_visual(layer_name);
                    let (sw_rect, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
                    ui.painter()
                        .rect_filled(sw_rect, CornerRadius::same(3), swatch_col);
                    if hatched {
                        ui.painter().line_segment(
                            [sw_rect.left_bottom(), sw_rect.right_top()],
                            Stroke::new(1.5, p.bg_panel),
                        );
                    }

                    let sel_resp = ui.add(
                        egui::Button::new(RichText::new(layer_name).size(14.0).strong().color(
                            if is_visible {
                                p.text_primary
                            } else {
                                p.text_tertiary
                            },
                        ))
                        .frame(false),
                    );
                    sel_resp.widget_info(|| {
                        WidgetInfo::selected(
                            Role::RadioButton,
                            true,
                            is_editing,
                            format!("Select {layer_name} layer for editing"),
                        )
                    });
                    if sel_resp.clicked() {
                        studio.active_layer = layer_name.to_owned();
                    }

                    if is_editing {
                        Frame::NONE
                            .fill(Color32::from_black_alpha(45))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(6, 1))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("Editing")
                                        .size(11.5)
                                        .strong()
                                        .color(p.accent_text),
                                );
                            });
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        // Lock / Unlock icon button
                        let (lk_rect, _) = ui.allocate_exact_size(vec2(24.0, 24.0), Sense::hover());
                        let lk_resp = ui.interact(
                            lk_rect,
                            Id::unique(("layer_lock_btn", layer_name)),
                            if index.is_some() {
                                Sense::click()
                            } else {
                                Sense::hover()
                            },
                        );
                        lk_resp.widget_info(|| {
                            WidgetInfo::selected(
                                Role::CheckBox,
                                index.is_some(),
                                is_locked,
                                format!("Lock {layer_name} layer"),
                            )
                        });
                        paint_lock_icon(
                            ui.painter(),
                            lk_rect.center(),
                            is_locked,
                            if is_locked {
                                p.warning
                            } else {
                                p.text_tertiary
                            },
                        );
                        paint_focus_ring(ui, &lk_resp, studio.theme);
                        if let Some(i) = index {
                            if lk_resp
                                .on_hover_text(if is_locked {
                                    format!("Unlock {layer_name} layer")
                                } else {
                                    format!("Lock {layer_name} layer against edits")
                                })
                                .clicked()
                            {
                                studio.set_layer_locked(i, !is_locked);
                            }
                        } else {
                            lk_resp.on_hover_text(crate::state::LAYERS_PAST_CAP);
                        }

                        // Eye / Eye-Off visibility icon button
                        let (ey_rect, _) = ui.allocate_exact_size(vec2(24.0, 24.0), Sense::hover());
                        // The Collision overlay's eye is `collision`, at any index.
                        let has_eye = is_collision || index.is_some();
                        let ey_resp = ui.interact(
                            ey_rect,
                            Id::unique(("layer_vis_btn", layer_name)),
                            if has_eye {
                                Sense::click()
                            } else {
                                Sense::hover()
                            },
                        );
                        ey_resp.widget_info(|| {
                            WidgetInfo::selected(
                                Role::CheckBox,
                                has_eye,
                                is_visible,
                                format!("Show {layer_name} layer"),
                            )
                        });
                        paint_eye_icon(
                            ui.painter(),
                            ey_rect.center(),
                            is_visible,
                            if is_visible {
                                p.text_secondary
                            } else {
                                p.text_disabled
                            },
                        );
                        paint_focus_ring(ui, &ey_resp, studio.theme);
                        if !has_eye {
                            ey_resp.on_hover_text(crate::state::LAYERS_PAST_CAP);
                        } else if ey_resp
                            .on_hover_text(if is_visible {
                                format!("Hide {layer_name} layer")
                            } else {
                                format!("Show {layer_name} layer")
                            })
                            .clicked()
                        {
                            if is_collision {
                                studio
                                    .execute_command_action(CommandAction::ToggleCollisionOverlay);
                            } else if let Some(i) = index {
                                // Shown means not hidden.
                                studio.set_layer_hidden(i, is_visible);
                            }
                        }
                    });
                });
            });
    }
    if let Some(ids) = engine_scene::terrain::palette(&studio.doc, &studio.active_layer) {
        ui.label("Terrain brush");
        for (id, name) in ids {
            if ui
                .selectable_label(studio.selected_tile_id == i32::from(id), name)
                .clicked()
            {
                studio.selected_tile_id = i32::from(id);
                studio.execute_command_action(CommandAction::SelectTool(StudioTool::Brush));
            }
        }
    } else if let Some(layer) = studio.doc.layer(&studio.active_layer)
        && layer.kind != engine_scene::SceneLayerKind::IntGrid
    {
        let previous = layer.tileset_rel_path.clone().unwrap_or_default();
        let id = ui
            .scope_id()
            .with(("layer_tileset", &studio.scene_path, &studio.active_layer));
        let mut path = ui
            .ctx()
            .data_mut(|d| d.remove_temp::<String>(id))
            .unwrap_or_else(|| previous.clone());
        ui.label("Tileset PNG");
        let entry = ui.add(
            egui::TextEdit::singleline(&mut path)
                .id(id.with("entry"))
                .hint_text("../tiles/terrain.png"),
        );
        if entry.has_focus() {
            ui.ctx().data_mut(|d| d.insert_temp(id, path.clone()));
        }
        if entry.lost_focus()
            && path != previous
            && let Err(error) = studio.set_layer_tileset(&path)
        {
            studio.last_error_banner = Some(error.to_string());
        }
        if !previous.is_empty() {
            ui.horizontal(|ui| {
                ui.label("Atlas tile (1-based)");
                ui.add(egui::DragValue::new(&mut studio.selected_tile_id).range(1..=i32::MAX));
            });
        }
    }
}

// ---------------- Advanced Mode (Docked Studio Layout) ----------------

fn draw_tile_palette_horizontal(
    ui: &mut Ui,
    studio: &mut StudioState,
    atlas_tex_id: egui::TextureId,
) {
    let p = palette_for(studio.theme);
    ui.horizontal_wrapped(|ui| {
        for entry in STUDIO_TILE_PALETTE {
            let selected = studio.selected_tile_id == entry.id;
            Frame::group(ui.style())
                .stroke(if selected {
                    Stroke::new(2.0, p.accent)
                } else {
                    Stroke::new(1.0, p.border_default)
                })
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        draw_atlas_thumb(
                            ui,
                            atlas_tex_id,
                            atlas_uvs::palette_tile(entry.id),
                            vec2(24.0, 24.0),
                        );
                        if ui
                            .selectable_label(
                                selected,
                                format!("[{}] {}", entry.shortcut_digit, entry.name),
                            )
                            .clicked()
                        {
                            select_palette_tile(studio, entry.id);
                        }
                    });
                });
        }
    });
}

// ---------------- Place Tab: Prefab Browser + Hierarchy ----------------

fn prefab_thumb_uv(prefab_id: &str) -> AtlasUv {
    match prefab_id {
        "player.spawn" => atlas_uvs::PLAYER_SOUTH,
        "npc.ranger" | "npc.villager" => atlas_uvs::NPC_GUIDE,
        "prop.cottage" => atlas_uvs::COTTAGE,
        "prop.oak_tree" => atlas_uvs::OAK_TREE,
        "prop.signpost" => atlas_uvs::SIGNPOST,
        "trigger.portal" => atlas_uvs::PORTAL_PAD,
        _ => atlas_uvs::WAYSTONE,
    }
}

fn draw_prefab_browser(
    ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    atlas_tex_id: egui::TextureId,
) {
    let p = palette_for(studio.theme);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Place objects")
                .strong()
                .size(15.0)
                .color(p.text_primary),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt("prefab_cat_filter")
                .selected_text(studio.place_category_filter.clone())
                .width(102.0)
                .show_ui(ui, |ui| {
                    for cat in [
                        "All",
                        "Characters",
                        "Gameplay",
                        "Scenery",
                        "Props",
                        "Triggers",
                    ] {
                        ui.selectable_value(&mut studio.place_category_filter, cat.to_owned(), cat);
                    }
                });
        });
    });
    let space = document_space(&studio.doc);
    ui.label(
        RichText::new(if space == Space::ThreeD {
            "Drag onto the ground, or click '+ Place':"
        } else {
            "Drag onto map, Shift+Click a cell, or click '+ Place':"
        })
        .size(12.5)
        .color(p.text_secondary),
    );
    ui.add_space(4.0);

    let prefabs = studio.place_listed_prefabs();

    for (pid, dname, cat) in prefabs {
        let is_sel = studio.selected_prefab_id == pid;
        Frame::NONE
            .fill(if is_sel { p.bg_selected } else { p.bg_raised })
            .corner_radius(CornerRadius::same(7))
            .stroke(if is_sel {
                Stroke::new(1.5, p.accent)
            } else {
                Stroke::new(1.0, p.border_default)
            })
            .inner_margin(Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if space == Space::TwoD {
                        let (well, _) = ui.allocate_exact_size(vec2(32.0, 32.0), Sense::hover());
                        ui.painter().rect_filled(
                            well,
                            CornerRadius::same(5),
                            Color32::from_rgb(158, 212, 102),
                        );
                        let thumb = prefab_thumb_uv(&pid);
                        paint_atlas_in_rect(ui, well.shrink(2.0), atlas_tex_id, thumb);
                    }

                    let resp = ui.add(
                        egui::Label::new(
                            RichText::new(format!("{dname}  ·  {cat}"))
                                .size(13.5)
                                .strong()
                                .color(p.text_primary),
                        )
                        .sense(Sense::click_and_drag()),
                    );
                    resp.widget_info(|| {
                        WidgetInfo::selected(
                            Role::Button,
                            true,
                            is_sel,
                            format!("Prefab {dname} ({cat})"),
                        )
                    });
                    if resp.clicked() {
                        studio.selected_prefab_id = pid.clone();
                    }
                    if resp.drag_started() {
                        studio.selected_prefab_id = pid.clone();
                        ui_state.dragging_prefab = Some(pid.clone());
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let place_btn = ui.small_button("+ Place");
                        place_btn.widget_info(|| {
                            WidgetInfo::labeled(Role::Button, true, format!("Place {dname} on map"))
                        });
                        paint_focus_ring(ui, &place_btn, studio.theme);
                        if place_btn
                            .on_hover_text(if space == Space::ThreeD {
                                "Place one where the view looks at the ground"
                            } else {
                                "Place an instance at the current cell cursor / center"
                            })
                            .clicked()
                        {
                            studio.selected_prefab_id = pid.clone();
                            let placed = if space == Space::ThreeD {
                                studio.place_prefab_in_view(&pid)
                            } else {
                                studio.place_prefab_at(&pid, studio.camera_center())
                            };
                            match placed {
                                Ok(new_id) => {
                                    studio.selected_entity = Some(new_id);
                                    studio.execute_command_action(CommandAction::SelectTool(
                                        StudioTool::Move,
                                    ));
                                }
                                Err(error) => {
                                    studio.last_error_banner = Some(error.to_string());
                                }
                            }
                        }
                    });
                });
            });
    }
}

fn entity_short_name(resolved: &std::collections::BTreeMap<String, Value>) -> String {
    resolved
        .get("sample.npc")
        .and_then(|v| v.get("display_name"))
        .and_then(Value::as_str)
        .or_else(|| {
            resolved
                .get("engine.name")
                .and_then(|v| v.get("value"))
                .and_then(Value::as_str)
        })
        .unwrap_or("Entity")
        .to_owned()
}

fn draw_entity_hierarchy(ui: &mut Ui, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    ui.label(
        RichText::new(format!("Scene instances ({})", studio.doc.entities.len()))
            .strong()
            .size(14.5)
            .color(p.text_primary),
    );

    let space = document_space(&studio.doc);
    if space == Space::ThreeD && studio.pie.is_none() {
        draw_add_object_3d(ui, studio);
    }

    let rows: Vec<(SceneEntityId, String, String, Vec2)> = studio
        .doc
        .entities
        .iter()
        .map(|(&id, rec)| {
            let resolved = rec
                .resolve_components_in(space, &studio.registry, &studio.prefabs)
                .unwrap_or_default();
            let label = entity_short_name(&resolved);
            let kind = rec.prefab.clone().unwrap_or_else(|| "custom".to_owned());
            let xy = extract_xy(&resolved);
            (id, label, kind, xy)
        })
        .collect();

    let selected_ids = studio.selected_entities();
    for (id, label, kind, xy) in rows {
        let selected = selected_ids.contains(&id);
        let row_resp = ui.selectable_label(selected, format!("#{}  {}  ({})", id.0, label, kind));
        if row_resp.clicked() {
            studio.select_entity(Some(id), ui.input(|i| i.modifiers.command));
        }
        if row_resp.double_clicked() {
            studio.select_entity(Some(id), false);
            frame_entity(studio, xy);
        }
    }
}

/// Brings the selected entity, at `xy` of a 2D map, into view.
pub(crate) fn frame_entity(studio: &mut StudioState, xy: Vec2) {
    if document_space(&studio.doc) == Space::ThreeD {
        crate::gizmo3d_ui::frame_selection_3d(studio);
    } else {
        studio.focus_camera(xy);
    }
}

/// Adds an object to a 3D map, which has no tiles or starter pack to begin from.
fn draw_add_object_3d(ui: &mut Ui, studio: &mut StudioState) {
    use engine_scene::scene3d::{CAMERA, LIGHT, MESH};
    let menu = ui.menu_button("+ Add object", |ui| {
        // At heights that leave a box standing on the ground, and the others clear of it.
        for (label, component, height) in [
            ("Box", Some(MESH), 0.5),
            ("Light", Some(LIGHT), 4.0),
            ("Camera", Some(CAMERA), 1.5),
            ("Empty object", None, 0.0),
        ] {
            if ui.button(label).clicked() {
                if let Err(error) = studio.add_object_3d(label, component, height) {
                    studio.last_error_banner = Some(error.to_string());
                }
                ui.close();
            }
        }
    });
    menu.response
        .on_hover_text("Add it in the middle of the 3D view");
}

/// Adds any component a 3D map can use to `entity`, with its default values.
fn draw_add_component_3d(
    ui: &mut Ui,
    studio: &mut StudioState,
    entity: SceneEntityId,
    resolved: &std::collections::BTreeMap<String, Value>,
) {
    ui.menu_button("Add component", |ui| {
        let mut chosen = None;
        for desc in studio.registry.iter() {
            if resolved.contains_key(desc.stable_id) || desc.check_add(Space::ThreeD).is_err() {
                continue;
            }
            // Setting one field to its default adds the component, as over MCP. A creation-only
            // field cannot be set on an object that exists.
            let Some(field) = desc
                .fields_in(Space::ThreeD)
                .find(|f| desc.creation_only(Space::ThreeD, f.name, None).is_none())
            else {
                continue;
            };
            if ui.button(desc.display_name).clicked() {
                let value = desc.default_for(Space::ThreeD)[field.name].clone();
                chosen = Some((desc.stable_id, field.name, value));
                ui.close();
            }
        }
        if let Some((component, field, value)) = chosen {
            studio.last_error_banner = studio
                .set_entity_property(entity, component, field, value, None)
                .err()
                .map(|error| error.to_string());
        }
    });
}

// ---------------- Dynamic ComponentRegistry + FieldSpec Inspector (`T-25` Card Style) ----------------

fn add_lighting_component(
    studio: &mut StudioState,
    entity: SceneEntityId,
    component: &str,
    field: &str,
    value: Value,
) {
    if let Err(error) = studio.set_entity_property(entity, component, field, value, None) {
        studio.last_error_banner = Some(error.to_string());
        return;
    }
    // The scene edit and the optional reveal belong to their own histories.
    if !studio.controls().lighting_gizmos {
        studio.set_workspace(engine_scene::viewport::studio::StudioPatch {
            lighting_gizmos: Some(true),
            ..Default::default()
        });
    }
}

fn draw_inspector_panel(
    ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    atlas_tex_id: egui::TextureId,
) {
    let p = palette_for(studio.theme);

    if let Some(err) = studio.last_error_banner.clone() {
        Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(120, 28, 28, 95))
            .corner_radius(CornerRadius::same(7))
            .stroke(Stroke::new(1.5, p.error))
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(p.error, format!("Error: {err}"));
                    if ui.small_button("Dismiss").clicked() {
                        studio.last_error_banner = None;
                    }
                });
            });
        ui.add_space(6.0);
    }

    let Some(entity_id) = studio.selected_entity else {
        ui.add_space(8.0);
        ui.label(RichText::new("No object selected").strong().size(15.0));
        ui.label(
            RichText::new(
                "Click a character, cottage, tree, or signpost in the Viewport (Select [V] or Move [W]) to inspect its properties.",
            )
            .size(13.0)
            .color(p.text_secondary),
        );
        if studio.pie.is_none() {
            let spec = &engine_scene::metadata::SCENE_ID;
            let current = studio
                .doc
                .properties
                .get(spec.name)
                .and_then(Value::as_str)
                .unwrap_or_default();
            let id = ui.make_persistent_id(("scene_property", &studio.scene_path, spec.name));
            let mut draft = ui
                .ctx()
                .data(|d| d.get_temp::<String>(id))
                .unwrap_or_else(|| current.to_owned());
            let label = ui.label(spec.label).on_hover_text(spec.tooltip);
            let edit = ui.add(
                egui::TextEdit::singleline(&mut draft)
                    .id(id)
                    .hint_text("Use the logical scene path"),
            );
            let edit = edit.labelled_by(label.id);
            if edit.has_focus() {
                ui.ctx().data_mut(|d| d.insert_temp(id, draft));
            } else if edit.lost_focus() {
                ui.ctx().data_mut(|d| d.remove::<String>(id));
                if draft != current {
                    let value = (!draft.is_empty()).then_some(Value::String(draft));
                    if let Err(error) = studio.set_scene_property(spec.name, value) {
                        studio.last_error_banner = Some(error.to_string());
                    }
                }
            }
        }
        if studio.pie.is_none() {
            use engine_scene::metadata::{PROPERTIES, SCENE_ID};
            let space = document_space(&studio.doc);
            if space == Space::TwoD {
                // The preview belongs to the tab, even without a saved network preset.
                ui.collapsing("Play x2 · movement sandbox", |ui| {
                    net_panel::draw_pair(ui, studio)
                });
            }
            for field in PROPERTIES
                .fields_in(space)
                .filter(|f| f.name != SCENE_ID.name)
            {
                let field = &field;
                ui.separator();
                if let engine_scene::registry::EditPolicy::CreationOnly(detail) = field.edit {
                    let stored = studio.doc.properties.get(field.name).cloned();
                    let value = stored.unwrap_or_else(|| (field.default_value)());
                    ui.horizontal(|ui| {
                        ui.label(field.label).on_hover_text(field.tooltip);
                        ui.label(
                            value
                                .as_str()
                                .map_or_else(|| value.to_string(), str::to_uppercase),
                        );
                        draw_creation_only_note(ui, field.label, detail, p.text_secondary);
                    });
                    continue;
                }
                let Some(current) = studio.doc.properties.get(field.name).cloned() else {
                    if ui
                        .button(format!("Add {}", field.label))
                        .on_hover_text(field.tooltip)
                        .clicked()
                    {
                        studio.last_error_banner = studio
                            .set_scene_property(field.name, Some((field.default_value)()))
                            .err()
                            .map(|e| e.to_string());
                    }
                    continue;
                };
                let remove = ui
                    .horizontal(|ui| {
                        ui.label(field.label).on_hover_text(field.tooltip);
                        ui.small_button("Remove").clicked()
                    })
                    .inner;
                let scope = ui.make_persistent_id((
                    &studio.files.project_root,
                    &studio.scene_path,
                    field.name,
                ));
                let edited = ui
                    .push_id(scope, |ui| {
                        render_field_widget(
                            ui,
                            SceneEntityId(0),
                            "scene.properties",
                            field,
                            &current,
                            ui_state,
                            &mut || studio.start_gesture(),
                        )
                    })
                    .inner;
                if field.name == "accessible_menu" {
                    ui_state.menu_access.draw(ui, &current);
                }
                if field.name == engine_scene::net::FIELD {
                    ui_state.net_panel.draw(ui, studio, &current);
                }
                if remove || edited.is_some() {
                    studio.last_error_banner = studio
                        .set_scene_property(
                            field.name,
                            if remove { None } else { edited.map(|(v, _)| v) },
                        )
                        .err()
                        .map(|e| e.to_string());
                }
            }
        }
        return;
    };

    let Some(rec_snapshot) = studio.doc.entity(entity_id).cloned() else {
        studio.selected_entity = None;
        return;
    };

    if let Some(pie) = &studio.pie {
        Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(
                p.copper.r(),
                p.copper.g(),
                p.copper.b(),
                36,
            ))
            .corner_radius(CornerRadius::same(7))
            .stroke(Stroke::new(1.0, p.copper))
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "Play Mode (Temporary) · {} runtime tweak(s) discarded on Stop",
                        pie.temp_tweak_count
                    ))
                    .strong()
                    .size(12.0)
                    .color(p.copper_text),
                );
            });
        ui.add_space(6.0);
    }

    let resolved = match studio.resolve_effective_components(entity_id) {
        Ok(r) => r,
        Err(e) => {
            ui.colored_label(p.error, format!("Component resolution error: {e}"));
            return;
        }
    };

    // Entity header card (`Rowan · Guide · npc.ranger`) with real pixel-art portrait!
    let ent_title = entity_short_name(&resolved);
    let space = document_space(&studio.doc);
    let prefab_slug = rec_snapshot.prefab.as_deref().unwrap_or(match space {
        Space::TwoD => "custom.entity",
        Space::ThreeD => "Object",
    });
    let thumb_uv = prefab_thumb_uv(prefab_slug);

    Frame::NONE
        .fill(p.bg_raised)
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0, p.border_default))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if space == Space::TwoD {
                    let (portrait_rect, _) =
                        ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
                    ui.painter().rect_filled(
                        portrait_rect,
                        CornerRadius::same(7),
                        Color32::from_rgb(169, 216, 108),
                    );
                    paint_atlas_in_rect(ui, portrait_rect.shrink(2.0), atlas_tex_id, thumb_uv);
                }

                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new(&ent_title)
                            .strong()
                            .size(16.0)
                            .color(p.text_primary),
                    );
                    ui.label(
                        RichText::new(format!("{prefab_slug} · #{}", entity_id.0))
                            .size(12.0)
                            .color(p.accent_text),
                    );
                    ui.horizontal(|ui| {
                        let frame_r = ui.small_button("Frame");
                        paint_focus_ring(ui, &frame_r, studio.theme);
                        if frame_r
                            .on_hover_text("Center viewport camera on this entity")
                            .clicked()
                        {
                            frame_entity(studio, extract_xy(&resolved));
                        }
                        let del_r = ui.small_button(RichText::new("Delete").color(p.error));
                        paint_focus_ring(ui, &del_r, studio.theme);
                        if del_r
                            .on_hover_text("Delete selected entity (Delete key)")
                            .clicked()
                        {
                            let _ = studio.delete_selected_entity();
                        }
                    });
                });
            });
        });

    ui.add_space(8.0);

    if space == Space::ThreeD {
        if studio.pie.is_none() {
            draw_add_component_3d(ui, studio, entity_id, &resolved);
        }
    } else {
        draw_2d_sections(
            ui,
            studio,
            ui_state,
            entity_id,
            &rec_snapshot,
            &resolved,
            &ent_title,
        );
    }
    let mut pending_edit: Option<(String, String, Value, Option<u64>)> = None;
    let mut pending_reset: Option<(String, String)> = None;
    let mut pending_remove: Option<String> = None;
    let mut pending_open_glb: Option<String> = None;
    let mut pending_model: Option<String> = None;

    for (comp_id, comp_val) in &resolved {
        if comp_id == "patina.behavior" {
            continue;
        }
        let Some(desc) = studio.registry.get(comp_id).copied() else {
            ui.collapsing(format!("Unsupported Component ({comp_id})"), |ui| {
                ui.monospace(comp_val.to_string());
            });
            continue;
        };

        egui::CollapsingHeader::new(
            RichText::new(desc.display_name)
                .strong()
                .size(14.5)
                .color(p.text_primary),
        )
        .id_salt(("inspector_comp", entity_id.0, comp_id.as_str()))
        .default_open(true)
        .show(ui, |ui| {
            let own = rec_snapshot.components.get(comp_id);
            // The entity's own data can be removed here; a prefab's in the prefab.
            let own_unused = own.and_then(|own| unused_in(space, &desc, own));
            let removable = own_unused.is_some() && studio.pie.is_none();
            if let Some(why) = own_unused.or_else(|| unused_in(space, &desc, comp_val)) {
                ui.colored_label(ui.visuals().warn_fg_color, why);
                if removable && ui.button("Remove component").clicked() {
                    pending_remove = Some(comp_id.clone());
                }
            }
            for field in desc.fields_in(space) {
                if field.hidden && studio.ui_mode == UiMode::Simple {
                    continue;
                }
                let is_overridden = rec_snapshot
                    .components
                    .get(comp_id)
                    .and_then(|c| c.get(field.name))
                    .is_some();

                let current_val = comp_val
                    .get(field.name)
                    .cloned()
                    .unwrap_or_else(|| (field.default_value)());
                let def_val = (field.default_value)();
                let locked = desc.creation_only(space, field.name, own);

                // Stacked label + Reset header row so sliders and inputs NEVER clip!
                ui.horizontal(|ui| {
                    if is_overridden {
                        let (dr, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                        ui.painter().circle_filled(dr.center(), 3.0, p.copper);
                    }
                    let lbl_col = if is_overridden {
                        p.text_primary
                    } else {
                        p.text_secondary
                    };
                    ui.label(RichText::new(field.label).size(13.0).color(lbl_col))
                        .on_hover_text(format!(
                            "{}\nDefault: {}\nField: `{}.{}`",
                            field.tooltip, def_val, comp_id, field.name
                        ));

                    if let Some(detail) = locked {
                        draw_creation_only_note(ui, field.label, detail, p.text_secondary);
                    } else if is_overridden {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let rst = ui.add(
                                egui::Button::new(
                                    RichText::new("Reset").size(12.0).color(p.accent_text),
                                )
                                .frame(false),
                            );
                            rst.widget_info(|| {
                                WidgetInfo::labeled(
                                    Role::Button,
                                    true,
                                    format!("Reset {} to default", field.label),
                                )
                            });
                            paint_focus_ring(ui, &rst, studio.theme);
                            if rst
                                .on_hover_text("Revert property to prefab default")
                                .clicked()
                            {
                                pending_reset = Some((comp_id.clone(), field.name.to_owned()));
                            }
                        });
                    }
                });

                let widget_scope = (&studio.files.project_root, &studio.scene_path);
                let document_widget = ui.make_persistent_id(widget_scope);
                if let Some((new_val, drag_grp)) = ui
                    .push_id(document_widget, |ui| {
                        render_component_field(
                            ui,
                            space,
                            entity_id,
                            &desc,
                            &field,
                            own,
                            comp_val,
                            &current_val,
                            ui_state,
                            &mut || studio.start_gesture(),
                        )
                    })
                    .inner
                {
                    pending_edit =
                        Some((comp_id.clone(), field.name.to_owned(), new_val, drag_grp));
                }
                if matches!(field.kind, FieldKind::Asset { .. })
                    && let Some(asset_path) = current_val.as_str()
                    && crate::glb_inspector::draw_inline_asset_card(
                        ui,
                        studio,
                        &mut ui_state.glb_inspector,
                        asset_path,
                    )
                {
                    pending_open_glb = Some(asset_path.trim().to_owned());
                }
                if studio.pie.is_none()
                    && comp_id == engine_scene::scene3d::MESH
                    && field.name == "glb"
                {
                    let models = studio.project_models();
                    ui.add_enabled_ui(!models.is_empty(), |ui| {
                        let menu = ui.menu_button("Choose model…", |ui| {
                            for path in models {
                                if ui.button(&path).clicked() {
                                    pending_model = Some(path);
                                    ui.close();
                                }
                            }
                        });
                        menu.response.on_disabled_hover_text(
                            "Copy a .glb file into the project folder to choose it here.",
                        );
                    });
                }
                ui.add_space(4.0);
            }
        });
        ui.separator();
    }

    if let Some(path) = pending_model {
        if let Err(error) = studio.use_model(entity_id, &path) {
            studio.last_error_banner = Some(error.to_string());
        }
    } else if let Some(component) = pending_remove {
        remove_component(studio, entity_id, component);
    } else if let Some((cid, fname)) = pending_reset {
        let _ = studio.reset_property_to_default(entity_id, &cid, &fname);
    } else if let Some((cid, fname, val, grp)) = pending_edit {
        let _ = studio.set_entity_property(entity_id, &cid, &fname, val, grp);
    } else if let Some(glb_path) = pending_open_glb {
        studio.open_project_file(&glb_path);
    }
}

/// The Inspector's cards for what only a 2D map has: behaviors, animation, brains, 2D lights
/// and the like.
fn draw_2d_sections(
    ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    entity_id: SceneEntityId,
    rec_snapshot: &engine_scene::document::EntityRecord,
    resolved: &std::collections::BTreeMap<String, Value>,
    ent_title: &str,
) {
    // Patina Script (`patina.behavior`) card + `+ Add behavior` picker (`T-21` S1)!
    crate::script_ui::draw_inspector_behavior_section(ui, studio, entity_id, resolved, ent_title);

    if studio.pie.is_none() {
        use engine_scene::starter::platformer::COMPONENT;
        if rec_snapshot.components.contains_key(COMPONENT) {
            if ui.button("Remove Platformer").clicked() {
                remove_component(studio, entity_id, COMPONENT.into());
            }
        } else if resolved.contains_key("sample.player_spawn")
            && !resolved.contains_key(COMPONENT)
            && studio.game_projection() == GridProjection::Orthogonal
            && studio
                .game_actor()
                .is_some_and(|(id, _, _)| id == entity_id)
            && let Some(desc) = studio.registry.get(COMPONENT)
        {
            let sensor = resolved
                .get("engine.collider2d")
                .is_some_and(|c| c["sensor"] == true);
            if ui
                .add_enabled(!sensor, egui::Button::new("Add Platformer"))
                .on_disabled_hover_text("Disable Trigger area to let the player land.")
                .on_hover_text("Use gravity and jump with Up or W. Paint a floor on Collision.")
                .clicked()
            {
                let gravity = (desc.default_json)()["gravity"].clone();
                studio.last_error_banner = studio
                    .set_entity_property(entity_id, COMPONENT, "gravity", gravity, None)
                    .err()
                    .map(|error| error.to_string());
            }
        }
    }

    ui_state.animator_panel.draw(
        ui,
        studio,
        entity_id,
        resolved
            .get("engine.animator")
            .and_then(|v| v.get("definition")),
        resolved.get("engine.sprite_source"),
    );

    if let Some(definition) = resolved
        .get("engine.timeline")
        .and_then(|v| v.get("definition"))
    {
        ui_state.timeline_preview.draw(ui, entity_id, definition);
    } else if studio.pie.is_none()
        && let Some(desc) = studio.registry.get("engine.timeline")
        && ui.button("Add cutscene timeline").clicked()
    {
        studio.last_error_banner = studio
            .set_entity_property(
                entity_id,
                "engine.timeline",
                "definition",
                (desc.default_json)()["definition"].clone(),
                None,
            )
            .err()
            .map(|e| e.to_string());
    }

    if let Some(definition) = resolved
        .get("engine.brain")
        .and_then(|v| v.get("definition"))
    {
        ui_state.ai_preview.draw(ui, entity_id, definition);
    } else if studio.pie.is_none()
        && let Some(desc) = studio.registry.get("engine.brain")
        && ui.button("Add NPC brain").clicked()
    {
        let definition = (desc.default_json)()["definition"].clone();
        studio.last_error_banner = studio
            .set_entity_property(entity_id, "engine.brain", "definition", definition, None)
            .err()
            .map(|e| e.to_string());
    }

    if resolved.contains_key(engine_scene::destruction::COMPONENT) {
        ui_state.destruction.draw(ui, studio, entity_id);
    } else if studio.pie.is_none()
        && let Some(desc) = studio.registry.get(engine_scene::destruction::COMPONENT)
        && ui
            .button("Make destructible")
            .on_hover_text("Add engine.destructible: a preset, a material and a cooked structure.")
            .clicked()
    {
        studio.last_error_banner = studio
            .set_entity_property(
                entity_id,
                engine_scene::destruction::COMPONENT,
                "preset",
                (desc.default_json)()["preset"].clone(),
                None,
            )
            .err()
            .map(|e| e.to_string());
    }

    if studio.pie.is_none() {
        ui.menu_button("Add lighting component", |ui| {
            for (id, field) in [
                ("engine.point_light2d", "radius"),
                ("engine.spot_light2d", "radius"),
                ("engine.proxy_sidecar", "sidecar"),
            ] {
                if resolved.contains_key(id) {
                    continue;
                }
                if let Some(desc) = studio.registry.get(id)
                    && ui.button(desc.display_name).clicked()
                {
                    let value = (desc.default_json)()[field].clone();
                    add_lighting_component(studio, entity_id, id, field, value);
                    ui.close();
                }
            }
        });
    }
}

/// Removes the entity's own `component` through the shared, undoable `component.remove`, and
/// checks the map again so Problems follows.
fn remove_component(studio: &mut StudioState, entity: SceneEntityId, component: String) {
    let edit = engine_scene::command_bus::SceneEdit::RemoveComponent { entity, component };
    let refused = studio
        .guard_map_edit("Remove component")
        .and_then(|()| {
            edit.execute(
                &mut studio.undo,
                &mut studio.doc,
                &studio.registry,
                &studio.prefabs,
                None,
            )
            .map(|_| ())
        })
        .err();
    if refused.is_none() {
        studio.refresh_validation();
    }
    studio.last_error_banner = refused.map(|error| error.to_string());
}

/// Why a map in `space` cannot use component `desc`, or a field `stored` holds, if so: the words
/// its validation gives.
fn unused_in(
    space: Space,
    desc: &engine_scene::ComponentDescriptor,
    stored: &Value,
) -> Option<String> {
    if let Err(refused) = desc.check_space(space) {
        return Some(refused.to_string());
    }
    desc.fields
        .iter()
        .filter(|f| desc.effective_field(space, f.name).is_none())
        .find_map(|f| {
            let refused = desc.validate_field_in(space, f.name, stored.get(f.name)?);
            refused.err().map(|e| e.to_string())
        })
}

/// After a frame's input, before egui ends the pass: a gesture refused for reaching what another
/// actor changed during it says so once, and typing ends when its field lost focus or was not
/// drawn. egui drops the focus of a field that is gone only once the pass is over, and asks for
/// no other frame. (A pointer gesture ends when the pointer is released.)
pub(crate) fn settle_gestures(
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
) {
    if let Some(refused) = studio.undo.take_gesture_refusal() {
        let msg = refused.to_string();
        studio.last_error_banner = Some(msg.clone());
        studio.log(LogLevel::Warn, msg);
    }
    if let Some((id, gesture)) = ui_state.focus_group
        && !(ctx.memory(|m| m.has_focus(id))
            && ctx.viewport(|v| v.this_pass.used_ids.contains_key(&id)))
    {
        ui_state.focus_group = None;
        studio.undo.end_gesture(gesture);
    }
    // No gesture of the person's is live: none is left watched (one begun on another tab's
    // map, say).
    if ui_state.active_pointer_group.is_none() && ui_state.focus_group.is_none() {
        studio.undo.end_all_gestures();
        for tab in studio.parked_maps.values_mut() {
            tab.undo.end_all_gestures();
        }
    }
}

/// Ends every gesture in a frame that draws neither the map nor the Inspector: the control it was
/// made with is not there to go on with it or to end it.
fn end_gestures_off_screen(
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
) {
    // First, so that a refusal not shown yet still is.
    settle_gestures(ctx, studio, ui_state);
    crate::gizmo3d_ui::finish_gizmo_drag_3d(studio, ui_state);
    if let Some(gesture) = ui_state.active_pointer_group.take() {
        studio.undo.end_gesture(gesture);
    }
}

impl StudioUiInteraction {
    /// The gesture of typing into field `id`, the same while it keeps focus.
    pub(crate) fn typing_group(&mut self, id: Id, alloc: &mut dyn FnMut() -> u64) -> u64 {
        match self.focus_group {
            Some((field, group)) if field == id => group,
            _ => {
                let group = alloc();
                self.focus_group = Some((id, group));
                group
            }
        }
    }

    /// The gesture of changing a number: the drag under way, or else typing into the focused box.
    fn number_group(&mut self, ui: &Ui, alloc: &mut dyn FnMut() -> u64) -> u64 {
        match (self.active_pointer_group, ui.memory(|m| m.focused())) {
            (Some(drag), _) => drag,
            (None, Some(field)) if !ui.input(|i| i.pointer.any_down()) => {
                self.typing_group(field, alloc)
            }
            _ => *self.active_pointer_group.insert(alloc()),
        }
    }
}

/// The note beside a creation-only field or component's label, in place of Reset, Unset or
/// Remove: that it is set at creation, with what to do instead on hover.
pub(crate) fn draw_creation_only_note(
    ui: &mut Ui,
    label: &str,
    detail: engine_scene::registry::FieldDetail,
    color: Color32,
) {
    let note = ui
        .label(RichText::new("Set at creation").size(12.0).color(color))
        .on_hover_text(detail.hint());
    note.widget_info(|| {
        WidgetInfo::labeled(Role::Label, true, format!("{label} is set at creation"))
    });
}

/// Draws one field of a component whose own object on the entity or prefab is `stored` and which
/// is `whole` with every default filled in, and returns the edit made, if any. A creation-only field is shown as its value's text. While its
/// stored value is one its check refuses, it is edited as a draft and applied once: the first
/// valid value fixes the field, so a value passed through on the way must not be taken.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_component_field(
    ui: &mut Ui,
    space: Space,
    entity_id: SceneEntityId,
    desc: &engine_scene::ComponentDescriptor,
    field: &FieldSpec,
    stored: Option<&Value>,
    whole: &Value,
    current_val: &Value,
    ui_state: &mut StudioUiInteraction,
    alloc_group: &mut dyn FnMut() -> u64,
) -> Option<(Value, Option<u64>)> {
    let comp_id = desc.stable_id;
    if desc.creation_only(space, field.name, stored).is_some() {
        // As text: an editing widget rounds or clamps what it shows, and then begins a gesture.
        let text = match current_val {
            Value::String(text) if !text.is_empty() => text.clone(),
            other => other.to_string(),
        };
        ui.add(egui::Label::new(RichText::new(text).monospace()).wrap());
        return None;
    }
    if desc.creation_only(space, field.name, None).is_some() {
        return draft_and_apply(ui, entity_id, comp_id, field, current_val);
    }
    if matches!(field.kind, FieldKind::String | FieldKind::Asset { .. }) {
        // The component's rules too, where they are about this field.
        let judge = |value: &Value| {
            field.validate(comp_id, value)?;
            let mut whole = whole.clone();
            if let Some(whole) = whole.as_object_mut() {
                whole.insert(field.name.to_owned(), value.clone());
            }
            match desc.validate_resolved_object_in(space, &whole) {
                Err(engine_scene::SceneSdkError::FieldInvalid(refused))
                    if refused.field == field.name =>
                {
                    Err(engine_scene::SceneSdkError::FieldInvalid(refused))
                }
                _ => Ok(()),
            }
        };
        return text_field(
            ui,
            (entity_id, comp_id),
            field,
            current_val,
            &judge,
            ui_state,
            alloc_group,
        );
    }
    render_field_widget(
        ui,
        entity_id,
        comp_id,
        field,
        current_val,
        ui_state,
        alloc_group,
    )
}

/// A line of text or a path. What `judge` refuses, such as a path typed as far as `mod`, stays in
/// the box with the reason until it is finished. Accepted text is written as it is typed.
fn text_field(
    ui: &mut Ui,
    (entity, component): (SceneEntityId, &str),
    field: &FieldSpec,
    current_val: &Value,
    judge: &dyn Fn(&Value) -> Result<(), engine_scene::SceneSdkError>,
    ui_state: &mut StudioUiInteraction,
    alloc_group: &mut dyn FnMut() -> u64,
) -> Option<(Value, Option<u64>)> {
    let stored = current_val.as_str().unwrap_or("").to_owned();
    let held = ui.make_persistent_id(("refused_text", entity.0, component, field.name));
    let refused = ui
        .data(|d| d.get_temp::<(String, String)>(held))
        .filter(|(from, _)| *from == stored);
    let mut text = refused.map_or_else(|| stored.clone(), |(_, typed)| typed);
    let edit = ui.add(
        egui::TextEdit::singleline(&mut text)
            .desired_width(f32::INFINITY)
            .id_salt(("str_field", entity.0, component, field.name)),
    );
    let forget = |ui: &Ui| ui.data_mut(|d| d.remove::<(String, String)>(held));
    if text == stored {
        forget(ui);
        return None;
    }
    if let Err(problem) = judge(&json!(text)) {
        ui.data_mut(|d| d.insert_temp(held, (stored, text)));
        ui.colored_label(ui.visuals().warn_fg_color, format!("Not saved. {problem}"));
        if ui.button("Put back").clicked() {
            forget(ui);
        }
        return None;
    }
    // Finished, or accepted now that another field changed.
    forget(ui);
    let group = Some(ui_state.typing_group(edit.id, alloc_group));
    Some((json!(text), group))
}

/// The decimals a slider's rail sets.
const SLIDER_DECIMALS: usize = 2;

/// The decimals a number box shows, unless its options say otherwise.
const NUMBER_DECIMALS: usize = 4;

/// A number box, with the options `set` adds, that changes `value` only by typing, a drag or a
/// step. egui also reads a box's text again as focus leaves it. That text is rounded and is held
/// to the range, and what was typed is stored by then, so that reading is dropped.
pub(crate) fn number_box<N: egui::emath::Numeric>(
    ui: &mut Ui,
    value: &mut N,
    set: impl for<'a> FnOnce(egui::DragValue<'a>) -> egui::DragValue<'a>,
) -> egui::Response {
    let was = *value;
    // Whether the box is typed in this frame, found as `DragValue` finds it: Tab takes the focus
    // here, while Enter takes it only after the frame's typing is read.
    let id = ui.next_auto_id();
    let typing = ui.is_enabled()
        && ui.memory_mut(|m| {
            m.interested_in_focus(id, ui.layer_id());
            m.has_focus(id)
        });
    let mut drag = egui::DragValue::new(value);
    if !N::INTEGRAL {
        drag = drag.max_decimals(NUMBER_DECIMALS);
    }
    let number = ui.add(set(drag));
    if number.lost_focus() && !typing {
        *value = was;
    }
    number
}

/// The decimals the rotation and direction fields show.
const TURN_DECIMALS: usize = 3;

/// A rotation as yaw, pitch and roll in degrees above its stored `[x, y, z, w]`, which is what
/// an edit writes ([`engine_scene::rotation::EulerDraft`], and over MCP
/// `component.set_euler_yxz_deg`). Returns the quaternion to write. `key` names the field; the draft
/// is also bound to this `ui`, so another document's tab has its own.
fn rotation_fields(
    ui: &mut Ui,
    key: impl std::hash::Hash + std::fmt::Debug,
    field: &FieldSpec,
    current_val: &Value,
) -> Option<[f64; 4]> {
    use engine_scene::rotation::EulerDraft;
    let id = ui.make_persistent_id(key);
    let stored = serde_json::from_value::<[f64; 4]>(current_val.clone()).ok();
    let held = ui.ctx().data(|d| d.get_temp::<EulerDraft>(id));
    let read = stored.and_then(|q| match held {
        Some(mut draft) => draft.follow(q).ok().map(|()| draft),
        None => EulerDraft::read(q).ok(),
    });
    let unturned = || EulerDraft::read([0.0, 0.0, 0.0, 1.0]).expect("a unit quaternion");
    let mut draft = read.unwrap_or_else(unturned);
    let shown = draft.angles();
    let (mut angles, mut edited) = (shown, false);
    ui.horizontal(|ui| {
        for ((angle, was), name) in angles
            .iter_mut()
            .zip(shown)
            .zip(["Yaw: ", "Pitch: ", "Roll: "])
        {
            number_box(ui, angle, |drag| {
                drag.prefix(name)
                    .suffix("°")
                    .max_decimals(TURN_DECIMALS)
                    .speed(field.step.unwrap_or(1.0))
            });
            edited |= *angle != was;
        }
    });
    // Below the boxes: above them it would move their IDs, and so drop the focus, as soon as
    // the first key typed mends the value.
    if read.is_none() {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                "This is not a rotation. Enter angles to replace it.",
            );
            edited |= ui.button("Set to no turn").clicked();
        });
    }
    let raw = match stored {
        Some([x, y, z, w]) => format!("Stored: {x:.4}, {y:.4}, {z:.4}, {w:.4}"),
        None => format!("Stored: {current_val}"),
    };
    ui.weak(raw)
        .on_hover_text("The quaternion the map keeps, as x, y, z, w.");
    let written = edited.then(|| draft.set(angles).ok()).flatten();
    if read.is_some() || written.is_some() {
        ui.ctx().data_mut(|d| d.insert_temp(id, draft));
    }
    written
}

/// The three numbers of a direction of length 1, and the direction to write once one changes.
/// A stored value that is no direction is named, with a button that puts the default back.
fn direction_fields(
    ui: &mut Ui,
    key: impl std::hash::Hash + std::fmt::Debug,
    field: &FieldSpec,
    current_val: &Value,
) -> Option<[f64; 3]> {
    let id = ui.make_persistent_id(key);
    let stored = serde_json::from_value::<[f64; 3]>(current_val.clone()).unwrap_or_default();
    let broken = field.validate("", current_val).is_err();
    let mut edited = None;
    ui.horizontal(|ui| {
        for (axis, name) in ["X: ", "Y: ", "Z: "].into_iter().enumerate() {
            let mut value = stored[axis];
            let number = number_box(ui, &mut value, |drag| {
                drag.prefix(name)
                    .max_decimals(TURN_DECIMALS)
                    .speed(field.step.unwrap_or(0.05))
            });
            if number.drag_started() {
                ui.ctx().data_mut(|d| d.insert_temp(id, stored));
            }
            if value == stored[axis] || !value.is_finite() {
                continue;
            }
            // A drag scales the other two from where it began, so one that passes 1 and comes
            // back brings them back.
            let start = number.dragged().then(|| ui.ctx().data(|d| d.get_temp(id)));
            let mut from = start.flatten().unwrap_or(stored);
            from[axis] = value;
            edited = Some(unit_direction(from, axis));
        }
    });
    // Below the boxes, for the reason `rotation_fields` gives.
    if broken {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                "This is not a direction. Enter a number to replace it.",
            );
            if ui.button("Set to the default").clicked() {
                edited = serde_json::from_value((field.default_value)()).ok();
            }
        });
    }
    edited
}

/// `v` at length 1 with the component `axis` kept, between -1 and 1, and the other two scaled
/// to fit. Typing the same number again changes nothing. When the other two are 0 and `axis`
/// leaves length to give, it goes to Y, or to Z when `axis` is Y.
fn unit_direction(mut v: [f64; 3], axis: usize) -> [f64; 3] {
    v[axis] = v[axis].clamp(-1.0, 1.0);
    let rest = (1.0 - v[axis] * v[axis]).sqrt();
    let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
    let largest = v[a].abs().max(v[b].abs());
    if largest < 1e-6 {
        (v[a], v[b]) = (0.0, 0.0);
        v[if axis == 1 { 2 } else { 1 }] = rest;
    } else {
        // Brought to 1 first, so that no stored number is too large to measure.
        (v[a], v[b]) = (v[a] / largest, v[b] / largest);
        let length = v[a].hypot(v[b]);
        v[a] *= rest / length;
        v[b] *= rest / length;
    }
    v
}

/// A field's value as JSON text, sent only by its Apply button and once the field accepts it.
fn draft_and_apply(
    ui: &mut Ui,
    entity_id: SceneEntityId,
    comp_id: &str,
    field: &FieldSpec,
    current_val: &Value,
) -> Option<(Value, Option<u64>)> {
    #[derive(Clone)]
    struct Draft {
        source: Value,
        text: String,
        error: Option<String>,
    }
    let id = ui.make_persistent_id(("structured_field", entity_id.0, comp_id, field.name));
    let mut draft = ui
        .ctx()
        .data(|d| d.get_temp::<Draft>(id))
        .filter(|d| d.source == *current_val)
        .unwrap_or_else(|| Draft {
            source: current_val.clone(),
            text: serde_json::to_string_pretty(current_val).expect("JSON value"),
            error: None,
        });
    let edit = ui.add(
        egui::TextEdit::multiline(&mut draft.text)
            .code_editor()
            .desired_width(f32::INFINITY)
            .desired_rows(4),
    );
    if edit.changed() {
        draft.error = None;
    }
    if ui.button(format!("Apply {}", field.label)).clicked() {
        match serde_json::from_str::<Value>(&draft.text)
            .map_err(|e| e.to_string())
            .and_then(|v| {
                field
                    .validate(comp_id, &v)
                    .map(|()| v)
                    .map_err(|e| e.to_string())
            }) {
            Ok(value) => {
                ui.ctx().data_mut(|d| d.remove::<Draft>(id));
                if value != *current_val {
                    return Some((value, None));
                }
                return None;
            }
            Err(error) => draft.error = Some(error),
        }
    }
    if let Some(error) = &draft.error {
        ui.colored_label(ui.visuals().error_fg_color, error);
    }
    ui.ctx().data_mut(|d| d.insert_temp(id, draft));
    None
}

pub(crate) fn render_field_widget(
    ui: &mut Ui,
    entity_id: SceneEntityId,
    comp_id: &str,
    field: &FieldSpec,
    current_val: &Value,
    ui_state: &mut StudioUiInteraction,
    alloc_group: &mut dyn FnMut() -> u64,
) -> Option<(Value, Option<u64>)> {
    let avail_w = ui.available_width().max(140.0);
    ui.spacing_mut().slider_width = (avail_w - 86.0).clamp(80.0, 200.0);

    match field.kind {
        FieldKind::Float { min, max } => {
            let mut v = current_val.as_f64().unwrap_or(0.0);
            let orig = v;
            let step = field.step.unwrap_or(0.1);
            let suffix = if field.name.contains("speed") {
                " tiles/s"
            } else {
                ""
            };
            let resp = if let (Some(lo), Some(hi)) = (min, max) {
                ui.horizontal(|ui| {
                    let rail = ui.add(
                        egui::Slider::new(&mut v, lo..=hi)
                            // Not `Always`, which rounds the stored value just by drawing it.
                            .clamping(egui::SliderClamping::Edits)
                            .step_by(step)
                            .max_decimals(SLIDER_DECIMALS)
                            // Its own number box would put what is typed on the rail's steps.
                            .show_value(false),
                    );
                    if rail.changed() {
                        // Rounding can leave the range.
                        v = v.clamp(lo, hi);
                    }
                    let number = number_box(ui, &mut v, |drag| {
                        drag.range(lo..=hi)
                            .clamp_existing_to_range(false)
                            .speed(step)
                            .suffix(suffix)
                    });
                    rail.union(number)
                })
                .inner
            } else {
                number_box(ui, &mut v, |drag| drag.speed(step).suffix(suffix))
            };
            if resp.hovered() || resp.has_focus() {
                resp.clone().on_hover_text(field.tooltip);
            }
            if resp.changed() && (v - orig).abs() > 1e-6 {
                let grp = Some(ui_state.number_group(ui, alloc_group));
                return Some((json!(v), grp));
            }
        }
        FieldKind::Int { min, max } => {
            let mut v = current_val.as_i64().unwrap_or(0);
            let orig = v;
            let resp = if let (Some(lo), Some(hi)) = (min, max) {
                ui.add(egui::Slider::new(&mut v, lo..=hi))
            } else {
                ui.add(egui::DragValue::new(&mut v))
            };
            if resp.changed() && v != orig {
                let grp = Some(ui_state.number_group(ui, alloc_group));
                return Some((json!(v), grp));
            }
        }
        FieldKind::Bool => {
            let mut b = current_val.as_bool().unwrap_or(false);
            if ui.checkbox(&mut b, "Enabled").changed() {
                return Some((json!(b), None));
            }
        }
        FieldKind::Vec2 | FieldKind::BoundedVec2 { .. } => {
            let arr = current_val.as_array();
            let mut x = arr
                .and_then(|a| a.first())
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let mut y = arr
                .and_then(|a| a.get(1))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let (ox, oy) = (x, y);
            let step = field.step.unwrap_or(1.0);
            let mut changed = false;
            ui.horizontal(|ui| {
                let rx = number_box(ui, &mut x, |drag| drag.prefix("X: ").speed(step));
                let ry = number_box(ui, &mut y, |drag| drag.prefix("Y: ").speed(step));
                changed = rx.changed() || ry.changed();
            });
            if changed && ((x - ox).abs() > 1e-6 || (y - oy).abs() > 1e-6) {
                let grp = Some(ui_state.number_group(ui, alloc_group));
                return Some((json!([x, y]), grp));
            }
        }
        FieldKind::Quat => {
            let key = ("rotation_draft", entity_id.0, comp_id, field.name);
            if let Some(q) = rotation_fields(ui, key, field, current_val) {
                let grp = Some(ui_state.number_group(ui, alloc_group));
                return Some((json!(q), grp));
            }
        }
        FieldKind::IntOneOf(values) => {
            let cur = current_val.as_i64();
            let mut chosen = cur;
            egui::ComboBox::from_id_salt(("int_field", entity_id.0, comp_id, field.name))
                .selected_text(current_val.to_string())
                .width(avail_w)
                .show_ui(ui, |ui| {
                    for &value in values {
                        ui.selectable_value(&mut chosen, Some(value), value.to_string());
                    }
                });
            if chosen != cur {
                return Some((json!(chosen), None));
            }
        }
        FieldKind::UnitVec3 => {
            let key = ("direction_start", entity_id.0, comp_id, field.name);
            if let Some(v) = direction_fields(ui, key, field, current_val) {
                let grp = Some(ui_state.number_group(ui, alloc_group));
                return Some((json!(v), grp));
            }
        }
        // Raw axes. Not clamped: the bus refuses a bad value.
        FieldKind::Vec3 { .. } => {
            let arr = current_val.as_array();
            let orig: Vec<f64> = (0..3)
                .map(|i| {
                    arr.and_then(|a| a.get(i))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                })
                .collect();
            let (mut v, mut changed) = (orig.clone(), false);
            ui.horizontal(|ui| {
                for (c, axis) in v.iter_mut().zip(["X: ", "Y: ", "Z: "]) {
                    let step = field.step.unwrap_or(0.1);
                    changed |= number_box(ui, c, |drag| drag.prefix(axis).speed(step)).changed();
                }
            });
            if changed && v.iter().zip(&orig).any(|(a, b)| (a - b).abs() > 1e-6) {
                let grp = Some(ui_state.number_group(ui, alloc_group));
                return Some((json!(v), grp));
            }
        }
        FieldKind::IVec2 => {
            let arr = current_val.as_array();
            let mut x = arr
                .and_then(|a| a.first())
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let mut y = arr
                .and_then(|a| a.get(1))
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let (ox, oy) = (x, y);
            let mut changed = false;
            ui.horizontal(|ui| {
                let rx = ui.add(egui::DragValue::new(&mut x).prefix("X: "));
                let ry = ui.add(egui::DragValue::new(&mut y).prefix("Y: "));
                changed = rx.changed() || ry.changed();
            });
            if changed && (x != ox || y != oy) {
                let grp = Some(ui_state.number_group(ui, alloc_group));
                return Some((json!([x, y]), grp));
            }
        }
        FieldKind::Color => {
            let arr = current_val.as_array();
            let mut rgba = [
                arr.and_then(|a| a.first())
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0) as f32,
                arr.and_then(|a| a.get(1))
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0) as f32,
                arr.and_then(|a| a.get(2))
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0) as f32,
                arr.and_then(|a| a.get(3))
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0) as f32,
            ];
            let orig = rgba;
            if ui.color_edit_button_rgba_unmultiplied(&mut rgba).changed() && rgba != orig {
                let grp = Some(ui_state.number_group(ui, alloc_group));
                return Some((json!([rgba[0], rgba[1], rgba[2], rgba[3]]), grp));
            }
        }
        FieldKind::String | FieldKind::Asset { .. } => {
            return text_field(
                ui,
                (entity_id, comp_id),
                field,
                current_val,
                &|value| field.validate(comp_id, value),
                ui_state,
                alloc_group,
            );
        }
        FieldKind::Text => {
            let mut s = current_val.as_str().unwrap_or("").to_owned();
            let orig = s.clone();
            let resp = ui.add(
                egui::TextEdit::multiline(&mut s)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .id_salt(("txt_field", entity_id.0, comp_id, field.name)),
            );
            if resp.changed() && s != orig {
                let grp = Some(ui_state.typing_group(resp.id, alloc_group));
                return Some((json!(s), grp));
            }
        }
        FieldKind::Enum(variants) => {
            let cur = current_val
                .as_str()
                .unwrap_or(variants.first().copied().unwrap_or(""));
            let mut chosen = cur;
            egui::ComboBox::from_id_salt(("enum_field", entity_id.0, comp_id, field.name))
                .selected_text(chosen)
                .width(avail_w)
                .show_ui(ui, |ui| {
                    for &var in variants {
                        ui.selectable_value(&mut chosen, var, var);
                    }
                });
            if chosen != cur {
                return Some((json!(chosen), None));
            }
        }
        FieldKind::ValidatedJson(_) => {
            return draft_and_apply(ui, entity_id, comp_id, field, current_val);
        }
        FieldKind::Json => {
            if let Some(obj) = current_val.as_object() {
                if obj.is_empty() {
                    ui.label(RichText::new("{}").monospace().small());
                } else {
                    let mut updated_map = obj.clone();
                    let mut any_changed = false;
                    // The text or number box typed in, if any: typing is a gesture while it has
                    // focus.
                    let mut typed = None;
                    for (k, v) in obj {
                        ui.horizontal(|ui| {
                            ui.monospace(format!("{k}:"));
                            match v {
                                Value::Bool(b) => {
                                    let mut cb = *b;
                                    if ui.checkbox(&mut cb, "").changed() {
                                        updated_map.insert(k.clone(), Value::Bool(cb));
                                        any_changed = true;
                                    }
                                }
                                Value::Number(num) => {
                                    if let Some(iv) = num.as_i64() {
                                        let mut cur_i = iv;
                                        let r = number_box(ui, &mut cur_i, |drag| drag);
                                        if r.changed() && cur_i != iv {
                                            updated_map.insert(k.clone(), json!(cur_i));
                                            any_changed = true;
                                            typed = r.has_focus().then_some(r.id);
                                        }
                                    } else if let Some(fv) = num.as_f64() {
                                        let mut cur_f = fv;
                                        let r = number_box(ui, &mut cur_f, |drag| drag.speed(0.1));
                                        if r.changed() && (cur_f - fv).abs() > 1e-6 {
                                            updated_map.insert(k.clone(), json!(cur_f));
                                            any_changed = true;
                                            typed = r.has_focus().then_some(r.id);
                                        }
                                    }
                                }
                                Value::String(st) => {
                                    let mut buf = st.clone();
                                    let r = ui.add(
                                        egui::TextEdit::singleline(&mut buf)
                                            .desired_width(f32::INFINITY)
                                            .id_salt((
                                                "json_kv",
                                                entity_id.0,
                                                comp_id,
                                                field.name,
                                                k,
                                            )),
                                    );
                                    if r.changed() && &buf != st {
                                        updated_map.insert(k.clone(), Value::String(buf));
                                        any_changed = true;
                                        typed = Some(r.id);
                                    }
                                }
                                _ => {
                                    ui.monospace(v.to_string());
                                }
                            }
                        });
                    }
                    if any_changed {
                        let grp = Some(match typed {
                            Some(id) => ui_state.typing_group(id, alloc_group),
                            None => *ui_state
                                .active_pointer_group
                                .get_or_insert_with(alloc_group),
                        });
                        return Some((Value::Object(updated_map), grp));
                    }
                }
            } else {
                let mut raw =
                    serde_json::to_string(current_val).unwrap_or_else(|_| "{}".to_owned());
                let orig = raw.clone();
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut raw)
                        .font(egui::FontId::monospace(12.5))
                        .desired_width(f32::INFINITY)
                        .id_salt(("json_raw", entity_id.0, comp_id, field.name)),
                );
                if resp.changed()
                    && raw != orig
                    && let Ok(parsed) = serde_json::from_str::<Value>(&raw)
                {
                    let grp = Some(ui_state.typing_group(resp.id, alloc_group));
                    return Some((parsed, grp));
                }
            }
        }
    }
    None
}

// ---------------- Problems, Undo History & Console ----------------

fn draw_problems_panel(ui: &mut Ui, studio: &mut StudioState) {
    if studio.problems.is_empty() {
        ui.colored_label(
            PLAY_EMERALD,
            "No validation errors or warnings in the current scene.",
        );
        return;
    }

    let mut clicked_idx: Option<usize> = None;
    let mut use_slash = false;
    for (idx, prob) in studio.problems.iter().enumerate() {
        let (tag, col) = match prob.severity {
            ProblemSeverity::Error => ("[ERROR]", ALERT_CORAL),
            ProblemSeverity::Warning => ("[WARNING]", WARN_AMBER),
        };
        ui.horizontal(|ui| {
            ui.colored_label(col, tag);
            if ui
                .selectable_label(false, &prob.message)
                .on_hover_text("Click or press Enter to focus the affected entity")
                .clicked()
            {
                clicked_idx = Some(idx);
            }
            use_slash |= use_slash_button(ui, prob);
        });
    }
    if let Some(i) = clicked_idx {
        studio.focus_problem(i);
    }
    if use_slash {
        apply_use_slash(studio);
    }
}

/// The "Use / in asset paths" fix on a problem it applies to; `true` when clicked.
pub(crate) fn use_slash_button(ui: &mut Ui, prob: &engine_scene::ValidationProblem) -> bool {
    prob.code == Some(engine_scene::preview::ASSET_PATH_BACKSLASH)
        && ui
            .small_button(engine_scene::asset_paths::LABEL)
            .on_hover_text(
                "Rewrite every asset path in this map that uses \\ between folders to use /. \
                 One undo step; paths it cannot change stay listed.",
            )
            .clicked()
}

/// Runs "Use / in asset paths", reporting a refusal in the error banner.
pub(crate) fn apply_use_slash(studio: &mut StudioState) {
    studio.last_error_banner = studio.use_slash_in_asset_paths().err();
}

fn draw_undo_history_panel(ui: &mut Ui, studio: &mut StudioState) {
    ui.horizontal(|ui| {
        if ui
            .add_enabled(
                studio.document_history_counts().0 > 0,
                egui::Button::new("Undo (Ctrl+Z)"),
            )
            .clicked()
        {
            studio.execute_command_action(CommandAction::Undo);
        }
        if ui
            .add_enabled(
                studio.document_history_counts().1 > 0,
                egui::Button::new("Redo (Ctrl+Y)"),
            )
            .clicked()
        {
            studio.execute_command_action(CommandAction::Redo);
        }
    });
    ui.separator();

    if studio.map_history_active() {
        draw_map_history(ui, studio);
        return;
    }
    let labels: Vec<String> = studio
        .document_history_labels()
        .into_iter()
        .map(str::to_owned)
        .collect();
    if labels.is_empty() {
        ui.label(RichText::new("No commands recorded yet.").small());
    } else {
        for (idx, lbl) in labels.iter().enumerate().rev() {
            ui.label(format!("#{}  {}", idx + 1, lbl));
        }
    }
}

/// The map's history as one session log (ADR-0014 (g)): every entry with its ID and actor,
/// each undoable or redoable on its own; one that other entries build on asks first.
fn draw_map_history(ui: &mut Ui, studio: &mut StudioState) {
    studio.drop_stale_history_prompt();
    #[cfg(not(target_family = "wasm"))]
    draw_sharing_row(ui, studio);
    let name = |e: &engine_scene::EntryRef| {
        format!(
            "#{}  {}  ({})",
            e.id,
            e.label,
            // Studio's own history: an entry with no actor was made in Studio.
            e.actor.as_deref().unwrap_or(engine_scene::actor::STUDIO)
        )
    };
    if let Some(prompt) = studio.history_prompt.clone() {
        let verb = if prompt.undo { "Undo" } else { "Redo" };
        ui.label(format!(
            "{verb} of #{} needs {} other entr{} to go with it:",
            prompt.entry,
            prompt.with.len(),
            if prompt.with.len() == 1 { "y" } else { "ies" }
        ));
        for e in &prompt.with {
            ui.label(RichText::new(name(e)).small());
        }
        ui.horizontal(|ui| {
            if ui
                .button(format!("{verb} all {}", prompt.with.len() + 1))
                .clicked()
            {
                studio.confirm_history_prompt();
            }
            if ui.button("Cancel").clicked() {
                studio.history_prompt = None;
            }
        });
        ui.separator();
    }
    let (mut live, mut undone) = studio.map_history_rows();
    if live.is_empty() && undone.is_empty() {
        ui.label(RichText::new("No commands recorded yet.").small());
        return;
    }
    ui.checkbox(&mut studio.history_only_studio, "Only Studio's entries")
        .on_hover_text("Hide the entries agents made; Ctrl+Z only ever takes Studio's own.");
    if studio.history_only_studio {
        let mine = |e: &engine_scene::EntryRef| {
            e.actor.as_deref().unwrap_or(engine_scene::actor::STUDIO) == engine_scene::actor::STUDIO
        };
        live.retain(mine);
        undone.retain(mine);
    }
    for e in &live {
        ui.horizontal(|ui| {
            if ui
                .small_button("Undo")
                .on_hover_text("Undo this entry")
                .clicked()
            {
                studio.request_map_history_step(e.id, true);
            }
            ui.label(name(e));
        });
    }
    if !undone.is_empty() {
        ui.separator();
        ui.label(RichText::new("Undone").small());
        for e in &undone {
            ui.horizontal(|ui| {
                if ui
                    .small_button("Redo")
                    .on_hover_text("Redo this entry")
                    .clicked()
                {
                    studio.request_map_history_step(e.id, false);
                }
                ui.label(RichText::new(name(e)).weak());
            });
        }
    }
}

/// The History panel's sharing row (ADR-0014 Phase 2): whether Studio shares the map with
/// agents, the agents whose entries are in its history, and the same Share / Stop sharing
/// command as the Command Palette and `--share`.
#[cfg(not(target_family = "wasm"))]
fn draw_sharing_row(ui: &mut Ui, studio: &mut StudioState) {
    let sharing = studio.sharing_status();
    ui.horizontal_wrapped(|ui| {
        match &sharing {
            Some(s) => {
                let history = studio.shared_history();
                let mut agents: Vec<String> = history
                    .entries()
                    .chain(history.redo_entries())
                    .filter_map(|e| e.actor.map(str::to_owned))
                    .filter(|a| a != engine_scene::actor::STUDIO)
                    .collect();
                agents.sort();
                agents.dedup();
                let who = if agents.is_empty() {
                    String::new()
                } else {
                    format!(" · {}", agents.join(", "))
                };
                ui.label(RichText::new(format!("Sharing {}{who}", s.map)).small());
                if history.origin() != studio.undo.origin() {
                    let id = ("document.open", history.origin(), history.revision(), studio.undo.origin());
                    let expected = history.revision().to_string();
                    let path = studio.current_map_path();
                    ui.push_id(id, |ui| {
                        if ui.small_button("Share this map instead")
                            .on_hover_text(format!("Switch sharing to {path} and keep the current view."))
                            .clicked()
                        {
                            let _ = studio.share_map_instead(&path, &expected, false);
                        }
                    });
                }
            }
            None => {
                ui.label(RichText::new("Not shared with agents").small().weak());
            }
        }
        let (text, hover) = if sharing.is_some() {
            (
                "Stop sharing",
                "Agents are told the session has gone; their entries stay in this history.",
            )
        } else {
            (
                "Share with agents",
                "Agents on this computer that start patina-mcp --stdio on this project join this map.",
            )
        };
        if ui.small_button(text).on_hover_text(hover).clicked() {
            studio.execute_command_action(CommandAction::ToggleSharingWithAgents);
        }
    });
    if sharing.is_some() && studio.sharing_status().is_some() {
        let lease = studio.lease_info();
        let id = lease["lease_id"].as_str();
        // Tie the click to the observed lease. A replacement between press and release
        // must never turn a release into a break or break the next holder's lease.
        ui.push_id(("session_lease", id), |ui| {
            ui.horizontal_wrapped(|ui| {
                let (op, label) = if let Some(id) = id {
                    let holder = lease["holder"].as_str().unwrap_or_default();
                    let seconds = lease["expires_in_ms"]
                        .as_u64()
                        .unwrap_or_default()
                        .div_ceil(1000);
                    ui.small(format!("Lease #{id} · {holder} · {seconds}s remaining"));
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_secs(1));
                    if lease["mine"] == true {
                        ("release", "Release lease")
                    } else {
                        ("break", "Break lease")
                    }
                } else {
                    ("acquire", "Acquire lease")
                };
                if ui.small_button(label).clicked() {
                    let _ = studio.lease_command(op, id, false);
                }
            });
        });
    }
    ui.separator();
}

fn draw_console_panel(ui: &mut Ui, studio: &StudioState) {
    let p = palette_for(studio.theme);
    for entry in studio.console.iter().rev() {
        let col = match entry.level {
            LogLevel::Info => p.text_secondary,
            LogLevel::Warn => p.warning,
            LogLevel::Error => p.error,
        };
        ui.colored_label(col, &entry.text);
    }
}

// ---------------- Central Workspace: Viewport Toolbar + Stage + Hint Bar ----------------

fn draw_central_workspace(
    root_ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    viewport_tex_id: egui::TextureId,
    compact_width: bool,
) {
    let p = palette_for(studio.theme);
    let central_frame = Frame::NONE.fill(p.bg_canvas).inner_margin(Margin::ZERO);

    egui::CentralPanel::default()
        .frame(central_frame)
        .show(root_ui, |ui| {
            workspace::view_controls(ui, studio, ui_state, compact_width);
            let avail = ui.available_size();
            let ppp = ctx.pixels_per_point();
            // The panel's own size: the render target fits it to the device's texture limit
            // with one scale for both sides, so the drawn world matches the pointer's.
            let px_w = ((avail.x * ppp).round() as u32).max(64);
            let px_h = ((avail.y * ppp).round() as u32).max(64);
            ui_state.viewport_pixel_size = [px_w, px_h];

            if studio.pending_fit_to_map && avail.x > 120.0 && avail.y > 120.0 {
                studio.fit_camera_to_map(Vec2::new(avail.x, avail.y));
            }

            let map_id = Id::unique("patina_map_viewport_canvas");
            let map_has_focus = ctx.memory(|m| m.focused() == Some(map_id));
            let (rect, _) = ui.allocate_exact_size(avail, Sense::hover());
            let response = ui.interact(rect, map_id, Sense::click_and_drag());
            if map_has_focus {
                // The arrows move the tile cursor. Keep Tab and Escape for navigation.
                let arrows = ui.input(|i| {
                    [
                        Key::ArrowLeft,
                        Key::ArrowRight,
                        Key::ArrowUp,
                        Key::ArrowDown,
                    ]
                    .into_iter()
                    .any(|key| i.key_pressed(key))
                });
                ctx.memory_mut(|m| {
                    m.set_focus_lock_filter(
                        map_id,
                        egui::EventFilter {
                            horizontal_arrows: true,
                            vertical_arrows: true,
                            ..Default::default()
                        },
                    );
                    // A focus request from AccessKit takes effect one frame before
                    // the lock can be installed. Cancel that first pending move.
                    if arrows {
                        m.move_focus(egui::FocusDirection::None);
                    }
                });
            }
            if ui_state.request_map_keyboard_focus {
                ui_state.request_map_keyboard_focus = false;
                response.request_focus();
            }

            if studio.view_3d_active() && studio.pie.is_none() {
                ui_state.viewport_rect = Some(rect);
                let pointer_3d = response.hover_pos().or_else(|| {
                    ui_state
                        .dragging_prefab
                        .as_ref()
                        .and_then(|_| ctx.input(|i| i.pointer.latest_pos()))
                });
                ui_state.hovered_world_pos = pointer_3d.and_then(|hp| {
                    crate::gizmo3d_ui::project_pointer_to_2d_plane_in_3d_view(studio, rect, hp)
                });
                crate::gizmo3d_ui::draw_viewport_stage_3d(
                    ui, ctx, rect, &response, studio, ui_state,
                );
                game_menu_ui::draw(ui, rect, studio);
                return;
            }

            if document_space(&studio.doc) == Space::ThreeD && studio.pie.is_some() {
                ui_state.viewport_rect = Some(rect);
                ui_state.hovered_world_pos = None;
                ui_state.renderer3d_glb_target = None;
                ui_state.renderer3d_pixel_size =
                    [rect.width(), rect.height()].map(|s| f64::from(s) * f64::from(ppp));
                ui.painter()
                    .rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(18, 23, 29));
                if let Some(tex_id) = ui_state.renderer3d_tex_id {
                    ui.painter().image(
                        tex_id,
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::ZERO,
                    Stroke::new(2.0, p.copper),
                    StrokeKind::Inside,
                );
                let pill_text = if studio.comment_paused() {
                    format!(
                        "Play · Paused (F9) · Tick {} · 60 Hz",
                        studio.pie.as_ref().map_or(0, |pie| pie.world_tick)
                    )
                } else {
                    format!(
                        "Play · Tick {} · 60 Hz · Esc Stop",
                        studio.pie.as_ref().map_or(0, |pie| pie.world_tick)
                    )
                };
                let pill_pos = Pos2::new(rect.min.x + 12.0, rect.min.y + 12.0);
                let galley = ui.painter().layout_no_wrap(
                    pill_text,
                    egui::FontId::proportional(12.0),
                    p.text_primary,
                );
                let pill_rect =
                    Rect::from_min_size(pill_pos, galley.size() + egui::vec2(16.0, 10.0));
                ui.painter()
                    .rect_filled(pill_rect, CornerRadius::same(6), p.bg_overlay);
                ui.painter().rect_stroke(
                    pill_rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0, p.copper),
                    StrokeKind::Inside,
                );
                ui.painter()
                    .galley(pill_pos + egui::vec2(8.0, 5.0), galley, p.text_primary);
                return;
            }

            // Paint the offscreen wgpu render target directly into the Viewport rect!
            ui.painter().image(
                viewport_tex_id,
                rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );

            // 2 px border: copper while playing (`design-system.md` §6), focus colour when keyboard-focused!
            if studio.pie.is_some() {
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::ZERO,
                    Stroke::new(2.0, p.copper),
                    StrokeKind::Inside,
                );
            } else if response.has_focus() {
                ui.painter().rect_stroke(
                    rect.shrink(1.0),
                    CornerRadius::ZERO,
                    Stroke::new(2.0, p.focus),
                    StrokeKind::Inside,
                );
            }

            ui_state.viewport_rect = Some(rect);
            // Compute logical world coordinate under pointer (or fall back to keyboard cursor_tile)
            let vp_px_vec = Vec2::new(px_w as f32, px_h as f32);
            let ts = studio.doc.tile_size.max(1) as f32;
            let hovered = response.hover_pos().map(|hp| {
                let local = Vec2::new((hp.x - rect.min.x) * ppp, (hp.y - rect.min.y) * ppp);
                studio.camera().screen_to_world(local, vp_px_vec, ts)
            });
            // A view can be centred past the last cell; a point there has no cell to point
            // at or edit, and is never clamped to the grid's edge.
            let beyond_cells = hovered.is_some_and(|world| studio.world_to_tile(world).is_none());
            // A parked pointer must not move a keyboard cursor, including when returning
            // from another document. A fresh pointer movement or click takes over immediately.
            if let Some(world) = hovered
                && let Some(cell) = studio.world_to_tile(world)
                && ctx.input(|i| {
                    // The first pointer position after entering a window has
                    // zero delta. Use the move event so the brush preview and
                    // cursor still agree, without taking over on idle frames.
                    i.events
                        .iter()
                        .any(|event| matches!(event, egui::Event::PointerMoved(_)))
                        || i.pointer.any_down()
                        || i.pointer.any_click()
                })
            {
                studio.cursor_tile = cell;
            }
            let pointer_at_cursor = hovered
                .is_some_and(|world| studio.world_to_tile(world) == Some(studio.cursor_tile));
            ui_state.hovered_world_pos = if map_has_focus || response.has_focus() {
                // A pointer past the cells is still where it is, not at the keyboard cursor.
                hovered
                    .filter(|_| pointer_at_cursor || beyond_cells)
                    .or_else(|| Some(studio.cursor_cell_center()))
            } else {
                hovered
            };

            response.widget_info(|| {
                WidgetInfo::labeled(
                    Role::Canvas,
                    true,
                    format!(
                        "Map viewport ({}) — cell {}, {} on {}",
                        studio.doc.name,
                        studio.cursor_tile.x,
                        studio.cursor_tile.y,
                        studio.active_layer
                    ),
                )
            });
            // Viewport Pan (Middle-drag or Space + Left-drag) & Integer Wheel Zoom
            let space_held = ctx.input(|i| i.key_down(Key::Space));
            if response.hovered() {
                let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
                if scroll_y.abs() > 0.5 && studio.modal.is_none() && !studio.command_palette_open {
                    studio.step_zoom(if scroll_y > 0.0 { 1 } else { -1 });
                }
            }

            let is_panning = response.dragged_by(egui::PointerButton::Middle)
                || (space_held && response.dragged_by(egui::PointerButton::Primary));
            if is_panning {
                let delta_pts = response.drag_delta();
                let delta_world = Vec2::new(delta_pts.x * ppp, delta_pts.y * ppp)
                    / studio.camera().effective_px_scale();
                studio.pan_camera(-delta_world);
            } else if studio.modal.is_none()
                && !studio.command_palette_open
                && ui_state.dragging_prefab.is_none()
                && response.hovered()
                && let Some(world_pos) = ui_state.hovered_world_pos
            {
                if beyond_cells
                    && matches!(
                        studio.active_tool,
                        StudioTool::Brush | StudioTool::Eraser | StudioTool::Fill
                    )
                {
                    // Not the keyboard cursor's cell either: the pointer is elsewhere.
                    if response.clicked_by(egui::PointerButton::Primary)
                        || response.clicked_by(egui::PointerButton::Secondary)
                        || response.drag_started_by(egui::PointerButton::Primary)
                        || (studio.active_tool == StudioTool::Brush
                            && ctx.input(|i| i.modifiers.command && i.pointer.primary_released())
                            && studio.stamp_corner.take().is_some())
                    {
                        studio.last_error_banner = Some(crate::state::BEYOND_CELLS.into());
                    }
                } else {
                    handle_viewport_authoring_pointer(ctx, &response, studio, ui_state, world_pos);
                }
            }

            let map_focused_now = map_has_focus || response.has_focus();
            ui_state.draw_gizmos(ui, studio, rect, vp_px_vec, ppp);
            draw_viewport_overlays(
                ui,
                rect,
                vp_px_vec,
                ppp,
                studio,
                ui_state,
                map_focused_now,
                pointer_at_cursor,
            );
            game_menu_ui::draw(ui, rect, studio);
        });
}

/// The saved game and the temporary editor view offer the same reflected choices.
fn projection_options() -> impl Iterator<Item = (&'static str, GridProjection, &'static str)> {
    let variants = match engine_scene::metadata::GAME_PROJECTION.kind {
        FieldKind::Enum(variants) => variants,
        _ => &[],
    };
    variants.iter().filter_map(|&value| {
        let projection = GridProjection::try_from(value.to_owned()).ok()?;
        let label = match projection {
            GridProjection::Orthogonal => "Top down",
            GridProjection::Isometric2to1 => "Diamond isometric",
        };
        Some((value, projection, label))
    })
}

fn draw_game_projection_menu(ui: &mut Ui, studio: &mut StudioState) {
    let field = engine_scene::metadata::GAME_PROJECTION;
    ui.strong(field.label).on_hover_text(field.tooltip);
    ui.add_enabled_ui(studio.pie.is_none(), |ui| {
        for (value, projection, label) in projection_options() {
            let active = studio.game_projection() == projection;
            if ui
                .selectable_label(active, format!("Game · {label}"))
                .on_hover_text(field.tooltip)
                .clicked()
            {
                if !active {
                    studio.last_error_banner = studio
                        .set_scene_property(field.name, Some(json!(value)))
                        .err()
                        .map(|error| error.to_string());
                }
                ui.close();
            }
        }
    });
}

/// Shared by Map, the compact toolbar's More menu and the wide projection picker.
fn draw_projection_menu(ui: &mut Ui, studio: &mut StudioState) {
    use engine_scene::viewport::ViewportOp;

    let status = match studio.view_status() {
        Ok(status) => status,
        Err(error) => {
            studio.last_error_banner = Some(error.to_string());
            return;
        }
    };
    let mut choice = None;
    if document_space(&studio.doc) == Space::TwoD {
        ui.strong("Editor view only  (I)")
            .on_hover_text("Switch this tab's view independently of the saved game projection.");
        for (_, projection, label) in projection_options() {
            if ui
                .selectable_label(status.projection == projection, label)
                .on_hover_text("Press I in Edit mode to change this tab's view. The game projection stays the same.")
                .clicked()
            {
                choice = Some(ViewportOp::SetProjection { projection });
            }
        }
        ui.separator();
    }
    for (label, enabled, op) in [
        ("Undo view change", status.can_undo, ViewportOp::Undo {}),
        ("Redo view change", status.can_redo, ViewportOp::Redo {}),
    ] {
        if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
            choice = Some(op);
        }
    }
    if let Some(op) = choice {
        if let Err(error) = studio.apply_viewport(&[op], studio.view_revision(), false) {
            studio.last_error_banner = Some(error.to_string());
        }
        ui.close();
    }
}

fn handle_viewport_authoring_pointer(
    ctx: &egui::Context,
    response: &egui::Response,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    world_pos: Vec2,
) {
    let shift_held = ctx.input(|i| i.modifiers.shift);
    // The cell to edit, or why there is none.
    let cell_at = |studio: &mut StudioState| {
        let cell = studio.world_to_tile(world_pos);
        if cell.is_none() {
            studio.last_error_banner = Some(crate::state::BEYOND_CELLS.into());
        }
        cell
    };
    if studio.active_tool == StudioTool::Brush && ctx.input(|i| i.modifiers.command) {
        let Some(tile) = cell_at(studio) else {
            return;
        };
        if ctx.input(|i| i.pointer.primary_pressed()) {
            studio.stamp_corner = Some(tile);
        }
        if ctx.input(|i| i.pointer.primary_released())
            && let Some(corner) = studio.stamp_corner.take()
        {
            studio.last_error_banner = studio
                .copy_tile_stamp(corner, tile)
                .err()
                .map(|e| e.to_string());
        }
        return;
    }

    if shift_held && response.clicked_by(egui::PointerButton::Primary) {
        let pid = studio.selected_prefab_id.clone();
        if let Err(error) = studio.place_prefab_at(&pid, world_pos) {
            studio.last_error_banner = Some(error.to_string());
        }
        return;
    }

    match studio.active_tool {
        StudioTool::Brush => {
            if (response.clicked_by(egui::PointerButton::Primary)
                || response.dragged_by(egui::PointerButton::Primary))
                && let Some(tc) = cell_at(studio)
            {
                if ui_state.last_painted_tile != Some((tc.x, tc.y)) {
                    let grp = Some(
                        *ui_state
                            .active_pointer_group
                            .get_or_insert_with(|| studio.start_gesture()),
                    );
                    let _ = studio.paint_tile_at(tc, grp);
                    ui_state.last_painted_tile = Some((tc.x, tc.y));
                }
            } else if response.clicked_by(egui::PointerButton::Secondary)
                && let Some(tc) = cell_at(studio)
            {
                let grp = Some(studio.allocate_interaction_group());
                let _ = studio.erase_tile_at(tc, grp);
            }
        }
        StudioTool::Eraser => {
            if (response.clicked_by(egui::PointerButton::Primary)
                || response.dragged_by(egui::PointerButton::Primary))
                && let Some(tc) = cell_at(studio)
                && ui_state.last_painted_tile != Some((tc.x, tc.y))
            {
                let grp = Some(
                    *ui_state
                        .active_pointer_group
                        .get_or_insert_with(|| studio.start_gesture()),
                );
                let _ = studio.erase_tile_at(tc, grp);
                ui_state.last_painted_tile = Some((tc.x, tc.y));
            }
        }
        StudioTool::Fill => {
            if response.clicked_by(egui::PointerButton::Primary)
                && let Some(tc) = cell_at(studio)
            {
                let _ = studio.flood_fill_at(tc);
            }
        }
        StudioTool::Select => {
            if response.clicked_by(egui::PointerButton::Primary) {
                studio.select_entity(
                    studio.pick_entity_at(world_pos),
                    ctx.input(|i| i.modifiers.command),
                );
                if studio.selected_entity.is_some() && studio.ui_mode == UiMode::Simple {
                    studio.simple_tab = SimpleTab::Inspector;
                }
            }
        }
        StudioTool::Move => {
            if response.drag_started_by(egui::PointerButton::Primary) {
                // Egui reports a drag only after crossing the movement threshold.
                // Use the initial press so even a fast drag of a tall sprite keeps
                // the grabbed point under the cursor.
                let press = if studio.camera().projection == GridProjection::Isometric2to1 {
                    let delta = ctx.input(|i| {
                        i.pointer
                            .press_origin()
                            .zip(i.pointer.interact_pos())
                            .map_or(egui::Vec2::ZERO, |(start, now)| now - start)
                    });
                    let movement = Vec2::new(delta.x, delta.y) * ctx.pixels_per_point()
                        / studio.camera().effective_px_scale();
                    world_pos - studio.camera().projection.to_logical(movement)
                } else {
                    world_pos
                };
                if let Some(hit) = studio.pick_entity_at(press) {
                    if !studio.selected_entities().contains(&hit) {
                        studio.select_entity(Some(hit), false);
                    }
                    ui_state.drag_offset = studio
                        .resolve_effective_components(hit)
                        .map(|components| press - extract_xy(&components))
                        .unwrap_or_default();
                    ui_state.dragging_entity = Some(hit);
                } else if let Some(sel) = studio.selected_entity {
                    ui_state.drag_offset = Vec2::splat(studio.doc.tile_size.max(1) as f32 * 0.5);
                    ui_state.dragging_entity = Some(sel);
                }
            } else if response.clicked_by(egui::PointerButton::Primary)
                && let Some(hit) = studio.pick_entity_at(world_pos)
            {
                studio.select_entity(Some(hit), ctx.input(|i| i.modifiers.command));
            }

            if response.dragged_by(egui::PointerButton::Primary)
                && let Some(ent_id) = ui_state.dragging_entity
            {
                let grp = Some(
                    *ui_state
                        .active_pointer_group
                        .get_or_insert_with(|| studio.start_gesture()),
                );
                let ts = studio.doc.tile_size.max(1) as f32;
                let centered_target = if studio.camera().projection == GridProjection::Isometric2to1
                {
                    world_pos - ui_state.drag_offset
                } else {
                    world_pos - Vec2::splat(ts * 0.5)
                };
                let _ = studio.move_entity_to(ent_id, centered_target, grp);
            }
        }
        StudioTool::Rotate | StudioTool::Scale => {}
    }
}

#[expect(clippy::too_many_arguments)]
fn draw_viewport_overlays(
    ui: &mut Ui,
    rect: Rect,
    vp_px_vec: Vec2,
    ppp: f32,
    studio: &StudioState,
    ui_state: &StudioUiInteraction,
    map_has_focus: bool,
    pointer_inside: bool,
) {
    let p = palette_for(studio.theme);
    let ts = studio.doc.tile_size.max(1) as f32;

    if studio.pie.is_none() {
        for id in &studio.secondary_selection {
            if let Ok(data) = studio.resolve_effective_components(*id) {
                let pos = extract_xy(&data);
                let xy = studio.camera().world_to_screen(pos, vp_px_vec, ts) / ppp;
                ui.painter().circle_stroke(
                    rect.min + vec2(xy.x, xy.y),
                    6.0,
                    Stroke::new(2.0, p.accent),
                );
            }
        }
    }
    // 1. Selected entity floating name pill (`Rowan · Guide`) + X/Y lettered axis badges (`Select`/`Move` only)
    if studio.pie.is_none()
        && let Some(sel_id) = studio.selected_entity
        && let Some(rec) = studio.doc.entity(sel_id)
        && let Ok(res) = rec.resolve_components(&studio.registry, &studio.prefabs)
    {
        let pos = extract_xy(&res);
        let foot_world = if res.contains_key("engine.ldtk_entity")
            || res.contains_key(engine_scene::sprite_source::COMPONENT)
            || res.contains_key(engine_scene::sprite_source::TILE_COMPONENT)
        {
            pos
        } else {
            pos + engine_scene::starter::game_foot_offset(studio.camera().projection, ts)
        };
        let foot_px = studio.camera().world_to_screen(foot_world, vp_px_vec, ts);
        let foot_pt = Pos2::new(rect.min.x + foot_px.x / ppp, rect.min.y + foot_px.y / ppp);
        let sprite_h_pts = (67.0 * studio.camera().effective_px_scale() / ppp).clamp(28.0, 260.0);
        let tag_center = Pos2::new(foot_pt.x, foot_pt.y - sprite_h_pts - 14.0);
        if rect.shrink(16.0).contains(tag_center) {
            let nm = entity_short_name(&res);
            let role_sub = match rec.prefab.as_deref() {
                Some("npc.ranger") => "Guide",
                Some("npc.villager") => "Villager",
                Some("player.spawn") => "Spawn",
                _ => "Object",
            };
            let pill_text = format!("{nm}  {role_sub}");
            let pill_w = (pill_text.len() as f32 * 7.6 + 18.0).clamp(76.0, 180.0);
            let pill_rect = Rect::from_center_size(tag_center, vec2(pill_w, 22.0));
            ui.painter()
                .rect_filled(pill_rect, CornerRadius::same(11), p.accent);
            ui.painter().text(
                pill_rect.center(),
                egui::Align2::CENTER_CENTER,
                &pill_text,
                egui::FontId::proportional(12.5),
                p.text_on_accent,
            );

            if matches!(studio.active_tool, StudioTool::Select | StudioTool::Move) {
                let arm_pts =
                    (ts * 1.15 * studio.camera().effective_px_scale() / ppp).clamp(28.0, 120.0);
                let x_badge = Rect::from_center_size(
                    Pos2::new(foot_pt.x + arm_pts + 10.0, foot_pt.y),
                    vec2(18.0, 18.0),
                );
                ui.painter().rect_filled(
                    x_badge,
                    CornerRadius::same(5),
                    Color32::from_rgb(255, 138, 92),
                );
                ui.painter().text(
                    x_badge.center(),
                    egui::Align2::CENTER_CENTER,
                    "X",
                    egui::FontId::proportional(11.0),
                    Color32::from_rgb(26, 12, 5),
                );

                let y_badge = Rect::from_center_size(
                    Pos2::new(foot_pt.x, foot_pt.y + arm_pts + 10.0),
                    vec2(18.0, 18.0),
                );
                ui.painter().rect_filled(
                    y_badge,
                    CornerRadius::same(5),
                    Color32::from_rgb(92, 200, 255),
                );
                ui.painter().text(
                    y_badge.center(),
                    egui::Align2::CENTER_CENTER,
                    "Y",
                    egui::FontId::proportional(11.0),
                    Color32::from_rgb(4, 19, 28),
                );
            }
        }
    }

    // 2. Keyboard map focus badge + cell cursor label (`map-workspace-compact-dark.png`)
    if studio.pie.is_none() && map_has_focus {
        let kb_badge = Rect::from_min_size(rect.min + vec2(12.0, 12.0), vec2(188.0, 28.0));
        ui.painter().rect_filled(
            kb_badge,
            CornerRadius::same(7),
            Color32::from_rgba_unmultiplied(18, 22, 24, 232),
        );
        ui.painter().rect_stroke(
            kb_badge,
            CornerRadius::same(7),
            Stroke::new(1.0, p.focus),
            StrokeKind::Inside,
        );
        ui.painter().text(
            kb_badge.center(),
            egui::Align2::CENTER_CENTER,
            "Map has keyboard focus",
            egui::FontId::proportional(12.5),
            Color32::WHITE,
        );
    }

    // At high UI zoom the canvas can be smaller than the cell label's margins.
    // Skip just the label when there is no valid origin. An exact fit is valid.
    let label_origins =
        Rect::from_min_max(rect.min + vec2(12.0, 44.0), rect.max - vec2(220.0, 36.0));
    if studio.pie.is_none() && (map_has_focus || pointer_inside) && !label_origins.is_negative() {
        let tc = studio.cursor_tile;
        let cell_world = Vec2::new((tc.x as f32 + 1.0) * ts, tc.y as f32 * ts);
        let cell_px = studio.camera().world_to_screen(cell_world, vp_px_vec, ts);
        let anchor = label_origins.clamp(Pos2::new(
            rect.min.x + cell_px.x / ppp + 8.0,
            rect.min.y + cell_px.y / ppp - 12.0,
        ));
        let caption = if map_has_focus {
            let action = match studio.active_tool {
                StudioTool::Brush | StudioTool::Fill => "Enter paints",
                StudioTool::Eraser => "Enter erases",
                StudioTool::Select | StudioTool::Move | StudioTool::Rotate | StudioTool::Scale => {
                    "Enter places / selects"
                }
            };
            format!(
                "Cell {}, {} · {} · {action}",
                tc.x, tc.y, studio.active_layer
            )
        } else if matches!(studio.active_tool, StudioTool::Brush | StudioTool::Fill) {
            let tile_nm = STUDIO_TILE_PALETTE
                .iter()
                .find(|e| e.id == studio.selected_tile_id)
                .map(|e| e.name)
                .unwrap_or("Tile");
            format!("{tile_nm} -> {} {}, {}", studio.active_layer, tc.x, tc.y)
        } else {
            String::new()
        };

        if !caption.is_empty() {
            let cw = (caption.len() as f32 * 7.1 + 18.0).clamp(120.0, 260.0);
            let crect = Rect::from_min_size(anchor, vec2(cw, 24.0));
            ui.painter().rect_filled(
                crect,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(16, 20, 22, 232),
            );
            ui.painter().rect_stroke(
                crect,
                CornerRadius::same(6),
                Stroke::new(1.0, p.border_control),
                StrokeKind::Inside,
            );
            ui.painter().text(
                crect.center(),
                egui::Align2::CENTER_CENTER,
                &caption,
                egui::FontId::proportional(12.0),
                Color32::from_rgb(236, 239, 239),
            );
        }
    }

    // 3. Map dimensions & the game's camera view caption below painted bounds (when visible)
    if studio.pie.is_none() {
        let (bmin, bmax) = studio.painted_map_tile_bounds();
        // Inclusive spans and the far edge can pass the i32 range, so widen first.
        let (lo, hi) = (bmin.as_i64vec2(), bmax.as_i64vec2());
        let w_tiles = (hi.x - lo.x + 1).max(1);
        let h_tiles = (hi.y - lo.y + 1).max(1);
        // On a diamond the lower-left world corner is the left tip.
        // The lower-right corner gives the bottom edge in both projections.
        let far = hi + glam::I64Vec2::ONE;
        let project = |corner: glam::I64Vec2| {
            studio
                .camera()
                .world_to_screen(corner.as_vec2() * ts, vp_px_vec, ts)
        };
        let left = project(glam::I64Vec2::new(lo.x, far.y));
        let bottom = project(far);
        let cap_pos = Pos2::new(
            rect.min.x + left.x / ppp,
            rect.min.y + bottom.y / ppp + 10.0,
        );
        if rect.shrink(8.0).contains(cap_pos) {
            ui.painter().text(
                cap_pos,
                egui::Align2::LEFT_CENTER,
                format!(
                    "{} · {w_tiles} × {h_tiles} tiles · camera frame {} × {}",
                    studio
                        .doc
                        .name
                        .strip_suffix(" Sample")
                        .unwrap_or(&studio.doc.name),
                    crate::state::GAME_VIEW_PX.x,
                    crate::state::GAME_VIEW_PX.y,
                ),
                egui::FontId::proportional(11.5),
                p.text_tertiary,
            );
        }
    }

    // 4. Dragging prefab drop indicator + Play-In-Editor live status & dialogue box
    if let Some(pid) = &ui_state.dragging_prefab {
        let drop_rect = Rect::from_center_size(
            Pos2::new(rect.center().x, rect.min.y + 26.0),
            vec2(260.0, 28.0),
        );
        ui.painter()
            .rect_filled(drop_rect, CornerRadius::same(7), p.bg_selected);
        ui.painter().rect_stroke(
            drop_rect,
            CornerRadius::same(7),
            Stroke::new(1.5, p.accent),
            StrokeKind::Inside,
        );
        ui.painter().text(
            drop_rect.center(),
            egui::Align2::CENTER_CENTER,
            format!("Release on map to place `{pid}`"),
            egui::FontId::proportional(12.5),
            p.accent_text,
        );
    }

    if let Some(pie) = &studio.pie {
        let fork_us = pie.session.fork_duration_us;
        let discarded = pie.discarded_edit_notice.clone();
        let interaction = pie.active_interaction.clone();
        let menu_hint = if pie.game_menu.is_some() {
            " · F1 game menu"
        } else {
            ""
        };

        let top_banner = Rect::from_min_size(
            Pos2::new(rect.min.x + 12.0, rect.min.y + 12.0),
            vec2((rect.width() - 24.0).clamp(240.0, 560.0), 34.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(top_banner), |ui| {
            Frame::popup(ui.style())
                .fill(Color32::from_rgba_unmultiplied(24, 20, 18, 236))
                .stroke(Stroke::new(1.5, p.copper))
                .inner_margin(Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "Playing isolated preview ({fork_us} µs fork) · Esc or Stop returns to editor{menu_hint}"
                        ))
                        .strong()
                        .size(12.5)
                        .color(p.copper_text),
                    );
                    if let Some(warn) = discarded {
                        ui.colored_label(p.warning, warn);
                    }
                });
        });

        if let Some((speaker, text)) = interaction {
            let dlg_w = (rect.width() - 48.0).clamp(240.0, 520.0);
            let dlg_rect = Rect::from_min_size(
                Pos2::new(rect.center().x - dlg_w * 0.5, rect.max.y - 92.0),
                vec2(dlg_w, 74.0),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(dlg_rect), |ui| {
                Frame::popup(ui.style())
                    .fill(Color32::from_rgba_unmultiplied(20, 24, 27, 246))
                    .stroke(Stroke::new(2.0, p.copper))
                    .inner_margin(Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(&speaker)
                                .strong()
                                .color(p.copper_text)
                                .size(14.5),
                        );
                        ui.label(RichText::new(&text).color(Color32::WHITE).size(14.0));
                    });
            });
        }
    }
}

// ---------------- Crisp Vector Icons (Zero Missing-Glyph Tofu) ----------------

fn paint_eye_icon(painter: &egui::Painter, center: Pos2, open: bool, col: Color32) {
    let st = Stroke::new(1.5, col);
    let l = Pos2::new(center.x - 6.5, center.y);
    let r = Pos2::new(center.x + 6.5, center.y);
    let t = Pos2::new(center.x, center.y - 4.0);
    let b = Pos2::new(center.x, center.y + 4.0);
    painter.line_segment([l, t], st);
    painter.line_segment([t, r], st);
    painter.line_segment([l, b], st);
    painter.line_segment([b, r], st);
    if open {
        painter.circle_filled(center, 2.0, col);
    } else {
        painter.line_segment(
            [
                Pos2::new(center.x - 6.0, center.y + 5.0),
                Pos2::new(center.x + 6.0, center.y - 5.0),
            ],
            st,
        );
    }
}

fn paint_lock_icon(painter: &egui::Painter, center: Pos2, locked: bool, col: Color32) {
    let st = Stroke::new(1.5, col);
    let body = Rect::from_center_size(Pos2::new(center.x, center.y + 2.5), vec2(10.0, 7.5));
    painter.rect_stroke(body, CornerRadius::same(2), st, StrokeKind::Inside);
    let shackle_top = Pos2::new(center.x, center.y - 5.0);
    painter.line_segment(
        [
            Pos2::new(center.x - 3.0, body.min.y),
            Pos2::new(center.x - 3.0, shackle_top.y),
        ],
        st,
    );
    painter.line_segment(
        [
            Pos2::new(center.x - 3.0, shackle_top.y),
            Pos2::new(center.x + 3.0, shackle_top.y),
        ],
        st,
    );
    if locked {
        painter.line_segment(
            [
                Pos2::new(center.x + 3.0, shackle_top.y),
                Pos2::new(center.x + 3.0, body.min.y),
            ],
            st,
        );
    }
}

// ---------------- Searchable Command Palette (Ctrl+P) ----------------

fn set_command_palette(studio: &mut StudioState, open: bool) {
    studio.set_workspace(engine_scene::viewport::studio::StudioPatch {
        command_palette: Some(open),
        ..Default::default()
    });
}

fn draw_command_palette(
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
) {
    if !studio.command_palette_open {
        return;
    }
    ui_state.visible_panels.push("command_palette");

    let submit = ctx.input(|i| i.key_pressed(Key::Enter));
    let mut chosen_action: Option<CommandAction> = None;
    let mut close_palette = false;

    egui::Window::new("Patina Studio Command Palette")
        .id(Id::unique("patina_cmd_palette"))
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_TOP, [0.0, 68.0])
        .fixed_size([500.0, 330.0])
        .show(ctx, |ui| {
            let edit_resp = ui.add(
                egui::TextEdit::singleline(&mut studio.command_palette_query)
                    .hint_text(
                        "Type a command, tool, or layer (e.g. 'play', 'import ldtk', 'save')...",
                    )
                    .desired_width(f32::INFINITY),
            );
            if studio.command_palette_just_opened {
                edit_resp.request_focus();
                studio.command_palette_just_opened = false;
            }
            if edit_resp.changed() {
                studio.command_palette_selected = 0;
            }

            let q = studio.command_palette_query.trim().to_ascii_lowercase();
            let matches: Vec<_> = STUDIO_COMMANDS
                .iter()
                .filter(|c| {
                    !(c.action.needs_2d_map() && document_space(&studio.doc) == Space::ThreeD)
                })
                .filter(|c| {
                    q.is_empty()
                        || c.label.to_ascii_lowercase().contains(&q)
                        || c.category.to_ascii_lowercase().contains(&q)
                        || c.shortcut.to_ascii_lowercase().contains(&q)
                })
                .collect();

            if !matches.is_empty() {
                studio.command_palette_selected =
                    studio.command_palette_selected.min(matches.len() - 1);
                if ctx.input(|i| i.key_pressed(Key::ArrowDown)) {
                    studio.command_palette_selected =
                        (studio.command_palette_selected + 1) % matches.len();
                } else if ctx.input(|i| i.key_pressed(Key::ArrowUp)) {
                    studio.command_palette_selected = studio
                        .command_palette_selected
                        .checked_sub(1)
                        .unwrap_or(matches.len() - 1);
                }
            }

            if submit
                && (edit_resp.has_focus() || edit_resp.lost_focus())
                && let Some(sel) = matches.get(studio.command_palette_selected)
            {
                chosen_action = Some(sel.action);
            }

            ui.separator();
            egui::ScrollArea::vertical()
                .max_height(240.0)
                .show(ui, |ui| {
                    for (idx, entry) in matches.iter().enumerate() {
                        ui.horizontal(|ui| {
                            let label = format!("[{}]  {}", entry.category, entry.label);
                            let r =
                                ui.selectable_label(studio.command_palette_selected == idx, label);
                            paint_focus_ring(ui, &r, studio.theme);
                            if r.clicked() {
                                chosen_action = Some(entry.action);
                            }
                            if !entry.shortcut.is_empty() {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.monospace(entry.shortcut);
                                });
                            }
                        });
                    }
                });

            ui.separator();
            let cancel_r = ui.button("Cancel (Esc)");
            paint_focus_ring(ui, &cancel_r, studio.theme);
            if cancel_r.clicked() {
                close_palette = true;
            }
        });

    if let Some(action @ (CommandAction::FindProjectFile | CommandAction::ToggleProjectFiles)) =
        chosen_action
    {
        focus_files(ctx, studio, action);
        return;
    }
    if close_palette || chosen_action.is_some() {
        set_command_palette(studio, false);
        if studio.command_palette_open {
            // A lease or gesture refused the close. Keep the query and selection intact.
            return;
        }
    }
    if let Some(act) = chosen_action {
        if act == CommandAction::TogglePlayStop && studio.pie.is_none() {
            ui_state.focused_before_play = ctx.memory(|m| m.focused());
        } else if matches!(
            act,
            CommandAction::OpenStartScreen | CommandAction::ShowControlsHelp
        ) {
            ui_state.focused_before_modal = ctx.memory(|m| m.focused());
        }
        studio.execute_command_action(act);
    }
}

// ---------------- Cancel-Safe & Dirty-Protected Modals ----------------

fn draw_active_modal(
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
) {
    let Some(modal_clone) = studio.modal.clone() else {
        return;
    };

    match modal_clone {
        StudioModal::UnsavedChangesPrompt { ref pending } => {
            let action_desc = match pending {
                PendingDestructiveAction::OpenSample => "opening Meadowbrook Sample",
                PendingDestructiveAction::OpenTrialTemplate => "opening Trial Courtyard template",
                PendingDestructiveAction::OpenApproachTemplate => "opening Approach Road template",
                PendingDestructiveAction::OpenSupplyTemplate => {
                    "opening Supply Waystation template"
                }
                PendingDestructiveAction::OpenRosterTemplate => "opening Roster Gate template",
                PendingDestructiveAction::OpenDigestTemplate => "opening Reconnect Digest template",
                PendingDestructiveAction::OpenErrandTemplate => {
                    "opening Errand Notice Board template"
                }
                PendingDestructiveAction::OpenPracticeTrialTemplate => {
                    "opening Practice Trial template"
                }
                PendingDestructiveAction::NewScene { .. } => "creating a new scene",
                PendingDestructiveAction::OpenScene { .. } => "opening another scene file",
                PendingDestructiveAction::ImportLdtk { .. } => "importing an LDtk level",
                PendingDestructiveAction::RecoverAutosave => "recovering the crash autosave",
                PendingDestructiveAction::OpenProject { .. } => "opening another project",
                PendingDestructiveAction::NewProject { .. } => "creating a new project",
                PendingDestructiveAction::CloseWindow => "closing Patina Studio",
            };
            egui::Window::new("Unsaved Changes")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .fixed_size([460.0, 190.0])
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "The project has unsaved edits. Save before {action_desc}?"
                        ))
                        .strong(),
                    );
                    if let Some(ref err) = studio.last_error_banner {
                        ui.colored_label(ALERT_CORAL, err);
                    }
                    ui.add_space(12.0);
                    ui.horizontal_wrapped(|ui| {
                        let save_btn = egui::Button::new(
                            RichText::new("Save & Continue")
                                .strong()
                                .color(Color32::from_rgb(10, 26, 20)),
                        )
                        .fill(PLAY_EMERALD);
                        let s_r = ui.add(save_btn);
                        paint_focus_ring(ui, &s_r, studio.theme);
                        let recovering =
                            matches!(pending, PendingDestructiveAction::RecoverAutosave);
                        if s_r.clicked() && (recovering || !studio.has_open_workspace()) {
                            // Recovery saves only the map being replaced; unrooted sessions open
                            // the New Project save-current dialog before writing any files.
                            let _ = studio.confirm_save_and_continue();
                        } else if s_r.clicked() {
                            // Panel drafts first: if one cannot be saved, nothing is closed.
                            match ui_state.save_unsaved_drafts(studio) {
                                Ok(()) => {
                                    let _ = studio.confirm_save_and_continue();
                                }
                                Err(error) => {
                                    studio.last_error_banner =
                                        Some(format!("Save failed: {error}"));
                                }
                            }
                        }
                        let d_r =
                            ui.button(RichText::new("Discard Unsaved Changes").color(ALERT_CORAL));
                        paint_focus_ring(ui, &d_r, studio.theme);
                        // A failed open leaves the prompt and the current map in place.
                        if d_r.clicked()
                            && studio.confirm_discard_and_continue().is_ok()
                            && !recovering
                        {
                            ui_state.discard_unsaved_drafts(studio);
                        }
                        let c_r = ui.button("Cancel (Keep Editing)");
                        paint_focus_ring(ui, &c_r, studio.theme);
                        if c_r.clicked() {
                            studio.cancel_modal();
                        }
                    });
                });
        }

        StudioModal::StartScreen => {}

        StudioModal::OpenScene { mut input_path } => {
            egui::Window::new("Open Scene (*.scene.json)")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .fixed_size([450.0, 195.0])
                .show(ctx, |ui| {
                    ui.label("Scene file path:");
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut input_path)
                                .desired_width(f32::INFINITY),
                        )
                        .changed()
                    {
                        studio.modal = Some(StudioModal::OpenScene {
                            input_path: input_path.clone(),
                        });
                    }

                    if let Some(entries) = studio
                        .files
                        .project_root
                        .as_ref()
                        .and_then(|root| std::fs::read_dir(root.join("scenes")).ok())
                    {
                        ui.add_space(4.0);
                        ui.label(RichText::new("Discovered scenes:").small());
                        for e in entries.flatten() {
                            let p = e.path();
                            if engine_scene::project_path::has_scene_json_ext(&p)
                                && ui.small_button(p.display().to_string()).clicked()
                            {
                                input_path = p.display().to_string();
                                studio.modal = Some(StudioModal::OpenScene {
                                    input_path: input_path.clone(),
                                });
                            }
                        }
                    }

                    if let Some(ref err) = studio.last_error_banner {
                        ui.colored_label(ALERT_CORAL, err);
                    }
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let o_r = ui.button(RichText::new("Open Scene").strong());
                        paint_focus_ring(ui, &o_r, studio.theme);
                        if o_r.clicked() {
                            let _ = studio.request_open_scene(input_path.clone());
                        }
                        let c_r = ui.button("Cancel (Preserve Current Scene)");
                        paint_focus_ring(ui, &c_r, studio.theme);
                        if c_r.clicked() {
                            studio.cancel_modal();
                        }
                    });
                });
        }

        StudioModal::ImportLdtk {
            mut input_path,
            mut level_name,
        } => {
            egui::Window::new("Import LDtk Level (*.ldtk → *.scene.json)")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .fixed_size([470.0, 230.0])
                .show(ctx, |ui| {
                    ui.label("LDtk project file (*.ldtk):");
                    let c_path = ui
                        .add(
                            egui::TextEdit::singleline(&mut input_path)
                                .hint_text("e.g. maps/village.ldtk")
                                .desired_width(f32::INFINITY),
                        )
                        .changed();
                    ui.add_space(4.0);
                    ui.label("Level identifier (optional — leave blank for first level):");
                    let c_lvl = ui
                        .add(
                            egui::TextEdit::singleline(&mut level_name)
                                .hint_text("e.g. Level_0 or Meadow")
                                .desired_width(f32::INFINITY),
                        )
                        .changed();
                    if c_path || c_lvl {
                        studio.modal = Some(StudioModal::ImportLdtk {
                            input_path: input_path.clone(),
                            level_name: level_name.clone(),
                        });
                    }
                    if let Some(ref err) = studio.last_error_banner {
                        ui.colored_label(ALERT_CORAL, err);
                    }
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let imp_r = ui.button(RichText::new("Import Level").strong());
                        paint_focus_ring(ui, &imp_r, studio.theme);
                        if imp_r.clicked() {
                            let lvl = if level_name.trim().is_empty() {
                                None
                            } else {
                                Some(level_name.clone())
                            };
                            let _ = studio.request_import_ldtk(input_path.clone(), lvl);
                        }
                        let c_r = ui.button("Cancel (Preserve Current Scene)");
                        paint_focus_ring(ui, &c_r, studio.theme);
                        if c_r.clicked() {
                            studio.cancel_modal();
                        }
                    });
                });
        }

        StudioModal::SaveSceneAs { mut input_path } => {
            egui::Window::new("Save Scene As (*.scene.json)")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .fixed_size([450.0, 175.0])
                .show(ctx, |ui| {
                    ui.label("Destination *.scene.json path:");
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut input_path)
                                .desired_width(f32::INFINITY),
                        )
                        .changed()
                    {
                        studio.modal = Some(StudioModal::SaveSceneAs {
                            input_path: input_path.clone(),
                        });
                    }
                    if let Some(ref err) = studio.last_error_banner {
                        ui.colored_label(ALERT_CORAL, err);
                    }
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let s_r = ui.button(RichText::new("Save Scene").strong());
                        paint_focus_ring(ui, &s_r, studio.theme);
                        if s_r.clicked() {
                            let _ = studio.save_scene_to(std::path::Path::new(input_path.trim()));
                        }
                        let c_r = ui.button("Cancel");
                        paint_focus_ring(ui, &c_r, studio.theme);
                        if c_r.clicked() {
                            studio.cancel_modal();
                        }
                    });
                });
        }

        StudioModal::NewScene {
            mut space,
            mut name,
            mut tile_size,
            refused,
        } => {
            egui::Window::new("New Scene from Template")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .fixed_size([410.0, 180.0])
                .show(ctx, |ui| {
                    ui.label("Scene title:");
                    let c1 = ui.text_edit_singleline(&mut name).changed();
                    if let Some(refused) = &refused {
                        ui.colored_label(ui.visuals().error_fg_color, refused);
                    }
                    let kind = ui
                        .horizontal(|ui| {
                            let flat = ui.radio_value(&mut space, Space::TwoD, "2D");
                            let deep = ui.radio_value(&mut space, Space::ThreeD, "3D");
                            flat.changed() || deep.changed()
                        })
                        .inner;
                    ui.horizontal(|ui| {
                        let (c2, c3) = if space == Space::TwoD {
                            ui.label("Logical Tile Size:");
                            let c2 = ui
                                .selectable_value(&mut tile_size, 32, "32 px (Default)")
                                .changed();
                            (
                                c2,
                                ui.selectable_value(&mut tile_size, 64, "64 px").changed(),
                            )
                        } else {
                            ui.label("Starts with a camera, a light and a box.");
                            (false, false)
                        };
                        if c1 || c2 || c3 || kind {
                            // A new name, kind or size clears the refusal until the next try.
                            studio.modal = Some(StudioModal::NewScene {
                                space,
                                name: name.clone(),
                                tile_size,
                                refused: None,
                            });
                        }
                    });
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let cr_r = ui.button(RichText::new("Create Scene").strong());
                        paint_focus_ring(ui, &cr_r, studio.theme);
                        if cr_r.clicked() {
                            studio.request_new_scene_in(space, name, tile_size);
                        }
                        let c_r = ui.button("Cancel (Preserve Current Scene)");
                        paint_focus_ring(ui, &c_r, studio.theme);
                        if c_r.clicked() {
                            studio.cancel_modal();
                        }
                    });
                });
        }

        StudioModal::ControlsHelp => {
            egui::Window::new("Patina Studio — Controls & Quick Tour")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .fixed_size([540.0, 420.0])
                .show(ctx, |ui| {
                    egui::Grid::new("controls_help_grid")
                        .num_columns(2)
                        .striped(true)
                        .spacing([18.0, 6.0])
                        .show(ui, |ui| {
                            for (keys, desc) in [
                                ("Middle-Drag / Space+Drag", "Pan Viewport camera"),
                                ("Mouse Wheel", "Zoom Viewport in crisp integer steps"),
                                (
                                    "Arrow Keys + Enter",
                                    "Move cell cursor & paint/place (when Map focused)",
                                ),
                                ("B / E / G", "Tile Brush / Eraser / Flood Fill"),
                                ("1 – 8", "Select Tile Palette swatch"),
                                (
                                    "Alt+1 / Alt+2 / Alt+3",
                                    "Switch Ground / Decor / Collision layer",
                                ),
                                ("V / W / Alt+S", "Select / Move entity / Toggle Grid Snap"),
                                (
                                    "I / F4 / F11",
                                    "Toggle Isometric / Simple-Advanced / Focus View",
                                ),
                                (
                                    "Ctrl+Z / Ctrl+Y / Ctrl+S",
                                    "Undo / Redo / Save *.scene.json",
                                ),
                                ("Ctrl+Shift+I / Ctrl+F1", "Import LDtk Level / Search Help"),
                                (
                                    "F5 / Esc / Ctrl+P",
                                    "Play-In-Editor / Stop / Command Palette",
                                ),
                            ] {
                                ui.monospace(RichText::new(keys).color(PATINA_TEAL));
                                ui.label(desc);
                                ui.end_row();
                            }
                        });

                    ui.add_space(8.0);
                    let steps = studio.first_steps().clone();
                    egui::CollapsingHeader::new(format!("First steps ({}/7)", steps.completed()))
                        .default_open(false)
                        .show(ui, |ui| {
                            first_steps::list(ui, &steps, studio.theme);
                        });

                    ui.add_space(10.0);
                    let cl_r = ui.button("Close (Esc)");
                    paint_focus_ring(ui, &cl_r, studio.theme);
                    if cl_r.clicked() {
                        let reopen_start = (ui_state.return_to_start_screen
                            || studio.should_return_to_welcome())
                            && !studio.has_open_workspace();
                        studio.cancel_modal();
                        if reopen_start {
                            ui_state.return_to_start_screen = false;
                            studio.open_modal(StudioModal::StartScreen);
                        }
                    }
                });
        }
    }
}

/// Renders the standalone `640x360` `1x` (and HD-scalable) **"While You Were Away" Reconnect Digest**
/// banner + unified 5-section card stack over the live pixel-art game viewport (`T-101` §7 & `T-104` `#845`).
fn draw_reconnect_digest_game_frame_preview(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    viewport_tex_id: egui::TextureId,
) {
    let p = palette_for(studio.theme);
    let rect = root_ui.available_rect_before_wrap();
    let ppp = root_ui.ctx().pixels_per_point().max(1.0);
    ui_state.viewport_pixel_size = [
        ((rect.width() * ppp).round() as u32).max(64),
        ((rect.height() * ppp).round() as u32).max(64),
    ];
    studio.focus_camera(glam::Vec2::ZERO);

    egui::CentralPanel::default()
        .frame(Frame::NONE.fill(p.bg_app))
        .show(root_ui, |ui| {
            let full = ui.available_rect_before_wrap();
            ui.painter().image(
                viewport_tex_id,
                full,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
            // Subtle backdrop dim over the pixel-art scene
            ui.painter().rect_filled(
                full,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(10, 14, 16, 156),
            );

            let pad_x = 14.0;
            let banner_r = Rect::from_min_max(
                Pos2::new(full.min.x + pad_x, full.min.y + 10.0),
                Pos2::new(full.max.x - pad_x, full.min.y + 42.0),
            );
            ui.painter().rect_filled(
                banner_r,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(20, 25, 28, 248),
            );
            ui.painter().rect_stroke(
                banner_r,
                CornerRadius::same(6),
                Stroke::new(1.0, p.copper),
                StrokeKind::Inside,
            );
            let stripe_r = Rect::from_min_max(
                banner_r.min,
                Pos2::new(banner_r.min.x + 5.0, banner_r.max.y),
            );
            ui.painter()
                .rect_filled(stripe_r, CornerRadius::same(6), p.copper);
            ui.painter().text(
                Pos2::new(banner_r.min.x + 13.0, banner_r.center().y),
                egui::Align2::LEFT_CENTER,
                "While You Were Away",
                egui::FontId::proportional(13.5),
                p.text_primary,
            );
            ui.painter().text(
                Pos2::new(banner_r.min.x + 168.0, banner_r.center().y),
                egui::Align2::LEFT_CENTER,
                "Meadowbrook  |  Welcome back to the village square.",
                egui::FontId::proportional(11.0),
                p.text_secondary,
            );

            // Unified 5-section digest panel (`alpha = 245/255 = 96.1% >= 92%` so sprites never ghost behind text)
            let card_r = Rect::from_min_max(
                Pos2::new(full.min.x + pad_x, full.min.y + 48.0),
                Pos2::new(full.max.x - pad_x, full.max.y - 12.0),
            );
            ui.painter().rect_filled(
                card_r,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(18, 22, 25, 245),
            );
            ui.painter().rect_stroke(
                card_r,
                CornerRadius::same(7),
                Stroke::new(1.0, p.border_default),
                StrokeKind::Inside,
            );

            // Exact-ID search strip at top of panel
            let search_r = Rect::from_min_max(
                Pos2::new(card_r.min.x + 10.0, card_r.min.y + 8.0),
                Pos2::new(card_r.max.x - 10.0, card_r.min.y + 32.0),
            );
            ui.painter()
                .rect_filled(search_r, CornerRadius::same(5), p.bg_raised);
            ui.painter().rect_stroke(
                search_r,
                CornerRadius::same(5),
                Stroke::new(1.0, p.border_subtle),
                StrokeKind::Inside,
            );
            ui.painter().text(
                Pos2::new(search_r.min.x + 8.0, search_r.center().y),
                egui::Align2::LEFT_CENTER,
                "Exact ID search: #101  ·  0 flags, 0 rewards, 0 unlocks on view",
                egui::FontId::proportional(10.5),
                p.text_tertiary,
            );

            let rows: [(&str, &str, Color32); 4] = [
                (
                    "1. Needs You",
                    "#101 Oldest request waiting  ·  #102 Second request waiting",
                    p.copper_text,
                ),
                (
                    "2. Mentions",
                    "Direct reply on thread #101 (Trail opens without moving cursor)",
                    p.accent_text,
                ),
                (
                    "3. Progress",
                    "Bridge repair delivery finished.",
                    p.text_primary,
                ),
                (
                    "4. World (5/5)",
                    "Notice board · Creek ford · South orchard · Mill wheel · East bridge",
                    p.text_secondary,
                ),
            ];

            let card_gap = 6.0;
            let mut y = search_r.max.y + card_gap;
            for (sec, detail, badge_col) in rows {
                let row_r = Rect::from_min_max(
                    Pos2::new(card_r.min.x + 10.0, y),
                    Pos2::new(card_r.max.x - 10.0, y + 44.0),
                );
                ui.painter()
                    .rect_filled(row_r, CornerRadius::same(5), p.bg_panel);
                ui.painter().rect_stroke(
                    row_r,
                    CornerRadius::same(5),
                    Stroke::new(1.0, p.border_subtle),
                    StrokeKind::Inside,
                );
                ui.painter().text(
                    Pos2::new(row_r.min.x + 8.0, row_r.min.y + 14.0),
                    egui::Align2::LEFT_CENTER,
                    sec,
                    egui::FontId::proportional(11.5),
                    badge_col,
                );
                ui.painter().text(
                    Pos2::new(row_r.min.x + 8.0, row_r.min.y + 30.0),
                    egui::Align2::LEFT_CENTER,
                    detail,
                    egui::FontId::proportional(10.5),
                    p.text_secondary,
                );
                y += 44.0 + card_gap;
            }

            // Section 5 (`"5. Resume"`) rendered as a unified card matching Sections 1-4,
            // with the `"Back to where I left off"` button enclosed directly inside it (`#845`)!
            let sec5_r = Rect::from_min_max(
                Pos2::new(card_r.min.x + 10.0, y),
                Pos2::new(card_r.max.x - 10.0, y + 50.0),
            );
            ui.painter()
                .rect_filled(sec5_r, CornerRadius::same(5), p.bg_panel);
            ui.painter().rect_stroke(
                sec5_r,
                CornerRadius::same(5),
                Stroke::new(1.0, p.border_subtle),
                StrokeKind::Inside,
            );
            ui.painter().text(
                Pos2::new(sec5_r.min.x + 8.0, sec5_r.min.y + 16.0),
                egui::Align2::LEFT_CENTER,
                "5. Resume",
                egui::FontId::proportional(11.5),
                p.copper_text,
            );
            ui.painter().text(
                Pos2::new(sec5_r.min.x + 8.0, sec5_r.min.y + 34.0),
                egui::Align2::LEFT_CENTER,
                "Resume target: Village Square Bench (once)",
                egui::FontId::proportional(10.5),
                p.text_secondary,
            );

            let resume_r = Rect::from_min_max(
                Pos2::new(sec5_r.max.x - 196.0, sec5_r.min.y + 9.0),
                Pos2::new(sec5_r.max.x - 10.0, sec5_r.max.y - 9.0),
            );
            ui.painter()
                .rect_filled(resume_r, CornerRadius::same(6), p.copper);
            ui.painter().text(
                resume_r.center(),
                egui::Align2::CENTER_CENTER,
                "Back to where I left off",
                egui::FontId::proportional(11.5),
                Color32::WHITE,
            );
        });
}

#[cfg(test)]
mod reflected_json_tests;
#[cfg(all(test, not(target_family = "wasm")))]
mod scene_3d_tests;
#[cfg(test)]
pub(crate) mod viewport_tests;

#[cfg(test)]
pub(crate) mod place_browser_tests {
    use super::*;

    /// A copy of the bundled Meadowbrook template.
    fn meadowbrook() -> tempfile::TempDir {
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
        let project = tempfile::tempdir().unwrap();
        copy(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tools/distribution/templates/Meadowbrook"),
            project.path(),
        );
        project
    }

    /// Draws the Place browser once, headless, and returns the prefabs it lists, by their
    /// accessible names.
    fn drawn(studio: &mut StudioState) -> Vec<String> {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut ui_state = StudioUiInteraction::new();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            draw_prefab_browser(ui, studio, &mut ui_state, egui::TextureId::default());
        });
        out.textures_delta.clear();
        let mut names: Vec<String> = out
            .platform_output
            .accesskit_update
            .map(|update| {
                update
                    .nodes
                    .iter()
                    .filter_map(|(_, node)| node.label())
                    .filter(|label| label.starts_with("Prefab "))
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
    }

    /// Opening a different project draws the Place browser as a fresh session opening it does,
    /// even after a category was chosen in the previous project. It used to keep the category,
    /// so the new project's browser listed only that category's prefabs (two of the
    /// sample-assets project's eight for Props). Within one project, the chosen category still
    /// draws only its prefabs.
    #[test]
    fn the_place_browser_lists_a_project_opened_second_as_a_fresh_session_does() {
        let a = meadowbrook();
        let b = meadowbrook();
        let mut fresh = StudioState::new_with_sample();
        fresh.open_project_directory(b.path()).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(a.path()).unwrap();
        let all = drawn(&mut studio);
        studio.place_category_filter = "Props".to_owned();
        let props = drawn(&mut studio);
        assert!(
            !props.is_empty() && props.len() < all.len(),
            "within one project: {props:?} of {all:?}"
        );
        assert!(props.iter().all(|p| p.ends_with("(Props)")), "{props:?}");
        studio.open_project_directory(b.path()).unwrap();
        assert_eq!(drawn(&mut studio), drawn(&mut fresh), "as a fresh open");
        assert_eq!(drawn(&mut studio), all, "every prefab, as before Props");
    }

    /// Draws the whole Studio window once, headless at 1600 by 900 (wide enough not to be
    /// compact), and returns every accessible name it shows.
    fn window_labels(studio: &mut StudioState) -> Vec<String> {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut ui_state = StudioUiInteraction::new();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1600.0, 900.0),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            draw_studio_ui(
                ui,
                studio,
                &mut ui_state,
                egui::TextureId::default(),
                egui::TextureId::default(),
                0.0,
            );
        });
        out.textures_delta.clear();
        out.platform_output
            .accesskit_update
            .map(|update| {
                update
                    .nodes
                    .iter()
                    .filter_map(|(_, node)| node.label())
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Opening a different project draws no split beside the map, as a fresh session opening
    /// it draws none, even when the previous project showed a script beside its map. The split
    /// used to stay on, so the new project's window drew the script pane (its "Full view" and
    /// close buttons) beside the map with no Script tab open. Within one project, "Open beside
    /// Map" still draws the pane.
    #[test]
    fn the_split_beside_the_map_is_off_for_a_project_opened_second_as_for_a_fresh_session() {
        let pane = |labels: &[String]| labels.iter().any(|l| l == "Full view");
        let a = meadowbrook();
        let b = meadowbrook();
        let mut fresh = StudioState::new_with_sample();
        fresh.open_project_directory(b.path()).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(a.path()).unwrap();
        assert!(!pane(&window_labels(&mut studio)), "no split before");
        studio.open_project_file_beside_map("behaviors/guide.pscript");
        assert!(
            pane(&window_labels(&mut studio)),
            "beside the map within one project"
        );
        studio.open_project_directory(b.path()).unwrap();
        assert!(!pane(&window_labels(&mut fresh)), "a fresh open draws none");
        assert!(!pane(&window_labels(&mut studio)), "as a fresh open");
    }

    #[test]
    fn play_pair_controls_work_without_adding_a_network_preset() {
        let mut studio = StudioState::new_with_sample();
        studio.selected_entity = None;
        let original = studio.doc.properties.clone();
        assert!(!original.contains_key(engine_scene::net::FIELD));
        let map_revision = studio.undo.revision();
        let mut panel = Window::new(
            |ui, _, studio, state| {
                draw_inspector_panel(ui, studio, state, egui::TextureId::default());
            },
            egui::vec2(420.0, 920.0),
        );
        panel.wait(&mut studio, 3);
        panel.click(&mut studio, "Play x2 · movement sandbox");
        panel.wait(&mut studio, 3);
        for (label, tick) in [
            ("Open two clients", 1),
            ("Step one tick", 2),
            ("Stop both", 0),
            ("Undo preview", 2),
            ("Redo preview", 0),
        ] {
            panel.click(&mut studio, label);
            assert_eq!(studio.play_pair.status().tick, tick, "{label}");
        }
        assert_eq!(studio.undo.revision(), map_revision);
        assert_eq!(studio.doc.properties, original);
    }

    #[test]
    fn failed_open_keeps_animator_drafts_until_discard_succeeds() {
        let project = meadowbrook();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(project.path()).unwrap();
        let id = *studio.doc.entities.keys().next().unwrap();
        let def = serde_json::to_value(engine_core::animator::Definition::default()).unwrap();
        studio
            .set_entity_property(id, "engine.animator", "definition", def.clone(), None)
            .unwrap();
        studio.save_scene().unwrap();
        studio.animator_drafts.select(id, &def).unwrap();
        studio
            .animator_drafts
            .draft_mut()
            .states
            .get_mut("idle")
            .unwrap()
            .clip = "walk".into();
        let drafts = studio.unsaved_drafts();
        assert_eq!(drafts.len(), 1);
        let next = project.path().join("scenes/missing.scene.json");
        studio
            .request_open_scene(next.display().to_string())
            .unwrap();
        let mut w = Window::new(
            |_, ctx, studio, state| draw_active_modal(ctx, studio, state),
            egui::vec2(800.0, 600.0),
        );
        w.wait(&mut studio, 2);
        w.click(&mut studio, "Discard Unsaved Changes");
        assert!(studio.last_error_banner.is_some());
        assert!(studio.modal.is_some());
        assert_eq!(studio.unsaved_drafts(), drafts);
        std::fs::copy(&studio.scene_path, &next).unwrap();
        w.wait(&mut studio, 2);
        w.click(&mut studio, "Discard Unsaved Changes");
        assert_eq!(studio.scene_path, next);
        assert!(studio.unsaved_drafts().is_empty());
    }

    /// Recovering the crash autosave replaces only the active map: neither button of the prompt
    /// applies or drops another open map's unapplied animator draft.
    #[test]
    fn recovery_prompt_leaves_another_maps_animator_draft_alone() {
        use engine_scene::drafts::UnsavedDraft;
        const SECOND: &str = "scenes/second.scene.json";
        for button in ["Discard Unsaved Changes", "Save & Continue"] {
            let project = meadowbrook();
            std::fs::copy(
                project.path().join("scenes/meadowbrook.scene.json"),
                project.path().join(SECOND),
            )
            .unwrap();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(project.path()).unwrap();
            let id = *studio.doc.entities.keys().next().unwrap();
            let def = serde_json::to_value(engine_core::animator::Definition::default()).unwrap();
            // An unapplied draft on each map, with Meadowbrook active and the second parked.
            for (map, clip) in [(SECOND, "run"), ("scenes/meadowbrook.scene.json", "walk")] {
                studio.open_project_file(map);
                studio
                    .set_entity_property(id, "engine.animator", "definition", def.clone(), None)
                    .unwrap();
                studio.save_scene().unwrap();
                studio.animator_drafts.select(id, &def).unwrap();
                let draft = studio.animator_drafts.draft_mut();
                draft.states.get_mut("idle").unwrap().clip = clip.into();
            }
            let second = std::fs::read(project.path().join(SECOND)).unwrap();
            let unsaved = studio.unsaved_drafts();
            let parked: Vec<_> = unsaved
                .iter()
                .filter(|d| matches!(d, UnsavedDraft::Animator { path, .. } if path == SECOND))
                .cloned()
                .collect();
            assert_eq!((unsaved.len(), parked.len()), (2, 1), "{button}");
            let sidecar = engine_scene::document::autosave_path_for(&studio.scene_path);
            let mut recovered = studio.doc.clone();
            recovered.name = "Recovered".into();
            recovered.save_to_path(&sidecar).unwrap();
            studio.request_recover_autosave().unwrap();
            let mut w = Window::new(
                |_, ctx, studio, state| draw_active_modal(ctx, studio, state),
                egui::vec2(800.0, 600.0),
            );
            w.wait(&mut studio, 2);
            w.click(&mut studio, button);
            assert!(
                studio.modal.is_none(),
                "{button}: {:?}",
                studio.last_error_banner
            );
            assert_eq!(studio.doc.name, "Recovered", "{button}");
            assert_eq!(studio.unsaved_drafts(), parked, "{button}");
            // Still unapplied, so its tab still shows unsaved work.
            assert!(studio.is_project_path_dirty(SECOND), "{button}");
            let after = std::fs::read(project.path().join(SECOND)).unwrap();
            assert_eq!(after, second, "{button}");
        }
    }

    #[test]
    fn platformer_buttons_edit_the_spawn_and_undo_both_changes() {
        use engine_scene::starter::platformer::COMPONENT;
        let project = meadowbrook();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(project.path()).unwrap();
        let (player, _, _) = studio.game_actor().unwrap();
        studio.selected_entity = Some(player);
        let initial = studio.resolve_effective_components(player).unwrap();
        let mut inspector = Window::new(
            |ui, _, studio, state| {
                draw_inspector_panel(ui, studio, state, egui::TextureId::default())
            },
            vec2(540., 1800.),
        );
        inspector.frame(&mut studio, vec![]);
        inspector.click(&mut studio, "Add Platformer");
        let added = studio.resolve_effective_components(player).unwrap();
        assert_eq!(added[COMPONENT]["gravity"], 900.);
        inspector.wait(&mut studio, 2);
        assert!(
            inspector
                .nodes
                .iter()
                .any(|(name, value, ..)| name == "Jump speed"
                    || value.as_deref() == Some("Jump speed")),
            "{:?}",
            inspector.nodes
        );
        inspector.click(&mut studio, "Remove Platformer");
        assert_eq!(
            studio.resolve_effective_components(player).unwrap(),
            initial
        );
        studio.undo().unwrap();
        assert_eq!(studio.resolve_effective_components(player).unwrap(), added);
        studio.undo().unwrap();
        assert_eq!(
            studio.resolve_effective_components(player).unwrap(),
            initial
        );
    }

    /// Draws one Studio panel into a window.
    pub(crate) type DrawPanel =
        fn(&mut egui::Ui, &egui::Context, &mut StudioState, &mut StudioUiInteraction);

    /// Drives one Studio panel headless, frame by frame, with pointer and key events and a
    /// clock, and reads what it shows by accessible names. Only that panel is drawn (not
    /// Studio's global shortcuts); menus, boxes, typing and Ctrl+Z go through egui's own input.
    pub(crate) struct Window {
        ctx: egui::Context,
        ui_state: StudioUiInteraction,
        draw: DrawPanel,
        size: egui::Vec2,
        time: f64,
        nodes: Vec<(String, Option<String>, bool, egui::Rect)>,
    }

    impl Window {
        /// What the last frame drew, for publishing it as a present would.
        pub(crate) fn ui_state(&self) -> &StudioUiInteraction {
            &self.ui_state
        }

        pub(crate) fn shows(&self, panel: &str) -> bool {
            self.ui_state.visible_panels.contains(&panel)
        }

        pub(crate) fn focused(&self, id: &'static str) -> bool {
            self.ctx.memory(|m| m.focused()) == Some(egui::Id::unique(id))
        }

        /// A fresh window (no egui memory, as a fresh session's) drawing `draw`.
        pub(crate) fn new(draw: DrawPanel, size: egui::Vec2) -> Self {
            let ctx = egui::Context::default();
            crate::theme::install_studio_fonts(&ctx);
            ctx.enable_accesskit();
            Self {
                ctx,
                ui_state: StudioUiInteraction::new(),
                draw,
                size,
                time: 0.0,
                nodes: Vec::new(),
            }
        }

        /// A fresh window with the Files panel. F2's row selection and tree focus are set as a
        /// click would set them.
        fn files() -> Self {
            Self::new(
                |ui, ctx, studio, ui_state| {
                    crate::files_ui::draw_files_panel_contents(ui, ctx, studio, ui_state);
                },
                egui::vec2(420.0, 900.0),
            )
        }

        /// Draws one frame 0.1 s after the last with these events.
        pub(crate) fn frame(&mut self, studio: &mut StudioState, events: Vec<egui::Event>) {
            self.nodes = self
                .accesskit_frame(studio, events)
                .map(|update| {
                    update
                        .nodes
                        .iter()
                        .filter_map(|(_, node)| {
                            // AccessKit's bounds are egui's own f32 rectangles widened to
                            // f64, so narrowing them back is exact.
                            let b = node.bounds()?;
                            Some((
                                node.label().unwrap_or_default().to_owned(),
                                node.value().map(str::to_owned),
                                matches!(
                                    node.role(),
                                    egui::accesskit::Role::TextInput
                                        | egui::accesskit::Role::MultilineTextInput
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

        fn accesskit_frame(
            &mut self,
            studio: &mut StudioState,
            events: Vec<egui::Event>,
        ) -> Option<egui::accesskit::TreeUpdate> {
            self.time += 0.1;
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, self.size)),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            let ctx = self.ctx.clone();
            let ui_state = &mut self.ui_state;
            let draw = self.draw;
            let mut out = ctx.run_ui(input, |ui| draw(ui, &ctx, studio, ui_state));
            out.textures_delta.clear();
            out.platform_output.accesskit_update
        }

        /// Lets `frames` frames (0.1 s each) pass with no input.
        pub(crate) fn wait(&mut self, studio: &mut StudioState, frames: u32) {
            for _ in 0..frames {
                self.frame(studio, Vec::new());
            }
        }

        pub(crate) fn rect_where(
            &self,
            what: &str,
            pick: impl Fn(&str, Option<&str>, bool) -> bool,
        ) -> egui::Rect {
            self.nodes
                .iter()
                .find(|(label, value, text_input, _)| pick(label, value.as_deref(), *text_input))
                .map(|n| n.3)
                .unwrap_or_else(|| panic!("no {what} drawn: {:?}", self.nodes))
        }

        /// Every drawn node matching `pick`, in AccessKit order.
        pub(crate) fn rects_where(
            &self,
            pick: impl Fn(&str, Option<&str>, bool) -> bool,
        ) -> Vec<egui::Rect> {
            self.nodes
                .iter()
                .filter(|(label, value, text_input, _)| pick(label, value.as_deref(), *text_input))
                .map(|n| n.3)
                .collect()
        }

        pub(crate) fn click_at(
            &mut self,
            studio: &mut StudioState,
            pos: egui::Pos2,
            button: egui::PointerButton,
        ) {
            let press = |pressed| egui::Event::PointerButton {
                pos,
                button,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            self.frame(studio, vec![egui::Event::PointerMoved(pos), press(true)]);
            self.frame(studio, vec![press(false)]);
            self.frame(studio, Vec::new());
        }

        /// Clicks the control labelled `label`.
        pub(crate) fn click(&mut self, studio: &mut StudioState, label: &str) {
            let at = self.rect_where(label, |l, _, _| l == label).center();
            self.click_at(studio, at, egui::PointerButton::Primary);
        }

        /// Opens the Rename card of `rel` as F2 on its selected row does.
        fn f2_on(&mut self, studio: &mut StudioState, rel: &str) {
            studio.files.selected_row_key = Some(format!("file:{rel}"));
            studio.files.request_tree_focus = true;
            self.frame(studio, Vec::new());
            self.key(studio, egui::Key::F2, egui::Modifiers::NONE);
        }

        /// Opens the Move card of `name`'s row from its right-click menu.
        fn move_from_menu(&mut self, studio: &mut StudioState, name: &str) {
            let row = self
                .rect_where(name, |l, _, _| l.starts_with(&format!("{name} (")))
                .center();
            self.click_at(studio, row, egui::PointerButton::Secondary);
            self.click(studio, "Move to folder…");
        }

        /// Clicks into the text box (its text input, not the text run inside) that shows `text`.
        fn focus_box(&mut self, studio: &mut StudioState, text: &str) {
            let at = self
                .rect_where("text box", |_, v, text_input| text_input && v == Some(text))
                .center();
            self.click_at(studio, at, egui::PointerButton::Primary);
        }

        pub(crate) fn key(
            &mut self,
            studio: &mut StudioState,
            key: egui::Key,
            modifiers: egui::Modifiers,
        ) {
            let event = |pressed| egui::Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            };
            self.frame(studio, vec![event(true)]);
            self.frame(studio, vec![event(false)]);
        }

        /// Replaces what the text box showing `text` holds with `new`, as Ctrl+A and typing do.
        pub(crate) fn replace_text(&mut self, studio: &mut StudioState, text: &str, new: &str) {
            self.focus_box(studio, text);
            self.key(studio, egui::Key::A, egui::Modifiers::COMMAND);
            self.type_text(studio, new);
            self.wait(studio, 1);
        }

        pub(crate) fn type_text(&mut self, studio: &mut StudioState, text: &str) {
            self.frame(studio, vec![egui::Event::Text(text.to_owned())]);
        }
    }

    /// The text the open Rename or Move card holds.
    fn card_text(studio: &StudioState) -> Option<String> {
        match &studio.files.pending_file_dialog {
            Some(engine_scene::project_files::PendingFileDialog::Rename { new_name, .. }) => {
                Some(new_name.clone())
            }
            Some(engine_scene::project_files::PendingFileDialog::Move { target_dir, .. }) => {
                Some(target_dir.clone())
            }
            _ => None,
        }
    }

    const MAIN_MAP: &str = "scenes/meadowbrook.scene.json";
    const SECOND_MAP: &str = "scenes/second.scene.json";
    #[cfg(unix)]
    const THIRD_MAP: &str = "scenes/third.scene.json";

    /// How a test opens a [`linked_maps`] project: its folder as written, its folder through
    /// the link from outside it (as `--project` or the "Open project" dialog may give it), or
    /// as written with its manifest naming its map through the link inside it to `scenes`
    /// (`levels/meadowbrook.scene.json`), so Studio holds the map under that spelling.
    #[cfg(unix)]
    const PROJECT_OPENS: [&str; 3] = [
        "as written",
        "through a link from outside",
        "with its map named through a link",
    ];

    #[cfg(unix)]
    /// A Meadowbrook copy with a second map, as Save Scene As leaves one, and two links inside
    /// it: `inner` to the project folder and `levels` to its `scenes` folder; and a folder
    /// outside it holding `alias`, a link to the project folder.
    fn linked_maps() -> (tempfile::TempDir, tempfile::TempDir) {
        let project = meadowbrook();
        let root = project.path();
        std::fs::copy(root.join(MAIN_MAP), root.join(SECOND_MAP)).unwrap();
        std::os::unix::fs::symlink(root, root.join("inner")).unwrap();
        std::os::unix::fs::symlink(root.join("scenes"), root.join("levels")).unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(root, outside.path().join("alias")).unwrap();
        (project, outside)
    }

    #[cfg(unix)]
    /// The project folder of a [`linked_maps`] project as Studio opens it `how`
    /// ([`PROJECT_OPENS`]), with its manifest written for that.
    fn opened_root(
        (project, outside): &(tempfile::TempDir, tempfile::TempDir),
        how: &str,
    ) -> std::path::PathBuf {
        if how == "with its map named through a link" {
            let manifest = project.path().join("patina.project.json");
            let text = std::fs::read_to_string(&manifest).unwrap();
            let named = text.replace(
                "\"scenes/meadowbrook.scene.json\"",
                "\"levels/meadowbrook.scene.json\"",
            );
            assert_ne!(named, text, "the manifest names the map");
            std::fs::write(manifest, named).unwrap();
        }
        if how == "through a link from outside" {
            outside.path().join("alias")
        } else {
            project.path().to_path_buf()
        }
    }

    #[cfg(unix)]
    /// The spellings of the map `rel` (in `scenes`) of the project Studio opened as `root`
    /// `how` that the Open Scene and Save Scene As boxes take. The first is the one Studio
    /// holds the map under (as written, or for the map a manifest names through a link, that
    /// spelling). A map no tab holds is spelled with `..` segments only: through a link it keeps
    /// the link's spelling, as before. Files' own spelling of a map held under a link's is left
    /// out too: it takes that spelling, as before. Both are pinned in
    /// [`other_open_scene_paths_open_as_before`].
    fn map_spellings(root: &std::path::Path, rel: &str, how: &str) -> Vec<(&'static str, String)> {
        let at = root.display();
        // `..` climbs from the folder a link leads to, so the way back names the real folder.
        let real = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        let name = real.file_name().unwrap().to_str().unwrap();
        let file = rel.trim_start_matches("scenes/");
        let mut spellings = vec![
            ("as written", format!("{at}/{rel}")),
            (
                "with a .. segment out of the project and back",
                format!("{at}/../{name}/{rel}"),
            ),
            (
                "with a .. segment inside the project",
                format!("{at}/scenes/../{rel}"),
            ),
            (
                "through a link to the project folder",
                format!("{at}/inner/{rel}"),
            ),
            (
                "through a link to the map's folder",
                format!("{at}/levels/{file}"),
            ),
        ];
        if rel != MAIN_MAP {
            spellings.truncate(3);
        } else if how == "with its map named through a link" {
            spellings.swap(0, 4);
            spellings.truncate(4);
        }
        spellings
    }

    /// Opens Studio's Open Scene or Save Scene As dialog as its menu item does (`action`), clicks
    /// into its path box, selects what it holds, types `typed` and clicks `button`; then clicks
    /// `answer` in the unsaved-changes prompt, which must be raised exactly when there is an
    /// answer.
    fn through_scene_dialog(
        studio: &mut StudioState,
        action: crate::state::CommandAction,
        typed: &str,
        button: &str,
        answer: &str,
    ) {
        let mut w = Window::new(
            |_, ctx, studio, ui_state| {
                draw_active_modal(ctx, studio, ui_state);
            },
            egui::vec2(1200.0, 800.0),
        );
        studio.execute_command_action(action);
        w.wait(studio, 2);
        let shown = studio.scene_path.display().to_string();
        w.focus_box(studio, &shown);
        w.key(studio, egui::Key::A, egui::Modifiers::COMMAND);
        w.type_text(studio, typed);
        w.wait(studio, 1);
        match &studio.modal {
            Some(
                StudioModal::OpenScene { input_path } | StudioModal::SaveSceneAs { input_path },
            ) => assert_eq!(input_path, typed, "the box holds what was typed"),
            other => panic!("no scene dialog: {other:?}"),
        }
        w.click(studio, button);
        w.wait(studio, 1);
        let prompted = matches!(studio.modal, Some(StudioModal::UnsavedChangesPrompt { .. }));
        assert_eq!(prompted, !answer.is_empty(), "prompted for {answer:?}");
        if prompted {
            w.click(studio, answer);
            w.wait(studio, 1);
        }
    }

    #[cfg(unix)]
    /// What one map's tab keys: the project, the tabs, the Files map rows, the map shown (its
    /// key, the path it saves to, its unsaved state, undo history and entity count), each map
    /// held in another tab (likewise), the banner, the dialog left open, and the `scenes`
    /// folder's files (name and text) — with `root` written as `<root>`.
    fn map_session(s: &StudioState, root: &std::path::Path) -> String {
        let maps: Vec<_> = s
            .files
            .entries
            .iter()
            .filter(|(_, e)| e.kind == crate::ProjectItemKind::MapScene)
            .map(|(key, _)| key.clone())
            .collect();
        let mut files: Vec<_> = std::fs::read_dir(root.join("scenes"))
            .unwrap()
            .map(|e| {
                let path = e.unwrap().path();
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                std::hash::Hash::hash(&text, &mut hasher);
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                (name, std::hash::Hasher::finish(&hasher))
            })
            .collect();
        files.sort();
        let modal = s.modal.as_ref().map(|m| {
            format!("{m:?}")
                .split([' ', '{'])
                .next()
                .unwrap()
                .to_owned()
        });
        format!(
            "{:#?}",
            (
                (
                    &s.files.project_root,
                    &s.files.open_tabs,
                    s.files.active_tab,
                    maps
                ),
                (
                    s.current_map_path(),
                    &s.scene_path,
                    s.undo.is_dirty(),
                    s.undo.undo_len(),
                    s.doc.entities.len(),
                ),
                s.parked_map_states(),
                (&s.last_error_banner, modal),
                files,
            )
        )
        .replace(&root.display().to_string(), "<root>")
    }

    /// A Studio session on a project with a second map (a [`linked_maps`] project, say) opened
    /// as `root`, with its map shown or
    /// (`in_another_tab`) held in another tab while the second map is shown, the map with an
    /// unsaved edit (one more entity) when `unsaved`.
    fn map_session_on(root: &std::path::Path, in_another_tab: bool, unsaved: bool) -> StudioState {
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        if unsaved {
            studio
                .place_prefab_at("npc.villager", Vec2::new(-192.0, 64.0))
                .unwrap();
        }
        if in_another_tab {
            studio.open_project_file(SECOND_MAP);
        }
        studio
    }

    /// The tabs' keys.
    fn map_tabs(studio: &StudioState) -> Vec<String> {
        studio
            .files
            .open_tabs
            .iter()
            .map(|t| t.canonical_path().to_owned())
            .collect()
    }

    /// Open Scene of a map of the current project through another spelling of its path (a
    /// `..` segment, or a link to the project folder or to the map's folder inside it) opens it
    /// as the spelling it is held under does: one tab, Files row and held copy for the map, so its unsaved edits stay
    /// in that copy and saving writes the map. It used to key the map by the path as written,
    /// so the spelling became a second tab key: the tab was renamed (to
    /// `../<folder>/scenes/meadowbrook.scene.json`, say), Files gained a row of that name, and a
    /// map held in another tab was opened again beside its held copy.
    #[cfg(unix)]
    #[test]
    fn a_map_of_the_project_opened_through_another_spelling_opens_as_its_own_spelling_does() {
        // `open_scene_from` with no prompt: the map in another tab is shown with its unsaved
        // edit, as `--scene` at startup and a replay open a map. (The dialog always prompts
        // while anything is unsaved.)
        const DIRECTLY: &str = "(open_scene_from)";
        const CANCEL: &str = "Cancel (Keep Editing)";
        // (the map opened, whether the map is in another tab, whether it has an unsaved edit,
        // the prompt's answer)
        let cases = [
            (MAIN_MAP, false, false, ""),
            (MAIN_MAP, true, false, ""),
            (MAIN_MAP, false, true, "Save & Continue"),
            (MAIN_MAP, false, true, "Discard Unsaved Changes"),
            (MAIN_MAP, false, true, CANCEL),
            (MAIN_MAP, true, true, "Save & Continue"),
            (MAIN_MAP, true, true, "Discard Unsaved Changes"),
            (MAIN_MAP, true, true, CANCEL),
            (MAIN_MAP, true, true, DIRECTLY),
            // Another map of the project, while the map is shown.
            (SECOND_MAP, false, false, ""),
            (SECOND_MAP, false, true, "Save & Continue"),
            (SECOND_MAP, false, true, "Discard Unsaved Changes"),
        ];
        let mut diverged = Vec::new();
        for how in PROJECT_OPENS {
            for (rel, in_another_tab, unsaved, answer) in cases {
                let mut expected = None;
                for index in 0..map_spellings(std::path::Path::new("/p/q"), rel, how).len() {
                    let project = linked_maps();
                    let root = &opened_root(&project, how);
                    let (spelling, typed) = map_spellings(root, rel, how).swap_remove(index);
                    let case = format!(
                        "project opened {how}, {rel}, in another tab {in_another_tab}, unsaved {unsaved}, {answer:?}: {spelling}"
                    );
                    let mut studio = map_session_on(root, in_another_tab, unsaved);
                    if answer == DIRECTLY {
                        studio
                            .open_scene_from(std::path::Path::new(&typed))
                            .unwrap();
                    } else {
                        through_scene_dialog(
                            &mut studio,
                            crate::state::CommandAction::OpenSceneModal,
                            &typed,
                            "Open Scene",
                            answer,
                        );
                    }
                    let opened = map_session(&studio, root);
                    let shown = (
                        studio.current_map_path(),
                        studio.undo.is_dirty(),
                        studio.doc.entities.len(),
                        studio.last_error_banner.clone(),
                    );
                    // Then an edit, saved with Save All: it writes the map, as its own spelling's.
                    studio
                        .place_prefab_at("npc.villager", Vec2::new(-128.0, 64.0))
                        .unwrap();
                    studio.execute_command_action(crate::state::CommandAction::SaveAll);
                    let saved = map_session(&studio, root);
                    let session = (opened, saved);
                    if index == 0 {
                        // The map's own spelling: the map opened (or, cancelled, the session
                        // kept), one tab for it, and the edit saved.
                        let key = map_spellings(root, rel, how)[0]
                            .1
                            .trim_start_matches(&format!("{}/", root.display()))
                            .to_owned();
                        let tabs = map_tabs(&studio);
                        assert_eq!(
                            tabs.iter().filter(|t| **t == key).count(),
                            1,
                            "{case}: one tab for {key}: {tabs:?}"
                        );
                        // Cancel keeps what was shown; otherwise the map is shown, with its
                        // edit when it was saved first or shown with no prompt.
                        let (map, dirty, entities) = if answer == CANCEL {
                            let map = if in_another_tab { SECOND_MAP } else { &key };
                            (
                                map.to_owned(),
                                !in_another_tab,
                                if in_another_tab { 11 } else { 12 },
                            )
                        } else {
                            let edit = rel == MAIN_MAP && unsaved && !answer.starts_with("Discard");
                            (key.clone(), answer == DIRECTLY, if edit { 12 } else { 11 })
                        };
                        assert_eq!(shown, (map, dirty, entities, None), "{case}: shown");
                        assert!(!studio.undo.is_dirty(), "{case}: saved");
                        expected = Some(session);
                    } else if expected.as_ref() != Some(&session) {
                        if diverged.is_empty() {
                            let expected = expected.as_ref().unwrap();
                            eprintln!(
                                "{case}\nexpected (as held):\n{}\n{}\ngot:\n{}\n{}",
                                expected.0, expected.1, session.0, session.1
                            );
                        }
                        diverged.push(case);
                    }
                }
            }
        }
        assert!(
            diverged.is_empty(),
            "diverged from the map's own spelling: {diverged:#?}"
        );
    }

    /// Save Scene As onto a map of the current project through another spelling of its path
    /// saves as the spelling it is held under does: refused while that map has unsaved edits in
    /// another tab ("Map scenes/meadowbrook.scene.json has unsaved edits in another tab."), and
    /// otherwise one tab for it; and a new map saved through another spelling gets the tab
    /// Files names it by. It used to key the target as written, so through a `..` segment or a
    /// link the refusal was missed: the map shown was written over the other tab's map, whose
    /// unsaved edits were then held for a file that no longer had them.
    #[cfg(unix)]
    #[test]
    fn saving_as_a_map_of_the_project_through_another_spelling_saves_as_its_own_spelling_does() {
        // (the map saved as, whether the map is in another tab with the second shown, whether
        // it has an unsaved edit)
        let cases = [
            (MAIN_MAP, true, true),
            (MAIN_MAP, true, false),
            (MAIN_MAP, false, false),
            (MAIN_MAP, false, true),
            (THIRD_MAP, true, true),
            (THIRD_MAP, false, false),
        ];
        let mut diverged = Vec::new();
        for how in PROJECT_OPENS {
            for (rel, in_another_tab, unsaved) in cases {
                let mut expected = None;
                for index in 0..map_spellings(std::path::Path::new("/p/q"), rel, how).len() {
                    let project = linked_maps();
                    let root = &opened_root(&project, how);
                    let (spelling, typed) = map_spellings(root, rel, how).swap_remove(index);
                    let case = format!(
                        "project opened {how}, {rel}, in another tab {in_another_tab}, unsaved {unsaved}: {spelling}"
                    );
                    let mut studio = map_session_on(root, in_another_tab, unsaved);
                    through_scene_dialog(
                        &mut studio,
                        crate::state::CommandAction::SaveSceneAsModal,
                        &typed,
                        "Save Scene",
                        "",
                    );
                    let session = map_session(&studio, root);
                    if index == 0 {
                        let key = map_spellings(root, rel, how)[0]
                            .1
                            .trim_start_matches(&format!("{}/", root.display()))
                            .to_owned();
                        let refused = rel == MAIN_MAP && in_another_tab && unsaved;
                        let banner = studio.last_error_banner.clone();
                        if refused {
                            assert_eq!(
                                banner,
                                Some(format!(
                                    "I/O error: Map {key} has unsaved edits in another tab."
                                )),
                                "{case}: refused"
                            );
                        } else {
                            assert_eq!(banner, None, "{case}: saved");
                            assert_eq!(studio.current_map_path(), key, "{case}: saved");
                            let tabs = map_tabs(&studio);
                            assert_eq!(
                                tabs.iter().filter(|t| **t == key).count(),
                                1,
                                "{case}: one tab for {key}: {tabs:?}"
                            );
                        }
                        expected = Some(session);
                    } else if expected.as_ref() != Some(&session) {
                        if diverged.is_empty() {
                            let expected = expected.as_ref().unwrap();
                            eprintln!("{case}\nexpected (as held):\n{expected}\ngot:\n{session}");
                        }
                        diverged.push(case);
                    }
                }
            }
        }
        assert!(
            diverged.is_empty(),
            "diverged from the map's own spelling: {diverged:#?}"
        );
    }

    /// A map Studio holds under a link's spelling (a manifest naming it through a link inside
    /// the project) keeps that key, as before. Save (Ctrl+S) and Save All write its file and
    /// leave its tab, Files rows and path alone. When Files opens the same file again from its
    /// own row (`scenes/…`, a second copy, as before), that link spelling still names the copy
    /// held under it: Save Scene As onto it is refused while it has unsaved edits, and opening
    /// it shows that copy with its edits. When Discard has dropped the link copy and left its
    /// tab, opening the link spelling goes to that tab, as before.
    #[cfg(unix)]
    #[test]
    fn a_map_held_under_a_links_spelling_keeps_its_key() {
        let project = linked_maps();
        let root = &opened_root(&project, "with its map named through a link");
        let held = "levels/meadowbrook.scene.json";
        let rows = |studio: &StudioState| {
            studio
                .files
                .entries
                .iter()
                .filter(|(_, e)| e.kind == crate::ProjectItemKind::MapScene)
                .map(|(key, _)| key.clone())
                .collect::<Vec<_>>()
        };
        for save in [
            crate::state::CommandAction::SaveScene,
            crate::state::CommandAction::SaveAll,
        ] {
            let mut studio = map_session_on(root, false, true);
            assert_eq!(map_tabs(&studio), [held], "{save:?}: opened");
            let files = rows(&studio);
            let text = std::fs::read(root.join(MAIN_MAP)).unwrap();
            studio.execute_command_action(save);
            assert!(!studio.undo.is_dirty(), "{save:?}: saved");
            assert_ne!(
                std::fs::read(root.join(MAIN_MAP)).unwrap(),
                text,
                "{save:?}: written"
            );
            assert_eq!(map_tabs(&studio), [held], "{save:?}");
            assert_eq!(rows(&studio), files, "{save:?}");
            assert_eq!(studio.current_map_path(), held, "{save:?}");
            assert_eq!(studio.scene_path, root.join(held), "{save:?}");
        }

        // The same file opened again from its Files row while the held copy has an edit.
        let two_copies = || {
            let mut studio = map_session_on(root, false, true);
            studio.open_project_file(MAIN_MAP);
            assert_eq!(map_tabs(&studio), [held, MAIN_MAP], "two copies");
            studio
        };
        let typed = root.join(held).display().to_string();
        let mut studio = two_copies();
        let text = std::fs::read(root.join(MAIN_MAP)).unwrap();
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::SaveSceneAsModal,
            &typed,
            "Save Scene",
            "",
        );
        assert_eq!(
            studio.last_error_banner.as_deref(),
            Some("I/O error: Map levels/meadowbrook.scene.json has unsaved edits in another tab."),
            "refused"
        );
        assert_eq!(
            std::fs::read(root.join(MAIN_MAP)).unwrap(),
            text,
            "nothing written"
        );
        let mut studio = two_copies();
        studio
            .open_scene_from(std::path::Path::new(&typed))
            .unwrap();
        assert_eq!(map_tabs(&studio), [held, MAIN_MAP]);
        assert_eq!(studio.current_map_path(), held);
        assert!(studio.undo.is_dirty(), "the held copy, with its edit");

        // Discard drops the link copy's edit and copy, and leaves its tab.
        let mut studio = two_copies();
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::OpenSceneModal,
            &root.join(MAIN_MAP).display().to_string(),
            "Open Scene",
            "Discard Unsaved Changes",
        );
        assert_eq!(
            map_tabs(&studio),
            [held, MAIN_MAP],
            "the link copy's tab kept"
        );
        assert!(
            studio.parked_map_states().is_empty(),
            "the link copy dropped"
        );
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::OpenSceneModal,
            &typed,
            "Open Scene",
            "",
        );
        assert_eq!(map_tabs(&studio), [held], "the link spelling's tab");
        assert_eq!(studio.current_map_path(), held);
    }

    /// A map Studio holds under a spelling outside the project (saved as through a link from
    /// outside it to its folder) is not held under that spelling for a path inside the project:
    /// opened through a `..` segment, it takes Files' spelling, one tab, as Files' own spelling
    /// does ([`other_open_scene_paths_open_as_before`]).
    #[cfg(unix)]
    #[test]
    fn a_map_held_under_a_spelling_outside_the_project_opens_as_files_spells_it() {
        let project = linked_maps();
        let root = project.0.path();
        let alias = opened_root(&project, "through a link from outside");
        let mut studio = map_session_on(root, false, false);
        studio.save_scene_to(&alias.join(MAIN_MAP)).unwrap();
        let outside = alias.join(MAIN_MAP).display().to_string();
        assert_eq!(map_tabs(&studio), std::slice::from_ref(&outside));
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::OpenSceneModal,
            &format!("{}/scenes/../{MAIN_MAP}", root.display()),
            "Open Scene",
            "",
        );
        assert_eq!(map_tabs(&studio), [MAIN_MAP]);
        assert_eq!(studio.current_map_path(), MAIN_MAP);
        assert_eq!(studio.scene_path, root.join(MAIN_MAP));
    }

    /// Another map of the project with the map's file name, in another folder, opens as that
    /// map through a `..` segment: under Files' spelling of it, beside the map, with its own
    /// entities; and Save Scene As onto it through a `..` segment writes that file, not the map.
    #[cfg(unix)]
    #[test]
    fn another_map_with_the_same_file_name_opens_and_saves_as_itself() {
        let project = linked_maps();
        let root = project.0.path();
        let typed = format!("{}/scenes/../alt/meadowbrook.scene.json", root.display());
        let alt = "alt/meadowbrook.scene.json";
        // The other map: the map with one more entity.
        let edited = map_session_on(root, false, true);
        edited.doc.save_to_path(&root.join(alt)).unwrap();
        let entities = edited.doc.entities.len();
        let entities_in = |file: &std::path::Path| {
            engine_scene::SceneDocument::load_from_path(file)
                .unwrap()
                .entities
                .len()
        };

        let mut studio = map_session_on(root, false, false);
        assert_ne!(studio.doc.entities.len(), entities);
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::OpenSceneModal,
            &typed,
            "Open Scene",
            "",
        );
        assert_eq!(map_tabs(&studio), [alt]);
        assert_eq!(studio.current_map_path(), alt);
        assert_eq!(
            studio.doc.entities.len(),
            entities,
            "the other map's entities"
        );

        // Save Scene As onto it from the map, unedited: the other map loses its extra entity.
        let mut studio = map_session_on(root, false, false);
        let text = std::fs::read(root.join(MAIN_MAP)).unwrap();
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::SaveSceneAsModal,
            &typed,
            "Save Scene",
            "",
        );
        assert_eq!(studio.last_error_banner, None);
        assert!(!studio.undo.is_dirty());
        assert_eq!(map_tabs(&studio), [alt]);
        assert_eq!(
            std::fs::read(root.join(MAIN_MAP)).unwrap(),
            text,
            "the map untouched"
        );
        assert_eq!(
            entities_in(&root.join(alt)),
            entities - 1,
            "the other map written"
        );
    }

    #[cfg(unix)]
    /// Every file, folder and link under `root`, by its path inside it (a folder ends in `/`,
    /// a link in `@`), with each file's length and a hash of its bytes.
    fn files_under(root: &std::path::Path) -> Vec<(String, (u64, u64))> {
        use std::hash::{Hash, Hasher};
        let mut found = Vec::new();
        let mut folders = vec![root.to_path_buf()];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(&folder).unwrap() {
                let path = entry.unwrap().path();
                let rel = path.strip_prefix(root).unwrap().display().to_string();
                let kind = std::fs::symlink_metadata(&path).unwrap().file_type();
                if kind.is_symlink() {
                    found.push((format!("{rel}@"), (0, 0)));
                } else if kind.is_dir() {
                    found.push((format!("{rel}/"), (0, 0)));
                    folders.push(path);
                } else {
                    let bytes = std::fs::read(&path).unwrap();
                    let mut hash = std::collections::hash_map::DefaultHasher::new();
                    bytes.hash(&mut hash);
                    found.push((rel, (u64::try_from(bytes.len()).unwrap(), hash.finish())));
                }
            }
        }
        found.sort();
        found
    }

    #[cfg(unix)]
    /// Save Scene As onto the map held in another tab with unsaved edits, through folders the
    /// save would create (`newdir/../scenes/…`, `scenes/newdir/../…`, through a link inside the
    /// project too), is refused in the same words as the map's own spelling, writes nothing and
    /// creates no folder. It used to be written over: the save made `newdir`, replaced the map's
    /// file with the map shown and held that under the path as written, while the held copy
    /// kept its edits. The folder is judged as it resolves once made, so a `..` after a link is
    /// taken from where the link leads: `alt/newdir/../../scenes/…` (`alt` leads to
    /// `other/deeper`) is `other/scenes/…`, a new map, not the held one.
    ///
    /// A save through folders it makes that is not refused (the held map clean, the map shown,
    /// new maps, the map's file name in another new folder) is held under Files' key, as its
    /// twin through an existing folder's `..` is, where it used to keep the path as written, a
    /// second key for the map (item 166). So a copy saved that way and edited is refused as the
    /// map, in another tab, through its Files spelling, an existing folder's `..` and another
    /// folder the save would make, as its twin is. A path with no `..`, `.` or empty segment
    /// keeps its spelling (through a link inside the project too), as before.
    ///
    /// The neighbours keep their results, as before: the map's own spelling, through an existing
    /// folder's `..` and through a link are refused; a path through a file fails, and paths
    /// that lead out of the project save there, under the path as written.
    #[test]
    fn save_scene_as_through_folders_it_creates_is_refused_onto_a_map_with_unsaved_edits_in_another_tab()
     {
        const REFUSED: &str = "refused";
        let refused_words = format!("I/O error: Map {MAIN_MAP} has unsaved edits in another tab.");
        // (the path typed, inside the project; the main map held in another tab while the second
        // map is shown, with an unsaved edit (one more entity)) -> REFUSED, or the key the map
        // shown is saved under and the files the save adds (the main map's own file rewritten
        // is named too)
        let cases: &[(&str, bool, bool, &str, &[&str])] = &[
            // Refused before, and still.
            (MAIN_MAP, true, true, REFUSED, &[]),
            (
                "scenes/../scenes/meadowbrook.scene.json",
                true,
                true,
                REFUSED,
                &[],
            ),
            (
                "behaviors/../scenes/meadowbrook.scene.json",
                true,
                true,
                REFUSED,
                &[],
            ),
            ("levels/meadowbrook.scene.json", true, true, REFUSED, &[]),
            // Through folders the save would create: refused now.
            (
                "newdir/../scenes/meadowbrook.scene.json",
                true,
                true,
                REFUSED,
                &[],
            ),
            (
                "newdir/a/../../scenes/meadowbrook.scene.json",
                true,
                true,
                REFUSED,
                &[],
            ),
            (
                "scenes/newdir/../meadowbrook.scene.json",
                true,
                true,
                REFUSED,
                &[],
            ),
            (
                "./newdir/./..//scenes/meadowbrook.scene.json",
                true,
                true,
                REFUSED,
                &[],
            ),
            (
                "newdir/../levels/meadowbrook.scene.json",
                true,
                true,
                REFUSED,
                &[],
            ),
            (
                "levels/newdir/../meadowbrook.scene.json",
                true,
                true,
                REFUSED,
                &[],
            ),
            // A `..` after a link is taken from where it leads: another folder's new map.
            (
                "alt/newdir/../../scenes/meadowbrook.scene.json",
                true,
                true,
                "other/scenes/meadowbrook.scene.json",
                &[
                    "other/deeper/newdir/",
                    "other/scenes/",
                    "other/scenes/meadowbrook.scene.json",
                ],
            ),
            // The held map clean, and the map shown, through a folder the save makes: saved under
            // Files' key, as through an existing folder (the clean held copy is dropped, as there).
            (
                "newdir/../scenes/meadowbrook.scene.json",
                true,
                false,
                MAIN_MAP,
                &["newdir/", MAIN_MAP],
            ),
            (
                "newdir/../scenes/meadowbrook.scene.json",
                false,
                false,
                MAIN_MAP,
                &["newdir/", MAIN_MAP],
            ),
            (
                "newdir/../scenes/meadowbrook.scene.json",
                false,
                true,
                MAIN_MAP,
                &["newdir/", MAIN_MAP],
            ),
            // New maps through folders the save makes, beside the held map's unsaved edits: under
            // Files' key where the path has a `..`, as written where it has none (through a link
            // inside the project, the link's spelling, as for an existing folder).
            (
                "newdir/third.scene.json",
                true,
                true,
                "newdir/third.scene.json",
                &["newdir/", "newdir/third.scene.json"],
            ),
            (
                "newdir/../scenes/third.scene.json",
                true,
                true,
                "scenes/third.scene.json",
                &["newdir/", "scenes/third.scene.json"],
            ),
            (
                "newdir/sub/../third.scene.json",
                true,
                true,
                "newdir/third.scene.json",
                &["newdir/", "newdir/sub/", "newdir/third.scene.json"],
            ),
            (
                "newdir/../newdir2/meadowbrook.scene.json",
                true,
                true,
                "newdir2/meadowbrook.scene.json",
                &["newdir/", "newdir2/", "newdir2/meadowbrook.scene.json"],
            ),
            (
                "levels/newdir/../third.scene.json",
                true,
                true,
                "scenes/third.scene.json",
                &["scenes/newdir/", "scenes/third.scene.json"],
            ),
            (
                "levels/newdir/third.scene.json",
                true,
                true,
                "levels/newdir/third.scene.json",
                &["scenes/newdir/", "scenes/newdir/third.scene.json"],
            ),
            // Through the link `out` that leads out of the project: written there.
            (
                "out/newdir/../meadowbrook.scene.json",
                true,
                true,
                "out/newdir/../meadowbrook.scene.json",
                &[],
            ),
        ];
        let project = || {
            let project = meadowbrook();
            let root = project.path();
            // Not as Studio writes it, so a save over the map changes its bytes.
            let map: serde_json::Value =
                serde_json::from_slice(&std::fs::read(root.join(MAIN_MAP)).unwrap()).unwrap();
            std::fs::write(root.join(MAIN_MAP), map.to_string()).unwrap();
            std::fs::copy(root.join(MAIN_MAP), root.join(SECOND_MAP)).unwrap();
            std::os::unix::fs::symlink(root.join("scenes"), root.join("levels")).unwrap();
            std::fs::create_dir_all(root.join("other/deeper")).unwrap();
            std::os::unix::fs::symlink(root.join("other/deeper"), root.join("alt")).unwrap();
            let outside = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(outside.path(), root.join("out")).unwrap();
            (project, outside)
        };
        for &(rel, in_another_tab, unsaved, saved_as, added) in cases {
            let case = format!("{rel}, in another tab {in_another_tab}, unsaved {unsaved}");
            let (project, outside) = project();
            let root = project.path();
            let before = files_under(root);
            let mut studio = map_session_on(root, in_another_tab, unsaved);
            let held_before = studio.parked_map_states();
            let shown_before = (studio.current_map_path(), studio.doc.entities.len());
            let typed = format!("{}/{rel}", root.display());
            through_scene_dialog(
                &mut studio,
                crate::state::CommandAction::SaveSceneAsModal,
                &typed,
                "Save Scene",
                "",
            );
            let after = files_under(root);
            if saved_as == REFUSED {
                assert_eq!(after, before, "{case}: nothing written");
                assert_eq!(
                    studio.last_error_banner.as_deref(),
                    Some(refused_words.as_str()),
                    "{case}"
                );
                assert_eq!(
                    studio.modal,
                    Some(StudioModal::SaveSceneAs {
                        input_path: typed.clone()
                    }),
                    "{case}: the dialog stays open"
                );
                assert_eq!(
                    (studio.current_map_path(), studio.doc.entities.len()),
                    shown_before,
                    "{case}"
                );
                assert_eq!(map_tabs(&studio), [MAIN_MAP, SECOND_MAP], "{case}");
                assert_eq!(studio.parked_map_states(), held_before, "{case}");
                assert!(
                    held_before
                        .iter()
                        .any(|(key, _, dirty, _, entities)| key == MAIN_MAP
                            && *dirty
                            && *entities == 12),
                    "{case}: {held_before:?}"
                );
                continue;
            }
            assert_eq!(studio.last_error_banner, None, "{case}");
            assert_eq!(studio.modal, None, "{case}");
            assert_eq!(studio.current_map_path(), saved_as, "{case}");
            assert_eq!(studio.doc.entities.len(), shown_before.1, "{case}");
            assert!(!studio.undo.is_dirty(), "{case}");
            let mut tabs = vec![saved_as.to_owned()];
            if in_another_tab && saved_as != MAIN_MAP {
                tabs.insert(0, MAIN_MAP.to_owned());
            }
            assert_eq!(map_tabs(&studio), tabs, "{case}");
            // The held copy is kept as it was, but for a clean copy of the map saved over,
            // which the map shown replaces, as through an existing folder.
            let held_after: Vec<_> = held_before
                .iter()
                .filter(|(key, ..)| key != saved_as)
                .cloned()
                .collect();
            assert_eq!(studio.parked_map_states(), held_after, "{case}");
            let changed: Vec<&str> = after
                .iter()
                .filter(|file| !before.contains(file))
                .map(|(rel, _)| rel.as_str())
                .collect();
            assert_eq!(changed, added, "{case}");
            assert!(
                before
                    .iter()
                    .all(|(rel, _)| after.iter().any(|(r, _)| r == rel)),
                "{case}: nothing removed"
            );
            if rel.starts_with("out/") {
                assert_eq!(
                    files_under(outside.path())
                        .into_iter()
                        .map(|(rel, _)| rel)
                        .collect::<Vec<_>>(),
                    ["meadowbrook.scene.json", "newdir/"],
                    "{case}"
                );
            }
        }

        // Each spelling through folders the save makes is refused, or saved and held, exactly as
        // its twin through an existing folder's `..` is: the map shown, its tabs, the held
        // copies, the banner, the dialog and the files.
        let record = |typed: &str, in_another_tab: bool, unsaved: bool| {
            let (project, _outside) = project();
            let root = project.path();
            let mut studio = map_session_on(root, in_another_tab, unsaved);
            let before = files_under(root);
            through_scene_dialog(
                &mut studio,
                crate::state::CommandAction::SaveSceneAsModal,
                &format!("{}/{typed}", root.display()),
                "Save Scene",
                "",
            );
            let changed: Vec<String> = files_under(root)
                .into_iter()
                .filter(|(rel, len)| {
                    // Beside the folders the save makes.
                    !before.contains(&(rel.clone(), *len))
                        && !(rel.ends_with('/') && rel.contains("newdir"))
                })
                .map(|(rel, _)| rel)
                .collect();
            (
                studio.last_error_banner.clone(),
                studio.modal.is_some(),
                studio.current_map_path(),
                studio.doc.entities.len(),
                map_tabs(&studio),
                studio
                    .parked_map_states()
                    .into_iter()
                    .map(|(key, path, dirty, revision, entities)| {
                        let path = path.strip_prefix(root).map(std::path::Path::to_path_buf);
                        (key, path, dirty, revision, entities)
                    })
                    .collect::<Vec<_>>(),
                changed,
            )
        };
        for (made, twin) in [
            (
                "newdir/../scenes/meadowbrook.scene.json",
                "scenes/../scenes/meadowbrook.scene.json",
            ),
            (
                "newdir/a/../../scenes/third.scene.json",
                "behaviors/../scenes/third.scene.json",
            ),
            (
                "levels/newdir/../third.scene.json",
                "scenes/../levels/third.scene.json",
            ),
        ] {
            for (in_another_tab, unsaved) in
                [(true, true), (true, false), (false, false), (false, true)]
            {
                assert_eq!(
                    record(made, in_another_tab, unsaved),
                    record(twin, in_another_tab, unsaved),
                    "{made}, in another tab {in_another_tab}, unsaved {unsaved}"
                );
            }
        }

        // A copy of the main map saved as through a folder the save made (`newdir/..`), edited,
        // then left for the second map, is held as the main map, so Save Scene As of its Files
        // spelling, through an existing folder's `..` and through another folder the save would
        // make is refused, writing nothing, as for a copy saved through an existing folder's
        // `..`. It used to be held under `newdir/../…`, a second key, and Save Scene As of its
        // Files spelling wrote over it. Where the main map is held with unsaved edits under a
        // spelling outside the project (saved as through a link from outside to the project
        // folder), Studio matches the held copy by no spelling, but all three resolve to its file,
        // so all three are refused in the held copy's words and write nothing (item 324). They
        // used to write over the main map's file (the outside link remain).
        for (state, saved_through) in [
            ("saved through a folder the save made", "newdir/.."),
            ("saved through an existing folder", "scenes/.."),
            ("a spelling outside the project", ""),
        ] {
            let mut outcomes = Vec::new();
            for typed in [
                "scenes/meadowbrook.scene.json",
                "scenes/../scenes/meadowbrook.scene.json",
                "newdir2/../scenes/meadowbrook.scene.json",
            ] {
                let (project, _outside) = project();
                let root = project.path();
                let away = tempfile::tempdir().unwrap();
                let mut studio = map_session_on(root, false, false);
                let held = if saved_through.is_empty() {
                    let alias = away.path().join("alias");
                    std::os::unix::fs::symlink(root, &alias).unwrap();
                    studio.save_scene_to(&alias.join(MAIN_MAP)).unwrap();
                    studio
                        .place_prefab_at("npc.villager", Vec2::new(-192.0, 64.0))
                        .unwrap();
                    studio.open_project_file(SECOND_MAP);
                    alias.join(MAIN_MAP).display().to_string()
                } else {
                    through_scene_dialog(
                        &mut studio,
                        crate::state::CommandAction::SaveSceneAsModal,
                        &format!("{}/{saved_through}/{MAIN_MAP}", root.display()),
                        "Save Scene",
                        "",
                    );
                    studio
                        .place_prefab_at("npc.villager", Vec2::new(-192.0, 64.0))
                        .unwrap();
                    studio.open_project_file(SECOND_MAP);
                    MAIN_MAP.to_owned()
                };
                assert_eq!(
                    studio
                        .parked_map_states()
                        .into_iter()
                        .map(|(key, _, dirty, _, _)| (key, dirty))
                        .collect::<Vec<_>>(),
                    [(held.clone(), true)],
                    "{state}, {typed}"
                );
                // A trailing line break on disk, which a save does not write, tells a write.
                let mut before = std::fs::read(root.join(MAIN_MAP)).unwrap();
                before.push(b'\n');
                std::fs::write(root.join(MAIN_MAP), &before).unwrap();
                let files_before = files_under(root);
                through_scene_dialog(
                    &mut studio,
                    crate::state::CommandAction::SaveSceneAsModal,
                    &format!("{}/{typed}", root.display()),
                    "Save Scene",
                    "",
                );
                let wrote = std::fs::read(root.join(MAIN_MAP)).unwrap() != before;
                if !wrote {
                    assert_eq!(files_under(root), files_before, "{state}, {typed}");
                }
                // The held copy's outside spelling names this case's own temporary folder.
                let banner = studio.last_error_banner.clone();
                let banner = if saved_through.is_empty() {
                    banner.map(|banner| banner.replace(&held, "<held>"))
                } else {
                    banner
                };
                outcomes.push((banner, wrote));
            }
            let expected = if saved_through.is_empty() {
                (
                    Some("I/O error: Map <held> has unsaved edits in another tab.".to_owned()),
                    false,
                )
            } else {
                (Some(refused_words.clone()), false)
            };
            assert_eq!(
                outcomes,
                [expected.clone(), expected.clone(), expected],
                "{state}"
            );
        }

        // A path through a link from outside to the project folder keeps its spelling, as
        // before, while relative Save Scene As paths resolve against the open project folder
        // (directly or climbing through `..`). All resolve to the main map's file, held with
        // unsaved edits, so all are refused in its words and write nothing (item 324 / T-315).
        for how in [
            "through a link from outside",
            "relative to the project folder",
            "relative climbing through parent",
        ] {
            let mut outcomes = Vec::new();
            for via in ["scenes/../", "newdir/../"] {
                let (spelled, _outside) = project();
                let root = spelled.path();
                let away = tempfile::tempdir().unwrap();
                let alias = away.path().join("alias");
                std::os::unix::fs::symlink(root, &alias).unwrap();
                let typed = match how {
                    "through a link from outside" => format!("{}/{via}{MAIN_MAP}", alias.display()),
                    "relative to the project folder" => format!("{via}{MAIN_MAP}"),
                    _ => format!(
                        "../{}/{via}{MAIN_MAP}",
                        root.file_name().unwrap().to_string_lossy()
                    ),
                };
                let mut studio = map_session_on(root, true, true);
                // A trailing line break on disk, which a save does not write, tells a write.
                let mut before = std::fs::read(root.join(MAIN_MAP)).unwrap();
                before.push(b'\n');
                std::fs::write(root.join(MAIN_MAP), &before).unwrap();
                through_scene_dialog(
                    &mut studio,
                    crate::state::CommandAction::SaveSceneAsModal,
                    &typed,
                    "Save Scene",
                    "",
                );
                outcomes.push((
                    studio.last_error_banner.clone(),
                    std::fs::read(root.join(MAIN_MAP)).unwrap() != before,
                ));
            }
            let refused = (Some(refused_words.clone()), false);
            assert_eq!(outcomes, [refused.clone(), refused], "{how}");
        }

        // The project opened through a link from outside to its folder: its folder is resolved
        // to judge the map, so the save through a folder it would create is refused there too.
        let (linked, _outside) = project();
        let away = tempfile::tempdir().unwrap();
        let alias = away.path().join("alias");
        std::os::unix::fs::symlink(linked.path(), &alias).unwrap();
        let before = files_under(linked.path());
        let mut studio = map_session_on(&alias, true, true);
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::SaveSceneAsModal,
            &format!("{}/newdir/../{MAIN_MAP}", alias.display()),
            "Save Scene",
            "",
        );
        assert_eq!(
            studio.last_error_banner.as_deref(),
            Some(refused_words.as_str())
        );
        assert_eq!(files_under(linked.path()), before);

        // A path through a file fails as before, writing nothing (but for a folder made before
        // the failure, as before), and keeps the map shown.
        for (rel, made, error) in [
            (
                format!("{MAIN_MAP}/x/../y.scene.json"),
                None,
                "Not a directory",
            ),
            (
                format!("newdir/../{MAIN_MAP}/y.scene.json"),
                Some("newdir/"),
                "File exists",
            ),
        ] {
            let (project, _outside) = project();
            let root = project.path();
            let before = files_under(root);
            let mut studio = map_session_on(root, true, true);
            let typed = format!("{}/{rel}", root.display());
            through_scene_dialog(
                &mut studio,
                crate::state::CommandAction::SaveSceneAsModal,
                &typed,
                "Save Scene",
                "",
            );
            let added: Vec<String> = files_under(root)
                .into_iter()
                .filter(|file| !before.contains(file))
                .map(|(rel, _)| rel)
                .collect();
            assert_eq!(added, Vec::from_iter(made.map(str::to_owned)), "{rel}");
            assert_eq!(studio.current_map_path(), SECOND_MAP, "{rel}");
            assert_eq!(map_tabs(&studio), [MAIN_MAP, SECOND_MAP], "{rel}");
            assert!(
                studio
                    .last_error_banner
                    .as_deref()
                    .is_some_and(|b| b.starts_with(&format!("Failed to save `{typed}`"))
                        && b.contains(error)),
                "{rel}: {:?}",
                studio.last_error_banner
            );
        }

        // A `..` that climbs out of the project through a folder the save makes: written
        // outside, as before, under the path as written (the save makes `newdir` inside).
        let holder = tempfile::tempdir().unwrap();
        let project = meadowbrook();
        let root = holder.path().join("project");
        // Both temporary folders are on one file system.
        std::fs::rename(project.path(), &root).unwrap();
        std::fs::copy(root.join(MAIN_MAP), root.join(SECOND_MAP)).unwrap();
        let before = std::fs::read(root.join(MAIN_MAP)).unwrap();
        let mut studio = map_session_on(&root, true, true);
        let typed = format!(
            "{}/newdir/../../away/meadowbrook.scene.json",
            root.display()
        );
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::SaveSceneAsModal,
            &typed,
            "Save Scene",
            "",
        );
        assert_eq!(studio.last_error_banner, None);
        assert_eq!(
            studio.current_map_path(),
            "newdir/../../away/meadowbrook.scene.json"
        );
        assert!(holder.path().join("away/meadowbrook.scene.json").is_file());
        assert!(root.join("newdir").is_dir());
        assert_eq!(std::fs::read(root.join(MAIN_MAP)).unwrap(), before);
    }

    #[cfg(unix)]
    /// Save Scene As onto a map file that is itself a link, through folders the save makes
    /// (`newdir/../scenes/linked.scene.json`), writes through the link and keeps it, as through
    /// an existing folder's `..` and as written (item 167). It used to replace the link with a
    /// regular file holding the map, leaving the file the link leads to as it was: the save
    /// looked for the link before it made the folders, so it found nothing there.
    ///
    /// Each spelling gives the same record: the link and where it leads, the files written
    /// (beside the folders the save makes), the map shown, its key (the link's own name, as
    /// before), the tabs, the held copies, the banner and the dialog. That holds for a link
    /// relative to its folder or absolute, to a map, to a new map, and, as before, to a file
    /// outside the project. A link to the map held in another tab with unsaved edits is
    /// refused with that map's banner and nothing is written, as its own spelling is (item
    /// 324). It used to be written through the link unrefused, because the refusal compared
    /// only keys and a link file keeps its own key, so the held map's file was replaced under
    /// its unsaved edits.
    #[test]
    fn save_scene_as_onto_a_linked_map_through_folders_it_makes_writes_through_the_link() {
        // (where the link leads, the file the save writes, the main map held in another tab
        // with an unsaved edit)
        for (target, written, held) in [
            ("second.scene.json", SECOND_MAP, false),
            ("ABSOLUTE", SECOND_MAP, false),
            ("second.scene.json", SECOND_MAP, true),
            ("missing.scene.json", "scenes/missing.scene.json", false),
            ("OUTSIDE", "", false),
            ("meadowbrook.scene.json", MAIN_MAP, true),
        ] {
            let mut records = Vec::new();
            for via in ["", "scenes/../", "newdir/../", "newdir/a/../../"] {
                let case = format!("{target} via `{via}`, held {held}");
                let project = meadowbrook();
                let root = project.path();
                let outside = tempfile::tempdir().unwrap();
                let outside_map = outside.path().join("o.scene.json");
                std::fs::copy(root.join(MAIN_MAP), root.join(SECOND_MAP)).unwrap();
                std::fs::copy(root.join(MAIN_MAP), &outside_map).unwrap();
                let leads_to = match target {
                    "ABSOLUTE" => root.join(SECOND_MAP),
                    "OUTSIDE" => outside_map.clone(),
                    relative => relative.into(),
                };
                let link = root.join("scenes/linked.scene.json");
                std::os::unix::fs::symlink(&leads_to, &link).unwrap();
                // A trailing line break on disk, which a save does not write, tells a write.
                for file in [
                    root.join(MAIN_MAP),
                    root.join(SECOND_MAP),
                    outside_map.clone(),
                ] {
                    let mut bytes = std::fs::read(&file).unwrap();
                    bytes.push(b'\n');
                    std::fs::write(&file, bytes).unwrap();
                }
                let before = (files_under(root), files_under(outside.path()));
                let mut studio = map_session_on(root, held, held);
                through_scene_dialog(
                    &mut studio,
                    crate::state::CommandAction::SaveSceneAsModal,
                    &format!("{}/{via}scenes/linked.scene.json", root.display()),
                    "Save Scene",
                    "",
                );
                assert_eq!(std::fs::read_link(&link).ok(), Some(leads_to), "{case}");
                let written = if written.is_empty() {
                    outside_map.clone()
                } else {
                    root.join(written)
                };
                let saved = std::fs::read(&written).unwrap();
                // The link leads to the map held in another tab with unsaved edits.
                let refused = target == "meadowbrook.scene.json" && held;
                if refused {
                    assert_eq!(saved.last(), Some(&b'\n'), "{case}: {}", written.display());
                    assert_eq!(
                        studio.last_error_banner.as_deref(),
                        Some(
                            "I/O error: Map scenes/meadowbrook.scene.json has unsaved edits in another tab."
                        ),
                        "{case}"
                    );
                    assert_eq!(studio.current_map_path(), SECOND_MAP, "{case}");
                } else {
                    assert_ne!(saved.last(), Some(&b'\n'), "{case}: {}", written.display());
                    assert_eq!(studio.last_error_banner, None, "{case}");
                    assert_eq!(
                        studio.current_map_path(),
                        "scenes/linked.scene.json",
                        "{case}"
                    );
                }
                let changed = |before: &[(String, (u64, u64))],
                               after: Vec<(String, (u64, u64))>| {
                    after
                        .into_iter()
                        .filter(|file| !before.contains(file) && !file.0.starts_with("newdir"))
                        .map(|(rel, _)| rel)
                        .collect::<Vec<_>>()
                };
                let made: Vec<String> = files_under(root)
                    .into_iter()
                    .filter(|file| file.0.starts_with("newdir"))
                    .map(|(rel, _)| rel)
                    .collect();
                // A refused save makes no folders.
                let expected: &[&str] = match via {
                    _ if refused => &[],
                    "newdir/../" => &["newdir/"],
                    "newdir/a/../../" => &["newdir/", "newdir/a/"],
                    _ => &[],
                };
                assert_eq!(made, expected, "{case}");
                records.push((
                    changed(&before.0, files_under(root)),
                    changed(&before.1, files_under(outside.path())),
                    saved,
                    studio.modal.is_some(),
                    map_tabs(&studio),
                    studio
                        .parked_map_states()
                        .into_iter()
                        .map(|(key, _, dirty, revision, entities)| (key, dirty, revision, entities))
                        .collect::<Vec<_>>(),
                ));
            }
            assert!(
                records.windows(2).all(|pair| pair[0] == pair[1]),
                "{target}, held {held}: {:#?}",
                records
                    .iter()
                    .map(|record| (&record.0, &record.1, record.3, &record.4, &record.5))
                    .collect::<Vec<_>>()
            );
        }
    }

    /// A map target that resolves to the file of the map held in another tab with unsaved
    /// edits is refused however it is spelled (item 324): New Scene whose `scenes/<name>`
    /// target is a link to that map, and Save Scene As through a folder link from outside the
    /// project, which keeps its spelling as written. Each is refused with the held map's
    /// banner, the held map's file and edits are kept, and the map shown stays as it was. Both
    /// used to replace the held map's file, because the refusal compared only keys.
    #[cfg(unix)]
    #[test]
    fn a_map_target_resolving_to_a_held_unsaved_map_is_refused_however_spelled() {
        let refused = format!("Map {MAIN_MAP} has unsaved edits in another tab.");
        for how in ["new scene onto a link", "save as from outside"] {
            let project = meadowbrook();
            let root = project.path();
            std::fs::copy(root.join(MAIN_MAP), root.join(SECOND_MAP)).unwrap();
            let outside = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(root.join(MAIN_MAP), root.join("scenes/north.scene.json"))
                .unwrap();
            std::os::unix::fs::symlink(root, outside.path().join("alias")).unwrap();
            let main_before = std::fs::read(root.join(MAIN_MAP)).unwrap();
            let mut studio = map_session_on(root, true, true);
            assert_eq!(studio.current_map_path(), SECOND_MAP, "{how}");
            match how {
                "new scene onto a link" => studio.new_blank_scene("North", 16),
                _ => through_scene_dialog(
                    &mut studio,
                    crate::state::CommandAction::SaveSceneAsModal,
                    &format!("{}/alias/{MAIN_MAP}", outside.path().display()),
                    "Save Scene",
                    "",
                ),
            }
            let banner = studio.last_error_banner.clone().unwrap_or_default();
            assert!(banner.ends_with(&refused), "{how}: {banner}");
            assert_eq!(
                std::fs::read(root.join(MAIN_MAP)).unwrap(),
                main_before,
                "{how}"
            );
            assert_eq!(studio.current_map_path(), SECOND_MAP, "{how}");
            assert!(
                studio
                    .parked_map_states()
                    .into_iter()
                    .any(|(key, _, dirty, _, _)| key == MAIN_MAP && dirty),
                "{how}"
            );
        }
    }

    /// The paths Open Scene and Save Scene As leave as written still behave as before: a
    /// missing map fails in the same words and leaves the session as it was;
    /// another project's map through a `..` segment that climbs out of the project is still
    /// held under that path; a link from outside the project to its folder, and a path relative
    /// to Studio's working folder, still open as another project's map, as another project's
    /// map as written does; a map no tab holds, opened or saved as through a link inside the
    /// project, keeps the link's spelling; a map file that is itself a link keeps its own name;
    /// a project whose manifest names its map through a link inside it holds the map under
    /// that name until it is opened or saved as through Files' own spelling of it, as is a map
    /// held under a spelling outside the project; and Save Scene As through a folder the save
    /// would create, onto a map held in another tab with unsaved edits, is refused as its own
    /// spelling is (item 165).
    #[cfg(unix)]
    #[test]
    fn other_open_scene_paths_open_as_before() {
        let other = meadowbrook();
        let project = linked_maps();
        let root = project.0.path();
        let name = root.file_name().unwrap().to_str().unwrap();
        let alias = opened_root(&project, "through a link from outside");
        std::os::unix::fs::symlink(root.join(MAIN_MAP), root.join("scenes/link.scene.json"))
            .unwrap();
        let cwd = std::env::current_dir().unwrap();
        let ups = "../".repeat(cwd.components().count() - 1);
        let open_beside = |typed: &str, in_another_tab: bool| {
            let mut studio = map_session_on(root, in_another_tab, false);
            through_scene_dialog(
                &mut studio,
                crate::state::CommandAction::OpenSceneModal,
                typed,
                "Open Scene",
                "",
            );
            studio
        };
        let open = |typed: &str| open_beside(typed, false);
        let at = root.display();

        // A missing map: the same failure through each spelling, and nothing else changes,
        // with the map shown or held in another tab. That includes the map's own name through
        // a folder that does not exist (`gone/..` does not resolve, so the path names no file),
        // which is not taken for the held map.
        for in_another_tab in [false, true] {
            let before = map_session(&map_session_on(root, in_another_tab, false), root);
            let mut reasons = Vec::new();
            for typed in [
                format!("{at}/scenes/missing.scene.json"),
                format!("{at}/../{name}/scenes/missing.scene.json"),
                format!("{at}/gone/../{MAIN_MAP}"),
            ] {
                let mut studio = open_beside(&typed, in_another_tab);
                let banner = studio.last_error_banner.take().unwrap_or_default();
                let prefix = format!("Failed to open `{typed}`: ");
                assert!(banner.starts_with(&prefix), "{typed}: {banner}");
                reasons.push(banner[prefix.len()..].to_owned());
                studio.modal = None;
                assert_eq!(map_session(&studio, root), before, "{typed}");
            }
            assert!(
                reasons.iter().all(|r| *r == reasons[0]),
                "the same words: {reasons:?}"
            );
        }

        // Another project's map through a `..` segment that climbs out of this project: held,
        // as before, under that path in this project.
        let other_name = other.path().file_name().unwrap().to_str().unwrap();
        let climbed = format!("../{other_name}/{MAIN_MAP}");
        let studio = open(&format!("{at}/{climbed}"));
        assert_eq!(studio.files.project_root.as_deref(), Some(root));
        assert_eq!(map_tabs(&studio), std::slice::from_ref(&climbed));
        assert_eq!(studio.current_map_path(), climbed);

        // Another project's map as written, this project's map through a link from outside it,
        // and a relative path that climbs out of `project_root` into another project: each opens
        // as another project's map under its resolved path, while a relative path inside
        // `project_root` stays inside `project_root`.
        let inside_rel = open(MAIN_MAP);
        assert_eq!(inside_rel.files.project_root.as_deref(), Some(root));
        assert_eq!(map_tabs(&inside_rel), [MAIN_MAP]);
        assert_eq!(inside_rel.current_map_path(), MAIN_MAP);

        let expected_other = other.path().join(MAIN_MAP).display().to_string();
        for (typed, expected) in [
            (expected_other.clone(), expected_other.clone()),
            (
                alias.join(MAIN_MAP).display().to_string(),
                alias.join(MAIN_MAP).display().to_string(),
            ),
            (climbed.clone(), expected_other),
        ] {
            let studio = open(&typed);
            assert_eq!(studio.files.project_root, None, "{typed}");
            assert_eq!(
                map_tabs(&studio),
                std::slice::from_ref(&expected),
                "{typed}"
            );
            assert_eq!(studio.current_map_path(), expected, "{typed}");
        }

        // Relative Open Scene and Save Scene As resolve against `project_root` when open (or
        // `current_dir` when none is open) so `Ctrl+S` always persists edits cleanly.
        let mut rooted = map_session_on(root, false, false);
        rooted
            .save_scene_to(std::path::Path::new("scenes/relative_copy.scene.json"))
            .unwrap();
        assert_eq!(
            rooted.scene_path,
            root.join("scenes/relative_copy.scene.json")
        );
        assert!(root.join("scenes/relative_copy.scene.json").is_file());
        let cell = glam::IVec2::new(0, 0);
        let next_tile = if rooted.doc.layer("Ground").unwrap().get_tile(cell) == 3 {
            1
        } else {
            3
        };
        rooted
            .paint_specific_tile_at("Ground", cell, next_tile, None)
            .unwrap();
        rooted.save_scene().unwrap();
        let reloaded = engine_scene::SceneDocument::from_json(
            &std::fs::read_to_string(root.join("scenes/relative_copy.scene.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(reloaded.layer("Ground").unwrap().get_tile(cell), next_tile);

        let cwd_rel = format!(
            "{ups}{}",
            other
                .path()
                .join(MAIN_MAP)
                .display()
                .to_string()
                .trim_start_matches('/')
        );
        let mut rootless = StudioState::new_with_sample();
        rootless.request_open_scene(cwd_rel).unwrap();
        assert!(
            rootless.scene_path.is_absolute(),
            "relative Open Scene without project_root must resolve to an absolute path"
        );
        assert!(rootless.has_open_workspace());
        let before_tile = rootless.doc.layer("Ground").unwrap().get_tile(cell);
        let edited_tile = if before_tile == 4 { 2 } else { 4 };
        rootless
            .paint_specific_tile_at("Ground", cell, edited_tile, None)
            .unwrap();
        rootless.save_scene().unwrap();
        let saved_other = engine_scene::SceneDocument::from_json(
            &std::fs::read_to_string(other.path().join(MAIN_MAP)).unwrap(),
        )
        .unwrap();
        assert_eq!(
            saved_other.layer("Ground").unwrap().get_tile(cell),
            edited_tile
        );

        // A map held under a spelling outside the project (saved as through the link from
        // outside) takes Files' spelling, as before, when opened as Files spells it.
        let mut studio = map_session_on(root, false, false);
        studio.save_scene_to(&alias.join(MAIN_MAP)).unwrap();
        let outside = alias.join(MAIN_MAP).display().to_string();
        assert_eq!(map_tabs(&studio), std::slice::from_ref(&outside));
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::OpenSceneModal,
            &format!("{at}/{MAIN_MAP}"),
            "Open Scene",
            "",
        );
        assert_eq!(map_tabs(&studio), [MAIN_MAP]);
        assert_eq!(studio.current_map_path(), MAIN_MAP);

        // Save Scene As through a folder that does not exist yet (`newdir/..`, which the save
        // would create) onto the map held in another tab with unsaved edits is refused in the
        // same words as the map's own spelling (item 165; it used to be written over), and
        // creates no folder.
        let mut studio = map_session_on(root, true, true);
        let typed = format!("{at}/newdir/../{MAIN_MAP}");
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::SaveSceneAsModal,
            &typed,
            "Save Scene",
            "",
        );
        assert_eq!(studio.current_map_path(), SECOND_MAP);
        assert_eq!(
            studio.last_error_banner.as_deref(),
            Some(format!("I/O error: Map {MAIN_MAP} has unsaved edits in another tab.").as_str())
        );
        assert!(!root.join("newdir").exists());

        // A map no tab holds, through a link inside the project, keeps the link's spelling:
        // opened (the second map, through the link to the project folder or to `scenes`) or
        // saved as (a new map).
        for (spelled, key) in [
            (
                format!("{at}/inner/{SECOND_MAP}"),
                format!("inner/{SECOND_MAP}"),
            ),
            (
                format!("{at}/levels/second.scene.json"),
                "levels/second.scene.json".to_owned(),
            ),
        ] {
            let studio = open(&spelled);
            assert_eq!(map_tabs(&studio), std::slice::from_ref(&key), "{spelled}");
            assert_eq!(studio.current_map_path(), key, "{spelled}");
        }
        let mut studio = map_session_on(root, false, false);
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::SaveSceneAsModal,
            &format!("{at}/levels/third.scene.json"),
            "Save Scene",
            "",
        );
        assert_eq!(map_tabs(&studio), ["levels/third.scene.json"]);
        assert_eq!(studio.current_map_path(), "levels/third.scene.json");
        std::fs::remove_file(root.join(THIRD_MAP)).unwrap();

        // A map file that is itself a link keeps its own name.
        let studio = open(&format!("{at}/scenes/link.scene.json"));
        assert_eq!(map_tabs(&studio), ["scenes/link.scene.json"]);
        assert_eq!(studio.current_map_path(), "scenes/link.scene.json");

        // A project whose manifest names its map through a link inside it holds the map under
        // that name, as before.
        opened_root(&project, "with its map named through a link");
        let studio = map_session_on(root, false, false);
        assert_eq!(map_tabs(&studio), ["levels/meadowbrook.scene.json"]);
        assert_eq!(studio.current_map_path(), "levels/meadowbrook.scene.json");
        // Opened or saved as through Files' own spelling, it takes that spelling, as before.
        let studio = open(&format!("{at}/{MAIN_MAP}"));
        assert_eq!(map_tabs(&studio), [MAIN_MAP], "opened as Files spells it");
        assert_eq!(studio.current_map_path(), MAIN_MAP);
        let mut studio = map_session_on(root, false, false);
        through_scene_dialog(
            &mut studio,
            crate::state::CommandAction::SaveSceneAsModal,
            &format!("{at}/{MAIN_MAP}"),
            "Save Scene",
            "",
        );
        assert_eq!(map_tabs(&studio), [MAIN_MAP], "saved as Files spells it");
        assert_eq!(studio.current_map_path(), MAIN_MAP);
    }

    /// Open Scene of a map Studio holds in another tab shows that map and closes the Open Scene
    /// dialog, and "Save & Continue" in the unsaved-changes prompt it raises closes the prompt,
    /// as opening any other map does; Recent Projects' Open of the map's file closes the Start
    /// screen likewise. They used to stay open over the map shown. The neighbours keep their
    /// results: Discard and Cancel close the prompt (Cancel keeps the map shown), Open Scene of
    /// the map shown and of a map no tab holds close the dialog, and a missing map fails, leaving
    /// the dialog open with what was typed and the failure in the banner.
    #[test]
    fn open_scene_of_a_map_in_another_tab_closes_its_dialog_as_any_open_does() {
        const CANCEL: &str = "Cancel (Keep Editing)";
        const RECENT: &str = "(Recent Projects)";
        // Meadowbrook (11 entities) with a second map, a copy of the first; one per case, as
        // Save & Continue writes the map.
        let project = || {
            let project = meadowbrook();
            let root = project.path();
            std::fs::copy(root.join(MAIN_MAP), root.join(SECOND_MAP)).unwrap();
            project
        };
        // (case, the main map in another tab, the main map with an unsaved edit (one more
        // entity), the map opened, the answer) -> (the map shown, its entity count, the tabs);
        // each leaves no dialog open, no unsaved edit shown and an empty banner.
        let cases = [
            (
                "in another tab",
                true,
                false,
                MAIN_MAP,
                "",
                MAIN_MAP,
                11,
                &[MAIN_MAP, SECOND_MAP][..],
            ),
            (
                "in another tab, unsaved",
                true,
                true,
                MAIN_MAP,
                "Save & Continue",
                MAIN_MAP,
                12,
                &[MAIN_MAP, SECOND_MAP],
            ),
            (
                "in another tab, unsaved",
                true,
                true,
                MAIN_MAP,
                "Discard Unsaved Changes",
                MAIN_MAP,
                11,
                &[MAIN_MAP],
            ),
            (
                "in another tab, unsaved",
                true,
                true,
                MAIN_MAP,
                CANCEL,
                SECOND_MAP,
                11,
                &[MAIN_MAP, SECOND_MAP],
            ),
            (
                "in another tab",
                true,
                false,
                MAIN_MAP,
                RECENT,
                MAIN_MAP,
                11,
                &[MAIN_MAP, SECOND_MAP],
            ),
            (
                "shown",
                false,
                false,
                MAIN_MAP,
                "",
                MAIN_MAP,
                11,
                &[MAIN_MAP],
            ),
            (
                "shown, unsaved",
                false,
                true,
                MAIN_MAP,
                "Save & Continue",
                MAIN_MAP,
                12,
                &[MAIN_MAP],
            ),
            (
                "in no tab",
                false,
                false,
                SECOND_MAP,
                "",
                SECOND_MAP,
                11,
                &[SECOND_MAP],
            ),
            (
                "in no tab, unsaved",
                false,
                true,
                SECOND_MAP,
                "Save & Continue",
                SECOND_MAP,
                11,
                &[SECOND_MAP],
            ),
            (
                "in no tab",
                false,
                false,
                SECOND_MAP,
                RECENT,
                SECOND_MAP,
                11,
                &[SECOND_MAP],
            ),
        ];
        for (case, in_another_tab, unsaved, opened, answer, shown, entities, tabs) in cases {
            let project = project();
            let root = project.path();
            let typed = root.join(opened).display().to_string();
            let mut studio = map_session_on(root, in_another_tab, unsaved);
            if answer == RECENT {
                studio.recent_projects.insert(
                    0,
                    crate::state::RecentProjectEntry {
                        name: "Meadowbrook".to_owned(),
                        path: typed.clone(),
                        opened_label: "Today".to_owned(),
                        is_missing: false,
                    },
                );
                open_recent(&mut studio, &typed);
            } else {
                through_scene_dialog(
                    &mut studio,
                    crate::state::CommandAction::OpenSceneModal,
                    &typed,
                    "Open Scene",
                    answer,
                );
            }
            assert_eq!(
                (
                    studio.current_map_path(),
                    studio.doc.entities.len(),
                    map_tabs(&studio),
                    format!("{:?}", studio.modal),
                    studio.undo.is_dirty(),
                    studio.last_error_banner.clone(),
                ),
                (
                    shown.to_owned(),
                    entities,
                    tabs.iter().map(|t| (*t).to_owned()).collect::<Vec<_>>(),
                    "None".to_owned(),
                    false,
                    None,
                ),
                "{case}, {opened}, {answer:?}"
            );
        }

        // A missing map fails, with the main map shown or in another tab.
        for in_another_tab in [false, true] {
            let project = project();
            let root = project.path();
            let mut studio = map_session_on(root, in_another_tab, false);
            let gone = root.join("scenes/gone.scene.json").display().to_string();
            through_scene_dialog(
                &mut studio,
                crate::state::CommandAction::OpenSceneModal,
                &gone,
                "Open Scene",
                "",
            );
            assert_eq!(
                studio.modal,
                Some(StudioModal::OpenScene {
                    input_path: gone.clone()
                })
            );
            assert!(
                studio
                    .last_error_banner
                    .as_deref()
                    .is_some_and(|b| b.starts_with(&format!("Failed to open `{gone}`"))),
                "{:?}",
                studio.last_error_banner
            );
        }
    }

    /// A Meadowbrook copy with a second script, `behaviors/a_only.pscript`.
    fn two_scripts() -> tempfile::TempDir {
        let project = meadowbrook();
        std::fs::copy(
            project.path().join("behaviors/guide.pscript"),
            project.path().join("behaviors/a_only.pscript"),
        )
        .unwrap();
        project
    }

    const GUIDE: &str = "behaviors/guide.pscript";
    const A_ONLY: &str = "behaviors/a_only.pscript";

    /// Opens a card on `rel` the way `opener` names: F2 on its selected row, or its row's
    /// right-click menu.
    fn open_card(panel: &mut Window, studio: &mut StudioState, opener: &str, rel: &str) {
        let name = rel.rsplit('/').next().unwrap();
        match opener {
            "Rename (F2)" => panel.f2_on(studio, rel),
            "Rename (menu)" => {
                let row = panel
                    .rect_where(name, |l, _, _| l.starts_with(&format!("{name} (")))
                    .center();
                panel.click_at(studio, row, egui::PointerButton::Secondary);
                panel.click(studio, "Rename…  (F2)");
            }
            _ => panel.move_from_menu(studio, name),
        }
        assert!(card_text(studio).is_some(), "{opener} on {rel}: a card");
    }

    /// Opens a card on `rel`, clicks into its box and presses Ctrl+Z: the card's text after.
    fn undone_in_new_card(
        panel: &mut Window,
        studio: &mut StudioState,
        opener: &str,
        rel: &str,
    ) -> Option<String> {
        open_card(panel, studio, opener, rel);
        let text = card_text(studio).unwrap();
        panel.focus_box(studio, &text);
        panel.key(studio, egui::Key::Z, egui::Modifiers::COMMAND);
        card_text(studio)
    }

    /// Types `typed` into the open card's box and lets it settle (egui saves an undo point once
    /// a change has stood for a second).
    fn type_and_settle(panel: &mut Window, studio: &mut StudioState, typed: &str) {
        let before = card_text(studio).unwrap();
        panel.focus_box(studio, &before);
        panel.type_text(studio, typed);
        panel.wait(studio, 15);
        assert_eq!(card_text(studio), Some(format!("{before}{typed}")), "typed");
    }

    /// A Rename or Move card opened after another one undoes as a fresh session's card does:
    /// Ctrl+Z in it brings back nothing typed in an earlier card. Each card kind's box used to
    /// keep one egui state, undo history included, so after text was typed into one card,
    /// Ctrl+Z in a later card of that kind put the earlier text back in its box
    /// (one confirm away from acting on it): for the same or another file of the project after
    /// Cancel, and
    /// after another project or a scene of another project opened while the card still showed.
    /// Now each card's box starts without that history, whichever way the card is opened (F2,
    /// or the row's menu).
    #[test]
    fn a_later_rename_or_move_card_undoes_as_a_fresh_card_does() {
        for opener in ["Rename (F2)", "Rename (menu)", "Move (menu)"] {
            for between in [
                "the same file again",
                "another file of the project",
                "another project opened",
                "a scene of another project opened",
            ] {
                let case = format!("{opener}, then {between}");
                let a = two_scripts();
                let b = two_scripts();
                let (root, later) = match between {
                    "the same file again" => (a.path(), GUIDE),
                    "another file of the project" => (a.path(), A_ONLY),
                    "another project opened" => (b.path(), A_ONLY),
                    _ => (b.path(), GUIDE),
                };
                let open_later = |s: &mut StudioState| {
                    if between.starts_with("a scene") {
                        s.open_scene_from(&root.join("scenes/meadowbrook.scene.json"))
                            .unwrap();
                    } else {
                        s.open_project_directory(root).unwrap();
                    }
                };
                // A fresh session's card.
                let mut fresh = StudioState::new_with_sample();
                open_later(&mut fresh);
                let mut panel = Window::files();
                panel.frame(&mut fresh, Vec::new());
                let fresh_card = undone_in_new_card(&mut panel, &mut fresh, opener, later);
                let expected = if opener.starts_with("Move") {
                    "behaviors"
                } else {
                    later.rsplit('/').next().unwrap()
                };
                assert_eq!(fresh_card.as_deref(), Some(expected), "{case}: fresh");

                let mut studio = StudioState::new_with_sample();
                studio.open_project_directory(a.path()).unwrap();
                let mut panel = Window::files();
                panel.frame(&mut studio, Vec::new());
                open_card(&mut panel, &mut studio, opener, GUIDE);
                type_and_settle(&mut panel, &mut studio, "_typed");
                let within =
                    between == "the same file again" || between == "another file of the project";
                if within {
                    panel.click(&mut studio, "Cancel");
                } else {
                    // The open drops the card still showing (item 134's reset, or Files
                    // starting afresh for a scene of another project).
                    open_later(&mut studio);
                }
                assert_eq!(card_text(&studio), None, "{case}: closed");
                panel.frame(&mut studio, Vec::new());
                assert_eq!(
                    undone_in_new_card(&mut panel, &mut studio, opener, later),
                    fresh_card,
                    "{case}: as a fresh card"
                );
            }
        }
    }

    /// A card keeps its own undo and redo, the Rename and Move boxes keep separate histories,
    /// and Cancel, a confirm, an open refused for unsaved edits, an open that fails to load a
    /// map and reopening the current project keep their results.
    #[test]
    fn a_rename_or_move_card_keeps_its_own_undo_and_its_results() {
        let a = two_scripts();
        let b = two_scripts();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(a.path()).unwrap();
        let mut panel = Window::files();
        panel.frame(&mut studio, Vec::new());
        let bytes = |root: &std::path::Path| {
            let mut out = Vec::new();
            for dir in ["behaviors", "scenes"] {
                for e in std::fs::read_dir(root.join(dir)).unwrap() {
                    let path = e.unwrap().path();
                    out.push((path.clone(), std::fs::read(path).unwrap()));
                }
            }
            out.sort();
            out
        };
        let start = bytes(a.path());

        // Ctrl+Z in a Move card after text was typed in a Rename card brings back nothing, as
        // before (the boxes have their own ids; with each card's box cleared on opening, a shared
        // id would now behave the same).
        open_card(&mut panel, &mut studio, "Rename (F2)", GUIDE);
        type_and_settle(&mut panel, &mut studio, "_typed");
        panel.click(&mut studio, "Cancel");
        open_card(&mut panel, &mut studio, "Move (menu)", A_ONLY);
        panel.focus_box(&mut studio, "behaviors");
        panel.key(&mut studio, egui::Key::Z, egui::Modifiers::COMMAND);
        assert_eq!(
            card_text(&studio).as_deref(),
            Some("behaviors"),
            "separate histories"
        );
        panel.click(&mut studio, "Cancel");

        // Each part below starts in a fresh window, so earlier parts' typing cannot reach it.
        // Undo and redo within one card, of either kind.
        let mut panel = Window::files();
        panel.frame(&mut studio, Vec::new());
        for (opener, initial) in [
            ("Rename (F2)", "a_only.pscript"),
            ("Move (menu)", "behaviors"),
        ] {
            open_card(&mut panel, &mut studio, opener, A_ONLY);
            type_and_settle(&mut panel, &mut studio, "_y");
            panel.key(&mut studio, egui::Key::Z, egui::Modifiers::COMMAND);
            assert_eq!(
                card_text(&studio).as_deref(),
                Some(initial),
                "{opener}: undo"
            );
            panel.key(
                &mut studio,
                egui::Key::Z,
                egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
            );
            assert_eq!(
                card_text(&studio),
                Some(format!("{initial}_y")),
                "{opener}: redo"
            );
            panel.click(&mut studio, "Cancel");
        }
        assert_eq!(bytes(a.path()), start, "Cancel changes nothing");

        // A card open across a refused open, a failed open and reopening the current project
        // keeps its text and its own history.
        let mut panel = Window::files();
        panel.frame(&mut studio, Vec::new());
        open_card(&mut panel, &mut studio, "Rename (F2)", GUIDE);
        type_and_settle(&mut panel, &mut studio, "_k");
        studio
            .set_entity_property(
                engine_scene::SceneEntityId(2),
                "engine.name",
                "value",
                serde_json::json!("Edited"),
                None,
            )
            .unwrap();
        let refused = studio
            .open_project_directory(b.path())
            .unwrap_err()
            .to_string();
        assert!(refused.contains("Save or discard"), "refused: {refused}");
        studio.undo().unwrap();
        let empty = tempfile::tempdir().unwrap();
        let failed = studio
            .open_project_directory(empty.path())
            .unwrap_err()
            .to_string();
        assert!(
            !failed.contains("Save or discard"),
            "a load failure: {failed}"
        );
        studio.open_project_directory(a.path()).unwrap();
        panel.frame(&mut studio, Vec::new());
        assert_eq!(
            card_text(&studio).as_deref(),
            Some("guide.pscript_k"),
            "the card kept"
        );
        panel.focus_box(&mut studio, "guide.pscript_k");
        panel.key(&mut studio, egui::Key::Z, egui::Modifiers::COMMAND);
        assert_eq!(
            card_text(&studio).as_deref(),
            Some("guide.pscript"),
            "its own history kept"
        );
        panel.click(&mut studio, "Cancel");

        // A confirm renames the file, as before.
        let mut panel = Window::files();
        panel.frame(&mut studio, Vec::new());
        open_card(&mut panel, &mut studio, "Rename (F2)", A_ONLY);
        panel.focus_box(&mut studio, "a_only.pscript");
        panel.key(&mut studio, egui::Key::A, egui::Modifiers::COMMAND);
        panel.type_text(&mut studio, "renamed.pscript");
        panel.click(&mut studio, "Rename");
        assert_eq!(card_text(&studio), None, "confirmed");
        assert!(
            a.path().join("behaviors/renamed.pscript").is_file(),
            "renamed"
        );
        assert!(!a.path().join(A_ONLY).exists(), "renamed");
    }

    /// Draws the full Script Workspace.
    fn full_script_panel(
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        studio: &mut StudioState,
        ui_state: &mut StudioUiInteraction,
    ) {
        crate::script_ui::draw_script_workspace(
            ui,
            ctx,
            studio,
            ui_state,
            egui::TextureId::default(),
            false,
        );
    }

    /// Draws the split pane beside the map.
    fn split_script_panel(
        ui: &mut egui::Ui,
        _: &egui::Context,
        studio: &mut StudioState,
        ui_state: &mut StudioUiInteraction,
    ) {
        crate::files_ui::draw_side_by_side_script_pane(ui, studio, ui_state);
    }

    fn script_panel(split: bool) -> DrawPanel {
        if split {
            split_script_panel
        } else {
            full_script_panel
        }
    }

    /// A fresh window with the split pane (`split`) or the full Script Workspace.
    fn script_window(split: bool) -> Window {
        Window::new(script_panel(split), egui::vec2(1400.0, 900.0))
    }

    /// The script the active document holds: its path, its text and whether it is unsaved.
    fn shown(studio: &StudioState) -> (String, String, bool) {
        let d = studio.scripts.active_doc().unwrap();
        (d.asset_path.clone(), d.source.clone(), d.is_dirty())
    }

    /// Opens `rel` as Files' "Open beside Map" does (`split`) or as opening its row does (Enter or
    /// a double-click), in the Text view (set as its toggle sets it).
    fn show_script(w: &mut Window, studio: &mut StudioState, split: bool, rel: &str) {
        if split {
            studio.open_project_file_beside_map(rel);
        } else {
            studio.open_project_file(rel);
        }
        studio.scripts.view_mode = crate::script_workspace::ScriptViewMode::Text;
        w.frame(studio, Vec::new());
        assert_eq!(shown(studio).0, rel, "shown");
    }

    /// Clicks into the shown script's text box and presses Ctrl+Z twice (the click moves the
    /// box's cursor, which egui records as a step of its own): the script after.
    fn undone_in_box(w: &mut Window, studio: &mut StudioState) -> (String, String, bool) {
        let text = shown(studio).1;
        w.focus_box(studio, &text);
        for _ in 0..2 {
            w.key(studio, egui::Key::Z, egui::Modifiers::COMMAND);
        }
        shown(studio)
    }

    /// Types into the shown script's text box, which has focus, and lets it settle.
    fn type_into_box(w: &mut Window, studio: &mut StudioState, typed: &str) {
        let before = shown(studio).1;
        w.type_text(studio, typed);
        w.wait(studio, 15);
        let after = shown(studio);
        assert!(
            after.1.contains(typed) && after.1 != before && after.2,
            "typed"
        );
    }

    /// Two projects whose `guide.pscript`s differ (the second's starts with a comment), each
    /// with an `a_only.pscript` that differs from its guide.
    fn projects_a_and_b() -> (tempfile::TempDir, tempfile::TempDir) {
        let prefix = |path: std::path::PathBuf, line: &str| {
            let text = std::fs::read_to_string(&path).unwrap();
            std::fs::write(&path, format!("{line}\n{text}")).unwrap();
        };
        let a = two_scripts();
        let b = two_scripts();
        prefix(b.path().join(GUIDE), "# project b");
        prefix(a.path().join(A_ONLY), "# a only");
        prefix(b.path().join(A_ONLY), "# a only");
        (a, b)
    }

    /// A script shown in either script text box after another undoes as a fresh session's does:
    /// Ctrl+Z in it brings back no other script's text. Each box (the full Script Workspace's
    /// and the split pane's beside the map) used to keep one egui state, undo history included,
    /// so after text was typed into one script, Ctrl+Z in the box showing a later one put text
    /// from before into it as an unsaved draft: for another script of the project, the
    /// same-named script of another project opened after the first was saved, a script of
    /// another project after opening a scene of it with the first discarded, and the same
    /// script after its project was saved, left for another and opened again (its text from
    /// before the save). Now a box starts afresh when the copy of the script it shows changes.
    #[test]
    fn a_script_shown_after_another_undoes_as_a_fresh_session_does() {
        for split in [false, true] {
            for between in [
                "another script of the project",
                "another project opened",
                "a scene of another project opened",
                "the project opened again after another",
            ] {
                let case = format!("split {split}, {between}");
                let (a, b) = projects_a_and_b();
                let scene_b = b.path().join("scenes/meadowbrook.scene.json");
                let later = if between.starts_with("another script") {
                    A_ONLY
                } else {
                    GUIDE
                };

                let mut studio = StudioState::new_with_sample();
                studio.open_project_directory(a.path()).unwrap();
                let mut w = script_window(split);
                show_script(&mut w, &mut studio, split, GUIDE);
                let text = shown(&studio).1;
                w.focus_box(&mut studio, &text);
                type_into_box(&mut w, &mut studio, "XYZ");
                match between {
                    "another script of the project" => {}
                    "a scene of another project opened" => {
                        studio
                            .request_open_scene(scene_b.display().to_string())
                            .unwrap();
                        studio.confirm_discard_and_continue().unwrap();
                    }
                    _ => {
                        studio.execute_command_action(crate::state::CommandAction::SaveAll);
                        studio.open_project_directory(b.path()).unwrap();
                        if between.starts_with("the project opened again") {
                            // No script of the other project is shown before coming back.
                            w.frame(&mut studio, Vec::new());
                            studio.open_project_directory(a.path()).unwrap();
                        }
                    }
                }
                w.frame(&mut studio, Vec::new());

                // A fresh session showing the later script (its files as they are now).
                let mut fresh = StudioState::new_with_sample();
                match between {
                    "another project opened" => fresh.open_project_directory(b.path()),
                    "a scene of another project opened" => fresh.open_scene_from(&scene_b),
                    _ => fresh.open_project_directory(a.path()),
                }
                .unwrap();
                let mut fresh_window = script_window(split);
                show_script(&mut fresh_window, &mut fresh, split, later);
                let own = shown(&fresh);
                let fresh_undo = undone_in_box(&mut fresh_window, &mut fresh);
                assert_eq!(fresh_undo, own, "{case}: fresh, unchanged");

                show_script(&mut w, &mut studio, split, later);
                assert_eq!(shown(&studio), own, "{case}: shown as fresh");
                assert_eq!(
                    undone_in_box(&mut w, &mut studio),
                    fresh_undo,
                    "{case}: undo as fresh"
                );
            }
        }
    }

    /// A script text box keeps its own undo and redo and the neighbours keep their results:
    /// across an open refused for unsaved edits, reopening the current project, an open that
    /// fails to load a map, saving, and renaming the script, the box's Ctrl+Z and Ctrl+Shift+Z
    /// still undo and redo its own typing, with the draft unsaved or not as before.
    #[test]
    fn a_script_text_box_keeps_its_own_undo_and_its_results() {
        for split in [false, true] {
            let (a, b) = projects_a_and_b();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(a.path()).unwrap();
            let mut w = script_window(split);
            show_script(&mut w, &mut studio, split, GUIDE);
            let original = shown(&studio).1;
            w.focus_box(&mut studio, &original);
            type_into_box(&mut w, &mut studio, "XYZ");
            let typed = shown(&studio).1;
            let undo = |w: &mut Window, s: &mut StudioState| {
                w.key(s, egui::Key::Z, egui::Modifiers::COMMAND);
                shown(s)
            };
            let redo = |w: &mut Window, s: &mut StudioState| {
                w.key(
                    s,
                    egui::Key::Z,
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                );
                shown(s)
            };
            let at = |text: &String, dirty| (GUIDE.to_owned(), text.clone(), dirty);

            assert_eq!(
                undo(&mut w, &mut studio),
                at(&original, false),
                "{split}: undo"
            );
            assert_eq!(redo(&mut w, &mut studio), at(&typed, true), "{split}: redo");

            let refused = studio
                .open_project_directory(b.path())
                .unwrap_err()
                .to_string();
            assert!(refused.contains("Save or discard"), "{split}: {refused}");
            studio.open_project_directory(a.path()).unwrap();
            // Reopening shows the map, where Studio draws no full workspace (and the click on
            // Open takes focus from either box). Clicking back into the box moves its cursor,
            // which egui records too, so undoing the typing takes a second Ctrl+Z.
            w.draw = |_, _, _, _| {};
            w.frame(&mut studio, Vec::new());
            w.draw = script_panel(split);
            show_script(&mut w, &mut studio, split, GUIDE);
            w.focus_box(&mut studio, &typed);
            undo(&mut w, &mut studio);
            assert_eq!(
                undo(&mut w, &mut studio),
                at(&original, false),
                "{split}: after a refused open and reopening"
            );

            let empty = tempfile::tempdir().unwrap();
            let failed = studio
                .open_project_directory(empty.path())
                .unwrap_err()
                .to_string();
            assert!(!failed.contains("Save or discard"), "{split}: {failed}");
            w.frame(&mut studio, Vec::new());
            assert_eq!(
                redo(&mut w, &mut studio),
                at(&typed, true),
                "{split}: after a failed open"
            );

            studio.execute_command_action(crate::state::CommandAction::SaveAll);
            assert_eq!(shown(&studio), at(&typed, false), "{split}: saved");
            assert_eq!(
                std::fs::read_to_string(a.path().join(GUIDE)).unwrap(),
                typed
            );
            assert_eq!(
                undo(&mut w, &mut studio),
                at(&original, true),
                "{split}: undo after saving"
            );
            assert_eq!(
                redo(&mut w, &mut studio),
                at(&typed, false),
                "{split}: redo"
            );

            let renamed = studio
                .rename_project_file(GUIDE, "renamed.pscript")
                .unwrap();
            assert_eq!(renamed, "behaviors/renamed.pscript");
            w.frame(&mut studio, Vec::new());
            assert_eq!(
                undo(&mut w, &mut studio),
                (renamed, original.clone(), true),
                "{split}: undo after renaming"
            );
        }
    }

    /// The Cards-view boxes that edit a Say line: the full workspace's event-card box, the full
    /// workspace's Dialogue panel box (in its collapsed "Dialogue" section) and the split pane's
    /// compact card box.
    #[derive(Clone, Copy, Debug)]
    enum SayBox {
        Card,
        Dialogue,
        Compact,
    }

    impl SayBox {
        fn split(self) -> bool {
            matches!(self, Self::Compact)
        }

        /// Whether the text input labelled `label` is this kind of box.
        fn is(self, label: &str) -> bool {
            match self {
                Self::Card => label == "Dialogue line text",
                Self::Dialogue | Self::Compact => label != "Dialogue line text",
            }
        }
    }

    /// The text of the first Say line of the shown script (its first string literal).
    fn first_say(studio: &StudioState) -> String {
        let source = shown(studio).1;
        let start = source.find("say \"").unwrap() + 5;
        let len = source[start..].find('"').unwrap();
        source[start..start + len].to_owned()
    }

    /// Opens `rel` in the Cards view (as its toggle sets it) the way `say` is reached, expanding
    /// the Dialogue section for the Dialogue box when it is collapsed.
    fn show_cards(w: &mut Window, studio: &mut StudioState, say: SayBox, rel: &str) {
        if say.split() {
            studio.open_project_file_beside_map(rel);
        } else {
            studio.open_project_file(rel);
        }
        studio.scripts.view_mode = crate::script_workspace::ScriptViewMode::Cards;
        w.frame(studio, Vec::new());
        assert_eq!(shown(studio).0, rel, "shown");
        if matches!(say, SayBox::Dialogue) && !w.has_say_box(studio, say) {
            w.click(studio, "Dialogue");
        }
        assert!(w.has_say_box(studio, say), "{say:?} drawn");
    }

    impl Window {
        fn has_say_box(&self, studio: &StudioState, say: SayBox) -> bool {
            let text = first_say(studio);
            self.nodes
                .iter()
                .any(|(l, v, input, _)| *input && say.is(l) && v.as_deref() == Some(&text))
        }

        /// Clicks into the `say` box showing the shown script's first Say line.
        fn focus_say(&mut self, studio: &mut StudioState, say: SayBox) {
            let text = first_say(studio);
            let at = self
                .rect_where("say box", |l, v, input| {
                    input && say.is(l) && v == Some(text.as_str())
                })
                .center();
            self.click_at(studio, at, egui::PointerButton::Primary);
        }
    }

    /// Clicks into the shown script's first `say` box and presses Ctrl+Z twice: the script after.
    fn undone_in_say(
        w: &mut Window,
        studio: &mut StudioState,
        say: SayBox,
    ) -> (String, String, bool) {
        w.focus_say(studio, say);
        for _ in 0..2 {
            w.key(studio, egui::Key::Z, egui::Modifiers::COMMAND);
        }
        shown(studio)
    }

    /// Two projects whose `guide.pscript`s differ only in the first Say line's text, each with an
    /// `a_only.pscript` that differs from its guide the same way: the first Say line starts at the
    /// same byte in all four, and the cards are laid out alike.
    fn say_projects() -> (tempfile::TempDir, tempfile::TempDir) {
        let first = "Welcome to Meadowbrook! The old bridge is east of here.";
        let reword = |path: std::path::PathBuf, line: &str| {
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(text.contains(first));
            std::fs::write(&path, text.replace(first, line)).unwrap();
        };
        let a = two_scripts();
        let b = two_scripts();
        reword(
            b.path().join(GUIDE),
            "Project b says hello at its own gate.",
        );
        reword(a.path().join(A_ONLY), "A second script says hello here.");
        reword(b.path().join(A_ONLY), "A second script says hello here.");
        (a, b)
    }

    /// A script shown in a Cards-view Say box after another undoes as a fresh session's does:
    /// Ctrl+Z in it brings back no other script's line.
    #[test]
    fn a_script_shown_in_a_say_box_after_another_undoes_as_a_fresh_session_does() {
        let mut diverged = Vec::new();
        for say in [SayBox::Card, SayBox::Dialogue, SayBox::Compact] {
            for between in [
                "another script of the project",
                "another project opened",
                "a scene of another project opened",
                "the project opened again after another",
            ] {
                let case = format!("{say:?}, {between}");
                let (a, b) = say_projects();
                let scene_b = b.path().join("scenes/meadowbrook.scene.json");
                let later = if between.starts_with("another script") {
                    A_ONLY
                } else {
                    GUIDE
                };

                let mut studio = StudioState::new_with_sample();
                studio.open_project_directory(a.path()).unwrap();
                let mut w = script_window(say.split());
                show_cards(&mut w, &mut studio, say, GUIDE);
                w.focus_say(&mut studio, say);
                type_into_box(&mut w, &mut studio, "XYZ");
                match between {
                    "another script of the project" => {}
                    "a scene of another project opened" => {
                        studio
                            .request_open_scene(scene_b.display().to_string())
                            .unwrap();
                        studio.confirm_discard_and_continue().unwrap();
                    }
                    _ => {
                        studio.execute_command_action(crate::state::CommandAction::SaveAll);
                        studio.open_project_directory(b.path()).unwrap();
                        if between.starts_with("the project opened again") {
                            w.frame(&mut studio, Vec::new());
                            studio.open_project_directory(a.path()).unwrap();
                        }
                    }
                }
                w.frame(&mut studio, Vec::new());

                let mut fresh = StudioState::new_with_sample();
                match between {
                    "another project opened" => fresh.open_project_directory(b.path()),
                    "a scene of another project opened" => fresh.open_scene_from(&scene_b),
                    _ => fresh.open_project_directory(a.path()),
                }
                .unwrap();
                let mut fresh_window = script_window(say.split());
                show_cards(&mut fresh_window, &mut fresh, say, later);
                let own = shown(&fresh);
                let fresh_undo = undone_in_say(&mut fresh_window, &mut fresh, say);
                assert_eq!(fresh_undo, own, "{case}: fresh, unchanged");

                show_cards(&mut w, &mut studio, say, later);
                assert_eq!(shown(&studio), own, "{case}: shown as fresh");
                let undone = undone_in_say(&mut w, &mut studio, say);
                if undone != fresh_undo {
                    diverged.push(format!(
                        "{case}: {} first line {:?}, unsaved {}",
                        undone.0,
                        first_say(&studio),
                        undone.2
                    ));
                }
            }
        }
        assert!(
            diverged.is_empty(),
            "diverged from a fresh session:\n{}",
            diverged.join("\n")
        );
    }

    /// A Cards-view Say box keeps its own undo and redo and the neighbours keep their results:
    /// across an open refused for unsaved edits, reopening the current project, an open that
    /// fails to load a map, saving, and renaming the script, the box's Ctrl+Z and Ctrl+Shift+Z
    /// still undo and redo its own typing, with the draft unsaved or not as before.
    #[test]
    fn a_say_box_keeps_its_own_undo_and_its_results() {
        for say in [SayBox::Card, SayBox::Dialogue, SayBox::Compact] {
            let (a, b) = say_projects();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(a.path()).unwrap();
            let mut w = script_window(say.split());
            show_cards(&mut w, &mut studio, say, GUIDE);
            let original = shown(&studio).1;
            w.focus_say(&mut studio, say);
            type_into_box(&mut w, &mut studio, "XYZ");
            let typed = shown(&studio).1;
            let undo = |w: &mut Window, s: &mut StudioState| {
                w.key(s, egui::Key::Z, egui::Modifiers::COMMAND);
                shown(s)
            };
            let redo = |w: &mut Window, s: &mut StudioState| {
                w.key(
                    s,
                    egui::Key::Z,
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                );
                shown(s)
            };
            let at = |text: &String, dirty| (GUIDE.to_owned(), text.clone(), dirty);

            assert_eq!(
                undo(&mut w, &mut studio),
                at(&original, false),
                "{say:?}: undo"
            );
            assert_eq!(redo(&mut w, &mut studio), at(&typed, true), "{say:?}: redo");

            let refused = studio
                .open_project_directory(b.path())
                .unwrap_err()
                .to_string();
            assert!(refused.contains("Save or discard"), "{say:?}: {refused}");
            studio.open_project_directory(a.path()).unwrap();
            // Reopening shows the map, where Studio draws no script workspace. Clicking back
            // into the box moves its cursor, which egui records too, so undoing the typing
            // takes a second Ctrl+Z.
            w.draw = |_, _, _, _| {};
            w.frame(&mut studio, Vec::new());
            w.draw = script_panel(say.split());
            show_cards(&mut w, &mut studio, say, GUIDE);
            w.focus_say(&mut studio, say);
            undo(&mut w, &mut studio);
            assert_eq!(
                undo(&mut w, &mut studio),
                at(&original, false),
                "{say:?}: after a refused open and reopening"
            );

            let empty = tempfile::tempdir().unwrap();
            let failed = studio
                .open_project_directory(empty.path())
                .unwrap_err()
                .to_string();
            assert!(!failed.contains("Save or discard"), "{say:?}: {failed}");
            w.frame(&mut studio, Vec::new());
            assert_eq!(
                redo(&mut w, &mut studio),
                at(&typed, true),
                "{say:?}: after a failed open"
            );

            studio.execute_command_action(crate::state::CommandAction::SaveAll);
            assert_eq!(shown(&studio), at(&typed, false), "{say:?}: saved");
            assert_eq!(
                std::fs::read_to_string(a.path().join(GUIDE)).unwrap(),
                typed
            );
            assert_eq!(
                undo(&mut w, &mut studio),
                at(&original, true),
                "{say:?}: undo after saving"
            );
            assert_eq!(
                redo(&mut w, &mut studio),
                at(&typed, false),
                "{say:?}: redo"
            );

            let renamed = studio
                .rename_project_file(GUIDE, "renamed.pscript")
                .unwrap();
            assert_eq!(renamed, "behaviors/renamed.pscript");
            w.frame(&mut studio, Vec::new());
            assert_eq!(
                undo(&mut w, &mut studio),
                (renamed, original.clone(), true),
                "{say:?}: undo after renaming"
            );
        }
    }

    /// The full workspace's and the split pane's Cards views each start their Say boxes afresh
    /// by what they showed themselves: after a line was typed into one's Say box and the other
    /// showed another script, the first showing that other script undoes as a fresh session's
    /// does, and the first going back to the script it showed still undoes its own typing (the
    /// other view's switch does not clear it). One window draws each in turn, sharing one egui
    /// memory, as Studio's does.
    #[test]
    fn each_cards_view_starts_its_say_boxes_afresh_by_what_it_showed() {
        for first in [SayBox::Card, SayBox::Compact] {
            let other = if first.split() {
                SayBox::Card
            } else {
                SayBox::Compact
            };
            let (a, _b) = say_projects();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(a.path()).unwrap();
            let mut w = script_window(first.split());
            show_cards(&mut w, &mut studio, first, GUIDE);
            w.focus_say(&mut studio, first);
            type_into_box(&mut w, &mut studio, "XYZ");

            // Going to the full workspace is the split pane's "Full view" (split off).
            let go = |w: &mut Window, studio: &mut StudioState, say: SayBox, rel: &str| {
                w.draw = script_panel(say.split());
                if !say.split() {
                    studio.files.split_script_beside_map = false;
                }
                show_cards(w, studio, say, rel);
            };
            go(&mut w, &mut studio, other, A_ONLY);
            go(&mut w, &mut studio, first, A_ONLY);
            let own = shown(&studio);
            assert_eq!(
                undone_in_say(&mut w, &mut studio, first),
                own,
                "first {first:?}: unchanged"
            );

            // A fresh round: typed in the first view, the other shows another script, and the
            // first goes back to the script it showed.
            let (a, _b) = say_projects();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(a.path()).unwrap();
            let mut w = script_window(first.split());
            show_cards(&mut w, &mut studio, first, GUIDE);
            let original = shown(&studio).1;
            w.focus_say(&mut studio, first);
            type_into_box(&mut w, &mut studio, "XYZ");
            go(&mut w, &mut studio, other, A_ONLY);
            go(&mut w, &mut studio, first, GUIDE);
            assert_eq!(
                undone_in_say(&mut w, &mut studio, first),
                (GUIDE.to_owned(), original, false),
                "first {first:?}: its own typing still undoes"
            );
        }
    }

    /// Each script text box starts afresh by what it showed itself: after text was typed into one
    /// box's script and the other box showed another script, the first box showing that other
    /// script undoes as a fresh session's does (one window draws each box in turn, sharing one
    /// egui memory, as Studio's does).
    #[test]
    fn each_script_text_box_starts_afresh_by_what_it_showed() {
        for first in [false, true] {
            let (a, _b) = projects_a_and_b();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(a.path()).unwrap();
            let mut w = script_window(first);
            show_script(&mut w, &mut studio, first, GUIDE);
            let text = shown(&studio).1;
            w.focus_box(&mut studio, &text);
            type_into_box(&mut w, &mut studio, "XYZ");

            // Going to the full workspace is the split pane's "Full view" (split off).
            let go = |w: &mut Window, studio: &mut StudioState, split: bool| {
                w.draw = script_panel(split);
                if !split {
                    studio.files.split_script_beside_map = false;
                }
                show_script(w, studio, split, A_ONLY);
            };
            go(&mut w, &mut studio, !first);
            go(&mut w, &mut studio, first);
            let own = shown(&studio);
            assert_eq!(
                undone_in_box(&mut w, &mut studio),
                own,
                "first {first}: unchanged"
            );
        }
    }

    /// The boxes that edit a script's text: the full Script Workspace's and the split pane's
    /// text boxes (Text view) and the Cards views' Say boxes.
    #[derive(Clone, Copy, Debug)]
    enum ScriptBox {
        Text { split: bool },
        Say(SayBox),
    }

    impl ScriptBox {
        const ALL: [Self; 5] = [
            Self::Text { split: false },
            Self::Text { split: true },
            Self::Say(SayBox::Card),
            Self::Say(SayBox::Dialogue),
            Self::Say(SayBox::Compact),
        ];

        fn split(self) -> bool {
            match self {
                Self::Text { split } => split,
                Self::Say(say) => say.split(),
            }
        }

        /// The box of the other view (Text or Cards) in the same pane.
        fn other_view(self) -> Self {
            match self {
                Self::Text { split: false } => Self::Say(SayBox::Card),
                Self::Text { split: true } => Self::Say(SayBox::Compact),
                Self::Say(say) => Self::Text { split: say.split() },
            }
        }

        /// Shows `rel` in this box, as opening it from Files does.
        fn show(self, w: &mut Window, studio: &mut StudioState, rel: &str) {
            match self {
                Self::Text { split } => show_script(w, studio, split, rel),
                Self::Say(say) => show_cards(w, studio, say, rel),
            }
        }

        /// Clicks into this box showing the shown script.
        fn focus(self, w: &mut Window, studio: &mut StudioState) {
            match self {
                Self::Text { .. } => {
                    let text = shown(studio).1;
                    w.focus_box(studio, &text);
                }
                Self::Say(say) => w.focus_say(studio, say),
            }
        }

        /// Clicks into this box and presses Ctrl+Z twice: the script after.
        fn undone(self, w: &mut Window, studio: &mut StudioState) -> (String, String, bool) {
            self.focus(w, studio);
            for _ in 0..2 {
                w.key(studio, egui::Key::Z, egui::Modifiers::COMMAND);
            }
            shown(studio)
        }

        /// Clicks into this box and presses Ctrl+Z twice: the script after each press.
        fn undo_steps(
            self,
            w: &mut Window,
            studio: &mut StudioState,
        ) -> Vec<(String, String, bool)> {
            self.focus(w, studio);
            (0..2)
                .map(|_| {
                    w.key(studio, egui::Key::Z, egui::Modifiers::COMMAND);
                    shown(studio)
                })
                .collect()
        }

        /// Clicks into this box and presses Ctrl+Shift+Z: the script after.
        fn redone(self, w: &mut Window, studio: &mut StudioState) -> (String, String, bool) {
            self.focus(w, studio);
            w.key(
                studio,
                egui::Key::Z,
                egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
            );
            shown(studio)
        }
    }

    /// The Discards run here: "Discard Changes" in the close prompt of the script's dirty tab,
    /// and "Discard Unsaved Changes" in the project's unsaved-changes prompt, raised by opening
    /// another scene of the project and by New Scene. (Open Sample, the creator templates and an
    /// LDtk import raise the same prompt and reach the same `discard_dirty_drafts`; not run.)
    const DISCARDS: [&str; 3] = [
        "its tab closed",
        "another scene of the project opened",
        "a new scene",
    ];

    /// A Meadowbrook project as [`say_projects`]' first, with a second scene, as Save Scene As
    /// leaves one.
    fn discard_project() -> tempfile::TempDir {
        let (a, _b) = say_projects();
        std::fs::copy(
            a.path().join("scenes/meadowbrook.scene.json"),
            a.path().join("scenes/second.scene.json"),
        )
        .unwrap();
        a
    }

    /// Discards guide's unsaved edits `how`, clicking the prompt's button, then draws what Studio
    /// draws next with `bx`'s pane: the full workspace only while the script surface shows, the
    /// split pane while it is on beside the map.
    fn discard_guide(
        w: &mut Window,
        studio: &mut StudioState,
        bx: ScriptBox,
        how: &str,
        project: &std::path::Path,
    ) {
        assert!(studio.scripts.has_dirty_scripts(), "{how}: dirty first");
        if how == "its tab closed" {
            let tab = studio
                .files
                .open_tabs
                .iter()
                .position(
                    |t| matches!(t, OpenTabKind::Script { rel_path } if rel_path.as_str() == GUIDE),
                )
                .expect("guide's tab");
            studio.request_close_tab(tab);
            assert_eq!(studio.files.pending_close_dirty_tab, Some(tab), "{how}");
            w.draw = |_, ctx, studio, _| crate::files_ui::draw_dirty_tab_close_modal(ctx, studio);
            w.wait(studio, 2);
            w.click(studio, "Discard Changes");
        } else {
            if how == "a new scene" {
                studio.request_new_scene("Fresh Field", 32);
            } else {
                let second = project.join("scenes/second.scene.json");
                studio
                    .request_open_scene(second.display().to_string())
                    .unwrap();
            }
            assert!(
                matches!(studio.modal, Some(StudioModal::UnsavedChangesPrompt { .. })),
                "{how}: prompted"
            );
            w.draw = |_, ctx, studio, ui_state| {
                draw_active_modal(ctx, studio, ui_state);
            };
            w.wait(studio, 2);
            w.click(studio, "Discard Unsaved Changes");
        }
        assert!(
            studio.modal.is_none() && studio.files.pending_close_dirty_tab.is_none(),
            "{how}: prompt closed"
        );
        assert!(
            studio
                .scripts
                .drafts
                .documents
                .get(GUIDE)
                .is_none_or(|d| !d.is_dirty()),
            "{how}: discarded"
        );
        let draws = if bx.split() {
            studio.files.split_script_beside_map
        } else {
            studio.scripts.surface == WorkspaceSurface::Script
        };
        w.draw = if draws {
            script_panel(bx.split())
        } else {
            |_, _, _, _| {}
        };
        w.wait(studio, 2);
        w.draw = script_panel(bx.split());
    }

    /// Discarded text never comes back by undo in a box that showed it: after a line was typed
    /// into guide's box and discarded (its tab's close, or the project prompt's Discard), each
    /// Ctrl+Z in the box showing guide again undoes as a fresh session's does (the first used to
    /// put the discarded line back, unsaved, and the second to undo it again). Studio's own undo was
    /// emptied by Discard; the box's egui undo used to be kept, as the copy it showed was the
    /// same held copy.
    #[test]
    fn discarded_text_never_comes_back_by_undo_in_a_box_that_showed_it() {
        let mut diverged = Vec::new();
        for bx in ScriptBox::ALL {
            for how in DISCARDS {
                let case = format!("{bx:?}, {how}");
                let a = discard_project();
                let saved = std::fs::read_to_string(a.path().join(GUIDE)).unwrap();
                let mut studio = StudioState::new_with_sample();
                studio.open_project_directory(a.path()).unwrap();
                let mut w = script_window(bx.split());
                bx.show(&mut w, &mut studio, GUIDE);
                bx.focus(&mut w, &mut studio);
                type_into_box(&mut w, &mut studio, "XYZ");
                discard_guide(&mut w, &mut studio, bx, how, a.path());
                assert_eq!(
                    std::fs::read_to_string(a.path().join(GUIDE)).unwrap(),
                    saved,
                    "{case}: the file as saved"
                );

                let mut fresh = StudioState::new_with_sample();
                fresh.open_project_directory(a.path()).unwrap();
                let mut fresh_window = script_window(bx.split());
                bx.show(&mut fresh_window, &mut fresh, GUIDE);
                let own = shown(&fresh);
                assert_eq!(own, (GUIDE.to_owned(), saved.clone(), false));
                let fresh_undo = bx.undo_steps(&mut fresh_window, &mut fresh);
                assert_eq!(
                    fresh_undo,
                    [own.clone(), own.clone()],
                    "{case}: fresh, unchanged"
                );

                bx.show(&mut w, &mut studio, GUIDE);
                assert_eq!(shown(&studio), own, "{case}: shown as fresh");
                let undone = bx.undo_steps(&mut w, &mut studio);
                if undone != fresh_undo {
                    let back: Vec<_> = undone.iter().map(|s| (s.1.contains("XYZ"), s.2)).collect();
                    diverged.push(format!(
                        "{case}: (XYZ back, unsaved) after each Ctrl+Z {back:?}"
                    ));
                }
            }
        }
        assert!(
            diverged.is_empty(),
            "diverged from a fresh session:\n{}",
            diverged.join("\n")
        );
    }

    /// An agent's edit never goes back by Ctrl+Z in a box: a line typed into guide's box, then an
    /// edit made through the shared edit path as an agent sharing the map makes it, then Ctrl+Z
    /// pressed in the box, checked after each press. The box's own undo used to hold the text
    /// from before the agent's edit, and its first Ctrl+Z put that back over the agent's line,
    /// as a new edit. Now its undo history is dropped when the script changes by anything but
    /// the box; the person takes back the agent's edit with Studio's Undo instead.
    #[test]
    fn an_agent_s_edit_never_goes_back_by_undo_in_a_box() {
        for bx in ScriptBox::ALL {
            let a = discard_project();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(a.path()).unwrap();
            let mut w = script_window(bx.split());
            bx.show(&mut w, &mut studio, GUIDE);
            bx.focus(&mut w, &mut studio);
            type_into_box(&mut w, &mut studio, "XYZ");
            let source = shown(&studio).1;
            let agent = format!("{source}# AGENT\n");
            studio
                .scripts
                .drafts
                .apply(
                    GUIDE,
                    None,
                    engine_script::drafts::ScriptOp::Text {
                        span: None,
                        text: agent.clone(),
                    },
                    false,
                )
                .unwrap();
            w.wait(&mut studio, 2);
            bx.focus(&mut w, &mut studio);
            for press in 1..=3 {
                w.key(&mut studio, egui::Key::Z, egui::Modifiers::COMMAND);
                assert_eq!(
                    shown(&studio).1,
                    agent,
                    "{bx:?}: the agent's edit after Ctrl+Z press {press}"
                );
            }
            studio.undo_script();
            assert_eq!(
                shown(&studio).1,
                source,
                "{bx:?}: Studio's Undo takes it back"
            );
        }
    }

    /// Discarded text never comes back by redo either: a line typed into guide's box and undone
    /// there, with the script then edited in the other view's box (so it is unsaved) and
    /// discarded (each of [`DISCARDS`]), used to come back by Ctrl+Shift+Z in the first box
    /// showing guide again. Now it redoes as a fresh session's box does.
    #[test]
    fn discarded_text_never_comes_back_by_redo_in_a_box_that_showed_it() {
        let mut diverged = Vec::new();
        for bx in ScriptBox::ALL {
            for how in DISCARDS {
                let case = format!("{bx:?}, {how}");
                let a = discard_project();
                let saved = std::fs::read_to_string(a.path().join(GUIDE)).unwrap();
                let mut studio = StudioState::new_with_sample();
                studio.open_project_directory(a.path()).unwrap();
                let mut w = script_window(bx.split());
                bx.show(&mut w, &mut studio, GUIDE);
                bx.focus(&mut w, &mut studio);
                type_into_box(&mut w, &mut studio, "XYZ");
                w.key(&mut studio, egui::Key::Z, egui::Modifiers::COMMAND);
                assert_eq!(shown(&studio), (GUIDE.to_owned(), saved.clone(), false));
                let other = bx.other_view();
                other.show(&mut w, &mut studio, GUIDE);
                other.focus(&mut w, &mut studio);
                type_into_box(&mut w, &mut studio, "QQ");
                discard_guide(&mut w, &mut studio, bx, how, a.path());

                let mut fresh = StudioState::new_with_sample();
                fresh.open_project_directory(a.path()).unwrap();
                let mut fresh_window = script_window(bx.split());
                bx.show(&mut fresh_window, &mut fresh, GUIDE);
                let own = shown(&fresh);
                let fresh_redo = bx.redone(&mut fresh_window, &mut fresh);
                assert_eq!(fresh_redo, own, "{case}: fresh, unchanged");

                bx.show(&mut w, &mut studio, GUIDE);
                assert_eq!(shown(&studio), own, "{case}: shown as fresh");
                let redone = bx.redone(&mut w, &mut studio);
                if redone != fresh_redo {
                    diverged.push(format!(
                        "{case}: XYZ back {}, unsaved {}",
                        redone.1.contains("XYZ"),
                        redone.2
                    ));
                }
            }
        }
        assert!(
            diverged.is_empty(),
            "diverged from a fresh session:\n{}",
            diverged.join("\n")
        );
    }

    /// After a Discard, a box showing the script again edits as usual: typing makes it unsaved,
    /// Ctrl+Z undoes the typing to the saved text, clean, Ctrl+Shift+Z redoes it, and undoing
    /// further goes no earlier than the discard.
    #[test]
    fn a_box_edits_as_usual_after_a_discard() {
        for bx in ScriptBox::ALL {
            for how in DISCARDS {
                let case = format!("{bx:?}, {how}");
                let a = discard_project();
                let saved = std::fs::read_to_string(a.path().join(GUIDE)).unwrap();
                let mut studio = StudioState::new_with_sample();
                studio.open_project_directory(a.path()).unwrap();
                let mut w = script_window(bx.split());
                bx.show(&mut w, &mut studio, GUIDE);
                bx.focus(&mut w, &mut studio);
                type_into_box(&mut w, &mut studio, "XYZ");
                discard_guide(&mut w, &mut studio, bx, how, a.path());

                bx.show(&mut w, &mut studio, GUIDE);
                bx.focus(&mut w, &mut studio);
                type_into_box(&mut w, &mut studio, "QQ");
                let typed = shown(&studio).1;
                assert!(!typed.contains("XYZ"), "{case}: typed afresh");
                let at = |text: &String, dirty| (GUIDE.to_owned(), text.clone(), dirty);
                w.key(&mut studio, egui::Key::Z, egui::Modifiers::COMMAND);
                assert_eq!(shown(&studio), at(&saved, false), "{case}: undo");
                w.key(
                    &mut studio,
                    egui::Key::Z,
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                );
                assert_eq!(shown(&studio), at(&typed, true), "{case}: redo");
                for _ in 0..3 {
                    w.key(&mut studio, egui::Key::Z, egui::Modifiers::COMMAND);
                }
                assert_eq!(shown(&studio), at(&saved, false), "{case}: no earlier");
            }
        }
    }

    /// A Discard leaves the box history of scripts it did not discard: the other pane's box
    /// showing another script, with unsaved typing, still undoes and redoes it after guide's tab
    /// is closed with Discard; and a script saved before the project prompt's Discard (so not
    /// discarded) still undoes to its text before the save, unsaved, as after any save.
    #[test]
    fn a_discard_leaves_the_box_history_of_scripts_it_did_not_discard() {
        for bx in [
            ScriptBox::Text { split: false },
            ScriptBox::Say(SayBox::Card),
        ] {
            let other = match bx {
                ScriptBox::Text { .. } => ScriptBox::Text { split: true },
                ScriptBox::Say(_) => ScriptBox::Say(SayBox::Compact),
            };
            // Going to the full workspace is the split pane's "Full view" (split off).
            let go = |w: &mut Window, studio: &mut StudioState, b: ScriptBox, rel: &str| {
                w.draw = script_panel(b.split());
                if !b.split() {
                    studio.files.split_script_beside_map = false;
                }
                b.show(w, studio, rel);
            };

            // Another script, unsaved, in the other pane's box, across guide's tab closed with
            // Discard.
            let case = format!("{bx:?}, another script's box");
            let a = discard_project();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(a.path()).unwrap();
            let mut w = script_window(bx.split());
            bx.show(&mut w, &mut studio, GUIDE);
            bx.focus(&mut w, &mut studio);
            type_into_box(&mut w, &mut studio, "XYZ");
            go(&mut w, &mut studio, other, A_ONLY);
            let a_only = shown(&studio).1;
            other.focus(&mut w, &mut studio);
            type_into_box(&mut w, &mut studio, "QQ");
            let a_typed = shown(&studio).1;
            discard_guide(&mut w, &mut studio, other, DISCARDS[0], a.path());
            go(&mut w, &mut studio, other, A_ONLY);
            assert_eq!(
                shown(&studio),
                (A_ONLY.to_owned(), a_typed.clone(), true),
                "{case}: kept"
            );
            assert_eq!(
                other.undone(&mut w, &mut studio),
                (A_ONLY.to_owned(), a_only, false),
                "{case}: undo"
            );
            assert_eq!(
                other.redone(&mut w, &mut studio),
                (A_ONLY.to_owned(), a_typed, true),
                "{case}: redo"
            );

            // A script saved before the project prompt's Discard of another.
            let case = format!("{bx:?}, a saved script");
            let a = discard_project();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(a.path()).unwrap();
            let mut w = script_window(bx.split());
            bx.show(&mut w, &mut studio, GUIDE);
            let original = shown(&studio).1;
            bx.focus(&mut w, &mut studio);
            type_into_box(&mut w, &mut studio, "XYZ");
            let typed = shown(&studio).1;
            studio.execute_command_action(crate::state::CommandAction::SaveAll);
            assert_eq!(shown(&studio), (GUIDE.to_owned(), typed, false), "{case}");
            go(&mut w, &mut studio, other, A_ONLY);
            other.focus(&mut w, &mut studio);
            type_into_box(&mut w, &mut studio, "QQ");
            let second = a.path().join("scenes/second.scene.json");
            studio
                .request_open_scene(second.display().to_string())
                .unwrap();
            studio.confirm_discard_and_continue().unwrap();
            assert!(!studio.scripts.has_dirty_scripts(), "{case}: discarded");
            go(&mut w, &mut studio, bx, GUIDE);
            assert_eq!(
                bx.undone(&mut w, &mut studio),
                (GUIDE.to_owned(), original, true),
                "{case}: undo to before the save"
            );
        }
    }

    #[cfg(unix)]
    /// Opens Studio's "Open project" dialog as the Start screen's "Open project directory" does,
    /// clicks into its directory box, types `typed` and clicks "Open project": every accessible
    /// name and value the dialog then shows (none once it has closed, its error and the typed
    /// path otherwise).
    fn open_by_dialog(studio: &mut StudioState, typed: &str) -> Vec<String> {
        let mut w = Window::new(
            |_, ctx, studio, ui_state| ui_state.new_project.show(ctx, studio),
            egui::vec2(1200.0, 800.0),
        );
        w.ui_state.new_project.begin(false);
        w.wait(studio, 2);
        let at = w.rect_where("directory box", |_, _, input| input).center();
        w.click_at(studio, at, egui::PointerButton::Primary);
        w.type_text(studio, typed);
        w.wait(studio, 1);
        // The window's title reads "Open project" too; the button is below it.
        let button = w
            .nodes
            .iter()
            .filter(|n| n.0 == "Open project")
            .max_by(|a, b| a.3.min.y.total_cmp(&b.3.min.y))
            .map(|n| n.3.center())
            .expect("the Open project button");
        w.click_at(studio, button, egui::PointerButton::Primary);
        w.wait(studio, 1);
        w.nodes
            .iter()
            .map(|n| format!("{} {}", n.0, n.1.as_deref().unwrap_or_default()))
            .filter(|text| !text.trim().is_empty())
            .collect()
    }

    #[cfg(unix)]
    /// What reopening keeps and a different project's open resets, with each held script's copy
    /// told apart only by whether it is the one held before (`before`) and the project folder
    /// `root` written as `<root>` (and its name, the project's name, as `<name>`), so sessions on
    /// two copies of a project compare.
    fn project_session(
        s: &StudioState,
        before: &[(String, u64)],
        root: &std::path::Path,
    ) -> String {
        // What clearing the Files filter would restore (the folders and row it saved).
        let cleared_filter = {
            let mut files = s.files.clone();
            files.set_filter(String::new());
            (files.expanded_folders, files.selected_row_key)
        };
        let scripts: Vec<_> = s
            .scripts
            .drafts
            .documents
            .iter()
            .map(|(rel, d)| {
                let kept = before.contains(&(rel.clone(), d.copy_id()));
                (rel.clone(), kept, d.source.clone(), d.is_dirty())
            })
            .collect();
        format!(
            "{:#?}",
            (
                (
                    &s.files.project_root,
                    &s.files.open_tabs,
                    s.files.active_tab,
                    &s.files.selected_row_key,
                    &s.files.filter_query,
                    s.files.split_script_beside_map,
                    s.files.file_undo_stack.len(),
                ),
                (&s.files.expanded_folders, cleared_filter),
                (&s.scripts.active_script, scripts),
                (&s.scene_path, s.undo.is_dirty(), &s.last_error_banner),
                &s.recent_projects,
            )
        )
        .replace(&root.display().to_string(), "<root>")
        .replace(root.file_name().unwrap().to_str().unwrap(), "<name>")
    }

    #[cfg(unix)]
    fn held_copies(s: &StudioState) -> Vec<(String, u64)> {
        s.scripts
            .drafts
            .documents
            .iter()
            .map(|(rel, d)| (rel.clone(), d.copy_id()))
            .collect()
    }

    #[cfg(unix)]
    /// A Studio session on `root` (opened as written) with what a reopen keeps and another
    /// project's open resets: a script shown beside the map (its tab and the split), the Files
    /// filter as its box sets it, a renamed script that Undo File Action can put back, and,
    /// with `unsaved`, an unsaved edit to guide.
    fn session_on(root: &std::path::Path, unsaved: bool) -> StudioState {
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        studio
            .rename_project_file(A_ONLY, "renamed.pscript")
            .unwrap();
        studio.open_project_file_beside_map(GUIDE);
        studio.files.set_filter("guide".to_owned());
        if unsaved {
            let text = format!("{}# edited\n", shown(&studio).1);
            studio.update_active_script_source(text);
            assert!(studio.has_any_unsaved_changes(), "unsaved");
        }
        studio
    }

    #[cfg(unix)]
    /// The spellings of the current project's folder that the "Open project" dialog's directory
    /// box takes (it trims what is typed), each with the folder `root` (as Studio opened it).
    fn spellings(root: &std::path::Path, link: &std::path::Path) -> Vec<(&'static str, String)> {
        let text = root.display().to_string();
        let name = root.file_name().unwrap().to_str().unwrap();
        let parent = root.parent().unwrap().display().to_string();
        let cwd = std::env::current_dir().unwrap();
        let ups = "../".repeat(cwd.components().count() - 1);
        let relative = format!("{ups}{}", text.trim_start_matches('/'));
        vec![
            ("as written", text.clone()),
            ("with spaces around it", format!("  {text}  ")),
            ("with a trailing separator", format!("{text}/")),
            ("with a . segment", format!("{text}/.")),
            ("with a doubled separator", format!("{parent}//{name}")),
            ("with a .. segment", format!("{text}/../{name}")),
            ("through a symlink", link.display().to_string()),
            ("relative to Studio's working folder", relative),
        ]
    }

    /// The same project folder reached through another spelling in the "Open project" dialog
    /// reopens the current project, as its own spelling does: Studio keeps its tabs, split, Files
    /// filter, Undo File Action history, held scripts and unsaved edits, and records no new
    /// recent entry. It used to compare the folder only as written, so a `..` segment, a symlink
    /// or a relative path opened it as another project: refused with unsaved edits ("Save or
    /// discard the current project's edits before opening another project."), and otherwise
    /// opened afresh, dropping all of that.
    #[cfg(unix)]
    #[test]
    fn the_current_project_reached_through_another_spelling_reopens_as_its_own_spelling_does() {
        let count = spellings(std::path::Path::new("/p/q"), std::path::Path::new("/l")).len();
        let mut diverged = Vec::new();
        for unsaved in [false, true] {
            for index in 0..count {
                // Reopened by its own spelling, in a copy of its own (each session renames a
                // script on disk).
                let mine = two_scripts();
                let own_root = mine.path().canonicalize().unwrap();
                let mut own = session_on(&own_root, unsaved);
                let own_before = held_copies(&own);
                let own_shown = open_by_dialog(&mut own, &own_root.display().to_string());
                assert!(own_shown.is_empty(), "own spelling reopens: {own_shown:?}");
                let expected = project_session(&own, &own_before, &own_root);

                let project = two_scripts();
                let root = project.path().canonicalize().unwrap();
                let links = tempfile::tempdir().unwrap();
                let link = links.path().join("linked");
                std::os::unix::fs::symlink(&root, &link).unwrap();
                let (spelling, typed) = spellings(&root, &link).swap_remove(index);
                let case = format!("unsaved {unsaved}, {spelling}");
                let mut studio = session_on(&root, unsaved);
                let before = held_copies(&studio);
                let shown_after = open_by_dialog(&mut studio, &typed);
                let got = project_session(&studio, &before, &root);
                if (&shown_after, &got) != (&own_shown, &expected) {
                    diverged.push(format!(
                        "{case}: dialog {shown_after:?}, root {:?}, split {}, undo file actions {}, filter {:?}",
                        studio.files.project_root,
                        studio.files.split_script_beside_map,
                        studio.files.file_undo_stack.len(),
                        studio.files.filter_query,
                    ));
                }
            }
        }
        assert!(
            diverged.is_empty(),
            "opened as another project:\n{}",
            diverged.join("\n")
        );
    }

    /// The neighbours of a reopen keep their results. Another project's folder, typed as written,
    /// with a `..` segment or through a symlink, still opens as another project: afresh (its own
    /// root as typed, no split, filter or Undo File Action history, no script held over), or,
    /// with unsaved edits, refused in the same words (in the dialog and Studio's banner). A folder
    /// that does not exist, a symlink to
    /// nothing and a folder with no map fail as a fresh session's open of them fails (refused for
    /// the unsaved edits first, when there are some), and leave the session as it was.
    #[cfg(unix)]
    #[test]
    fn another_folder_still_opens_as_another_project_and_an_unloadable_one_fails_as_before() {
        const REFUSED: &str =
            "Save or discard the current project's edits before opening another project.";
        for (unsaved, index) in [false, true]
            .into_iter()
            .flat_map(|u| (0..7).map(move |i| (u, i)))
        {
            let project = two_scripts();
            let root = project.path().canonicalize().unwrap();
            let other = two_scripts();
            let other_root = other.path().canonicalize().unwrap();
            let empty = tempfile::tempdir().unwrap();
            let links = tempfile::tempdir().unwrap();
            let link = |name: &str, to: &std::path::Path| {
                let at = links.path().join(name);
                std::os::unix::fs::symlink(to, &at).unwrap();
                at.display().to_string()
            };
            let other_name = other_root.file_name().unwrap().to_str().unwrap();
            let cases = [
                ("another project", other_root.display().to_string()),
                (
                    "another project with a .. segment",
                    format!("{}/../{other_name}", other_root.display()),
                ),
                (
                    "another project through a symlink",
                    link("other", &other_root),
                ),
                ("a missing folder", format!("{}-missing", root.display())),
                (
                    "a symlink to nothing",
                    link("gone", &links.path().join("nowhere")),
                ),
                ("a folder with no map", empty.path().display().to_string()),
                (
                    "a folder with no map through a symlink",
                    link("empty", empty.path()),
                ),
            ];
            {
                let (what, typed) = cases[index].clone();
                let case = format!("unsaved {unsaved}, {what}");
                let mut studio = session_on(&root, unsaved);
                let before = held_copies(&studio);
                let session = project_session(&studio, &before, &root);
                let shown = open_by_dialog(&mut studio, &typed);
                if unsaved {
                    assert!(
                        shown.iter().any(|t| t.contains(REFUSED)),
                        "{case}: refused: {shown:?}"
                    );
                    // The refusal shows in Studio's banner too; nothing else changes.
                    let banner = studio.last_error_banner.take().unwrap_or_default();
                    assert!(banner.contains(REFUSED), "{case}: {banner}");
                    assert_eq!(
                        project_session(&studio, &before, &root),
                        session,
                        "{case}: kept"
                    );
                } else if what.starts_with("another project") {
                    assert!(shown.is_empty(), "{case}: opened: {shown:?}");
                    assert_eq!(
                        studio.files.project_root.as_deref(),
                        Some(std::path::Path::new(&typed)),
                        "{case}"
                    );
                    assert!(
                        !studio.files.split_script_beside_map
                            && studio.files.file_undo_stack.is_empty()
                            && studio.files.filter_query.is_empty(),
                        "{case}: afresh"
                    );
                    assert!(
                        held_copies(&studio).iter().all(|c| !before.contains(c)),
                        "{case}: no script held over"
                    );
                    assert_eq!(
                        studio.recent_projects.first().map(|r| r.path.as_str()),
                        Some(typed.as_str()),
                        "{case}: recorded as typed"
                    );
                } else {
                    let mut fresh = StudioState::new_with_sample();
                    let fresh_shown = open_by_dialog(&mut fresh, &typed);
                    assert!(!fresh_shown.is_empty(), "{case}: fails");
                    assert_eq!(shown, fresh_shown, "{case}: as a fresh session's");
                    assert_eq!(
                        project_session(&studio, &before, &root),
                        session,
                        "{case}: kept"
                    );
                }
            }
        }
    }

    /// A project Studio opened through another spelling (a symlink, or a path relative to its
    /// working folder, as `--project` or Locate… may give one) reopens when its real folder is
    /// typed, as when that spelling is typed again: the stored spelling is resolved too, not only
    /// the typed one.
    #[cfg(unix)]
    #[test]
    fn a_project_opened_through_another_spelling_reopens_through_its_real_folder() {
        for (stored, unsaved) in [
            ("a symlink", false),
            ("a symlink", true),
            ("a relative path", false),
            ("a relative path", true),
        ] {
            let session = |typed_real: bool| {
                let project = two_scripts();
                let root = project.path().canonicalize().unwrap();
                let links = tempfile::tempdir().unwrap();
                let link = links.path().join("linked");
                std::os::unix::fs::symlink(&root, &link).unwrap();
                let spelled = if stored == "a symlink" {
                    link.clone()
                } else {
                    let cwd = std::env::current_dir().unwrap();
                    let ups = "../".repeat(cwd.components().count() - 1);
                    std::path::PathBuf::from(format!(
                        "{ups}{}",
                        root.display().to_string().trim_start_matches('/')
                    ))
                };
                let mut studio = session_on(&spelled, unsaved);
                let before = held_copies(&studio);
                let typed = if typed_real { &root } else { &spelled };
                let shown = open_by_dialog(&mut studio, &typed.display().to_string());
                (
                    shown,
                    project_session(&studio, &before, &spelled).replace(
                        &root.file_name().unwrap().to_string_lossy().into_owned(),
                        "<real>",
                    ),
                )
            };
            let own = session(false);
            let case = format!("{stored}, unsaved {unsaved}");
            assert!(own.0.is_empty(), "{case}: reopens: {own:?}");
            assert_eq!(session(true), own, "{case}");
        }
    }

    #[cfg(unix)]
    /// The folders of one Recent Projects session: the project Studio has open (`root`), another
    /// project (`other`) and a symlink to `root` (`link`), each with what names it in a session
    /// written as a placeholder, so sessions on copies of them compare.
    struct RecentFolders {
        /// `root`, `other` and the folder holding `link`, kept until the session ends.
        _dirs: [tempfile::TempDir; 3],
        /// The same three resolved, as they were made.
        paths: [std::path::PathBuf; 3],
    }

    #[cfg(unix)]
    impl RecentFolders {
        fn new() -> Self {
            let (root, other, links) = (two_scripts(), two_scripts(), tempfile::tempdir().unwrap());
            let paths = [&root, &other, &links].map(|d| d.path().canonicalize().unwrap());
            let folders = Self {
                _dirs: [root, other, links],
                paths,
            };
            std::os::unix::fs::symlink(folders.root(), folders.link()).unwrap();
            folders
        }

        fn root(&self) -> std::path::PathBuf {
            self.paths[0].clone()
        }

        fn other(&self) -> std::path::PathBuf {
            self.paths[1].clone()
        }

        fn link(&self) -> std::path::PathBuf {
            self.paths[2].join("linked")
        }

        /// A Studio session whose Recent Projects holds, as Studio records them, `root` through
        /// its symlink, `other` and `root` as written (each opened in turn, as its dialog opens
        /// it), with `root` open as [`session_on`] leaves it; and, before them, the Start
        /// screen's moved "Old Crossing" entry located at `located` with its Locate… box, if any.
        fn session(&self, located: Option<&std::path::Path>, unsaved: bool) -> StudioState {
            let mut studio = StudioState::new_with_sample();
            if let Some(file) = located {
                locate_old_crossing(&mut studio, file);
                let located = file.display().to_string();
                assert!(
                    studio.recent_projects.iter().any(|r| r.path == located),
                    "located: {:?}",
                    studio.recent_projects
                );
            }
            for folder in [self.link(), self.other(), self.root()] {
                studio.open_project_directory(&folder).unwrap();
            }
            studio
                .rename_project_file(A_ONLY, "renamed.pscript")
                .unwrap();
            studio.open_project_file_beside_map(GUIDE);
            studio.files.set_filter("guide".to_owned());
            if unsaved {
                let text = format!("{}# edited\n", shown(&studio).1);
                studio.update_active_script_source(text);
            }
            studio
        }

        /// [`project_session`] with every folder of the session written as a placeholder and the
        /// banner left out (it is compared on its own).
        fn compared(&self, s: &mut StudioState, before: &[(String, u64)]) -> String {
            let banner = s.last_error_banner.take();
            let session = project_session(s, before, &self.root())
                .replace(&self.other().display().to_string(), "<other>")
                .replace(
                    self.other().file_name().unwrap().to_str().unwrap(),
                    "<other name>",
                )
                .replace(&self.paths[2].display().to_string(), "<links>");
            s.last_error_banner = banner;
            session
        }
    }

    #[cfg(unix)]
    /// Locates the Start screen's moved "Old Crossing" entry at `path` with its Locate… box, as
    /// a user does.
    fn locate_old_crossing(studio: &mut StudioState, path: &std::path::Path) {
        let mut w = studio_window();
        studio.execute_command_action(crate::state::CommandAction::OpenStartScreen);
        w.wait(studio, 2);
        w.click(studio, "Locate Old Crossing");
        w.wait(studio, 1);
        let at = w.rect_where("Locate box", |_, _, input| input).center();
        w.click_at(studio, at, egui::PointerButton::Primary);
        w.key(studio, egui::Key::A, egui::Modifiers::COMMAND);
        w.type_text(studio, &path.display().to_string());
        w.click(studio, "Open located");
        w.wait(studio, 1);
    }

    /// The whole Studio window, as Studio draws it.
    fn studio_window() -> Window {
        Window::new(
            |ui, _, studio, ui_state| {
                draw_studio_ui(
                    ui,
                    studio,
                    ui_state,
                    egui::TextureId::default(),
                    egui::TextureId::default(),
                    0.0,
                );
            },
            egui::vec2(1600.0, 900.0),
        )
    }

    /// #5343: from Files alone, a person makes a library with its first behavior from a chosen
    /// template, adds a behavior to it from its folder's menu, opens the Built-in behaviors,
    /// reads why they are locked and copies one into the project; Undo File Action takes each
    /// back.
    #[test]
    fn files_makes_libraries_and_behaviors_and_copies_a_built_in() {
        use crate::script_workspace::BehaviorTemplateKind;
        let project = meadowbrook();
        let root = project.path();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        let mut panel = Window::files();
        panel.frame(&mut studio, Vec::new());

        panel.click(&mut studio, "Create a behavior, library or prefab");
        panel.click(&mut studio, "New library…");
        // The card asks for the library's name, then its first behavior's; the behavior's box
        // has the focus.
        panel.type_text(&mut studio, "Shop Keeper");
        let boxes = panel.rects_where(|_, _, text_input| text_input);
        panel.click_at(&mut studio, boxes[0].center(), egui::PointerButton::Primary);
        panel.type_text(&mut studio, "Village");
        let shown = panel
            .rect_where("template picker", |_, v, _| {
                v == Some("Start from: Talking character")
            })
            .center();
        panel.click_at(&mut studio, shown, egui::PointerButton::Primary);
        let choice = panel
            .rect_where("template choice", |l, v, _| {
                l == BehaviorTemplateKind::SupplyCounter.label()
                    || v == Some(BehaviorTemplateKind::SupplyCounter.label())
            })
            .center();
        panel.click_at(&mut studio, choice, egui::PointerButton::Primary);
        panel.wait(&mut studio, 1);
        assert!(
            panel
                .nodes
                .iter()
                .any(|n| n.1.as_deref() == Some("Creates libraries/village/shop_keeper.pscript")),
            "{:?}",
            panel.nodes
        );
        panel.click(&mut studio, "Create");
        let first = "libraries/village/shop_keeper.pscript";
        assert_eq!(
            std::fs::read_to_string(root.join(first)).unwrap(),
            BehaviorTemplateKind::SupplyCounter.template_source()
        );
        assert!(studio.files.pending_file_dialog.is_none());
        assert_eq!(studio.scripts.active_script.as_deref(), Some(first));
        assert_eq!(studio.files.libraries(), ["libraries/village"]);
        assert_eq!(
            studio.files.entries[first].parent_folder,
            "Libraries/village"
        );

        // The library's folder row offers a behavior in it.
        panel.frame(&mut studio, Vec::new());
        let row = panel
            .rect_where("village row", |l, _, _| l.starts_with("village ("))
            .center();
        panel.click_at(&mut studio, row, egui::PointerButton::Secondary);
        panel.click(&mut studio, "New behavior here…");
        panel.type_text(&mut studio, "Baker");
        // Frames pass, as they do between a person's key presses and clicks.
        panel.wait(&mut studio, 3);
        panel.click(&mut studio, "Create");
        let second = "libraries/village/baker.pscript";
        assert_eq!(
            std::fs::read_to_string(root.join(second)).unwrap(),
            BehaviorTemplateKind::TalkingCharacter.template_source()
        );

        // A project opened again lists its library from disk.
        let mut reopened = StudioState::new_with_sample();
        reopened.open_project_directory(root).unwrap();
        assert_eq!(reopened.files.libraries(), ["libraries/village"]);
        assert!(reopened.files.entries.contains_key(second));

        // The built-in behaviors say why they are locked and copy one in.
        studio.open_project_file(engine_scene::project_files::BUILT_IN_LIBRARY);
        let at = studio.files.active_tab;
        assert_eq!(
            studio.files.disambiguated_tab_titles()[at],
            "Built-in behaviors"
        );
        let mut window = studio_window();
        window.wait(&mut studio, 2);
        assert!(
            window.nodes.iter().any(|n| n.1.as_deref().is_some_and(
                |v| v.contains("locked so that updating Patina never changes your game")
            )),
            "{:?}",
            window.nodes
        );
        window.click(&mut studio, "Copy Talking character to project");
        // `guide.pscript` is the sample's own; the copy takes the next free name.
        let copy = "behaviors/guide_2.pscript";
        assert_eq!(
            std::fs::read_to_string(root.join(copy)).unwrap(),
            BehaviorTemplateKind::TalkingCharacter.template_source()
        );
        assert_eq!(studio.scripts.active_script.as_deref(), Some(copy));

        // A name typed with Enter in one frame is the name used.
        panel.click(&mut studio, "Create a behavior, library or prefab");
        panel.click(&mut studio, "New behavior…");
        panel.frame(
            &mut studio,
            vec![
                egui::Event::Text("Inn".into()),
                egui::Event::Key {
                    key: egui::Key::Enter,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        let inn = "behaviors/inn.pscript";
        assert!(
            root.join(inn).exists(),
            "{:?}",
            studio.files.pending_file_dialog
        );

        for path in [inn, copy, second, first] {
            studio.undo_file_operation().unwrap();
            assert!(!root.join(path).exists(), "{path}");
            assert!(!studio.files.entries.contains_key(path), "{path}");
        }
        assert!(studio.files.libraries().is_empty());
    }

    /// Files' **+ New** makes a prefab by name, opens it, and offers it for placing at once.
    /// Undo File Action takes it back, but not while the map uses it.
    #[test]
    fn a_new_prefab_is_named_made_opened_and_undone_by_hand() {
        let project = meadowbrook();
        let root = project.path();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(root).unwrap();
        let mut panel = Window::files();
        panel.frame(&mut studio, Vec::new());
        panel.click(&mut studio, "Create a behavior, library or prefab");
        panel.click(&mut studio, "New prefab…");
        panel.type_text(&mut studio, "Old Lamp");
        panel.wait(&mut studio, 1);
        let says = |panel: &Window, words: &str| {
            assert!(
                panel.nodes.iter().any(|n| n.1.as_deref() == Some(words)),
                "{words}: {:?}",
                panel.nodes
            );
        };
        says(&panel, "This cannot be changed later.");
        says(&panel, "Creates prefabs/old_lamp.prefab.json");
        panel.click(&mut studio, "Create");
        let lamp = "prefabs/old_lamp.prefab.json";
        assert!(studio.files.pending_file_dialog.is_none());
        assert!(root.join(lamp).exists(), "{:?}", studio.last_error_banner);
        assert!(studio.prefab_drafts.contains(lamp));
        assert_eq!(
            studio.files.open_tabs[studio.files.active_tab].canonical_path(),
            lamp
        );

        // The same name again is refused, and the card stays open to change it.
        panel.click(&mut studio, "Create a behavior, library or prefab");
        panel.click(&mut studio, "New prefab…");
        panel.type_text(&mut studio, "old lamp");
        panel.wait(&mut studio, 1);
        panel.click(&mut studio, "Create");
        assert!(studio.files.pending_file_dialog.is_some());
        assert!(studio.last_error_banner.as_deref().unwrap().contains(lamp));
        panel.click(&mut studio, "Cancel");
        assert!(studio.files.pending_file_dialog.is_none());

        studio
            .place_prefab_at("old_lamp", glam::Vec2::new(32.0, 32.0))
            .unwrap();
        assert!(studio.undo_file_operation().is_err());
        assert!(root.join(lamp).exists());
        // Undo works on the document in front, so go back to the map's tab first.
        let map = studio
            .files
            .open_tabs
            .iter()
            .position(|tab| tab.canonical_path() == MAIN_MAP)
            .unwrap();
        studio.activate_open_tab(map);
        assert!(studio.undo().unwrap().is_some());
        studio.undo_file_operation().unwrap();
        assert!(!root.join(lamp).exists());
        assert!(!studio.files.entries.contains_key(lamp));
        assert!(!studio.prefab_drafts.contains(lamp));
        assert!(studio.prefabs.get("old_lamp").is_none());
    }

    #[test]
    fn closing_in_the_paste_frame_preserves_the_edit_until_explicit_discard() {
        use egui::{
            Event,
            accesskit::{Action, ActionRequest, TreeId},
        };
        let click = |w: &mut Window, studio: &mut StudioState, label: &str| {
            let tree = w.accesskit_frame(studio, Vec::new()).unwrap();
            let target_node = tree
                .nodes
                .iter()
                .find_map(|(id, n)| {
                    (n.role() == Role::Button && n.label() == Some(label)).then_some(*id)
                })
                .unwrap_or_else(|| panic!("no button {label}"));
            Event::AccessKitActionRequest(ActionRequest {
                action: Action::Click,
                target_tree: TreeId::ROOT,
                target_node,
                data: None,
            })
        };
        for native in [false, true] {
            let project = meadowbrook();
            let path = project.path().join(GUIDE);
            let disk = std::fs::read(&path).unwrap();
            let mut studio = StudioState::new_with_sample();
            studio.open_project_directory(project.path()).unwrap();
            let mut w = studio_window();
            show_script(&mut w, &mut studio, false, GUIDE);
            w.wait(&mut studio, 2);
            let original = shown(&studio).1;
            w.focus_box(&mut studio, &original);
            assert!(!studio.has_any_unsaved_changes());

            let mut events = vec![Event::Paste("pending edit".into())];
            if native {
                w.ui_state.close_requested = true;
            } else {
                events.push(click(&mut w, &mut studio, "Close window"));
            }
            w.frame(&mut studio, events);
            let edited = shown(&studio);
            assert!(edited.1.contains("pending edit") && edited.2);
            assert!(!studio.should_exit_app);
            assert!(matches!(
                studio.modal,
                Some(StudioModal::UnsavedChangesPrompt {
                    pending: PendingDestructiveAction::CloseWindow,
                })
            ));
            w.wait(&mut studio, 2);
            let cancel = click(&mut w, &mut studio, "Cancel (Keep Editing)");
            w.ui_state.close_requested = true; // duplicate native close while deciding
            w.frame(&mut studio, vec![cancel]);
            assert!(studio.modal.is_none() && !studio.should_exit_app);
            assert_eq!(shown(&studio), edited);

            w.click(&mut studio, "Close window");
            w.wait(&mut studio, 2);
            assert!(!studio.should_exit_app);
            w.click(&mut studio, "Discard Unsaved Changes");
            assert!(studio.should_exit_app && studio.modal.is_none());
            assert_eq!(std::fs::read(&path).unwrap(), disk);
        }
    }

    /// An operating-system close (Alt+F4, the taskbar) comes without the click that would
    /// blur a field that saves on blur. Its typed text is kept and the close asks first; a
    /// clean close still exits.
    #[test]
    fn an_os_close_keeps_text_typed_in_a_field_that_saves_on_blur() {
        for typed in [true, false] {
            let mut studio = StudioState::new_with_sample();
            studio.selected_entity = None;
            studio.set_workspace(engine_scene::viewport::studio::StudioPatch {
                context: Some(engine_scene::viewport::studio::Context::Inspector),
                properties: Some(true),
                ..Default::default()
            });
            let mut w = studio_window();
            w.wait(&mut studio, 3);
            let label = w.rect_where("scene id label", |_, v, _| v == Some("Persistent scene ID"));
            let field = w
                .rects_where(|_, _, input| input)
                .into_iter()
                .filter(|r| r.top() >= label.top() - 2.0)
                .min_by(|a, b| a.top().total_cmp(&b.top()))
                .expect("scene id field");
            w.click_at(&mut studio, field.center(), egui::PointerButton::Primary);
            if typed {
                w.type_text(&mut studio, "probe_scene");
            }
            assert!(!studio.has_any_unsaved_changes());
            w.ui_state.close_requested = true;
            for _ in 0..3 {
                w.frame(&mut studio, Vec::new());
            }
            let id = studio
                .doc
                .properties
                .get("scene_id")
                .and_then(|v| v.as_str());
            if typed {
                assert!(
                    !studio.should_exit_app,
                    "Studio exited and dropped the typed scene ID"
                );
                assert_eq!(id, Some("probe_scene"));
                assert!(matches!(
                    studio.modal,
                    Some(StudioModal::UnsavedChangesPrompt {
                        pending: PendingDestructiveAction::CloseWindow,
                    })
                ));
            } else {
                assert!(studio.should_exit_app && studio.modal.is_none());
                assert_eq!(id, None);
            }
        }
    }

    #[test]
    fn file_menu_reopening_the_held_project_leaves_welcome_with_edits_intact() {
        let project = meadowbrook();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(project.path()).unwrap();
        let at = IVec2::new(0, 0);
        let value = studio.doc.layer("Ground").unwrap().get_tile(at);
        let painted = if value == 3 { 1 } else { 3 };
        studio
            .paint_specific_tile_at("Ground", at, painted, None)
            .unwrap();
        let revision = studio.undo.revision();
        studio.execute_command_action(CommandAction::OpenStartScreen);
        let mut w = studio_window();
        w.wait(&mut studio, 2);
        assert!(w.shows("start"));
        w.click(&mut studio, "File");
        w.click(&mut studio, "Open project directory…");
        w.wait(&mut studio, 2);
        assert!(w.ui_state.new_project.is_open());
        w.type_text(&mut studio, &project.path().display().to_string());
        w.key(&mut studio, Key::Enter, egui::Modifiers::NONE);
        w.wait(&mut studio, 2);
        assert!(!w.ui_state.new_project.is_open() && studio.modal.is_none());
        assert!(!w.shows("start") && w.shows("scenes"));
        assert!(studio.undo.is_dirty());
        assert_eq!(studio.undo.revision(), revision);
        assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(at), painted);
    }

    /// Clicks Open on the Start screen's Recent Projects entry for `path` and returns what the
    /// session's modal is after it.
    fn open_recent(studio: &mut StudioState, path: &str) -> String {
        let mut w = studio_window();
        studio.execute_command_action(crate::state::CommandAction::OpenStartScreen);
        w.wait(studio, 2);
        let entry = studio
            .recent_projects
            .iter()
            .find(|r| r.path == path)
            .unwrap_or_else(|| panic!("no recent entry {path}: {:?}", studio.recent_projects));
        let label = format!("Open recent project {} ({})", entry.name, entry.path);
        w.click(studio, &label);
        w.wait(studio, 2);
        format!("{:?}", studio.modal)
    }

    #[cfg(unix)]
    /// Opens `typed` through the Start screen's "Open project directory" and its dialog, as a
    /// user does, and returns the modal after it and the dialog's error, if it stays open with one.
    fn open_through_dialog(studio: &mut StudioState, typed: &str) -> (String, Option<String>) {
        let mut w = studio_window();
        studio.execute_command_action(crate::state::CommandAction::OpenStartScreen);
        w.wait(studio, 2);
        w.click(studio, "Open project directory");
        w.wait(studio, 2);
        let browse = w.rect_where("Browse…", |l, _, _| l == "Browse…").center();
        let at = w
            .nodes
            .iter()
            .filter(|n| n.2)
            .min_by(|a, b| {
                (a.3.center().y - browse.y)
                    .abs()
                    .total_cmp(&(b.3.center().y - browse.y).abs())
            })
            .map(|n| n.3.center())
            .unwrap();
        w.click_at(studio, at, egui::PointerButton::Primary);
        w.type_text(studio, typed);
        w.wait(studio, 1);
        let button = w
            .nodes
            .iter()
            .filter(|n| n.0 == "Open project")
            .max_by(|a, b| a.3.min.y.total_cmp(&b.3.min.y))
            .map(|n| n.3)
            .expect("the Open project button");
        w.click_at(studio, button.center(), egui::PointerButton::Primary);
        w.wait(studio, 2);
        // The dialog stays open on a refusal or failure, its error below the button.
        let still_open = w
            .nodes
            .iter()
            .any(|n| n.1.as_deref() == Some("Project directory"));
        let error = still_open.then(|| {
            w.nodes
                .iter()
                .filter(|n| n.3.min.y >= button.max.y && (n.3.min.x - button.min.x).abs() < 2.0)
                .filter_map(|n| n.1.clone().filter(|_| n.0.is_empty()))
                .max_by_key(String::len)
                .expect("the dialog's error")
        });
        (format!("{:?}", studio.modal), error)
    }

    /// Recent Projects' Open on a project folder's entry opens it as the Start screen's "Open
    /// project" dialog opens that folder: the project Studio has open (reopened), the same one
    /// recorded through a symlink (reopened, item 159), another project (opened afresh), and a
    /// project folder whose maps have since gone (it fails); with unsaved edits another project
    /// is refused. The session and the modal end alike; a refusal leaves its own words in the
    /// banner, as on the dialog's path, and a failure shows there in the words the dialog shows
    /// beside its box. Each ends so too after an earlier error left in the banner, its own or
    /// another's, with and without unsaved edits.
    #[cfg(unix)]
    #[test]
    fn a_recent_project_folder_opens_as_the_open_project_dialog_opens_it() {
        const REFUSAL: &str =
            "Save or discard the current project's edits before opening another project.";
        for base in [
            "the current project",
            "it through a symlink",
            "another project",
            "a project folder now without maps",
        ] {
            // Before the open compared: nothing; an earlier try of the same entry by its Open; Open
            // on the absent sample entry or Locate… of a path not on disk (either leaves
            // its error in the banner, with or without unsaved edits).
            for earlier in [
                "",
                "the same entry",
                "the sample's entry",
                "a Locate… not on disk",
            ] {
                for unsaved in [false, true] {
                    let run = |by_recent: bool| {
                        let folders = RecentFolders::new();
                        let mut studio = folders.session(None, unsaved);
                        let entry = match base {
                            "the current project" => folders.root(),
                            "it through a symlink" => folders.link(),
                            _ => folders.other(),
                        };
                        if base == "a project folder now without maps" {
                            std::fs::remove_dir_all(entry.join("scenes")).unwrap();
                        }
                        let entry = entry.display().to_string();
                        match earlier {
                            "the same entry" => {
                                open_recent(&mut studio, &entry);
                            }
                            "the sample's entry" => {
                                open_recent(&mut studio, "scenes/meadowbrook_sample.scene.json");
                                assert!(studio.last_error_banner.as_deref().is_some_and(
                                    |banner| {
                                        banner.contains("scenes/meadowbrook_sample.scene.json")
                                    }
                                ));
                            }
                            "a Locate… not on disk" => {
                                let gone = folders.paths[2].join("not-on-disk");
                                locate_old_crossing(&mut studio, &gone);
                                let banner = studio.last_error_banner.clone().unwrap_or_default();
                                assert!(
                                    banner.starts_with("Cannot locate")
                                        && banner.contains("not-on-disk"),
                                    "the typed path's error: {banner}"
                                );
                            }
                            _ => {}
                        }
                        let before = held_copies(&studio);
                        let (modal, shown) = if by_recent {
                            (open_recent(&mut studio, &entry), None)
                        } else {
                            open_through_dialog(&mut studio, &entry)
                        };
                        let other = folders.other().display().to_string();
                        let links = folders.paths[2].display().to_string();
                        let written =
                            |t: String| t.replace(&other, "<other>").replace(&links, "<links>");
                        let shown = shown.map(written);
                        let banner = studio.last_error_banner.clone().map(written);
                        (folders.compared(&mut studio, &before), modal, shown, banner)
                    };
                    let (recent, dialog) = (run(true), run(false));
                    let name = format!("{base}, after {earlier:?}, unsaved {unsaved}");
                    assert_eq!(recent.0, dialog.0, "{name}: the session");
                    assert_eq!(recent.1, dialog.1, "{name}: the modal");
                    // Both folders of another project are refused with unsaved edits, before
                    // anything is loaded.
                    let another = matches!(
                        base,
                        "another project" | "a project folder now without maps"
                    );
                    let refused = unsaved && another;
                    let failed = !unsaved && base == "a project folder now without maps";
                    assert_eq!(
                        dialog.2.is_some(),
                        refused || failed,
                        "{name}: {:?}",
                        dialog.2
                    );
                    // A refusal leaves its own words in the banner on both paths; a failure shows
                    // in the banner what the dialog shows beside its box; an open leaves the
                    // banner as the dialog's path leaves it.
                    let expected = if refused {
                        Some(REFUSAL.to_owned())
                    } else if failed {
                        dialog.2.clone()
                    } else {
                        dialog.3.clone()
                    };
                    if refused {
                        assert_eq!(dialog.3, expected, "{name}: the dialog path's banner");
                    }
                    assert_eq!(recent.3, expected, "{name}: the banner");
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn recent_opens_a_held_map_in_another_tab_after_its_file_disappears() {
        // Locate may record the map through the project's link to its scenes folder.
        for rel in [MAIN_MAP, "levels/meadowbrook.scene.json"] {
            let (project, _links) = linked_maps();
            let map = project.path().join(rel);
            let mut studio = map_session_on(project.path(), false, false);
            locate_old_crossing(&mut studio, &map);
            studio.open_project_file(SECOND_MAP);
            assert_eq!(studio.current_map_path(), SECOND_MAP);
            assert_eq!(map_tabs(&studio), [MAIN_MAP, SECOND_MAP]);
            let recents = studio.recent_projects.clone();
            std::fs::remove_file(&map).unwrap();

            open_recent(&mut studio, &map.display().to_string());
            assert_eq!(studio.modal, None);
            assert_eq!(studio.current_map_path(), MAIN_MAP);
            assert_eq!(map_tabs(&studio), [MAIN_MAP, SECOND_MAP]);
            assert_eq!(studio.recent_projects, recents);
            assert_eq!(studio.last_error_banner, None);
            assert!(!map.exists());
        }
    }

    #[test]
    fn recent_prompts_before_opening_a_held_ldtk_import_that_has_never_been_saved() {
        let project = meadowbrook();
        let mut studio = map_session_on(project.path(), false, false);
        let ldtk = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../engine_tilemap/tests/fixtures/small.ldtk");
        studio.import_ldtk_from(&ldtk, Some("Level_0")).unwrap();
        let target = studio.scene_path.clone();
        assert!(target.starts_with(project.path()));
        let recents = studio.recent_projects.clone();
        let path = &recents[0].path;
        assert_eq!(*path, target.display().to_string().replace('\\', "/"));
        assert!(!target.exists());
        assert!(studio.undo.is_dirty());

        open_recent(&mut studio, path);
        assert_eq!(
            studio.modal,
            Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenScene { path: path.clone() },
            })
        );
        assert_eq!(studio.recent_projects, recents);
        assert!(!target.exists());
        assert!(studio.undo.is_dirty());

        let mut w = studio_window();
        w.wait(&mut studio, 2);
        w.click(&mut studio, "Save & Continue");
        w.wait(&mut studio, 2);
        assert!(target.is_file());
        assert_eq!(studio.scene_path, target);
        assert!(!studio.undo.is_dirty());
        assert_eq!(studio.modal, None);
        assert_eq!(studio.last_error_banner, None);
        assert_eq!(studio.recent_projects, recents);
    }

    /// Both a folder and a scene located in it can disappear between recording and Open.
    /// The sample's Recent entry also names a path absent here. Only the clicked row changes.
    #[cfg(unix)]
    #[test]
    fn a_gone_recent_entry_stops_before_the_unsaved_prompt() {
        for unsaved in [true, false] {
            let folders = RecentFolders::new();
            let map = folders.other().join("scenes/meadowbrook.scene.json");
            let mut studio = folders.session(Some(&map), unsaved);
            let script = folders.root().join(GUIDE);
            let bytes = std::fs::read(&script).unwrap();
            let copies = held_copies(&studio);
            let edit = shown(&studio);
            assert_eq!(edit.2, unsaved);
            std::fs::remove_dir_all(folders.other()).unwrap();

            for path in [
                folders.other().display().to_string(),
                map.display().to_string(),
                "scenes/meadowbrook_sample.scene.json".to_owned(),
            ] {
                let mut expected = studio.recent_projects.clone();
                let row = expected.iter_mut().find(|r| r.path == path).unwrap();
                assert!(!row.is_missing);
                row.is_missing = true;
                let name = row.name.clone();
                let modal = open_recent(&mut studio, &path);
                assert_eq!(modal, "Some(StartScreen)", "{path}");
                assert_eq!(studio.recent_projects, expected);
                assert_eq!(std::fs::read(&script).unwrap(), bytes);
                assert_eq!(held_copies(&studio), copies);
                assert_eq!(shown(&studio), edit);
                let banner = format!("Cannot open `{path}`: file or folder no longer exists.");
                assert_eq!(studio.last_error_banner.as_deref(), Some(banner.as_str()));

                let mut w = studio_window();
                w.wait(&mut studio, 2);
                assert!(w.nodes.iter().any(|n| n.1.as_ref() == Some(&banner)));
                for label in [
                    format!("Locate {name}"),
                    format!("Remove {name} from recent"),
                ] {
                    assert!(w.nodes.iter().any(|n| n.0 == label), "{label}");
                }
            }
        }
    }

    /// Locate can leave two rows pointing at one file. Opening the second must leave the
    /// first alone, even if both paths have gone.
    #[test]
    fn a_gone_recent_entry_is_identified_by_the_clicked_row() {
        let project = meadowbrook();
        let map = project.path().join(MAIN_MAP);
        let mut studio = StudioState::new_with_sample();
        studio.record_recent_project("Existing", map.display().to_string());
        let index = studio
            .recent_projects
            .iter()
            .position(|r| r.name == "Old Crossing")
            .unwrap();
        studio
            .locate_recent_project(index, map.display().to_string())
            .unwrap();
        // Release the map opened by Locate so neither row has a held copy.
        studio.open_sample_scene();
        assert_ne!(studio.scene_path, map);
        let mut expected = studio.recent_projects.clone();
        assert_eq!(expected[0].path, expected[index].path);
        // The recorded file is gone even if a regular file now occupies its parent.
        let parent = map.parent().unwrap();
        std::fs::remove_dir_all(parent).unwrap();
        std::fs::write(parent, b"no longer a folder").unwrap();

        let mut w = studio_window();
        studio.execute_command_action(crate::state::CommandAction::OpenStartScreen);
        w.wait(&mut studio, 2);
        assert_eq!(studio.recent_projects, expected);
        let label = format!(
            "Open recent project Old Crossing ({})",
            expected[index].path
        );
        w.click(&mut studio, &label);
        expected[index].is_missing = true;
        assert_eq!(studio.recent_projects, expected);

        // The public path-based entry point still addresses the first match.
        assert!(
            studio
                .open_recent_project(expected[0].path.clone())
                .is_err()
        );
        expected[0].is_missing = true;
        assert_eq!(studio.recent_projects, expected);
    }

    /// An existing scene and an inconclusive metadata check still follow Open Scene.
    #[cfg(unix)]
    #[test]
    fn other_recent_entries_open_as_open_scene_opens_them() {
        for case in ["a scene file", "a symlink loop"] {
            for unsaved in [false, true] {
                let run = |by_recent: bool| {
                    let folders = RecentFolders::new();
                    let map = folders.other().join("scenes/meadowbrook.scene.json");
                    let mut studio = folders.session(Some(&map), unsaved);
                    if case == "a symlink loop" {
                        std::fs::remove_file(&map).unwrap();
                        std::os::unix::fs::symlink(&map, &map).unwrap();
                    }
                    let entry = map.display().to_string();
                    let before = held_copies(&studio);
                    let modal = if by_recent {
                        open_recent(&mut studio, &entry)
                    } else {
                        let mut w = studio_window();
                        studio.execute_command_action(crate::state::CommandAction::OpenStartScreen);
                        w.wait(&mut studio, 2);
                        let _ = studio.request_open_scene(entry.clone());
                        w.wait(&mut studio, 2);
                        format!("{:?}", studio.modal)
                    };
                    let other = folders.other().display().to_string();
                    let banner = studio
                        .last_error_banner
                        .clone()
                        .map(|b| b.replace(&other, "<other>"));
                    (
                        folders.compared(&mut studio, &before),
                        modal.replace(&other, "<other>"),
                        banner,
                    )
                };
                let name = format!("{case}, unsaved {unsaved}");
                let recent = run(true);
                assert_eq!(recent, run(false), "{name}");
                if unsaved {
                    assert!(
                        recent.1.contains("UnsavedChangesPrompt"),
                        "{name}: {}",
                        recent.1
                    );
                }
            }
        }
    }

    /// Locate… on the moved "Old Crossing" entry opens a project folder as a project, as before: the
    /// entry gives way to the project's own, which Studio records as the folder was typed.
    #[cfg(unix)]
    #[test]
    fn locate_opens_a_project_folder_as_before() {
        let folders = RecentFolders::new();
        let mut studio = StudioState::new_with_sample();
        locate_old_crossing(&mut studio, &folders.other());
        assert_eq!(studio.files.project_root, Some(folders.other()));
        let recents: Vec<_> = studio
            .recent_projects
            .iter()
            .map(|r| (r.name.as_str(), r.path.as_str(), r.is_missing))
            .collect();
        let other = folders.other().display().to_string();
        let name = folders
            .other()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(
            recents,
            [
                (name.as_str(), other.as_str(), false),
                ("Meadowbrook", "scenes/meadowbrook_sample.scene.json", false)
            ]
        );
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod map_history_panel_tests {
    use super::*;
    use serde_json::json;

    /// Draws the Undo History panel headless; returns each node's accessible name and centre.
    fn frame(
        ctx: &egui::Context,
        studio: &mut StudioState,
        events: Vec<egui::Event>,
        time: &mut f64,
    ) -> Vec<(String, egui::Pos2)> {
        *time += 0.1;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(900.0, 900.0),
            )),
            time: Some(*time),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| draw_undo_history_panel(ui, studio));
        out.textures_delta.clear();
        out.platform_output
            .accesskit_update
            .map(|u| {
                u.nodes
                    .iter()
                    .filter_map(|(_, n)| {
                        let b = n.bounds()?;
                        // AccessKit widens egui's f32 rectangles to f64; narrowing is exact.
                        #[allow(clippy::cast_possible_truncation)]
                        let centre =
                            egui::pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32);
                        Some((
                            format!(
                                "{}{}",
                                n.label().unwrap_or_default(),
                                n.value().unwrap_or_default()
                            ),
                            centre,
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn click(
        ctx: &egui::Context,
        studio: &mut StudioState,
        time: &mut f64,
        label: &str,
        nth: usize,
    ) -> Vec<(String, egui::Pos2)> {
        let nodes = frame(ctx, studio, Vec::new(), time);
        // The `nth` from the top: AccessKit lists nodes in no drawn order.
        let mut matching: Vec<egui::Pos2> = nodes
            .iter()
            .filter(|(l, _)| l == label)
            .map(|(_, p)| *p)
            .collect();
        matching.sort_by(|a, b| a.y.total_cmp(&b.y));
        let pos = *matching
            .get(nth)
            .unwrap_or_else(|| panic!("no {label} #{nth}: {nodes:?}"));
        let press = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        frame(
            ctx,
            studio,
            vec![egui::Event::PointerMoved(pos), press(true)],
            time,
        );
        frame(ctx, studio, vec![press(false)], time);
        frame(ctx, studio, Vec::new(), time)
    }

    /// Presses Ctrl+`key` (with Shift when `shift`) through Studio's shortcuts, then draws the
    /// Undo History panel.
    fn press(
        ctx: &egui::Context,
        studio: &mut StudioState,
        time: &mut f64,
        key: egui::Key,
        shift: bool,
    ) -> Vec<(String, egui::Pos2)> {
        let modifiers = egui::Modifiers {
            ctrl: true,
            command: true,
            shift,
            ..Default::default()
        };
        *time += 0.1;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(900.0, 900.0),
            )),
            time: Some(*time),
            events: vec![
                egui::Event::ModifiersChanged(modifiers),
                egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers,
                },
            ],
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            handle_global_shortcuts(
                &ui.ctx().clone(),
                studio,
                &mut StudioUiInteraction::default(),
                false,
            );
            draw_undo_history_panel(ui, studio);
        });
        out.textures_delta.clear();
        // The keys are let go before anything else is clicked.
        frame(
            ctx,
            studio,
            vec![egui::Event::ModifiersChanged(egui::Modifiers::default())],
            time,
        )
    }

    /// Ctrl+Z takes back Studio's own newest edit, not an agent's that came after it, and
    /// Ctrl+Shift+Z puts it back. When the agent's edit builds on Studio's, Ctrl+Z asks first,
    /// as the panel does, and "Undo all 2" undoes both as one change. With nothing of Studio's
    /// left, Ctrl+Z says so and changes nothing. Checked after every press.
    #[test]
    fn the_header_says_while_studio_shares_the_map_with_agents() {
        let project = tempfile::tempdir().unwrap();
        let sessions = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        // The document header's labels, as AccessKit reads them.
        let header = |studio: &StudioState| -> Vec<String> {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(900.0, 200.0),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                workspace::identity(ui, studio);
            });
            out.textures_delta.clear();
            out.platform_output
                .accesskit_update
                .map(|u| {
                    u.nodes
                        .iter()
                        .map(|(_, n)| {
                            format!(
                                "{}{}",
                                n.label().unwrap_or_default(),
                                n.value().unwrap_or_default()
                            )
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let shared = |labels: &[String]| labels.iter().any(|l| l == "Shared");
        let before = header(&studio);
        assert!(before.iter().any(|l| l == "Saved"), "{before:?}");
        assert!(!shared(&before));
        studio
            .start_sharing(Some(&sessions.path().join("s")), std::sync::Arc::new(|| {}))
            .unwrap();
        assert!(shared(&header(&studio)));
        studio.execute_command_action(CommandAction::ToggleSharingWithAgents);
        assert!(!shared(&header(&studio)));
    }

    #[test]
    fn document_open_switches_sharing_only_after_the_person_clicks() {
        let project = tempfile::tempdir().unwrap();
        let sessions = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let original = studio.current_map_path();
        let other = "scenes/second.scene.json";
        std::fs::copy(&studio.scene_path, project.path().join(other)).unwrap();
        studio.files.register_map_entry(other);
        studio
            .start_sharing(Some(&sessions.path().join("s")), std::sync::Arc::new(|| {}))
            .unwrap();
        studio.open_project_file(other);
        let active = studio.undo.origin();
        assert_eq!(studio.sharing_status().unwrap().map, original);
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut time = 0.0;
        let nodes = click(&ctx, &mut studio, &mut time, "Share this map instead", 0);
        assert_eq!(studio.sharing_status().unwrap().map, other);
        assert_eq!(studio.undo.origin(), active);
        assert!(
            nodes
                .iter()
                .any(|(name, _)| name == &format!("Sharing {other}"))
        );
        assert!(
            !nodes
                .iter()
                .any(|(name, _)| name == "Share this map instead")
        );
    }

    #[test]
    fn the_history_panel_shares_names_agents_and_filters_studios_entries() {
        let project = tempfile::tempdir().unwrap();
        let sessions = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let entity = *studio.doc.entities.keys().next().unwrap();
        let set = |studio: &mut StudioState, actor: &str, value: [f32; 2]| {
            studio.undo.set_actor(actor);
            studio
                .set_entity_property(entity, "engine.transform", "xy", json!(value), None)
                .unwrap();
            studio.undo.set_actor(engine_scene::actor::STUDIO);
        };
        set(&mut studio, engine_scene::actor::STUDIO, [1.0, 1.0]);
        set(&mut studio, "stdio:agent-a", [2.0, 2.0]);
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut time = 0.0;
        let has = |nodes: &[(String, egui::Pos2)], f: &dyn Fn(&str) -> bool| {
            nodes.iter().any(|(l, _)| f(l))
        };

        // Shared (as `--share` does), stopped and shared again from the panel: the same command
        // as the Command Palette, in the same session folder.
        studio
            .start_sharing(Some(&sessions.path().join("s")), std::sync::Arc::new(|| {}))
            .unwrap();
        let nodes = click(&ctx, &mut studio, &mut time, "Stop sharing", 0);
        assert_eq!(studio.sharing_status(), None);
        assert!(has(&nodes, &|l| l == "Not shared with agents"), "{nodes:?}");
        let nodes = click(&ctx, &mut studio, &mut time, "Share with agents", 0);
        let relative = studio.sharing_status().expect("shared from the panel").map;
        assert!(
            has(&nodes, &|l| l
                == format!("Sharing {relative} · stdio:agent-a")),
            "the agents whose entries are in the history: {nodes:?}"
        );
        assert!(
            has(&nodes, &|l| l.ends_with("(stdio:agent-a)")),
            "{nodes:?}"
        );

        // Only Studio's entries: the agent's is hidden, Studio's stays.
        let nodes = click(&ctx, &mut studio, &mut time, "Only Studio's entries", 0);
        assert!(studio.history_only_studio);
        assert!(
            !has(&nodes, &|l| l.ends_with("(stdio:agent-a)")),
            "{nodes:?}"
        );
        assert!(has(&nodes, &|l| l.ends_with("(studio)")), "{nodes:?}");

        let revision = studio.undo.revision();
        let nodes = click(&ctx, &mut studio, &mut time, "Acquire lease", 0);
        assert_eq!(studio.lease_info()["mine"], true);
        assert!(has(&nodes, &|l| l.contains("· studio ·")), "{nodes:?}");
        click(&ctx, &mut studio, &mut time, "Release lease", 0);
        assert!(studio.lease_info().is_null());
        assert_eq!(studio.undo.revision(), revision);

        let nodes = click(&ctx, &mut studio, &mut time, "Stop sharing", 0);
        assert_eq!(studio.sharing_status(), None);
        assert!(has(&nodes, &|l| l == "Not shared with agents"), "{nodes:?}");
        drop(sessions);
    }

    #[test]
    fn ctrl_z_takes_back_studios_own_edit_and_asks_before_an_agents() {
        let mut studio = StudioState::new_with_sample();
        let entity = *studio.doc.entities.keys().next().unwrap();
        let other = *studio.doc.entities.keys().nth(1).unwrap();
        let xy = |studio: &StudioState, id| {
            studio.doc.entities[&id].components["engine.transform"]["xy"].clone()
        };
        let (start, other_start) = (xy(&studio, entity), xy(&studio, other));
        let set = |studio: &mut StudioState, actor: &str, id, value: [f32; 2]| {
            // An agent's request lands on the same history under its own actor.
            studio.undo.set_actor(actor);
            studio
                .set_entity_property(id, "engine.transform", "xy", json!(value), None)
                .unwrap();
            studio.undo.set_actor(engine_scene::actor::STUDIO);
        };
        set(
            &mut studio,
            engine_scene::actor::STUDIO,
            entity,
            [10.0, 20.0],
        );
        set(&mut studio, "stdio:agent-a", other, [30.0, 40.0]);
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut time = 0.0;
        frame(&ctx, &mut studio, Vec::new(), &mut time);

        press(&ctx, &mut studio, &mut time, egui::Key::Z, false);
        assert_eq!(xy(&studio, entity), start, "Studio's own edit is undone");
        assert_eq!(xy(&studio, other), json!([30.0, 40.0]), "the agent's stays");

        press(&ctx, &mut studio, &mut time, egui::Key::Z, true);
        assert_eq!(xy(&studio, entity), json!([10.0, 20.0]), "and redone");
        assert_eq!(xy(&studio, other), json!([30.0, 40.0]));

        set(&mut studio, "stdio:agent-a", entity, [50.0, 60.0]);
        let revision = studio.undo.revision();
        let nodes = press(&ctx, &mut studio, &mut time, egui::Key::Z, false);
        assert!(
            nodes.iter().any(|(l, _)| l.contains("needs 1 other entry")),
            "{nodes:?}"
        );
        assert_eq!(
            (xy(&studio, entity), studio.undo.revision()),
            (json!([50.0, 60.0]), revision),
            "nothing changes before the confirm"
        );

        click(&ctx, &mut studio, &mut time, "Undo all 2", 0);
        assert_eq!(xy(&studio, entity), start);
        assert_eq!(xy(&studio, other), json!([30.0, 40.0]));
        assert_eq!(studio.undo.revision(), revision + 1, "one change");

        press(&ctx, &mut studio, &mut time, egui::Key::Z, false);
        assert_eq!(xy(&studio, other), json!([30.0, 40.0]), "the agent's stays");
        assert!(
            studio
                .last_error_banner
                .as_deref()
                .is_some_and(|b| b.starts_with("Nothing of yours to undo")),
            "{:?}",
            studio.last_error_banner
        );
        assert_ne!(other_start, json!([30.0, 40.0]));
    }

    /// The panel lists every map entry with its ID and actor and undoes one that is not the
    /// newest; one that a later entry builds on asks first, and "Undo all 2" undoes both.
    #[test]
    fn the_panel_undoes_an_older_entry_and_asks_before_a_cascade() {
        let mut studio = StudioState::new_with_sample();
        let entity = *studio.doc.entities.keys().next().unwrap();
        let other = *studio.doc.entities.keys().nth(1).unwrap();
        let before = studio.doc.entities[&entity].clone();
        for (id, xy) in [
            (entity, [10.0, 20.0]),
            (other, [30.0, 40.0]),
            (entity, [50.0, 60.0]),
        ] {
            studio
                .set_entity_property(id, "engine.transform", "xy", json!(xy), None)
                .unwrap();
        }
        let ids: Vec<u64> = studio.map_history_rows().0.iter().map(|e| e.id).collect();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut time = 0.0;
        let nodes = frame(&ctx, &mut studio, Vec::new(), &mut time);
        let shown = |nodes: &[(String, egui::Pos2)], text: &str| {
            nodes.iter().any(|(l, _)| l.contains(text))
        };
        assert!(shown(&nodes, &format!("#{}", ids[2])), "{nodes:?}");

        // Rows are newest first: the second Undo is the other entity's move, which nothing
        // builds on.
        let nodes = click(&ctx, &mut studio, &mut time, "Undo", 1);
        assert_eq!(studio.history_prompt, None);
        assert!(shown(&nodes, "Undone"), "{nodes:?}");
        assert_eq!(studio.map_history_rows().1[0].id, ids[1]);

        // Now the oldest move is the second Undo; the newest builds on it.
        let nodes = click(&ctx, &mut studio, &mut time, "Undo", 1);
        assert!(shown(&nodes, "needs 1 other entry"), "{nodes:?}");
        assert_eq!(
            studio.doc.entities[&entity].components["engine.transform"]["xy"],
            json!([50.0, 60.0]),
            "nothing undone before the confirm"
        );
        click(&ctx, &mut studio, &mut time, "Undo all 2", 0);
        assert_eq!(studio.history_prompt, None);
        assert_eq!(studio.doc.entities[&entity], before);
        assert_eq!(studio.map_history_rows().0.len(), 0);
    }

    /// A prompt confirmed after the history changed asks again with what the step now needs,
    /// changing nothing; one whose dependents have gone undoes the step alone.
    #[test]
    fn a_stale_prompt_asks_again_instead_of_undoing_more() {
        let mut studio = StudioState::new_with_sample();
        let entity = *studio.doc.entities.keys().next().unwrap();
        let mv = |studio: &mut StudioState, x: f64| {
            studio
                .set_entity_property(entity, "engine.transform", "xy", json!([x, 0.0]), None)
                .unwrap();
            studio.map_history_rows().0[0].id
        };
        let xy = |studio: &StudioState| {
            studio.doc.entities[&entity].components["engine.transform"]["xy"].clone()
        };
        let first = mv(&mut studio, 1.0);
        let second = mv(&mut studio, 2.0);
        studio.request_map_history_step(first, true);
        assert_eq!(studio.history_prompt.as_ref().unwrap().with.len(), 1);
        let third = mv(&mut studio, 3.0);
        studio.confirm_history_prompt();
        let again = studio.history_prompt.clone().expect("asked again");
        let with: Vec<u64> = again.with.iter().map(|e| e.id).collect();
        assert_eq!(with, [second, third]);
        assert_eq!(xy(&studio), json!([3.0, 0.0]), "nothing undone");

        // Ctrl+Z twice takes the dependents back: the prompt naming them is dropped when the
        // panel draws, and the step then goes alone.
        studio.undo().unwrap();
        studio.undo().unwrap();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let nodes = frame(&ctx, &mut studio, Vec::new(), &mut 0.0);
        assert_eq!(studio.history_prompt, None);
        assert!(
            nodes.iter().any(|(l, _)| l.contains("(studio)")),
            "{nodes:?}"
        );
        studio.request_map_history_step(first, true);
        assert_eq!(studio.history_prompt, None);
        assert_eq!(studio.map_history_rows().0.len(), 0);
    }
}

#[cfg(test)]
mod inspector_gesture_tests {
    use super::*;
    use engine_scene::command_bus::{SceneEdit, SceneTransaction};
    use serde_json::json;

    const NAME: (&str, &str) = ("sample.npc", "display_name");

    /// One frame of an Inspector showing the villager's name field, applying what it edits as
    /// the Inspector does, then settling gestures as Studio's frame does.
    fn frame(
        ctx: &egui::Context,
        studio: &mut StudioState,
        ui_state: &mut StudioUiInteraction,
        id: SceneEntityId,
        events: Vec<egui::Event>,
        time: &mut f64,
    ) {
        *time += 0.1;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(600.0, 200.0),
            )),
            time: Some(*time),
            events,
            ..Default::default()
        };
        let fields: &'static [FieldSpec] = studio.registry.get(NAME.0).unwrap().fields;
        let field = fields.iter().find(|f| f.name == NAME.1).unwrap();
        let current = name(studio, id);
        let mut out = ctx.run_ui(input, |ui| {
            let edited = render_field_widget(
                ui,
                id,
                NAME.0,
                field,
                &json!(current),
                ui_state,
                &mut || studio.start_gesture(),
            );
            if let Some((value, group)) = edited {
                let _ = studio.set_entity_property(id, NAME.0, NAME.1, value, group);
            }
            settle_gestures(ctx, studio, ui_state);
        });
        out.textures_delta.clear();
    }

    fn name(studio: &StudioState, id: SceneEntityId) -> String {
        studio
            .doc
            .get_effective_property(id, NAME.0, NAME.1, &studio.registry, &studio.prefabs)
            .unwrap()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default()
    }

    fn click(at: egui::Pos2) -> Vec<egui::Event> {
        let press = |pressed| egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        vec![egui::Event::PointerMoved(at), press(true), press(false)]
    }

    fn typed(text: &str) -> Vec<egui::Event> {
        vec![egui::Event::Text(text.into())]
    }

    /// An agent's change to the villager's name, as the shared session's pump records it.
    fn agent_renames(studio: &mut StudioState, id: SceneEntityId, to: &str) {
        agent_sets(studio, id, NAME, json!(to));
    }

    fn agent_sets(studio: &mut StudioState, id: SceneEntityId, at: (&str, &str), to: Value) {
        studio.undo.set_actor("stdio:agent-a");
        SceneTransaction {
            expected_revision: studio.undo.revision(),
            label: "Agent's edit",
            edits: &[SceneEdit::Set {
                entity: id,
                component: at.0.into(),
                field: at.1.into(),
                value: to,
            }],
        }
        .run(
            &mut studio.doc,
            &mut studio.undo,
            &studio.registry,
            &studio.prefabs,
            false,
        )
        .unwrap();
        studio.undo.set_actor(engine_scene::actor::STUDIO);
        let entry = studio.undo.entries().last().unwrap().id;
        let touched = studio.undo.touched_of(entry).unwrap();
        studio.undo.note_foreign("stdio:agent-a", &touched);
    }

    /// Typing in an Inspector field is one gesture while the field keeps focus: its keystrokes
    /// are one entry, and once an agent changes the field, the next keystroke is refused, the
    /// agent's value and entry stay, and a banner names the agent once. Leaving the field and
    /// typing again edits the agent's value.
    #[test]
    fn typing_over_a_field_an_agent_changed_meanwhile_is_refused() {
        let ctx = egui::Context::default();
        let mut studio = StudioState::new_with_sample();
        let id = studio
            .place_prefab_at("npc.villager", Vec2::new(-192.0, 64.0))
            .unwrap();
        let mut ui_state = StudioUiInteraction::default();
        let mut time = 0.0;
        let field_at = egui::pos2(300.0, 10.0);
        frame(&ctx, &mut studio, &mut ui_state, id, Vec::new(), &mut time);
        frame(
            &ctx,
            &mut studio,
            &mut ui_state,
            id,
            click(field_at),
            &mut time,
        );
        let before = studio.undo.undo_len();
        let original = name(&studio, id);
        for key in ["x", "w"] {
            frame(&ctx, &mut studio, &mut ui_state, id, typed(key), &mut time);
        }
        let mine = name(&studio, id);
        assert!(
            mine.len() == original.len() + 2 && mine != original,
            "{mine}"
        );
        assert_eq!(
            studio.undo.undo_len(),
            before + 1,
            "one entry for the typing"
        );

        agent_renames(&mut studio, id, "Agent's name");
        let agents = studio.undo.entries().last().unwrap().id;
        // A drag elsewhere while the field keeps focus does not end the typing's check.
        let drag = studio.start_gesture();
        studio
            .move_entity_to(id, Vec2::new(0.0, 64.0), Some(drag))
            .unwrap();
        studio.undo.end_gesture(drag);
        let entries = studio.undo.undo_len();
        frame(&ctx, &mut studio, &mut ui_state, id, typed("y"), &mut time);
        assert_eq!(name(&studio, id), "Agent's name", "the agent's value stays");
        assert_eq!(studio.undo.undo_len(), entries);
        assert!(studio.undo.entries().any(|e| e.id == agents));
        let banner = studio.last_error_banner.clone().unwrap_or_default();
        assert!(
            banner.starts_with("stdio:agent-a changed `/entities/")
                && banner.contains("Start again"),
            "{banner}"
        );
        // The rest of the typing is refused too, without a second banner.
        studio.last_error_banner = None;
        frame(&ctx, &mut studio, &mut ui_state, id, typed("q"), &mut time);
        assert_eq!(name(&studio, id), "Agent's name");
        assert_eq!(studio.last_error_banner, None);

        // Left and typed into again: a new gesture, over the agent's value.
        frame(
            &ctx,
            &mut studio,
            &mut ui_state,
            id,
            click(egui::pos2(300.0, 180.0)),
            &mut time,
        );
        assert_eq!(ui_state.focus_group, None);
        frame(
            &ctx,
            &mut studio,
            &mut ui_state,
            id,
            click(field_at),
            &mut time,
        );
        frame(&ctx, &mut studio, &mut ui_state, id, typed("z"), &mut time);
        let again = name(&studio, id);
        assert!(
            again.len() == "Agent's name".len() + 1 && again.contains('z'),
            "{again}"
        );
        assert_eq!(
            studio.undo.entries().last().unwrap().actor,
            Some(engine_scene::actor::STUDIO)
        );
    }

    /// Leaving a field ends only its typing: a drag still going stays checked.
    #[test]
    fn leaving_a_field_does_not_end_a_drag_in_progress() {
        let ctx = egui::Context::default();
        let mut studio = StudioState::new_with_sample();
        let id = studio
            .place_prefab_at("npc.villager", Vec2::new(-192.0, 64.0))
            .unwrap();
        let mut ui_state = StudioUiInteraction::default();
        let typing = studio.start_gesture();
        ui_state.focus_group = Some((Id::unique("a field no longer focused"), typing));
        let drag = studio.start_gesture();
        ui_state.active_pointer_group = Some(drag);
        studio
            .move_entity_to(id, Vec2::new(0.0, 64.0), Some(drag))
            .unwrap();
        agent_sets(
            &mut studio,
            id,
            ("engine.transform", "xy"),
            json!([320.0, 320.0]),
        );
        settle_gestures(&ctx, &mut studio, &mut ui_state);
        assert_eq!(ui_state.focus_group, None);
        let refused = studio
            .move_entity_to(id, Vec2::new(32.0, 64.0), Some(drag))
            .unwrap_err();
        assert!(
            matches!(
                refused,
                engine_scene::SceneSdkError::ChangedDuringGesture { .. }
            ),
            "{refused:?}"
        );
    }

    /// A field that is gone from the frame, with the component an agent removed say, is no longer
    /// typed in, though egui drops its focus only after that frame and asks for no other.
    #[test]
    fn typing_ends_in_the_first_frame_without_its_field() {
        let ctx = egui::Context::default();
        let mut studio = StudioState::new_with_sample();
        let id = studio
            .place_prefab_at("npc.villager", Vec2::new(-192.0, 64.0))
            .unwrap();
        let mut ui_state = StudioUiInteraction::default();
        let mut time = 0.0;
        for events in [
            Vec::new(),
            click(egui::pos2(300.0, 10.0)),
            typed("x"),
            // Still in the field, typing nothing.
            Vec::new(),
        ] {
            frame(&ctx, &mut studio, &mut ui_state, id, events, &mut time);
        }
        let (field, _) = ui_state.focus_group.expect("typing");
        assert!(studio.undo.has_live_gesture());

        let input = egui::RawInput {
            time: Some(time + 0.1),
            ..Default::default()
        };
        let mut still_focused = false;
        let mut out = ctx.run_ui(input, |_| {
            still_focused |= ctx.memory(|m| m.has_focus(field));
            settle_gestures(&ctx, &mut studio, &mut ui_state);
        });
        out.textures_delta.clear();
        assert!(still_focused, "egui reports the focus until the pass ends");
        assert_eq!(ui_state.focus_group, None);
        assert!(!studio.undo.has_live_gesture());
    }

    /// The Start Screen and the digest preview draw no map and no Inspector, so typing and drags
    /// end there. A gesture left live would refuse agents for as long as either is shown.
    #[test]
    fn a_frame_without_the_workspace_ends_typing_and_drags() {
        let none = egui::TextureId::default();
        for (digest, typing) in [(false, false), (false, true), (true, false), (true, true)] {
            let case = format!("digest {digest}, typing {typing}");
            let ctx = egui::Context::default();
            crate::theme::install_studio_fonts(&ctx);
            let mut studio = StudioState::new_with_sample();
            if digest {
                studio.apply_digest_banner_preview_showcase();
                assert!(studio.digest_banner_preview, "{case}");
            } else {
                studio.open_modal(StudioModal::StartScreen);
            }
            let mut ui_state = StudioUiInteraction::new();
            let gesture = studio.start_gesture();
            if typing {
                ui_state.focus_group = Some((Id::unique("an Inspector field"), gesture));
            } else {
                ui_state.active_pointer_group = Some(gesture);
            }
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1600.0, 900.0),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                draw_studio_ui(ui, &mut studio, &mut ui_state, none, none, 0.0);
            });
            out.textures_delta.clear();
            assert!(!studio.undo.has_live_gesture(), "{case}");
            assert_eq!(ui_state.focus_group, None, "{case}");
            assert_eq!(ui_state.active_pointer_group, None, "{case}");
        }
    }
}
