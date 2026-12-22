//! Interactive 3D viewport gizmos (`Translate` / `Rotate` / `Scale`, `Local` / `World` frame,
//! ray-box picking, coalesced shared-command-bus gestures, and `Escape` mid-drag cancel)
//! for **Patina Studio** (`E4`, `#5451`).
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use egui::accesskit::Role;
use egui::{
    Align2, Color32, CornerRadius, FontId, Key, PointerButton, Pos2, Rect, Response, Shape, Stroke,
    StrokeKind, Ui, WidgetInfo, vec2,
};
use engine_scene::SceneEntityId;
use engine_scene::command_bus::SceneEdit;
use engine_scene::document::Space;
use engine_scene::viewport::geometry3d::{DisplayedView3d, EditorPose3d, PickBox3d, View3d};
use engine_scene::viewport::gizmo3d::{
    GizmoAxis3d, GizmoDrag3d, GizmoHandle3d, GizmoMode3d, GizmoPlane3d, GizmoReadout3d,
    GizmoSnap3d, GizmoVisual3d, ResolvedObject3d, TransformTarget3d, document_space,
    project_gizmo3d_filtered, reference_ground_m, resolve_entity_transform_3d, resolved_objects_3d,
    writable_handles_for_targets,
};
use engine_scene::viewport::studio::GizmoSpace;
use engine_scene::viewport::{Camera3dPatch, ViewportOp};
use glam::{DQuat, DVec2, DVec3, Vec2};

pub use crate::state::CameraRig3d;
use crate::state::{
    CAMERA_3D_CLOSER, CAMERA_3D_FARTHER, SNAP_TRANSLATE_3D_M, SimpleTab, StudioState, StudioTool,
    UiMode,
};
use crate::theme::palette_for;
use crate::ui::StudioUiInteraction;
use engine_scene::scene3d::{CAMERA, LIGHT};

/// Default translation snap increment in metres when Snap is active (`0.25 m`).
pub const DEFAULT_SNAP_TRANSLATE_M: f64 = SNAP_TRANSLATE_3D_M;
/// Default rotation snap increment in degrees when Snap is active (`15°`).
pub const DEFAULT_SNAP_ROTATE_DEG: f64 = 15.0;
/// Default scale factor snap increment when Snap is active (`0.1`).
pub const DEFAULT_SNAP_SCALE_STEP: f64 = 0.1;

const COLOR_AXIS_X: Color32 = Color32::from_rgb(240, 100, 84);
const COLOR_AXIS_Y: Color32 = Color32::from_rgb(92, 199, 119);
const COLOR_AXIS_Z: Color32 = Color32::from_rgb(88, 166, 242);
const COLOR_GIZMO_ACTIVE: Color32 = Color32::from_rgb(255, 225, 125);

/// Builds a `View3d` from `rig` for an `egui::Rect` in UI points.
pub fn rig_view3d(rig: &CameraRig3d, rect: Rect) -> View3d {
    rig.view3d_bounds(
        f64::from(rect.min.x),
        f64::from(rect.min.y),
        f64::from(rect.width()),
        f64::from(rect.height()),
    )
}

/// Pans `rig` inside `rect` by `(delta_right_pts, delta_down_pts)`.
pub fn rig_pan_points(
    rig: &mut CameraRig3d,
    rect: Rect,
    delta_right_pts: f64,
    delta_down_pts: f64,
) {
    rig.pan_bounds(
        (
            f64::from(rect.min.x),
            f64::from(rect.min.y),
            f64::from(rect.width()),
            f64::from(rect.height()),
        ),
        delta_right_pts,
        delta_down_pts,
    );
}

/// Active in-progress 3D gizmo drag gesture on the shared `UndoStack`.
#[derive(Debug, Clone)]
pub struct ActiveGizmoGesture3d {
    /// Frozen drag-start math state (`GizmoDrag3d`).
    pub drag: GizmoDrag3d,
    /// Shared `UndoStack` gesture ID (`studio.start_gesture()`).
    pub gesture_id: u64,
    /// `studio.undo.origin()` when this drag began, guarding against map switches or discards.
    pub origin: u64,
    /// Ordered `UndoStack` entry IDs created by this drag (reverted newest-first by `Escape`
    /// even if a non-overlapping foreign edit created an intervening history entry mid-drag).
    pub undo_entry_ids: Vec<u64>,
    /// Latest live readout emitted during this drag.
    pub readout: Option<GizmoReadout3d>,
}

/// Transient UI interaction state for Studio's 3D viewport gizmos.
#[derive(Debug, Default, Clone)]
pub struct GizmoUiState3d {
    /// Active drag while primary mouse button is held on a 3D gizmo handle.
    pub active_drag: Option<ActiveGizmoGesture3d>,
    /// Handle hovered under the pointer on the latest frame.
    pub hovered_handle: Option<GizmoHandle3d>,
    /// Most recent live drag readout (shown in status HUD while dragging).
    pub last_readout: Option<GizmoReadout3d>,
    /// Active continuous 3D camera orbit/pan gesture token so drag frames coalesce into one
    /// `viewport.undo` entry.
    camera_drag_gesture: Option<u64>,
    /// Recent 3D wheel dolly `(gesture_id, last_event_time_s)` so consecutive scroll ticks within
    /// `0.35 s` coalesce into one `viewport.undo` entry (`#5486` Item 7).
    wheel_dolly_gesture: Option<(u64, f64)>,
    next_camera_gesture: u64,
}

#[allow(clippy::cast_possible_truncation)]
fn to_pos2(p: DVec2) -> Pos2 {
    // Projected viewport coordinates lie inside finite screen UI bounds (`f32` range).
    Pos2::new(p.x as f32, p.y as f32)
}

fn to_dvec2(p: Pos2) -> DVec2 {
    DVec2::new(f64::from(p.x), f64::from(p.y))
}

const fn axis_color(axis: GizmoAxis3d) -> Color32 {
    match axis {
        GizmoAxis3d::X => COLOR_AXIS_X,
        GizmoAxis3d::Y => COLOR_AXIS_Y,
        GizmoAxis3d::Z => COLOR_AXIS_Z,
    }
}

const fn plane_color(plane: GizmoPlane3d) -> Color32 {
    match plane {
        GizmoPlane3d::XY => COLOR_AXIS_Z,
        GizmoPlane3d::XZ => COLOR_AXIS_Y,
        GizmoPlane3d::YZ => COLOR_AXIS_X,
    }
}

/// Maps `StudioTool` to a 3D gizmo mode when one applies (`Move` -> `Translate`,
/// `Rotate` -> `Rotate`, `Scale` -> `Scale`).
pub const fn tool_gizmo_mode_3d(tool: StudioTool) -> Option<GizmoMode3d> {
    match tool {
        StudioTool::Move => Some(GizmoMode3d::Translate),
        StudioTool::Rotate => Some(GizmoMode3d::Rotate),
        StudioTool::Scale => Some(GizmoMode3d::Scale),
        StudioTool::Select | StudioTool::Brush | StudioTool::Eraser | StudioTool::Fill => None,
    }
}

const fn mode_command_label(mode: GizmoMode3d) -> &'static str {
    match mode {
        GizmoMode3d::Translate => "Translate 3D",
        GizmoMode3d::Rotate => "Rotate 3D",
        GizmoMode3d::Scale => "Scale 3D",
    }
}

/// Resolves all currently selected entities into `TransformTarget3d` records in ascending ID order.
pub fn selected_targets_3d(studio: &StudioState) -> Vec<TransformTarget3d> {
    studio
        .selected_entities()
        .into_iter()
        .filter_map(|id| {
            resolve_entity_transform_3d(
                &studio.doc,
                &studio.registry,
                &studio.prefabs,
                document_space(&studio.doc),
                id,
            )
        })
        .collect()
}

/// Projects the active 3D gizmo for `studio`'s current selection inside `rect`.
pub fn current_gizmo_visual_3d(studio: &StudioState, rect: Rect) -> Option<GizmoVisual3d> {
    if studio.pie.is_some() {
        return None;
    }
    let mode = tool_gizmo_mode_3d(studio.active_tool)?;
    let primary = studio.selected_entity?;
    let targets = selected_targets_3d(studio);
    if targets.is_empty() {
        return None;
    }
    let primary_target = targets
        .iter()
        .find(|t| t.entity == primary)
        .unwrap_or(&targets[0]);
    let pivot_m = if targets.len() == 1 {
        primary_target.position_m
    } else {
        let sum = targets
            .iter()
            .fold(DVec3::ZERO, |acc, t| acc + t.position_m);
        let count = f64::from(u32::try_from(targets.len()).unwrap_or(u32::MAX));
        sum / count
    };
    let (axes_mask, allow_center) = writable_handles_for_targets(mode, &targets);
    let view = rig_view3d(studio.rig_3d(), rect);
    project_gizmo3d_filtered(
        &view,
        mode,
        studio.gizmo_space,
        pivot_m,
        primary_target.rotation_xyzw,
        72.0,
        axes_mask,
        allow_center,
    )
    .ok()
    .flatten()
}

/// Begins a 3D gizmo drag at `press_pts` if `press_pts` hits a handle of the active 3D gizmo.
/// Returns `true` when a gizmo drag started.
pub fn try_begin_gizmo_drag_3d(
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    rect: Rect,
    press_pts: DVec2,
) -> bool {
    if studio.pie.is_some() {
        return false;
    }
    let Some(mode) = tool_gizmo_mode_3d(studio.active_tool) else {
        return false;
    };
    let Some(primary) = studio.selected_entity else {
        return false;
    };
    let Some(visual) = current_gizmo_visual_3d(studio, rect) else {
        return false;
    };
    let Some(handle) = visual.hit_test(press_pts, 8.0) else {
        return false;
    };
    let targets = selected_targets_3d(studio);
    let view = rig_view3d(studio.rig_3d(), rect);
    match GizmoDrag3d::begin(
        &view,
        mode,
        handle,
        studio.gizmo_space,
        primary,
        targets,
        press_pts,
    ) {
        Ok(Some(drag)) => {
            let gesture_id = studio.start_gesture();
            let origin = studio.undo.origin();
            ui_state.active_pointer_group = Some(gesture_id);
            ui_state.gizmo3d.hovered_handle = Some(handle);
            ui_state.gizmo3d.active_drag = Some(ActiveGizmoGesture3d {
                drag,
                gesture_id,
                origin,
                undo_entry_ids: Vec::new(),
                readout: None,
            });
            true
        }
        Ok(None) => false,
        Err(err) => {
            studio.last_error_banner = Some(err.to_string());
            false
        }
    }
}

/// Evaluates and applies one frame of an active 3D gizmo drag through `SceneEdit::execute_all`
/// on `studio.undo`, coalescing all drag frames into a single undo entry.
pub fn update_gizmo_drag_3d(
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    rect: Rect,
    pointer_pts: DVec2,
    snap_active: bool,
) {
    let Some(mut active) = ui_state.gizmo3d.active_drag.take() else {
        return;
    };
    if studio.undo.origin() != active.origin {
        end_active_gesture(studio, ui_state, active.gesture_id);
        ui_state.gizmo3d.last_readout = None;
        return;
    }
    let view = rig_view3d(studio.rig_3d(), rect);
    let snap = if snap_active {
        GizmoSnap3d {
            translate_step_m: Some(DEFAULT_SNAP_TRANSLATE_M),
            rotate_step_deg: Some(DEFAULT_SNAP_ROTATE_DEG),
            scale_step: Some(DEFAULT_SNAP_SCALE_STEP),
        }
    } else {
        GizmoSnap3d::default()
    };

    let plan = match active.drag.evaluate(&view, pointer_pts, snap) {
        Ok(Some(plan)) => plan,
        Ok(None) => {
            ui_state.gizmo3d.active_drag = Some(active);
            return;
        }
        Err(err) => {
            studio.last_error_banner = Some(err.to_string());
            end_active_gesture(studio, ui_state, active.gesture_id);
            return;
        }
    };

    active.readout = Some(plan.readout.clone());
    ui_state.gizmo3d.last_readout = Some(plan.readout);

    if !plan.edits.is_empty() {
        let label = mode_command_label(active.drag.mode);
        if let Err(err) = studio.guard_map_edit(label).and_then(|()| {
            SceneEdit::execute_all(
                &plan.edits,
                label,
                &mut studio.undo,
                &mut studio.doc,
                &studio.registry,
                &studio.prefabs,
                Some(active.gesture_id),
            )
            .map(|_| ())
        }) {
            studio.last_error_banner = Some(err.to_string());
            end_active_gesture(studio, ui_state, active.gesture_id);
            return;
        }
        if let Some(id) = studio.undo.next_undo_id()
            && active.undo_entry_ids.last().copied() != Some(id)
        {
            active.undo_entry_ids.push(id);
        }
        studio.refresh_validation();
    }

    ui_state.gizmo3d.active_drag = Some(active);
}

/// Finishes an active 3D gizmo drag cleanly on pointer release.
pub fn finish_gizmo_drag_3d(studio: &mut StudioState, ui_state: &mut StudioUiInteraction) {
    if let Some(active) = ui_state.gizmo3d.active_drag.take() {
        end_active_gesture(studio, ui_state, active.gesture_id);
    }
    ui_state.gizmo3d.last_readout = None;
}

/// Cancels an active 3D gizmo drag on `Escape`, reverting ONLY this gesture's recorded
/// `UndoStack` entries (`cancel_gesture_entry`, newest first) without pushing the cancelled drag
/// onto `Redo` and leaving unrelated entries intact. Returns `true` if an active 3D gizmo drag
/// was cancelled.
pub fn cancel_gizmo_drag_3d(studio: &mut StudioState, ui_state: &mut StudioUiInteraction) -> bool {
    let Some(active) = ui_state.gizmo3d.active_drag.take() else {
        return false;
    };
    end_active_gesture(studio, ui_state, active.gesture_id);
    ui_state.gizmo3d.last_readout = None;
    if studio.undo.origin() == active.origin && !active.undo_entry_ids.is_empty() {
        match studio.undo.cancel_gesture_entries(
            &active.undo_entry_ids,
            &mut studio.doc,
            &studio.registry,
            &studio.prefabs,
        ) {
            Ok(true) => studio.refresh_validation(),
            Ok(false) => {}
            Err(err) => {
                studio.last_error_banner = Some(err.to_string());
            }
        }
    }
    true
}

fn end_active_gesture(
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    gesture_id: u64,
) {
    if let Some(g) = ui_state.active_pointer_group.take() {
        studio.undo.end_gesture(g);
    }
    studio.undo.end_gesture(gesture_id);
}

/// Ray-picks the nearest 3D entity box under `screen_pts` inside `rect`.
pub fn pick_entity_3d_at(
    studio: &StudioState,
    rect: Rect,
    screen_pts: DVec2,
) -> Option<SceneEntityId> {
    let view = rig_view3d(studio.rig_3d(), rect);
    let displayed = view.displayed().ok()?;
    let ray = displayed.screen_to_ray(screen_pts).ok()??;
    let mut boxes = Vec::with_capacity(studio.doc.entities.len());
    for &id in studio.doc.entities.keys() {
        let Some(t) = resolve_entity_transform_3d(
            &studio.doc,
            &studio.registry,
            &studio.prefabs,
            document_space(&studio.doc),
            id,
        ) else {
            continue;
        };
        boxes.push(PickBox3d {
            entity: id,
            position_m: t.position_m,
            rotation_xyzw: t.rotation_xyzw,
            scale: DVec3::new(
                t.scale.x.abs().clamp(0.05, 10_000.0),
                t.scale.y.abs().clamp(0.05, 10_000.0),
                t.scale.z.abs().clamp(0.05, 10_000.0),
            ),
            local_min: DVec3::splat(-0.5),
            local_max: DVec3::splat(0.5),
        });
    }
    ray.pick_with_report(&boxes).hit.map(|h| h.entity)
}

/// Projects `pointer_pts` inside `rect` onto the 2D `z = 0` XY plane in 3D view when the active
/// document is `Space::TwoD` (where `engine.transform.xy` entities live), returning `None` on
/// `Space::ThreeD`, outside `rect`, or when the ray misses `[-10_000, 10_000]`.
pub fn project_pointer_to_2d_plane_in_3d_view(
    studio: &StudioState,
    rect: Rect,
    pointer_pts: Pos2,
) -> Option<Vec2> {
    if document_space(&studio.doc) != Space::TwoD || !rect.contains(pointer_pts) {
        return None;
    }
    let view = rig_view3d(studio.rig_3d(), rect);
    let displayed = view.displayed().ok()?;
    let ray = displayed.screen_to_ray(to_dvec2(pointer_pts)).ok()??;
    let hit = ray.plane_hit(DVec3::ZERO, DVec3::Z).ok()??;
    if !hit.is_finite()
        || !(-10_000.0..=10_000.0).contains(&hit.x)
        || !(-10_000.0..=10_000.0).contains(&hit.y)
    {
        return None;
    }
    // `hit.x` and `hit.y` are finite and bounded to `[-10_000.0, 10_000.0]`.
    #[allow(clippy::cast_possible_truncation)]
    let out = Vec2::new(hit.x as f32, hit.y as f32);
    out.is_finite().then_some(out)
}

/// The point of the ground (`y` 0) of a 3D map under `pointer_pts`, as X and Z: where a dropped
/// prefab goes. `None` outside `rect`, or when the pointer is not over the ground within
/// ±10,000 m.
pub fn ground_under_pointer(
    studio: &StudioState,
    rect: Rect,
    pointer_pts: Pos2,
) -> Option<[f64; 2]> {
    if document_space(&studio.doc) != Space::ThreeD || !rect.contains(pointer_pts) {
        return None;
    }
    let view = rig_view3d(studio.rig_3d(), rect);
    let ray = view
        .displayed()
        .ok()?
        .screen_to_ray(to_dvec2(pointer_pts))
        .ok()??;
    let hit = ray.plane_hit(DVec3::ZERO, DVec3::Y).ok()??;
    let near = |v: f64| (-10_000.0..=10_000.0).contains(&v);
    (near(hit.x) && near(hit.z)).then_some([hit.x, hit.z])
}

/// Frames the currently selected 3D entity (or all entities / origin if none selected) through
/// the shared undoable `viewport.set_camera_3d` command bus.
pub fn frame_selection_3d(studio: &mut StudioState) {
    studio.frame_selection_3d();
}

/// Draws the interactive 3D viewport stage, ground grid, entity 3D boxes, active 3D gizmo,
/// camera navigation, and live coordinate/angle/scale readout HUD.
pub fn draw_viewport_stage_3d(
    ui: &mut Ui,
    ctx: &egui::Context,
    rect: Rect,
    response: &Response,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
) {
    ui_state.visible_panels.push("viewport_3d");
    let ppp = ctx.pixels_per_point().max(0.5);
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
    let p = palette_for(studio.theme);
    let painter = ui.painter().with_clip_rect(rect);
    if let Some(tex_id) = ui_state.renderer3d_tex_id {
        painter.image(
            tex_id,
            rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        painter.rect_filled(rect, CornerRadius::ZERO, p.bg_canvas);
    }

    response.widget_info(|| {
        WidgetInfo::labeled(
            Role::Canvas,
            true,
            format!(
                "3D viewport ({}) — tool {} ({})",
                studio.doc.name,
                studio.active_tool.label(),
                match studio.gizmo_space {
                    GizmoSpace::Local => "Local",
                    GizmoSpace::World => "World",
                }
            ),
        )
    });

    let modal_free = studio.modal.is_none() && !studio.command_palette_open;
    let space_held = ctx.input(|i| i.key_down(Key::Space));
    let alt_held = ctx.input(|i| i.modifiers.alt);
    let shift_held = ctx.input(|i| i.modifiers.shift);
    let cmd_held = ctx.input(|i| i.modifiers.command);

    // 1. Camera wheel dolly, orbit (Secondary or Alt+Primary), and pan (Middle or Space+Primary),
    //    all routed through `ViewportOp::SetCamera3d` on the shared undoable viewport bus.
    if modal_free && ui_state.gizmo3d.active_drag.is_none() && response.hovered() {
        let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.5 {
            let now_s = ctx.input(|i| i.time);
            let gesture = match ui_state.gizmo3d.wheel_dolly_gesture {
                Some((g, last_s)) if now_s >= last_s && (now_s - last_s) <= 0.35 => g,
                _ => {
                    ui_state.gizmo3d.next_camera_gesture =
                        ui_state.gizmo3d.next_camera_gesture.saturating_add(1);
                    ui_state.gizmo3d.next_camera_gesture
                }
            };
            ui_state.gizmo3d.wheel_dolly_gesture = Some((gesture, now_s));
            let factor = if scroll_y > 0.0 {
                CAMERA_3D_CLOSER
            } else {
                CAMERA_3D_FARTHER
            };
            let mut next_rig = *studio.rig_3d();
            next_rig.dolly(factor);
            let _ = studio.apply_viewport_with_gesture(
                &[ViewportOp::SetCamera3d {
                    camera: Camera3dPatch {
                        distance_m: Some(next_rig.distance_m),
                        ..Default::default()
                    },
                }],
                studio.view_revision(),
                false,
                Some(gesture),
            );
        }
    }

    let is_panning = modal_free
        && ui_state.gizmo3d.active_drag.is_none()
        && (response.dragged_by(PointerButton::Middle)
            || (space_held && response.dragged_by(PointerButton::Primary)));
    let is_orbiting = modal_free
        && ui_state.gizmo3d.active_drag.is_none()
        && !is_panning
        && (response.dragged_by(PointerButton::Secondary)
            || (alt_held && response.dragged_by(PointerButton::Primary)));

    if response.drag_started() {
        ui_state.gizmo3d.camera_drag_gesture = None;
    }
    if is_panning || is_orbiting {
        ui_state.gizmo3d.wheel_dolly_gesture = None;
        let gesture = *ui_state.gizmo3d.camera_drag_gesture.get_or_insert_with(|| {
            ui_state.gizmo3d.next_camera_gesture =
                ui_state.gizmo3d.next_camera_gesture.saturating_add(1);
            ui_state.gizmo3d.next_camera_gesture
        });
        let d = response.drag_delta();
        let mut next_rig = *studio.rig_3d();
        let patch = if is_panning {
            rig_pan_points(&mut next_rig, rect, f64::from(d.x), f64::from(d.y));
            Camera3dPatch {
                focus_m: Some(next_rig.focus_m),
                ..Default::default()
            }
        } else {
            next_rig.orbit(-f64::from(d.x) * 0.0075, -f64::from(d.y) * 0.0075);
            Camera3dPatch {
                yaw_rad: Some(next_rig.yaw_rad),
                pitch_rad: Some(next_rig.pitch_rad),
                ..Default::default()
            }
        };
        let _ = studio.apply_viewport_with_gesture(
            &[ViewportOp::SetCamera3d { camera: patch }],
            studio.view_revision(),
            false,
            Some(gesture),
        );
    } else {
        ui_state.gizmo3d.camera_drag_gesture = None;
    }

    // 2. Pointer hover, gizmo drag start/update, and 3D ray-box selection
    if modal_free && !is_panning && !is_orbiting {
        if let Some(active) = &ui_state.gizmo3d.active_drag {
            ui_state.gizmo3d.hovered_handle = Some(active.drag.handle);
            if response.dragged_by(PointerButton::Primary)
                && let Some(pos) = ctx.input(|i| i.pointer.interact_pos())
            {
                let snap_active = studio.snap_to_grid != shift_held;
                update_gizmo_drag_3d(studio, ui_state, rect, to_dvec2(pos), snap_active);
            }
        } else {
            ui_state.gizmo3d.hovered_handle = response
                .hover_pos()
                .and_then(|hp| current_gizmo_visual_3d(studio, rect)?.hit_test(to_dvec2(hp), 8.0));

            if response.drag_started_by(PointerButton::Primary) {
                let press = ctx
                    .input(|i| {
                        i.pointer
                            .press_origin()
                            .or_else(|| i.pointer.interact_pos())
                    })
                    .unwrap_or_else(|| rect.center());
                if !try_begin_gizmo_drag_3d(studio, ui_state, rect, to_dvec2(press)) {
                    let hit = pick_entity_3d_at(studio, rect, to_dvec2(press));
                    studio.select_entity(hit, cmd_held);
                    if studio.selected_entity.is_some() && studio.ui_mode == UiMode::Simple {
                        studio.simple_tab = SimpleTab::Inspector;
                    }
                } else if let Some(now) = ctx.input(|i| i.pointer.interact_pos()) {
                    let snap_active = studio.snap_to_grid != shift_held;
                    update_gizmo_drag_3d(studio, ui_state, rect, to_dvec2(now), snap_active);
                }
            } else if response.clicked_by(PointerButton::Primary)
                && let Some(click_pos) = response.interact_pointer_pos()
            {
                let hit_gizmo = current_gizmo_visual_3d(studio, rect)
                    .and_then(|v| v.hit_test(to_dvec2(click_pos), 8.0))
                    .is_some();
                if !hit_gizmo {
                    let hit = pick_entity_3d_at(studio, rect, to_dvec2(click_pos));
                    studio.select_entity(hit, cmd_held);
                    if studio.selected_entity.is_some() && studio.ui_mode == UiMode::Simple {
                        studio.simple_tab = SimpleTab::Inspector;
                    }
                }
            }
        }
    }

    let view = rig_view3d(studio.rig_3d(), rect);
    let Ok(displayed) = view.displayed() else {
        return;
    };

    let show_wireframe =
        studio.renderer_3d().wireframe_overlay || ui_state.renderer3d_tex_id.is_none();

    let objects = resolved_objects_3d(&studio.doc, &studio.registry, &studio.prefabs);
    let ground_m = reference_ground_m(document_space(&studio.doc), &objects);

    // 3. Ground XZ 1 m grid + world X / Z axes
    if studio.camera().show_grid && show_wireframe {
        draw_ground_grid_3d(
            &painter,
            &displayed,
            ground_m,
            p.border_subtle,
            p.border_default,
        );
    }

    // 4. Scene entity 3D oriented boxes + selection highlights
    draw_scene_entities_3d(
        &painter,
        &displayed,
        studio,
        &objects,
        ground_m,
        show_wireframe,
    );

    // 5. Active 3D gizmo overlay (Translate / Rotate / Scale)
    if let Some(visual) = current_gizmo_visual_3d(studio, rect) {
        let active_handle = ui_state
            .gizmo3d
            .active_drag
            .as_ref()
            .map(|d| d.drag.handle)
            .or(ui_state.gizmo3d.hovered_handle);
        draw_gizmo_visual_3d(&painter, &visual, active_handle);
    }

    // 6. Top-right mini XYZ orientation triad + bottom-left live 3D readout HUD
    draw_mini_triad_3d(&painter, rect, studio.rig_3d().pose(), studio);
    draw_gizmo_hud_3d(&painter, rect, studio, ui_state);

    if response.has_focus() {
        painter.rect_stroke(
            rect.shrink(1.0),
            CornerRadius::ZERO,
            Stroke::new(2.0, p.focus),
            StrokeKind::Inside,
        );
    }
}

pub(crate) fn draw_segment_3d(
    painter: &egui::Painter,
    displayed: &DisplayedView3d,
    a_m: DVec3,
    b_m: DVec3,
    stroke: Stroke,
) {
    if let (Ok(Some(sa)), Ok(Some(sb))) = (
        displayed.world_to_screen(a_m),
        displayed.world_to_screen(b_m),
    ) {
        painter.line_segment([to_pos2(sa), to_pos2(sb)], stroke);
    }
}

fn draw_ground_grid_3d(
    painter: &egui::Painter,
    displayed: &DisplayedView3d,
    ground_m: f64,
    minor_col: Color32,
    major_col: Color32,
) {
    const EXTENT: i32 = 10;
    for i in -EXTENT..=EXTENT {
        let c = f64::from(i);
        let stroke_x = if i == 0 {
            Stroke::new(1.6, COLOR_AXIS_X.gamma_multiply(0.75))
        } else if i % 5 == 0 {
            Stroke::new(1.15, major_col)
        } else {
            Stroke::new(0.85, minor_col)
        };
        let stroke_z = if i == 0 {
            Stroke::new(1.6, COLOR_AXIS_Z.gamma_multiply(0.75))
        } else if i % 5 == 0 {
            Stroke::new(1.15, major_col)
        } else {
            Stroke::new(0.85, minor_col)
        };
        // Line parallel to X at z = c
        for step in -EXTENT..EXTENT {
            let x0 = f64::from(step);
            let x1 = f64::from(step + 1);
            draw_segment_3d(
                painter,
                displayed,
                DVec3::new(x0, ground_m, c),
                DVec3::new(x1, ground_m, c),
                stroke_x,
            );
            draw_segment_3d(
                painter,
                displayed,
                DVec3::new(c, ground_m, x0),
                DVec3::new(c, ground_m, x1),
                stroke_z,
            );
        }
    }
}

fn draw_scene_entities_3d(
    painter: &egui::Painter,
    displayed: &DisplayedView3d,
    studio: &StudioState,
    objects: &[ResolvedObject3d],
    ground_m: f64,
    show_unselected_wireframe: bool,
) {
    let p = palette_for(studio.theme);
    const CORNERS: [[f64; 3]; 8] = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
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

    for (components, t) in objects {
        let id = t.entity;
        let is_primary = studio.selected_entity == Some(id);
        let is_secondary = studio.secondary_selection.contains(&id);
        // A camera and a light draw as the same box as anything else, so each is named, also when
        // a prefab holds the component and when the outlines are off.
        let marker = [CAMERA, LIGHT]
            .iter()
            .any(|id| components.contains_key(*id));
        let outlined = show_unselected_wireframe || is_primary || is_secondary;
        if !outlined && !marker {
            continue;
        }
        let rot = DQuat::from_array(t.rotation_xyzw).normalize();
        let half_ext = DVec3::new(
            t.scale.x.abs().clamp(0.15, 500.0),
            t.scale.y.abs().clamp(0.15, 500.0),
            t.scale.z.abs().clamp(0.15, 500.0),
        );
        let world_corners: [DVec3; 8] =
            CORNERS.map(|c| t.position_m + rot * (DVec3::from_array(c) * half_ext));

        let stroke = if is_primary {
            Stroke::new(2.2, p.accent)
        } else if is_secondary {
            Stroke::new(1.7, p.accent_text)
        } else {
            Stroke::new(1.25, p.border_control)
        };

        // Drop line to the ground, so the height is legible at once.
        if outlined && (t.position_m.y - ground_m).abs() > 1e-3 {
            draw_segment_3d(
                painter,
                displayed,
                t.position_m,
                DVec3::new(t.position_m.x, ground_m, t.position_m.z),
                Stroke::new(1.0, p.border_default),
            );
        }

        for (a, b) in EDGES.into_iter().filter(|_| outlined) {
            draw_segment_3d(
                painter,
                displayed,
                world_corners[a],
                world_corners[b],
                stroke,
            );
        }

        if outlined && let Ok(Some(center_sc)) = displayed.world_to_screen(t.position_m) {
            painter.circle_filled(
                to_pos2(center_sc),
                if is_primary { 4.2 } else { 2.8 },
                stroke.color,
            );
        }

        if is_primary || marker {
            let top_world = t.position_m + DVec3::Y * (half_ext.y * 0.5 + 0.35);
            if let Ok(Some(top_sc)) = displayed.world_to_screen(top_world) {
                // Its own, or the one its prefab gives.
                let name = components
                    .get("engine.name")
                    .and_then(|name| name["value"].as_str())
                    .filter(|name| !name.is_empty());
                let prefab = studio
                    .doc
                    .entities
                    .get(&id)
                    .and_then(|rec| rec.prefab.as_deref());
                let label = name.or(prefab).map_or_else(
                    || format!("Entity #{}", id.0),
                    |name| format!("{name} · #{}", id.0),
                );
                if !is_primary {
                    painter.text(
                        to_pos2(top_sc) - vec2(0.0, 12.0),
                        egui::Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(12.0),
                        p.text_secondary,
                    );
                    continue;
                }
                let galley =
                    painter.layout_no_wrap(label, FontId::proportional(12.0), p.text_on_accent);
                let pill = Rect::from_center_size(
                    to_pos2(top_sc) - vec2(0.0, 12.0),
                    vec2((galley.size().x + 16.0).max(64.0), 21.0),
                );
                painter.rect_filled(pill, CornerRadius::same(10), p.accent);
                painter.galley(
                    pill.center() - galley.size() * 0.5,
                    galley,
                    p.text_on_accent,
                );
            }
        }
    }
}

fn draw_gizmo_visual_3d(
    painter: &egui::Painter,
    visual: &GizmoVisual3d,
    active_handle: Option<GizmoHandle3d>,
) {
    // 1. Plane quads (Translate mode)
    for plane in &visual.planes {
        let is_hot = active_handle == Some(GizmoHandle3d::Plane(plane.plane));
        let base = plane_color(plane.plane);
        let fill = if is_hot {
            COLOR_GIZMO_ACTIVE.gamma_multiply(0.45)
        } else {
            base.gamma_multiply(0.24)
        };
        let stroke = Stroke::new(
            if is_hot { 2.2 } else { 1.4 },
            if is_hot { COLOR_GIZMO_ACTIVE } else { base },
        );
        let pts: Vec<Pos2> = plane.corners_screen.iter().copied().map(to_pos2).collect();
        painter.add(Shape::convex_polygon(pts.clone(), fill, Stroke::NONE));
        painter.add(Shape::closed_line(pts, stroke));
    }

    // 2. Rotation rings (Rotate mode)
    for ring in &visual.rings {
        let is_hot = active_handle == Some(GizmoHandle3d::Axis(ring.axis));
        let color = if is_hot {
            COLOR_GIZMO_ACTIVE
        } else {
            axis_color(ring.axis)
        };
        let stroke = Stroke::new(if is_hot { 3.2 } else { 2.3 }, color);
        for &(a, b) in &ring.segments_screen {
            painter.line_segment([to_pos2(a), to_pos2(b)], stroke);
        }
    }

    // 3. Axis shafts & tips (Translate arrows / Scale cubes)
    for ax in &visual.axes {
        let is_hot = active_handle == Some(GizmoHandle3d::Axis(ax.axis));
        let color = if is_hot {
            COLOR_GIZMO_ACTIVE
        } else {
            axis_color(ax.axis)
        };
        let start = to_pos2(ax.origin_screen);
        let tip = to_pos2(ax.tip_screen);
        painter.line_segment(
            [start, tip],
            Stroke::new(if is_hot { 3.4 } else { 2.5 }, color),
        );
        let dir = (tip - start).normalized();
        let perp = vec2(-dir.y, dir.x);
        if visual.mode == GizmoMode3d::Scale {
            let box_rect = Rect::from_center_size(tip, vec2(9.5, 9.5));
            painter.rect_filled(box_rect, CornerRadius::same(2), color);
        } else if dir.length_sq() > 0.25 {
            let head = vec![
                tip + dir * 3.0,
                tip - dir * 10.5 + perp * 4.8,
                tip - dir * 10.5 - perp * 4.8,
            ];
            painter.add(Shape::convex_polygon(head, color, Stroke::NONE));
        }
        let badge_pos = tip + dir * 13.0;
        painter.text(
            badge_pos,
            Align2::CENTER_CENTER,
            ax.axis.label(),
            FontId::proportional(11.5),
            color,
        );
    }

    // 4. Center handle (free camera-plane move / uniform scale)
    let center = to_pos2(visual.origin_screen);
    let center_hot = active_handle == Some(GizmoHandle3d::Center);
    let center_col = if center_hot {
        COLOR_GIZMO_ACTIVE
    } else {
        Color32::from_rgb(236, 239, 239)
    };
    if visual.mode == GizmoMode3d::Scale && visual.center_radius_pts > 0.0 {
        let r = Rect::from_center_size(center, vec2(11.0, 11.0));
        painter.rect_filled(r, CornerRadius::same(2), center_col);
        painter.rect_stroke(
            r,
            CornerRadius::same(2),
            Stroke::new(1.5, Color32::from_black_alpha(180)),
            StrokeKind::Outside,
        );
    } else if visual.mode == GizmoMode3d::Translate && visual.center_radius_pts > 0.0 {
        painter.circle_filled(center, 5.5, center_col);
        painter.circle_stroke(
            center,
            6.5,
            Stroke::new(1.5, Color32::from_black_alpha(180)),
        );
    } else {
        painter.circle_filled(center, 3.8, center_col);
    }
}

fn draw_mini_triad_3d(
    painter: &egui::Painter,
    rect: Rect,
    pose: EditorPose3d,
    studio: &StudioState,
) {
    if rect.width() < 180.0 || rect.height() < 140.0 {
        return;
    }
    let p = palette_for(studio.theme);
    let center = Pos2::new(rect.right() - 44.0, rect.top() + 44.0);
    painter.circle_filled(center, 30.0, p.bg_panel.gamma_multiply(0.88));
    painter.circle_stroke(center, 30.0, Stroke::new(1.0, p.border_default));

    let inv_cam = DQuat::from_array(pose.rotation_xyzw)
        .normalize()
        .conjugate();
    for (axis, col) in [
        (GizmoAxis3d::X, COLOR_AXIS_X),
        (GizmoAxis3d::Y, COLOR_AXIS_Y),
        (GizmoAxis3d::Z, COLOR_AXIS_Z),
    ] {
        let cam_dir = inv_cam * axis.unit();
        // Unit direction scaled by 20.0 lies in [-20.0, 20.0], well within finite f32 range.
        #[allow(clippy::cast_possible_truncation)]
        let tip = center + vec2((cam_dir.x * 20.0) as f32, (-cam_dir.y * 20.0) as f32);
        painter.line_segment([center, tip], Stroke::new(2.0, col));
        painter.text(
            tip,
            Align2::CENTER_CENTER,
            axis.label(),
            FontId::proportional(10.5),
            col,
        );
    }
}

fn draw_gizmo_hud_3d(
    painter: &egui::Painter,
    rect: Rect,
    studio: &StudioState,
    ui_state: &StudioUiInteraction,
) {
    if rect.width() < 240.0 || rect.height() < 90.0 {
        return;
    }
    let p = palette_for(studio.theme);
    let frame_name = match studio.gizmo_space {
        GizmoSpace::Local => "Local",
        GizmoSpace::World => "World",
    };
    let line = if let Some(ro) = ui_state
        .gizmo3d
        .active_drag
        .as_ref()
        .and_then(|d| d.readout.as_ref())
        .or(ui_state.gizmo3d.last_readout.as_ref())
    {
        match ro.mode {
            GizmoMode3d::Translate => format!(
                "Translate ({frame_name})  [{:.2}, {:.2}, {:.2}] -> [{:.2}, {:.2}, {:.2}] m  (Δ {:.2}, {:.2}, {:.2})  ·  Esc cancels",
                ro.start_position_m[0],
                ro.start_position_m[1],
                ro.start_position_m[2],
                ro.current_position_m[0],
                ro.current_position_m[1],
                ro.current_position_m[2],
                ro.delta_position_m[0],
                ro.delta_position_m[1],
                ro.delta_position_m[2],
            ),
            GizmoMode3d::Rotate => format!(
                "Rotate ({frame_name})  Δ {:+.1}°  ·  Euler YXZ [{:.1}°, {:.1}°, {:.1}°]  ·  Esc cancels",
                ro.delta_angle_deg, ro.euler_yxz_deg[0], ro.euler_yxz_deg[1], ro.euler_yxz_deg[2],
            ),
            GizmoMode3d::Scale => format!(
                "Scale ({frame_name})  ×[{:.2}, {:.2}, {:.2}] -> [{:.2}, {:.2}, {:.2}]  ·  Esc cancels",
                ro.scale_factor[0],
                ro.scale_factor[1],
                ro.scale_factor[2],
                ro.current_scale[0],
                ro.current_scale[1],
                ro.current_scale[2],
            ),
        }
    } else if let Some(id) = studio.selected_entity
        && let Some(t) = resolve_entity_transform_3d(
            &studio.doc,
            &studio.registry,
            &studio.prefabs,
            document_space(&studio.doc),
            id,
        )
    {
        let euler = engine_scene::rotation::euler_yxz_deg_from_quat(t.rotation_xyzw, None)
            .unwrap_or([0.0, 0.0, 0.0]);
        format!(
            "3D · {} ({frame_name} [X])  ·  #{}  Pos [{:.2}, {:.2}, {:.2}] m  Rot [{:.1}°, {:.1}°, {:.1}°]  Scale [{:.2}, {:.2}, {:.2}]",
            studio.active_tool.label(),
            id.0,
            t.position_m.x,
            t.position_m.y,
            t.position_m.z,
            euler[0],
            euler[1],
            euler[2],
            t.scale.x,
            t.scale.y,
            t.scale.z,
        )
    } else {
        let m7_badge = crate::renderer3d_ui::renderer3d_summary_badge(
            &studio.renderer_3d(),
            studio.renderer_3d_status(),
        );
        format!(
            "3D · {} ({frame_name} [X])  ·  {m7_badge}  ·  Right-drag/Alt-drag orbit · Middle-drag pan · Wheel zoom",
            studio.active_tool.label(),
        )
    };

    let galley = painter.layout_no_wrap(line, FontId::monospace(11.5), p.text_primary);
    let w = (galley.size().x + 20.0).min(rect.width() - 20.0);
    let hud_rect = Rect::from_min_size(
        Pos2::new(rect.left() + 10.0, rect.bottom() - 34.0),
        vec2(w, 24.0),
    );
    painter.rect_filled(
        hud_rect,
        CornerRadius::same(6),
        p.bg_panel.gamma_multiply(0.92),
    );
    painter.rect_stroke(
        hud_rect,
        CornerRadius::same(6),
        Stroke::new(1.0, p.border_default),
        StrokeKind::Inside,
    );
    painter
        .with_clip_rect(hud_rect.shrink2(vec2(8.0, 2.0)))
        .galley(
            Pos2::new(
                hud_rect.left() + 10.0,
                hud_rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            p.text_primary,
        );
}
