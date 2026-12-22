//! Patina Studio **3D Renderer (M7)** controls UI (`#5507`).
//!
//! Exposes every control in [`Renderer3dState`] (resolution `pixel_art` vs `native`, `scale_factor`,
//! `msaa_samples`, `quality`, `gl_quality_cap`, `tonemap`, `shading`, `wireframe_overlay`,
//! `exposure`, `time_of_day_hours`, `local_lights` / `local_light_intensity`, M4 directional
//! shadows, M6 procedural sky dome & analytical height fog, M7 bloom / 3D-LUT colour grade /
//! vignette, and `Reset Defaults`), plus live GPU [`Renderer3dRuntimeStatus`] readback.
//!
//! **100% Command-Bus Parity (`AGENTS.md` Hard Rules 1–5):**
//! Every button, toggle, choice, and continuous slider drag dispatches [`ViewportOp::SetRenderer3d`]
//! through Studio's shared undoable viewport command bus (`apply_viewport_with_gesture`), using the
//! exact same field names, bounds, validation, and undo/redo history as MCP `viewport.set_renderer_3d`.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use egui::{
    ComboBox, Context, CornerRadius, Frame, Id, Margin, RichText, ScrollArea, Slider, Stroke, Ui,
    Window,
};
use engine_scene::viewport::{
    RENDERER_3D_MAX_EXPOSURE, RENDERER_3D_MAX_SCALE_FACTOR, RENDERER_3D_MAX_SHADOW_DISTANCE_M,
    RENDERER_3D_MAX_SHADOW_RESOLUTION, RENDERER_3D_MIN_EXPOSURE, RENDERER_3D_MIN_SCALE_FACTOR,
    RENDERER_3D_MIN_SHADOW_DISTANCE_M, RENDERER_3D_MIN_SHADOW_RESOLUTION, Renderer3dPatch,
    Renderer3dQuality, Renderer3dResolution, Renderer3dRuntimeStatus, Renderer3dShading,
    Renderer3dState, Renderer3dTonemap, ViewportOp,
};

use crate::state::StudioState;
use crate::theme::{paint_focus_ring, palette_for, semibold};

/// Transient UI state for the Studio **3D Renderer (M7)** panel and continuous slider gesture
/// coalescing (`merge_with` on `Viewport`).
#[derive(Debug, Default, Clone)]
pub struct Renderer3dUiState {
    /// Whether the floating **3D Renderer (M7)** controls window is open.
    pub open: bool,
    next_gesture: u64,
    active_slider: Option<(Id, u64)>,
    focused_slider: Option<(Id, Id, u64)>,
}

impl Renderer3dUiState {
    fn alloc_gesture(&mut self) -> u64 {
        self.next_gesture = self.next_gesture.saturating_add(1).max(1);
        self.next_gesture
    }

    /// Releases any active slider gesture once the primary pointer button is no longer held, so
    /// the next drag starts a fresh undo entry while all frames of one continuous scrub coalesce.
    pub fn release_finished_gesture(&mut self, pointer_down: bool) {
        if !pointer_down {
            self.active_slider = None;
        }
    }

    /// Settles completed pointer and keyboard-focus slider gestures *after* all controls in the
    /// current frame have run (so a frame carrying both a final `PointerMoved` and `Released`
    /// still coalesces under the active drag gesture).
    pub fn settle_after_ui(&mut self, ctx: &Context) {
        self.release_finished_gesture(ctx.input(|i| i.pointer.any_down()));
        if let Some((_, focus_id, _)) = self.focused_slider
            && !ctx.memory(|m| m.has_focus(focus_id))
        {
            self.focused_slider = None;
        }
    }

    /// Returns a stable coalescing gesture token for `widget_id` across a continuous pointer drag.
    pub fn gesture_for_widget(&mut self, widget_id: Id, dragging: bool) -> Option<u64> {
        if !dragging {
            if self
                .active_slider
                .is_some_and(|(active_id, _)| active_id == widget_id)
            {
                self.active_slider = None;
            }
            return None;
        }
        if let Some((active_id, gesture)) = self.active_slider
            && active_id == widget_id
        {
            return Some(gesture);
        }
        let g = self.alloc_gesture();
        self.active_slider = Some((widget_id, g));
        Some(g)
    }

    fn resolve_slider_gesture(
        &mut self,
        ctx: &Context,
        widget_id: Id,
        rail: &egui::Response,
        number: &egui::Response,
        focused_before: Option<Id>,
    ) -> Option<u64> {
        let drag_active = rail.drag_started()
            || rail.dragged()
            || rail.is_pointer_button_down_on()
            || number.drag_started()
            || number.dragged()
            || number.is_pointer_button_down_on();
        let drag_stopped = rail.drag_stopped() || number.drag_stopped();
        if drag_stopped {
            if let Some((active_id, gesture)) = self.active_slider
                && active_id == widget_id
            {
                self.active_slider = None;
                return Some(gesture);
            }
            return Some(self.alloc_gesture());
        }
        if drag_active {
            return self.gesture_for_widget(widget_id, true);
        }
        let active_focus = if ctx.memory(|m| m.has_focus(number.id)) {
            Some(number.id)
        } else if ctx.memory(|m| m.has_focus(rail.id)) {
            Some(rail.id)
        } else {
            None
        };
        if let Some(focus_id) = active_focus {
            if let Some((w_id, _, gesture)) = self.focused_slider
                && w_id == widget_id
            {
                self.focused_slider = Some((widget_id, focus_id, gesture));
                return Some(gesture);
            }
            let g = self.alloc_gesture();
            self.focused_slider = Some((widget_id, focus_id, g));
            return Some(g);
        }
        if focused_before == Some(number.id) || focused_before == Some(rail.id) {
            if let Some((w_id, _, gesture)) = self.focused_slider
                && w_id == widget_id
            {
                self.focused_slider = None;
                return Some(gesture);
            }
            return Some(self.alloc_gesture());
        }
        if self
            .active_slider
            .is_some_and(|(active_id, _)| active_id == widget_id)
        {
            self.active_slider = None;
        }
        if self
            .focused_slider
            .is_some_and(|(w_id, _, _)| w_id == widget_id)
        {
            self.focused_slider = None;
        }
        None
    }
}

/// Short human-readable summary of [`Renderer3dState`] + optional [`Renderer3dRuntimeStatus`]
/// displayed in Studio's 3D HUD and toolbar tooltips.
#[must_use]
pub fn renderer3d_summary_badge(
    state: &Renderer3dState,
    status: Option<&Renderer3dRuntimeStatus>,
) -> String {
    match state.resolution {
        Renderer3dResolution::PixelArt => {
            if let Some(st) = status
                && st.logical_size_px[0] > 0
                && st.logical_size_px[1] > 0
            {
                return format!(
                    "Pixel Art {}×{} · {}",
                    st.logical_size_px[0],
                    st.logical_size_px[1],
                    state.tonemap.as_str()
                );
            }
            format!("Pixel Art 320×180 · {}", state.tonemap.as_str())
        }
        Renderer3dResolution::Native => {
            if let Some(st) = status {
                if let Some(err) = st.native_target_error {
                    return format!("Native {:.2}× · refused ({err})", state.scale_factor);
                }
                if st.native_size_px[0] > 0 && st.native_size_px[1] > 0 {
                    let msaa_txt = if let Some(fb) = st.msaa_fallback {
                        format!("{}× ({fb})", st.effective_msaa_samples)
                    } else {
                        format!("{}× MSAA", st.effective_msaa_samples)
                    };
                    return format!(
                        "Native {}×{} ({:.2}×) · {msaa_txt}",
                        st.native_size_px[0], st.native_size_px[1], state.scale_factor
                    );
                }
            }
            format!(
                "Native {:.2}× · {}× MSAA",
                state.scale_factor, state.msaa_samples
            )
        }
    }
}

/// Applies a [`Renderer3dPatch`] through Studio's shared undoable viewport command bus, surfacing
/// any structured refusal on `studio.last_error_banner`.
pub fn apply_renderer3d_patch(
    studio: &mut StudioState,
    patch: Renderer3dPatch,
    gesture: Option<u64>,
) {
    if patch.is_empty() {
        return;
    }
    let rev = studio.view_revision();
    if let Err(err) = studio.apply_viewport_with_gesture(
        &[ViewportOp::SetRenderer3d { renderer: patch }],
        rev,
        false,
        gesture,
    ) {
        studio.last_error_banner = Some(err.to_string());
    }
}

/// Draws the `"3D Renderer"` button inside the `.glb` 3D Model Inspector header bar.
pub fn draw_inspector_header_button(
    ui: &mut Ui,
    studio: &StudioState,
    ui_state: &mut Renderer3dUiState,
) {
    let summary = renderer3d_summary_badge(&studio.renderer_3d(), studio.renderer_3d_status());
    let label = if ui_state.open {
        "3D Renderer (M7) ▾"
    } else {
        "3D Renderer (M7)"
    };
    let btn = ui.selectable_label(ui_state.open, label);
    paint_focus_ring(ui, &btn, studio.theme);
    if btn
        .on_hover_text(format!(
            "Open M7 3D Renderer Controls ({summary}) — shared with MCP viewport.set_renderer_3d"
        ))
        .clicked()
    {
        ui_state.open = !ui_state.open;
    }
}

/// Draws the floating **3D Renderer (M7)** controls window when `ui_state.open` is `true`.
pub fn draw_renderer3d_window(
    ctx: &Context,
    studio: &mut StudioState,
    ui_state: &mut Renderer3dUiState,
    visible_panels: &mut Vec<&'static str>,
) {
    if !ui_state.open {
        ui_state.active_slider = None;
        ui_state.focused_slider = None;
        return;
    }
    visible_panels.push("renderer_3d");
    let mut keep_open = ui_state.open;
    Window::new("3D Renderer (M7)")
        .id(Id::unique("patina_m7_renderer3d_window"))
        .open(&mut keep_open)
        .resizable(true)
        .default_width(370.0)
        .show(ctx, |ui| {
            ScrollArea::vertical()
                .id_salt("patina_m7_renderer3d_scroll")
                .auto_shrink([false, true])
                .max_height(560.0)
                .show(ui, |ui| {
                    draw_renderer3d_controls_contents(ui, studio, ui_state);
                });
        });
    ui_state.open = keep_open;
    if !ui_state.open {
        ui_state.active_slider = None;
        ui_state.focused_slider = None;
    }
}

/// Draws the complete M7 3D renderer controls body inside any `egui::Ui` container (usable both in
/// the floating Studio window and directly in headless UI parity tests).
pub fn draw_renderer3d_controls_contents(
    ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut Renderer3dUiState,
) {
    let p = palette_for(studio.theme);
    let cur = studio.renderer_3d();

    // Top bar: live GPU status card + Undo / Redo / Reset Defaults
    draw_runtime_status_card(ui, studio, &cur);
    ui.add_space(6.0);

    let view_status = studio.view_status().ok();
    let can_undo = view_status.is_some_and(|v| v.can_undo);
    let can_redo = view_status.is_some_and(|v| v.can_redo);
    ui.horizontal_wrapped(|ui| {
        let undo_btn = ui.add_enabled(can_undo, egui::Button::new("Undo View"));
        paint_focus_ring(ui, &undo_btn, studio.theme);
        if undo_btn
            .on_hover_text("Undo last viewport / 3D renderer change (viewport.undo)")
            .clicked()
        {
            let rev = studio.view_revision();
            if let Err(err) = studio.apply_viewport(&[ViewportOp::Undo {}], rev, false) {
                studio.last_error_banner = Some(err.to_string());
            }
        }

        let redo_btn = ui.add_enabled(can_redo, egui::Button::new("Redo View"));
        paint_focus_ring(ui, &redo_btn, studio.theme);
        if redo_btn
            .on_hover_text("Redo viewport / 3D renderer change (viewport.redo)")
            .clicked()
        {
            let rev = studio.view_revision();
            if let Err(err) = studio.apply_viewport(&[ViewportOp::Redo {}], rev, false) {
                studio.last_error_banner = Some(err.to_string());
            }
        }

        let is_default = cur == Renderer3dState::default();
        let reset_btn = ui.add_enabled(!is_default, egui::Button::new("Reset Defaults"));
        paint_focus_ring(ui, &reset_btn, studio.theme);
        if reset_btn
            .on_hover_text(
                "Reset all M7 3D renderer controls to factory defaults (reset_defaults: true)",
            )
            .clicked()
        {
            apply_renderer3d_patch(
                studio,
                Renderer3dPatch {
                    reset_defaults: Some(true),
                    ..Default::default()
                },
                None,
            );
        }
    });

    ui.separator();

    // Section 1: Resolution, Scale & MSAA
    ui.label(semibold("Resolution & Anti-Aliasing", 13.0).color(p.text_primary));
    ui.horizontal(|ui| {
        ui.label("Route:");
        for (mode, label) in [
            (Renderer3dResolution::PixelArt, "Pixel Art (320×180)"),
            (Renderer3dResolution::Native, "Native (M7)"),
        ] {
            let btn = ui.selectable_label(cur.resolution == mode, label);
            paint_focus_ring(ui, &btn, studio.theme);
            if btn.clicked() && cur.resolution != mode {
                apply_renderer3d_patch(
                    studio,
                    Renderer3dPatch {
                        resolution: Some(mode),
                        ..Default::default()
                    },
                    None,
                );
            }
        }
    });

    let cur = studio.renderer_3d();
    let is_native = cur.resolution == Renderer3dResolution::Native;
    ui.add_enabled_ui(is_native, |ui| {
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_scale_factor",
            "Scale factor",
            cur.scale_factor,
            RENDERER_3D_MIN_SCALE_FACTOR..=RENDERER_3D_MAX_SCALE_FACTOR,
            "×",
            |v| Renderer3dPatch {
                scale_factor: Some(v),
                ..Default::default()
            },
        );
        ui.horizontal(|ui| {
            ui.label("MSAA:");
            for samples in [1_u32, 4_u32] {
                let btn = ui.selectable_label(cur.msaa_samples == samples, format!("{samples}×"));
                paint_focus_ring(ui, &btn, studio.theme);
                if btn.clicked() && cur.msaa_samples != samples {
                    apply_renderer3d_patch(
                        studio,
                        Renderer3dPatch {
                            msaa_samples: Some(samples),
                            ..Default::default()
                        },
                        None,
                    );
                }
            }
        });
    });

    ui.separator();

    // Section 2: Quality, Tone Mapping, Shading & Wireframe
    ui.label(semibold("Quality, Tone Mapping & Shading", 13.0).color(p.text_primary));
    let cur = studio.renderer_3d();
    ui.horizontal(|ui| {
        ui.label("Look quality:");
        let mut q = cur.quality;
        ComboBox::from_id_salt("m7_quality_combo")
            .selected_text(q.as_str())
            .show_ui(ui, |ui| {
                for cand in [
                    Renderer3dQuality::High,
                    Renderer3dQuality::Medium,
                    Renderer3dQuality::Low,
                    Renderer3dQuality::Off,
                ] {
                    ui.selectable_value(&mut q, cand, cand.as_str());
                }
            });
        if q != cur.quality {
            apply_renderer3d_patch(
                studio,
                Renderer3dPatch {
                    quality: Some(q),
                    ..Default::default()
                },
                None,
            );
        }

        ui.label("GL cap:");
        let mut gl_cap = cur.gl_quality_cap;
        ComboBox::from_id_salt("m7_gl_cap_combo")
            .selected_text(gl_cap.as_str())
            .show_ui(ui, |ui| {
                for cand in [
                    Renderer3dQuality::High,
                    Renderer3dQuality::Medium,
                    Renderer3dQuality::Low,
                    Renderer3dQuality::Off,
                ] {
                    ui.selectable_value(&mut gl_cap, cand, cand.as_str());
                }
            });
        if gl_cap != cur.gl_quality_cap {
            apply_renderer3d_patch(
                studio,
                Renderer3dPatch {
                    gl_quality_cap: Some(gl_cap),
                    ..Default::default()
                },
                None,
            );
        }
    });

    let cur = studio.renderer_3d();
    ui.horizontal(|ui| {
        ui.label("Tonemap:");
        for tm in [
            Renderer3dTonemap::PbrNeutral,
            Renderer3dTonemap::AcesFitted,
            Renderer3dTonemap::None,
        ] {
            let btn = ui.selectable_label(cur.tonemap == tm, tm.as_str());
            paint_focus_ring(ui, &btn, studio.theme);
            if btn.clicked() && cur.tonemap != tm {
                apply_renderer3d_patch(
                    studio,
                    Renderer3dPatch {
                        tonemap: Some(tm),
                        ..Default::default()
                    },
                    None,
                );
            }
        }
    });

    let cur = studio.renderer_3d();
    ui.horizontal(|ui| {
        ui.label("Shading:");
        for sh in [
            Renderer3dShading::Authored,
            Renderer3dShading::Pbr,
            Renderer3dShading::StylizedBanded,
        ] {
            let btn = ui.selectable_label(cur.shading == sh, sh.as_str());
            paint_focus_ring(ui, &btn, studio.theme);
            if btn.clicked() && cur.shading != sh {
                apply_renderer3d_patch(
                    studio,
                    Renderer3dPatch {
                        shading: Some(sh),
                        ..Default::default()
                    },
                    None,
                );
            }
        }
    });

    let cur = studio.renderer_3d();
    let mut wire = cur.wireframe_overlay;
    if ui
        .checkbox(&mut wire, "Wireframe & bounds overlay")
        .changed()
    {
        apply_renderer3d_patch(
            studio,
            Renderer3dPatch {
                wireframe_overlay: Some(wire),
                ..Default::default()
            },
            None,
        );
    }

    slider_f64(
        ui,
        studio,
        ui_state,
        "m7_exposure",
        "Exposure",
        studio.renderer_3d().exposure,
        RENDERER_3D_MIN_EXPOSURE..=RENDERER_3D_MAX_EXPOSURE,
        " EV×",
        |v| Renderer3dPatch {
            exposure: Some(v),
            ..Default::default()
        },
    );

    ui.separator();

    // Section 3: Diurnal Lighting & Directional Shadows (M4)
    ui.label(semibold("Lighting & Directional Shadows (M4)", 13.0).color(p.text_primary));
    slider_f64(
        ui,
        studio,
        ui_state,
        "m7_time_of_day",
        "Time of day",
        studio.renderer_3d().time_of_day_hours,
        0.0..=24.0,
        " h",
        |v| Renderer3dPatch {
            time_of_day_hours: Some(v),
            ..Default::default()
        },
    );

    let cur = studio.renderer_3d();
    let mut local_lights = cur.local_lights;
    if ui
        .checkbox(&mut local_lights, "Local point / spot lights (M5)")
        .changed()
    {
        apply_renderer3d_patch(
            studio,
            Renderer3dPatch {
                local_lights: Some(local_lights),
                ..Default::default()
            },
            None,
        );
    }
    ui.add_enabled_ui(studio.renderer_3d().local_lights, |ui| {
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_local_light_intensity",
            "Local light intensity",
            studio.renderer_3d().local_light_intensity,
            0.0..=16.0,
            "×",
            |v| Renderer3dPatch {
                local_light_intensity: Some(v),
                ..Default::default()
            },
        );
    });

    let cur = studio.renderer_3d();
    let mut shadows = cur.shadows;
    if ui
        .checkbox(&mut shadows, "Directional shadows (Depth24Plus)")
        .changed()
    {
        apply_renderer3d_patch(
            studio,
            Renderer3dPatch {
                shadows: Some(shadows),
                ..Default::default()
            },
            None,
        );
    }
    ui.add_enabled_ui(studio.renderer_3d().shadows, |ui| {
        let cur = studio.renderer_3d();
        ui.horizontal(|ui| {
            ui.label("Cascades:");
            for c in [1_u32, 2_u32] {
                let btn = ui.selectable_label(cur.shadow_cascades == c, c.to_string());
                paint_focus_ring(ui, &btn, studio.theme);
                if btn.clicked() && cur.shadow_cascades != c {
                    apply_renderer3d_patch(
                        studio,
                        Renderer3dPatch {
                            shadow_cascades: Some(c),
                            ..Default::default()
                        },
                        None,
                    );
                }
            }
            let mut pcf = cur.shadow_pcf_3x3;
            if ui.checkbox(&mut pcf, "3×3 PCF").changed() {
                apply_renderer3d_patch(
                    studio,
                    Renderer3dPatch {
                        shadow_pcf_3x3: Some(pcf),
                        ..Default::default()
                    },
                    None,
                );
            }
        });
        slider_u32(
            ui,
            studio,
            ui_state,
            "m7_shadow_resolution",
            "Shadow map size",
            studio.renderer_3d().shadow_resolution,
            RENDERER_3D_MIN_SHADOW_RESOLUTION..=RENDERER_3D_MAX_SHADOW_RESOLUTION,
            " px",
            |v| Renderer3dPatch {
                shadow_resolution: Some(v),
                ..Default::default()
            },
        );
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_shadow_max_distance",
            "Shadow distance",
            studio.renderer_3d().shadow_max_distance_m,
            RENDERER_3D_MIN_SHADOW_DISTANCE_M..=RENDERER_3D_MAX_SHADOW_DISTANCE_M,
            " m",
            |v| Renderer3dPatch {
                shadow_max_distance_m: Some(v),
                ..Default::default()
            },
        );
    });

    ui.separator();

    // Section 4: Procedural Sky Dome & Analytical Height Fog (M6)
    ui.label(semibold("Sky Dome & Height Fog (M6)", 13.0).color(p.text_primary));
    let mut sky_dome = studio.renderer_3d().sky_dome;
    if ui
        .checkbox(&mut sky_dome, "Procedural Rayleigh/Mie sky dome")
        .changed()
    {
        apply_renderer3d_patch(
            studio,
            Renderer3dPatch {
                sky_dome: Some(sky_dome),
                ..Default::default()
            },
            None,
        );
    }
    ui.add_enabled_ui(studio.renderer_3d().sky_dome, |ui| {
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_sky_sun_disc",
            "Sun/moon disc",
            studio.renderer_3d().sky_sun_disc_intensity,
            0.0..=64.0,
            "×",
            |v| Renderer3dPatch {
                sky_sun_disc_intensity: Some(v),
                ..Default::default()
            },
        );
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_sky_stars",
            "Night starfield",
            studio.renderer_3d().sky_star_intensity,
            0.0..=16.0,
            "×",
            |v| Renderer3dPatch {
                sky_star_intensity: Some(v),
                ..Default::default()
            },
        );
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_cloud_cover",
            "Cloud cover",
            studio.renderer_3d().cloud_cover,
            0.0..=1.0,
            "",
            |v| Renderer3dPatch {
                cloud_cover: Some(v),
                ..Default::default()
            },
        );
    });

    let mut height_fog = studio.renderer_3d().height_fog;
    if ui
        .checkbox(&mut height_fog, "Analytical 3D exponential height fog")
        .changed()
    {
        apply_renderer3d_patch(
            studio,
            Renderer3dPatch {
                height_fog: Some(height_fog),
                ..Default::default()
            },
            None,
        );
    }
    ui.add_enabled_ui(studio.renderer_3d().height_fog, |ui| {
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_fog_density",
            "Fog density",
            studio.renderer_3d().fog_density,
            0.0..=1.0,
            "",
            |v| Renderer3dPatch {
                fog_density: Some(v),
                ..Default::default()
            },
        );
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_fog_max_ext",
            "Max extinction",
            studio.renderer_3d().fog_max_extinction,
            0.0..=10.0,
            " /m",
            |v| Renderer3dPatch {
                fog_max_extinction: Some(v),
                ..Default::default()
            },
        );
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_fog_falloff",
            "Height falloff",
            studio.renderer_3d().fog_height_falloff_per_m,
            0.0..=50.0,
            " /m",
            |v| Renderer3dPatch {
                fog_height_falloff_per_m: Some(v),
                ..Default::default()
            },
        );
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_fog_start",
            "Start distance",
            studio.renderer_3d().fog_start_distance_m,
            0.0..=10_000.0,
            " m",
            |v| Renderer3dPatch {
                fog_start_distance_m: Some(v),
                ..Default::default()
            },
        );
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_fog_max_opacity",
            "Max opacity",
            studio.renderer_3d().fog_max_opacity,
            0.0..=1.0,
            "",
            |v| Renderer3dPatch {
                fog_max_opacity: Some(v),
                ..Default::default()
            },
        );
    });

    ui.separator();

    // Section 5: Output-Aperture Post-FX (M7 Bloom, 3D-LUT Grade, Vignette)
    ui.label(semibold("Output Post-FX (M7 Bloom, Grade & Vignette)", 13.0).color(p.text_primary));
    let mut bloom = studio.renderer_3d().bloom;
    if ui.checkbox(&mut bloom, "Dual-filter HDR bloom").changed() {
        apply_renderer3d_patch(
            studio,
            Renderer3dPatch {
                bloom: Some(bloom),
                ..Default::default()
            },
            None,
        );
    }
    ui.add_enabled_ui(studio.renderer_3d().bloom, |ui| {
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_bloom_threshold",
            "Bloom threshold",
            studio.renderer_3d().bloom_threshold,
            0.0..=4.0,
            "",
            |v| Renderer3dPatch {
                bloom_threshold: Some(v),
                ..Default::default()
            },
        );
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_bloom_intensity",
            "Bloom intensity",
            studio.renderer_3d().bloom_intensity,
            0.0..=8.0,
            "×",
            |v| Renderer3dPatch {
                bloom_intensity: Some(v),
                ..Default::default()
            },
        );
    });

    let mut grade = studio.renderer_3d().grade;
    if ui
        .checkbox(&mut grade, "3D-LUT colour grade (Meadow Day)")
        .changed()
    {
        apply_renderer3d_patch(
            studio,
            Renderer3dPatch {
                grade: Some(grade),
                ..Default::default()
            },
            None,
        );
    }
    ui.add_enabled_ui(studio.renderer_3d().grade, |ui| {
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_grade_strength",
            "Grade strength",
            studio.renderer_3d().grade_strength,
            0.0..=1.0,
            "",
            |v| Renderer3dPatch {
                grade_strength: Some(v),
                ..Default::default()
            },
        );
    });

    let mut vignette = studio.renderer_3d().vignette;
    if ui.checkbox(&mut vignette, "Edge vignette").changed() {
        apply_renderer3d_patch(
            studio,
            Renderer3dPatch {
                vignette: Some(vignette),
                ..Default::default()
            },
            None,
        );
    }
    ui.add_enabled_ui(studio.renderer_3d().vignette, |ui| {
        slider_f64(
            ui,
            studio,
            ui_state,
            "m7_vignette_opacity",
            "Vignette opacity",
            studio.renderer_3d().vignette_opacity,
            0.0..=1.0,
            "",
            |v| Renderer3dPatch {
                vignette_opacity: Some(v),
                ..Default::default()
            },
        );
    });
    ui_state.settle_after_ui(ui.ctx());
}

fn draw_runtime_status_card(ui: &mut Ui, studio: &StudioState, cur: &Renderer3dState) {
    let p = palette_for(studio.theme);
    let status = studio.renderer_3d_status();
    let has_err = status.is_some_and(|s| s.native_target_error.is_some());
    let border = if has_err { p.error } else { p.border_default };
    Frame::NONE
        .fill(p.bg_raised)
        .corner_radius(CornerRadius::same(6))
        .stroke(Stroke::new(1.0, border))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            let headline = renderer3d_summary_badge(cur, status);
            ui.label(
                RichText::new(headline)
                    .monospace()
                    .size(12.0)
                    .color(if has_err { p.error } else { p.text_primary }),
            );
            if let Some(st) = status {
                if st.active || st.surface.is_some() {
                    if let Some(err) = st.native_target_error {
                        ui.label(
                            RichText::new(format!(
                                "Refused ({err}): reduce scale_factor or switch to Pixel Art (max edge {} px).",
                                st.max_texture_dimension_2d
                            ))
                            .size(11.5)
                            .color(p.error),
                        );
                    }
                    if let Some(fb) = st.msaa_fallback {
                        ui.label(
                            RichText::new(format!(
                                "4× MSAA unavailable on {} ({fb}; color_resolve={}, depth={}) — fell back to 1×.",
                                st.backend.unwrap_or("device"),
                                st.msaa4_color_resolve,
                                st.msaa4_depth
                            ))
                            .size(11.5)
                            .color(p.warning),
                        );
                    }
                    let atlas_kib = st.shadow_atlas_bytes / 1024;
                    ui.label(
                        RichText::new(format!(
                            "Backend: {}  ·  Shadows: {} pass(es) ({atlas_kib} KiB)  ·  Sky: {}  ·  Fog: {:.2}  ·  Bloom: {}  ·  Grade: {}",
                            st.backend.unwrap_or("n/a"),
                            st.shadow_passes,
                            if st.sky_drawn { "on" } else { "off" },
                            st.active_fog_density,
                            if st.bloom_active { "on" } else { "off" },
                            if st.grade_active { "on" } else { "off" },
                        ))
                        .size(11.0)
                        .color(p.text_secondary),
                    );
                } else {
                    let msaa4_cap = if st.msaa4_color_resolve && st.msaa4_depth {
                        "4× MSAA supported"
                    } else {
                        "1× MSAA cap"
                    };
                    ui.label(
                        RichText::new(format!(
                            "Backend: {} ({msaa4_cap}) — 3D preview inactive; open the 3D Viewport or .glb Inspector for live pass stats.",
                            st.backend.unwrap_or("n/a"),
                        ))
                        .size(11.0)
                        .color(p.text_secondary),
                    );
                }
            } else {
                ui.label(
                    RichText::new(
                        "Open the 3D Viewport or .glb Inspector to read live GPU pass & MSAA status.",
                    )
                    .size(11.0)
                    .color(p.text_secondary),
                );
            }
        });
}

/// Decimals displayed by `number_box_f64` and maximum rounding delta produced when leaving an
/// unedited focused box (`0.5 * 10^-4`), matching `number_box` in Studio's Inspector (`ui.rs`).
const NUMBER_DECIMALS: usize = 4;
const NUMBER_ROUNDING: f64 = 0.000_051;

fn number_box_f64(
    ui: &mut Ui,
    value: &mut f64,
    set: impl for<'a> FnOnce(egui::DragValue<'a>) -> egui::DragValue<'a>,
) -> egui::Response {
    let was = *value;
    let number = ui.add(set(egui::DragValue::new(value)).max_decimals(NUMBER_DECIMALS));
    if number.lost_focus() && (*value - was).abs() <= NUMBER_ROUNDING {
        *value = was;
    }
    number
}

#[allow(clippy::too_many_arguments)]
fn slider_f64(
    ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut Renderer3dUiState,
    salt: &'static str,
    label: &str,
    current: f64,
    range: std::ops::RangeInclusive<f64>,
    suffix: &str,
    build_patch: impl FnOnce(f64) -> Renderer3dPatch,
) {
    let mut val = current;
    let lo = *range.start();
    let hi = *range.end();
    let logarithmic = (hi - lo) > 100.0;
    let step = ((hi - lo) / 200.0).clamp(0.001, 1.0);
    let focused_before = ui.ctx().memory(|m| m.focused());
    let id = ui.make_persistent_id(salt);
    let (rail, number) = ui
        .push_id(salt, |ui| {
            ui.horizontal(|ui| {
                let mut slider = Slider::new(&mut val, lo..=hi)
                    .clamping(egui::SliderClamping::Edits)
                    .show_value(false);
                if logarithmic {
                    slider = slider.logarithmic(true);
                }
                let rail = ui.add(slider);
                if rail.changed() {
                    val = val.clamp(lo, hi);
                }
                let number = number_box_f64(ui, &mut val, |drag| {
                    let mut d = drag
                        .range(lo..=hi)
                        .clamp_existing_to_range(false)
                        .speed(step);
                    if !suffix.is_empty() {
                        d = d.suffix(suffix);
                    }
                    d
                });
                let label_resp = ui.label(label);
                let rail = rail.labelled_by(label_resp.id);
                let number = number.labelled_by(label_resp.id);
                (rail, number)
            })
            .inner
        })
        .inner;
    let gesture = ui_state.resolve_slider_gesture(ui.ctx(), id, &rail, &number, focused_before);
    if (rail.changed() || number.changed()) && val.is_finite() && (val - current).abs() > 1e-9 {
        apply_renderer3d_patch(studio, build_patch(val.clamp(lo, hi)), gesture);
    }
}

#[allow(clippy::too_many_arguments)]
fn slider_u32(
    ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut Renderer3dUiState,
    salt: &'static str,
    label: &str,
    current: u32,
    range: std::ops::RangeInclusive<u32>,
    suffix: &str,
    build_patch: impl FnOnce(u32) -> Renderer3dPatch,
) {
    let mut val = current;
    let lo = *range.start();
    let hi = *range.end();
    let focused_before = ui.ctx().memory(|m| m.focused());
    let id = ui.make_persistent_id(salt);
    let (rail, number) = ui
        .push_id(salt, |ui| {
            ui.horizontal(|ui| {
                let rail = ui.add(
                    Slider::new(&mut val, lo..=hi)
                        .clamping(egui::SliderClamping::Edits)
                        .show_value(false),
                );
                let mut drag = egui::DragValue::new(&mut val).range(lo..=hi);
                if !suffix.is_empty() {
                    drag = drag.suffix(suffix);
                }
                let number = ui.add(drag);
                let label_resp = ui.label(label);
                let rail = rail.labelled_by(label_resp.id);
                let number = number.labelled_by(label_resp.id);
                (rail, number)
            })
            .inner
        })
        .inner;
    let gesture = ui_state.resolve_slider_gesture(ui.ctx(), id, &rail, &number, focused_before);
    if (rail.changed() || number.changed()) && val != current {
        apply_renderer3d_patch(studio, build_patch(val.clamp(lo, hi)), gesture);
    }
}
