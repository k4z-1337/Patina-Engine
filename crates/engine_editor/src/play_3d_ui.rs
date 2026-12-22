//! The canvas of a 3D game Studio plays: the game's picture, and what the person should know.
use egui::{Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, StrokeKind, Ui};

use crate::{StudioState, theme::palette_for, ui::StudioUiInteraction};

const WHOLE: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

pub(crate) fn draw(
    ui: &mut Ui,
    rect: Rect,
    response: &egui::Response,
    studio: &StudioState,
    ui_state: &mut StudioUiInteraction,
) {
    let Some(pie) = &studio.pie else {
        return;
    };
    let p = palette_for(studio.theme);
    let ppp = f64::from(ui.ctx().pixels_per_point());
    ui_state.viewport_rect = Some(rect);
    ui_state.hovered_world_pos = None;
    ui_state.renderer3d_glb_target = None;
    ui_state.renderer3d_pixel_size =
        [rect.width(), rect.height()].map(|side| f64::from(side) * ppp);
    let refused = studio.game_frame_refused_3d.as_ref();
    let scene = &studio.doc.name;
    let tick = pie.world_tick;
    let state = if studio.comment_paused() {
        "Paused (F9)"
    } else {
        "Playing"
    };
    response.widget_info(|| {
        let shown = refused.map_or("shown", |refused| refused.code);
        egui::WidgetInfo::labeled(
            egui::Role::Image,
            true,
            format!("3D game view of {scene}. {state}. Picture: {shown}."),
        )
    });

    // The picture is asked for by drawing it, so a refused one is covered rather than left out.
    if let Some(picture) = ui_state.renderer3d_tex_id {
        ui.painter().image(picture, rect, WHOLE, Color32::WHITE);
    }
    if refused.is_some() || ui_state.renderer3d_tex_id.is_none() {
        ui.painter()
            .rect_filled(rect, CornerRadius::ZERO, p.bg_canvas);
    }
    ui.painter().rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(2.0, p.copper),
        StrokeKind::Inside,
    );

    let banner = Rect::from_min_size(
        rect.min + egui::vec2(12.0, 12.0),
        egui::vec2((rect.width() - 24.0).clamp(240.0, 560.0), 34.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(banner), |ui| {
        Frame::popup(ui.style())
            .fill(p.bg_overlay)
            .stroke(Stroke::new(1.5, p.copper))
            .inner_margin(Margin::symmetric(10, 5))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "{state} · Tick {tick} · 60 Hz · Esc or Stop returns to editor"
                    ))
                    .strong()
                    .size(12.5)
                    .color(p.copper_text),
                );
                let warnings = pie.run_3d().map_or(&[][..], |run| run.warnings());
                for warning in warnings {
                    ui.colored_label(p.warning, format!("{} {}", warning.message, warning.hint));
                }
                if let Some(notice) = &pie.discarded_edit_notice {
                    ui.colored_label(p.warning, notice);
                }
                if let Some(refused) = refused {
                    ui.colored_label(p.error, format!("{} {}", refused.message, refused.hint));
                    ui.label(
                        RichText::new(format!("{} at {}", refused.code, refused.path))
                            .monospace()
                            .size(11.5)
                            .color(p.text_secondary),
                    );
                }
            });
    });
}
