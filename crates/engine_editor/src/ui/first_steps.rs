//! The first-steps checklist a person sees. It draws [`StudioState::first_steps`], the same
//! progress MCP reports as `display.studio.first_steps`, and opens or closes through the shared
//! `first_steps` workspace control, so an agent can do both too.
use super::{StudioState, StudioUiInteraction};
use crate::StudioTheme;
use crate::theme::{palette_for, semibold};
use egui::{
    Align2, Area, FontId, Frame, Id, Margin, Rect, Sense, Stroke, Ui, WidgetInfo, accesskit::Role,
    vec2,
};
use engine_scene::document::Space;
use engine_scene::first_steps::{FirstSteps, PAINT_GOAL, Step};
use engine_scene::viewport::{gizmo3d::document_space, studio::StudioPatch};

const ROW: f32 = 20.;
/// The card's height with all seven rows, its header, bar and margins.
const CARD_HEIGHT: f32 = 7. * ROW + 70.;
/// The toolbar button's width.
pub(crate) const CHIP_WIDTH: f32 = 62.;
const WIDTH: f32 = 292.;
/// Shown under the steps while a 3D map is open.
const NEEDS_2D: &str = "Painting needs a 2D map.";

fn set_open(s: &mut StudioState, open: bool) {
    s.set_workspace(StudioPatch {
        first_steps: Some(open),
        ..Default::default()
    });
}

/// The toolbar button: progress at a glance, and the checklist on click.
pub(crate) fn chip(ui: &mut Ui, s: &mut StudioState) {
    let done = s.first_steps().completed();
    let p = palette_for(s.theme);
    let open = s.workspace.first_steps;
    let text = format!("{done}/7");
    let (rect, _) = ui.allocate_exact_size(vec2(CHIP_WIDTH, 28.), Sense::hover());
    let button = ui.interact(
        rect,
        Id::unique("patina-first-steps-toggle"),
        Sense::click(),
    );
    let name = format!("First steps, {done} of 7 done");
    button.widget_info(|| WidgetInfo::labeled(Role::Button, true, &name));
    let painter = ui.painter();
    painter.rect_filled(
        rect,
        6.,
        if open || button.hovered() {
            p.bg_hover
        } else {
            p.bg_raised
        },
    );
    mark(
        painter,
        rect.left_center() + vec2(13., 0.),
        done == 7,
        s.theme,
    );
    painter.text(
        rect.left_center() + vec2(24., 0.),
        Align2::LEFT_CENTER,
        text,
        FontId::proportional(13.),
        p.text_primary,
    );
    crate::theme::paint_focus_ring(ui, &button, s.theme);
    if button
        .on_hover_text("First steps: the seven things to try in your first five minutes")
        .clicked()
    {
        set_open(s, !open);
    }
}

fn mark(painter: &egui::Painter, center: egui::Pos2, done: bool, theme: StudioTheme) {
    let p = palette_for(theme);
    if done {
        painter.circle_filled(center, 6., p.success);
        painter.line(
            vec![
                center + vec2(-3., 0.),
                center + vec2(-1., 2.5),
                center + vec2(3.2, -2.5),
            ],
            Stroke::new(1.6, p.text_on_accent),
        );
    } else {
        painter.circle_stroke(center, 5.5, Stroke::new(1.3, p.text_tertiary));
    }
}

/// Every step with its mark: what the person reads, also in the Controls & Quick Tour window.
pub(crate) fn list(ui: &mut Ui, steps: &FirstSteps, theme: StudioTheme) {
    let p = palette_for(theme);
    for step in Step::ALL {
        let done = steps.done(step);
        // Focusable, so a screen reader and Tab can step through the list.
        let (rect, response) = ui.allocate_exact_size(
            vec2(ui.available_width(), ROW),
            Sense::focusable_noninteractive(),
        );
        let text = if step == Step::Paint && !done {
            format!(
                "{} ({} of {PAINT_GOAL})",
                step.label(),
                steps.tiles_painted()
            )
        } else {
            step.label().to_owned()
        };
        let name = format!("{}: {text}", if done { "Done" } else { "To do" });
        response.widget_info(|| WidgetInfo::labeled(Role::ListItem, true, &name));
        crate::theme::paint_focus_ring(ui, &response, theme);
        let painter = ui.painter();
        mark(painter, rect.left_center() + vec2(8., 0.), done, theme);
        painter.text(
            rect.left_center() + vec2(21., 0.),
            Align2::LEFT_CENTER,
            text,
            FontId::proportional(12.5),
            if done {
                p.text_secondary
            } else {
                p.text_primary
            },
        );
    }
}

/// The checklist card over the map canvas's top-right corner, while the `first_steps` control
/// is on and a map is drawn. It covers part of the map only, never a panel or toolbar.
pub(crate) fn card(ctx: &egui::Context, s: &mut StudioState, state: &mut StudioUiInteraction) {
    const INSET: f32 = 12.;
    // The frame's 12-point margins and its stroke around the list.
    const OUTER: f32 = WIDTH + 26.;
    let Some(canvas) = state.viewport_rect else {
        return;
    };
    // Play has its own banner there, and dialogs and the palette stay uncovered. The chip and
    // the F1 window still show progress then.
    let clear = s.pie.is_none() && s.modal.is_none() && !s.command_palette_open;
    if !s.workspace.first_steps
        || !clear
        || canvas.width() < OUTER + 2. * INSET
        || canvas.height() < CARD_HEIGHT + 2. * INSET + ROW
    {
        return;
    }
    state.visible_panels.push("first_steps");
    let steps = s.first_steps().clone();
    let flat = document_space(&s.doc) == Space::TwoD;
    let p = palette_for(s.theme);
    let done = steps.completed();
    let frame = Frame::popup(&ctx.global_style())
        .fill(p.bg_overlay)
        .stroke(Stroke::new(1., p.border_default))
        .corner_radius(9.)
        .inner_margin(Margin::same(12));
    Area::new(Id::unique("patina-first-steps"))
        .fixed_pos(canvas.right_top() + vec2(-OUTER - INSET, INSET))
        .order(egui::Order::Middle)
        .show(ctx, |ui| {
            frame.show(ui, |ui| {
                ui.set_width(WIDTH);
                ui.horizontal(|ui| {
                    ui.label(semibold("First steps", 14.).color(p.text_primary));
                    ui.label(
                        egui::RichText::new(format!("{done} of 7 done"))
                            .size(12.5)
                            .color(p.text_secondary),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Close").clicked() {
                            set_open(s, false);
                        }
                    });
                });
                let (bar, _) = ui.allocate_exact_size(vec2(WIDTH, 4.), Sense::hover());
                ui.painter().rect_filled(bar, 2., p.border_subtle);
                let fraction = f32::from(u8::try_from(done).unwrap_or(7)) / 7.;
                let filled = Rect::from_min_size(bar.min, vec2(bar.width() * fraction, 4.));
                ui.painter().rect_filled(filled, 2., p.success);
                ui.add_space(4.);
                list(ui, &steps, s.theme);
                if !flat {
                    ui.label(
                        egui::RichText::new(NEEDS_2D)
                            .size(12.5)
                            .color(p.text_secondary),
                    );
                }
            });
        });
}
