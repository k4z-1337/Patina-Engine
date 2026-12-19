//! Studio's client-side title bar. The window manager still owns moving, resizing and snapping.
//! The three window buttons stay outside the draggable region, even at high display scale.
use super::*;
use egui::{Align2, CursorIcon, FontId, UiBuilder, ViewportCommand, viewport::ResizeDirection};
use engine_scene::viewport::studio::{StudioPatch, Window};

const HEIGHT: f32 = 40.0;
const BUTTON: f32 = 44.0;
const BORDER: f32 = 4.0;
const MENU_WIDTH: f32 = 245.0;
const MENU_HEIGHT: f32 = 32.0;
const MARK_WIDTH: f32 = 46.0;
const CONTROLS: f32 = BUTTON * 3.0;

pub(super) fn draw(root: &mut Ui, studio: &mut StudioState, state: &mut StudioUiInteraction) {
    let p = palette_for(studio.theme);
    let maximized = root.input(|i| i.viewport().maximized.unwrap_or_default());
    // At maximum UI zoom, an 800-logical-pixel window is only 267 egui points wide.
    // Keep the same menu widgets and reserve at least 48 points for dragging the title.
    let stacked = root.available_width() < MARK_WIDTH + MENU_WIDTH + 48.0 + CONTROLS;
    let height = if stacked {
        HEIGHT + MENU_HEIGHT
    } else {
        HEIGHT
    };
    Panel::top("patina_title_bar")
        .exact_size(height)
        .frame(Frame::NONE.fill(p.bg_app))
        .show(root, |ui| {
            let panel = ui.max_rect();
            let bounds = Rect::from_min_size(panel.min, vec2(panel.width(), HEIGHT));
            let narrow = bounds.width() < 850.0;
            let brand_width = if narrow { MARK_WIDTH } else { 146.0 };
            let menu_bounds = if stacked {
                Rect::from_min_max(
                    bounds.left_bottom() + vec2(8., 0.),
                    panel.max - vec2(8., 0.),
                )
            } else {
                Rect::from_min_size(bounds.min + vec2(brand_width, 0.), vec2(MENU_WIDTH, HEIGHT))
            };
            let center = bounds.center().y;
            let mark =
                Rect::from_center_size(Pos2::new(bounds.left() + 23.0, center), vec2(26.0, 26.0));
            let brand = state.brand.get_or_insert_with(|| {
                crate::studio_icon::image()
                    .map(|image| {
                        ui.ctx()
                            .load_texture("Patina Studio", image, egui::TextureOptions::LINEAR)
                    })
                    .map_err(|message| log::error!("Cannot load Studio mark: {message}"))
            });
            if let Ok(texture) = brand {
                ui.painter().image(
                    texture.id(),
                    mark,
                    Rect::from_min_max(Pos2::ZERO, egui::pos2(1., 1.)),
                    Color32::WHITE,
                );
            }
            if !narrow {
                ui.painter().text(
                    Pos2::new(mark.right() + 7., center),
                    Align2::LEFT_CENTER,
                    "Patina Studio",
                    FontId::new(
                        14.0,
                        egui::FontFamily::Name(crate::theme::INTER_SEMIBOLD_FAMILY.into()),
                    ),
                    p.text_primary,
                );
            }

            ui.scope_builder(
                UiBuilder::new()
                    .max_rect(menu_bounds)
                    .layout(Layout::left_to_right(Align::Center)),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 4.;
                    ui.spacing_mut().interact_size.y = 28.;
                    super::draw_app_menus(ui, studio, state);
                },
            );
            let controls_x = bounds.right() - CONTROLS;
            let drag_start = if stacked {
                bounds.left() + brand_width
            } else {
                menu_bounds.right()
            };
            let top = if maximized {
                bounds.top()
            } else {
                bounds.top() + BORDER
            };
            let drag_rect = Rect::from_min_max(
                Pos2::new(drag_start, top),
                Pos2::new(controls_x, bounds.bottom()),
            );
            let (title, dirty) = studio.title_caption();
            let label = if dirty {
                format!("{title} · Unsaved changes")
            } else {
                title.clone()
            };
            let drag = ui.interact(
                drag_rect,
                Id::unique("patina-title-drag"),
                Sense::click_and_drag(),
            );
            drag.widget_info(|| WidgetInfo::labeled(Role::Label, true, &label));
            let text_bounds = drag_rect.shrink2(vec2(9., 0.));
            if text_bounds.width() > 24.0 {
                let mut job = egui::text::LayoutJob::simple_singleline(
                    title,
                    FontId::proportional(13.),
                    p.text_secondary,
                );
                // Keep the unsaved indicator outside the truncated title.
                let marker = if dirty { 14. } else { 0. };
                job.wrap =
                    egui::text::TextWrapping::truncate_at_width(text_bounds.width() - marker);
                let galley = ui.painter().layout_job(job);
                let width = (galley.size().x + marker).min(text_bounds.width());
                let left = (bounds.center().x - width * 0.5).clamp(
                    text_bounds.left(),
                    (text_bounds.right() - width).max(text_bounds.left()),
                );
                if dirty {
                    let dot = Pos2::new(left + width - 4., center);
                    ui.painter().circle_filled(dot, 3.5, p.copper);
                }
                let pos = Pos2::new(left, center - galley.size().y * 0.5);
                ui.painter()
                    .with_clip_rect(text_bounds)
                    .galley(pos, galley, p.text_secondary);
            }
            if drag.double_clicked() {
                studio.set_workspace(StudioPatch {
                    window: Some(if maximized {
                        Window::Normal
                    } else {
                        Window::Maximized
                    }),
                    ..Default::default()
                });
            } else if drag.drag_started_by(egui::PointerButton::Primary) {
                ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
            }
            drag.on_hover_text(label);
            let theme = studio.theme;
            let control = |x: f32, kind| {
                let rect = Rect::from_min_size(Pos2::new(x, bounds.top()), vec2(BUTTON, HEIGHT));
                let mut hit = rect;
                hit.min.y = top;
                if !maximized && kind == Action::Close {
                    hit.max.x -= BORDER;
                }
                window_button(ui, rect, hit, kind, theme)
            };
            if control(controls_x, Action::Minimize) {
                studio.set_workspace(StudioPatch {
                    window: Some(Window::Minimized),
                    ..Default::default()
                });
            }
            if control(
                controls_x + BUTTON,
                if maximized {
                    Action::Restore
                } else {
                    Action::Maximize
                },
            ) {
                studio.set_workspace(StudioPatch {
                    window: Some(if maximized {
                        Window::Normal
                    } else {
                        Window::Maximized
                    }),
                    ..Default::default()
                });
            }
            if control(controls_x + 2.0 * BUTTON, Action::Close) {
                state.close_requested = true;
            }
            if !maximized {
                // egui also picks nearby widgets across empty space. Give the OS resize
                // strips their own pointer targets so a release cannot trigger Close.
                let sense = Sense::click_and_drag() - Sense::focusable_noninteractive();
                let north = Rect::from_min_max(bounds.min, bounds.right_top() + vec2(0., BORDER));
                let east = Rect::from_min_max(bounds.right_top() - vec2(BORDER, 0.), bounds.max);
                ui.interact(north, ui.scope_id().with("resize-north"), sense);
                ui.interact(east, ui.scope_id().with("resize-east"), sense);
            }
            ui.painter().hline(
                panel.x_range(),
                panel.bottom() - 0.5,
                Stroke::new(1., p.border_default),
            );
        });
    if !maximized {
        resize(root);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Minimize,
    Maximize,
    Restore,
    Close,
}

fn window_button(ui: &Ui, rect: Rect, hit: Rect, action: Action, theme: StudioTheme) -> bool {
    let p = palette_for(theme);
    let label = match action {
        Action::Minimize => "Minimize",
        Action::Maximize => "Maximize",
        Action::Restore => "Restore window",
        Action::Close => "Close window",
    };
    let response = ui.interact(hit, ui.scope_id().with(label), Sense::click());
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    let hot = response.hovered() || response.is_pointer_button_down_on();
    let closing = hot && action == Action::Close;
    if hot {
        ui.painter().rect_filled(
            rect,
            0.,
            if closing {
                Color32::from_rgb(184, 46, 55)
            } else {
                p.bg_hover
            },
        );
    }
    let color = if closing {
        Color32::WHITE
    } else {
        p.text_primary
    };
    let center = rect.center();
    let box_rect = Rect::from_center_size(center, vec2(11., 11.));
    let stroke = Stroke::new(1.4, color);
    let painter = ui.painter();
    match action {
        Action::Minimize => {
            painter.hline(box_rect.x_range(), center.y + 3., stroke);
        }
        Action::Maximize => {
            painter.rect_stroke(box_rect, 1., stroke, StrokeKind::Inside);
        }
        Action::Restore => {
            let r = box_rect.shrink(1.).translate(vec2(1.25, -1.25));
            painter.rect_stroke(r, 1., stroke, StrokeKind::Inside);
            painter.rect(
                r.translate(vec2(-2.5, 2.5)),
                1.,
                if hot { p.bg_hover } else { p.bg_app },
                stroke,
                StrokeKind::Inside,
            );
        }
        Action::Close => {
            painter.line_segment([box_rect.left_top(), box_rect.right_bottom()], stroke);
            painter.line_segment([box_rect.right_top(), box_rect.left_bottom()], stroke);
        }
    }
    paint_focus_ring(ui, &response, theme);
    response.on_hover_text(label).clicked()
}

fn resize(ui: &Ui) {
    let (frame, pointer) = ui.input(|i| (i.content_rect(), i.pointer.hover_pos()));
    let Some(point) = pointer else {
        return;
    };
    let Some((dir, cursor)) = edge(frame, point) else {
        return;
    };
    ui.ctx().set_cursor_icon(cursor);
    if ui.input(|i| i.pointer.primary_pressed()) {
        ui.ctx()
            .send_viewport_cmd(ViewportCommand::BeginResize(dir));
    }
}

fn edge(frame: Rect, point: Pos2) -> Option<(ResizeDirection, CursorIcon)> {
    use CursorIcon as C;
    use ResizeDirection as D;
    if !frame.contains(point) {
        return None;
    }
    let x = point.x - frame.left();
    let y = point.y - frame.top();
    let w = frame.width();
    let h = frame.height();
    if x.min(w - x).min(y).min(h - y) > BORDER {
        return None;
    }
    let corner = 12.0;
    Some(
        match (x < corner, x > w - corner, y < corner, y > h - corner) {
            (true, _, true, _) => (D::NorthWest, C::ResizeNwSe),
            (_, true, true, _) => (D::NorthEast, C::ResizeNeSw),
            (true, _, _, true) => (D::SouthWest, C::ResizeNeSw),
            (_, true, _, true) => (D::SouthEast, C::ResizeNwSe),
            (true, _, _, _) => (D::West, C::ResizeHorizontal),
            (_, true, _, _) => (D::East, C::ResizeHorizontal),
            (_, _, true, _) => (D::North, C::ResizeVertical),
            _ => (D::South, C::ResizeVertical),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_titles_keep_the_unsaved_dot_inside_the_drag_region() {
        let mut studio = StudioState::new_with_sample();
        studio.files.project_name = "Long project name ".repeat(16);
        let tile = IVec2::new(-2, 1);
        let value = studio.doc.layer("Ground").unwrap().get_tile(tile);
        studio
            .paint_specific_tile_at("Ground", tile, if value == 3 { 1 } else { 3 }, None)
            .unwrap();
        let ctx = egui::Context::default();
        crate::theme::install_studio_fonts(&ctx);
        ctx.enable_accesskit();
        let mut state = StudioUiInteraction::new();
        for width in [800. / 3., 400., 800., 1280.] {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 640.))),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| draw(ui, &mut studio, &mut state));
            out.textures_delta.clear();
            let tree = out.platform_output.accesskit_update.unwrap();
            let drag = tree
                .nodes
                .iter()
                .find_map(|(_, node)| {
                    let text = node.label().or_else(|| node.value())?;
                    if text.starts_with(&studio.files.project_name)
                        && text.ends_with("Unsaved changes")
                    {
                        node.bounds()
                    } else {
                        None
                    }
                })
                .unwrap();
            let copper = palette_for(studio.theme).copper;
            assert!(out.shapes.iter().any(|shape| {
                matches!(&shape.shape, egui::Shape::Circle(dot)
                    if dot.fill == copper
                        && f64::from(dot.center.x - dot.radius) >= drag.x0
                        && f64::from(dot.center.x + dot.radius) <= drag.x1
                        && shape.clip_rect.contains(dot.center))
            }));
        }
    }

    #[test]
    fn zoomed_title_keeps_each_menu_accessible_below_the_caption_buttons() {
        for zoom in [2., 3.] {
            let size = vec2(800., 540.) / zoom;
            let mut studio = StudioState::new_with_sample();
            let mut window = super::super::place_browser_tests::Window::new(
                |ui, _, studio, state| draw(ui, studio, state),
                size,
            );
            window.wait(&mut studio, 2);
            let mut right = 0.;
            for label in ["File", "Edit", "View", "Map", "Help"] {
                let rect = window.rect_where(label, |name, _, _| name == label);
                assert!(
                    rect.top() >= HEIGHT && rect.bottom() <= HEIGHT + MENU_HEIGHT,
                    "{label}: {rect:?}"
                );
                assert!(
                    rect.left() >= right && rect.right() <= size.x - BORDER,
                    "{label}: {rect:?}"
                );
                right = rect.right();
            }
            window.click(&mut studio, "Help");
            window.click(&mut studio, "Controls & Quick Tour  (F1)");
            assert!(matches!(studio.modal, Some(StudioModal::ControlsHelp)));
        }
    }

    #[test]
    fn resize_strips_cannot_close_a_window_but_the_maximized_corner_can() {
        use ResizeDirection as D;
        use egui::{Event, Modifiers, PointerButton, ViewportId};

        for (maximized, pos, resize) in [
            (false, egui::pos2(798., 20.), Some(D::East)),
            (false, egui::pos2(778., 2.), Some(D::North)),
            (false, egui::pos2(799., 1.), Some(D::NorthEast)),
            (false, egui::pos2(778., 38.), None),
            (true, egui::pos2(799., 1.), None),
        ] {
            let mut studio = StudioState::new_with_sample();
            let tile = IVec2::new(-2, 1);
            let value = studio.doc.layer("Ground").unwrap().get_tile(tile);
            studio
                .paint_specific_tile_at("Ground", tile, if value == 3 { 1 } else { 3 }, None)
                .unwrap();
            let ctx = egui::Context::default();
            crate::theme::install_studio_fonts(&ctx);
            let mut state = StudioUiInteraction::new();
            let mut frame = |events| {
                let mut input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 540.))),
                    events,
                    ..Default::default()
                };
                input
                    .viewports
                    .entry(ViewportId::ROOT)
                    .or_default()
                    .maximized = Some(maximized);
                let mut out = ctx.run_ui(input, |ui| {
                    draw_studio_ui(
                        ui,
                        &mut studio,
                        &mut state,
                        egui::TextureId::default(),
                        egui::TextureId::default(),
                        0.0,
                    );
                });
                out.textures_delta.clear();
                out.viewport_output[&ViewportId::ROOT]
                    .commands
                    .iter()
                    .find_map(|cmd| match cmd {
                        ViewportCommand::BeginResize(dir) => Some(*dir),
                        _ => None,
                    })
            };
            let click = |pressed| Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            frame(vec![Event::PointerMoved(pos)]);
            assert_eq!(frame(vec![click(true)]), resize, "{maximized} {pos:?}");
            assert_eq!(frame(vec![click(false)]), None);
            assert_eq!(
                matches!(studio.modal, Some(StudioModal::UnsavedChangesPrompt { .. })),
                resize.is_none(),
                "{maximized} {pos:?}"
            );
            assert!(!studio.should_exit_app);
        }
    }

    #[test]
    fn client_area_has_eight_resize_handles_around_the_interactive_content() {
        use ResizeDirection as D;
        let frame = Rect::from_min_size(egui::pos2(40., 10.), vec2(800., 540.));
        for (point, direction) in [
            (frame.left_top(), D::NorthWest),
            (frame.center_top(), D::North),
            (frame.right_top(), D::NorthEast),
            (frame.right_center(), D::East),
            (frame.right_bottom(), D::SouthEast),
            (frame.center_bottom(), D::South),
            (frame.left_bottom(), D::SouthWest),
            (frame.left_center(), D::West),
        ] {
            assert_eq!(edge(frame, point).map(|v| v.0), Some(direction));
        }
        assert!(edge(frame, frame.center()).is_none());
        assert!(edge(frame, frame.right_top() + vec2(-12., 20.)).is_none());
        assert!(edge(frame, frame.left_top() - vec2(1., 1.)).is_none());
    }
}
