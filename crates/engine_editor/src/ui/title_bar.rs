//! Studio's client-side title bar. The window manager still owns moving, resizing and snapping.
//! The three window buttons stay outside the draggable region, even at high display scale.
use super::*;
use egui::{Align2, CursorIcon, FontId, UiBuilder, ViewportCommand, viewport::ResizeDirection};
use engine_scene::viewport::studio::{StudioPatch, Window};

const HEIGHT: f32 = 40.0;
const BUTTON: f32 = 44.0;
const BORDER: f32 = 4.0;

pub(super) fn draw(root: &mut Ui, studio: &mut StudioState, state: &mut StudioUiInteraction) {
    let p = palette_for(studio.theme);
    let maximized = root.input(|i| i.viewport().maximized.unwrap_or_default());
    Panel::top("patina_title_bar")
        .exact_size(HEIGHT)
        .frame(Frame::NONE.fill(p.bg_app))
        .show(root, |ui| {
            let bounds = ui.max_rect();
            let narrow = bounds.width() < 850.0;
            let brand_width = if narrow { 46.0 } else { 146.0 };
            let controls = BUTTON * 3.0;
            let mut menu_bounds = bounds;
            menu_bounds.min.x += brand_width;
            menu_bounds.max.x = (menu_bounds.min.x + 245.0).min(bounds.right() - controls - 48.0);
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
            let controls_x = bounds.right() - controls;
            let drag_rect = Rect::from_min_max(
                Pos2::new(menu_bounds.right(), bounds.top() + BORDER),
                Pos2::new(controls_x, bounds.bottom()),
            );
            let (title, dirty) = scene_title(studio);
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
                window_button(ui, rect, kind, theme)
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
                studio.request_close_window();
            }
            ui.painter().hline(
                bounds.x_range(),
                bounds.bottom() - 0.5,
                Stroke::new(1., p.border_default),
            );
        });
    if !maximized {
        resize(root);
    }
}

fn scene_title(studio: &StudioState) -> (String, bool) {
    if matches!(studio.modal, Some(StudioModal::StartScreen)) {
        return ("Projects".into(), false);
    }
    let project = studio.files.project_name.trim();
    let scene = studio.doc.name.trim();
    let name = if scene == project || project.is_empty() {
        scene.to_owned()
    } else {
        format!("{project}  /  {scene}")
    };
    (name, studio.has_any_unsaved_changes())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Minimize,
    Maximize,
    Restore,
    Close,
}

fn window_button(ui: &Ui, rect: Rect, action: Action, theme: StudioTheme) -> bool {
    let p = palette_for(theme);
    let label = match action {
        Action::Minimize => "Minimize",
        Action::Maximize => "Maximize",
        Action::Restore => "Restore window",
        Action::Close => "Close window",
    };
    let response = ui.interact(
        rect.shrink2(vec2(0., BORDER)),
        ui.scope_id().with(label),
        Sense::click(),
    );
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
        for width in [800., 1280.] {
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
