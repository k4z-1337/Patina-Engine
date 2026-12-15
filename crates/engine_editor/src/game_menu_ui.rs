//! Studio's Play draws the scene's game menu over the paused game. F1 opens it; every press and
//! typed value goes through [`StudioState::game_menu_act`], the shared pause host the exported
//! game drives, so pages, Back, kept values and cue reports match the game's.
use crate::state::{LogLevel, StudioState};
use egui::{Color32, Frame, Margin, Rect, RichText, Ui, vec2};
use engine_ui::accessibility::{Input, menu::Item};

enum Row {
    Button {
        key: String,
        label: String,
    },
    Field {
        key: String,
        label: String,
        value: String,
    },
    Caption(String),
}

/// Draws the open game menu centred in the viewport `rect`.
pub(super) fn draw(ui: &mut Ui, rect: Rect, studio: &mut StudioState) {
    let Some(menu) = studio.pie.as_ref().and_then(|p| p.game_menu.as_ref()) else {
        return;
    };
    if !menu.menu().is_open() {
        return;
    }
    let def = menu.menu().session().definition();
    let page = &def.pages[menu.menu().page()];
    let rgb = |[r, g, b]: [u8; 3]| Color32::from_rgb(r, g, b);
    let (ink, paper) = def.colors(false);
    let (ink, paper) = (rgb(ink), rgb(paper));
    let heading = page.heading.clone();
    let rows: Vec<Row> = page
        .items
        .iter()
        .map(|item| match item {
            Item::Button { id, label, .. } => Row::Button {
                key: id.clone(),
                label: label.clone(),
            },
            Item::TextInput { id, label, .. } => Row::Field {
                key: id.clone(),
                label: label.clone(),
                value: menu.value(id).unwrap_or_default().to_owned(),
            },
            Item::Caption { speaker, text, .. } => Row::Caption(format!("{speaker}: {text}")),
        })
        .collect();
    let mut action = None;
    let mut back = false;
    let size = vec2(
        (rect.width() - 48.0).clamp(240.0, 420.0),
        (rect.height() - 48.0).clamp(160.0, 360.0),
    );
    let area = Rect::from_center_size(rect.center(), size);
    ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
        Frame::popup(ui.style())
            .fill(paper)
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                ui.label(RichText::new(&heading).strong().size(16.0).color(ink));
                ui.add_space(6.0);
                for row in rows {
                    match row {
                        Row::Button { key, label } => {
                            if ui.button(label).clicked() {
                                action = Some((key, Input::Activate));
                            }
                        }
                        Row::Field { key, label, value } => {
                            ui.label(RichText::new(&label).color(ink));
                            let mut typed = value;
                            let field = egui::TextEdit::singleline(&mut typed).hint_text(label);
                            if ui.add(field).changed() {
                                action = Some((key, Input::SetValue { value: typed }));
                            }
                        }
                        Row::Caption(text) => {
                            ui.label(RichText::new(text).color(ink));
                        }
                    }
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    back = ui.button("Back").clicked();
                    ui.label(
                        RichText::new("F1: back · Esc: stop Play")
                            .small()
                            .color(ink),
                    );
                });
            });
    });
    if let Some((key, input)) = action
        && let Err(e) = studio.game_menu_act(&key, input)
    {
        studio.log(LogLevel::Warn, format!("Game menu: {e}"));
    }
    if back {
        studio.game_menu_back();
    }
}
