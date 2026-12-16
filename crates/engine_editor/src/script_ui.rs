//! Native `egui 0.37` + `AccessKit` UI for the **Patina Studio** Script Workspace (`T-21` S1):
//! - Inspector `+ Add behavior` (`Talking character`, `Toggle a marker`, `Empty script`, existing `.pscript`)
//! - Dual `Cards | Text` workspace sharing one `.pscript` buffer (`Outline | Problems` + `Help F1`)
//! - Blocked cold-Play diagnostic banner, inline `QuickFix` card, and `Preview: rev N · edited since` badge
//! - Offline `F1` manual with search, `do patina.show_dialogue(...)` call mapping, disposable `Run example`, and `Copy to project`.

use egui::accesskit::Role;
use egui::{
    Align, Color32, CornerRadius, FontFamily, FontId, Frame, Id, Key, Layout, Margin, Panel, Pos2,
    Rect, RichText, ScrollArea, Sense, Stroke, StrokeKind, TextEdit, Ui, WidgetInfo, vec2,
};
use engine_scene::{ProblemSeverity, SceneEntityId};
use engine_script::ast::MemberDecl;
use engine_script::{
    DiagnosticSeverity, EventCardGroup, ScriptCard, ScriptCardKind, ScriptValue, Span,
    action_card_caption,
};
use serde_json::{Value, json};

use crate::script_workspace::{
    BehaviorTemplateKind, ScriptDocument, ScriptLeftTab, ScriptViewMode, WorkspaceSurface,
};
use crate::state::{StudioState, UiMode, extract_xy};
use crate::theme::{PatinaPalette, paint_focus_ring, palette_for};
use crate::ui::StudioUiInteraction;
use crate::viewport_gpu::{AtlasUv, atlas_uvs};

pub(crate) fn diagnostic_style(
    severity: DiagnosticSeverity,
    p: &PatinaPalette,
) -> (&'static str, Color32) {
    match severity {
        DiagnosticSeverity::Error => ("error", p.error),
        DiagnosticSeverity::Warning => ("warning", p.warning),
    }
}

fn paint_thumb(ui: &Ui, rect: Rect, atlas_tex_id: egui::TextureId, uv: AtlasUv) {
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

fn owner_info(studio: &StudioState) -> (String, String, AtlasUv) {
    if let Some(ent_id) = studio.scripts.owner_entity.or(studio.selected_entity)
        && let Some(rec) = studio.doc.entity(ent_id)
        && let Ok(resolved) = rec.resolve_components(&studio.registry, &studio.prefabs)
    {
        let name = resolved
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
            .to_owned();
        let prefab = rec.prefab.as_deref().unwrap_or("custom");
        let uv = match prefab {
            "npc.ranger" => atlas_uvs::NPC_GUIDE,
            "npc.villager" | "player.spawn" => atlas_uvs::PLAYER_SOUTH,
            "prop.cottage" => atlas_uvs::COTTAGE,
            _ => atlas_uvs::OAK_TREE,
        };
        return (name, prefab.to_owned(), uv);
    }
    ("Rowan".to_owned(), "Guide".to_owned(), atlas_uvs::NPC_GUIDE)
}

fn script_val_display(v: &ScriptValue) -> String {
    match v {
        ScriptValue::Bool(b) => b.to_string(),
        ScriptValue::Int(n) => n.to_string(),
        ScriptValue::Text(s) => s.clone(),
        ScriptValue::Entity(id) => format!("#{id}"),
        ScriptValue::Tile([x, y]) => format!("[{x}, {y}]"),
        ScriptValue::Asset { path, .. } => path.clone(),
        ScriptValue::Void => String::new(),
    }
}

/// Renders the Behavior attachment & `Edit Script` section inside the Map Inspector panel!
pub fn draw_inspector_behavior_section(
    ui: &mut Ui,
    studio: &mut StudioState,
    entity_id: SceneEntityId,
    resolved: &std::collections::BTreeMap<String, Value>,
    entity_label: &str,
) {
    let p = palette_for(studio.theme);

    Frame::NONE
        .fill(p.bg_raised)
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0, p.border_default))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Behavior")
                        .strong()
                        .size(14.5)
                        .color(p.text_primary),
                );

                if let Some(beh_val) = resolved.get("patina.behavior") {
                    let err_cnt = studio.behavior_card(beh_val).errors;
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (badge_col, badge_txt) = if err_cnt > 0 {
                            (p.error, format!("{err_cnt} error"))
                        } else {
                            (p.accent_text, "Ready".to_owned())
                        };
                        ui.label(
                            RichText::new(badge_txt)
                                .size(12.0)
                                .strong()
                                .color(badge_col),
                        );
                    });
                }
            });

            if let Some(beh_val) = resolved.get("patina.behavior") {
                let card = studio.behavior_card(beh_val);
                let asset_path = card.asset;

                ui.add_space(4.0);
                ui.label(
                    RichText::new(&asset_path)
                        .monospace()
                        .size(12.5)
                        .color(p.copper),
                );
                ui.label(
                    RichText::new(format!(
                        "Owned by {entity_label} (#{}) · Dialogue goes to interacting player",
                        entity_id.0
                    ))
                    .size(12.0)
                    .color(p.text_secondary),
                );

                // Exposed script `param` overrides if any are declared on the compiled script!
                let exposed_params: Vec<(String, String, String)> = card
                    .params
                    .into_iter()
                    .map(|(sid, name, default)| (sid, name, script_val_display(&default)))
                    .collect();

                if !exposed_params.is_empty() {
                    ui.add_space(4.0);
                    for (sid, pname, def_lit) in exposed_params {
                        let cur_override = beh_val
                            .get("params")
                            .and_then(|m| m.get(&sid))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let mut edit_buf = if cur_override.is_empty() {
                            def_lit.trim_matches('"').to_owned()
                        } else {
                            cur_override
                        };
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(pname).size(12.5).color(p.text_secondary));
                            let resp =
                                ui.add(TextEdit::singleline(&mut edit_buf).desired_width(140.0));
                            if resp.changed() {
                                let mut params_obj = beh_val
                                    .get("params")
                                    .and_then(Value::as_object)
                                    .cloned()
                                    .unwrap_or_default();
                                params_obj.insert(sid, json!(edit_buf));
                                let _ = studio.set_entity_property(
                                    entity_id,
                                    "patina.behavior",
                                    "params",
                                    Value::Object(params_obj),
                                    None,
                                );
                            }
                        });
                    }
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let edit_btn = egui::Button::new(
                        RichText::new("Edit Script")
                            .strong()
                            .size(13.0)
                            .color(Color32::WHITE),
                    )
                    .fill(p.accent)
                    .min_size(vec2(108.0, 28.0));
                    let edit_resp = ui.add(edit_btn);
                    edit_resp.widget_info(|| {
                        WidgetInfo::labeled(Role::Button, true, format!("Edit script {asset_path}"))
                    });
                    paint_focus_ring(ui, &edit_resp, studio.theme);
                    if edit_resp
                        .on_hover_text("Open this `.pscript` behavior in the Script Workspace")
                        .clicked()
                    {
                        studio.open_script_for_entity(entity_id, &asset_path);
                    }

                    let detach_btn = ui.small_button(RichText::new("Remove").color(p.error));
                    detach_btn.widget_info(|| {
                        WidgetInfo::labeled(Role::Button, true, "Remove behavior from entity")
                    });
                    if detach_btn
                        .on_hover_text("Detach behavior from this entity (Undoable with Ctrl+Z)")
                        .clicked()
                    {
                        let _ = studio.detach_behavior_from_entity(entity_id);
                    }
                });
            } else {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Attach a Patina Script (`.pscript`) to respond when a player interacts.",
                    )
                    .size(12.5)
                    .color(p.text_secondary),
                );
                ui.add_space(6.0);

                ui.menu_button(
                    RichText::new("+ Add behavior")
                        .strong()
                        .size(13.0)
                        .color(p.accent_text),
                    |ui| {
                        ui.set_min_width(240.0);
                        ui.label(
                            RichText::new("STARTER TEMPLATES")
                                .size(11.0)
                                .strong()
                                .color(p.text_tertiary),
                        );
                        for tpl in BehaviorTemplateKind::ALL {
                            let btn = ui.button(
                                RichText::new(format!("{}  —  {}", tpl.label(), tpl.summary()))
                                    .size(12.5),
                            );
                            if btn.clicked() {
                                if let Ok(path) =
                                    studio.attach_behavior_template(entity_id, tpl, true)
                                {
                                    studio.open_script_for_entity(entity_id, &path);
                                }
                                ui.close();
                            }
                        }

                        let existing_paths: Vec<String> =
                            studio.scripts.drafts.documents.keys().cloned().collect();
                        if !existing_paths.is_empty() {
                            ui.separator();
                            ui.label(
                                RichText::new("EXISTING PROJECT SCRIPTS")
                                    .size(11.0)
                                    .strong()
                                    .color(p.text_tertiary),
                            );
                            for path in existing_paths {
                                if ui
                                    .button(RichText::new(&path).monospace().size(12.5))
                                    .clicked()
                                {
                                    if studio.attach_existing_behavior(entity_id, &path).is_ok() {
                                        studio.open_script_for_entity(entity_id, &path);
                                    }
                                    ui.close();
                                }
                            }
                        }
                    },
                );
            }
        });

    ui.add_space(8.0);
}

/// Renders the Document Header Bar when `studio.scripts.surface == WorkspaceSurface::Script`.
pub fn draw_script_document_header(
    root_ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    compact_width: bool,
) {
    let p = palette_for(studio.theme);
    let header_frame = Frame::NONE
        .fill(p.bg_panel)
        .inner_margin(Margin::symmetric(14, 8))
        .stroke(Stroke::new(1.0, p.border_subtle));

    let active_path = studio
        .scripts
        .active_script
        .clone()
        .unwrap_or_else(|| "behaviors/guide.pscript".to_owned());
    let file_title = active_path
        .rsplit('/')
        .next()
        .unwrap_or(&active_path)
        .to_owned();
    let is_draft_dirty =
        studio.scripts.active_doc().is_some_and(|d| d.is_dirty()) || studio.undo.is_dirty();
    let cur_draft_rev = studio.scripts.active_doc().map_or(1, |d| d.draft_rev);
    let script_err_count: usize = studio
        .scripts
        .drafts
        .documents
        .values()
        .map(|d| d.error_count())
        .sum();
    let scene_err_count = studio
        .problems
        .iter()
        .filter(|pr| pr.severity == ProblemSeverity::Error)
        .count();
    let script_warnings = studio
        .scripts
        .drafts
        .documents
        .values()
        .flat_map(|doc| &doc.compile.diagnostics)
        .filter(|d| d.severity == DiagnosticSeverity::Warning)
        .count();
    let warn_count = script_warnings
        + studio
            .problems
            .iter()
            .filter(|pr| pr.severity == ProblemSeverity::Warning)
            .count();
    let total_err = script_err_count + scene_err_count;
    let (owner_name, _, _) = owner_info(studio);

    Panel::top("patina_doc_header")
        .exact_size(if compact_width { 64.0 } else { 56.0 })
        .frame(header_frame)
        .show(root_ui, |ui| {
            ui.horizontal_centered(|ui| {
                // `<- Map` back button (`docs/studio-design/script-editor-dark.png`)
                let back_btn = egui::Button::new(
                    RichText::new("<- Map")
                        .strong()
                        .size(13.0)
                        .color(p.text_primary),
                )
                .fill(p.bg_raised)
                .stroke(Stroke::new(1.0, p.border_default))
                .min_size(vec2(72.0, 34.0));
                let back_resp = ui.add(back_btn);
                back_resp.widget_info(|| {
                    WidgetInfo::labeled(Role::Button, true, "Return to Map workspace")
                });
                paint_focus_ring(ui, &back_resp, studio.theme);
                if back_resp
                    .on_hover_text("Return to the Map viewport (preserves script draft & undo)")
                    .clicked()
                {
                    studio.activate_open_tab(0);
                    studio.scripts.surface = WorkspaceSurface::Map;
                }

                ui.add_space(6.0);

                // Rounded copper `.pscript` document icon badge
                let (icon_rect, _) = ui.allocate_exact_size(vec2(36.0, 36.0), Sense::hover());
                ui.painter().rect_filled(
                    icon_rect,
                    CornerRadius::same(8),
                    Color32::from_rgba_unmultiplied(p.copper.r(), p.copper.g(), p.copper.b(), 36),
                );
                ui.painter().rect_stroke(
                    icon_rect,
                    CornerRadius::same(8),
                    Stroke::new(1.0, p.copper),
                    StrokeKind::Inside,
                );
                ui.painter().text(
                    icon_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "{ }",
                    FontId::monospace(13.5),
                    p.copper,
                );

                ui.add_space(4.0);

                // Right-aligned controls first so center/left never clip!
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    // Primary Play (F5) / Stop (Esc) button
                    let is_playing = studio.pie.is_some();
                    let (btn_fill, btn_stroke, label_txt, a11y_lbl) = if is_playing {
                        (
                            p.bg_raised,
                            Stroke::new(1.5, p.warning),
                            "Stop  Esc",
                            "Stop Play Preview (Escape)",
                        )
                    } else {
                        (
                            p.copper,
                            Stroke::new(1.0, p.copper),
                            "Play  F5",
                            "Play Scene & Script Preview (F5)",
                        )
                    };
                    let play_btn =
                        egui::Button::new(RichText::new(label_txt).strong().size(14.0).color(
                            if is_playing {
                                p.text_primary
                            } else {
                                Color32::from_rgb(20, 14, 10)
                            },
                        ))
                        .fill(btn_fill)
                        .stroke(btn_stroke)
                        .corner_radius(CornerRadius::same(8))
                        .min_size(vec2(if compact_width { 96.0 } else { 108.0 }, 36.0));
                    let play_resp = ui.add(play_btn);
                    play_resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, a11y_lbl));
                    paint_focus_ring(ui, &play_resp, studio.theme);
                    if play_resp.clicked() {
                        if is_playing {
                            studio.stop_play();
                        } else {
                            ui_state.focused_before_play = ctx.memory(|m| m.focused());
                            let _ = studio.start_play();
                        }
                    }

                    ui.add_space(6.0);

                    // Running revision pill when preview is active (`Preview: rev N · edited since`)
                    if let Some(ref pie) = studio.pie {
                        let running_rev = pie
                            .running_script_revs
                            .get(&active_path)
                            .copied()
                            .unwrap_or(cur_draft_rev);
                        let rev_text = if running_rev != cur_draft_rev {
                            format!("Preview: rev {running_rev} · edited since")
                        } else {
                            format!("Preview: rev {running_rev}")
                        };
                        Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(
                                p.copper.r(),
                                p.copper.g(),
                                p.copper.b(),
                                32,
                            ))
                            .corner_radius(CornerRadius::same(7))
                            .stroke(Stroke::new(1.0, p.copper))
                            .inner_margin(Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(rev_text).size(12.5).strong().color(p.copper),
                                );
                            });
                        ui.add_space(6.0);
                    }

                    // Problems pill (`Problems  1  2` or quiet `Problems  0`)
                    let (prob_col, prob_label) = if total_err > 0 {
                        (
                            p.error,
                            if warn_count > 0 {
                                format!("Problems  {total_err} · {warn_count}")
                            } else {
                                format!("Problems  {total_err}")
                            },
                        )
                    } else if warn_count > 0 {
                        (p.warning, format!("Problems  {warn_count}"))
                    } else {
                        (p.text_secondary, "Problems  0".to_owned())
                    };
                    let prob_btn = egui::Button::new(
                        RichText::new(&prob_label)
                            .strong()
                            .size(13.0)
                            .color(prob_col),
                    )
                    .fill(p.bg_raised)
                    .stroke(Stroke::new(
                        1.0,
                        if total_err + warn_count > 0 {
                            prob_col
                        } else {
                            p.border_default
                        },
                    ))
                    .min_size(vec2(106.0, 34.0));
                    let prob_resp = ui.add(prob_btn);
                    prob_resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &prob_label));
                    paint_focus_ring(ui, &prob_resp, studio.theme);
                    if prob_resp.clicked() {
                        studio.scripts.left_tab = ScriptLeftTab::Problems;
                    }

                    if !compact_width {
                        ui.add_space(6.0);
                        Frame::NONE
                            .fill(p.bg_sunken)
                            .corner_radius(CornerRadius::same(7))
                            .stroke(Stroke::new(1.0, p.border_default))
                            .inner_margin(Margin::same(3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    for (mode, title) in
                                        [(UiMode::Advanced, "Advanced"), (UiMode::Simple, "Simple")]
                                    {
                                        let active = studio.ui_mode == mode;
                                        let btn = egui::Button::new(
                                            RichText::new(title).size(12.5).color(if active {
                                                p.text_primary
                                            } else {
                                                p.text_secondary
                                            }),
                                        )
                                        .fill(if active {
                                            p.bg_raised
                                        } else {
                                            Color32::TRANSPARENT
                                        })
                                        .stroke(Stroke::NONE)
                                        .corner_radius(CornerRadius::same(5));
                                        if ui.add(btn).clicked() {
                                            studio.ui_mode = mode;
                                        }
                                    }
                                });
                            });
                    }

                    ui.add_space(10.0);

                    // `[ Cards | Text ]` dual-view toggle!
                    Frame::NONE
                        .fill(p.bg_sunken)
                        .corner_radius(CornerRadius::same(7))
                        .stroke(Stroke::new(1.0, p.border_default))
                        .inner_margin(Margin::same(3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                // Inside right-to-left container, emit Text then Cards so screen order is [Cards | Text]!
                                for (vmode, label, a11y) in [
                                    (
                                        ScriptViewMode::Text,
                                        "</> Text",
                                        "Text code view for .pscript",
                                    ),
                                    (
                                        ScriptViewMode::Cards,
                                        "Cards",
                                        "Visual event cards view for .pscript",
                                    ),
                                ] {
                                    let selected = studio.scripts.view_mode == vmode;
                                    let btn = egui::Button::new(
                                        RichText::new(label).strong().size(13.0).color(
                                            if selected {
                                                p.accent_text
                                            } else {
                                                p.text_secondary
                                            },
                                        ),
                                    )
                                    .fill(if selected {
                                        p.bg_selected
                                    } else {
                                        Color32::TRANSPARENT
                                    })
                                    .stroke(if selected {
                                        Stroke::new(1.0, p.accent)
                                    } else {
                                        Stroke::NONE
                                    })
                                    .corner_radius(CornerRadius::same(5))
                                    .min_size(vec2(72.0, 28.0));
                                    let r = ui.add(btn);
                                    r.widget_info(|| {
                                        WidgetInfo::selected(Role::Tab, true, selected, a11y)
                                    });
                                    paint_focus_ring(ui, &r, studio.theme);
                                    if r.clicked() {
                                        studio.scripts.view_mode = vmode;
                                    }
                                }
                            });
                        });

                    // Left-aligned title + `• Draft` chip + attached breadcrumb
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(&file_title)
                                        .strong()
                                        .size(if compact_width { 15.5 } else { 18.0 })
                                        .color(p.text_primary),
                                );
                                if is_draft_dirty {
                                    Frame::NONE
                                        .fill(Color32::from_rgba_unmultiplied(
                                            p.copper.r(),
                                            p.copper.g(),
                                            p.copper.b(),
                                            38,
                                        ))
                                        .corner_radius(CornerRadius::same(5))
                                        .inner_margin(Margin::symmetric(6, 2))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new("• Draft")
                                                    .size(11.5)
                                                    .strong()
                                                    .color(p.copper),
                                            );
                                        });
                                }
                            });
                            if !compact_width {
                                ui.label(
                                    RichText::new(format!(
                                        "{} / attached to {} in {}",
                                        active_path, owner_name, studio.doc.name
                                    ))
                                    .size(11.5)
                                    .color(p.text_tertiary),
                                );
                            }
                        });
                    });
                });
            });
        });
}

/// Draws the secondary toolbar, left `Outline | Problems` (or `Files`) sidebar, right `Help (F1)` manual,
/// and central `Cards | Text` editor when `studio.scripts.surface == WorkspaceSurface::Script`.
pub fn draw_script_workspace(
    root_ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &StudioUiInteraction,
    atlas_tex_id: egui::TextureId,
    compact_width: bool,
) {
    // Handle Script Workspace keyboard shortcuts (`F8` next problem, `Ctrl+F` find, `Enter` on focused quickfix).
    handle_script_shortcuts(ctx, studio);

    draw_script_secondary_toolbar(root_ui, studio, compact_width);

    let help_visible = studio.scripts.help_visible(compact_width);
    if !studio.focus_map_view && !(compact_width && help_visible) {
        draw_script_left_sidebar(root_ui, ctx, studio, ui_state, atlas_tex_id, compact_width);
    }
    if help_visible && !studio.focus_map_view {
        draw_offline_help_panel(root_ui, studio, atlas_tex_id, compact_width);
    }

    draw_script_central_canvas(root_ui, ctx, studio);
}

fn help_return_focus_id() -> Id {
    Id::unique("patina_script_help_return_focus")
}

pub(crate) fn help_search_input_id() -> Id {
    Id::unique("patina_script_help_search_input")
}

/// The full Script Workspace's text box.
fn script_text_box_id() -> Id {
    Id::unique("patina_pscript_text_editor")
}

/// The split pane's text box.
pub(crate) fn split_script_text_box_id() -> Id {
    Id::unique("patina_split_pscript_text_editor")
}

/// What a script box (or group of Cards line boxes) last showed: the copy of the script and its
/// revision.
fn shown_key(boxes: Id) -> Id {
    boxes.with("patina_shown_script_copy")
}

/// How a box must catch up with `doc` before it is drawn.
enum CatchUp {
    /// It shows this copy at this revision, or its own edit made it.
    Nothing,
    /// Another copy (another script, one of another project or loaded again, or this one
    /// after a Discard): start afresh.
    Restart,
    /// The same copy changed by something other than the box: an agent's edit, Undo or Redo,
    /// a quick fix, a card or a Replace All. Its own undo history would put back text from
    /// before that change, so it is dropped; the cursor stays.
    ForgetUndo,
}

fn catch_up(ctx: &egui::Context, boxes: Id, doc: &ScriptDocument) -> CatchUp {
    ctx.data_mut(|d| {
        let now = (doc.copy_id(), doc.draft_rev);
        let was = d.get_temp::<(u64, u64)>(shown_key(boxes));
        d.insert_temp(shown_key(boxes), now);
        match was {
            Some(was) if was == now => CatchUp::Nothing,
            Some((copy, _)) if copy == now.0 => CatchUp::ForgetUndo,
            _ => CatchUp::Restart,
        }
    })
}

/// Records that the box (or group of line boxes) `boxes` made the revision `doc` is now at,
/// so its own edit keeps its undo and redo ([`start_script_box_for`]).
pub(crate) fn script_box_made(ctx: &egui::Context, boxes: Id, doc: Option<&ScriptDocument>) {
    if let Some(doc) = doc {
        ctx.data_mut(|d| d.insert_temp(shown_key(boxes), (doc.copy_id(), doc.draft_rev)));
    }
}

/// Drops the undo history of the text box `id`, keeping its cursor.
fn forget_undo(ctx: &egui::Context, id: Id) {
    if let Some(mut state) = egui::text_edit::TextEditState::load(ctx, id) {
        state.clear_undoer();
        state.store(ctx, id);
    }
}

/// Starts the script text box `box_id` as a fresh session's when it is about to show another
/// copy of a script than it last showed: another script, one of another project or loaded
/// again, or the same script after a Discard. egui keeps one state per box, undo history
/// included, so without this Ctrl+Z in the box could put text from the script shown before, or
/// the discarded text, into this one, as an unsaved draft. When the same copy was changed by
/// anything but the box ([`script_box_made`]), such as an agent sharing the map, its undo
/// history is dropped, so Ctrl+Z in it cannot put back what that change replaced. Its own edits
/// keep their undo and redo.
pub(crate) fn start_script_box_for(ctx: &egui::Context, box_id: Id, doc: &ScriptDocument) {
    match catch_up(ctx, box_id, doc) {
        CatchUp::Nothing => {}
        CatchUp::Restart => ctx.data_mut(|d| d.remove::<egui::text_edit::TextEditState>(box_id)),
        CatchUp::ForgetUndo => forget_undo(ctx, box_id),
    }
}

/// The full Script Workspace's Cards view, whose Say and Dialogue line boxes start afresh
/// together (see [`start_line_boxes_for`]).
pub(crate) fn cards_line_boxes_id() -> Id {
    Id::unique("patina_cards_line_boxes")
}

/// The split pane's Cards view beside the map, as [`cards_line_boxes_id`].
pub(crate) fn split_cards_line_boxes_id() -> Id {
    Id::unique("patina_split_cards_line_boxes")
}

/// Starts the Cards-view line boxes of `group` (the Say and Dialogue boxes it drew, as
/// [`note_line_box`] recorded them) as a fresh session's when the group is about to show another
/// copy of a script than it last showed, as [`start_script_box_for`] does for a script text box.
/// Those boxes take their egui ids from their place in the layout or the line's byte offset, so
/// without this Ctrl+Z in one could put a line of the script shown before into this one, as an
/// unsaved draft. While it shows the same copy, their edits keep their undo and redo.
pub(crate) fn start_line_boxes_for(ctx: &egui::Context, group: Id, doc: &ScriptDocument) {
    let drawn = group.with("patina_drawn_line_boxes");
    match catch_up(ctx, group, doc) {
        CatchUp::Nothing => {}
        CatchUp::Restart => ctx.data_mut(|d| {
            for id in d.get_temp::<Vec<Id>>(drawn).unwrap_or_default() {
                d.remove::<egui::text_edit::TextEditState>(id);
            }
            d.insert_temp(drawn, Vec::<Id>::new());
        }),
        CatchUp::ForgetUndo => {
            for id in ctx.data(|d| d.get_temp::<Vec<Id>>(drawn).unwrap_or_default()) {
                forget_undo(ctx, id);
            }
        }
    }
}

/// Records that `group` drew the line box `id`, for [`start_line_boxes_for`].
pub(crate) fn note_line_box(ctx: &egui::Context, group: Id, id: Id) {
    ctx.data_mut(|d| {
        let drawn = d.get_temp_mut_or_default::<Vec<Id>>(group.with("patina_drawn_line_boxes"));
        if !drawn.contains(&id) {
            drawn.push(id);
        }
    });
}

fn remember_editor_focus(response: &egui::Response) {
    if response.has_focus() {
        response
            .ctx
            .data_mut(|d| d.insert_temp(help_return_focus_id(), Some(response.id)));
    }
}

fn close_help(ctx: &egui::Context, studio: &mut StudioState) {
    studio.scripts.set_help_open(false);
    if let Some(id) = ctx
        .data_mut(|d| d.remove_temp::<Option<Id>>(help_return_focus_id()))
        .flatten()
    {
        ctx.memory_mut(|m| m.request_focus(id));
    }
}

pub(crate) fn toggle_help(ctx: &egui::Context, studio: &mut StudioState, compact_width: bool) {
    if studio.scripts.help_visible(compact_width) {
        close_help(ctx, studio);
    } else {
        studio.scripts.set_help_open(true);
    }
}

fn handle_script_shortcuts(ctx: &egui::Context, studio: &mut StudioState) {
    if studio.modal.is_some() || studio.command_palette_open {
        return;
    }
    let (f8, ctrl_f, ctrl_dot) = ctx.input(|i| {
        (
            i.key_pressed(Key::F8),
            i.modifiers.command && !i.modifiers.shift && i.key_pressed(Key::F),
            i.modifiers.command && i.key_pressed(Key::Period),
        )
    });
    if ctrl_f {
        studio.scripts.find_open = !studio.scripts.find_open;
    }
    if f8
        && let Some(doc) = studio.scripts.active_doc()
        && !doc.compile.diagnostics.is_empty()
    {
        let next = studio
            .scripts
            .selected_diagnostic
            .map_or(0, |idx| (idx + 1) % doc.compile.diagnostics.len());
        let sp = doc.compile.diagnostics[next].span;
        studio.scripts.selected_diagnostic = Some(next);
        studio.scripts.selected_span = Some(sp);
        if studio.scripts.view_mode == ScriptViewMode::Text {
            studio.scripts.reveal_span_in_text = Some(sp);
        }
    }
    if ctrl_dot {
        studio.apply_selected_script_quick_fix();
    }
}

fn draw_script_secondary_toolbar(root_ui: &mut Ui, studio: &mut StudioState, compact_width: bool) {
    let p = palette_for(studio.theme);
    let bar_frame = Frame::NONE
        .fill(p.bg_panel)
        .inner_margin(Margin::symmetric(12, 5))
        .stroke(Stroke::new(1.0, p.border_subtle));

    let (undo_len, redo_len, err_cnt, cur_rev) =
        studio.scripts.active_doc().map_or((0, 0, 0, 1), |d| {
            (d.undo_len(), d.redo_len(), d.error_count(), d.draft_rev)
        });
    let total_probs = studio
        .scripts
        .active_doc()
        .map_or(0, |d| d.compile.diagnostics.len())
        + studio.problems.len();
    let active_path = studio.scripts.active_script.clone().unwrap_or_default();

    Panel::top("patina_script_subtoolbar")
        .exact_size(38.0)
        .frame(bar_frame)
        .show(root_ui, |ui| {
            ui.horizontal_centered(|ui| {
                // Left sidebar tabs (`Outline` | `Problems N`)
                for (ltab, title) in [
                    (ScriptLeftTab::Outline, "Outline".to_owned()),
                    (ScriptLeftTab::Problems, format!("Problems  {total_probs}")),
                ] {
                    let active = studio.files.rail_mode
                        == crate::project_files::LeftRailMode::MapTools
                        && studio.scripts.left_tab == ltab;
                    let btn = egui::Button::new(RichText::new(&title).strong().size(12.5).color(
                        if active {
                            p.accent_text
                        } else {
                            p.text_secondary
                        },
                    ))
                    .fill(if active {
                        p.bg_selected
                    } else {
                        Color32::TRANSPARENT
                    })
                    .stroke(if active {
                        Stroke::new(1.0, p.accent)
                    } else {
                        Stroke::NONE
                    })
                    .corner_radius(CornerRadius::same(6));
                    let r = ui.add(btn);
                    r.widget_info(|| WidgetInfo::selected(Role::Tab, true, active, &title));
                    paint_focus_ring(ui, &r, studio.theme);
                    if r.clicked() {
                        studio.files.rail_mode = crate::project_files::LeftRailMode::MapTools;
                        studio.scripts.left_tab = ltab;
                    }
                }

                ui.separator();

                // Script buffer Undo / Redo + Find
                let u_resp = ui.add_enabled(
                    undo_len > 0,
                    egui::Button::new(RichText::new("Undo").size(12.5)),
                );
                u_resp.widget_info(|| {
                    WidgetInfo::labeled(Role::Button, undo_len > 0, "Undo script edit (Ctrl+Z)")
                });
                paint_focus_ring(ui, &u_resp, studio.theme);
                if u_resp.on_hover_text("Undo script edit (Ctrl+Z)").clicked() {
                    let _ = studio.undo_script();
                }

                let r_resp = ui.add_enabled(
                    redo_len > 0,
                    egui::Button::new(RichText::new("Redo").size(12.5)),
                );
                r_resp.widget_info(|| {
                    WidgetInfo::labeled(Role::Button, redo_len > 0, "Redo script edit (Ctrl+Y)")
                });
                paint_focus_ring(ui, &r_resp, studio.theme);
                if r_resp.on_hover_text("Redo script edit (Ctrl+Y)").clicked() {
                    let _ = studio.redo_script();
                }

                let f_resp = ui.selectable_label(studio.scripts.find_open, "Find");
                paint_focus_ring(ui, &f_resp, studio.theme);
                if f_resp
                    .on_hover_text("Find & Replace in script (Ctrl+F)")
                    .clicked()
                {
                    studio.scripts.find_open = !studio.scripts.find_open;
                }

                ui.add_space(6.0);

                // Status chips (`Draft has 1 error` / `Ready`, `No preview running` / `Preview keeps rev N...`)
                if err_cnt > 0 {
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(150, 36, 36, 55))
                        .corner_radius(CornerRadius::same(6))
                        .stroke(Stroke::new(1.0, p.error))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "! Draft has {err_cnt} {}",
                                    if err_cnt == 1 { "error" } else { "errors" }
                                ))
                                .size(12.0)
                                .strong()
                                .color(p.error),
                            );
                        });
                } else {
                    Frame::NONE
                        .fill(p.bg_selected)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("• Ready (rev {cur_rev})"))
                                    .size(12.0)
                                    .color(p.accent_text),
                            );
                        });
                }

                if !compact_width {
                    let preview_note = if let Some(ref pie) = studio.pie {
                        let rrev = pie
                            .running_script_revs
                            .get(&active_path)
                            .copied()
                            .unwrap_or(cur_rev);
                        if err_cnt > 0 {
                            format!("Preview keeps rev {rrev} until the draft builds")
                        } else {
                            format!("Preview running rev {rrev}")
                        }
                    } else {
                        "No preview running".to_owned()
                    };
                    Frame::NONE
                        .fill(p.bg_raised)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(preview_note)
                                    .size(12.0)
                                    .color(p.text_secondary),
                            );
                        });
                }

                // Right-aligned Font Size (`- 15 px +`) and `Help F1` button!
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let help_btn =
                        egui::Button::new(RichText::new("Help  F1").strong().size(12.5).color(
                            if studio.scripts.help_visible(compact_width) {
                                p.accent_text
                            } else {
                                p.text_primary
                            },
                        ))
                        .fill(if studio.scripts.help_visible(compact_width) {
                            p.bg_selected
                        } else {
                            p.bg_raised
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if studio.scripts.help_visible(compact_width) {
                                p.accent
                            } else {
                                p.border_default
                            },
                        ))
                        .corner_radius(CornerRadius::same(6));
                    let h_resp = ui.add(help_btn);
                    h_resp.widget_info(|| {
                        WidgetInfo::selected(
                            Role::Button,
                            true,
                            studio.scripts.help_visible(compact_width),
                            "Toggle offline Patina Script Help manual (F1)",
                        )
                    });
                    paint_focus_ring(ui, &h_resp, studio.theme);
                    if h_resp.clicked() {
                        toggle_help(ui.ctx(), studio, compact_width);
                    }

                    ui.add_space(6.0);
                    if ui
                        .small_button("+")
                        .on_hover_text("Increase script font size")
                        .clicked()
                    {
                        studio.scripts.font_size_px =
                            (studio.scripts.font_size_px + 1.0).clamp(12.0, 22.0);
                    }
                    ui.label(
                        RichText::new(format!("{:.0} px", studio.scripts.font_size_px))
                            .size(12.0)
                            .strong()
                            .color(p.text_primary),
                    );
                    if ui
                        .small_button("−")
                        .on_hover_text("Decrease script font size")
                        .clicked()
                    {
                        studio.scripts.font_size_px =
                            (studio.scripts.font_size_px - 1.0).clamp(12.0, 22.0);
                    }
                });
            });
        });
}

fn draw_script_left_sidebar(
    root_ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &StudioUiInteraction,
    atlas_tex_id: egui::TextureId,
    compact_width: bool,
) {
    let p = palette_for(studio.theme);
    let side_frame = Frame::NONE
        .fill(p.bg_panel)
        .inner_margin(Margin::symmetric(10, 10))
        .stroke(Stroke::new(1.0, p.border_subtle));

    Panel::left("patina_script_left_sidebar")
        .default_size(if compact_width { 225.0 } else { 268.0 })
        .min_size(195.0)
        .max_size(360.0)
        .frame(side_frame)
        .show(root_ui, |ui| {
            if studio.files.rail_mode == crate::project_files::LeftRailMode::Files {
                crate::files_ui::draw_files_panel_contents(ui, ctx, studio, ui_state);
            } else {
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match studio.scripts.left_tab {
                        ScriptLeftTab::Outline => draw_script_outline_tab(ui, studio, atlas_tex_id),
                        ScriptLeftTab::Problems => draw_script_problems_tab(ui, studio),
                    });
            }
        });
}

fn draw_script_outline_tab(ui: &mut Ui, studio: &mut StudioState, atlas_tex_id: egui::TextureId) {
    let p = palette_for(studio.theme);
    let (owner_name, owner_kind, owner_uv) = owner_info(studio);

    // Owner card (`Rowan · Guide · Meadowbrook` + `[Show]`)
    Frame::NONE
        .fill(p.bg_raised)
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0, p.border_default))
        .inner_margin(Margin::symmetric(8, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (port_rect, _) = ui.allocate_exact_size(vec2(36.0, 36.0), Sense::hover());
                ui.painter().rect_filled(
                    port_rect,
                    CornerRadius::same(6),
                    Color32::from_rgb(169, 216, 108),
                );
                paint_thumb(ui, port_rect.shrink(2.0), atlas_tex_id, owner_uv);

                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new(&owner_name)
                            .strong()
                            .size(14.0)
                            .color(p.text_primary),
                    );
                    ui.label(
                        RichText::new(format!("{owner_kind} · {}", studio.doc.name))
                            .size(11.5)
                            .color(p.text_secondary),
                    );
                    let show_btn =
                        ui.small_button(RichText::new("Show on Map").color(p.accent_text));
                    if show_btn
                        .on_hover_text("Show and frame this character on the Map")
                        .clicked()
                    {
                        if let Some(eid) = studio.scripts.owner_entity.or(studio.selected_entity) {
                            studio.selected_entity = Some(eid);
                            if let Some(rec) = studio.doc.entity(eid)
                                && let Ok(res) =
                                    rec.resolve_components(&studio.registry, &studio.prefabs)
                            {
                                studio.focus_camera(extract_xy(&res));
                            }
                        }
                        studio.scripts.surface = WorkspaceSurface::Map;
                    }
                });
            });
        });

    ui.add_space(10.0);

    let (params_list, states_list, events_list, procs_list) = if let Some(doc) =
        studio.scripts.active_doc()
    {
        let mut params = Vec::new();
        let mut states = Vec::new();
        let mut events = Vec::new();
        let mut procs = Vec::new();
        if let Some(ref ast) = doc.compile.ast {
            for m in &ast.object.members {
                match m {
                    MemberDecl::Param(f) => {
                        params.push((f.name.clone(), f.ty.display_name(), f.span))
                    }
                    MemberDecl::State(f) => {
                        states.push((f.name.clone(), f.ty.display_name(), f.span))
                    }
                    MemberDecl::Handler(h) => {
                        let pnames: Vec<&str> = h.params.iter().map(|(n, _)| n.as_str()).collect();
                        events.push((format!("on {}({})", h.trigger, pnames.join(", ")), h.span));
                    }
                    MemberDecl::Proc(pr) => {
                        let pnames: Vec<&str> =
                            pr.params.iter().map(|tp| tp.name.as_str()).collect();
                        let has_err = doc.compile.diagnostics.iter().any(|d| {
                            d.severity == DiagnosticSeverity::Error
                                && d.span.line >= pr.span.line
                                && d.span.line <= pr.span.end_line
                        });
                        procs.push((
                            format!("{}({})", pr.name, pnames.join(", ")),
                            pr.span,
                            has_err,
                        ));
                    }
                    _ => {}
                }
            }
        }
        (params, states, events, procs)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    if !params_list.is_empty() {
        ui.label(
            RichText::new("PARAMETERS · set per character")
                .size(11.0)
                .strong()
                .color(p.text_tertiary),
        );
        for (name, ty, sp) in params_list {
            ui.horizontal(|ui| {
                if ui
                    .selectable_label(studio.scripts.selected_span == Some(sp), &name)
                    .clicked()
                {
                    studio.scripts.selected_span = Some(sp);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(RichText::new(ty).size(11.5).color(p.text_tertiary));
                });
            });
        }
        ui.add_space(8.0);
    }

    ui.label(
        RichText::new("STATE · remembered")
            .size(11.0)
            .strong()
            .color(p.text_tertiary),
    );
    if states_list.is_empty() {
        ui.label(RichText::new("None yet").size(12.0).color(p.text_disabled));
    } else {
        for (name, ty, sp) in states_list {
            ui.horizontal(|ui| {
                if ui
                    .selectable_label(studio.scripts.selected_span == Some(sp), &name)
                    .clicked()
                {
                    studio.scripts.selected_span = Some(sp);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(RichText::new(ty).size(11.5).color(p.text_tertiary));
                });
            });
        }
    }
    ui.add_space(8.0);

    ui.label(
        RichText::new("EVENTS")
            .size(11.0)
            .strong()
            .color(p.text_tertiary),
    );
    for (sig, sp) in events_list {
        let sel = studio.scripts.selected_span == Some(sp);
        Frame::NONE
            .fill(if sel {
                p.bg_selected
            } else {
                Color32::TRANSPARENT
            })
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(6, 4))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(
                            sel,
                            RichText::new(&sig).strong().size(12.5).color(p.accent_text),
                        )
                        .clicked()
                    {
                        studio.scripts.selected_span = Some(sp);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("line {}", sp.line))
                                .size(11.5)
                                .color(p.text_tertiary),
                        );
                    });
                });
            });
    }

    if !procs_list.is_empty() {
        ui.add_space(8.0);
        ui.label(
            RichText::new("PROCEDURES")
                .size(11.0)
                .strong()
                .color(p.text_tertiary),
        );
        for (sig, sp, has_err) in procs_list {
            ui.horizontal(|ui| {
                let lbl = if has_err {
                    format!("{sig}  •")
                } else {
                    sig.clone()
                };
                if ui
                    .selectable_label(
                        studio.scripts.selected_span == Some(sp),
                        RichText::new(lbl).size(12.5).color(if has_err {
                            p.error
                        } else {
                            p.text_primary
                        }),
                    )
                    .clicked()
                {
                    studio.scripts.selected_span = Some(sp);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("line {}", sp.line))
                            .size(11.5)
                            .color(p.text_tertiary),
                    );
                });
            });
        }
    }

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(6.0);

    // Starter snippets (`+ say`, `+ if ... else`, `+ after ... ticks`)
    ui.label(
        RichText::new("Starter snippets")
            .strong()
            .size(12.5)
            .color(p.text_primary),
    );
    ui.add_space(4.0);
    let mut snippet_to_insert = None;
    ui.horizontal_wrapped(|ui| {
        use engine_script::drafts::Snippet;
        for (label, snippet) in [
            ("+ say", Snippet::Say),
            ("+ if ... else", Snippet::IfElse),
            ("+ after ... ticks", Snippet::AfterTicks),
        ] {
            if ui.button(label).clicked() {
                snippet_to_insert = Some(snippet);
            }
        }
    });
    if let Some(snippet) = snippet_to_insert {
        studio.insert_snippet_into_active_script(snippet);
    }
    ui.add_space(4.0);
    ui.label(
        RichText::new("Every snippet is also a card in the Cards view.")
            .size(11.5)
            .color(p.text_tertiary),
    );
}

fn draw_script_problems_tab(ui: &mut Ui, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    let active_file = studio
        .scripts
        .active_script
        .as_deref()
        .and_then(|s| s.rsplit('/').next())
        .unwrap_or("guide.pscript")
        .to_owned();

    let script_diags: Vec<_> = studio
        .scripts
        .active_doc()
        .map(|d| {
            d.compile
                .diagnostics
                .iter()
                .enumerate()
                .map(|(i, diag)| {
                    (
                        i,
                        diag.title.clone(),
                        diag.code.clone(),
                        diag.severity,
                        diag.span,
                        diag.quick_fix.is_some(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();

    let errors = studio
        .scripts
        .active_doc()
        .map_or(0, ScriptDocument::error_count);
    let warnings = script_diags.len() - errors;
    if errors > 0 {
        ui.label(
            RichText::new(format!("ERRORS · {errors} · block Play"))
                .size(11.0)
                .strong()
                .color(p.error),
        );
    }
    if warnings > 0 {
        ui.label(
            RichText::new(format!("WARNINGS · {warnings} · nonblocking"))
                .size(11.0)
                .strong()
                .color(p.warning),
        );
    }
    ui.add_space(4.0);

    if script_diags.is_empty() {
        ui.label(
            RichText::new("No script errors — ready for Play (F5).")
                .size(12.5)
                .color(p.text_secondary),
        );
    } else {
        let mut apply_idx = None;
        for (idx, title, code, severity, span, has_qf) in script_diags {
            let (label, color) = diagnostic_style(severity, p);
            let selected = studio.scripts.selected_diagnostic == Some(idx);
            Frame::NONE
                .fill(if selected { p.bg_selected } else { p.bg_raised })
                .corner_radius(CornerRadius::same(7))
                .stroke(Stroke::new(1.0, if selected { p.accent } else { color }))
                .inner_margin(Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    let resp = ui.selectable_label(
                        selected,
                        RichText::new(format!("! {title}"))
                            .strong()
                            .size(12.5)
                            .color(p.text_primary),
                    );
                    if resp.clicked() {
                        studio.scripts.selected_diagnostic = Some(idx);
                        studio.scripts.reveal_span_in_text_editor(span);
                    }
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "{active_file} · line {} · {code} · {label}",
                                span.line
                            ))
                            .size(11.5)
                            .color(p.text_secondary),
                        );
                        if has_qf && ui.small_button("Quick Fix").clicked() {
                            apply_idx = Some(idx);
                        }
                    });
                });
            ui.add_space(4.0);
        }
        if let Some(idx) = apply_idx {
            studio.scripts.selected_diagnostic = Some(idx);
            studio.apply_selected_script_quick_fix();
        }
    }

    ui.add_space(10.0);
    ui.label(
        RichText::new(format!("SCENE WARNINGS · {}", studio.problems.len()))
            .size(11.0)
            .strong()
            .color(p.text_tertiary),
    );
    ui.add_space(4.0);
    for (pidx, prob) in studio.problems.clone().iter().enumerate() {
        Frame::NONE
            .fill(p.bg_raised)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(8, 5))
            .show(ui, |ui| {
                if ui
                    .selectable_label(
                        false,
                        RichText::new(format!("• {}", prob.message))
                            .size(12.0)
                            .color(p.text_primary),
                    )
                    .clicked()
                {
                    studio.scripts.surface = WorkspaceSurface::Map;
                    studio.focus_problem(pidx);
                }
                if crate::ui::use_slash_button(ui, prob) {
                    crate::ui::apply_use_slash(studio);
                }
            });
        ui.add_space(3.0);
    }

    ui.add_space(8.0);
    ui.label(
        RichText::new(
            "Warnings do not stop Play. Errors do, so the problem you need is selected for you.",
        )
        .size(11.5)
        .color(p.text_tertiary),
    );
}

fn draw_offline_help_panel(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    atlas_tex_id: egui::TextureId,
    compact_width: bool,
) {
    let p = palette_for(studio.theme);
    let help_frame = Frame::NONE
        .fill(p.bg_panel)
        .inner_margin(Margin::symmetric(12, 10))
        .stroke(Stroke::new(1.0, p.border_subtle));

    Panel::right("patina_script_offline_help")
        .default_size(if compact_width { 288.0 } else { 330.0 })
        .min_size(if compact_width { 248.0 } else { 275.0 })
        .max_size(440.0)
        .frame(help_frame)
        .show(root_ui, |ui| {
            // Header (`Help` + `✓ Offline` + `×`)
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Help")
                        .strong()
                        .size(14.5)
                        .color(p.text_primary),
                );
                Frame::NONE
                    .fill(p.bg_selected)
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("• Offline")
                                .size(11.5)
                                .strong()
                                .color(p.accent_text),
                        );
                    });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let close_btn = ui.small_button("×");
                    close_btn.widget_info(|| {
                        WidgetInfo::labeled(Role::Button, true, "Close offline Help panel")
                    });
                    paint_focus_ring(ui, &close_btn, studio.theme);
                    if close_btn.clicked() {
                        close_help(ui.ctx(), studio);
                    }
                });
            });

            ui.add_space(6.0);

            // Search input (`Ctrl+F1`)
            let search_resp = ui.add(
                TextEdit::singleline(&mut studio.scripts.help_query)
                    .id(help_search_input_id())
                    .hint_text("Search the manual (Ctrl+F1 · say, interact, if...)")
                    .desired_width(f32::INFINITY),
            );
            search_resp.widget_info(|| {
                WidgetInfo::labeled(Role::Search, true, "Search the Patina Script manual")
            });
            paint_focus_ring(ui, &search_resp, studio.theme);

            ui.add_space(6.0);

            let q = studio.scripts.help_query.trim().to_ascii_lowercase();
            let matching_symbols: Vec<(String, String)> = studio
                .scripts
                .manual_entries
                .iter()
                .filter(|m| {
                    q.is_empty()
                        || m.symbol.to_ascii_lowercase().contains(&q)
                        || m.summary.to_ascii_lowercase().contains(&q)
                        || m.kind_badge.to_ascii_lowercase().contains(&q)
                })
                .map(|m| (m.symbol.clone(), m.kind_badge.clone()))
                .collect();

            ui.horizontal_wrapped(|ui| {
                for (sym, _kind) in &matching_symbols {
                    let sel = studio.scripts.selected_manual_symbol == *sym;
                    if ui.selectable_label(sel, sym).clicked() {
                        studio.scripts.selected_manual_symbol = sym.clone();
                    }
                }
            });

            ui.separator();

            ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let entry_opt = studio
                        .scripts
                        .manual_entries
                        .iter()
                        .find(|m| m.symbol == studio.scripts.selected_manual_symbol)
                        .or_else(|| studio.scripts.manual_entries.first())
                        .cloned();

                    let Some(entry) = entry_opt else {
                        ui.label("No matching manual topics.");
                        return;
                    };

                    ui.label(
                        RichText::new(format!(
                            "Patina Script > {} > {}",
                            entry.kind_badge, entry.symbol
                        ))
                        .size(11.5)
                        .color(p.text_tertiary),
                    );
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(&entry.symbol)
                                .strong()
                                .size(19.0)
                                .color(p.text_primary),
                        );
                        Frame::NONE
                            .fill(p.bg_selected)
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(&entry.kind_badge)
                                        .size(11.5)
                                        .strong()
                                        .color(p.accent_text),
                                );
                            });
                    });
                    ui.label(
                        RichText::new(format!("Provider: {}", entry.provider))
                            .size(11.0)
                            .color(p.text_tertiary),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(&entry.summary)
                            .size(13.0)
                            .color(p.text_secondary),
                    );
                    ui.add_space(8.0);

                    // Syntax card
                    Frame::NONE
                        .fill(p.bg_sunken)
                        .corner_radius(CornerRadius::same(6))
                        .stroke(Stroke::new(1.0, p.border_default))
                        .inner_margin(Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(&entry.signature)
                                    .monospace()
                                    .size(12.5)
                                    .color(p.text_primary),
                            );
                        });

                    if !entry.params.is_empty() {
                        ui.add_space(8.0);
                        for (p_name, p_ty, p_help) in &entry.params {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(p_name)
                                        .monospace()
                                        .strong()
                                        .size(12.0)
                                        .color(p.text_primary),
                                );
                                ui.label(
                                    RichText::new(p_ty)
                                        .monospace()
                                        .size(12.0)
                                        .color(p.accent_text),
                                );
                                ui.label(
                                    RichText::new(p_help)
                                        .size(12.0)
                                        .color(p.text_secondary),
                                );
                            });
                        }
                    }

                    if let Some(ref eq_call) = entry.equivalent_call {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("Equivalent full action call:")
                                .size(11.5)
                                .color(p.accent_text),
                        );
                        Frame::NONE
                            .fill(p.bg_sunken)
                            .corner_radius(CornerRadius::same(6))
                            .stroke(Stroke::new(1.0, p.border_default))
                            .inner_margin(Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(eq_call)
                                        .monospace()
                                        .size(12.0)
                                        .color(p.copper),
                                );
                            });
                    }

                    ui.add_space(8.0);
                    Frame::NONE
                        .fill(p.bg_sunken)
                        .corner_radius(CornerRadius::same(6))
                        .stroke(Stroke::new(1.0, p.border_default))
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(entry.example_pscript.trim())
                                    .monospace()
                                    .size(12.0)
                                    .color(p.text_primary),
                            );
                        });

                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        let run_btn = egui::Button::new(
                            RichText::new("Run example")
                                .strong()
                                .size(12.5)
                                .color(Color32::from_rgb(12, 26, 22)),
                        )
                        .fill(p.accent);
                        let run_resp = ui.add(run_btn);
                        run_resp.widget_info(|| {
                            WidgetInfo::labeled(
                                Role::Button,
                                true,
                                "Run manual example in disposable preview",
                            )
                        });
                        if run_resp
                            .on_hover_text(
                                "Runs in an isolated throwaway preview without touching project files",
                            )
                            .clicked()
                        {
                            let _ = studio.scripts.run_selected_manual_example();
                        }

                        let copy_btn = ui.button(RichText::new("Copy to project").size(12.5));
                        copy_btn.widget_info(|| {
                            WidgetInfo::labeled(Role::Button, true, "Copy example to project")
                        });
                        if copy_btn
                            .on_hover_text("Preview destination path before importing into project")
                            .clicked()
                        {
                            studio.scripts.request_copy_manual_example_to_project();
                        }
                    });
                    ui.label(
                        RichText::new("Runs in a throwaway preview · project files stay untouched")
                            .size(11.0)
                            .color(p.text_tertiary),
                    );

                    // Staged `Copy to project` confirmation card
                    if let Some((dest, _)) = studio.scripts.pending_copy_snippet.clone() {
                        ui.add_space(6.0);
                        Frame::NONE
                            .fill(p.bg_raised)
                            .corner_radius(CornerRadius::same(7))
                            .stroke(Stroke::new(1.0, p.accent))
                            .inner_margin(Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!("Import example into `{dest}`?"))
                                        .size(12.0)
                                        .strong(),
                                );
                                ui.horizontal(|ui| {
                                    if ui.small_button("Confirm Import").clicked()
                                        && let Some(new_path) =
                                            studio.scripts.confirm_copy_manual_example()
                                    {
                                        studio.scripts.active_script = Some(new_path);
                                    }
                                    if ui.small_button("Cancel").clicked() {
                                        studio.scripts.pending_copy_snippet = None;
                                    }
                                });
                            });
                    }

                    // Live disposable `Example preview` visual card (`docs/studio-design/script-editor-dark.png`)!
                    if let Some(ref mut ex) = studio.scripts.example_preview {
                        ui.add_space(8.0);
                        Frame::NONE
                            .fill(Color32::from_rgb(154, 210, 96))
                            .corner_radius(CornerRadius::same(8))
                            .stroke(Stroke::new(1.5, p.accent))
                            .inner_margin(Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    Frame::NONE
                                        .fill(Color32::from_rgba_unmultiplied(16, 22, 20, 210))
                                        .corner_radius(CornerRadius::same(5))
                                        .inner_margin(Margin::symmetric(6, 2))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new("Example preview")
                                                    .size(11.0)
                                                    .strong()
                                                    .color(Color32::WHITE),
                                            );
                                        });
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if ui.small_button("Interact again").clicked() {
                                            ex.interact_again();
                                        }
                                    });
                                });

                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    let (spr_rect, _) =
                                        ui.allocate_exact_size(vec2(42.0, 42.0), Sense::hover());
                                    paint_thumb(ui, spr_rect, atlas_tex_id, atlas_uvs::NPC_GUIDE);
                                });

                                let shown_line = ex
                                    .latest_line
                                    .as_deref()
                                    .unwrap_or("(Example executed cleanly — click Interact again)");
                                Frame::NONE
                                    .fill(Color32::from_rgb(252, 248, 236))
                                    .corner_radius(CornerRadius::same(6))
                                    .stroke(Stroke::new(1.5, Color32::from_rgb(76, 54, 38)))
                                    .inner_margin(Margin::symmetric(10, 6))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(&ex.speaker)
                                                .strong()
                                                .size(11.5)
                                                .color(Color32::from_rgb(92, 58, 32)),
                                        );
                                        ui.label(
                                            RichText::new(shown_line)
                                                .size(13.0)
                                                .color(Color32::from_rgb(28, 24, 20)),
                                        );
                                    });
                            });
                    }

                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Related:")
                                .size(11.5)
                                .color(p.text_tertiary),
                        );
                        for rel in ["on interact", "if", "state", "patina.show_dialogue"] {
                            if rel != entry.symbol
                                && ui
                                    .small_button(RichText::new(rel).color(p.accent_text))
                                    .clicked()
                            {
                                studio.scripts.open_help_for_symbol(rel);
                            }
                        }
                    });
                });
        });
}

fn draw_script_central_canvas(root_ui: &mut Ui, ctx: &egui::Context, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    let central_frame = Frame::NONE
        .fill(p.bg_app)
        .inner_margin(Margin::symmetric(14, 10));

    egui::CentralPanel::default()
        .frame(central_frame)
        .show(root_ui, |ui| {
            // 1. Blocked Cold-Play Banner (`script-editor-broken-play-dark.png`)!
            if let Some(banner_msg) = studio.scripts.blocked_play_banner.clone() {
                Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(128, 28, 28, 95))
                    .corner_radius(CornerRadius::same(7))
                    .stroke(Stroke::new(1.5, p.error))
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("! Fix 1 problem to play.")
                                    .strong()
                                    .size(13.5)
                                    .color(Color32::from_rgb(255, 210, 210)),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("×").clicked() {
                                    studio.scripts.blocked_play_banner = None;
                                }
                                if ui
                                    .small_button(
                                        RichText::new("Show all problems").color(p.accent_text),
                                    )
                                    .clicked()
                                {
                                    studio.scripts.left_tab = ScriptLeftTab::Problems;
                                }
                            });
                        });
                        ui.label(RichText::new(&banner_msg).size(12.5).color(p.text_primary));
                    });
                ui.add_space(8.0);
            }

            // 2. Optional Find & Replace bar (`Ctrl+F`)
            if studio.scripts.find_open {
                Frame::NONE
                    .fill(p.bg_panel)
                    .corner_radius(CornerRadius::same(7))
                    .stroke(Stroke::new(1.0, p.border_default))
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Find:").size(12.5));
                            ui.add(
                                TextEdit::singleline(&mut studio.scripts.find_query)
                                    .desired_width(150.0),
                            );
                            ui.label(RichText::new("Replace:").size(12.5));
                            ui.add(
                                TextEdit::singleline(&mut studio.scripts.replace_query)
                                    .desired_width(150.0),
                            );
                            if ui.small_button("Replace All").clicked()
                                && !studio.scripts.find_query.is_empty()
                            {
                                let fq = studio.scripts.find_query.clone();
                                let rq = studio.scripts.replace_query.clone();
                                if let Some(src) =
                                    studio.scripts.active_doc().map(|d| d.source.clone())
                                {
                                    studio.update_active_script_source(src.replace(&fq, &rq));
                                }
                            }
                            if ui.small_button("Close").clicked() {
                                studio.scripts.find_open = false;
                            }
                        });
                    });
                ui.add_space(6.0);
            }

            // 3. Main `Cards` or `Text` editor surface
            match studio.scripts.view_mode {
                ScriptViewMode::Cards => draw_cards_editor(ui, studio),
                ScriptViewMode::Text => draw_text_editor(ui, ctx, studio),
            }
        });
}

enum PendingCardMutation {
    EditSay { span: Span, text: String },
    ToggleBool { span: Span, val: bool },
    AppendSay { handler_span: Span },
    JumpToText { span: Span },
}

fn draw_cards_editor(ui: &mut Ui, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    let font_px = studio.scripts.font_size_px;

    let Some(doc_snap) = studio.scripts.active_doc().cloned() else {
        ui.label("No active script selected.");
        return;
    };

    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // If current `.pscript` has diagnostics, show an actionable card at top with 1-click QuickFix or Jump to Text!
            if !doc_snap.compile.diagnostics.is_empty() {
                let d0 = &doc_snap.compile.diagnostics[0];
                let (_, color) = diagnostic_style(d0.severity, p);
                Frame::NONE
                    .fill(p.bg_panel)
                    .corner_radius(CornerRadius::same(8))
                    .stroke(Stroke::new(1.5, color))
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("! {} ({})", d0.title, d0.code))
                                    .strong()
                                    .size(13.5)
                                    .color(color),
                            );
                            if doc_snap.cards_stale {
                                ui.label(
                                    RichText::new("· Cards region stale until syntax is fixed")
                                        .size(12.0)
                                        .color(p.warning),
                                );
                            }
                        });
                        ui.label(
                            RichText::new(&d0.message)
                                .size(12.5)
                                .color(p.text_secondary),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            if let Some(ref qf) = d0.quick_fix
                                && ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(&qf.title)
                                                .strong()
                                                .color(Color32::from_rgb(12, 26, 22)),
                                        )
                                        .fill(p.accent),
                                    )
                                    .clicked()
                            {
                                studio.scripts.selected_diagnostic = Some(0);
                                studio.apply_selected_script_quick_fix();
                            }
                            if ui.button("Jump to source in Text").clicked() {
                                studio.scripts.reveal_span_in_text_editor(d0.span);
                            }
                        });
                    });
                ui.add_space(10.0);
            }

            draw_trigger_controls(ui, studio, &doc_snap.cards, doc_snap.cards_stale);
            start_line_boxes_for(ui.ctx(), cards_line_boxes_id(), &doc_snap);
            let mut mutation = None;
            draw_dialogue_panel(ui, &doc_snap.cards, doc_snap.cards_stale, &mut mutation);

            for group in &doc_snap.cards {
                draw_event_card_group(ui, studio, group, font_px, &mut mutation);
                ui.add_space(12.0);
            }

            if doc_snap.cards.is_empty() {
                Frame::NONE
                    .fill(p.bg_panel)
                    .corner_radius(CornerRadius::same(8))
                    .stroke(Stroke::new(1.0, p.border_default))
                    .inner_margin(Margin::symmetric(14, 12))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("No event handlers yet")
                                .strong()
                                .size(14.0)
                                .color(p.text_primary),
                        );
                        ui.label(
                            RichText::new("Choose Add event trigger to create a handler.")
                                .size(12.5)
                                .color(p.text_secondary),
                        );
                    });
            }

            if let Some(m) = mutation {
                match m {
                    PendingCardMutation::EditSay { span, text } => {
                        studio.edit_active_script_card_say(span, &text);
                        script_box_made(
                            ui.ctx(),
                            cards_line_boxes_id(),
                            studio.scripts.active_doc(),
                        );
                    }
                    PendingCardMutation::ToggleBool { span, val } => {
                        studio.toggle_active_script_card_bool(span, val);
                    }
                    PendingCardMutation::AppendSay { handler_span } => {
                        studio
                            .append_active_script_card_say(handler_span, "Welcome to Meadowbrook!");
                    }
                    PendingCardMutation::JumpToText { span } => {
                        studio.scripts.reveal_span_in_text_editor(span);
                    }
                }
            }
        });
}

fn draw_trigger_controls(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    groups: &[engine_script::EventCardGroup],
    stale: bool,
) {
    ui.horizontal_wrapped(|ui| {
        ui.menu_button("Add event trigger", |ui| {
            let registry = &studio.scripts.drafts.behavior_registry;
            let triggers = registry
                .triggers()
                .map(|t| {
                    let exists = groups.iter().any(|g| {
                        registry
                            .resolve_trigger(&g.trigger)
                            .is_some_and(|r| r.id == t.id)
                    });
                    (t.clone(), exists)
                })
                .collect::<Vec<_>>();
            for (trigger, exists) in triggers {
                if ui
                    .add_enabled(!stale && !exists, egui::Button::new(trigger.label))
                    .on_hover_text(trigger.help)
                    .clicked()
                {
                    studio.last_error_banner = studio.add_script_event(&trigger.id).err();
                    ui.close();
                }
            }
        });
        if let Some(owner) = studio.scripts.owner_entity
            && groups
                .iter()
                .any(|g| matches!(g.trigger.as_str(), "enter_zone" | "patina.enter_zone"))
            && ui
                .button("Set owner as trigger area")
                .on_hover_text("Edit the sensor size and offset in the map inspector.")
                .clicked()
        {
            studio.last_error_banner = studio
                .set_entity_property(
                    owner,
                    "engine.collider2d",
                    "sensor",
                    serde_json::json!(true),
                    None,
                )
                .err()
                .map(|e| e.to_string());
        }
    });
}

fn draw_dialogue_panel(
    ui: &mut egui::Ui,
    groups: &[engine_script::EventCardGroup],
    stale: bool,
    mutation: &mut Option<PendingCardMutation>,
) {
    ui.collapsing("Dialogue", |ui| {
        for group in groups {
            ui.strong(&group.title);
            let mut lines = Vec::new();
            crate::triggers::dialogue_lines(&group.cards, &group.trigger, &mut lines);
            for line in lines {
                ui.label(format!("{} → {}", line.branch, line.recipient));
                if let Some(span) = line.literal {
                    let mut edit = line.text.to_owned();
                    let resp = ui.add_enabled(
                        !stale,
                        egui::TextEdit::singleline(&mut edit)
                            .id(egui::Id::unique(("dialogue_line", span.start))),
                    );
                    note_line_box(ui.ctx(), cards_line_boxes_id(), resp.id);
                    if resp.changed() {
                        *mutation = Some(PendingCardMutation::EditSay { span, text: edit });
                    }
                } else {
                    ui.monospace(line.text);
                }
            }
            let has_recipient = matches!(
                group.trigger.as_str(),
                "interact" | "patina.interact" | "enter_zone" | "patina.enter_zone"
            ) || group.params.iter().any(|p| p == "player");
            if ui
                .add_enabled(
                    !stale && has_recipient,
                    egui::Button::new("Add dialogue line"),
                )
                .clicked()
            {
                *mutation = Some(PendingCardMutation::AppendSay {
                    handler_span: group.span,
                });
            }
        }
    });
}

fn draw_event_card_group(
    ui: &mut Ui,
    studio: &StudioState,
    group: &EventCardGroup,
    font_px: f32,
    mutation: &mut Option<PendingCardMutation>,
) {
    let p = palette_for(studio.theme);
    Frame::NONE
        .fill(p.bg_panel)
        .corner_radius(CornerRadius::same(10))
        .stroke(Stroke::new(1.5, p.accent))
        .inner_margin(Margin::symmetric(14, 12))
        .show(ui, |ui| {
            // Event header (`WHEN · When someone interacts (player)`)
            ui.horizontal(|ui| {
                Frame::NONE
                    .fill(p.bg_selected)
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(Margin::symmetric(7, 3))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("WHEN")
                                .size(11.0)
                                .strong()
                                .color(p.accent_text),
                        );
                    });
                ui.label(
                    RichText::new(&group.title)
                        .strong()
                        .size(font_px + 1.0)
                        .color(p.text_primary),
                );
                if !group.params.is_empty() {
                    ui.label(
                        RichText::new(format!("({})", group.params.join(", ")))
                            .monospace()
                            .size(font_px - 1.5)
                            .color(p.accent_text),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .small_button("View in Text")
                        .on_hover_text("Highlight this `on ...` handler in Text view")
                        .clicked()
                    {
                        *mutation = Some(PendingCardMutation::JumpToText { span: group.span });
                    }
                });
            });

            ui.add_space(8.0);
            for card in &group.cards {
                draw_single_script_card(ui, studio, card, font_px, mutation);
                ui.add_space(6.0);
            }

            ui.add_space(4.0);
            let add_btn = ui.button(
                RichText::new("+ Add \"Say a line\" card")
                    .size(12.5)
                    .color(p.accent_text),
            );
            add_btn.widget_info(|| {
                WidgetInfo::labeled(Role::Button, true, "Add Say a line card to event")
            });
            if add_btn.clicked() {
                *mutation = Some(PendingCardMutation::AppendSay {
                    handler_span: group.span,
                });
            }
        });
}

fn draw_single_script_card(
    ui: &mut Ui,
    studio: &StudioState,
    card: &ScriptCard,
    font_px: f32,
    mutation: &mut Option<PendingCardMutation>,
) {
    let p = palette_for(studio.theme);
    let is_selected = studio.scripts.selected_span == Some(card.span);
    let card_stroke = if is_selected {
        Stroke::new(1.5, p.copper)
    } else {
        Stroke::new(1.0, p.border_default)
    };

    match &card.kind {
        ScriptCardKind::Say {
            text,
            literal_span,
            recipient,
        } => {
            Frame::NONE
                .fill(p.bg_raised)
                .corner_radius(CornerRadius::same(8))
                .stroke(card_stroke)
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("THEN · Say a line")
                                .strong()
                                .size(12.5)
                                .color(p.copper),
                        );
                        ui.label(
                            RichText::new(format!("to {recipient}"))
                                .monospace()
                                .size(12.0)
                                .color(p.text_secondary),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .small_button("</>")
                                .on_hover_text("Show in Text")
                                .clicked()
                            {
                                *mutation =
                                    Some(PendingCardMutation::JumpToText { span: card.span });
                            }
                        });
                    });
                    ui.add_space(4.0);
                    if let Some(lit_sp) = literal_span {
                        let mut buf = text.clone();
                        let resp = ui.add(
                            TextEdit::singleline(&mut buf)
                                .font(FontId::new(font_px, FontFamily::Proportional))
                                .desired_width(f32::INFINITY),
                        );
                        remember_editor_focus(&resp);
                        note_line_box(ui.ctx(), cards_line_boxes_id(), resp.id);
                        resp.widget_info(|| {
                            WidgetInfo::labeled(Role::TextInput, true, "Dialogue line text")
                        });
                        if resp.changed() {
                            *mutation = Some(PendingCardMutation::EditSay {
                                span: *lit_sp,
                                text: buf,
                            });
                        }
                    } else {
                        ui.label(
                            RichText::new(format!("Expression: {text}"))
                                .monospace()
                                .size(font_px - 1.0)
                                .color(p.text_primary),
                        );
                    }
                });
        }
        ScriptCardKind::SetState {
            name,
            value_summary,
            value_span,
            bool_literal,
        } => {
            Frame::NONE
                .fill(p.bg_raised)
                .corner_radius(CornerRadius::same(8))
                .stroke(card_stroke)
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Remember state")
                                .strong()
                                .size(12.5)
                                .color(p.accent_text),
                        );
                        ui.label(
                            RichText::new(name)
                                .monospace()
                                .strong()
                                .size(font_px - 1.0)
                                .color(p.text_primary),
                        );
                        ui.label(RichText::new("=").size(12.5).color(p.text_tertiary));
                        if let Some(cur_b) = bool_literal {
                            if ui
                                .selectable_label(*cur_b, if *cur_b { "true" } else { "false" })
                                .on_hover_text("Click to toggle boolean literal in `.pscript`")
                                .clicked()
                            {
                                *mutation = Some(PendingCardMutation::ToggleBool {
                                    span: *value_span,
                                    val: !*cur_b,
                                });
                            }
                        } else {
                            ui.label(
                                RichText::new(value_summary)
                                    .monospace()
                                    .size(font_px - 1.5)
                                    .color(p.copper),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let edit_btn = ui.small_button("Edit in Text");
                                edit_btn.widget_info(|| {
                                    WidgetInfo::labeled(Role::Button, true, "Edit in Text")
                                });
                                if edit_btn.clicked() {
                                    *mutation =
                                        Some(PendingCardMutation::JumpToText { span: card.span });
                                }
                            });
                        }
                    });
                });
        }
        ScriptCardKind::If {
            condition,
            then_cards,
            else_cards,
            ..
        } => {
            Frame::NONE
                .fill(p.bg_sunken)
                .corner_radius(CornerRadius::same(8))
                .stroke(card_stroke)
                .inner_margin(Margin::symmetric(12, 9))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("IF").strong().size(12.0).color(p.accent_text));
                        ui.label(
                            RichText::new(condition)
                                .monospace()
                                .strong()
                                .size(font_px - 1.0)
                                .color(p.text_primary),
                        );
                    });
                    ui.add_space(4.0);
                    for tc in then_cards {
                        draw_single_script_card(ui, studio, tc, font_px, mutation);
                        ui.add_space(4.0);
                    }
                    if !else_cards.is_empty() {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new("OTHERWISE")
                                .strong()
                                .size(11.5)
                                .color(p.text_tertiary),
                        );
                        ui.add_space(4.0);
                        for ec in else_cards {
                            draw_single_script_card(ui, studio, ec, font_px, mutation);
                            ui.add_space(4.0);
                        }
                    }
                });
        }
        ScriptCardKind::ActionCall {
            target,
            args_summary,
            ..
        } => {
            // A `do` of a registered action shows its Studio label ("Shake the camera · to: ...");
            // the caption comes from the card alone, so a stale card keeps it. Display-only: the
            // card still offers just "Edit in Text".
            let caption = action_card_caption(&studio.scripts.drafts.behavior_registry, card)
                .unwrap_or_else(|| format!("Action · {target}({args_summary})"));
            Frame::NONE
                .fill(p.bg_raised)
                .corner_radius(CornerRadius::same(8))
                .stroke(card_stroke)
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(caption)
                                .monospace()
                                .size(font_px - 1.5)
                                .color(p.text_primary),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let edit_btn = ui.small_button("Edit in Text");
                            edit_btn.widget_info(|| {
                                WidgetInfo::labeled(Role::Button, true, "Edit in Text")
                            });
                            if edit_btn.clicked() {
                                *mutation =
                                    Some(PendingCardMutation::JumpToText { span: card.span });
                            }
                        });
                    });
                });
        }
        ScriptCardKind::AfterTicks {
            delay_summary,
            trigger,
        } => {
            Frame::NONE
                .fill(p.bg_raised)
                .corner_radius(CornerRadius::same(8))
                .stroke(card_stroke)
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Timer · after {delay_summary} ticks emit {trigger}"
                            ))
                            .monospace()
                            .size(font_px - 1.5)
                            .color(p.copper),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let edit_btn = ui.small_button("Edit in Text");
                            edit_btn.widget_info(|| {
                                WidgetInfo::labeled(Role::Button, true, "Edit in Text")
                            });
                            if edit_btn.clicked() {
                                *mutation =
                                    Some(PendingCardMutation::JumpToText { span: card.span });
                            }
                        });
                    });
                });
        }
        ScriptCardKind::SourceBacked { summary } => {
            Frame::NONE
                .fill(p.bg_raised)
                .corner_radius(CornerRadius::same(8))
                .stroke(card_stroke)
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(summary)
                                .monospace()
                                .size(font_px - 1.5)
                                .color(p.text_secondary),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let edit_btn = ui.small_button("Edit in Text");
                            edit_btn.widget_info(|| {
                                WidgetInfo::labeled(Role::Button, true, "Edit in Text")
                            });
                            if edit_btn.clicked() {
                                *mutation =
                                    Some(PendingCardMutation::JumpToText { span: card.span });
                            }
                        });
                    });
                });
        }
    }
}

fn draw_text_editor(ui: &mut Ui, _ctx: &egui::Context, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    let font_px = studio.scripts.font_size_px;

    let Some(doc_snap) = studio.scripts.active_doc().cloned() else {
        ui.label("No active script selected.");
        return;
    };

    let err_lines: std::collections::BTreeSet<u32> = doc_snap
        .compile
        .diagnostics
        .iter()
        .filter(|d| d.severity == DiagnosticSeverity::Error)
        .map(|d| d.span.line)
        .collect();

    // Reserve space at bottom for the inline QuickFix card if an error is present + hint strip!
    let diag_to_show = studio
        .scripts
        .selected_diagnostic
        .and_then(|i| doc_snap.compile.diagnostics.get(i).cloned())
        .or_else(|| doc_snap.compile.diagnostics.first().cloned());

    ScrollArea::vertical()
        .id_salt("patina_pscript_code_scroll")
        .max_height(if diag_to_show.is_some() {
            (ui.available_height() - 165.0).max(200.0)
        } else {
            (ui.available_height() - 36.0).max(200.0)
        })
        .auto_shrink([false, false])
        .show(ui, |ui| {
            Frame::NONE
                .fill(p.bg_sunken)
                .corner_radius(CornerRadius::same(8))
                .stroke(Stroke::new(1.0, p.border_default))
                .inner_margin(Margin::symmetric(10, 10))
                .show(ui, |ui| {
                    ui.horizontal_top(|ui| {
                        // Line-numbered gutter: neutral grey for normal lines, error red ONLY on diagnostic lines!
                        let line_count = doc_snap.source.lines().count().max(1);
                        let mut gutter_job = egui::text::LayoutJob::default();
                        let mono_font = FontId::new(font_px, FontFamily::Monospace);
                        for ln in 1..=line_count {
                            let is_err_line = err_lines.contains(&(ln as u32));
                            let suffix = if ln < line_count { "\n" } else { "" };
                            let seg = if is_err_line {
                                format!("⊗ {ln:>2}{suffix}")
                            } else {
                                format!("  {ln:>2}{suffix}")
                            };
                            gutter_job.append(
                                &seg,
                                0.0,
                                egui::TextFormat {
                                    font_id: mono_font.clone(),
                                    color: if is_err_line {
                                        p.error
                                    } else {
                                        p.text_tertiary
                                    },
                                    ..Default::default()
                                },
                            );
                        }
                        ui.add(egui::Label::new(gutter_job).selectable(false));

                        ui.separator();

                        let mut edit_buf = doc_snap.source.clone();
                        let pending_reveal = studio.scripts.reveal_span_in_text.take();
                        start_script_box_for(ui.ctx(), script_text_box_id(), &doc_snap);
                        let mut te_out = TextEdit::multiline(&mut edit_buf)
                            .id(script_text_box_id())
                            .font(FontId::new(font_px, FontFamily::Monospace))
                            .code_editor()
                            .margin(Margin::ZERO)
                            .frame(Frame::NONE)
                            .desired_rows(18)
                            .desired_width(f32::INFINITY)
                            .lock_focus(true)
                            .show(ui);

                        if let Some(span) = pending_reveal {
                            let lo = byte_to_char_index(&edit_buf, span.range().start);
                            let hi = byte_to_char_index(
                                &edit_buf,
                                span.range().end.max(span.range().start),
                            );
                            let range = egui::text::CCursorRange::two(
                                egui::text::CCursor::new(lo),
                                egui::text::CCursor::new(hi),
                            );
                            te_out.state.cursor.set_char_range(Some(range));
                            te_out.state.store(ui.ctx(), te_out.response.id);
                            te_out.response.request_focus();
                            let start_rect = te_out
                                .galley
                                .pos_from_cursor(egui::text::CCursor::new(lo))
                                .translate(te_out.galley_pos.to_vec2());
                            let end_rect = te_out
                                .galley
                                .pos_from_cursor(egui::text::CCursor::new(hi))
                                .translate(te_out.galley_pos.to_vec2());
                            ui.scroll_to_rect(
                                start_rect.union(end_rect).expand2(vec2(0.0, 28.0)),
                                Some(Align::Center),
                            );
                        }

                        remember_editor_focus(&te_out.response);
                        te_out.response.widget_info(|| {
                            WidgetInfo::labeled(
                                Role::MultilineTextInput,
                                true,
                                format!("Patina Script source editor for {}", doc_snap.asset_path),
                            )
                        });
                        if te_out.response.changed() {
                            studio.update_active_script_source(edit_buf);
                            script_box_made(
                                ui.ctx(),
                                script_text_box_id(),
                                studio.scripts.active_doc(),
                            );
                        }
                    });
                });
        });

    // Inline Diagnostic + 1-key QuickFix Card (`docs/studio-design/script-editor-broken-play-dark.png`)!
    if let Some(diag) = diag_to_show {
        let (label, color) = diagnostic_style(diag.severity, p);
        ui.add_space(8.0);
        Frame::NONE
            .fill(p.bg_raised)
            .corner_radius(CornerRadius::same(9))
            .stroke(Stroke::new(1.5, color))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("! {}", diag.title))
                            .strong()
                            .size(14.0)
                            .color(p.text_primary),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} · line {} · {label}",
                                diag.code, diag.span.line
                            ))
                            .monospace()
                            .size(12.0)
                            .color(color),
                        );
                    });
                });

                ui.add_space(2.0);
                ui.label(
                    RichText::new(&diag.message)
                        .size(13.0)
                        .color(p.text_secondary),
                );

                if let Some(ref qf) = diag.quick_fix {
                    ui.add_space(6.0);
                    Frame::NONE
                        .fill(p.bg_selected)
                        .corner_radius(CornerRadius::same(7))
                        .stroke(Stroke::new(1.0, p.accent))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("Did you mean `{}`?", qf.replacement))
                                        .size(12.5)
                                        .color(p.text_primary),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let qf_btn = egui::Button::new(
                                        RichText::new(format!("{}   Ctrl+.", qf.title))
                                            .strong()
                                            .size(12.5)
                                            .color(Color32::from_rgb(12, 26, 22)),
                                    )
                                    .fill(p.accent);
                                    let qf_resp = ui.add(qf_btn);
                                    qf_resp.widget_info(|| {
                                        WidgetInfo::labeled(Role::Button, true, &qf.title)
                                    });
                                    paint_focus_ring(ui, &qf_resp, studio.theme);
                                    if qf_resp.clicked() {
                                        studio.apply_selected_script_quick_fix();
                                    }
                                });
                            });
                        });
                }

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui
                        .small_button(RichText::new("Learn more (F1)").color(p.accent_text))
                        .clicked()
                    {
                        studio.scripts.open_help_for_symbol("say");
                    }
                    if ui.small_button("Show in Problems").clicked() {
                        studio.scripts.left_tab = ScriptLeftTab::Problems;
                    }
                });
            });
    }

    // Bottom discoverable shortcut hint strip
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(
                "Text view  ·  F1 help manual  ·  F8 next problem  ·  Ctrl+. apply quick fix  ·  Ctrl+S save draft (even with errors)",
            )
            .size(11.5)
            .color(p.text_tertiary),
        );
    });
}

/// Converts a UTF-8 byte offset inside `s` to a `char` index for `egui::text::CCursor`.
pub(crate) fn byte_to_char_index(s: &str, byte_idx: usize) -> usize {
    let mut valid = byte_idx.min(s.len());
    while valid > 0 && !s.is_char_boundary(valid) {
        valid -= 1;
    }
    s[..valid].chars().count()
}

#[test]
fn script_problems_shows_ignored_ids_as_warnings_that_allow_play() {
    let mut studio = StudioState::new_with_sample();
    studio.scripts.open_script("bell.pscript", None);
    studio.update_active_script_source(
        "object Bell\n  @id(\"old\")\n  signal toll()\n  @id(\"old\")\n  on toll()\n  end\nend\n"
            .into(),
    );
    let mut output = egui::Context::default().run_ui(Default::default(), |ui| {
        draw_script_problems_tab(ui, &mut studio);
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
    assert!(labels.contains(&"WARNINGS · 2 · nonblocking"), "{labels:?}");
    assert!(!labels.iter().any(|s| s.contains("block Play")));
    assert_eq!(
        labels
            .iter()
            .filter(|s| s.contains("PS0108 · warning"))
            .count(),
        2
    );
}
