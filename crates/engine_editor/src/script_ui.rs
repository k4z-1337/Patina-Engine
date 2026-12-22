//! Studio script editing. Cards and Text edit the same held draft. The host
//! supplies the document tabs, project controls, Play and status bar.
use egui::accesskit::Role;
use egui::{
    Align, Color32, CornerRadius, FontId, Frame, Id, Key, Layout, Margin, Panel, Pos2, Rect,
    RichText, ScrollArea, Sense, Stroke, TextEdit, Ui, WidgetInfo, vec2,
};
use engine_scene::viewport::{
    ViewportOp,
    studio::{FileFocus, StudioPatch},
};
use engine_scene::{ProblemSeverity, SceneEntityId};
use engine_script::ast::MemberDecl;
use engine_script::{
    DiagnosticSeverity, EventCardGroup, ScriptCard, ScriptCardKind, ScriptValue, Span,
    action_card_caption,
};
use serde_json::{Value, json};

use crate::project_files::LeftRailMode;
use crate::script_workspace::{
    BehaviorTemplateKind, ScriptDocument, ScriptLeftTab, ScriptViewMode, WorkspaceSurface,
};
use crate::state::{CommandAction, StudioState, extract_xy};
use crate::theme::{PatinaPalette, paint_focus_ring, palette_for};
use crate::ui::{
    StudioUiInteraction,
    icons::{self, Glyph},
};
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
    // Every Studio thumbnail comes from the fixed, small pixel atlas.
    let [Ok(w), Ok(h)] = uv.px_size.map(u16::try_from) else {
        return;
    };
    let aspect = f32::from(w.max(1)) / f32::from(h.max(1));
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

// Apply before moving keyboard focus or replacing the compact side rail.
fn request_controls(studio: &mut StudioState, controls: StudioPatch) -> bool {
    let op = ViewportOp::Studio { controls };
    if let Err(error) = studio.apply_viewport(&[op], studio.view_revision(), false) {
        studio.last_error_banner = Some(error.to_string());
        return false;
    }
    true
}

pub(crate) fn toggle_help(ctx: &egui::Context, studio: &mut StudioState, compact_width: bool) {
    if !studio.focus_map_view && studio.scripts.help_visible(compact_width) {
        close_help(ctx, studio);
    } else {
        if studio.focus_map_view
            && !request_controls(
                studio,
                StudioPatch {
                    focus: Some(false),
                    ..Default::default()
                },
            )
        {
            return;
        }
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
        toggle_find(ctx, studio);
    }
    if f8
        && let Some(doc) = studio.scripts.active_doc()
        && !doc.compile.diagnostics.is_empty()
    {
        let next = studio
            .scripts
            .selected_diagnostic
            .and_then(|idx| idx.checked_add(1))
            .filter(|&i| i < doc.compile.diagnostics.len())
            .unwrap_or(0);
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

/// One script strip over a resizable outline, the shared editor and the
/// offline manual. On small screens the manual takes the outline's place.
pub fn draw_script_workspace(
    root_ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    atlas_tex_id: egui::TextureId,
    compact_width: bool,
) {
    handle_script_shortcuts(ctx, studio);
    let single_rail = compact_width || root_ui.available_width() < 1050.;
    draw_script_strip(root_ui, studio, compact_width, single_rail);
    // Keyboard, hosted and strip actions queue the same one-shot focus handoff.
    if single_rail && (studio.files.request_tree_focus || studio.files.request_filter_focus) {
        studio.scripts.set_help_open(false);
    }
    let help = studio.scripts.help_visible(compact_width) && !studio.focus_map_view;
    if !(studio.focus_map_view || single_rail && help) {
        ui_state
            .visible_panels
            .push(if studio.files.rail_mode == LeftRailMode::Files {
                "files"
            } else {
                match studio.scripts.left_tab {
                    ScriptLeftTab::Outline => "script_outline",
                    ScriptLeftTab::Problems => "script_problems",
                }
            });
        draw_outline_rail(root_ui, ctx, studio, ui_state, atlas_tex_id, single_rail);
    }
    if help {
        ui_state.visible_panels.push("script_help");
        draw_offline_help_panel(root_ui, studio, atlas_tex_id, single_rail);
    }
    draw_editor(root_ui, studio, ui_state, single_rail);
}

fn toggle_find(ctx: &egui::Context, studio: &mut StudioState) {
    studio.scripts.find_open = !studio.scripts.find_open;
    if studio.scripts.find_open {
        ctx.memory_mut(|m| m.request_focus(Id::unique("script_find_query")));
    }
}

fn show_side(ctx: &egui::Context, studio: &mut StudioState, tab: ScriptLeftTab, compact: bool) {
    let controls = StudioPatch {
        focus: Some(false),
        files_focus: Some(FileFocus::None),
        ..Default::default()
    };
    if !request_controls(studio, controls) {
        return;
    }
    if compact && studio.scripts.help_open {
        close_help(ctx, studio);
    }
    studio.scripts.left_tab = tab;
}

fn return_to_map(studio: &mut StudioState) {
    let current = studio.current_map_path();
    if let Some(i) = studio
        .files
        .open_tabs
        .iter()
        .position(|tab| tab.canonical_path() == current)
    {
        studio.activate_open_tab(i);
    } else {
        studio.scripts.surface = WorkspaceSurface::Map;
    }
}

fn symbol(ui: &mut Ui, glyph: Glyph, color: Color32) {
    let (bounds, _) = ui.allocate_exact_size(vec2(16., 16.), Sense::hover());
    icons::draw(ui.painter(), bounds, glyph, color);
}

/// One focusable target includes both the mark and its optional caption.
fn control(
    ui: &mut Ui,
    studio: &StudioState,
    glyph: Glyph,
    label: &str,
    name: &str,
    role: Role,
    active: bool,
) -> bool {
    let palette = palette_for(studio.theme);
    let ink = if active {
        palette.accent_text
    } else {
        palette.text_secondary
    };
    let text = ui
        .painter()
        .layout_no_wrap(label.to_owned(), FontId::proportional(13.), ink);
    let width = if label.is_empty() {
        28.
    } else {
        text.size().x.ceil() + 38.
    };
    let (bounds, response) = ui.allocate_exact_size(vec2(width, 28.), Sense::click());
    response.widget_info(|| WidgetInfo::selected(role, ui.is_enabled(), active, name));
    if response.hovered() || active {
        ui.painter().rect_filled(
            bounds,
            5.,
            if active {
                palette.bg_selected
            } else {
                palette.bg_hover
            },
        );
    }
    let x = if label.is_empty() {
        bounds.center().x
    } else {
        bounds.left() + 16.
    };
    icons::draw(
        ui.painter(),
        Rect::from_center_size(Pos2::new(x, bounds.center().y), vec2(16., 16.)),
        glyph,
        ink,
    );
    if !label.is_empty() {
        ui.painter().galley(
            Pos2::new(x + 13., bounds.center().y - text.size().y / 2.),
            text,
            ink,
        );
    }
    paint_focus_ring(ui, &response, studio.theme);
    response.on_hover_text(name).clicked()
}

fn draw_script_strip(root_ui: &mut Ui, studio: &mut StudioState, compact: bool, single_rail: bool) {
    let p = palette_for(studio.theme);
    Panel::top("patina_script_strip")
        .exact_size(40.)
        .frame(
            Frame::NONE
                .fill(p.bg_panel)
                .inner_margin(Margin::symmetric(10, 5)),
        )
        .show(root_ui, |ui| {
            ui.spacing_mut().item_spacing.x = 4.;
            ui.horizontal_centered(|ui| {
                let small = ui.available_width() < 900.;
                let tiny = ui.available_width() < 660.;
                let icon_only = ui.available_width() < 500.;
                let sidebar =
                    !(studio.focus_map_view || single_rail && studio.scripts.help_visible(compact));
                if control(
                    ui,
                    studio,
                    Glyph::Scene,
                    if tiny { "" } else { "Map" },
                    "Return to Map workspace",
                    Role::Button,
                    false,
                ) {
                    return_to_map(studio);
                }
                if control(
                    ui,
                    studio,
                    Glyph::Files,
                    if small { "" } else { "Files" },
                    "Project Files (Ctrl+Shift+E)",
                    Role::Tab,
                    sidebar && studio.files.rail_mode == LeftRailMode::Files,
                ) {
                    crate::ui::focus_files(ui.ctx(), studio, CommandAction::ToggleProjectFiles);
                }
                let problems = studio
                    .scripts
                    .active_doc()
                    .map_or(0, |doc| doc.compile.diagnostics.len())
                    + studio.problems.len();
                let problems = if problems == 0 {
                    "Problems".to_owned()
                } else {
                    format!("Problems {problems}")
                };
                for (tab, glyph, caption) in [
                    (ScriptLeftTab::Outline, Glyph::Layers, "Outline"),
                    (ScriptLeftTab::Problems, Glyph::Warning, problems.as_str()),
                ] {
                    let active = studio.files.rail_mode == LeftRailMode::MapTools
                        && studio.scripts.left_tab == tab
                        && sidebar;
                    if control(
                        ui,
                        studio,
                        glyph,
                        if tiny { "" } else { caption },
                        caption,
                        Role::Tab,
                        active,
                    ) {
                        show_side(ui.ctx(), studio, tab, single_rail);
                    }
                }
                ui.separator();
                for (mode, glyph, label, accessible) in [
                    (
                        ScriptViewMode::Cards,
                        Glyph::Grid,
                        "Cards",
                        "Visual event cards view for .pscript",
                    ),
                    (
                        ScriptViewMode::Text,
                        Glyph::Console,
                        "Text",
                        "Text code view for .pscript",
                    ),
                ] {
                    if control(
                        ui,
                        studio,
                        glyph,
                        if icon_only { "" } else { label },
                        accessible,
                        Role::Tab,
                        studio.scripts.view_mode == mode,
                    ) {
                        studio.scripts.view_mode = mode;
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if control(
                        ui,
                        studio,
                        Glyph::Help,
                        if tiny { "" } else { "Help  F1" },
                        "Toggle offline Patina Script Help manual (F1)",
                        Role::Button,
                        studio.scripts.help_visible(compact) && !studio.focus_map_view,
                    ) {
                        toggle_help(ui.ctx(), studio, compact);
                    }
                    ui.separator();
                    let size = studio.scripts.font_size_px;
                    if control(
                        ui,
                        studio,
                        Glyph::ZoomIn,
                        "",
                        "Increase script font size",
                        Role::Button,
                        false,
                    ) {
                        studio.scripts.font_size_px = (size + 1.).min(22.);
                    }
                    if !tiny {
                        ui.label(
                            RichText::new(format!("{size:.0} px"))
                                .size(12.)
                                .color(p.text_secondary),
                        );
                    }
                    if control(
                        ui,
                        studio,
                        Glyph::ZoomOut,
                        "",
                        "Decrease script font size",
                        Role::Button,
                        false,
                    ) {
                        studio.scripts.font_size_px = (size - 1.).max(12.);
                    }
                    if control(
                        ui,
                        studio,
                        Glyph::Search,
                        if small { "" } else { "Find" },
                        "Find and replace in script (Ctrl+F)",
                        Role::Button,
                        studio.scripts.find_open,
                    ) {
                        toggle_find(ui.ctx(), studio);
                    }
                    if ui.available_width() > 78. {
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.add_space(8.);
                            draft_status(ui, studio);
                        });
                    }
                });
            });
        });
}

fn draft_status(ui: &mut Ui, studio: &StudioState) {
    let Some(doc) = studio.scripts.active_doc() else {
        return;
    };
    let p = palette_for(studio.theme);
    let dirty = doc.is_dirty();
    let mut state = format!(
        "{} r{}",
        if dirty { "Draft" } else { "Saved" },
        doc.draft_rev
    );
    if let Some(live) = &studio.pie {
        match live.running_script_revs.get(&doc.asset_path) {
            Some(&rev) if rev == doc.draft_rev => state.push_str("  ·  In Play"),
            Some(rev) => state.push_str(&format!("  ·  Play uses r{rev}")),
            None => state.push_str("  ·  Outside preview"),
        }
    }
    let name = doc.asset_path.rsplit('/').next().unwrap_or(&doc.asset_path);
    let caption = if studio.pie.is_some()
        || studio.focus_map_view
        || studio.files.open_tabs.len() <= 1
        || studio
            .files
            .open_tabs
            .get(studio.files.active_tab)
            .is_none_or(|tab| tab.canonical_path() != doc.asset_path)
    {
        format!("{name}  ·  {state}")
    } else {
        state.clone()
    };
    let ink = if doc.error_count() > 0 {
        p.error
    } else if dirty {
        p.copper_text
    } else {
        p.text_tertiary
    };
    ui.add(egui::Label::new(RichText::new(caption).size(12.).color(ink)).truncate())
        .on_hover_text(format!("{}\n{state}", doc.asset_path));
}

fn draw_outline_rail(
    root_ui: &mut Ui,
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &StudioUiInteraction,
    atlas: egui::TextureId,
    compact: bool,
) {
    let p = palette_for(studio.theme);
    let files = studio.files.rail_mode == LeftRailMode::Files;
    let width: f32 = if files {
        290.
    } else if compact {
        214.
    } else {
        248.
    };
    let max = (root_ui.available_width() * 0.34).clamp(192., 360.);
    Panel::left("patina_script_outline")
        .resizable(true)
        .default_size(width.min(max))
        .min_size(192.)
        .max_size(max)
        .frame(
            Frame::NONE
                .fill(p.bg_panel)
                .inner_margin(Margin::symmetric(12, 12)),
        )
        .show(root_ui, |ui| {
            if files {
                crate::files_ui::draw_files_panel_contents(ui, ctx, studio, ui_state);
                return;
            }
            ui.spacing_mut().item_spacing.y = 4.;
            ScrollArea::vertical()
                .id_salt((
                    "script_rail",
                    studio.scripts.left_tab == ScriptLeftTab::Problems,
                ))
                .auto_shrink([false, false])
                .show(ui, |ui| match studio.scripts.left_tab {
                    ScriptLeftTab::Outline => draw_script_outline_tab(ui, studio, atlas),
                    ScriptLeftTab::Problems => draw_script_problems_tab(ui, studio),
                });
        });
}

fn section(ui: &mut Ui, p: &PatinaPalette, title: &str) {
    ui.add_space(10.);
    ui.label(
        RichText::new(title)
            .strong()
            .size(12.)
            .color(p.text_tertiary),
    );
}

fn draw_script_owner(ui: &mut Ui, studio: &mut StudioState, atlas: egui::TextureId) {
    let p = palette_for(studio.theme);
    let Some(id) = studio.scripts.owner_entity.or(studio.selected_entity) else {
        return;
    };
    let Some(rec) = studio.doc.entity(id) else {
        return;
    };
    let space = engine_scene::viewport::gizmo3d::document_space(&studio.doc);
    let Ok(components) = rec.resolve_components_in(space, &studio.registry, &studio.prefabs) else {
        return;
    };
    let name = components
        .get("sample.npc")
        .and_then(|v| v["display_name"].as_str())
        .or_else(|| {
            components
                .get("engine.name")
                .and_then(|v| v["value"].as_str())
        })
        .unwrap_or("Entity");
    // Files can open a freestanding script with a selection still on the map.
    let attached = components
        .get("patina.behavior")
        .and_then(|v| v["asset"].as_str())
        .is_some_and(|path| Some(path) == studio.scripts.active_script.as_deref());
    let uv = match rec.prefab.as_deref() {
        Some("npc.ranger") => Some(atlas_uvs::NPC_GUIDE),
        Some("npc.villager" | "player.spawn") => Some(atlas_uvs::PLAYER_SOUTH),
        Some("prop.cottage") => Some(atlas_uvs::COTTAGE),
        Some("prop.oak") => Some(atlas_uvs::OAK_TREE),
        _ => None,
    };
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(38., 42.), Sense::hover());
        ui.painter().rect_filled(rect, 6., p.bg_selected);
        if let Some(uv) = uv {
            paint_thumb(ui, rect.shrink(3.), atlas, uv);
        } else {
            icons::draw(ui.painter(), rect.shrink(9.), Glyph::Project, p.accent_text);
        }
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 1.;
            ui.label(
                RichText::new(if attached {
                    "Attached to"
                } else {
                    "Map selection"
                })
                .size(12.)
                .color(p.text_secondary),
            );
            ui.add(
                egui::Label::new(RichText::new(name).size(16.).strong().color(p.text_primary))
                    .truncate(),
            )
            .on_hover_text(format!("{name} · #{} in {}", id.0, studio.doc.name));
        });
    });
    if control(
        ui,
        studio,
        Glyph::Focus,
        "Show on Map",
        "Show on Map",
        Role::Button,
        false,
    ) {
        return_to_map(studio);
        if studio.scripts.surface == WorkspaceSurface::Map {
            studio.select_entity(Some(id), false);
            crate::ui::frame_entity(studio, extract_xy(&components));
        }
    }
    ui.separator();
}

fn draw_script_outline_tab(ui: &mut Ui, studio: &mut StudioState, atlas: egui::TextureId) {
    let p = palette_for(studio.theme);
    draw_script_owner(ui, studio, atlas);
    let Some(doc) = studio.scripts.active_doc() else {
        return;
    };
    let mut jump = None;
    if let Some(ast) = &doc.compile.ast {
        for group in ["Parameters", "State", "Events", "Procedures"] {
            let mut heading = false;
            for member in &ast.object.members {
                let (signature, tag, span) = match member {
                    MemberDecl::Param(m) if group == "Parameters" => {
                        (m.name.clone(), m.ty.display_name(), m.span)
                    }
                    MemberDecl::State(m) if group == "State" => {
                        (m.name.clone(), m.ty.display_name(), m.span)
                    }
                    MemberDecl::Handler(m) if group == "Events" => {
                        let args = m
                            .params
                            .iter()
                            .map(|(name, _)| name.as_str())
                            .collect::<Vec<_>>();
                        (
                            format!("on {}({})", m.trigger, args.join(", ")),
                            format!("L{}", m.span.line),
                            m.span,
                        )
                    }
                    MemberDecl::Proc(m) if group == "Procedures" => {
                        let args = m
                            .params
                            .iter()
                            .map(|arg| arg.name.as_str())
                            .collect::<Vec<_>>();
                        (
                            format!("{}({})", m.name, args.join(", ")),
                            format!("L{}", m.span.line),
                            m.span,
                        )
                    }
                    _ => continue,
                };
                if !heading {
                    section(ui, p, group);
                    heading = true;
                }
                let error = doc.compile.diagnostics.iter().any(|d| {
                    d.severity == DiagnosticSeverity::Error
                        && (span.line..=span.end_line).contains(&d.span.line)
                });
                let selected = studio.scripts.selected_span == Some(span);
                let tint = if error {
                    p.error
                } else if selected || group == "Events" {
                    p.accent_text
                } else {
                    p.text_primary
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.;
                    ui.spacing_mut().button_padding.x = 5.;
                    ui.spacing_mut().interact_size.y = 25.;
                    let text = RichText::new(&signature).size(12.5).color(tint);
                    let item = egui::Button::selectable(selected, text).truncate();
                    let width = (ui.available_width() - 48.).max(60.);
                    let response = ui
                        .allocate_ui_with_layout(
                            vec2(width, 25.),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.set_min_width(width);
                                ui.add(item)
                            },
                        )
                        .inner;
                    paint_focus_ring(ui, &response, studio.theme);
                    if response
                        .on_hover_text(format!("{signature} · line {}", span.line))
                        .clicked()
                    {
                        jump = Some(span);
                    }
                    ui.add(
                        egui::Label::new(
                            RichText::new(tag)
                                .monospace()
                                .size(11.5)
                                .color(p.text_tertiary),
                        )
                        .truncate(),
                    );
                });
            }
        }
    } else {
        ui.label(RichText::new("Fix the syntax to refresh the outline.").color(p.text_secondary));
    }
    if let Some(span) = jump {
        studio.scripts.selected_span = Some(span);
        if studio.scripts.view_mode == ScriptViewMode::Text {
            studio.scripts.reveal_span_in_text = Some(span);
        }
    }
    section(ui, p, "Starter snippets");
    use engine_script::drafts::Snippet;
    for (label, snippet) in [
        ("Say a line", Snippet::Say),
        ("If / else", Snippet::IfElse),
        ("After ticks", Snippet::AfterTicks),
    ] {
        if control(
            ui,
            studio,
            Glyph::Plus,
            label,
            &format!("Insert {label} snippet"),
            Role::Button,
            false,
        ) {
            studio.insert_snippet_into_active_script(snippet);
        }
    }
}

fn draw_script_problems_tab(ui: &mut Ui, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    let mut selected = None;
    if let Some(doc) = studio.scripts.active_doc() {
        let errors = doc.error_count();
        let warnings = doc.compile.diagnostics.len() - errors;
        if errors > 0 {
            ui.label(
                RichText::new(format!("ERRORS · {errors} · block Play"))
                    .strong()
                    .size(11.5)
                    .color(p.error),
            );
        }
        if warnings > 0 {
            ui.label(
                RichText::new(format!("WARNINGS · {warnings} · nonblocking"))
                    .strong()
                    .size(11.5)
                    .color(p.warning),
            );
        }
        if doc.compile.diagnostics.is_empty() {
            ui.label(RichText::new("No script problems").color(p.text_secondary));
        }
        for (i, diag) in doc.compile.diagnostics.iter().enumerate() {
            let (severity, color) = diagnostic_style(diag.severity, p);
            ui.add_space(5.);
            ui.label(
                RichText::new(format!("{} · {severity} · L{}", diag.code, diag.span.line))
                    .size(11.5)
                    .color(color),
            );
            let title = RichText::new(&diag.title).size(13.).color(p.text_primary);
            let row = ui.add(
                egui::Button::selectable(studio.scripts.selected_diagnostic == Some(i), title)
                    .wrap(),
            );
            paint_focus_ring(ui, &row, studio.theme);
            if row.on_hover_text(&diag.message).clicked() {
                selected = Some((i, diag.span, false));
            }
            if diag.quick_fix.is_some() && ui.small_button("Quick Fix").clicked() {
                selected = Some((i, diag.span, true));
            }
            ui.separator();
        }
    }
    if let Some((i, span, fix)) = selected {
        studio.scripts.selected_diagnostic = Some(i);
        if fix {
            studio.apply_selected_script_quick_fix();
        } else {
            studio.scripts.reveal_span_in_text_editor(span);
        }
    }
    section(ui, p, "Scene");
    if studio.problems.is_empty() {
        ui.label(RichText::new("No scene problems").color(p.text_secondary));
    }
    let mut focus = None;
    let mut slash = false;
    for (i, prob) in studio.problems.iter().enumerate() {
        let color = if prob.severity == ProblemSeverity::Error {
            p.error
        } else {
            p.warning
        };
        if ui
            .add(
                egui::Button::new(RichText::new(&prob.message).size(12.5).color(color))
                    .frame(false)
                    .wrap(),
            )
            .clicked()
        {
            focus = Some(i);
        }
        slash |= crate::ui::use_slash_button(ui, prob);
    }
    if let Some(index) = focus {
        return_to_map(studio);
        studio.focus_problem(index);
    }
    if slash {
        crate::ui::apply_use_slash(studio);
    }
}

fn draw_offline_help_panel(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    atlas: egui::TextureId,
    compact: bool,
) {
    let p = palette_for(studio.theme);
    let max = (root_ui.available_width() * 0.44).clamp(252., 432.);
    Panel::right("patina_script_manual").resizable(true)
        .default_size(f32::min(max,if compact {292.} else {334.}))
        .min_size(252.)
        .max_size(max)
        .frame(Frame::NONE.fill(p.bg_panel).inner_margin(Margin::symmetric(16,10)))
        .show(root_ui, |ui|{
            ui.spacing_mut().item_spacing.y=6.;
            ui.horizontal(|ui|{
                ui.label(RichText::new("Help").strong().size(17.).color(p.text_primary));
                ui.label(RichText::new("Offline").size(12.).color(p.accent_text));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui|{
                    if control(ui,studio,Glyph::Close,"","Close offline Help panel",Role::Button,false) {
                        close_help(ui.ctx(),studio);
                    }
                });
            });
            let search=ui.add(TextEdit::singleline(&mut studio.scripts.help_query)
                .id(help_search_input_id())
                .hint_text("Search the manual")
                .desired_width(f32::INFINITY));
            search.widget_info(|| WidgetInfo::labeled(Role::Search,true,"Search the Patina Script manual"));
            paint_focus_ring(ui,&search,studio.theme);
            search.on_hover_text("Search by topic, category or description (Ctrl+F1)");

            let query=studio.scripts.help_query.trim().to_lowercase();
            let entries=&studio.scripts.manual_entries;
            let selected=&mut studio.scripts.selected_manual_symbol;
            let mut results=|ui:&mut Ui| {
                let mut any=false;
                ScrollArea::vertical().id_salt("manual_results").max_height(116.).auto_shrink([false,true]).show(ui, |ui|{
                    for topic in entries {
                        if query.is_empty() || [&topic.symbol,&topic.kind_badge,&topic.summary].iter()
                            .any(|s|s.to_lowercase().contains(&query)) {
                            any=true;
                            if ui.selectable_label(*selected==topic.symbol,&topic.symbol).clicked() {
                                selected.clone_from(&topic.symbol);
                            }
                        }
                    }
                    if !any {ui.label(RichText::new("No matching topics").color(p.text_secondary));}
                });
            };
            if query.is_empty() { ui.collapsing("Browse topics",results); }
            else { results(ui); }
            ui.separator();

            // The selected topic and its commands stay together, even while
            // search results are filtered or a long example is open.
            let Some(entry)=studio.scripts.manual_entries.iter()
                .find(|topic|topic.symbol==studio.scripts.selected_manual_symbol).cloned()
                else {return};
            ScrollArea::vertical().id_salt(("manual_article",&entry.symbol)).auto_shrink([false,false]).show(ui, |ui|{
                ui.spacing_mut().item_spacing.y=6.;
                ui.label(RichText::new(&entry.symbol).strong().size(17.).color(p.text_primary));
                ui.label(RichText::new(format!("{}  ·  {}",entry.kind_badge,entry.provider)).size(11.5).color(p.text_tertiary));
                ui.horizontal_wrapped(|ui|{
                    ui.spacing_mut().button_padding.x=7.;
                    let run=ui.add(egui::Button::new(RichText::new("Run example").size(12.5).strong().color(p.text_on_accent)).fill(p.accent));
                    run.widget_info(|| WidgetInfo::labeled(Role::Button,true,"Run manual example in disposable preview"));
                    paint_focus_ring(ui,&run,studio.theme);
                    if run.on_hover_text("Run this example in a disposable preview. Project files stay untouched.").clicked() {
                        studio.last_error_banner=studio.scripts.run_selected_manual_example().err();
                    }
                    let copy=ui.button(RichText::new("Copy to project").size(12.5));
                    copy.widget_info(|| WidgetInfo::labeled(Role::Button,true,"Copy example to project"));
                    paint_focus_ring(ui,&copy,studio.theme);
                    if copy.on_hover_text("Review the destination before importing").clicked() {
                        studio.scripts.request_copy_manual_example_to_project();
                    }
                });
                if let Some((dest,_))=&studio.scripts.pending_copy_snippet {
                    ui.label(RichText::new(format!("Import the example into {dest}?")).color(p.text_primary));
                    ui.horizontal_wrapped(|ui|{
                        if ui.button("Confirm Import").clicked() && let Some(path)=studio.scripts.confirm_copy_manual_example() {
                            studio.scripts.active_script=Some(path);
                        }
                        if ui.button("Cancel").clicked() {
                            studio.scripts.pending_copy_snippet=None;
                        }
                    });
                }
                if let Some(ex)=&mut studio.scripts.example_preview && ex.symbol==entry.symbol {
                    Frame::NONE.fill(p.bg_selected).inner_margin(10).corner_radius(6.)
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal(|ui|{
                                let (rect,_)=ui.allocate_exact_size(vec2(32.,38.),Sense::hover());
                                paint_thumb(ui,rect,atlas,atlas_uvs::NPC_GUIDE);
                                ui.vertical(|ui|{
                                    ui.spacing_mut().item_spacing.y=1.;
                                    ui.label(RichText::new("Example preview").size(11.5).color(p.accent_text));
                                    ui.label(RichText::new(&ex.speaker).size(14.).strong().color(p.text_primary));
                                });
                            });
                            ui.label(RichText::new(ex.latest_line.as_deref().unwrap_or("The example ran without dialogue.")).size(13.).color(p.text_primary));
                            if ui.small_button("Interact again").clicked() {ex.interact_again();}
                        });
                }
                ui.add_space(4.);
                ui.label(RichText::new(&entry.summary).size(13.).color(p.text_secondary));
                section(ui,p,"Syntax");
                manual_code(ui,&entry.signature,p);
                for (name,ty,description) in &entry.params {
                    ui.horizontal_wrapped(|ui|{
                        ui.label(RichText::new(name).monospace().size(12.5).color(p.accent_text));
                        ui.label(RichText::new(ty).monospace().size(12.).color(p.text_tertiary));
                    });
                    ui.label(RichText::new(description).size(12.5).color(p.text_secondary));
                }
                if let Some(call)=&entry.equivalent_call {
                    section(ui,p,"Full action call");
                    manual_code(ui,call,p);
                }
                section(ui,p,"Example source");
                manual_code(ui,entry.example_pscript.trim(),p);
                section(ui,p,"Related");
                ui.horizontal_wrapped(|ui|{
                    for rel in ["on interact","if","state","patina.show_dialogue"] {
                        if rel!=entry.symbol && ui.small_button(RichText::new(rel).color(p.accent_text)).clicked() {
                            studio.scripts.open_help_for_symbol(rel);
                        }
                    }
                });
            });
        });
}

fn manual_code(ui: &mut Ui, source: &str, p: &PatinaPalette) {
    Frame::NONE
        .fill(p.bg_sunken)
        .inner_margin(9)
        .corner_radius(5.)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.add(
                egui::Label::new(
                    RichText::new(source)
                        .monospace()
                        .size(12.)
                        .color(p.text_primary),
                )
                .wrap(),
            );
        });
}

fn draw_editor(
    root_ui: &mut Ui,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    compact: bool,
) {
    let p = palette_for(studio.theme);
    let fill = if studio.scripts.view_mode == ScriptViewMode::Text {
        p.bg_sunken
    } else {
        p.bg_app
    };
    egui::CentralPanel::default()
        .frame(
            Frame::NONE
                .fill(fill)
                .inner_margin(Margin::symmetric(if compact { 12 } else { 18 }, 12)),
        )
        .show(root_ui, |ui| {
            ui.spacing_mut().interact_size.y = 25.;
            ui.spacing_mut().item_spacing.y = 6.;
            if let Some(banner) = &studio.scripts.blocked_play_banner {
                let message = banner.clone();
                ui.horizontal_wrapped(|ui| {
                    symbol(ui, Glyph::Warning, p.error);
                    ui.label(RichText::new("Play blocked").strong().color(p.error));
                    if ui.small_button("Show all problems").clicked() {
                        show_side(ui.ctx(), studio, ScriptLeftTab::Problems, compact);
                    }
                    if control(
                        ui,
                        studio,
                        Glyph::Close,
                        "",
                        "Dismiss Play message",
                        Role::Button,
                        false,
                    ) {
                        studio.scripts.blocked_play_banner = None;
                    }
                });
                ui.add(
                    egui::Label::new(RichText::new(&message).size(12.5).color(p.text_secondary))
                        .truncate(),
                )
                .on_hover_text(message);
            }
            if studio.scripts.find_open {
                ui_state.visible_panels.push("script_find");
                draw_find(ui, studio);
            }
            draw_diagnostic(ui, studio, compact);
            match studio.scripts.view_mode {
                ScriptViewMode::Cards => {
                    ui_state.visible_panels.push("script_cards");
                    draw_cards_editor(ui, studio);
                }
                ScriptViewMode::Text => {
                    ui_state.visible_panels.push("script_text");
                    draw_text_editor(ui, studio);
                }
            }
        });
}

fn draw_find(ui: &mut Ui, studio: &mut StudioState) {
    let width = ((ui.available_width() - 177.) / 2.).clamp(80., 228.);
    ui.horizontal_wrapped(|ui| {
        let find = ui.add(
            TextEdit::singleline(&mut studio.scripts.find_query)
                .id(Id::unique("script_find_query"))
                .hint_text("Find")
                .desired_width(width),
        );
        find.widget_info(|| WidgetInfo::labeled(Role::Search, true, "Find in script"));
        let replace = ui.add(
            TextEdit::singleline(&mut studio.scripts.replace_query)
                .hint_text("Replace with")
                .desired_width(width),
        );
        replace.widget_info(|| WidgetInfo::labeled(Role::TextInput, true, "Replacement text"));
        let needle = &studio.scripts.find_query;
        if ui
            .add_enabled(!needle.is_empty(), egui::Button::new("Replace All"))
            .clicked()
            && let Some(doc) = studio.scripts.active_doc()
        {
            studio.update_active_script_source(
                doc.source.replace(needle, &studio.scripts.replace_query),
            );
        }
        if control(
            ui,
            studio,
            Glyph::Close,
            "",
            "Close find and replace",
            Role::Button,
            false,
        ) {
            studio.scripts.find_open = false;
        }
    });
}

fn draw_diagnostic(ui: &mut Ui, studio: &mut StudioState, compact: bool) {
    let Some(doc) = studio.scripts.active_doc() else {
        return;
    };
    let diagnostics = &doc.compile.diagnostics;
    let Some(diag) = studio
        .scripts
        .selected_diagnostic
        .and_then(|i| diagnostics.get(i))
        .or_else(|| diagnostics.first())
        .cloned()
    else {
        return;
    };
    let stale = doc.cards_stale && studio.scripts.view_mode == ScriptViewMode::Cards;
    let p = palette_for(studio.theme);
    let (severity, color) = diagnostic_style(diag.severity, p);
    ScrollArea::vertical()
        .id_salt("script_diagnostic")
        .max_height((ui.available_height() * 0.44).clamp(60., 180.))
        .auto_shrink([false, true])
        .show(ui, |ui| {
            Frame::NONE
                .fill(p.bg_raised)
                .corner_radius(5.)
                .inner_margin(9)
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        symbol(ui, Glyph::Warning, color);
                        ui.label(RichText::new(&diag.title).strong().size(13.5).color(color));
                        ui.label(
                            RichText::new(format!(
                                "{} · line {} · {severity}",
                                diag.code, diag.span.line
                            ))
                            .monospace()
                            .size(11.5)
                            .color(p.text_secondary),
                        );
                    });
                    if stale {
                        ui.label(
                            RichText::new("Cards region stale until syntax is fixed")
                                .size(12.)
                                .color(p.warning),
                        );
                    }
                    ui.label(
                        RichText::new(&diag.message)
                            .size(12.5)
                            .color(p.text_primary),
                    );
                    ui.horizontal_wrapped(|ui| {
                        if let Some(fix) = &diag.quick_fix {
                            let response = ui.add(
                                egui::Button::new(
                                    RichText::new(&fix.title).size(12.5).color(p.text_on_accent),
                                )
                                .fill(p.accent),
                            );
                            response.widget_info(|| {
                                WidgetInfo::labeled(Role::Button, true, &fix.title)
                            });
                            paint_focus_ring(ui, &response, studio.theme);
                            if response
                                .on_hover_text(format!("Replace with {} (Ctrl+.)", fix.replacement))
                                .clicked()
                            {
                                studio.apply_selected_script_quick_fix();
                            }
                        }
                        if studio.scripts.view_mode == ScriptViewMode::Cards {
                            if ui.small_button("Jump to source in Text").clicked() {
                                studio.scripts.reveal_span_in_text_editor(diag.span);
                            }
                        } else {
                            if ui.small_button("Learn more (F1)").clicked() {
                                studio.scripts.open_help_for_symbol("say");
                            }
                            if ui.small_button("Show in Problems").clicked() {
                                show_side(ui.ctx(), studio, ScriptLeftTab::Problems, compact);
                            }
                        }
                    });
                });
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
    let Some(doc) = studio.scripts.active_doc() else {
        ui.label("No active script selected.");
        return;
    };
    // Only the projected cards are needed while collecting the requested edit.
    // Copying the document here would copy every undo snapshot each frame.
    let cards = doc.cards.clone();
    let stale = doc.cards_stale;
    start_line_boxes_for(ui.ctx(), cards_line_boxes_id(), doc);
    ScrollArea::vertical()
        .id_salt("script_cards")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut mutation = None;
            let mut dialogue = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                ui.make_persistent_id("script_dialogue"),
                false,
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Events")
                        .size(18.)
                        .strong()
                        .color(p.text_primary),
                );
                if ui
                    .selectable_label(dialogue.is_open(), "Dialogue")
                    .clicked()
                {
                    dialogue.toggle(ui);
                }
                draw_trigger_controls(ui, studio, &cards, stale);
            });
            dialogue.show_body_unindented(ui, |ui| {
                draw_dialogue_panel(ui, &cards, stale, &mut mutation)
            });
            for group in &cards {
                draw_event_card_group(ui, studio, group, &mut mutation);
                ui.add_space(7.);
            }
            if cards.is_empty() && !stale {
                ui.label(
                    RichText::new("Choose Add event trigger to create the first handler.")
                        .color(p.text_secondary),
                );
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

fn draw_event_card_group(
    ui: &mut Ui,
    studio: &StudioState,
    group: &EventCardGroup,
    mutation: &mut Option<PendingCardMutation>,
) {
    let p = palette_for(studio.theme);
    let size = studio.scripts.font_size_px;
    let selected = studio.scripts.selected_span == Some(group.span);
    let stroke = if selected { p.accent } else { p.border_subtle };
    Frame::NONE
        .fill(p.bg_panel)
        .corner_radius(7.)
        .stroke(Stroke::new(1., stroke))
        .inner_margin(Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                symbol(ui, Glyph::Play, p.accent_text);
                ui.label(
                    RichText::new(&group.title)
                        .size(size + 1.)
                        .strong()
                        .color(p.text_primary),
                );
                if !group.params.is_empty() {
                    ui.label(
                        RichText::new(format!("({})", group.params.join(", ")))
                            .monospace()
                            .size(size - 1.)
                            .color(p.accent_text),
                    );
                }
                let slack = (ui.available_size_before_wrap().x - 80.).max(0.);
                if slack > 0. {
                    ui.add_space(slack);
                }
                if control(
                    ui,
                    studio,
                    Glyph::Console,
                    "Text",
                    "View in Text",
                    Role::Button,
                    false,
                ) {
                    *mutation = Some(PendingCardMutation::JumpToText { span: group.span });
                }
            });
            ui.separator();
            for card in &group.cards {
                draw_card(ui, studio, card, mutation);
            }
            if control(
                ui,
                studio,
                Glyph::Plus,
                "Add dialogue",
                "Add Say a line card to event",
                Role::Button,
                false,
            ) {
                *mutation = Some(PendingCardMutation::AppendSay {
                    handler_span: group.span,
                });
            }
        });
}

fn branch(
    ui: &mut Ui,
    studio: &StudioState,
    cards: &[ScriptCard],
    mutation: &mut Option<PendingCardMutation>,
) {
    let p = palette_for(studio.theme);
    // At deep nesting levels keep the inputs usable instead of squeezing
    // another pair of card frames into the remaining width.
    let inset = if ui.available_width() >= 260. { 16 } else { 0 };
    let content = Frame::NONE
        .inner_margin(Margin {
            left: inset,
            ..Margin::ZERO
        })
        .show(ui, |ui| {
            for card in cards {
                draw_card(ui, studio, card, mutation);
            }
        });
    if inset > 0 {
        let rect = content.response.rect;
        ui.painter().vline(
            rect.left() + 6.,
            rect.y_range(),
            Stroke::new(1.5, p.border_default),
        );
    }
}

fn draw_card(
    ui: &mut Ui,
    studio: &StudioState,
    card: &ScriptCard,
    mutation: &mut Option<PendingCardMutation>,
) {
    let p = palette_for(studio.theme);
    let size = studio.scripts.font_size_px;
    let selected = studio.scripts.selected_span == Some(card.span);
    let fill = if selected { p.bg_selected } else { p.bg_raised };
    let jump = PendingCardMutation::JumpToText { span: card.span };
    match &card.kind {
        ScriptCardKind::If {
            condition,
            then_cards,
            else_cards,
            ..
        } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("If").size(size).strong().color(p.accent_text));
                ui.label(
                    RichText::new(condition)
                        .monospace()
                        .size(size - 1.)
                        .color(p.text_primary),
                );
            });
            branch(ui, studio, then_cards, mutation);
            if !else_cards.is_empty() {
                ui.label(
                    RichText::new("Otherwise")
                        .size(size - 1.)
                        .strong()
                        .color(p.accent_text),
                );
                branch(ui, studio, else_cards, mutation);
            }
        }
        ScriptCardKind::Say {
            text,
            literal_span,
            recipient,
        } => {
            Frame::NONE
                .fill(fill)
                .corner_radius(5.)
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Say a line")
                                .size(13.)
                                .strong()
                                .color(p.copper_text),
                        );
                        ui.label(
                            RichText::new(format!("to {recipient}"))
                                .size(12.5)
                                .monospace()
                                .color(p.text_secondary),
                        );
                        let slack = (ui.available_size_before_wrap().x - 36.).max(0.);
                        if slack > 0. {
                            ui.add_space(slack);
                        }
                        if control(
                            ui,
                            studio,
                            Glyph::Console,
                            "",
                            "Show in Text",
                            Role::Button,
                            false,
                        ) {
                            *mutation = Some(jump);
                        }
                    });
                    if let Some(span) = literal_span {
                        let mut buf = text.clone();
                        let response = ui.add(
                            TextEdit::singleline(&mut buf)
                                .font(FontId::proportional(size))
                                .desired_width(f32::INFINITY),
                        );
                        remember_editor_focus(&response);
                        note_line_box(ui.ctx(), cards_line_boxes_id(), response.id);
                        response.widget_info(|| {
                            WidgetInfo::labeled(Role::TextInput, true, "Dialogue line text")
                        });
                        if response.changed() {
                            *mutation = Some(PendingCardMutation::EditSay {
                                span: *span,
                                text: buf,
                            });
                        }
                    } else {
                        ui.label(
                            RichText::new(text)
                                .monospace()
                                .size(size - 1.)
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
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Remember")
                        .size(13.)
                        .strong()
                        .color(p.accent_text),
                );
                ui.label(
                    RichText::new(format!("{name} ="))
                        .size(size - 1.)
                        .monospace()
                        .color(p.text_primary),
                );
                if let Some(value) = bool_literal {
                    if ui
                        .selectable_label(*value, value.to_string())
                        .on_hover_text("Toggle this value in the script")
                        .clicked()
                    {
                        *mutation = Some(PendingCardMutation::ToggleBool {
                            span: *value_span,
                            val: !*value,
                        });
                    }
                } else {
                    ui.label(
                        RichText::new(value_summary)
                            .monospace()
                            .size(size - 1.)
                            .color(p.copper_text),
                    );
                    if edit_in_text(ui) {
                        *mutation = Some(jump);
                    }
                }
            });
        }
        ScriptCardKind::ActionCall {
            target,
            args_summary,
            ..
        } => {
            // The registered caption belongs to the card even when the draft is stale.
            let caption = action_card_caption(&studio.scripts.drafts.behavior_registry, card)
                .unwrap_or_else(|| format!("Action · {target}({args_summary})"));
            if source_card(ui, &caption, size, p.text_primary, fill) {
                *mutation = Some(jump);
            }
        }
        ScriptCardKind::AfterTicks {
            delay_summary,
            trigger,
        } => {
            let timer = format!("After {delay_summary} ticks emit {trigger}");
            if source_card(ui, &timer, size, p.copper_text, fill) {
                *mutation = Some(jump);
            }
        }
        ScriptCardKind::SourceBacked { summary } => {
            if source_card(ui, summary, size, p.text_secondary, fill) {
                *mutation = Some(jump);
            }
        }
    }
}

fn source_card(ui: &mut Ui, caption: &str, size: f32, color: Color32, fill: Color32) -> bool {
    Frame::NONE
        .fill(fill)
        .inner_margin(Margin::symmetric(10, 7))
        .corner_radius(5.)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(caption)
                        .monospace()
                        .size(size - 1.)
                        .color(color),
                );
                edit_in_text(ui)
            })
            .inner
        })
        .inner
}

fn edit_in_text(ui: &mut Ui) -> bool {
    let edit = ui.small_button("Edit in Text");
    edit.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Edit in Text"));
    edit.clicked()
}

fn draw_trigger_controls(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    groups: &[engine_script::EventCardGroup],
    stale: bool,
) {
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
}

fn draw_dialogue_panel(
    ui: &mut egui::Ui,
    groups: &[engine_script::EventCardGroup],
    stale: bool,
    mutation: &mut Option<PendingCardMutation>,
) {
    for group in groups {
        ui.strong(&group.title);
        let mut lines = Vec::new();
        crate::triggers::dialogue_lines(&group.cards, &group.trigger, &mut lines);
        for line in lines {
            ui.label(format!("{} · to {}", line.branch, line.recipient));
            if let Some(span) = line.literal {
                let mut edit = line.text.to_owned();
                let resp = ui.add_enabled(
                    !stale,
                    egui::TextEdit::singleline(&mut edit)
                        .id(egui::Id::unique(("dialogue_line", span.start))),
                );
                remember_editor_focus(&resp);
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
}

/// Tint leading keywords and full-line comments without rewriting text.
/// Byte offsets used by Cards and diagnostics still address the exact source.
fn source_layout(source: &str, font: &FontId, p: &PatinaPalette) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let mut append = |text: &str, color| {
        if !text.is_empty() {
            job.append(
                text,
                0.,
                egui::TextFormat {
                    font_id: font.clone(),
                    color,
                    ..Default::default()
                },
            );
        }
    };
    for line in source.split_inclusive('\n') {
        let rest = line.trim_start();
        if rest.starts_with('#') {
            append(line, p.text_tertiary);
            continue;
        }
        let token = rest.split_whitespace().next().unwrap_or("");
        let color = match token {
            "object" | "module" | "import" | "on" | "proc" | "verb" | "signal" | "state"
            | "param" => p.accent_text,
            "do" | "say" | "call" | "set" | "after" | "emit" => p.copper_text,
            "if" | "else" | "end" | "return" => p.info,
            _ => p.text_primary,
        };
        let end = line.len() - rest.len() + token.len();
        append(&line[..end], color);
        append(&line[end..], p.text_primary);
    }
    if source.is_empty() {
        job.append(
            "",
            0.,
            egui::TextFormat {
                font_id: font.clone(),
                color: p.text_primary,
                ..Default::default()
            },
        );
    }
    job
}

fn draw_text_editor(ui: &mut Ui, studio: &mut StudioState) {
    let p = palette_for(studio.theme);
    let font = FontId::monospace(studio.scripts.font_size_px);
    let pending_reveal = studio.scripts.reveal_span_in_text.take();
    let Some(doc) = studio.scripts.active_doc() else {
        ui.label("No active script selected.");
        return;
    };
    let highlighted = studio.scripts.selected_span;
    let err_lines: std::collections::BTreeSet<u32> = doc
        .compile
        .diagnostics
        .iter()
        .filter(|diag| diag.severity == DiagnosticSeverity::Error)
        .map(|diag| diag.span.line)
        .collect();
    let path = doc.asset_path.clone();
    let mut edit_buf = doc.source.clone();
    start_script_box_for(ui.ctx(), script_text_box_id(), doc);
    let mut layouter = |ui: &Ui, text: &dyn egui::TextBuffer, _width: f32| {
        ui.fonts_mut(|fonts| fonts.layout_job(source_layout(text.as_str(), &font, p)))
    };
    ScrollArea::both()
        .id_salt("patina_pscript_code_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.horizontal_top(|ui| {
                let last = edit_buf.split('\n').count().max(99);
                let numbers =
                    ui.painter()
                        .layout_no_wrap(last.to_string(), font.clone(), p.text_tertiary);
                ui.add_space(numbers.size().x + 23.);
                let width = ui.available_width();
                let mut te_out = TextEdit::multiline(&mut edit_buf)
                    .id(script_text_box_id())
                    .code_editor()
                    .font(font.clone())
                    .layouter(&mut layouter)
                    .margin(Margin::ZERO)
                    .frame(Frame::NONE)
                    .desired_rows(18)
                    .desired_width(width)
                    .lock_focus(true)
                    .show(ui);
                // Draw only the visible rows in the gutter. Each number uses
                // the baseline of its own laid-out row, including empty lines.
                let x = te_out.galley_pos.x - 12.;
                ui.painter().vline(
                    x,
                    ui.clip_rect().y_range(),
                    Stroke::new(1., p.border_subtle),
                );
                for (row, placed) in (1u32..).zip(&te_out.galley.rows) {
                    let y = te_out.galley_pos.y + placed.pos.y;
                    if y < ui.clip_rect().top() - font.size * 2. {
                        continue;
                    }
                    if y > ui.clip_rect().bottom() {
                        break;
                    }
                    let ink = if err_lines.contains(&row) {
                        p.error
                    } else if highlighted.is_some_and(|s| row >= s.line && row <= s.end_line) {
                        p.accent_text
                    } else {
                        p.text_tertiary
                    };
                    ui.painter().text(
                        Pos2::new(x - 10., y),
                        egui::Align2::RIGHT_TOP,
                        row.to_string(),
                        font.clone(),
                        ink,
                    );
                }
                if let Some(span) = pending_reveal {
                    let lo = byte_to_char_index(&edit_buf, span.range().start);
                    let hi =
                        byte_to_char_index(&edit_buf, span.range().end.max(span.range().start));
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
                        format!("Patina Script source editor for {}", path),
                    )
                });
                if te_out.response.changed() {
                    studio.update_active_script_source(edit_buf);
                    script_box_made(ui.ctx(), script_text_box_id(), studio.scripts.active_doc());
                }
            });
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

#[test]
fn source_layout_preserves_every_script_byte() {
    let p = palette_for(crate::state::StudioTheme::PatinaDark);
    for source in [
        "",
        "\n\n",
        "  # Rowan’s sign\r\nobject 樹\r\n\ton interact(player)\n    say \"🌿\" to player\n  end\nend\n",
    ] {
        let job = source_layout(source, &FontId::monospace(15.), p);
        assert_eq!(job.text, source);
        let end = job.sections.iter().fold(0, |cursor, section| {
            let start: usize = section.byte_range.start.into();
            let end: usize = section.byte_range.end.into();
            assert_eq!(start, cursor);
            assert!(source.get(start..end).is_some());
            end
        });
        assert_eq!(end, source.len());
    }
}

#[test]
fn script_strip_navigates_real_panels_without_discarding_the_draft() {
    use egui::accesskit::{Action, ActionRequest, NodeId, TreeId};
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    crate::theme::install_studio_fonts(&ctx);
    let mut state = StudioUiInteraction::new();
    let mut studio = StudioState::new_with_sample();
    studio.apply_script_showcase(ScriptViewMode::Cards);
    let draft = studio.scripts.active_doc().unwrap().draft_rev;
    let mut frame = |studio: &mut StudioState, width: f32, click: Option<NodeId>| {
        state.visible_panels.clear();
        let mut input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 540.))),
            ..Default::default()
        };
        if let Some(target_node) = click {
            input
                .events
                .push(egui::Event::AccessKitActionRequest(ActionRequest {
                    action: Action::Click,
                    target_tree: TreeId::ROOT,
                    target_node,
                    data: None,
                }));
        }
        let mut out = ctx.run_ui(input, |ui| {
            draw_script_workspace(
                ui,
                &ctx,
                studio,
                &mut state,
                egui::TextureId::default(),
                width < 1180.,
            );
        });
        out.textures_delta.clear();
        let tree = out.platform_output.accesskit_update.unwrap();
        let nodes = tree
            .nodes
            .into_iter()
            .filter_map(|(id, node)| Some((node.label()?.to_owned(), id)))
            .collect::<std::collections::BTreeMap<_, _>>();
        (state.visible_panels.clone(), nodes)
    };
    let (wide, _) = frame(&mut studio, 1440., None);
    assert!(wide.contains(&"script_outline") && wide.contains(&"script_help"));
    // On the narrow surface, a refused Files click must not dismiss Help.
    studio.scripts.set_help_open(true);
    let (_, controls) = frame(&mut studio, 800., None);
    let files = controls["Project Files (Ctrl+Shift+E)"];
    let before = studio.controls();
    let active = studio.files.active_tab;
    let gesture = studio.start_gesture();
    let revision = studio.view_revision();
    let (visible, _) = frame(&mut studio, 800., Some(files));
    assert!(visible.contains(&"script_help") && !visible.contains(&"files"));
    assert_eq!(studio.controls(), before);
    assert_eq!(studio.view_revision(), revision);
    assert_eq!(studio.files.active_tab, active);
    assert!(!studio.files.request_filter_focus && !studio.files.request_tree_focus);
    studio.undo.end_gesture(gesture);

    let (visible, _) = frame(&mut studio, 800., Some(files));
    assert!(visible.contains(&"files") && !visible.contains(&"script_help"));
    assert_eq!(studio.controls().files_focus, FileFocus::Tree);
    assert_eq!(studio.view_revision(), revision.checked_add(1).unwrap());
    let focused = || ctx.memory(|m| m.focused());
    let tree = Id::unique("patina_files_tree_keyboard_host");
    assert_eq!(focused(), Some(tree));

    let search = ViewportOp::Studio {
        controls: StudioPatch {
            files_focus: Some(FileFocus::Search),
            ..Default::default()
        },
    };
    studio
        .apply_viewport(&[search], studio.view_revision(), false)
        .unwrap();
    let (_, controls) = frame(&mut studio, 800., None);
    let filter = Id::unique("patina_files_filter_input");
    assert_eq!(focused(), Some(filter));
    let gesture = studio.start_gesture();
    let (visible, _) = frame(&mut studio, 800., Some(controls["Outline"]));
    assert!(visible.contains(&"files"));
    assert_eq!(studio.controls().files_focus, FileFocus::Search);
    assert_eq!(focused(), Some(filter));
    studio.undo.end_gesture(gesture);
    for target in [FileFocus::Tree, FileFocus::None] {
        studio
            .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
            .unwrap();
        let (visible, _) = frame(&mut studio, 800., None);
        assert_eq!(studio.controls().files_focus, target);
        if target == FileFocus::Tree {
            assert_eq!(focused(), Some(tree));
        } else {
            assert!(visible.contains(&"script_outline"));
        }
    }
    assert_eq!(studio.controls(), before);
    assert_eq!(studio.files.active_tab, active);
    assert_eq!(studio.scripts.active_doc().unwrap().draft_rev, draft);

    let (_, controls) = frame(&mut studio, 800., None);
    frame(&mut studio, 800., Some(controls["Dialogue"]));
    let (_, expanded) = frame(&mut studio, 800., None);
    assert!(expanded.contains_key("Add dialogue line"));
    for (button, shown, hidden) in [
        ("Text code view for .pscript", "script_text", "script_cards"),
        (
            "Toggle offline Patina Script Help manual (F1)",
            "script_help",
            "script_outline",
        ),
        ("Project Files (Ctrl+Shift+E)", "files", "script_help"),
        ("Outline", "script_outline", "files"),
        (
            "Find and replace in script (Ctrl+F)",
            "script_find",
            "files",
        ),
        ("Problems", "script_problems", "script_outline"),
    ] {
        let (_, controls) = frame(&mut studio, 800., None);
        frame(&mut studio, 800., Some(controls[button]));
        let (visible, _) = frame(&mut studio, 800., None);
        assert!(
            visible.contains(&shown) && !visible.contains(&hidden),
            "{button} {visible:?}"
        );
    }
    let (_, controls) = frame(&mut studio, 800., None);
    frame(&mut studio, 800., Some(controls["Return to Map workspace"]));
    assert_eq!(studio.scripts.surface, WorkspaceSurface::Map);
    assert_eq!(studio.scripts.active_doc().unwrap().draft_rev, draft);
}
