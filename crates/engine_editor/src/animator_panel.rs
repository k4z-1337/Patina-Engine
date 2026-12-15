//! State-machine editing shares the scene property command and imported-sprite tick sampler.
use crate::{StudioState, animator_drafts::AnimatorDrafts};
use egui::{ComboBox, DragValue, Ui};
use engine_core::animator::{
    Comparison, Condition, Definition, Mode, Parameter, State, Transition,
};
use engine_scene::{SceneEntityId, sprite_source::SpriteSource};
use engine_sprite::project::animator::{Cue, Edge, Input, sample};
use serde_json::Value;
/// The Inspector's animator section. Its drafts live in [`StudioState::animator_drafts`]; the
/// panel keeps only the preview it draws.
#[derive(Default)]
pub(super) struct Panel {
    origin: Option<u64>,
    state_name: String,
    param_name: String,
    rule_name: String,
    preview_ticks: u32,
    inputs: Vec<Cue>,
    picture: Option<(egui::TextureHandle, String)>,
    problem: Option<String>,
}
impl Panel {
    pub(super) fn draw(
        &mut self,
        ui: &mut Ui,
        studio: &mut StudioState,
        id: SceneEntityId,
        definition: Option<&Value>,
        source: Option<&Value>,
    ) {
        if self.origin != Some(studio.undo.origin()) {
            *self = Self {
                origin: Some(studio.undo.origin()),
                preview_ticks: 1,
                ..Self::default()
            };
        }
        // The drafts are taken out of Studio's state for the frame, so the section can apply
        // through `studio` while editing them, and put back after.
        let mut drafts = std::mem::take(&mut studio.animator_drafts);
        self.draw_drafts(ui, studio, &mut drafts, id, definition, source);
        studio.animator_drafts = drafts;
    }
    fn draw_drafts(
        &mut self,
        ui: &mut Ui,
        studio: &mut StudioState,
        drafts: &mut AnimatorDrafts,
        id: SceneEntityId,
        definition: Option<&Value>,
        source: Option<&Value>,
    ) {
        let Some(value) = definition else {
            if studio.pie.is_none() && ui.button("Add sprite animator").clicked() {
                let mut def = Definition::default();
                if let Some(clip) = source.and_then(|s| s["clip"].as_str()) {
                    def.states.get_mut("idle").unwrap().clip = clip.into();
                }
                Self::apply(studio, drafts, id, &def);
            }
            return;
        };
        // Selecting another entity parks the previous one's unapplied edits rather than
        // dropping them; selecting it again brings them back.
        match drafts.select(id, value) {
            None => return,
            Some(true) => {
                self.picture = None;
                self.inputs.clear();
                self.preview_ticks = 1;
                self.problem = None;
            }
            Some(false) => {}
        }
        ui.collapsing("Sprite animator", |ui| {
            ui.add_enabled_ui(studio.pie.is_none(), |ui| {
                if drafts.changed_under_draft(value) {
                    ui.label("The applied animator changed. Apply animator replaces that change with this draft.");
                }
                self.states(ui, drafts.draft_mut());
                self.parameters(ui, drafts.draft_mut());
                self.rules(ui, drafts.draft_mut());
                let valid = drafts.draft().validate();
                let changed = serde_json::to_value(drafts.draft()).is_ok_and(|v| &v != value);
                if let Err(e) = &valid {
                    ui.label(e);
                }
                if ui
                    .add_enabled(
                        changed && valid.is_ok(),
                        egui::Button::new("Apply animator"),
                    )
                    .clicked()
                {
                    let def = drafts.draft().clone();
                    Self::apply(studio, drafts, id, &def);
                }
            });
            if let Some(root) = &studio.files.project_root
                && let Some(src) =
                    source.and_then(|s| serde_json::from_value::<SpriteSource>(s.clone()).ok())
            {
                ui.collapsing("Preview fixed ticks", |ui| {
                    ui.add(
                        DragValue::new(&mut self.preview_ticks)
                            .range(1..=3600)
                            .prefix("Tick "),
                    );
                    let names: Vec<_> = drafts.draft().parameters.keys().cloned().collect();
                    let mut delete = None;
                    for (i, input) in self.inputs.iter_mut().enumerate() {
                        ui.push_id(("input", i), |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.add(
                                    DragValue::new(&mut input.tick)
                                        .range(1..=3600)
                                        .prefix("Tick "),
                                );
                                let old = input.parameter.clone();
                                choice(
                                    ui,
                                    "parameter",
                                    &mut input.parameter,
                                    names.iter().cloned(),
                                );
                                if old != input.parameter
                                    && let Some(p) = drafts.draft().parameters.get(&input.parameter)
                                {
                                    input.value = input_for(p);
                                }
                                match &mut input.value {
                                    Input::Bool(v) => {
                                        ui.checkbox(v, "On");
                                    }
                                    Input::Int(v) => {
                                        ui.add(DragValue::new(v));
                                    }
                                    Input::Trigger(v) => {
                                        let mut fire = matches!(v, Edge::Fire);
                                        if ui.checkbox(&mut fire, "Fire").changed() {
                                            *v = if fire { Edge::Fire } else { Edge::Clear };
                                        }
                                    }
                                }
                                if ui.small_button("Remove").clicked() {
                                    delete = Some(i);
                                }
                            })
                        });
                    }
                    if let Some(i) = delete {
                        self.inputs.remove(i);
                    }
                    if let Some((id, kind)) = drafts.draft().parameters.first_key_value()
                        && self.inputs.len() < 512
                        && ui.button("Add input").clicked()
                    {
                        self.inputs.push(Cue {
                            tick: self.preview_ticks,
                            parameter: id.clone(),
                            value: input_for(kind),
                        });
                    }
                    if ui.button("Sample frame").clicked() {
                        self.inputs.sort_by_key(|i| i.tick);
                        match sample(
                            root,
                            &src,
                            drafts.draft().clone(),
                            self.preview_ticks,
                            60,
                            &self.inputs,
                        ) {
                            Ok(p) => {
                                let im = egui::ColorImage::from_rgba_unmultiplied(
                                    [p.image.width as usize, p.image.height as usize],
                                    &p.image.rgba8,
                                );
                                let tex = ui.ctx().load_texture(
                                    "animator sample",
                                    im,
                                    egui::TextureOptions::NEAREST,
                                );
                                self.picture = Some((
                                    tex,
                                    format!(
                                        "{} · {} · frame {}",
                                        p.sample.state.state, p.sample.clip, p.sample.frame
                                    ),
                                ));
                                self.problem = None;
                            }
                            Err(e) => {
                                self.picture = None;
                                self.problem = Some(e);
                            }
                        }
                    }
                    if let Some((texture, label)) = &self.picture {
                        let size = texture.size_vec2();
                        let scale = (128. / size.x.max(size.y)).min(4.);
                        ui.image((texture.id(), size * scale));
                        ui.label(label);
                    }
                    if let Some(e) = &self.problem {
                        ui.label(e);
                    }
                });
            }
        });
    }
    fn apply(
        studio: &mut StudioState,
        drafts: &mut AnimatorDrafts,
        id: SceneEntityId,
        def: &Definition,
    ) {
        studio.last_error_banner = studio
            .set_entity_property(
                id,
                "engine.animator",
                "definition",
                serde_json::to_value(def).unwrap(),
                None,
            )
            .map(|()| drafts.forget(id))
            .err()
            .map(|e| e.to_string());
    }
    fn states(&mut self, ui: &mut Ui, draft: &mut Definition) {
        ui.label("Entry state");
        choice(
            ui,
            "initial",
            &mut draft.initial,
            draft.states.keys().cloned(),
        );
        let mut remove = None;
        for (id, s) in &mut draft.states {
            ui.push_id(("state", id), |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(id);
                    ui.label("Clip");
                    ui.text_edit_singleline(&mut s.clip);
                    ComboBox::from_id_salt("mode")
                        .selected_text(format!("{:?}", s.mode))
                        .show_ui(ui, |ui| {
                            for v in [Mode::Authored, Mode::Loop, Mode::Once, Mode::PingPong] {
                                ui.selectable_value(&mut s.mode, v, format!("{v:?}"));
                            }
                        });
                    if ui.small_button("Remove state").clicked() {
                        remove = Some(id.clone());
                    }
                })
            });
        }
        if let Some(s) = remove {
            draft.states.remove(&s);
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("State ID");
            ui.text_edit_singleline(&mut self.state_name);
            if ui
                .add_enabled(
                    engine_core::animator::valid_id(&self.state_name)
                        && !draft.states.contains_key(&self.state_name),
                    egui::Button::new("Add state"),
                )
                .clicked()
            {
                let id = std::mem::take(&mut self.state_name);
                draft.states.insert(
                    id.clone(),
                    State {
                        clip: id,
                        mode: Mode::Authored,
                    },
                );
            }
        });
    }
    fn parameters(&mut self, ui: &mut Ui, draft: &mut Definition) {
        ui.collapsing("Parameters", |ui| {
            let mut remove = None;
            for (id, p) in &mut draft.parameters {
                ui.push_id(id, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(id);
                        ComboBox::from_id_salt("type")
                            .selected_text(kind(p))
                            .show_ui(ui, |ui| {
                                for v in [
                                    Parameter::Bool { default: false },
                                    Parameter::Int { default: 0 },
                                    Parameter::Trigger,
                                ] {
                                    if ui.selectable_label(kind(&v) == kind(p), kind(&v)).clicked()
                                        && kind(&v) != kind(p)
                                    {
                                        *p = v;
                                    }
                                }
                            });
                        match p {
                            Parameter::Bool { default } => {
                                ui.checkbox(default, "Default");
                            }
                            Parameter::Int { default } => {
                                ui.add(DragValue::new(default).prefix("Default "));
                            }
                            _ => {}
                        }
                        if ui.small_button("Remove").clicked() {
                            remove = Some(id.clone());
                        }
                    })
                });
            }
            if let Some(key) = remove {
                draft.parameters.remove(&key);
            }
            ui.horizontal_wrapped(|ui| {
                ui.label("Parameter ID");
                ui.text_edit_singleline(&mut self.param_name);
                if ui
                    .add_enabled(
                        engine_core::animator::valid_id(&self.param_name)
                            && !draft.parameters.contains_key(&self.param_name),
                        egui::Button::new("Add parameter"),
                    )
                    .clicked()
                {
                    draft
                        .parameters
                        .insert(std::mem::take(&mut self.param_name), Parameter::Trigger);
                }
            });
        });
    }
    fn rules(&mut self, ui: &mut Ui, draft: &mut Definition) {
        ui.collapsing("Transitions", |ui| {
            let states: Vec<_> = draft.states.keys().cloned().collect();
            let params = &draft.parameters;
            let mut remove = None;
            let mut up = None;
            for (i, t) in draft.transitions.iter_mut().enumerate() {
                ui.push_id(("rule", i), |ui| {
                    ui.collapsing(&t.id, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("From");
                            let mut source = t.from.clone().unwrap_or_else(|| "*".into());
                            choice(
                                ui,
                                "from",
                                &mut source,
                                std::iter::once("*".into()).chain(states.iter().cloned()),
                            );
                            t.from = (source != "*").then_some(source);
                            ui.label("To");
                            choice(ui, "to", &mut t.to, states.iter().cloned());
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.add(DragValue::new(&mut t.priority).prefix("Priority "));
                            ui.add(DragValue::new(&mut t.min_ticks).prefix("Minimum ticks "));
                            ui.checkbox(&mut t.on_finished, "Clip finished");
                        });
                        let mut delete = None;
                        for (j, c) in t.conditions.iter_mut().enumerate() {
                            ui.push_id(j, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    let mut key = match c {
                                        Condition::Bool { parameter, .. }
                                        | Condition::Int { parameter, .. }
                                        | Condition::Trigger { parameter } => parameter.clone(),
                                    };
                                    if choice(ui, "parameter", &mut key, params.keys().cloned())
                                        && let Some(p) = params.get(&key)
                                    {
                                        *c = condition(key, p);
                                    }
                                    match c {
                                        Condition::Bool { equals, .. } => {
                                            ui.checkbox(equals, "Equals true");
                                        }
                                        Condition::Int { op, value, .. } => {
                                            ComboBox::from_id_salt("op")
                                                .selected_text(format!("{op:?}"))
                                                .show_ui(ui, |ui| {
                                                    for o in [
                                                        Comparison::Eq,
                                                        Comparison::Ne,
                                                        Comparison::Lt,
                                                        Comparison::Le,
                                                        Comparison::Gt,
                                                        Comparison::Ge,
                                                    ] {
                                                        ui.selectable_value(
                                                            op,
                                                            o,
                                                            format!("{o:?}"),
                                                        );
                                                    }
                                                });
                                            ui.add(DragValue::new(value));
                                        }
                                        _ => {}
                                    }
                                    if ui.small_button("Remove condition").clicked() {
                                        delete = Some(j);
                                    }
                                })
                            });
                        }
                        if let Some(j) = delete {
                            t.conditions.remove(j);
                        }
                        if let Some((key, p)) = params.first_key_value()
                            && ui.button("Add condition").clicked()
                        {
                            t.conditions.push(condition(key.clone(), p));
                        }
                        ui.horizontal(|ui| {
                            if i > 0 && ui.button("Move earlier").clicked() {
                                up = Some(i);
                            }
                            if ui.button("Remove transition").clicked() {
                                remove = Some(i);
                            }
                        });
                    })
                });
            }
            if let Some(i) = up {
                draft.transitions.swap(i, i - 1);
            } else if let Some(i) = remove {
                draft.transitions.remove(i);
            }
            ui.horizontal_wrapped(|ui| {
                ui.label("Transition ID");
                ui.text_edit_singleline(&mut self.rule_name);
                if let Some(to) = states.first()
                    && ui
                        .add_enabled(
                            engine_core::animator::valid_id(&self.rule_name)
                                && !draft.transitions.iter().any(|t| t.id == self.rule_name),
                            egui::Button::new("Add transition"),
                        )
                        .clicked()
                {
                    draft.transitions.push(Transition {
                        id: std::mem::take(&mut self.rule_name),
                        from: None,
                        to: to.clone(),
                        priority: 0,
                        min_ticks: 0,
                        on_finished: false,
                        conditions: vec![],
                    });
                }
            });
        });
    }
}
fn choice(
    ui: &mut Ui,
    id: &str,
    selected: &mut String,
    options: impl Iterator<Item = String>,
) -> bool {
    let mut changed = false;
    ComboBox::from_id_salt(id)
        .selected_text(selected.as_str())
        .show_ui(ui, |ui| {
            for opt in options {
                changed |= ui.selectable_value(selected, opt.clone(), opt).changed();
            }
        });
    changed
}
fn kind(p: &Parameter) -> &str {
    match p {
        Parameter::Bool { .. } => "Boolean",
        Parameter::Int { .. } => "Integer",
        Parameter::Trigger => "Trigger",
    }
}
fn input_for(p: &Parameter) -> Input {
    match p {
        Parameter::Bool { default } => Input::Bool(*default),
        Parameter::Int { default } => Input::Int(*default),
        Parameter::Trigger => Input::Trigger(Edge::Fire),
    }
}
fn condition(parameter: String, p: &Parameter) -> Condition {
    match p {
        Parameter::Bool { default } => Condition::Bool {
            parameter,
            equals: *default,
        },
        Parameter::Int { default } => Condition::Int {
            parameter,
            op: Comparison::Eq,
            value: *default,
        },
        Parameter::Trigger => Condition::Trigger { parameter },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::drafts::UnsavedDraft;

    #[test]
    fn an_unapplied_animator_edit_is_unsaved_until_applied_or_discarded() {
        let mut studio = StudioState::new_with_sample();
        let id = *studio.doc.entities.keys().next().unwrap();
        let def = Definition::default();
        studio
            .set_entity_property(
                id,
                "engine.animator",
                "definition",
                serde_json::to_value(&def).unwrap(),
                None,
            )
            .unwrap();
        studio.undo.mark_saved();
        let mut ui = crate::ui::StudioUiInteraction::new();
        let applied = serde_json::to_value(&def).unwrap();
        assert_eq!(studio.animator_drafts.select(id, &applied), Some(true));
        assert!(
            studio.unsaved_drafts().is_empty(),
            "an unchanged draft is clean"
        );
        assert!(!studio.has_any_unsaved_changes());
        studio
            .animator_drafts
            .draft_mut()
            .states
            .get_mut("idle")
            .unwrap()
            .clip = "walk".into();
        // The draft is Studio state: it is read, with the definition the Inspector shows, with
        // no frame drawn.
        let read = studio.unsaved_drafts();
        assert!(matches!(
            &read[..],
            [UnsavedDraft::Animator { entity, definition, .. }]
                if *entity == id.0 && definition["states"]["idle"]["clip"] == "walk"
        ));
        assert_eq!(
            serde_json::to_value(&read).unwrap()[0]["entity"],
            id.0.to_string(),
            "entity IDs read as decimal strings"
        );
        assert!(!studio.request_close_window(), "closing asks first");
        studio.modal = None;

        // Save applies it through the undoable property command.
        ui.save_unsaved_drafts(&mut studio).unwrap();
        assert!(studio.unsaved_drafts().is_empty());
        let applied =
            studio.doc.entities[&id].components["engine.animator"]["definition"]["states"]["idle"]
                ["clip"]
                .clone();
        assert_eq!(applied, "walk");
        assert!(studio.undo.is_dirty(), "the scene now holds the edit");

        studio
            .animator_drafts
            .draft_mut()
            .states
            .get_mut("idle")
            .unwrap()
            .clip = "run".into();
        assert!(!studio.unsaved_drafts().is_empty());
        ui.discard_unsaved_drafts(&mut studio);
        assert!(studio.unsaved_drafts().is_empty());
    }

    #[test]
    fn saving_during_play_keeps_the_animator_draft_for_after_stop() {
        let mut studio = StudioState::new_with_sample();
        let id = *studio.doc.entities.keys().next().unwrap();
        let def = serde_json::to_value(Definition::default()).unwrap();
        studio
            .set_entity_property(id, "engine.animator", "definition", def.clone(), None)
            .unwrap();
        studio.undo.mark_saved();
        let authored = studio.doc.clone();
        assert_eq!(studio.animator_drafts.select(id, &def), Some(true));
        studio
            .animator_drafts
            .draft_mut()
            .states
            .get_mut("idle")
            .unwrap()
            .clip = "walk".into();
        let edited = studio.unsaved_drafts();
        assert_eq!(studio.animator_drafts.unsaved(), [id]);

        studio.start_play().unwrap();
        let err = studio.save_unsaved_drafts().unwrap_err().to_lowercase();
        assert!(err.contains("stop") && err.contains("play"), "{err}");
        assert!(studio.pie.is_some());
        assert_eq!(studio.unsaved_drafts(), edited);
        assert_eq!(studio.doc, authored);
        assert!(!studio.undo.is_dirty());

        studio.stop_play();
        assert_eq!(studio.unsaved_drafts(), edited);
        studio.save_unsaved_drafts().unwrap();
        assert!(studio.unsaved_drafts().is_empty());
        assert_eq!(
            studio.doc.entities[&id].components["engine.animator"]["definition"]["states"]["idle"]
                ["clip"],
            "walk"
        );
        studio.undo().unwrap();
        assert_eq!(studio.doc, authored);
    }

    /// Draw the Inspector's animator section for `id`, as Studio does each frame.
    fn draw_for(panel: &mut Panel, studio: &mut StudioState, id: SceneEntityId) {
        let resolved = studio.doc.entities[&id]
            .resolve_components(&studio.registry, &studio.prefabs)
            .unwrap();
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(Default::default(), |ui| {
            panel.draw(
                ui,
                studio,
                id,
                resolved
                    .get("engine.animator")
                    .and_then(|v| v.get("definition")),
                resolved.get("engine.sprite_source"),
            );
        });
        output.textures_delta.clear();
    }

    #[test]
    fn selecting_another_entity_keeps_an_unapplied_animator_draft() {
        let mut studio = StudioState::new_with_sample();
        let ids: Vec<_> = studio.doc.entities.keys().copied().take(2).collect();
        let (a, b) = (ids[0], ids[1]);
        let def = serde_json::to_value(Definition::default()).unwrap();
        for id in [a, b] {
            studio
                .set_entity_property(id, "engine.animator", "definition", def.clone(), None)
                .unwrap();
        }
        studio.undo.mark_saved();
        let mut panel = Panel::default();
        draw_for(&mut panel, &mut studio, a);
        studio
            .animator_drafts
            .draft_mut()
            .states
            .get_mut("idle")
            .unwrap()
            .clip = "walk".into();
        assert_eq!(studio.animator_drafts.unsaved(), [a]);

        // Selecting B keeps A's edit, still counted for the unsaved-changes prompt.
        draw_for(&mut panel, &mut studio, b);
        assert_eq!(
            *studio.animator_drafts.draft(),
            Definition::default(),
            "B shows its own machine"
        );
        assert_eq!(studio.animator_drafts.unsaved(), [a]);
        // Selecting A again brings the edit back.
        draw_for(&mut panel, &mut studio, a);
        assert_eq!(studio.animator_drafts.draft().states["idle"].clip, "walk");
        assert_eq!(studio.animator_drafts.unsaved(), [a]);

        // An edit on B too: Save applies both through the undoable property command.
        draw_for(&mut panel, &mut studio, b);
        studio
            .animator_drafts
            .draft_mut()
            .states
            .get_mut("idle")
            .unwrap()
            .clip = "run".into();
        assert_eq!(studio.animator_drafts.unsaved(), [a, b]);
        let revision = studio.undo.revision();
        studio.save_unsaved_drafts().unwrap();
        assert!(studio.animator_drafts.unsaved().is_empty());
        let clip = |studio: &StudioState, id: SceneEntityId| {
            studio.doc.entities[&id].components["engine.animator"]["definition"]["states"]
                ["idle"]["clip"]
                .clone()
        };
        assert_eq!(
            (clip(&studio, a), clip(&studio, b)),
            ("walk".into(), "run".into())
        );
        assert_eq!(studio.undo.revision(), revision + 2);
        studio.undo().unwrap();
        assert_eq!(clip(&studio, a), "walk", "undo reverts one apply at a time");

        // Discard drops parked drafts too.
        draw_for(&mut panel, &mut studio, a);
        studio
            .animator_drafts
            .draft_mut()
            .states
            .get_mut("idle")
            .unwrap()
            .clip = "jump".into();
        draw_for(&mut panel, &mut studio, b);
        studio.discard_unsaved_drafts();
        assert!(studio.animator_drafts.unsaved().is_empty());
        draw_for(&mut panel, &mut studio, a);
        assert_eq!(studio.animator_drafts.draft().states["idle"].clip, "walk");
    }
}
