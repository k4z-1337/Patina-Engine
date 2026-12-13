//! The inspector's destruction check for an `engine.destructible` entity: the same
//! [`inspect`] MCP `destruction` (validate, report) runs, so Studio and an agent
//! see the same findings, supports and weak points. It only reads; settings change through
//! the reflected component's fields, which are undoable like any other edit.
use crate::StudioState;
use engine_destruction::{Hit, PieceId, journal::DamageKind};
use engine_scene::{
    SceneEntityId,
    destruction::{COMPONENT, Preview, Severity, StructureReport, inspect, preview},
};
use serde_json::{Value, json};

pub(super) struct Panel {
    /// The entity and scene revision `report` describes.
    checked: Option<(SceneEntityId, u64)>,
    report: Option<Result<StructureReport, String>>,
    /// The test hit: kind and energy in joules.
    kind: DamageKind,
    amount: f32,
    tested: Option<Result<Preview, String>>,
    /// The latest hit queued in Play.
    played: Option<Result<String, String>>,
}

impl Default for Panel {
    fn default() -> Self {
        Self {
            checked: None,
            report: None,
            kind: DamageKind::Melee,
            amount: 400.0,
            tested: None,
            played: None,
        }
    }
}

/// Recipes the inspector offers in one click, as the reflected `recipe` value.
pub(super) fn recipe(name: &str) -> Value {
    match name {
        "crate" => json!({"shape":"grid","size_m":[0.8,0.8,0.8],"cells":[4,1,1]}),
        _ => json!({"shape":"brick_wall","size_m":[4.0,2.0,0.2],"brick_m":[0.4,0.1]}),
    }
}

impl Panel {
    /// Check `id` again now (the cooked file may have changed on disk).
    pub(super) fn refresh(&mut self, studio: &StudioState, id: SceneEntityId) {
        self.checked = Some((id, studio.undo.revision()));
        self.tested = None;
        let reports = inspect(
            studio.files.project_root.as_deref(),
            &studio.doc,
            &studio.registry,
            &studio.prefabs,
            Some(id),
        );
        self.report = Some(match reports {
            Ok(mut r) if r.len() == 1 => Ok(r.remove(0)),
            Ok(_) => Err("No destructible on this entity.".into()),
            Err(e) => Err(format!("{} ({})", e.message, e.code)),
        });
    }

    /// The latest check.
    #[cfg(test)]
    pub(super) fn report(&self) -> Option<&Result<StructureReport, String>> {
        self.report.as_ref()
    }

    /// Hit a sandbox copy of `id`'s structure once at its centre with the panel's hit, as
    /// MCP `destruction` preview does. The scene is not changed.
    pub(super) fn test(&mut self, studio: &StudioState, id: SceneEntityId) {
        let centre = match &self.report {
            Some(Ok(r)) => r.analysis.as_ref().map(|a| a.centre_m),
            _ => None,
        };
        let Some(c) = centre else {
            self.tested = Some(Err("Fix the findings above before testing.".into()));
            return;
        };
        #[allow(
            clippy::cast_possible_truncation,
            reason = "hit positions are f32 in the journal"
        )]
        let position = c.map(|v| v as f32);
        let hit = Hit {
            piece: PieceId(0),
            kind: self.kind,
            amount: self.amount,
            position,
            direction: [0.0, 0.0, -1.0],
            source: 0,
        };
        self.tested = Some(
            preview(
                studio.files.project_root.as_deref(),
                &studio.doc,
                &studio.registry,
                &studio.prefabs,
                id,
                &[hit],
            )
            .map_err(|e| format!("{} ({})", e.message, e.code)),
        );
    }

    /// Queue a hit of the panel's kind and energy at the structure's centre in Play; the
    /// Play recorder lands and journals it on the next tick, as MCP's `debug_session` hit.
    pub(super) fn hit_in_play(&mut self, studio: &mut StudioState, id: SceneEntityId) {
        let centre = match &self.report {
            Some(Ok(r)) => r.analysis.as_ref().map(|a| a.centre_m),
            _ => None,
        };
        let at = studio.play_destruction().and_then(|(d, _)| {
            let view = d.view(engine_destruction::StructureId(id.0))?;
            let c = centre?;
            view.to_px([c[0], c[1]])
        });
        self.played = Some(match at {
            None => Err("This destructible is not standing in Play.".into()),
            Some(position) => studio
                .queue_hit_in_play(crate::replay::PlayHit {
                    target: id,
                    kind: self.kind,
                    amount: self.amount,
                    position,
                })
                .map(|()| "Hit queued for the next tick.".to_owned())
                .map_err(|i| format!("{} ({})", i.hint, i.code)),
        });
    }

    /// The latest test.
    #[cfg(test)]
    pub(super) fn tested(&self) -> Option<&Result<Preview, String>> {
        self.tested.as_ref()
    }

    pub(super) fn draw(&mut self, ui: &mut egui::Ui, studio: &mut StudioState, id: SceneEntityId) {
        if self.checked != Some((id, studio.undo.revision())) {
            self.refresh(studio, id);
        }
        egui::CollapsingHeader::new("Destruction check")
            .id_salt(("destruction_check", id.0))
            .default_open(true)
            .show(ui, |ui| {
                if ui
                    .small_button("Check again")
                    .on_hover_text("Re-read the cooked structure from disk.")
                    .clicked()
                {
                    self.refresh(studio, id);
                }
                match &self.report {
                    None => {}
                    Some(Err(e)) => {
                        ui.colored_label(ui.visuals().error_fg_color, e);
                    }
                    Some(Ok(r)) => show(ui, r),
                }
                // Cooking sets the reflected recipe field, so it is one undoable edit.
                let mut cook = None;
                ui.horizontal(|ui| {
                    if ui.button("Cook as brick wall").clicked() {
                        cook = Some(recipe("brick_wall"));
                    }
                    if ui.button("Cook as crate").clicked() {
                        cook = Some(recipe("crate"));
                    }
                });
                if let Some(value) = cook {
                    studio.last_error_banner = studio
                        .set_entity_property(id, COMPONENT, "recipe", value, None)
                        .err()
                        .map(|e| e.to_string());
                }
                ui.separator();
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt(("destruction_kind", id.0))
                        .selected_text(kind_name(self.kind))
                        .show_ui(ui, |ui| {
                            for k in [
                                DamageKind::Melee,
                                DamageKind::Bullet,
                                DamageKind::Explosive,
                                DamageKind::Impact,
                                DamageKind::Debris,
                            ] {
                                ui.selectable_value(&mut self.kind, k, kind_name(k));
                            }
                        });
                    ui.add(
                        egui::DragValue::new(&mut self.amount)
                            .range(0.0..=1.0e7)
                            .suffix(" J"),
                    );
                    if ui
                        .button("Test hit")
                        .on_hover_text(
                            "Hit a sandbox copy at its centre; the scene is not changed.",
                        )
                        .clicked()
                    {
                        self.test(studio, id);
                    }
                    if studio.pie.is_some()
                        && ui
                            .button("Hit in Play")
                            .on_hover_text(
                                "Hit the running Play session at the centre. Recorded in the \
                                 Play journal like MCP's debug_session hit.",
                            )
                            .clicked()
                    {
                        self.hit_in_play(studio, id);
                    }
                });
                if let Some((d, _)) = studio.play_destruction()
                    && let Some(s) = d.summary().into_iter().find(|s| s.structure.0 == id.0)
                {
                    ui.label(format!(
                        "In Play: {} pieces standing, {} falling, {} waiting, {} rubble.",
                        s.intact, s.falling, s.waiting, s.rubble
                    ));
                    if s.sagging > 0 || s.max_stress > 0.5 {
                        ui.label(format!(
                            "Worst joint at {:.0}% of capacity; {} pieces sagging.",
                            s.max_stress * 100.0,
                            s.sagging
                        ));
                    }
                }
                if let Some(Err(e) | Ok(e)) = &self.played {
                    ui.label(e);
                }
                match &self.tested {
                    None => {}
                    Some(Err(e)) => {
                        ui.colored_label(ui.visuals().error_fg_color, e);
                    }
                    Some(Ok(p)) => {
                        ui.label(format!(
                            "Test: {} bonds broke, {} pieces came loose.",
                            p.bonds_broken, p.pieces_loose
                        ));
                    }
                }
            });
    }
}

fn show(ui: &mut egui::Ui, r: &StructureReport) {
    ui.label(format!(
        "Preset {}, material {}.",
        r.preset.as_str(),
        r.material.as_str()
    ));
    if let Some(a) = &r.analysis {
        ui.label(format!(
            "{} pieces ({} anchors), {} bonds, {:.0} kg. {} unsupported in {} islands; {} overloaded at rest.",
            a.pieces,
            a.anchors,
            a.bonds,
            a.mass_kg,
            a.unsupported.len(),
            a.islands.len(),
            a.overloaded
        ));
        ui.weak(format!(
            "Analysis: {} work units, {} ticks at the desktop budget. Bodies cap: {} in 3D, {} in 2D.",
            a.analysis_units,
            a.analysis_ticks,
            cap(a.budgets_3d.active_bodies),
            cap(a.budgets_2d.active_bodies),
        ));
        if !a.weak_points.is_empty() {
            ui.label("Weak points (worst first):");
            for w in &a.weak_points {
                ui.monospace(format!(
                    "bond {:>5}  {:>6.0}%  {:?}",
                    w.bond.0,
                    w.utilisation * 100.0,
                    w.mode
                ));
            }
        }
        ui.weak(format!("Cooked hash {}", a.cooked_hash));
    }
    if r.findings.is_empty() {
        ui.label("No problems found.");
    }
    for f in &r.findings {
        let color = match f.severity {
            Severity::Error => ui.visuals().error_fg_color,
            Severity::Warning => ui.visuals().warn_fg_color,
        };
        ui.colored_label(
            color,
            format!("{}: expected {}, got {}", f.code, f.expected, f.got),
        );
        ui.weak(format!("{} ({})", f.hint, f.path));
    }
}

fn kind_name(k: DamageKind) -> &'static str {
    match k {
        DamageKind::Melee => "Sledgehammer",
        DamageKind::Bullet => "Bullet",
        DamageKind::Explosive => "Explosive",
        DamageKind::Impact => "Impact",
        DamageKind::Debris => "Debris",
        DamageKind::Custom(_) => "Custom",
    }
}

fn cap(n: Option<u32>) -> String {
    n.map_or_else(|| "set by the creator".into(), |n| n.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::{EntityRecord, SceneDocument};
    use serde_json::json;

    #[test]
    fn the_inspector_check_is_the_shared_check_and_follows_edits() {
        let project = tempfile::tempdir().unwrap();
        std::fs::write(
            project.path().join("one.structure.json"),
            include_str!("../../../testdata/destruction/one_pillar.structure.json"),
        )
        .unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.doc = SceneDocument::new_template("House", 16);
        studio.files.project_root = Some(project.path().to_owned());
        let id = studio.doc.allocate_entity_id();
        studio.doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                // Placed, so its structure is what is judged: without a transform the one
                // finding is that it has nowhere to stand.
                components: [("engine.transform".to_owned(), json!({"xy": [0.0, 0.0]}))].into(),
            },
        );
        let mut panel = Panel::default();
        panel.refresh(&studio, id);
        assert!(panel.report().unwrap().is_err(), "not destructible yet");
        studio
            .set_entity_property(
                id,
                engine_scene::destruction::COMPONENT,
                "structure",
                json!("one.structure.json"),
                None,
            )
            .unwrap();
        panel.refresh(&studio, id);
        let Some(Ok(report)) = panel.report() else {
            panic!("{:?}", panel.report());
        };
        assert_eq!(report.findings[0].code, "destruction.overloaded_at_rest");
        let shared = inspect(
            studio.files.project_root.as_deref(),
            &studio.doc,
            &studio.registry,
            &studio.prefabs,
            Some(id),
        )
        .unwrap();
        assert_eq!(&shared[0], report);
        // Cooking a recipe is a reflected edit; Studio's Test hits a sandbox copy.
        studio
            .set_entity_property(id, COMPONENT, "structure", json!(""), None)
            .unwrap();
        studio
            .set_entity_property(id, COMPONENT, "recipe", recipe("brick_wall"), None)
            .unwrap();
        panel.refresh(&studio, id);
        let Some(Ok(wall)) = panel.report() else {
            panic!("{:?}", panel.report());
        };
        assert!(wall.findings.is_empty(), "{:?}", wall.findings);
        let before = studio.doc.clone();
        panel.test(&studio, id);
        let Some(Ok(hit)) = panel.tested() else {
            panic!("{:?}", panel.tested());
        };
        assert!(hit.bonds_broken > 0 && hit.pieces_loose > 0, "{hit:?}");
        assert_eq!(studio.doc, before, "a test never changes the scene");
        studio.undo().unwrap();
        studio.undo().unwrap();
        // Drawing re-checks after an undo, without a manual refresh.
        studio.undo().unwrap();
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(Default::default(), |ui| panel.draw(ui, &mut studio, id));
        out.textures_delta.clear();
        assert!(panel.report().unwrap().is_err());
    }

    /// Studio's inspector judges a destructible with nowhere to stand as validation and export
    /// do: that is its one finding, an error, whatever its structure (it showed a good recipe as
    /// clean, hub #2743). Placing it clears it, showing its structure; Undo brings it back.
    #[test]
    fn the_inspector_calls_a_destructible_with_nowhere_to_stand_an_error() {
        let mut studio = StudioState::new_with_sample();
        studio.doc = SceneDocument::new_template("House", 16);
        let id = studio.doc.allocate_entity_id();
        studio.doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components: Default::default(),
            },
        );
        studio
            .set_entity_property(id, COMPONENT, "recipe", recipe("brick_wall"), None)
            .unwrap();
        let judged = |studio: &StudioState| {
            let mut panel = Panel::default();
            panel.refresh(studio, id);
            let Some(Ok(report)) = panel.report() else {
                panic!("{:?}", panel.report());
            };
            report
                .findings
                .iter()
                .map(|f| (f.code, f.severity))
                .collect::<Vec<_>>()
        };
        let unplaced = [(
            engine_scene::preview::DESTRUCTIBLE_NO_TRANSFORM,
            Severity::Error,
        )];
        assert_eq!(judged(&studio), unplaced);
        studio
            .set_entity_property(id, "engine.transform", "xy", json!([0.0, 0.0]), None)
            .unwrap();
        assert_eq!(judged(&studio), []);
        studio.undo().unwrap();
        assert_eq!(judged(&studio), unplaced);
    }

    /// Studio's inspector judges an uncooked destructible as Play and export do: an error, drawn
    /// in the error colour (it was a warning, hub #2740). Giving it a recipe clears it.
    #[test]
    fn the_inspector_calls_an_uncooked_destructible_an_error() {
        let mut studio = StudioState::new_with_sample();
        studio.doc = SceneDocument::new_template("House", 16);
        let id = studio.doc.allocate_entity_id();
        studio.doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                // Placed, so its structure is what is judged: without a transform the one
                // finding is that it has nowhere to stand.
                components: [("engine.transform".to_owned(), json!({"xy": [0.0, 0.0]}))].into(),
            },
        );
        studio
            .set_entity_property(id, COMPONENT, "structure", json!(""), None)
            .unwrap();
        let mut panel = Panel::default();
        panel.refresh(&studio, id);
        let Some(Ok(report)) = panel.report() else {
            panic!("{:?}", panel.report());
        };
        let judged: Vec<_> = report
            .findings
            .iter()
            .map(|f| (f.code, f.severity))
            .collect();
        assert_eq!(judged, [("destruction.not_cooked", Severity::Error)]);
        studio
            .set_entity_property(id, COMPONENT, "recipe", recipe("brick_wall"), None)
            .unwrap();
        panel.refresh(&studio, id);
        let Some(Ok(report)) = panel.report() else {
            panic!("{:?}", panel.report());
        };
        assert!(report.findings.is_empty(), "{:?}", report.findings);
    }

    /// The check is kept by revision, so it must not read as current for a map recovered at the
    /// revision it was made at. Recovery advances the revision (hub #2730); it used to reset it to
    /// 0, the revision of a map just opened, and the panel kept the old map's check.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_check_made_before_recovery_is_not_read_as_current_for_the_recovered_map() {
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.doc = SceneDocument::new_template("House", 16);
        studio.scene_path = project.path().join("house.scene.json");
        studio.files.project_root = Some(project.path().to_owned());
        let id = studio.doc.allocate_entity_id();
        studio.doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components: [("engine.transform".to_owned(), json!({"xy": [0.0, 0.0]}))].into(),
            },
        );
        let opened = studio.doc.clone();
        // The recovery copy: the same map with a destructible wall.
        studio
            .set_entity_property(
                id,
                engine_scene::destruction::COMPONENT,
                "recipe",
                recipe("brick_wall"),
                None,
            )
            .unwrap();
        studio.doc.write_autosave(&studio.scene_path).unwrap();
        // The map as just opened: revision 0, clean.
        studio.doc = opened;
        studio.undo = engine_scene::UndoStack::new();
        let draw = |panel: &mut Panel, studio: &mut StudioState| {
            let ctx = egui::Context::default();
            let mut out = ctx.run_ui(Default::default(), |ui| panel.draw(ui, studio, id));
            out.textures_delta.clear();
        };
        let mut panel = Panel::default();
        draw(&mut panel, &mut studio);
        assert!(panel.report().unwrap().is_err(), "not destructible yet");

        studio.recover_autosave().unwrap();
        assert_eq!(studio.undo.revision(), 1);
        draw(&mut panel, &mut studio);
        let Some(Ok(wall)) = panel.report() else {
            panic!("the recovered map's check: {:?}", panel.report());
        };
        assert!(wall.findings.is_empty(), "{:?}", wall.findings);
    }
}
