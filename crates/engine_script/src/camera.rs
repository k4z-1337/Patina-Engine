//! The scene's camera shakes (`scene.properties.camera_shakes`) played from script camera cues
//! (`patina.camera_shake`), shared by Studio's Play and the exported game.
//!
//! A cue plays when it targets the player, names a scene shake and motion is enabled. Otherwise it
//! is reported by `crate::unplayed::not_played` with [`SceneCamera::check`]'s reason. Shakes run
//! on the script tick clock ([`crate::scene_play::SCRIPT_HZ`]) through
//! `engine_camera::ScreenShake`, stepped once per script tick by [`SceneCamera::play`], so both
//! hosts with the same preference show the same offset at the same tick, regardless of frame pacing. The
//! offset moves only the view: nothing reads it back into simulation.
use crate::{
    CAMERA_SHAKE_ACTION, CompiledBehavior, ScriptCameraCue, ScriptCameraKind, ScriptValue,
    TickOutcome,
    compiler::{IrExprKind, IrStmt},
    scene_play::SCRIPT_HZ,
};
use engine_camera::{
    CameraMotionPrefs, NamedShake, ScreenShake, ShakeConfig, ShakeLevel, ShakeProfile, ShakeStart,
};
use engine_scene::SceneDocument;
use engine_scene::{
    ComponentRegistry, PrefabRegistry,
    preview::{CAMERA_SHAKE_UNKNOWN, ProblemSeverity, ValidationProblem},
};
use glam::Vec2;

/// A shake a cue started, for the host's log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShakePlayed {
    /// Script tick the cue committed on.
    pub tick: u64,
    /// Script instance (scene entity) that sent it.
    pub source: u64,
    /// The shake's name.
    pub preset: String,
    /// Whether it started, merged into a playing shake, or did nothing.
    pub start: ShakeStart,
}

impl std::fmt::Display for ShakePlayed {
    /// The one-line report the exported game prints and Studio's Play logs.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "tick={} entity={} preset={} start={}",
            self.tick,
            self.source,
            self.preset,
            self.start.as_str()
        )
    }
}

/// The player's camera shakes in one Play or game.
#[derive(Debug, Clone)]
pub struct SceneCamera {
    /// The scene's shakes, or why its property cannot be played.
    profile: Result<ShakeProfile, String>,
    /// The player's scene entity ID: the one recipient whose camera this is.
    player: u64,
    level: ShakeLevel,
    shake: ScreenShake,
    /// The offset after the last script tick played.
    shown: Vec2,
}

impl SceneCamera {
    /// `doc`'s shakes for the camera of `player` (a scene entity ID).
    #[must_use]
    pub fn new(doc: &SceneDocument, player: u64) -> Self {
        Self::with_profile(engine_scene::camera_shakes::profile(doc), player)
    }

    /// `profile`'s shakes for the camera of `player`.
    #[must_use]
    pub fn with_profile(profile: Result<ShakeProfile, String>, player: u64) -> Self {
        Self {
            profile,
            player,
            level: ShakeLevel::Full,
            shake: ScreenShake::new(ShakeConfig::default(), SCRIPT_HZ),
            shown: Vec2::ZERO,
        }
    }

    /// Use the host's motion preference for this view. Unknown and unconfigured hosts
    /// keep full shake. The setting never enters the script runtime or checkpoint.
    #[must_use]
    pub fn with_reduced_motion(mut self, preference: Option<bool>) -> Self {
        self.level = CameraMotionPrefs::from_reduced_motion(preference.unwrap_or(false)).shake;
        self
    }

    /// The shake `cue` plays, or why it plays nothing.
    ///
    /// # Errors
    /// The scene's property is invalid, the cue is not to the player, or its preset is not one
    /// of the scene's shakes, or reduced motion suppresses the shake.
    pub fn check(&self, cue: &ScriptCameraCue) -> Result<&NamedShake, String> {
        let ScriptCameraKind::Shake { preset } = &cue.kind;
        let profile = self.profile.as_ref().map_err(|e| {
            format!(
                "shake preset \"{preset}\" was not played: this scene's camera_shakes property is invalid ({e})"
            )
        })?;
        if cue.to != self.player {
            return Err(format!(
                "entity {} is not the player (entity {}), and only the player's camera shakes",
                cue.to, self.player
            ));
        }
        let named = profile.get(preset).ok_or_else(|| {
            let names: Vec<&str> = profile.0.keys().map(String::as_str).collect();
            if names.is_empty() {
                format!(
                    "shake preset \"{preset}\" is not one of this scene's camera shakes: it has none. Add it to the scene property camera_shakes"
                )
            } else {
                format!(
                    "shake preset \"{preset}\" is not one of this scene's camera shakes ({}). Add it to the scene property camera_shakes",
                    names.join(", ")
                )
            }
        })?;
        if self.level == ShakeLevel::Off {
            return Err(format!(
                "shake preset \"{preset}\" suppressed by reduced motion"
            ));
        }
        Ok(named)
    }

    /// Start the shakes script tick `tick`'s cues ask for, in commit order, then step the
    /// camera to the end of that tick ([`Self::shown`]). Give it every script tick, in order.
    /// A rumble's noise comes from its cue's delivery ID.
    pub fn play(&mut self, tick: &TickOutcome) -> Vec<ShakePlayed> {
        let mut played = Vec::new();
        for cue in &tick.camera {
            let Ok(shake) = self.check(cue) else {
                continue;
            };
            let shake = shake.clone();
            let ScriptCameraKind::Shake { preset } = &cue.kind;
            played.push(ShakePlayed {
                tick: cue.tick,
                source: cue.from,
                preset: preset.clone(),
                start: self.shake.start(&shake, cue.tick, cue.delivery_id),
            });
        }
        self.shown = self.shake.offset(tick.tick.saturating_add(1), self.level);
        played
    }

    /// The camera's offset after the last script tick played, in world px.
    #[must_use]
    pub fn shown(&self) -> Vec2 {
        self.shown
    }
}

/// The preset names `behavior` passes to `patina.camera_shake` as written text, with the
/// 1-based line of each call, in handler then procedure order. A name computed at run time is
/// not listed: only Play can know it.
#[must_use]
pub fn written_presets(behavior: &CompiledBehavior) -> Vec<(String, u32)> {
    fn walk(body: &[IrStmt], out: &mut Vec<(String, u32)>) {
        for stmt in body {
            match stmt {
                IrStmt::Action {
                    action_id,
                    args,
                    span,
                    ..
                } if action_id == CAMERA_SHAKE_ACTION => {
                    for (name, arg) in args {
                        if name == "preset"
                            && let IrExprKind::Const(ScriptValue::Text(preset)) = &arg.kind
                        {
                            out.push((preset.clone(), span.line));
                        }
                    }
                }
                IrStmt::Repeat { body, .. } => walk(body, out),
                IrStmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    walk(then_branch, out);
                    walk(else_branch, out);
                }
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    for handler in behavior.handlers.values() {
        walk(&handler.body, &mut out);
    }
    for proc in behavior.procs.values() {
        walk(&proc.body, &mut out);
    }
    out
}

/// One [`CAMERA_SHAKE_UNKNOWN`] warning for each written preset name (see [`written_presets`])
/// an entity's behavior script shakes the camera with that `doc`'s camera shakes do not have.
/// `behavior` gives the compiled script for a path, as validation judges it. A scene whose
/// `camera_shakes` does not read is left to that property's own check.
pub fn shake_validation<'a>(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    behavior: &dyn Fn(&str) -> Option<&'a CompiledBehavior>,
    out: &mut Vec<ValidationProblem>,
) {
    let Ok(profile) = engine_scene::camera_shakes::profile(doc) else {
        return;
    };
    let default = registry.get("patina.behavior").and_then(|d| {
        (d.default_json)()
            .get("asset")
            .and_then(|a| a.as_str().map(str::to_owned))
    });
    for (&id, record) in &doc.entities {
        let Ok(resolved) = record.resolve_components(registry, prefabs) else {
            continue;
        };
        let Some(component) = resolved.get("patina.behavior") else {
            continue;
        };
        let asset = match component.get("asset") {
            Some(serde_json::Value::String(asset)) => asset.clone(),
            None => match &default {
                Some(asset) => asset.clone(),
                None => continue,
            },
            Some(_) => continue,
        };
        let Some(compiled) = behavior(&asset) else {
            continue;
        };
        for (preset, line) in written_presets(compiled) {
            if profile.get(&preset).is_some() {
                continue;
            }
            let names: Vec<&str> = profile.0.keys().map(String::as_str).collect();
            let has = if names.is_empty() {
                "it has none".to_owned()
            } else {
                names.join(", ")
            };
            out.push(ValidationProblem {
                severity: ProblemSeverity::Warning,
                message: format!(
                    "Entity #{}'s script `{asset}` shakes the camera with preset \"{preset}\" at line {line}, which is not one of this scene's camera shakes ({has}). Add it to the scene property camera_shakes, or Play and the game report the shake and do not play it.",
                    id.0
                ),
                entity: Some(id),
                asset_ref: Some(asset.clone()),
                code: Some(CAMERA_SHAKE_UNKNOWN),
                diagnostic: None,
                asset_kind: None,
                parameter: None,
                material: None,
                size: None,
                finding: None,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BehaviorRegistry, InteractionIntent, ScriptRuntime, compile_pscript};
    use serde_json::json;

    const DRUM: &str = "object Drum
  on interact(player)
    do patina.camera_shake(to: player, preset: \"bump\")
    do patina.camera_shake(to: self, preset: \"bump\")
    do patina.camera_shake(to: player, preset: \"quake\")
  end
end
";

    fn tick() -> TickOutcome {
        let compiled = compile_pscript(
            "behaviors/drum.pscript",
            DRUM,
            &BehaviorRegistry::with_patina_defaults(),
        );
        assert!(
            compiled.diagnostics.is_empty(),
            "{:?}",
            compiled.diagnostics
        );
        let mut rt = ScriptRuntime::new();
        rt.register_session("local", 7);
        rt.register_behavior(compiled.artifact.unwrap());
        rt.spawn_instance(2, "behaviors/drum.pscript", Default::default())
            .unwrap();
        let interact = [InteractionIntent {
            session: "local".to_owned(),
            sequence: 1,
            target: 2,
        }];
        rt.step_tick(5, &interact, None)
    }

    fn camera() -> SceneCamera {
        let mut doc = SceneDocument::new_template("Drum", 16);
        doc.properties.insert(
            engine_scene::camera_shakes::FIELD.into(),
            json!({"bump": {"kind": "kick", "x": [3, -2], "hold_ticks": 2}}),
        );
        SceneCamera::new(&doc, 7)
    }

    #[test]
    fn a_cue_to_the_player_plays_its_shake_on_the_script_clock() {
        let tick = tick();
        assert_eq!(tick.camera.len(), 3);
        let mut camera = camera();
        let played = camera.play(&tick);
        assert_eq!(
            played.iter().map(ToString::to_string).collect::<Vec<_>>(),
            ["tick=5 entity=2 preset=bump start=started"]
        );
        let mut xs = vec![camera.shown().x];
        for t in 6..10 {
            camera.play(&TickOutcome {
                tick: t,
                ..TickOutcome::default()
            });
            xs.push(camera.shown().x);
        }
        // Each offset is held 2 ticks; the first shows at the end of the cue's tick.
        assert_eq!(xs, [3.0, 3.0, -2.0, -2.0, 0.0]);
    }

    #[test]
    fn motion_preference_only_suppresses_valid_shakes() {
        let tick = tick();
        for preference in [None, Some(false), Some(true)] {
            let mut camera = camera().with_reduced_motion(preference);
            let reduced = preference == Some(true);
            let played = camera.play(&tick);
            let reports = crate::unplayed::not_played(&tick, &camera);
            assert_eq!(played.len(), if reduced { 0 } else { 1 });
            if reduced {
                assert_eq!(
                    reports[0].to_string(),
                    r#"tick=5 entity=2 action=patina.camera_shake code=script.camera_not_played: shake preset "bump" suppressed by reduced motion"#
                );
            }
            let invalid = &reports[usize::from(reduced)..];
            assert_eq!(invalid.len(), 2);
            assert!(invalid[0].why.contains("not the player"));
            assert!(
                invalid[1]
                    .why
                    .contains("not one of this scene's camera shakes")
            );
            for (t, full) in (5..10).zip([3., 3., -2., -2., 0.]) {
                if t != 5 {
                    camera.play(&TickOutcome {
                        tick: t,
                        ..Default::default()
                    });
                }
                assert_eq!(
                    camera.shown(),
                    if reduced {
                        Vec2::ZERO
                    } else {
                        Vec2::new(full, 0.)
                    }
                );
            }
        }
    }

    #[test]
    fn reduced_motion_clears_a_playing_kick_on_the_next_tick() {
        let mut camera = camera();
        camera.play(&tick());
        assert_eq!(camera.shown().x, 3.);
        camera = camera.with_reduced_motion(Some(true));
        camera.play(&TickOutcome {
            tick: 6,
            ..Default::default()
        });
        assert_eq!(camera.shown(), Vec2::ZERO);
        camera = camera.with_reduced_motion(Some(false));
        camera.play(&TickOutcome {
            tick: 7,
            ..Default::default()
        });
        assert_eq!(camera.shown(), Vec2::ZERO);
    }

    #[test]
    fn a_cue_it_does_not_play_says_why() {
        let tick = tick();
        let camera = camera();
        let why: Vec<String> = tick
            .camera
            .iter()
            .map(|c| camera.check(c).unwrap_err_or_default())
            .collect();
        assert_eq!(why[0], "");
        assert_eq!(
            why[1],
            "entity 2 is not the player (entity 7), and only the player's camera shakes"
        );
        assert_eq!(
            why[2],
            "shake preset \"quake\" is not one of this scene's camera shakes (bump). Add it to the scene property camera_shakes"
        );
        let none = SceneCamera::new(&SceneDocument::new_template("Plain", 16), 7);
        assert!(
            none.check(&tick.camera[0])
                .unwrap_err()
                .contains("it has none")
        );
        let bad = SceneCamera::with_profile(Err("hold_ticks is 1".into()), 7);
        assert!(
            bad.check(&tick.camera[0])
                .unwrap_err()
                .ends_with("camera_shakes property is invalid (hold_ticks is 1)")
        );
    }

    /// The written preset names are found with their lines, and validation warns about the
    /// one the scene lacks, on the entity the script is attached to.
    #[test]
    fn validation_names_a_written_preset_the_scene_lacks() {
        let compiled = compile_pscript(
            "behaviors/drum.pscript",
            DRUM,
            &BehaviorRegistry::with_patina_defaults(),
        );
        let artifact = compiled.artifact.unwrap();
        assert_eq!(
            written_presets(&artifact),
            [
                ("bump".to_owned(), 3),
                ("bump".to_owned(), 4),
                ("quake".to_owned(), 5)
            ]
        );
        let mut registry = engine_scene::ComponentRegistry::with_engine_defaults();
        registry.register(crate::patina_behavior_descriptor());
        let prefabs = engine_scene::PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Drum", 16);
        doc.properties.insert(
            engine_scene::camera_shakes::FIELD.into(),
            json!({"bump": {"kind": "kick", "x": [3], "hold_ticks": 2}}),
        );
        let id = doc.allocate_entity_id();
        doc.entities.insert(
            id,
            engine_scene::EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components: [(
                    "patina.behavior".to_owned(),
                    json!({"asset": "behaviors/drum.pscript"}),
                )]
                .into(),
            },
        );
        let behavior = |rel: &str| (rel == "behaviors/drum.pscript").then_some(&artifact);
        let mut problems = Vec::new();
        shake_validation(&doc, &registry, &prefabs, &behavior, &mut problems);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert_eq!(problems[0].code, Some(CAMERA_SHAKE_UNKNOWN));
        assert_eq!(problems[0].entity, Some(id));
        assert_eq!(
            problems[0].message,
            format!(
                "Entity #{}'s script `behaviors/drum.pscript` shakes the camera with preset \"quake\" at line 5, which is not one of this scene's camera shakes (bump). Add it to the scene property camera_shakes, or Play and the game report the shake and do not play it.",
                id.0
            )
        );
        // Once the scene has it, nothing is reported.
        doc.properties.insert(
            engine_scene::camera_shakes::FIELD.into(),
            json!({"bump": {"kind": "kick", "x": [3], "hold_ticks": 2},
                   "quake": {"kind": "kick", "x": [1], "hold_ticks": 2}}),
        );
        problems.clear();
        shake_validation(&doc, &registry, &prefabs, &behavior, &mut problems);
        assert_eq!(problems, []);
    }

    trait ErrOrDefault {
        fn unwrap_err_or_default(self) -> String;
    }
    impl ErrOrDefault for Result<&NamedShake, String> {
        fn unwrap_err_or_default(self) -> String {
            self.err().unwrap_or_default()
        }
    }
}
