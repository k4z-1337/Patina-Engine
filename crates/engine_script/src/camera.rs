//! The scene's camera shakes (`scene.properties.camera_shakes`) played from script camera cues
//! (`patina.camera_shake`), shared by Studio's Play and the exported game.
//!
//! A cue plays when it is to the player and names a shake of the scene's profile; anything else
//! is reported by `crate::unplayed::not_played` with [`SceneCamera::check`]'s reason. Shakes run
//! on the script tick clock ([`crate::scene_play::SCRIPT_HZ`]) through
//! `engine_camera::ScreenShake`, stepped once per script tick by [`SceneCamera::play`], so both
//! hosts show the same offset after the same script tick, whatever their frame pacing. The
//! offset moves only the view: nothing reads it back into simulation.
use crate::{ScriptCameraCue, ScriptCameraKind, TickOutcome, scene_play::SCRIPT_HZ};
use engine_camera::{NamedShake, ScreenShake, ShakeConfig, ShakeLevel, ShakeProfile, ShakeStart};
use engine_scene::SceneDocument;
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
            shake: ScreenShake::new(ShakeConfig::default(), SCRIPT_HZ),
            shown: Vec2::ZERO,
        }
    }

    /// The shake `cue` plays, or why it plays nothing.
    ///
    /// # Errors
    /// The scene's property is invalid, the cue is not to the player, or its preset is not one
    /// of the scene's shakes.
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
        profile.get(preset).ok_or_else(|| {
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
        })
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
        self.shown = self
            .shake
            .offset(tick.tick.saturating_add(1), ShakeLevel::Full);
        played
    }

    /// The camera's offset after the last script tick played, in world px.
    #[must_use]
    pub fn shown(&self) -> Vec2 {
        self.shown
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

    trait ErrOrDefault {
        fn unwrap_err_or_default(self) -> String;
    }
    impl ErrOrDefault for Result<&NamedShake, String> {
        fn unwrap_err_or_default(self) -> String {
            self.err().unwrap_or_default()
        }
    }
}
