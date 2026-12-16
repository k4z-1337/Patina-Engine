//! What a scene host does not play from a committed script tick, so it can report each one
//! instead of dropping it.
//!
//! Studio's Play and the exported game play `say` lines, tweens (`crate::tween`),
//! destructible hits (`crate::damage`) and the scene's camera shakes (`crate::camera`).
//! [`not_played`] names everything else a tick committed, once per occurrence and in a fixed
//! order, with a stable code and the reason. It reads the outcome and changes nothing.
use crate::{
    CAMERA_SHAKE_ACTION, DESTRUCTION_DAMAGE_ACTION, HAPTIC_ACTION, PLAY_TWEEN_ACTION, ScriptValue,
    TickOutcome, camera::SceneCamera,
};

/// A keyed line (`patina.show_message`) was shown as its key, not as localized text.
pub const MESSAGE_UNLOCALIZED: &str = "script.message_unlocalized";
/// A camera cue (`patina.camera_shake`) was suppressed by reduced motion or could not
/// play for its recipient or preset ([`SceneCamera::check`]).
pub const CAMERA_NOT_PLAYED: &str = "script.camera_not_played";
/// A camera cue was dropped by the runtime's per-recipient rate limit.
pub const CAMERA_RATE_LIMITED: &str = "script.camera_rate_limited";
/// A haptic cue (`patina.haptic`) was not played.
pub const HAPTIC_NOT_PLAYED: &str = "script.haptic_not_played";
/// A domain command no scene host plays.
pub const COMMAND_NOT_PLAYED: &str = "script.command_not_played";
/// A tween (`patina.play_tween`) could not start or lost its target; the host reports the
/// shared tween host's error (`crate::tween::step`).
pub const TWEEN_FAILED: &str = "script.tween_failed";
/// An invocation failed at run time and was rolled back.
pub const RUNTIME_ERROR: &str = "script.runtime_error";

/// The commands Studio's Play and the exported game play, besides dialogue.
pub const SCENE_HOST_PLAYS: [&str; 2] = [PLAY_TWEEN_ACTION, DESTRUCTION_DAMAGE_ACTION];

/// One effect of a script tick that the host did not play, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotPlayed {
    /// Script tick it was committed on.
    pub tick: u64,
    /// Script instance (scene entity) that committed it; 0 for a runtime error, which names
    /// its line, and for a tween failure, which names its entity.
    pub source: u64,
    /// Stable code, one of this module's constants.
    pub code: &'static str,
    /// The action, such as `patina.camera_shake`, or `runtime` for a runtime error.
    pub action: String,
    /// Why it was not played.
    pub why: String,
}

/// Everything `tick` committed that a scene host with `camera` does not play. The order is
/// fixed: keyed lines, camera cues, rate-limited camera cues, commands, then runtime errors,
/// each in commit order.
pub fn not_played(tick: &TickOutcome, camera: &SceneCamera) -> Vec<NotPlayed> {
    let mut out = Vec::new();
    for cue in &tick.dialogue {
        if let Some(key) = &cue.key {
            out.push(NotPlayed {
                tick: cue.tick,
                source: cue.from,
                code: MESSAGE_UNLOCALIZED,
                action: "patina.show_message".to_owned(),
                why: format!(
                    "shown as its key {}: this game carries no message catalog",
                    key.0
                ),
            });
        }
    }
    for cue in &tick.camera {
        if let Err(why) = camera.check(cue) {
            out.push(NotPlayed {
                tick: cue.tick,
                source: cue.from,
                code: CAMERA_NOT_PLAYED,
                action: CAMERA_SHAKE_ACTION.to_owned(),
                why,
            });
        }
    }
    for cue in &tick.camera_dropped {
        out.push(NotPlayed {
            tick: cue.tick,
            source: cue.from,
            code: CAMERA_RATE_LIMITED,
            action: CAMERA_SHAKE_ACTION.to_owned(),
            why: format!(
                "dropped by the per-recipient camera cue limit ({:?}) for entity {}",
                cue.reason, cue.to
            ),
        });
    }
    for cmd in &tick.commands {
        if SCENE_HOST_PLAYS.contains(&cmd.action_id.as_str()) {
            continue;
        }
        let (code, why) = if cmd.action_id == HAPTIC_ACTION {
            let pattern = match cmd.args.get("pattern") {
                Some(ScriptValue::Text(p)) => p.as_str(),
                _ => "",
            };
            (
                HAPTIC_NOT_PLAYED,
                format!(
                    "pattern \"{pattern}\" is game data, and this game has no haptic pattern library"
                ),
            )
        } else {
            (
                COMMAND_NOT_PLAYED,
                "no scene host plays this command; a game plays its own actions in its own code"
                    .to_owned(),
            )
        };
        out.push(NotPlayed {
            tick: cmd.tick,
            source: cmd.source_instance,
            code,
            action: cmd.action_id.clone(),
            why,
        });
    }
    for diag in &tick.diagnostics {
        out.push(NotPlayed {
            tick: tick.tick,
            source: 0,
            code: RUNTIME_ERROR,
            action: "runtime".to_owned(),
            why: format!(
                "{} at line {}: {}. {} The invocation was rolled back.",
                diag.code, diag.span.line, diag.title, diag.message
            ),
        });
    }
    out
}

/// The shared tween host's errors for script tick `tick` (`crate::tween::step`), as reports.
/// Each error names its entity and clip.
pub fn tween_failures(tick: u64, errors: Vec<String>) -> Vec<NotPlayed> {
    errors
        .into_iter()
        .map(|why| NotPlayed {
            tick,
            source: 0,
            code: TWEEN_FAILED,
            action: PLAY_TWEEN_ACTION.to_owned(),
            why,
        })
        .collect()
}

impl std::fmt::Display for NotPlayed {
    /// The one-line report the exported game prints and Studio's Play logs.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "tick={} entity={} action={} code={}: {}",
            self.tick, self.source, self.action, self.code, self.why
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BehaviorRegistry, InteractionIntent, ScriptRuntime, compile_pscript};

    const BELL: &str = "object Bell
  state zero: Int = 0
  state n: Int = 0
  signal oops()

  on interact(player)
    say \"Bong\" to player
    do patina.show_message(key: \"bell-rings\", to: player)
    do patina.camera_shake(to: player, preset: \"tremor\")
    do patina.camera_shake(to: player, preset: \"quake\")
    do patina.camera_shake(to: self, preset: \"tremor\")
    do patina.camera_shake(to: player, preset: \"tremor\")
    do patina.camera_shake(to: player, preset: \"tremor\")
    do patina.haptic(to: player, pattern: \"bell\")
    do patina.play_tween(clip: \"swing\")
    do patina.destruction_damage(entity: self, x: 0, y: 0, kind: \"melee\", amount: 1)
    after 2 ticks emit oops()
  end

  on oops()
    set n = 1 / zero
  end
end
";

    fn ticks() -> Vec<TickOutcome> {
        let compiled = compile_pscript(
            "behaviors/bell.pscript",
            BELL,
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
        rt.spawn_instance(2, "behaviors/bell.pscript", Default::default())
            .unwrap();
        let interact = [InteractionIntent {
            session: "local".to_owned(),
            sequence: 1,
            target: 2,
        }];
        (0..4)
            .map(|t| rt.step_tick(t, if t == 0 { &interact } else { &[] }, None))
            .collect()
    }

    /// The scene's one shake, `tremor`, for the player (entity 7).
    fn camera() -> SceneCamera {
        let mut doc = engine_scene::SceneDocument::new_template("Bell", 16);
        doc.properties.insert(
            engine_scene::camera_shakes::FIELD.into(),
            serde_json::json!({"tremor": {"kind": "kick", "x": [2], "hold_ticks": 2}}),
        );
        SceneCamera::new(&doc, 7)
    }

    /// Every built-in a scene host does not play is reported once, in order, with its code;
    /// what the hosts play (the line, the shake of the scene's preset to the player, the
    /// tween, the hit) is not.
    #[test]
    fn every_built_in_a_scene_host_does_not_play_is_reported_once() {
        let ticks = ticks();
        let camera = camera();
        let reported: Vec<_> = ticks
            .iter()
            .flat_map(|t| not_played(t, &camera))
            .map(|n| (n.tick, n.source, n.code, n.action))
            .collect();
        assert_eq!(
            reported,
            [
                (0, 2, MESSAGE_UNLOCALIZED, "patina.show_message".to_owned()),
                // An unknown preset and a cue to an entity that is not the player.
                (0, 2, CAMERA_NOT_PLAYED, CAMERA_SHAKE_ACTION.to_owned()),
                (0, 2, CAMERA_NOT_PLAYED, CAMERA_SHAKE_ACTION.to_owned()),
                // The engine's default limit: 3 camera cues per recipient in 60 ticks.
                (0, 2, CAMERA_RATE_LIMITED, CAMERA_SHAKE_ACTION.to_owned()),
                (0, 2, HAPTIC_NOT_PLAYED, HAPTIC_ACTION.to_owned()),
                (2, 0, RUNTIME_ERROR, "runtime".to_owned()),
            ]
        );
        let why: Vec<_> = ticks
            .iter()
            .flat_map(|t| not_played(t, &camera))
            .map(|n| n.why)
            .collect();
        assert!(why[1].contains("\"quake\" is not one of"), "{why:?}");
        assert!(why[2].contains("entity 2 is not the player"), "{why:?}");
        assert!(why[4].contains("\"bell\""), "{why:?}");
        assert!(
            why[5].starts_with("PS0201 at line 21: Division by zero"),
            "{why:?}"
        );
        // Reading the outcome changes nothing.
        let again: Vec<_> = ticks.iter().flat_map(|t| not_played(t, &camera)).collect();
        assert_eq!(again.len(), 6);
    }

    /// Every action in Patina's built-in registry is either played by the scene hosts, a line,
    /// or reported here: none is silently dropped. A new built-in must take a side.
    #[test]
    fn every_built_in_action_is_played_or_reported() {
        let registry = BehaviorRegistry::with_patina_defaults();
        let mut ids: Vec<_> = registry.actions().map(|a| a.id.as_str()).collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            [
                CAMERA_SHAKE_ACTION,
                DESTRUCTION_DAMAGE_ACTION,
                HAPTIC_ACTION,
                PLAY_TWEEN_ACTION,
                "patina.show_dialogue",
                "patina.show_message",
            ],
            "a new built-in action: play it in Studio's Play and the exported game, or report it in not_played"
        );
    }
}
