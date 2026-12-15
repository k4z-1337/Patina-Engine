//! Visual event authoring generates normal .pscript handlers. Preview runs sensor events and
//! the same authoritative script runtime used for interactions.
use crate::{StudioState, state::LivePieRuntime};
use engine_core::{Entity, Transform};
use engine_ecs::physics2d::{
    Aabb2d, Character2d, Collider2d, ColliderId, CollisionKind, Physics2dPlugin, SensorEvent2d,
    SensorPhase,
};
use engine_scene::{LdtkEntityMeta, PreviewSession};
use engine_script::ScriptValue;
use glam::Vec2;
use std::collections::BTreeMap;

impl StudioState {
    /// Append a registered trigger to the active behavior as one source edit. Existing handlers,
    /// comments, indentation and the source's newline style are retained.
    pub fn add_script_event(&mut self, id: &str) -> Result<(), String> {
        let registry = &self.scripts.drafts.behavior_registry;
        let trigger = registry.resolve_trigger(id).ok_or("Unknown trigger")?;
        let d = self.scripts.active_doc().ok_or("Select a script first")?;
        let ast = d
            .compile
            .ast
            .as_ref()
            .ok_or("Fix the script syntax before adding an event")?;
        if d.cards_stale {
            return Err("Fix the script syntax before adding an event".into());
        }
        if d.cards.iter().any(|g| {
            registry
                .resolve_trigger(&g.trigger)
                .is_some_and(|t| t.id == trigger.id)
        }) {
            return Err("This event already has a handler".into());
        }
        let end = ast.object.span.range().end;
        let close = end.checked_sub(3).ok_or("Missing object terminator")?;
        if d.source.get(close..end) != Some("end") {
            return Err("Missing object terminator".into());
        }
        let line = d.source[..close].rfind('\n').map_or(0, |n| n + 1);
        let indent = &d.source[line..close];
        if !indent.trim().is_empty() {
            return Err("Put the object terminator on its own line".into());
        }
        let nl = if d.source[..line].ends_with("\r\n") {
            "\r\n"
        } else {
            "\n"
        };
        let params = trigger
            .params
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let name = trigger.alias.as_deref().unwrap_or(&trigger.id);
        let mut source = d.source.clone();
        source.insert_str(
            line,
            &format!("{indent}  on {name}({params}){nl}{indent}  end{nl}"),
        );
        self.update_active_script_source(source);
        Ok(())
    }
}

pub(crate) fn install(session: &mut PreviewSession, player: Entity, tile_size: f32) {
    if session
        .world()
        .query::<&Collider2d>()
        .iter()
        .next()
        .is_none()
    {
        return;
    }
    let collider = { session.world().get::<&Collider2d>(player).ok().map(|c| *c) };
    if collider.is_none() {
        let offset = if session.world().get::<&LdtkEntityMeta>(player).is_ok() {
            Vec2::ZERO
        } else {
            Vec2::new(tile_size * 0.5, tile_size)
        };
        // A non-finite tile size gives no bounds; the preview then runs without player physics.
        let Some(bounds) = Aabb2d::new(offset - Vec2::ONE, offset + Vec2::ONE) else {
            return;
        };
        let inserted = session.world_mut().insert_one(
            player,
            Collider2d {
                bounds,
                kind: CollisionKind::Solid,
            },
        );
        if inserted.is_err() {
            // The player entity is gone.
            return;
        }
    }
    if collider.is_none_or(|c| c.kind == CollisionKind::Solid) {
        if session
            .world_mut()
            .insert_one(player, Character2d::default())
            .is_err()
        {
            return;
        }
        session.app.add_plugin(Physics2dPlugin);
    }
}

/// The E1 preview still decides the desired motion against game-specific authored terrain.
/// When physics components exist, fixed-step collision resolves that motion before event dispatch.
pub(crate) fn move_player(pie: &mut LivePieRuntime, from: Vec2, to: Vec2, dt: f32) -> Vec2 {
    let app = &mut pie.session.app;
    if let Ok(mut body) = app.world.get::<&mut Character2d>(pie.player_entity) {
        body.velocity = if dt > 0. {
            (to - from) / dt
        } else {
            Vec2::ZERO
        };
    } else {
        if let Ok(mut tf) = app.world.get::<&mut Transform>(pie.player_entity) {
            tf.position.x = to.x;
            tf.position.y = to.y;
        }
        return to;
    }
    app.tick_frame_with_dt(std::time::Duration::from_secs_f32(dt));
    let player = pie
        .session
        .map
        .ecs_to_scene
        .get(&pie.player_entity)
        .map_or(999_999, |id| id.0);
    if let Some(events) = app.resources.events::<SensorEvent2d>() {
        for e in pie.sensor_reader.read(events) {
            if e.character == pie.player_entity
                && e.phase == SensorPhase::Enter
                && let ColliderId::Entity(sensor) | ColliderId::Part { entity: sensor, .. } =
                    e.sensor
                && let Some(target) = pie.session.map.ecs_to_scene.get(&sensor)
                && let Err(error) = pie.script_runtime.schedule_trigger(
                    pie.script_tick,
                    target.0,
                    "patina.enter_zone",
                    BTreeMap::from([("player".into(), ScriptValue::Entity(player))]),
                )
            {
                log::warn!("Play: {error}");
            }
        }
    }
    app.world
        .get::<&Transform>(pie.player_entity)
        .map_or(from, |tf| tf.xy())
}

/// Collect authored dialogue in execution order, including both branches of nested conditions.
/// The span always addresses the actual script literal so edits keep surrounding source intact.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct DialogueLine<'a> {
    pub branch: String,
    pub recipient: &'a str,
    pub text: &'a str,
    pub literal: Option<engine_script::Span>,
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn dialogue_lines<'a>(
    cards: &'a [engine_script::ScriptCard],
    branch: &str,
    out: &mut Vec<DialogueLine<'a>>,
) {
    for card in cards {
        match &card.kind {
            engine_script::ScriptCardKind::Say {
                text,
                recipient,
                literal_span,
            } => out.push(DialogueLine {
                branch: branch.to_owned(),
                recipient,
                text,
                literal: *literal_span,
            }),
            engine_script::ScriptCardKind::If {
                condition,
                then_cards,
                else_cards,
                ..
            } => {
                dialogue_lines(then_cards, &format!("{branch} / if {condition}"), out);
                dialogue_lines(else_cards, &format!("{branch} / else {condition}"), out);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BehaviorTemplateKind;
    use serde_json::json;

    /// A non-finite tile size or a player that no longer exists leaves the preview without
    /// player physics instead of crashing Studio.
    #[test]
    fn install_ignores_non_finite_tile_size_and_missing_player() {
        let mut studio = StudioState::new_with_sample();
        studio.start_play().unwrap();
        let pie = studio.pie.as_mut().unwrap();
        let session = &mut pie.session;
        // install only adds player physics to a preview that has colliders.
        session.world_mut().spawn((Collider2d {
            bounds: Aabb2d::new(Vec2::ZERO, Vec2::ONE).unwrap(),
            kind: CollisionKind::Solid,
        },));
        let fresh = session.world_mut().spawn((Transform::from_xy(0.0, 0.0),));
        install(session, fresh, f32::NAN);
        assert!(session.world().get::<&Collider2d>(fresh).is_err());
        assert!(session.world().get::<&Character2d>(fresh).is_err());
        let gone = session.world_mut().spawn((Transform::from_xy(0.0, 0.0),));
        session.world_mut().despawn(gone).unwrap();
        install(session, gone, 16.0);
        // A live player still gets both.
        let live = session.world_mut().spawn((Transform::from_xy(0.0, 0.0),));
        install(session, live, 16.0);
        assert!(session.world().get::<&Collider2d>(live).is_ok());
        assert!(session.world().get::<&Character2d>(live).is_ok());
    }

    #[test]
    fn visual_event_and_dialogue_edit_executes_in_a_real_fixed_step_sensor_preview() {
        let mut studio = StudioState::new_with_sample();
        let owner = studio.selected_entity.unwrap();
        let path = studio
            .attach_behavior_template(owner, BehaviorTemplateKind::TalkingCharacter, false)
            .unwrap();
        studio.open_script_for_entity(owner, &path);
        let source = "# Area entrance\r\nobject WelcomeZone\r\nend\r\n";
        studio.update_active_script_source(source.into());
        studio.add_script_event("enter_zone").unwrap();
        assert!(studio.add_script_event("patina.enter_zone").is_err());
        let doc = studio.scripts.active_doc().unwrap();
        assert!(
            doc.source
                .starts_with("# Area entrance\r\nobject WelcomeZone\r\n")
        );
        assert!(doc.source.contains("on enter_zone(player)\r\n"));
        let group = doc.cards[0].span;
        let before_dialogue = doc.source.clone();
        studio.append_active_script_card_say(group, "You entered the zone.");
        let authored_map = studio.doc.clone();
        studio.execute_command_action(crate::CommandAction::Undo);
        assert_eq!(studio.scripts.active_doc().unwrap().source, before_dialogue);
        assert_eq!(studio.doc, authored_map);
        studio.execute_command_action(crate::CommandAction::Redo);
        assert!(
            studio
                .scripts
                .active_doc()
                .unwrap()
                .compile
                .artifact
                .is_some()
        );
        studio
            .set_entity_property(
                owner,
                "engine.collider2d",
                "offset",
                json!([-2048, -2048]),
                None,
            )
            .unwrap();
        studio
            .set_entity_property(
                owner,
                "engine.collider2d",
                "size",
                json!([4096, 4096]),
                None,
            )
            .unwrap();
        studio
            .set_entity_property(owner, "engine.collider2d", "sensor", json!(true), None)
            .unwrap();
        studio.start_play().unwrap();
        studio.step_play(0.06, Vec2::ZERO);
        assert_eq!(
            studio
                .pie
                .as_ref()
                .unwrap()
                .scripted_dialogue
                .as_ref()
                .map(|(_, s)| s.as_str()),
            Some("You entered the zone.")
        );
        studio.pie.as_mut().unwrap().scripted_dialogue = None;
        studio.step_play(0.06, Vec2::ZERO);
        assert!(studio.pie.as_ref().unwrap().scripted_dialogue.is_none());
    }
}
