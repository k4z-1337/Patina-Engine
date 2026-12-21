//! An opt-in starter controller. The component map already stores registered types.
//! No field of an existing spawn, map or prefab changes meaning.
use crate::{ComponentDescriptor, FieldKind, FieldSpec};
use engine_core::{Entity, Resources, World};
use engine_ecs::physics2d::{Character2d, CharacterCarry};
use glam::Vec2;
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Attach to the player spawn on an orthogonal map.
pub const COMPONENT: &str = "sample.platformer";

/// Problems, Play and both exports check resolved entities in scene ID order.
/// Only the first starter spawn receives input in the exported game.
#[derive(Default)]
pub struct PlayerSpawns {
    seen: bool,
}

impl PlayerSpawns {
    pub fn check(
        &mut self,
        components: &std::collections::BTreeMap<String, serde_json::Value>,
        diamond: bool,
    ) -> Option<&'static str> {
        let spawn = components.contains_key("sample.player_spawn");
        let first = spawn && !self.seen;
        self.seen |= spawn;
        if !components.contains_key(COMPONENT) {
            None
        } else if diamond {
            Some(
                "A platformer needs an orthogonal map. Change game_projection or remove the controller.",
            )
        } else if !first {
            Some(
                "This entity does not control the player. Move the platformer to the first player.spawn in scene ID order.",
            )
        } else if components
            .get("engine.collider2d")
            .is_some_and(|c| c["sensor"] == true)
        {
            Some(
                "A sensor cannot land. Disable Trigger area on the player or remove its collider to use solid feet.",
            )
        } else {
            None
        }
    }
}

/// Authored in logical pixels and seconds. Only these two settings go into a scene.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Platformer {
    pub gravity: f32,
    pub jump_speed: f32,
    /// Kept in Play checkpoints, never in an authored component.
    #[serde(skip)]
    pub motion: Motion,
}

impl Default for Platformer {
    fn default() -> Self {
        Self {
            gravity: 900.,
            jump_speed: 360.,
            motion: Motion::default(),
        }
    }
}

/// Jump state at a fixed tick boundary. Timers count simulation ticks, not frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Motion {
    vertical_speed: f32,
    held: bool,
    buffered: u8,
    grace: u8,
}

/// Only game state enters the checkpoint. The scene owns gravity and jump speed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    motion: Motion,
    carry: Option<CharacterCarry>,
}

impl Checkpoint {
    pub fn capture(world: &World, actor: Entity) -> Option<Self> {
        let motion = world.get::<&Platformer>(actor).ok()?.motion;
        let carry = world
            .get::<&Character2d>(actor)
            .ok()
            .map(|body| body.carry());
        Some(Self { motion, carry })
    }

    /// Restore before the next fixed step, in the fresh copy of the saved scene.
    pub fn restore(self, world: &mut World, actor: Entity) -> Result<(), String> {
        let m = self.motion;
        if m.buffered > 6 || m.grace > 4 || !(-1200.0..=1200.0).contains(&m.vertical_speed) {
            return Err("invalid platformer speed or jump window in the Play slot".to_owned());
        }
        if let Some(carry) = self.carry {
            let body = Character2d::from_carry(carry).ok_or("invalid platformer subpixel carry")?;
            world.insert_one(actor, body).map_err(|e| e.to_string())?;
        }
        world
            .get::<&mut Platformer>(actor)
            .map_err(|e| e.to_string())?
            .motion = m;
        Ok(())
    }
}

impl Platformer {
    /// Up is a press, not flight. A press just before landing survives six ticks.
    /// Horizontal speed comes from the existing player spawn.
    pub fn velocity(&mut self, requested: Vec2, dt: f32) -> Vec2 {
        let jump = requested.y < 0.;
        let m = &mut self.motion;
        if jump && !m.held {
            m.buffered = 6;
        }
        m.held = jump;
        if m.buffered > 0 && m.grace > 0 {
            m.vertical_speed = -self.jump_speed;
            m.grace = 0;
            m.buffered = 0;
        } else {
            m.buffered = m.buffered.saturating_sub(1);
            m.grace = m.grace.saturating_sub(1);
            m.vertical_speed = (m.vertical_speed + self.gravity * dt).min(1200.);
        }
        Vec2::new(requested.x, m.vertical_speed)
    }

    fn hit_vertical(&mut self) {
        if self.motion.vertical_speed > 0. {
            // Allow four ticks to jump after stepping off the edge.
            self.motion.grace = 4;
        }
        self.motion.vertical_speed = 0.;
    }
}

/// Install directly after Physics2dPlugin in FixedPostUpdate in both hosts.
/// Walls and ceilings cannot renew the jump. No collider IDs enter a checkpoint.
pub fn resolve_contacts(world: &mut World, _: &mut Resources) {
    for (controller, body) in world.query::<(&mut Platformer, &Character2d)>().iter() {
        if body.movement.contacts[1].is_some() {
            controller.hit_vertical();
        }
    }
}

pub(super) fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: COMPONENT,
        display_name: "Platformer",
        category: "Gameplay",
        fields: &[
            FieldSpec {
                name: "gravity",
                label: "Gravity",
                category: "Movement",
                tooltip: "Downward acceleration in logical pixels per second squared. Use a player spawn on an orthogonal map.",
                default_value: || json!(Platformer::default().gravity),
                step: Some(30.),
                hidden: false,
                kind: FieldKind::Float {
                    min: Some(30.),
                    max: Some(4800.),
                },
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "jump_speed",
                label: "Jump speed",
                category: "Movement",
                tooltip: "Upward speed in logical pixels per second when Up or W is pressed on a platform.",
                default_value: || json!(Platformer::default().jump_speed),
                step: Some(10.),
                hidden: false,
                kind: FieldKind::Float {
                    min: Some(30.),
                    max: Some(1200.),
                },
                ..FieldSpec::BASE
            },
        ],
        default_json: || json!(Platformer::default()),
        serialize_entity: |world, entity| {
            let controller = world.get::<&Platformer>(entity).ok()?;
            serde_json::to_value(*controller).ok()
        },
        apply_to_entity: |world, entity, value| {
            let mut controller: Platformer =
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            if let Ok(old) = world.get::<&Platformer>(entity) {
                controller.motion = old.motion;
            }
            world
                .insert_one(entity, controller)
                .map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.;

    #[test]
    fn only_the_active_solid_player_can_take_the_controller() {
        let mut spawns = PlayerSpawns::default();
        let mut actor =
            std::collections::BTreeMap::from([("sample.player_spawn".into(), json!({}))]);
        assert_eq!(spawns.check(&actor, false), None);
        actor.insert(COMPONENT.into(), json!({}));
        assert!(spawns.check(&actor, false).is_some());
        assert_eq!(PlayerSpawns::default().check(&actor, false), None);
        actor.insert("engine.collider2d".into(), json!({"sensor":true}));
        assert!(PlayerSpawns::default().check(&actor, false).is_some());
    }

    #[test]
    fn airborne_checkpoint_has_fixed_width_bytes_and_resumes_the_same_arc() {
        let mut world = World::new();
        let mut motor = Platformer::default();
        motor.velocity(Vec2::ZERO, DT);
        motor.hit_vertical();
        motor.velocity(Vec2::NEG_Y, DT);
        let hero = world.spawn((motor, Character2d::default()));
        let peak = Checkpoint::capture(&world, hero).unwrap();
        let bytes = serde_json::to_vec(&peak).unwrap();
        assert_eq!(bytes, br#"{"motion":{"vertical_speed":-360.0,"held":true,"buffered":0,"grace":0},"carry":{"remainder":[0,0],"position":null}}"#);
        let second = world.spawn((Platformer::default(),));
        serde_json::from_slice::<Checkpoint>(&bytes)
            .unwrap()
            .restore(&mut world, second)
            .unwrap();
        assert_eq!(Checkpoint::capture(&world, second), Some(peak));
        for _ in 0..60 {
            let mut resumed = world.get::<&mut Platformer>(second).unwrap();
            assert_eq!(resumed.velocity(Vec2::X, DT), motor.velocity(Vec2::X, DT));
        }
    }
    #[test]
    fn up_requires_a_floor_and_a_fresh_press() {
        let mut hero = Platformer::default();
        assert!(hero.velocity(Vec2::NEG_Y, DT).y > 0.);
        hero.hit_vertical();
        assert_eq!(hero.velocity(Vec2::NEG_Y, DT).y, -360.);
        hero.hit_vertical(); // ceiling
        hero.velocity(Vec2::ZERO, DT);
        assert!(hero.velocity(Vec2::NEG_Y, DT).y > 0.);
        for _ in 0..6 {
            hero.velocity(Vec2::NEG_Y, DT);
        }
        hero.hit_vertical();
        assert!(hero.velocity(Vec2::NEG_Y, DT).y > 0.);
        hero.velocity(Vec2::ZERO, DT);
        assert_eq!(
            hero.velocity(Vec2::new(120., -120.), DT),
            Vec2::new(120., -360.)
        );
        assert_eq!(json!(hero), json!({"gravity":900.0,"jump_speed":360.0}));
    }

    #[test]
    fn walk_off_grace_expires_and_gravity_is_bounded() {
        for (delay, allowed) in [(3, true), (4, false)] {
            let mut hero = Platformer::default();
            hero.velocity(Vec2::ZERO, DT);
            hero.hit_vertical();
            for _ in 0..delay {
                hero.velocity(Vec2::X, DT);
            }
            assert_eq!(hero.velocity(Vec2::NEG_Y, DT).y < 0., allowed);
            for _ in 0..200 {
                hero.velocity(Vec2::ZERO, DT);
            }
            assert_eq!(hero.motion.vertical_speed, 1200.);
        }
    }
}
