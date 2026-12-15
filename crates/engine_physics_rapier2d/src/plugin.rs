//! FixedUpdate bridge for authored bodies and joints.
use super::{
    BodyKind, DynamicsWorld, Joint2d, Pair2d, RigidBody2d, Settings, body_without_transform,
    duplicate_body, duplicate_joint, joint_refused,
};
use engine_core::{App, Entity, Plugin, Resources, Stage, Time, Transform, World};
use engine_ecs::{Parent, physics2d::Character2d};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicContact {
    pub tick: u64,
    pub pair: Pair2d,
    pub entered: bool,
}
#[derive(Default, Debug)]
pub struct DynamicsIssues(pub Vec<String>);
struct Binding {
    entity: Entity,
    def: RigidBody2d,
    start: [f32; 3],
}
#[derive(Default)]
struct Bindings {
    bodies: BTreeMap<String, Binding>,
    joints: BTreeMap<String, Joint2d>,
}

/// Steps authored bodies and hinge joints in FixedUpdate. Physics2dPlugin moves a Character2d in
/// FixedPostUpdate, after this step, so a body this step pushes sees the character where the
/// previous fixed tick left it. A Character2d never receives transform writes from this plugin.
#[derive(Default)]
pub struct DynamicsPlugin {
    pub settings: Settings,
}
impl Plugin for DynamicsPlugin {
    fn build(&self, app: &mut App) {
        match DynamicsWorld::new(self.settings) {
            Ok(sim) => {
                app.insert_resource(sim);
            }
            Err(e) => {
                app.insert_resource(DynamicsIssues(vec![e]));
                return;
            }
        }
        app.add_event::<DynamicContact>();
        app.add_named_system(Stage::FixedUpdate, "dynamics.step", step_dynamics);
    }
}
pub fn step_dynamics(world: &mut World, res: &mut Resources) {
    let Some(mut sim) = res.remove::<DynamicsWorld>() else {
        return;
    };
    let mut registry = res.remove::<Bindings>().unwrap_or_default();
    let mut issues = DynamicsIssues::default();
    if let Some(clock) = res.get::<Time>() {
        sim.fixed_delta(clock.fixed_delta_secs());
    }
    let mut bodies = BTreeMap::new();
    // A body with nowhere to stand is skipped, and said so.
    for body in world.query::<&RigidBody2d>().without::<&Transform>().iter() {
        issues.0.push(body_without_transform(&body.id));
    }
    for (e, body, tf, character, parent) in world
        .query::<(
            Entity,
            &RigidBody2d,
            &Transform,
            Option<&Character2d>,
            Option<&Parent>,
        )>()
        .iter()
    {
        if parent.is_some() {
            issues
                .0
                .push(format!("physics body {} needs a world-space root", body.id));
            continue;
        }
        let mut def = body.clone();
        if character.is_some() {
            def.kind = BodyKind::Kinematic;
        }
        if bodies
            .insert(
                def.id.clone(),
                Some((e, def, [tf.position.x, tf.position.y, tf.rotation_2d()])),
            )
            .is_some()
        {
            issues.0.push(duplicate_body(&body.id));
            bodies.insert(body.id.clone(), None);
        }
    }
    registry.bodies.retain(|id, _| {
        if bodies.get(id).is_some_and(Option::is_some) {
            true
        } else {
            sim.remove(id);
            false
        }
    });
    for (id, record) in bodies {
        let Some((entity, def, pose)) = record else {
            continue;
        };
        let rebuild = registry.bodies.get(&id).is_none_or(|b| {
            b.entity != entity || b.def != def || (def.kind == BodyKind::Fixed && b.start != pose)
        });
        if rebuild {
            if registry.bodies.remove(&id).is_some() {
                sim.remove(&id);
            }
            if let Err(e) = sim.spawn(&def, [pose[0], pose[1]], pose[2]) {
                issues.0.push(e);
                continue;
            }
            registry.bodies.insert(
                id,
                Binding {
                    entity,
                    def,
                    start: pose,
                },
            );
        } else if def.kind == BodyKind::Kinematic
            && let Err(e) = sim.move_kinematic(&id, [pose[0], pose[1]], pose[2])
        {
            issues.0.push(e);
        }
    }
    let mut joints = BTreeMap::new();
    for joint in world.query::<&Joint2d>().iter() {
        if joints
            .insert(joint.id.clone(), Some(joint.clone()))
            .is_some()
        {
            issues.0.push(duplicate_joint(&joint.id));
            joints.insert(joint.id.clone(), None);
        }
    }
    registry.joints.retain(|id, _| {
        if joints.get(id).is_some_and(Option::is_some) {
            true
        } else {
            sim.remove_joint(id);
            false
        }
    });
    for (id, joint) in joints {
        let Some(joint) = joint else {
            continue;
        };
        if sim.has_joint(&id) && registry.joints.get(&id) == Some(&joint) {
            continue;
        }
        sim.remove_joint(&id);
        registry.joints.remove(&id);
        match sim.add_joint(&joint) {
            Ok(()) => {
                registry.joints.insert(id, joint);
            }
            Err(e) => issues.0.push(joint_refused(&id, &e)),
        }
    }
    sim.step();
    for (id, b) in &registry.bodies {
        if b.def.kind == BodyKind::Dynamic
            && let Some(state) = sim.state(id)
            && let Ok(mut tf) = world.get::<&mut Transform>(b.entity)
        {
            tf.position.x = state.position[0];
            tf.position.y = state.position[1];
            tf.set_rotation_2d(state.rotation);
        }
    }
    for (entered, pairs) in [(true, sim.entered()), (false, sim.exited())] {
        for pair in pairs {
            res.send_event(DynamicContact {
                tick: sim.tick,
                entered,
                pair: pair.clone(),
            });
        }
    }
    issues.0.sort();
    res.insert(issues);
    res.insert(registry);
    res.insert(sim);
}
