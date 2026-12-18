use super::*;
use crate::Parent;
use engine_core::{App, Plugin, Resources, Stage, Time, Transform, World};
use std::collections::BTreeSet;

/// Kinematic root with persistent velocity in logical pixels per second. Set this in
/// `FixedUpdate`. Subpixel residuals accumulate between ticks, including below 1/256 px/tick.
#[derive(Debug, Default, Clone, Copy)]
pub struct Character2d {
    pub velocity: Vec2,
    /// Last fixed tick's actual displacement and blocking colliders.
    pub movement: Movement2d,
    remainder: DVec2,
    position: Option<DVec2>,
}

/// Subpixel state for a controller that supplies a fresh velocity every tick.
/// Contacts belong to the old world. Never persist entity handles in a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterCarry {
    remainder: [u64; 2],
    position: Option<[u64; 2]>,
}

impl Character2d {
    pub fn new(velocity: Vec2) -> Self {
        Self {
            velocity,
            ..Self::default()
        }
    }

    /// Preserve the fractional movement left over after snapping to the collision grid.
    pub fn carry(&self) -> CharacterCarry {
        CharacterCarry {
            remainder: self.remainder.to_array().map(f64::to_bits),
            position: self.position.map(|p| p.to_array().map(f64::to_bits)),
        }
    }

    /// Restore the carry on a newly spawned actor before its first controlled tick.
    pub fn from_carry(carry: CharacterCarry) -> Option<Self> {
        let remainder = DVec2::from_array(carry.remainder.map(f64::from_bits));
        if !remainder.is_finite() || remainder.abs().max_element() > 0.5 / SUBPIXELS {
            return None;
        }
        let position = carry
            .position
            .map(|p| DVec2::from_array(p.map(f64::from_bits)));
        if position.is_some_and(|p| snap(p) != Some(p)) {
            return None;
        }
        Some(Self {
            remainder,
            position,
            ..Self::default()
        })
    }

    fn pivot(self, transform: &Transform) -> Option<DVec2> {
        let xy = transform.xy();
        if let Some(position) = self.position.filter(|p| p.as_vec2() == xy) {
            Some(position)
        } else {
            snap(xy.as_dvec2())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorPhase {
    Enter,
    Exit,
}

/// Emitted once per boundary crossing. A fast pass through a sensor produces both transitions
/// during the same tick. Entity despawn and tile layer removal release active pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SensorEvent2d {
    pub tick: u64,
    pub character: Entity,
    pub sensor: ColliderId,
    pub phase: SensorPhase,
}

#[derive(Default)]
struct ActiveSensors(BTreeMap<Entity, BTreeSet<ColliderId>>);

#[derive(Debug, Default)]
pub struct Physics2dPlugin;

impl Plugin for Physics2dPlugin {
    fn build(&self, app: &mut App) {
        if app.resources.contains::<ActiveSensors>() {
            return;
        }
        app.resources.get_or_insert_default::<CollisionWorld2d>();
        app.insert_resource(ActiveSensors::default())
            .add_event::<SensorEvent2d>()
            .add_system(Stage::FixedPostUpdate, step_physics2d);
    }
}

/// Rebuild the root collider snapshot, move characters, then publish events. A sensor is a
/// trigger volume; a character controller operates on a solid collider. Positions changed
/// externally before this stage (including teleports) take effect on this tick.
pub fn step_physics2d(world: &mut World, resources: &mut Resources) {
    let Some(time) = resources.get::<Time>() else {
        return;
    };
    let tick = time.fixed_tick_count();
    let dt = time.fixed_delta().as_secs_f64();
    let mut active = resources.remove::<ActiveSensors>().unwrap_or_default();
    let space = resources.get_or_insert_default::<CollisionWorld2d>();
    space.entity_tiles.clear();
    space.entity_tiles.extend(
        world
            .query::<(Entity, &TileCollider2d)>()
            .iter()
            .map(|(id, field)| (id, Arc::clone(&field.0))),
    );
    space.parts.clear();
    for (entity, tf, parts, body, parent) in world
        .query::<(
            Entity,
            &Transform,
            &ColliderParts2d,
            Option<&Character2d>,
            Option<&Parent>,
        )>()
        .iter()
    {
        if parent.is_some() {
            continue;
        }
        let pivot = body.map_or_else(|| snap(tf.xy().as_dvec2()), |b| b.pivot(tf));
        if let Some(pivot) = pivot {
            for &(key, c) in &parts.0 {
                space.parts.insert(
                    (entity, key),
                    Collider2d {
                        bounds: c.bounds.moved(pivot),
                        kind: c.kind,
                    },
                );
            }
        }
    }
    space.entities.clear();
    let mut movers = Vec::new();
    for (id, tf, c, body, parent) in world
        .query::<(
            Entity,
            &Transform,
            &Collider2d,
            Option<&Character2d>,
            Option<&Parent>,
        )>()
        .iter()
    {
        if parent.is_some() {
            continue;
        }
        let body = body.filter(|_| c.kind == CollisionKind::Solid);
        let pivot = body.map_or_else(|| snap(tf.xy().as_dvec2()), |b| b.pivot(tf));
        if let Some(pivot) = pivot {
            space.entities.insert(
                id,
                Collider2d {
                    bounds: c.bounds.moved(pivot),
                    kind: c.kind,
                },
            );
            if body.is_some() {
                movers.push((id, pivot));
            }
        }
    }
    movers.sort_unstable_by_key(|&(id, _)| id);
    let mut events = Vec::new();
    let mut next = BTreeMap::new();
    for (id, pivot) in movers {
        let bounds = space.entities[&id].bounds;
        let mut body = world.get::<&mut Character2d>(id).expect("queried mover");
        let wanted = body.velocity.as_dvec2() * dt + body.remainder;
        let delta = snap(wanted).unwrap_or_default();
        let delta = (pivot + delta).clamp(DVec2::splat(-LIMIT), DVec2::splat(LIMIT)) - pivot;
        let moved = space.sweep(bounds, delta, Some(id));
        let position = pivot + moved.applied;
        body.remainder = if wanted.is_finite() {
            (wanted - delta).clamp(
                DVec2::splat(-0.5 / SUBPIXELS),
                DVec2::splat(0.5 / SUBPIXELS),
            )
        } else {
            DVec2::ZERO
        };
        for axis in 0..2 {
            if moved.contacts[axis].is_some() {
                body.remainder[axis] = 0.0;
            }
        }
        body.position = Some(position);
        body.movement = moved;
        let mut transform = world.get::<&mut Transform>(id).expect("queried transform");
        transform.position.x = position.x as f32;
        transform.position.y = position.y as f32;
        let mut emit = |sensor, phase| {
            events.push(SensorEvent2d {
                tick,
                character: id,
                sensor,
                phase,
            })
        };

        // Observe spawn/teleport/unload before testing the actual two swept segments.
        let before = active.0.remove(&id).unwrap_or_default();
        let mut inside: BTreeSet<_> = space
            .overlap(bounds, Some(CollisionKind::Sensor))
            .into_iter()
            .filter(|s| s.owner() != Some(id))
            .collect();
        for &sensor in before.difference(&inside) {
            emit(sensor, SensorPhase::Exit);
        }
        for &sensor in inside.difference(&before) {
            emit(sensor, SensorPhase::Enter);
        }
        let mut from = bounds;
        for axis in 0..2 {
            let distance = moved.applied[axis];
            if distance == 0.0 {
                continue;
            }
            let mut by = DVec2::ZERO;
            by[axis] = distance;
            let to = from.moved(by);
            let swept = from.union(to);
            let mut changes = Vec::new();
            space.visit(swept, |sensor, c| {
                if sensor.owner() == Some(id) {
                    return;
                }
                if c.kind != CollisionKind::Sensor || !swept.overlaps(c.bounds) {
                    return;
                }
                let (entry, exit) = if distance > 0.0 {
                    (
                        c.bounds.min[axis] - from.max[axis],
                        c.bounds.max[axis] - from.min[axis],
                    )
                } else {
                    (
                        from.min[axis] - c.bounds.max[axis],
                        from.max[axis] - c.bounds.min[axis],
                    )
                };
                if !inside.contains(&sensor) {
                    changes.push((entry, sensor, SensorPhase::Enter));
                }
                if !to.overlaps(c.bounds) {
                    changes.push((exit, sensor, SensorPhase::Exit));
                }
            });
            changes.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (_, sensor, phase) in changes {
                match phase {
                    SensorPhase::Enter => {
                        inside.insert(sensor);
                    }
                    SensorPhase::Exit => {
                        inside.remove(&sensor);
                    }
                }
                emit(sensor, phase);
            }
            from = to;
        }
        if !inside.is_empty() {
            next.insert(id, inside);
        }
        for (_, part) in space.parts.range_mut((id, 0)..=(id, u16::MAX)) {
            part.bounds = part.bounds.moved(position - pivot);
        }
        space
            .entities
            .get_mut(&id)
            .expect("queried collider")
            .bounds = from;
    }
    // Characters can disappear without a final movement tick.
    for (character, sensors) in active.0 {
        for sensor in sensors {
            events.push(SensorEvent2d {
                tick,
                character,
                sensor,
                phase: SensorPhase::Exit,
            });
        }
    }
    resources.insert(ActiveSensors(next));
    for event in events {
        resources.send_event(event);
    }
}
