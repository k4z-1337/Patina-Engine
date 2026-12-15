//! Solver boundary. Conversion into metres occurs only here; handles never escape.
use super::{
    BodyKind, Collider2d, CollisionLayers, CompoundBody2d, Joint2d, MAX_BODIES, RigidBody2d, Shape,
    finite, twice_area,
};
use rapier2d::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    pub pixels_per_metre: f32,
    pub gravity: [f32; 2],
    pub fixed_hz: u16,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            pixels_per_metre: super::DEFAULT_PIXELS_PER_METRE,
            gravity: [0., 320.],
            fixed_hz: 60,
        }
    }
}
/// How many `f32` steps each way [`DynamicsWorld::angle_to_restore`] searches.
pub const RESTORE_ULPS: u32 = 8;

/// A spawn angle the solver reports back as exactly `saved`, nearest first; `Some(saved)` for
/// non-finite input, which spawning refuses anyway.
fn spawn_angle_for(saved: f32) -> Option<f32> {
    let reported = |a: f32| Rotation::new(a).angle();
    if !saved.is_finite() || reported(saved) == saved {
        return Some(saved);
    }
    let (mut up, mut down) = (saved, saved);
    for _ in 0..RESTORE_ULPS {
        up = up.next_up();
        down = down.next_down();
        for a in [up, down] {
            if reported(a) == saved {
                return Some(a);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyState {
    pub position: [f32; 2],
    pub rotation: f32,
    pub velocity: [f32; 2],
    pub angular_velocity: f32,
    pub sleeping: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pair2d {
    pub first: String,
    pub second: String,
    pub sensor: bool,
}
#[derive(Debug, Clone, PartialEq)]
pub struct RayHit2d {
    pub body: String,
    pub point: [f32; 2],
    pub distance: f32,
}
struct Entry {
    body: RigidBodyHandle,
    colliders: Vec<ColliderHandle>,
    kind: BodyKind,
}
fn groups(layers: CollisionLayers) -> InteractionGroups {
    InteractionGroups::new(
        Group::from_bits_retain(layers.membership),
        Group::from_bits_retain(layers.mask),
        InteractionTestMode::And,
    )
}
pub struct DynamicsWorld {
    settings: Settings,
    world: PhysicsWorld,
    entries: BTreeMap<String, Entry>,
    names: BTreeMap<(u32, u32), String>,
    joints: BTreeMap<String, (Joint2d, ImpulseJointHandle)>,
    pub tick: u64,
    contacts: BTreeSet<Pair2d>,
    entered: Vec<Pair2d>,
    exited: Vec<Pair2d>,
}
impl DynamicsWorld {
    pub fn new(settings: Settings) -> Result<Self, String> {
        if !(1.0..=4096.).contains(&settings.pixels_per_metre)
            || !finite(settings.gravity)
            || !(1..=1000).contains(&settings.fixed_hz)
        {
            return Err("invalid fixed-step dynamics settings".into());
        }
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::from_array(settings.gravity) / settings.pixels_per_metre;
        world.integration_parameters.dt = 1. / f32::from(settings.fixed_hz);
        Ok(Self {
            settings,
            world,
            entries: BTreeMap::new(),
            names: BTreeMap::new(),
            joints: BTreeMap::new(),
            tick: 0,
            contacts: BTreeSet::new(),
            entered: vec![],
            exited: vec![],
        })
    }
    pub(crate) fn fixed_delta(&mut self, dt: f32) {
        if dt.is_finite() && dt > 0. {
            self.world.integration_parameters.dt = dt;
        }
    }
    pub fn settings(&self) -> Settings {
        self.settings
    }
    fn units(&self, v: [f32; 2]) -> Vector {
        Vector::from_array(v) / self.settings.pixels_per_metre
    }
    pub fn spawn(
        &mut self,
        def: &RigidBody2d,
        position: [f32; 2],
        angle: f32,
    ) -> Result<(), String> {
        def.validate()?;
        if !self.has_room()
            || self.entries.contains_key(&def.id)
            || !finite(position)
            || !angle.is_finite()
        {
            return Err(crate::body_refused(&def.id));
        }
        let mut body = match def.kind {
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
            BodyKind::Kinematic => RigidBodyBuilder::kinematic_position_based(),
            BodyKind::Fixed => RigidBodyBuilder::fixed(),
        }
        .translation(self.units(position))
        .rotation(angle)
        .linvel(self.units(def.velocity))
        .ccd_enabled(def.continuous);
        if def.lock_rotation {
            body = body.lock_rotations();
        }
        let collider = self.collider(&def.collider, &def.id)?;
        let (body, collider) = self.world.insert(body, collider);
        self.names.insert(collider.into_raw_parts(), def.id.clone());
        self.entries.insert(
            def.id.clone(),
            Entry {
                body,
                colliders: vec![collider],
                kind: def.kind,
            },
        );
        Ok(())
    }
    /// Bodies this world holds, authored and engine-made, at most [`MAX_BODIES`].
    #[must_use]
    pub fn body_count(&self) -> u32 {
        u32::try_from(self.entries.len()).unwrap_or(u32::MAX)
    }
    fn has_room(&self) -> bool {
        u32::try_from(self.entries.len()).is_ok_and(|n| n < MAX_BODIES)
    }
    /// Spawn an engine-made body of several colliders, each with its own mass. Its
    /// contacts, state, impulses and removal use `id` like any other body.
    pub fn spawn_compound(
        &mut self,
        def: &CompoundBody2d,
        position: [f32; 2],
        angle: f32,
    ) -> Result<(), String> {
        def.validate()?;
        if !self.has_room()
            || self.entries.contains_key(&def.id)
            || !finite(position)
            || !angle.is_finite()
        {
            return Err(crate::body_refused(&def.id));
        }
        let builders = def
            .parts
            .iter()
            .map(|p| Ok(self.collider(&p.collider, &def.id)?.mass(p.mass_kg)))
            .collect::<Result<Vec<_>, String>>()?;
        let builder = if def.kind == BodyKind::Fixed {
            RigidBodyBuilder::fixed()
        } else {
            RigidBodyBuilder::dynamic()
        };
        let body = self.world.insert_body(
            builder
                .translation(self.units(position))
                .rotation(angle)
                .linvel(self.units(def.velocity)),
        );
        let mut colliders = Vec::with_capacity(builders.len());
        for b in builders {
            let c = self.world.insert_collider(b, Some(body));
            self.names.insert(c.into_raw_parts(), def.id.clone());
            colliders.push(c);
        }
        self.entries.insert(
            def.id.clone(),
            Entry {
                body,
                colliders,
                kind: def.kind,
            },
        );
        Ok(())
    }
    fn collider(&self, c: &Collider2d, id: &str) -> Result<ColliderBuilder, String> {
        let scale = self.settings.pixels_per_metre;
        let collider = match &c.shape {
            Shape::Box { half } => ColliderBuilder::cuboid(half[0] / scale, half[1] / scale),
            Shape::Circle { radius } => ColliderBuilder::ball(radius / scale),
            Shape::Polygon { points } => {
                // The solver wants counter-clockwise corners; validation already refused
                // anything it would reshape, so this keeps every authored corner.
                let mut metres: Vec<Vector> = points
                    .iter()
                    .map(|p| Vector::from_array(*p) / scale)
                    .collect();
                if twice_area(points) < 0. {
                    metres.reverse();
                }
                ColliderBuilder::convex_polyline(metres)
                    .ok_or_else(|| format!("the solver refused the polygon on {id}"))?
            }
        }
        .translation(self.units(c.offset))
        .sensor(c.sensor)
        .density(c.material.density)
        .friction(c.material.friction)
        .friction_combine_rule(CoefficientCombineRule::Min)
        .restitution(c.material.restitution)
        .collision_groups(groups(c.layers))
        .active_collision_types(ActiveCollisionTypes::all());
        Ok(collider)
    }
    /// Whether body `id` reports contacts with fixed bodies while it is fixed itself. On by
    /// default. Engine-made static pieces, such as the intact bricks of a destructible wall,
    /// turn it off: touching fixed pieces then cost no narrow-phase work and send no
    /// contact events. Moving bodies still touch them. Returns whether `id` exists.
    pub fn set_fixed_pair_contacts(&mut self, id: &str, on: bool) -> bool {
        let Some(e) = self.entries.get(id) else {
            return false;
        };
        let types = if on {
            ActiveCollisionTypes::all()
        } else {
            ActiveCollisionTypes::all() - ActiveCollisionTypes::FIXED_FIXED
        };
        for c in &e.colliders {
            if let Some(collider) = self.world.colliders.get_mut(*c) {
                collider.set_active_collision_types(types);
            }
        }
        true
    }
    pub fn remove(&mut self, id: &str) -> bool {
        let Some(e) = self.entries.remove(id) else {
            return false;
        };
        self.joints
            .retain(|_, (j, _)| j.first != id && j.second != id);
        self.world.remove_body(e.body);
        for c in &e.colliders {
            self.names.remove(&c.into_raw_parts());
        }
        true
    }
    /// The angle to spawn a body at so that [`Self::state`] reports `saved` back exactly.
    ///
    /// The solver keeps a rotation as a unit complex number, so an angle read from a body and
    /// spawned again can come back an ulp or two off, and a save loaded and saved again would
    /// differ. This tries `saved`, then its neighbouring `f32`s nearest first (at most
    /// [`RESTORE_ULPS`] each way), for one the solver turns back into `saved`. It returns
    /// `saved` when none does, and non-finite input unchanged. An angle from
    /// [`Self::savable_angle`] always has one.
    #[must_use]
    pub fn angle_to_restore(saved: f32) -> f32 {
        spawn_angle_for(saved).unwrap_or(saved)
    }

    /// The angle to save for a body that reports `reported`: `reported` itself when a body
    /// can be spawned to report it again ([`Self::angle_to_restore`]), otherwise the angle a
    /// body spawned at `reported` reports. A turning body's rotation is not always one a spawn
    /// can make; saving this instead keeps load-then-save byte for byte, and loads the same
    /// body either way.
    #[must_use]
    pub fn savable_angle(reported: f32) -> f32 {
        if spawn_angle_for(reported).is_some() {
            reported
        } else {
            Rotation::new(reported).angle()
        }
    }

    pub fn state(&self, id: &str) -> Option<BodyState> {
        let b = self.world.bodies.get(self.entries.get(id)?.body)?;
        let k = self.settings.pixels_per_metre;
        Some(BodyState {
            position: (b.translation() * k).to_array(),
            rotation: b.rotation().angle(),
            velocity: (b.linvel() * k).to_array(),
            angular_velocity: b.angvel(),
            sleeping: b.is_sleeping(),
        })
    }
    /// A digest of every body's pose and motion, in body ID order: what Studio's Play, MCP's
    /// `debug_session` and an exported game compare to show they stepped a scene alike. FNV-1a
    /// over each ID's length (`u64`) and bytes, then the bits of its position, rotation,
    /// velocity and angular velocity, little-endian; the tick is not hashed.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for id in self.entries.keys() {
            let Some(s) = self.state(id) else { continue };
            // An ID is at most 128 bytes; its length is hashed at a fixed width.
            eat(&u64::try_from(id.len()).unwrap_or(u64::MAX).to_le_bytes());
            eat(id.as_bytes());
            for v in [
                s.position[0],
                s.position[1],
                s.rotation,
                s.velocity[0],
                s.velocity[1],
                s.angular_velocity,
            ] {
                eat(&v.to_bits().to_le_bytes());
            }
        }
        h
    }
    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
    pub fn apply_impulse(&mut self, id: &str, kg_pixel_per_second: [f32; 2]) -> Result<(), String> {
        let e = self.entries.get(id).ok_or("unknown impulse target")?;
        if e.kind != BodyKind::Dynamic || !finite(kg_pixel_per_second) {
            return Err("impulses require a dynamic body and finite vector".into());
        }
        let impulse = self.units(kg_pixel_per_second);
        self.world.bodies[e.body].apply_impulse(impulse, true);
        Ok(())
    }
    /// Set a dynamic body's spin, radians per second: restoring a saved section that was
    /// turning as it fell.
    pub fn set_angular_velocity(
        &mut self,
        id: &str,
        radians_per_second: f32,
    ) -> Result<(), String> {
        let e = self.entries.get(id).ok_or("unknown spin target")?;
        if e.kind != BodyKind::Dynamic || !radians_per_second.is_finite() {
            return Err("spin requires a dynamic body and a finite rate".into());
        }
        self.world.bodies[e.body].set_angvel(radians_per_second, true);
        Ok(())
    }
    pub fn move_kinematic(
        &mut self,
        id: &str,
        position: [f32; 2],
        angle: f32,
    ) -> Result<(), String> {
        let e = self.entries.get(id).ok_or("unknown kinematic target")?;
        if e.kind != BodyKind::Kinematic || !finite(position) || !angle.is_finite() {
            return Err("invalid kinematic target".into());
        }
        let pos = self.units(position);
        let body = &mut self.world.bodies[e.body];
        body.set_next_kinematic_translation(pos);
        body.set_next_kinematic_rotation(Rotation::new(angle));
        Ok(())
    }
    pub fn friction(&mut self, id: &str, value: f32) -> Result<(), String> {
        if !(0.0..=8.).contains(&value) {
            return Err("invalid surface friction".into());
        }
        let e = self.entries.get(id).ok_or("unknown surface")?;
        for c in &e.colliders {
            self.world.colliders[*c].set_friction(value);
        }
        Ok(())
    }
    pub fn add_joint(&mut self, joint: &Joint2d) -> Result<(), String> {
        joint.validate()?;
        if !u32::try_from(self.joints.len()).is_ok_and(|n| n < super::MAX_JOINTS)
            || self.joints.contains_key(&joint.id)
        {
            return Err(super::JOINT_REFUSED.into());
        }
        let a = self
            .entries
            .get(&joint.first)
            .ok_or(super::MISSING_FIRST_ENDPOINT)?
            .body;
        let b = self
            .entries
            .get(&joint.second)
            .ok_or(super::MISSING_SECOND_ENDPOINT)?
            .body;
        let j = RevoluteJointBuilder::new()
            .local_anchor1(self.units(joint.anchor_first))
            .local_anchor2(self.units(joint.anchor_second))
            .contacts_enabled(false);
        let handle = self.world.insert_impulse_joint(a, b, j);
        self.joints
            .insert(joint.id.clone(), (joint.clone(), handle));
        Ok(())
    }
    pub fn remove_joint(&mut self, id: &str) -> bool {
        let Some((_, h)) = self.joints.remove(id) else {
            return false;
        };
        self.world.remove_impulse_joint(h);
        true
    }
    pub fn has_joint(&self, id: &str) -> bool {
        self.joints.contains_key(id)
    }
    pub fn step(&mut self) {
        self.world.step();
        self.tick += 1;
        let mut next = BTreeSet::new();
        let mut add = |a: ColliderHandle, b: ColliderHandle, sensor| {
            let (Some(a), Some(b)) = (
                self.names.get(&a.into_raw_parts()),
                self.names.get(&b.into_raw_parts()),
            ) else {
                return;
            };
            let (first, second) = if a < b { (a, b) } else { (b, a) };
            next.insert(Pair2d {
                first: first.clone(),
                second: second.clone(),
                sensor,
            });
        };
        for pair in self
            .world
            .contact_pairs()
            .filter(|p| p.has_any_active_contact())
        {
            add(pair.collider1, pair.collider2, false);
        }
        for (a, _, b, _, touching) in self.world.intersection_pairs() {
            if touching {
                add(a, b, true);
            }
        }
        self.entered.clear();
        self.entered
            .extend(next.difference(&self.contacts).cloned());
        self.exited.clear();
        self.exited.extend(self.contacts.difference(&next).cloned());
        self.contacts = next;
    }
    pub fn contacts(&self) -> &BTreeSet<Pair2d> {
        &self.contacts
    }
    pub fn entered(&self) -> &[Pair2d] {
        &self.entered
    }
    pub fn exited(&self) -> &[Pair2d] {
        &self.exited
    }
    pub fn raycast(
        &self,
        origin: [f32; 2],
        direction: [f32; 2],
        max_distance: f32,
        layers: CollisionLayers,
        include_sensors: bool,
    ) -> Option<RayHit2d> {
        if !finite(origin) || !finite(direction) || !max_distance.is_finite() || max_distance <= 0.
        {
            return None;
        }
        let v = Vector::from_array(direction).try_normalize()?;
        let ray = Ray::new(self.units(origin), v);
        let mut filter = QueryFilter::default().groups(groups(layers));
        if !include_sensors {
            filter = filter.exclude_sensors();
        }
        let (collider, t) = self.world.cast_ray(
            &ray,
            max_distance / self.settings.pixels_per_metre,
            true,
            filter,
        )?;
        let distance = t * self.settings.pixels_per_metre;
        Some(RayHit2d {
            body: self.names.get(&collider.into_raw_parts())?.clone(),
            distance,
            point: (Vector::from_array(origin) + v * distance).to_array(),
        })
    }
}
