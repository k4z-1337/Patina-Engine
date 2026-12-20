//! Fixed-tick grid following. Navigation selects destinations and the kinematic physics
//! controller resolves every ordinary move against the live world. Named links require a
//! game decision; an authorized ladder can use normal movement, a warp may reposition first.
use crate::{Cell, Edge, NavGrid, Path, Waypoint};
use engine_core::{App, Plugin, Resources, Stage, Time, Transform, World};
use engine_ecs::Entity;
use engine_ecs::physics2d::{Character2d, Physics2dPlugin};
use glam::{DVec2, Vec2};
use std::collections::{BTreeMap, VecDeque};

/// World-space position of the upper-left edge of cell `[0,0]`, and square cell size in pixels.
#[derive(Debug, Clone, Copy)]
pub struct NavSpace {
    origin: Vec2,
    cell_size: u16,
}

impl NavSpace {
    pub fn new(origin: Vec2, cell_size: u16) -> Option<Self> {
        (origin.is_finite() && cell_size != 0).then_some(Self { origin, cell_size })
    }
    pub fn cell_size(self) -> u16 {
        self.cell_size
    }
    pub fn center(self, cell: Cell) -> Vec2 {
        (self.origin.as_dvec2()
            + (DVec2::new(f64::from(cell.0[0]), f64::from(cell.0[1])) + 0.5)
                * f64::from(self.cell_size))
        .as_vec2()
    }
    pub fn cell(self, world: Vec2) -> Option<Cell> {
        let at = ((world.as_dvec2() - self.origin.as_dvec2()) / f64::from(self.cell_size)).floor();
        let valid =
            |v: f64| v.is_finite() && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&v);
        // Flooring and the range checks above prove the integer cell coordinates fit i32.
        (valid(at.x) && valid(at.y)).then(|| Cell::new(at.x as i32, at.y as i32))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavStatus {
    Idle,
    Moving,
    /// No waypoints remain. A flow follower can request the next edge here.
    Arrived,
    /// The grid changed since planning. The game or its request queue must repath.
    NeedsPath,
    /// At the departure cell. Inspect pending_link and authorize or replace this route.
    WaitingForLink,
}

pub struct NavAgent {
    speed: u16,
    revision: u64,
    status: NavStatus,
    remaining: VecDeque<Waypoint>,
    link_authorized: bool,
}

impl NavAgent {
    pub fn new(pixels_per_second: u16) -> Option<Self> {
        (pixels_per_second != 0).then_some(Self {
            speed: pixels_per_second,
            revision: 0,
            status: NavStatus::Idle,
            remaining: VecDeque::new(),
            link_authorized: false,
        })
    }
    pub fn status(&self) -> NavStatus {
        self.status
    }
    pub fn waypoints(&self) -> &VecDeque<Waypoint> {
        &self.remaining
    }
    pub fn follow(&mut self, path: Path) {
        self.remaining = path.steps.into();
        self.revision = path.revision;
        self.status = NavStatus::Moving;
        self.link_authorized = false;
    }
    /// Follow one already-computed shared field edge without allocating a fresh path per tick.
    pub fn follow_edge(&mut self, edge: &Edge, revision: u64) {
        self.remaining.clear();
        self.remaining.push_back(Waypoint {
            cell: edge.to,
            link: edge.link.clone(),
        });
        self.revision = revision;
        self.status = NavStatus::Moving;
        self.link_authorized = false;
    }
    pub fn stop(&mut self) {
        self.remaining.clear();
        self.status = NavStatus::Idle;
        self.link_authorized = false;
    }
    pub fn pending_link(&self) -> Option<(&str, Cell)> {
        if self.status != NavStatus::WaitingForLink {
            return None;
        }
        let point = self.remaining.front()?;
        Some((point.link.as_deref()?, point.cell))
    }
    pub fn authorize_link(&mut self, id: &str) -> bool {
        if self
            .pending_link()
            .is_some_and(|(pending, _)| pending == id)
        {
            self.link_authorized = true;
            self.status = NavStatus::Moving;
            true
        } else {
            false
        }
    }

    /// Velocity requested from a kinematic controller for this fixed step. Games keeping an
    /// editable grid in their own resource can use the same follower as the ECS plugin.
    pub fn desired_velocity(
        &mut self,
        position: Vec2,
        space: NavSpace,
        grid: &NavGrid,
        dt: f32,
    ) -> Vec2 {
        if !position.is_finite() || !dt.is_finite() || dt <= 0. {
            return Vec2::ZERO;
        }
        if !matches!(self.status, NavStatus::Moving | NavStatus::WaitingForLink) {
            return Vec2::ZERO;
        }
        while let Some(point) = self.remaining.front() {
            if grid.revision() != self.revision {
                // Finish an already-authorized crossing when an unrelated door changes.
                // Replanning from mid-ladder could leave the agent in a non-walkable cell.
                let finishing_link = self.link_authorized
                    && point
                        .link
                        .as_deref()
                        .and_then(|id| grid.link(id))
                        .is_some_and(|link| link.to == point.cell && !grid.blocked(link.to));
                if !finishing_link {
                    self.status = NavStatus::NeedsPath;
                    return Vec2::ZERO;
                }
            }
            if point.link.is_some() && !self.link_authorized {
                self.status = NavStatus::WaitingForLink;
                return Vec2::ZERO;
            }
            let delta = space.center(point.cell) - position;
            let distance = delta.length();
            // Physics movement is quantized to 1/256 of a logical pixel.
            if distance > 1. / 256. {
                return delta * (f32::from(self.speed) / distance).min(1. / dt);
            }
            self.remaining.pop_front();
            self.link_authorized = false;
        }
        self.status = NavStatus::Arrived;
        Vec2::ZERO
    }
}

#[derive(Default)]
pub struct NavAgentPlugin;
impl Plugin for NavAgentPlugin {
    fn build(&self, app: &mut App) {
        if app.resources.contains::<AgentSystems>() {
            return;
        }
        app.insert_resource(AgentSystems);
        app.add_plugin(Physics2dPlugin);
        app.add_named_system(Stage::FixedUpdate, "navigation.follow", follow_agents)
            .add_named_system(Stage::FixedUpdate, "navigation.separation", separate_agents);
    }
}
fn follow_agents(world: &mut World, res: &mut Resources) {
    let space = res.get::<NavSpace>().copied();
    let grid = res.get::<NavGrid>();
    let dt = res.get::<Time>().map(Time::fixed_delta_secs);
    for (transform, agent, body) in
        world.query_mut::<(&Transform, &mut NavAgent, &mut Character2d)>()
    {
        body.velocity = match (space, grid, dt) {
            (Some(space), Some(grid), Some(dt)) if dt > 0. => {
                agent.desired_velocity(transform.xy(), space, grid, dt)
            }
            _ => Vec2::ZERO,
        };
    }
}

struct AgentSystems;

/// Optional center-to-center distance in logical pixels. Followers slow for traffic ahead in
/// their lane, over at most one cell. Static obstacles and actual contacts remain physics-owned.
#[derive(Clone, Copy, Debug)]
pub struct NavSeparation(pub u16);

fn separate_agents(world: &mut World, res: &mut Resources) {
    let Some(space) = res.get::<NavSpace>().copied() else {
        return;
    };
    let Some(dt) = res.get::<Time>().map(Time::fixed_delta_secs) else {
        return;
    };
    if dt <= 0. || world.query::<&NavSeparation>().iter().next().is_none() {
        return;
    }
    let mut buckets: BTreeMap<Cell, Vec<(Entity, Vec2)>> = BTreeMap::new();
    for (id, transform, _) in world.query::<(Entity, &Transform, &NavAgent)>().iter() {
        let pos = transform.xy();
        if let Some(cell) = space.cell(pos) {
            buckets.entry(cell).or_default().push((id, pos));
        }
    }
    for (id, transform, spacing, body) in
        world.query_mut::<(Entity, &Transform, &NavSeparation, &mut Character2d)>()
    {
        let pos = transform.xy();
        let Some(cell) = space.cell(pos) else {
            continue;
        };
        let speed = body.velocity.length();
        if speed <= 0. {
            continue;
        }
        let heading = body.velocity / speed;
        let gap = f32::from(spacing.0.min(space.cell_size()));
        let mut travel = speed * dt;
        for y in -1..=1 {
            for x in -1..=1 {
                let Some(bucket) = cell.offset(x, y).and_then(|k| buckets.get(&k)) else {
                    continue;
                };
                for (other, at) in bucket {
                    if *other == id {
                        continue;
                    }
                    let d = *at - pos;
                    let ahead = d.dot(heading);
                    if ahead > 0. && d.perp_dot(heading).abs() < gap * 0.5 {
                        travel = travel.min((ahead - gap).max(0.));
                    }
                }
            }
        }
        body.velocity = heading * (travel / dt);
    }
}
