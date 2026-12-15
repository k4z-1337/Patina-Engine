//! Optional 2D rigid bodies. Public units are logical pixels, seconds, kilograms and radians.
//! The solver works in metres and owns only dynamic bodies. Character2d remains authoritative.
#![forbid(unsafe_code)]
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyKind {
    Fixed,
    Kinematic,
    #[default]
    Dynamic,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Shape {
    Box {
        half: [f32; 2],
    },
    Circle {
        radius: f32,
    },
    /// A convex polygon, in pixels local to the body (before `offset`). Either winding is
    /// accepted; see [`check_polygon`] for what is refused.
    Polygon {
        points: Vec<[f32; 2]>,
    },
}

/// Most corners a polygon collider may have.
pub const MAX_POLYGON_POINTS: u32 = 16;
/// Smallest turn at any corner, as the sine of the angle. The solver merges nearly straight
/// corners on its own, so they are refused here instead of silently dropped.
pub const MIN_POLYGON_TURN: f32 = 0.035;
/// Smallest polygon area, in square pixels.
pub const MIN_POLYGON_AREA: f32 = 0.01;

/// Twice the signed area: positive when the points run counter-clockwise with `y` up.
fn twice_area(points: &[[f32; 2]]) -> f32 {
    let n = points.len();
    (0..n)
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum()
}

/// Check that `points` is a convex polygon the solver keeps exactly as authored: 3 to
/// [`MAX_POLYGON_POINTS`] finite corners within 8192 px, no repeated or nearly straight corner
/// (a turn of at least [`MIN_POLYGON_TURN`]), simple and convex (every corner strictly inside
/// every edge, which also refuses stars), and at least [`MIN_POLYGON_AREA`].
pub fn check_polygon(points: &[[f32; 2]]) -> Result<(), String> {
    let n = points.len();
    if u32::try_from(n).map_or(true, |n| !(3..=MAX_POLYGON_POINTS).contains(&n)) {
        return Err(format!(
            "a polygon needs 3 to {MAX_POLYGON_POINTS} points, got {n}"
        ));
    }
    if let Some(i) = points
        .iter()
        .position(|p| !p.iter().all(|x| x.is_finite() && x.abs() <= 8192.))
    {
        return Err(format!(
            "polygon point {i} must be finite and within 8192 px"
        ));
    }
    let area = twice_area(points) * 0.5;
    if area.abs() < MIN_POLYGON_AREA {
        return Err(format!(
            "polygon area must be at least {MIN_POLYGON_AREA} px², got {}",
            area.abs()
        ));
    }
    let sign = area.signum();
    let edge = |i: usize| {
        let (a, b) = (points[i], points[(i + 1) % n]);
        [b[0] - a[0], b[1] - a[1]]
    };
    for i in 0..n {
        let (e1, e2) = (edge(i), edge((i + 1) % n));
        let (l1, l2) = (e1[0].hypot(e1[1]), e2[0].hypot(e2[1]));
        if l1 < 0.01 {
            return Err(format!("polygon points {i} and {} coincide", (i + 1) % n));
        }
        let turn = sign * (e1[0] * e2[1] - e1[1] * e2[0]) / (l1 * l2);
        if turn < MIN_POLYGON_TURN {
            return Err(format!(
                "polygon corner {} is straight or bends the wrong way: list the corners of a convex outline in order, without points along an edge",
                (i + 1) % n
            ));
        }
        for (j, p) in points.iter().enumerate() {
            if j == i || j == (i + 1) % n {
                continue;
            }
            let a = points[i];
            let side = sign * (e1[0] * (p[1] - a[1]) - e1[1] * (p[0] - a[0]));
            if side <= 0. {
                return Err(format!(
                    "polygon is not convex: point {j} is outside edge {i}-{}",
                    (i + 1) % n
                ));
            }
        }
    }
    Ok(())
}
impl Default for Shape {
    fn default() -> Self {
        Self::Box { half: [8., 8.] }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Material {
    pub friction: f32,
    pub restitution: f32,
    pub density: f32,
}
impl Default for Material {
    fn default() -> Self {
        Self {
            friction: 0.6,
            restitution: 0.,
            density: 1.,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CollisionLayers {
    pub membership: u32,
    pub mask: u32,
}
impl Default for CollisionLayers {
    fn default() -> Self {
        Self {
            membership: 1,
            mask: u32::MAX,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Collider2d {
    pub shape: Shape,
    pub offset: [f32; 2],
    pub sensor: bool,
    pub material: Material,
    pub layers: CollisionLayers,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RigidBody2d {
    pub id: String,
    pub kind: BodyKind,
    pub collider: Collider2d,
    pub velocity: [f32; 2],
    pub lock_rotation: bool,
    pub continuous: bool,
}
impl Default for RigidBody2d {
    fn default() -> Self {
        Self {
            id: "body".into(),
            kind: BodyKind::Dynamic,
            collider: Collider2d::default(),
            velocity: [0.; 2],
            lock_rotation: false,
            continuous: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint2d {
    pub id: String,
    pub first: String,
    pub second: String,
    pub anchor_first: [f32; 2],
    pub anchor_second: [f32; 2],
}
pub fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|v| v.is_ascii_alphanumeric() || b"_-.".contains(&v))
}
fn finite(v: [f32; 2]) -> bool {
    v.iter().all(|x| x.is_finite() && x.abs() <= 1_000_000.)
}
/// Whether the solver stands a body at `position` (pixels): finite, and at most 1,000,000 px
/// from the origin on each axis. A body anywhere else is refused ([`body_refused`]). Without
/// the solver too, so checks before Play judge positions as the solver does.
#[must_use]
pub fn position_in_range(position: [f32; 2]) -> bool {
    finite(position)
}
fn dimension(x: f32) -> bool {
    x.is_finite() && (0.01..=8192.).contains(&x)
}
impl RigidBody2d {
    pub fn validate(&self) -> Result<(), String> {
        if !valid_id(&self.id) {
            return Err("invalid dynamic body ID".into());
        }
        if !finite(self.velocity) {
            return Err(format!("invalid shape, offset or velocity for {}", self.id));
        }
        self.collider.validate(&self.id)
    }
}
impl Collider2d {
    /// Check the shape, offset and material; `id` names the body in the message.
    pub fn validate(&self, id: &str) -> Result<(), String> {
        let c = self;
        let m = c.material;
        let shape_ok = match &c.shape {
            Shape::Box { half } => half.iter().copied().all(dimension),
            Shape::Circle { radius } => dimension(*radius),
            Shape::Polygon { points } => {
                check_polygon(points).map_err(|e| format!("invalid shape for {id}: {e}"))?;
                true
            }
        };
        if !shape_ok || !finite(c.offset) {
            return Err(format!("invalid shape, offset or velocity for {id}"));
        }
        if !(0.0..=8.).contains(&m.friction)
            || !(0.0..=1.).contains(&m.restitution)
            || !(0.001..=10_000.).contains(&m.density)
        {
            return Err(format!("invalid physics material on {id}"));
        }
        Ok(())
    }
}

/// Most colliders one compound body may have.
pub const MAX_COMPOUND_PARTS: u32 = 256;
/// The mass range of one compound part, in kilograms.
pub const PART_MASS_KG: std::ops::RangeInclusive<f32> = 0.001..=10_000_000.;

/// One collider of a compound body, with its own mass. The part's material density is
/// ignored: the mass is given, so engine-made bodies (destruction debris) weigh what their
/// pieces weigh whatever their 2D area.
#[derive(Clone, Debug, PartialEq)]
pub struct Part2d {
    pub collider: Collider2d,
    pub mass_kg: f32,
}

/// A body made by the engine at run time from several colliders, such as a chunk of a wall
/// that came loose (dynamic) or settled rubble (fixed). It is never authored, so it has no
/// reflected component.
#[derive(Clone, Debug, PartialEq)]
pub struct CompoundBody2d {
    pub id: String,
    /// Dynamic or fixed; engine-made bodies are never kinematic.
    pub kind: BodyKind,
    pub parts: Vec<Part2d>,
    pub velocity: [f32; 2],
}
impl CompoundBody2d {
    pub fn validate(&self) -> Result<(), String> {
        if !valid_id(&self.id) {
            return Err("invalid compound body ID".into());
        }
        let n = self.parts.len();
        if u32::try_from(n).map_or(true, |n| !(1..=MAX_COMPOUND_PARTS).contains(&n)) {
            return Err(format!(
                "compound body {} needs 1 to {MAX_COMPOUND_PARTS} parts, got {n}",
                self.id
            ));
        }
        if !finite(self.velocity) {
            return Err(format!("invalid velocity for {}", self.id));
        }
        if self.kind == BodyKind::Kinematic {
            return Err(format!(
                "compound body {} must be dynamic or fixed",
                self.id
            ));
        }
        for (i, p) in self.parts.iter().enumerate() {
            p.collider.validate(&format!("{} part {i}", self.id))?;
            if !PART_MASS_KG.contains(&p.mass_kg) {
                return Err(format!(
                    "part {i} of {} must weigh 0.001 kg to 10,000 t, got {}",
                    self.id, p.mass_kg
                ));
            }
        }
        Ok(())
    }
}
impl Joint2d {
    pub fn validate(&self) -> Result<(), String> {
        if ![&self.id, &self.first, &self.second]
            .into_iter()
            .all(|s| valid_id(s))
            || self.first == self.second
            || !finite(self.anchor_first)
            || !finite(self.anchor_second)
        {
            return Err("invalid joint IDs or local anchors".into());
        }
        Ok(())
    }
}

#[cfg(feature = "solver")]
mod simulation;
#[cfg(feature = "solver")]
pub use simulation::{BodyState, DynamicsWorld, Pair2d, RESTORE_ULPS, RayHit2d, Settings};

/// Bodies one world may hold, authored and engine-made together.
pub const MAX_BODIES: u32 = 4096;
/// Hinge joints one world may hold.
pub const MAX_JOINTS: u32 = 4096;
/// Why the solver attaches no hinge past [`MAX_JOINTS`], or one whose ID it already holds.
pub const JOINT_REFUSED: &str = "invalid or duplicate joint";

/// The solver's refusal of body `id` when its world has no room for it ([`MAX_BODIES`]) or
/// already holds a body of that ID. Without the solver too, so checks before Play word it
/// as the solver does.
#[must_use]
pub fn body_refused(id: &str) -> String {
    format!("invalid or duplicate body {id}")
}

/// The solver's report of authored body `id` appearing on more than one entity: it drops every
/// one of them. Without the solver too, so checks before Play word it as the solver does.
#[must_use]
pub fn duplicate_body(id: &str) -> String {
    format!("duplicate body ID {id}")
}

/// The solver's report of authored body `id` on an entity with no transform, which it skips.
/// Without the solver too, so checks before Play word it as the solver does.
#[must_use]
pub fn body_without_transform(id: &str) -> String {
    format!("physics body {id} has no transform")
}

/// The solver's report of hinge joint `id` appearing on more than one entity: it drops every
/// one of them. Without the solver too, so checks before Play word it as the solver does.
#[must_use]
pub fn duplicate_joint(id: &str) -> String {
    format!("duplicate joint {id}")
}

/// Why the solver attaches no hinge whose first body it does not hold.
pub const MISSING_FIRST_ENDPOINT: &str = "missing first joint endpoint";
/// Why the solver attaches no hinge whose second body it does not hold.
pub const MISSING_SECOND_ENDPOINT: &str = "missing second joint endpoint";

/// The solver's report that it did not attach hinge joint `id`, and `why`. Without the solver
/// too, so checks before Play word it as the solver does.
#[must_use]
pub fn joint_refused(id: &str, why: &str) -> String {
    format!("{id}: {why}")
}

/// Pixels per metre in a world with default settings: the world Studio's Play, MCP's
/// `debug_session` and an exported game stand a scene in. Without the solver too, so checks
/// before Play judge with the same scale.
pub const DEFAULT_PIXELS_PER_METRE: f32 = 32.;

#[cfg(feature = "solver")]
mod plugin;
#[cfg(feature = "solver")]
pub use plugin::{DynamicContact, DynamicsIssues, DynamicsPlugin, step_dynamics};
