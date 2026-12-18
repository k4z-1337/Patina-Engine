//! Fixed-step 2D kinematic collision in world pixels. Add [`Physics2dPlugin`] and attach a
//! [`Collider2d`] and [`Character2d`] to a root [`engine_core::Transform`]. Set velocity in
//! `FixedUpdate`. The plugin resolves contacts in `FixedPostUpdate` before presentation.
//! Collider extents are axis-aligned world pixels relative to the pivot, independent of sprite
//! rotation and scale. Put transformed artwork on a child of the physics root.
//!
//! Geometry is quantized to 1/256 px. X sweeps before Y, providing wall sliding and testing
//! the whole trip on each axis. Movers resolve in entity order. This is a kinematic controller:
//! touching characters block each other but do not exchange momentum.

use engine_core::Entity;
use glam::{DVec2, IVec2, Vec2};
use std::{collections::BTreeMap, sync::Arc};

mod step;
pub use step::{
    Character2d, CharacterCarry, Physics2dPlugin, SensorEvent2d, SensorPhase, step_physics2d,
};

const SUBPIXELS: f64 = 256.0;
// Within this range every sum, difference and subpixel face coordinate is exactly representable.
const LIMIT: f64 = (1u64 << 40) as f64;
fn snap(p: DVec2) -> Option<DVec2> {
    (p.is_finite() && p.abs().max_element() <= LIMIT).then(|| (p * SUBPIXELS).round() / SUBPIXELS)
}

/// Half-open box in logical pixels. Touching edges have zero overlapping area.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb2d {
    min: DVec2,
    max: DVec2,
}

impl Aabb2d {
    /// Quantize endpoints. Returns `None` for empty, inverted or unrepresentable boxes.
    pub fn new(min: Vec2, max: Vec2) -> Option<Self> {
        let min = snap(min.as_dvec2())?;
        let max = snap(max.as_dvec2())?;
        min.cmplt(max).all().then_some(Self { min, max })
    }

    /// Upper left in world pixels.
    pub fn min(self) -> DVec2 {
        self.min
    }
    /// Exclusive lower right in world pixels.
    pub fn max(self) -> DVec2 {
        self.max
    }
    /// True for positive-area intersection.
    pub fn overlaps(self, other: Self) -> bool {
        self.min.cmplt(other.max).all() && other.min.cmplt(self.max).all()
    }

    fn moved(self, by: DVec2) -> Self {
        Self {
            min: self.min + by,
            max: self.max + by,
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }
}

/// Solid geometry clips motion. Sensors generate events and permit passage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionKind {
    Solid,
    Sensor,
}

/// ECS collider, with bounds relative to a root entity's transform.
#[derive(Debug, Clone, Copy)]
pub struct Collider2d {
    pub bounds: Aabb2d,
    pub kind: CollisionKind,
}

/// Additional stable solid or sensor rectangles attached to a root entity. Each shape's
/// bounds are relative to the entity pivot, in world pixels, just like a single collider.
#[derive(Debug, Clone, Default)]
pub struct ColliderParts2d(pub Vec<(u16, Collider2d)>);

impl ColliderParts2d {
    /// The smallest box around every solid part, relative to the entity pivot; `None` when no
    /// part is solid.
    #[must_use]
    pub fn solid_bounds(&self) -> Option<Aabb2d> {
        self.0
            .iter()
            .filter(|(_, c)| c.kind == CollisionKind::Solid)
            .map(|(_, c)| c.bounds)
            .reduce(Aabb2d::union)
    }
}

/// Most boxes one static layer holds.
pub const MAX_STATIC_BOXES: u32 = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ColliderId {
    Entity(Entity),
    Part {
        entity: Entity,
        part: u16,
    },
    /// Stable layer ID supplied by the game, and the coordinates supplied to the tile field.
    Tile {
        layer: u32,
        x: i32,
        y: i32,
    },
    /// A cell in world-space terrain owned by an ECS entity (including a streamed area).
    EntityTile {
        entity: Entity,
        x: i32,
        y: i32,
    },
    /// A box in a static layer an engine system publishes (see
    /// [`CollisionWorld2d::set_statics`]), by layer and position in that layer.
    Static {
        layer: u32,
        index: u32,
    },
}

/// Sparse, signed grid with an explicit world origin. Queries visit occupied rows/cells within
/// the swept bounds. Costs do not scale with the distance between disjoint painted islands.
#[derive(Debug, Clone)]
pub struct CollisionTiles {
    origin: DVec2,
    size: f64,
    rows: BTreeMap<i32, BTreeMap<i32, CollisionKind>>,
}

impl CollisionTiles {
    pub fn new(origin: Vec2, cell_size: u32) -> Option<Self> {
        let origin = snap(origin.as_dvec2())?;
        (cell_size > 0).then(|| Self {
            origin,
            size: f64::from(cell_size),
            rows: BTreeMap::new(),
        })
    }

    /// Insert/replace a cell or erase it with `None`. Returns false for positions outside
    /// the exact simulation coordinate range.
    pub fn set(&mut self, pos: IVec2, kind: Option<CollisionKind>) -> bool {
        let min = self.origin + pos.as_dvec2() * self.size;
        if min.abs().max_element() > LIMIT || (min + self.size).abs().max_element() > LIMIT {
            return false;
        }
        if let Some(kind) = kind {
            self.rows.entry(pos.y).or_default().insert(pos.x, kind);
        } else if let Some(row) = self.rows.get_mut(&pos.y) {
            row.remove(&pos.x);
            if row.is_empty() {
                self.rows.remove(&pos.y);
            }
        }
        true
    }

    /// Occupied cells on the source lattice in stable row/column order.
    pub fn occupied_cells(&self) -> impl Iterator<Item = (IVec2, CollisionKind)> + '_ {
        self.rows
            .iter()
            .flat_map(|(&y, row)| row.iter().map(move |(&x, &kind)| (IVec2::new(x, y), kind)))
    }
    fn visit(
        &self,
        area: Aabb2d,
        id: impl Fn(i32, i32) -> ColliderId,
        f: &mut impl FnMut(ColliderId, Collider2d),
    ) {
        // Include faces at either endpoint for contact and ray queries.
        let low = ((area.min - self.origin) / self.size).ceil() - 1.0;
        let high = ((area.max - self.origin) / self.size).floor();
        for (&y, row) in self.rows.range(low.y as i32..=high.y as i32) {
            for (&x, &kind) in row.range(low.x as i32..=high.x as i32) {
                let min = self.origin + IVec2::new(x, y).as_dvec2() * self.size;
                f(
                    id(x, y),
                    Collider2d {
                        kind,
                        bounds: Aabb2d {
                            min,
                            max: min + self.size,
                        },
                    },
                );
            }
        }
    }
}

/// World-space sparse terrain owned by this entity. Entities carrying this component can
/// be added or removed between ticks. The snapshot shares each grid's cells immutably.
#[derive(Debug, Clone)]
pub struct TileCollider2d(pub Arc<CollisionTiles>);

/// Result of a character move. Contacts are ordered X then Y. When equally near, the
/// smallest collider ID wins.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Movement2d {
    pub applied: DVec2,
    pub contacts: [Option<ColliderId>; 2],
}

/// Closest intersection of a segment's closed interval with a collider.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit2d {
    pub collider: ColliderId,
    pub fraction: f64,
    /// Surface normal at entry. Zero when starting inside. Corner entry prefers X.
    pub normal: IVec2,
}

#[derive(Debug, Default)]
pub struct CollisionWorld2d {
    /// Stable layer IDs permit atomic replacement/unload when an area streams in or out.
    pub tiles: BTreeMap<u32, CollisionTiles>,
    entities: BTreeMap<Entity, Collider2d>,
    parts: BTreeMap<(Entity, u16), Collider2d>,
    entity_tiles: BTreeMap<Entity, Arc<CollisionTiles>>,
    /// Static boxes engine systems publish, by layer; kept across steps until replaced.
    statics: BTreeMap<u32, Vec<Collider2d>>,
}

impl ColliderId {
    pub fn owner(self) -> Option<Entity> {
        match self {
            Self::Entity(entity) | Self::EntityTile { entity, .. } | Self::Part { entity, .. } => {
                Some(entity)
            }
            Self::Tile { .. } | Self::Static { .. } => None,
        }
    }
}

impl CollisionWorld2d {
    fn visit(&self, area: Aabb2d, mut f: impl FnMut(ColliderId, Collider2d)) {
        for (&id, &c) in &self.entities {
            if area.min.cmple(c.bounds.max).all() && c.bounds.min.cmple(area.max).all() {
                f(ColliderId::Entity(id), c);
            }
        }
        for (&(entity, part), &c) in &self.parts {
            if area.min.cmple(c.bounds.max).all() && c.bounds.min.cmple(area.max).all() {
                f(ColliderId::Part { entity, part }, c);
            }
        }
        for (&layer, tiles) in &self.tiles {
            tiles.visit(area, |x, y| ColliderId::Tile { layer, x, y }, &mut f);
        }
        for (&entity, tiles) in &self.entity_tiles {
            tiles.visit(area, |x, y| ColliderId::EntityTile { entity, x, y }, &mut f);
        }
        for (&layer, boxes) in &self.statics {
            for (index, &c) in (0u32..).zip(boxes) {
                if area.min.cmple(c.bounds.max).all() && c.bounds.min.cmple(area.max).all() {
                    f(ColliderId::Static { layer, index }, c);
                }
            }
        }
    }

    /// Replace static layer `layer` with `boxes`, in order; an empty list removes it.
    /// Characters, overlaps and raycasts see them from the next query. Engine systems with
    /// world geometry outside the ECS, such as standing destructibles and their rubble,
    /// publish it here. Refuses, changing nothing, more than [`MAX_STATIC_BOXES`] boxes.
    pub fn set_statics(&mut self, layer: u32, boxes: Vec<Collider2d>) -> Result<(), String> {
        if u32::try_from(boxes.len()).is_ok_and(|n| n > MAX_STATIC_BOXES)
            || u32::try_from(boxes.len()).is_err()
        {
            return Err(format!(
                "static layer {layer} has {} boxes; at most {MAX_STATIC_BOXES}",
                boxes.len()
            ));
        }
        if boxes.is_empty() {
            self.statics.remove(&layer);
        } else {
            self.statics.insert(layer, boxes);
        }
        Ok(())
    }

    /// Static layer `layer`'s boxes, in order.
    #[must_use]
    pub fn statics(&self, layer: u32) -> &[Collider2d] {
        self.statics.get(&layer).map_or(&[], Vec::as_slice)
    }

    /// Stable IDs of all colliders with positive-area intersection in the latest snapshot.
    pub fn overlap(&self, area: Aabb2d, kind: Option<CollisionKind>) -> Vec<ColliderId> {
        let mut hits = Vec::new();
        self.visit(area, |id, c| {
            if kind.is_none_or(|k| c.kind == k) && c.bounds.overlaps(area) {
                hits.push(id);
            }
        });
        hits.sort_unstable();
        hits
    }

    /// Sweep a box against solids. If starting embedded, motion toward the closer exit is
    /// permitted. A centered overlap can escape either way.
    pub fn move_and_slide(&self, area: Aabb2d, delta: Vec2, ignore: Option<Entity>) -> Movement2d {
        self.sweep(area, snap(delta.as_dvec2()).unwrap_or_default(), ignore)
    }

    fn sweep(&self, mut area: Aabb2d, delta: DVec2, ignore: Option<Entity>) -> Movement2d {
        let mut result = Movement2d::default();
        for axis in 0..2 {
            let step = delta[axis];
            if step == 0.0 {
                continue;
            }
            let mut motion = DVec2::ZERO;
            motion[axis] = step;
            let cross = 1 - axis;
            self.visit(area.union(area.moved(motion)), |id, c| {
                let b = c.bounds;
                if c.kind != CollisionKind::Solid
                    || ignore.is_some() && id.owner() == ignore
                    || b.min[cross] >= area.max[cross]
                    || area.min[cross] >= b.max[cross]
                {
                    return;
                }
                let ahead = b.min[axis] - area.max[axis];
                let behind = b.max[axis] - area.min[axis];
                let limit = if step > 0.0 && behind > 0.0 && (ahead >= 0.0 || -ahead < behind) {
                    ahead.max(0.0)
                } else if step < 0.0 && ahead < 0.0 && (behind <= 0.0 || behind < -ahead) {
                    behind.min(0.0)
                } else {
                    return;
                };
                if limit.abs() < motion[axis].abs()
                    || (limit == motion[axis] && result.contacts[axis].is_none_or(|old| id < old))
                {
                    motion[axis] = limit;
                    result.contacts[axis] = Some(id);
                }
            });
            area = area.moved(motion);
            result.applied += motion;
        }
        result
    }

    /// Raycast from start to end in world pixels. Zero-length segments query the point.
    /// Touching a face counts. Equal entry times prefer the smallest collider ID.
    pub fn raycast(
        &self,
        start: Vec2,
        end: Vec2,
        kind: Option<CollisionKind>,
        ignore: Option<Entity>,
    ) -> Option<RayHit2d> {
        let start = snap(start.as_dvec2())?;
        let end = snap(end.as_dvec2())?;
        let delta = end - start;
        let mut best: Option<RayHit2d> = None;
        self.visit(
            Aabb2d {
                min: start.min(end),
                max: start.max(end),
            },
            |id, c| {
                if kind.is_some_and(|k| k != c.kind) || ignore.is_some() && id.owner() == ignore {
                    return;
                }
                let (mut enter, mut exit) = (0.0_f64, 1.0_f64);
                let mut normal = IVec2::ZERO;
                for axis in 0..2 {
                    if delta[axis] == 0.0 {
                        if start[axis] < c.bounds.min[axis] || start[axis] > c.bounds.max[axis] {
                            return;
                        }
                        continue;
                    }
                    let a = (c.bounds.min[axis] - start[axis]) / delta[axis];
                    let b = (c.bounds.max[axis] - start[axis]) / delta[axis];
                    let near = a.min(b);
                    if near > enter || (near == enter && normal == IVec2::ZERO) {
                        enter = near;
                        normal = IVec2::ZERO;
                        normal[axis] = if delta[axis] > 0.0 { -1 } else { 1 };
                    }
                    exit = exit.min(a.max(b));
                    if enter > exit {
                        return;
                    }
                }
                if best.is_none_or(|old| {
                    enter < old.fraction || (enter == old.fraction && id < old.collider)
                }) {
                    best = Some(RayHit2d {
                        collider: id,
                        fraction: enter,
                        normal,
                    });
                }
            },
        );
        best
    }
}

#[cfg(test)]
mod tests;
