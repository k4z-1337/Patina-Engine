use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Serialized as an `[x,y]` pair. Ordering is x, then y.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Cell(pub [i32; 2]);
impl Cell {
    pub const fn new(x: i32, y: i32) -> Self {
        Self([x, y])
    }
    pub(crate) fn offset(self, x: i32, y: i32) -> Option<Self> {
        Some(Self::new(
            self.0[0].checked_add(x)?,
            self.0[1].checked_add(y)?,
        ))
    }
}

/// Inclusive bounds; coordinates outside the map are impassable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bounds {
    pub min: Cell,
    pub max: Cell,
}
impl Bounds {
    pub fn new(min: Cell, max: Cell) -> Option<Self> {
        (min.0[0] <= max.0[0] && min.0[1] <= max.0[1]).then_some(Self { min, max })
    }
    pub fn contains(&self, p: Cell) -> bool {
        (0..2).all(|i| self.min.0[i] <= p.0[i] && p.0[i] <= self.max.0[i])
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Tile {
    pub terrain: u16,
    pub solid: bool,
}

/// Navigation reads collision and terrain through this CPU-only seam.
pub trait NavSource {
    fn tile(&self, cell: Cell) -> Tile;
}

/// Relative destination costs; unlisted terrain costs one. Zero makes a terrain impassable.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CostProfile(pub BTreeMap<u16, u16>);
impl CostProfile {
    pub fn cost(&self, terrain: u16) -> u16 {
        self.0.get(&terrain).copied().unwrap_or(1)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Traversal {
    /// Square clearance, in whole cells around an agent's center.
    pub radius: u8,
    pub diagonal: bool,
    pub costs: CostProfile,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub id: String,
    pub from: Cell,
    pub to: Cell,
    pub cost: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Edge {
    pub to: Cell,
    pub cost: u32,
    pub link: Option<String>,
}

pub(crate) const SIDE: i32 = 16;
const AREA: usize = SIDE as usize * SIDE as usize;
type Chunk = Box<[Tile; AREA]>;

/// Bounded map with sparse 16-cell chunks, dynamic blockers and directed traversal links.
#[derive(Clone, Debug)]
pub struct NavGrid {
    bounds: Bounds,
    clearance: crate::clearance::Clearance,
    default: Tile,
    chunks: BTreeMap<Cell, Chunk>,
    blockers: BTreeSet<Cell>,
    links: BTreeMap<String, Link>,
    outgoing: BTreeMap<Cell, BTreeSet<String>>,
    incoming: BTreeMap<Cell, BTreeSet<String>>,
    revision: u64,
}

impl NavGrid {
    pub fn new(bounds: Bounds, default: Tile) -> Self {
        Self {
            bounds,
            clearance: Default::default(),
            default,
            chunks: Default::default(),
            blockers: Default::default(),
            links: Default::default(),
            outgoing: Default::default(),
            incoming: Default::default(),
            revision: 0,
        }
    }
    pub fn bounds(&self) -> Bounds {
        self.bounds
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn link(&self, id: &str) -> Option<&Link> {
        self.links.get(id)
    }
    pub fn links(&self) -> impl Iterator<Item = &Link> {
        self.links.values()
    }
    pub(crate) fn has_links(&self) -> bool {
        !self.links.is_empty()
    }

    pub fn tile(&self, p: Cell) -> Option<Tile> {
        if !self.bounds.contains(p) {
            return None;
        }
        let (chunk, index) = locate(p);
        Some(self.chunks.get(&chunk).map_or(self.default, |c| c[index]))
    }
    pub fn set_tile(&mut self, p: Cell, tile: Tile) -> bool {
        let Some(previous) = self.tile(p) else {
            return false;
        };
        if tile == previous {
            return false;
        }
        let (chunk, i) = locate(p);
        let items = self
            .chunks
            .entry(chunk)
            .or_insert_with(|| Box::new([self.default; AREA]));
        items[i] = tile;
        self.clearance.invalidate(chunk);
        self.changed();
        true
    }
    /// Rebuild just one affected chunk after a collision layer edit, including negative cells.
    pub fn rebuild_chunk(&mut self, chunk: Cell, source: &impl NavSource) -> bool {
        let Some(x) = chunk.0[0].checked_mul(SIDE) else {
            return false;
        };
        let Some(y) = chunk.0[1].checked_mul(SIDE) else {
            return false;
        };
        let mut next = [self.default; AREA];
        for dy in 0..SIDE {
            for dx in 0..SIDE {
                let p = Cell::new(x + dx, y + dy);
                if self.bounds.contains(p) {
                    next[(dy * SIDE + dx) as usize] = source.tile(p);
                }
            }
        }
        let previous = self.chunks.get(&chunk);
        if previous.map_or_else(
            || next.iter().all(|t| *t == self.default),
            |items| **items == next,
        ) {
            return false;
        }
        if next.iter().all(|t| *t == self.default) {
            self.chunks.remove(&chunk);
        } else {
            self.chunks.insert(chunk, Box::new(next));
        }
        self.clearance.invalidate(chunk);
        self.changed();
        true
    }
    pub fn set_blocked(&mut self, p: Cell, blocked: bool) -> bool {
        if !self.bounds.contains(p) {
            return false;
        }
        let changed = if blocked {
            self.blockers.insert(p)
        } else {
            self.blockers.remove(&p)
        };
        if changed {
            self.clearance.invalidate(locate(p).0);
            self.changed();
        }
        changed
    }
    pub fn set_link(&mut self, link: Link) -> Result<(), &'static str> {
        if link.id.trim().is_empty()
            || link.cost == 0
            || link.from == link.to
            || !self.bounds.contains(link.from)
            || !self.bounds.contains(link.to)
        {
            return Err("link needs a name, positive cost and two distinct cells inside the map");
        }
        if self.links.get(&link.id) == Some(&link) {
            return Ok(());
        }
        if let Some(old) = self.links.remove(&link.id) {
            self.unindex(&old);
        }
        self.outgoing
            .entry(link.from)
            .or_default()
            .insert(link.id.clone());
        self.incoming
            .entry(link.to)
            .or_default()
            .insert(link.id.clone());
        self.links.insert(link.id.clone(), link);
        self.changed();
        Ok(())
    }
    pub fn remove_link(&mut self, id: &str) -> bool {
        let Some(old) = self.links.remove(id) else {
            return false;
        };
        self.unindex(&old);
        self.changed();
        true
    }
    fn unindex(&mut self, link: &Link) {
        for (map, pos) in [
            (&mut self.incoming, link.to),
            (&mut self.outgoing, link.from),
        ] {
            if let Some(ids) = map.get_mut(&pos) {
                ids.remove(&link.id);
                if ids.is_empty() {
                    map.remove(&pos);
                }
            }
        }
    }
    fn changed(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn blocked(&self, cell: Cell) -> bool {
        self.blockers.contains(&cell)
    }
    pub fn passable(&self, cell: Cell, profile: &Traversal) -> bool {
        if profile.radius == 0 {
            return self
                .tile(cell)
                .is_some_and(|t| !t.solid && profile.costs.cost(t.terrain) != 0)
                && !self.blocked(cell);
        }
        self.clearance.contains(self, cell, profile)
    }
    /// Successors are emitted in stable order. Returning links retain their authored identifiers.
    pub fn edges(&self, cell: Cell, profile: &Traversal, visit: impl FnMut(Edge)) {
        self.visit_edges(cell, profile, false, visit);
    }
    /// Predecessors with the original forward edge cost. Used for shared goal fields.
    pub fn predecessors(&self, cell: Cell, profile: &Traversal, visit: impl FnMut(Edge)) {
        self.visit_edges(cell, profile, true, visit);
    }
    fn visit_edges(
        &self,
        cell: Cell,
        profile: &Traversal,
        reverse: bool,
        mut visit: impl FnMut(Edge),
    ) {
        if !self.passable(cell, profile) {
            return;
        }
        for (dx, dy) in [
            (0, -1),
            (-1, 0),
            (1, 0),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ] {
            let diagonal = dx != 0 && dy != 0;
            if diagonal && !profile.diagonal {
                continue;
            }
            let Some(to) = cell.offset(dx, dy) else {
                continue;
            };
            if !self.passable(to, profile) {
                continue;
            }
            if diagonal
                && (!self.passable(Cell::new(to.0[0], cell.0[1]), profile)
                    || !self.passable(Cell::new(cell.0[0], to.0[1]), profile))
            {
                continue;
            }
            let dest = if reverse { cell } else { to };
            let weight = self
                .tile(dest)
                .map_or(0, |t| u32::from(profile.costs.cost(t.terrain)));
            visit(Edge {
                to,
                cost: weight * if diagonal { 14 } else { 10 },
                link: None,
            });
        }
        let map = if reverse {
            &self.incoming
        } else {
            &self.outgoing
        };
        for id in map.get(&cell).into_iter().flatten() {
            let link = &self.links[id];
            let to = if reverse { link.from } else { link.to };
            if self.passable(to, profile) {
                visit(Edge {
                    to,
                    cost: link.cost,
                    link: Some(id.clone()),
                });
            }
        }
    }
}

pub(crate) fn locate(p: Cell) -> (Cell, usize) {
    let [x, y] = p.0;
    (
        Cell::new(x.div_euclid(SIDE), y.div_euclid(SIDE)),
        (y.rem_euclid(SIDE) * SIDE + x.rem_euclid(SIDE)) as usize,
    )
}
