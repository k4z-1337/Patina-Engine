//! The Towpath scene shared by the graphical example and its headless regression bot.
use engine_core::{Transform, World};
use engine_ecs::{
    Entity,
    physics2d::{Aabb2d, Collider2d, CollisionKind, CollisionTiles, TileCollider2d},
};
use engine_nav::{
    Cell, NavGrid,
    agent::{NavAgent, NavSpace},
};
use engine_scene::SceneDocument;
use glam::{IVec2, Vec2};
use std::sync::Arc;

pub const TILE: i32 = 16;
pub const HEADER: i32 = 28;
pub const CELLS: [i32; 2] = [24, 13];
pub const GATE: Cell = Cell::new(15, 3);
pub const START: Cell = Cell::new(2, 10);
pub const GOAL: Cell = Cell::new(21, 3);
const MAP: &str = include_str!("../../../../testdata/navigation/town.txt");
pub const BUDGET: u32 = 32;

pub struct Layout {
    pub rows: Vec<&'static [u8]>,
}
impl Layout {
    pub fn new() -> Self {
        let rows: Vec<_> = MAP.lines().map(str::as_bytes).collect();
        assert_eq!(rows.len(), 13);
        assert!(rows.iter().all(|r| r.len() == 24));
        Self { rows }
    }
    pub fn tile(&self, c: Cell) -> u8 {
        self.rows[usize::try_from(c.0[1]).unwrap()][usize::try_from(c.0[0]).unwrap()]
    }
    pub fn scene(&self) -> SceneDocument {
        let mut doc = SceneDocument::new_template("Towpath crossing", 16);
        for y in 0..CELLS[1] {
            for x in 0..CELLS[0] {
                let tile = self.tile(Cell::new(x, y));
                let cell = IVec2::new(x, y);
                let terrain = match tile {
                    b'=' | b'L' | b'S' | b'E' | b'D' => 1,
                    b'm' => 3,
                    _ => 2,
                };
                doc.layer_mut("Ground")
                    .unwrap()
                    .set_tile(cell, terrain)
                    .expect("a fresh layer's chunks are whole");
                if matches!(tile, b'#' | b'H') {
                    doc.layer_mut("Collision")
                        .unwrap()
                        .set_tile(cell, 1)
                        .expect("a fresh layer's chunks are whole");
                }
            }
        }
        doc.properties.insert("navigation".into(),serde_json::json!({
            "min":[0,0],"max":[23,12],
            "layers":[{"name":"Collision","solid":[1]},{"name":"Ground","terrain":{"1":1,"2":2,"3":3}}],
            "links":[{"id":"ladder.up","from":[6,9],"to":[6,3],"cost":50},
                     {"id":"ladder.down","from":[6,3],"to":[6,9],"cost":50}],
            "traversal":{"costs":{"1":1,"2":3,"3":8}}
        }));
        doc
    }
}

pub fn space() -> NavSpace {
    NavSpace::new(Vec2::new(0., HEADER as f32), TILE as u16).unwrap()
}
pub fn solid(min: Vec2, max: Vec2) -> Collider2d {
    Collider2d {
        bounds: Aabb2d::new(min, max).unwrap(),
        kind: CollisionKind::Solid,
    }
}
pub fn at(cell: Cell) -> Transform {
    let p = space().center(cell);
    Transform::from_xy(p.x, p.y)
}

pub fn spawn_walls(world: &mut World, layout: &Layout) {
    let mut field = CollisionTiles::new(Vec2::new(0., HEADER as f32), TILE as u32).unwrap();
    for y in 0..CELLS[1] {
        for x in 0..CELLS[0] {
            // H is the climbable shaft. It blocks ordinary search and permits the authored link.
            if layout.tile(Cell::new(x, y)) == b'#' {
                field.set(IVec2::new(x, y), Some(CollisionKind::Solid));
            }
        }
    }
    world.spawn((TileCollider2d(Arc::new(field)),));
}
pub fn set_gate(world: &mut World, grid: &mut NavGrid, door: Entity, closed: bool) {
    if closed {
        world
            .insert_one(door, solid(Vec2::splat(-8.), Vec2::splat(8.)))
            .unwrap();
    } else if world.get::<&Collider2d>(door).is_ok() {
        world.remove_one::<Collider2d>(door).unwrap();
    }
    grid.set_blocked(GATE, closed);
}

pub fn authorize_ladder(agent: &mut NavAgent) -> bool {
    let Some((id, _)) = agent.pending_link() else {
        return false;
    };
    match id {
        "ladder.up" => agent.authorize_link("ladder.up"),
        "ladder.down" => agent.authorize_link("ladder.down"),
        _ => false,
    }
}
