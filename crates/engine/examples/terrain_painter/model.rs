//! Scene edits, collision and route planning shared by the window and its end-to-end test.
use engine::{
    ecs::physics2d::{Aabb2d, CollisionWorld2d},
    glam::{IVec2, Vec2},
    nav::{
        Cell, NavQuery, Path, Search, SearchStatus,
        agent::{NavAgent, NavSpace},
    },
    prelude::Transform,
    scene_sdk::{SceneDocument, TileLayerDoc, terrain::LiveTerrain},
    terrain::Changes,
};
use std::num::NonZeroU16;

pub(super) const COLS: i32 = 28;
pub(super) const ROWS: i32 = 12;
pub(super) const TILE: i32 = 16;
pub(super) const WALL: u16 = 1;
pub(super) const GRAVEL: u16 = 2;
pub(super) const LAYER: u32 = 1;
pub(super) const PLAYER: Cell = Cell::new(14, 6);
pub(super) const DEPOTS: [Cell; 2] = [Cell::new(2, 5), Cell::new(25, 5)];
pub(super) const TERRAIN: &str = include_str!("../../../../testdata/terrain/yard.json");
pub(super) fn space() -> NavSpace {
    NavSpace::new(Vec2::ZERO, TILE as u16).unwrap()
}

/// ASCII source layout, one newline-terminated row of COLS cells per line.
const MAP: &[u8] = include_bytes!("../../../../testdata/terrain/yard.txt");
pub(super) fn initial_terrain([x, y]: [i32; 2]) -> u16 {
    match MAP[(y * (COLS + 1) + x) as usize] {
        b'#' => WALL,
        b'=' => GRAVEL,
        b'.' => 0,
        _ => unreachable!("yard map legend"),
    }
}

pub(super) struct Yard {
    pub doc: SceneDocument,
    pub live: LiveTerrain,
    pub chunks: usize,
    pub cells: usize,
    pub route: Option<Path>,
    pub search: Option<Search>,
    pub goal: Cell,
    pub agent: NavAgent,
    pub deliveries: u32,
    planned_revision: Option<u64>,
}
impl Yard {
    pub fn new(collision: &mut CollisionWorld2d) -> Self {
        let mut doc = SceneDocument::new_template("Mason's Yard", TILE as u32);
        doc.size_px = Some([(COLS * TILE) as u32, (ROWS * TILE) as u32]);
        doc.layer_mut("Ground").unwrap().tileset_rel_path = Some("yard-atlas.png".into());
        let mut source = TileLayerDoc::new_int_grid("Terrain", 0.);
        source.size_cells = Some([COLS as u32, ROWS as u32]);
        // The opening at column 16 sits on a chunk boundary. A wall there forces a detour.
        for y in 0..ROWS {
            for x in 0..COLS {
                let terrain = initial_terrain([x, y]);
                if terrain != 0 {
                    source
                        .set_tile(IVec2::new(x, y), i32::from(terrain))
                        .expect("a fresh layer's chunks are whole");
                }
            }
        }
        doc.tile_layers.push(source);
        let set: serde_json::Value = serde_json::from_str(TERRAIN).unwrap();
        doc.properties.insert(
            "autotiles".into(),
            serde_json::json!({"Terrain":{"display":"Ground","seed":"42","set":set}}),
        );
        doc.properties.insert(
            "navigation".into(),
            serde_json::json!({
                "min":[0,0],"max":[COLS-1,ROWS-1],
                "layers":[], "traversal":{"costs":{"0":3}}
            }),
        );
        let live = LiveTerrain::new(&mut doc, "Terrain", collision, LAYER)
            .expect("valid yard terrain binding");
        Self {
            doc,
            live,
            chunks: 0,
            cells: 0,
            route: None,
            search: None,
            goal: DEPOTS[1],
            agent: NavAgent::new(48).unwrap(),
            deliveries: 0,
            planned_revision: None,
        }
    }

    pub fn paint(
        &mut self,
        collision: &mut CollisionWorld2d,
        edits: impl IntoIterator<Item = ([i32; 2], u16)>,
    ) -> Changes {
        let changes = self
            .live
            .paint(&mut self.doc, collision, edits)
            .expect("known brush ID");
        if !changes.terrain.is_empty() {
            self.chunks = changes.dirty_chunks(NonZeroU16::new(16).unwrap()).len();
            self.cells = changes.tiles.len();
        }
        changes
    }

    pub fn restart_route(&mut self) {
        self.planned_revision = None;
    }

    pub fn steer(&mut self, transform: &Transform, dt: f32) -> Vec2 {
        let grid = self.live.grid();
        let cell = space().cell(transform.xy()).expect("bounded courier");
        if transform.xy().distance(space().center(self.goal)) < 0.01 {
            self.deliveries += 1;
            self.goal = if self.goal == DEPOTS[1] {
                DEPOTS[0]
            } else {
                DEPOTS[1]
            };
            self.planned_revision = None;
        }
        if self.planned_revision != Some(grid.revision()) {
            self.search = Some(Search::new(
                grid,
                NavQuery {
                    start: cell,
                    goal: self.goal,
                    traversal: self.live.traversal().clone(),
                },
            ));
            self.planned_revision = Some(grid.revision());
            self.agent.stop();
            self.route = None;
        }
        if let Some(search) = &mut self.search {
            match search.advance(grid, 32) {
                SearchStatus::Pending => {}
                SearchStatus::Found(path) => {
                    self.agent.follow(path.clone());
                    self.route = Some(path);
                    self.search = None;
                }
                SearchStatus::NoPath => {
                    self.search = None;
                }
            }
        }
        self.agent
            .desired_velocity(transform.xy(), space(), grid, dt)
    }
}

/// Sample all cells of a drag in logical grid space, including across a sparse frame.
pub(super) fn stroke(a: [i32; 2], b: [i32; 2]) -> Vec<[i32; 2]> {
    let [mut x, mut y] = a;
    let dx = (b[0] - x).abs();
    let dy = -(b[1] - y).abs();
    let mut err = dx + dy;
    let mut points = Vec::new();
    loop {
        points.push([x, y]);
        if [x, y] == b {
            return points;
        }
        let e = 2 * err;
        if e >= dy {
            err += dy;
            x += (b[0] - x).signum();
        }
        if e <= dx {
            err += dx;
            y += (b[1] - y).signum();
        }
    }
}

pub(super) fn safe_brush(p: [i32; 2], id: u16, actors: &[Vec2]) -> bool {
    let [x, y] = p;
    if !(1..COLS - 1).contains(&x) || !(1..ROWS - 1).contains(&y) {
        return false;
    }
    if id != WALL {
        return true;
    }
    let min = IVec2::from_array(p).as_vec2() * TILE as f32;
    let area = Aabb2d::new(min, min + Vec2::splat(TILE as f32)).unwrap();
    actors.iter().all(|at| {
        !area.overlaps(Aabb2d::new(*at - Vec2::splat(3.), *at + Vec2::splat(3.)).unwrap())
    })
}
