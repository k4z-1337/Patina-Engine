//! The 3D view on the gated boundary: a tower stands, comes loose when cut, falls and settles
//! as rubble; an island too big for one body falls as several; the cap queues sections in
//! order; and the same run gives the same digest on every target.
use engine_destruction::{
    CookSpec, Hit, JournalEvent, MaterialPreset, PieceId, Recipe, Structure, StructureDef,
    StructureId, graph::StructureSet, journal::DamageKind, model::PieceShape, preset::Budgets,
};
use engine_destruction_3d::{PieceState, StructureView3d};
use engine_physics_rapier3d::{Bodies3d, MAX_PARTS, Part3, Piece3, Pose3, Settings3, Shape3};

const ROOMY: Budgets = Budgets {
    active_bodies: Some(512),
    analysis_units_per_tick: 4096,
};

fn world() -> Bodies3d {
    let mut bodies = Bodies3d::new(Settings3::default()).unwrap();
    let ground = Piece3 {
        id: "ground".into(),
        parts: vec![Part3 {
            shape: Shape3::Box {
                half: [50.0, 0.5, 50.0],
            },
            offset: [0.0; 3],
            mass_kg: 1.0,
        }],
        fixed: true,
        friction: 0.8,
    };
    bodies
        .spawn(&ground, Pose3::at([0.0, -0.5, 0.0]), [0.0; 3])
        .unwrap();
    bodies
}

fn grid(size_m: [f64; 3], cells: [u32; 3]) -> StructureDef {
    CookSpec {
        recipe: Recipe::Grid { size_m, cells },
        material: MaterialPreset::Concrete,
        origin: [0.0; 3],
    }
    .cook(StructureId(3))
    .unwrap()
}

struct Game {
    set: StructureSet,
    bodies: Bodies3d,
    view: StructureView3d,
    journal: Vec<JournalEvent>,
    tick: u64,
}

impl Game {
    fn new(def: &StructureDef, origin: [f64; 3], budgets: Budgets) -> Self {
        let mut bodies = world();
        let view = StructureView3d::build(&mut bodies, def, origin, budgets).unwrap();
        let mut set = StructureSet::default();
        set.insert(Structure::new(def).unwrap());
        Self {
            set,
            bodies,
            view,
            journal: Vec::new(),
            tick: 0,
        }
    }

    fn hit(&mut self, piece: u32, amount: f32, at: [f32; 3]) {
        let hit = Hit {
            piece: PieceId(piece),
            kind: DamageKind::Explosive,
            amount,
            position: at,
            direction: [1.0, 0.0, 0.0],
            source: 1,
        };
        let id = self.view.id();
        self.journal
            .extend(self.set.damage(id, self.tick, &hit).unwrap());
    }

    fn run(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.tick += 1;
            self.set.tick(4096);
            let events = self.set.settle(self.tick);
            self.view.apply(&mut self.bodies, &events).unwrap();
            self.journal.extend(events);
            self.bodies.step();
            self.view.tick(&mut self.bodies).unwrap();
        }
    }

    fn states(&self) -> Vec<PieceState> {
        self.view
            .chunks(&self.bodies)
            .iter()
            .map(|c| c.state)
            .collect()
    }
}

#[test]
fn a_tower_stands_until_its_base_is_blown_then_falls_and_settles_as_rubble() {
    // A 1 m square concrete column, 6 m tall in twelve 0.5 m segments, at x = 2, anchored to
    // a mount 1 m above the ground.
    let def = grid([1.0, 6.0, 1.0], [1, 12, 1]);
    let mut g = Game::new(&def, [2.0, 1.0, 0.0], ROOMY);
    g.run(120);
    assert!(g.journal.is_empty(), "{:?}", g.journal);
    let before = g.view.chunks(&g.bodies);
    assert_eq!(before.len(), 12);
    // Every standing piece is where it was cooked, offset by the origin.
    for (c, p) in before
        .iter()
        .zip(def.pieces.iter().filter(|p| p.shape.is_some()))
    {
        assert_eq!(c.state, PieceState::Intact);
        assert!((f64::from(c.position[1]) - 1.0 - p.centre_of_mass[1]).abs() < 1e-5);
        assert!((f64::from(c.position[0]) - 2.0 - p.centre_of_mass[0]).abs() < 1e-5);
    }
    let top_before = before.last().unwrap().position[1];
    // A charge at the foot cuts it from its mount (hits are in structure space).
    let low = before[0].key.piece.0;
    g.hit(low, 2.0e6, [0.0, 0.25, 0.0]);
    g.run(1);
    assert!(g.view.active() >= 1, "{:?}", g.journal);
    g.run(900);
    assert_eq!(g.view.active(), 0, "everything settled");
    assert!(g.view.rubble() >= 1);
    let after = g.view.chunks(&g.bodies);
    let top = after.iter().max_by_key(|c| c.key.piece).unwrap();
    assert_eq!(top.state, PieceState::Rubble);
    assert!(
        top.position[1] < top_before - 0.5,
        "the top came down: {top:?}"
    );
    for c in &after {
        assert!(
            c.position[1] > 0.0,
            "nothing sinks through the ground: {c:?}"
        );
    }
    assert_eq!(fold(&g), TOWER_PIN, "{:#018x}", fold(&g));
}

/// FNV-1a over the solver digest and every chunk's key, state and pose bits.
fn fold(g: &Game) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h = (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    eat(&g.bodies.digest().to_le_bytes());
    for c in g.view.chunks(&g.bodies) {
        eat(&c.key.piece.0.to_le_bytes());
        eat(&[c.state as u8]);
        for v in c.position.iter().chain(&c.rotation) {
            eat(&v.to_bits().to_le_bytes());
        }
    }
    h
}

const TOWER_PIN: u64 = 0x514f_8a40_5942_80ab;
const BLOCK_PIN: u64 = 0x47c6_4fb8_c7b6_b159;

#[test]
fn an_island_too_big_for_one_body_falls_as_touching_sections_within_the_cap() {
    // A 5 x 5 x 5 block of 125 pieces, lifted 2 m, comes loose all at once.
    let def = grid([2.5, 2.5, 2.5], [5, 5, 5]);
    let one = Budgets {
        active_bodies: Some(1),
        analysis_units_per_tick: 4096,
    };
    let mut g = Game::new(&def, [0.0, 2.0, 0.0], one);
    let island: Vec<PieceId> = g
        .view
        .chunks(&g.bodies)
        .iter()
        .map(|c| c.key.piece)
        .collect();
    assert_eq!(island.len(), 125);
    let detached = JournalEvent::Detached {
        tick: 1,
        structure: StructureId(3),
        island: island.clone(),
    };
    g.view
        .apply(&mut g.bodies, std::slice::from_ref(&detached))
        .unwrap();
    // Cut into sections of at most MAX_PARTS; one falls, the rest wait with fixed bodies.
    let sections = 125_u32.div_ceil(MAX_PARTS);
    assert_eq!(g.view.active(), 1);
    assert!(g.view.waiting() >= sections - 1, "{}", g.view.waiting());
    let waiting = g
        .states()
        .iter()
        .filter(|s| **s == PieceState::Waiting)
        .count();
    assert!(waiting > 0 && waiting < 125);
    // Applying the same island again is refused.
    let err = g.view.apply(&mut g.bodies, &[detached]).unwrap_err();
    assert_eq!(err.code, "destruction.piece_not_intact");
    let mut order = Vec::new();
    for _ in 0..3000 {
        g.bodies.step();
        g.view.tick(&mut g.bodies).unwrap();
        assert!(g.view.active() <= 1, "the cap holds");
        for c in g.view.chunks(&g.bodies) {
            if c.state == PieceState::Falling && !order.contains(&c.body) {
                order.push(c.body.clone());
            }
        }
        if g.view.active() == 0 && g.view.waiting() == 0 {
            break;
        }
    }
    assert_eq!((g.view.active(), g.view.waiting()), (0, 0));
    assert!(g.states().iter().all(|s| *s == PieceState::Rubble));
    assert!(order.len() >= 2, "{order:?}");
    // Every piece is accounted for exactly once.
    let mut pieces: Vec<PieceId> = g
        .view
        .chunks(&g.bodies)
        .iter()
        .map(|c| c.key.piece)
        .collect();
    pieces.dedup();
    assert_eq!(pieces, island);
    assert_eq!(fold(&g), BLOCK_PIN, "{:#018x}", fold(&g));
}

#[test]
fn a_cap_of_zero_removes_loose_pieces_and_bad_structures_are_refused() {
    let def = grid([1.0, 2.0, 1.0], [1, 4, 1]);
    let none = Budgets {
        active_bodies: Some(0),
        analysis_units_per_tick: 4096,
    };
    let mut g = Game::new(&def, [0.0; 3], none);
    let all: Vec<PieceId> = g
        .view
        .chunks(&g.bodies)
        .iter()
        .map(|c| c.key.piece)
        .collect();
    g.view
        .apply(
            &mut g.bodies,
            &[JournalEvent::Detached {
                tick: 1,
                structure: StructureId(3),
                island: all.clone(),
            }],
        )
        .unwrap();
    assert!(g.view.chunks(&g.bodies).is_empty());
    assert_eq!(g.view.state(all[0]), Some(PieceState::Gone));
    assert_eq!(g.bodies.ids().collect::<Vec<_>>(), ["ground"]);
    // Another structure's events are ignored.
    let mut g = Game::new(&def, [0.0; 3], ROOMY);
    g.view
        .apply(
            &mut g.bodies,
            &[JournalEvent::Detached {
                tick: 1,
                structure: StructureId(4),
                island: all.clone(),
            }],
        )
        .unwrap();
    assert_eq!(g.view.active(), 0);

    // Refusals spawn nothing.
    let mut bodies = world();
    let far = StructureView3d::build(&mut bodies, &def, [2.0e5, 0.0, 0.0], ROOMY);
    assert_eq!(far.err().unwrap().code, "destruction.out_of_range_3d");
    let mut shapeless = def.clone();
    for p in &mut shapeless.pieces {
        if p.shape.is_some() {
            p.shape = None;
            break;
        }
    }
    let err = StructureView3d::build(&mut bodies, &shapeless, [0.0; 3], ROOMY);
    assert_eq!(err.err().unwrap().code, "destruction.shapeless_piece");
    assert_eq!(bodies.ids().collect::<Vec<_>>(), ["ground"]);
    // A shape is a box; nothing else is accepted silently.
    assert!(matches!(
        def.pieces.iter().find_map(|p| p.shape.clone()),
        Some(PieceShape::Box { .. })
    ));
}

/// A 3D view stands any gravity: a column turned z-down, which the 2D side view refuses
/// (`destruction.not_side_view`), stands here, one fixed body per structural piece.
#[test]
fn a_structure_cooked_with_any_gravity_stands_in_a_3d_view() {
    let mut def = grid([0.3, 3.0, 0.3], [1, 3, 1]);
    def.gravity = [0.0, 0.0, -9.81];
    assert!(def.check().is_empty());
    let mut bodies = world();
    let view = StructureView3d::build(&mut bodies, &def, [0.0; 3], ROOMY);
    assert!(view.is_ok(), "{:?}", view.err());
    let structural = def
        .pieces
        .iter()
        .filter(|p| p.role == engine_destruction::Role::Structural)
        .count();
    assert_eq!(
        bodies.ids().count(),
        structural + 1,
        "the ground and each piece"
    );
}
