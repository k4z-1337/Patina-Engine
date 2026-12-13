//! 2D A: a two-storey dollhouse stands on fixed pieces. A sledgehammer through one support
//! makes it fail joint by joint, and the sections that come loose fall as compound bodies
//! and settle into rubble, within the preset's cap.
use engine_destruction::{
    BondDef, BondId, Budgets, CookSpec, Hit, JournalEvent, MaterialPreset, PieceDef, PieceId,
    PieceShape, Preset, Recipe, Role, Structure, StructureDef, StructureId, StructureSet,
    journal::{DamageKind, encode_journal},
};
use engine_destruction_2d::art::stress_tint;
use engine_destruction_2d::{PieceState, SideView2d};
use engine_physics_rapier2d::{BodyKind, Collider2d, DynamicsWorld, RigidBody2d, Settings, Shape};

const ORIGIN: [f32; 2] = [400.0, 300.0];

/// Columns of four 0.5 m segments at x = +-2.2 m on each storey, under 5 m slabs of five
/// 1 m pieces. Concrete, metres, y up.
fn dollhouse() -> StructureDef {
    let concrete = MaterialPreset::Concrete.material();
    let density = concrete.density_kg_m3;
    let mut pieces = vec![PieceDef {
        id: PieceId(0),
        role: Role::Anchor,
        material: 0,
        mass_kg: 0.0,
        centre_of_mass: [0.0, -0.5, 0.0],
        shape: None,
    }];
    let mut bonds = Vec::new();
    let add = |pieces: &mut Vec<PieceDef>, centre: [f64; 3], half_m: [f64; 3]| {
        let id = u32::try_from(pieces.len()).unwrap();
        pieces.push(PieceDef {
            id: PieceId(id),
            role: Role::Structural,
            material: 0,
            mass_kg: density * 8.0 * half_m[0] * half_m[1] * half_m[2],
            centre_of_mass: centre,
            shape: Some(PieceShape::Box { half_m }),
        });
        id
    };
    let mut bond = |a: u32, b: u32, contact: [f64; 3], normal: [f64; 3], area_m2: f64| {
        let id = u32::try_from(bonds.len() + 1).unwrap();
        bonds.push(BondDef {
            id: BondId(id),
            a: PieceId(a),
            b: PieceId(b),
            contact,
            normal,
            area_m2,
            material: 0,
        });
    };
    let down = [0.0, -1.0, 0.0];
    let mut below = [0u32, 0u32];
    let mut base = 0.0;
    for _storey in 0..2 {
        for (side, x) in [-2.2f64, 2.2].into_iter().enumerate() {
            for k in 0..4u32 {
                let y = base + 0.25 + 0.5 * f64::from(k);
                let id = add(&mut pieces, [x, y, 0.0], [0.15, 0.25, 0.15]);
                bond(id, below[side], [x, y - 0.25, 0.0], down, 0.09);
                below[side] = id;
            }
        }
        let y = base + 2.1;
        let slab: Vec<u32> = (0..5)
            .map(|i| add(&mut pieces, [-2.0 + f64::from(i), y, 0.0], [0.5, 0.1, 0.15]))
            .collect();
        for w in slab.windows(2) {
            let x = -2.0 + f64::from(w[0] - slab[0]) + 0.5;
            bond(w[1], w[0], [x, y, 0.0], [-1.0, 0.0, 0.0], 0.06);
        }
        for (side, x) in [-2.2f64, 2.2].into_iter().enumerate() {
            let end = if side == 0 { slab[0] } else { slab[4] };
            bond(end, below[side], [x, y - 0.1, 0.0], down, 0.09);
            below[side] = end;
        }
        base += 2.2;
    }
    StructureDef {
        id: StructureId(42),
        gravity: [0.0, -9.81, 0.0],
        materials: vec![concrete],
        pieces,
        bonds,
    }
}

fn world() -> DynamicsWorld {
    let mut w = DynamicsWorld::new(Settings::default()).unwrap();
    let ground = RigidBody2d {
        id: "ground".into(),
        kind: BodyKind::Fixed,
        collider: Collider2d {
            shape: Shape::Box {
                half: [800.0, 16.0],
            },
            ..Collider2d::default()
        },
        ..RigidBody2d::default()
    };
    w.spawn(&ground, [ORIGIN[0], ORIGIN[1] + 16.0], 0.0)
        .unwrap();
    w
}

/// An art frame exactly covering every piece of `def`: its size and the pixel at the origin.
fn art_frame(view: &SideView2d, def: &StructureDef) -> ([u32; 2], [f32; 2]) {
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for (c, h) in def.pieces.iter().filter_map(|p| view.piece_frame_px(p.id)) {
        for a in 0..2 {
            lo[a] = lo[a].min(c[a] - h[a]);
            hi[a] = hi[a].max(c[a] + h[a]);
        }
    }
    let side = |a: usize| u32::try_from((hi[a] - lo[a]).ceil() as i64).unwrap();
    ([side(0), side(1)], [-lo[0], -lo[1]])
}

/// A fixed-tick game loop: analyse within budget, settle, hand loose islands to the solver.
struct Game {
    set: StructureSet,
    world: DynamicsWorld,
    view: SideView2d,
    journal: Vec<JournalEvent>,
    tick: u64,
    units: u32,
}
impl Game {
    fn new(def: &StructureDef, budgets: Budgets) -> Self {
        let mut world = world();
        let view = SideView2d::build(&mut world, def, ORIGIN, budgets).unwrap();
        let mut set = StructureSet::default();
        set.insert(Structure::new(def).unwrap());
        Self {
            set,
            world,
            view,
            journal: Vec::new(),
            tick: 0,
            units: budgets.analysis_units_per_tick,
        }
    }
    fn hit(&mut self, kind: DamageKind, amount: f32, at_m: [f32; 2]) {
        let hit = Hit {
            piece: PieceId(1),
            kind,
            amount,
            position: [at_m[0], at_m[1], 0.0],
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
            self.set.tick(self.units);
            let events = self.set.settle(self.tick);
            self.view.apply(&mut self.world, &events).unwrap();
            self.journal.extend(events);
            self.world.step();
            for (id, hit) in engine_destruction_2d::debris_hits(&[&self.view], &self.world) {
                self.journal
                    .extend(self.set.damage(id, self.tick, &hit).unwrap());
            }
            self.view.tick(&mut self.world).unwrap();
        }
    }
    /// Bonds broken by overload, not by a hit, in journal order.
    fn broken_by_load(&self) -> Vec<(u64, u32)> {
        let hits: Vec<u64> = self
            .journal
            .iter()
            .filter_map(|e| match e {
                JournalEvent::Damage { tick, .. } => Some(*tick),
                _ => None,
            })
            .collect();
        self.journal
            .iter()
            .filter_map(|e| match e {
                JournalEvent::BondBroken { tick, bond, .. } if !hits.contains(tick) => {
                    Some((*tick, bond.0))
                }
                _ => None,
            })
            .collect()
    }
}

#[test]
fn the_dollhouse_stands_until_a_support_is_cut_then_fails_and_settles_into_rubble() {
    let def = dollhouse();
    assert!(def.validate().is_empty(), "{:#?}", def.validate());
    let structural = Preset::Structural.budgets_2d(false);
    let mut g = Game::new(&def, structural);
    // Standing: nothing breaks, nothing falls, everything is a fixed piece.
    g.run(120);
    assert!(g.journal.is_empty(), "{:?}", g.journal);
    assert_eq!((g.view.active(), g.view.rubble()), (0, 0));
    assert!(g.world.state("destruct-42-p1").is_some());

    // One sledgehammer blow through the left ground-floor column, at its middle joint.
    g.hit(DamageKind::Melee, 400.0, [-2.2, 1.0]);
    assert_eq!(
        g.journal
            .iter()
            .filter(|e| matches!(e, JournalEvent::BondBroken { .. }))
            .count(),
        1,
        "one joint in reach: {:?}",
        g.journal
    );
    // The cut leaves the floor and roof cantilevered off the right column. For a while the
    // floor's joint only sags: it creeps toward failure while everything still stands.
    g.run(40);
    assert!(g.broken_by_load().is_empty(), "{:?}", g.journal);
    let strain = g.set.get(g.view.id()).unwrap().strain(BondId(12)).unwrap();
    assert!(strain > 0.0 && strain < 1.0, "sagging: {strain}");
    assert_eq!(g.view.state(PieceId(10)), Some(PieceState::Intact));
    // Studio and MCP draw it: the pieces at the creeping joint are tinted toward red and
    // lowered, by the same cues; the far column is calm and stays put.
    let structure = g.set.get(g.view.id()).unwrap();
    let mut bodies = g.view.bodies(&g.world);
    g.view
        .cue(&mut bodies, structure, g.set.analysis(g.view.id()));
    let cue = |p: u32| {
        bodies
            .iter()
            .find(|b| b.piece == Some(PieceId(p)))
            .unwrap()
            .clone()
    };
    let (joint, calm) = (cue(12), cue(5));
    assert!(joint.stress > 1.0 && joint.sag_px > 0.0, "{joint:?}");
    assert_ne!(joint.colour(), PieceState::Intact.debug_colour());
    assert!(calm.stress < 0.5 && calm.sag_px == 0.0, "{calm:?}");
    assert_eq!(calm.colour(), PieceState::Intact.debug_colour());
    let before = g.world.state("destruct-42-p12").unwrap().position;
    assert_eq!(joint.position, before, "sag is drawn, never simulated");
    // Drawn from art, the same cues hold: the creeping joint's crop is lowered by its sag and
    // tinted red, and the calm column's crop sits on its own part of the art, untinted.
    let (size, pivot) = art_frame(&g.view, &def);
    let quads = g.view.art_quads(&bodies, size, pivot);
    let boxes: usize = bodies.iter().map(|b| b.boxes.len()).sum();
    assert_eq!(quads.len(), boxes, "every intact piece is drawn");
    let quad = |p: u32| quads.iter().find(|q| q.piece == PieceId(p)).unwrap();
    // Where the crop's own art pixels belong when the art is drawn whole at the origin.
    let home = |p: u32| {
        let q = quad(p);
        let at = |a: usize| ORIGIN[a] + q.src[a] as f32 + q.src[a + 2] as f32 / 2.0 - pivot[a];
        [at(0), at(1)]
    };
    let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3;
    assert!(
        near(quad(5).centre, home(5)),
        "{:?} vs {:?}",
        quad(5),
        home(5)
    );
    assert_eq!(quad(5).tint, [255; 4]);
    let lowered = quad(12).centre[1] - home(12)[1];
    assert!(
        (lowered - joint.sag_px).abs() < 1e-3,
        "{lowered} vs {}",
        joint.sag_px
    );
    assert_eq!(quad(12).tint, stress_tint(joint.stress));
    assert!(quad(12).tint[1] < 255, "{:?}", quad(12).tint);
    g.run(1760);
    // Then it gives way, and one joint at a time, the floor's first and then the roof's,
    // and the left side comes loose.
    assert_eq!(
        g.broken_by_load(),
        [(209, 12), (255, 26)],
        "{:?}",
        g.journal
    );
    assert!(209 - 120 > u64::from(engine_destruction::SAG_TICKS) / 4);
    let detached: Vec<&Vec<PieceId>> = g
        .journal
        .iter()
        .filter_map(|e| match e {
            JournalEvent::Detached { island, .. } => Some(island),
            _ => None,
        })
        .collect();
    assert!(!detached.is_empty(), "sections came loose");
    // Everything that came loose has settled; nothing is still falling or waiting.
    assert_eq!((g.view.active(), g.view.waiting()), (0, 0));
    assert_eq!(
        g.view.rubble(),
        u32::try_from(detached.len()).unwrap(),
        "each section settled as one rubble body"
    );
    // The right ground-floor column still stands, and rubble lies lower than it was built.
    for p in 5..9 {
        assert_eq!(
            g.view.state(PieceId(p)),
            Some(PieceState::Intact),
            "piece {p}"
        );
    }
    let mut fell = 0;
    for (id, kind) in g.view.sections() {
        assert_eq!(kind, BodyKind::Fixed, "{id} is rubble");
        let y = g.world.state(id).unwrap().position[1];
        let top_of_house = ORIGIN[1] - 32.0 * 4.4;
        assert!(
            y > top_of_house && y <= ORIGIN[1],
            "{id} at y {y} is between roof and ground"
        );
        fell += 1;
    }
    assert!(fell >= 1);
    // The roof's left end came down; its right end still sits on the right column.
    assert_eq!(g.view.state(PieceId(22)), Some(PieceState::Rubble));
    assert_eq!(g.view.state(PieceId(26)), Some(PieceState::Intact));
}

#[test]
fn over_the_cap_sections_wait_their_turn_in_journal_order_and_never_vanish() {
    let planks = CookSpec {
        recipe: Recipe::Grid {
            size_m: [0.8, 0.8, 0.8],
            cells: [4, 1, 1],
        },
        material: MaterialPreset::Wood,
        origin: [0.0; 3],
    }
    .cook(StructureId(9))
    .unwrap();
    let one = Budgets {
        active_bodies: Some(1),
        analysis_units_per_tick: 4096,
    };
    let mut g = Game::new(&planks, one);
    g.hit(DamageKind::Explosive, 1.0e6, [0.0, 0.4]);
    g.run(1);
    assert_eq!((g.view.active(), g.view.waiting()), (1, 3));
    // Waiting planks keep their fixed bodies.
    let waiting: Vec<u32> = (1..5)
        .filter(|p| g.view.state(PieceId(*p)) == Some(PieceState::Waiting))
        .collect();
    assert_eq!(waiting.len(), 3);
    for p in &waiting {
        assert!(g.world.state(&format!("destruct-9-p{p}")).is_some());
    }
    let mut order = Vec::new();
    for _ in 0..2400 {
        g.run(1);
        for (id, kind) in g.view.sections() {
            if kind == BodyKind::Dynamic && !order.iter().any(|o: &String| o == id) {
                order.push(id.to_owned());
            }
        }
        assert!(g.view.active() <= 1, "the cap holds");
    }
    assert_eq!(
        (g.view.active(), g.view.waiting(), g.view.rubble()),
        (0, 0, 4)
    );
    // The planks that waited fell in journal order.
    let mut sorted = order.clone();
    sorted.sort();
    assert_eq!(order, sorted, "{order:?}");
}

#[test]
fn a_cap_of_zero_drops_loose_pieces_from_collision() {
    let def = dollhouse();
    let zero = Budgets {
        active_bodies: Some(0),
        analysis_units_per_tick: 4096,
    };
    let mut g = Game::new(&def, zero);
    g.hit(DamageKind::Melee, 400.0, [-2.2, 1.0]);
    g.run(600);
    let gone: Vec<u32> = (1..u32::try_from(def.pieces.len()).unwrap())
        .filter(|p| g.view.state(PieceId(*p)) == Some(PieceState::Gone))
        .collect();
    assert!(!gone.is_empty());
    for p in gone {
        assert!(g.world.state(&format!("destruct-42-p{p}")).is_none());
    }
    assert_eq!(g.view.active(), 0);
}

#[test]
fn bad_structures_and_repeated_events_are_refused_without_side_effects() {
    let mut world = world();
    let budgets = Preset::Structural.budgets_2d(false);
    let mut shapeless = dollhouse();
    shapeless.pieces[3].shape = None;
    let e = SideView2d::build(&mut world, &shapeless, ORIGIN, budgets)
        .err()
        .unwrap();
    assert_eq!(
        (e.code, e.path.as_str()),
        ("destruction.shapeless_piece", "pieces[3].shape")
    );
    // Gravity not along -y: the side view's "up" is not the structure's. The structure's own
    // rule gives the view's refusal, word for word.
    let mut z_down = dollhouse();
    z_down.gravity = [0.0, 0.0, -9.81];
    let e = SideView2d::build(&mut world, &z_down, ORIGIN, budgets)
        .err()
        .unwrap();
    assert_eq!(
        (
            e.code,
            e.path.as_str(),
            e.expected.as_str(),
            e.got.as_str(),
            e.hint.as_str()
        ),
        (
            "destruction.not_side_view",
            "gravity",
            "gravity along -y, as recipes cook it",
            "[0.0, 0.0, -9.81]",
            "A side view stands structures cooked with y up."
        )
    );
    assert_eq!(z_down.not_side_view(), Some(e));
    let mut moon = dollhouse();
    moon.gravity = [0.0, -1.62, 0.0];
    assert_eq!(moon.not_side_view(), None);
    let far = SideView2d::build(&mut world, &dollhouse(), [2.0e6, 0.0], budgets)
        .err()
        .unwrap();
    assert_eq!(far.code, "destruction.out_of_range_2d");
    // The structure's own rule gives the view's refusal, word for word.
    let ppm = world.settings().pixels_per_metre;
    assert_eq!(dollhouse().out_of_range_2d([2.0e6, 0.0], ppm), Some(far));
    // A column whose centre is exactly 1,000,000 px out stands; one f32 step further does not.
    let column = CookSpec {
        recipe: Recipe::Grid {
            size_m: [1.0, 1.0, 1.0],
            cells: [1, 1, 1],
        },
        material: MaterialPreset::Concrete,
        origin: [0.0; 3],
    }
    .cook(StructureId(9))
    .unwrap();
    assert_eq!(column.out_of_range_2d([1.0e6, 0.0], ppm), None);
    let past = column
        .out_of_range_2d([1.0e6_f32.next_up(), 0.0], ppm)
        .unwrap();
    assert_eq!(
        (
            past.code,
            past.path.as_str(),
            past.expected.as_str(),
            past.got.as_str(),
            past.hint.as_str()
        ),
        (
            "destruction.out_of_range_2d",
            "pieces[id=1].centre_of_mass[0]",
            "within 1,000,000 px of the world origin",
            "1000000.0625",
            "Move the structure nearer the origin, or use fewer pixels per metre."
        )
    );
    let mut roomy = world_with_room();
    assert!(SideView2d::build(&mut roomy, &column, [1.0e6, 0.0], budgets).is_ok());
    let refused = SideView2d::build(&mut roomy, &column, [1.0e6_f32.next_up(), 0.0], budgets);
    assert_eq!(refused.err(), Some(past));
    assert_eq!(
        world.ids().count(),
        1,
        "only the ground: nothing half-built"
    );

    let mut view = SideView2d::build(&mut world, &dollhouse(), ORIGIN, budgets).unwrap();
    let event = JournalEvent::Detached {
        tick: 1,
        structure: StructureId(42),
        island: vec![PieceId(3), PieceId(4)],
    };
    view.apply(&mut world, std::slice::from_ref(&event))
        .unwrap();
    let again = view.apply(&mut world, &[event]).err().unwrap();
    assert_eq!(again.code, "destruction.piece_not_intact");
    // Another structure's events are not ours.
    let other = JournalEvent::Detached {
        tick: 1,
        structure: StructureId(7),
        island: vec![PieceId(1)],
    };
    view.apply(&mut world, &[other]).unwrap();
    assert_eq!(view.state(PieceId(1)), Some(PieceState::Intact));
    view.remove(&mut world);
    assert_eq!(world.ids().count(), 1, "remove takes every body it spawned");
}

#[test]
fn the_same_cut_gives_the_same_ruin_on_every_target() {
    let run = || {
        let mut g = Game::new(&dollhouse(), Preset::Structural.budgets_2d(false));
        g.hit(DamageKind::Melee, 400.0, [-2.2, 1.0]);
        g.run(900);
        let bytes = encode_journal(&g.journal).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: &[u8]| {
            for x in b {
                h = (h ^ u64::from(*x)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        eat(&bytes);
        let ids: Vec<String> = g.view.sections().map(|(id, _)| id.to_owned()).collect();
        for id in ids {
            eat(id.as_bytes());
            let s = g.world.state(&id).unwrap();
            for v in [s.position[0], s.position[1], s.rotation] {
                eat(&v.to_bits().to_le_bytes());
            }
        }
        (g.journal.len(), h)
    };
    let first = run();
    assert_eq!(first, run());
    assert_eq!(first, RUIN_PIN, "{:#x}", first.1);
}
/// Pinned from native x86_64; `wasm32-wasip1` must give the same.
const RUIN_PIN: (usize, u64) = (5, 0xa7da_3d46_e54d_b03a);

const TOWER_SEGMENTS: u32 = 22;

/// A concrete tower of [`TOWER_SEGMENTS`] 0.5 m segments at x = -3.4 m, 11 m tall, with a
/// three-piece arm at the top reaching over the dollhouse. It stands, leaning on its base
/// joint.
fn leaning_tower() -> StructureDef {
    let concrete = MaterialPreset::Concrete.material();
    let density = concrete.density_kg_m3;
    let mut pieces = vec![PieceDef {
        id: PieceId(0),
        role: Role::Anchor,
        material: 0,
        mass_kg: 0.0,
        centre_of_mass: [-3.4, -0.5, 0.0],
        shape: None,
    }];
    let mut bonds = Vec::new();
    let mut add = |centre: [f64; 3], half_m: [f64; 3]| {
        let id = u32::try_from(pieces.len()).unwrap();
        pieces.push(PieceDef {
            id: PieceId(id),
            role: Role::Structural,
            material: 0,
            mass_kg: density * 8.0 * half_m[0] * half_m[1] * half_m[2],
            centre_of_mass: centre,
            shape: Some(PieceShape::Box { half_m }),
        });
        id
    };
    let mut joints = Vec::new();
    let mut below = 0;
    for k in 0..TOWER_SEGMENTS {
        let y = 0.25 + 0.5 * f64::from(k);
        let id = add([-3.4, y, 0.0], [0.15, 0.25, 0.15]);
        joints.push((id, below, [-3.4, y - 0.25, 0.0], [0.0, -1.0, 0.0], 0.09));
        below = id;
    }
    let top = below;
    let mut left = top;
    for i in 0..3u32 {
        let x = -3.25 + 0.5 + f64::from(i);
        let arm_y = 0.5 * f64::from(TOWER_SEGMENTS) + 0.1;
        let id = add([x, arm_y, 0.0], [0.5, 0.1, 0.15]);
        joints.push((id, left, [x - 0.5, arm_y, 0.0], [-1.0, 0.0, 0.0], 0.06));
        left = id;
    }
    for (n, (a, b, contact, normal, area_m2)) in joints.into_iter().enumerate() {
        bonds.push(BondDef {
            id: BondId(u32::try_from(n + 1).unwrap()),
            a: PieceId(a),
            b: PieceId(b),
            contact,
            normal,
            area_m2,
            material: 0,
        });
    }
    StructureDef {
        id: StructureId(7),
        gravity: [0.0, -9.81, 0.0],
        materials: vec![concrete],
        pieces,
        bonds,
    }
}

/// Several structures in one world, run as the runtime runs them: debris from the last
/// step lands first, then analysis, settling and falls.
struct Town {
    set: StructureSet,
    world: DynamicsWorld,
    views: Vec<SideView2d>,
    journal: Vec<JournalEvent>,
    tick: u64,
}
impl Town {
    fn new(defs: &[StructureDef]) -> Self {
        let mut world = world();
        let mut set = StructureSet::default();
        let budgets = Preset::Structural.budgets_2d(false);
        let views = defs
            .iter()
            .map(|d| {
                set.insert(Structure::new(d).unwrap());
                SideView2d::build(&mut world, d, ORIGIN, budgets).unwrap()
            })
            .collect();
        Self {
            set,
            world,
            views,
            journal: Vec::new(),
            tick: 0,
        }
    }
    fn hit(&mut self, structure: StructureId, at_m: [f32; 2]) {
        let hit = Hit {
            piece: PieceId(1),
            kind: DamageKind::Melee,
            amount: 400.0,
            position: [at_m[0], at_m[1], 0.0],
            direction: [1.0, 0.0, 0.0],
            source: 1,
        };
        self.journal
            .extend(self.set.damage(structure, self.tick, &hit).unwrap());
    }
    fn run(&mut self, ticks: u64) {
        let units = Preset::Structural.budgets_2d(false).analysis_units_per_tick;
        for _ in 0..ticks {
            self.tick += 1;
            self.set.tick(units);
            let events = self.set.settle(self.tick);
            for v in &mut self.views {
                v.apply(&mut self.world, &events).unwrap();
            }
            self.journal.extend(events);
            self.world.step();
            let views: Vec<&SideView2d> = self.views.iter().collect();
            for (id, hit) in engine_destruction_2d::debris_hits(&views, &self.world) {
                self.journal
                    .extend(self.set.damage(id, self.tick, &hit).unwrap());
            }
            for v in &mut self.views {
                v.tick(&mut self.world).unwrap();
            }
        }
    }
    /// Debris hits in journal order: tick, struck structure, piece, source structure.
    fn debris(&self) -> Vec<(u64, u64, u32, u64)> {
        self.journal
            .iter()
            .filter_map(|e| match e {
                JournalEvent::Damage {
                    tick,
                    structure,
                    piece,
                    kind: DamageKind::Debris,
                    source,
                    ..
                } => Some((*tick, structure.0, piece.0, *source)),
                _ => None,
            })
            .collect()
    }
    /// Pieces of `structure` that came loose, in journal order.
    fn loose(&self, structure: u64) -> Vec<u32> {
        self.journal
            .iter()
            .flat_map(|e| match e {
                JournalEvent::Detached {
                    structure: s,
                    island,
                    ..
                } if s.0 == structure => island.iter().map(|p| p.0).collect(),
                _ => Vec::new(),
            })
            .collect()
    }
    fn digest(&self) -> (usize, u64) {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: &[u8]| {
            for x in b {
                h = (h ^ u64::from(*x)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        eat(&encode_journal(&self.journal).unwrap());
        for v in &self.views {
            let ids: Vec<String> = v.sections().map(|(id, _)| id.to_owned()).collect();
            for id in ids {
                eat(id.as_bytes());
                let s = self.world.state(&id).unwrap();
                for x in [s.position[0], s.position[1], s.rotation] {
                    eat(&x.to_bits().to_le_bytes());
                }
            }
        }
        (self.journal.len(), h)
    }
}

#[test]
fn a_toppled_tower_crushes_the_roof_and_the_roof_pancakes_onto_the_floor() {
    let tower = leaning_tower();
    assert!(tower.validate().is_empty(), "{:#?}", tower.validate());
    let mut t = Town::new(&[dollhouse(), tower]);
    t.run(120);
    assert!(t.journal.is_empty(), "both stand: {:?}", t.journal);

    // Cut the tower at its base; it tips over onto the house.
    t.hit(StructureId(7), [-3.4, 0.0]);
    t.run(1800);
    let debris = t.debris();
    assert!(!debris.is_empty(), "{:?}", t.journal);
    // The tower lands on the roof first.
    let (first_tick, struck, piece, source) = debris[0];
    assert_eq!((struck, source), (42, 7), "{debris:?}");
    assert!((22..=26).contains(&piece), "a roof piece: {debris:?}");
    // The crushed roof comes loose...
    let house = t.loose(42);
    let roof: Vec<u32> = house
        .iter()
        .copied()
        .filter(|p| (22..=26).contains(p))
        .collect();
    assert!(!roof.is_empty(), "{house:?}");
    // ...falls onto the floor and breaks it in turn: the house's own debris, later.
    let floor_hits: Vec<_> = debris
        .iter()
        .filter(|(_, s, p, src)| *s == 42 && (9..=13).contains(p) && *src == 42)
        .collect();
    assert!(!floor_hits.is_empty(), "pancake: {debris:?}");
    assert!(floor_hits.iter().all(|(tick, ..)| *tick > first_tick));
    let floor: Vec<u32> = house
        .iter()
        .copied()
        .filter(|p| (9..=13).contains(p))
        .collect();
    assert!(!floor.is_empty(), "the floor gives way: {house:?}");
    // Bounded: never more debris hits in one tick than the cap, and everything settles.
    let mut per_tick = std::collections::BTreeMap::new();
    for (tick, ..) in &debris {
        *per_tick.entry(*tick).or_insert(0u32) += 1;
    }
    assert!(
        per_tick
            .values()
            .all(|n| *n <= engine_destruction_2d::MAX_DEBRIS_HITS)
    );
    for v in &t.views {
        assert_eq!((v.active(), v.waiting()), (0, 0), "settled");
    }
    let house = &t.views[0];
    for p in &floor {
        assert_eq!(house.state(PieceId(*p)), Some(PieceState::Rubble));
    }
    // The ground-floor columns still stand among the rubble.
    assert_eq!(house.state(PieceId(1)), Some(PieceState::Intact));
    assert_eq!(house.state(PieceId(5)), Some(PieceState::Intact));
}

#[test]
fn the_same_toppled_tower_gives_the_same_ruin_on_every_target() {
    let run = || {
        let mut t = Town::new(&[dollhouse(), leaning_tower()]);
        t.run(10);
        t.hit(StructureId(7), [-3.4, 0.0]);
        t.run(900);
        t.digest()
    };
    let first = run();
    assert_eq!(first, run());
    assert_eq!(first, PANCAKE_PIN, "{:#x}", first.1);
}
/// Pinned from native x86_64; `wasm32-wasip1` must give the same.
const PANCAKE_PIN: (usize, u64) = (33, 0x7a49_148a_99b8_ada6);

#[test]
fn the_dollhouse_fixture_file_is_this_dollhouse() {
    // MCP and Studio tests load the dollhouse from this file; it must not drift.
    if std::env::var_os("PATINA_WRITE_FIXTURES").is_some() {
        let json = serde_json::to_string_pretty(&dollhouse()).unwrap();
        std::fs::write(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../testdata/destruction/dollhouse.structure.json"
            ),
            json + "\n",
        )
        .unwrap();
        return;
    }
    let file: StructureDef = serde_json::from_str(include_str!(
        "../../../testdata/destruction/dollhouse.structure.json"
    ))
    .unwrap();
    assert_eq!(file, dollhouse(), "regenerate with PATINA_WRITE_FIXTURES=1");
}

/// A fresh game of the same cooked dollhouse, loaded from a structure diff and a side-view
/// record, both through their bytes.
fn load(def: &StructureDef, diff: &[u8], view: &[u8], tick: u64) -> Game {
    let mut g = Game::new(def, Preset::Structural.budgets_2d(false));
    let mut s = Structure::new(def).unwrap();
    s.apply_diff(&engine_destruction::SaveDiff::decode(diff).unwrap())
        .unwrap();
    g.set.insert(s);
    g.view
        .restore(
            &mut g.world,
            &engine_destruction_2d::SideViewSave::decode(view).unwrap(),
        )
        .unwrap();
    g.tick = tick;
    g
}

fn save(g: &Game) -> (Vec<u8>, Vec<u8>) {
    let diff = g.set.get(g.view.id()).unwrap().save_diff(0);
    (
        diff.encode().unwrap(),
        g.view.save(&g.world).unwrap().encode().unwrap(),
    )
}

fn states(g: &Game) -> Vec<(u32, Option<PieceState>)> {
    (0..40).map(|p| (p, g.view.state(PieceId(p)))).collect()
}

#[test]
fn a_collapse_saved_mid_fall_loads_into_a_fresh_world_and_settles_the_same_way() {
    let def = dollhouse();
    let mut g = Game::new(&def, Preset::Structural.budgets_2d(false));
    g.run(120);
    g.hit(DamageKind::Melee, 400.0, [-2.2, 1.0]);
    g.run(140);
    assert!(g.view.active() > 0, "mid-fall: {:?}", g.journal);
    // The loose side rests on the slab below; shove it so it is really moving and turning
    // when the game is saved.
    let shoved = g
        .view
        .sections()
        .find(|(_, k)| *k == BodyKind::Dynamic)
        .unwrap()
        .0
        .to_owned();
    g.world.apply_impulse(&shoved, [-1.0e5, 0.0]).unwrap();
    g.world.set_angular_velocity(&shoved, 0.8).unwrap();
    g.run(6);
    let moving = g.world.state(&shoved).unwrap();
    assert!(
        moving.velocity[0].hypot(moving.velocity[1]) > 20.0 && moving.angular_velocity.abs() > 0.01,
        "{moving:?}"
    );
    let (diff, view) = save(&g);
    let mut a = load(&def, &diff, &view, g.tick);
    // As saved: the same pieces standing, falling and settled, the falling section where it
    // was and moving as it was.
    assert_eq!(states(&a), states(&g));
    for (x, y) in a.view.bodies(&a.world).iter().zip(g.view.bodies(&g.world)) {
        assert_eq!(
            (x.id.as_str(), x.state, x.position, x.rotation),
            (y.id.as_str(), y.state, y.position, y.rotation)
        );
    }
    let falling = g
        .view
        .sections()
        .find(|(_, k)| *k == BodyKind::Dynamic)
        .unwrap()
        .0
        .to_owned();
    let (sa, sg) = (
        a.world.state(&falling).unwrap(),
        g.world.state(&falling).unwrap(),
    );
    assert_eq!(
        (sa.velocity, sa.angular_velocity),
        (sg.velocity, sg.angular_velocity)
    );
    // Loading the same bytes twice continues identically: deterministic from the record.
    let mut b = load(&def, &diff, &view, g.tick);
    a.run(1200);
    b.run(1200);
    assert_eq!(a.view.bodies(&a.world), b.view.bodies(&b.world));
    // And it settles like the unsaved run: the same pieces end as rubble and standing.
    // (Mid-fall contact caches are not saved, so rubble poses may differ by a little.)
    g.run(1200);
    assert_eq!(states(&a), states(&g));
    assert_eq!((a.view.active(), g.view.active()), (0, 0));
}

#[test]
fn a_settled_ruin_saved_and_loaded_is_exactly_the_same_ruin() {
    let def = dollhouse();
    let mut g = Game::new(&def, Preset::Structural.budgets_2d(false));
    g.run(120);
    g.hit(DamageKind::Melee, 400.0, [-2.2, 1.0]);
    g.run(1680);
    assert_eq!(g.view.active(), 0);
    assert!(g.view.rubble() > 0);
    let (diff, view) = save(&g);
    let mut a = load(&def, &diff, &view, g.tick);
    a.run(300);
    g.run(300);
    assert_eq!(a.view.bodies(&a.world), g.view.bodies(&g.world));
    assert_eq!(states(&a), states(&g));
    assert_eq!(a.view.changes(), g.view.changes());
    // Still climbable, still solid: the same collision boxes.
    assert_eq!(a.view.static_boxes(&a.world), g.view.static_boxes(&g.world));
}

#[test]
fn bad_view_records_are_refused_and_change_nothing() {
    use engine_destruction_2d::{SectionSave, SideViewSave};
    let def = dollhouse();
    let mut g = Game::new(&def, Preset::Structural.budgets_2d(false));
    g.run(120);
    g.hit(DamageKind::Melee, 400.0, [-2.2, 1.0]);
    g.run(140);
    let record = g.view.save(&g.world).unwrap();
    let fresh = || Game::new(&def, Preset::Structural.budgets_2d(false));
    let refused = |r: &SideViewSave| {
        let mut f = fresh();
        let before = f.view.bodies(&f.world);
        let code = f.view.restore(&mut f.world, r).unwrap_err().code;
        assert_eq!(f.view.bodies(&f.world), before, "nothing changed");
        code
    };
    // Into a view that is not fresh.
    assert_eq!(
        g.view.restore(&mut g.world, &record).unwrap_err().code,
        "destruction.bad_view_save"
    );
    let mut other = record.clone();
    other.structure = StructureId(7);
    assert_eq!(refused(&other), "destruction.bad_view_save");
    let mut twice = record.clone();
    twice.gone = vec![record.sections[0].pieces[0]];
    assert_eq!(refused(&twice), "destruction.bad_view_save");
    let mut unknown = record.clone();
    unknown.gone = vec![PieceId(999)];
    assert_eq!(refused(&unknown), "destruction.bad_view_save");
    let mut far = record.clone();
    far.sections[0].position = [f32::NAN, 0.0];
    assert_eq!(refused(&far), "destruction.out_of_range_2d");
    let mut empty = record.clone();
    empty.sections.push(SectionSave {
        pieces: vec![],
        settled: true,
        position: [0.0; 2],
        rotation: 0.0,
        velocity: [0.0; 2],
        angular_velocity: 0.0,
    });
    assert_eq!(refused(&empty), "destruction.bad_view_save");
    // Bytes: truncated, trailing, a bad version and a huge count are refused.
    let bytes = record.encode().unwrap();
    let decode = |b: &[u8]| SideViewSave::decode(b).unwrap_err().code;
    assert_eq!(
        decode(&bytes[..bytes.len() - 1]),
        "destruction.bad_view_save"
    );
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(decode(&trailing), "destruction.decode_trailing");
    let mut version = bytes.clone();
    version[4] = 9;
    assert_eq!(decode(&version), "destruction.decode_header");
    let mut huge = bytes[..21].to_vec();
    huge.extend_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(decode(&huge), "destruction.bad_view_save");
}

#[test]
fn the_view_record_bytes_are_pinned() {
    use engine_destruction_2d::{SectionSave, SideViewSave};
    let record = SideViewSave {
        structure: StructureId(42),
        changes: 3,
        sections: vec![SectionSave {
            pieces: vec![PieceId(3), PieceId(4)],
            settled: true,
            position: [1.5, -2.0],
            rotation: 0.25,
            velocity: [0.0, 0.0],
            angular_velocity: 0.0,
        }],
        waiting: vec![vec![PieceId(9)]],
        gone: vec![PieceId(11)],
    };
    let bytes = record.encode().unwrap();
    // Written independently with Python struct:
    // '<4sBQQ' 'I' ('I' 'II' 'B' '6f') 'I' ('I' 'I') 'I' 'I'
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, VIEW_GOLDEN);
    assert_eq!(SideViewSave::decode(&bytes).unwrap(), record);
}
const VIEW_GOLDEN: &str = "50445631012a00000000000000030000000000000001000000020000000300000004000000010000c03f000000c00000803e000000000000000000000000010000000100000009000000010000000b000000";

#[test]
fn an_island_too_big_for_one_body_falls_as_touching_slabs() {
    // A 10 m by 5 m panel of 400 pieces, more than one compound body holds (256).
    let panel = CookSpec {
        recipe: Recipe::Grid {
            size_m: [10.0, 5.0, 0.2],
            cells: [20, 20, 1],
        },
        material: MaterialPreset::Wood,
        origin: [0.0; 3],
    }
    .cook(StructureId(11))
    .unwrap();
    let roomy = Budgets {
        active_bodies: Some(256),
        analysis_units_per_tick: 4096,
    };
    let mut g = Game::new(&panel, roomy);
    let island: Vec<PieceId> = panel
        .pieces
        .iter()
        .filter(|p| p.role == Role::Structural)
        .map(|p| p.id)
        .collect();
    assert_eq!(island.len(), 400);
    g.view
        .apply(
            &mut g.world,
            &[JournalEvent::Detached {
                tick: 1,
                structure: StructureId(11),
                island: island.clone(),
            }],
        )
        .unwrap();
    assert_eq!(g.view.active(), 2, "cut in two slabs");
    assert!(
        island
            .iter()
            .all(|p| g.view.state(*p) == Some(PieceState::Falling))
    );
    for _ in 0..1200 {
        g.world.step();
        g.view.tick(&mut g.world).unwrap();
    }
    assert_eq!((g.view.active(), g.view.rubble()), (0, 2));
}

#[path = "../../engine_destruction/tests/support/timing.rs"]
mod timing;

/// The 2D A reference: the pinned dollhouse support cut, timed per tick. Run in release:
/// `cargo test --release -p engine_destruction_2d --test dollhouse -- --ignored --nocapture`,
/// and report the machine.
#[test]
#[ignore = "timing; run in release and report the machine"]
fn the_dollhouse_cut_against_the_gates() {
    use engine_destruction::preset::gates;
    use timing::{RUNS, Samples, report, report_once, time};
    let scene = "2D dollhouse support cut";
    let mut analysis = Vec::new();
    let (mut physics, mut destruction, mut share) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..RUNS {
        let mut g = Game::new(&dollhouse(), Preset::Structural.budgets_2d(false));
        g.hit(DamageKind::Melee, 400.0, [-2.2, 1.0]);
        let (mut an, mut p, mut ds, mut sh) = (
            Samples::default(),
            Samples::default(),
            Samples::default(),
            Samples::default(),
        );
        // `Game::run`, one tick at a time, with each part timed.
        for _ in 0..900 {
            g.tick += 1;
            let busy = g.set.dirty() > 0;
            let (_, a) = time(|| g.set.tick(g.units));
            if busy {
                an.push(a);
            }
            let (events, b) = time(|| {
                let events = g.set.settle(g.tick);
                g.view.apply(&mut g.world, &events).unwrap();
                events
            });
            g.journal.extend(events);
            let (_, c) = time(|| g.world.step());
            let (_, d) = time(|| {
                for (id, hit) in engine_destruction_2d::debris_hits(&[&g.view], &g.world) {
                    g.journal.extend(g.set.damage(id, g.tick, &hit).unwrap());
                }
                g.view.tick(&mut g.world).unwrap();
            });
            p.push(c);
            ds.push(a + b + d);
            sh.push(a + b + c + d);
        }
        let bytes = encode_journal(&g.journal).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: &[u8]| {
            for x in b {
                h = (h ^ u64::from(*x)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        eat(&bytes);
        let ids: Vec<String> = g.view.sections().map(|(id, _)| id.to_owned()).collect();
        for id in ids {
            eat(id.as_bytes());
            let s = g.world.state(&id).unwrap();
            for v in [s.position[0], s.position[1], s.rotation] {
                eat(&v.to_bits().to_le_bytes());
            }
        }
        assert_eq!(
            (g.journal.len(), h),
            RUIN_PIN,
            "the timed run is the pinned run"
        );
        analysis.push(an);
        physics.push(p);
        destruction.push(ds);
        share.push(sh);
    }
    report(
        scene,
        "analysis, ticks with work, normal",
        &analysis,
        Some(("2D analysis normal", gates::ANALYSIS_NORMAL_MS_2D, "mean")),
    );
    report(
        scene,
        "analysis, ticks with work, cap",
        &analysis,
        Some(("analysis cap", gates::ANALYSIS_CAP_MS, "worst")),
    );
    report(scene, "solver step, all bodies", &physics, None);
    report(
        scene,
        "destruction step (analysis, settle, sections, debris)",
        &destruction,
        None,
    );
    report(
        scene,
        "destruction share of physics (solver + destruction step)",
        &share,
        Some(("physics share", gates::PHYSICS_SHARE_MS, "worst")),
    );
    let quiet: Vec<f64> = (0..RUNS)
        .map(|_| {
            let mut g = Game::new(&dollhouse(), Preset::Structural.budgets_2d(false));
            g.run(120);
            let mut total = 0.0;
            for _ in 0..1000 {
                g.tick += 1;
                g.world.step();
                total += time(|| {
                    g.set.tick(g.units);
                    let events = g.set.settle(g.tick);
                    g.view.apply(&mut g.world, &events).unwrap();
                    for (id, hit) in engine_destruction_2d::debris_hits(&[&g.view], &g.world) {
                        g.journal.extend(g.set.damage(id, g.tick, &hit).unwrap());
                    }
                    g.view.tick(&mut g.world).unwrap();
                })
                .1;
            }
            assert!(g.journal.is_empty(), "nothing breaks while it stands");
            total / 1000.0
        })
        .collect();
    report_once(
        scene,
        "quiet destruction step, standing dollhouse",
        &quiet,
        Some(("idle check", gates::IDLE_CHECK_MS)),
    );
}

/// A concrete grid recipe, cooked as structure `id`.
fn grid(size_m: [f64; 3], cells: [u32; 3], id: u64) -> StructureDef {
    CookSpec {
        recipe: Recipe::Grid { size_m, cells },
        material: MaterialPreset::Concrete,
        origin: [0.0; 3],
    }
    .cook(StructureId(id))
    .unwrap()
}

/// The 2D solver's refusal, as its view and the structure's own rule word it.
fn solver_refused(body: &str, got: &str) -> engine_destruction::Issue {
    engine_destruction::Issue::solver_refused(body, got)
}

/// The view refuses a body the solver would refuse before it spawns anything, with the
/// structure's own rule's words (`solver_refuses_2d`), which checks before Play judge with: a
/// piece wider or higher than the solver takes, and a world with no room for every piece,
/// counting the bodies already in it. At the solver's limits it stands.
#[test]
fn the_solver_refuses_a_body_before_the_view_spawns_anything() {
    let budgets = Preset::Structural.budgets_2d(false);
    let mut world = world_with_room();
    let ppm = world.settings().pixels_per_metre;
    // A 600 m cell is 300 m, 9,600 px, either side of its centre: the solver takes 8,192.
    let wide = grid([600.0, 1.0, 1.0], [1, 1, 1], 9);
    let want = solver_refused(
        "destruct-9-p1",
        "invalid shape, offset or velocity for destruct-9-p1",
    );
    assert_eq!(wide.solver_refuses_2d(ppm, 0), Some(want.clone()));
    let refused = SideView2d::build(&mut world, &wide, [0.0, 0.0], budgets);
    assert_eq!(refused.err(), Some(want));
    assert_eq!(world.body_count(), 0, "nothing half-built");
    let widest = grid([512.0, 1.0, 1.0], [1, 1, 1], 9);
    assert_eq!(widest.solver_refuses_2d(ppm, 0), None);
    // 4,096 pieces fill a world; one more body has no room, named as the solver names it.
    let full = grid([64.0, 64.0, 0.2], [64, 64, 1], 10);
    assert_eq!(full.solver_refuses_2d(ppm, 0), None);
    assert!(SideView2d::build(&mut world, &full, [0.0, 0.0], budgets).is_ok());
    assert_eq!(world.body_count(), 4096);
    let one = grid([1.0, 1.0, 1.0], [1, 1, 1], 11);
    let want = solver_refused("destruct-11-p1", "invalid or duplicate body destruct-11-p1");
    assert_eq!(one.solver_refuses_2d(ppm, 0), None, "alone it stands");
    assert_eq!(one.solver_refuses_2d(ppm, 4096), Some(want.clone()));
    let refused = SideView2d::build(&mut world, &one, [0.0, 0.0], budgets);
    assert_eq!(refused.err(), Some(want));
    assert_eq!(world.body_count(), 4096);
    let over = grid([64.0, 65.0, 0.2], [64, 65, 1], 12);
    assert_eq!(
        over.solver_refuses_2d(ppm, 0),
        Some(solver_refused(
            "destruct-12-p4097",
            "invalid or duplicate body destruct-12-p4097"
        ))
    );
    assert_eq!(full.side_view_bodies_2d(), 4096);
}

/// A world with nothing in it, for standing structures far from the origin.
fn world_with_room() -> DynamicsWorld {
    DynamicsWorld::new(Settings::default()).unwrap()
}
