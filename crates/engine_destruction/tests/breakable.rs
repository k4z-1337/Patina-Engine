//! Breakable pieces: cooked walls and crates take typed damage, break where they are hit, and
//! report what comes loose from a budgeted analysis.
use engine_destruction::{
    BondId, CookSpec, Hit, JournalEvent, MaterialPreset, PieceId, PieceShape, Recipe, Structure,
    StructureDef, StructureId, StructureSet,
    journal::{DamageKind, encode_journal},
    model::MAX_BONDS_PER_PIECE,
};

fn wall() -> StructureDef {
    CookSpec {
        recipe: Recipe::BrickWall {
            size_m: [4.0, 2.0, 0.2],
            brick_m: [0.4, 0.1],
        },
        material: MaterialPreset::Brick,
        origin: [0.0; 3],
    }
    .cook(StructureId(7))
    .unwrap()
}

fn hit(kind: DamageKind, amount: f32, position: [f32; 3]) -> Hit {
    Hit {
        piece: PieceId(1),
        kind,
        amount,
        position,
        direction: [0.0, 0.0, -1.0],
        source: 3,
    }
}

fn broken(events: &[JournalEvent]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, JournalEvent::BondBroken { .. }))
        .count()
}

/// Everything that came loose after `events`, from a budgeted analysis in a set.
fn settle(s: &mut Structure, tick: u64) -> Vec<Vec<PieceId>> {
    let mut set = StructureSet::default();
    set.insert(s.clone());
    while set.dirty() > 0 {
        set.tick(256);
    }
    let analysis = set.analysis(s.id()).unwrap().clone();
    s.detach(tick, &analysis)
        .unwrap()
        .into_iter()
        .map(|e| match e {
            JournalEvent::Detached { island, .. } => island,
            other => panic!("{other:?}"),
        })
        .collect()
}

#[test]
fn a_cooked_brick_wall_is_valid_deterministic_and_respects_the_anchor_cap() {
    let def = wall();
    assert!(def.validate().is_empty(), "{:?}", def.validate());
    // 20 courses; even courses hold 10 bricks, odd ones 9 plus two half bricks.
    let anchors = def.pieces.iter().filter(|p| p.mass_kg == 0.0).count();
    assert_eq!(anchors, 1);
    assert_eq!(def.pieces.len(), 1 + 10 * 10 + 11 * 10);
    assert_eq!(wall(), def, "cooking is deterministic");
    assert_eq!(def.content_hash(), WALL_HASH);
    // Every brick has a box shape whose volume is its mass, and anchors have none.
    for p in &def.pieces {
        match (&p.shape, p.mass_kg == 0.0) {
            (None, true) => {}
            (Some(PieceShape::Box { half_m }), false) => {
                let volume = 8.0 * half_m[0] * half_m[1] * half_m[2];
                let density = def.materials[0].density_kg_m3;
                assert!((volume * density - p.mass_kg).abs() < 1e-9, "{p:?}");
            }
            other => panic!("{other:?}"),
        }
    }
    // A shape is checked like any other number, and a shapeless copy hashes as before shapes.
    let mut bad = def.clone();
    bad.pieces[5].shape = Some(PieceShape::Box {
        half_m: [0.2, f64::NAN, 0.1],
    });
    let issues = bad.check();
    assert_eq!(issues[0].code, "destruction.bad_shape");
    assert_eq!(issues[0].path, "pieces[5].shape.half_m");
    let mut bare = def.clone();
    for p in &mut bare.pieces {
        p.shape = None;
    }
    assert_eq!(
        bare.content_hash(),
        0xfd4d_24f9_012a_c52d,
        "the pre-shape hash"
    );
    let text = serde_json::to_string(&bare).unwrap();
    assert!(!text.contains("shape"), "no shape key when there is none");
    // A 40 m wall has 100 bricks on the ground, so it gets two anchors.
    let wide = CookSpec {
        recipe: Recipe::BrickWall {
            size_m: [40.0, 0.2, 0.2],
            brick_m: [0.4, 0.1],
        },
        material: MaterialPreset::Brick,
        origin: [0.0; 3],
    }
    .cook(StructureId(8))
    .unwrap();
    assert!(wide.validate().is_empty(), "{:?}", wide.validate());
    let ground: Vec<_> = (0..2)
        .map(|a| wide.bonds.iter().filter(|b| b.b == PieceId(a)).count())
        .collect();
    assert_eq!(ground, [64, 36]);
    let cap = usize::try_from(MAX_BONDS_PER_PIECE).unwrap();
    assert!(ground.iter().all(|n| *n <= cap));
}
const WALL_HASH: u64 = 0x454d1f4ca6fc868e;

#[test]
fn recipes_out_of_range_are_refused_before_allocating() {
    let spec = |size_m, brick_m| CookSpec {
        recipe: Recipe::BrickWall { size_m, brick_m },
        material: MaterialPreset::Brick,
        origin: [0.0; 3],
    };
    let code = |s: CookSpec| s.cook(StructureId(1)).unwrap_err().code;
    assert_eq!(
        code(spec([4.0, f64::NAN, 0.2], [0.4, 0.1])),
        "destruction.recipe_invalid"
    );
    assert_eq!(
        code(spec([4.0, 2.0, 0.2], [0.001, 0.1])),
        "destruction.recipe_invalid"
    );
    // 1 km of 1 cm bricks would be ten billion pieces: refused by count, not by memory.
    assert_eq!(
        code(spec([1000.0, 1000.0, 0.2], [0.01, 0.01])),
        "destruction.recipe_invalid"
    );
    let grid = CookSpec {
        recipe: Recipe::Grid {
            size_m: [1.0, 1.0, 1.0],
            cells: [0, 1, 1],
        },
        material: MaterialPreset::Wood,
        origin: [0.0; 3],
    };
    assert_eq!(code(grid), "destruction.recipe_invalid");
}

#[test]
fn a_sledgehammer_makes_a_hole_where_it_hits_and_nowhere_else() {
    let mut s = Structure::new(&wall()).unwrap();
    let at = [0.0, 1.0, 0.1];
    // One light blow cracks nothing: damage builds up.
    let first = s.damage(10, &hit(DamageKind::Melee, 20.0, at)).unwrap();
    assert_eq!(broken(&first), 0);
    assert!(matches!(first[0], JournalEvent::Damage { tick: 10, .. }));
    let mut events = first;
    for tick in 11..20 {
        events.extend(s.damage(tick, &hit(DamageKind::Melee, 400.0, at)).unwrap());
    }
    assert!(broken(&events) > 0);
    let loose = settle(&mut s, 20);
    assert!(!loose.is_empty(), "bricks came out");
    // Every brick that came loose was near the hit, and the wall still stands elsewhere.
    let def = wall();
    for island in &loose {
        for p in island {
            let c = def.pieces[usize::try_from(p.0).unwrap()].centre_of_mass;
            let d = ((c[0] - 0.0).powi(2) + (c[1] - 1.0).powi(2)).sqrt();
            assert!(d < 0.6, "piece {p:?} at {c:?} came loose far from the hit");
        }
    }
    let analysis = s.analyze();
    assert!(
        analysis.overloaded().count() == 0,
        "the rest of the wall holds"
    );
    // Already-loose pieces are not reported twice.
    assert!(s.detach(21, &analysis).unwrap().is_empty());
    // A stale analysis is refused.
    s.break_bond(BondId(1)).unwrap();
    assert!(s.detach(22, &analysis).is_none());
}

#[test]
fn explosives_reach_further_than_hammers_and_bullets_barely_mark_concrete() {
    let count = |kind, amount| {
        let mut s = Structure::new(&wall()).unwrap();
        broken(&s.damage(1, &hit(kind, amount, [0.0, 1.0, 0.1])).unwrap())
    };
    let hammer = count(DamageKind::Melee, 2000.0);
    let blast = count(DamageKind::Explosive, 2000.0);
    assert!(blast > hammer * 4, "blast {blast}, hammer {hammer}");
    let slab = CookSpec {
        recipe: Recipe::Grid {
            size_m: [2.0, 0.2, 2.0],
            cells: [4, 1, 4],
        },
        material: MaterialPreset::Concrete,
        origin: [0.0; 3],
    }
    .cook(StructureId(2))
    .unwrap();
    let mut s = Structure::new(&slab).unwrap();
    let events = s
        .damage(1, &hit(DamageKind::Bullet, 2000.0, [0.0, 0.2, 0.0]))
        .unwrap();
    assert_eq!(broken(&events), 0);
}

#[test]
fn a_crate_breaks_into_planks_that_come_loose_as_islands() {
    let def = CookSpec {
        recipe: Recipe::Grid {
            size_m: [0.8, 0.8, 0.8],
            cells: [4, 1, 1],
        },
        material: MaterialPreset::Wood,
        origin: [3.0, 0.0, 0.0],
    }
    .cook(StructureId(9))
    .unwrap();
    assert!(def.validate().is_empty(), "{:?}", def.validate());
    let mut s = Structure::new(&def).unwrap();
    s.damage(1, &hit(DamageKind::Explosive, 1.0e6, [3.0, 0.4, 0.0]))
        .unwrap();
    let loose = settle(&mut s, 2);
    let pieces: usize = loose.iter().map(Vec::len).sum();
    assert_eq!(pieces, 4, "{loose:?}");
}

#[test]
fn bad_hits_are_refused_and_change_nothing() {
    let mut s = Structure::new(&wall()).unwrap();
    let mut bad = hit(DamageKind::Melee, f32::NAN, [0.0; 3]);
    assert_eq!(
        s.damage(1, &bad).unwrap_err().code,
        "destruction.hit_invalid"
    );
    bad.amount = -1.0;
    assert_eq!(
        s.damage(1, &bad).unwrap_err().code,
        "destruction.hit_invalid"
    );
    bad = hit(DamageKind::Melee, 10.0, [0.0; 3]);
    bad.piece = PieceId(99_999);
    assert_eq!(
        s.damage(1, &bad).unwrap_err().code,
        "destruction.unknown_piece"
    );
    assert_eq!(s.revision(), 0);
}

#[test]
fn the_same_hits_give_the_same_journal_on_every_target() {
    let mut s = Structure::new(&wall()).unwrap();
    let mut events = Vec::new();
    for (tick, x) in [(1u64, -1.0f32), (2, -0.9), (3, 0.5), (4, 1.2)] {
        events.extend(
            s.damage(tick, &hit(DamageKind::Explosive, 800.0, [x, 0.6, 0.1]))
                .unwrap(),
        );
    }
    let mut set = StructureSet::default();
    set.insert(s.clone());
    while set.dirty() > 0 {
        set.tick(64);
    }
    let analysis = set.analysis(s.id()).unwrap().clone();
    events.extend(s.detach(5, &analysis).unwrap());
    let bytes = encode_journal(&events).unwrap();
    let digest = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    });
    assert_eq!((events.len(), digest, analysis.digest()), JOURNAL_PIN);
}
/// Pinned from native x86_64; `wasm32-wasip1` must give the same.
const JOURNAL_PIN: (usize, u64, u64) = (773, 0x821b5fe98fb3f11b, 0x50754e7d3e5d732f);

#[test]
fn a_floor_on_one_corner_pillar_fails_at_that_joint_and_comes_loose_as_one_section() {
    let def: StructureDef = serde_json::from_str(include_str!(
        "../../../testdata/destruction/one_pillar.structure.json"
    ))
    .unwrap();
    let mut set = StructureSet::default();
    set.insert(Structure::new(&def).unwrap());
    let id = def.id;
    let mut journal = Vec::new();
    for tick in 1..200u64 {
        set.tick(4096);
        journal.extend(set.settle(tick));
    }
    // The overloaded joint sags before it gives way, at least a quarter of SAG_TICKS (the
    // strain rate cap), then the section comes loose once.
    let broken: Vec<u64> = journal
        .iter()
        .filter_map(|e| match e {
            JournalEvent::BondBroken { tick, .. } => Some(*tick),
            _ => None,
        })
        .collect();
    let min_sag = u64::from(engine_destruction::SAG_TICKS) / 4;
    assert!(broken.first().is_some_and(|t| *t > min_sag), "{journal:?}");
    let detached: Vec<_> = journal
        .iter()
        .filter_map(|e| match e {
            JournalEvent::Detached { island, .. } => Some(island.clone()),
            _ => None,
        })
        .collect();
    assert!(!broken.is_empty(), "{journal:?}");
    assert_eq!(detached.len(), 1, "{journal:?}");
    let analysis = set.analysis(id).unwrap().clone();
    assert_eq!(analysis.overloaded().count(), 0, "what stands now holds");
    // A settled world does nothing more, and a stale analysis is refused.
    assert!(set.settle(10).is_empty());
    let mut s = set.get(id).unwrap().clone();
    let stale = analysis;
    let first = def.bonds[0].id;
    let _ = s.break_bond(first);
    assert!(s.fail_overloaded(11, &stale).is_none());
    assert!(s.creep(11, &stale).is_none());
    // The four-pillar floor never fails.
    let four: StructureDef = serde_json::from_str(include_str!(
        "../../../testdata/destruction/four_pillars.structure.json"
    ))
    .unwrap();
    let mut set = StructureSet::default();
    set.insert(Structure::new(&four).unwrap());
    for tick in 1..200u64 {
        set.tick(4096);
        assert!(set.settle(tick).is_empty());
    }
}

#[test]
fn hits_through_the_set_mark_only_what_broke_dirty() {
    let mut set = StructureSet::default();
    set.insert(Structure::new(&wall()).unwrap());
    set.tick(4096);
    assert_eq!(set.dirty(), 0);
    let tap = set
        .damage(
            StructureId(7),
            1,
            &hit(DamageKind::Melee, 1.0, [0.0, 1.0, 0.1]),
        )
        .unwrap();
    assert_eq!(broken(&tap), 0);
    assert_eq!(
        set.dirty(),
        0,
        "a tap that breaks nothing costs no analysis"
    );
    let blow = set
        .damage(
            StructureId(7),
            2,
            &hit(DamageKind::Melee, 400.0, [0.0, 1.0, 0.1]),
        )
        .unwrap();
    assert!(broken(&blow) > 0);
    assert_eq!(set.dirty(), 1);
    assert_eq!(
        set.damage(StructureId(99), 3, &hit(DamageKind::Melee, 1.0, [0.0; 3]))
            .unwrap_err()
            .code,
        "destruction.unknown_structure"
    );
}

#[test]
fn a_floor_saved_while_it_sags_gives_way_on_the_same_tick_after_loading() {
    let def: StructureDef = serde_json::from_str(include_str!(
        "../../../testdata/destruction/one_pillar.structure.json"
    ))
    .unwrap();
    let broken_at = |journal: &[JournalEvent]| {
        journal.iter().find_map(|e| match e {
            JournalEvent::BondBroken { tick, bond, .. } => Some((*tick, *bond)),
            _ => None,
        })
    };
    // Unsaved: run until it gives way.
    let mut set = StructureSet::default();
    set.insert(Structure::new(&def).unwrap());
    let mut journal = Vec::new();
    for tick in 1..200u64 {
        set.tick(4096);
        journal.extend(set.settle(tick));
    }
    let first = broken_at(&journal).unwrap();
    // Saved halfway through the sag, through the bytes, then loaded into a fresh set.
    let mut set = StructureSet::default();
    set.insert(Structure::new(&def).unwrap());
    let half = first.0 / 2;
    for tick in 1..=half {
        set.tick(4096);
        assert!(set.settle(tick).is_empty());
    }
    let diff = set.get(def.id).unwrap().save_diff(half);
    assert!(!diff.wear.is_empty(), "the joint was creeping");
    let bytes = diff.encode().unwrap();
    let decoded = engine_destruction::SaveDiff::decode(&bytes).unwrap();
    // Loaded through the set, as a running world loads it; a structure the set does not
    // hold is refused.
    let mut set = StructureSet::default();
    let err = set.apply_diff(&decoded).unwrap_err();
    assert_eq!(err.code, "destruction.unknown_structure");
    set.insert(Structure::new(&def).unwrap());
    set.apply_diff(&decoded).unwrap();
    let mut journal = Vec::new();
    for tick in half + 1..200u64 {
        set.tick(4096);
        journal.extend(set.settle(tick));
    }
    assert_eq!(broken_at(&journal), Some(first), "{journal:?}");
}

/// The first structural piece with no shape keeps a structure from standing in a side view;
/// anchors need none, and a cooked recipe gives every piece one.
#[test]
fn a_structural_piece_with_no_shape_is_found_first_and_anchors_need_none() {
    let four: StructureDef = serde_json::from_str(include_str!(
        "../../../testdata/destruction/four_pillars.structure.json"
    ))
    .unwrap();
    let i = four.shapeless().unwrap();
    assert_eq!(
        (i.code, i.path.as_str(), i.expected.as_str(), i.got.as_str()),
        (
            "destruction.shapeless_piece",
            "pieces[1].shape",
            "a shape on every structural piece",
            "none"
        )
    );
    assert_eq!(
        i.hint,
        "Recook the structure; recipes give every piece a shape."
    );
    assert!(four.check().is_empty(), "the data itself is fine");
    let house: StructureDef = serde_json::from_str(include_str!(
        "../../../testdata/destruction/dollhouse.structure.json"
    ))
    .unwrap();
    assert!(house.pieces[0].shape.is_none(), "its anchor has no shape");
    assert_eq!(house.shapeless(), None);
    let mut one_off = house.clone();
    one_off.pieces[5].shape = None;
    assert_eq!(
        one_off.shapeless().map(|i| i.path),
        Some("pieces[5].shape".into())
    );
    assert_eq!(wall().shapeless(), None);
}
