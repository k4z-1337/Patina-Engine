//! The `"Meadowbrook Sample"` starter scene (`32 px` logical grid, `20 × 12` tiles matching
//! the `640 × 360` camera frame) and Studio's other template scenes (`EDITOR_DESIGN.md` &
//! `docs/studio-design/`). The palette, `sample.*` components and starter prefabs they use live
//! in [`engine_scene::starter`], shared with MCP, export and the standalone player.

pub use engine_scene::starter::{
    PlayerSpawn, STUDIO_TILE_PALETTE, SampleNpc, SampleProp, TilePaletteEntry, palette_entry,
    player_spawn_descriptor, register_starter_pack as register_studio_sample_pack,
    sample_npc_descriptor, sample_prop_descriptor,
};
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument};
use glam::IVec2;
use serde_json::json;

/// Why painting a template's layer is never refused: these builders paint only layers of a
/// fresh `SceneDocument::new_template`, whose chunks `set_tile` itself makes, all whole.
const FRESH_LAYER: &str = "a template layer's chunks are whole";

/// Builds the ready-to-play `"Meadowbrook Sample"` starter scene (`32 px` logical grid, `20 × 12` tiles = `640 × 384 px`).
pub fn build_meadowbrook_sample_scene(
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> SceneDocument {
    use engine_scene::{EditorCommand, PlaceEntityCommand};

    let mut doc = SceneDocument::new_template("Meadowbrook Sample", 32);

    // 1. Paint 20×12 meadow clearing (-10..=9, -6..=5) with winding dirt path from Rowan's cottage east.
    if let Some(ground) = doc.layer_mut("Ground") {
        for y in -6..=5 {
            for x in -10..=9 {
                let on_cottage_walk = (-6..=-4).contains(&x) && (0..=4).contains(&y);
                let on_south_road = (-6..=9).contains(&x) && (3..=4).contains(&y);
                let tile = if on_cottage_walk || on_south_road {
                    3 // Dirt Path
                } else {
                    1 // Meadow Grass
                };
                ground.set_tile(IVec2::new(x, y), tile).expect(FRESH_LAYER);
            }
        }
    }

    // 2. Paint rounded tall-grass patch in the northeast clearing + wildflower accents on Decor.
    if let Some(decor) = doc.layer_mut("Decor") {
        for y in -3..=1 {
            for x in 1..=7 {
                let corner = (x == 1 || x == 7) && (y == -3 || y == 1);
                if !corner {
                    decor.set_tile(IVec2::new(x, y), 2).expect(FRESH_LAYER); // Tall Grass
                }
            }
        }
        for pos in [
            IVec2::new(-2, -1),
            IVec2::new(-1, 1),
            IVec2::new(-8, 2),
            IVec2::new(0, -4),
        ] {
            decor.set_tile(pos, 6).expect(FRESH_LAYER); // Wildflowers
        }
    }

    // 3. Mark cottage footprint on Collision so Play mode respects building walls.
    if let Some(col) = doc.layer_mut("Collision") {
        for y in -3..=-1 {
            for x in -6..=-4 {
                col.set_tile(IVec2::new(x, y), 8).expect(FRESH_LAYER);
            }
        }
    }

    // 4. Place starter entities using PlaceEntityCommand so every override is registry-validated.
    let mut place_cottage = PlaceEntityCommand::from_prefab("prop.cottage", [-160.0, -32.0]);
    let _ = place_cottage.apply(&mut doc, registry, prefabs);

    let mut place_ranger = PlaceEntityCommand::from_prefab("npc.ranger", [-160.0, 32.0]);
    let _ = place_ranger.apply(&mut doc, registry, prefabs);

    let mut place_spawn = PlaceEntityCommand::from_prefab("player.spawn", [64.0, 96.0]);
    let _ = place_spawn.apply(&mut doc, registry, prefabs);

    let mut place_sign = PlaceEntityCommand::from_prefab("prop.signpost", [-96.0, 64.0]);
    let _ = place_sign.apply(&mut doc, registry, prefabs);

    for pos in [
        [-256.0, -96.0],
        [-32.0, -128.0],
        [224.0, -128.0],
        [-224.0, 32.0],
        [256.0, 64.0],
        [-32.0, 160.0],
    ] {
        let mut tree = PlaceEntityCommand::from_prefab("prop.oak_tree", pos);
        let _ = tree.apply(&mut doc, registry, prefabs);
    }

    let mut portal = PlaceEntityCommand::from_prefab("trigger.portal", [256.0, 96.0]);
    let _ = portal.apply(&mut doc, registry, prefabs);

    doc
}

/// Builds the ready-to-play `"Trial Courtyard"` creator template scene (`32 px` grid, `20 x 12` tiles)
/// pairing a `Trial Steward` NPC (`StewardTrial`) with a `Milestone Ledger` waystone (`MilestoneLedger`),
/// returning `(scene_doc, steward_entity_id, ledger_entity_id)`.
pub fn build_trial_courtyard_template_scene(
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> (
    SceneDocument,
    engine_scene::SceneEntityId,
    engine_scene::SceneEntityId,
) {
    use engine_scene::{EditorCommand, PlaceEntityCommand};

    let mut doc = SceneDocument::new_template("Trial Courtyard", 32);

    if let Some(ground) = doc.layer_mut("Ground") {
        for y in -6..=5 {
            for x in -10..=9 {
                let on_courtyard_plaza = (-5..=4).contains(&x) && (-2..=2).contains(&y);
                let on_approach_road = (-1..=0).contains(&x) && (2..=5).contains(&y);
                let on_pond = (6..=8).contains(&x) && (-4..=-2).contains(&y);
                let on_pond_shore = (5..=9).contains(&x) && (-5..=-1).contains(&y);
                let tile = if on_pond {
                    5 // Clear Water
                } else if on_courtyard_plaza {
                    7 // Timber / Courtyard Planks
                } else if on_approach_road {
                    3 // Dirt Path
                } else if on_pond_shore {
                    4 // Sandy Shore
                } else {
                    1 // Meadow Grass
                };
                ground.set_tile(IVec2::new(x, y), tile).expect(FRESH_LAYER);
            }
        }
    }

    if let Some(decor) = doc.layer_mut("Decor") {
        for y in -4..=-2 {
            for x in -9..=-6 {
                decor.set_tile(IVec2::new(x, y), 2).expect(FRESH_LAYER); // Tall Grass wild band
            }
        }
        for pos in [
            IVec2::new(-6, 1),
            IVec2::new(5, 1),
            IVec2::new(-3, 4),
            IVec2::new(2, 4),
        ] {
            decor.set_tile(pos, 6).expect(FRESH_LAYER); // Wildflowers
        }
    }

    if let Some(col) = doc.layer_mut("Collision") {
        for y in -5..=-3 {
            for x in -2..=0 {
                col.set_tile(IVec2::new(x, y), 8).expect(FRESH_LAYER);
            }
        }
    }

    let mut lodge = PlaceEntityCommand::from_prefab("prop.cottage", [-32.0, -96.0]);
    let _ = lodge.apply(&mut doc, registry, prefabs);
    if let Some(lodge_id) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&lodge_id)
    {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Steward Lodge" }),
        );
    }

    let mut steward = PlaceEntityCommand::from_prefab("npc.ranger", [-32.0, -32.0]);
    let _ = steward.apply(&mut doc, registry, prefabs);
    let steward_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("steward placed");
    if let Some(rec) = doc.entities.get_mut(&steward_id) {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Trial Steward" }),
        );
        rec.components.insert(
            "sample.npc".to_owned(),
            json!({
                "display_name": "Trial Steward",
                "walk_speed": 0.0,
                "patrol_mode": "idle",
                "patrol_span_tiles": 1,
                "greeting": "Three of mine, three of yours. Begin?"
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/steward_trial.pscript" }),
        );
    }

    let mut ledger = PlaceEntityCommand::from_prefab("prop.waystone", [96.0, -32.0]);
    let _ = ledger.apply(&mut doc, registry, prefabs);
    let ledger_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("ledger placed");
    if let Some(rec) = doc.entities.get_mut(&ledger_id) {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Milestone Ledger" }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/milestone_ledger.pscript" }),
        );
    }

    let mut spawn = PlaceEntityCommand::from_prefab("player.spawn", [-32.0, 64.0]);
    let _ = spawn.apply(&mut doc, registry, prefabs);

    let mut sign = PlaceEntityCommand::from_prefab("prop.signpost", [-128.0, 32.0]);
    let _ = sign.apply(&mut doc, registry, prefabs);
    if let Some(sign_id) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&sign_id)
    {
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "signpost",
                "solid": true,
                "caption": "Trial Courtyard - 3v3 fixed roster, 1x first-win reward."
            }),
        );
    }

    for pos in [
        [-256.0, 96.0],
        [224.0, 96.0],
        [-256.0, -160.0],
        [224.0, -160.0],
    ] {
        let mut tree = PlaceEntityCommand::from_prefab("prop.oak_tree", pos);
        let _ = tree.apply(&mut doc, registry, prefabs);
    }

    (doc, steward_id, ledger_id)
}

/// Builds the ready-to-play `"Approach Road"` creator template scene (`32 px` grid, `20 x 12` tiles)
/// demonstrating `start -> mid landmark -> turn-back` with one trailhead rest NPC, an `ApproachAnchor`
/// steward, and a 3-click `ApproachSignpost` at the closed cliff steps (`0` diagnostics).
pub fn build_approach_road_template_scene(
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> (
    SceneDocument,
    engine_scene::SceneEntityId,
    engine_scene::SceneEntityId,
) {
    use engine_scene::{EditorCommand, PlaceEntityCommand};

    let mut doc = SceneDocument::new_template("Approach Road", 32);

    if let Some(ground) = doc.layer_mut("Ground") {
        for y in -6..=5 {
            for x in -10..=9 {
                let on_west_trail = (-9..=-2).contains(&x) && (1..=2).contains(&y);
                let on_mid_climb = (-3..=3).contains(&x) && (-1..=1).contains(&y);
                let on_rim_ledge = (2..=6).contains(&x) && (-2..=-1).contains(&y);
                let on_unopened_steps = (7..=9).contains(&x) && (-3..=0).contains(&y);
                let on_creek = (-4..=2).contains(&x) && (-5..=-4).contains(&y);
                let tile = if on_creek {
                    5 // Clear Water
                } else if on_unopened_steps {
                    7 // Worn Timber / Stone Treads (blocked by Collision at rim)
                } else if on_west_trail || on_mid_climb || on_rim_ledge {
                    3 // Dirt Path
                } else {
                    1 // Meadow Grass
                };
                ground.set_tile(IVec2::new(x, y), tile).expect(FRESH_LAYER);
            }
        }
    }

    if let Some(decor) = doc.layer_mut("Decor") {
        for pos in [
            IVec2::new(-7, 0),
            IVec2::new(-1, 3),
            IVec2::new(4, 1),
            IVec2::new(1, -3),
        ] {
            decor.set_tile(pos, 6).expect(FRESH_LAYER); // Wildflowers
        }
    }

    // Close the steps beyond x = 7 so the turn-back rim opens nothing!
    if let Some(col) = doc.layer_mut("Collision") {
        for y in -4..=1 {
            col.set_tile(IVec2::new(7, y), 8).expect(FRESH_LAYER);
        }
        for y in -3..=-1 {
            for x in -8..=-6 {
                col.set_tile(IVec2::new(x, y), 8).expect(FRESH_LAYER);
            }
        }
    }

    let mut waystation = PlaceEntityCommand::from_prefab("prop.cottage", [-224.0, -64.0]);
    let _ = waystation.apply(&mut doc, registry, prefabs);
    if let Some(wid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&wid)
    {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Waystation" }));
    }

    // Single rest point on the return road (§3 rule: one known rest point, no camp on the rim).
    let mut rest_npc = PlaceEntityCommand::from_prefab("npc.villager", [-224.0, 32.0]);
    let _ = rest_npc.apply(&mut doc, registry, prefabs);
    if let Some(rid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&rid)
    {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Rest Keeper" }));
        rec.components.insert(
            "sample.npc".to_owned(),
            json!({
                "display_name": "Rest Keeper",
                "walk_speed": 0.0,
                "patrol_mode": "idle",
                "patrol_span_tiles": 1,
                "greeting": "Rest at the waystation, then walk the ridge road again."
            }),
        );
    }

    // Anchor NPC owning the seen-gated approach tease (`behaviors/approach_anchor.pscript`).
    let mut anchor = PlaceEntityCommand::from_prefab("npc.ranger", [-32.0, -32.0]);
    let _ = anchor.apply(&mut doc, registry, prefabs);
    let anchor_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("anchor placed");
    if let Some(rec) = doc.entities.get_mut(&anchor_id) {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Approach Steward" }),
        );
        rec.components.insert(
            "sample.npc".to_owned(),
            json!({
                "display_name": "Approach Steward",
                "walk_speed": 0.0,
                "patrol_mode": "idle",
                "patrol_span_tiles": 1,
                "greeting": "The ridge path is open walking, and no farther yet."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/approach_anchor.pscript" }),
        );
    }

    // Mid-landmark stone marker along the climb.
    let mut mid_stone = PlaceEntityCommand::from_prefab("prop.waystone", [96.0, -32.0]);
    let _ = mid_stone.apply(&mut doc, registry, prefabs);
    if let Some(mid_id) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&mid_id)
    {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Ridge Milestone" }),
        );
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "waystone",
                "solid": true,
                "caption": ""
            }),
        );
    }

    // Turn-back signpost at the foot of the closed steps (`behaviors/approach_signpost.pscript`).
    let mut sign = PlaceEntityCommand::from_prefab("prop.signpost", [192.0, -32.0]);
    let _ = sign.apply(&mut doc, registry, prefabs);
    let sign_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("sign placed");
    if let Some(rec) = doc.entities.get_mut(&sign_id) {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Turn-Back Signpost" }),
        );
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "signpost",
                "solid": true,
                "caption": "Upper ridge: beyond, unopened."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/approach_signpost.pscript" }),
        );
    }

    let mut spawn = PlaceEntityCommand::from_prefab("player.spawn", [-128.0, 64.0]);
    let _ = spawn.apply(&mut doc, registry, prefabs);

    for pos in [[-288.0, 128.0], [160.0, 96.0], [224.0, -160.0]] {
        let mut tree = PlaceEntityCommand::from_prefab("prop.oak_tree", pos);
        let _ = tree.apply(&mut doc, registry, prefabs);
    }

    (doc, anchor_id, sign_id)
}

/// Builds the playable `"Supply Waystation"` creator template scene (`T-88` coin-checked
/// `SupplyCounter` + no-cost `RestWaystation`, `0` Keepkin/canon names, `Problems 0`).
pub fn build_supply_waystation_template_scene(
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> (
    SceneDocument,
    engine_scene::SceneEntityId,
    engine_scene::SceneEntityId,
) {
    use engine_scene::{EditorCommand, PlaceEntityCommand};

    let mut doc = SceneDocument::new_template("Supply Waystation", 32);

    if let Some(ground) = doc.layer_mut("Ground") {
        for gy in -6..=5 {
            for gx in -10..=9 {
                let pos = IVec2::new(gx, gy);
                let is_pond = (-8..=-5).contains(&gx) && (-5..=-3).contains(&gy);
                let is_road = ((-2..=1).contains(&gy) && (-9..=8).contains(&gx))
                    || ((-2..=2).contains(&gx) && (1..=4).contains(&gy));
                let tid = if is_pond {
                    5
                } else if is_road {
                    3
                } else {
                    1
                };
                ground.set_tile(pos, tid).expect(FRESH_LAYER);
            }
        }
    }

    if let Some(decor) = doc.layer_mut("Decor") {
        for pos in [IVec2::new(-6, 3), IVec2::new(5, 3)] {
            decor.set_tile(pos, 6).expect(FRESH_LAYER);
        }
    }

    if let Some(col) = doc.layer_mut("Collision") {
        for gy in -5..=-3 {
            for gx in -8..=-5 {
                col.set_tile(IVec2::new(gx, gy), 8).expect(FRESH_LAYER);
            }
        }
    }

    let mut stall = PlaceEntityCommand::from_prefab("prop.cottage", [-64.0, -96.0]);
    let _ = stall.apply(&mut doc, registry, prefabs);
    if let Some(sid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&sid)
    {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Supply Stall" }));
    }

    let mut clerk = PlaceEntityCommand::from_prefab("npc.ranger", [-64.0, -32.0]);
    let _ = clerk.apply(&mut doc, registry, prefabs);
    let clerk_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("clerk placed");
    if let Some(rec) = doc.entities.get_mut(&clerk_id) {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Supply Clerk" }));
        rec.components.insert(
            "sample.npc".to_owned(),
            json!({
                "display_name": "Supply Clerk",
                "walk_speed": 0.0,
                "patrol_mode": "idle",
                "patrol_span_tiles": 1,
                "greeting": "Counter open. Solo or bundle, coin checked first."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/supply_counter.pscript" }),
        );
    }

    let mut bench = PlaceEntityCommand::from_prefab("prop.waystone", [160.0, -96.0]);
    let _ = bench.apply(&mut doc, registry, prefabs);
    if let Some(bid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&bid)
    {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Waystation Bench" }),
        );
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "waystone",
                "solid": true,
                "caption": ""
            }),
        );
    }

    let mut keeper = PlaceEntityCommand::from_prefab("npc.villager", [96.0, -32.0]);
    let _ = keeper.apply(&mut doc, registry, prefabs);
    let keeper_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("keeper placed");
    if let Some(rec) = doc.entities.get_mut(&keeper_id) {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Waystation Keeper" }),
        );
        rec.components.insert(
            "sample.npc".to_owned(),
            json!({
                "display_name": "Waystation Keeper",
                "walk_speed": 0.0,
                "patrol_mode": "idle",
                "patrol_span_tiles": 1,
                "greeting": "Rest here. No coin, no tally, just rest."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/rest_waystation.pscript" }),
        );
    }

    let mut sign = PlaceEntityCommand::from_prefab("prop.signpost", [-160.0, 32.0]);
    let _ = sign.apply(&mut doc, registry, prefabs);
    if let Some(sign_id) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&sign_id)
    {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Counter Notice" }),
        );
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "signpost",
                "solid": true,
                "caption": "Supply Counter: coin checked first; free rest beside."
            }),
        );
    }

    let mut spawn = PlaceEntityCommand::from_prefab("player.spawn", [-16.0, 64.0]);
    let _ = spawn.apply(&mut doc, registry, prefabs);

    for pos in [[-256.0, 128.0], [224.0, 128.0], [256.0, -160.0]] {
        let mut tree = PlaceEntityCommand::from_prefab("prop.oak_tree", pos);
        let _ = tree.apply(&mut doc, registry, prefabs);
    }

    (doc, clerk_id, keeper_id)
}

/// Builds the playable `"Roster Gate"` safe-hub creator template scene (`T-93` `RosterGate`
/// ledger fixture + `RestWaystation` host service, `0` game-specific terms, `Problems 0`).
pub fn build_roster_gate_template_scene(
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> (
    SceneDocument,
    engine_scene::SceneEntityId,
    engine_scene::SceneEntityId,
) {
    use engine_scene::{EditorCommand, PlaceEntityCommand};

    let mut doc = SceneDocument::new_template("Roster Gate", 32);

    if let Some(ground) = doc.layer_mut("Ground") {
        for gy in -6..=5 {
            for gx in -10..=9 {
                let pos = IVec2::new(gx, gy);
                let in_courtyard = (-6..=6).contains(&gx) && (-3..=3).contains(&gy);
                let in_south_walk = (-1..=1).contains(&gx) && (3..=5).contains(&gy);
                let in_fountain = (-8..=-6).contains(&gx) && (-5..=-4).contains(&gy);
                let tid = if in_fountain {
                    5
                } else if in_courtyard || in_south_walk {
                    3
                } else {
                    1
                };
                ground.set_tile(pos, tid).expect(FRESH_LAYER);
            }
        }
    }

    if let Some(decor) = doc.layer_mut("Decor") {
        for pos in [IVec2::new(-7, 2), IVec2::new(7, 2), IVec2::new(5, -4)] {
            decor.set_tile(pos, 6).expect(FRESH_LAYER);
        }
    }

    if let Some(col) = doc.layer_mut("Collision") {
        for gy in -5..=-4 {
            for gx in -8..=-6 {
                col.set_tile(IVec2::new(gx, gy), 8).expect(FRESH_LAYER);
            }
        }
    }

    let mut hall = PlaceEntityCommand::from_prefab("prop.cottage", [0.0, -128.0]);
    let _ = hall.apply(&mut doc, registry, prefabs);
    if let Some(hid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&hid)
    {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Depot Lodge" }));
    }

    // Stationary roster gate fixture (`behaviors/roster_gate.pscript`).
    let mut gate_fixture = PlaceEntityCommand::from_prefab("prop.waystone", [-64.0, -32.0]);
    let _ = gate_fixture.apply(&mut doc, registry, prefabs);
    let gate_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("roster gate placed");
    if let Some(rec) = doc.entities.get_mut(&gate_id) {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Roster Ledger" }),
        );
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "waystone",
                "solid": true,
                "caption": "Roster Ledger: active squad left, reserve pages right."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/roster_gate.pscript" }),
        );
    }

    // Separate host rest service beside the gate (§4 rule: storage never heals; host service heals).
    let mut host = PlaceEntityCommand::from_prefab("npc.ranger", [96.0, -32.0]);
    let _ = host.apply(&mut doc, registry, prefabs);
    let host_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("bunk host placed");
    if let Some(rec) = doc.entities.get_mut(&host_id) {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Bunk Host" }));
        rec.components.insert(
            "sample.npc".to_owned(),
            json!({
                "display_name": "Bunk Host",
                "walk_speed": 0.0,
                "patrol_mode": "idle",
                "patrol_span_tiles": 1,
                "greeting": "Rest here at the host desk; the ledger beside me holds reserves."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/rest_waystation.pscript" }),
        );
    }

    let mut notice = PlaceEntityCommand::from_prefab("prop.signpost", [-160.0, 32.0]);
    let _ = notice.apply(&mut doc, registry, prefabs);
    if let Some(nid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&nid)
    {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Hub Notice" }));
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "signpost",
                "solid": true,
                "caption": "Safe hub: swap squad units at the ledger; rest at the host."
            }),
        );
    }

    let mut spawn = PlaceEntityCommand::from_prefab("player.spawn", [0.0, 64.0]);
    let _ = spawn.apply(&mut doc, registry, prefabs);

    for pos in [[-256.0, 128.0], [224.0, 128.0], [256.0, -160.0]] {
        let mut tree = PlaceEntityCommand::from_prefab("prop.oak_tree", pos);
        let _ = tree.apply(&mut doc, registry, prefabs);
    }

    (doc, gate_id, host_id)
}

/// Builds the playable `"Reconnect Digest"` creator template scene (`T-103` `ReconnectDigest`
/// notice board + safe-moment bench & village steward, `0` game-specific terms, `Problems 0`).
pub fn build_reconnect_digest_template_scene(
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> (
    SceneDocument,
    engine_scene::SceneEntityId,
    engine_scene::SceneEntityId,
) {
    use engine_scene::{EditorCommand, PlaceEntityCommand};

    let mut doc = SceneDocument::new_template("Reconnect Digest", 32);

    if let Some(ground) = doc.layer_mut("Ground") {
        for gy in -6..=5 {
            for gx in -10..=9 {
                let pos = IVec2::new(gx, gy);
                let in_square = (-5..=5).contains(&gx) && (-2..=3).contains(&gy);
                let in_east_path = (5..=9).contains(&gx) && (0..=1).contains(&gy);
                let in_pond = (-8..=-6).contains(&gx) && (-5..=-3).contains(&gy);
                let tid = if in_pond {
                    5
                } else if in_square || in_east_path {
                    3
                } else {
                    1
                };
                ground.set_tile(pos, tid).expect(FRESH_LAYER);
            }
        }
    }

    if let Some(decor) = doc.layer_mut("Decor") {
        for pos in [IVec2::new(-6, 2), IVec2::new(6, 3), IVec2::new(4, -4)] {
            decor.set_tile(pos, 6).expect(FRESH_LAYER);
        }
    }

    if let Some(col) = doc.layer_mut("Collision") {
        for gy in -5..=-3 {
            for gx in -8..=-6 {
                col.set_tile(IVec2::new(gx, gy), 8).expect(FRESH_LAYER);
            }
        }
    }

    let mut hall = PlaceEntityCommand::from_prefab("prop.cottage", [-64.0, -128.0]);
    let _ = hall.apply(&mut doc, registry, prefabs);
    if let Some(hid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&hid)
    {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Square Hall" }));
    }

    // Reconnect Digest board owning `behaviors/reconnect_digest.pscript`.
    let mut board = PlaceEntityCommand::from_prefab("prop.signpost", [-32.0, -32.0]);
    let _ = board.apply(&mut doc, registry, prefabs);
    let board_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("digest board placed");
    if let Some(rec) = doc.entities.get_mut(&board_id) {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Digest Board" }));
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "signpost",
                "solid": true,
                "caption": "While You Were Away: Needs You, Mentions, Progress, World, Resume."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/reconnect_digest.pscript" }),
        );
    }

    // Last-safe-moment bench (`resume_target`).
    let mut safe_bench = PlaceEntityCommand::from_prefab("prop.waystone", [96.0, -32.0]);
    let _ = safe_bench.apply(&mut doc, registry, prefabs);
    if let Some(bid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&bid)
    {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Village Square Bench" }),
        );
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "waystone",
                "solid": true,
                "caption": ""
            }),
        );
    }

    let mut steward = PlaceEntityCommand::from_prefab("npc.ranger", [160.0, 32.0]);
    let _ = steward.apply(&mut doc, registry, prefabs);
    let steward_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("square steward placed");
    if let Some(rec) = doc.entities.get_mut(&steward_id) {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Square Steward" }),
        );
        rec.components.insert(
            "sample.npc".to_owned(),
            json!({
                "display_name": "Square Steward",
                "walk_speed": 0.0,
                "patrol_mode": "idle",
                "patrol_span_tiles": 1,
                "greeting": "Check the square board to see what changed while you were away."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/guide.pscript" }),
        );
    }

    let mut spawn = PlaceEntityCommand::from_prefab("player.spawn", [-32.0, 64.0]);
    let _ = spawn.apply(&mut doc, registry, prefabs);

    for pos in [[-256.0, 128.0], [224.0, 128.0], [256.0, -160.0]] {
        let mut tree = PlaceEntityCommand::from_prefab("prop.oak_tree", pos);
        let _ = tree.apply(&mut doc, registry, prefabs);
    }

    (doc, board_id, steward_id)
}

/// Builds the game-agnostic `"Errand / Notice Board"` in-builder recipe scene (`T-111`):
/// `Notice Board` (`behaviors/errand_notice_board.pscript`), `Creek Marker`, and `Square Carpenter`.
pub fn build_errand_notice_board_template_scene(
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> (
    SceneDocument,
    engine_scene::SceneEntityId,
    engine_scene::SceneEntityId,
) {
    use engine_scene::{EditorCommand, PlaceEntityCommand};

    let mut doc = SceneDocument::new_template("Errand Notice Board", 32);

    if let Some(ground) = doc.layer_mut("Ground") {
        for gy in -6..=5 {
            for gx in -10..=9 {
                let pos = IVec2::new(gx, gy);
                let in_square = (-5..=5).contains(&gx) && (-2..=3).contains(&gy);
                let in_bridge_path = (5..=9).contains(&gx) && (0..=1).contains(&gy);
                let in_creek = (-8..=-6).contains(&gx) && (-5..=-3).contains(&gy);
                let tid = if in_creek {
                    5
                } else if in_square || in_bridge_path {
                    3
                } else {
                    1
                };
                ground.set_tile(pos, tid).expect(FRESH_LAYER);
            }
        }
    }

    if let Some(col) = doc.layer_mut("Collision") {
        for gy in -5..=-3 {
            for gx in -8..=-6 {
                col.set_tile(IVec2::new(gx, gy), 8).expect(FRESH_LAYER);
            }
        }
    }

    let mut hall = PlaceEntityCommand::from_prefab("prop.cottage", [-64.0, -128.0]);
    let _ = hall.apply(&mut doc, registry, prefabs);
    if let Some(hid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&hid)
    {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Village Hall" }));
    }

    let mut board = PlaceEntityCommand::from_prefab("prop.signpost", [-32.0, -32.0]);
    let _ = board.apply(&mut doc, registry, prefabs);
    let board_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("notice board placed");
    if let Some(rec) = doc.entities.get_mut(&board_id) {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Notice Board" }));
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "signpost",
                "solid": true,
                "caption": "Village Notice Board: Offered, Accepted, Ready, Done."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/errand_notice_board.pscript" }),
        );
    }

    let mut marker = PlaceEntityCommand::from_prefab("prop.waystone", [96.0, -32.0]);
    let _ = marker.apply(&mut doc, registry, prefabs);
    if let Some(mid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&mid)
    {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Creek Marker" }));
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "waystone",
                "solid": true,
                "caption": "Creek bridge timber marker."
            }),
        );
    }

    let mut carpenter = PlaceEntityCommand::from_prefab("npc.ranger", [160.0, 32.0]);
    let _ = carpenter.apply(&mut doc, registry, prefabs);
    let carpenter_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("square carpenter placed");
    if let Some(rec) = doc.entities.get_mut(&carpenter_id) {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Square Carpenter" }),
        );
        rec.components.insert(
            "sample.npc".to_owned(),
            json!({
                "display_name": "Square Carpenter",
                "walk_speed": 0.0,
                "patrol_mode": "idle",
                "patrol_span_tiles": 1,
                "greeting": "Check the notice board for today's bridge timber count."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/guide.pscript" }),
        );
    }

    let mut spawn = PlaceEntityCommand::from_prefab("player.spawn", [-32.0, 64.0]);
    let _ = spawn.apply(&mut doc, registry, prefabs);

    for pos in [[-256.0, 128.0], [224.0, 128.0], [256.0, -160.0]] {
        let mut tree = PlaceEntityCommand::from_prefab("prop.oak_tree", pos);
        let _ = tree.apply(&mut doc, registry, prefabs);
    }

    (doc, board_id, carpenter_id)
}

/// Builds the game-agnostic `"Practice Trial / Tactical Challenge"` in-builder recipe scene (`T-115`):
/// `Practice Ring Post` (`behaviors/practice_trial.pscript`), `Ring Boundary Stone`, and `Ring Coach`.
pub fn build_practice_trial_template_scene(
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> (
    SceneDocument,
    engine_scene::SceneEntityId,
    engine_scene::SceneEntityId,
) {
    use engine_scene::{EditorCommand, PlaceEntityCommand};

    let mut doc = SceneDocument::new_template("Practice Trial", 32);

    if let Some(ground) = doc.layer_mut("Ground") {
        for gy in -6..=5 {
            for gx in -10..=9 {
                let pos = IVec2::new(gx, gy);
                let in_ring = (-5..=5).contains(&gx) && (-2..=3).contains(&gy);
                let in_east_walk = (5..=9).contains(&gx) && (0..=1).contains(&gy);
                let in_pond = (-8..=-6).contains(&gx) && (-5..=-3).contains(&gy);
                let tid = if in_pond {
                    5
                } else if in_ring || in_east_walk {
                    3
                } else {
                    1
                };
                ground.set_tile(pos, tid).expect(FRESH_LAYER);
            }
        }
    }

    if let Some(col) = doc.layer_mut("Collision") {
        for gy in -5..=-3 {
            for gx in -8..=-6 {
                col.set_tile(IVec2::new(gx, gy), 8).expect(FRESH_LAYER);
            }
        }
    }

    let mut hall = PlaceEntityCommand::from_prefab("prop.cottage", [-64.0, -128.0]);
    let _ = hall.apply(&mut doc, registry, prefabs);
    if let Some(hid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&hid)
    {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Training Pavilion" }),
        );
    }

    let mut ring_post = PlaceEntityCommand::from_prefab("prop.signpost", [-32.0, -32.0]);
    let _ = ring_post.apply(&mut doc, registry, prefabs);
    let ring_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("practice ring post placed");
    if let Some(rec) = doc.entities.get_mut(&ring_id) {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Practice Ring Post" }),
        );
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "signpost",
                "solid": true,
                "caption": "Village Practice Ring: prep check, two bouts, safe exit."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/practice_trial.pscript" }),
        );
    }

    let mut marker = PlaceEntityCommand::from_prefab("prop.waystone", [96.0, -32.0]);
    let _ = marker.apply(&mut doc, registry, prefabs);
    if let Some(mid) = doc.entities.keys().next_back().copied()
        && let Some(rec) = doc.entities.get_mut(&mid)
    {
        rec.components.insert(
            "engine.name".to_owned(),
            json!({ "value": "Ring Boundary Stone" }),
        );
        rec.components.insert(
            "sample.prop".to_owned(),
            json!({
                "sprite_kind": "waystone",
                "solid": true,
                "caption": "Practice ring boundary marker."
            }),
        );
    }

    let mut coach = PlaceEntityCommand::from_prefab("npc.ranger", [160.0, 32.0]);
    let _ = coach.apply(&mut doc, registry, prefabs);
    let coach_id = doc
        .entities
        .keys()
        .next_back()
        .copied()
        .expect("ring coach placed");
    if let Some(rec) = doc.entities.get_mut(&coach_id) {
        rec.components
            .insert("engine.name".to_owned(), json!({ "value": "Ring Coach" }));
        rec.components.insert(
            "sample.npc".to_owned(),
            json!({
                "display_name": "Ring Coach",
                "walk_speed": 0.0,
                "patrol_mode": "idle",
                "patrol_span_tiles": 1,
                "greeting": "Check the ring post when your squad and pack are ready."
            }),
        );
        rec.components.insert(
            "patina.behavior".to_owned(),
            json!({ "asset": "behaviors/guide.pscript" }),
        );
    }

    let mut spawn = PlaceEntityCommand::from_prefab("player.spawn", [-32.0, 64.0]);
    let _ = spawn.apply(&mut doc, registry, prefabs);

    for pos in [[-256.0, 128.0], [224.0, 128.0], [256.0, -160.0]] {
        let mut tree = PlaceEntityCommand::from_prefab("prop.oak_tree", pos);
        let _ = tree.apply(&mut doc, registry, prefabs);
    }

    (doc, ring_id, coach_id)
}
