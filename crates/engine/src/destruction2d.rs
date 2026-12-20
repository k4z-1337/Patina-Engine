//! Side-view destruction in a game: the runtime Studio's Play and MCP's `debug_session` run,
//! drawn with the game's own art.
//!
//! Add [`DynamicsPlugin`](crate::dynamics::DynamicsPlugin), then
//! [`Destruction2dPlugin`](crate::destruction2d::Destruction2dPlugin), then
//! [`DestructionSpritesPlugin`](crate::destruction2d::DestructionSpritesPlugin).
//! After instantiating the scene, call [`start`](crate::destruction2d::start). Each
//! destructible's sprite is then drawn piece by piece: every standing piece, falling section
//! and piece of rubble is a crop of that sprite, at the solver's pose, lowered as its joint
//! sags. Drawing never feeds the simulation.
use crate::assets::{AssetServer, ImageAsset};
use crate::core::{App, Entity, Plugin, RenderLayer, Resources, Stage, Transform, World};
use crate::dynamics::DynamicsWorld;
use crate::render::{Sprite, SpriteRect};
use engine_destruction::{Issue, PieceId, StructureId};
use engine_destruction_2d::art::MAX_ART_SIDE;
pub use engine_destruction_2d::runtime::{
    Destruction2d, Destruction2dPlugin, DestructionEvents, DestructionSave, MAX_SCRIPT_HIT_J,
    MAX_SCRIPT_HIT_PX, MAX_SCRIPT_HITS_PER_TICK, ScriptHit, Skipped, StructureSummary,
    land_script_hits,
};
pub use engine_destruction_2d::{DrawBody, PieceState};
pub use engine_scene::destruction::{MAX_STRUCTURE_BYTES, StructureFiles};
use glam::{Vec2, Vec3};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The source art of each standing destructible, and the piece sprites drawn from it.
#[derive(Default)]
pub struct DestructionSprites {
    sources: BTreeMap<StructureId, Source>,
    drawn: BTreeMap<(StructureId, PieceId), Entity>,
    /// Destructibles whose art cannot be cut, so they are never taken.
    refused: BTreeSet<StructureId>,
    /// Destructibles whose art cannot be cut into pieces (rotated, scaled or flipped
    /// sprites); they keep their whole sprite and are simulated as usual.
    pub issues: Vec<Issue>,
}

struct Source {
    sprite: Sprite,
    /// The sprite's frame in its image: `source_rect`, or the whole image.
    frame: SpriteRect,
    z: f32,
    layer: Option<RenderLayer>,
}

impl DestructionSprites {
    /// Piece sprites drawn now, by structure and piece.
    #[must_use]
    pub fn drawn(&self) -> &BTreeMap<(StructureId, PieceId), Entity> {
        &self.drawn
    }
}

/// Start destruction for an instantiated scene ([`engine_destruction_2d::runtime::start`])
/// and take each standing destructible's sprite to draw it piece by piece. `ids` maps scene
/// entity IDs to live entities, as instantiating gives it. A destructible whose image has not
/// loaded yet is reported as `destruction.sprite_not_loaded`; a game that starts destruction
/// before its art arrives calls [`take_loaded_art`] until nothing waits.
pub fn start(
    world: &mut World,
    res: &mut Resources,
    ids: &BTreeMap<u64, Entity>,
    root: Option<&Path>,
) -> Result<Vec<Skipped>, Issue> {
    start_from(world, res, ids, StructureFiles::Project(root))
}

/// [`start`], reading cooked structure files from `files`: the project, or the files an
/// exported game carries ([`StructureFiles::Carried`]).
pub fn start_from(
    world: &mut World,
    res: &mut Resources,
    ids: &BTreeMap<u64, Entity>,
    files: StructureFiles<'_>,
) -> Result<Vec<Skipped>, Issue> {
    let skipped = engine_destruction_2d::runtime::start_from(world, res, ids, files)?;
    let mut sprites = DestructionSprites::default();
    for id in take_art(world, res, &mut sprites, ids) {
        sprites.issues.push(Issue {
            code: "destruction.sprite_not_loaded",
            path: format!("entities[{id}].engine.sprite.image"),
            expected: "an image loaded before destruction starts".into(),
            got: "no image yet".into(),
            hint: "Start destruction once the destructible's image has loaded, or call take_loaded_art when it has.".into(),
        });
    }
    res.insert(sprites);
    Ok(skipped)
}

/// Take the sprite of each standing destructible that [`start`] could not take because its
/// art had not loaded (no sprite yet, or its image still loading), so it is drawn piece by
/// piece from now on. Returns how many standing destructibles still wait for their art.
/// Only drawing changes: the simulation, and every digest, is the same whenever art arrives.
pub fn take_loaded_art(world: &mut World, res: &mut Resources, ids: &BTreeMap<u64, Entity>) -> u32 {
    let Some(mut sprites) = res.remove::<DestructionSprites>() else {
        return 0;
    };
    let waiting = take_art(world, res, &mut sprites, ids);
    // Those drawn now no longer wait for their image.
    sprites.issues.retain(|i| {
        i.code != "destruction.sprite_not_loaded"
            || waiting
                .iter()
                .any(|id| i.path == format!("entities[{id}].engine.sprite.image"))
    });
    res.insert(sprites);
    u32::try_from(waiting.len()).unwrap_or(u32::MAX)
}

/// Take the art of each standing destructible in `ids` not yet drawn or refused, into
/// `sprites`. Returns the scene IDs of those whose art has not loaded yet.
fn take_art(
    world: &mut World,
    res: &Resources,
    sprites: &mut DestructionSprites,
    ids: &BTreeMap<u64, Entity>,
) -> Vec<u64> {
    let mut waiting = Vec::new();
    for (&id, &e) in ids {
        let structure = StructureId(id);
        let standing = res
            .get::<Destruction2d>()
            .is_some_and(|d| d.view(structure).is_some());
        if !standing
            || sprites.sources.contains_key(&structure)
            || sprites.refused.contains(&structure)
        {
            continue;
        }
        let sprite = world.get::<&Sprite>(e).ok().map(|s| (*s).clone());
        let Some(tf) = world.get::<&Transform>(e).ok().map(|t| *t) else {
            continue;
        };
        let Some(sprite) = sprite else {
            // No sprite yet: its art (a sprite source) may still be loading.
            waiting.push(id);
            continue;
        };
        let uncut =
            tf.rotation_2d() != 0.0 || tf.scale != Vec3::ONE || sprite.flip_x || sprite.flip_y;
        if uncut {
            sprites.refused.insert(structure);
            sprites.issues.push(Issue {
                code: "destruction.sprite_not_cut",
                path: format!("entities[{id}].engine.sprite"),
                expected: "an unrotated, unscaled, unflipped sprite".into(),
                got: format!(
                    "rotation {} rad, scale {:?}, flip ({}, {})",
                    tf.rotation_2d(),
                    tf.scale,
                    sprite.flip_x,
                    sprite.flip_y
                ),
                hint: "Author the art upright at scale 1; the whole sprite stays drawn.".into(),
            });
            continue;
        }
        let frame = match sprite.source_rect {
            Some(r) => r,
            None => {
                let Some(image) = res
                    .get::<AssetServer>()
                    .and_then(|a| a.get::<ImageAsset>(&sprite.image))
                else {
                    waiting.push(id);
                    continue;
                };
                SpriteRect {
                    x: 0,
                    y: 0,
                    width: image.width,
                    height: image.height,
                }
            }
        };
        if frame.width > MAX_ART_SIDE || frame.height > MAX_ART_SIDE {
            sprites.refused.insert(structure);
            sprites.issues.push(Issue {
                code: "destruction.sprite_not_cut",
                path: format!("entities[{id}].engine.sprite.source_rect"),
                expected: format!("a frame at most {MAX_ART_SIDE} pixels a side"),
                got: format!("{} by {}", frame.width, frame.height),
                hint: "Use smaller art; the whole sprite stays drawn.".into(),
            });
            continue;
        }
        let layer = world.get::<&RenderLayer>(e).ok().map(|l| *l);
        // From now on the destructible is drawn piece by piece.
        let _ = world.remove_one::<Sprite>(e);
        sprites.sources.insert(
            structure,
            Source {
                sprite,
                frame,
                z: tf.position.z,
                layer,
            },
        );
    }
    waiting
}

/// Where a game keeps destruction in its save's game state (`engine_save`'s
/// `WorldSnapshot::state`), as the text [`save`] returns.
pub const SAVE_KEY: &str = "engine.destruction_2d";

/// Destruction as it is now, as text for a game save: the runtime record
/// ([`DestructionSave`], `PDR1`) in lowercase hex. `None` when destruction is not running.
pub fn save(res: &Resources) -> Result<Option<String>, Issue> {
    let (Some(d), Some(sim)) = (res.get::<Destruction2d>(), res.get::<DynamicsWorld>()) else {
        return Ok(None);
    };
    let bytes = d.save(sim)?.encode()?;
    let mut text = String::with_capacity(bytes.len().saturating_mul(2));
    for b in bytes {
        text.push(char::from(HEX[usize::from(b >> 4)]));
        text.push(char::from(HEX[usize::from(b & 0xf)]));
    }
    Ok(Some(text))
}

const HEX: &[u8; 16] = b"0123456789abcdef";

fn bad_text(expected: &str, got: String) -> Issue {
    Issue {
        code: "destruction.bad_save",
        path: SAVE_KEY.into(),
        expected: expected.into(),
        got,
        hint: "Pass the text destruction2d::save wrote, unchanged.".into(),
    }
}

/// Load text [`save`] wrote into destruction freshly [`start`]ed on the same scene, before
/// its first tick. Refused, changing nothing, as [`Destruction2d::restore`] refuses, for
/// text that is not lowercase hex, or without a running destruction
/// (`destruction.no_dynamics`). Characters collide with the loaded pieces at once, and the
/// pieces are drawn where they were saved from the next frame.
pub fn load(res: &mut Resources, text: &str) -> Result<(), Issue> {
    if !text.len().is_multiple_of(2) {
        return Err(bad_text(
            "an even number of hex digits",
            format!("{} characters", text.len()),
        ));
    }
    let digit = |c: u8| HEX.iter().position(|h| *h == c);
    let mut bytes = Vec::with_capacity(text.len() / 2);
    for (i, pair) in text.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let (Some(hi), Some(lo)) = (digit(pair[0]), digit(pair[1])) else {
            return Err(bad_text(
                "lowercase hex digits",
                format!("{:?} at byte {i}", String::from_utf8_lossy(pair)),
            ));
        };
        // Both digits are below 16.
        bytes.push(u8::try_from(hi * 16 + lo).map_err(|_| bad_text("hex", String::new()))?);
    }
    let record = DestructionSave::decode(&bytes)?;
    let running = res.contains::<DynamicsWorld>() && res.contains::<Destruction2d>();
    let (true, Some(mut sim), Some(mut d)) = (
        running,
        running.then(|| res.remove::<DynamicsWorld>()).flatten(),
        running.then(|| res.remove::<Destruction2d>()).flatten(),
    ) else {
        return Err(Issue {
            code: "destruction.no_dynamics",
            path: "resources.Destruction2d".into(),
            expected: "destruction started with destruction2d::start".into(),
            got: "no running destruction".into(),
            hint: "Start destruction after the scene loads, then load the save.".into(),
        });
    };
    let out = d.restore(&mut sim, &record);
    res.insert(sim);
    res.insert(d);
    out?;
    engine_destruction_2d::runtime::publish_collision(res)
}

/// Draws destruction bodies each frame from the solver's poses ([`sync_destruction_sprites`]).
#[derive(Debug, Default, Clone, Copy)]
pub struct DestructionSpritesPlugin;

impl Plugin for DestructionSpritesPlugin {
    fn build(&self, app: &mut App) {
        app.add_named_system(
            Stage::Update,
            "destruction.sprites",
            sync_destruction_sprites,
        );
    }
}

/// Draw every destruction body: spawn, move or remove one sprite per piece so each is where
/// the solver has it.
pub fn sync_destruction_sprites(world: &mut World, res: &mut Resources) {
    let (Some(d), Some(sim)) = (res.get::<Destruction2d>(), res.get::<DynamicsWorld>()) else {
        return;
    };
    let Some(sprites) = res.get::<DestructionSprites>() else {
        return;
    };
    let mut want = Vec::with_capacity(sprites.drawn.len());
    for (&structure, source) in &sprites.sources {
        let Some(view) = d.view(structure) else {
            continue;
        };
        let quads = view.art_quads(
            &d.bodies_of(structure, sim),
            [source.frame.width, source.frame.height],
            source.sprite.pivot.to_array(),
        );
        for q in quads {
            // The frame is within its image, so its corner plus the crop's offset fits.
            let (Some(x), Some(y)) = (
                source.frame.x.checked_add(q.src[0]),
                source.frame.y.checked_add(q.src[1]),
            ) else {
                continue;
            };
            let mut sprite = source.sprite.clone();
            sprite.source_rect = Some(SpriteRect {
                x,
                y,
                width: q.src[2],
                height: q.src[3],
            });
            sprite.pivot = Vec2::from(q.half);
            let tf = Transform::from_xyz(q.centre[0], q.centre[1], source.z)
                .with_rotation_2d(q.rotation);
            want.push(((structure, q.piece), (sprite, tf, source.layer)));
        }
    }
    // Sources and art_quads are already in (structure, piece) order. Moving
    // pieces usually keep their IDs, so walk the two sequences together and
    // only build a lookup table when the set of live entities changes.
    if sprites.drawn.len() == want.len()
        && sprites
            .drawn
            .iter()
            .zip(&want)
            .all(|((key, &e), (next, _))| key == next && world.contains(e))
    {
        for (&e, (_, (sprite, tf, _))) in sprites.drawn.values().zip(want) {
            update_piece(world, e, sprite, tf);
        }
        return;
    }
    let want: BTreeMap<_, _> = want.into_iter().collect();
    let Some(mut sprites) = res.remove::<DestructionSprites>() else {
        return;
    };
    let gone: Vec<_> = sprites
        .drawn
        .keys()
        .filter(|k| !want.contains_key(k))
        .copied()
        .collect();
    for k in gone {
        if let Some(e) = sprites.drawn.remove(&k) {
            let _ = world.despawn(e);
        }
    }
    for (k, (sprite, tf, layer)) in want {
        match sprites.drawn.get(&k) {
            Some(&e) if world.contains(e) => {
                update_piece(world, e, sprite, tf);
            }
            _ => {
                let e = match layer {
                    Some(l) => world.spawn((sprite, tf, l)),
                    None => world.spawn((sprite, tf)),
                };
                sprites.drawn.insert(k, e);
            }
        }
    }
    res.insert(sprites);
}

fn update_piece(world: &mut World, e: Entity, sprite: Sprite, tf: Transform) {
    if let Ok((s, t)) = world.query_one_mut::<(Option<&mut Sprite>, Option<&mut Transform>)>(e) {
        if let Some(s) = s {
            *s = sprite;
        }
        if let Some(t) = t {
            *t = tf;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::Settings;
    use crate::scene_sdk::{ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument};

    fn wall(rotation: f32) -> (World, Resources, BTreeMap<u64, Entity>, Entity) {
        let mut doc = SceneDocument::new_template("wall", 16);
        let id = doc.allocate_entity_id();
        let mut components = BTreeMap::new();
        components.insert(
            "engine.transform".to_owned(),
            serde_json::json!({"xy": [160.0, 160.0], "rotation_deg": rotation}),
        );
        components.insert(
            "engine.destructible".to_owned(),
            serde_json::json!({"preset":"structural","material":"brick","structure":"",
                "recipe":{"shape":"brick_wall","size_m":[2.0,1.0,0.2],"brick_m":[0.5,0.25]}}),
        );
        doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components,
            },
        );
        let mut world = World::new();
        let mut res = Resources::default();
        let map = doc
            .instantiate(
                &mut world,
                &ComponentRegistry::with_engine_defaults(),
                &PrefabRegistry::default(),
            )
            .unwrap();
        let e = map.scene_to_ecs[&id];
        let mut assets = AssetServer::default();
        let image = assets.insert(ImageAsset {
            width: 64,
            height: 32,
            rgba8: vec![255; 64 * 32 * 4],
        });
        world
            .insert_one(e, Sprite::new(image).with_pivot(Vec2::new(32.0, 32.0)))
            .unwrap();
        res.insert(assets);
        res.insert(DynamicsWorld::new(Settings::default()).unwrap());
        let ids = map.scene_to_ecs.iter().map(|(k, v)| (k.0, *v)).collect();
        (world, res, ids, e)
    }

    #[test]
    fn syncing_the_same_pieces_refreshes_art_and_pose_and_replaces_only_missing_entities() {
        let (mut world, mut res, ids, _) = wall(0.0);
        start(&mut world, &mut res, &ids, None).unwrap();
        sync_destruction_sprites(&mut world, &mut res);
        let drawn = res.get::<DestructionSprites>().unwrap().drawn().clone();
        let (&piece, &e) = drawn.first_key_value().unwrap();
        let pose = *world.get::<&Transform>(e).unwrap();
        let crop = world.get::<&Sprite>(e).unwrap().source_rect.unwrap();
        world.get::<&mut Transform>(e).unwrap().position.x += 1.0;
        world.get::<&mut Sprite>(e).unwrap().source_rect = None;
        sync_destruction_sprites(&mut world, &mut res);
        assert_eq!(&drawn, res.get::<DestructionSprites>().unwrap().drawn());
        assert_eq!(*world.get::<&Transform>(e).unwrap(), pose);
        assert_eq!(world.get::<&Sprite>(e).unwrap().source_rect, Some(crop));

        world.despawn(e).unwrap();
        sync_destruction_sprites(&mut world, &mut res);
        let repaired = res.get::<DestructionSprites>().unwrap().drawn();
        assert_eq!(repaired.len(), drawn.len());
        for (key, previous) in drawn {
            if key == piece {
                assert_ne!(repaired[&key], previous);
                assert_eq!(*world.get::<&Transform>(repaired[&key]).unwrap(), pose);
            } else {
                assert_eq!(repaired[&key], previous);
            }
        }
    }

    #[test]
    fn an_upright_destructible_is_drawn_piece_by_piece_and_a_rotated_one_keeps_its_sprite() {
        let (mut world, mut res, ids, e) = wall(0.0);
        assert!(start(&mut world, &mut res, &ids, None).unwrap().is_empty());
        assert!(world.get::<&Sprite>(e).is_err(), "pieces draw it now");
        sync_destruction_sprites(&mut world, &mut res);
        let sprites = res.get::<DestructionSprites>().unwrap();
        let pieces = res.get::<Destruction2d>().unwrap().summary()[0].intact;
        assert_eq!(u32::try_from(sprites.drawn().len()).unwrap(), pieces);
        assert!(sprites.issues.is_empty());

        let (mut world, mut res, ids, e) = wall(30.0);
        assert!(start(&mut world, &mut res, &ids, None).unwrap().is_empty());
        let sprites = res.get::<DestructionSprites>().unwrap();
        assert_eq!(sprites.issues.len(), 1);
        assert_eq!(sprites.issues[0].code, "destruction.sprite_not_cut");
        assert!(
            world.get::<&Sprite>(e).is_ok(),
            "the whole sprite stays drawn"
        );
        sync_destruction_sprites(&mut world, &mut res);
        assert!(res.get::<DestructionSprites>().unwrap().drawn().is_empty());
    }

    #[test]
    fn save_text_is_hex_of_the_record_and_bad_text_is_refused() {
        let (mut world, mut res, ids, _) = wall(0.0);
        assert_eq!(save(&res).unwrap(), None, "nothing running yet");
        let err = load(&mut res, "").unwrap_err();
        assert_eq!(err.code, "destruction.bad_save");
        start(&mut world, &mut res, &ids, None).unwrap();
        let text = save(&res).unwrap().unwrap();
        assert!(text.starts_with("5044523102"), "PDR1 version 2: {text}");
        for (bad, got) in [
            (&text[1..], "characters"),
            (&text.to_uppercase()[..], "at byte"),
            ("zz", "at byte 0"),
        ] {
            let err = load(&mut res, bad).unwrap_err();
            assert_eq!(err.code, "destruction.bad_save");
            assert!(err.got.contains(got), "{err:?}");
        }
        load(&mut res, &text).unwrap();
        // Without a running destruction, nothing to load into, and nothing is lost.
        let mut res = Resources::default();
        res.insert(DynamicsWorld::new(Settings::default()).unwrap());
        let err = load(&mut res, &text).unwrap_err();
        assert_eq!(err.code, "destruction.no_dynamics");
        assert!(res.contains::<DynamicsWorld>());
    }

    /// The text rides in a game save's state through `engine_save`'s archive bytes.
    #[cfg(feature = "save")]
    #[test]
    fn save_text_round_trips_through_an_engine_save_archive() {
        use engine_save::{SaveArchive, SaveHeader, WorldSnapshot};
        let (mut world, mut res, ids, _) = wall(0.0);
        start(&mut world, &mut res, &ids, None).unwrap();
        let structure = StructureId(*ids.keys().next().unwrap());
        res.get_mut::<Destruction2d>()
            .unwrap()
            .hit(
                structure,
                engine_destruction::journal::DamageKind::Explosive,
                60_000.0,
                [140.0, 150.0],
                1,
            )
            .unwrap();
        for _ in 0..10 {
            res.get_mut::<DynamicsWorld>().unwrap().step();
            engine_destruction_2d::runtime::step_destruction(&mut world, &mut res);
        }
        let text = save(&res).unwrap().unwrap();
        let archive = SaveArchive {
            header: SaveHeader {
                game_id: "breaking-wall".into(),
                game_version: "1".into(),
                schema_version: 1,
                label: "mid-blast".into(),
                saved_unix_seconds: 0,
            },
            world: WorldSnapshot {
                ticks: 10,
                active_area: "yard".into(),
                state: serde_json::json!({ SAVE_KEY: text }),
                areas: Default::default(),
            },
            thumbnail: None,
        };
        let back = SaveArchive::decode(&archive.encode().unwrap()).unwrap();
        let loaded = back.world.state[SAVE_KEY].as_str().unwrap();
        let (mut world, mut res2, ids, _) = wall(0.0);
        start(&mut world, &mut res2, &ids, None).unwrap();
        load(&mut res2, loaded).unwrap();
        assert_eq!(save(&res2).unwrap().unwrap(), text);
        let summary = |r: &Resources| r.get::<Destruction2d>().unwrap().summary();
        assert_eq!(summary(&res2), summary(&res));
    }

    /// A game that stands its destructibles before their art arrives draws them once it does,
    /// and simulates exactly as one that waited: drawing never feeds the simulation.
    #[test]
    fn art_that_arrives_after_destruction_starts_is_drawn_without_changing_the_simulation() {
        let run = |late: bool| {
            let (mut world, mut res, ids, e) = wall(0.0);
            let sprite = world.remove_one::<Sprite>(e).unwrap();
            if !late {
                world.insert_one(e, sprite.clone()).unwrap();
            }
            assert!(start(&mut world, &mut res, &ids, None).unwrap().is_empty());
            if late {
                // No sprite yet: nothing is drawn and it waits.
                assert_eq!(take_loaded_art(&mut world, &mut res, &ids), 1);
                sync_destruction_sprites(&mut world, &mut res);
                assert!(res.get::<DestructionSprites>().unwrap().drawn().is_empty());
            }
            let structure = StructureId(*ids.keys().next().unwrap());
            res.get_mut::<Destruction2d>()
                .unwrap()
                .hit(
                    structure,
                    engine_destruction::journal::DamageKind::Explosive,
                    60_000.0,
                    [140.0, 150.0],
                    1,
                )
                .unwrap();
            for tick in 0..120 {
                if late && tick == 30 {
                    // The art arrives mid-collapse.
                    world.insert_one(e, sprite.clone()).unwrap();
                    assert_eq!(take_loaded_art(&mut world, &mut res, &ids), 0);
                    assert!(world.get::<&Sprite>(e).is_err(), "pieces draw it now");
                }
                res.get_mut::<DynamicsWorld>().unwrap().step();
                engine_destruction_2d::runtime::step_destruction(&mut world, &mut res);
                sync_destruction_sprites(&mut world, &mut res);
            }
            let sprites = res.get::<DestructionSprites>().unwrap();
            assert!(sprites.issues.is_empty(), "{:?}", sprites.issues);
            let drawn = sprites.drawn().len();
            let d = res.get::<Destruction2d>().unwrap();
            (
                d.digest(res.get::<DynamicsWorld>().unwrap()),
                d.summary(),
                drawn,
            )
        };
        let (waited, late) = (run(false), run(true));
        assert_eq!(late, waited);
        assert!(waited.2 > 0);
        // An image still loading waits too, and is reported until it loads.
        let (mut world, mut res, ids, e) = wall(0.0);
        let mut sprite = world.remove_one::<Sprite>(e).unwrap();
        sprite.image = res
            .get_mut::<AssetServer>()
            .unwrap()
            .load_image("later.png");
        world.insert_one(e, sprite).unwrap();
        start(&mut world, &mut res, &ids, None).unwrap();
        let sprites = res.get::<DestructionSprites>().unwrap();
        assert_eq!(sprites.issues[0].code, "destruction.sprite_not_loaded");
        assert_eq!(take_loaded_art(&mut world, &mut res, &ids), 1);
        assert_eq!(res.get::<DestructionSprites>().unwrap().issues.len(), 1);
    }

    /// An exported game stands a cooked structure file from the bytes it carries exactly as
    /// Studio and MCP stand it from the project, and without them it does not stand.
    #[test]
    fn a_carried_structure_file_stands_as_the_project_file_does() {
        let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/destruction");
        let rel = "dollhouse.structure.json";
        let run = |files: StructureFiles<'_>| {
            let (mut world, mut res, ids, e) = wall(0.0);
            world
                .insert_one(
                    e,
                    engine_scene::destruction::Destructible {
                        structure: rel.into(),
                        recipe: None,
                        ..serde_json::from_value(serde_json::json!({})).unwrap()
                    },
                )
                .unwrap();
            let skipped = start_from(&mut world, &mut res, &ids, files).unwrap();
            let structure = StructureId(*ids.keys().next().unwrap());
            let mut broke = false;
            if let Some(d) = res.get_mut::<Destruction2d>()
                && d.view(structure).is_some()
            {
                broke = d
                    .hit(
                        structure,
                        engine_destruction::journal::DamageKind::Explosive,
                        60_000.0,
                        [230.0, 150.0],
                        1,
                    )
                    .unwrap()
                    .iter()
                    .any(|e| {
                        matches!(
                            e,
                            engine_destruction::journal::JournalEvent::BondBroken { .. }
                        )
                    });
            }
            for _ in 0..120 {
                res.get_mut::<DynamicsWorld>().unwrap().step();
                engine_destruction_2d::runtime::step_destruction(&mut world, &mut res);
            }
            let d = res.get::<Destruction2d>().unwrap();
            (
                broke,
                skipped.iter().map(|k| k.code).collect::<Vec<_>>(),
                d.digest(res.get::<DynamicsWorld>().unwrap()),
                d.summary(),
            )
        };
        let project = run(StructureFiles::Project(Some(&testdata)));
        let carried =
            BTreeMap::from([(rel.to_owned(), std::fs::read(testdata.join(rel)).unwrap())]);
        assert_eq!(run(StructureFiles::Carried(&carried)), project);
        // It stood, the hit broke bonds, and pieces are still standing.
        assert!(
            project.0 && project.1.is_empty() && project.3[0].intact > 0,
            "{project:?}"
        );
        // Not carried: it does not stand, and says why.
        let (_, skipped, _, summary) = run(StructureFiles::Carried(&BTreeMap::new()));
        assert_eq!(skipped, ["destruction.structure_missing"]);
        assert!(summary.is_empty());
    }

    #[test]
    fn starting_without_dynamics_is_refused() {
        let (mut world, mut res, ids, _) = wall(0.0);
        res.remove::<DynamicsWorld>();
        let err = start(&mut world, &mut res, &ids, None).unwrap_err();
        assert_eq!(err.code, "destruction.no_dynamics");
    }
}
