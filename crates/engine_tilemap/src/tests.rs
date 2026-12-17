//! Fixture-based tests: LDtk parsing, queries, chunking, animation and the depth sort.

use super::*;
use engine_assets::ImageAsset;
use engine_core::{AppConfig, Color, RenderLayer, YSort};
use engine_render::{ExtractedSprite, SpriteRect, SpriteSortKey};
use glam::{IVec2, Mat2, UVec2, Vec3};

const FIXTURE: &str = include_str!("../tests/fixtures/small.ldtk");

fn project() -> LdtkProject {
    LdtkProject::from_json(FIXTURE, "maps").unwrap()
}

#[test]
fn parses_levels_layers_tiles_and_offsets() {
    let p = project();
    assert_eq!(p.json_version, "1.5.3");
    assert_eq!(p.worlds.len(), 1);
    assert_eq!(p.levels().count(), 2);
    let level = p.level("Level_0").unwrap();
    assert_eq!(level.world_position, IVec2::new(-16, -8));
    assert_eq!(level.size, UVec2::new(32, 24));
    assert_eq!(level.bg_color.as_deref(), Some("#202830"));
    assert_eq!(
        level.field("music").and_then(FieldValue::as_str),
        Some("calm")
    );

    let kinds: Vec<_> = level.layers.iter().map(|l| l.kind).collect();
    assert_eq!(
        kinds,
        vec![
            LayerKind::Entities,
            LayerKind::Tiles,
            LayerKind::IntGrid,
            LayerKind::Tiles
        ]
    );

    // Layer offsets: the half-tile "Tufts" layer starts at (-12, -4).
    let tufts = level.layer("Tufts").unwrap();
    assert_eq!(tufts.px_total_offset, IVec2::new(4, 4));
    assert_eq!(tufts.origin, Vec2::new(-12.0, -4.0));
    assert_eq!(tufts.tiles[1].px, IVec2::new(16, 8));
    assert!(tufts.tiles[1].flip_x && !tufts.tiles[1].flip_y);

    // Auto-layer tiles of an IntGrid layer, with the vertical and double flip bits.
    let collision = level.layer("Collision").unwrap();
    assert_eq!(collision.tileset_uid, Some(1));
    assert_eq!(collision.opacity, 0.5);
    let flips: Vec<_> = collision
        .tiles
        .iter()
        .map(|t| (t.flip_x, t.flip_y))
        .collect();
    assert_eq!(flips, vec![(false, true), (true, true)]);

    let ground = level.layer("Ground").unwrap();
    assert_eq!(ground.tiles.len(), 12);
    assert_eq!(ground.tiles[5].src, UVec2::new(16, 0));
    assert_eq!(ground.tiles[5].tile_id, 2);
    assert_eq!(ground.tiles[0].alpha, 1.0);

    // Tileset: custom data, enum tags, tile rects.
    let tileset = p.tileset(1).unwrap();
    assert_eq!(p.tileset_named("Terrain").unwrap().uid, 1);
    assert_eq!(tileset.rel_path.as_deref(), Some("terrain.png"));
    assert_eq!((tileset.tile_grid_size, tileset.columns), (8, 4));
    assert_eq!(tileset.custom_data(2), Some(r#"{"solid": true}"#));
    assert!(tileset.has_enum_tag(6, "Water"));
    assert!(tileset.has_enum_tag(3, "Grass"));
    assert!(tileset.enum_tags(2).is_empty());
    assert_eq!(tileset.tile_rect(5), SpriteRect::new(8, 8, 8, 8));
    let water = TileAnimationSchema::default()
        .parse(tileset.custom_data(4).unwrap())
        .unwrap();
    assert_eq!(water.frames, vec![4, 5, 6, 7]);

    let names = &p.layer_def("Collision").unwrap().int_grid_values;
    assert_eq!(names[1].identifier.as_deref(), Some("water"));
}

#[test]
fn entities_and_typed_fields() {
    let p = project();
    assert_eq!(p.entities().count(), 2);
    let (level, hero) = p.entities_named("Hero").next().unwrap();
    assert_eq!(level.identifier, "Level_0");
    assert_eq!(hero.grid, IVec2::new(1, 2));
    assert_eq!(hero.world, Vec2::new(-4.0, 16.0));
    assert_eq!(hero.world_top_left(), Vec2::new(-8.0, 0.0));
    assert_eq!(hero.size, UVec2::new(8, 16));
    assert_eq!(hero.tags, vec!["actor".to_owned()]);

    assert_eq!(
        hero.field("name").and_then(FieldValue::as_str),
        Some("hero")
    );
    assert_eq!(hero.field("hp").and_then(FieldValue::as_int), Some(3));
    assert_eq!(
        hero.field("speed").and_then(FieldValue::as_float),
        Some(1.5)
    );
    assert_eq!(
        hero.field("brave").and_then(FieldValue::as_bool),
        Some(true)
    );
    assert_eq!(hero.field("kind"), Some(&FieldValue::Enum("Fast".into())));
    assert_eq!(
        hero.field("tint"),
        Some(&FieldValue::Color("#FF0000".into()))
    );
    assert_eq!(hero.field("nickname"), Some(&FieldValue::Null));
    let path: Vec<IVec2> = hero
        .field("path")
        .and_then(FieldValue::as_array)
        .unwrap()
        .iter()
        .filter_map(FieldValue::as_point)
        .collect();
    assert_eq!(path, vec![IVec2::ZERO, IVec2::new(3, 0), IVec2::new(3, 2)]);
    match hero.field("friend") {
        Some(FieldValue::EntityRef { entity_iid, .. }) => {
            assert_eq!(entity_iid, "e2000000-0000-0000-0000-000000000000");
        }
        other => panic!("{other:?}"),
    }
    match hero.field("icon") {
        Some(FieldValue::Tile(t)) => assert_eq!(t.rect, SpriteRect::new(8, 0, 8, 8)),
        other => panic!("{other:?}"),
    }
    let (_, chest) = p.entities_named("Chest").next().unwrap();
    assert_eq!(chest.tile.unwrap().rect, SpriteRect::new(16, 0, 8, 8));
    assert_eq!(chest.world, Vec2::new(8.0, -8.0));
}

#[test]
fn world_to_tile_and_int_grid_queries_handle_negative_coordinates() {
    let p = project();
    let collision = p.level("Level_0").unwrap().layer("Collision").unwrap();
    // The level starts at world (-16, -8).
    assert_eq!(collision.world_to_tile(Vec2::new(-16.0, -8.0)), IVec2::ZERO);
    assert_eq!(
        collision.world_to_tile(Vec2::new(-16.5, -8.0)),
        IVec2::new(-1, 0)
    );
    assert_eq!(
        collision.world_to_tile(Vec2::new(-17.0, -9.0)),
        IVec2::new(-1, -1)
    );
    assert_eq!(
        collision.world_to_tile(Vec2::new(-40.0, -30.0)),
        IVec2::new(-3, -3)
    );
    assert_eq!(
        collision.world_to_tile(Vec2::new(15.9, 15.9)),
        IVec2::new(3, 2)
    );
    assert_eq!(
        collision.tile_to_world(IVec2::new(-1, 2)),
        Vec2::new(-24.0, 8.0)
    );

    assert_eq!(collision.int_grid(IVec2::new(3, 0)), Some(2));
    assert_eq!(collision.int_grid(IVec2::new(1, 1)), Some(0));
    assert_eq!(collision.int_grid(IVec2::new(-1, 0)), None);
    assert_eq!(collision.int_grid(IVec2::new(4, 0)), None);
    assert_eq!(collision.int_grid_at_world(Vec2::new(-1.0, -1.0)), Some(1));
    assert_eq!(collision.int_grid_at_world(Vec2::new(-1.0, 1.0)), Some(0));

    // Project-wide lookups pick the level under the point.
    assert_eq!(p.int_grid_at("Collision", Vec2::new(-15.0, -7.0)), Some(1));
    assert_eq!(p.int_grid_at("Collision", Vec2::new(17.0, -7.0)), Some(2));
    assert_eq!(p.int_grid_at("Collision", Vec2::new(-100.0, 0.0)), None);
    assert_eq!(p.int_grid_at("Ground", Vec2::new(-15.0, -7.0)), None);
    assert_eq!(
        p.level_at(Vec2::new(20.0, -1.0)).unwrap().identifier,
        "Level_1"
    );
    assert!(p.level_at(Vec2::new(20.0, 0.0)).is_none());
}

#[test]
fn multi_world_and_linear_layouts() {
    let json = r#"{
        "jsonVersion": "1.5.3", "worldLayout": null, "defs": { "tilesets": [], "layers": [] },
        "levels": [],
        "worlds": [
            { "identifier": "Overworld", "iid": "w1", "worldLayout": "LinearHorizontal",
              "levels": [
                { "identifier": "A", "uid": 0, "worldX": -1, "worldY": -1, "pxWid": 64, "pxHei": 32, "layerInstances": [] },
                { "identifier": "B", "uid": 1, "worldX": -1, "worldY": -1, "pxWid": 48, "pxHei": 32, "layerInstances": [] }
              ] },
            { "identifier": "Caves", "iid": "w2", "worldLayout": "GridVania",
              "levels": [
                { "identifier": "C", "uid": 2, "worldX": 256, "worldY": -512, "pxWid": 16, "pxHei": 16,
                  "layerInstances": null, "externalRelPath": "caves/C.ldtkl" }
              ] }
        ]
    }"#;
    let p = LdtkProject::from_json(json, "").unwrap();
    assert_eq!(p.worlds.len(), 2);
    assert_eq!(p.worlds[1].identifier, "Caves");
    assert_eq!(p.level("A").unwrap().world_position, IVec2::ZERO);
    assert_eq!(p.level("B").unwrap().world_position, IVec2::new(64, 0));
    let c = p.level("C").unwrap();
    assert_eq!(c.world_position, IVec2::new(256, -512));
    assert_eq!(c.external_rel_path.as_deref(), Some("caves/C.ldtkl"));
    assert!(c.layers.is_empty());
    assert!(LdtkProject::from_json("{", "").is_err());
}

fn tilemap(config: TilemapConfig) -> (Tilemap, engine_assets::Handle<ImageAsset>) {
    let mut server = AssetServer::new("");
    let image = server.insert(ImageAsset::solid(32, 16, [255; 4]));
    let map = Tilemap::new(Arc::new(project()), config).with_tileset_image(1, image.clone());
    (map, image)
}

#[test]
fn chunks_cull_against_the_view() {
    let config = TilemapConfig {
        chunk_size: 2,
        ..TilemapConfig::default()
    };
    let (map, _) = tilemap(config);
    // Level_0: Ground (4 chunks of 2x2 cells), Collision auto tiles (1 chunk), Tufts (2 chunks:
    // one tile at layer px (0,0), one at (16,8)); Level_1: Ground (1 chunk).
    let per_layer: Vec<(&str, &str, usize)> = map
        .layers()
        .iter()
        .map(|l| (l.level.as_str(), l.identifier.as_str(), l.chunks.len()))
        .collect();
    assert_eq!(
        per_layer,
        vec![
            ("Level_0", "Ground", 4),
            ("Level_0", "Collision", 1),
            ("Level_0", "Tufts", 2),
            ("Level_1", "Ground", 1)
        ]
    );
    assert_eq!(map.chunk_count(), 8);
    assert_eq!(map.layers()[0].chunks[3].len(), 2); // bottom-right chunk: one row of 2 tiles
    assert_eq!(map.animation_count(), 1);

    let mut all = Vec::new();
    assert_eq!(map.extract_into(&mut all, &TileExtractParams::default()), 8);
    assert_eq!(all.len(), 12 + 2 + 2 + 2);

    // A view over the top-left 8x8 pixels of Level_0 only touches the chunks covering it.
    let bounds = ExtractedViewBounds {
        min: Vec2::new(-16.0, -8.0),
        max: Vec2::new(-8.0, 0.0),
    };
    let mut visible = Vec::new();
    let params = TileExtractParams {
        bounds: Some(bounds),
        ..TileExtractParams::default()
    };
    assert_eq!(map.extract_into(&mut visible, &params), 2); // Ground (0,0) + Tufts (0,0)
    assert_eq!(visible.len(), 4 + 1);

    // Layers can be hidden from the config, and levels selected.
    let config = TilemapConfig {
        levels: Some(vec!["Level_1".into()]),
        ..TilemapConfig::default()
    };
    let (map, _) = tilemap(config);
    assert_eq!(map.layers().len(), 1);
    let mut hidden = TileLayerSettings::ground();
    hidden.visible = false;
    let (map, _) = tilemap(TilemapConfig::default().with_layer("Ground", hidden));
    assert!(map.layers().iter().all(|l| l.identifier != "Ground"));
}

#[test]
fn extracted_tiles_keep_position_flips_opacity_and_animate() {
    let (map, image) = tilemap(TilemapConfig::default());
    let mut sprites = Vec::new();
    map.extract_into(&mut sprites, &TileExtractParams::default());
    assert!(
        sprites
            .iter()
            .all(|s| s.image == image && s.linear == Mat2::IDENTITY)
    );

    // Top-left of a sprite after the centre-pivot placement (flips keep tiles in their cell).
    let top_left = |s: &ExtractedSprite| s.translation.truncate() - s.pivot;
    let rock = sprites
        .iter()
        .find(|s| s.source_rect == Some(SpriteRect::new(16, 0, 8, 8)))
        .unwrap();
    assert_eq!(top_left(rock), Vec2::new(-8.0, 0.0));
    assert!(rock.flip_x && !rock.flip_y);
    let tuft = sprites
        .iter()
        .filter(|s| s.source_rect == Some(SpriteRect::new(24, 0, 8, 8)))
        .map(top_left)
        .collect::<Vec<_>>();
    assert_eq!(tuft, vec![Vec2::new(-12.0, -4.0), Vec2::new(4.0, 4.0)]);

    // The Collision layer's opacity (0.5) multiplies the tint alpha.
    let water_frames: Vec<SpriteRect> = (4..8)
        .map(|id| project().tileset(1).unwrap().tile_rect(id))
        .collect();
    let collision: Vec<&ExtractedSprite> = sprites.iter().filter(|s| s.tint.a == 0.5).collect();
    assert_eq!(collision.len(), 2);
    assert!(
        collision
            .iter()
            .all(|s| water_frames.contains(&s.source_rect.unwrap()))
    );

    // Animated tiles: 10 fps at 60 Hz = 6 ticks per frame; each copy has its own phase.
    let frame_of = |tick: u64, at: Vec2| -> usize {
        let mut out = Vec::new();
        let params = TileExtractParams {
            tick,
            ..TileExtractParams::default()
        };
        map.extract_into(&mut out, &params);
        let s = out
            .iter()
            .find(|s| {
                top_left(s) == at
                    && s.tint.a == 1.0
                    && water_frames.contains(&s.source_rect.unwrap())
            })
            .unwrap();
        water_frames
            .iter()
            .position(|r| Some(*r) == s.source_rect)
            .unwrap()
    };
    let a = Vec2::new(8.0, -8.0); // Ground (3, 0) of Level_0
    let b = Vec2::new(8.0, 0.0); // Ground (3, 1)
    for tick in [0u64, 7, 100] {
        assert_eq!(frame_of(tick + 6, a), (frame_of(tick, a) + 1) % 4);
        assert_eq!(frame_of(tick + 24, b), frame_of(tick, b));
    }
    let phase = |cell: IVec2| tile_phase_hash(cell.x, cell.y, 13);
    let expected = TileAnimation {
        frames: vec![4, 5, 6, 7],
        fps: 10.0,
        sync: false,
    };
    assert_eq!(
        frame_of(0, a),
        expected.frame_at(0, 60.0, phase(IVec2::new(1, -1)))
    );
    assert_eq!(
        frame_of(0, b),
        expected.frame_at(0, 60.0, phase(IVec2::new(1, 0)))
    );
}

#[test]
fn diamond_chunks_cull_in_view_space_and_keep_transformed_cell_flips() {
    use engine_render::{Camera2d, ProjectedEntity2d, extract_sprites, pack_sprite_instance};

    let (map, _) = tilemap(TilemapConfig::default());
    let mut world = World::new();
    let mut res = Resources::new();
    let mut rw = Resources::new();
    let iso = GridProjection::Isometric2to1;
    res.insert(iso);
    let mut transform =
        Transform::from_xy(1025.0, 1024.0).with_rotation_2d(std::f32::consts::FRAC_PI_2);
    transform.scale.x = 2.0;
    world.spawn((
        map,
        transform,
        ProjectedEntity2d {
            scene_id: 43,
            foot_offset: Vec2::ZERO,
        },
    ));
    let camera = world.spawn((Camera2d::new(iso.to_view(transform.xy())),));
    extract_sprites(&world, &res, &mut rw);
    extract_tilemaps(&world, &res, &mut rw);
    let sprites = &rw.get::<ExtractedSprites>().unwrap().sprites;
    // The camera is near the projected map even though it is over a thousand
    // logical pixels from its origin if compared without projection.
    assert_eq!(sprites.len(), 18);
    let rock = sprites
        .iter()
        .find(|s| s.source_rect == Some(SpriteRect::new(16, 0, 8, 8)))
        .unwrap();
    assert!(rock.flip_x);
    let quad = pack_sprite_instance(rock, UVec2::new(32, 16)).unwrap();
    // Rotate (-8,0) after doubling X, add the entity origin, then project.
    assert!(Vec2::from(quad.origin).abs_diff_eq(Vec2::new(8.5, 508.25), 0.0001));
    assert!(Vec2::from(quad.axis_x).abs_diff_eq(Vec2::new(-8.0, 4.0), 0.0001));
    assert!(Vec2::from(quad.axis_y).abs_diff_eq(Vec2::new(-4.0, -2.0), 0.0001));
    assert!(quad.uv_rect[0] > quad.uv_rect[2]);
    assert_eq!(rock.sort_key.layer(), RenderLayer::GROUND.0);
    assert!(
        rock.sort_key
            > SpriteSortKey::from_parts(RenderLayer::GROUND.0, 0.0, f32::NEG_INFINITY, i16::MAX)
    );
    world.get::<&mut Camera2d>(camera).unwrap().position = Vec2::new(4096.0, 0.0);
    extract_sprites(&world, &res, &mut rw);
    extract_tilemaps(&world, &res, &mut rw);
    assert_eq!(rw.get::<TilemapExtractStats>().unwrap().chunks, 0);
}

#[test]
fn diamond_y_sorted_tiles_and_billboards_share_projected_depth() {
    let config = TilemapConfig::default().with_layer("Tufts", TileLayerSettings::y_sorted(-4.0));
    let (map, image) = tilemap(config);
    let mut world = World::new();
    world.spawn((map,));
    world.spawn((
        engine_render::Sprite::new(image),
        Transform::from_xy(12.0, -12.0),
    ));
    let mut res = Resources::new();
    res.insert(GridProjection::Isometric2to1);
    let mut rw = Resources::new();
    engine_render::extract_sprites(&world, &res, &mut rw);
    extract_tilemaps(&world, &res, &mut rw);
    let mut actors: Vec<_> = rw
        .get::<ExtractedSprites>()
        .unwrap()
        .sprites
        .iter()
        .filter(|s| s.sort_key.layer() == RenderLayer::ACTORS.0)
        .collect();
    actors.sort_by_key(|s| s.sort_key);
    assert_eq!(actors.len(), 3);
    // Tuft cell centres are (-8,0) and (8,8). The actor at (12,-12)
    // is between them in the view despite its smaller logical Y.
    assert_eq!(actors[0].translation.y, -2.0);
    assert_eq!(actors[1].source_rect, None);
    assert_eq!(actors[2].translation.y, 4.0);
}

#[test]
fn tile_layers_interleave_with_sprites_by_elevation_and_y() {
    let config = TilemapConfig::default()
        .with_layer("Tufts", TileLayerSettings::y_sorted(0.0))
        .with_layer(
            "Collision",
            TileLayerSettings::flat(RenderLayer::ACTORS, 1.0),
        );
    let (map, image) = tilemap(config);
    let mut sprites = Vec::new();
    map.extract_into(&mut sprites, &TileExtractParams::default());

    let actor = |foot_y: f32, elevation: f32, id: u64| {
        let ysort = YSort {
            elevation,
            ..YSort::default()
        };
        ExtractedSprite {
            image: image.clone(),
            source_rect: None,
            flip_x: false,
            flip_y: false,
            tint: Color::WHITE,
            pivot: Vec2::ZERO,
            palette: None,
            translation: Vec3::new(0.0, foot_y, 0.0),
            linear: Mat2::IDENTITY,
            sort_key: SpriteSortKey::new(RenderLayer::ACTORS, Some(&ysort), foot_y),
            stable_id: id,
            mask_interaction: Default::default(),
        }
    };
    // Tuft bottoms: -4 + 8 = 4 and 4 + 8 = 12. The hero's foot is at 8: between them.
    sprites.push(actor(8.0, 0.0, 1));
    // A sprite standing on the elevated (bridge-like) Collision layer.
    sprites.push(actor(-100.0, 1.0, 2));
    sprites.sort_by(|a, b| {
        a.sort_key
            .cmp(&b.sort_key)
            .then(a.stable_id.cmp(&b.stable_id))
    });

    let label = |s: &ExtractedSprite| -> &'static str {
        match (s.stable_id, s.source_rect) {
            (1, _) => "hero",
            (2, _) => "bridge walker",
            (_, Some(r)) if r == SpriteRect::new(24, 0, 8, 8) => "tuft",
            _ if s.sort_key.layer() == RenderLayer::GROUND.0 => "ground",
            _ => "deck",
        }
    };
    let mut order: Vec<&str> = sprites.iter().map(label).collect();
    order.dedup();
    assert_eq!(
        order,
        vec!["ground", "tuft", "hero", "tuft", "deck", "bridge walker"]
    );
    let tuft_keys: Vec<SpriteSortKey> = sprites
        .iter()
        .filter(|s| label(s) == "tuft")
        .map(|s| s.sort_key)
        .collect();
    assert_eq!(
        tuft_keys,
        vec![
            SpriteSortKey::from_parts(RenderLayer::ACTORS.0, 0.0, 4.0, 0),
            SpriteSortKey::from_parts(RenderLayer::ACTORS.0, 0.0, 12.0, 0)
        ]
    );
}

#[test]
fn plugin_builds_from_a_source_and_extracts_after_the_renderer() {
    let mut app = App::new(AppConfig::default());
    let mut server = AssetServer::new("");
    let ldtk = server.insert(TilemapAsset {
        path: "maps/small.ldtk".into(),
        base_dir: "maps".into(),
        ldtk_json: FIXTURE.into(),
    });
    let image = server.insert(ImageAsset::solid(32, 16, [255; 4]));
    app.insert_resource(server);
    app.add_extract_system(engine_render::extract_sprites);
    app.add_plugin(TilemapPlugin);
    let entity = app
        .world
        .spawn((TilemapSource::new(ldtk, TilemapConfig::default()),));

    app.tick_frame_with_dt(std::time::Duration::from_millis(16));
    let tilemap = app.world.get::<&Tilemap>(entity).unwrap();
    // The project names `terrain.png`; the plugin started loading it relative to the project.
    assert!(tilemap.tileset_image(1).is_some());
    drop(tilemap);
    app.world
        .get::<&mut Tilemap>(entity)
        .unwrap()
        .set_tileset_image(1, image);
    app.tick_frame_with_dt(std::time::Duration::from_millis(16));
    let stats = app.render_world.get::<TilemapExtractStats>().unwrap();
    assert_eq!(stats.tiles, 18);
    assert_eq!(
        app.render_world
            .get::<ExtractedSprites>()
            .unwrap()
            .sprites
            .len(),
        18
    );
}

#[test]
fn ldtk_project_and_scene_document_import_preserve_exact_parity() {
    use engine_scene::{
        ComponentRegistry, PrefabRegistry, SceneDocument, SceneLayerKind, validate_scene,
    };
    use glam::IVec2;
    use serde_json::json;

    let proj = project();
    let lvl = proj.level("Level_0").unwrap();
    let doc = SceneDocument::from_ldtk_json(FIXTURE, Some("Level_0")).unwrap();
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();

    assert!(validate_scene(&doc, &registry, &prefabs, &[]).is_empty());
    assert_eq!(doc.tile_size, 8);
    assert_eq!(
        doc.origin_px,
        Some([lvl.world_position.x, lvl.world_position.y])
    );
    assert_eq!(doc.size_px, Some([lvl.size.x, lvl.size.y]));
    assert_eq!(doc.properties.get("music"), Some(&json!("calm")));

    // 1. IntGrid Collision parity across signed world coordinates (-2..=1, -1..=1).
    let (origin, w, h, cells) = doc.extract_layer_grid("Collision").unwrap();
    assert_eq!(origin, IVec2::new(-2, -1));
    assert_eq!((w, h), (4, 3));
    let ldtk_col = lvl.layer("Collision").unwrap();
    assert_eq!(cells, ldtk_col.int_grid);
    for ly in 0..h as i32 {
        for lx in 0..w as i32 {
            let world_cell = origin + IVec2::new(lx, ly);
            let world_px = ldtk_col.tile_to_world(IVec2::new(lx, ly)) + Vec2::splat(1.0);
            assert_eq!(
                doc.layer("Collision").unwrap().get_tile(world_cell),
                ldtk_col.int_grid_at_world(world_px).unwrap()
            );
        }
    }

    // 2. Sub-tile layer offset preserved on `Tufts` (px_total_offset = (4, 4) -> rem_euclid(8) = [4, 4]).
    let tufts = doc.layer("Tufts").unwrap();
    assert_eq!(tufts.kind, SceneLayerKind::Tiles);
    assert_eq!(tufts.px_offset, [4, 4]);

    // 3. Entity transforms, signed grid cells, and all 10 typed FieldInstances match `LdtkProject`.
    let ldtk_entities: Vec<_> = proj.entities().map(|(_, e)| e).collect();
    assert_eq!(doc.entities.len(), ldtk_entities.len());
    for (rec, ldtk_ent) in doc.entities.values().zip(ldtk_entities.iter()) {
        assert_eq!(
            rec.components["engine.transform"]["xy"],
            json!([ldtk_ent.world.x, ldtk_ent.world.y])
        );
        assert_eq!(
            rec.components["engine.ldtk_entity"]["iid"],
            json!(ldtk_ent.iid)
        );
        assert_eq!(
            rec.components["engine.ldtk_entity"]["identifier"],
            json!(ldtk_ent.identifier)
        );
    }
    let hero_fields =
        &doc.entities.values().next().unwrap().components["engine.ldtk_entity"]["fields"];
    assert_eq!(hero_fields["name"], json!("hero"));
    assert_eq!(hero_fields["hp"], json!(3));
    assert_eq!(hero_fields["speed"], json!(1.5));
    assert_eq!(hero_fields["brave"], json!(true));
    assert_eq!(hero_fields["path"], json!([[0, 0], [3, 0], [3, 2]]));
    assert_eq!(hero_fields["kind"], json!("Fast"));
    assert_eq!(hero_fields["tint"], json!("#FF0000"));
    assert_eq!(
        hero_fields["friend"]["entity_iid"],
        json!("e2000000-0000-0000-0000-000000000000")
    );
    assert_eq!(hero_fields["icon"]["w"], json!(8));
    assert_eq!(hero_fields["nickname"], serde_json::Value::Null);
}

#[test]
fn palette_cycle_steps_rows_on_whole_fixed_ticks() {
    use engine_assets::PaletteAsset;
    use engine_render::SpritePalette;

    let mut server = AssetServer::new("");
    let strip = server.insert(PaletteAsset {
        colors_per_row: 1,
        row_count: 6,
        rgba8: vec![255; 6 * 4],
    });
    let mut hidden = TileLayerSettings::ground();
    hidden.visible = false;
    let config = TilemapConfig::default()
        .with_layer(
            "Ground",
            TileLayerSettings::ground()
                .with_palette(SpritePalette::new(strip, 5))
                .with_palette_cycle(TilePaletteCycle::new(1, 4, 7.5)),
        )
        .with_layer("Collision", hidden.clone())
        .with_layer("Tufts", hidden);
    let (map, _) = tilemap(config);

    for (tick, exp_row) in [
        (0u64, 1u32),
        (7, 1),
        (8, 2),
        (23, 3),
        (24, 4),
        (31, 4),
        (32, 1),
        (32_009, 2),
    ] {
        let mut out = Vec::new();
        map.extract_into(
            &mut out,
            &TileExtractParams {
                tick,
                fixed_hz: 60.0,
                ..TileExtractParams::default()
            },
        );
        // Level_0 Ground (12) + Level_1 Ground (2) == 14 tiles
        assert_eq!(out.len(), 14);
        for spr in &out {
            assert_eq!(spr.palette.as_ref().unwrap().row, exp_row, "tick {tick}");
        }
    }

    let mut frozen = Vec::new();
    map.extract_into(
        &mut frozen,
        &TileExtractParams {
            tick: 24,
            fixed_hz: 60.0,
            animate_palettes: false,
            ..TileExtractParams::default()
        },
    );
    assert_eq!(frozen.len(), 14);
    for spr in &frozen {
        assert_eq!(spr.palette.as_ref().unwrap().row, 1);
    }
}

#[test]
fn palette_cycle_needs_a_palette() {
    let config = TilemapConfig::default().with_layer(
        "Ground",
        TileLayerSettings::ground().with_palette_cycle(TilePaletteCycle::new(1, 4, 7.5)),
    );
    let (map, _) = tilemap(config);
    let mut out = Vec::new();
    map.extract_into(
        &mut out,
        &TileExtractParams {
            tick: 16,
            ..TileExtractParams::default()
        },
    );
    assert!(out.iter().all(|s| s.palette.is_none()));
}

#[test]
fn palette_cycle_shares_the_animated_tile_tick_rule() {
    assert_eq!(whole_ticks_per_frame(7.5, 60.0), 8);
    for fps in [1.0f32, 6.0, 7.0, 7.5, 8.0, 10.0, 59.0] {
        let anim = TileAnimation {
            frames: vec![0, 1, 2, 3],
            fps,
            sync: true,
        };
        let cycle = TilePaletteCycle::new(0, 4, fps);
        for hz in [30.0f32, 50.0, 60.0] {
            assert_eq!(anim.ticks_per_frame(hz), whole_ticks_per_frame(fps, hz));
            for tick in [0u64, 1, 7, 8, 15, 16, 37, 120] {
                assert_eq!(
                    cycle.row_at(tick, hz) as usize,
                    anim.frame_at(tick, hz, 0),
                    "fps={fps}, hz={hz}, tick={tick}"
                );
            }
        }
    }
}

#[test]
fn palette_cycles_follow_the_active_look() {
    use engine_render::{FrameGlobals, LookQuality, LookSettings};

    let mut res = Resources::new();
    let mut rw = Resources::new();
    assert!(palette_cycles_enabled(&res, &rw));

    res.insert(ViewportConfig {
        reduced_motion: true,
        ..ViewportConfig::default()
    });
    assert!(!palette_cycles_enabled(&res, &rw));

    res.remove::<ViewportConfig>();
    rw.insert(ExtractedLook {
        settings: LookSettings::default(),
        globals: FrameGlobals::default(),
        reduced_motion: false,
    });
    assert!(palette_cycles_enabled(&res, &rw));

    rw.get_mut::<ExtractedLook>().unwrap().reduced_motion = true;
    assert!(!palette_cycles_enabled(&res, &rw));

    rw.insert(ExtractedLook {
        settings: LookSettings {
            quality: LookQuality::Off,
            ..LookSettings::default()
        },
        globals: FrameGlobals::default(),
        reduced_motion: false,
    });
    assert!(!palette_cycles_enabled(&res, &rw));
}

#[test]
fn collision_tiles_match_scene_import_for_offset_int_grid_with_different_cell_size() {
    use engine_ecs::physics2d::{Aabb2d, CollisionKind, CollisionWorld2d};
    use engine_scene::SceneDocument;

    let mut source: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    let layers = source["levels"][0]["layerInstances"]
        .as_array_mut()
        .unwrap();
    let collision = layers
        .iter_mut()
        .find(|l| l["__identifier"] == "Collision")
        .unwrap();
    collision["__gridSize"] = 4.into();
    collision["__pxTotalOffsetX"] = 1.into();
    collision["__pxTotalOffsetY"] = 3.into();
    let source = source.to_string();
    let project = LdtkProject::from_json(&source, "maps").unwrap();
    let level = project.level("Level_0").unwrap();
    let layer = level.layer("Collision").unwrap();
    let doc = SceneDocument::from_ldtk_json(&source, Some("Level_0")).unwrap();
    let doc = SceneDocument::from_json(&doc.to_json_pretty().unwrap()).unwrap();

    fn classify(value: i32) -> Option<CollisionKind> {
        match value {
            1 => Some(CollisionKind::Sensor),
            2 => Some(CollisionKind::Solid),
            _ => None,
        }
    }
    let fields = [
        layer.collision_tiles(classify).unwrap(),
        doc.collision_tiles("Collision", classify).unwrap(),
    ];
    for field in fields {
        let mut space = CollisionWorld2d::default();
        space.tiles.insert(1, field);
        for y in -1..4 {
            for x in -1..5 {
                let tile = IVec2::new(x, y);
                let p = layer.tile_to_world(tile) + Vec2::splat(1.);
                let query = Aabb2d::new(p, p + Vec2::splat(1.)).unwrap();
                for kind in [CollisionKind::Sensor, CollisionKind::Solid] {
                    assert_eq!(
                        space.overlap(query, Some(kind)).len(),
                        usize::from(layer.int_grid(tile).and_then(classify) == Some(kind))
                    );
                }
            }
        }
    }
    assert!(
        level
            .layer("Ground")
            .unwrap()
            .collision_tiles(classify)
            .is_none()
    );
    assert!(doc.collision_tiles("Ground", classify).is_none());
    let hero = &level.layer("Entities").unwrap().entities[0];
    let collider = hero.collider2d(CollisionKind::Solid).unwrap();
    assert_eq!(collider.bounds.min(), glam::DVec2::new(-4., -16.));
    assert_eq!(collider.bounds.max(), glam::DVec2::new(4., 0.));

    let mut legacy = SceneDocument::new_template("legacy", 8);
    let layer = legacy.layer_mut("Collision").unwrap();
    layer.kind = engine_scene::SceneLayerKind::Tiles;
    layer.set_tile(IVec2::new(-1, 0), 2).unwrap();
    let mut space = CollisionWorld2d::default();
    space
        .tiles
        .insert(1, legacy.collision_tiles("Collision", classify).unwrap());
    let query = Aabb2d::new(Vec2::new(-4., 2.), Vec2::new(-2., 4.)).unwrap();
    assert_eq!(space.overlap(query, Some(CollisionKind::Solid)).len(), 1);
}
