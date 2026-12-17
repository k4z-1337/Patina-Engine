#![cfg(all(
    feature = "aseprite-native",
    feature = "sprite-import",
    feature = "scene",
    not(target_family = "wasm")
))]

use engine_assets::{AssetPlugin, AssetServer};
use engine_core::{App, AppConfig, Transform};
use engine_ecs::physics2d::{
    Aabb2d, Character2d, Collider2d, ColliderId, ColliderParts2d, CollisionKind, CollisionWorld2d,
    Physics2dPlugin, SensorEvent2d, SensorPhase,
};
use engine_render::Sprite;
use engine_scene::sprite_source::SpriteSource;
use engine_sprite::{AnimationPlayer, SpriteAnimationPlugin};
use glam::Vec2;
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("patina-hitbox-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const ASE_TAGS: &[u8] = include_bytes!("../../../testdata/aseprite/layers_and_tags.aseprite");
const ASE_BASIC: &[u8] = include_bytes!("../../../testdata/aseprite/basic-16x16.aseprite");

fn write_png(path: &Path, width: u32, height: u32) {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(
                &[40, 120, 200, 255]
                    .repeat(usize::try_from(u64::from(width) * u64::from(height)).unwrap()),
            )
            .unwrap();
    }
    fs::write(path, bytes).unwrap();
}

fn step_ticks(app: &mut App, ticks: usize) {
    for _ in 0..ticks {
        app.tick_frame_with_dt(Duration::from_millis(20));
    }
}

fn sensor_events(app: &App) -> Vec<SensorEvent2d> {
    app.resources
        .events::<SensorEvent2d>()
        .unwrap()
        .iter_all_live()
        .copied()
        .collect()
}

#[cfg(all(feature = "import-authoring", feature = "animator"))]
#[test]
fn project_collision_players_keep_frame_overrides_and_density_without_holding_atlas_pages() {
    use engine_sprite::project::hitbox_player;
    let dir = TempDir::new("play");
    let mut app = App::new(AppConfig {
        worker_threads: Some(1),
        ..Default::default()
    });
    let mut assets = AssetServer::new("");
    write_png(&dir.path().join("sheet.png"), 32, 16);
    let mut recipe = json!({
        "version":1, "id":"pip", "name":"Pip",
        "sources":[{"id":"sheet","path":"sheet.png"}],
        "layout":{"kind":"sheet","source":"sheet","grid":{"kind":"count","columns":2,"rows":1}},
        "clips":[{"id":"walk","name":"Walk Left","direction":"forward","frames":[
            {"frame":"sheet@0,0","duration_ms":100,"pivot":[8,16]},
            {"frame":"sheet@1,0","duration_ms":100,"pivot":[8,16]}
        ]}]
    });
    let source = SpriteSource {
        source: "pip.sprite.json".into(),
        sheet: "merged".into(),
        clip: "walk".into(),
    };
    let save = |value: &serde_json::Value| {
        fs::write(
            dir.path().join(&source.source),
            serde_json::to_vec(value).unwrap(),
        )
        .unwrap()
    };
    save(&recipe);
    assert!(
        hitbox_player(dir.path(), &source, &mut assets)
            .unwrap()
            .is_none()
    );
    recipe["hitboxes"] = json!({
        "clips":{"walk":[{"id":1,"rect":[4,10,8,6]}]},
        "frames":{"sheet@1,0":[]}
    });
    save(&recipe);
    let (player, sprite, scale) = hitbox_player(dir.path(), &source, &mut assets)
        .unwrap()
        .unwrap();
    assert_eq!(player.resolved_clip(), Some("Walk Left"));
    assert!(assets.get(&sprite.image).is_none());
    assert_eq!(scale, 1.);
    let id = app.world.spawn((player, sprite, Transform::default()));

    fs::write(dir.path().join("basic.aseprite"), ASE_BASIC).unwrap();
    fs::write(
        dir.path().join("basic.aseprite.import.json"),
        serde_json::to_vec(&json!({
            "schema_version":1, "trim":true, "pivot":"top_left","pixels_per_unit":2,
            "hitboxes":{"clips":{"default":[{"id":2,"rect":[4,4,8,8]}]}}
        }))
        .unwrap(),
    )
    .unwrap();
    let native = SpriteSource {
        source: "basic.aseprite".into(),
        sheet: "merged".into(),
        clip: "default".into(),
    };
    let (player, sprite, scale) = hitbox_player(dir.path(), &native, &mut assets)
        .unwrap()
        .unwrap();
    assert!(assets.get(&sprite.image).is_none());
    assert_eq!(scale, 0.5);
    let mut tf = Transform::default();
    tf.scale.x *= scale;
    tf.scale.y *= scale;
    let other = app.world.spawn((player, sprite, tf));
    app.resources.insert(assets);
    engine_sprite::sync_hitboxes(&mut app.world, &mut app.resources);
    let bounds = |app: &App, id| {
        app.world
            .get::<&ColliderParts2d>(id)
            .ok()
            .and_then(|p| p.solid_bounds())
    };
    assert_eq!(
        bounds(&app, id),
        Aabb2d::new(Vec2::new(-4., -6.), Vec2::new(4., 0.))
    );
    assert_eq!(
        bounds(&app, other),
        Aabb2d::new(Vec2::splat(2.), Vec2::splat(6.))
    );
    for _ in 0..6 {
        engine_sprite::advance_animations(&mut app.world, &mut app.resources);
        engine_sprite::sync_hitboxes(&mut app.world, &mut app.resources);
    }
    assert_eq!(
        app.world
            .get::<&AnimationPlayer>(id)
            .unwrap()
            .current_frame(),
        Some(1)
    );
    assert!(bounds(&app, id).is_none());
}

#[test]
fn png_hitboxes_follow_frames_clip_fallback_suppression_flips_and_hot_reload() {
    let dir = TempDir::new("png");
    write_png(&dir.path().join("sheet.png"), 48, 16);

    // Three 16x16 cells in a grid:
    // - Clip "slash" defines a solid body [4, 2, 8, 12] (part 1) as clip fallback.
    // - Frame sheet@0,0 overrides with solid body [2, 2, 6, 12] (part 1) + forward sensor [8, 4, 8, 8] (part 2).
    // - Frame sheet@1,0 explicitly suppresses all hitboxes with [].
    // - Frame sheet@2,0 inherits the clip fallback [4, 2, 8, 12] (part 1).
    let recipe = json!({
        "version": 1,
        "id": "knight",
        "name": "Knight",
        "sources": [{"id": "sheet", "path": "sheet.png"}],
        "layout": {"kind": "sheet", "source": "sheet", "grid": {"kind": "count", "columns": 3, "rows": 1}},
        "clips": [{
            "id": "slash",
            "name": "Slash",
            "direction": "forward",
            "frames": [
                {"frame": "sheet@0,0", "duration_ms": 60, "pivot": [8, 16]},
                {"frame": "sheet@1,0", "duration_ms": 60, "pivot": [8, 16]},
                {"frame": "sheet@2,0", "duration_ms": 60, "pivot": [8, 16]}
            ]
        }],
        "hitboxes": {
            "clips": {
                "slash": [{"id": 1, "rect": [4, 2, 8, 12], "sensor": false}]
            },
            "frames": {
                "sheet@0,0": [
                    {"id": 1, "rect": [2, 2, 6, 12], "sensor": false},
                    {"id": 2, "rect": [8, 4, 8, 8], "sensor": true}
                ],
                "sheet@1,0": []
            }
        }
    });
    fs::write(
        dir.path().join("knight.sprite.json"),
        serde_json::to_vec_pretty(&recipe).unwrap(),
    )
    .unwrap();

    let mut app = App::new(AppConfig {
        fixed_hz: 50.0,
        worker_threads: Some(1),
        ..Default::default()
    });
    app.add_plugin(AssetPlugin {
        base_dir: dir.path().to_string_lossy().into(),
    })
    .add_plugin(SpriteAnimationPlugin)
    .add_plugin(Physics2dPlugin);

    // Placed sprite actor at (100, 100) with pivot (8, 16).
    let knight = app.world.spawn((
        Transform::from_xy(100.0, 100.0),
        SpriteSource {
            source: "knight.sprite.json".into(),
            sheet: "merged".into(),
            clip: "slash".into(),
        },
    ));
    // Stationary probe character overlapping the forward sensor [100..108, 88..96].
    let probe = app.world.spawn((
        Transform::from_xy(102.0, 90.0),
        Collider2d {
            bounds: Aabb2d::new(Vec2::ZERO, Vec2::splat(4.0)).unwrap(),
            kind: CollisionKind::Solid,
        },
        Character2d::default(),
    ));

    // Pump async load + first fixed update.
    for _ in 0..8 {
        if app.world.get::<&ColliderParts2d>(knight).is_ok() {
            break;
        }
        step_ticks(&mut app, 1);
    }
    // Pause on frame 0 so we can inspect frame 0 override and flips deterministically.
    app.world
        .get::<&mut AnimationPlayer>(knight)
        .unwrap()
        .paused = true;
    step_ticks(&mut app, 1);

    // Frame 0: solid part 1 is [2..8, 2..14] - pivot(8,16) + (100,100) = [94..100, 86..98]
    //          sensor part 2 is [8..16, 4..12] - pivot(8,16) + (100,100) = [100..108, 88..96]
    {
        let space = app.resources.get::<CollisionWorld2d>().unwrap();
        let solid_hit = space
            .raycast(
                Vec2::new(90.0, 92.0),
                Vec2::new(110.0, 92.0),
                Some(CollisionKind::Solid),
                Some(probe),
            )
            .unwrap();
        assert_eq!(
            solid_hit.collider,
            ColliderId::Part {
                entity: knight,
                part: 1
            }
        );
        assert!((solid_hit.fraction - 0.2).abs() < 1e-6); // 4 / 20 = 0.2 -> x = 94
        assert_eq!(
            space.overlap(
                Aabb2d::new(Vec2::new(101.0, 89.0), Vec2::new(103.0, 91.0)).unwrap(),
                Some(CollisionKind::Sensor)
            ),
            vec![ColliderId::Part {
                entity: knight,
                part: 2
            }]
        );
    }

    // Flip horizontally: sensor [8..16] relative to pivot 8 ([0..8]) mirrors to [-8..0] -> [92..100],
    // and solid [2..8] relative to pivot 8 ([-6..0]) mirrors to [0..6] -> [100..106].
    app.world
        .get::<&mut AnimationPlayer>(knight)
        .unwrap()
        .flip_x = true;
    step_ticks(&mut app, 1);
    {
        let space = app.resources.get::<CollisionWorld2d>().unwrap();
        // Left side now holds sensor part 2, not solid part 1!
        assert_eq!(
            space.overlap(
                Aabb2d::new(Vec2::new(93.0, 89.0), Vec2::new(95.0, 91.0)).unwrap(),
                Some(CollisionKind::Sensor)
            ),
            vec![ColliderId::Part {
                entity: knight,
                part: 2
            }]
        );
        // Probe at [102..106] lost sensor part 2 -> SensorPhase::Exit emitted.
        assert!(sensor_events(&app).iter().any(|e| {
            e.character == probe
                && e.sensor
                    == ColliderId::Part {
                        entity: knight,
                        part: 2,
                    }
                && e.phase == SensorPhase::Exit
        }));
        let solid_hit = space
            .raycast(
                Vec2::new(90.0, 92.0),
                Vec2::new(110.0, 92.0),
                Some(CollisionKind::Solid),
                Some(probe),
            )
            .unwrap();
        assert_eq!(
            solid_hit.collider,
            ColliderId::Part {
                entity: knight,
                part: 1
            }
        );
        assert!((solid_hit.fraction - 0.5).abs() < 1e-6); // 10 / 20 = 0.5 -> x = 100
    }

    // Unflip and advance through frame 1 (empty suppression) into frame 2 (clip fallback).
    {
        let mut player = app.world.get::<&mut AnimationPlayer>(knight).unwrap();
        player.flip_x = false;
        player.paused = false;
    }
    // Step until frame 1 (60 ms at 50 Hz = 3 ticks).
    for _ in 0..6 {
        step_ticks(&mut app, 1);
        if app
            .world
            .get::<&AnimationPlayer>(knight)
            .unwrap()
            .current_frame()
            == Some(1)
        {
            break;
        }
    }
    assert_eq!(
        app.world
            .get::<&AnimationPlayer>(knight)
            .unwrap()
            .current_frame(),
        Some(1)
    );
    // Frame 1 suppresses clip fallback: zero parts in CollisionWorld2d.
    {
        let space = app.resources.get::<CollisionWorld2d>().unwrap();
        assert!(
            space
                .raycast(
                    Vec2::new(90.0, 92.0),
                    Vec2::new(110.0, 92.0),
                    None,
                    Some(probe)
                )
                .is_none()
        );
    }

    // Step until frame 2 (clip fallback: solid part 1 at [4..12] - 8 + 100 = [96..104]).
    for _ in 0..6 {
        step_ticks(&mut app, 1);
        if app
            .world
            .get::<&AnimationPlayer>(knight)
            .unwrap()
            .current_frame()
            == Some(2)
        {
            break;
        }
    }
    assert_eq!(
        app.world
            .get::<&AnimationPlayer>(knight)
            .unwrap()
            .current_frame(),
        Some(2)
    );
    {
        let space = app.resources.get::<CollisionWorld2d>().unwrap();
        let hit = space
            .raycast(
                Vec2::new(90.0, 92.0),
                Vec2::new(110.0, 92.0),
                Some(CollisionKind::Solid),
                Some(probe),
            )
            .unwrap();
        assert_eq!(
            hit.collider,
            ColliderId::Part {
                entity: knight,
                part: 1
            }
        );
        assert!((hit.fraction - 0.3).abs() < 1e-6); // 6 / 20 = 0.3 -> x = 96
    }

    // Hot-reload invalid hitbox target: last-good hitboxes remain intact.
    let mut bad = recipe.clone();
    bad["hitboxes"]["frames"]["nonexistent"] = json!([{"id": 9, "rect": [0, 0, 4, 4]}]);
    fs::write(
        dir.path().join("knight.sprite.json"),
        serde_json::to_vec_pretty(&bad).unwrap(),
    )
    .unwrap();
    step_ticks(&mut app, 4);
    assert!(
        app.world
            .get::<&ColliderParts2d>(knight)
            .is_ok_and(|p| !p.0.is_empty())
    );

    // Hot-reload valid updated hitbox (part 5 sensor covering whole frame): takes effect live.
    let mut updated = recipe;
    updated["hitboxes"] = json!({
        "clips": {
            "slash": [{"id": 5, "rect": [0, 0, 16, 16], "sensor": true}]
        }
    });
    fs::write(
        dir.path().join("knight.sprite.json"),
        serde_json::to_vec_pretty(&updated).unwrap(),
    )
    .unwrap();
    for _ in 0..8 {
        step_ticks(&mut app, 1);
        if app
            .resources
            .get::<CollisionWorld2d>()
            .unwrap()
            .overlap(
                Aabb2d::new(Vec2::new(96.0, 88.0), Vec2::new(104.0, 96.0)).unwrap(),
                Some(CollisionKind::Sensor),
            )
            .contains(&ColliderId::Part {
                entity: knight,
                part: 5,
            })
        {
            break;
        }
    }
    let space = app.resources.get::<CollisionWorld2d>().unwrap();
    assert_eq!(
        space.overlap(
            Aabb2d::new(Vec2::new(96.0, 88.0), Vec2::new(104.0, 96.0)).unwrap(),
            Some(CollisionKind::Sensor)
        ),
        vec![ColliderId::Part {
            entity: knight,
            part: 5
        }]
    );
}

#[test]
fn native_binding_distinguishes_unloaded_sources_from_failed_sheets_and_clips() {
    use engine_sprite::native::scene_binding_error;
    let dir = TempDir::new("native-load");
    fs::write(dir.path().join("basic.aseprite"), ASE_BASIC).unwrap();
    fs::write(dir.path().join("broken.aseprite"), b"not a sprite").unwrap();
    let mut app = App::new(AppConfig {
        worker_threads: Some(1),
        ..Default::default()
    });
    app.add_plugin(AssetPlugin {
        base_dir: dir.path().to_string_lossy().into(),
    })
    .add_plugin(SpriteAnimationPlugin);
    let mut spawn = |source: &str, sheet: &str, clip: &str| {
        app.world.spawn((
            Transform::default(),
            SpriteSource {
                source: source.to_owned(),
                sheet: sheet.to_owned(),
                clip: clip.to_owned(),
            },
        ))
    };
    let valid = spawn("basic.aseprite", "merged", "default");
    let sheet = spawn("basic.aseprite", "absent", "default");
    let clip = spawn("basic.aseprite", "merged", "absent");
    let broken = spawn("broken.aseprite", "merged", "default");
    let error = |app: &App, id| scene_binding_error(&app.world, &app.resources, id);
    for id in [valid, sheet, clip, broken] {
        assert_eq!(error(&app, id), None);
    }
    for _ in 0..32 {
        step_ticks(&mut app, 1);
        if error(&app, broken).is_some() && app.world.get::<&AnimationPlayer>(valid).is_ok() {
            break;
        }
    }
    assert!(app.world.get::<&AnimationPlayer>(valid).is_ok());
    assert_eq!(error(&app, valid), None);
    assert!(error(&app, sheet).unwrap().contains("no sheet"));
    assert!(error(&app, clip).unwrap().contains("no clip"));
    assert!(error(&app, broken).unwrap().contains("broken.aseprite"));
}

#[test]
fn native_aseprite_hitboxes_respect_trim_pivot_tags_and_sidecar_hot_reload() {
    let dir = TempDir::new("native");
    fs::write(dir.path().join("actor.aseprite"), ASE_TAGS).unwrap();
    fs::write(dir.path().join("basic.aseprite"), ASE_BASIC).unwrap();

    // First run with trim: true and bottom-center pivot on tagged native Aseprite.
    let sidecar = json!({
        "schema_version": 1,
        "trim": true,
        "pivot_space": "canvas",
        "pivot": "center",
        "hitboxes": {
            "clips": {
                "T1": [{"id": 10, "rect": [2, 2, 4, 4], "sensor": false}],
                "T2": [{"id": 20, "rect": [0, 0, 8, 8], "sensor": true}]
            }
        }
    });
    fs::write(
        dir.path().join("actor.aseprite.import.json"),
        serde_json::to_vec_pretty(&sidecar).unwrap(),
    )
    .unwrap();
    // Untagged basic-16x16.aseprite using "default" clip fallback.
    let basic_sidecar = json!({
        "schema_version": 1,
        "trim": true,
        "pivot": "top_left",
        "hitboxes": {
            "clips": {
                "default": [{"id": 3, "rect": [4, 4, 8, 8], "sensor": false}]
            }
        }
    });
    fs::write(
        dir.path().join("basic.aseprite.import.json"),
        serde_json::to_vec_pretty(&basic_sidecar).unwrap(),
    )
    .unwrap();

    let mut app = App::new(AppConfig {
        fixed_hz: 60.0,
        worker_threads: Some(1),
        ..Default::default()
    });
    app.add_plugin(AssetPlugin {
        base_dir: dir.path().to_string_lossy().into(),
    })
    .add_plugin(SpriteAnimationPlugin)
    .add_plugin(Physics2dPlugin);

    let actor = app.world.spawn((
        Transform::from_xy(50.0, 50.0),
        SpriteSource {
            source: "actor.aseprite".into(),
            sheet: "merged".into(),
            clip: "T1".into(),
        },
    ));
    let basic = app.world.spawn((
        Transform::from_xy(200.0, 50.0),
        SpriteSource {
            source: "basic.aseprite".into(),
            sheet: "merged".into(),
            clip: "default".into(),
        },
    ));

    for _ in 0..8 {
        if app.world.get::<&ColliderParts2d>(actor).is_ok()
            && app.world.get::<&ColliderParts2d>(basic).is_ok()
        {
            break;
        }
        step_ticks(&mut app, 1);
    }

    let trimmed_bounds = app.world.get::<&ColliderParts2d>(actor).unwrap().0[0]
        .1
        .bounds;
    assert_eq!(app.world.get::<&ColliderParts2d>(actor).unwrap().0[0].0, 10);
    // Basic untagged sprite with top_left pivot (0,0) and rect [4,4,8,8] at (200,50) -> [204..212, 54..62].
    {
        let basic_parts = app.world.get::<&ColliderParts2d>(basic).unwrap();
        assert_eq!(basic_parts.0.len(), 1);
        assert_eq!(basic_parts.0[0].0, 3);
        assert_eq!(
            basic_parts.0[0].1.bounds,
            Aabb2d::new(Vec2::new(4.0, 4.0), Vec2::new(12.0, 12.0)).unwrap()
        );
    }

    // Hot-reload actor sidecar with trim: false — world-space hitbox bounds MUST stay identical!
    let mut untrimmed = sidecar.clone();
    untrimmed["trim"] = json!(false);
    fs::write(
        dir.path().join("actor.aseprite.import.json"),
        serde_json::to_vec_pretty(&untrimmed).unwrap(),
    )
    .unwrap();
    let rev_before = {
        let handle = app
            .world
            .get::<&AnimationPlayer>(actor)
            .unwrap()
            .set
            .clone();
        app.resources
            .get::<AssetServer>()
            .unwrap()
            .revision(&handle)
    };
    for _ in 0..10 {
        step_ticks(&mut app, 1);
        let handle = app
            .world
            .get::<&AnimationPlayer>(actor)
            .unwrap()
            .set
            .clone();
        if app
            .resources
            .get::<AssetServer>()
            .unwrap()
            .revision(&handle)
            != rev_before
        {
            break;
        }
    }
    let untrimmed_bounds = app.world.get::<&ColliderParts2d>(actor).unwrap().0[0]
        .1
        .bounds;
    assert_eq!(trimmed_bounds, untrimmed_bounds);

    // Switch clip from T1 (solid part 10) to T2 (sensor part 20).
    app.world
        .get::<&mut AnimationPlayer>(actor)
        .unwrap()
        .play("T2");
    step_ticks(&mut app, 1);
    {
        let t2_parts = app.world.get::<&ColliderParts2d>(actor).unwrap();
        assert_eq!(t2_parts.0.len(), 1);
        assert_eq!(t2_parts.0[0].0, 20);
        assert_eq!(t2_parts.0[0].1.kind, CollisionKind::Sensor);
    }

    // Hot-reload sidecar with empty hitboxes: removes ColliderParts2d cleanly.
    let cleared = json!({"schema_version": 1, "trim": false, "pivot": "center"});
    fs::write(
        dir.path().join("actor.aseprite.import.json"),
        serde_json::to_vec_pretty(&cleared).unwrap(),
    )
    .unwrap();
    for _ in 0..10 {
        step_ticks(&mut app, 1);
        if app.world.get::<&ColliderParts2d>(actor).is_err() {
            break;
        }
    }
    assert!(app.world.get::<&ColliderParts2d>(actor).is_err());
    // Sprite remains rendered and intact.
    assert!(app.world.get::<&Sprite>(actor).is_ok());
}
