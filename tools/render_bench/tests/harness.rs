//! GPU-free checks of the harness: its scenes are the same bytes on every target, its options
//! refuse what they cannot run, and its statistics and diff count what they say.
#![cfg(not(target_family = "wasm"))]

use render_bench::Options;
use render_bench::compare::{diff, fnv1a64};
use render_bench::report::Stats;
use render_bench::scene::{self, SCENES};
use render_bench::scene_file;

/// A scene's inputs as fixed-width little-endian bytes, hashed. Nothing in it depends on pointer
/// width; the harness itself runs on 64-bit native only.
fn scene_digest(name: &str) -> String {
    let scene = scene::build(name).expect("known scene");
    let mut bytes = Vec::new();
    for v in [scene.width, scene.height] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes.extend_from_slice(&scene.clear);
    for image in &scene.images {
        bytes.extend_from_slice(&image.width.to_le_bytes());
        bytes.extend_from_slice(&image.height.to_le_bytes());
        bytes.extend_from_slice(&image.rgba8);
    }
    for s in &scene.sprites {
        bytes.extend_from_slice(&s.image.to_le_bytes());
        for v in s.src {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in s.pos {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&s.layer.to_le_bytes());
        bytes.extend_from_slice(&s.sort_y.to_bits().to_le_bytes());
        bytes.extend_from_slice(&s.id.to_le_bytes());
    }
    for l in &scene.lights {
        for v in l.pos {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&l.radius.to_le_bytes());
        bytes.extend_from_slice(&l.bands.to_le_bytes());
        bytes.extend_from_slice(&l.color);
    }
    for q in &scene.ui {
        bytes.extend_from_slice(&q.image.unwrap_or(u32::MAX).to_le_bytes());
        for v in q.src.into_iter().chain(q.size) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in q.pos {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&q.tint);
    }
    fnv1a64(&bytes)
}

/// Each scene is generated identically every time, here and in each renderer's process; the
/// pins catch a generator change, which would make earlier results incomparable.
#[test]
fn every_scene_is_the_same_bytes_every_time() {
    let pins = [
        ("sprites-10k", "a5254baa4965cef9"),
        ("sprites-100k", "b29bf1d40da42c9a"),
        ("textures-31", "af262be8d7ffa478"),
        ("textures-256", "caeb77ff9627a9ef"),
        ("tilemap", "26d837cba5621797"),
        ("text-glyphs", "aee5040b245997c8"),
        ("lights-64", "51e1e24afd0d3bc3"),
        ("lights-300", "114e9508e4d9c0da"),
        ("ui-hud", "5faef28e11db2edd"),
    ];
    assert_eq!(pins.len(), SCENES.len());
    let got: Vec<(&str, String)> = pins
        .iter()
        .map(|(name, _)| {
            assert_eq!(scene_digest(name), scene_digest(name), "{name}");
            (*name, scene_digest(name))
        })
        .collect();
    let want: Vec<(&str, String)> = pins.iter().map(|(n, p)| (*n, (*p).to_owned())).collect();
    assert_eq!(got, want);
}

/// The scenes hold what their descriptions say.
#[test]
fn the_scenes_hold_what_they_say() {
    let summary = |name: &str| scene::build(name).expect("known scene").summary();
    let counts: Vec<(u32, u64)> = ["sprites-10k", "sprites-100k", "textures-31", "textures-256"]
        .iter()
        .map(|n| {
            let s = summary(n);
            (s.images, s.sprites)
        })
        .collect();
    assert_eq!(counts, [(8, 10_000), (8, 100_000), (31, 4096), (256, 4096)]);
    let tiles = summary("tilemap");
    assert_eq!((tiles.width, tiles.height, tiles.images), (1280, 720, 1));
    // A full ground layer (80 x 45) and decor on about 30% of the cells.
    assert!(
        (3600 + 900..3600 + 1300).contains(&tiles.sprites),
        "{}",
        tiles.sprites
    );
    let text = summary("text-glyphs");
    assert_eq!((text.width, text.height, text.images), (1280, 720, 1));
    // 72 lines less every eighth, each at most 157 cells of 8x8 glyphs and spaces.
    assert!(
        (63 * 100..63 * 157).contains(&text.sprites),
        "{}",
        text.sprites
    );
    let lit = summary("lights-300");
    assert_eq!((lit.lights, lit.sprites), (300, tiles.sprites));
    assert_eq!(summary("lights-64").lights, 64);
    let hud = summary("ui-hud");
    assert_eq!(
        (hud.ui_quads, hud.images, hud.sprites),
        (24 + 300 + 4000, 2, tiles.sprites)
    );
    assert!(scene::build("nope").is_none());
}

/// A scene written to disk reads back the same, and a file of another version or naming an
/// image it lacks is refused with the reason.
#[test]
fn a_scene_file_reads_back_the_same_and_refuses_what_it_cannot_hold() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("render_bench_scene_file");
    let _ = std::fs::remove_dir_all(&dir);
    let mut scene = scene::build("ui-hud").expect("known scene");
    scene.lights = scene::build("lights-64").expect("known scene").lights;
    scene_file::save(&scene, &dir).unwrap();
    assert_eq!(scene_file::load(&dir).unwrap(), scene);

    let json = std::fs::read_to_string(dir.join("scene.json")).unwrap();
    let edit = |from: &str, to: &str| {
        assert!(json.contains(from), "{from}");
        std::fs::write(dir.join("scene.json"), json.replacen(from, to, 1)).unwrap();
        scene_file::load(&dir).unwrap_err()
    };
    let error = edit("\"version\":1", "\"version\":2");
    assert!(
        error.contains("version 1; got patina-render-bench-scene version 2"),
        "{error}"
    );
    let error = edit("\"image\":0,", "\"image\":2,");
    assert!(error.contains("names image 2 of 2"), "{error}");
    let error = edit("\"image\":1,\"src\"", "\"image\":5,\"src\"");
    assert!(error.contains("a UI quad names image 5 of 2"), "{error}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Presorting orders sprites by layer, foot, image and id, as the current renderer draws.
#[test]
fn presort_orders_as_the_current_renderer_draws() {
    let mut scene = scene::build("tilemap").expect("known scene");
    scene.presort();
    assert!(scene.sprites.windows(2).all(|w| {
        let key = |s: &render_bench::scene::Sprite| (s.layer, s.sort_y, s.image, s.id);
        key(&w[0]) <= key(&w[1])
    }));
}

/// The options take what both binaries need and refuse the rest with the reason.
#[test]
fn options_parse_and_refuse_plainly() {
    let parse = |args: &[&str]| Options::parse(args.iter().map(|a| (*a).to_owned()));
    let options = parse(&["--scene", "tilemap", "--frames", "7", "--presorted"]).unwrap();
    assert_eq!(
        (
            options.frames,
            options.warmup,
            options.presorted,
            options.table_mode.as_str()
        ),
        (7, 60, true, "native")
    );
    for (args, why) in [
        (&["--scene", "nope"][..], "--scene must be one of"),
        (&["--scene", "tilemap", "--frames", "0"][..], "at least 1"),
        (&["--scene", "tilemap", "--frames", "x"][..], "whole number"),
        (
            &["--scene", "tilemap", "--table-mode", "wide"][..],
            "native or bounded",
        ),
        (&["--scene", "tilemap", "--out"][..], "needs a value"),
        (&["--scene", "tilemap", "--fast"][..], "unknown argument"),
        (&["--scene", "tilemap", "--scene-file", "d"][..], "not both"),
    ] {
        let error = parse(args).unwrap_err();
        assert!(error.contains(why), "{args:?}: {error}");
    }
}

/// Nearest-rank percentiles.
#[test]
fn stats_are_nearest_rank() {
    let sample: Vec<u64> = (1..=100).rev().collect();
    let s = Stats::of(&sample);
    assert_eq!(
        (s.min, s.p50, s.p95, s.p99, s.max, s.mean),
        (1, 50, 95, 99, 100, 50)
    );
    assert_eq!(
        Stats::of(&[7]),
        Stats {
            min: 7,
            p50: 7,
            p95: 7,
            p99: 7,
            max: 7,
            mean: 7
        }
    );
    assert_eq!(Stats::of(&[]), Stats::default());
}

/// The diff counts differing pixels and the largest channel difference.
#[test]
fn diff_counts_what_differs() {
    let a = [10, 20, 30, 255, 0, 0, 0, 255];
    let mut b = a;
    b[5] = 9;
    let (d, image) = diff(2, 1, &a, &b).unwrap();
    assert_eq!((d.differing_pixels, d.max_channel_diff), (1, 9));
    assert_eq!(d.first, Some((1, 0, [0, 0, 0, 255], [0, 9, 0, 255])));
    assert_eq!(image.len(), 8);
    let (same, _) = diff(2, 1, &a, &a).unwrap();
    assert_eq!((same.differing_pixels, same.psnr_db), (0, None));
    assert!(diff(2, 2, &a, &b).unwrap_err().contains("must be 16 bytes"));
    assert_eq!(fnv1a64(b""), "cbf29ce484222325");
}
