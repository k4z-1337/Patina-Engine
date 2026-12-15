//! The benchmark smoke CI runs on Mesa (lavapipe and llvmpipe): both renderers draw scenes in
//! this process for a few frames. No timing is judged here, only that each runs and what it
//! draws: software rendering proves no real-GPU frame time.
//!
//! Needs a GPU (`ENGINE_GPU_TESTS=1`) and one test thread (Mesa's software drivers have
//! crashed when run side by side in parallel threads; HANDOFF item 156).
#![cfg(all(not(target_family = "wasm"), feature = "current", feature = "lean"))]

use std::time::Instant;

use render_bench::current::Current;
use render_bench::lean::Lean;
use render_bench::report::Report;
use render_bench::{Bench, Options, run};

/// `scene` is a generated scene's name, or `file:DIR` for a scene file.
fn options(scene: &str, table_mode: &str, presorted: bool) -> Options {
    let source = match scene.strip_prefix("file:") {
        Some(dir) => ["--scene-file", dir],
        None => ["--scene", scene],
    };
    let mut args = vec![
        source[0],
        source[1],
        "--warmup",
        "2",
        "--frames",
        "3",
        "--table-mode",
        table_mode,
        // The pipelined frames have a test of their own below.
        "--pipelined-frames",
        "0",
    ];
    if presorted {
        args.push("--presorted");
    }
    Options::parse(args.into_iter().map(str::to_owned)).expect("options")
}

/// The backend wgpu picked is the one CI asked for (`PATINA_EXPECT_GPU_BACKEND`), when it asks.
fn expect_backend(report: &Report) {
    if let Ok(expect) = std::env::var("PATINA_EXPECT_GPU_BACKEND") {
        assert_eq!(
            report.environment.backend.to_ascii_lowercase(),
            expect.to_ascii_lowercase(),
            "{} ran on another backend",
            report.renderer
        );
    }
}

fn current(scene: &str, presorted: bool) -> Report {
    let report = run::<Current>(&options(scene, "native", presorted), Instant::now())
        .expect("current renderer");
    expect_backend(&report);
    report
}

fn lean(scene: &str, table_mode: &str, presorted: bool) -> Result<Report, String> {
    let report = run::<Lean>(&options(scene, table_mode, presorted), Instant::now())?;
    expect_backend(&report);
    Ok(report)
}

/// Given sprites in the current renderer's draw order, both renderers draw the same pixels on
/// each scene, in both lean table modes; each draws every sprite.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn both_renderers_draw_the_same_pixels_from_presorted_sprites() {
    for scene in [
        "sprites-10k",
        "textures-31",
        "tilemap",
        "text-glyphs",
        "lights-64",
        "ui-hud",
    ] {
        let reference = current(scene, true);
        assert_eq!(
            reference.frames.sprites_drawn, reference.scene.sprites,
            "{scene}"
        );
        for mode in ["native", "bounded"] {
            let other = lean(scene, mode, true).expect("lean renderer");
            assert_eq!(
                other.frames.sprites_drawn, reference.scene.sprites,
                "{scene} {mode}"
            );
            assert_eq!(
                other.capture_fnv1a64, reference.capture_fnv1a64,
                "{scene} {mode}: lean's pixels differ from the current renderer's"
            );
        }
    }
}

/// Recorded difference (hub #2970): handed sprites as generated, lean breaks ties between equal
/// feet by submission order where the current renderer breaks them by image, so overlapping
/// sprites of different images draw in another order and the pixels differ.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn as_generated_ties_draw_in_another_order_in_lean() {
    let reference = current("sprites-10k", false);
    let other = lean("sprites-10k", "native", false).expect("lean renderer");
    assert_eq!(other.frames.sprites_drawn, reference.frames.sprites_drawn);
    assert_ne!(other.capture_fnv1a64, reference.capture_fnv1a64);
}

/// Recorded difference (hub #2970): lean's PostLights take at most 256 lights a frame and drop
/// the rest without a word, where the current renderer draws every light.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn lights_beyond_256_are_dropped_by_lean_only() {
    let reference = current("lights-300", true);
    let other = lean("lights-300", "native", true).expect("lean renderer");
    assert_ne!(other.capture_fnv1a64, reference.capture_fnv1a64);
}

/// The real Meadowbrook template's first frame, extracted by the engine as the exported player
/// would draw it: both renderers draw the same pixels in both lean table modes, as extracted.
#[cfg(feature = "meadowbrook")]
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn both_renderers_draw_meadowbrook_alike() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("render_bench_meadowbrook");
    let scene = render_bench::meadowbrook::extract().expect("Meadowbrook extract");
    assert!(scene.sprites.len() > 300, "{}", scene.sprites.len());
    render_bench::scene_file::save(&scene, &dir).expect("scene file");
    let source = format!("file:{}", dir.display());
    let reference = current(&source, false);
    assert!(
        reference.frames.sprites_drawn > 60,
        "{}",
        reference.frames.sprites_drawn
    );
    for mode in ["native", "bounded"] {
        let other = lean(&source, mode, false).expect("lean renderer");
        assert_eq!(
            other.capture_fnv1a64, reference.capture_fnv1a64,
            "meadowbrook {mode}: lean's pixels differ from the current renderer's"
        );
    }
}

/// One frame drawn and read back.
fn draw<B: Bench>(bench: &mut B) -> Vec<u8> {
    bench.frame().expect("frame");
    bench.wait_idle().expect("idle");
    bench.capture().expect("capture")
}

/// Both renderers, resized to half size and back as a window is: they agree at each size, and
/// each draws the frame it drew before the resize.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn both_renderers_agree_through_a_resize_and_back() {
    let options = options("tilemap", "native", true);
    let mut scene = render_bench::scene::build("tilemap").expect("known scene");
    scene.presort();
    let mut old =
        Current::new(Current::device(false).expect("device"), &scene, &options).expect("current");
    let mut new = Lean::new(Lean::device(false).expect("device"), &scene, &options).expect("lean");
    let before = (draw(&mut old), draw(&mut new));
    assert!(before.0 == before.1, "before the resize");
    old.resize(640, 360).expect("current resize");
    new.resize(640, 360).expect("lean resize");
    let half = (draw(&mut old), draw(&mut new));
    assert_eq!(half.0.len(), 640 * 360 * 4);
    assert!(half.0 == half.1, "at half size");
    old.resize(1280, 720).expect("current resize");
    new.resize(1280, 720).expect("lean resize");
    let after = (draw(&mut old), draw(&mut new));
    assert!(
        after.0 == before.0 && after.1 == before.1,
        "back at full size"
    );
    let lit = render_bench::scene::build("lights-64").expect("known scene");
    let mut lit_new =
        Lean::new(Lean::device(false).expect("device"), &lit, &options).expect("lean");
    assert!(
        lit_new
            .resize(640, 360)
            .unwrap_err()
            .contains("sprite-only")
    );
}

/// Exercise a forced wgpu device loss with real textures, UI and lighting.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn current_recovers_a_lost_device_to_the_same_pixels() {
    for name in ["textures-256", "ui-hud", "lights-64"] {
        let scene = render_bench::scene::build(name).expect("known scene");
        let mut current = Current::new(
            Current::device(false).expect("device"),
            &scene,
            &options(name, "native", false),
        )
        .expect("current");
        let before = draw(&mut current);
        current.lose_and_recover_device().expect("recovery");
        let after = draw(&mut current);
        assert!(before == after, "{name} changed after device recovery");
        assert_eq!(current.drawn(), u64::try_from(scene.sprites.len()).unwrap());
    }
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn lean_recovers_a_lost_device_to_the_same_pixels() {
    let options = options("textures-31", "native", true);
    let mut scene = render_bench::scene::build("textures-31").expect("known scene");
    scene.presort();
    let reference = draw(
        &mut Current::new(Current::device(false).expect("device"), &scene, &options)
            .expect("current"),
    );
    let mut lean = Lean::new(Lean::device(false).expect("device"), &scene, &options).expect("lean");
    let before = draw(&mut lean);
    lean.lose_and_recover_device().expect("recovery");
    let after = draw(&mut lean);
    assert!(before == reference && after == before);
}

/// The lean `Renderer2d` has 31 usable texture slots: 256 images are refused when registered,
/// with the reason, while the current renderer draws them.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn more_images_than_lean_slots_are_refused_by_lean_only() {
    let reference = current("textures-256", false);
    assert_eq!(reference.frames.sprites_drawn, 4096);
    let error = lean("textures-256", "native", false).unwrap_err();
    assert!(error.contains("registering image 31 of 256"), "{error}");
}

/// The pipelined frames run with two in flight on both renderers. Lean, asked for timestamps,
/// times them on the GPU where the backend grants timestamp queries and says why not where it
/// does not; the current renderer, built here without `timestamps`, is never asked and says so.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn pipelined_frames_run_and_gpu_time_is_measured_or_explained() {
    let args = |timestamps: bool| {
        let mut a = vec![
            "--scene",
            "sprites-10k",
            "--warmup",
            "2",
            "--frames",
            "3",
            "--pipelined-frames",
            "6",
        ];
        if timestamps {
            a.push("--gpu-timestamps");
        }
        Options::parse(a.into_iter().map(str::to_owned)).expect("options")
    };
    let current = run::<Current>(&args(false), Instant::now()).expect("current renderer");
    let pipelined = current.pipelined.expect("pipelined frames");
    assert_eq!((pipelined.frames, pipelined.frames_in_flight), (6, 2));
    assert!(pipelined.frame_interval_ns.max > 0);
    assert_eq!(current.gpu_time.frame_span_ns, None);
    assert!(
        current
            .gpu_time
            .unavailable
            .as_deref()
            .is_some_and(|w| w.contains("not requested"))
    );
    // Without the `timestamps` feature the current renderer refuses to pretend.
    let refused = run::<Current>(&args(true), Instant::now()).expect_err("no timestamps");
    assert!(refused.contains("render-bench-current-timed"), "{refused}");

    let lean = run::<Lean>(&args(true), Instant::now()).expect("lean renderer");
    assert_eq!(lean.pipelined.expect("pipelined frames").frames, 6);
    assert!(lean.gpu_time.requested);
    match lean.gpu_time.frame_span_ns {
        Some(span) => {
            assert!(span.p50 > 0 && span.p50 <= span.max);
            assert_eq!(lean.gpu_time.unavailable, None);
        }
        None => assert!(lean.gpu_time.unavailable.is_some()),
    }
    let limits = lean.limits.expect("lean declares its limits");
    assert_eq!(
        (limits.post_lights, limits.lit_instances, limits.ui_quads),
        (256, 65_536, 65_536)
    );
    assert_eq!(lean.environment.vendor_id, current.environment.vendor_id);
}

/// Compare complete readbacks on ordinary (unsorted) input. Include one more
/// visible image than the table holds so fallback cannot silently drop it.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn current_texture_arrays_match_bounded_order_and_fall_back_over_capacity() {
    for name in ["textures-31", "textures-256", "textures-257", "sprites-10k"] {
        let source = if name == "textures-257" {
            "textures-256"
        } else {
            name
        };
        let mut scene = render_bench::scene::build(source).unwrap();
        if name == "textures-257" {
            scene.images.push(scene.images[0].clone());
            scene.sprites.push(render_bench::scene::Sprite {
                image: 256,
                pos: [4, 4],
                id: u64::MAX,
                layer: 1,
                ..scene.sprites[0]
            });
        }
        let gpu = Current::device(false).expect("device");
        let arrays_supported = gpu.supports_sprite_arrays();
        let arrays = arrays_supported && name != "textures-257";
        let mut native = Current::new(gpu, &scene, &options(source, "native", false)).unwrap();
        let mut bounded = Current::new(
            Current::device(false).unwrap(),
            &scene,
            &options(source, "bounded", false),
        )
        .unwrap();
        let reference = draw(&mut bounded);
        let bounded_draws = bounded.frame().unwrap();
        let expected = if arrays { 2 } else { bounded_draws };
        assert!(bounded_draws > 2);
        for _ in 0..2 {
            assert_eq!(native.frame().unwrap(), expected, "{name}");
            native.wait_idle().unwrap();
            assert_eq!(native.drawn(), u64::try_from(scene.sprites.len()).unwrap());
            assert!(
                native.capture().unwrap() == reference,
                "different pixels in {name}"
            );
        }
        // Cull the 257th image, leaving a smaller table. Expanding the
        // viewport must select bounded batches again with no stale slots.
        if name == "textures-257" {
            for renderer in [&mut native, &mut bounded] {
                renderer.resize(320, 180).unwrap();
            }
            assert!(draw(&mut native) == draw(&mut bounded));
            assert!(
                native.drawn() > 16 && native.drawn() < u64::try_from(scene.sprites.len()).unwrap()
            );
            if arrays_supported {
                assert_eq!(native.frame().unwrap(), 2);
            }
            native.resize(scene.width, scene.height).unwrap();
            assert_eq!(native.frame().unwrap(), bounded_draws);
            native.wait_idle().unwrap();
            assert!(native.capture().unwrap() == reference);
        }
    }
}
