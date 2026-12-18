//! The benchmark smoke CI runs on Mesa (lavapipe and llvmpipe): the 2D renderer draws scenes
//! in this process for a few frames. No timing is judged here, only that it runs and what it
//! draws: software rendering proves no real-GPU frame time.
//!
//! Needs a GPU (`ENGINE_GPU_TESTS=1`) and one test thread (Mesa's software drivers have
//! crashed when run side by side in parallel threads; HANDOFF item 156).
#![cfg(all(not(target_family = "wasm"), feature = "current"))]

use std::time::Instant;

use render_bench::current::Current;
use render_bench::report::{Environment, Report};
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
fn expect_backend(environment: &Environment, renderer: &str) {
    let Some(raw) = std::env::var_os("PATINA_EXPECT_GPU_BACKEND") else {
        return;
    };
    // A set variable always demands a backend; a blank one would otherwise pass anywhere.
    let expected = raw
        .to_str()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            panic!("PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name vulkan or gl, or unset it")
        });
    assert!(
        environment.backend.eq_ignore_ascii_case(expected),
        "PATINA_EXPECT_GPU_BACKEND={expected:?} but {renderer} ran on {} ({}); set WGPU_BACKEND={} so only that backend is enumerated",
        environment.backend,
        environment.adapter,
        expected
    );
}

/// `renderer`, once its device is on the backend CI asked for.
fn checked(renderer: Current) -> Current {
    expect_backend(&renderer.environment(), Current::RENDERER);
    renderer
}

fn current(scene: &str, presorted: bool) -> Report {
    let report = run::<Current>(&options(scene, "native", presorted), Instant::now())
        .expect("current renderer");
    expect_backend(&report.environment, &report.renderer);
    report
}

/// The renderer draws every sprite of each generated scene, as generated and presorted, and
/// the order it is handed them in does not change its pixels.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn current_draws_every_sprite_of_each_scene() {
    for scene in [
        "sprites-10k",
        "textures-31",
        "textures-256",
        "tilemap",
        "text-glyphs",
        "lights-64",
        "lights-300",
        "ui-hud",
    ] {
        let generated = current(scene, false);
        assert_eq!(
            generated.frames.sprites_drawn, generated.scene.sprites,
            "{scene}"
        );
        let presorted = current(scene, true);
        assert_eq!(
            presorted.capture_fnv1a64, generated.capture_fnv1a64,
            "{scene}: the renderer sorts its sprites itself"
        );
    }
}

/// The real Meadowbrook template's first frame, extracted by the engine as the exported player
/// would draw it, through the neutral scene file.
#[cfg(feature = "meadowbrook")]
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn current_draws_the_extracted_meadowbrook_scene() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("render_bench_meadowbrook");
    let scene = render_bench::meadowbrook::extract().expect("Meadowbrook extract");
    assert!(scene.sprites.len() > 300, "{}", scene.sprites.len());
    render_bench::scene_file::save(&scene, &dir).expect("scene file");
    let reference = current(&format!("file:{}", dir.display()), false);
    assert!(
        reference.frames.sprites_drawn > 60,
        "{}",
        reference.frames.sprites_drawn
    );
}

/// One frame drawn and read back.
fn draw<B: Bench>(bench: &mut B) -> Vec<u8> {
    bench.frame().expect("frame");
    bench.wait_idle().expect("idle");
    bench.capture().expect("capture")
}

/// The renderer, resized to half size and back as a window is, draws the frame it drew before
/// the resize.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn current_draws_the_same_frame_through_a_resize_and_back() {
    let options = options("tilemap", "native", true);
    let mut scene = render_bench::scene::build("tilemap").expect("known scene");
    scene.presort();
    let mut renderer = checked(
        Current::new(Current::device(false).expect("device"), &scene, &options).expect("current"),
    );
    let before = draw(&mut renderer);
    renderer.resize(640, 360).expect("resize");
    assert_eq!(draw(&mut renderer).len(), 640 * 360 * 4);
    renderer.resize(1280, 720).expect("resize");
    assert!(draw(&mut renderer) == before, "back at full size");
}

/// Exercise a forced wgpu device loss with real textures, UI and lighting.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn current_recovers_a_lost_device_to_the_same_pixels() {
    for name in ["textures-256", "ui-hud", "lights-64"] {
        let scene = render_bench::scene::build(name).expect("known scene");
        let mut current = checked(
            Current::new(
                Current::device(false).expect("device"),
                &scene,
                &options(name, "native", false),
            )
            .expect("current"),
        );
        let before = draw(&mut current);
        current.lose_and_recover_device().expect("recovery");
        let after = draw(&mut current);
        assert!(before == after, "{name} changed after device recovery");
        assert_eq!(current.drawn(), u64::try_from(scene.sprites.len()).unwrap());
    }
}

/// The pipelined frames run with two in flight. The renderer, built here without
/// `timestamps`, is never asked for GPU time and says so; asked anyway, it refuses and names the
/// timed binary.
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn pipelined_frames_run_and_missing_gpu_time_is_explained() {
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
    expect_backend(&current.environment, &current.renderer);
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
        let mut native =
            checked(Current::new(gpu, &scene, &options(source, "native", false)).unwrap());
        let mut bounded = checked(
            Current::new(
                Current::device(false).unwrap(),
                &scene,
                &options(source, "bounded", false),
            )
            .unwrap(),
        );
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
