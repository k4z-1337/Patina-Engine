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
        Current::new(Current::device().expect("device"), &scene, &options).expect("current");
    let mut new = Lean::new(Lean::device().expect("device"), &scene, &options).expect("lean");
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
    let mut lit_new = Lean::new(Lean::device().expect("device"), &lit, &options).expect("lean");
    assert!(
        lit_new
            .resize(640, 360)
            .unwrap_err()
            .contains("sprite-only")
    );
}

/// Lean loses its device on purpose and recovers it with its resources, then draws the same
/// frame as before and as the current renderer. One-sided: the current renderer has no
/// device-loss recovery to compare (it recovers a lost surface only).
#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn lean_recovers_a_lost_device_to_the_same_pixels() {
    let options = options("textures-31", "native", true);
    let mut scene = render_bench::scene::build("textures-31").expect("known scene");
    scene.presort();
    let reference = draw(
        &mut Current::new(Current::device().expect("device"), &scene, &options).expect("current"),
    );
    let mut lean = Lean::new(Lean::device().expect("device"), &scene, &options).expect("lean");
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
