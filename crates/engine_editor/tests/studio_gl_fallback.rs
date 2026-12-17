//! Exercise the real Studio launcher when Linux has software GL but no Vulkan driver.
#![cfg(target_os = "linux")]

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::process::Command;

fn capture(path: &Path, dimensions: (u32, u32)) -> Vec<u8> {
    let decoder = png::Decoder::new(BufReader::new(File::open(path).unwrap()));
    let mut reader = decoder.read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((frame.width, frame.height), dimensions);
    assert_eq!(frame.color_type, png::ColorType::Rgba);
    assert_eq!(frame.bit_depth, png::BitDepth::Eight);
    pixels.truncate(frame.buffer_size());
    pixels
}

#[test]
#[ignore = "requires Linux Mesa software GL with surfaceless EGL"]
fn studio_falls_back_to_gl_and_draws_meadowbrook_without_vulkan() {
    check_capture(true);
}

#[test]
#[ignore = "requires a Linux X11 display (e.g. xvfb-run) and Mesa software GL"]
fn studio_draws_a_window_without_vulkan() {
    check_capture(false);
}

fn check_capture(headless: bool) {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("no-vulkan-driver.json");
    let window = dir.path().join("studio.png");
    let game = dir.path().join("game.png");
    let mut studio = Command::new(env!("CARGO_BIN_EXE_patina-studio"));
    if headless {
        studio
            .arg("--headless")
            .env_remove("DISPLAY")
            .env("EGL_PLATFORM", "surfaceless");
    } else {
        studio
            .env_remove("PATINA_HEADLESS")
            .env_remove("EGL_PLATFORM")
            .env_remove("WAYLAND_DISPLAY");
    }
    let output = studio
        .current_dir(dir.path())
        .env("VK_DRIVER_FILES", &missing)
        .env("VK_ICD_FILENAMES", &missing)
        .env("LIBGL_ALWAYS_SOFTWARE", "1")
        .env("RUST_LOG", "engine_editor=info")
        .env_remove("WGPU_BACKEND")
        .args(["--size", "1280x800", "--screenshot"])
        .arg(&window)
        .arg("--screenshot-game-frame")
        .arg(&game)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{log}");
    assert!(log.contains("Patina Studio GPU backend: Gl"), "{log}");
    let capture_kind = if headless {
        "Saved headless Patina Studio screenshot"
    } else {
        "Saved Patina Studio window screenshot"
    };
    assert!(log.contains(capture_kind), "{log}");

    let window = capture(&window, (1280, 800));
    let game = capture(&game, (640, 360));
    // The editor needs both the dark panels and a populated viewport.
    let panel = engine_editor::theme::PATINA_DARK.bg_panel.to_array();
    let pixels = window.as_chunks::<4>().0;
    assert!(pixels.iter().filter(|p| **p == panel).count() > 10_000);
    let grass = pixels
        .iter()
        .filter(|[r, g, b, a]| *a == 255 && g > r && g > b && *g > 60)
        .count();
    assert!(grass > 30_000, "only {grass} meadow pixels");

    // Meadowbrook's grass, cottage walk, the player at spawn and the road east of them in the
    // game frame, which shows the game's 320 × 180 view at 2×.
    // Allow small differences in sRGB rounding between drivers.
    let rows = game.as_chunks::<4>().0.as_chunks::<640>().0;
    for (x, y, expected) in [
        (160, 40, [175, 233, 104]),
        (160, 180, [231, 195, 130]),
        (312, 185, [232, 186, 88]),
        (500, 260, [231, 195, 130]),
    ] {
        let pixel = rows[y][x];
        assert_eq!(pixel[3], 255);
        for (actual, want) in pixel.iter().zip(expected) {
            assert!(actual.abs_diff(want) <= 3, "at ({x}, {y}): {pixel:?}");
        }
    }
}
