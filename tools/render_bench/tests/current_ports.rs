//! Verify the current renderer independently with ENGINE_GPU_TESTS=1 and --features current.
#![cfg(all(not(target_family = "wasm"), feature = "current"))]

use render_bench::{Bench, Options, current::Current, scene};

fn options(mode: &str) -> Options {
    Options::parse(
        ["--scene", "textures-256", "--table-mode", mode]
            .into_iter()
            .map(str::to_owned),
    )
    .unwrap()
}

fn capture(renderer: &mut Current, arrays: bool) -> (u32, Vec<u8>) {
    let draws = renderer.frame().unwrap();
    renderer.wait_idle().unwrap();
    let pixels = renderer.capture().unwrap();
    let env = renderer.environment();
    if let Ok(expected) = std::env::var("PATINA_EXPECT_GPU_BACKEND") {
        assert!(
            env.backend.eq_ignore_ascii_case(&expected),
            "expected {expected}, got {}",
            env.backend
        );
    }
    let mode = if arrays { "binding array" } else { "bounded" };
    assert!(
        env.renderer_mode.contains(mode),
        "expected {mode}, got {}",
        env.renderer_mode
    );
    eprintln!(
        "{} {}: {} sprites, {draws} draws",
        env.backend,
        env.renderer_mode,
        renderer.drawn()
    );
    (draws, pixels)
}

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn repeated_recovery_preserves_batch_policy_and_pixels_across_the_table_limit() {
    for overflow in [false, true] {
        let mut scene = scene::build("textures-256").unwrap();
        if overflow {
            scene.images.push(scene.images[0].clone());
            scene.sprites.push(scene::Sprite {
                image: 256,
                pos: [4, 4],
                id: u64::MAX,
                layer: 1,
                ..scene.sprites[0]
            });
        }
        let gpu = Current::device(false).unwrap();
        let capable = gpu.supports_sprite_arrays();
        let mut native = Current::new(gpu, &scene, &options("native")).unwrap();
        let mut bounded =
            Current::new(Current::device(false).unwrap(), &scene, &options("bounded")).unwrap();
        let total = u64::try_from(scene.sprites.len()).unwrap();
        let mut original = None;
        // Shrink to cull the last image, then recover again at full size.
        // Both the forced bounded policy and the loss callback must survive.
        for pass in 0..=2 {
            let small = pass == 1;
            if pass != 0 {
                let (w, h) = if small {
                    (320, 180)
                } else {
                    (scene.width, scene.height)
                };
                for renderer in [&mut native, &mut bounded] {
                    renderer.resize(w, h).unwrap();
                    renderer.lose_and_recover_device().unwrap();
                }
            }
            let arrays = capable && (!overflow || small);
            let (runs, reference) = capture(&mut bounded, false);
            let (draws, pixels) = capture(&mut native, arrays);
            assert!(runs > 2);
            assert_eq!(draws, if arrays { 2 } else { runs });
            assert_eq!(native.drawn(), bounded.drawn());
            assert!(pixels == reference, "native pixels differ on pass {pass}");
            if small {
                assert!(native.drawn() > 0 && native.drawn() < total);
            } else {
                assert_eq!(native.drawn(), total);
                if let Some(first) = &original {
                    assert!(first == &pixels, "pixels changed after two recoveries");
                } else {
                    original = Some(pixels);
                }
            }
        }
    }
}
