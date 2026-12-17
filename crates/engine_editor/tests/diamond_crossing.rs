#![cfg(not(target_family = "wasm"))]
//! Optional native readback of the same saved project that runs on desktop and web.
//! From the workspace root, choose a fresh work directory and run
//!
//! ```sh
//! out="${CARGO_TARGET_DIR:-target}"
//! python3 tools/export_verify/build_scenes.py "$out/debug/patina-mcp" "$out/crossing-run" crossing linux
//! for backend in vulkan gl
//! do
//!   WGPU_BACKEND="$backend" PATINA_EXPECT_GPU_BACKEND="$backend" \
//!   PATINA_CROSSING_PROJECT="$out/crossing-run/crossing" \
//!   PATINA_CROSSING_PROOF="$out/crossing-run/studio-$backend" \
//!   cargo test -p engine_editor --test diamond_crossing -- --nocapture
//! done
//! ```
//!
//! The unsuffixed PNGs are native 320×180 Game frames. The matching -2x PNGs
//! are independent 640×360 readbacks of Studio's presentation pass.
use engine_core::Transform;
use engine_debug::RgbaImage;
use engine_ecs::physics2d::{Character2d, ColliderId};
use engine_editor::{
    GridProjection, StudioState,
    state::GAME_VIEW_PX,
    viewport_gpu::{StudioAtlasData, WgpuViewportRenderer},
};
use engine_render::{GpuContext, read_texture_rgba8};
use engine_scene::SceneEntityId;
use glam::{UVec2, Vec2};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

const ISO: GridProjection = GridProjection::Isometric2to1;

fn inputs() -> Option<(PathBuf, PathBuf)> {
    let project = env::var_os("PATINA_CROSSING_PROJECT");
    let proof = env::var_os("PATINA_CROSSING_PROOF");
    if project.is_none() && proof.is_none() {
        eprintln!("No Firefly Crossing project requested");
        return None;
    }
    // Cargo runs integration tests from the crate directory. Resolve both
    // explicit paths relative to the workspace, as in the commands above.
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap();
    let target = workspace.join(env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| "target".into()));
    let physical = target.canonicalize().expect("Cargo target directory");
    let under_target = |path: std::ffi::OsString| {
        let path = workspace.join(path);
        let rel = path
            .strip_prefix(&target)
            .or_else(|_| path.strip_prefix(&physical))
            .expect("use a subdirectory of the Cargo target directory");
        assert!(
            rel.file_name().is_some()
                && rel
                    .components()
                    .all(|c| matches!(c, std::path::Component::Normal(_)))
        );
        physical.join(rel)
    };
    let project = under_target(project.expect("set PATINA_CROSSING_PROJECT"));
    let proof = under_target(proof.expect("set PATINA_CROSSING_PROOF"));
    assert!(
        !proof.starts_with(&project),
        "keep readbacks outside the project"
    );
    fs::create_dir_all(&proof).unwrap();
    Some((project, proof))
}

fn capture(
    gpu: &GpuContext,
    renderer: &mut WgpuViewportRenderer,
    studio: &StudioState,
    out: &Path,
    label: &str,
) {
    let mut frame = |size: UVec2, suffix: &str| {
        let texture =
            renderer.render_game_frame_to_texture(&gpu.device, &gpu.queue, studio, size.x, size.y);
        let pixels = read_texture_rgba8(gpu, &texture).unwrap();
        let image = RgbaImage::from_raw(size.x, size.y, pixels).unwrap();
        let png = image.encode_png().unwrap();
        fs::write(out.join(format!("{label}{suffix}.png")), png).unwrap();
        image
    };
    let small = frame(GAME_VIEW_PX, "");
    let big = frame(GAME_VIEW_PX * 2, "-2x");
    let (pixels, _) = small.rgba8.as_chunks::<4>();
    assert!(
        pixels.iter().any(|p| *p != pixels[0]),
        "blank {label} frame"
    );
    for y in 0..big.height {
        for x in 0..big.width {
            assert_eq!(
                big.pixel(x, y),
                small.pixel(x / 2, y / 2),
                "{label} at {x},{y}"
            );
        }
    }
}

fn actor(studio: &StudioState, name: &str) -> SceneEntityId {
    studio
        .doc
        .entities
        .keys()
        .copied()
        .find(|&id| {
            studio
                .resolve_effective_components(id)
                .unwrap()
                .get("engine.name")
                .and_then(|v| v["value"].as_str())
                == Some(name)
        })
        .unwrap_or_else(|| panic!("Missing actor {name}"))
}

fn position(studio: &StudioState) -> Vec2 {
    let play = studio.pie.as_ref().unwrap();
    play.session
        .world()
        .get::<&Transform>(play.player_entity)
        .unwrap()
        .xy()
}

#[test]
fn crossing_right_behind_wren_in_front_of_bram_to_the_creekstones() {
    let Some((project, proof)) = inputs() else {
        return;
    };
    let expected =
        env::var("PATINA_EXPECT_GPU_BACKEND").expect("choose vulkan or gl for this readback");
    let gpu = GpuContext::new_headless_blocking(&Default::default()).expect("a real GPU adapter");
    let info = gpu.adapter.get_info();
    eprintln!("Firefly Crossing {:?} on {}", info.backend, info.name);
    assert_eq!(format!("{:?}", info.backend).to_lowercase(), expected);
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());

    let mut studio = StudioState::new_with_sample();
    let path = project.join("scenes/main.scene.json");
    let saved = fs::read(&path).unwrap();
    studio.open_project_directory(&project).unwrap();
    assert_eq!(studio.scene_path, path);
    assert_eq!(studio.doc.game_projection().unwrap(), ISO);
    assert_eq!(studio.camera().projection, ISO);
    assert_eq!(studio.view_revision(), 0);
    assert_eq!(studio.clamped_game_camera_center(), Vec2::splat(16.));
    let pip = actor(&studio, "Pip");
    let wren = actor(&studio, "Wren");
    let bram = actor(&studio, "Bram");
    for (x, npc) in [(48., wren), (80., bram)] {
        assert_eq!(
            studio.pick_entity_at(ISO.to_logical(Vec2::new(x, -16.))),
            Some(npc)
        );
    }
    capture(&gpu, &mut renderer, &studio, &proof, "edit");
    studio.start_play().unwrap();
    assert_eq!(position(&studio), Vec2::ZERO);
    assert_eq!(studio.camera().center_world, Vec2::new(0., 8.));
    capture(&gpu, &mut renderer, &studio, &proof, "play");
    // A screen-right stroke follows the logical (+x, -y) diagonal. Wren's
    // foot is at view (48, 16), Bram's at (80, 0). Pip stays on y = 8.
    let mut previous = 0.;
    for tick in 1..=60 {
        studio.step_play(0.05, Vec2::X);
        let at = position(&studio);
        let center = studio.camera().center_world;
        assert!(
            (at.x + at.y).abs() < 0.01 && (center.y - 8.).abs() < 0.01,
            "tick {tick}: {at:?}, {center:?}"
        );
        assert!(
            center.x >= previous - 0.001 && center.x <= at.x + 0.001,
            "tick {tick}: {at:?}, {center:?}"
        );
        previous = center.x;
        let (label, expected_x, top) = match tick {
            17 => ("wren", 48., Some(wren)),
            28 => ("bram", 80., Some(pip)),
            60 => ("wall", 104., None),
            _ => continue,
        };
        eprintln!("{label} tick {tick} logical {at:?}, camera {center:?}");
        assert!((at.x - expected_x).abs() < 2. && (center.x - at.x).abs() < 6.);
        if let Some(top) = top {
            let overlap = ISO.to_logical(Vec2::new(expected_x, -16.));
            assert_eq!(
                studio.pick_entity_at(overlap),
                Some(top),
                "front actor at {label}"
            );
        }
        capture(&gpu, &mut renderer, &studio, &proof, label);
    }

    // The 16×16 foot collider touches both solid cells. Still applying
    // motion must leave the actor in contact after the camera settles.
    let wall = Vec2::new(104., -104.);
    assert_eq!(position(&studio), wall);
    assert!(
        studio
            .camera()
            .center_world
            .abs_diff_eq(Vec2::new(104., 8.), 0.01)
    );
    studio.step_play(0.05, Vec2::X);
    assert_eq!(position(&studio), wall);
    let play = studio.pie.as_ref().unwrap();
    let contacts = play
        .session
        .world()
        .get::<&Character2d>(play.player_entity)
        .unwrap()
        .movement
        .contacts;
    assert!(
        matches!(
            contacts,
            [
                Some(ColliderId::EntityTile { x: 4, y: -3, .. }),
                Some(ColliderId::EntityTile { x: 3, y: -4, .. })
            ]
        ),
        "{contacts:?}"
    );
    studio.stop_play();
    assert_eq!(fs::read(path).unwrap(), saved);
    assert!(!studio.undo.is_dirty());
}
