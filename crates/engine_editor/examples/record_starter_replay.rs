//! Record three seconds of gameplay and the final game-camera frame from the downloadable starter.
//! Run with <project> <fresh session directory> on a host with a wgpu adapter.
#[cfg(not(target_family = "wasm"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use engine_debug::{
        BuildProvenanceV1, CameraSnapshotV1, MemoryClipboard, RgbaImage,
        debug_pins::{WritePinBundleArgs, write_local_pin_bundle},
        replay::SessionHeader,
        unproject_2d_pin,
    };
    use engine_editor::{
        StudioState, replay,
        viewport_gpu::{StudioAtlasData, WgpuViewportRenderer, game_frame_zoom},
    };
    use engine_render::{GpuContext, read_texture_rgba8};
    use engine_scene::SceneEntityId;
    use glam::Vec2;
    use std::{fs, path::PathBuf};

    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [project, dir] = args.as_slice() else {
        return Err("expected: <starter project> <new session directory>".into());
    };
    fs::create_dir(dir)?;
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(project)?;
    let mut recorder = replay::start_recording(
        dir,
        &studio,
        SessionHeader {
            schema_version: 1,
            fixed_hz: 20,
            session_seed: 0,
            encounter_seed: 0,
            starting_unix_secs: 0,
            starting_area: studio.doc.name.clone(),
            build: BuildProvenanceV1::default(),
        },
    )?;
    studio.start_play()?;
    for tick in 1..=60 {
        let movement = if tick <= 10 { Vec2::X } else { Vec2::ZERO };
        studio.step_play(0.05, movement);
        let mut intents = Vec::new();
        if tick == 30 {
            let guide = SceneEntityId(2);
            studio
                .interact_with_entity_in_play(guide)
                .ok_or("the starter guide did not speak")?;
            intents.push(replay::StudioIntent::Interact { target: guide });
        }
        replay::record_tick(&mut recorder, &studio, tick, movement, &intents)?;
    }
    drop(recorder);
    let gpu = GpuContext::new_headless_blocking(&Default::default())?;
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let size = [640, 360];
    // The clean frame is the game's view upscaled by this whole number, as the player does.
    let scale = game_frame_zoom(size.into());
    let texture =
        renderer.render_game_frame_to_texture(&gpu.device, &gpu.queue, &studio, size[0], size[1]);
    let image = RgbaImage::from_raw(size[0], size[1], read_texture_rgba8(&gpu, &texture)?)?;
    let pie = studio.pie.as_ref().ok_or("play session ended")?;
    let resolved = unproject_2d_pin(
        &pie.session.app.world,
        &pie.session.app.resources,
        &Default::default(),
        Vec2::new(320., 180.),
        None,
    );
    let pin = write_local_pin_bundle(WritePinBundleArgs {
        session_dir: dir,
        session_id: "starter",
        build: Default::default(),
        paused_at_frame: 60,
        paused_at_fixed_tick: 60,
        resolved_pin: &resolved,
        camera: CameraSnapshotV1 {
            position: studio.camera().center_world.to_array(),
            zoom: 1,
            zoom_steps: 0,
            viewport_logical_size: [size[0] / scale, size[1] / scale],
            viewport_surface_size: size,
            viewport_scale: scale,
            scene_density: 1,
            rig_look_at_xyh: None,
        },
        category: Default::default(),
        note: "Meadowbrook after walking and speaking to its guide.",
        clean_frame: &image,
        clipboard: &MemoryClipboard::default(),
    })?;
    println!("Recorded {}", pin.comment_dir.display());
    Ok(())
}

#[cfg(target_family = "wasm")]
fn main() {}
