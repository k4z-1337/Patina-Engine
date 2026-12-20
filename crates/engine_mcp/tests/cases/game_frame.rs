//! A read-only stdio agent captures Studio's shared map, including unsaved
//! changes. The reference is an independent readback of the same GPU texture.
use super::{
    Client, command,
    meadowbrook::meadowbrook_copy,
    studio_hosts::{MAIN, pump_while},
};
use base64::Engine;
use engine_debug::RgbaImage;
use engine_editor::{
    StudioState,
    viewport_gpu::{StudioAtlasData, WgpuViewportRenderer},
};
use engine_render::{GpuContext, read_texture_rgba8};
use engine_session::SESSION_DIR_ENV;
use serde_json::{Value, json};
use std::{fs, sync::Arc, thread, time::Duration};

#[test]
fn standalone_discovers_the_read_and_explains_why_it_needs_studio() {
    let project = meadowbrook_copy();
    let mut c = Client::with_capabilities(
        command(project.path(), "scenes/meadowbrook.scene.json", false),
        "game-frame",
        json!({}),
    );
    let listed = c.rpc("tools/list", json!({}));
    let tool = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "game_frame")
        .unwrap();
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    assert_eq!(tool["inputSchema"]["additionalProperties"], false);
    for name in ["crop", "state", "entity"] {
        assert!(
            tool["inputSchema"]["properties"][name].is_object(),
            "{name}"
        );
    }
    let docs = c.call("docs_search", json!({"query":"game frame"}), true);
    assert!(docs["matches"].as_array().unwrap().iter().any(|hit| {
        hit["tool"] == "game_frame"
            && hit["details"]
                .as_str()
                .is_some_and(|s| s.contains("640x360") && s.contains("game_frame_unavailable"))
    }));
    let before = c.call("history_list", json!({}), true);
    let refused = c.call("game_frame", json!({}), false);
    assert_eq!(refused["code"], "game_frame_unavailable");
    assert_eq!(refused["path"], "game_frame");
    assert_eq!(refused["got"], "standalone");
    assert!(refused["expected"].as_str().unwrap().contains("Studio"));
    assert!(refused["hint"].as_str().unwrap().contains("debug_session"));
    let invalid = c.call("game_frame", json!({"scale":2}), false);
    assert_eq!(invalid["code"], "invalid_arguments");
    assert_eq!(invalid["path"], "arguments");
    for args in [
        json!({"crop":[639,359,2,1]}),
        json!({"entity":"01"}),
        json!({"tick":50}),
    ] {
        let error = c.call("game_frame", args, false);
        assert_eq!(error["code"], "invalid_arguments");
        assert_eq!(error["mutated"], false);
    }
    assert_eq!(c.call("history_list", json!({}), true), before);
}

fn direct(studio: &StudioState, renderer: &mut WgpuViewportRenderer, gpu: &GpuContext) -> Vec<u8> {
    let texture = renderer.render_game_frame_to_texture(&gpu.device, &gpu.queue, studio, 640, 360);
    read_texture_rgba8(gpu, &texture).unwrap()
}

fn request(
    c: &mut Client,
    studio: &mut StudioState,
    renderer: &mut WgpuViewportRenderer,
    gpu: &GpuContext,
    args: Value,
) -> Value {
    thread::scope(|s| {
        let request =
            s.spawn(|| c.rpc("tools/call", json!({"name":"game_frame","arguments":args})));
        while !request.is_finished() {
            studio.pump_shared_session_with_renderer(renderer, &gpu.device, &gpu.queue);
            thread::sleep(Duration::from_millis(1));
        }
        request.join().unwrap()
    })
}

fn verify_crop<'a>(reply: &'a Value, full: &[u8], [x, y, w, h]: [u32; 4]) -> &'a Value {
    let result = &reply["result"];
    let data = &result["structuredContent"];
    assert_eq!(result["isError"], false, "{data}");
    assert_eq!(data["width"], w);
    assert_eq!(data["height"], h);
    assert!(data.get("image").is_none());
    assert_eq!(result["content"].as_array().unwrap().len(), 2);
    assert_eq!(
        serde_json::from_str::<Value>(result["content"][0]["text"].as_str().unwrap()).unwrap(),
        *data
    );
    let image = &result["content"][1];
    assert_eq!(image["mimeType"], "image/png");
    let png = base64::engine::general_purpose::STANDARD
        .decode(image["data"].as_str().unwrap())
        .unwrap();
    let got = RgbaImage::decode_png(&png).unwrap();
    assert_eq!((got.width, got.height), (w, h));
    let reference = RgbaImage::from_raw(640, 360, full.to_vec()).unwrap();
    for row in 0..h {
        for col in 0..w {
            assert_eq!(
                got.pixel(col, row),
                reference.pixel(x + col, y + row),
                "crop at {col},{row}"
            );
        }
    }
    data
}

pub(super) fn capture(
    c: &mut Client,
    studio: &mut StudioState,
    renderer: &mut WgpuViewportRenderer,
    gpu: &GpuContext,
    revision: u64,
    reference: &[u8],
) {
    let reply = request(c, studio, renderer, gpu, json!({}));
    let result = &reply["result"];
    let data = &result["structuredContent"];
    assert_eq!(result["isError"], false, "{data}");
    let info = gpu.adapter.get_info();
    assert_eq!(
        *data,
        json!({
            "revision":revision.to_string(),"width":640,"height":360,
            "backend":info.backend.to_str(),"adapter":info.name
        })
    );
    let content = result["content"].as_array().unwrap();
    assert_eq!(content.len(), 2);
    assert_eq!(
        serde_json::from_str::<Value>(content[0]["text"].as_str().unwrap()).unwrap(),
        *data
    );
    let image = &content[1];
    assert_eq!(image["type"], "image");
    assert_eq!(image["mimeType"], "image/png");
    let png = base64::engine::general_purpose::STANDARD
        .decode(image["data"].as_str().unwrap())
        .unwrap();
    eprintln!(
        "{} on {}: {} PNG bytes, {} response bytes",
        info.backend.to_str(),
        info.name,
        png.len(),
        serde_json::to_vec(&reply).unwrap().len()
    );
    assert!(u64::try_from(png.len()).unwrap() <= engine_mcp::embed::MAX_GAME_FRAME_PNG_BYTES);
    let got = RgbaImage::decode_png(&png).unwrap();
    assert_eq!((got.width, got.height), (640, 360));
    assert!(
        got.rgba8 == reference,
        "decoded game frame differs from the direct readback"
    );
    assert!(
        png == RgbaImage::from_raw(640, 360, reference.to_vec())
            .unwrap()
            .encode_png()
            .unwrap(),
        "PNG differs from the independently encoded game frame"
    );
}

#[test]
fn attached_reader_gets_studios_actual_edit_play_and_parked_frames() {
    let _gpu_guard = super::hold_headless_gpu();
    let expected = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let Ok(gpu) = GpuContext::new_headless_blocking(&Default::default()) else {
        assert!(
            expected.is_none(),
            "required adapter unavailable: {expected:?}"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let info = gpu.adapter.get_info();
    if let Some(backend) = expected {
        assert_eq!(info.backend.to_str(), backend);
    }
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    const NORTH: &str = "scenes/north.scene.json";
    let project = meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let dir = sessions.path().join("s");
    let saved = fs::read(root.join(MAIN)).unwrap();
    fs::copy(root.join(MAIN), root.join(NORTH)).unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&root).unwrap();
    studio.open_project_file(NORTH);
    studio.open_project_file(MAIN);
    studio.set_host_gpu(info.backend.to_str(), &info.name);
    studio.start_sharing(Some(&dir), Arc::new(|| {})).unwrap();
    let mut cmd = command(&root, MAIN, false);
    cmd.env(SESSION_DIR_ENV, &dir);
    let mut c = pump_while(&mut studio, || Client::launch(cmd));
    let session = pump_while(&mut studio, || c.call("session_info", json!({}), true));
    assert_eq!(session["permission"], "read");
    assert_eq!(session["execute"], false);
    assert_eq!(session["hosted_by"], "studio");
    // GPU metadata alone cannot serve a capture in a pump without a renderer.
    let refused = pump_while(&mut studio, || c.call("game_frame", json!({}), false));
    assert_eq!(refused["code"], "game_frame_unavailable");
    let original = direct(&studio, &mut renderer, &gpu);
    let center = studio.clamped_game_camera_center();
    studio
        .move_entity_to(
            engine_scene::SceneEntityId(2),
            center + glam::Vec2::new(64., -32.),
            None,
        )
        .unwrap();
    let revision = studio.undo.revision();
    assert_ne!(revision.to_string(), session["revision"]);
    let edit = direct(&studio, &mut renderer, &gpu);
    assert!(edit != original, "the unsaved edit must be visible");
    let before = pump_while(&mut studio, || c.call("history_list", json!({}), true));
    capture(&mut c, &mut studio, &mut renderer, &gpu, revision, &edit);

    studio.start_play().unwrap();
    studio
        .set_camera_center(center + glam::Vec2::new(40., 20.))
        .unwrap();
    let play = direct(&studio, &mut renderer, &gpu);
    assert!(play != edit, "Play must use a different camera");
    capture(&mut c, &mut studio, &mut renderer, &gpu, revision, &play);
    // Preserve a real script intent between the last fixed tick and this sample.
    studio.step_play(0.05, glam::Vec2::X);
    studio.interact_with_entity_in_play(engine_scene::SceneEntityId(2));
    let moving = direct(&studio, &mut renderer, &gpu);
    let pie = studio.pie.as_ref().unwrap();
    let actor = pie.session.map.ecs_to_scene[&pie.player_entity]
        .0
        .to_string();
    let pos = pie
        .session
        .world()
        .get::<&engine_core::Transform>(pie.player_entity)
        .unwrap()
        .xy();
    let crop = [171, 39, 303, 221];
    let args = json!({"crop":crop,"entity":actor});
    let paired = request(&mut c, &mut studio, &mut renderer, &gpu, args.clone());
    let data = verify_crop(&paired, &moving, crop);
    let frame = &data["frames"][0];
    assert_eq!(frame["scene"], MAIN);
    assert_eq!(frame["mode"], "play");
    assert_eq!(frame["checkpoint"], "live");
    assert_eq!(frame["play_revision"], revision.to_string());
    assert_eq!(frame["tick"], "1");
    assert_eq!(frame["script_tick"], "2");
    assert_eq!(frame["crop"], json!(crop));
    assert_eq!(frame["rect"], json!([0, 0, crop[2], crop[3]]));
    assert_eq!(frame["player"]["id"], actor);
    let actual: [f32; 2] = serde_json::from_value(frame["player"]["xy"].clone()).unwrap();
    assert_eq!(actual, pos.to_array());
    assert_eq!(frame["entities"], json!([frame["player"]]));
    assert_eq!(frame["camera"]["projection"], "orthogonal");
    let repeated = request(&mut c, &mut studio, &mut renderer, &gpu, args);
    assert_eq!(paired["result"], repeated["result"]);
    assert_eq!(studio.pie.as_ref().unwrap().world_tick, 1);
    let crop_only = request(
        &mut c,
        &mut studio,
        &mut renderer,
        &gpu,
        json!({"crop":[639,359,1,1]}),
    );
    assert!(
        verify_crop(&crop_only, &moving, [639, 359, 1, 1])
            .get("frames")
            .is_none()
    );
    studio.stop_play();

    // Another map is in Play. A reader still gets the shared map's unsaved
    // edit without changing the active tab, Play, camera, or map history.
    studio.open_project_file(NORTH);
    studio.start_play().unwrap();
    let active = direct(&studio, &mut renderer, &gpu);
    assert!(active != edit);
    let active_revision = studio.undo.revision();
    let camera = studio.camera_center();
    capture(&mut c, &mut studio, &mut renderer, &gpu, revision, &edit);
    let paired = request(
        &mut c,
        &mut studio,
        &mut renderer,
        &gpu,
        json!({"state":true,"crop":crop}),
    );
    let frame = &verify_crop(&paired, &edit, crop)["frames"][0];
    assert_eq!(frame["scene"], MAIN);
    assert_eq!(frame["mode"], "edit");
    assert!(frame["player"].is_null() && frame["tick"].is_null());
    let missing = request(
        &mut c,
        &mut studio,
        &mut renderer,
        &gpu,
        json!({"entity":u64::MAX.to_string()}),
    );
    assert_eq!(missing["result"]["isError"], true);
    assert_eq!(
        missing["result"]["structuredContent"]["code"],
        "game_frame_subject_unavailable"
    );
    assert_eq!(missing["result"]["content"].as_array().unwrap().len(), 1);
    assert!(studio.scene_path.ends_with(NORTH));
    assert!(studio.pie.is_some());
    assert_eq!(studio.camera_center(), camera);
    assert_eq!(studio.undo.revision(), active_revision);
    assert!(direct(&studio, &mut renderer, &gpu) == active);
    let after = pump_while(&mut studio, || c.call("history_list", json!({}), true));
    assert_eq!(after, before);
    assert_eq!(fs::read(root.join(MAIN)).unwrap(), saved);
    studio.stop_play();

    // A subsequent authored edit has a new revision, while the live player
    // remains at the original fork. The read reports both and adds no edit.
    studio.open_project_file(MAIN);
    studio.start_play().unwrap();
    let mut cmd = command(&root, MAIN, true);
    cmd.env(SESSION_DIR_ENV, &dir);
    let mut writer = pump_while(&mut studio, || Client::launch_as(cmd, "frame-writer"));
    let change = pump_while(&mut studio, || {
        writer.call("transaction_apply",json!({
        "expected_revision":revision.to_string(), "label":"Add terrain during Play", "dry_run":false,
        "edits":[{"op":"tile.paint","layer":"Ground","cell":[300,300],"tile":1}]
    }),true)
    });
    let current = studio.undo.revision();
    assert!(current > revision, "{change}");
    let paired = request(
        &mut c,
        &mut studio,
        &mut renderer,
        &gpu,
        json!({"state":true}),
    );
    let data = &paired["result"]["structuredContent"];
    assert_eq!(data["revision"], current.to_string());
    assert_eq!(data["frames"][0]["play_revision"], revision.to_string());
    assert_eq!(studio.undo.revision(), current);
    assert_eq!(fs::read(root.join(MAIN)).unwrap(), saved);
    studio.stop_play();
    studio.stop_sharing();
}

#[test]
fn standalone_and_gpu_shared_play_stepping_matches_game_frame_and_pins_replay() {
    // 1. Standalone refuses `viewport` `{"play": ...}` with `studio_play_unavailable`, while
    // `tool_search` and `docs_search` expose `play` without adding bytes to legacy `tools/list`.
    let standalone_proj = meadowbrook_copy();
    let mut standalone_cmd = command(standalone_proj.path(), MAIN, true);
    standalone_cmd.arg("--execute");
    let mut standalone = Client::with_capabilities(standalone_cmd, "play-standalone", json!({}));
    let searched = standalone.call("tool_search", json!({"name": "viewport"}), true);
    let vp_tool = &searched["matches"][0];
    assert_eq!(vp_tool["name"], "viewport");
    assert!(vp_tool["inputSchema"]["properties"]["play"].is_object());
    let docs = standalone.call("docs_search", json!({"query": "Studio Play step"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "viewport"),
        "{docs}"
    );
    let standalone_err = standalone.call("viewport", json!({"play": {"ticks": 1}}), false);
    assert_eq!(standalone_err["code"], "studio_play_unavailable");
    assert_eq!(standalone_err["got"], "standalone");
    assert_eq!(standalone_err["mutated"], false);

    // 2. Shared Studio + headless WgpuViewportRenderer: step Play via `viewport` `{"play": ...}`,
    // verify `game_frame(state: true)` pixels + `tick` + `state_digest` + `player`, and verify
    // `debug_pins` `source: "studio_play"` pin creation and journal replay!
    let _gpu_guard = super::hold_headless_gpu();
    let expected = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let Ok(gpu) = GpuContext::new_headless_blocking(&Default::default()) else {
        assert!(
            expected.is_none(),
            "required adapter unavailable: {expected:?}"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let info = gpu.adapter.get_info();
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let project = meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let dir = sessions.path().join("s");
    let pin_data = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&root).unwrap();
    studio.pin_store_root = Some(pin_data.path().to_path_buf());
    studio.set_host_gpu(info.backend.to_str(), &info.name);
    studio.start_sharing(Some(&dir), Arc::new(|| {})).unwrap();

    let mut cmd = command(&root, MAIN, true);
    cmd.arg("--execute").env(SESSION_DIR_ENV, &dir);
    let mut agent = pump_while(&mut studio, || Client::launch_as(cmd, "play-runner"));

    let view0 = pump_while(&mut studio, || agent.call("viewport", json!({}), true));
    let started = pump_while(&mut studio, || {
        agent.call(
            "viewport",
            json!({
                "expected_revision": view0["revision"],
                "expected_view_revision": view0["view_revision"],
                "dry_run": false,
                "ops": [{"op": "viewport.studio", "controls": {"playing": true}}]
            }),
            true,
        )
    });
    assert_eq!(started["display"]["playing"], true);

    let frame0 = request(
        &mut agent,
        &mut studio,
        &mut renderer,
        &gpu,
        json!({"state": true}),
    );
    let png0 = base64::engine::general_purpose::STANDARD
        .decode(frame0["result"]["content"][1]["data"].as_str().unwrap())
        .unwrap();
    let img0 = RgbaImage::decode_png(&png0).unwrap();
    assert_eq!(
        frame0["result"]["structuredContent"]["frames"][0]["tick"],
        "0"
    );

    let stepped = pump_while(&mut studio, || {
        agent.call(
            "viewport",
            json!({"play": {"ticks": 31, "movement": [-1.0, 0.0], "expected_tick": "0"}}),
            true,
        )
    });
    let greeted = pump_while(&mut studio, || {
        agent.call(
            "viewport",
            json!({
                "play": {
                    "ticks": 9,
                    "movement": [0.0, -1.0],
                    "interact": true,
                    "expected_tick": stepped["play"]["tick_after"]
                }
            }),
            true,
        )
    });
    assert_eq!(greeted["play"]["tick_after"], "40");
    assert_eq!(greeted["play"]["interacted"], "2");

    let frame40 = request(
        &mut agent,
        &mut studio,
        &mut renderer,
        &gpu,
        json!({"state": true}),
    );
    let data40 = &frame40["result"]["structuredContent"]["frames"][0];
    let png40 = base64::engine::general_purpose::STANDARD
        .decode(frame40["result"]["content"][1]["data"].as_str().unwrap())
        .unwrap();
    let img40 = RgbaImage::decode_png(&png40).unwrap();
    assert_ne!(
        img0.rgba8, img40.rgba8,
        "rendered game frame moved with live Play"
    );
    assert_eq!(data40["tick"], "40");
    assert_eq!(data40["script_tick"], greeted["play"]["script_tick"]);
    assert_eq!(data40["state_digest"], greeted["play"]["state_digest"]);

    // Pause with F9 (`comment_paused: true`) and create a live `studio_play` pin: `has_replay` is true!
    let _paused = pump_while(&mut studio, || {
        agent.call(
            "viewport",
            json!({
                "expected_revision": greeted["revision"],
                "expected_view_revision": greeted["view_revision"],
                "dry_run": false,
                "ops": [{"op": "viewport.studio", "controls": {"comment_paused": true}}]
            }),
            true,
        )
    });
    let pinned = thread::scope(|s| {
        let call = s.spawn(|| {
            agent.call(
                "debug_pins",
                json!({
                    "op": "create",
                    "source": "studio_play",
                    "expected_tick": "40",
                    "note": "Greeted Rowan via MCP Play step"
                }),
                true,
            )
        });
        while !call.is_finished() {
            studio.pump_shared_session_with_renderer(&mut renderer, &gpu.device, &gpu.queue);
            thread::sleep(Duration::from_millis(1));
        }
        call.join().unwrap()
    });
    assert_eq!(pinned["tick"], 40);
    assert_eq!(pinned["has_replay"], true, "{pinned}");

    studio.stop_play();
    studio.stop_sharing();
}
