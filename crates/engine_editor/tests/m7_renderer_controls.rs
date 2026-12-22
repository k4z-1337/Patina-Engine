//! Studio & MCP parity tests and real GPU execution proofs (Mesa Vulkan + Mesa GL fallback)
//! for M7 3D renderer controls (`#5507`).
#![cfg(not(target_family = "wasm"))]

use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use egui::{Id, Pos2, Rect, vec2};
use engine_editor::renderer3d_gpu::StudioRenderer3d;
use engine_editor::renderer3d_ui::{
    Renderer3dUiState, apply_renderer3d_patch, draw_renderer3d_controls_contents,
};
use engine_editor::runner::offscreen_device_with_instance;
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use engine_editor::{CameraRig3d, CommandAction, StudioState};
use engine_render::{ExternalTarget, wgpu};
use engine_scene::viewport::{
    Renderer3dPatch, Renderer3dQuality, Renderer3dResolution, Renderer3dShading, Renderer3dState,
    Renderer3dTonemap, ViewportOp,
};
use glam::UVec2;
use serde_json::{Value, json};

fn hold_headless_gpu() -> std::sync::MutexGuard<'static, ()> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    DEVICE.lock().unwrap_or_else(|e| e.into_inner())
}

fn build_test_box_glb() -> Vec<u8> {
    let positions: [[f32; 3]; 4] = [
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.5, -0.5],
        [-1.0, 1.5, -0.5],
    ];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut bin = Vec::new();
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for idx in indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let root = json!({
        "asset": { "version": "2.0", "generator": "patina-m7-test" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "Monolith", "mesh": 0 }],
        "meshes": [{
            "name": "MonolithMesh",
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "indices": 1,
                "material": 0
            }]
        }],
        "materials": [{
            "name": "BronzeSlab",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.78, 0.58, 0.36, 1.0],
                "metallicFactor": 0.25,
                "roughnessFactor": 0.45
            }
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 48 },
            { "buffer": 0, "byteOffset": idx_offset, "byteLength": 12 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 4,
                "type": "VEC3",
                "min": [-1.0, 0.0, -0.5],
                "max": [1.0, 1.5, 0.0]
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": 6,
                "type": "SCALAR"
            }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&root).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
    glb.extend_from_slice(&2_u32.to_le_bytes());
    glb.extend_from_slice(&u32::try_from(total_len).unwrap().to_le_bytes());
    glb.extend_from_slice(&u32::try_from(json_bytes.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&u32::try_from(bin.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

struct SharedBridgeClient {
    input: io::PipeWriter,
    replies: mpsc::Receiver<Value>,
    bridge: thread::JoinHandle<()>,
    reader: thread::JoinHandle<()>,
    id: u32,
}

fn pump<T>(studio: &mut StudioState, mut ready: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(v) = ready() {
            return v;
        }
        assert!(Instant::now() < deadline, "shared Studio host timed out");
        assert!(!studio.pump_shared_session().unwrap().closed);
        thread::sleep(Duration::from_millis(1));
    }
}

impl SharedBridgeClient {
    fn connect(studio: &mut StudioState, sessions: &Path, name: &str, write: bool) -> Self {
        let root = studio
            .files
            .project_root
            .as_ref()
            .unwrap()
            .canonicalize()
            .unwrap();
        let sessions = sessions.to_owned();
        let (stdin, input) = io::pipe().unwrap();
        let (output, stdout) = io::pipe().unwrap();
        let bridge = thread::spawn(move || {
            let grant = engine_session::Request {
                write,
                execute: false,
                scene: None,
            };
            let (stream, _) = engine_session::attach_in(&sessions, &root, &grant)
                .unwrap()
                .unwrap();
            engine_mcp::bridge(stream, BufReader::new(stdin), stdout).unwrap();
        });
        let (send, replies) = mpsc::channel();
        let reader = thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                if send
                    .send(serde_json::from_str(&line.unwrap()).unwrap())
                    .is_err()
                {
                    return;
                }
            }
        });
        let mut c = Self {
            input,
            replies,
            bridge,
            reader,
            id: 0,
        };
        let init = c.rpc(
            studio,
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": name, "version": "1" }
            }),
        );
        assert_eq!(init["protocolVersion"], "2025-11-25");
        writeln!(
            c.input,
            "{}",
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        .unwrap();
        c.input.flush().unwrap();
        c
    }

    fn rpc(&mut self, studio: &mut StudioState, method: &str, params: Value) -> Value {
        self.id += 1;
        let req = json!({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params});
        writeln!(self.input, "{req}").unwrap();
        self.input.flush().unwrap();
        let reply = pump(studio, || self.replies.try_recv().ok());
        assert_eq!(reply["id"], self.id, "{reply}");
        reply["result"].clone()
    }

    fn call(&mut self, studio: &mut StudioState, name: &str, args: Value, ok: bool) -> Value {
        let res = self.rpc(
            studio,
            "tools/call",
            json!({"name": name, "arguments": args}),
        );
        assert_eq!(res["isError"], !ok, "{res}");
        res["structuredContent"].clone()
    }

    fn close(self, studio: &mut StudioState) {
        drop(self.input);
        pump(studio, || {
            (self.bridge.is_finished() && self.reader.is_finished()).then_some(())
        });
        self.bridge.join().unwrap();
        self.reader.join().unwrap();
    }
}

#[test]
fn studio_ui_m7_renderer_controls_and_hosted_mcp_share_one_undoable_coalesced_command_bus() {
    let project = tempfile::tempdir().unwrap();
    let sessions_dir = tempfile::tempdir().unwrap();
    let sessions = sessions_dir.path().join("s");
    let root = project.path();

    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);
    fs::create_dir_all(root.join("models")).unwrap();
    fs::write(root.join("models/monolith.glb"), build_test_box_glb()).unwrap();

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();

    let mut agent = SharedBridgeClient::connect(&mut studio, &sessions, "m7-parity-agent", true);

    // 1. Studio toggles 3D view + M7 Native resolution via CommandAction, opens the M7 panel,
    //    and draws a full Studio UI frame without panic.
    studio.execute_command_action(CommandAction::ToggleView3d);
    studio.execute_command_action(CommandAction::ToggleRenderer3dResolution);
    assert_eq!(
        studio.renderer_3d().resolution,
        Renderer3dResolution::Native
    );

    let ctx = egui::Context::default();
    let mut ui_state = StudioUiInteraction::default();
    ui_state.renderer3d_ui.open = true;
    let raw_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
        ..Default::default()
    };
    let mut out1 = ctx.run_ui(raw_input.clone(), |root_ui| {
        draw_studio_ui(
            root_ui,
            &mut studio,
            &mut ui_state,
            egui::TextureId::Managed(0),
            egui::TextureId::Managed(1),
            1.0 / 60.0,
        );
    });
    out1.textures_delta.clear();

    // Also render the standalone M7 controls contents directly inside a clean test `Ui`.
    let mut out2 = ctx.run_ui(raw_input, |root_ui| {
        egui::CentralPanel::default().show(root_ui, |ui| {
            draw_renderer3d_controls_contents(ui, &mut studio, &mut ui_state.renderer3d_ui);
        });
    });
    out2.textures_delta.clear();

    // 2. Agent immediately observes Studio's Native resolution change over MCP `viewport {}`.
    let v1 = agent.call(&mut studio, "viewport", json!({}), true);
    assert_eq!(v1["renderer_3d"]["resolution"], "native");

    // 3. Continuous Studio slider drag coalesces 4 intermediate frames into 1 `viewport.undo` entry!
    let mut drag_ui = Renderer3dUiState::default();
    let slider_id = Id::unique("test_m7_scale_slider");
    for scale in [0.75, 1.0, 1.25, 1.5] {
        let g = drag_ui.gesture_for_widget(slider_id, true);
        assert!(g.is_some());
        apply_renderer3d_patch(
            &mut studio,
            Renderer3dPatch {
                scale_factor: Some(scale),
                ..Default::default()
            },
            g,
        );
    }
    drag_ui.release_finished_gesture(false);
    assert_eq!(studio.renderer_3d().scale_factor, 1.5);

    let v_after_drag = agent.call(&mut studio, "viewport", json!({}), true);
    assert_eq!(v_after_drag["renderer_3d"]["scale_factor"], 1.5);

    // One single `viewport.undo` over MCP reverts the entire 4-step Studio slider scrub back to 1.0!
    let v_undone_drag = agent.call(
        &mut studio,
        "viewport",
        json!({
            "expected_revision": v_after_drag["revision"],
            "expected_view_revision": v_after_drag["view_revision"],
            "dry_run": false,
            "ops": [{ "op": "viewport.undo" }]
        }),
        true,
    );
    assert_eq!(v_undone_drag["renderer_3d"]["scale_factor"], 1.0);
    assert_eq!(studio.renderer_3d().scale_factor, 1.0);

    // 4. Agent mutates M7 controls over MCP (`dry_run: true` first, then `dry_run: false`), and
    //    Studio sees every updated field immediately; `CommandAction::ResetRenderer3d` resets all
    //    34 fields to defaults and undoes cleanly!
    let mcp_patch = json!({
        "expected_revision": v_undone_drag["revision"],
        "expected_view_revision": v_undone_drag["view_revision"],
        "dry_run": true,
        "ops": [{
            "op": "viewport.set_renderer_3d",
            "renderer": {
                "msaa_samples": 4,
                "quality": "medium",
                "gl_quality_cap": "low",
                "tonemap": "aces_fitted",
                "shading": "stylized_banded",
                "wireframe_overlay": false,
                "exposure": 1.4,
                "time_of_day_hours": 18.0,
                "local_lights": false,
                "shadows": true,
                "shadow_cascades": 1,
                "shadow_resolution": 512,
                "sky_dome": true,
                "cloud_cover": 0.45,
                "height_fog": true,
                "fog_density": 0.7,
                "bloom": true,
                "bloom_intensity": 0.6,
                "grade": true,
                "grade_strength": 0.8,
                "vignette": true,
                "vignette_opacity": 0.25
            }
        }]
    });
    let mcp_preview = agent.call(&mut studio, "viewport", mcp_patch.clone(), true);
    assert_eq!(mcp_preview["renderer_3d"]["tonemap"], "aces_fitted");
    assert_eq!(
        studio.renderer_3d().tonemap,
        Renderer3dTonemap::PbrNeutral,
        "MCP dry_run left Studio untouched"
    );

    let mut mcp_commit = mcp_patch;
    mcp_commit["dry_run"] = json!(false);
    let _ = agent.call(&mut studio, "viewport", mcp_commit, true);
    let snap = studio.renderer_3d();
    assert_eq!(snap.msaa_samples, 4);
    assert_eq!(snap.quality, Renderer3dQuality::Medium);
    assert_eq!(snap.gl_quality_cap, Renderer3dQuality::Low);
    assert_eq!(snap.tonemap, Renderer3dTonemap::AcesFitted);
    assert_eq!(snap.shading, Renderer3dShading::StylizedBanded);
    assert!(!snap.wireframe_overlay);
    assert!(!snap.local_lights);
    assert_eq!(snap.shadow_cascades, 1);
    assert_eq!(snap.shadow_resolution, 512);
    assert!(snap.bloom && snap.grade && snap.vignette);

    studio.execute_command_action(CommandAction::ResetRenderer3d);
    assert_eq!(studio.renderer_3d(), Renderer3dState::default());

    let v_reset = agent.call(&mut studio, "viewport", json!({}), true);
    assert_eq!(v_reset["renderer_3d"]["resolution"], "pixel_art");
    let _ = agent.call(
        &mut studio,
        "viewport",
        json!({
            "expected_revision": v_reset["revision"],
            "expected_view_revision": v_reset["view_revision"],
            "dry_run": false,
            "ops": [{ "op": "viewport.undo" }]
        }),
        true,
    );
    assert_eq!(studio.renderer_3d(), snap);

    agent.close(&mut studio);
}

#[test]
fn studio_embedded_m7_gpu_renderer_executes_all_controls_and_reports_runtime_status() {
    let _gpu_lock = hold_headless_gpu();
    let expected_backend = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let required = expected_backend.is_some()
        || std::env::var("ENGINE_GPU_TESTS")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    let (instance, adapter, device, queue) = match offscreen_device_with_instance() {
        Ok(t) => t,
        Err(err) => {
            assert!(!required, "GPU required for M7 Studio test: {err}");
            eprintln!("skipped: no headless GPU adapter ({err})");
            return;
        }
    };
    let info = adapter.get_info();
    if let Some(exp) = expected_backend {
        assert!(
            info.backend.to_str().eq_ignore_ascii_case(&exp),
            "expected GPU backend {exp}, got {:?} ({})",
            info.backend,
            info.name
        );
    }

    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);
    fs::create_dir_all(root.join("models")).unwrap();
    fs::write(root.join("models/monolith.glb"), build_test_box_glb()).unwrap();

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.execute_command_action(CommandAction::ToggleView3d);

    let mut r3d = StudioRenderer3d::new(instance, adapter, device.clone(), queue, None, 320, 180);

    // 1. Default Route A (`PixelArt`): `native_size_px == [0, 0]`, 2 shadow cascades, sky drawn.
    let st_pixel = r3d.render_studio_3d(None, &studio, [320, 180], None);
    assert!(st_pixel.active);
    assert_eq!(st_pixel.surface, Some("viewport_3d"));
    assert_eq!(st_pixel.output_size_px, [320, 180]);
    assert_eq!(st_pixel.native_size_px, [0, 0]);
    assert_eq!(st_pixel.effective_msaa_samples, 1);
    assert!(st_pixel.native_target_error.is_none());
    assert_eq!(st_pixel.shadow_passes, 2);
    assert!(st_pixel.shadow_atlas_bytes > 0);
    assert!(st_pixel.sky_drawn);
    let px_pixel_art = r3d.readback_rgba8().unwrap();
    assert_eq!(px_pixel_art.len(), 320 * 180 * 4);

    // 2. Route B (`Native`) across `0.5×`, `1.0×`, `1.5×`, and `4×` MSAA negotiation.
    let set = |studio: &mut StudioState, patch: Renderer3dPatch| {
        let rev = studio.view_revision();
        studio
            .apply_viewport(&[ViewportOp::SetRenderer3d { renderer: patch }], rev, false)
            .unwrap();
    };

    set(
        &mut studio,
        Renderer3dPatch {
            resolution: Some(Renderer3dResolution::Native),
            scale_factor: Some(0.5),
            msaa_samples: Some(1),
            ..Default::default()
        },
    );
    let st_half = r3d.render_studio_3d(None, &studio, [320, 180], None);
    assert_eq!(st_half.native_size_px, [160, 90]);
    assert!(st_half.native_resampled);

    set(
        &mut studio,
        Renderer3dPatch {
            scale_factor: Some(1.0),
            msaa_samples: Some(4),
            ..Default::default()
        },
    );
    let st_msaa4 = r3d.render_studio_3d(None, &studio, [320, 180], None);
    assert_eq!(st_msaa4.native_size_px, [320, 180]);
    assert!(!st_msaa4.native_resampled);
    assert_eq!(st_msaa4.requested_msaa_samples, 4);
    if st_msaa4.msaa4_color_resolve && st_msaa4.msaa4_depth {
        assert_eq!(st_msaa4.effective_msaa_samples, 4);
        assert!(st_msaa4.msaa_fallback.is_none());
    } else {
        assert_eq!(st_msaa4.effective_msaa_samples, 1);
        assert!(
            st_msaa4.msaa_fallback.is_some(),
            "fallback reason must be reported when 4x MSAA is unsupported: {st_msaa4:?}"
        );
    }
    let px_native_1x = r3d.readback_rgba8().unwrap();
    assert_ne!(
        px_native_1x, px_pixel_art,
        "Native M7 route must produce distinct pixels from PixelArt 320x180 route"
    );

    set(
        &mut studio,
        Renderer3dPatch {
            scale_factor: Some(1.5),
            msaa_samples: Some(1),
            ..Default::default()
        },
    );
    let st_super = r3d.render_studio_3d(None, &studio, [320, 180], None);
    assert_eq!(st_super.native_size_px, [480, 270]);
    assert!(st_super.native_resampled);

    // 3. Oversized native target refusal (`native_target_too_large`) leaves output untouched and
    //    reports structured `native_target_error` without panic.
    let max_dim = st_super.max_texture_dimension_2d;
    if max_dim <= 16_384 {
        set(
            &mut studio,
            Renderer3dPatch {
                scale_factor: Some(2.0),
                ..Default::default()
            },
        );
        let wide = (max_dim / 2).saturating_add(16).min(max_dim);
        let big_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("m7_oversized_probe"),
            size: wgpu::Extent3d {
                width: wide,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let st_err = r3d.render_studio_3d_into_external(
            &studio,
            &ExternalTarget {
                view: big_tex.create_view(&wgpu::TextureViewDescriptor::default()),
                size: UVec2::new(wide, 64),
                format: wgpu::TextureFormat::Rgba8Unorm,
            },
        );
        assert_eq!(st_err.native_target_error, Some("native_target_too_large"));
    }

    // 4. M4 Directional Shadows (`1` cascade -> `0` cascades with 0 B shadow atlas), M6 Sky/Fog,
    //    and M7 Bloom / Grade / Vignette / Tonemap / Shading + `.glb` Inspector GPU preview!
    set(
        &mut studio,
        Renderer3dPatch {
            scale_factor: Some(1.0),
            shadow_cascades: Some(1),
            ..Default::default()
        },
    );
    let st_c1 = r3d.render_studio_3d(None, &studio, [320, 180], None);
    assert_eq!(st_c1.shadow_passes, 1);

    set(
        &mut studio,
        Renderer3dPatch {
            shadows: Some(false),
            sky_dome: Some(false),
            ..Default::default()
        },
    );
    let st_no_sh_sky = r3d.render_studio_3d(None, &studio, [320, 180], None);
    assert_eq!(st_no_sh_sky.shadow_passes, 0);
    assert_eq!(st_no_sh_sky.shadow_atlas_bytes, 0);
    assert!(!st_no_sh_sky.sky_drawn);
    let px_no_sky = r3d.readback_rgba8().unwrap();

    set(
        &mut studio,
        Renderer3dPatch {
            shadows: Some(true),
            sky_dome: Some(true),
            height_fog: Some(true),
            fog_density: Some(0.85),
            bloom: Some(true),
            bloom_threshold: Some(0.35),
            bloom_intensity: Some(0.75),
            grade: Some(true),
            grade_strength: Some(1.0),
            vignette: Some(true),
            vignette_opacity: Some(0.45),
            tonemap: Some(Renderer3dTonemap::AcesFitted),
            shading: Some(Renderer3dShading::StylizedBanded),
            ..Default::default()
        },
    );
    let st_full_m7 = r3d.render_studio_3d(None, &studio, [320, 180], None);
    assert!(st_full_m7.sky_drawn);
    assert!((st_full_m7.active_fog_density - 0.85).abs() < 1e-4);
    assert!(st_full_m7.bloom_active && st_full_m7.bloom_levels > 0);
    assert!(st_full_m7.grade_active);
    assert!(st_full_m7.vignette_active);
    let px_full_m7 = r3d.readback_rgba8().unwrap();
    assert_ne!(px_full_m7, px_no_sky);

    // 5. `.glb` Model Inspector live M7 GPU preview (`surface == Some("glb_inspector")`).
    let mut glb_rig = CameraRig3d::default();
    glb_rig.frame_sphere([0.0, 0.7, -0.15], 1.2);
    let st_glb = r3d.render_studio_3d(
        None,
        &studio,
        [320, 180],
        Some(("models/monolith.glb", glb_rig)),
    );
    assert!(st_glb.active);
    assert_eq!(st_glb.surface, Some("glb_inspector"));
    assert!(
        st_glb.drawn_submeshes >= 2,
        "expected .glb mesh + floor plinth submeshes: {st_glb:?}"
    );
    let wire = st_glb.wire();
    assert_eq!(wire["surface"], "glb_inspector");
    assert!(wire["shadow_atlas_bytes"].is_string());
}
