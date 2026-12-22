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
use engine_editor::renderer3d_gpu::{StudioRenderer3d, record_studio_renderer_3d_status};
use engine_editor::renderer3d_ui::{
    Renderer3dUiState, apply_renderer3d_patch, draw_inspector_header_button,
    draw_renderer3d_controls_contents,
};
use engine_editor::runner::offscreen_device_with_instance;
use engine_editor::state::STUDIO_COMMANDS;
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
        Self::connect_as(studio, sessions, name, write, false)
    }

    fn connect_as(
        studio: &mut StudioState,
        sessions: &Path,
        name: &str,
        write: bool,
        execute: bool,
    ) -> Self {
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
                execute,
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
            eprintln!("skipped: no GPU adapter");
            eprintln!("  offscreen GPU: {err}");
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

fn build_colored_box_glb(
    center: [f32; 3],
    half: f32,
    rgba: [f32; 4],
    pad_spaces: usize,
) -> Vec<u8> {
    let [cx, cy, cz] = center;
    let positions: [[f32; 3]; 8] = [
        [cx - half, cy - half, cz + half],
        [cx + half, cy - half, cz + half],
        [cx + half, cy + half, cz + half],
        [cx - half, cy + half, cz + half],
        [cx - half, cy - half, cz - half],
        [cx + half, cy - half, cz - half],
        [cx + half, cy + half, cz - half],
        [cx - half, cy + half, cz - half],
    ];
    let uvs: [[f32; 2]; 8] = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ];
    let indices: [u16; 36] = [
        0, 1, 2, 0, 2, 3, // +Z
        1, 5, 6, 1, 6, 2, // +X
        5, 4, 7, 5, 7, 6, // -Z
        4, 0, 3, 4, 3, 7, // -X
        3, 2, 6, 3, 6, 7, // +Y
        4, 5, 1, 4, 1, 0, // -Y
    ];
    // Embed a 4x4 white RGBA PNG texture so `.glb` reloads exercise `ImageAsset` + GPU texture
    // allocation and `AssetServer::unload` eviction!
    let tex_png = engine_debug::RgbaImage::from_raw(4, 4, vec![255_u8; 4 * 4 * 4])
        .unwrap()
        .encode_png()
        .unwrap();

    let mut bin = Vec::new();
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_bytes = bin.len();
    let uv_offset = bin.len();
    for uv in uvs {
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv_bytes = bin.len() - uv_offset;
    let idx_offset = bin.len();
    for idx in indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_bytes = bin.len() - idx_offset;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let png_offset = bin.len();
    bin.extend_from_slice(&tex_png);
    let png_bytes = tex_png.len();
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let root = json!({
        "asset": { "version": "2.0", "generator": "patina-m7-alignment-test" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "MarkerCube", "mesh": 0 }],
        "meshes": [{
            "name": "MarkerCubeMesh",
            "primitives": [{
                "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                "indices": 2,
                "material": 0
            }]
        }],
        "images": [{
            "bufferView": 3,
            "mimeType": "image/png"
        }],
        "textures": [{
            "source": 0
        }],
        "materials": [{
            "name": "MarkerCyan",
            "pbrMetallicRoughness": {
                "baseColorFactor": rgba,
                "baseColorTexture": { "index": 0 },
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9
            },
            "emissiveFactor": [rgba[0] * 0.6, rgba[1] * 0.6, rgba[2] * 0.6]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": pos_bytes },
            { "buffer": 0, "byteOffset": uv_offset, "byteLength": uv_bytes },
            { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_bytes },
            { "buffer": 0, "byteOffset": png_offset, "byteLength": png_bytes }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 8,
                "type": "VEC3",
                "min": [cx - half, cy - half, cz - half],
                "max": [cx + half, cy + half, cz + half]
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": 8,
                "type": "VEC2"
            },
            {
                "bufferView": 2,
                "componentType": 5123,
                "count": 36,
                "type": "SCALAR"
            }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&root).unwrap();
    json_bytes.extend(std::iter::repeat_n(b' ', pad_spaces * 4));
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

fn cyan_centroid(rgba8: &[u8], width: u32, height: u32) -> Option<(f64, f64, u32)> {
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut count = 0_u32;
    let w_usize = usize::try_from(width).unwrap();
    for y in 0..height {
        let row = usize::try_from(y).unwrap() * w_usize;
        for x in 0..width {
            let idx = (row + usize::try_from(x).unwrap()) * 4;
            let r = i32::from(rgba8[idx]);
            let g = i32::from(rgba8[idx + 1]);
            let b = i32::from(rgba8[idx + 2]);
            if b - r > 45 && g - r > 35 {
                sum_x += f64::from(x) + 0.5;
                sum_y += f64::from(y) + 0.5;
                count += 1;
            }
        }
    }
    (count > 0).then(|| (sum_x / f64::from(count), sum_y / f64::from(count), count))
}

fn srgb_u8_to_linear(c: u8) -> f64 {
    let s = f64::from(c) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        libm::pow((s + 0.055) / 1.055, 2.4)
    }
}

#[test]
fn studio_ui_m7_sliders_coalesce_move_plus_release_and_typing_and_ignore_unedited_blur() {
    use egui::accesskit::Role;
    use egui::{Event, Key, Modifiers, PointerButton};

    let mut studio = StudioState::new_with_sample();
    studio.execute_command_action(CommandAction::ToggleView3d);
    studio.execute_command_action(CommandAction::ToggleRenderer3dResolution);
    assert_eq!(
        studio.renderer_3d().resolution,
        Renderer3dResolution::Native
    );

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut r3d_ui = Renderer3dUiState::default();
    r3d_ui.open = true;

    let run_frame = |events: Vec<Event>,
                     studio: &mut StudioState,
                     r3d_ui: &mut Renderer3dUiState|
     -> Option<egui::accesskit::TreeUpdate> {
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 1100.0))),
            focused: true,
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                draw_renderer3d_controls_contents(ui, studio, r3d_ui);
            });
        });
        out.textures_delta.clear();
        out.platform_output.accesskit_update
    };

    // Frame 0: lay out controls and extract the first slider rail (`Scale factor`) and number box
    // (`Scale factor` SpinButton) plus the second slider's number box (`Exposure` SpinButton)
    // directly from the AccessKit tree.
    let tree = run_frame(Vec::new(), &mut studio, &mut r3d_ui).expect("accesskit tree");
    let mut sliders = Vec::new();
    let mut spin_buttons = Vec::new();
    for (_, node) in &tree.nodes {
        if let Some(b) = node.bounds() {
            let rect = Rect::from_min_max(
                Pos2::new(b.x0 as f32, b.y0 as f32),
                Pos2::new(b.x1 as f32, b.y1 as f32),
            );
            match node.role() {
                Role::Slider => sliders.push(rect),
                Role::SpinButton | Role::NumberInput => spin_buttons.push(rect),
                _ => {}
            }
        }
    }
    sliders.sort_by(|a, b| a.min.y.total_cmp(&b.min.y));
    spin_buttons.sort_by(|a, b| a.min.y.total_cmp(&b.min.y));
    assert!(
        sliders.len() >= 2 && spin_buttons.len() >= 2,
        "expected slider rails and number boxes in AccessKit tree (sliders={}, spins={})",
        sliders.len(),
        spin_buttons.len()
    );
    let scale_rail = sliders[0];
    let exposure_box = spin_buttons[1];

    // 1. Should-fix 6: real pointer drag where final `PointerMoved` AND `PointerButton(pressed: false)`
    //    arrive in the SAME release frame must still coalesce into ONE undo entry!
    let y = scale_rail.center().y;
    let p1 = Pos2::new(scale_rail.left() + scale_rail.width() * 0.20, y);
    let p2 = Pos2::new(scale_rail.left() + scale_rail.width() * 0.55, y);
    let p3 = Pos2::new(scale_rail.left() + scale_rail.width() * 0.88, y);

    run_frame(
        vec![
            Event::PointerMoved(p1),
            Event::PointerButton {
                pos: p1,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ],
        &mut studio,
        &mut r3d_ui,
    );
    let after_p1 = studio.renderer_3d().scale_factor;
    assert!(
        (after_p1 - 1.0).abs() > 0.05,
        "press on rail moved scale_factor: {after_p1}"
    );

    run_frame(vec![Event::PointerMoved(p2)], &mut studio, &mut r3d_ui);
    let after_p2 = studio.renderer_3d().scale_factor;
    assert!(after_p2 > after_p1 + 0.05, "{after_p2} > {after_p1}");

    // Same-frame move + release!
    run_frame(
        vec![
            Event::PointerMoved(p3),
            Event::PointerButton {
                pos: p3,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ],
        &mut studio,
        &mut r3d_ui,
    );
    let after_p3 = studio.renderer_3d().scale_factor;
    assert!(
        after_p3 > after_p2 + 0.05,
        "release-frame PointerMoved applied final value: {after_p3} > {after_p2}"
    );

    // One single `ViewportOp::Undo` must revert ALL three frames (including the move+release frame)
    // back to `1.0`!
    let rev = studio.view_revision();
    studio
        .apply_viewport(&[ViewportOp::Undo {}], rev, false)
        .unwrap();
    assert!(
        (studio.renderer_3d().scale_factor - 1.0).abs() < 1e-9,
        "one undo must restore pre-drag scale_factor 1.0, got {}",
        studio.renderer_3d().scale_factor
    );

    // 2. Minor 1a: leaving an unedited focused number box must NOT write its 4-decimal rounded text!
    let rev = studio.view_revision();
    studio
        .apply_viewport(
            &[ViewportOp::SetRenderer3d {
                renderer: Renderer3dPatch {
                    exposure: Some(1.123_456),
                    ..Default::default()
                },
            }],
            rev,
            false,
        )
        .unwrap();
    let rev_exact = studio.view_revision();
    let box_pos = exposure_box.center();

    // Click to enter keyboard-edit mode on Exposure's number box.
    run_frame(
        vec![
            Event::PointerMoved(box_pos),
            Event::PointerButton {
                pos: box_pos,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
            Event::PointerButton {
                pos: box_pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ],
        &mut studio,
        &mut r3d_ui,
    );
    // Leave focus via Tab + 3 idle frames (covering egui's 2-frame `lost_focus` window).
    run_frame(
        vec![Event::Key {
            key: Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }],
        &mut studio,
        &mut r3d_ui,
    );
    for _ in 0..3 {
        run_frame(Vec::new(), &mut studio, &mut r3d_ui);
    }
    assert_eq!(
        studio.renderer_3d().exposure,
        1.123_456,
        "unedited blur must preserve exact f64 bit-for-bit"
    );
    assert_eq!(
        studio.view_revision(),
        rev_exact,
        "unedited blur must record zero viewport edits"
    );

    // 3. Minor 1b: typing a multi-character value across frames coalesces into ONE undo entry!
    run_frame(
        vec![
            Event::PointerMoved(box_pos),
            Event::PointerButton {
                pos: box_pos,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
            Event::PointerButton {
                pos: box_pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ],
        &mut studio,
        &mut r3d_ui,
    );
    for ch in ["2", ".", "7", "5"] {
        run_frame(vec![Event::Text(ch.into())], &mut studio, &mut r3d_ui);
    }
    run_frame(
        vec![Event::Key {
            key: Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }],
        &mut studio,
        &mut r3d_ui,
    );
    assert!(
        (studio.renderer_3d().exposure - 2.75).abs() < 1e-6,
        "typed exposure took effect: {}",
        studio.renderer_3d().exposure
    );
    let rev_typed = studio.view_revision();
    studio
        .apply_viewport(&[ViewportOp::Undo {}], rev_typed, false)
        .unwrap();
    assert_eq!(
        studio.renderer_3d().exposure,
        1.123_456,
        "multi-keystroke number typing must undo in ONE step"
    );
}

#[test]
fn studio_m7_gpu_projection_alignment_light_linearity_glb_eviction_and_status_lifecycle() {
    use engine_scene::{SceneDocument, SceneEntityId};
    use glam::DVec3;

    let _gpu_lock = hold_headless_gpu();
    let expected_backend = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let required = expected_backend.is_some()
        || std::env::var("ENGINE_GPU_TESTS")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    let (instance, adapter, device, queue) = match offscreen_device_with_instance() {
        Ok(t) => t,
        Err(err) => {
            assert!(!required, "GPU required for M7 alignment test: {err}");
            eprintln!("skipped: no GPU adapter");
            eprintln!("  offscreen GPU: {err}");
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
    let sessions_dir = tempfile::tempdir().unwrap();
    let sessions = sessions_dir.path().join("s");
    let root = project.path();
    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);
    fs::create_dir_all(root.join("models")).unwrap();
    let glb_center = [1.35_f32, 0.85_f32, -0.45_f32];
    fs::write(
        root.join("models/marker.glb"),
        build_colored_box_glb(glb_center, 0.25, [0.05, 0.95, 1.0, 1.0], 0),
    )
    .unwrap();

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.execute_command_action(CommandAction::ToggleView3d);

    let set = |studio: &mut StudioState, patch: Renderer3dPatch| {
        let rev = studio.view_revision();
        studio
            .apply_viewport(&[ViewportOp::SetRenderer3d { renderer: patch }], rev, false)
            .unwrap();
    };

    // Place a single off-center bright cyan sphere entity in the map so its rendered pixel
    // centroid can be compared directly against `rig_3d().view3d_bounds(...).world_to_screen(...)`
    // at non-16:9 / non-320x180-multiple sizes (`1100x700` and `600x340`) in BOTH routes!
    let marker_pos = [-3.2_f64, 2.35_f64, -1.4_f64];
    let marker_id = SceneEntityId(77);
    let mut components = std::collections::BTreeMap::new();
    components.insert(
        "engine.transform".into(),
        json!({
            "xy": [marker_pos[0], marker_pos[1]],
            "z": marker_pos[2],
            "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "scale_xy": [0.55, 0.55],
            "scale_z": 0.55
        }),
    );
    components.insert(
        "engine.mesh3d".into(),
        json!({
            "source": "sphere",
            "glb": "",
            "tint": [0.02, 0.95, 1.0, 1.0],
            "cast_shadows": false,
            "receive_shadows": false
        }),
    );
    let mut doc_3d = SceneDocument::new_3d("Alignment3d");
    doc_3d.entities.insert(
        marker_id,
        engine_scene::EntityRecord {
            id: marker_id,
            prefab: None,
            components,
            extra: Default::default(),
        },
    );
    studio.doc = doc_3d;

    let rev = studio.view_revision();
    studio
        .apply_viewport(
            &[ViewportOp::SetCamera3d {
                camera: engine_scene::viewport::Camera3dPatch {
                    focus_m: Some([0.0, 1.0, 0.0]),
                    yaw_rad: Some(0.32),
                    pitch_rad: Some(-0.28),
                    distance_m: Some(9.5),
                    frame_selection: None,
                },
            }],
            rev,
            false,
        )
        .unwrap();

    set(
        &mut studio,
        Renderer3dPatch {
            sky_dome: Some(false),
            shadows: Some(false),
            height_fog: Some(false),
            bloom: Some(false),
            grade: Some(false),
            vignette: Some(false),
            tonemap: Some(Renderer3dTonemap::None),
            exposure: Some(1.6),
            ..Default::default()
        },
    );

    let mut r3d = StudioRenderer3d::new(
        instance,
        adapter.clone(),
        device.clone(),
        queue.clone(),
        None,
        600,
        340,
    );

    // 1. Blocker 1: Verify `viewport_3d` projection-to-pixel alignment at `1100x700` and `600x340`
    //    in BOTH `PixelArt` and `Native` routes (would fail by 45..105 px under `ScalingMode::Letterbox`!).
    for (route, max_err_px) in [
        (Renderer3dResolution::PixelArt, 4.0_f64),
        (Renderer3dResolution::Native, 2.5_f64),
    ] {
        set(
            &mut studio,
            Renderer3dPatch {
                resolution: Some(route),
                scale_factor: Some(1.0),
                msaa_samples: Some(1),
                ..Default::default()
            },
        );
        for [w, h] in [[1100_u32, 700_u32], [600_u32, 340_u32]] {
            let st = r3d.render_studio_3d(None, &studio, [w, h], None);
            assert!(st.active, "route={route:?} {w}x{h}: {st:?}");
            assert_eq!(st.output_size_px, [w, h]);
            let rgba = r3d.readback_rgba8().unwrap();
            let (cx, cy, count) = cyan_centroid(&rgba, w, h)
                .unwrap_or_else(|| panic!("cyan marker missing at {w}x{h} in {route:?}"));
            assert!(count >= 12, "marker pixel count={count} at {w}x{h}");
            let view = studio
                .rig_3d()
                .view3d_bounds(0.0, 0.0, f64::from(w), f64::from(h));
            let expected = view
                .world_to_screen(DVec3::from_array(marker_pos))
                .unwrap()
                .expect("marker inside frustum");
            let dx = (cx - expected.x).abs();
            let dy = (cy - expected.y).abs();
            assert!(
                dx <= max_err_px && dy <= max_err_px,
                "viewport_3d {route:?} {w}x{h}: shaded centroid ({cx:.2}, {cy:.2}) != projected ({:.2}, {:.2}), err=({dx:.2}, {dy:.2}) > {max_err_px}",
                expected.x,
                expected.y
            );
        }

        // Item 3 (#5543): Verify extreme wide (`4520x1200`, > 4096 ceiling) and thin (`600x30`,
        // < 64 floor) panels preserve aspect ratio and side-edge alignment (previously ~234 px off!).
        for [panel_w, panel_h] in [[4520_u32, 1200_u32], [600_u32, 30_u32]] {
            let st = r3d.render_studio_3d(None, &studio, [panel_w, panel_h], None);
            assert!(st.active, "route={route:?} {panel_w}x{panel_h}: {st:?}");
            let [tex_w, tex_h] = st.output_size_px;
            let rgba = r3d.readback_rgba8().unwrap();
            let (tex_cx, tex_cy, count) = cyan_centroid(&rgba, tex_w, tex_h).unwrap_or_else(|| {
                panic!("cyan marker missing at {panel_w}x{panel_h} ({tex_w}x{tex_h}) in {route:?}")
            });
            assert!(
                count >= 2,
                "marker pixel count={count} at {panel_w}x{panel_h}"
            );
            let panel_cx = tex_cx / f64::from(tex_w) * f64::from(panel_w);
            let panel_cy = tex_cy / f64::from(tex_h) * f64::from(panel_h);
            let view =
                studio
                    .rig_3d()
                    .view3d_bounds(0.0, 0.0, f64::from(panel_w), f64::from(panel_h));
            let expected = view
                .world_to_screen(DVec3::from_array(marker_pos))
                .unwrap()
                .expect("marker inside wide/thin frustum");
            let dx = (panel_cx - expected.x).abs();
            let dy = (panel_cy - expected.y).abs();
            let tol = if panel_h < 64 { 6.0 } else { max_err_px + 2.0 };
            assert!(
                dx <= tol && dy <= tol,
                "extreme panel {route:?} {panel_w}x{panel_h} (tex {tex_w}x{tex_h}): shaded ({panel_cx:.2}, {panel_cy:.2}) != projected ({:.2}, {:.2}), err=({dx:.2}, {dy:.2}) > {tol}",
                expected.x,
                expected.y
            );
        }

        // Also verify `.glb` Inspector alignment at `600x340` and `600x150`!
        let mut glb_rig = CameraRig3d::default();
        glb_rig.apply_state(engine_scene::viewport::Camera3dState {
            focus_m: [0.0, 0.5, 0.0],
            yaw_rad: 0.25,
            pitch_rad: -0.22,
            distance_m: 5.5,
        });
        for [w, h] in [[600_u32, 340_u32], [600_u32, 150_u32]] {
            let st =
                r3d.render_studio_3d(None, &studio, [w, h], Some(("models/marker.glb", glb_rig)));
            assert!(st.active);
            assert_eq!(st.surface, Some("glb_inspector"));
            let rgba = r3d.readback_rgba8().unwrap();
            let (cx, cy, count) = cyan_centroid(&rgba, w, h)
                .unwrap_or_else(|| panic!(".glb cyan marker missing at {w}x{h} in {route:?}"));
            assert!(count >= 8);
            let view = glb_rig.view3d_bounds(0.0, 0.0, f64::from(w), f64::from(h));
            let expected = view
                .world_to_screen(DVec3::new(
                    f64::from(glb_center[0]),
                    f64::from(glb_center[1]),
                    f64::from(glb_center[2]),
                ))
                .unwrap()
                .expect(".glb marker inside frustum");
            let dx = (cx - expected.x).abs();
            let dy = (cy - expected.y).abs();
            assert!(
                dx <= max_err_px && dy <= max_err_px,
                "glb_inspector {route:?} {w}x{h}: shaded centroid ({cx:.2}, {cy:.2}) != projected ({:.2}, {:.2}), err=({dx:.2}, {dy:.2}) > {max_err_px}",
                expected.x,
                expected.y
            );
        }
    }

    // Near the side edge of a very wide panel, where rounding a size shows most.
    let rev = studio.view_revision();
    studio
        .apply_viewport(
            &[ViewportOp::SetCamera3d {
                camera: engine_scene::viewport::Camera3dPatch {
                    focus_m: Some([0.0, 1.0, 0.0]),
                    yaw_rad: Some(0.0),
                    pitch_rad: Some(0.0),
                    distance_m: Some(9.5),
                    frame_selection: None,
                },
            }],
            rev,
            false,
        )
        .unwrap();
    for route in [Renderer3dResolution::PixelArt, Renderer3dResolution::Native] {
        set(
            &mut studio,
            Renderer3dPatch {
                resolution: Some(route),
                ..Default::default()
            },
        );
        for [w, h] in [[3840_u32, 721_u32], [6000, 100]] {
            let (wide, high) = (f64::from(w), f64::from(h));
            // A flat plate facing the camera, 2 m ahead: its middle projects to its centre.
            let x = 0.9 * (studio.rig_3d().fov_y_rad * 0.5).tan() * 2.0 * wide / high;
            let plate = studio.doc.entities.get_mut(&marker_id).unwrap();
            plate.components.insert(
                "engine.transform".into(),
                json!({"xy": [x, 1.0], "z": 7.5, "scale_xy": [0.6, 0.3], "scale_z": 0.001}),
            );
            plate.components.insert(
                "engine.mesh3d".into(),
                json!({"source": "box", "tint": [0.02, 0.95, 1.0, 1.0]}),
            );
            let st = r3d.render_studio_3d(None, &studio, [w, h], None);
            let [tex_w, tex_h] = st.output_size_px;
            let rgba = r3d.readback_rgba8().unwrap();
            let (cx, _, count) = cyan_centroid(&rgba, tex_w, tex_h).expect("the plate is drawn");
            let got = cx / f64::from(tex_w) * wide;
            assert!(
                count >= 8 && (got - 0.95 * wide).abs() <= 3.0,
                "{route:?} {w}x{h}: {got}, {count} px"
            );
        }
    }

    // 2. Minor 3 (#5528) & Minor 6 (#5543): 2D map entity at `y = 0` near the origin (`xy = [-3, 0]`,
    //    right over the `40x40` reference ground plane!) centers vertically on `world_to_screen`
    //    without its lower half being hidden by the ground plane (which lies under the object)!
    let mut doc_2d = SceneDocument::new_template("Alignment2d", 32);
    let ent_2d = SceneEntityId(5);
    let mut comps_2d = std::collections::BTreeMap::new();
    comps_2d.insert(
        "engine.transform".into(),
        json!({
            "xy": [-3.0, 0.0],
            "z": 0.0,
            "rotation_deg": 0.0,
            "scale_xy": [1.0, 1.0]
        }),
    );
    doc_2d.entities.insert(
        ent_2d,
        engine_scene::EntityRecord {
            id: ent_2d,
            prefab: None,
            components: comps_2d,
            extra: Default::default(),
        },
    );
    studio.doc = doc_2d;
    studio.selected_entity = Some(ent_2d);
    let rev = studio.view_revision();
    studio
        .apply_viewport(
            &[ViewportOp::SetCamera3d {
                camera: engine_scene::viewport::Camera3dPatch {
                    focus_m: Some([-3.0, 0.0, 0.0]),
                    yaw_rad: Some(0.0),
                    pitch_rad: Some(-0.22),
                    distance_m: Some(5.0),
                    frame_selection: None,
                },
            }],
            rev,
            false,
        )
        .unwrap();
    let _ = r3d.render_studio_3d(None, &studio, [600, 340], None);
    let rgba_2d = r3d.readback_rgba8().unwrap();
    // Selected proxy box uses teal `[102, 198, 184]` (`G - R > 40 && B - R > 30`).
    let mut sum_y_2d = 0.0_f64;
    let mut cnt_2d = 0_u32;
    for y in 0..340_u32 {
        let row = usize::try_from(y).unwrap() * 600;
        for x in 0..600_u32 {
            let idx = (row + usize::try_from(x).unwrap()) * 4;
            let r = i32::from(rgba_2d[idx]);
            let g = i32::from(rgba_2d[idx + 1]);
            let b = i32::from(rgba_2d[idx + 2]);
            if g - r > 35 && b - r > 25 {
                sum_y_2d += f64::from(y) + 0.5;
                cnt_2d += 1;
            }
        }
    }
    assert!(cnt_2d >= 50, "selected 2D proxy box visible ({cnt_2d} px)");
    let cy_2d = sum_y_2d / f64::from(cnt_2d);
    let exp_2d = studio
        .rig_3d()
        .view3d_bounds(0.0, 0.0, 600.0, 340.0)
        .world_to_screen(DVec3::new(-3.0, 0.0, 0.0))
        .unwrap()
        .unwrap();
    assert!(
        (cy_2d - exp_2d.y).abs() <= 3.5,
        "2D entity at y=0 near origin vertical centroid {cy_2d:.2} must align with outline center {:.2} without ground occlusion",
        exp_2d.y
    );

    // A taller or turned object in the same place shows down to its lowest point.
    for (scale_y, deg, reach) in [(4.0, 0.0, 2.0), (1.0, 45.0, 0.5_f64.sqrt())] {
        let own = &mut studio.doc.entities.get_mut(&ent_2d).unwrap().components;
        own.insert(
            "engine.transform".into(),
            json!({"xy": [-3.0, 0.0], "z": 0.0, "rotation_deg": deg, "scale_xy": [1.0, scale_y]}),
        );
        let _ = r3d.render_studio_3d(None, &studio, [600, 340], None);
        let rgba = r3d.readback_rgba8().unwrap();
        let teal = |px: &[u8; 4]| {
            let [r, g, b] = [px[0], px[1], px[2]].map(i32::from);
            g - r > 35 && b - r > 25
        };
        let (rows, _) = rgba.as_chunks::<{ 600 * 4 }>();
        let last = rows
            .iter()
            .rposition(|row| row.as_chunks::<4>().0.iter().any(teal))
            .expect("the object is drawn");
        let low = f64::from(u32::try_from(last).unwrap()) + 1.0;
        // Its front face is nearest, so that face's lowest point is the lowest on screen.
        let want = studio
            .rig_3d()
            .view3d_bounds(0.0, 0.0, 600.0, 340.0)
            .world_to_screen(DVec3::new(-3.0, -reach, 0.5))
            .unwrap()
            .unwrap();
        assert!(
            (low - want.y).abs() <= 3.0,
            "scale {scale_y}, {deg} degrees: drawn down to {low}, not {}",
            want.y
        );
    }

    // 3. Should-fix 4: `local_light_intensity` scales linearly (`2.0 -> ~2x`, `0.5 -> ~0.5x`), NOT quadratically!
    studio.doc.entities.clear();
    studio.selected_entity = None;
    let rev = studio.view_revision();
    studio
        .apply_viewport(
            &[ViewportOp::SetCamera3d {
                camera: engine_scene::viewport::Camera3dPatch {
                    focus_m: Some([1.8, 0.0, 1.5]),
                    yaw_rad: Some(0.0),
                    pitch_rad: Some(-0.95),
                    distance_m: Some(4.5),
                    frame_selection: None,
                },
            }],
            rev,
            false,
        )
        .unwrap();
    let sample_ground_linear_luma =
        |studio: &mut StudioState, r3d: &mut StudioRenderer3d, mult: f64| -> f64 {
            let rev = studio.view_revision();
            studio
                .apply_viewport(
                    &[ViewportOp::SetRenderer3d {
                        renderer: Renderer3dPatch {
                            resolution: Some(Renderer3dResolution::Native),
                            time_of_day_hours: Some(0.0),
                            exposure: Some(0.18),
                            tonemap: Some(Renderer3dTonemap::None),
                            shading: Some(Renderer3dShading::Pbr),
                            local_lights: Some(true),
                            local_light_intensity: Some(mult),
                            sky_dome: Some(false),
                            shadows: Some(false),
                            bloom: Some(false),
                            grade: Some(false),
                            vignette: Some(false),
                            ..Default::default()
                        },
                    }],
                    rev,
                    false,
                )
                .unwrap();
            let _ = r3d.render_studio_3d(None, studio, [320, 180], None);
            let px = r3d.readback_rgba8().unwrap();
            // Sample 9x9 patch around screen center (looking straight at ground under the fill light at `(1.8, 1.6, 1.5)`).
            let mut acc = 0.0_f64;
            for dy in -4_i32..=4 {
                for dx in -4_i32..=4 {
                    let x = usize::try_from(160 + dx).unwrap();
                    let y = usize::try_from(90 + dy).unwrap();
                    let idx = (y * 320 + x) * 4;
                    acc += 0.2126 * srgb_u8_to_linear(px[idx])
                        + 0.7152 * srgb_u8_to_linear(px[idx + 1])
                        + 0.0722 * srgb_u8_to_linear(px[idx + 2]);
                }
            }
            acc / 81.0
        };
    let l_zero = sample_ground_linear_luma(&mut studio, &mut r3d, 0.0);
    let l_half = sample_ground_linear_luma(&mut studio, &mut r3d, 0.5);
    let l_one = sample_ground_linear_luma(&mut studio, &mut r3d, 1.0);
    let l_two = sample_ground_linear_luma(&mut studio, &mut r3d, 2.0);
    let d_half = l_half - l_zero;
    let d_one = l_one - l_zero;
    let d_two = l_two - l_zero;
    assert!(
        d_one > 1e-4,
        "local light delta must be measurable: l0={l_zero}, l1={l_one}"
    );
    let ratio_two = d_two / d_one;
    let ratio_half = d_half / d_one;
    assert!(
        (1.75..=2.25).contains(&ratio_two),
        "local_light_intensity 2.0 must give ~2x linear contribution (not 4x): ratio={ratio_two:.3}"
    );
    assert!(
        (0.38..=0.62).contains(&ratio_half),
        "local_light_intensity 0.5 must give ~0.5x linear contribution (not 0.25x): ratio={ratio_half:.3}"
    );

    // 4. Should-fix 5: `.glb` reload evicts old assets from `AssetServer` & GPU caches without leak!
    set(
        &mut studio,
        Renderer3dPatch {
            shading: Some(Renderer3dShading::StylizedBanded),
            exposure: Some(1.4),
            ..Default::default()
        },
    );
    let mut glb_rig = CameraRig3d::default();
    glb_rig.apply_state(engine_scene::viewport::Camera3dState {
        focus_m: [0.0, 0.5, 0.0],
        yaw_rad: 0.2,
        pitch_rad: -0.2,
        distance_m: 5.5,
    });
    let _ = r3d.render_studio_3d(
        None,
        &studio,
        [320, 180],
        Some(("models/marker.glb", glb_rig)),
    );
    assert_eq!(r3d.inner_preview().cached_glb_count(), 1);
    assert_eq!(r3d.inner_preview().cached_glb_override_material_count(), 1);

    // Perform reload #1 to reach steady-state after initial pipeline warmup, then 4 more reloads.
    fs::write(
        root.join("models/marker.glb"),
        build_colored_box_glb([-1.1, 0.85, -0.45], 0.25, [0.05, 0.95, 1.0, 1.0], 1),
    )
    .unwrap();
    let _ = r3d.render_studio_3d(
        None,
        &studio,
        [320, 180],
        Some(("models/marker.glb", glb_rig)),
    );
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    let report_after_1 = r3d.inner_renderer().gpu().instance.generate_report();

    for step in 2..=5_usize {
        #[allow(clippy::cast_precision_loss)]
        let x_pos = -1.1_f32 + (step as f32) * 0.45;
        fs::write(
            root.join("models/marker.glb"),
            build_colored_box_glb([x_pos, 0.85, -0.45], 0.25, [0.05, 0.95, 1.0, 1.0], step),
        )
        .unwrap();
        let _ = r3d.render_studio_3d(
            None,
            &studio,
            [320, 180],
            Some(("models/marker.glb", glb_rig)),
        );
        assert_eq!(r3d.inner_preview().cached_glb_count(), 1);
        assert_eq!(r3d.inner_preview().cached_glb_override_material_count(), 1);
    }
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    if let (Some(r1), Some(r5)) = (
        report_after_1,
        r3d.inner_renderer().gpu().instance.generate_report(),
    ) {
        assert!(
            r5.hub.buffers.num_kept_from_user <= r1.hub.buffers.num_kept_from_user,
            "GPU user buffers leaked across .glb reloads: {} -> {}",
            r1.hub.buffers.num_kept_from_user,
            r5.hub.buffers.num_kept_from_user
        );
        assert!(
            r5.hub.textures.num_kept_from_user <= r1.hub.textures.num_kept_from_user,
            "GPU user textures leaked across .glb reloads: {} -> {}",
            r1.hub.textures.num_kept_from_user,
            r5.hub.textures.num_kept_from_user
        );
        assert!(
            r5.hub.bind_groups.num_kept_from_user <= r1.hub.bind_groups.num_kept_from_user,
            "GPU user bind_groups leaked across .glb reloads: {} -> {}",
            r1.hub.bind_groups.num_kept_from_user,
            r5.hub.bind_groups.num_kept_from_user
        );
    }

    // 5. Minor 2 (`vignette_active` honors quality tier clamping) + Should-fix 3 & Minor 6
    //    (`inactive_status()` clears active sizes/errors and publishes over hosted MCP!).
    for (q, expect_vig) in [
        (Renderer3dQuality::High, true),
        (Renderer3dQuality::Medium, true),
        (Renderer3dQuality::Low, false),
        (Renderer3dQuality::Off, false),
    ] {
        set(
            &mut studio,
            Renderer3dPatch {
                resolution: Some(Renderer3dResolution::Native),
                quality: Some(q),
                gl_quality_cap: Some(Renderer3dQuality::High),
                vignette: Some(true),
                vignette_opacity: Some(0.6),
                ..Default::default()
            },
        );
        let st_q = r3d.render_studio_3d(None, &studio, [320, 180], None);
        assert_eq!(
            st_q.vignette_active, expect_vig,
            "vignette_active mismatch at quality={q:?}: {st_q:?}"
        );
    }

    // Verify active -> inactive transition published on `display.studio.viewport.renderer_3d_status`
    // over hosted MCP!
    let snapshot_for = |studio: &StudioState, frame_id: u64| engine_debug::studio_stats::Snapshot {
        version: 1,
        frame_id,
        captured_unix_ms: 0,
        scene: studio.doc.name.clone(),
        playing: false,
        adapter: engine_debug::studio_stats::Adapter {
            name: info.name.clone(),
            driver: None,
            driver_info: None,
            backend: info.backend.to_str().to_owned(),
        },
        resolution: engine_debug::studio_stats::Resolution {
            window_px: [1280, 720],
            viewport_px: Some([600, 340]),
        },
        frame: Default::default(),
        cpu: Default::default(),
        gpu: Default::default(),
        memory: Default::default(),
        render: Default::default(),
        world: Default::default(),
        network: Default::default(),
    };
    // Item 4 (#5543): If a panic unwinds while `PreviewRenderer3d` has lent out `self.assets`,
    // `LentAssetServerGuard` restores `self.assets` so Studio's subsequent 3D frames still draw
    // loaded `.glb` meshes, built-in primitives, and 3D-LUT colour grading!
    set(
        &mut studio,
        Renderer3dPatch {
            quality: Some(Renderer3dQuality::High),
            grade: Some(true),
            grade_strength: Some(1.0),
            ..Default::default()
        },
    );
    let caught_oom = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        r3d.inner_preview_mut()
            .run_with_lent_assets_for_test(|_| panic!("simulated capture_3d GPU OOM"));
    }));
    assert!(caught_oom.is_err());
    let st_recovered = r3d.render_studio_3d(
        None,
        &studio,
        [320, 180],
        Some(("models/marker.glb", glb_rig)),
    );
    assert!(st_recovered.active);
    assert!(
        st_recovered.drawn_submeshes >= 2,
        "3D renderer lost meshes/materials after caught panic: {st_recovered:?}"
    );
    assert!(
        st_recovered.grade_active,
        "3D renderer lost 3D-LUT grade handle after caught panic: {st_recovered:?}"
    );

    // Minor 5a (#5543): Exercise `runner::sync_studio_renderer_3d_for_paint_jobs` directly across
    // a tessellated 3D Studio frame (`show_3d == true`) and a subsequent 2D Studio frame
    // (`show_3d == false`), proving the runner clears `renderer_3d_runtime_status` on 3D exit!
    let egui_ctx = egui::Context::default();
    let mut ui_inter = StudioUiInteraction::default();
    let r3d_tex = egui::TextureId::Managed(42);
    ui_inter.renderer3d_tex_id = Some(r3d_tex);
    let raw_in = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 680.0))),
        ..Default::default()
    };
    let mut out_3d = egui_ctx.run_ui(raw_in.clone(), |root_ui| {
        draw_studio_ui(
            root_ui,
            &mut studio,
            &mut ui_inter,
            egui::TextureId::Managed(0),
            r3d_tex,
            1.0 / 60.0,
        );
    });
    out_3d.textures_delta.clear();
    let jobs_3d = egui_ctx.tessellate(out_3d.shapes, 1.0);
    let changed_to_3d = engine_editor::runner::sync_studio_renderer_3d_for_paint_jobs(
        &mut studio,
        &ui_inter,
        &egui_ctx,
        None,
        &mut r3d,
        Some(r3d_tex),
        &jobs_3d,
    );
    assert!(changed_to_3d);
    // The panel is within the limits, so its picture has exactly the size the view passed on.
    let shown_px = ui_inter
        .renderer3d_pixel_size
        .map(|side| side.round() as u32);
    assert_eq!(
        studio.renderer_3d_status().unwrap().output_size_px,
        shown_px
    );
    assert_eq!(
        studio.renderer_3d_status().map(|s| (s.active, s.surface)),
        Some((true, Some("viewport_3d")))
    );
    studio.publish_display(snapshot_for(&studio, 1), &ui_inter);

    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    let mut agent = SharedBridgeClient::connect(&mut studio, &sessions, "m7-status-agent", false);
    let v_live = agent.call(&mut studio, "viewport", json!({}), true);
    assert_eq!(
        v_live["display"]["studio"]["viewport"]["renderer_3d_status"]["active"],
        true
    );
    assert_eq!(
        v_live["display"]["studio"]["viewport"]["renderer_3d_status"]["surface"],
        "viewport_3d"
    );

    // Toggle out of 3D view (`show_3d == false` in `paint_jobs`) and verify runner sync clears
    // `active`, `surface`, sizes, and errors!
    studio.execute_command_action(CommandAction::ToggleView3d);
    let mut out_2d = egui_ctx.run_ui(raw_in, |root_ui| {
        draw_studio_ui(
            root_ui,
            &mut studio,
            &mut ui_inter,
            egui::TextureId::Managed(0),
            r3d_tex,
            1.0 / 60.0,
        );
    });
    out_2d.textures_delta.clear();
    let jobs_2d = egui_ctx.tessellate(out_2d.shapes, 1.0);
    let changed_to_2d = engine_editor::runner::sync_studio_renderer_3d_for_paint_jobs(
        &mut studio,
        &ui_inter,
        &egui_ctx,
        None,
        &mut r3d,
        Some(r3d_tex),
        &jobs_2d,
    );
    assert!(
        changed_to_2d,
        "runner sync must detect 3D -> 2D deactivation"
    );
    studio.publish_display(snapshot_for(&studio, 2), &ui_inter);
    let v_inactive = agent.call(&mut studio, "viewport", json!({}), true);
    let st_wire = &v_inactive["display"]["studio"]["viewport"]["renderer_3d_status"];
    assert_eq!(st_wire["active"], false);
    assert!(st_wire["surface"].is_null());
    assert_eq!(st_wire["output_size_px"], json!([0, 0]));
    assert_eq!(st_wire["native_size_px"], json!([0, 0]));
    assert!(st_wire["native_target_error"].is_null());
    assert_eq!(st_wire["backend"], info.backend.to_str());
    assert!(st_wire["max_texture_dimension_2d"].as_u64().unwrap() >= 2048);

    agent.close(&mut studio);
}

fn pump_with_gpu<T>(
    studio: &mut StudioState,
    vp2d: &mut engine_editor::viewport_gpu::WgpuViewportRenderer,
    r3d: &mut StudioRenderer3d,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut ready: impl FnMut() -> Option<T>,
) -> T {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(v) = ready() {
            return v;
        }
        assert!(
            Instant::now() < deadline,
            "shared Studio GPU host timed out"
        );
        assert!(
            !studio
                .pump_shared_session_with_renderers(vp2d, r3d, None, device, queue)
                .unwrap()
                .closed
        );
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn hosted_mcp_capture_3d_uses_studio_renderer_supports_parked_maps_and_refuses_no_renderer_pump() {
    use engine_editor::viewport_gpu::{StudioAtlasData, WgpuViewportRenderer};

    let _gpu_lock = hold_headless_gpu();
    let expected_backend = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let required = expected_backend.is_some()
        || std::env::var("ENGINE_GPU_TESTS")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    let (instance, adapter, device, queue) = match offscreen_device_with_instance() {
        Ok(t) => t,
        Err(err) => {
            assert!(
                !required,
                "GPU required for hosted M7 capture_3d test: {err}"
            );
            eprintln!("skipped: no GPU adapter");
            eprintln!("  offscreen GPU: {err}");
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
    let sessions_dir = tempfile::tempdir().unwrap();
    let sessions = sessions_dir.path().join("s");
    let root = project.path();

    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);
    fs::create_dir_all(root.join("models")).unwrap();
    fs::write(root.join("models/monolith.glb"), build_test_box_glb()).unwrap();

    // Save a second map in the project so we can park the shared map behind it!
    let mut second_doc = engine_scene::SceneDocument::new_template("SecondMap", 32);
    second_doc.entities.clear();
    let second_path = root.join("scenes/second.scene.json");
    fs::create_dir_all(second_path.parent().unwrap()).unwrap();
    second_doc.save_to_path(&second_path).unwrap();

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    let shared_scene_path = studio.scene_path.clone();

    // Give the shared map a distinctive 3D camera yaw & Native M7 setting.
    let rev = studio.view_revision();
    studio
        .apply_viewport(
            &[
                ViewportOp::SetCamera3d {
                    camera: engine_scene::viewport::Camera3dPatch {
                        yaw_rad: Some(1.23),
                        distance_m: Some(14.5),
                        ..Default::default()
                    },
                },
                ViewportOp::SetRenderer3d {
                    renderer: Renderer3dPatch {
                        resolution: Some(Renderer3dResolution::Native),
                        exposure: Some(1.45),
                        ..Default::default()
                    },
                },
            ],
            rev,
            false,
        )
        .unwrap();
    let shared_view_rev = studio.view_revision();
    let shared_doc_rev = studio.undo.revision();

    let mut vp2d = WgpuViewportRenderer::new(&device, &queue, &StudioAtlasData::build());
    let mut r3d = StudioRenderer3d::new(
        instance,
        adapter,
        device.clone(),
        queue.clone(),
        None,
        320,
        180,
    );
    let initial_status = r3d.inactive_status();
    record_studio_renderer_3d_status(&mut studio, initial_status.clone());

    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    let mut reader = SharedBridgeClient::connect(&mut studio, &sessions, "m7-hosted-cap", false);

    // 1. Bare `pump_shared_session()` (no renderer in pump) returns `capture_3d_unavailable`!
    let unavail = reader.call(&mut studio, "viewport", json!({"capture_3d": {}}), false);
    assert_eq!(unavail["code"], "capture_3d_unavailable", "{unavail}");
    assert_eq!(unavail["got"], "no renderer in this pump");
    assert_eq!(unavail["mutated"], false);

    // 2. Pumping with Studio's own renderers (`pump_shared_session_with_renderers`) captures the
    //    shared map's 3D Viewport Stage and `.glb` Inspector without disturbing `r3d.target_size()`,
    //    `studio.renderer_3d_status()`, `view_revision`, or `revision`!
    let mut rpc_gpu = |reader: &mut SharedBridgeClient,
                       studio: &mut StudioState,
                       r3d: &mut StudioRenderer3d,
                       args: Value|
     -> Value {
        reader.id += 1;
        let req = json!({
            "jsonrpc": "2.0",
            "id": reader.id,
            "method": "tools/call",
            "params": { "name": "viewport", "arguments": args }
        });
        writeln!(reader.input, "{req}").unwrap();
        reader.input.flush().unwrap();
        let reply = pump_with_gpu(studio, &mut vp2d, r3d, &device, &queue, || {
            reader.replies.try_recv().ok()
        });
        assert_eq!(reply["id"], reader.id);
        reply["result"].clone()
    };

    let active_cap = rpc_gpu(
        &mut reader,
        &mut studio,
        &mut r3d,
        json!({"capture_3d": {"size": [440, 260], "crop": [40, 20, 200, 120]}}),
    );
    assert_eq!(active_cap["isError"], false, "{active_cap}");
    assert_eq!(active_cap["structuredContent"]["surface"], "viewport_3d");
    assert_eq!(active_cap["structuredContent"]["width"], 200);
    assert_eq!(active_cap["structuredContent"]["height"], 120);
    assert!(
        (active_cap["structuredContent"]["pose_3d"]["yaw_rad"]
            .as_f64()
            .unwrap()
            - 1.23)
            .abs()
            < 1e-6
    );
    assert_eq!(active_cap["content"][1]["type"], "image");
    assert_eq!(active_cap["content"][1]["mimeType"], "image/png");
    assert_eq!(
        r3d.target_size(),
        [320, 180],
        "hosted capture_3d must use a separate capture texture, leaving Studio's egui target untouched"
    );
    assert_eq!(
        studio.renderer_3d_status(),
        Some(&initial_status),
        "hosted capture_3d must not overwrite Studio's live panel runtime status"
    );
    assert_eq!(studio.view_revision(), shared_view_rev);
    assert_eq!(studio.undo.revision(), shared_doc_rev);

    // `.glb` Inspector capture through Studio's hosted renderer!
    let glb_cap = rpc_gpu(
        &mut reader,
        &mut studio,
        &mut r3d,
        json!({"capture_3d": {"size": [280, 180], "glb": "models/monolith.glb"}}),
    );
    assert_eq!(glb_cap["isError"], false, "{glb_cap}");
    assert_eq!(glb_cap["structuredContent"]["surface"], "glb_inspector");
    assert!(
        glb_cap["structuredContent"]["renderer_3d_status"]["drawn_submeshes"]
            .as_u64()
            .unwrap()
            >= 2
    );

    // 3. Parked shared map test (Condition 1 in #5533): open `scenes/second.scene.json` in a new
    //    active Studio tab with a different camera (`yaw_rad: 2.8`), parking the shared map.
    //    `capture_3d` must still draw the PARKED shared map with its own `yaw_rad: 1.23` and
    //    `exposure: 1.45`, while keeping Studio's active tab on `scenes/second.scene.json`!
    studio.open_project_file("scenes/second.scene.json");
    assert_ne!(studio.scene_path, shared_scene_path);
    let second_rev = studio.view_revision();
    studio
        .apply_viewport(
            &[ViewportOp::SetCamera3d {
                camera: engine_scene::viewport::Camera3dPatch {
                    yaw_rad: Some(2.8),
                    ..Default::default()
                },
            }],
            second_rev,
            false,
        )
        .unwrap();
    let second_after_cam_rev = studio.view_revision();

    let parked_cap = rpc_gpu(
        &mut reader,
        &mut studio,
        &mut r3d,
        json!({"capture_3d": {"size": [440, 260], "crop": [40, 20, 200, 120]}}),
    );
    assert_eq!(parked_cap["isError"], false, "{parked_cap}");
    assert!(
        (parked_cap["structuredContent"]["pose_3d"]["yaw_rad"]
            .as_f64()
            .unwrap()
            - 1.23)
            .abs()
            < 1e-6,
        "parked shared map capture must use the parked map's own 3D camera"
    );
    assert_eq!(
        parked_cap["structuredContent"]["renderer_3d"]["exposure"],
        1.45
    );
    assert_eq!(
        parked_cap["structuredContent"]["sha256"], active_cap["structuredContent"]["sha256"],
        "parked shared map capture produces byte-identical PNG to active shared map capture"
    );
    assert_eq!(
        studio.scene_path, second_path,
        "Studio's active tab remained on second.scene.json"
    );
    assert_eq!(studio.view_revision(), second_after_cam_rev);
    assert!((studio.rig_3d().yaw_rad - 2.8).abs() < 1e-6);

    // 4. Minor 1 (#5544): Off-size high-res `Native` (`scale_factor: 2.0`, `4x` MSAA, `bloom`,
    //    `grade`, `shadows`) capture releases its transient GPU targets (`NativeState.targets`,
    //    `GradePass`, `PostStack` / bloom mip chain, and shadow atlas) immediately afterwards
    //    when `requested_size_px != r3d.target_size()`!
    let sec_rev = studio.view_revision();
    studio
        .apply_viewport(
            &[ViewportOp::SetRenderer3d {
                renderer: Renderer3dPatch {
                    resolution: Some(Renderer3dResolution::Native),
                    scale_factor: Some(2.0),
                    msaa_samples: Some(4),
                    bloom: Some(true),
                    grade: Some(true),
                    shadows: Some(true),
                    ..Default::default()
                },
            }],
            sec_rev,
            false,
        )
        .unwrap();
    // The same settings drawn at 1024x1024 show what a capture would leave behind: at least a
    // 2048x2048 depth and colour texture, four samples each where the GPU has them.
    let _ = r3d.render_studio_3d(None, &studio, [1024, 1024], None);
    let unreleased = r3d.inner_renderer().frame_target_bytes_3d();
    assert!(
        unreleased >= 2048 * 2048 * 8,
        "the byte count must see the large targets, got {unreleased}"
    );

    // Back to Studio's own view size, then one small off-size capture so the texture count
    // below starts from a steady state.
    let _ = r3d.render_studio_3d(None, &studio, [320, 180], None);
    let _ = r3d
        .capture_studio_3d_png(&studio, [256, 256], Some([0, 0, 64, 64]), None, None)
        .unwrap();
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    let tex_before = r3d
        .inner_renderer()
        .gpu()
        .instance
        .generate_report()
        .map(|r| r.hub.textures.num_kept_from_user);

    let big_cap = r3d
        .capture_studio_3d_png(&studio, [1024, 1024], Some([0, 0, 128, 128]), None, None)
        .unwrap();
    assert_eq!(big_cap.status.native_size_px, [2048, 2048]);
    assert_eq!(r3d.target_size(), [320, 180]);
    // Only the 64x64 post target that the release shrinks to may stay.
    let kept = r3d.inner_renderer().frame_target_bytes_3d();
    assert!(
        kept <= 64 * 64 * 4,
        "an off-size capture kept {kept} bytes of GPU targets"
    );
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    // A handle count says nothing about size. It only shows that captures do not pile up.
    if let (Some(before), Some(after)) = (
        tex_before,
        r3d.inner_renderer()
            .gpu()
            .instance
            .generate_report()
            .map(|r| r.hub.textures.num_kept_from_user),
    ) {
        assert!(
            after <= before,
            "captures must not pile up GPU textures: before={before}, after={after}"
        );
    }

    // 5. A capture that panics gives its large GPU targets back, and the next one works.
    let args = json!({"capture_3d": {"size": [512, 512], "crop": [0, 0, 128, 128]}});
    let good = rpc_gpu(&mut reader, &mut studio, &mut r3d, args.clone());
    assert_eq!(good["isError"], false, "{good}");
    // Draw at the capture's own size, so the capture reuses these targets. Then destroy one of
    // them: wgpu refuses the frame, and its default error handler panics.
    let _ = r3d.render_studio_3d(None, &studio, [512, 512], None);
    assert!(r3d.inner_renderer().frame_target_bytes_3d() >= 512 * 512 * 4);
    r3d.inner_renderer()
        .post_target()
        .expect("a native 3D frame has a post target")
        .texture()
        .destroy();
    let broken = rpc_gpu(&mut reader, &mut studio, &mut r3d, args.clone());
    assert_eq!(broken["isError"], true, "{broken}");
    assert_eq!(broken["structuredContent"]["code"], "capture_3d_failed");
    assert_eq!(
        broken["structuredContent"]["got"], "renderer panic during capture_3d",
        "the capture must fail by a caught panic"
    );
    assert_eq!(
        r3d.inner_renderer().frame_target_bytes_3d(),
        0,
        "a capture that panicked must not keep its GPU targets"
    );
    let again = rpc_gpu(&mut reader, &mut studio, &mut r3d, args);
    assert_eq!(again["isError"], false, "{again}");
    assert_eq!(
        again["structuredContent"]["sha256"], good["structuredContent"]["sha256"],
        "the renderer draws the same picture after it recovers"
    );

    reader.close(&mut studio);
}

/// A 3D map's picture holds what the author placed, a prefab's own model and light included, and
/// nothing the preview adds for 2D maps. Each check compares two pictures that must be the same.
#[test]
fn a_3d_map_is_drawn_from_its_own_objects_and_their_prefabs() {
    use engine_mcp::renderer3d::{PreviewRenderer3d, PreviewSceneInputs3d, PreviewTarget3d};
    use engine_scene::{
        ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument, SceneEntityId,
        document::PrefabDocument, viewport::Camera3dState,
    };
    use std::collections::BTreeMap;

    let _gpu_lock = hold_headless_gpu();
    let expected_backend = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let required = expected_backend.is_some()
        || std::env::var("ENGINE_GPU_TESTS")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let mut gpu = match PreviewRenderer3d::open_offscreen(480, 270) {
        Ok(gpu) => gpu,
        Err(err) => {
            assert!(!required, "GPU required for the 3D map test: {err}");
            eprintln!("skipped: no GPU adapter");
            eprintln!("  offscreen GPU: {err}");
            return;
        }
    };
    if let Some(exp) = expected_backend {
        assert!(
            gpu.backend_name().eq_ignore_ascii_case(&exp),
            "expected GPU backend {exp}, got {}",
            gpu.backend_name()
        );
    }

    let registry = ComponentRegistry::with_engine_defaults();
    let look = Renderer3dState {
        resolution: Renderer3dResolution::Native,
        sky_dome: false,
        height_fog: false,
        ..Renderer3dState::default()
    };
    let camera = |focus_m: [f64; 3], distance_m: f64| Camera3dState {
        focus_m,
        yaw_rad: 0.0,
        pitch_rad: -0.3,
        distance_m,
    };
    let near = camera([0.0, 0.5, 0.0], 3.0);
    let selected: std::cell::Cell<&[SceneEntityId]> = std::cell::Cell::new(&[]);
    let mut draw = |doc: &SceneDocument,
                    prefabs: &PrefabRegistry,
                    settings: &Renderer3dState,
                    camera: Camera3dState| {
        let project = tempfile::tempdir().unwrap();
        gpu.render_to_display_target(
            &PreviewSceneInputs3d {
                project_root: project.path(),
                settings,
                lens: camera.into(),
                clear_rgba8: [20, 24, 28, 255],
                target: PreviewTarget3d::ViewportStage {
                    doc,
                    registry: &registry,
                    prefabs,
                    selected: selected.get(),
                },
            },
            [480.0, 270.0],
        );
        gpu.readback_rgba8().unwrap()
    };
    // The largest difference of any channel. The backends may round differently by one or two.
    let apart = |a: &[u8], b: &[u8]| {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap()
    };
    let map = |prefab: Option<&str>, components: Value| {
        let components: BTreeMap<String, Value> = serde_json::from_value(components).unwrap();
        let mut doc = SceneDocument::new_3d("Yard");
        let id = SceneEntityId(7);
        let prefab = prefab.map(str::to_owned);
        doc.entities.insert(
            id,
            EntityRecord {
                id,
                prefab,
                components,
                extra: BTreeMap::new(),
            },
        );
        doc
    };

    // 1. A prefab's model and light are drawn as if the map stored them itself.
    let at = json!({"xy": [0.0, 0.6], "z": 0.0});
    let ball = json!({"source": "sphere", "tint": [1.0, 0.3, 0.2, 1.0]});
    let blue = json!({"source": "sphere", "tint": [0.2, 0.3, 1.0, 1.0]});
    let glow = json!({"kind": "point", "radius_m": 6.0, "intensity": 2.0});
    let mut lamp = PrefabDocument::new_3d("lamp", "Lamp", "Props");
    lamp.components.insert("engine.mesh3d".into(), ball.clone());
    lamp.components
        .insert("engine.light3d".into(), glow.clone());
    let mut prefabs = PrefabRegistry::new();
    prefabs.register(lamp);
    let none = PrefabRegistry::new();
    let stored = |mesh: &Value| {
        let parts = json!({"engine.transform": at, "engine.mesh3d": mesh, "engine.light3d": glow});
        map(None, parts)
    };
    let own = draw(&stored(&ball), &none, &look, near);
    let empty = draw(
        &map(None, json!({"engine.transform": at})),
        &none,
        &look,
        near,
    );
    assert!(apart(&own, &empty) > 40, "the ball and a marker box differ");
    let placed = map(Some("lamp"), json!({"engine.transform": at}));
    assert!(apart(&draw(&placed, &prefabs, &look, near), &own) <= 2);
    // Neither the object's number nor its selection colours it: the author's tint does.
    let mut other = placed.clone();
    let mut entity = other.entities.remove(&SceneEntityId(7)).unwrap();
    entity.id = SceneEntityId(8);
    other.entities.insert(entity.id, entity);
    assert!(apart(&draw(&other, &prefabs, &look, near), &own) <= 2);
    selected.set(&[SceneEntityId(8)]);
    assert!(apart(&draw(&other, &prefabs, &look, near), &own) <= 2);
    selected.set(&[]);
    // One changed field keeps the rest of the prefab's model.
    let tinted = json!({"engine.transform": at, "engine.mesh3d": {"tint": blue["tint"]}});
    let tinted = draw(&map(Some("lamp"), tinted), &prefabs, &look, near);
    assert!(apart(&tinted, &draw(&stored(&blue), &none, &look, near)) <= 2);
    assert!(apart(&tinted, &own) > 40, "the tint shows");

    // 2. In a new map, the box that marks the light does not shade the starting box.
    let start = engine_scene::starter::maps::blank_3d("Yard", &registry).unwrap();
    let mut moved = start.clone();
    let light = moved
        .entities
        .values_mut()
        .find(|e| e.components.contains_key("engine.light3d"))
        .unwrap();
    light.components.insert(
        "engine.transform".into(),
        json!({"xy": [60.0, 60.0], "z": 60.0}),
    );
    let lit = draw(&start, &none, &look, near);
    assert!(apart(&lit, &draw(&moved, &none, &look, near)) <= 2);
    let flat = Renderer3dState {
        shadows: false,
        ..look
    };
    assert!(
        apart(&lit, &draw(&start, &none, &flat, near)) > 10,
        "the starting box still casts a shadow"
    );

    // 3. No light, ball or cube is added. The ground looks the same wherever the view stands.
    let dark = Renderer3dState {
        local_lights: false,
        ..look
    };
    assert!(apart(&lit, &draw(&start, &none, &dark, near)) <= 2);
    let bare = SceneDocument::new_3d("Bare");
    // Straight enough down that only the ground is in view, not its edge.
    let down = |focus_m| Camera3dState {
        pitch_rad: -1.2,
        ..camera(focus_m, 3.0)
    };
    let here = draw(&bare, &none, &look, down([0.0, 0.0, 0.0]));
    let there = draw(&bare, &none, &look, down([4.0, 0.0, 3.0]));
    assert!(apart(&here, &there) <= 2, "nothing stands at the origin");
}

/// Every slider and its number box is named by its own row, and the rail moves the setting that
/// name means and no other.
#[test]
fn each_renderer_slider_is_named_for_the_setting_it_changes() {
    use egui::accesskit::Role;
    use egui::{Event, Modifiers, PointerButton};

    // In the order the panel shows them.
    const ROWS: [(&str, &str); 18] = [
        ("Scale factor", "scale_factor"),
        ("Exposure", "exposure"),
        ("Time of day", "time_of_day_hours"),
        ("Local light intensity", "local_light_intensity"),
        ("Shadow map size", "shadow_resolution"),
        ("Shadow distance", "shadow_max_distance_m"),
        ("Sun/moon disc", "sky_sun_disc_intensity"),
        ("Night starfield", "sky_star_intensity"),
        ("Cloud cover", "cloud_cover"),
        ("Fog density", "fog_density"),
        ("Max extinction", "fog_max_extinction"),
        ("Height falloff", "fog_height_falloff_per_m"),
        ("Start distance", "fog_start_distance_m"),
        ("Max opacity", "fog_max_opacity"),
        ("Bloom threshold", "bloom_threshold"),
        ("Bloom intensity", "bloom_intensity"),
        ("Grade strength", "grade_strength"),
        ("Vignette opacity", "vignette_opacity"),
    ];

    let mut studio = StudioState::new_with_sample();
    let mut r3d_ui = Renderer3dUiState::default();
    // Turn on everything that greys out a slider.
    apply_renderer3d_patch(
        &mut studio,
        Renderer3dPatch {
            resolution: Some(Renderer3dResolution::Native),
            local_lights: Some(true),
            shadows: Some(true),
            sky_dome: Some(true),
            height_fog: Some(true),
            bloom: Some(true),
            grade: Some(true),
            vignette: Some(true),
            ..Default::default()
        },
        None,
    );
    assert_eq!(studio.last_error_banner, None);

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let run = |events: Vec<Event>, studio: &mut StudioState, r3d_ui: &mut Renderer3dUiState| {
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 2000.0))),
            focused: true,
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                draw_renderer3d_controls_contents(ui, studio, r3d_ui);
            });
        });
        out.textures_delta.clear();
        out.platform_output
            .accesskit_update
            .expect("accesskit tree")
    };
    let tree = run(Vec::new(), &mut studio, &mut r3d_ui);
    // The name and place of every widget of one kind, from top to bottom.
    let named = |wanted: &[Role]| {
        let mut found: Vec<(String, Rect)> = tree
            .nodes
            .iter()
            .filter(|(_, node)| wanted.contains(&node.role()))
            .map(|(_, node)| {
                let name: Vec<&str> = node
                    .labelled_by()
                    .iter()
                    .filter_map(|id| tree.nodes.iter().find(|(other, _)| other == id))
                    .filter_map(|(_, label)| label.value().or_else(|| label.label()))
                    .collect();
                let b = node.bounds().expect("drawn");
                let rect = Rect::from_min_max(
                    Pos2::new(b.x0 as f32, b.y0 as f32),
                    Pos2::new(b.x1 as f32, b.y1 as f32),
                );
                (name.join("|"), rect)
            })
            .collect();
        found.sort_by(|a, b| a.1.center().y.total_cmp(&b.1.center().y));
        found
    };
    let rails = named(&[Role::Slider]);
    let boxes = named(&[Role::SpinButton, Role::NumberInput]);
    let names = |found: &[(String, Rect)]| -> Vec<String> {
        found.iter().map(|(name, _)| name.clone()).collect()
    };
    let want: Vec<&str> = ROWS.iter().map(|(label, _)| *label).collect();
    assert_eq!(names(&rails), want);
    assert_eq!(names(&boxes), want);

    let settings = |studio: &StudioState| serde_json::to_value(studio.renderer_3d()).unwrap();
    for ((label, field), (_, rail)) in ROWS.into_iter().zip(&rails) {
        let before = settings(&studio);
        // No setting starts at 80 percent of its rail.
        let pos = Pos2::new(rail.left() + rail.width() * 0.8, rail.center().y);
        let button = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        run(
            vec![Event::PointerMoved(pos), button(true)],
            &mut studio,
            &mut r3d_ui,
        );
        run(vec![button(false)], &mut studio, &mut r3d_ui);
        let after = settings(&studio);
        let changed: Vec<&str> = before
            .as_object()
            .unwrap()
            .iter()
            .filter(|(key, value)| after[key.as_str()] != **value)
            .map(|(key, _)| key.as_str())
            .collect();
        assert_eq!(changed, [field], "{label}");
    }
}

/// Studio's labels say what a control does. A milestone such as M7 means nothing to a person
/// using Studio.
#[test]
fn studio_labels_name_no_milestone() {
    fn names_a_milestone(text: &str) -> bool {
        text.split(|c: char| !c.is_ascii_alphanumeric())
            .filter_map(|word| word.strip_prefix('M'))
            .any(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
    }
    /// The labels of what `draw` draws. A window only measures itself in its first frame.
    fn labels(mut draw: impl FnMut(&mut egui::Ui)) -> Vec<String> {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut texts = Vec::new();
        for _ in 0..2 {
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 1100.0))),
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw, &mut draw);
            out.textures_delta.clear();
            let tree = out.platform_output.accesskit_update.expect("a label tree");
            texts = tree
                .nodes
                .iter()
                .flat_map(|(_, node)| [node.label(), node.value()])
                .flatten()
                .map(str::to_owned)
                .collect();
        }
        texts
    }

    let mut studio = StudioState::new_with_sample();
    studio.execute_command_action(CommandAction::ToggleView3d);
    let mut ui_state = StudioUiInteraction::default();
    ui_state.renderer3d_ui.open = true;
    let window = labels(|ui| {
        draw_studio_ui(
            ui,
            &mut studio,
            &mut ui_state,
            egui::TextureId::Managed(0),
            egui::TextureId::Managed(1),
            1.0 / 60.0,
        );
    });
    let inspector = labels(|ui| {
        draw_inspector_header_button(ui, &studio, &mut ui_state.renderer3d_ui);
    });
    // The window's title, the button above the map and the one above a model.
    assert!(window.iter().any(|text| text == "3D Renderer"));
    assert!(
        window
            .iter()
            .any(|text| text.starts_with("3D Renderer controls"))
    );
    assert!(inspector.iter().any(|text| text.starts_with("3D Renderer")));
    let commands = STUDIO_COMMANDS.iter().map(|command| command.label);
    for text in commands.chain(window.iter().chain(&inspector).map(String::as_str)) {
        assert!(!names_a_milestone(text), "{text}");
    }
}

/// The largest difference of one colour channel between two pictures of one size.
fn furthest(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    let apart = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b));
    apart.max().unwrap_or(0)
}

fn decode(png: &[u8]) -> Vec<u8> {
    let decoder = png::Decoder::new(io::Cursor::new(png));
    let mut reader = decoder.read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut pixels).unwrap();
    pixels.truncate(info.buffer_size());
    pixels
}

/// The canvas, `game_frame` and `debug_session` draw one 3D game: the same moment is the same
/// picture and the same digest from each, a model changed on disk reaches none of them during
/// Play, and a frame that cannot be drawn gives each the same reason.
#[test]
fn every_door_draws_the_same_moment_of_a_3d_game() {
    use engine_editor::viewport_gpu::{StudioAtlasData, WgpuViewportRenderer};
    use engine_scene::SceneEntityId;

    const FRAME: [u32; 2] = [640, 360];
    const YARD: &str = "scenes/yard.scene.json";
    let _gpu_lock = hold_headless_gpu();
    let expected_backend = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let required = expected_backend.is_some()
        || std::env::var("ENGINE_GPU_TESTS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let (instance, adapter, device, queue) = match offscreen_device_with_instance() {
        Ok(gpu) => gpu,
        Err(err) => {
            assert!(!required, "GPU required to compare 3D game frames: {err}");
            eprintln!("skipped: no GPU adapter");
            eprintln!("  offscreen GPU: {err}");
            return;
        }
    };
    let info = adapter.get_info();
    let backend = info.backend;
    if let Some(expected) = expected_backend {
        assert!(
            backend.to_str().eq_ignore_ascii_case(&expected),
            "{backend}"
        );
    }

    let project = tempfile::tempdir().unwrap();
    let sessions_dir = tempfile::tempdir().unwrap();
    let sessions = sessions_dir.path().join("s");
    let root = project.path();
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(root).unwrap();
    let model = root.join("models/crate.glb");
    fs::create_dir_all(model.parent().unwrap()).unwrap();
    fs::write(&model, build_test_box_glb()).unwrap();

    let mut doc = engine_scene::starter::maps::blank_3d("Yard", &studio.registry).unwrap();
    let named = |doc: &engine_scene::SceneDocument, component: &str| -> SceneEntityId {
        let mut all = doc.entities.values();
        all.find(|e| e.components.contains_key(component))
            .unwrap()
            .id
    };
    let (camera, block) = (named(&doc, "engine.camera3d"), named(&doc, "engine.mesh3d"));
    let mut placed = doc.entities[&block].clone();
    placed.id = SceneEntityId(doc.next_entity_id);
    doc.next_entity_id += 1;
    for (component, value) in [
        ("engine.transform", json!({"xy":[-1.5, 0.5],"z":0.0})),
        (
            "engine.mesh3d",
            json!({"source":"glb","glb":"models/crate.glb"}),
        ),
    ] {
        placed.components.insert(component.to_owned(), value);
    }
    doc.entities.insert(placed.id, placed);
    doc.entities.get_mut(&block).unwrap().components.insert(
        "engine.linear_motion3d".to_owned(),
        json!({"delta_m":[2.0, 0.0, 0.0],"duration_ticks":40}),
    );
    doc.save_to_path(&root.join(YARD)).unwrap();
    studio.open_project_directory(root).unwrap();
    studio.open_scene_from(&root.join(YARD)).unwrap();

    let mut vp2d = WgpuViewportRenderer::new(&device, &queue, &StudioAtlasData::build());
    let gpu = (device.clone(), queue.clone());
    let mut r3d = StudioRenderer3d::new(instance, adapter, gpu.0, gpu.1, None, 320, 180);
    studio.set_host_gpu(backend.to_str(), &info.name);
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();
    let mut agent = SharedBridgeClient::connect_as(&mut studio, &sessions, "player", true, true);
    let mut call = |agent: &mut SharedBridgeClient,
                    studio: &mut StudioState,
                    r3d: &mut StudioRenderer3d,
                    name: &str,
                    args: Value,
                    picture_refused: bool| {
        agent.id += 1;
        let request = json!({"jsonrpc":"2.0","id":agent.id,"method":"tools/call",
            "params":{"name":name,"arguments":args}});
        writeln!(agent.input, "{request}").unwrap();
        agent.input.flush().unwrap();
        let reply = pump_with_gpu(studio, &mut vp2d, r3d, &device, &queue, || {
            agent.replies.try_recv().ok()
        });
        let result = &reply["result"];
        let picture = result["content"][1]["data"].as_str().map(|data| {
            use base64::Engine as _;
            let png = base64::engine::general_purpose::STANDARD.decode(data);
            decode(&png.unwrap())
        });
        let refused = result["structuredContent"]["code"].is_string();
        assert_eq!(refused, picture_refused, "{result}");
        (result["structuredContent"].clone(), picture)
    };
    let playing = |view: &Value, on: bool| {
        json!({"expected_revision":view["revision"],"expected_view_revision":view["view_revision"],
            "dry_run":false,"ops":[{"op":"viewport.studio","controls":{"playing":on}}]})
    };

    // Edit shows the map as Play and the debugger start it.
    let (_, edit) = call(
        &mut agent,
        &mut studio,
        &mut r3d,
        "game_frame",
        json!({}),
        false,
    );
    let edit = edit.unwrap();
    let start = json!({"op":"start"});
    let (started, _) = call(
        &mut agent,
        &mut studio,
        &mut r3d,
        "debug_session",
        start,
        false,
    );
    assert_eq!(started["warnings"], json!([]), "{started}");
    let capture = json!({"op":"capture"});
    let (reply, picture) = call(
        &mut agent,
        &mut studio,
        &mut r3d,
        "debug_session",
        capture.clone(),
        false,
    );
    assert_eq!(reply["backend"], backend.to_str(), "{reply}");
    assert!(furthest(&edit, &picture.unwrap()) <= 2);

    let (view, _) = call(
        &mut agent,
        &mut studio,
        &mut r3d,
        "viewport",
        json!({}),
        false,
    );
    let (_, none) = call(
        &mut agent,
        &mut studio,
        &mut r3d,
        "viewport",
        playing(&view, true),
        false,
    );
    assert!(none.is_none() && studio.pie.is_some());
    let status = r3d.render_studio_3d(None, &studio, FRAME, None);
    assert_eq!((status.active, status.surface), (true, Some("game_3d")));
    assert!(furthest(&edit, &r3d.readback_rgba8().unwrap()) <= 2);

    // Twenty ticks on, with another model on disk.
    fs::write(
        &model,
        build_colored_box_glb([0.0; 3], 1.0, [1.0, 0.0, 0.0, 1.0], 0),
    )
    .unwrap();
    let step = json!({"play":{"ticks":20}});
    let (stepped, _) = call(&mut agent, &mut studio, &mut r3d, "viewport", step, false);
    let digest = stepped["play"]["state_digest"].as_str().unwrap().to_owned();
    let state = json!({"state":true});
    let (live, shown) = call(
        &mut agent,
        &mut studio,
        &mut r3d,
        "game_frame",
        state,
        false,
    );
    let shown = shown.unwrap();
    assert!(live.to_string().contains(&digest), "{live}");
    assert!(furthest(&edit, &shown) > 40, "the block has moved");
    let step = json!({"op":"step","ticks":20});
    let (stepped, _) = call(
        &mut agent,
        &mut studio,
        &mut r3d,
        "debug_session",
        step,
        false,
    );
    assert_eq!(stepped["state_digest"], digest);
    let (_, picture) = call(
        &mut agent,
        &mut studio,
        &mut r3d,
        "debug_session",
        capture,
        false,
    );
    assert!(furthest(&shown, &picture.unwrap()) <= 2);
    r3d.render_studio_3d(None, &studio, FRAME, None);
    assert!(furthest(&shown, &r3d.readback_rgba8().unwrap()) <= 2);

    // The person turns the camera off: the canvas and the agent get one refusal, and Play goes on.
    let off = |on: bool| (camera, "engine.camera3d", "active", json!(on));
    let (id, component, field, value) = off(false);
    studio
        .set_entity_property(id, component, field, value, None)
        .unwrap();
    let status = r3d.render_studio_3d(None, &studio, FRAME, None);
    assert!(!status.active);
    let refused = r3d.game_refused().unwrap().wire();
    assert_eq!(refused["code"], "no_active_camera");
    let (error, none) = call(
        &mut agent,
        &mut studio,
        &mut r3d,
        "game_frame",
        json!({}),
        true,
    );
    assert!(none.is_none());
    for key in ["code", "path", "expected", "got", "hint"] {
        assert_eq!(error[key], refused[key], "{key}: {error}");
    }
    let (id, component, field, value) = off(true);
    studio
        .set_entity_property(id, component, field, value, None)
        .unwrap();
    assert!(r3d.render_studio_3d(None, &studio, FRAME, None).active);
    assert!(r3d.game_refused().is_none());
    assert!(furthest(&shown, &r3d.readback_rgba8().unwrap()) <= 2);
    studio.stop_play();
    r3d.end_game();
    agent.close(&mut studio);
}
