//! End-to-end MCP parity proofs for M7 3D renderer controls (`viewport.set_renderer_3d`,
//! `renderer_3d`, `renderer_3d_schema`, `invalid_renderer_3d`, `reset_defaults`, `viewport.undo` /
//! `viewport.redo`, `docs_search`, and `+0 B` `Surface::Legacy` `tools/list` budget).

use super::{Client, command, initial};
use serde_json::json;

#[test]
fn m7_renderer_3d_controls_discover_read_preview_validate_commit_reset_and_undo_over_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    initial()
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();

    // 1. Default Workflow surface discovers `viewport.set_renderer_3d` in `tool_search("viewport")`
    //    and `docs_search` hits every M7 control term and refusal code.
    let mut wf =
        Client::with_capabilities(command(root, "map.scene.json", true), "wf-m7", json!({}));
    let vp_tool = wf.call("tool_search", json!({"name": "viewport"}), true);
    assert_eq!(vp_tool["total"], 1);
    let ops_one_of = vp_tool["matches"][0]["inputSchema"]["properties"]["ops"]["items"]["oneOf"]
        .as_array()
        .unwrap();
    assert!(
        ops_one_of
            .iter()
            .any(|v| v["properties"]["op"]["const"] == "viewport.set_renderer_3d"),
        "workflow tool_search exposes viewport.set_renderer_3d: {ops_one_of:?}"
    );

    for query in [
        "viewport.set_renderer_3d",
        "renderer_3d_schema",
        "invalid_renderer_3d",
        "msaa_fallback",
    ] {
        let hit = wf.call("docs_search", json!({"query": query}), true);
        assert!(
            hit["matches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["tool"] == "viewport"),
            "docs_search({query}) must match viewport: {hit}"
        );
    }

    // 2. `Surface::Legacy` `tools/list` remains strictly `< 32,768 B` (`+0 B` growth).
    let mut legacy_ro = Client::launch(command(root, "map.scene.json", false));
    let listed = legacy_ro.rpc("tools/list", json!({}));
    let legacy_bytes = serde_json::to_vec(&listed).unwrap().len();
    assert!(
        legacy_bytes < 32768,
        "legacy tools/list stayed under 32 KiB: {legacy_bytes} B"
    );

    // 3. Read-only client reads `renderer_3d`, `renderer_3d_schema`, and `ops_schema`, can dry-run
    //    `viewport.set_renderer_3d`, and is refused commit without `--write`.
    let view0 = legacy_ro.call("viewport", json!({}), true);
    let rev = view0["revision"].as_str().unwrap().to_owned();
    let vrev0 = view0["view_revision"].as_str().unwrap().to_owned();
    assert_eq!(view0["renderer_3d"]["resolution"], "pixel_art");
    assert_eq!(view0["renderer_3d"]["scale_factor"], 1.0);
    assert_eq!(view0["renderer_3d"]["msaa_samples"], 1);
    assert_eq!(view0["renderer_3d"]["tonemap"], "pbr_neutral");
    assert_eq!(
        view0["renderer_3d_schema"]["properties"]
            .as_object()
            .unwrap()
            .len(),
        35
    );
    assert!(
        view0["ops_schema"]["items"]["oneOf"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["properties"]["op"]["const"] == "viewport.set_renderer_3d")
    );

    let ro_preview = legacy_ro.call(
        "viewport",
        json!({
            "expected_revision": rev,
            "expected_view_revision": vrev0,
            "dry_run": true,
            "ops": [{
                "op": "viewport.set_renderer_3d",
                "renderer": {
                    "resolution": "native",
                    "scale_factor": 1.5,
                    "msaa_samples": 4,
                    "bloom": true
                }
            }]
        }),
        true,
    );
    assert_eq!(ro_preview["view_revision"], vrev0);
    assert_eq!(ro_preview["can_undo"], true);
    assert_eq!(ro_preview["renderer_3d"]["resolution"], "native");
    assert_eq!(ro_preview["renderer_3d"]["scale_factor"], 1.5);
    assert_eq!(ro_preview["renderer_3d"]["msaa_samples"], 4);
    assert_eq!(ro_preview["renderer_3d"]["bloom"], true);
    let view_after_preview = legacy_ro.call("viewport", json!({}), true);
    assert_eq!(view_after_preview["view_revision"], vrev0);
    assert_eq!(view_after_preview["renderer_3d"]["resolution"], "pixel_art");

    let ro_refused = legacy_ro.call(
        "viewport",
        json!({
            "expected_revision": rev,
            "expected_view_revision": vrev0,
            "dry_run": false,
            "ops": [{
                "op": "viewport.set_renderer_3d",
                "renderer": { "resolution": "native" }
            }]
        }),
        false,
    );
    assert_eq!(ro_refused["code"], "permission_denied");

    // 4. Writer client validates `invalid_renderer_3d`, commits M7 settings, resets defaults, and
    //    undoes/redoes cleanly with audited `history_list` entries.
    let bad = wf.call(
        "viewport",
        json!({
            "expected_revision": rev,
            "expected_view_revision": vrev0,
            "dry_run": false,
            "ops": [{
                "op": "viewport.set_renderer_3d",
                "renderer": { "msaa_samples": 2 }
            }]
        }),
        false,
    );
    assert_eq!(bad["code"], "invalid_renderer_3d");
    assert_eq!(bad["path"], "ops[0].renderer.msaa_samples");
    assert!(bad["hint"].as_str().unwrap().contains("1"));

    let committed = wf.call(
        "viewport",
        json!({
            "expected_revision": rev,
            "expected_view_revision": vrev0,
            "dry_run": false,
            "ops": [{
                "op": "viewport.set_renderer_3d",
                "renderer": {
                    "resolution": "native",
                    "scale_factor": 1.25,
                    "msaa_samples": 4,
                    "quality": "medium",
                    "gl_quality_cap": "low",
                    "tonemap": "aces_fitted",
                    "shading": "stylized_banded",
                    "wireframe_overlay": true,
                    "exposure": 1.4,
                    "time_of_day_hours": 17.5,
                    "shadows": true,
                    "shadow_cascades": 1,
                    "shadow_resolution": 512,
                    "sky_dome": true,
                    "height_fog": true,
                    "fog_density": 0.65,
                    "bloom": true,
                    "bloom_intensity": 0.5,
                    "grade": true,
                    "grade_strength": 0.7,
                    "vignette": true,
                    "vignette_opacity": 0.25
                }
            }]
        }),
        true,
    );
    assert_eq!(committed["view_revision"], "1");
    assert_eq!(committed["renderer_3d"]["resolution"], "native");
    assert_eq!(committed["renderer_3d"]["tonemap"], "aces_fitted");
    assert_eq!(committed["renderer_3d"]["shading"], "stylized_banded");
    assert_eq!(committed["renderer_3d"]["grade"], true);

    let reset = wf.call(
        "viewport",
        json!({
            "expected_revision": rev,
            "expected_view_revision": "1",
            "dry_run": false,
            "ops": [{
                "op": "viewport.set_renderer_3d",
                "renderer": { "reset_defaults": true }
            }]
        }),
        true,
    );
    assert_eq!(reset["view_revision"], "2");
    assert_eq!(reset["renderer_3d"]["resolution"], "pixel_art");
    assert_eq!(reset["renderer_3d"]["tonemap"], "pbr_neutral");
    assert_eq!(reset["renderer_3d"]["grade"], false);

    let undone = wf.call(
        "viewport",
        json!({
            "expected_revision": rev,
            "expected_view_revision": "2",
            "dry_run": false,
            "ops": [{ "op": "viewport.undo" }]
        }),
        true,
    );
    assert_eq!(undone["view_revision"], "3");
    assert_eq!(undone["renderer_3d"]["resolution"], "native");
    assert_eq!(undone["renderer_3d"]["tonemap"], "aces_fitted");
    assert_eq!(undone["renderer_3d"]["grade"], true);

    let redone = wf.call(
        "viewport",
        json!({
            "expected_revision": rev,
            "expected_view_revision": "3",
            "dry_run": false,
            "ops": [{ "op": "viewport.redo" }]
        }),
        true,
    );
    assert_eq!(redone["view_revision"], "4");
    assert_eq!(redone["renderer_3d"]["resolution"], "pixel_art");

    let hist = wf.call("history_list", json!({}), true);
    assert!(
        hist["actions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["tool"] == "viewport" && a["label"] == "3D renderer settings"),
        "history_list records 3D renderer settings: {hist}"
    );
}

/// A one-triangle model, with its glTF changed by `edit`.
pub(super) fn test_glb(edit: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let positions: [[f32; 3]; 3] = [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let indices: [u16; 3] = [0, 1, 2];
    let mut bin = Vec::new();
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for i in indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let mut root = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "Tri", "mesh": 0 }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "indices": 1
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": idx_offset, "byteLength": 6 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [-0.5, 0.0, 0.0],
                "max": [0.5, 1.0, 0.0]
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": 3,
                "type": "SCALAR"
            }
        ]
    });
    edit(&mut root);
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

fn png_ihdr_dimensions(png_bytes: &[u8]) -> [u32; 2] {
    assert!(
        png_bytes.len() >= 24
            && &png_bytes[0..8] == b"\x89PNG\r\n\x1a\n"
            && &png_bytes[12..16] == b"IHDR",
        "valid PNG signature and IHDR header"
    );
    let w = u32::from_be_bytes(png_bytes[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(png_bytes[20..24].try_into().unwrap());
    [w, h]
}

fn assert_decoded_png_non_blank(png_bytes: &[u8], expected_size: [u32; 2], label: &str) {
    let decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    let mut reader = decoder.read_info().expect("valid PNG stream");
    let buf_len = reader.output_buffer_size().expect("bounded PNG buffer");
    let mut buf = vec![0_u8; buf_len];
    let info = reader.next_frame(&mut buf).expect("decoded PNG frame");
    assert_eq!(
        [info.width, info.height],
        expected_size,
        "{label}: decoded PNG size mismatch"
    );
    assert_eq!(info.color_type, png::ColorType::Rgba);
    let pixels = &buf[..info.buffer_size()];
    let mut distinct = std::collections::BTreeSet::new();
    let mut min_luma = u16::MAX;
    let mut max_luma = 0_u16;
    for &[r, g, b, _] in pixels.as_chunks::<4>().0 {
        distinct.insert([r, g, b]);
        let luma = u16::from(r) + u16::from(g) + u16::from(b);
        min_luma = min_luma.min(luma);
        max_luma = max_luma.max(luma);
    }
    assert!(
        distinct.len() >= 12 && max_luma.saturating_sub(min_luma) >= 40,
        "{label}: expected shaded non-blank image, got {} distinct RGB colours (luma range {min_luma}..={max_luma})",
        distinct.len()
    );
}

/// Whether this machine draws at all, on the backend the run expects. A run that needs a GPU
/// fails without one. The probe is closed again, so that only the server's device is open.
fn gpu_opens() -> bool {
    let expected_backend = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let gpu_required = expected_backend.is_some()
        || std::env::var("ENGINE_GPU_TESTS")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    match engine_mcp::renderer3d::open_offscreen_gpu() {
        Ok((instance, adapter, device, queue)) => {
            if let Some(exp) = &expected_backend {
                let info = adapter.get_info();
                assert!(
                    info.backend.to_str().eq_ignore_ascii_case(exp),
                    "expected GPU backend {exp}, got {:?} ({})",
                    info.backend,
                    info.name
                );
            }
            // Drop probe handles before spawning the child `patina-mcp` GPU capture process so
            // only one headless Vulkan/GL device is live at a time.
            drop((queue, device, adapter, instance));
            true
        }
        Err(err) => {
            assert!(
                !gpu_required,
                "GPU required for standalone M7 capture_3d test: {err}"
            );
            eprintln!("skipped: no GPU adapter");
            eprintln!("  offscreen GPU: {err}");
            false
        }
    }
}

#[test]
fn m7_capture_3d_validates_bounds_survives_headless_without_gpu_and_captures_png_over_mcp() {
    use base64::Engine as _;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    initial()
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();
    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(root.join("models/tri.glb"), test_glb(|_| {})).unwrap();

    // 1. Condition 4 (#5533): A `patina-mcp` process with NO usable graphics adapter
    //    (`WGPU_BACKEND=browser-webgpu`) still starts cleanly, serves `session_info`, `viewport {}`,
    //    and `viewport.set_renderer_3d`, and returns structured `capture_3d_unavailable` on
    //    `capture_3d` without panicking!
    let mut no_gpu_cmd = command(root, "map.scene.json", true);
    no_gpu_cmd.env("WGPU_BACKEND", "browser-webgpu");
    let mut no_gpu = Client::with_capabilities(no_gpu_cmd, "no-gpu-m7", json!({}));

    let info = no_gpu.call("session_info", json!({}), true);
    assert_eq!(info["permission"], "write");
    let v0 = no_gpu.call("viewport", json!({}), true);
    let edited = no_gpu.call(
        "viewport",
        json!({
            "expected_revision": v0["revision"],
            "expected_view_revision": v0["view_revision"],
            "dry_run": false,
            "ops": [{
                "op": "viewport.set_renderer_3d",
                "renderer": { "resolution": "native", "exposure": 1.25 }
            }]
        }),
        true,
    );
    assert_eq!(edited["renderer_3d"]["resolution"], "native");

    // Pre-GPU validation errors (mixed args, size, crop, glb, camera_3d) are returned with exact
    // structured paths before touching the GPU!
    for (bad_args, expected_code, expected_path) in [
        (
            json!({"capture_3d": {}, "pick": [0.0, 0.0]}),
            "invalid_arguments",
            "arguments",
        ),
        (
            json!({"capture_3d": "not_an_object"}),
            "invalid_arguments",
            "capture_3d",
        ),
        (
            json!({"capture_3d": {"unknown_key": true}}),
            "invalid_arguments",
            "capture_3d.unknown_key",
        ),
        (
            json!({"capture_3d": {"size": [32, 180]}}),
            "invalid_arguments",
            "capture_3d.size[0]",
        ),
        (
            json!({"capture_3d": {"size": [4096, 360]}}),
            "invalid_arguments",
            "capture_3d.size[0]",
        ),
        (
            json!({"capture_3d": {"size": [320, 180], "crop": [0, 0, 0, 100]}}),
            "invalid_arguments",
            "capture_3d.crop",
        ),
        (
            json!({"capture_3d": {"size": [320, 180], "crop": [200, 0, 140, 100]}}),
            "invalid_arguments",
            "capture_3d.crop",
        ),
        (
            json!({"capture_3d": {"glb": "../escape.glb"}}),
            "path_outside_project",
            "../escape.glb",
        ),
        (
            json!({"capture_3d": {"glb": "models/not_a_model.png"}}),
            "not_a_glb_file",
            "models/not_a_model.png",
        ),
        (
            json!({"capture_3d": {"glb": "models/missing.glb"}}),
            "glb_not_found",
            "models/missing.glb",
        ),
        (
            json!({"capture_3d": {"camera_3d": {"distance_m": 0.01}}}),
            "invalid_camera_3d",
            "capture_3d.camera_3d.distance_m",
        ),
    ] {
        let err = no_gpu.call("viewport", bad_args.clone(), false);
        assert_eq!(err["code"], expected_code, "bad_args={bad_args}: got {err}");
        assert_eq!(err["path"], expected_path, "bad_args={bad_args}: got {err}");
        assert_eq!(err["mutated"], false, "bad_args={bad_args}: got {err}");
        assert!(err["expected"].is_string() || err["expected"].is_object());
        assert!(!err["hint"].as_str().unwrap_or("").is_empty());
    }

    // `docs_search` for `capture_3d` and its refusal codes requires no GPU, so verify it
    // unconditionally before any adapter check.
    for query in [
        "capture_3d",
        "capture_3d_failed",
        "capture_3d_size_exceeds_device",
        "glb_unreadable",
        "wireframe_overlay",
    ] {
        let hit = no_gpu.call("docs_search", json!({"query": query}), true);
        assert!(
            hit["matches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["tool"] == "viewport"),
            "docs_search({query}) matches viewport: {hit}"
        );
    }

    // Valid `capture_3d` on the adapter-less session returns structured `capture_3d_unavailable`,
    // and the server continues answering normal calls afterwards!
    let unavail = no_gpu.call("viewport", json!({"capture_3d": {}}), false);
    assert_eq!(unavail["code"], "capture_3d_unavailable", "{unavail}");
    assert_eq!(unavail["path"], "capture_3d");
    assert_eq!(unavail["mutated"], false);
    let still_alive = no_gpu.call("viewport", json!({}), true);
    assert_eq!(still_alive["view_revision"], edited["view_revision"]);
    drop(no_gpu);

    // 2. Real standalone headless GPU `capture_3d` (serialized under `super::hold_headless_gpu()`
    //    so two software Vulkan devices never coexist in the `stdio` test binary; fails closed when
    //    `ENGINE_GPU_TESTS=1` or `PATINA_EXPECT_GPU_BACKEND` is set and no adapter can open):
    let _gpu_guard = super::hold_headless_gpu();
    if !gpu_opens() {
        return;
    }
    let mut ro = Client::with_capabilities(
        command(root, "map.scene.json", false),
        "ro-cap3d",
        json!({}),
    );

    let raw_env = ro.rpc(
        "tools/call",
        json!({
            "name": "viewport",
            "arguments": {
                "capture_3d": {
                    "size": [320, 180],
                    "crop": [20, 10, 160, 90],
                    "camera_3d": { "yaw_rad": 1.1 }
                }
            }
        }),
    );
    let raw_reply = &raw_env["result"];
    assert_eq!(raw_reply["isError"], false, "{raw_env}");
    assert!(
        raw_reply["structuredContent"].get("image").is_none(),
        "PNG base64 must be popped into content[1], never duplicated in structuredContent"
    );
    let sc = &raw_reply["structuredContent"];
    assert_eq!(sc["surface"], "viewport_3d");
    assert_eq!(sc["size"], json!([320, 180]));
    assert_eq!(sc["crop"], json!([20, 10, 160, 90]));
    assert_eq!(sc["width"], 160);
    assert_eq!(sc["height"], 90);
    assert_eq!(sc["view_revision"], "0");
    assert!((sc["pose_3d"]["yaw_rad"].as_f64().unwrap() - 1.1).abs() < 1e-6);
    assert_eq!(sc["renderer_3d_status"]["active"], true);

    let content = raw_reply["content"].as_array().unwrap();
    assert_eq!(content.len(), 2);
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[1]["mimeType"], "image/png");
    let png1 = base64::engine::general_purpose::STANDARD
        .decode(content[1]["data"].as_str().unwrap())
        .unwrap();
    assert_eq!(png_ihdr_dimensions(&png1), [160, 90]);
    assert_decoded_png_non_blank(&png1, [160, 90], "cropped viewport_3d capture");

    // Ephemeral `camera_3d` in `capture_3d` must NOT mutate stored `camera_3d` or `view_revision`!
    let after_ro = ro.call("viewport", json!({}), true);
    assert_eq!(after_ro["view_revision"], "0");
    assert!((after_ro["camera_3d"]["yaw_rad"].as_f64().unwrap() - 0.65).abs() < 1e-6);

    // Same-size `[240, 160]` `viewport_3d` vs `.glb` Inspector captures produce non-blank PNGs
    // with distinct SHA-256 digests!
    let stage_240_env = ro.rpc(
        "tools/call",
        json!({
            "name": "viewport",
            "arguments": {
                "capture_3d": {
                    "size": [240, 160]
                }
            }
        }),
    );
    let stage_240_reply = &stage_240_env["result"];
    assert_eq!(stage_240_reply["isError"], false, "{stage_240_env}");
    let png_stage_240 = base64::engine::general_purpose::STANDARD
        .decode(stage_240_reply["content"][1]["data"].as_str().unwrap())
        .unwrap();
    assert_decoded_png_non_blank(&png_stage_240, [240, 160], "240x160 viewport_3d capture");

    let glb_env = ro.rpc(
        "tools/call",
        json!({
            "name": "viewport",
            "arguments": {
                "capture_3d": {
                    "size": [240, 160],
                    "glb": "models/tri.glb"
                }
            }
        }),
    );
    let glb_reply = &glb_env["result"];
    assert_eq!(glb_reply["isError"], false, "{glb_env}");
    assert_eq!(glb_reply["structuredContent"]["surface"], "glb_inspector");
    assert_eq!(glb_reply["structuredContent"]["glb"], "models/tri.glb");
    let png_glb = base64::engine::general_purpose::STANDARD
        .decode(glb_reply["content"][1]["data"].as_str().unwrap())
        .unwrap();
    assert_eq!(png_ihdr_dimensions(&png_glb), [240, 160]);
    assert_decoded_png_non_blank(&png_glb, [240, 160], "240x160 glb_inspector capture");
    assert_ne!(
        glb_reply["structuredContent"]["sha256"], stage_240_reply["structuredContent"]["sha256"],
        "same-size [240, 160] glb_inspector and viewport_3d captures produce distinct PNGs"
    );
    drop(ro);
}

/// A model `capture_3d` cannot read is refused with the loader's own code, before a GPU is needed.
#[test]
fn capture_3d_says_what_is_wrong_with_a_model() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    initial()
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();
    std::fs::create_dir_all(root.join("models")).unwrap();

    /// `glb` with `tail` after it, and its header saying so.
    fn longer(mut glb: Vec<u8>, tail: &[u8]) -> Vec<u8> {
        glb.extend_from_slice(tail);
        let length = u32::try_from(glb.len()).unwrap();
        glb[8..12].copy_from_slice(&length.to_le_bytes());
        glb
    }
    let cut_off = {
        let mut glb = test_glb(|_| {});
        glb.pop();
        glb
    };
    let padded = {
        let mut glb = test_glb(|_| {});
        // The BIN chunk is last: an 8-byte header, then 44 bytes that the buffer uses in full.
        let bin = glb.len() - 52;
        glb[bin..bin + 4].copy_from_slice(&48_u32.to_le_bytes());
        longer(glb, &[0; 4])
    };
    let cases = [
        (b"no model here".to_vec(), "glb_invalid_header", "header"),
        (cut_off, "glb_length_mismatch", "header.length"),
        (padded, "glb_bin_padding", "chunks[1].padding"),
        (
            longer(test_glb(|_| {}), &[4, 0, 0, 0]),
            "glb_chunk_layout",
            "chunks[2]",
        ),
        (
            test_glb(|gltf| gltf["skins"] = json!([{ "joints": [0] }])),
            "unsupported_gltf_feature",
            "skins",
        ),
        (
            test_glb(|gltf| {
                gltf["materials"] = json!([{ "emissiveTexture": { "index": 0, "texCoord": 1 } }]);
            }),
            "unsupported_gltf_texcoord",
            "materials[0].emissiveTexture.texCoord",
        ),
    ];

    let mut cmd = command(root, "map.scene.json", false);
    cmd.env("WGPU_BACKEND", "browser-webgpu");
    let mut reader = Client::with_capabilities(cmd, "broken-models", json!({}));
    for (glb, code, path) in cases {
        std::fs::write(root.join("models/broken.glb"), glb).unwrap();
        let capture = json!({"capture_3d": {"glb": "models/broken.glb"}});
        let refused = reader.call("viewport", capture, false);
        assert_eq!(refused["code"], code, "{refused}");
        assert_eq!(refused["path"], path, "{refused}");
        assert_eq!(refused["mutated"], false, "{refused}");
        let inspected = reader.call("glb_inspect", json!({"path": "models/broken.glb"}), false);
        assert_eq!(inspected["code"], code, "{inspected}");
        let found = reader.call("docs_search", json!({"query": code}), true);
        for tool in ["viewport", "glb_inspect"] {
            assert!(
                found["matches"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|hit| hit["tool"] == tool),
                "docs_search({code}) finds {tool}: {found}"
            );
        }
    }
}

/// A 3D `debug_session` draws its own moment on the GPU: the box moves between two of them, one
/// scrubbed back to is the same picture, and a model changed on disk is not drawn.
#[test]
fn debug_session_draws_the_moment_it_stands_at() {
    use super::debug_session_3d::{CRATE, debugger, project, yard};
    use base64::Engine as _;
    let (dir, data) = (project(&yard()), tempfile::tempdir().unwrap());
    let _gpu_guard = super::hold_headless_gpu();
    if !gpu_opens() {
        return;
    }
    let mut c = debugger(dir.path(), data.path(), &[]);
    let mut capture = |args: serde_json::Value| {
        let args = json!({"name":"debug_session","arguments":args});
        let reply = c.rpc("tools/call", args)["result"].clone();
        assert_eq!(reply["isError"], false, "{reply}");
        let image = reply["content"][1]["data"].as_str().map(|data| {
            base64::engine::general_purpose::STANDARD
                .decode(data)
                .unwrap()
        });
        (reply["structuredContent"].clone(), image)
    };
    let (start, none) = capture(json!({"op":"start"}));
    assert!(none.is_none());
    let (first, picture) = capture(json!({"op":"capture"}));
    assert_eq!(
        (&first["capture_mode"], &first["width"], &first["height"]),
        (&json!("gpu_3d"), &json!(640), &json!(360)),
        "{first}"
    );
    assert_eq!(first["state_digest"], start["state_digest"]);
    if let Ok(backend) = std::env::var("PATINA_EXPECT_GPU_BACKEND") {
        assert!(
            first["backend"]
                .as_str()
                .unwrap()
                .eq_ignore_ascii_case(&backend)
        );
    }
    let picture = picture.unwrap();
    assert_decoded_png_non_blank(&picture, [640, 360], "the yard at tick 0");

    capture(json!({"op":"step","ticks":20}));
    let (_, moved) = capture(json!({"op":"capture"}));
    assert_ne!(moved.as_ref(), Some(&picture));
    // Turned to the crate, the same moment is another picture.
    let (_, turned) = capture(json!({"op":"capture","entity":"4"}));
    assert_ne!(turned, moved);

    let bigger = test_glb(|doc| doc["nodes"][0]["scale"] = json!([3.0, 3.0, 3.0]));
    std::fs::write(dir.path().join(CRATE), bigger).unwrap();
    capture(json!({"op":"scrub","tick":0}));
    let (again, same) = capture(json!({"op":"capture"}));
    assert_eq!(same, Some(picture));
    assert_eq!(again["state_digest"], first["state_digest"]);
    capture(json!({"op":"start"}));
    let (_, changed) = capture(json!({"op":"capture"}));
    assert_ne!(changed, same);
}
