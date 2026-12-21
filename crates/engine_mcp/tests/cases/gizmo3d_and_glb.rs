//! End-to-end MCP parity proofs for Studio 3D viewport gizmos (`rotate`, `scale`, `gizmo_space`,
//! `view_3d`, `pose_3d`, shared command-bus coalescing, mid-drag `ChangedDuringGesture`) and
//! `.glb` 3D Model inspection (`project_files`, `project_file_edit`, `glb_inspect`, `tool_search`,
//! `docs_search`, and `+0 B` `Surface::Legacy` `tools/list` budget).

use super::{Client, command, initial};
use egui::{Pos2, Rect, vec2};
use engine_editor::gizmo3d_ui::{
    current_gizmo_visual_3d, finish_gizmo_drag_3d, try_begin_gizmo_drag_3d, update_gizmo_drag_3d,
};
use engine_editor::glb_inspector::load_project_glb_preview;
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use engine_editor::{CommandAction, GizmoSpace, StudioState, StudioTool};
use engine_scene::viewport::gizmo3d::GizmoAxis3d;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use std::{fs, io, thread};

fn build_test_glb(with_skin: bool, with_camera: bool) -> Vec<u8> {
    let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.5, -1.0]];
    let indices: [u16; 3] = [0, 1, 2];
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

    let mut root = json!({
        "asset": { "version": "2.0", "generator": "patina-e4-mcp-parity" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "PillarNode", "mesh": 0, "translation": [1.0, 0.0, -2.0] }],
        "meshes": [{
            "name": "PillarMesh",
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "indices": 1,
                "material": 0
            }]
        }],
        "materials": [{
            "name": "StoneMat",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.7, 0.72, 0.75, 1.0],
                "metallicFactor": 0.1,
                "roughnessFactor": 0.9
            }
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
                "min": [0.0, 0.0, -1.0],
                "max": [2.0, 1.5, 0.0]
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": 3,
                "type": "SCALAR"
            }
        ]
    });
    if with_skin {
        root["skins"] = json!([{ "joints": [0] }]);
    }
    if with_camera {
        root["cameras"] = json!([{
            "type": "perspective",
            "perspective": { "yfov": 0.8, "znear": 0.1 }
        }]);
    }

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

#[test]
fn glb_inspect_discovery_files_and_studio_parity_with_zero_legacy_budget_growth() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    initial()
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();
    fs::create_dir_all(root.join("models")).unwrap();
    fs::write(root.join("models/pillar.glb"), build_test_glb(false, true)).unwrap();
    fs::write(root.join("models/skinned.glb"), build_test_glb(true, false)).unwrap();

    // 1. Default Workflow surface discovers `glb_inspect` via `tool_search` and `docs_search`,
    //    and `Surface::Legacy` `tools/list` stays strictly under 32,768 B without `glb_inspect` inflating it.
    let mut wf =
        Client::with_capabilities(command(root, "map.scene.json", true), "wf-agent", json!({}));
    let search_hit = wf.call("tool_search", json!({"name": "glb_inspect"}), true);
    assert_eq!(search_hit["total"], 1);
    assert_eq!(search_hit["matches"][0]["name"], "glb_inspect");
    assert_eq!(
        search_hit["matches"][0]["annotations"]["readOnlyHint"],
        true
    );

    let doc_hit = wf.call("docs_search", json!({"query": "glb_inspect"}), true);
    assert!(
        doc_hit["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "glb_inspect" && m["details"].is_string()),
        "{doc_hit}"
    );
    let gizmo_doc = wf.call("docs_search", json!({"query": "gizmo_space"}), true);
    assert!(
        gizmo_doc["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "viewport"),
        "{gizmo_doc}"
    );

    // 2. `project_files` lists `.glb` models with `kind: "glb"`, and `project_file_edit` renames & undoes `.glb`!
    let files = wf.call("project_files", json!({}), true);
    let entries = files["entries"].as_array().unwrap();
    assert!(
        entries
            .iter()
            .any(|f| f["path"] == "models/pillar.glb" && f["kind"] == "glb"),
        "{files}"
    );

    let rev = wf.call("session_info", json!({}), true)["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let renamed = wf.call(
        "project_file_edit",
        json!({
            "op": "rename",
            "path": "models/pillar.glb",
            "new_name": "obelisk",
            "expected_revision": rev,
            "dry_run": false
        }),
        true,
    );
    assert_eq!(renamed["new_path"], "models/obelisk.glb");
    assert!(root.join("models/obelisk.glb").is_file());
    wf.call(
        "project_file_edit",
        json!({
            "op": "undo",
            "expected_revision": rev,
            "dry_run": false
        }),
        true,
    );
    assert!(root.join("models/pillar.glb").is_file());

    // 3. `glb_inspect` returns the exact same report as Studio's `load_project_glb_preview`!
    let mcp_report = wf.call("glb_inspect", json!({"path": "models/pillar.glb"}), true);
    let studio_preview = load_project_glb_preview(root, "models/pillar.glb").unwrap();
    let mut expected_json = serde_json::to_value(&studio_preview.report).unwrap();
    expected_json["path"] = json!("models/pillar.glb");
    assert_eq!(mcp_report, expected_json);
    assert_eq!(mcp_report["totals"]["meshes"], 1);
    assert_eq!(mcp_report["totals"]["triangles"], 1);
    assert_eq!(mcp_report["diagnostics"][0]["code"], "ignored_gltf_feature");
    assert_eq!(mcp_report["diagnostics"][0]["feature"], "cameras");

    // 4. Structured refusals (`unsupported_gltf_feature`, `path_outside_project`, `glb_not_found`, `not_a_glb_file`).
    for (bad_path, expected_code) in [
        ("models/skinned.glb", "unsupported_gltf_feature"),
        ("../outside.glb", "path_outside_project"),
        ("models/missing.glb", "glb_not_found"),
        ("map.scene.json", "not_a_glb_file"),
    ] {
        let err = wf.call("glb_inspect", json!({"path": bad_path}), false);
        assert_eq!(err["code"], expected_code, "{bad_path}: {err}");
        assert_eq!(err["mutated"], false);
        for key in ["message", "path", "expected", "got", "hint"] {
            assert!(
                err[key].as_str().is_some_and(|s| !s.is_empty()),
                "{bad_path} missing {key}: {err}"
            );
        }
    }

    drop(wf);
    let mut legacy = Client::new(root, true);
    let legacy_list = legacy.rpc("tools/list", json!({}));
    assert!(serde_json::to_vec(&legacy_list).unwrap().len() < 32_768);
    assert!(
        !legacy_list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "glb_inspect"),
        "glb_inspect stays out of Surface::Legacy tools/list (+0 B)"
    );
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
fn hosted_studio_3d_gizmo_controls_read_write_undo_and_mid_drag_conflict_parity() {
    let project = tempfile::tempdir().unwrap();
    let sessions_dir = tempfile::tempdir().unwrap();
    let sessions = sessions_dir.path().join("s");
    let root = project.path();

    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio
        .start_sharing(Some(&sessions), Arc::new(|| {}))
        .unwrap();

    let mut writer = SharedBridgeClient::connect(&mut studio, &sessions, "gizmo-agent", true);

    // 1. Agent previews (`dry_run: true`), commits, reads, and undoes `tool: "rotate"`,
    //    `gizmo_space: "world"`, and `view_3d: true` via `viewport.studio`!
    let view0 = writer.call(&mut studio, "viewport", json!({}), true);
    assert_eq!(view0["studio_controls"]["gizmo_space"], "local");
    assert_eq!(view0["studio_controls"]["view_3d"], false);

    let patch = json!({
        "expected_revision": view0["revision"],
        "expected_view_revision": view0["view_revision"],
        "dry_run": true,
        "ops": [{
            "op": "viewport.studio",
            "controls": {
                "tool": "rotate",
                "gizmo_space": "world",
                "view_3d": true
            }
        }]
    });
    let preview = writer.call(&mut studio, "viewport", patch.clone(), true);
    assert_eq!(preview["studio_controls"]["tool"], "rotate");
    assert_eq!(preview["studio_controls"]["gizmo_space"], "world");
    assert_eq!(preview["studio_controls"]["view_3d"], true);
    assert_eq!(
        studio.gizmo_space,
        GizmoSpace::Local,
        "dry_run left Studio untouched"
    );
    assert!(!studio.view_3d());

    let mut commit = patch;
    commit["dry_run"] = json!(false);
    let applied_rot = writer.call(&mut studio, "viewport", commit, true);
    assert_eq!(studio.active_tool, StudioTool::Rotate);
    assert_eq!(studio.gizmo_space, GizmoSpace::World);
    assert!(studio.view_3d_active());

    // Switch to `tool: "scale"` over MCP as well, then undo twice to exercise both 3D tools!
    let applied = writer.call(
        &mut studio,
        "viewport",
        json!({
            "expected_revision": applied_rot["revision"],
            "expected_view_revision": applied_rot["view_revision"],
            "dry_run": false,
            "ops": [{
                "op": "viewport.studio",
                "controls": { "tool": "scale" }
            }]
        }),
        true,
    );
    assert_eq!(studio.active_tool, StudioTool::Scale);
    assert_eq!(applied["studio_controls"]["tool"], "scale");

    // Present one UI frame and verify Studio renders `viewport_3d`!
    let ctx = egui::Context::default();
    engine_editor::theme::install_studio_fonts(&ctx);
    let mut ui_state = StudioUiInteraction::default();
    let raw = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        draw_studio_ui(
            ui,
            &mut studio,
            &mut ui_state,
            egui::TextureId::default(),
            egui::TextureId::default(),
            0.0,
        );
    });
    out.textures_delta.clear();
    assert!(ui_state.visible_panels().contains(&"viewport_3d"));

    // Undo both view changes over MCP -> restores `Rotate`, then 2D tool, `Local` gizmo space, and `view_3d: false`!
    let undone_scale = writer.call(
        &mut studio,
        "viewport",
        json!({
            "expected_revision": applied["revision"],
            "expected_view_revision": applied["view_revision"],
            "dry_run": false,
            "ops": [{ "op": "viewport.undo" }]
        }),
        true,
    );
    assert_eq!(undone_scale["studio_controls"]["tool"], "rotate");
    let undone = writer.call(
        &mut studio,
        "viewport",
        json!({
            "expected_revision": undone_scale["revision"],
            "expected_view_revision": undone_scale["view_revision"],
            "dry_run": false,
            "ops": [{ "op": "viewport.undo" }]
        }),
        true,
    );
    assert_eq!(undone["studio_controls"]["gizmo_space"], "local");
    assert_eq!(undone["studio_controls"]["view_3d"], false);
    assert_eq!(studio.gizmo_space, GizmoSpace::Local);
    assert!(!studio.view_3d());

    // 2. Shared command-bus parity + mid-drag `ChangedDuringGesture` protection:
    //    Begin a 3D Translate gizmo drag in Studio, have the MCP agent edit the SAME entity's
    //    transform mid-drag, and verify Studio refuses the stale drag continuation with
    //    `ChangedDuringGesture` while `session_info.gesture_notices` informs the agent!
    studio.execute_command_action(CommandAction::ToggleView3d);
    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Move));
    studio.snap_to_grid = false;
    let entity = studio.selected_entity.expect("selected starter entity");
    let rect = Rect::from_min_size(Pos2::new(100.0, 80.0), vec2(800.0, 520.0));
    let target_pos = engine_scene::viewport::gizmo3d::resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        engine_scene::viewport::gizmo3d::document_space(&studio.doc),
        entity,
    )
    .unwrap()
    .position_m
    .to_array();
    studio.rig_3d_mut().frame_sphere(target_pos, 3.0);

    let vis = current_gizmo_visual_3d(&studio, rect).expect("3D translate gizmo");
    let z_ax = vis.axes.iter().find(|a| a.axis == GizmoAxis3d::Z).unwrap();
    let grab = z_ax.origin_screen.lerp(z_ax.tip_screen, 0.75);
    let dir_pts = (z_ax.tip_screen - z_ax.origin_screen).normalize();
    assert!(try_begin_gizmo_drag_3d(
        &mut studio,
        &mut ui_state,
        rect,
        grab
    ));
    update_gizmo_drag_3d(
        &mut studio,
        &mut ui_state,
        rect,
        grab + dir_pts * 12.0,
        false,
    );
    assert!(ui_state.gizmo3d.active_drag.is_some());

    // Agent modifies the same entity's `engine.transform.z` while Studio's 3D drag is live!
    let info_mid = writer.call(&mut studio, "session_info", json!({}), true);
    writer.call(
        &mut studio,
        "transaction_apply",
        json!({
            "expected_revision": info_mid["revision"],
            "label": "Agent mid-drag Z override",
            "dry_run": false,
            "edits": [{
                "op": "component.set",
                "entity": entity.0.to_string(),
                "component": "engine.transform",
                "field": "z",
                "value": 42.0
            }]
        }),
        true,
    );

    // Studio's next drag frame hits `ChangedDuringGesture`, stops the gesture cleanly, and records a notice!
    update_gizmo_drag_3d(
        &mut studio,
        &mut ui_state,
        rect,
        grab + dir_pts * 24.0,
        false,
    );
    assert!(
        ui_state.gizmo3d.active_drag.is_none(),
        "stale 3D gizmo drag stopped on ChangedDuringGesture"
    );
    assert!(
        studio.last_error_banner.is_some(),
        "Studio surfaced mid-gesture conflict banner"
    );
    finish_gizmo_drag_3d(&mut studio, &mut ui_state);

    let after_notice = writer.call(&mut studio, "session_info", json!({}), true);
    assert!(
        !after_notice["gesture_notices"]
            .as_array()
            .unwrap()
            .is_empty(),
        "agent received gesture_notices after mid-drag conflict: {after_notice}"
    );
    assert_eq!(
        studio
            .doc
            .get_effective_property(
                entity,
                "engine.transform",
                "z",
                &studio.registry,
                &studio.prefabs
            )
            .unwrap(),
        Some(json!(42.0)),
        "agent's committed edit was preserved intact"
    );

    writer.close(&mut studio);
    studio.stop_sharing();
}
