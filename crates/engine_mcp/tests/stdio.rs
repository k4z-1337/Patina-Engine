#![cfg(not(target_family = "wasm"))]
use engine_editor::StudioState;
use engine_scene::{EntityRecord, SceneDocument, SceneEntityId};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

/// Software Vulkan can fault if two headless contexts are live at once,
/// even when device creation is serialized. Bind this before the renderer and
/// device so they both drop before the next test acquires the guard.
fn hold_headless_gpu() -> std::sync::MutexGuard<'static, ()> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    DEVICE.lock().unwrap_or_else(|error| error.into_inner())
}

fn command(project: &Path, scene: &str, write: bool) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    cmd.arg("--stdio")
        .arg("--project")
        .arg(project)
        .arg("--scene")
        .arg(scene);
    if write {
        cmd.arg("--write");
    }
    // Export finds stub players, not ones built on this machine: CI's runners have none, and
    // a test meant to pass there must not lean on `target/web-dist`. A test that wants other
    // players sets these again.
    for (key, path) in stub_players() {
        cmd.env(key, path);
    }
    cmd
}

/// A headless GPU for Studio's game frame, failing closed. When CI asks for a GPU
/// (`PATINA_EXPECT_GPU_BACKEND`, or `ENGINE_GPU_TESTS` = `1`/`true` as the GPU crates' build
/// scripts read it), no adapter or another backend panics, naming both. Otherwise a host with
/// no adapter prints `skipped: no GPU adapter` and gets `None`.
fn headless_gpu() -> Option<engine_render::GpuContext> {
    // A set variable always demands a GPU on a named backend; a blank one is a CI mistake.
    let expected = std::env::var_os("PATINA_EXPECT_GPU_BACKEND").map(|raw| {
        raw.to_str()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| {
                panic!("PATINA_EXPECT_GPU_BACKEND is set but blank or not UTF-8 ({raw:?}); name vulkan or gl, or unset it")
            })
    });
    let gpu_tests = std::env::var("ENGINE_GPU_TESTS").ok();
    let required = expected.is_some()
        || gpu_tests
            .as_deref()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let gpu = match engine_render::GpuContext::new_headless_blocking(&Default::default()) {
        Ok(gpu) => gpu,
        Err(e) => {
            assert!(
                !required,
                "GPU required (PATINA_EXPECT_GPU_BACKEND={expected:?}, ENGINE_GPU_TESTS={gpu_tests:?}) \
                 but no adapter: {e}; install Mesa lavapipe/llvmpipe and set WGPU_BACKEND, or unset both"
            );
            eprintln!("skipped: no GPU adapter");
            eprintln!("  headless GPU: {e}");
            return None;
        }
    };
    if let Some(expected) = expected {
        let info = gpu.adapter.get_info();
        assert!(
            info.backend.to_str().eq_ignore_ascii_case(&expected),
            "PATINA_EXPECT_GPU_BACKEND={expected:?} but wgpu picked {:?} ({}); set WGPU_BACKEND={} so only that backend is enumerated",
            info.backend,
            info.name,
            expected
        );
    }
    Some(gpu)
}

/// Stub players for every agent, made once in Cargo's scratch folder: written to a folder of
/// their own and renamed into place, so a test process never reads a half-written one. A folder
/// already there is used only when it holds exactly what this process made: CI restores
/// `target/` from a cache that can bring it back incomplete, and an export from such a player
/// fails on the file it lacks.
fn stub_players() -> &'static [(&'static str, std::path::PathBuf)] {
    static PLAYERS: std::sync::OnceLock<Vec<(&'static str, std::path::PathBuf)>> =
        std::sync::OnceLock::new();
    PLAYERS.get_or_init(|| {
        let scratch = Path::new(env!("CARGO_TARGET_TMPDIR"));
        let ready = scratch.join("stub-players-v1");
        let made = tempfile::tempdir_in(scratch).unwrap();
        let made_path = made.path().to_owned();
        let env = destruction::stub_players(&made_path);
        if !ready.is_dir() {
            // Another test process may rename its own into place first; either one serves.
            let _ = fs::rename(&made_path, &ready);
        }
        let root = if !made_path.exists() || holds_the_same(&made_path, &ready) {
            ready
        } else {
            // Not what this process made, or incomplete: put this process's in its place, or
            // keep its own if another process holds the name.
            let stale = scratch.join(format!("stub-players-stale-{}", std::process::id()));
            if fs::rename(&ready, &stale).is_ok() {
                let _ = fs::remove_dir_all(&stale);
            }
            if fs::rename(&made_path, &ready).is_ok() {
                ready
            } else {
                made.keep()
            }
        };
        assert!(root.is_dir(), "stub players at {}", root.display());
        env.into_iter()
            .map(|(key, path)| (key, root.join(path.strip_prefix(&made_path).unwrap())))
            .collect()
    })
}

/// Whether every file under `made` is under `ready` too, byte for byte.
fn holds_the_same(made: &Path, ready: &Path) -> bool {
    let mut stack = vec![made.to_owned()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            return false;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let theirs = ready.join(path.strip_prefix(made).unwrap());
            if fs::read(&path).ok() != fs::read(&theirs).ok() {
                return false;
            }
        }
    }
    true
}
struct Client {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    id: u32,
}
impl Client {
    fn new(project: &Path, write: bool) -> Self {
        Self::with_permissions(project, write, false)
    }
    fn with_permissions(project: &Path, write: bool, execute: bool) -> Self {
        let mut command = command(project, "map.scene.json", write);
        if execute {
            command.arg("--execute");
        }
        Self::launch(command)
    }
    fn launch(command: Command) -> Self {
        Self::launch_as(command, "test-studio")
    }
    /// Launches and initializes a client that names itself `name`.
    fn launch_as(command: Command, name: &str) -> Self {
        // Exercise existing clients and their strict one-page budgets unchanged.
        Self::with_capabilities(
            command,
            name,
            json!({"experimental":{"patina":{"toolSurface":"legacy"}}}),
        )
    }
    fn with_capabilities(mut command: Command, name: &str, capabilities: Value) -> Self {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut c = Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            id: 0,
        };
        let r=c.rpc("initialize",json!({"protocolVersion":"2025-11-25","capabilities":capabilities,"clientInfo":{"name":name,"version":"1"}}));
        assert_eq!(r["result"]["protocolVersion"], "2025-11-25");
        c.send(&json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
        c
    }
    fn send(&mut self, v: &Value) {
        writeln!(self.input, "{v}").unwrap();
        self.input.flush().unwrap();
    }
    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        self.send(&json!({"jsonrpc":"2.0","id":self.id,"method":method,"params":params}));
        let mut line = String::new();
        assert_ne!(
            self.output.read_line(&mut line).unwrap(),
            0,
            "server closed"
        );
        let r: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(r["id"], self.id);
        r
    }
    fn call(&mut self, name: &str, args: Value, success: bool) -> Value {
        let r = self.rpc("tools/call", json!({"name":name,"arguments":args}));
        assert_eq!(r["result"]["isError"], !success, "{r}");
        let data = r["result"]["structuredContent"].clone();
        assert_eq!(
            serde_json::from_str::<Value>(r["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap(),
            data
        );
        data
    }
}
impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
fn initial() -> SceneDocument {
    let mut d = SceneDocument::new_template("Hero", 16);
    let id = SceneEntityId(u64::MAX - 1);
    d.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components: Default::default(),
        },
    );
    d.next_entity_id = u64::MAX;
    d
}
fn paint(layer: &str) -> Value {
    json!({"op":"tile.paint","layer":layer,"cell":[-17,3],"tile":7})
}
fn revision(n: u32) -> Value {
    json!({"expected_revision":n.to_string()})
}
fn batch(edits: Value) -> Value {
    json!({"expected_revision":"0","label":"Build gate","edits":edits,"dry_run":false,"idempotency_key":"gate-1"})
}

#[test]
fn headless_transaction_matches_real_studio_edits_and_undo() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("map.scene.json");
    let baseline = initial();
    baseline.save_to_path(&path).unwrap();
    let mut c = Client::new(temp.path(), true);
    let tools = c.rpc("tools/list", json!({}));
    assert!(tools.to_string().len() < 32768);
    assert!(
        tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .all(|t| t["inputSchema"]["type"] == "object")
    );
    let ids = c.call("scene_summary", json!({}), true);
    let id = (u64::MAX - 1).to_string();
    assert_eq!(ids["entities"], json!([id]));
    let schema = c.call("schema_describe", json!({"component":"engine.name"}), true);
    assert_eq!(schema["fields"][0]["schema"]["type"], "string");
    let prop = json!({"op":"component.set","entity":id,"component":"engine.name","field":"value","value":"Gatekeeper"});
    let mut edits = batch(json!([paint("Ground"), prop]));
    let mut invalid = edits.clone();
    invalid["edits"][1]["value"] = json!(false);
    let e = c.call("transaction_apply", invalid, false);
    assert_eq!(e["index"], 1);
    assert_eq!(
        c.call("tile_get", json!({"layer":"Ground","cell":[-17,3]}), true)["tile"],
        0
    );
    edits["dry_run"] = json!(true);
    let preview = c.call("transaction_apply", edits.clone(), true);
    assert_eq!(preview["revision"], "0");
    assert_eq!(preview["changes"][0]["before"], 0);
    assert_eq!(c.call("history_list", json!({}), true)["undo_count"], 0);
    edits["dry_run"] = json!(false);
    let applied = c.call("transaction_apply", edits.clone(), true);
    assert_eq!(applied["revision"], "1");
    assert_eq!(c.call("transaction_apply", edits.clone(), true), applied);
    let mut conflict = edits.clone();
    conflict["label"] = json!("Other");
    assert_eq!(
        c.call("transaction_apply", conflict, false)["code"],
        "key_reused"
    );
    edits.as_object_mut().unwrap().remove("idempotency_key");
    assert_eq!(
        c.call("transaction_apply", edits, false)["code"],
        "revision_conflict"
    );
    let hist = c.call("history_list", json!({}), true);
    assert_eq!(hist["undo_count"], 1);
    assert_eq!(hist["actions"][0]["actor"], "stdio:test-studio");
    assert_eq!(SceneDocument::load_from_path(&path).unwrap(), baseline);
    c.call("scene_save", revision(1), true);
    let committed = SceneDocument::load_from_path(&path).unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.doc = baseline.clone();
    studio
        .paint_specific_tile_at("Ground", [-17, 3].into(), 7, None)
        .unwrap();
    studio
        .set_entity_property(
            SceneEntityId(u64::MAX - 1),
            "engine.name",
            "value",
            json!("Gatekeeper"),
            None,
        )
        .unwrap();
    assert_eq!(studio.doc, committed);
    assert_eq!(c.call("undo", revision(1), true)["label"], "Build gate");
    c.call("scene_save", revision(2), true);
    assert_eq!(SceneDocument::load_from_path(&path).unwrap(), baseline);
    c.call("redo", revision(2), true);
    c.call("scene_save", revision(3), true);
    assert_eq!(SceneDocument::load_from_path(&path).unwrap(), committed);
    assert_eq!(
        c.call("entity_get", json!({"entity":id}), true)["components"]["engine.name"]["value"],
        "Gatekeeper"
    );
    fs::write(&path, "external change").unwrap();
    assert_eq!(
        c.call("scene_save", revision(3), false)["code"],
        "external_change"
    );
    assert_eq!(fs::read_to_string(&path).unwrap(), "external change");
}

#[test]
fn saving_a_painted_layer_preserves_extension_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("map.scene.json");
    let mut raw = serde_json::to_value(initial()).unwrap();
    raw["extension"] = json!({"author": "team"});
    raw["tile_layers"][0]["extension"] = json!(55);
    fs::write(&path, raw.to_string()).unwrap();
    let mut c = Client::new(temp.path(), true);
    c.call("transaction_apply", batch(json!([paint("Ground")])), true);
    c.call("scene_save", revision(1), true);
    let saved: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(saved["extension"], raw["extension"]);
    assert_eq!(saved["tile_layers"][0]["extension"], 55);
    assert_ne!(
        saved["tile_layers"][0]["chunks"],
        raw["tile_layers"][0]["chunks"]
    );
}

#[test]
fn read_scope_allows_preview_rejects_even_unadvertised_writes_and_limits_writers() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("map.scene.json");
    initial().save_to_path(&path).unwrap();
    let mut c = Client::new(temp.path(), false);
    assert!(!temp.path().join(".patina-mcp.lock").exists());
    let tools = c.rpc("tools/list", json!({}));
    assert!(
        !tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "scene_save")
    );
    let mut args = batch(json!([paint("Ground")]));
    assert_eq!(
        c.call("transaction_apply", args.clone(), false)["code"],
        "permission_denied"
    );
    args["dry_run"] = json!(true);
    assert_eq!(c.call("transaction_apply", args, true)["revision"], "0");
    for name in ["undo", "redo", "scene_save"] {
        assert_eq!(
            c.call(name, revision(0), false)["code"],
            "permission_denied"
        );
    }
    assert_eq!(
        c.call(
            "tile_get",
            json!({"layer":"Ground","cell":[0,0],"path":"bad"}),
            false
        )["code"],
        "invalid_arguments"
    );
    let _writer = Client::new(temp.path(), true);
    let duplicate = command(temp.path(), "map.scene.json", true)
        .output()
        .unwrap();
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("writer lock"));
}

#[test]
fn rejects_escaping_paths_broken_chunks_and_oversized_transport_frames() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("map.scene.json");
    initial().save_to_path(&path).unwrap();
    assert!(
        !command(temp.path(), "../map.scene.json", false)
            .output()
            .unwrap()
            .status
            .success()
    );
    let mut command = command(temp.path(), "map.scene.json", false);
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    input.write_all(&vec![b' '; 1024 * 1024 + 1]).unwrap();
    drop(input);
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    let mut bad = initial();
    bad.tile_layers[0].chunks.insert("0,0".into(), vec![1]);
    bad.save_to_path(&path).unwrap();
    let out = command.stdin(Stdio::null()).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("tile chunk length"));
}

#[path = "cases/actors.rs"]
mod actors;
#[path = "cases/combat.rs"]
mod combat;
#[path = "cases/game_frame.rs"]
mod game_frame;
#[path = "cases/game_projection.rs"]
mod game_projection;
#[path = "cases/lend.rs"]
mod lend;
#[path = "cases/platformer.rs"]
mod platformer;
#[path = "cases/shared_session.rs"]
mod shared_session;
#[path = "cases/studio_hosts.rs"]
mod studio_hosts;
#[path = "cases/studio_session.rs"]
mod studio_session;
#[path = "cases/studio_stats.rs"]
mod studio_stats;
#[path = "cases/studio_viewport.rs"]
mod studio_viewport;
#[path = "cases/tween_stdio.rs"]
mod tween_stdio;

#[path = "cases/localized_stdio.rs"]
mod localized_stdio;

#[path = "cases/scene_identity.rs"]
mod scene_identity;

#[path = "cases/scene_space.rs"]
mod scene_space;

#[path = "cases/scene3d_components.rs"]
mod scene3d_components;

#[path = "cases/playtest_stdio.rs"]
mod playtest_stdio;

#[path = "cases/save_archive.rs"]
mod save_archive;

#[path = "cases/navigation.rs"]
mod navigation;

#[path = "cases/brain_author.rs"]
mod brain_author;

#[path = "cases/ai_live.rs"]
mod ai_live;

#[path = "cases/terrain.rs"]
mod terrain;

#[path = "cases/material.rs"]
mod material;

#[path = "cases/timeline.rs"]
mod timeline;

#[path = "cases/accessibility.rs"]
mod accessibility;

#[path = "cases/camera_shakes.rs"]
mod camera_shakes;

#[path = "cases/sprite.rs"]
mod sprite;

#[path = "cases/dynamics.rs"]
mod dynamics;

#[path = "cases/destruction.rs"]
mod destruction;

#[path = "cases/dynamics_export.rs"]
mod dynamics_export;

#[path = "cases/animator.rs"]
mod animator;

#[path = "cases/crash.rs"]
mod crash;

#[path = "cases/debugger.rs"]
mod debugger;

#[path = "cases/project.rs"]
mod project;

#[path = "cases/mcp6_e2e.rs"]
mod mcp6_e2e;

#[path = "cases/rig2d.rs"]
mod rig2d;

#[path = "cases/spline_terrain.rs"]
mod spline_terrain;

#[path = "cases/psd.rs"]
mod psd;

#[path = "cases/net.rs"]
mod net;
#[path = "cases/prefab_edit.rs"]
mod prefab_edit;
#[path = "cases/script_edit.rs"]
mod script_edit;
#[path = "cases/tool_docs.rs"]
mod tool_docs;

#[path = "cases/meadowbrook.rs"]
mod meadowbrook;

#[path = "cases/validate.rs"]
mod validate;

#[path = "cases/file_ops.rs"]
mod file_ops;

#[path = "cases/create_map.rs"]
mod create_map;
#[path = "cases/host_create_map.rs"]
mod host_create_map;

#[path = "cases/export_apply.rs"]
mod export_apply;
#[path = "cases/export_components.rs"]
mod export_components;
#[path = "cases/export_issues.rs"]
mod export_issues;
#[path = "cases/export_transforms.rs"]
mod export_transforms;
#[path = "cases/file_caps.rs"]
mod file_caps;
#[path = "cases/map_recovery_offer.rs"]
mod map_recovery_offer;
#[path = "cases/map_save_conflict.rs"]
mod map_save_conflict;
#[path = "cases/material_files.rs"]
mod material_files;
#[path = "cases/material_invalid.rs"]
mod material_invalid;
#[path = "cases/missing_asset.rs"]
mod missing_asset;
#[path = "cases/missing_script.rs"]
mod missing_script;
#[path = "cases/preflight_files.rs"]
mod preflight_files;
#[path = "cases/rename_prefab_references.rs"]
mod rename_prefab_references;
#[path = "cases/rename_recovery_references.rs"]
mod rename_recovery_references;
#[path = "cases/rename_references.rs"]
mod rename_references;
#[path = "cases/script_params.rs"]
mod script_params;
#[path = "cases/script_read.rs"]
mod script_read;
#[path = "cases/script_save_conflict.rs"]
mod script_save_conflict;
#[path = "cases/sound_loop.rs"]
mod sound_loop;
#[path = "cases/sound_sidecars.rs"]
mod sound_sidecars;
#[path = "cases/structure_files.rs"]
mod structure_files;
#[path = "cases/tile_filter_export.rs"]
mod tile_filter_export;
#[path = "cases/tileset_export.rs"]
mod tileset_export;
#[path = "cases/uncompilable_script.rs"]
mod uncompilable_script;
#[path = "cases/unreadable_files.rs"]
mod unreadable_files;
#[path = "cases/validate_apply.rs"]
mod validate_apply;
#[path = "cases/viewport_material.rs"]
mod viewport_material;
#[path = "cases/viewport_tile_filter.rs"]
mod viewport_tile_filter;

#[path = "cases/behavior_attach.rs"]
mod behavior_attach;
#[path = "cases/brush_footprint.rs"]
mod brush_footprint;
#[path = "cases/group_delete.rs"]
mod group_delete;
#[path = "cases/group_move.rs"]
mod group_move;
#[path = "cases/history_entries.rs"]
mod history_entries;
#[path = "cases/layer_tileset.rs"]
mod layer_tileset;
#[path = "cases/linked_map_recovery.rs"]
mod linked_map_recovery;
#[path = "cases/permission_tiers.rs"]
mod permission_tiers;
#[path = "cases/project_upgrade.rs"]
mod project_upgrade;
#[path = "cases/save_unknown_keys.rs"]
mod save_unknown_keys;
#[path = "cases/scene_recover.rs"]
mod scene_recover;
#[path = "cases/scene_save_recovery.rs"]
mod scene_save_recovery;
#[path = "cases/selective_undo.rs"]
mod selective_undo;
#[path = "cases/studio_entity_edits.rs"]
mod studio_entity_edits;
#[path = "cases/tile_chunks.rs"]
mod tile_chunks;
#[path = "cases/tile_fill.rs"]
mod tile_fill;

#[path = "cases/scene_spelling.rs"]
mod scene_spelling;

#[path = "cases/document_history.rs"]
mod document_history;

#[path = "cases/viewport.rs"]
mod viewport;

#[path = "cases/review.rs"]
mod review;

#[path = "cases/debug_session_3d.rs"]
mod debug_session_3d;
#[path = "cases/discovery.rs"]
mod discovery;
#[path = "cases/gizmo3d_and_glb.rs"]
mod gizmo3d_and_glb;
#[path = "cases/renderer3d_controls.rs"]
mod renderer3d_controls;
