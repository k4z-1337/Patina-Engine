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
