use super::*;
use engine_net::{HostingKind, Net, NetPresetConfig, SimModeKind};

#[test]
fn networking_presets_warnings_undo_and_conformance_work_over_stdio() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("NetStage", 16)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();

    let mut c = Client::with_permissions(root.path(), true, true);

    // 1. tools/list remains compact (< 32 KiB) and docs_search finds network_session.
    let tools_list = c.rpc("tools/list", json!({}));
    assert!(
        serde_json::to_vec(&tools_list).unwrap().len() < 32 * 1024,
        "tools/list exceeded 32 KiB budget"
    );
    let docs = c.call("docs_search", json!({"query": "networking"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["field"] == "network_session")
    );
    for kw in ["quic", "preflight", "dedicated"] {
        let hit = c.call("docs_search", json!({"query": kw}), true);
        assert!(
            hit["matches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["tool"] == "net_preset"),
            "docs_search({kw}) should surface net_preset"
        );
    }

    // 2. List all 7 preset cards.
    let listed = c.call("net_preset", json!({"op": "list"}), true);
    assert_eq!(listed["presets"].as_array().unwrap().len(), 7);
    assert!(listed["current"].is_null());

    // 3. Dry-run and commit the RTS preset via net_preset, checking honesty warning and undo/redo.
    let dry = c.call(
        "net_preset",
        json!({"op": "set_preset", "preset": "rts", "expected_revision": "0", "dry_run": true}),
        true,
    );
    assert_eq!(dry["dry_run"], true);
    assert_eq!(dry["preset"], "rts");
    assert!(
        dry["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "rts_fog_not_secret")
    );
    let committed = c.call(
        "net_preset",
        json!({"op": "set_preset", "preset": "rts", "expected_revision": "0", "dry_run": false}),
        true,
    );
    assert_eq!(committed["revision"], "1");

    // 4. Edit reflected scene.properties.network_session directly via transaction_apply; reject invalid unencrypted.
    let mut bad_plain = Net::coop();
    bad_plain.allow_unencrypted_transport = true;
    bad_plain.unencrypted_reason.clear();
    c.call(
        "transaction_apply",
        json!({
            "label": "Invalid unencrypted without reason",
            "expected_revision": "1",
            "dry_run": false,
            "edits": [{
                "op": "scene.property.set",
                "field": "network_session",
                "value": bad_plain
            }]
        }),
        false,
    );

    let fps_listen = Net::fps().players(16).listen();
    c.call(
        "transaction_apply",
        json!({
            "label": "Switch to FPS listen",
            "expected_revision": "1",
            "dry_run": false,
            "edits": [{
                "op": "scene.property.set",
                "field": "network_session",
                "value": fps_listen
            }]
        }),
        true,
    );
    let after = c.call("net_preset", json!({"op": "list"}), true);
    let parsed: NetPresetConfig = serde_json::from_value(after["current"].clone()).unwrap();
    assert_eq!(parsed.mode, SimModeKind::Fps);
    assert_eq!(parsed.hosting, HostingKind::Listen);
    assert!(
        after["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "fps_listen_host_untrusted")
    );

    // Undo reverts back to RTS cleanly.
    c.call("undo", json!({"expected_revision": "2"}), true);
    let undone = c.call("net_preset", json!({"op": "list"}), true);
    assert_eq!(undone["current"]["mode"], "rts_lockstep");

    // 5. Run adverse-network conformance kit over MCP.
    let report = c.call(
        "net_preset",
        json!({"op": "conformance", "profile": "bad_mobile", "seed": 4242}),
        true,
    );
    assert_eq!(report["passed"], true);
    assert_eq!(report["plaintext_refused_ok"], true);
    assert_eq!(report["auth_refusal_ok"], true);
    assert_eq!(report["version_and_schema_reject_ok"], true);
    assert_eq!(report["resume_rotation_ok"], true);
    assert!(report["hostile_inputs_shed"].as_u64().unwrap() >= 5);
    assert!(report["duplicates_dropped"].as_u64().unwrap() >= 1);
    assert!(report["rate_limited_dropped"].as_u64().unwrap() >= 1);

    // 6. Run authoritative replication + interest-security + prediction reconciliation check over MCP.
    let rep = c.call("net_preset", json!({"op": "replication_check"}), true);
    assert_eq!(rep["passed"], true);
    assert_eq!(rep["interest_hidden_absent_from_wire"], true);
    assert_eq!(rep["prediction_matched_authority"], true);
    assert!(
        rep["delta_snapshot_bytes"].as_u64().unwrap()
            < rep["full_snapshot_bytes"].as_u64().unwrap()
    );
    assert!(rep["hostile_anomalies_recorded"].as_u64().unwrap() >= 3);

    // 7. Run deterministic Rollback + Lockstep + Rewind + MMO Shard Handoff check over MCP.
    let modes = c.call("net_preset", json!({"op": "modes_check"}), true);
    assert_eq!(modes["passed"], true);
    assert_eq!(modes["rollback_checksums_matched"], true);
    assert_eq!(modes["rollback_desync_detected"], true);
    assert_eq!(modes["lockstep_checksums_matched"], true);
    assert_eq!(modes["rewind_abuse_clamped"], true);
    assert_eq!(modes["shard_handoff_ok"], true);
    assert_eq!(modes["shard_replay_rejected"], true);
    assert_eq!(modes["shard_wrong_audience_rejected"], true);
    assert_eq!(modes["shard_overload_shed"], true);

    // 8. Run live encrypted native QUIC TLS 1.3 loopback check over MCP.
    let quic = c.call("net_preset", json!({"op": "quic_check"}), true);
    assert_eq!(quic["passed"], true);
    assert_eq!(quic["alpn"], "patina-1");
    assert_eq!(quic["tls_version"], "TLS 1.3");
    assert_eq!(quic["zero_rtt_disabled"], true);
    assert_eq!(quic["wrong_pin_rejected"], true);
    assert!(quic["datagrams_received"].as_u64().unwrap() >= 95);
    assert_eq!(quic["reliable_messages_received"], 4);

    // 8b. Run the browser WebTransport loopback check over MCP: same socket, h3 session, both
    //     lane kinds, server close reason, refusals and a native client on the same port.
    let wt = c.call("net_preset", json!({"op": "webtransport_check"}), true);
    assert_eq!(wt["passed"], true, "{wt}");
    assert_eq!(wt["alpn"], "h3");
    assert_eq!(wt["connect_status"], 200);
    assert_eq!(wt["datagram_round_trip"], true);
    assert_eq!(wt["reliable_round_trip"], true);
    assert_eq!(wt["server_close_reason"], "webtransport check complete");
    assert_eq!(wt["unknown_path_status"], 404);
    assert_eq!(wt["refused_origin_status"], 403);
    // The WebSocket fallback refuses the same foreign page and admits the allowed one.
    assert_eq!(wt["ws_refused_origin_status"], 403);
    assert_eq!(wt["ws_allowed_origin_status"], 101);
    assert_eq!(wt["native_client_on_same_port"], true);
    assert!(wt["dev_cert_validity_secs"].as_u64().unwrap() <= 14 * 24 * 60 * 60);

    // 8c. A player whose UDP is dropped falls back to the WebSocket path, joins a dedicated host
    //     through the session handshake and moves its avatar.
    let fb = c.call("net_preset", json!({"op": "fallback_check"}), true);
    assert_eq!(fb["passed"], true, "{fb}");
    assert_eq!(fb["used_fallback"], true);
    assert!(
        fb["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("primary transport")
    );
    assert_eq!(fb["peer_security"]["kind"], "unencrypted");
    assert!(fb["controlled_entity"].as_u64().unwrap() > 0);
    assert!(fb["last_x_q64"].as_i64().unwrap() > fb["first_x_q64"].as_i64().unwrap());

    // 9. Run hostile-input parser fuzzing + 12-bot adverse-network soak + deployment preflight over MCP.
    let harden = c.call(
        "net_preset",
        json!({"op": "hardening_check", "seed": 20261211}),
        true,
    );
    assert_eq!(harden["passed"], true);
    assert_eq!(harden["fuzz"]["passed"], true);
    assert_eq!(harden["bot_soak"]["passed"], true);
    assert_eq!(harden["bot_soak"]["honest_bots_converged"], 11);
    assert!(harden["bot_soak"]["rate_limited_packets"].as_u64().unwrap() >= 1);

    let bad_pf = c.call(
        "net_preset",
        json!({"op": "preflight", "endpoint_url": "http://127.0.0.1:4433"}),
        true,
    );
    assert_eq!(bad_pf["ready_for_public_deploy"], false);
    let ok_pf = c.call(
        "net_preset",
        json!({"op": "preflight", "endpoint_url": "https://play.example.com:4433/patina"}),
        true,
    );
    assert_eq!(ok_pf["ready_for_public_deploy"], true);

    // 10. Run deterministic multiplayer replay journal, tampered tick-18 bisection, and IntegrityHook check over MCP.
    let replay = c.call("net_preset", json!({"op": "replay_evidence_check"}), true);
    assert_eq!(replay["passed"], true);
    assert_eq!(replay["clean_replay_verified"], true);
    assert_eq!(replay["tampered_first_divergent_tick"], 18);
    assert_eq!(replay["integrity_flagged_ok"], true);
    assert_eq!(replay["integrity_refused_ok"], true);
    // The version 3 journal a dedicated host records: built-in simulation, events, checkpoints.
    assert_eq!(replay["sim_id"], "patina.builtin_move2d.v2");
    assert_eq!(replay["sim_replay_verified"], true);
    assert_eq!(replay["sim_recorded_ticks"], 30);
    assert_eq!(replay["sim_tampered_first_divergent_tick"], 18);
    assert_eq!(replay["sim_bundle_digest"].as_str().unwrap().len(), 64);
    assert!(replay.get("sim_error").is_none(), "{replay}");

    // 11. Run zero-config local Play x2 (Host + 2 real encrypted QUIC clients via pinned invite) + schema manifest check.
    let px2 = c.call("net_preset", json!({"op": "play_x2"}), true);
    assert_eq!(px2["passed"], true);
    assert_eq!(px2["encrypted"], true);
    assert_eq!(px2["client1_saw_owner_secret"], true);
    assert_eq!(px2["client2_owner_secret_absent"], true);
    assert_eq!(px2["mismatched_manifest_refused"], true);
    assert_eq!(
        px2["client1_pos_x_q64"],
        px2["client2_observed_hero1_x_q64"]
    );
    assert!(
        px2["invite_uri"]
            .as_str()
            .unwrap()
            .starts_with("patina-invite://1/")
    );

    let m0 = c.call(
        "net_preset",
        json!({"op": "schema_manifest", "seed": 0}),
        true,
    );
    let m1 = c.call(
        "net_preset",
        json!({"op": "schema_manifest", "seed": 99}),
        true,
    );
    assert_ne!(m0["schema_hash"], m1["schema_hash"]);
    assert_eq!(m0["components"].as_array().unwrap().len(), 3);

    // 12. Run headless dedicated authoritative server smoke & scrape OpenMetrics/Prometheus text over MCP.
    let ded = c.call("net_preset", json!({"op": "dedicated_metrics"}), true);
    assert_eq!(ded["passed"], true);
    assert_eq!(ded["replay_verified"], true);
    let metrics = &ded["metrics"];
    assert_eq!(metrics["journal"]["paused"], false);
    assert_eq!(metrics["journal"]["missed_ticks"], 0);
    assert_eq!(metrics["journal"]["first_tick"], 1);
    assert_eq!(metrics["journal"]["last_tick"], metrics["ticks_completed"]);
    assert!(
        ded["prometheus_text"]
            .as_str()
            .unwrap()
            .contains("patina_net_journal_missed_ticks_total 0")
    );
    assert!(
        ded["prometheus_text"]
            .as_str()
            .unwrap()
            .contains("patina_net_active_peers 1")
    );
    assert!(
        ded["prometheus_text"]
            .as_str()
            .unwrap()
            .contains("patina_net_tick_us{quantile=\"0.99\"}")
    );
}

fn net_preset_read_only_hint(c: &mut Client) -> Value {
    let listed = c.rpc("tools/list", json!({}));
    listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "net_preset")
        .expect("net_preset listed in every session")["annotations"]["readOnlyHint"]
        .as_bool()
        // Left out when false, MCP's default.
        .map_or(json!(false), |b| json!(b))
}

#[test]
fn net_preset_enforces_write_and_execute_permission_tiers() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("NetStage", 16)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let live = [
        "quic_check",
        "webtransport_check",
        "fallback_check",
        "play_x2",
        "dedicated_metrics",
    ];

    let mut read = Client::with_permissions(root.path(), false, false);
    assert_eq!(net_preset_read_only_hint(&mut read), json!(true));
    read.call("net_preset", json!({"op": "list"}), true);
    let preview = read.call(
        "net_preset",
        json!({"op": "set_preset", "preset": "coop", "expected_revision": "0", "dry_run": true}),
        true,
    );
    assert_eq!(preview["preset"], "coop");
    let denied = read.call(
        "net_preset",
        json!({"op": "set_preset", "preset": "coop", "expected_revision": "0"}),
        false,
    );
    assert_eq!(denied["code"], "permission_denied");
    for op in live {
        let denied = read.call("net_preset", json!({"op": op}), false);
        assert_eq!(
            denied["code"], "permission_denied",
            "{op} in a read-only session"
        );
    }

    let mut write = Client::with_permissions(root.path(), true, false);
    assert_eq!(net_preset_read_only_hint(&mut write), json!(false));
    for op in live {
        let denied = write.call("net_preset", json!({"op": op}), false);
        assert_eq!(
            denied["code"], "permission_denied",
            "{op} without --execute"
        );
    }
}

/// A read-only session runs the in-memory listen server check, the same one Studio's
/// "Run listen server check" runs: the host plays on its own server beside a remote player.
#[test]
fn net_preset_runs_the_listen_server_check_without_execute() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("Listen", 16)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut read = Client::with_permissions(root.path(), false, false);
    let report = read.call("net_preset", json!({"op": "listen_check"}), true);
    assert_eq!(report["passed"], true, "{report}");
    assert_eq!(report["players"], 2);
    assert_eq!(report["worlds_match_server"], true);
    assert!(report["host_moved_px"][0].as_f64().unwrap() > 0.0);
    assert!(report["remote_moved_px"][1].as_f64().unwrap() > 0.0);
}

#[test]
fn play_pair_is_discoverable_atomic_reversible_and_execute_only() {
    let root = tempfile::tempdir().unwrap();
    let scene = root.path().join("map.scene.json");
    SceneDocument::new_template("Sandbox", 16)
        .save_to_path(&scene)
        .unwrap();
    let original = fs::read(&scene).unwrap();
    let read = json!({"op":"pair_status"});
    let mut batch = json!({"op":"pair", "expected_revision":"0", "dry_run":true,
        "commands":[{"op":"start"},{"op":"input","client":1,"axis":[-127,0]},
            {"op":"input","client":2,"axis":[0,127]},{"op":"step","ticks":3}]});
    for write in [false, true] {
        let mut client = Client::new(root.path(), write);
        let status = client.call("net_preset", read.clone(), true);
        assert_eq!(status["running"], false);
        assert_eq!(status["schema"]["oneOf"].as_array().unwrap().len(), 6);
        assert_eq!(
            client.call("net_preset", batch.clone(), false)["code"],
            "permission_denied"
        );
    }
    let mut c = Client::with_permissions(root.path(), false, true);
    let list = c.rpc("tools/list", json!({}));
    let net = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "net_preset")
        .unwrap();
    let schema = &net["inputSchema"]["properties"]["commands"];
    assert_eq!(schema["maxItems"], 16);
    let initial = c.call("net_preset", read.clone(), true);
    let properties = c.call("scene_properties", json!({}), true);
    let network = properties["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["key"] == "network_session")
        .unwrap();
    let registered = &network["schema"]["x-patina-preview"];
    assert_eq!(registered["tier"], "execute");
    assert_eq!(registered["commands"]["items"], initial["schema"]);
    for cmd in initial["schema"]["oneOf"].as_array().unwrap() {
        assert!(
            schema["items"]["properties"]["op"]["enum"]
                .as_array()
                .unwrap()
                .contains(&cmd["properties"]["op"]["const"])
        );
    }
    let docs = c.call("docs_search", json!({"query":"pair_status"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "net_preset")
    );
    let history = c.call("history_list", json!({}), true);
    let preview = c.call("net_preset", batch.clone(), true);
    assert_eq!(preview["dry_run"], true);
    assert_eq!(preview["tick"], 4);
    assert_eq!(preview["views"][0], json!([[-576, 0], [1536, 576]]));
    assert_eq!(preview["views"][1], preview["views"][0]);
    batch["dry_run"] = json!(false);
    let mut bad = batch.clone();
    bad["commands"][0]["unrecognized"] = json!(1);
    assert_eq!(
        c.call("net_preset", bad, false)["code"],
        "invalid_arguments"
    );
    for (command, code, field) in [
        (
            json!({"op":"input","client":0,"axis":[0,0]}),
            "invalid_pair_client",
            "client",
        ),
        (
            json!({"op":"input","client":1,"axis":[-128,0]}),
            "invalid_pair_axis",
            "axis",
        ),
        (
            json!({"op":"step","ticks":121}),
            "invalid_pair_ticks",
            "ticks",
        ),
    ] {
        let mut bad = batch.clone();
        bad["commands"][3] = command;
        let error = c.call("net_preset", bad, false);
        assert_eq!(error["code"], code);
        assert_eq!(error["path"], format!("commands[3].{field}"));
        for key in ["expected", "got", "hint"] {
            assert!(!error[key].as_str().unwrap().is_empty());
        }
    }
    assert_eq!(c.call("net_preset", read.clone(), true), initial);
    assert_eq!(c.call("history_list", json!({}), true), history);
    let live = c.call("net_preset", batch.clone(), true);
    assert_eq!(live["digest"], preview["digest"]);
    assert_eq!(live["tier"], "execute");
    assert_eq!(live["revision"], "1");
    assert_eq!(
        c.call("net_preset", batch, false)["code"],
        "pair_revision_conflict"
    );
    let history_after = c.call("history_list", json!({}), true);
    assert_eq!(history_after["revision"], history["revision"]);
    assert_eq!(history_after["undo_count"], history["undo_count"]);
    let action = history_after["actions"].as_array().unwrap().last().unwrap();
    assert_eq!(action["tier"], "execute");
    assert_eq!(live["audit"][0]["actor"], action["actor"]);
    assert_eq!(live["audit"][0]["ops"][3]["ticks"], 3);
    for (revision, op, running) in [
        ("1", "stop", false),
        ("2", "undo", true),
        ("3", "redo", false),
    ] {
        let result = c.call(
            "net_preset",
            json!({"op":"pair","expected_revision":revision,
            "commands":[{"op":op}]}),
            true,
        );
        assert_eq!(result["running"], running);
        let status = c.call("net_preset", read.clone(), true);
        assert_eq!(
            status["digest"],
            if running {
                &live["digest"]
            } else {
                &initial["digest"]
            }
            .clone()
        );
    }
    assert_eq!(fs::read(&scene).unwrap(), original);
}
