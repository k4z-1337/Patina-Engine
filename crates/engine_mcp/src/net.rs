//! MCP networking preset discovery, shared undoable preset switching, and adverse-network
//! conformance reporting (parity with Studio's `net_panel` and Rust `Net::*()` builders).
use crate::{
    schema::{Access, Tool, named_values},
    session::{arguments, decimal, failure},
};
use engine_net::{
    Net, NetPresetConfig, NetProfile, PRESET_CARDS, SchemaManifest, check_deployment_preflight,
    run_conformance_profile, run_dedicated_server_smoke, run_fallback_session_check,
    run_hardening_check, run_modes_check, run_play_x2_session, run_quic_loopback_check,
    run_replay_evidence_check, run_replication_check, run_webtransport_loopback_check,
};
use engine_scene::{
    SceneDocument,
    net::pair::{MAX_PAIR_COMMANDS, PairOp, op_schema},
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    op: String,
    preset: Option<String>,
    expected_revision: Option<String>,
    #[serde(default)]
    dry_run: bool,
    profile: Option<NetProfile>,
    seed: Option<u64>,
    endpoint_url: Option<String>,
}

// Keep the preview's fields separate so a command sent to a check or a
// preset operation cannot be silently ignored, and vice versa.
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum PairRequest {
    PairStatus {},
    Pair {
        commands: Vec<PairOp>,
        expected_revision: String,
        #[serde(default)]
        dry_run: bool,
    },
}

pub enum Action {
    Respond(Value),
    PairStatus,
    Pair {
        commands: Vec<PairOp>,
        expected_revision: u64,
        dry_run: bool,
    },
    ApplyPreset {
        preset: String,
        expected_revision: String,
        dry_run: bool,
        config: NetPresetConfig,
    },
}

/// Ops that bind real local sockets and start runtime threads; they need the execute tier.
const LIVE_SOCKET_OPS: [&str; 5] = [
    "quic_check",
    "webtransport_check",
    "fallback_check",
    "play_x2",
    "dedicated_metrics",
];

pub fn prepare(
    doc: &SceneDocument,
    args: Value,
    writable: bool,
    executable: bool,
) -> Result<Action, Value> {
    if let Some(op @ ("pair_status" | "pair")) = args["op"].as_str() {
        if op == "pair" && !executable {
            let mut denied = failure(
                "permission_denied",
                "Two-player preview commands require execute permission, including dry runs.",
                "op",
                "Launch patina-mcp with --execute or read the preview with pair_status.",
            );
            denied["expected"] = json!("execute permission");
            denied["got"] = json!("execute disabled");
            return Err(denied);
        }
        let request = arguments(args).map_err(|mut error| {
            error["expected"] =
                json!("pair_status alone, or pair with commands and expected_revision");
            error["got"] = error["message"].clone();
            error["hint"] = json!("Call pair_status for the command schema and preview revision.");
            error
        })?;
        return match request {
            PairRequest::PairStatus {} => Ok(Action::PairStatus),
            PairRequest::Pair {
                commands,
                expected_revision,
                dry_run,
            } => {
                let expected_revision =
                    decimal(&expected_revision, "expected_revision").map_err(|mut error| {
                        error["expected"] = json!("a canonical unsigned decimal string");
                        error["got"] = json!(expected_revision);
                        error["hint"] = json!("Use the revision returned by pair_status.");
                        error
                    })?;
                Ok(Action::Pair {
                    commands,
                    expected_revision,
                    dry_run,
                })
            }
        };
    }
    let a: Request = arguments(args)?;
    if !executable && LIVE_SOCKET_OPS.contains(&a.op.as_str()) {
        return Err(failure(
            "permission_denied",
            format!(
                "Execute permission is required for the live loopback socket check `{}`",
                a.op
            ),
            "op",
            "Start patina-mcp with --execute, or use an in-process check such as conformance.",
        ));
    }
    match a.op.as_str() {
        "list" => {
            let current = doc
                .properties
                .get(engine_scene::net::FIELD)
                .and_then(|v| serde_json::from_value::<NetPresetConfig>(v.clone()).ok());
            let warnings = current
                .as_ref()
                .map(NetPresetConfig::warnings)
                .unwrap_or_default();
            let cards: Vec<Value> = PRESET_CARDS
                .iter()
                .map(|c| {
                    json!({
                        "id": c.id,
                        "title": c.title,
                        "mode": c.mode,
                        "summary": c.summary,
                        "honesty_note": c.honesty_note,
                        "defaults": Net::from_slug(c.id),
                    })
                })
                .collect();
            Ok(Action::Respond(json!({
                "presets": cards,
                "current": current,
                "warnings": warnings,
            })))
        }
        "set_preset" => {
            if !writable && !a.dry_run {
                return Err(failure(
                    "permission_denied",
                    "Write permission is required to apply a networking preset",
                    "op",
                    "Start patina-mcp with --write or pass dry_run:true.",
                ));
            }
            let slug = a.preset.ok_or_else(|| {
                failure(
                    "invalid_arguments",
                    "Missing preset slug",
                    "preset",
                    "Choose one of: single, coop, fps, rollback, rts, turn_based, mmo, custom.",
                )
            })?;
            let config = Net::from_slug(&slug).ok_or_else(|| {
                failure(
                    "unknown_preset",
                    format!("Unknown networking preset `{slug}`"),
                    "preset",
                    "Choose one of: single, coop, fps, rollback, rts, turn_based, mmo, custom.",
                )
            })?;
            let expected_revision = a.expected_revision.ok_or_else(|| {
                failure(
                    "invalid_arguments",
                    "Missing expected_revision",
                    "expected_revision",
                    "Pass the current scene revision string from session_info.",
                )
            })?;
            Ok(Action::ApplyPreset {
                preset: slug,
                expected_revision,
                dry_run: a.dry_run,
                config,
            })
        }
        "conformance" => {
            let profile = a.profile.unwrap_or(NetProfile::WifiJitter);
            let seed = a.seed.unwrap_or(0xC0DE_2026);
            match run_conformance_profile(profile, seed) {
                Ok(report) => Ok(Action::Respond(json!(report))),
                Err(err) => Err(failure(
                    "conformance_check_failed",
                    err.to_string(),
                    "op",
                    "The check builds its own messages, so this is an engine bug; report it with the profile and seed.",
                )),
            }
        }
        "replication_check" => match run_replication_check() {
            Ok(report) => Ok(Action::Respond(json!(report))),
            Err(err) => Err(failure(
                "replication_check_failed",
                err.to_string(),
                "op",
                "The check builds its own messages, so this is an engine bug; report it with this error.",
            )),
        },
        "modes_check" => {
            let report = run_modes_check();
            Ok(Action::Respond(json!(report)))
        }
        "quic_check" => match run_quic_loopback_check() {
            Ok(report) => Ok(Action::Respond(json!(report))),
            Err(err) => Err(failure(
                "quic_check_failed",
                err.to_string(),
                "op",
                "Verify local UDP loopback sockets are permitted on this host.",
            )),
        },
        "webtransport_check" => match run_webtransport_loopback_check() {
            Ok(report) => Ok(Action::Respond(json!(report))),
            Err(err) => Err(failure(
                "webtransport_check_failed",
                err.to_string(),
                "op",
                "Verify local UDP loopback sockets are permitted on this host.",
            )),
        },
        "fallback_check" => match run_fallback_session_check() {
            Ok(report) => Ok(Action::Respond(json!(report))),
            Err(err) => Err(failure(
                "fallback_check_failed",
                err.to_string(),
                "op",
                "Verify local UDP and TCP loopback sockets are permitted on this host.",
            )),
        },
        "hardening_check" => {
            let seed = a.seed.unwrap_or(0xCAFE_2026);
            let report = run_hardening_check(seed);
            Ok(Action::Respond(json!(report)))
        }
        "preflight" => {
            let cfg = doc
                .properties
                .get(engine_scene::net::FIELD)
                .and_then(|v| serde_json::from_value::<NetPresetConfig>(v.clone()).ok())
                .unwrap_or_else(Net::coop);
            let report = check_deployment_preflight(&cfg, a.endpoint_url.as_deref(), None);
            Ok(Action::Respond(json!(report)))
        }
        "replay_evidence_check" => {
            let report = run_replay_evidence_check();
            Ok(Action::Respond(json!(report)))
        }
        "play_x2" => {
            let cfg = doc
                .properties
                .get(engine_scene::net::FIELD)
                .and_then(|v| serde_json::from_value::<NetPresetConfig>(v.clone()).ok())
                .unwrap_or_else(Net::coop);
            match run_play_x2_session(&cfg, &doc.name) {
                Ok(report) => Ok(Action::Respond(json!(report))),
                Err(err) => Err(failure(
                    "play_x2_failed",
                    err.to_string(),
                    "op",
                    "Verify local UDP loopback sockets are permitted on this host.",
                )),
            }
        }
        "listen_check" => {
            let cfg = doc
                .properties
                .get(engine_scene::net::FIELD)
                .and_then(|v| serde_json::from_value::<NetPresetConfig>(v.clone()).ok())
                .unwrap_or_else(Net::coop)
                .listen();
            match engine_net::run_listen_server_check(&cfg) {
                Ok(report) => Ok(Action::Respond(json!(report))),
                Err(err) => Err(failure(
                    "listen_check_failed",
                    err.to_string(),
                    "op",
                    "Check the scene's network_session preset; the check runs in memory.",
                )),
            }
        }
        "schema_manifest" => {
            let manifest = SchemaManifest::default_2d_for_game(&doc.name, a.seed.unwrap_or(0));
            Ok(Action::Respond(json!(manifest)))
        }
        "dedicated_metrics" => {
            let cfg = doc
                .properties
                .get(engine_scene::net::FIELD)
                .and_then(|v| serde_json::from_value::<NetPresetConfig>(v.clone()).ok())
                .unwrap_or_else(Net::coop)
                .dedicated();
            match run_dedicated_server_smoke(&cfg) {
                Ok(report) => Ok(Action::Respond(json!(report))),
                Err(err) => Err(failure(
                    "dedicated_metrics_failed",
                    err.to_string(),
                    "op",
                    "Verify local UDP loopback sockets are permitted on this host.",
                )),
            }
        }
        other => Err(failure(
            "invalid_arguments",
            format!("Unknown net_preset op `{other}`"),
            "op",
            "Use an op listed by tools/list for net_preset. For the two-player preview, read pair_status first.",
        )),
    }
}

pub fn tool() -> Tool {
    // Keep tools/list compact. pair_status returns the full schema with field bounds.
    let command = op_schema();
    Tool {
        name: "net_preset",
        description: "Network presets, checks and two-player preview. Read pair_status for command schemas.",
        access: Access::ReadWriteExecute,
        input: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["op"],
            "properties": {
                "op": { "enum": ["list", "set_preset", "pair_status", "pair", "conformance", "replication_check", "modes_check", "quic_check", "webtransport_check", "fallback_check", "hardening_check", "preflight", "replay_evidence_check", "play_x2", "listen_check", "schema_manifest", "dedicated_metrics"] },
                "commands": {
                    "type": "array", "minItems": 1, "maxItems": MAX_PAIR_COMMANDS,
                    "items": {"type":"object","required":["op"],"properties":{"op":{"enum":named_values(&command)}}}
                },
                "preset": { "enum": ["single", "coop", "fps", "rollback", "rts", "turn_based", "mmo", "custom"] },
                "expected_revision": { "type": "string" },
                "dry_run": { "type": "boolean" },
                "profile": { "enum": ["in_process", "lan", "good_broadband", "wifi_jitter", "bad_mobile", "satellite", "degraded_web_socket"] },
                "seed": { "type": "integer", "minimum": 0 },
                "endpoint_url": { "type": "string" }
            }
        }),
    }
}
