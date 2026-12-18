//! Studio Networking Preset Cards, live honesty/security warnings, and adverse-network
//! conformance runner bound directly to `scene.properties.network_session` via shared undoable
//! commands (parity with MCP `net_preset` and `Net::*()` Rust builders).
use crate::{StudioState, state::LogLevel};
use egui::{Color32, RichText, Ui};
use engine_net::{
    ConformanceReport, DedicatedServerReport, DeploymentPreflightReport,
    FallbackSessionCheckReport, HardeningReport, ListenServerReport, ModesReport, Net,
    NetPresetConfig, NetProfile, PRESET_CARDS, PlayX2Report, QuicBenchReport, ReplayEvidenceReport,
    ReplicationReport, SchemaManifest, WarningSeverity, WebTransportCheckReport,
    check_deployment_preflight, run_conformance_profile, run_dedicated_server_smoke,
    run_fallback_session_check, run_hardening_check, run_listen_server_check, run_modes_check,
    run_play_x2_session, run_quic_loopback_check, run_replay_evidence_check, run_replication_check,
    run_webtransport_loopback_check,
};
use engine_scene::net::pair::PairOp;
use serde_json::{Value, json};
use std::sync::mpsc::{Receiver, TryRecvError};

impl StudioState {
    /// Apply one atomic preview action to the same session lent to attached agents.
    pub fn apply_pair(&mut self, commands: &[PairOp]) -> bool {
        match self.play_pair.execute(
            commands,
            self.play_pair.revision(),
            false,
            engine_scene::actor::STUDIO,
            &self.registry,
            &self.prefabs,
        ) {
            Ok(_) => true,
            Err(error) => {
                self.log(LogLevel::Warn, error.to_string());
                self.last_error_banner = Some(error.to_string());
                false
            }
        }
    }
}

pub(super) fn draw_pair(ui: &mut Ui, studio: &mut StudioState) {
    let status = studio.play_pair.status();
    ui.label(
        "Local simulation with two windows. Uses built-in avatars and leaves the map unchanged.",
    );
    ui.horizontal_wrapped(|ui| {
        let (title, action) = if status.running {
            ("Stop both", PairOp::Stop)
        } else {
            ("Open two clients", PairOp::Start)
        };
        for (enabled, label, op) in [
            (true, title, action),
            (status.running, "Step one tick", PairOp::Step { ticks: 1 }),
            (status.can_undo, "Undo preview", PairOp::Undo),
            (status.can_redo, "Redo preview", PairOp::Redo),
        ] {
            if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                studio.apply_pair(&[op]);
            }
        }
    });
    if status.running {
        ui.label("Focus a client and hold WASD or the arrow keys to move. Esc closes both.");
        let [a, b] = status.views[0];
        ui.monospace(format!(
            "Tick {} · positions in 1/64 px · P1 {a:?} · P2 {b:?}",
            status.tick
        ));
    }
}

struct ConformanceSample {
    origin: u64,
    completed_unix_ms: Option<u64>,
    report: Result<ConformanceReport, String>,
}

// Stamp the result on the worker. The inspector may not poll again for many frames.
fn conformance_sample(
    origin: u64,
    check: impl FnOnce() -> Result<ConformanceReport, String>,
    clock: impl FnOnce() -> Option<u64>,
) -> NetCheckOutcome {
    let report = check();
    NetCheckOutcome::Conformance(ConformanceSample {
        origin,
        completed_unix_ms: clock(),
        report,
    })
}

/// What a check run on a background thread produced.
enum NetCheckOutcome {
    Conformance(ConformanceSample),
    Replication(Result<ReplicationReport, String>),
    Modes(ModesReport),
    Quic(Result<QuicBenchReport, String>),
    WebTransport(Result<WebTransportCheckReport, String>),
    Fallback(Result<FallbackSessionCheckReport, String>),
    Hardening(HardeningReport),
    Replay(ReplayEvidenceReport),
    PlayX2(Result<PlayX2Report, String>),
    Dedicated(Result<DedicatedServerReport, String>),
    Listen(Result<ListenServerReport, String>),
}

/// A check to run off the UI thread.
type CheckFn = Box<dyn FnOnce() -> NetCheckOutcome + Send>;

/// A check running on its own thread; Studio keeps drawing meanwhile.
struct RunningCheck {
    label: &'static str,
    rx: Receiver<NetCheckOutcome>,
}

#[derive(Default)]
pub(crate) struct Panel {
    running: Option<RunningCheck>,
    profile: Option<NetProfile>,
    last_report: Option<ConformanceSample>,
    last_replication: Option<Result<ReplicationReport, String>>,
    last_modes: Option<ModesReport>,
    last_quic: Option<Result<QuicBenchReport, String>>,
    last_webtransport: Option<Result<WebTransportCheckReport, String>>,
    last_fallback: Option<Result<FallbackSessionCheckReport, String>>,
    last_hardening: Option<HardeningReport>,
    last_preflight: Option<DeploymentPreflightReport>,
    last_replay: Option<ReplayEvidenceReport>,
    last_play_x2: Option<Result<PlayX2Report, String>>,
    last_schema: Option<SchemaManifest>,
    last_dedicated: Option<Result<DedicatedServerReport, String>>,
    last_listen: Option<Result<ListenServerReport, String>>,
}

impl Panel {
    // Studio gives a new history to each newly loaded map, even at the same path.
    fn conformance(&self, origin: u64) -> Option<&ConformanceSample> {
        self.last_report.as_ref().filter(|s| s.origin == origin)
    }

    pub(super) fn measured(&self, origin: u64) -> engine_debug::studio_stats::Network {
        use engine_debug::studio_stats::{Network, NetworkSource};
        let Some(ConformanceSample {
            report: Ok(r),
            completed_unix_ms: Some(time),
            ..
        }) = self.conformance(origin)
        else {
            return Network::default();
        };
        Network {
            source: NetworkSource::LocalCheck,
            sample_unix_ms: Some(*time),
            inputs_sent: Some(r.inputs_sent),
            inputs_received: Some(r.inputs_received),
            bytes_per_input_packet: Some(r.bytes_per_input_packet),
            median_rtt_ms: r
                .median_rtt_ms
                .and_then(|n| u32::try_from(n).ok())
                .map(f64::from),
        }
    }

    /// Run `check` on a background thread. The checks open sockets, handshake and wait, so on
    /// the UI thread they would freeze Studio for up to seconds.
    fn start_check(
        &mut self,
        label: &'static str,
        check: impl FnOnce() -> NetCheckOutcome + Send + 'static,
    ) -> Result<(), String> {
        if self.running.is_some() {
            return Err("a networking check is already running".into());
        }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name(format!("patina-net-check-{label}"))
            .spawn(move || {
                let _ = tx.send(check());
            })
            .map_err(|e| format!("could not start the {label} check: {e}"))?;
        self.running = Some(RunningCheck { label, rx });
        Ok(())
    }

    /// Take a finished check's result. Returns an error if its thread died without one.
    fn poll_check(&mut self) -> Result<(), String> {
        let Some(running) = &self.running else {
            return Ok(());
        };
        let outcome = match running.rx.try_recv() {
            Ok(outcome) => outcome,
            Err(TryRecvError::Empty) => return Ok(()),
            Err(TryRecvError::Disconnected) => {
                let label = running.label;
                self.running = None;
                return Err(format!("the {label} check stopped without a result"));
            }
        };
        self.running = None;
        match outcome {
            NetCheckOutcome::Conformance(sample) => self.last_report = Some(sample),
            NetCheckOutcome::Replication(r) => self.last_replication = Some(r),
            NetCheckOutcome::Modes(r) => self.last_modes = Some(r),
            NetCheckOutcome::Quic(r) => self.last_quic = Some(r),
            NetCheckOutcome::WebTransport(r) => self.last_webtransport = Some(r),
            NetCheckOutcome::Fallback(r) => self.last_fallback = Some(r),
            NetCheckOutcome::Hardening(r) => self.last_hardening = Some(r),
            NetCheckOutcome::Replay(r) => self.last_replay = Some(r),
            NetCheckOutcome::PlayX2(r) => self.last_play_x2 = Some(r),
            NetCheckOutcome::Dedicated(r) => self.last_dedicated = Some(r),
            NetCheckOutcome::Listen(r) => self.last_listen = Some(r),
        }
        Ok(())
    }

    /// Collect worker results even when the inspector is closed. The running
    /// check owns this repaint request, so switching to Stats doesn't strand it.
    pub(super) fn update(&mut self, ctx: &egui::Context, studio: &mut StudioState) {
        if let Err(e) = self.poll_check() {
            studio.last_error_banner = Some(e);
        }
        if self.running.is_some() {
            // Draw again soon so the result shows without waiting for input.
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }

    pub(crate) fn draw(&mut self, ui: &mut Ui, studio: &mut StudioState, current: &Value) {
        let active_cfg: Option<NetPresetConfig> = if current.is_null() {
            None
        } else {
            serde_json::from_value(current.clone()).ok()
        };

        ui.collapsing("Networking presets & conformance", |ui| {
            ui.label("Pick a game-type preset (applied through shared undoable scene history):");
            ui.horizontal_wrapped(|ui| {
                for card in PRESET_CARDS {
                    let selected = active_cfg
                        .as_ref()
                        .is_some_and(|cfg| cfg.mode == card.mode);
                    let resp = ui
                        .selectable_label(selected, card.title)
                        .on_hover_text(format!("{}\n\nNote: {}", card.summary, card.honesty_note));
                    if resp.clicked()
                        && let Some(cfg) = Net::from_slug(card.id)
                    {
                        studio.last_error_banner = studio
                            .set_scene_property(engine_scene::net::FIELD, Some(json!(cfg)))
                            .err()
                            .map(|e| e.to_string());
                    }
                }
            });

            if let Some(cfg) = &active_cfg {
                ui.separator();
                ui.label(format!(
                    "Mode: {:?} · Transport: {:?} · Hosting: {:?} · Players: {} · Tick: {} Hz · Snap: {} Hz",
                    cfg.mode,
                    cfg.transport,
                    cfg.hosting,
                    cfg.max_players,
                    cfg.sim_tick_hz,
                    cfg.snapshot_hz
                ));
                let warnings = cfg.warnings();
                if warnings.is_empty() {
                    ui.label(
                        RichText::new("No standing configuration warnings.")
                            .color(Color32::from_rgb(108, 224, 152)),
                    );
                } else {
                    for w in warnings {
                        let col = match w.severity {
                            WarningSeverity::Error => Color32::from_rgb(248, 113, 113),
                            WarningSeverity::Warning => Color32::from_rgb(251, 191, 36),
                            WarningSeverity::Info => Color32::from_rgb(147, 197, 253),
                        };
                        ui.label(
                            RichText::new(format!("[{}] {}", w.code, w.message)).color(col),
                        );
                        ui.small(format!("Fix: {}", w.fix_hint));
                    }
                }
            }

            ui.separator();
            let mut chosen = self.profile.unwrap_or(NetProfile::WifiJitter);
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_label("Adverse profile")
                    .selected_text(format!("{chosen:?}"))
                    .show_ui(ui, |ui| {
                        for p in [
                            NetProfile::InProcess,
                            NetProfile::Lan,
                            NetProfile::GoodBroadband,
                            NetProfile::WifiJitter,
                            NetProfile::BadMobile,
                            NetProfile::Satellite,
                            NetProfile::DegradedWebSocket,
                        ] {
                            ui.selectable_value(&mut chosen, p, format!("{p:?}"));
                        }
                    });
                self.profile = Some(chosen);
                let idle = self.running.is_none();
                let button = |ui: &mut Ui, text: &str| {
                    ui.add_enabled(idle, egui::Button::new(text)).clicked()
                };
                let mut start: Option<(&'static str, CheckFn)> = None;
                if button(ui, "Run conformance check") {
                    let origin = studio.undo.origin();
                    start = Some((
                        "conformance",
                        Box::new(move || {
                            conformance_sample(
                                origin,
                                || {
                                    run_conformance_profile(chosen, 0xC0DE_2026)
                                        .map_err(|e| e.to_string())
                                },
                                engine_debug::studio_stats::unix_ms,
                            )
                        }),
                    ));
                }
                if button(ui, "Run replication check") {
                    start = Some((
                        "replication",
                        Box::new(|| {
                            NetCheckOutcome::Replication(
                                run_replication_check().map_err(|e| e.to_string()),
                            )
                        }),
                    ));
                }
                if button(ui, "Run mode & shard check") {
                    start = Some(("modes", Box::new(|| NetCheckOutcome::Modes(run_modes_check()))));
                }
                if button(ui, "Run QUIC TLS 1.3 check") {
                    start = Some((
                        "quic",
                        Box::new(|| {
                            NetCheckOutcome::Quic(
                                run_quic_loopback_check().map_err(|e| e.to_string()),
                            )
                        }),
                    ));
                }
                if button(ui, "Run WebTransport check") {
                    start = Some((
                        "webtransport",
                        Box::new(|| {
                            NetCheckOutcome::WebTransport(
                                run_webtransport_loopback_check().map_err(|e| e.to_string()),
                            )
                        }),
                    ));
                }
                if button(ui, "Run fallback check") {
                    start = Some((
                        "fallback",
                        Box::new(|| {
                            NetCheckOutcome::Fallback(
                                run_fallback_session_check().map_err(|e| e.to_string()),
                            )
                        }),
                    ));
                }
                if button(ui, "Run fuzz & bot soak") {
                    start = Some((
                        "hardening",
                        Box::new(|| NetCheckOutcome::Hardening(run_hardening_check(0xCAFE_2026))),
                    ));
                }
                // Preflight and the schema manifest take microseconds; they run in place.
                if ui.button("Deployment preflight").clicked() {
                    let cfg = active_cfg.clone().unwrap_or_else(Net::coop);
                    self.last_preflight = Some(check_deployment_preflight(&cfg, None, None));
                }
                if button(ui, "Run replay & bisect check") {
                    start = Some((
                        "replay",
                        Box::new(|| NetCheckOutcome::Replay(run_replay_evidence_check())),
                    ));
                }
                if button(ui, "Run Play x2 QUIC smoke check") {
                    let cfg = active_cfg.clone().unwrap_or_else(Net::coop);
                    let name = studio.doc.name.clone();
                    start = Some((
                        "play-x2",
                        Box::new(move || {
                            NetCheckOutcome::PlayX2(
                                run_play_x2_session(&cfg, &name).map_err(|e| e.to_string()),
                            )
                        }),
                    ));
                }
                if ui.button("Schema manifest").clicked() {
                    self.last_schema =
                        Some(SchemaManifest::default_2d_for_game(&studio.doc.name, 0));
                }
                if button(ui, "Dedicated server metrics") {
                    let cfg = active_cfg.clone().unwrap_or_else(Net::coop).dedicated();
                    start = Some((
                        "dedicated",
                        Box::new(move || {
                            NetCheckOutcome::Dedicated(
                                run_dedicated_server_smoke(&cfg).map_err(|e| e.to_string()),
                            )
                        }),
                    ));
                }
                if button(ui, "Run listen server check") {
                    // The same in-memory check as MCP `net_preset` op `listen_check`.
                    let cfg = active_cfg.clone().unwrap_or_else(Net::coop).listen();
                    start = Some((
                        "listen",
                        Box::new(move || {
                            NetCheckOutcome::Listen(
                                run_listen_server_check(&cfg).map_err(|e| e.to_string()),
                            )
                        }),
                    ));
                }
                if let Some((label, check)) = start {
                    match self.start_check(label, check) {
                        Ok(()) => ui.ctx().request_repaint(),
                        Err(e) => studio.last_error_banner = Some(e),
                    }
                }
            });
            if let Some(running) = &self.running {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(format!("Running the {} check…", running.label));
                });
            }

            let report = self.conformance(studio.undo.origin()).map(|s| &s.report);
            if let Some(Err(e)) = report {
                ui.label(
                    RichText::new(format!("Conformance check error: {e}"))
                        .color(Color32::from_rgb(248, 113, 113)),
                );
            }
            if let Some(Ok(r)) = report {
                let col = if r.passed {
                    Color32::from_rgb(108, 224, 152)
                } else {
                    Color32::from_rgb(248, 113, 113)
                };
                ui.label(
                    RichText::new(format!(
                        "{:?}: {} · {} B/input · {} ns/pkt · rx {}/{} · RTT {:?} ms",
                        r.profile,
                        if r.passed { "PASS" } else { "FAIL" },
                        r.bytes_per_input_packet,
                        r.codec_ns_per_packet,
                        r.inputs_received,
                        r.inputs_sent,
                        r.median_rtt_ms
                    ))
                    .color(col),
                );
            }
            if let Some(Err(e)) = &self.last_replication {
                ui.label(
                    RichText::new(format!("Replication check error: {e}"))
                        .color(Color32::from_rgb(248, 113, 113)),
                );
            }
            if let Some(Ok(rep)) = &self.last_replication {
                let col = if rep.passed {
                    Color32::from_rgb(108, 224, 152)
                } else {
                    Color32::from_rgb(248, 113, 113)
                };
                ui.label(
                    RichText::new(format!(
                        "Replication: {} · full {} B -> delta {} B · {} ns/client · interest hidden off-wire: {} · anomalies: {}",
                        if rep.passed { "PASS" } else { "FAIL" },
                        rep.full_snapshot_bytes,
                        rep.delta_snapshot_bytes,
                        rep.snapshot_ns_per_client,
                        rep.interest_hidden_absent_from_wire,
                        rep.hostile_anomalies_recorded
                    ))
                    .color(col),
                );
            }
            if let Some(modes) = &self.last_modes {
                let col = if modes.passed {
                    Color32::from_rgb(108, 224, 152)
                } else {
                    Color32::from_rgb(248, 113, 113)
                };
                ui.label(
                    RichText::new(format!(
                        "Modes & Shards: {} · rollback {}f ({} ns) · lockstep {} turns · rewind clamp: {} · shard handoff/replay/shed: {}/{}/{}",
                        if modes.passed { "PASS" } else { "FAIL" },
                        modes.rollback_resim_frames,
                        modes.rollback_resim_ns,
                        modes.lockstep_turns_committed,
                        modes.rewind_abuse_clamped,
                        modes.shard_handoff_ok,
                        modes.shard_replay_rejected,
                        modes.shard_overload_shed
                    ))
                    .color(col),
                );
            }
            if let Some(quic) = &self.last_quic {
                match quic {
                    Ok(q) => {
                        let col = if q.passed {
                            Color32::from_rgb(108, 224, 152)
                        } else {
                            Color32::from_rgb(248, 113, 113)
                        };
                        ui.label(
                            RichText::new(format!(
                                "QUIC {}: {} · ALPN {} · hs {} ms · dg {}/{} ({} ns/pkt) · rel {} · wrong pin rejected: {}",
                                q.tls_version,
                                if q.passed { "PASS" } else { "FAIL" },
                                q.alpn,
                                q.handshake_ms,
                                q.datagrams_received,
                                q.datagrams_sent,
                                q.encrypted_datagram_ns_per_packet,
                                q.reliable_messages_received,
                                q.wrong_pin_rejected
                            ))
                            .color(col),
                        );
                    }
                    Err(e) => {
                        ui.label(
                            RichText::new(format!("QUIC check error: {e}"))
                                .color(Color32::from_rgb(248, 113, 113)),
                        );
                    }
                }
            }
            if let Some(fb) = &self.last_fallback {
                match fb {
                    Ok(f) => {
                        let col = if f.passed {
                            Color32::from_rgb(108, 224, 152)
                        } else {
                            Color32::from_rgb(248, 113, 113)
                        };
                        ui.label(
                            RichText::new(format!(
                                "UDP-dropped fallback: {} · fallback used {} ({}) · welcomed in {} ms as player {} controlling entity {} · {} snapshots · avatar x {} -> {} (1/64 px)",
                                if f.passed { "PASS" } else { "FAIL" },
                                f.used_fallback,
                                f.fallback_reason,
                                f.welcomed_after_ms,
                                f.player,
                                f.controlled_entity,
                                f.snapshots_received,
                                f.first_x_q64,
                                f.last_x_q64
                            ))
                            .color(col),
                        );
                    }
                    Err(e) => {
                        ui.label(
                            RichText::new(format!("Fallback check error: {e}"))
                                .color(Color32::from_rgb(248, 113, 113)),
                        );
                    }
                }
            }
            if let Some(wt) = &self.last_webtransport {
                match wt {
                    Ok(w) => {
                        let col = if w.passed {
                            Color32::from_rgb(108, 224, 152)
                        } else {
                            Color32::from_rgb(248, 113, 113)
                        };
                        ui.label(
                            RichText::new(format!(
                                "WebTransport: {} · ALPN {} · CONNECT {} in {} ms · datagram {} · stream {} · close reason {} · unknown path {} · other origin {} · WebSocket fallback other origin {} / allowed origin {} · native client on same port {}",
                                if w.passed { "PASS" } else { "FAIL" },
                                w.alpn,
                                w.connect_status,
                                w.session_open_ms,
                                w.datagram_round_trip,
                                w.reliable_round_trip,
                                w.server_close_reason.as_deref().unwrap_or("none"),
                                w.unknown_path_status,
                                w.refused_origin_status,
                                w.ws_refused_origin_status,
                                w.ws_allowed_origin_status,
                                w.native_client_on_same_port
                            ))
                            .color(col),
                        );
                    }
                    Err(e) => {
                        ui.label(
                            RichText::new(format!("WebTransport check error: {e}"))
                                .color(Color32::from_rgb(248, 113, 113)),
                        );
                    }
                }
            }
            if let Some(h) = &self.last_hardening {
                let col = if h.passed {
                    Color32::from_rgb(108, 224, 152)
                } else {
                    Color32::from_rgb(248, 113, 113)
                };
                ui.label(
                    RichText::new(format!(
                        "Hardening: {} · fuzz {}/{} ({} ns/case) · soak {} bots p95/p99 {}/{} us · {} B/bot/tick · honest {}/{} · rate-limited {}",
                        if h.passed { "PASS" } else { "FAIL" },
                        h.fuzz.rejected_cleanly,
                        h.fuzz.total_hostile_cases,
                        h.fuzz.ns_per_case,
                        h.bot_soak.bot_count,
                        h.bot_soak.server_tick_p95_us,
                        h.bot_soak.server_tick_p99_us,
                        h.bot_soak.avg_bytes_per_bot_per_tick,
                        h.bot_soak.honest_bots_converged,
                        h.bot_soak.bot_count.saturating_sub(1),
                        h.bot_soak.rate_limited_packets
                    ))
                    .color(col),
                );
            }
            if let Some(pf) = &self.last_preflight {
                let col = if pf.ready_for_public_deploy {
                    Color32::from_rgb(108, 224, 152)
                } else {
                    Color32::from_rgb(248, 113, 113)
                };
                ui.label(
                    RichText::new(format!(
                        "Deployment Preflight: {} · {} checks ({} blockers)",
                        if pf.ready_for_public_deploy {
                            "READY"
                        } else {
                            "BLOCKED"
                        },
                        pf.checks.len(),
                        pf.checks
                            .iter()
                            .filter(|c| c.severity == WarningSeverity::Error)
                            .count()
                    ))
                    .color(col),
                );
            }
            if let Some(sm) = &self.last_schema {
                ui.label(
                    RichText::new(format!(
                        "Schema Manifest: {} · hash 0x{:016x} · {} components",
                        sm.game_id,
                        sm.schema_hash,
                        sm.components.len()
                    ))
                    .color(Color32::from_rgb(147, 197, 253)),
                );
            }
            if let Some(rp) = &self.last_replay {
                let col = if rp.passed {
                    Color32::from_rgb(108, 224, 152)
                } else {
                    Color32::from_rgb(248, 113, 113)
                };
                ui.label(
                    RichText::new(format!(
                        "Replay Evidence: {} · {} ticks verified · tampered bisected to tick {:?} · bundle {} B · digest {}",
                        if rp.passed { "PASS" } else { "FAIL" },
                        rp.recorded_ticks,
                        rp.tampered_first_divergent_tick,
                        rp.bundle_json_bytes,
                        &rp.bundle_digest[..rp.bundle_digest.len().min(16)]
                    ))
                    .color(col),
                );
                ui.label(
                    RichText::new(match &rp.sim_error {
                        Some(e) => format!("Simulation journal ({}): FAIL · {e}", rp.sim_id),
                        None => format!(
                            "Simulation journal ({}): {} · {} ticks with joins, a world edit and a leave · tampered bisected to tick {:?} · bundle {} B · digest {}",
                            rp.sim_id,
                            if rp.sim_replay_verified { "verified" } else { "FAIL" },
                            rp.sim_recorded_ticks,
                            rp.sim_tampered_first_divergent_tick,
                            rp.sim_bundle_json_bytes,
                            &rp.sim_bundle_digest[..rp.sim_bundle_digest.len().min(16)]
                        ),
                    })
                    .color(col),
                );
            }
            if let Some(px2) = &self.last_play_x2 {
                match px2 {
                    Ok(r) => {
                        let col = if r.passed {
                            Color32::from_rgb(108, 224, 152)
                        } else {
                            Color32::from_rgb(248, 113, 113)
                        };
                        ui.label(
                            RichText::new(format!(
                                "Play x2: {} · {} · pin {} · C1/C2 x={}/{} q64 · secret isolated: {} · inspected {} B (mismatch refused: {})",
                                if r.passed { "PASS" } else { "FAIL" },
                                r.transport_used,
                                r.short_fingerprint,
                                r.client1_pos_x_q64,
                                r.client2_observed_hero1_x_q64,
                                r.client1_saw_owner_secret && r.client2_owner_secret_absent,
                                r.inspected_packet.wire_bytes,
                                r.mismatched_manifest_refused
                            ))
                            .color(col),
                        );
                    }
                    Err(e) => {
                        ui.label(
                            RichText::new(format!("Play x2 error: {e}"))
                                .color(Color32::from_rgb(248, 113, 113)),
                        );
                    }
                }
            }
            if let Some(ded) = &self.last_dedicated {
                match ded {
                    Ok(d) => {
                        let col = if d.passed {
                            Color32::from_rgb(108, 224, 152)
                        } else {
                            Color32::from_rgb(248, 113, 113)
                        };
                        ui.label(
                            RichText::new(format!(
                                "Dedicated Metrics: {} · {} · peers {}/{} · p50/p95/p99 {}/{}/{} us · replay ok: {} · Prometheus {} B",
                                if d.passed { "PASS" } else { "FAIL" },
                                d.metrics.transport_protocol,
                                d.metrics.active_peers,
                                d.metrics.max_peers,
                                d.metrics.tick_p50_us,
                                d.metrics.tick_p95_us,
                                d.metrics.tick_p99_us,
                                d.replay_verified,
                                d.prometheus_text.len()
                            ))
                            .color(col),
                        );
                    }
                    Err(e) => {
                        ui.label(
                            RichText::new(format!("Dedicated metrics error: {e}"))
                                .color(Color32::from_rgb(248, 113, 113)),
                        );
                    }
                }
            }
            if let Some(listen) = &self.last_listen {
                let (text, ok) = match listen {
                    Ok(r) => (
                        format!(
                            "Listen server: {} · {} players · host moved {:.0},{:.0} px · remote moved {:.0},{:.0} px · snapshots {}/{} · worlds match server: {}",
                            if r.passed { "PASS" } else { "FAIL" },
                            r.players,
                            r.host_moved_px[0],
                            r.host_moved_px[1],
                            r.remote_moved_px[0],
                            r.remote_moved_px[1],
                            r.host_snapshots,
                            r.remote_snapshots,
                            r.worlds_match_server
                        ),
                        r.passed,
                    ),
                    Err(e) => (format!("Listen server check error: {e}"), false),
                };
                let col = if ok {
                    Color32::from_rgb(108, 224, 152)
                } else {
                    Color32::from_rgb(248, 113, 113)
                };
                ui.label(RichText::new(text).color(col));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_debug::studio_stats::NetworkSource;

    const FINISHED: u64 = 1_800_000_000_000;

    fn delayed_conformance(origin: u64) -> Panel {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut panel = Panel {
            running: Some(RunningCheck {
                label: "conformance",
                rx,
            }),
            ..Panel::default()
        };
        let now = std::cell::Cell::new(FINISHED - 200);
        let outcome = conformance_sample(
            origin,
            || {
                now.set(FINISHED);
                Ok(ConformanceReport {
                    profile: NetProfile::InProcess,
                    handshake_ok: true,
                    auth_refusal_ok: true,
                    version_and_schema_reject_ok: true,
                    plaintext_refused_ok: true,
                    hostile_inputs_shed: 0,
                    duplicates_dropped: 0,
                    pre_active_dropped: 0,
                    rate_limited_dropped: 0,
                    resume_rotation_ok: true,
                    inputs_sent: 40,
                    inputs_received: 39,
                    median_rtt_ms: Some(8),
                    bytes_per_input_packet: 23,
                    codec_ns_per_packet: 20,
                    degraded_transport: false,
                    passed: true,
                })
            },
            || Some(now.get()),
        );
        assert!(tx.send(outcome).is_ok());
        now.set(FINISHED + 60_000);
        panel.poll_check().unwrap();
        panel
    }

    #[test]
    fn conformance_timestamp_survives_delayed_polling() {
        let origin = crate::state::studio_history(true).origin();
        let stats = delayed_conformance(origin).measured(origin);
        assert!(matches!(stats.source, NetworkSource::LocalCheck));
        assert_eq!(stats.sample_unix_ms, Some(FINISHED));
        assert_eq!(stats.inputs_sent, Some(40));
        assert_eq!(stats.inputs_received, Some(39));
        assert_eq!(stats.median_rtt_ms, Some(8.0));
        assert_eq!(stats.bytes_per_input_packet, Some(23));
    }

    #[test]
    fn conformance_belongs_to_the_launching_history() {
        let mut original = crate::state::studio_history(true);
        let origin = original.origin();
        let other = crate::state::studio_history(true).origin();
        let panel = delayed_conformance(origin);
        assert!(panel.conformance(other).is_none());
        let stale = panel.measured(other);
        assert!(matches!(stale.source, NetworkSource::None));
        assert_eq!(stale.sample_unix_ms, None);
        assert_eq!(stale.inputs_sent, None);

        // Returning to a parked map advances revision but preserves its origin.
        original.rebind_revision().unwrap();
        assert_eq!(
            panel.measured(original.origin()).sample_unix_ms,
            Some(FINISHED)
        );
    }

    /// A check runs on its own thread: frames keep drawing (with a spinner and no second
    /// check startable) until its result arrives, and a check that dies reports an error.
    #[test]
    fn net_panel_runs_checks_without_blocking_ui_frame() {
        let mut studio = StudioState::new_with_sample();
        let current = Value::Null;
        let ctx = egui::Context::default();
        let mut panel = Panel::default();
        panel
            .start_check("modes", || {
                std::thread::sleep(std::time::Duration::from_millis(400));
                NetCheckOutcome::Modes(run_modes_check())
            })
            .unwrap();
        assert!(panel.start_check("modes", || unreachable!()).is_err());

        let started = std::time::Instant::now();
        let mut output = ctx.run_ui(Default::default(), |ui| {
            panel.update(ui.ctx(), &mut studio);
            panel.draw(ui, &mut studio, &current);
        });
        output.textures_delta.clear();
        assert!(
            started.elapsed() < std::time::Duration::from_millis(200),
            "a frame waited for the check: {:?}",
            started.elapsed()
        );
        assert!(panel.running.is_some());
        assert!(panel.last_modes.is_none());

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while panel.last_modes.is_none() {
            assert!(
                std::time::Instant::now() < deadline,
                "the check never finished"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
            let mut output = ctx.run_ui(Default::default(), |ui| {
                panel.update(ui.ctx(), &mut studio);
                panel.draw(ui, &mut studio, &current);
            });
            output.textures_delta.clear();
        }
        assert!(panel.running.is_none());
        assert!(studio.last_error_banner.is_none());

        // An inactive inspector must still collect a finished result.
        panel
            .start_check("hidden", || NetCheckOutcome::Modes(run_modes_check()))
            .unwrap();
        panel.last_modes = None;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while panel.running.is_some() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(10));
            panel.update(&ctx, &mut studio);
        }
        assert!(panel.last_modes.is_some());

        // A check whose thread panics ends with an error instead of spinning forever.
        panel
            .start_check("broken", || panic!("check failed on purpose"))
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while panel.running.is_some() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(10));
            let mut output = ctx.run_ui(Default::default(), |ui| {
                panel.update(ui.ctx(), &mut studio);
                panel.draw(ui, &mut studio, &current);
            });
            output.textures_delta.clear();
        }
        assert!(
            studio
                .last_error_banner
                .as_deref()
                .is_some_and(|e| e.contains("broken")),
            "{:?}",
            studio.last_error_banner
        );
    }

    #[test]
    fn studio_net_panel_switches_presets_reports_warnings_and_undoes() {
        let mut studio = StudioState::new_with_sample();
        let fps_listen = Net::fps().players(16).listen();
        studio
            .set_scene_property(engine_scene::net::FIELD, Some(json!(fps_listen)))
            .unwrap();
        let stored: NetPresetConfig =
            serde_json::from_value(studio.doc.properties[engine_scene::net::FIELD].clone())
                .unwrap();
        assert!(
            stored
                .warnings()
                .iter()
                .any(|w| w.code == "fps_listen_host_untrusted")
        );

        // Render headless UI cleanly including preflight, schema manifest and the same
        // WebTransport check MCP runs.
        let webtransport = run_webtransport_loopback_check().unwrap();
        assert!(webtransport.passed, "{webtransport:?}");
        let fallback = run_fallback_session_check().unwrap();
        assert!(fallback.passed, "{fallback:?}");
        let mut panel = Panel {
            last_preflight: Some(check_deployment_preflight(&stored, None, None)),
            last_schema: Some(SchemaManifest::default_2d_for_game(&studio.doc.name, 0)),
            last_webtransport: Some(Ok(webtransport)),
            last_fallback: Some(Ok(fallback)),
            ..Panel::default()
        };
        let current = studio.doc.properties[engine_scene::net::FIELD].clone();
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(Default::default(), |ui| {
            panel.update(ui.ctx(), &mut studio);
            panel.draw(ui, &mut studio, &current);
        });
        output.textures_delta.clear();

        // Undo reverts scene property cleanly.
        studio.undo().unwrap();
        assert!(!studio.doc.properties.contains_key(engine_scene::net::FIELD));
    }
}
