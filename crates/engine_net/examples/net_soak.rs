//! Real-socket soak client for `patina-net-server`.
//!
//! Runs QUIC bots (and optionally WebSocket fallback bots) against a running server for a fixed
//! time. Each bot joins through the session handshake, sends a movement input every 60 Hz tick,
//! and reads state. A bot whose connection drops reconnects with its resume secret, so the
//! server should hand back the same player. Every `--report-every-secs` it prints one JSON line
//! for the interval, labelled with the network profile named in `--profile-file` (the netem
//! driver `tools/net_verify/netem_soak.sh` writes it), and at the end a JSON summary per profile.
//!
//! ```text
//! net_soak --ready-file ready.json --bots 12 --ws-bots 4 --duration-secs 7200 \
//!     [--server-addr 10.99.0.1:4433] [--ws-url ws://10.99.0.1:4434/] \
//!     [--metrics-addr 10.99.0.1:9100] [--profile-file profile.txt] [--join-events] [--transport-events]
//! ```
//!
//! `--join-events` adds a `soak_welcome` and a `soak_first_state` JSON line per join.
//! Times are milliseconds since the bots started. Bot numbers start at 1. A welcome's
//! `resumed` marks a resume attempt, so compare player IDs to check identity.
//!
//! With `test-hooks`, `--transport-events` reports `soak_transport` once per welcomed QUIC
//! connection when Quinn has sent and received DATAGRAM frames. It also enriches any join
//! lines with the transport, monotonic time since the connect attempt, negotiated group
//! and connection frame counts. Group and counts are null when unavailable, including on WS.
//! Times are sampled on the bot poll, so they include scheduling and session setup.
//!
//! `net_soak --verify-replay replay.json` replays a journal `patina-net-server --export-replay`
//! wrote and prints the verification as JSON, exiting non-zero if it does not verify.
//!
//! `--ready-file` is the server's first stdout line (`patina_dedicated_ready`). `--server-addr`
//! replaces the address in its invite, for a server bound to `0.0.0.0` inside a namespace.
//!
//! "Delay" below is each state's arrival time minus its server tick time, relative to the
//! smallest seen for that bot over the run: the one-way delay a state picked up beyond the
//! quietest moment, which is what netem's delay, jitter, loss recovery and queueing add.
#![forbid(unsafe_code)]

use engine_net::{
    MAX_DATAGRAM_BYTES, MoveInput2d, NetReplayJournal, PinnedInviteCode, QuicClientAdapter,
    QuicClientConfig, SessionClient, SessionEvent, SessionTarget, TransportAdapter, WsConfig,
    WsFallbackAdapter, verify_and_bisect_replay,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_micros(16_667);
/// Server ticks per second, for turning a state's tick into a time.
const TICK_HZ: u64 = 60;
/// Wait before a dropped bot reconnects.
const RECONNECT_AFTER_MS: u64 = 1_000;

struct Args {
    join_events: bool,
    transport_events: bool,
    ready_file: String,
    server_addr: Option<String>,
    ws_url: Option<String>,
    metrics_addr: Option<String>,
    profile_file: Option<String>,
    bots: u32,
    ws_bots: u32,
    duration_secs: u64,
    report_every_secs: u64,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        join_events: false,
        transport_events: false,
        ready_file: String::new(),
        server_addr: None,
        ws_url: None,
        metrics_addr: None,
        profile_file: None,
        bots: 8,
        ws_bots: 0,
        duration_secs: 60,
        report_every_secs: 60,
    };
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == "--join-events" {
            args.join_events = true;
            i += 1;
            continue;
        }
        if raw[i] == "--transport-events" {
            if !cfg!(feature = "test-hooks") {
                return Err("--transport-events requires the test-hooks feature".into());
            }
            args.transport_events = true;
            i += 1;
            continue;
        }
        let value = raw
            .get(i + 1)
            .cloned()
            .ok_or_else(|| format!("missing value after {}", raw[i]))?;
        let number = |v: &str| v.parse::<u64>().map_err(|e| format!("{}: {e}", raw[i]));
        match raw[i].as_str() {
            "--ready-file" => args.ready_file = value,
            "--server-addr" => args.server_addr = Some(value),
            "--ws-url" => args.ws_url = Some(value),
            "--metrics-addr" => args.metrics_addr = Some(value),
            "--profile-file" => args.profile_file = Some(value),
            "--bots" => args.bots = u32::try_from(number(&value)?).map_err(|e| e.to_string())?,
            "--ws-bots" => {
                args.ws_bots = u32::try_from(number(&value)?).map_err(|e| e.to_string())?;
            }
            "--duration-secs" => args.duration_secs = number(&value)?,
            "--report-every-secs" => args.report_every_secs = number(&value)?.max(1),
            other => return Err(format!("unknown argument `{other}`")),
        }
        i += 2;
    }
    if args.ready_file.is_empty() {
        return Err("--ready-file is required".into());
    }
    if args.ws_bots > 0 && args.ws_url.is_none() {
        return Err("--ws-bots needs --ws-url".into());
    }
    Ok(args)
}

/// Counts for one interval or one profile.
#[derive(Default, Clone)]
struct Tally {
    inputs_sent: u64,
    input_send_errors: u64,
    states: u64,
    /// Relative delays of states, in ms.
    delays_ms: Vec<u64>,
    /// Gaps between consecutive states of one bot, in ms.
    gaps_ms: Vec<u64>,
    welcomes: u64,
    resumed_same_player: u64,
    resumed_new_player: u64,
    rejects: u64,
    disconnects: BTreeMap<String, u64>,
    /// Milliseconds from starting a (re)connect to the `Welcome`.
    welcome_ms: Vec<u64>,
    /// Bot-seconds spent not welcomed.
    offline_bot_ms: u64,
}

impl Tally {
    fn merge(&mut self, other: &Tally) {
        self.inputs_sent += other.inputs_sent;
        self.input_send_errors += other.input_send_errors;
        self.states += other.states;
        self.delays_ms.extend_from_slice(&other.delays_ms);
        self.gaps_ms.extend_from_slice(&other.gaps_ms);
        self.welcomes += other.welcomes;
        self.resumed_same_player += other.resumed_same_player;
        self.resumed_new_player += other.resumed_new_player;
        self.rejects += other.rejects;
        for (reason, n) in &other.disconnects {
            *self.disconnects.entry(reason.clone()).or_default() += n;
        }
        self.welcome_ms.extend_from_slice(&other.welcome_ms);
        self.offline_bot_ms += other.offline_bot_ms;
    }

    fn to_json(&self) -> Value {
        json!({
            "inputs_sent": self.inputs_sent,
            "input_send_errors": self.input_send_errors,
            "states": self.states,
            "delay_ms": percentiles(&self.delays_ms),
            "state_gap_ms": percentiles(&self.gaps_ms),
            "welcomes": self.welcomes,
            "resumed_same_player": self.resumed_same_player,
            "resumed_new_player": self.resumed_new_player,
            "rejects": self.rejects,
            "disconnects": self.disconnects,
            "welcome_ms": percentiles(&self.welcome_ms),
            "offline_bot_secs": self.offline_bot_ms / 1_000,
        })
    }
}

/// One [`Tally`] for the QUIC bots (index 0) and one for the WebSocket bots (index 1).
#[derive(Default, Clone)]
struct ByTransport([Tally; 2]);

impl ByTransport {
    fn merge(&mut self, other: &ByTransport) {
        self.0[0].merge(&other.0[0]);
        self.0[1].merge(&other.0[1]);
    }

    fn to_json(&self) -> Value {
        json!({ "quic": self.0[0].to_json(), "ws": self.0[1].to_json() })
    }
}

/// Counts from one in-memory collection fit u64 on all supported targets.
fn count(n: usize) -> u64 {
    u64::try_from(n).expect("collection length fits u64")
}

fn percentiles(samples: &[u64]) -> Value {
    if samples.is_empty() {
        return json!({ "samples": 0 });
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let at = |q: usize| {
        let last = sorted.len() - 1;
        sorted[(last / 1000) * q + (last % 1000) * q / 1000]
    };
    json!({
        "samples": count(sorted.len()),
        "p50": at(500),
        "p95": at(950),
        "p99": at(990),
        "p999": at(999),
        "max": sorted[sorted.len() - 1],
    })
}

enum Transport {
    Quic(QuicClientAdapter),
    Ws(WsFallbackAdapter),
}

/// Negotiated group and cumulative QUIC DATAGRAM frames sent and received.
type QuicStats = (String, u64, u64);

impl Transport {
    fn adapter(&mut self) -> &mut dyn TransportAdapter {
        match self {
            Self::Quic(a) => a,
            Self::Ws(a) => a,
        }
    }

    fn quic_stats(&self) -> Option<QuicStats> {
        #[cfg(feature = "test-hooks")]
        if let Self::Quic(client) = self {
            return client.soak_stats();
        }
        None
    }
}

struct Bot {
    id: u32,
    ws: bool,
    nonce_seed: u8,
    link: Option<(Transport, SessionClient)>,
    started_connect_ms: u64,
    transport_reported: bool,
    reconnect_at_ms: Option<u64>,
    welcomed: bool,
    player: Option<u64>,
    resume_secret: Option<[u8; 16]>,
    tick: u64,
    last_state_ms: Option<u64>,
    min_offset_ms: Option<i64>,
}

struct Ctx {
    join_events: bool,
    transport_events: bool,
    target: SessionTarget,
    invite: PinnedInviteCode,
    ws_url: Option<String>,
}

impl Bot {
    fn new(id: u32, ws: bool) -> Self {
        Self {
            id,
            ws,
            nonce_seed: u8::try_from((id - 1) % 251).expect("remainder fits u8") + 1,
            link: None,
            started_connect_ms: 0,
            transport_reported: false,
            reconnect_at_ms: Some(0),
            welcomed: false,
            player: None,
            resume_secret: None,
            tick: 0,
            last_state_ms: None,
            min_offset_ms: None,
        }
    }

    /// Called before applying the event, while we still know how this bot connected.
    fn join_event(&self, event: &SessionEvent, now_ms: u64) -> Option<Value> {
        match event {
            SessionEvent::Welcomed { player, .. } => Some(json!({
                "event": "soak_welcome", "bot": self.id, "player": player.0,
                "now_ms": now_ms, "resumed": self.resume_secret.is_some(),
            })),
            SessionEvent::State { tick, .. } if self.welcomed && self.last_state_ms.is_none() => {
                Some(json!({
                    "event": "soak_first_state", "bot": self.id, "player": self.player?,
                    "now_ms": now_ms, "tick": tick,
                }))
            }
            _ => None,
        }
    }

    fn add_transport(&self, line: &mut Value, now_ms: u64, stats: Option<&QuicStats>) {
        line["transport"] = json!(if self.ws { "ws" } else { "quic" });
        line["connect_started_ms"] = json!(self.started_connect_ms);
        line["since_connect_ms"] = json!(now_ms.saturating_sub(self.started_connect_ms));
        line["negotiated_group"] = json!(stats.map(|s| &s.0));
        line["datagrams_sent"] = json!(stats.map(|s| s.1));
        line["datagrams_received"] = json!(stats.map(|s| s.2));
    }

    fn transport_event(&mut self, now_ms: u64, stats: &QuicStats) -> Option<Value> {
        if !self.welcomed || self.transport_reported || stats.1 == 0 || stats.2 == 0 {
            return None;
        }
        let mut line = json!({
            "event": "soak_transport", "bot": self.id, "player": self.player?, "now_ms": now_ms,
        });
        self.add_transport(&mut line, now_ms, Some(stats));
        self.transport_reported = true;
        Some(line)
    }

    fn connect(&mut self, ctx: &Ctx, now_ms: u64, tally: &mut Tally) {
        self.started_connect_ms = now_ms;
        self.welcomed = false;
        self.last_state_ms = None;
        let transport = if self.ws {
            Transport::Ws(WsFallbackAdapter::connect(
                engine_net::PeerId(1),
                WsConfig {
                    url: ctx.ws_url.clone().unwrap_or_default(),
                    auto_reconnect: false,
                    ..WsConfig::default()
                },
            ))
        } else {
            match QuicClientAdapter::connect_nonblocking(QuicClientConfig {
                server_addr: ctx.invite.addr.clone(),
                server_name: ctx.invite.server_name.clone(),
                pinned_cert_sha256: ctx.invite.cert_pin,
                max_datagram_bytes: MAX_DATAGRAM_BYTES,
            }) {
                Ok(adapter) => Transport::Quic(adapter),
                Err(e) => {
                    *tally
                        .disconnects
                        .entry(format!("connect: {e}"))
                        .or_default() += 1;
                    self.reconnect_at_ms = Some(now_ms + RECONNECT_AFTER_MS);
                    return;
                }
            }
        };
        let nonce = [self.nonce_seed; 16];
        let session = match self.resume_secret {
            Some(secret) => SessionClient::resuming(ctx.target, secret, nonce),
            None => SessionClient::new(ctx.target, b"soak".to_vec(), nonce),
        };
        self.link = Some((transport, session));
        self.reconnect_at_ms = None;
    }

    fn drop_link(&mut self, now_ms: u64) {
        self.link = None;
        self.welcomed = false;
        self.transport_reported = false;
        self.reconnect_at_ms = Some(now_ms + RECONNECT_AFTER_MS);
    }

    fn step(&mut self, ctx: &Ctx, now_ms: u64, tally: &mut Tally, events: &mut Vec<SessionEvent>) {
        if self.link.is_none() {
            if self.reconnect_at_ms.is_some_and(|at| now_ms >= at) {
                self.connect(ctx, now_ms, tally);
            }
            return;
        }
        let Some((transport, session)) = self.link.as_mut() else {
            return;
        };
        if self.welcomed {
            self.tick += 1;
            let input = MoveInput2d {
                tick: self.tick,
                // Walk back and forth so the avatar keeps moving without leaving the world.
                axis_x: if (self.tick / 240).is_multiple_of(2) {
                    127
                } else {
                    -127
                },
                axis_y: 0,
                actions: 0,
            };
            match input
                .encode()
                .and_then(|bytes| session.send_input(transport.adapter(), self.tick, bytes))
            {
                Ok(()) => tally.inputs_sent += 1,
                Err(_) => tally.input_send_errors += 1,
            }
        }
        session.poll(transport.adapter(), now_ms, events);
        let new_secret = session.session().resume_secret;
        let stats =
            if ctx.transport_events && (!self.transport_reported || self.last_state_ms.is_none()) {
                transport.quic_stats()
            } else {
                None
            };
        let mut lost = None;
        for event in events.drain(..) {
            if ctx.join_events
                && let Some(mut line) = self.join_event(&event, now_ms)
            {
                if ctx.transport_events {
                    self.add_transport(&mut line, now_ms, stats.as_ref());
                }
                println!("{line}");
            }
            match event {
                SessionEvent::Welcomed { player, .. } => {
                    self.welcomed = true;
                    self.last_state_ms = None;
                    tally.welcomes += 1;
                    tally
                        .welcome_ms
                        .push(now_ms.saturating_sub(self.started_connect_ms));
                    if self.resume_secret.is_some() {
                        if self.player == Some(player.0) {
                            tally.resumed_same_player += 1;
                        } else {
                            tally.resumed_new_player += 1;
                        }
                    }
                    self.player = Some(player.0);
                    self.resume_secret = new_secret;
                    self.min_offset_ms = None;
                }
                SessionEvent::State { tick, .. } => {
                    tally.states += 1;
                    if let Some(last) = self.last_state_ms {
                        tally.gaps_ms.push(now_ms.saturating_sub(last));
                    }
                    self.last_state_ms = Some(now_ms);
                    // Times here stay far below i64::MAX ms (millions of years).
                    let tick_ms =
                        i64::try_from(tick.saturating_mul(1_000) / TICK_HZ).unwrap_or(i64::MAX);
                    let arrival = i64::try_from(now_ms).unwrap_or(i64::MAX);
                    let offset = arrival.saturating_sub(tick_ms);
                    let min = *self.min_offset_ms.get_or_insert(offset);
                    let min = min.min(offset);
                    self.min_offset_ms = Some(min);
                    tally
                        .delays_ms
                        .push(u64::try_from(offset - min).unwrap_or(0));
                }
                SessionEvent::Rejected { code, detail } => {
                    tally.rejects += 1;
                    // A refused resume falls back to a fresh join next time.
                    self.resume_secret = None;
                    lost = Some(format!("rejected {code:?}: {detail}"));
                }
                SessionEvent::Disconnected { reason } => lost = Some(reason),
            }
        }
        if let Some(stats) = stats
            && let Some(line) = self.transport_event(now_ms, &stats)
        {
            println!("{line}");
        }
        if let Some(reason) = lost {
            let kind = short_reason(&reason);
            if !tally.disconnects.contains_key(&kind) {
                eprintln!(
                    "t={now_ms}ms bot {} ({}): {reason}",
                    self.nonce_seed,
                    if self.ws { "ws" } else { "quic" }
                );
            }
            *tally.disconnects.entry(kind).or_default() += 1;
            self.drop_link(now_ms);
        }
    }
}

/// Collapse a disconnect reason to its kind, so the tally stays small.
fn short_reason(reason: &str) -> String {
    let cut = reason.find(['(', ':']).unwrap_or(reason.len()).min(60);
    reason[..cut].trim().to_owned()
}

fn read_profile(path: Option<&str>) -> String {
    path.and_then(|p| std::fs::read_to_string(p).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unlabelled".into())
}

fn scrape_metrics(addr: &str) -> Value {
    let attempt = || -> std::io::Result<String> {
        let socket: std::net::SocketAddr = addr
            .parse()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        let mut stream = std::net::TcpStream::connect_timeout(&socket, Duration::from_secs(1))?;
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        stream
            .write_all(b"GET /metrics.json HTTP/1.1\r\nHost: soak\r\nConnection: close\r\n\r\n")?;
        let mut body = String::new();
        stream.read_to_string(&mut body)?;
        Ok(body)
    };
    match attempt() {
        Ok(response) => response
            .split_once("\r\n\r\n")
            .and_then(|(_, body)| serde_json::from_str::<Value>(body).ok())
            .map_or_else(
                || json!({ "error": "unparseable /metrics.json" }),
                |mut v| {
                    // The per-peer rows are long and the totals say enough.
                    if let Some(obj) = v.as_object_mut() {
                        obj.remove("per_peer");
                    }
                    v
                },
            ),
        Err(e) => json!({ "error": e.to_string() }),
    }
}

/// The newest server metrics, scraped every few seconds on a thread of its own: a scrape over a
/// shaped or dead link can take seconds, and must not stall the bots' tick loop.
type LatestMetrics = std::sync::Arc<std::sync::Mutex<Value>>;

fn spawn_scraper(addr: String, started: Instant) -> LatestMetrics {
    let latest: LatestMetrics = std::sync::Arc::new(std::sync::Mutex::new(Value::Null));
    let slot = std::sync::Arc::clone(&latest);
    std::thread::spawn(move || {
        loop {
            let mut value = scrape_metrics(&addr);
            if let Some(obj) = value.as_object_mut() {
                obj.insert("scraped_at_secs".into(), json!(started.elapsed().as_secs()));
            }
            *slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = value;
            std::thread::sleep(Duration::from_secs(5));
        }
    });
    latest
}

fn latest(metrics: Option<&LatestMetrics>) -> Value {
    metrics.map_or(Value::Null, |m| {
        m.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    })
}

fn session_target(ready: &Value) -> Result<SessionTarget, String> {
    let session = &ready["session"];
    let hash = |key: &str| {
        session[key]
            .as_str()
            .and_then(|s| u64::from_str_radix(s, 16).ok())
            .ok_or_else(|| format!("ready JSON lacks session.{key}"))
    };
    Ok(SessionTarget {
        schema_hash: hash("schema_hash")?,
        content_hash: hash("content_hash")?,
        mode_id: session["mode_id"]
            .as_u64()
            .and_then(|m| u8::try_from(m).ok())
            .ok_or("ready JSON lacks session.mode_id")?,
    })
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let ready_text = std::fs::read_to_string(&args.ready_file)
        .map_err(|e| format!("reading {}: {e}", args.ready_file))?;
    let ready: Value = serde_json::from_str(ready_text.lines().next().unwrap_or_default())
        .map_err(|e| format!("parsing the ready line: {e}"))?;
    let mut invite = PinnedInviteCode::parse_uri(ready["invite_uri"].as_str().unwrap_or_default())
        .map_err(|e| format!("parsing invite_uri: {e}"))?;
    if let Some(addr) = &args.server_addr {
        invite.addr.clone_from(addr);
    }
    let ctx = Ctx {
        join_events: args.join_events,
        transport_events: args.transport_events,
        target: session_target(&ready)?,
        invite,
        ws_url: args.ws_url.clone(),
    };

    let total = args
        .bots
        .checked_add(args.ws_bots)
        .ok_or("combined bot count exceeds u32")?;
    let mut bots: Vec<Bot> = (1..=total).map(|id| Bot::new(id, id > args.bots)).collect();

    let started = Instant::now();
    let metrics = args
        .metrics_addr
        .clone()
        .map(|addr| spawn_scraper(addr, started));
    let clock = || u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let end_ms = args.duration_secs.saturating_mul(1_000);
    let report_ms = args.report_every_secs.saturating_mul(1_000);
    let mut next_report = report_ms;
    let mut interval = ByTransport::default();
    let mut per_profile: BTreeMap<String, ByTransport> = BTreeMap::new();
    let mut profile = read_profile(args.profile_file.as_deref());
    let mut events = Vec::new();
    let mut next_tick = started;
    let mut last_profile_check = 0u64;
    let mut late_ticks = 0u64;
    let mut last_ms = 0u64;

    loop {
        let now_ms = clock();
        if now_ms >= end_ms {
            break;
        }
        // Profile changes are noticed within a second; the interval is relabelled from then.
        if now_ms.saturating_sub(last_profile_check) >= 1_000 {
            last_profile_check = now_ms;
            let current = read_profile(args.profile_file.as_deref());
            if current != profile {
                per_profile
                    .entry(profile.clone())
                    .or_default()
                    .merge(&interval);
                print_interval(
                    &profile,
                    now_ms,
                    &interval,
                    &bots,
                    metrics.as_ref(),
                    late_ticks,
                );
                interval = ByTransport::default();
                late_ticks = 0;
                profile = current;
                next_report = now_ms + report_ms;
            }
        }
        let elapsed = now_ms.saturating_sub(last_ms);
        last_ms = now_ms;
        for bot in &mut bots {
            let tally = &mut interval.0[usize::from(bot.ws)];
            if !bot.welcomed {
                tally.offline_bot_ms += elapsed;
            }
            bot.step(&ctx, now_ms, tally, &mut events);
        }
        if now_ms >= next_report {
            per_profile
                .entry(profile.clone())
                .or_default()
                .merge(&interval);
            print_interval(
                &profile,
                now_ms,
                &interval,
                &bots,
                metrics.as_ref(),
                late_ticks,
            );
            interval = ByTransport::default();
            late_ticks = 0;
            next_report += report_ms;
        }
        next_tick += TICK;
        let now = Instant::now();
        if next_tick > now {
            std::thread::sleep(next_tick - now);
        } else {
            late_ticks += 1;
            if now - next_tick > TICK * 10 {
                // Far behind (the machine stalled): skip ahead rather than burst.
                next_tick = now;
            }
        }
    }
    per_profile
        .entry(profile.clone())
        .or_default()
        .merge(&interval);
    print_interval(
        &profile,
        clock(),
        &interval,
        &bots,
        metrics.as_ref(),
        late_ticks,
    );

    let mut overall = ByTransport::default();
    for tally in per_profile.values() {
        overall.merge(tally);
    }
    let summary = json!({
        "event": "soak_summary",
        "duration_secs": args.duration_secs,
        "quic_bots": args.bots,
        "ws_bots": args.ws_bots,
        "bots_welcomed_at_end": count(bots.iter().filter(|b| b.welcomed).count()),
        "per_profile": per_profile.iter().map(|(k, v)| (k.clone(), v.to_json())).collect::<BTreeMap<_, _>>(),
        "overall": overall.to_json(),
        // A fresh scrape: the run is over, so waiting for it stalls nothing.
        "server": args.metrics_addr.as_deref().map(scrape_metrics),
    });
    println!("{summary}");
    Ok(())
}

fn print_interval(
    profile: &str,
    now_ms: u64,
    tally: &ByTransport,
    bots: &[Bot],
    metrics: Option<&LatestMetrics>,
    late_ticks: u64,
) {
    let line = json!({
        "event": "soak_interval",
        "t_secs": now_ms / 1_000,
        "profile": profile,
        "bots_welcomed": count(bots.iter().filter(|b| b.welcomed).count()),
        "client_late_ticks": late_ticks,
        "tally": tally.to_json(),
        "server": latest(metrics),
    });
    println!("{line}");
    let _ = std::io::stdout().flush();
}

/// Replay an exported journal of the built-in simulation and report whether it verified.
fn verify_replay(path: &str) -> Result<bool, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    let journal = NetReplayJournal::from_json_str(&text).map_err(|e| e.to_string())?;
    let result = verify_and_bisect_replay(&journal);
    println!(
        "{}",
        json!({
            "event": "replay_verification",
            "format_version": journal.format_version,
            "sim_id": journal.sim_id,
            "frames": count(journal.frames.len()),
            "journal_bytes": count(text.len()),
            "result": result,
        })
    );
    Ok(result.verified)
}

#[test]
fn join_trace_distinguishes_bots_and_omits_secrets_and_state_payloads() {
    let mut bot = Bot::new(252, false);
    let player = u64::MAX;
    let welcome = SessionEvent::Welcomed {
        player: engine_net::PlayerId(player),
        controlled_entity: None,
        replication_epoch: 2,
    };
    let state = SessionEvent::State {
        tick: 99,
        payload: vec![42],
    };
    assert_eq!(bot.join_event(&welcome, 5).unwrap()["resumed"], false);
    assert!(bot.join_event(&state, 6).is_none());
    bot.resume_secret = Some([13; 16]);
    assert_eq!(
        bot.join_event(&welcome, 20),
        Some(json!({
            "event": "soak_welcome", "bot": 252, "player": player, "now_ms": 20, "resumed": true
        }))
    );
    bot.welcomed = true;
    bot.player = Some(player);
    assert_eq!(
        bot.join_event(&state, 21),
        Some(json!({
            "event": "soak_first_state", "bot": 252, "player": player, "now_ms": 21, "tick": 99
        }))
    );
    bot.last_state_ms = Some(21);
    assert!(bot.join_event(&state, 22).is_none());
}

#[test]
fn transport_trace_waits_for_both_directions_once_per_connection() {
    let mut bot = Bot::new(3, false);
    let stats = ("X25519MLKEM768".to_owned(), 2, 3);
    let start = u64::from(u32::MAX) + 1;
    bot.started_connect_ms = start;
    bot.player = Some(42);
    bot.resume_secret = Some([13; 16]);
    assert!(bot.transport_event(start, &stats).is_none());
    bot.welcomed = true;
    for (tx, rx) in [(0, 3), (2, 0)] {
        assert!(
            bot.transport_event(start, &(stats.0.clone(), tx, rx))
                .is_none()
        );
    }
    assert_eq!(
        bot.transport_event(start + 83, &stats),
        Some(json!({
            "event": "soak_transport", "bot": 3, "player": 42, "now_ms": start + 83,
            "transport": "quic", "connect_started_ms": start, "since_connect_ms": 83,
            "negotiated_group": "X25519MLKEM768", "datagrams_sent": 2, "datagrams_received": 3,
        }))
    );
    assert!(bot.transport_event(start + 90, &stats).is_none());
    bot.drop_link(start + 100);
    bot.started_connect_ms = start + 1_100;
    bot.welcomed = true;
    let resumed = bot
        .transport_event(start + 1_150, &("X25519".into(), 1, 1))
        .unwrap();
    assert_eq!(resumed["since_connect_ms"], 50);
    assert_eq!(resumed["negotiated_group"], "X25519");
}

#[test]
fn websocket_join_does_not_claim_quic_telemetry() {
    let bot = Bot::new(4, true);
    let mut line = json!({"event": "soak_welcome"});
    bot.add_transport(&mut line, 20, None);
    assert_eq!(
        line,
        json!({
            "event": "soak_welcome", "transport": "ws", "connect_started_ms": 0,
            "since_connect_ms": 20, "negotiated_group": null, "datagrams_sent": null,
            "datagrams_received": null,
        })
    );
}

fn main() -> std::process::ExitCode {
    let mut argv = std::env::args().skip(1);
    if argv.next().as_deref() == Some("--verify-replay") {
        return match argv
            .next()
            .ok_or_else(|| "--verify-replay needs a path".to_owned())
        {
            Ok(path) => match verify_replay(&path) {
                Ok(true) => std::process::ExitCode::SUCCESS,
                Ok(false) => std::process::ExitCode::FAILURE,
                Err(e) => {
                    eprintln!("net_soak: {e}");
                    std::process::ExitCode::FAILURE
                }
            },
            Err(e) => {
                eprintln!("net_soak: {e}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("net_soak: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
