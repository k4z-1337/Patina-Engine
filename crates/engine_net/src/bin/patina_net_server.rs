#![forbid(unsafe_code)]
//! Standalone headless Patina dedicated authoritative server example (`dedicated_server`).
//!
//! Runs a fixed-tick `DedicatedServerHost` over encrypted native **QUIC (TLS 1.3 / ALPN `patina-1`,
//! 0-RTT disabled)**, optionally accepts browsers over **WebTransport** (ALPN `h3`) on the same UDP
//! port (`--webtransport-path /patina --webtransport-origin https://game.example`, with
//! `--dev-browser-cert` for a 13-day development certificate browsers can pin), optionally serves a bounded read-only localhost HTTP Prometheus `/metrics`
//! and `/metrics.json` endpoint (zero phone-home, zero write/admin endpoints), and optionally
//! exports a privacy-redacted `NetReplayJournal` evidence bundle on clean shutdown.
//! A partial recording is reported on stderr. Export requires at least one retained frame
//! and an active journal through the last completed tick.
//!
//! `--ticket-file PATH` admits only listed players over QUIC and WebTransport. Without this
//! option the local development authenticator accepts everyone. See docs/networking.md.
//!
//! `--ws-fallback-bind` adds the degraded WebSocket fallback. It admits browsers only from
//! `--ws-origin` pages (repeatable; defaults to the `--webtransport-origin` list) and refuses
//! others with `403`. Native clients send no `Origin` and are admitted unless
//! `--ws-require-origin` is given.
//!
//! Example:
//! ```bash
//! cargo run --locked -p engine_net --features quic --bin patina-net-server -- \
//!     --bind 127.0.0.1:0 --metrics-bind 127.0.0.1:0 --preset coop \
//!     --dev-loopback-cert --max-ticks 120 --export-replay /tmp/match.replay.json
//!
//! # Browsers too: the ready line carries `webtransport_url` and the `cert_sha256` pin.
//! cargo run --locked -p engine_net --features quic --bin patina-net-server -- \
//!     --bind 127.0.0.1:4433 --dev-browser-cert \
//!     --webtransport-path /patina --webtransport-origin http://127.0.0.1:8080
//! ```

#[cfg(target_family = "wasm")]
fn main() {
    eprintln!("dedicated_server requires a native desktop/server target with `--features quic`.");
}

#[cfg(not(target_family = "wasm"))]
fn main() -> std::process::ExitCode {
    match native::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("dedicated_server error: {msg}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(target_family = "wasm"))]
mod native {
    mod ticket_file;

    use engine_net::dev_cert::generate_browser_dev_certificate;
    use engine_net::{
        CertSha256Pin, DedicatedServerHost, MAX_DATAGRAM_BYTES, MultiTransportAdapter,
        NET_API_VERSION, Net, PATINA_QUIC_ALPN, PinnedInviteCode, QuicServerAdapter,
        QuicServerConfig, ServerMetricsSnapshot, WebTransportServerConfig, WsServerAdapter,
        WsServerConfig, loopback_test_credentials,
    };
    use serde_json::json;
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::{Duration, Instant};

    /// Metrics connections served at once; further clients wait in the listen backlog.
    const MAX_METRICS_CONNECTIONS: usize = 8;
    /// A metrics client that has not sent a complete request by then is dropped.
    const METRICS_REQUEST_DEADLINE: Duration = Duration::from_millis(500);
    const METRICS_REQUEST_BYTES: usize = 2048;
    /// Longest single sleep, so a stop request is noticed promptly at low tick rates.
    const STOP_POLL: Duration = Duration::from_millis(50);
    /// Below the 14-day browser limit for pinned certificates, leaving a day for clock skew.
    const DEV_BROWSER_CERT_VALIDITY_SECS: u64 = 13 * 24 * 60 * 60;

    fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        // A panicked holder cannot leave a metrics snapshot half-written; keep serving it.
        mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Set `stop` on SIGINT or (on Unix) SIGTERM so the server exports its replay and exits cleanly.
    fn spawn_signal_watcher(stop: Arc<AtomicBool>) -> Result<(), String> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .build()
            .map_err(|e| format!("failed to build signal runtime: {e}"))?;
        // Register the handlers before returning so a signal sent right after the ready line counts.
        let fired = Arc::new(tokio::sync::Notify::new());
        {
            let _guard = runtime.enter();
            #[cfg(unix)]
            {
                let mut terminate =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                        .map_err(|e| format!("failed to watch SIGTERM: {e}"))?;
                let fired = Arc::clone(&fired);
                tokio::spawn(async move {
                    terminate.recv().await;
                    fired.notify_one();
                });
            }
            let fired = Arc::clone(&fired);
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    fired.notify_one();
                }
            });
        }
        std::thread::Builder::new()
            .name("patina-signal-watcher".into())
            .spawn(move || {
                runtime.block_on(fired.notified());
                stop.store(true, Ordering::Release);
            })
            .map_err(|e| format!("failed to spawn signal watcher: {e}"))?;
        Ok(())
    }

    struct PendingRequest {
        stream: TcpStream,
        accepted: Instant,
        request: Vec<u8>,
        /// The response once the request is read, and how much of it is written.
        response: Option<(Vec<u8>, usize)>,
    }

    impl PendingRequest {
        /// Advance the connection without blocking. Returns false once it is finished or failed.
        fn poll(&mut self, snapshot: &Mutex<ServerMetricsSnapshot>) -> bool {
            if self.response.is_none() {
                match self.read_available() {
                    Ok(true) => self.response = Some((response(&self.request, snapshot), 0)),
                    Ok(false) => return true,
                    Err(_) => return false,
                }
            }
            let Some((bytes, written)) = self.response.as_mut() else {
                return false;
            };
            // Written as the socket takes it, so a client that does not read cannot stall
            // other scrapes; the request deadline covers the write too.
            while *written < bytes.len() {
                match self.stream.write(&bytes[*written..]) {
                    Ok(0) => return false,
                    Ok(n) => *written += n,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return true,
                    // A signal interrupted the write; nothing was written, so try again.
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => return false,
                }
            }
            let _ = self.stream.flush();
            false
        }

        /// Read what is available. Returns true once the request is complete or the peer stopped sending.
        fn read_available(&mut self) -> std::io::Result<bool> {
            let mut chunk = [0u8; 512];
            loop {
                let room = METRICS_REQUEST_BYTES - self.request.len();
                if room == 0 {
                    return Ok(true);
                }
                let take = room.min(chunk.len());
                match self.stream.read(&mut chunk[..take]) {
                    Ok(0) => return Ok(true),
                    Ok(n) => {
                        self.request.extend_from_slice(&chunk[..n]);
                        if self.request.windows(4).any(|w| w == b"\r\n\r\n")
                            || self.request.windows(2).any(|w| w == b"\n\n")
                        {
                            return Ok(true);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(false),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e),
                }
            }
        }
    }

    /// The HTTP response to `request`.
    fn response(request: &[u8], snapshot: &Mutex<ServerMetricsSnapshot>) -> Vec<u8> {
        let line = std::str::from_utf8(request)
            .unwrap_or("")
            .lines()
            .next()
            .unwrap_or("");
        let snap = lock(snapshot).clone();
        let (status, ctype, body) = if line.starts_with("GET /metrics ") {
            (
                "200 OK",
                "text/plain; version=0.0.4; charset=utf-8",
                snap.to_prometheus_text(),
            )
        } else if line.starts_with("GET /metrics.json ") {
            (
                "200 OK",
                "application/json",
                serde_json::to_string(&snap).unwrap_or_else(|_| "{}".into()),
            )
        } else {
            (
                "404 Not Found",
                "text/plain; charset=utf-8",
                "not found\n".into(),
            )
        };
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    struct CliArgs {
        bind: String,
        ws_fallback_bind: Option<String>,
        allow_non_loopback_ws_fallback: bool,
        preset: String,
        metrics_bind: Option<String>,
        allow_non_loopback_metrics: bool,
        dev_loopback_cert: bool,
        dev_browser_cert: bool,
        cert_der: Option<PathBuf>,
        key_der: Option<PathBuf>,
        ticket_file: Option<PathBuf>,
        webtransport_path: Option<String>,
        webtransport_origins: Vec<String>,
        ws_origins: Vec<String>,
        ws_require_origin: bool,
        max_ticks: u64,
        export_replay: Option<PathBuf>,
    }

    fn parse_args(args: &[String]) -> Result<CliArgs, String> {
        let mut out = CliArgs {
            bind: "127.0.0.1:0".into(),
            ws_fallback_bind: None,
            allow_non_loopback_ws_fallback: false,
            preset: "coop".into(),
            metrics_bind: None,
            allow_non_loopback_metrics: false,
            dev_loopback_cert: false,
            dev_browser_cert: false,
            cert_der: None,
            key_der: None,
            ticket_file: None,
            webtransport_path: None,
            webtransport_origins: Vec::new(),
            ws_origins: Vec::new(),
            ws_require_origin: false,
            max_ticks: 0,
            export_replay: None,
        };
        // A missing value on another flag must never swallow the admission option
        // and silently start the development authenticator.
        if args.iter().any(|arg| arg.starts_with("--ticket-file=")) {
            return Err("use --ticket-file PATH as two arguments".into());
        }
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--bind" => {
                    i += 1;
                    out.bind = args.get(i).ok_or("missing value after --bind")?.clone();
                }
                "--ws-fallback-bind" => {
                    i += 1;
                    out.ws_fallback_bind = Some(
                        args.get(i)
                            .ok_or("missing value after --ws-fallback-bind")?
                            .clone(),
                    );
                }
                "--allow-non-loopback-ws-fallback" => {
                    out.allow_non_loopback_ws_fallback = true;
                }
                "--preset" => {
                    i += 1;
                    out.preset = args.get(i).ok_or("missing value after --preset")?.clone();
                }
                "--metrics-bind" => {
                    i += 1;
                    out.metrics_bind = Some(
                        args.get(i)
                            .ok_or("missing value after --metrics-bind")?
                            .clone(),
                    );
                }
                "--allow-non-loopback-metrics" => {
                    out.allow_non_loopback_metrics = true;
                }
                "--dev-loopback-cert" => {
                    out.dev_loopback_cert = true;
                }
                "--dev-browser-cert" => {
                    out.dev_browser_cert = true;
                }
                "--webtransport-path" => {
                    i += 1;
                    let path = args
                        .get(i)
                        .ok_or("missing value after --webtransport-path")?;
                    if !path.starts_with('/') {
                        return Err(format!("--webtransport-path `{path}` must start with `/`"));
                    }
                    out.webtransport_path = Some(path.clone());
                }
                "--webtransport-origin" => {
                    i += 1;
                    out.webtransport_origins.push(
                        args.get(i)
                            .ok_or("missing value after --webtransport-origin")?
                            .clone(),
                    );
                }
                "--ws-origin" => {
                    i += 1;
                    out.ws_origins.push(
                        args.get(i)
                            .ok_or("missing value after --ws-origin")?
                            .clone(),
                    );
                }
                "--ws-require-origin" => {
                    out.ws_require_origin = true;
                }
                "--cert-der" => {
                    i += 1;
                    out.cert_der = Some(PathBuf::from(
                        args.get(i).ok_or("missing value after --cert-der")?,
                    ));
                }
                "--key-der" => {
                    i += 1;
                    out.key_der = Some(PathBuf::from(
                        args.get(i).ok_or("missing value after --key-der")?,
                    ));
                }
                "--ticket-file" => {
                    if out.ticket_file.is_some() {
                        return Err("specify --ticket-file only once".into());
                    }
                    i += 1;
                    let path = args
                        .get(i)
                        .filter(|s| !s.is_empty() && !s.starts_with("--"))
                        .ok_or("missing path after --ticket-file")?;
                    out.ticket_file = Some(PathBuf::from(path));
                }
                "--max-ticks" => {
                    i += 1;
                    let raw = args.get(i).ok_or("missing value after --max-ticks")?;
                    out.max_ticks = raw
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --max-ticks value `{raw}`"))?;
                }
                "--export-replay" => {
                    i += 1;
                    out.export_replay = Some(PathBuf::from(
                        args.get(i).ok_or("missing value after --export-replay")?,
                    ));
                }
                other => return Err(format!("unknown argument `{other}`")),
            }
            if args[i] == "--ticket-file" {
                return Err("missing value before --ticket-file".into());
            }
            i += 1;
        }
        if out.ticket_file.is_some() {
            // This WS listener speaks plaintext even when a proxy terminates TLS.
            if out.ws_fallback_bind.is_some() {
                return Err(
                    "--ticket-file requires QUIC or WebTransport. Remove --ws-fallback-bind."
                        .into(),
                );
            }
            // The built-in test key is public. Only use it for local fixtures.
            if out.dev_loopback_cert
                && !out
                    .bind
                    .parse::<SocketAddr>()
                    .is_ok_and(|a| a.ip().is_loopback())
            {
                return Err(
                    "--ticket-file with --dev-loopback-cert requires a loopback --bind".into(),
                );
            }
            // A replay must never replace the ticket file, even through a link.
            // Check again atomically at shutdown when we create it.
            if let Some(path) = &out.export_replay
                && !std::fs::symlink_metadata(path)
                    .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
            {
                return Err("--ticket-file requires a new --export-replay destination".into());
            }
        }
        if out.webtransport_path.is_some() && out.webtransport_origins.is_empty() {
            return Err(
                "--webtransport-path needs at least one --webtransport-origin (the page origins allowed to connect)"
                    .into(),
            );
        }
        if out.webtransport_path.is_none() && !out.webtransport_origins.is_empty() {
            return Err("--webtransport-origin needs --webtransport-path".into());
        }
        if (!out.ws_origins.is_empty() || out.ws_require_origin) && out.ws_fallback_bind.is_none() {
            return Err("--ws-origin and --ws-require-origin need --ws-fallback-bind".into());
        }
        // Browsers reaching the fallback come from the same pages as WebTransport ones. Without
        // a fallback there is nothing to admit them to.
        if out.ws_origins.is_empty() && out.ws_fallback_bind.is_some() {
            out.ws_origins = out.webtransport_origins.clone();
        }
        let sources = [
            out.dev_loopback_cert,
            out.dev_browser_cert,
            out.cert_der.is_some() || out.key_der.is_some(),
        ];
        if sources.iter().filter(|s| **s).count() > 1 {
            return Err(
                "choose one certificate source: --dev-loopback-cert, --dev-browser-cert, or --cert-der with --key-der"
                    .into(),
            );
        }
        if out.dev_loopback_cert && out.webtransport_path.is_some() {
            return Err(
                "browsers cannot pin the long-lived loopback certificate; use --dev-browser-cert or --cert-der/--key-der with WebTransport"
                    .into(),
            );
        }
        Ok(out)
    }

    fn spawn_metrics_http_server(
        bind: &str,
        allow_non_loopback: bool,
        snapshot: Arc<Mutex<ServerMetricsSnapshot>>,
        stop: Arc<AtomicBool>,
    ) -> Result<(SocketAddr, std::thread::JoinHandle<()>), String> {
        let addr: SocketAddr = bind
            .parse()
            .map_err(|e| format!("invalid --metrics-bind `{bind}`: {e}"))?;
        if !addr.ip().is_loopback() && !allow_non_loopback {
            return Err(
                "refusing non-loopback --metrics-bind without --allow-non-loopback-metrics".into(),
            );
        }
        let listener = TcpListener::bind(addr)
            .map_err(|e| format!("failed to bind metrics TCP socket: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure nonblocking metrics listener: {e}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("failed to read metrics local_addr: {e}"))?;

        let handle = std::thread::Builder::new()
            .name("patina-metrics-http".into())
            .spawn(move || {
                // Connections are polled without blocking, so an idle or slow client cannot hold up
                // another scrape; each gets a fixed deadline and request size.
                let mut pending: Vec<PendingRequest> = Vec::new();
                while !stop.load(Ordering::Acquire) {
                    while pending.len() < MAX_METRICS_CONNECTIONS {
                        match listener.accept() {
                            Ok((stream, _)) => {
                                if stream.set_nonblocking(true).is_ok() {
                                    pending.push(PendingRequest {
                                        stream,
                                        accepted: Instant::now(),
                                        request: Vec::new(),
                                        response: None,
                                    });
                                }
                            }
                            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                            Err(_) => return,
                        }
                    }
                    pending.retain_mut(|conn| {
                        conn.poll(&snapshot) && conn.accepted.elapsed() < METRICS_REQUEST_DEADLINE
                    });
                    std::thread::sleep(Duration::from_millis(5));
                }
            })
            .map_err(|e| format!("failed to spawn metrics thread: {e}"))?;
        Ok((local_addr, handle))
    }

    pub(super) fn run() -> Result<(), String> {
        let args = parse_args(&std::env::args().skip(1).collect::<Vec<_>>())?;
        let tickets = args
            .ticket_file
            .as_deref()
            .map(ticket_file::Tickets::load)
            .transpose()?;
        let preset = Net::from_slug(&args.preset)
            .ok_or_else(|| format!("unknown preset `{}`", args.preset))?
            .dedicated();

        let mut cert_not_after_unix = None;
        let (cert_der, key_der, pin) = if args.dev_loopback_cert {
            loopback_test_credentials()
        } else if args.dev_browser_cert {
            let cert = generate_browser_dev_certificate(DEV_BROWSER_CERT_VALIDITY_SECS)
                .map_err(|e| format!("failed to generate --dev-browser-cert: {e}"))?;
            cert_not_after_unix = Some(cert.not_after_unix);
            (cert.cert_der, cert.key_pkcs8_der, cert.pin)
        } else if let (Some(cp), Some(kp)) = (&args.cert_der, &args.key_der) {
            let c = std::fs::read(cp).map_err(|e| format!("failed reading --cert-der: {e}"))?;
            let k = std::fs::read(kp).map_err(|e| format!("failed reading --key-der: {e}"))?;
            let hex = engine_core::digest::sha256_hex(&c);
            let p = CertSha256Pin::from_hex(&hex).map_err(|e| e.to_string())?;
            (c, k, p)
        } else {
            return Err(
                "supply --cert-der & --key-der (or --dev-loopback-cert / --dev-browser-cert for localhost dev)"
                    .into(),
            );
        };

        let webtransport = args
            .webtransport_path
            .clone()
            .map(|path| WebTransportServerConfig {
                path,
                allowed_origins: args.webtransport_origins.clone(),
            });
        let quic = QuicServerAdapter::bind_with_webtransport(
            QuicServerConfig {
                bind_addr: args.bind.clone(),
                cert_der,
                key_der,
                max_peers: preset.max_players.max(2),
                max_datagram_bytes: MAX_DATAGRAM_BYTES,
            },
            webtransport,
        )
        .map_err(|e| format!("QUIC server bind failed: {e}"))?;

        let quic_addr = quic.local_addr().to_string();
        let webtransport_url = args
            .webtransport_path
            .as_ref()
            .map(|path| format!("https://localhost:{}{path}", quic.local_addr().port()));
        let cert_sha256: String = pin.0.iter().map(|b| format!("{b:02x}")).collect();
        let (ws_fallback_opt, ws_fallback_addr_str) = if let Some(ws_bind) = &args.ws_fallback_bind
        {
            let ws = WsServerAdapter::bind(WsServerConfig {
                bind_addr: ws_bind.clone(),
                max_peers: preset.max_players.max(2),
                allow_non_loopback: args.allow_non_loopback_ws_fallback,
                behind_tls_proxy: args.allow_non_loopback_ws_fallback,
                allowed_origins: args.ws_origins.clone(),
                require_origin: args.ws_require_origin,
            })
            .map_err(|e| format!("WebSocket fallback bind failed: {e}"))?;
            let addr = ws.local_addr().to_string();
            (Some(ws), Some(addr))
        } else {
            (None, None)
        };
        let mut transport = MultiTransportAdapter::new(quic, ws_fallback_opt);
        let mut preset = preset;
        if args.ws_fallback_bind.is_some() && !args.allow_non_loopback_ws_fallback {
            // WsServerAdapter refuses a non-loopback plaintext bind, so plaintext peers can only
            // come from this machine. QUIC and WebTransport peers are always encrypted.
            preset.allow_unencrypted_transport = true;
            preset.unencrypted_reason = "loopback ws:// fallback for local development".into();
        }

        let invite = PinnedInviteCode {
            addr: quic_addr.clone(),
            server_name: "localhost".into(),
            cert_pin: pin,
        };
        let mut host = DedicatedServerHost::new("patina-dedicated-server", preset);
        let authenticator = if let Some(tickets) = tickets {
            host = host.with_authenticator(Box::new(tickets));
            "ticket_file"
        } else {
            "allow_all_local_dev"
        };
        if let Some(why) = host.refusal_reason() {
            return Err(why.to_owned());
        }
        let target = host.session_target();
        let shared_metrics = Arc::new(Mutex::new(host.metrics_snapshot(&transport)));
        let stop_flag = Arc::new(AtomicBool::new(false));
        spawn_signal_watcher(Arc::clone(&stop_flag))?;

        let mut metrics_addr_str: Option<String> = None;
        let mut metrics_handle = None;
        if let Some(mbind) = &args.metrics_bind {
            let (maddr, handle) = spawn_metrics_http_server(
                mbind,
                args.allow_non_loopback_metrics,
                Arc::clone(&shared_metrics),
                Arc::clone(&stop_flag),
            )?;
            metrics_addr_str = Some(maddr.to_string());
            metrics_handle = Some(handle);
        }

        // Emit structured machine-readable startup line and flush stdout immediately.
        let ready = json!({
            "event": "patina_dedicated_ready",
            "quic_addr": quic_addr,
            "ws_fallback_addr": ws_fallback_addr_str,
            "invite_uri": invite.format_uri(),
            "short_fingerprint": invite.short_fingerprint(),
            "metrics_addr": metrics_addr_str,
            "alpn": String::from_utf8_lossy(PATINA_QUIC_ALPN),
            "webtransport_url": webtransport_url,
            "webtransport_origins": args.webtransport_origins,
            // Browser origins the WebSocket fallback admits; a browser from any other page gets
            // 403. Native clients send no Origin and are admitted unless ws_require_origin.
            "ws_origins": args.ws_origins,
            "ws_require_origin": args.ws_require_origin,
            "cert_sha256": cert_sha256,
            "cert_not_after_unix": cert_not_after_unix,
            // What clients present in ClientHello. 64-bit hashes are hex strings, since JSON
            // numbers lose precision past 2^53.
            "session": {
                "protocol_version": NET_API_VERSION,
                "schema_hash": format!("{:016x}", target.schema_hash),
                "content_hash": format!("{:016x}", target.content_hash),
                "mode_id": target.mode_id,
            },
            "authenticator": authenticator,
            "allow_unencrypted": host.preset.allow_unencrypted_transport,
        });
        println!("{ready}");
        let _ = std::io::stdout().flush();

        // Wait up to 3 seconds for an initial player to finish the handshake in bounded
        // `--max-ticks` runs, so the exported replay starts with it in `initial_entities`.
        if args.max_ticks > 0 {
            let wait_deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < wait_deadline {
                host.accept_pending_connections(&mut transport, 0);
                let snap = host.metrics_snapshot(&transport);
                let has_peer = snap.active_peers > 0;
                *lock(&shared_metrics) = snap;
                if has_peer || stop_flag.load(Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        // Pace ticks against absolute deadlines so step time and timer slack do not accumulate.
        let period =
            Duration::from_nanos(1_000_000_000 / u64::from(host.preset.sim_tick_hz.max(1)));
        let start = Instant::now();
        let mut deadline = start + period;
        let mut tick = 0u64;
        while !stop_flag.load(Ordering::Acquire) {
            tick = tick.saturating_add(1);
            let now_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            host.step(&mut transport, now_ms);
            *lock(&shared_metrics) = host.metrics_snapshot(&transport);

            if args.max_ticks > 0 && tick >= args.max_ticks {
                break;
            }
            let now = Instant::now();
            if now.saturating_duration_since(deadline) > period.saturating_mul(4) {
                // More than four ticks behind: resynchronise instead of running a burst of catch-up ticks.
                deadline = now + period;
            } else {
                while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
                    if stop_flag.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(remaining.min(STOP_POLL));
                }
                deadline += period;
            }
        }

        stop_flag.store(true, Ordering::Release);
        if let Some(h) = metrics_handle {
            let _ = h.join();
        }

        finish_replay(
            &host,
            args.export_replay.as_deref(),
            args.ticket_file.is_some(),
            std::io::stderr().lock(),
        )
    }

    fn finish_replay(
        host: &DedicatedServerHost,
        path: Option<&Path>,
        create_new: bool,
        mut warnings: impl Write,
    ) -> Result<(), String> {
        let status = host.journal_status();
        if status.paused
            || status.missed_ticks != 0
            || status.checkpoint_failures != 0
            || status.event_overflows != 0
            || (path.is_some()
                && (status.first_tick != Some(1) || status.last_tick != Some(host.tick)))
        {
            // Keep the ready line alone on stdout and simulation error details out of the report.
            writeln!(
                warnings,
                "{}",
                json!({
                    "event": "patina_replay_coverage_warning",
                    "ticks_completed": host.tick,
                    "journal": status,
                })
            )
            .map_err(|e| format!("failed writing replay coverage warning: {e}"))?;
        }
        if let Some(replay_path) = path {
            let json_str = host
                .journal_for_export()
                .map_err(|e| format!("replay export refused: {e}"))?
                .to_json_string()
                .map_err(|e| format!("failed serializing replay journal: {e}"))?;
            if create_new {
                std::fs::File::create_new(replay_path)
                    .and_then(|mut file| file.write_all(json_str.as_bytes()))
            } else {
                std::fs::write(replay_path, json_str)
            }
            .map_err(|e| format!("failed writing replay journal: {e}"))?;
        }
        Ok(())
    }

    #[cfg(test)]
    mod shutdown_tests;
}
