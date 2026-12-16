# Patina Networking Foundation (`engine_net`)

Patina's networking foundation keeps **transport**, **simulation mode**, and **hosting**
independently selectable behind one versioned, synchronous, sans-I/O public API
(`NET_API_VERSION = 1`, `#![forbid(unsafe_code)]`, pointer-width clean across 64-bit native and
32-bit Wasm).

## Honest Scope & Security Boundaries

- **Patina is open source and clients control their own machines.** Wire encryption and compact
  binary encoding stop casual packet sniffing, bit-flipping, forgery, and replay — they do **not**
  make a game cheat-proof. Server authority, input-only clients, per-tick sanity budgets, and
  interest filtering stop cheating.
- **No hand-rolled cryptography.** Wire ciphers, TLS 1.3 handshakes, and AEAD tags belong to
  vetted libraries (`rustls`/`quinn`) or the browser (`WebTransport` / `wss://`).
- **No engine account system.** Authentication, bans, and persistence belong to the game via the
  opaque [`Authenticator`] hook (bounded at 4 KiB per ticket).
- **Current status:** Foundation Slices 1–11 provide the protocol core, native QUIC, the
  WebSocket fallback, replication, modes and a dedicated host. **Browsers connect to Patina servers
  over WebTransport and the WebSocket fallback** (Chromium 159 and Firefox 159, verified on
  loopback). Browser play over a real network still needs the steps in
  [Known gaps](#known-gaps):
  - Sans-I/O protocol core (`NET_API_VERSION = 1` traits `TransportAdapter`, `SimulationMode`,
    `NetCodec`, `Authenticator`), bounded bitstream codec, deterministic token-bucket rate limiters
    & sliding replay window, exact-match versioned handshake with single-use rotated resume tokens,
    seeded adverse-network simulator, one-line presets with Studio + MCP parity, and conformance kit.
  - **Transports behind `TransportAdapter`:**
    1. **Native QUIC (`quic_adapter.rs`, feature `quic`, desktop-only):** `quinn` + `rustls` TLS 1.3
       only (`0-RTT` disabled, ALPN `patina-1`, constant-time SHA-256 leaf certificate pinning,
       RFC 9221 datagrams for unreliable lanes, one long-lived ordered QUIC stream per reliable lane
       carrying bounded length-prefixed messages, `tokio` strictly quarantined on a dedicated OS thread — zero async types in public
       API, zero Wasm/default-game linkage). Sends go through a 512-command queue to that thread.
       Datagrams may not take its last 128 slots, and reliable messages may not take its last 32,
       which stay free for disconnects. A disconnect that still finds the queue full closes the
       peer directly, so a kicked peer's slot is always freed.
    2. **WebTransport over HTTP/3, server and browser client:**
       - **Server (`webtransport_server.rs`, feature `quic`):** `QuicServerAdapter::bind_with_webtransport`
         serves ALPN `h3` browsers and `patina-1` native clients on the same UDP port and peer
         slots. It accepts an extended CONNECT only on the configured path (else `404`) from an
         allowed `Origin` (else `403`), and closes a session with
         `CLOSE_WEBTRANSPORT_SESSION` and its reason. Lanes use the native framing behind the
         WebTransport session prefix.
       - **Browser client (`webtransport_adapter.rs`):** opens a `WebTransport` session
         (`js_sys::Reflect`, no crypto in Wasm, `https://` only, optional SHA-256
         `serverCertificateHashes` pins). It reads datagrams and incoming streams and sends each
         reliable lane on one ordered stream. It never holds more than 8 incoming streams or
         4096 events, and it queues at most 1024 reliable messages per lane before `send`
         returns `QueueFull`. Like the server, it gives an incoming reliable message 5 s from
         its first byte (`stream_read_timeout_ms`) before cancelling the stream; a stream idle
         between messages is never timed out. It copies one message at a time into Wasm memory,
         after its header checks out, however large the browser's read. Past 256 KiB of reliable
         messages waiting for `poll`, stream readers wait for the next `poll` (with a 250 ms
         backstop timer), so the browser's flow control holds the server back.
       - **Browser certificates (`dev_cert.rs`):** browsers accept `serverCertificateHashes` only
         for ECDSA certificates valid for 14 days or less. `generate_browser_dev_certificate`
         makes one, naming `localhost`, `127.0.0.1` and `::1`; it starts a minute early for
         clock skew, so it refuses validities under 120 s. `patina-net-server --dev-browser-cert --webtransport-path /patina
         --webtransport-origin https://game.example` serves browsers with a 13-day certificate
         and reports `webtransport_url`, `cert_sha256` and `cert_not_after_unix` in its ready
         line.
    3. **Degraded WebSocket Fallback (`ws_adapter.rs`):** live cross-platform `WsClient` /
       `WsFallbackAdapter` and native non-blocking `WsServerAdapter` (loopback-guarded by default
       unless explicitly opted in behind a TLS reverse proxy) with 1-byte lane framing,
       `degraded = true`, and drop-stale-unreliable backpressure shedding, plus
       `MultiTransportAdapter<P, F>` (`multi_transport.rs`) so ONE `DedicatedServerHost` or
       `patina-net-server --ws-fallback-bind <addr>` can serve encrypted Native QUIC TLS 1.3 and
       degraded WebSocket fallback peers simultaneously in one authoritative world.
       - **Server send backlog:** each accepted WebSocket peer may hold at most
         `MAX_WS_UNSENT_KERNEL_BYTES` (16 KiB) unsent in the kernel (`TCP_NOTSENT_LOWAT` on
         Linux/Android, `SO_SNDBUF` elsewhere). Past it a write would block, the peer is
         backlogged, and its states are shed and counted in `packets_dropped_stale` until the
         backlog drains (`send` retries the flush first). Reliable frames still wait in the
         bounded 256 KiB write buffer. Without the cap, the kernel's autotuned send buffer took a
         stalled peer's whole 15 s outage of states and delivered them stale afterwards.
       - **Server receive backlog.** `WsServerAdapter` leaves TCP receive buffering to the
         OS. When one peer uses all 64 reads in a poll, only that batch's newest valid
         `StateUnreliable` snapshot reaches the game. It keeps its position among the
         other messages. Shorter batches, prior events, inputs and both reliable lanes
         keep their original order and contents. Use this lane only for snapshots that
         supersede earlier ones from the same peer. Valid frames and payload bytes count
         toward `packets_received` and `bytes_received` even when the server sheds them.
         Each suppressed snapshot also increments `packets_dropped_stale`. This reduces
         work for the game after a stall. TCP still carries the bytes.
       - **Linux loopback measurements** (Ryzen 7 9700X, optimized test profile).
         In 20 interleaved runs per build, 259 ordered reliable messages of 60 KiB
         each drained after a stall in a median of 10.28 ms at `48180c7` and 10.24 ms
         with receiver shedding. In eight paired state-stall runs the newest snapshot
         arrived 3.3–5.0 ms after polling resumed with default buffering. With a
         test-only 408,192-byte receive buffer, four runs took 6.6–8.9 ms and four took
         1.83–1.86 s during TCP retransmissions. The test now waits for the newest
         snapshot and checks for duplicates for another 300 idle polls, with a five-second
         deadline from resumption. macOS and Windows runtime verification remains open.
       - **Native client send backlog.** The native `WsClient` uses the server's send limit
         (`bound_unsent_bytes`), and its worker stops handing frames to the socket while a write
         or flush would block. Frames then wait in the send queue, where lane shedding keeps the
         newest states and reliable frames are never dropped, instead of filling tungstenite's
         256 KiB write buffer with states that would arrive stale.
         While backlogged the worker waits with `poll` (`WSAPoll` on Windows) until the socket
         can take more or has something to read, so it refills the socket as soon as the kernel
         frees space and keeps reading meanwhile. Idle, it waits only to read, at most 2 ms, the
         longest a newly queued frame waits to be sent; on Windows the idle wait is a 2 ms sleep.
         A disconnect stops the worker even while it is backlogged. `send_binary` refuses a
         payload over `MAX_WS_SEND_PAYLOAD_BYTES` (4 × (64 KiB + 16) − 14 bytes, what the
         bounded write buffer can hold) with `WsError::PayloadTooLarge`, queueing nothing.
       - **Inbound limits:** a client holds at most 4096 received messages or 4 MiB for
         `poll`. It refuses a message over 64 KiB + 1, natively and in the browser, where the
         size is checked before the message is copied into Wasm memory. When the queue is full,
         `WsFallbackAdapter` drops messages on unreliable lanes and counts them in
         `packets_dropped_stale`. A reliable message it cannot keep ends the connection with
         "inbound queue overflow" rather than vanishing. A plain `WsClient`, whose messages need
         not carry a lane byte, ends the connection on any overflow.
       - **Outbound limits:** a socket holds at most 4 × (64 KiB + 16) bytes unsent: the native
         client's write buffer, and in the browser `bufferedAmount`, checked before each frame
         is handed over (the browser itself sets no limit). Frames past it wait in the send
         queue (`WsConfig::max_send_queue`), which flushes as the client polls. In
         `WsFallbackAdapter` at most half that queue holds unreliable frames; past it the oldest
         is dropped for the newer one, so a congested link sends the newest state rather than a
         backlog. Dropped frames move from `packets_sent` to `packets_dropped_stale`. Reliable
         frames are never dropped; a full queue refuses them with `QueueFull`.
       - **Reconnect:** with `WsConfig::auto_reconnect`, `WsClient` replaces a closed socket
         after `compute_backoff_ms` (doubling from `initial_backoff_ms` up to
         `max_backoff_ms`), natively and in the browser alike, reporting
         `NetEvent::Reconnecting { attempt, delay_ms }`;
         `WsFallbackAdapter::reconnecting_attempt()` exposes it. Frames still queued when a
         session ends are dropped, never sent into the next session. `disconnect()` or drop
         cancels a pending reconnect; in the browser that clears its timer.
       - **Origin guard:** `WsServerConfig::allowed_origins` lists the page origins whose
         browsers may connect (exact match; `*` for local development only). Any other
         `Origin`, including `null`, gets `403`, so a page on another site cannot reach the
         server with a player's browser. Browsers always send `Origin`, so an empty list refuses
         every browser. Native clients send none and are admitted unless `require_origin` is set.
         `patina-net-server` takes `--ws-origin` (repeatable; defaults to its
         `--webtransport-origin` list) and `--ws-require-origin`, and reports `ws_origins` and
         `ws_require_origin` in its ready line. Refusals are counted
         (`WsServerAdapter::refused_origins`). A browser sees only that the socket failed to
         open: browsers hide the upgrade's status from pages.
    4. **In-Process / Seeded Adverse Simulator (`sim_transport.rs`):** same simulation & session
       code for offline single-player and deterministic bad-network CI.
  - **ECS integration, replication, modes, hardening, replay review, Play ×2, & dedicated host:**
    `NetReplicationPlugin` + `Replicated` ECS bridge (`ecs_bridge.rs`): in process over `SimulatedLink`, or `NetReplicationPlugin::remote_client(preset, transport, session)` to play against `patina-net-server` or any `DedicatedServerHost` over QUIC, WebTransport, the WebSocket fallback or a custom transport (the session handshake names the player and avatar; refusals land in `remote().last_reject`), or `ListenServerPlugin::new(preset, host, remote_transport, ticket, resume_secret)` to host a listen server and play on it: the host's `DedicatedServerHost` serves remote players on `remote_transport` and its own player over an in-memory pair (`memory_pair`, each end pumped on its own), with the same handshake, inputs and snapshots as everyone else; MCP `net_preset` op `listen_check` and Studio's **Run listen server check** run it in memory with a remote player and report what each world showed, spatial/owner/team interest
    security boundary, acknowledged-baseline delta snapshots, server input sanity anomaly detection,
    client prediction reconciliation (`replication.rs`), deterministic Rollback (`RollbackSession` +
    `DesyncReport`), Lockstep (`LockstepSession`), bounded lag-compensation `RewindBuffer`,
    MMO-lite `ShardRouter` + single-use audience-bound `ShardHandoffToken` (`modes.rs`),
    deterministic hostile-input parser fuzz harness + multi-bot soak + deployment preflight
    (`hardening.rs`), bounded privacy-redacted multiplayer replay evidence bundles + exact
    first-divergent-tick bisection + optional game-owned `IntegrityHook` seam (`replay_evidence.rs`),
    per-game diversified `SchemaManifest` + fail-closed authorized packet inspector
    (`schema_manifest.rs`), zero-config local `Play ×2` QUIC loopback smoke check via `PinnedInviteCode` (3 synthetic entities; it does not launch two playable Studio windows)
    (`play_x2.rs`), transport-agnostic `DedicatedServerHost` + scrapeable OpenMetrics/Prometheus
    text & JSON metrics snapshot (`dedicated.rs`, zero phone-home; see
    [Dedicated host sessions](#dedicated-host-sessions); its simulation is still a built-in 2D
    movement harness, see [Known gaps](#known-gaps)), plus the playable `coop_relay`
    browser demo, which runs its server and both clients in one page over `SimulatedLink`, verified
    on real Chromium WebGPU and WebGL2.

## Native QUIC key exchange

The native client and server pass the same explicit AWS-LC provider to rustls.
They prefer [X25519MLKEM768](https://docs.rs/rustls/0.23.46/rustls/crypto/aws_lc_rs/kx_group/static.X25519MLKEM768.html)
and also accept X25519. The negotiated group depends on what both peers offer.
The hybrid protects key exchange only. Patina still signs development certificates
with classical ECDSA P-256, verifies the TLS 1.3 handshake signature and requires
the native client's SHA-256 certificate pin. A failed pin check still fails the connection.
Browser WebTransport uses browser TLS. The WebSocket fallback has separate security
requirements. Native builds with `quic` need a C toolchain for AWS-LC.
Studio and `patina-mcp` enable it on desktop, including when building the
download bundle from source. The current native client requires a certificate
pin. Web PKI validation for production clients is planned.

The native CI job runs `cargo test --locked -p engine_net --features test-hooks --lib pinned_` to verify
the actual negotiated groups through Quinn's test instrumentation. This checks
the default pair, clients restricted to either group and a classical-only server.
Keep `test-hooks` out of production builds. In the [browser checks](#measured-foundation-numbers-homebase-linux-x86_64),
set `PATINA_EXPECT_WEBTRANSPORT_KX=X25519MLKEM768` to require that group on each
of the three echo sessions. Without that setting the test accepts either supported
group and records what the server observed.

### Loopback cost

Linux x86-64, Ryzen 7 9700X, Rust 1.98.1 release builds on a shared host. Both
builds include main at `723a9a6`. The control adds just the measurement tests from
`c39a75a` to that revision. Each column gives the median, p95 and p99 pooled across
the runs. Times are in microseconds. These are local measurements on the `codex-quic-hybrid` branch before it merged.

| Measurement | Ring | AWS-LC with hybrid |
|---|---:|---:|
| Fresh client ready (µs) | 661 / 1,994 / 3,535 | 764 / 2,585 / 3,373 |
| Setup traffic, both directions (bytes) | 15,587 / 15,617 / 15,623 | 17,987 / 18,017 / 18,023 |
| One unreliable input (µs) | 7.805 / 13.936 / 35.717 | 7.884 / 15.409 / 38.602 |
| One input, sent UDP payload (bytes) | 54 / 54 / 64 | 54 / 54 / 64 |
| Burst of 64, average µs per input | 0.422 / 0.770 / 1.271 | 0.424 / 0.884 / 5.818 |

Each build opened 200 fresh connections. Ready time includes adapter and thread
startup. The client counted UDP payload through 50 ms of quiet after connection,
including QUIC acknowledgements, tickets and MTU probes. This measures setup
traffic beyond the TLS handshake. Median setup grew by 2,400 bytes and two UDP
datagrams. The steady-state test timed send through validated server receipt
of 40,000 individual 25-byte movement frames and 40,000 bursts per build.
Burst timings divide total delivery time by 64. Both builds sent a median 54 bytes per individual input
and 28.81 bytes per input in a burst. The hybrid run had higher pooled p95 and p99
delivery times, particularly for bursts. Median delivery times differed by less than
0.1 µs. The tail varied widely across blocks. These measurements leave steady-state
latency non-regression unproven, especially under load.

A repeat with the two executables in reverse order measured 10.530 µs (Ring)
and 11.802 µs (hybrid) median single delivery. Burst p99 rose to 30.670 and
30.669 µs per input respectively. A control passing the identical hybrid
executable as both arguments measured 30.357 and 24.641 µs at burst p99.
Each repeat also used 40 blocks. The shared host produced substantial timing
variation even with identical code. Repeat on isolated hardware before drawing
a conclusion about the provider's effect on tail latency.

In a separate 150 s FPS game on the loopback relay, all 12 bots resumed their
original player after a 15 s outage. First state arrived 2,186–2,419 ms after
restoration. Across 94,311 consecutive state intervals within sessions, p95
and p99 were both 34 ms, the same as in the earlier Ring run on the resume
branch. The relay adds seeded loss and jitter. Real packet arrival order varies
and the two runs used different revisions, so this is a gameplay check only.

For the control, apply just the two Rust files from the diff of `c39a75a`
to `723a9a6`. Build each revision with
`cargo test --locked --release -p engine_net --features quic --lib --no-run`
and keep the printed test executables as `target/before` and `target/after`.
Run the following from the newer checkout with no competing builds. Select
three separate physical cores for the poller, server and client on Linux.
The script alternates both test orders and prints every run and the aggregate.

```sh
python3 tools/net_verify/quic_cost.py target/before target/after --case connect --blocks 2
python3 tools/net_verify/quic_cost.py target/before target/after --case inputs --blocks 40 --cores 3 4 5
```

### Packet encryption CPU cost

The standalone `tools/net_verify/packet_cost` package enables both providers in its
own Cargo workspace. The engine graph still selects AWS-LC alone for TLS.
Run from the repository root with the shared build directory.

```sh
mkdir -p target
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --release --manifest-path tools/net_verify/packet_cost/Cargo.toml >target/packet-cost.csv
```

A single thread uses the rustls QUIC packet API to seal and open a 54-byte
application-shaped packet with AES-256-GCM. It uses 10 bytes of associated header
data, 28 bytes of payload and a 16-byte tag. Each provider gets disposable
synthetic keys before timing. The measurement excludes key exchange, header
masking, sockets and I/O threads. Both providers run twice per block, alternating
the order between blocks. After 32 warmup blocks, each provider runs 2,000
batches of 512 pairs. The CSV records mean nanoseconds per seal plus open within
each batch. The percentiles below describe those batch averages.

| Ryzen 7 9700X, Linux, Rust 1.98.1 release | Median ns | p95 ns | p99 ns |
|---|---:|---:|---:|
| Ring 0.17.14 | 156.307 | 198.789 | 211.781 |
| AWS-LC via aws-lc-rs 1.20.0 | 153.567 | 246.123 | 256.318 |

AWS-LC had a slightly lower median and higher p95 and p99. The project accepted
that measured CPU cost for hybrid key exchange. These figures do not establish
latency parity. End-to-end tail latency still needs isolated hardware.

## Dedicated host sessions

`DedicatedServerHost` admits players only through the session handshake in `session.rs`:

1. A transport connection registers a session. Nothing spawns, and input before the handshake is
   dropped (`sessions.dropped_pre_active`).
2. `ClientHello` must match the protocol version, schema hash, content hash and mode exactly. A
   plaintext connection is refused unless the preset sets `allow_unencrypted_transport`. Each
   peer is judged by its own path (`TransportAdapter::peer_security`), so a plaintext WebSocket
   fallback peer is refused even when QUIC on the same host is encrypted.
3. The ticket goes to the game's `Authenticator` (`with_authenticator`). The default,
   `AllowAllLocalAuth`, admits everyone and is for local development only.
4. The game's simulation places the player (`DedicatedSimHook::admit`). `Welcome` carries the
   player ID, the entity it controls if it has one, the replication epoch and a single-use
   resume secret. A full server, an already-connected player, or a refusal from the simulation
   (the built-in one refuses when entity IDs run out) refuse the player instead. Resume secrets
   and server nonces are HMAC-SHA256 values keyed with 32 bytes of OS randomness per host
   (`ServerSessionManager::with_secret_key`), so a client cannot derive another player's secret
   from the session IDs and clock it sees. A native host that gets no OS randomness fails
   closed: it refuses every connection, `refusal_reason()` says why, and `patina-net-server`
   exits at startup. `ServerSessionManager::new` keeps a fixed key for deterministic
   simulations only.
5. Inputs then arrive as sequenced `InputFrame`s through a replay window. Snapshots go out as
   `StateDelta` messages stamped with the epoch and a sequence number, which the client checks.

A connected peer has `ServerPolicy::handshake_timeout_ms` (5 s by default) to be welcomed. The
host then disconnects it with "session handshake timed out", so idle connections cannot hold the
transport's slots and lock players out.

A refused peer gets a `Reject` and is disconnected with the reason
`rejected: <code>: <detail>`, because some transports drop unsent data when they close.

To rejoin as the same player, use `SessionClient::resuming` with the secret from the latest
`Welcome`. The dedicated host starts `ServerPolicy::resume_ttl_ms` (120 s by default) when
it observes the transport disconnect. Time spent playing does not count against that window.
Custom hosts should pass the disconnect time to `ServerSessionManager::on_disconnected_at`.
The untimed `on_disconnected` uses the last message time for that peer.

The server keeps up to 4,096 pending resumes. If all records are still live after expiry
cleanup, the next disconnected player gets no resume slot. The server keeps the existing
windows and increments `resume_capacity_drops` in its JSON metrics
(`patina_net_resume_capacity_drops_total` in Prometheus). This counter has no player or
token labels. Duplicate disconnects and disabled resume windows do not increment it.

A successful resume keeps the player and
session IDs, increments the replication epoch and issues a new single-use secret. The game
admits the player again and decides what happens to their avatar. A secret for a still-active
peer, a peer removed by the host's integrity hook, or an expired or consumed resume returns
`ResumeInvalid`. A refused placement leaves the original deadline in force.

### Repeated admissions in the built-in simulation

Each successful reconnect gets a fresh avatar. The built-in host skips IDs already in
the world, including those added by the game. IDs 1–86 keep the original row at 24 px
intervals. Higher IDs use a 100 × 100 grid off that row. The host skips occupied avatar
positions there and keeps both axes within ±2,000 px. Previously avatar 87 appeared
at 2,064 px on the server but 2,048 px on the client. Moving right could move it left
on the server. The host now places the avatar and its observer at the same representable
point. An exhausted ID space or full grid returns `ServerFull`.

The `resume_churn` integration test takes one player through 86 consecutive resumes
in process. At each admission it compares the server to a decoded snapshot before
and after moving right. All 695 ticks replay on native and wasm32-wasip1 with
canonical digest `905bcf570e10b715…`. This tests admission and replication independently
of real network timing.

New journals identify the built-in simulation as `patina.builtin_move2d.v2`.
`verify_and_bisect_replay` selects the recorded rules automatically, including the
original placement for v1 recordings. If calling `verify_and_bisect_replay_with`,
select the built-in hook with `BuiltInMoveSim::for_replay_id(&journal.sim_id)`.
Unknown IDs still require the game's hook. The simulation ID contributes to the
bundle digest. The journal, checkpoint and network formats are unchanged. The v1
fixture in `crates/engine_net/tests/data/builtin_move_v1_late_join.json` came from
`aa94370` after 86 joins and removals, with join 87 recorded as the only frame.

Clients use `SessionClient` over any transport: it sends `ClientHello` when the transport
connects, finishes the handshake, and reports `Welcomed`, `Rejected`, `State` and
`Disconnected` events. `patina-net-server` prints what clients need in its ready line: `session`
(protocol version, schema and content hashes as 16-digit hex strings, mode ID). It also prints
`authenticator` and `allow_unencrypted`. The server sets the latter only for a loopback WebSocket fallback.

### Standalone server tickets

Without `--ticket-file`, the standalone server reports `allow_all_local_dev` and accepts
every ticket. For a private roster, pass the path to a local file when starting the server.
The ready line then reports `"authenticator": "ticket_file"`. For a loopback check, run

```sh
patina-net-server --bind 127.0.0.1:0 --dev-loopback-cert --ticket-file "$TICKET_FILE"
```

Use disposable tickets with the built-in loopback test certificate. Its key is public.
For other hosts supply your own certificate and key. Ticket mode supports QUIC and
WebTransport. It refuses `--ws-fallback-bind` because that listener receives plaintext,
including when a TLS proxy is configured. If you also use `--export-replay`, choose a new
output path. Ticket mode refuses to overwrite any existing file.

Use one line per player, with a single tab between the two fields.

| Field | Format |
| --- | --- |
| Player ID | Nonzero decimal `u64`, with no sign or leading zeros |
| Ticket | Hex digits in pairs, either case, encoding 16 to 4,096 bytes |

Use UTF-8 with LF or CRLF line endings. The final line ending is optional. The file must
be a regular file of at most 1 MiB with 1 to 1,024 entries. Missing files, malformed rows,
blank lines, duplicate IDs or duplicate decoded tickets stop startup before any listener
opens. The server reads the file once. Restart to apply changes.

Generate a separate unpredictable random ticket of at least 16 bytes for each player. A shorter ticket stops startup, naming its line but not the ticket. Protect the file as a
secret outside the project and version control. Deliver each player’s bytes privately.
Pass the decoded bytes to `SessionClient::new`. The text representation belongs only in
the operator file. The server keeps SHA-256 digests and compares every entry with
`subtle`’s constant-time comparison. Empty and unknown tickets get the same refusal.
The existing session codec rejects tickets over 4 KiB before transmission.

The ticket is reusable by anyone holding it. A new connection with a listed ticket gets
that player’s configured ID. The server still rejects a second active connection for the
same ID. Resume uses the existing single-use secret and rotates it on success. Games that
need expiry, live revocation or their own account policy can embed `DedicatedServerHost`
and supply an `Authenticator`. This is a server startup option like certificate paths.
Studio and MCP run an in-process server check and do not launch or configure this binary.
Studio-hosted sessions do not issue server tickets, and no MCP result contains ticket material.

### Checking QUIC resume on Linux loopback

Run this from the repository root with a new output directory.

```sh
cargo build --locked --release -p engine_net --features quic --bin patina-net-server --example net_soak
python3 tools/net_verify/resume_loopback.py target/resume-trial
```

The driver starts an FPS server and 12 bots on ephemeral localhost ports. A userspace UDP
relay draws 1% loss and 10–30 ms delay per direction with seed 3073, then drops both
directions from second 125 through second 140. This ages the original welcome past the
120-second window before the outage. Scheduling and arrival order vary across runs.

`net_soak --join-events` adds the welcome and first received state for each connection to
the usual JSON lines. The driver checks the same player came back using a resume, received
new state and sent input before the client run ended. In `report.json`, `state_tick` is the
server tick of the first state received after rejoining. It must fall within the retained
replay, at or after that player’s new join and before that peer leaves.
`welcome_ms` and `state_ms` measure from the scheduled restoration using the client
clock, which starts just after the relay clock.
Allow for process startup and the 60 Hz polling interval. The ordinary `welcome_ms` tally
instead measures from the most recent connection attempt.

The driver stops the dedicated host after 150 seconds, verifies its retained journal
with `net_soak --verify-replay` and checks it covers pre-outage inputs, disconnects,
the returning players and their new inputs. The journal holds at most 2,048 frames.
The first retained tick can advance as the journal fills. From there the driver requires
every tick in order, including quiet ticks during the outage.

The separate `resume_adverse` test advances simulated time on a seeded BadMobile link
to deliver a ticket 1 ms before expiry and exactly at expiry. The `quic_resume_replay`
test removes an accepted move to check the verifier reports the first divergent tick.

A second `resume_adverse` case disconnects the same player twice. The host rejects
the first, already used secret before its original expiry and accepts the rotated
one 1 ms before the new deadline. The test checks movement and a health edit for
each of the three avatars. It verifies all 262 journal frames, then removes the
last edit and checks that replay diverges at that tick. Only the simulated link
clock jumps across the outages.

A third case lets the original join roll out of the journal, then steps the server through
900 offline ticks. It checks the empty world’s checksum on every offline tick and compares
the first snapshot acknowledging movement on each connection with the recorded checksum
at that tick. Run `cargo test --locked -p engine_net --test resume_adverse`.

### Beacon Pair

[Beacon Pair](../crates/engine/examples/beacon_pair.rs)
runs a Patina game in each of two browser windows. Both join the same local dedicated server.
Build with the matching wasm-bindgen CLI and launch with Node from the repository root.

```sh
cargo build --locked -p engine_net --features quic --bin patina-net-server
cargo build --locked -p engine --example beacon_pair --no-default-features --features net,render,input --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir target/beacon-pair target/wasm32-unknown-unknown/debug/examples/beacon_pair.wasm
node tools/net_verify/beacon_pair.mjs target/debug/patina-net-server target/beacon-pair play
```

Open the printed URL in two visible windows. Click a board to focus it. The white pointer marks
your robot. Tap an arrow once per tile, waiting for each move to finish. Land the teal robot on
the upper left pad and the coral robot on the lower right pad. The diamond turns gold while both
occupy their pads. Stop with Ctrl+C and restart the launcher for a fresh pair.

The game sends movement inputs through `SessionClient`. Patina sprites, the local pointer and
the shared win condition use the server's replicated positions. The server runs its built-in
movement simulation. The pads and beacon are visual rules in the game. The launcher binds only
to loopback with a pinned development certificate and no game authentication. `FallbackClient`
tries WebTransport first and can fall back to unencrypted local WebSocket after three seconds.
The console reports the selected path. The example assumes two players and a local connection.
Lost inputs can shorten a move.

With Playwright Chromium installed, point `PATINA_PLAYWRIGHT_ROOT` at the directory containing
`node_modules/playwright`. Replace `play` with `webgpu` and then `webgl2` for the two-window test.
Set `PATINA_SOFTWARE_GPU=1` for software adapters. Each run checks both WebTransport joins,
the selected rendering backend in both windows, two active peers in server metrics, and the
presented canvas pixels after each key press. Screenshots go to `target/beacon-proof`. The
separate `browser_session.mjs` probe exercises the dropped-UDP fallback.

### Running your game's simulation (`DedicatedSimHook`)

`DedicatedServerHost::new` runs the built-in 2D movement simulation (`BuiltInMoveSim`,
`MoveInput2d`). A game runs its own with `DedicatedServerHost::with_sim(name, preset, sim)`,
where `sim` implements `DedicatedSimHook`:

- `sim_id`: a stable name of 1-64 bytes of `[a-z0-9._-]`, such as `"mygame.arena.v3"`. Change
  it when old journals can no longer replay.
- `admit` and `remove`: a player joins or leaves. `admit` returns the entity the player
  controls, if any, or an `AssignRefusal`.
- `apply_input`: one accepted input payload, at most 4,096 bytes, in the game's own encoding.
  Return `Ignored` for one the game discards; only `Applied` inputs are recorded. Report cheating
  as `AnomalyEvent`s: the host passes them to the `IntegrityHook`, which can refuse the player.
- `step_tick`, `snapshot_for` (the bytes each player is sent, wrapped in a `StateDelta`), and
  `state_checksum`.
- `capture_checkpoint` and `restore_checkpoint`: the whole state as bytes, at most 256 KiB.
  Restoring a checkpoint and replaying the same calls must give the same checksums, so the state
  must not depend on wall-clock time, allocation order or hash-map iteration order.

Each tick the host polls the transport, admits and removes players, applies the tick's inputs
sorted by peer, input tick and arrival (so UDP reordering does not change the outcome), refuses
players whose inputs the integrity hook rejects, steps, and sends snapshots. Change the world
outside of inputs, such as spawning a pickup or taking over a player from another shard, with
`host.edit_sim(|sim| ...)`, so the journal records the state after the change.

The host starts a version 3 `NetReplayJournal` with a simulation ID and an initial checkpoint.
Each frame holds the joins, inputs, leaves and edits in order, followed by the tick checksum.
Recording the first `Patch` event advances the recording to version 4. The reader accepts
versions 1 to 4 and refuses newer ones. Recordings are evidence of one run
and are never rewritten by project upgrades.

For `edit_sim` the host captures the checkpoint before and after the edit. A patch stores changed
byte ranges and can move an unchanged suffix after an insertion or deletion. If a full restore
is as small or smaller, the host keeps it. Game hooks need to reproduce the same checkpoint bytes
at the same point in the event stream. During replay, the verifier applies each patch to a fresh
capture at that point and checks the resulting SHA-256 before restoring it. A malformed range
or a mismatched result stops verification. Capturing and comparing large checkpoints still takes
time even for a one-byte edit.

Replacing one entity in the built-in simulation can shift thousands of sorted records
without changing checkpoint size. If the direct edit would overflow the frame, the host
tries two version 4 patches. The first removes the departing entity in a temporary
simulation. The second restores the final state.
Both patches must fit in the remaining frame budget, including their event overhead.
There is no simulation tick between them. The host keeps the normal restart rule
when the pair cannot fit. It never synthesizes this intermediate state for a custom
game or removes a player-controlled avatar to construct it.

Use `verify_and_bisect_replay_with(&journal, &mut sim)` with a fresh simulation to locate the
first tick whose checksum differs. `verify_and_bisect_replay` supports the built-in simulation
and legacy formats 1 and 2. It reports a custom game's journal as `unverifiable` without that
game's simulation. Never put private data in inputs or checkpoints.

### Replay coverage and recovery

Each replay segment keeps up to `max_frames` ticks (2,048 by default) and up to 16 MiB of
event costs. Normal eviction drops the oldest ticks through a checkpoint every
`max_frames / 32` ticks (clamped to 1–64) as needed. It does not increment the gap count.
The active checkpoint ring has a 4 MiB budget. The server holds at most one earlier
nonempty segment without its eviction checkpoints. That segment has its own frame and
event limits. A second replacement before collection increments `displaced_segments`.

- If events exceed 64 KiB in one tick, the host omits that tick and starts a new segment
  at the checkpoint **after** it. The next tick is the first replayable one. Earlier
  frames stay available through `take_previous_journal()`. Verify each segment on its
  own. Never splice across a gap.
- If a checkpoint fails, including when it exceeds 256 KiB, recording pauses. Play
  continues and the last good window stays intact. The host retries on a checkpoint
  boundary or at the end of a tick with a new edit while paused. A successful capture
  clears `journal_error()` and starts a fresh window on the following tick. A world
  that never fits again cannot resume. The built-in simulation checks the size before
  constructing checkpoint bytes. Custom simulations must also bound their own captures.
- Read `journal_status()` or the `journal` object in `/metrics.json` for active and
  previous tick bounds, pause state, missed tick count, number of gaps, latest gap
  bounds, event overflows, checkpoint failures and displaced segments.
  `journal_restarts()` counts successful new starts after a gap. Prometheus exposes
  `patina_net_journal_paused`, `patina_net_journal_missed_ticks_total` and related
  counters. MCP's `net_preset` operation `dedicated_metrics` reports coverage for
  the dedicated-server smoke run.

`patina-net-server --export-replay` writes only the current segment at shutdown.
If recording is paused, empty or missing the last completed tick, `journal_for_export()`
returns `replay_not_current`. The binary exits with `ExitCode::FAILURE` before opening
the destination, preserving any existing replay. Only an embedding host can collect
the previous segment with `take_previous_journal()`.

At shutdown, a pause, missed tick, checkpoint failure or event overflow produces a
`patina_replay_coverage_warning` JSON line on stderr, even without an export request.
An export request also triggers this warning if either the first or final tick is
missing, including after normal eviction. Check `ticks_completed` and
`journal` in the warning. If writing the warning fails, shutdown returns an error
before opening the destination. A current suffix can export successfully once the
warning is written. Verification covers only the retained ticks.

The binary runs the built-in movement simulation and exposes no world-edit command.
The [shutdown tests](../crates/engine_net/src/bin/native/shutdown_tests.rs) call the
binary's export function directly with hosts edited through `edit_sim` to force
overflow and recovery. They do not induce those failures in a running CLI process.

Coverage counters stay outside the journal and its digest. Metrics omit game error text
and payloads. Loading still refuses bundles over 32 MiB, legacy rosters mixed with simulation
events, patches before version 4, an invalid `sim_id`, and inputs, checkpoints or ticks over
their caps.

### Falling back when UDP is blocked

`FallbackClient<P, F>` is a client transport that tries a primary transport first (WebTransport
in a browser, QUIC natively). It switches to a fallback (the WebSocket adapter) when the primary
fails before connecting, or has not connected within a deadline
(`DEFAULT_PRIMARY_CONNECT_DEADLINE_MS`, 3 s). The deadline covers networks that drop UDP
silently, where the handshake would otherwise hang. `SessionClient` runs over it unchanged:
the primary's failure is never reported, only the connection that worked. `using_fallback()`,
`fallback_reason()` and `fallback_after_ms()` say what happened. Once a transport has connected,
its disconnects are reported normally, and reconnecting is the game's decision. Natively, give it
`QuicClientAdapter::connect_nonblocking`: it returns at once and reports the handshake from
`poll`, while `QuicClientAdapter::connect` blocks for up to its 5 s handshake timeout, past the
deadline.

```rust
use engine_net::{FallbackClient, SessionClient, DEFAULT_PRIMARY_CONNECT_DEADLINE_MS};

let client = FallbackClient::new(
    WebTransportAdapter::connect(wt_config),
    move || WsFallbackAdapter::connect(PeerId(1), ws_config),
    DEFAULT_PRIMARY_CONNECT_DEADLINE_MS,
);
```

The server must allow the fallback's security: a plaintext `ws://` fallback needs
`allow_unencrypted_transport`, which `patina-net-server` sets only for a loopback fallback.
In production, put the fallback behind a TLS 1.3 proxy (`wss://`).

## One-Line Presets (Rust, Studio, & MCP Parity)

Choose a preset by game type, then tweak named settings or swap any trait:

```rust
use engine_net::Net;

let coop = Net::coop().players(4).dedicated();
let fps  = Net::fps().players(24).competitive();
let mmo  = Net::mmo().view_radius(120.0).visible_entities(150);
```

- **Studio:** Select the scene in the Inspector and expand **Networking presets & conformance**
  under `scene.properties.network_session` to pick from the 7 plain-English preset cards, inspect
  live structured `NetWarning`s, undo/redo changes, or run the adverse-network conformance check.
  Checks that open sockets or simulate run on a background thread, one at a time, with a
  spinner; Studio keeps drawing until the result appears.
- **MCP:** Call `net_preset` (`op: "list" | "set_preset" | "conformance" | "replication_check" | "modes_check" | "quic_check" | "webtransport_check" | "fallback_check" | "hardening_check" | "preflight" | "replay_evidence_check" | "play_x2" | "pair_status" | "pair" | "listen_check" | "schema_manifest" | "dedicated_metrics"`) or edit
  `scene.properties.network_session` directly via `transaction_apply` (`scene.property.set`),
  `docs_search`, `scene_properties`, `undo`, and `redo`.

## Two-player movement sandbox

With no object selected in the desktop Inspector, expand **Play x2 · movement sandbox**
and choose **Open two clients**. Focus a window and hold WASD or an arrow key to move
its numbered avatar. The ring marks the local player. The other window sees the same
movement. Release the key to pause, or focus the other client to drive it. **Step one tick**
advances both. Esc or closing either client stops the pair. **Undo preview** can reopen it.

This uses two replication clients and the built-in movement simulation in memory.
It opens no game sockets, reads no authored actors and needs no saved network preset.
The separate **Run Play x2 QUIC smoke check** (`play_x2`) still exercises encrypted
loopback with scripted inputs. Use `listen_check` for the scripted listen-server check.
The two windows have been checked on Linux (X11, software Vulkan) only. Windows,
macOS and physical GPUs are untested. The browser build has no sandbox windows.

### Drive the same pair over MCP

Read `net_preset` with `{"op":"pair_status"}` for the command schema and the current
decimal-string preview revision. When Studio shares a map, the agent controls that
map's pair even if the person has switched tabs. Only the active map displays windows.
A standalone MCP session runs the same commands headlessly. The scene revision,
scene undo history and project files stay unchanged.

For example, pass these arguments to `net_preset` in a fresh session with `--execute`.

```json
{
  "op": "pair",
  "expected_revision": "0",
  "dry_run": true,
  "commands": [
    {"op": "start"},
    {"op": "input", "client": 1, "axis": [-127, 0]},
    {"op": "input", "client": 2, "axis": [0, 127]},
    {"op": "step", "ticks": 3}
  ]
}
```

At tick 4 both observers see `[[-576,0],[1536,576]]` in units of 1/64 pixel.
The outer index of `views` selects the observer. The next index selects the avatar.
Set `dry_run` to false to commit. Send the returned revision with the next batch.
Start publishes tick 1. Each input axis ranges from −127 to 127, with positive x
to the right and positive y down. Input persists until changed. Use `[0,0]` to
release it. Only stepping advances the clock after start. Studio steps at 60 Hz
while moving. One step command accepts 1–120 ticks.

A batch of 1–16 commands commits atomically. Send `{"op":"stop"}` to end the pair
or send `{"op":"undo"}` or `{"op":"redo"}` alone in the commands array. Consecutive
step-only batches from one actor share an undo entry. The last 16 accepted batches
appear in `audit`. At 4,096 live undo entries the preview still accepts releases,
stop and history operations. Undo to make room. Closing the map discards this session.

On Linux, build `patina-studio` and `patina-mcp` in the debug profile and run
`python3 tools/net_verify/play_pair.py` from the repository root. The gate uses Xvfb,
XTest, Vulkan and FFmpeg to check both windows, keyboard control, rendered positions,
shared status, stop and undo on a disposable copy of Meadowbrook.

## Bring Your Own Networking (`NET_API_VERSION = 1`)

Four coarse-boundary public traits let games replace any piece without forking Patina (verified in
`crates/engine_net/tests/custom_backend.rs` using only the public API):

- `TransportAdapter` — `poll(now_ms, out)`, `send(peer, lane, bytes)`, `disconnect`, `security`, `stats`
- `SimulationMode` — tick-batch authority strategy (`accept_input`, `step_tick`)
- `NetCodec<T>` — bounded `encode` / `decode` inside engine-enforced `CodecLimits`
- `Authenticator` — game-owned opaque ticket check returning `Result<PlayerId, AuthRefusal>`

## Measured Foundation Numbers (Homebase, Linux x86_64)

Measured with full validation, bounds checking, replay windows, and rate limits enabled
(`cargo test --locked -p engine_net -- --nocapture`, debug-optimized test profile):

- **Input frame wire size (`InputFrame`, 4-byte payload):** `18 bytes` bitpacked
- **Encode + validated decode cost:** `~151 ns/packet` (`0.151 µs/packet`)
- **Authoritative interest-filtered delta snapshots (`run_replication_check`):**
  - Full 4-entity baseline: `113 bytes` -> Single-entity acknowledged delta: `50 bytes` (`-55.8%`)
  - Full spatial + owner + team interest filter + delta diff + bitpack encode + validated decode:
    `~735 ns/client` (`0.735 µs/client`)
  - Negative wire check: `OwnerOnly`, other-team `TeamOnly`, and out-of-radius entities are
    provably absent from the peer's wire bytes; hostile unowned/out-of-bounds/spam inputs are
    clamped and recorded as structured `AnomalyEvent`s; client prediction reconciles server blocks
    deterministically on both 64-bit native and `wasm32-wasip1`.
- **Conformance suite (`run_conformance_profile`):** PASS across `InProcess`, `Lan`,
  `WifiJitter`, `BadMobile`, and `DegradedWebSocket` on both 64-bit native and `wasm32-wasip1`
  (verifying plaintext transport refusal, auth hook refusal, schema mismatch rejection, pre-active
  datagram drops, malformed packet shedding, duplicate replay dropping, flood rate-limiting, and
  single-use resume-token rotation), plus live native TCP `WsFallbackAdapter` roundtrip.
- **Deterministic modes & MMO shard seams (`run_modes_check`):**
  - 16-tick two-peer Rollback with 4-frame network delay (max 5-frame resimulation, SHA-256 checksum
    verified + lying-peer `DesyncReport`): `~125 µs` native x86_64 / `~165 µs` `wasm32-wasip1`,
    bit-identical SHA-256 canonical digest `d67c46d15956066b…` across native and WASI.
  - Lockstep command-turn canonical sort + checksum parity, `RewindBuffer` 200 ms abuse clamp,
    and `ShardRouter` audience-bound single-use `ShardHandoffToken` + overload join-refusal shedding.
- **Playable browser proof (`coop_relay`):** `905.6 KB (0.884 MB)` release Brotli Wasm, PASS on
  both real Chromium **WebGPU** (`swiftshader`) and **WebGL2** (`ANGLE`), proving live replicated
  movement over `SimulatedLink(WifiJitter)`, server-enforced `OwnerOnly` off-wire interest
  isolation, and live in-browser Wasm execution of `run_modes_check()`.
- **Native encrypted QUIC TLS 1.3 loopback (`run_quic_loopback_check` / `quic_conformance`):**
  - ALPN `patina-1`, TLS 1.3 only (`0-RTT` strictly disabled), constant-time SHA-256 leaf pin
    verification (wrong pin fails closed).
  - Live localhost UDP handshake: `< 1 ms`; `100/100` encrypted RFC 9221 datagrams (`64 B` payload)
    + `4/4` reliable QUIC streams delivered end-to-end at **`~10.7 µs/packet`** (`10,663 ns/pkt`)
    including OS UDP loopback, TLS 1.3 AEAD, and quarantined I/O thread boundary.
  - Verified live authoritative `ReplicationServer` <-> `ReplicationClient` (`MoveInput2d` +
    interest-filtered `SnapshotDelta`) over real encrypted UDP QUIC TLS 1.3.
- **Hostile-input parser fuzzing & 12-bot adverse-network soak (`run_hardening_check`):**
  - Deterministic parser fuzzer (empty, all-0xFF, 68 KiB bombs, truncations, trailing bytes,
    bit-flips across `SessionMessage`, `SnapshotDelta`, `MoveInput2d`, `BitReader`, pins, URLs):
    `1,324/1,564` hostile cases rejected cleanly with **0 panics** at **`92 ns/case` native x86_64**
    / **`103 ns/case` `wasm32-wasip1`**.
  - 12-bot × 120-tick (about 2 s) in-process `WifiJitter` soak (11 honest bots + 1
    flooding/spoofing hostile bot). This is a hardening check, not the multi-hour socket soak the
    networking plan requires:
    - Server tick time (with rate limits, validation, interest filtering, & delta encoding ON):
      **`p50 = 11 µs`, `p95 = 22 µs`, `p99 = 28 µs`** native x86_64 (`20/35/35 µs` `wasm32-wasip1`)
    - Average egress: **`69 B/bot/tick`** (`~33.1 kbit/s` @ 60 Hz)
    - Security & isolation (bit-identical native & WASI): **`11/11` honest bots converged** (zero
      starvation), **`239` hostile anomalies caught**, **`1,238` flood packets rate-limited**,
      baseline & anomaly caps strictly held.
- **3-hour two-namespace netem soak (`tools/net_verify/netem_soak.sh`, 2026-12-11, Homebase x86_64):**
  12 QUIC + 4 WebSocket bots against `patina-net-server` (`fps` preset), cycling clean,
  broadband, wifi, mobile, bad and a 15 s outage, 10 minutes each:
  - Server tick **p50/p95/p99 = 118/259/369 µs**, 0 anomalies, journal replay verified.
  - QUIC state delay p99: clean 169 ms, broadband 406 ms, wifi 333 ms, mobile 783 ms, bad 3.7 s.
  - WebSocket bots never dropped; after an outage the server still sends the backlog (p99 13.6 s).
  - **Slow QUIC rejoin, found here and fixed:** QUIC bots took from about 2 minutes to over 20
    minutes to rejoin after an outage, while their reconnects closed about once a second. A
    refused handshake (here, a resume whose single-use secret was spent or expired) never
    reached a QUIC client: the server queued `Reject`, then closed at once, and the close
    discarded the unsent `Reject`, while the client dropped the close reason. The client kept
    retrying the refused resume. Now the server waits (at most 1 s) for queued reliable
    messages to be acknowledged before closing, the QUIC client reports the server's close
    reason, and `SessionClient` turns a "rejected: <code>" close reason into `Rejected`. Test:
    `tests/quic_refused_resume.rs`. A netem re-run needs separate approval. The [hybrid QUIC soak plan](netem-soak.md) replaces the old positional shell arguments. Its default prints the fixed plan offline.
- **Multiplayer replay evidence, desync bisection, & integrity seam (`run_replay_evidence_check`):**
  - 30-tick 2-player privacy-redacted version 2 `NetReplayJournal` with embedded per-tick
    telemetry: `10,013 B` JSON bundle, bit-identical SHA-256 `bundle_digest`
    **`1ea1453fb273de5d…`** on both 64-bit native and `wasm32-wasip1`, clean replay 30/30
    verified, tampered tick-18 bisected cleanly to `first_divergent_tick = Some(18)`, and optional
    game-owned `IntegrityHook` seam verified (`NoOpIntegrityHook` default +
    `ReplayReviewIntegrityHook` flagging/refusal + 4 KiB payload cap).
  - The version 3 reference journal, for a 30-tick match of the built-in
    simulation with two joins, a world edit and a leave: `11,048 B` JSON, digest
    **`aa4d26d5b4ae6d83…`** on native and `wasm32-wasip1` (`sim_*` fields of the report), clean
    replay 30/30, tampered tick 18 bisected to `Some(18)`. Studio shows it as a second line under
    **Replay Evidence**.
  - Version 4 on Homebase (AMD Ryzen 7 9700X, release). One position edit
    per tick on 1,800 entities cost **220/384/394 µs p50/p95/p99** in `edit_sim` across
    512 samples after 32 warm-up ticks (2026-12-15; a rerun at merge measured 212/240/259 µs). The edit cost 164 bytes against the event budget.
    All 544 frames replayed. This measures recording the edit, excluding the server step
    and network I/O. Reproduce with `cargo test --release -p engine_net --lib large_world_edit_cost -- --ignored --nocapture`.
  - In the 24-tick regression with a player sending input, version 3 restarted every tick
    on a 68,422-byte starting checkpoint. The patched journal kept all 24 frames with
    zero restarts. Native and wasm32-wasip1 produced identical 101,437-byte JSON and
    canonical digest `85c0ecf1e9d27e53…` with the v2 simulation (`76f533cc2ca6ebad…` under v1).
  - The same release test also replaces an entity
    from alternating ends of a 3,200-entity world. On the Ryzen 7 9700X, the edit
    took 1,163/1,306/1,385 µs (p50/p95/p99 over 512 samples after 32 warmups).
    The first pair of patches cost 400 bytes including overhead. The original
    sparse edit took 242/299/358 µs in that run. Both 544-tick journals verified
    without a restart. This measures recording the edit, excluding the host step.
  - Recording cost (Homebase, Ryzen 7 9700X, release, `v3_journal_cost`): with 64 players each
    sending an input every tick and 1,024 entities, a host step takes about 2.0 ms at p50 with
    recording on or off, before and after the 2,048-frame cap; the difference is within
    run-to-run noise. With 128 players, about 3.6 ms either way, and the 16 MiB event budget
    keeps the newest 1,600 ticks (15.6 MB of JSON). The checkpoint is 41,942 B and 44,950 B.
    A repeat with gap reporting enabled on the Ryzen 7 9700X (128 players, 4,096 ticks,
    two trials) recorded all 257 opening events in 64,016 bytes with no gaps. After tick
    2,048 the two p50/p95/p99 measurements were 3,625/3,794/3,975 and 3,689/3,895/4,134 µs
    with recording, and 3,561/3,634/3,690 and 3,570/3,909/4,604 µs without. These are
    shared-machine measurements of steady recording and eviction. They do not time an outage.
- **Zero-config local `Play ×2` & versioned `SchemaManifest` (`run_play_x2_session`):**
  - Mints `patina-invite://1/<addr>/localhost/<sha256>` (`pin 2ec5-5a5c`), connects Host Client 1 +
    Guest Client 2 over real encrypted **Native QUIC (TLS 1.3 / ALPN `patina-1`)**, replicates
    Hero 1 (`x = 768 q64` = `+12.0 px`) identically to both clients while isolating `OwnerOnly`
    secrets off Client 2's wire, inspects the live `98 B` snapshot packet via matching
    `SchemaManifest`, and proves mismatched `schema_hash` fails closed.
- **Dedicated server host, CLI binary (`patina-net-server`), & OpenMetrics/Prometheus export:**
  - Live encrypted **Native QUIC (TLS 1.3)** dedicated server (`run_dedicated_server_smoke`):
    `p50/p95/p99 = 7/10/10 µs` per authoritative tick (`1/3/3 µs` on WASI LAN sim),
    `replay_verified = true`, clean scrapeable Prometheus text (`patina_net_active_peers`,
    `patina_net_tick_us`, `patina_net_bytes_*`, `patina_net_rate_limited_packets_total`,
    `patina_net_anomalies_total`) with zero phone-home.
  - Standalone headless binary `patina-net-server` (`cargo run --locked -p engine_net --features quic --bin patina-net-server -- --bind 127.0.0.1:0 --metrics-bind 127.0.0.1:0 --preset coop --dev-loopback-cert --max-ticks 120 --export-replay /tmp/match.replay.json`) verified end-to-end as a live separate OS process (`tests/dedicated_subprocess.rs`): real encrypted QUIC client connection via pinned invite URI, live HTTP `GET /metrics` & `GET /metrics.json` scrape (`404` on unknown routes, loopback-only guard by default), and exported `NetReplayJournal` passing `verify_and_bisect_replay`. On an unbounded run (`--max-ticks 0`), SIGINT or Unix SIGTERM stops the server and applies the same [export checks](#replay-coverage-and-recovery). The host writes journal format 3, which records what the simulation was given (see [Running your game's simulation](#running-your-games-simulation-dedicatedsimhook)). Formats 1 and 2 still load and verify.
- **WebTransport loopback check (`run_webtransport_loopback_check`, Studio **Run WebTransport
  check**, MCP `net_preset` `op: "webtransport_check"` with `--execute`):** opens a real HTTP/3
  WebTransport session with a fresh 14-day certificate, round-trips a datagram and a reliable
  message, closes from the server with a reason, and checks that an unknown path gets `404`, a
  refused origin gets `403`, and a native `patina-1` client still connects on the same port.
  The same report checks the WebSocket fallback's origin guard: `ws_refused_origin_status`
  (`403`) and `ws_allowed_origin_status` (`101`).
- **UDP-dropped fallback check (`run_fallback_session_check`, Studio **Run fallback check**,
  MCP `net_preset` `op: "fallback_check"` with `--execute`):** a dedicated host serves QUIC and
  the loopback WebSocket fallback. The client's QUIC goes to a UDP port that never answers, so
  `FallbackClient` switches to the WebSocket path; the player then completes the session
  handshake and its avatar moves. The report gives the fallback reason, the time to `Welcome`,
  the player, its avatar, the peer's transport security and the avatar's first and last x. The
  QUIC client connects without blocking, so the 3 s fallback deadline moves the player on, as
  in browsers; the check takes about 3.6 s. Studio runs it off the UI thread.
- **Browser player on a listen host** (`tools/net_verify/browser_session.mjs --listen`)
  - This loopback test runs a native `ListenServerPlugin` and a browser ECS client. One
    authenticator assigns separate players to the in-memory host and the pinned WebTransport
    connection. The browser uses `NetReplicationPlugin::remote_client` without a fallback.
  - The host moves right and the browser player moves down. The test compares both avatars’
    starting positions and requires both ECS worlds to match the authoritative positions on
    ten distinct, advancing server ticks after movement stops. Each player must arrive
    exactly, at (60, 0) and (24, 60), so a lost move fails. While settling, the host stamps a
    fresh marker into both avatars’ replicated flags on each step, and each browser sample
    must carry the marker the host reported for its tick, so a stale snapshot fails even at
    rest. Each browser gets a fresh listener, certificate and origin allowlist.
  - Build `net_probe` and run `wasm-bindgen` as in the browser transport check below. With
    Chromium and Firefox installed for the repository’s Playwright version, run
    `cargo build --locked -p engine_net --features quic --example net_listen` then
    `node tools/net_verify/browser_session.mjs --listen target/debug/examples/net_listen target/net-probe chromium firefox`.
    Set `PATINA_PLAYWRIGHT_ROOT` to the directory containing `node_modules/playwright` if it
    differs from `target/proxy-browser`. Studio and MCP’s `listen_check` continue to run in memory.
- **Browser players on a dedicated server (`tools/net_verify/browser_session.mjs`), 2026-12-11:**
  - Starts `patina-net-server` with a browser certificate, a WebTransport path and the loopback
    WebSocket fallback, then opens two pages at once in each browser. Each runs Patina's Wasm
    `SessionProbe` (`FallbackClient` + `SessionClient`, in the `net_probe` example).
  - One player reaches the server over WebTransport. The other player's WebTransport URL points
    at a UDP port that swallows every packet, as a network that drops UDP would; it falls back
    to the WebSocket path after the 3 s deadline.
  - Each player must be welcomed with its own avatar and see it move under its inputs. Each must
    also see the other player's avatar, and `/metrics` must count both players at once.
  - Chromium 159 and Firefox 159 passed 3 of 3 runs: the WebTransport player was welcomed in
    about 50 ms, the fallback player in about 3.06 s.
  - Run it with `cargo build -p engine_net --features quic --bin patina-net-server`, the
    `net_probe` build and `wasm-bindgen` steps below, then
    `node tools/net_verify/browser_session.mjs target/debug/patina-net-server target/net-probe`.
- **Browser transport check (`tools/net_verify/browser_transports.mjs`), 2026-12-11:**
  - Drives Patina's own Wasm `WebTransportAdapter` and `WsFallbackAdapter` (the `net_probe`
    example) in Chromium 159 and Firefox 159 against the `net_echo` example server. Pages are
    served from a real HTTP server; Playwright request interception aborts Firefox's
    WebTransport CONNECT.
  - Per browser and transport: 64 reliable messages sent at once all come back in order; all
    four lanes echo, including a 48 KiB reliable message; an oversized datagram is refused;
    a server close reaches the page with its reason; a page close reaches the server exactly
    once. A page from a refused origin is rejected on both transports: the WebTransport CONNECT
    and the WebSocket upgrade both get `403`, and the echo server logs the WebSocket refusal. All six checks passed on
    seven consecutive runs; the last four also asserted burst order.
  - No session keeps browser objects after a server close, a page close, a dropped adapter or a
    refused origin (`open_browser_sessions()`, `open_browser_websockets()`).
  - Read deadlines, with a 400 ms limit: a reliable lane stream idle for 600 ms between messages
    still delivers, and ten streams the server stalls partway through a message (more than the
    eight stream slots) are all cancelled by the browser while the session keeps echoing. The
    stall comes from `net_echo`'s `stall` command, built with the test-only `test-hooks`
    feature.
  - WebSocket reconnect: a client the server drops reports the disconnect and attempt 1, then
    connects again after its 50 ms backoff and echoes on the new session. Disconnecting while
    a 1 s reconnect is pending clears the timer: the page holds nothing afterwards, and the
    server sees no further connection.
  - Run it with `cargo build -p engine_net --features test-hooks --example net_echo`,
    `cargo build -p engine_net --example net_probe --target wasm32-unknown-unknown`,
    `wasm-bindgen --target web --out-dir target/net-probe target/wasm32-unknown-unknown/debug/examples/net_probe.wasm`,
    then `node tools/net_verify/browser_transports.mjs target/debug/examples/net_echo target/net-probe`.
- **Chromium WebTransport failure probe (`tools/net_verify/webtransport_fallback.mjs`):**
  - Page JavaScript, not Patina Wasm. Chromium exposes `WebTransport`; a session to a just-closed
    loopback UDP port fails at once (the port answers with ICMP unreachable), and the page then
    exchanges Patina's 1-byte lane framing with a small Node WebSocket echo server. A firewall that
    silently drops UDP is not covered, and no WebTransport session is ever established.
- **Remote interpolation & live two-shard QUIC border handoff:**
  - `SnapshotInterpolator2d` provides fixed-point `1/64 px` remote entity interpolation across
    bracketing server snapshots with clean underrun clamping & telemetry counting (native & WASI).
  - `tests/shard_handoff_quic.rs` drives two live encrypted **Native QUIC TLS 1.3** shards
    (`ShardId(0)` & `ShardId(1)`), verifying `ShardOwnership::NotOwner` border detection,
    wrong-audience & replay rejection on `ShardHandoffToken`, pinned-invite reconnect, and zero
    position pop after transfer.
- **Cross-transport QUIC + WebSocket fallback multiplexing (`MultiTransportAdapter` & `WsServerAdapter`):**
  - `tests/cross_transport_quic_ws.rs` verifies `WsServerAdapter` refuses non-loopback plaintext
    binds by default (`UnencryptedRefused`), then connects Player 1 over encrypted **Native QUIC
    TLS 1.3** and Player 2 over degraded **WebSocket fallback** to ONE `DedicatedServerHost`,
    proving exact fixed-point cross-transport convergence, off-wire `OwnerOnly` isolation, combined
    Prometheus metrics (`patina_net_active_peers 2`, `degraded = true`), and verified
    `NetReplayJournal` playback. `patina-net-server` exposes this directly via
    `--ws-fallback-bind <addr>`.

## Known gaps

Recorded 2026-12-11. These are the remaining parts of the browser and real-network gate, in the order they are being worked. Progress is tracked in [the handoff](HANDOFF.md).

- Messages on different reliable lanes are not ordered relative to each other; each lane is.
- `cargo deny` reports one new duplicate, `base64` 0.23, pulled in by `web-transport-proto`.
- Version 2's canonical digest omits the starting roster and entities. Version 3 covers the simulation checkpoint and events but omits the impairment profile and frame retention limit. Version 4 includes those header fields too. Older digests stay unchanged.
- [Replay coverage](#replay-coverage-and-recovery) excludes oversized ticks and the interval until a valid checkpoint fits. Continuous evidence through those gaps is unavailable.
- [Standalone server tickets](#standalone-server-tickets) are static. The server does not issue tickets or reload the roster while running.
- Real-network acceptance still requires physical Safari 26.4+ on macOS or iOS, two machines on different networks, and a public HTTPS + HTTP/3 endpoint. Playwright's Linux WebKit build is not Safari.
