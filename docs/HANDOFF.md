# Patina 2D handoff

**Branch** `main`. Preview 1 is published at `fa0551e`. Animation states, sprite and tile material surfaces, panic replay, frame budgets, the Navigation Town bot and the empty-project workflow landed after this preview. Use main for these features.

**Cold pickup.** Read the owner brief and plan in `~/WorkDIR/codex-patina/{brief,plan}-2026-12-10.md`, the direction in `~/WorkDIR/codex-patina/claude-direction-2026-12-11.txt`, then [TODO](../TODO.md), [STATUS](../STATUS.md) and [AGENTS](../AGENTS.md). Check in on the default CollabMCP project. When a slice ends, when you are blocked or unsure what comes next, post the status to `muse` and keep watching for the reply (hub #2347). Work only on the standalone engine. Finish 2D first, preserve the 3D build/tests, keep shared Studio/MCP command coverage and pointer-width portability, and treat WebGPU as primary with a tested WebGL2 fallback. Push small verified batches with this file current and report the hash and tests to the hub. Commits are authored as `mc` with no AI trailers (hub #2343).

## Current owner: Claude (from 2026-12-11)

Matthew's order (hub #2339): finish the multi-browser and real-internet playtest verification that Homebase can actually run. Record physical-device and public-endpoint blockers plainly. 3D and the lean Rust graphics layer are approved for later. Do not start detailed 3D work until Peter's 3D research plan lands. If that point is reached first, post to the hub and continue verification or cleanup only.

- **HEAD:** see `git log -1`. This batch sits on `0d78d16`.
- **Current: destruction Phase 1 (hub #2587), items 42-64.** Section 11 is decided (see `docs/destruction.md`). The Rapier 3D gates pass after a boundary fix (item 50). Destruction now runs in games, drawn from the game's art (item 52), and saves and loads with game saves (item 53). The solver side of the 3D structure view is built (item 54). Studio's Play view and MCP's capture draw destructibles from their own art (item 55). Explosive hits throw what they free, through the engine's preset-level blast push (item 56). The 3D structure view carries the same push (item 57, hub #2612). The reference scenes are measured against `preset::gates` on native, wasip1 and Chromium (CPU only); the 4,096/2,048 analysis units stay (item 58, hub #2615). Firefox and WebKit CPU timings and the collapses' draw counts are measured too (item 59, hub #2618). Studio's and MCP's game export carries 2D destructibles with a destruction player (item 60, hub #2621), including cooked structure files (item 61, hub #2625). Both players' release sizes are measured (item 62, hub #2627). A script hit breaks a wall in an exported Web game (item 63, hub #2629). Exported games play script tweens and report every built-in effect they cannot play (item 64, hub #2631). From queue item 3: a script rename now re-points every project map, open, in another tab or on disk, and Undo File Action puts all of them back (item 65, hub #2633). Studio and MCP now save a map to the same bytes and keep its unknown keys (item 66, hub #2635), and a prefab save keeps them too (item 67, hub #2637). A script rename re-points prefab files and held prefab drafts too (item 68, hub #2639), and the `.autosave.json` recovery copies of maps and prefabs, keeping each exactly as recoverable (item 69, hub #2641). Studio's Problems list and MCP's `scene_validate` report an entity whose script is missing (item 70, hub #2643) or does not compile (item 71, hub #2645), and a material, sound or image file it names that is missing (item 72, hub #2647), a behavior parameter override Play and export refuse (item 73, hub #2652), a material file export refuses because its definition does not parse or validate (item 74, hub #2654), a material's missing shader or texture (item 75, hub #2656), a file larger than export reads for it (item 76, hub #2658), a destructible's cooked structure file its check refuses (item 77, hub #2660), a recipe set together with a structure file (item 78, hub #2662), an uncooked destructible (item 79, hub #2664), a destructible with no transform (item 80, hub #2666), a sound sidecar export refuses (item 81, hub #2668), a file export cannot open (item 82, hub #2670; the aggregate export limits stay with export), the loop tab now reads a sound's metadata bounded, as export does (item 83, hub #2673), preflight judges a material's shader and textures as the export's copy reads them (item 84, hub #2675), export refuses a transform the registry refuses (item 85, hub #2678), any other component the registry refuses (item 86, hub #2680), any component that validates but does not apply (item 87, hub #2682), validation reports such a component (item 88, hub #2685), the loop tab reads its track as export does (item 89, hub #2687), loop points are read and set over MCP (item 90, hub #2689), the shared crash-recovery read is bounded (item 91, hub #2691), the map's recovery-copy read is bounded (item 92, hub #2693), the rename reads each map whole as the file it checked (item 93, hub #2696), a structure whose structural pieces have no shape is judged once, in the shared check (item 94, hub #2701), and a structure whose gravity is not along -y is judged once, in the shared 2D rule, before Play (item 95, hub #2705).
- **Parked (hub #2587): per-issue export error codes (#2585).** The item 37 gap is still open; see Open item 7.
- **QUIC verification netem soak collected (hub #2510/#2565):** see item 27. Every outage now rejoins in about 75 s, against 135 s, 20+ min and 316 s before. Teardown and host state are clean. The resume-window finding is open for a decision.

### Done in this batch

1. **S2, MCP permission tiers (`d35d99b`).** `net_preset` is now preview-or-write. `quic_check`, `play_x2` and `dedicated_metrics` open loopback sockets, so they need `--execute`. `debug_session` `field_change` no longer unwraps, and `capture` reports `capture_mode: cpu_schematic_2d`. Covered by `net_preset_enforces_write_and_execute_permission_tiers`.
2. **S1, honest status wording (`b67e129`).** Covers export scope (sprite-player scenes only, no collider blocking, Meadowbrook needs Rust), the CPU-schematic debugger capture, the Play x2 smoke check, `NetReplicationPlugin` over `SimulatedLink`, the handshake-less dedicated host and MCP-4 not built. Specs: `~/WorkDIR/codex-patina/patina-p0-fix-specs-2026-12-11.md` (Antigravity, hub #2350).
3. **S3, `patina-net-server` (`4baaf0e`).**
   - Ticks follow absolute deadlines: 301 ticks in 5 s live, where the old truncated-millisecond loop drifted below 60 Hz.
   - SIGINT/SIGTERM stop the loop, so `--export-replay` is written on `--max-ticks 0`. Live SIGINT exits 0.
   - `/metrics` polls up to 8 non-blocking connections with a 500 ms deadline, so an idle client no longer stalls scrapes.
   - The tokio `signal` feature is enabled on `engine_net` only. It adds no new crates, only a `signal-hook-registry` lock edge.
4. **Frame budgets (`fc9ef06`).**
   - Cause found: the asynchronous GPU timer completes one readback every few frames, so at frame 125 its 60-sample window still held first-frame shader compilation, unlike the 60-frame CPU window.
   - The GPU window now restarts at presented frame 65 and drops the readback in flight. The browser check requires at least 10 samples.
   - Local WebGPU GPU p95 for Navigation Town fell from 31.0 to 15.6 ms on 19 warm samples. The table in `docs/frame-budgets.md` was refreshed.
   - Still to confirm: the hosted `Measure WebGPU` red runs (Antigravity also correlates them with slow runner VMs). Read the public annotations if it fails again. A separate CI-software profile stays a decision for after that evidence, and `browser-webgpu` stays unchanged.
5. **Slice B, multi-browser harness (`5367ac0`).**
   - `PATINA_BROWSER=chromium|firefox|webkit` selects the browser (`tools/browser_verify/engines.mjs`).
   - Each run asserts which wgpu backend the engine selected, from its `engine_render adapter:` line.
   - Each run is classified as pass, `unavailable` (WebGPU fell back to GL), `blocked` (the browser never ran a WebAudio context) or fail.
   - `python3 tools/browser_verify/matrix.py [--build]` runs the `browser-2d.yml` example list and writes `target/browser-matrix/matrix.{json,md}`.
   - Result at this HEAD, 19 examples × 3 browsers × 2 backends, 114 runs, 0 failures (`authored_scene` run after its `authored_smoke.py` export):

     | Browser | WebGPU | WebGL2 |
     |---|---|---|
     | Chromium 159 | 19/19 pass (Dawn SwiftShader) | 19/19 pass (ANGLE SwiftShader) |
     | Firefox 159 | 15 pass (Mesa lavapipe), 2 blocked (`echo_quarry`, `gate_intro`: no audio output on this host), 2 Chromium-only | 15 pass (headed Xvfb, llvmpipe), 2 blocked, 2 Chromium-only |
     | WebKit 27.2 | 17 unavailable (WebKitGTK offers no WebGPU, wgpu selects GL), 2 Chromium-only | 17/17 pass |

   - Chromium-only means `polyglot_menu` (IME composition) and `harbor_menu` (accessibility tree), which use the Chrome DevTools Protocol.
   - Firefox's audio is blocked: its AudioContext stays `suspended` with every cubeb backend and autoplay pref tried. Homebase has no PulseAudio, and installing one needs a system change (see the apt incident below).
   - Firefox/WebKit are not in hosted CI yet. Adding them is a workflow change to `browser-2d.yml`; check its cost first.
6. **S6, peer cleanup and replayable rosters (see `git log`).**
   - `ReplicationServer::remove_peer`. Disconnects and integrity refusals share one idempotent cleanup that despawns the avatar and frees replication and rate-limit state.
   - Events polled while admitting peers before tick 1 are kept for that tick.
   - Avatar IDs are checked: past `u32::MAX`, the peer is refused with `entity_id_exhausted`.
   - Journal format 2 adds per-frame joins and leaves plus per-peer input counters. Evicted frames are folded into the starting state, so late-join and long matches verify. Format 1 still loads.
   - Golden JSON and digest pass on native and on wasm32-wasip1 under wasmtime. The SIGTERM subprocess test now asserts `verified`.
7. **S5, native QUIC reliability (`76bc871`).**
   - Remote disconnects now leave the server's peer map. Before, the server refused every client after `max_peers` connections.
   - Peer slots are semaphore permits taken before the handshake and held by the map entry, so a handshake flood cannot exceed `max_peers`. A stalled handshake frees its slot after 5 s.
   - Reliable streams: 8 per peer (QUIC flow control plus the reader), read incrementally within 5 s.
   - `Drop` closes a full command channel instead of hanging. The client handshake is bounded inside the runtime. Close drains for at most 250 ms.
   - `send` to a departed peer returns `Disconnected`, and its stats are untouched.
   - Silent WebSocket handshakes time out after 5 s.
   - New tests: four in `quic_conformance.rs` (each fails on the old adapter), a truncated-stream unit test and a WebSocket slot test.
8. **S4, done (`e819cc3`, the mutex locks in `76bc871`, and the two commits after Slice C).** Session, replication and WebSocket paths no longer unwrap, and mutexes recover from poisoning.
   - `run_conformance_profile` and `run_replication_check` return `Result<_, NetError>`. MCP reports `conformance_check_failed` / `replication_check_failed`, and Studio shows the error in red.
   - The built-in loopback pin is hashed directly, with no `expect`.
   - engine_net library code now has no `unwrap`, `expect` or `panic!` outside tests.
9. **WebTransport server vetting (Slice C prep).** Three spikes each completed a real Chromium 159 WebTransport session pinned with `serverCertificateHashes`: datagrams, bidirectional and unidirectional streams, a 14-day certificate passes and a 15-day one fails.
   - The judge recommends a hand-rolled session layer on our `quinn::Endpoint` with `web-transport-proto =0.7.0`. The fallback is `web-transport-quinn =0.13.6` (never 0.14, which depends on `rind`). Reject `wtransport`: 68 extra crates, mandatory `rustls-native-certs`, and draft-02 only.
   - Spike to start from: `/tmp/claude-1000/s/417354763952/scratchpad/wt-vet-handrolled`, plus the ring-only certificate generator in `wt-vet-wtq/spike/src/cert.rs`.
   - Gotchas: Chromium still negotiates WebTransport draft-02. A `page.route` origin needs `grantPermissions(['local-network-access'])`. The browser's `maxDatagramSize` is 1211.
   - Firefox's timeout was Playwright's fault: `page.route` interception aborts Firefox's WebTransport CONNECT. Serve test pages from a real HTTP server instead.
10. **Slice C, browsers reach Patina servers (`5586da6` and the four commits after it).**
    - **Server.** `QuicServerAdapter::bind_with_webtransport` serves HTTP/3 WebTransport (ALPN `h3`) and native `patina-1` on one UDP port. CONNECT is accepted only on the configured path (else 404) from an allowed Origin (else 403). A server disconnect sends `CLOSE_WEBTRANSPORT_SESSION` with the reason.
    - **Certificates.** `dev_cert.rs` makes ring-only ECDSA P-256 certificates valid for 14 days or less. `patina-net-server --dev-browser-cert --webtransport-path /patina --webtransport-origin <origin>` serves browsers and adds `webtransport_url`, `cert_sha256` and `cert_not_after_unix` to its ready line.
    - **Browser client.** `WebTransportAdapter` now receives datagrams and streams and reports a server close with its reason. It holds at most 8 incoming streams and 4096 events.
    - **Reliable lanes are one ordered stream each,** natively and in the browser, instead of one stream per message. With one stream per message, a 64-message burst stalled at 8 messages: Chromium rejects `createUnidirectionalStream` once stream credit runs out, and Firefox never settles it. No published build carried the old framing (Preview 1 predates `engine_net`), so ALPN stays `patina-1`.
    - **WebSocket fixes.** The native client sends a whole burst at once, where it used to send one message per 2 ms poll. Local disconnects are reported once. The server sends a close frame with the reason. The inbound queue is bounded at 4096 events. The browser WebSocket client was missing and is now written.
    - **Studio/MCP parity.** `run_webtransport_loopback_check` is exposed as Studio **Run WebTransport check** and MCP `net_preset` `op: "webtransport_check"` (needs `--execute`).
    - **Browser check.** `tools/net_verify/browser_transports.mjs` drives the real Wasm adapters (`net_probe`) against `net_echo` in Chromium 159 and Firefox 159. It covers WebTransport, the WebSocket fallback and a refused origin. It passed 6/6 checks on 7 consecutive runs; the last 4 also asserted burst ordering. Steps are in `docs/networking.md`.
    - **Gate.** `fmt`; clippy `-D warnings` on engine_net (quic, default, wasm32 examples, wasip1), engine_mcp, engine_editor and `coop_relay` wasm; engine_net tests (quic 64, default 38); MCP `stdio net` 2/2; editor `net_panel`; cargo-deny.

11. **S7, dedicated players join through the session handshake (`4cb23f8` to `0f2e88f`).**
    - `Welcome` now names the player's `controlled_entity`. `ServerSessionManager::on_message_assigning` lets the host place the player; a refusal restores a consumed resume record and sends `Reject`.
    - `TransportAdapter::peer_security(peer)` reports each peer's own path. `MultiTransportAdapter` routes it, so a plaintext WebSocket fallback peer is refused even when QUIC on the same host is encrypted.
    - `SessionClient` (new) drives the handshake over any transport and returns `Welcomed`, `Rejected`, `State` and `Disconnected` events.
    - `DedicatedServerHost` spawns nothing for a bare connection. It drops input before `Welcome`, checks version, schema, content hash, mode, transport security and the game's `Authenticator`, then sends sequenced `StateDelta` snapshots. A refused peer is disconnected with `rejected: <code>: <detail>`.
    - `patina-net-server` prints a `session` block (protocol version, hex schema/content hashes, mode), `authenticator: allow_all_local_dev` and `allow_unencrypted` (true only for a loopback WebSocket fallback).
    - The smoke checks and the cross-transport, shard-handoff and subprocess tests all join through `SessionClient`. New tests cover refusals, cleanup, early and late joins, exhausted IDs, wrong schema, refused tickets and plaintext.
    - `DedicatedSimHook` stayed a separate slice (Peter, hub #2356). It shipped as S8 (item 25).
12. **Fixes from Antigravity's review of everything through `84be6c9`** (`~/WorkDIR/codex-patina/patina-landed-slices-review-2026-12-11.md`). Each new test fails on the old code.
    - **P0-C (`9ba8781`).** The host applies a tick's inputs in journal order, so UDP reordering no longer makes an honest replay diverge.
    - **P0-A (`e3740e5`).** The WebTransport CONNECT stream has a 64 KiB budget per session. The review called this unbounded memory; web-transport-proto actually caps a capsule at 64 KiB, so the real bug was reading forever.
    - **P0-B + P1-H (`aa99508`).** WebSockets have a 256 KiB write buffer. `QueueFull` now means "not queued", so a retry is never duplicated. Unreliable frames are shed while a peer is backlogged, `poll` flushes backlogs, and a failed send reports `Disconnected`. The native client pushes back through its own queue instead of dropping the connection.
    - **P0-E (`8449e94`).** Datagram floods can no longer evict connection or reliable events. Datagrams are dropped newest-first past 2048 and counted; reliable messages wait on a 256 KiB per-peer budget (flow control slows the sender); lanes must arrive on their own channel. The browser adapter follows the same rules. `browser_transports.mjs` passed 3/3 in Chromium 159 and Firefox 159 after it.
    - **Gate:** fmt; clippy `-D warnings` on engine_net (quic, default, wasm32 lib and examples, wasip1), engine_mcp and engine_editor; engine_net tests (quic lib 62, plus the integration tests), wasip1 lib 39 under wasmtime; MCP `stdio net` 2/2; editor `net_panel`; cargo-deny.
    - **Hosted CI on `84be6c9`:** the `Format, Clippy, Tests & License Audit` job, macOS and both Mesa GPU jobs passed. Windows failed on dead code in `dedicated_subprocess.rs`, fixed in `28baffd`. Browser 2D failed at the runner's apt step (exit 100, infrastructure). Frame budgets is the known hosted SwiftShader GPU p95 issue.

13. **P0-D (`a8f5e63`).** `WsClient` and `WebTransportAdapter` disconnect on drop. A WebTransport session releases its handle when it fails to open or closes. Browser WebSockets keep their handlers with the socket and free them on close. `browser_transports.mjs` now asserts that no browser object is held after a server close, a page close, a dropped adapter or a refused origin; removing the fixes fails it in Chromium.
14. **Slice D, browser players on a dedicated server (`2b13409` to `2846a68`).**
    - **Chromium bug found and fixed (`2b13409`).** Every Chromium WebTransport session that sent a reliable message died 5 s later. Chromium opens its QPACK streams lazily, QUIC opens them implicitly and empty, and the server stopped any stream that had not said its type within 5 s. Chromium treats that as a connection error. Classification now has no deadline; QUIC's stream limit bounds it. The earlier browser checks all ended within 5 s.
    - `FallbackClient<P, F>` tries WebTransport (or QUIC) and switches to the WebSocket fallback on failure or after 3 s. `run_fallback_session_check` proves it natively with a UDP port that never answers: Studio **Run fallback check**, MCP `net_preset` `op: "fallback_check"`.
    - `tools/net_verify/browser_session.mjs`: one WebTransport player and one UDP-dropped player join `patina-net-server` at once, through `net_probe`'s `SessionProbe`. Both are welcomed with their own avatars, move, see each other, and `/metrics` counts 2. Chromium 159 and Firefox 159 passed 3/3: about 50 ms to `Welcome` over WebTransport, about 3.06 s through the fallback.
    - Smaller fixes: a session that never opened no longer leaves an unhandled `closed` rejection (Firefox page error), and `NetError::Rejected` prints its detail.
    - **Gate:** fmt; clippy `-D warnings` on engine_net (quic, default, wasm32 lib and examples, wasip1), engine_mcp, engine_editor; 191 tests, including wasip1 under wasmtime, MCP `stdio net` and editor `net_panel`; cargo-deny; `browser_transports.mjs` 2/2 after the change.

15. **Review P1-A and P1-D.**
    - **P1-A (`6195ff6`):** a second HTTP/3 control or QPACK stream now closes the connection with `H3_STREAM_CREATION_ERROR` instead of being drained without limit. Both browser checks pass after the change.
    - **P1-D (`eafbce7`):** the replication server keeps its 256 most recent anomalies as a ring and counts all of them in `anomalies_total`. Before, after its 256th anomaly the server stopped calling the integrity hook and stopped refusing players.
    - Both changes have tests that fail without the fix.

16. **Review P1-B, P1-C, P1-F, P1-G; P1-E measured and deferred.**
    - **P1-F (`8e50d8a`):** the WebSocket client refuses frames over the lane cap as the server does. Both sides count refused frames in a new `TransportStats::packets_dropped_invalid` (serde default). The browser socket keeps a frame queued if `send` throws.
    - **P1-G (`8fea001`):** the drop-under-load QUIC test now asserts `QueueFull`, and the reliable burst test asserts order.
    - **P1-B (`67d33cf`):** a failed reliable lane stream closes the peer on both sides with "reliable lane stream failed". The full-queue close now goes through the WebTransport session close. The browser side has no direct test: it would need a server that stops a browser's stream on purpose.
    - **P1-C (`47c7242`):** browser datagram writes in flight are capped at `max_send_queue` (64); past it, datagrams are shed and counted. `browser_transports.mjs` floods 500 datagrams in one turn: 64 sent and 436 shed in both browsers. The browser WebSocket client does not shed (new Known gap).
    - **P1-E:** measured, not changed. Recording past the journal cap costs 3.4 µs per frame at 64 entities and 26.7 µs at 1,024 (Ryzen 7 9700X, release). Fixing the rebuild and the digest's missing roster both change the journal, so they went into the v3 journal with `DedicatedSimHook` (S8, item 25), which replaced both.

17. **Gap specs 2A and 2C.**
    - **2A, WebSocket origin guard (`2a07506`):** `WsServerAdapter` refuses any `Origin` outside `allowed_origins` with `403`. Native clients without `Origin` are admitted unless `require_origin` is set.
      - `patina-net-server` gains `--ws-origin` (defaults to `--webtransport-origin`) and `--ws-require-origin`.
      - The WebTransport check (Studio and MCP) reports the fallback's 403/101.
      - Preflight reminds about the list.
      - Tested by unit, subprocess and MCP tests, and in both browsers.
    - **Browser WebSocket close reasons (`f06ee17`):** "websocket failed to open (code 1006) …" instead of an empty reason.
    - **2C, browser read deadlines (`1d4e5d4`):** an incoming reliable message has 5 s from its first byte (`stream_read_timeout_ms`); idle lane streams are never timed out.
      - A new `test-hooks` feature (never shipped) lets `net_echo` stall a stream mid-message.
      - In `browser_transports.mjs`, an idle stream outlives a 400 ms deadline, and ten stalled streams are all cancelled in both browsers.
      - **`net_echo` now builds with `--features test-hooks`.**
18. **Gap spec 2B, browser WebSocket reconnect (`0f1c61c`).**
    - With `auto_reconnect`, the browser `WsClient` reconnects after `compute_backoff_ms` as the native one does, reporting `NetEvent::Reconnecting`. `WsFallbackAdapter::reconnecting_attempt()` exposes the attempt.
    - The pending timer is owned like the sockets, so `disconnect()` and drop clear it.
    - Frames queued when a session ends are dropped on both platforms.
    - Tests: native reconnect-and-drop, plus a browser check in both browsers that also cancels a pending reconnect. The check fails without the cancellation.
19. **Windows CI fix (`0b651de`).** On the 8a556d0 run, the Windows job failed in `engine_sprite`'s `scene_source_reimport…` hot-reload test. The 4- and 3-pixel test PNGs are both 76 bytes, and hot reload compares mtime and length, so two quick Windows writes with one timestamp went unseen. Reproduced on Linux by giving both writes one time. The test now gives each write its own time.
    - **Fixed (hub #2530): a real same-length save within one timestamp tick was missed.** Reproduced at HEAD first: `engine_assets/tests/same_stamp_reload.rs` saves a file, loads it, then saves different content of the same length under the same recent timestamp; the second save was never loaded (5 s timeout). Fix, in `AssetServer`'s existing watcher (which also drives sprite, tilemap, audio and image reimport): when a stamp is observed within `HOT_RELOAD_SETTLE` (2 s, now shared with Studio's project checks as `SETTLE`) of its files' modification time, the watcher hashes their content (before the reload reads them) and compares it once after they settle, reloading only if it differs. Cost: one extra streamed read per modification through a fixed 64 KiB buffer, no allocation of the file's size; settled unchanged files keep the pure mtime + length check. The test also checks that no further reload follows. Mutation check: without the recheck it fails "the second save was never loaded"; 5/5 repeat runs. The other stamp watchers (Studio/MCP project checks and the viewport's imported-sprite cache, `project_checks::stamp`) do not reproduce: they only trust a cached result once its stamps are `settled`, and recompute while they are under 2 s old. No Studio/MCP surface changed. The `engine_assets` gate note is resolved (hub #2534): every `target_arch = "wasm32"` gate in the crate (22 in `lib.rs`, 3 in `bounded.rs`, 2 in `browser_png.rs`, the `Cargo.toml` web dependencies and 10 in its tests) was audited and is now `target_family = "wasm"`. Each meant wasm versus native (disk reads, hot reload, `SystemTime`) or the browser (fetch, the JS image decode); none is wasm32-only, since the vendored wasm-bindgen 0.2.130 and js-sys 0.3.107 handle `target_arch = "wasm64"` themselves. No behavior change on any real target: both spellings select the same code on x86_64, wasm32-unknown-unknown and wasm32-wasip1. Note that wasip1 is wasm32, so it took, and still takes, the browser fetch path; making WASI use the disk path would be a behavior change and was not made. Same change: `browser_png.rs` compared a decoded image's length with `(width * height * 4) as usize`, which wraps at 2^32 on wasm32 and could match a short buffer; it is now a checked `usize::try_from`. Verified: native clippy and tests, wasm32-unknown-unknown and wasm32-wasip1 clippy, the wasm32 check of `engine`, `engine_render`, `engine_sprite` and `engine_audio`, workspace check. wasm64 is not verified: it is a tier-3 target that rustup does not ship and that needs nightly `-Z build-std` (hard rule 12). Elsewhere, 470 `target_arch = "wasm32"` occurrences remain in 89 files across 16 crates (editor 189, core 44, platform 42, debug 36, engine 36, scene 33, render 30, input 18, audio 17, mesh 10, steam 4, physics_rapier2d 4, sprite 3, tilemap 2, ui 1, text 1); not converted here.
    - **Gate audit, next seven crates (hub #2541):** each gate audited one by one. Converted to `target_family = "wasm"` (native versus wasm, no behavior change on x86_64, wasm32-unknown-unknown or wasm32-wasip1): `engine_ui`, `engine_text` and `engine_tilemap` GPU tests (1, 1, 2), `engine_sprite` `png_import`/`proxy_bindings` (3), `engine_steam` (4, including its `cfg!` and doc line), `engine_physics_rapier2d` `stack.rs` (4: `any(not(target_family = "wasm"), target_os = "wasi")`, i.e. "has a working `Instant`"), `engine_mesh` (7: the glTF 1 MiB stack proof's thread, the CPU render proof's SSAA and PNG export, the hostile-memory child runner). Left on `target_arch`, with a comment: the three gates of `gltf_hostile_memory.rs` `current_memory_footprint_bytes`, because `core::arch::wasm32::memory_size` exists only on wasm32 (wasm64 has its own `core::arch::wasm64`) and the other two are its complement. The WASI-versus-browser split was not touched (WASI still takes whatever path wasm32 took). Ran: native clippy `--all-targets --all-features` and tests (172 passed) for all seven; wasm32-unknown-unknown clippy with tests for all seven (and `--all-features` for physics, mesh, steam); wasm32-wasip1 clippy with tests for steam, physics (with `solver`) and mesh, and under wasmtime the mesh lib (34), `gltf_hostile_memory`, `m1_cpu_render_proof` and physics `stack` with `solver` (4) all pass; workspace check. `engine_ui`, `engine_text`, `engine_tilemap` and `engine_sprite` do not build for wasip1 at all (winit via `engine_render`, unchanged). wasm64 not verified (no toolchain without nightly `-Z build-std`). Remaining: 448 occurrences, the 3 kept in `engine_mesh` and 445 in the other nine crates.
    - **Gate audit, audio and input (hub #2547):** all 17 `engine_audio` gates (cpal output, decode worker thread, first-gesture wait, Vorbis streaming, the WebAudio test and the two `Cargo.toml` target sections) and all 18 `engine_input` gates (gilrs pads and rumble versus the browser Gamepad API, and its two `Cargo.toml` sections) mean native versus browser; the web paths have no width-dependent code. All 35 are now `target_family = "wasm"`, none left. Ran: native clippy `--all-targets --all-features` and tests (61 passed); wasm32-unknown-unknown clippy `--all-features --tests`; workspace check. Neither crate builds for wasm32-wasip1, before or after: `engine_input` depends on winit directly, and `engine_audio`'s web dependency on `engine_platform` (winit) applied to wasip1 under the old gate too. wasm64 not verified.
    - **Gate audit, render and scene (hub #2547):** all 30 `engine_render` gates (pollster blocking, texture readback, headless init, the native GPU test files, the `Cargo.toml` sections, and the browser instance with `BROWSER_WEBGPU | GL` plus `spawn_local`) and all 33 `engine_scene` gates (scene/prefab disk save, load, autosave and replacement, LDtk import from a path, the project scan and manifest read, and Files-panel disk operations in `file_ops`/`file_relocation`) mean native versus browser or disk versus no disk. All 63 are now `target_family = "wasm"`, none left; WebGPU-first with the WebGL2 fallback is unchanged. Ran: native clippy `--all-targets --all-features` and tests (275 passed); wasm32-unknown-unknown clippy `--all-features --tests`; wasm32-wasip1 clippy `--all-features --tests` for `engine_scene` and its 5 test binaries under wasmtime (25 passed); workspace check. `engine_render` does not build for wasip1, before or after (winit). wasm64 not verified. Remaining: 350 occurrences, 347 in editor, core, platform, debug and engine plus the 3 kept in `engine_mesh`.
    - **Gate audit, engine_debug (hub #2551):** 33 of its 36 gates are now `target_family = "wasm"`. They cover the egui/winit pin overlay, the rolling video clip, the native GPU test files, the pin bundle's file writes, process ID and directory, and the `Cargo.toml` egui section, and each is native versus browser. wasip1 already took the web branch and still does. Three gates stay on `target_arch`, with a comment: `FrameDiagnostics::push_frame_ms` and its test read `core::arch::wasm32::memory_size`, which exists only on wasm32. Ran: native clippy `--all-targets --all-features` and tests (11 passed); wasm32-unknown-unknown clippy `--tests`, with and without all features; workspace check. Doesn't build for wasm32-wasip1 before or after (it depends on winit directly). wasm64 not verified. Remaining: 317, 6 of them kept (3 in mesh, 3 in debug).
    - **Gate audit, engine_platform (hub #2551):** all 42 gates are now `target_family = "wasm"`, none left. They cover winit desktop window attributes and fullscreen, the run loop versus `EventLoopExtWebSys`, the web canvas, visibility and DOM gesture listeners, the browser media query versus the native Windows/macOS/Linux reduced-motion probes and their tests, and the `Cargo.toml` wasm-bindgen/js-sys section; each is native versus browser. wasip1 already took the web branch and still does. The `all(target_family = "wasm", target_os = "unknown")` web-sys section was there before and is unchanged. Ran: native clippy `--all-targets`, with and without all features, and tests (12 passed with all features, 8 with defaults); wasm32-unknown-unknown clippy `--all-features --tests`; workspace check. Doesn't build for wasm32-wasip1 before or after (winit). wasm64 not verified. Remaining: 275, 6 of them kept; the other 269 are in engine, engine_core and engine_editor.
    - **Gate audit, engine crate (hub #2555):** all 36 gates are now `target_family = "wasm"`, none left. They cover the examples' native PNG/BMP capture, env and argv flags, and asset roots; `clear.rs`'s browser backends, WebGL2 limits and `spawn_local`; `first_light_3d`'s browser URL clock; the native-only `area_streaming` test; the `engine_steam` re-export; and the `Cargo.toml` wasm dev-dependencies. Each is native versus browser. wasip1 already took the web branch and still does. Ran: native clippy `--all-targets --all-features` and tests (14 passed); wasm32-unknown-unknown clippy `--all-targets --all-features`, which includes every example; workspace check. Doesn't build for wasm32-wasip1 before or after (winit). wasm64 not verified. Remaining: 239, 6 of them kept.
    - **Gate audit, engine_core (hub #2555):** all 44 gates are now `target_family = "wasm"`, none left. They cover the logger (`console_error_panic_hook`/console versus `env_logger`), settings storage (an `APPDATA`/XDG file versus browser `localStorage`), the job pool (worker threads and `Condvar` versus inline completion, plus `JobPoolCaps::is_wasm`), and the `Cargo.toml` sections; each is native versus browser. wasip1 already took the web branch and still does. Ran: native clippy `--all-targets --all-features` and tests (110 passed); wasm32-unknown-unknown and wasm32-wasip1 clippy `--all-targets --all-features`; workspace check. Under wasmtime, the wasip1 lib test binary aborts in `environment::tests::plugin_added_twice_advances_once`. `console_error_panic_hook`, installed on wasip1 by the web branch, panics while handling a panic. The pre-conversion tree aborts identically, so this is the existing WASI-takes-the-browser-path behaviour flagged in hub #2537, left unmade. wasm64 not verified. Remaining: 195, 6 of them kept (3 in mesh, 3 in debug); the other 189 are in engine_editor.
    - **Gate audit, engine_editor (hub #2560), in three groups:** A is the app shell, viewport, `Cargo.toml` and tests (34); B is the document drafts: `script_workspace` 19, `loop_draft` 16, `prefab_editor` 13, `triggers` 2, `draft_recovery` 1 (51); C is `state.rs` (104). Every group is checked against a pre-conversion baseline:
      - native clippy `--all-targets --all-features` and tests;
      - wasm32-unknown-unknown and wasm32-wasip1 clippy `--lib --bins --all-features`;
      - the wasm `--all-targets` diagnostics list, which must stay identical. The test targets already fail on wasm (29 diagnostics on unknown-unknown, 37 on wasip1), because some test files use native-only APIs without a gate;
      - the wasip1 lib tests under wasmtime, which must stay identical: 13 pass, and `tests::e1_studio_complete_creator_flow…` aborts in `console_error_panic_hook`, the hub #2537 WASI behaviour, left unmade;
      - workspace check.
    - **Group A (34):** converted, none left. It covers `lib.rs`'s native-only Studio modules (ui, theme, files, scripts, runner, replay, sprite import and author, media, comments, crash inspector, lighting gizmos, viewport) and its disk tests, `main.rs`'s native entry point, the native-only `viewport_gpu`'s project-root and path fallbacks, the native egui test files, and the `Cargo.toml` native dependency table. That table, once on `target_family`, duplicated the existing `not(target_family = "wasm")` table, so the two are merged; their dependencies are unchanged. Native: 144 tests passed. wasm and wasip1 lists identical; wasip1 lib tests identical. wasm64 not verified.
    - **Group B (51):** converted, none left. It covers `script_workspace` (on-disk save, project manifest, crash-recovery drafts and their tests), `loop_draft` (the audio loop-range draft with its sidecar file and recovery), `prefab_editor` (prefab draft disk state, recovery, the egui tab and its tests), `triggers` (the native dialogue-line list) and `draft_recovery` (native-only). Each is disk or egui versus browser; command and MCP paths are untouched. Native: 144 tests passed. wasm and wasip1 lists identical; wasip1 lib tests identical; workspace check. wasm64 not verified.
    - **Group C, `state.rs` (104):** converted, none left. It covers the scene path and parked-map paths, the disk save/open/save-as, autosave and recovery timers, LDtk import, the recent-project lookup, the sample-project bootstrap and project-directory open, the native-only sprite and prop validation in `refresh_validation`, map-tab retargeting and file-relocation rewiring, and the browser fallbacks for each (the fixed sample path, `Ok(())` no-ops). Each is native versus browser; command and MCP behaviour on each target is unchanged. Native: 144 tests passed. wasm and wasip1 lists identical; wasip1 lib tests identical; workspace check. wasm64 not verified.
    - **Gate audit complete:** 6 `target_arch = "wasm32"` gates remain in `crates/`, all kept deliberately, each with a code comment: 3 in `engine_mesh` `tests/gltf_hostile_memory.rs` and 3 in `engine_debug` `FrameDiagnostics`. All six use or complement `core::arch::wasm32::memory_size`, which exists only on wasm32. The WASI-takes-the-browser-path behaviour (hub #2537), including the `console_error_panic_hook` aborts under wasmtime in `engine_core` and `engine_editor`, is unchanged and needs a decision. `ARCHITECTURE.md`'s `engine_steam` row now gives the new gate. Other `target_arch` mentions in docs are left: the Keepkin ADR 0011 describes Keepkin's own code, and NETWORKING_DESIGN's `MaybeSend`/`rustls-platform-verifier` snippets are design proposals that are not in the code.
    - **Rest of the 8a556d0 run:** macOS, Mesa GL/Vulkan, WASI, frame budgets, and every lint/test step up to the web example build passed.
    - **Browser 2D:** `harbor_menu` failed on apt (infrastructure). `terrain_painter` failed at "Verify primary WebGPU presentation and input" on the hosted runner; it passes locally (WebGPU 3/3, WebGL2 1/1). It is unexplained without job logs.

20. **Review P2s.**
    - **P2-1 (`de5f7cb`):** dev certificates refuse validities under 120 s, which would expire at once given the 60 s backdate, and name `::1`.
    - **P2-2/P2-3 (`6ad30c8`):** a browser's disconnect reason reaches the server; the server reports a WebTransport session's close reason instead of "QUIC connection closed". Browser `bytes_sent` counts payload bytes. Asserted in `browser_transports.mjs` in both browsers.
    - **P2-4 (`a4fe605`):** metrics responses are written without blocking.
    - **P2-5 (`7284892`, `6ad30c8`):** STATUS, TODO and the `webtransport_server.rs` module doc now describe browser networking as it stands.

21. **Engine P1 specs P1-2 and P1-3** (`~/WorkDIR/codex-patina/patina-p1-fix-specs-2026-12-11.md`).
    - **P1-3 (`f3a3ef0`):** the Comments, prefab and trigger panels no longer panic on a missing preview, draft or player.
    - **P1-2 (`54b872b`):** Studio's networking checks run on a worker thread. The panel shows a spinner and stays responsive; preflight and schema still run inline.

22. **Antigravity's S7/Slice D review** (`~/WorkDIR/codex-patina/patina-s7-slice-d-review-2026-12-11.md`, hub #2369). Every fix has a test that fails without it.
    - **P0-1 (`d50dc66`):** a peer that has not finished the session handshake 5 s after connecting (`ServerPolicy::handshake_timeout_ms`) is disconnected, so silent connections cannot hold every slot.
    - **P0-2 (`24ef75a`):** session messages are accepted only on their own lanes, on both the server and the client.
    - **P0-3 (`f6ae2e4`):** a QUIC reliable message that was waiting for queue room when its peer left is dropped. `MultiTransportAdapter` used to turn it into a peer that never went away.
    - **P0-4 (`f847700`, `951aa17`):** resume secrets are keyed with 32 bytes of OS randomness per dedicated host.
    - **P0-5 (`859feee`):** a welcomed client restarts its snapshot replay window and input numbering, so resumed sessions accept snapshots again.
    - **P1-1 (`cf6e247`):** the browser WebTransport reader copies one checked message at a time into Wasm memory. Readers waiting for queue room wake on `poll` instead of checking every 4 ms. A new browser inbound-flood check measured 3 and 6 timers in a 300 ms pause, against 74 and 69 before. It does not exercise a hostile oversized chunk.
    - **Found by that check (`d511721`):** a datagram burst filled the QUIC adapters' shared command queue, so reliable sends failed with `QueueFull`. Datagrams now leave 128 of the 512 slots free.
    - **P1-2 (`c40dcfd`):** a WebTransport session's `closed` promise is handled on every path. The new early-close browser check passes with and without the change; the race was not reproduced live.
    - **P1-3 (`437efa7`, after the push of `1adb2e3`):** a WebSocket client holds at most 4096 messages or 4 MiB for `poll`. The browser checks a message's size before copying it into Wasm memory. When full, unreliable-lane messages are shed and counted, and a reliable message that does not fit ends the connection with "inbound queue overflow"; before, messages of either kind were dropped silently. The new browser section sends a page that is not polling 4.7 MiB: both browsers keep 68 messages, then disconnect with that reason.
    - **P1-4 (`6ff8dce`):** `QuicClientAdapter::connect_nonblocking`. The fallback check now moves on at the 3 s deadline, in about 3.6 s instead of about 6 s.
    - **P1-5 (`7abdc43`):** past 256 KiB on an HTTP/3 control or QPACK stream, the connection is closed with `H3_EXCESSIVE_LOAD`.
    - **P1-6 (`f774c31`):** a native WebSocket client without auto-reconnect reports a failed connect as `Disconnected` and refuses further sends, as the browser client does.
    - **Verified at `6ff8dce`:**
      - fmt;
      - Clippy `-D warnings` on `engine_net` (default, quic, test-hooks, wasm32 lib and examples, wasip1), `engine_mcp`, `engine_editor`, `engine` and `engine_scene`;
      - `engine_net --features quic`: 91 lib tests plus 19 integration tests;
      - 51 wasip1 lib tests under wasmtime;
      - `engine_mcp` stdio `net` and `engine_editor` `net_panel`;
      - cargo-deny;
      - `browser_transports.mjs` (7 sections) and `browser_session.mjs` in Chromium 159 and Firefox 159.

23. **The rest of the S7/Slice D review, P2-1 to P2-7.**
    - **P2-1 (`163e866`):** `FallbackClient::disconnect` before the primary connects reports the `Disconnected` and never tries the fallback.
    - **P2-2 (`41168cd`):** a WebTransport or WebSocket request with two `Origin` headers is refused.
    - **P2-3 (`f255a26`):** `patina-net-server` advertises WebSocket origins only when a fallback is bound.
    - **P2-4 (`672e246`):** every browser stream reader `cancel()` has its promise settled.
    - **P2-5 (`9860c0d`):** the native WebSocket worker re-queues an unsent `Binary` as well as a `Frame`. This is defensive: the pinned tungstenite only returns `Frame`.
    - **P2-6 (`bfc6089`):** the dedicated host's replay journal header carries the session's protocol version and hashes, not placeholders.
    - **P2-7:** `STATUS.md` and `TODO.md` had already been corrected in `7284892`.
    - **Test harness (`84387b8`):** the subprocess tests kill their `patina-net-server` children when an assertion fails. A failing test used to leak a `--max-ticks 0` server.
24. **Antigravity's review of `218c766..1adb2e3`** (`~/WorkDIR/codex-patina/patina-218c766-1adb2e3-review-2026-12-11.md`): 0 P0, 4 P1, 3 P2.
    - **P1-1 (`8b1509c`):** a QUIC disconnect is never lost to a full command queue. Reliable sends leave 32 slots for disconnects. A disconnect that still finds no room closes the peer from the caller's thread. A test hook pauses the I/O thread to fill the queue for real.
    - **P1-4 (`8b1509c`):** a non-blocking QUIC client checks for a disconnect before it reports `Connected`. A closed WebTransport connection frees its slot before waiting for the session's close reason, and does not wait after a timeout or reset.
    - **P1-2 (`0fd3aae`):** `ClientSession` decodes each message once, counts wrong-lane drops, and ignores messages once closed or failed.
    - **P1-3 (`ae5e6df`):** resume secrets and nonces are HMAC-SHA256 (`engine_core::digest::hmac_sha256`, RFC 4231 vectors). A native host without OS randomness refuses every connection, and `patina-net-server` exits at startup.
    - **P2-1 (`5dfc7ad`):** `/metrics` retries an interrupted read or write.
    - **P2-3 (`c0245ea`):** four stale networking statements corrected.
    - **P2-2 is not done.** The Studio network panel's background check thread is detached and unlabelled. The review rates it acceptable as is.
    - **Also fixed (`16f9152`):** `437efa7` broke `clippy -D warnings` on `wasm32-wasip1` with dead WebSocket code. It was caught before push.
    - **Verified at `c0245ea`:**
      - fmt;
      - Clippy `-D warnings` on `engine_net` (default, quic, test-hooks, quic+test-hooks, wasm32 lib and examples, wasip1 lib and tests), `engine_core`, `engine_mcp`, `engine_editor`, `engine` and `engine_scene`;
      - `engine_net --features quic,test-hooks`: 101 lib tests plus integration tests;
      - 57 wasip1 lib tests under wasmtime;
      - every command of CI's wasmtime step, run locally;
      - `engine_mcp` stdio `net` and `engine_editor` `net_panel`;
      - cargo-deny;
      - `browser_transports.mjs` (8 sections) and `browser_session.mjs` in Chromium 159 and Firefox 159.
    - **Intermittent, not fixed:** in 1 of 9 Chromium runs today, the page saw the server's WebTransport close as "Connection lost" instead of "closed by the echo server". The other 8 runs and every Firefox run passed. The cause is not known.
    - **CI on `1adb2e3`:** Browser 2D and Patina download pass.
      - CI failed in two jobs. Mesa Vulkan: the M6 sky pass took 4.034 ms against a 4.0 ms budget. The wasmtime step also failed. Its log needs a GitHub token this machine lacks, and every command in it passes here.
      - 2D frame budgets failed on SwiftShader GPU p95 (89 and 96 ms against 66.7 ms), as on `218c766`; see `patina-ci-flaky-specs-2026-12-11.md`.

25. **S8, `DedicatedSimHook` (`c937377`, `e6220c9`, `f5763a0`)** from `patina-networking-gaps-and-simhook-spec-2026-12-11.md`.
    - **`c937377`:** the `DedicatedSimHook` trait and `BuiltInMoveSim`, the old movement harness behind it. The checkpoint format (`PTCK` v1) has a golden digest on native and wasip1, and a bounded reader.
    - **`e6220c9`:** version 3 replay journals.
      - Contents: the `sim_id`, a starting checkpoint, and per tick the joins, inputs, leaves and world edits in the order the simulation received them.
      - Replay: `verify_and_bisect_replay_with(&journal, &mut sim)`.
      - Eviction: up to a checkpoint, past `max_frames` or 16 MiB of events. A tick over 64 KiB restarts the journal.
      - Loading: hardened against hostile bundles.
      - Studio and MCP: `replay_evidence_check` also records, reloads, replays and bisects a v3 built-in match (`sim_*` fields, digest `b427a580…` on native and wasip1). Studio shows it on a second line; the MCP stdio test asserts it.
    - **`f5763a0`:** the host.
      - `DedicatedServerHost<S = BuiltInMoveSim>` with `with_sim`.
      - Inputs are applied sorted by peer, input tick and arrival.
      - A player refused over its inputs leaves before the step.
      - `edit_sim` records world edits such as shard takeovers.
      - `journal_error()` and `journal_restarts()`.
      - Tests run a game simulation end to end past `max_frames`, with tamper bisection and a sim ID mismatch.
    - **Departures from the spec:**
      - one trait for live play and replay;
      - ordered per-tick events instead of separate join and raw-input lists;
      - no preset `sim_id` field, because the simulation is chosen in code;
      - an over-cap tick restarts the journal instead of dropping inputs.
    - **Measured** (`v3_journal_cost`, ignored test, Ryzen 7 9700X, release): recording costs nothing measurable.
      - With 64 players sending an input every tick and 1,024 entities, a step takes about 2.0 ms at p50, recording on or off.
      - With 128 players it takes about 3.6 ms, and the journal keeps the newest 1,600 ticks. Under the first design (a per-frame share of 16 MiB / `max_frames`), it would have restarted every tick from about 95 players.
    - **New Known gap:** an `edit_sim` on a world over about 48 KB of checkpoint restarts the journal each time. The built-in simulation's checkpoint stops recording past about 6,800 entities.
    - **Mutation-checked:** removing the Restore, the input sort, the restart, the pre-step refusal, the frame cost cap, the legacy-mix check, the input cap, the join placement check or byte eviction each fails a test.
    - **Verified at `f5763a0`:**
      - fmt;
      - Clippy `-D warnings` on every engine_net variant (wasm32 and wasip1 included) and on `engine_core`, `engine_mcp`, `engine_editor`, `engine` and `engine_scene`;
      - `engine_net --features quic,test-hooks`: 113 lib tests plus integration tests;
      - 69 wasip1 lib tests under wasmtime;
      - MCP stdio `net` and editor `net_panel`;
      - cargo-deny;
      - `browser_transports.mjs` 8/8 in Chromium 159 and Firefox 159, and `browser_session.mjs`.
    - **CI on `27feda5`:**
      - **Format check failed** on a line in a `quic_adapter` test I committed unformatted in `8b1509c`; fixed in `6f2bacf`.
      - **Windows failed** `websocket_echo_roundtrip_and_backpressure`. Its server closed with an unread frame, and on Windows that reset can lose the echo. Fixed in `7089b0b`, verified on Linux only.
      - **Browser 2D** failed at the runner's apt step (exit 100, infrastructure).
      - **Frame budgets** is the known SwiftShader p95 miss.
      - The wasmtime step's result is not readable without a token.

26. **CI on `42e09b7`.**
    - **Windows failed to build** the `dedicated_subprocess` test: `ReplayEvent` was imported for the Unix-only SIGTERM test, so it was unused on Windows and `-D warnings` stopped the build. Because cargo builds every test target before running any, no Windows tests ran, so the `7089b0b` WebSocket fix is still unverified there. Fixed in `4d87cb1`: the Unix test names the type by path.
    - **`engine_audio` warned of an unused `engine_platform`** on native builds; only the wasm32 output uses it. It is now a wasm32-only dependency (`0ce3d62`). Clippy is clean on native and wasm32, and the 29 native tests pass.
    - Format, Clippy, tests and license audit; macOS; wasmtime; and the Mesa Vulkan and GL readback jobs all passed.
    - **Browser 2D passed.**
    - **Frame budgets:** `town_day` and `navigation_town` missed only the SwiftShader GPU-window p95 (77.5 ms and 95.2 ms against 66.7 ms). Their CPU frame p95 passed (4.4 ms and 9.6 ms) and `breaches` was empty. This is the known hosted SwiftShader miss; the budgets were not changed.

27. **E. Two-namespace netem soak (`3e0d14b`), sudo approved for this only (hub #2441).**
    - **`net_soak` example:** QUIC and WebSocket bots against `patina-net-server`. Each joins through the session handshake, sends an input every tick and reconnects with its resume secret. It reports, per network profile and transport, state delay (arrival minus server tick time, against the quietest moment), state gaps, reconnects and server metrics. `--verify-replay` checks an exported journal.
    - **`tools/net_verify/netem_soak.sh`:** `patina-a`/`patina-b` joined by one veth pair (10.99.0.1/2) created inside the namespaces. It cycles six netem profiles on the two veth ends: clean; broadband 20±5 ms with 0.1% loss; wifi 40±20 ms with 1% loss, duplication and reordering; mobile 80±30 ms with 3% loss and 4 Mbit/s shared; bad 150±50 ms with 8% loss, duplication, 0.1% corruption and reordering; and a 15 s total outage.
    - **Host safety:** links, addresses, routes, rules, qdiscs and namespaces are recorded before setup, after setup, every 5 minutes and after teardown; any difference stops the soak, as does DBZFE or Clipper stopping. Every trial so far set up and tore down with the host namespace unchanged.
    - **Trials (6 QUIC + 2 WebSocket bots, `fps` preset):**
      - **Recovery from the outage works:** QUIC bots rejoined as the same player about 5 s after the link returned, and WebSocket bots kept their connection.
      - **QUIC states go stale under loss:** with 8% loss, state delay was 300 ms at p50, 3.2 s at p99 and 4.4 s at most. That fits states queuing in quinn's 64 KiB datagram send buffer behind a collapsed congestion window (several seconds of 60 Hz state).
      - **The WebSocket fallback delivers the outage's backlog:** after the outage it delivered about 15 s of stale states (p99 delay 16.6 s) before returning to 1 ms. This is the known stale-shedding gap, here on the native server path.
      - A first trial seemed to show QUIC never recovering. That was my client stalling on a blocking metrics scrape; it now scrapes on its own thread.
    - **3-hour soak, collected 2026-12-11 (`target/netem-soak/run-20261211`, built from `ec014fd` plus local changes, so before `279543a`):** 12 QUIC + 4 WebSocket bots, `fps` preset, seven 10-minute profiles cycled (clean, broadband, wifi, mobile, bad, 15 s outage, recovery), 10,806 s. The driver exited 0.
      - **Host safety:** the setup and teardown host diffs are empty ("host state identical to before"); `ip netns` lists nothing and no veth remains; DBZFE (`2923862`, `3594260`) and Clipper (`2475629`) kept their PIDs throughout. Nothing outside the two namespaces was touched.
      - **Server:** 648,027 ticks, tick p50/p95/p99 118/259/369 µs, 0 anomalies, 18,883 packets rate-limited, 72 MB in / 535 MB out; the exported journal replays (2,042 frames verified, no divergence).
      - **QUIC state delay (p50/p95/p99):** clean 71/166/169 ms; broadband 92/279/406; wifi 110/313/333; mobile 274/514/783; bad 475/2,645/3,665 ms (max 5.7 s). States queue under loss, as in the trials.
      - **WebSocket state delay:** clean 156/169/171 ms up to bad 714/3,344/5,516 ms. No WebSocket bot ever disconnected; after each outage, TCP delivered the backlog (outage-recovery p99 13.6 s, max 36.5 s). That is the server→client side of the stale-shedding gap; the browser/client side was fixed in `279543a`, after this build.
      - **Problem found, QUIC rejoin after an outage is slow and uneven:** after the three 15 s outages, all 12 QUIC bots were back after about 2 min the first time, 20+ min (2 bots still out into the next clean profile) the second, and about 5 min the third. Meanwhile each missing bot's reconnect closed about once a second (7,354 "QUIC connection closed" events in all; 8,255 offline bot-seconds of 129,600), 3 handshakes timed out and one resume was refused as expired. The server's rate-limited count jumped at each outage (5,887, then 12,151, then 18,883), so the leading suspect is the server rate-limiting or refusing reconnects from the same address while the old connection is still timing out. The trials' "rejoined in about 5 s" held for 6 bots, not 12. Not yet investigated; it needs a fix and a re-run (sudo for another soak needs Peter/Matthew).
      - All 16 bots were welcomed at the end.
    - **Slow QUIC rejoin, root cause found and fixed (hub #2497, no sudo):**
      - **Cause:** a QUIC client never learned that the server had refused its handshake. On a refusal the dedicated host sends `Reject` and disconnects at once; the QUIC I/O thread handed the `Reject` to a lane-writer task and then closed the connection before that task had written anything, and quinn's close discards unsent stream data. The close reason ("rejected: resume_invalid: ...") was sent, but the native client reported every close as plain "QUIC connection closed". `net_soak` (like any game following the documented pattern) drops a refused resume secret only on `Rejected`, so a bot whose resume was refused kept presenting the dead secret and was refused again every ~1.5 s, until a `Reject` happened to arrive. That matches the soak: after the first outage, 480 closes and exactly 8 welcomes, each paired with one visible reject; the one expired resume in `soak.err`; and a bot in "bad" that stayed out for minutes.
      - **Reproduced** deterministically on loopback with no loss: `tests/quic_refused_resume.rs` (a resume with an unknown secret) fails on the old code with only `Disconnected { "QUIC connection closed" }`.
      - **Fix (two layers, each passes the test alone):** the QUIC server, on a deliberate disconnect, finishes the peer's reliable streams and waits up to 1 s (`CLOSE_FLUSH_WAIT`) for them to be acknowledged before closing (the `Disconnected` event is still reported at once; the peer slot is held until the close). The QUIC client now reports the server's close reason (`QUIC connection closed: <reason>`, bounded to 256 bytes, control characters removed). `SessionClient` turns a "rejected: <code>: <detail>" close reason into `SessionEvent::Rejected` when no `Reject` arrived (`RejectCode::from_name`). Unit tests in `session_client.rs` and `quic_adapter.rs`; the session tests also pass under wasmtime.
      - **Not identified individually:** what first spent or expired each refused secret in the soak (the old logs only say "connection closed"); an expired secret (offline over the 120 s resume TTL) is one seen path. With the fix, a refused resume falls back to a fresh join within one attempt.
      - **Loopback relay** (no sudo): `scratchpad` UDP relay with loss, 150±50 ms jitter, duplication and outages between `patina-net-server` and `net_soak` reproduced the soak's "bad" state delays (p99 3–5 s) but not a spent secret; 12 bots rejoined as the same player ~5–6 s after a 15 s outage before and after the fix.
      - **Deferred:** a netem soak re-run needs separate sudo approval (Peter/Matthew); later approved (#2510) and run below.
    - **Verification soak, collected 2026-12-12 (`target/netem-soak/run-20261212-verify`, binaries at `3e2a114` with the `3e40b13` refused-resume fix, under #2441's sudo limits only):** same driver and shape as run-20261211: 12 QUIC + 4 WebSocket bots, `fps` preset, seven 10-minute profiles, three 15 s outages, 10,806 s.
      - **Host safety:** the setup and teardown host diffs are empty ("teardown: host state identical to before"). `ip netns` lists nothing afterwards and no veth remains. DBZFE (`2923862`, `3594260`) and Clipper (`2475629`) kept their PIDs throughout. Nothing outside `patina-a`/`patina-b` was touched, and there were no unexpected events.
      - **QUIC rejoin after each outage, the fix's check:**

        | Outage | This run | Old baseline (run-20261211) |
        |---|---|---|
        | 1 | all 16 back by +75 s from the outage start | about +135 s |
        | 2 | +76 s | 2 bots still out after 20+ min |
        | 3 | +75 s | about +316 s |

        No QUIC close was logged more than 60 s after recovery. All 16 bots were welcomed at the end.
      - **Resume-window finding, unchanged and open for a decision:** 0 same-player resumes (and 0 new-player resumes) in all three outages. Every QUIC bot's resume was refused as `ResumeInvalid` ("Invalid or expired resume token"): 12 refusals per outage, 36 in all. Each bot then rejoined as a new player (48 QUIC welcomes = 12 initial + 36). The refusal now reaches the client (the `3e40b13` fix), so it no longer stalls, but the 15 s outage plus reconnect still loses the player's session. Not changed here.
      - **Server:** 648,028 ticks, tick p50/p95/p99 120/180/203 µs (before: 118/259/369), 0 anomalies, 18,892 packets rate-limited, 74.5 MB in / 731.8 MB out. The exported journal replays: 2,017 frames verified, no divergence.
      - **QUIC state delay p50/p95/p99 (max):**

        | Profile | p50/p95/p99 (max) |
        |---|---|
        | clean | 17/36/38 ms |
        | broadband | 43/59/64 |
        | wifi | 64/110/141 |
        | mobile | 181/475/867 (2.4 s) |
        | bad | 466/3,460/4,030 (6.1 s) |
        | outage recovery | 11/25/27 |

        States still queue under heavy loss, as before.
      - **WebSocket:** no WebSocket bot disconnected. State delay ran from 108/126/129 ms clean up to 1,009/5,199/7,427 ms in the bad profile. After the outages TCP still delivered the backlog: outage-recovery p99 11.4 s, max 43.0 s. **These binaries predate `da3d6eb` (server sheds a stalled WebSocket peer's states) and `93e7219` (native client sheds while its server is stalled), so this backlog does not measure those fixes.**

28. **P1-1: rigs and spline terrain rebuild only when they change (`79af10c`).**
    - Both bridges kept re-tessellating every authored rig and hill on every tick. They now keep what each entity was built from: its config, placement bits, the sizes of cropped attachment images, and whether its mesh children still exist. Any change rebuilds it; nothing else does. The shared pieces live in `engine_render::oblique_sync`.
    - A playing rig still rebuilds each tick, since its pose changes. A cropped attachment rebuilds when its image finishes loading or is replaced.
    - Tests count rebuilds for a static hill (once in 120 ticks; again on move, node edit, lost child, hide and show), for paused against playing rigs, and for an image that loads late. Each guard was mutation-checked.
    - Release measurement, 20 paused puppets and 20 static hills: 120.6 µs per tick before, 17.9 µs after.
    - GPU readbacks passed on Mesa Vulkan and GL; `puppet_workshop` and `rolling_ridge` passed in Chromium on WebGPU and WebGL2.
29. **P1-5: sprite atlases may use the WebGPU side (`a987fdf`).**
    - PNG sources and packed PNG/PSD atlases go up to 4096 px. An atlas that fits 2048 × 2048 is still packed within it, so existing content and WebGL2 devices are unaffected. Layered PSD documents stay at 2048 px (every layer is decoded).
    - Pages past 2048 px are flagged `webgl2_fallback_exceeded` with a plain note in `warnings` in the shared preview. MCP returns it and Studio shows it; native Aseprite pages, which already reached 8192 px, are covered too.
    - The packer and the MCP animator crop now use checked `u64` arithmetic and `try_from`.
    - The spec's `gpu.rs` change was not needed: `using_resolution` already lifts the texture limit to the adapter's.
30. **P1-6a: exported sprite actors stop at walls (`a6bc872`).**
    - The exported player moved the actor by writing its `Transform`, so it walked through solid tiles and hitboxes. `engine_sprite::drive_actor` now moves an actor with a solid collider, or solid sprite hitboxes, as a `Character2d`; an actor with neither still moves freely. Actors the player switches away from stop.
    - Test: an actor at x = 16 held toward a wall at x = 48 rests at x = 44, while a collider-free actor travels the full 96 px. It fails with the old movement.
    - `authored_scene` still passes in Chromium on WebGPU and WebGL2.
    - The spec's renaming of the export menu to "Export sprite scene" was not done. The real-game export work (queue item 3) is meant to make "Export game" accurate.

31. **P1-4: the ECS replication plugin plays against a real server (`9d3ba8c`).**
    - `NetReplicationPlugin::remote_client(preset, transport, session)` joins `patina-net-server` or any `DedicatedServerHost` over any client transport through the session handshake. The `Welcome` supplies the player and avatar; queued inputs go out each fixed tick once welcomed; snapshots land in the ECS world. Refusals and disconnect reasons are kept on the resource.
    - Tests (`tests/ecs_remote_replication.rs`): a headless App joins a real host over QUIC with TLS 1.3 and over the WebSocket fallback, holds right for 20 ticks, and its ECS avatar matches the server's position. A plaintext WebSocket join without the server's opt-in is refused and reported, with nothing sent. Mutation-checked (no input sent, no snapshot applied).
    - The in-process path is unchanged; its test passes natively and under wasmtime on `wasm32-wasip1`. Clippy is clean with and without `quic`, on wasm32 and on wasip1.
    - The spec's remote client sent raw `MoveInput2d` bytes, which the real server drops; this one goes through the session.
    - **Not done:** the spec's ECS listen-server host. It needs an in-memory transport pair that the host and the local player can each own (`SimulatedLink` needs both ends pumped together). Filed as open item 6.

32. **Real-game export, slice 1: shared starter pack (`44da502`).** The tile palette, the `sample.npc` / `sample.player_spawn` / `sample.prop` components and the starter prefabs moved from `engine_editor` to `engine_scene::starter`; Studio re-exports them. MCP sessions now register them and `patina.behavior`, so an agent can describe, search and edit Meadowbrook's guide, props and spawn (before, MCP could not resolve them). Test: `meadowbrook::agents_can_inspect_and_edit_meadowbrooks_starter_components`.
33. **Real-game export, slice 2: painted tile layers (`0d82e47`).**
    - The starter art atlas composition moved out of the Studio viewport into `engine_scene::starter_art` (feature `starter-art`), with the starter PNGs (`crates/engine_scene/assets/starter`). Studio's `atlas_uvs` and Wang tables now come from `engine_scene::starter`, so Studio and games cannot drift.
    - `engine_tilemap::starter` builds painted layers as a tilemap with Studio's rules (plain tiles, plus dirt paths and tall grass blended on a half-tile dual grid). Export writes `assets/patina/starter_atlas.png`; the player draws the layers and makes the Collision layer solid (`starter::collision_kind`, Play mode's rule). Layers painted from their own tileset image are refused.
    - Proof: builder tests (dirt patch, 16 px grid, Meadowbrook); MCP paints and exports with the exact Studio atlas; a painted Linux export copied out of the project boots with `tilemaps=1 tile_colliders=1`; `tools/export_verify/painted.mjs` found the meadow tile pixel-exact and the tall grass blended in Chromium WebGPU and WebGL2.
    - Next: starter props, NPCs and the player spawn (visuals, solidity, `Character2d`, camera follow), then scripts and dialogue, then lights/materials, then the Meadowbrook proof.

34. **Real-game export, slice 3: starter actors (`7f7e729`).**
    - `engine_sprite::starter_play`: starter player spawn, characters and props get sprites from the starter art (feet on the tile's bottom centre, y-sorted). The first spawn in scene order is a physics player at `move_speed`; solid props block with a box matching Play mode's 0.62-tile radius; characters walk Play mode's patrols. Export accepts `sample.npc`, `sample.player_spawn` and `sample.prop`.
    - Camera follows the player inside the painted map with the clamp Studio's Play mode now shares (`starter::clamp_camera`, `starter::painted_bounds_px`). The game view is 320 x 180; Studio's Play frame is 640 x 360, so the game shows a smaller window of the same map (Camera2d zoom is whole-number only).
    - `sample.npc` gained `look` (villager/guide), because export flattens away the prefab name Studio used to choose the art. That changed the starter prefab fingerprint, so the bundled Meadowbrook replay was re-pinned: with the old fingerprint ignored it still reaches the recorded checkpoint digest.
    - Proof: `engine_sprite/tests/starter_play.rs` (wall, oak, first spawn, patrol span; mutation-checked); MCP export keeps flattened starter components; a Linux export with `--smoke-move 1,0` stops at the wall (`player=232,96`); `tools/export_verify/starter.mjs` passes on Chromium WebGPU and WebGL2; `tools/export_verify/build_scenes.py` rebuilds the proof scenes through MCP. The original authored-scene export (`authored.mjs`) still passes on both backends.
    - Next: scripts (`patina.behavior` packaged and compiled, E/Space interact, dialogue banner), then lights/materials, then the full Meadowbrook proof.

35. **Real-game export, slice 4: scripts; Meadowbrook exports and plays (`85f340e`).**
    - `engine_script::scene_play`: Script Workspace compiler registry, 20 Hz authority tick, nearest scripted entity within 1.85 tiles, `say` to the local player. Export accepts `patina.behavior`, compile-checks every attached script (file and line of the first error) and instance parameters, and ships sources in `scene.json` under `scripts`. The player runs scripts on an integer-nanosecond 20 Hz clock; E/Space talks; a hint and a dialogue banner use the examples' pixel font (now proportional). Studio shares the parameter conversion, radius and speaker name.
    - The `authored_scene` player now needs `script text` features (release workflow, docs and export hint updated; xtask reads required features).
    - Proof: scene_play unit tests; MCP exports the unchanged Meadowbrook template with its script and refuses a broken one at `guide.pscript line 7`; Studio's export path exports Meadowbrook; a Linux export walks to Rowan and prints his greeting (`--smoke-interact`); `tools/export_verify/meadowbrook.mjs` passes in Chromium WebGPU and WebGL2 (hint, E, greeting text in the console and on screen). Original `authored.mjs` still passes.
    - Not yet played by exports: script tweens, camera cues and other domain commands; Studio's export is still synchronous on the UI thread; export reads saved scripts, not unsaved drafts. Next: lights/materials and colliders, then non-blocking Studio export and the remaining parity items (slice 6).

36. **Real-game export, slice 5: colliders, point lights, materials (`5be02c6`).**
    - Export accepts `engine.collider2d`, `engine.point_light2d`, `engine.material2d` and `engine.tile_surface_filter`. Material definitions are validated and shipped with their shader and textures (the player's `MaterialPlugin` binds them by path). Point lights turn on the additive PostLights pass at the Medium look, GL capped at Medium so WebGL2 shows them. Spot lights are refused (they need the calibrated ADR-0007 lit look). Authored colliders replace starter boxes. The player needs `materials` too.
    - Proof: starter_play test (authored cottage collider wins); MCP tests (collider + point light export, spot refused, material ships with shader, invalid definition refused); Linux export stops at a collider-only fence (`player=168,96`); `lit.mjs` (luma 246 near the lamp vs 199 away) and `material.mjs` (426/426 texels dyed, plain sign exact) on Chromium WebGPU and WebGL2; painted/starter/meadowbrook/authored checks re-run green.
    - Gaps: Studio's map viewport does not draw lights or materials (the game shows more than Studio); native material and light rendering is not image-checked (headless smoke does not render); spot lights and dynamics are not exported. Next: slice 6, parity cleanup (non-blocking Studio export, dry-run preflight).

37. **Real-game export, slice 6: shared dry run and background export (`a165910`).**
    - `preflight_export` runs every export check without writing and returns an `ExportPlan` (entities, painted tile layers, scripts, asset files, estimated bytes, player ready, warnings). MCP `scene_export` takes `dry_run` (tool is now `PreviewOrWrite`: read-only sessions may dry-run, real exports need `--write`). Refusals naming an entity get `path: scene/entities/<id>`.
    - Studio's Export window checks on open and on target/scene change, shows the plan or the blocker, disables Export until the check passes, and runs checks and exports on a worker thread with a spinner.
    - Proof: MCP read-only dry run of Meadowbrook (script, entity count, 1 asset file, nothing under `exports/`), read-only export denied, spot-light refusal path; Studio panel test (check runs off the UI thread, not repeated for an unchanged scene, background export digest equals a direct export). Meadowbrook and material browser proofs on WebGPU/WebGL2 and the Linux lit/Meadowbrook smokes re-run green.
    - Gaps: export errors are still message strings inside the structured MCP failure (one `export_error` code; entity path only when the message names one), not per-issue codes; Studio's Play view is 640×360 while games are 320×180; script tweens/camera cues, dynamics and spot lights are not exported; Studio's map viewport does not draw lights or materials. Item 3 is otherwise done; moving to item 4.

38. **WebSocket clients shed stale datagrams under congestion (`279543a`).**
    - The browser client stops handing frames to the socket while `bufferedAmount` is at 4 × (64 KiB + 16), the native write buffer's size, and flushes on poll. With lane shedding (`WsFallbackAdapter`), at most half the send queue holds unreliable frames and the oldest is dropped for a newer one (native and browser). Dropped frames move from `packets_sent` to `packets_dropped_stale`.
    - Proof: two unit tests (queue keeps the newest states and never drops reliable ones; an unconnected adapter keeps 8 newest of 100, 92 shed); `browser_transports.mjs` congestion step in Chromium and Firefox: 128 kept, 372 shed, states 372–499 arrive in order. Full browser transport check and `engine_net` tests pass.
    - **Server side (hub #2519):** reproduced at HEAD first: a peer that stopped reading for 900 ticks of 1200-byte states (a 15 s outage at 60 Hz, about 1 MiB) got all 900 afterwards, oldest first, with 0 shed; the kernel's autotuned send buffer absorbed it, so the server never saw backpressure. Fix: each accepted peer may hold at most `MAX_WS_UNSENT_KERNEL_BYTES` (16 KiB) unsent in the kernel (`TCP_NOTSENT_LOWAT` on Linux/Android through `socket2`, already in the tree; `SO_SNDBUF` elsewhere). Past it the existing backlog path sheds states into `packets_dropped_stale`; reliable frames still wait in the bounded write buffer and are never dropped. `send` now retries a backlog's flush before shedding, so states are only shed while the socket really refuses. Test `a_stalled_peer_sheds_states_instead_of_receiving_the_backlog_stale`: 55 states arrive (what the capped kernel buffers held), 845 shed, sent + shed counts every state once, the mid-stall reliable message arrives once, and the first state after the peer catches up is delivered. Mutation checks: without the cap it fails "nothing shed"; without flush-before-shed it fails "the fresh state was shed". 20/20 repeat runs pass. `browser_transports.mjs` 16/16 in Chromium and Firefox, two runs. No Studio/MCP surface changed (existing counters).
    - Still not covered: macOS and Windows (the `SO_SNDBUF` path) were not run; the netem soak running now predates this change, so its WebSocket outage backlog is not re-measured (no new netem run is approved); the native client's own kernel send buffer is now capped too (below).
    - **Native client side (hub #2525):** reproduced at HEAD first: with the server not reading, a native `WsFallbackAdapter` handed 3000 states of 1200 bytes (3.6 MB) to the socket and all 3000 arrived afterwards, 0 shed; the queue's lane shedding never ran because the worker moved every frame into tungstenite's write buffer and the autotuned kernel buffer. Fix: the client's socket gets the same `bound_unsent_bytes` cap (`MAX_WS_UNSENT_KERNEL_BYTES`), and the worker stops handing frames to the socket while a write or flush would block, so they wait in `outbound`, where the existing lane shedding keeps the newest and never drops reliable frames; counts stay in `packets_dropped_stale`. After: 272 of 900 and 273 of 3000 arrive (bounded, independent of the stall's length), the newest last. Test `a_native_client_sheds_states_while_its_server_is_stalled` (1200 states: shed > 0, sent + shed counts each once, newest arrives, mid-stall reliable arrives once, fewer than 400 delivered). Mutation checks: without the cap "nothing shed"; writing while backlogged delivers 489. 20/20 repeat runs; 149 `engine_net` tests; `browser_transports.mjs` 16/16 twice (it drives the Wasm client, not this native one).

39. **ECS listen server (`240f34a`), the rest of P1-4.**
    - `memory_pair` (each end pumped on its own) + `ListenServerPlugin`: the host's `DedicatedServerHost` serves remote players on any transport and its own player in memory through `MultiTransportAdapter`; the host's player joins via `NetReplicationPlugin::remote_client`, so it takes the same handshake, authenticator, inputs and snapshots. `run_listen_server_check` backs MCP `net_preset` op `listen_check` and Studio's **Run listen server check**.
    - Proof: `tests/ecs_listen_server.rs` (host + remote in memory and over the WebSocket fallback, both moving, both worlds settle on the server's positions; mutation-checked; the in-memory test passes under wasmtime on wasm32-wasip1); MCP read-only `listen_check` test; memory pair unit tests.
    - Native-vs-Wasm state digest of the listen check (hub #2514): `ListenServerReport::state_digest` is a SHA-256 over a fixed-width encoding of the end state (tick counts, the server's replicated entities in ID order, both games' views of both avatars as `f32` bits, snapshot counts). Measured independently it is `4419e022…87eb` on x86_64 native and on wasm32-wasip1 under wasmtime; `the_listen_check_passes_for_coop` pins it, so a divergence on either target fails. Listen host over QUIC (hub #2519): `a_host_plays_on_its_own_listen_server_with_a_remote_player_over_quic` mirrors the WebSocket test with a pinned loopback `QuicServerAdapter`/`QuicClientAdapter` and `Net::coop()` unchanged (no unencrypted opt-in). It proves one host `DedicatedServerHost` serves a TLS 1.3 QUIC peer and its own in-memory player through `MultiTransportAdapter`, both move, and both worlds settle on the server's positions. Mutation check: dropping only `QuicServerAdapter`'s datagram sends fails just this test (the in-memory and WebSocket ones pass); 10/10 repeat runs pass. Still not covered: a listen host with a WebTransport remote player. The existing harness has no native WebTransport client adapter (the loopback check uses a raw session helper; the browser adapter is wasm-only) and `browser_session.mjs` drives a dedicated server, not a listen host, so it would need new harness code.

40. **Item 4 started: audit claims reproduced against `bad7866` (hub #2472).** An 18-agent pass reproduced each claim in `patina-studio-robustness-audit-2026-12-11.md` and `patina-scripting-audit-2026-12-11.md` with a test, and a second agent checked each verdict. Counts in the audits were not trusted; only claims with a failing test at HEAD are fixed. Of 100 claims, 74 reproduce, 21 are not bugs and 5 are already fixed (scripting P0-2d, a 10^4-file `extends` chain, was unclear and was resolved in hub #2525: it reproduces, see below) (e.g. Studio P1-6a/b/d, P1-2b/c, P0-2a symlink-loop crash, scripting P2-1/P2-3 overflow claims).
    - **Fixed (hub #2525), a deep `extends` chain blew up time and memory (scripting P0-2d).** Measured at HEAD with generated chains: compile time was quadratic (0.06 s at 1,000 empty files, 0.95 s at 4,000; about 6 s projected at 10^4) because the cycle check walked every object to its root, and memory was quadratic because each level copies its ancestors' members (peak RSS 195 MB at 1,000 one-`state` files, 764 MB at 2,000; about 19 GB projected at 10^4, an out-of-memory abort); the compile order also recursed once per level. Fix: `MAX_INHERITANCE_DEPTH` (32) policy cap, one PS0107 "Inheritance chain too deep" on the first object past it, and cycles and depths found in one memoized pass (no redesign of inheritance). `tests/script_nesting.rs` `a_deep_extends_chain_is_refused_with_one_diagnostic`: 33 levels compile; 34 and 10^4 files give exactly one diagnostic on a 1 MiB stack; a 10^4-file cycle is still reported as a cycle; passes under wasmtime. Mutation check: without the cap it fails at 34 files.
    - **Fixed `a67ba41`, scripts nested too deeply overflowed the stack (scripting P0-2a/b/c).** 100,000 parentheses, a 100,000-term `+1` chain, 200,000 `-` or 20,000 nested ifs (all under the 256 KiB scene cap) aborted Studio, export preflight or a game; so did endless proc recursion with raised limits. Parser cap `MAX_NESTING_DEPTH` 128 (counts operator-chain steps too, which the audit's proposed fix missed), VM cap `MAX_VM_NESTING` 256. `tests/script_nesting.rs` runs on a 1 MiB stack, aborts with the caps removed, and passes under wasmtime.
    - **Fixed `eff7f64`, corrupt checkpoints (scripting P0-5a/b).** Missing declared state/params restored as Void; `u64::MAX` counters panicked on the next line spoken. Restore validates fields, counters (1..=2^62) and timer orders; allocation is checked; `schedule_trigger` returns `Result`. `tests/checkpoint_restore.rs` fails with the checks removed.
    - **Fixed (path slice), Studio file operations left the project (Studio P0-1a/b/c/e/f/g, P2-1a).** Creating a script named `../x` or an absolute path, moving to `../outside`, renaming to an absolute path, a scene whose `patina.behavior.asset` is `../victim.pscript` (read on open, deleted by Trash, overwritten by Save) and a tileset `../../../../tmp/x.png` all reached files outside the project. New `engine_scene::project_path` (`validate_rel`, `resolve_rel` for scene-relative `..` that stops at the project folder, `confined_join`, which also refuses symlinks out). Every `FieldKind::Asset` value is now validated as a project-relative path in the registry, so MCP `set_property`, the Inspector and loaded scenes get the same refusal. Studio create/rename/move/trash/undo, file relocation, script save/load/open, `set_layer_tileset` and the viewport's PNG loader all go through it. `renamed_atlas` no longer subtracts pointers (hard rule 1); it picks the occurrence whose replacement changes exactly `meta.image`. `tests/project_path_confinement.rs` (6 tests) all fail on the old code.
    - **Fixed (Trash slice), Trash and Undo File Action lost work (Studio P1-1a/b1/c/d).** Trash read the file into RAM and deleted it (gone on exit or crash); its sidecar stayed orphaned; Undo of Trash overwrote a newer file at the path; Undo of Create deleted a script edited since; file undo survived switching projects. Trash now moves the file and its companions into `.patina-trash/<n>/` (the scan skips dot-folders); Undo moves them back only if the path is free, else keeps the record and says why; Undo of Create removes only the untouched template; opening a project clears file undo; the Files panel logs a refused undo. `tests/file_trash_undo.rs` (5 tests) all fail on the old code. Also fixed Studio's web build, broken since `85f340e` by a call into `engine_sprite` (not linked on the web).
    - **Fixed (drafts slice), panel drafts lost on close (Studio P0-4a/b/c).** Material Editor text and applied revisions, Sprite Author settings and applied hitbox/settings revisions, and an unapplied animator state machine lived only in egui panel state; closing the window or opening another project dropped them with no prompt. Each panel now reports its unsaved drafts; Studio copies them into `StudioState::ui_unsaved_drafts` after every frame, `has_any_unsaved_changes` counts them, and the Unsaved Changes prompt's Save saves them first (the animator applies through the undoable property command; a failure keeps the window open) and Discard drops them. Tests in `material_editor`, `sprite_author` and `animator_panel` (the material and animator ones fail with the close-guard line removed).
    - **Material drafts moved out of the panel (hub #2565, slice 1 of 3).**
      - At HEAD the gap reproduced: the Material Editor's per-file drafts (`BTreeMap<(root, path), Draft>`) lived in the egui `MaterialEditor`. `StudioState` saw only the names, copied into `ui_unsaved_drafts` after each frame, and MCP had no read of unsaved drafts at all.
      - The store is now `engine_scene::drafts::MaterialDrafts` (native, `material-authoring`), held by `StudioState::material_drafts`.
      - The panel keeps only what it shows and edits through `open`/`set_text`/`apply`/`history`/`save`. A button that assigns the material to an entity is queued until the draft borrow ends.
      - `StudioState::unsaved_drafts()` returns an `UnsavedDraft::Material { path, text, unapplied, revision }`. `has_any_unsaved_changes`, the prompt's Save (`save_unsaved_drafts`, before the scene; a failure keeps the window open) and Discard (`discard_unsaved_drafts`) use the store directly. Per-file and per-project drafts behave as before.
      - The MCP session's `Materials` is now the same `MaterialDrafts` store: `material_*` call `edit_at`/`history_at`/`persist`, with the same revision checks. A new read-tier `unsaved_drafts` tool lists the session's unsaved drafts with the same serialisation as Studio's read (revision as a decimal string). `docs_search` indexes it and `material-authoring.md` documents it.
      - Tests: `material_editor` `an_unsaved_material_blocks_closing_until_the_prompt_saves_it` (rewritten on the store; reads the draft text with no frame drawn) and `material_drafts_stay_per_file_and_per_project`. The stdio test `unsaved_material_drafts_read_as_studio_reads_them_and_clear_on_persist` checks the tool is discoverable, a dry run leaves nothing unsaved, a committed edit reads equal to `StudioState::unsaved_drafts()` after the same edit, persist clears it, undo lists it again, it works in a read-only session, and unknown arguments are refused. That test fails with the tool's dispatch removed.
      - Boundary: drafts are per process. An MCP server is a separate process from a running Studio, so it reads its own session's drafts, not another Studio window's. Reading those would need an attached-Studio transport, which is not built here.
    - **Sprite author drafts moved out of the panel (hub #2565, slice 2 of 3).**
      - The panel's per-source `Draft` mixed document state with egui textures. It is now split in two.
      - `engine_sprite::project::SpriteDraft` holds the document, the import settings shown (unapplied until applied), the applied and previewed settings, and the last preview. `SpriteDrafts`, keyed by project folder and source, is held by `StudioState::sprite_drafts`.
      - The panel keeps a `View` per source: textures, playback, picks, the hitbox editor and the JSON box. It syncs through the draft's texture and playback epochs, so textures and playback reset at exactly the points they did before.
      - For each frame, `draw` takes the selected draft out of the store, so place and bind can use `studio`, and restores it at the end. After Discard, `forget_dropped` drops the views of dropped drafts and clears the selection, as before.
      - `StudioState::unsaved_drafts/save_unsaved_drafts/discard_unsaved_drafts` cover sprites (`UnsavedDraft::Sprite { source, settings, unapplied, revision }`), saving materials first, then sprites, then the animator, as before.
      - MCP's `Sprites` is the same `SpriteDrafts` store (`edit_at`, `undo_redo_at` and `persist` keep the existing revision checks and keep no preview, as before). `unsaved_drafts` lists sprite drafts too, including staged sources not yet persisted. Documented in `sprite-import.md`.
      - Tests: `sprite_author` `settings_and_applied_edits_are_unsaved_until_saved_or_discarded` (rewritten on `StudioState`; reads the unapplied settings with no frame drawn) and the existing sprite author tests on the store. The stdio test `unsaved_sprite_drafts_read_as_studio_reads_them_and_clear_on_persist` checks a staged source is listed, a dry run changes nothing, a committed edit reads equal to `StudioState::unsaved_drafts()`, persist clears it and undo lists it again. It fails with the sprite branch of `unsaved_drafts` removed.
      - The same per-process boundary as materials applies.
    - **Animator drafts moved out of the panel (hub #2565, slice 3 of 3).**
      - The Inspector animator's selection, selected draft and parked per-entity drafts moved from the egui `Panel` to `engine_editor::animator_drafts::AnimatorDrafts`, held by `StudioState::animator_drafts` (native). The panel keeps only its preview and name fields. For each frame, `draw` takes the store out of the state and puts it back afterwards.
      - The selection and parking logic is unchanged (`select` returns whether the preview resets). Save goes through `StudioState::save_unsaved_drafts`: materials, then sprites, then the animator, parked drafts first in entity order, each as its own undoable property command (one undo step each). Discard drops them as before.
      - `StudioState::ui_unsaved_drafts` and `StudioUiInteraction::unsaved_drafts`, the per-frame copy of the panel's state, are gone. `has_any_unsaved_changes` reads the store directly, so a draft counts with no frame drawn.
      - Read: `UnsavedDraft::Animator { entity (decimal string), definition }`.
      - Tests: the two `animator_panel` tests now run on `StudioState`. The unsaved test reads the draft with no frame drawn, checks the decimal entity ID, blocks closing, then saves and discards. The reselect test (#2514) is unchanged in behaviour: parked, restored, two undo steps, discard. They do not compile against the old code.
      - Boundary: the MCP session holds no animator drafts. Its animator edits are scene property commands that apply at once, and `animator_sample` takes a draft inline without keeping it. So the session's `unsaved_drafts` has none to list. Documented in `sprite-animator.md`.
    - **The "MCP has no read of unsaved panel drafts" gap is closed within one process (hub #2565).** Material, sprite and animator drafts are Studio state, read by `StudioState::unsaved_drafts()` and over MCP by `unsaved_drafts` for the session's own drafts, in the same `UnsavedDraft` shape. Not built: a separate MCP process cannot see a running Studio's in-memory drafts. That would need new IPC, a daemon or an endpoint, which was out of scope and not invented.
    - Earlier: Reselecting another entity no longer drops an unapplied animator draft (fixed, hub #2514): the panel parks each entity's unapplied state machine and restores it when the entity is selected again; the unsaved-changes prompt lists every parked draft, Save applies each through the undoable property command (one undo step each) and Discard drops them all (`animator_panel` test `selecting_another_entity_keeps_an_unapplied_animator_draft`, which failed on the old code with the clip back to `default`). The material editor and sprite author were checked and do not lose drafts on reselect: both keep a draft per document keyed by project and path, and switching only changes which one is shown.
    - **Fixed `bdb07d5`, tile edits at the edge of tile space (Studio P2-4a).** Flood fill and scene validation overflowed i32 near `i32::MIN/MAX` (debug panic; release filled one tile). Saturating window (`FLOOD_FILL_BEHIND`/`AHEAD`), checked neighbour steps, `unsigned_abs` in validation. `tests/flood_fill_bounds.rs` fails on the old code.
    - **Fixed (GPU slice), Studio GPU crashes (Studio P0-5a, P0-5a2, P0-5c, P0-5c-headless, P0-5d).** A PNG wider or taller than the device limit, or a 16-bit PNG, reached `create_texture`/`write_texture` and wgpu's default handler panicked; a window or `--headless --size` past the limit did the same; a missing window, surface, adapter or device hit `expect`. PNGs are now checked from the header before decoding (refused with a warning) and 16-bit channels are stripped to 8; the surface is clamped to the device limit; a headless size that is not a real pixel count or exceeds the limit is an error; startup failures end Studio with a message via `exit_error`. Tests: `runner::size_tests`, `viewport_gpu::external_png_tests`, `tests/headless_capture_size.rs` (panics in wgpu on the old code). Not done: a GL backend fallback for desktop Studio (P0-5d's suggestion) is a feature that needs its own GL test run.
    - **Fixed `e7cbd21` and (span slice), `usize` in saved script data (scripting P0-3a/b).** `ExecutionLimits` caps and `Span.start/end` (saved in ASTs, compiled behaviors and diagnostics) were `usize`. Both are `u32`; sources are capped at `MAX_SOURCE_BYTES` (16 MiB, one "Script too large" error); `Span::range()`/`text()` give checked slicing; Studio and tests slice through them. Golden JSON tests (limits, span) pass on native and on wasm32 under wasmtime; a value past `u32` is refused.
    - Gap closed (hub #2508, see below): Studio's Files-panel create/rename/move/trash now have MCP tools.
    - **Fixed (job-pool slice), a `JobPool` could give a different result from the serial path (scripting P0-1a/b/b2).** (a) The timer cap was checked at commit and rolled back to the invocation's own start, after later same-instance work had built on it: with a pool a bell rang twice where the serial path rang once. The cap is now checked during evaluation against what earlier commits left queued (carried in the pool's state tokens). (b) Handlers that reach a `SharedWorld` query ran on worker threads; they now go to the serial lane. (b2) A handler calling a procedure that touches the shared world was not flagged; `CompiledProc` gains `uses_shared_world` (serde default), and flags are computed on the linked maps through the call graph, so a child's override counts for inherited handlers. Tests: `tests/runtime_state_audit.rs` (5, native and wasm32 under wasmtime); the three audit tests failed on the old code.
    - **Fixed (autosave slice), a dirty map in another tab had no crash-recovery file (Studio P1-7a).** `tick_autosave` only looked at the active map, so painting on map A and switching to clean map B stopped A's minute timer and never wrote its `.autosave.json`. Parked maps now advance their own timers and write their own recovery files (same pause rules: not during Play or the recovery prompt). Test: `two_map_tabs.rs::autosave_protects_a_dirty_parked_map_while_the_active_map_is_clean` (failed on the old code). Still open (P1-7b/c/d): script, prefab and audio loop-point drafts have no recovery file at all; adding them needs a recovery prompt per document type, with MCP access, so it is a feature slice, not a one-line fix.
    - **Fixed (imported-sprite input slice), unchecked numbers from sprite files in the viewport (Studio P1-4c1/c2).** A frame's atlas page went through `as usize` (could wrap to another page on wasm32), `x + w` could overflow `u32` (a debug-build panic), and a zero-size page or `pixels_per_unit` of 0 gave infinite UVs. Page indices use `usize::try_from`, UV sums are taken in `f64`, and empty pages and non-positive densities are errors. Unit tests in `viewport_gpu/imported.rs`; the 32-bit page refusal can only be checked on a 32-bit build, which this crate's wasm target does not run tests on.
    - **Fixed (script checks slice), four scripting audit items.** P0-5c: a host query or pure procedure returning a value of the wrong type was stored in state, and the runtime's next checkpoint then failed its own restore; the VM now refuses it (PS0201, rolled back). P1-4a: `schema_hash` concatenated names with no framing (`x`,`Int` hashed like `xInt`) and ignored access footprints; strings are length-prefixed (`u64` LE), lists counted, and access hashed. A golden value passes on native and wasm32. This changes every artifact hash, so the bundled starter replay was re-pinned with `record_starter_replay` (llvmpipe): only the final digest changed; the clean frame is byte-identical. P1-3a: a second `proc` with the same name silently replaced the first; now PS0101. P1-6a: `patina.behavior` apply turned a non-string `asset` into the guide script and swallowed insert errors; both are now errors naming the field. Tests: `runtime_state_audit.rs`, `script_type_rules.rs` (all failed on the old code).
    - **Fixed (script syntax slice), silently accepted wrong code (scripting P1-1a, P1-2a).** `tile(...)` turned a non-number, an out-of-range value, an unknown or repeated name, or a missing `x`/`y` into 0; each is now a PS0001 error at the argument, and `-2147483648` (unwritable before) works. `on interact(player: Int)` compiled because handler parameter types were parsed and thrown away; `HandlerDecl` keeps them (`param_types`, serde default) and a mismatch is PS0104 with a quick fix. Tests in `script_type_rules.rs` (failed on the old code; pass on wasm32).
    - **Fixed (asset literal slice), `asset("...")` only worked as a state/param default (scripting P0-4).** Elsewhere it was `Asset<Any>`, so `set key = asset("keys/b.key")` or `key == asset(...)` on an `Asset<Key>` failed to compile. A literal now takes the kind its context expects (assignment, argument, return, the other side of `==`/`!=`), in its type and its constant; two different concrete kinds still do not mix. With this, every reproduced item in the scripting audit is fixed.
    - **Fixed (project scan slice), opening a project could hang or list phantom files (Studio P0-2b/c/d).** The Files scan followed symbolic links with `is_dir()`: two links to `.` made it effectively endless, one loop listed every file about 40 more times, and a FIFO named `*.prefab.json` (or `patina.project.json`) blocked the open forever. Entry types now come from `DirEntry::file_type()`; links are skipped (as `engine_sprite` already refuses them), only regular files are read, depth stops at `MAX_PROJECT_SCAN_DEPTH` (32), prefab names are read only up to `MAX_PREFAB_SCAN_BYTES` (1 MiB) and the manifest up to 1 MiB. Each skip is a `ProjectScanNote` with a stable code (`project.scan.symlink_skipped`, `.not_a_file`, `.too_deep`, `.prefab_too_large`, `.prefab_unreadable`) logged to the Console. MCP `project_files` now returns these notes (hub #2508). Tests: `project_scan_hardening.rs` (4; the audit's 3 failed or hung on the old code).
    - **Fixed (rename references slice), renaming a script edited the map behind the undo stack (Studio P0-3a/b).** Renaming or moving a `.pscript` rewrote `patina.behavior.asset` straight into the open map and, if the map was clean, saved it with the error ignored (`let _ =`). Scene undo could not revert it, and a failed save left the map clean but the disk stale. The rewrite is now grouped `SceneEdit::Set` edits on the map's undo stack (one step), the map shows unsaved, and nothing is auto-saved; undoing the file operation issues the reverse edits. Tests: `project_file_ops.rs` (3, failed on the old code). Maps in other tabs and maps not open were not updated by a rename. They kept the old path, and Play on them refused to start with no Problem shown. This was closed in item 65 (hub #2633). File operations got MCP tools in hub #2508.
    - **Fixed (idle loop slice), an idle Studio window used a whole CPU core (Studio P1-3, P2-3).** The event loop was `ControlFlow::Poll` forever. Measured under Xvfb on Meadowbrook: 10.00 CPU-seconds per 10 s idle before, 0 after. Studio now waits for input or for the repaint egui asked for (`WaitUntil`); warm-up frames and Play mode still run continuously, and the egui repaint callback no longer turns delayed repaints (cursor blink) into immediate ones. A skipped frame now asks for another: an outdated surface is reconfigured, a lost one recreated from a kept `wgpu::Instance`, a timeout retried; freed egui textures are released instead of dropped. The keyboard, Files-keyboard and screenshot acceptance runs pass windowed. Unit test: `runner::control_flow_tests`.
    - **Fixed (folder picker slice), Browse… froze Studio while the dialog was open (Studio P1-2a).** The New/Open project panel ran zenity/kdialog/osascript/PowerShell on the UI thread. The picker now runs on a named thread; the panel polls its result (asking for a repaint every 100 ms meanwhile, since Studio now sleeps when idle) and shows "Choosing…". Unit test in `new_project.rs`.
    - **Fixed (imported-sprite reload slice), viewport hot reload of imported sprites (Studio P1-4a, P1-4b2; P1-4b1 partly).** Changes were detected by (mtime, size) stamped after reading, so an edit during the read or a same-size edit within the timestamp's resolution was missed for good; stamps now count only once their mtime is 2 s older than the read, and until then the import is checked again. A failed import was re-read and re-parsed on the render thread every 350 ms; it now waits for its source, its `.import.json` or its folder to change. The failure is logged once per distinct error. Gap (P1-4b1): the error is not yet in Studio's Problems list or readable over MCP; that needs import validation outside the GPU renderer.
    - **Fixed (external texture slice), viewport PNGs never reloaded or unloaded (Studio P1-5a/b/c1/c2).** An external PNG (and its Aseprite `.json`) was loaded once per session: edits never showed, a PNG missing at first stayed blank after it was created, every project's textures stayed on the GPU after switching projects, and each kept a full CPU copy of its pixels. Each texture now has a probe: files are re-stamped every 500 ms (with the 2 s settle rule) and reloaded on change, a missing file is looked for again every second, switching project or scene drops the old textures, and only Aseprite sheets keep their pixels. GPU test `external_textures_follow_the_files_and_the_open_project` (llvmpipe; a mutation that disables the recheck fails it).
    - **Fixed (script draft recovery slice), unsaved script edits lost on a crash (Studio P1-7b).** Only maps had autosave. Unsaved `.pscript` drafts are now written every minute (same pause rules as maps) to `<script>.autosave.json` ({asset, source}). When the script is next loaded, a recovery file newer than the script that names it comes back as an unsaved draft, with a warning in the log; the file on disk is untouched until Save, and Discard returns to it. Save and Discard delete the recovery file. A stale file (older than the script) or one naming another script is ignored. Tests: `script_workspace::recovery_tests` (3). Still open: prefab and loop drafts (P1-7c/d), and drafts are not readable over MCP.
    - **Fixed (prefab and loop draft recovery slice), unsaved prefab and loop-point edits lost on a crash (Studio P1-7c/d).** The one-minute draft autosave now also writes dirty prefab drafts (the prefab JSON) and loop drafts (`{loop_start_samples, loop_end_samples}`, u64) to `<file>.autosave.json`. Reopening the prefab or sound brings a newer recovery file back as an unsaved draft (prefab ids must match; loop ranges must fit the track) with a log warning. Each draft removes its own recovery file on save, discard or rename. The shared rules (16 MiB cap, regular files only, ignore when older than the file) are in `draft_recovery.rs`, which the script drafts now use too. Tests: `prefab_editor` and `media_editor` recovery tests, `draft_recovery::tests`. Gap: drafts and recovery state are not readable over MCP.
    - **Fixed (import problems slice), broken imported sprites only showed as blank entities (Studio P1-4b1).** Studio's Problems list now has a warning for each entity whose `engine.sprite_source` or `engine.aseprite_tilemap` cannot be imported, e.g. "Entity #7 cannot draw `art/hero.aseprite`: no clip nope on sheet merged …". The check is the one MCP placement already uses: `engine_sprite::project::binding_sources` (behind `validate_binding`) and the new `tile_sources`, which also return the files read. `import_checks.rs` caches each result until one of those files changes, so validating again does not decode again. The stamp and settle helpers moved there from the renderer. Test: `tests/imported_sprite_problems.rs` (fixtures from testdata/aseprite). MCP: agents already get the same error from `sprite_reimport` and from scene placement. **Parity gap closed (hub #2503, see below):** MCP `scene_validate` now returns the whole Problems list.
    - **Mistake caught:** `6cafd74` (span `u32`) broke `xtask`'s `loc-check`, which I had not compiled; fixed in the next push. From now on I run `cargo check --workspace --all-targets` before pushing a type change.
    - Item 4: every reproduced scripting audit item is fixed. Every reproduced Studio and scripting audit item is fixed. Autosave covers maps, parked maps, scripts, prefabs and loop points. Unsaved material, sprite and animator drafts are Studio state, read over MCP within the owning process. Cross-process live reads are not built (hub #2565).
    - **Fixed (hub #2508), MCP parity for Studio's Files panel.** Studio's file list, its scan and the Files-panel operations moved from engine_editor into `engine_scene` (feature `project-files`, off for games): `project_files` (the list and `ProjectScanNote`s), `file_relocation` (disk relocate/Trash/restore) and the new `file_ops`. `file_ops` holds create script/rename/move/Trash/Undo File Action end to end (validation, refusals, disk, file list, tabs, undo records) behind `ProjectFileHost`; Studio's `StudioState` methods and MCP both call it, each as host (Studio: script drafts, prefab/loop drafts, tabs, banners, map path; MCP: its open scene). New MCP tools: `project_files` (read: entries with path/kind/folder/missing, `scan_notes`, next undo, paged by path) and `project_file_edit` (preview-or-write: `create`/`rename`/`move`/`trash`/`undo`, `expected_revision`, `dry_run`; structured `path_outside_project` / `file_operation_refused` errors; audited). Trash is Studio's recoverable `.patina-trash/<n>/`; there is no permanent delete. Rename-reference semantics are unchanged: the open map's `patina.behavior.asset` references get one grouped, undoable, unsaved `SceneEdit::Set` (`file_ops::point_script_references`); parked and unopened maps were not rewritten then (closed in item 65, hub #2633). Tests (`engine_mcp/tests/cases/file_ops.rs`): create/rename/move/trash over MCP and in Studio on two copies of Meadowbrook leave identical disk trees, listings and references, and four Undo File Actions return both to the template; dry run changes nothing and lists the references; `..`, a folder linked out of the project and trashing the open map are refused in both; scan notes match Studio's; a read session can list and preview but gets `permission_denied` for changes. The reference test fails if the MCP rewrite is disabled. Permission tier: Trash is `write` (recoverable through Undo File Action), as MCP has no destructive tier and Studio has no permanent delete.
    - **Fixed (hub #2503), MCP read parity for Studio's Problems list.** New read-tier MCP tool `scene_validate` returns `problems` (`severity` `warning`/`error`, `message`, `entity` as a decimal ID or null, `asset_ref`), plus `total`, `errors`, `warnings`, `truncated` (more than 256) and `revision`, for the open scene including unsaved edits. One code path: `engine_sprite::project_checks::scene_problems` (moved from `engine_editor/src/import_checks.rs`) runs `validate_scene` with the given validators, then `asset_problems` (imported sprite/tilemap import checks and LDtk sprite PNGs); Studio's `refresh_validation` and MCP both call it. Studio's default validator moved to `engine_scene::starter::StarterSceneValidator` (`StudioSceneValidator` is now an alias), and the project PNG lookup to `engine_scene::project_path::find_project_png`. Tests (`engine_mcp/tests/cases/validate.rs`): Meadowbrook has no problems in Studio or over MCP; a scene broken over MCP (off-map entity, missing Aseprite source, patrol with zero speed) lists identical problems over MCP before and after saving and in Studio, and undo clears them; a missing prefab is the same error in both. Limit: MCP runs Studio's built-in validators only; validators a game registers through a Studio `EditorPlugin` are not loaded by the `patina-mcp` binary (a custom host passes its own registry but not validators yet).

41. **Destruction Phase 0, seams (hub #2574, Matthew's order; plan `~/WorkDIR/codex-patina/patina-destruction-plan-2026-12-11.md`). No visible feature.**
    - **Crate:** new `engine_destruction`, the shared, solver-independent core. It depends only on `serde` and has no rapier3d or other big dependency. Its `side-view-2d` and `structure-3d` features name the per-dimension budget tables.
    - **Engine feature:** `engine/destruction` is off by default and in no other feature.
    - **Gate:** `tools/check_destruction_off.sh` (in CI) fails if the default engine graph, native or `wasm32-unknown-unknown`, contains the crate. It also fails if enabling the feature stops linking it. Mutation-checked: with `destruction` in the default features the check fails.
    - **Model:** fixed-width stable IDs (`StructureId u64` = owning entity, `PieceId u32`, `BondId u32`), materials and presets, presets with the plan's body caps (open decisions stay `None`), provisional analysis unit budgets, the plan's target gates as named constants, and the cooked `StructureDef`. Unknown fields are refused, and limits are named constants.
    - **Validation:** structured `Issue { code, path, expected, got, hint }`, including `no_anchor`, `unsupported_piece` and `overloaded_at_rest`.
    - **Support-and-stress graph:**
      - Breadth-first support paths from the anchors.
      - Farthest-first load passing, split as a rigid plate on springs over each piece's supports, with uplift carried as tension and unbalanced eccentricity as bending.
      - Compression, tension, shear and bending utilisation per bond.
      - Unsupported pieces grouped into islands, each of which comes loose as one body.
      - Budgeted, resumable `Analyzer`, which restarts if the structure changes, and a dirty-only `StructureSet`.
    - **Tests** (`tests/support_graph.rs`, 10, passing native and on `wasm32-wasip1` under wasmtime):
      - A 6 m concrete floor on four corner pillars puts W/4 on each in compression. On one corner pillar it stays connected but is overloaded in bending, about 50 times capacity.
      - A light tabletop on one leg holds.
      - Hanging pieces pull in tension, and wall-mounted ones shear.
      - A 2D side-view beam follows the lever rule.
      - Detached islands, validation codes and round-trip/unknown-field refusal.
      - Budgeted equals one-shot, bit for bit, at budgets 1 to 100.
      - A quiet world does no work.
      - The pinned digest `0x9bc4_74ef_caba_6529` is identical native and on `wasm32-wasip1`.
      - Mutation: with bending removed, the corner-pillar, validation and side-view tests fail.
    - **Measured, native release, AMD Ryzen 7 9700X (Homebase) only (`tests/measure.rs`, ignored by default):**
      - A 16,384-brick wall analyses in 0.54 ms whole, and in 9 ticks of at most 0.34 ms at the default 4,096 units per tick. A 4,096-brick wall takes 0.135 ms. A quiet tick costs about 2 ns.
      - That is under the 1.0 ms normal-tick gate on this machine. Wasm, browser and weak-device timing is not measured.
      - One ground anchor is capped at 64 bonds (`MAX_BONDS_PER_PIECE`), so wide foundations need several anchors. The cap is open to review.
    - **Journal and save diff (`journal.rs`, `tests/journal.rs`, 4 tests, native and `wasm32-wasip1`):**
      - Fixed-width events (damage, bond broken, detached, reset) and `SaveDiff` (cooked content hash, sorted broken bonds, journal position).
      - Bounded decoding: a `u32::MAX` count is refused before allocating, and truncated, trailing, unknown or unsorted data is refused with structured issues.
      - A damaged structure is rebuilt from cooked data plus its diff with identical loads and islands. A diff for other cooked data is refused and changes nothing.
      - Golden journal bytes were written independently with Python `struct`.
    - **Design, review and limits:** `docs/destruction.md`:
      - the command shapes Studio and MCP will share (planned, not built);
      - the journal and save-diff model (codec built; `settled` transforms and resume-after-ack come later);
      - the render-seam correction for Antigravity's `4cc21a4` debris proof (a piece is `(structure u64, piece u32)`, not one `u64`);
      - the seams at HEAD (2D `engine.transform`, no 3D scene components or physics, net lanes and interest fit, the save section);
      - the missing 3D prerequisites.
    - **Not done in Phase 0, honestly:**
      - No Studio or MCP commands or `engine.destructible` component yet, so there is nothing new for `docs_search` until that component is registered.
      - No fracture, cooking, rigid bodies, rendering or networking code.
      - No timing measured against the gates yet.
      - Section 11 decisions stay open; the recommendation goes to Peter in a hub check-in before Phase 1.

42. **Destruction Phase 1, slice 1: Make Destructible and its checks (hub #2587).** Nothing breaks in a game yet.
    - **Decisions:** Section 11 was approved by Matthew and ruled on by Peter (#2587), and is recorded in `docs/destruction.md`. Multiplayer Safe now has a 64-body cap in 2D and 3D (`MULTIPLAYER_SAFE_BODIES`), sized to the 256 kbit/s collapse bandwidth gate. The 64-bond limit per piece stays.
    - **Component:** `engine.destructible` (preset, material, cooked `*.structure.json`) is registered by `engine_scene`'s `destruction` feature. Studio and MCP enable that feature; the engine's default graph still excludes the crate (the gate passes). Generic reflected tools cover discovery, docs, editing, dry run, undo and save, with no destruction-specific write tool.
    - **Checks:** `engine_scene::destruction::inspect` is shared by Studio's inspector **Destruction check** section and by MCP `destruction` (read tier; `validate` and `report`; merged into one tool in item 43). Findings are structured `{severity, code, entity, path, expected, got, hint}`, with paths into the component or the cooked file. The report adds supports at rest, islands, weak points, cooked hash, analysis work and preset budgets. Studio has a **Make destructible** button.
    - **Render seam contract:** `engine_destruction::PieceKey { structure: u64, piece: u32 }` names a piece outside its structure, for Antigravity's debris input to match.
    - **Tests:**
      - `tests/cases/destruction.rs` (MCP stdio): read-only discovery and reads, a denied write, refused invalid values, dry run, apply, undo, redo and save. It covers every finding class (overloaded on one corner pillar, missing file, not cooked) and checks that export refuses honestly. Studio makes the same edits, gets an identical scene document, and gets the same report.
      - A Studio panel test: the inspector check equals the shared check and follows undo.
      - A preset test for the Multiplayer Safe caps and the stable names.
      - Mutation: with load validation removed, both the MCP and the Studio tests fail.
      - Full `engine_mcp` (63 stdio) and `engine_editor` suites pass, along with clippy for `engine_scene` (default, `destruction`, `wasm32`), `engine_destruction` (all feature sets, `wasm32`), Studio and MCP, plus the workspace check and the destruction-off gate.
    - **Not done:** cooking, fracture, damage, bodies, debris, rendering, networking and export of destructibles. The `network class` field waits for Phase 4.

43. **Destruction Phase 1, slice 2: breakable pieces, solver-independent (hub #2587).** Nothing breaks in a running game yet: there are no bodies, debris rendering or export.
    - **Cooking:** deterministic recipes, `brick_wall` (running bond) and `grid` (slabs, panels, crates), set as the reflected `recipe` field on `engine.destructible`. Cooking is therefore one undoable `component.set` in Studio and MCP. Wide bases get several ground anchors to stay within the 64-bond limit; a 40 m wall gets two.
    - **Damage:** typed hits (melee, bullet, explosive, impact, debris, custom) damage bonds within their reach. Bonds break at their tensile capacity × 1 mm. Loose islands are reported only from a finished, budgeted analysis. The journal is pinned and identical native and on `wasm32-wasip1`.
    - **Preview:** shared `preview` for MCP `destruction` `preview` and Studio's **Test hit**. The three reads are now one `destruction` tool with `operation`, because tools/list was 33.8 KB, over its 32 KiB budget. It is now 32,561 bytes, with the courier scene and `--write --execute`, against a limit of 32,768. **The budget is nearly spent:** the next domain tool from any slice needs schema trimming or a budget decision from Peter first, plus **Cook as brick wall** and **Cook as crate**. Hits go on a sandbox copy, and the scene and history are untouched.
    - **Tests:**
      - `tests/breakable.rs`, 7 tests, native and wasip1; mutation-checked;
      - a second MCP stdio test: cook, five sledgehammer previews, the scene unchanged, Studio's preview equal, and refusals;
      - the Studio panel test, extended.
    - **Not done:** Phase 1's playable proof (sledgehammer a wall in a running game) needs bodies and rendering. Next is 2D A: rapier2d convex polygon colliders, approved in #2587, then loose pieces as Rapier2D bodies. Partial bond damage is not in the save diff yet.

44. **Destruction Phase 1, 2D A seam: convex polygon colliders in rapier2d (approved in hub #2587).**
    - `Shape::Polygon { points }` on `engine.rigid_body_2d` takes 3 to 16 corners in either winding. `check_polygon` refuses with a reason anything the solver would reshape: straight (under 2°), repeated or wrong-way corners, stars, tiny areas and out-of-range values. The solver gets the authored corners unchanged.
    - `Shape` and `Collider2d` are no longer `Copy`.
    - The reflected schema, the tooltip (for `docs_search`), Studio gizmos and MCP capture all handle polygons.
    - Tests:
      - `tests/polygon.rs`, 5 tests, native and wasip1 (added to the CI lines), with a pinned pile digest; mutation-checked;
      - an MCP stdio test: discover, refuse, dry-run, apply, undo, redo, simulate and save;
      - a Studio gizmo test.
    - **Next:** loose destruction pieces as Rapier2D polygon bodies (2D A: side-view cooking, detach → spawn), then the Rapier 3D gates.

45. **Destruction 2D A: loose sections fall and settle as rubble (hub #2587).**
    - **Core:**
      - pieces gain an optional box `shape`, and recipes set it; shapeless structures keep their old hash, and the wall pin moved deliberately;
      - `Structure::fail_overloaded` breaks the worst overloaded bond per analysis;
      - `StructureSet::settle` and `damage`.
    - **rapier2d seam:** `spawn_compound` (dynamic or fixed, up to 256 parts, given masses).
    - **New crate `engine_destruction_2d`:** `SideView2d` stands intact pieces as fixed bodies and swaps each detached island for one compound body within the preset cap; over the cap, islands queue. Sleeping sections become fixed rubble.
    - **Proof:** dollhouse tests, native and wasip1, with a pinned ruin. A sledgehammer through the left column fails the floor's joint and then the roof's, and the left side falls as one section and settles. Mutation-checked.
    - Wired into Studio and MCP in item 46.
46. **Destruction 2D A: one runtime in Studio's Play and MCP's `debug_session` (hub #2587).**
    - **Runtime:** `engine_destruction_2d::runtime` (feature `ecs`). `Destruction2d` stands every `engine.destructible` with a transform, cooked from its recipe or file; unusable ones are listed with their findings, not fatal. `step_destruction` runs after `step_dynamics` and does nothing without both resources.
    - **MCP:** `debug_session` op `hit` (entity, position px, kind, amount J) steps one tick with the hit, recorded in the rolling replay, so scrub and pins reproduce it. inspect shows intact/falling/waiting/rubble counts, skipped destructibles and a digest; capture draws destruction bodies; the canonical state carries the destruction digest only when destructibles exist, so older pins are unchanged.
    - **Studio:** Play builds the same runtime; the destruction panel gains "Hit in Play", queued and landed by the Play recorder as a journaled `hit` intent. Physics gizmos draw the bodies in the shared colours.
    - **rapier2d seam:** `set_fixed_pair_contacts`: intact pieces and rubble skip contacts with other fixed bodies; moving bodies still land on them. It stopped a flood of contact events from a standing wall, and the runtime tests went from 0.14 s to 0.01 s with no pin changes.
    - **Proof:**
      - runtime tests, native and wasip1, pinned;
      - MCP stdio test: refusals, three blows, fall, capture pixels, settle, scrub, pin verify, an untouched scene;
      - Studio and MCP give the same destruction digest mid-fall and settled; one tick of drift fails it;
      - a Studio Play journal with hits replays in a fresh Studio.
    - **Budget:** tools/list is 32,657 of 32,768 bytes. The next MCP surface needs a decision from Peter.
    - **Next:** see item 47.
47. **Destruction 2D A: falling debris pancakes floors (hub #2587).**
    - `debris_hits`: a falling section's first touch on an intact piece of any structure becomes a `debris` hit at that piece's nearest joint. The energy is half the section's linear plus rotational kinetic energy from before the step, shared among the pieces it touched that step.
    - Bounds: a 50 J floor, at most 16 hits per tick, and rubble and the ground absorb hits.
    - The runtime, so Studio's Play and `debug_session`, runs it after the solver step.
    - **Proof:** a toppled 11 m tower crushes the dollhouse roof; the roof pieces fall and break the floor (pancake); the ground-floor columns stand. Pinned native and wasip1. Earlier pins are unchanged, and mutations (no energy floor, no split) fail tests.
    - **Next:** see item 48.
48. **Destruction 2D A: characters collide with standing pieces and climb rubble (hub #2587).**
    - `CollisionWorld2d` gains persistent static layers (`set_statics`, `ColliderId::Static`, at most 65,536 boxes).
    - The destruction runtime publishes intact, waiting and rubble boxes to layer `COLLISION_LAYER` at session start and whenever a body changes. Characters, `move_and_slide`, overlaps and raycasts see them.
    - Studio's Play walker checks the same boxes.
    - **Proof:** the `engine_ecs` test (blocked at a step, jump, stand on it), the runtime test (wall blocks; rubble republished; a dropped character lands), the MCP runner's `collision_blocked` at the face, and the Studio walker stopping at the face. Mutation-checked.
    - **Next:** see item 49.
49. **Destruction 2D A: cut supports sag before they give way, with stress cues (hub #2587).**
    - **Core creep:** overloaded joints gain `(u - 1) / SAG_TICKS` strain per tick (rate capped at `MAX_SAG_RATE`) and the most strained breaks at 1. `settle` runs it every tick while the analysis is current, and a structure that holds still costs nothing.
    - **Cues for drawing:** `SideView2d::cue` gives stress (utilisation) and sag (strain × 0.15 m). Studio gizmos and MCP capture draw them the same way (`DrawBody::colour`); inspect and the panel report `max_stress` and `sagging`. They are never simulated.
    - Structure files are named by their entity in a running world, so file-backed destructibles take hits.
    - **Proof:**
      - the one-pillar floor sags for more than a quarter second before failing;
      - the dollhouse holds 89 ticks after the cut, with strain and red, lowered pieces at the creeping joint, then fails joint by joint; re-pinned native and wasip1;
      - MCP loads the dollhouse from `testdata/destruction/dollhouse.structure.json` (tested to match the code fixture), cuts a column, inspects 26 pieces standing and sagging, then sees it give way.
    - **2D A gate (support cut, sag, pancake, climbable rubble):** all four are covered by tests in Studio's Play, MCP and the runtime. Rendering beyond debug boxes, and the save diff, are still open.
    - **Next:** item 50 (the Rapier 3D gates), then 2D rendering.
50. **Destruction Phase 1: the Rapier 3D gates (hub #2587, reported in #2594).**
    - **Crate:** new optional `engine_physics_rapier3d`. It is a Patina-owned boundary for loose 3D pieces: IDs, metres, quaternions, box and hull parts, structured `Refusal`s, no solver handles. The solver is behind `solver`, and `check_destruction_off.sh` keeps rapier3d out of the default engine graph.
    - **Pin:** rapier3d `=0.36.1` with enhanced determinism; parry3d 0.31.1 and glamx 0.3.1 are in the lock.
    - **Determinism failed as specified, then passed:**
      - glamx's eigen solver calls the platform `acos`/`cos`, so parry's hull triangulation and multi-collider inertia differed native vs wasm.
      - The fix: our own sqrt-only hull, mass properties and Jacobi frame (`mass.rs`), with one collider per body carrying explicit mass properties.
      - The gate scene (48 sections, 900 ticks) now matches its pin on native, wasip1, and Chromium 159, Firefox 159 and WebKit 27.2. Native and wasip1 per-tick digests are identical on all 900 ticks. Browsers are compared by the final digest, the folded trail of every 30th tick's digest, the contact-start count and the sleep count.
      - `mass::hull` and `mass::mass_props` refuse out-of-limit input (for example 65 hull points, a missing hull, a bad mass) with a code and path. Nothing is truncated or clamped.
      - CI runs native, wasip1 and Chromium.
    - **Size:** the stripped gate module is 453,495 Brotli bytes (1.52 MB raw). That is an upper bound; with the 2D depot it is 1.80 MB, inside the 5 MB budget (`tools/physics3d_gate/size.py`).
    - **Not yet:** no MCP or Studio surface, because there are no 3D scene components to drive it; it gets one with the 3D destruction view. aarch64 is unmeasured. Peter's ruling (#2595): no upstream issue to dimforge; the finding is recorded only here and in `docs/destruction.md`.
    - **Next:** item 51 (the save diff), then 2D A rendering, then a 3D structure view that spawns loose sections into this boundary.
51. **Destruction 2D A: the save diff keeps loose pieces and bond wear (hub #2587).**
    - **Core (`PDS1` version 2):** a structure's diff now also carries the pieces already reported loose and each intact bond's partial damage and sag strain. Version 1 still decodes. `apply_diff` checks everything first (`destruction.unknown_piece`, `destruction.bad_wear`).
    - **Proof:**
      - golden v2 bytes written independently with Python `struct`, identical on native and wasip1;
      - a loaded structure does not re-report a loose column;
      - the one-pillar floor saved halfway through its sag and loaded from bytes gives way on the same tick, 16. With strain not restored it gives way at 24, so the test catches that.
    - **Side view (`PDV1`, `SideView2d::save` and `restore`):** loose sections (pose, velocity, spin, settled or falling), the waiting queue and gone pieces, restored into a fresh view after `apply_diff`. Everything is checked first.
    - **Side-view proof:**
      - a settled ruin reloads exactly;
      - a collapse saved mid-fall (shoved and spinning) reloads with the same poses and motion, two loads continue identically, and it settles into the same standing and fallen pieces;
      - the golden is from Python `struct`, identical on native and wasip1;
      - mutations (velocity or state not restored) fail.
      - Mid-fall continuation is not bit for bit the unsaved run, because contact caches are not saved; the docs say so.
    - **Not wired yet:** the `Destruction2d` runtime, `engine_save` game saves, Studio and MCP. They come with the exported-game wiring.
    - **Next:** 2D A rendering (a game renderer for destruction bodies), then the exported-game wiring that carries these saves.
52. **Destruction 2D A: games run destruction and draw it from their own art (hub #2587).**
    - **Engine feature `destruction-2d`** (off by default; `tools/check_destruction_off.sh` checks that `engine_destruction_2d` links only with it, native and wasm32). It adds `Destruction2dPlugin`, `destruction2d::start` and `DestructionSpritesPlugin`.
    - **Drawing:** every piece, falling section and piece of rubble is drawn as a crop of the destructible's own sprite at the solver's pose. Art that cannot be cut (rotated, scaled, flipped, not loaded) is reported and keeps its whole sprite.
    - **Sample `breaking_wall`:** Space fires a charge, and 22 of the wall's 68 bricks are thrown clear and settle as rubble. A blast push is game code, because hits carry no impulse.
    - **Proof:**
      - native example test;
      - engine unit tests (crop maths, uncut art, refusal without dynamics);
      - real-browser pixel checks on Chromium WebGPU (Dawn/SwiftShader) and WebGL2 (ANGLE/SwiftShader), with the backend asserted. Added to the browser-2d CI matrix.
      - Locally also Firefox 159 WebGPU and WebGL2, and WebKit 27.2 WebGL2, all pass. WebKit WebGPU is unavailable (WebKitGTK offers none, wgpu selects GL).
    - **Not yet:** art crops in Studio's Play view and MCP's `capture` (both draw the same bodies as boxes); game saves.
    - **Next:** game saves through `engine_save` with `SaveDiff` and `SideViewSave`.
53. **Destruction 2D A: game saves (hub #2587).**
    - **Runtime record (`PDR1`, `DestructionSave`):** the runtime's tick and journal position, plus each structure's `PDS1` diff and `PDV1` view record. `Destruction2d::save` and `restore` check everything before changing anything. `StructureSet::apply_diff` loads a diff into a running set.
    - **Games:** `destruction2d::save` and `load` move it as hex text, which a game stores in its `engine_save` state under `SAVE_KEY`. Loading is refused once a game has stepped or been hit.
    - **Proof:**
      - `tests/runtime_save.rs`, native and wasip1. Mid-collapse and settled saves reload with the same bodies, tick and journal and save back to the same bytes. Continuations are pinned across targets. Refusals change nothing. The layout is written out by hand.
      - Mutations fail.
      - The `breaking_wall` save-mid-blast test, and an engine test through `SaveArchive` bytes.
    - **Not saved:** inspector recent events and solver contact caches (mid-fall continuation is deterministic, not bit for bit the unsaved run).
    - **Next:** Peter answered (#2601). Order: the 3D structure view (item 54), then art crops in Studio Play and MCP `capture`, then the Explosive blast impulse.
54. **Destruction 3D: the structure view on the gated boundary (hub #2587, #2601).**
    - **`engine_destruction_3d`** (new, optional, linked by nothing yet; the gate script checks this). `StructureView3d` stands a cooked structure in `Bodies3d` as fixed boxes. Detached islands come loose as dynamic sections under the preset's 3D cap, and sleeping sections settle as fixed rubble. `chunks()` gives each piece's world pose by `PieceKey` for the render seam.
    - **Big islands:** `engine_destruction::split_island` cuts an island over a body's part cap (64 in 3D, 256 in 2D) into touching slabs, deterministically. The 2D view uses it too; before, a 2D island over 256 pieces failed to spawn. No existing 2D pin changed.
    - **Proof:**
      - `tests/view.rs`, native and wasip1, final states pinned and identical: a tower cut from its mount falls and settles; a 125-piece block falls as capped sections in order; cap 0; refusals.
      - The 2D 400-piece panel test.
      - Mutations (no cut, in 3D and 2D) fail.
    - **No MCP or Studio surface yet**, on purpose (#2601). It needs 3D scene components first. Then `debug_session` `hit`, `inspect` and `capture` should take 3D positions and chunks through their existing arguments, with no new tools, because the tool list has about 111 bytes left. Details are in `docs/destruction.md`.
    - **Next:** art crops in Studio Play and MCP `capture` (#2601 b). Done in item 55.
55. **Destruction 2D A: Studio's Play view and MCP's capture draw the destructible's own art (hub #2601 b).**
    - **One crop function for all three.** `SideView2d::art_quads` gives one `ArtQuad` per piece: the piece's crop of the art, its world centre and rotation, and a stress tint. Games (`engine::destruction2d`), Studio's GPU viewport and MCP's `capture` (CPU, `art::rasterize`) all draw from it.
    - **Art:** `DestructionArt::load` reads each destructible's `engine.sprite_source` still frame once, when Play or `debug_session start` stands the structures. The new `engine_destruction_2d` feature `art-files` (Studio and MCP only, native only) does the reading, through the new `engine_sprite::project::still_frame`.
    - **Cues:** sagging pieces are drawn lowered and stressed ones tinted red from half capacity. Games draw untinted.
    - **Fallback:** art that is turned, scaled or unreadable draws as the old boxes. Studio logs why. `debug_session inspect` lists it under `destruction.art_fallback` (`sprite_not_cut`, `sprite_not_loaded`, `bad_art`). That field is the only MCP change: no new tool or argument.
    - **Studio viewport:** the quad shader can turn a quad about its centre (`shape_flags[1]`). Quads that do not ask are unchanged. Cut destructibles draw their pieces in place of the whole sprite. Textures are keyed by art digest and dropped when Play ends.
    - **Proof:**
      - The MCP stdio test `studio_play_and_mcp_capture_draw_a_breaking_wall_from_its_own_art`. Standing, the wall is its art pixel for pixel. After three blows, Studio's Play quads give exactly MCP's capture pixels and the digests match. Studio's GPU frame (llvmpipe Vulkan) shows the same pixels for at least 99% of interior pixels. A turned wall is reported.
      - Mutations caught: wrong viewport UVs; `capture` skipping the art.
      - Unit and dollhouse tests cover the crop, refusals, tint, rasterizer and sag cues.
      - `breaking_wall`, now drawn through `art_quads`, re-checked in real browsers: Chromium WebGPU (Dawn/SwiftShader) and WebGL2 (ANGLE), Firefox 159 both backends, WebKit 27.2 WebGL2, backend asserted.
      - Studio has no web Play destruction (its destruction dependency is native-only), so its viewport change was checked natively on Vulkan only.
    - **Turned pieces:** covered in item 56. The same test fires a charge, and reversing the shader's rotation fails it.
56. **Destruction 2D A: the engine throws what an explosive frees (hub #2601 c).**
    - **What:** an Explosive `Destruction2d::hit` that breaks a bond waits on its structure. When the structure next settles, each falling section that came loose in that step is pushed once, away from the charge and tipped up. The push is `BlastPush` from the preset: energy fraction, radius, lift, and the policy cap `MAX_BLAST_SPEED_MPS`. Melee, bullet, impact and debris never push. Cosmetic has no push.
    - **Off for games that push themselves:** `Destruction2d::set_blast_push(false)` (game code). Studio's Play and MCP use the preset push, so they land explosive hits the same. No new MCP surface.
    - **Waiting blasts** are in the digest (only when present) and in the game save: `PDR1` version 2, with version 1 still read.
    - **`breaking_wall`:** its own push code is removed. The engine push at the default 1% throws the bricks clear on screen, and its tests pass unchanged.
    - **Proof:**
      - `tests/blast.rs`, native and wasip1, pinned identically: outward throw on and none off; rubble clear only with the push; melee and harmless charges push nothing; the cap holds; a save taken with a blast waiting lands the same; bad blasts are refused and change nothing.
      - Evidence it is only the impulse: the melee runtime pin and the dollhouse pins are unchanged. The settled save pin changed only by the version byte and an empty count, and written as version 1 it hashes to the old pin (asserted).
      - The Studio/MCP art test fires a charge: digests match mid-flight, capture equals Studio's turned quads, and Studio's GPU frame turns them the same (99 of 99 tilted interior pixels; 74 of 99 with the rotation reversed, which fails).
      - Mutation: a restore that drops waiting blasts fails.
      - **Save angles round-trip exactly.** A thrown, turning piece exposed it: a solver-integrated rotation is not always one a spawn can make, so a loaded game saved back an ulp off. The side-view save now stores `DynamicsWorld::savable_angle`, and restore spawns at `DynamicsWorld::angle_to_restore` (an 8-ulp search, a named cap). The new compound test covers 2000 angles plus 600 ticks of a spinning body, 22 of which needed the adjustment. Native and wasip1. The existing pins are unchanged.
      - **Real browsers for `breaking_wall`:** Chromium WebGPU and WebGL2, Firefox WebGPU and WebGL2, WebKit WebGL2, with the backend asserted.
        - The hole check is now ≤0.7 of the charge site's brick, was 0.6. The engine push pushes bricks freed right of the charge into the standing wall, where they settle in the breach. Measured natively: 0.63 remains, against 0.59 with the old game push.
        - Stronger defaults throw a brick off the 320 px screen, so the default stays at 1%.
57. **Destruction 3D: the structure view throws what an explosive frees (hub #2612).**
    - **What:** `StructureView3d::set_blast_push(preset.blast_push())` gives the view the preset's push. `throw(bodies, set, events)`, called after `apply`, takes each Explosive `Damage` that broke a bond from the journal as a waiting blast. When `set.is_settled`, it pushes every falling section that came loose in that settle once, in body-ID order, then drops the blasts. Same speed, cap, lift and direction rules as 2D, with products and square roots only.
    - **Scope:** stays inside `engine_destruction_3d`. No 3D runtime, scene components, MCP/Studio surface or save record. Off until set; `None` turns it off and drops waiting blasts.
    - **Why the set is passed:** settling is not in the journal, since `settle` emits nothing when no island comes loose. The host's `StructureSet` gives it, so no runtime is invented.
    - **Refusals:** `destruction.bad_blast` for a non-finite or out-of-extent charge; `destruction.too_many_blasts` past `MAX_PENDING_BLASTS` (64). Both change nothing.
    - **Proof:** `tests/blast.rs` (7 tests), native and wasip1, with an identical pin (`0x0f40_6d51_001b_5a0a`).
      - Covered: outward throw, back from the face, within the cap; push off throws nothing; other kinds never push; a spent blast does not push a later hit; a 1e30 J charge stays at the cap; bad and too many blasts are refused.
      - The tower and block pins are unchanged.
      - Mutations that drop the impulse, never clear a blast, or apply the impulse twice each fail.
    - **Also fixed:** the 2D push measured distances with libm `hypot`, a platform function. It now uses products and `sqrt`, and every 2D pin is unchanged.

58. **Destruction: reference scenes measured against the gates (hub #2615).**
    - **What:** ignored timing tests sit beside the scenes they time. They cover the large walls (256/4,096/16,384, `engine_destruction/tests/measure.rs`, analysis digests now pinned in `WALL_PINS`), the 2D one-wall charge (`engine_destruction_2d/tests/blast.rs`), the 2D A dollhouse cut (`tests/dollhouse.rs`) and the 3D 32-block wall (`engine_destruction_3d/tests/blast.rs`). They share `engine_destruction/tests/support/timing.rs`. Each scene runs 5 times per binary, and each timed run asserts its pin. Nothing is in a shipped or default path.
    - **Browser:** `tools/destruction_verify/measure.mjs` runs the same `wasm32-wasip1` binaries in Playwright's headless Chromium. It uses a cross-origin isolated page with a minimal WASI shim and no GPU, so its numbers are labelled CPU only.
    - **Run:** Homebase, Ryzen 7 9700X, rustc 1.98.1, `release` profile. Native, Wasmtime 51.0.1 and Chromium 159.0.8154.6 each ran every binary three times. Every pin held on all three.
    - **Result:** every scene is well under every time gate measured. The worst quiet step is 0.6 us (idle gate 0.05 ms). The worst budgeted analysis tick is 0.24 ms at 4,096 units and 0.22 ms at 2,048. The worst destruction+solver tick is 0.59 ms (gate 3.0). The tables are in `docs/destruction.md` "Measured against the gates".
    - **Ruling:** 4,096/2,048 units stay; counts, caps, push and solver are unchanged.
    - **Unmeasured:** weak devices (2,048 holds only if they are at most about 4x slower), aarch64, Firefox, Safari/WebKit, GPU frame time and the 60 fps p99 gate, collapse draw calls, and Multiplayer Safe bandwidth (waits for networking).
    - **CI:** the wasip1 job now also runs `--test measure`, so the wall pins are checked there.

59. **Destruction: Firefox/WebKit CPU timings and the collapses' draw calls (hub #2618).**
    - **Browsers:** `measure.mjs` runs unchanged under `PATINA_BROWSER=firefox|webkit`, on Playwright's Firefox 159.0 and WebKit 27.2, with no system change. Each binary ran 3 times; every pin held.
      - Firefox steps `performance.now()` in 20 us. Its worst figures: a 0.56 ms budgeted tick (16,384 wall, p99 0.12 ms) and a 0.60 ms share tick.
      - WebKit steps in 1 ms even when cross-origin isolated, so it only bounds ticks under 2 ms. Its means over 600 or 900 ticks are usable.
      - Every gate holds; the units ruling stands.
    - **Draws:** counted by the renderers themselves, in tests only.
      - Game path: `breaking_wall` `tests::draws` (ignored, needs a GPU) runs `Renderer::render_frame` offscreen for the sample wall and the dollhouse fixture as a game destructible.
      - Studio: `viewport_gpu` `a_collapsing_wall_adds_no_draws_to_studios_play_frame` counts Play-frame draw runs. It is skipped without an adapter.
      - Both collapses add 0 draws (gate 50, WebGL2 30): standing, peak and settled are 3 draws and 2 sprite batches, and Studio is 3 runs with 1 of art. Pieces share their structure's art texture and batch by image.
      - The counts were taken on Vulkan llvmpipe. The batching rule is backend-independent, but nothing was read back in a browser.
      - MCP's capture is CPU raster and submits no GPU draws.
      - No batching fix was needed; pins, counts and the draw path are unchanged.
    - **Still unmeasured:** GPU frame time and the 60 fps p99 gate, weak devices, aarch64, Safari and physical hardware.

60. **Destruction: Studio and MCP game export runs 2D destruction (hub #2621).**
    - **Before:** reproduced over stdio. The shared export refused `engine.destructible` ("needs a game-specific engine entry point") and wrote nothing.
    - **What:**
      - A second player, `authored_scene_destruction` (the plain player's code plus `destruction-2d`), runs the engine feature's runtime, art crops and preset push, unchanged.
      - Destructibles stand at instantiation, before the first fixed tick, as in Studio's Play and MCP. Art that loads later is taken by the new `destruction2d::take_loaded_art`; only drawing waits. Destructibles are not drivable actors.
      - `template_for_scene` (`player_for_scene` names the choice) picks the player; Studio's Export window and `scene_export` both call it. No MCP tool or argument was added.
      - Export refuses with the same stand check Studio and MCP use (`cooked`), before writing anything:
        - a destructible that would not stand (uncooked, bad recipe, overloaded, no transform);
        - a cooked structure file;
        - a mismatched player either way.

        The check is `engine_sprite`'s `destruction` feature, enabled by Studio and MCP only.
      - The SDK bundle and `release.yml` ship both players. `bundle.py verify` exports and breaks the wall through the installed SDK.
    - **Off gate:** the plain player is the same size and its JS is identical; only 19 panic-line bytes differ. `cargo tree` shows no destruction crate. `check_destruction_off.sh` passes.
    - **Proof:**
      - MCP/Studio parity test: equal receipt and plan, Studio's own player choice, every refusal, refusals change nothing. A mutation that ignores the stand check fails it.
      - Engine test: late art is drawn without changing the digest.
      - Native (real exported player): the `export_verify` `wall` game breaks and settles to digest `0xf3a52dd6e81add87` at tick 600, the same as MCP `debug_session`. Repeat runs and 1,200 ticks give the same digest.
      - Browser: the exported Web game draws the wall on WebGPU and WebGL2 (Chromium, SwiftShader).
      - CI runs these in `browser-2d`.
    - **Review:** an independent review of the diff, with adversarial verification, found seven issues; all are fixed above. They were: the stand check, the start tick, actors, smoke counts, one stale doc line, a test gap and a bundle-verify gap.
    - **Unproven:**
      - breaking inside a browser (no in-game hit verb);
      - cooked structure files and destruction saves in exports;
      - macOS/Windows exports;
      - a release-profile size: measured in item 62;
      - the release job's bundle verify on a real tag;
      - a plan field for the destruction cost: ruled out by Peter in #2625 (item 61).

61. **Destruction: exported games carry cooked structure files (hub #2625).**
    - **Before:** reproduced over stdio at `23c13ef`. A cooked-file destructible was refused ("export does not carry yet"), Web and Linux, dry run and export, with nothing written. The same scene stood in MCP's `debug_session` (26 pieces).
    - **What:**
      - Export carries the `*.structure.json` as a digest-verified asset at its project path, enrolled in the manifest.
      - The destruction player loads it through its asset server, bounded, before it instantiates the scene, then stands it with `destruction2d::start_from(StructureFiles::Carried)`.
      - `engine_scene::destruction::StructureFiles` gives the shared check two sources, the project (Studio, MCP) or carried bytes (the game), so there is still one check. Runtime, art, caps, materials, solver and push are unchanged.
    - **Refusals (before writing):**
      - export runs the inspector's `cooked` on the project: missing, invalid, overloaded, oversize, source conflict, outside the project or a link out;
      - it reads the carried bytes with its own no-symlink reader and checks them again;
      - the mismatched-player refusals still apply.
    - **Ruling (Peter):** no ExportPlan field, nothing in `warnings`; the tools/list budget (about 111 bytes) is kept.
    - **Off gate:** the plain player is the same 14,982,160 bytes with identical JS (20 panic-line bytes differ). No destruction crate is in its graph. The off script passes.
    - **Proof:**
      - MCP/Studio cooked-file parity test: equal receipt and plan, the file carried byte for byte, every refusal, nothing written. A mutation that drops the carried file fails it.
      - Engine test: carried bytes give the project file's digest; not carried, the structure is skipped.
      - Native `export_verify` `cooked` game: `0x9acde81a0317bdc3` at tick 600, the same as MCP `debug_session`; repeatable, and settled at 1,200 ticks.
      - Browser: `cooked.mjs` sees the house drawn piece by piece on WebGPU and WebGL2.
      - The bundle verify, run here against a staged SDK, breaks both proofs.
      - CI's `browser-2d` runs all of this.
    - **Unproven:**
      - breaking in a browser (no hit verb);
      - destruction saves in exports;
      - macOS/Windows;
      - release size: measured in item 62;
      - the release-tag bundle verify;
      - CI results, which cannot be read from Homebase.

62. **Destruction: release-profile sizes of both players (hub #2627).**
    - **Profiles:**
      - `xtask web-build` with no flag is Cargo's `dev` profile (opt-level 1, dependencies at 2).
      - `--release` is `wasm-release` (opt-level `"s"`, full LTO, one codegen unit), plus `wasm-opt -Oz` only when it is on `PATH`.
      - `release.yml` ships `web-build --release` and `cargo build --release`.
      - No workflow installs Binaryen and Homebase has none, so the figures are without `wasm-opt`.
    - **Measured** on Homebase (Ryzen 7 9700X, rustc 1.98.1, `e8f07b4`):
      - release Wasm: plain 7,854,381 B (1,580.3 KB Brotli), destruction 9,767,275 B (2,001.0 KB Brotli); destruction adds 420.7 KB Brotli;
      - `dev` Wasm: plain 14,986,945 B (2,148.8 KB), destruction 18,811,178 B (2,750.7 KB);
      - JS is about 157 KB for each;
      - release desktop players: 15,246,632 and 17,797,120 B.

      The earlier `dev` figures used `CARGO_PROFILE_DEV_DEBUG=0`. `docs/destruction.md` has the full table and commands.
    - **Proof that the release players work:**
      - The release plain builds contain no `engine_destruction` string, and the off script passes.
      - The release desktop destruction player, carried in the `wall` and `cooked` exports, breaks to the pinned digests, repeatably.
      - The release web players draw `wall`, `cooked` and the plain `painted` on WebGPU and WebGL2 with the `dev` pixel counts.
    - **Nothing changed in code**, xtask or profiles.
    - **Unproven:**
      - the size after `wasm-opt -Oz`, and whether CI's runner has it;
      - breaking in a browser (no hit verb);
      - destruction saves in exports;
      - macOS/Windows;
      - the release-tag bundle verify;
      - CI results.
63. **Destruction: a script hit breaks a wall in an exported game (hub #2629, 2D single-player).**
    - **Reproduced at `cb34ab2`** (exported Linux games):
      - without a Player Spawn, scripts never start;
      - with one, `say` reaches the player, but the player read only dialogue, so `do patina.camera_shake` did nothing;
      - `do patina.destruction_damage(...)` was refused at export with PS0103 "Unknown action".
    - **The verb:** `do patina.destruction_damage(entity: self, x, y, kind, amount)`.
      - Whole world pixels and whole joules, because the language has no fractions. The kinds are melee, bullet, explosive, impact and debris.
      - It is registered with the built-in actions. `docs/design/SCRIPTING_DESIGN.md` and `docs/destruction.md` "Script hits" describe it.
    - **One runtime path:** `land_script_hits` checks each hit and calls the same `Destruction2d::hit` (source 0) as Hit in Play and `debug_session`. That gives the same journal, caps and blast push.
      - At most 8 hits land per script tick (`MAX_SCRIPT_HITS_PER_TICK`).
      - Each refusal carries a code and changes nothing: unknown kind, out of range, unknown structure, none standing, `destruction.not_built` in the plain player, and malformed arguments.
      - Wrong argument types do not compile.
    - **Hosts:**
      - the exported player lands a script tick's hits after its dialogue (camera cues are still dropped there);
      - Studio's Play lands them at all four script-tick sites (Studio's web build has no destruction runtime and logs `destruction.not_built`);
      - MCP runs no scene scripts, so that is not claimed. MCP's `docs_search` now lists Studio's script manual, so an agent finds the action. No tool or argument was added.
    - **Proof:**
      - **Runtime tests:** equal to direct hits, pinned `0x128f57edbcca39e2` on native and wasip1. The refusal and cap tests change nothing.
      - **Studio:** a script hit equals Hit in Play's digest, the Play journal (an interaction, no hit) replays to the same state, and a refused kind changes nothing.
      - **MCP:** the export from MCP equals Studio's and carries the script, badly typed scripts are refused by both, and `docs_search` finds the action.
      - **Mutations:** each fails a test.
      - **Native game and MCP agree:** `export_verify` `scripthit` lands at tick 2, breaking 402 bonds, and settles to `0x9c1fe4eb35ddb243` (126 intact, 124 rubble) at tick 600, repeatably. MCP `debug_session` with the same hit gives the same digest.
      - **Browser:** in Chromium on WebGPU and WebGL2, with the backend asserted, `scripthit.mjs` shows the wall standing, then E, then one landed hit, a hole in the upper wall, bricks outside its outline and the lower wall standing.
      - **CI and SDK:** `browser-2d` runs both backends and the native digest. `bundle.py` `verify` checks it too, run here on a staged SDK.
    - **Starter replay:** re-recorded, because the new action changes the script schema hash in every checkpoint. Only the tick-60 digest and the annotated frame changed.
    - **Cost:** the plain `dev` web player grows 9,101 B (1.0 KB Brotli). It has no destruction crate, and the off script passes.
    - **Not built:**
      - multiplayer or server-validated damage;
      - destruction saves in exports;
      - chain reactions;
      - debris from game bodies;
      - custom kinds from scripts;
      - hitting an entity other than the script's own, which needs entity references, a language change.
    - **Not run:** MCP running scripts. Exported games record no replay.
    - **Unproven:**
      - macOS and Windows;
      - `wasm-opt` size;
      - the release-tag bundle verify;
      - CI results.

64. **Exported games stop silently dropping built-in script effects (hub #2631).**
    - **Enumerated from code at `0f5ffb4`.** A script tick commits:
      - dialogue (literal `say`/`show_dialogue` and keyed `show_message`);
      - camera cues (`camera_shake`) and cues dropped by the rate limit;
      - domain commands (`haptic`, `play_tween`, `destruction_damage`, game actions);
      - runtime errors.
    - **What each host did before:**
      - **Studio's Play:** showed lines (a keyed line as its key), played tweens through the shared `engine_script::tween::step` and landed hits. It silently ignored camera cues, haptics and runtime errors.
      - **The exported player:** showed lines and landed hits. It silently dropped tweens, camera cues, haptics and runtime errors.
      - **Export:** refused any scene with Tween clips (`engine.tweens`, "needs a game-specific engine entry point").
    - **Reproduced in a real exported Linux game:** `say` and the keyed line (`⟦bell-rings⟧`) were shown. `camera_shake`, `haptic`, `play_tween` and a division by zero printed nothing. The clip scene was refused at export.
    - **Wired, through the same shared code:**
      - The exported player now gives each script tick to `engine_script::tween::step`, as Studio does.
      - Export carries `engine.tweens` and refuses clips the registry rejects.
      - `SceneTweens::play`'s missing-clips error now reads "it has no Tween clips component". The shared host prefixes the entity and clip.
    - **Reported, never silent:** `engine_script::unplayed::not_played` (shared by both hosts) names everything else once per occurrence, in a fixed order:
      - `script.message_unlocalized`: shown as its key; no catalog in exports;
      - `script.camera_not_played`: presets are game data; neither host has a camera profile that names them;
      - `script.camera_rate_limited`;
      - `script.haptic_not_played`: patterns are game data;
      - `script.command_not_played`: for any other command;
      - `script.runtime_error`;
      - `script.tween_failed` (via `tween_failures`).

      The player prints `PATINA_SCRIPT_NOT_PLAYED`. Studio logs it and keeps 64 in `LivePieRuntime::script_not_played`. No preset, pattern, curve or language change was invented.
    - **Proof:**
      - **`engine_script` `unplayed` tests:** every built-in is reported once, in order, and a registry test fails if a new built-in action takes no side.
      - **`engine_editor` `script_host_tests`:** Studio's Play and the exported player's path (`doc.instantiate`, `ScenePlay`, `tween::step`, `not_played`) give the same 25-tick tween path and the same reports. A tween without clips is reported, naming entity and clip, and nothing moves.
      - **`engine_mcp`:** a clip scene exports equally from Studio and MCP, and a 0-tick clip is refused by both with nothing written.
      - **Mutations:** Studio not reporting, haptics treated as played, the player not reporting, and the player not stepping tweens each fail a test or the CI grep.
      - **Native:** `export_verify` `cues` prints the four codes once each and `PATINA_SCRIPTED entity=2 at=32,32` (the bell swung from y 96), repeatably.
      - **Browser:** `cues.mjs` runs on Chromium WebGPU and WebGL2 with the backend asserted. Its 189 wood pixels stand at the bell before E and are at the top of the view after it (185, clipped). Exactly the four codes are reported, and no tween failure. CI `browser-2d` runs both backends and the native greps.
      - **Still passing, same numbers:** painted, starter, lit, material, Meadowbrook (browser and native greeting), authored, wall, cooked and scripthit (digests `0xf3a52dd6e81add87`, `0x9acde81a0317bdc3`, `0x9c1fe4eb35ddb243`).
    - **Cost:** the tween host now links into both players. In `dev` builds the plain player is +112,428 B (+13.3 KB Brotli) and the destruction player +111,951 B (+11.0 KB Brotli). The off gate passes.
    - **Reported, not played:** camera shake presets, haptic patterns and localized keyed lines in exports. Each needs a design decision: a camera profile with named presets, a pattern library, and catalogs in exports.
    - **Unchanged:** game-registered actions stay the game's own code. MCP runs no scene scripts.
    - **Not built:** entity references, destruction saves, player save slots, multiplayer, spot lights and dynamics in exports.
    - **Unproven:** macOS and Windows, CI results, and bundle verify (it does not run `cues`).

65. **A script rename re-points every project map (hub #2633, queue item 3).**
    - **Reproduced at `fc99ece`:** a Meadowbrook copy with three maps that all use `behaviors/guide.pscript`, renamed to `mentor` in Studio and over MCP `project_file_edit`.
      - Only the open map was re-pointed, as an unsaved edit.
      - The map in another Studio tab and the map on disk kept the old path.
      - The dry run listed only the open map.
      - Play on a stale map refused to start ("`behaviors/guide.pscript` (attached to #2) is missing"), and the Problems list showed nothing. Item 40 had said "a missing-script problem"; that was wrong.
    - **Same shared path, extended:** `engine_scene::file_ops`, behind `ProjectFileHost`. There is no Studio-only or MCP-only code, and no new tool or argument.
      - **Maps a host holds** (`held_maps`): Studio's open map and every map in another tab; MCP's open map. Each gets grouped `SceneEdit::Set` edits on its own undo stack, one step per map, left unsaved.
      - **Every other map in the file list** is rewritten on disk. It must be a regular file of at most `MAX_REFERENCE_MAP_BYTES` (32 MiB, MCP's scene size) that parses as a scene. Only the references' text changes; the rest of the file stays byte for byte, unknown keys included. The result is checked to differ in exactly those references.
      - **Order:** every map is read and checked first, the disk maps are written, then the script moves. A failure puts the maps already written back.
      - **Undo record:** `FileUndoRecord::RenamedOrMoved` holds `references: Vec<MapReferences>` (map, entities, and for a disk map its text before and after).
      - **Results:** MCP adds `maps` (map, entities, `on_disk`) to the dry run and the result; `references` still lists the open map's entities. Studio logs the maps re-pointed. The tool description now says every map is re-pointed, 2 bytes shorter.
    - **Refusals: refuse, not report-and-continue.** Going ahead would leave the very stale reference this slice removes. The whole rename is refused before anything changes, with a structured `SceneSdkError::MapReference { code, map, reason }` (MCP: `code`, `map`, message, hint; Studio: the banner):
      - `project.references.map_unreadable`: no permission, not a regular file, too large, not UTF-8;
      - `project.references.map_unparseable`: mentions the script but does not parse, or has a newer schema;
      - `project.references.not_located`: a reference written with JSON escapes;
      - `project.references.map_changed`: changed on disk between reading and writing;
      - `project.references.write_failed`.

      A broken map that never mentions the script does not block the rename.
    - **Undo File Action:**
      - a disk map still holding what the rename wrote gets its original bytes back;
      - a disk map edited since has the same entities re-pointed in its current text, and the edit stays;
      - a map held now is re-pointed back as an unsaved edit;
      - a refusal keeps the record, as before.
    - **Unchanged:** Trash, path refusals, open-map trash refusal, `expected_revision`, permission tiers and the audit. Renames of other kinds touch no other map.
    - **Fixed nearby:** `SceneDocument::from_json` read `schema_version` with `as u32`, so 2^32+1 wrapped to 1 and was accepted. It is now unsupported.
    - **Tests (`engine_mcp/tests/cases/rename_references.rs`, 6; `engine_scene` `file_ops` unit tests, 4):**
      - Studio and MCP on two copies give the same dry-run maps and change nothing. Both then rename. Every file is identical across the two copies except North, which Studio holds unsaved and whose in-memory reference matches MCP's file. The listings match.
      - The rewritten map equals the template with only the reference changed.
      - Undo returns both copies to the template byte for byte, and Studio's held maps point back.
      - A map edited after the rename keeps the edit through Undo.
      - An unparseable map, a newer-schema map and an unreadable (mode 000) map are each refused alike, naming the map, with nothing changed: files, held maps, dirty state, undo records.
      - Unit tests: a name equal to the path is not rewritten; an escaped reference is refused; a map changed meanwhile refuses and the map already written is put back; the version past u32.
      - **Mutations:** open-map-only (no disk rewrite and no parked maps) fails 5 of 6; parked maps skipped fails the parity test.
      - The existing `file_ops` (3) and `project_file_ops` tests pass.
    - **Run:** fmt; clippy for `engine_scene` (project-files and all features), `engine_editor` and `engine_mcp` native, and `engine_scene`/`engine_editor` wasm32; workspace check. Tests: `engine_scene` (17, 23 with project-files, 33 all features), `engine_mcp` 79, `engine_editor` 153, `engine_sprite --features scene` 23, `engine_script` 50.
    - **Not re-pointed (out of this slice):** `patina.behavior` references in prefab files and prefab drafts (fixed in item 68, hub #2639), and in a map's `.autosave.json` recovery copy. Studio has no dry-run preview UI; agents preview with `dry_run`, and Studio logs the result.
    - **Found here, fixed in item 66 (hub #2635):** Studio's save wrote the typed scene and dropped a map's unknown keys, while MCP's `scene_save` kept them. Saved bytes also differed between the two (struct order vs sorted keys). The rename never saves.

66. **Saving a map keeps its unknown keys, and Studio and MCP write the same bytes (hub #2635, queue item 3).**
    - **Reproduced at `1cfb770`:** two Meadowbrook copies with unknown keys at every level a map has, given the same known edit (Rowan's name) and saved through Studio and through MCP `scene_save`.
      - **Studio's save dropped them on the document, on tile layers and on entities.** It kept unknown fields inside a component, whole unknown components and `properties`, which are JSON values in the typed model.
      - **MCP's save kept all of them.** It replayed typed differences onto the loaded JSON (`merge_scene_changes`) and wrote it with sorted keys.
      - **The bytes differed.** Studio writes struct order (`schema_version` first); MCP wrote sorted order (`entities` first).
      - **Both lose a number's spelling the same way:** an integer past 64 bits becomes a float. This is unchanged.
      - **Every Studio save serialized the typed document,** including Save As, autosave and recovery snapshots, so all of them dropped the keys.
      - **MCP's merge also lost tile-layer keys whenever the layer count changed.** MCP has no layer op, so this was not reachable over MCP.
    - **One shared path:** `SceneDocument`, `TileLayerDoc` and `EntityRecord` keep the keys they do not know in a flattened `extra` map. Every save writes `SceneDocument::to_json_pretty`: Studio's Save, Save As and autosave, and now MCP's `scene_save`, whose private merge is gone.
      - Known fields are always written from the typed fields, so a kept key never shadows an edit.
      - Unchanged: MCP's external-change check, size cap, revision, permission and audit; Studio's script-draft save and autosave clearing. A map with no unknown keys saves from Studio to the same bytes as before.
      - **MCP output now uses struct order instead of sorted keys, the same bytes as Studio.** No golden or digest pins MCP's saved bytes; every export proof below gives the same numbers.
      - **An export leaves the kept keys in the project** (`prepare` clears `extra`), so a map with them exports the same game as one without. MCP's debug scene fingerprint includes kept keys, which changes it only for maps that have them.
      - The ~50 struct literals of these types across the workspace gain `extra: Default::default()`.
    - **Tests:**
      - **`engine_mcp` `save_unknown_keys` (4):**
        - Studio and MCP saves on two copies write identical bytes, keep every unknown key with its value and keep the edit. A second load and save is byte-stable in both hosts.
        - Studio undo, redo, autosave and recovery followed by a save keep the keys, and the save still clears the recovery file.
        - A newer-schema map is still refused and left alone.
        - A map with kept keys exports the same `scene.json` as one without.
      - **`engine_scene` `unknown_keys` (2):** a round trip at every level is equal and byte-stable, and a known edit is saved beside the kept keys.
      - **Mutations:** a typed-only Studio save fails 2 tests; dropping the export's clearing fails the export test.
      - The existing MCP extension-metadata test passes.
    - **Run:**
      - fmt;
      - clippy: `engine_scene` all features, `engine_scene`/`engine_editor`/`engine_mcp`, `engine_sprite` scene and destruction, the destruction engine targets, wasm32 for `engine_scene` (project-files), `engine_editor` and the plain web player;
      - workspace check and the destruction off gate;
      - tests: `engine_scene` 19/25/35 (default, project-files, all features), `engine_mcp` 83, `engine_editor` 153, `engine_sprite` 23 (scene) and 31 (destruction), `engine_script` 50, `engine_tilemap` 18, `engine` area_streaming 5, destruction2d 6, breaking_wall 2, `engine_playtest` 4;
      - **export proofs, same numbers as item 64:** painted, starter, lit, material, Meadowbrook, wall, cooked, scripthit, cues and authored on Chromium WebGPU and WebGL2, backend asserted. Natively: Meadowbrook greeting, lit `player=168,96`, and the wall, cooked and scripthit digests `0xf3a52dd6e81add87`, `0x9acde81a0317bdc3` and `0x9c1fe4eb35ddb243`; cues gives 4 reports and `at=32,32`.
    - **Cost:** dev web players grow by the flatten deserialization code: plain +5,648 B and destruction +10,632 B raw.
    - **Remains:**
      - Number spelling is not kept. Integers past 64 bits become floats, and `1e3` is written as `1000.0`. Keeping them needs serde_json's `arbitrary_precision` across the workspace, a dependency decision.
      - Kept keys come after the known fields and in sorted order, not the file's original order.
      - Prefab files (`PrefabDocument`) were not covered: fixed in item 67 (hub #2637).
67. **Saving a prefab keeps its unknown keys (hub #2637, queue item 3).**
    - **Reproduced at `235a90a`:** the starter villager written as `prefabs/villager.prefab.json` with unknown keys at every level a prefab has: the document (`x_tool`, `x_count` = 12345678901234567890), a field inside `sample.npc` and a whole `x.custom` component.
      - **The model dropped the document-level keys.** `PrefabDocument::from_json` and `save_to_path` lost them, so Studio's prefab save did too. Studio's recovery file (`PrefabDraft::write_recovery`, `<prefab>.autosave.json`) lost them as well, so recovering it and saving lost them again.
      - **Components are JSON values** (`BTreeMap<String, Value>`), so a field inside a component and a whole unknown component were already kept.
      - **MCP has no prefab write path.** It loads prefabs (`load_project_prefabs`) but never writes one; rename, move and duplicate copy the file's bytes. No MCP tool was added; the shared-model fix is what any host gets.
    - **Fix, item 66's pattern:** `PrefabDocument` keeps the keys it does not know in a flattened `extra` map. `PrefabDocument::to_json_pretty` is the one serializer for `save_to_path` and for Studio's recovery file.
      - Known fields are always written from the typed fields, so a kept key never shadows an edit.
      - A prefab with no unknown keys saves to the same bytes as before.
      - Newer-schema and unparseable prefabs are refused as before.
    - **Knock-on checks:**
      - The draft's dirty and saved comparisons, the external-change check on save and recovery matching (same `prefab_id`, different from the file) compare whole documents with the kept keys on both sides, so they behave as before.
      - The registry and instance resolution read only `components`. An export reads resolved components, so kept prefab keys never reach a game. A test proves a prefab with kept keys exports the same `scene.json`.
      - MCP's debug scene fingerprint and Studio's replay project digest serialize the prefab registry. They now include kept prefab keys, which changes them only for prefabs that have them.
    - **Found, not changed (pre-existing):** Studio's prefab save validates each registered component's object, so a prefab with an unknown field inside a known component (`sample.npc.x_mood`) is refused with `UnknownField`. The file, the recovery file and the unsaved draft are left as they were. A test pins this. This is a loud refusal, not silent loss, and differs from a map save, which does not validate the whole object. Whether to relax it is a validation decision outside this slice.
    - **Tests (the 3 keep-key tests failed at `235a90a`):**
      - **`engine_scene` `unknown_keys`, 3 prefab tests:** a round trip keeps every key with its value, starts with the known fields and is byte-stable; an edit (display name, thumbnail) is saved beside the kept keys, written once; newer-schema and unparseable prefabs are refused.
      - **`engine_editor` `prefab_editor`, 2 tests:** a draft edit, its recovery file, recovery in a new session and save keep the keys and clear the recovery file; a second edit and save pass the external-change check and keep them; a reload is clean and byte-stable. The second test pins the unknown-field refusal described above.
      - **`engine_mcp` `save_unknown_keys`:** the export test now also exports a placed prefab with kept keys.
      - **Mutations:** a typed-only `save_to_path` fails 3 tests; a typed-only recovery file fails the draft test.
    - **Run:**
      - fmt;
      - clippy: `engine_scene` all features, `engine_scene`/`engine_editor`/`engine_mcp`, `engine_sprite` scene, the destruction engine targets, wasm32 for `engine_scene` (project-files), `engine_editor` and the plain web player;
      - workspace check;
      - tests: `engine_scene` 22/28/38 (default, project-files, all features), `engine_mcp` 83, `engine_editor` 155, `engine_sprite` 23 (scene) and 31 (destruction), `engine` area_streaming 5, destruction2d 6, `engine_playtest` 4;
      - **export proofs, same numbers as items 64 and 66:** painted, starter, lit, material, Meadowbrook, wall, cooked, scripthit, cues and authored on Chromium WebGPU and WebGL2, backend asserted. Natively: Meadowbrook greeting, lit `player=168,96`, the same three destruction digests, and cues with 4 reports.
      - Dev web player size is unchanged (within ±1 KB).
    - **Remains:** the item 66 limits (number spelling, kept keys sorted after the known fields) and the item 65 gaps (script references in prefab files and prefab drafts, fixed in item 68, and `.autosave.json` copies are not re-pointed by a rename).
68. **A script rename re-points prefab files and held prefab drafts (hub #2639, queue item 3).**
    - **Reproduced at `c400124`:** Meadowbrook with two prefab files using `guide.pscript`. `guide_kit` has an instance (entity 12) in the open map; `held_kit` is open in a Studio tab as a draft. The script was renamed in Studio and over MCP `project_file_edit`.
      - **The dry run and the result listed only maps.** Both prefab files kept `guide.pscript` in both hosts, and Studio's held draft was not re-pointed (not dirty).
      - **What broke:** instance 12 still resolved `guide.pscript`. Studio's Play refused ("`behaviors/guide.pscript` (attached to #12) is missing"), and MCP's `scene_export` dry run refused with `export_error` on entity 12.
      - **What did not flag it:** MCP's `scene_validate` reports no missing script (pre-existing, not changed here).
      - **What each host holds:** Studio holds prefab drafts per open prefab tab (`prefab_drafts`, each with its own edit/undo history, `PrefabDraft::edit`). MCP holds no prefab draft and has no prefab write path.
    - **Fix, in `engine_scene::file_ops` behind `ProjectFileHost`:** a prefab is re-pointed when its own `patina.behavior.asset` is the script (`prefab_uses_script`, `point_prefab_reference`).
      - **Held drafts:** a prefab a host holds as a draft (`held_prefabs`, `relocated_prefabs`; Studio's tabs, none in MCP) gets an edit on the draft and is left unsaved.
      - **Prefab files:** every other prefab in the file list is planned with the maps (`plan_prefab_rewrites`), read and checked before anything is written, and rewritten in the reference's text only. Maps and prefabs are written as one operation, so a failure puts every written file back.
      - **Registry:** both hosts then reload the project's prefabs (`reload_prefabs`), so instances resolve the new path.
      - **Dry run and result:** `file_ops::preview_references` now returns `ScriptReferences { maps, prefabs }`. MCP's dry run and result add `prefabs: [{prefab, on_disk}]`, and Studio's log names them.
      - **Undo File Action:** `FileUndoRecord::RenamedOrMoved` gains `prefabs`. A file unchanged since gets its bytes back; a file edited since keeps the edit with the reference re-pointed back; a held draft is re-pointed back, unsaved; a refusal keeps the record.
      - **Refusals, naming the prefab:** `SceneSdkError::PrefabReference`, and `prefab` in MCP's error. Codes:
        - `project.references.prefab_unreadable`;
        - `project.references.prefab_unparseable` (also a newer schema);
        - `project.references.not_located` (escaped reference);
        - `project.references.prefab_changed`;
        - `project.references.write_failed`.
      - **Not blocking:** a broken prefab that never mentions the script does not block the rename. Prefabs are parsed, never validated, so the item 67 `UnknownField` save refusal does not block renames.
      - **Unchanged:** renames of other kinds touch no prefab. Trash, path refusals, `expected_revision`, permission tiers and audit are unchanged.
      - **Other changes:** `PrefabDraft::edit` is now built for wasm too, since the browser Studio re-points held drafts. The `project_file_edit` description says "every map and prefab" (+11 bytes; `tools/list` stays under its budget).
    - **Tests:**
      - **`engine_mcp` `rename_prefab_references` (9):**
        - **Dry runs match:** Studio and MCP list the same prefabs and change nothing.
        - **Rename gives the same trees:** identical disk trees apart from the draft Studio holds unsaved. The rewritten prefab equals the template with only the reference changed, unknown key intact.
        - **The instance works afterwards:** it resolves the new path, Studio's Play starts and MCP's export dry run passes. Saving Studio's draft writes MCP's bytes.
        - **Undo returns both copies byte for byte.**
        - **A prefab edited after a move** keeps the edit through Undo.
        - **The held draft** re-points through its own Undo and Redo, and an unknown field in a known component does not block the rename.
        - **Refused alike, nothing changed:** unparseable, newer-schema, escaped-reference and unreadable prefabs that mention the script.
        - **Not blocking:** a broken prefab that does not mention the script.
        - **Other kinds:** renaming a map touches no prefab.
      - **`engine_scene` `file_ops`:** a prefab changed meanwhile refuses with `prefab_changed`, and the written map is put back.
      - **Failed on the old code:** at `c400124` the probe of the same fixture showed no prefab listed or re-pointed, Play refused and export refused.
      - **Mutations, each failing tests:** skipping prefab files fails 8, skipping held drafts fails 2, skipping the registry reload fails 1.
      - The existing `rename_references`, `file_ops`, prefab and `unknown_keys` tests pass.
    - **Run:**
      - fmt;
      - clippy: `engine_scene` all features, `engine_scene`/`engine_editor`/`engine_mcp`, `engine_sprite` scene, the destruction engine targets, wasm32 for `engine_scene` (project-files), `engine_editor` and the plain web player;
      - workspace check;
      - tests: `engine_scene` 22/29/39 (default, project-files, all features), `engine_mcp` 92, `engine_editor` 155, `engine_sprite` 23 (scene) and 31 (destruction), `engine` area_streaming 5, destruction2d 6, `engine_playtest` 4;
      - **export proofs, same numbers as items 64, 66 and 67:** painted, starter, lit, material, Meadowbrook, wall, cooked, scripthit, cues and authored on Chromium WebGPU and WebGL2, backend asserted. Natively, the same three destruction digests.
    - **Remains:**
      - **Held drafts:** a held prefab draft stays as its file says until it is saved, so instances of a held prefab resolve the old path (Play refuses) until the draft is saved.
      - **Named, not fixed:** script references in `.autosave.json` recovery copies of maps and prefabs (fixed in item 69, hub #2641); number spelling; the prefab `UnknownField` validation decision.
      - **Missing scripts:** MCP's `scene_validate` does not report an entity whose script is missing (fixed in item 70, hub #2643).
      - **No Studio dry-run UI.**
69. **A script rename re-points the recovery copies of maps and prefabs (hub #2641, queue item 3).**
    - **Who writes and reads them:** only Studio. MCP has no autosave code and sees the copies as plain files.
      - **A map's copy** is written by `tick_autosave` (`SceneDocument::write_autosave`, every 60 s while dirty, paused in Play and the recover prompt). It is offered whenever `<map>.autosave.json` exists (`has_autosave_recovery`, no age or size check), and recovered by `recover_autosave` through `SceneDocument::load_from_path`.
      - **A prefab's copy** is written for a dirty prefab tab (`PrefabDraft::write_recovery`). It is offered when the tab opens if `draft_recovery::read` passes and the copy has the same `prefab_id` and differs from the file. `read` requires a regular file of at most 16 MiB that is no older than the prefab file.
    - **Reproduced at `8ee685e`:** the item 68 fixture, plus a recovery copy of the open map (renamed) and of `guide_kit` (renamed, unknown key), each written after its file. Before the rename, Studio offered both. The script was renamed in Studio and over MCP `project_file_edit`.
      - **The dry run listed no copies**, and both copies kept `guide.pscript` in both hosts.
      - **Recovery brought back the old path.** The recovered map had entity 2 on `guide.pscript`, Studio's Play refused ("`behaviors/guide.pscript` (attached to #2) is missing"), and the export check refused ("Scene entity 2 script behaviors/guide.pscript ...").
      - **Item 68 also lost the prefab's recovery.** Rewriting `guide_kit.prefab.json` made the file newer than its copy, so Studio silently stopped offering the unsaved edit.
    - **Fix, in `engine_scene::file_ops` behind `ProjectFileHost`:** `plan_recovery_rewrites` plans every map's and prefab's copy after the maps and prefabs (`plan_disk`). Every host rewrites them on disk, held or not.
      - **Eligibility is shared, not copied:** `document::draft_recovery_is_current` is now the one rule, used by Studio's `draft_recovery::read` and by the rename.
      - **Which copies are read:** a map's copy whenever it exists; a prefab's only while it is offered. A copy that is not offered is never read, written or touched, and never blocks the rename.
      - **Rewrite:** the reference's text only, keeping unknown keys. A map's copy re-points the entities `script_reference_targets` finds, and a prefab's copy re-points `patina.behavior.asset`. Parsed, never validated.
      - **One operation:** copies are written with the maps and prefabs, and a failure puts every written file back.
      - **Kept current:** each offered prefab copy whose prefab file was rewritten is set no older than the file afterwards (`keep_current`, mtime only, no bytes). The same happens after Undo and after a put-back, so an offered copy stays offered.
      - **Dry run and result:** `ScriptReferences` and `FileUndoRecord::RenamedOrMoved` gain `recovery: Vec<RecoveryReferences>`. MCP's dry run and result add `recovery: [{recovery, file}]`, and Studio's log names each copy.
      - **Undo File Action:** an unchanged copy gets its bytes back; one edited since keeps the edit with the reference re-pointed back; a refusal keeps the record.
      - **Refusals, naming the copy:** `SceneSdkError::RecoveryReference`, and `recovery` in MCP's error. Codes:
        - `project.references.recovery_unreadable` (a map's copy only);
        - `project.references.recovery_unparseable` (also a newer schema);
        - `project.references.not_located` (escaped reference);
        - `project.references.recovery_changed`;
        - `project.references.write_failed`.
      - **Unchanged:** renames of other kinds touch no copy. Trash, path refusals, `expected_revision`, permission tiers, audit, autosave timers and pause rules are unchanged. The `project_file_edit` description says "every map, prefab and recovery copy" (+15 bytes, within the `tools/list` budget).
    - **Tests:**
      - **`engine_mcp` `rename_recovery_references` (11):**
        - **Dry runs match:** Studio and MCP list the same copies and change nothing.
        - **Rename gives the same trees:** identical disk trees apart from the draft Studio holds. Each copy equals the original with only the reference changed, unknown key intact.
        - **Recovery works afterwards:** in both projects the recovered map has the new path, Play starts and the export check passes. The kit's copy is still offered and brings back its edit with the new path.
        - **Undo returns both copies byte for byte**, still offered.
        - **A copy edited after a move** (Studio autosaved again) keeps the edit through Undo.
        - **A copy not using the script** keeps its bytes and stays offered through the rename and Undo.
        - **Copies not offered:** a stale copy (unparseable and mentioning the script) and an unreadable prefab copy are not touched, do not block, and stay not offered.
        - **Refused alike, nothing changed, in the dry run too:** unparseable and newer-schema map and prefab copies, an escaped reference, and an unreadable map copy.
        - **An Undo refused by a broken copy** keeps the record and works once the copy is fixed.
        - **Other kinds:** renaming a prefab touches no copy.
      - **`engine_scene` `file_ops`:** a copy changed meanwhile refuses with `recovery_changed`, the map, prefab and prefab copy already written are put back, and the prefab's copy is still offered.
      - **Failed on the old code:** the `8ee685e` probe above.
      - **Mutations, each failing tests:**
        - skipping recovery copies fails 7;
        - skipping `keep_current` fails 2;
        - reading prefab copies that are not offered fails 1.
        - Not counted: dropping Undo's put-the-bytes-back branch for an unchanged copy fails none. That is an equivalent mutant, because re-pointing the reference back gives the same bytes.
      - The existing `rename_references`, `rename_prefab_references`, `file_ops`, prefab, `unknown_keys` and autosave/recovery tests pass.
    - **Run:**
      - fmt;
      - clippy: the same targets as item 68, native and wasm32;
      - workspace check;
      - tests: `engine_scene` 22/30/40 (default, project-files, all features), `engine_mcp` 103, `engine_editor` 155, `engine_sprite` 23 (scene) and 31 (destruction), `engine` area_streaming 5, destruction2d 6, `engine_playtest` 4;
      - **export proofs, same numbers as items 64 and 66-68:** on Chromium WebGPU and WebGL2 with the backend asserted, and natively the same three destruction digests.
    - **Remains:**
      - **The item 68 limits:** held drafts unsaved, number spelling, the `UnknownField` decision, `scene_validate` missing-script reporting (fixed in item 70, hub #2643), and no Studio dry-run UI.
      - **Undo covers only what the rename recorded,** as for maps and prefabs. A recovery copy Studio first autosaves after the rename, from a map or draft already on the new path, keeps the new path through Undo.
      - **Untouched:** script and loop-point recovery copies, which hold no script references.
70. **Studio's Problems list and MCP's `scene_validate` report a missing script (hub #2643, queue item 3).**
    - **Reproduced at `da6d40a`** on the item 68 fixture. Entity 2's `patina.behavior.asset` was set to `behaviors/missing.pscript`.
      - **Not reported:** MCP's `scene_validate` returned no problems, and Studio's Problems list was empty.
      - **Play refused:** "Play didn't start because `behaviors/missing.pscript` (attached to #2) is missing."
      - **Export refused:** MCP's `scene_export` dry run failed with `export_error`, "Scene entity 2 script behaviors/missing.pscript: missing or invalid sprite file ...".
    - **What each path checks:** both hosts' validation is one function, `engine_sprite::project_checks::scene_problems`. It runs `validate_scene` (built-in and starter checks, plus each component validated against the registry) and then the import asset checks; there was no script check.
      - **Play** resolves each behavior through its prefab, falls back to the descriptor's default script when `asset` is absent, and looks the script up among Studio's open scripts.
      - **Export** reads the script file from the project.
    - **Neighbouring cases, checked at `da6d40a`:**
      - **Prefab instance whose prefab's script is missing:** silently passed; Play and export refused entity 12. This is the same code path and the same bug, so it is fixed.
      - **Empty script path (`""`):** silently passed; Play refused it as missing and export refused it. The same bug, so it is fixed, with a "no script" message.
      - **No `asset` key:** the default script is used. Clean before and after.
      - **Path outside the project (`../outside.pscript`):** already reported, as an error from the component's own validation (`validate_rel`). Not reported twice.
      - **Script present but uncompilable:** silently passes. Play and export refuse it with the compile error, and Studio's script workspace shows the diagnostic. Not fixed here.
      - **Missing non-script assets** (an audio emitter's sound, a material file): silently pass, and export refuses them. Not fixed here.
    - **Fix, in the shared path:** `engine_scene::preview::missing_script_problems` adds one error for each entity whose behavior script, resolved through its prefab as Play resolves it, the host does not know. `scene_problems` calls it for both hosts.
      - **What counts as known:** a script the host holds (Studio: its open scripts, the same set Play checks; MCP: none) or a regular file in the project.
      - **Structured:** `ValidationProblem` gains `code: Option<&'static str>`. The new problem has code `scene.script_missing` (`preview::SCRIPT_MISSING`), the entity, and the script's path in `asset_ref`. MCP's problem JSON adds `code` only when a problem has one, so existing problems are unchanged.
      - **Browser Studio** runs the same check against its open scripts.
      - **Reports only:** nothing is refused or changed. Saves, renames and loading work as before, and `scene_validate` stays read-only (the same revision, the same bytes).
      - **Wording:** the `scene_validate` description now lists "missing scripts" (+17 bytes, within the `tools/list` budget).
    - **Tests (`engine_mcp` `missing_script`, 7):**
      - **Missing script:** MCP reports `scene.script_missing` with entity 2 and the path, Studio's problems are word for word the same, and Play refuses the same entity.
      - **Prefab instance:** reported on instance 12 alike.
      - **Empty path:** reported alike.
      - **Clean:** a valid scene, a behavior with no `asset` key, and the sample Studio starts with stay clean. An outside path keeps its single existing error.
      - **Fixing clears it:** pointing the entity at a present script clears it in both hosts. Trashing the script reports it on entities 2 and 12, Undo File Action clears it, and writing the file by hand clears it.
      - **Refuses nothing:** validating twice changes nothing. MCP saves and renames, and Studio edits, saves and renames, with the problem still reported.
      - **Held script:** a script Studio holds unsaved counts in Studio, as its Play counts it. MCP reports the file missing until Studio saves it.
      - **Failed on the old code:** the `da6d40a` probe above.
      - **Mutations, each failing tests:** dropping the check fails 6, ignoring held scripts fails 1, ignoring project files fails 7, and not resolving through prefabs fails 2.
      - The existing `validate`, `file_ops`, `rename_references`, `rename_prefab_references`, `rename_recovery_references`, prefab and `unknown_keys` tests pass.
    - **Run:**
      - fmt;
      - clippy: the item 68 targets, native and wasm32 (`engine_editor` for the browser Studio too);
      - workspace check;
      - tests: `engine_scene` 22/30/40, `engine_mcp` 110, `engine_editor` 155, `engine_sprite` 23/31, `engine` area_streaming 5, destruction2d 6, `engine_playtest` 4;
      - **export proofs:** they pass on Chromium WebGPU and WebGL2 with the backend asserted, and natively the three destruction digests are unchanged.
    - **Remains:**
      - **Studio and MCP can differ only by what Studio holds:** a script Studio holds in its script workspace but not on disk (for example a new one not yet saved) counts in Studio, as in its Play, and is missing for MCP and export.
      - **Not reported by validation:** uncompilable scripts (fixed in item 71, hub #2645) and missing non-script assets (sounds, materials). Play and export refuse them.
      - **Only the new problem has a code;** the other problems are still identified by their message.
      - **The item 68 limits:** held drafts unsaved, number spelling, the `UnknownField` decision, and no Studio dry-run UI.

71. **Studio's Problems list and MCP's `scene_validate` report a script that does not compile (hub #2645, queue item 3).**
    - **Reproduced at `4ad3f9b`** on the item 68 fixture, with `guide.pscript` (used by Rowan #2 and the kit's instance #12) made `object Broken / on oops( / end`.
      - **Not reported:** MCP's `scene_validate` and Studio's Problems list were both empty.
      - **Play refused:** "Play didn't start because guide.pscript line 4 has an error (PS0001)."
      - **Export refused:** "Script behaviors/guide.pscript line 4: PS0001 Unclosed `object Broken` ...".
    - **What compiles where (from code):**
      - **Studio's Play and its Script Workspace:** `recompile_all_package` compiles every script Studio holds, each alone and then as a package, with Studio's behavior registry (from `patina.project.json` when there is one). Play refuses on the attached copy's `first_error()`.
      - **Export:** `compile_scripts` compiles the attached scripts read from disk (`files::read`, at most `MAX_SCRIPT_BYTES` = 256 KiB, UTF-8) with `script_registry()`: each self-contained file alone, then the package.
      - **Warnings:** the compiler never emits a warning (`DiagnosticSeverity::Warning` is never constructed), so there is no "compiles with warnings" case.
    - **Neighbouring cases at `4ad3f9b`:** all of the following passed validation silently in both hosts.
      - **Prefab-instance behavior:** Play and export refused #12. This is the same code path, so it is covered.
      - **One broken script shared by several entities:** refused by Play and export.
      - **Broken held copy over a good file:** Studio's Play refused it; export passed.
      - **Good held copy over a broken file:** Play passed; export refused it.
      - **Non-UTF-8 script:** Studio does not load it, so its Play calls it "missing"; export refuses it with "is not UTF-8 text". Widened plainly: this is the same read-then-compile path export uses, so validation reports it as not compiling, with no location. A script over 256 KiB takes the same path and is reported with export's read error.
      - **Already reported, one problem each and not reported twice:** a missing script, an empty path (item 70) and an outside path (the component's own validation).
    - **Fix, in the shared path, with no MCP-only check and no new tool:**
      - **One compile entry point:** `engine_script::scene_play::check_scripts` is the structured form of `compile_scripts` (export's messages are byte for byte unchanged), and `failing_scripts` finds every script it refuses. It sets each refused script aside and checks the rest again, so one broken script does not hide another, and a linking error is charged to the scripts that extend.
      - **One reader:** export's script read is now `project::export::read_script`, shared with validation.
      - **Shared check:** `engine_scene::preview::script_problems` (replacing item 70's `missing_script_problems`) asks the host once about every script the scene uses, resolved through prefabs as Play resolves them. It adds `scene.script_missing` (item 70) or the new `scene.script_uncompilable`.
      - **What judges a script:** `scene_problems` judges a script Studio holds by the copy's `first_error()`, as its Play does. Every other script is the project file, read and compiled as export does. MCP holds none. Browser Studio judges its held copies and calls the rest missing.
      - **Structured:** `ValidationProblem` gains `diagnostic: Option<ProblemDiagnostic { code, title, line, column }>`. MCP's problem JSON adds `diagnostic` only to problems that have one.
      - **Reports only:** nothing is refused, mutated or written, held scripts included.
      - **Wording:** the `scene_validate` description now says "missing or uncompilable scripts" (+16 bytes, within the `tools/list` budget).
    - **Cost (measured, dev profile):** checking `guide.pscript` takes about 16 µs, a valid script at the 256 KiB cap about 22 ms, and a whole Meadowbrook `scene_validate` round trip about 65 µs.
      - **Studio compiles nothing new** for scripts it holds: it reuses the result its workspace already keeps.
      - **MCP compiles each distinct script once per call,** bounded by export's existing 256 KiB read cap. Each broken script costs one more pass over the scripts before it. No cache was added.
    - **Tests:**
      - **`engine_mcp` `uncompilable_script` (8):**
        - **Shared broken script:** reported on #2 and #12 alike with code, path and `PS0001` at line 4, column 1, word for word in both hosts. Play and export refuse it.
        - **Prefab instance:** reported on #12 alike.
        - **Two broken scripts:** both reported.
        - **Non-UTF-8 script:** reported with export's reason and no location.
        - **No double reporting:** a valid scene stays clean, and a missing, empty or outside script keeps its one problem.
        - **Fixing clears it:** fixing the file clears it over MCP. Fixing Studio's held copy clears it in Studio without writing the file.
        - **Held copies, as Play judges them:** a broken copy over a good file is reported in Studio, Play refuses it, the file is untouched, and MCP and export pass. A good copy over a broken file is clean in Studio and Play starts, while MCP and export refuse it.
        - **Refuses nothing:** validating changes nothing, and saves and renames work.
      - **`engine_script` `scene_play` (2):** `check_scripts` says in parts exactly what `compile_scripts` says, and `failing_scripts` finds every refused script and charges a linking error to the script that extends.
      - **Failed on the old code:** the `4ad3f9b` probe above.
      - **Mutations, each failing tests:**
        - dropping the compile check fails 7;
        - ignoring failing project files fails 5;
        - ignoring errors in held copies fails 6;
        - reporting only the first broken script fails 2;
        - treating an unreadable script as compiling fails 1.
      - The existing `missing_script`, `validate`, `file_ops`, `rename_references`, `rename_prefab_references`, `rename_recovery_references`, prefab and `unknown_keys` tests pass.
    - **Run:**
      - fmt;
      - clippy: the item 68 targets plus `engine_script` and `engine_sprite` (import-authoring), native and wasm32;
      - workspace check;
      - tests: `engine_script` 52, `engine_scene` 22/30/40, `engine_mcp` 118, `engine_editor` 155, `engine_sprite` 23/31, `engine` area_streaming 5, destruction2d 6, `engine_playtest` 4;
      - **export proofs:** they pass on Chromium WebGPU and WebGL2 with the backend asserted, and the three native destruction digests are unchanged. These ran just before `ScriptsError::diagnostic` was boxed for clippy. The boxing is type-only, and its strings are pinned by the `check_scripts` unit test.
    - **Remains:**
      - **Registries can differ:** Studio compiles with its project's behavior registry, while export (and so MCP's validation) uses the default one. A project whose `patina.project.json` adds actions can be clean in Studio and refused by MCP and export. This disagreement between Play and export predates this change and is not changed here.
      - **Wording differs for a non-UTF-8 script:** Studio's Play calls it missing, while validation and export say it is not UTF-8.
      - **Held copies:** Studio and MCP still differ where Studio holds a copy that differs from the file, as each host's Play or export does.
      - **Not reported:** missing non-script assets (sounds, materials; fixed in item 72, hub #2647) and an attached script's parameter errors, which export finds when it starts instances (item 73, hub #2652).
      - **Only the two script problems carry a code** (item 72 adds a third).
      - **The item 68 limits:** held drafts unsaved, number spelling, the `UnknownField` decision, and no Studio dry-run UI.

72. **Studio's Problems list and MCP's `scene_validate` report a missing material, sound or image (hub #2647, queue item 3).**
    - **Reproduced at `4a80ac7`** on the item 68 fixture:
      - **The fixture:** a sound `audio/bell.ogg` on Rowan (#2), a material `materials/ink.material.json` on #3, a particle image `fx/spark.png` on #4, and a sound `audio/kit.ogg` in the kit prefab, which its instance #12 takes. None of the files exist.
      - **Not reported:** MCP's `scene_validate` and Studio's Problems list were both empty.
      - **Export refused** each one (dry run, one at a time): "audio/bell.ogg: No such file or directory (os error 2)", "Scene entity 3 material materials/ink.material.json: ... No such file or directory", "fx/spark.png: No such file or directory".
      - **Studio's Play started**, with these and with missing rig and terrain images. Only export refuses them, not Play as #2647 first assumed (corrected in #2648).
    - **What a scene can name and what export reads (from code):**
      - **The same read:** export's `prepare` reads, with `files::read` through `files::resolve` (a regular file inside the project, no symlinks, at most 64 MiB, or 64 KiB for a material):
        - `engine.material2d` `material`;
        - `engine.audio_emitter_2d` `sound`;
        - `engine.particle_emitter_2d` `image`;
        - the slot-variant and mesh images of `engine.rig_2d` `settings`;
        - the `fill_image` and `cap_image` of `engine.spline_terrain_2d` `settings`.
        - Each is read after the component's settings parse and pass `validate()`.
      - **Widened plainly:** the particle, rig and terrain images take exactly this check, so validation reports them too.
      - **Not the same path, not taken:**
        - `engine.destructible` `structure` is checked by destruction's own `cooked()` findings;
        - `engine.proxy_sidecar` is refused outright as a component export cannot carry;
        - sprite and tile sources were already reported, as "cannot draw" warnings;
        - scripts are items 70 and 71.
    - **What each path does with these files (from code and the probe):**
      - **Studio's Play and viewport never refuse them.** Play checks only scripts before it starts. The viewport does not bind `engine.material2d`, and draws an audio emitter only as a gizmo.
      - **The exported game loads each by path from its own bundle and refuses nothing:** sounds through `engine_audio` sync `load_audio`, particle images through `load_image`, rig and terrain images through `images.resolve`, and materials through the material library's `track`. It never meets a missing one, because export refuses first.
      - **Export refuses each**, as above. It is the one path that checks them, so validation reuses export's list and resolution. No Play or export refusal was added or changed.
      - **Validation reported none of them.**
    - **Neighbouring cases:**
      - **Prefab instance:** resolved through the prefab as export resolves it, and reported on the instance.
      - **Several entities sharing one missing file:** one problem each.
      - **Empty path:** export skips it, so it stays clean.
      - **Outside-project path:** the component's own validation already reports it once (`validate_rel` for the asset field, the material path rule, rig and terrain `validate()`), and it is not reported again.
      - **Assets Studio holds unsaved:** only materials, as Material Editor drafts. Export reads the file, so validation judges the file in both hosts, and a held draft for a missing file is still reported and never written.
    - **Fix, in the shared path, with no MCP-only check and no new tool:**
      - **One list of files:** `engine_sprite::project::export::component_files` lists the files each component names, as `(kind, path)`. Export now reads exactly that list, and its messages are unchanged.
      - **One presence check:** `export::asset_is_file` is export's own `files::resolve`.
      - **Shared check:** `project_checks::asset_problems` (Studio's Problems list and MCP's `scene_validate`) adds one `scene.asset_missing` error for each missing file per entity, resolved through prefabs.
      - **Structured:** `ValidationProblem` gains `asset_kind` (`material`, `audio` or `image`) beside `asset_ref`. MCP adds `asset_kind` only to problems that have one.
      - **Reports only:** it stats files and reads, writes and refuses nothing. With no cache, the cost is one stat per file named.
      - **Wording:** the `scene_validate` description now says "missing files and LDtk sprite PNGs" (+10 bytes). **`tools/list` with every permission is now 32,758 bytes of its 32,768-byte budget.**
    - **Tests:**
      - **`engine_mcp` `missing_asset` (7):**
        - **Every kind, alike:** the four files are reported on #2, #3, #4 and #12 with path and kind, word for word alike in both hosts. Studio's Play starts, and export refuses.
        - **Export agrees:** each kind alone is reported with the same path export refuses.
        - **Rig and terrain images:** reported, a rig image used by several variants once, and a file two of one entity's components name once. Studio's Play starts, and export refuses.
        - **Shared and restored:** one shared missing sound is reported on both entities, and restoring it clears both hosts and lets export read it.
        - **Nothing twice or without cause:** present files and empty paths stay clean, an outside path keeps its one existing problem, and a missing script plus a missing sound on one entity give one problem each.
        - **Held material:** a material held unsaved is reported alike and not written.
        - **Refuses nothing:** validating changes nothing, and saves work.
      - **Failed on the old code:** the `4a80ac7` probe above.
      - **Mutations, each failing tests:**
        - dropping the check fails 7;
        - treating every file as present fails 7;
        - skipping prefab resolution fails 2;
        - dropping the per-entity dedupe fails 1;
        - reporting outside paths again fails 1;
        - dropping rig meshes from the list fails 1.
      - The existing `missing_script`, `uncompilable_script`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, material, rig and spline export tests pass.
    - **Run:**
      - fmt;
      - clippy: the item 71 targets, native and wasm32;
      - workspace check;
      - tests: `engine_script` 52, `engine_scene` 22/30/40, `engine_mcp` 125, `engine_editor` 155, `engine_sprite` 23/31, `engine` area_streaming 5, destruction2d 6, `engine_playtest` 4;
      - **export proofs:** they pass on Chromium WebGPU and WebGL2 with the backend asserted, and the three native destruction digests are unchanged.
    - **Remains:**
      - **Other export refusals stay silent in validation:** a material whose definition does not parse or validate (fixed in item 74, hub #2654); a material's shader or texture that is missing (preflight refuses it; fixed in item 75, hub #2656); a file over export's size cap (fixed in item 76, hub #2658); a destructible's `structure` file (destruction's own findings); a sound's optional sidecar.
      - **Browser Studio** has no project files, so it does not run these checks, as before for sprites.
      - **Still named:** attached-script parameter errors (item 73, hub #2652), the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the `UnknownField` decision, and no Studio dry-run UI.
      - **Only the three problems named in items 70-72 carry a code.**

73. **`patina.behavior.params` is a registered field; validation reports each override Play and export refuse (hubs #2650, #2652, queue item 3).**
    - **Reproduced at `1339f2b`** on the item 68 fixture, with `guide.pscript` given `param greeting: Text = "Welcome!"` and `param visits: Int = 0`.
    - **Parameter errors that exist in code:** there are only three, all checked against the compiled script.
      - a value that is not a bool, whole number or text (`scene_play::json_to_script_value`, from `attachments`);
      - an unknown parameter (`ScriptRuntime::spawn_instance`);
      - a wrong type (`ScriptRuntime::spawn_instance`).
      - There is no range check and no required value: every `param` has a default.
    - **What each path did:**
      - **`params` was not a registered field:** `patina.behavior` had only `asset`. MCP's `component.set` refused it ("Unknown property `params` on component `patina.behavior`"), `schema_describe` listed only `asset`, and Studio's Inspector had no field.
      - **Validation flagged every `params`, valid ones too,** with that uncoded message, in both hosts alike: scene, prefab file and instance override.
      - **Studio's Play refused every scene with `params`, valid or not,** with that message. Had it got further, it dropped values it could not convert and ignored `spawn_instance`'s error (`let _ =`), so the entity would have run no script.
      - **Export accepted valid params and refused bad ones,** for example "Script Entity 2: Unknown parameter `greting` on behavior `behaviors/guide.pscript`.". **It silently passed a `params` that is not an object.**
      - **The exported game** spawns instances through the same `spawn_instance`.
    - **Decision (#2652, option A):** register the field rather than document the disagreement or break export. The general UnknownField question is not decided here: other unknown properties keep their existing, uncoded problem (tested).
    - **Fix:**
      - **Registered:** `patina.behavior` gains a reflected `params` field (`ValidatedJson`: an object, or null for none; schema "object of boolean, integer or string"). Studio's Inspector shows it as a JSON field whose Apply runs the shared property command. MCP's `schema_describe`, `component.set`, `entity_get`, `undo` and `docs_search` get it by registration, with no MCP code.
      - **One rule:** `engine_script::runtime::check_override` is `spawn_instance`'s rule, factored out with its messages unchanged. `scene_play::param_problems` applies `json_to_script_value`, then that rule. It judges only, and runs no script code.
      - **Validation (shared path):** `scene_play::param_validation` runs from `project_checks::scene_problems` (Studio's Problems list and MCP's `scene_validate`), and from browser Studio for scripts it holds. It adds one problem per refused override:
        - `scene.script_param_unknown`, or `scene.script_param_invalid` for a wrong type or an unconvertible value;
        - with the entity, the script in `asset_ref`, and `parameter` (`name`, `expected`, `got`), which `ValidationProblem` gains and MCP adds only when set.
      - **What it judges against:** Studio judges a script it holds by the artifact its Play registers, and every other script by the project file compiled as export compiles it (`scene_play::compiled_scripts`). `scene_problems` now takes Studio's held `CompileResult`s, and `scene_play::held_check` gives the compile verdict both hosts used before.
      - **No double reporting:** a missing or uncompilable script keeps exactly its one problem, and its overrides are not judged.
      - **A `params` that is not an object** is the field's own validation error, reported once by the built-in validator. It now carries `scene.script_param_invalid` and the script, with no `parameter`.
      - **Studio's Play** honours valid params. It refuses a bad override before it starts, with export's words ("Play didn't start: Entity 2: Unknown parameter ..."), and logs any other spawn refusal instead of dropping it.
      - **Export:** its messages are unchanged for object params. It now refuses a non-object `params` with the field's validation ("Entity 2: Invalid value for `patina.behavior.params`: expected an object, got a string"), which **it previously passed**.
      - **Reports only:** validation refuses, mutates and writes nothing.
      - **Budget:** `tools/list` is unchanged at 32,758 bytes; no tool description changed.
    - **Tests:**
      - **`engine_mcp` `script_params` (7):**
        - **Authoring parity:** MCP discovers (`schema_describe`, `docs_search`), sets, reads and undoes `params`, Studio's registry has the same field, the shared property command sets and undoes it, and Play says the override, then the default after undo.
        - **Every refused kind, alike:** unknown, wrong type, not a whole number, not a value, and non-object are each reported once with code, entity, script and parameter, word for word alike in both hosts, and refused by Play and export with the same judgement.
        - **Prefab file and instance override:** reported on #12 alike, and export refuses them.
        - **Fixing clears both hosts:** fixing through each host's command clears it, and export and Play then accept.
        - **Nothing twice or without cause:** valid params, empty and null stay clean; a missing or uncompilable script keeps its one problem; another unknown property keeps its uncoded problem.
        - **Held copy:** a held copy declaring the parameter is clean in Studio and Play starts, while MCP and export, which judge the file, refuse it. Nothing is written.
        - **Refuses nothing:** validating changes nothing, and saves work.
      - **`engine_script` `scene_play` (1):** `param_problems` refuses exactly what `spawn_instance` and `attachments` refuse, in their words.
      - **Failed on the old code:** the `1339f2b` probe above. Unregistering the field fails all 7.
      - **Mutations, each failing tests:**
        - dropping the parameter check fails 5;
        - dropping the registration fails 7;
        - ignoring held copies fails 5;
        - Play ignoring bad params fails 1;
        - an uncoded non-object fails 1;
        - export passing a non-object fails 1;
        - an override rule that accepts everything fails 3 integration and 1 unit.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `validate`, `file_ops`, `rename_*`, prefab and `unknown_keys` tests pass.
    - **Run:** `cargo fmt --check`; tests for `engine_script` (53), `engine_scene` (22, 30 with project-files, 40 with all features), `engine_mcp` (132), `engine_editor` (155), `engine_sprite` (23 scene, 31 destruction), `engine` area streaming (5) and destruction (6), and `engine_playtest` (4), all passing; clippy `-D warnings` on `engine_script` (native and wasm32), `engine_sprite` import-authoring and scene, `engine_scene`, `engine_editor` (native and wasm32), `engine_mcp` and the `engine` examples; the workspace check; and the browser export gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, authored), each on WebGPU and WebGL2 with the backend asserted, plus native.
    - **Remains:**
      - **Export's message keeps its doubled period** ("...`guide.pscript`.. Fix it in the Script Workspace"), unchanged as asked.
      - **Overrides on an uncompilable or missing script** are judged once it compiles.
      - **Still named:** the other silent export refusals (item 72), the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

74. **Studio's Problems list and MCP's `scene_validate` report a material file export refuses because its definition does not parse or validate (hub #2654, queue item 3).**
    - **Reproduced at `b5c0f14`** on the item 68 fixture, with the spawn (#3) and signpost (#4) bound to `materials/ink.material.json` and the water shader present. Ten broken files were each silent in both hosts while export refused them:
      - JSON syntax;
      - an unknown field;
      - a missing field;
      - an unknown stage;
      - non-UTF-8 bytes;
      - a bad ID;
      - a bad shader path;
      - a repeated binding;
      - too many uniforms;
      - a non-finite default.
      - The kit prefab case was silent too.
    - **What each path does, from code:**
      - **Where materials live:** a material is a project file named by `engine.material2d`'s `material` (`export::component_files`, kind `material`).
      - **Export** reads it with `files::read` (inside the project, at most 64 KiB), parses it (`serde_json::from_slice::<MaterialDef>`, which denies unknown fields), then runs `MaterialDef::validate`. It refuses the first failure with "`{material}`: {reason}". A read failure is "Scene entity N material `{material}`: {e}".
      - **The exported game** loads the same way (`MaterialLibrary`: `from_slice`, then `validate`) and logs a warning. It never sees a refused file, because export refused it first.
      - **Studio's Play** does not read material files.
      - **Studio's Material Editor and MCP's `material_*` tools** hold drafts. A draft opens a file that parses, and they validate (definition and shader) before applying an edit. Export does not read drafts.
      - **Validation** reported only a missing material (item 72); it read no material file.
    - **Invalid-definition errors that exist in code:**
      - **Parse failure,** from serde: syntax, unknown or missing field, wrong type, unknown stage or blend, and invalid UTF-8.
      - **Validation failure,** from `MaterialDef::validate`: ID, shader path, more than two textures, invalid or repeated binding name, texture path, non-finite default, and uniforms past two aligned vec4s.
      - Export refuses both alike, in the same words.
      - **Non-UTF-8 is the same parse path** (`from_slice`), not a separate check, so it is covered without widening.
      - Export does not check a binding's `overrides` against the definition; those are checked when the binding is edited (`validate_bindings`) and stay out of this slice.
    - **Fix:**
      - **Shared judgement:** `export::material_definition` is export's parse-then-validate, factored out with export's wording unchanged. `export::material_fault` reads the file as export does and returns why export refuses its definition.
      - **Where it runs:** `project_checks::missing_files`, the shared path for Studio's Problems list and MCP's `scene_validate`, now judges every material file export would find. One it refuses is a `scene.material_invalid` problem, with the entity, the material in `asset_ref`, `asset_kind` `material`, and export's reason in the message.
      - **No double reporting:** a missing material keeps exactly its one `scene.asset_missing` problem. A file export cannot read at all (over the size cap, outside the project) is left as before. A material is reported once for each entity that names it, as item 72 reports missing files.
      - **What it judges:** both hosts judge the file on disk, as export does, so an unsaved fix held in a draft does not clear it, and saving the fix does.
      - **Browser Studio** has no project files, as before.
      - **Reports only:** validation refuses, mutates and writes nothing.
      - **Budget:** `tools/list` is unchanged; no tool or description changed.
    - **Tests (`engine_mcp` `material_invalid`, 5):**
      - **Every refused kind, alike:** all ten kinds are reported once on each of #3 and #4, word for word alike in both hosts, with export's exact reason, and export refuses each with unchanged words.
      - **Prefab file and instance binding:** reported on #12 alike, and export refuses them.
      - **Valid, empty and missing:** a valid material and an empty binding stay clean, and export accepts them; a missing material keeps its one `scene.asset_missing`.
      - **Fixing clears both hosts:** an unsaved fix in MCP's `material_edit` or Studio's draft still reports, and `material_persist` or the draft's persist clears both hosts, after which export accepts.
      - **Refuses nothing:** validating changes no file, and both hosts save.
      - **Failed on the old code:** the `b5c0f14` probe above.
      - **Mutations, each failing tests:**
        - dropping the check fails 4;
        - parsing without validating, in export and validation alike, fails 3;
        - reporting a shared material on one entity only fails 3.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys` and `material` tests pass.
    - **Run:** `cargo fmt --check`; tests for `engine_material` (2), `engine_scene` (22, 30 with project-files, 40 with all features), `engine_mcp` (137), `engine_editor` (155), `engine_sprite` (23 scene, 31 destruction), `engine` area streaming (5) and destruction (6), and `engine_playtest` (4), all passing; clippy `-D warnings` on `engine_sprite` import-authoring and scene, `engine_scene`, `engine_editor` (native and wasm32), `engine_mcp` and the `engine` examples; the workspace check; and the browser export gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, authored), each on WebGPU and WebGL2 with the backend asserted, plus native.
    - **Remains:**
      - **Still silent, as before:** a material's missing shader or texture (preflight refuses it; fixed in item 75, hub #2656), a file over export's size cap (fixed in item 76, hub #2658), a destructible's structure file, and a sound's optional sidecar.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

75. **Studio's Problems list and MCP's `scene_validate` report a material's missing shader or texture (hub #2656, queue item 3).**
    - **Reproduced at `a151130`** on the item 68 fixture, with #3 bound to `materials/ink.material.json` (the water material plus one texture, `art/noise.png`). Each case was silent in both hosts while preflight (`scene_export` dry run) and export refused it:
      - a missing shader (`water.wgsl`);
      - a missing texture;
      - both missing;
      - the kit prefab's binding with its shader missing.
      - The wording is "missing or invalid sprite file: {path}"; "sprite" is the pre-existing word, kept.
    - **What each path does, from code:**
      - **What a material names:** a definition names its `shader` (a `.wgsl` path, required) and up to two `textures[].path`. There are no other shader stages or file references, and no empty or optional reference: an empty path fails `MaterialDef::validate` (item 74).
      - **How paths resolve:** paths are project-relative as written.
      - **Export (`prepare`)** adds the shader and texture paths of each material it accepts to the files it carries. **Preflight (`plan`)** resolves each carried file with `files::resolve` and refuses the first that fails, in path order. **The export write** reads each one (`read_capped`).
      - **The exported game** loads them by asset path when it binds the material. It never sees a missing one, because export refused it first.
      - **Studio's Play** does not read material files.
      - **Drafts:** the Material Editor's and MCP's `material_edit` drafts check the shader and textures before applying an edit (`validate_source`). Export does not read drafts.
      - **Validation** did not read material files' references.
    - **Fix:**
      - **Shared list:** `export::material_files` is the list of files a definition names (shader, then textures), which export now carries from. `export::read_material_definition` is export's read-and-judge of a material file (item 74's check, now also returning the definition).
      - **Where it runs:** `project_checks::missing_files` (Studio's Problems list and MCP's `scene_validate`) checks each file a material export accepts names, with `export::asset_is_file`, which is preflight's `files::resolve`.
      - **The problem:** a missing one is `scene.material_file_missing`, with the entity, the missing file in `asset_ref`, `asset_kind` `shader` or `texture`, and the material in a new `material` field. `ValidationProblem` gains `material`, and MCP adds it only when set.
      - **No double reporting:**
        - A missing (item 72) or refused (item 74) material keeps exactly its one problem, and its files are not judged.
        - A file is reported once per entity, even when named by two texture bindings.
        - A file one of the entity's components names itself (for example a particle image) keeps that component's single `scene.asset_missing`.
        - A material shared by several entities is reported on each.
      - **What it judges:** both hosts judge the file on disk, as export does, so a draft held unsaved does not clear it.
      - **Browser Studio** has no project files, as before.
      - **Reports only:** validation refuses, mutates and writes nothing. Preflight's and export's refusals and wording are unchanged.
      - **Budget:** `tools/list` is unchanged; no tool or description changed.
    - **Tests (`engine_mcp` `material_files`, 6):**
      - **Every missing kind, alike:** a missing shader, texture, both, and a texture named by two bindings are each reported on #3 and #4 with the exact structured problem, word for word alike in both hosts. Preflight and the real export refuse with unchanged words.
      - **Prefab file and instance binding:** reported on #12 alike.
      - **Nothing twice or without cause:** valid materials, with and without textures, stay clean and export accepts them. A missing material keeps `scene.asset_missing`, and a refused one keeps `scene.material_invalid`, with their files unjudged. A particle image that is also the material's texture is reported once, as the particle's.
      - **Restoring clears both hosts:** restoring the file clears both, and export then accepts.
      - **Held draft:** an unsaved draft that fixes the shader does not clear either host; persisting it clears both.
      - **Refuses nothing:** validating changes no file, and both hosts save.
      - **Failed on the old code:** the `a151130` probe above.
      - **Mutations, each failing tests:**
        - dropping the check fails 6;
        - no per-entity dedupe fails 2;
        - ignoring textures fails 3.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys` and `material` tests pass.
    - **Run:** `cargo fmt --check`; tests for `engine_script` (53), `engine_scene` (22, 30 with project-files, 40 with all features), `engine_mcp` (143), `engine_editor` (155), `engine_sprite` (23 scene, 31 destruction), `engine` area streaming (5) and destruction (6), and `engine_playtest` (4), all passing; clippy `-D warnings` on `engine_script` (native and wasm32), `engine_sprite` import-authoring and scene, `engine_scene`, `engine_editor` (native and wasm32), `engine_mcp` and the `engine` examples (the `engine_mcp` test target was rerun after a `type_complexity` fix in the new test); the workspace check; and the browser export gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, authored), each on WebGPU and WebGL2 with the backend asserted, plus native.
    - **Remains:**
      - **Still silent, as before:** a file over export's size cap (fixed in item 76, hub #2658), a destructible's structure file, and a sound's optional sidecar.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

76. **Studio's Problems list and MCP's `scene_validate` report a file larger than export reads for it (hub #2658, queue item 3).**
    - **Reproduced at `5a33f5c`** on the item 68 fixture, with sparse files one byte over the limit, which take no disk space.
      - **Silent in both hosts:** a sound (#2), a particle image (#4), a material definition (#3), the material's shader, its texture, and the kit prefab's sound (#12).
      - **Refused by export** in each case, with "`{file}` exceeds the `{limit}`-byte sprite import limit". The material's refusal is prefixed "Scene entity 3 material `{path}`: ".
      - **Clean and accepted:** files at exactly the limit.
    - **Per-file limits, from code:**
      - **`MAX_ASSET_FILE_BYTES` (64 MiB):**
        - export's `prepare` reads each sound and each particle, rig and terrain image with it (`files::read`), so preflight and export refuse them;
        - export's final copy reads every carried file with it (`read_capped`), so a material's shader or texture over it is refused by the real export only. Preflight (`plan`) just sums lengths, so it passes them. That is pre-existing and left as it is.
      - **`MAX_MATERIAL_BYTES` (64 KiB):** a material definition (`read_material`), in prepare.
      - **`MAX_SCRIPT_BYTES` (256 KiB):** a script. It is already reported, a separate path: MCP judges the file as export reads it and reports `scene.script_uncompilable` with the limit as its diagnostic (item 71's read). Studio judges the copy it holds, which has no limit, so it is clean there and Studio's Play runs it. That is the named held-copy difference, not widened here.
      - **How the limit is checked:** `files::read` reads at most limit + 1 bytes and refuses when it got more. For a regular file (the only kind `files::resolve` admits), that is the file's length being over the limit.
      - **Aggregates, not touched and still silent:** 768 MiB total export, 8 MiB scene JSON, 4,096 files, 512 MiB native player. A sound's sidecar (recipe limit) and destructible structure files are named, not taken.
      - **Other paths:** Studio's Play reads none of these files. Browser Studio has no project files, as before.
    - **Fix:**
      - **Export's limits:** `export::file_cap(kind)` gives export's own limit for a kind (`MAX_MATERIAL_BYTES` for a material definition, else `MAX_ASSET_FILE_BYTES`). `export::over_cap` resolves the file as export does and compares its metadata length, without reading it.
      - **Where it runs:** `project_checks::missing_files` reports a found file over its limit as `scene.asset_too_large`, with:
        - the entity;
        - `asset_ref`, the file;
        - `asset_kind`, its kind;
        - the `material` that names it, for a shader or texture;
        - a new `size` (`bytes`, `cap`). `ValidationProblem` gains `size: Option<ProblemSize>` (`u64`s), and MCP gives them as decimal strings, as revisions are.
      - **No double reporting:**
        - A missing file keeps its one `scene.asset_missing`.
        - An over-limit material is not also judged as a definition.
        - A file named both directly and through the entity's material is reported once, as the component's.
        - A file shared by several entities is reported on each.
      - **Reports only:** validation refuses, mutates and writes nothing. Preflight's and export's refusals and wording are unchanged.
      - **Budget:** `tools/list` is unchanged; no tool or description changed.
    - **Tests (`engine_mcp` `file_caps`, 6):**
      - **Every over-limit kind, alike:** sound, image, material, shader and texture are each reported with the exact structured problem, word for word alike in both hosts. Preflight refuses the sound, image and material with unchanged words and passes the shader and texture, as before, and the real export refuses all five.
      - **At exactly the limit:** clean, and preflight and export accept.
      - **Prefab file and instance:** reported on #12 alike.
      - **Nothing twice:** a file named both directly and through a material is reported once, a shared sound on each entity, and a missing one keeps `scene.asset_missing`.
      - **Shrinking clears both hosts,** and export then accepts.
      - **Refuses nothing:** validating changes no file, and both hosts save.
      - **Failed on the old code:** the `5a33f5c` probe above.
      - **Mutations, each failing tests:**
        - dropping the check fails 5;
        - `>=` for `>` fails 2;
        - one limit for every kind fails 1;
        - skipping a material's files fails 1.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys` and `material` tests pass.
    - **Run:** `cargo fmt --check`; tests for `engine_script` (53), `engine_scene` (22, 30 with project-files, 40 with all features), `engine_mcp` (149), `engine_editor` (155), `engine_sprite` (23 scene, 31 destruction), `engine` area streaming (5) and destruction (6), and `engine_playtest` (4), all passing; clippy `-D warnings` on `engine_script` (native and wasm32), `engine_sprite` import-authoring and scene, `engine_scene`, `engine_editor` (native and wasm32), `engine_mcp` and the `engine` examples; the workspace check; and the browser export gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, authored), each on WebGPU and WebGL2 with the backend asserted, plus native.
    - **Remains:**
      - **Preflight still passes** a material's shader or texture over 64 MiB that the real export refuses (pre-existing, unchanged).
      - **An over-limit script** is reported over MCP as uncompilable and is clean in Studio, which holds it (the held-copy difference).
      - **Still silent:** the aggregate export limits and sound sidecars. Destructible structure files are taken in item 77.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

77. **Studio's Problems list and MCP's `scene_validate` report a destructible's cooked structure file that its check refuses (hub #2660, queue item 3).**
    - **Reproduced at `772ea92`** on the item 68 fixture, with the signpost (#4) destructible from `structures/wall.structure.json` and no recipe.
      - **Silent in both hosts:** a missing file, one not named `*.structure.json`, one that does not parse, one whose data is invalid (a piece naming a material the file lacks), one that does not stand under its own weight, one over the 64 MiB `MAX_STRUCTURE_BYTES` (sparse), and the same through the guide kit's prefab file on #12.
      - **Refused by preflight and export** in each case (`check_destructible`), with "Scene entity N is destructible but would not stand in the game: `{code}` at `{path}` (expected ..., got ...). `{hint}`".
      - **Play starts** and logs "Destructible N does not stand in Play: ..." with the same finding. MCP's `destruction` tool reports the same finding.
      - **Clean and accepted:** the dollhouse structure, which stands in Play too.
    - **How a structure file is judged, from code:**
      - **Naming and reading:** `engine.destructible`'s `structure` names it. Studio's Play, MCP's `debug_session` and export all stand a destructible with `destruction::cooked`, which reads the file confined to the project (`confined_join`). Its length is checked against `MAX_STRUCTURE_BYTES` from metadata before it is read. It is then parsed, checked (`StructureDef::check`), validated for standing when the preset is structural, and built.
      - **The exported game:** it reads the carried copy through the same checks (`StructureFiles::Carried`, item 61).
      - **Nothing held:** no host holds a copy of a structure file; Studio's destruction panel re-reads it from disk. Browser Studio has no project files, as before.
      - **Item 76** does not list structure files, so an over-limit one was silent too, and is now one problem here.
    - **Fix:**
      - **Where it runs:** `project_checks::asset_problems` reports, for each entity whose resolved `engine.destructible` names a structure file and no recipe, the first error `destruction::cooked` gives, as `scene.structure_unusable`. With no recipe every error that check can give is about the file. Export refuses with the same first error.
      - **The problem carries:**
        - the entity;
        - `asset_ref`, the file;
        - `asset_kind` `structure`;
        - a new `finding` (`code`, `path`, `expected`, `got`, `hint`), the check's own. `ValidationProblem` gains `finding: Option<ProblemFinding>`.
      - **Kept between validations:** `ImportChecks` keeps each result until the file or its folder changes, keyed by the entity and its settings, as it keeps sprite imports. A 16,386-piece structure (6 MB) costs about 66-80 ms per Studio refresh unkept and about 50 µs kept (dev profile, optimized).
      - **No double reporting:** a structure file shared by several entities is reported on each, as each stands its own; nothing else reports structure files.
      - **Left to their own checks:** settings that do not read, an uncooked destructible, a recipe, and a recipe set together with a structure file (`destruction.source_conflict`). The last is refused by export and still silent in validation.
      - **Reports only:** validation refuses, mutates and writes nothing. Play's, preflight's, export's and destruction's refusals and wording are unchanged.
      - **Budget:** `tools/list` is unchanged; no tool or description changed.
    - **Tests (`engine_mcp` `structure_files`, 7):**
      - **Every refused file, alike:** missing, unparseable, invalid, does not stand, over the limit and misnamed. Each is reported with the exact structured problem, word for word alike in both hosts. Its `finding` is the `destruction` tool's own, export's refusal is built from the same finding, and Play still starts and logs it.
      - **A structure that stands is clean** in both hosts, accepted by preflight, `ok` in the `destruction` tool, and stands in Play. The fixture without destructibles is clean too.
      - **Prefab file and instance:** reported on #12 alike; an instance override naming a good file is clean.
      - **Shared:** reported once on each entity, and an uncooked destructible gets nothing from this check.
      - **Fixing or replacing the file clears both hosts.** So does pointing the destructible at another file, in Studio or over MCP; Undo brings the problem back.
      - **A kept check is redone** when the file is rewritten or removed, or the settings change (a cover is not checked for standing), in both hosts.
      - **Refuses nothing:** validating changes no file, and both hosts save.
      - **Failed on the old code:** the `772ea92` probe above.
      - **Mutations, each failing tests:**
        - dropping the check (the old code) fails 6;
        - judging recipe and uncooked destructibles too fails 1;
        - keeping a check whatever the files' stamps fails 1;
        - keying a kept check by entity only fails 1.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --check`; tests for `engine_script` (53), `engine_scene` (22, 30 with project-files, 40 with all features), `engine_mcp` (156), `engine_editor` (155), `engine_sprite` (23 scene, 31 destruction), `engine` area streaming (5) and destruction (6), and `engine_playtest` (4), all passing; clippy `-D warnings` on `engine_script` (native and wasm32), `engine_sprite` import-authoring, destruction and scene, `engine_scene`, `engine_editor` (native and wasm32), `engine_mcp` and the `engine` examples; the workspace check; and the browser export gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, authored), each on WebGPU and WebGL2 with the backend asserted, plus native.
    - **Remains:**
      - **Play-only:** a structure the check accepts whose structural pieces have no shape (`four_pillars`) is skipped by the 2D runtime, so Play logs that it does not stand. Export accepts it and validation is silent. That is a different code path (`Destruction2d::build`), named, not taken. Taken in item 94.
      - **Still silent:** an uncooked destructible, the aggregate export limits, and sound sidecars. A recipe set together with a structure file is taken in item 78.
      - **Unchanged:** preflight still passes a material's shader or texture over 64 MiB that the real export refuses. An over-limit script is still reported over MCP as uncompilable and clean in Studio, which holds it.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

78. **Studio's Problems list and MCP's `scene_validate` report a recipe set together with a structure file (hub #2662, queue item 3).**
    - **Reproduced at `d58f0d0`** on the item 77 fixture: #4 with a grid recipe and `structures/wall.structure.json`.
      - **Silent in both hosts** whatever the file is (good, missing, unparseable, invalid, over the limit, misnamed).
      - **Refused by preflight and export** with `destruction.source_conflict` at `.../engine.destructible/recipe` ("expected a recipe or a cooked structure file, not both, got recipe and `{file}`"). Play starts and logs the same finding; MCP's `destruction` tool reports it.
    - **From code:** `destruction::cooked` (`check_full`) judges the conflict from the settings, before it cooks the recipe or reads the file, so the conflict is the first error for every file.
      - **An invalid recipe with a file:** validation already reports the registry's own recipe problem. Studio's Play refuses with those words. Preflight and export give the conflict first.
      - **Neighbours:** a recipe alone and a structure alone (item 77) are clean and accepted. Instance overrides merge field by field, so a prefab with one source and an instance adding the other conflicts on the instance.
      - **Nothing held:** no host holds a copy of a structure file.
      - **Browser Studio:** it has no project checks. Its Play does not stand destructibles (that block is native only), and it has no export. Nothing there refuses the conflict, so the check is not added there; that would be a new surface.
    - **Fix:**
      - **Where it runs:** item 77's check now judges every destructible that names a structure file, with or without a recipe. `destruction::cooked`'s first error is then `destruction.source_conflict` when a recipe is set too. That is the refusing path's own judgement and order, and it does not read the file. The watched file's metadata is still stamped for the kept result.
      - **Code:** item 77's `scene.structure_unusable` with its `finding` (`code`, `path`, `expected`, `got`, `hint`), reused rather than adding a code. It honestly fits: the named file cannot be used, the finding says why, and its `path` points at the recipe.
      - **No double reporting:**
        - a conflicted entity gets one problem, the conflict, even when the file is bad too;
        - clearing the recipe then reports the file's own problem once (item 77);
        - an invalid recipe keeps its registry problem unchanged, a different problem in a different field, and gets the conflict besides, as export's first error;
        - a shared file is reported on each entity.
      - **Reports only:** Play's, preflight's, export's and destruction's refusals and wording are unchanged; validation writes nothing. `tools/list` is unchanged.
    - **Tests (`engine_mcp` `structure_files`, 5 more, 12 in all):**
      - **The conflict, alike, whatever the file:** good, missing, unparseable, invalid or over the limit; each is one exact structured problem, word for word alike in both hosts. The finding is the `destruction` tool's, export's refusal is built from it, and Play still starts and logs it.
      - **Clean:** a recipe alone and a structure alone, in both hosts, preflight and Play.
      - **An invalid recipe with a file:** the registry's problem and the conflict, alike; export's conflict and Play's refusal unchanged.
      - **Prefab file with both, prefab file plus instance recipe, prefab recipe plus instance file:** reported on #12 alike; a shared file is reported on each entity.
      - **Removing either source clears the conflict in both hosts.** Clearing the recipe leaves the bad file's `destruction.structure_invalid` once; Undo brings the conflict back; clearing the structure leaves a clean recipe that preflight accepts.
      - **Failed on the old code:** the `d58f0d0` probe above.
      - **Mutation:** restoring item 77's filter (structure and no recipe, the old code) fails 4.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, item 77's `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --check`; tests for `engine_script` (53), `engine_scene` (22, 30 with project-files, 40 with all features), `engine_mcp` (161), `engine_editor` (155), `engine_sprite` (23 scene, 31 destruction), `engine` area streaming (5) and destruction (6), and `engine_playtest` (4), all passing; clippy `-D warnings` on `engine_script` (native and wasm32), `engine_sprite` import-authoring, destruction and scene, `engine_scene`, `engine_editor` (native and wasm32), `engine_mcp` and the `engine` examples; the workspace check; and the browser export gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, authored), each on WebGPU and WebGL2 with the backend asserted, plus native.
    - **Remains:**
      - **Play-only:** a structure whose structural pieces have no shape (`four_pillars`), skipped by the 2D runtime (item 77).
      - **Still silent:** sound sidecars and the aggregate export limits. An uncooked destructible is taken in item 79.
      - **Browser Studio:** it does not report the conflict, and nothing there refuses it.
      - **Unchanged:** preflight passes a material's shader or texture over 64 MiB, and the over-limit script held-copy difference remains.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

79. **Studio's Problems list and MCP's `scene_validate` report an uncooked destructible (hub #2664, queue item 3).**
    - **Reproduced at `6b02e4f`:**
      - **Uncooked on #4:** the component's defaults, `{}`, and a cover with no source.
      - **Prefab and instance cases on #12:** a prefab with no source; an instance override clearing the prefab's recipe (`"recipe": null`); an instance override clearing its structure file (`"structure": ""`).
      - **Silent in both hosts** in each case.
      - **Refused by preflight and export** with `destruction.not_cooked` at `.../engine.destructible/recipe` ("expected a recipe, or a cooked *.structure.json, got none").
      - **Play starts** and logs it.
      - **The `destruction` tool** reports it as a warning with `ok: true`. Its `inspect` calls an uncooked destructible a warning, while `cooked` (Play, `debug_session`, export) refuses it as an error.
    - **From code:**
      - **What "uncooked" means:** `check_full` reaches it when the settings read, the recipe is `None`, and `structure` is empty.
      - **Neighbours, already caught:** settings that do not read (an unknown preset or field) are the registry's problem, and Play refuses with those words; export says the component "does not read".
      - **Neighbours, clean and accepted:** a recipe alone and a structure alone. Both sources are item 78.
      - **No `engine.transform`:** export refuses that first ("has nowhere to stand"); Play skips it without a log line; validation is silent. A distinct path, named and not taken.
      - **Nothing held**, and nothing reads a file.
      - **Browser Studio:** its Play does not stand destructibles, and it has no export. Nothing there refuses it, so the check is not added there.
    - **Fix:**
      - **Where it runs:** item 77's check now judges every destructible except a recipe alone. An uncooked one gets `destruction::cooked`'s own `destruction.not_cooked`, its only error. The kept result watches no file; it turns on the settings, which are its key.
      - **Code:** item 77's `scene.structure_unusable` and `finding`, reused. The destructible has no structure it can stand, and the finding says why. There is no file, so there is no `asset_ref` or `asset_kind`. The message reads "Entity #N's destructible has no structure, so it does not stand in Play and export refuses this map: ...".
      - **Severity:** error, as export and Play refuse it, though the `destruction` tool calls it a warning (unchanged).
      - **No double reporting:**
        - settings that do not read keep the registry's single problem;
        - a recipe alone, valid or not, is not judged here, so an invalid one keeps its registry problem only;
        - an uncooked destructible with no transform is reported as uncooked, while export still refuses the transform first (unchanged).
      - **Reports only:** Play's, preflight's, export's and destruction's refusals and wording are unchanged; validation writes nothing. `tools/list` is unchanged.
    - **Tests (`engine_mcp` `structure_files`, 4 more, 16 in all; item 77's shared test now gives #2 an invalid recipe alone, the registry's problem only, in place of an uncooked destructible):**
      - **Uncooked, alike:** the defaults, `{}` and a cover. Each is the exact structured problem, word for word alike in both hosts. The finding is the `destruction` tool's (a warning, `ok`), export's refusal is built from it, and Play still starts and logs it.
      - **Prefab and instance:** a prefab with no source, an instance clearing the recipe, and an instance clearing the file, on #12 alike.
      - **Giving it a source clears both hosts:** a recipe clears it, Undo brings it back, and a structure file that stands clears it.
      - **Settings that do not read** keep the registry's problem only, with export's and Play's refusals unchanged. An uncooked destructible with no transform is reported as uncooked, and export still refuses the transform first.
      - **Failed on the old code:** the `6b02e4f` probe above.
      - **Mutations, each failing tests:**
        - restoring item 78's filter (the old code) fails 4;
        - judging a recipe alone too fails 1.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --check`; tests for `engine_script` (53), `engine_scene` (22, 30 with project-files, 40 with all features), `engine_mcp` (165), `engine_editor` (155), `engine_sprite` (23 scene, 31 destruction), `engine` area streaming (5) and destruction (6), and `engine_playtest` (4), all passing; clippy `-D warnings` on `engine_script` (native and wasm32), `engine_sprite` import-authoring, destruction and scene, `engine_scene`, `engine_editor` (native and wasm32), `engine_mcp` and the `engine` examples; the workspace check; and the browser export gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, authored), each on WebGPU and WebGL2 with the backend asserted, plus native.
    - **Remains:**
      - **Play-only:** the `four_pillars` path (item 77).
      - **Still silent:** sound sidecars and the aggregate export limits. A destructible with no transform is taken in item 80.
      - **Browser Studio:** it does not report destructible problems, and nothing there refuses them.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, preflight passing a material's shader or texture over 64 MiB, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

80. **Studio's Problems list and MCP's `scene_validate` report a destructible with no transform (hub #2666, queue item 3).**
    - **Reproduced at `5e18ab1`:** a new #20 with only `engine.destructible` (a good recipe, or the dollhouse file), and the guide kit's prefab destructible on an instance (#12) whose own transform is removed (the prefab file has none).
      - **Silent in both hosts.**
      - **Refused by preflight and export:** "Scene entity N is destructible but has no engine.transform, so it has nowhere to stand. Give it a position."
      - **Play** starts, does not stand it (no side view is built) and logs nothing; item 79's reading holds. The `destruction` tool says `ok`.
    - **From code:**
      - **The check:** export's `check_destructible` checks the resolved components for `engine.transform` before it reads the settings or cooks anything, so this is export's first error for every destructible without one. The 2D runtime (`Destruction2d::build`) skips an entity with no `Transform` without a word. No other component's export check needs a transform.
      - **Neighbours:**
        - *No transform plus uncooked, conflicting or bad file (items 77-79):* export still gives the transform first.
        - *Settings that do not read:* the registry's problem; export gives the transform first; Play refuses with the registry's words.
        - *A transform there but invalid (`{"xy": "bad"}`, or an instance override setting it to `null`):* the registry reports it and Play refuses it, while export accepts it. That is a separate difference, named, not taken.
        - *Instance overrides* merge field by field and cannot remove a component, so only a prefab without a transform on an instance without one has none.
        - *Nothing held.*
        - *Browser Studio:* nothing there stands destructibles or exports, as in items 78-79.
    - **Fix:**
      - **Shared judgement:** export's check is now one function, `export::destructible_has_place` (`DESTRUCTIBLE_PLACE` = `engine.transform`), which export and validation both call. Export's wording is unchanged.
      - **New code `scene.destructible_no_transform`:** it carries the entity, with no `finding`. Export's check has no code of its own, and per-issue export codes are parked (#2585), so filling item 77's `finding` would mean inventing a code for it. A plain problem code is the honest shape.
      - **One problem per destructible, mirroring export's first error:** with no transform, the structure check is not run, so an uncooked, conflicting or bad-file destructible without a transform gets this problem alone.
        - *Decided:* item 79's uncooked-with-no-transform case changes from `scene.structure_unusable` (`not_cooked`) to this. Giving it a transform then shows item 79's problem.
        - *Kept:* settings that do not read keep the registry's problem and get this one too, as export refuses the transform first. A transform that is invalid stays the registry's alone.
      - **Reports only:** Play's, preflight's, export's and destruction's refusals and wording are unchanged; validation writes nothing. `tools/list` is unchanged.
    - **Tests (`engine_mcp` `structure_files`, 4 more, 20 in all; item 79's last test keeps only its settings-that-do-not-read half, since its no-transform half is decided here):**
      - **Nowhere to stand, alike, whatever the structure:** a good recipe, a good file, uncooked, both, and a missing file. Each is the one exact problem in both hosts, export's refusal is unchanged, and Play does not stand it and says nothing.
      - **Placed and invalid transforms:** a placed recipe is clean, accepted, and stands in Play. An invalid transform is the registry's problem only. Settings that do not read get the registry's problem and this one.
      - **Prefab:** the kit's destructible is clean and stands on an instance with a transform, and is reported alike without one.
      - **Giving it a transform clears it in both hosts and shows the next problem** (uncooked, item 79). Undo takes the place away again. Placed and given a recipe, it is clean.
      - **Failed on the old code:** the `5e18ab1` probe above.
      - **Mutation:** dropping the transform check fails 4.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (169), `engine_editor` (155), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green.
    - **Remains:**
      - **Play-only:** the `four_pillars` path (item 77).
      - **Export accepts** a transform that is present but invalid, or `null`, which the registry reports and Play refuses (named, not taken).
      - **Still silent:** the aggregate export limits. Sound sidecars are taken in item 81.
      - **Browser Studio:** it does not report destructible problems, and nothing there refuses them.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, preflight passing a material's shader or texture over 64 MiB, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

81. **Studio's Problems list and MCP's `scene_validate` report a sound sidecar export refuses (hub #2668, queue item 3).**
    - **Reproduced at `ca3f2b0`:** item 76's fixture, whose Rowan (#2) plays `audio/bell.ogg`, with a sidecar `audio/bell.ogg.meta.json` that is over 1 MiB, a folder, a symlink (to a file in the project, or dangling), or unreadable (mode 000).
      - **Silent in both hosts.**
      - **Refused by preflight and the real export alike, each in its own words:**
        - "audio/bell.ogg.meta.json exceeds the 1048576-byte sprite import limit"
        - "missing or invalid sprite file: …"
        - "sprite project paths may not contain symlinks: …"
        - "…: Permission denied (os error 13)"
      - **Play** starts every time; it logs only the project scan's `project.scan.symlink_skipped` for a symlink.
    - **From code:**
      - **What the sidecar is:** `engine_assets::AudioLoopMeta`, the optional loop points and gain at `<sound>.meta.json`.
      - **What "optional" means:** export reads it through `files::json`, which treats a missing file as none. The project-confined resolve refuses a symlink anywhere in the path and anything that is not a file. The read is bounded by `MAX_RECIPE_BYTES` (1 MiB), and an I/O error is a refusal. Export never parses the fields; it copies the file.
      - **The game and Play:** the game's `AssetServer::load_audio` drops fields it cannot read (`.ok()`), and Studio's Play does not read sidecars at all. So a missing, malformed, non-UTF-8 or exactly-1-MiB sidecar is accepted everywhere and stays clean.
      - **Order:** export reads the sound (`files::read`, 64 MiB) before its sidecar, so a missing or oversized sound is the one problem (items 70 and 76).
      - **Only the audio emitter names sounds.**
      - **The loop tab** (Studio's media editor) refuses to open a sidecar that does not parse. It reads with an unbounded `read_to_string`, which is named, not changed: no draft or audio refusal changes. MCP has no sidecar tooling.
      - **The sprite `.import.json` sidecar** goes through the same `files::json`, but `SpriteDocument::open` refuses it first, and validation's sprite check already reports that ("cannot draw", a warning). It is not the same bug; named, not taken.
      - **Held copies:** a held loop draft is not on disk; validation judges disk, as before.
      - **Browser Studio** has no project files or export.
    - **Fix:**
      - **Shared judgement:** export's sidecar read is now `export::read_sound_sidecar`. Validation asks `export::sound_sidecar_refusal`, which runs the same read in the canonical project and returns export's own words. Export's wording is unchanged.
      - **New code `scene.sound_sidecar_unusable`:** `asset_ref` is the sidecar path and `asset_kind` is the new `sound_sidecar` (`export::SOUND_SIDECAR`); the entity is structured; there is no `finding` or `size`, and the message quotes export's reason.
        - *Why no `finding`:* export's refusal is a bare string without a code, and per-issue export codes are parked (#2585), as in item 80.
        - *Why not `scene.asset_too_large`:* three of the four refusals are not about size.
      - **Judged only after the sound:** the sidecar is checked only when validation already finds the sound a file within its limit.
      - **Bounded:** at most 1 MiB + 1 byte per sound, the same bounded read export makes, with no cache. Sidecars are small, and a missing one is a single failed `stat`.
      - **Reports only:** nothing is written, and saving is unchanged. Play's, preflight's, export's and the loop tab's refusals and wording are unchanged. `tools/list` is unchanged.
    - **Tests (`engine_mcp` `sound_sidecars`, 6, new):**
      - **Every refused sidecar alike:** the five above. Each is the one exact problem in both hosts. Preflight and the real export refuse in their own words, unchanged, and Play starts.
      - **Missing or accepted sidecars are clean:** none, good, malformed, not UTF-8, and exactly 1 MiB. Export accepts each.
      - **Prefab, instance and override alike:** the kit prefab's sound, the instance's own, and an instance overriding the prefab's sound with one whose sidecar is refused, all reported on #12.
      - **The sound keeps its own problem:** missing gives `asset_missing` and oversized gives `asset_too_large`, alone. A sound shared by #2 and #4 is reported on each, once.
      - **Fixing it:** removing the sidecar, or replacing it with a good one, clears both hosts, and export accepts.
      - **Refuses nothing else:** validating twice gives the same result, writes nothing and leaves the sidecar as it was; both hosts still save.
      - **Failed on the old code:** the `ca3f2b0` probe above.
      - **Mutation:** dropping the sidecar check fails 5.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps` (its helpers now shared), `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (175), `engine_editor` (155), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green.
    - **Remains:**
      - **Play-only:** the `four_pillars` path (item 77).
      - **Export accepts** a transform that is present but invalid, or `null` (item 80).
      - **Still silent:** the aggregate export limits (judged in item 82 as not judgeable in validation). An unreadable sound itself is taken in item 82.
      - **The loop tab** reads a sidecar without a bound.
      - **Browser Studio:** it does not report destructible problems.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, preflight passing a material's shader or texture over 64 MiB, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

82. **The aggregate export limits stay with export; Studio's Problems list and MCP's `scene_validate` report a file export cannot open (hub #2670, queue item 3).**
    - **Aggregate limits: reproduced at `ef9d162`, not taken.**
      - **What export enforces:**
        - *`prepare`, source files:* `source_paths.len() > 4096` → "export exceeds 4096 source files". It is checked after every per-entity check.
        - *`prepare`, scene size:* the `scene.json` payload (the flattened scene, a manifest of the source paths, and every script's source) against `MAX_SCENE_JSON_BYTES` → "exported scene exceeds the player's 8 MiB scene limit".
        - *`preflight_export`, total size:* the payload, every source file, the starter atlas and the target's player (the web shell, or the native binary up to 512 MiB) against `MAX_EXPORT_BYTES` → "export exceeds 768 MiB". The real export applies the same cap as its write budget.
        - The `u32` count overflows cannot be reached.
      - **Reproduced with sparse fixtures:**
        - 4092 or more 16-byte images on new entities; item 76's fixture carries 5 source files plus the starter atlas, so 4091 extra still pass.
        - An 8 MiB display name.
        - Twelve 64 MiB images, each exactly at its own limit.
        - Preflight refuses each case; validation is silent in both hosts.
      - **Why not taken:**
        - *The file count and the scene size* count what `prepare` collects only while it reads and hashes every file in full, cooks every sprite (`preview().sources`) and compiles every script. Running it on every validate is unbounded (up to 4096 × 64 MiB; the 768 MiB fixture alone took seconds). Counting in validation's own walk would be a second counting rule, and sharing one collector means restructuring `prepare`'s error order.
        - *The total* also depends on the export target's player, which validation, having no target, cannot know.
        - Evidence posted to Peter (hub #2671).
    - **Fallback taken: a file export cannot open, reproduced at `ef9d162`.**
      - **Fixture:** item 76's, with one file set to mode 000: Rowan's sound (#2), the signpost's particle image (#4), the spawn's material (#3), or the material's shader or noise texture.
      - **Silent in both hosts.**
      - **Export refuses** every one as "`<file>`: Permission denied (os error 13)"; for the material it is "Scene entity 3 material …: …".
      - **Preflight** refuses the same for the component's own files, but not for a material's shader or texture, which only the real export's copy reads (as in item 76).
      - **Play** starts.
      - **Wrong single problem today:** an unreadable sound that is also over its limit got `scene.asset_too_large`, and one with a refused sidecar got item 81's problem, while export refuses the open first.
    - **From code:**
      - `files::read` opens a file before it reads or measures it, and every component file is read that way: sounds, particle, rig and terrain images, materials (`read_material`), and the export's final copy of a material's files.
      - Validation's `missing_files` judged these by `asset_is_file` and metadata (`over_cap`), so an unopenable file passed.
      - **Same bug, so taken alongside the sound:** images, materials, and a material's shader and textures go through the same loop and the same open. Structures (item 77's own read) and scripts (their own checks) are separate paths, not taken.
    - **Fix:**
      - **Shared judgement:** `files::open` is now the open `files::read` makes, and export's wording is unchanged. Validation asks `export::unreadable`, which opens the file in the canonical project and returns export's words.
      - **New code `scene.asset_unreadable`:** it reuses item 76's shape (entity, `asset_ref`, `asset_kind`, and `material` when a material names the file), without `size`. The message quotes export's reason.
      - **One problem, in export's order:** the open is judged before the size and before the sound's sidecar, so an unreadable file has this one problem; made readable, it shows the next one. A missing file keeps `scene.asset_missing`.
      - **Bounded:** one `open` per named file, and nothing is read. Nothing is written, saving is unchanged, no Play, preflight or export refusal or wording changed, and `tools/list` is unchanged.
    - **Tests (`engine_mcp` `unreadable_files`, 4, new):**
      - **Every kind alike:** sound, image, material, shader and texture. Each is the one exact problem in both hosts. Preflight's and the real export's refusals are unchanged (preflight passes the shader and texture), and Play starts.
      - **The open comes first:** unreadable and over its limit gives this alone, and readable again gives `asset_too_large`. Unreadable with a refused sidecar gives this alone. Missing stays `asset_missing`.
      - **Prefab, instance and shared:** a sound in the prefab file or on the instance is reported alike on #12, and one shared by #2 and #5 is reported on each.
      - **Making it readable clears both hosts:** export then accepts. Validating twice gives the same result and writes nothing, and both hosts save.
      - **Failed on the old code:** the `ef9d162` probe above.
      - **Mutations:** dropping the component-file check fails 4, and dropping the material-file check fails 1.
      - The existing `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `structure_files`, `sound_sidecars`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (179), `engine_editor` (155), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green.
    - **Remains:**
      - **The aggregate export limits** (above). Judging them needs export's collection made cheap and shared, plus a decision on which target's player validation assumes.
      - **The loop tab** reads a sidecar without a bound (taken in item 83).
      - **Play-only:** the `four_pillars` path (item 77).
      - **Export accepts** a transform that is present but invalid, or `null` (item 80).
      - **Browser Studio:** it does not report destructible problems.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, preflight passing a material's shader or texture that is over 64 MiB or unreadable, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

83. **Studio's loop tab reads a sound's metadata as export does, bounded (hub #2673, queue item 3).**
    - **Reproduced at `f200ab7`:** `LoopPanel::load` (the media editor's sound tab), with a two-frame track and each kind of `<track>.meta.json`.
      - **How it read the metadata:** `loop_draft::read_optional`, a bare `read_to_string`. `LoopDraft::save` re-read it the same way to check it had not changed on disk.
      - **What it did:**
        - *Missing, good, or exactly 1 MiB:* loaded.
        - *Malformed:* "key must be a string at line 1 column 3".
        - *Not UTF-8:* "stream did not contain valid UTF-8".
        - *Unreadable:* "Permission denied (os error 13)".
        - *A folder:* "Is a directory (os error 21)".
        - *A symlink:* followed, and loaded.
        - *Over the limit (sparse, 1 MiB + 1):* read in full, and refused only at the JSON parse ("expected value at line 1 column 1"). A larger file would be read in full too: no bound.
    - **From code:**
      - **Export's own read** is `files::json` through `read_sound_sidecar`. It is confined to the project, refuses symlinks and non-files, and is bounded by `engine_sprite_import::MAX_RECIPE_BYTES` (1 MiB) with "… exceeds the 1048576-byte sprite import limit". An I/O error is a refusal. It does not parse the fields.
      - **The same files elsewhere** (items 81-82):
        - *Validation and preflight/export:* refuse the over-limit, folder, symlink and unreadable cases in those words.
        - *Play:* does not read sidecars.
      - **MCP has no loop surface:** no tool reads or writes loop points or sidecars, so there is no parity path to fix. Loop-point editing is a Studio-only feature from before this slice, named below and not invented here.
    - **Fix:**
      - **Bounded shared read:** the loop tab now reads the metadata with `export::sound_sidecar_bytes`, the same `read_sound_sidecar` export uses, made public with the project canonicalized, so the tab and export cannot disagree about the limit or what is usable.
        - `loop_draft::read_sidecar` replaces `read_optional` for opening the tab and for `save`'s on-disk check.
        - `LoopPanel::load` and `LoopDraft` take the project and the track's path in it; the rename's `relocate` passes the same.
      - **Decided:**
        - *Over the limit, a folder, a symlink, unreadable:* refused with export's words in the tab's error, reading at most 1 MiB + 1 byte. A symlinked sidecar, followed before, is now refused, as export refuses it.
        - *Malformed and not UTF-8:* still refused with their old words; export accepts them because it does not read the fields.
        - *Missing, good and at the limit:* load as before.
      - **Unchanged:** the draft, its autosave and recovery, the save's write, and every validation, Play, preflight and export refusal and wording. `tools/list` is unchanged.
    - **Tests (`engine_editor` `media_editor`, 2 new, 5 in all; the 3 existing ones now open tracks by project and path):**
      - **`the_loop_tab_reads_metadata_as_export_does`:**
        - Missing, good and at-limit metadata load with the right gain.
        - Malformed and not UTF-8 are refused as before.
        - Over-limit (sparse), folder, symlink and unreadable metadata are refused with exactly export's `sound_sidecar_refusal` for the same project.
      - **`saving_and_reopening_read_metadata_as_export_does`:**
        - Metadata grown over the limit after the tab opened makes Save refuse with export's limit; nothing is written, and the unsaved loop points stay.
        - Restoring the file lets the save go through.
        - Over-limit metadata keeps the tab from opening; removing it opens the tab clean.
      - **Unchanged behaviour:** item 81's `sound_sidecars` tests show validation, preflight, export and Play unchanged for the same files.
      - **Failed on the old code:** the `f200ab7` probe above.
      - **Mutation:** restoring the unbounded `read_to_string` fails 2.
      - The existing `sound_sidecars`, `unreadable_files`, `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (179), `engine_editor` (157), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green.
    - **Remains:**
      - **Loop points have no MCP surface:** editing them is Studio-only, against the MCP parity rule, from before this slice. Taken in item 90.
      - **Still unbounded:** the shared crash-recovery read (`draft_recovery::read`, used by every draft) has no bound; named, not changed, because recovery semantics stay as they are. The loop tab's track read is taken in item 89.
      - **The aggregate export limits** (item 82).
      - **Play-only:** the `four_pillars` path.
      - **Export accepts** a transform that is present but invalid, or `null`.
      - **Browser Studio:** it does not report destructible problems.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, and the over-limit script held-copy difference. Preflight passing a material's shader or texture over 64 MiB or unreadable is taken in item 84.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

84. **Preflight judges a material's shader and textures as the export's copy reads them (hub #2675, queue item 3).**
    - **Reproduced at `6c9fb21`:** item 76's fixture, whose spawn (#3) binds the water material naming `water.wgsl` and the texture `art/noise.png`, with each file set up in turn.
      - **Over 64 MiB (sparse) or unreadable (mode 000):**
        - *Preflight* (MCP `scene_export` with `dry_run`, and Studio's Export window, which run the same `preflight_export`) passed.
        - *The real export* refused, with "`<file>` exceeds the 67108864-byte sprite import limit" or "`<file>`: Permission denied (os error 13)".
        - *Validation* already reported both, as `scene.asset_too_large` (item 76) and `scene.asset_unreadable` (item 82).
      - **Missing, a symlink, or a folder:** preflight and export refused alike ("missing or invalid sprite file: …", "sprite project paths may not contain symlinks: …"), and validation gave `scene.material_file_missing`.
      - **Good, and exactly at the limit:** passed.
      - **Play** starts in every case.
    - **From code:**
      - **Export's limit:** the export's copy reads every source through `files::read` at `MAX_ASSET_FILE_BYTES` (64 MiB). That opens the file, then reads up to the limit plus one byte.
      - **Why only these files slipped through:** `prepare` has already read every other source with its own limit, but it only names a material's shader and textures, so the copy is their first read.
      - **What preflight did:** it summed each source's length (`file_len` of `files::resolve`), which refuses missing, symlinked and not-a-file sources but neither opens nor limits them.
    - **Fix:**
      - **Shared judgement:** `files::measure` is `files::read` without the read. It opens the file the same way, measures its length from the open file, and refuses over the limit with `read`'s own words (the wording is now one helper both use).
      - **Preflight's change:** it now measures every source with it, at the copy's `MAX_ASSET_FILE_BYTES`. Preflight refuses what the copy refuses, in the copy's words, and reads nothing.
      - **The one behaviour change:** a material's shader or texture that is over the limit or unreadable is now refused by preflight, as by the real export. Every other source has already been read in `prepare` by the time preflight measures it.
      - **Unchanged:** the real export's, validation's and Play's refusals and wording. `tools/list` is unchanged.
    - **Tests (`engine_mcp` `preflight_files`, 3, new):**
      - **Refused in both hosts:** an over-limit and an unreadable shader and texture are refused by MCP's dry run and by Studio's `preflight_export` alike, in the real export's words. The real export refuses unchanged, validation reports as before and alike, and Play starts.
      - **What still passes, and what is refused as before:** good and at-limit (sparse) files pass, and preflight's estimate counts the at-limit file at its length. Missing, symlinked and folder files are refused by preflight and export alike, as before.
      - **Fixing the file:** shrinking the texture, then making the shader readable, shows each refusal in turn, then lets preflight pass in both hosts and the export go through.
      - **Updated for the change:** the existing `file_caps` and `unreadable_files` tests had pinned preflight passing these files. They now expect its refusal.
      - **Failed on the old code:** the `6c9fb21` probe above.
      - **Mutation:** restoring preflight's metadata-only sum fails 2 of the new tests, plus the two updated tests.
      - The existing `sound_sidecars`, `unreadable_files`, `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (182), `engine_editor` (157), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green.
    - **Remains:**
      - **Loop points have no MCP surface.**
      - **Still unbounded:** the loop tab's track read and the shared crash-recovery read (item 83).
      - **The aggregate export limits** (item 82).
      - **Play-only:** the `four_pillars` path.
      - **Export accepting** a transform that is present but invalid, or `null`, is taken in item 85.
      - **Browser Studio:** it does not report destructible problems.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

85. **Export refuses a transform the registry refuses (hub #2678, queue item 3).**
    - **Reproduced at `ccb4472`:** Meadowbrook with prefabs. Rowan (#2) carries the transform under test, and the guide kit's instance (#12) carries it as an instance override.
      - **Present but invalid:** `{"xy": "bad"}`, `null`, a string, an array, a one-number `xy`, a three-number `scale_xy`, a string `z`, a `null` `rotation_deg`, an unknown field, and on #12 a `null` or `{"xy": "bad"}` override.
        - *Validation* reports each in the registry's words (for example "Invalid value for `engine.transform.xy`: expected [x, y] float array"), alike in both hosts.
        - *Studio's Play* refuses each in the same words.
        - *Preflight and the real export* (MCP, and Studio's Export window) accepted every one. The game's `scene.json` carried the bad value through, merged over the defaults (for example `"xy": "bad"` beside the default `z`, rotation and scale, or `null` itself). Nothing was dropped or defaulted.
        - *The exported player* (`authored_scene`) runs the same `instantiate` as Play, which validates each component. That game would print "Could not instantiate authored scene" and show nothing.
      - **Good, empty `{}` (every field defaults), and absent:** clean, and exported with the resolved transform. An entity with none exports one at the origin, as before.
      - **Out of range:** a far-off finite position (`[1e308, 1e308]`) is validation's map-bounds warning alone; the registry defines no range for `xy`. Play starts, and export accepts it.
      - **The scene file** was unchanged in every case.
    - **From code:**
      - **The registry's judgement:** `ComponentDescriptor::validate_object`, which needs an object, refuses unknown fields, and checks each field's kind (`Vec2` needs exactly two finite numbers, `Float` a finite number).
      - **Its callers:** validation (`BuiltInSceneValidator`) and `SceneDocument::instantiate` (Play and the exported player) both run it on each resolved component.
      - **Export's gap:** export's `prepare` resolves components but never ran it, so the transform's only judge before the game was the game.
    - **Fix:**
      - **Shared judgement:** `prepare` now runs the registry's `validate_object` on each entity's resolved `engine.transform` (`DESTRUCTIBLE_PLACE`), the same call validation and Play make. There is no second definition of a valid transform.
      - **Wording:** export refuses with "Scene entity {id} has an engine.transform the game cannot place: {registry's words}", shaped like its tween-clip refusal.
      - **Nothing written:** this is part of `prepare`, so preflight refuses exactly what the real export refuses, and the real export refuses before it creates `exports/` or stages anything. The map is not rewritten.
      - **The one behaviour change:** export and preflight now refuse a present transform the registry refuses, including a `null` one.
      - **Unchanged:** validation's, Play's and the destruction tool's refusals and wording, and `tools/list`.
    - **Tests (`engine_mcp` `export_transforms`, 3, new):**
      - **Refused alike:** each invalid and `null` case above is refused by MCP's preflight and real export, and by Studio's `preflight_export` and `export_scene`, in the same words.
        - Validation reports it as before, alike in both hosts.
        - Play refuses it as before.
        - No `exports/` directory is left, and the map's bytes are unchanged.
      - **Exported as before:** good, empty and absent transforms export in both hosts, and the game carries the resolved transform. The far-off position keeps its warning alone, and Play starts.
      - **Recovery:** setting `xy` over MCP (`transaction_apply`) lets preflight pass and the export go through with the new position. `undo` brings the refusal back.
      - **Extended:** `structure_files`' placed-and-invalid destructible test now pins export's refusal of the invalid transform.
      - **Failed on the old code:** the `ccb4472` probe above.
      - **Mutation:** skipping the check fails 3 tests: 2 of the new ones and the extended one.
      - The existing `preflight_files`, `sound_sidecars`, `unreadable_files`, `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (185), `engine_editor` (157), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green.
    - **Remains:**
      - **Other components:** export accepting any other registered component the registry refuses is taken in item 86.
      - **Loop points have no MCP surface.**
      - **Still unbounded:** the loop tab's track read and the shared crash-recovery read (item 83).
      - **The aggregate export limits** (item 82).
      - **Play-only:** the `four_pillars` path.
      - **Browser Studio:** it does not report destructible problems.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

86. **Export refuses any component the registry refuses (hub #2680, queue item 3).**
    - **Reproduced at `740109b`:** Meadowbrook with prefabs. Each case was set on Rowan (#2), in the guide kit's prefab file (resolved by its instance, #12), or as #12's override.
      - **Cases:**
        - *engine.visibility:* `{"visible": "x"}`, `null`, `{"wat": 1}`.
        - *Wrong types:* `engine.name` `{"value": 5}`, `sample.npc` `{"display_name": 5}`, `engine.render_layer` `{"layer": "x"}`, `engine.point_light2d` `{"radius": "x"}`.
        - *Null:* `engine.ysort`.
        - *Unknown fields:* `sample.npc.x_mood`, and a `wat` on `patina.behavior`, `engine.tweens`, `engine.collider2d` and `engine.audio_emitter_2d`.
        - *Prefab and override:* a numeric name and `{"visible": "x"}` in the kit, and a `null` visibility and a numeric name as #12's override.
      - **Validation** reports each in the registry's words, uncoded, alike in both hosts. **Studio's Play** refuses each in the same words.
      - **Preflight and the real export accepted every one,** and the game's `scene.json` carried the bad value through, merged over the defaults. The exported player's `instantiate` refuses it, so that game would not load.
      - **Already refused by export, in its own words:** a `params` that is not an object ("Entity 2: …", item 73), tween clips that do not read ("… has tween clips the game cannot play: …"), and an invalid transform (item 85).
      - **Good and empty** (`{}`: every field defaults) components were clean and exported resolved, and absent ones as before.
    - **From code:**
      - **The judgement:** Play and the exported player (`SceneDocument::instantiate`) and validation (`BuiltInSceneValidator`) all run the registry's `validate_object` on every resolved component. It needs an object, refuses unknown fields, and checks each field's kind.
      - **Export's gap:** export resolves components and carries those on its list, refusing the rest as needing a game-specific entry point. It judged only some fields of its own (`component_files`, tween clips, the transform, sprite sources, destructibles).
      - **Unknown fields:** Play and the player refuse them today through this same call. So export refusing them follows Play on the same resolved fixture and decides nothing about the general `UnknownField` question. If validation is relaxed, export follows it.
      - **Not touched:** prefab-save validation and validation's (uncoded) unknown-field problems.
    - **Fix:**
      - **Shared judgement:** `prepare` now ends with one pass over every exported entity's resolved components, running the registry's `validate_object` on each registered one. There is no second definition of a valid component.
      - **Wording:** "Scene entity {id} component {name}: {registry's words}", the shape of export's material and script refusals.
      - **Order:** the pass runs last, so every refusal export makes of its own, including the aggregate limits, still comes first in its own words.
      - **Nothing written:** this is part of `prepare`, so preflight refuses exactly what the real export refuses, and the real export refuses before it creates `exports/` or stages anything. Neither the map nor the prefabs are rewritten.
      - **The one behaviour change:** export and preflight now refuse a resolved registered component the registry refuses, including `null` ones and unknown fields Play already refuses.
      - **Unchanged:** validation's, Play's, the destruction tool's and export's existing refusals and wording, and `tools/list`.
      - **Unregistered components** were already refused by export's list. An unregistered one on the list (none in Studio's registry) is still not judged here.
    - **Tests (`engine_mcp` `export_components`, 4, new):**
      - **Refused alike:** each case above is refused by MCP's preflight and real export, and by Studio's `preflight_export` and `export_scene`, in the same words.
        - Validation reports it as before, alike in both hosts.
        - Play refuses it as before.
        - No `exports/` is left, and the map's and prefab's bytes are unchanged.
      - **Export's own refusals first:** a bad `params`, bad tween clips, and an invalid transform keep their own words beside another entity's bad visibility.
      - **Exported as before:** good, empty and absent visibility export in both hosts with the resolved component, and Play starts.
      - **Recovery:** setting `visible` over MCP lets preflight pass and the export go through. `undo` brings the refusal back.
      - **Failed on the old code:** the `740109b` probe above.
      - **Mutation:** skipping the pass fails 2 tests.
      - The existing `export_transforms`, `preflight_files`, `sound_sidecars`, `unreadable_files`, `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (189), `engine_editor` (157), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), whose exports now pass the new check, 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green.
    - **Remains:**
      - **Not judged by export:** what Play refuses past the registry is taken in item 87.
      - **Loop points have no MCP surface.**
      - **Still unbounded:** the loop tab's track read and the shared crash-recovery read (item 83).
      - **The aggregate export limits** (item 82).
      - **Play-only:** the `four_pillars` path.
      - **Browser Studio:** it does not report destructible problems.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

87. **Export refuses a component that validates but does not apply (hub #2682, queue item 3).**
    - **From code:** every `apply_to_entity` export carries was read and checked against its fields' kinds, with a probe of `validate_object` then apply on a scratch world.
      - **Already covered by the registry's fields:** these re-check what the fields already bound.
        - *Sorting and masks:* ranges, channels and modes.
        - *Material and tile-filter paths.*
        - *Sprite source keys and paths.*
        - *The animator's initial state.*
        - *Tween clips.*
        - *The behavior's `asset` and `params`.*
        - *Destructible presets.*
        - *The sample components.*
        - *Point-light ranges.*
        - Lights with a radius of `1e39` apply. `engine.tile_source` is not registered in Studio.
      - **Apply judges more, but export already refuses in its own words:** `engine.audio_emitter_2d` (for example `far_px` not above `near_px`), `engine.particle_emitter_2d` (for example `lifetime_max_ticks` below `lifetime_min_ticks`), `engine.rig_2d` and `engine.spline_terrain_2d`. Export's `component_files` runs the same `cfg.validate()` as apply, in its own words ("far_px must be finite and strictly greater than near_px").
      - **Apply judges more, and export did not:** `engine.collider2d`. Its fields are two free `Vec2`s, but apply needs `Aabb2d::new(offset, offset + size)`: a positive width and height within the world coordinate range.
      - **Applying is side-effect free:** each apply deserializes the value and inserts it into the given world. None reads files or touches anything else.
    - **Reproduced at `2e27179`:** a collider of size `[0, 16]`, `[-4, 16]`, or offset `[1e39, 0]` on Rowan (#2); `[0, 16]` in the guide kit's prefab file; and `[16, 0]` as #12's override.
      - **Validation** reports nothing, alike in both hosts.
      - **Studio's Play** refuses with "Invalid value for `engine.collider2d.<apply>`: Expected a positive width and height within the world coordinate range".
      - **Preflight and the real export accepted each** and carried it into the game. The exported player's `instantiate` refuses it, so that game would not load.
      - **Good, empty and absent colliders** were clean and exported as before.
      - **Bad audio and particle settings:** refused by export as above. Validation reports nothing for them either (pre-existing, named).
    - **Fix:**
      - **Shared judgement:** `ComponentDescriptor::attach` is `instantiate`'s own step, factored out unchanged: `validate_object`, then `apply_to_entity`, an apply failure being `ValidationFailed` on `<apply>`. `instantiate` (Play and the exported player) now calls it.
      - **Export's change:** item 86's final pass now calls it on a scratch world that it drops, instead of `validate_object` alone.
      - **Wording:** "Scene entity {id} component {name}: {Play's words}". The registry's refusals keep item 86's exact words.
      - **Nothing written or mutated:** the scene, files, Studio's world and any live world are untouched. Preflight refuses what the real export refuses, and the real export refuses before `exports/` exists.
      - **The one behaviour change:** export and preflight now refuse a component Play refuses at apply time; of what export carries, only a collider is not already refused.
      - **Unchanged:** Play's and validation's refusals and wording (`instantiate`'s mapping is the same code), export's own refusals and their order, and `tools/list`.
    - **Tests (`engine_mcp` `export_apply`, 4, new):**
      - **Refused alike:** each collider case above is refused by MCP's preflight and real export, and by Studio's `preflight_export` and `export_scene`, in the same words.
        - Validation stays silent, alike in both hosts.
        - Play refuses as before.
        - No `exports/` is left, and the map's and prefab's bytes are unchanged.
      - **Export's own words first:** bad audio and particle settings keep export's own words beside another entity's collider.
      - **Exported as before:** good, empty and absent colliders export in both hosts with the resolved collider, and Play starts.
      - **Recovery:** setting `size` over MCP lets preflight pass and the export go through. `undo` brings the refusal back.
      - **Failed on the old code:** the `2e27179` probe above.
      - **Mutation:** making the pass validate only fails 2 tests.
      - The existing `export_components`, `export_transforms`, `preflight_files`, `sound_sidecars`, `unreadable_files`, `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (193), `engine_editor` (157), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green.
    - **Remains:**
      - **Validation not reporting** a component that validates but does not apply is taken in item 88.
      - **Loop points have no MCP surface.**
      - **Still unbounded:** the loop tab's track read and the shared crash-recovery read (item 83).
      - **The aggregate export limits** (item 82).
      - **Play-only:** the `four_pillars` path.
      - **Browser Studio:** it does not report destructible problems.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

88. **Validation reports a component that validates but does not apply (hub #2685, queue item 3).**
    - **Reproduced at `fbc0ec5`** on Rowan (#2), in the guide kit's prefab file (resolved by #12), and as #12's override.
      - **Classes:**
        - *Collider:* size `[0, 16]` or `[-4, 16]`, or offset `[1e39, 0]`.
        - *Audio:* `far_px` at or below `near_px`.
        - *Particles:* `lifetime_max_ticks` below `lifetime_min_ticks`.
        - *Rig or terrain with no `settings`, in a prefab file.* A prefab file's components are not filled with defaults; a map entity's are.
      - **Validation reported nothing for any of them,** alike in Studio's Problems list and MCP's `scene_validate`.
      - **Play refused each** with "Invalid value for `<component>.<apply>`: …".
      - **Preflight and export refused each,** the collider through item 87 and the rest in export's own `component_files` words (for example "far_px must be finite and strictly greater than near_px", "engine.rig_2d missing settings field").
      - **Already reported, as before:** settings whose fields refuse them, such as a `lifetime_min_ticks` of 0, a rig `settings` that does not read, or a terrain with no control points. The rig's and terrain's `settings` field runs the same `cfg.validate()` as apply.
    - **From code:**
      - **Validation's judgement:** validation (`BuiltInSceneValidator`, used by Studio, MCP and browser Studio) ran `validate_object` on each resolved component.
      - **Play's judgement:** Play and the exported player run `ComponentDescriptor::attach` (item 87): `validate_object`, then apply. Applying only deserializes and inserts into a world, so a scratch world judges without side effects.
      - **Why no duplicates:** project checks skip a component whose `component_files` refuse it, so no other problem covered these.
    - **Fix:**
      - **Shared judgement:** the validator now calls `attach` on a scratch world it drops, instead of `validate_object` alone. There is no second definition.
      - **Reporting:** a component that validates but does not apply is reported once, on its entity, as an error, in Play's words. It is uncoded, like the registry's other problems.
      - **No duplicates or new problems for values the fields refuse:** a value its fields refuse never reaches the apply, so it keeps the registry's problem alone. Warnings stay warnings.
      - **Nothing written:** validation still writes nothing.
      - **Unchanged:** Play's and export's refusals and wording, every existing validation problem, and `tools/list`.
    - **Tests (`engine_mcp` `validate_apply`, 4, new):**
      - **Reported alike:** each class above is reported once, alike in both hosts, in Play's words. Play and export refuse it as before, and the map's and prefab's bytes are unchanged.
      - **No duplicates:** values the fields refuse keep their own problem alone.
      - **Still clean:** good, empty and absent components stay clean in both hosts, and Play starts.
      - **Recovery:** setting `far_px` over MCP clears the problem in both hosts, and Play and export go through. `undo` brings it back.
      - **Updated:** `export_apply` had pinned validation's silence and now expects the report.
      - **Failed on the old code:** the `fbc0ec5` probe above.
      - **Mutation:** restoring `validate_object` alone fails 3 tests.
      - The existing `export_apply`, `export_components`, `export_transforms`, `preflight_files`, `sound_sidecars`, `unreadable_files`, `missing_script`, `uncompilable_script`, `missing_asset`, `script_params`, `material_invalid`, `material_files`, `file_caps`, `structure_files`, `validate`, `file_ops`, `rename_*`, prefab, `unknown_keys`, `material` and `destruction` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (197), `engine_editor` (157), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green.
    - **Remains:**
      - **Wording differs:** export still refuses audio, particle, rig and terrain settings in its own `component_files` words, which differ from Play's and validation's (named, unchanged).
      - **Loop points have no MCP surface.**
      - **Still unbounded:** the loop tab's track read and the shared crash-recovery read (item 83).
      - **The aggregate export limits** (item 82).
      - **Play-only:** the `four_pillars` path.
      - **Browser Studio:** it does not report destructible problems.
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

89. **The loop tab reads the track itself as export reads it (hub #2687, queue item 3).**
    - **Reproduced at `79f3c4e`** with a two-frame track `sounds/bell.wav` in a project, through `LoopPanel::load` (what the tab runs when it opens a sound).
      - **How the tab read the track:** with an unbounded `fs::read`, following symlinks.
      - **What export judges for the same file:**
        - Export reads a sound with `files::read` at its 64 MiB limit (`MAX_ASSET_FILE_BYTES`): a regular file inside the project, reached without symlinks, read to at most the limit plus one byte.
        - Preflight and validation report the same file through `export::over_cap` and `export::unreadable`.
      - **Over the limit:** a 64 MiB + 1 track was read whole, then refused by the decoder ("WAV decode error: Ill-formed WAVE file: no RIFF tag found"). A larger one would be read whole however large, and a decodable one would open. Export refuses both with "sounds/bell.wav exceeds the 67108864-byte sprite import limit".
      - **Missing, a folder, unreadable:** the tab gave bare OS words ("No such file or directory (os error 2)", "Is a directory (os error 21)", "Permission denied (os error 13)"). Export gives "missing or invalid sprite file: sounds/bell.wav" for the first two and "sounds/bell.wav: Permission denied (os error 13)".
      - **A symlink:** the tab opened it. Export refuses it ("sprite project paths may not contain symlinks: sounds/bell.wav").
      - **A good track** opened, as it does now.
      - **A refusal in the tab:** `show` keeps the error as the tab's content and shows it in the tab. It inserts a loop draft only when the track opens, so a held draft is kept.
    - **Fix:**
      - **One shared read:** export's sound read is now `read_sound` in `export.rs`, used by export's own read and by the new public `export::sound_bytes` (which canonicalizes the root, like `sound_sidecar_bytes`, item 83). The tab reads the track with `sound_bytes`, so the limit and what is usable have one definition.
      - **Changes the shared judgement honestly requires (named):**
        - The tab now refuses an over-limit track in export's words without reading past the limit plus one byte.
        - It refuses a symlinked track it used to open.
        - It gives export's words for missing, folder and unreadable tracks instead of the bare OS words.
      - **Unchanged:**
        - The decoder's own refusals.
        - The sidecar read (item 83) and the shared crash-recovery read.
        - Loop-point editing, preview and saving.
        - Every Play, preflight, export and validation refusal and its wording; export's read is the same `files::read` at the same limit.
        - `tools/list`. There is no new tool or MCP surface.
    - **Tests (`engine_editor` `media_editor`, 2, new):**
      - **The tab reads the track as export does:**
        - A good track loads.
        - A track at exactly 64 MiB is judged by its decoder as before, and `over_cap` passes it.
        - Tracks of 64 MiB + 1 and 2^32 + 1 bytes (sparse, no disk space) are refused in export's limit words, matching `over_cap`.
        - Missing, folder, symlink and unreadable tracks are refused in exactly `export::unreadable`'s words.
      - **Refused in the tab, the held loop stays:** driving the tab's real `show` through egui:
        - A track grown over the limit shows the refusal in the tab.
        - Studio's held, unsaved loop points stay.
        - Neither the track nor its metadata is rewritten.
        - Restoring the track reopens it with the held points, and saving them goes through.
      - **Failed on the old code:** the `79f3c4e` probe above.
      - **Mutation:** restoring the unbounded `fs::read` fails 2.
      - **Export and preflight unchanged:** the existing `file_caps`, `unreadable_files` and `sound_sidecars` tests pin export's and preflight's refusals of over-limit, unreadable and sidecar cases for sounds.
      - The existing `media_editor`, `export_apply`, `validate_apply`, `export_components`, `preflight_files`, `validate`, `file_ops`, prefab, `unknown_keys`, `material` and `destruction` tests also pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (197), `engine_editor` (159), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, plus `engine_script`, `engine_scene`, `engine_editor` and the authored scene example for `wasm32-unknown-unknown`; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green. The loop tab is native-only Studio code, so its tests run on 64-bit native only; `sound_bytes` is the same `files::read` export already used, with its limit checked through `usize::try_from`.
    - **Remains:**
      - **Loop points have no MCP surface.** Taken in item 90.
      - **Still unbounded:** the shared crash-recovery read (`draft_recovery::read`, item 83), unchanged.
      - **The aggregate export limits** (item 82).
      - **Play-only:** the `four_pillars` path.
      - **Browser Studio:** it does not report destructible problems.
      - **Wording differs:** export's `component_files` wording differs from Play's and validation's (item 88).
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

90. **Loop points over MCP (hub #2689, queue item 3).**
    - **Reproduced at `f57927c`:**
      - **What Studio's loop tab does:** it opens a sound (`LoopPanel::load`). It reads the sidecar through item 83's bounded read and the track through item 89's, decodes the track, and shows its rate, channels and length. Then it:
        - edits the start and end frames with per-tab undo and redo, auditions the loop, and keeps a held, unsaved loop in a crash-recovery file;
        - saves (`LoopDraft::save`) by checking the loop is positive and inside the track, refusing when the sidecar changed on disk, keeping the sidecar's other keys, and writing `loop_start_samples` and `loop_end_samples` in place of any loop in seconds.
      - **What MCP had:** no tool read or wrote loop points or their sidecars. `tools/list` and `docs_search` had nothing for them, and `project_file_edit` covers scripts only.
      - **Where the code lived:** the read, check and save sat in `engine_editor`, which `engine_mcp` does not depend on. Decoding needs `engine_audio`, which `engine_mcp` did not link; on desktop it links `cpal` (the output device library) unconditionally.
    - **Where this belongs (from code):**
      - **The pattern:** the comparable project-file edit is `project_file_edit`, Studio's Files panel over MCP. It is one PreviewOrWrite tool with an `op`: reads and `dry_run` need read permission, everything else `--write`. It writes to disk directly, its `undo` takes back the session's own actions, and each write is recorded in the audit log.
      - **Not a material-style draft:** a held draft with five tools would not fit `tools/list`.
      - **The guard:** loop points have no scene revision. A set is guarded by the sidecar's revision (its SHA-256, or `none`), the MCP form of the tab's changed-on-disk check.
    - **Fix:**
      - **One definition:** the shared code is now `engine_sprite::project::sound_loop` (feature `sound-loop`): `metadata`, `read`, `check`, `save`, `restore` and `revision`. Studio's `LoopPanel::load`, `LoopDraft::validate` and `LoopDraft::save` now call it, and the editor's own copies are gone. Its reads are still `export::sound_sidecar_bytes` and `export::sound_bytes`, so the limits, refusals and words are the same.
      - **New MCP tool `sound_loop`** (PreviewOrWrite):
        - `read` returns the loop in frames, frames, sample rate, channels, duration and revision.
        - `set` takes `loop` and `expected_revision`. It refuses a stale revision (`revision_conflict`), checks the loop, then saves through `sound_loop::save`.
        - `undo` takes back this session's sets, newest first, up to 128 like the tab's history. It restores the sidecar's bytes, or removes one a set created, and refuses if the sidecar changed since.
        - **Errors:** refusals are `sound_loop_refused`, in the loop tab's words, pointed at `path` or `loop`.
        - **Audit:** each set and undo is recorded in the audit log (`history_list`).
        - **Docs:** `docs_search` indexes the tool from its description, and ADR 0012 documents it.
      - **`engine_audio` gains a default `device` feature,** gating `cpal`. Without it, desktop output is silent, as on a host with no device, and decoding still works. `engine_sprite`'s `sound-loop` uses it off, so `cargo build -p engine_mcp` links no `cpal` (`cargo tree -i cpal` prints nothing). Every other user keeps the default.
      - **`tools/list` with every permission:** 32,732 bytes, down from 32,759. The new tool adds 482 bytes. Named trims:
        - `scene_validate` drops its two parenthetical lists of checks.
        - `scene_export_web` is now "Alias for scene_export with target=\"web\".".
        - `scene_export` drops "(native targets build on their matching host OS)", which `scene_export_targets` reports.
        - `scene_export_targets` is reworded shorter.
        - `debug_session` drops its prose list of ops, which its `op` enum gives, keeping "hit strikes a destructible".
        - `net_preset` drops "(host plays on its own server beside a remote player)".
        - `project_files` drops its list of what scan notes cover.
        - Read-only `tools/list` is 27,249 bytes.
      - **Unchanged:**
        - The loop tab's behaviour: loading, editing, history, preview, recovery and saving, in the same words.
        - Every Play, preflight, export and validation refusal and its wording.
        - The shared crash-recovery read.
    - **Tests:**
      - **`engine_mcp` `sound_loop` (4, new):**
        - **Set and read back:** a loop set over MCP is the loop Studio's tab opens with, other keys are kept, and a dry run writes nothing. A stale revision is refused. Undo restores the bytes, and removes a sidecar a set created.
        - **Studio's points read over MCP:** points saved by Studio's save (`sound_loop::save`), and a loop in seconds, are read over MCP as the tab reads them. A set replaces seconds with frames.
        - **Refused cases write nothing:** an over-limit, missing, folder, symlinked or unreadable track, and over-limit, malformed, non-UTF-8, symlinked or unreadable metadata, are refused over MCP in exactly the tab's words, for read and set alike. The track, the sidecar and Studio's held-loop recovery file are unchanged. Loops `[6,2]`, `[3,3]` and `[0,9]` are refused in the tab's words; `[0,8]` and `[7,8]` are good.
        - **Permission tier:** a read-only session lists the tool as read-only, reads and previews, and is refused `set` and `undo` (`permission_denied`). `docs_search` finds the tool, and a writer's set is in `history_list`.
      - **Loop tab:** the existing `media_editor` tests pass unchanged on the shared code.
      - **Failed on the old code:** at `f57927c` there is no `sound_loop` tool, so every new test fails.
      - **Mutations:** removing the tool from `tools/list` fails all 4. Replacing the shared bounded track read with `fs::read` fails 1 MCP test and 2 loop-tab tests.
      - The existing `sound_sidecars`, `file_caps`, `unreadable_files`, `validate`, `export_apply`, `validate_apply`, `export_components`, `preflight_files`, `file_ops`, prefab, `unknown_keys`, `material` and `destruction` tests pass, as do the `tools/list` budget checks.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (22, `project-files` 30, all features 40), `engine_mcp` (201), `engine_editor` (159), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4), `engine_audio` (29, with and without default features); clippy `-D warnings` on those, plus `engine_audio` with and without default features, and for `wasm32-unknown-unknown` `engine_script`, `engine_scene`, `engine_editor`, `engine_audio` and the authored scene example; `cargo check --workspace --all-targets`; `cargo tree -p engine_mcp -i cpal` (nothing); the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green. The loop code is native-only Studio and MCP tooling, so its tests run on 64-bit native only; loop points are `u64` sample frames in the sidecar, as before.
    - **Remains:**
      - **Newly named:**
        - **Preview:** auditioning a loop is audio output, so MCP does not play it.
        - **No held draft over MCP:** a set writes the sidecar directly. Studio's held loop in an open tab then refuses to save ("Audio metadata changed on disk"), as it does for any outside change.
        - **The tests' Studio path:** they read through `sound_loop::read`, the function the tab's load calls, not through the egui tab.
        - **Decoding is unbounded past the file limit:** both read and set decode the whole track, so decoded PCM is bounded only by the 64 MiB file limit, as in the tab.
      - **Still unbounded:** the shared crash-recovery read (`draft_recovery::read`, item 83). Taken in item 91.
      - **The aggregate export limits** (item 82).
      - **Play-only:** the `four_pillars` path.
      - **Browser Studio:** it does not report destructible problems.
      - **Wording differs:** export's `component_files` wording differs from Play's and validation's (item 88).
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.

91. **The shared crash-recovery read is bounded (hub #2691, queue item 3).**
    - **Reproduced at `82f37ac`, from code:**
      - **Callers of `draft_recovery::read`:** Studio's prefab tab (`prefab_editor`, opening a prefab), the script workspace (`read_script_recovery`) and loop points (`LoopDraft::recover`).
      - **A second copy of the same read:** a script rename re-pointing a prefab's recovery copy (`file_ops::plan_disk`) checked with the same rule, then read with its own `read_to_string`.
      - **What the rule enforced:** `engine_scene::document::draft_recovery_is_current`, by path. `symlink_metadata` requires a regular file, which excludes symlinks, folders and FIFOs. It must be at most `MAX_DRAFT_RECOVERY_BYTES` (16 MiB) and not older than its reference.
      - **The unbounded part:** the read then ran an unbounded `read_to_string` on the same path. A copy swapped or grown after the check was read whole, however large, through a symlink the check refuses.
      - **Probe:** a thread swapped a prefab's copy between a small regular file and a symlink to a 64 MiB file. 236 of 41,506 checked reads returned all 64 MiB.
      - **Deterministic cases were already refused** by the check, and that is unchanged: over the limit, a folder, a symlink, a FIFO, stale, and unreadable or non-UTF-8 (refused by the read itself).
      - **No new limit:** none was needed, since 16 MiB is the existing rule, so nothing here is Matthew's call.
    - **Fix:**
      - **One shared read:** new `engine_scene::document::read_draft_recovery`. It applies `draft_recovery_is_current`, opens the copy, and requires the opened handle to be that same regular file (device and inode on Unix). It then reads at most the limit plus one byte (`read_bounded`) and refuses more, or text that is not UTF-8.
      - **Both readers use it:** `draft_recovery::read` (prefab, script, loop) and the rename's prefab-copy read. It never writes or removes anything.
      - **Unchanged:**
        - Recovery semantics: a good, current copy is still offered and restored exactly as before, and stale, over-limit, linked, non-regular, unreadable and non-UTF-8 copies still are not offered, silently, as before.
        - The rename's choice of which copies it re-points.
        - Every validation, Play, preflight and export refusal and its wording.
    - **Tests:**
      - **`engine_scene` `document::disk_tests` (3, new):**
        - **Swapped after the check:** a copy swapped for a symlink to an over-limit file after its check is never read; every read is the checked copy, which is still offered.
        - **The bound:** an endless reader is read no further than the limit plus one byte. A read at exactly the limit is whole.
        - **Refusals left alone:** over the limit, a folder, a symlink, unreadable, a FIFO, not UTF-8 and stale copies are refused, and the copy's and the source's type, length and time (and the source's bytes) are unchanged. A copy at exactly 16 MiB, and a good one, read back whole.
      - **`engine_editor` (3, new):**
        - **Loop draft race:** a loop draft's `recover()` never recovers the swapped-in over-limit copy (a valid loop padded past 16 MiB), only the checked one.
        - **Script draft race:** the script workspace's recovery read never recovers the swapped-in copy (a valid source padded past 16 MiB), only the checked one.
        - **Prefab (no race test):** opening a prefab with an over-limit or symlinked valid recovery copy does not offer it and leaves the copy and the prefab byte-identical; a good copy is offered. A per-iteration Studio open is too heavy for a race loop, so the prefab path is covered for races by the shared test, being the same call.
      - **Failed on the old code:** putting back the old body (check, then `read_to_string`) failed the shared race test in 3 of 3 runs, and the loop and script race tests in 3 of 3 runs. The deterministic prefab and refusal cases passed on the old code too, as the check already refused them.
      - **Mutation:** removing the bound (`take(u64::MAX)`) fails the bound test.
      - The existing draft recovery, `media_editor`, prefab, script recovery, autosave and rename (`rename_recovery_references`, `rename_*`), `file_caps`, `unreadable_files`, `sound_loop` and `save_unknown_keys` tests pass.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (25, `project-files` 33, all features 43), `engine_mcp` (201), `engine_editor` (162), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, and for `wasm32-unknown-unknown` `engine_script`, `engine_scene`, `engine_editor` and the authored scene example; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green. The recovery read is native-only Studio tooling (wasm Studio has no recovery files), so its tests run on 64-bit native Linux only; the limit is a `u64` and the read length is converted with `u64::try_from`, never `as`.
    - **Remains:**
      - **Newly named:**
        - **The open still follows the checked path:** a FIFO swapped in at that instant can block the open, the same window `export`'s `files::read` has. Closing it needs a non-blocking, no-follow open, which needs `libc` (a dependency decision).
        - **Off Unix there is no device/inode check:** a swap to another regular file under the limit would be read. The limit still holds.
        - **The map's own recovery copy:** it loads through `SceneDocument::load_from_path`, an unbounded `read_to_string`, outside this slice. Taken in item 92.
      - **The aggregate export limits** (item 82).
      - **Play-only:** the `four_pillars` path.
      - **Browser Studio:** it does not report destructible problems.
      - **Wording differs:** export's `component_files` wording differs from Play's and validation's (item 88).
      - **Unchanged:** the `destruction` tool's warning for an uncooked destructible, and the over-limit script held-copy difference.
      - **Still named:** the registry difference, the non-UTF-8 wording, held-copy differences, held drafts unsaved, number spelling, the general `UnknownField` decision, and no Studio dry-run UI.
      - **From item 90:** MCP loop preview and no held draft, and decoding bounded only by the file limit.

92. **The map's recovery copy is read bounded (hub #2693, queue item 3).**
    - **Reproduced at `6f39919`, from code and a probe on real files:**
      - **How the copy is found:** `StudioState::has_autosave_recovery` offers `<scene>.autosave.json` whenever `Path::exists` holds. That follows symlinks and checks nothing else: no type, size or age rule (`draft_recovery_is_current` says a map's copy has none).
      - **How it is loaded:** recovering (the File menu's Recover Crash Autosave and the start screen's recovery entry, then the Save, Discard and Cancel prompt's Save or Discard when the map has unsaved edits) runs `read_recovery`, which used `SceneDocument::load_from_path`, an unbounded `read_to_string` by path.
      - **Probe results:**
        - A folder copy was offered and refused ("Is a directory").
        - A symlink to a valid scene outside the project was offered and recovered.
        - A valid 48 MiB copy was offered and read whole.
        - A non-UTF-8 copy was offered and refused.
        - A FIFO copy was offered, and recovering blocked Studio's UI thread until something opened the FIFO to write.
      - **The rename already read this file bounded:** a script rename reads a map's recovery copy with `read_map`, a regular file of at most 32 MiB (`MAX_REFERENCE_MAP_BYTES`, the size MCP opens a scene at). So an existing rule already sets the limit for this file, and no new number was needed. MCP has no map recovery of its own.
    - **Fix:**
      - **One shared read:** new `engine_scene::document::read_map_recovery`, on the same bounded regular-file read as item 91's draft read (`read_regular_text`). It checks `symlink_metadata` (a regular file of at most `MAX_MAP_RECOVERY_BYTES`, 32 MiB), opens the copy, and requires the open handle to be that same regular file (device and inode on Unix). It reads at most the limit plus one byte, requires UTF-8, and never writes or removes anything.
      - **Both readers use it:**
        - Studio's `read_recovery`, then `SceneDocument::from_json` as before.
        - The rename's map-copy read, in place of `read_map`. A compile-time assertion keeps `MAX_MAP_RECOVERY_BYTES` equal to `MAX_REFERENCE_MAP_BYTES`.
      - **Refused plainly:** a refused copy gets Studio's existing error banner and log line ("Failed to recover `…`: …"). Recovering returns the error before anything is written, so the map, the copy and the working document with its history stay as they were.
      - **Unchanged:**
        - Offering: Recover Crash Autosave and the "Recovery copy available" note still show whenever the copy exists. There is still no age rule for a map's copy.
        - A good copy recovers exactly as before, through the Save and Discard paths alike.
        - Ordinary map open and load.
        - Every validation, Play, preflight and export refusal and its wording.
    - **Named changes:**
      - **Over 32 MiB:** a copy over 32 MiB is now refused and left in place; it used to be recovered. Studio still writes a map, and its copy, at any size.
      - **Symlinks:** a symlinked copy is refused; it used to be followed.
      - **Banner reasons:** the banner now gives these reasons: "it is not a regular file" (a folder, symlink or FIFO, where a folder used to say "Is a directory (os error 21)"), "it is larger than 33554432 bytes", "it changed while it was being read", and "it no longer exists" (a copy removed after it was offered). Non-UTF-8 and unreadable copies keep their wording.
      - **The rename's map-copy read:** a copy grown past the limit after its check is refused as larger. `read_map` used to read its first 32 MiB. A copy swapped after its check is refused as changed. Its other reasons are word for word what `read_map` said.
    - **Tests:**
      - **`engine_scene` `document::disk_tests` (2, new):**
        - **Refusals left alone:** over-limit, folder, symlink, unreadable, FIFO and non-UTF-8 copies are refused, each with its reason, and the copy's and map's type, length and time (and the map's bytes) are unchanged. No copy reads as none. A copy at exactly 32 MiB, and a good one, read back whole.
        - **Swapped after the check:** a copy swapped for a symlink to an over-limit file after its check is never read; every read is the checked copy.
      - **`engine_editor` (1, new):** `autosave_recovery::a_map_recovery_copy_studio_cannot_read_whole_is_refused_and_left_alone`. Each case runs through the real prompt's Save path and its Discard path: a valid scene padded past 32 MiB, a folder, a symlink to a valid scene, a FIFO and non-UTF-8.
        - Each is refused with the banner. The working document and its undo and redo stay, and the map and the copy are unchanged.
        - A watchdog opens the FIFO for writing after 5 s and records that it had to.
      - **Failed on the old code:** with Studio's old `load_from_path` read put back, the over-limit, symlink and FIFO cases each fail (the FIFO case after its read waited 5 s). The folder and non-UTF-8 cases pass on the old code, as it already refused them.
      - **Mutations:**
        - Removing the size check and the `take` fails the bound test.
        - Removing the limit altogether (check, `take` and the final length filter) also fails the map refusal test and the Studio test.
      - **The good path:** the existing map recovery tests (`save_then_recover…`, `discard_installs_recovery…`, `invalid_recovery_never_saves_over_the_original`, `failed_working_copy_save…`) pass, so a good copy still round-trips.
      - **Other existing tests:** these pass: item 91's draft tests, `studio_t13_t25_ldtk`'s autosave, the rename tests (`rename_recovery_references` with its unreadable map copy, `rename_*`), `save_unknown_keys`, `file_caps`, `unreadable_files`, `media_editor`, prefab and `sound_loop`.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (27, `project-files` 35, all features 45), `engine_mcp` (201), `engine_editor` (163), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, and for `wasm32-unknown-unknown` `engine_script`, `engine_scene`, `engine_editor` and the authored scene example; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green. Map recovery is native-only Studio tooling (wasm Studio writes no recovery copies), so its tests run on 64-bit native Linux only; the limit is a `u64` and the read length is converted with `u64::try_from`, never `as`.
    - **Remains:**
      - **Newly named:**
        - **Ordinary map open and load stay unbounded:** Studio's Open Scene, opening a project, switching map tabs and Discard's reload of the saved map use `SceneDocument::load_from_path`, an unbounded `read_to_string` by path. Studio also saves and autosaves a map at any size, so a map over 32 MiB writes a copy Studio will not recover.
        - **The rename's ordinary map read (`read_map`):** it still reads a map grown after its check to its first 32 MiB, and opens by path. Taken in item 93.
        - **Offering:** Recover Crash Autosave is offered for a copy that will be refused (a folder, a symlink, a FIFO, one over the limit).
        - **No MCP map recovery:** MCP has no map recovery verb (it holds no recovery copy).
      - **From item 91:**
        - the open-time FIFO race (a FIFO swapped in at the instant of the open can still block it), which needs `libc` for a non-blocking, no-follow open, a dependency decision;
        - no device/inode check off Unix.
      - **Still named:**
        - the aggregate export limits;
        - the Play-only `four_pillars` path;
        - browser Studio not reporting destructibles;
        - export's `component_files` wording differing from Play's and validation's;
        - the `destruction` tool's warning for an uncooked destructible;
        - the over-limit script held-copy difference;
        - the registry difference;
        - the non-UTF-8 wording;
        - held-copy differences;
        - held drafts unsaved;
        - number spelling;
        - the general `UnknownField` decision;
        - no Studio dry-run UI;
        - MCP loop preview and no held draft over MCP;
        - decoding bounded only by the file limit.

93. **The rename reads each map whole, as the file it checked (hub #2696, queue item 3).**
    - **Reproduced at `2a86e2d`, from code and race tests on real files:**
      - **Callers of `read_map`:** the script rename's map planning (`plan_rewrites`, every map on disk the host does not hold), its prefab planning (`plan_prefab_rewrites`, every prefab file not held as a draft), and the check before writing (`write_rewrites`). That check re-reads every planned map, prefab and recovery copy and writes only while it still holds the text planned from.
      - **What `read_map` checked:** `symlink_metadata` (a regular file of at most `MAX_REFERENCE_MAP_BYTES`, 32 MiB). It then reopened the path and read with `take(32 MiB)`, the limit itself rather than the limit plus one.
      - **Grown:** a map grown past the limit after its check was read as its first 33,554,432 bytes. Truncated text that parses as a scene would be re-pointed and written back over the whole file.
      - **Swapped:** a map swapped for a symlink to another map after its check was read as that other map.
      - **Both race tests fail on the old `read_map`,** in 3 of 3 runs each.
      - **The existing outcome for a map that cannot be read:**
        - At planning, the rename is refused before anything changes, with `MAP_UNREADABLE` (`PREFAB_UNREADABLE` for a prefab) and the banner "Not moving `…`: map `…` cannot be read (<why>)…".
        - At the check before writing, `MAP_CHANGED` (`PREFAB_CHANGED`, `RECOVERY_CHANGED`) and "Nothing was moved: map `…` can no longer be read (<why>)…", with the files already written put back.
    - **Fix:**
      - **One read:** `read_map` now reads through the shared bounded read from items 91-92 (`document::read_regular_text`, made `pub(crate)`), still at `MAX_REFERENCE_MAP_BYTES`. It checks `symlink_metadata`, opens the file, and requires the open handle to be that same regular file (device and inode on Unix). It reads at most the limit plus one byte and requires UTF-8.
      - **Refused plainly:** a map grown past the limit is refused as "it is larger than 33554432 bytes". A map swapped after its check is refused as "it changed while it was being read". Neither is re-pointed from truncated or swapped content, and nothing is deleted or written.
      - **Unchanged:**
        - The outcome: the same codes, banners and put-back.
        - The reasons for a folder, symlink, FIFO, over-limit, unreadable or non-UTF-8 map, word for word.
        - A good map re-points exactly as before.
        - Ordinary map open and load, save and autosave size, recovery offering and recovery reads.
        - Every validation, Play, preflight and export refusal and its wording.
    - **Named changes:**
      - **Same function:** prefab files, and the check before writing, read through `read_map` too, so a prefab or a planned file grown or swapped after its check is refused the same way.
      - **New wording:** the only new words are "it changed while it was being read", for a swapped file. A grown file now gets the existing over-limit words instead of being read truncated.
    - **Tests (`engine_scene` `file_ops::tests`, 4 new):**
      - **Grown:** a map grown in place past the limit right after its check is never read truncated; every read is the whole map. Each grown file is replaced by a fresh small one, so no file shrinks under its reader.
      - **Swapped:** a map swapped for a symlink to another valid map is never read as that map.
      - **Refused cases:** a map over the limit, a folder, a symlink, a FIFO and a non-UTF-8 map each refuse the rename with `MAP_UNREADABLE` and the same "cannot be read (<why>)" words as before. The map's type, length and time, and its bytes where readable, are left exactly as they were.
      - **A good map:** it is read whole and re-pointed to exactly `rewrite_text`'s output, as before.
      - **Failed on the old code:** the grown and swapped tests fail on the old `read_map` (3 of 3 runs; the grown read was exactly 33,554,432 bytes). The refused and good-map tests pass on the old code too, as it refused and re-pointed those the same way.
      - **Mutations:** removing the same-file check fails the swap test. Removing the `take` bound fails the bound test (`the_recovery_read_reads_at_most_the_limit_plus_one_byte`).
      - **Existing tests pass:** the `file_ops` tests (changed meanwhile, put back, recovery copies), the rename tests in `engine_mcp` (`rename_recovery_references`, `rename_*`), items 91-92's recovery tests, map recovery, autosave, `save_unknown_keys`, `file_caps` and `unreadable_files`.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_script` (53), `engine_scene` (27, `project-files` 39, all features 49), `engine_mcp` (201), `engine_editor` (163), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, and for `wasm32-unknown-unknown` `engine_script`, `engine_scene`, `engine_editor` and the authored scene example; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native, authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green. The rename's disk rewrites are native-only (wasm Studio has no project folder), so these tests run on 64-bit native Linux only; the limit is a `u64` and the read length is converted with `u64::try_from`, never `as`.
    - **Remains:**
      - **Newly named:**
        - **Torn reads under the limit:** a file rewritten in place during the read, staying under the limit and the same file, can still be read part old and part new; no unlocked read prevents that. The check before writing re-reads and writes only while the file still holds the planned text.
        - **Write by path:** between that check and the write, the write still replaces whatever is at the path (`write_replacement`).
      - **From item 92:**
        - ordinary map open and load stay unbounded, and Studio saves and autosaves a map at any size (a map over 32 MiB writes a copy Studio will not recover, a product question left open);
        - Recover Crash Autosave is offered for a copy that will be refused;
        - no MCP map recovery verb.
      - **From item 91:**
        - the open-time FIFO race and its `libc` dependency decision;
        - no device/inode check off Unix.
      - **Still named:**
        - the aggregate export limits;
        - the Play-only `four_pillars` path;
        - browser Studio not reporting destructibles;
        - export's `component_files` wording differing from Play's and validation's;
        - the `destruction` tool's warning for an uncooked destructible;
        - the over-limit script held-copy difference;
        - the registry difference;
        - the non-UTF-8 wording;
        - held-copy differences;
        - held drafts unsaved;
        - number spelling;
        - the general `UnknownField` decision;
        - no Studio dry-run UI;
        - MCP loop preview and no held draft over MCP;
        - decoding bounded only by the file limit.

94. **A structure whose structural pieces have no shape is judged once, in the shared check (hub #2701, queue item 3).**
    - **Reproduced at `52743ff`** on item 77's fixture, with the signpost (#4) destructible from `structures/wall.structure.json` holding `testdata/destruction/four_pillars.structure.json`:
      - **Accepted by the check:** the shared check (`engine_scene::destruction::check_full`, behind `cooked`, the inspector, the `destruction` tool, validation, Play and export) runs the data checks, the load checks for structural presets, then builds and analyses the structure. It never looks at shapes. The `destruction` tool said `ok: true` with no findings.
      - **Skipped by Play:** Studio's Play and MCP's `debug_session` stand destructibles with `Destruction2d::build`, which takes `cooked_from`, then `SideView2d::build`. That refuses any structural piece without a box. Play logged "Destructible 4 does not stand in Play: destruction.shapeless_piece at pieces[1].shape (expected a shape on every structural piece, got none). Recook the structure; recipes give every piece a shape."
      - **Accepted elsewhere:** Studio's Problems list and MCP's `scene_validate` were silent. Preflight and the real export accepted the scene, so the exported game, which runs the same `Destruction2d::build_from`, would ship a destructible that never stands.
      - **Not 2D-only:** the 3D view (`StructureView3d::build`) refuses a shapeless structural piece with the identical code, path and words. No side view can stand such a structure.
      - **Neighbouring structures:**
        - Anchors need no shape (the dollhouse's anchor has none and stands).
        - Some pieces shaped is still shapeless: the dollhouse with piece 5 unshaped did not stand.
        - The preset does not matter: four pillars as a cover did not stand either.
        - Recipes always cook a shape on every piece.
        - Item 77's `one_pillar` is shapeless too, but its first finding is `overloaded_at_rest`.
        - A prefab's structure is resolved onto its instance as before.
    - **Fix:**
      - **One rule, one set of words:** `engine_destruction` gains `Issue::shapeless_piece(index)` (the words both views used) and `StructureDef::shapeless()` (the first structural piece with no shape). Both views now build their refusal from it.
      - **Judged in the shared check:** `check_full` reports it as an error at `<file>#pieces[i].shape`, last and only when nothing else is wrong, as the views judged it after the check. Every path then gets the same finding:
        - **The `destruction` tool and inspector:** they report it.
        - **Play:** Play and `debug_session` skip the structure with it, through `cooked_from` as for any refused structure.
        - **Validation:** item 77's `scene.structure_unusable` reports it in both hosts, word for word.
        - **Export:** preflight and the real export refuse with it (`check_destructible`'s words).
      - **Still analysed:** the structure is still analysed and the tool's preview still runs on it.
    - **Unchanged:**
      - What stands in Play: a shapeless structure never stood, and still does not. No shape or geometry is invented.
      - The 3D view's own refusal.
      - Every other structure's findings, including `one_pillar`'s single `overloaded_at_rest`.
      - Every other validation, Play, preflight, export and destruction refusal and its wording.
      - No double reporting: it is one more first finding of item 77's single problem.
    - **Named changes:**
      - **Play's log:** the line for a shapeless structure now names the file in its path (`structures/wall.structure.json#pieces[1].shape`, was `pieces[1].shape`). The rest is word for word.
      - **The `destruction` tool:** it now reports this finding (`ok: false`) for such a structure.
      - **Two existing test expectations encoded the bug and are changed:**
        - `destruction::destructible_component_and_checks_…`: four pillars validated `ok`. Its validate and undo steps now expect the finding by code; its analysis numbers and the rest are as before.
        - `structure_files::a_kept_check_is_redone_…`: `one_pillar` as a cover was clean, though Play never stood it. It now changes from the weight finding to the shape finding, which still proves the kept check is redone.
    - **Tests:**
      - **`engine_mcp` `structure_files` (4, new):**
        - **The shapeless cases:** four pillars, the dollhouse with one structural piece unshaped, and four pillars as a cover. Each gives the exact finding from the `destruction` tool, the exact problem in both hosts, the preflight and real-export refusal built from that finding, and Play's exact log line.
        - **Only structural pieces need a shape:** the dollhouse (shapeless anchor) is clean, exports and stands. `one_pillar` is still reported once, for its weight.
        - **Prefab and instance:** a prefab's shapeless structure is reported on #12 alike, refused by export, and an instance override naming the dollhouse is clean.
        - **Recooking with shapes** clears both hosts; export accepts and Play stands it.
      - **`engine_destruction` (1, new):** the rule and its words, with anchors exempt and a cooked recipe clean.
      - **Failed on the old code:** at `52743ff` the three shapeless tests fail (the tool had no finding; validation was silent). The clean test passes on the old code too.
      - **Mutations:**
        - Dropping the check fails 5 tests.
        - Judging it even when something else is wrong fails 2 (`one_pillar` then gets two findings and two Play log lines).
      - **Existing tests pass:** the existing `structure_files`, `destruction`, 2D and 3D view tests (shapeless refusals), `validate`, export and editor tests.
    - **A flaky liveness check, fixed (items 91-93's race tests):** the first full run failed `draft_recovery::tests::a_loop_draft_never_recovers_a_copy_swapped_in_after_its_check` at `offered > 0`. Under the run's load the swapper won all 5,000 rounds. It passed alone, and no safety assertion failed. The five race tests (the loop draft and the script sidecar, the draft and map recovery copies, and the rename's grown and swapped maps) now keep their minimum tries and go on until the checked copy is read once, bounded at a minute, so their safety checks always run. Five runs with every core busy passed. No engine code changed for this.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_destruction`, `engine_destruction_2d` and `engine_destruction_3d` (57), `engine_script` (53), `engine_scene` (27, `project-files` 39, all features 49), `engine_mcp` (205), `engine_editor` (163), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those, and for `wasm32-unknown-unknown` `engine_destruction`, `engine_destruction_2d`, `engine_script`, `engine_scene`, `engine_editor` and the authored scene example; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native and authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green. The new rule reads only piece roles and whether a shape is present, with no widths, casts or offsets; its index is an in-memory `usize` and appears only in the finding's text path. The tests ran on 64-bit native Linux, and the destruction crates were also checked by clippy for `wasm32`.
    - **Remains:**
      - **Newly named, still Play-only:** a side view's other refusals:
        - gravity not along -y (`destruction.not_side_view`, 2D only, as a 3D view stands any gravity); taken in item 95;
        - a piece beyond 1,000,000 px of the origin (`destruction.out_of_range_2d`, which turns on the entity's position and the world's pixels per metre);
        - the 2D solver refusing a body (`destruction.solver_refused`).
      - **From item 93:** torn reads under the limit, and write by path.
      - **From item 92:**
        - ordinary map open and load unbounded, and Studio saving and autosaving at any size;
        - Recover Crash Autosave offered for a copy that will be refused;
        - no MCP map recovery verb.
      - **From item 91:**
        - the open-time FIFO race and its `libc` dependency decision;
        - no device/inode check off Unix.
      - **Still named:**
        - the aggregate export limits;
        - browser Studio not reporting destructibles;
        - export's `component_files` wording differing from Play's and validation's;
        - the `destruction` tool's warning for an uncooked destructible;
        - the over-limit script held-copy difference;
        - the registry difference;
        - the non-UTF-8 wording;
        - held-copy differences;
        - held drafts unsaved;
        - number spelling;
        - the general `UnknownField` decision;
        - no Studio dry-run UI;
        - MCP loop preview and no held draft over MCP;
        - decoding bounded only by the file limit.

95. **A structure whose gravity is not along -y is judged once, in shared 2D code, before Play (hub #2705, queue item 3).**
    - **Reproduced at `b54d9e6`** on item 77's fixture, with the signpost (#4) destructible from `structures/wall.structure.json` holding the dollhouse with its gravity changed:
      - **Where it is refused:** only inside `SideView2d::build` (`engine_destruction_2d`). After `StructureDef::check` it refused gravity not exactly `[0, <0, 0]`, before shapes. The 2D view had no test of it.
      - **Play and `debug_session`:** `Destruction2d::build` skipped the structure. Play logged, for example, "Destructible 4 does not stand in Play: destruction.not_side_view at gravity (expected gravity along -y, as recipes cook it, got [0.0, 0.0, -9.81]). A side view stands structures cooked with y up."
      - **Everything else accepted it:**
        - the shared check (`check_full`, behind `cooked`), and so the `destruction` tool and inspector (`ok: true`, no findings);
        - Studio's Problems list and MCP's `scene_validate` (silent);
        - preflight and the real export (accepted).
        - Cases: tilted `[0, -9.81, 0.5]`, upside down `[0, 9.81, 0]`, z-down `[0, 0, -9.81]`, and z-down as a cover.
      - **An order mismatch from item 94:** four pillars cooked z-down, as a cover, were reported by validation as `shapeless_piece` while Play said `not_side_view`.
      - **What is 2D-specific, from code:**
        - The scene's `engine.destructible` is stood only by the 2D side view: `engine_destruction_2d::runtime::Destruction2d`, used by Studio's Play, MCP's `debug_session` and the exported destruction player (`engine::destruction2d`).
        - `engine_destruction_3d::StructureView3d` has no user outside its crate. It never reads a structure's gravity, so it stands any.
        - The view-neutral checks are `StructureDef::check` and `validate` in `engine_destruction`, and the 3D view relies on `check`. The scene check's analysis and its 2D and 3D budget tables are also view-neutral.
      - **Neighbours that stand honestly:**
        - gravity along -y at any strength (moon `[0, -1.62, 0]`), including `-0.0` components;
        - recipes (always cooked `[0, -9.81, 0]`);
        - the same structure in a 3D view.
        - Zero gravity was already the data checks' `destruction.bad_gravity`, reported alike everywhere.
    - **Fix:**
      - **The rule, in shared 2D code:** `StructureDef::not_side_view()` in `engine_destruction` holds the view's exact test and words. It is built only with the crate's existing `side-view-2d` feature, the one `engine_destruction_2d` and `engine_scene`'s `destruction` feature enable. It is no part of `check` or `validate`, and `engine_destruction_3d`, which enables only `structure-3d`, cannot call it. `SideView2d::build` now builds its refusal from it.
      - **Judged in the scene-destructible check:** `check_full` reports it as an error at `<file>#gravity`. A scene destructible is stood by the 2D side view and nothing else, so judging it there is honest for every path that stands one.
      - **Order, from code:** only when nothing else is wrong (after the data, load, source and file findings), then gravity, then shapes, as `SideView2d::build` judges them after `check`. At most one side-view finding, so no double reporting with items 77-80 or 94: it is one more first finding of item 77's single problem.
      - **What each path does now:**
        - the `destruction` tool and inspector report it for the scene destructible they judge, the 2D side view's structure; its analysis and both budget tables are still reported;
        - Play and `debug_session` skip it, through `cooked_from`, as for any refused structure;
        - both hosts report `scene.structure_unusable` word for word;
        - preflight and the real export refuse with it.
    - **Unchanged:**
      - What stands in Play.
      - The author's gravity: never rewritten or normalised.
      - The refusal's code and words.
      - The 3D view.
      - Every other validation, Play, preflight, export and destruction refusal and its wording.
    - **Named changes:**
      - **Play's log:** the path gains the file prefix (`structures/wall.structure.json#gravity`, was `gravity`), as in item 94.
      - **The `destruction` tool:** it now reports this finding (`ok: false`).
      - **The order:** a structure both off -y and shapeless is now reported for its gravity, as Play always said; it was `shapeless_piece` since item 94.
      - **Future 3D scene runtime:** if one stands scene destructibles, the side-view findings must be chosen per view. That is not needed today.
    - **Tests:**
      - **`engine_mcp` `structure_files` (5, new):**
        - **The off -y cases:** tilted, upside down, z-down, and z-down as a cover. Each gives the exact finding from the `destruction` tool, the exact problem in both hosts, the preflight and real-export refusal built from that finding, and Play's exact log line.
        - **Gravity before shapes:** four pillars z-down as a cover are reported once, for their gravity, as Play says.
        - **Along -y stands:** -9.81, moon and `-0.0` are clean, export and stand. Zero gravity keeps its single `bad_gravity`.
        - **Prefab and instance:** a prefab's z-down structure is reported on #12, refused by export, and an instance override naming the dollhouse is clean.
        - **Recooking with y up** clears both hosts; export accepts and Play stands it.
      - **`engine_destruction_2d` `dollhouse`:** the view's refusal, word for word, equals `not_side_view()`, and moon gravity passes.
      - **`engine_destruction_3d` `view` (new):** a column turned z-down stands in a 3D view, one fixed body per structural piece.
      - **Failed on the old code:** with `b54d9e6`'s check, the four off -y tests fail (no finding; validation silent; export accepted; the order mismatch). The along -y test passes on both.
      - **Mutations:**
        - Dropping the gravity judgement fails those 4.
        - Judging shapes before gravity fails the order test.
      - **Existing tests pass:** `structure_files`, `destruction`, the 2D and 3D view tests, `validate`, export and editor tests.
    - **Run:** `cargo fmt --all --check`; `cargo test` for `engine_destruction`, `engine_destruction_2d` and `engine_destruction_3d` (58), `engine_script` (53), `engine_scene` (27, `project-files` 39, all features 49), `engine_mcp` (210), `engine_editor` (163), `engine_sprite` (`scene` 23, `destruction` 31), `engine` `area_streaming` (5) and `destruction2d` (6), `engine_playtest` (4); clippy `-D warnings` on those (the destruction crates with and without `side-view-2d`), and for `wasm32-unknown-unknown` `engine_destruction`, `engine_destruction_2d`, `engine_script`, `engine_scene`, `engine_editor` and the authored scene example; `cargo check --workspace --all-targets`; the browser gates (painted, starter, lit, material, meadowbrook, wall, cooked, scripthit, cues, native and authored), 10 on WebGPU and 10 on WebGL2, each asserting the backend wgpu selected. All green. The rule compares the cooked `f64` gravity as the view always did, with no widths, casts or offsets, and its words carry the author's gravity unchanged. The tests ran on 64-bit native Linux, and the destruction crates were also checked by clippy for `wasm32`.
    - **Remains:**
      - **Still Play-only:** a piece beyond 1,000,000 px of the origin (`destruction.out_of_range_2d`), and the 2D solver refusing a body (`destruction.solver_refused`).
      - **From item 93:** torn reads under the limit, and write by path.
      - **From item 92:**
        - ordinary map open and load unbounded, and Studio saving and autosaving at any size;
        - Recover Crash Autosave offered for a copy that will be refused;
        - no MCP map recovery verb.
      - **From item 91:**
        - the open-time FIFO race and its `libc` dependency decision;
        - no device/inode check off Unix.
      - **Still named:**
        - the aggregate export limits;
        - browser Studio not reporting destructibles;
        - export's `component_files` wording differing from Play's and validation's;
        - the `destruction` tool's warning for an uncooked destructible;
        - the over-limit script held-copy difference;
        - the registry difference;
        - the non-UTF-8 wording;
        - held-copy differences;
        - held drafts unsaved;
        - number spelling;
        - the general `UnknownField` decision;
        - no Studio dry-run UI;
        - MCP loop preview and no held draft over MCP;
        - decoding bounded only by the file limit.

### Open, in order (Peter's queue, hub #2439; sudo for the netem soak approved in #2441)

1. **E. Collect the 3-hour netem soak** (item 27) and report it. Done 2026-12-11: host safe, replay verified; QUIC rejoin after an outage is slow (item 27). Sudo covers only this soak (#2441): `modprobe sch_netem veth`, namespaces `patina-a`/`patina-b`, one veth pair 10.99.0.1/2, netem on those ends only, removed afterwards. Never touch `enp6s0`, `br-winvm`, routes, firewall, sysctls or any existing interface, namespace or qdisc.
2. **Real-game export:** Meadowbrook exporting one-click from Studio and over MCP through the same commands, running as a real game on Linux native and web. Start from `patina-export-studio-mcp-spec-2026-12-11.md` and `patina-first-playable-hour-examples-audit-2026-12-11.md`, reproducing every claim first.
3. **Studio robustness and scripting crashes/data loss** (`patina-studio-robustness-audit-2026-12-11.md`, `patina-scripting-audit-2026-12-11.md`), reproduced bugs only. In progress (items 40 and 65-95).
4. **Browser WebSocket client sheds stale unreliable datagrams under congestion.** Done in `279543a` (item 38).
5. **Lean Rust graphics first slice** (`patina-lean-graphics-plan-2026-12-10.md`, `patina-3d-research-2026-12-11.md`, `patina-lean-3d-first-slices-2026-12-11.md`), once 1-2 have landed or are honestly blocked.
6. **ECS listen-server host** (rest of P1-4). Done (item 39).
7. **Parked by Peter (hub #2587): per-issue export error codes (#2585).** Only the audit was done, and nothing is written.
   - **At `a79ee63`:** every refusal from `prepare`, `preflight_export` and `export_scene` (`crates/engine_sprite/src/project/export.rs`) is a `String`. MCP's `export_failure` (`crates/engine_mcp/src/session.rs`) gives all of them the single code `export_error` and recovers the entity by parsing `"Scene entity N"` from the message. Studio's Export window keeps the plain string.
   - **Real refusal classes found:** painted tileset layer, starter-tile limits, prefab resolution, spot light, unsupported component, invalid component settings, asset missing, bad path or symlink, too large or unreadable (`files::read`), asset changed during export, invalid material, non-UTF-8 script, script compile, sprite document or missing clip, nothing to draw, more than 4096 files, reserved path, scene over 8 MiB, export over 768 MiB, unreadable project, and (export only) exports destination, previous export modified, write failure, player unreadable or invalid.
   - **Planned shape:** one shared `ExportIssue { code, path, entity, component, asset, expected, got, message, hint }` returned by both functions and shown by Studio and MCP alike, with a `files::read` refusal kind so missing, too large and bad path stay distinct.

**Slice C gap closed** (`279543a`): the browser WebSocket client now sheds stale datagrams under congestion.

**External blockers:** physical Safari 26.4+, a second machine on another network, and a public HTTPS + HTTP/3 endpoint (Matthew decides about opening ports on Homebase). On Homebase itself, Firefox audio needs a sound server.

**System incident (hub #2348).** `playwright install-deps webkit` upgraded Homebase's shared Mesa 26.0.8 → 26.2.4, libdrm 2.4.131 → 2.4.134 and a GStreamer plugin. No services were restarted, and DBZFE and Clipper kept their PIDs. **Decided by Matthew, 2026-12-12 (hub #2683):** Mesa 26.2.4 stays in place; 26.0.8 is not restored or held, and no apt or system change is made for this incident. Run no further apt changes without approval, and only `--no-upgrade` with explicit packages.

## Active handoff state

_Historical: the record before Claude took over on 2026-12-11. The Current owner section above supersedes it. Browser-to-server play has since shipped._

- **Status:** Antigravity landed the hosted CI fixes (`e41cf7f`), `README.md` scope clarification (`82d63ec`), Sprite Editor hitboxes (`ec7c312`), unified Studio + MCP Export menu & all-3-OS standalone proof (`35820cb`), 2D Sorting Groups & Hardware Stencil Sprite Masks (`10451a9`), MCP-5 Isolated Debugger Control & Shared World-Comment Pin Parity (`0d6e6cc`), `sprite_masks` probe clamp fix (`4ecac63`), Reflected 2D GPU Particle Emitter Authoring (`8e644c2`), Build-Junk Cleanup Hard Rule & Helper (`98c9899`), Reflected 2D Spatial Audio Emitter Authoring (`1cb87b8`), draft ADR-0013 removal per `#2313`/`#2314` (`2e590b3`), `signal_ferry` probe stabilization (`28da56b`), Dynamic 2D Physics Studio Gizmos/Play Preview/MCP Parity (`821e6c2`), Studio 2D UI Accessibility & Material Authoring Parity (`b6b72c6`), MCP-6 Shared Entity Lifecycle Commands & Headless 2D Level Proof (`8cd15ee`), 2D Skeletal Bones/Skinning/IK/Sprite Swapping (`06450ed`), 2D Spline Terrain (`50f2aaa`), Layered PSD Import (`f700634`, finishing all software-verifiable items in the expanded 2D creator roadmap on `TODO.md`), **Networking Foundation Slices 1–11** (`574ec19`, `7af689e`, `ed36f5c`, `f5acbc2`, `66f3de0`, `503ee5d`, `64b8e8f`, `6f6cdd8`, `1c0bcb5`, `e176c50`, `e86c5f2`), **Hosted CI & Browser Input-Latching Hardening** (`de2f7ba` — hosted **`CI` `48731524512` 6/6 GREEN**, **`Browser 2D` `48731524498` & `48737936042` back-to-back 19/19 GREEN**, **`Patina download` `48731524465` 3/3 OS GREEN**), and **Slice 12 Release Polish & Studio/MCP Networking Parity** (12/12 Studio ↔ MCP networking panel parity with `Deployment preflight` and `Schema manifest`, expanded `docs_search` keyword discovery for `net_preset`, and complete `[Unreleased]` entries in `CHANGELOG.md`).
- **Completed in this batch:**
  - **Slice 12 — Studio/MCP Networking Parity & Release Notes (`engine_editor`, `engine_mcp`, `CHANGELOG.md`):**
    - `crates/engine_editor/src/net_panel.rs`: added `Deployment preflight` (`check_deployment_preflight`) and `Schema manifest` (`SchemaManifest::default_2d_for_game`) controls & status readouts so Studio's Networking panel matches all 12 ops of MCP `net_preset`.
    - `crates/engine_mcp/src/net.rs` & `tests/cases/net.rs`: expanded `net_preset` tool description (staying well under the 32 KiB `tools/list` budget) and verified `docs_search` surfaces `net_preset` for `"quic"`, `"preflight"`, and `"dedicated"`.
    - `CHANGELOG.md`: updated `## [Unreleased]` with full entries for networking foundation Slices 1–11, layered PSD import, 2D spline terrain, 2D skeletal rigging, MCP-6, Studio UI accessibility & material authoring, and dynamic 2D physics gizmos/debugger parity (used automatically by `tools/distribution/bundle.py`).
    - Verified: `cargo fmt --all -- --check`, strict Clippy (`-D warnings`) on `engine_editor` & `engine_mcp`, `engine_editor` `net_panel` test, `engine_mcp --test stdio net`, **1,049/1,049** `--workspace --features engine/mesh3d` tests, and **7/7** SDK bundle tests. Hosted `Browser 2D` (`48737936042` on `e86c5f2`) confirmed back-to-back **19/19 GREEN**.
  - `e86c5f2`: **Networking Foundation Slice 11** (`MultiTransportAdapter`, non-blocking loopback-guarded `WsServerAdapter`, `patina-net-server --ws-fallback-bind`, live `tests/cross_transport_quic_ws.rs`, `README.md` & `QUICKSTART.md` guide links).
  - `de2f7ba`: **Hosted CI & Fixed-Timestep Browser Input-Latching Hardening** — verified full-board GREEN on GitHub Actions: **`CI` `48731524512` 6/6 GREEN** (Linux `fmt`/Clippy/tests/QUIC TLS 1.3/`size-report --release`/`cargo-deny`, `windows-latest`, `macos-latest`, Mesa Vulkan, Mesa GL, Wasmtime WASI including `engine_net`/`rig2d`/`spline_terrain`/`engine_sprite_import`), **`Browser 2D` `48731524498` 19/19 GREEN** (WebGPU + WebGL2), and **`Patina download` `48731524465` 3/3 OS GREEN** (`linux-x86_64`, `windows-x86_64`, `macos-aarch64`). Hosted `2D frame budgets` (`48729410761`) confirmed **4/4 GREEN**.
  - `e176c50`: **Networking Foundation Slice 10** (fixed-point `SnapshotInterpolator2d`, `ShardRouter::check_ownership`, live two-shard encrypted Native QUIC TLS 1.3 pop-free border handoff `shard_handoff_quic.rs`, `TODO.md` N1/N2/N3 status update).
  - `1c0bcb5`: **Networking Foundation Slice 9** (standalone headless `patina-net-server` binary gated behind `quic`, opt-in read-only localhost HTTP `/metrics` & `/metrics.json`, `--export-replay`, and live separate-OS-process QUIC/HTTP/replay integration test `dedicated_subprocess.rs`).
  - `6f6cdd8`: **Networking Foundation Slice 8** (transport-agnostic `DedicatedServerHost` `p50/p95/p99 = 7/10/10 µs` on Native QUIC TLS 1.3 + Prometheus text export, a Chromium page-script probe of WebTransport failure against a closed port (see networking Known gaps), Studio/MCP `dedicated_metrics`).
  - `64b8e8f`: **Networking Foundation Slice 7** (per-game `SchemaManifest` + fail-closed authorized packet inspector, zero-config local `Play ×2` Host+Client Native QUIC TLS 1.3 runner via `PinnedInviteCode` `2ec5-5a5c`, Studio/MCP `play_x2` + `schema_manifest`).
  - `503ee5d`: **Networking Foundation Slice 6** (bounded privacy-redacted `NetReplayJournal` `9,911 B` JSON / digest `c5a5cc4ae4afa4d4`, exact first-divergent-tick bisection to `Some(18)`, optional game-owned `IntegrityHook` seam, Studio/MCP `replay_evidence_check`).
  - `66f3de0`: **Networking Foundation Slice 5** (ECS `NetReplicationPlugin` bridge sharing one loop across offline `Net::single()` & online `Net::coop()`, hostile parser fuzz `92 ns/case` / `103 ns/case` WASI, 12-bot `WifiJitter` soak `p95/p99 = 22/28 µs` / `69 B/bot/tick` / `11/11` honest bots zero-starvation / `1,238` flood packets shed, deployment preflight, Studio/MCP `hardening_check` + `preflight`).
  - `f5acbc2`: **Networking Foundation Slice 4** (quarantined native encrypted QUIC TLS 1.3 wire adapter via `quinn` + `rustls`, ALPN `patina-1`, 0-RTT disabled, constant-time SHA-256 leaf pinning, RFC 9221 datagrams `~10.7 µs/pkt` + bounded streams, wrong-pin rejection, Studio/MCP `quic_check`).
  - `ed36f5c`: **Networking Foundation Slice 3** (deterministic Rollback/Lockstep/Rewind/MMO Shard Handoff in `modes.rs` `~125 µs` native / `~165 µs` WASI digest `d67c46d15956066b`, browser `WebTransportAdapter`, playable `coop_relay` `905.6 KB` Brotli passing real Chromium WebGPU & WebGL2, Studio/MCP `modes_check`).
  - `7af689e`: **Networking Foundation Slice 2** (`WsFallbackAdapter`, authoritative `ReplicationServer`/`ReplicationClient`, server-side `InterestScope` security filtering, delta bitpacking `113 B -> 50 B` / `~735 ns/client`, prediction reconciliation, live native TCP WebSocket test, Studio/MCP `replication_check`).
  - `574ec19`: **Networking Foundation Slice 1** (`engine_net` sans-I/O protocol core, `NET_API_VERSION = 1` traits, bounded bitstream `18 B/input` / `~153 ns/pkt`, `PeerRateLimiter` & `ReplayWindow`, exact-match handshake with single-use rotated resume tokens, seeded adverse-network simulator, `Net::*()` presets, `tests/custom_backend.rs`, reflected `engine_scene::net`, Studio `net_panel`, MCP `net_preset`, 1,023/1,023 mesh3d workspace tests).
  - `f700634`: Layered PSD Import (`engine_sprite_import::psd`, `.psd` recipes & `Layout::PsdLayers`, Studio layer UI, MCP + export, `psd_atelier` 1,067.2 KB Brotli on WebGPU & WebGL2, Mesa Vulkan/GL `psd_gpu`, 1,012/1,012 mesh3d workspace tests).
  - `06450ed`: 2D Skeletal Bones, 4-Bone Linear-Blend Skinning, Analytic 2-Bone IK, Fixed-Tick Clips & Live Sprite Swapping (`rig2d`, `puppet_workshop` 946.8 KB Brotli, 999/999 mesh3d workspace tests).
  - `8cd15ee`: **MCP-6** Shared Entity Lifecycle Commands (`entity.spawn`, `entity.delete`, `component.remove`) & Headless Complete 2D Level Proof (`mcp6_e2e.rs`, hosted `Browser 2D` `48704624261` **15/15 GREEN**).
  - `b6b72c6`: Studio 2D UI Accessibility & Material Authoring Parity (`menu_access.rs` + `material_editor.rs`, 990/990 mesh3d workspace tests).
  - `821e6c2`: Dynamic 2D Physics Studio Gizmos, Live Play Preview & MCP Debugger Parity (`engine.rigid_body_2d` / `engine.joint_2d`, 988/988 mesh3d workspace tests).
  - `28da56b`: Stabilized `tools/input_verify/ferry.mjs` against slow-WebGL2 screenshot overshoot — hosted `Browser 2D` (`48699779629`) confirmed **15/15 GREEN** on WebGPU + WebGL2.
  - `2e590b3`: Cleanly removed parked draft ADR-0013 per `#2313`/`#2314` to stay 100% on 2D work only.
  - `1cb87b8`: Reflected 2D Spatial Audio Emitter Authoring (`engine.audio_emitter_2d`, `AudioPlugin` voice sync, Studio near/far reach gizmos, MCP parity, unified export bundling, 979/979 mesh3d workspace tests).
  - `98c9899`: Added Matthew's build-junk cleanup hard rule to `AGENTS.md` + `tools/cleanup_build_junk.py` (reclaimed 229.8 GiB, dropping `/` from 92% to 67%).
  - `8e644c2`: Reflected 2D GPU Particle Emitter Authoring (`engine.particle_emitter_2d`) — hosted `Browser 2D` (`48696759718`) confirmed **`authored_scene` (with live particles) AND `sprite_masks` PASSED on BOTH WebGPU and WebGL2**!
  - `4ecac63`: Aligned `sprite_masks` travel clamps with browser probes — hosted `Browser 2D` (`48694126723`) turned **`sprite_masks on WebGPU and WebGL2` GREEN** and hosted `2D frame budgets` (`48694126751`) passed 4/4 GREEN.
  - `0d6e6cc`: MCP-5 Isolated Debugger Control & Shared World-Comment Pin Parity (`engine_debug::debug_pins::store`, Studio Comments dock inline Edit, `patina-studio --verify-replay --json --ignore-project-digest`, MCP `debug_session` + `debug_pins`, 968/968 workspace tests with `mesh3d`, 37/37 MCP stdio tests).
  - `10451a9`: 2D Sprite Sorting Groups & Hardware Stencil Sprite Masks (`SortingGroup`, 8-channel `SpriteMask`/`SpriteMaskInteraction`, reflected `engine_scene` components, Studio viewport + Inspector, Mesa Vulkan/GL + 3D M2–M6 29/29, `sprite_masks` 874.9 KB Brotli).
  - `35820cb`: Unified Studio + MCP Export menu & all-3-OS standalone player bundling (hosted `Patina download` passed on Linux, Windows, and macOS).
  - `ec7c312`: Sprite Editor per-frame & per-clip hitboxes (PNG recipes + native `.ase`/`.aseprite`).
  - `82d63ec`: Clarified `README.md` scope as a general-purpose 2D-first engine.
  - `e41cf7f`: Fixed Windows `unused_mut`, WASI import gate, Meadowbrook starter replay digest, and slow-runner timing in `quarry.mjs`/`ferry.mjs`.
- **Homebase transfer stashes:** `f2c257097122c928b55f7002d9aa3a75b6998062` (original hitbox draft) is superseded by `ec7c312` on `main`.

**Next steps**

1. **Next slices (for Claude's morning pickup or continued autonomous execution):**
   - **Multi-Browser & Real-Internet Playtest Gate:** real-internet two-machine co-op soak + Safari 26.4 / Firefox WebTransport interop check (requires physical non-Linux devices / public HTTPS+HTTP/3 endpoint).
   - **Phase 2 3D M7–M9** (when Matthew directs resuming 3D) or **Lean Graphics API** (only after Matthew decides on Peter's research per `#2313`/`#2314`).
   - **All software-verifiable items in Expanded 2D are complete. The Networking Foundation (Slices 1–11) is not:** browser-to-server play is still open (see Current owner above and [Known gaps](networking.md#known-gaps)). The earlier tallies were (`1,049/1,049` mesh3d workspace tests, `25/25` `engine_net` WASI, `36/36` `engine_net --features quic`, `19/19` hosted Chromium WebGPU + WebGL2 examples including `coop_relay` + `webtransport_fallback.mjs`, hosted `CI` 6/6 GREEN across Linux/Windows/macOS/Mesa/WASI/QUIC/`cargo-deny`, hosted `Patina download` 3/3 OS GREEN).
   - Preserve all standing hard rules (WebGPU primary + WebGL2 fallback, no GUI-only features, pointer-width clean, preserve 3D M2–M6 builds/tests, `CARGO_INCREMENTAL=0`, run `python3 tools/cleanup_build_junk.py` before every push, check `cargo-deny` whenever adding new crates) and stop cleanly around ~3% weekly usage for Claude's morning handoff.

**Completed at transfer (`08ede47`).** `a741281` gates four real games on desktop and two Chromium backends. `87e875c` shares the Navigation Town map, gate and ladder with a 360-tick reproducible playtest. `92f802f` implements the empty-project command in Studio, MCP and Rust. Local receipts include `target/performance-exact.log`, `target/performance-frame-proof.log`, `target/town-bot-exact.log`, `target/project-create-webgpu.log`, `target/project-create-webgl2.log` and `target/empty-project-exact.log`.

## In progress

_Historical, as above._

- **First-hour sprite authoring.** `7571610`, `2a18bc8` and `842f68e` add native Aseprite parsing, PNG recipes and stable-handle runtime loading/reimport. The native/WASI corpus checks 38 file and composition cases. The playable Aseprite desk exercises indexed palette switching, separate PNG frame downloads and desktop hot reload. `603e0a2` adds the shared Studio/MCP import editor. The exact staged tree passed 22 real stdio tests, Studio import, full mesh3d workspace tests and both Mesa suites. `b0b7738` streams embedded or linked tiles into live World2d tilemaps. `844936e` places both types on an empty scene and exports it from Studio, MCP or the SDK. The extracted Linux player verified source digests. Native Studio and both Chromium backends matched the reference pixels, including the complete 1,024-pixel tile layer. `453053d` and `4480702` add the deterministic animation-state graph, actual player bindings and its Studio/MCP editor. Native/WASI matched a 6,000-tick digest. Native and both browser backends raised the courier flag and fired its event once. Empty project creation is verified. The complete Sprite Editor remains open.
- **Player feel.** `862df85` implements bar-synchronized stem changes, stingers, wall occlusion, cave echo, weather and surfaced footsteps. Echo Quarry passed both Chromium backends, including live WebAudio peaks above 0.41, authored cave mix and blocked raycasts. Listen on physical playback equipment for the final mix. Signal Ferry now drives independent launches from a keyboard and two simulated standard gamepads on Chromium WebGPU and WebGL2. `3716929` passed 27 input tests, two camera/script tests, strict native/wasm Clippy, both Mesa suites and the full mesh3d workspace. Native controller motors and their feel still need a hardware session. `aa825ca` adds optional Rapier2D, with a 67-body native/WASI golden over 6,000 ticks, four solver integration tests, exact-source workspace with mesh3d and both Mesa suites. The depot delivered a crate on native Vulkan and both browser backends. Its optional solver adds 363,596 Brotli bytes. Matthew owns the decision to expand it beyond boxes, circles and hinges.
- **Surface materials.** `640ef18` adds sprite and selected tile surface shaders. Native Vulkan and GL verified lit neutral pixels, indexed palettes, original caster masks, invalid shader recovery and retirement after the last owner. Both browsers matched eight pixel probes in each of four states, including fractional alpha.
- **2D-F diagnostics.** `b3f326e` records local Rust panics with a bounded journal and explicit save/settings policy. The real subprocess test recovered tick 3,673, including rollover, and recovered tick 59 from an interruption during tick 60. Studio and MCP inspect the local bundle. Core debugger on WASI remains blocked by its existing windowing dependency. Four-game frame-budget gates passed all 12 local captures. Review [the measurements and reproduction steps](frame-budgets.md) and the hosted workflow. The Navigation Town bot uses the playable town’s map and character path. Its 360-tick native/WASI digest is `d51ca8ef4c335bd0c0c427de4c9614c3305de767900cada5a3a06206d3d42d02`. Its deliberately jammed gate reports failure at tick 278. The empty project path also passed the local UI and browser export proof.
- **Networking.** Accepted owner order #2266. Read the December 10 networking security plan and supporting research with the brief. Preserve speed budgets, independent transport/mode/hosting, built-in presets and custom public implementations. An isolated localhost QUIC/WebTransport risk probe may proceed alongside current work. Foundation and later game modes follow expanded 2D. No networking feature is marked shipped.
- **Next implementation.** Superseded by the Current owner section above. Expanded 2D items are landed; browser-to-server networking was not then (it has since landed), and hosted `2D frame budgets` was red; next work awaits Matthew's direction (real-internet / multi-browser playtest, Phase 2 3D M7–M9, or Lean Graphics API decision per `#2313`/`#2314`) or additional gameplay polish/SDK packaging tasks.

## Done and verified

- Preview 1 at `fa0551e` is public. All six files downloaded and all three archive hashes matched. The extracted Linux SDK ran Studio headless, verified the 60-tick starter replay, answered MCP and produced a 680.7 KiB Brotli web game. All three hosted operating systems verified extraction, replay and export. Local receipts are in `target/preview-downloads/verified.json` and `target/preview-public-proof.log`. [Release](https://github.com/mclol0/Patina-Engine/releases/tag/v0.1.0-preview.1) · [Publication](https://github.com/mclol0/Patina-Engine/actions/runs/48673524126).

- `544d124` and `980d4ea` integrate shaped world and retained UI text, MSDF/raster caches, named font fallback, AccessKit, ARIA, IME, focus and assist preferences. Both Chromium backends exercised English/Japanese/Arabic at 100% and 200% and read the Harbor captions. A real AT-SPI client navigated Harbor and read its dialogue. Native HarfBuzz supplied an independent glyph oracle. The staged source passed the mesh3d workspace tests, strict native and browser Clippy, Mesa and all-feature license/source/bans checks. Physical screen-reader output and controller feel are still manual gates.

- `4485035` adds scrubbable 2D cinematics, scene bindings and shared Studio/MCP sampling. Gate Intro exercises a 30-second floodgate encounter. WASI matches the native timeline digest. Both Chromium backends reproduced the same two sampled states, and the sample emitted audible WebAudio. The exact staged source passed workspace tests with mesh3d, Mesa Vulkan/GL, targeted engine bindings and native/wasm Clippy.

- `46826c0` and `3a061f7` implement terrain masks, weighted tile variants, refresh of collision and navigation, and shared undoable painting. Chromium WebGPU and WebGL2 players painted a wall, took a detour and crossed the reopened route. All 256 neighbour masks and the native/WASI digest passed.
- `a54dbf7` integrates fixed-step NPC decisions and perception with shared inspection. The 1,500-tick Town Day replay matched native/WASI. Both Chromium backends rendered selectable NPCs.
- `6d151d8`, `8139d34` and `8dba7ba` ship game-authored WGSL post effects, typed bindings, warm-up, retention of the last valid shader and shared Studio/MCP material editing. Saltworks runs water, heat and damage effects on WebGPU/WebGL2. Native Vulkan and GL read back the authored shader. The exact staged authoring source passed mesh3d workspace tests, both Mesa suites, strict Clippy and dependency policy checks. Receipts in `target/material-authoring-staged.log` and `target/material-proof`.

- `55a9cc5` includes the save CLI and linked SDK guides. `b74458b` shortened the README and consolidated the size table. The older release package at `1f72151` passed the isolated Linux download/replay/export and both hosted Linux and macOS packager jobs.
- `85fbd8a`, `1f19b64` integrated scene/LDtk navigation, stable scene identity and streamed entity deltas with the engine, Studio and MCP. The exact combined source passed native workspace tests with mesh3d, both Mesa backends, strict Clippy, feature-enabled area/tile integration tests and WASI scene tests. Chromium persisted a moved ranger through page reload. Desktop import preserved the 62,095-byte snapshot and screenshot (SHA-256 `82064360f5b4230346759cc2af784bc4c831e7c66fb375764e6e9a9150b40ff6`).
- `730c460` gives WebGPU adapter limits and its own quality selection. Chromium 159 on Dawn Vulkan/SwiftShader and explicit ANGLE WebGL2 presented the same six pixel probes in each of three World2d modes. The browser CI archives six PNGs and two adapter records. Strict native/wasm Clippy, the mesh3d workspace and both Mesa readbacks passed.
- `5fb121d` weighted paths, shared flow fields and physics steering. Two hundred agents matched native/WASI golden `c05e24206ae905496da208bf48ff706bde81abfa0e208f808f332aaa08fa07ae`. `35db9c6` fixed-step profiling and the headless bot matched across both targets. `6140470` native/IndexedDB save slots passed interrupted-process, bounded recovery and portable golden tests.
- Prior batches delivered localization `963b889`, fixed-tick tweens `44d9361`, shared command host `5f1b563` and the original standalone 2D systems through `14cb081`. The original 2D batch passed 769 native tests with mesh3d and 161 WASI tests.

## Blocked

Representative mobile and 1080p lighting timings need physical GPU hardware. Windows video capture needs a Media Foundation encoder and latency measurements. Verifying an external game replay requires the adopting project.

## Verification

From the repo root export `PATH="$HOME/.cargo/bin:$PATH"` and `CARGO_TARGET_DIR="$PWD/target"`. Reuse this target directory. Run formatting and strict Clippy on touched crates, then `cargo test --locked --workspace --features engine/mesh3d`. Match the native Mesa Vulkan and GL regression steps and Wasmtime commands in CI. For new browser gates use the pinned Playwright version and commands in `.github/workflows/browser-2d.yml`. Run `cargo xtask size-report --release` for new web acceptance scenes. Ignored local receipts include `target/scene-authoring-staged.log`, `target/webgpu-primary-regression.log`, `target/browser-2d-evidence` and `target/terrain-paint.log`.
