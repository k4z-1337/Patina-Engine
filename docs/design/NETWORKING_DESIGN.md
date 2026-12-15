# Engine networking design (2026-11-30)

| | |
|---|---|
| **Status** | DRAFT v2 for Carbon (2026-11-30): v1 plus two reviews (netcode correctness; coverage and modularity). Every change is listed in the "Review log" at the end. This is the spec Carbon implements. |
| **Owner's requirement (verbatim)** | "yes...like FPS game if we wanted or MMO if  we wanted... SHARDING style if we wanted for truly  big MMO type games it needs to be flexible and modular" |
| **Roadmap** | Baseline WebSocket transport (`engine_net`) is shipped; sans-I/O protocol & replication phases (`N1`–`N3`) are tracked in [`TODO.md`](../../TODO.md). |
| **Basis** | Two competing proposals and three research reports (transports, netcode models, MMO sharding). The base is the layered, sans-I/O toolkit. Grafted onto it: one protocol declaration with per-component sync modes, a space runtime, end-to-end replication acks, and a handoff that moves the client's view without a pop. |
| **Naming** | In this document `net_x` is short for the package `engine_net_x` in `crates/net/x/`. The existing `engine_net` crate becomes the networking facade. |
| **Fits the engine as planned** | World model is `hecs` (ADR-0001), single-threaded schedule with the `engine_core::Stage` list in `crates/engine_core/src/app.rs`, fixed step in `engine_core::Time`, `web-time` for clocks, `cargo-deny` allowlist in `deny.toml`. `engine_net` and `engine_steam` are planned crates: they are in the workspace manifest but not yet on disk. |
| **Test tooling owner** | Per the brief's "Who does what", Codex owns the engine's test tooling. In this design that is `net_sim` (link conditioner), `net_bots`, the wire golden vectors, `net-conform` and the fuzz targets. Carbon owns everything else. The seams they share are pinned as hub decisions (section 13). |

**Summary.** Networking is a stack of small crates. Each layer talks to the one below through one narrow trait, and every protocol core is sans-I/O: bytes and a timestamp go in, bytes and events come out. That keeps cores free of sockets, threads, tokio and ECS, so they compile to wasm, run on virtual time in tests, and embed in a game's own tokio/axum server. The central seam is `Endpoint` ("send bytes on a lane to a peer, poll what arrived"). Every netcode model sits on it: RPC, state replication, prediction, lag compensation, lockstep and rollback. A game declares its messages and replicated components once in a `Protocol`, picks a strategy per space (replicated, lockstep, rollback or relay), and picks a topology (local, listen, dedicated, peer-to-peer or cluster). Moving from one process to multi-process static zones is a configuration change. A seamless grid also needs cross-entity writes near borders to go through requests; the API makes that explicit from day one (`cx.set` on an entity owned elsewhere returns `NotOwner`). Transports sit behind one trait with capability flags: WebSocket first, then WebTransport and QUIC, WebRTC, Steam Networking Sockets and raw UDP. Phase N1-core builds only what a shared-world, grid-movement, turn-based RPG needs to go online over WebSocket. N1-plus and later phases add the rest, each without changing what came before.

---

## 1. Goals, non-goals and design principles

### 1.1 Goals

1. **One stack, many game types.** FPS, fighting, RTS, co-op, live and async turn-based, MMO and sharded MMO all use the same base crates. Each type is a recipe of opt-in modules (section 2).
2. **Web and desktop parity.** Every client-facing crate builds for native and `wasm32-unknown-unknown`. A feature that cannot work on one target sits behind a cargo feature and says so.
3. **Built in stages by one engineer** (Carbon), with the test tooling built in parallel by Codex. Each phase ships working examples and passes acceptance tests before the next one starts. Traits come first; heavy implementations come when a game needs them.
4. **Embeddable.** Server crates run inside a host's tokio/axum app without owning `main()`.
5. **Interoperable.** Every layer's wire format is documented, versioned and backed by test vectors, so a server written without the engine can speak it.
6. **Secure by default.** Server authority, encryption on every transport, auth hooks, rate limits and bounded decoders.
7. **Measurable.** Per-connection stats, a network simulator on both targets, headless bots and replays from day one.

### 1.2 Non-goals

- No game rules in the engine. Battles, catches, trades, economy, quests and matchmaking rules belong to games.
- No database drivers, schemas or SQL. The engine ships persistence traits only.
- No orchestration. Kubernetes, Agones, GameLift and autoscaling policy are ops code.
- No anti-cheat logic. The engine provides hooks and evidence (logs, replays), not judgements.
- No home-made NAT traversal. Peer-to-peer uses WebRTC (ICE, TURN) or Steam.
- No voice or video.
- No dynamic cell resizing or a separate state layer (scaling levels 5 and 6, section 11.1) until load tests prove a game needs them.
- No per-component authority split across server nodes. Authority is per whole entity (BigWorld and Star Citizen single-writer rule).
- No Bevy-coupled crates. ADR-0001 chose `hecs`, so lightyear and bevy_replicon are design references only.

### 1.3 Design principles (rules for Carbon)

1. **Dependencies point down only.** No crate depends on a crate at its own layer or above. `xtask check-layers` reads `cargo metadata` and fails CI on a violation.
2. **Sans-I/O cores.** A core is a plain struct. It takes `now: NetInstant` as a parameter and never reads a clock. It has no async, no sockets, no threads and no ECS. Drivers add I/O: tokio on native, browser callbacks on wasm.
3. **One seam per layer.** Each seam trait ships with an in-memory implementation and a conformance test suite in `net_testkit`. A replacement proves itself by passing the suite.
4. **Declare once.** Messages, inputs, RPCs, events and replicated components are registered once in a `Protocol`. Its client-visible part is hashed into `wire_hash`, checked at handshake; the full server schema is hashed into `cluster_hash`, checked between server nodes (section 6.2).
5. **Server authority is the default** in every model. Client authority is an explicit opt-in per component, is part of `wire_hash`, and is logged at startup.
6. **Writes to entities owned elsewhere are explicit.** `cx.set` on an entity this node does not own returns `Err(NotOwner)`; game code then calls `cx.request`, which the `OwnerRouter` delivers to the owner, local or remote. In a non-partitioned space every entity is local, so direct writes work. Only partitioned spaces (a `StaticGrid`) need requests. Games that write cross-entity interactions as requests from the start can move to a grid without rework (section 10.4).
7. **No silent downgrades.** Every layer reports what it really delivers (effective delivery per lane, transport in use, stats).
8. **A crate must earn its place.** A crate exists only if it has its own replaceable contract or its own dependency set. Anything else is a module or a feature.
9. **Both targets for client-facing crates.** Server-only crates build natively, sit behind a `server` feature or are marked native-only, and say so in their docs.
10. **ECS-agnostic cores.** Cores use `NetId` and traits. Only `net_app` knows the `hecs` world.
11. **Documented wire formats.** Each layer has a spec file in `docs/wire/` with hex test vectors that the conformance suites decode on both targets.
12. **The engine never owns `main()`** unless the game asks for the headless runner.

---

## 2. Supported multiplayer types and the recipe for each

### 2.1 Summary

| Type | Modules (beyond `net_core`, `net_session`, `net_codec`) | Transport | Tick / send rate | Authority |
|---|---|---|---|---|
| FPS / shooter | `net_replicate` (acked delta, priority, budget, interpolation), `net_predict` (prediction, lag compensation), `net_space` | WebTransport datagrams, QUIC, Steam, UDP; WebSocket fallback | 60 Hz tick (64–128 for competitive), 30–60 Hz send | Server; own avatar owner-predicted |
| Fighting (rollback) | `net_det` (`rollback`), `net_space` (relay fallback) | WebRTC P2P, Steam P2P; relay over WT or WS | 60 fps locked, inputs every frame | Peers, deterministic |
| RTS (lockstep) | `net_det` (`lockstep`), `net_space` (relay) | Anything; a WebSocket relay is fine | 10–30 Hz sim, 100 ms turns | Relay orders commands; peers simulate |
| Co-op session | `net_replicate`, `net_predict`, `net_rpc`, `net_space` (lobby, listen host, migration) | Steam P2P, WebRTC, QUIC/WT, WS | 30–60 Hz tick, 20–30 Hz send | Host (dedicated or listen) |
| Turn-based, live | `net_rpc`, `net_space` (`RpcOnly`), optionally `net_replicate` (on change) | WebSocket | Event-driven | Server resolves every turn |
| Turn-based, async | Same, plus `net_persist` (hibernate) | WebSocket | Event-driven; days between turns | Server |
| MMO shared world | `net_replicate`, `net_interest`, `net_space` (single-node `OwnerRouter`, attached instances), `net_persist` | WebSocket first, WebTransport later | 10–30 Hz tick, 2–20 Hz per entity by tier | Server |
| Sharded MMO | All of the above plus `net_gateway`, `net_cluster` (partition, handoff, backplane, registry), `net_bots` and `net_sim` for load tests | Clients to gateways: WS/WT/QUIC/Steam. Gateway to nodes: QUIC with mTLS | As MMO | Server; one writer per entity with epoch fencing |
| Browser P2P | `net_webrtc`, then `net_det` or a browser-hosted `net_space` | WebRTC, then TURN, then server relay | Per game type above | Per game type above |

### 2.2 FPS and fast action

- **Inputs** go client to server on the unreliable Input lane. Each packet carries every unacked input (capped at 16), so a lost packet costs nothing (Overwatch, Fiedler).
- **State** goes server to client as `ReplFrame`s on the unreliable-sequenced State lane, delta-encoded against the client's last acked baseline. Discrete events (hit confirmed, explosion) go on the Events lane.
- **Own avatar** is predicted and reconciled (section 8.7). **Other entities** are interpolated about two send intervals in the past (adaptive; the `fps()` preset uses 50–200 ms inside the engine-wide 250 ms cap, section 7.4). **Projectiles** are pre-spawned by the client and matched to the server copy.
- **Hits** are validated with server-side rewind. The rewind is one-way latency plus the prediction margin plus the interpolation delay, not RTT. The default cap is 400 ms, and each reported view time is also checked against the server's own estimate for that client (section 8.8).
- **Topology:** dedicated match servers in `Match` spaces. Allocation through the `Allocator` hook.
- **Web:** WebTransport. After `ready`, the client checks that datagrams really work (section 4.3). If they do not, WebSocket, with a logged warning that the feel degrades.

### 2.3 Fighting games (rollback)

- `net_det::rollback` wraps GGRS. Defaults: input delay 2 frames, maximum prediction window 8 frames (GGRS's own default is 8; its input-delay default is 0) (https://docs.rs/ggrs/latest/ggrs/struct.SessionBuilder.html).
- Requires determinism (section 8.9 rules). `SyncTest` runs in CI on native and wasm.
- 2–4 players, P2P over WebRTC or Steam. Fallback: TURN, then a server `Relay` space. Spectators use GGRS spectator sessions.
- **Time sync.** GGRS reports when the local peer runs ahead of the others (`GgrsEvent::WaitRecommendation { skip_frames }`). `net_det` turns that into a gentle pacing change through `Time::set_fixed_step_scale` (up to −10% for a few frames) instead of a visible skip. The scale changes only pacing, never the simulated dt (section 7.2).
- **Hidden tabs.** A rollback peer never pauses on its own. When its tab is hidden it broadcasts `Hidden`, and the game's policy decides: pause everyone, AI takeover, or forfeit after a grace period (section 5.5).

### 2.4 RTS (deterministic lockstep)

- `net_det::lockstep`, server-relayed by default. Turns of 6 ticks at 60 Hz (100 ms). A state checksum every 10 turns.
- **Adaptive command delay.** Commands execute `d` turns after they are issued. The relay sets `d` from the slowest peer: `d = ceil((max_rtt + 4 × max_rttvar + retransmit_allowance) / turn_length)`, bounded to 2–8 turns, where `retransmit_allowance` is 200 ms on TCP transports and 0 on datagram transports. A new `d` takes effect only at an announced turn, so every peer switches together (the Age of Empires approach; https://gafferongames.com/post/deterministic_lockstep/). Under `bad_wifi` over a WebSocket relay this gives about 4 turns (400 ms).
- Late join and reconnect: a full snapshot plus the command log since it.
- Works over WebSocket, with the adaptive delay absorbing TCP retransmits. Over WebTransport or WebRTC, lockstep can instead send commands unreliably with redundancy (every packet repeats the unacknowledged commands), which removes the retransmit allowance. Bandwidth depends on commands, not unit count.
- Turn length stays a per-match game setting; only the delay adapts.
- Warn in docs and at startup: every peer holds the full state, so map hacks are possible.

### 2.5 Co-op and small sessions

- **Model:** replicated state with owner-predicted avatars, interpolation for the rest, and RPC for menus and actions.
- **Dedicated server:** a `Match` or `Instance` space on a server.
- **Listen server:** the host process runs `ServerSession` and the space cores. The host's own client joins through the in-memory transport. A browser tab can host over WebRTC, because the cores are sans-I/O and compile to wasm. Browser hosting is best-effort: a hidden host tab is throttled by the browser, so the host role never pauses and drives its tick from network events (section 10.6).
- **Relays:** WebRTC falls back to TURN. Steam uses SDR. The last resort is a `Relay` space on a server over WS or WT.
- **Lobbies and matchmaking:** a `Lobby` space holds a replicated member list, ready flags and RPCs. Starting a match calls `transfer` into a new `Match` space placed by the `Allocator`. Matchmaking rules stay in game code behind `Allocator`, `PlacementPolicy` and `SessionRouter` (section 10.6).
- **Host migration (listen servers only, N3):**
  1. Ordinary replicas are not enough to take over: they are filtered by interest and visibility (other players' `Vis::Owner` components such as inventories are missing), quantised and delayed. So the host streams a **backup view** to one elected backup peer. The backup view is a replication viewer that bypasses interest and visibility and sends exact (unquantised) values for every entity, plus a full snapshot every 10 s. Components marked `mirror_to_backup()` are the only `ServerOnly` state it carries.
  2. **One arbiter elects the backup holder:** the Steam lobby owner on Steam, otherwise the signaling server. It picks the connected peer with the lowest `ClientId` and announces it, so two peers can never both believe they are the backup.
  3. When the host drops, the arbiter confirms the backup holder as the new host. It promotes its backup view to `Real` at epoch + 1 and opens a listener. The others reconnect to it and re-baseline.
  4. **What is lost, documented for games:** `ServerOnly` state not marked `mirror_to_backup()`; changes in the last backup interval if the backup stream lagged; in-flight RPCs (clients retry them with their idempotency keys).
  5. The backup peer sees every player's private state. That is acceptable for co-op among friends and is why migration is opt-in. Dedicated servers avoid the problem entirely.

### 2.6 Turn-based, live

- `net_rpc`: typed requests with idempotency keys, a versioned event log per room, and resume.
- The server holds the turn state machine and turn timers in its `SpaceLogic`. Clients never compute outcomes.
- The space uses `TickPolicy::OnDemand`, so it costs nothing while idle.
- Reconnect: the client sends `(room_id, last_version)`. The server replays missing events, or sends a snapshot if the gap exceeds the log.

### 2.7 Turn-based, async

- As live, plus `hibernate`: an idle space is snapshotted to the game's `PersistenceSink` and unloaded. The next RPC reloads it.
- A player returns days later on a fresh session and resumes by `(room_id, last_version)`. Push notifications are game code.

### 2.8 MMO shared world (one process)

- Replicated `Zone` spaces, plus `Instance`, `Channel` and `Layer` spaces created by the allocator. Phases are relevancy filters, not spaces.
- `net_interest`: rooms, uniform grid, hysteresis, rate tiers, per-cell shared lists, obstacle hook. `net_replicate`: priority accumulator and a per-connection byte budget.
- Own avatar predicted. For grid games, own steps are reliable sequenced commands and remote movement is replicated as intent (section 8.12).
- Battles, shops and other instances are **attached** spaces: the avatar stays visible in the zone while the session also sees the instance (section 10.3).
- Topology `Dedicated` with the single-node `OwnerRouter` and `IdBlockSource`. The routing seams that sharding uses are already in place.
- Persistence: write-behind for bulk state, write-through for anything of value. Persistent entities carry a game-issued `StableId` (section 8.1).

### 2.9 Sharded MMO

- Gateways hold client sockets. Sim nodes own partitions of spaces. A ledger records which node writes each entity, with an epoch.
- Climb the ladder in section 11.1: static zones with save-and-load transfer first, then copies, then a static grid with ghosts and live handoff. Dynamic cells only on evidence.
- The handoff protocol (section 11.5) moves authority and the client's view without a visible pop.

### 2.10 Browser peer-to-peer

- `net_webrtc` over `matchbox_socket`, with an embeddable signaling server.
- Full mesh up to 4 peers for rollback or lockstep. A star with a browser host for co-op.
- Connection order: direct, then TURN over UDP, then TURN over TLS on 443, then a server `Relay` space over WebSocket. Plan for about 20% of sessions needing TURN: callstats.io data from January 2015 to February 2016 showed 22% of conferences used a TURN relay (https://webrtchacks.com/usage-stats/). The data is old, so size TURN capacity from the game's own metrics.
- **IP privacy.** Direct WebRTC shows each player's public IP to the other players through ICE candidates, which enables targeted DDoS. `net_webrtc` has a `relay_only` option (`RTCConfiguration.iceTransportPolicy = "relay"`), on by default for matches between strangers and off for friends or lobbies the game marks trusted. Steam P2P through SDR already hides IPs (section 12.7).

### 2.11 Spectators and delayed broadcast

- **Replicated games (FPS, MMO, co-op):** a spectator is a session with no controlled entity and a `Spectator` viewer. Its interest follows a camera anchor the game sets, and its frames are built from a delayed history (default 2 s; 30–120 s for competitive broadcast so spectators cannot ghost for a team). The delay buffer reuses the lag-compensation `History` ring for positions, so it costs one extra pipeline pass per spectator group, not per spectator. Large audiences go through a relay space that fans one stream out.
- **Rollback games:** GGRS spectator sessions, as in section 2.3.
- **Lockstep games:** spectators receive the confirmed command stream with a delay and simulate locally.
- In a cluster, a spectator's home node is the node that owns its camera anchor's partition (section 11.6).

### 2.12 Presets

Presets are ordinary functions in `engine_net::presets` that wire modules together. A game can copy a preset's body and change any part.

```rust
pub fn fps(p: &Protocol, plan: ConnectPlan) -> ClientStack {
    ClientStack::new(p, plan.prefer([Transport::Wt, Transport::Quic, Transport::Steam]).fallback(Transport::Ws))
        .require_lanes_or_warn([LaneId::STATE, LaneId::INPUT])           // warn when emulated
        .with(ClockPlugin::prediction_and_interp())
        .with(ReplicateClient::default().interp(InterpDelay::adaptive(50..=200)))   // inside the 250 ms engine cap
        .with(PredictPlugin::default().max_rollback_ticks(32).smoothing(Smoothing::ErrorDecay { half_life_ms: 80 }))
}
// Also: coop(), mmo(), mmo_grid(), turn_based(), fighting(), rts().
```

Each preset has a minimal facade feature set, and CI checks that set compiles alone and pulls in nothing else (section 3.4).

---

## 3. Architecture overview

### 3.1 Layer map

```
L7 runtime/adapters  engine_net (facade + presets) · net_app (engine plugins) · net_server (tokio runtime, axum, headless)
L6 cluster (server)  net_gateway · net_cluster (partition, ledger, handoff, ghosts, backplane, registry)
L5 world scope       net_interest · net_space · net_persist
L4 netcode models    net_replicate · net_predict (+ lag comp) · net_rpc · net_det (lockstep, rollback)
L3 data              net_codec (+ net_codec_derive)
L2 session + lanes   net_session  ── implements Endpoint
L0 transports        net_ws · net_wt · net_quic · net_webrtc · net_steam · net_udp
L0 vocabulary        net_core (types, traits, mem transport, recorder, token buckets, id blocks)
Tools (Codex)        net_sim (link conditioner) · net_testkit (harness, conformance suites) · net_bots (headless load clients)
```

Dependency picture (arrows point to dependencies; `[x]` marks an optional dependency behind feature `x`):

```
engine_net ──► net_app [client-app] ──► net_replicate, net_predict, net_rpc, net_det, net_interest (each optional) ──► net_codec ──► net_core
     │            └──► engine_core, engine_ecs (hecs)
     └──► net_server [server] ──► net_space ──► [replicate] net_replicate, [rpc] net_rpc, [interest] net_interest,
              │                     │            [persist] net_persist, [lockstep|rollback] net_det
              │   └──► [cluster] net_gateway ──► net_cluster ──► net_space, net_session
              └──► net_session ──► net_codec, net_core
transports (net_ws, net_wt, net_quic, net_webrtc, net_steam, net_udp) ──► net_core only
net_steam ──► engine_steam (shares the Steamworks client)
net_sim ──► net_core only; net_testkit, net_bots ──► everything they test
```

- `net_space` defines the `OwnerRouter` trait and ships its single-node implementation. `net_cluster` implements it for clusters, so there is no cycle between them.
- An RPC-only turn-based server compiles `net_core`, `net_codec`, `net_session`, `net_ws`, `net_rpc`, `net_space` (feature `rpc`) and `net_server`. It compiles no replication, interest, GGRS, gateway, `hecs` or `engine_core`.

### 3.2 Crates

| Crate | Job | Targets | First phase |
|---|---|---|---|
| `net_core` | Vocabulary (`Tick`, `NetInstant`, `PeerId`, `NetId`, `StableId`, `LaneId`, `Delivery`, `Caps`, `ConnStats`). Traits `Connection`, `Connector`, `Listener`, `Endpoint`, `NetModel`, `Outbox`, `IdBlockSource`, `WinnerStore`. Data structures shared by all models: `History<T>`, `InputBuffer<I>`, wrapping sequence maths, ack bitfields, token buckets, `ClientIpSource`. Modules `mem` (in-memory transport) and `record` (frame recorder and `ReplayConnection`). No I/O dependencies. | both | N1-core (`record` in N1-plus) |
| `net_codec` | `Protocol` registry (kinds, stable names, per-kind extension map, `HashContributor`, `wire_hash` and `cluster_hash`), postcard bridge with depth and length limits, decoder limits. Later: `BitWriter`/`BitReader`, varints, quantisation, `NetSerialize`/`NetDelta`, schema export. | both | N1-core (registry, postcard), N1-plus (bit packing, schema export) |
| `net_codec_derive` | `#[derive(Net)]` proc macro: stable name and canonical field list in N1-core; bit-packing attributes later. | both | N1-core, N1-plus |
| `net_session` | Lanes (`Lanes<C>`: sequence numbers, acks, resends, ordering, fragmentation, coalescing for game lanes, drop reports), handshake, auth request/resolve, keepalive, reconnect, resume tokens and the `SessionStore` trait, clock sync, `ClientSession`, multi-listener `ServerSession`. Implements `Endpoint`. | both | N1-core (stream mode), N2 (datagram mode) |
| `net_ws` | WebSocket client (`web-sys` on wasm, `tokio-tungstenite` on native), native server listener, `axum` adapter feature. | both / server | N1-core |
| `net_wt` | Browser WebTransport client and native server. The server uses `web-transport-proto` on the shared Quinn endpoint. | both / server | N2 |
| `net_quic` | Native QUIC on `quinn`: client, server, and one shared UDP endpoint that routes by ALPN to raw QUIC or to `net_wt`. | native | N2 |
| `net_webrtc` | P2P sockets through `matchbox_socket` (wasm and native), `signal-server` feature, TURN configuration. | both / server | N3 |
| `net_steam` | Steam Networking Sockets: P2P, SDR, lanes, auth tickets. Uses the client from `engine_steam`. | desktop | N4 |
| `net_udp` | netcode-style UDP: connect tokens, challenge, AEAD. | native | N6 |
| `net_replicate` | Server-authoritative replication: record store, authority, dirty tracking, filter → prioritise → serialise pipeline (pull model), priority accumulator, byte budgets, acked baselines, end-to-end acks, views, spawn ordering, input and command streams with `last_processed_input`. Client: apply modes and interpolation buffers. | both | N1-core (minimal, postcard), N2 (full) |
| `net_predict` | Client prediction and reconciliation, error smoothing, pre-spawn matching. Module `lagcomp` (feature): server hitbox history, rewind queries, view-time validation, cap and audit log. | both | N2 |
| `net_rpc` | Typed request/response, idempotency keys, timeouts, server events, versioned room event log, resume. | both | N1-core |
| `net_det` | Determinism kit (fixed-point types and fixed-point trig, `DetRng`, ordered collections, state hasher with NaN canonicalisation), `lockstep` and `rollback` (GGRS) features, `RollbackId` and entity remapping, SyncTest harness, desync reports. | both | N3 |
| `net_interest` | `SpatialIndex` (uniform grid, `glam::Vec3`-ready), rooms, relevancy policies, phase masks, hysteresis, rate tiers, per-cell shared lists. Implements `ReplFilter` and `Prioritiser`. | both | N1-core (rooms, grid, hysteresis), N1-plus (tiers, shared lists) |
| `net_space` | Spaces (lobby, zone, instance, channel, layer, match, relay): lifecycle, `Strategy` (variants behind features), `TickPolicy`, capacity, overload policy, primary and attached views, transfer, hibernate, host models, migration, `OwnerRouter` trait and single-node router. Sans-I/O. | both | N1-core (zones, instances, attach, transfer), N1-plus (lobby, hibernate) |
| `net_persist` | Traits only: `PersistenceSink`, `WriteThrough`, `EventJournal`, `RoomStore`; dirty sets, flush scheduler, multi-entity epoch fences. No database drivers, no dependencies. | both | N1-plus |
| `net_cluster` | `PartitionMap` (`StaticZones`, `StaticGrid`), `AuthorityLedger`, cluster `OwnerRouter`, handoff state machine, ghost publisher, `Backplane` (`InProcess`; `Direct` QUIC+mTLS behind feature `quic`), `NodeRegistry` with lease self-fencing, `Allocator`, `PlacementPolicy`, entity snapshot codec. | native (traits build on both) | N1-plus (in-memory ledger and registry), N5 |
| `net_gateway` | Session table, pre-auth limits, routing by route key and `(NetId, epoch)`, reroute, resume through a shared `SessionStore`, in-order opaque downstream forwarding, budget reports to sims. A library, never a `main()`. | native | N5 |
| `net_server` | Runs spaces on the host's tokio runtime: `NetServer` builder, `NetHandle` (readiness, shutdown and drain, adopt), `SpaceLogic`/`SpaceCx`, listeners, `axum` feature, `headless` runner, optional `cluster` feature that pulls in `net_gateway`. | native | N1-core (embedded), N1-plus (headless) |
| `net_app` | Engine plugins: `NetClientPlugin`, `NetHostPlugin` (listen and browser hosts), `NetId` ↔ `hecs::Entity` map per view, schedules, prediction and rollback schedules, `WinnerStore` on `engine_core::LocalStorage`, `debug` feature panel for `engine_debug`. | both | N1-core |
| `engine_net` | Facade: features, re-exports, presets. | both | N1-core |
| `net_sim` | Link conditioner `Conditioned<C: Connection>` and network profiles (section 13.1). Used by tests, bots and the debug panel; never in release builds. Owned by Codex. | both | N1-core (basic), N1-plus (all profiles) |
| `net_testkit` | Conformance suites per seam, `Harness` (server plus N clients in one process on virtual time), wire test-vector runner. Harness owned by Carbon; vectors and runner owned by Codex. | both | N1-core (harness, suites), N1-plus (vectors) |
| `net_bots` | Headless client harness (the real client stack, no renderer), `BotBrain` trait, load scenarios, shared-runtime driver. Owned by Codex. | native | N1-core (basic), N1-plus, N5 |

That is 25 crates. N1-core needs 12 from Carbon plus `net_sim`, `net_testkit` and basic `net_bots` from Codex, and several of those ship only a slice in N1-core (section 17.2). The N1-core transport set is WebSocket only.

### 3.3 How models compose on one session

```rust
// net_core: the seam every model uses. net_session implements it; so can a game, a gateway link or a test.
pub trait Endpoint {
    fn local(&self) -> PeerId;
    fn send(&mut self, to: PeerId, lane: LaneId, route: RouteKey, msg: Bytes) -> Result<(), SendError>; // Backpressure | Closed | NoSuchPeer
    // RouteKey names the space or room a message belongs to (0 = the session's primary space); gateways route on it.
    fn poll(&mut self) -> Option<EndpointEvent>;   // PeerJoined{peer, identity} | Msg{from, lane, route, msg} | PeerLeft{peer, reason}
    fn stats(&self, peer: PeerId) -> Option<ConnStats>;
    fn disconnect(&mut self, peer: PeerId, reason: CloseReason);
}

// Every L4 model has the same shape, so several models share one Endpoint.
pub trait NetModel {
    fn lanes(&self) -> &[LaneConfig];                                   // claimed lanes, declared in the Protocol
    fn on_peer(&mut self, ev: &PeerEvent, now: NetInstant);
    fn on_message(&mut self, from: PeerId, lane: LaneId, route: RouteKey, msg: &[u8], now: NetInstant) -> Result<(), ModelError>;
    fn flush(&mut self, now: NetInstant, out: &mut dyn Outbox);         // emits (peer, lane, bytes)
}
```

A `Router` in `net_core` sends each incoming lane to the model that claimed it. Two models claiming one lane is an error when the `Router` is constructed (at startup, not at compile time). One session therefore carries control, RPC, replication, inputs and game-defined lanes side by side. (`EndpointEvent` is the event enum; `NetEvent` is the trait that replicated game events implement, section 10.4.)

### 3.4 Feature flags

The facade `engine_net` exposes one feature per optional piece. The default set is empty, so a game that does not network pays nothing.

| Facade feature | Pulls in | Targets |
|---|---|---|
| `net-core` | `net_core`, `net_codec`, `net_session` | both |
| `net-client-app` | `net-core` plus `net_app` (and with it `hecs` and `engine_core`) | both |
| `net` | alias for `net-client-app`; kept because the facade already uses this name | both |
| `net-ws` / `net-wt` / `net-quic` / `net-webrtc` / `net-steam` / `net-udp` | the transport crate | per crate |
| `net-rpc` / `net-replicate` / `net-predict` / `net-lagcomp` / `net-lockstep` / `net-rollback` / `net-interest` | the model crate or module, and the matching optional feature of `net_space` | both |
| `net-space` / `net-persist` | world-scope crates | both |
| `net-server` | `net_server` with listeners for the enabled transports; no client code | native |
| `net-axum` | `net_server/axum`, `net_ws/axum` | native |
| `net-cluster` / `net-gateway` | cluster crates (`net-cluster-quic` for the `Direct` backplane); enables `net_server/cluster` and `Topology::Cluster` | native |
| `net-signal-server` | `net_webrtc/signal-server` | native |
| `net-debug` | `net_app/debug` (egui panel through `engine_debug`) | both, never in release |
| `net-sim` / `net-bots` | `net_sim` / `net_bots` | both / native |

Per-crate features follow the same names (`server`, `axum`, `cluster`, `lagcomp`, `lockstep`, `rollback`, `replicate`, `rpc`, `interest`, `persist`, `quic`, `signal-server`, `debug`). `Strategy` variants and `Topology::Cluster` exist only when their feature is on (both enums are `#[non_exhaustive]`).

**CI guards for modularity.** `ci.yml` already checks a minimal feature set for sprites and audio. Add a `cargo check` job per recipe's minimal facade feature set (RPC-only server, lockstep relay, `mmo_grid()` client, `fps()` client, cluster node), plus `cargo tree` assertions: no `ggrs` or `hecs` in the RPC-only server set, no `net_gateway` without `net-cluster`, no `net_app` in any server-only set.

### 3.5 What the rest of the engine must provide

These small changes belong to other engine crates. Carbon makes them in the phase shown (N0 items before N1-core starts).

| Change | Crate | Needed by | Phase |
|---|---|---|---|
| Entities can be created and removed at any time by network messages; stable network IDs map to local entities (request #3a). Network-spawned entities are not scene-owned, so `SceneStack` cleanup (ADR-0001) does not despawn them (section 10.3). | `engine_ecs`, `engine_core` | `net_app` | N0 |
| Two new stages, `FixedPreUpdate` and `FixedPostUpdate`, run immediately before and after `FixedUpdate` inside each fixed step. The `Stage` enum in `app.rs` has neither yet, and stages have no ordering inside them, so labels inside `FixedUpdate` would not do. | `engine_core` | `net_app` (section 8.11) | N0 |
| `App::headless()`: no window, renderer or audio; same plugins and schedule. | `engine_core` | `net_server::headless`, `net_bots` | N1-plus |
| `Time::set_fixed_hz(f64)`: change the fixed step after construction (today only `Time::new(fixed_hz)` sets it). Used only on entry to predicted, rollback and lockstep spaces (section 7.2). | `engine_core` | `net_app` | N2 |
| A named sub-schedule that can run N times inside one `FixedUpdate` (prediction replay, rollback resimulation). | `engine_core` | `net_predict`, `net_det` | N2 |
| `Time::set_fixed_step_scale(f32)`, clamped to 0.90–1.10. **Pacing only:** it changes how fast the wall-clock accumulator releases fixed steps; `fixed_delta_secs()` and the dt every system sees stay the nominal tick dt. | `engine_core` | `net_session::clock`, `net_det` | N2 |
| `Time` can be driven by an external tick counter (the server tick) for deterministic modes. | `engine_core` | `net_det` | N3 |
| `engine_steam` exposes its Steamworks client and callback pump to other crates. | `engine_steam` | `net_steam` | N4 |

An ADR records the change from `ARCHITECTURE.md`'s current plan for `engine_net` (a synchronous `tungstenite` worker thread on desktop) to a tokio current-thread network thread (section 4.8), and the addition of `tokio-tungstenite` next to the `tungstenite = 0.30` already in the workspace manifest.

---

## 4. Transport layer

### 4.1 The trait

Transports expose what they natively offer: a few streams and maybe datagrams. They know nothing about lanes. `net_session::Lanes` maps engine lanes onto them.

```rust
// net_core
pub struct NetInstant(pub u64);                 // microseconds from the driver's clock (web-time on both targets)
pub enum RawChan { Stream(u8), Datagram }       // what a transport natively offers

pub trait Connection: MaybeSend {              // poll-based, non-async; drained from the fixed tick
    fn caps(&self) -> Caps;
    fn max_datagram(&self) -> Option<usize>;    // WT maxDatagramSize, QUIC path MTU; None if no datagrams
    fn send(&mut self, ch: RawChan, data: Bytes) -> Result<(), SendError>; // SendError::Backpressure | Closed
    fn poll(&mut self, now: NetInstant) -> Option<ConnEvent>;            // Opened | Data{ch, data} | Closed{reason}
    fn stats(&self) -> LinkStats;               // transport-native numbers when available (quinn path stats, Steam status)
    fn close(&mut self, reason: CloseReason);
}
pub trait Connector: MaybeSend {               // returns at once in the Connecting state; Opened arrives via poll
    fn connect(&mut self, target: &Target, now: NetInstant) -> Result<Box<dyn Connection>, ConnectError>;
}
pub trait Listener: MaybeSend { fn poll_accept(&mut self) -> Option<Incoming>; }
pub struct Incoming { pub conn: Box<dyn Connection>, pub info: PeerInfo }
pub struct PeerInfo { pub addr: Option<IpAddr>, pub origin: Option<String>, pub transport: TransportKind }

#[cfg(not(target_arch = "wasm32"))] pub trait MaybeSend: Send {}   // web-sys handles are !Send
#[cfg(target_arch = "wasm32")]      pub trait MaybeSend {}
// MaybeSync follows the same pattern (Sync on native, nothing on wasm).
#[cfg(not(target_arch = "wasm32"))] pub type MaybeBoxFuture<'a, T> = futures::future::BoxFuture<'a, T>;
#[cfg(target_arch = "wasm32")]      pub type MaybeBoxFuture<'a, T> = futures::future::LocalBoxFuture<'a, T>;
```

`bytes::Bytes` is the buffer type everywhere, so frames move between layers without copies. Every trait that a browser host may implement (`Authenticator`, `SpaceLogic`, `defer` futures) uses `MaybeSend` and `MaybeBoxFuture`, so it can hold `!Send` `web-sys` futures on wasm.

`PeerInfo.addr` is the real client address, derived by the listener through `ClientIpSource` (section 12.4). Behind a proxy it is never the proxy's address.

### 4.2 Capability flags

```rust
bitflags::bitflags! {
    pub struct Caps: u32 {
        const RELIABLE_ORDERED   = 1 << 0;  // at least one reliable ordered stream
        const RELIABLE_UNORDERED = 1 << 1;  // independent reliable streams or unordered reliable channel
        const UNRELIABLE         = 1 << 2;  // real datagrams
        const INDEPENDENT_STREAMS= 1 << 3;  // no head-of-line blocking across streams
        const ENCRYPTED          = 1 << 4;
        const CAN_LISTEN         = 1 << 5;  // false for every browser transport except WebRTC
        const PEER_TO_PEER       = 1 << 6;
        const MIGRATION          = 1 << 7;  // QUIC connection migration
        const NATIVE_FRAGMENTS   = 1 << 8;  // transport reassembles large messages (Steam)
    }
}
pub enum Delivery { ReliableOrdered, ReliableUnordered, UnreliableSequenced, Unreliable }
pub enum Fallback { Emulate, Refuse }
pub struct Effective { pub delivery: Delivery, pub emulated: bool, pub coalesced: bool }
```

`UnreliableSequenced` is always the engine's own sequence number over an unreliable channel. No transport offers it natively.

### 4.3 The transports

| Transport | Crate | Browser | Desktop | Can listen | Native delivery | Encryption | Ships |
|---|---|---|---|---|---|---|---|
| WebSocket | `net_ws` | All current browsers | yes | server only | reliable ordered only | TLS (`wss://`) | N1-core |
| WebTransport | `net_wt` | Chrome 97+, Edge 98+, Firefox 114+, Safari and iOS 26.4+, Android Chrome and Firefox; about 92% of global usage (https://caniuse.com/webtransport) | yes (native client) | server only | independent reliable streams plus datagrams | TLS 1.3 (QUIC) | N2 |
| QUIC | `net_quic` | no (browsers reach QUIC only through WT) | yes | yes | independent streams plus datagrams (RFC 9221) | TLS 1.3 | N2 |
| WebRTC data channels | `net_webrtc` | All current browsers | yes | yes (P2P) | reliable/unreliable, ordered/unordered per channel | DTLS | N3 |
| Steam Networking Sockets | `net_steam` | no | Steam builds, Steam Deck | yes | reliable and unreliable messages, lanes, fragmentation | AES-GCM-256 | N4 |
| Raw UDP | `net_udp` | no | yes | yes | datagrams only | AEAD with connect tokens | N6 |

Notes per transport:

- **WebSocket.** One TCP stream, so total head-of-line blocking under loss. The browser API cannot set headers, so auth goes in the first message, never the URL. Browsers block `ws://` from `https://` pages, and self-signed certificates do not work for WS in browsers. The native client refuses `ws://` to non-loopback hosts unless the `insecure-dev` feature is on, which release builds forbid. The server sets `TCP_NODELAY`. Back-pressure on the web uses `bufferedAmount`.
- **WebTransport.** Still a W3C Working Draft over an IETF draft protocol, so pin crate versions and test every browser in CI. Pass `requireUnreliable: true` when the game needs datagrams, but do not rely on it: Firefox (114+) and Safari (26.4+) honour it, Chrome does not implement the option (Chrome only speaks HTTP/3, so it always has datagrams). After `ready`, read `transport.reliability` (`"supports-unreliable"` or `"reliable-only"`; Chrome 157+, Firefox 114+, Safari 26.4+ per MDN's browser-compat-data, https://raw.githubusercontent.com/mdn/browser-compat-data/main/api/WebTransport.json) to set `Effective`. Where `reliability` is missing, send one datagram `Ping` and treat datagrams as available only when its `Pong` arrives. The QUIC 1,200-byte minimum applies to the whole UDP payload; after the QUIC header, the AEAD tag and the WebTransport stream-ID prefix, the usable DATAGRAM payload is smaller (RFC 9221, https://www.rfc-editor.org/rfc/rfc9221). Default the datagram budget to 1,100 bytes and always read `maxDatagramSize` (web) or quinn's `Connection::max_datagram_size()` (native). On wasm, `web-sys` WebTransport needs `--cfg=web_sys_unstable_apis` in `.cargo/config.toml` for the wasm target, and `web-sys` may lag new members such as `reliability` and `getStats`, so `net_wt` adds hand-written `wasm-bindgen` externs for those.
- **QUIC.** The native server advertises `patina-1` for game traffic. With WebTransport enabled the same Quinn endpoint also advertises `h3` on that UDP port. The negotiated ALPN routes browsers to the HTTP/3 WebTransport handshake. The client and server disable 0-RTT to prevent replay of early game traffic.
- **WebRTC.** The only browser-to-browser path and the only way a browser can host. Setup is slow (signaling, ICE, DTLS, SCTP). Keep messages small: large messages block other channels without SCTP interleaving. Use `negotiated: true` channels with fixed IDs. Support `relay_only` (`iceTransportPolicy: "relay"`, https://developer.mozilla.org/en-US/docs/Web/API/RTCPeerConnection/RTCPeerConnection) to hide player IPs. `matchbox_socket` 0.15's `WebRtcSocketBuilder` has no ICE transport policy setting (only `ice_server`), so `net_webrtc` needs an upstream PR or a pinned patch (section 16).
- **Steam.** Needs Steam running. SDR hides server IPs and absorbs DDoS. The open-source GameNetworkingSockets has no SDR, so use the `steamworks` crate (https://partner.steamgames.com/doc/features/multiplayer/steamdatagramrelay). `steamworks` 0.13 wraps lanes, P2P and hosted dedicated listen sockets, but its `networking_sockets` module shows no relay-ticket calls (such as `ReceivedRelayAuthTicket`). The game-coordinator ticket flow for SDR dedicated servers will likely need raw `steamworks-sys` bindings; confirm at N4 kickoff.
- **Raw UDP.** We must add everything: connect tokens fetched over HTTPS, challenge/response, AEAD (`chacha20poly1305`), replay protection and small replies. Optional, because QUIC covers most of the same need.

### 4.4 Lane mapping per transport

| Transport | Reliable ordered lanes | Reliable unordered lanes | Unreliable and sequenced lanes |
|---|---|---|---|
| WebSocket | all lanes in one binary message per packet (stream mode) | stays ordered (emulated) | reliable and ordered (emulated). Input and ack messages use latest-wins coalescing, which is safe because each one supersedes the last. State frames are never coalesced (section 6.5). |
| WebTransport / QUIC | one bidirectional stream per lane, opened by the client; first byte is the lane ID | one unidirectional stream per message batch, at most 16 in flight per peer (quinn `max_concurrent_uni_streams`, section 6.7) | datagrams with the L1 datagram header |
| WebRTC | negotiated channel 0: ordered, reliable | channel 1: unordered, reliable | channel 2: `ordered: false, maxRetransmits: 0`, datagram header |
| Steam | Steam reliable messages on a Steam lane per engine lane | Steam reliable messages (ordered per Steam lane) | Steam unreliable messages with the datagram header |
| UDP | datagram mode with engine resends | datagram mode with engine resends | datagram mode |

When a lane's delivery is missing, its `Fallback` decides: `Emulate` (default) maps it as above and reports `Effective { emulated: true, .. }`; `Refuse` fails the connection with `LaneError::Unsupported`, so the `ConnectPlan` tries the next transport or the game is told.

### 4.5 Ship order

1. **N1-core:** WebSocket (client on both targets, server listener, axum adapter), the in-memory transport and the basic link conditioner. Enough for the first game: tile movement, battles, trading and chat are all reliable ordered.
2. **N2:** WebTransport and native QUIC on one UDP port. Unlocks FPS and fast MMO movement on about 92% of browsers and all desktops.
3. **N3:** WebRTC through matchbox. Browser P2P, browser hosts, rollback.
4. **N4:** Steam Networking Sockets. Steam launch, SDR.
5. **N6 (optional):** raw UDP; a `str0m`-based server WebRTC endpoint for browsers without WebTransport.

### 4.6 Fallbacks: `ConnectPlan`

```rust
let plan = ConnectPlan::new()
    .try_first(Target::wt("https://play.example.net:443/play").require_unreliable(true), Duration::from_millis(2500))
    .then(Target::ws("wss://play.example.net/play"), Duration::from_secs(5))
    .remember_winner(true);   // per server host, for 24 h, through a WinnerStore
```

`WinnerStore` is a two-method trait in `net_core` (`get(host)`, `put(host, transport, expiry)`). `net_app` implements it on `engine_core::LocalStorage`, so `net_session` does not depend on `engine_core`. Without a store, nothing is remembered.

| Platform | Default order |
|---|---|
| Browser, client-server, reliable only | `wss://` on 443 |
| Browser, client-server, fast action | WebTransport (`requireUnreliable`, then the datagram check in section 4.3), then WebSocket after 2.5 s or a failure |
| Browser P2P | WebRTC direct, then TURN UDP, then TURN TLS/443, then server `Relay` space over WebSocket |
| Desktop, not Steam | QUIC (`patina-1`), then WebSocket on 443 |
| Desktop or Steam Deck, Steam build | Steam (SDR, or P2P for listen servers), then QUIC, then WebSocket; the game sets the order |
| Server | All enabled listeners at once, feeding one `ServerSession` and one `PeerId` space |

The winner is remembered so the next launch does not wait 2.5 s. A remembered fallback is retried in the background once per session, so a network that unblocks UDP gets the better transport.

### 4.7 Encryption and certificates

| Transport | Encryption | Certificates |
|---|---|---|
| WebSocket | TLS 1.2+/1.3, terminated in rustls or at an L7 proxy | Web PKI certificate on a DNS name |
| WebTransport | TLS 1.3 | Web PKI certificate, or `serverCertificateHashes` for short-lived match servers: ECDSA P-256 (never RSA), valid at most 14 days, hash handed out by the game's HTTPS matchmaker. Test against the game's Content Security Policy. |
| QUIC (desktop) | TLS 1.3 with `X25519MLKEM768` preferred and `X25519` fallback | The client requires a SHA-256 leaf certificate pin today. Web PKI verification through the OS trust store is planned for production endpoints. |
| WebRTC | DTLS 1.2+ | Self-signed per peer; fingerprint in the signaled SDP |
| Steam | AES-GCM-256, Curve25519 key exchange | Steam-managed; SDR server certs from the game coordinator |
| UDP | AEAD (XChaCha20-Poly1305) | Keys from connect tokens sealed by the backend |
| Server to server | QUIC with mutual TLS | Private CA owned by ops |
| In-memory | none | tests and in-process hosts only |

The native `engine_net` feature `quic` enables Quinn's `rustls-aws-lc-rs` with default features off. Both TLS builders take an explicit rustls `aws_lc_rs` provider. Keep Quinn's `rustls-ring` feature off, including its `rustls` alias. If Cargo unifies both provider features, Quinn's provider helper selects Ring.

The provider lists exactly two key exchange groups in preference order. `X25519MLKEM768` combines X25519 and ML-KEM-768. Peers that support only classical X25519 can negotiate `X25519` in the same TLS 1.3 handshake. Rustls and AWS-LC implement the exchange and derive the keys. The browser controls its own WebTransport and WebSocket TLS stack and negotiated groups. The Wasm build excludes the native QUIC dependencies.

The current native QUIC client accepts only a server whose DER leaf certificate matches the configured SHA-256 pin. Rustls verifies the TLS 1.3 handshake signature with AWS-LC. A pin mismatch fails the connection. The planned production Web PKI option will verify the server name and certificate chain through the OS trust store. Games will still be able to choose pinning for self-signed certificates.

Hybrid protection applies to key exchange alone. The development certificate uses a classical ECDSA P-256 signature. Today `ring` generates the key, signs the certificate and computes the development and loopback pins.

### 4.8 How I/O runs on each target

| Side | Model |
|---|---|
| Native client | `Driver::Own` (default): a dedicated network thread runs a small current-thread tokio runtime, started only when a client connects. `Driver::Shared(tokio::runtime::Handle)`: the connection's I/O futures run on a runtime the host supplies, with no thread of its own. Either way frames cross to the main thread over bounded channels, and `Connection::poll` drains them. |
| Wasm client | Browser callbacks (`onmessage`, stream readers driven by `wasm-bindgen-futures::spawn_local`) push frames into an `Rc<RefCell<VecDeque<_>>>`. `poll` drains it during the fixed tick. The callbacks also enforce the receive-queue cap and the hidden-tab rules directly, because the tick may not run while the tab is hidden (section 5.5). No tokio, no threads. |
| Bots | Thousands of clients share one multi-thread runtime through `Driver::Shared`. Their client stacks run headless with virtual or batched ticks (one task steps many bots per tick), not one `App` loop on wall time per bot (section 13.3). |
| Server | Listener and connection drivers are futures spawned on the host's tokio runtime. Each connection is a channel-backed `Connection`. The tick task owns the session, so no lock is held on the hot path. |

---

## 5. Connection and session layer

### 5.1 Session states

`Connecting → Handshaking → Authenticating → Connected → (Resuming → Connected) → Closed`.

### 5.2 Handshake

```
Client                                                     Server (ServerSession)
  | transport opens (TLS / QUIC / DTLS / Steam crypto done)    |
  |--- Hello{wire_ver, net_ver, wire_hash, auth, resume?} ---->|  size ≤ 4 KB, per-IP rate, Origin allowlist, 5 s deadline
  |                                                             |  wire_ver / wire_hash check -> Reject before auth
  |                                                             |  SessionEvent::AuthRequest{pending, payload, info} to host
  |                                                             |  host's Authenticator (async) -> resolve_auth(pending, result)
  |<-- Welcome{peer_id, resume_token, server_tick, tick_hz, lane_table, limits} --|
  |<== lanes open; models start ===============================>|
```

Control messages ride lane 0 (reliable ordered on every transport):

| Tag | Message | Fields |
|---|---|---|
| 0x01 | `Hello` | `wire_ver u16`, `net_ver u16`, `wire_hash u64`, `auth AuthPayload`, `resume Option<[u8; 32]>`, `client_caps u32` |
| 0x02 | `Welcome` | `peer_id u64`, `resume_token [u8; 32]`, `server_tick u32`, `tick_hz u16`, `lane_table`, `route_table` (route keys for the session's spaces and rooms), `limits` (max message sizes, rates) |
| 0x03 | `Reject` | `code u16`, `retry_after_ms u32`; codes: 1 protocol mismatch, 2 wire version, 3 auth failed, 4 banned, 5 full, 6 rate limited, 7 maintenance, 8 resume expired, 9 origin denied, 100+ game-defined |
| 0x04 | `Ping` | `id u16`, `client_time_us u64` |
| 0x05 | `Pong` | `id u16`, `client_time_us u64`, `server_hold_us u16`, `server_tick u32`, `tick_frac u16` |
| 0x06 | `Close` | `reason u16` |
| 0x07 | `Hidden` | `hidden bool`, `dropped_state bool` (browser tab visibility; `dropped_state` asks for a full re-baseline, section 5.5) |

- The pre-auth size limit is per `AuthPayload` variant: 4 KB by default for `Bearer`, `SteamTicket` and `Custom`, 2 KB for `ConnectToken`. A Steam ticket buffer can be up to 2,560 bytes (https://github.com/philippj/SteamworksPy/issues/93) and a JWT with claims can approach 2 KB, so 2 KB for everything was too tight. Tests use maximum-size tokens and tickets.
- The session answers `Ping` inside `update()` as soon as it is decoded, not at tick or flush time, and fills `server_hold_us` with the time between receiving the `Ping` and writing the `Pong`. That keeps RTT and the clock offset from being biased by up to a whole tick (100 ms in a 10 Hz zone).
- On transports with datagrams, `Ping`/`Pong` also travel on lane 6 (unreliable) so RTT samples are not delayed by retransmits.

### 5.3 Versioning

- `wire_ver` is `major << 8 | minor`. Majors must match. A newer minor may add optional fields; the lower minor is used.
- `net_ver` is the `engine_net` major.minor, for logs only.
- `wire_hash` covers the client-visible part of the game's `Protocol` (section 6.2). A mismatch is rejected before auth, so an old client never reaches the game's database. Server-only changes (persistence policy, lag-compensation settings, `ServerOnly` components) change only `cluster_hash`, so they never lock clients out.
- The `lane_table` in `Welcome` lists each lane with its effective delivery, size limits and the version byte of the engine model that owns it. A model refuses a peer whose model version it does not support.

### 5.4 Auth hooks

```rust
pub enum AuthPayload {
    Bearer(String),           // session JWT or opaque token from the game's HTTPS login
    ConnectToken(Bytes),      // netcode-style sealed token (net_udp, match servers)
    SteamTicket(Bytes),       // Steam auth session ticket or Web API ticket
    Custom(Bytes),
}
// Sans-I/O core: ServerSession emits SessionEvent::AuthRequest and waits.
// SessionEvent = AuthRequest{..} | Endpoint(EndpointEvent)
impl ServerSession { pub fn resolve_auth(&mut self, pending: PendingId, r: Result<Identity, Reject>); }

// Drivers in net_server (or a browser host) await the game's async authenticator and call resolve_auth.
// MaybeSend / MaybeBoxFuture: Send on native, !Send allowed on wasm (section 4.1).
pub trait Authenticator: MaybeSend + MaybeSync + 'static {
    fn authenticate(&self, p: AuthPayload, info: PeerInfo) -> MaybeBoxFuture<'static, Result<Identity, Reject>>;
}
pub struct Identity { pub client_id: ClientId, pub display: String, pub roles: u32, pub claims: Bytes }
```

- Tokens never go in URLs.
- Steam: a desktop client sends a Steam Web API ticket; the game's `Authenticator` validates it with the Steam Web API (publisher key stays on the game server). Steam dedicated servers can use Steam's own ticket validation through `net_steam`.
- The authenticator has a 5 s timeout. Late answers are dropped and the connection is closed.
- `ClientId` is the game's stable account identity. `PeerId` is per session.

### 5.5 Keep-alive and liveness

| Setting | Datagram transports | WebSocket |
|---|---|---|
| Ping interval | 1 s (doubles as RTT sampling) | 5 s when idle |
| Timeout | 10 s without any packet | 20 s |
| Timeout after `Hidden{true}` | `hidden_grace` (default 60 s) | `hidden_grace` |

- **What counts as alive:** any received packet, WebSocket protocol `Pong` frames, and transport keepalives (QUIC PING frames, Steam connection status).
- WebSocket servers also send WS protocol `Ping` frames every 15 s. Browsers answer them without JavaScript, so a hidden tab stays alive.
- **Hidden browser tabs, client role.** A client-only app pauses its simulation when the tab is hidden. Host roles (listen and browser hosts, rollback and lockstep peers) never pause (sections 2.3 and 10.6).
  - The `visibilitychange` callback sends `Hidden{true}` directly. It does not wait for the tick, which may not run.
  - The same callback starts a 1 s `setInterval` keepalive that sends `Ping` independently of the paused simulation. Chrome runs timers in hidden pages at most once per second, which is enough (https://developer.chrome.com/blog/timer-throttling-in-chrome-88).
  - On `Hidden{true}` the server switches that session's liveness timeout to `hidden_grace`, stops sending `ReplFrame`s, and keeps only control and RPC events.
  - The socket callbacks enforce the receive-queue cap (default 256 KB). Over the cap, they drop queued State frames and remember that they did. Control and RPC messages are never dropped; if they alone exceed the cap, the client closes and resumes, and RPC replays from `last_version`.
  - On return, the client sends `Hidden{false, dropped_state}`. Because baselines are acked end to end (section 6.5), unacked frames are simply re-sent as current values. If `dropped_state` is set, the server resets that client's baselines and sends full state for the known set, spread over the budget.
- Proxies close idle connections after 60–100 s, so the WS idle ping must stay below that.

### 5.6 Reconnection and resume

- Reconnect backoff: 250 ms × 2^n, capped at 10 s, with ±25% jitter. The game decides when to give up (`ReconnectPolicy`).
- Every `Welcome` issues a new 32-byte resume token from the OS random source. It is single-use, bound to `(PeerId, ClientId)`, valid for `resume_window` (default 60 s; turn-based presets 10 min), and compared in constant time.
- **Where tokens live.** Servers store only a hash of the token, in a `SessionStore` (trait in `net_session`):

```rust
pub trait SessionStore: MaybeSend + MaybeSync {
    fn put(&self, rec: SessionRecord) -> MaybeBoxFuture<'_, Result<()>>;
    // Atomic and single-use: returns the record once, then never again.
    fn consume(&self, token_hash: [u8; 32]) -> MaybeBoxFuture<'_, Result<Option<SessionRecord>>>;
}
pub struct SessionRecord { pub token_hash: [u8; 32], pub peer: PeerId, pub client: ClientId,
                           pub expires: UnixMillis, pub route: SimRoute, pub rpc_version: u64 }
```

  One process uses the in-memory store. A cluster needs a shared store with atomic consume (for example a Redis `GETDEL` or a Postgres `DELETE ... RETURNING`), written by the game or ops, so any gateway can resume a session after another gateway crashes. Without a shared store, a gateway crash means a full re-login; that is documented, not hidden.
- **PeerIds never repeat.** Each gateway or server allocates `PeerId`s from blocks reserved through `IdBlockSource` (section 8.1), so two gateways never issue the same `PeerId`, and a restarted gateway never reuses one.
- A resumed session keeps its `PeerId`, space membership, wire handles and RPC state. Models receive `PeerEvent::Resumed`; replication re-sends anything unacked; RPC replays from `last_version`.
- After the window, the client logs in again. Async turn-based games resume rooms by `(room_id, last_version)` on any fresh session.

### 5.7 Lanes and reliability

Reserved lanes (`LaneId(u8)`): 0–15 belong to the engine, 16–255 to the game.

| Lane | Name | Delivery | Carries |
|---|---|---|---|
| 0 | Control | ReliableOrdered | handshake, close, hidden, clock |
| 1 | Rpc | ReliableOrdered | RPC requests, responses, room events |
| 2 | State | UnreliableSequenced, never coalesced | `ReplFrame`s |
| 3 | Input | Unreliable | input stream with redundancy, `ReplAck` |
| 4 | Events | ReliableUnordered | replicated events (per-event config may make them unreliable) |
| 5 | Bulk | ReliableUnordered | full snapshots, map chunks, re-baselines |
| 6 | Clock | Unreliable | `Ping`/`Pong` on datagram transports |
| 7 | Det | Unreliable (rollback) or ReliableOrdered (lockstep relay) | deterministic-model inputs and checksums |
| 8 | Cmd | ReliableOrdered | sequenced commands (discrete actions such as grid steps, section 7.5) |
| 9–15 | reserved | | future engine models |
| 16+ | game | game-chosen | game messages |

```rust
impl<C: Connection> Lanes<C> {
    pub fn new(conn: C, lanes: &[LaneConfig]) -> Result<Self, LaneError>;   // Refuse lanes fail here
    pub fn effective(&self, lane: LaneId) -> Effective;
    pub fn send(&mut self, lane: LaneId, route: RouteKey, msg: Bytes, coalesce_key: Option<u32>) -> Result<(), SendError>;
    pub fn can_send(&self, lane: LaneId, bytes: usize) -> bool;            // queue below its pull threshold
    pub fn poll_dropped(&mut self) -> Option<Dropped>;                      // {lane, coalesce_key, reason}: replaced or shed
    pub fn update(&mut self, now: NetInstant);                              // acks, resends, pings, fragment timeouts
    pub fn poll(&mut self) -> Option<(LaneId, RouteKey, Bytes)>;
}
```

- **Reliability over datagrams** (Gaffer On Games, https://gafferongames.com/post/reliability_ordering_and_congestion_avoidance_over_udp/): every packet carries a `u16` sequence, the newest received sequence and a 32-bit ack bitfield. Ordered lanes hold back later messages until the gap fills.
- **Ack timing.** A receiver that has nothing to send for `max_ack_delay` (default 25 ms) sends an ack-only packet. Every packet that carries acks also carries `ack_delay` (how long the newest ack was held), and the sender subtracts it from the RTT sample, as QUIC does (RFC 9000 section 13.2.5, https://www.rfc-editor.org/rfc/rfc9000#section-13.2.5).
- **Resend timer:** `srtt + 4 × rttvar + max_ack_delay`, minimum 50 ms (RFC 6298 estimator, section 7.3).
- **Windows.** At most 1,024 unacked reliable messages per lane, well below the half range (32,768) of the `u16` `msg_seq`. The receiver's reorder buffer per lane is capped at 64 messages; anything further ahead is dropped and resent later.
- **Sequenced lanes** drop anything older than the newest delivered message.
- **Coalescing** (`coalesce: true` plus a key): a queued, unsent message with the same key is replaced by the newer one, and `poll_dropped` reports the replaced one. It is allowed only for messages that fully supersede the previous one (input packets, which repeat every unacked input; `ReplAck`, whose bitfield covers older acks; game messages that the game marks as such). `Lanes::new` rejects coalescing on the State lane.
- **Queue caps:** each lane has `max_queue_bytes`. Over the cap, `send` returns `SendError::Backpressure` and the model sheds (replication stops building frames; RPC reports to the game). Replication never gets that far, because it checks `can_send` first (section 6.5).
- **Lane priority:** when a packet is assembled, Control, then Input, then Cmd, then Rpc, then Events, then State, then Bulk, then game lanes by their `priority` byte.

### 5.8 Fragmentation

- Datagram payloads stay at or below `max_datagram()`: the transport's reported maximum (`maxDatagramSize`, quinn `max_datagram_size()`), defaulting to 1,100 bytes before it is known (section 4.3).
- Larger messages on datagram lanes are split into at most 64 fragments (about 68 KB at 1,100 bytes). Fragment groups time out after 1 s. A reliable lane resends missing fragments only. Each peer may have at most 4 fragment groups and 256 KB of reassembly buffers in flight; more is dropped and counted.
- Anything larger belongs on the Bulk lane, which uses streams on WT/QUIC/WS (varint length prefix, section 6.6) and a reliable fragmented path (limit 1 MiB) on UDP and WebRTC.
- Steam reassembles large messages itself (`NATIVE_FRAGMENTS`), so engine fragmentation is skipped there.

### 5.9 Congestion and bandwidth

- Each connection has a send budget in bytes per second (preset default, game-tunable). Models draw from it each flush.
- **Native QUIC and WebTransport (quinn):** the transport's congestion controller governs. The session reads quinn's path stats (RTT, congestion window, loss) and lowers the budget to fit.
- **WebTransport in browsers:** no browser exposes the congestion window, and `getStats()` is not shipped in Chrome (preview only) and throws "not implemented" in Firefox; only Safari 26.4 has it (MDN browser-compat-data, link in section 4.3). So on wasm the budget follows engine-level signals: `Ping`/`Pong` RTT, datagram loss from L1 acks, and back-pressure on the datagram writable stream (a pending `write()` promise means the browser is queueing). `getStats()` is feature-detected and used only where it works.
- **WebSocket:** if `bufferedAmount` (web) or the driver queue (native) holds more than two send intervals of data, the budget drops by 25%. It recovers by 5% per second while the queue stays short.
- **UDP and WebRTC unreliable:** a simple good/bad mode in the Gaffer style: on loss above 5% or RTT 50% above the minimum, halve the budget; recover additively.
- Budget pressure never drops reliable control traffic. Replication absorbs it through priorities and rate tiers.

### 5.10 Session API sketch

```rust
// Client
let mut client = ClientSession::new(&protocol, ClientConfig::default());
client.connect(plan, AuthPayload::Bearer(token), now);
// Server: any number of listeners, any transport, one PeerId space
let mut server = ServerSession::new(&protocol, SessionConfig::default());
server.add_listener(Box::new(ws_listener));
server.adopt(conn, info);      // e.g. a connection handed over from an axum route
server.adopt_authenticated(conn, info, identity);   // the game already authenticated it (e.g. a cookie on the HTTP upgrade)
server.update(now);            // handshakes, keepalive, resends, immediate Pong replies
while let Some(ev) = server.poll() { /* SessionEvent: AuthRequest, or Endpoint(PeerJoined | Msg | PeerLeft) */ }
```

---

## 6. Messages and serialization

### 6.1 Three levels of buy-in

1. **Raw lanes.** The game uses `Endpoint` and sends its own bytes on lanes 16+. The brief's original rule ("the game owns the protocol") stays valid at this level.
2. **Typed messages.** The game registers message types in a `Protocol` and uses `net_codec` encoding.
3. **Full models.** RPC, replication, prediction and the deterministic models, all driven by the same `Protocol`.

### 6.2 One protocol declaration

```rust
#[derive(Net, Clone, PartialEq)]
struct Pos2 {
    #[net(quant(range = -8192.0..8192.0, step = 1.0 / 16.0))] x: f32,
    #[net(quant(range = -8192.0..8192.0, step = 1.0 / 16.0))] y: f32,
}

// Shared game crate: compiled by client and server.
use engine_net::prelude::*;   // brings in the extension traits of the enabled model crates
pub fn protocol_shared(b: &mut ProtocolBuilder) {
    b.message::<ChatLine>(LaneId::game(16), Limits::rate_per_sec(4).max_bytes(256))   // net_codec
     .component::<Pos2>(Repl::state().apply(Apply::interpolate()))                     // ReplProtocolExt (net_replicate)
     .component::<Health>(Repl::state().on_change())
     .component::<Inventory>(Repl::state().visible(Vis::Owner))
     .component::<Avatar>(Repl::state())
     .predicted::<Avatar>(Predict::Owner, Tol::abs(0.01))                              // PredictProtocolExt (net_predict)
     .input::<MoveInput>(InputCfg::redundancy(8).missing(MissingInput::Neutral))       // InputProtocolExt (net_replicate)
     .command::<StepCmd>(CmdCfg::default())                                            // reliable sequenced commands, lane 8
     .event::<HitConfirmed>(EventCfg::unreliable())
     .rpc::<SubmitTurn, TurnResult>(RpcCfg::idempotent().timeout(secs(10)))            // RpcProtocolExt (net_rpc)
     .rollback::<Fighter>()                                                            // DetProtocolExt (net_det)
     .position::<Pos2>(|p| Vec3::new(p.x, p.y, 0.0));                                 // InterestProtocolExt (net_interest)
}
// Server crate only: clients never compile these registrations or their types.
pub fn protocol_server(b: &mut ProtocolBuilder) {
    b.server_only::<AiBrain>()                                                         // ServerProtocolExt (net_replicate/server)
     .persist::<Inventory>(Persist::WriteThrough)                                      // PersistProtocolExt (net_persist)
     .persist::<AiBrain>(Persist::WriteBehind)
     .lag_compensated::<Hitbox>(ms(400))                                               // LagCompProtocolExt (net_predict/lagcomp)
     .validate_input::<MoveInput>(MoveInput::validate);
}
let mut b = Protocol::builder("my-game", 7);   // name and game protocol version
protocol_shared(&mut b);
#[cfg(feature = "server")] protocol_server(&mut b);
let protocol = b.build()?;                     // -> Protocol { wire_hash, cluster_hash, kinds, schema }
```

**How the registry stays layered.** `Protocol` lives in `net_codec` (layer 3), but the settings above belong to layer 4 and 5 crates. So `net_codec` knows nothing about them:

- `net_codec` owns kinds (numbered in registration order), codecs, stable names, a typed extension map per kind (`kind.ext::<T>()`), and a `HashContributor` trait (`id() -> &'static str`, `wire_part(&mut String)`, `cluster_part(&mut String)`).
- Each model crate adds builder methods through its own extension trait (`ReplProtocolExt`, `PredictProtocolExt`, `RpcProtocolExt`, `DetProtocolExt`, `InterestProtocolExt`, `PersistProtocolExt`, `LagCompProtocolExt`). Its methods store settings in the kind's extension map and register a `HashContributor` once.
- A game that uses only `net_rpc` builds a `Protocol` without linking `net_replicate`. A CI test proves it with `cargo tree`.

**Stable names.** Every type registers under a stable name from `#[net(name = "chat_line")]` on the derive or from the registration call. `std::any::type_name` is never used: its output is documented as unstable between compiler versions (https://doc.rust-lang.org/std/any/fn.type_name.html).

**Two hashes.** Both are FNV-1a 64 (implemented in `net_codec`, no dependency) over canonical strings:

- `wire_hash` covers what a client must agree on: protocol name and version; each client-visible kind's stable name, kind, field layout and quantisation, in registration order; then each contributor's `wire_part` (sync modes, lanes, input and command settings, client authority), with contributors sorted by `id()`. It is checked at the handshake.
- `cluster_hash` covers `wire_hash`'s input plus server-only registrations and settings (`ServerOnly` components, persistence, lag compensation, visibility, validators), in the same order. Server nodes check it for handoff and rolling deploys (section 11.7).
- `ServerOnly` kinds are numbered separately, so adding one never renumbers client-visible kinds. The exact canonical-string format is specified, with test vectors, in `docs/wire/30-codec.md`.

`Protocol::export_schema()` writes JSON (kinds, IDs, fields, bit widths, lanes) for the client-visible part. A server written without the engine can generate its codecs from it.

### 6.3 Codecs

- **Bit-packed (`#[derive(Net)]`).** Implements `NetSerialize` and, for structs, `NetDelta` with a per-field changed-bit mask. Attributes: `bits = N`, `range = a..b`, `quant(range, step)`, `varint`, `skip`, `max_len = N`.
- **Postcard (`#[net(postcard)]`).** For messages where bit packing is not worth it (RPC payloads, menus, battle results), the derive calls `serde` plus `postcard`. Byte-aligned, compact, and postcard's wire format is documented and stable, which helps foreign servers. Postcard has no built-in limit on collection length or nesting depth, so the bridge wraps its deserializer with depth and length counters (section 6.7), and the derive rejects recursive message types. N1-core uses postcard for everything, including replicated components; bit packing arrives in N1-plus.

```rust
pub trait NetSerialize: Sized {
    fn write(&self, w: &mut BitWriter);
    fn read(r: &mut BitReader) -> Result<Self, DecodeError>;
}
pub trait NetDelta: NetSerialize {
    fn write_delta(&self, base: &Self, w: &mut BitWriter);
    fn read_delta(base: &Self, r: &mut BitReader) -> Result<Self, DecodeError>;
}
```

Bit order: bits are written least-significant first into bytes, a message is padded to a whole byte, and fixed-width integers outside bit-packed regions are little-endian. Varints are unsigned LEB128; signed values use zig-zag.

### 6.4 Quantisation

- `quant(range = min..max, step = s)` stores `round((v − min) / s)` in `ceil(log2((max − min) / s + 1))` bits. Out-of-range values clamp and are counted in stats.
- Smallest-three quaternions (2-bit index plus three components) are ready for 3D.
- **Quantise the simulation too** for predicted, rollback and lockstep components: if only the network copy is quantised, client and server drift apart (https://gafferongames.com/post/state_synchronization/). `Repl::predicted(..)` applies the same quantiser to the server's authoritative value before it is stored.

### 6.5 Delta against baselines

- Per client view, per entity, per component, `net_replicate` keeps the newest value the client has **acked** end to end (section 8.5).
- **One baseline policy on every transport (acked window).** Delta against the newest acked frame containing that component if it is within 32 frames; otherwise send the full value (Fiedler's window, https://gafferongames.com/post/snapshot_compression/). v1 also had a "last sent" policy for WebSocket with no acks. It is removed: frames can be lost below the replicator even over TCP (a coalesced or shed queue entry, a gateway, a hidden tab's dropped queue, a handoff), and with no acks nothing would notice. `ReplAck` costs a few bytes upstream (one ack per 2–4 frames is enough, because its bitfield covers 32 frames).
- **A frame is lost until acked.** A frame counts as lost when a later `frame_seq` is acked and it is not, or when it is unacked after `srtt + 4 × rttvar + max_ack_delay`. Its fields are marked dirty again and the next frame carries their current values. Spawns and despawns are resent until acked.
- **Pull model.** `net_replicate` builds a `ReplFrame` only when `Lanes::can_send(State, estimated_bytes)` says the State lane's queue is below one send interval of data. While the lane is backed up it builds nothing and leaves fields dirty, which is latest-wins without throwing frames away. State frames are never coalesced or replaced by a lane (`Lanes::new` rejects it), and gateways forward them unmodified and in order (section 11.3). `Lanes::poll_dropped` reports anything a lane does shed, as an early loss signal.
- An encoded delta for a given `(entity, component, baseline frame)` is cached and shared by every client with the same baseline.
- A proptest checks the rule: random back-pressure, coalescing on other lanes, hidden-tab drops and handoffs must leave every client's state equal to the server's view of it once traffic settles.

### 6.6 Wire documentation for external servers

Carbon writes these files in the engine repo. Codex writes the hex test vectors in `docs/wire/vectors/` that `net_testkit` decodes on native and wasm. Both are N1-plus work, needed only if the first game chooses wire-only mode 4 or another team writes a foreign server; the default for the first game is to embed (section 18):

| File | Covers |
|---|---|
| `docs/wire/00-overview.md` | layers, profiles, versioning, endianness, bit order |
| `docs/wire/10-framing.md` | L0 framing per transport, L1 stream and datagram packet formats, fragments |
| `docs/wire/20-session.md` | lane 0 messages, handshake, resume, clock |
| `docs/wire/30-codec.md` | bit packing, varints, quantisation, postcard bridge, schema JSON |
| `docs/wire/40-rpc.md` | RPC envelopes, room event log, resume |
| `docs/wire/41-replication.md` | `ReplFrame`, `ReplAck`, views, spawn/despawn, handles, baselines |
| `docs/wire/42-input.md` | input stream, redundancy, commands, `last_processed_input` |
| `docs/wire/43-det.md` | lockstep turns and checksums; rollback carries GGRS messages opaquely |
| `docs/wire/60-cluster.md` | handoff (with `attempt` and `ViewEnd`), ghost frames, reroute, budget reports, entity requests (server to server) |

Framing summary:

- **L0.** WebSocket: one binary message per packet. Streams (WT, QUIC): an unsigned LEB128 varint length prefix per packet (at most 4 bytes, so up to 256 MiB). The receiver checks the length against the lane's cap (section 6.7) before allocating. A `u16` prefix, as in v1, could not frame a 64 KB RPC message plus its chunk header, nor any Bulk message. Datagrams: one packet per datagram.
- **L1 stream mode** (all lanes reliable and ordered by the transport): a packet is a list of chunks `[lane u8][route varint][len varint][payload]`. `route` is the `RouteKey` (0 = the session's primary space), so a gateway can route upstream chunks without parsing them (section 11.3).
- **L1 datagram mode:** header `[ver u8][flags u8][seq u16][ack u16][ack_bits u32]`, then `[ack_delay varint]` (units of 100 µs) when a flag bit says so, an optional fragment header `[group u16][index u8][count u8]`, then chunks as in stream mode. Chunks on engine-sequenced or engine-reliable lanes start with `msg_seq u16`.
- **L4 envelope:** `[kind varint][body]`, with `kind` from the protocol registry.
- `10-framing.md` includes boundary vectors: lengths 0, 127, 128, 65,535, 65,536, each lane's cap, and cap + 1 (rejected).

**Profiles.** A foreign server implements one profile:

| Profile | Contents | Enough for |
|---|---|---|
| R (reliable-only) | WS framing, stream mode, lane 0, RPC envelopes and room log, commands, `ReplFrame` with acked baselines, `ReplAck` | the first game |
| U (unreliable) | Profile R plus datagram mode, input redundancy, fragmentation, clock on lane 6 | action games |

Codex ships a scripted engine client binary (`net-conform`, in `net_testkit`) that runs the profile's scenarios against any server URL and reports pass or fail per step.

### 6.7 Decoder limits

- `BitReader` and the postcard bridge enforce: maximum message bytes per lane (Control before auth: per `AuthPayload` variant, 4 KB by default, section 5.2; Control after auth 16 KB; Rpc 64 KB; datagram lanes `max_datagram`; Bulk 1 MiB), maximum collection length (`max_len`, default 1,024), maximum nesting depth 16. For postcard, the bridge wraps the deserializer and counts depth and lengths itself, because postcard does not.
- Per-peer resource caps: 4 fragment groups and 256 KB of reassembly in flight (section 5.8); reorder buffers of 64 messages per lane (section 5.7); quinn `max_concurrent_uni_streams` and `max_concurrent_bidi_streams` set to 16 each (enough for every lane), so a client cannot open unbounded WebTransport or QUIC streams.
- Decoders return errors and never panic. Every decoder has a fuzz target (Codex).
- Three decode errors from one peer in 10 s close the connection and raise a `Suspicion` event (section 12.6).

---

## 7. Time

### 7.1 Ticks

- `Tick(u32)` on hosts; wrapping `u16` on the wire, compared with half-range arithmetic and widened against the receiver's current tick.
- Rendering interpolates between local fixed steps (`Time::fixed_alpha()`).
- Tick rate and send rate are independent. A space may tick at 60 Hz and send at 20 Hz; replication can vary rate per entity.

### 7.2 Fit with `engine_core::Time`

There are two clocks, and they are coupled only where a model needs it.

- **The engine's fixed step** (`engine_core::Time`, the rate the game chose, for example 60 Hz) runs input sampling, local movement and every game system. Networking does not change it by default.
- **`NetClock`** (`net_session::clock`) maps server ticks to local time: the estimated server tick, the interpolation time and the prediction tick. It has its own accumulator for net ticks (when to tag and send inputs and commands, when to step interpolation).
- **Replicated, non-predicted spaces** (the first game's 10 Hz zone): the client keeps the game's rate. Inputs and commands are tagged with `NetClock`'s estimated server tick; interpolation samples by `NetClock` time. The server tick rate never adds latency to the player's own steps. An N1-core check confirms it: local step latency is the same at a 10 Hz and a 30 Hz server tick.
- **Predicted, rollback and lockstep spaces** need the simulation step to equal the server tick, because the client re-runs the server's step. On entry, `net_app` calls `Time::set_fixed_hz(tick_hz)` (new, section 3.5). A server tick that is an integer multiple of the client step also works: the predicted step then runs every k-th client step. On leaving, the game's own rate is restored.
- **`OnDemand` spaces** (turn-based): no net tick on the client. `Snap` components and movement intent are applied on receipt in `PreUpdate`. The fixed step is untouched.
- `engine_core::Time` already clamps a frame to 250 ms. The net layer additionally caps catch-up to 4 fixed steps per frame to avoid a spiral of death (https://gafferongames.com/post/fix_your_timestep/).
- **Time dilation is pacing only.** Prediction nudges how fast fixed steps are released by up to ±10% (`Time::set_fixed_step_scale`) instead of jumping (section 7.4). It snaps only when the error exceeds 4 ticks. The dt that simulation systems see stays the nominal tick dt, so a predicting client steps exactly as the server does. A test checks it: with dilation active, prediction produces bit-identical state to the server for the same inputs.

### 7.3 Clock synchronisation

- Samples come from `Ping`/`Pong`: `rtt = recv_time − client_time_us − server_hold_us` (the hold is measured by the server and sent in `Pong`, section 5.2), and `server_time_at_recv ≈ server_tick + tick_frac + rtt / 2`, with `server_tick` and `tick_frac` read at the moment the `Pong` is written.
- Keep the 8 most recent samples and use the one with the lowest RTT for the offset (it has the least queueing).
- **RTT and jitter use the RFC 6298 estimator** (https://www.rfc-editor.org/rfc/rfc6298): `srtt` with α = 1/8 and `rttvar` with β = 1/4. In this design, **jitter means `rttvar`** everywhere: clock sync, the prediction margin, the interpolation delay, the resend timer and `ConnStats`. (v1 called its jitter estimator "as RTP does"; RFC 3550's jitter measures transit-time differences between consecutive packets, which is a different quantity, so it is not used.)
- `server_tick_est(now) = last_server_tick + (now − sample_time) / dt`.

### 7.4 Two client timelines

- **Prediction timeline** (ahead of the server, so inputs arrive just in time):
  `predict_tick = server_tick_est + ceil((srtt / 2 + 2 × jitter) / dt) + slack_target`, with `slack_target` default 1 tick.
- **Interpolation timeline** (behind the server), **per rate tier** (section 9.4), because a Far entity sent every 4th send tick needs a longer buffer than a Near one:
  `interp_delay(tier) = clamp(max(2 × tier_interval, tier_interval + 2 × jitter), 50 ms, 250 ms)`, where `tier_interval` is the observed interval between samples for entities in that tier.
  - 250 ms is the engine-wide cap. Presets choose narrower ranges inside it (`fps()` uses 50–200 ms).
  - Tiers whose interval would need more than the cap (Map-only, every 20th send tick) default to `Apply::InterpExtrap` with a short extrapolation, or to `Snap` with a local tween, instead of a buffer that keeps running dry.
  - When an entity changes tier, its render time slides to the new delay at most 10% faster or slower than real time, so it never jumps.
- **Time dilation feedback:** the server reports `input_slack` (how many ticks early each input arrived) in every `ReplFrame` header. Below 0.5 tick, the client releases fixed steps up to 10% faster; above 3 ticks, up to 10% slower (pacing only, section 7.2). Overwatch and Unity's command slack work the same way (https://docs.unity3d.com/Packages/com.unity.netcode@1.5/manual/intro-to-prediction.html).

### 7.5 Input streams

```rust
pub struct InputBuffer<I> { /* ring keyed by Tick; per peer */ }
impl<I: NetSerialize + Clone> InputBuffer<I> {
    pub fn push(&mut self, tick: Tick, input: I);
    pub fn take(&mut self, tick: Tick) -> InputAt<I>;   // Exact | Substituted(policy result) | Held
    pub fn unacked_since(&self, acked: Tick) -> impl Iterator<Item = (Tick, &I)>;
}
pub enum MissingInput { Repeat, Neutral, Hold { max_ticks: u8 } }   // per input type, in InputCfg
```

- Clients tag each input with its predicted tick and send all unacked inputs (cap `redundancy`, default 8 for MMO, 16 for FPS). Unchanged inputs cost one bit. Handoffs do not depend on redundancy: inputs that arrive during a handoff are buffered or forwarded (section 11.5).
- The server consumes input for tick T exactly at T. Late inputs are dropped and counted. Inputs too far ahead (more than 1 s) are rejected.
- **When the input for T is missing,** the input type's `MissingInput` policy decides: `Repeat` the last known input (right for continuous analog movement; Unity does the same), `Neutral` (the type's default value; the default policy, right for anything discrete), or `Hold` (do not advance that entity for up to `max_ticks`, waiting for the input).
- **Discrete actions are commands, not tick inputs.** Grid steps, menu choices and other actions that must happen exactly once go through `.command::<T>()`: reliable, sequenced, on lane 8, applied once at the first tick after they arrive, never repeated and never dropped as late. On WebSocket, a TCP stall then delays a step instead of repeating "move north" and then dropping the real input.
- Validators run before an input or command enters the buffer (section 12.5).
- `ReplFrame` carries `last_processed_input` (input tick or command sequence) per controlled entity so the client can trim and replay.

### 7.6 Jitter buffers

- Interpolated entities: the per-tier interpolation delay is the jitter buffer.
- Lockstep: the adaptive command delay (2–8 turns, section 2.4).
- Rollback: none; GGRS predicts and corrects.
- Server input buffer: `slack_target` ticks, steered by time dilation.

### 7.7 Server time

```rust
pub enum TickPolicy { Fixed(Hz), OnDemand { idle_timeout: Duration }, Dilated { base: Hz, floor: f32 } }
```

- `Fixed`: a space ticks at a constant rate with its own accumulator on `NetInstant`, at most 4 catch-up ticks per wake. `net_space` reads no clock and has no tokio dependency; `net_server` (tokio timers) or a browser host (network events and timers) drives it, so it builds for both targets.
- `OnDemand`: ticks only when an input, RPC or timer arrives (turn-based).
- `Dilated`: under overload the space slows its simulation clock down to `floor` (EVE's TiDi, https://www.eveonline.com/news/view/introducing-time-dilation-tidi). The factor is sent to clients so the game UI can explain slowdowns.

### 7.8 Cluster clock

Nodes estimate their offset from a reference node with the same estimator clients use, over the backplane. Handoff and ghost messages carry ticks in the reference timeline, so an entity in flight keeps its timers (Photon's shared clock, https://blog.photonengine.com/building-a-seamless-mmo-backend-across-machines/).

---

## 8. Replication

### 8.1 Identity, spawn and despawn

```rust
pub struct NetId(pub u64);     // runtime identity: never repeats, never a persistence key
pub struct StableId(pub u128); // game-issued persistent identity (a DB sequence value or a UUID)
pub struct ClientId(pub u64);  // stable account identity from the Authenticator
pub struct SpaceId(pub u64);
pub struct NodeId(pub u16);
pub struct Epoch(pub u64);     // fencing token; +1 on every authority change

pub trait IdBlockSource: MaybeSend + MaybeSync {   // net_core; also used for PeerIds (section 5.6)
    // Must never return a range that overlaps any range it returned before, including before a restart.
    fn reserve(&self, n: u32) -> MaybeBoxFuture<'_, Result<core::ops::Range<u64>>>;
}
```

- **Two identities.** v1 used `NetId` (a 16-bit node prefix plus a 48-bit counter) as the persistence key too. A restarted single-process server would then hand out stored entities' `NetId`s to new entities, which would load or overwrite the wrong rows; leased prefixes in a cluster have the same problem after reuse. So:
  - **`StableId`** is the key for persistence rows, the authority ledger and the economic journal. The game issues it (from a database sequence or as a UUID) and passes it in `SpawnSpec::stable(id)` for every persistent entity. Ephemeral entities (NPCs, projectiles, effects) have none.
  - **`NetId`** is the runtime identity used on the wire, in baselines, ghosts and gateway routes. It is unique across the cluster and never repeats, so a stale route or log line can never point at a different entity.
- **Where `NetId`s come from.** Each node reserves blocks (default 65,536 IDs) through `IdBlockSource`. The game's persisted source keeps one high-water-mark row (`UPDATE id_blocks SET next = next + $1 RETURNING next - $1`), which is the right choice for any cluster and for any server whose logs or journals mention `NetId`s. For a single process that persists nothing by `NetId`, the engine's `TimeSeededIdBlocks` starts at `unix_millis << 20`, which only repeats if the wall clock goes backwards across a restart. Tests use `MemIdBlocks`.
- `ledger_suite` includes a "restart the server, spawn, load" test: after a restart, new spawns never reuse a `NetId`, and every load returns the row for the right `StableId`.
- On the wire, each connection view uses a short varint **handle** per entity, allocated at spawn. The spawn carries the `NetId` once. Handles are recycled only after the despawn is acked (acks are mandatory, section 8.5) and a further 2 s quarantine has passed.
- **Entity references** in components use `NetRef`. The serialiser sends a handle. The client resolves references only after the whole frame has been applied, so reference cycles and spawn order do not matter. A reference to an entity outside the viewer's interest arrives as `NetRef::NotVisible(NetId)`, and game code must handle that state; it becomes `Resolved` if the entity later enters view.
- **Spawns and despawns** ride inside `ReplFrame`s and are resent until acked end to end. Updates for an entity whose spawn is unacked carry the spawn again.
- **Client mapping:** `net_app` keeps `NetEntityMap { NetId ↔ hecs::Entity, (view, handle) ↔ NetId }`. A spawn creates a `hecs` entity with the replicated components plus a `Replicated { id, view, role }` marker. A despawn removes it at the end of `PreUpdate`. Spawns and despawns are idempotent: a repeated spawn for a known `(view, handle)` overwrites, and a despawn of an unknown handle is ignored, so resends after a handoff are harmless.

### 8.2 Authority

```rust
pub enum AuthorityMode { Server, OwnerPredicted, ClientAuthoritative, Delegated }
pub struct Authority { pub node: NodeId, pub epoch: Epoch, pub controller: Option<ClientId>, pub mode: AuthorityMode }
pub enum Role { Real, Ghost, Replica, Predicted, PreSpawned }
pub struct NetRecord {
    pub id: NetId, pub space: SpaceId, pub authority: Authority, pub role: Role,
    pub rooms: RoomSet, pub phase_mask: u64, pub team: Option<TeamId>, pub priority: f32, pub dormant: bool,
}
```

- `Server`: the default. `OwnerPredicted`: the controlling client predicts its `Predicted` components; everyone else interpolates them (Unity Netcode for Entities' owner-predicted ghosts). `ClientAuthoritative`: opt-in for cosmetic or trusted co-op state; the server still validates. `Delegated`: a client requests authority and the server grants or revokes it (naia's model, https://github.com/naia-lib/naia).
- `Real` is the authoritative copy. `Ghost` is a read-only copy on a neighbouring node. `Replica` is a client copy. `Predicted` and `PreSpawned` are client-side states.

### 8.3 Sync strategies per component

```rust
pub enum SyncMode {
    Once,                                                    // sent with the spawn only
    State { encoding: Encoding, send: SendPolicy, apply: Apply },
    Predicted { who: Predict, remote: Apply, tolerance: Tol, history_ticks: u16 },
    ServerOnly,              // never sent to clients; still in snapshots, handoff and persistence
    Rollback,                // saved, restored and hashed by deterministic spaces
}
pub enum Encoding   { Full, DeltaFromBaseline }
pub enum SendPolicy { OnChange, EveryTick, MaxRate(Hz) }
pub enum Apply      { Snap, Interpolate(Curve), InterpExtrap { max_ms: u16 }, Custom(ApplyFn) }
pub enum Predict    { Owner, Everyone }
```

- **`State` resends the newest value, never the lost packet.** A lost frame's fields (lost as defined in section 6.5) are marked dirty again and the next frame carries their current value (Halo: Reach's state data; bevy_replicon's unacked mutations).
- Flags that combine with any mode: `visible(Vis::{All, Owner, Team, Custom})`, `priority_bias(f32)`, `mirror_to_backup()`. Server-only settings (`persist`, `lag_compensated`, validators) are registered through the server-only builder extensions, so clients never compile them (section 6.2).
- Lockstep and rollback are chosen per **space**, not per component, because determinism must cover a closed set of interacting state (section 10.3).

### 8.4 Server pipeline

Per client, per send tick:

1. **Gather** dirty components from the record store. Skip dormant entities.
2. **Filter** through the `ReplFilter` (usually `net_interest`). The result is the relevant set with a rate tier. Comparing it with the client's known set gives spawns and despawns.
3. **Prioritise.** Each send tick, every relevant entity's accumulator gains `priority × tier_weight × (1 + bias)`. Sort by accumulator. Only sent entities reset to zero, so nothing starves (https://gafferongames.com/post/state_synchronization/).
4. **Serialise** up to the byte budget for this frame (`bytes_per_frame = budget_bps / 8 / send_hz`), using acked baselines (section 6.5) and the shared delta cache. Before building anything, check `Lanes::can_send(State, ..)` (pull model); if the lane is backed up, skip this frame and leave fields dirty.
5. **Emit** a `ReplFrame` on the State lane:

```
ReplFrame { source: NodeId, view: u8, view_epoch: u32, frame_seq: u16, tick: u16, input_slack: i8,
            last_processed_input: [(handle, seq)], despawns: [handle], spawns: [(handle, NetId, components)],
            updates: [(handle, component_mask, per-component full-or-delta)] }
ViewEnd  { source: NodeId, session, view: u8, view_epoch: u32 }   // server to gateway only, on the reliable backplane:
                                                                // "no more frames for this view epoch from me" (section 11.5)
```

`view` identifies which of the session's views (primary space or an attached space, section 10.3) the frame belongs to; each view has its own handles and baselines.

Server API (sans-I/O, also usable directly from a game's own loop):

```rust
let mut repl = ReplicationServer::new(&protocol, ReplConfig::mmo());
let e = repl.spawn(SpawnSpec::new(space).controller(Some(client)));   // -> NetId
repl.set(e, GridPos { x: 4, y: 9 });                                  // push model: marks dirty
repl.set_filter(&mut interest);                                       // ReplFilter + Prioritiser
repl.flush(now, &mut outbox);                                         // frames for every client, within budget
```

The push model fits both the first game's server (which keeps its own state) and `hecs` (which has no change ticks). `net_app` either calls `set` from game systems or runs an opt-in diff pass per send tick that compares registered components (`Clone + PartialEq`) with the last pushed value.

### 8.5 End-to-end acks

- The client acks replication frames itself: `ReplAck { source, view, view_epoch, frame_seq, bits: u32 }` rides the Input lane (on WebSocket, coalesced latest-wins, which is safe because the bitfield covers older frames).
- These acks are independent of transport and lane acks. They therefore work through a gateway hop, on any transport, and across handoffs, where hop-by-hop lane acks would lie.
- `ReplAck` is **mandatory on every transport and in every wire profile**, Profile R included (section 6.5 explains why). The client sends one ack at least every 4 frames and at least every 250 ms while frames arrive.
- Acks for an older `view_epoch` are dropped after a handoff; the new owner treats those frames as unacked and re-sends current values (section 11.5).

### 8.6 Client apply and interpolation

- **Snap:** write the value at once (static or turn-based state).
- **Interpolate:** keep a buffer of `(tick, value)` per entity and render at the `interp_time` of the entity's rate tier (section 7.4), blending the samples on either side. Linear by default; `Curve::Hermite` uses a replicated velocity to remove kinks at low send rates (https://gafferongames.com/post/snapshot_interpolation/). Rotations use slerp.
- **InterpExtrap { max_ms }:** when the buffer runs dry, extrapolate for at most `max_ms` (default 100 ms), then freeze. Underruns are counted.
- **Custom:** a game function, for example grid intent animation (section 8.12).

### 8.7 Prediction and reconciliation (`net_predict`)

- The game writes one pure step, `fn step(input: &I, state: &mut S, ctx: &SimCtx)`, used by the server and the predicting client (Gambetta, https://www.gabrielgambetta.com/client-side-prediction-server-reconciliation.html).
- The client keeps `History<T>` per predicted component (default 64 ticks).
- When authoritative state for tick T arrives, compare it with `history[T]`. Within `tolerance`: accept and trim. Beyond it: restore the authoritative value, then replay inputs T+1..now through the prediction schedule. Only entities whose state differed are resimulated (Unity's selective rollback).
- **Smoothing:** the rendered position carries an error offset that decays (default half-life 80 ms; faster for large errors). Corrections never pop.
- **Pre-spawning:** a client may spawn a predicted entity (a projectile) with a `PreSpawnKey(owner, input_tick, local_seq)`. The server's spawn carries the same key, and the client merges the two instead of showing a duplicate.
- **Irreversible outcomes** (death, item gained) show only after the server confirms. Cosmetic feedback may play early.

### 8.8 Lag compensation (`net_predict::lagcomp`, server)

**How far back.** The rewind is the gap between the server's present and what the shooter was rendering: `rewind = srtt / 2 + prediction margin (2 × jitter + slack) + interp_delay`. It is not RTT. At 250 ms RTT with ±20 ms jitter and a 30 Hz send rate that is about 125 + 40 + 17 + 73 ≈ 255 ms; with a 200 ms adaptive interpolation delay it reaches about 380 ms.

1. The server records a `History<HitShape>` ring per lag-compensated entity: `max_rewind / dt` entries. The default `max_rewind` is 400 ms (Valve's `sv_maxunlag` defaults to 1 s; https://developer.valvesoftware.com/wiki/Lag_Compensation).
2. Each input carries the client's view tick and interpolation fraction: what it was rendering when it fired.
3. **View-time validation.** The server computes its own estimate of that client's view time from the client's measured RTT and jitter, its announced interpolation delay, and its observed input slack. A reported view time within 2 ticks of the estimate is used as is. Anything further off is clamped to the estimate and reported to `SuspicionSink`. Without this check a client could pick any past view within the cap ("backtracking").
4. The view time is then clamped to `[now − max_rewind, now]` as a backstop.
5. A swept-bounds broad phase picks candidates; each candidate's shape is interpolated at the view time.
6. The game's query (the engine owns no physics) runs against the rewound shapes, excluding the shooter. Results apply in the present.

```rust
let hits = lagcomp.query_at(shooter_view_time(client), |shape, e| game.ray_test(ray, shape) && e != shooter);
```

- Projectiles: no compensation (slow, visible projectiles), spawn-time compensation with catch-up steps, or capped compensation. The client always shows a pre-spawned projectile at once.
- "Favour the shooter" is capped per game. Every compensated hit logs the rewind amount for anti-cheat review (Valve, https://developer.valvesoftware.com/wiki/Lag_Compensation).

### 8.9 Deterministic lockstep (`net_det::lockstep`)

- Only commands travel. A relay (a `Relay` strategy space, or a peer in P2P mode) collects commands per turn (default 6 ticks), fixes their order, and broadcasts `TurnCommands { turn, delay, cmds: [(PeerId, Cmd)] }`. Commands execute at turn + `delay`, where `delay` is the adaptive command delay from section 2.4 (2–8 turns, changed only at announced turns).
- Peers send `Checksum { turn, hash }` every 10 turns; a mismatch raises `DesyncDetected` with both hashes and the turn.
- A peer late by more than `turn_timeout` (default 1 s) is paused for, or dropped by, a policy the game picks. A peer whose tab is hidden broadcasts `Hidden` and the same policy applies (section 5.5).
- Late join and reconnect: snapshot plus command log. Replays: seed, initial state and command log (https://gafferongames.com/post/deterministic_lockstep/).
- **Determinism rules** (shared with rollback):
  - **Deterministic state is fixed point.** `net_det::Fx` (backed by `fixed`) for all state in lockstep and rollback spaces. `fixed` has no trigonometry, so `net_det` ships fixed-point `sin`, `cos`, `atan2` and `sqrt` (lookup table plus CORDIC), tested bit-identical on native and wasm.
  - **Floats only by explicit opt-in** (`net_det` feature `det-float`). It enables `glam`'s `scalar-math` and `libm` features, because otherwise glam uses SSE2 on x86_64 but scalar or `simd128` code on wasm, and the operation order inside `dot`, `length` and matrix code differs, so rounding differs. Feature unification applies it to the whole build, which costs renderer maths speed; that is why it is opt-in. `libm` for every transcendental (Rapier's guide shows why, https://rapier.rs/docs/user_guides/rust/determinism/). `mul_add` and FMA are banned (a clippy `disallowed_methods` list).
  - **Hashing canonicalises NaN.** WebAssembly does not fix NaN bit patterns, so the state hasher maps every NaN to one canonical value before hashing, and raises a warning, since NaN in state is a bug.
  - No `HashMap` iteration in simulation (use `BTreeMap` or ordered collections); entities iterated in `RollbackId` or `NetId` order; a seeded `DetRng` stored in state; no wall clock or `Instant` in simulation; same binary and same config, checked by `wire_hash`.

### 8.10 Rollback (`net_det::rollback`)

- Wraps GGRS (https://github.com/gschup/ggrs). `net_det` implements GGRS's `NonBlockingSocket` for `PeerId` over any `Endpoint`, putting GGRS messages on the Det lane (https://docs.rs/ggrs/latest/ggrs/trait.NonBlockingSocket.html). Rollback therefore runs over WebRTC, Steam or a server relay with no special code.
- GGRS returns requests instead of using callbacks. `net_det` handles them in order: save copies every `rollback()` component and registered resource into a ring of plain-data snapshots; load restores them; advance injects the frame's inputs and runs the game's rollback schedule once.
- **Entities that appear and vanish inside the window** (projectiles, effects). Every rollback entity carries a `RollbackId` that stays the same for the entity's logical lifetime, even if a rollback despawns and re-creates it (bevy_ggrs does the same; https://github.com/gschup/bevy_ggrs/blob/main/docs/architecture.md). A snapshot stores entities by `RollbackId`. On load, `net_det` spawns and despawns `hecs` entities to match the snapshot, then remaps every stored entity reference from `RollbackId` to the current `hecs::Entity`, because `hecs` IDs are not stable across a respawn.
- **Frame budget.** Worst case per frame is 1 + max_prediction steps (9 with the default 8). Budget about 1 ms per step plus save on the weakest target (a phone browser), which leaves room for rendering and input in a 16.7 ms frame. Rollback state must be cheap to copy (plain component arrays, no heap graphs).
- `SyncTest` sessions (forced rollback every frame with checksum comparison) run in CI on native and wasm, including a scenario that spawns and destroys entities every few frames.

### 8.11 How it plugs into the engine's fixed timestep and `hecs` world

`net_app` adds systems to the existing `engine_core` stages:

| Stage | Client | Host or server in the engine app |
|---|---|---|
| `PreUpdate` | `net_receive`: poll the endpoint, run the session, route messages to models, apply spawns, despawns and Snap components to the `World`, push samples into interpolation buffers and authoritative states into the prediction queue | `net_receive`: poll, route, queue inputs and RPCs into spaces |
| `FixedPreUpdate` (new stage, section 3.5) | `net_pre_tick`: adjust the step pacing; reconcile (restore and replay through the prediction schedule); sample and buffer this tick's input or commands | `net_pre_tick`: hand each space its inputs for this tick |
| `FixedUpdate` | game systems | game systems or `SpaceLogic::tick` |
| `FixedPostUpdate` (new stage) | `net_post_tick`: record predicted history | `net_post_tick`: diff or collect dirty values, record lag-comp history, hash deterministic state |
| `Update` | `net_interpolate`: sample buffers at `interp_time`, write `Transform`; decay prediction error offsets | none |
| `Last` | `net_flush`: send inputs and acks | `net_flush`: replication frames at the send rate, RPC replies |

- Replicated components are ordinary `hecs` components (the game's own types).
- The prediction and rollback schedules are named sub-schedules the game fills with the systems that must re-run (section 3.5).
- A server outside the engine app (the first game's tokio server) uses the same models through `net_server` (section 10), with no `World` at all.

### 8.12 Grid and tile games

- Replicate remote movement as intent with a start tick: a game component `(from, to, start_tick, speed)` with `Apply::Snap`. Clients animate it locally. It is cheap, exact and immune to jitter within a step.
- The player's own steps are **commands** (`.command::<StepCmd>()`, section 7.5): reliable, sequenced, each applied exactly once. The client sends a step with its sequence number from its own fixed step (the game's rate, not the server tick, section 7.2), animates at once, and snaps back if the server rejects it (`last_processed_input` tells it which). This needs no `net_predict`.

---

## 9. Interest management and relevancy (`net_interest`)

### 9.1 Pipeline

Stages run per space over the same records:

1. **Room gate.** Viewer and entity must share a room (naia, https://naia-lib.github.io/naia/concepts/rooms.html).
2. **Visibility.** Owner-only, team, phase mask, always-relevant, GM override, custom policy.
3. **Spatial.** Uniform grid; enter at radius R, leave at 1.2 R; optional obstacle hook from tile data. Obstacle-aware interest cut update messages by up to 6× in a study of real MMO traces (https://www.sable.mcgill.ca/~clump/papers/boulanger-06-comparing.pdf).
4. **Tier.** Near, mid, far, map-only; each with a send rate.
5. **Scope exit.** `Despawn` (default) or `Persist` (keep the last state frozen, for things that often re-enter view).

### 9.2 Traits

```rust
pub trait SpatialIndex: Send {
    fn upsert(&mut self, id: NetId, p: Vec3);
    fn remove(&mut self, id: NetId);
    fn query(&self, center: Vec3, r: f32, out: &mut Vec<NetId>);
}
pub trait RelevancyPolicy: Send + Sync { fn relevance(&self, v: &Viewer, rec: &NetRecord) -> Relevance; }
pub enum Relevance { Never, Always(Tier), Spatial { bias: f32 } }
pub trait ReplFilter  { fn visible(&mut self, viewer: PeerId, out: &mut VisibleSet); }   // diffed into spawn/despawn
pub trait Prioritiser { fn priority(&self, viewer: PeerId, e: NetId) -> f32; }
pub struct InterestConfig {
    pub cell: f32, pub radius: f32,    // world units; required (InterestConfig::new(cell, radius)): the engine does not know tile or screen size
    pub exit_factor: f32,              // default 1.2
    pub tiers: [TierSpec; 4], pub scope_exit: ScopeExit, pub max_visible: u32,
}
```

All distances in this design are in world units. Where the text gives a game-specific example ("2 tiles"), the game converts it.

### 9.3 Shared per-cell work

Relevancy is computed once per grid cell and shared by every viewer in that cell, not once per viewer-entity pair. This is the Replication Graph lesson: Fortnite's per-pair checks cost too much CPU at 100 players and about 50,000 actors (https://dev.epicgames.com/documentation/en-us/unreal-engine/replication-graph-in-unreal-engine). Dormant entities cost nothing until they change.

### 9.4 Rates, priorities and budgets

| Tier | Default distance | Default rate | Default client apply |
|---|---|---|---|
| Near | within 0.5 R | every send tick | interpolate with the Near delay |
| Mid | 0.5–1.0 R | every 2nd send tick | interpolate with the Mid delay |
| Far | 1.0–1.2 R | every 4th send tick | interpolate with the Far delay (up to the 250 ms cap), extrapolate briefly past it |
| Map-only | game-defined (party members on the map) | every 20th send tick | `Snap` with a local tween |

Each tier has its own interpolation delay (section 7.4); tier changes blend smoothly.

| Preset | Per-connection downstream budget |
|---|---|
| `turn_based()`, `mmo_grid()` | 32 kbit/s |
| `mmo()` | 64 kbit/s |
| `coop()` | 96 kbit/s |
| `fps()` | 128 kbit/s |

- Accumulator weights default: the viewer's own entity 1,000,000; entities interacting with the viewer 100; others 1, all scaled by tier.
- `max_visible` caps the relevant set (default 256); the closest win.
- **Sizing rule of thumb** (illustrative): 100 visible entities × 12 bytes × 10 Hz ≈ 96 kbit/s per client, so tiers and on-change sending matter more than raw rates.

### 9.5 Overload levers

`net_space` applies these in order when a space's tick p99 or egress passes its limit:

1. lower far-tier rates;
2. shrink the radius;
3. cap the space and open a copy (channel or layer);
4. dilate time;
5. offload partitions to other nodes (cluster only).

Partitioning cannot fix a hotspot: if everyone stands on one tile, everyone is relevant to everyone. Levers 1–4 are the real answer there.

---

## 10. Server runtime

### 10.1 Four ways to run the server side

| Mode | Who owns the loop | When to use |
|---|---|---|
| 1. Headless engine server | The engine (`net_server::headless`, `App::headless()`); the engine owns `main()` only here | Games written fully in the engine: FPS and co-op dedicated servers |
| 2. Embedded runtime | The game owns `main()`, the tokio runtime and the axum router; `net_server` returns a future and a handle | The first game's path; any existing tokio service |
| 3. Raw sans-I/O | The game drives `ServerSession`, `ReplicationServer`, `RpcServer` from its own loop | Unusual hosting, tests, maximum control |
| 4. Wire protocol only | The game implements Profile R or U itself, checked by `net-conform` | Servers that will not link engine crates |

### 10.2 Embedded in a tokio/axum app (mode 2)

```rust
// The game's server main.rs. Game rules live in Overworld and Battle, never in the engine.
#[derive(Clone, axum::extract::FromRef)]
struct AppState { db: PgPool, net: NetHandle }                       // the game's own state type

let net = NetServer::builder(protocol.clone())
    .authenticator(GameAuth { pool: pg.clone() })                       // game's async Authenticator
    .id_blocks(GameIdBlocks::new(pg.clone()))                           // persisted IdBlockSource (section 8.1)
    .space_kind("overworld", SpaceConfig::mmo_zone(InterestConfig::new(256.0, 256.0)).tick(Hz(10)), |id| Overworld::new(id, pg.clone()))
    .space_kind("battle",    SpaceConfig::turn_instance(),           |id| Battle::new(id, pg.clone()))
    .topology(Topology::Dedicated { listeners: vec![] })              // the axum route is the listener
    .build()?;
let handle = net.handle();                                            // Clone + Send + Sync
tokio::spawn(net.run());                                              // each space ticks as its own task
let app = Router::new()
    .route("/login", post(login))                                     // the game's own routes
    .merge(net_server::axum::routes::<AppState>("/play"))             // requires NetHandle: FromRef<AppState>
    .with_state(AppState { db: pg.clone(), net: handle.clone() });
handle.ready().await;                                                 // listeners and spaces are up: report healthy
axum::serve(listener, app).with_graceful_shutdown(shutdown_signal()).await?;
handle.shutdown(Duration::from_secs(10)).await;                       // drain: refuse new sessions, Close{maintenance},
                                                                      // flush persistence, stop spaces; then return
```

- `net_server` never creates a runtime and never calls `tokio::main`. It enables only tokio's `rt`, `time`, `sync` and `net` features, never `rt-multi-thread` or `macros`, so it runs on a current-thread runtime too.
- `routes::<S>()` returns a `Router<S>` for any state `S` with `NetHandle: FromRef<S>` (https://docs.rs/axum/latest/axum/extract/derive.FromRef.html), so it merges into a router that has its own state (database pool and so on).
- The route checks `Origin`, derives the client address through `ClientIpSource` and applies the pre-auth per-IP limit **before** the WebSocket upgrade (section 12.4), because in this mode axum, not the engine, accepts TLS and the socket.
- **Framework-neutral entry points** on `NetHandle`, for games not on axum or not on this axum version: `adopt_stream(stream: impl Stream<Item = Result<Bytes>> + Sink<Bytes>, info)` for any message stream, and `adopt_authenticated(conn, info, identity)` for a socket the game already authenticated during the HTTP upgrade (for example with a cookie). The handshake still checks versions and `wire_hash`; it skips the `Authenticator`.
- The `axum` feature ties the game to the engine's axum major version. Each engine release notes which axum major it supports, and the first game pins the same one.
- The axum task owns the socket and turns it into a channel-backed `Connection`. The session task owns the session.
- Each space is one task. A busy space can be pinned to its own thread by the host.
- Example `net_embed_axum` (an acceptance test): the game's own router and state on a current-thread runtime; graceful drain within 10 s; `cargo tree` shows that `net_server` enables no `rt-multi-thread` or `macros`.

### 10.3 Spaces

```rust
pub enum SpaceKind { Lobby, Zone, Instance, Channel, Layer, Match, Relay }
#[non_exhaustive]
pub enum Strategy {
    #[cfg(feature = "replicate")] Replicated(ReplConfig),     // server-authoritative state sync
    #[cfg(feature = "lockstep")]  Lockstep(LockstepConfig),   // inputs only; deterministic; relayed or P2P
    #[cfg(feature = "rollback")]  Rollback(RollbackConfig),   // inputs only; deterministic; GGRS
    Relay(RelayConfig),                                       // forwards peer packets (P2P fallback)
    RpcOnly,                                                  // no state sync; RPC rooms and events only
}
pub struct SpaceConfig {
    pub kind: SpaceKind, pub strategy: Strategy, pub tick: TickPolicy, pub send_rate: Hz,
    pub capacity: u32, pub overload: OverloadPolicy, pub hibernate: bool,
    #[cfg(feature = "interest")] pub interest: Option<InterestConfig>,
}
pub enum ViewMode { Live, Background { send_rate: Hz }, Paused }
```

**Primary and attached spaces.** v1 allowed one simulation space per peer. That left the first game's core loop undefined: walking the overworld, entering a battle, and coming back. Either the avatar vanished from the overworld for everyone, or the session left the zone and had to re-download its whole view after every battle. So:

- A session has one **primary** space (where its controlled entity lives, if it has one) and up to `max_attached` (default 4) **attached** spaces. Each space a session sees is a separate **view**, with its own `view` id, handles and acked baselines (section 8.4).
- Each view has a `ViewMode`: `Live` (normal), `Background { send_rate }` (a reduced rate, for example a mini-map), or `Paused` (no frames; on resume the server sends only what changed against the acked baselines, plus spawns and despawns).
- `SpaceCx` gains `attach(client, space, mode)`, `set_view_mode(client, space, mode)` and `detach(client, space)`. `transfer(e, to)` still moves an entity to another space (zone change).
- **The pattern for battles and other instances** (the first game's loop): the avatar stays in the zone, driven by the server and flagged busy by game code, so other players keep seeing it. The zone attaches the session to a new battle instance and sets the zone view to `Paused` (or `Background`). When the battle ends, the battle detaches and the zone view returns to `Live` with a small catch-up update.
- **Replicated entities belong to a view, not to a scene.** `net_app` does not register them as scene-owned, so `SceneStack` cleanup (ADR-0001) never despawns them when the game pushes a battle scene over the overworld scene. A view's entities are despawned only when the view is detached or the session ends. Scenes decide what to render.
- RPC rooms (event logs) are separate from views, and a peer may follow several.
- Spaces can mix: a replicated overworld can attach a rollback instance for a duel. Sessions, `ClientId`s and the protocol are shared.
- Instances, channels, layers and copies are all spaces with different allocator policies. Phases are relevancy filters.
- An RPC-only turn-based server uses `Strategy::RpcOnly` and compiles none of the replication, interest or deterministic crates (section 3.1).

### 10.4 Space logic (push model)

```rust
pub trait SpaceLogic: MaybeSend + 'static {    // MaybeSend: a browser host's logic may hold !Send web-sys futures
    fn on_enter(&mut self, cx: &mut SpaceCx, c: ClientId, t: EntryTicket) -> Result<(), Deny>;
    fn on_leave(&mut self, cx: &mut SpaceCx, c: ClientId, why: LeaveReason);
    fn on_input(&mut self, cx: &mut SpaceCx, c: ClientId, tick: Tick, input: AnyInput);
    fn on_command(&mut self, cx: &mut SpaceCx, c: ClientId, seq: u32, cmd: AnyCommand);
    fn on_rpc(&mut self, cx: &mut SpaceCx, call: RpcCall);                    // reply now or later
    fn on_request(&mut self, cx: &mut SpaceCx, to: NetId, from: NetId, msg: AnyMessage);
    fn on_task(&mut self, cx: &mut SpaceCx, id: TaskId, out: TaskOutput);
    fn tick(&mut self, cx: &mut SpaceCx);
}
impl SpaceCx<'_> {
    pub fn spawn(&mut self, s: SpawnSpec) -> NetId;                  // SpawnSpec::stable(id) for persistent entities
    pub fn set<C: NetComponent>(&mut self, e: NetId, v: C) -> Result<(), NotOwner>;
    pub fn get<C: NetComponent>(&self, e: NetId) -> Option<&C>;      // reals and read-only ghosts
    pub fn despawn(&mut self, e: NetId) -> Result<(), NotOwner>;
    pub fn emit<E: NetEvent>(&mut self, at: NetId, ev: E);           // to relevant viewers only
    pub fn request<M: NetMessage>(&mut self, to: NetId, m: M);       // delivered by the OwnerRouter, local or remote
    pub fn transfer(&mut self, e: NetId, to: SpaceRef);              // zone change
    pub fn attach(&mut self, c: ClientId, to: SpaceRef, mode: ViewMode); // enter an instance while staying in this space
    pub fn set_view_mode(&mut self, c: ClientId, space: SpaceId, mode: ViewMode);
    pub fn detach(&mut self, c: ClientId, from: SpaceId);
    pub fn reply<R: NetMessage>(&mut self, call: &RpcCall, r: R);
    pub fn defer<F: Future<Output = TaskOutput> + MaybeSend + 'static>(&mut self, f: F) -> TaskId; // e.g. a DB read
    pub fn commit(&mut self, tx: TxRequest) -> TaskId;               // write-through, fenced on every participant (11.8)
    pub fn set_dilation(&mut self, factor: f32);
}

// net_space: the owner-routing seam. net_space ships the single-node router; net_cluster implements it for clusters.
pub trait OwnerRouter: MaybeSend + MaybeSync {
    fn is_local(&self, e: NetId) -> bool;
    fn route(&self, to: NetId, from: NetId, msg: AnyMessage) -> Result<(), RouteError>;
}
```

- **Ticks never await.** Async work (database reads, external calls) is started with `defer` and finishes in `on_task` on a later tick.
- **Local and remote writes.** `set` and `despawn` on an entity this node does not own return `Err(NotOwner)`; nothing is silently turned into a message. Game code then calls `request`, and the owner decides. In a non-partitioned space (one node simulates the whole space, the case for the first game) every entity is local, so `set` always succeeds and no request is needed. In a partitioned space (`StaticGrid`) interactions with entities across a border need requests. A game that writes such interactions as requests from the start can move to a grid without rework.
- On wasm (browser hosts), `defer` runs through an `Executor` trait backed by `spawn_local`. A compile test builds a browser-host `SpaceLogic` that awaits a `JsFuture` for the wasm target.
- An ECS game uses the same `SpaceHost` from `net_app`: systems call `set`, and replicated components live on mapped entities.

### 10.5 Raw sans-I/O loop (mode 3)

```rust
let mut ticker = tokio::time::interval(Duration::from_millis(50));             // the game's 20 Hz
loop {
    ticker.tick().await;
    let now = clock.now();
    session.update(now);
    while let Some(ev) = session.poll() { router.dispatch(ev, &mut [&mut rpc, &mut repl], now)?; }
    game.step(&mut rpc, &mut repl);                                            // game rules
    rpc.flush(now, &mut session); repl.flush(now, &mut session);
}
```

### 10.6 Lobbies, matchmaking hooks and hosts

```rust
pub trait SessionRouter: Send + Sync {        // initial placement after auth: which space, which node
    fn place(&self, who: &Identity, want: &EntryRequest) -> BoxFuture<'_, Result<Route, Deny>>;
}
pub trait Allocator: Send + Sync { fn place(&self, req: SpaceRequest) -> BoxFuture<'_, Result<Placement>>; }
pub trait PlacementPolicy: Send + Sync { fn score(&self, req: &SpaceRequest, candidate: &SpaceInfo) -> Option<f32>; }
```

- Lobbies are `Lobby` spaces. Matchmaking rules (skill, region, party) live in the game's `SessionRouter` and `PlacementPolicy`. GW2-style affinity scoring (party, guild, language) is a `PlacementPolicy` (https://www.guildwars2.com/en/news/introducing-the-megaserver-system/).
- **Listen server:** `net_app::NetHostPlugin` runs `ServerSession` and spaces inside the client app; the local player joins through `net_core::mem`.
- **Browser host:** the same plugin on wasm, listening on `net_webrtc`. **Browser hosting is best-effort**, and the docs say so:
  - The host role never pauses, even when its tab is hidden (section 5.5 pauses only client-only apps).
  - A hidden tab gets no `requestAnimationFrame` and runs main-thread timers at most once per second, even with WebRTC active; WebRTC only exempts a page from the stricter once-per-minute tier (https://developer.chrome.com/blog/timer-throttling-in-chrome-88). So the host tick is not driven by the frame loop or main-thread timers. It is driven by network events (each arriving packet lets the space catch up its due ticks, capped at 4) plus a tick message posted from a dedicated Worker's timer. Whether the Worker timer keeps a steady rate in each browser is measured by an N3 test, not assumed.
  - The host broadcasts `Hidden` to its clients so the game can warn players.
- **Hosted match servers:** the game's HTTPS matchmaker returns `{address, transport, connect token or cert hash}`.
---

## 11. Sharding and clustering for big MMOs

### 11.1 Vocabulary and the scaling ladder

| Term | Meaning |
|---|---|
| Cluster / region | One deployment in one data-centre region |
| Shard / realm | One persistent population with its own data scope |
| Space | One simulation domain: zone, instance, channel, layer, match |
| Partition / cell | A region of a space owned by one sim node, at a partition-map version |
| Real / ghost | The authoritative copy / read-only copies on neighbouring nodes |
| Handoff | Moving an entity's authority between nodes |
| Gateway | Process holding client sockets and routing to sim nodes |
| Phase | A per-viewer relevancy filter inside one space (not a space) |

| Level | Model | Engine configuration | Precedent |
|---|---|---|---|
| 0–1 | One process, many spaces | `Dedicated`, single-node `OwnerRouter`, `IdBlockSource` | small games; the first game at launch |
| 2 | Many processes, static zones; zone change by save and load | `Cluster` + `StaticZones`; transfer with `payload = Persisted` | Albion (https://es.slideshare.net/davidsalz54/albion-online-software-architecture-of-an-mmo-talk-at-quo-vadis-2016-berlin), EVE |
| 3 | Level 2 plus automatic copies (instances, channels, layers) | allocator policies with affinity | WoW, GW2, OSRS |
| 4 | Seamless static grid with ghosts and live handoff | `StaticGrid` with non-contiguous cell assignment | New World (https://aws.amazon.com/blogs/gametech/the-unique-architecture-behind-amazon-games-seamless-mmo-new-world), BigWorld |
| 5 | Dynamic cells | `DynamicQuadtree` (N6, only on evidence) | BigWorld CellAppMgr |
| 6 | Separate state layer, movable authority | not planned; the traits do not block it | Star Citizen |

Most successful MMOs stop at level 2 or 3. Levels 5 and 6 are where SpatialOS-era projects struggled with cost.

### 11.2 Topology is configuration

```rust
pub enum Topology {
    Local,                                         // server and client in one process
    ListenServer { listeners: Vec<ListenerCfg> },
    Dedicated    { listeners: Vec<ListenerCfg> },
    PeerToPeer   { mesh: MeshCfg },                // lockstep and rollback only
    #[cfg(feature = "cluster")] Cluster(ClusterCfg),
}
pub struct ClusterCfg {
    pub role: NodeRole,                            // Gateway | Sim | Both
    pub node: NodeId,
    pub partition: Arc<dyn PartitionMap>, pub ledger: Arc<dyn AuthorityLedger>,
    pub backplane: Arc<dyn Backplane>, pub registry: Arc<dyn NodeRegistry>, pub allocator: Arc<dyn Allocator>,
    pub ids: Arc<dyn IdBlockSource>, pub sessions: Arc<dyn SessionStore>,
}
```

The seams every topology uses (`OwnerRouter`, `IdBlockSource`, `SessionStore`) ship in N1-core with single-node implementations, so game code meets `NotOwner` and requests from day one. In-memory ledger and registry implementations follow in N1-plus; the real cluster pieces in N5.

### 11.3 Gateways (`net_gateway`)

Only gateways are public, like BigWorld's BaseApps and New World's remote entry points (https://howarduong.github.io/github.io/doc/html/server_overview/ch04.html).

A gateway:
- terminates every client transport (TLS, QUIC, DTLS, Steam);
- runs the handshake, auth, pre-auth limits and size checks (it is a `ServerSession`);
- holds the client session, so a sim node crash or a handoff never drops the client; resume records live in the `SessionStore`, which must be shared across gateways for a resume to survive a gateway crash (section 5.6);
- routes upstream chunks by their `RouteKey` (a space or room, section 6.6) to `(node, entity, epoch)` over the backplane, ignoring routes with a lower epoch. Rooms that live on different nodes (chat on one, the zone on another) therefore route without the gateway parsing RPC envelopes;
- forwards `ReplFrame`s downstream as opaque bytes, **unmodified and in order**. It never coalesces, drops or re-budgets them: with acked baselines a dropped frame is not corrupting, but it is wasted sim work that must be re-sent after an ack timeout (and v1's re-coalescing silently broke its last-sent baselines). It holds frames for a new `view_epoch` until the previous `ViewEnd` arrives (section 11.5);
- reports back-pressure: when a client's downstream queue grows, it sends `BudgetReport { session, queue_bytes, est_bps }` to every sim feeding that session (normally one), which lowers that client's budget. The sim's pull model (section 6.5) then simply builds fewer frames.

On a sim node, `GatewayEndpoint` implements `Endpoint` for the sessions routed to it. The models do not know whether they talk to a local `ServerSession` or through a gateway.

```rust
impl Gateway {
    pub fn new(cfg: GatewayConfig, auth: Arc<dyn Authenticator>, router: Arc<dyn SessionRouter>, bp: Arc<dyn Backplane>) -> Self;
    pub async fn accept(&self, conn: Box<dyn Connection>, info: PeerInfo) -> Result<SessionId, GatewayError>;
}
```

- For WebTransport and QUIC behind an L4 load balancer, the gateway's quinn endpoint uses a custom connection-ID generator (`EndpointConfig::cid_generator`, https://docs.rs/quinn/latest/quinn/struct.EndpointConfig.html) that embeds a server ID, QUIC-LB style (https://datatracker.ietf.org/doc/html/draft-ietf-quic-load-balancers). The generator is configurable per load balancer, because formats differ. AWS NLB QUIC passthrough (announced November 2025, https://aws.amazon.com/about-aws/whats-new/2025/11/aws-network-load-balancer-quic-passthrough-mode) routes by an 8-byte server ID registered per target, requires target-generated connection IDs to be exactly 17 bytes, and advises against reusing a server ID for another target within 6 hours (https://docs.aws.amazon.com/elasticloadbalancing/latest/network/target-group-register-targets.html). Where the server ID sits inside the 17 bytes is not confirmed here; check the NLB guide at N5 kickoff and add an NLB preset for the generator.
- WebSocket gateways sit behind any L7 proxy, with `ClientIpSource` configured so per-IP limits see real client addresses (section 12.4).

### 11.4 Cluster traits

```rust
pub trait PartitionMap: Send + Sync {
    fn owner_of(&self, space: SpaceId, pos: Vec3) -> PartitionOwner;   // { node, partition, map_version }
    fn neighbours_within(&self, space: SpaceId, pos: Vec3, margin: f32, out: &mut Vec<NodeId>);
}
pub enum LedgerKey { Stable(StableId), Ephemeral(NetId) }   // persistent entities by StableId (section 8.1)
pub trait AuthorityLedger: Send + Sync {          // the single source of truth for "who writes entity E"
    fn owner(&self, k: LedgerKey) -> BoxFuture<'_, Option<(NodeId, Epoch)>>;
    fn compare_and_set(&self, k: LedgerKey, expect: Epoch, to: NodeId) -> BoxFuture<'_, Result<Epoch, Conflict>>;
}
pub trait Backplane: Send + Sync + 'static {
    fn send(&self, to: NodeId, lane: BpLane, msg: Bytes) -> Result<(), BpError>;  // reliable, ordered per node pair
    fn send_unreliable(&self, to: NodeId, msg: Bytes) -> Result<(), BpError>;     // QUIC datagrams (ghost frames)
    fn publish(&self, topic: &str, msg: Bytes);                                   // at-most-once fan-out
    fn subscribe(&self, topic: &str) -> BpReceiver;
    fn incoming(&self) -> BpReceiver;
}
pub trait NodeRegistry: Send + Sync {
    fn register(&self, info: NodeInfo) -> BoxFuture<'_, Result<Lease>>;          // lease has a TTL; NetIds come from IdBlockSource
    fn heartbeat(&self, lease: &Lease, load: NodeLoad) -> BoxFuture<'_, Result<()>>; // renews the lease
    fn set_state(&self, n: NodeId, s: NodeState) -> BoxFuture<'_, Result<()>>;   // Starting | Ready | Draining | Stopped
    fn watch(&self) -> BoxStream<'static, RegistryEvent>;
}
pub trait EntityCodec: Send + Sync {             // auto-derived from the Protocol; games may override
    fn encode_full(&self, e: NetId, out: &mut BytesMut) -> Result<()>;
    fn decode_full(&self, b: &[u8], spawn: &mut dyn Spawner) -> Result<NetId>;
}
```

- **Implementations in the engine:** in-memory versions of every trait (one process and tests); `Backplane::Direct` over quinn with mTLS (feature `quic`); `StaticZones` and `StaticGrid` partition maps; the cluster `OwnerRouter`.
- **Outside the engine (game or ops code):** NATS or Redis backplane adapters for chat, presence and global notifications; registry adapters for Agones, Kubernetes or Postgres; a shared `SessionStore`. Handoff and ghost traffic need ordered, low-latency point-to-point delivery, so they always use `Direct`, not a broker.
- **The production ledger is the game's own database row for the entity, keyed by `StableId`:** `UPDATE entities SET owner_node = $3, epoch = epoch + 1 WHERE stable_id = $1 AND epoch = $2`. That same epoch fences every persistence write. Ephemeral entities (NPCs, projectiles) use `LedgerKey::Ephemeral` with the source node as their ledger: if it crashes they are respawned, not restored.
- **Nodes fence themselves.** A node whose lease has not been renewed stops simulating, emitting frames, sending requests and writing persistence for its entities once the lease is within `lease_safety_margin` (default one third of the lease TTL) of expiry. The allocator restores a dead node's entities only after the lease has fully expired plus a clock-drift allowance. So a partitioned "zombie" node stops before anyone else takes over, and anything it still sends fails the epoch fence (Kleppmann, https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html).
- **The entity snapshot codec** is derived from every registered server-side component. Game state outside components (timers, scripts) must live in components or a registered `HandoffExtra`, so it moves too.

### 11.5 Entity handoff protocol (`net_cluster::handoff`)

A single `compare_and_set` on the ledger is the **commit point**, so a lost message can never create two writers. v2 changes three things from v1: the entity keeps simulating until the commit instead of freezing for the whole exchange; every message carries an `attempt` id; and nothing of value can be in flight while authority moves.

```
Client     Gateway G            Source S                              Target T                 Ledger L
  |--input-->|--route(e, n)-->S  |                                     |                        |
  |          |                   | e is handoff_margin past border; e is quiesced (no pending commit or defer)
  |          |                   |--Prepare(e, n, attempt, tick, snapshot, view)---------------->|
  |          |                   |   keeps simulating e normally       | validate, stage e (not live)
  |          |                   |<------------------------- Ready(attempt) --|                  |
  |          |                   | freeze e: buffer its inputs and requests; stop emitting e's client view
  |          |                   |---------------------- CAS(e, expect n, to T) --------------->|
  |          |                   |<---------------------- Ok(n+1) -------------------------------|
  |          |<-- last frames, then ViewEnd(v) on the backplane --|                               |
  |          |                   |--Commit(e, n+1, attempt, delta since Prepare, view delta,      |
  |          |                   |         buffered inputs and requests)------------------------>|
  |          |                   | demote to ghost or drop;             | promote to Real at n+1  |
  |          |                   | forwarding pointer for 5 s           | apply delta; then inputs one per tick
  |          |<----------- Reroute(session, e, T, n+1, from_input_seq) ---------------------------|
  |--input-->|--route(e, n+1)-->T                                       |                        |
  |<== ReplFrame(v + 1, same handles) from T, released by G only after ViewEnd(v) ===============|
```

1. **Trigger.** S owns e, `owner_of(pos)` names T, and e is `handoff_margin` past the border (a world-unit distance the game sets; for the first game, about 2 tiles). The margin gives hysteresis and stops ping-pong.
2. **Quiesce.** S starts no handoff while e has a pending `commit` or `defer` task. It waits up to `quiesce_timeout` (default 2 s), then gives up and retries later. From `Prepare` until the handoff ends, new `commit` and `defer` calls naming e are queued, not started: they travel in `Commit` and T starts them, or S starts them if the handoff aborts. So no write-through result can land on S after e has left, and T's snapshot never predates a commit that later succeeds.
3. **Prepare.** S sends `HandoffPrepare { id, space, epoch: n, attempt, tick, cluster_hash, payload, view }`:
   - `payload` is `Inline(EntitySnapshot)` for live handoff, or `Persisted { version }` for level-2 zone transfer through the database (step 8);
   - timers travel inside components as absolute ticks;
   - `view` is the owning client's `ClientViewState`: its handle table, last acked frame, and acked baselines (compressed; omitted above 64 KB, in which case T re-baselines).
   S keeps simulating e normally, so the client sees nothing.
4. **Ready.** T validates `cluster_hash`, bounds, capacity and anti-cheat sanity, stages e, and answers `Ready { attempt }` or `Reject { attempt, reason }`. T holds at most one staged copy per entity: a `Prepare` with a newer `attempt` replaces the old one, and any message whose `attempt` does not match the staged one is ignored.
5. **Freeze and commit.** On `Ready`, S freezes e (buffers its inputs and incoming requests, stops emitting frames for e's client view) and calls `ledger.compare_and_set(e, n, T)`. The freeze normally lasts one ledger round trip; `cas_timeout` (default 200 ms) bounds the wait before S re-reads the ledger. Inputs and requests that reach S during the freeze are buffered; any that reach S after the `Commit` (before G has applied the `Reroute`) are passed on to T through the forwarding pointer. So no input is lost in the normal case, whatever the client's redundancy setting.
   - On success the epoch is n + 1. S sends its remaining frames and then `ViewEnd { view, view_epoch }` to G, then `HandoffCommit { epoch: n+1, attempt, delta, view_delta, buffered }`: the state change since `Prepare`, the view-state change, and the inputs and requests that arrived during the freeze, with their original tick stamps, sequence numbers and request IDs. S demotes its copy to a ghost (or drops it) and keeps a forwarding pointer for 5 s.
   - On a conflict, S unfreezes, resumes emitting at the same view epoch, applies the buffered inputs one per tick, and re-reads the ledger.
   - On a timeout the outcome is unknown (the write may have landed), so S stays frozen and re-reads the ledger. If it names T at n + 1, S continues as on success; if it names S at n, S unfreezes as on a conflict. While the ledger is unreachable, e stays frozen, and node self-fencing (section 11.4) covers a long outage.
6. **Activate.** T promotes e to `Real` at n + 1 and applies the delta. It applies buffered inputs **one per tick, in tick order**, never in a burst, and drops duplicates by input sequence; requests are de-duplicated by request ID. It sends `Reroute { session, id, node: T, epoch: n+1, from_input_seq }` to G. G forwards inputs with a higher sequence to T and ignores routes with a lower epoch.
7. **The client view moves without a pop.** T adopts the `ClientViewState` and starts view epoch v + 1. Handles do not change, so the client sees no despawn and respawn. T deltas against the shipped **acked** baselines and treats everything S sent but the client had not acked as lost: it resends spawns and despawns (both idempotent on the client, section 8.1) and current values. G holds T's frames for epoch v + 1 until S's `ViewEnd(v)` arrives (by then it has forwarded every earlier frame from S, since the S → G link is ordered), because S's and T's frames reach G over different backplane links and could otherwise arrive out of order. If `ViewEnd` does not arrive within `view_end_timeout` (default 1 s, meaning S died), G releases T's frames anyway; the client then drops any later frame with an older view epoch, and nothing is lost because T resends everything unacked.
8. **Persisted payload (level-2 zone transfer).** The player is in a zone transition, so S freezes e at `Prepare`. The order is fixed: S flushes e's write-behind state at epoch n (fenced), then calls the CAS, then T loads e at n + 1. A flush after the CAS would be fenced out and lose progress.

| Failure | Handling |
|---|---|
| No `Ready` before timeout (default 500 ms), or `Reject` | S sends `Abort { attempt }` and simply carries on (it never froze); it retries later with backoff and a new `attempt` |
| CAS conflict | S unfreezes, resumes its view at the same epoch, applies buffered inputs one per tick, re-reads the ledger |
| CAS timeout (outcome unknown) | S stays frozen and re-reads the ledger; it continues as on success or as on a conflict depending on what the ledger says, never by guessing |
| `Commit` lost | T asks the ledger after a timeout. If the ledger names T, T fetches the `Commit` contents from S's forwarding pointer. If not, T drops its staged copy |
| S crashes after the CAS | T activates from the `Prepare` snapshot. Ordinary state changes since `Prepare` are lost (a visible correction); nothing of value is, because of the quiesce rule. Inputs still in the client's redundancy window return after `Reroute`; older ones are lost and counted. G learns the route from T's `Reroute` and releases T's frames after `view_end_timeout` |
| S crashes before the CAS | S's lease expires; T's staged copy expires; the allocator restores e from the last persisted state at a new epoch |
| T crashes after the CAS | Its lease expires; e is restored from persistence at a new epoch; G holds the session and re-places it |
| S is partitioned but alive (a zombie) | S fences itself before its lease expires (section 11.4) and stops simulating, emitting and writing; anything it still sends fails the epoch fence |
| Gateway crashes | Clients reconnect to another gateway and resume through the shared `SessionStore`; without a shared store they log in again (section 5.6). Sims keep running |

**Fencing.** Every ghost update, gateway route and persistence write carries the epoch, and anything stale is rejected (fencing tokens, https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html). Fencing protects only what the database or receiver checks, so three more rules close the duplication paths: the quiesce rule above, node self-fencing (section 11.4), and single-transaction value moves (section 11.8). `ledger_suite` tests each one: a zombie node, a two-party trade during a handoff, and a retried commit.

### 11.6 Ghosts are replication

- A neighbour node is just another replication peer. Each sim node runs the `net_replicate` pipeline toward each neighbour with the filter "within `ghost_margin` of our shared border" and a generous budget, sending `GhostFrame`s.
- `ghost_margin` ≥ the largest cross-border interaction range or view radius.
- Ghosts are read-only. `cx.set` on a ghost returns `Err(NotOwner)`; the game sends `cx.request`, which the `OwnerRouter` delivers to the real entity's owner, and the owner decides the outcome (no split-brain combat).
- **One node feeds each view:** the node that owns the client's controlled entity builds its primary view from reals plus ghosts (BigWorld). No gateway fan-in is needed.
- **Sessions without a controlled entity** (lobby, character select, spectators) still need a home node. For a non-partitioned space it is the node that runs the space. For a partitioned space the game sets a camera anchor position, and the home is the node that owns the anchor's partition; the anchor moves between nodes with the same handoff as an entity, minus the simulation state.
- Each attached space (section 10.3) is fed by the node that runs it, so a session may receive frames from more than one node, one per view.

### 11.7 Registry, discovery, scaling and draining

- Nodes register, receive a lease, reserve `NetId` and `PeerId` blocks through `IdBlockSource`, heartbeat with load (which renews the lease), and publish state transitions. Gateways and allocators watch the registry.
- **Space placement:** the `Allocator` picks a node for each new space using `PlacementPolicy` scores; spaces close when empty or merge when under-populated.
- **Scaling out:** add nodes; the allocator places new spaces there; `StaticGrid` maps can reassign cells at a new map version (cells go non-contiguously, as in New World, to spread hotspots).
- **Draining a node:**
  1. set `Draining`; the allocator stops placing work there;
  2. reassign movable partitions at a new map version and hand off their entities in rate-limited batches;
  3. let instances finish before a deadline, or snapshot and restore them through the entity codec;
  4. flush persistence and confirm;
  5. set `Stopped`, deregister, exit.
- **Rolling deploys:** server-to-server protocol versions are negotiated on backplane links. Handoff happens only between nodes with the same `cluster_hash`, so old and new versions can run side by side (Agones fleet updates, https://agones.dev/site/docs/guides/fleet-updates/). Gateways gate client versions by `wire_hash`, so a server-only change does not force a client update.

### 11.8 Persistence hooks (`net_persist`)

```rust
pub trait PersistenceSink: Send + Sync {        // batched write-behind
    fn flush(&self, batch: DirtyBatch) -> BoxFuture<'_, Result<FlushAck>>;   // every row carries StableId + epoch
    fn load(&self, id: StableId) -> BoxFuture<'_, Result<Option<StoredEntity>>>;
}
pub trait WriteThrough: Send + Sync {           // trades, purchases, rare drops: commit before the sim confirms
    fn commit(&self, tx: TxRequest) -> BoxFuture<'_, Result<TxResult>>;
}
pub struct TxRequest {
    pub tx_id: TxId,                            // idempotency key: a retry with the same id applies at most once
    pub fences: Vec<(StableId, Epoch)>,         // EVERY participant's identity and current epoch
    pub ops: Bytes,                             // game-defined; the engine never interprets it
}
pub trait EventJournal: Send + Sync { fn append(&self, events: &[EconomicEvent]); }   // audit, dupe forensics; keyed by StableId
pub trait RoomStore: Send + Sync { /* save/load hibernated spaces and RPC room logs */ }
```

- `Persist::WriteBehind` components go into a dirty set flushed every `flush_interval` (default 30 s; New World batches about 800,000 writes every 30 s), and on logout, transfer and drain. The crash-loss window equals the interval; it is shown in the debug panel so designers know it.
- `Persist::WriteThrough` changes apply only after `commit` succeeds.
- Every write carries the entity's `StableId` and epoch. The engine ships no database driver: the game writes all SQL.
- **The value-transfer rule.** Any move of value between entities (a trade, mail with items, an auction, a loot split, zone-to-battle rewards) is **one** `WriteThrough` transaction that names every participant's `(StableId, Epoch)` in `fences`. The game's SQL checks all of them inside one database transaction, all or nothing. Never use two paired requests (debit on one node, credit on another): a retry, or a zombie node, can then credit without a matching debit. The participants may be owned by different nodes; the node running the trade logic collects their current epochs (by request) and submits the transaction, and a stale epoch simply fails it, so the game retries.
- **Reference SQL pattern** (shipped as `docs/persistence-sql.md`, with a matching `ledger_suite` scenario):

```sql
BEGIN;
-- 1. Idempotency: if this tx_id already committed, return its stored result instead.
INSERT INTO tx_log (tx_id, result) VALUES ($tx_id, NULL) ON CONFLICT (tx_id) DO NOTHING;  -- 0 rows: already done
-- 2. Lock every participant in a fixed order (by stable_id) and check every fence.
SELECT stable_id, epoch FROM entities WHERE stable_id = ANY($ids) ORDER BY stable_id FOR UPDATE;
--    abort unless every returned (stable_id, epoch) equals a fence in TxRequest.fences
-- 3. Move the value, guarded by current ownership.
UPDATE items SET owner = $buyer WHERE item_id = $item AND owner = $seller;   -- must touch exactly 1 row
UPDATE wallets SET gold = gold - $price WHERE stable_id = $buyer AND gold >= $price;
UPDATE wallets SET gold = gold + $price WHERE stable_id = $seller;
UPDATE tx_log SET result = $result WHERE tx_id = $tx_id;
COMMIT;
```

### 11.9 Failure handling and hotspots

- Sim node crash: lease expiry, restore from persistence at a new epoch, sessions held by gateways.
- Sim node partitioned but alive: it fences itself before its lease expires (section 11.4).
- Backplane partition between two nodes: handoffs between them abort (no `Ready`); entities stay with their current owner.
- Hotspots: the overload levers in section 9.5, plus an ops action to pin a hot space onto a dedicated node (EVE's reinforced nodes).
- The dilation factor is exposed to clients as "sim health".

---

## 12. Security

### 12.1 Server authority

- Every model defaults to server authority. `ClientAuthoritative` is per component, in `wire_hash`, and logged at startup.
- `Vis::Owner`, `Vis::Team` and `ServerOnly` data never reach other clients. An N1-core wire-capture test asserts it byte for byte (section 17.2).
- The server validates every input, message and RPC. Clients never compute outcomes for turn-based or transactional flows.
- Lockstep and rollback documentation and startup logs warn that every peer holds the full state.

### 12.2 Encryption

Every transport is encrypted (section 4.7). QUIC 0-RTT is off for game traffic. The in-memory transport is for tests and in-process hosts only. `ws://` works only to loopback hosts in dev builds.

### 12.3 Authentication and sessions

- An `AuthPayload` in the first message; the game's `Authenticator` decides. Tokens never go in URLs or logs.
- Resume tokens: 32 random bytes, single-use (atomic consume in the `SessionStore`), short-lived, bound to `(PeerId, ClientId)`, stored only as a hash, constant-time compare.
- Protocol and wire version checks happen before auth.

### 12.4 Rate limits

Token buckets in `net_core` (sans-I/O, driven by `NetInstant`). Defaults, all configurable:

| Stage | Limit |
|---|---|
| Pre-auth, per client address | 10 handshakes burst, 1 per second sustained; 4 pending handshakes; `Hello` within its per-variant limit (section 5.2); 5 s deadline. Relaxed (×4) while global pending handshakes are below 25% of the global cap |
| Pre-auth, global | 1,024 pending handshakes; above that, QUIC uses Retry (address validation) and WS returns 503 at the HTTP layer |
| Post-auth, per identity | logins per `ClientId` per minute (default 10), so a shared address never decides alone |
| Post-auth, per peer | messages per second per lane and per message kind (from `Limits` in the protocol); bytes per second upstream (default 32 kbit/s) |
| Per peer | spawn limit for client-requested spawns; RPC concurrency cap (default 8 in flight) |

Replies before auth are smaller than requests (anti-amplification).

**Finding the real client address (`ClientIpSource`).** Per-address limits misfire if the address is wrong. Behind the recommended L7 proxy or CDN every client has the proxy's address, so all players would share one bucket and a login spike after a restart would lock people out. Trusting `X-Forwarded-For` blindly lets attackers spoof it. So every listener and the axum adapter take a `ClientIpSource`:

```rust
pub enum ClientIpSource {
    Direct,                                                     // the socket's peer address (no proxy)
    ProxyProtocolV2 { trusted: Vec<IpNet> },                    // PROXY protocol v2 header, only from listed proxies
    Header { name: HeaderName, trusted: Vec<IpNet> },           // e.g. X-Forwarded-For or CF-Connecting-IP, only from listed proxies
}
```

- A header or PROXY header from an address outside `trusted` is ignored, and the socket address is used.
- **Bucket keys:** IPv4 by full address; IPv6 by its /64 prefix, with an extra aggregate bucket per /48, because an attacker can rotate addresses inside a /64.
- **Carrier-grade NAT** puts many mobile players behind one IPv4 address. The load-relaxed burst and the per-identity buckets above keep them from being locked out together; the global caps stay in force.
- A test runs the limits behind a reverse proxy with both a trusted and a spoofed header.

### 12.5 Input validation

- Bounded decoders (section 6.7), fuzzed.
- `Validate` hooks registered with each input, message and RPC (rate, range, legality) run before anything enters a buffer or reaches game code.
- Inputs too far in the future or past are rejected. Lag-compensation rewinds are clamped.
- A receiving node validates every handoff payload (schema, bounds, epoch).

### 12.6 Anti-cheat hooks

- `SuspicionSink` trait: the engine reports anomalies (rate violations, decode errors, rejected inputs, clamped rewinds, view times far from the server's estimate, desyncs, impossible movement flagged by validators, stale-epoch writes). The game decides to warn, kick or ban.
- Recordings (section 13.4) give reviewable evidence. Each compensated hit logs its rewind.

### 12.7 DDoS considerations

- The cheapest protection is architecture: only gateways are public; sim nodes, registries and databases sit on private networks.
- WebSocket gateways sit behind any L7 proxy or CDN, with `ClientIpSource` set (section 12.4).
- **Player IPs in peer-to-peer play.** Direct WebRTC exposes each player's public IP to the others through ICE candidates, which enables targeted DDoS of players. `relay_only` (TURN only, `iceTransportPolicy: "relay"`) is on by default for matches between strangers (section 2.10). Steam P2P through SDR hides IPs already. Listen servers on desktop without Steam expose the host's IP; the docs say so.
- UDP, QUIC and WebTransport need L4 protection from the host provider. Custom UDP proxying at Cloudflare needs Spectrum on Enterprise as a paid add-on (https://developers.cloudflare.com/spectrum/protocols-per-plan/).
- Steam players get SDR, which hides server IPs and rate-limits traffic.
- Handshakes cost the server little before validation: QUIC Retry, small replies, early rejection by version and hash.

### 12.8 Secrets

- The engine never reads environment variables or secret files. The host passes keys and certificates in as values.
- Secret values use a `Secret<T>` wrapper whose `Debug` prints `[redacted]`.
- Client builds hold no secrets. The Steam Web API key, connect-token keys, TURN shared secrets and mTLS keys live only on servers.
- TURN credentials are short-lived (HMAC-based, time-limited), issued by the game backend per session.
- Connect-token and TURN keys support rotation (two valid keys at once).

---

## 13. Testing and tooling

**Ownership.** Per the brief, Codex owns the engine's test tooling: `net_sim`, `net_bots`, the wire golden vectors, `net-conform` and the fuzz targets. Carbon owns the harness and the conformance suites that come with each seam. So that both agents can work in parallel, these seams are pinned as hub decisions before N1-core starts: the `Connection` trait (which `Conditioned` wraps), the headless `ClientStack` API (which bots drive), the `Harness` API, and the vector file format.

### 13.1 Network simulator (`net_sim`, Codex)

`Conditioned<C: Connection>` wraps any connection and adds latency, jitter, loss, duplication, reordering, bandwidth caps and forced disconnects. It sits above I/O, so it behaves the same in the browser and on native.

- On datagram channels, loss drops the packet.
- On reliable stream transports (WebSocket), loss is emulated as TCP would show it: the "lost" frame is delayed by a retransmit timeout (at least 200 ms) and holds back everything behind it.

| Profile | Latency (one way) | Jitter | Loss | Reorder |
|---|---|---|---|---|
| `lan` | 1 ms | 0 | 0 | 0 |
| `good` | 15 ms | ±5 ms | 0 | 0 |
| `mobile_4g` | 40 ms | ±15 ms | 1% | 0.5% |
| `bad_wifi` | 75 ms (150 ms RTT) | ±20 ms | 2% | 1% |
| `terrible` | 150 ms | ±50 ms | 10% | 3% |

Profiles switch at run time from the debug panel or the bot runner. Seeded, so every run is reproducible.

### 13.2 Harness and conformance suites (`net_testkit`)

- `Harness`: one server and N clients in one process on the in-memory transport with a virtual clock. Deterministic and fast.
- Suites: `transport_suite`, `lanes_suite`, `endpoint_suite`, `rpc_suite`, `replication_suite`, `backplane_suite`, `ledger_suite`, `handoff_suite`, `wire_vectors`.
- Async server code (gateway, backplane) can also be tested under `turmoil` (simulated network and time for tokio).

### 13.3 Headless bots (`net_bots`, Codex)

- The real client stack with no renderer or audio, driven by `BotBrain`.
- **Thousands per machine** need a shared runtime, not one thread and one `App` loop per bot: bots use `Driver::Shared` on one multi-thread tokio runtime (section 4.8), and a scheduler steps many bots' client stacks per tick on virtual or batched time. Target (N1-plus): 2,000 bot clients at `mmo_grid()` rates on one 8-core machine using at most 50% of its CPU.
- Scenarios: soak (hours), login spike, hotspot (everyone to one tile), border dance (cross borders repeatedly), chaos (kill a node or gateway mid-run), network profiles from 13.1.
- Load tests are necessary, not sufficient: bot behaviour differs from players (https://www.codeofhonor.com/blog/scaling-guild-wars-for-massive-concurrency).

### 13.4 Recording and deterministic replays (`net_core::record`)

- A tap at the `Connection` boundary writes timestamped frames.
- `ReplayConnection` plays a recording back into the real client, giving replays and kill-cams with no extra format.
- Deterministic spaces record the seed, initial snapshot and inputs. Spaces can also record inputs per tick with their seed, so bugs found under load replay locally.

### 13.5 Stats overlay

`net_app` with `debug` adds an `engine_debug` panel: net graph (RTT, jitter, loss, bytes), lanes with queue depth and effective delivery, the transport in use, conditioner controls, prediction corrections, interpolation buffer depth, entity relevancy view and the persistence loss window.

### 13.6 Golden tests and fuzzing

- Every `docs/wire/vectors/*.hex` vector decodes to its expected value and re-encodes byte for byte, on native and on wasm.
- Every decoder has a fuzz target in a separate `fuzz/` workspace (kept out of the shipped dependency graph).
- Property tests (`proptest`) for lanes (any loss pattern delivers reliable messages exactly once and in order), replication (random back-pressure, coalescing on other lanes, hidden-tab drops and handoffs leave client state equal to server state, section 6.5) and handoff (random crossings with injected crashes: one writer, no lost or duplicated items).

### 13.7 CI matrix

| Job | Runs on | Frequency |
|---|---|---|
| fmt, clippy `-D warnings`, unit tests | Windows, Linux, macOS | every commit |
| `cargo deny check` (licences, bans, sources **and advisories**) once per facade feature set, not only the default graph (`deny.toml` has `all-features = false`, so optional networking crates are otherwise never checked) | Linux | every commit |
| `cargo check` per recipe's minimal feature set, plus `cargo tree` assertions (section 3.4) | Linux | every commit |
| wasm build of every client crate and example | Linux | every commit |
| conformance suites on wasm (`wasm-bindgen-test`, headless Chrome and Firefox) | Linux | every commit |
| wire golden vectors, native and wasm | Linux | every commit from N1-plus |
| cross-target determinism: replay one input log on native and wasm, compare hashes per tick | Linux | every commit from N3 |
| GGRS SyncTest, native and wasm | Linux | every commit from N3 |
| browser interop, WebSocket paths (Playwright: Chromium, Firefox, WebKit) | Linux | nightly from N1-core |
| Safari: real Safari 26.4+ driven through `safaridriver` (WebDriver) on macOS runners, for WebSocket from N1-core and WebTransport from N2. Playwright's WebKit is not Safari, and WebKit enables WebTransport only on platforms with Apple's Network.framework (https://bugs.webkit.org/show_bug.cgi?id=303453), so the Linux WebKit build cannot test it. The macOS setup must be proven working before N2 starts | macOS | nightly |
| WebTransport in Chromium and Firefox (Playwright); WebRTC Chromium↔Firefox | Linux | nightly from N2 / N3 |
| performance gates (tick p99, bandwidth, bot CPU) on a dedicated runner; pull requests get regression-relative checks (fail on more than 20% worse than `main`) instead of absolute numbers, because shared runners are too noisy for a 5 ms p99 | dedicated Linux runner | nightly |
| fuzz, 10 minutes per target | Linux | nightly |
| bot load scenarios at phase scale | Linux | nightly |
| wasm size per facade feature set: reported, and **asserted** for the N1-core client set (≤ 300 KB Brotli, section 15.1) | Linux | every commit |

---

## 14. Observability

### 14.1 Per-connection stats

`ConnStats`: smoothed RTT (`srtt`), jitter (`rttvar`, the RFC 6298 mean deviation; section 7.3), loss ratio, bytes in and out per second, packets per second, queue bytes per lane, effective delivery per lane, transport kind, time connected, resume count. On native QUIC it adds quinn's path stats; in browsers it uses engine-level signals, because WebTransport `getStats()` is not available in most browsers (section 5.9).

### 14.2 Metrics

Through the `metrics` facade with stable names. The game installs the exporter (Prometheus, OpenTelemetry); the engine never does. With no recorder installed the calls are no-ops.

| Area | Metrics |
|---|---|
| Connection | `net.conn.rtt_ms`, `net.conn.jitter_ms`, `net.conn.loss_ratio`, `net.conn.bytes_in_per_s`, `net.conn.bytes_out_per_s`, `net.conn.queue_bytes{lane}`, `net.conn.transport{kind}` |
| Session | `net.session.handshakes_total{result}`, `net.session.auth_ms`, `net.session.resumes_total{result}`, `net.session.rate_limited_total{stage}`, `net.session.decode_errors_total` |
| Replication | `net.repl.bytes_per_frame`, `net.repl.entities_relevant`, `net.repl.entities_sent`, `net.repl.max_priority_age_ticks`, `net.repl.rebaselines_total`, `net.repl.baseline_bytes`, `net.repl.frames_lost_total`, `net.repl.frames_skipped_backpressure_total` |
| Client | `net.client.mispredictions_per_s`, `net.client.correction_size`, `net.client.interp_underruns_total`, `net.client.extrapolated_ms`, `net.client.rollback_depth`, `net.client.desyncs_total` |
| Space | `net.space.tick_ms` (p50, p99), `net.space.overruns_total`, `net.space.dilation`, `net.space.inputs_late_total`, `net.space.inputs_early_total`, `net.space.entities{role}`, `net.space.players` |
| Cluster | `net.cluster.handoffs_total{result}`, `net.cluster.handoff_ms`, `net.cluster.reroutes_total`, `net.cluster.backplane_queue_bytes`, `net.cluster.ledger_conflicts_total` |
| Persistence | `net.persist.dirty_entities`, `net.persist.flush_lag_ms`, `net.persist.commit_ms`, `net.persist.fence_rejects_total` |
| Lag compensation | `net.lagcomp.rewind_ms`, `net.lagcomp.clamped_total`, `net.lagcomp.view_time_rejected_total` |

### 14.3 Tracing and logs

- Net crates use `tracing` with its `log` feature on, so events still reach the engine's existing `log` output (browser console, stderr) when no tracing subscriber is installed.
- One correlation ID per session follows a player from gateway to node, through handoffs, to persistence.
- Logs never contain tokens, keys or message bodies by default.

### 14.4 Player-visible health

The dilation factor and a simple connection-quality value (from RTT, jitter and loss) are exposed to game UI.

---

## 15. Platform notes

### 15.1 Web (`wasm32-unknown-unknown`)

- **No threads by default.** ADR-0001 keeps the engine single-threaded to avoid `SharedArrayBuffer` and COOP/COEP headers. Networking runs on browser callbacks into queues, drained on the fixed tick (section 4.8).
- **No raw sockets and no listening,** except WebRTC. A browser can host only over WebRTC.
- **Async in the browser** uses `wasm-bindgen-futures::spawn_local`; no tokio.
- **Clocks:** `std::time::Instant` panics on wasm. Use `web-time` (already in the workspace).
- **Randomness** (resume tokens on browser hosts, WebRTC IDs): `getrandom` needs its JavaScript backend enabled for wasm, as its documentation requires for the pinned version.
- **WebTransport** needs `--cfg=web_sys_unstable_apis` for the wasm target, plus hand-written externs for members `web-sys` lacks (`reliability`, `getStats`). Safari and iOS below 26.4 have no WebTransport: they get WebSocket. `requireUnreliable` is not implemented in Chrome, and `getStats()` is not usable in Chrome or Firefox (section 4.3, section 5.9).
- **Hidden tabs** throttle timers to once per second and stop animation frames. Client-only apps pause; host roles never pause and are best-effort (sections 5.5 and 10.6). Hidden-tab messages and the receive-queue cap run from browser callbacks, not the tick.
- **Mobile browsers** drop sockets when backgrounded or when the network changes. Resume tokens make the return quick.
- **Mixed content:** pages served over HTTPS must use `wss://` and `https://`.
- **Size:** report the Brotli `.wasm` size added by each facade feature set. Budget: the N1-core client set (`net-client-app`, `net-ws`, `net-rpc`, `net-replicate`, `net-interest`) adds at most 300 KB Brotli, asserted in CI; exceeding it needs an ADR. Keeping server-only registrations out of the client (section 6.2) also keeps them out of this number.

### 15.2 Desktop

- Native clients run network I/O on one dedicated thread with a current-thread tokio runtime, or on a runtime the host supplies (section 4.8).
- A listen server on Windows triggers the Windows Firewall prompt the first time it binds a public port. Prefer Steam P2P or a relay for player-hosted sessions where possible, and document the prompt.
- QUIC connection migration keeps desktop sessions alive across Wi-Fi changes.

### 15.3 Steam and Steam Deck

- `net_steam` uses the Steamworks client owned by `engine_steam` (desktop only, `steam` feature).
- Steam P2P (`ConnectP2P` / listen socket) handles NAT for listen servers. SDR protects dedicated servers: they need a public IP accepting unsolicited UDP from relays, a certificate and, ideally, a game coordinator issuing relay tickets. FakeIP cannot be combined with ticket auth. The relay-ticket calls are not wrapped by `steamworks` 0.13, so plan on `steamworks-sys` for the game-coordinator flow and confirm the bindings at N4 kickoff (https://docs.rs/crate/steamworks/latest/source/src/networking_sockets.rs).
- Steam's own lanes, reliability and fragmentation are used directly (section 4.4).
- When Steam is not running or the player is offline, the `ConnectPlan` falls back to QUIC, then WebSocket.
- Steam Deck runs the Windows build through Proton or a native Linux build; both use the same code. Test at 1280×800 with the debug panel.
- The Steamworks SDK redistributable is under Valve's terms. Keep `net_steam` optional and record a cargo-deny note.

---

## 16. Rust crates to build on or learn from

Building native QUIC from source requires a C toolchain for AWS-LC. This includes building Studio, the MCP server and the native binaries packaged for download. Running the prebuilt downloads requires no C toolchain.

The current native QUIC dependencies below use the SPDX expressions from their resolved crate manifests. The workspace `deny.toml` checks a permissive licence allowlist and has no package ban on AWS-LC. It sets `all-features = false`, so check the graph with `engine_net/quic` enabled. The manifest declarations alone do not establish licence approval. The wasm column refers to browser builds.

| Crate | Licence | wasm | Decision | Why |
|---|---|---|---|---|
| `tokio` | MIT | no | use (native drivers, server) | The standard async runtime; the first game's server already uses it |
| `axum` | MIT | no | use behind `axum` feature | Embedding in the first game's server |
| `tokio-tungstenite` / `tungstenite` | MIT / MIT OR Apache-2.0 | no | use (native WS client and plain listener) | Mature. Only `tungstenite = 0.30` is in the workspace today; `tokio-tungstenite` is new and comes with the ADR in section 3.5 |
| `web-sys`, `wasm-bindgen`, `js-sys`, `wasm-bindgen-futures` | MIT OR Apache-2.0 | yes | use | Browser WebSocket, WebTransport, WebRTC |
| `web-time` | MIT OR Apache-2.0 | yes | use | Clocks that work on wasm |
| `bytes`, `bitflags`, `glam` | MIT; MIT OR Apache-2.0 | yes | use | Buffers, flags, maths (glam already chosen) |
| `hecs` | MIT OR Apache-2.0 | yes | use only in `net_app` | The engine's world model (ADR-0001) |
| `serde`, `postcard` | MIT OR Apache-2.0 | yes | use | Byte-aligned codec escape hatch with a documented wire format |
| `quinn` 0.11.12 | MIT OR Apache-2.0 | no | use `rustls-aws-lc-rs` | Native QUIC and WebTransport host |
| `rustls` 0.23.46 | Apache-2.0 OR ISC OR MIT | no | use `aws_lc_rs` | Explicit TLS 1.3 provider and key exchange groups (section 4.7) |
| `aws-lc-rs` 1.20.0 | ISC AND (Apache-2.0 OR ISC) | no | use via Quinn and rustls | Hybrid key exchange and TLS cryptography |
| `aws-lc-sys` 0.48.0 | ISC AND (Apache-2.0 OR ISC) AND Apache-2.0 AND MIT AND BSD-3-Clause AND (Apache-2.0 OR ISC OR MIT) AND (Apache-2.0 OR ISC OR MIT-0) | no | use via `aws-lc-rs` | Native AWS-LC bindings |
| `ring` 0.17.14 | Apache-2.0 AND ISC | no | use directly | Development certificate generation and SHA-256 pins |
| `rustls-platform-verifier` 0.7 | MIT OR Apache-2.0 | no | planned for native QUIC clients | Verify production Web PKI certificates through the OS trust store. Keep this dependency native-only to avoid pulling `webpki-root-certs` into browser builds. |
| `rcgen` 0.14 | MIT OR Apache-2.0 | no | planned for native servers | Generate short-lived ECDSA certificates for WebTransport certificate hashes and local development. |
| `ipnet` | MIT OR Apache-2.0 | yes | use in `net_core` | Trusted-proxy lists and IPv6 prefix keys for `ClientIpSource` |
| `web-transport-proto` 0.7.0 | MIT OR Apache-2.0 | no | use (pinned) | HTTP/3 settings, CONNECT and capsules on the shared Quinn endpoint |
| `web-transport` / `web-transport-wasm` | MIT OR Apache-2.0 | yes (unstable cfg) | learn | Frequent breaking releases; our wasm client binds `web-sys` directly (about six calls) |
| `wtransport` 0.7 | MIT OR Apache-2.0 | no | learn (fallback option) | Good server crate, but owns its endpoint, which complicates port sharing |
| `matchbox_socket` 0.15 | MIT OR Apache-2.0 | yes | wrap on wasm; on native only through a pinned patch (see below) | WebRTC P2P on both targets, optional GGRS integration. Native build problems: it enables `async-tungstenite` with `futures-rustls-webpki-roots` (brings `webpki-roots`, `CDLA-Permissive-2.0`) and runs `webrtc` and `async-tungstenite` on the smol runtime, a second executor next to tokio (https://github.com/johanhelsing/matchbox/blob/main/matchbox_socket/Cargo.toml). Its builder also has no ICE transport policy, which `relay_only` needs |
| `matchbox_signaling` 0.15 | MIT OR Apache-2.0 | no | dev and standalone use only | Its entry points bind their own socket (https://docs.rs/matchbox_signaling/latest/matchbox_signaling/struct.SignalingServer.html), so it cannot mount on the game's axum router. `net_webrtc`'s `signal-server` feature implements a small signaling route on `net_server` that speaks `matchbox_protocol` |
| `webrtc` (webrtc-rs) 0.21 | MIT OR Apache-2.0 | no | indirect (through matchbox on native) | Full native stack |
| `str0m` 0.26 | MIT OR Apache-2.0 | no | later (N6); fallback for native WebRTC if the matchbox patch fails | Sans-I/O WebRTC endpoint |
| `ggrs` 0.13 | MIT OR Apache-2.0 | yes | wrap in `net_det` | Safe-Rust GGPO; request-based API fits any loop; pluggable socket. Depends on `bincode` 1.3 (unmaintained, RUSTSEC-2025-0141, https://rustsec.org/advisories/RUSTSEC-2025-0141) and `instant` 0.1 (unmaintained, RUSTSEC-2024-0384, https://rustsec.org/advisories/RUSTSEC-2024-0384.html) (https://github.com/gschup/ggrs/blob/main/Cargo.toml). Plan: an upstream PR moving to `web-time` and `postcard`, or a pinned fork; until then, dated advisory ignores in `deny.toml` |
| `steamworks` 0.13 | MIT OR Apache-2.0 (SDK under Valve terms) | no | use through `engine_steam`; `steamworks-sys` for relay tickets | Networking sockets, SDR, auth tickets |
| `fixed`, `libm` | MIT OR Apache-2.0 | yes | use in `net_det` | Fixed point and portable maths for determinism. `fixed` has no trigonometry, so `net_det` ships its own fixed-point trig. `glam`'s `scalar-math` and `libm` features only under the `det-float` opt-in (section 8.9) |
| `chacha20poly1305` | MIT OR Apache-2.0 | yes | use in `net_udp` (N6) | AEAD for netcode-style UDP |
| `getrandom` | MIT OR Apache-2.0 | yes (JS backend) | use | Tokens and keys |
| `tracing`, `metrics` | MIT | yes | use (facades) | Spans and metrics; host picks the exporter |
| `futures` | MIT OR Apache-2.0 | yes | use | `BoxFuture`, streams |
| `turmoil`, `proptest`, `wasm-bindgen-test` | MIT; MIT OR Apache-2.0 | dev only | use in tests | Simulated tokio networks, property tests, browser tests |
| `renet2` / `renetcode2` | MIT OR Apache-2.0 | partial | learn; maybe reuse `renetcode2` in N6 | Closest prior art for multi-transport servers; small adoption, old dependencies |
| `naia` | MIT OR Apache-2.0 | client | learn | ECS-agnostic core, rooms and scopes, tick-buffered and request channels, delegation |
| `lightyear`, `bevy_replicon`, `aeronet` | MIT OR Apache-2.0 | yes | learn | Prediction, interpolation, priority and IO-layer designs; Bevy-coupled, and the engine uses `hecs` |
| `laminar`, `ewebsock` | MIT OR Apache-2.0 | n/a | avoid | Unmaintained (2021) / stale pinned dependencies |
| `async-nats`, `redis`, `tonic` | Apache-2.0; BSD-3-Clause; MIT | no | outside the engine | Optional backplane or control-plane adapters in game or ops code |
| SpacetimeDB | BSL 1.1 | n/a | avoid | Not permissive |
| Veloren | GPL-3.0 | n/a | avoid | Not permissive; do not copy code |
| GameNetworkingSockets (C++) | BSD-3-Clause | no | learn | No SDR or Steam auth in the open-source build |

**Decisions recorded for N3 (native WebRTC and GGRS).**

- **Native WebRTC:** first, an upstream PR to `matchbox_socket` that (a) makes the TLS roots feature selectable so native builds can use `rustls-platform-verifier` instead of `webpki-roots`, (b) exposes the ICE transport policy, and (c) allows the tokio runtime features of `webrtc` and `async-tungstenite`. Until it is merged, `net_webrtc` pins a patched fork. If that fails, native WebRTC uses `webrtc-rs` or `str0m` directly. Accepting a `CDLA-Permissive-2.0` exception instead is the owner's call (section 18).
- **smol runtime:** if the tokio features cannot be used, smol is accepted only inside `net_webrtc` on native, on its own thread, and noted in the ADR.
- **GGRS:** as in the table: upstream PR or pinned fork for `web-time` and `postcard`; dated advisory ignores until then.
- **cargo-deny** runs per facade feature set with advisories on (section 13.7), so these problems are caught by CI, not by reading manifests.

---

## 17. Phased roadmap

### 17.1 Mapping to engine milestones

| Phase | Engine milestone | Delivers | Unlocks |
|---|---|---|---|
| N0 | During M0–M4 | Request #3; the N0 items in section 3.5 (network entities not scene-owned; `FixedPreUpdate` and `FixedPostUpdate` stages); hub decisions pinning the test-tooling seams (section 13) | Nothing designed out |
| N1-core | M5 (networking part) | The first game online over WebSocket: shared world, grid movement, turn-based battles as attached instances, trading by RPC | The first game end to end, every browser and desktop |
| N1-plus | M5.1 and later, when a game needs each part | Bit-packing codec, schema export, wire spec and vectors, `net-conform`, lobby, hibernate, rate tiers, record and replay, in-memory ledger and registry, headless runner, bots at scale | Async turn-based, bigger worlds, foreign servers |
| N2 | M6 | FPS-grade transports, prediction, interpolation, lag compensation | FPS, action, fast MMO movement |
| N3 | M7 | Determinism, rollback, lockstep, WebRTC, listen and browser hosts, host migration | Fighting, RTS, browser P2P, co-op |
| N4 | M8 (can move earlier for a Steam launch) | Steam Networking Sockets | Steam co-op and SDR |
| N5 | M9 (N5a can move earlier if the first game needs more than one process) | Clustering: N5a multi-process static zones; N5b seamless grid with ghosts and live handoff | Sharded MMO |
| N6 | Optional, on evidence | Dynamic cells, gateway-side replication, `net_udp`, `str0m` endpoint | Extreme scale, maximum native control |

Each phase lands with an example and a bot test that exercise it. Nothing later changes an earlier phase's public API except by addition. The brief's M5 also holds asset bundles, storage, the Steam crate, the overlay, release profiles and a phone performance report, and Carbon also owns the first game's server; that is why N1 is split.

### 17.2 N1-core: the first game online

**Ships (Carbon):**

- `net_core`: vocabulary, `Connection`/`Endpoint`/`NetModel`, in-memory transport, token buckets, `ClientIpSource`, `IdBlockSource` (`TimeSeededIdBlocks`, `MemIdBlocks`), `WinnerStore` trait.
- `net_session` in stream mode: lanes (with `can_send` and `poll_dropped`), handshake with `wire_hash`, auth request and resolve, keepalive and the hidden-tab rules, reconnect, resume with the in-memory `SessionStore`, `Ping`/`Pong` with `server_hold_us`.
- `net_ws`: client on both targets, listener, axum adapter with pre-upgrade limits.
- `net_codec` and `net_codec_derive`, minimal: the `Protocol` registry with extension traits, stable names, `wire_hash` and `cluster_hash`, the postcard bridge with depth and length limits.
- `net_rpc`.
- `net_replicate`, minimal: push `set`, on-change sending, spawn and despawn, handles, views, acked baselines with `ReplAck`, the pull model, `Snap` and movement intent, the filter hook, commands with `last_processed_input`.
- `net_interest`: rooms, grid, hysteresis (one tier).
- `net_space`: zones and instances, attach and detach with view modes, transfer, `OnDemand` and `Fixed` ticks, `Replicated` and `RpcOnly` strategies, the single-node `OwnerRouter`.
- `net_server`: embedded mode, `NetHandle` (`ready`, `shutdown`, `adopt_stream`, `adopt_authenticated`), `axum::routes::<S>()`.
- `net_app`: `NetClientPlugin`, `NetClock`, per-view entity maps, `WinnerStore` on `LocalStorage`.
- `engine_net` facade with `turn_based()` and `mmo_grid()`.

**Ships (Codex):** `net_sim` basic (latency, jitter, loss, TCP-style loss emulation; `lan`, `good`, `bad_wifi`), the conformance suites in `net_testkit` around Carbon's `Harness`, basic `net_bots`, fuzz targets for session control, chunk framing and the postcard bridge.

**Examples:** `net_echo`, `net_grid_world`, `net_embed_axum`.

**Order:** N1a (`net_core`, `net_session`, `net_ws`, harness, `net_echo`), then N1b (codec, RPC, replication, interest, spaces, server, client plugin), then N1c (examples, bots, CI jobs). **Rough size:** 15–20 thousand lines including tests for Carbon, plus Codex's tooling. This is an estimate for planning, not a commitment.

**Acceptance tests (N1-core):**

1. `net_echo`: Chrome and Firefox (Playwright), Safari (`safaridriver` on a macOS runner) and a desktop client each echo 10,000 messages through a native server, in order, none lost.
2. Transport, lanes and endpoint suites pass on native and in headless Chrome and Firefox.
3. Forced disconnect mid-session: the client reconnects and resumes the same `PeerId` within 3 s; an idempotent RPC sent twice across the reconnect applies once.
4. A `wire_hash` mismatch is rejected before the `Authenticator` is called. Changing a server-only setting (a write-behind interval) changes `cluster_hash` and not `wire_hash`.
5. **Abuse.** From one IP, 1,000 connection attempts per second, each completing TLS and the WebSocket upgrade and then sending garbage, a `Hello` with a wrong `wire_hash`, an oversized `Hello`, or nothing. Run in mode 1 (engine listener) and mode 2 (axum route, limits applied before the upgrade). The server's tick p99 stays within test 6's 5 ms budget, the rate-limit counters show the attempts, and a legitimate client from another IP connects within 1 s. Repeated behind a reverse proxy with `ClientIpSource::Header`: a spoofed header from an untrusted address is ignored.
6. **`net_grid_world`:** 300 bots walking a 128×128-tile zone with 16×16-tile cells at a 10 Hz server tick. Bandwidth is measured as L1 packet bytes handed to the transport (after lane framing; before WebSocket framing, TLS and TCP/IP): average ≤ 16 kbit/s per client, p99 ≤ 32 kbit/s (the `mmo_grid()` budget, section 9.4). Server tick p99 ≤ 5 ms on the dedicated performance runner (nightly gate, section 13.7).
7. The same world under `bad_wifi` (150 ms RTT, 2% loss emulated as TCP retransmit delay): no remote character's rendered position jumps more than one tile in one frame; no remote movement stalls longer than 500 ms at p99; the own-step audit shows zero extra and zero lost steps (every command applied exactly once).
8. **Battles.** 100 concurrent two-player turn-based instances over RPC with turn timers, entered by `attach`. A client offline for 30 s mid-battle resumes with the missed events replayed by version. Separately, one bot does 100 enter-and-leave battle cycles: observers in the zone see its avatar the whole time (zero despawns), and each return update for a 64-entity zone view is at most 4 KB and applied within 1 s.
9. **Hidden tab** for 45 s with 64 visible entities: the session survives (liveness switched to `hidden_grace`; keepalives from the browser timer). On return the client is current within 1 s; with `dropped_state` forced, the full re-baseline of those 64 entities completes within 2 s at the `mmo_grid()` budget.
10. **Visibility.** A wire capture of every other client's connection contains zero bytes of `Vis::Owner`, other-team `Vis::Team` or `ServerOnly` components.
11. **Embedding.** `net_embed_axum` passes: the game's own router and state on a current-thread runtime, graceful drain within 10 s, and `cargo tree` shows that `net_server` enables no tokio `rt-multi-thread` or `macros`.
12. **Local latency.** The player's own grid step starts on the same local frame whether the server ticks at 10 Hz or 30 Hz (section 7.2).
13. **Size and safety.** The N1-core client feature set adds at most 300 KB Brotli (CI assertion). Nightly fuzzing of session control, chunk framing and the postcard bridge finds no panic.
14. **Modularity.** `cargo tree` for the RPC-only server feature set contains no `net_replicate`, `net_interest`, `ggrs`, `hecs` or `engine_core`, and the `Protocol` test builds with `net_rpc` alone.

### 17.3 N1-plus: the rest of the shared-world toolkit

**Ships:** bit-packing derive (quantisation, `NetDelta`) and schema export; `net_persist` traits with hibernate and `RoomStore`; lobby spaces; rate tiers and per-cell shared lists; `net_core::record` and `ReplayConnection`; in-memory ledger and registry; `App::headless()` and the headless runner; all `net_sim` profiles and bots at scale (Codex). Only if wire-only mode 4 is chosen or a foreign server is planned: the Profile R spec (Carbon), vectors and `net-conform` (Codex). **Rough size:** 8–12 thousand lines.

**Acceptance tests (N1-plus):**

1. **Hotspot.** 500 bots on one screen plus 2,000 NPCs in one zone: server tick p99 ≤ 10 ms at 10 Hz; per-client downstream p99 ≤ 32 kbit/s thanks to `max_visible` (256) and tiers; no entity waits more than 20 send ticks for an update (priority accumulator).
2. **Async resume.** An async turn-based room hibernates; the server process restarts; a fresh session two simulated days later resumes by `(room_id, last_version)` with every event.
3. **Lobby to match.** 8 players in a `Lobby` ready up; a `Match` space is allocated and all 8 transfer within 2 s.
4. **Identity.** `ledger_suite`'s "restart the server, spawn, load" test passes (section 8.1).
5. **Bots at scale.** 2,000 bot clients at `mmo_grid()` rates on one 8-core machine using at most 50% of its CPU.
6. **Replays.** A recorded 10-minute session replayed into the client reproduces the same entity states at every frame.
7. If mode 4 is chosen: `net-conform` Profile R passes against the engine's own server, and every wire vector decodes on native and wasm.

### 17.4 N2: FPS-grade prediction and lag compensation

Ships: `net_wt` and `net_quic` on one UDP port; datagram-mode lanes, fragmentation and congestion budgets; full clock sync and time dilation; `net_replicate` full (priority accumulator, budgets, tiers with per-tier interpolation, Hermite option); `net_predict` with `lagcomp`; `Time::set_fixed_hz`; `fps()` and `coop()` presets; Profile U; example `net_arena` (a top-down 2D shooter test scene with placeholder art).

Acceptance tests:

1. 16 clients (bots plus one real client) at 60 Hz tick and 30 Hz send under `bad_wifi` (150 ms RTT, ±20 ms jitter, 2% loss): fewer than one own-avatar correction per 10 s of free movement, and no visible correction larger than one internal pixel after smoothing.
2. Interpolation underruns below one per minute per client in that test, for every tier.
3. **Lag compensation.** Rewind = one-way latency + prediction margin + interpolation delay (section 8.8); at 250 ms RTT, ±20 ms jitter and 30 Hz send that is about 255 ms, inside the 400 ms cap. A bot aiming exactly at a target's rendered position registers at least 99% of hitscan hits at RTT up to 250 ms. Tested separately: a client reporting a view time more than 2 ticks from the server's estimate is clamped and reported to `SuspicionSink`, and a rewind beyond `max_rewind` is clamped and logged.
4. Downstream ≤ 96 kbit/s per client at p95.
5. With UDP blocked in CI, the browser client falls back to WebSocket within 3 s and `effective(State)` reports emulation.
6. One UDP port serves browser WebTransport and desktop QUIC clients in the same session.
7. The same tests pass in Chromium and Firefox through Playwright on Linux, and in real Safari 26.4+ through `safaridriver` on macOS (section 13.7).
8. **Dilation.** With time dilation active, the predicting client's state is bit-identical to the server's for the same inputs.
9. **`coop()`.** 4 clients in a co-op space on a dedicated server under `bad_wifi` for 10 minutes: the limits of tests 1 and 2 hold, and downstream ≤ 96 kbit/s at p95 (the `coop()` budget).

### 17.5 N3: rollback, lockstep and peer-to-peer

Ships: `net_det` (determinism kit with fixed-point trig, `lockstep` with adaptive delay, `rollback` over GGRS with `RollbackId`, SyncTest harness), `net_webrtc` with the signaling route, TURN configuration and `relay_only`, `Relay` spaces, listen servers and browser hosts (`NetHostPlugin`), listen-server host migration with the backup view, `fighting()` and `rts()` presets.

Acceptance tests:

1. Two browsers (Chromium and Firefox) play a 10-minute rollback match over WebRTC at 100 ms RTT with input delay 2: zero desyncs with desync checks every 10 frames; prediction-window stalls (frames where GGRS will not advance) in under 1% of frames; frame time p99 under 16.7 ms. (Rollback depth is not tested: GGRS stalls rather than exceed its window, so that test could not fail.)
2. SyncTest for 10,000 frames passes on native and wasm, including a scenario that spawns and destroys entities every few frames.
3. A recorded 10-minute input log gives identical state hashes on native and wasm at every frame.
4. Four lockstep bots over a WebSocket relay under `bad_wifi` for 30 minutes: zero desyncs; the adaptive delay settles at 5 turns or fewer; turn stalls in under 1% of turns; a late joiner's hash matches within 2 turns.
5. A browser tab hosts three browser clients over WebRTC, with TURN forced for one of them. With `relay_only` on, no client's SDP contains a non-relay candidate.
6. A listen-server host leaves: the elected backup becomes host and play resumes within 5 s, with replicated entities, other players' owner-only components and `mirror_to_backup` state intact.
7. **Hidden host.** The browser host's tab is hidden for 60 s: clients stay connected and no client sees a state stall longer than 2 s. The measured host tick rate per browser is recorded in `STATUS.md`.
8. **Hidden peer.** A rollback peer's tab is hidden: it broadcasts `Hidden`, and the game's policy (pause, in the test) applies on every peer within 1 s.

### 17.6 N4: Steam

Ships: `net_steam` (P2P, SDR, lanes, auth tickets; `steamworks-sys` for relay tickets if needed), Steam entries in `ConnectPlan`.

N4 needs real Steam accounts, a Steam Deck and partner access, so its acceptance is a **manual run with a checklist**, recorded in `STATUS.md`, not a CI job:

1. Two Steam accounts, one on a Steam Deck, play a co-op listen-server session over Steam P2P.
2. A dedicated server behind SDR accepts Steam clients; its address is not visible to them.
3. A Steam ticket is validated by a sample `Authenticator`.
4. With Steam closed, the client falls back to QUIC, then WebSocket.
5. The relay-ticket bindings are confirmed (wrapped or through `steamworks-sys`).

### 17.7 N5: sharding

**N5a, multi-process static zones (level 2–3):** out-of-process gateway, shared `SessionStore`, `Backplane::Direct` (QUIC, mTLS), registry with lease self-fencing, persisted `IdBlockSource`, allocator, `StaticZones`, transfer with `Persisted` payload, copies with affinity placement, drain, server-to-server version negotiation by `cluster_hash`.

**N5b, seamless grid (level 4):** ghost publisher, cluster `OwnerRouter`, live handoff with quiesce, attempt IDs, ledger commit, `ClientViewState` and `ViewEnd`, `StaticGrid` with non-contiguous assignment, cluster clock, large bot runs.

Acceptance tests:

1. N5a: 2 gateways, 3 sim nodes, 1,000 bots. Zone change by save and load completes in under 1 s at p99. 10,000 transfers lose or duplicate no item (persistence audit).
2. N5a: killing a sim node restarts its zones elsewhere from persisted state within 15 s. Clients stay connected to their gateways and receive a zone-reload event.
3. N5a: draining a node with 500 players finishes in under 2 minutes with no disconnects.
4. N5a: killing a gateway: with the shared `SessionStore`, its clients resume on the other gateway within 3 s with the same `PeerId`, and a replayed resume token is rejected by both gateways.
5. N5b: 4 sim nodes, 2,000 bots; 500 of them cross a border every 10 s for one hour. Zero double writers (ledger audit; stale writes are rejected and counted, never applied). With no crash injected, zero lost or duplicated inputs and commands (sequence audit). Handoff p99 under 100 ms from `Prepare` to `Reroute`; freeze (one ledger round trip) p99 under 20 ms.
6. N5b: no visible pop. Observer clients record zero despawn/respawn events for crossing entities, and the crossing avatar's rendered position never moves more than its normal per-frame distance.
7. N5b: border hysteresis keeps a bot standing on a border to at most one handoff per 5 s.
8. **Dupe audit under chaos.** 10,000 two-party trades between players owned by different nodes, many during border crossings, with injected node crashes, a zombie node (lease expired, process alive, partitioned) and retried commits: zero items duplicated or lost (ledger and journal audit).
9. Rolling deploy: version N and N+1 nodes run together for an hour; handoffs happen only between nodes with the same `cluster_hash`; no errors.

### 17.8 N6: optional, on evidence

`DynamicQuadtree` partition maps, gateway-side replication (Photon style), `net_udp`, a `str0m` server WebRTC endpoint. Each item needs a load-test report showing the need and its own acceptance tests before work starts.

---

## 18. Risks and open questions for the owner

1. **Scope against one engineer.** 25 crates is a lot, even small ones, and Carbon also owns the first game's server. Mitigation: N1 is split, and only N1-core is needed to put the first game online; Codex builds the test tooling in parallel; every later phase is gated on a game that needs it, and N6 on load-test evidence. *Question:* may N2 (FPS) and N3 (rollback, lockstep) wait until the first game's online beta is stable? Default if no answer: yes. N1-core first, then N1-plus parts as the game needs them, then N5a if the first game needs more than one process, then N2–N4 in order.
2. **The first game's server and the engine repo.** Embedding (`net_server` in the game's axum app) is the recommended path, but it makes the game server depend on the engine repo (a path or git dependency, pinned to a tag) and on the engine's axum major version. The alternative is the game server speaking wire Profile R from its own code, which also pulls the wire spec, vectors and `net-conform` into the critical path. *Question:* is that dependency acceptable? Default: embed, pinned to engine release tags; the wire documents wait in N1-plus.
3. **Fast action on the web depends on WebTransport.** It is still a draft (about 92% browser coverage; Safari only from 26.4). Older iOS gets WebSocket, where action games feel worse. Browser diagnostics are thin (no congestion window, `getStats()` not usable in Chrome or Firefox). *Question:* must web action games support Safari below 26.4 with unreliable delivery? Default: no; a `str0m` WebRTC endpoint (N6) is the fix if needed.
4. **UDP hosting and DDoS cost.** WebSocket can sit behind a cheap L7 proxy. UDP, QUIC and WebTransport need provider-level protection, which costs money (for example Cloudflare Spectrum for custom UDP is Enterprise-only). The first game uses WebSocket only, so this applies from N2. *Question:* which host provider and budget for UDP games? Default: decide at N2.
5. **Steam.** N4 needs Steamworks partner access, an App ID and acceptance of Valve's SDK terms; SDR dedicated servers also need a game coordinator, and probably raw `steamworks-sys` bindings for relay tickets. *Question:* when is Steam access expected? Default: N4 stays after N3 unless a Steam date moves it earlier.
6. **How far sharding goes.** The plan stops at level 4 (static grid with ghosts and live handoff). Dynamic cells (level 5) and a separate state layer (level 6) are where SpatialOS-era projects failed on cost. *Question:* confirm level 4 as the ceiling unless load tests prove otherwise. Default: yes.
7. **Licence exception for native WebRTC.** `matchbox_socket`'s native build pulls `webpki-roots` (`CDLA-Permissive-2.0`, a permissive data licence that is not on the `deny.toml` allowlist). *Question:* accept a narrow exception for that one crate, or require the patch or another WebRTC stack (section 16)? Default: no exception; patch upstream or use `webrtc-rs`/`str0m` directly.
8. **Browser hosting is best-effort.** A hidden host tab is throttled by the browser, so browser-hosted co-op can stutter when the host switches tabs. *Question:* is best-effort acceptable, with dedicated or Steam hosting for anything that must be reliable? Default: yes.
9. **Rules the first game's server must follow.** Persistent entities need a game-issued `StableId`; every value transfer (trades, mail, rewards) must be one write-through transaction fenced on every participant (section 11.8); grid steps are commands. These are cheap now and expensive to retrofit. No question; this is a heads-up for whoever writes the first game's server.

---

## Sources

Transports and platforms
- caniuse, WebTransport: https://caniuse.com/webtransport
- MDN, WebTransport constructor (`requireUnreliable`, `serverCertificateHashes`): https://developer.mozilla.org/en-US/docs/Web/API/WebTransport/WebTransport
- MDN, Using WebRTC data channels: https://developer.mozilla.org/en-US/docs/Web/API/WebRTC_API/Using_data_channels
- IETF, WebTransport over HTTP/3: https://datatracker.ietf.org/doc/html/draft-ietf-webtrans-http3-17
- IETF, QUIC-LB: https://datatracker.ietf.org/doc/html/draft-ietf-quic-load-balancers
- RFC 6455, 9000, 9221, 6298 (RTT estimator), 3550 (for contrast only): https://www.rfc-editor.org/rfc/rfc6455 · https://www.rfc-editor.org/rfc/rfc9000 · https://www.rfc-editor.org/rfc/rfc9221 · https://www.rfc-editor.org/rfc/rfc6298 · https://www.rfc-editor.org/rfc/rfc3550
- MDN browser-compat-data for WebTransport (`getStats`, `reliability`, `requireUnreliable`): https://raw.githubusercontent.com/mdn/browser-compat-data/main/api/WebTransport.json
- WebKit WebTransport and Network.framework: https://bugs.webkit.org/show_bug.cgi?id=303453
- Chrome timer throttling in hidden pages: https://developer.chrome.com/blog/timer-throttling-in-chrome-88
- MDN, `RTCPeerConnection` constructor (`iceTransportPolicy`): https://developer.mozilla.org/en-US/docs/Web/API/RTCPeerConnection/RTCPeerConnection
- AWS NLB QUIC target registration (server ID, 17-byte connection IDs): https://docs.aws.amazon.com/elasticloadbalancing/latest/network/target-group-register-targets.html
- Crate manifests checked for licences and features: matchbox_socket https://github.com/johanhelsing/matchbox/blob/main/matchbox_socket/Cargo.toml · ggrs https://github.com/gschup/ggrs/blob/main/Cargo.toml · web-transport-quinn https://docs.rs/crate/web-transport-quinn/latest/source/Cargo.toml.orig · rustls-platform-verifier https://docs.rs/crate/rustls-platform-verifier/latest/source/Cargo.toml.orig · rcgen https://docs.rs/crate/rcgen/latest/features · steamworks https://docs.rs/crate/steamworks/latest/source/src/networking_sockets.rs
- RustSec advisories: https://rustsec.org/advisories/RUSTSEC-2025-0141 · https://rustsec.org/advisories/RUSTSEC-2024-0384.html · cargo-deny advisories: https://embarkstudios.github.io/cargo-deny/checks/advisories/cfg.html
- Rust `type_name` stability: https://doc.rust-lang.org/std/any/fn.type_name.html · axum `FromRef`: https://docs.rs/axum/latest/axum/extract/derive.FromRef.html
- Steam ticket buffer size (community bindings): https://github.com/philippj/SteamworksPy/issues/93
- Gaffer On Games, browsers and UDP: https://gafferongames.com/post/why_cant_i_send_udp_packets_from_a_browser/
- Gaffer On Games, reliability and congestion avoidance over UDP: https://gafferongames.com/post/reliability_ordering_and_congestion_avoidance_over_udp/
- web-transport-quinn `Request::accept`: https://docs.rs/web-transport-quinn/latest/web_transport_quinn/struct.Request.html
- quinn `EndpointConfig`: https://docs.rs/quinn/latest/quinn/struct.EndpointConfig.html
- AWS NLB QUIC passthrough: https://aws.amazon.com/about-aws/whats-new/2025/11/aws-network-load-balancer-quic-passthrough-mode
- Steam Datagram Relay: https://partner.steamgames.com/doc/features/multiplayer/steamdatagramrelay
- Valve GameNetworkingSockets: https://github.com/ValveSoftware/GameNetworkingSockets
- Cloudflare Spectrum per plan: https://developers.cloudflare.com/spectrum/protocols-per-plan/
- TURN usage: https://webrtchacks.com/usage-stats/
- Licences: ring https://lib.rs/crates/ring · webpki-roots https://lib.rs/crates/webpki-roots

Netcode models
- Fiedler: https://gafferongames.com/post/state_synchronization/ · https://gafferongames.com/post/snapshot_compression/ · https://gafferongames.com/post/snapshot_interpolation/ · https://gafferongames.com/post/deterministic_lockstep/ · https://gafferongames.com/post/fix_your_timestep/
- Gambetta, client-side prediction: https://www.gabrielgambetta.com/client-side-prediction-server-reconciliation.html
- Valve, lag compensation: https://developer.valvesoftware.com/wiki/Lag_Compensation
- Overwatch gameplay architecture and netcode (GDC 2017): https://gdcvault.com/play/1024001
- Halo: Reach networking (secondary summary): https://edgegap.com/blog/game-backend-deep-dive-halo-reach-netcode-host-migration
- Unity Netcode for Entities: https://docs.unity3d.com/Packages/com.unity.netcode@1.5/manual/intro-to-prediction.html · https://docs.unity3d.com/Packages/com.unity.netcode@1.5/manual/optimizations.html
- Unreal Iris: https://dev.epicgames.com/documentation/en-us/unreal-engine/introduction-to-iris-in-unreal-engine · Replication Graph: https://dev.epicgames.com/documentation/en-us/unreal-engine/replication-graph-in-unreal-engine
- GGPO: https://github.com/pond3r/ggpo/blob/master/doc/README.md · GGRS: https://github.com/gschup/ggrs · https://docs.rs/ggrs/latest/ggrs/trait.NonBlockingSocket.html · https://docs.rs/ggrs/latest/ggrs/struct.SessionBuilder.html
- Rapier determinism: https://rapier.rs/docs/user_guides/rust/determinism/ · bevy_ggrs architecture (`RollbackId`, entity remapping): https://github.com/gschup/bevy_ggrs/blob/main/docs/architecture.md
- naia: https://github.com/naia-lib/naia · rooms: https://naia-lib.github.io/naia/concepts/rooms.html · lightyear: https://github.com/cBournhonesque/lightyear · bevy_replicon: https://docs.rs/bevy_replicon/latest/bevy_replicon/ · matchbox: https://github.com/johanhelsing/matchbox · renet2: https://github.com/UkoeHB/renet2

MMO scale
- BigWorld server overview: https://howarduong.github.io/github.io/doc/html/server_overview/ch04.html
- New World architecture: https://aws.amazon.com/blogs/gametech/the-unique-architecture-behind-amazon-games-seamless-mmo-new-world
- Photon MMO backend: https://blog.photonengine.com/building-a-seamless-mmo-backend-across-machines/
- Albion Online architecture: https://es.slideshare.net/davidsalz54/albion-online-software-architecture-of-an-mmo-talk-at-quo-vadis-2016-berlin
- EVE time dilation: https://www.eveonline.com/news/view/introducing-time-dilation-tidi
- GW2 megaserver: https://www.guildwars2.com/en/news/introducing-the-megaserver-system/
- Boulanger, Kienzle and Verbrugge, interest management: https://www.sable.mcgill.ca/~clump/papers/boulanger-06-comparing.pdf
- Kleppmann, fencing tokens: https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html
- Agones fleet updates: https://agones.dev/site/docs/guides/fleet-updates/
- Scaling Guild Wars: https://www.codeofhonor.com/blog/scaling-guild-wars-for-massive-concurrency

---

## Review log

v2 applies two reviews of v1: netcode correctness (NC) and coverage and modularity (CM). Every issue is listed. "Applied" means the fix is in the sections named; "applied, modified" means the goal is met in a different way, with the reason. No issue was rejected outright. Facts that changed were re-checked against primary sources (MDN browser-compat-data, Chrome's throttling post, the AWS NLB guide, the matchbox and GGRS manifests, the matchbox builder docs).

| # | Reviewer, severity | Issue | Outcome | Where |
|---|---|---|---|---|
| NC1 | NC, must-fix | `LastSent` baselines with four places that drop or replace frames (WS coalescing, gateway, hidden-tab drop, handoff reordering) | Applied, using the reviewer's simpler alternative: `ReplAck` mandatory everywhere, acked baselines only, `LastSent` removed. Also: pull model in `net_replicate` (no State coalescing), gateways forward frames unmodified and in order, `ViewEnd` with gateway hold, full re-baseline after a hidden-tab drop. Handle reuse keeps "despawn acked + 2 s" because acks now always exist | 5.5, 5.7, 6.5, 6.6, 8.1, 8.4, 8.5, 11.3, 11.5 |
| NC2 | NC, must-fix | `NetId` reused as the persistence key after a restart or prefix reuse | Applied: game-issued `StableId` is the persistence, ledger and journal key; `NetId` comes from never-overlapping blocks (`IdBlockSource`, persisted high-water mark); restart test added | 8.1, 11.4, 11.8, 17.3 |
| NC3 | NC, must-fix | Dupe paths: in-flight commits during handoff, two-step value moves, flush/CAS order, zombie nodes | Applied: quiesce rule, single-transaction value moves fenced on every participant with reference SQL, fixed flush → CAS → load order, lease self-fencing, chaos dupe audit | 11.4, 11.5, 11.8, 17.7 |
| NC4 | NC, should-fix | Handoff loses buffered inputs and requests; freeze vs late-input rule; no attempt ID | Applied, modified: no freeze until the CAS (freeze is one ledger round trip, ≤ 200 ms), `attempt` on every message, `Commit` carries state delta, inputs and requests, T applies inputs one per tick and de-duplicates, T fetches `Commit` from S's forwarding pointer. Raising redundancy to 30 ticks is unnecessary: the freeze no longer spans the 500 ms `Ready` timeout, and inputs that reach S late are forwarded to T | 7.5, 11.5 |
| NC5 | NC, should-fix | Resume tokens held in one gateway's memory; `PeerId` uniqueness | Applied: `SessionStore` with atomic consume (shared in a cluster; otherwise documented re-login); `PeerId`s from `IdBlockSource` blocks | 5.6, 11.3, 11.5, 17.7 |
| NC6 | NC, should-fix | A pausing or throttled browser host freezes everyone | Applied, modified: host roles never pause; host tick driven by network events plus a Worker timer, measured by an N3 test rather than assumed (a Worker timer's rate is not documented for every browser); P2P peers broadcast `Hidden` with a game policy; best-effort documented | 2.3, 2.5, 5.5, 8.9, 10.6, 17.5 |
| NC7 | NC, should-fix | Datagram liveness timeout fires while a hidden tab is paused | Applied: `Hidden{true}` switches the timeout to `hidden_grace`; keepalives from a browser timer; WS Pong and transport keepalives count | 5.5 |
| NC8 | NC, should-fix | `Pong` has no hold field; RTP jitter misdescribed | Applied: `server_hold_us` in `Pong`, pings answered in `update()`; RFC 6298 estimator; jitter defined as `rttvar` everywhere | 5.2, 7.3, 7.4, 14.1 |
| NC9 | NC, should-fix | 250 ms rewind cap fails its own test; client can pick any view | Applied: rewind formula stated, `max_rewind` 400 ms, view-time check against the server's estimate (±2 ticks) with `SuspicionSink` reports; test restated | 2.2, 8.8, 17.4 |
| NC10 | NC, should-fix | One interpolation delay cannot serve tiered rates | Applied: per-tier delay, `InterpExtrap`/`Snap` for slow tiers, smooth tier changes; 250 ms engine cap with presets inside it | 2.2, 2.12, 7.4, 8.6, 9.4 |
| NC11 | NC, should-fix | Time dilation could change simulated dt | Applied: pacing only; bit-identical test | 3.5, 7.2, 17.4 |
| NC12 | NC, should-fix | Client fixed step tied to server tick (10 Hz input latency) | Applied with CM1: two clocks (`Time` and `NetClock`); rates tied only for predicted, rollback and lockstep spaces | 3.5, 7.2, 8.12, 17.2 |
| NC13 | NC, should-fix | Fixed lockstep delay cannot meet <1% stalls under `bad_wifi` | Applied: adaptive command delay (2–8 turns) from the slowest peer, optional unreliable-with-redundancy mode; "hides most TCP stalls" claim removed | 2.4, 7.6, 8.9, 17.5 |
| NC14 | NC, should-fix | `libm` alone does not make floats identical on native and wasm | Applied: fixed-point state with shipped fixed-point trig; floats only under `det-float` (glam `scalar-math` + `libm`); FMA banned; NaN canonicalised before hashing | 8.9, 16 |
| NC15 | NC, should-fix | A promoted host has only filtered, quantised replicas | Applied: unfiltered, exact backup view plus periodic snapshots; single arbiter elects the backup; losses documented | 2.5, 17.5 |
| NC16 | NC, should-fix | Direct WebRTC exposes player IPs | Applied: `relay_only` default for strangers; verified `matchbox_socket` 0.15's builder has no ICE policy, so a patch is planned | 2.10, 4.3, 12.7, 16 |
| NC17 | NC, should-fix | Per-IP limits misfire behind proxies, CGNAT and IPv6 | Applied with CM14: `ClientIpSource` (PROXY v2 or header from trusted proxies only), IPv6 /64 and /48 keys, load-relaxed bursts, per-identity buckets, proxy test | 4.1, 11.3, 12.4, 12.7, 17.2 |
| NC18 | NC, should-fix | `u16` stream length prefix too small for 64 KB RPC and 1 MiB Bulk | Applied: LEB128 varint prefix checked against the lane cap before allocating; boundary vectors | 5.8, 6.6 |
| NC19 | NC, should-fix | WebTransport `getStats()` unusable in Chrome and Firefox | Applied: re-checked in MDN browser-compat-data (Chrome preview only; Firefox throws; Safari 26.4); wasm budget from engine signals, `getStats` feature-detected | 5.9, 14.1, 15.1 |
| NC20 | NC, should-fix | Playwright WebKit on Linux cannot test WebTransport | Applied: real Safari via `safaridriver` on macOS runners; Playwright WebKit for WebSocket only; prove before N2 | 13.7, 17.2, 17.4 |
| NC21 | NC, minor | Chrome ignores `requireUnreliable`; usable datagram size overstated | Applied: re-checked (Chrome: not supported; `reliability` in Chrome 157+, Firefox 114+, Safari 26.4+); datagram probe fallback; 1,100-byte default; hand-written externs | 2.2, 4.3, 4.6, 5.8, 15.1 |
| NC22 | NC, minor | Cargo features can select the wrong QUIC provider | Set the AWS-LC provider explicitly on both TLS builders and enable only Quinn's `rustls-aws-lc-rs` provider feature | 4.7, 16 |
| NC23 | NC, minor | `steamworks` lacks relay-ticket calls | Applied: plan on `steamworks-sys`, confirm at N4 kickoff | 4.3, 15.3, 17.6 |
| NC24 | NC, minor | TURN share misquoted | Applied: "about 20% (22% of conferences, 2015–16 callstats.io data)", sized from own metrics | 2.10 |
| NC25 | NC, minor | AWS NLB QUIC claim unverified | Applied and re-checked: NLB routes by an 8-byte server ID and requires 17-byte target connection IDs (AWS NLB guide); the server ID's byte position is still unconfirmed, so the generator is configurable and checked at N5 kickoff | 11.3 |
| NC26 | NC, minor | Ack delay inflates RTT; resend floor; receive window | Applied: ack-only packets after 25 ms, `ack_delay` field, resend timer includes `max_ack_delay`, 1,024-message window, 64-message reorder cap | 5.7, 6.6 |
| NC27 | NC, minor | 1.8 ms step budget leaves no frame time; rollback-depth test cannot fail | Applied: ~1 ms per step plus save on a phone browser; test measures stalls and frame-time p99 | 8.10, 17.5 |
| NC28 | NC, minor | Postcard and per-peer resources unbounded | Applied: depth and length counters, no recursive types, fragment and reassembly caps, reorder caps, quinn stream limits | 5.8, 6.3, 6.7 |
| NC29 | NC, minor | Hash over `type_name` is unstable | Applied: stable names from the derive or registration | 6.2 |
| NC30 | NC, minor | Spawn ordering cannot satisfy cycles or out-of-interest references | Applied: resolve after the frame; `NetRef::NotVisible` | 8.1 |
| NC31 | NC, minor | Budget formula mixed bits and bytes | Applied: `bytes_per_frame = budget_bps / 8 / send_hz` | 8.4 |
| CM1 | CM, must-fix | Client `FixedUpdate` tied to the space's server tick; no rate in `OnDemand`; no setter | Applied (with NC12): `NetClock`, `Time::set_fixed_hz` only for predicted, rollback and lockstep spaces, defined `OnDemand` behaviour, local-latency test | 3.5, 7.2, 17.2 |
| CM2 | CM, must-fix | WS State coalescing breaks `LastSent`; no drop notification | Applied (with NC1): acked baselines only, pull model, `can_send`, `poll_dropped`, State coalescing rejected, proptest | 5.7, 6.5, 13.6 |
| CM3 | CM, must-fix | `Protocol` in layer 3 takes layer 4–5 settings | Applied: registry with per-kind extension map and `HashContributor`; extension traits per model crate; RPC-only test | 6.2, 17.2 |
| CM4 | CM, must-fix | "One simulation space per peer" leaves overworld → battle → overworld undefined | Applied: primary plus attached spaces as separate views with `ViewMode`; avatar stays in the zone; entities belong to views, not scenes; 100-cycle test | 2.8, 3.5, 8.1, 8.4, 10.3, 10.4, 11.6, 17.2 |
| CM5 | CM, must-fix | N1 too large for one engineer | Applied: split into N1-core (first game online) and N1-plus, each with its own tests and a rough size; wire docs and `net-conform` deferred unless mode 4 is chosen | 3.2, 6.6, 17.1–17.3, 18 |
| CM6 | CM, should-fix | Hidden coupling (`net_space`, `net_server` → gateway, facade `net`) | Applied, modified: optional features rather than trait-object strategies (keeps dependencies pointing down without a strategy trait below layer 4); `RpcOnly` strategy; `cluster` feature; `net-core` / `net-client-app` split; per-recipe CI checks and `cargo tree` assertions | 3.1, 3.4, 10.3, 11.2, 17.2 |
| CM7 | CM, should-fix | Owner routing cycle risk; undefined `set` on a non-local entity | Applied: `OwnerRouter` in `net_space`, implemented by `net_cluster`; `set` returns `NotOwner`; direct writes in non-partitioned spaces; principle 6 and summary reworded honestly | 1.3, summary, 10.4, 11.6 |
| CM8 | CM, should-fix | One hash forces server-only types into clients | Applied: `wire_hash` and `cluster_hash`; server-only registration compiled only on servers | 5.2, 5.3, 6.2, 11.7 |
| CM9 | CM, should-fix | Write-through fenced on one entity only | Applied (with NC3): `TxRequest.fences` lists every participant; reference SQL; cross-node trade audit | 11.8, 17.7 |
| CM10 | CM, should-fix | Missing-input repeat makes extra grid steps | Applied: `MissingInput` policy (default `Neutral`); grid steps are reliable sequenced commands on lane 8; test 7 audits steps | 5.7, 6.2, 7.5, 8.12, 17.2 |
| CM11 | CM, should-fix | Old-view frames, no gateway feedback, unroutable upstream | Applied: source stops emitting at the freeze and sends `ViewEnd`; acked baselines; `BudgetReport`; `RouteKey` in every chunk | 3.3, 5.7, 6.6, 11.3, 11.5 |
| CM12 | CM, should-fix | One thread and runtime per bot | Applied: `Driver::Shared`, batched bot ticks, 2,000 bots per 8-core target | 4.8, 13.3, 17.3 |
| CM13 | CM, should-fix | Rollback ignores spawned/despawned entities and references | Applied: `RollbackId`, spawn/despawn to match, reference remapping, SyncTest scenario | 8.10, 17.5 |
| CM14 | CM, should-fix | Per-IP limits behind proxies and CGNAT | Applied (with NC17) | 12.4 |
| CM15 | CM, should-fix | axum state type, version coupling, no drain, readiness or adoption | Applied: `routes::<S>()` with `FromRef`, `adopt_stream`, `adopt_authenticated`, `ready`, `shutdown(deadline)`, documented axum major, `net_embed_axum` test, no `rt-multi-thread`/`macros` | 5.10, 10.2, 17.2 |
| CM16 | CM, should-fix | Test tooling belongs to Codex | Applied: `net_sim` crate, `net_bots`, vectors, `net-conform`, fuzz marked Codex-owned; seams pinned as hub decisions | header, 3.1, 3.2, 13, 17.2 |
| CM17 | CM, should-fix | Unmeasurable or contradictory targets (a)–(i) | Applied: (a) measurement point named, p99 = budget; (b) "bogus" defined, budget given, mode 2 covered; (c) dedicated runner, regression-relative on PRs; (d) macOS Safari; (e) rewind formula and separate clamp test; (f) adaptive delay; (g) stalls and frame time instead of depth; (h) N4 is a manual checklist; (i) 64 visible entities fixed | 13.7, 17.2–17.6 |
| CM18 | CM, should-fix | Requirements with no test | Applied: hotspot, wire-capture visibility, hibernate → restart → resume, lobby → match, `coop()` under `bad_wifi`, embedding, wasm size assertion | 12.1, 15.1, 17.2–17.4 |
| CM19 | CM, should-fix | Optional dependencies can escape cargo-deny checks | Check the licence and advisory rules for each feature set. See the native WebRTC and GGRS patch plans and the explicit QUIC provider selection. | 4.7, 13.7, 16, 18 |
| CM20 | CM, should-fix | `Send` bounds block browser hosts | Applied: `MaybeSend`/`MaybeSync`/`MaybeBoxFuture` on `Authenticator`, `SpaceLogic`, `defer`, `SessionStore`, `IdBlockSource`; wasm compile test | 4.1, 5.4, 10.4 |
| CM21 | CM, should-fix | No stages for first/last in `FixedUpdate`; hidden-tab rules assume the tick runs | Applied: `FixedPreUpdate`/`FixedPostUpdate` as N0 items; callbacks send `Hidden` and enforce the queue cap. Note: `engine_core/src/app.rs` now exists with a `Stage` enum, which lacks these stages, so the change is to that enum | 3.5, 4.8, 5.5, 8.11 |
| CM22 | CM, minor | Small leaks and inconsistencies | Applied: `WinnerStore`; `NetInstant` in `net_space`; `EndpointEvent` and `SessionEvent` names; "construction-time" lane error; world units; ADR for the tokio network thread; header says "as planned" | header, 3.3, 3.5, 4.6, 5.4, 7.7, 9.2, 11.5, 16 |
| CM23 | CM, minor | 2 KB pre-auth cap too small for tickets and JWTs | Applied: per-variant limit, 4 KB default, max-size tests | 5.2, 6.7, 12.4 |
| CM24 | CM, minor | Recipe gaps | Applied: spectator and delayed-broadcast recipe; GGRS wait recommendations drive pacing; lockstep delay adapts (turn length stays a game setting); home node for sessions without a controlled entity | 2.3, 2.4, 2.11, 11.6 |
