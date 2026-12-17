# Hybrid QUIC outage test

The first approved attempt on `86737ba` stopped during the initial address check, before privileged setup. There are no reconnect measurements from that attempt. The driver now accepts the optional `metric N` after a prefix in Linux brief address output. It checks every address for overlap and compares the complete address lines for drift. A further attempt requires fresh approval. Inspect the plan and test its guards offline with

```sh
python3 -B tools/net_verify/netem_plan.py
python3 -B -m unittest discover -s tools/net_verify -p 'test_netem*.py'
```

The shell entry point also prints this JSON. It accepts no profile, address, duration or command overrides. The only live path requires the explicit `--execute` flag and `PATINA_APPROVED_SOAK_REVISION` equal to the full clean checkout revision. Those checks cannot grant permission. Keep execution on hold until hosted main proves the hybrid stack and the operator has explicit approval for this revision, the privileged setup and the test. A no-sudo instruction keeps the run blocked.

## Fixed setup

Review the JSON `commands` array on Linux as the intended operator with the intended Python interpreter. It lists all 97 privileged invocations for a successful run in order, including 42 queue inspections and both workload launches. Each entry is an argument list. The interpreter path and numeric user ID come from the process printing the plan. The launcher is one argument. PID files and executables use fixed paths relative to the private receipt directory. The driver checks each privileged argument list before use and restricts inspections to the expected endpoint and launches to their assigned roles. Both driver and child require matching nonzero real and effective user IDs.

Build the release dedicated server with `cargo build --locked --release -p engine_net --features quic --bin patina-net-server` and the separate measurement client with `cargo build --locked --release -p engine_net --features test-hooks --example net_soak`. Keep test hooks out of the server and games. The driver copies both into a new private directory under `target` and records HEAD. Keep receipts local. Do not publish host snapshots, invite details or process IDs.

Before setup record host links, addresses, IPv4 and IPv6 routes, rules, qdiscs, namespace list and DBZFE and Clipper process IDs. Require both services present. Refuse an existing patina-a, patina-b, pa0, pb0 or overlapping 10.99.0.0/24 host address. Load only sch_netem and veth using noninteractive sudo modprobe. Create patina-a and patina-b, record each namespace identity as it succeeds, and create one veth pair directly between them. Only bring up pa0 (10.99.0.1/24) in patina-a and pb0 (10.99.0.2/24) in patina-b. Only apply root netem on those two ends, with a 10,000 packet limit. The clean phase uses zero loss.

The loopback interface (`lo`) stays down in both namespaces. Neither workload uses it. The server binds to 10.99.0.1:4433 and the bots dial that address over the veth pair. `localhost` is only the TLS server name. The driver drops the old veth ping and checks server readiness and bot joins to establish connectivity.

No changes to existing interfaces, namespaces or qdiscs, enp6s0, br-winvm, the Windows VM, DBZFE, Clipper, host routes, firewall, nftables, sysctls or packages. No public endpoint. The dedicated FPS host runs as the invoking user inside patina-a with a pinned development certificate and replay export. Twelve native QUIC bots in patina-b send movement at 60 Hz. No WebSocket fallback or metrics listener. Browser TLS, physical Safari, two real machines and public endpoint acceptance remain separate external gates.

## Three consecutive hours

Repeat this schedule three times on one server and the same bots. Apply each row in both directions. Delays are one-way. The shared mobile rate is per direction. Jitter and loss are stochastic.

| Start in each hour | Duration | Profile | Impairment |
|---|---|---|---|
| 0 s | 600 s | Clean | Zero loss |
| 600 s | 600 s | Broadband | 20 ± 5 ms normal, 0.1% loss |
| 1,200 s | 600 s | Wi-Fi | 40 ± 20 ms normal, 1% loss, 0.5% duplicate, 2% reorder with 50% correlation |
| 1,800 s | 600 s | Mobile | 80 ± 30 ms normal, 3% loss, 5% reorder with 50% correlation, 4 Mbit/s |
| 2,400 s | 600 s | Bad | 150 ± 50 ms normal, 8% loss, 1% duplicate, 0.1% corrupt, 5% reorder with 50% correlation |
| 3,000 s | 15 s | Outage | 100% loss for 15 seconds after both ends change |
| 3,015 s | Remainder, nominally 585 s | Recovery | 40 ± 20 ms, 1% loss during reconnect |

## Predeclared acceptance and teardown

- Record every transition with a monotonic clock. Start outages at 3,000, 6,600 and 10,200 seconds. Record both ends of the restoration interval. For each outage report every bot's welcome and first fresh state from the start of restoration until the driver observes the JSON line. This conservative measurement includes setup skew, logging, host checks and polling (normally every 20 ms). Keep late values and missing rows visible. The bot-relative time since its latest connection attempt measures a different interval.
- Require 12 distinct initial players, exactly 36 same-player resumes, zero new-player resumes or rejections and all 12 present at the end. Require both welcome and advancing first state within **10 seconds** of each restoration. A welcome alone fails. Require a fresh connection each time, observed X25519MLKEM768 key exchange and positive transmitted and received QUIC DATAGRAM frame counters on every connection. ECDSA authenticates the certificate. The group identifies key exchange only. Retain the raw bot intervals, connection timestamps and per-outage table. This is a recovery test, not a CPU or tail-latency benchmark.
- Compare host and service records after setup, at every profile, each minute and after teardown. Only the two newly owned namespace names may differ during the run. Abort on precondition failure, host drift, unexpected namespace identity or qdisc, failed command, early exit, interruption or transition taking a second or more. Stop and report unexpected conditions. A missing or failed measurement fails acceptance.
- Stop only owned children by pinned process descriptor. Terminate the server gracefully for replay export. Remove only successfully created namespaces with matching identities, in reverse order, including after a partial setup. Their veth ends disappear with them. Do not unload modules or attempt host repairs. Report cleanup failures immediately. Require identical final host and service records. Verify every retained frame of the nonempty redacted replay offline. The bounded tail cannot prove the entire three hours. Use the complete join trace for outage evidence.
