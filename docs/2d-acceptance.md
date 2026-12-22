# 2D acceptance and 3D readiness

**18 December 2026 · [Preview 2 source `f6a57271`][main] · Automated 2D work complete · Further tests deferred.**

[Preview 2][release] is public. The playable diamond map and automated authoring
loop pass. Matthew deferred human playthroughs, visual approval, device
measurements and the network soak. The five unchecked items below remain
unverified. [Storage work](storage-plan.md) can proceed. The remaining
[2D acceptance criteria](build-plan.md#what-closes-the-2d-gate) still
describe the evidence to collect. 3D has its own list in the [build plan](build-plan.md#conditional-3d-sequence).

## Checks on the same commit

All four main workflows passed on their first attempt at `f6a57271`.
Of 40 jobs, 39 passed and the tag-only publish job skipped as expected.
The [separate tag run][tag] passed all six jobs on the same commit.

| Check | Result | Evidence |
| --- | --- | --- |
| [CI][ci] | 7/7 | Linux, [Windows][windows] and macOS tests, Mesa GL and Vulkan, WASI, web sizes and licenses |
| [Browser 2D][browser] | 22/22 | Chromium selected WebGPU and fallback WebGL2, including the [authored game][walk] |
| [Frame budgets][budgets] | 5/5 | [Firefly Crossing][timing], Dynamics Depot, Echo Quarry, Navigation Town and Town Day |
| [Patina download][download] | 5/5 required | Each runner verified and extracted its `0.1.0-dev.367` archive, replayed the starter and exported a web game. Linux also rendered. [Six files verified][hashes] across Windows x64, Linux x64 and macOS arm64. |

## Play, author and repair

- [x] **Playable isometric map.** [Firefly Crossing](isometric.md) starts
  from an empty MCP project. Schema 3 saves the game projection separately
  from the tab view. [Upgrade tests](../crates/engine_scene/tests/game_projection.rs)
  preserve old top-down maps. [MCP tests](../crates/engine_mcp/tests/cases/game_projection.rs)
  cover discovery, transactions and undo. Studio Edit and Play check picking,
  sprite feet and diamond pixels on [Vulkan][vk] and [GL][gl].
- [x] **Studio Play and exports.** Hold Right from spawn. In the local
  [Studio walk](../crates/engine_editor/tests/diamond_crossing.rs) at
  `9020e242` on Mesa Vulkan and GL, Pip passed behind Wren at tick 17,
  in front of Bram at tick 28 and stopped at the stones by tick 60.
  The [Linux export][export] on `f6a57271` held the same logical position
  `(104, -104)` at tick 180. [WebGPU][walk] and [WebGL2][fallback] check the walk,
  camera, painted and imported tiles, lighting, particles and hitboxes.
  [Repeat the walk](../tools/export_verify/README.md#walk-a-diamond-map)
  or inspect the [Linux frame](screenshots/firefly-crossing.png).
  [Diamond export refuses](isometric.md#save-and-export) rigs, spline
  terrain, destructible objects and active sprite masks.
- [x] **Agent loop.** [Discovery](authoring-checks.md#find-the-right-call)
  exposes ten tools with write and execute grants, plus specialist search.
  [Observation](../crates/engine_mcp/tests/observation.rs) pairs pixels,
  camera, entity state and errors at the same tick. [Review](../crates/engine_mcp/tests/cases/review.rs)
  rejects blocked routes atomically. [Shared sessions](../crates/engine_mcp/tests/cases/shared_session.rs)
  enforce writer leases. The [Studio replay test][replay] finds Meadowbrook's
  first divergence at step 3 and verifies the prefix digest after undo.
  Its budget reports the offending CPU Play step separately from rendering.
- [x] **Three games from empty folders.** [Lantern Workshop, The Quiet Bell
  and Thorn Crown](authoring-checks.md#build-three-games-from-empty-directories)
  cover five routes, 62 checks and 915 fixed Play steps. Studio saves,
  closes, reopens, reaches endings and restarts. Blocking Mira's path in
  Lantern Workshop caused a divergence at step 4. The [repair check](../tools/authoring_verify/play.py)
  identifies the transaction, bisects the runs and restores all four images
  byte for byte. The [WebGPU][encounters] and [WebGL2][encountersgl] checks
  cover the opening encounters.
- [x] **Platformer from an empty folder.** [Beacon Steps](authoring-checks.md#jump-between-piers-in-beacon-steps)
  checks a clean crossing and recovery from a fall. Both routes restore
  a jump, reach the beacon and restart. The two routes cover 22 checks in
  202 Play steps. This example follows Preview 2.
- [x] **Top-down combat from an empty folder.** [River Watch](authoring-checks.md#counter-the-sentry-in-river-watch)
  checks dodges, counterattacks, a knockout and a retry. Both routes
  restore a pending sweep, win the bell and restart. The two routes
  cover 36 checks in 854 Play steps. This example follows Preview 2.
- [x] **Isometric RPG from an empty folder.** [Firefly Crossing at Dusk](authoring-checks.md#choose-a-lamp-in-firefly-crossing-at-dusk)
  adds a quest after Preview 2. Both routes cross the bridge, save with
  one light, reopen, gather the second light and return to Wren. Together
  they cover both endings and restart in 35 checks across 467 Play steps.
- [ ] **Human game review.** Matthew plays the games through their endings
  and records each build, where play stalled and what needs to change.

## Art, performance and devices

Art review and performance coverage are partial.

- [x] **Software measurements.** The [art brief](sprite-import.md#check-a-sprite-against-an-art-brief)
  connects provenance, palette, pivot and contact sheet to in-game pixels.
  All 15 [software runs](firefly-review.md#frame-times) at `b89e68e1`
  passed the [p95 limits](frame-budgets.md#read-a-report) at 960 × 540.
  One Vulkan CPU frame took 17.492 ms, above the 16.67 ms target for 60 Hz.
  The slowest completed moving WebGPU submission took 16.416 ms.
  WebGL2 supplied no GPU timestamps.
- [ ] **Visual approval.** [Review Firefly Crossing](firefly-review.md)
  at walking speed and compare the captures, contact sheets and differences.
  Pip and Bram wear matching hats and yellow shirts. Their silhouettes
  merge during the second crossing despite correct draw order. Review feet,
  contact shadows, lighting and camera motion. Keep the approved frames,
  hashes and approval date. The earlier comparison frames are unapproved.
  The [top-down starter fixes](../STATUS.md#games-after-preview-2) address
  the one-pixel hero offset and Studio-only shadow strips in source. Both
  differences remain in the Preview 2 download.
- [ ] **Physical GPUs.** [Run Preview 2](physical-proof.md) on a Windows
  RTX 5080 PC and an integrated GPU. Use a [record](physical-proof-record.md)
  per device for the adapter, driver, backend, resolution, worst frame
  interval and screenshots. The [earlier RTX 5080 benchmark](../STATUS.md#windows-2d-renderer-measurements)
  ran offscreen on `d951922c`. At 100,000 sprites both APIs exceeded 16.67 ms
  at p95.
- [ ] **Safari and input.** [Walk the web export in Safari](physical-proof.md#walk-in-safari)
  on real Apple hardware and record which backend ran. Check a
  [physical controller](physical-proof.md#try-a-controller) and
  [spoken menu navigation](physical-proof.md#listen-with-nvda-and-voiceover)
  with NVDA on Windows and VoiceOver on Apple hardware. Keep the
  [automated menu checks](game-accessibility.md#repeat-the-checks) separate.

## Release and handoff

- [ ] **Network.** The new [network soak](netem-soak.md) has not started.
  Peter reviewed the plan. Execution is deferred. Before any run, confirm
  the approved plan, exact green main revision and authorization with Peter.
  The [earlier private run](../STATUS.md#earlier-2d-checks) on `c3403757`
  passed all 36 reconnects on one host. Replay covered only 2,013 retained ticks.
  Separate machines and real internet conditions remain unverified.
- [x] **Preview 2 published.** All six [tag jobs][tag] passed. The [publish
  job][publish] released [`v0.1.0-preview.2`][release] automatically on
  18 December 2026 at 01:04 UTC. The prerelease has three desktop archives
  and their three `.sha256` files. The [published hashes](../STATUS.md#preview-2)
  match the [tag checksum job][taghashes]. GitHub lists the source ZIP
  and tarball separately.
- [x] **Four changes excluded.** Session selection `189e40aa`, selection
  follow-up `2f2460ea`, tool list headroom `ae004313` and Studio change
  feed `37d35b50` remain outside both main and the tag.

**M7 is unverified local work.** Preserve `refs/wip/native-resolution-3d-4076`
at `75527f93f74e285873af1c038bffa18debd0007f` on the
`codex-native-resolution-3d` base `d951922c`. No restart is authorized.
The first proof after approval is one scene authored through MCP, edited in
Studio and compared in Play and both exports for image quality and frame cost.
See the [conditional sequence](build-plan.md#conditional-3d-sequence),
[README](../README.md) and [current handoff](HANDOFF.md#current-owner-and-next-work).

[main]: https://github.com/k4z-1337/Patina-Engine/commit/f6a57271fdbf84b42ba5e879fc82046962e70461
[ci]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141928
[windows]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141928/job/154764402440
[vk]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141928/job/154764402480#step:12:1
[gl]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141928/job/154764402404#step:10:1
[replay]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141928/job/154764402480#step:14:1
[browser]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141820
[export]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141820/job/154764403044#step:11:1
[walk]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141820/job/154764403044#step:27:1
[fallback]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141820/job/154764403044#step:28:1
[encounters]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141820/job/154764403044#step:33:1
[encountersgl]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141820/job/154764403044#step:34:1
[budgets]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141648
[timing]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141648/job/154764401749
[download]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141781
[hashes]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50184141781/job/154780333774
[tag]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50192708495
[taghashes]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50192708495/job/154811319869
[publish]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50192708495/job/154811426618
[release]: https://github.com/k4z-1337/Patina-Engine/releases/tag/v0.1.0-preview.2
