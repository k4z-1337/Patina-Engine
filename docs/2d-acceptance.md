# 2D acceptance and 3D readiness

**17 December 2026 · [main `cca6221e`][main] · 2D remains open. Keep 3D parked.**
The playable diamond map and the automated authoring loop pass. Human review,
device testing, network evidence and a public Preview 2 download remain open.
Peter confirms [2D completion](build-plan.md#what-closes-the-2d-gate) and
separately directs any 3D start.

## Checks on the same commit

All four automatic runs passed on their first attempt. Of 40 jobs, 39
passed and the tag-only draft job skipped as expected.

| Check | Result | Evidence |
| --- | --- | --- |
| [CI][ci] | 7/7 | Linux, [Windows][windows] and macOS tests, Mesa GL and Vulkan, WASI, web sizes and licenses |
| [Browser 2D][browser] | 22/22 | Chromium selected WebGPU and fallback WebGL2, including the [authored game][walk] |
| [Frame budgets][budgets] | 5/5 | [Firefly Crossing][timing], Dynamics Depot, Echo Quarry, Navigation Town and Town Day |
| [Patina download][download] | 5/5 required | Each runner verified and extracted its `0.1.0-dev.366` archive, replayed the starter and exported a web game. Linux also rendered. [Six files verified][hashes] across Windows x64, Linux x64 and macOS arm64. |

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
  The [Linux export][export] on `cca6221e` held the same logical position
  `(104, -104)` at tick 180. [WebGPU and WebGL2][walk] check the walk,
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
  byte for byte. [Export CI][encounters] checks the opening encounters.
- [ ] **Finish the game review.** The [recipe catalogue](../tools/distribution/recipes)
  still needs platformer and top-down combat coverage. Firefly Crossing
  proves traversal. A finished isometric RPG and a person's assessment of
  the games through their endings remain open. Record the build and feedback.

## Art, performance and devices

- [x] **Measured proof.** The [art brief](sprite-import.md#check-a-sprite-against-an-art-brief)
  connects provenance, palette, pivot and contact sheet to in-game pixels.
  Across 15 [software runs](frame-budgets.md#firefly-crossing) at `7dd5a2c1`
  and 960 × 540, peak CPU time was 5.101 ms. The slowest completed WebGPU
  submission took 10.102 ms while moving. WebGL2 supplied no GPU timestamps.
  [Hosted limits](frame-budgets.md#read-a-report) differ from the 16.67 ms
  target for 60 Hz.
- [ ] **Visual approval.** In the saved WebGPU frames, Pip and Bram wear
  matching hats and yellow shirts. Their silhouettes merge during the
  second crossing. Review feet, contact shadows, lighting and camera motion.
  Keep approved reference frames, new captures and differences with timings.
  Track the [existing top-down differences](../STATUS.md#earlier-2d-checks)
  separately, including the one-pixel hero offset and Studio-only shadow strips.
- [ ] **Physical GPUs.** Play the same build on a Windows RTX 5080 PC and
  an integrated GPU. Record the adapter, driver, backend, resolution and
  worst frame. The [earlier RTX 5080 benchmark](../STATUS.md#windows-2d-renderer-measurements)
  ran offscreen on `d951922c`. At 100,000 sprites both APIs exceeded 16.67 ms
  at p95.
- [ ] **Safari and input.** Walk the web export in Safari on real Apple
  hardware and record which backend ran. Check a physical controller and
  [spoken menu navigation](game-accessibility.md#repeat-the-checks) with
  NVDA on Windows and VoiceOver on Apple hardware.

## Release and handoff

- [ ] **Network.** No soak has started or run on `cca6221e`. After all
  four checks pass on pushed main, a new run still requires fresh approval
  for that exact commit and [plan](netem-soak.md).
  The [earlier private run](../STATUS.md#earlier-2d-checks) on `c3403757`
  passed all 36 reconnects on one host. Replay covered only 2,013 retained ticks.
  Separate machines and real internet conditions remain unverified.
- [ ] **Preview 2 is unpublished.** [Preview 1 is the only public release][releases].
  The [candidate][candidate] and [`v0.1.0-preview.2` tag build][tag] at
  `60b2e824` each verified three archive and checksum pairs. Both attempts
  to prepare the draft stopped before upload. Use the
  [tag build hashes](../STATUS.md#preview-2) only for that run.
  The [guard fix][main] is merged and tested offline. The tag still contains
  the old guard. Automatic publication at [`1e8df971`][held] remains unmerged
  and on hold for Matthew's direct decision. A public download check is outstanding.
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

[main]: https://github.com/k4z-1337/Patina-Engine/commit/cca6221e3e61e1b322fd2c3e443167c9415865b0
[ci]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485475
[windows]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485475/job/154720408592
[vk]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485475/job/154720408700#step:12:1
[gl]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485475/job/154720408346#step:10:1
[replay]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485475/job/154720408700#step:14:1
[browser]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485466
[export]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485466/job/154720410696#step:11:1
[walk]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485466/job/154720410696#step:27:1
[encounters]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485466/job/154720410696#step:33:1
[budgets]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485699
[timing]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485699/job/154720409388
[download]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485900
[hashes]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50171485900/job/154738267319
[candidate]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50139856666
[tag]: https://github.com/k4z-1337/Patina-Engine/actions/runs/50150247914
[held]: https://github.com/k4z-1337/Patina-Engine/commit/1e8df971b606fa6c281110280e607df175eee6c1
[releases]: https://github.com/k4z-1337/Patina-Engine/releases
