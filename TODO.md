# Patina Engine — Roadmap & TODO

The original 2D batch is on public `main`. Checked entries record tested runtime or desktop paths. Shared command and MCP coverage for existing Studio paths is tracked separately below.

Automated 2D work is complete. Human review, physical testing and further network soak testing remain deferred. The storage plan, `docs/storage-plan.md`, tracks project storage and cooked exports. The M7 Rust renderer is on main, and Studio and MCP can create and edit the same 3D map. Both also play and debug it. The next 3D goal is to export it. M8, M9 and 3D debugger pins remain pending.

---

## 2D creator workflow

- [x] Load and play native Aseprite and PNG recipes in World2d. Native/WASI file and composition tests, independent reference pixels, desktop last-good reload and Chromium WebGPU/WebGL2 rendering passed.

- [x] Place an imported sprite and native tilemap into an empty scene and export a playable web project from the shared Studio/MCP/CLI path. Studio, WebGPU and WebGL2 matched the source pixels.
- [x] Start with a genuinely empty project in Studio, MCP or Rust. Creation supports preview, undo/redo and saving a scene with three unpainted layers and an empty asset catalog. [Empty project workflow](docs/sprite-import.md#start-with-an-empty-project)
- [x] Finish the first-hour path from an empty project through import, Sprite Editor (clips, animation states, collision hitboxes), scene placement, and unified playable export (Web + host-OS desktop executable/app bundle) verified in Studio, MCP, standalone desktop launch, and Chromium WebGPU/WebGL2.
- [x] Read native Aseprite files with bounded input and lossless RGBA, grayscale and indexed palettes. Preserve frame timings, tags/repeats, layers/groups, linked cels, blend modes, user data, keyed slices/nine-patches and pivots. Support embedded tilesets, safe external references, saved import settings and stable IDs on reimport. Test licensed real files and malformed inputs, including browser rendering and desktop hot reload.
- [x] Support grid slicing by cell size or rows/columns, per-frame source images, frame picking and timing with named clips. Preserve the PNG and Aseprite JSON paths. Carry these settings through Studio and MCP.
- [x] Run and author animation-state graphs with typed transitions, one-shot triggers and frame events through code, Studio and MCP. [Animation states](docs/sprite-animator.md)
- [x] Author per-frame and per-clip sprite collision rectangles (solids and sensors) in untrimmed source coordinates for PNG recipes and native Aseprite files, with Studio rectangle drawing/editing, shared MCP `set_hitboxes` commands, physics queries across flips/trim/animation/hot reload, and native/WASI tests. [Sprite import and hitboxes](docs/sprite-import.md)
- [x] Ship the unified Studio + MCP Export menu (`File → Export game…`, `scene_export_targets`, `scene_export`) listing Web, Windows, macOS, and Linux for sprite-player scenes (supported sprite components and imported Aseprite tilemaps; painted tile layers and scripted projects such as Meadowbrook need a Rust entry point) — Web from any OS, native desktop standalone bundles on their matching host OS with honest host-OS gating for other desktop targets, packaged into all per-OS SDK downloads.
- [x] Ship 2D sprite sorting groups (`SortingGroup`, hierarchy and shared `group_id`) and multi-channel hardware stencil sprite masks (`SpriteMask`, `SpriteMaskInteraction`, RGBA + indexed palette cutouts, unlit + Lit World2d) with reflected `engine_scene` components, Studio viewport + Inspector, MCP reflection parity, Mesa Vulkan/GL readbacks, and Chromium WebGPU + WebGL2 verification (`sprite_masks`).
- [x] Ship MCP-5 isolated debugger control and Studio shared world-comment pin parity (`debug_session` freeze/resume/step/step_until/scrub/inspect/capture/stop without mutating authored scenes; `debug_pins` list/read/create/edit/export_zip/verify_replay by copied `DBG-*` ID with first-divergent-tick, state digest, and CPU schematic capture diff across both MCP isolated sessions and Studio Play F9 pins; inline pin editing in Studio's Comments dock). [Debugger and crash replay](docs/crash-replay.md#isolated-debugger-control-and-shared-world-comment-pins)
- [x] Ship reflected 2D GPU particle emitter authoring (`engine.particle_emitter_2d` / `ParticleEmitterConfig2d`) with automatic `ParticlePlugin` runtime syncing (procedural quad or project PNG, alpha/additive, birth/mid/death size and color curves, `(X, Y, H)` ballistics), Studio Inspector + live viewport preview + Edit spread gizmo, MCP reflection parity, unified Web + Desktop export bundling, Mesa Vulkan/GL GPU readbacks, WASI parity, and Chromium WebGPU/WebGL2 verification (`authored_scene`). [Particle authoring](docs/sprite-import.md#authored-2d-gpu-particle-emitters)
- [x] Ship reflected 2D spatial audio emitter authoring (`engine.audio_emitter_2d` / `AudioEmitterConfig2d` + `AudioListener2d`) with automatic `AudioPlugin` syncing (`sync_authored_audio_emitters`), Studio Inspector + Edit-mode near/far acoustic reach gizmos, MCP reflection parity, unified Web + Desktop export bundling (audio asset + `.meta.json` loop sidecar), and native/WASI verification. [Audio emitter authoring](docs/sprite-import.md#authored-2d-spatial-audio-emitters)
- [x] Ship dynamic 2D physics Studio gizmos, live Play preview, and MCP debugger parity (`engine.rigid_body_2d` / `engine.joint_2d`): Studio `View → Physics gizmos` (rotated box/circle colliders color-coded by dynamic/kinematic/fixed/sensor, Edit velocity arrows, hinge-joint anchor rings/tethers and missing-target warnings), isolated 60 Hz Play-In-Editor `DynamicsWorld` preview with automatic kinematic actor binding, and matching MCP `debug_session` solver stepping, `dynamic_contact` events, `dynamics_issues`, collider/hinge CPU schematic `capture`, and deterministic `debug_pins` replay verification. [Dynamics authoring and measurements](docs/dynamics-spike.md)
- [x] Extend Studio UI accessibility and 2D material authoring UX against playable samples (`harbor_menu`, `dye_house`, `saltworks`): Studio's **Game menu accessibility** preview supports interactive `TextInput` editing, live captions + audio cue tags, WCAG + simulated CVD contrast checks (`protanopia`/`deuteranopia`/`tritanopia`), missing-label warnings, and motion/flash flags matching MCP `ui_accessibility`; Studio's **2D materials** window adds surface/post templates, validated uniform/texture summaries, and single-transaction atomic assignment of `engine.material2d`, default uniform overrides, and `engine.tile_surface_filter`. [Game accessibility](docs/game-accessibility.md) · [Material authoring](docs/material-authoring.md)
- [x] Ship 2D skeletal bones, 4-bone linear-blend mesh skinning, analytic 2-bone IK, fixed-tick skeletal clips, and live sprite swapping (`engine_core::rig2d`, `engine_render::Rig2dPlugin`, reflected `engine.rig_2d`, Studio `View → Rig gizmos` + Play preview, MCP `debug_session` stepping/captures/replay, unified export bundling, Mesa Vulkan/GL GPU readback, WASI determinism, and Chromium WebGPU/WebGL2 `puppet_workshop`). [2D skeletal rigging](docs/rig2d.md)
- [x] Ship 2D spline terrain (`engine_core::spline_terrain`, `engine_render::SplineTerrain2dPlugin`, reflected `engine.spline_terrain_2d`): open hillsides with vertical skirts and closed concave polygons via ear clipping, smooth Catmull-Rom or cornered spans, per-node outward-normal top-edge cap ribbons, surface height & circle collision queries, Studio `View → Spline gizmos`, MCP `debug_session` digest/captures/replay, unified export bundling, Mesa Vulkan/GL GPU readback, WASI determinism, and Chromium WebGPU/WebGL2 `rolling_ridge`. [2D spline terrain](docs/spline-terrain.md)
- [x] Ship layered PSD import (`engine_sprite_import::psd`, `Recipe` `.psd` sources & `Layout::PsdLayers`, `engine_sprite` runtime hot reload, Studio Sprite Editor layer toggles & `PSD layers as frames`, MCP `sprite_import_*` + unified export bundling, Mesa Vulkan/GL GPU readback, WASI determinism, and Chromium WebGPU/WebGL2 `psd_atelier`). [Layered PSD import](docs/sprite-import.md#import-a-sprite)
- [ ] Track console/XR/store programmes separately (requires separate platform programmes and acceptance). The [contributor rules](AGENTS.md) define acceptance.

## Browser renderer

WebGPU is the primary web target. WebGL2 is the compatibility fallback. Keep the 2D quality and device-limit selection backend-aware, prove the actual WebGPU and GL adapter identities in Chromium, and retain the physical-device performance gates for both paths. [Contributor rules](AGENTS.md)

## Expanded 2D work

The initial lighting, collision, streaming and editor work predates this expansion. Finish the 2D runtime first. Build the serializable command foundation alongside it so existing tools can gain parity before more Studio or scripting panels land. Use [the handoff](docs/HANDOFF.md) for the current slice.

| Phase | Deliverable | Acceptance |
|---|---|---|
| 2D-A Foundations | Fixed-tick tween sequences and curves, keyed localization, atomic versioned save slots and migrations, profiling scopes and headless bot fixture | Replay scripted door/panel/prop movement on native and WASI. Switch menu and dialogue locale. Recover a prior save after interruption, then import browser progress on desktop. |
| 2D-B Movement and brains | Weighted, deterministic grid A* and flow fields, dynamic blockers, behaviour trees, utility scoring and perception | Agents reroute when a door closes. Replay the same choices and routes across native/WASI. |
| 2D-C World and look authoring | Runtime autotiling, chunk/collision/nav invalidation, authored WGSL materials and pipeline warm-up | Paint across a chunk boundary and verify neighbours, collision and paths. Exercise material fallbacks and prewarmed frames on WebGPU and the WebGL2 fallback. |
| 2D-D Scenes, words and access | Tick-scrubbable cinematics, MSDF/shaped bidirectional text and AccessKit focus/actions | Scrub and replay the same scene. Read mixed RTL/LTR dialogue, navigate a menu with keyboard and assistive technology. |
| 2D-E Feel and optional dynamics | Isolated Rapier2D evaluation, occlusion/beat-aware audio, haptics and local player slots | Compare kinematic and optional dynamics on the fixed replay and size budgets. Exercise a door filter, musical transition and two independent controllers. |
| 2D-F Shipping proof | Per-system frame budgets, privacy-allowlisted local crash bundles and play-test bots | CI catches a slowed system and broken route, and a local crash can be reproduced from its bundle. |

- [x] Shaped text, fallback fonts and bounded raster/MSDF glyph atlases in world and retained UI. English, Japanese and Arabic play at 100% and 200% scale on WebGPU and WebGL2. [Lending Counter](crates/engine/examples/polyglot_menu/README.md)
- [x] Authored accessible menus, keyboard/gamepad focus, switch scanning, IME and captions with a native AT-SPI and browser ARIA gate. Physical screen-reader and controller trials remain open. [Game accessibility](docs/game-accessibility.md)
- [x] Authored 2D cinematics bind camera, actor, weather, sound and translated subtitle tracks. Studio and MCP share silent tick sampling. [The Floodgate](crates/engine/examples/gate_intro/README.md)
- [x] Deterministic NPC decisions, perception and schedules, with a 1,500-tick native/WASI playthrough and clickable browser inspection. [Town Day](crates/engine/examples/town_day/README.md)
- [x] Runtime autotiling and undoable painting update rendered chunks, collisions and routes. Studio, MCP and the playable game use the same definition. [Terrain Painter](crates/engine/examples/terrain_painter/README.md)
- [x] Game-authored post shaders with typed bindings, pipeline warm-up, reload recovery, and Studio/MCP editing. [Material authoring](docs/material-authoring.md)
- [x] Versioned native and browser save slots, recoverable writes and streamed entity deltas. A real browser reload and desktop reimport preserved the saved town. [Save guide](docs/save-slots.md)
- [x] Fixed-step profiling and repeatable headless bot sessions. The local MCP host can execute the fixture with explicit permission and read its bounded report.
- [x] Weighted navigation, dynamic blockers, deterministic physics followers and shared flow fields. The playable town includes a door and a ladder. Scene, LDtk, Studio and MCP paths use the same navigation definition. [Run the town](crates/engine/examples/navigation_town/README.md)
- [x] 2D-A localized UI and script dialogue. English and Spanish menu switching, pseudo-layout, English/Polish plurals, MCP property edits and WebGL2 rendering are verified. [Localization guide](docs/LOCALIZATION.md).
- [x] 2D-A fixed-tick tween curves, sequences, parallel tracks and script cues. Play `cargo run -p engine --example tween_gatehouse --features script,ui,render`. Native and WASI replay the same digest.

- [x] 2D-C material surfaces for individual sprites and selected tiles. Dye House verified source-frame UVs, indexed colors, alpha, sorting and shader recovery on native Vulkan/GL and both browser backends. [Material authoring](docs/material-authoring.md)
- [x] 2D-E optional Rapier2D evaluation. The 67-body, 6,000-tick replay matched native and WASI. The playable depot exercises crates, sensors, ice and hinge joints on native Vulkan and both browser backends. Matthew decides whether to expand the solver scope, including polygons and additional joints. [Measured evaluation](docs/dynamics-spike.md)
- [x] 2D-E player slots, saved per-device mappings, stick curves, buffered actions, shared camera and script-routed haptics. Both Chromium backends verified independent input, join/leave/rejoin and muted motor requests with two simulated pads plus keyboard. Physical devices remain an acceptance gate. [Signal Ferry](crates/engine/examples/signal_ferry/README.md)
- [x] 2D-E adaptive music and environment mix. Echo Quarry exercises bar transitions, independent stem buses, filtered wall occlusion, room echo, surfaced footsteps and weather. Sample-clock and offline mixer tests plus live browser audio passed. Physical listening acceptance remains open.

- [x] 2D-F Navigation Town playtest. The same fixed-step gate and ladder route reaches the goal on native and WASI. A jammed gate reports the first failed checkpoint over MCP. [Playtest bot](crates/engine_playtest/README.md)
- [x] 2D-F gate CPU frame and system p95 for four playable scenes on native Vulkan and Chromium WebGPU/WebGL2, plus GPU p95 where timestamps are available. A deliberately slowed system trips its budget. [Measurements](docs/frame-budgets.md)
- [x] 2D-F native local panic replay. A deliberately panicking game produced a bounded, inspectable capture and replayed to the last completed tick. [Crash replay](docs/crash-replay.md)

**Shared world contracts.** An area has a persistent authored ID; a persistent entity is keyed by area and authored scene/entity ID. A save records mutations, removals and creations as an area delta, even after eviction. Reapply it only after the base assets load. Store neither transient ECS handles nor artwork in that delta. Audio uses the listener/emitter segment for a per-voice occlusion and filter hook and exposes a sample clock and beat position. Navigation reads tile costs, blockers and dirty chunks from the collision layer. Doors change blocker state, and the same segment queries serve line of sight and audio.

### Shared commands, Studio and scripting

Keep tooling dependencies outside the game and Wasm facade. Use generic reflected data tools where possible. Use headless CI demos for each phase; an editor panel remains unfinished until the same operation works through the shared bus. See [contributor rules](AGENTS.md).

| Phase | Work and acceptance demo |
|---|---|
| MCP-0 | Versioned commands, revision checks, undoable atomic transactions, dry runs, permissions, audit and protocol transport. Inspect and edit a scene over stdio, undo it and compare Studio history. |
| MCP-1 | Reflected schemas, query and patch, validation, tool discovery, documentation and jobs. Register a test component and exercise CRUD and undo without new MCP handlers. |
| MCP-2 | Offscreen captures, annotations and diffs, deterministic play/input/step, snapshots and logs. Fix a visible scene defect and replay 60 seconds with the same digest. |
| MCP-3 | Paint, autotile, prefab, import, animation, lighting, weather, script, UI and navigation operations. Build and play an authored level from its inputs. |
| MCP-4 | **Partly implemented (ADR-0014 Phases 1–2, plus Phase 3's map lease).** Built: a shared live session, hosted by `patina-mcp --host` for several agents or by Studio for its open map (`--share`). It has one document and one undo history, an actor on every entry, and undo by entry ID across actors (an undo is a change in the log, not a new entry). Revision conflicts name who changed what and where (`conflict_path`). The person's drag, stroke or typing stops at an agent's change. Studio lends material, sprite, script, prefab and loop-point drafts to agents. `session_info.session` gives output-only presence. Scenario A passes headless in Linux, Windows and macOS CI (`crates/engine_mcp/tests/cases/studio_session.rs`). A writer can hold one optional, heartbeat-renewed lease on the shared saved map. Release, an audited destructive break, disconnect or 30 seconds without renewal frees it, and Scenario B, including killing the holder, passes headless in Linux, Windows and macOS CI (`crates/engine_mcp/tests/cases/shared_session.rs`). Not built: scoped access, approvals, and selection or activity presence (Phase 3). Acceptance demo: two editors resolve a deliberate conflict and undo the accepted edit. |
| MCP-5 | Build, export, test, profile and control the debugger. Freeze/resume, step exact ticks or until an event, field value or region condition, scrub the rolling replay, inspect ECS/logs and capture annotated frames at a tick. List/read/create/edit world pins, load or export a bundle by copied bug ID, and verify a fix by first divergent tick, state digest and screenshot diff. Debug/play state is isolated from authored documents. |
| MCP-6 | **Verified.** From an empty project directory an agent creates, imports (sprites + hitboxes + tilemaps), spawns/edits/deletes entities (`entity.spawn`, `entity.delete`, `component.remove`), attaches GPU particles, spatial audio and accessible menus, plays/steps/captures/verifies replays (`debug_session` + `debug_pins`), and exports playable Web + desktop bundles headlessly over stdio (`crates/engine_mcp/tests/cases/mcp6_e2e.rs`). External binary media files (`.png`, `.aseprite`, `.wav`) are supplied as project files on disk before staging/reference; zero manual Studio or scene-JSON intervention is required. |
| MCP-7 (in progress) | Agents create, edit and capture 3D maps with the same tools as 2D ones. They play and debug them too. Exporting them, and captures across rendering tiers, remain. |
| MCP-8 (later) | Versioned extensions, documentation, migration and compatibility tests for third-party toolsets. |

**Distribution.** Ship one versioned Studio + SDK archive per Windows, macOS and Linux platform. Include starters, examples, tools, build/export instructions, licenses and checksums. Extract, launch, build and export before publishing a versioned release.

**Memory64.** Desktop ships native 64-bit; wasm32 is the browser target. Rust lists wasm64 as Tier 3 with no distributed standard library. The current stable toolchain does not list a downloadable wasm64 target. The locked wasm-bindgen/web-sys, wgpu and winit stack needs an end-to-end browser proof before changing that. Keep stored sizes/offsets in u64, use checked conversions at host/JS/GPU boundaries, and check native/WASI digest parity and peak linear memory. Revisit on measured sustained memory pressure despite eviction, stable target-browser support, or upstream Rust and web dependency support. At that point trial a separately budgeted opt-in module with a tiny Memory64 validation probe, a wasm32 fallback and CI for both binaries. [Rust target](https://doc.rust-lang.org/rustc/platform-support/wasm64-unknown-unknown.html) · [JavaScript memory descriptor](https://developer.mozilla.org/en-US/docs/WebAssembly/Reference/JavaScript_interface/Memory/Memory)

**Longer-term 3D roadmap.** Record the renderer and tier decisions in an ADR. Phase 1 covers capability tiers, cooking and compression; 2 covers physics, animation and navigation; 3 covers Tier B image quality; 4 covers terrain, foliage, water and weather; 5 covers Studio 3D authoring; 6 is demand-driven advanced rendering. Deferred on purpose: runtime USD, hair/fluid solvers, consoles/XR/native mobile, proprietary upscalers, mesh-shader-first design, virtualized geometry and real-time GI clones, motion matching, fracture/splatting/virtual textures, visual scripting clones, marketplaces and runtime ML.

---

## Completed Baseline on `main`

- [x] **Core, ECS & Multithreaded Jobs (`engine_core`, `engine_ecs`):** `App`/`Plugin`/`Stage` schedule, fixed `60 Hz` simulation + `Time::fixed_alpha()`, `hecs` ECS + hierarchy transforms + `NetEntityMap`, `(X, Y, H)` world-space contract (`ADR-0008`), deterministic `WorldClock` & `Environment`, multithreaded job pool with Wasm fallback.
- [x] **Pixel-Perfect 2D/2.5D Renderer & Look Stack (`engine_render`, `engine_sprite`, `engine_tilemap`, `ADR-0002`, `ADR-0006`):** `(W+2)×(H+2)` `SceneTarget`, `Letterbox`/`Expand`/`IntegerCrop` integer scaling, Aseprite animations, `R8` palette remap & cycling, chunked LDtk tilemaps, cast shadows, 3D-LUT grade, foliage sway, additive `PointLight2d`, dual-filter bloom, fog, and vignette.
- [x] **Deterministic Camera Rig & Zoom Render Path (`engine_camera`, `engine_render`, `ADR-0009`):** Native/`wasm32-wasip1` bit-exact `CameraRig` (Lock/Spring follow, lookahead, inward-mirrored `0`-leak edge shake, exact bounds, shot stack, replay traces) and 4-slot LRU integer zoom-step render cache.
- [x] **UI, Bitmap Text, Audio, Input & Accessibility (`engine_ui`, `engine_text`, `engine_audio`, `engine_input`, `engine_platform`, `ADR-0003`, `ADR-0004`):** Retained integer-scaled pixel UI, BMFont + `Typewriter`, 4-bus OGG/WAV mixer with WebAudio gesture auto-unlock, focus-loss input release, and OS `prefers_reduced_motion` across Windows, macOS, Linux (GTK + XDG Portal), and Web.
- [x] **Patina Studio `E1`, Patina Script & Debugger `S1` (`engine_scene`, `engine_script`, `engine_editor`, `engine_debug`, `ADR-0005`, `ADR-0011`):** Reflection SDK, `*.scene.json`/`*.prefab.json`, `UndoStack`, `< 100 µs` PIE fork, `patina-studio` desktop editor, `.pscript` Cards ↔ Text language + `patina.camera_shake` cues, and `F9` local world-comment pinning with allow-listed `.zip` export.
- [x] **2D Proxy Lighting Foundations (`ADR-0007`):** `LightingSettings`, light/proxy components, CPU lighting mirror (`engine_render::lighting::cpu`), and `patina-proxy-fit` (`tools/proxy_fit`) sidecar v1 schema, importer, and screen-fit checker.
- [x] **Phase 2 3D Rendering Pipeline `M1`–`M6` (`engine_mesh`, `engine_render --features mesh3d`, `ADR-0010`):** GPU-free 3D math & frustum culling (`M1`), Route A2 `Pbr` + `StylizedBanded` first light (`M2`), hardened untrusted-input `.glb` loader + weld-by-sort MikkTSpace tangents + CPU mipmaps (`M3`), stabilized 1/2-cascade `Depth24Plus` PCF directional shadows (`M4`), local `PointLight2d + LightHeight` & `SpotLight` 3D lights + normal maps + emissive `PostBloom` (`M5`), and early-Z `sky3d.wgsl` procedural sky dome + analytical exponential height fog (`M6`).
- [x] **CI & Build Tooling (`tools/xtask`, `.github/workflows/ci.yml`):** `cargo metadata` example discovery, `5.0 MB` Brotli `.wasm` budget gate, `cargo-deny` license gate, Vulkan + Mesa GL headless GPU readback CI, and `wasm32-wasip1` determinism CI.

---

## Active & Upcoming TODO List

### 1. Phase 2 3D Pipeline Completion (`ADR-0010` Milestones `M7`–`M9`)

- [x] **`M7` — Native-resolution 3D (`RenderResolution3d::Native`, Route B)**
  - On main since M7, a Rust game can switch each `Camera3d` between pixel art and native 3D. The renderer accepts 25%–200% scale and 1× or 4× sampling. It reports a fallback to 1× when the device lacks 4× support.
  - `LightingAndGrade` composites sprites and grades the combined image. `Transition` runs inside the output aperture. Native bloom uses the output grid. See [ADR-0010](docs/adr/0010-phase2-3d-pipeline.md#native-3d-checks).
  - Studio's 3D renderer panel and MCP `viewport.set_renderer_3d` share these controls for the editor's 3D view and `.glb` Inspector, with the same validation, dry run and undo. MCP `viewport` `capture_3d` returns a PNG of either. Preview 2 does not include this work.
- [ ] **`M8` — Weather Surface Coupling & 3D Precipitation (`crates/engine_render/src/shaders/mesh3d.wgsl`):**
  - Couple `Environment::weather().surface_wetness` (porosity albedo darkening + specular roughness floor) and `snow_cover` (world-up `+Y` normal accumulation with normal-map detail preservation) across both `Pbr` and `StylizedBanded` materials using the shared `WeatherState` v2 forecast.
  - Extend the existing GPU emitter with 3D billboards for rain, snow, sleet and hail. Use `WeatherState::wind` for drift.
- [ ] **`M9` — Hybrid 2D-in-3D Diorama Cards, Skinned Rigging & `.glb` Bundling (`crates/engine_mesh`, `crates/engine_render`, `tools/xtask`):**
  - Support upright 2D pixel-art sprite cards/billboards depth-tested inside 3D diorama scenes (`ADR-0007` / `ADR-0008` `(X, Y, H)` height & oblique/perspective bridge) with `R8` palette remap and Aseprite animations intact.
  - Add glTF 2.0 skeletal skinning (`JOINTS_0`, `WEIGHTS_0`, WebGL2 UBO joint palette) and animation clip playback.
  - Integrate `.glb` assets into `AssetManifest` streaming area bundles and `xtask web-build` validation.

---

### 2. 2D Proxy Lighting v1 GPU Passes (`ADR-0007`, Milestones `L2b`–`L10`)

- [x] **`L2b` — Proxy Sidecar Asset Loader (`crates/engine_assets`, `crates/engine_sprite`, `tools/proxy_fit`):**
  - Load validated `*.proxy.json` v1 sidecars (`patina-proxy-fit`) at runtime and hot-reload proxy shapes onto sprite/prop prefabs.
- [x] **`L3`–`L5` — GPU Proxy Occlusion Prepass & `ProxyMask` Low Tier (`crates/engine_render/src/lighting/`):**
  - [x] Low-tier R8 mask and contact resolve. CPU-oracle mask readback passes on Vulkan and GL, including indexed/atlas sprites.
  - [x] Render `LightProxy` parts (`Box`, `Gable`, `Cylinder`, `Ellipsoid`, `Capsule`, `Silhouette`) into per-shadowed-light occlusion maps matching `lighting::cpu::occlusion`.
- [x] **`L6`–`L8` — Lit `World2d` Medium/High Tier & Reference Neutrality (`crates/engine_render/src/lighting/`):**
  - Implement camera-ray height reconstruction, `ReceiverMask` / `ExitGroup` self-shadow exit, banded ambient occlusion, `PointLight2d + LightHeight` & `SpotLight` 2.5D shading, and `SpriteEmissive` floor/tint.
  - Enforce the `ADR-0007` reference-rig invariant: under the scene's `LightReference`, lit output reproduces painted pixel art byte-for-byte, verified `reference -> CPU mirror -> GPU readback` on Vulkan and GL.
- [ ] **`L9`–`L10` — WebGL2 Performance Gate & Studio Lighting Gizmos:**
  - [x] Reproducible WebGL2 dense-scene gate in `tools/lighting_verify/webgl2.mjs` with backend identity, backing resolution, image checks and an optional failing p95 threshold. Set `PATINA_CHROME_CDP` to a connected Chrome debugging endpoint to measure its actual display. The local bundle is served over that connection.
  - [ ] Target-device timing is blocked on access to a physical mobile browser and representative GPU. Headless Chromium 159 / ANGLE SwiftShader p95 over 64 frames (Off, Low, Lit, graded Lit) was 99.9 / 83.4 / 166.7 / 166.7 ms at 1920×1080 and 16.7 / 33.4 / 100.0 / 83.3 ms at 800×450. Software timing does not certify the mobile budget.
  - [x] Expose proxy and light cone gizmos in Patina Studio.

---

### 2a. Fixed-step 2D collision and character movement

- [x] Implement a headless kinematic system in `engine_ecs` with subpixel AABBs, swept tile and static-body collision, wall sliding and character movement helpers.
- [x] Emit sensor enter/exit events and support overlap queries and nearest-hit raycasts with deterministic ordering.
- [x] Import caller-selected solid and sensor IntGrid codes from LDtk levels and scene documents, preserving signed origins and layer offsets.
- [x] Verify fixed-step ECS integration, high-speed movement, contact boundaries, triggers and deterministic replay on native and Wasm.

---

### 3. Atmosphere Simulator, Shared GPU Particles, Post-FX v2 & Audio/Streaming (`ADR-0006`, `ADR-0008`)

- [x] **Post-FX v2 Unified Pass Registry & Transitions (`crates/engine_render/src/post.rs`, `phases.rs`):**
  - Introduce a single post-pass registry shared by 2D and 3D (preventing separate 2D/3D post chains).
  - Implement `RenderPhase::Transition` screen-space transitions (fade, wipe, pixel mosaic, flash, custom shader) and a global **WCAG `<= 3 Hz` photosensitivity flash limiter** + granular effect switches (shake, flash, zoom, pulse).
  - Native contact ellipses and a 2D ground-plane focus band are optional. Vulkan and GL readbacks cover custom stage ordering, transition pixels, aperture edges and Off behavior. The rolling flash gate covers engine flash requests.
- [x] **Instanced GPU particles for World2d** (`engine_render::particles`). Seeded fixed-tick sprite emitters support bursts, wind, size and color curves, and alpha and additive blending on WebGL2-class limits. 3D billboards and precipitation remain on track 1.
- [x] **Deterministic 2D Atmosphere & Weather Simulator (`WeatherState` v2, `crates/engine_core`, `crates/engine_render`):**
  - `AtmospherePlugin` publishes game-authored weather fronts in fixed ticks. Serialized forecasts can seek to an authority tick or resume across a loop.
  - 2D fog uses authored opacity × weather density with an optional sRGB tint. Static scene fog is preserved when atmosphere is unconfigured. 3D material responses remain on track 1 (M8).
- [x] **Positional Audio & Web Streaming Music Decode (`crates/engine_audio`):**
  - Add 2D/2.5D listener distance attenuation and stereo panning.
  - Add chunked/streaming OGG Vorbis music decode on `wasm32` (preventing whole-track PCM allocation from growing the non-shrinking Wasm linear memory heap) and enforce a configurable resident decoded SFX byte cap.
- [x] **Continuous World & Area Bundle Streaming (`crates/engine_assets`, `crates/engine_scene`, `crates/engine_tilemap`):**
  - Load Studio-painted layers from document-relative or manifest-mapped atlases and place signed tile coordinates at their authored offset and elevation.
  - Stream configured solid and sensor IntGrid values into the fixed-step collision world for the lifetime of each area.
  - Drive per-region `AssetManifest` prefetching and clean chunk/asset eviction from `CameraPose::prefetch_point` for seamless open-world traversal without loading screens.
- [x] **Oblique `(X, Y, H)` Mesh Pass in `World2d` (`crates/engine_render`):**
  - Wire `SceneView::view_proj_oblique` (`ADR-0008 §3`) for orthographic 2.5D meshes sorted directly against `World2d` ground and sprite batches.

---

### Networking order

Record the QUIC/WebTransport local loopback, certificate, datagram-size and throughput spike while 2D work proceeds. After expanded 2D, land bounded framing, transport negotiation and adverse-network tooling first, then replication and a playable co-op sample. Authoritative FPS, rollback, lockstep/RTS, turn-based and MMO sharding each require mode-specific acceptance and measured density. Keep transport, mode and hosting independent. Built-in and custom backends use one public conformance kit. Presets must be easy to select from code, Studio or MCP. [Contributor rules](AGENTS.md)

### 4. Modular Sans-I/O Multiplayer Stack (`docs/networking.md`)

- [x] **`N1` — Sans-I/O Protocol Core, Presets & WebSocket Fallback (`crates/engine_net`):**
  - Implemented `NET_API_VERSION = 1` traits (`TransportAdapter`, `SimulationMode`, `NetCodec`, `Authenticator`), bounded zero-panic bitstream codec (`18 B/input`, `~151 ns/pkt`), per-game `SchemaManifest` + fail-closed packet inspector, `PeerRateLimiter` & `ReplayWindow`, versioned handshake with single-use rotated resume tokens, `WsFallbackAdapter` (degraded TCP lane framing + stale-snapshot shedding), deterministic `SnapshotInterpolator2d` (with underrun counting), seeded adverse-network `SimulatedLink` + conformance kit, hostile-input parser fuzzing (`92 ns/case`), 12-bot soak (`p95/p99 = 22/28 µs`), `Net::*()` presets, Studio/MCP parity, and playable Chromium WebGPU/WebGL2 `coop_relay` (`905.6 KB` Brotli).
- [ ] **`N2` — Prediction, Rollback/Lockstep/Lag-Compensation, Native QUIC TLS 1.3 & Browser WebTransport (`crates/engine_net`):**
  - Implemented fixed-point client prediction & reconciliation, `RollbackSession` (`~125 µs` native / `~165 µs` WASI, bit-identical SHA-256) + `DesyncReport`, `LockstepSession`, bounded 200 ms `RewindBuffer`, quarantined native **QUIC TLS 1.3** (`quinn`/`rustls`, ALPN `patina-1`, 0-RTT disabled, constant-time SHA-256 cert pinning, RFC 9221 datagrams `~10.7 µs/pkt`), HTTP/3 WebTransport on the same QUIC port with a complete browser `WebTransportAdapter` client, ECS `NetReplicationPlugin` (in process over `SimulatedLink`, or as a client of a real server over any client transport via `NetReplicationPlugin::remote_client`), an ECS `ListenServerPlugin` listen-server host (the host plays on its own `DedicatedServerHost` through an in-memory pair while remote players join over native QUIC, WebTransport, the WebSocket fallback or a game's own transport; Studio's **Run listen server check** and MCP `net_preset` `listen_check` run a scripted in-memory check), privacy-redacted `NetReplayJournal` + exact first-divergent-tick bisection, optional game-owned `IntegrityHook`, a zero-config `Play ×2` QUIC loopback smoke check (3 synthetic entities), a Play x2 movement sandbox with built-in avatars in memory (Studio opens two local client windows and MCP drives the same pair headlessly; authored maps still use single-player Play; the windows were checked on Linux only), and `patina-net-server` dedicated server with OpenMetrics/Prometheus export (players join through the session handshake; games run their own simulation through `DedicatedSimHook` with a replayable version 3 journal; the binary runs the built-in 2D movement simulation and admits every ticket unless started with `--ticket-file`). (Steam Networking Sockets relay adapter and real-internet / Safari-Firefox multi-device playtest remain external platform/hardware gates.)
  - [x] Browser play against a real server on loopback. Browser players join `patina-net-server` over WebTransport, or over the WebSocket fallback when UDP is dropped, complete the session handshake and move, in Chromium 159 and Firefox 159 (`tools/net_verify/browser_session.mjs`). The server uses a 13-day pinned development certificate.
  - [ ] The same over a shaped real network (netns/veth/netem soak) and on physical devices. [Known gaps](docs/networking.md#known-gaps)
  - [ ] Multi-hour soak over real sockets with emulated two-host links. Physical Safari, two real machines and a public HTTP/3 endpoint remain external gates.
- [ ] **`N3` — Multi-Process Space Authority & Shard Border Handoff:**
  - [x] Implemented `ShardRouter` spatial cell routing, explicit `ShardOwnership::NotOwner { target_shard }` border detection, honest load-shedding states (`Normal`/`ReducedSnapshotRate`/`RefusingJoins`), audience-bound single-use SHA-256 `ShardHandoffToken`s, and a live two-shard encrypted QUIC TLS 1.3 pop-free handoff test (`tests/shard_handoff_quic.rs`).
  - [ ] Real multi-host cluster orchestration and game-owned persistence backend integration remain game/deployment-specific; seamless server meshing is explicitly not promised.

---

### 5. Patina Studio (`docs/design/EDITOR_DESIGN.md` `E2`–`E4`) & In-Context Rolling Debugger (`ADR-0011` `S2`–`S4`)

- [ ] **Rolling Debugger `S2` — 30-Second Local H.264 Video Ring (`crates/engine_debug`, external helper):**
  - [x] Add wall-clock-paced `30 Hz` `2×`-logical `COPY_SRC` ring frozen immediately on `F9` `DebugPause`, piped to a standalone helper binary (keeping `#![forbid(unsafe_code)]` intact across all engine crates) to mux `faststart` `clip_30s.mp4` into local debug `.zip` bundles.
  - [ ] Verify the Media Foundation encoder and capture latency on representative Windows hardware. Homebase has Linux FFmpeg and Mesa.
- [ ] **Rolling Debugger `S3` — Deterministic Headless Replay Verification:**
  - [x] Record sparse frame inputs, ordered intents and canonical 60-tick SHA-256 digests. Studio verifies a pin headlessly from its redacted tick-zero save using `patina-studio --verify-replay <pin-dir> [--project <dir>] [--scene <file>]`.
  - [ ] Conformance for the external game adapter and a Windows run require the adopting repository and Windows CI. The engine-only Linux test covers 123 Studio ticks, pin-prefix integrity and divergence at the first incorrect checkpoint.
- [ ] **Rolling Debugger `S4` — Studio `20 Hz` Comments Dock and 3D Pins:**
  - [x] Studio's Comments dock freezes its 20 Hz play session, captures and reopens 2D pins, selects a stable scene entity and exports the local bundle. Pins retain replayable gameplay prefixes when available.
  - 3D raycast pins are deferred with track 1. Standalone bundles use local export and import.
- [x] **Patina Studio `E2`–`E4` Authoring Upgrades (`crates/engine_editor`):**
  - [x] **`E2`:** Drag-and-drop PNG + Aseprite JSON import wizard with live clip preview, dedicated prefab editor tab, multi-select, and copy/paste tile stamp brush.
  - [x] **`E3`:** Visual trigger/dialogue/animation-state and audio loop-point preview panels.
  - [x] **`E4`:** 3D viewport gizmos (translate/rotate/scale), `.glb` mesh/material inspector preview, and a sky, fog and light panel for the 3D view. The panel's settings are not saved with the map.

---

### 6. Build Tooling, Asset Bundler & Platform Polish

- [x] **`xtask` Isolation & `size-report` End-Behaviour Unit Tests (`tools/xtask`):**
  - Add an isolated empty `[workspace]` table to temp-dir `cargo metadata` test fixtures, refactor `size-report` table printing/evaluation into a pure unit-tested function (verifying non-zero exit *after* full table output on `OVER` and closed failure on metadata errors), and pin literal `5_242_880 B` budget boundaries.
- [x] **Offline Atlas Packer & Web Memory Telemetry (`tools/xtask`, `crates/engine_assets`, `crates/engine_debug`):**
  - [x] Add build-time sprite atlas packing (`0` rotation, `2 px` padding + `1 px` edge extrusion, transparent-border trimming, fail-closed `2048×2048` WebGL2 texture cap).
  - [x] Use browser-native image decoding on `wasm32` where applicable.
  - [x] Sample peak Wasm linear memory in 64 KiB pages in `FrameDiagnostics`.
- [x] **Web Canvas, PWA & Controller Prompt Polish (`crates/engine_platform`, `crates/engine_input`, `tools/xtask`):**
  - Upgrade web canvas sizing to `ResizeObserver` `devicePixelContentBoxSize` with DPR fallback.
  - Emit a PWA `manifest.webmanifest` from `xtask web-build` (`fullscreen`/`standalone`) with iOS Safari "Add to Home Screen" fallback hooks.
  - Add controller glyph family classification (`Steam Deck`, `Xbox`, `PlayStation`, `Generic`) and an optional platform lock keeping gamepad glyphs active on Steam Deck when touch/trackpad mouse events fire.
