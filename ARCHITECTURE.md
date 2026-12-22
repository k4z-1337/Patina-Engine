# Patina Engine — Architecture

## Overview

**Patina Engine** (`engine`) is a modular, game-agnostic Rust game engine (Rust 2024 edition, `#![forbid(unsafe_code)]`) targeting **WebAssembly (`wasm32-unknown-unknown`, WebGPU + mandatory WebGL2 fallback)** in desktop and mobile browsers alongside **native desktop** (Windows, Linux, macOS, and Steam Deck).

- **Phase 1 (2D & Top-Down 2.5D):** Delivers pixel-perfect low-resolution `SceneTarget` rendering with `(W+2)×(H+2)` sub-pixel scrolling margins, whole-number integer scaling (`Letterbox`, `Expand`, `IntegerCrop`) + integer zoom-step scene caching (`ADR-0009`), retained pixel-art UI (`ADR-0004`), chunked LDtk tilemaps, Aseprite sprite animations, `R8` indexed palette remapping, AngelCode BMFont text, 4-bus OGG/WAV audio (`ADR-0003`), action-mapped cross-device input, async asset loading with streaming bundle manifests, the native-resolution overworld look/post stack (`ADR-0006`), binary WebSocket networking, Patina Studio (`ADR-0005`) + Patina Script (`.pscript`), and the `F9` in-context world-comment debugger (`ADR-0011`).
- **Phase 2 (WebGL2-Safe 3D & Hybrid 2D/3D, `--features mesh3d`, `ADR-0010`):** Adds `engine_mesh` and `engine_render::mesh3d` (`M1`–`M7` shipped on `main`; `M8` and `M9` tracked in [`TODO.md`](TODO.md)) without altering default 2D `.wasm` output by a single byte (`+0 B`, section-for-section identical when `mesh3d` is disabled).

---

## Crate Dependency Graph

Each arrow lists a crate's direct workspace dependencies as declared in its `Cargo.toml`. The `engine` facade depends on `engine_core` and `engine_ecs` unconditionally and re-exports every other runtime crate behind a granular Cargo feature (`engine_editor` and CLI tools stay outside the runtime facade).

```text
engine (facade, feature-gated re-exports)
│
├─ engine_ui ────────► engine_text, engine_input, engine_render, engine_platform, engine_assets, engine_ecs, engine_core
├─ engine_text ──────► engine_render, engine_assets, engine_core
├─ engine_sprite ────► engine_render, engine_assets, engine_ecs, engine_core
├─ engine_tilemap ───► engine_render, engine_assets, engine_ecs, engine_core
├─ engine_debug ─────► engine_render, engine_platform, engine_input, engine_camera, engine_ecs, engine_core  (opt: debug / debug_overlay)
├─ engine_render ────► engine_camera, engine_platform, engine_assets, engine_ecs, engine_core (+ opt: engine_mesh via mesh3d)
├─ engine_mesh ──────► engine_assets, engine_ecs, engine_core                                                 (opt: mesh3d, GPU-free)
├─ engine_audio ─────► engine_platform, engine_assets, engine_core
├─ engine_input ─────► engine_platform, engine_core
├─ engine_script ────► engine_scene, engine_core
├─ engine_scene ─────► engine_ecs, engine_core (+ opt: engine_mesh via mesh3d, for the 3D components)
├─ engine_platform ──► engine_core
├─ engine_assets ────► engine_core
├─ engine_net ───────► engine_core                                                                            (opt: net)
├─ engine_steam ─────► engine_core                                                                            (opt: steam, desktop-only)
├─ engine_ecs ───────► engine_core
├─ engine_camera                                                                                              (no engine deps; glam, serde, libm)
└─ engine_core

engine_editor (Patina Studio; outside runtime facade) ──► engine_script, engine_scene, engine_net, engine_ecs, engine_core
tools/xtask (workspace WebAssembly build & Brotli budget CLI)
tools/proxy_fit (`patina-proxy-fit` ADR-0007 L2 proxy sidecar CLI) ──► engine_render, engine_core
```

### Crate Responsibilities

| Crate / Tool | Purpose | Web (`wasm32`) | Desktop |
|---|---|---|---|
| `engine_core` | `App` builder, `Plugin` trait, fixed/variable `Time` & `Stage` schedule, typed `Resources`, double-buffered `Events<T>`, `SceneStack`, 3D-ready `Transform` (`Vec3`, `Quat`, `Vec3`), `(X, Y, H)` `world_space` contract, deterministic `WorldClock`, shared `Environment` (`EnvironmentPlugin`), `DebugPause`, multithreaded `jobs` pool, logging, KV `LocalStorage` | Yes (`localStorage`, `console`) | Yes (JSON config dir, `stderr`) |
| `engine_ecs` | `hecs`-backed entity-component `World`, `CommandBuffer`, parent-child hierarchy transform propagation, `NetEntityId` / `NetEntityMap` | Yes | Yes |
| `engine_assets` | Reference-counted typed `Handle<T>`, async `AssetServer`, hardened PNG chunk framing validator, `AssetManifest` with cache-busting filenames & per-area bundle lists, desktop hot-reload | Yes (`fetch`) | Yes (filesystem + hot-reload) |
| `engine_platform` | `winit` window lifecycle (`PlatformPlugin`, `WindowConfig`, Steam Deck `1280×800` preset), fullscreen/borderless/windowed, DPI, web `<canvas>` attach/resize, `visibilitychange` pause, `WindowEventHook`, synchronous WebAudio gesture unlock, OS `prefers_reduced_motion` (Web, Windows, macOS, Linux GTK + optional `linux-portal` XDG Portal) | Yes | Yes |
| `engine_input` | Keyboard, mouse, gamepad (`gilrs` / Web Gamepad API), touch, `ActionMap` rebinding, `ActiveInputDevice`, virtual touch D-pad/buttons, automatic held-binding release on focus/visibility loss | Yes | Yes |
| `engine_camera` | Deterministic, GPU-free & ECS-free camera rig (`ADR-0009`): Lock or critically damped Spring follow, dead zone, slew-limited lookahead, bounds-mirrored `0`-leak camera shake (`R-HOLD`), exact/symmetric bounds, `SubPixel`/`SceneTexel`/`WholePx` quantization, shot stack, integer zoom-step math, `CameraTrace` & replays (`wasm32-wasip1` verified) | Yes | Yes |
| `engine_mesh` | GPU-free 3D foundation (`ADR-0010` `M1`–`M6`): `MeshAsset3d`, `StandardMaterial3d` (`Pbr` & `StylizedBanded`), `Camera3d`, frustum/AABB math, hardened untrusted-input `.glb` streaming loader, weld-by-sort MikkTSpace tangents, `f64` stabilized directional shadow cascade planner, `SkyDomeSettings3d`, `HeightFogSettings3d`, and `f32::to_bits`-pinned CPU height-fog mirror (`wasm32-wasip1` verified) | Yes | Yes |
| `engine_render` | `wgpu` renderer (WebGPU + WebGL2 fallback; Vulkan/DX12/Metal), `(W+2)×(H+2)` `SceneTarget`, `Letterbox`/`Expand`/`IntegerCrop` integer scaling + 4-slot LRU zoom cache, `SpriteBatcher`, Y-sort + `elevation`, `R8` palette remap, `ADR-0006` look/post stack (cast shadows, 3D-LUT grade, sway, `PointLight2d`, bloom, fog, vignette), `ADR-0007` GPU proxy lighting and float32 CPU mirror, instanced particles, oblique World2d meshes, `CameraRigPlugin`, `OverlayPass` hook, and optional `mesh3d` 3D pipeline (`Opaque`/`Mask`/`Blend`, PCF shadows, local 3D lights, normal maps, `sky3d.wgsl` sky dome & analytical height fog) | Yes | Yes |
| `engine_sprite` | Aseprite JSON (Hash & Array, slices, trimmed frames) + fixed-grid sheet loader, named tags/clips, loop/ping-pong/reverse playback, frame events | Yes | Yes |
| `engine_tilemap` | LDtk JSON loader (worlds, levels, tile/auto layers, `IntGrid` collision/terrain, entities + typed fields), animated tiles, tile palette cycling, chunked GPU batching, `O(1)` spatial queries, hot-reload | Yes | Yes |
| `engine_text` | AngelCode BMFont (`.fnt` + PNG) & fixed-grid bitmap fonts, kerning, word-wrap, alignment, inline colour spans, `Typewriter` reveal callbacks | Yes | Yes |
| `engine_ui` | Retained pixel-art UI at independent integer scale: 9-slice panels, buttons, labels, bars, icons, scrollable lists/grids, modal stack, JSON themes, 2D focus navigation + focus-loss pointer/touch cancellation | Yes | Yes |
| `engine_audio` | Permissive 4-bus mixer (`cpal` on desktop, WebAudio `AudioContext` auto-unlock on web), `lewton` OGG Vorbis + `hound` WAV, sidecar JSON loop points, crossfades, stingers, polyphony & pitch variation | Yes | Yes |
| `engine_net` | Game-agnostic binary WebSocket transport (`tungstenite` on desktop, `web_sys::WebSocket` on web) + in-process `LoopbackTransport`, exponential backoff reconnect, bounded send queue | Yes | Yes |
| `engine_scene` | `E1` scene SDK (`ADR-0005`): `ComponentRegistry` / `FieldSpec`, versioned `*.scene.json` & `*.prefab.json`, reversible `EditorCommand` `UndoStack`, `SceneValidator`, `< 100 µs` Play-In-Editor `PreviewSession` | Yes | Yes |
| `engine_script` | Patina Script (`.pscript`) compiler, lossless Cards ↔ Text projection, `BehaviorRegistry` (`patina.show_dialogue`, `patina.camera_shake`), `CueRateLimit`, deterministic fixed-tick runtime | Yes | Yes |
| `engine_debug` | Optional (`debug` / `debug_overlay`) `FrameDiagnostics`, `RenderStats`, `DebugGizmos`, and `ADR-0011` `F9` world-comment pinning (`plane_xy`, foot contact, `h_assumption`, allow-listed local ZIP export, desktop H.264 capture, deterministic replay journals) | Yes (core) / Desktop (`egui_overlay`) | Yes |
| `engine_steam` | Optional desktop Steam Deck environment probe (`--features steam`), isolated behind `cfg(not(target_family = "wasm"))` | Excluded | Optional |
| `engine_editor` | **Patina Studio** (`patina-studio` binary): desktop visual scene, tilemap, prefab, and `.pscript` editor (`egui` + `wgpu`) | Headless lib modules | Yes |
| `engine` | Thin facade crate re-exporting sub-crates behind granular Cargo features | Yes | Yes |
| `tools/xtask` | Workspace CLI (`web-build`, `web-serve`, `size-report`) discovering examples via `cargo metadata` and enforcing the `5.0 MB` Brotli `.wasm` budget | Host tool | Host tool |
| `tools/proxy_fit` | `patina-proxy-fit` CLI (`ADR-0007` `L2a-1`): 3D lighting proxy sidecar v1 validator, R2 importer, and L0 CPU-mirror screen-fit checker | Host tool (lib wasm-clean) | Host tool |

---

### 2D authoring and runtime boundaries

Studio, the local stdio server and headless tests use `engine_scene`'s reflection registry and revisioned scene commands. The server lives in the `engine_mcp` host crate. The runtime's `engine` facade never needs that host. [Command interface](docs/adr/0012-local-scene-command-transport.md)

A game chooses optional systems with Cargo features. For example, a game that uses sprites and audio can disable default features and enable `sprites` and `audio`. The `mesh3d` feature brings in the mesh renderer. `i18n` adds Fluent locale data and formatting to retained UI, dialogue and world labels. [Localization guide](docs/LOCALIZATION.md)

LDtk IntGrid and painted scene layers can supply fixed-step collision tiles, sensors and streaming regions. The 2D proxy pass adds shadows and colored lighting to sprites. The high tier can present high-resolution artwork while the authored reference pixels stay neutral at the reference light. Weather and fog read the same fixed-tick environment. [Lighting](docs/adr/0007-lighting-v1.md) · [World space and environment](docs/adr/0008-world-space-clock-environment.md)

Networking currently provides binary WebSocket and loopback transports. The multiplayer design describes later replication work. The desktop Steam integration detects Steam and Steam Deck environment flags.

## Execution Frame Lifecycle

Each frame runs deterministic ordered stages so fixed simulation, UI, and GPU presentation stay decoupled:

1. **Platform & Input Pump (`PreUpdate`):**
   - Poll `winit` events (intercepted ahead of `Events<RawInputEvent>` by `WindowEventHook` when `F9` `DebugPause` is active), update `ActionMap` & `ActiveInputDevice`, release held inputs on window focus/visibility loss, poll desktop hot-reload timestamps, and pump async asset & WebSocket queues.
   - Opt-in `EnvironmentPlugin` advances `WorldClock` and refreshes `Environment` (or in `FixedPreUpdate` under `ClockTick::Fixed`).
2. **Fixed Simulation Loop (`FixedPreUpdate`, `FixedUpdate`, `FixedPostUpdate`):**
   - Accumulate clamped frame delta and step fixed systems at `60 Hz` (configurable; halted cleanly while `Time::is_paused()` or `DebugPause::is_active()`).
   - `AtmospherePlugin` advances the forecast in `FixedPreUpdate`. `Physics2dPlugin` resolves kinematic movement and publishes sensor events in `FixedPostUpdate`. Streamed terrain owns its collision grids for the lifetime of its region.
   - `CameraRigPlugin` steps active `CameraRig` instances at the end of `FixedPostUpdate` (`ADR-0009`), and `Time::fixed_alpha()` exposes `[0.0, 1.0)` for render interpolation.
3. **Variable Update (`Update` & `PostUpdate`):**
   - Step sprite/tile animations, `Typewriter` text, retained UI focus/layout, hierarchy propagation (`Transform` -> `GlobalTransform`), and `camera_rig_apply` (`CameraRig` -> `Camera2d` + `CameraZoom`).
4. **Extract & Modular Render Pipeline (`Extract`, then `Render` walking `RenderPhase::ORDERED`):**
   - **`Opaque3d` (`mesh3d` Route A2):** When an active `Camera3d` is extracted, runs lazy stabilized 1/2-cascade `Depth24Plus` directional shadow prepasses (`M4`), draws instanced `Opaque` & `Mask` 3D batches (`Pbr` & `StylizedBanded` with directional + `<= 32` local lights, MikkTSpace normal maps, and analytical exponential height fog), draws the early-Z `sky3d.wgsl` procedural sky dome (`CompareFunction::LessEqual`, `0` float targets, `M6`), and composites back-to-front `AlphaMode3d::Blend` meshes into `SceneTarget` (`ADR-0010`).
   - **`World2d`:** Draws visible tilemap chunks and Y-sorted + elevation-ordered 2D sprites (with optional `R8` palette remap and `ADR-0006` silhouette shadow resolve) into the `(W+2)×(H+2)` `Rgba8Unorm` `SceneTarget`.
   - `World2d` also depth-tests oblique meshes against sprite receivers. Lit tiers sample directional occlusion and apply the relative reference rig.
   - **`LightingAndGrade`:** Instanced particles and low-resolution 3D-LUT colour grading with time-of-day cross-fades (`ADR-0006`).
   - **`Transition`:** Samples the internal scene for fade, wipe, mosaic, flash or a registered shader. The renderer rate-limits flash onsets and composites UI afterwards.
   - **`CompositeUpscale`:** Nearest-neighbour integer upscale (`Letterbox`, `Expand`, `IntegerCrop`, or scissored zoomed integer scale `S'`) shifting by `-cam_frac * scale` with exact sRGB compensation.
   - **Native Post Stack (`PostLights` → `PostContactShadows` → `PostBloom` → `PostDepthOfField` → `PostFog`):** Runs at physical output resolution through `PostTarget` when active (`ADR-0006`; on Route A2 `Camera3d` frames, 3D emissive drives `PostBloom` while 2D `PostLights` and 2D `PostFog` are suppressed so 3D lighting and 3D height fog own the frame cleanly).
   - **`Ui`:** Retained pixel-art UI rendered at its independent integer scale and composited crisp-nearest over the scene.
   - **`DebugOverlay`:** Executes the `egui`-free `OverlayPass` hook (`ADR-0011` `F9` pinning HUD on window surfaces; skipped on offscreen `render_to_external` clean captures).
5. **Cleanup (`Last`):**
   - User cleanup systems, deferred `SceneStack` transitions, and double-buffered `Events<T>` swap.

---

## World Space, Clock, Environment & Unified Lighting (`ADR-0007`, `ADR-0008`, `ADR-0010`)

- **Lighting Space `(X, Y, H)` vs 3D `Y-up` Metres:**
  - In 2D/2.5D lighting space (`engine_core::world_space`), `X` is east (`+X` right), `Y` is ground depth (`+Y` down toward viewer), and `H` is height above ground in world pixels (`plane = (X, Y - H)`).
  - In 3D (`engine_mesh`), coordinates are right-handed `Y-up` metres (`+X` east, `+Y` up, `-Z` north), converted losslessly via `PixelsPerMeter` (`xyh_to_yup` / `yup_to_xyh`, handling the `det = -1` reflection and `FrontFace::Cw` mirrored-transform winding automatically).
- **`WorldClock` & `Environment` (`ADR-0008 §9`):**
  - `WorldClock` tracks deterministic `i64` day + `f64` seconds-of-day (`86,400` world seconds/day) with slew/snap authority sync and zero wall-clock calls.
  - `Environment` exposes read-only `clock()` and `weather()` (`WeatherState::fog_density`, `cloud_cover`, `precipitation`, `wind`, `surface_wetness`, `snow_cover`). Renderers strictly **only read** `Environment` (computing zero sun-arc math from `WorldClock`; sun/moon direction and colour come from `DirectionalLight` and `SkyLight`), while 2D frames without an active `Camera3d` remain byte-identical when `EnvironmentPlugin` is added.
- **Unified Light Rig (`ADR-0007` & `ADR-0010`):**
  - `DirectionalLight`, `SkyLight`, `LightReference`, `PointLight2d + LightHeight`, and `SpotLight` are shared across 2D proxy lighting (`ADR-0007`, reference fixtures, CPU mirror and Vulkan/GL World2d readbacks, fitted sidecars and hot reload) and 3D `Pbr` / `StylizedBanded` shading (`M2`–`M6`, live on `main`).

---

## Architecture Decision Records

- [ADR-0001: World Model — `hecs` ECS, Typed Resources, and Scene Stack](docs/adr/0001-world-model-ecs-and-scene-stack.md)
- [ADR-0002: Renderer Structure — Pixel-Perfect Pipeline, WebGL2 Compatibility, and Phase 2 3D Path](docs/adr/0002-renderer-structure-pixel-perfect-and-3d-path.md)
- [ADR-0003: Asset Contract, Streaming Bundles, and Permissive Audio Stack](docs/adr/0003-asset-formats-streaming-and-audio-licensing.md)
- [ADR-0004: Retained Pixel-Art UI System](docs/adr/0004-retained-pixel-art-ui.md)
- [ADR-0005: Reflection, Versioned Scene Documents, and E1 Editor SDK](docs/adr/0005-reflection-scene-document-and-editor-sdk.md)
- [ADR-0006: Overworld Look Stack — Cast Shadows, 3D-LUT Grade, Sway, and Fused Native Post](docs/adr/0006-look-stack.md)
- [ADR-0007: Lighting v1 — Light Model, Proxy Shadows, Lit `World2d`, and Day/Night Rig](docs/adr/0007-lighting-v1.md)
- [ADR-0008: World-Space Contract, `WorldClock`, `Environment`, and Fog Ownership](docs/adr/0008-world-space-clock-environment.md)
- [ADR-0009: Deterministic Camera Rig (Follow, Lookahead, Bounds-Safe Shake, Zoom Steps, Shots)](docs/adr/0009-camera-rig.md)
- [ADR-0010: Phase 2 3D Rendering Pipeline — `engine_mesh`, Unified Light Model, and `M1`–`M9` Delivery](docs/adr/0010-phase2-3d-pipeline.md)
- [ADR-0011: Patina In-Context Rolling-30s Debugger & World-Comment System](docs/adr/0011-in-context-rolling-debugger.md)
- [ADR-0012: Shared Scene Commands and Local Stdio MCP](docs/adr/0012-local-scene-command-transport.md)
- [ADR-0014 (proposed draft, not implemented): Shared Live Session and One Undo History](docs/adr/0014-shared-live-session-and-one-undo-history.md)
