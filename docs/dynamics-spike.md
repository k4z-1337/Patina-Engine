# Optional 2D dynamics spike

The depot uses a kinematic forklift to push six crates across a six-plank hinged bridge. A scale counts distinct crates through a filtered sensor. W changes the atmosphere's wind and I changes its temperature. The game reads the resulting weather at fixed ticks to apply wind impulses and select dry or icy friction.

## Integration

Enable the engine's `dynamic-physics` feature and install `DynamicsPlugin` after `Physics2dPlugin`. Use the existing kinematic controller for characters. With a rigid-body component on the same entity, its resolved position drives a position-based proxy each tick. The solver writes back only dynamic prop transforms. Fixed world geometry can provide colliders to both systems. Scene roots provide world-space poses. Metres stay inside the backend. The default scale is 32 logical pixels per metre and the depot runs at 60 Hz. Public lengths use pixels, velocities use pixels per second, impulses use kilogram-pixels per second, density uses kilograms per square metre and angles use radians.

The scene registry exposes `engine.rigid_body_2d` and `engine.joint_2d` in Studio and MCP. The body settings specify a stable string ID, body kind, box half-extents, circle radius or convex polygon, local offset, sensor flag, friction, restitution, density, membership/mask, initial velocity, rotation lock and continuous collision detection. Contact filtering requires both masks to accept the other body. Hinge settings reference two body IDs and two pixel-space local anchors. Duplicate IDs, unsupported parents and missing endpoints surface in the `DynamicsIssues` resource. `docs_search`, `schema_describe`, `entity_get` and `transaction_apply` cover discovery, inspection, preview and editing. The stdio regression saves a modified ice surface and hinge after validating, undoing and redoing the edit.

The physics world exposes sorted contact/sensor pairs and enter/exit events, raycasts, impulses, surface changes and kinematic targets through Patina types. Rapier 0.36.1 uses its single-threaded enhanced-determinism implementation. The default game dependency graph and Wasm exports exclude the solver. Patina Studio (`View → Physics gizmos`) renders rotated box/circle colliders (color-coded by dynamic/kinematic/fixed/sensor), Edit-mode velocity vectors, and hinge-joint anchor tethers/rings (flagging missing or misaligned endpoints), and steps an isolated 60 Hz `DynamicsWorld` during Play-In-Editor (`F5`) without mutating the authored scene. MCP's isolated `debug_session` runs the same fixed-tick solver, streams `dynamic_contact` events, reports `dynamics_issues`, renders matching collider/hinge gizmos into `capture` PNGs, and verifies deterministic `DBG-*` pin replays over stdio. [Rapier determinism](https://rapier.rs/docs/user_guides/rust/determinism/)

## Exported games (hub #2977)

Studio's **File → Export game…** and MCP's `scene_export` call the same `preflight_export` and `export_scene`. A scene with an authored `engine.rigid_body_2d` or `engine.joint_2d` and no destructibles exports with the **dynamics player**, `authored_scene_dynamics`: the plain player's code built with `dynamic-physics`. A scene with destructibles keeps the destruction player, which steps authored bodies in the same solver. Every other scene keeps the plain `authored_scene` player, which carries no solver: with its features, `cargo tree` shows no rapier on native or `wasm32`, and the browser workflow checks that.

- **Before (reproduced over stdio):** `scene_export` refused any rigid body: "Scene entity 1 uses engine.rigid_body_2d, which needs a game-specific engine entry point." The same scene played in Studio.
- **What the game runs:** `DynamicsPlugin`, as Studio's Play and MCP's `debug_session` do: the same settings (32 px per metre, gravity 320 px/s² down) and one solver step per 60 Hz fixed tick. The scene stands in a fresh solver world when it loads, as in Play and `debug_session`, not in the one that has stepped empty since the game started (its broad phase counts those steps). The solver writes back the transforms of dynamic bodies, and the player draws each body's sprite at its position and rotation. Dynamic and fixed bodies are not actors: the arrow keys and Tab never drive them. A kinematic body with a sprite stays an actor that the arrow keys can drive. Scripts get no new physics API; they reach bodies only as in Play.
- **The same steps (proven):** `testdata/dynamics/yard` is a crate yard: a fixed floor, two crates (one turned), a ball thrown left, and a bob on a hinge from a fixed pin. `DynamicsWorld::digest` hashes every body's position, rotation, velocity and angular velocity in ID order, and `testdata/dynamics/yard/digests.json` pins it after each second of steps for ten seconds. These all reach every pinned digest:
  - Studio's Play (`step_play` at 1/60 s);
  - MCP's `debug_session` at `hz` 60 (`step`, `step_until`, `scrub`, `hit` and `inspect` return `dynamics`: `steps`, `bodies` and `digest`);
  - the exported Linux game (`PATINA_DYNAMICS` lines, and `--smoke-ticks 600`);
  - the exported web game in Chromium on WebGPU and on the WebGL2 fallback (console lines).
- **Checked before anything is written:** export judges the scene's bodies and hinges together with `engine_scene::dynamics::findings`, the check that `scene_validate` and Studio's Problems list report (problem code `scene.dynamics_dropped`). It finds what the solver would drop, in the solver's own words (MCP's `dynamics_issues`):

  | Finding | The solver's words | Where |
  |---|---|---|
  | `dynamics.no_transform` | `physics body {id} has no transform` | the entity's `engine.transform` |
  | `dynamics.duplicate_body` | `duplicate body ID {id}` (every body with it) | `settings/id` |
  | `dynamics.too_many_bodies` | `invalid or duplicate body {id}` (past 4,096 bodies, in ID order) | `settings/id` |
  | `dynamics.out_of_range` | `invalid or duplicate body {id}` (placed beyond 1,000,000 px on an axis, or not finite) | the entity's `engine.transform/xy` |
  | `dynamics.duplicate_joint` | `duplicate joint {id}` (every joint with it) | `settings/id` |
  | `dynamics.too_many_joints` | `{joint}: invalid or duplicate joint` (past 4,096 attached hinges, in ID order) | `settings/id` |
  | `dynamics.missing_endpoint` | `{joint}: missing first joint endpoint` (or second) | `settings/first` or `settings/second` |

  Export refuses with the first, as `Scene entity {n} component {component}: {words} ({code} at {path}, expected …, got …). {fix}`; validation's message ends with the same text. Settings a component refuses (a negative half-extent, an unknown field) are refused first, in the component's own words, as for every component export carries. The solver used to skip a body without a transform silently; it now reports it.
- **Wrong player:** a scene with bodies refuses the plain player, a scene without destructibles refuses the destruction player, and a scene without bodies or hinges refuses the dynamics player. A build of export without `engine_sprite`'s `dynamics` feature cannot judge bodies, so it refuses them; Studio and patina-mcp enable it, and no player does.
- **Players:** the web player is at `player-dynamics/` in the SDK, `target/web-dist/authored_scene_dynamics`, or `PATINA_WEB_PLAYER_DYNAMICS`. The native player is at `player/patina-player-dynamics`, the built example, or `PATINA_NATIVE_PLAYER_DYNAMICS`, and its file name must end in `dynamics`. The SDK bundle and `release.yml` package it, and the bundle's own check exports the yard with the installed tools and steps it to the pinned digest.
- **Size:** measured on Homebase (Ryzen 7 9700X, Linux, rustc 1.98.1) at this slice's code, as [destruction](destruction.md) measures its player: `xtask web-build --release` (`wasm-release`, no `wasm-opt`, Brotli quality 11, window 22; KB is 1,024 bytes) and `cargo build --release` for the desktop player. Only scenes with bodies or hinges pay it.

  | Player | Wasm | Brotli | Desktop |
  |---|--:|--:|--:|
  | `authored_scene` (plain) | 7,928,570 B | 1,596.5 KB | 15,339,528 B |
  | `authored_scene_dynamics` | 9,397,853 B | 1,943.8 KB | 17,260,392 B |
  | Dynamics adds | 1,469,283 B | 347.3 KB | 1,920,864 B |
  | `authored_scene_destruction`, for comparison | 9,871,523 B | 2,023.3 KB | 17,940,176 B |

  The plain release Wasm and desktop player contain no `rapier` string; the dynamics player's contain 128 and 100 lines with it.
- **Not judged before Play, and not proven:**
  - a hinge to a body destruction makes (`destruct-…`), an authored ID that clashes with one, and the 4,096-body cap counted with destructible pieces. Play's `dynamics_issues` still reports them.
  - a character pushing bodies. The player moves characters after the solver step (`Physics2dPlugin` in `FixedPostUpdate`); Studio's Play moves its walker before. The digests are proven only for scenes in which no character touches a body.
  - speed on real GPUs, Safari, and physical devices.

## Convex polygon colliders

A collider shape can be `{"kind":"polygon","points":[[x,y], ...]}`, giving corners in pixels local to the body (before `offset`), in either winding. `check_polygon` refuses with a reason anything the solver would reshape or reject:
- fewer than 3 or more than 16 corners (`MAX_POLYGON_POINTS`);
- a corner that is not finite or is beyond 8192 px;
- repeated corners;
- a corner that turns less than `MIN_POLYGON_TURN` (about 2°), which the solver would merge silently;
- a corner that bends the wrong way;
- a self-crossing outline (every corner must lie strictly inside every edge, which refuses stars);
- an area below 0.01 px².

The solver gets the authored corners unchanged, reversed to counter-clockwise when needed. Studio's physics gizmos and MCP capture PNGs draw the outline.

`crates/engine_physics_rapier2d/tests/polygon.rs` covers:
- each refusal;
- a JSON round trip;
- a square polygon that falls, rests and takes impulses like the box it describes;
- a tilted triangle settling on an edge, with bit-identical traces for either winding;
- a pinned 24-polygon pile digest, identical native and on `wasm32-wasip1`.

Mutation checks: removing the convexity loop, or the winding fix, fails tests. Over stdio, the depot test turns a crate into a wedge. It discovers the shape in `schema_describe` and `docs_search`, checks that concave, straight and two-point outlines are refused with the reason, and dry-runs, applies, undoes and redoes the edit. It then steps the wedge in `debug_session` without issues and saves.

## Engine-made compound bodies

`DynamicsWorld::spawn_compound` takes a `CompoundBody2d`: a stable ID, dynamic or fixed, and 1 to 256 parts (`MAX_COMPOUND_PARTS`). Each part is a collider with its own given mass, from 0.001 kg to 10,000 t, rather than a density, so destruction debris weighs what its pieces weigh. Contacts, state, impulses, raycasts and removal use the one ID for every part. Compound bodies are made at run time by the engine, for destruction sections and rubble, and are never authored, so they have no reflected component.

`tests/compound.rs` covers mass, falling and resting as one piece, whole removal, fixed compounds holding still and holding things up, the refusals, and a pinned digest of 12 falling chunks, identical on native and `wasm32-wasip1`. The existing `stack` digests are unchanged.

`DynamicsWorld::set_fixed_pair_contacts(id, false)` stops a fixed body reporting contacts with other fixed bodies; moving bodies still touch it. Authored bodies keep the default (on). Destruction turns it off for intact pieces and rubble, so a standing wall of touching fixed bricks costs no narrow-phase work and sends no contact events.

## Local measurements

The fixture adds 48 seeded loads to 19 authored bodies, drives the forklift for 200 ticks and applies periodic impulses to a crate. The golden records six IEEE-754 values per body and all active contact/sensor pairs every 17 ticks over 6,000 ticks. Both targets produced SHA-256 `79af7d4e95f6f93e5ca3add91b270561d6cd1462c1496768e58f0f07d30d0eca`. Peak simultaneous pairs numbered 116. CI runs this same assertion on both targets.

| 67 bodies at 60 Hz | First 600 ticks, mean | All 6,000, mean | All 6,000, p95 |
| --- | ---: | ---: | ---: |
| Native x86-64 | 39.4 µs | 27.6 µs | 45.8 µs |
| wasm32-wasip1, Wasmtime 51.0.1 | 72.2 µs | 46.7 µs | 85.5 µs |

These samples time the solver step and collection of contact events on a shared Ryzen 7 9700X with rustc 1.98.1 and the workspace test profile. Rendering, snapshot hashing and ECS reconciliation are outside the timed region.

| Same depot with default engine features | Bound Wasm bytes | Brotli bytes |
| --- | ---: | ---: |
| Kinematic only | 4,545,129 | 987,783 |
| With optional dynamics | 5,984,270 | 1,351,379 |
| Added | 1,439,141 | 363,596 |

Both builds use the same art, authored scene, controls, release profile and wasm-bindgen. The measurement uses Brotli quality 11, window 22. Binaryen was unavailable for this run. The optional build fits the 5,000,000-byte Brotli budget. Native Vulkan on llvmpipe and both Chromium software backends on SwiftShader delivered cargo with actual keypresses. Their framebuffer readbacks verify the forklift and the scale's successful delivery state.

## Reproduce

```sh
cargo run -p engine --features dynamic-physics --example dynamics_depot
cargo test --locked -p engine_physics_rapier2d --features solver --test stack -- --nocapture
CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --locked -p engine_physics_rapier2d --features solver --target wasm32-wasip1 --test stack -- --nocapture
cargo test --locked -p engine --features dynamic-physics --example dynamics_depot
cargo test --locked -p engine_mcp --test stdio dynamics::
python3 tools/dynamics_verify/size.py
cargo xtask web-build --release --example dynamics_depot
node tools/dynamics_verify/depot.mjs target/web-dist/dynamics_depot webgpu
node tools/dynamics_verify/depot.mjs target/web-dist/dynamics_depot webgl2
```

The browser commands use the Playwright installation and environment in the Browser 2D workflow. For desktop evidence use `xvfb-run -a --server-args="-screen 0 640x400x24" python3 tools/dynamics_verify/desktop.py target/debug/examples/dynamics_depot target/dynamics-proof` with X11, XTest, FFmpeg and a Vulkan driver. The spike meets the measured thresholds for this scene. Matthew owns the decision to expand the optional backend's scope.
