# Storage compatibility baseline

18 December 2026 · [Rollout](storage-plan.md#implementation-order) · [Version table](project-upgrades.md#versions-in-this-source-revision)

Use this baseline to tell a change to an authored game from a change to its
runtime or its packaging. The reference is the loose-file export at
[`95c06c0d`](https://github.com/k4z-1337/Patina-Engine/commit/95c06c0dc066305c081b24a516094d6e25dc2b17).
These observations describe existing behavior. The later readers and
writers in the plan have separate acceptance tests.

## Inputs and identities

Preserve the [Preview 1 projects](../testdata/upgrade/preview1/README.md)
and [Preview 2 downloads](../testdata/upgrade/preview2/README.md) without
regeneration. Use copies for edits. Preview 1 includes Meadowbrook without
a manifest. Both Preview 2 projects have v1 manifests and v3 maps, with
only the map's space step (3 → 4) pending. Firefly Crossing here is the walking map from the
release. The later quest is a separate authoring recipe.

| Preview 2 map | Source bytes | Exported scene bytes | Ground, Decor, Collision chunks | Occupied cells in that order |
| --- | ---: | ---: | --- | --- |
| Meadowbrook | 9,822 | 8,343 | 4, 4, 1 | 240, 35, 9 |
| Firefly Crossing | 131,515 | 26,533 | 16, 16, 4 | 2,209, 517, 141 |

- [Scene tests](../crates/engine_scene/tests/storage_baseline.rs) pin
  the original five files, six signed grid regions, decoded cells,
  projections and ordinary save behavior on native and WASI. Meadowbrook
  can change whitespace on its first save.
- [MCP tests](../crates/engine_mcp/tests/cases/project_upgrade.rs) inspect
  both starters twice. A mixed project checks the eight owner registrations,
  including every adjacent step the upgrade report offers. Keep the original
  inputs when extending the expected chains.
- [Export tests](../crates/engine_sprite/tests/storage_export.rs) use stub
  players to isolate the writer, pin the loose scene payload and Play
  content digest, and independently hash the complete output of two
  different project copies. The starter atlas is generated. External
  source hashes are a separate input to `play_content_digest`. A journey
  also binds the scene path, project manifest and authored document.
- [Studio replay](../crates/engine_editor/src/replay.rs) checks the initial
  save and a recorded tick digest. A 2D v4 map and v3 prefab digest as v3
  and v2, in the MCP debugger too. The special v3 → v2 projection rule
  applies only to a map with no explicit projection. Meadowbrook's checkpoint
  at tick 60 remains
  `55539ec44c1d595bff1d055c856275f8cdae173f069f876db6f4c74ab5a38df8`.

## Readers, writers and derived data

Paths below start at `crates/<crate>/src` unless they begin with `tools/`,
`examples/` or `tests/`. The [registry](../crates/engine_sprite/src/upgrade.rs)
collects the format owners. The filesystem applies reviewed changes through
[one journal](../crates/engine_upgrade/src/fs.rs). A successful migration
there proves only part of the read and write paths below.

| Authoring type and upgrade owner | Other reads, edits and writes to exercise |
| --- | --- |
| Project · `engine_scene/upgrade.rs` | `project/mod.rs` persists drafts and reads manifests. `project_files.rs` and `engine_script/types.rs` feed project discovery and behavior registration. Studio's `engine_editor/state.rs` bootstraps sample projects. `engine_sprite/project/export.rs` reads the game title separately, with a 64 KiB limit and a fallback. Test titles against full manifest reads up to 1 MiB. |
| Maps · `engine_scene/upgrade.rs` | `document.rs` and `document/save.rs` parse, save, snapshot and recover. `file_ops/maps.rs` creates maps. `file_ops.rs` rewrites paths in maps, prefabs and recovery copies. Exercise escaped paths, numeric token spelling, sign and stale comment changes. Studio's tracker normalizes map bytes. Standalone `engine_mcp/session.rs` tracks the original bytes. |
| Prefabs · `engine_scene/upgrade.rs` | `project_prefabs.rs` resolves files, `drafts/prefab.rs` saves edits and `project_files.rs` reads names for the explorer with a lower limit. Check draft, scan, rename, reference override, flatten and missing dependency errors. |
| Sprite recipes · `engine_sprite_import/upgrade.rs` | `engine_sprite/project/mod.rs` checks, revises and saves sprite documents. `project/bundle.rs` stages recipes, `project/preview.rs` cooks previews and `png_import/scene.rs` loads them. Distinguish sheet JSON from Patina recipes when probing by suffix. |
| Aseprite settings · `engine_aseprite/upgrade.rs` | `import.rs` parses settings. `engine_sprite/native/library.rs` and `engine_tilemap/aseprite_scene.rs` consume them and watch dependencies. Preserve missing-version semantics at 1 when changing the current version. Exercise the 1 MiB authoring and 64 KiB runtime limits. |
| Lighting · `engine_sprite/proxy_sidecar.rs` | `proxy_binding.rs` loads and decodes sidecars. `tools/proxy_fit` imports and checks files. Cover both names and missing or changed dependencies. |
| Material · `engine_material/upgrade.rs` | `MaterialDef`, `engine_scene/material/project.rs`, material drafts, `engine_render/material/assets.rs` and export each handle definitions or referenced files. Test 1 MiB authoring versus 64 KiB export, texture and shader references, hooks and hot reload. |
| Audio loop metadata · `engine_assets/upgrade.rs` | `engine_sprite/project/sound_loop.rs` reads, saves and restores edits. Export copies sidecars. `engine_assets/lib.rs` decodes them at runtime. The existing runtime test accepts version 99 while the authoring path refuses future versions. Resolve this before switching readers. |

Some legacy typed readers reject unknown keys. Upgrade inspection must
preserve unrecognized bytes or block the conversion. Dropping those keys
would invalidate the restore and editing tests.

### Additional consumers

- **Scripts and companions.** `engine_script/drafts.rs` owns save, reload
  and recovery. `parser.rs`, `compiler.rs` and `scene_play.rs` check sources.
  Trace `engine_editor/script_workspace.rs`, `engine_mcp/script.rs`,
  `engine_sprite/project_checks.rs` and the exporter's script read. Scene
  scripts have a smaller limit than the parser. File relocation currently
  covers PNG and sound companions. Extend it to every new dependency.
  Preserve LDtk input and the separate `*.structure.json` loader.
- **Preferences.** `engine_core/storage.rs` persists desktop JSON strings
  and browser origin keys. `engine_input/players/mod.rs` uses
  `local-players.v1` for profiles, remaps and haptics. The accessibility
  preferences in `engine_ui/accessibility/preferences.rs` use
  `accessibility.v1`. Cover Harbor and Signal Ferry namespaces. The desktop
  fallback to an empty map on malformed input makes a blind rewrite unsafe.
- **Spatial data.** `engine_scene/document.rs` stores signed 16 × 16 chunks.
  `commands.rs`, `review.rs`, `terrain/live.rs` and `navigation/layers.rs`
  depend on cell identity and undo. Studio's `viewport_gpu.rs` needs visible
  cells and Wang neighbors. MCP's `session/viewport.rs` and `debugger.rs`
  can inspect chunks outside the camera. Include collision extraction,
  `engine_scene/ldtk.rs`, `engine_tilemap/project.rs` and the starter atlas
  scan in `engine_tilemap/starter.rs`. The latter caps a dense region at
  1,048,576 cells. Streaming sidecars alone will not remove that bound.
- **Saves and recordings.** Preserve `engine_save/archive.rs` and
  `indexeddb.js`, Studio journey game and slot digests, `engine_mcp/playtest.rs`,
  `engine_net/session.rs` and `replay_evidence.rs`. Exercise the slot transfer
  and terrain rollback fixtures. A future content ID cannot be narrowed
  into an existing network or replay hash.

### From Play to an installed game

1. `engine_editor/export_panel.rs`, `engine_mcp/session.rs` and its
   `scene_export_web` alias use the [shared exporter][exporter]. Check
   preflight, dependency collection, generated starter art, script
   embedding, prior-output checks and relocation. Only some dependencies
   are hashed in preparation. A file size alone cannot identify a
   reviewed input.
2. [The player][player] resolves the executable directory, macOS
   Resources or browser origin. All three player variants load
   `assets/scene.json`. Include initial sprite hitbox readiness, scene
   menus, separate tilesets and enrolled structures. The area streaming
   plugin also loads external levels and painted atlases by group
   through `engine/streaming/{assets,painted,persistence}.rs`.
3. Trace `engine_assets/{lib,bounded,browser_png}.rs`, sprite libraries,
   tileset dependencies, material and particle assets, `engine_audio/sync.rs`
   and late completions after eviction. Check requests for sidecars that
   may be absent separately from missing declared files.
4. [Build and smoke checks][bundle], `tools/distribution/authored_smoke.py`,
   `tools/authoring_verify/play.py` and `tools/export_verify/build_scenes.py`
   inspect loose files or source JSON. Test bundle inclusion, script
   identity, modified export refusal, installed SDK rebuilds and the
   outer [release ZIP](../tools/release_bundle/README.md) independently.
5. `tools/aseprite_verify/authored.mjs`, `tools/browser_verify/meadowbrook.mjs`,
   `tools/export_verify/crossing.mjs`, `tools/performance_verify/{authored,resolve}.mjs`
   and `tools/storage_verify` depend on the exported layout. Check
   `tools/lighting_verify` and `tools/xtask` for sidecar and web staging.
   `tools/render_bench/src/meadowbrook.rs` reads the source map. Its
   `scene_file.rs` deals with a separate benchmark format.

## Observed startup and memory

Linux x86-64, Ubuntu 26.04.1, AMD Ryzen 7 9700X. Both players used
960 × 540 windows for a 320 × 180 scene. Vulkan selected llvmpipe
(LLVM 22.1.2). Chromium 159.0.8154.6 selected SwiftShader through WebGPU
and ANGLE SwiftShader through WebGL2. These are software measurements.
Hardware, driver and Safari measurements remain separate.

Each pair shows the first run followed by the repeat. Source means the
local optimized development build of the native tools and player with
the web build of the same game source. The scene and generated atlas
were byte-identical across both builds and both targets for each map.

| Starter | Build | Renderer | Spawn, ms | Memory | HTTP body bytes |
| --- | --- | --- | ---: | ---: | ---: |
| Meadowbrook | Preview 2 | Vulkan | 214.41 / 213.05 | 125,624 / 125,452 | Local files |
| Meadowbrook | Preview 2 | WebGPU | 253.21 / 210.62 | 3,473,408 / 3,473,408 | 8,626,110 / 8,388,249 |
| Meadowbrook | Preview 2 | WebGL2 | 163.96 / 137.78 | 3,735,552 / 3,735,552 | 8,626,110 / 8,388,249 |
| Firefly Crossing | Preview 2 | Vulkan | 209.69 / 210.21 | 129,936 / 130,376 | Local files |
| Firefly Crossing | Preview 2 | WebGPU | 325.35 / 281.23 | 4,784,128 / 4,784,128 | 8,644,300 / 8,388,249 |
| Firefly Crossing | Preview 2 | WebGL2 | 235.18 / 265.86 | 5,636,096 / 5,636,096 | 8,644,300 / 8,388,249 |
| Meadowbrook | Source | Vulkan | 211.93 / 211.08 | 129,536 / 129,848 | Local files |
| Meadowbrook | Source | WebGPU | 253.44 / 218.39 | 3,473,408 / 3,473,408 | 8,801,386 / 8,561,300 |
| Meadowbrook | Source | WebGL2 | 172.87 / 139.12 | 4,325,376 / 3,735,552 | 8,801,386 / 8,561,300 |
| Firefly Crossing | Source | Vulkan | 209.83 / 208.58 | 134,784 / 134,984 | Local files |
| Firefly Crossing | Source | WebGPU | 327.03 / 282.40 | 4,784,128 / 4,784,128 | 8,819,576 / 8,561,300 |
| Firefly Crossing | Source | WebGL2 | 231.45 / 212.39 | 5,636,096 / 5,832,704 | 8,819,576 / 8,561,300 |

- **Spawn** spans process start or navigation through the first captured
  frame meeting the starter's image checks. The harness then presses
  Right and requires a visible response. Capture and polling add time.
  Each observation is an upper bound on first visible spawn. A single
  pair cannot establish a percentile or a performance target.
- **Vulkan memory** is the process resident high-water mark in KiB at
  spawn. Each launch uses a fresh process. The OS file cache is untouched.
- **Browser memory** is Wasm linear capacity in bytes after movement.
  It grows monotonically for that instance. It excludes JS and GPU
  memory. Each backend uses a fresh browser context, then a second page
  in that context. The loopback server allows caching for ten minutes.
  The first load requested five bodies. Only the Wasm body was requested
  again in these runs. Do not assume offline support or full cache reuse.

## Export receipts

Each SHA-256 below covers the sorted output file hashes. The full
receipts include the executable or web shell, so a change in a player
can change the receipt even when the exported scene matches.

| Starter | Build | Linux | Web |
| --- | --- | --- | --- |
| Meadowbrook | Preview 2 | `12ef7bbd32b837d3de17495eac64635948669078cd286083dc0a28e8637717e2` | `c741493ab1001cc37710b5ad3609f064506f5cd0fe75d906be420f11389d054e` |
| Firefly Crossing | Preview 2 | `2ef13f4bddd4512a092b9a811989d82fde15958facff904460ae31023db01eb0` | `34aa35ff29009c93b9b0030bdaf9fd67a625e1ce3161386597b51d085897ba8d` |
| Meadowbrook | Source | `f8bd8ee63886bbc4e02e9c11437958442fd3d8b6e8e59f64edd1f6be36331381` | `caaa2d8ac14a86044318bcc8686b131b085a9d035476aa8a9155a450de826226` |
| Firefly Crossing | Source | `4636e124feb9116919c26fcfcb534319218174257196f46aab208842a39b9dfd` | `02fa313aa3081033f1dcaf5687451525bd39e5b245756aad5ebbb08d821384a3` |

## Repeat the checks

Use [the browser setup](../tools/export_verify/README.md), Chromium,
FFmpeg, Xvfb and the Linux XTest library. Use a fresh output directory
for every run. For Preview 2, check the [archive hash](../STATUS.md#preview-2),
extract the download and set `BUNDLE` to the directory containing
`patina-studio`. Use Python 3.11 or newer.

```sh
cargo test --locked -p engine_scene --features materials --test storage_baseline --test upgrade_preview1
cargo test --locked -p engine_scene --features materials --test storage_baseline --target wasm32-wasip1
cargo test --locked -p engine_mcp --test stdio project_upgrade:: -- --test-threads=1
cargo test --locked -p engine_sprite --features import-authoring --test storage_export
PATINA_SOFTWARE_GPU=1 python3 -B tools/storage_verify/run.py target/storage-release --bundle "$BUNDLE"
```

The WASI command needs Wasmtime as `CARGO_TARGET_WASM32_WASIP1_RUNNER`.
For the development comparison build the [Linux and web players][players]
and run the same measurement without `--bundle`.

```sh
cargo build --locked -p engine_editor --bin patina-studio -p engine_mcp --bin patina-mcp
PATINA_SOFTWARE_GPU=1 python3 -B tools/storage_verify/run.py target/storage-local
```

[The runner](../tools/storage_verify/run.py) uses temporary copies,
verifies the recorded Meadowbrook replay, exports twice through MCP,
rehashes both directories and checks the selected players. It removes
the project copy before launching the relocated games. Inspect
`receipts.json`, `launch.json`, the spawn and movement screenshots and
`replay.log` for Meadowbrook. Keep the [full traversal checks][players]
and [frame budgets](frame-budgets.md) as separate gates.

[exporter]: ../crates/engine_sprite/src/project/export.rs
[player]: ../crates/engine/examples/authored_scene.rs
[bundle]: ../tools/distribution/bundle.py
[players]: ../tools/export_verify/README.md
