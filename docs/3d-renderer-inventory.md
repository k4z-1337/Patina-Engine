# 3D renderer inventory

**Keep one production renderer.** Patina renders 3D through `engine_render`
with `mesh3d`. Keep its device, passes, targets and recovery path. Adopt
individual capabilities only in their scheduled milestones. No performance
port or deletion follows from the comparison. Both standalone crates still
ship as SDK source.

This is a source audit of `ed4d4471`. It covers all 69 tracked files under
[engine_gpu](../crates/engine_gpu/README.md) and
[engine_gpu_3d](../crates/engine_gpu_3d/README.md). The comparison and M7
revisions below are separate from that baseline. The counts describe
source declarations and recorded evidence. This audit ran no builds.

- [Decision and evidence](#decision-and-evidence)
- [3D modules](#3d-modules)
- [Device layer](#device-layer)
- [Consumers and packaging](#consumers-and-packaging)
- [Regression coverage](#regression-coverage)
- [Before removing anything](#before-removing-anything)

## Decision and evidence

The [engine features](../crates/engine/Cargo.toml) route `mesh3d` to
`engine_mesh`, `render` and `engine_render/mesh3d`. The production path
(A) owns [GPU setup](../crates/engine_render/src/gpu.rs),
[extraction](../crates/engine_render/src/mesh3d/extract.rs),
[draw passes](../crates/engine_render/src/mesh3d/pass.rs) and
[scene targets](../crates/engine_render/src/scene_target.rs).
The standalone comparison path (B) uses `engine_gpu_3d` over `engine_gpu`.

| Recorded evidence | Consequence |
|---|---|
| The paired comparison captured 184 of 192 entries on Mesa Vulkan and GL and Chromium SwiftShader WebGPU and WebGL2. Flat and grid were the two rankable scenes. For each of those scenes the offscreen images matched byte for byte between A and B on each API. | Compare like scenes on the same API. Lit, fog and clear remain diagnostic. |
| On all four APIs A showed box 65 and a red centre at (86, 70) in the 48-light case. B omitted the box and returned black at both light probes. The run had no per-light ID readback. | Preserve both guard scenes. Do not bring over B’s 64-object prefix or its light selection. |
| CPU and elapsed time favoured different paths. Browser cadence and software adapters limit the comparison. | A single instanced grid draw is a possible future experiment only. Pair the same 1,024 centres, visibility, setup, pixels and recovery first. Integrated GPU, RTX 5080, DX12 and Windows measurements remain open. |

Eight entries were unavailable or failed. A lost two WebGPU sky cases.
Neither client completed WebGL2 recovery. Each had one transparent WebGPU
grid presentation despite a valid offscreen image. B also lost the device
twice on that grid. In M7, now on main, `e354dfeb` grouped both shifts
in [sky3d.wgsl](../crates/engine_render/src/mesh3d/sky3d.wgsl#L120) for
Chromium’s Tint compiler. The First Light checks at `82289975` exercised
the sky on both browser backends. The historical comparison counts
remain unchanged.

The [3D build plan](build-plan.md#conditional-3d-sequence) sets the
capability boundaries. The tables classify all 45 Rust files under both
`src/` directories. A file can contain useful tests even when its runtime is a cut candidate.

- **port-as-capability** means adapt selected algorithms, data and tests
  inside A when that milestone opens. Keep `engine_mesh` GPU-free. Each
  port re-hosts on A's device, passes and targets, never links or
  re-exports `renderer3d` types, runs WebGPU first with a working WebGL2
  fallback, and brings its own pixel and parity tests, as step 2 of
  [Before removing anything](#before-removing-anything) describes.
- **keep-for-reference** means retain evidence or an implementation to
  consult. No new dependency or port is approved.
- **cut-candidate** marks duplicate infrastructure for a separate review
  after 3D-1 lands: a dependency and coverage audit at the removal
  revision and Claude's review (Grok's #4999 ruling). A row grants no
  permission to remove code.

## 3D modules

The [standalone 3D crate](../crates/engine_gpu_3d/Cargo.toml) has 31 public
modules plus its root. Tables list direct sibling modules by filename stem,
including conditional code and excluding test-only imports. **GPU** marks a
direct reference to `engine_gpu`. A dash means neither kind of edge.
Third-party crates are listed separately.

### Capability candidates

| Source | Disposition | Direct dependencies | What to preserve or adapt |
|---|---|---|---|
| [`skinning.rs`](../crates/engine_gpu_3d/src/skinning.rs) | port-as-capability | `camera3d`, `geometry` | M9 · Joint hierarchy, palettes, TRS and quaternion tracks. Compare deformed positions, normals, tangents, shadows and silhouettes. |
| [`morph.rs`](../crates/engine_gpu_3d/src/morph.rs) | port-as-capability | `geometry` | M9 · Preserve target deltas and fixed-tick weight tracks. Compare rest, blend and recovered vertex buffers. |
| [`gltf_glb.rs`](../crates/engine_gpu_3d/src/gltf_glb.rs) | port-as-capability | `geometry`, `morph`, `renderer3d`, `skinning`, `textures` | M9 / item 4 · Adapt clips, material and image decoding to the production loader. Treat the encoder and fixtures as references. |
| [`terrain.rs`](../crates/engine_gpu_3d/src/terrain.rs) | port-as-capability | `geometry`, `textures` | 3D-6 · Test height, normals, chunk seams, skirts and LOD with authored and generated heightfields. |
| [`foliage3d.rs`](../crates/engine_gpu_3d/src/foliage3d.rs) | port-as-capability | `camera3d`, `terrain` | 3D-6 · Transfer scatter and wind calculations. Test placement, bounds, culling and transitions across chunks. |
| [`water3d.rs`](../crates/engine_gpu_3d/src/water3d.rs) | port-as-capability | `camera3d` | 3D-6 · Evaluate Gerstner waves and depth absorption against A’s depth and camera conventions. |
| [`culling.rs`](../crates/engine_gpu_3d/src/culling.rs) | port-as-capability | **GPU** | 3D-6 · Port frustum and hierarchical depth math only with conservative visibility, CPU fallback and equal visible sets. Replace the indirect argument type. |
| [`ibl.rs`](../crates/engine_gpu_3d/src/ibl.rs) | port-as-capability | `camera3d` | 3D-7 · Evaluate spherical harmonics, probes and prefiltering alongside baked lighting. Select the lighting model before adding passes. |
| [`particles3d.rs`](../crates/engine_gpu_3d/src/particles3d.rs) | port-as-capability | `camera3d`, **GPU** | 3D-7 · Billboards and trails need A’s vertex layouts, stable tick inputs, ordering and draw budgets. |
| [`decals.rs`](../crates/engine_gpu_3d/src/decals.rs) | port-as-capability | `camera3d`, `renderer3d` | 3D-7 · Projected boxes need A’s material and depth handling. Test edges, occlusion and overlaps. |
| [`ssao.rs`](../crates/engine_gpu_3d/src/ssao.rs) | port-as-capability | **GPU** | 3D-7 · Conditional on restrained AO fitting the art direction. Replace the feature interface and verify depth, normals, edges and the disabled path. |
| [`fog3d.rs`](../crates/engine_gpu_3d/src/fog3d.rs) | port-as-capability | `camera3d` | Later consolidation only · Compare the CPU integrals, settings and sky against M6 before sharing math. |

**Import boundary.** Keep [the production GLB reader](../crates/engine_mesh/src/gltf_loader.rs)
as the entry point. B’s `gltf_glb.rs` takes the first skin, skips channels
without a mapped joint, reduces cubic spline keys to linear interpolation
and ignores unsupported paths such as weights. Its material model imports
`AlphaMode3d`, `Material3d` and `ShadingStyle3d` from `renderer3d`.
Map materials, textures and animation clips explicitly. Exercise multiple
skins, unmapped nodes, cubic keys and morph weights. Preserve authored
semantics or return a structured diagnostic before import. Review B’s 64 MiB
input cap and 64-joint palette against A’s requirements before reuse.

**Fog boundary.** B’s `fog3d` is a CPU reference. The renderer gets
`Fog3dSettings` from `camera3d`. Check the limits, units, start distance,
near-horizontal rays, colour space and disabled behaviour against
[engine_mesh](../crates/engine_mesh/src/lib.rs) and the actual scene and
sky shaders. Require matching images including the horizon before sharing
any implementation.

### Reference modules

| Source | Disposition | Direct dependencies | What to preserve or adapt |
|---|---|---|---|
| [`lib.rs`](../crates/engine_gpu_3d/src/lib.rs) | keep-for-reference | All 31 modules | Public surface for all 31 modules and their re-exports. Account for SDK users before changing names. |
| [`camera3d.rs`](../crates/engine_gpu_3d/src/camera3d.rs) | keep-for-reference | — | Projection, camera-relative doubles, normals, light and fog settings. Retain large-coordinate and oblique checks. |
| [`cluster.rs`](../crates/engine_gpu_3d/src/cluster.rs) | keep-for-reference | `camera3d` | Froxel masks and CPU/compute comparisons. Preserve the tie-light guard when evaluating any future light work. |
| [`geometry.rs`](../crates/engine_gpu_3d/src/geometry.rs) | keep-for-reference | `camera3d`, **GPU** | Primitive generators and vertex records are useful fixtures. Vertex layouts use the standalone GPU API. |
| [`textures.rs`](../crates/engine_gpu_3d/src/textures.rs) | keep-for-reference | — | Procedural albedo, tangent normals and occlusion/roughness/metallic images for material tests. |
| [`sky3d.rs`](../crates/engine_gpu_3d/src/sky3d.rs) | keep-for-reference | `camera3d`, `ibl` | Atmosphere, cloud and irradiance references. A already owns the M6 sky. |
| [`point_shadows.rs`](../crates/engine_gpu_3d/src/point_shadows.rs) | keep-for-reference | `camera3d` | Six-face atlas layout and point-light cutout checks. |
| [`spot_shadows.rs`](../crates/engine_gpu_3d/src/spot_shadows.rs) | keep-for-reference | `camera3d` | Spot atlas projections and cutout checks. |
| [`volumetric.rs`](../crates/engine_gpu_3d/src/volumetric.rs) | keep-for-reference | `camera3d` | Directional light shafts and shadow sampling. Separate from the CPU height-fog function. |
| [`ssr.rs`](../crates/engine_gpu_3d/src/ssr.rs) | keep-for-reference | **GPU** | Half-resolution reflection prepass and trace. No reflection port scheduled. |
| [`dof_fxaa.rs`](../crates/engine_gpu_3d/src/dof_fxaa.rs) | keep-for-reference | — | Depth of field and FXAA shader inputs, resize and bypass cases. |
| [`lut3d.rs`](../crates/engine_gpu_3d/src/lut3d.rs) | keep-for-reference | — | Cube LUT parser and strip layout. Keep A’s grade path authoritative. |
| [`selection3d.rs`](../crates/engine_gpu_3d/src/selection3d.rs) | keep-for-reference | `debris3d` | Object and instance ID encoding, masks and piece keys. Preserve ID round trips. |
| [`picking.rs`](../crates/engine_gpu_3d/src/picking.rs) | keep-for-reference | `camera3d`, `debris3d`, `geometry`, `renderer3d` | Ray tests, unprojection, scene hits and debris lookup. Scene and mesh handles belong to B. |
| [`debug_lines.rs`](../crates/engine_gpu_3d/src/debug_lines.rs) | keep-for-reference | `camera3d`, `picking`, `skinning`, **GPU** | Camera-relative lines, skeletons, shapes and gizmos. Keep the coordinate tests. |
| [`debris3d.rs`](../crates/engine_gpu_3d/src/debris3d.rs) | keep-for-reference | `camera3d`, `culling`, `geometry`, `picking`, `renderer3d`, `selection3d` | Piece IDs, batching, LOD, picking and blast budgets. Has direct material, mesh and instance dependencies. |
| [`destruction_fx3d.rs`](../crates/engine_gpu_3d/src/destruction_fx3d.rs) | keep-for-reference | `debris3d`, `decals`, `particles3d` | Journal-seeded cosmetic effects. Preserve the cross-width fixture and intentional tier differences. |

### Second renderer

| Source | Disposition | Direct dependencies | What to preserve or adapt |
|---|---|---|---|
| [`renderer3d.rs`](../crates/engine_gpu_3d/src/renderer3d.rs) | cut-candidate | 23 siblings, see below, **GPU** | Standalone object tables, device resources, pipelines, passes and submission. Preserve the shader and cross-width cases below. |
| [`capture3d.rs`](../crates/engine_gpu_3d/src/capture3d.rs) | cut-candidate | `bridge25d`, `camera3d`, `debris3d`, `renderer3d`, `selection3d`, **GPU** | Target encoding, tagged readback and depth pins. Preserve native synchronous and ring-based capture semantics separately. |
| [`bridge25d.rs`](../crates/engine_gpu_3d/src/bridge25d.rs) | cut-candidate | `camera3d`, `capture3d`, `selection3d` | Separate XYH ↔ Y-up mapping and hybrid pins. Preserve units, handedness, rotations and light conversion fixtures. |

`renderer3d` directly uses every 3D sibling except `bridge25d`,
`capture3d`, `destruction_fx3d`, `fog3d`, `morph`, `picking` and `terrain`.
It owns the 3D pipelines and records render and compute passes.
`capture3d` adds target submission and readback. The other six direct GPU
users are `geometry`, `debug_lines` and `particles3d` for vertex layouts,
`culling` for indirect draw arguments, and `ssao` and `ssr` for feature
and pass declarations.

Removing only the renderer file would break imports. Split the material
types above, `MaterialTexturesHandle3d` in decals, `MeshHandle3d` and
`Scene3d` in picking, and `InstanceGpu3d`, `Material3d` and `MeshHandle3d`
in debris first. Resolve the `debris3d` dependencies on picking and
selection in both directions. The capture and bridge modules also depend
on each other through `PinSample3d` and `HybridPin2p5d`.

## Device layer

The [device crate](../crates/engine_gpu/Cargo.toml) has 12 public modules
plus its root. The same dependency notation applies. A cut candidate
includes the standalone integration only. For example, the ring allocator
and the device-backed buffer can be evaluated separately.

| Source | Disposition | Direct dependencies | What to preserve or adapt |
|---|---|---|---|
| [`lib.rs`](../crates/engine_gpu/src/lib.rs) | keep-for-reference | All modules below | Public exports of the twelve modules, including feature-gated shader validation, reload and raw access. |
| [`capabilities.rs`](../crates/engine_gpu/src/capabilities.rs) | keep-for-reference | — | Adapter negotiation, tier reports and texture table modes. Retain limit and fallback cases. |
| [`error.rs`](../crates/engine_gpu/src/error.rs) | keep-for-reference | `capabilities` | Structured device, tier and resource failures. Preserve actionable diagnostics. |
| [`handle.rs`](../crates/engine_gpu/src/handle.rs) | keep-for-reference | `error` | Typed generational handles and slot reuse. Keep stale-handle cases. |
| [`types.rs`](../crates/engine_gpu/src/types.rs) | keep-for-reference | `error`, `handle` | Descriptors, fixed-width layouts, format checks and mip generation. Preserve odd edges, normal maps and large offsets. |
| [`capture.rs`](../crates/engine_gpu/src/capture.rs) | keep-for-reference | `device`, `error`, `handle`, `types` | Preserve image, diff, annotation, ZIP, QOI and PRV1 fixtures. The readback ring still depends on the device. |
| [`profiler.rs`](../crates/engine_gpu/src/profiler.rs) | keep-for-reference | `capabilities`, `capture`, `device`, `resource_table`, `ring` | Pass timestamps, rollups and HUD inputs can inform item 4. Preserve the distinction between GPU timestamps and CPU-only data. |
| [`shader_contract.rs`](../crates/engine_gpu/src/shader_contract.rs) | keep-for-reference | `capture`, `error` | Optional Naga, shader-tier, GLSL ES and host-layout checks. Preserve failure cases and validation fixtures. |
| [`device.rs`](../crates/engine_gpu/src/device.rs) | cut-candidate | `capabilities`, `capture`, `error`, `handle`, `profiler`, `shader_contract`, `types` | Second adapter, surface, pools, command encoding, hot reload and recovery. A already owns a device. |
| [`feature.rs`](../crates/engine_gpu/src/feature.rs) | cut-candidate | `capabilities`, `error`, `pass_plan` | Standalone feature registry and plan compilation. Preserve subset and diagnostic tests before retiring it. |
| [`pass_plan.rs`](../crates/engine_gpu/src/pass_plan.rs) | cut-candidate | `capabilities`, `types` | Separate pass declarations and resource validation. Preserve rejection cases and plan fixtures. |
| [`resource_table.rs`](../crates/engine_gpu/src/resource_table.rs) | cut-candidate | `capabilities`, `device`, `error`, `handle`, `types` | Device-specific binding arrays, bounded tables and compatibility batches. Retain pixel and retirement tests. |
| [`ring.rs`](../crates/engine_gpu/src/ring.rs) | cut-candidate | `device`, `error`, `handle`, `types` | Standalone staging integration. Retain the allocator’s alignment, frame partition cycling and large-offset tests. |

The device calls back into capture and profiling. The profiler reads ring
and resource-table statistics, and shader validation uses capture’s digest
helper. Preserve or separate those inputs before detaching the device.

## Consumers and packaging

### Workspace and feature boundaries

[Cargo.toml](../Cargo.toml) includes both packages through `crates/*`
and declares both path dependencies. The default member is `crates/engine`.
The only [lockfile](../Cargo.lock) edge **into** either package is
`engine_gpu_3d → engine_gpu`. The production renderer, Studio, MCP,
game crate, players and First Light have no such dependency at this
revision. Removing the source has no demonstrated player-size benefit.
External SDK users cannot be enumerated from this repository.

| Package | Dependencies and conditional paths |
|---|---|
| `engine_gpu` | `wgpu`, `bytemuck`, `serde`, `serde_json`, `thiserror`, `log`. Native uses `pollster`, with `env_logger` and `png` for development. The browser adds `wasm-bindgen`, `wasm-bindgen-futures`, `web-sys` and `js-sys`. |
| `engine_gpu_3d` | `engine_gpu`, `glam`, `bytemuck`, `serde`, `serde_json`, `log`, `png`. No direct `wgpu`. Native development uses `env_logger`. Browser examples use `wasm-bindgen`, `wasm-bindgen-futures` and `web-sys`. |
| Both | Empty default feature sets. Browser development uses `console_error_panic_hook` and `console_log`. Both `build.rs` scripts set `cfg(engine_gpu_tests)` when `ENGINE_GPU_TESTS` is `1` or `true`. |

`engine_gpu_3d/naga-validate` forwards to `engine_gpu/naga-validate`.
In the device crate, `hot-reload` enables that validation. `raw-wgpu`
exposes the underlying device references and `profiling` requests adapter
timestamp support. The production engine’s profiling feature routes to
`engine_core` and optionally `engine_render`.

### SDK and repository consumers

| Consumer | What a later cut has to preserve |
|---|---|
| [SDK builder](../tools/distribution/bundle.py#L105) | `copy_sdk` derives member directories from locked Cargo metadata and copies tracked files under each. That includes both crates’ manifests, READMEs, build scripts, source, tests, browser scripts and examples. Removing a workspace member changes the next source SDK. Recheck dependency notices, archive contents and the extracted SDK build. |
| [SDK tests](../tools/distribution/test_bundle.py#L166) | The builder also copies selected files and trees. `docs/HANDOFF.md` is in `SDK_FILES`. This repository inventory and `bundle.py` are outside that list. Keep shipped Markdown links resolvable in the extracted SDK. Verify the guide list, local links, anchors and workspace fixtures. |
| [README](../README.md), [STATUS](../STATUS.md), [destruction notes](destruction.md) | The README links both crate guides and their example commands. STATUS names the GPU suites. The destruction guide describes the standalone debris proof. Update live guidance with any move and keep Preview 2 history accurate. |
| [Rotation documentation](../crates/engine_scene/src/rotation.rs), [2D comparison](renderer-head-to-head.md), [handoff](HANDOFF.md) | Rotation names the 3D crate in a comment. Preserve historical renderer measurements and prior release records. Check current cross-references separately. |
| [CI](../.github/workflows/ci.yml#L321-L322) and [local gate](../tools/verify_local.py) | Workspace formatting, Clippy, example builds and tests reach the crates implicitly. The Mesa CI job also names both packages explicitly with all features and a single test thread. Keep the separate production M2–M6 and 2D cross-build checks, including the [CI command assertions](../tools/m2_verify/verify_m2_gates.py#L726). The same GPU test switch is used outside the pair. |

### Benchmarks by revision

At `ed4d4471`, [render_bench](../tools/render_bench/Cargo.toml) measures
the integrated 2D renderer. The [package workflow](../.github/workflows/render-bench-package.yml#L13)
watches `crates/engine_gpu/**` as a path trigger. Its presence does not
link the crate. Preserve the generated and Meadowbrook cases, package
smoke and historical `docs/benchmarks/renderer-head-to-head/` data.

The following comparison files live at their recorded revisions. Keep a
runnable reference before any change to B.

| Revision | Evidence and dependency |
|---|---|
| `cd785fad` | `docs/lean-3d-results.md` and `tools/render_bench/Cargo.toml`. The B binary `render-bench-3d-b` uses `gate-lean`, both standalone crates and native-only `raw-wgpu` for queue timing. Cutting either crate would break that client. |
| `6581dd22` and `d6af8e05` | The paired bundle and the A report in `docs/lean-3d-a.md`. `gate-integrated` uses `engine_render/mesh3d`. Both clients share `gate-input`. Save the scene inputs, digests and tests under `tools/render_bench/src/three_d/`, plus the pack, run, browser, pixel and comparison tools and tests under `tools/render_bench/three_d/`. |

If the comparison guides are integrated later, check the SDK copy list and
their links as a unit. The B report links back to the unshipped packaging
script. A guide can work in the repository and still fail in the SDK.

## Regression coverage

Counts below are literal Rust `#[test]` declarations at the audited revision.
Features, target and GPU availability determine which run. In both crates
`tests/common/mod.rs` supplies backend parsing, with eight cases each in
`tests/expected_backend_reader.rs`. Preserve `PATINA_EXPECT_GPU_BACKEND`
precedence over `WGPU_BACKEND` and fail a run on the wrong backend.

### Device fixtures

The [device tests](../crates/engine_gpu/tests) have 78 declarations
including those eight backend cases. Another 38 are in `src/`.

| File under `crates/engine_gpu/tests/` | Cases | Behaviour to retain |
|---|---:|---|
| `gpu_proof.rs` | 4 | CPU and compute rendering, stale handles, PNG round trip, capture ring, subrectangles and channel order |
| `hardening_regressions.rs` | 58 | Invalid resources and passes, transfer bounds, mip handling, alignment and timestamp arithmetic |
| `hot_reload_proof.rs` | 1 | Invalid reload preserves the last good handle and a valid reload swaps in place |
| `indirect_hdr_msaa_profiler_proof.rs` | 3 | Indirect versus CPU culling, HDR and 4× resolve, dynamic ring and timing source |
| `render_formats_proof.rs` | 1 | Blending, format support, vertex attributes and region uploads |
| `resource_table_and_recovery_proof.rs` | 2 | Texture-table lowerings, slot retirement and recreation with stable handles |
| `stencil_proof.rs` | 1 | Mask write, reference test, load and device recovery |

### 3D fixtures

The [3D tests](../crates/engine_gpu_3d/tests) have 176 declarations.
Alongside the eight backend cases, `hardening_regressions.rs` has 127
including malformed GLB data, mesh updates, skin weights, transform and
picking bounds, debris budgets and external target validation. Another
72 declarations live in `src/`.

The 41 cases in [gpu_3d_proof.rs](../crates/engine_gpu_3d/tests/gpu_3d_proof.rs)
provide the starting fixtures for each decision. Line numbers refer to
`ed4d4471`.

| Area | Cases to preserve |
|---|---|
| M9 and importer | GLB materials and skinning (608), morph deformation and shadow recovery (2730), nonzero joint base (9412), emissive maps (9515), mirrored transforms (9782) |
| World scale | Heightfields (3282), depth culling (4021), water (4704), foliage (5826) and the large-coordinate cases |
| Appearance | Particles (2968), IBL and probes (3561, 3819), decals (4385), sky (4943), cutout shadows (10311), height fog and non-power-of-two textures (10819) |
| Interaction | Debug depth (2085), picking (2471), ID buffer (7021), debris and piece IDs (7836, 8334), cosmetic effects (9036) |
| Device and bridge | External viewport and margins (11015), 100 km unprojection (11450), capture and depth pins (11509), shared depth and stencil (11690), annotations and ZIP (12103), profiler and HUD (12288), hybrid pins and rolling PRV1 (12469) |

The 3D source embeds 42 WGSL constants. The `naga-validate` tests in
[renderer3d.rs](../crates/engine_gpu_3d/src/renderer3d.rs#L22054) name
39. Verify the remaining directional, spot and point binding-array
cutout variants on a backend that selects them. The selectors are at
lines 14086–14098 and the pixel checks in `gpu_3d_proof.rs` at lines
10478, 10566 and 10586. Retain the bounded fallback checks too.

### Browser and cross-width checks

[verify_browser.py](../crates/engine_gpu/scripts/verify_browser.py) is a
consumer of examples in **both** crates. Its companion
[test_verify_browser.py](../crates/engine_gpu/scripts/test_verify_browser.py)
checks browser errors and backend argument handling. Keep both scripts
with a runnable set of the three example entry points.

| Example | Browser obligations |
|---|---|
| [lean_proof](../crates/engine_gpu/examples/lean_proof.rs) | Assert WebGPU and forced WebGL2 selection, compute versus CPU/raster paths and image agreement. |
| [forward_plus_3d](../crates/engine_gpu_3d/examples/forward_plus_3d.rs) | Keep clustering, target encoding, stylized shading and bridge checks. Preserve the 32-bit Wasm offset case at 4,294,967,296 and the native/Wasm feature-plan and CPU cluster mask digest `b816b9fca04c2ebb`. |
| [debris_3d](../crates/engine_gpu_3d/examples/debris_3d.rs) | Keep the cosmetic digest `99b60c2f2ed12a00`, piece and draw budgets. The browser verifier allows different rendered pixels when WebGL2 sheds cosmetic work. |

## Before removing anything

1. **Wait for 3D-1 to land.** Recheck imports, re-exports, feature edges,
   SDK contents, external API usage and benchmark branches at the intended
   removal revision. Name a replacement or a reviewed retirement decision
   for each public API, example, data format and regression case.
2. **Move one capability at a time.** Use A’s device limits, resources,
   ordering and capture path. Exercise WebGPU first and a working WebGL2
   fallback in real browsers, plus native Vulkan and GL. Check pixels,
   resize, recovery, resource lifetimes, fixed-width data and cost. Keep
   simulation independent of rendering. Expose authored changes through
   the shared command bus with Studio and MCP parity.
3. **Retire dependencies from consumers inward.** Replace callers of the
   bridge, capture and renderer before removing those modules. Keep the
   standalone GPU layer while any remaining source or proof needs it.
   Preserve archived fixtures and migration paths for durable formats.
4. **Review the cut separately.** Update manifests, lockfile, workflows,
   examples, guides and benchmark packaging together. Verify workspace
   and GPU suites, browser fixtures, 2D image and Wasm identity checks,
   SDK link tests, extraction, example builds and downstream use. Record
   missing hardware coverage and obtain Claude's review before removal.
