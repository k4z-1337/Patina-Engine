# Comparing Patina’s two 3D rendering paths

[Read the software results and open comparisons](lean-3d-results.md).

**Reviewed plan, 19 December 2026.** The decision is which ideas, if any,
justify a separate port into the integrated renderer. Patina will keep one
renderer for games. This comparison comes before the authoring work in the
[3D sequence](build-plan.md#conditional-3d-sequence). There are no measurements
or approved ports or removals in this note.

## Scope and budget

The planning baseline is `492b50c21d72d88f692a2c80aa6c49118bccd9c4`.
Compare **A**, `engine_render` with `mesh3d`, against **B**, the unwired
`engine_gpu` and `engine_gpu_3d`. The coordinator owns the common inputs,
B, the evidence and recommendation. The integrated renderer owner supplies A
and reviews the comparison after the current landings. Pin one reviewed
source tree for both builds. If main advances, record the change and verify
the inputs and both adapters together before collecting data.

These limits apply to the reviewed run.

- One branch, one neutral fixture generator, two small benchmark clients and
  one offline report. Use existing public paths. No new engine APIs, renderer
  features, shader changes, game dependencies, scene formats, M7 or Studio work.
- Three timed workloads, three diagnostic checks and at most 11 device/API
  combinations below. Allow four hours for harness, tests and builds, one
  hour for software checks, 90 minutes on each of two physical machines and
  30 minutes to assemble the table. Total active budget is 8½ hours. Report
  device and reviewer waits separately.
- Stop on a harness failure or an exhausted budget. Preserve the partial table
  and report the precise blocker. A renderer refusal gets its own row.
  Keep failed attempts. Any expanded scope, remedy to a renderer or extra
  timing series goes back for a decision.

## What counts as the same scene

The [2D comparison](renderer-head-to-head.md#what-was-compared) excluded 3D
because the pipelines differ. [A’s extraction](../crates/engine_render/src/mesh3d/extract.rs)
still redirects a native request to the pixel-art scene target. B can use a
float or packed intermediate and a separate resolve. Identical window sizes
do not prove equivalent rendering. The two showcase programs and the
[earlier RTX 5080 results](../STATUS.md#windows-2d-renderer-measurements)
cannot supply either half of this comparison.

For each fixture, generate ordered vertex, index, normal, tangent, UV, texture,
material, light and model data once. Hand identical values to each client.
Include stable instance IDs, units, camera matrices and per-tick transforms
in the input digest. Record both input and effective counts. Verify winding,
projected landmarks, near/far depth, visibility, light IDs and texture bytes
before timing. Use Y up, right-handed metres, depth 0 to 1, fixed 60 Hz ticks
and no wall-clock animation. Use checked fixed-width counts, `u64` for byte
sizes, offsets, ticks and recorded nanoseconds. No addresses or host-sized
fields in evidence. Reject arithmetic overflow. Hash the canonical inputs
with SHA-256 and record any coordinate, packing or colour conversion.

For timing, match the **internal and output** pixel dimensions. Use density
1, no scaling, one sample per pixel, exposure 1 and an opaque, sRGB-encoded
`Rgba8Unorm` output. [A](../crates/engine_render/src/mesh3d/pass.rs) uses
the inner viewport and scissor of its [padded target](../crates/engine_render/src/scene_target.rs).
Keep the guard texels in memory accounting and out of the final image.
[B](../crates/engine_gpu_3d/src/renderer3d.rs) uses the full output rectangle.
Log requested and effective formats, transfer functions, precision, sample
counts, culling, clustering, texture mode and all active passes. Disable
shadows, fog, bloom, outlines, SSAO, SSR, Hi-Z, LUT, FXAA, selection, debug
drawing, overlays and other optional effects for the timed inputs. For those
three inputs alone, add a black unlit quad facing the camera, 100 × 64 m
centred 55 m along the view axis. It hides B’s sky halo. Count this extra
item on both sides. Preserve each path’s mandatory work and report it.

### Timed inputs

Start from [the M6 courtyard](../crates/engine_render/tests/gpu_3d_m6.rs),
`build_m6_golden_courtyard`. Its 21 placed meshes use ten procedural shapes.
Keep both arches, the mirrored fin, pane, lanterns, monoliths and exact source
transforms. Eye (0, 2.35, 6.20), target (0, 1.35, −3.20), +Y up, vertical
field 44°, clip 0.2–80 m. The opaque controls below are derived scenes.
Retain the full original as a separate fidelity check. Hold the camera and
geometry fixed throughout each timing run. Set alpha to one and emission to
zero, including the pane and lantern cores. Disable shadow casting on each
item and batch. The backdrop adds one item and two triangles to each input.

| Input | Pixels | Work offered identically to A and B |
|---|---|---|
| Flat courtyard | 320 × 180 | Original geometry and linear base colours. Make all surfaces opaque and unlit. No emission, maps, lamps or ambient light. B uses `TonemapMode::None` to match A’s unlit bypass. Check occlusion, fin winding and colour patches. |
| Lit courtyard | 320 × 180 | Same opaque geometry, uniform PBR metallic 0 and roughness 0.5, original base colours. PBR Neutral, black ambient, no maps. Use the fixture’s initial sun and four point lights with their original positions, radii, colours and intensities. No spot or moon. Check light reach, highlights and shading on both wings. |
| Instance grid | 1280 × 720 | One supplied group of 1,024 identical unlit boxes, full size (0.30, 0.18, 0.20) m, linear RGB (0.25, 0.5, 0.75). Row-major 32 × 32 centres at ((column − 15.5) × 0.425, (15.5 − row) × 0.225, 0). Eye (0, 0, 8) toward origin, orthographic height 9 m, clip 0.2–80 m. Use the flat settings. Require all 1,024 visible. |

[A’s material API](../crates/engine_mesh/src/material.rs) converts artist
sRGB to linear. B takes linear factors. Check the effective linear values
after conversion. For the lit input, set B’s diffuse irradiance coefficients
to zero, supply black specular environment mips and use full tone mapping.
Setting the sky to black alone leaves residual lighting. Check attenuation
against A’s four-band point lights at lamp scale 1. A different falloff
makes the lit pictures useful for diagnosis only.

For the grid, include conversion of the common instance list in preparation
costs. Use A’s normal batching and B’s `InstancedBatch3d`. Record regular
items, batch slots and instances separately. The 1280 × 720 case is an
explicitly sized A2 target. It establishes no M7 result. A mismatched
workload, dropped feature, unresolved colour conversion, different visible
set or unreviewed image disqualifies the pair from a speed verdict. Report
each side independently with the reason.

### Diagnostic checks outside the speed ranking

1. **Original courtyard.** Use the fixture’s `Rgba8UnormSrgb` output with
   no backdrop. Freeze M6 panel index 4 at 09:30, then repeat with
   only fog density changed from 0.85 to zero. Request the original materials,
   normal map, pane blending, emissive cores, sky, four points, spot, two
   512-pixel shadow cascades and bloom. List every unavailable mapping and
   effective difference, including cascade count, atlas size, filtering
   and shadow sampling. Label the reference and closest achievable captures
   separately.
2. **Capacity.** Submit exactly 64 then 65 ordinary boxes without instancing
   or a backdrop. Use the grid camera and its first 64 positions. Put box 65
   alone at the centre in red. Separately replay the
   [M5 local light test](../crates/engine_render/tests/gpu_3d_m5.rs) in source
   order at 240 × 160, including the red/blue tie. A culls eight of 48, caps
   eight more and retains 32, with red winning the tie.
   B has 64 object slots shared with batches and 32 combined local lights.
   Compare requested, accepted, culled, capped and visible counts. Verify the
   last box and both lights with pixel probes. Label inferred IDs separately
   where counters only report totals. Distinguish a refusal from silent loss.
   Never prefilter the ordinary input to force a tie.
3. **Motion and recovery.** Move the flat courtyard camera and target together in X
   through 0, +0.25, 0, −0.25, 0 m at ticks 0, 75, 150, 225, 300 with linear
   interpolation. Check a 320 × 180 → 640 × 360 → 320 × 180 round trip and
   the restored frame after a supported simulated device loss. Record a reload
   or missing recovery path explicitly. Keep all captures outside timed loops.

## Devices and execution

| Machine | Separate runs | Evidence allowed |
|---|---|---|
| Physical integrated GPU | Native Vulkan, Chromium WebGPU, Chromium WebGL2 | Named integrated adapter, driver, OS, browser build and actual backend on each run |
| Physical GeForce RTX 5080 class on Windows | Native DX12, native Vulkan, Chromium WebGPU, Chromium WebGL2 | Same physical GPU per pair, recorded independently for each API |
| Homebase software controls | Mesa lavapipe Vulkan, llvmpipe GL, Chromium WebGPU, Chromium WebGL2 | Confirm software adapters in the real browser. Correctness, counters and diagnostic costs only. No physical performance inference |

Use the same release profile, toolchain, lockfile, features needed by the
scene, OS, driver and machine per pair. Record commit, tree, commands, binary
and asset hashes, CPU, RAM, GPU name, vendor/device IDs where exposed,
power mode, thermal state where available, other load, clock resolution,
canvas pixel size, visibility, presentation and vsync. Check adapter identity
at startup and in each report. Reject wrong, hidden or software devices for
a hardware claim. WebGPU comes first. Separately require an actual WebGL2
context and backend, with fallback explicitly selected. Emulated limits
on WebGPU do not cover GL. A hidden tab or an unexpected fallback invalidates
that run. Keep a missing device or backend row open with the exact reason.

Use separate processes or fresh browser pages with one renderer each.
A uses [`render_to_external`](../crates/engine_render/src/renderer.rs).
B uses a persistent [capture target](../crates/engine_gpu_3d/src/capture3d.rs),
`encode_to_target` and a checked submission. Allocate and upload static
assets once. Measure preparation from the shared input, encode and submit,
and total frame cost separately. Include each mandatory pass through the
same final output. Do not time PNG encoding, blocking image readback,
example telemetry or a blank encoder. Verify actual canvas presentation
separately from offscreen rendering. For B use a tagged
[`CaptureRing`](../crates/engine_gpu/src/capture.rs) with asynchronous polling
in the browser. Require a newly decoded image for the requested tick.

B’s [`try_submit`](../crates/engine_gpu/src/device.rs) reports enqueue
success. It provides no completion fence. The existing `raw-wgpu` option is
reserved for viewport interop. The review allowed the queue and device
only in the native benchmark for completion waits and timing brackets.
Leave unsupported timings open. A readback with an extra
copy cannot substitute for a fence.

Follow the [2D protocol](renderer-head-to-head.md#run-it-on-a-real-gpu-hub-2979).

- Per eligible physical pair, alternate AB, BA, AB, BA, AB. Each run has 60
  warm-up frames, 300 serialized frames and 300 continuous intervals with two
  in flight. Measure waits in the interval and the final drain separately.
  Keep startup and first frame. For browsers report animation callback cadence
  separately. If completion fences or the queue depth cannot be verified,
  mark that metric unavailable and keep CPU-only observations separate.
- Disable timestamp requests for ordinary runs. Where supported on hardware,
  enable them for three separate timestamp series of 60 warm-up and 300
  continuous frames using the same workload. Exclude these
  series from the five ordinary runs. Software controls use three interleaved
  runs of 30 warm-up and 120 measured frames. Run sequentially, retain every
  attempt and record host pressure. Keep APIs separate.
- Report nearest-rank p50, p95 and p99 per run, median and range across runs,
  and the **largest raw interval** with run and frame ID. Count intervals
  above 1/60 s using integer nanoseconds greater than 16,666,666. Show the
  reference rounded to 16.67 ms. Keep cold outliers separate. The 60 Hz
  target refers to the continuous loop. A CPU return or an offscreen interval
  cannot prove display cadence.

## Evidence and verdict

For every run retain per-frame samples and logs, effective settings, startup and
allocation counts/bytes per frame. Record CPU preparation, pass recording,
submission, wait-to-idle and pipeline intervals. Record GPU pass times and
whole-frame spans with their exact boundaries, source, units, submitted and
completed sample IDs, drops and coverage. Check query negotiation and async
drain. B’s async timer may return CPU-only data. A’s main encoder may omit
other submissions. Flag zero, missing and partial samples. Treat spans that
can include idle waits as upper bounds on GPU work. CPU-only timing, time
to idle and sums of pass queries cannot fill a missing GPU frame span.

Reconcile shadow, sky, opaque, transparent, post and composite draws, indirect
commands, dispatches, triangles and overdraw where available. Keep actual
draws distinct from visible instances. B’s `total_draw_calls` may include
instanced work already counted by a forward pass. A’s shadow draws are separate.
Validate against command evidence or mark totals as estimates. Take memory
snapshots before initialization, after upload, at steady state, peak and
teardown. Separate resident GPU bytes when measurable, allocator reports,
live buffer and texture estimates, retained CPU copies, process RSS and Wasm
linear memory. Report native and Wasm artifact sizes. Mark absent counters
with the reason, never zero.

Keep lossless paired RGBA images, hashes, absolute diff, changed pixel count,
maximum channel delta and a contact sheet. Check dimensions and hashes on
every repeat, including the timestamp runs.
Review both at 1:1 and enlarged, including the five motion anchors and a
movement strip. Record reviewer, tick, coordinates and severity for each
defect. Inspect silhouettes, coverage, depth, winding, transparency, texture
orientation, shadows, highlight clipping, light dropouts, seams, fog and
shimmer. Require every difference explained and judged. A faster wrong
picture loses. Missing visual review keeps the row open.

Before collecting evidence, test fixture equality and malformed inputs,
adapter mismatch, missing frames and queries, refusals, timing aggregation
and image diffs. Check both clients with formatting, Clippy with warnings
denied, tests and native/browser smoke. Preserve existing correctness suites.
Report CI coverage separately. For the two physical machines, supply matched
clients and launch instructions with hashes. Keep results local. Collect the
manifest, checksums, raw data and image links for independent review.

Publish one row per scene, machine, API and mode, including blocked rows.
Show both values and the spread for every available metric.

| Scene and device | A / B work and image verdict | Worst frame and p95 | CPU and GPU passes | Draws and residency | Evidence, limits and decision |
|---|---|---|---|---|---|
| [Software controls](lean-3d-results.md) | B only | Serialized or callback | Separate pass probes | Handle estimates | Physical pairs pending |

Recommend a specific port only for a repeatable benefit on equivalent work
without lost capabilities, worse pictures or hidden costs. Identify the
mechanism, backend, fallback, maintenance cost and regression tests. Keep
mixed or overlapping results inconclusive. List duplicate code as a cut
candidate only with a dependency and coverage audit. Preserve shared device
and capture functions and a regression harness. Return the table and
recommendations for review. Any required port and fallback must be proven,
integrated and green in CI before removal. Any port, deletion or product
integration needs a separate decision.
