# 3D renderer comparison · 19 December 2026

**Keep the integrated renderer. Defer ports and removals.** There is no
measured head-to-head winner. The standalone path loses an ordinary object
and both tie lights in the capacity fixtures. Its smooth local lighting
also does different work. The results below are software diagnostics.

| Client | Evidence | Decision |
|---|---|---|
| A · `engine_render` with `mesh3d` | Pending the integrated renderer owner's client and review. Existing M5 and M6 tests describe expectations, with no fresh A timings or images here. | Keep the existing product path. |
| B · `engine_gpu` + `engine_gpu_3d` | Four software APIs on one Linux host. Native and browser clients built together. | No port demonstrated. Keep standalone for review. |
| Physical integrated GPU | Pending Matthew for native Vulkan and Chromium WebGPU and WebGL2. | All three scenes, ordinary and timestamp series open. |
| Physical Windows RTX 5080 class | Pending Matthew for native DX12 and Vulkan, Chromium WebGPU and WebGL2. | All three scenes, ordinary and timestamp series open. |

Follow the [protocol](lean-3d-gate.md). B's source is
`37fe5d84ec6fa7f11bb4724a46e62719c8a1f1cd`, tree
`e1915a3548e92b49772d2ca52c30de429b921429`. Its production code is unchanged
from the planning baseline `492b50c2`. The field kinds landing through
`89efa614` changed none of the renderer crates, mesh, core, benchmark,
root manifest or lockfile. Rebuild both clients together before pairing.
Keep all missing cells open. Raw files and local bundles stay outside Git.

## Measured population

Ubuntu 26.04.1, kernel 7.0.0-44, Ryzen 7 9700X, 16 logical CPUs,
67,006,672,896 bytes RAM. Native Vulkan uses lavapipe and GL uses llvmpipe.
Both report CPU, Mesa 26.2.4, LLVM 22.1.2. Real Chromium 159.0.8154.6 under
Xvfb uses SwiftShader on both APIs. WebGPU reports a fallback Google
SwiftShader adapter in Chromium even when wgpu hides its name. WebGL2
reports ANGLE SwiftShader with WebGPU disabled. Check the per-run capability
record and browser log together. Pressure was sampled before and after
each attempt. Power and thermals were unmeasured.

Native B uses the existing `engine_gpu/raw-wgpu` device and queue only to
wait for completion and bracket timestamps. This is an exception for the
benchmark alone. No production code uses it for this comparison. Serialized
native costs include CPU work and the wait to idle. Browser CPU returns and
animation callbacks have no completion fence. No software row measures
continuous two-in-flight performance or establishes a hardware frame rate.

The collection lasted 446 seconds including a session interruption.
One-minute load before each attempt ranged from 1.58 to 11.84.
All 96 scheduled entries have receipts. **93 offscreen captures** consist of
47 scene diagnostics, 12 single-frame pass probes and 34 controls with
4,080 measured frames. The remaining three entries are refusals. The first
collector process ended with signal 15 in entry 71 before producing output.
Its empty log and an interruption record are preserved separately. The
remaining entries used the same schedule and binaries. There were no extra
completed repetitions. No timing verdict depends on excluding an attempt.

## Software costs for B

Each control requests 30 warm-up and 120 recorded frames, repeated three
times in separate processes or pages. Times are milliseconds. CPU includes
preparation, encoder recording and submission. **Elapsed** means time
through queue idle on native APIs and the interval between animation
callbacks on browser APIs. Those populations cannot be compared. Each
p95 cell gives the median of per-run nearest ranks and the range in
brackets. Worst gives the raw maximum with one-based run and zero-based
frame. The last column counts elapsed samples strictly above 16,666,666 ns.

| API | Scene | Traces | CPU p95 | CPU worst | Elapsed p95 | Elapsed worst | Over 16.67 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| vulkan | flat | 3/3 | 0.100 [0.098–0.101] | 0.184 (1/82) | 2.734 [2.649–2.970] | 4.558 (1/81) | 0/360 |
| vulkan | lit | 3/3 | 0.100 [0.095–0.102] | 0.116 (1/47) | 2.854 [2.823–2.987] | 3.790 (3/86) | 0/360 |
| vulkan | grid | 3/3 | 0.278 [0.276–0.278] | 0.485 (2/69) | 22.633 [22.385–22.816] | 23.724 (1/113) | 360/360 |
| gl | flat | 3/3 | 2.473 [2.393–2.597] | 4.304 (1/24) | 2.671 [2.583–2.840] | 4.501 (1/24) | 0/360 |
| gl | lit | 3/3 | 2.691 [2.671–2.767] | 4.514 (1/61) | 2.963 [2.920–2.988] | 4.696 (1/61) | 0/360 |
| gl | grid | 3/3 | 21.805 [21.524–22.178] | 24.052 (1/37) | 24.362 [23.909–24.627] | 26.700 (1/37) | 360/360 |
| webgpu | flat | 3/3 | 1.185 [0.685–1.385] | 3.620 (2/3) | 18.055 [17.980–18.580] | 30.515 (2/98) | 183/360 |
| webgpu | lit | 3/3 | 0.975 [0.665–1.100] | 3.655 (2/12) | 18.170 [17.715–18.250] | 19.890 (3/45) | 168/360 |
| webgpu | grid | 1/3 | 0.860 [0.860–0.860] | 2.350 (2/15) | 17.740 [17.740–17.740] | 21.755 (2/21) | 47/120 |
| webgl2 | flat | 3/3 | 1.195 [1.135–1.880] | 4.130 (1/22) | 17.645 [17.535–17.915] | 19.420 (2/116) | 191/360 |
| webgl2 | lit | 3/3 | 1.740 [1.340–1.780] | 4.830 (1/22) | 18.120 [17.740–18.235] | 21.290 (2/107) | 187/360 |
| webgl2 | grid | 3/3 | 1.950 [1.785–2.710] | 6.365 (3/91) | 17.850 [17.515–17.875] | 19.535 (1/88) | 202/360 |

**WebGPU grid failed presentation in all three controls.** Runs 1 and 3
reported device loss with “A valid external Instance reference no longer
exists.” Run 2 returned its CPU trace and the correct offscreen grid.
Its canvas screenshot was transparent at all 921,600 pixels. The trace
above has no presentation or throughput validity. Short smoke and
pass-probe presentations succeeded. The failure's origin is unresolved.
The WebGL2 grid produced all three offscreen images and visible canvases.
Its callback timing also says nothing about queued work.

### CPU stages and Rust allocation requests

Medians of per-run p95 values. The three stage costs in milliseconds are
independent percentiles. Allocation columns count calls and requested bytes
within the measured CPU section. They exclude the driver, JavaScript and
the wait. Chromium's observed clock step was 5 µs. Retain the 219 WebGPU
and 200 WebGL2 zero preparation samples as below clock resolution.

| API | Scene | Prepare | Encode | Submit | Calls | Bytes |
|---|---|---:|---:|---:|---:|---:|
| vulkan | flat | 0.0006 | 0.0524 | 0.0484 | 223 | 45385 |
| vulkan | lit | 0.0006 | 0.0513 | 0.0547 | 223 | 45385 |
| vulkan | grid | 0.0062 | 0.1740 | 0.1079 | 222 | 234290 |
| gl | flat | 0.0006 | 0.0755 | 2.4150 | 177 | 125663 |
| gl | lit | 0.0007 | 0.0794 | 2.6321 | 178 | 125727 |
| gl | grid | 0.0069 | 0.2186 | 21.6168 | 178 | 281098 |
| webgpu | flat | 0.0100 | 0.4300 | 0.7400 | 43 | 3934 |
| webgpu | lit | 0.0100 | 0.5850 | 0.3900 | 43 | 3934 |
| webgpu | grid | 0.0250 | 0.5050 | 0.2800 | 46 | 206849 |
| webgl2 | flat | 0.0100 | 0.1850 | 1.0300 | 190 | 215251 |
| webgl2 | lit | 0.0100 | 0.1750 | 1.4900 | 191 | 215315 |
| webgl2 | grid | 0.0250 | 0.4650 | 1.3700 | 191 | 403526 |

### Single-frame pass probes

Each entry below is one separate diagnostic timestamp sample in ms on a
**software rasterizer**. The cost to draw the same number of pixels can
differ sharply from the time to submit commands. Vulkan and WebGPU each
returned all five labelled pass queries per scene. The Vulkan span comes
from separate marker submissions and can contain queue idle time.
WebGPU has no verified frame span. GL and WebGL2 returned three CPU-only
pass labels per scene, with no GPU durations. All 12 frame tags were
accounted for without drops. No control requested timestamps.

| API | Input | Cluster | Frustum | Forward HDR | LDR | External | Span |
|---|---|---:|---:|---:|---:|---:|---:|
| vulkan | flat | 0.0375 | 0.0158 | 2.2075 | 0.1237 | 0.1298 | 2.8989 |
| vulkan | lit | 0.0409 | 0.0237 | 2.2975 | 0.1645 | 0.2422 | 3.3821 |
| vulkan | grid | 0.0411 | 0.0183 | 18.8329 | 1.1445 | 1.0136 | 22.2896 |
| webgpu | flat | 0.0516 | 0.0208 | 20.8248 | 1.7574 | 1.8964 | — |
| webgpu | lit | 0.0808 | 0.0226 | 22.2048 | 2.8545 | 1.6606 | — |
| webgpu | grid | 0.0538 | 0.0207 | 241.7385 | 30.4458 | 29.6190 | — |

### Draws and memory

The opaque courtyards offer 22 regular items and 3,114 triangles including
the backdrop. The grid offers one regular backdrop, one batch with 1,024
instances and 12,290 triangles. All paths used one sample and a float HDR
target. The following are **estimates** from B's counters. Count the sky
and both tone passes once. The batch is already in the forward count.
No rasterized triangle count, overdraw or physical residency counter was
available. Byte counts describe live handles after the control, with a
separate retained CPU column. The same measurements hold on each API in
a group. The lone WebGPU grid trace retains the presentation caveat.

| APIs | Work | Forward + full-screen | Indirect / dispatch | Buffer bytes | Texture bytes | Retained CPU bytes |
|---|---|---:|---:|---:|---:|---:|
| Vulkan, WebGPU | Flat or lit | 22 + 3 | 22 / 2 | 2,496,660 | 5,417,572 | 191,992 |
| GL, WebGL2 | Flat or lit | 22 + 3 | 0 / 0 | 2,453,536 | 5,421,668 | 165,252 |
| Vulkan, WebGPU | Grid | 2 + 3 | 1 / 2 | 2,429,180 | 22,697,572 | 124,512 |
| GL, WebGL2 | Grid | 2 + 3 | 0 / 0 | 2,386,056 | 22,701,668 | 97,772 |

Vulkan used native binding arrays, WebGPU bounded tables, and both GL
paths the compatibility batches. Initialization took 244.5–249.0 ms
on Vulkan, 49.7–53.8 ms on GL, 51.3–56.0 ms on WebGPU and 154.4–268.8 ms
on WebGL2. The first proof including readback and first warm frame are
reported separately. Across controls the highest process peak RSS was
213,970,944 bytes on Vulkan and 171,933,696 on GL. The largest Wasm
linear memory before evidence export was 14,745,600 bytes on WebGPU and
38,731,776 on WebGL2. All 93 offscreen client teardowns returned to the
original handle counts and zero live texture and buffer bytes. This says
nothing about release of opaque driver allocations or the lost devices.

## What the pictures show

Reviewer Codex inspected the B captures at native size and enlarged,
including the five motion anchors. Coordinates below start at the upper
left. All statements concern software output. A paired visual review is
still open. The harness verifies raw hashes, decodes PNGs, probes geometric
centres and compares separately presented canvas RGB.

| Check | Observed result | Limit or severity |
|---|---|---|
| Flat courtyard | Both arch holes, mirrored fins, spheres and lamp cores remain visible. The opaque orange pane sits between the arches. Coverage is stable on return to centre. | The pane and lights here are opaque controls. |
| Lit courtyard | Lamp pools reach both wings. The arches are dark against black and the two spheres retain distinct highlights. | Ineligible for ranking. B applies smooth attenuation, Lambert diffuse and a different Smith term. A uses four distance bands. |
| 1,024 boxes | All 1,024 centres matched the blue swatch within two levels, with black gaps. Probe the first centre at (113, 81) and the last at (1167, 639). | A matching centre is evidence of colour coverage, not a GPU visibility counter. |
| 64 then 65 ordinary boxes | All first 64 centres remain. **No red centre at (640, 360)** with 65 submitted. Byte-identical images for 64 and 65 on all four APIs. | High. B accepts the submission and leaves one object out. [The packing code](../crates/engine_gpu_3d/src/renderer3d.rs) and recorded counts support the prefix explanation. |
| 48 local lights | Each API packs 32, draws the plane and produces black at (86, 70) and (153, 70). | High. The [M5 expectation](../crates/engine_render/tests/gpu_3d_m5.rs) culls eight, caps eight and keeps red. B packs a prefix including eight behind the camera. Source IDs are inferred, with no per-light readback. |
| 09:30 courtyard, fog and clear | Both glowing cores, arch shadows, shelf faces and transparent pane are visible. Fog reduces foreground contrast. The upper sky stays unchanged. | Closest B rendering only. Four 512-pixel cascades in a 1024² atlas and four linear comparisons differ from A's two cascades and 3×3 PCF. B also differs in sky fog, grazing-angle glass opacity, reference lighting, normal mips, environment and bloom. |
| Motion | Both horizontal offsets move silhouettes in the expected direction. Ticks 0, 150 and 300 match byte for byte within each API. | The five anchors do not establish absence of shimmer between them. |
| Resize | 320×180 → 640×360 → 320×180 returns the original pixels and counters on all four APIs. | The intermediate readback is nonblack. |
| Simulated loss | Vulkan, GL and WebGPU restored identical pixels and counts at epoch 1. WebGL2 returned no suitable GL adapter on recreation. | High on the fallback. [Initial canvas creation](../crates/engine_gpu/src/device.rs#L753) supplies a compatible surface. [Recreation](../crates/engine_gpu/src/device.rs#L925) requests an adapter without one. No renderer workaround or browser reload. This is an offscreen recovery check. |

### Differences within B

Inputs matched across every available API at each tick. Offscreen bytes
were stable across repeats on each API. Of 45 separate canvas images,
43 matched the raw RGB exactly. WebGL2 fog differed by one level at one
pixel. The other difference was the transparent WebGPU grid above.
All 93 offscreen PNGs decoded to the exact submitted RGBA files.

The numbers below are changed pixel counts and maximum absolute channel
deltas. These are same-client diagnostics. The grid, two object tests and
light test matched across all four APIs, including their shared failures.

| Scene | Vulkan vs GL | WebGPU vs WebGL2 | Vulkan vs WebGPU | Largest native to browser difference |
|---|---:|---:|---:|---|
| Flat | 0 / 0 | 0 / 0 | 19 / 204 | (82, 81) at the left column edge |
| Lit | 6 / 1 | 3 / 1 | 1,666 / 138 | (125, 112) near the left ring |
| Fog | 7 / 1 | 11 / 1 | 13,128 / 159 | (194, 112) near the right ring |
| Clear | 4 / 1 | 18 / 1 | 14,946 / 218 | (190, 104) on the right ring |

Small rounding differences dominate the full courtyard. Of the 14,946
changed pixels in the clear pair, 237 exceeded two levels. Larger isolated
edge discrepancies remain unexplained. They block a claim of pixel parity.
The full courtyard uses 20 opaque, one transparent and 40 shadow draws
plus six full-screen draws. Neither this diagnostic nor a 1280×720
offscreen target establishes native-resolution product support.

## Reproduction and checks

See the [client interface](../tools/render_bench/three_d/README.md) and
[local run instructions](../tools/render_bench/three_d/RUN.md). The local
archive includes the complete 198-row matrix, attempts, raw samples,
images, motion strips, checksums and differences. The matrix includes
all 42 unmeasured physical timing rows and separates blocked and diagnostic
rows. The report generator leaves the paired review open. This document
records the review of B alone.

Rust 1.100.1 release executables measure 7,585,096 bytes on Linux x64
and 8,102,400 bytes on Windows x64 GNU. The latter was cross-linked and
its imports checked, with execution pending Windows. The Wasm release
after wasm-bindgen 0.2.130 measures 4,886,063 bytes plus 132,004 bytes of
JavaScript. The two local packages contain identical browser payloads.
They include B alone. Their runner supports a future matched A and B
package and checks the revision, adapter, backend, images and schedule.

Local checks passed for formatting, native and browser Clippy with warnings
denied, 14 Rust tests, the opt-in native GPU test on Mesa Vulkan and GL,
21 offline tests, 12 pinned smoke cases, and both ZIP readbacks. The
original pilot detected an image digest convention mismatch. The clients
now record raw-file SHA-256 separately from the engine's dimension-prefixed
digest. The offline reader also checks transparent RGBA screenshots. The
branch has no hosted validation claim. No workflow changed.

## Port and cut recommendation

1. **Keep A as the only production renderer.** A's existing
   [extraction](../crates/engine_render/src/mesh3d/extract.rs) and
   [scene target](../crates/engine_render/src/scene_target.rs) handle ECS
   scenes and the guarded viewport. Studio and the
   [engine](../crates/engine/Cargo.toml) use the integrated path.
   The authored players here do not establish an exported 3D game result.
2. **No performance port yet.** B's single instanced grid submission is
   worth a paired test. Compare with A's normal batching on the same
   1,024 centres, with identical preparation, targets, visibility and
   colour. Require the CPU fallback on GL, successful recovery and matching
   pixels on both browser APIs. Check real devices before accepting the
   extra pipeline and buffer maintenance. Do not import a 64-slot prefix
   limit or a different light-selection policy to obtain a faster number.
3. **No safe crate deletion shown.** B is outside the player dependency
   path, so deleting its source would save no demonstrated player bytes.
   The SDK package built by `tools/distribution/bundle.py` includes the standalone
   source. Preserve the shared device, capture ring and timing interfaces.
   The [standalone tests](../crates/engine_gpu_3d/tests/gpu_3d_proof.rs)
   cover skinned GLB animation, morph recovery, picking, depth, oblique
   targets, large coordinates and rolling captures. A's
   [static loader](../crates/engine_mesh/src/gltf_loader.rs) cannot by
   itself replace those APIs. A possible later consolidation is the
   [standalone height-fog math](../crates/engine_gpu_3d/src/fog3d.rs)
   and [mesh counterpart](../crates/engine_mesh/src/lib.rs). First prove
   identical limits, units and images, including the sky, then account
   for SDK compatibility. Keep both Mesa suites, browser examples and
   regression fixtures until replacements and fallbacks pass CI.

Any port, removal or product integration needs a separate decision.
No renderer or shader changed in this comparison.
