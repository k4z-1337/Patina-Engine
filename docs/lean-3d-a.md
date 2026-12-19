# 3D renderer comparison: client A · 19 December 2026

This page pairs client A, `engine_render` with `mesh3d` as a game drives it,
with client B from the [software results](lean-3d-results.md). Both clients
follow the [plan](lean-3d-gate.md) and the
[client contract](../tools/render_bench/three_d/README.md). They read the
same `common.rs` request and `input.rs` fixture and agree on every input
SHA-256. A changes no renderer code. It builds an ECS world from the
fixture and runs the RenderPlugin extract systems on every frame. Then
`Renderer::render_to_external` draws into an offscreen RGBA8 target.

| Question | Answer on this software host |
|---|---|
| Are A's pictures right where the plan can rank them? | Yes. Flat and grid are byte-identical to B on all four APIs. |
| Did A pass the guard scenes that B failed? | Yes, on all four APIs. Box 65 is red at the centre. The red tie light is lit where M5 expects it. |
| Is A faster? | Inconclusive. Native elapsed time favours A. Grid CPU time favours B on Vulkan and WebGL2. Browser cadence is vsync-bound. These are Mesa and SwiftShader results, not hardware results. |
| What failed in A? | Chromium WebGPU rejects the sky dome shader, so fog and clear are unavailable there. WebGL2 simulated recovery is unavailable. One WebGPU grid run had a transparent canvas. |

## Measured population

- **Host:** Homebase, Ryzen 7 9700X with 16 threads, Ubuntu 26.04.1.
- **Native:** Mesa lavapipe (Vulkan) and llvmpipe (GL), LLVM 22.1.2.
- **Browser:** Chromium 159 SwiftShader under Xvfb, WebGPU and WebGL2.
- **Bundle:** A and B built together from `6581dd22` by `pack.py`, after the build inputs were checked against that revision. Bundle zip SHA-256 `8e2919ade1b38929f9ae5113e49c9e0ea730c7ccc99836e6752d00f68b27a011`.
- **Run:** `run.py software`, 04:32–04:43 UTC, in a CPU window reserved with Codex. A and B alternate entry by entry, and `compare.py` summarises the runs.
- **Result:** 184 of 192 scheduled entries captured. No physical GPU, DX12 or Windows rows.

| Entry | Status | Cause |
|---|---|---|
| A WebGPU fog, A WebGPU clear | Unavailable | Defect A1 below |
| A WebGL2 recovery | Unavailable | `device.destroy()` on WebGL2 produced no observable loss in 300 animation frames |
| B WebGL2 recovery | Unavailable | No adapter could be reacquired, as in B's own run |
| A WebGPU grid control run 2 | Presentation failed | 921,600 non-opaque canvas pixels. The offscreen image still matched. |
| B WebGPU grid control run 1 | Presentation failed | Same transparent-canvas symptom |
| B WebGPU grid control runs 2 and 3 | Unavailable | Device lost: "A valid external Instance reference no longer exists" |

## Software costs, A beside B

Times are in ms, each the median [minimum–maximum] of per-run p95s. Native
elapsed covers a serialized frame waited to completion. Browser elapsed is
the animation-callback interval, which measures cadence, not completion.
Over 16.67 ms counts elapsed samples. Use only flat and grid to rank. The
plan rules lit out because the light falloff models differ, so its row is
for diagnosis only.

| API | Scene | Side | Runs | CPU p95 | Elapsed p95 | Elapsed worst | Over 16.67 ms |
|---|---|---|---:|---:|---:|---:|---:|
| vulkan | flat | A | 3/3 | 0.073 [0.070–0.090] | 0.723 [0.647–7.142] | 7.491 | 0/360 |
| vulkan | flat | B | 3/3 | 0.111 [0.101–0.225] | 2.960 [2.876–11.289] | 13.631 | 0/360 |
| vulkan | grid | A | 3/3 | 0.506 [0.423–2.030] | 4.001 [3.467–20.831] | 29.456 | 29/360 |
| vulkan | grid | B | 3/3 | 0.320 [0.293–0.435] | 25.271 [23.671–73.747] | 84.892 | 360/360 |
| vulkan | lit | A | 3/3 | 0.070 [0.069–0.073] | 0.966 [0.879–1.001] | 1.922 | 0/360 |
| vulkan | lit | B | 3/3 | 0.099 [0.097–0.114] | 2.990 [2.956–3.157] | 3.659 | 0/360 |
| gl | flat | A | 3/3 | 0.710 [0.694–6.461] | 0.848 [0.763–6.989] | 7.441 | 0/360 |
| gl | flat | B | 3/3 | 2.675 [2.449–2.996] | 3.030 [2.620–3.474] | 5.134 | 0/360 |
| gl | grid | A | 3/3 | 3.882 [3.300–11.936] | 4.539 [4.005–13.649] | 14.312 | 0/360 |
| gl | grid | B | 3/3 | 31.275 [22.927–56.122] | 35.146 [25.562–66.110] | 77.798 | 360/360 |
| gl | lit | A | 3/3 | 0.874 [0.830–0.894] | 0.965 [0.906–1.012] | 1.447 | 0/360 |
| gl | lit | B | 3/3 | 2.700 [2.685–2.953] | 2.931 [2.909–3.237] | 4.671 | 0/360 |
| webgpu | flat | A | 3/3 | 0.255 [0.250–1.435] | 17.445 [17.420–17.660] | 21.385 | 101/360 |
| webgpu | flat | B | 3/3 | 1.335 [0.960–3.520] | 18.780 [17.835–19.470] | 21.635 | 180/360 |
| webgpu | grid | A | 3/3 | 3.445 [2.855–5.465] | 17.665 [17.550–17.870] | 20.165 | 183/360 |
| webgpu | grid | B | 1/3 | 2.920 | 18.540 | 29.455 | 66/120 |
| webgpu | lit | A | 3/3 | 0.495 [0.260–2.970] | 17.385 [17.380–19.090] | 20.420 | 140/360 |
| webgpu | lit | B | 3/3 | 1.955 [1.330–2.830] | 17.920 [17.670–19.845] | 23.920 | 188/360 |
| webgl2 | flat | A | 3/3 | 0.425 [0.415–0.470] | 17.515 [17.475–17.525] | 17.625 | 83/360 |
| webgl2 | flat | B | 3/3 | 1.580 [1.360–1.910] | 17.925 [17.905–18.335] | 21.295 | 206/360 |
| webgl2 | grid | A | 3/3 | 5.995 [2.820–6.110] | 17.990 [17.475–18.530] | 27.005 | 188/360 |
| webgl2 | grid | B | 3/3 | 1.890 [1.715–4.245] | 18.410 [17.530–19.605] | 25.890 | 190/360 |
| webgl2 | lit | A | 3/3 | 1.885 [0.425–4.870] | 17.520 [17.425–18.660] | 22.745 | 163/360 |
| webgl2 | lit | B | 3/3 | 2.085 [1.990–4.610] | 18.040 [17.910–18.935] | 25.945 | 197/360 |

A's WebGPU grid row counts its run 2 although that canvas failed to
present. Its offscreen image matched the other runs.

### CPU stages and Rust allocations

`render_to_external` records and submits in one call. A therefore reports
`prep_ns`, which covers the ECS extract systems, and `render_ns`. Its
encode and submit columns are unavailable, never zero. The columns give
the median p95 in ms and the median per-frame allocation calls and bytes.

| API | Scene | A prepare | B prepare + encode + submit | A calls / bytes | B calls / bytes |
|---|---|---:|---:|---:|---:|
| vulkan | flat | 0.011 | 0.001 + 0.058 + 0.060 | 129 / 29,351 | 223 / 45,385 |
| vulkan | grid | 0.221 | 0.007 + 0.201 + 0.120 | 1,128 / 203,679 | 222 / 234,290 |
| gl | flat | 0.010 | 0.001 + 0.085 + 2.584 | 139 / 108,481 | 177 / 125,663 |
| gl | grid | 0.206 | 0.009 + 0.277 + 31.019 | 1,137 / 247,993 | 178 / 281,098 |
| webgpu | flat | 0.050 | 0.010 + 0.555 + 0.500 | 35 / 9,455 | 43 / 3,934 |
| webgpu | grid | 0.560 | 0.025 + 1.505 + 1.515 | 1,038 / 189,639 | 46 / 206,849 |
| webgl2 | flat | 0.045 | 0.010 + 0.180 + 1.165 | 145 / 169,467 | 190 / 215,251 |
| webgl2 | grid | 0.940 | 0.020 + 0.825 + 1.560 | 1,144 / 384,643 | 191 / 403,526 |

A makes roughly one allocation call per grid box per frame, about 1,100
calls against B's 46–222. The bytes are similar. The cost sits in A's
per-frame extraction of 1,025 ECS meshes, which is the integrated path as
games run it.

### Startup and first frames

Ranges cover the three control runs, in ms. A's startup includes one priming
frame, because `engine_render` uploads lazily on the first render.

| API | Scene | A startup | B startup | A proof incl. readback | B proof incl. readback |
|---|---|---:|---:|---:|---:|
| vulkan | flat | 195–267 | 255–346 | 0.9–2.9 | 18.4–29.4 |
| vulkan | grid | 194–319 | 249–376 | 4.8–17.9 | 47.4–71.3 |
| gl | flat | 26–39 | 54–71 | 0.9–1.3 | 11.2–16.4 |
| gl | grid | 31–57 | 54–58 | 5.2–13.9 | 32.0–64.6 |
| webgpu | flat | 15–20 | 56–59 | 678–754 | 1,827–2,900 |
| webgpu | grid | 17–33 | 53 | 842–1,151 | 1,964 |
| webgl2 | flat | 169–207 | 249–286 | 230–254 | 504–547 |
| webgl2 | grid | 200–230 | 255–420 | 407–512 | 621–819 |

### GPU time

A has none. `engine_render` requests timestamp queries and runs its phase
timer only with its `profiling` feature. The benchmark client is
unprofiled, so A reports `gpu.requested: false` with the reason. B's pass
probes in the [software results](lean-3d-results.md) have no A
counterpart.

## What the pictures show

Every capture was checked for dimensions and hash on each repeat. The
`compare.py` contact sheets and absolute-difference images were reviewed
at 1:1 for this page. An independent review of record is still pending,
so every row stays open. Differences are counted from the first common run, A against B.

| Check | A against B | A across APIs | Verdict |
|---|---|---|---|
| Flat courtyard | 0 changed pixels on every API | Vulkan = GL and WebGPU = WebGL2. Native against browser: 19 px, maximum 204 at (82, 81), the rasterizer edge B also shows. | Match |
| 1,024 boxes | 0 changed pixels on every API | Identical on all four | Match. A draws 1,025 submeshes in 2 colour-pass draws. |
| Box 65 | 336 px, maximum 255 | Identical on all four | **A correct, B defective.** A's centre is red (255, 0, 0). B lost box 65, as in its own run. |
| Box 64 | 0 changed pixels | Identical on all four | Match. Black centre, 64 drawn. |
| 48 lights | 495 px, maximum 227 | Native against browser: 17 px, maximum 1 | **A correct, B defective.** A packs 32, culls 8 and caps 8. The red tie light is at (86, 70) and (153, 70) is black, matching M5. B misses the red light. |
| Motion, five anchors | 0 changed pixels at ticks 0, 75, 150, 225 and 300 on every API | All anchors present | Match |
| Resize to 640 × 360 and back | 0 changed pixels | Match, equal stats and a non-blank intermediate on all four | Match |
| Simulated recovery | 0 changed pixels on Vulkan, GL and WebGPU | Same adapter, match and equal stats | WebGL2 unavailable for both clients |
| Lit courtyard | 25,261 px native, 25,271 browser, maximum 138 | Native against browser: 1,294 px, maximum 215 at (134, 81) | Diagnosis only. A's four distance bands give brighter lamp pools on the floor and wings than B's smooth falloff. No dropout, seam or silhouette error. |
| Fog and clear | About 57,400 and 57,600 px, maximum 106 and 135 | Vulkan against GL: 3 and 2 px, maximum 1. Against WebGL2: 5,879 and 7,073 px. WebGPU unavailable. | Diagnosis only. A uses the M6 panel-4 environment, with two shadow cascades, sky dome, height fog and bloom. B uses its own reference, with four cascades. The looks differ by design. A's fog, sky, shadows and lamps are present and stable. |

The guard scenes rank A ahead of B on picture. Neither guard depends on a
speed result.

## Defects found in A

1. **A1 · The sky dome shader fails in Chromium WebGPU.**
   - **Where:** `crates/engine_render/src/mesh3d/sky3d.wgsl`, lines 120 and 122, `f32(h0 >> 8u & 255u)`.
   - **Error:** Tint rejects mixing `>>` and `&` without parentheses: "mixing '>>' and '&' requires parenthesis". `mesh3d_sky_dome_pipeline` is invalid, so every frame's command buffer fails.
   - **Scope:** naga accepts the expression, so native Vulkan, native GL and WebGL2 draw the sky correctly. Any M6 scene with a sky dome fails on browser WebGPU, the primary browser renderer.
   - **Fix:** Line 131 already writes `(h2 >> 8u) & 255u`; the same parentheses would fix lines 120 and 122. Not fixed here, because this lane makes no renderer changes. A browser WebGPU test with the sky dome on would catch a recurrence.
2. **A2 · WebGL2 simulated recovery is unavailable.** `device.destroy()` on the WebGL2 backend produced no observable loss in 300 animation frames. `Renderer::recreate_device` on web GL returns `WebGlContextLost` in any case. Real context-loss recovery on WebGL2 stays unproven for both clients.
3. **A3 · One transparent WebGPU canvas.** Run 2 of the WebGPU grid presented 921,600 non-opaque pixels, while its offscreen image matched the other runs. B shows the same symptom, so the cause may lie in SwiftShader or the harness rather than either renderer. Physical runs need to settle it.

## Limits

- A has no GPU durations and no encode/submit split, as above.
- In the browser, A builds its `GpuContext` from the proof canvas by mirroring `engine_render`'s private device negotiation: same backends, power preference, features and limits. A shared helper would remove the copy.
- Software rendering only. Do not infer hardware speed from Mesa or SwiftShader. Integrated GPU and RTX 5080 rows, and Windows DX12, still need Matthew's device access, with the same bundle.
- Browser elapsed times are callback cadence near 17.5 ms and show no frame budget.
- No port, cut or renderer recommendation follows from this page. The decision table in the [plan](lean-3d-gate.md) stays open until the physical pairs and a visual review of record exist.

## Reproduce

Build both clients with `tools/render_bench/three_d/pack.py`, as the
[client contract](../tools/render_bench/three_d/README.md) describes. Then,
from the extracted bundle, run under Xvfb with the Playwright setup the
browser workflow uses:

```sh
python3 -B run.py software ../results-software
python3 -B tools/render_bench/three_d/compare.py ../results-software/data ../results-software/report
```

The raw data, images and report stay local and are not committed.
