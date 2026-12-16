# Measuring a World2d frame

The diagnostic builds of Navigation Town, Town Day, Dynamics Depot and Echo Quarry publish a JSON report after 125 presented frames. Each game exercises its normal window, update schedule and renderer. Ordinary game builds keep profiling disabled.

## Reproduce a capture

From the repository root, build and run the scene you want to measure. This example captures the 200-agent towpath scene on a Linux desktop.

```sh
cargo build --locked -p engine --features nav,profiling --example navigation_town
python3 tools/performance_verify/native.py target/debug/examples/navigation_town target/performance-proof
```

Build the same scene for a browser with `cargo xtask web-build --example navigation_town --profile-frames`. The Chromium runner accepts the output directory and either `webgpu` or `webgl2`. Set `PATINA_PLAYWRIGHT_ROOT` to the directory containing the pinned Playwright installation. The hosted workflow defines the dependency versions, browser environment and exact commands used for each scene. [Workflow](../.github/workflows/performance-2d.yml)

## Read a report

- CPU frame timing covers work performed by the engine during the last 60 completed frames. Each system has a stage, slot, call count and distribution across its active frames. An absent required system, omitted measurements or a p95 beyond its platform limit fails the capture.
- GPU timestamps bracket work in the main World2d command encoder when the adapter supports timestamp queries. The report includes the latest measurement and the p95 of up to 60 completed asynchronous samples. The GPU window restarts at presented frame 65, as the CPU window does. This discards any pending warm-up measurement exactly once. Read `duration_ns`, `submitted_frame` and `readback_gap_frames` at the same index in completion order. Submission uses the app frame, counting skipped renders. The gap measures how many app frames elapsed before the renderer saw the result. Without timestamp queries, including on WebGL2, GPU timing fields are null.
- On the `codex-gpu-timing-loss` branch, `gpu_window.readback_losses` counts failures observed since the last reset, including a pending warm-up readback if it fails after reset. `mapping_failed` counts failed map requests, `range_unavailable` counts missing or malformed mapped ranges, `reversed_timestamps` counts frames ending before they started, and `invalid_conversion` counts unusable periods or durations. Failures preserve earlier samples and contribute no duration to p95. If only losses were observed, the window reports zero samples and a null p95. The existing requirement that an available timestamp must complete still applies.
- `gpu_window.phases` splits samples at a timestamp before each render phase in `RenderPhase::ORDERED` order. A reversed interior marker leaves the frame duration usable but omits its split. `p95_us` holds each phase's own p95 over available splits. On this branch, `at_frame_p95_ns` uses a split matching the full window's p95 duration or reports null if none matches. Overlapping GPU work may fall between a neighbouring pair of markers. Browser timestamp quantization can turn a short interval into 0. Only measured frames of `profiling` builds write markers.
- The report includes draw calls, submitted sprites and UI quads. The sprite-area estimate divides the transformed area of submitted RGBA source rectangles by logical viewport area. Clipping, alpha coverage and individual fragment invocations are outside that estimate.
- Memory figures count unique submitted RGBA source bytes, cached RGBA scene targets, proxy occlusion textures and resident decoded audio when available. Driver allocations and total process memory require separate tools.

The desktop limits are 16.667 ms for CPU and GPU frames and 6 ms per required system. The Chromium CPU limits are 33.334 ms per frame and 9 ms per required system. The software WebGPU limit is 66.667 ms per GPU frame. A regression test deliberately slows a required system and checks that its name appears in the breach report. The hosted workflow archives the complete measurements, including browser version and adapter identity. [Machine profiles](../testdata/budgets/platforms.json)

## Local measurements

Measured on Homebase on December 11, after the GPU window started skipping warm-up frames. Linux llvmpipe (Mesa 26.2.4) ran the native Vulkan scenes. Chromium used Dawn SwiftShader for WebGPU and ANGLE SwiftShader for WebGL2. Each table entry is a p95 in milliseconds. Browser GPU entries rest on 19–21 completed readbacks from frames 66–125, so they vary between runs by a few milliseconds.

| Game | Desktop CPU | Desktop GPU | WebGPU CPU | WebGPU GPU | WebGL2 CPU |
|---|---:|---:|---:|---:|---:|
| Navigation Town | 3.427 | 2.179 | 2.400 | 15.608 | 3.500 |
| Town Day | 1.238 | 1.080 | 0.800 | 8.981 | 0.800 |
| Dynamics Depot | 0.734 | 0.580 | 2.300 | 12.239 | 1.400 |
| Echo Quarry | 0.684 | 0.555 | 1.300 | 16.087 | 1.300 |

Before the fix, the WebGPU GPU window could still hold the first frames' shader compilation; Navigation Town then measured 31.020 ms.

On December 16 the composite stopped running every upscale path for every pixel; the table above predates that. Pinned to two cores with SMT under the same harness, Navigation Town's WebGPU GPU p95 fell from 22.5–23.6 ms to 6.6–6.9 ms. On SwiftShader, before the change, the composite took most of a 960×540 frame, and most of that cost was in code no pixel took. With that change and no limit changed, every scene passed the hosted workflow, which had failed three of the four before.

These software-adapter measurements provide a repeatable regression baseline. Representative desktop and physical mobile timing remain separate acceptance gates.
