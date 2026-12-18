# Measuring a World2d frame

The diagnostic builds of Navigation Town, Town Day, Dynamics Depot, Echo Quarry and the authored player publish a JSON report after 125 presented frames. Each game exercises its normal window, update schedule and renderer. Ordinary game builds keep profiling disabled.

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
- `gpu_window.readback_losses` counts failures observed since the last reset, including a pending warm-up readback if it fails after reset. `mapping_failed` counts failed map requests, `range_unavailable` counts missing or malformed mapped ranges, `reversed_timestamps` counts frames ending before they started, and `invalid_conversion` counts unusable periods or durations. Failures preserve earlier samples and contribute no duration to p95. If only losses were observed, the window reports zero samples and a null p95. The existing requirement that an available timestamp must complete still applies.
- `gpu_window.phases` splits samples at a timestamp before each render phase in `RenderPhase::ORDERED` order. A reversed interior marker leaves the frame duration usable but omits its split. `p95_us` holds each phase's own p95 over available splits. `at_frame_p95_ns` uses a split matching the full window's p95 duration or reports null if none matches. Overlapping GPU work may fall between a neighbouring pair of markers. Browser timestamp quantization can turn a short interval into 0. Only measured frames of `profiling` builds write markers.
- The report includes draw calls, submitted sprites and UI quads. The sprite-area estimate divides the transformed area of submitted RGBA source rectangles by logical viewport area. Clipping, alpha coverage and individual fragment invocations are outside that estimate.
- Memory figures count unique submitted RGBA source bytes, cached RGBA scene targets, proxy occlusion textures and resident decoded audio when available. Driver allocations and total process memory require separate tools.

The desktop limits are 16.667 ms for CPU and GPU frames and 6 ms per required system. The Chromium CPU limits are 33.334 ms per frame and 9 ms per required system. The software WebGPU limit is 66.667 ms per GPU frame. A regression test deliberately slows a required system and checks that its name appears in the breach report. The hosted workflow archives the complete measurements, including browser version and adapter identity. [Machine profiles](../testdata/budgets/platforms.json)

## Firefly Crossing

Use the `authored_scene` row of the [workflow](../.github/workflows/performance-2d.yml) to build [Firefly Crossing](isometric.md) from an empty folder. Both release players include `profiling` for this test. The runner compares the packaged scenes byte for byte. It checks the selected backend, the player and sprite count, the 960 × 540 presentation and the camera before reading the budget result. In the moving runs it holds Right and checks that the camera scrolls.

The `*-summary.json` file keeps the CPU frame with the longest elapsed time and the system with the largest total on that frame. The GPU entry names the slowest **completed** submission, the gap before readback and the intervals for that submission when available. A missing timestamp leaves the result empty. CPU and GPU work can overlap and their peaks can occur on different frames.

Three local repetitions of `7dd5a2c1` on 17 December 2026 used Linux on a Ryzen 7 9700X, Mesa llvmpipe for Vulkan, and Chromium 159.0.8154.6 with Dawn SwiftShader for WebGPU and ANGLE over Vulkan llvmpipe for WebGL2. Each row gives the highest p95 and the longest observation across those repetitions in milliseconds, rounded up to a microsecond. Each run has 60 CPU samples. GPU counts show the range per run.

| Backend and input | CPU p95 | CPU peak | GPU samples | GPU p95 | GPU peak |
|---|---:|---:|---:|---:|---:|
| Vulkan, still | 4.058 | 5.101 | 59 | 4.421 | 4.734 |
| WebGPU, still | 1.300 | 3.800 | 21–30 | 8.700 | 9.720 |
| WebGPU, Right | 1.500 | 5.000 | 20–30 | 9.484 | 10.102 |
| WebGL2, still | 1.200 | 1.500 | 0 | unavailable | unavailable |
| WebGL2, Right | 1.400 | 1.700 | 0 | unavailable | unavailable |

Across the three Vulkan runs, CPU p95 ranged from 2.433 to 4.058 ms. On the slowest observed WebGPU submission, drawing the 2D world took 4.23 ms and upscaling took 2.27 ms. The workflow enforces the p95 limits above and keeps the peak evidence for review. The short software runs cannot establish a worst-case bound or physical GPU performance.

On 18 December, the `b89e68e1` visual review repeated the 15 measurements at the same size. Vulkan CPU p95 reached 12.925 ms, with one 17.492 ms frame above the 60 Hz target. The highest moving WebGPU GPU p95 was 13.382 ms and the slowest completed submission took 16.416 ms. All runs passed the p95 checks. The CPU spike did not recur in four alternating comparisons with the earlier player. See `docs/firefly-review.md` in the source checkout for both series and the camera comparisons.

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
