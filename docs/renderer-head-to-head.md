# The current 2D renderer against the lean one

> **Historical record.** `engine_gpu_2d` and the lean side of `tools/render_bench` were removed in `0836a6e` and `228f9d8` (Goal 5c), after its two good ideas were ported into `engine_render` (see [renderer ports](#renderer-ports)). `engine_render` stays the 2D renderer; `engine_gpu` and `engine_gpu_3d` stay whole. The commands and package below describe the tree at `c94a63f`, the last commit with both renderers. Today `render_bench` and its package measure `engine_render` alone.

Matthew asked for this head-to-head before any lean GPU work goes further (hub #2970). It compares `engine_render`, which games, the examples and the exported player use, with the standalone `engine_gpu_2d` crate, on the same scenes, assets, resolution and settings. Peter scoped it to what this host can prove (hub #2974).

**This host has no real GPU.** Every frame here was drawn by a software rasterizer: Mesa lavapipe for Vulkan and llvmpipe for GL. GPU-side times are CPU times of that rasterizer. Nothing below is a real-hardware speed claim, a performance threshold, or a case for replacing a renderer.

**Scope of the original results.** The comparison through the cut plan predates the two [renderer ports](#renderer-ports), now on main. See that section for new draw counts and device recovery tests.

## Verdict

**Inconclusive on speed, and lean loses on correctness and capability.** By #2970's terms lean has not earned a replacement discussion.

- **Speed.** Not decidable here (no real GPU). On the software rasterizer the result is mixed:
  - **Lean wins** on Vulkan with binding arrays: 1 draw where the current renderer issues thousands, and less CPU to record and submit at 10k sprites and 31 textures.
  - **Lean also wins** on GL's scenes with few draws (Meadowbrook, tilemap, text, lights, UI) and at 31 textures.
  - **Lean loses** on GL at 10,000 sprites: 21.3 ms CPU submit (33.5 bounded) against 14.0.
  - **Lean loses** at 100,000 sprites on both backends: to idle, 104 against 58 ms on Vulkan and 171 against 56 ms on GL.
  - **Lean loses** on Vulkan CPU submit whenever lights or UI are on.
  - **Lean's bounded mode**, the one WebGPU and WebGL2 builds use, issues more draws on ordinary input.
  - **Lean costs more** in heap allocations on every scene, in Vulkan allocator memory on every scene, and in startup on most.
  - **The Wasm downloads tie.**
- **Pixels.** Lean matches the current renderer exactly only when it is handed sprites already in the current renderer's draw order, or when ties cannot arise. On ordinary input it draws equal-foot sprites in another order.
- **Features.** Lean refuses or silently drops work the current renderer draws:
  - more than 31 images;
  - more than 256 lights;
  - more than 65,536 lit sprites or UI quads.

The cut and simplify plan is at the end. The lean crates stayed in place until Matthew decided to delete them (hub #2997); `engine_gpu_2d` is now removed.

## What was compared

`tools/render_bench` holds one binary per renderer, so each process links one renderer. Both build the same neutral scene and hand it to their renderer through its public API.

- **`render-bench-current`** extracts sprites and the view, then calls `Renderer::render_to_external` into an offscreen `Rgba8Unorm` target, as the exported player draws. Lights use the look stack's `PostLights` pass (`LookQuality::Medium`, lights on). UI uses `ExtractedUi`.
- **`render-bench-lean`** registers images as `Renderer2d` texture slots and calls `Renderer2d::render`. Lights use `apply_post_lights_2d` and UI uses `UiLayer2dPass::encode_to_texture`, both onto the frame.
  - `native` takes the adapter's table mode. On lavapipe this is `NativeBindingArray`: one draw for all textures.
  - `bounded` forces `WebGpuBounded`: one draw per texture run, the mode browsers get.
- Both draw at scale 1 with the view's top-left at world (0, 0).
- **What is measured.** Per measured frame:
  - the time until the renderer's call returns (CPU record and submit);
  - the time until the device is idle;
  - Rust heap allocations and bytes;
  - draw calls, as each renderer counts them.

  Per run:
  - startup;
  - RSS and peak RSS;
  - wgpu's Vulkan allocator report;
  - an FNV-1a hash of the last frame.

  `render-bench-compare` diffs two captures.
- **The as-generated pass.** `run.py` interleaves the three variants run by run and keeps every raw report with the load average.
- **The presorted pass.** The sprites arrive already in the current renderer's draw order (layer, foot, image, id). This isolates the tie-break from every other pixel difference.

| Scene | What it holds |
|---|---|
| `meadowbrook` | The real Meadowbrook template's first frame: the scene instantiated as the exported player does, painted tiles, starter actors and the camera on the player. The engine's own `extract_sprites` and `extract_tilemaps` produce it at the player's 320×180 view, written to a scene file both renderers load. 358 sprites from the starter atlas. |
| `sprites-10k`, `sprites-100k` | 10,000 and 100,000 16×16 sprites from 8 images over 1280×720, y-sorted. |
| `textures-31`, `textures-256` | 4,096 sprites from 31 images (lean's usable slots) and from 256 images. |
| `tilemap` | 1280×720 of 16×16 tiles from one atlas: a full ground layer and 30% decor. |
| `text-glyphs` | Pixel text as 8×8 glyph sprites from one font atlas, a screen of paragraphs. This is both renderers' bitmap-text path. |
| `lights-64`, `lights-300` | The tilemap under 64 and 300 additive point lights. |
| `ui-hud` | The tilemap under a HUD: 24 translucent panels, 300 icons at 1× and 2×, and 4,000 glyphs. |

**Not compared, and why:**

- **3D.** The current renderer draws 3D only through its low-resolution Route A2 scene target. Native resolution is declared, but extraction forces it back to Route A2 until M7 (`engine_render/src/mesh3d/extract.rs`). Lean draws 3D at native resolution through an HDR float target with MSAA, SSAO, SSR and bloom.
  - Even with both reduced to unlit materials and no tonemap, their sRGB decode stage and intermediate precision differ by design.
  - Any pairing would put two different workloads side by side, so no 3D numbers are given.
  - A 3D gate needs the current renderer's native route (M7) first.
- **Browsers.** Lean has no Wasm readback, and the gate asked for what this host can prove. The Wasm size of each renderer is measured instead (below).
- **GPU time.** Neither renderer's 2D path exposes a timer covering its whole frame without code changes:
  - The current renderer's profiling timestamps cover only its main encoder.
  - Lean's `Renderer2d` has none.
  - On a software rasterizer, "until idle" already is CPU time.
- **Physical devices and Safari** are Matthew's.

## Environment

Every number below comes from this one machine and setup.

- **Machine:** Homebase, an AMD Ryzen 7 9700X (8 cores, 16 threads) with 62 GB of RAM. Its only display is an ASPEED BMC; it has no GPU.
- **OS and toolchain:** Linux 7.0.0-44, rustc 1.98.1, wgpu 30.
- **Build:** `release` profile (opt-level 3, thin LTO, 1 codegen unit). Each binary is built with only its own renderer feature.
- **Backends:**
  - **Vulkan** is Mesa 26.2.4 lavapipe. wgpu reports it as "llvmpipe (LLVM 22.1.2, 256 bits)", device type `Cpu`. Lean negotiates `Tier3NativeModern` with `NativeBindingArray`.
  - **GL** is Mesa 26.2.4 llvmpipe on EGL surfaceless. Lean has no binding arrays there, so `native` falls back to bounded.

  Both are **software rasterizers**, and every report carries `software_rasterizer: true`.
- **Host load:** Homebase is shared. The 1-minute load average was 2.9 to 8.1 during the runs (median 5.3), which makes the timings noisy. Each raw report keeps its load average.
- **Runs:**
  - **As generated:** 3 interleaved runs of each variant, 30 warm-up frames and 120 measured frames (40 at 100k).
  - **Presorted:** 1 run, 10 warm-up and 30 measured frames (20 at 100k). This pass is for parity and draw counts; its times are not used.
- **Measured on** 2026-12-14 at `1fdd1b8` plus the harness.

The raw reports, summaries and sizes are in [`benchmarks/renderer-head-to-head/`](benchmarks/renderer-head-to-head/).

## Reproduce

These commands need a checkout of `c94a63f` (`git checkout c94a63f`); the `lean` feature and binaries no longer exist on `main`.

```sh
cargo build --release -p render_bench --features current --bin render-bench-current
cargo build --release -p render_bench --features lean --bin render-bench-lean
cargo build --release -p render_bench --features meadowbrook --bin render-bench-extract-meadowbrook --bin render-bench-compare
python3 tools/render_bench/run.py --out target/render-bench --runs 3 --frames 120 --warmup 30 --frames-100k 40
python3 tools/render_bench/run.py --out target/render-bench-presorted --runs 1 --frames 30 --warmup 10 --frames-100k 20 --presorted
```

CI runs the pixel-parity smoke and the lean suites on lavapipe and llvmpipe (the `gpu-tests` job), and judges no timing. To run them locally, use `ENGINE_GPU_TESTS=1` and one test thread:

```sh
cargo test -p render_bench --features current,lean,meadowbrook -- --test-threads=1
```

## Run it on a real GPU (hub #2979)

Matthew asked for this comparison on his own RTX 5080 machine, because this host has no GPU. `render-bench-suite` runs the whole comparison on one machine with no Rust toolchain, and `tools/render_bench/package.py` packs it into one folder with launch scripts, a `README.txt`, the licenses and `SHA256SUMS.txt`.

Since the removal, the workflow is named **Renderer benchmark package** and its package runs `engine_render` alone: one variant, no presorted parity run, no lean refusals or pixel comparisons. The rest of this section describes the head-to-head package as built at `c94a63f`.

**Getting the package.** The **Renderer head-to-head package** workflow (`.github/workflows/render-bench-package.yml`) builds a Windows x86_64 and a Linux x86_64 package on every change to the harness or the renderers on `main`, and keeps each as a workflow artifact for 90 days. Download `patina-render-bench-windows-x86_64` from the latest successful run's page (signed in to GitHub). GitHub shows the artifact's SHA-256 digest there, and the run summary lists every file's checksum. To build one instead:

```sh
python3 tools/render_bench/package.py --out dist
```

**Running it.** On Windows, extract the zip, double-click `Run-Quick-Check.bat` to check that everything runs, then `Run-Benchmark.bat`. The full run has never been timed on a real GPU or on Windows. It is 540 processes; a guess is 15 to 60 minutes, and the window shows the minutes left. On Linux, `sh run-quick-check.sh`, then `sh run-benchmark.sh`. The window ends with the path of the results zip. Nothing is uploaded, no port is opened, and no admin rights are needed. The binaries are not code-signed, so Windows SmartScreen may warn; the package's `README.txt` says how to check the checksum first.

**What it proves before measuring.** For each backend (DX12 and Vulkan on Windows; Vulkan and GL on Linux) it lists every adapter wgpu offers, with vendor and device IDs and driver, and asks for the adapter both renderers will take: high performance, no surface. Neither renderer can be pointed at another adapter. It stops before benchmarking, with exit code 3 and a results zip holding the adapter list, if that adapter is:

- a software rasterizer;
- an integrated GPU while a discrete one is present on that backend or any other (GL lists only its default adapter);
- one of several discrete GPUs not named with `--expect-adapter`;
- not named like the expected one. The launchers expect `5080`. Every run's report names its adapter, and the suite stops (exit 4) if one differs.

**What it runs.** The same ten scenes and three variants as above, each run its own process:

- 5 interleaved timing runs, with 60 warm-up frames, then 300 measured frames (100 at 100k sprites), then 300 pipelined frames;
- 3 GPU-timed runs;
- 1 presorted run for pixel parity.

**What it reports.** `summary.md` holds the medians across runs, and `summary.json` keeps each spread. Measured:

- CPU submit and wall-to-idle, p50 and p95;
- the pipelined frame time, p50 and p95;
- GPU time where the backend has timestamps;
- draw calls, heap allocations, startup, RSS and wgpu's GPU allocator memory;
- pixel parity as generated and presorted.

A refusal is lean's own typed capacity error, given by the renderer binary's exit code 6. A device, poll, readback or scene-file error is a harness failure, not a refusal. Refusals and caps are results, not failures:

- the 32nd image refused;
- lights past 256 dropped without an error;
- the 65,536 lit-sprite and UI caps (no scene reaches them);
- tie-order differences, told apart by the presorted run.

The zip also holds every raw report, capture, diff, log, the machine description (OS, CPU, memory, power plan) and `nvidia-smi` clocks and temperature before and after where NVIDIA's tool is installed.

**Harness changes for the package.** None touches either renderer, and the earlier measurements keep their meaning:

- **Pipelined frames.** After the capture, frames run back to back with two in flight, timed on the CPU. This is the sustained, uncapped frame time, the slower of CPU and GPU.
- **GPU time.** An empty compute pass that writes a timestamp is submitted before and after each pipelined frame. This works the same way for both renderers. Lean's `Renderer2d` exposes no frame timer, and the current renderer's covers its main encoder only (finding 5). When the CPU is the bottleneck the span includes time the GPU waited, so it is an upper bound. The GPU-timed runs are separate processes:
  - Lean asks for timestamp queries through `NegotiationPolicy::request_timestamps`.
  - The current renderer asks for them only when built with `engine_render`'s `profiling` feature, which also runs its own small frame timer. That build is shipped as `render-bench-current-timed`, and its CPU numbers are not used.
  - GL has no timestamps, and the summary says so.
- **Reports.** Report version 2 adds the adapter's vendor and device IDs, the OS, lean's declared caps, and Windows working-set memory and CPU names.
- **Exit codes.** A renderer binary now exits with code 6 when lean refuses an image through its typed capacity error (`PoolExhausted`, `SizeOutOfBounds`). It used to exit 1 for every error.
- **Meadowbrook.** The scene ships pre-extracted, because the extractor reads the template from a source checkout.

**Proven so far, by environment:**

- **Homebase, Linux, software rasterizers only.** The Linux package was built, unpacked and checked against `SHA256SUMS.txt`. It refuses lavapipe and llvmpipe by default (exit 3, zip written). With `--allow-software` a quick run finished on both, and timestamps were measured on lavapipe. It reproduced this page's pixel findings exactly: 36,894 px of tie order at 10k sprites, 452,571 px past the light cap, and the 32nd image refused.
- **Windows.** The Windows code is compile- and Clippy-checked here against `x86_64-pc-windows-msvc`, and nothing more on this host. Only the workflow builds the Windows package, on a hosted runner with no GPU. Its smokes are:
  - the adapter refusal;
  - the `.bat` launcher;
  - a quick run on WARP, which is allowed to fail.

  On its first run (`7e6edd9`) all of these passed, including the quick run on WARP. The HANDOFF records the artifact digests.

The later RTX 5080 run informed the Goal 5 decision in [HANDOFF](HANDOFF.md). This comparison reports only the software measurements made here.

**Not included:**

- WebGPU and WebGL2 in a browser. The harness has no browser path, and building one would mean new harness code that measures something else.
- macOS. There is no Metal machine to prove it on.

## Pixel parity

| Scene | As generated | Presorted |
|---|---|---|
| meadowbrook | same | same |
| sprites-10k | 36,894 px differ (max 234) | same |
| sprites-100k | 392,423 px differ (max 234) | same |
| textures-31 | 11,662 px differ (max 247) | same |
| textures-256 | lean refuses the scene | lean refuses the scene |
| tilemap, text-glyphs | same | same |
| lights-64 | same | same |
| lights-300 | 452,571 px differ (max 150): lean dropped 44 lights | the same 452,571 px |
| ui-hud | same | same |

Every row holds for both backends and both lean table modes.

**Every difference has one of three causes:**

- **Tie order** (finding 1). When ties can arise, lean draws equal-foot sprites of different images in another order.
- **The light cap** (finding 3). Lean draws only the first 256 lights.
- **The image limit** (finding 2). Lean refuses more than 31 images.

With sprites handed over in the current renderer's order, both renderers agree to the byte on every scene they both draw, `lights-300` excepted. They also agree on the tilemap after a resize to half size and back (below).

## Per-frame numbers on software rasterizers

These are medians of 3 runs, sprites as generated.

- **CPU submit** is the renderer's call until it returns.
- **To idle** runs until the device has finished. On a software rasterizer that includes the rasterizing, on the CPU.
- **Allocations** count Rust's heap only. Mesa's own C allocations are not counted.
- **GPU alloc** is wgpu's Vulkan allocator report. GL gives none.
- **Startup** runs from the top of `main` to the first frame finished.

Draw calls are each renderer's own count, and not comparable one for one:

- the current renderer counts its composite and post passes;
- lean returns the count from its pass calls;
- the harness counts lean's light pass as one draw.


### Vulkan, Mesa lavapipe (software)

| Scene | Renderer | CPU submit p50 / p95 ms | To idle p50 / p95 ms | Draws | Allocs / frame | KiB / frame | Main to first frame ms | RSS MiB | GPU alloc MiB | Pixels vs current |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| meadowbrook | current | 0.03 / 0.06 | 0.32 / 0.40 | 2 | 82 | 11.0 | 25.26 | 99 | 1.8 | – |
| meadowbrook | lean native | 0.03 / 0.06 | 0.34 / 0.40 | 1 | 114 | 88.0 | 36.57 | 106 | 2.7 | same |
| meadowbrook | lean bounded | 0.03 / 0.06 | 0.25 / 0.30 | 1 | 114 | 88.0 | 37.37 | 105 | 2.7 | same |
| sprites-10k | current | 2.14 / 2.31 | 24.09 / 27.28 | 4,717 | 105 | 1,969.3 | 54.10 | 163 | 12.2 | – |
| sprites-10k | lean native | 1.08 / 1.23 | 8.42 / 9.16 | 1 | 114 | 2,046.8 | 51.78 | 134 | 24.9 | 36,894 px (max 234) |
| sprites-10k | lean bounded | 3.26 / 3.43 | 20.74 / 22.59 | 8,725 | 150 | 7,293.5 | 79.26 | 184 | 24.9 | 36,894 px (max 234) |
| sprites-100k | current | 16.92 / 21.42 | 57.93 / 62.90 | 5,697 | 106 | 4,112.9 | 112.32 | 234 | 19.2 | – |
| sprites-100k | lean native | 24.10 / 39.81 | 103.76 / 132.29 | 1 | 114 | 20,328.0 | 175.76 | 299 | 90.8 | 392,423 px (max 234) |
| sprites-100k | lean bounded | 34.77 / 38.04 | 165.04 / 196.00 | 62,795 | 156 | 41,318.7 | 375.12 | 247 | 90.8 | 392,423 px (max 234) |
| textures-31 | current | 1.24 / 1.38 | 10.50 / 18.16 | 3,733 | 104 | 1,883.0 | 46.67 | 180 | 11.5 | – |
| textures-31 | lean native | 0.36 / 0.39 | 3.42 / 3.60 | 1 | 114 | 848.2 | 43.06 | 122 | 20.6 | 11,662 px (max 247) |
| textures-31 | lean bounded | 1.33 / 1.41 | 17.54 / 18.81 | 3,953 | 144 | 2,159.0 | 57.90 | 159 | 20.6 | 11,662 px (max 247) |
| textures-256 | current | 1.48 / 1.58 | 18.40 / 19.69 | 4,046 | 104 | 1,890.0 | 48.12 | 164 | 11.7 | – |
| textures-256 | lean native | refused: render-bench (lean): registering image 31 of 256: texture_table pool exhausted at capacity 31 |||||||||
| textures-256 | lean bounded | refused: render-bench (lean): registering image 31 of 256: texture_table pool exhausted at capacity 31 |||||||||
| tilemap | current | 0.35 / 0.39 | 3.14 / 3.48 | 2 | 83 | 29.4 | 29.12 | 118 | 11.9 | – |
| tilemap | lean native | 0.39 / 0.43 | 3.44 / 3.85 | 1 | 114 | 974.2 | 44.33 | 124 | 21.3 | same |
| tilemap | lean bounded | 0.37 / 0.50 | 2.33 / 2.71 | 1 | 114 | 974.2 | 41.34 | 120 | 21.3 | same |
| text-glyphs | current | 0.30 / 0.34 | 3.04 / 3.40 | 2 | 83 | 40.7 | 32.77 | 120 | 11.7 | – |
| text-glyphs | lean native | 0.34 / 0.38 | 3.02 / 3.31 | 1 | 114 | 1,559.9 | 47.58 | 129 | 23.2 | same |
| text-glyphs | lean bounded | 0.32 / 0.35 | 2.29 / 2.41 | 1 | 114 | 1,559.9 | 40.79 | 123 | 23.2 | same |
| lights-64 | current | 0.40 / 0.43 | 4.55 / 5.38 | 4 | 128 | 33.9 | 39.02 | 124 | 15.4 | – |
| lights-64 | lean native | 3.53 / 3.80 | 4.01 / 4.35 | 2 | 184 | 984.6 | 50.26 | 126 | 21.3 | same |
| lights-64 | lean bounded | 2.31 / 2.50 | 2.74 / 2.98 | 2 | 184 | 984.6 | 43.84 | 122 | 21.3 | same |
| lights-300 | current | 0.40 / 0.44 | 5.91 / 6.31 | 4 | 128 | 33.9 | 39.33 | 124 | 15.5 | – |
| lights-300 | lean native | 3.49 / 3.80 | 5.22 / 5.57 | 2 | 184 | 984.6 | 48.38 | 126 | 21.3 | 452,571 px (max 150) |
| lights-300 | lean bounded | 2.36 / 2.55 | 4.04 / 4.27 | 2 | 184 | 984.6 | 44.98 | 122 | 21.3 | 452,571 px (max 150) |
| ui-hud | current | 0.61 / 0.66 | 5.62 / 6.06 | 6 | 124 | 51.6 | 36.66 | 130 | 19.9 | – |
| ui-hud | lean native | 3.48 / 3.72 | 5.48 / 5.80 | 5 | 329 | 995.4 | 54.26 | 133 | 25.9 | same |
| ui-hud | lean bounded | 2.33 / 2.47 | 4.32 / 4.58 | 5 | 329 | 995.4 | 52.03 | 129 | 25.9 | same |

### GL, Mesa llvmpipe (software)

| Scene | Renderer | CPU submit p50 / p95 ms | To idle p50 / p95 ms | Draws | Allocs / frame | KiB / frame | Main to first frame ms | RSS MiB | GPU alloc MiB | Pixels vs current |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| meadowbrook | current | 0.24 / 0.28 | 0.29 / 0.34 | 2 | 90 | 23.5 | 27.23 | 110 | – | – |
| meadowbrook | lean native | 0.11 / 0.16 | 0.17 / 0.23 | 1 | 117 | 96.7 | 30.86 | 115 | – | same |
| meadowbrook | lean bounded | 0.10 / 0.16 | 0.17 / 0.23 | 1 | 117 | 96.7 | 30.64 | 115 | – | same |
| sprites-10k | current | 14.04 / 27.14 | 14.79 / 27.93 | 4,717 | 123 | 10,677.3 | 58.91 | 176 | – | – |
| sprites-10k | lean native | 21.27 / 34.54 | 21.45 / 34.71 | 8,725 | 163 | 15,997.7 | 77.44 | 228 | – | 36,894 px (max 234) |
| sprites-10k | lean bounded | 33.54 / 35.83 | 33.82 / 36.32 | 8,725 | 163 | 15,997.7 | 77.01 | 224 | – | 36,894 px (max 234) |
| sprites-100k | current | 54.80 / 59.69 | 55.68 / 60.61 | 5,697 | 124 | 12,820.9 | 112.72 | 235 | – | – |
| sprites-100k | lean native | 169.20 / 175.72 | 171.21 / 177.59 | 62,795 | 172 | 110,950.9 | 350.30 | 396 | – | 392,423 px (max 234) |
| sprites-100k | lean bounded | 169.40 / 186.11 | 171.27 / 187.83 | 62,795 | 172 | 110,950.9 | 336.49 | 401 | – | 392,423 px (max 234) |
| textures-31 | current | 18.68 / 20.94 | 19.43 / 22.01 | 3,733 | 121 | 6,239.0 | 51.37 | 136 | – | – |
| textures-31 | lean native | 9.42 / 10.01 | 9.59 / 10.22 | 3,953 | 156 | 6,511.1 | 54.17 | 223 | – | 11,662 px (max 247) |
| textures-31 | lean bounded | 9.71 / 10.39 | 10.01 / 10.60 | 3,953 | 156 | 6,511.1 | 54.42 | 220 | – | 11,662 px (max 247) |
| textures-256 | current | 18.16 / 19.03 | 18.88 / 19.81 | 4,046 | 121 | 6,246.0 | 54.85 | 151 | – | – |
| textures-256 | lean native | refused: render-bench (lean): registering image 31 of 256: texture_table pool exhausted at capacity 31 |||||||||
| textures-256 | lean bounded | refused: render-bench (lean): registering image 31 of 256: texture_table pool exhausted at capacity 31 |||||||||
| tilemap | current | 2.14 / 2.28 | 2.77 / 2.92 | 2 | 91 | 41.9 | 31.43 | 127 | – | – |
| tilemap | lean native | 1.43 / 1.50 | 1.94 / 2.04 | 1 | 117 | 982.9 | 35.36 | 140 | – | same |
| tilemap | lean bounded | 1.43 / 1.52 | 1.96 / 2.08 | 1 | 117 | 982.9 | 35.42 | 140 | – | same |
| text-glyphs | current | 2.32 / 2.64 | 2.94 / 3.31 | 2 | 91 | 53.2 | 31.16 | 126 | – | – |
| text-glyphs | lean native | 1.95 / 2.08 | 2.25 / 2.43 | 1 | 117 | 1,568.5 | 36.93 | 144 | – | same |
| text-glyphs | lean bounded | 1.96 / 2.07 | 2.23 / 2.39 | 1 | 117 | 1,568.5 | 37.07 | 144 | – | same |
| lights-64 | current | 3.67 / 3.99 | 4.02 / 4.27 | 4 | 144 | 63.5 | 40.58 | 131 | – | – |
| lights-64 | lean native | 1.91 / 1.98 | 2.27 / 2.41 | 2 | 190 | 1,001.9 | 39.34 | 141 | – | same |
| lights-64 | lean bounded | 1.92 / 2.00 | 2.27 / 2.38 | 2 | 190 | 1,001.9 | 39.28 | 141 | – | same |
| lights-300 | current | 5.11 / 5.47 | 5.47 / 5.86 | 4 | 144 | 63.5 | 41.32 | 132 | – | – |
| lights-300 | lean native | 2.06 / 2.20 | 3.64 / 3.89 | 2 | 190 | 1,001.9 | 39.88 | 141 | – | 452,571 px (max 150) |
| lights-300 | lean bounded | 2.06 / 2.18 | 3.64 / 3.86 | 2 | 190 | 1,001.9 | 40.75 | 141 | – | 452,571 px (max 150) |
| ui-hud | current | 4.49 / 4.99 | 5.19 / 5.71 | 6 | 144 | 85.5 | 37.69 | 137 | – | – |
| ui-hud | lean native | 3.13 / 3.36 | 3.74 / 4.04 | 5 | 333 | 1,016.4 | 44.77 | 147 | – | same |
| ui-hud | lean bounded | 3.18 / 3.40 | 3.80 / 4.09 | 5 | 333 | 1,016.4 | 43.47 | 147 | – | same |

### What these numbers say, and what they do not

All of the following is software-rasterizer behaviour, not real-GPU behaviour.

**On Vulkan, lean's binding-array path wins where batching dominates:**

| Scene | Draws, current / lean | CPU submit ms, current / lean | To idle ms, current / lean |
|---|--:|--:|--:|
| sprites-10k | 4,717 / 1 | 2.14 / 1.08 | 24.1 / 8.4 |
| textures-31 | 3,733 / 1 | 1.24 / 0.36 | 10.5 / 3.4 |

**It loses at 100,000 sprites, and on GL at 10,000:**

| Backend | CPU submit ms, current / lean native | To idle ms, current / lean native |
|---|--:|--:|
| Vulkan | 16.9 / 24.1 | 58 / 104 |
| GL | 54.8 / 169.2 | 55.7 / 171.2 |
| GL, 10k sprites | 14.0 / 21.3 | 14.8 / 21.4 |

**With lights or UI on Vulkan, lean's CPU submit rises** to 2.3–3.5 ms, against the current renderer's 0.4–0.6 ms.

**Lean's bounded mode, the one browsers get, issues more draws and spends more CPU submitting on input as generated.** At 10k on Vulkan it issues 8,725 draws against 4,717, at 3.26 ms CPU submit against 2.14; its to-idle time there is lower (20.7 against 24.1 ms), within run-to-run noise. Presorted, it issues 4,716 draws: the current renderer's batching, whose count of 4,717 includes its composite pass.

**On GL, lean is faster where there are few draws, and at 31 textures:**

| Scene | CPU submit p50 ms, current | CPU submit p50 ms, lean native |
|---|--:|--:|
| tilemap | 2.14 | 1.43 |
| lights-64 | 3.67 | 1.91 |
| textures-31 | 18.7 | 9.4 |

**Memory:**

- **wgpu's Vulkan allocator.** Lean uses more on every scene, up to 4.7× at 100k (90.8 against 19.2 MiB), and 21.3 against 11.9 MiB on the tilemap.
- **Resident memory.** Lean is lower at 10k sprites and 31 textures on Vulkan (134 against 163 and 122 against 180 MiB) and higher at 100k (299 against 234 MiB). It is higher on GL throughout.

**Heap allocations per frame.** Lean makes more on every scene: 114 to 333 against 82 to 144.

**Startup** (main to first frame). Lean is slower on 7 of the 9 scenes both draw, on each backend:

- **Vulkan:** for example, the tilemap takes 44.3 ms against 29.1, and sprites-100k 175.8 ms against 112.3. Lean is faster at 10k sprites (51.8 against 54.1 ms) and at 31 textures (43.1 against 46.7 ms).
- **GL:** sprites-100k takes 350.3 ms against 112.7. Lean is faster only on the two lights scenes, by about 1 ms.

On real GPUs, the balance between per-draw CPU cost and rasterizing changes completely. Only a real-hardware run can rank these renderers on speed.

## Sizes

**Wasm.** Each figure comes from a probe that links one renderer and draws one frame of two sprites through it, with the same `wgpu` and `wasm-bindgen` glue in both. The probes are `render-bench-wasm-probe-current` and `-lean`. They are built for size only and never run.

| Probe | cargo `.wasm` | after `wasm-bindgen` | Brotli |
|---|--:|--:|--:|
| current | 5,522,348 B | 3,314,192 B | 749,135 B |
| lean | 5,339,355 B | 3,361,222 B | 749,480 B |

- The build used the `wasm-release` profile (opt-level `s`, fat LTO).
- Each figure is measured as `cargo xtask size-report` does: `wasm-bindgen` for the web, then Brotli at quality 11 with window 22.
- `wasm-opt` is not installed here, so it was not run.
- **Result:** a tie, 345 bytes apart.

**Native binaries.** The release harness binaries also contain the harness, PNG and JSON code. The current one is 6,603,592 B and the lean one 6,810,992 B (`native-sizes.json`).

## Resize and recovery

**Resize.** Both renderers were resized from 1280×720 to 640×360 and back, as a window resize does: the output and view change and the camera centre stays.

- They draw the same pixels at each size.
- Each draws the frame it drew before the resize.
- The test covers sprite scenes. In this harness the light and UI passes keep the size they were built for, so the harness refuses to resize those scenes.

**Device loss in the original comparison.** Only lean recovered the same pixels. See the [renderer ports](#renderer-ports) for the subsequent port.

## Findings in the lean renderer

These are recorded, not fixed. The #2970 freeze allows no lean changes beyond what literally prevents measuring, and nothing here did. The smoke test named on each one fails if that finding changes.

1. **Ties are broken by submission order.** `SortKey2d` breaks equal (layer, foot) ties by a `u16` submission sequence (`renderer.rs`, saturating above 65,535), before the texture. The current renderer breaks them by image, then stable id.
   - Overlapping sprites of different images at the same foot therefore draw in another order: 36,894 pixels differ at 10k sprites as generated, and 392,423 at 100k.
   - In bounded mode the same order also breaks texture runs apart, so lean issues more draws than the current renderer on the same input.
   - Above 65,535 sprites the sequence saturates, so later ties fall back to the texture.
   - *Smoke test:* `as_generated_ties_draw_in_another_order_in_lean`.
2. **More than 31 images are refused.** `Renderer2d` refuses the 32nd image ("texture_table pool exhausted at capacity 31") where the current renderer draws 256. A game with more than 31 distinct images or atlases cannot use lean's `Renderer2d` as it stands.
   - *Smoke test:* `more_images_than_lean_slots_are_refused_by_lean_only`.
3. **Work past a cap is dropped without a word.** This breaks AGENTS.md's no-silent-dropping rule. The current renderer has no such caps on these paths.
   - `build_post_light_instances_2d` stops at `MAX_POST_LIGHTS_2D` (256 lights). On `lights-300`, 452,571 pixels differ. *Smoke test:* `lights_beyond_256_are_dropped_by_lean_only`.
   - `Lit2dPass` stops at `MAX_LIT_INSTANCES_2D` (65,536 lit sprites, `lit_pass2d.rs`). Read in the code, not run here.
   - `UiLayer2dPass` takes the first `MAX_UI_QUADS_PER_FRAME_2D` (65,536 UI quads, `ui_pass.rs`). Read in the code, not run here.
4. **CI never ran the lean GPU tests.** 143 of the lean crates' 629 tests need a GPU (`ENGINE_GPU_TESTS=1`), and they had never run in CI. CI's workspace test job ignored them.
   - The GPU job now runs `cargo test -p engine_gpu -p engine_gpu_2d -p engine_gpu_3d --all-features` on lavapipe and on llvmpipe, one test thread each.
   - All 629 pass here on both.
5. **No frame timer.** Lean's `Renderer2d` exposes no GPU time for a frame. The current renderer's timestamps cover its main encoder only.

**Advantages recorded before the ports**

- **Device-loss recovery.** After `simulate_device_loss` and `recreate_device_blocking`, lean draws the same pixels again (*smoke test:* `lean_recovers_a_lost_device_to_the_same_pixels`). At that revision the current renderer recovered only a lost surface.
- **One draw for every texture.** On adapters with binding arrays, lean batches all textures into one draw.

## The cut and simplify plan

The evidence supports one 2D renderer, not two. Lean's 2D crate duplicates the current renderer pass for pass (18 of its 47 source files name their `engine_render` counterpart as the parity target). Its measured advantages are narrow:

- the binding-array draw;
- device-loss recovery;
- faster frames with few draws on llvmpipe GL, which a real GPU may not repeat.

The first two can be carried into the renderer that games already use. Its losses (findings 1 to 3) would each have to be fixed before lean could replace anything.

**Keep as the product's core boundary.** `engine_render`, behind the existing extract boundary: `ExtractedSprites`, `ExtractedView`, `ExtractedLights`, `ExtractedUi` and `ExtractedLook` going in, a frame and `RenderFrameStats` coming out. Studio, MCP capture, games and the exported player already sit on it, so it needs no migration.

**Move, as small tested ports into `engine_render`, each with its own measurement:**

1. **The binding-array batching path**, with the bounded path as the fallback that WebGPU and WebGL2 builds use today. Keep the current tie-break (image, then id), so pixels stay the same.
2. **Device-loss recovery** for `GpuContext`, following `engine_gpu`'s `recreate_device`.

**Removal scope after port review, integration and green CI**

- **The duplicated 2D passes** in `engine_gpu_2d`: sprites, look passes, post lights, UI, composite, text, lit and shadow passes. Its unique features carry no measured benefit here.
- **Whatever of `engine_gpu` only `engine_gpu_2d` uses.** Today `engine_gpu_3d` depends on it too.

**Effect on size and maintenance (lines of `.rs` and `.wgsl` at `1fdd1b8`):**

| Crate | Source | Tests and examples |
|---|--:|--:|
| `engine_gpu_2d` | 79,711 | 33,370 |
| `engine_gpu_3d` | 55,841 | 22,472 |
| `engine_gpu` | 19,344 | 10,943 |
| `engine_render` (current 2D and Route A2 3D) | 34,530 | 25,063 |

- Dropping `engine_gpu_2d` removes about 113,000 lines with its tests, nearly twice the whole current renderer with its tests (59,600, 3D included). Source alone, it is 79,700 lines against 34,500.
- It also removes the parity work every 2D change currently owes twice, and a second GPU suite to keep green.

**3D is out of scope for this verdict.** `engine_gpu_3d` is not judged here (no like-for-like run, see above). Its native-resolution, HDR and MSAA route covers ground the current 3D lacks, so it and the parts of `engine_gpu` it needs stay until a 3D gate decides. That gate should follow the current renderer's M7 native route.

Nothing is deleted on this verdict.

## Renderer ports

**Evidence, 2026-12-15.** Codex's `c3b8d12` (device recovery) and `41ce0ac`
(binding arrays), measured on base `e930d63` and merged to main after review. These changes leave the lean
crates intact. The original comparison above describes the earlier renderers.
The RTX 5080 run recorded under Goal 5 in [HANDOFF](HANDOFF.md) predates both
ports. The measurements below cover software rendering on Homebase only.

### Device recovery

The device callback sets a flag. The renderer rejects further frames on the
lost device. At a frame boundary the window render system requests a compatible
adapter, device and queue from the same instance. It rebuilds the passes,
restores registered post shaders and the flash limiter, and rebinds the
surface. The next frame repopulates the texture cache from the asset server.
Surface reconfiguration remains a separate path.

- Mesa Vulkan and EGL GL passed forced `Device::destroy` with a rejected
  frame, a different replacement device and byte-identical readbacks of
  `textures-256`, `lights-64` and `ui-hud`. The programmable post test also
  checks the last valid shader survives a rejected edit and device replacement.
- Chromium WebGPU passed destruction of the actual presentation device, a
  different configured device, an identical canvas screenshot and movement
  after keyboard input. Both browser backends passed the normal mask checks.
- WebGL2 context loss requires reloading. External renderers own their targets
  and must replace them after `Renderer::recreate_device`. Detach overlays
  first and rebuild them on the new device. A failed window rebuild records
  `RenderInitError` and stops drawing. Physical device resets, driver hangs
  and all possible game-specific GPU resources remain untested.

### Texture batching

The original sort still breaks equal layer and foot ties by image, palette
and stable ID. A native Vulkan, Metal or DX12 device must grant texture
binding arrays, non-uniform indexing and at least 256 array elements per
shader stage. A rejected optional device request retries with bounded
settings. WebGPU and WebGL2 always take the bounded path.

At 16 or more runs the renderer can combine plain nearest-filtered RGBA
sprites, keeping separate draws across pass boundaries such as a shadow
split. Slots follow first use in the sorted runs. The renderer checks the
whole set before writing slots. A 257th image, indexed or masked sprites,
glyphs, material targets, lit and oblique paths retain ordered runs.
`SpritePrepareStats::batches` reports logical runs. The counts below are
actual draws including the final composite.

### Release measurements

Homebase Linux x86-64, Ryzen 7 9700X, Mesa 26.2.4 and LLVM 22.1.2.
Each triple is **c3b8d12 / 41ce0ac forced bounded / 41ce0ac native**.
The Vulkan native run selected the array on the first four scenes.
The tilemap and all GL runs stayed bounded. Each run drew every sprite.
The final RGBA hash matched across all six runs of each scene.

| Backend | Scene | Draws | CPU submit p50 (µs) | CPU submit p95 (µs) | FNV-1a 64 |
|---|---|---:|---:|---:|---|
| vulkan | textures-31 | 3733 / 3733 / 2 | 1389 / 1945 / 660 | 2161 / 3308 / 1798 | `2b043715a53299ee` |
| vulkan | textures-256 | 4046 / 4046 / 2 | 1620 / 1915 / 697 | 2177 / 2791 / 1276 | `c9b44895d0fd3ae3` |
| vulkan | sprites-10k | 4717 / 4717 / 2 | 2213 / 2617 / 1426 | 2430 / 3689 / 1772 | `3dcbbde2c1e3efc5` |
| vulkan | sprites-100k | 5697 / 5697 / 2 | 20193 / 30983 / 19455 | 24807 / 36436 / 25663 | `0eb481906d107cee` |
| vulkan | tilemap | 2 / 2 / 2 | 393 / 587 / 574 | 493 / 1676 / 2107 | `f646d24b6ac3e9e5` |
| gl | textures-31 | 3733 / 3733 / 3733 | 20186 / 19704 / 12587 | 22288 / 30091 / 26791 | `2b043715a53299ee` |
| gl | textures-256 | 4046 / 4046 / 4046 | 19446 / 22502 / 16080 | 20965 / 26635 / 21417 | `c9b44895d0fd3ae3` |
| gl | sprites-10k | 4717 / 4717 / 4717 | 28531 / 28038 / 27795 | 31816 / 42300 / 32537 | `3dcbbde2c1e3efc5` |
| gl | sprites-100k | 5697 / 5697 / 5697 | 171094 / 80916 / 92239 | 213554 / 103751 / 109896 | `0eb481906d107cee` |
| gl | tilemap | 2 / 2 / 2 | 13561 / 2340 / 2961 | 27012 / 4038 / 4793 | `f646d24b6ac3e9e5` |

For `textures-256`, Vulkan median heap allocations per frame were
104 / 104 / 83 and requested heap bytes were 1,935,369 / 1,935,369 / 35,785.
wgpu reported 12,241,928 allocated GPU bytes for all three runs. RSS was
164.6 / 184.6 / 123.1 MiB. GL reported 121 allocations and 6,395,950 heap
bytes in all three runs, RSS of 149.8 / 149.6 / 181.0 MiB and no GPU
allocation figure.

This is one sample per configuration on a shared software host. Even the
two bounded GL runs varied widely. Vulkan p95 at 100k sprites exceeded
the baseline despite fewer draws. RSS includes the software driver.
These runs establish draw counts and image parity. They cannot predict
hardware frame time or establish a general speedup.

### Reproduce the measurements

Build at each revision. Run generated input at 1280×720 with no presort,
12 warmup frames and 60 measured frames (20 for `sprites-100k`). Each
process waits for idle between frames. Use only native mode at c3b8d12.
Check `environment.backend` and `environment.renderer_mode` in each report.

```sh
export CARGO_INCREMENTAL=0 EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
cargo build --locked --release -p render_bench --features current --bin render-bench-current
rev=$(git rev-parse --short HEAD)
modes="native bounded"
if [ "$(git rev-parse HEAD)" = "$(git rev-parse c3b8d12)" ]; then modes=native; fi
for backend in vulkan gl; do
  for scene in textures-31 textures-256 sprites-10k sprites-100k tilemap; do
    frames=60
    if [ "$scene" = sprites-100k ]; then frames=20; fi
    for mode in $modes; do
      WGPU_BACKEND="$backend" target/release/render-bench-current \
        --scene "$scene" --table-mode "$mode" --warmup 12 --frames "$frames" \
        --pipelined-frames 0 --out "target/$rev-$backend-$scene-$mode.json"
    done
  done
done
```

### Review gates

Run the native tests with `ENGINE_GPU_TESTS=1` and one test thread. Set
both `WGPU_BACKEND` and `PATINA_EXPECT_GPU_BACKEND` to the backend being
checked. On this host GL used surfaceless EGL. The counts include CPU
unit tests run in both configurations.

| Local gate | Vulkan | GL |
|---|---:|---:|
| Renderer, UI, text and tilemap with materials | 358 | 358 |
| Benchmark including Meadowbrook | 26 | 26 |
| Area streaming | 5 | 5 |

The renderer suite leaves the standalone `post_stack_cost` benchmark
ignored by default. The benchmark smoke tests compare full pixel buffers
at 31, 256 and 257 images and 10k overlapping sprites. Shrinking and
expanding the 257-image view exercises both paths on lavapipe.
Workspace formatting and strict native and wasm32 Clippy passed for the
configurations below.

```sh
export ENGINE_GPU_TESTS=1 CARGO_INCREMENTAL=0
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
for backend in vulkan gl; do
  export WGPU_BACKEND="$backend" PATINA_EXPECT_GPU_BACKEND="$backend"
  cargo test --locked -p engine_render -p engine_ui -p engine_text -p engine_tilemap \
    --features engine_render/materials -- --test-threads=1
  cargo test --locked -p render_bench --features current,lean,meadowbrook -- --test-threads=1
  cargo test --locked -p engine --test area_streaming -- --test-threads=1
done
cargo fmt --all --check
cargo clippy --locked -p engine_render -p render_bench --all-targets \
  --features engine_render/materials,engine_render/glyph-atlas,render_bench/timestamps,render_bench/lean,render_bench/meadowbrook -- -D warnings
cargo clippy --locked -p engine_render --lib --target wasm32-unknown-unknown \
  --features materials,glyph-atlas,profiling -- -D warnings
```

For Chromium use the pinned Playwright setup and environment in
[`browser-2d.yml`](../.github/workflows/browser-2d.yml). These checks
used software adapters and asserted the backend selected by wgpu.
Run the loss check separately so the normal checks still reject any
unexpected device loss.

```sh
cargo run --locked -p xtask -- web-build --example sprite_masks
export PATINA_HEADED_GPU=1 PATINA_SOFTWARE_GPU=1
bundle=target/web-dist/sprite_masks
xvfb-run -a node tools/render_bench/device_loss.mjs "$bundle"
xvfb-run -a node tools/sprite_mask_verify/masks.mjs "$bundle" webgpu
node tools/sprite_mask_verify/masks.mjs "$bundle" webgl2
```

### Repeated recovery with only the current renderer

The independent `current_ports` test runs without the comparison renderer.
Use the Mesa environment above and repeat for `gl` with surfaceless EGL.

```sh
ENGINE_GPU_TESTS=1 WGPU_BACKEND=vulkan PATINA_EXPECT_GPU_BACKEND=vulkan \
  cargo test --locked -p render_bench --features current --test current_ports -- --nocapture --test-threads=1
```

On the ports branch and against main at `ff69270`, both Mesa backends kept
identical pixels through two forced device losses, shrinking and then restoring
the viewport. With all 256 images visible, Vulkan drew 4,096 sprites in two draws
including compositing. The forced bounded path kept 4,046 draws before and after
the recovery at full size. With a 257th visible image both paths used 4,047 draws.
Shrinking to 320 × 180 left 310 sprites visible and restored the Vulkan array
path. GL stayed bounded. The test checks the backend, mode, draw counts,
sprite counts and complete readbacks. This exercises deliberate device
destruction on software drivers. Physical resets remain untested.

### Integration limits

The runtime change is shared by offscreen and window rendering. It adds no
editor command or project format. Full repository CI on these commits, physical GPUs,
Windows DX12, macOS Metal and browsers beyond Chromium remain unverified
for these commits.

**Item 222 remains open** (closed later by removal: the test and the code it covers left with `engine_gpu_2d` in `0836a6e`). macOS Metal run 49497138215 at `eb20dd3`
failed in `engine_gpu_2d` at
`hardening_regressions::repro_s45_bug6_fow_weather_water_and_distortion_2d_preserve_subpixel_precision_at_100km`.
Fog of war and Water2d at +100 km diverged from the origin by up to 168
channel values. That code and its acceptance criteria are unchanged.
The ports leave removal for a separate decision after review and green CI.
