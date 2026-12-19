# Isolated 3D renderer comparison

Use the [comparison protocol](../../../docs/lean-3d-gate.md). These clients are
developer tools. No game, Studio build, MCP tool or export uses them. The
optional `gate-lean` feature selects the standalone client B and
`gate-integrated` selects client A, `engine_render` with `mesh3d` driven
through its public ECS extract and `render_to_external` path. Compare only
clients built from the same reviewed tree and toolchain.

## Single-run interface

Use the locked toolchain with incremental compilation disabled. From the
repository root, build B and run its local assertions with these commands.

```sh
export CARGO_INCREMENTAL=0 PATINA_GATE_REVISION="$(git rev-parse HEAD)"
cargo test --locked -p render_bench --features gate-lean --bin render-bench-3d-b
cargo build --locked --release -p render_bench --features gate-lean --bin render-bench-3d-b
cargo build --locked --target wasm32-unknown-unknown --profile wasm-release -p render_bench --features gate-lean --bin render-bench-3d-b
wasm-bindgen --target web --out-dir target/lean-3d/site --out-name bench_b target/wasm32-unknown-unknown/wasm-release/render-bench-3d-b.wasm
```

Build A the same way with `--features gate-integrated --bin render-bench-3d-a`
and `--out-name bench_a`. A records its frame as `prep_ns` for the ECS
extract and `render_ns` for `render_to_external`, which records and submits
in one call, so its separate `encode_ns` and `submit_ns` are null. Its
unprofiled `engine_render` build requests no timestamp queries, so A reports
no GPU pass durations. On the web A builds the `GpuContext` from the
`#proof` canvas with the limits `engine_render` requests for each backend.

Use `wasm-bindgen` matching `Cargo.lock`. An example of a single native smoke
check on Mesa software Vulkan follows. Select the lavapipe ICD first.
Use a fresh directory for each attempt. Set `WGPU_BACKEND` and
`PATINA_EXPECT_GPU_BACKEND` to the requested native backend. For the ignored
GPU test use the same settings and append
`-- external_capture_matches_encoded_grid_and_tears_down --ignored` to the
test command above.

```sh
mkdir target/lean-3d/smoke
WGPU_BACKEND=vulkan PATINA_EXPECT_GPU_BACKEND=vulkan target/release/render-bench-3d-b '{"scene":"flat","tick":0,"device_class":"software","mode":"smoke","run":1,"backend":"vulkan"}' target/lean-3d/smoke/B-flat
python3 -B tools/render_bench/three_d/compare.py target/lean-3d/smoke target/lean-3d/smoke-report
```

The offline report requires Python 3.11 or later and no third-party modules.
It rejects corrupt raw images and duplicate records. Coverage and review
flags remain open until a reviewer checks the images and adapter identities.

## Matching a client

- Use [common.rs](../src/three_d/common.rs) and
  [input.rs](../src/three_d/input.rs) under the independent `gate-input`
  feature. `Request::parse` checks the combinations. Call `request.fixture()`
  once. Convert that ordered input when preparing each frame. Upload static
  assets only at startup. The grid input at tick zero hashes to
  `51369bd1690fcf9cfa2ebea22520209c17dd31825fc0d8356b939bcc38f02e26`.
  Use the same Rust counting allocator on both sides.
- Native executables take one JSON request and an extensionless file stem.
  Write new `.rgba`, `.png` and `.json` siblings. `rgba_sha256` covers the
  raw RGBA bytes alone. B also records `capture_sha256`, which includes two
  little-endian dimensions. Never substitute one digest for the other.
  [compare.py](compare.py) defines the common record and checks the
  population. Retain renderer-specific stats, effective settings and limits.
- On the web, expose an asynchronous `measure(requestText)` in
  `bench_a.js` or `bench_b.js` using the `#proof` canvas. Return a JSON
  string in `report` and two Uint8Arrays in `rgba` and `png`. Include the
  selected backend in `capabilities.capabilities.backend` as `BrowserWebGpu`
  or `Gl`. [browser.mjs](browser.mjs) takes side, request text, the directory
  containing both bindgen outputs, then the stem. Use Node 20, Playwright
  1.65.2 and its headed Chromium on a visible desktop or Xvfb. It intercepts
  the local page without opening a listening port, checks visibility and
  context, and writes an independent `.canvas.png`. Browser metadata goes
  to standard output. A hidden hardware identity leaves a physical row open.
- Native B uses the existing `engine_gpu/raw-wgpu` device and queue **only**
  to fence submissions and bracket GPU timing. This exception is confined
  to this benchmark. Two outstanding frames are the limit. Browser samples
  report CPU submission and animation callbacks separately. A callback
  cannot prove queue depth or display cadence. CPU-only timestamp responses
  provide no GPU times. Never use a software interval as a hardware result.
- Use the same output dimensions, compare the entire unmodified image and
  preserve all attempts. A captured image, a visible surface, allocated
  bytes, resident bytes, an indirect command and a visible object each
  answer different questions.

## Collecting a series

[Local instructions](RUN.md) cover devices, preflight, extraction and
retained results. Use a clean source revision and embed its full ID at
build time. With the paths above, prepare a Linux x64 package as follows.
Use the matching native release directory and add `--windows` for a
Windows x64 package. Add `--with-a` only when both clients are present.

```sh
python3 -B tools/render_bench/three_d/pack.py "$PATINA_GATE_REVISION" target/release target/lean-3d/site target/lean-3d/linux.zip
python3 -B -m unittest discover -s tools/render_bench/three_d -p 'test_*.py'
```

`run.py` alternates AB and BA if both clients are present. The software
series includes three control runs per scene and a separate single-frame
pass probe. Each device session logs host pressure, exact requests, order,
exit status and hashes. A failed canvas retains its offscreen evidence.
`compare.py` validates PNG bytes against the raw image, keeps missing
runs open and checks both RGB and alpha in browser screenshots. Use its
JSON for per-run distributions and the Markdown for the image index.
The [first comparison](../../../docs/lean-3d-results.md) distinguishes
the B observations from the outstanding paired work.
