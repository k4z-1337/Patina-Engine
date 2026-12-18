# `engine_gpu` — Patina Lean Rust Graphics Boundary

`engine_gpu` is a standalone, memory-safe (`#![forbid(unsafe_code)]`) Rust graphics layer over `wgpu 30.0`, built as an isolated crate so it can be proven and reviewed independently before integrating into `engine_render` or Patina Studio.

## What Is Implemented

- **Confined `wgpu` boundary:** Zero `wgpu::*` types in the default public API. An opt-in `raw-wgpu` Cargo feature exposes borrowed `adapter`/`device`/`queue` handles strictly for future viewport interop (such as `egui-wgpu`).
- **Fixed-width generational handles (`handle.rs`):** 8-byte handles (`u32` index + `u32` generation) on every target (32-bit Wasm and 64-bit native). Stale handles return structured `GpuError::InvalidHandle`; slots retire instead of wrapping at `u32::MAX`.
- **Four individually negotiated capability tiers (`capabilities.rs`):**
  - `Tier0WebGl2Compat` — WebGL2 / GLES 3.0 raster-only fallback (zero compute, zero storage buffers, zero indirect draw).
  - `Tier1WebGpuCore` — Core WebGPU (compute, storage buffers, indirect draw, bounded bind groups).
  - `Tier2WebGpuEnhanced` — Enhanced WebGPU (subgroups, timestamps, and/or renderable+filterable `Rgba16Float` HDR targets when granted).
  - `Tier3NativeModern` — Native Vulkan/Metal/DX12 modern (`TEXTURE_BINDING_ARRAY` + non-uniform indexing + larger limits when granted).
- **Explicit limit negotiation & structured diagnostics:** Never passes unfiltered `adapter.limits()` blindly on `BrowserWebGpu` and never caps native desktop adapters to `downlevel_defaults()`. Retries once with a reduced fallback profile if device creation fails, and freezes an immutable `GpuCapabilities` + `DiagnosticReport`.
- **Declared pass list (`pass_plan.rs`):** GPU-free validation of pass order, read-after-write hazards, capability tier gating, automatic fallback pass substitution, and optional-pass disable/removal.
- **Pointer-width-clean sizing:** `u64` buffer sizes/offsets and checked arithmetic across all uploads and readbacks; browser cfg gates use `target_family = "wasm"`.
- **Tier-tagged shader contracts (`shader_contract.rs`, opt-in `naga-validate`):** Validates WGSL via `wgpu::naga` per tier (`WebGl2Compat` / `WebGpuCore` / `NativeModern`), translates `WebGl2Compat` shaders to GLSL ES 3.00 with integer-`mix` and GLSL 330+ bitfield deny-lists, enforces declared `fallback_shader` on modern compute/storage/binding-array shaders, hashes contracts deterministically (SHA-256), and verifies Rust `#[repr(C)]` struct sizes and field offsets against WGSL `Layouter` without needing a GPU.
- **Safe shader/pipeline hot-reload (`hot-reload` feature):** Stages WGSL validation, dependent entry-point verification, and pipeline compilation before atomically replacing GPU objects behind unchanged handles; invalid reloads return `GpuError::HotReloadRejected` and leave the last-good pipeline rendering untouched (`tests/hot_reload_proof.rs`).
- **Logical `TextureTable` with 3 physical lowerings & trilinear mipmap uploads (`resource_table.rs`, `types.rs`, `device.rs`):** Fixed-width 8-byte `TextureSlotHandle` (never a raw shader index), reserved error slot `0` (2×2 magenta/black checkerboard), deferred slot retirement (`retirement_frames`), capacity exhaustion handling, hot texture replacement behind unchanged handles, and multi-mip uploads (`write_texture_2d_mip` + `generate_rgba8_mip_chain` supporting linear-space sRGB, linear data, and renormalized tangent-space normal mip filtering) — lowering cleanly to `CompatBatched` (`Tier0`), `WebGpuBounded` (`Tier1`/`Tier2`), or `NativeBindingArray` (`Tier3`) with bit-identical rendered pixels (`tests/resource_table_and_recovery_proof.rs`).
- **Device-loss detection & handle-preserving recovery (`GpuDevice::recreate_device`):** Wires `set_device_lost_callback`, refuses submits cleanly with `GpuError::DeviceLost`, retains bounded droppable CPU copies across all uploaded mip levels (`max_retained_recovery_bytes`, `drop_retained_texture_copy`), and recreates every live buffer, texture (including full mip chains), sampler, shader, bind group, and pipeline behind unchanged handles (`tests/resource_table_and_recovery_proof.rs`).
- **GPU-driven indirect draw/dispatch (`draw_indirect`, `draw_indexed_indirect`, `dispatch_indirect`):** Gated on `capabilities.has_indirect_draw` with structured `UnsupportedCapability` errors on `Tier0WebGl2Compat`, verified with compute culling + indirect draw matching CPU fallback bit-for-bit (`tests/indirect_hdr_msaa_profiler_proof.rs`).
- **HDR `Rgba16Float` targets & MSAA 4× hardware resolve (`ColorAttachment::clear_texture_msaa`):** Queried per format (`max_msaa_samples_rgba8`, `max_msaa_samples_hdr`), proven with super-white `(4.0, 2.0, 0.5)` HDR preservation through tonemapping and diagonal MSAA 4× anti-aliasing (`tests/indirect_hdr_msaa_profiler_proof.rs`).
- **Hardware stencil masks & extended pipeline state (`Depth24PlusStencil8`, `StencilState`, `ColorWriteMask`, `FrontFace`, `RenderPipelineExt`):** These cover `engine_render`'s `SceneTarget`, `SpriteMask` batching, and clockwise-wound meshes without breaking `RenderPipelineDesc` struct literals.
  - `GpuDevice::create_render_pipeline_ext` builds stencil-only mask writers (`StencilState::write_reference`, `ColorWriteMask::NONE`), mask tests (`StencilState::test_equal`), and clockwise front-face pipelines (`FrontFace::Cw`). All `RenderPipelineExt` settings stay with the handle across device-loss recovery and shader hot-reload.
  - `DepthAttachment::clear_depth_stencil` clears the stencil; `stencil: None` loads it from the previous pass.
  - `RenderPassEncoder::set_stencil_reference` sets the reference value.
  - Enabling stencil on a depth-only format, or giving stencil ops to a depth-only texture, returns `GpuError::InvalidDescriptor`.
  - `create_render_pipeline` behaves exactly as before (`FrontFace::Ccw`, `ColorWriteMask::ALL`, stencil disabled).
  - Proven live on Mesa Vulkan and Mesa GL (`tests/stencil_proof.rs`, `tests/render_formats_proof.rs`) and in Chromium WebGPU and WebGL2 (`lean_proof`).
- **More of what `engine_render` needs (all additive):**
  - `BlendMode::Custom(BlendState)`, with `BlendFactor`, `BlendOperation` and `BlendComponent::{REPLACE, ADD, MAX, OVER}`. This covers engine_render's Max shadow mask and its One/One light accumulation on both colour and alpha. Min/Max without `One` factors is refused, and so is any blend into `Rgba32Float`.
  - `BindingKind::Texture2dUnfilterable` and `NonFilteringSampler`. Binding a non-filterable format (`Rgba32Float`) to a filtering `Texture2d` slot returns a structured error.
  - `SamplerDesc::address_w` (defaults to `AddressMode::ClampToEdge`, serde-defaulted for backward compatibility) so 3D/repeat samplers preserve `address_mode_w` across creation and recovery.
  - New texture formats `Rgba32Float`, `Depth16Unorm` and `Rgb10a2Unorm`. Rendering to `Rgba32Float` is checked against the adapter's format features; Mesa GL / WebGL2 without `EXT_color_buffer_float` refuse it with `UnsupportedCapability`.
  - New vertex formats `Float32` and `Uint32x4`.
  - `GpuDevice::write_texture_region` for padded sub-rectangle uploads. Retained recovery copies are patched too, so device loss restores the updated texels.
  - `GpuDevice::readback_texture_bytes` reads back any colour format.
  - Proven live on Mesa Vulkan and GL (`tests/render_formats_proof.rs`), and the `lean_proof` Max-blend pixel is checked in Chromium WebGPU and WebGL2.
- **Aligned multi-frame staging ring (`ring.rs`):** `DynamicBufferRing` & `RingAllocator` with `u64` offsets aligned to `min_uniform_buffer_offset_alignment` / `min_storage_buffer_offset_alignment`, cycling partitions with zero per-frame buffer allocations.
- **Honest GPU timestamp profiler, non-blocking rolling 60-frame telemetry, resource high-water stats & `FrameBudgetPolicy` validator (`profiler.rs`, `device.rs`, `ring.rs`, `resource_table.rs`):** Allocates a `wgpu::QuerySet` + resolve buffer only when `capabilities.has_timestamps` is granted (`GpuProfiler`, non-blocking multi-frame `AsyncTimestampRing` polling `map_async` across native and `wasm32` without blocking the frame loop), reading back real GPU nanoseconds (`TimingSource::GpuTimestamp`) and reporting `TimingSource::CpuOnly` honestly on adapters without timestamp queries. `RollingFrameProfiler` aggregates deterministic integer-only `p50`/`p95`/`p99`/`max`/`mean` frame and per-pass durations (`FrameTimingPercentiles`, `PassTimingSummary`), `GpuDevice::memory_stats()` / `DynamicBufferRing::stats()` / `TextureTable::stats()` report fixed-width (`u32`/`u64`, zero `usize`) live & high-water VRAM/retained-recovery/ring bytes, `FrameBudgetPolicy::{desktop_60hz, webgpu_60hz, webgl2_compat_60hz}` + `evaluate_frame_budget` produce structured `BudgetBreachCode` fix hints, and `rasterize_diagnostics_hud_rgba8` renders a zero-dependency sparkline + budget HUD card (`HudOverlaySpec`, optional `ADR-0011` `REC` indicator pill).
- **Clean frame capture, `< 24 MiB` lossless QOI rolling visual history (`PRV1`), FIPS 180-4 `SHA-256`, and allow-listed `.zip` debug bundles (`capture.rs`):** Non-stalling multi-buffer `CaptureRing` (recycling unsubmitted/abandoned encoders cleanly via lifecycle tokens), canonical `CapturedImageRgba8` (PNG codec, tolerance diffing `ImageDiffReport`, false-color `diff_heatmap`, crosshair/box `annotate_pin`), zero-dependency lossless QOI (`encode_qoi_rgba8` / `decode_qoi_rgba8`), `30 Hz` pause-freezable `RollingTapPacer`, byte-bounded `< 24 MiB` (`16 MiB` default) FIFO `RollingCaptureHistory` with deterministic cross-width `PRV1` (`Patina Rolling Video v1`) segment export/import, pure-Rust `sha256_bytes` / `sha256_hex`, and `build_allowlisted_debug_bundle_zip` enforcing `ALLOWED_CAPTURE_BUNDLE_FILENAMES` + prefix-sliced journal `SHA-256` verification (`ADR-0011` `S1`–`S2`/`S4`).
- **Coarse render-feature plugin registry (`feature.rs`):** `RenderFeature` + `RenderFeatureRegistry` proving that disabling or unregistering an optional feature leaves core and sibling features compiling and validating without editing core code, while dual-tier `FeatureManifest` features automatically lower to their declared `Tier0WebGl2Compat` `fallback_pass`.
- **Standalone rendered proof (`tests/gpu_proof.rs`, `examples/lean_proof.rs`):** Zero direct `wgpu` imports; runs compute+storage on `Tier1+` and CPU+raster fallback on `Tier0`, exercising depth occlusion, texture sampling, alpha blending, optional post-pass toggling, and cross-tier pixel parity.

## What Is NOT Done Yet

- Not yet wired into `engine_render`, `engine_editor` (Studio), or `engine_mcp` (intentionally isolated until proven and reviewed).
- No desktop windowing (`winit`) surface wrapper inside `engine_gpu` (window policy belongs outside `engine_gpu`).
- No `wasm32` async texture pixel readback helper yet (non-blocking `wasm32` GPU timestamp readback is implemented via `AsyncTimestampRing`; native blocking texture readback exists, and browser pixel verification uses canvas presentation + Chromium CDP screenshots).
- No experimental unsafe `wgpu` extensions (mesh shaders, ray queries, cooperative matrices).

## Running Tests

```sh
# GPU-free unit tests + Clippy (native & wasm32)
cargo test -p engine_gpu
cargo clippy -p engine_gpu --all-targets --all-features -- -D warnings
cargo clippy -p engine_gpu --lib --examples --target wasm32-unknown-unknown -- -D warnings

# Live GPU proof on Mesa Vulkan (lavapipe) -> Tier1+/Tier3 compute+storage+raster
ENGINE_GPU_TESTS=1 WGPU_BACKEND=vulkan VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  cargo test -p engine_gpu --test gpu_proof -- --test-threads=1 --show-output

# Live GPU proof on Mesa GL (llvmpipe) -> Tier0WebGl2Compat raster fallback
ENGINE_GPU_TESTS=1 WGPU_BACKEND=gl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
  cargo test -p engine_gpu --test gpu_proof -- --test-threads=1 --show-output

# Browser-free checks of the verifier's own page-error and --backends handling
python3 -B -m unittest discover -s crates/engine_gpu/scripts -b

# Build the 3 Wasm examples and run the 6 Chromium WebGPU + WebGL2 browser gates. Each gate fails on
# a wrong backend or tier, a pixel mismatch, or any uncaught exception or console error in the page.
CARGO_INCREMENTAL=0 cargo build --target wasm32-unknown-unknown --release \
  -p engine_gpu --example lean_proof \
  -p engine_gpu_3d --example forward_plus_3d --example debris_3d
for ex in lean_proof forward_plus_3d debris_3d; do
  wasm-bindgen --target web --no-typescript --out-dir target/web-dist \
    "target/wasm32-unknown-unknown/release/examples/${ex}.wasm"
  python3 crates/engine_gpu/scripts/verify_browser.py target/web-dist --scene "${ex}" --backends webgpu,webgl2
done
```
