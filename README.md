# Patina Engine

Patina is a general-purpose Rust game engine for Windows, macOS, Linux and the web, with Patina Studio as its desktop editor. 2D is the current focus — with strong pixel-art support — and early 3D rendering is already in tree, with full 3D support coming after 2D and Studio are complete. The same scene, script and game code can run on desktop or in a browser using WebGPU, with a WebGL2 fallback.

![The Meadowbrook scene open in Patina Studio, with a tile brush selected and its script alongside the map](docs/screenshots/patina-studio-files-map.png)

In Studio you can paint tilemaps, import sprites, edit prefabs, attach dialogue and play the result. The 2D runtime includes fixed-tick collision, area streaming, positional audio, weather, particles and sprite lighting. The examples include a playable overworld, an animated gatehouse and a menu that switches language during play.

## Download Patina Studio

Preview 1 includes Studio, the engine SDK, project tools and a starter scene for Windows x86-64, macOS Apple Silicon and Linux x86-64. Each archive has a matching SHA-256 checksum. Newer `main` features and the unmerged `lean-graphics-first-slice` branch crates below are only in source checkouts, not in Preview 1. [Download preview 1](https://github.com/mclol0/Patina-Engine/releases/tag/v0.1.0-preview.1)

## Run from source

Install Rust 1.95 or later. On Ubuntu or Debian, install the desktop build libraries first.

```sh
sudo apt-get install pkg-config libx11-dev libxi-dev libxcursor-dev libxrandr-dev libxkbcommon-dev libwayland-dev libasound2-dev libudev-dev
```

Run the overworld or open its editor.

```sh
cargo run -p engine --example overworld
cargo run -p engine_editor --bin patina-studio
```

To play the example in a browser, start the local web server and open the address it prints.

```sh
rustup target add wasm32-unknown-unknown
cargo xtask web-serve --example overworld --release
```

## Unmerged branch work (`lean-graphics-first-slice`)

This branch develops three standalone, `#![forbid(unsafe_code)]` Rust graphics crates that are **unmerged branch work** — they are not in `main` or the Preview 1 download, and are not yet wired into `engine_render`, Patina Studio, or `engine_mcp`:

- **[`engine_gpu`](crates/engine_gpu/README.md)** — `wgpu`-confined device, generational handle, resource-table, staging-ring, tier-tagged WGSL/GLSL ES 3.00 shader-contract, device-recovery, clean frame-capture (`CapturedImageRgba8`, `< 24 MiB` lossless QOI `RollingCaptureHistory` / `PRV1` clip segments, allow-listed `SHA-256` debug `.zip` bundle), and rolling 60-frame GPU profiler / `FrameBudgetPolicy` boundary across `Tier0WebGl2Compat` through `Tier3NativeModern` (WebGPU primary, WebGL2 fallback).
- **[`engine_gpu_2d`](crates/engine_gpu_2d/README.md)** — standalone 2D and 2.5D `(X, Y, H)` renderer built on `engine_gpu` with no direct `wgpu` dependency: batched RGBA8 and `R8Unorm` palette-indexed sprites, 8-channel hardware stencil masks, SDF/MSDF text and vector shapes, 2D lighting, `R8Unorm` `Max`-blend cast and contact shadows, Dual-Filter Kawase world bloom and `PostLights`/`PostResolve`, `ObliqueMesh2d`/`ObliqueSprite2d` and `Opaque3dRoute2d::ObliqueSharedDepth` 3D-in-2D pass, `+100 km` 2D/2.5D oblique pin unprojection, optional zero-cost-when-unused 2D destruction `ArtQuad` batching and journal-seeded cosmetic FX, and clean-capture-safe `DiagnosticsHudOverlay2d`.
- **[`engine_gpu_3d`](crates/engine_gpu_3d/README.md)** — standalone Clustered Forward+ 3D renderer built on `engine_gpu` with no direct `wgpu` dependency: camera-relative `f64` world transforms (`Perspective`, `Orthographic`, `Oblique2p5d`), hardened `.glb` v2 import/export, GGX PBR + Order-2 SH and octahedral specular IBL + cel shading and ink outlines, 4-cascade directional CSM and spot/point shadow atlases, skeletal skinning, morph targets, SSAO, SSR, decals, Gerstner water, atmospheric sky and volumetrics, bokeh DoF and FXAA, heightfield terrain and GPU wind foliage, GPU Object-ID picking and selection outlines, clean depth/Object-ID frame capture and 3D / hybrid 2.5D pin unprojection, and optional zero-cost-when-unused instanced 3D debris batching.

Run the standalone offscreen native proofs on this branch:

```sh
cargo run --locked -p engine_gpu --example lean_proof
cargo run --locked -p engine_gpu_2d --example oblique_2d
cargo run --locked -p engine_gpu_3d --example forward_plus_3d
```

## Project guides

- Build, use and verify the combined Studio and SDK download. [Distribution guide](tools/distribution/README.md)
- Choose runtime crates and features, or inspect the frame lifecycle. [Architecture](ARCHITECTURE.md)
- Import PNG, native Aseprite, and layered PSD sprites with hitboxes, particles, audio and unified export. [Sprite import & export](docs/sprite-import.md)
- Rig 2D skeletal characters (FK, 2-bone IK, skinning, sprite swaps) and sculpt 2D spline terrain. [2D rigging](docs/rig2d.md) · [Spline terrain](docs/spline-terrain.md)
- Build co-op, rollback, lockstep, or dedicated-server multiplayer over native QUIC TLS 1.3 and a WebSocket fallback. Browser players join a dedicated server over WebTransport, or over the WebSocket fallback when UDP is dropped; verified on loopback in Chromium and Firefox. [Networking](docs/networking.md)
- Automate tile and property edits with the local MCP server. [Command interface](docs/adr/0012-local-scene-command-transport.md)
- Capture a local Rust panic and replay the last completed fixed tick. [Crash replay](docs/crash-replay.md)
- Author translated menus, map labels and dialogue. [Localization](docs/LOCALIZATION.md)
- See supported platforms, test coverage and measured web download sizes. [Status](STATUS.md)
- Follow active development and contribute. [Roadmap](TODO.md) · [Contributor guide](CONTRIBUTING.md)

Patina is available under either the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE).
