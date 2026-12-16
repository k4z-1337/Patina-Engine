# Patina release bundles

Each version ships one archive for Windows x86-64, Linux x86-64 and macOS Apple Silicon. Each contains Patina Studio, MCP, the editor video helper, the export and light-proxy tools, a playable native game, an editable Studio project, a recorded play session, the SDK workspace, license notices and a quickstart.

These packaging and release instructions require a Git checkout. The bundled SDK includes this guide for reference and omits the packaging scripts. To use an extracted download, follow the README at the top of the archive.

## Prepare a release

Update the workspace version in `Cargo.toml` and add a matching `## [version]` section to `CHANGELOG.md`. A prerelease such as `v0.1.0-preview.1` may use the base workspace version `0.1.0` and the `[Unreleased]` notes until its own section is ready.

Select the verified commit’s branch in **Patina download** and enter the proposed tag as the candidate version. Manual runs and pushes to main only build and verify candidates. Each native job uploads its archive, downloads it to a new directory, checks its SHA-256, extracts it, replays the starter and exports a WebAssembly game using the extracted SDK. Linux additionally renders a Studio frame in software.

After all required checks pass and tagging is approved, push the new `v*` tag at the verified commit. The tag workflow rebuilds the downloads and stops at a **draft**. Rerunning the tag job refreshes the draft’s title, notes and prerelease status from the tagged tree. It refuses an already published release or unexpected assets. Investigate failures before retrying.

Wait for the tag run to finish before editing or publishing the draft. Check the tag’s commit, title, notes and prerelease status. Verify exactly three archives and their three matching SHA-256 files against that run’s artifacts. Smoke-test the final downloads. Publication requires separate human approval and a manual action outside the workflow.

## Verify locally

Use Python 3.12 or newer, Rust at the SDK's minimum supported version or later, and the wasm32 target. Run these commands from a clean checkout on a supported host.

```sh
rustup target add wasm32-unknown-unknown
cargo build --locked --release --workspace --bins
cargo build --locked --release -p engine --example overworld
cargo build --locked --release -p engine --example authored_scene --features "scene aseprite-native sprite-import input tilemap animator script text materials accessibility"
cargo run --locked --release -p xtask -- web-build --example authored_scene --release
cargo build --locked --release -p engine --example authored_scene_dynamics --features "scene aseprite-native sprite-import input tilemap animator script text materials accessibility dynamic-physics"
cargo run --locked --release -p xtask -- web-build --example authored_scene_dynamics --release
cargo build --locked --release -p engine --example authored_scene_destruction --features "scene aseprite-native sprite-import input tilemap animator script text materials accessibility destruction-2d"
cargo run --locked --release -p xtask -- web-build --example authored_scene_destruction --release
python3 -m unittest discover -s tools/distribution -v
python3 tools/distribution/bundle.py pack --tag v0.1.0-preview.1 --binary-dir target/release --out target/downloads
python3 tools/distribution/bundle.py verify --tag v0.1.0-preview.1 --archives target/downloads --scratch target/download-test
```

Use an absolute `CARGO_TARGET_DIR` to share an existing Cargo build cache while verifying the extracted SDK. Add `--render` on a host with a working wgpu adapter. Packing uses the files tracked in git under each workspace package, the SDK documentation, resources and license notices obtained from the locked dependencies. New SDK source files must be tracked before packing.

## Update the starter replay

The recorded checkpoint covers 60 fixed steps in the bundled Meadowbrook scene. To update it after an intentional gameplay change, use the SDK example on a host with a wgpu adapter. It walks the player, speaks to the guide, records the checkpoint and renders the matching final game frame.

```sh
cargo run --locked -p engine_editor --example record_starter_replay -- tools/distribution/templates/Meadowbrook target/new-starter-session
```

Use a fresh session directory. Copy its `session_journal.jsonl`, `starting_save_redacted.json`, and the contents of its `comments/DBG-*/` directory into `tools/distribution/replay/`. Verify with `patina-studio --project tools/distribution/templates/Meadowbrook --verify-replay tools/distribution/replay` and review the scene, checkpoint and frame changes together.
