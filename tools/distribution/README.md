# Patina release bundles

The workflow builds one archive each for Windows x86-64, Linux x86-64 and macOS Apple Silicon. Each contains Patina Studio, MCP, the editor video helper, the export and light-proxy tools, a playable native game, the Meadowbrook and Firefly Crossing templates, a recorded play session, the SDK workspace, license notices and a quickstart.

These packaging and release instructions require a Git checkout. The bundled SDK includes this guide for reference and omits the packaging scripts. To use an extracted download, follow the README at the top of the archive.

## Prepare a release

Preview 2 uses `v0.1.0-preview.2` and the workspace stays at `0.1.0`. See [release status](../../STATUS.md#preview-2), [release notes](../../CHANGELOG.md#010-preview2---2026-12-18) and [Preview 2 downloads](https://github.com/k4z-1337/Patina-Engine/releases/tag/v0.1.0-preview.2).

For a new release, match the workspace version in `Cargo.toml` and add a `## [version]` section to `CHANGELOG.md`. A prerelease can use the base workspace version and fall back to nonempty `[Unreleased]` notes. Only a generated development build can proceed without release notes. The release guard refuses to draft development builds.

A manual **Patina download** run uses the version you enter even on a tag reference. Leaving the field blank makes a numbered snapshot (`v0.1.0-dev.<run number>`), as does a push to main. Only a tag push takes its version from the tag. A manual run cannot create a draft.

Each native job uploads its archive, downloads it by ID, checks its SHA-256, extracts it, replays the starter and exports a WebAssembly game using the extracted SDK. Linux additionally renders a Studio frame in software.

After all three platforms pass, the checksums job expects exactly three archives and their matching sidecars. It verifies the names and bytes, then reports the archive hashes in the job summary. The separate Actions download ZIP has its own digest. To repeat the check offline, extract each artifact into its own `bundles/patina-<platform>/` directory and run `python3 tools/distribution/bundle.py checksums --tag v0.1.0-preview.2 --artifacts bundles`. For a numbered build, replace `--tag v0.1.0-preview.2` with `--dev-run` and the run number.

After all required checks pass and tagging is approved, push the new `v*` tag at the verified commit. **A tag push publishes automatically after verification.** The workflow rebuilds the downloads and creates or resumes a draft. Only the final job has write permission. Main pushes, manual builds, tag deletions and forced updates cannot publish.

The guard checks any existing files and sends the selected `tag_name` and full commit SHA when updating a draft. [Omitting the tag on a draft update can clear its association](https://github.com/cli/cli/pull/5422#issuecomment-1095153700). A published release, multiple matches or unexpected files block the update. For Preview 2 the guard can also reconnect the empty automation-created draft if it lost its tag and still has the expected title, notes and prerelease setting.

The workflow uses the guard in the tagged commit. In this revision the guard checks the returned draft flag, tag and release ID. It verifies the metadata in a fresh listing before upload and again after checking all six uploaded files. If a listing omits the draft, still shows the exact previous metadata or lacks completed uploads, the guard checks again after 1, 2, 4 and 8 seconds. It never repeats a write. A conflicting release ID, publication, unexpected edit, incorrect checksum or API error stops verification immediately. If the first check fails, the job has uploaded no release assets. Inspect the selected tag and any existing files while signed in.

Immediately before publication the guard confirms all six uploaded file names, sizes and digests, the draft metadata and the tag’s resolved commit. It publishes that verified ID once, keeping the full target SHA and marking preview versions as prereleases. If the final request fails, inspect the public release and job result before any further action. A failed response can follow a successful write.

Verify published downloads against that tag run’s checksum summary. The Releases API lists six uploaded files in `assets`. GitHub also provides source archives in `zipball_url` and `tarball_url`, for eight downloads in total.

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
python3 tools/distribution/bundle.py pack --tag v0.1.0-preview.2 --binary-dir target/release --out target/downloads
python3 tools/distribution/bundle.py verify --tag v0.1.0-preview.2 --archives target/downloads --scratch target/download-test
```

Use an absolute `CARGO_TARGET_DIR` to share an existing Cargo build cache while verifying the extracted SDK. Add `--render` on a host with a working wgpu adapter. Packing uses the files tracked in git under each workspace package, the SDK documentation, resources and license notices obtained from the locked dependencies. New SDK source files must be tracked before packing.

## Update the starter replay

The recorded checkpoint covers 60 fixed steps in the bundled Meadowbrook scene. To update it after an intentional gameplay change, use the SDK example on a host with a wgpu adapter. It walks the player, speaks to the guide, records the checkpoint and renders the matching final game frame.

```sh
cargo run --locked -p engine_editor --example record_starter_replay -- tools/distribution/templates/Meadowbrook target/new-starter-session
```

Use a fresh session directory. Copy its `session_journal.jsonl`, `starting_save_redacted.json`, and the contents of its `comments/DBG-*/` directory into `tools/distribution/replay/`. Verify with `patina-studio --project tools/distribution/templates/Meadowbrook --verify-replay tools/distribution/replay` and review the scene, checkpoint and frame changes together.
