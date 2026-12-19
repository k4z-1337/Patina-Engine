# Patina Studio and Engine SDK

Extract the entire archive into a writable folder. Open **Patina Studio.app** on macOS, **patina-studio.exe** on Windows, or **patina-studio** on Linux. Apple Silicon builds use a local ad-hoc signature. macOS may ask you to approve the app under Privacy & Security on first launch. The Studio binary and the bundled **examples/overworld** game run without installing Rust. The version of this download is in `VERSION`.

## Open and play the starter project

For a diamond map, copy `templates/FireflyCrossing` and run `./patina-studio --project MyCrossing` with your copy's path. Select **Play** and hold **Right** to walk behind Wren and in front of Bram. Follow the [isometric map guide](sdk/docs/isometric.md) to edit the bridge or build your own scene in MCP. The recorded walk below uses Meadowbrook.

You can also start Studio with no arguments and choose Meadowbrook or Firefly Crossing on the Welcome screen. Studio asks for a new or empty folder and copies the template there, leaving `templates/` unchanged.

Copy `templates/Meadowbrook` to a working directory. From the extracted bundle folder run the command below, replacing the project path with your copy. On Windows PowerShell use `.\patina-studio.exe` in place of `./patina-studio`.

```sh
./patina-studio --project templates/Meadowbrook
```

Select **Play** in Studio to explore the map. Stop play mode to edit the map and its talking character. The scene and the character’s script live in `scenes/` and `behaviors/` inside the project. The following command replays the three-second walk and conversation against an unmodified starter.

```sh
./patina-studio --project templates/Meadowbrook --verify-replay examples/starter-replay
```

## Export your own sprite scene

You can export Meadowbrook directly with its painted map and guide script. Stop Play and save your edits, including any script drafts. To start your own game instead, choose **File → New project**. Keep **Playable map** to begin with a player spawn and the starter tiles and characters, then press **Play**. Or choose **Empty map**, drop a PNG, native Aseprite, or layered PSD file onto the Studio map, then choose **Save and place sprite on canvas**. Save the map with **Ctrl+S**.

Choose **File → Export game…** to pick **Web**, **Windows**, **macOS**, or **Linux**. Web builds from any OS (serve the displayed folder over HTTP to play). Native desktop builds produce a standalone executable/app bundle plus packaged `assets/` on their matching host OS; other desktop targets appear disabled with a plain host-OS message. Both paths use the included players and work without installing Rust. Use the arrow keys or WASD to move. In Meadowbrook, walk up to the guide and press **E** or **Space** to talk. In a sprite scene, Tab selects the next actor. The SDK guide covers tilemaps, clip editing, hitboxes, source reimport and command-line export. [Sprite import and export](sdk/docs/sprite-import.md)

## Build and export a Rust game

The full Rust workspace is in `sdk/`. The `examples/overworld` executable is a standalone 2D example. Its Rust source and editable LDtk map are in `sdk/crates/engine/examples/`, alongside examples of sprites, lighting, UI and audio. Install Rust with rustup (see the minimum version in `sdk/Cargo.toml`). Native compilation also requires the system compiler and development libraries listed in `sdk/README.md`. Cargo downloads the locked dependencies on the first build.

This command rebuilds and starts the native Overworld game.

```sh
cargo run --locked --manifest-path sdk/Cargo.toml -p engine --example overworld --release
```

To export a game for the web, run these commands from the bundle folder. On Windows use `.\tools\patina-build.exe`.

```sh
rustup target add wasm32-unknown-unknown
./tools/patina-build web-build --example overworld --release
./tools/patina-build web-serve --example overworld --release --port 8080
```

Open the local URL printed by the server. Publish the generated `sdk/target/web-dist/overworld/` directory on any static web server. If you configure a different Cargo target directory, look for `web-dist/overworld/` there.

On Windows PowerShell, use `.\tools\patina-mcp.exe` for the MCP commands below. For local automation, start the bundled stdio MCP server with `./tools/patina-mcp --stdio --project templates/Meadowbrook --scene scenes/meadowbrook.scene.json`. Supply `--write` for an authoring session that can save edits.

To check the starter’s web export without writing files, run `./tools/patina-mcp --batch --project templates/Meadowbrook` from the bundle folder with this JSON on standard input. The plan lists the script, tile layers and player availability.

```json
[{"name":"scene_export","arguments":{"expected_revision":"0","target":"web","dry_run":true}}]
```

The build tool also provides `atlas-pack` for offline PNG atlas packing and `size-report` for web size checks. Use `tools/patina-proxy-fit` to validate sprite lighting sidecars. Keep `tools/patina-debug-capture` in place for debugger video. On macOS it links to the signed helper inside the Studio app. Video encoding additionally requires FFmpeg on PATH.

## Reference and licenses

Read [Architecture](sdk/ARCHITECTURE.md) for the runtime design. Version changes are in `sdk/CHANGELOG.md`. Patina is available under the MIT or Apache 2.0 license. The accompanying `third-party/` directory contains dependency notices. Font notices are in `sdk/docs/studio-design/fonts/`.

The release’s adjacent `.sha256` file contains the SHA-256 and filename of your archive. Compare it to `sha256sum <archive>` on Linux, `shasum -a 256 <archive>` on macOS, or `Get-FileHash <archive> -Algorithm SHA256` in PowerShell.

Use `tools/patina-save` to inspect and transfer versioned save slots. The [save guide](sdk/docs/save-slots.md) describes native and browser storage. The SDK includes the [Studio design](sdk/docs/design/EDITOR_DESIGN.md), [scripting reference](sdk/docs/design/SCRIPTING_DESIGN.md), [2D rigging guide](sdk/docs/rig2d.md), [spline terrain guide](sdk/docs/spline-terrain.md), and [networking guide](sdk/docs/networking.md).
