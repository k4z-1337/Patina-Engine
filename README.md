# Patina Engine

Patina is a general-purpose Rust game engine for Windows, macOS, Linux and the web, with Patina Studio as its desktop editor. The engine focuses on 2D games and pixel art. On main, creators can review project upgrades and recover interrupted changes. The next milestone is editing and playing a 3D scene in Studio. The same scene, script and game code runs on desktop or in a browser, using WebGPU with a WebGL2 fallback.

Patina is built for people and AI agents to work on the same project. You work in Studio, and an agent works through Patina's local MCP server. Map painting, Inspector edits and sprite placement go through the same validated, undoable scene commands in both. Material edits and export share their checks and code too, and an agent can dry-run scene, sprite, material and export changes before applying them. Several agents can share one live session, with one document and one undo history, through `patina-mcp --host` (below). Studio can also share its open map with agents on the same computer (below). An agent's edit then appears in Studio at once, under the agent's name, in Studio's own undo history. Ctrl+Z takes back Studio's own edits, and the **Undo history** drawer (**History** in the status bar) can undo any entry by its ID, as an agent can. Otherwise, neither Studio nor an agent saves over a map or script the other saved after it was opened; the save is refused and the unsaved edits are kept.

**Studio workspace on main, after Preview 2.** Launch Studio without arguments to [choose a project](docs/screenshots/studio-welcome.png) or try Meadowbrook and Firefly Crossing. **New project** starts with a playable map by default: a player spawn with the starter tiles and characters, ready for Play. Choose **Empty map** for a project with only your own art. Agents create the same project with MCP `project_create` and `"start": "playable"`. Choosing Meadowbrook or Firefly Crossing on Welcome asks for a folder and copies the template there as your own project, leaving the bundled template unchanged. Agents make the same copy with `project_create` and `"template": "meadowbrook"` or `"firefly_crossing"`. Every cold-launch Welcome starter, recipe, tutorial, **Tour**, **Empty map** and **Import LDtk level** choice also asks for a new or empty project folder before opening (matching MCP `project_create` with `"sample"` or `"project"`), `Esc` no longer dismisses Welcome without an open project, saving an unrooted CLI showcase carries the edited map, prefabs and scripts into a chosen project folder, and `patina-studio --project` refuses non-empty non-project folders like `patina-mcp --project` (opening existing or manifestless scene projects with a **Project upgrade** offer when needed, opening **Project upgrade** alone for mapless upgradeable or interrupted folders, and copying the Meadowbrook template only into a new or empty destination). The **First steps** button beside Play, or Help → **First steps checklist**, opens a seven-step checklist, from opening a map to playing it. It counts what you do in Studio and what a connected agent does over MCP, and the agent reads the same checklist from `viewport {}` as `display.studio.first_steps` (and as `display.first_steps` even when the shared map's tab is in the background, with passing authored `playtest_bot_run` journeys and stopped `debug_session` runs counting toward **Play and stop**). Scenes appear above the file browser. Use `Ctrl+Shift+F` to find a file and `Ctrl+Shift+E` to focus the tree. During Play, press `F9` to pause and open Comments, then press it again to resume.

Choose **Stats** for [frame timing and performance measurements](docs/screenshots/studio-performance.png). **Export log** saves a text report. Use **MCP** to start or stop sharing, see activity and copy a read-only command or server JSON. Agents join through a project folder. With a sample open and no project yet, **Save and share…** in that menu saves it as a project, then shares it. A connected agent can read the latest completed sample and log through `viewport {}` and match an export by `display.stats.frame_id`. Agents can preview and undo workspace changes, including grid, collision, entity bounds and gizmo visibility. Agents need both write and execute access to play, pause, resume or stop (and to step and interact in live Studio Play with `viewport` `{"play": {...}}` while keeping live debug-pin journals replayable).

These desktop captures use Linux software rendering. The downloads still include the [Preview 2 workspace](docs/screenshots/patina-studio-files-map.png).

![Meadowbrook in the Studio workspace with the scene list at left and the tile palette and layers at right](docs/screenshots/studio-workspace.png)

## Download Patina Studio

**[Download Preview 2](https://github.com/k4z-1337/Patina-Engine/releases/tag/v0.1.0-preview.2)** for Windows x86-64, macOS Apple Silicon or Linux x86-64. Choose your platform archive and its matching `.sha256` file. Each archive includes Studio, the engine SDK, the MCP server, project tools, the Meadowbrook and Firefly Crossing starters and players for web and same-OS desktop exports.

The [release workflow](tools/distribution/README.md#prepare-a-release) published this prerelease automatically on 18 December 2026 at 01:04 UTC after verifying the tag, commit and all six files. See [archive hashes and remaining device checks](STATUS.md#preview-2).

**[What’s new since Preview 1](CHANGELOG.md#010-preview2---2026-12-18)** — Export a game with scripts, explore the editable [Firefly Crossing](docs/isometric.md) map or build three games from empty folders with the [MCP recipes](docs/authoring-checks.md#build-three-games-from-empty-directories). Other additions include destruction, sprite animation, native Aseprite and layered PSD import, 2D rigging, spline terrain, shared Studio sessions, draft recovery and project upgrades.

Use matching versions of Studio and MCP. Back up older projects before upgrading. [Preview 1](https://github.com/k4z-1337/Patina-Engine/releases/tag/v0.1.0-preview.1) cannot open materials saved or upgraded in Preview 2. The SDK supports QUIC and WebTransport. Building a Rust game, the dedicated network server or additional examples requires the Rust toolchain.

**On main, after Preview 2.** [Project upgrades](docs/project-upgrades.md#how-an-upgrade-runs) show which files will change, their hashes and the space needed for backups and staging. Studio and MCP require a volume with working file locks, including for read-only access. They require recovery before opening a partially upgraded project. If the project folder goes missing, Studio keeps unsaved work in memory and skips autosaves until it reconnects. New projects still use the Preview 2 file formats.

When a project lock or upgrade error prevents `patina-mcp` from starting, the server exits with status 1 and writes one JSON diagnostic to stderr. It leaves stdout empty. Check the reported path and hint before retrying. The native upgrade library now uses `tempfile` for staging and, on Unix, `libc` to identify filesystem errors.

**Desktop graphics.** Studio tries Vulkan, Metal or Direct3D 12 first with wgpu's default device limits. On Windows and Linux, the window and headless capture can fall back to OpenGL. OpenGL uses wgpu's WebGL2 limits with the adapter's texture dimensions, so compute shaders and storage buffers are optional. Studio reports the bytes needed and the device limit if a PNG capture exceeds the readback buffer limit. Both fallback paths were tested on Linux with Mesa software rendering only. The startup log names the selected backend, and agents read it in `session_info.host_gpu` while Studio shares. Preview 1 predates this fallback.

## What you can make

- **Studio.** Paint tilemaps, place prefabs, import sprites and set up their animation states, author 2D materials and sound loops, and attach behaviours to characters. Projects open in a Files panel with tabs, a Problems list and crash recovery for unsaved maps and drafts. A project made with Preview 1 opens with an offer to upgrade it (File > Project upgrade…), with a report first, a backup and restore. The map shows point and spot lights glowing, and sprites and Aseprite tilemaps shaded by their 2D surface materials, including a material's tile selection, as exported games do, in edit and in Play; post-stage materials show only in the game so far. Play runs the scene inside Studio, where a debug pin saves a moment to inspect and replay, and the Comments dock verifies a pin's replay while Studio keeps running; agents can pin the same paused moment over MCP, and either side can move a pin to Trash, restore it, and undo or redo pin changes.
- **Scripting.** Behaviours are written in Patina's `.pscript` language. You can edit them as Cards or as Text, and they run in Studio's Play and in exported games. A script can shake the player's camera with one of the scene's named camera shakes, which Studio's Inspector and agents edit alike. Windowed Studio Play and exported games suppress those shakes when the OS or browser requests reduced motion. Scripts can [read text kept by the game menu](docs/design/SCRIPTING_DESIGN.md#scene-hosts) in desktop Studio Play and exported games. Delayed signals keep their values when a handler renames its parameters, including across hot reload and checkpoint recovery. Studio’s Script Problems tab and MCP’s `script_read` and `script_edit` warn that `@id` on a signal or handler has no effect (`PS0108`). The script can still run. Studio’s Problems panel and MCP’s `scene_validate` warn when a parameter name matches another parameter’s stable ID and show [which key to use](docs/design/SCRIPTING_DESIGN.md#parameter-overrides).
- **Menu sounds.** Map a caption cue to a project WAV or Ogg Vorbis file in the Inspector’s **Menu cue sounds** property. Over MCP, discover `menu_cue_sounds` with `scene_properties` and edit it with `transaction_apply`. The sound plays when the page appears in Studio Play or in a game exported with the matching player. Preview 1 predates this feature. [Set up a caption and its sound](docs/game-accessibility.md#menu-cue-sounds).
- **Export.** Export a scene from Studio (File > Export game…) or over MCP. Web exports work from any OS. Windows, macOS and Linux exports each need Studio running on that same OS. Export packages authored scenes — sprites, tilemaps (painted layers too, from the starter art or their own tileset image, as Studio draws them), scripts, point and spot lights (as glows; a spot lights only inside its cone), particles, audio, rigs, spline terrain, 2D rigid bodies and hinge joints, 2D destructibles, and the scene's game menu — into a prebuilt player. In the game, Esc or a gamepad's Start opens the game menu over the paused game; in Studio's Play, F1 does. Rigid bodies step in the game as in Studio's Play; a body or hinge the solver would drop is refused with the reason, and only scenes that use them carry the solver ([dynamics](docs/dynamics-spike.md#exported-games)). A scene feature the player cannot run yet, such as a cutscene timeline, is refused with the reason. From a source checkout, build the player first ([Sprite import & export](docs/sprite-import.md) has the commands). Games written in Rust build with Cargo.
- **2D runtime.** Fixed-tick collision, area streaming, positional audio, weather, particles and sprite lighting, plus optional navigation, [save slots](docs/save-slots.md) and in-game accessibility (`nav`, `save` and `accessibility` features). Games and `patina-save import` can tell whether the primary save or its backup blocked a write because it belongs to another game, uses a newer progress schema or uses an unsupported save format version.
- **Palette cycling for Rust games.** [`PaletteSlotCycle`](crates/engine_render/src/palette.rs) rotates a range of colors within one palette row on fixed ticks. Keep the original strip and call `apply_to_asset` with the current tick. Only changed colors trigger a palette refresh.
- **Destruction (built into Studio and MCP; the `destruction-2d` feature for Rust games, off by default).** Make 2D structures destructible, then check and preview them in Studio or over MCP. They break when a script hits them in Play and in exported games, and an agent can hit them in a debug session. 3D destruction is groundwork only, with no Studio or MCP surface yet.
- **3D rendering (optional `mesh3d` feature).** Binary glTF (`.glb`) models, PBR and cel-banded materials, directional cascaded shadows, point and spot lights, a sky dome and height fog. On main, after Preview 2, Rust games can switch between pixel art and native-resolution 3D, scale the render from 25% to 200% and request 4× anti-aliasing. Studio has no 3D view, and MCP has no 3D tools yet.
- **Agents.** Over MCP, an agent can create a project and edit scenes as transactions with dry-run, undo and save. It can import and place sprites, author materials and sound loops, read and edit a script's text and Cards as Studio's Script view does (with dry-run, undo and save), edit a prefab's name, category, thumbnail and component defaults as Studio's prefab tab does (with dry-run, undo and save), validate a scene, playtest it with a bot, drive a fixed-tick debug session, inspect crashes, export the game and upgrade a project made with an older Patina.

Rust games can [cross-fade between two palette rows](crates/engine_render/src/palette_fade.rs) over a fixed number of ticks. Keep an unchanged copy of the strip and pass it with the elapsed ticks to `PaletteRowFade::apply_to_asset`. Only the source row changes, including its alpha values. A duration of zero cuts straight to the destination colors.

Studio’s Problems list and MCP `scene_validate` report malformed `<track>.meta.json` files for sound emitters and menu cues. Export refuses the map until you fix or remove the optional file. A malformed file blocks the initial audio load and the game reports the path and parse error. A failed reload keeps the last good track and loop points. Desktop games pick up corrections automatically.

If a game rejects an audio reload, it logs the failure and keeps the last playable sound for the next cue. For resident clips, allow room for both versions in `AudioSettings::max_decoded_bytes` during reload. Unloading a clip clears its cache entry. Active voices keep their samples until playback ends.

Rust games can call [`index_from_reference_row`](crates/engine_render/src/reference_row.rs) to convert an RGBA sprite to an index image on the CPU. Put the original colors in palette row 0 (up to 256 columns). Each pixel must match all four bytes, including RGB under zero alpha. The first matching column wins. Use indexed PNGs when identical base colors need different alternate colors.

**Playable isometric maps.** Choose **Map → Game · Diamond isometric** and save. Studio Play, web and native exports use the same projection. Walk with the arrows or WASD. Sprites stay upright and sort at their feet. Imported sprite hitboxes follow the active animation frame. Try the editable [Firefly Crossing](docs/isometric.md) template. Older projects open top down and need a [map upgrade](docs/project-upgrades.md) before saving a projection. Rigs, spline terrain, destructible objects and active sprite masks require top-down play. Preview 1 does not include this feature.

![Firefly Crossing in the Linux game player. Pip stands by the creek with a plank bridge to the left and two villagers near the cottage.](docs/screenshots/firefly-crossing.png)

Use `scene.property.set` in MCP `transaction_apply` to set `game_projection` to `isometric_2_to_1` or `orthogonal`. The `viewport` tool accepts `{"pick":[-16,0]}` in projected world pixels and returns logical coordinates, tile cells per layer and an entity ID when you hit a sprite. [Build and inspect a map from an empty folder](docs/isometric.md#create-a-map-with-mcp).

For a temporary view, use **Map → Editor view only**, press **I** in Edit mode or launch with `--iso`. **Undo view change** and **Redo view change** leave the saved map alone. Each open map has a separate view history. Call MCP `viewport` with `{}` for both revisions and the command schema. Agents can preview, set, undo and redo the shared view even when its tab is in the background (and can focus a background shared map tab with `viewport.studio` `{"active_tab": true}` and undo back to the previous tab). The Layers panel's eyes and locks are view changes too: agents read them as `layers` and set them with `hidden_layers` and `locked_layers` while the map is the active tab, and a locked layer refuses an agent's tile edits as it refuses yours. Rust callers can [migrate from direct camera writes](CHANGELOG.md#studio-camera-access).

A [surface material](docs/material-authoring.md#select-tiles-for-a-surface-material) can shade one painted layer with its own tileset in Studio and in the exported game. Select `painted_map` in the Inspector or over MCP. Use the painted value minus one for an image cell, or `-1` for the whole layer. Imported layer offsets carry through to the game. Starter art is excluded. [Upgrade older maps and prefabs](docs/project-upgrades.md) before selecting this target or inheriting it in a prefab override. Older builds refuse schema 2.

**Unset** in the prefab tab and MCP `prefab_edit` with `op: "unset_field"` remove one stored field. This can repair a save blocked by an unknown field without removing its component. Undo restores the value. Prefab saves also check for changes to the file's exact bytes, including formatting. **Reload** (MCP `op: "reload"`) picks up the file without writing it. Undo brings back your edits. During the same session, Undo File Action also restores unsaved prefab edits when it brings a file back from Trash. If two files share a prefab ID, Studio and MCP use the last one in path order and name both paths, and refuse to open the other until it has a unique ID.

Rust games can use [`PaletteRowEffect`](crates/engine_render/src/row_effects.rs) to desaturate a palette row, flash it toward an RGB color or give it a solid silhouette. These CPU effects rewrite the current row and preserve every slot’s alpha. For a timed effect, start each frame from the original colors.

## Run from source

Install Rust 1.95 or later. Building native Studio, `patina-mcp` or the desktop download from source also requires a C toolchain for AWS-LC. This applies even when your game uses offline play. On Ubuntu or Debian, install the desktop build libraries first.

```sh
sudo apt-get install build-essential pkg-config libx11-dev libxi-dev libxcursor-dev libxrandr-dev libxkbcommon-dev libwayland-dev libasound2-dev libudev-dev
```

Run the overworld example, or start Studio, choose **Meadowbrook** on the Welcome screen and pick a folder for your copy.

```sh
cargo run --locked -p engine --example overworld
cargo run --locked -p engine_editor --bin patina-studio
```

**Recent projects** uses the usual Open Scene workflow for maps Studio still has open, even if the file is missing. For other missing files or folders, Studio leaves unsaved edits untouched and shows the path on the Welcome screen so you can choose **Locate…** or **Remove**.

To play the example in a browser, start the local web server and open the address it prints.

```sh
rustup target add wasm32-unknown-unknown
cargo xtask web-serve --example overworld --release
```

To export Meadowbrook from source, first [build the authored scene player](docs/sprite-import.md#place-art-and-publish-a-playable-scene) for the web or your desktop OS. Then open a copy of `tools/distribution/templates/Meadowbrook` in Studio and choose **File → Export game…**. The [Meadowbrook checks](docs/sprite-import.md#verify-meadowbrook) compare Studio and MCP exports and test the walk to Rowan and both conversations.

Studio and MCP show the same [export error codes](docs/sprite-import.md#export-issues), along with the affected entity or asset when known and a suggested fix.

To let an agent start a project in a new, empty directory, build the MCP server and have your MCP client launch it over stdio with an absolute project path. Leave out `--write` for a session that can only read and preview, and add `--execute` for bot playtests and debug sessions. Deleting an entity, moving a file or a debug pin to Trash, and applying or restoring a project upgrade are marked destructive. MCP clients see this as `destructiveHint`, and each result and audit entry names its tier. This is information and audit, not an extra permission: they still run under `--write`. A delete or Trash can be undone, and an upgrade can be restored from its backup. Pointed at a Preview 1 project, the server first offers only its upgrade, then opens the map.

```sh
cargo build --locked -p engine_mcp
target/debug/patina-mcp --stdio --project /absolute/path/to/my-patina-game --write
```

To let several agents work on one map together, start a host on the project and keep its standard input open. Each `--stdio` server started on the same project then joins the host instead of opening its own copy (a server started with `--save-archive` still opens its own). They edit the same document with one undo history. Undo takes back your own newest edit, and naming an entry from the history undoes another agent's. An entry that a later edit builds on is undone only together with that edit, and only when asked. An edit planned against an older revision is refused, naming who changed the map last and where the edit met that change (`conflict_path`). `session_info` lists who shares the map now and what each may do. The host needs `--write`; a client started without `--write` can only read. Closing the host's input stops it, and its clients are told the session has gone. The host uses a local socket on Linux and macOS and a named pipe on Windows that refuses remote clients. The host and client both prove they have the session token stored under your user account. The host opens no network port.

```sh
target/debug/patina-mcp --host --project /absolute/path/to/my-patina-game --write
```

Studio keeps [unapplied animator edits](docs/sprite-animator.md) with their map when you switch tabs. Attached agents can read them by map and entity with `unsaved_drafts`. Stop Play before saving these edits.

**Behaviors and libraries.** In Files, **+ New → New behavior…** names a Patina Script, chooses a starting template, and chooses whether it goes in the project's scripts or in a library. **New library…** creates a folder in `libraries/` with its first behavior. Right-click a library's folder for **New behavior here…**. **Built-in behaviors** lists the templates that come with Patina. They are locked so that updating Patina never changes your game; **Copy to project** gives you an editable copy. Agents use the same command: `project_file_edit` `create` with a `path` such as `libraries/village/shopkeeper` and a `template` id from `project_files.behavior_templates`. Undo works the same way from Studio and MCP.

`project_file_edit` can also save a new map without switching. Preview with `{"op":"new_scene","new_name":"North Bank","expected_revision":"0","dry_run":true}` using the current revision. For a starter map use `sample` with a `template` from `project_files.map_creation`. For LDtk use `import_ldtk` with a project-relative `.ldtk` path and an optional level identifier. Check the returned path before a writer repeats the request with `dry_run:false`. An occupied destination returns `scene_target_exists`. A sample reuses matching scripts and reports the conflicting script path with `companion_script_conflict` if the contents differ. Studio’s **Undo File Action** or MCP’s `op:"undo"` in the same session removes the new map and only the scripts it created. Close them first. Undo checks for changes, recovery copies and other script users.

Preview and apply list all companion `scripts` and split them into `created_scripts` and `reused_scripts`. If another map cannot be checked for references, Undo keeps the files and names the blocking map. Repair or restore it and retry Undo. Undo and rollback also try to remove empty folders created by that action. Pre-existing folders and folders with other files stay in place.

An agent can poll for map changes in Studio or a headless session. Call `session_info` with `{}` for a snapshot. For the next call, pass `events.epoch` as `epoch` and the decimal string `events.cursor` as `since`. Read `events.entries` in order and keep the new pair. The host retains the latest 16 committed map edits, undo, redo and document switches in memory. If `events.gap` is non-null, refresh the map from a new snapshot before continuing. Use the map’s `revision` for edits. [Polling and gaps](docs/adr/0014-shared-live-session-and-one-undo-history.md#polling-map-changes)

A writer can switch the session to another saved map in the same project. For a shared session, the writer must be the only attached agent. Read `session_info` for the current revision, then preview with `project_file_edit` and `{"op":"open","path":"scenes/north.scene.json","expected_revision":"0","dry_run":true}`, substituting your path and revision. A reader can also preview a different map as the only attached agent. Save outgoing edits, stop Play, finish gestures and release any lease before switching with `dry_run:false`. Wait for the open reply before sending more requests. Switching stops the MCP debugger and clears playtest and AI captures. Opening the previous map again returns to its history. A headless session keeps one return map and refuses a third.

A preview of a different map lists the state it would clear in `would_reset`. A switch reports `reset` and the destination history’s `origin`. Opening the previous map restores its original history ID.

Studio's **Share this map instead**, in the Undo history drawer or the MCP menu, switches sharing to the map you are viewing once all agents disconnect. Selecting a tab alone leaves sharing unchanged. A sole attached writer can also switch to another saved project map. Studio keeps the current view and reuses any open destination tab, including unsaved edits. A new destination opens in the background. Stop sharing to end this access.

A writer can reserve the one saved map shared by Studio or `patina-mcp --host`. Use **Acquire lease** in the Undo history drawer or call `session_lease` with `{"op":"acquire","dry_run":false}`. Everyone can still read and preview, and the person at Studio keeps their own view controls, Play and Stop. Other writers see `lease_held` with the holder and remaining time. Revisions and disk checks still apply. Editing an unleased map works as before.

The lease heartbeat requires local session handshake version 3. Update and restart the host (Studio or `patina-mcp --host`) and all `--stdio` bridges together. Older versions cannot join.

Read `session_info.lease` for the current holder and decimal `lease_id`. Pass that ID to `release` as the holder or to `break` as any writer. Breaking a lease is explicit, destructive and audited. It leaves the map free. Studio and the agent bridge renew every 10 seconds. While Studio answers a synchronous agent request, that work also keeps the person’s lease alive. Disconnect or 30 seconds without renewal frees the map without changing its contents or undo history. Release the lease before moving or replacing the map. To move the shared map or a folder containing it to Trash, stop sharing first. After a rename, join using the new map path and acquire a fresh lease.

The host can process heartbeats while one request waits for queue space or an answer credit. Keep reading replies and limit pipelining. A second blocked request can delay later heartbeats on the same stream. To stop a headless host, save changes and close the standard input of `patina-mcp --host`.

Read `session_info.host_activity` for the names and counters in Studio’s MCP menu. They remain available when another tab is active. Scene measurements appear in `viewport` only for the displayed map.

Studio can be the host instead. Start it with `--share`, or choose Share Map with Agents in the Command Palette (Ctrl+P), and each `--stdio` server started on the project joins the map open in Studio; the status bar then shows Shared. The Undo history drawer names the shared map and the agents with entries in it, can hide their entries to list only Studio's own, and shares or stops sharing with the same command. The agent's requests run on Studio's own map and history between frames, so its edits, undos and saves are Studio's too. An edit planned against a revision Studio's own edit replaced is refused, naming `studio`, and `session_info` reports `hosted_by: "studio"` and lists the person first among those sharing the map. The person's own drag, brush stroke or typing in an Inspector field stops, with a banner naming the agent, when it reaches what an agent changed after it began; the agent's change stays, and the drag or stroke goes on when the agent works elsewhere. A terrain stroke repaints the whole map, so any agent change stops it. The agent whose change stopped it is told so in `session_info.gesture_notices`, with the path and that its change was kept. Each connection sees only its latest 16 notices, with increasing IDs. They disappear on disconnect. Unsaved material and sprite-source edits are shared too: each side sees the other's and either can save them, and an agent cannot apply, undo or redo over changes the person has made in the Material Editor or a sprite editor but not applied. Studio's own Undo and Redo buttons also protect unapplied material text and sprite import settings, including pending hitboxes. Unsaved script edits are shared the same way: an agent's script edit is Studio's own unsaved draft, with one undo, and runs in Play at once if it compiles; the person's edits are the agent's. So are unsaved prefab edits, with one undo and one save. Unsaved sound loops are shared as well. In a hosted session, `sound_loop` with `op: "read"` returns `draft: true`. Use the path and returned revision for `set`, `undo`, `redo` or `save`. Both sides see edits immediately. Only Save writes the metadata file. Outside Studio, `set` still saves immediately and `undo` reverses the last save. An agent's file actions (create a script, rename, move, Trash, Undo File Action) run in Studio as its Files panel runs them, so the maps in other tabs and unsaved script drafts follow a rename, and renaming the shared map, by the agent or the person, takes the session with it; an agent cannot trash the shared map or anything open in a Studio tab. While Studio hosts, an agent cannot apply a project upgrade; it is told to ask the person. Studio's own upgrade waits until sharing stops. Only the person starts or stops sharing. Sharing stops when they choose that command again, close Studio, or no longer have that map open (another map in its place, or the map reloaded or discarded), and the agents are then told the session has gone. A project another program already holds for writing, such as a `patina-mcp --host`, cannot be shared. Studio uses the same local connection as the command-line host. A long export started by an agent holds Studio's window until it finishes.

**Agent playtests.** With a saved map open, MCP lists eight workflow tools by default. The write grant adds `scene_save` and the execute grant adds `playtest_bot_run`. Find a specialist through `tool_search` and ask `docs_search` for help from the running build. Review a named transaction by changed cell or property before committing. A failed validation or route requirement leaves the scene untouched.

[Play Meadowbrook and repair a blocked path](docs/authoring-checks.md) with `playtest_bot_run` and matching Studio and MCP executables. Check a saved scene at named ticks (and unsaved in-memory scene edits staged outside the project without writing to project files, plus Studio-parity default `sample.player_spawn` selection and `move_speed * tile_size` stepping in `debug_session`), compare a strip of up to four game images with the sampled state, save and reopen supported starter worlds, and replay the same inputs after Undo. `scene_validate` can check the peak CPU cost of a Studio Play step. Preview 2 includes both tools and the walkthrough in `sdk/docs/authoring-checks.md`.

[Build three small games from scratch](docs/authoring-checks.md#build-three-games-from-empty-directories) with the Preview 2 SDK recipe runner. Craft a lantern, guide a boat to either of two beacons or defeat Thorn Crown. Each example creates an editable project and checks its ending, save, reopen and restart. In Studio and the exported game, E or Space reaches a scripted actor within 1.85 tiles. A tie goes to the lower scene ID.

**On main**, Studio uses the exported game’s pivot for top-down starter sprites and leaves the ground visible between the hero’s feet. Preview 2 can show the hero one pixel farther left in Studio and adds a shadow strip there.

**Main adds three more games after Preview 2.** In [Beacon Steps](docs/authoring-checks.md#jump-between-piers-in-beacon-steps), jump across four piers and light the beacon for a mail boat. Add the Platformer component to an orthogonal map’s player spawn to tune gravity and jump speed in Studio or over MCP.

[River Watch](docs/authoring-checks.md#counter-the-sentry-in-river-watch) adds a top-down duel. Dodge onto the flowers and counter three sweeps to win the bell. A script can check the player’s tile with `patina.player_in_area` in Studio and both exported players.

[Firefly Crossing at Dusk](docs/authoring-checks.md#choose-a-lamp-in-firefly-crossing-at-dusk) turns the walking map into a short isometric RPG. Collect two lights in one jar, then decide whether to light the schoolchildren’s bridge or guide the harvest boat home.

[Check sprite art before saving](docs/sprite-import.md#check-a-sprite-against-an-art-brief) with the sprite importer. Declare the source, licence, style, palette and pivot. Inspect the returned contact sheet and diagnose changed bytes or off-palette pixels. People still review rights and style.

A reader attached to Studio can call [`game_frame`](docs/adr/0012-local-scene-command-transport.md#capture-studios-game-frame) with `{}` for a 640 × 360 PNG of the shared map, including unsaved edits. Studio captures the 320 × 180 game camera view at 2×. The reply names the revision, backend and adapter. Add `state:true` for the camera, actors and diagnostics from the same frame. Use `crop:[x,y,width,height]` to inspect a region. Standalone MCP returns `game_frame_unavailable`.

The [Studio sharing test](crates/engine_mcp/tests/cases/studio_session.rs) (Scenario A) runs a real MCP agent against a headless Studio session. It has passed in Linux and Windows CI. On macOS, the session attachment test and the MCP stdio suite that includes Scenario A have passed in CI. Manual checks on Windows and macOS remain open.

An agent sharing Studio can use `sound_loop` with `op: "reload"` to pick up external changes to a saved sound that Studio holds without an open tab. Pass the path and `expected_revision` from `read`. Preview with `dry_run: true` or commit with `--write`. Reload refuses unsaved edits and owned recovery copies. It leaves files untouched. [Undo and revision details](docs/design/studio-project-files.md#reloading-a-saved-loop).

Studio refuses Trash for a map or sound loop with unsaved edits; save or discard them first. An agent sharing Studio's map is refused with `file_has_unsaved_edits`, naming the `path` and `kind`, for a sound whose unsaved `sound_loop` edits are not open in a tab. Review them with `sound_loop` using `op: "read"`, then pass the path and the draft's `expected_revision` to `op: "save"` to keep them or `op: "discard"` to abandon them; `dry_run: true` previews either. A discard needs `--write` and is audited as destructive. It removes the shared draft and its own recovery copy and leaves the recording and saved metadata alone; reopening the unchanged sound during the session offers Undo in Studio or over MCP. A draft that is already saved and owns no recovery copy stays open with its Undo and Redo, and nothing is audited. If the recovery copy has changed or is inaccessible, the draft stays open, and Studio and MCP name the recovery path and how to retry. If another writer takes the recovery path during discard, [check both the reported file and the original path](docs/design/studio-project-files.md#unsaved-work-and-trash) before retrying. During the same session, Undo File Action in Studio or over MCP restores a trashed script's unsaved text and undo history. Saving still checks for edits made by another program.

```sh
cargo run --locked -p engine_editor --bin patina-studio -- --project /absolute/path/to/my-patina-game --share
```

A few more examples show particular features:

```sh
cargo run --locked -p engine --example navigation_town --features nav            # weighted pathfinding
cargo run --locked -p engine --example aseprite_desk --features aseprite-native    # native Aseprite files
cargo run --locked -p engine --example puppet_workshop                           # 2D skeletal rigging
cargo run --locked -p engine --example rolling_ridge                             # spline terrain
cargo run --locked -p engine --example breaking_wall --features destruction-2d     # destruction
cargo run --locked -p engine --example coop_relay --features net                 # co-op replication over a simulated network
cargo run --locked -p engine --example first_light_3d --features mesh3d          # 3D rendering
```

On main, run the last command to compare the same courtyard at three
settings. Press **R** to cycle through 320×180 pixel art, native
resolution and native with 4× MSAA. Unsupported devices use one sample and
report the reason in the log. In native mode, **T** cycles through 100%,
50% and 150% render scale. **O** toggles the sun sprite and **G** toggles
the colour grade. On desktop, add `-- --native` or `-- --native4` to start
in either native mode.

## New renderer crates (in progress, not yet wired in)

The Preview 2 SDK includes the source for two standalone graphics crates. They use WebGPU first and support a WebGL2 fallback. Patina’s current renderer, Studio and MCP do not yet use them. Preview 1 predates both crates.

- [`engine_gpu`](crates/engine_gpu/README.md): the GPU device layer, with shader tiers, resource handles, frame capture and a frame profiler (GPU timestamps are opt-in).
- [`engine_gpu_3d`](crates/engine_gpu_3d/README.md): a clustered forward 3D renderer with PBR materials, shadows, `.glb` import, skinning and post-processing.

Each has offscreen proofs you can run:

```sh
cargo run --locked -p engine_gpu --example lean_proof
cargo run --locked -p engine_gpu_3d --example forward_plus_3d
```

`engine_render` stays Patina's 2D renderer. A duplicate lean 2D renderer, `engine_gpu_2d`, was removed after the [renderer comparison](docs/renderer-head-to-head.md) found it behind `engine_render` on correctness and capability, with speed inconclusive. Its two good ideas, many-texture batching and device-loss recovery, were ported first. The comparison is kept as a historical record. `tools/render_bench` now benchmarks `engine_render` alone, and CI builds its package for Windows and Linux. In an earlier Windows 11 build, DX12 and Vulkan on an RTX 5080 produced matching offscreen captures for ten scenes. In the 100,000-sprite scene, p95 frame intervals exceeded 16.67 ms on both backends. See the [offscreen measurements](STATUS.md#windows-2d-renderer-measurements) for the hardware, scene sizes and timing method.

The 2D renderer rebuilds itself after a GPU device loss. After a forced loss, Chromium WebGPU drew the same frame again and kept responding to input. WebGL2 remains the browser fallback and needs a page reload after a context loss. Embedders that draw into their own targets replace those targets, and any overlay, on the new device.

Native adapters that grant non-uniform texture indexing and 256 bindings draw plain sprite runs in one draw per uninterrupted range, with the same pixels. The 256-texture scene used binding arrays on the RTX 5080 under DX12 and Vulkan. The direct pixel comparison against forced bounded mode used software rendering. Larger image sets, indexed, masked, glyph and material sprites, and WebGPU and WebGL2 keep one draw per texture run, and the table size does not limit how many images a scene uses. See the [measurements and recovery checks](docs/renderer-head-to-head.md#renderer-ports).

## Project guides

- The [build plan](docs/build-plan.md) describes how to verify a complete 2D game and which work comes later. See [project status](STATUS.md) for tested builds and [the changelog](CHANGELOG.md) for release contents.
- [Build and verify the combined Studio and SDK download](tools/distribution/README.md). Preview 2 keeps Studio at the top level, command-line tools in `tools/` and the playable Overworld example in `examples/`. Copy Meadowbrook or Firefly Crossing from `templates/` to start a project. The SDK has separate copies for its tests. Preview 1 uses the older flat layout.
- Choose runtime crates and features, or inspect the frame lifecycle. [Architecture](ARCHITECTURE.md)
- Import PNG, native Aseprite, and layered PSD sprites with hitboxes, particles, audio and unified export. [Sprite import & export](docs/sprite-import.md)
- Rig 2D skeletal characters (FK, 2-bone IK, skinning, sprite swaps) and sculpt 2D spline terrain. [2D rigging](docs/rig2d.md) · [Spline terrain](docs/spline-terrain.md)
- Build co-op, rollback, lockstep, or dedicated-server multiplayer with Patina's built-in QUIC TLS 1.3, WebTransport, and WebSocket fallback — or plug in your own transport, authentication and server simulation through public hooks, no fork required. [Networking](docs/networking.md). Dedicated servers keep replay history across small edits to large worlds; journals with such edits are version 4. A [Linux loopback check](docs/networking.md#checking-quic-resume-on-linux-loopback) measures reconnects, player identity and replay after a 15-second outage.
  Native QUIC prefers hybrid X25519 + ML-KEM-768 key exchange and accepts X25519-only peers. Development certificates still use classical ECDSA signatures. Browsers choose their own TLS groups. `tools/net_verify/netem_soak.sh` prints the [offline soak plan](docs/netem-soak.md) by default.
  The built-in server also keeps replay history when replacing one world entity shifts many others in the checkpoint. The two patches must fit within the existing 64 KiB tick budget.
  The dedicated host [reports missing replay ticks](docs/networking.md#replay-coverage-and-recovery), keeps one earlier segment and resumes recording when a complete checkpoint fits again. `patina-net-server` warns when exporting a partial replay. An empty, paused or stale recording causes export to fail without replacing the existing file.
  The standalone server can [admit listed players](docs/networking.md#standalone-server-tickets) with `--ticket-file PATH` over QUIC or WebTransport. Without it, the local development server accepts every ticket.
- Open [Play x2](docs/networking.md#two-player-movement-sandbox) in Studio to move two built-in avatars in separate windows. MCP can drive the same local simulation headlessly. Authored maps still use single-player Play, and the windows have been checked on Linux only.
- [Reconnecting players](docs/networking.md#repeated-admissions-in-the-built-in-simulation) get avatars inside the snapshot bounds, even after many rejoins. The built-in host preserves existing world entities and can still verify older recordings.
- Play [Beacon Pair](docs/networking.md#beacon-pair) in two browser windows against a local dedicated server. Move both robots onto their pads to light the beacon.
- Make structures that break, crumble and settle. [Destruction](docs/destruction.md)
- Connect an agent to the local MCP server: tools, permissions, transactions and undo. [Command interface](docs/adr/0012-local-scene-command-transport.md)
- Capture a local Rust panic and replay the last completed fixed tick. [Crash replay](docs/crash-replay.md)
- Author translated menus, map labels and dialogue. [Localization](docs/LOCALIZATION.md)
- See supported platforms, test coverage and measured web download sizes. [Status](STATUS.md)
- Follow active development and contribute. [Roadmap](TODO.md) · [Contributor guide](CONTRIBUTING.md)

Patina is available under either the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE).
