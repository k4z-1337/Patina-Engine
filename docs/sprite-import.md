# Import a sprite

Open a project in Patina Studio. Drop a native Aseprite file, a layered Adobe PSD file (`.psd`), a PNG sheet, or a set of PNG/PSD frame images into the Studio window. **Source import** opens an editable preview. An exported Aseprite PNG with its adjacent JSON uses the existing **Exported PNG + JSON** importer.

**Native Aseprite.** Choose merged output, independent layers or selected layer keys. Set trim, atlas padding and pixels per unit. The drop wizard uses the runtime decoder and atlas packer. Expand **Import JSON** for slice-based pivots, per-frame local or canvas-space positioning and custom pivot coordinates. Animation names, directions, repeat counts, timings and events come from the authored file. See the [native import example](../crates/engine/examples/aseprite_desk/README.md).

**PNG sheets.** Choose **Grid sheet** and set either cell size or column/row counts. Set margins, spacing and the first-cell offset, then **Preview import**. **Picked rectangles** supports named rectangles at arbitrary source coordinates. For individual PNGs, file order determines the default animation.

**Layered PSD import.** Drop an 8-bit RGB/RGBA or Grayscale Adobe `.psd` (v1, Raw or PackBits RLE) directly into Studio or stage it with MCP `sprite_import_stage`. Patina preserves Photoshop folder groups (`Armor/Helmet`), Unicode `luni` layer names, inherited group visibility, opacity, and blend modes (`normal`, `multiply`, `screen`, `overlay`, `darken`, `lighten`, `linear_dodge`, `difference`). In **Individual frames**, **Grid sheet**, or **Picked rectangles** mode, each `.psd` source composites visible layers (excluding hidden guide layers by default) or any chosen `psd: { include_hidden, layers }` subset — and one `.psd` file may be referenced multiple times with distinct layer combinations. Switch **Sprite layout** to **PSD layers as frames** (`layout: { kind: "psd_layers", source, include_hidden, layers }`) to extract each matching pixel layer at full canvas registration as an individual frame (`<source>@<layer_key>`) for animation clips, equipment swaps, and collision hitboxes. Studio’s GPU viewport, `SpriteAnimationPlugin` (`sync_scene_recipes`), and unified Web + Desktop exports (`scene_export`) decode, hot-reload, and bundle `.psd` sources directly with zero manual PNG flattening. Run `cargo run -p engine --example psd_atelier --features "sprite-import,render,input"` to exercise live layer toggling and per-layer clips natively or in Chromium WebGPU/WebGL2.

**Size limits.** PNG sources and packed PNG/PSD atlases may be up to 4096 px on a side, the WebGPU and desktop budget; layered PSD documents stay within 2048 px because every layer is decoded. An atlas that fits within 2048 × 2048 is always packed within it, so it draws on every backend. A larger page carries `webgl2_fallback_exceeded: true` and a note in `warnings` in the MCP preview, and Studio shows the same note above the preview: it draws with WebGPU and on desktop, but a browser on the WebGL2 fallback whose texture limit is smaller skips that sprite with a logged warning. Native Aseprite pages are reported the same way.

**Animation clips.** Add a clip, choose its stable ID and display name, then click the source cells in playback order and choose **Append selected frame**. Use **Earlier** and **Later** to reorder a pick or replace its duration. A duration of zero in this control inherits the recipe default. The timeline supports repeated source frames, independent per-pick pivots and event names. The preview plays the cooked frames, timing, direction and repeat count. The JSON editor exposes the whole versioned recipe.

**Collision hitboxes.** Expand **Collision hitboxes** under the sprite preview to author per-frame or per-clip solid and sensor rectangles in untrimmed source-frame pixel coordinates. Pause and step frames with **Prev frame** / **Next frame**, switch between **Frame** and **Clip** scope, drag directly on the preview canvas to draw a rectangle, or adjust exact `x`, `y`, `w`, `h` and **Sensor** values. A frame override takes precedence over its clip fallback; **Suppress clip on frame** stores an explicit empty frame list `[]` to disable clip hitboxes on that frame, and **Inherit clip** removes the frame override. Every edit uses the same undoable command history as MCP (`sprite_import_edit` with `op: "set_hitboxes"`). At runtime, `SpriteAnimationPlugin` mirrors active hitboxes into `ColliderParts2d` (respecting trim, pivots, flips and hot reload) so `Physics2dPlugin` blocks characters, fires `SensorEvent2d` and answers `CollisionWorld2d` raycast/overlap queries with stable `ColliderId::Part` identifiers.

**Sorting groups and sprite masks.** Add the reflected components `engine.render_layer`, `engine.ysort`, `engine.sorting_group`, `engine.sprite_mask`, and `engine.sprite_mask_interaction` in Studio's Inspector or via generic MCP `transaction_apply` (`component.set` / `component.remove`) and `schema_describe`. A `SortingGroup` keeps either a `Parent` hierarchy (`group_id: 0`) or flat scene entities sharing a non-zero `group_id` atomic against outside Y-sorted sprites while preserving internal sort order. A `SpriteMask` writes its sprite's alpha cutout (`alpha > alpha_cutoff`, RGBA or indexed palette) to one of eight independent hardware stencil channels (`0..=7`), and `SpriteMaskInteraction` (`none`, `visible_inside_mask`, `visible_outside_mask`) clips unlit and lit 2D sprites against that channel on Vulkan, Mesa GL, WebGPU, and WebGL2. Scenes using these components export cleanly to standalone Web and desktop builds. Run `cargo run -p engine --example sprite_masks` to inspect both features interactively.

**Save sprite** writes original inputs and import settings together in a new `sprites/<name>/` folder. Native sources already in the project use a `.import.json` sidecar beside the source. A PNG recipe uses `.sprite.json` and references project-relative source PNGs. **Undo import** and **Redo import** operate on the current draft. Save to persist that revision. Undoing initial creation can remove the import’s folder only while its files still match the verified originals. External modifications or added files stop that removal. **Reimport source** previews current project source media with the settings in the wizard. Source moves require updating the corresponding recipe path. Stable PNG frame IDs survive a path change that preserves the source ID.

Select an entity in the scene and use **Assign clip to selected entity** after saving the asset. The scene stores the asset path, sheet key and clip key in `engine.sprite_source`. Undoing the scene transaction removes or restores all three fields together.

## Automate the same operations

Start the local Patina MCP host on your project. A writer can use the following sequence. All revision and entity identifiers travel as decimal strings.

1. Call `sprite_import_schema` with `{"format":"png"}` or `{"format":"native"}` to discover the full settings schema.
2. Call `sprite_import_stage` with `{"name":"pilot","paths":["art/idle.png","art/step.png"]}`. It returns a proposed asset path, settings, source digest, frames and clips. The project is first written by **persist**. To edit an existing asset, call `sprite_import_read` with its logical `source`.
3. Call `sprite_import_edit` with `source`, `expected_revision`, `dry_run:true` and `edit:{"op":"replace","definition":...}`. Other edits are `set_clip`, `remove_clip` and `set_hitboxes` (`{"op":"set_hitboxes","scope":"frame"|"clip","key":"...","rectangles":[...] | null}`). Review the source digest, atlas pixel hashes, frame IDs and durations. Commit the same request with `dry_run:false`. Providing `expected_source_digest` rejects a commit if a source changed since preview.
4. Call `sprite_import_history` with the new revision and `operation:"persist"`. The same tool accepts `undo` and `redo`. A changed sidecar or mismatched verified source prevents a stale save.
5. Call `sprite_reimport` to inspect current media and settings. Use `offset` and `limit` for long frame, clip or layer lists. Call `sprite_bind` with `source`, `sheet`, `clip`, `entity`, the scene’s `expected_revision` and `dry_run`. `scene_save` persists a committed scene binding.

`unsaved_drafts` (read tier) lists every sprite source the session has staged or edited and not persisted, with its revision and current import settings. Studio's sprite author keeps its drafts in the same store (`engine_sprite::project::SpriteDrafts`, held by `StudioState::sprite_drafts`), and Studio's unsaved-changes prompt reads, saves and discards them through `StudioState::unsaved_drafts`, `save_unsaved_drafts` and `discard_unsaved_drafts`. A standalone MCP session lists its own drafts. An agent attached to Studio shares Studio's drafts. Both Studio and attached agents refuse import Undo and Redo while settings are unapplied. This protects hitboxes drawn on top of pending settings too. **Preview import** leaves the draft pending. Choose **Apply settings** before using history.

In Rust, native authoring tools can enable `engine_sprite/import-authoring` and use `engine_sprite::project::SpriteDocument`. Both Studio and MCP use this API. The playable engine uses `aseprite-native` or `sprite-import` and the scene source descriptor. [PNG recipe schema](../crates/engine_sprite_import/src/recipe.schema.json) · [Upstream Aseprite fixture provenance](../testdata/aseprite/README.md)

## Check a sprite against an art brief

You can supply an optional `manifest` to `sprite_import_stage`,
`sprite_import_edit` and `sprite_reimport`. Request `sprite_import_schema`
with `{"format":"manifest"}` to discover the fields. Keep the brief with
your source artwork and pass it again when checking edits. It stays outside
the saved sprite definition.

For example, copy `testdata/aseprite/basic-16x16.png` and its licence from
the SDK into a new project as source art. Send this to `sprite_import_stage`.

```json
{
  "name":"token",
  "paths":["basic-16x16.png"],
  "manifest":{
    "style":"Three-color 16 px pixel art",
    "images":[{
      "name":"basic-16x16.png",
      "provider":"Alpine Alpaca Games",
      "provenance":"Asset-Hoard/ah-asefile 43b15fa3f535f012c9316c879b54e522f768a7d2 tests/data/basic-16x16.png",
      "license":"MIT",
      "sha256":"61ce34f37041e860fd3152a54a8548b2f59f92fba55d4c21625455d871235735",
      "size":[16,16]
    }],
    "palette":["#00396D","#134C4C","#EA323C"],
    "pivot":[8,16]
  }
}
```

Inspect `art_review.contact_sheet` and the PNG in the second content block.
Check the frame order, silhouette and pivot against the brief. The importer
verifies source identity, dimensions, visible palette and pivots including
trimmed frames. The provider, provenance, licence and style are declarations
for review. A person still checks the rights and art direction.

Use the staged `source` and `definition` in `sprite_import_edit`. Supply the
same manifest, the current revision and `preview.source_digest` as
`expected_source_digest`. Preview the replacement before applying it. Persist
through `sprite_import_history`. If a source changes, inspect the actual art
and correct the declaration before retrying. A failed review preserves the
draft and its history.

Limits are 16 images, 256 distinct RGB swatches and 32 KiB of manifest JSON.
A sheet fits 32 frames, 1,024 pixels per side and 262,144 pixels total.
Review smaller groups if the frame sheet would exceed these bounds.

## Place art and publish a playable scene

Drop a sprite on the map, choose its sheet and clip, and click **Save and place sprite on canvas**. The position fields show world coordinates at the drop. Studio selects the new entity. Scene Undo and Redo remove and restore that placement with its original ID. Import Undo and Redo control the asset settings separately. Play mode animates the selected clips. The viewport reloads changed project sources and keeps the last good pixels if a replacement cannot be decoded.

For native Aseprite tile layers, expand **Tile Set import**, select a frame and inspect its grids and cells. **Save and place tilemap on canvas** uses the tilemap renderer’s authored layer positions, embedded atlases and visibility settings. External tile documents must be declared by the source and present at their relative project paths. The inspector reports unsupported geometry or missing tileset data.

Choose **File → Export game…**. Studio opens the unified export window listing **Web**, **Windows**, **macOS**, and **Linux**. When it opens, and whenever the target or scene changes, it checks the scene in the background and shows what the export will hold (entities, painted tile layers, scripts, asset files and size) or what stops it; **Export** stays disabled until the check passes, and the export itself runs in the background so Studio stays responsive. Web builds from any OS (`exports/web-…/` — serve locally over HTTP or upload to a static web host). Native desktop targets build on their matching host OS into a standalone directory (`exports/linux-…/`, `exports/windows-…/`, or a `*.app` bundle in `exports/macos-…/`) containing the player executable and packaged `assets/`; other desktop targets remain visible and disabled with a plain host-OS explanation. The packaged SDK includes both the web player and the host native player (`player/patina-player`). In a source checkout, build them with `cargo xtask web-build --example authored_scene` and `cargo build -p engine --example authored_scene --features "scene aseprite-native sprite-import input tilemap animator script text materials accessibility" --release`. The player opens on the first placed sprite. Use **WASD** or the **arrow keys** to move it, and **Tab** to select and center the next actor. This player renders imported sprite animations, native Aseprite tilemaps, and painted tile layers as Studio draws them: from the starter art, or from a layer's own tileset image (Set tileset), which the export carries under its project path; a painted tile outside that image is refused and loads authored hitboxes into `ColliderParts2d`. An actor with solid hitboxes or a solid collider moves through `Physics2dPlugin` (`engine_sprite::drive_actor`), so solid tiles, colliders and other actors' solid hitboxes stop it and it slides along them; an actor with neither moves freely. Tile layers painted with Studio's starter palette export too: the game draws them from the same starter art Studio shows (written to `assets/patina/starter_atlas.png`, with dirt paths and tall grass blended the same way), and the Collision layer blocks movement as it does in Play mode. Starter actors export too: the first player spawn becomes the player (drawn from the starter art, walking at its `move_speed` with the arrow keys or WASD, stopped by the Collision layer and by solid props), characters walk their Play-mode patrols, props draw from the starter art, and the camera follows the player inside the painted map. A character's `look` field picks its starter art. Scripts export too: export compiles every attached `.pscript` with the same compiler Studio uses and refuses with the file and line of the first error, then ships the sources in `scene.json`; the game runs them on Play mode's 20 Hz tick, **E** or **Space** talks to the nearest scripted entity within 1.85 tiles (a hint shows when one is in reach), and `say` lines appear in a banner at the bottom of the view. Export reads scripts from disk, so save drafts in the Script Workspace first. The bundled Meadowbrook starter exports and plays this way. In games, scripts' `say` lines, tweens, destructible hits and camera shakes are played; what a game cannot play is reported (below). Authored colliders (`engine.collider2d`) export and block the player; on a starter prop or player spawn an authored collider replaces the starter one. Point lights (`engine.point_light2d`) export and glow through the additive PostLights pass at the Medium look, on WebGPU and on the WebGL2 fallback. Spot lights (`engine.spot_light2d`) export too and glow the same way on the ground under them, only inside their cone (`direction`, `inner_deg`, `outer_deg`, `height`). This is a glow, not the calibrated lit shading (ADR-0007): no surface normal, sky or shadow shapes it. 2D materials (`engine.material2d`) export with their definition, shader and textures, and the game binds them as Studio's material editor describes. A [tile surface filter](material-authoring.md#select-tiles-for-a-surface-material) selects tiles on the same entity's Aseprite tilemap (`entity`) or on one painted layer with its own PNG (`painted_map`). Use the painted value minus one for the image cell, or `-1` for all tiles. Studio, `scene_validate` and export reject a second painted selection, starter art and missing or out-of-range bindings. Studio's map viewport draws the point- and spot-light glow as the game does, in edit and in Play, from the same glow shader and light data. On a [diamond map](isometric.md), Studio and the game draw the glow at each light’s projected position. Choose **Map → Game · Diamond isometric** to save this projection for Play and export. The **I** shortcut changes only the editor view. Studio draws sprite surface materials (`engine.material2d`) as the game does, through the same surface shader. It draws the selected tiles in Edit and Play. Post-stage materials still require the game. Rigid bodies (`engine.rigid_body_2d`) and hinge joints (`engine.joint_2d`) export with the player built with dynamics (below). The scene's game menu (`accessible_menu`) exports as the game's pause menu (below). `tools/export_verify` builds and checks these exports. A game using custom behavior systems or Studio’s separate sample-map drawing rules needs its own engine entry point.

A scene with destructible entities (`engine.destructible`) exports with the player built with 2D destruction: the SDK's `player-destruction/` and `player/patina-player-destruction`, or in a source checkout `patina-build web-build --example authored_scene_destruction` and `cargo build -p engine --example authored_scene_destruction --features "scene aseprite-native sprite-import input tilemap animator script text materials accessibility destruction-2d" --release`. Every other scene keeps a player without destruction code. A destructible may stand from a recipe or a cooked `*.structure.json`, which the game carries. Export refuses a destructible the game could not stand, with the inspector's reason. See [destruction](destruction.md).

A scene with rigid bodies or hinge joints and no destructibles exports with the player built with 2D dynamics: the SDK's `player-dynamics/` and `player/patina-player-dynamics`, or in a source checkout `patina-build web-build --example authored_scene_dynamics` and `cargo build -p engine --example authored_scene_dynamics --features "scene aseprite-native sprite-import input tilemap animator script text materials accessibility dynamic-physics" --release`. The game steps them as Studio's Play does, at 60 Hz, and draws each body's sprite where the solver puts it. A scene without them keeps the plain player, which carries no solver. Export refuses a body or hinge the solver would drop (no transform, a shared ID, a hinge to a missing body), in the words validation uses. See [dynamics](dynamics-spike.md#exported-games).

Scripts (`patina.behavior`) run in the exported game as in Studio's Play, at 20 Hz, in a scene with a Player Spawn. The game shows `say` lines, plays tweens on entities that carry **Tween clips** (`engine.tweens`, exported with the scene; clips the game cannot play are refused at export), lands destructible hits, and shakes the player's camera with the scene's **Camera shakes** (the scene property `camera_shakes`: named kicks and rumbles, edited in the Inspector or over MCP; the shake moves only the view). When the OS or browser requests reduced motion, the interactive game shows no shakes; headless and `--smoke-ticks` runs keep full strength. Natively each shake prints `PATINA_CAMERA_SHAKE`. What it cannot play it reports once per occurrence, changing nothing. Natively it prints `PATINA_SCRIPT_NOT_PLAYED`; on the web it writes to the console. Studio's Play logs the same report:

| Effect | Code | Why |
|---|---|---|
| `show_message` | `script.message_unlocalized` | shown as its key; the game carries no message catalog |
| `camera_shake` to anyone but the player, naming no shake of the scene, or suppressed by reduced motion | `script.camera_not_played` | names the recipient or the scene's shakes, or says the shake was suppressed by reduced motion |
| `camera_shake` past the cue limit | `script.camera_rate_limited` | dropped by the per-recipient cue limit |
| `haptic` | `script.haptic_not_played` | patterns are game data |
| a tween that cannot start or loses its target | `script.tween_failed` | names the entity and clip |
| a run-time error | `script.runtime_error` | the invocation was rolled back |

See [the scripting design](design/SCRIPTING_DESIGN.md#scene-hosts).

The scene's **Game menu** (the scene property `accessible_menu`) is the exported game's pause menu: Esc or a gamepad's Start opens it over the paused game, and in Studio's Play F1 does. See [accessible game menus](game-accessibility.md#the-game-menu-in-play-and-exported-games).

MCP exposes `sprite_place`, `sprite_tilemap`, `sprite_place_tilemap`, `scene_export_targets`, `scene_export` (with `target: "web" | "linux" | "windows" | "macos"`; `dry_run: true` runs Studio's export check and returns the same plan without writing, and works in a read-only session; a refusal names the entity in its `path` when it is about one), and `scene_export_web` (alias for `target: "web"`). Placement supports dry-run and commit against the current scene revision. Persist with `scene_save`. For shell automation, pipe an array of the same tool calls into `patina-mcp --batch --write --project <folder> --scene <map.scene.json>`. For a saved sprite and a fresh scene session, the complete placement and export commands are:

```json
[
  {"name":"sprite_place","arguments":{"source":"sprites/pilot/pilot.sprite.json","sheet":"merged","clip":"default","position":[48,32],"expected_revision":"0","dry_run":false}},
  {"name":"scene_save","arguments":{"expected_revision":"1"}},
  {"name":"scene_export_targets","arguments":{}},
  {"name":"scene_export","arguments":{"expected_revision":"1","target":"web"}}
]
```

The export returns the entry path and SHA-256 of every published file. Identical input reuses the verified export. Original project media and previous export directories remain available.

## Export issues

Studio’s Export window and MCP `scene_export` show the same issue for a failed scene or asset check. An agent can run `scene_export` with `dry_run: true` in a read-only session, correct the problem, then check again. A successful plan can still have `ready: false`. Read its player warnings before publishing. The dry run does not create or check the destination, compare a previous export or write the game.

Use `code` to choose a response. The `path` locates the problem, and `entity` (a decimal string), `component` and `asset` supply context when known. These three fields are `null` when unavailable. For a shared file the exporter can name the first entity that referenced it. The `expected` and `got` fields describe the failed check. Show the human-readable `message` and `hint` together. For example, if Meadowbrook’s guide script is missing, the issue names `export_asset_missing`, `scene/entities/2`, `patina.behavior` and `behaviors/guide.pscript`. When a field’s typed check refused the value, the issue also has `refusal`, with the `component`, `field`, `axis`, a `detail` whose `code` is `out_of_range`, `f32_overflow`, `non_finite` or `quat_not_unit`, the refused JSON as `got`, and a `hint`.

| What to inspect | Codes |
| --- | --- |
| Map, tileset or filter binding | `export_tileset_invalid`, `export_starter_tiles`, [`export_tile_filter_*`](material-authoring.md#select-tiles-for-a-surface-material) |
| Scene, prefab or component | `export_nothing_to_draw`, `export_prefab_resolution`, `export_component_unsupported`, `export_component_unavailable`, `export_component_invalid` |
| Project and source files | `export_project_unreadable`, `export_asset_missing`, `export_asset_bad_path` (including symlinks), `export_asset_unreadable`, `export_asset_too_large`, `export_asset_changed` |
| Authored content | `export_sprite_invalid`, `export_clip_missing`, `export_material_invalid`, `export_script_encoding`, `export_script_compile` |
| Bundle names and limits | `export_path_reserved`, `export_file_count` (source file cap), `export_count_limit` (a count exceeds `u32`), `export_scene_too_large`, `export_too_large` |
| Target and installed player | `unsupported_target`, `player_unavailable`, `export_player_unreadable`, `export_player_invalid`, `export_player_mismatch` |
| Publishing | `export_destination`, `export_previous_modified`, `export_write_failed` |
| Shared exporter | `internal` (report the serialization or platform error with its message) |
| Studio only | `export_project_required` (open a project folder), `export_worker_unavailable` (Studio could not start the background job), `export_worker_stopped` (the job ended without returning a result) |

Physics and destruction checks retain their own finding codes and paths. MCP permission and revision checks still run before export. A player, source file or destination can change after a successful check. If an existing export was modified, preserve those changes before retrying.

## Verify Meadowbrook

Open a copy of `tools/distribution/templates/Meadowbrook` in Studio. **File → Export game…** checks the 11 entities, three painted layers and `behaviors/guide.pscript` before export. Choose Web or the desktop target for your host and press **Export**. In the game, walk west along the path, then north to Rowan at the cottage. Press **E** for the greeting and **Space** to hear about the tall grass.

With the [players and tools built](../tools/distribution/README.md#verify-locally), compare the actual Linux and web exports from Studio’s Export button and MCP on two clean copies. The test checks the preflight results, the SHA-256 receipts and every file.

```sh
PATINA_NATIVE_PLAYER="$PWD/target/release/examples/authored_scene" \
PATINA_WEB_PLAYER="$PWD/target/web-dist/authored_scene" \
cargo test --locked -p engine_editor --lib installed_players_export_meadowbrook_identically_in_studio_and_mcp -- --ignored --nocapture
```

On Linux, run the exported executable with `--smoke-ticks 115 --smoke-move -11,-6 --smoke-interact --smoke-interact`. Each interaction waits for a separate script tick within reach. The guide greets the player, then gives the hint. Movement stops against the painted wall at y = −8. The download check runs this on a relocated copy of the exported game.

For web, pass the exported directory to both checks in the browser verification environment with Playwright installed. Each checks the selected backend, the visible map, the player stopped at the cottage and both lines of dialogue.

```sh
node tools/browser_verify/meadowbrook.mjs "$WEB_EXPORT" webgpu
node tools/browser_verify/meadowbrook.mjs "$WEB_EXPORT" webgl2
```

## Start with an empty project

In Studio, choose **File → New project**, enter a name and tile size, and choose a new or empty directory. Under **Start with**, choose **Empty map**. **Stage project** lets you inspect or undo the draft. **Save and open project** publishes `patina.project.json` and `scenes/main.scene.json`. The map starts with empty Ground, Decor and Collision layers. Drop your PNG onto the canvas to start placing art.

For a first game, keep **Playable map** instead. The map then starts with the starter player spawn, and Place and Tiles offer the built-in starter characters and tiles. Press **Play** at once, then paint Ground as Problems suggests. An agent creates the same project with MCP `project_create` and `"start": "playable"` (the default is `"empty"`), then `project_history` with `persist`. Both write identical files and support dry run, undo and redo before saving.

**Start with** also offers **Meadowbrook** and **Firefly Crossing**, which Welcome's template rows choose for you. Saving copies the template's files, unchanged, into the folder you chose and opens your copy. The bundled template is never opened or written. An agent stages the same copy with `project_create` and `"template": "meadowbrook"` or `"firefly_crossing"` in place of `project`.

**Start with** also lists the built-in starter and recipe projects (**Meadowbrook Sample**, **Trial Courtyard**, **Approach Road**, **Supply Waystation**, **Roster Gate**, **Reconnect Digest**, **Errand Notice Board** and **Practice Trial**), which Welcome's example, tutorial and **Tour** buttons preselect for you. On cold launch, **New project** and every Welcome example, tutorial, **Tour**, **Empty map** and **Import LDtk level** choice ask for a new or empty project folder before opening (while **Open project** and **Recent projects** open an existing folder — or **Project upgrade** when recovery is needed — and **Controls · F1** opens the guide over Welcome). Saving writes the map, its companion `.pscript` behaviors and `patina.project.json` together. An agent stages the same project with `project_create` and `"sample"` (for example `"sample": "trial_courtyard"`): send `project`, `template` or `sample`, exactly one of the three.

For MCP or batch authoring, start `patina-mcp --stdio --project Game --write` or select `--batch` for a JSON command array. The parent directory must exist. Before a scene exists, `tools/list` exposes `project_info`, `project_create` and `project_history` (in a read-only cold session, both `project_create` and `project_history` carry `readOnlyHint: true`: `project_create` with `"dry_run": true` previews creation without writing files, whereas a read-only session cannot stage a draft so `project_history` dry runs refuse with `project_error`; in a `--write` session, `project_history` with `"dry_run": true` previews `undo`, `redo` and `persist` on the staged draft without writing files). A writable client can send this batch to create the project and continue editing in the same session.

```json
[
  {"name":"project_create","arguments":{"expected_revision":"0","project":{"name":"Paper town","tile_size":16},"dry_run":false}},
  {"name":"project_history","arguments":{"expected_revision":"1","operation":"persist"}},
  {"name":"scene_summary","arguments":{}}
]
```

Before persisting, `project_history` accepts `undo`, `redo` or `persist` with the latest creation revision and optional `"dry_run": true` (default `false`), reporting `"tier": "write"` and the planned `"files"` (manifest last). Persistence opens the scene at revision `0` and carries the creation audit (`project_create`, `project_undo`, `project_redo`, `project_persist`, with `draft_revision` distinct from the opened map's `revision`) into `history_list`, as Studio does when sharing a newly saved project. On later launches, omitting `--scene` opens the manifest's default scene. Rust clients use `engine_scene::project::{EmptyProject, ProjectDraft}` for the same commands.

## Authored 2D GPU particle emitters

Attach `engine.particle_emitter_2d` (`engine_core::ParticleEmitterConfig2d`) to any entity in Studio’s Inspector or through MCP `transaction_apply` / `schema_describe` / `docs_search` (zero hand-wired MCP tools). Leave `image` empty to emit crisp procedural quads immediately, or point `image` to a project-relative PNG asset path. Motion uses Patina’s `(X, Y, H)` world-space convention (`+H` lifts upward via `(X, Y - H)`), supports `alpha` and `additive` blending, birth/half-life/death size and sRGB color curves, weather wind response, and deterministic SplitMix64 seeding. Studio previews emitters live in the 2D viewport (with an Edit-mode spread gizmo when selected), `ParticlePlugin` automatically syncs authored emitters to GPU `ParticleEmitter2d` instances, and unified Web + Desktop exports (`scene_export`) bundle optional custom particle textures and render them out of the box in `authored_scene`.

## Authored 2D spatial audio emitters

Attach `engine.audio_emitter_2d` (`engine_core::AudioEmitterConfig2d`) to any entity in Studio’s Inspector or through MCP `transaction_apply` / `schema_describe` / `docs_search` (zero hand-wired MCP tools). Point `sound` to a project-relative `.ogg` or `.wav` asset, choose a mixer `bus` (`master`, `music`, `sfx`, `voice`), and configure `volume`, `pitch`, `pitch_variation`, `autoplay`, `spatial` rolloff (`near_px`, `far_px`, `height_offset`), and `max_polyphony`. Studio renders a mint-cyan speaker pin for audio-only entities plus Edit-mode near/far acoustic reach gizmos when selected, `AudioPlugin` (`sync_authored_audio_emitters`) automatically starts, moves against `AudioListener2d`, and stops voices, and unified Web + Desktop exports (`scene_export`) bundle the referenced audio asset and any companion `.meta.json` loop sidecar into `authored_scene`.
