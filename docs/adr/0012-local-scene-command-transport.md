# ADR-0012. Shared scene commands and local stdio MCP

Accepted 2026-12-10 for the first headless editing slice of MCP-0.

## Decision

`engine_scene::command_bus` defines the tagged JSON operations `tile.paint` and `component.set`. Studio's single-cell brush and authoring Inspector use the same command implementations as the headless host. Studio's Set tileset is `layer.tileset.set` (a PNG path relative to the scene's folder, or `null` to clear it). Its Fill tool is `tile.fill`: one edit that paints the 4-connected cells holding the start's tile within a 32 × 32 window, however many that is. Dragging a multi-selection is `entities.move`: the listed entities (each once) moved by a delta, as one edit, with the frames of one drag merged into one undo entry. Deleting one is `entities.delete`: all or nothing, one undo entry restoring the exact records, and destructive as `entity.delete` is. Scene entity IDs and revision preconditions travel as unsigned decimal strings to preserve their full 64-bit range in JavaScript. Each successful document edit, undo or redo advances the revision. Gesture coalescing still creates one Studio undo entry across multiple edits.

A transaction validates and applies each edit to a private scene copy. Its preview sees earlier writes in the same transaction. A commit publishes the copy and adds a single labeled entry to the ordinary `UndoStack`. History retains command inverses. Failed validation leaves the document, revision, redo branch and saved state intact.

`engine_mcp` owns the protocol boundary. The initial stdio adapter implements initialization, ping, tool discovery and tool invocation for the pinned 2025-11-25 specification. We evaluated the official Rust SDK's feature set. Its server and async transport machinery would add dependencies to host a small synchronous interface with an existing reflection registry. This slice uses the workspace's JSON support and Rust standard I/O. Re-evaluate the SDK when adding server notifications, cancellation and attached Studio sessions. The game and its Wasm dependency graph remain independent of the host. An independent compatibility check using the official TypeScript SDK 1.32.2 negotiated the session and read the Meadowbrook template's tool list and schemas. [Rust SDK features](https://docs.rs/crate/rmcp/3.13.0/features) and [MCP stdio specification](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports).

### Amendment: the SDK re-evaluation for attached Studio sessions (2026-12-15)

ADR-0014 Phase 2, in which Studio hosts the shared session, is the re-evaluation named above. Peter ruled (hub #3015) to keep the hand-rolled synchronous adapter, for these reasons:
- **The host is serial by design.** It runs on the thread that owns the document: Studio's UI thread when Studio hosts, or one thread under `patina-mcp --host`. An async service model would add nothing there.
- **The schemas are generated.** They come from the reflection registry, under the tools/list size budget.
- **There is nothing to reuse.** No MCP SDK, `tokio-util` or `schemars` is in the lock, and ADR-0014's non-goals rule out an added async runtime.
- **Licences.** Any new dependency's licence is Matthew's call.

Server notifications already fit the per-client answer queue. Two things would reopen the question: a specification feature that is costly to hand-roll while staying local-only (tasks, progress or elicitation), or long tools moving to workers, which would make `notifications/cancelled` meaningful.

## Running a session

Configure the MCP client to start this executable with the project and scene supplied as separate arguments. The scene path is relative to the project root.

```sh
cargo build --locked -p engine_mcp
./target/debug/patina-mcp --stdio --project /path/to/project --scene scenes/start.scene.json
```

The default permission permits reads and previews. Add `--write` to allow in-memory commits, undo, redo and an explicit `scene_save`. One writer holds a standard file lock on `.patina-mcp.lock` in the project directory. Unrelated programs may edit the file independently. The server compares the file with its previous contents immediately before an atomic save and rejects an observed external change. A save preserves extension metadata in the scene JSON and, once the map is written, clears only the open map's crash-recovery copy (see `scene_save` below).

Call `session_info` for the revision (and for the open map's crash-recovery copy as Studio offers it: `recovery` is `null`, `{copy, offered: true}`, or `{copy, offered: false, reason}` with the refusal recovering it gives, a copy whose tile chunks are not 16 by 16 refused in Studio and over MCP alike, as opening such a map is (`engine_scene::document::check_tile_chunks`, "invalid tile chunk length in <layer>"); `scene_recover` recovers it as Studio's Recover Crash Autosave does, as one undoable entry, with `expected_revision` and `dry_run`; a refusal is `recovery_refused` in recovery's words and changes nothing), `scene_summary` for layer names and paged entity IDs, and `schema_describe` for component and Inspector schemas. `docs_search` searches the same field registry, and the tools: tools/list keeps a tool's description short, and when there is more to say, the tool's hit carries the full text as `details` (`schema::TOOL_DOCS`). `entity_get` returns authored component overrides and the prefab reference. `tile_get` reads a signed cell. `scene_validate` returns Studio's Problems list for the open scene, from the same code Studio runs; a problem an agent may act on carries a stable `code`, such as `scene.script_missing` with the entity and the script's path in `asset_ref`, or `scene.script_uncompilable`, which also carries the compiler's `diagnostic` (`code`, `title`, `line`, `column`), or `scene.asset_missing` for a material, sound or image a component names that export would not find, with its `asset_kind` (`material`, `audio` or `image`), or `scene.material_invalid` for a material file a component names that export refuses because it does not parse or validate as a material definition (`asset_kind` `material`), or `scene.material_file_missing` for a shader or texture such a material names that export would not find, with the missing file in `asset_ref`, its `asset_kind` (`shader` or `texture`) and the `material` that names it, or `scene.asset_too_large` for such a file larger than export reads for its kind, with its `size` (`bytes`, `cap`, decimal strings) and the `material` when one names it, or `scene.structure_unusable` for a destructible's cooked structure file its check refuses (or that is set together with a recipe), or for a recipe alone that cooks but whose structure its check refuses (a recipe that does not cook keeps the recipe field's own problem), or for a destructible with neither a recipe nor a file, or for a file or recipe its `engine.transform` places beyond the 2D side view's 1,000,000 px (`destruction.out_of_range_2d`), or whose bodies the 2D solver would refuse, in the world the destructibles before it stand in (`destruction.solver_refused`), or `scene.destructible_no_transform` for a destructible with no `engine.transform`, which export refuses before anything else about it, with the `finding` the `destruction` tool, the inspector, Play and `debug_session` give for it (`scene/entities/<id>/components/engine.transform`, expected `an engine.transform`, got `none`), or `scene.asset_unreadable` for a file a component, or a material it names, names that is in the project but cannot be opened (`asset_ref`, `asset_kind` and `material` as for an oversized file; the message carries export's reason), or `scene.sound_sidecar_unusable` for a sound's optional `<sound>.meta.json` that export refuses (a symlink, not a file, over 1 MiB, or unreadable; `asset_ref` is the sidecar, `asset_kind` is `sound_sidecar`, and the message carries export's reason), with the check's `finding` (`code`, `path`, `expected`, `got`, `hint`), or `scene.dynamics_dropped` for an authored rigid body or hinge joint the solver Play, `debug_session` and an exported game step would drop (a body with no `engine.transform`, a body or joint ID another entity shares, a body or hinge past the solver's 4,096 of each, a body placed beyond 1,000,000 px, or a hinge naming a body not standing alone under that ID), which export refuses in the same words, with the solver's words in the message and the check's `finding` (`dynamics.no_transform`, `dynamics.duplicate_body`, `dynamics.too_many_bodies`, `dynamics.out_of_range`, `dynamics.duplicate_joint`, `dynamics.too_many_joints` or `dynamics.missing_endpoint`; its `path` is the entity's `engine.transform` (with `/xy` when out of range) or the component's `settings/id`, `settings/first` or `settings/second`), or `scene.script_param_unknown` / `scene.script_param_invalid` for a behavior parameter override Play and export refuse, with the script in `asset_ref` and the override in `parameter` (`name`, `expected`, `got`), or `scene.asset_path_backslash` for an asset path an entity holds itself written with `\` between folders whose `/` form is a valid project path, with the path as written in `asset_ref` and the call that fixes it in `fix` (`transaction_apply` with the edit `asset_paths.use_slash`; Studio offers the same fix as a button on the problem). Two codes are about the map rather than one file an entity names: `scene.tileset_unusable` when export would refuse a painted layer drawn from its own tileset image (the map outside the project, the image missing, unreadable, too large, not a PNG or smaller than one tile, or a tile outside it), in export's words, which name the layer; and `scene.camera_shake_unknown`, a warning, for a script's written `patina.camera_shake` preset that the scene property `camera_shakes` lacks, with the entity and the script's path. `scene.tile_filter_unbound` reports a surface filter targeting `entity` without its own Aseprite tilemap. The [`painted_map` target](../material-authoring.md#select-tiles-for-a-surface-material) requires a visible painted layer with its own tileset and a zero-based image cell, or `-1` for all. At most one filter per scene can target the painted map. The `scene.tile_filter_*` findings include the corresponding export code, component field path, expected and actual values and a fix hint. A `\` path that fix cannot change (still refused with `/`, or inherited from a prefab) is reported without a code. `project_files` lists the project as Studio's Files panel does, with scan notes, and `project_file_edit` runs the Files panel's create/rename/move/Trash/Undo File Action (`engine_scene::file_ops`). Custom native project hosts pass their Studio `ComponentRegistry` to `engine_mcp::serve_scene`.

For `transaction_apply`, first submit a preview using the current revision and the scene's actual layer names. Inspect `changes`, then resubmit with `dry_run` set to `false`. `idempotency_key` retains the original result of the last 16 keyed commits in this host session. The same key with different arguments returns `key_reused`. An omitted `before` in the preview denotes a previously absent override. The edit `{"op":"asset_paths.use_slash"}` ("Use / in asset paths") rewrites every asset path in the map that an entity holds itself and that uses `\` between folders, where its `/` form is a valid project path, as one undo step; its `before` is the plan (`fixes`, each with `entity`, `component`, `field`, `from` and `to`, and `left`, each with the `path` and the `reason` it stays). With nothing to fix it is refused with `nothing_to_change`, naming what is left. A field or component that `schema_describe` marks `readOnly` and `x-patina-creation-only` is chosen by `entity.spawn`. Every later `component.set`, and a `component.remove` that would drop it, is refused with `invalid_edit` and `detail.code` `field_creation_only`, `component_creation_only` or `overlay_role_immutable`, even when it changes nothing; only a stored value that is itself invalid may be repaired. `entity.delete` is allowed. A component or field that `schema_describe` marks with `space` (`2d` or `3d`) is used only in documents of that space. Any other refuses it with `invalid_edit` and `detail.code` `space_unsupported`; `component.remove` always clears a stored one, with its whole component. `schema_3d` is the schema a field has in a 3D document when it differs from `schema`. `{"op":"component.set_euler_yxz_deg","entity":"7","component":"…","field":"…","value":[yaw,pitch,roll]}` turns a rotation field (`x-patina-quat` in its schema) to those degrees and stores the quaternion, as Studio's degree fields do; `prefab_edit` has the same op as `field_euler_yxz_deg`, and `entity_get`, `prefab_read` and `prefab_edit` return stored rotations as `euler_yxz_deg`.

```json
{
  "expected_revision": "0",
  "label": "Paint path entrance",
  "dry_run": true,
  "idempotency_key": "entrance-1",
  "edits": [{"op":"tile.paint","layer":"Ground","cell":[-1,2],"tile":3}]
}
```

`undo`, `redo` and `scene_save` take `expected_revision`. A successful `scene_save` clears the map's crash-recovery copy, once the map is written, as Studio's save does (`engine_scene::document::clear_map_recovery`); a refused save clears nothing. The recovery offer, `scene_recover` and this clearing all use the copy beside the map as opened, as Studio does: for a scene opened through a link, the link's own copy, never the copy of the map it points to. A scene whose folder resolves outside the project is refused when the session opens, and links in the scene's path are followed again before each offer, recovery and save: if the opened path no longer leads to the session's map or its folder has left the project, nothing is offered, and `scene_recover` and `scene_save` are refused as a scene changed on disk. `history_list` shows undo/redo counts and the last 128 session actions, each with its permission tier (`write`, `destructive` or `execute`; ADR-0014 (e)). It also lists the last 128 undo and redo entries. Each has its session-wide entry ID (a decimal string), actor, label and up to 64 of the paths it touched, and the list says how many more there are. `transaction_apply`, `undo` and `redo` return the `entry` they made or moved, or `null` for a batch whose every edit changed nothing and so made no entry (ADR-0014 (g)). The actor label comes from the connected client's self-reported name: `stdio:<name>`, cut to 100 characters. A `--batch` run is `batch` and Studio is `studio` (`engine_scene::actor`). Every record a session keeps uses the same spelling: the audit, history entries, project-creation history and upgrade records. Launching the process grants permission. The host accepts up to 1 MiB per input frame, scenes up to 32 MiB on disk, and 256 edits per transaction.

`sound_loop` is Studio's loop tab over MCP, through the same code (`engine_sprite::project::sound_loop`).
- **Read:** `read` returns a project track's loop in sample frames, its frame count, sample rate and channels, and the revision of its `<track>.meta.json`.
- **Write:** `set` writes a loop against that revision, keeping the sidecar's other keys and replacing a loop in seconds with one in frames. `undo` takes back this session's sets, newest first, and removes a sidecar a set created.
- **Refusals:** the track and sidecar are read with export's limits and refusals, in the loop tab's words. A loop must be positive and inside the track. A refusal writes nothing.
- **Permission:** `read` and any `dry_run` need read permission; `set` and `undo` need `--write`.

### Capture Studio's game frame

Share a saved map from Studio and connect `patina-mcp --stdio` to the same
project and scene. Check that `session_info.hosted_by` is `"studio"`. A reader
can then send `{"name":"game_frame","arguments":{}}` to `tools/call`. The
empty request returns a full image. Add `state: true` to read the matching
camera, entities and diagnostics in `frames[0]`. An `entity` as a decimal
string requests the actor in that sample. Optional `crop: [x,y,width,height]`
uses pixels in the full image, with the origin at top left. The rectangle
must fit. A read leaves the simulation tick, tab, map revision, history and
files unchanged.

Studio draws the shared map through its game camera, including unsaved map
edits. During Play the capture uses the live camera and world. If the shared
map is in a background tab it uses that map's Edit view, even while another
map is playing. Windowed and headless Studio render the 320 × 180 view at 2×
with nearest-neighbour scaling, as for `--screenshot-game-frame`.

A 3D map is drawn at 640 × 360 through its own active camera, in Edit as Play
would start it. If Play would refuse the map, `game_frame` refuses it with the
same code, such as `no_active_camera`.

The result's `structuredContent` and text block contain `revision` (a decimal
string), `width` and `height` (640 × 360 before cropping), `backend` and `adapter`. The second
content block is an `image` with `mimeType: "image/png"` and base64 `data`.
The PNG limit is 1 MiB before base64 encoding. An oversized image returns
`game_frame_too_large`. A capture failure returns `game_frame_failed`.

Standalone MCP and hosts without a renderer return `game_frame_unavailable`.
In a standalone session, use `debug_session` with `op: "capture"` after
starting the debugger with execute permission. It gives a CPU schematic of a
2D map and a GPU picture of a 3D one.

### Discovery and saved playtests

With a saved scene open, `tools/list` offers eight workflow tools plus
`scene_save` for writers and `playtest_bot_run` for clients with execution
permission. Ask `tool_search` for a specialist by name, then call it directly.
Each call still checks grants.
For paginated discovery of all tools, set
`capabilities.experimental.patina.toolSurface` to `"full"` on initialize.
`"legacy"` retains the compact earlier list. See
[Authoring checks](../authoring-checks.md) for a saved project journey,
paired checkpoint captures, repair, performance limits and staged review.

## Remaining work

Revision counters, retries, audit and undo currently live for one host process. Opening a saved scene in a separate Studio process loads its document data. Live cross-client undo needs a shared running Studio session. Persistent event cursors, the remaining project-document commands, game-specific default registries in packaged clients, durable audit and the wider client compatibility matrix remain open. See the [roadmap](../../TODO.md).

Native subprocess tests compare saved values to actual Studio operations, check failure rollback, permissions, retries, filesystem conflicts and transport limits. Native and Wasmtime tests verify command bytes with a maximum-width entity ID and apply/undo/redo at signed coordinate extremes.
