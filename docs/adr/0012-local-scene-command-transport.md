# ADR-0012. Shared scene commands and local stdio MCP

Accepted 2026-12-10 for the first headless editing slice of MCP-0.

## Decision

`engine_scene::command_bus` defines the tagged JSON operations `tile.paint` and `component.set`. Studio's single-cell brush and authoring Inspector use the same command implementations as the headless host. Scene entity IDs and revision preconditions travel as unsigned decimal strings to preserve their full 64-bit range in JavaScript. Each successful document edit, undo or redo advances the revision. Gesture coalescing still creates one Studio undo entry across multiple edits.

A transaction validates and applies each edit to a private scene copy. Its preview sees earlier writes in the same transaction. A commit publishes the copy and adds a single labeled entry to the ordinary `UndoStack`. History retains command inverses. Failed validation leaves the document, revision, redo branch and saved state intact.

`engine_mcp` owns the protocol boundary. The initial stdio adapter implements initialization, ping, tool discovery and tool invocation for the pinned 2025-11-25 specification. We evaluated the official Rust SDK's feature set. Its server and async transport machinery would add dependencies to host a small synchronous interface with an existing reflection registry. This slice uses the workspace's JSON support and Rust standard I/O. Re-evaluate the SDK when adding server notifications, cancellation and attached Studio sessions. The game and its Wasm dependency graph remain independent of the host. An independent compatibility check using the official TypeScript SDK 1.32.2 negotiated the session and read the Meadowbrook template's tool list and schemas. [Rust SDK features](https://docs.rs/crate/rmcp/3.13.0/features) and [MCP stdio specification](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports).

## Running a session

Configure the MCP client to start this executable with the project and scene supplied as separate arguments. The scene path is relative to the project root.

```sh
cargo build --locked -p engine_mcp
./target/debug/patina-mcp --stdio --project /path/to/project --scene scenes/start.scene.json
```

The default permission permits reads and previews. Add `--write` to allow in-memory commits, undo, redo and an explicit `scene_save`. One writer holds a standard file lock on `.patina-mcp.lock` in the project directory. Unrelated programs may edit the file independently. The server compares the file with its previous contents immediately before an atomic save and rejects an observed external change. A save preserves extension metadata in the scene JSON and, once the map is written, clears only the open map's crash-recovery copy (see `scene_save` below).

Call `session_info` for the revision (and for the open map's crash-recovery copy as Studio offers it: `recovery` is `null`, `{copy, offered: true}`, or `{copy, offered: false, reason}` with the refusal recovering it gives, a copy whose tile chunks are not 16 by 16 refused in Studio and over MCP alike, as opening such a map is (`engine_scene::document::check_tile_chunks`, "invalid tile chunk length in <layer>"); `scene_recover` recovers it as Studio's Recover Crash Autosave does, as one undoable entry, with `expected_revision` and `dry_run`; a refusal is `recovery_refused` in recovery's words and changes nothing), `scene_summary` for layer names and paged entity IDs, and `schema_describe` for component and Inspector schemas. `docs_search` searches the same field registry. `entity_get` returns authored component overrides and the prefab reference. `tile_get` reads a signed cell. `scene_validate` returns Studio's Problems list for the open scene, from the same code Studio runs; a problem an agent may act on carries a stable `code`, such as `scene.script_missing` with the entity and the script's path in `asset_ref`, or `scene.script_uncompilable`, which also carries the compiler's `diagnostic` (`code`, `title`, `line`, `column`), or `scene.asset_missing` for a material, sound or image a component names that export would not find, with its `asset_kind` (`material`, `audio` or `image`), or `scene.material_invalid` for a material file a component names that export refuses because it does not parse or validate as a material definition (`asset_kind` `material`), or `scene.material_file_missing` for a shader or texture such a material names that export would not find, with the missing file in `asset_ref`, its `asset_kind` (`shader` or `texture`) and the `material` that names it, or `scene.asset_too_large` for such a file larger than export reads for its kind, with its `size` (`bytes`, `cap`, decimal strings) and the `material` when one names it, or `scene.structure_unusable` for a destructible's cooked structure file its check refuses (or that is set together with a recipe), or for a recipe alone that cooks but whose structure its check refuses (a recipe that does not cook keeps the recipe field's own problem), or for a destructible with neither a recipe nor a file, or for a file or recipe its `engine.transform` places beyond the 2D side view's 1,000,000 px (`destruction.out_of_range_2d`), or whose bodies the 2D solver would refuse, in the world the destructibles before it stand in (`destruction.solver_refused`), or `scene.destructible_no_transform` for a destructible with no `engine.transform`, which export refuses before anything else about it, with the `finding` the `destruction` tool, the inspector, Play and `debug_session` give for it (`scene/entities/<id>/components/engine.transform`, expected `an engine.transform`, got `none`), or `scene.asset_unreadable` for a file a component, or a material it names, names that is in the project but cannot be opened (`asset_ref`, `asset_kind` and `material` as for an oversized file; the message carries export's reason), or `scene.sound_sidecar_unusable` for a sound's optional `<sound>.meta.json` that export refuses (a symlink, not a file, over 1 MiB, or unreadable; `asset_ref` is the sidecar, `asset_kind` is `sound_sidecar`, and the message carries export's reason), with the check's `finding` (`code`, `path`, `expected`, `got`, `hint`), or `scene.script_param_unknown` / `scene.script_param_invalid` for a behavior parameter override Play and export refuse, with the script in `asset_ref` and the override in `parameter` (`name`, `expected`, `got`). `project_files` lists the project as Studio's Files panel does, with scan notes, and `project_file_edit` runs the Files panel's create/rename/move/Trash/Undo File Action (`engine_scene::file_ops`). Custom native project hosts pass their Studio `ComponentRegistry` to `engine_mcp::serve_scene`.

For `transaction_apply`, first submit a preview using the current revision and the scene's actual layer names. Inspect `changes`, then resubmit with `dry_run` set to `false`. `idempotency_key` retains the original result of the last 16 keyed commits in this host session. The same key with different arguments returns `key_reused`. An omitted `before` in the preview denotes a previously absent override.

```json
{
  "expected_revision": "0",
  "label": "Paint path entrance",
  "dry_run": true,
  "idempotency_key": "entrance-1",
  "edits": [{"op":"tile.paint","layer":"Ground","cell":[-1,2],"tile":3}]
}
```

`undo`, `redo` and `scene_save` take `expected_revision`. A successful `scene_save` clears the map's crash-recovery copy, once the map is written, as Studio's save does (`engine_scene::document::clear_map_recovery`); a refused save clears nothing. The recovery offer, `scene_recover` and this clearing all use the copy beside the map as opened, as Studio does: for a scene opened through a link, the link's own copy, never the copy of the map it points to. A scene whose folder resolves outside the project is refused when the session opens, and links in the scene's path are followed again before each offer, recovery and save: if the opened path no longer leads to the session's map or its folder has left the project, nothing is offered, and `scene_recover` and `scene_save` are refused as a scene changed on disk. `history_list` shows undo/redo counts and the last 128 session actions. The actor label comes from the connected client's self-reported name. Launching the process grants permission. The host accepts up to 1 MiB per input frame, scenes up to 32 MiB on disk, and 256 edits per transaction.

`sound_loop` is Studio's loop tab over MCP, through the same code (`engine_sprite::project::sound_loop`).
- **Read:** `read` returns a project track's loop in sample frames, its frame count, sample rate and channels, and the revision of its `<track>.meta.json`.
- **Write:** `set` writes a loop against that revision, keeping the sidecar's other keys and replacing a loop in seconds with one in frames. `undo` takes back this session's sets, newest first, and removes a sidecar a set created.
- **Refusals:** the track and sidecar are read with export's limits and refusals, in the loop tab's words. A loop must be positive and inside the track. A refusal writes nothing.
- **Permission:** `read` and any `dry_run` need read permission; `set` and `undo` need `--write`.

## Remaining work

Revision counters, retries, audit and undo currently live for one host process. Opening a saved scene in a separate Studio process loads its document data. Live cross-client undo needs a shared running Studio session. Persistent event cursors, the remaining project-document commands, game-specific default registries in packaged clients, durable audit and the wider client compatibility matrix remain open. See the [roadmap](../../TODO.md).

Native subprocess tests compare saved values to actual Studio operations, check failure rollback, permissions, retries, filesystem conflicts and transport limits. Native and Wasmtime tests verify command bytes with a maximum-width entity ID and apply/undo/redo at signed coordinate extremes.
