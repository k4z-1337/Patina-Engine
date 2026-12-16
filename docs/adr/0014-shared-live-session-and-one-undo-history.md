# ADR-0014. Shared live session and one undo history

Accepted by Peter (hub #2995, 2026-12-15), under Matthew's goal order (hub #2992): build Phases 0–2 on this ADR's own recommendations, local machine only.
- (a) is Option 1: an editor-only host library and one host per canonical root holding `.patina-mcp.lock`. Rendezvous is a per-user record (endpoint plus random token) in a user-only directory. Transport is a Unix socket on Unix, and on Windows a named pipe with the first-instance and reject-remote flags, the default ACL plus the token, and no `unsafe` island. Windows is named as untested until it is proven. Never TCP or loopback.
- (d) is document-level detection with rejection; rebase is Phase 4.
- (e) is tier-based, with a `Destructive` tier. For Phase 0 that tier covers today's commands from this ADR's examples (`entity.delete`, Trash, upgrade apply, overwriting a file), documented, and never widened silently. Peter ruled in hub #2999 that restoring an upgrade is destructive too: it writes the backed-up originals over the project's files, which is this ADR's "overwriting a file". There is no separate launch grant for the tier: until proposals exist it is information and audit, and destructive commands run under `--write`.
- (g) is one session log with selective undo, `u64` entry IDs, `undo_conflict` on overlap, and explicit cascades only.
- (h) is today's recovery copies until the journal phase.
- (i) is as written below.
- The dependency is tokio 1.54.1 `net`, already in the lock. It is editor-only, and CI's `cargo tree` guard is extended to it.
- (b) leases, (c) presence and (f) scopes are confirmed as direction but are Phase 3. Nothing from Phases 3–4 is built in this gate beyond the seams Phases 0–2 need.

Phase 2 rulings by Peter (hub #3015, 2026-12-15), on the plan in hub #3014: Studio keeps its own document and history and lends the hosted map to an embedded engine_mcp session for each batch of agent requests, with a guard that hands it back with actor `studio` even on panic, a UI-thread wake, and one disk tracker.
- **Crate boundary.** engine_editor may depend on engine_mcp, non-wasm only, as the editor-only host library. No `engine_host` crate is extracted in this gate. CI's `cargo tree` guards must prove engine_mcp, the IPC and tokio `net` stay out of the player and Wasm trees. If the dependency cycle's feature unification breaks those guards, that slice stops and is reported; the guards are not weakened. This amends (a)'s "a new editor-only crate"; the hosting slice records it.
  - **Amendment, recorded by the hosting slice (HANDOFF item 221).** (a)'s editor-only host library is engine_mcp itself, not a new crate. engine_editor depends on it under `cfg(not(target_family = "wasm"))`, and engine_mcp's own tests depend on engine_editor as a dev-dependency; Cargo builds the cycle without a second copy of either crate. `.github/scripts/check-tooling-boundary.sh`, a CI step, fails when engine_editor's Wasm tree links engine_mcp, engine_session or tokio, or when the game's trees (`engine`, every feature, normal and dev edges, native and Wasm) link engine_editor, engine_mcp or engine_session. Feature unification did not break it. The game's native tree keeps tokio, as before, through QUIC networking.
- **Hosting only.** Phase 2 ships Studio hosting. When an agent's `--write` session or a `patina-mcp --host` already holds the root, Studio refuses plainly, naming the holder and the next step. Studio as a client (Option 2) is not built.
- **Presence.** Only an output-only `session_info.session.actors` (connected actor labels and kind), if it adds nothing to tools/list. Otherwise Scenario A step 1 is dropped and the drop is named. Leases, selection, viewport, panel and activity presence stay Phase 3.
- **`conflict_path`.** Ships as additive diagnostics: the first overlap with later entries' touched paths, in the history spelling (`/entities/<id>/components/engine.transform/xy`). Detection stays document-level with rejection, and `path: "expected_revision"` stays.
- **MCP-4** changes status only when Scenario A passes headless in CI, with the item-207 adaptation (an undo is a log change, not a new entry) and drafts and loops named as remaining.
- **Registry.** One registry construction for both hosts, so hosted and headless validate identically: the starter and engine component descriptors always, project and sample content only as the project declares it. A hosted-versus-headless test pins it.
  - **As built (HANDOFF item 221).** Both hosts build their registries with `engine_script::register_authoring`, so the starter components and starter prefabs always resolve, in every project. Whether the sample content is offered is the project's choice: Studio's Place lists the starter prefabs only when the project includes the sample assets, or once the person picks a sample or template map (`engine_scene::starter::is_starter_prefab`). Refusing to resolve them in a project that opts out was tried and dropped in review: Studio can put a sample map into such a project, and its prefab instances would then fail to resolve in both hosts. Project prefabs load on top, from the project. `studio_hosts::both_hosts_build_a_fresh_projects_registries_alike` pins it.
- **Defaults.** Sharing is opt-in (`--share` and a Studio command), local only. Execute-tier tools stay on while Studio hosts, serial as today; a long export or playtest blocks Studio's UI while it runs, and that is documented. A tool is refused only if a test proves deadlock, reentrancy or a data race.
- **Agent `project_upgrade`** under a Studio host is refused with `session_hosted_by_studio`, naming the next step.
- **Parity.** A CLI flag, a `CommandAction` and `session_info` are enough. An agent cannot stop a human's host: that is a security boundary, documented as one.
- **SDK.** The hand-rolled synchronous JSON-RPC adapter stays, recorded as an ADR-0012 amendment. No new dependency.

Progress is in HANDOFF items 190–230.

This ADR is design only. Every statement about today's code cites a file and line at `4dd4951`. The evidence came from reading the source; three independent reviews then checked each claim against the code. No build or test was run for it. The number 0014 is used because 0013 belonged to the parked graphics-API draft that was removed in `2e590b3`.

## Context

### The command layer today

- `EditorCommand<D>` is the undo core. It has `label`, `apply`, `undo`, `merge_with` and `as_any_mut` (`crates/engine_scene/src/commands.rs:15`). It has no stable ID, no serialization, no permission tier and no actor.
- `UndoStack<D>` holds boxed commands in `done` and `redone`, plus `saved_depth` and `revision: u64` (`commands.rs:702-708`).
  - It has no actor field.
  - Its doc comment says "Bounded", but `record_applied` (`commands.rs:767`) pushes with no cap.
  - A new edit clears the redo branch.
  - The revision advances on every edit, merged drag, undo and redo, and an overflow is an error (`commands.rs:759-762`).
- Both types are generic over the document and `Send + Sync`. Four document types already use them:
  - scenes;
  - `MaterialDef` (`crates/engine_scene/src/material/project.rs:149`);
  - sprite metadata (`crates/engine_sprite/src/project/mod.rs:135`);
  - save archives (`crates/engine_mcp/src/progress.rs:87`).
- `SceneEdit` is the serializable wire command (`crates/engine_scene/src/command_bus.rs:22`), a serde enum tagged by `op` with `deny_unknown_fields`. There are two ways to apply one:
  - **`SceneEdit::execute(history, doc, registry, prefabs, gesture)`** (`command_bus.rs:290-308`) is the interactive path. It does not clone the document, keeps gesture coalescing, and has no `expected_revision` and no dry run. Studio uses it for Inspector edits (`crates/engine_editor/src/state.rs:3145-3156`), single-cell paint (`state.rs:2881`) and scene properties (`state.rs:3236`).
  - **`SceneTransaction`** (`command_bus.rs:374-437`) is the batch path. It refuses when `expected_revision` differs from `history.revision()` (`command_bus.rs:390`), stages edits on a cloned document, caps a batch at `MAX_BATCH_EDITS: u16 = 256` (`command_bus.rs:16`), and records one `AppliedBatch` on commit. It passes no gesture (`edit.command(None)`, `command_bus.rs:417`), so MCP edits never coalesce. A dry run mutates nothing.
- MCP checks some edits before the transaction: sprite and tilemap placement bindings (`crates/engine_mcp/src/session.rs:931-949`).
- `PlaceEntityCommand` takes entity IDs from `doc.next_entity_id` when it is applied, so a re-run can allocate different IDs from the ones its dry run reported.
- Studio's one `SceneTransaction` caller passes its own counter as `expected_revision: self.undo.revision()` (`state.rs:3188-3190`). That check can never fail.
- `SceneDocument` has no revision field and no content hash (`crates/engine_scene/src/document.rs:418`). A revision exists only on an in-memory `UndoStack`.

### Studio call sites that skip the serializable bus

Studio pushes typed commands straight onto its stack in several places. These have no op ID, no `expected_revision` and no dry run.

Some have the same effect available over MCP:

- **Entity delete** (`state.rs:3288`). MCP's `entity.delete` builds the same `DeleteEntityCommand` (`command_bus.rs:62`, `:229`).
- **Recover Crash Autosave** (`state.rs:3717`). MCP's `scene_recover` commits the same `RecoverMapCommand` (`session.rs:1042`).
- **Attaching an existing behavior and detaching one** (`state.rs:4915`, `:4931`). Over MCP these are `component.set` and `component.remove` on `patina.behavior`, a descriptor MCP registers (`session.rs:254`). (Since HANDOFF item 204, Studio runs those same edits: attaching is `component.remove` of an existing behaviour then `component.set` of its `asset`, as one entry.)
- **Entity drag** (`move_entity_to`, `state.rs:3037-3045`) and **prefab placement** (`place_prefab_at`, `state.rs:2998-3006`). Prefab placement first probes with an apply and undo on `self.doc` outside the stack (`state.rs:3000-3004`). (Since HANDOFF item 203, Studio runs these and its single-entity Delete as the `component.set`, `entity.spawn` and `entity.delete` edits, with no probe: the ID is read with `next_placement_id`.)
- **Brush footprints and stamps** (`PaintTileCommand::batch`, `state.rs:2838`; `paste_tile_stamp`, `crates/engine_editor/src/selection.rs:192-228`). Over MCP these are up to 256 `tile.paint` edits in one transaction, without gesture coalescing. (Since HANDOFF item 202, Studio runs them as those same `tile.paint` edits through `SceneEdit::execute_all`, one entry per stroke.)

Some have no MCP equivalent:

- **Set tileset** (`SetTilesetCommand`, `state.rs:2793`). (Since HANDOFF item 198, both Studio and MCP run it as `layer.tileset.set`.)
- **Group move and delete** (`GroupEdit`, `crates/engine_editor/src/selection.rs:13`, executed at `:145`). It replaces whole `EntityRecord`s and is defined in `engine_editor`, which MCP links only as a dev-dependency (`crates/engine_mcp/Cargo.toml:39-41`). (Since HANDOFF items 200 and 201, group move and delete are the shared `entities.move` and `entities.delete` edits for both Studio and MCP.)
- **Flood fill** (`flood_fill_at`, `state.rs:2906`). It can exceed `MAX_BATCH_EDITS`. (Since HANDOFF item 199, both Studio and MCP run it as one `tile.fill` edit.)
- **Attaching a starter template** (`state.rs:4889`). It creates a script file and edits the scene in one action. (Since HANDOFF item 204, its scene half is the shared attach edits; the script file is still Studio's own draft.)

Prefabs and scripts are edited as whole-document snapshots:

- Prefab edits go into `PrefabDraft`, a `VecDeque<PrefabDocument>` capped at 128 (`crates/engine_editor/src/prefab_editor.rs:13`, `:72`).
- Script text goes into `undo_stack: Vec<String>` (`crates/engine_editor/src/script_workspace.rs:296`).
- MCP has no prefab or script-text editing tool. (As built, 2026-12-15: `script_edit` now edits a script's text and Cards through the draft store and edit path Studio's Script view uses, `engine_script::drafts`; `prefab_read` and `prefab_edit` edit a prefab through the store and edit path Studio's prefab tab uses, `engine_scene::drafts::PrefabDrafts`. While Studio hosts, both edit Studio's own drafts, lent with the map.) Its `project_file_edit` does rewrite prefab files, and map and prefab recovery copies, when a script is renamed or moved (`crates/engine_mcp/src/schema.rs:197`; `crates/engine_scene/src/file_ops.rs:19-29`).

### Separate histories

**Studio** holds at least these independent histories, each with its own revision:

- the active map (`pub undo: UndoStack`, `state.rs:1015`);
- one per parked map tab (`MapTabState`, `state.rs:896`; `parked_maps`, `state.rs:1107`);
- prefab drafts;
- loop drafts (`state.rs:1108`);
- per-file material drafts (`state.rs:1130`);
- per-file sprite drafts (`state.rs:1134`);
- script snapshots (`undo_script`, `state.rs:5064`);
- file actions (`undo_file_operation`, `state.rs:6546`);
- the New Project `ProjectDraft` (`crates/engine_editor/src/new_project.rs:130`).

How Studio routes Undo:

- Ctrl+Z on the Script surface calls `undo_script` (`crates/engine_editor/src/ui.rs:575-592`).
- Elsewhere Ctrl+Z goes to `StudioState::undo`, which picks the prefab draft, then the loop draft, then the map (`ui.rs:614-619`; `state.rs:3355-3364`).
- File actions are undone only by the Files panel's button (`crates/engine_editor/src/files_ui.rs:260-270`).

Studio also throws away its map history, and restarts the revision at 0, whenever it replaces the document. There are 13 `self.undo = UndoStack::new()` or `::default()` sites in `state.rs`, for example:

- LDtk and Tiled import (`:1592`, `:1654`);
- new and opened maps (`:2003`, `:2535`);
- Discard (`discard_map_document`, `:5987-6007`).

None of these resets can be undone.

**MCP**: each process builds its own `Session` (`crates/engine_mcp/src/lib.rs:33-34`: "Each call owns its history, permission grant and revision counter"). A session holds a scene `history: UndoStack` (`session.rs:174`, created at `:262`), and `undo` and `redo` pop only that stack (`session.rs:872`). The same process also holds:

- material and sprite drafts (`material_undo`, `sprite_import_history`);
- `sound_loop`'s undo;
- the `project_file_edit` file-undo stack (`crates/engine_scene/src/project_files.rs:312`);
- `project_history` (`ProjectDraft`, `crates/engine_scene/src/project/mod.rs:52`, whose counter is `+= 1` unchecked at `:75`);
- with `--save-archive`, a save-archive `UndoStack<Arc<SaveArchive>>` and its own 128-entry audit (`progress.rs:81-89`, `:216-219`). Studio has no save-archive editor.

The draft code itself states the rule: "Drafts are in-memory state of the process that holds them; one process cannot read another's" (`crates/engine_scene/src/drafts/mod.rs:8-9`).

**One file action spans many histories.** A script rename or move in one host does all of this (`file_ops.rs:8-29`):

- one entry on the host's file-undo stack;
- one scene edit on every map stack that host holds, active and parked tabs alike;
- an edit on each held prefab draft;
- an on-disk rewrite of every other map, every prefab file, and the map and prefab recovery copies, including copies another running process owns.

**Revisions do not cross processes.** Every stack's revision starts at 0, so `expected_revision` cannot detect a conflict between Studio and MCP. It only detects staleness within one stack (`session.rs:375`).

**What is on disk today:**

- Edit history is not written to disk.
- A durable, versioned record with actors does exist for upgrades: `.patina-upgrade/<id>/record.json` (`RECORD_FORMAT = "patina.upgrade_record"`, `RECORD_VERSION: u32 = 1`), with `actor`, `closed_by` and `restored_by` (`crates/engine_upgrade/src/fs.rs:12-14`, `:43-44`; `restore` at `:824`).

The README says: "Each Studio or agent session keeps its own undo history for now; a shared live session is still to come" (`README.md:5`).

### Locks

There are four lock families.

**`.patina-mcp.lock`** (`session.rs:24-40`) is taken with `File::try_lock` and held for the session's life (`writer: Option<File>`, `session.rs:187`).

- Nothing is written into it: no PID, actor, expiry or stale detection.
- On Unix it is an advisory `flock`. On Windows `LockFileEx` makes it mandatory for its byte range, though the file is empty.
- A writable `--stdio` or `--batch` scene host takes it (`session.rs:242`; `crates/engine_mcp/src/project.rs:64`). A second one fails at startup with "could not acquire project writer lock" (`crates/engine_mcp/tests/stdio.rs:264-269`).
- A `--write` host on an empty or uncreated project opens `Workspace::Cold` and takes no lock (`project.rs:71-81`), even though `project_create` writes files.
- During a project upgrade reopen the lock is released (`release_for_reopen`, `session.rs:344-349`; `project.rs:284`) and taken again afterwards (`project.rs:293`). If the re-take fails, the session becomes read-only and the call returns `reopen_failed` with "This session can no longer write" (`project.rs:244-256`). Between release and re-take, another writer can take the lock.
- Studio never takes or checks it. A grep of `crates/engine_editor/src` for `patina-mcp.lock` finds nothing.

**`.patina-material.lock`** (`crates/engine_scene/src/material/project.rs:253-273`) and **`.patina-sprite.lock`** (`crates/engine_sprite/src/project/files.rs:81`) are blocking locks, held only for a save. The save compares the file with its baseline under the lock.

**`.patina-upgrade/lock`** (`crates/engine_upgrade/src/fs.rs:46-49`, `:304-350`) is the closest precedent for leases:

- it is created with `create_new` and holds `"{actor} {unix_seconds}"`;
- it is taken over when older than `LOCK_STALE_AFTER_S: u64 = 600`;
- it fails with `upgrade.busy`;
- it is removed on `Drop`;
- Studio takes it as `"studio"` (`crates/engine_editor/src/project_upgrade.rs:13`).

ADR-0012 states that "Unrelated programs may edit the file independently" (`docs/adr/0012-local-scene-command-transport.md:22`).

### Transport, actors, tiers and audit

- **Transport.** It is stdio or batch JSON only: `patina-mcp (--stdio | --batch) --project DIR [--scene ...] [--write] [--execute]` (`crates/engine_mcp/src/main.rs:29`). Each client launches its own process.
  - The library entry points take `input: impl BufRead, output: impl Write` (`lib.rs:33-64`), so the protocol does not depend on stdio.
  - No local socket, pipe or listener exists in `engine_mcp`, `engine_editor` or `engine_scene`. MCP's only sockets are the execute-tier game-networking checks (`crates/engine_mcp/src/net.rs:41`). Studio has no attach or listen option.
- **Async runtime.** Studio and `patina-mcp` already link tokio, quinn and rustls natively through `engine_net`'s `quic` feature (`crates/engine_editor/Cargo.toml:55`; `crates/engine_mcp/Cargo.toml:29`; `crates/engine_net/Cargo.toml:16`). The Wasm and game builds are kept clean by cfg gating. CI's `cargo tree` guard checks only for rapier today (`.github/workflows/browser-2d.yml:157-161`).
- **Actors.** An actor is a self-reported label and is not authenticated. There are several spellings:
  - an MCP scene session uses `stdio:<clientInfo.name>`, cut to 100 characters (`protocol.rs:60`; `session.rs:315-316`);
  - batch mode uses `stdio`, or `stdio:batch` after an upgrade reopen (`session.rs:265`; `project.rs:91-92`, `:237`, `:261-264`);
  - Studio uses `studio` for upgrades and project drafts.
- **Permissions.** They are two launch booleans, `write` and `execute` (`lib.rs:58-61`). Tool access is `Read | Write | PreviewOrWrite | Execute` (`crates/engine_mcp/src/schema.rs:69-74`).
  - There is no `Destructive` tier, and every tool advertises `"destructiveHint": false` (`protocol.rs:81`).
  - A read-only grant can already dry-run writes: `transaction` requires a writer only when `!dry_run` (`session.rs:903-906`).
- **Audit.** It is an in-memory `VecDeque` of `{actor, tool, label, revision}` capped at `AUDIT_LIMIT = 128` (`session.rs:16`, `:188`, `:398`), returned by `history_list` (`session.rs:866`).
  - Only successful calls are recorded; refusals are not.
  - The audit is lost when the process exits.
  - Studio keeps no actor or audit for scene, prefab, script, loop or file edits.
  - Idempotency keys cover the last 16 commits, in memory (`session.rs:17`).
- **`revision_conflict`** is shared by five producers: scene, material, sprite, save archive and sound loop. It already carries `code`, `message`, `path`, `hint`, `expected` and `actual` (`session.rs:21-23`, `:88-97`).
  - Its `path` is the argument name `"expected_revision"`.
  - Sound loop's `expected` and `actual` are SHA-256 strings, not decimal numbers.
- **Document scope.** An MCP scene session is fixed to one map for its life (`doc` and `relative`, `session.rs:173-185`). No tool opens another map.

### How changes cross between processes today

They cross only through files.

- **No file-system watcher.** No document watcher exists, and `notify` is not in `Cargo.lock`. Polling exists only for:
  - runtime asset hot reload (`crates/engine_assets/src/lib.rs:631`, `:1200-1202`);
  - sprite import checks (`crates/engine_sprite/src/project_checks.rs:30-33`);
  - Studio's re-judging of the map's crash-recovery copy (`RecoveryStamp`, `state.rs:973-984`, `:3652-3677`).
- **MCP saves check first.** MCP keeps the map's text as `baseline` (`session.rs:186`). `scene_save` refuses with `external_change` when the disk differs (`session.rs:1066-1069`; message at `:154`), then writes with `write_replacement` (`session.rs:1086`).
  - Studio ignores MCP's lock, so a Studio write can land between that compare and the replace.
- **Studio's map saves do not check the disk.** `save_scene_to` writes at `state.rs:3440`, and `save_map_document` (`state.rs:5973-5980`) serves per-tab save (`:6022`) and Save All (`:6082`).
  - Their only pre-save check is another dirty tab of the same map (`state.rs:5467-5478`).
  - A Studio save after an MCP save therefore silently overwrites the MCP edits, while an MCP save after a Studio save is refused. (Since fixed: Studio's map saves now check the disk, HANDOFF item 190.)
  - A Studio map save also saves every referenced script draft (`save_all_drafts_under`, `state.rs:3440-3462`). Script saves check nothing on disk (`script_workspace.rs:500-516`; since fixed for scripts Studio read or made, HANDOFF item 191). Prefab saves check for "changed on disk" (`prefab_editor.rs:177`).
- **Recovery copies are shared by design.** Every host's save clears the saved map's recovery copy (`SceneDocument::save_to_path` → `clear_map_recovery`, `document.rs:642-644`, `:916-922`). MCP offers and recovers it too (`scene_recover`). ADR-0012 accepted this "as Studio's save does" (`0012:22`, `:24`, `:38`).
  - Studio rewrites map, script, prefab and loop recovery copies every 60 s (`state.rs:3804`, `:3822-3840`, `:3846`).
  - So a Studio autosave can race an MCP save that is clearing the same copy.
- **Upgrades check only their own host.** `project_upgrade` checks only its own session's unsaved work (`project.rs:228-231`; `crates/engine_mcp/src/upgrade.rs:100-122`). A running Studio's unsaved maps and drafts are invisible to it, although `fs.rs:16-18` expects hosts to "require them saved before applying".
- **What the tests cover.** Most parity tests run Studio and MCP one after the other, on separate copies or on one directory. One test runs a Studio-side `ProjectMaterial` beside a live MCP client on one directory: MCP saves, and the Studio-side save is refused as "changed on disk" (`crates/engine_mcp/tests/cases/material.rs:40-67`). No test has two hosts hold and edit the same map at once.

### ADR-0012

ADR-0012 is "Accepted 2026-12-10 for the first headless editing slice of MCP-0" (`docs/adr/0012-local-scene-command-transport.md:3`). Its open points:

- It asks for an SDK re-evaluation "when adding server notifications, cancellation and attached Studio sessions" (`:11`).
- It says live cross-client undo "needs a shared running Studio session", and it leaves durable audit and persistent event cursors open (`:48`). At the time of that assessment there was no event cursor. See [Polling map changes](#polling-map-changes).

Elsewhere:

- `TODO.md:82` marks MCP-4 as "Not implemented (local single-writer lock only today)". Its acceptance is "Two editors resolve a deliberate conflict and undo the accepted edit."
- `docs/design/EDITOR_DESIGN.md:103` lists collaborative editing under "Later".

## Problem

A human in Studio and agents over MCP cannot edit one project live:

- They hold separate copies and separate histories.
- An agent edit cannot be undone in Studio, and a Studio edit cannot be undone over MCP. AGENTS.md MCP rule 5 calls both bugs.
- A conflict between them is not detected as a conflict.
- Studio could silently overwrite a map an agent saved (fixed by HANDOFF item 190; the local disk check is not a shared session).

## Goals

- **One session, one history.** There is one live session per project. Every attached client, Studio or MCP, applies commands to the same in-memory documents through one command layer and one history.
- **Actors.** Every history entry names its actor. Any client whose scope covers an entry can undo it, subject to the dependency rules below.
- **Structured conflicts.** A conflicting edit is refused with a structured, actionable error: stable code, document path and field path, expected and actual base revision, the other actor and entry, and a fix hint.
- **Parity.** Leases, presence, scoped access and approvals are commands and reads, with Studio/MCP parity.
- **CI.** The acceptance test runs headless in CI.

## Non-goals

- **Local only.** There is no public endpoint, no TCP or UDP port, no loopback listener, and no LAN or multi-machine collaboration. A session belongs to one machine and one OS user.
- **No identity.** There are no accounts, login or identity provider. Actor names stay labels.
- **Simulation untouched.** Simulation, tick order and determinism do not change. Session code never feeds simulation.
- **No game linking.** The session host and its IPC code never link into a shipped game or the Wasm build, and they add no async runtime of their own. `engine_mcp`'s dependencies are already under `cfg(not(target_family = "wasm"))` (`crates/engine_mcp/Cargo.toml:16`).
- **No 3D editing.** It is not in scope, but paths, IDs and conflict rules stay dimension-agnostic.

## Decisions needed

### (a) Session host, process model and local transport

**Option 1: Studio hosts, and `patina-mcp` bridges to it.**

- Documents and the one history live in the Studio process. `patina-mcp --stdio` finds a live session for the canonical project root and forwards tool calls over local IPC, reusing the transport-agnostic `serve` entry points (`lib.rs:33-64`).
- With no Studio running, `patina-mcp` hosts the session itself, headless.
- For: MCP client configuration stays as ADR-0012 has it, and Studio keeps direct access to its documents for brushes and drags.
- Against: there are two hosting code paths, the Studio frame loop must apply incoming commands, and agents lose the session when Studio closes.

**Option 2: a dedicated session host process.** Studio and every bridge are clients of it.

- For: one hosting path, with Studio and agents treated alike.
- Against: Studio becomes a client of its own documents. Studio mutates `doc` and `undo` directly in many places, so this means a large `StudioState` refactor. It also adds a process to manage and a round trip on every drag frame.

**Option 3: file coordination only.** A shared journal file and lock files, with each process replaying the journal.

- For: no IPC.
- Against: it needs polling, because no watcher exists. Every process needs merge logic, the journal is a durable format from day one, and it never gives one live history.

**Recommendation: Option 1, with the host as a library.**

- The host is a new editor-only crate that depends on `engine_scene`. No runtime crate depends on it.
- Studio embeds it, and `patina-mcp --host --project DIR` embeds it when headless.
- There is exactly one host per canonical project root. The host takes `.patina-mcp.lock`, so a writable `patina-mcp` from today still fails fast instead of forking the session.
  - The Cold `--write` path must take the lock too.
  - The release-and-retake window during an upgrade reopen must close.
- **Rendezvous.** A record named by `engine_core::digest::sha256_hex` of the canonical root (as `crates/engine_sprite/src/project/sound_loop.rs:86` uses it) holds the endpoint and a random per-session token. It sits in a per-user directory only the user can read. No per-user Patina settings or runtime directory exists today (the only per-user read is `crates/engine_platform/src/accessibility.rs:110-137`), so this is new infrastructure, and macOS and Windows have no `XDG_RUNTIME_DIR`. The upgrade lock's `"{actor} {unix_seconds}"` and stale takeover are the format precedent.
- **Transport.**
  - On Unix, a Unix domain socket in that directory.
  - On Windows, a named pipe opened as the first instance with `PIPE_REJECT_REMOTE_CLIENTS` and an ACL for the current user.
  - Never TCP or loopback: any local process, and a browser page, can reach a loopback port.
- **The Windows pipe needs a dependency decision.** `std` has no named-pipe server. tokio 1.54.1 with `net` is already in the lock and linked into both hosts (`Cargo.toml:100`), and its `ServerOptions` offers `first_pipe_instance` and `reject_remote_clients`. A custom ACL, however, needs `create_with_security_attributes_raw`, which is `unsafe`, and `engine_mcp`, `engine_editor` and `engine_scene` forbid `unsafe_code`. The choices:
  - a small reviewed `unsafe` island in the new crate;
  - a reviewed crate;
  - accepting the default ACL plus the token.
- **The token** is a same-user guard, not authentication of people. (Item 210: it never crosses the connection. Host and client each prove it with an HMAC over the other's challenge, so a process that takes a dead host's endpoint is refused.)
- **Change feed.** Agents [poll the in-memory change feed](#polling-map-changes) first. Per ADR-0012:11, attaching Studio sessions (Phase 2) is when the MCP SDK must be re-evaluated, not later.

### (b) Leases

Granularity options:

1. **Project lease.** Simple, but it blocks everyone.
2. **Document lease.** One map, prefab, script or material path.
3. **Entity or field lease.** Fine-grained, but costly to track, and it duplicates conflict detection.

Duration options: a TTL renewed by heartbeat, or held until released.

**Recommendation:**

- Leases are optional and advisory. The host enforces them for writes by others, and they never block reads.
- Use document granularity, with an optional entity-ID list later.
- **Lease keys.** A lease is keyed by the document's canonical path, not by `plain_rel`. `plain_rel` resolves no links (`crates/engine_scene/src/project_path.rs:74-79`), so one file could otherwise be leased under two spellings. MCP already keeps the canonical `path` apart from `opened` (`session.rs:181-185`, `:384-395`), and Studio has `written_map_key` (`state.rs:5426-5472`).
- **Ending a lease.** A lease ends on release, on disconnect, or when its TTL lapses without renewal. The bridge renews it while connected. The TTL is 30 seconds, renewed every 10 seconds (Peter, #3268).
- **Breaking a lease.** Studio and MCP writers can explicitly break the observed lease by ID. The break is audited and leaves the map free.
- **Revision checks still apply.** An edit without a lease still passes the revision checks in (d).
- **Where leases matter most.** They matter most for what cannot merge:
  - script text and prefab snapshots;
  - file actions that rewrite many files.
- **Refusal.** The refusal code is `lease_held`, with the path, the holder actor, the expiry and a hint.
- **Tiers.** Taking a lease is a write, releasing is a write, and breaking is destructive.

### (c) Presence

1. **None.** Leases and conflicts only.
2. **Connected actors only.** Each actor's label, kind (Studio or agent), granted tiers, scope and connection time.
3. **Option 2 plus activity.** Adds each actor's open documents, held leases and pending proposals, plus Studio's selection and viewport.

**Recommendation: Option 3.**

- Read parity (MCP rule 4) already requires agents to see selection and viewport.
- Ship connected actors, open documents and leases first. Add selection and viewport in the Studio phase.
- Expose presence through one MCP read tool (name to be decided, for example `session_presence`) and a Studio panel fed by the same data.
- Presence is not undoable and not durable.

Agents need a way to open a saved map before the host can report which documents they have open. The Phase 3 document-open work below addresses the single-target case.

### (d) Conflict detection and resolution

**Detection.** Each document gets a host-owned `u64` revision, and every mutating command carries the `base_revision` it was planned against. These replace today's per-stack counters as the concurrency token. Two prerequisites:

- Studio's resets to revision 0 (Context) must become commands, or must bump the document revision rather than restart it.
- Studio's interactive edits must carry a base too. `SceneEdit::execute` has none today.

An alternative token already works across processes: the sound loop sidecar's revision is the SHA-256 of its text (`crates/engine_sprite/src/project/sound_loop.rs:82-88`, checked by MCP's `sound_loop set`). A content hash needs no host, but it is a whole-document token.

Detection granularity options:

1. **Document-level.** Any intervening change to the document is a conflict. Simple, but it over-reports. For example, an agent's tile paint would conflict with a human moving an unrelated entity.
2. **Path-level.** Per document, the host keeps the revision at which each touched path last changed. A command conflicts only if a path it touches changed after its base.
   - Example paths: `scene/entities/<id>/components/<component>/<field>`, a tile layer and chunk, a scene property.
   - Whole-document and whole-entity commands touch everything under them: `RecoverMapCommand` swaps the whole document (`commands.rs:676-690`), `GroupEdit` stores whole records, and `asset_paths.use_slash` rewrites many entities.
3. **Path-level plus automatic rebase.** Non-overlapping commands are re-run on the current document and reported as rebased.

Resolution options:

- reject, and the client re-reads and resubmits;
- merge non-overlapping edits automatically;
- route the edit to approval (e).

**Recommendation:**

- Start with document-level detection and rejection. Add rebase in a later phase.
- **A rebase is more than re-running the transaction.** It must:
  - run MCP's checks that sit outside the transaction (`session.rs:931-949`);
  - use an entry point that skips the revision equality refusal (`command_bus.rs:390`);
  - report entity IDs again, since a re-run can allocate different ones.
- Never merge field values, and never let the last writer win.
- Drag coalescing (`merge_with`) only merges entries from the same actor and gesture.
- **Error shape.** `revision_conflict` already has `path = "expected_revision"` and a hint. Changing what `path` means would change a field agents already parse, across five producers. Recommend leaving `path` alone and adding `document`, `conflict_path` and `by` (actor and entry), stated in the tool docs as an additive change.
- **Saving moves to the host.** Only the host writes a document's file. The host keeps MCP's `external_change` check for edits made outside Patina. Studio's unchecked saves go away for attached sessions.
- **Recovery copies.** The recovery-copy rules of ADR-0012:22, :24 and :38 stay. In a shared session, recovery copies become the host's alone, which removes the race between autosave and clearing. That needs an amendment to ADR-0012, and this ADR proposes one.

### (e) Approvals

1. **None beyond launch grants.** This is today's model.
2. **Tier-based.** Agent commands in the destructive and execute tiers become proposals that a human accepts in Studio. Read and write commands apply directly and stay undoable.
3. **Review mode.** Every agent write is a proposal.

**Recommendation:** Option 2 by default, with Option 3 as a per-session switch the human sets in Studio.

This needs a `Destructive` tier, which does not exist. Choosing the destructive commands is part of this work, for example:

- `entity.delete`;
- Trash;
- upgrade apply;
- overwriting a file;
- breaking a lease;
- changing a scope.

**How a proposal works:**

- A proposal stores its dry-run result (`PlannedChange` with `before` values exists) together with the proposer, its `base_revision` and its scope. A read-only grant can already dry-run (`session.rs:903-906`).
- Studio lists proposals with their diff, and the human accepts or rejects each one.
- Acceptance re-runs the command under (d), including fresh entity-ID allocation, so a proposal's reported IDs are not binding. A stale proposal goes back to its proposer as `revision_conflict`.
- The history entry records both the proposer and the approver.

**Who approves:**

- Only the actor bound to the Studio host can approve. Agents cannot approve their own proposals or each other's.
- A headless session has no human. Its launch grants act as pre-approval, as today. Without such a grant, a proposal is refused with a stable code and the hint "launch with the tier or attach Studio".

### (f) Scoped access

1. **Launch flags only.** Today's `--write` and `--execute`, for the whole project.
2. **Per-connection scope.** Path globs over canonical paths, plus document kinds and tiers. The owner sets the scope at launch for headless use, and the human sets or narrows it in Studio when an agent attaches.
3. **Per-request capability tokens.**

**Recommendation: Option 2.**

- The host checks scope before validation. A refusal is `scope_denied`, with the path, the required scope, the granted scope and a hint.
- Changing a scope is destructive. Only the Studio actor or the launch owner may do it, and it is audited.
- A grant is not project data, so scopes live in per-user local settings. That store does not exist yet (see (a)).
- Scope and presence are readable over MCP.

### (g) One undo history

Model options:

1. **Global linear.** Ctrl+Z undoes the newest entry from anyone. Simple, but a human's Ctrl+Z could take back an agent's edit in another document.
2. **Per-document linear, shared by all actors.** This matches today's per-map scoping, but file actions still span documents.
3. **One session log with selective undo.** Each entry has a session-wide `u64` ID, an actor, its documents and the paths it touched. "Undo" picks an entry, and views such as "newest in this document" or "my newest" filter the one log.

**Recommendation: Option 3.**

- **Dependency rule.** An entry can be undone or redone only if no later live entry touched an overlapping path. Removing an entity overlaps every path under it, and spawning an entity overlaps every later edit to it. Otherwise the result is `undo_conflict`, which lists the dependent entries with their actors and a hint.
- **Cascades.** A cascade is an explicit choice: the dependents are undone first, newest first, as one atomic transaction. It is never silent.
- **"Undo the accepted edit"** means undoing a named entry ID. Any client whose scope covers the entry's paths may do it. The undo is itself a new entry with its own actor.
- **Studio's Ctrl+Z** undoes the Studio actor's newest undoable entry in the active document. A History panel lists every actor's entries and offers selective undo, which satisfies MCP rule 5 both ways.
- **MCP `undo`** gains an entry ID. Without one, it keeps today's meaning: this actor's newest entry.
- **Redo is per actor.** One actor's new edit no longer clears another actor's redo, as `commands.rs:767` does today.
- **File actions.** A file action becomes one entry spanning every document it changes.

What this needs from the command layer (MCP rule 2):

- Every command is serializable, with a stable op ID, a declared tier and its touched paths.
- Studio's direct call sites (Context) move onto the serializable path. The tileset, group, flood-fill and template-attach commands also get MCP-expressible forms.
- The document kinds whose types already fit `UndoStack<D>` (scene, material, sprite, save archive) join first. Prefab and script snapshots, loops and the file-undo stack either get commands or stay explicitly outside the first slices.
- The 13 history resets become commands, or are refused in a shared session.
- The log gets a memory policy: a cap, with an explicit record that the oldest entries were dropped. `UndoStack` has no cap today despite its doc comment.

### (h) Crash and disconnect recovery

**When a client disconnects or crashes:**

- its leases end;
- its committed entries stay, because they live in the host's documents;
- its pending proposals stay, marked disconnected, until the human acts on them.

A transaction is atomic in the host, so nothing is ever half-applied.

**When the host crashes, the options are:**

1. **Today's recovery copies only.** These are Studio's 60 s copies for maps, scripts, prefabs and loops (`state.rs:3804`, `:3822-3840`). The history and audit are lost.
2. **An append-only session journal.** It records each committed command with its actor, entry ID and base revision. On restart it is replayed onto the last saved files, and it doubles as the durable audit that ADR-0012:48 leaves open.
3. **Periodic snapshots plus the journal.**

**Recommendation:** Option 1 until the journal phase, then Option 2. The journal should align with the upgrade record's format conventions (`patina.upgrade_record`, versioned, actor-attributed). It is a durable format under the hard rules:

- a format version and an `engine_upgrade::Format` step;
- fixtures, with golden bytes identical on native and `wasm32`;
- fixed-width fields and checked lengths;
- deterministic replay.

**When the host is gone,** attached bridges get a stable `session_host_gone` error. They never promote themselves to host with stale documents.

### (i) What stays local to each process

- **Not shared and not in the history:**
  - viewport camera and zoom;
  - panel layout;
  - egui widget state, including the per-widget text undo cleared at `crates/engine_editor/src/script_ui.rs:702`;
  - the console;
  - Play and debug sessions.
- **Selection.** Each process keeps its own, published read-only through presence. It is not a shared, undoable document.
- **Play.** Studio refuses Undo during Play today (`state.rs:3355`). Recommend that the host keeps accepting document edits while a client plays, and that Play keeps the snapshot it started from.
- **Read parity (rule 4).** Viewport and selection stay readable over MCP, through presence or the existing read and capture tools.

## Acceptance test

The test is headless: no window and no GPU. It runs under `cargo test -p engine_mcp`, using the existing dev-dependency on `engine_editor` for the Studio side. The new names below (`--host`, `session_presence`, entry IDs, `undo_conflict`, `by`, `conflict_path`, `document`) are proposals. Everything else exists today: `session_info`, `transaction_apply`, `component.set`, `history_list`, `undo`, `scene_save`, `revision_conflict`, `--stdio`, `--project`, `--scene` and `--write`.

**Fixture.** A small project copied into a temp directory, with map `scenes/start.scene.json` holding an entity `E` with `engine.transform`, and a tile layer `Ground`.

**Scenario A: Studio and one agent** (MCP-4's "two editors").

1. Start a `StudioState`-backed host on the fixture as actor `studio`. Attach `patina-mcp --stdio --project DIR --scene scenes/start.scene.json --write` as `stdio:agent-a`.
   - Both read `session_info`, which shows the document revision `R0`.
   - Both see two connected actors through presence.
2. Studio sets `E`'s `engine.transform/xy` to `[10,0]` through its drag path, at base `R0`.
   - The revision becomes `R1`.
   - Entry `h1` has actor `studio`.
3. The agent sends `transaction_apply` with `component.set` on the same field, value `[20,0]`, `expected_revision: "R0"` and `dry_run: false`. Assert the refusal carries:
   - `code: "revision_conflict"`;
   - `path: "expected_revision"`;
   - `document: "scenes/start.scene.json"`;
   - `conflict_path: "scene/entities/<E>/components/engine.transform/xy"`;
   - `expected: "R0"` and `actual: "R1"`;
   - `by: {actor: "studio", entry: "h1"}`;
   - a non-empty `hint`.

   Then assert that the document, the revision and the history are unchanged. Recording the refusal in the audit is new behaviour, so it is asserted only once it is built.
4. Resolution:
   - The agent re-reads, then commits `[20,0]` at `R1` with `dry_run: true`. The revision does not move.
   - It commits again with `dry_run: false`. The revision becomes `R2`, entry `h2` has actor `stdio:agent-a`, and Studio's in-memory value is `[20,0]` with no file reload.
5. Studio undoes entry `h2` by ID.
   - `xy` is `[10,0]` and the revision is `R3`.
   - Entry `h3` records actor `studio` undoing `h2`.
6. The agent tries to undo `h1`.
   - Assert `undo_conflict` listing `h3`, which touched the same path.
   - The agent then cascades `h3` and `h1` as one transaction, and the value returns to the original.
7. The agent's `history_list` shows `h1`, `h2`, `h3` and the cascade. Each entry has its actor, tool, label, revision and documents.
8. The host saves. The file on disk equals the host document, and no `external_change` is raised.

**Scenario B: two agents.**

- Start `patina-mcp --host` on the fixture and attach `stdio:agent-a` and `stdio:agent-b`.
- Repeat steps 2 to 7 with agent A in Studio's place. B undoes A's accepted edit, and A undoes B's.
- Kill agent A while it holds a document lease. Assert that B can take the lease after the TTL, and that the document is unchanged.

**Pointer-width checks.** Entry IDs and revisions travel as decimal strings. One case uses an entry ID and a revision near `u64::MAX`, as ADR-0012 does for entity IDs.

**Does Scenario B alone count toward MCP-4?** It does not. ADR-0012:48 and MCP-4 name a shared running Studio session, so MCP-4 stays "Not implemented" until Scenario A passes.

## Phasing

**0. Prerequisites.** Each one is useful alone.

- Studio's map saves (`save_scene_to` and `save_map_document`) check the disk against a baseline, as MCP's does. This ends today's silent overwrite of a map an agent saved. It is a reproducible data-loss bug and could be a slice on its own (see "Found while drafting"). Done in HANDOFF item 190.
- `project_upgrade` learns that another host holds unsaved work, or refuses while another host is attached. (Done in HANDOFF items 193 and 205. Studio refuses while an agent's writable session holds the writer lock. Each Studio window holds `.patina-studio.lock` shared while it has unsaved work, and every upgrade's apply or restore, from MCP or from Studio, takes it exclusively for its run, so it refuses rather than rewrite files under those edits.)
- The Cold `--write` path takes the lock. The release-and-retake window during an upgrade reopen closes. (The window is closed in HANDOFF item 192. The Cold path writes only through `publish`, which already takes the folder exclusively, and a lock file would break its empty-folder rule; one host per uncreated root moves to Phase 1's rendezvous.)
- Add a `Destructive` tier. (Done in HANDOFF items 194 and 196: `engine_scene::tier` lists `entity.delete`, `file.trash`, `project.upgrade.apply` and `project.upgrade.restore`. `entities.delete`, which deletes a list of entities at once, carries `entity.delete`'s tier with no ID of its own (Peter, hub #3006). Restoring an upgrade is this ADR's "overwriting a file". No save is one: every save writes only its own document and refuses a file changed on disk. Other commands that rewrite files are not on the list: apply, a rename or move re-pointing references in other maps, and Undo File Action. Peter ruled (hub #3001) that rename, move and Undo File Action stay `write`. `script_edit`'s `reload`, which holds a script's newer file in place of its unsaved draft and removes its recovery copy, is `write` for the same reason: undo brings the draft's text back. If a test shows either silently overwriting a file changed on disk since it was read, that is a data-loss bug to fix, not a tier to relabel. Until proposals exist, the tier is declared, reported and audited, and still runs under `--write`.)
- Move Studio's direct call sites onto the serializable path, and give the tileset, group and fill commands MCP-expressible forms. (Done. Tileset in HANDOFF item 198 as `layer.tileset.set`; fill in item 199 as `tile.fill`; group move in item 200 as `entities.move`; group delete in item 201 as `entities.delete`; the brush footprint and stamps, prefab placement, drag, Delete and behaviours in items 202–204. Recover already shared `RecoverMapCommand`. The one direct apply left is the player spawn a new-map template places on a fresh document before its history begins.)
- Give history entries an actor, an entry ID and their touched paths. (Done in HANDOFF item 195, in the shared `UndoStack`; MCP lists them in `history_list`.)
- Reconcile the actor spellings. (Done in HANDOFF item 197: `engine_scene::actor` spells `studio`, `batch` and `stdio:<client>`, and every MCP record uses the host's one spelling.)

**1. Headless shared slice.**

- A headless host serves several stdio bridges over local IPC, for one map. (Done in HANDOFF item 206 as `patina-mcp --host` and the `engine_session` crate, on Unix; Windows named pipes in item 210, with the default ACL plus the token, tested by CI only; Windows CI has passed them since c40d16e, HANDOFF item 272.)
- One session log with actors; document-level conflict detection with rejection; undo by entry ID across clients; an in-memory audit. (Done in HANDOFF item 207, with one difference from (g) named there: an undo is recorded as a change in the session log, not as a new entry.)
- Scenario B passes. This does not count toward MCP-4. (Done in HANDOFF item 208, without the lease step, which is Phase 3.)

**2. Studio attaches.**

- Studio hosts or attaches, and gains the History panel and the new Ctrl+Z.
- The ADR-0012 SDK re-evaluation happens here.
- Scenario A passes, and only then does MCP-4 change status. (Done in HANDOFF item 235: Scenario A passed headless in Linux CI, and MCP-4 is now "Partly implemented". Windows CI has passed it since c40d16e, HANDOFF item 272; macOS CI has not reached it.)

**3. Leases, presence, scopes and approvals.** Peter approved one sequencing exception (hub #3268). Close Scenario B first with an optional lease on the one saved map the host already has open. MCP document-open follows and must precede multi-map leases. The host uses a canonical path, a 30-second TTL and a 10-second heartbeat. Studio and MCP writers can explicitly break the observed lease with the audited destructive command `session.lease.break`.

**4. Rebase, journal and the remaining document kinds.**

- Path-level rebase.
- The durable journal and audit, with host-crash replay.
- The other document kinds: prefabs, scripts, loops, file actions and save archives.

README and HANDOFF change in each phase that changes what users see. The README's "Studio keeps its own undo history" stays true until Phase 2 ships.

## Risks

- **Studio refactor.** `StudioState` mutates `doc` and `undo` directly across many paths, and resets history in 13 places.
- **Interactive performance.** Interactive edits must keep the non-cloning `SceneEdit::execute` path. `SceneTransaction` clones the whole document per batch, which at drag rate on large scenes (up to 32 MiB, ADR-0012:38) may miss the frame budget. Measure before Phase 2.
- **Identity.** Actor labels are self-reported. Any process of the same OS user can attach and claim any name. The token stops other users only.
- **Platform IPC.**
  - Unix socket paths have a length limit.
  - The Windows pipe ACL may need an `unsafe` island or a dependency.
  - A rival process could squat the pipe name.
  - macOS and Windows have no runtime directory.
- **Split brain.** A host that loses the lock, the upgrade reopen window, or an old `patina-mcp` with no attach support.
- **Linking.** Shared code could pull session code into a game or Wasm build. Extend CI's `cargo tree` guard, which checks only for rapier today, to the new crate.
- **History memory.** History memory is unbounded until the log is capped, and the journal becomes a durable format with migration duties.
- **Snapshot documents.** Script text and prefab snapshots cannot merge until they have commands.

## Who decides

**Peter (engineering):**

- the host model and IPC mechanism, and how Windows pipes are secured;
- the editor-only crate boundary;
- lease granularity, keys and TTL;
- document or path conflict detection, and the rebase policy;
- the conflict error's shape;
- the undo model and Ctrl+Z;
- which commands are destructive;
- the presence fields;
- the journal format;
- the ADR-0012 amendment for recovery copies;
- the phasing, and whether the Phase 0 data-loss fix goes first.

**Matthew:**

- anything that exposes a session beyond the local machine (a port, LAN or remote attach);
- multi-machine collaboration;
- accounts, identity or authentication of people;
- licensing of any new dependency or of the feature;
- any change that would weaken the AGENTS.md hard rules, for example an approval path that exists only in the GUI.

## Consequences

- **Studio and agents share documents and one history.** The README's "Studio keeps its own undo history" stops being true only when Phase 2 ships. It changes then, not before.
- **Commands.** Every mutating command becomes serializable, tiered and path-declaring, which closes several parity gaps along the way.
- **Revisions.** The revision becomes a per-document value the host owns.
- **Saving.** Saving moves to the host, which removes the cross-process overwrite and recovery-copy races for attached clients.
- **Journal.** Once added, the journal is a project-adjacent durable format with upgrade obligations.

## Found while drafting

These were reported for Peter when drafting; nothing was changed then. Each is now resolved, as noted.

- **Silent overwrite.** A Studio map save overwrites a map an MCP session saved, with no check (`state.rs:3440`, `:5973-5980`). Reproduced and fixed since, in HANDOFF item 190.
- **Upgrade blind spot.** `project_upgrade` cannot see a running Studio's unsaved work (`crates/engine_mcp/src/project.rs:228-231`). Fixed since, in HANDOFF item 205.
- **Unlocked writer.** A Cold `--write` MCP host writes project files without the writer lock (`project.rs:71-81`). Resolved in HANDOFF item 192: it writes only through `publish`, which takes the folder exclusively.
- **Unchecked counter.** `ProjectDraft`'s revision counter increments unchecked (`crates/engine_scene/src/project/mod.rs:75`). Fixed since, in HANDOFF item 205: it refuses its last step rather than wrap.

## Not decided, not implemented

What exists, by phase:
- **Phase 0** (HANDOFF items 190–205): the `Destructive` tier, actors, entry IDs and touched paths on history entries, and Studio's map edits on the serializable path.
- **Phase 1** (items 206–210): `patina-mcp --host` with local IPC (a Unix socket, and on Windows a named pipe, run only by Windows CI), the attach mode, the handshake in which both sides prove the token, and undo by entry ID across clients.
- **Loop drafts.** Studio lends its per-track loop drafts alongside scripts and prefabs. A hosted `sound_loop read` opens the draft, including valid crash recovery, and returns `draft: true`. Either side can undo an edit by the other. A decimal draft revision guards each change. Only save writes metadata, after checking the original bytes and the current track bounds. Standalone MCP keeps immediate saves with sidecar hash revisions and its own undo list.
- **Phase 2, in progress** (items 212–235): Studio's entries carry actor `studio` and its revisions never restart; Studio's Ctrl+Z and redo take its own entries; a drag is one change in the log; Play keeps its map; the hub closes cleanly; the `engine_mcp::embed` lend mode; and Studio hosts the session for its open map (`--share` and a Command Palette command), with one registry construction for both hosts; and the Undo History panel shows the sharing, names the agents, filters to Studio's own entries and shares or stops (item 223); and agents' file actions run against Studio's own project, the session following the shared map through renames (item 224); and Studio's own gestures carry a base: a drag, stroke or Inspector typing stops when it reaches a path an agent changed after it began (item 227); and `session_info.session` names who shares the map, and a revision conflict names where the refused edits met the newer change (`conflict_path`) (item 228); Scenario A passes locally (item 229); Studio lends its unsaved material and sprite drafts, with loop drafts still separate at item 230; Scenario A passes headless in Linux CI, so MCP-4 is "Partly implemented" (item 235). macOS and Windows CI have not reached Scenario A yet: macOS stops at item 222's Metal test first, and Windows stopped at a named-pipe test fixed in item 234.

- **Phase 3 lease, merged** (hub #3268; HANDOFF item 313). Its heartbeat raised the local session handshake to version 3. Older bridges and hosts are refused at the handshake, before any challenge, and never fall back silently. While Studio answers a synchronous agent request, Studio's own lease stays alive. One optional lease per saved hosted map. The session owns the canonical map key. It exposes the relative path only. An agent's connection ID, independent of its display name, or Studio itself owns the lease. Every new acquisition gets a fresh decimal generation. Explicit release or break needs that observed generation. Orderly end of input retires the holder before the reply queue drains. A failed writer also notifies the owner, even with a blocked reader. Host expiry uses monotonic time. Reacquisition never restores a dead connection. The bounded action audit records transitions separately from map history. Scenario B now includes killing the holder.

### Phase 3 document-open, merged (HANDOFF item 316)

`project_file_edit` with `op: "open"` dispatches `document.open` before file undo. It takes a saved project-relative map path, a decimal `expected_revision` and `dry_run`. A preview requires read permission and runs the same checks without changing the binding. For another map, even a preview requires the requesting bridge to be the only one attached. The preview lists the state a switch would clear in `would_reset`. The actual switch reports `reset` for the MCP debugger, playtest profile and AI runs. Run IDs stay retired across switches. Each headless history has a distinct decimal `origin` that survives reopening. A switch requires write permission. The bounded audit records the actor and both paths. Opening the previous map reverses the switch. It adds no document or file undo entry.

One session serves one map at a time. Opening an alias of the current map changes nothing. To switch, release any lease, save outgoing edits including animator drafts, finish gestures and stop Play. The host validates a regular in-project scene up to 32 MiB and its tile chunks, then rechecks identity and saved bytes. The standalone session retains one clean return history. A third target or an operation that could overwrite that history returns `document_busy`. Upgrades that replace the session wait until this history is no longer held.

A local bridge with write permission can switch maps only while it is the sole attached bridge. A successful hello reserves a place before the welcome, including for an unnamed client. Publication shares that lock. An explicit `--scene` must still match. The host stamps each complete frame with the binding generation when it reads it and rejects older stamped calls with `document_changed` before looking up retries. Wait for the open reply before issuing more requests. A pipelined read or lease acquisition can reach the host after publication and apply to the new map. A successful switch starts above the process revision high-water mark without changing the identity or entries of the destination history. Project drafts, audit and writer lock stay in the session. Read `session_info` again for the new revision, dirty state and recovery offer.

Studio offers **Share this map instead** in Undo History when viewing a different map. This uses the same command and requires all bridges to disconnect first. An attached writer may choose a saved map in the same project while sharing is enabled. Studio keeps the viewport and tab selection. It lends the actual held destination, including pending edits, or opens it in a background tab. The outgoing pump report belongs to the old history. The destination origin is installed before the next pump. A host that lends only one map refuses switching.

### Polling map changes

The first reader establishes the baseline. Headless sessions start with the first `session_info` snapshot. On the `codex-studio-change-feed` branch, Studio takes that first snapshot when sharing starts, so later reads can see changes made before the panel opened. Neither host replays edits from before the baseline. Call with `{}` to get the current `events.epoch` and `events.cursor` with an empty `entries` list. Pass both values back on the next call. For example, given the corresponding values from a snapshot, the arguments would be

```json
{"epoch":"900fd59a2cfb4f8f5f16deab87b3e513","since":"7"}
```

The read requires no write grant. Each response gives a new position in `events`. Keep the epoch and cursor together. A poll with the current position has an empty list. Reads are independent and never consume another client’s events. A bridge can disconnect and resume polling while the hosting session lives. Restarting a host, restarting sharing in Studio or reopening the session for an upgrade creates a fresh random 128-bit epoch. This public identifier grants no access.

The host retains at most 16 events. Each has a decimal string `cursor`, a decimal map `revision`, an `actor` and a `kind`. A committed `edit`, `undo` or `redo` carries the history `entry` ID. Each revision of a merged gesture keeps the same entry ID. For touched paths still available in history, look up the entry in `history_list`. A `document.open` event names the new project-relative `scene`. Switching counts once, including when returning to a previous map. The destination’s earlier history is excluded. Use `revision` for optimistic edits, since a switch can advance it by more than one. Previews, refusals, saves, lease changes and view changes without a map revision do not advance the cursor.

When `events.gap` is null, `events.entries` contains all events after `since` in cursor order. A `truncated` gap returns the retained suffix only. An `epoch_changed` gap or an `ahead` cursor returns no entries. After any gap, take a new snapshot, refresh the map and resume from that snapshot’s position. A missing switch may have changed which map an edit belongs to.

The feed lives in the host session and uses the same committed log for both Studio and headless maps. It reads the bounded tail before switching and when polling. No map copies, document contents, absolute file paths or session credentials are added to events. The handshake and saved formats are unchanged.

In Studio’s **Undo History**, expand **Recent shared changes** while sharing a map. To read the same retained window over MCP, send the current epoch with `"since":"0"`. The list follows the shared session across map switches, even when the shared map is in a background tab. It shows the retained events in cursor order, including the relative path on a map switch. The panel flags older events that have left the window and warns when sharing restarts or the feed resets. The separate Undo and Redo controls still apply to the active document.

### Reading Studio's selection

On the `codex-session-selection` branch, every `session_info` response includes `selection`, even for a read-only client polling an unchanged cursor. Studio resolves the shared map by its history identity and reads that tab’s own selection without changing focus. After a committed map switch, the next read uses the destination tab. Entities deleted since the last visit to a tab are excluded.

For example, a person who selected entity 8 and then added entity 12 sees this selection through MCP.

```json
{"ids":["12","8"],"total":2,"truncated":false}
```

The primary ID, if still present, comes first. Remaining IDs follow in numeric order. All IDs are decimal strings. The list holds at most 64 IDs. `total` counts all selected entities still in the shared map and `truncated` tells the reader whether any were omitted. Studio returns an empty list with zero total and `truncated: false` for an empty selection. Headless sessions and embedded hosts without a selection provider return `null`.

Only the person controls the selection. Read again to see changes. They leave the map revision, event cursor and undo history unchanged. The host discards the snapshot after the request.

Still outstanding on this branch:
- notifications and persistent event cursors;
- other document leases, activity presence, scopes, proposals or approvals;
- path-level conflict detection (`conflict_path` only reports where a refused edit met the newer change);
- a durable edit journal or audit;
- host-crash replay.

Peter's acceptance at the top settles the Windows pipe (the default ACL plus the token) and the destructive-command list. Still undecided:

- the history cap;
- whether prefab and script editing join the command layer before or after Phase 2.
