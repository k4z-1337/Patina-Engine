# Project upgrades

A Patina project made with an older Patina should open in a newer one. Each durable format a project keeps carries its own version. The module that owns a format registers small steps that each move it up one version (version 1 to 2, then 2 to 3). A thin orchestrator in `engine_upgrade` finds the old files, runs the right steps, checks the result and reports everything before anything is written.

## Versions in this source revision

For an installed build that supports project upgrades, check its **Project upgrade** report or the formats listed by `project_upgrade` with `operation: "dry_run"`.

| Format | Files | Version key | Current | Upgrades from |
| --- | --- | --- | --- | --- |
| Project manifest (`patina.project`) | `patina.project.json` | `format_version` (missing = 0) | 1 | 0, including no manifest at all |
| Map (`patina.scene`) | `*.scene.json` | `schema_version` (missing = 1) | 4 | 0, 1, 2, 3 |
| Prefab (`patina.prefab`) | `prefabs/**/*.prefab.json` (any case) | `schema_version` (required) | 3 | 0, 1, 2 |
| Sprite recipe (`patina.sprite_recipe`) | `*.sprite.json` | `version` (required) | 1 | (first version) |
| Sprite import settings (`patina.sprite_import_settings`) | `*.ase.import.json`, `*.aseprite.import.json` | `schema_version` (missing = 1) | 1 | (first version) |
| Lighting sidecar (`patina.lighting_sidecar`) | `*.lighting.json`, `*.proxy.json` | `version` (required) | 1 | (first version) |
| Material (`patina.material`) | `*.material.json` | `version` (missing = 0) | 1 | 0 |
| Audio loop sidecar (`patina.audio_loop_sidecar`) | `<track>.wav.meta.json`, `<track>.ogg.meta.json` | `version` (missing = 0) | 1 | 0 |

The sprite formats are at their first version, so they have no steps yet. Sprite files also live outside projects, so a folder holding only sprite files is not offered a manifest. An Aseprite sheet export saved under a `.sprite.json` name (top-level `frames` and `meta`, no `version`) is not a recipe, and is left out of the plan. Registering them means a newer file blocks the upgrade and is reported in the same place as every other format, and the next change to one of them adds its step beside it. They are registered by their owning crates (`engine_sprite_import`, `engine_aseprite`, `engine_sprite`), and `engine_sprite::upgrade::project_registry()` adds them to `engine_scene`'s formats. That combined registry is the one Studio and MCP use.

Materials and audio loop sidecars recorded no version before main. Their version 0 is that unversioned layout, which this build still reads, so the upgrade's only step records `version: 1`. A material is rewritten the way Studio saves it, with the same definition. A loop sidecar keeps every key, including ones the engine does not read. `engine_material` and `engine_assets` register them. Saving an edited material or loop also writes version 1, but saving an unedited material writes nothing. The definition that Studio's material editor and MCP's `material_edit` give carries no version (only the file does), so a `version` key in it is refused as unknown. After an upgrade or a restore, Studio reopens the materials it held open from the rewritten files. A newer version is refused by Studio's material editor and loop tab, MCP's `material_*` and `sound_loop` tools, and the game's material loader, and it blocks the upgrade. Preview 1 refuses a material with a `version` key, so a material saved or upgraded on main no longer opens in Preview 1. Preview 1 ignores keys it does not know, so it still plays a version 1 loop sidecar. Preview 1's own materials are kept in [`testdata/upgrade/preview1/materials`](../testdata/upgrade/preview1/README.md). No Preview 1 loop sidecar was kept, so the test sidecar is [constructed](../testdata/upgrade/constructed/README.md) to match what Preview 1 Studio's loop tab wrote.

### Maps and prefabs

New maps use schema 4 and new prefabs schema 3. Opening an older file reads it in memory. Ordinary Save keeps the destination's schema. If an edit needs a newer schema, Save leaves the file untouched and keeps the edit in memory. MCP returns `upgrade_required` with the field path and required version.

**Tile filters (1 → 2).** This step records `"target": "entity"` on each existing `engine.tile_surface_filter`, including prefab overrides. A filter inherited without an override stays in the prefab. The upgrade reports each changed filter and keeps extension keys. A conflicting hand-written target blocks the step. Version 0 goes through version 1 first. The [constructed map and prefab](../testdata/upgrade/constructed/tile-filter-v1/README.md) cover this change.

Saving a painted target or a new tile selection override that inherits its target from a prefab needs at least schema 2. A version 1 map would silently pin such an override to `entity` on reopen. Choose `entity` explicitly to keep that behaviour, or upgrade before editing the selection.

**Game projection (2 → 3).** This map-only step keeps top-down play and all authored coordinates. The [version 2 Meadowbrook map](../testdata/upgrade/constructed/game-projection-v2/README.md) illustrates the default. An absent `properties.game_projection` means `orthogonal` and stays absent. An existing `orthogonal` value survives. Any other value in an older map, including `null` or `isometric_2_to_1`, blocks opening and upgrading. Preserve the original file and move the conflicting custom property to a different key before retrying.

To play in diamond projection, upgrade the map first. Then set **Game projection** to `isometric_2_to_1` and save. The editor's temporary view is independent. Adding the field to an older map requires schema 3 even if you explicitly select `orthogonal`. If Save reports `upgrade_required`, undo the projection edit, save any other changes, review and apply the upgrade, then repeat the edit. Over MCP, use `scene.property.set` in `transaction_apply` with `field: "game_projection"`. Removing the field restores the top-down default.

**Space (map 3 → 4, prefab 2 → 3).** This step records which coordinate space a document was made in, ahead of 3D scenes. It changes only the version. An absent `properties.space` in a map, or root `space` key in a prefab, means `2d` and stays absent, so a 2D project looks and plays the same. The space is chosen when a document is created. No edit or save changes it.

The step reserves some names that older versions treated as ordinary extra data. In a map or prefab from before this step, these block opening and upgrading with `legacy_space_conflict` and the path of the key:

- a `space` property on a map, or a root `space` key in a prefab, with any value except `2d`
- `rotation_xyzw` or `scale_z` on `engine.transform`
- the components `engine.camera3d`, `engine.light3d`, `engine.mesh3d`, `engine.linear_motion3d` and `engine.overlay2d`

Patina never wrote any of these, so they come from a hand edit or a tool. Keep a copy of the file, rename the key in a text editor and open it again. A JSON object that names the same key twice is also refused, because reading it would silently drop one of the values. Remove the one you do not want.

Studio and MCP edit both kinds. 3D maps also play and run in debug sessions. Export, streaming and replay pins work with 2D documents only. They refuse a 3D map with `scene_space_unsupported` and a 3D prefab with `prefab_space_unsupported`, and leave the file as it is. A build of `engine_scene` without its `mesh3d` feature refuses to open a 3D document with the same codes. A 3D map holds no tile layers: one that does is refused with `space_unsupported`. An LDtk level cannot import as a 3D map. The [constructed version 2 prefab](../testdata/upgrade/constructed/space-v2/README.md) and the Preview 2 projects cover this step.

Older project readers refuse maps above their supported schema. Restore the upgrade backup to return to the original bytes. Upgrading a project leaves existing exports alone. When exporting again, use the matching player from this build. If you set `PATINA_WEB_PLAYER` or `PATINA_NATIVE_PLAYER` yourself, rebuild that player too. An older player can ignore the diamond setting.

Save As and direct SDK saves check the schema before replacing a destination without a recorded baseline. The check uses the upgrade inspector's 64 MiB file limit. If the destination is larger, choose a new filename to keep both copies.

Upgrading leaves asset paths alone. A path with `\` between folders (for example `behaviors\guide.pscript`) fails validation, Play and export. Preview 1 accepted hand-edited paths like these. Fix them separately so you can review the changes.

- the shared map command "Use / in asset paths" (`asset_paths.use_slash` in `transaction_apply`, and a button on the problem in Studio's Problems list) rewrites each path an entity holds itself when its `/` form is a valid project path. It is one undo step, with a dry run that lists what it rewrites and what it leaves.
- a path whose `/` form is still refused (a drive letter, `..`), or one an entity inherits from its prefab, stays a validation problem to change by hand. With nothing left to fix, the command is refused (`nothing_to_change` over MCP).
- the upgrade report warns on each such map, even at the current version, and names the paths the fix would leave. The map format's `advise` checks the paths entities hold themselves using the components Studio and MCP open maps with. Validation also covers paths inherited from prefabs and components a game registers in its own code.

The test map is [constructed](../testdata/upgrade/constructed/README.md) from Preview 1's Meadowbrook.

### Project manifests

For a Preview 1 project without `patina.project.json`, upgrading creates the manifest and brings each map through versions 2, 3 and 4.

- `default_scene` names the map Patina opened first, usually `scenes/meadowbrook.scene.json`. Otherwise it names the first map directly inside a top-level `maps` or `scenes` folder.
- `include_sample_assets: true` keeps the sample catalog older projects show.
- `format_version: 1` identifies the manifest version.

An existing unversioned manifest keeps its keys, including `name` and script `triggers`. The upgrade fills in missing settings. With a valid `default_scene`, the MCP server opens the project without `--scene`. If the scan finds no map, the report warns that you still need `--scene`. The [Preview 1 fixtures](../testdata/upgrade/preview1/README.md) come from real projects.

New projects start current. New projects, empty or playable, Studio's sample project and the distribution's Meadowbrook template all carry `format_version: 1`. A project whose manifest has a newer `format_version` (or one that is not a whole number) is refused when it is opened, by both Studio and the MCP server, with or without `--scene`. Nothing in it is read or written.

### Other project data

- Scripts (`.pscript`) have no version, so their compiler reports anything it no longer accepts.
- Save archives keep their own per-game migrations (`engine_save::Migrations`).
- Cooked destruction structures (`*.structure.json`) are not registered. They have no version field, and adding one is a format change of its own, with its step. No older project holds one, because destruction landed on main after Preview 1, so for now the cook and its shared check (which refuses unknown fields) are the guard.
- Recordings have their own version checks outside the registry. Destruction journals and save diffs use a binary magic number and a version byte. Camera replays use `ReplayHeader::version`, debug replays use `schema_version` and network replay journals read versions 1 to 4 of `NetReplayJournal::format_version`. Each refuses unsupported versions. A recording captures one build's simulation, so converting it would not reproduce the same run.

## How an upgrade runs

**Filesystem locks.** Even opening an existing project read-only requires working locks. If `upgrade.lock_failed` reports `ENOLCK` (no locks available), Patina refuses to proceed without a lock. Preserve unsaved work and wait for all writers to finish. Copy the entire project, including the hidden `.patina-upgrade/` journal directory, to a local volume that supports locking. Open the copy and check its upgrade status.

On Windows, a reader on a writable project shares the root folder with ordinary saves. The first upgrade can create `.patina-upgrade/access` only after all readers release the folder. A read-only account can still inspect a pristine project. A different account trying to write there may have to wait for that read to finish. After the access file exists, readers and writers coordinate on that file.

**Inspect.** Studio and MCP scan regular project files, including source art. They skip links, dot folders, host locks and the top-level `exports` and `target` folders. The report notes unreadable entries, non-UTF-8 names and folders deeper than 32 levels. A link or folder at a required file path blocks creation.

Each registered owner reads its document, reports the version and runs adjacent steps on a copy in memory. The owner reopens the proposed bytes before offering them. Unknown versions, unreadable input, ambiguous owners, invalid output or unresolved decisions block the entire operation. Recover or discard any `<file>.autosave.json` beside a file that would change. A warning on a current document leaves it current.

**Review.** The report includes versions, proposed changes, warnings and decisions. Compare `plan.inputs` to `plan.outputs` in the MCP dry run. Each output names its owner, action (`create`, `replace` or `retire`), encoding and the byte count and SHA-256 before and after. `null` means the file is absent. An empty file has a length of zero and its own hash. `plan.storage.backup_bytes` and `plan.storage.staged_bytes` count file contents in the dry run. The `status` and `apply` responses put `storage` at the top level. Allow extra space for the journal and filesystem. Each file is limited to 64 MiB and the combined backup and staging data to 512 MiB.

**Apply.** Save pending work first. Supply the exact `plan_id` from the review. The ID covers the paths seen by the steps, every recognized input including unchanged documents, expected absences, step versions and proposed results. Even a whitespace-only save on a current manifest can invalidate it. Run a fresh dry run after any change or when switching builds.

Patina takes a writer lock and rechecks the review. It saves the originals under `.patina-upgrade/<id>/before/`, writes `record.json` and `report.txt`, and verifies the backups and staged files. The journal records the actor, hashes, status and publication order. Companion writes precede primary documents. Retirements come last. A successful upgrade leaves current files alone. Inspect again to confirm there are no further changes.

**Publishing files.** Upgrades create new files without overwriting a competing save. Native **New Project** uses the same rule for `patina.project.json`, which it publishes after writing `scenes/main.scene.json`. On Unix filesystems that support neither exclusive rename nor hard links, Patina creates the destination exclusively, writes the reviewed bytes and syncs the file. The upgrade lock blocks other Patina readers. An interruption during the copy can leave a partial file. Keep a separate copy before reconciling it.

File contents must sync successfully on every host. Unix hosts also sync parent directories after publication. Directory sync is best effort only where the host or filesystem lacks support. Patina reports I/O failures.

**Recovery.** An interrupted apply or restore keeps the project closed to normal readers. Preserve the entire journal and any later edits. External tools do not share Patina’s writer lock. Keep a separate copy of any conflicting save and reconcile it before retrying. A damaged backup needs attention before recovery can finish. Recovery can close an attempt as abandoned if it stopped before changing any files.

| Error | What to check |
| --- | --- |
| `upgrade.recovery_required` | Patina published no project files or put the prior bytes back. It could not confirm the rollback was synced or the journal was closed. Check the volume and the record status. |
| `upgrade.record_unconfirmed` | Patina published the complete set of files but could not confirm the final journal update. Check which version is present before editing or repeating the operation. |
| `upgrade.rollback_incomplete` | Patina could not put every file back safely. Keep a copy of the named file and compare it with the record and its backup before resolving the conflict. |

For these errors MCP reports `mutated: null` and `mutation: "possibly_partial"`. Check `project_upgrade` with `operation: "status"` and `operation: "history"` before retrying. If the record is interrupted, resolve any conflicts and run `operation: "restore"` with that `record` ID in a writable session. Check status again before resuming work.

**Busy folder.** If `upgrade.busy` names `.patina-upgrade/lock`, let the other writer finish. After an older writer stops unexpectedly, allow ten minutes for its lock to expire. An incomplete marker or a timestamp ahead of the local clock uses the file’s last modification time. A running writer still holds an operating system lock. Keep the journal in place.

**Undo.** Restore validates the backup and affected paths, works in reverse publication order, removes created files and reinstates retired files. It refuses to overwrite an unrelated edit. With the same inputs, options and build, the next inspection offers the original plan ID. Recovery supports [version 1 journals](../testdata/upgrade/constructed/upgrade-record-v1/README.md). New journals use version 2 to track retired files, directory creation and interrupted restores. Use the same or a newer build for recovery.

Earlier records may include names such as `scenes/aux.scene.json` that Windows cannot open. Their history remains readable. If restore reports `upgrade.unsafe_path`, restore the project and its backup on the original filesystem before renaming the file. An upgrade can replace an existing primary document under its exact name on a filesystem that supports it. A conflicting spelling, including a directory that differs only in case, blocks the review. New files and all companions require portable paths.

Preview 2 could record a literal backslash in a Unix filename. A completed version 1 record with an unambiguous name such as `scenes/chapter\intro.scene.json` can be read as history. Automatic restore refuses that name on every platform. Preserve the journal and recover the original file from the backup on the original Unix filesystem. Ambiguous names, including paths that would traverse a parent directory or alias another file, can still block opening.

## In Studio and over MCP

Studio and the MCP server run the same `engine_upgrade` operations with the same registry, so they write the same bytes and read each other's records. Both refuse to apply or restore while anything is unsaved, then read the project again from disk.

- **Studio.** Opening a project that needs an upgrade, or has one that stopped part-way, opens the Project upgrade window. It shows what would change, with Review report (the dry run), Upgrade, Check again and Not now. Earlier upgrades are listed, each applied one with Restore. File > Project upgrade… opens the same window at any time. Studio's records name the actor `studio`.
- **MCP.** Set the `operation` argument of `project_upgrade` to one of the following values.
  - `status` returns the plan's status, counts, `plan_id` and any interrupted upgrade. After a different host applies or restores an upgrade, this operation also reloads a clean read-only session. A successful reload reports `workspace` and `scene`.
  - `dry_run` returns the full report as JSON and as `report_text`, with the registered formats.
  - `apply` takes the reviewed `plan_id` and requires `--write`.
  - `restore` takes a `record` ID and requires `--write`.
  - `history` lists records. Use `report` with a `record` ID to inspect one.

  Failures carry the upgrade's own codes (such as `upgrade.stale_plan` or `upgrade.changed_since_upgrade`) with a hint, and `unsaved_changes` or `permission_denied` from the session.
- **Opening a project.** A project without a default map can open for upgrade with just `project_upgrade` and `docs_search`. Supplying `--scene` selects a specific map. During an interruption, even an explicit selection waits in the recovery workspace. Restore the named record in a writable session. Patina then opens the selected map, or the manifest’s default when there was no selection. The server announces the full tool list when a map opens. If a writable apply or restore has no map to open, check `scene_error`. A read-only `status` request stays in the upgrade workspace until a map is available. A broken default map is still an error on ordinary startup.
- **After another window upgrades the project.** If `upgrade.generation_changed` blocks a read-only session, run `project_upgrade` with `operation: "status"` and retry the read. If the selected map cannot be loaded, `upgrade.refresh_failed` preserves the prior session. Correct the file and retry status. For writable or Studio-hosted sessions, preserve edits and reopen the project. Studio can undo edits in the active document. If a script tab is inaccessible, use Save Scene As in an empty folder outside the project to copy the current map and edited scripts. Check other drafts separately before closing.
- **If the project folder disappears.** `upgrade.project_missing` means the folder has moved or its drive is disconnected. Leave Studio open to keep unsaved changes in memory. Restore the folder to its original path, then check `project_upgrade` with `operation: "status"` and retry the save. Studio skips autosaves while disconnected.
- **Before a session opens.** A project writer lock or upgrade error at startup produces one JSON line on stderr, exit status 1 and empty stdout in stdio, batch and host modes. For `project.writer_lock_failed`, check write access to `.patina-mcp.lock`, competing writers and filesystem locking. For `upgrade.busy`, wait for the named operation to finish and retry. A new project needs no recovery journal. A populated backup folder without a readable record can block startup. For `upgrade.no_record` or `upgrade.backup_damaged`, keep the journal directory and recover the originals from a trusted copy. Use the newer build for `upgrade.future_record`. Only an interrupted transaction with readable records opens the in-tool recovery path.
- **New Project.** If `project_history` with `operation: "persist"` saves the files but cannot open the scene, `mutated: true` confirms the save. Keep the files and resolve the reported cause before reopening. If publication may have left incomplete files, `mutated: null` and `mutation: "possibly_partial"` mean you should back up and inspect the folder. In either case `project_info` can still read the creation draft.
- **If reopening after an upgrade fails.** The files have changed by then. MCP returns `reopen_failed` with what was done in `result`, and keeps the session's archive and writer lock. Studio keeps the project open as it was, so the upgrade can still be restored from the window.

## Adding a format or a version

The owning crate implements `engine_upgrade::Format`. Register a stable ID, name, paths, version rules and adjacent `Step` functions. Use `required_path` to synthesize a missing document and `advise` for warnings that need no migration.

The default `decode` reads JSON. The default `encode` uses `finish` to validate the result and return text. Alternate codecs can use the original bytes supplied to `encode` to retain annotations. Return `EncodedDocument` with a text or binary primary. Declare the namespace with `owns_companion` before proposing a `Companion`. A replacement or retirement must identify the original by SHA-256. Decode the complete document so that a step can preserve unknown keys. When a companion fails validation, the issue’s `path` identifies that file and `expected` and `got` explain the mismatch. Overlapping paths, private folders and paths outside the project are refused.

Check the issue code before retrying an upgrade.

| Issue | What to check |
| --- | --- |
| `upgrade.not_json` or a format’s own decode error | Check the source bytes and the decoder for this version. |
| `upgrade.step_failed` | Check the failing adjacent version step. |
| `upgrade.result_invalid` | The encoder failed or the owner could not reopen the result at the current version. |
| `upgrade.invalid_output_path`, `upgrade.output_conflict` | Give each output a safe, distinct path. |
| `upgrade.unowned_output` | Check the primary document’s companion reference and the owner’s claim. |
| `upgrade.stale_output`, `upgrade.unreadable` | Check the companion’s existence, contents, access and expected hash. |
| `upgrade.file_too_large`, `upgrade.transaction_too_large` | Check the per-file and combined byte limits above. |

For a complete review use `UpgradePlan::outputs` and `output_bytes(path)`. `writes()` remains the text-only view. For an existing project, a native host should hold `engine_upgrade::fs::project_read` for the whole load. Use `with_project_read` only if the operation also handles a missing folder. It runs the closure without a guard when the folder is absent. Release the guard before applying or restoring.

The format is registered next to the others. Studio and MCP share `engine_sprite::upgrade::project_registry()`, which starts from `engine_scene::upgrade::project_registry()`. A crate `engine_scene` cannot depend on registers through the same trait, as the sprite crates do. Registration refuses duplicate IDs, steps at or past the current version, repeated steps and gaps in the chain.

Steps work on `serde_json::Value`, so keys a step does not know are kept. A format change ships its step, an old fixture and tests in the same change (see AGENTS.md).

## Code and API compatibility

This system upgrades project data. A game written in Rust against Patina's crates follows their changelogs and deprecation notes. Nothing rewrites source code automatically.
