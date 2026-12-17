# Project upgrades

A Patina project made with an older Patina should open in a newer one. Each durable format a project keeps carries its own version. The module that owns a format registers small steps that each move it up one version (version 1 to 2, then 2 to 3). A thin orchestrator in `engine_upgrade` finds the old files, runs the right steps, checks the result and reports everything before anything is written.

## Versions in this source revision

For an installed build that supports project upgrades, check its **Project upgrade** report or the formats listed by `project_upgrade` with `operation: "dry_run"`.

| Format | Files | Version key | Current | Upgrades from |
| --- | --- | --- | --- | --- |
| Project manifest (`patina.project`) | `patina.project.json` | `format_version` (missing = 0) | 1 | 0, including no manifest at all |
| Map (`patina.scene`) | `*.scene.json` | `schema_version` (missing = 1) | 3 | 0, 1, 2 |
| Prefab (`patina.prefab`) | `prefabs/**/*.prefab.json` (any case) | `schema_version` (required) | 2 | 0, 1 |
| Sprite recipe (`patina.sprite_recipe`) | `*.sprite.json` | `version` (required) | 1 | (first version) |
| Sprite import settings (`patina.sprite_import_settings`) | `*.ase.import.json`, `*.aseprite.import.json` | `schema_version` (missing = 1) | 1 | (first version) |
| Lighting sidecar (`patina.lighting_sidecar`) | `*.lighting.json`, `*.proxy.json` | `version` (required) | 1 | (first version) |
| Material (`patina.material`) | `*.material.json` | `version` (missing = 0) | 1 | 0 |
| Audio loop sidecar (`patina.audio_loop_sidecar`) | `<track>.wav.meta.json`, `<track>.ogg.meta.json` | `version` (missing = 0) | 1 | 0 |

The sprite formats are at their first version, so they have no steps yet. Sprite files also live outside projects, so a folder holding only sprite files is not offered a manifest. An Aseprite sheet export saved under a `.sprite.json` name (top-level `frames` and `meta`, no `version`) is not a recipe, and is left out of the plan. Registering them means a newer file blocks the upgrade and is reported in the same place as every other format, and the next change to one of them adds its step beside it. They are registered by their owning crates (`engine_sprite_import`, `engine_aseprite`, `engine_sprite`), and `engine_sprite::upgrade::project_registry()` adds them to `engine_scene`'s formats. That combined registry is the one Studio and MCP use.

Materials and audio loop sidecars recorded no version before main. Their version 0 is that unversioned layout, which this build still reads, so the upgrade's only step records `version: 1`. A material is rewritten the way Studio saves it, with the same definition. A loop sidecar keeps every key, including ones the engine does not read. `engine_material` and `engine_assets` register them. Saving an edited material or loop also writes version 1, but saving an unedited material writes nothing. The definition that Studio's material editor and MCP's `material_edit` give carries no version (only the file does), so a `version` key in it is refused as unknown. After an upgrade or a restore, Studio reopens the materials it held open from the rewritten files. A newer version is refused by Studio's material editor and loop tab, MCP's `material_*` and `sound_loop` tools, and the game's material loader, and it blocks the upgrade. Preview 1 refuses a material with a `version` key, so a material saved or upgraded on main no longer opens in Preview 1. Preview 1 ignores keys it does not know, so it still plays a version 1 loop sidecar. Preview 1's own materials are kept in [`testdata/upgrade/preview1/materials`](../testdata/upgrade/preview1/README.md). No Preview 1 loop sidecar was kept, so the test sidecar is [constructed](../testdata/upgrade/constructed/README.md) to match what Preview 1 Studio's loop tab wrote.

### Maps and prefabs

New maps use schema 3. Prefabs stay at schema 2. Opening an older file reads it in memory. Ordinary Save keeps the destination's schema. If an edit needs a newer schema, Save leaves the file untouched and keeps the edit in memory. MCP returns `upgrade_required` with the field path and required version.

**Tile filters (1 → 2).** This step records `"target": "entity"` on each existing `engine.tile_surface_filter`, including prefab overrides. A filter inherited without an override stays in the prefab. The upgrade reports each changed filter and keeps extension keys. A conflicting hand-written target blocks the step. Version 0 goes through version 1 first. The [constructed map and prefab](../testdata/upgrade/constructed/tile-filter-v1/README.md) cover this change.

Saving a painted target or a new tile selection override that inherits its target from a prefab needs at least schema 2. A version 1 map would silently pin such an override to `entity` on reopen. Choose `entity` explicitly to keep that behaviour, or upgrade before editing the selection.

**Game projection (2 → 3).** This map-only step keeps top-down play and all authored coordinates. The [version 2 Meadowbrook map](../testdata/upgrade/constructed/game-projection-v2/README.md) illustrates the default. An absent `properties.game_projection` means `orthogonal` and stays absent. An existing `orthogonal` value survives. Any other value in an older map, including `null` or `isometric_2_to_1`, blocks opening and upgrading. Preserve the original file and move the conflicting custom property to a different key before retrying.

To play in diamond projection, upgrade the map first. Then set **Game projection** to `isometric_2_to_1` and save. The editor's temporary view is independent. Adding the field to an older map requires schema 3 even if you explicitly select `orthogonal`. If Save reports `upgrade_required`, undo the projection edit, save any other changes, review and apply the upgrade, then repeat the edit. Over MCP, use `scene.property.set` in `transaction_apply` with `field: "game_projection"`. Removing the field restores the top-down default.

Older project readers refuse maps above their supported schema. Restore the upgrade backup to return to the original bytes. Upgrading a project leaves existing exports alone. When exporting again, use the matching player from this build. If you set `PATINA_WEB_PLAYER` or `PATINA_NATIVE_PLAYER` yourself, rebuild that player too. An older player can ignore the diamond setting.

Save As and direct SDK saves check the schema before replacing a destination without a recorded baseline. The check uses the upgrade inspector's 64 MiB file limit. If the destination is larger, choose a new filename to keep both copies.

Upgrading leaves asset paths alone. A path with `\` between folders (for example `behaviors\guide.pscript`) fails validation, Play and export. Preview 1 accepted hand-edited paths like these. Fix them separately so you can review the changes.

- the shared map command "Use / in asset paths" (`asset_paths.use_slash` in `transaction_apply`, and a button on the problem in Studio's Problems list) rewrites each path an entity holds itself when its `/` form is a valid project path. It is one undo step, with a dry run that lists what it rewrites and what it leaves.
- a path whose `/` form is still refused (a drive letter, `..`), or one an entity inherits from its prefab, stays a validation problem to change by hand. With nothing left to fix, the command is refused (`nothing_to_change` over MCP).
- the upgrade report warns on each such map, even at the current version, and names the paths the fix would leave. The map format's `advise` checks only the paths entities hold themselves, against the components Studio and MCP open maps with: a path inherited from a prefab file, and components a game registers in its own code, show up in validation instead.

The test map is [constructed](../testdata/upgrade/constructed/README.md) from Preview 1's Meadowbrook.

### Project manifests

For a Preview 1 project without `patina.project.json`, upgrading creates the manifest and brings each map through versions 2 and 3.

- `default_scene` names the map Patina opened first, usually `scenes/meadowbrook.scene.json`. Otherwise it names the first map directly inside a top-level `maps` or `scenes` folder.
- `include_sample_assets: true` keeps the sample catalog older projects show.
- `format_version: 1` identifies the manifest version.

An existing unversioned manifest keeps its keys, including `name` and script `triggers`. The upgrade fills in missing settings. With a valid `default_scene`, the MCP server opens the project without `--scene`. If the scan finds no map, the report warns that you still need `--scene`. The [Preview 1 fixtures](../testdata/upgrade/preview1/README.md) come from real projects.

New projects start current. New empty projects, Studio's sample project and the distribution's Meadowbrook template all carry `format_version: 1`. A project whose manifest has a newer `format_version` (or one that is not a whole number) is refused when it is opened, by both Studio and the MCP server, with or without `--scene`. Nothing in it is read or written.

### Other project data

- Scripts (`.pscript`) have no version, so their compiler reports anything it no longer accepts.
- Save archives keep their own per-game migrations (`engine_save::Migrations`).
- Cooked destruction structures (`*.structure.json`) are not registered. They have no version field, and adding one is a format change of its own, with its step. No older project holds one, because destruction landed on main after Preview 1, so for now the cook and its shared check (which refuses unknown fields) are the guard.
- Recordings are not registered: destruction journals and save diffs (binary, with a magic number and a version byte), camera replays (`ReplayHeader::version`), debug replays (`schema_version`) and network replay journals (`NetReplayJournal::format_version`; versions 1 to 4 are read). Each refuses a version it does not read. A recording captures one build's simulation, so converting it would not reproduce the same run. The binary ones also fall outside the registry, whose steps read and write JSON documents.

## How an upgrade runs

1. **Inspect, or dry-run.** The project folder is scanned. The scan skips links, dot folders (such as `.patina-upgrade`) and the top-level `exports` and `target` folders. Source-art folders that Studio's Files panel hides, such as `art`, are scanned, because sprite files the engine loads live there. Names that are not UTF-8, folders deeper than 32 levels and unreadable entries are listed as skipped. A required file that exists as a link or folder blocks the upgrade rather than being created over. Each file is matched to the one format that owns it. The steps then run on a copy in memory, and the format's own reader checks the result. A file with a crash-recovery copy beside it (`<file>.autosave.json`) needs a decision: recover or discard those unsaved changes in Studio, or remove the copy, before upgrading, because once the file is rewritten the copy is no longer recovered over it. Nothing is written. The report lists every file with its version, its status, each step and change, warnings, anything that needs a person's decision, and a `plan_id`. A current file with a warning is listed with it; its status stays current.
2. **Blocking.** Any of the following blocks the whole upgrade, and nothing is written:
   - a file from a newer Patina (it is never rewritten);
   - a file older than the oldest version this build upgrades;
   - an unreadable file, or one that is not JSON;
   - a failed step;
   - an upgraded file that no longer loads;
   - a decision that is still needed.
3. **Apply.** Applying needs the `plan_id` of the dry run you reviewed. If the project changed since, the plan differs and the apply is refused. Only one upgrade or restore runs on a project at a time: each holds `.patina-upgrade/lock`, and a lock older than 10 minutes, left by a Patina that stopped, is taken over. Applying then:
   - copies each original into `.patina-upgrade/<id>/before/` and writes `record.json` (actor, files, SHA-256 before and after, status, full report) and `report.txt`;
   - writes each new file beside its target, checks the target's bytes again, and renames the new file into place;
   - if any write, check or rename fails, puts every original back and removes created files. A file saved by someone else during the upgrade is never replaced.
   Files already current are never rewritten. Running the upgrade again finds nothing to do.
4. **Interrupted.** If the process stops part-way, the record stays `applying`. The next inspection reports it, and no new upgrade is applied until it is restored. Restoring an upgrade that stopped before placing any file closes it as `abandoned` and touches nothing.
5. **Restore (undo).** Restore puts every original back from the backup and removes the files the upgrade created. It refuses, changing nothing, if any upgraded file was edited since, so later work is never overwritten.

## In Studio and over MCP

Studio and the MCP server run the same `engine_upgrade` operations with the same registry, so they write the same bytes and read each other's records. Both refuse to apply or restore while anything is unsaved, then read the project again from disk.

- **Studio.** Opening a project that needs an upgrade, or has one that stopped part-way, opens the Project upgrade window. It shows what would change, with Review report (the dry run), Upgrade, Check again and Not now. Earlier upgrades are listed, each applied one with Restore. File > Project upgrade… opens the same window at any time. Studio's records name the actor `studio`.
- **MCP.** The `project_upgrade` tool takes an `operation`:
  - `status`: the plan's status, counts, `plan_id` and any interrupted upgrade;
  - `dry_run`: the full report, as JSON and as `report_text`, with the registered formats;
  - `apply` with the reviewed `plan_id` (needs `--write`);
  - `restore` with a `record` ID (needs `--write`);
  - `history`, and `report` with a `record` ID.

  Failures carry the upgrade's own codes (such as `upgrade.stale_plan` or `upgrade.changed_since_upgrade`) with a hint, and `unsaved_changes` or `permission_denied` from the session.
- **An older project without `--scene`.** If an older project has no manifest (as in Preview 1), or its manifest names no map, the server starts with only `project_upgrade` and `docs_search`. A writable one holds the project's writer lock, as a scene session does. Applying the upgrade opens the map the new manifest names and announces the full tool list. If the manifest still names no map, the result says why in `scene_error`. A manifest that names a bad map is refused at start as before, since upgrading would not fix it. With `--scene`, the map opens as before and `project_upgrade` is one of its tools.
- **If reopening fails.** The files have changed by then. MCP returns `reopen_failed` with what was done in `result`, keeps the session's archive and takes its writer lock back if it can. Studio keeps the project open as it was, so the upgrade can still be restored from the window.

## Adding a format or a version

The owning crate implements `engine_upgrade::Format`. It supplies:

- an ID, a name and the current version;
- which paths the format owns;
- where the version is kept, and what a missing version means;
- its adjacent `Step`s;
- optionally `required_path`, for a file every current project has;
- `finish`, which checks a document with the crate's own reader and returns the text to write;
- optionally `advise`, warnings about a document at the current version that no step changes but the user should act on. They never change the file, its version or its status.

The format is registered next to the others. Studio and MCP share `engine_sprite::upgrade::project_registry()`, which starts from `engine_scene::upgrade::project_registry()`. A crate `engine_scene` cannot depend on registers through the same trait, as the sprite crates do. Registration refuses duplicate IDs, steps at or past the current version, repeated steps and gaps in the chain.

Steps work on `serde_json::Value`, so keys a step does not know are kept. A format change ships its step, an old fixture and tests in the same change (see AGENTS.md).

## Code and API compatibility

This system upgrades project data, not Rust source. A game written in Rust against Patina's crates follows their changelogs and deprecation notes. Nothing rewrites source code automatically.
