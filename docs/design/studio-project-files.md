# Project Files in Patina Studio

A creator opens a village map, follows a guide character to its script, edits its greeting, and returns to the same map cell. **Files** gives that workflow a home alongside the map tools. It also makes the rest of a project visible and editable without asking a beginner to learn a directory layout first.

## The sidebar and documents

- Put a labeled **Files** entry beside **Map** in Simple mode. Files shows the project's folder tree with familiar starting folders such as Maps, Scripts, Sprites, Sounds, Prefabs and Libraries. Preserve user-created folders. A filter finds names and paths; clearing it restores the previous expansion and selection.
- Each row identifies the item type by name or icon and accessible text. Expose **Unsaved**, **Missing** and the number of problems in text as well as visually. **Missing** means the project has no such file (`engine_sprite::project_checks::script_present`, the line validation draws); a script file Studio could not load (not UTF-8 text, unreadable, over the size cap) is listed as present, as MCP's `project_files` lists it, its problem is shown in validation's words, and opening it refuses with that reason instead of making up a draft. One click selects an item. Enter or double-click opens it in a document tab. A context menu exposes the same actions that a mouse user can perform by dragging.
- Keep one working document per asset identity across the tree, tabs, Inspector and Problems. Selecting an open asset focuses its existing tab. On return, restore the map camera/selection, text cursor, scroll position, undo history and outstanding changes. A malformed script draft stays in its editor and remains repairable. Show draft and running-preview revisions when they differ.
- At 1024×640, Files and the contextual map panel share the left side. Changing between them preserves the map. Advanced can dock the tree beside other panels. Give overflowing document tabs a named menu listing their full titles, paths and unsaved state. Disambiguate files with identical names by their parent folders.
- Arrow keys traverse and expand the visible tree, Home/End move to its endpoints, and typing filters when the filter has focus. Keep the existing Ctrl+P command palette. Add **Find project file** as a command and menu item. Tab reaches the selected document. Escape closes a menu or preview and restores focus to the invoking row.

## What opens when a creator chooses a file

| Asset | Primary editing surface | First meaningful edit |
| --- | --- | --- |
| Map or scene | Map workspace with Tiles, Place, Inspector and Play | Paint a cell or place a prefab, save, reopen and play the change. |
| Patina Script | One script document with Cards, Text, Problems and local F1 help | Change a greeting through Cards, see it in Text and hear or read it in the running scene. |
| Prefab or character | Inspector for registered components, assets and script parameters | Change a shared default, see its instances update and preserve explicit instance overrides. |
| Sprite, sheet or animation | Image preview with frame strip, timing, origin and playback | Adjust frame duration or foot pivot and preview the same result on the map. Offer **Open original** for editing pixels in an external art tool. |
| Sound or music | Play/stop preview, loop points, level and routing properties | Change a loop range and audition it. Keep the imported recording intact when editing playback settings. |
| Project settings and libraries | Typed settings and package inspector with version, compatible engine, license and source | Change a project setting and undo it. Open a project-owned script for editing. Update a pinned dependency explicitly, or make an editable local copy and show which references use it. |

The same document model feeds both source and graphical views when a format has both. For an unrecognized type, show the filename, containing folder and **Open externally**. Studio can add more editors without changing the meaning of a tab or a project reference.

## Saving, moving and recovering work

**Save** writes the active asset; **Save All** identifies any file that failed and leaves its draft open. Closing a dirty document offers Save, Discard and Cancel. Opening another file is never an implicit discard. An external change to a clean document can reload it; a dirty one offers to compare disk and draft and keep either version or save a copy. Existing crash recovery should identify the affected document.

File actions include New from template, Rename, Move, Duplicate, Move to Trash, Reveal in folder and Copy relative path. Use project-relative locations and stable identities for references when the format supports them. Every file action, script save and load, asset field and scene-relative tileset path stays inside the project folder (`engine_scene::project_path`): absolute paths, drive letters, `..` past the project folder and symlinks leading out are refused with a validation error, and asset fields are checked by the registry, so MCP and the Inspector refuse them too. Preflight rename and move against name collisions, case-only changes and referenced assets. Show the dependent maps, scripts, prefabs and open drafts that will change. Apply the operation and reference updates together, or recover the prior state on failure. A renamed or moved script is re-pointed in every map and every prefab in the project's file list (`engine_scene::file_ops`, shared by Studio and MCP's `project_file_edit`). A map Studio holds (the open map and maps open in other tabs; MCP holds only its open map) gets the `patina.behavior.asset` edits on its own undo stack, one step per map, and is left unsaved. Every other map is rewritten on disk. It must be a regular file of at most `MAX_REFERENCE_MAP_BYTES` (32 MiB) that parses as a scene. It is read whole as the file that was checked, through the same bounded read as recovery copies (`document::read_regular_text`), no further than the limit plus one byte: a map grown past the limit or swapped for another file after its check is refused as unreadable, never re-pointed from its first 32 MiB or from the other file. The check before writing reads the same way. Only the references' text changes, and the rest of the file stays byte for byte, unknown keys included. The operation is refused before anything changes, with a stable code naming the map, when a map:

- cannot be read (`project.references.map_unreadable`);
- mentions the script but does not parse, or comes from a newer schema (`project.references.map_unparseable`);
- holds a reference written with JSON escapes (`project.references.not_located`).

A prefab is re-pointed when its own `patina.behavior.asset` is the script. A prefab Studio holds as a draft (its tab is open; MCP holds no prefab drafts) gets the new path as an edit on the draft. Undo in that tab takes it back, and the prefab is left unsaved. Every other prefab file is rewritten on disk under the same rules as a map, with the same 32 MiB cap. Only the reference's text changes, and the rest stays byte for byte, unknown keys included. A prefab is parsed, never validated, so a component the prefab save would refuse (`UnknownField`) does not block a rename. The operation is refused before anything changes, with a stable code naming the prefab (`prefab` in MCP's error, `SceneSdkError::PrefabReference` in Rust), when a prefab:

- cannot be read (`project.references.prefab_unreadable`);
- mentions the script but does not parse, or comes from a newer schema (`project.references.prefab_unparseable`);
- holds a reference written with JSON escapes (`project.references.not_located`);
- changes on disk between being read and written (`project.references.prefab_changed`).

Maps and prefabs are written as one operation: a failure puts back every file already written. After a prefab file is rewritten, both hosts load the project's prefabs again, so instances resolve the new path in Play, validation and export. A held draft stays as the prefab file says until it is saved, so its instances resolve the old path until then. A broken prefab that never mentions the script is left alone.

Crash-recovery copies (`<file>.autosave.json`) of maps and prefabs are re-pointed too, on disk by every host: a copy is a file, never something a host holds, so Studio and MCP rewrite the same copies. Only a copy Studio would offer back is read, so a rename never changes whether one is offered:

- **A map's copy** is offered whenever it exists, so every one is re-pointed. It is read as Studio's map recovery reads it back (`document::read_map_recovery`): only a regular file of at most 32 MiB (`MAX_MAP_RECOVERY_BYTES`, the size the rename reads maps at), opened as the file that was checked, and read no further than the limit plus one byte. A copy that is a folder, a symlink or a FIFO, is over the limit, cannot be read or is not UTF-8 refuses the rename, as before.
- **A prefab's copy** is offered while it is a regular file of at most 16 MiB and no older than its prefab (`document::draft_recovery_is_current`, the rule Studio's prefab tabs use). A copy that is not offered is never read, rewritten or touched, and never blocks a rename.
- **Kept current:** when its prefab file is rewritten, an offered copy is kept no older than the file, rewritten or not, so it stays offered. Undo and a put-back after a failure do the same.

Only the reference's text changes in a copy, and the rest stays byte for byte, unknown keys included. Copies are written after the maps and prefabs, in the same operation. The operation is refused before anything changes, with a stable code naming the copy (`recovery` in MCP's error, `SceneSdkError::RecoveryReference` in Rust), when an offered copy:

- cannot be read (`project.references.recovery_unreadable`, a map's copy only, since an unreadable prefab copy is not offered);
- mentions the script but does not parse, or comes from a newer schema (`project.references.recovery_unparseable`);
- holds a reference written with JSON escapes (`project.references.not_located`);
- changes on disk between being read and written (`project.references.recovery_changed`);
- cannot be written or kept current (`project.references.write_failed`).

The dry run and the result list the copies (`recovery: [{recovery, file}]` in MCP, `ScriptReferences::recovery` in Rust), and Studio logs them. Undo File Action puts a copy back as it does a prefab file: unchanged since, it gets its bytes back; edited since (Studio autosaved again), it keeps the edit with the reference re-pointed back; a refusal keeps the record. Like maps, Undo re-points only the copies the rename recorded: a copy first autosaved after the rename keeps the new path. Renames of other kinds touch no copy.

A map that changes on disk between being read and written stops the operation (`project.references.map_changed`), and the maps already written are put back. A map that does not parse and never mentions the script is left alone. The dry run (`project_file_edit` with `dry_run`, or `file_ops::preview_references`) lists every map, its entities and whether it is rewritten on disk, and every prefab (`prefabs`) and whether it is rewritten on disk, and writes nothing. Studio logs the maps and prefabs a rename re-pointed. Undo File Action writes a rewritten map's original bytes back while the file still holds what the rename wrote. Otherwise it re-points the same entities back in the file as it is now and keeps later edits. Maps held now are re-pointed back as unsaved scene edits. Prefabs are put back the same way: a file unchanged since gets its bytes back, a file edited since keeps the edit with the reference re-pointed back, and a held draft is re-pointed back, unsaved. Duplicating creates a new identity. Trash is recoverable and shows dependents before removal: a trashed file and its companions (a sound's `.meta.json`, a PNG's Aseprite `.json`) move into a numbered slot of the project's `.patina-trash` folder, so they survive Studio closing, and Undo moves them back. Undo never overwrites a file now at that path, never deletes a created script that has been edited in Studio or on disk, and keeps the record when it refuses. Opening another project clears file undo. Reindex external moves without silently pointing an existing reference at an unrelated asset.

## Delivery and acceptance

1. **Files and tabs (T-35).** A real sample project contains a saved map and a referenced `.pscript` file. From a cold start, open both from Files using only the keyboard, edit the greeting, switch to Map and back, then save and reopen. Check one tab per asset, draft/undo retention, tree filters, dirty markers and restoration of map focus. Run in Simple, Advanced and compact layouts.
2. **Everyday file operations.** Rename a referenced script and reopen its map. Move a folder containing two assets with the same basename in different subfolders. A failed write leaves usable references; Cancel on a dirty document preserves the draft. Verify trash/restore, external edits and opening a missing asset from Problems.
3. **Editable assets.** Change a prefab default, animation frame time, sound loop and library version in their appropriate editors. Reopen and verify each result in a running project. Test at 200% display scaling, with long filenames and a keyboard-only placement alternative.

Keep the current scene CLI and direct-open workflow available as the project tree arrives. The first implementation uses the existing map editor and the T-21 script document. The additional media editors and multi-file operations are later increments. [Studio workspace](studio-workspace.md) · [Script editor](studio-script-editor.md) · [Map editor](studio-map-editor.md)
