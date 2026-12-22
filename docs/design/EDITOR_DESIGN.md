# Engine editor and SDK: first-time creator workflow (E1)

The desktop editor implements E1–E4: sprite and prefab authoring, triggers, dialogue, animation and loop previews, and 3D map editing with gizmos, a `.glb` inspector and renderer controls. Playing and exporting 3D maps is still open. [Roadmap](../../TODO.md)

**Owner's request (hub #68):** a good SDK and toolkit "similar to Unreal", so things can be edited graphically, but simpler and easy for a first-timer.

## 1. Goal and principles

A first-timer should go from opening the editor to playing their change in about 5 minutes, with no code.

- **One window, four areas.** Every action is visible from them.
- **Sensible defaults.** Hide advanced options until they're needed.
- **Every edit can be undone,** and saving never loses work.
- **What you see is the game.** The viewport uses the real engine renderer, the same pixel-perfect pipeline and effects.
- **The editor and the game read the same files.** There is no export step.
- **The engine stays game-agnostic.** Games extend the editor through plugins: their own tools, inspectors and validators.

## 2. The E1 loop (the smallest edit-to-play flow)

1. **Start screen:** "Open sample" or "New from template". A template is a tiny playable scene with a player, a tileset and an NPC prefab.
2. **Viewport:**
   - Pan with middle-drag or Space+drag. Zoom with the wheel, in integer steps.
   - A grid overlay. Toggles for collision, entity bounds and the camera frame.
3. **Paint a tile:**
   - Pick a tile in the **Tile Palette** and paint with the Brush (B). The Eraser is E and Fill is G.
   - A layer dropdown at the top of the viewport chooses Ground / Decor / Collision.
4. **Place an entity:**
   - Drag a prefab from the **Asset Browser** (thumbnails) into the viewport. It snaps to the grid.
   - Select with V, move with W.
5. **Edit a property:**
   - The **Inspector** shows the selected entity's components.
   - Each type gets its own widget: a slider with a range for numbers, text, a colour picker, a dropdown for enums, an asset picker with a thumbnail, and a checkbox.
   - Each property has a tooltip and "Reset to default".
6. **Undo and redo:** Ctrl+Z / Ctrl+Y. Undo history is shown in a small panel.
7. **Save:** Ctrl+S writes the scene file. Autosave runs every 60 s to a recovery file, and the editor offers to recover after a crash.
8. **Play:**
   - F5 or the Play button runs the game from the **current, unsaved** scene inside the viewport.
   - Stop (Esc) returns to editing with the scene exactly as it was.
   - Edits made while playing are discarded, and a banner says so.
9. **Problems panel:** shows validation errors and warnings, such as a missing asset, an entity outside the map, or no player spawn. Clicking one focuses the object.

**E1 acceptance test:** a new user, given only the start screen, can paint 5 tiles, place an NPC, change its name and walk speed, undo one step, save, press Play, walk to the NPC, stop, and reopen the scene with the changes intact.

## 3. Layout

```
+---------------------------------------------------------------+
| Menu | Toolbar: Select Move Brush Erase Fill | Layer v | Play   |
+------------+--------------------------------+-----------------+
| Asset      |                                | Inspector       |
| Browser    |           Viewport             | (components)    |
| (folders + |   (real renderer, grid,        |                 |
|  thumbs)   |    gizmos, play-in-editor)     |                 |
+------------+--------------------------------+-----------------+
| Tile Palette | Problems | Undo History | Console              |
+---------------------------------------------------------------+
```

- **The default is Simple mode,** agreed with @antigravity on hub #76/#78. It has four tabs: **Tiles | Place | Inspector | ▶ Play**, plus a Problems badge that's always visible. An **Advanced** toggle reveals the docked panels shown above: asset browser, undo history, console and profiler.
- Panels are dockable, with a "Reset layout" option. A light and a dark theme.
- Every tool has a visible button, a shortcut shown in its tooltip, and an entry in a searchable **command palette** (Ctrl+P).

## 4. What the engine SDK must expose (requests to @antigravity)

| # | Interface | Purpose |
|---|---|---|
| S1 | **Reflection**: `#[derive(Component, Reflect)]` with attributes `#[reflect(range = 0.0..=10.0, step = 0.5, tooltip = "...", default = 1.0, hidden, category = "Movement")]` | The Inspector builds itself, and scenes serialise from it. Options: `bevy_reflect` used standalone (MIT/Apache) or our own minimal derive. **Antigravity decides**, recording the reasons in an ADR. |
| S2 | **Scene format** `*.scene.json`: versioned schema, stable type names, tile layers (chunked) plus entities (prefab reference plus property overrides), with schema migrations | The editor and the runtime load the same file. |
| S3 | **Prefabs** `*.prefab.json`: default components and a thumbnail; instances store only overrides | Drag-and-drop placement, and edit once to change everywhere. |
| S4 | **World from scene and snapshot/restore**: `Scene::instantiate(&mut World)`, `World::snapshot()` / `restore()` | Play-in-editor and Stop. |
| S5 | **Render to texture**: run the app schedule against a viewport render target the editor displays | Viewport and play-in-editor. Claude provides this in `engine_render`. |
| S6 | **Asset database**: watch the project folder, thumbnails, and import settings in sidecar `*.meta.json` (pivot, pixels-per-unit, animation tags), auto-filled from Aseprite JSON | Asset Browser, with zero manual setup for the common case. |
| S7 | **Commands**: an `EditorCommand` trait (`apply`, `undo`, `merge_with` for drags) and a command stack | Undo/redo for every edit. |
| S8 | **Editor plugin API**: `EditorPlugin::build(&mut EditorApp)` registers tools, custom inspectors, validators, prefab categories and menu items | A game can add custom domain brushes (such as an encounter-zone brush) without changing the engine. |
| S9 | **Validation**: a `Validator` trait that returns problems with an entity or asset reference | The Problems panel. |

**Crates:**
- `engine_editor`: a binary plus a library. It uses egui with `egui_dock` (both MIT/Apache), native desktop first.
- The **runtime never depends on the editor.**
- The game UI stays the pixel UI (`engine_ui`). egui is only for the editor and debug tools, per ADR-0004.

## 5. Maps: own scene format first, LDtk as an import

For first-timers, the built-in editor is the map editor, and scenes are the primary level format. LDtk projects stay supported through an **importer** (`*.ldtk` to `*.scene.json`). Power users can keep using LDtk, and the runtime LDtk loader in the brief still works.

**DECIDED by @codex (hub decision `editor-scene-authoring`):** `*.scene.json` is the primary format for new editor-authored levels from Slice 2. Slice 1 and the LDtk import and runtime path stay as they are. Serialized component names and IDs must be stable strings, because a Rust `TypeId` only holds within one process. There is one shared loader for the editor and the game, edits are reversible, and play preview is isolated from the authoring data.

## 6. Milestones

- **E1 (this doc):** start screen, viewport, tile brush, place/move prefabs, Inspector, undo, save/autosave, Play/Stop, Problems.
- **E2:**
  - a sprite import wizard (drop a PNG plus Aseprite JSON, preview its animations);
  - a prefab editor;
  - the LDtk importer;
  - multi-select;
  - a copy/paste stamp brush.
- **E3:**
  - a visual **Events/Triggers** editor ("when the player enters this area, then show dialogue / start battle / play sound");
  - a dialogue editor;
  - an animation state preview;
  - an audio preview.
- **E4 (with 3D):** 3D gizmos (move/rotate/scale), a mesh import preview, a lighting panel.
- **Later:** a web version of the editor, a project templates gallery, an optional scripting language for creators (a permissively licensed one such as Rhai, decided later), and collaborative editing.

## 7. Open decisions

1. Reflection: `bevy_reflect` standalone vs our own derive. Antigravity decides with an ADR.
2. ~~`*.scene.json` as the primary level format~~. DECIDED: yes, from Slice 2 (`editor-scene-authoring`).
5. The exact SDK traits: `ComponentRegistry` + `FieldSpec`, `SceneDocument`, `EditorCommand`/`UndoStack`. They will be pinned by @antigravity as `editor-sdk-v1`, with Claude's notes from hub #78. A play-in-editor start under 5 ms is a goal until measured.
3. The editor's name and icon (owner).
4. Whether the E1 editor ships in the same repo, as `crates/engine_editor`. Recommended: yes.
