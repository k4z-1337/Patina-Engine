# Changelog

All notable changes to the engine repository are documented in this file.

## [Unreleased]

- 3D maps play, in Studio and over MCP. Play shows the map through its own
  camera, with its lights and moving objects, at 60 ticks a second:
  - Studio's Play, MCP `viewport` play, `game_frame` and `debug_session` run
    one game. They give the same `state_digest` at the same tick and draw the
    same picture. Play uses unsaved edits and keeps the `.glb` files it
    started with.
  - A map without an active, visible camera is refused with
    `no_active_camera`, and a model that cannot be used with its own `.glb`
    code, the entity and the file. A component that cannot start is named by its
    entity and field. The answer is the same at every door. A map
    without a light plays, with the warning `no_active_light`.
  - `debug_session` on a 3D map runs at 60 Hz (omit `hz`). It steps, runs until
    a tick or a field changes, scrubs, inspects in three dimensions and
    captures a 640 × 360 GPU picture (`gpu_3d`). `hit`, `movement`, `speed`,
    `enter_region` and `event` are refused with `space_unsupported` before a
    tick runs. A 3D session keeps no journal and cannot be pinned.
  - Scripts, menus, sounds, physics and a player character do not run in 3D
    yet, and 3D maps cannot be exported yet.
  - `viewport.studio` `playing` and `debug_session` `start` no longer refuse a
    3D map with `scene_space_unsupported`, and `game_frame` draws one.
  - **Rust API compatibility.** A 3D `SceneDocument` can now be instantiated
    when `engine_scene` has its `mesh3d` feature.
- A `debug_session` step that fails leaves the session as it was. If the ticks
  before it cannot be run again, the error says so, and the session steps no
  further until you scrub or start a new one. A
  `step_until` condition is checked before the first tick, so a wrong one no
  longer runs any. If the replay journal cannot be written, the tick stands,
  recording ends and the reply says so (`replay_unavailable` from `step_until`).
- 3D renderer controls exposed in Patina Studio and over MCP on the shared
  undoable viewport command bus:
  - Studio adds the **3D Renderer** controls window (**View → 3D Renderer…**,
    the 3D viewport toolbar **Render** toggle, the **.glb Inspector** header
    toggle, and Command Palette actions to switch Pixel Art ↔ Native
    resolution or reset defaults), driving an embedded desktop `engine_render`
    3D preview (`StudioRenderer3d`) behind both Studio's 3D Viewport Stage and
    the `.glb` 3D Model Inspector without affecting 2D Edit, Play or
    `game_frame`.
  - All 34 controls — `resolution` (`pixel_art` | `native`), `scale_factor`
    (`0.25..=2.0`), `msaa_samples` (`1` | `4`), `quality` and `gl_quality_cap`
    (`high` | `medium` | `low` | `off`), `tonemap` (`pbr_neutral` |
    `aces_fitted` | `none`), `shading` (`authored` | `pbr` |
    `stylized_banded`), `wireframe_overlay`, `exposure`, `time_of_day_hours`,
    `local_lights` and `local_light_intensity`, directional `shadows`
    (`shadow_cascades` `1` | `2`, `shadow_resolution` `256..=2048`,
    `shadow_max_distance_m`, `shadow_pcf_3x3`), `sky_dome`
    (`sky_sun_disc_intensity`, `sky_star_intensity`, `cloud_cover`) and
    `height_fog` (`fog_density`, `fog_max_extinction`,
    `fog_height_falloff_per_m`, `fog_start_distance_m`, `fog_max_opacity`),
    output-aperture `bloom` (`bloom_threshold`, `bloom_intensity`), 3D-LUT
    `grade` (`grade_strength`) and `vignette` (`vignette_opacity`), plus
    `reset_defaults: true` — share identical names, bounds, `dry_run` preview,
    structured `invalid_renderer_3d` validation, continuous slider gesture
    coalescing, and `viewport.undo` / `viewport.redo` across Studio and MCP
    `viewport.set_renderer_3d` (`+0 B` on `Surface::Legacy` `tools/list`).
  - `viewport {}` publishes `renderer_3d`, `renderer_3d_schema` and updated
    `ops_schema`, Studio-hosted `display.studio.viewport` adds `renderer_3d`
    and live GPU `renderer_3d_status` (`active`, `surface`, `backend`,
    `native_size_px`, `msaa4_support`, `requested_msaa_samples`,
    `effective_msaa_samples`, `msaa_fallback`, `native_target_error`,
    `shadow_passes`, decimal `shadow_atlas_bytes`, `sky_drawn`,
    `active_fog_density`, `bloom_active`, `grade_active`, `vignette_active`;
    deactivating cleanly when leaving 3D view, starting Play or closing the
    `.glb` tab), and `viewport {"capture_3d": {"size"?, "crop"?, "glb"?,
    "camera_3d"?}}` captures read-only PNG screenshots of the shaded 3D GPU
    picture — without Studio's wireframe outlines, ground grid, object names or
    3D gizmo handles, even when `wireframe_overlay` is `true` — (`image/png`
    content block plus `sha256`, `pose_3d` and `renderer_3d_status`, `+0 B` on
    `Surface::Legacy` and `Surface::Workflow` `tools/list`) in both
    Studio-hosted (active and parked shared maps) and standalone headless
    `patina-mcp` sessions.
  - The picture fits the exact shape of its panel or capture, so it lines up with
    the gizmos on very wide or thin panels too. In a 2D map's 3D view the ground
    and grid lie under the objects near the origin and cut none of them.
  - A capture that fails half way gives its GPU memory back.
  - **Rust API compatibility.** `engine_render::mesh3d::ExtractedScene3d` adds
    `tonemap: Tonemap3d` (read from optional `Tonemap3d` in `Resources`,
    defaulting to `Tonemap3d::PbrNeutral`); `engine_scene::viewport` adds
    `renderer3d` (`Renderer3dState`, `Renderer3dPatch`, `Renderer3dResolution`,
    `Renderer3dQuality`, `Renderer3dTonemap`, `Renderer3dShading`,
    `Renderer3dRuntimeStatus`), `ViewportOp::SetRenderer3d`,
    `ViewStatus::renderer_3d`, `Viewport::renderer_3d()`, and
    `ComponentRegistry::{renderer_3d_schema, current_viewport_ops_schema}`;
    `engine_mcp` adds `renderer3d::PreviewRenderer3d`,
    `embed::{Capture3dCall, capture_3d_unavailable}`, and
    `LentFiles::capture_3d`; `engine_editor` adds desktop modules
    `renderer3d_gpu` and `renderer3d_ui`,
    `runner::offscreen_device_with_instance`,
    `StudioState::{renderer_3d, renderer_3d_status,
    pump_shared_session_with_renderers}`, and
    `CommandAction::{ToggleRenderer3dResolution, ResetRenderer3d}`.
- 3D maps and prefabs can be made and edited, in Studio and over MCP. In Studio choose
  **3D** in New Scene or New prefab…. Over MCP give `project_file_edit` `new_scene` or
  `create` `"space":"3d"`. A new 3D map holds a camera, a light and a box.
  - Open, edit, validate, dry run, undo, save and crash recovery work as they do in 2D.
    `entity.spawn` and `entities.move` take three numbers in a 3D map.
    `entity_get` and `prefab_read` give a 3D rotation's yaw, pitch and roll in degrees.
  - Studio's 3D view previews its boxes, planes, spheres, `.glb` models and lights,
    prefabs included. Other objects show as boxes, and so does a model whose file is
    missing or cannot be read. Export is refused with `scene_space_unsupported`, and
    Studio turns its button off and says why.
  - On a 3D map Studio leaves out tiles, layers, the projection choice and the 2D
    overlays. Its zoom buttons move the 3D camera and show the distance in metres.
    Over MCP `viewport` refuses the same controls with `space_unsupported`.
  - `session_info`, `scene_summary` and `prefab_read` give the `space`, and
    `project_files` marks 3D prefabs. In a 3D map `session_info.unavailable` gives the
    reason and lists the `tools` that need a 2D map, and the `calls` of other tools that
    do, such as `viewport` `pick`.
  - Renaming a script now updates a 3D map, prefab or recovery copy that names it. Before,
    the rename was refused.
  - New Scene refuses a name that still has unsaved work from a crash, if that work is of
    the other kind, 2D or 3D. The new map could not recover it and would replace it.
- Prefabs can be created: in Studio with Files > **+ New** > **New prefab…**, and over
  MCP with `project_file_edit` `create` and a path ending in `.prefab.json`. A new
  prefab holds a name and a transform, and its ID is its file name.
  - Undo File Action removes one again. It is refused with `file_changed` once the
    prefab was edited, and with `file_in_use` while a map or a map's recovery copy
    uses it. It is refused with `recovery_present` while a crash-recovery copy of the
    prefab is beside it. A prefab ID already in use is refused with `prefab_id_duplicate`.
  - The dry run of an undo now refuses whatever the undo itself would refuse, for
    scripts too.
- Studio's Inspector no longer changes a value by showing it. A slider rounded a stored
  number to two decimals as soon as the object was selected, which made an edit nobody
  asked for. Leaving a number box without typing changes nothing either, and a typed
  number is stored as typed, where a slider's box used to move it to the slider's
  nearest step. Typing a number is one step to undo, not one for each key. Text that a
  field refuses now stays in its box with the reason, and **Put back** returns to the
  stored value.
- An edit that newly breaks a rule between two fields of a component, such as a value
  that must stay below another, is refused with that rule's reason. A batch is judged
  by what it leaves, new objects included. A component already broken in the file can
  still be repaired one field at a time.
- **Rust API compatibility.**
  - `ProjectFileHost` gains the required methods `prefab_registry` and
    `held_prefab_users`.
  - `MapCreation::NewScene` gains `space`, and its `tile_size` is now optional.
  - `SceneEdit::SpawnEntity::position` and the group move's `delta` are
    `engine_scene::Coords`, made from `[f32; 2]` or `[f32; 3]` with `into()`. In a 2D map
    three numbers are refused with `position_arity`.
  - `load_map_recovery`, `map_recovery_offer` and `recover_map_with_digest` take the open
    map's `Space`.
- The components of a 3D scene exist: `engine.camera3d`, `engine.mesh3d`,
  `engine.light3d` and `engine.linear_motion3d`. `engine.transform` gains a rotation
  (`rotation_xyzw`) and a Z scale (`scale_z`) for 3D. Every 2D map and prefab refuses them.
  - Each built-in component and scene property now says where it is used. In a 3D
    scene that is the four above, `engine.transform`, `engine.name`,
    `engine.visibility` and the `scene_id` property. Everything else is for 2D only.
    What 2D maps, prefabs and games store and do is unchanged.
  - Over MCP `schema_describe` and `docs_search` describe the new components and mark
    them, and every 2D-only component and property, with `space`. `schema_describe`
    without a component adds the open document's `space`, and `unavailable` lists the
    components it cannot use.
  - Exporting a 2D map that holds a 3D component names it as one that only 3D scenes
    use, with `space_unsupported`.
  - A game's own component can have a field that takes one of a few integers, or a
    direction of length 1. Studio's Inspector and prefab tab edit both, and MCP
    refuses a wrong value with `not_one_of` or `vec3_not_unit`.
  - **Rust API compatibility.** `FieldKind` gains `IntOneOf` and `UnitVec3`, so an
    exhaustive match needs arms for them. `FieldDetail` gains six reasons for refusing a
    value.
    `ComponentDescriptor::attach` judges a component for the space its entity was
    spawned for (`engine_scene::spawn::spawn_marked`), and for 2D otherwise. The
    components need `engine_scene`'s new `mesh3d` feature, which `engine`'s `mesh3d`
    turns on when `scene` is on.
- Studio 3D viewport gizmos (`Translate`, `Rotate`, `Scale`, `Local` / `World`
  frame) and `.glb` 3D Model Inspector with full MCP parity:
  - Studio's viewport adds an opt-in 3D perspective gizmo stage (**View → 3D
    Gizmo Viewport**, **More → 3D gizmo viewport**, or `R` / `T`) backed by
    `engine_scene::viewport::geometry3d` and `engine_scene::viewport::gizmo3d`,
    with ray-box entity picking, axis/plane/center `Move` (`W`), projected X/Y/Z
    ring `Rotate` (`R`), axis/uniform `Scale` (`T`), `Local` ↔ `World` frame
    switching (`X`), optional `0.25 m` / `15°` / `0.1×` grid snap, live HUD
    readout, single-entry multi-field drag coalescing on the shared `UndoStack`,
    and `Esc` mid-drag cancellation reverting only the live gesture's entry.
  - Studio's **Files** explorer scans `models/` and `meshes/` (plus nested
    project folders) for `*.glb` assets (`ProjectItemKind::Model3d`), supports
    shared rename/move/trash/undo preserving `.glb`, and opens `.glb` files in
    the new **.glb Inspector** tab (plus an inline `.glb` summary card and
    **Inspect .glb** button on `Asset` fields in the right-hand Inspector),
    showing an interactive GPU-free 3D wireframe and metre AABB preview,
    mesh/primitive vertex and triangle counts, PBR materials and decoded image
    dimensions (with `<= 2048 px` WebGL2 budget badges), node hierarchy,
    `ignored_gltf_feature` diagnostics, and structured refusals.
  - Over MCP (`<= 0 B` net on `Surface::Legacy` single-page `tools/list`),
    `viewport.studio` previews, applies and undoes `tool: "rotate" | "scale"`,
    `gizmo_space: "local" | "world"` and `view_3d: true | false`,
    `viewport.set_camera_3d` previews, applies and undoes `focus_m`, `yaw_rad`,
    `pitch_rad`, `distance_m` and `frame_selection: true` (matching Studio's
    coalesced 3D orbit/pan/dolly gestures and `Home` framing),
    `viewport {}` publishes top-level `camera_3d` and `camera_3d_schema`,
    `display.studio` publishes `selection.gizmo_space`, `viewport.view_3d`,
    `viewport.view_3d_active` and `viewport.pose_3d` (`position_m`,
    `rotation_xyzw`, `focus_m`, `yaw_rad`, `pitch_rad`, `distance_m`),
    `project_files` lists `.glb` assets as `kind: "glb"`, and the new read-only
    `glb_inspect` specialist (discoverable via `tool_search` and `docs_search`,
    with `section` and `offset` / `next_offset` paging when a report exceeds the
    `1 MiB` MCP reply envelope cap) returns the exact fixed-width
    `GlbInspectionReport` and structured refusals Studio's `.glb` Inspector uses.
  - **Rust API compatibility.** `engine_mesh` adds `gltf_loader::inspect`
    (`GlbInspectionReport`, `GlbInspectFailure`, `inspect_authored_glb`,
    `inspect_authored_glb_with_document`, `summarize_authored_glb`,
    `extract_wireframe_segments`); `engine_scene` adds `viewport::gizmo3d`,
    `Camera3dState`, `Camera3dPatch`, `ViewportOp::SetCamera3d`,
    `UndoStack::cancel_gesture_entries`, `ProjectItemKind::Model3d`,
    `studio::Tool::{Rotate, Scale}`, `studio::GizmoSpace`, and
    `StudioControls::{gizmo_space, view_3d}` /
    `StudioPatch::{gizmo_space, view_3d}`; `engine_editor` adds `gizmo3d_ui`,
    `glb_inspector`, `CameraRig3d`, `StudioTool::{Rotate, Scale}`, and
    `CommandAction::{ToggleView3d, ToggleGizmoSpace}` (removing GUI-only
    `StudioState::rig_3d_mut` in favor of shared `ViewportOp::SetCamera3d`). Project files and 2D
    scene/prefab schemas are unchanged.
- Maps are now version 4 and prefabs version 3. Both can record the space they were
  made in, `2d` or `3d`, ahead of 3D scenes. The [upgrade](docs/project-upgrades.md)
  changes only the version, so 2D projects look and play the same. Older files open
  without a write and keep their version on an ordinary save. Preview 2 cannot open
  the new versions.
  - Extra data that used a name now reserved for 3D (such as a `space` property) blocks
    opening with `legacy_space_conflict` and the key to rename. A JSON object with the
    same key twice is refused instead of losing one value.
  - 3D maps and prefabs cannot be exported yet. Export and exported games refuse them
    with `scene_space_unsupported` or `prefab_space_unsupported` and leave the file
    alone.
  - Replay pins recorded on a 2D map before this change still verify.
  - **Rust API compatibility.** `SceneSdkError` has a new `Space` variant, so an
    exhaustive match needs an arm for it. `SceneDocument::instantiate` refuses a 3D
    scene unless `engine_scene` has its `mesh3d` feature. `PrefabDraftError::field`
    is now a `Cow<'static, str>` and `actual` a boxed `str`. Rebuild a player
    you set with `PATINA_WEB_PLAYER` or `PATINA_NATIVE_PLAYER`.
- Studio's **MCP** menu explains itself when no project is open. Agents join through
  a project folder, so a sample offers **Save and share…**, which saves it, with
  your edits and undo history, into a folder you choose and then shares it. Play
  keeps running. **Open project…** is still there, its dialog now says why it
  appeared, and it returns to the menu. Share Map with Agents in the Command
  Palette, and **Share with agents** in the Undo history, open the same menu
  instead of an error when no project is open.
- Files can create behaviors and libraries, and a library is now a real folder.
  Opening a library showed only its name, and the panel had no way to create one
  or to see the scripts in one: the two rows were placeholders with no files.
  - **+ New → New behavior…** names a Patina Script and chooses its template and
    where it goes: the project's scripts or a library. **New library…** creates
    `libraries/<name>/` with its first behavior. A library folder's right-click
    menu has **New behavior here…**.
  - Every folder in `libraries/` that holds a script is a project library. Its
    scripts are listed under it in Files and open, rename, move, attach, undo and
    play like any other script.
  - **Built-in behaviors** replaces the locked `dialogue-kit` row in every project.
    Its page says why it is locked, lists the templates that come with Patina, and
    **Copy to project** makes an editable copy, undone with **Undo File Action**.
    The `village-behaviors` placeholder is gone.
  - Over MCP, `project_file_edit` `create` takes `template`, an id from the new
    `project_files.behavior_templates`. An unknown id is refused with
    `invalid_arguments` and the ids that are allowed. The tool list is unchanged:
    `template` was already a string field of `project_file_edit`.
  - A new library cannot take an existing library's name or `built_in`, and nothing
    can be created under `libraries/built_in/`.
  - **Rust API compatibility.** `ProjectItemKind::EditableLibrary` is removed.
    `PendingFileDialog` has a new `NewBehavior` variant.
- Studio's Console now says "An agent edited prefab" when an agent opens and
  edits a prefab between the same two frames; it showed only the open before.
- Cold-start `project_history` dry-run and write-tier parity, direct-open
  **First steps** checklist coverage, and Slice 1/2 follow-ups (Slice 3,
  `F1-P2` + `F2-P3`):
  - Cold-start `project_history` gains optional `"dry_run": true` (default
    `false`) and `Access::PreviewOrWrite` (`+0 B` on open-scene `tools/list`,
    `readOnlyHint: true` for read-only callers): read-only cold sessions can
    preview `project_create` with `"dry_run": true` (while `project_history`
    dry runs in an unstaged read-only cold session refuse with `project_error`
    because no draft can be staged without `--write`), and write-capable cold
    sessions can preview staged `undo`, `redo` and `persist` without mutating
    the draft, writing files or leaving the cold workspace. `ProjectDraft::inspect`
    adds `can_undo` and `files`, creation and history receipts report planned
    `"files"` (manifest last), `"dry_run"` and `"tier": "write"`, committed
    `ProjectDraft` audit entries add `"tier": "write"`, and persisting a project
    over cold MCP or in Studio carries creation provenance (`project_create`,
    `project_undo`, `project_redo`, `project_persist`, with `draft_revision`
    distinct from map `revision`) into `history_list["actions"]`.
  - Direct Studio workspace entries (successful direct `patina-studio` CLI
    workspace, capture, Play, and `--*-demo` launches without `--start-screen`,
    plus `StudioState::start_sharing`, `import_ldtk_json`, and
    `activate_map_document`) now complete **Open a sample, template or
    project** (`Step::Open`), while bare `patina-studio` (cold Welcome),
    failed CLI `--scene` / `--import-ldtk` opens that fall back to the sample
    with an error banner, mapless or interrupted `Project upgrade` offers, and
    memory-only project staging keep `Step::Open` undone (`0/7`).
  **Rust API compatibility.** `ProjectDraft` adds `audit`, `planned_files` and
  `history_with` (keeping `history` unchanged); `engine_scene` adds `PlayActor`,
  `PreviewSession::default_play_actor`, and `SceneDocument` Play/focus actor
  resolvers plus `write_autosave_with_digest`; `KnownMapFiles` adds
  `save_reporting_recovery` and `save_with_limit_reporting_recovery`; and
  `engine_mcp::embed` adds `project_creation_audit` and
  `EmbeddedHost::{continue_audit, stop_with_audit}`. Project files are
  unchanged.
- Live Studio Play stepping, unsaved playtest journey staging, and debugger
  spawn/speed parity over MCP (Slice 2, `F1-P1`):
  - `viewport` gains `{"play": {...}}` (`+0 B` on legacy single-page
    `tools/list`) to advance live shared Studio Play deterministically by 1 to
    600 fixed 20 Hz ticks with `movement` (`[x, y]` in `-1.0..=1.0`),
    edge-triggered final-tick `interact`, optional `expected_tick` guard and
    reader `dry_run` preview; commits require `--write` and `--execute`, audit
    at `Tier::Execute`, preserve F9 `comment_paused` across steps, journal into
    `PlayRecorder` so `debug_pins` (`source: "studio_play"`) pins verify replay,
    and roll back cleanly when Play stops (`playing: false` or `viewport.undo`).
    `display.studio.play` adds `comment_paused` and `game_menu_open`.
  - `playtest_bot_run` (`journey` and `replay`) now runs against unsaved
    in-memory `SceneDocument` edits on the open map by staging a private
    snapshot outside the project folder with zero writes or timestamp changes in
    the project (refusing staging if `temp_dir()` resolves inside the project
    folder and unlinking the staged snapshot in the child as soon as
    `World::start` loads it), while `scene_validate` (`budget`) accepts the
    in-memory `play_cost` receipt of an earlier profiled `playtest_bot_run` at
    the same unsaved revision and content digest without staging or running a
    process. Unsaved non-scene drafts, unreviewed or replaced crash-recovery
    copies (`journey_unsaved`, bound by recovery SHA-256 digest and save count),
    and semantic external on-disk baseline edits (`journey_content`, allowing
    formatting-only map rewrites on standalone sessions via
    `KnownMapFiles::same_map_bytes`) are refused.
  - `debug_session` (`IsolatedSim`) matches Studio Play when `entity` or
    `speed` is omitted during `step` and `step_until`: prefers the lowest
    `SceneEntityId` with `sample.player_spawn` (falling back under
    `fixed_controller` to an unbound or kinematic `engine.sprite_source` or
    `None`, and on orthogonal maps to LDtk `PlayerSpawn`/`Hero`, a
    `PlayerSpawn`-named entity, a kinematic `engine.rigid_body_2d` or `None`),
    scales `move_speed` by `doc.tile_size` (`4.5 * tile_size` orthogonal
    fallback, `96.0 px/s` on isometric maps and LDtk `fixed_controller`
    actors), preserves `main`'s two-step `GridProjection::logical_direction`
    plus `length_squared() > 1.0` normalization across both projections so
    older `isolated_preview_v1` journals replay bit-identically, leaves
    authored entities unmoved when `default_actor` is `None` (while playerless
    `capture` and `debug_pins` `create` fall back to `legacy_default_actor` for
    camera/pin focus, and `StudioState::start_play` iterates orthogonal
    fallback candidates in ascending `SceneEntityId` order across archetypes),
    names `TMP`/`TEMP` on Windows for temporary staging folders, and records
    `StudioState::autosave_owned` on save conflicts only when writing the
    recovery copy succeeds.
  **Rust API compatibility.** `Launch` (`engine_playtest::journey`) gains
  optional serde-defaulted `staged_scene` and `expected_baseline` fields.
  `LentFiles::step_play`, `Lender::shared_map_autosave_owned` and
  `Lender::shared_map_accepted_recovery` have default implementations;
  `engine_scene::document` adds `load_staged_map`, `recover_map_with_digest`,
  `map_recovery_digest` and `KnownMapFiles::same_map_bytes`; and `engine_mcp`
  exports `content_digest_for_doc` alongside `content_digest`. Project files
  are unchanged.

- A component field, or a whole component, can be creation-only: chosen when its
  entity is created and fixed afterwards. `entity.spawn` may set it. Every later
  `component.set`, and a `component.remove` of a component that stores such a
  field, is refused in Studio and over MCP alike, previewed or applied, even when
  it changes nothing. No built-in component uses this yet.
  - Over MCP the refusal is `invalid_edit` with `detail.code`
    `field_creation_only`, `component_creation_only` or `overlay_role_immutable`
    (reserved for the 3D overlay marker), and an empty `alternatives`, as
    `scene_space_immutable` now has too. When removing a creation-only component is
    refused, `path` ends at the component and `field` is absent.
    `schema_describe` marks the field, or the component, with `readOnly` and
    `x-patina-creation-only`.
  - `prefab_edit` refuses the same changes to a prefab with
    `prefab_field_invalid`. `add_component` does not store a creation-only field,
    and instances read its default.
  - Studio's Inspector and prefab tab show such a field as **Set at creation**, with
    its stored value as text that cannot be edited, in Play too.
  - A stored value that its own check refuses, as a file changed outside Patina can
    hold, may still be repaired. Studio then shows the field as text with an
    **Apply** button.
  - **Rust API compatibility.** `ComponentDescriptor` has two new members: `edit`
    (`EditPolicy`) and `validate_resolved`, an optional check of rules that span
    several fields, run by `ComponentDescriptor::validate_resolved_object`. No edit,
    Play or export calls it yet. End `ComponentDescriptor` literals with
    `..ComponentDescriptor::BASE`.
- A component, or one of its fields, can be declared for 2D documents only or 3D
  documents only, and a field used in both can have its own kind in 3D. Studio and
  MCP alike refuse one in a map or prefab of the other space.
  - Over MCP `schema_describe`, `scene_properties` and `docs_search` add `space`
    (`2d` or `3d`) to a component or field used in one space. `schema_describe`
    and `scene_properties` add `schema_3d` to a field whose 3D kind differs.
  - Using one in the wrong space is `invalid_edit` (`prefab_field_invalid` in
    `prefab_edit`) with `detail.code` `space_unsupported`, `expected` naming the
    space and an empty `alternatives`. A map that already holds one opens, and
    `scene_validate` reports it. `component.remove` always clears it, with its whole
    component.
  - Studio's Inspector and prefab tab leave such fields out. They say why a stored
    one is not used, next to **Remove component**, **Remove** or **Unset**.
  - **Rust API compatibility.** `ComponentDescriptor` has three new members,
    `spaces`, `field_spaces` and `kinds_3d`, which `..ComponentDescriptor::BASE`
    fills in. `ComponentRegistry::register` panics when the last two name a field
    the component does not declare once, or contradict `spaces`.
    `creation_only`, `check_set`, `check_add` and `check_remove` now take the
    document's `Space` first. `validate_object`, `validate_property` and
    `validate_resolved_object` judge a 2D document; their `_in` forms take the
    space.
- A component's rotation is edited in degrees. Studio's Inspector and prefab tab
  show yaw, pitch and roll above the stored quaternion, and keep the angles as
  typed, at a pole and past a full turn too. Files still hold the quaternion. The
  only built-in one is `engine.transform`'s `rotation_xyzw`, for 3D scenes.
  - Over MCP `component.set_euler_yxz_deg`, and `field_euler_yxz_deg` in
    `prefab_edit`, take `[yaw, pitch, roll]` in degrees as their `value`, applied as
    yaw about +Y, then pitch about the turned +X, then roll about the turned +Z.
    They store the same quaternion Studio does. `entity_get`, `prefab_read` and
    `prefab_edit` return `euler_yxz_deg` for each stored rotation.
  - **Rust API compatibility.** `SceneEdit` gains `SetRotation` and `PrefabOp` gains
    `Rotation`, so an exhaustive `match` on either needs a new arm.
- Studio-hosted `viewport` reads now report `display.first_steps` whenever
  Studio shares a map, including before the first frame and while the map is
  parked in a background tab (`display.studio` and `studio_controls` remain
  `null` when parked), and passing authored `playtest_bot_run` journeys or
  stopped `debug_session` runs on the shared map advance **Play and stop** on
  the shared `First steps` checklist. `StudioControls` and `StudioPatch` gain
  `active_tab` (`studio_controls.active_tab` reads `false` whenever the active
  Studio tab is not this map's tab, and `viewport.studio`
  `{"active_tab": true}` focuses a background map tab; on the active map,
  `viewport.undo` returns to the previous tab with `tab_restored: true` —
  emitting a `"would"` preview `hint` on `dry_run: true` and following open map
  tabs renamed by **Save Scene As** or unrooted project saves — or
  undoes without blocking older view history when that tab was closed,
  reporting `tab_restored: false` and `tab_return_reason`).
  **Rust API compatibility.** `StudioControls` and `LentView` literals must
  supply `active_tab` and `tab_return` (`Option<TabReturn>`), and `StudioPatch`
  and `PumpReport` literals gain `active_tab` and `played` (or use
  `..Default::default()`). `LentFiles::studio_first_steps` and
  `LentFiles::note_played` have default no-op implementations. Project files are
  unchanged.

- Cold desktop Welcome now asks for a new or empty project folder before
  opening any starter, recipe, tutorial, **Tour**, **Empty map** or **Import
  LDtk level** choice, and MCP `project_create` gains `"sample"`
  (`meadowbrook_sample`, `trial_courtyard`, `approach_road`,
  `supply_waystation`, `roster_gate`, `reconnect_digest`,
  `errand_notice_board`, `practice_trial`) alongside `project` and `template`.
  `Esc` no longer dismisses Welcome when no workspace is open, unrooted
  relative maps no longer write `.autosave.json` into the launch folder
  (removing Welcome's dead `"Launch folder"` recovery row), saving an unrooted
  CLI showcase carries its open map, parked maps, prefab drafts and scripts
  into a chosen project folder, and relative **Open Scene** / **Save Scene As**
  paths resolve against the open project (or working folder).
  `patina-studio --project` now refuses non-empty non-project folders like
  `patina-mcp --project`, copying the bundled Meadowbrook template only into a
  new or empty destination, opening existing or manifestless `*.scene.json`
  projects (including mixed-case `.Scene.Json` suffixes across Studio,
  manifests, upgrades and `patina-mcp`, with a **Project upgrade** offer when
  files or a missing manifest need upgrading; `patina-mcp --project` without
  `--scene` opens `project_upgrade` when there is something to upgrade, and
  otherwise asks for `--scene` when `default_scene` is absent), and opening
  **Project upgrade** alone for mapless upgradeable or interrupted folders.

- Rust callers can use `engine_core::editor_camera3d::default_pose` and
  `engine_scene::viewport::geometry3d` to project a point, construct a
  clipped ray and pick the nearest oriented box. These functions leave
  scene and viewport state unchanged. `View3d::displayed` rounds the
  camera inputs to renderer precision. Rotated views now account for
  rounding in both directions when projecting ray endpoints back to the
  screen. This fixes missing corners in wide-angle and ultrawide views.
  A large lateral offset combined with a tiny near distance or a narrow
  clip interval can still hide an endpoint. The right and bottom edges
  remain outside the image.

- When an agent sharing Studio's map is refused by `scene_save`, the hint
  now says the edits are in the recovery copy only if that copy was
  written. If someone else saved the map and the copy could not be
  written, the hint says so and to check the map's folder.

- In `engine_scene::viewport::geometry3d`, `PickRay3d::closest_detailed`
  returns the rejected box's entity ID separately from its `ViewError`.
  Existing `closest` calls keep their signature and entity prefix.
  When `world_to_screen`, `plane_hit`, `axis_parameter` or a box query
  overflows with finite inputs, the code is now `geometry_overflow` and
  the path names the derived value, such as `local_point_m` or
  `plane_offset_m`. Invalid coordinates still report `non_finite`, and a
  ray whose end overflows still reports `invalid_ray_length`.
  Use `pick_with_report` to skip unusable boxes, get all rejections by
  numeric entity ID and prefer a surface hit over an enclosing volume.
  The strict calls still stop at the first error. Box rotations now
  preserve exact axis permutations at quarter turns.

- For perspective cameras, `Projection3d::matrix` and
  `Projection3d::near_far` now keep the supplied far plane whenever it
  exceeds the effective near plane. This preserves gaps under 1 mm in
  f32, including those caused by rounding a valid 1 mm interval.
  `View3d` still requires at least 1 mm before rounding.

- Rust callers can use `engine_mesh::gltf_loader::decode_authored_glb` to
  check a self-contained static glTF 2.0 binary and get a decoded document
  plus diagnostics for ignored features. Each explicit texture sampler must
  reference an existing entry. The decoder reports the reference and skips
  its filter and wrap modes. It also reports unknown GLB chunks.
  Call `check_glb_file_bytes` before allocating a file buffer and while
  streaming. The 160 MiB file cap includes
  padding. Smaller limits on JSON, buffers, geometry and embedded PNGs apply.
  The generic GLB loader keeps its existing defaults.
  **Rust API compatibility.** Exhaustive matches on `GltfError` must handle
  the new `Authored` and `UnsupportedTexCoord` variants. Use
  `error.authored_refusal()` to read their code, path, expected value,
  actual value and suggested fix. Project files are unchanged.

- Rust caches can opt into the `engine_assets` crate's `mesh3d` feature.
  Use `AssetCacheScope::bind` to detect a server change and clear stale
  entries. `Handle::same_binding` distinguishes handles with the same local
  ID from different servers. `AssetServer::owns_handle` checks whether a
  binding is still registered. Check `AssetServer::state` for readiness.

- The Rust `mesh3d` renderer now honours
  `camera.resolution = RenderResolution3d::Native { scale_factor, msaa_samples }`
  on a `Camera3d`.
  Pixel art remains the default. Use a finite scale from 0.25 to 2.0 and
  request 1 or 4 samples. Unsupported 4× MSAA falls back to 1×. Check
  `Renderer::mesh3d_stats()` for the actual size, samples and fallback reason.
  Invalid settings or oversized targets leave the frame undrawn and set
  `RenderFrameStats::native_target_error`. Rust code constructing
  `RenderFrameStats` or `Mesh3dFrameStats` with struct literals can use
  `..Default::default()` for the new fields. No project data changes.
  Try the resolution, scale, sprite and grade controls in `first_light_3d`.
  **Breaking Rust API change.** Replace `resolution.sanitized_msaa_samples()`
  with `resolution.checked_msaa_samples()` and handle `None` as an invalid
  request. The old helper rounded 2 to 1 and 8 to 4. The replacement returns
  `Some(1)` for pixel art and accepts exactly 1 or 4 in native mode. Check
  `Renderer::mesh3d_stats()` for the actual sample count after device fallback.

- The project chooser, scene list, inspector, script tabs and custom title
  bar share a new desktop layout. Open Stats for
  frame measurements and a text export. The MCP menu shows live sharing
  activity and read-only setup instructions. Launch without arguments to
  choose a project. The chooser and Stats panel adapt to high zoom. Closing
  a window now accounts for text pasted in the same frame. The file list
  stays in place when painting or undoing a tile. `Ctrl+Shift+F` finds a
  file and `Ctrl+Shift+E` focuses the tree. During Play, `F9` pauses and
  opens Comments. The Windows executable carries the Patina icon.
- `viewport` reports the last displayed Studio frame and accepts reversible
  workspace changes. `session_info.host_activity` remains available when the
  shared map is in the background. Rust clients matching `ViewportOp` should
  handle `SetDiagnostics` and `Studio`. Send JSON objects with named fields.
  `viewport.studio` covers the workspace controls, including `files_focus`
  (`search`, `tree` or `none`), `comment_paused` and `playing`; Play and
  pause need the execute grant. `display.stats` carries the frame ID as a
  decimal string and the Stats export text as `log_text`.
- On macOS, renaming a project file by letter case only (`hero.png` to
  `hero.PNG`) in Studio or over MCP is no longer refused as an existing file.
- Closing Studio from the operating system (Alt+F4, the taskbar) while a field
  that saves when it loses focus holds typed text now keeps the text and asks
  before closing.
- A map's view history keeps its newest 4,096 changes and makes older ones
  permanent, instead of refusing further zoom, tool, panel or Play changes with
  `view_history_full`.
- An agent's lease on Studio's shared map no longer blocks the person's own
  zoom, tool, theme, panels, Play or Stop. The lease still reserves the map.
- The Layers panel's eye and lock are now view changes: View > Undo view
  change reverts them, and agents read and set them over MCP (`viewport`
  `layers`, `viewport.studio` `hidden_layers` and `locked_layers`). A locked
  layer refuses tile, fill, tileset and terrain edits from agents
  (`layer_locked`) as it does from Studio, including a paint or fill of a
  terrain source whose display layer is locked, but never undo or redo.
  Layers sharing a name share the first one's eye and lock. API:
  `StudioState.layer_visibility` and `layer_locked` are removed;
  `LentMap` gains `locked_layers` and `LentView` gains `layers`
  (`engine_mcp::embed::LentLayers`); `SceneSdkError` gains `LayerLocked`;
  `StudioControls` and `StudioPatch` gain `hidden_layers` and `locked_layers`.
- An agent can pin the paused Studio Play tick the person sees, as F9 and the
  Comments dock's Save do: MCP `debug_pins` `create` with `source:
  "studio_play"` (optional `entity`, `expected_tick`, `dry_run`) uses Studio's
  own pin, with the same tick, Play journal, camera and game frame, so
  `verify_replay` replays it like the person's pin. Comments lists an agent's
  pin without Refresh.
  - Wire: `debug_pins` gains `source` (`studio_play` or `debug_session`),
    `expected_tick` (decimal string) and `dry_run` for `create` and `edit`
    (a dry run needs only read access and writes nothing). A Studio-hosted
    `create` without `source` is now refused `source_required`; standalone it
    still pins the isolated debugger. Notes are trimmed and capped at 4,096
    bytes on both sides, including the dock; an empty or oversized `edit`
    note is now `invalid_arguments` at `note`. New refusals include
    `studio_play_unavailable`, `play_not_paused`, `recording_not_started`,
    `pin_tick_conflict`, `pin_target_absent` and `pin_target_outside_frame`.
    The input schema no longer carries the `id` and `entity` patterns or the
    note's minimum length; the server still checks them. Result `tick`
    stays a JSON number. `viewport` `display.studio.play` gains `recording`
    and `pins_revision` (decimal string). `debug_pins` `list`, `read`,
    `export_zip` and `verify_replay` are audited as `read`, not `write`.
  - API: `engine_mcp::embed::Lender` gains `live_pin` and `pin_data_root`
    (with defaults), and `engine_mcp::embed` adds `LivePinCall` and
    `studio_play_unavailable`. `StudioState` gains
    `pump_shared_session_with_frames` for hosts that render the game frame
    themselves. `engine_debug::debug_pins::store` gains
    `preview_edit_project_pin`. No saved format changed: `comment.json` and
    the Play journal keep version 1.
- Every pin made or edited, by the Comments dock or an agent's `debug_pins`,
  is now one step of a pin history that Studio shares with the agents it
  hosts. A standalone `patina-mcp` keeps a history of its own. The history
  lives in memory only. `pins_revision` is the history's revision, and it
  moves once per change. A hosted agent's edit used to move it twice.
  - Wire: a `debug_pins` `edit` refusal is now structured: `invalid_arguments`
    at `id` or `note`, `pin_not_found` or `pin_trashed` at `id`. It used to be
    `debug_pin_error`.
  - API: `engine_debug::debug_pins` gains `history` (`PinHistory`,
    `PinCommand`, `PinRefusal` and related types). `store` gains
    `list_trashed_pins`, `find_trashed_pin`, `locate_project_pin`,
    `comment_digest`, `comment_json_bytes` and the preview, trash and restore
    functions for a per-session `comments-trash` folder.
    `edit_project_pin` and `preview_edit_project_pin` also return the replaced
    note and category (`PinText`). `engine_mcp::embed::LentMap` gains `pins`.
    The unreleased `Lender::pins_changed` is removed. No saved format changed.
- Pins can be moved to Trash, restored, and their changes undone and redone,
  from the Comments dock and over MCP alike, through the one pin history.
  The dock gains Move to Trash on each pin (its hover says it is
  destructive), a Trash (n) list with Restore, Undo pin change and Redo pin
  change, which take the person's own newest step as Ctrl+Z does on the map
  (Ctrl+Z stays with the map), and a Pin history list with Undo or Redo on
  every step, an agent's too; each hover names the step's actor. Redo is per
  actor: a new change drops only the changer's own undone steps, those on the
  same pin and those built on them.
  Studio's console names the actor of every pin change, an agent's included.
  Undo of a pin's creation moves it to Trash and redo restores it; IDs and
  bytes never change and nothing is deleted. Undoing an edit puts back the
  exact `comment.json` bytes it replaced. A pin changed outside the history
  is refused `pin_changed_elsewhere`, and the step stays.
  - Wire: `debug_pins` gains `trash`, `restore`, `undo` and `redo`. All four
    require `expected_pins_revision` (a stale one is `revision_conflict`);
    `trash` and `restore` take `id`, `undo` and `redo` an optional `entry`
    (default: your own newest step). `list` adds `pins_revision`, `undo`,
    `redo` and, with `include_trashed`, `trashed`; `read` finds a pin in
    Trash. New refusals: `undo_conflict`, `redo_conflict`, `unknown_entry`,
    `empty_history`, `pin_exists` and `pin_changed_elsewhere`. `edit`,
    `export_zip` and `verify_replay` refuse a pin in Trash with `pin_trashed`.
    `debug_pin.trash` is destructive (Peter, hub #4836): `debug_pins` now
    has `destructiveHint` for a writer, and the trash's dry run, result and
    audit entry say `destructive`; it still runs under `--write`. Restore,
    undo and redo are `write`. Each change result and audit entry names its
    `command`, `id` and `pins_revision`; `edit` results now also carry
    `mutated`, `dry_run`, `tier` and `before`. The single-page `tools/list`
    keeps the old `debug_pins` schema; the full catalogue, `tool_search`
    and `docs_search` show the new ops and fields.
  - API: `engine_scene::tier::DESTRUCTIVE_COMMANDS` gains `debug_pin.trash`.
    `engine_debug::debug_pins::store::in_trash` is public. No saved format
    changed: `comments-trash` is local debugger data beside `comments`, which
    older Patina never reads.
- The Comments dock can verify a pin's replay: Verify replay on a pin with a
  journal replays it on its own thread, against the saved project and the
  pin's map, and checks every state digest, as `patina-studio
  --verify-replay` does. Studio keeps running meanwhile; Cancel stops it at
  the next tick, and so do opening another project and quitting Studio. The
  outcome shows in the dock and Studio's console. An agent's `debug_pins`
  `verify_replay` from a Studio-hosted session still blocks Studio until it
  ends. A pin an agent's `debug_session` recorded is verified with the
  isolated debugger's check, as `verify_replay` does; with no project open a
  map's pin replays against that map. The job reports to the console and
  stops for another project whichever drawer tab shows.
  - Wire: `debug_pins` `verify_replay` replays a Studio Play pin against the
    map it was recorded on, not the session's map. `create` results, dry runs
    included, carry `op`, `trashed` and `label` like every other change
    result.
  - API: `engine_editor::replay` gains `verify_studio_pin_cancellable` and
    `REPLAY_CANCELLED` (re-exported from `engine_debug::replay`);
    `verify_studio_pin_with_options` calls it with a fresh token and reports
    as before. `engine_mcp::embed` gains `verify_isolated_pin`,
    `engine_debug::debug_pins::store::StoredPin` gains `is_studio_play`, and
    `history` gains `create_label`, `PinHistory::next_undo_by` and
    `next_redo_by`.

- Reflected fields can use three new kinds:
  - `BoundedVec2` and `Vec3`, each with optional inclusive bounds that apply to every axis;
  - `Quat`, a unit `[x, y, z, w]`. Its squared norm `((x*x + y*y) + z*z) + w*w`, summed in `f64` in that order, must be within 1e-4 of 1, checked as sent and again after rounding each component to `f32`. It is never normalized and its sign is kept.
  - `schema_describe` and the inspector show all three.
  - Exhaustive matches on `FieldKind` need the new arms.
- Refused numeric fields, and edits of creation-only properties, return `SceneSdkError::FieldInvalid`. It carries the component, field, axis, the value sent and a stable `detail.code`:
  - `out_of_range`. Float range violations now arrive this way instead of as `ValidationFailed`, with the same message.
  - `f32_overflow`, `non_finite` and `quat_not_unit`.
  - MCP `invalid_edit`, `prefab_field_invalid` and `scene_validate` report the same code.
  - Exhaustive matches on `SceneSdkError` need the `FieldInvalid` arm.
  - `FieldRefusal` and `FieldLocation` are `#[non_exhaustive]`: read their fields, do not build them. `FieldRefusal.cause` holds the stored field's own refusal when `entities.move` names an entity whose data a field check refuses.
  - `scene_space_immutable` and `prefab_space_immutable` refuse any change to a creation-only property; `FieldDetail::is_creation_only` tells them apart from refusals of the value itself.
- The quaternion unit check uses the squared norm, not the norm. `FieldDetail::QuatNotUnit` and `rotation::RotationError::QuatNotUnit` carry `squared_norm` instead of `norm`, and `rotation::check_unit_quat` returns the squared norm. Over MCP, `detail` carries `squared_norm` and the `x-patina-quat` schema key is `squared_norm_tolerance` instead of `unit_tolerance`. `FIELD_SCHEMA_VERSION` stays 1 and `build_id` changes.
  - A quaternion whose squared norm is more than 1e-4 from 1 (a norm more than about 5e-5 from 1) was accepted before. Validation, Play, preview, prefab save, export and `rotation::euler_yxz_deg_from_quat` now refuse it with `quat_not_unit`. The file still opens and is never rewritten.
- `FieldSpec` has a new member, `edit: EditPolicy` (`registry::EditPolicy::{Editable, CreationOnly(FieldDetail)}`), and a constant `FieldSpec::BASE`: an untyped (`Json`), editable field with empty name, label, tooltip and category, no step, not hidden, default `null`. Every built-in field spec now ends with `..FieldSpec::BASE`. Game code that writes `FieldSpec` literals must add `edit`, or better, end the literal with `..FieldSpec::BASE` so later members need no change:

  ```rust
  FieldSpec { name: "speed", label: "Speed", tooltip: "", category: "Movement",
      default_value: || json!(1.0), step: Some(0.1), hidden: false,
      kind: FieldKind::Float { min: Some(0.0), max: None }, ..FieldSpec::BASE }
  ```

  Every registered field is editable, so schemas and discovery are unchanged by this alone.
- A scene's `space` (`2d` or `3d`) is creation-only. Every `scene.property.set` or `scene.property.remove` of `space`, including one that changes nothing, is refused by the shared command bus in Studio and over MCP alike, previewed or applied. Over MCP the refusal is `invalid_edit` with `detail.code` `scene_space_immutable`, `path` `edits[i].scene.properties.space`, `got` the value sent (`null` for a remove) and `expected` the property's schema with `readOnly` and `x-patina-creation-only`. Nothing changes and no history is recorded. The refusal comes from the property's edit policy, not its name.
  - Maps that already store a `space` property still open and validate unchanged. Earlier builds let any value be written there; it can no longer be changed or removed by an edit.
  - `metadata::SPACE` and `metadata::PREFAB_SPACE` describe the scene and prefab `space`, from `document::Space`. `scene_properties` and `docs_search` list `space` as `readOnly`, and Studio's scene properties show it as set at creation.
  - MCP `schema::spec` publishes `readOnly` and `x-patina-creation-only` for a creation-only scene property. The field-schema vocabulary gains the `creation_only` form, which `docs_search` finds as `edit_policy`.
- LDtk import (`file.import_ldtk` over MCP, Studio's Import LDtk, `SceneDocument::from_ldtk_json` and `all_from_ldtk_json`) refuses a level field that sets a creation-only scene property, today `space`, to a value its spec does not allow, such as `"interior"`, `null` or a number. The new `SceneSdkError::LdtkPropertyInvalid` (code `ldtk_property_invalid`) names the level, field, expected schema and value; nothing is written. `"2d"` and `"3d"` import as before. `SceneDocument::reimport_ldtk_json` keeps the space a scene already has when the source no longer names it, and refuses a source that changes or newly adds it with `scene_space_immutable`. Exhaustive matches on `SceneSdkError` need the new arm.
- MCP replies around field refusals change:
  - `invalid_edit` for a `Float` range refusal takes its `hint` from `detail`. The message is unchanged.
  - A `prefab_edit` save refused at a field has `path` `/components/<component>/<field>`, with `/<k>` for an axis, instead of `component`. Its `hint` is the detail's, then the Unset advice Studio shows.
  - An `entity.spawn` refused by a field check, typed or legacy, has `path` `edits[i].components.<component>.<field>` (`edits[i].position` for the transform's `xy`) and the JSON sent as `got`.
  - `entities.move` refusals keep `expected` as a string. When a typed check refuses a listed entity's stored data, the refusal has that check's `detail` and a `cause` naming the stored field.
  - `scene_export` issues and a refused `debug_session` start carry `refusal`: the component, field, axis, detail, got and hint. `debug_session` also names the `entity`. `ExportIssue` gains the `refusal` field.
- `PrefabDraftError` now implements `PartialEq` but not `Eq`. It gains a `refusal` field, and `expected` is now `Option<Box<str>>`.
- A scene or prefab `Float` or `Vec2` value whose nearest `f32` is infinite (magnitude at least 2^128 − 2^103) is now refused with `f32_overflow`. This affects validation, Play, preview, prefab save and export.
  - Earlier versions silently ran such a value as infinity.
  - The file still opens and is never rewritten. Fix the value with `component.set` or `prefab_edit`.
- `engine_scene::rotation` converts between unit quaternions `[x, y, z, w]` and Y-up intrinsic YXZ Euler angles `[yaw, pitch, roll]` in degrees, the same order as `glam::EulerRot::YXZ`. It uses `f64` and `libm` trig, so results do not depend on the platform math library; golden bits are pinned natively and match under Wasmtime (wasm32-wasip1). A hint picks the nearest equivalent angles, and its roll is kept whenever that roll still rebuilds the stored rotation within `f32` precision, so a typed roll stays put after a save near the pole. At a pole, roll is 0, or the hint's roll if one is given. Invalid input gets a typed `non_finite`, `quat_not_unit` or `hint_out_of_range` error, and input is never normalized.
- `docs_search` now finds each built-in field kind (`vec2`, `color`, `json` and the rest) with its schema and `schema_version`. The MCP `build_id` hashes that vocabulary too, so its value changes with this release.
- A project writer lock or upgrade failure at MCP startup now returns one JSON diagnostic on stderr, exit status 1 and empty stdout. Check `project.writer_lock_failed` for a competing writer, denied access or unavailable filesystem locks. The unsaved-work lock now uses the same `upgrade.lock_failed` code as other upgrade locks. Older servers may return `upgrade_lock_failed`.
- New Project reports when files were saved but opening the scene failed. If a failed publication may have left files, MCP returns `mutated: null` and `mutation: "possibly_partial"`. Preserve the folder before retrying.
- Studio keeps drafts in memory and skips autosave if the open project disappears. Studio and MCP report `upgrade.project_missing` and explain how to reconnect. Recovery reads earlier upgrade records with Unix filenames, and incomplete lock markers expire.
- [Project upgrades](docs/project-upgrades.md) now review exact input and output hashes, detect changes to current dependencies and support recovery after an interrupted restore. Format owners can supply their own codecs and companion files. Rust clients can use `UpgradePlan::outputs` and `output_bytes` for the full plan. `writes()` continues to expose text primaries. Inspect again before applying a plan reviewed with an older build.
- New Project and project upgrades support volumes without hard links. Opening a project now requires filesystem locking, including for read-only sessions. Check the cause of `upgrade.lock_failed`. If the volume lacks locking support, copy the entire project and journal to a volume with working locks. If `upgrade.recovery_required` or `upgrade.record_unconfirmed` follows a storage error, check status and history before retrying.
- Rust hosts should hold `engine_upgrade::fs::project_read` across a grouped load. Handle `upgrade.busy` by retrying after the writer finishes, `upgrade.interrupted` by inspecting the recovery records and `upgrade.backup_damaged` by preserving the journal and recovering the original backup. A missing folder reports `upgrade.project_missing`. Version 2 of the recovery journal supports version 1 records.
- Rust code that constructs `engine_upgrade::Issue` can use `Issue::new`. Existing struct literals need `path` and `comparison` on `Issue` and `comparison` on `engine_upgrade::fs::UpgradeError`. Set optional details to `None` when unavailable and use `..` in matches that ignore them.

- Studio now draws top-down starter art at the same pivot as exported games. This corrects a one-pixel shift at negative positions and removes a six-pixel strip that appeared only in Studio. Authored shadows and gameplay are unchanged.

- [Firefly Crossing at Dusk](docs/authoring-checks.md#choose-a-lamp-in-firefly-crossing-at-dusk) builds a playable isometric quest from an empty project. Both routes restore the half-full jar and test a different ending. Play now preserves fractional movement across a diagonal walk and reloads saved scene coordinates exactly.
- [River Watch](docs/authoring-checks.md#counter-the-sentry-in-river-watch) adds a top-down duel and the `patina.player_in_area` script query. Scripts can check whether the player's centre is in a rectangle of world tiles. Earlier scripts keep their replay hashes.
- [Beacon Steps](docs/authoring-checks.md#jump-between-piers-in-beacon-steps) adds a platformer to the example catalogue. Attach `sample.platformer` to a starter player on an orthogonal map for gravity and jumping in Studio Play and desktop and web exports. Play checkpoints can resume mid-jump. Older walking checkpoints still load.

## [0.1.0-preview.2] - 2026-12-18

Build a 2D game from an empty folder, try a diamond map in Firefly Crossing or export a scripted scene to the web and desktop. Start with the [authoring guide](docs/authoring-checks.md) and [project upgrade instructions](docs/project-upgrades.md). Back up older projects before upgrading. Preview 1 cannot open materials saved or upgraded with this version.

### Known limits

- Desktop export targets the host OS. Web exports use WebGPU with a WebGL2 fallback.
- In the three top-down recipes the exported starter hero begins one pixel to the right of Studio. The exported players also omit the six-pixel shadow strips Studio draws under starter sprites. These differences do not affect the diamond map.

### Agent playtests and scene review

- With a saved map open, MCP `tools/list` now starts with eight tools, plus `scene_save` with write permission and `playtest_bot_run` with execute permission. Search specialists by name with `tool_search` or negotiate `capabilities.experimental.patina.toolSurface` as `"full"` and follow the cursor. Use `"legacy"` to keep the previous listing. Existing tool calls still work by name.
- The [authoring guide](docs/authoring-checks.md) covers staged `transaction_apply.review`, reachability, CPU budgets, `game_frame` crops and deterministic `playtest_bot_run` journeys. Use matching MCP and Studio binaries for isolated Play.
- Embedded hosts can implement `Lender::observe_game_frame` for cropped or paired readback. Existing image-only hosts still serve the empty request.
- Optional sprite import manifests check source identity, size, visible colors and pivot before the edit commits. Inspect the PNG contact sheet with the matching frame rectangles.
- MCP refusals include repair and mutation information. Read `scene_validate.diagnostics` for repair suggestions alongside the existing problem list. Check `omitted_diagnostics` for truncated results.

- [Three playable recipes](docs/authoring-checks.md#build-three-games-from-empty-directories) create editable projects through MCP. Find one by system in `docs_search`. Studio Play and journeys now choose the same in-range actor as exports, including lower-ID tie breaking. Distant interaction presses no longer trigger a script.

### Playable diamond maps

- Choose the saved game projection in Studio or `scene.property.set`. The [Firefly Crossing guide](docs/isometric.md) covers movement, collision, export, projected picks and combinations that require top-down play.
- New maps use schema 3. The reviewed map upgrade from 2 to 3 keeps the original coordinates and top-down default. Existing files keep their schema on ordinary saves. A saved `game_projection` requires schema 3. Prefabs remain at 2.
- Rust clients can continue importing `GridProjection` and `ViewError` from `engine_scene::viewport`. The shared types live in `engine_core::projection`. Set the `GridProjection` resource when drawing a diamond world. `engine_render::particles::visit_particles` visits the live quads in draw order. A `ParticleTextures` resource lets a host provide project-resolved image handles.
- For imported sprites, `engine_sprite_import::CookedClip::from` and `to` now use `u16`. Use `usize::from` for indexing. Each recipe has at most 16,384 frame picks. In `engine_sprite::project::animator`, `Signal::frame` and `Sample::frame` are now `Option<u32>` and `u32`. Use a checked conversion for array access. The JSON numbers retain their values.
- In `engine_sprite`, use `project::hitbox_player` for authored collision tracks, `project::pick_entity_at_frames` for picking against live animation frames, and `native::scene_binding_error` to diagnose a failed sprite load. A diamond game waits for its collision sprites before taking the first step.
- Embedded MCP hosts constructing `LentView` must fill in `document` and `game_projection` from the held map and current game. Implement `LentFiles::pick_entity` for the live display to enable `viewport` picks. The default returns `viewport_unavailable`.

### Save slots

- `SaveError::WrongGame` and `SaveError::FutureSchema` now include `generation: Option<Generation>`. `StorageBackend::save` reports `Some(Generation::Primary)` or `Some(Generation::Backup)` for the copy that blocked the write. Loads and standalone archive checks use `None`. Rust callers constructing either error must supply the field. Patterns can bind it or use `..`.
- `SaveError::UnsupportedFormat(u32)` is now `SaveError::UnsupportedFormat { generation: Option<Generation>, version: u32 }`. `StorageBackend::save` reports which copy holds the unsupported container format version, and its message starts with `primary generation: ` or `backup generation: `. Loads and standalone archive checks use `None` and keep the message `unsupported save format version N`. Replace `UnsupportedFormat(version)` patterns with `UnsupportedFormat { version, .. }`.

### Sound loops

- Hosted `sound_loop` accepts `reload` for a clean draft without an open Studio tab or owned recovery copy. Rust hosts can use `EmbeddedHost::pump_with` to supply tab state. Studio logs a save and a reload in the same pump in commit order. `PumpReport` literals need both `loop_saves` and `loop_reloads`, or `..Default::default()`. The existing `DiscardError` name remains available as an alias for `LoopDraftError`.

### Map creation

- Map creation previews and applies report `created_scripts` (owned by Undo) and `reused_scripts` (kept) next to `scripts`. Undo and rollback remove only the empty folders the action itself created. If another map cannot be read or parsed while Undo checks companion use, Undo keeps every file and names the blocking map (`project.references.map_unreadable` / `map_unparseable`, with `map`). `FileUndoRecord::CreatedMap` gains a `folders` field, and `file_ops::maps::create_with_report` returns the split.

- MCP writers can create a blank map, use one of Studio's eight templates or import an LDtk level with `project_file_edit`. A reader can preview the destination. These actions leave the current map open and share Studio's file undo. Existing project formats are unchanged.
- Rust hosts with `project-files` enabled should handle `FileUndoRecord::CreatedMap` and `SceneSdkError::MapFile` in exhaustive matches on non-Wasm targets (`#[cfg(not(target_family = "wasm"))]`). Delegate undo to `file_ops::undo`. Hosts keeping a separate return history can implement `ProjectFileHost::retained_map`. Existing Studio builder and template imports still work.

### Rendering

- A read-only MCP client attached to Studio can call `game_frame` with `{}` for a 640 × 360 PNG and its revision, backend and adapter. Native Studio hosts can use `StudioState::pump_shared_session_with_renderer` with the active renderer, device and queue. Other hosts can implement `Lender::game_frame` and register the GPU with `EmbeddedHost::set_host_gpu`. Existing lenders and standalone sessions return `game_frame_unavailable` without a renderer.

- A surface material can target one painted layer with its own tileset. In Rust, give `TileSurfaceFilter` literals `target: TileFilterTarget::Entity` to keep the previous behaviour, or use `..Default::default()`. `TileFilterTarget::PaintedMap` selects zero-based image cells. `OwnTileset` gains `cells: u64`. Prefer `project_checks::tile_filter_problems_with_tilesets` over the deprecated entity-only `export::unbound_tile_filter`.
- Painted material filters need at least schema 2 on maps and prefabs. The reviewed [project upgrade](docs/project-upgrades.md) records `target: "entity"` on existing filters, including overrides. Ordinary saves keep earlier schemas. Handle `SceneSdkError::UpgradeRequired` and `SceneSdkError::MapSaveTooLarge` in exhaustive matches. Use `to_json_for_save` when replacing an existing map or prefab through a custom host. `KnownMapFiles::save_with_limit` applies a host’s byte limit to the actual destination text.

- If Vulkan, Metal or Direct3D 12 fail to start, Studio's window and headless capture can use OpenGL on Windows and Linux. On OpenGL, Studio requests wgpu's WebGL2 limits with the adapter's texture dimensions, so compute shaders and storage buffers are optional. A PNG capture larger than the device's readback buffer limit is refused with the bytes needed and the limit. The startup log names the selected backend, and agents read it in `session_info.host_gpu` while Studio shares.

- The 2D composite draws its letterbox bars, integer-nearest aperture and sharp-bilinear aperture as separate scissored draws, so each pixel runs only its own path. Output bytes are unchanged. On the software WebGPU adapter (SwiftShader) the composite was most of the frame; see [frame budgets](docs/frame-budgets.md).
- `CompositePass::encode` returns the number of draws it recorded (up to 5), and `RenderFrameStats::draw_calls` counts each of them instead of one per composite.
- With the `profiling` feature, `GpuFrameSample` gains `phase_ns`: the frame split at a timestamp before each `RenderPhase` (`GPU_PHASES` entries). Struct literals of `GpuFrameSample` need the new field. Frame-budget receipts report it as `gpu_window.phases`.
- With the `profiling` feature, a failed GPU timestamp readback keeps the window's earlier samples instead of clearing them, and `Renderer::gpu_readback_losses` returns the new `GpuReadbackLosses` counts (mapping, range, reversed timestamps, conversion) since the last reset. Frame-budget receipts report them as `gpu_window.readback_losses`.
- Removed `engine_gpu_2d`, the duplicate lean 2D renderer, and the lean side of `tools/render_bench` (its `lean` feature, `render-bench-lean` and `render-bench-wasm-probe-lean`). `engine_render` stays the 2D renderer; its many-texture batching and device-loss recovery were ported from the lean renderer first. `engine_gpu` and `engine_gpu_3d` are unchanged. `render_bench` and its package now measure `engine_render` alone, and the suite no longer writes lean comparisons, pixel diffs or a presorted parity pass. The crate was never in a release.

### WebSocket client

- `WsClient::send_binary` refuses a payload larger than `ws_adapter::MAX_WS_SEND_PAYLOAD_BYTES` with the new `WsError::PayloadTooLarge { size, cap }`, queueing nothing. Exhaustive matches on `WsError` need the new variant.

### WebSocket server

- When one peer fills all 64 reads of a `WsServerAdapter::poll`, only that batch's newest `StateUnreliable` message is delivered, in its original position. The superseded ones still count in `packets_received` and `bytes_received` and also in `packets_dropped_stale`. Reliable lanes, `InputUnreliable` and shorter batches are unchanged. Use `StateUnreliable` only for snapshots that supersede earlier ones from the same peer.

### Files and Trash

- Studio protects unsaved map and loop edits before Trash. In Studio and MCP, Undo File Action restores a held script's saved text, file checks and edit history. Newly created scripts now start clean after a successful write.
- Rust callers matching `SceneSdkError` with the `project-files` feature should handle `FileHasUnsavedEdits { path, kind }`. MCP reports `file_has_unsaved_edits` for this refusal.
- Rust hosts matching `FileUndoRecord::Trashed` should include the new `script` field or use `..`. Hosts with script drafts can implement `ProjectFileHost::script_drafts` to retain them. Text-only hosts keep the existing `script_source` and `restored` callbacks. The `engine_script::drafts::ScriptOnDisk` import still works.

### Studio camera access

- Replace reads of `studio.camera` with `studio.camera()`. The returned reference is read-only. Clone it for detached calculations. Replace assignments to the projected center with `studio.set_camera_center(logical_pixels)?`. Read the unshaken point with `studio.camera_center()`.
- Use `studio.set_projection(target)?` or `studio.apply_viewport(ops, studio.view_revision(), dry_run)?`. A whole camera can no longer replace the active view. Each map owns its projection history. The existing `engine_editor::GridProjection` import now names the shared scene type. No map file conversion is needed.
- Hosts constructing `engine_mcp::embed::LentView` supply the actual camera center including shake in `display_center`. A preview returns the proposed center in `status` and keeps the live display unchanged.

### Studio animator drafts

- Unapplied animator edits follow their map across tabs and appear in hosted MCP `unsaved_drafts`. Use the owning map's `path` together with `entity` to identify a draft. Rust callers matching `UnsavedDraft::Animator` should bind `path` or use `..`. Pass the map path to `AnimatorDrafts::read_unsaved` or call `StudioState::unsaved_drafts`. Custom Studio lenders can supply `Lender::unsaved_animators`. Saved scene files are unchanged.

### Switching the shared map

- `project_file_edit` gains `op: "open"` (`document.open`). A writer switches the session to another saved map in the same project after saving the outgoing map, stopping Play, finishing gestures and releasing any lease. Readers can preview. In a shared session the writer must be the only attached agent. Opening the previous map returns to its history; a headless host keeps one return history and refuses a third map. Requests queued before a switch fail with `document_changed`.
- Studio's Undo History offers **Share this map instead** for the map being viewed, through the same command, once no agent is attached.
- A preview of another map lists the state a switch clears in `would_reset`; the switch reports `reset` and the destination history's `origin`. Old playtest and AI run IDs stay retired after a switch, and each headless history keeps its own origin. Even a reader's preview of another map needs to be the only attached agent.

### Shared map leases

- A host keeps reading a connection's heartbeats while one of its requests waits for queue space or an answer credit. A second blocked request on the same connection can still delay later heartbeats.

- Studio Undo History and MCP `session_lease` can acquire, release or explicitly break an optional lease on the shared map. `session_info.lease` is null when unleased. `lease_held` identifies the holder when a write is refused. Breaking a lease adds `session.lease.break` to the descriptive destructive tier under the existing write grant.
- The local session handshake now uses version 3 for lease heartbeats. Older bridges and hosts cannot attach across versions. Update and restart Studio or the headless host and all `patina-mcp` bridges together. Restarting either side releases that connection's lease. Session records, map files, history entries and standalone editing are unchanged.

### Export diagnostics

- Studio and MCP `scene_export` share [structured export issues](docs/sprite-import.md#export-issues). Clients checking for `export_error` should handle the specific `code` and use the supplied location fields. Successful plans and receipts are unchanged.
- Rust callers of `engine_sprite::project::export::{preflight_export, export_scene, export_web}` now receive `Box<ExportIssue>` on failure. Use `.message` or `.to_string()` for the old text. Script callers can opt into `attachments_checked` and `ScenePlay::start_checked` for typed diagnostics. The original script methods remain available.

### Networking

- `patina-net-server --export-replay` now exits with failure before overwriting a file if recording is paused, empty or stale. A current but partial window can still export with a [coverage warning](docs/networking.md#replay-coverage-and-recovery) on stderr. Only embedders can collect the previous segment with `take_previous_journal()`.
- Dedicated replay now reports gaps and recovers after oversized checkpoints. Use `journal_for_export()` for the current window. `journal_restarts()` now includes recovery after capture failure. Rust struct literals for `ServerMetricsSnapshot` need the new `journal` field, which defaults when reading older JSON. Replay formats 1–4 are unchanged.

- The dedicated server's replay journal keeps its history when one world edit to the built-in simulation replaces an entity and shifts thousands of sorted records. It records two version 4 patches through a temporary checkpoint, provided both fit the frame's 64 KiB budget, and otherwise restarts as before. Custom simulations are unchanged ([details](docs/networking.md)).
- Native QUIC prefers hybrid X25519MLKEM768 key exchange and accepts X25519-only peers, through an explicit AWS-LC rustls provider on both endpoints. Development certificates still use classical ECDSA P-256 signatures, and browsers choose their own TLS groups. Building native Studio, `patina-mcp` or the desktop download from source now needs a C toolchain. The per-packet CPU cost is measured and accepted, and is not a no-regression result ([details](docs/networking.md#packet-encryption-cpu-cost)).
- Studio's Play x2 movement sandbox and MCP `net_preset` share a transient two-client session per map. Hosts constructing `engine_mcp::embed::LentMap` must now keep an `engine_scene::net::pair::PlayPair::default()` per map and lend it through `play_pair: &mut map.play_pair` on each pump. No project file changes are required.
- The built-in movement host now skips occupied entity IDs and keeps later avatars within the snapshot coordinate range. New replay journals use simulation ID `patina.builtin_move2d.v2`. The default verifier selects v1 or v2 automatically. Callers passing a built-in hook explicitly should use `BuiltInMoveSim::for_replay_id(&journal.sim_id)` to select the recorded rules. The on-disk layout and network protocol are unchanged.

- Dedicated server replay journals use version 4 on the first checkpoint patch. Versions 1 through 3 still load and replay. Rust consumers matching `ReplayEvent` should handle `Patch { delta }` and use the replay verifier to reconstruct state. `REPLAY_JOURNAL_FORMAT_VERSION` names the newest readable version. A journal without patches can still be version 3.

### Editor and MCP

- Studio and MCP scene validation warn when a parameter name selects a different parameter by stable ID. Rust clients can match `engine_scene::preview::SCRIPT_PARAM_SHADOWED` (`scene.script_param_shadowed`). The warning gives the key to use and leaves Play and export available.

- MCP `session_info` can poll map changes in Studio and headless sessions. Call it with `{}` for a snapshot, then pass `events.epoch` and `events.cursor` as `epoch` and `since`. The host keeps the latest 16 committed edits, undos, redos and map switches in memory. A non-null `events.gap` means refresh the map from a new snapshot.

- A Preview 1 project opens in Studio with an offer to upgrade it (File > Project upgrade…), and MCP offers the same `project_upgrade`: a report first, then a backup, the upgrade and a restore. A material saved or upgraded by this version records a version, so Preview 1 no longer opens it.

- Studio recovers unsaved maps and drafts after a crash.

- Studio's isometric view now draws point and spot light glow, in edit and in Play. Each light keeps the flat glow unskewed at its projected position, as sprites do. The same additive glow appears in exported diamond games. It does not cast shadows.

- When several project files share a prefab ID, every host uses the last file in path order, as before, and now says so: discovery reports each shadowed file naming the one used, and Studio and MCP refuse to open a shadowed file (`prefab_id_duplicate`, both paths). Rescans after file actions keep long-running hosts in step with new ones.

- Undo File Action now restores a trashed prefab's unsaved edits and draft history in Studio and MCP. Hosts with prefab drafts expose them through `ProjectFileHost::prefab_drafts`. Rust matches on `FileUndoRecord::Trashed` can use `..` to ignore its new `prefab` field.

- Prefab saves now detect formatting-only changes on disk. Use **Reload** or MCP `prefab_edit` with `op: "reload"` to adopt the file. Undo restores earlier edits. Native Rust hosts holding a parsed prefab with `hold(..., true)` need to call `reload` or use `open` to establish a byte baseline before overwriting a file.

- Added **Unset** to the prefab tab and `unset_field` to MCP `prefab_edit`. Both use `PrefabOp::UnsetField`. Exhaustive Rust matches on `PrefabOp` should handle this new variant. Unavailable plugin components remain read-only.
- While Studio hosts, MCP `sound_loop` shares Studio's unsaved edits, undo, redo, recovery and save. On `draft: true` from `read`, pass `path` and `expected_revision` on changes and use `save` to write. Standalone saves and the sidecar format are unchanged. A save checks that the loop still fits the track on disk.
- Rust hosts constructing `LentMap` supply `loop_drafts` from their own `engine_sprite::project::sound_loop::LoopDrafts`. Handle `UnsavedDraft::SoundLoop` in exhaustive matches.

- Added the shared live session (ADR-0014 Phases 1–2, proven in Linux CI). Several agents can share one map through `patina-mcp --host`, or Studio can share its open map with agents (`--share`, or Share Map with Agents). There is one document and one undo history, with an actor on every entry and undo by entry ID across actors. Revision conflicts name who changed the map and where (`conflict_path`). The person's drag, brush stroke or typing stops at an agent's change. Agents run their file actions through Studio's Files code, and Studio's unsaved material and sprite drafts are shared. `session_info.session` lists who shares the map. MCP-4 is partly implemented. Multi-map leases, scoped access and approvals remain.

### Runtime

- `engine_core::LocalStorage::in_memory` never reads or writes the browser's `localStorage`; before, in the browser it did. On WASI hosts (Wasmtime), which have no settings store, a store opened with `LocalStorage::new` refuses `set` with `StorageError::Io` instead of panicking, and the console logger and panic hook are installed only in the browser.
- Added optional native binding arrays for plain RGBA sprites in `engine_render`. The renderer preserves image and stable ID order. `SpritePrepareStats::batches` counts logical runs and `RenderFrameStats::draw_calls` counts submitted draws. Use `Renderer::use_bounded_sprite_batches` or `render-bench-current --table-mode bounded` for comparisons. The benchmark reports the active path in `environment.renderer_mode`.

- Added device-loss recovery to `engine_render`. The window render system rebuilds automatically when the backend reports loss. Embedders can call `Renderer::is_device_lost` and `Renderer::recreate_device`, then recreate external targets. Detach custom overlays before recovery. WebGL2 context loss requires a reload. Exhaustive matches on `RenderInitError` must handle `WebGlContextLost`, `OverlayNeedsRebuild` and `RestoreShader`.

- Added `resume_capacity_drops` to the session manager and dedicated server metrics. Older JSON snapshots read as zero. Rust callers constructing `ServerMetricsSnapshot` literals should initialize the new field to zero.

- Fixed same-player reconnects after long matches. The dedicated host starts the resume window when it observes a transport disconnect. Custom hosts can pass that time to `ServerSessionManager::on_disconnected_at`. The existing `on_disconnected` uses the peer's last message time.

- Added `patina.has_menu_answer` and `patina.menu_answer` to the built-in script registry. Desktop Studio Play and the exported player update the queries when the game menu closes. Custom hosts can provide the same reads with `ScriptRuntime::set_menu_answers` or `ScenePlay::set_menu_answers`. Existing scripts need no conversion. A custom query using either new ID must move to its own namespace.

- Added the modular sans-I/O multiplayer networking foundation (`engine_net`, `engine_scene::net`, `docs/networking.md`): versioned public traits (`NET_API_VERSION = 1`: `TransportAdapter`, `SimulationMode`, `NetCodec`, `Authenticator`), bounded zero-panic bitstream codec (`18 B/input`, `~151 ns/pkt`), token-bucket rate limiters & sliding replay windows, versioned handshake with single-use rotated resume tokens, native encrypted **QUIC TLS 1.3** (`quinn`/`rustls`, ALPN `patina-1`, 0-RTT disabled, constant-time SHA-256 leaf pinning), HTTP/3 WebTransport on the same UDP port as native QUIC (path and origin checks, session close with reason, 14-day browser certificates, `patina-net-server --dev-browser-cert`) with a complete browser `WebTransportAdapter` and Studio + MCP `webtransport_check`, verified in Chromium 159 and Firefox 159 together with the WebSocket fallback (`tools/net_verify/browser_transports.mjs`), + a Chromium page-script probe of WebTransport failure, `WsFallbackAdapter` + non-blocking loopback-guarded `WsServerAdapter` + `MultiTransportAdapter` cross-transport multiplexing, ECS `NetReplicationPlugin` (in-process `SimulatedLink` bridge only), authoritative interest-filtered delta snapshots + `SnapshotInterpolator2d`, deterministic `RollbackSession`/`LockstepSession`/`RewindBuffer`/`ShardRouter` + live two-shard QUIC border handoff, hostile-input parser fuzzing & 12-bot soak, privacy-redacted `NetReplayJournal` bisection + `IntegrityHook` seam, `Play ×2` QUIC loopback smoke check + per-game `SchemaManifest` packet inspector, standalone headless `patina-net-server` binary with OpenMetrics/Prometheus `/metrics` & `--ws-fallback-bind`, a `DedicatedServerHost` that admits players only through the session handshake and the game's `Authenticator` (per-peer transport security, `Welcome` naming the player's `controlled_entity`, sequenced inputs and epoch-stamped `StateDelta` snapshots) with a transport-agnostic `SessionClient`, a `FallbackClient` that switches from WebTransport or QUIC to the WebSocket fallback when UDP is blocked or silently dropped (Studio **Run fallback check**, MCP `net_preset` `op: "fallback_check"`), and a browser end-to-end check of WebTransport and UDP-dropped players on `patina-net-server` in Chromium and Firefox, playable `coop_relay` WebGPU/WebGL2 demo, and full Studio + MCP `net_preset` parity.

- Added layered Adobe `.psd` import (`engine_sprite_import::psd`, `.sprite.json` recipes & `Layout::PsdLayers`) with PackBits RLE/Raw 8-bit RGB & Grayscale decoding, folder groups, Unicode `luni` names, blend modes, opacity, hidden-layer propagation, Studio Sprite Editor layer toggles & live hot reload, MCP `sprite_import_*` + unified export bundling, Mesa Vulkan/GL GPU readbacks, native/WASI determinism, and playable `psd_atelier` WebGPU/WebGL2 verification.

- Added 2D spline terrain (`engine_core::spline_terrain`, `engine_render::SplineTerrain2dPlugin`, reflected `engine.spline_terrain_2d`): open hillsides with skirts and ear-clipped closed concave polygons, Catmull-Rom/corner spans, outward-normal top-edge cap ribbons, surface height & circle collision queries, Studio `View → Spline gizmos`, MCP `debug_session` parity, unified export bundling, Mesa Vulkan/GL GPU readbacks, WASI determinism, and playable `rolling_ridge` WebGPU/WebGL2 verification.

- Added 2D skeletal rigging (`engine_core::rig2d`, `engine_render::Rig2dPlugin`, reflected `engine.rig_2d`): deterministic FK hierarchies, analytic 2-bone IK, 4-bone linear-blend mesh skinning, fixed-tick clips, and live sprite-swapping slots with Studio `View → Rig gizmos` + Play preview, MCP `debug_session` parity, unified export bundling, Mesa Vulkan/GL GPU readbacks, WASI determinism, and playable `puppet_workshop` WebGPU/WebGL2 verification.

- Added shared entity lifecycle commands (`entity.spawn`, `entity.delete`, `component.remove`) and the headless empty-project → build → debug/replay → Web + desktop export end-to-end stdio proof (`mcp6_e2e.rs`), extended Studio 2D UI accessibility (`TextInput`, captions, WCAG + CVD contrast checks) & 2D material authoring parity, and added Dynamic 2D Physics Studio gizmos (`View → Physics gizmos`), isolated 60 Hz Play preview, and matching MCP `debug_session` / `debug_pins` solver parity.

- Added reflected 2D spatial audio emitter authoring (`engine.audio_emitter_2d` / `engine_core::AudioEmitterConfig2d` + `AudioListener2d`) with automatic `AudioPlugin` voice syncing (`sync_authored_audio_emitters`), Studio Inspector + Edit-mode near/far acoustic reach gizmos, zero-custom-tool MCP reflection parity, unified Web + Desktop export bundling of referenced `.ogg`/`.wav` assets and companion `.meta.json` loop sidecars (`authored_scene`), and native + WASI verification.

- Added reflected 2D GPU particle emitter authoring (`engine.particle_emitter_2d` / `engine_core::ParticleEmitterConfig2d`) with automatic `ParticlePlugin` runtime syncing (built-in procedural quad or project PNG, alpha/additive blend, birth/mid/death size and color curves, `(X, Y, H)` ballistics, live hot-update and teardown), Studio Inspector + live viewport preview + Edit spread gizmo, zero-custom-tool MCP reflection parity, unified Web + Desktop export bundling (`authored_scene`), Mesa Vulkan/GL GPU readbacks, WASI parity, and Chromium WebGPU/WebGL2 pixel verification.

- Added 2D atomic `SortingGroup`s (hierarchy-scoped via `Parent` and flat shared `group_id`) and 8-channel hardware stencil `SpriteMask` / `SpriteMaskInteraction` cutouts (`VisibleInsideMask`, `VisibleOutsideMask`, alpha cutoff, RGBA and indexed palette masks, unlit and Lit World2d) with reflected `engine_scene` components, Studio viewport/Inspector support, MCP reflection parity, Mesa Vulkan/GL readbacks, and the playable `sprite_masks` WebGPU/WebGL2 example.

- Studio and MCP provide a unified Export game flow (`File → Export game…`, `scene_export_targets`, `scene_export`) listing Web, Windows, macOS and Linux. Web exports from any OS; native desktop exports build standalone per-OS executables/app bundles with packaged `assets/` on their matching host OS and disable non-host desktop targets with plain host-OS explanations. Release SDK bundles ship both the web player and host native player (`player/patina-player`) and verify clean-folder standalone launch.

- Sprite recipes and native Aseprite import settings support per-frame and per-clip solid and sensor collision rectangles in untrimmed source coordinates, with clip fallback, empty-frame suppression, Studio visual rectangle editing, shared MCP `set_hitboxes` commands, and live `ColliderParts2d` physics synchronization across flips, trim and hot reload.

- Studio and MCP can start from an empty directory, preview and undo a new project, save it and open its map without installing sample art. The SDK smoke test starts from that command and exports a playable scene.

- A headless Navigation Town route shares the playable town’s ladder and gate. MCP can run the successful route or the jammed-gate regression and inspect frame timings.

- Four diagnostic game builds record frame and system CPU percentiles, GPU timestamps where supported, draw counts and scoped memory totals. CI runs the desktop game and both browser renderers.

- Games can capture a local Rust panic with a bounded journal, approved save/settings and hashed panic frames. Studio and MCP inspect the recovered session.

- Games can drive sprite animations with deterministic named states, typed parameters and buffered triggers. Studio and MCP sample the same source clips and frame events.
- World2d draws authored WGSL materials on individual sprites and selected tiles. Dye House verifies that adjacent unbound art, reference lighting, palette selection and fractional opacity survive a material edit.

- Four local players can pair controllers, rebind actions, reconnect, share a camera and set their own haptic intensity. Signal Ferry uses the normal gamepad API and routes scripted bell cues to one player's motors.

- Studio and MCP place imported sprites and Aseprite tile layers in a new scene. The SDK exports that scene to a standalone web player. Linked tilesets reload through an explicit project dependency list.

- Games can opt into fixed-tick 2D box and circle dynamics, collision materials, sensors and hinges. The depot connects the existing kinematic character to a crate scale and a seven-pin bridge. Studio and MCP edit the same body and joint descriptors.

- Studio and MCP share source import, preview, clip editing and undoable reimport for native Aseprite, PNG sheets and individual PNG frames.
- Games can load native Aseprite artwork with indexed palette switching, playback and desktop hot reload. PNG recipes retain stable frame and clip IDs across slicing and reimport. The Aseprite Desk exercises both paths.
- Echo Quarry mixes synchronized music stems and stingers, raycast-based wall filtering, room echoes, weather ambience and footsteps. Games can read the audio sample clock and protect priority voices.

### Distribution

- The candidate includes editable Meadowbrook and Firefly Crossing templates. The [three recipes](docs/authoring-checks.md#build-three-games-from-empty-directories) are in `sdk/tools/distribution/recipes/` with their runner in `sdk/tools/authoring_verify/`.
- Main and blank manual builds use numbered development versions. The workflow checks each desktop download, then verifies the three archive names and SHA-256 files together. For a candidate build, enter its version in the manual workflow. The workspace version remains `0.1.0`.
- A version tag push publishes automatically after the workflow checks the tag, target commit, draft and three archive and checksum pairs. It refuses unexpected assets and tags that already have a published release. Main and manual checks never publish.
- Downloads keep only Studio and the documents at the top level. `patina-mcp`, `patina-save`, `patina-debug-capture`, `patina-proxy-fit` and `patina-build` move to `tools/`, and the playable Overworld game to `examples/`. On macOS the capture helper is signed inside the Studio app, and `tools/patina-debug-capture` links to it. `tools/patina-build` finds the bundled SDK from any working directory and reports a missing SDK instead of building another workspace.
- Third-party notices also cover the crates that only the Wasm players use, from locked host and Wasm metadata deduplicated by package ID.
- The browser notice check matches each crate's full name and version, including prereleases, so a sibling crate cannot stand in for a missing one.

### Authoring

- Studio and MCP can make 2D structures destructible, then check and preview them. They break when a script hits them in Play and in exported games, and an agent can hit them in a debug session. Rust games enable the `destruction-2d` feature, off by default. 3D destruction is groundwork only.

- Scripted camera shakes respect reduced motion: windowed Studio Play and the exported desktop and web player read the OS or browser preference at launch and, when it asks for reduced motion, show no shake and report `script.camera_not_played` ("suppressed by reduced motion"). Script ticks, checkpoints and replay digests are unchanged; an unknown preference, headless Studio and `--smoke-ticks` runs keep full strength. `SceneCamera::with_reduced_motion` takes the host's preference.

- Studio’s Comments dock and `patina-mcp` now share one project-scoped local `DBG-*` world-comment pin store (`engine_debug::debug_pins::store`). Studio supports inline pin editing, `patina-studio --verify-replay` adds `--json` and `--ignore-project-digest`, and `patina-mcp` adds isolated fixed-tick debugger control (`debug_session`: start, freeze, resume, step, step_until region/field/event/tick, rolling replay scrub, ECS/event inspect, annotated frame capture, stop) plus `debug_pins` (list, read, create, edit, allow-listed ZIP export, and deterministic fix replay verification with `first_divergent_tick`, `state_digest`, and `screenshot_diff`) without mutating authored scenes.

### Fixed

- Studio playtests resolve the project directory before checking script paths. Projects opened through a directory alias can use their own scripts on macOS and Windows.
- The Firefly Crossing browser check reads the centre of each scaled pixel directly. A moving camera could previously fail the check when the screenshot was resized.

- Chromium WebTransport sessions no longer drop 5 s after their first reliable message. Chromium opens its QPACK streams lazily, so they arrived empty and the server stopped them. Networking also fixes: datagram floods no longer evict connection or reliable events; WebSocket sends are bounded and never duplicated on retry; a WebTransport CONNECT stream has a byte budget; dropped clients release their sockets and browser objects; and reordered UDP inputs replay identically.

- LDtk import refuses a file whose grid sizes or positions overflow (`ldtk_out_of_range`). A hostile or corrupt file used to crash Studio, or move tiles and entities in release builds.

- New Scene, the starter sample and templates, and LDtk import refuse when a file already sits at the map's path (`scene_target_exists`). They used to take the path, and the next save replaced that map. A refused New Scene keeps its dialog open.

- Patina Script lists at most 200 problems per file, then one `PS0003` that counts the rest. A file of junk used to report one problem per character (262,145 for 256 KiB), all returned by MCP `script_read`.

- Patina Script refuses a second `verb` with the same name (PS0101) and an `extends` whose parent name two files declare (PS0107, naming both files); a module name or `import` picks one. Both used to drop code silently.

- A script tick on a worker pool no longer hangs when a host query panics on a worker, and no longer drops that tick's intents and timers when the pool fails: the work runs on the serial path with the same result. A panicking pool job now fails its handle instead of leaving it unanswered.

- Save Scene As and New Scene refuse a target that resolves, through a file link or a path outside the project, to a map open in another tab with unsaved edits. They used to overwrite that map's file.

## [0.1.0-preview.1] - 2026-12-10

### Runtime

- Retained menus and world text support OpenType shaping, font fallback and bounded raster or MSDF glyph atlases. The Lending Counter supports English, Japanese and Arabic with editable player names at two text sizes.
- Harbor Menu supports native AccessKit and browser accessibility actions, switch and keyboard navigation, IME composition, captions and saved player preferences.

- Games can play, rewind, scrub and skip a fixed-tick cutscene. The Floodgate exercises moving actors, a scripted storm, localized subtitles and sound. Studio and MCP can sample the same authored timeline.

- NPCs can choose actions from perception, schedules and remembered events. Town Day exposes the decisions in the game, Studio and MCP.
- Painting terrain updates neighbouring tiles, collision and navigation. Terrain Painter lets a player block a route, take a detour and reopen it.
- Games can declare and prewarm custom WGSL post materials. Saltworks shows water, heat and damage effects. Studio and MCP can preview, edit and undo changes, and failed desktop reloads retain the last valid shader.

- Save slots retain versioned progress across area unloads. They support interrupted-write recovery and portable import/export between the browser and desktop.
- Navigation agents can follow weighted routes, cross directed links and share a flow field. The playable town demonstrates rerouting around a closed gate.
- Games can record fixed-step profile samples and replay a headless input bot. Studio and MCP can inspect the same authored navigation and scene fields.
- WebGPU uses the adapter’s supported limits and the authored lighting tier. Chromium checks the presented pixels on both WebGPU and WebGL2.

- Game catalogs can drive menu, world and dialogue text with Fluent selectors, per-player language switching and pseudo text. The sample catalog checker reports missing keys and hard-coded dialogue.

- Fixed-tick tween clips animate reflected scalar, vector and color fields. Scripts can play a clip in a running game or Studio preview.

### Distribution

- Tagged releases build one native Studio download per OS. Each bundle includes the SDK, tools, editable project, replay, quickstart and SHA-256 checksum.

### Authoring

- Studio and the local stdio MCP host share tile painting and reflected property edits. The host exposes catalogued schemas, revision-checked transactions, undo/redo and explicit scene saving.

### Fixed

- Studio routes undo to the active prefab, script or sound tab. Renaming or moving a sprite or sound preserves its companion metadata. A stationary pointer no longer resets the keyboard paint cursor. A failed replay journal creation preserves existing session data and can be retried.

- Flash onsets are rate-limited when restoring an earlier transition snapshot or reinserting the same flash after an intervening frame.

- Editing, adding or deleting loop metadata reloads the existing audio handle. A playing voice finishes with its original settings. Replaying that handle adopts the new loop and gain.

- HD lighting samples align with sprite texels across atlas flips and foliage sway. Spotlights respect cone and receiver masks, particles retain the correct share of local light under grading, and switching lighting Off releases its GPU targets.

- The desktop CI decoder corpus checks its allocation budget on platforms with memory telemetry. macOS and Windows keep running all functional checks. Linux still requires readable VmRSS and VmHWM values, and Wasm retains its linear-memory budget.

### Added

- Studio can bind an atlas to a painted layer, undo the edit and save the scene. Area streaming loads its atlas and displays the painted tile IDs at their original world positions and layer elevations.

- Studio’s Comments dock records its 20 Hz play session, freezes on F9, and pins a note to a 2D scene entity. Reopening a pin selects its stable entity ID. Local bundles include the pinned gameplay journal when replayable.

- Streamed LDtk and Studio regions can publish authored solid and sensor tiles to the fixed-step collision world. Eviction removes the region’s terrain without disturbing neighbouring areas or independently installed grids.

- The browser asset loader can decode eligible opaque PNGs with ImageBitmap. Indexed, translucent, tagged and high-depth images keep the engine decoder to preserve artwork bytes.

- `cargo xtask atlas-pack <output.json> <input-directory>` packs trimmed PNGs without rotation into a bounded WebGL2 atlas. Runtime frame origins are preserved, including for empty sprites.

- Local replay journals hold sparse gameplay inputs and ordered intents. Studio can replay a pinned session from tick zero against the original authored project and report the first divergent 60-tick state hash.

- The local debug capture helper polls three GPU readback buffers and maintains a rolling 30-second H.264 clip. F9 freezes the clip at the pause boundary and the local ZIP exporter verifies the captured MP4 digest.

- Textured oblique meshes draw within World2d and intersect actors at their reconstructed depths. Meshes receive lighting and cast cutout shadows. Grading preserves the lamp contribution, and reduced-motion lighting holds sun direction through each lighting period.

- Studio previews the six sidecar proxy shapes and light cones in the 2D viewport, with point and spot light descriptors shared by the scene loader and renderer.

- Web builds emit an install manifest and home screen icons. The canvas follows its own CSS box through the native device-pixel observer or DPR fallback. Controller prompts follow remapped actions with an optional handheld lock. Diagnostics expose peak Wasm pages, and size-report prints the entire budget table before returning its exit status.

- Studio authors scene triggers and dialogue and previews sprite clips and audio loop points. Entering an authored sensor fires its script in play mode. Saved audio loop points use sample frames.

- Medium and High World2d lighting reconstruct receiver height and shade props with snapped local lamps, spot cones, occlusion, emissive floors and per-sprite receiver masks. Reference lighting preserves painted RGBA bytes on Vulkan and GL. The dense-scene browser benchmark can enforce a device-specific p95 budget.

- A shared post registry runs programmable stages, 2D contact darkening and a ground-plane focus band. Scene transitions include fade, wipe, pixel mosaic, rate-limited flash and custom WGSL. Shake, zoom, flash and UI pulse have independent preferences.

- Seeded 2D particle emitters support fixed-tick bursts, weather wind and GPU-interpolated lifetime curves. Alpha and additive particles draw before scene grading and UI.

- Patina Studio imports PNG and Aseprite sheets with clip preview, edits prefab documents, and supports multi-entity selection and copy/paste tile stamps.

- Camera-driven area bundles prefetch scenes, prefabs, LDtk chunks and tilesets. Publication waits for dependencies, failed arrivals can be retried, and shared assets survive while handles are live.

- Positional audio voices track emitter/listener distance and direction in world pixels. Web Vorbis music retains compressed packets, decoding across resampled loop seams. A configurable resident PCM budget counts clips held by active voices after eviction.

- Medium and High 2D lighting build world-aligned directional occlusion maps with packed height and group IDs for receiver self-shadow tests.

- Fixed-step 2D characters slide against static colliders and selected IntGrid tiles. Sensor events report fast crossings, and queries expose overlaps and nearest segment hits in world pixels.

- Low-tier `ProxyMask` projects all six proxy shapes and contact ellipses onto 2D receivers with a WebGL2-compatible R8 mask. GPU readbacks cover the reference rigs, sprite density, atlas flips and indexed alpha.

- Load validated proxy sidecars onto sprite or prefab instances through the asset server. The CLI and runtime share a v1 parser. Desktop edits update proxy parts, receiver masks and emissive regions.

- Game-authored, deterministic 2D weather fronts with fixed-tick holds, blends and replay seeks. Installing `AtmospherePlugin` applies the simulated fog density and optional sRGB fog tint during look extraction.

### Changed — Repository Renamed to **Patina Engine** (`Patina-Engine`) & Documentation Refresh
- **Repository & Metadata (`Cargo.toml`, `crates/engine/Cargo.toml`):** Updated repository and homepage URLs from `RustEngine` to <https://github.com/mclol0/Patina-Engine> and added searchable crate description, keywords, categories, and `README.md` linkage.
- **Documentation & Stale-File Cleanup:** Added [`README.md`](README.md) (searchable overview, quick start, Cargo feature flags, 20-crate + 2-tool workspace guide, Brotli `.wasm` table, and ADR index) and [`TODO.md`](TODO.md) (prioritized roadmap across Phase 2 3D `M7`–`M9`, 2D proxy lighting `L2b`–`L10`, atmosphere/particles/post-FX v2, sans-I/O multiplayer `N1`–`N3`, Patina Studio `E2`–`E4`, and rolling debugger `S2`–`S4`); refreshed [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`STATUS.md`](STATUS.md); removed obsolete Nov 30 bootstrap files (`carbon-engine-prompt.md` and `ENGINE_REQUESTS.md`).

### Added — Phase 2 3D Rendering Pipeline Milestones `M1`–`M6` (`ADR-0010`, `ADR-0008 §9`)
- **`engine_mesh` & `engine_render` (`--features mesh3d`):**
  - **`M1`–`M3`:** GPU-free 3D primitives, `Camera3d`, `(X, Y, H) <-> Y-up` reflection math (`FrontFace::Cw` mirrored-hierarchy support), hardened untrusted-input glTF 2.0 `.glb` streaming loader (`< 2.1 MiB` hostile-input delta), LUT-accelerated alpha-weighted CPU mipmaps, weld-by-sort MikkTSpace tangent synthesis, and side-by-side `Pbr` + `ADR-0007` `StylizedBanded` shading in Route A2 (`PixelArtSceneTarget`).
  - **`M4`:** GPU-free `f64` stabilized 1- and 2-cascade directional shadow planner (`0` texel crawl) and lazy WebGL2-safe `Depth24Plus` + `sampler_comparison` `3×3` PCF directional shadow prepass (`0` resident atlas bytes when disabled).
  - **`M5`:** Shared `PointLight2d + LightHeight` and `SpotLight` local 3D light extraction (`<= 32` frustum-culled lights in a WebGL2-safe UBO, `g * light_band * cone` parity across `Pbr` & `StylizedBanded`), glTF `doubleSided` MikkTSpace normal mapping, and lamp-scaled 3D emissive driving `PostBloom`.
  - **`M6` & `ADR-0008 §9`:** Early-Z `sky3d.wgsl` procedural sky dome (`Opaque`/`Mask` -> `SkyDome` `LessEqual` -> `Blend`, `0` float targets, `< 1 ms` 1080p software `llvmpipe` pass delta, lazy `"Off"` lifecycle) and singularity-free analytical 3D exponential height fog strictly reading `Environment::weather().fog_density` & `cloud_cover`, paired with an IEEE-754 `f32::to_bits`-pinned `libm` CPU mirror on native and `wasm32-wasip1`, while preserving `+0 B` default-2D `sprites.wasm` byte-identity.

### Added — In-Context Rolling Debugger `S1` (`ADR-0011`) & `xtask` `5 MB` Brotli Gate (`T-185`, `T-186`)
- **`engine_debug` / `engine_platform` / `engine_render` (`ADR-0011` `S1`):** `F9` `DebugPause`, pre-`Events` `WindowEventHook` input interception, `egui`-free `OverlayPass` hook (`RenderPhase::DebugOverlay`), window-size `render_to_external` clean capture, 2D `plane_xy` + foot-contact unprojection, strict allow-list `comment.json` v1, and pure-Rust privacy-verified `.zip` bundle export.
- **`tools/xtask` (`T-185`, `T-186`):** `cargo metadata --no-deps --offline` example and `required-features` discovery (covering `first_light_3d` / `mesh3d` and directory-form examples), CI `xtask` unit-test execution, and fail-closed `5.0 MB` (`5,242,880 B`) Brotli `.wasm` budget enforcement in `xtask size-report`.

### Added (`@claude` — `T-136` lighting v1, milestone L2a-1: proxy sidecar v1 and `patina-proxy-fit`)
- **New workspace member `tools/proxy_fit`** (package `patina_proxy_fit`, binary `patina-proxy-fit`; `publish = false`): the light-proxy sidecar v1 schema and the generic fit tool's checks (ADR-0007 amendment "L2: proxy sidecar v1 and the fit tool").
  - `sidecar`: schema v1 (`Sidecar`, `Object`, `PartDesc`, `LightAnchor`, `MaskDesc`, `ArtRows`, `PresetTable`; unknown fields rejected), `Object::to_light_proxy` (the tool's own 8-part cap, exit-group names in first-appearance order, then `LightProxy::validate`).
  - `screenfit`: checks (i)-(iv) and attachment as L0's reference defines them, projected with the L1 CPU mirror (`lighting::cpu::shapes::part_cover`, `receive::raycast_camera`); L0-compatible report and `compare_expected`.
  - `rows`: L0 `gable_rows` and the building row helper `fit_building`; `import`: `import-r2` (L0 r2 to v1, lossless, preset fields asserted then dropped); `mask`: the rule grammar and the greyscale mask reader; `sprite`, `sha256` (hand-rolled FIPS 180-4), `project`, `check`.
  - CLI: `check` and `import-r2`; exit 0 pass, 1 a check failed (reports still written), 2 input error.
- Tests (`patina_proxy_fit`): `screenfit_matches_reference_on_synthetic_objects`, `building_row_helper_reproduces_rows`, `proxy_coverage_engine`, `receiver_mask_rule_matches_reference`, `coloured_mask_is_rejected`, `light_preset_assertion`, `sidecar_roundtrip_and_to_light_proxy`, `cli_exit_codes`, `sha256_matches_nist_vectors` and `fixtures_are_small_generic_and_provenanced`, on generic fixtures (`tools/proxy_fit/tests/fixtures/l2`, written by the L2 exporter from the L0 reference; `.gitattributes` keeps them byte for byte). The tool reproduces L0's `screenfit.json` on all 18 L0 objects (gate 7, outside the repository).

No engine crate changes; no pixel change. `Cargo.lock` gains only the `patina_proxy_fit` package; no new external crate, and no new feature on any shared dependency.

### Fixed (`@antigravity` — `T-149`)
- **`engine_camera`: shake mirrors away from a `0`-room bound, clamps without overrun whenever the step centre has room, and latches held values under `R-HOLD`.** Previously S12 clamped per-axis shake to `[−room_lo − overrun_px, room_hi + overrun_px]`, letting kicks and rumbles near a map edge expose up to `overrun_px` of outside background colour even when the level had room on the opposite side. S12 (`bound_shake`) now decides the `±overrun_px` fallback strictly at the quantized **step centre `c`**: `±overrun_px` applies only when `room0` is set or `c` has `0` whole quanta of room on both sides. Whenever `c` has whole-quantum room on at least one side, `overrun_px` is ignored and `(room_lo, room_hi)` is measured from `[c_lo, c_hi]`: if both span rooms are `0` (an interpolated step sweeps from wall to wall while `c` has room), shake on that axis is `0` for that tick; else if one side's room is `0` and the shake pushes into that wall (`room_lo == 0 && s < 0`, or `room_hi == 0 && s > 0`), it mirrors inward (`min(−s, room_hi)` or `−min(s, room_lo)`); otherwise it clamps to `[−room_lo, room_hi]`.
  - **`R-HOLD` mirror-flicker guard:** `CameraRig` tracks `last_raw_shake` and `last_bounded_shake` (`#[serde(default)]`, clamped to `±cap_px` on runtime restore; a snapshot saved before those fields existed resumes with `R-HOLD` reset, and any follow `Cut`, bounds `Cut`, shot enter/exit/reveal by cut, `ShakeLevel::Off`, or tick rewind resets them to zero, while `ZoomMode::Cut` leaves them intact). While the raw held sum on an axis is unchanged (`raw == last_raw`), S12 reuses `last_bounded` (both mirrored and room-clamped non-zero values) provided `|last_bounded| <= |raw|`, keeping it does not leak outside `[−room_lo, room_hi]` (or `±overrun_px` when `c` has zero room on both sides), and it is not a single-tick `0` from a wall-to-wall swept span (`last_bounded != 0 || raw == 0 || center_both_zero`), preventing `1 px` jitter at a wall or walking away from a wall under a held kick from flipping a mirrored value mid-hold.
  - **Interpolated swept span:** `sample(alpha)`'s shake path stays untouched so shake never flips sign mid-tick; with `interpolate = true`, `shake_center_span` computes `[c_lo, c_hi]` across `alpha ∈ [0, 1]` (except after a follow `Cut`, or a centre cut outside target phase, which use `[c, c]`) from exact `[min, max]` endpoint spans on top of `T-167`'s endpoint-exact monotonic `sample` lerp (preserving the focus/lead span across `center_cut` on `Lock + interpolate` `target_phase`), keeping `0` shake-caused outside-bound leak across every `alpha` and step under `Exact` extents whenever the step centre has whole-quantum room on at least one side of that axis (including right after a follow `Cut` to a half-texel focus, closed by `T-167`). Step traces with `interpolate = true` can therefore differ from `interpolate = false`.
  - **Consumer note:** downstream callers or tests that pin exact shake shapes near one-sided bounds will observe mirrored/rectified inward values (and `R-HOLD` latching across held ticks) instead of outward overrun offsets.
  - **Fixtures & docs:** zero checked-in trace or replay fixtures change (`0` re-blessed records). Updated ADR-0009 (§Context, §6, §11), `CameraRigConfig::interpolate`, `CameraRigConfig::interpolated_lock`, `CameraRig::pose`, `ShakeConfig::overrun_px`, `AxisLimits::quantize`, and the `engine_camera` pipeline diagram.
- Tests (`engine_camera`): renamed `shake_room_clamp_ignores_overrun_with_room` (asserting `0` ink while retaining both-zero overrun and `bypass_bounds` assertions), extended `bounds.rs` `bounds_never_exceeded` to `interpolate = true` + `sample(alpha)` with the `target_phase` grid, and added `tests/shake.rs` coverage for `interpolate` off and on across `room = 0, 1, 2`, narrow corridors (`642 px` wall-to-wall span -> `0` for one tick then `-2` at rest) and long jumps (`E1`/`R3-1`), `target_phase` bounds/shot `center_cut` spans (`E2`) plus stamped `Spring` `Cut` and shot-cut `[c, c]` pins, half-texel `320.5` `alpha = 1/6` `target_phase` and moving `Spring` (`320.5 -> 400.0` bit-pattern scan) `0`-ink pins on top of `T-167`, `R-HOLD` wall jitter, walk-in, walk-away, clamped non-zero hold, corridor composition, tick-rewind reset, cut resets across immediate/stamped `Cut`, `SetBounds { Cut }`, `PushShot` and `ReleaseShot` (`R3-2`, with `ZoomMode::Cut` non-reset), serde round-trip mid-hold, pre-`R-HOLD` snapshot fallback and corrupted-snapshot `|raw|`/`cap_px` bounds (`R3-3`), moving (`!settled`) `SubPixel` and `SceneTexel` grids, `Symmetric` `0`-ink walls, `quantum_px` in `[0.5, 1.0, 2.0]`, `ShakeLevel::Low`/`Full`, kicks/rumbles, and a multi-configuration property sweep.

### Changed (`@antigravity` — `T-141`)
- **`engine::prelude` / `engine_core`: remove `ComputedViewport` from `engine::prelude` and document it as a plain value.** `ComputedViewport` is a plain value returned by `ViewportConfig::compute_viewport` — never an ECS resource inserted into `Resources` (`resources.get::<ComputedViewport>()` is always `None`) — and omits `scene_density`, so it cannot reproduce the renderer's view origin or picking geometry on its own. Removing it from `engine::prelude` catches accidental `resources.get::<ComputedViewport>()` lookups on wildcard prelude imports at compile time instead of silently returning `None` at runtime:
  - **Migration:** callers that match renderer placement or convert window/capture coordinates to world/logical space should call `engine::render::ViewportLayout::compute` with `ViewportConfig` and the live window or capture physical size; callers or tests that intentionally name the raw value type should import `use engine::core::ComputedViewport;` (or `engine_core::ComputedViewport`).
  - **Tests & Docs:** documented plain-value / non-resource semantics and `ViewportLayout::compute` guidance on `ComputedViewport`, `ViewportConfig::compute_viewport` and `engine::prelude`; added `crates/engine/tests/viewport_prelude.rs` and a `compile_fail` doctest on `engine::prelude` (`use engine::prelude::ComputedViewport;`).

### Fixed (`@antigravity` — `T-167`)
- **`engine_camera`: eliminate 1-texel `CameraRig::sample` tie flicker at rest and on stationary half-texel axes.** `glam::Vec2::lerp` evaluates `p * (1 - alpha) + q * alpha`, which can round 1 ulp below `p` when `p == q` (for example `320.5` at `alpha = 1 / 6` rounds to `320.49997`, flipping `packer_snap` from `321` to `320` on intermediate render frames while `pose().center` stays at `321`). On the `Lock + interpolate` target-phase path, `CameraRig::sample` now returns `self.curr.center` directly when `prev_focus_s == focus_s`, `prev_l == lead.l` and either `dead_zone == Vec2::ZERO` or `prev.center == curr.center`, and replaces `glam`'s lerp in `sample` with an endpoint-exact, monotonic per-axis helper (`p` when `p == q` or `alpha <= 0`, `q` when `alpha >= 1`, else `(p + (q - p) * alpha)` clamped to `[min(p, q), max(p, q)]`, with a `p * (1 - alpha) + q * alpha` fallback when `q - p` overflows on huge opposite-sign spans, using only ADR-0009 §12 arithmetic). Step poses (`output()`) and checked-in trace/replay fixtures are unchanged.
- Tests (`engine_camera`, `tests/quantize.rs` and `tests/shots.rs`): stationary half-texel foci (`320.5`, `-993.5`, `(2k + 1) / (2n)`) across densities `1..=4`, dead zones, offsets and held/releasing lookahead at `alpha = 1 / 6`, `k / 144` and `k / 1000`; single-axis stationary half-texel foci while the orthogonal axis moves positively and negatively; `1-ulp` half-texel steps (`320.5 -> 320.5.next_up()`), asymmetrical endpoint precision and `±2e38` opposite-sign overflow fallback; eased shot exit onto stationary half-texel `target_phase` with zero and non-zero dead zones. Synced `CameraRig::sample` rustdoc and ADR-0009 §11.

### Changed (`@antigravity` — `T-153`)
- **`engine_platform::prefers_reduced_motion` now queries native desktop OS reduced-motion preferences on Windows, macOS, and Linux** (while keeping `wasm32` `matchMedia("(prefers-reduced-motion: reduce)")` unchanged and `#![forbid(unsafe_code)]` intact; no new packages in the engine lock; consumers gain `objc2-app-kit` 0.3.2 on macOS):
  - **Caching:** native targets cache the result in a `OnceLock<Option<bool>>` on first call (`cached_reduced_motion`) so subsequent calls return the identical value without repeating OS, file or IPC queries; unsupported non-wasm targets (`android`, `ios`, etc.) return `None`.
  - **Windows (`target_os = "windows"`):** reads `Windows::UI::ViewManagement::UISettings::AnimationsEnabled()` and maps `enabled` to `Some(!enabled)` (`None` on any WinRT error; initialises COM's implicit MTA if not yet initialised, harmless before `winit` window creation).
  - **macOS (`target_os = "macos"`):** reads `Some(NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion())` through safe `objc2-app-kit` bindings without requiring a main-thread marker.
  - **Linux (`target_os = "linux"`):** unified `query_linux` reads `$XDG_CONFIG_HOME` (when non-empty and absolute, else `$HOME/.config`) `gtk-4.0/settings.ini` before `gtk-3.0/settings.ini` (`[Settings] gtk-enable-animations`, following GLib `GKeyFile`: `#` comments only and case-sensitive `true`/`false`/`1`/`0`), and adds an off-by-default `linux-portal` feature on `engine_platform` (re-exported as `engine/linux-portal` via `engine_platform?/linux-portal`) that queries `org.freedesktop.portal.Desktop` `org.freedesktop.portal.Settings.ReadOne` (falling back to v1 `Read` on `MethodError` other than `NotFound`) for `("org.freedesktop.appearance", "reduced-motion")` and `("org.gnome.desktop.interface", "enable-animations")` on a helper thread bounded by `recv_timeout(250 ms)` (covering pre-SASL and post-SASL `Hello` connection stalls) plus `zbus`'s `method_timeout(200 ms)` (covering unanswered post-`Hello` `ReadOne`/`Read` calls). Portal `reduced-motion == 0` (or an unknown value) means "no preference" (`None` when alone), while `enable-animations = true` (or `settings.ini` `true`/`1`) gives `Some(false)`; any source requesting reduced motion (`reduced-motion == 1`, `enable-animations = false`, or `settings.ini` `false`/`0`) wins with `Some(true)`.
- **Tests, CI & Docs (`engine_platform`, `engine`, `.github/workflows/ci.yml`):** unit tests for `OnceLock` single-query caching, portal scalar mappers, multi-source combiner truth table, GLib `GKeyFile` `settings.ini` parsing (`#`-only comments and case-sensitive booleans) + `gtk-4.0` -> `gtk-3.0` fallback, `XDG_CONFIG_HOME` resolution, and helper-thread timeout bounds; `linux-portal` tests (run in CI on `ubuntu-latest` with `dbus-daemon`) covering an in-process `zbus` answering portal across the full 36-case `(reduced-motion × enable-animations × settings.ini)` matrix through `query_linux`, v1 `Read` fallback, genuine post-`Hello` unanswered `ReadOne` `method_timeout`, `zvariant` wire decoding, and non-blocking `UnixListener` pre-SASL / post-SASL `Hello` stalls (`< 1 s` load-safe ceilings); `--all-targets` `wasm32` `cfg` hygiene; updated `ARCHITECTURE.md`, `docs/adr/0009-camera-rig.md`, and `STATUS.md`.
- **macOS not yet compiled:** the macOS path (`accessibility.rs`, `NSWorkspace`) has not been built by any CI or machine; owner decision 2026-12-06: "we dont need to build for mac rn". It stays uncompiled until the project targets macOS.

### Fixed (`@antigravity` — `T-162`, `T-169`)
- **`engine_ui`: active pointer/touch presses are cancelled and held navigation auto-repeat stops when the window loses focus or is hidden.** `UiInputTracker` now keeps a persistent `EventReader<WindowLifecycleEvent>` (reading the bus registered by `PlatformPlugin` when present, without registering it itself). In any frame whose `Events<WindowLifecycleEvent>` carries `FocusChanged(false)` or `VisibilityChanged(false)`:
  - after applying that frame's `RawInputEvent`s, `UiInputTracker` records `mouse_forgotten |= mouse_down`, clears `mouse_down = false` and `touch = None`, and suppresses `pointer.just_released = false`; `MouseButton { button: Left, pressed: false }` swallows the single late physical release when `mouse_forgotten` is set (and `pressed: true` clears `mouse_forgotten`). `UiTree::handle_pointer` clears `pressed` and `drag` whenever `!pointer.down && !pointer.just_released` (with no `#[cfg(test)]` mode switch on `UiTree`, `T-169`). Unlike `InputState` (`T-158`), which keeps both press and release edges on low-level bindings in a loss frame, `UiInputTracker` drops any pointer/touch release edge in the loss frame (both a release of an earlier press and a press-and-release pair inside the loss frame), while a pointer/touch press in the loss frame still moves focus to the hit widget before ending cancelled (`down = false`, unpressed visuals, scroll drag cleared, and zero `UiEvent::Activated` on the loss or on any later physical mouse-up or touch-end). Because the active touch slot is cleared, a forgotten contact's subsequent `Moved` and `Ended` events stay ignored for good, while the next `TouchPhaseKind::Started` contact — including one that reuses the same touch id — becomes the active touch;
  - press-time action edges (`confirm`, `cancel`, and an initial `nav` step from `action_just_pressed`) still fire in the loss frame, while held navigation auto-repeat is suppressed in the loss frame and `held`, `held_time` and `next_repeat` are reset, stopping repeat across gamepad, `InputState`-only hosts and post-`PreUpdate` lifecycle losses (and preventing a same-frame navigation press from staying held into later frames) until a fresh press arrives;
  - **behaviour change for direct `UiTree::update` callers (`PointerInput::down`):** `!pointer.down && !pointer.just_released` now cancels pending press and touch drag state in `UiTree::handle_pointer`, so callers constructing `PointerInput` by hand must set `down = true` on a press frame (and intermediate held frames) that has not yet released instead of passing `down = false`;
  - for `UiPlugin` / `UiInputTracker`-driven input, apps without `Events<WindowLifecycleEvent>` and all runs before any focus or visibility loss (including unpaired mouse releases, multi-touch, and stray events) are byte-for-byte identical to before, with no public API signature change. Updated the cross-reference notes in `engine_input`'s crate docs and `T-158` changelog entry, and documented lifecycle handling on `UiInputTracker`, `UiPlugin`, `PointerInput::down`, and `UiTree::update`.
- Tests (`engine_ui`, `tests::focus_loss`, through `PlatformPlugin` + `InputPlugin` + `UiPlugin` whole frames and tree steps): mouse press cancelled on `FocusChanged(false)` and `VisibilityChanged(false)` (unpressed visuals, no `Activated` when a forgotten mouse button releases over a touch-pressed button, second stray `Left`-up after swallow activating, loss without mouse held or after a loss-frame press+release pair not setting `mouse_forgotten`, `Right`/`Middle` buttons not clearing `mouse_forgotten`, immediate `L+1` press / `L+2` release activation proving persistent `EventReader<WindowLifecycleEvent>`, both release-in-loss-frame cases dropped); touch press and scroll drag cancelled on loss (immediate `L+1` start / `L+2` end activation, no stale touch drag on subsequent mouse drag); forgotten touch `Moved` events ignored for good while the next `Started` reusing the same id activates; `T-162`'s navigation-repeat suppression pinned by post-`PreUpdate` keyboard loss, `InputState`-only host keyboard hold, continuously held gamepad `DPadDown`, and same-frame nav press + loss (alongside an end-to-end `InputPlugin` + `UiPlugin` keyboard sanity check that `T-158` already satisfies); loss-frame `confirm`, initial `nav`, and cancelled-press focus transfer (`D3`); hand-built `PointerInput` `down = false` cancellation vs pre-`T-162` baseline; apps without `Events<WindowLifecycleEvent>` and `12 × 3,000`-frame seeded random no-loss differentials (`consistent` and `stray`) comparing `UiInputTracker` + `UiTree` against a test-only `90b69b9` baseline with zero divergences.

### Fixed (`@claude` — `T-158`)
- **`engine_input`: held keys and mouse buttons are released when the window loses focus or is hidden.** A key or mouse button released while the window is unfocused or hidden is not always reported: winit synthesizes such releases only for keys, never for mouse buttons, and only on Windows and X11 (with presses for the keys still down when focus returns); the web, macOS, Wayland and mobile send none. So its binding stayed held, and a movement or sprint action stayed on, until the key was pressed again. `InputPlugin`'s `PreUpdate` system now also reads `Events<WindowLifecycleEvent>`: in a frame with `FocusChanged(false)` or `VisibilityChanged(false)` it releases every held `InputBinding::Key` and `InputBinding::Mouse` binding, each with a release edge in that frame (`action_just_released` fires for every action with such a binding; `action_pressed` is `false` from then on unless a gamepad or touch-button binding of the action is still held), and forgets the active touches so enabled `VirtualTouchControls` release through their usual evaluation. A forgotten contact stays forgotten until it ends: its later `Moved` events (browsers keep sending them after a blur) move the cursor but do not press the controls again; a new contact presses as usual. Gamepad bindings, the active device, the cursor and the left stick are left alone.
  - Ordering: the loss is applied after the frame's `RawInputEvent`s and before the virtual touch evaluation, so a key or button pressed in the frame of a loss ends released (with both edges, like a press and release in one frame), even when a regain follows in that frame. A key still physically down when focus returns needs a press with `repeat == false` in a later frame; auto-repeat key-downs stay ignored. winit synthesizes that press on Windows and X11; on the web, macOS, Wayland and mobile the key has to be pressed again. The press winit synthesizes when focus leaves and returns within one frame (or when no frame ran while the window was hidden or minimized) lands in the loss frame and does not count, nor does a fresh press made in that frame; this differs from before, where such a key ended held. On X11 the first auto-repeat after the return then arrives with `repeat == false` and holds an auto-repeating key again (winit forgets its repeat tracking on focus loss); keys that do not auto-repeat, such as Shift, stay released.
  - Only `InputState` is covered here: code that tracks buttons or touches from `RawInputEvent` itself must read `Events<WindowLifecycleEvent>` on its own (`engine_ui`'s `UiInputTracker` now does so in `T-162`).
  - Frames without any focus or visibility loss so far are unchanged, as are apps without an `Events<WindowLifecycleEvent>` bus; after a loss, later frames differ only in the `Moved` events of the contacts it forgot, which no longer make them active. No public API change, and `InputState` keeps its fields (the forgotten contact ids live in the system). Documented in the `engine_input` crate docs (*Focus and visibility loss*), `InputState` and `InputPlugin`.
- Tests (`engine_input`, `tests::focus_loss`, through `PlatformPlugin` + `InputPlugin`, both event buses and whole frames): a held key released with an edge on `FocusChanged(false)` and on `VisibilityChanged(false)` (no second edge for a late release); a held mouse button; a press and a loss in one frame (equal to a press and release in one frame); a loss and a regain in one frame (focus and visibility, each in both orders); a synthetic release and press, or a fresh press, in a loss-and-regain frame ends released, auto-repeat does not hold it again, and a later press does; gamepad bindings and the left stick untouched; an action held through a key and a gamepad button keeps `action_pressed` with a release edge; enabled virtual touch D-pad and button released; a forgotten contact's `Moved` events press nothing (before and after a regain) until it ends or its id is reused by a new contact; frames with only non-loss lifecycle events identical to frames without them; auto-repeat after a regain does not re-hold; a fresh press after a regain holds again; a key and mouse button pressed in the frame after a loss hold with one press edge and no second release edge (each lifecycle event is read once); a loss sent after `InputPlugin`'s `PreUpdate` system ran (from an `Update` system) releases in the next frame (the lifecycle bus rotates once per frame); a touch-button binding the game holds itself, with virtual controls disabled, survives a loss; `Moved` touches never set `VirtualTouchControls::last_world_tap_px` (live or forgotten contacts, controls disabled or enabled); a loss does not move the cursor (mouse or touch).

### Added (`@claude` — `T-137` P1b-1 zoom render path)
- **Zoom render path** (camera ADR-0009 §10): a game turns it on by giving its rendered `Camera2d` a `CameraZoom` with `steps > 0`; the frame is drawn at the zoomed integer scale `S'` (a smaller scene, enlarged by a whole number), the bars and the UI stay where they were, and every zoomed layout keeps an exact texel upscale. Without a zoomed camera every frame is unchanged (pinned byte-identical on Vulkan and GL).
  - `CameraZoom` gains `max_ratio_milli: Option<u32>` (the rig's maximum ratio in thousandths; `None` = no clamp below 8), with `CameraZoom::ratio_milli`, `CameraZoom::max_ratio` and `CameraZoom::UNCLAMPED_RATIO`; it keeps `Eq` and `Default`. The adapter no longer masks zoom preferences globally, only for a rig whose camera has no `CameraZoom` (nothing would draw its zoom, so its bounds keep the unzoomed extents): `camera_rig_apply` writes the rig's steps and ratio, and sets the steps of a camera it zoomed back to 0 when that camera loses its rig.
  - New extract `extract_view_zoom` (registered by `RenderPlugin` after `extract_sprites`) and `ExtractedViewZoom { steps, max_ratio_milli }`, read from the same camera `extract_sprites` renders, inserted only while `steps > 0`.
  - `Renderer`: the layout override `base.zoomed(min(steps, allowed))` (a zoom equal to the base layout draws unzoomed); the composite, post lights and post resolve scissored to the unzoomed aperture ∩ surface, with the composite and resolve clearing to the opaque bar colour (linearised for sRGB outputs) while zoomed; the vignette width scaled by `S / S'`; the UI fallback scale stays the unzoomed one. `CompositePass::set_scissor` (public). The renderer keeps one composite bind group per cached scene size; the public `CompositePass::prepare` still keeps one, so a caller that resizes its own `SceneTarget` frees the old texture. No new shader or pipeline; `CompositeUniform` stays 64 B and `PostViewUniform` 96 B.
  - **Scene-size cache:** the scene colour and depth, grade scratch, shadow mask, bloom chain and the bind groups that read them are kept for up to 4 scene sizes (slot 0 the unzoomed size, evicted with every other slot when that size changes; slots 1-3 zoom sizes, least recently used replaced), so revisiting a zoom step allocates nothing; the post-resolve bind groups of the other slots are dropped when the shared post target or fog noise texture is replaced (a surface resize that keeps the scene size). `SceneTarget` generations are now process-wide unique (`post::next_generation`). `Renderer::scene_target` returns the last frame's target; `Renderer::scene_cache_stats` (`SceneCacheStats`, doc-hidden) reports the slots and allocations.
  - `RenderFrameStats` reports the layout drawn (`logical_size` and `scale` of the zoomed view while zoomed) and gains `zoom_steps`.
  - `ViewportLayout::visible_rect()`: the aperture clipped to the surface (for picking, the unzoomed layout's rect rejects the zoom overflow band).
  - `ViewInfo` (`engine_camera`) gains `crop: Option<ViewCrop>` (`#[serde(default, skip_serializing_if = "Option::is_none")]`, so recordings keep their bytes) and the new `ViewCrop { surface_size, full_logical_size }`: the surface the composite crops the scene to and the layout's full logical size. `camera_view_info_for_mode` sets it under `IntegerCrop` (on the integer path), and `ViewInfo::zoomed` then frames, per axis, the part of the zoomed scene the surface shows: `Lr = min(L2, ceil(surface/S') + 1)` of the zoomed scene `L2 = ceil(full·S/S')`, plus one logical px when `(L2 − Lr)·D` is odd, so the view keeps the zoomed scene's texel parity and their centre texels coincide (REVIEW2 #16). The zoomed crop view's `Exact` extents contain what the surface shows within half a physical px at every camera phase (also at density 1 with odd internal sizes), never frame past the zoomed scene, and keep at most 11/6 world px of the level's edge off the surface (5/4 at density 2, 9/8 at density 4). `ViewInfo` literals that list every field need the new field.
  - `post::vignette_width_for_zoom` (doc-hidden), used by the post stack and its tests.
  - Deferred: the WebGL2 first-visit budget (at most 2 ms at 1080p) waits for the lighting scope's browser harness; P1b-1 times the first visit natively (`zoom_scene_cache_slots`).
- Tests: `camera_zoom_round_trip_is_byte_identical` (in `gpu_camera_off.rs`, Vulkan and GL: zoom in, out and removed equals a never-zoomed camera); `gpu_camera_zoom.rs`: zoom block goldens at 1920×1080 D 2 (`S'` 4) and 1600×900 D 1 (`S'` 3, row 850 is the bar colour, and the scene in an unscissored composite), bar bytes equal to the unzoomed frame's (sRGB and non-sRGB, look off and on, two overflowing layouts, an opaque and a translucent clear colour), the post lights kept out of the overflow row of the post target (`zoomed_lights_stay_inside_the_unzoomed_aperture`), the vignette ramp under zoom, the UI unchanged under zoom, the scene-size cache (two new sizes in a row against `composite_source_texel`, first visits equal to a fresh renderer's frames, revisits allocate nothing, least-recently-used replacement, base-size eviction, a surface resize that keeps the scene size, first-visit timing printed; on Vulkan also the live textures by label: one set per slot, one set and one post target after the base change and after the resize), the public `CompositePass` freeing a resized caller-owned scene target (`public_composite_pass_frees_replaced_scene_targets`, Vulkan), sub-pixel goldens at 1920×1080 (D 1 unzoomed and zoomed, D 2 zoomed) at several fractions, and the `IntegerCrop` zoom clamp at a level corner (`integer_crop_zoom_never_shows_the_outside_of_the_level`: D 1, odd internal sizes, one with a crop view that cuts no axis, the texel-aligned and two sub-pixel camera phases, no pixel of the outside); `tests/camera_rig.rs`: `zoom_reaches_camera_zoom` (was the zoom mask test), `zoom_needs_a_camera_zoom_component`, `camera_zoom_ratio_milli_never_loses_a_step`, `extract_removes_zoom` (no component, 0 steps, no camera, two cameras, rig removed), `view_info_zoomed_letterbox_and_integer_crop` (`IntegerCrop`: odd and even sizes, D 1 to 4, steps 1 to 3 and the last step at ratio 8, every 1/256 px camera phase, against the renderer's own placement, also surfaces where the crop view cuts no axis yet the zoomed view needs the parity step), `integer_crop_zoom_bounds_frame_the_map_edges` (the adapter's zoomed clamp at a map corner, also with a crop view that cuts no axis); unit tests for the layout override, `visible_rect` and the overflow band, the vignette width and the scissor intersection; `engine_camera`: `view_info_crop` and a zoom scenario recorded with `RecordedRig` (`traces/zoom_steps.trace`, 5,150 bytes, non-zero zoom rows), replayed from its JSON lines natively and on `wasm32-wasip1`.
- **Test data (`engine_camera`):** `replay/recorded_grid_session_01.{jsonl,trace}` refreshed again from the downstream game's next recording, whose scripted rumble now uses a fixed seed (test data only), byte-identical copies: 321,753 + 23,209 = 344,962 bytes. The stream is now pinned by its length and FNV-1a 64 hash (`recorded_stream_is_the_pinned_recording` in `tests/determinism.rs`), so every refresh from a new recording (decision 13) updates that pin as well; the trace stays tied to the stream by `replay_fixtures_match_traces`.
- **Docs:** ADR-0009 §7 (the `IntegerCrop` view size: containment at the texel-aligned phase and within half a physical px at sub-pixel phases), §10 (the render path), §14 and Deferred; the adapter and renderer module docs; `ARCHITECTURE.md`.

### Added (`@claude` — `T-137` P1b-3 story-beat camera cues, engine half)
- **`engine_script` built-in action `patina.camera_shake(to: Entity, preset: Text)`** (`CAMERA_SHAKE_ACTION`), registered by `BehaviorRegistry::with_patina_defaults` next to `patina.show_dialogue`: `InstanceOnly`, Studio label "Shake the camera", help, and an F1 manual entry with a runnable example that uses the generic preset `"tremor"`. Preset names are game data from the game's camera profile: the engine ships no named presets and registers no validator for the action.
- **Camera cues in the runtime:**
  - `patina.camera_shake` is staged apart from domain commands and committed to the new `TickOutcome::camera` as `ScriptCameraCue { delivery_id, tick, from, to, kind: ScriptCameraKind::Shake { preset } }`, with a delivery ID from the same counter as dialogue cues and commands. Camera cues count toward the per-invocation effect cap (`ExecutionLimits::max_effects_per_invocation`).
  - New host-set `CueRateLimit { per_window, window_ticks, same_source_cooldown_ticks }` through `ScriptRuntime::with_cue_rate_limit`; the default is 3 cues per recipient in any 60 ticks with no same-source cooldown. It is enforced at the serial commit in canonical order, so every worker count gives the same result. A cue over a limit is dropped and reported in `TickOutcome::camera_dropped` (`DroppedCameraCue`, `CameraCueDropReason`): it takes no delivery ID, is not a diagnostic and rolls nothing back. `ExecutionLimits` is unchanged.
  - The limiter state is saved in `RuntimeCheckpoint::cue_limiter` (`CueLimiterState`, `#[serde(default)]`, so older checkpoints still load).
  - `ClientCueInbox::receive_id(to, delivery_id)` deduplicates any cue kind by delivery ID.
- **Studio:** an action card for a `do` of a registered action shows the action's label and arguments (`Shake the camera · to: player, preset: "tremor"`; `engine_script::action_card_caption`); procedure `call` cards and unknown actions keep `Action · target(args)`. `ScriptCardKind::ActionCall` gains `is_do` (`#[serde(default)]`), recorded when the cards are built, so a stale card (the draft does not parse) keeps its caption. The card stays display-only (its one control is "Edit in Text").
- **Schema hash:** the new built-in changes `BehaviorRegistry::schema_hash`, so every compiled `artifact_hash` changes, and a strict `ScriptRuntime::restore` rejects checkpoints saved before it (`migrate_checkpoint` loads them). No hash is pinned in the engine's own tests or test data.
- Tests (`engine_script/tests/guide_conformance.rs`): camera cues identical with no pool and 1, 2 and 4 workers, through checkpoint and restore (and an older checkpoint without the limiter), deduplicated on redelivery; the 4th cue in 60 ticks for one recipient dropped and counted while another recipient's is delivered; with a cooldown, a second cue from the same instance to the same recipient dropped and counted while one from another instance is not, and dropped cues not counted toward the window; the limiter empty once its window and cooldown have passed; no cue, delivery ID or limiter charge from an invocation the timer cap rolls back; the effect cap; presentation only (state identical without the cue); card captions. `engine_editor/tests/script_help.rs`: the card label (also on a stale card), Edit in Text and the manual example in the Studio UI.
- **Docs:** a new `patina.camera_shake` row in `SCRIPTING_DESIGN.md`; ADR-0009's Deferred list keeps only P1b-2's game-side zoom holds.
- **Test data (`engine_camera`):** `replay/recorded_grid_session_01.{jsonl,trace}` refreshed from the downstream game's latest recording (it adds a scripted hit beat), byte-identical copies: 321,755 + 23,204 = 344,959 bytes. The recorded-stream cap in `camera_fixtures_are_small_generic` rises from 330 KiB to 352 KiB (360,448 bytes); the 640 KiB total is unchanged.

### Added (`@claude` — `T-137` P1a camera feel v1)
- **ADR-0009 (camera rig):** crate split, stage order, timing, follow, lookahead, shake, bounds, quantization and rest snap, shots and cuts, integer zoom steps, interpolation, determinism, accessibility, Off byte-identity, performance budget.
- **New crate `engine_camera`** (depends on `glam`, `serde` and `libm` only; `#![forbid(unsafe_code)]`; tested on `wasm32-wasip1`):
  - `CameraRig` (`new`, `command`, `step`, `sample`, `pose`, `previous_pose`, `snapshot`, `stats`, `enable_trace`, `set_config`, `view`, `active_shot`, `has_focus`), `RigStats`, `RigSnapshot`;
  - configuration: `CameraRigConfig` (`hard_lock`, `interpolated_lock`, `sanitized`), `FocusMode`, `FollowConfig` / `FollowMode` (Lock, exact critically damped Spring), `LookaheadConfig` (`disabled`) with `Engage` and `StopPolicy`, `ShakeConfig`, `BoundsConfig` / `BoundsExtents` (Exact, Symmetric), `QuantizeConfig` / `MovingQuantize` (SubPixel, SceneTexel, WholePx), `ZoomConfig` (`disabled`);
  - input: `RigInput`, `RigInputRecord`, `CameraTarget`, `ViewInfo` (`zoomed`, `half_extents`), `CameraMotionPrefs` (`from_reduced_motion`, `FULL`, `REDUCED`), `ShakeLevel`;
  - commands: `StampedCommand` (`at_tick`), `CameraCommand` (`Cut`, `PushShot`, `ReleaseShot`, `Kick`, `Rumble`, `RumbleFloor`, `Zoom`, `ZoomReset`, `SetBounds`, `SetView`, `Configure`), `Shot` / `ShotId` / `ShotFocus` / `ShotMove` / `EaseCurve` / `ShotHold` / `ShotReduced`, `KickPreset` / `KickEvent`, `RumblePreset` / `RumbleEvent`, `ZoomRequest` / `ZoomStop` / `ZoomMode`, `BoundsTransition`;
  - output: `CameraPose` (`focus`, `look_at` in (X, Y, H), `center`, `shake`, `zoom_steps`, `lead`, `shot`; `position`, `prefetch_point`);
  - zoom maths: `allowed_zoom_scales`, `ZoomScales`, `zoom_step_count`, `zoomed_scale`, `resolve_zoom`, `ZoomResolution`;
  - traces and replays: `CameraTrace` (`patina-camera-trace v1` text, `parse`), `TraceRecord`, `ReplayHeader`, `ReplayEvent`, `ReplayLog`, `RecordedRig`, `replay`;
  - `num`: the deterministic helpers (`grid_round`, `packer_snap`, `spring_step`, `spring_decay`, `hash32`, ...) and the capacity constants.
- **`engine_render` camera adapter:** `CameraRigPlugin` (step in `FixedPostUpdate`, apply in `PostUpdate`; no extract or render system), `CameraRigComponent`, `CameraFollow`, `CameraZoom`, `CameraCommandQueue`, `CameraRigView`, `CameraRigDiagnostics`, `camera_view_info`, `camera_view_info_for_mode`, `impl From<&ViewportLayout> for ViewInfo`, `camera_rig_step`, `camera_rig_apply`.
- **`ViewportLayout::zoom_scales` / `ViewportLayout::zoomed`:** integer composite-scale zoom steps with an exact texel upscale (maths only; the zoom render path is planned, T-137 P1b-1).
- **`engine_platform::prefers_reduced_motion`** (browser `prefers-reduced-motion`; `None` on native; never applied automatically), also in `engine::prelude`.
- **Facade:** `engine::camera` and the `camera` feature (default; implied by `render`).
- **`overworld` example:** opt-in `--camera-rig` (or `OVERWORLD_CAMERA_RIG=1`): an interpolated Lock rig with exact map bounds. Without it the example is unchanged.
- **CI (P1a-0 and P1a-1):**
  - a `gpu-tests` job on Mesa software drivers (lavapipe Vulkan and llvmpipe GL, `ENGINE_GPU_TESTS=1`) that runs the `engine_render`, `engine_ui`, `engine_text` and `engine_tilemap` GPU suites, so the readback goldens, the lighting and camera Off pins, the UI/text goldens and the tilemap chunked-batching and palette-cycle readbacks run on every push;
  - a `wasi-camera` job (`wasm32-wasip1` under wasmtime): clippy and the `engine_camera` tests, which compare spring coefficients, scenario traces and replays with the same checked-in fixtures as the native jobs.
- Tests: follow, lookahead, shake, bounds (10 000-walk property test), quantization, shots, zoom, (X, Y, H) pose, determinism (`coefficients_bit_equal_native_wasm`, `traces_match_fixtures`, serde round trip, small generic fixtures, no platform maths), replay and budget suites in `engine_camera`; the zoom layout tests in `engine_render::math`; the adapter suite `tests/camera_rig.rs` (Off data pin, frame-rate independence, zero-step frames, ordering and late movers, the Lock + interpolate target-phase snap at α 0.5 and negative coordinates, the spring jitter bound, cuts, views, preferences, the zoom mask); the GPU pins `camera_rig_absent_is_byte_identical_readback` and `camera_rig_hard_lock_frame_equals_manual_camera` (Vulkan and GL); a facade smoke test. Fixtures are generic numbers only (`crates/engine_camera/tests/fixtures`, about 300 KB), plus `replay/recorded_grid_session_01` (about 300 KB at P1a, about 345 KB after the P1b-3 refresh, capped at 352 KiB): a downstream game's recorded scripted session (per-tick inputs and every command: cuts, bounds, views, configuration switches, shots, kicks and a rumble), replayed natively and on `wasm32-wasip1` against its recorded trace; the fixture size guard covers it (640 KB in all).
- `engine_camera` review fixes (no fixture changes):
  - shot cuts (a `Cut` move, `ShotReduced::Cut` without sweeps, a spring with an invalid ω, a non-finite move, a revealed shot) and a `SetBounds { Cut }` that changes the rect reset the interpolation history, so `sample` never pans across them;
  - `sample` keeps the rest snap of a centre that did not move and clamps a moving one to the current bounds limits (no frame outside the level after a bounds cut or a resize);
  - once a rig has stepped, due queued `SetBounds`, `PushShot` and `ReleaseShot` apply before a later due immediate command, and a re-evaluation shows where a shot move by cut lands (a cut: no sample pans to it); before the first step queued commands wait for it and its real preferences (a reduced-motion `Drop` shot is never shown), and an immediate `SetBounds { Cut }` removes the earlier queued `SetBounds` it replaces;
  - a shot's zoom follows the shown top shot (released on replace, cover and removal, re-applied on reveal);
  - the soft band is limited to half the travel (monotonic on narrow levels); the lookahead snap never exceeds `max_slew`;
  - poses and samples stay finite on grid overflow, the shake quantum is sanitized to [1/256, 64], a deserialized rig sanitizes its configuration, a cut to an unframeable focus is ignored;
  - `RecordedRig` records non-finite values in a canonical finite form, so such sessions round-trip through JSON lines (finite recordings are byte-identical);
  - kick sequence indices stay in `u64` (native == `wasm32` after huge tick jumps); `zoom_step_count` (and `ZoomScales::count` / `size_hint`) is arithmetic.
- `engine_render` adapter review fixes (no fixture changes; Off and the no-rig path unchanged):
  - a queued `Configure` gets the app's fixed step (`step_secs = Time::fixed_delta_secs()`), so a no-op reconfigure at 30, 64 or 120 Hz no longer runs one step at 1/60 s;
  - a rig that has never stepped and has received no `Cut` starts where its camera is (a `Cut` to `Camera2d.position` minus the follow offset, before queued commands; new `CameraRig::has_focus`), instead of showing the origin and panning back; the docs ask for a `Cut` on spawn;
  - rigs and `CameraFollow` targets are ordered by `Entity::id()`, then `to_bits()`, as documented (a respawn in the same slot keeps the primary role);
  - `CameraCommandQueue` keeps commands while no rig exists (the newest 64; older ones dropped and counted in `commands_without_rig`), so commands sent before a deferred rig spawn reach it; still no component is written;
  - the late-move diagnostic skips a frame whose `PostUpdate` hands a due `Cut` to the commanded rig (a teleport with its cut);
  - under `ScalingMode::IntegerCrop` the adapter frames only the visible part of the scene (`camera_view_info_for_mode`: `min(logical, ceil(surface / S) + 1)` per axis), so the bounds clamp no longer keeps the cropped margin inside the level; `Letterbox` and `Expand` are bit-identical;
  - `ViewportLayout::zoomed` returns the identity when the zoomed aperture or origin would overflow `i32` (no debug panic, no wrapped scale);
  - tests: `queued_configure_runs_at_the_fixed_rate` (30 Hz), `rig_without_cut_starts_at_its_camera`, `seed_yields_to_cuts`, `entity_order_ignores_generations` (despawn and respawn), `teleport_with_a_cut_is_not_a_late_move`, `commands_wait_for_a_deferred_rig`, `queue_without_rig_keeps_the_newest_commands`, `integer_crop_view_contains_the_visible_scene`, `integer_crop_bounds_frame_the_map_edges`, `layout_view_uses_the_scaling_mode`, `zoomed_overflow_is_identity`.

### Changed (docs, `T-137` P1a)
- `Stage::Update` docs no longer claim engine camera follow there; `ARCHITECTURE.md` lists `engine_camera`, the adapter, the `camera` feature, the rig's place in the frame and ADR-0009.

No rendering output changes without a rig. `Camera2d`, `ExtractedCamera`, `ExtractedView` and `CompositeUniform` are unchanged. New workspace crate `engine_camera`; `libm` (already locked at 0.2.16) becomes a direct dependency; no new external crate.

### Added (`@claude` — `T-136` lighting v1, milestone L1: plumbing with zero pixel change)
- **ADR-0007 (lighting v1):** light model, proxy shadows, lit `World2d`, light-driven day/night, the CPU-mirror chain of trust and the milestone plan. ADR-0006 (§3, §8) and ADR-0002 (§4) are amended by it; ADR-0008 now links it.
- **`engine_render::lighting`** (also re-exported at the crate root):
  - settings: `LightingSettings` (disabled by default), `AoSettings`, `LightingTier`;
  - components and resources: `DirectionalLight`, `SkyLight`, `LightReference`, `LightHeight` + `LightAnchor`, `LightGlow`, `SpotLight`, `LitSurface` + `LitMode`, `SpriteEmissive` + `EmissiveRect` (optional tint), `LightGroup`;
  - proxies: `LightProxy`, `ProxyPart` (`carve`, `casts`, `exit_group`), `PartShape` (`Box`, `Gable`, `Cylinder`, `Ellipsoid`, `Capsule`, `Silhouette`), `GableAxis`, `ExitGroup`, `ReceiverMask`, `MAX_PROXY_PARTS` (8), `DEFAULT_PROXY_ALPHA_CUTOFF`, `ProxyError` (`LightProxy::validate` checks the part cap, finiteness, intervals and that a receiver mask group holds some but not all parts);
  - extract: `extract_lighting` (registered by `RenderPlugin` between `extract_look` and `extract_sprites`), `ExtractedLighting`, `ExtractedDirectionalLight`, `ExtractedLitPointLight`, `ExtractedSpotLight`, `ExtractedLitSprites` / `ExtractedLitSprite` (filled by `extract_sprites`), `LightingFrameStats`;
  - re-exports of the ADR-0008 helpers `light_direction`, `from_shadow_screen_angle`, `shadow_offset_per_height`, `shadow_ground_point` (not re-implemented);
  - `lighting::cpu`, the float32 CPU mirror of the lighting reference (ADR-0007 §10): exact sRGB tables and encode (`srgb`), part intervals for every shape (`shapes`), carved ground projection, the occlusion map and the ProxyMask mask (`occlusion`), contact ellipses (`contact`), camera-ray reconstruction with receiver masks and card fallback, the own-part exit through exit groups, visibility and tie flags (`receive`), the lighting equation with readability floor, banded AO, lamps, emissive floor and tint, structural passthrough and lamp share (`shade`), and the rig helpers (`rig`). GPU-free, deterministic, wasm-safe.
- Tests: settings defaults, the tier table over quality × GL cap × backend × mode cap, a frozen-copy proof that the nine ADR-0006 gates are unchanged by any lighting setting, extract tests (`lit_gating_keeps_caster_extraction`, rig and reference flag, Lit-only point and spot lights, sparse lit sprites), GPU pins `lighting_disabled_with_proxies_present_is_byte_identical` and `lighting_enabled_is_pixel_inert_until_its_passes_land` (native and GL), an `engine` facade smoke test, and the mirror tests `lighting_cpu_mirror_matches_reference_fixtures`, `lighting_fixtures_are_small_generic_and_provenanced`, `world_space_route_matches_reference_directions` and `lighting_cpu_connectivity_on_reference_rig_set` on generic numeric fixtures with synthetic art (`crates/engine_render/tests/fixtures/lighting_l1`, about 94 KB): the mirror equals the reference bit for bit on every texel, ties included, and the test asserts exactly that (zero tie-band mismatches, zero tie-code differences, tie texels at most 0.1% of each run).

### Changed (`T-136` L1; additive public fields)
- `LookSettings` gains `lighting: LightingSettings`; `ActiveLook` gains `lighting: LightingTier` and `silhouettes: bool` (equal to `shadows` until the proxy mask lands); `LookFrameStats` gains `lighting: LightingFrameStats`. None of the three is `#[non_exhaustive]`: full struct literals or exhaustive patterns outside the engine need the new fields, `..Default::default()` sites compile unchanged. No function signature changed.

No rendering output changes; no dependency changes.

### Added (`@claude` — `T-137` P0 foundations)
- **World-space contract (`engine_core::world_space`, ADR-0008):** lighting space (X, Y, H) with `to_plane` / `from_plane` / `ground_under` / `depth_key`, light directions (`light_direction`, `from_shadow_screen_angle`, `light_azimuth_deg`, `light_elevation_deg`), and ground shadows (`shadow_offset_per_height`, `shadow_ground_point`). Pure, GPU-free maths usable by server code.
- **`engine_core::world_clock`:** deterministic, wall-clock-free `WorldClock` (`i64` day + `f64` seconds-of-day, day length, time scale, pause, calendar), `WorldTime`, server authority through `WorldClockState` + `sync_state` / `sync_to` (slew within `ClockSyncSettings`, snap on first sync, large errors or a stopped clock; `ClockSyncOutcome`), and generic `SeasonPosition`.
- **`engine_core::environment`:** shared read-only `Environment` resource (`ClockSnapshot` + `WeatherState` with `PrecipitationKind`, clear and calm by default; `revision` and `weather_revision` counters), opt-in `EnvironmentPlugin` with `ClockTick::Frame` / `ClockTick::Fixed`, and `advance_environment`.
- **`Time::delta()` and `Time::fixed_delta()`:** exact `Duration` accessors next to the existing `f32` ones.
- **`engine_render`:** `SceneView::view_proj_oblique`, `SceneView::oblique_depth` and `OBLIQUE_HEIGHT_RANGE` for the future (X, Y, H) mesh path (unused until T-137 P8; sprites keep `view_proj`).
- **Facade:** `ClockTick`, `Environment`, `EnvironmentPlugin`, `WorldClock` and `WorldTime` in `engine::prelude`; everything else via `engine::core`.

### Changed (docs)
- `ARCHITECTURE.md` now marks particles (T-137 P4), camera follow/shake/zoom curves (T-137 P1), parallax layers and screen transitions as planned, describes the built post stack and the 3D-LUT grade accurately, moves the `Events<T>` swap to `Last`, and documents the world-space contract, `WorldClock` and `Environment`.
- `ARCHITECTURE.md` crate map matches the workspace: the dependency graph is redrawn from the `Cargo.toml` files, `engine_window` is corrected to `engine_platform`, `engine_scene`, `engine_script` and `engine_editor` are added, and the facade feature list is complete. Claims of things that are not built are removed or marked: streamed audio decoding, an `AssetBundle` type, atlas loading, generational handles, and the `engine_debug` `egui` overlay and gizmo drawing. Input device names now match `ActiveInputDevice`.
- ADR-0008 added; ADR-0002 status notes the ADR-0008 amendment.

No rendering output changes; no existing API changed.

## [0.1.0-multithreaded-jobs] - 2026-11-30

### Added (`@antigravity` — `T-23`, `#155`, `#209`)
- **Bounded Multithreaded Job Runtime (`engine_core::jobs`):**
  - `JobPool` with bounded ring queue (`queue_capacity` back-pressure via `try_spawn` / `spawn`), named OS worker threads (`patina-worker-0..K`), `single_worker_reference()` golden oracle, and `WasmSingleThreadFallback` + `WasmThreadingCapability` (`COOP`/`COEP` `SharedArrayBuffer` requirements documented separately).
  - Hierarchical `JobCancelToken` (`child_token()`, `cancel()`) automatically wired into `App::drop` and `PreviewSession::drop` so world/preview teardown cancels queued & in-flight jobs cleanly.
  - Explicit `MainThreadQueue` drained deterministically at the start of `Stage::PreUpdate` for window/GPU/world activation handoffs.
  - `JobPool::par_map_ordered` + `execute_deterministic_handlers` (`AccessFootprint`, `VersionedState`, `StagedBatch`) implementing speculative parallel evaluation with strict canonical serial commit and conflict replay (`SCRIPTING_DESIGN.md`).
  - `examples/multithreaded_jobs_bench.rs`: Verified `5.16×` speedup (`12.54 ms` on 1 worker -> `2.43 ms` on 16 workers) with bit-identical `0xcbdfb12065a43fe7` output digest across `1`, `2`, `4`, and `16` workers.
- **Engine Core, ECS, Assets & Debug Fixes (`#155`, `#209`, `CM21`):**
  - `ViewportConfig::default()` updated to `640×360` (`art-2p5d-4k` v2).
  - `YSort::sort_key` fixed with non-overlapping biased bitfields so negative `y`, `elevation`, and `-128..=127` `z_bias` sort monotonically.
  - `App::execute_frame_pipeline` adds `Stage::FixedPreUpdate` / `Stage::FixedPostUpdate` (`CM21`) and syncs standalone `GlobalTransform` BEFORE `Stage::PostUpdate` so `HierarchyPlugin` topological multi-depth child/grandchild transforms are preserved.
  - `engine_assets`: Added `Debug` for `AssetServer` and `IndexedImageAsset` (`IndexedImageHandle`, `load_indexed_image`) preserving raw `1 byte/px` PNG-8 `R8` palette indices without RGBA expansion.
  - `engine_debug`: `DebugPlugin` mirrors `engine_render::RenderFrameStats` into `RenderStats`.

## [0.1.0-patina-studio-e1] - 2026-11-30

### Added (`@antigravity` — `T-19`)
- **`crates/engine_editor` (`patina-studio` native desktop editor for Windows, Linux & macOS):**
  - Built on the `engine_scene` E1 SDK (`SceneDocument`, `ComponentRegistry`, `PrefabRegistry`, `UndoStack`, `PreviewSession`, `validate_scene`) and portable `winit` + `wgpu` + `egui` UI.
  - **Offscreen `wgpu` Render-to-Texture Viewport (`ViewportRenderTarget`):** Dual `Rgba8UnormSrgb` (linear-to-sRGB scene render view) + `Rgba8Unorm` (gamma `egui` composite view) eliminating double-gamma washout, supporting both **Top down** (`Orthogonal`) and **2:1 Diamond isometric** (`Isometric2to1`) projections, integer zoom steps, middle/space pan, `640×360` camera reference frame, and keyboard cell cursor (`Arrow` keys + `Enter`).
  - **Authoring Workflow & Data-Loss Protection:** Tile Palette (`1`–`8`), Brush (`B`), Eraser (`E`), bounded Flood Fill (`G`), Prefab Browser drag-and-drop & `Shift+Click` placement, grid-snapped `Move` (`W`), dynamic `FieldSpec` Inspector with override indicators & per-field `Reset`, searchable `Ctrl+P` Command Palette, `F1` Controls reference, `1024×640` compact responsive layout (`Simple` & `Advanced` modes + `F11` Focus View), and `Save / Discard / Cancel` dirty-document guard preserving scene, selection, camera, and undo history on cancel or save failure.
  - **Isolated Play-In-Editor (`F5` / `Esc`):** Forks `PreviewSession` in `<100 µs`, runs live `WASD` player movement + NPC patrol + proximity dialogue, blocks authoring mutations while playing, and restores the untouched authoring scene, camera, and selection on `Stop`.

## [0.1.0-e1-sdk] - 2026-11-30

### Added (`@antigravity` — `T-15`)
- **ADR-0005 (`docs/adr/0005-reflection-scene-document-and-editor-sdk.md`):** Chose lightweight stable-slug `ComponentRegistry` + `FieldSpec` + `serde_json` schema over `bevy_reflect` for fast builds and lean `.wasm`.
- **`crates/engine_scene` (`engine::scene_sdk`):**
  - `ComponentRegistry`, `ComponentDescriptor`, `FieldSpec` (`tooltip`, `category`, `default_value`, `step`, `hidden`), and `FieldKind` (`Float`, `Int`, `Bool`, `Vec2`, `IVec2`, `Color`, `String`, `Text`, `Enum`, `Asset`) with pre-mutation constraint validation and built-in `engine.name`, `engine.transform`, and `engine.visibility` descriptors.
  - Versioned `SceneDocument` (`*.scene.json`, `schema_version = 1`) with sparse `16×16` chunked `TileLayerDoc`s, `PrefabDocument` (`*.prefab.json`) + `PrefabRegistry` inheritance/override resolution, and desktop `.autosave.json` crash-recovery helpers.
  - Reversible `EditorCommand`s (`PaintTileCommand`, `PlaceEntityCommand`, `SetPropertyCommand`, `DeleteEntityCommand`) and `UndoStack` with continuous drag/stroke coalescing (`merge_with`) and dirty-state tracking.
  - Isolated Play-In-Editor `PreviewSession` snapshot fork (`fork_duration_us` telemetry) and extensible `SceneValidator` (`Problems` panel diagnostics).
- **Example:** `crates/engine/examples/editor_e1_workflow.rs` exercising the full E1 paint -> prefab place -> property edit -> invalid edit rejection -> undo/redo -> save/reopen -> Play/Stop workflow.

## [0.1.0-m0] - 2026-11-30

### Added (`@antigravity`)
- **Workspace & Tooling:** Rust 2024 edition Cargo workspace (`members = ["crates/*", "tools/xtask"]`), `.cargo/config.toml` redirecting `target-dir` outside OneDrive, strict permissive-only `deny.toml` (`MIT`, `Apache-2.0`, `BSD`, `Zlib`, `ISC`, `Unicode`), GitHub Actions CI (`fmt`, `clippy`, native + `wasm32` checks, `cargo-deny`, Brotli `.wasm` size report), and `tools/xtask` (`web-build`, `web-serve`, `size-report`).
- **Architecture & ADRs:** `ARCHITECTURE.md` and ADRs `0001`–`0004` covering `hecs` + `SceneStack`, pixel-perfect `Rgba8Unorm` rendering + Phase 2 3D path, zero-conversion asset contract + permissive audio (`cpal`/`lewton`/`hound`), and retained pixel-art UI.
- **`engine_core`:** Deterministic `App` & `Plugin` schedule (`Startup`, `PreUpdate`, `FixedUpdate`, `Update`, `PostUpdate`, immutable `Extract`, `Render`, `Last`), `Time` with fixed accumulator & interpolation `fixed_alpha()`, `Resources`, double-buffered `Events<T>` + `EventReader<T>`, `SequencedEvent<T>` + `SeqDeduper` (`seq` & domain ID deduplication), `SceneStack`, 3D-ready `Transform` / `PreviousTransform` / `GlobalTransform`, `ViewportConfig` (`Letterbox`, `Expand`, `IntegerCrop`), logging, and `LocalStorage` (JSON file on desktop, `localStorage` on web).
- **`engine_ecs`:** `hecs` re-exports, `NetEntityId(u64)` + O(1) bidirectional `NetEntityMap`, `Name`, and `HierarchyPlugin` parent-child transform/visibility propagation.
- **`engine_platform`:** Cross-platform `winit` windowing (`Windowed`, `BorderlessFullscreen`, Steam Deck `1280×800` preset), `<canvas>` auto-attach & resize on `wasm32`, `visibilitychange` tab-hidden auto-pause, `WindowResource` (`Arc<WinitWindow>` for 100% safe `wgpu` surface creation), and synchronous DOM `UserGestureUnlock` callback hook for mobile WebAudio unlock.
- **`engine_assets`:** Generational ref-counted `Handle<T>` (`ImageHandle`, `PaletteHandle`, `AtlasHandle`, `AnimationSetHandle`, `TilemapHandle`, `FontHandle`, `AudioHandle`), PNG `RGBA8` decoder, sidecar `.meta.json` audio loop metadata loader, `AssetManifest` cache-busting & bundle map, `wasm32` `fetch` loader, and desktop file-timestamp hot-reload.
- **`engine_input`:** `ActionMap` with JSON runtime rebinding, `InputState`, `ActiveInputDevice` (`KeyboardMouse`, `Gamepad`, `Touch`), `gilrs` + Web Gamepad API polling, and mobile `VirtualTouchControls`.
- **`engine_net`, `engine_debug`, `engine_steam`, `engine`:** Unified binary `WsClient` with exponential backoff & back-pressure + loopback test, optional `DebugPlugin` (`FrameDiagnostics`, `RenderStats`, `DebugGizmos`), desktop-only `SteamPlugin`, thin feature-gated `engine` facade, and M0 `examples/clear_window.rs` running on native and `wasm32`.
