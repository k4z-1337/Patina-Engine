# Authoring 2D materials

Open **File → 2D materials** in Studio. Select a project asset or enter a project-relative filename ending in `.material.json`. **Open / create** opens a draft. The parent folder must exist. The asset list searches the project root and the nested `Materials/` and `Assets/` directories.

Set the definition’s `shader` field to the path of its WGSL file relative to the project root. The WGSL source is visible below the definition. **Validate** checks the declared bindings, hook signatures, shader syntax and WebGL2 translation. Existing referenced textures must also resolve inside the project. **Apply** records one undoable material change. **Save material** applies pending text and writes the validated definition. If another editor saves first, the external-change check preserves that file.

Select a scene entity, then choose **Assign to selected entity**, **Assign + default overrides** (populating all declared uniforms in one atomic undoable transaction), or — for `"stage": "surface"` materials — **Assign + tile surface filter**. Use **Surface template** or **Post template** to seed new drafts, and edit **Uniform overrides** in the Inspector to customize named scalar, vec2 or vec4 values for that instance. An omitted value uses the material’s default. Scene assignments and material asset changes have separate undo histories.

## Stdio authoring

`material_list` returns available paths. `material_read` takes a `path` and returns the current definition, JSON schema, referenced WGSL, revision and undo counts. A new filename starts at revision `"0"`. Launch the host with `--write` to commit edits. Read-only sessions can validate a complete replacement with `material_edit`.

```json
{
  "path": "Materials/river.material.json",
  "expected_revision": "0",
  "dry_run": true,
  "edit": {
    "op": "material.replace",
    "definition": {
      "id": "river",
      "shader": "water.wgsl",
      "stage": "post_fog",
      "vertex_hook": true,
      "uniforms": [
        {"name": "shift", "default": 2.0},
        {"name": "phase", "default": 0.0}
      ]
    }
  }
}
```

The example uses the supplied [water shader](../testdata/materials/water.wgsl). Set `dry_run` to `false` to commit. Use `material_undo`, `material_redo` and `material_persist` with the path and current expected revision. A persisted undo of a newly created material removes that file. Redo restores its contents. `history_list` reports the actor and material revision of each committed edit.

`unsaved_drafts` (read tier) lists every material the session has edited and not persisted, with its path, revision and definition text. Studio's Material Editor keeps its drafts in the same store (`engine_scene::drafts::MaterialDrafts`, held by `StudioState::material_drafts`). Studio's unsaved-changes prompt reads, saves and discards them through `StudioState::unsaved_drafts`, `save_unsaved_drafts` and `discard_unsaved_drafts`, so each draft reads the same in both. A standalone MCP session lists its own drafts. An agent attached to Studio shares Studio's drafts. Both Studio and attached agents refuse material Undo and Redo while the editor holds unapplied text, even if it is still incomplete. Finish the definition and choose **Apply** before moving through its history. **Validate** leaves the text unapplied.

For scene bindings, use the ordinary `transaction_apply` tool with `component.set` edits on `engine.material2d.material` and `engine.material2d.overrides`. The host validates the completed binding against the project asset before committing either field. Scene undo restores the previous overrides. The material sample definitions and hook sources are in the [test materials directory](../testdata/materials/).

## Sprite and tile surfaces

Choose `"stage": "surface"` to shade a sprite frame before World2d lights and draws it. The source art, pivots, physics and authored shadow geometry stay available to other systems. The fragment hook receives frame-local pixel coordinates, normalized UV and the source RGBA. For indexed artwork, the source RGBA comes from the sprite's selected palette row. `source_pixel(pixel)` clamps to the current frame. Enable `vertex_hook` to transform the sampled UV with `material_vertex(uv)`. The `replace`, `alpha` and `add` modes combine the hook result with the source texel before the sprite's normal tint and compositing.

Studio's map viewport draws surface materials on sprites and on Aseprite tilemaps as the game does, in edit and in Play. On a tilemap with a tile selection (below) it shades only the selected tiles. It compiles the saved material with the game's surface shader (`engine_render::material::SurfaceShader`) and paints each drawn frame through it. Saved edits to the material, its shader or its textures show within about half a second; unsaved Material Editor drafts are not drawn. A material that cannot be loaded or compiled is drawn as plain art, with a warning in the log. Post-stage materials are not drawn in the viewport.

Assign the material to a sprite or tilemap through **Assign to selected entity**. For a subset of a tilemap, add **Surface material tile selection** in the Inspector. Enter the authored layer name and the tile's tileset ID. An empty layer selects all layers and the tile ID `-1` selects all IDs. Apply the same fields with `transaction_apply` on `engine.tile_surface_filter.layer` and `engine.tile_surface_filter.tile_id`. The [Dye House sample](../crates/engine/examples/dye_house/README.md) binds both kinds of entity to one shader.
