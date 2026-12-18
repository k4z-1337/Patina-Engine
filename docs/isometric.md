# Make a playable diamond map

Choose **Map → Game · Diamond isometric** in Studio, save the scene and press **Play**. To switch back, stop Play and choose **Game · Top down**. Patina uses the scene’s game projection in Play and in web and desktop exports.

**I** in Edit mode changes only this tab’s view. A fresh tab follows the game projection until you change its view. If the map looks different from the game, check **Map → Editor view only**. You can paint a diamond game from above.

## Walk through Firefly Crossing

Copy `templates/FireflyCrossing` from the SDK bundle to a writable folder. In a source checkout, copy `tools/distribution/templates/FireflyCrossing`. Keep `patina.project.json` and `scenes/main.scene.json` together in that layout.

For a copy named `MyCrossing`, run `./patina-studio --project MyCrossing` from the Linux bundle, or `cargo run --locked -p engine_editor --bin patina-studio -- --project MyCrossing` from the source root.

1. Press **Play**. Hold **Right** to walk Pip behind Wren and in front of Bram until the stones stop you.
2. From the start, steer down and left to the planks. Cross the creek and follow the trail on the far bank.
3. Stop Play. Use **C** to toggle the collision overlay. The creek blocks the player except at the bridge. To widen the bridge, paint **Timber Floor** (tile 7) on **Ground** at `[2,2]`, `[2,3]` and `[2,4]`. Erase the walls at `[2,3]` and `[2,4]` on **Collision**. Play again to try the new crossing.

For a quest with dialogue and two endings, build
[Firefly Crossing at Dusk](authoring-checks.md#choose-a-lamp-in-firefly-crossing-at-dusk)
from newer source. It starts with the same map commands, moves Bram and
three oaks, then adds Lark and two pools of light. Keep the original
template for the walk past Wren and Bram above.

### Give a tall prop a solid base

Place a sprite with its pivot near the feet. Set the solid rectangle around the base in source pixels. Leave the canopy outside the rectangle so that the player can walk behind it. A frame override follows the active animation frame. Check the collision overlay and try both sides in Play. Moving Right in the diamond view increases logical X and decreases logical Y.

Diamond games wait for imported collision geometry before accepting movement. If a sprite cannot load, check the source path in the log, repair the asset and export again.

## Create a map with MCP

Run this batch from the bundle root in a POSIX shell. Use a new folder. From source, substitute `target/debug/patina-mcp` after `cargo build --locked -p engine_mcp --bin patina-mcp`.

```sh
mkdir Brook &&
./tools/patina-mcp --batch --write --project Brook <<'JSON'
[
  {"name":"project_create","arguments":{"expected_revision":"0","dry_run":false,
    "project":{"name":"Brook","tile_size":32}}},
  {"name":"project_history","arguments":{"expected_revision":"1","operation":"persist"}},
  {"name":"scene_properties","arguments":{}},
  {"name":"transaction_apply","arguments":{"expected_revision":"0","label":"Start by the water",
    "dry_run":false,"edits":[
      {"op":"scene.property.set","field":"game_projection","value":"isometric_2_to_1"},
      {"op":"tile.fill","layer":"Ground","cell":[0,0],"tile":1},
      {"op":"tile.paint","layer":"Ground","cell":[1,-1],"tile":5},
      {"op":"tile.paint","layer":"Collision","cell":[1,-1],"tile":1},
      {"op":"entity.spawn","position":[0,0],"name":"Pip","prefab":"player.spawn"}
    ]}},
  {"name":"scene_validate","arguments":{}},
  {"name":"viewport","arguments":{"pick":[-16,0]}},
  {"name":"scene_save","arguments":{"expected_revision":"1"}}
]
JSON
```

Open `Brook` in Studio. The fill makes a 32 × 32 patch of grass. Water appears one diamond to Pip’s right. On this **Collision** grid, 1 blocks movement and 0 clears a wall. Add walls around the playable area to keep Pip on the grass.

Over MCP stdio, send each object as the `params` of a `tools/call` request. `project_history` persists the new project and opens its scene at revision `"0"`. For an existing scene, start at `scene_properties` and use its `revision` and `fields`. `docs_search` with `{"query":"game_projection"}` finds the field.

Preview `transaction_apply` with `dry_run:true`, then repeat with `dry_run:false` and the same revision. The five edits form one undo step in `history_list`. In the same session, `undo` takes `{"expected_revision":"1"}` and `redo` then takes `{"expected_revision":"2"}`. After either operation use the returned revision for `scene_save`. On a conflict, read `session_info` and preview again.

## Place and pick on the grid

Paint in cell coordinates. Place entities in logical pixels. A 32 × 32 cell draws as a 32 × 16 diamond. Each step along positive X goes 16 pixels right and 8 down. Positive Y goes 16 left and 8 down. **Right** increases X and decreases Y. Collision stays on the square grid.

With multiple imported actors, Play starts on the first controllable one in scene ID order. The exported game also supports switching actors with **Tab**. Studio reserves **Tab** for keyboard focus.

A starter character at `[0,0]` stands with its feet at `[16,16]`. Imported sprites use their pivot. Sprites stay upright and overlap according to projected depth. The camera follows the player within the projected map bounds. Leave enough painted ground beyond the walkable edge to cover the corners. Firefly Crossing adds 11 cells per side for a 320 × 180 game view.

The `viewport` call above takes projected world pixels. Its response includes these fields.

```json
{
  "projection":"isometric_2_to_1",
  "game_projection":"isometric_2_to_1",
  "tile_size":32,
  "pick":{
    "view":[-16,0],
    "logical":[-16,16],
    "cell":[-1,0],
    "layers":[
      {"layer":"Ground","cell":[-1,0],"tile":1},
      {"layer":"Decor","cell":[-1,0],"tile":0},
      {"layer":"Collision","cell":[-1,0],"tile":0}
    ]
  }
}
```

Use `pick.layers` for painting. Imported layers can have their own offsets and cell sizes. `pick.entity` gives a visible entity ID or `null`. A tall sprite can cover several cells. To inspect Pip in this new scene, call `entity_get` with `{"entity":"1"}`.

For a shared Studio view, compute the pick point as `display.center_world + offset / display.scale`. Measure the pointer offset from the centre of the viewport in pixels. Standalone sessions return `display:null`. Send `pick` alone.

To preview the same map from above, use the scene and view revisions from `viewport`. This dry run returns `projection` as `orthogonal` while `game_projection` stays `isometric_2_to_1`. Set `dry_run` to `false` to change the tab’s view. Its undo history is separate from the scene’s.

```json
{"name":"viewport","arguments":{"expected_revision":"1","expected_view_revision":"0",
  "dry_run":true,"ops":[{"op":"viewport.set_projection","projection":"orthogonal"}]}}
```

## Save and export

New scenes use schema 3. Missing `properties.game_projection` means `orthogonal`. Remove the field with `{"op":"scene.property.remove","field":"game_projection"}` in a transaction to restore the default.

Older maps default to top down and keep their schema on ordinary saves. Before adding the field to a version 1 or 2 map, review [Project upgrades](project-upgrades.md). Call `project_upgrade` with `{"operation":"dry_run"}`, check the report and apply with `{"operation":"apply","plan_id":"…"}` using the returned `plan.plan_id`. Applying backs up the originals. If Save reports `upgrade_required`, the edit is still in memory. Undo it, save other work, upgrade and repeat the edit.

Check **Problems** or `scene_validate` before **File → Export game…**. To check a web export without writing files, call `scene_export` with `{"expected_revision":"1","target":"web","dry_run":true}` using the current revision. Use the [matching web or desktop player](sprite-import.md).

- Use at most one player spawn. Place starter actors, props, imported sprites and Aseprite tilemaps on separate entities.
- Use the scene grid size for starter terrain. For another grid size, assign a tileset to the layer. If `scene.isometric_collision` appears, check the **Collision** grid size and chunk bounds.
- Rigs, spline terrain, destructible objects and active sprite masks require top-down play. To keep an ordinary sprite visible, disable the mask, set `draw_sprite` to `true` and set mask interaction to `none`. Replace unsupported objects with sprites or choose **Game · Top down**.
