# Check a change by playing the game

Use matching builds of `patina-mcp` and `patina-studio`. Start with a fresh
copy of Meadowbrook. Launch the MCP server with `--stdio --project <directory>`.
Use `--execute` for an isolated Studio playtest and `--write` for the edit
and repair below. Keep the same connection for the whole exercise. A reader
can inspect or preview an edit without write access.

## Find the right call

Start with `tools/list`. With a saved map open, the eight standard tools cover
the session, scene summary, schemas, transactions, validation, game frames,
documentation and tool search. Write access adds `scene_save`. Execute access
adds `playtest_bot_run`. Call `tool_search` with `{"name":"undo"}` to inspect a
specialist or `{"query":"sprite"}` to browse matches. Call a specialist
directly with `tools/call`. Discovery never grants access.

Use `docs_search` for help from the running executable. Copy
`capabilities.experimental.patina.build` from the initialization result to
`expected_build` to detect a change of server. Clients that enumerate every
tool can request `"full"` under `capabilities.experimental.patina.toolSurface`
on initialize and follow `nextCursor`. The `"legacy"` option preserves the
compact older listing. Each list response fits 32 KiB. Use a short request ID.

## Build three games from empty directories

Preview 2 includes the three games in the table. Newer source builds use
the same runner for [Beacon Steps](#jump-between-piers-in-beacon-steps),
[River Watch](#counter-the-sentry-in-river-watch) and
[Firefly Crossing at Dusk](#choose-a-lamp-in-firefly-crossing-at-dusk).

Use Python 3.10 or newer and a matching Studio and MCP build. The recipe
runner is an ordinary client. It previews changes, writes scripts and named
map transactions, saves the result and keeps the generated projects. Run
these commands from a source checkout on Linux with a Vulkan adapter.

```sh
cargo build --locked -p engine_editor --bin patina-studio -p engine_mcp --bin patina-mcp
python3 -B tools/authoring_verify/run.py --list
python3 -B tools/authoring_verify/run.py --mcp target/debug/patina-mcp   --out target/my-games --backend vulkan
target/debug/patina-studio --project "$PWD/target/my-games/inventory"
```

Choose a new output directory on each run. Use `--backend gl` for OpenGL.
Run `--list --system timers` to filter the catalogue or pass `--recipe boss`
to build one game. Use `docs_search` with `{"kind":"skill","query":"crafting"}`
to find the matching SDK recipe over MCP. Each recipe lists its script files,
edits, controls and named journeys. Copy the example before changing it.

| Recipe | What to play | What the checks cover |
| --- | --- | --- |
| [Lantern Workshop](../tools/distribution/recipes/inventory/recipe.json) | Walk right to Mira. Press E twice, wait two seconds, then press E and carry the lantern out on the pier. | The jar fills, survives a reload, refuses a third firefly and empties as the lamp lights. |
| [The Quiet Bell](../tools/distribution/recipes/dialogue/recipe.json) | Ask Orrin about the boat. Call out immediately or listen for four seconds, then follow his directions. | Both endings, a saved decision and a late signal that must leave the first choice intact. |
| [Thorn Crown](../tools/distribution/recipes/boss/recipe.json) | Approach the glowing tree. Press E to start and time each hit to the changing opening. | A clean win, a lost duel and a successful retry, including a save with a timer pending. |

Movement uses WASD or the arrow keys. E or Space interacts with the nearest
scripted actor within 1.85 tiles. Ties go to the lower scene ID. A distant
press leaves the actor alone. Each ending has an assertion on gameplay state,
an image and a check after restart. Open the finished projects to try them
yourself. The automated paths cannot tell you whether the game is fun.

In the Preview 2 download, the hero starts one pixel farther left in Studio
than in these exports. Studio also draws six-pixel shadow strips under starter
art. The newer source uses the exported pivot and shows the same ground below
the feet. See [the verification notes](../STATUS.md#games-after-preview-2).

Inspect `proof/<recipe>` inside the output. Each run records its map and
input digests, named checks, 20 Hz Play steps, image strip and CPU budget.
A fresh MCP process opens the saved project and repeats every route. The
default maximum is 16,667 microseconds per CPU Play step. Set `--limit-us`
to enforce a different limit.

Lantern Workshop checks an [art brief](sprite-import.md#check-a-sprite-against-an-art-brief)
before importing the sample PNG. The runner plays the route with the token
in place, then undoes its placement before exercising the save slot. It
compares the game at tick zero with the contact sheet, including transparency
and the declared pivot. The imported source remains available in the project.
The separate regression test paints a collision tile on the path to Mira,
tracks the first changed step, undoes the named transaction and compares
the repaired images byte for byte.

With web and native players installed, add `--export` to verify both exports,
all file digests and the native game's first encounter. In an extracted
development package, run from `sdk` with `--mcp ../tools/patina-mcp` on
Linux. From source, build the players using the [distribution guide](../tools/distribution/README.md#verify-locally).
The browser checks use real keyboard input in Chromium to verify the first
line and displayed text on WebGPU and WebGL2. Complete ending and slot
checks run inside Studio Play.

## Jump between piers in Beacon Steps

Use a source build after Preview 2 with matching tools and players.
From the repository root, create [Beacon Steps](../tools/distribution/recipes/platformer/recipe.json)
and open the saved project.

```sh
python3 -B tools/authoring_verify/run.py --mcp target/debug/patina-mcp --backend vulkan --out target/piers --recipe platformer
target/debug/patina-studio --project "$PWD/target/piers/platformer"
```

Press Play. Walk right and press E to ask Ada about the river. Hold Right
and tap Up at the end of the dock. Release Up between jumps. Cross the
four rising piers and press E at the beacon to guide the mail boat home.
If you fall, walk left along the lower bank and jump left onto the dock.
W and D work in place of Up and Right.

To add a jump to another orthogonal map, select the first player spawn
in scene ID order and click **Add Platformer** in the Inspector. Paint solid
ground on the Collision layer below the player. The default collider reaches
the soles. A custom player collider must be solid. Keep the lower bank
or another floor beneath gaps so a missed jump has a way back.

Use `docs_search` with `{"kind":"skill","query":"jumping"}` for the
recipe. Read `schema_describe` for `sample.platformer` and preview
`component.set` in a `transaction_apply` batch to tune `gravity`
(900 pixels per second squared) and `jump_speed` (360 pixels per second).
Horizontal speed comes from the spawn. The controller accepts a press
just before landing or just after leaving a ledge. Holding Up through
a landing does not jump again.

The `mail_boat` and `return_from_bank` routes save mid-jump, close Play,
reopen, land on the same pier, light the beacon and restart with it dark.
The runner repeats both paths from a new MCP process. With `--export`,
inspect `proof/platformer/export-<host>.json` for the native player's
height at ticks 1, 22 and 100 with Up held.

## Counter the sentry in River Watch

Use a matching source build after Preview 2. Run the following commands
in a source checkout to build [River Watch](../tools/distribution/recipes/combat/recipe.json)
and open its arena.

```sh
python3 -B tools/authoring_verify/run.py --mcp target/debug/patina-mcp --backend vulkan --out target/river --recipe combat
target/debug/patina-studio --project "$PWD/target/river/combat"
```

Walk right to Rue and press E. The flower patches are one tile diagonally
from Rue. Start at the top right, go to the bottom right and finish at
the top left. Use the arrows or WASD to move around the sentry post.
Reach each patch in three seconds to dodge the sweep. Press E **on those
flowers** in the next four seconds to strike. Each hit starts the next
sweep immediately. Three hits win the bell. Miss a dodge or let the
opening expire and you lose a heart. Press E for the result and again
to continue. Lose both hearts and the next bout starts at full health.

The [sentry script](../tools/distribution/recipes/combat/behaviors/sentry.pscript)
reads the player's position twice. A timer checks the dodge. The next
interaction checks the strike. For example, this expression tests just
the flower patch one tile right and one tile up from the origin.

```text
patina.player_in_area(left: 1, top: -1, right: 1, bottom: -1)
```

Each bound is an `Int` in logical world tiles. The rectangle includes
both edges. The query reads the cell containing the local player's centre
at the current script tick. It ignores the camera and screen projection.
It returns false without a player. Reversing either pair of bounds stops
the handler with `PS0201`. Search `docs_search` for `player_in_area` to see
the signature, or for `dodging` with `kind` set to `skill` to find the game.

The `counterattack` route tries an early strike and a strike from the wrong
tile. The `second_wind` route takes a hit, lets an opening expire and
tries again. Both save before the sweep, reopen, win, wait out the old
timers and restart. Check the four frames in each strip under `proof/combat`.

## Choose a lamp in Firefly Crossing at Dusk

Pip has one jar of fireflies. The schoolchildren need light to cross the
bridge and Bram needs it to bring the harvest home by boat. Who gets the lamp?

Build the [isometric RPG](../tools/distribution/recipes/isometric/recipe.json)
from source with matching Studio and MCP binaries. The runner creates an
empty project and writes the three characters' scripts. The recipe's
`map_builder` names the [map commands](../tools/export_verify/crossing.py).
Preview and apply each batch from `map_transactions()` before the quest
edits in `transactions`.
Preview 2 contains the [original walking map](isometric.md#walk-through-firefly-crossing).

```sh
python3 -B tools/authoring_verify/run.py --mcp target/debug/patina-mcp --backend vulkan --out target/dusk --recipe isometric
target/debug/patina-studio --project "$PWD/target/dusk/isometric"
```

1. Press **Play**. Walk a few steps right and press **E** by Wren to take
   the jar. Press **E** again for directions.
2. Step left to line up with the bridge. Hold **Down** and **Left** together
   to cross the planks. Walk through both gold pools among the flowers,
   one just past the bridge and one farther down the trail.
3. Speak to Lark beside the second pool. If the interaction prompt is
   missing, step up and left toward Lark. Return to the flowers, retrace
   the path with **Up** and **Right**, then walk right to Wren. Press
   **E** for the choice.
4. Press **E** again for the bridge ending. For the ferry ending, walk
   right to the stones, approach Bram, hear his request and return to
   Wren. Entering the area by Bram commits Pip to the ferry. Press **E**
   at Wren to finish. Speak to Wren again to hear who got home.
5. Stop and restart Play to try the other ending.

Search `docs_search` for `quest` with kind `skill`. Read
[Wren's script](../tools/distribution/recipes/isometric/behaviors/wren.pscript)
to change the gathering areas or the choice. The `way_home` and `last_ferry`
routes save after one light, close Play, restore the jar and finish the
crossing. The runner compares every step with uninterrupted play. Across
467 steps it checks 35 points, including both endings and the empty jar
after restart. A new MCP process repeats both routes. Inspect
`target/dusk/proof/isometric/` for the two image strips and reopen digests.

## Reach a checkpoint, close the world and return

Read `session_info`. Use its current revision as a decimal string, in place
of `"0"` below. The scene needs exactly one starter player. Unsaved in-memory
scene edits on the open map are staged outside the project automatically
without writing to project files, while unsaved non-scene drafts (scripts,
prefabs, materials, sprites, sound loops or unapplied animators) and unreviewed
crash-recovery copies return `journey_unsaved`. Run `scene_validate` with just
the `journey` object for a preflight check. Then pass these arguments to
`playtest_bot_run`.

```json
{
  "expected_revision": "0",
  "profile": true,
  "journey": {
    "seed": "0",
    "steps": [
      {"op":"check","name":"start","cell":[2,3]},
      {"op":"advance","ticks":31,"movement":[-1,0]},
      {"op":"check","name":"bridge","cell":[-5,3]},
      {"op":"advance","ticks":9,"movement":[0,-1],"interact":true},
      {"op":"save"},{"op":"close"},{"op":"reopen"},
      {"op":"advance","ticks":1},
      {"op":"check","name":"ending","cell":[-5,1],"script":{"entity":"2","field":"greeted","value":true}},
      {"op":"restart"},
      {"op":"check","name":"again","cell":[2,3],"script":{"entity":"2","field":"greeted","value":false}}
    ],
    "captures": ["start","bridge","ending","again"],
    "crop": [200,100,240,160],
    "entity": "2"
  }
}
```

Movement runs at 20 fixed ticks per second. This runtime accepts seed `"0"`.
The save belongs to this test. Studio loads a checksummed slot into a fresh
world and checks it against uninterrupted play. The slot supports starter
actors, static scenery and script state. Scenes with rigid bodies, joints,
destruction, rigs, tweens, animators, sprite sources, sensor colliders or
camera shakes must omit the save sequence. The refusal identifies the
unsupported state. Player save slots stay untouched.

Look for `complete` and every named checkpoint. Keep `run_id`. The example
requests four crops, the maximum, in a 960 × 160 PNG. Match each
`frames` entry to its checkpoint by step and state digest. The strip can
include a failing checkpoint. Omit the image options for a run without
a renderer. To inspect live unsaved edits, attach to Studio and request
`game_frame` with `{"state":true,"crop":[200,100,240,160],"entity":"2"}`.

## Measure the scene

Call `scene_validate` with
`{"budget":{"run_id":"1","frame_max_us":16667,"systems":{"studio.play.step":16667}}}`
using the returned run ID. Inspect the worst step and p95 in microseconds.
The frame and system currently measure the same CPU work, one Studio Play
step. Rendering, GPU time, captures and save operations are outside that
measurement. Repeat the profile after editing the scene or its inputs.
Replaying fixed inputs compares state independently of the timing.

## Review, break and repair the route

Only try this on the disposable copy. Preview this `transaction_apply` call.

```json
{
  "expected_revision":"0",
  "dry_run":true,
  "label":"Block the west path",
  "edits":[{"op":"tile.paint","layer":"Collision","cell":[1,3],"tile":1}],
  "review":{"diff":true,"require_valid":true}
}
```

Inspect the changed cell. Diffs compare authored values before and after
the batch. A missing field and an explicit null differ. The limits are
1,024 rows and 65,536 encoded bytes. Review refuses an oversized diff.
`require_valid` checks the staged result. Use `no_new_problems` to guard a
scene with existing issues. For a map with navigation data, add
`"routes":[{"from":[-1,0],"to":[1,0]}]` to `review` with your own cells.
A blocked or inconclusive search publishes nothing. Finding a route does
not guarantee that a particular timed input follows it.

1. To reproduce a timing or route regression, use the same edits with
   `dry_run:false`. If another writer changed the revision, read the scene
   again and re-plan. You can test the unsaved revision directly or carry the
   new revision into `scene_save`.
2. Replay with `{"expected_revision":"1","replay":"1","compare":true}`.
   Strict replay without `compare` refuses changed content. Comparison reports
   the failed bridge check and the first divergent step, 3. The original
   and broken runs can end alike after restart. Compare their prefix digests.
   Repeat with `"through_step":"3"` to stop at the divergence.
3. Call `undo` with `{"expected_revision":"1"}` and `scene_save` at the
   returned revision. Replay the original run without `compare`. Check the
   restored ending. Use `bisect` with ordered retained run IDs and `compare:true`
   to find the first changed run. Keep at most eight runs in view.

## Repeat the check from source

On Linux with a Vulkan adapter, run the cross-process and image tests from
the repository root. Repeat with both backend variables set to `gl`. A
headless Mesa GL machine can use `EGL_PLATFORM=surfaceless`.

```sh
cargo build --locked -p engine_editor --bin patina-studio -p engine_mcp --bin patina-mcp
export PATINA_STUDIO_BIN="$(realpath "${CARGO_TARGET_DIR:-target}/debug/patina-studio")"
PATINA_TEST_GPU=1 WGPU_BACKEND=vulkan PATINA_EXPECT_GPU_BACKEND=vulkan \
  cargo test --locked -p engine_mcp --test journey --test observation -- --test-threads=1
```
