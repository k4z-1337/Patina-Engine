# Check a change by playing the game

Use matching builds of `patina-mcp` and `patina-studio`. Start with a fresh
copy of Meadowbrook. Launch the MCP server with `--stdio --project <directory>`.
Use `--execute` for an isolated Studio playtest and `--write` for the edit
and repair below. Keep the same connection for the whole exercise. A reader
can inspect or preview an edit without write access.

## Find the right call

Start with `tools/list`. The ten tools cover the session, scene summary,
schemas, transactions, validation, game frames, playtests, save, documentation
and tool search. Call `tool_search` with `{"name":"undo"}` to inspect a
specialist or `{"query":"sprite"}` to browse matches. Call a specialist
directly with `tools/call`. Discovery never grants access.

Use `docs_search` for help from the running executable. Copy
`capabilities.experimental.patina.build` from the initialization result to
`expected_build` to detect a change of server. Clients that enumerate every
tool can request `"full"` under `capabilities.experimental.patina.toolSurface`
on initialize and follow `nextCursor`. The `"legacy"` option preserves the
compact older listing. Each list response fits 32 KiB. Use a short request ID.

## Reach a checkpoint, close the world and return

Read `session_info`. Use its current revision as a decimal string, in place
of `"0"` below. A saved scene needs exactly one starter player. Run
`scene_validate` with just the `journey` object for a preflight check.
Then pass these arguments to `playtest_bot_run`.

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

1. To reproduce a timing regression, use the same edits with `dry_run:false`.
   If another writer changed the revision, read the scene again and re-plan.
   Carry the new revision into `scene_save`.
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
export PATINA_STUDIO_BIN="${CARGO_TARGET_DIR:-$PWD/target}/debug/patina-studio"
PATINA_TEST_GPU=1 WGPU_BACKEND=vulkan PATINA_EXPECT_GPU_BACKEND=vulkan \
  cargo test --locked -p engine_mcp --test journey --test observation -- --test-threads=1
```
