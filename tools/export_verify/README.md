# Export proofs for starter-art scenes

Scenes painted with Studio's starter palette and built from the starter prefabs export as real
games. These checks build each proof scene through MCP (the same commands Studio and agents
use), export it, and check the running game.

```sh
cargo build -p engine_mcp --bin patina-mcp
cargo run -p xtask -- web-build --example authored_scene
export PATINA_WEB_PLAYER=$PWD/target/web-dist/authored_scene
W=$(python3 tools/export_verify/build_scenes.py target/debug/patina-mcp target/export-verify starter web)
node tools/export_verify/starter.mjs "$W" webgl2
PATINA_HEADED_GPU=1 xvfb-run -a node tools/export_verify/starter.mjs "$W" webgpu
```

## Walk a diamond map

Build the web player and MCP binary as above, then build the Linux player. Use the pinned Playwright and Chromium environment from the [browser workflow](../../.github/workflows/browser-2d.yml). The native input helper starts a private Xvfb display.

```sh
cargo build --locked -p engine --example authored_scene --features scene,aseprite-native,sprite-import,input,tilemap,animator,script,text,materials,accessibility
export PATINA_NATIVE_PLAYER=$PWD/target/debug/examples/authored_scene
work=$(mktemp -d "$PWD/target/diamond-XXXXXXXX")
export PATINA_BROWSER_ARTIFACTS="$work/proof"
mcp=target/debug/patina-mcp
python3 -B tools/export_verify/verify_isometric_guide.py "$mcp"
linux=$(python3 -B tools/export_verify/build_scenes.py "$mcp" "$work/linux" crossing linux)
web=$(python3 -B tools/export_verify/build_scenes.py "$mcp" "$work/web" crossing web)
tiles=$(python3 -B tools/export_verify/build_scenes.py "$mcp" "$work/tiles" tilefilter web --diamond)
python3 -B tools/export_verify/diamond_hitboxes.py "$mcp" "$work/flags" --native
node tools/export_verify/crossing.mjs "$linux/firefly-crossing" vulkan
for check in "crossing $web" "diamond_tiles $tiles" "diamond_hitboxes $work/flags"
do
  script="tools/export_verify/${check%% *}.mjs"
  PATINA_HEADED_GPU=1 xvfb-run -a node "$script" "${check#* }" webgpu
  node "$script" "${check#* }" webgl2
done
```

The guide check creates, edits, validates and reopens Brook through MCP. The Firefly Crossing walk checks the presented frames before and after each depth crossing, the lamp and fireflies, and the stop at the rocks. At the stop, the walk compares 83 opaque shoe pixels at spawn to the atlas and 103 exposed path pixels to the same ground after Pip has left it. It checks the full 31-pixel width across the last five rows of the sprite and one row below. The tile check samples projected pixels from both a painted layer and a rotated Aseprite map. The two flag scenes exercise imported collision bounds as both player and obstacle, including movement held at startup. The [timing check](../../docs/frame-budgets.md#firefly-crossing) uses separate profiling builds.

## Compare WebGPU walks

Save each passing WebGPU walk with its original PNGs and `crossing-webgpu-report.json`. Use the same Playwright installation as the walk. The last argument must name a new directory.

```sh
node --test tools/export_verify/crossing.test.mjs
node tools/export_verify/review.mjs docs/visual-review/reference "$work/proof" "$work/review"
```

Open `contacts.png` for the seven pairs, `depth.png` for enlarged current frames and `comparison.json` for the original file hashes and counts. The [review guide](../../docs/firefly-review.md) explains the alignment. The script leaves the input directories unchanged.

## Pre-v4 export goldens

The Preview 2 maps are pinned as they export and play before the scene format bump. After the bump, the same version-3 fixtures must export and play identically, except for `scene.schema_version`. Run this on Linux x86_64 with the player built as in [Walk a diamond map](#walk-a-diamond-map). The work directory must be new or empty.

```sh
PATINA_NATIVE_PLAYER=$PWD/target/debug/examples/authored_scene \
  python3 -B tools/export_verify/pre_v4_goldens.py target/debug/patina-mcp target/pre-v4-goldens
python3 -B -m unittest tools/export_verify/test_pre_v4_goldens.py
```

[SOURCE.md](../../testdata/export_goldens/pre_v4/SOURCE.md) records how the goldens were made. It also records their scope and when they may be re-pinned.

## More scenes

- `painted` / `painted.mjs`: the painted meadow tile matches the starter atlas pixel for pixel,
  and tall grass is blended on the half-tile grid.
- `tileset` / `tileset.mjs`: Decor drawn from its own tileset image (`tiles/props.png`, set with
  `layer.tileset.set`) over the starter meadow. The export carries the image, its tiles are
  that image's cells pixel for pixel, and Decor draws above Ground, as in Studio.
- `starter` / `starter.mjs`: the player is drawn from the starter art at its spawn, walks with
  the arrow keys, stops at the Collision layer's wall, and the camera follows it.
- `lit` / `lit.mjs`: the meadow next to an authored point light is brighter than the meadow
  away from it. Natively, `--smoke-move 1,0` stops the player at the collider-only fence
  (`player=168,96`).
- `spot` / `spot.mjs`: two spot lights over a flat grey ground glow only inside their cones, as
  `engine_render::light_glow` says: nothing behind the torch, and nothing around the lamp's
  pool though its radius reaches. Natively, the ready line counts `spot_lights=2`.
- `material` / `material.mjs`: the export carries `materials/ink.material.json` and its shader;
  the plain signpost matches the starter art texel for texel, and the one bound to the ink
  material is dyed teal by its shader.
- `tilefilter` / `tilefilter.mjs`: testdata's Aseprite tilemap twice, plain and with the ink
  material and a tile surface filter selecting tile 3 on the same entity. Only that tile of the
  dyed copy differs from the plain one, by exactly the dye. A second material targets the
  painted Decor layer, offset seven pixels right and five down. Every pixel of its blue tile
  (painted value 2, image cell 1) takes
  the dye. Decor's red tile and the same blue tile on Ground keep their original colours.
  Both tests run in the same scene on WebGPU and WebGL2.
- `wall` / `wall.mjs`: a destructible brick wall on a rock slab exports with the destruction
  player (`web-build --example authored_scene_destruction`, `PATINA_WEB_PLAYER_DESTRUCTION`);
  the wall and slab stand drawn from their own art. Natively (`PATINA_NATIVE_PLAYER_DESTRUCTION`),
  `--smoke-ticks 600 --smoke-hit 1,100,90,explosive,60000` breaks it and prints
  `destruction=0xf3a52dd6e81add87 destruction_tick=600 intact=180 falling=0 rubble=70`.
- `cooked` / `cooked.mjs`: testdata's cooked dollhouse (`structures/dollhouse.structure.json`)
  as a destructible; the export carries the file, and the house stands drawn piece by piece
  from its own art on the slab. Natively,
  `--smoke-ticks 600 --smoke-hit 2,230,192,explosive,60000` prints
  `destruction=0x9acde81a0317bdc3 destruction_tick=600 intact=50 falling=0 rubble=4`.
- `scripthit` / `scripthit.mjs`: the brick wall with a script that hits it
  (`patina.destruction_damage`, 60,000 J explosive at (160, 168)) when the player interacts.
  In the browser the check presses E and sees the wall standing, then holed with bricks thrown
  out and its lower part standing. Natively, `--smoke-ticks 600 --smoke-interact` prints
  `PATINA_DESTRUCTION_DAMAGE landed entity=1 at=160,168 kind=explosive amount=60000 tick=2 broke=402`
  and `destruction=0x9c1fe4eb35ddb243 destruction_tick=600 intact=126 falling=0 rubble=124`.
- `yard` / `yard.mjs`: testdata's crate yard (`testdata/dynamics/yard`), exported unchanged:
  a fixed floor, two crates and a ball that fall onto it, and a bob on a hinge from a fixed pin.
  It exports with the dynamics player (`web-build --example authored_scene_dynamics`,
  `PATINA_WEB_PLAYER_DYNAMICS`). The game prints `PATINA_DYNAMICS steps=N bodies=6 digest=…`
  after each second of 60 Hz solver steps for ten seconds (on the web, to the console); every
  digest must equal `testdata/dynamics/yard/digests.json`, which Studio's Play and MCP's
  `debug_session` reach too. In the browser the check also sees the floor, the fallen crates
  and ball, and the swinging bob drawn. Natively (`PATINA_NATIVE_PLAYER_DYNAMICS`),
  `--smoke-ticks 600` ends with `dynamics=0x5fe996d29dd0f508 dynamics_steps=600 bodies=6`.
- `cues` / `cues.mjs`: a signpost bell whose script commits every built-in effect on interact.
  In the browser the check presses E and sees the bell's tween clip (`engine.tweens`) move it
  64 px up through the shared tween host, and the scene's camera shake `tremor` (a kick in
  `camera_shakes`) draw it 4 px left while it plays and back after, with one
  `PATINA_CAMERA_SHAKE` line. It also sees exactly three reports
  (`PATINA_SCRIPT_NOT_PLAYED`: `script.message_unlocalized`, `script.haptic_not_played`,
  `script.runtime_error`), each once, and no tween failure. Natively,
  `--smoke-ticks 200 --smoke-interact` prints the same lines and
  `PATINA_SCRIPTED entity=2 at=32,32`.
- `menu` / `menu.mjs`: the starter meadow with a game menu (`accessible_menu`) in deep violet.
  In the browser the check presses Esc and sees the menu fill the view, Tabs from the name
  field to Options and presses Enter, sees the `chime` cue reported once as not played, then
  steps back and closes with Esc. Every `PATINA_MENU` line carries the same fixed tick, so no
  tick ran while the menu was open. A second later, Esc reopens it at a later tick. Natively,
  `--smoke-ticks 60 --smoke-menu` opens the menu at tick 10, holds it for 30 frames and closes
  it: both lines say `fixed_tick=10`.
- `meadowbrook` / `meadowbrook.mjs`: the bundled template exported unchanged; the player walks
  to Rowan, the talk hint shows, **E** runs `behaviors/guide.pscript`, and the greeting shows
  in the dialogue banner.

For a native check, export with `linux` and `PATINA_NATIVE_PLAYER` set to the built
`authored_scene` example, then run the exported binary with
`--smoke-ticks 120 --smoke-move 1,0`: it prints the player's position (`player=232,96`, stopped
by the wall) in `PATINA_AUTHORED_SCENE_READY`. For Meadowbrook,
`--smoke-ticks 200 --smoke-move -1,-0.25 --smoke-interact` walks toward Rowan, talks once in
reach and prints `PATINA_DIALOGUE Rowan: Welcome to Meadowbrook! ...`.
