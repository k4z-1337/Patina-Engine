#!/usr/bin/env python3
"""Build the starter-art export proofs through MCP, the same commands an agent uses.

Usage: build_scenes.py <patina-mcp> <work dir> <painted|tileset|starter|crossing|lit|spot|material|tilefilter|wall|cooked|scripthit|cues|menu|yard|meadowbrook> <web|linux>
Prints the export directory (relative to <work dir>/<scene>) on stdout.

painted: 10 x 6 meadow with a dirt path on row 3, tall grass on Decor (2..4, 1) and a Collision
         wall down column 9 (tools/export_verify/painted.mjs).
tileset: a 26 x 16 Ground from (-2, -2) drawn from its own 64 x 32 tileset tiles/props.png
         (cell 1 red, cell 2 blue): red, with blue at (0, 0). Decor paints starter meadow grass
         (tile 1) at (1, 0), which Studio draws above Ground (tools/export_verify/tileset.mjs).
starter: 26 x 16 meadow from (-2, -2) with a dirt path on row 6, a Collision wall down column 8,
         a player spawn at (64, 96), an oak at (64, 224), a villager and the guide
         (tools/export_verify/starter.mjs).
crossing: Firefly Crossing, a playable 25 x 25 isometric creek walk. Start with a new or empty
          <work dir>/crossing. The project opens in Studio at scenes/main.scene.json.
lit:     the starter meadow with a player spawn at (64, 96), a collider-only fence from x = 192
         (engine.collider2d) and a warm point light at (64, 160) (tools/export_verify/lit.mjs).
spot:    a flat grey (90, 90, 90) Ground from (-6, -4) to (5, 3), drawn from its own 64 x 32
         tileset tiles/flat.png, under two spot lights (SPOTS). Entity 1 only places the camera
         at the origin. The lights are a torch on the ground at (-80, 40) aimed along +X, and a lamp 24 px above
         (80, -60) aimed straight down, whose pool centres on the ground point (80, -36)
         (tools/export_verify/spot.mjs).
material: the starter meadow with a player spawn at (64, 96), a plain signpost at (0, 96) and
         one at (160, 96) bound to testdata's ink material dyed teal
         (tools/export_verify/material.mjs).
tilefilter: a two-layer painted map with a player spawn at (64, 96) and testdata's Aseprite tilemap
         twice: plain at (122, 60), clear of the player, and 64 px right at (186, 60) with the ink material dyed teal
         and a tile surface filter selecting its tile 3. A second filter dyes only the blue cell
         of Decor, leaving the same blue on Ground plain (tools/export_verify/tilefilter.mjs).
         Append --diamond to exercise a rotated Aseprite copy, asymmetric UVs and the
         isometric projection with tools/export_verify/diamond_tiles.mjs.
wall:    the starter meadow and a destructible 4 m brick wall (scene entity 1) standing at (160, 120)
         in its own 128 x 64 brick-and-mortar art, on a 40 m rock slab (entity 2, its top at
         y = 120) that the rubble settles on; it exports with the destruction player
         (tools/export_verify/wall.mjs).
cooked:  testdata's cooked dollhouse (structures/dollhouse.structure.json, 5 m x 4.4 m) as scene
         entity 2, its foot at (160, 200), drawn from its own 160 x 141 art (plaster pillars, timber floors), on
         a 40 m rock slab (entity 3, top at y = 200); entity 1 only places the camera at
         (160, 130). The game carries the structure file (tools/export_verify/cooked.mjs).
scripthit: the brick wall of `wall` (scene entity 1) with its foot at (160, 200) on the slab
         (entity 2, top at y = 200), a player spawn at (144, 216) within reach, and the
         wall's script behaviors/wall.pscript: on interact it says a line and hits itself with
         patina.destruction_damage, 60,000 J explosive at (160, 168). The meadow ends at
         y = 288, so the camera stays on the wall (tools/export_verify/scripthit.mjs).
cues:    a player spawn at (64, 96) beside a signpost bell (scene entity 2) at (32, 96). On interact
         the bell's script commits every built-in effect (CUES_SCRIPT); its tween clip
         "swing" moves it to (32, 32) over 20 script ticks, the scene's camera shake "tremor"
         (a kick) holds the view 4 px right for 160 script ticks, and what the game cannot play
         is reported (tools/export_verify/cues.mjs).
menu:    the starter meadow with a player spawn at (64, 96) and a game menu (the scene property
         accessible_menu, MENU) in deep violet (40, 20, 80): its starting page "main" holds a
         name field and an Options button, which leads to "options", whose caption has the cue
         "chime" (tools/export_verify/menu.mjs).
yard:    testdata's crate yard (testdata/dynamics/yard), exported unchanged: a fixed floor, two
         crates and a ball that fall onto it, and a bob hung by a hinge from a fixed pin. It
         exports with the dynamics player, and its PATINA_DYNAMICS lines must match the digests
         testdata pins (tools/export_verify/yard.mjs).
meadowbrook: the bundled template, exported unchanged (tools/export_verify/meadowbrook.mjs).
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

BRICK = (178, 74, 52)
MORTAR = (214, 204, 180)
ROCK = (92, 88, 84)
PLASTER = (214, 186, 120)
TIMBER = (96, 58, 34)
TILE_RED = (200, 40, 40)
TILE_BLUE = (40, 60, 200)
FLAT = (90, 90, 90)
# The spot scene's lights: (position, engine.spot_light2d). tools/export_verify/spot.mjs mirrors them.
SPOTS = [
    ((-80.0, 40.0), {"color": [1.0, 0.8, 0.5, 1.0], "radius": 120, "intensity": 0.6, "bands": 4,
                     "height": 0, "direction": [1.0, 0.0, 0.0], "inner_deg": 15, "outer_deg": 25}),
    ((80.0, -60.0), {"color": [0.5, 0.8, 1.0, 1.0], "radius": 64, "intensity": 0.6, "bands": 4,
                     "height": 24, "direction": [0.0, 0.0, -1.0], "inner_deg": 20,
                     "outer_deg": 30}),
]


def write_png(path, rows):
    """Write RGB `rows` (lists of (r, g, b)) as an opaque RGBA PNG."""
    raw = b"".join(b"\0" + b"".join(bytes((*px, 255)) for px in row) for row in rows)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 6, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw))
                + chunk(b"IEND", b""))


def house_art():
    """160 x 141: the dollhouse at 32 px per metre, its pivot at the foot centre. Its pieces
    are pillars and floors, so only they are drawn: plaster pillars, and timber floors at
    2.0-2.2 m and 4.2-4.4 m."""
    rows = []
    for y in range(141):
        up = (140 - y) / 32
        timber = 2.0 <= up < 2.2 or up >= 4.2
        rows.append([TIMBER if timber else PLASTER] * 160)
    return rows


def slab(root, edits, y):
    """The 40 m rock slab, its top at `y`, that rubble settles on."""
    write_png(os.path.join(root, "art/slab.png"), [[ROCK] * 1280 for _ in range(16)])
    with open(os.path.join(root, "art/slab.sprite.json"), "w") as f:
        json.dump({"version": 1, "id": "slab", "name": "Slab", "pivot": [640, 16],
                   "sources": [{"id": "slab", "path": "art/slab.png"}], "layout": {"kind": "images"}}, f)
    edits.append({"op": "entity.spawn", "position": [160.0, y + 16.0], "name": "Slab", "components": {
        "engine.destructible": {"preset": "structural", "material": "rock", "structure": "",
                                "recipe": {"shape": "grid", "size_m": [40.0, 0.5, 0.2],
                                           "cells": [40, 1, 1]}},
        "engine.sprite_source": {"source": "art/slab.sprite.json", "sheet": "merged",
                                 "clip": "default"}}})


def wall_art():
    """128 x 64: the wall's 0.4 m x 0.1 m running-bond bricks at 32 px per metre, a pixel of
    mortar on each brick's right and top."""
    rows = []
    for y in range(64):
        course, in_course = (63 - y) // 3.2, (63 - y) % 3.2
        row = []
        for x in range(128):
            offset = 6.4 if int(course) % 2 else 0.0
            in_brick = (x + offset) % 12.8
            row.append(MORTAR if in_brick >= 11.8 or in_course >= 2.2 else BRICK)
        rows.append(row)
    return rows

mcp, work, kind, target = sys.argv[1:5]
diamond = sys.argv[5:] == ["--diamond"]
if sys.argv[5:] and not (kind == "tilefilter" and diamond):
    sys.exit("Only tilefilter accepts --diamond")
root = os.path.join(work, kind)
if kind in ("meadowbrook", "yard"):
    if kind == "meadowbrook":
        template = os.path.join(os.path.dirname(__file__), "../distribution/templates/Meadowbrook")
        scene = "scenes/meadowbrook.scene.json"
    else:
        template = os.path.join(os.path.dirname(__file__), "../../testdata/dynamics/yard")
        scene = "yard.scene.json"
    shutil.copytree(template, root, ignore=shutil.ignore_patterns("digests.json"))
    calls = [{"name": "scene_export", "arguments": {"target": target, "expected_revision": "0"}}]
    run = subprocess.run([mcp, "--batch", "--project", root, "--scene", scene, "--write"],
                         input=json.dumps(calls), text=True, capture_output=True, check=False)
    if run.returncode != 0:
        sys.exit(run.stderr)
    print(os.path.join(root, json.loads(run.stdout)[-1]["directory"]))
    sys.exit(0)
os.makedirs(root, exist_ok=True)
layers = [
    {"name": "Ground", "elevation": 0.0, "chunks": {}},
    {"name": "Decor", "elevation": 0.0, "chunks": {}},
    {"name": "Collision", "elevation": 0.0, "kind": "int_grid", "chunks": {}},
]
if kind == "tilefilter":
    # An imported layer can be offset from the map grid, including in Studio's game view.
    layers[1]["px_offset"] = [7, 5]
    if diamond:
        layers.append({"name": "Pebbles", "elevation": 0.0, "chunks": {},
                       "int_grid_size": 16, "px_offset": [3, -1]})
doc = {"schema_version": 3, "name": kind.title(), "tile_size": 32, "next_entity_id": 1,
       "tile_layers": layers, "entities": {}}
if kind != "crossing":
    with open(os.path.join(root, "scene.scene.json"), "w") as f:
        json.dump(doc, f)

# The `cues` bell commits every built-in script effect on interact: a line, a keyed line, a
# camera shake of the scene's "tremor", haptics, a tween, and two ticks later a runtime error.
CUES_SCRIPT = """object Bell
  state zero: Int = 0
  state n: Int = 0
  signal oops()

  on interact(player)
    say "Bong" to player
    do patina.show_message(key: "bell-rings", to: player)
    do patina.camera_shake(to: player, preset: "tremor")
    do patina.haptic(to: player, pattern: "bell")
    do patina.play_tween(clip: "swing")
    after 2 ticks emit oops()
  end

  on oops()
    set n = 1 / zero
  end
end
"""

# The `menu` scene's game menu: Esc or Start opens it over the paused game.
MENU = {
    "title": "Pause", "start": "main",
    "foreground": [255, 240, 200], "background": [40, 20, 80],
    "pages": {
        "main": {"heading": "Paused", "items": [
            {"role": "text_input", "id": "name", "label": "Name", "value": "Ari"},
            {"role": "button", "id": "options", "label": "Options", "to": "options"}]},
        "options": {"heading": "Options", "items": [
            {"role": "caption", "id": "chime", "speaker": "Bell", "text": "A chime.", "cue": "chime"},
            {"role": "button", "id": "back", "label": "Back to the menu", "to": "main"}]},
    },
}

def paint(layer, x, y, tile):
    return {"op": "tile.paint", "layer": layer, "cell": [x, y], "tile": tile}

def spawn(x, y, name, prefab):
    return {"op": "entity.spawn", "position": [x, y], "name": name, "prefab": prefab}

edits = []
if kind == "crossing":
    from crossing import crossing_edits
    edits = crossing_edits(paint, spawn)
elif kind == "painted":
    edits += [paint("Ground", x, y, 3 if y == 3 else 1) for y in range(6) for x in range(10)]
    edits += [paint("Collision", 9, y, 8) for y in range(6)]
    edits += [paint("Decor", x, 1, 2) for x in range(2, 5)]
elif kind == "tileset":
    os.makedirs(os.path.join(root, "tiles"), exist_ok=True)
    write_png(os.path.join(root, "tiles/props.png"),
              [[TILE_RED] * 32 + [TILE_BLUE] * 32 for _ in range(32)])
    edits += [{"op": "layer.tileset.set", "layer": "Ground", "path": "tiles/props.png"}]
    edits += [paint("Ground", x, y, 2 if (x, y) == (0, 0) else 1)
              for y in range(-2, 14) for x in range(-2, 24)]
    edits += [paint("Decor", 1, 0, 1)]
elif kind == "lit":
    edits += [paint("Ground", x, y, 1) for y in range(-2, 14) for x in range(-2, 24)]
    edits += [spawn(64.0, 96.0, "Hero", "player.spawn"),
              {"op": "entity.spawn", "position": [192.0, 32.0], "name": "Fence", "components": {
                  "engine.collider2d": {"offset": [0, 0], "size": [32, 128], "sensor": False}}},
              {"op": "entity.spawn", "position": [64.0, 160.0], "name": "Lamp", "components": {
                  "engine.point_light2d": {"color": [1.0, 0.7, 0.3, 1.0], "radius": 64,
                                           "intensity": 1.0}}}]
elif kind == "spot":
    os.makedirs(os.path.join(root, "tiles"), exist_ok=True)
    write_png(os.path.join(root, "tiles/flat.png"), [[FLAT] * 64 for _ in range(32)])
    edits += [{"op": "layer.tileset.set", "layer": "Ground", "path": "tiles/flat.png"}]
    edits += [paint("Ground", x, y, 1) for y in range(-4, 4) for x in range(-6, 6)]
    edits += [{"op": "entity.spawn", "position": [0.0, 0.0], "name": "View"}]
    edits += [{"op": "entity.spawn", "position": list(at), "name": f"Spot {i}",
               "components": {"engine.spot_light2d": cone}} for i, (at, cone) in enumerate(SPOTS)]
elif kind == "material":
    testdata = os.path.join(os.path.dirname(__file__), "../../testdata/materials")
    os.makedirs(os.path.join(root, "materials"), exist_ok=True)
    shutil.copy(os.path.join(testdata, "ink.wgsl"), os.path.join(root, "materials/ink.wgsl"))
    with open(os.path.join(testdata, "ink.material.json")) as f:
        ink = json.load(f)
    ink["shader"] = "materials/ink.wgsl"
    with open(os.path.join(root, "materials/ink.material.json"), "w") as f:
        json.dump(ink, f)
    edits += [paint("Ground", x, y, 1) for y in range(-2, 14) for x in range(-2, 24)]
    edits += [spawn(64.0, 96.0, "Hero", "player.spawn"), spawn(0.0, 96.0, "Plain", "prop.signpost"),
              {"op": "entity.spawn", "position": [160.0, 96.0], "name": "Dyed",
               "prefab": "prop.signpost", "components": {"engine.material2d": {
                   "material": "materials/ink.material.json",
                   "overrides": {"color": [0.1, 0.6, 0.7, 1.0]}}}}]
elif kind == "tilefilter":
    testdata = os.path.join(os.path.dirname(__file__), "../../testdata")
    os.makedirs(os.path.join(root, "materials"), exist_ok=True)
    os.makedirs(os.path.join(root, "art"), exist_ok=True)
    shutil.copy(os.path.join(testdata, "materials/ink.wgsl"), os.path.join(root, "materials/ink.wgsl"))
    with open(os.path.join(testdata, "materials/ink.material.json")) as f:
        ink = json.load(f)
    ink["shader"] = "materials/ink.wgsl"
    with open(os.path.join(root, "materials/ink.material.json"), "w") as f:
        json.dump(ink, f)
    shutil.copy(os.path.join(testdata, "aseprite/tilemap.aseprite"), os.path.join(root, "art/tilemap.aseprite"))
    weave = {"source": "art/tilemap.aseprite", "frame": 0, "include_hidden": False}
    if diamond:
        pixels = [[(80 + x * 5, 40 + y * 6, 17 + x) for x in range(32)] +
                  [(20 + y * 3, 50 + x * 5, 200 - y * 4) for x in range(32)] for y in range(32)]
        edits.append({"op": "scene.property.set", "field": "game_projection",
                      "value": "isometric_2_to_1"})
    else:
        pixels = [[TILE_RED] * 32 + [TILE_BLUE] * 32 for _ in range(32)]
    write_png(os.path.join(root, "art/tiles.png"), pixels)
    edits += [{"op": "layer.tileset.set", "layer": name, "path": "art/tiles.png"}
              for name in ("Ground", "Decor")]
    edits += [paint("Ground", x, y, 2 if (x, y) == (0, 5) else 1)
              for y in range(-2, 14) for x in range(-2, 24)]
    edits += [paint("Decor", 1, 5, 2), paint("Decor", 2, 5, 1)]
    edits += [spawn(64.0, 96.0, "Hero", "player.spawn"),
              {"op": "entity.spawn", "position": [122.0, 60.0], "name": "Plain",
               "components": {"engine.aseprite_tilemap": weave}},
              {"op": "entity.spawn", "position": [186.0, 60.0], "name": "Dyed", "components": {
                  "engine.aseprite_tilemap": weave,
                  "engine.material2d": {"material": "materials/ink.material.json",
                                        "overrides": {"color": [0.1, 0.6, 0.7, 1.0]}},
                  "engine.tile_surface_filter": {"target": "entity", "layer": "", "tile_id": 3}}},
              {"op": "entity.spawn", "position": [0.0, 0.0], "name": "Dyed Decor", "components": {
                  "engine.material2d": {"material": "materials/ink.material.json",
                                        "overrides": {"color": [0.1, 0.6, 0.7, 1.0]}},
                  "engine.tile_surface_filter": {"target": "painted_map", "layer": "Decor", "tile_id": 1}}}]
    if diamond:
        edits.append({"op": "layer.tileset.set", "layer": "Pebbles", "path": "art/tiles.png"})
        edits.append(paint("Pebbles", 12, 10, 7))
        edits.append({"op": "entity.spawn", "position": [224.0, 196.0], "name": "Rotated",
                      "components": {"engine.aseprite_tilemap": weave, "engine.transform": {
                          "xy": [224.0, 196.0], "rotation_deg": 90.0, "scale_xy": [2.0, 1.0], "z": 0.0}}})
elif kind == "wall":
    os.makedirs(os.path.join(root, "art"), exist_ok=True)
    write_png(os.path.join(root, "art/wall.png"), wall_art())
    with open(os.path.join(root, "art/wall.sprite.json"), "w") as f:
        json.dump({"version": 1, "id": "wall", "name": "Wall", "pivot": [64, 64],
                   "sources": [{"id": "wall", "path": "art/wall.png"}], "layout": {"kind": "images"}}, f)
    write_png(os.path.join(root, "art/slab.png"), [[ROCK] * 1280 for _ in range(16)])
    with open(os.path.join(root, "art/slab.sprite.json"), "w") as f:
        json.dump({"version": 1, "id": "slab", "name": "Slab", "pivot": [640, 16],
                   "sources": [{"id": "slab", "path": "art/slab.png"}], "layout": {"kind": "images"}}, f)
    edits += [paint("Ground", x, y, 1) for y in range(-2, 14) for x in range(-2, 24)]
    edits += [{"op": "entity.spawn", "position": [160.0, 120.0], "name": "Wall", "components": {
        "engine.destructible": {"preset": "structural", "material": "brick", "structure": "",
                                "recipe": {"shape": "brick_wall", "size_m": [4.0, 2.0, 0.2],
                                           "brick_m": [0.4, 0.1]}},
        "engine.sprite_source": {"source": "art/wall.sprite.json", "sheet": "merged",
                                 "clip": "default"}}},
              {"op": "entity.spawn", "position": [160.0, 136.0], "name": "Slab", "components": {
                  "engine.destructible": {"preset": "structural", "material": "rock", "structure": "",
                                          "recipe": {"shape": "grid", "size_m": [40.0, 0.5, 0.2],
                                                     "cells": [40, 1, 1]}},
                  "engine.sprite_source": {"source": "art/slab.sprite.json", "sheet": "merged",
                                           "clip": "default"}}}]
elif kind == "scripthit":
    os.makedirs(os.path.join(root, "art"), exist_ok=True)
    os.makedirs(os.path.join(root, "behaviors"), exist_ok=True)
    with open(os.path.join(root, "behaviors/wall.pscript"), "w") as f:
        f.write("object Wall\n  on interact(player)\n    say \"Stand back!\" to player\n"
                "    do patina.destruction_damage(entity: self, x: 160, y: 168, kind: \"explosive\","
                " amount: 60000)\n  end\nend\n")
    write_png(os.path.join(root, "art/wall.png"), wall_art())
    with open(os.path.join(root, "art/wall.sprite.json"), "w") as f:
        json.dump({"version": 1, "id": "wall", "name": "Wall", "pivot": [64, 64],
                   "sources": [{"id": "wall", "path": "art/wall.png"}], "layout": {"kind": "images"}}, f)
    edits += [paint("Ground", x, y, 1) for y in range(-2, 9) for x in range(-2, 24)]
    edits += [{"op": "entity.spawn", "position": [160.0, 200.0], "name": "Wall", "components": {
        "engine.destructible": {"preset": "structural", "material": "brick", "structure": "",
                                "recipe": {"shape": "brick_wall", "size_m": [4.0, 2.0, 0.2],
                                           "brick_m": [0.4, 0.1]}},
        "patina.behavior": {"asset": "behaviors/wall.pscript"},
        "engine.sprite_source": {"source": "art/wall.sprite.json", "sheet": "merged",
                                 "clip": "default"}}}]
    slab(root, edits, 200.0)
    edits += [spawn(144.0, 216.0, "Hero", "player.spawn")]
elif kind == "cues":
    os.makedirs(os.path.join(root, "behaviors"), exist_ok=True)
    with open(os.path.join(root, "behaviors/bell.pscript"), "w") as f:
        f.write(CUES_SCRIPT)
    edits += [paint("Ground", x, y, 1) for y in range(-2, 9) for x in range(-2, 24)]
    edits += [{"op": "scene.property.set", "field": "camera_shakes",
               "value": {"tremor": {"kind": "kick", "x": [4], "hold_ticks": 160}}}]
    edits += [spawn(64.0, 96.0, "Hero", "player.spawn"),
              {"op": "entity.spawn", "position": [32.0, 96.0], "name": "Bell", "prefab": "prop.signpost",
               "components": {
                   "patina.behavior": {"asset": "behaviors/bell.pscript"},
                   "engine.tweens": {"clips": {"swing": {"span": {
                       "target": {"component": "engine.transform", "field": "xy"},
                       "from": [32, 96], "to": [32, 32], "ticks": 20, "ease": "linear"}}}}}}]
elif kind == "menu":
    edits += [paint("Ground", x, y, 1) for y in range(-2, 14) for x in range(-2, 24)]
    edits += [{"op": "scene.property.set", "field": "accessible_menu", "value": MENU}]
    edits += [spawn(64.0, 96.0, "Hero", "player.spawn")]
elif kind == "cooked":
    os.makedirs(os.path.join(root, "art"), exist_ok=True)
    os.makedirs(os.path.join(root, "structures"), exist_ok=True)
    shutil.copy(os.path.join(os.path.dirname(__file__), "../../testdata/destruction/dollhouse.structure.json"),
                os.path.join(root, "structures/dollhouse.structure.json"))
    write_png(os.path.join(root, "art/house.png"), house_art())
    with open(os.path.join(root, "art/house.sprite.json"), "w") as f:
        json.dump({"version": 1, "id": "house", "name": "House", "pivot": [80, 141],
                   "sources": [{"id": "house", "path": "art/house.png"}], "layout": {"kind": "images"}}, f)
    edits += [paint("Ground", x, y, 1) for y in range(-2, 14) for x in range(-2, 24)]
    edits += [{"op": "entity.spawn", "position": [160.0, 130.0], "name": "View", "components": {}},
              {"op": "entity.spawn", "position": [160.0, 200.0], "name": "House", "components": {
                  "engine.destructible": {"preset": "structural", "material": "concrete",
                                          "structure": "structures/dollhouse.structure.json",
                                          "recipe": None},
                  "engine.sprite_source": {"source": "art/house.sprite.json", "sheet": "merged",
                                           "clip": "default"}}}]
    slab(root, edits, 200.0)
else:
    edits += [paint("Ground", x, y, 3 if y == 6 else 1) for y in range(-2, 14) for x in range(-2, 24)]
    edits += [paint("Collision", 8, y, 8) for y in range(-2, 14)]
    edits += [spawn(64.0, 96.0, "Hero", "player.spawn"), spawn(64.0, 224.0, "Oak", "prop.oak_tree"),
              spawn(320.0, 288.0, "Bram", "npc.villager"), spawn(160.0, 32.0, "Rowan", "npc.ranger")]

calls = []
for i in range(0, len(edits), 256):  # a transaction holds at most 256 edits
    calls.append({"name": "transaction_apply", "arguments": {
        "expected_revision": str(len(calls)), "label": f"Build {kind}", "dry_run": False,
        "edits": edits[i:i + 256]}})
revision = str(len(calls))
scene_args = ["--scene", "scene.scene.json"]
if kind == "crossing":
    # Cold creation opens a fresh scene at revision 0 in this same session.
    scene_args = []
    calls[:0] = [
        {"name": "project_create", "arguments": {"expected_revision": "0", "dry_run": False,
            "project": {"name": "Firefly Crossing", "tile_size": 32}}},
        {"name": "project_history", "arguments": {"expected_revision": "1", "operation": "persist"}},
    ]
    calls.append({"name": "scene_validate", "arguments": {}})
calls.append({"name": "scene_save", "arguments": {"expected_revision": revision}})
calls.append({"name": "scene_export", "arguments": {"target": target, "expected_revision": revision}})
run = subprocess.run([mcp, "--batch", "--project", root, *scene_args, "--write"],
                     input=json.dumps(calls), text=True, capture_output=True, check=False)
if run.returncode != 0:
    sys.exit(run.stderr)
results = json.loads(run.stdout)
if kind == "crossing":
    if results[-3]["total"]:
        sys.exit(json.dumps(results[-3]["problems"]))
    # Rebuild the shipped example over MCP on every run, including hosted browser proof.
    template = Path(__file__).resolve().parents[1] / "distribution/templates/FireflyCrossing"
    for name in ("patina.project.json", "scenes/main.scene.json"):
        generated = json.loads((Path(root) / name).read_text(encoding="utf-8"))
        if generated != json.loads((template / name).read_text(encoding="utf-8")):
            sys.exit(f"The MCP-authored game differs from the editable Firefly Crossing {name}")
print(os.path.join(root, results[-1]["directory"]))
