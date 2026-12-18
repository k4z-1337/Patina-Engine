"""Firefly Crossing. All coordinates are logical map cells, including the walking routes."""

MEADOW, REEDS, PATH, SHORE, WATER, FLOWERS, PLANKS = range(1, 8)
TILE = 32
BOUNDARY = 12
# A 320 x 180 frame reaches (160 + 2 * 90) / 32 = 10.625 cells along either
# logical axis at its corners. Paint that extra reach even at the furthest wall.
PAINT_RADIUS = BOUNDARY + (160 + 2 * 90 + TILE - 1) // TILE

# West edge of the two-cell woodland trail, by row. It winds out of the upper grove,
# branches at the cottage junction, and picks up again across the creek.
TRAIL = {
    -11: -9, -10: -9, -9: -8, -8: -7, -7: -7, -6: -6, -5: -5, -4: -5,
    -3: -4, -2: -3, -1: -2, 0: -1, 1: 0,
    5: 0, 6: 0, 7: 1, 8: 2, 9: 2, 10: 1, 11: 1,
}
ROCKS = ((3, -4), (4, -4), (4, -3))
OAKS = (
    (-4, 1), (-7, 1), (-5, 6), (2, 10), (10, 1), (10, 7),
    (-10, -4), (-9, -6), (-4, -9), (1, -8), (8, -6), (9, -4),
    (-9, 7), (-6, 10), (6, 10), (8, 9),
)


def outer_plants():
    # Patches of reeds (#) and flowers (*) on the woodland floor beyond the hedge.
    patches = (
        ("..##.", ".####", "##..*"),
        ("##.*", "###.", ".###", "...#"),
        ("...*.", ".####", "###..", "*...."),
        ("..#.", ".##.", "###*", "*..."),
    )
    plants = {}
    for i, (left, top) in enumerate((
        (-22, -21), (-15, -22), (-7, -20), (-2, -22), (7, -21), (16, -22),
        (-20, -15), (-12, -16), (-4, -15), (3, -15), (10, -16), (17, -15),
        (-22, -9), (-16, -11), (-15, -6), (13, -10), (19, -8), (12, -4),
        (-21, -2), (-15, -1), (17, -2), (20, 5), (13, 5), (-16, 5),
        (-21, 7), (-15, 10), (17, 10), (12, 11),
        (-20, 14), (-10, 13), (-5, 12), (3, 14), (9, 13), (18, 16),
        (-22, 19), (-13, 18), (-6, 20), (0, 18), (7, 20), (13, 18),
    )):
        for dy, row in enumerate(patches[i % len(patches)]):
            for dx, mark in enumerate(row):
                if mark != ".":
                    plants[left + dx, top + dy] = REEDS if mark == "#" else FLOWERS
    return plants


def ground(x, y):
    # The starter shore has meadow on its north edge and ripples on its south.
    if 2 <= y <= 4:
        if x in (0, 1):
            return PLANKS
        return SHORE if y == 2 else WATER
    if y in TRAIL and x in (TRAIL[y], TRAIL[y] + 1):
        return PATH
    if -3 <= y <= 0 and -1 <= x + y <= 1 and 0 <= x <= 3:
        return PATH
    return MEADOW


def fireflies(x, y, name, seed):
    # A few slow pulses at each bank. Confine the flicker to the water's edge.
    return {"op": "entity.spawn", "position": [x * TILE, y * TILE], "name": name,
            "components": {"engine.particle_emitter_2d": {
                "blend": "additive", "seed": seed, "initial_burst": 4,
                "interval_ticks": 31, "per_interval": 1,
                "lifetime_min_ticks": 95, "lifetime_max_ticks": 145,
                "position_spread": [18, 10], "velocity_spread": [3, 2],
                "height_offset": 5, "height_spread": 3,
                "height_velocity": 5, "height_velocity_spread": 1,
                "height_acceleration": -2, "wind_response": 0,
                "size_start": [1, 1], "size_mid": [2, 2], "size_end": [1, 1],
                "color_start": [1, 0.78, 0.23, 0.5], "color_mid": [1, 0.93, 0.46, 1],
                "color_end": [1, 0.65, 0.13, 0],
            }}}


def crossing_edits(paint, spawn):
    edits = [{"op": "scene.property.set", "field": "game_projection", "value": "isometric_2_to_1"}]
    plants = outer_plants()
    cells = range(-PAINT_RADIUS, PAINT_RADIUS + 1)
    for y in cells:
        for x in cells:
            tile = ground(x, y)
            edits.append(paint("Ground", x, y, tile))
            radius = max(abs(x), abs(y))
            if radius > BOUNDARY:
                if tile == MEADOW and (x, y) in plants:
                    edits.append(paint("Decor", x, y, plants[x, y]))
                continue
            edge = radius == BOUNDARY
            if tile == WATER or edge or (x, y) in ROCKS:
                edits.append(paint("Collision", x, y, 1))
            if edge and tile == MEADOW:
                edits.append(paint("Decor", x, y, REEDS))

    # Short, staggered runs give the Wang grass a scalloped outline along the banks.
    for y, left, right in (
        (-7, -3, 0), (-6, -2, 0), (-5, 6, 8), (-4, 6, 7),
        (-3, -8, -6), (-2, -8, -6), (-1, -6, -5), (0, -5, -3),
        (1, -9, -7), (0, 5, 8), (1, 6, 8), (1, 10, 11),
        (5, -6, -3), (5, 3, 5), (5, 8, 10), (6, -5, -4), (6, 4, 7),
        (7, -4, -2), (7, 6, 8), (8, -2, -1), (9, 5, 7),
    ):
        for x in range(left, right + 1):
            edits.append(paint("Decor", x, y, REEDS))
    for x, y in (
        (-5, -6), (-2, -4), (0, -4), (6, -3), (7, -2),
        (-4, -1), (-3, 1), (-2, 1), (4, 0), (5, 1), (9, 1),
        (-2, 5), (-1, 6), (3, 6), (4, 7), (5, 8), (8, 6), (0, 9),
    ):
        edits.append(paint("Decor", x, y, FLOWERS))

    # The path runs between the guide and the ferryman. Walking screen-right passes
    # behind one and in front of the other before meeting the three stones.
    hero = spawn(0, 0, "Pip", "player.spawn")
    hero["components"] = {"sample.player_spawn": {"move_speed": 2.5}}
    edits.append(hero)
    for y, name, prefab, greeting in (
        (-1, "Wren", "npc.ranger", "See the fireflies? Follow them down to the bridge."),
        (-3, "Bram", "npc.villager", "I built that bridge when my ferry sprang a leak."),
    ):
        actor = spawn(2 * TILE, y * TILE, name, prefab)
        actor["components"] = {"sample.npc": {
            "display_name": name, "patrol_mode": "idle", "greeting": greeting,
        }}
        edits.append(actor)

    edits.append(spawn(3 * TILE, -5 * TILE, "Ferryman's cottage", "prop.cottage"))
    for i, (x, y) in enumerate(ROCKS, 1):
        edits.append({"op": "entity.spawn", "position": [x * TILE, y * TILE],
                      "name": f"Creekstone {i}", "components": {
                          "sample.prop": {"sprite_kind": "boulder", "solid": True, "caption": ""},
                      }})
    for i, (x, y) in enumerate(OAKS, 1):
        edits.append(spawn(x * TILE, y * TILE, f"Oak {i}", "prop.oak_tree"))

    # Actors stand at tile centres. Lights and emitters use their exact world position.
    edits.append({"op": "entity.spawn", "position": [3.5 * TILE, -4.5 * TILE],
                  "name": "Porch lantern", "components": {"engine.point_light2d": {
                      "color": [1, 0.71, 0.32, 1], "radius": 28, "intensity": 0.4, "bands": 8,
                  }}})
    edits.append(fireflies(-2, 4, "Fireflies under the oaks", 13))
    edits.append(fireflies(6, 2, "Fireflies in the reeds", 71))
    return edits


def map_transactions():
    """Build the recipe's starting map with the template's exact public commands."""
    def paint(layer, x, y, tile):
        return {"op": "tile.paint", "layer": layer, "cell": [x, y], "tile": tile}

    def spawn(x, y, name, prefab):
        return {"op": "entity.spawn", "position": [x, y], "name": name, "prefab": prefab}

    edits = crossing_edits(paint, spawn)
    # Leave room for the per-cell diff in the staged review response.
    batch = 128
    for offset in range(0, len(edits), batch):
        yield {"label": f"Build Firefly Crossing {1 + offset // batch}",
               "edits": edits[offset:offset + batch]}
