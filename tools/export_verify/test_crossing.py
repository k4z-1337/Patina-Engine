"""Check the map edits consumed by build_scenes.py before rendering Firefly Crossing."""
import unittest
from itertools import product

if __package__:
    from . import crossing
else:
    import crossing


def reachable(start, walkable):
    seen, pending = set(), [start]
    while pending:
        cell = pending.pop()
        if cell in walkable and cell not in seen:
            x, y = cell
            seen.add(cell)
            pending.extend(((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)))
    return seen


class CrossingTests(unittest.TestCase):
    def setUp(self):
        edits = crossing.crossing_edits(
            lambda layer, x, y, tile: {"op": "tile.paint", "cell": (x, y), "layer": layer, "tile": tile},
            lambda x, y, name, prefab: {"op": "entity.spawn", "position": [x, y], "prefab": prefab})
        layers = {"Ground": {}, "Collision": {}}
        self.props = set()
        players = []
        for edit in edits:
            if edit["op"] == "tile.paint" and edit["layer"] in layers:
                layers[edit["layer"]][tuple(edit["cell"])] = edit["tile"]
            elif edit["op"] == "entity.spawn":
                cell = tuple(int(v // crossing.TILE) for v in edit["position"])
                prefab, components = edit.get("prefab", ""), edit.get("components", {})
                if prefab == "player.spawn" or "sample.player_spawn" in components:
                    players.append(cell)
                if prefab.startswith("prop.") or "sample.prop" in components:
                    if components.get("sample.prop", {}).get("solid", True):
                        self.props.add(cell)
        self.assertTrue(players, "The route needs a player spawn")
        self.start = players[0]
        self.ground = layers["Ground"]
        self.walls = {cell for cell, value in layers["Collision"].items() if value not in (0, 2)}
        self.inside = set(product(range(1 - crossing.BOUNDARY, crossing.BOUNDARY), repeat=2))

    def test_closed_perimeter_and_bridge_to_the_far_bank(self):
        edge = crossing.BOUNDARY
        square = set(product(range(-edge, edge + 1), repeat=2))
        self.assertLessEqual(square - self.inside, self.walls, "Open edge in the collision grid")
        water = {c for c in self.inside if self.ground[c] == crossing.WATER}
        bridge = {c for c in self.inside if self.ground[c] == crossing.PLANKS}
        self.assertTrue(water and bridge)
        self.assertLessEqual(water, self.walls)
        walkable = self.inside - self.walls - self.props
        route = reachable(self.start, walkable)
        self.assertSetEqual(route, walkable)
        self.assertLessEqual(bridge, route)
        end = max(y for _, y in bridge)
        far_bank = {c for c in route if self.ground[c] == crossing.PATH and c[1] > end}
        self.assertTrue(far_bank)
        self.assertFalse(far_bank & reachable(self.start, walkable - bridge))

    def test_full_frame_has_ground_even_under_foreground_art(self):
        # Invert the 2:1 projection at every screen pixel, including the outer edges.
        # Moving the camera within a cell can select either adjacent tile on each axis.
        offsets = set()
        tile = crossing.TILE
        for u, v in product(range(-160, 161), range(-90, 91)):
            x, y = u + 2 * v, 2 * v - u
            for dx, dy in product((x, x + tile - 1), (y, y + tile - 1)):
                offsets.add((dx // tile, dy // tile))
        # Include the space over solids too, since the camera follows with a delay.
        visible = {(x + dx, y + dy) for x, y in self.inside for dx, dy in offsets}
        opaque = {crossing.MEADOW, crossing.REEDS, crossing.PATH, crossing.SHORE,
                  crossing.WATER, crossing.PLANKS}
        missing = sorted(c for c in visible if self.ground.get(c) not in opaque)
        self.assertFalse(missing, f"Visible terrain holes including {missing[:5]}")


if __name__ == "__main__":
    unittest.main()
