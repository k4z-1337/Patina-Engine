"""Check the map edits consumed by build_scenes.py before rendering Firefly Crossing."""
import json
import unittest
from itertools import product
from pathlib import Path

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
        self.edits = crossing.crossing_edits(
            lambda layer, x, y, tile: {"op": "tile.paint", "cell": [x, y], "layer": layer, "tile": tile},
            lambda x, y, name, prefab: {"op": "entity.spawn", "position": [x, y],
                                         "name": name, "prefab": prefab})
        self.layers = {"Ground": {}, "Decor": {}, "Collision": {}}
        self.properties, self.spawns = {}, []
        self.props = set()
        players = []
        for edit in self.edits:
            if edit["op"] == "scene.property.set":
                self.properties[edit["field"]] = edit["value"]
            elif edit["op"] == "tile.paint":
                self.layers[edit["layer"]][tuple(edit["cell"])] = edit["tile"]
            elif edit["op"] == "entity.spawn":
                self.spawns.append(edit)
                cell = tuple(int(v // crossing.TILE) for v in edit["position"])
                prefab, components = edit.get("prefab", ""), edit.get("components", {})
                if prefab == "player.spawn" or "sample.player_spawn" in components:
                    players.append(cell)
                if prefab.startswith("prop.") or "sample.prop" in components:
                    if components.get("sample.prop", {}).get("solid", True):
                        self.props.add(cell)
            else:
                self.fail(f"Unverified scene edit {edit['op']}")
        self.assertTrue(players, "The route needs a player spawn")
        self.start = players[0]
        self.ground = self.layers["Ground"]
        self.walls = {cell for cell, value in self.layers["Collision"].items() if value not in (0, 2)}
        self.inside = set(product(range(1 - crossing.BOUNDARY, crossing.BOUNDARY), repeat=2))

    def test_quest_begins_with_the_same_map_edits_in_reviewable_batches(self):
        batches = list(crossing.map_transactions())
        self.assertTrue(all(0 < len(tx["edits"]) <= 256 for tx in batches))
        self.assertEqual(len({tx["label"] for tx in batches}), len(batches))
        edits = [edit for tx in batches for edit in tx["edits"]]
        self.assertEqual(edits, self.edits)

    def test_editable_template_matches_public_scene_edits(self):
        root = Path(__file__).resolve().parents[1] / "distribution/templates/FireflyCrossing"
        project = json.loads((root / "patina.project.json").read_bytes())
        self.assertEqual(project["name"], "Firefly Crossing")
        self.assertEqual(project["format_version"], 1)
        self.assertEqual(project["default_scene"], "scenes/main.scene.json")
        self.assertIs(project["include_sample_assets"], False)
        scene = json.loads((root / project["default_scene"]).read_bytes())
        self.assertEqual((scene["schema_version"], scene["tile_size"]), (3, crossing.TILE))
        self.assertEqual(scene["properties"], self.properties)
        self.assertEqual(scene["properties"]["game_projection"], "isometric_2_to_1")

        # Decode the saved sparse chunks, including cells on the negative side of the origin.
        self.assertEqual([layer["name"] for layer in scene["tile_layers"]], list(self.layers))
        for layer in scene["tile_layers"]:
            if layer["name"] == "Collision":
                self.assertEqual(layer["kind"], "int_grid")
            else:
                self.assertTrue(layer.get("visible", True))
            self.assertEqual(layer.get("px_offset", [0, 0]), [0, 0])
            cells = {}
            for key, values in layer["chunks"].items():
                cx, cy = map(int, key.split(","))
                self.assertEqual(len(values), 16 * 16)
                for i, tile in enumerate(values):
                    if tile:
                        cells[16 * cx + i % 16, 16 * cy + i // 16] = tile
            self.assertEqual(cells, self.layers[layer["name"]], layer["name"])

        self.assertEqual(scene["next_entity_id"], len(self.spawns) + 1)
        self.assertEqual(len(scene["entities"]), len(self.spawns))
        for number, edit in enumerate(self.spawns, 1):
            actor = scene["entities"][str(number)]
            self.assertEqual((actor["id"], actor["prefab"]), (number, edit.get("prefab")))
            self.assertEqual(actor["components"], {
                "engine.name": {"value": edit["name"]},
                "engine.transform": {"xy": edit["position"]},
                **edit.get("components", {}),
            })
        # In diamond view the player's feet and initial camera share the cell centre.
        player = next(e for e in scene["entities"].values() if e["prefab"] == "player.spawn")
        xy = player["components"]["engine.transform"]["xy"]
        self.assertEqual(tuple(v + scene["tile_size"] / 2 for v in xy), (16, 16))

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
