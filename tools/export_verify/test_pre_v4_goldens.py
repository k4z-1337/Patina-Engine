"""Unit tests for the pure parts of pre_v4_goldens.py: no export, player or git."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import pre_v4_goldens as g  # noqa: E402


def payload(schema, **scene):
    return json.dumps({"manifest": {"files": {}}, "scene": {"schema_version": schema, **scene},
                       "scripts": {}}).encode()


class SmokeLines(unittest.TestCase):
    def test_keeps_only_the_golden_kinds_in_order(self):
        out = g.smoke_lines("\n".join([
            "noise",
            "PATINA_DIALOGUE Rowan: hi",
            "PATINA_SCRIPTED entity=2 at=1,2",
            "PATINA_DIALOGUE Rowan: bye",
            "PATINA_AUTHORED_SCENE_READY actors=3",
            "  PATINA_DIALOGUE indented is not a line",
            "PATINA_DIALOGUEX no space",
        ]))
        self.assertEqual(out, {
            "AUTHORED_SCENE_READY": ["PATINA_AUTHORED_SCENE_READY actors=3"],
            "SCRIPTED": ["PATINA_SCRIPTED entity=2 at=1,2"],
            "DIALOGUE": ["PATINA_DIALOGUE Rowan: hi", "PATINA_DIALOGUE Rowan: bye"],
        })

    def test_no_lines_is_an_empty_file(self):
        self.assertEqual(g.lines_text([]), "")
        self.assertEqual(g.lines_text(["a", "b"]), "a\nb\n")
        self.assertEqual("".splitlines(), [])


class FirstDifference(unittest.TestCase):
    def test_equal_values(self):
        self.assertIsNone(g.first_difference({"a": [1, 2.5, None]}, {"a": [1, 2.5, None]}))

    def test_points_at_the_first_differing_path(self):
        self.assertEqual(g.first_difference({"a": {"b": 1, "c": 2}}, {"a": {"b": 1, "c": 3}}),
                         "/a/c")
        self.assertEqual(g.first_difference({"a": [1, 2]}, {"a": [1, 2, 3]}), "/a/2")
        self.assertEqual(g.first_difference({"a": 1}, {"a": 1, "b": 2}), "/b")
        self.assertEqual(g.first_difference({"a/b~": 1}, {"a/b~": 2}), "/a~1b~0")
        self.assertEqual(g.first_difference(1, 2), "/")

    def test_number_kinds_must_match(self):
        self.assertEqual(g.first_difference({"x": 1}, {"x": 1.0}), "/x")
        self.assertEqual(g.first_difference({"x": True}, {"x": 1}), "/x")


class CompareScene(unittest.TestCase):
    def test_same_payload_before_the_bump(self):
        self.assertIsNone(g.compare_scene(payload(3, a=1), payload(3, a=1), 3))

    def test_only_the_schema_version_may_move_to_the_current_one(self):
        self.assertIsNone(g.compare_scene(payload(3, a=1), payload(4, a=1), 4))
        self.assertEqual(g.compare_scene(payload(3, a=1), payload(4, a=2), 4),
                         "scene.json differs from the golden at /scene/a")
        self.assertIn("not the current 4", g.compare_scene(payload(3), payload(3), 4))
        self.assertIn("is not 3", g.compare_scene(payload(4), payload(4), 4))

    def test_a_new_field_in_the_export_is_a_difference(self):
        self.assertEqual(g.compare_scene(payload(3), payload(4, depth=0.0), 4),
                         "scene.json differs from the golden at /scene/depth")


if __name__ == "__main__":
    unittest.main()
