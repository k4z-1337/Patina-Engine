"""Offline checks for the experiment schedule and evidence guard rails."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import run
else:
    import run


class TestRun(unittest.TestCase):
    def test_schedule_and_identical_requests(self):
        for device, apis in run.DEVICES.items():
            schedule = list(run.requests(device, apis, "AB", False))
            self.assertEqual(len(schedule), len(apis) * (48 if device == "software" else 72))
            self.assertEqual(len(schedule), len({run.stamp(*row) for row in schedule}))
            for first, second in zip(schedule[::2], schedule[1::2], strict=True):
                self.assertEqual(first[1], second[1])
                self.assertEqual(first[0] + second[0], "AB" if first[1]["run"] % 2 else "BA")
            b = list(run.requests(device, apis, "B", False))
            self.assertEqual(b, [r for r in schedule if r[0] == "B"])
            self.assertEqual(len(list(run.requests(device, apis, "B", True))), 3 * len(apis))
            for api in apis:
                self.assertEqual([r["tick"] for _, r in b if r["backend"] == api and r["scene"] == "motion"],
                                 list(run.ANCHORS))
            self.assertNotIn("timed" if device == "software" else "control", {r["mode"] for _, r in b})

    def test_bundle_rejects_wrong_device_changed_or_missing_files(self):
        scratch = Path(__file__).resolve().parents[3] / "target"
        with TemporaryDirectory(dir=scratch if scratch.is_dir() else None) as directory:
            root = Path(directory).resolve()
            native = root / run.native_name("B")
            native.write_bytes(b"pinned")
            spec = dict(sides="B", devices=["software"], revision="a"*40, tree="b"*40,
                        files={native.name: run.digest(native)})
            (root / "bundle.json").write_text(json.dumps(spec))
            self.assertEqual(run.verify_bundle(root, "software", ["vulkan"]), spec)
            with self.assertRaises(ValueError):
                run.verify_bundle(root, "5080", ["vulkan"])
            for action in (lambda: native.write_bytes(b"changed"), native.unlink):
                action()
                with self.assertRaises(ValueError):
                    run.verify_bundle(root, "software", ["vulkan"])

    def test_stale_run_and_unverified_build(self):
        side, request = next(run.requests("software", ["vulkan"], "B", True))
        record = dict(request, side=side, profile="release", revision="a"*40, input_sha256="1"*64,
                      rgba_sha256="2"*64, adapter="CPU", driver="test", issues=[])
        with patch.object(run, "read_run", return_value=(None, record)):
            manifest = {"revision":record["revision"]}
            self.assertEqual(run.validate(None, side, request, manifest)["issues"], [])
            for field, value in [("side", "A"), ("run", 2), ("profile", "debug"),
                                 ("revision", "old"), ("stats_changed_frames", 1)]:
                with patch.dict(record, {field:value}), self.assertRaises(ValueError):
                    run.validate(None, side, request, manifest)

    def test_transparent_surface_is_preserved_and_marked_failed(self):
        side, request = next(run.requests("software", ["webgpu"], "B", True))
        record = dict(request, side=side, profile="release", revision="a"*40, input_sha256="1"*64,
                      rgba_sha256="2"*64, adapter="SwiftShader", driver="test", issues=[])
        image = dict(canvas_rgb={"changed_pixels": 0}, canvas_nonopaque_pixels=921600)
        with patch.object(run, "read_run", return_value=(None, record)), \
             patch.object(run, "inspect_pixels", return_value=image):
            result = run.validate(None, side, request, {"revision":record["revision"]})
        self.assertEqual(result["status"], "presentation_failed")
        self.assertEqual(result["rgba_sha256"], record["rgba_sha256"])


if __name__ == "__main__":
    unittest.main()
