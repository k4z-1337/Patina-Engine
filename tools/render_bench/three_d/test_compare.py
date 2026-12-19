"""Run with python3 -B tools/render_bench/three_d/test_compare.py."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import compare
else:
    import compare


def samples(count, scale=1):
    return [dict(frame=i, cpu_ns=(i + 1) * scale, idle_ns=None, allocs=0, alloc_bytes=None)
            for i in range(count)]


def scene_row(report, **fields):
    [row] = [r for r in report["rows"] if all(r[k] == v for k, v in fields.items())]
    return row


class CompareTests(unittest.TestCase):
    def setUp(self):
        work = Path(__file__).resolve().parents[3] / "target"
        temp = tempfile.TemporaryDirectory(dir=work if work.is_dir() else None)
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name) / "receipts"
        self.data.mkdir()
        self.output = Path(temp.name) / "comparison"

    def save(self, stem, color=b"\x10\x20\x30\xff", **changes):
        width, height = compare.dimensions(changes.get("scene", "flat"))
        rgba = color * (width * height)
        body = dict(schema=1, side="B", device_class="software", software=True,
                    mode="control", run=1, backend="webgpu", scene="flat", tick=0,
                    adapter="SwiftShader", driver="unexposed", revision="test",
                    width=width, height=height, input_sha256="a" * 64,
                    rgba_sha256=compare.sha256(rgba), startup_ns=5_000_000,
                    warmup=30, samples=samples(120), intervals_ns=[],
                    stats={"draws": 2}, settings={}, gpu={"unavailable": "no queries"},
                    memory={"steady": {"live_texture_bytes": 2**32 + 10}})
        body.update(changes)
        path = self.data / f"{stem}.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        path.with_suffix(".rgba").write_bytes(rgba)
        path.with_suffix(".png").write_bytes(compare.png(width, height, rgba))
        if body["backend"] in ("webgpu", "webgl2"):
            path.with_suffix(".canvas.png").write_bytes(compare.png(width, height, rgba))
        return path

    def test_missing_and_transparent_presentation_leave_offscreen_data_unranked(self):
        self.save("first").with_suffix(".canvas.png").unlink()
        self.save("second", run=2).with_suffix(".canvas.png").write_bytes(
            compare.png(320, 180, b"\x00" * (320 * 180 * 4)))
        row = scene_row(self.run_cli(0), device_class="software", backend="webgpu", scene="flat", mode="control")
        self.assertIn("B1 missing surface evidence", row["issues"])
        self.assertIn("B2 presentation failed, 57600 nonopaque surface pixels", row["issues"])
        self.assertEqual(row["B"]["metrics"]["cpu_ns"]["samples"], 240)

    def run_cli(self, expected):
        with redirect_stderr(io.StringIO()) as errors:
            status = compare.main([str(self.data), str(self.output)])
        self.assertEqual(expected, status, errors.getvalue())
        return json.loads((self.output / "summary.json").read_bytes())

    def test_missing_a_valid_software_only_report(self):
        for run, scale in enumerate([30, 10, 20], 1):
            self.save(f"b {run}", run=run, samples=samples(120, scale))
        report = self.run_cli(0)
        row = scene_row(report, device_class="software", backend="webgpu", scene="flat", mode="control")
        self.assertIn("A pending", row["issues"])
        self.assertNotIn("A", row)
        self.assertNotIn("diff", row)
        self.assertFalse(row["B"]["runs"][0]["issues"])
        stats = row["B"]["metrics"]
        self.assertIsNone(stats["interval_ns"])
        self.assertIsNone(stats["idle_ns"])
        self.assertIsNone(stats["alloc_bytes"])
        self.assertEqual(stats["allocs"]["samples"], 360)
        self.assertEqual(stats["cpu_ns"]["p95"], dict(median=2280, min=1140, max=3420, runs=3))
        self.assertEqual(stats["cpu_ns"]["worst"], dict(run=1, frame=119, value=3600))
        self.assertEqual(row["B"]["counters"]["memory.steady.live_texture_bytes"]["min"], 2**32 + 10)
        self.assertEqual(row["B"]["runs"][0]["gpu"], {"unavailable": "no queries"})
        hw = scene_row(report, device_class="5080", backend="dx12", scene="grid", mode="ordinary")
        self.assertIn("hardware verification pending", hw["issues"])
        text = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("b%201.json", text)
        self.assertIn("No speed verdict", text)

    def test_continuous_loop_exact_threshold_nearest_rank_and_separate_timed_repeat(self):
        settings = dict(device_class="integrated", adapter="integrated", software=False,
                        warmup=60, intervals_ns=[16_666_666] * 299 + [16_666_667])
        self.save("ordinary", mode="ordinary", samples=samples(300), **settings)
        self.save("timed", b"\x01\x02\x03\xff", mode="timed", samples=[], **settings)
        report = compare.compare(self.data, self.output)
        row = scene_row(report, device_class="integrated", backend="webgpu", scene="flat", mode="ordinary")
        self.assertIn("B input or image varied across repeats", row["issues"])
        frame = row["B"]["runs"][0]["metrics"]["cpu_ns"]
        self.assertEqual([frame[k] for k in ("p50", "p95", "p99")], [150, 285, 297])
        loop = row["B"]["metrics"]["interval_ns"]
        self.assertEqual((loop["over_60hz"], loop["samples"]), (1, 300))
        self.assertEqual(loop["worst"], dict(run=1, frame=299, value=16_666_667))
        timed = scene_row(report, device_class="integrated", backend="webgpu", scene="flat", mode="timed")
        self.assertEqual(timed["expected_runs"], 3)
        self.assertFalse(timed["B"]["runs"][0]["issues"])
        self.assertIsNone(timed["B"]["metrics"]["cpu_ns"])

    def test_separate_per_pass_probe_does_not_change_software_control(self):
        self.save("probe", mode="diagnostic", warmup=0, samples=[], input_sha256="0" * 64)
        self.save("timing")
        report = self.run_cli(0)
        probe = scene_row(report, device_class="software", backend="webgpu", scene="flat", mode="diagnostic")
        control = scene_row(report, device_class="software", backend="webgpu", scene="flat", mode="control")
        self.assertIn("outside speed ranking", probe["issues"])
        self.assertFalse(any(probe["B"]["metrics"].values()))
        self.assertNotIn("B input or image varied across repeats", control["issues"])
        self.assertEqual(control["B"]["metrics"]["cpu_ns"]["samples"], 120)

    def test_callback_cpu_and_idle_have_independent_counts_and_exclude_cold_frames(self):
        frames = samples(3, 10_000_000)
        for sample in frames:
            sample["idle_ns"] = 50_000_000
        self.save("smoke", mode="smoke", samples=frames, environment={"callback_ns": [1, 16_666_666, 16_666_667]},
                  proof_including_readback_ns=500_000_000, first_warm_frame_ns=40_000_000,
                  counters={"draws_estimate": 25})
        row = scene_row(self.run_cli(0), device_class="software", backend="webgpu", scene="flat", mode="smoke")
        group = row["B"]
        self.assertEqual(group["proof_including_readback_ns"]["median"], 500_000_000)
        self.assertEqual(group["first_warm_frame_ns"]["median"], 40_000_000)
        self.assertEqual(group["counters"]["counters.draws_estimate"]["max"], 25)
        self.assertIsNone(group["metrics"]["interval_ns"])
        for metric, expected in [("callback_ns", 1), ("cpu_ns", 2), ("idle_ns", 3)]:
            self.assertEqual(group["metrics"][metric]["over_60hz"], expected)

    def test_pass_tags_and_whole_frame_brackets_are_independent(self):
        def frame(i, source, ns):
            query = dict(pass_name="draw", source=source, gpu_ns=ns)
            return [i, dict(source=source, passes=[query])]

        tags = [frame(2, "CpuOnly", None), frame(0, "GpuTimestamp", 105),
                frame(1, "GpuTimestamp", 0), frame(3, "GpuTimestamp", None)]
        gpu = dict(requested=True, passes=tags, dropped=[4], spans_ns=[0, None, 400])
        body = {"mode": "timed", "gpu": gpu}
        q = compare.query_coverage(body, [])
        self.assertEqual(q["missing_ids"], list(range(5, 300)))
        self.assertEqual((q["dropped"], q["cpu_only"], q["completed"]), ([4], 1, 4))
        stats = q["passes"]["draw"]
        self.assertEqual([stats[k] for k in ("valid", "zero", "cpu_only", "missing")], [1, 1, 1, 1])
        self.assertEqual(stats["ns"]["max"], 105)
        self.assertEqual((q["span_ns"]["max"], q["span_missing"], q["span_zero"]), (400, 298, 1))
        gpu.update(dropped=[0, 300])
        broken = compare.query_coverage(body, [])
        self.assertEqual(broken["invalid_ids"], [0, 300])
        self.assertIsNone(broken["passes"]["draw"]["ns"])
        gpu.update(passes=[tags[1]], dropped=[], spans_ns=None)
        self.save("pass", mode="diagnostic", samples=[], gpu=gpu)
        self.run_cli(0)
        text = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| draw | 1 | 0 | 0 | 0 | 105 |", text)
        self.assertIn("| Whole-frame bracket | 0 | 0 | 0 | 1 | — |", text)

    def test_bad_match_and_incomplete_frames_are_visible(self):
        partial = samples(3)
        partial[0].update(cpu_ns=0, submit_ns=1)
        partial[1]["idle_ns"] = 90
        partial[-1]["frame"] = 12
        self.save("a", side="A", adapter="other", input_sha256="b" * 64)
        self.save("b", samples=partial)
        row = scene_row(self.run_cli(0), device_class="software", backend="webgpu", scene="flat", mode="control")
        for reason in ("adapter differs", "input_sha256 differs", "B1 CPU frame IDs are incomplete",
                       "B1 1/3 idle_ns samples", "B1 1/3 submit_ns samples", "B1 1 zero cpu_ns samples"):
            self.assertIn(reason, row["issues"])
        self.assertEqual(row["diff"]["changed_pixels"], 0)
        self.assertEqual(row["B"]["metrics"]["idle_ns"]["worst"]["value"], 90)

    def test_difference_includes_alpha_and_contact_sheet_keeps_raw_input_order(self):
        left = b"\0\0\0\xff" * 3
        right = b"\0\0\0\xff\x02\x03\x05\xff\0\0\0\xf3"
        stats, images = compare.difference(3, 1, left, right)
        self.assertEqual(stats, {"changed_pixels": 2, "max_channel_delta": 12})
        self.assertEqual(images["abs-rgb"], left[:4] + b"\x02\x03\x05\xff" + left[:4])
        self.assertEqual(images["abs-alpha"], left[:8] + b"\x0c\x0c\x0c\xff")
        self.assertEqual(compare.sheet(3, 1, [left, right]), compare.png(6, 1, left + right))
        self.save("a", side="A")
        self.save("b", b"\x10\x20\x30\xfe")
        report = compare.compare(self.data, self.output)
        [row] = [r for r in report["rows"] if "diff" in r]
        self.assertIn("B1 nonopaque timing image", row["issues"])
        for name in ("sheet", "abs-rgb", "abs-alpha"):
            self.assertTrue((self.output / row["diff"][name]).is_file())

    def test_motion_strip_preserves_missing_anchor(self):
        for tick in (300, 150, 17, 75, 0):
            self.save(str(tick), scene="motion", tick=tick, mode="diagnostic", warmup=0, samples=[])
        [strip] = self.run_cli(0)["motion"]
        self.assertEqual(strip["ticks"], [0, 17, 75, 150, 300])
        self.assertEqual(strip["missing_anchors"], [225])
        self.assertTrue((self.output / strip["file"]).is_file())

    def test_invalid_evidence_is_rejected_and_retained_in_report(self):
        self.save("good")
        self.save("repeat")
        bad = [
            dict(schema=True), dict(software=False), dict(samples=[{"frame": -1}]),
            dict(run=0), dict(samples=samples(1) * 2), dict(warmup=2**32), dict(width=640),
            dict(input_sha256="xyz"), dict(rgba_sha256="b" * 64), dict(settings=[]),
            dict(startup_ns=2**64), dict(scene="motion", mode="diagnostic", tick=301),
            dict(mode="ordinary"), dict(width=320.0), dict(gpu={"span": float("inf")}),
        ]
        for i, fields in enumerate(bad):
            self.save(f"bad{i}", **fields)
        self.save("short").with_suffix(".rgba").write_bytes(b"\xff")
        self.save("png").with_suffix(".png").write_bytes(compare.png(1, 1, b"\0" * 4))
        (self.data / "partial.json").write_bytes(b'{"schema":1}')
        report = self.run_cli(1)
        self.assertEqual(len(report["errors"]), len(bad) + 4)
        self.assertTrue(any("duplicate B run" in e for e in report["errors"]))
        self.assertTrue(any("missing required field 'device_class'" in e for e in report["errors"]))
        [row] = [r for r in report["rows"] if "B" in r]
        self.assertEqual(row["B"]["runs"][0]["file"], "good.json")


if __name__ == "__main__":
    unittest.main()
