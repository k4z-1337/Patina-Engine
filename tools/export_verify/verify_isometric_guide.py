"""Exercise the Brook walkthrough in docs/isometric.md against a built patina-mcp."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def examples():
    guide = (Path(__file__).resolve().parents[2] / "docs/isometric.md").read_text(encoding="utf-8")
    # Read the here-document as data. Never execute shell commands from Markdown.
    calls = json.loads(guide.split("<<'JSON'\n", 1)[1].split("\nJSON\n", 1)[0])
    pick, preview = map(json.loads, re.findall(r"```json\n(.*?)\n```", guide, re.S))

    def inline(tool):
        args = guide.split(f"`{tool}` with `", 1)[1].split("`", 1)[0]
        return {"name": tool, "arguments": json.loads(args)}

    return calls, pick, preview, inline("scene_export"), inline("entity_get")


def batch(executable, project, calls, *, write=False):
    args = [executable, "--batch", "--project", project]
    if write:
        args.append("--write")
    run = subprocess.run(args, input=json.dumps(calls), text=True, capture_output=True, timeout=60)
    if run.returncode:
        raise SystemExit(run.stderr)
    return json.loads(run.stdout)


def check(actual, expected, path):
    """Permit extra object fields in excerpts, but compare whole arrays, including pick.layers."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key not in actual:
                raise AssertionError(f"Missing {path}.{key}")
            check(actual[key], value, f"{path}.{key}")
    elif actual != expected:
        raise AssertionError(f"{path} expected {expected!r}, got {actual!r}")


def verify(executable, project):
    calls, expected, preview, export, actor = examples()
    reads = {call["name"]: call for call in calls if call["name"] in {"scene_properties", "viewport"}}
    pick_call = reads["viewport"]
    # Append the preview and export to the same session so their literal revisions apply.
    created, persisted, initial, edited, validation, pick, saved, view, plan, after = batch(
        executable, project, [*calls, preview, export, pick_call], write=True)
    check(created, {"project": {"name": "Brook", "tile_size": 32}}, "project_create")
    check(persisted, {"scene": "scenes/main.scene.json", "revision": "0"}, "project_history")
    check(initial, {"revision": "0"}, "scene_properties")
    check(edited, {"revision": "1", "dry_run": False}, "transaction_apply")
    check(validation, {"total": 0, "problems": []}, "scene_validate")
    check(pick, expected, "viewport")
    check(saved, {"revision": "1", "dirty": False}, "scene_save")
    check(view, {"projection": "orthogonal", "game_projection": "isometric_2_to_1",
                 "view_revision": pick["view_revision"]}, "preview")
    check(after, pick, "viewport after preview")
    check(plan, {"target": "web", "dry_run": True, "entities": 1, "tile_layers": 2}, "scene_export")
    if "PATINA_WEB_PLAYER" in os.environ:
        check(plan, {"warnings": [], "ready": True}, "web player")
    if (project / "exports").exists():
        raise AssertionError("Export preview wrote an exports directory")

    properties, reopened, pip = batch(executable, project, [reads["scene_properties"], pick_call, actor])
    check(properties, {"properties": {"game_projection": "isometric_2_to_1"}}, "saved scene")
    check(reopened, expected, "reopened viewport")
    check(pip, {"prefab": "player.spawn", "components": {"engine.name": {"value": "Pip"}}}, "entity_get")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: verify_isometric_guide.py <patina-mcp>")
    with TemporaryDirectory() as directory:
        root = Path(directory) / "Brook"
        root.mkdir()
        verify(sys.argv[1], root)
    print("Isometric guide passed")
