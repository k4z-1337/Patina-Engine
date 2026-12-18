"""Measure the two unchanged Preview 2 projects in actual Linux and web exports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "testdata/upgrade/preview2"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def verify_exports(project, output, receipts, native_player, web_player):
    if set(receipts) != {"linux", "web"}:
        raise ValueError(f"Missing export target in {receipts}")
    for target, receipt in receipts.items():
        if receipt["directory"] != f"exports/{target}-{receipt['sha256']}":
            raise ValueError("Unexpected destination")
        directory = project / receipt["directory"]
        files = inventory(directory)
        digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if receipt["files"] != files or digest != receipt["sha256"]:
            raise ValueError(f"{target} receipt does not match the files on disk")
        entry = Path(receipt["entry"]).relative_to(receipt["directory"])
        if entry.as_posix() not in files:
            raise ValueError("Missing entry point")
        if target == "web":
            if files["authored_scene_bg.wasm"] != sha(web_player / "authored_scene_bg.wasm"):
                raise ValueError("Mismatched web player")
        elif files[entry.as_posix()] != sha(native_player):
            raise ValueError("Mismatched Linux player")
        shutil.copytree(directory, output / target)
    if inventory(output / "web/assets") != inventory(output / "linux/assets"):
        raise ValueError("Desktop and browser payloads differ")
    (output / "receipts.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")


def run(args, starter, env, mcp, studio, native_player, web_player):
    output = args.output / starter
    output.mkdir()
    source = BASE / starter
    originals = inventory(source)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        project = Path(tmp) / starter
        shutil.copytree(source, project)
        if starter == "Meadowbrook":
            replay = subprocess.run([studio, "--project", project, "--verify-replay",
                                     ROOT / "tools/distribution/replay"],
                                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    cwd=tmp, env=env, timeout=120, check=True)
            (output / "replay.log").write_text(replay.stdout, encoding="utf-8")
        batch = [{"name": "scene_export", "arguments": {"expected_revision": "0", "target": target}}
                 for target in ("web", "linux")]

        def export():
            result = subprocess.check_output([mcp, "--batch", "--project", project, "--write"],
                                             input=json.dumps(batch), cwd=tmp, env=env, timeout=120, text=True)
            return {item["target"]: item for item in json.loads(result)}

        receipts = export()
        if export() != receipts:
            raise ValueError("Export receipts changed on a second export")
        verify_exports(project, output, receipts, native_player, web_player)
        for name, digest in originals.items():
            if sha(project / name) != digest:
                raise ValueError(f"Export changed {name}")
    # Run only the relocated copies after the temporary project is gone.
    subprocess.run(["node", ROOT / "tools/storage_verify/measure.mjs", output, starter],
                   cwd=output, env=env, check=True, timeout=360)
    if inventory(source) != originals:
        raise ValueError(f"Frozen input changed in {source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh folder for receipts, games and screenshots")
    parser.add_argument("--bundle", type=Path, help="verified Linux download instead of the local debug build")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if platform.system() != "Linux" or not args.output.is_relative_to((ROOT / "target").resolve()):
        parser.error("Run on Linux with a new output directory under target/")
    args.output.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PATINA_WEB_PLAYER", "PATINA_NATIVE_PLAYER"))}
    if args.bundle:
        bundle = args.bundle.resolve()
        mcp, studio = bundle / "tools/patina-mcp", bundle / "patina-studio"
        native_player, web_player = bundle / "player/patina-player", bundle / "player"
    else:
        mcp, studio = ROOT / "target/debug/patina-mcp", ROOT / "target/debug/patina-studio"
        native_player = ROOT / "target/debug/examples/authored_scene"
        web_player = ROOT / "target/web-dist/authored_scene"
        env.update(PATINA_NATIVE_PLAYER=str(native_player), PATINA_WEB_PLAYER=str(web_player))
    for starter in ["Meadowbrook", "FireflyCrossing"]:
        run(args, starter, env, mcp, studio, native_player, web_player)


if __name__ == "__main__":
    main()
