#!/usr/bin/env python3
"""Pre-v4 2D export goldens (3D-1 C4.0): the Preview 2 maps, exported and played before the
scene format bump, must export and play the same afterwards.

    PATINA_NATIVE_PLAYER=<authored_scene> pre_v4_goldens.py <patina-mcp> <work> [--write]

For each Preview 2 fixture this copies it to <work>, exports it with `scene_export` (linux)
through `patina-mcp --batch`, runs the exported game headless (`--smoke-ticks`, no window, GPU
or audio), then compares the game's `assets/scene.json` and its PATINA_AUTHORED_SCENE_READY,
PATINA_SCRIPTED and PATINA_DIALOGUE lines with testdata/export_goldens/pre_v4. Only
`scene.schema_version` may differ from a golden, and only as 3 -> the current version. The
fixtures themselves must not change.

`--write` makes the goldens and SOURCE.md. It refuses a tree with tracked changes, exports and
plays each fixture twice, and writes nothing unless both runs agree. The pins are exact on Linux
x86_64 only; elsewhere the tool refuses.

Cargo's `cargo test --workspace` checks the scene.json goldens too
(crates/engine_sprite/tests/pre_v4_export_goldens.rs). The played lines are checked only here,
by the local gate of the slice that bumps the scene format.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "testdata/upgrade/preview2"
GOLDENS = ROOT / "testdata/export_goldens/pre_v4"
DOCUMENT_RS = ROOT / "crates/engine_scene/src/document.rs"
STORAGE_EXPORT_RS = ROOT / "crates/engine_sprite/tests/storage_export.rs"
PRE_V4_SCHEMA = 3
# The flags the release bundle check plays each map with (tools/distribution/bundle.py).
RUNS = {
    "Meadowbrook": ["--smoke-ticks", "115", "--smoke-move", "-11,-6",
                    "--smoke-interact", "--smoke-interact"],
    "FireflyCrossing": ["--smoke-ticks", "180", "--smoke-move", "1,0"],
}
# One file of lines per kind, in the order the game printed them.
KINDS = {
    "AUTHORED_SCENE_READY": "ready.txt",
    "SCRIPTED": "scripted.txt",
    "DIALOGUE": "dialogue.txt",
}
LINE = re.compile(r"^PATINA_(AUTHORED_SCENE_READY|SCRIPTED|DIALOGUE) ")
PLAYER_FEATURES = ("scene aseprite-native sprite-import input tilemap animator script text "
                   "materials accessibility")
PLAYER_TIMEOUT_S = 120
EXPORT_TIMEOUT_S = 300


class Refused(Exception):
    """A check that failed, in words for the person running the tool."""


def smoke_lines(stdout):
    """The game's golden lines by kind, in printed order; other output is dropped."""
    out = {kind: [] for kind in KINDS}
    for line in stdout.splitlines():
        match = LINE.match(line)
        if match:
            out[match[1]].append(line)
    return out


def lines_text(lines):
    return "".join(f"{line}\n" for line in lines)


def first_difference(golden, actual, pointer=""):
    """The JSON pointer of the first place `actual` differs from `golden`, or None. Numbers
    must match in kind as well as value, so 1 and 1.0 differ."""
    if type(golden) is not type(actual):
        return pointer or "/"
    if isinstance(golden, dict):
        for key in sorted(set(golden) | set(actual)):
            where = f"{pointer}/{key.replace('~', '~0').replace('/', '~1')}"
            if key not in golden or key not in actual:
                return where
            found = first_difference(golden[key], actual[key], where)
            if found:
                return found
        return None
    if isinstance(golden, list):
        for index, (g, a) in enumerate(zip(golden, actual)):
            found = first_difference(g, a, f"{pointer}/{index}")
            if found:
                return found
        if len(golden) != len(actual):
            return f"{pointer}/{min(len(golden), len(actual))}"
        return None
    return None if golden == actual else (pointer or "/")


def compare_scene(golden_bytes, actual_bytes, current_schema):
    """None if the exported game's scene.json is the golden but for the scene's
    schema_version (3 in the golden, the current version in the export); else why not.
    Byte-for-byte equality is checked by the Rust test, which writes JSON as the export does."""
    golden = json.loads(golden_bytes)
    actual = json.loads(actual_bytes)
    if golden["scene"].get("schema_version") != PRE_V4_SCHEMA:
        return f"the golden's scene.schema_version is not {PRE_V4_SCHEMA}"
    if actual["scene"].get("schema_version") != current_schema:
        return (f"the export's scene.schema_version is {actual['scene'].get('schema_version')!r}, "
                f"not the current {current_schema}")
    actual["scene"]["schema_version"] = PRE_V4_SCHEMA
    where = first_difference(golden, actual)
    return None if where is None else f"scene.json differs from the golden at {where}"


def current_schema_version():
    found = re.search(r"pub const SCENE_SCHEMA_VERSION: u32 = (\d+);",
                      DOCUMENT_RS.read_text(encoding="utf-8"))
    if not found:
        raise Refused(f"cannot find SCENE_SCHEMA_VERSION in {DOCUMENT_RS}")
    return int(found[1])


def tree_hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def export(mcp, project, scene):
    calls = [{"name": "scene_export", "arguments": {"target": "linux", "expected_revision": "0"}}]
    run = subprocess.run([mcp, "--batch", "--project", str(project), "--scene", scene, "--write"],
                         input=json.dumps(calls), text=True, capture_output=True,
                         timeout=EXPORT_TIMEOUT_S, check=False)
    if run.returncode != 0:
        raise Refused(f"scene_export of {project.name} failed: {run.stderr.strip()}")
    receipt = json.loads(run.stdout)[-1]
    if "directory" not in receipt or "entry" not in receipt:
        raise Refused(f"scene_export of {project.name} gave no receipt: {run.stdout.strip()}")
    return receipt


def play(binary, flags, cwd):
    run = subprocess.run([str(binary), *flags], cwd=cwd, text=True, capture_output=True,
                         timeout=PLAYER_TIMEOUT_S, check=False)
    if run.returncode != 0:
        raise Refused(f"{binary} {' '.join(flags)} exited {run.returncode}: {run.stderr.strip()}")
    return run.stdout


def export_and_play(mcp, work, name):
    """The fixture `name` exported from a fresh copy and played once: (scene.json, lines)."""
    source = FIXTURES / name
    before = tree_hashes(source)
    copy = work / name
    shutil.copytree(source, copy)
    project = json.loads((copy / "patina.project.json").read_text(encoding="utf-8"))
    receipt = export(mcp, copy, project["default_scene"])
    scene = (copy / receipt["directory"] / "assets/scene.json").read_bytes()
    lines = smoke_lines(play(copy / receipt["entry"], RUNS[name], copy / receipt["directory"]))
    if tree_hashes(source) != before:
        raise Refused(f"exporting {name} changed the fixture under {source}")
    return scene, lines


def require_linux_x86_64():
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise Refused("the pre-v4 goldens are exact on Linux x86_64 only "
                      f"(this is {sys.platform} {platform.machine()})")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], text=True, capture_output=True,
                          check=True).stdout.strip()


def require_clean_tree():
    golden_dir = GOLDENS.relative_to(ROOT).as_posix() + "/"
    changed = [line for line in git("status", "--porcelain", "--untracked-files=no").splitlines()
               if not line[3:].startswith(golden_dir)]
    if changed:
        raise Refused("--write needs a tree with no tracked changes outside "
                      f"{golden_dir}: {changed}")


def check(mcp, work):
    schema = current_schema_version()
    failures = []
    for name in RUNS:
        earlier = len(failures)
        scene, lines = export_and_play(mcp, work, name)
        golden = GOLDENS / name
        why = compare_scene((golden / "scene.json").read_bytes(), scene, schema)
        if why:
            failures.append(f"{name}: {why}")
        for kind, file in KINDS.items():
            want = (golden / file).read_text(encoding="utf-8").splitlines()
            if lines[kind] != want:
                failures.append(f"{name}: PATINA_{kind} lines {lines[kind]} != golden {want}")
        print(f"{name}: {'differs from' if len(failures) > earlier else 'matches'} "
              "the pre-v4 goldens")
    if failures:
        raise Refused("\n".join(failures))


def source_md(commit, rustc, results):
    fixture_rows = []
    for name in RUNS:
        for rel, digest in tree_hashes(FIXTURES / name).items():
            fixture_rows.append(f"| `{name}/{rel}` | `{digest}` |")
    golden_rows = []
    for name, (scene, _) in results.items():
        golden_rows.append(f"| `{name}/scene.json` | `{hashlib.sha256(scene).hexdigest()}` |")
    runs = "\n".join(
        f"  - {name}: `<exported game> {' '.join(flags)}`, run in the export directory."
        for name, flags in RUNS.items())
    return f"""# Pre-v4 2D export goldens

Generated by `tools/export_verify/pre_v4_goldens.py --write` from commit `{commit}`, with no
tracked changes. Do not edit these files by hand.

## What they pin

Each Preview 2 fixture under `testdata/upgrade/preview2/` is exported with `scene_export`
(target `linux`) through `patina-mcp --batch --write`, and the exported game is played headless.
`scene.json` is the export's `assets/scene.json`. `ready.txt`, `scripted.txt` and
`dialogue.txt` are the game's `PATINA_AUTHORED_SCENE_READY`, `PATINA_SCRIPTED` and
`PATINA_DIALOGUE` lines, in printed order. An empty file means the game printed none.

After the scene format bump (3D-1 S2), the same version-3 fixtures must still export and play
identically. Only `scene.schema_version` may differ, and only as 3 in the golden against the
current version in the export.

## Scope

- **Platform.** The exact pins hold on **Linux x86_64 only**, the platform they were generated
  on. macOS, Windows and aarch64 are not pinned. The tool refuses to check or write elsewhere.
- **Played lines.** `cargo test --workspace` checks `scene.json`
  (`crates/engine_sprite/tests/pre_v4_export_goldens.rs`). Hosted CI does not check the played
  lines. Checking them is a local-gate duty of the slice that bumps the scene format.
- **Headless.** The goldens do not cover windowed or browser play.
- **Re-pinning.** Until the bump lands, a deliberate re-pin is allowed: run `--write` again
  from a clean tree and commit it with the reason. After the bump the set is frozen. It then
  means "a version-3 fixture exports as version 4 modulo schema_version".
- **Additive bump.** The bump must keep version 4 additive for 2D, so these goldens hold.

## How they were made

- Compiler: `{rustc}`.
- Host: Linux x86_64.
- `patina-mcp`: `cargo build --locked -p engine_mcp --bin patina-mcp`.
- Player (`PATINA_NATIVE_PLAYER`):
  `cargo build --locked -p engine --example authored_scene --features "{PLAYER_FEATURES}"`.
- Export: `patina-mcp --batch --project <copy> --scene <default_scene> --write`, with
  `[{{"name":"scene_export","arguments":{{"target":"linux","expected_revision":"0"}}}}]` on stdin.
- Play:
{runs}
- Each fixture was exported and played twice from fresh copies. Both runs gave identical bytes
  and lines.

## Golden SHA-256

These equal the `assets/scene.json` pins in `crates/engine_sprite/tests/storage_export.rs` at
`{commit[:8]}`.

| File | SHA-256 |
| --- | --- |
{chr(10).join(golden_rows)}

## Fixture SHA-256

| File | SHA-256 |
| --- | --- |
{chr(10).join(fixture_rows)}
"""


def write(mcp, work):
    require_clean_tree()
    schema = current_schema_version()
    if schema != PRE_V4_SCHEMA:
        raise Refused(f"the scene format is already version {schema}; "
                      "pre-v4 goldens can only be made before the bump")
    runs = []
    for attempt in range(2):
        here = work / f"run{attempt + 1}"
        here.mkdir()
        runs.append({name: export_and_play(mcp, here, name) for name in RUNS})
    if runs[0] != runs[1]:
        differ = [name for name in RUNS if runs[0][name] != runs[1][name]]
        raise Refused(f"two runs disagree for {differ}; nothing was written")
    pins = STORAGE_EXPORT_RS.read_text(encoding="utf-8")
    for name, (scene, _) in runs[0].items():
        digest = hashlib.sha256(scene).hexdigest()
        if f'"{digest}"' not in pins:
            raise Refused(f"{name}'s scene.json ({digest}) is not pinned in {STORAGE_EXPORT_RS}; "
                          "nothing was written")
    commit = git("rev-parse", "HEAD")
    try:
        rustc = subprocess.run(["rustc", "-V"], text=True, capture_output=True,
                               check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise Refused(f"cannot read the compiler version for SOURCE.md: {error}") from error
    for name, (scene, lines) in runs[0].items():
        golden = GOLDENS / name
        golden.mkdir(parents=True, exist_ok=True)
        (golden / "scene.json").write_bytes(scene)
        for kind, file in KINDS.items():
            (golden / file).write_text(lines_text(lines[kind]), encoding="utf-8")
        print(f"{name}: wrote {golden.relative_to(ROOT)}")
    (GOLDENS / "SOURCE.md").write_text(
        source_md(commit, rustc, runs[0]), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mcp", help="the patina-mcp binary")
    parser.add_argument("work", help="a new or empty directory for the copies and exports")
    parser.add_argument("--write", action="store_true",
                        help="make the goldens and SOURCE.md (before the scene format bump)")
    args = parser.parse_args()
    try:
        require_linux_x86_64()
        player = os.environ.get("PATINA_NATIVE_PLAYER")
        if not player or not Path(player).is_file():
            raise Refused("set PATINA_NATIVE_PLAYER to the built authored_scene player")
        work = Path(args.work).resolve()
        if work.exists() and any(work.iterdir()):
            raise Refused(f"{work} is not empty")
        work.mkdir(parents=True, exist_ok=True)
        mcp = str(Path(args.mcp).resolve())
        if args.write:
            write(mcp, work)
        else:
            check(mcp, work)
    except Refused as refused:
        sys.exit(f"pre-v4 goldens: {refused}")


if __name__ == "__main__":
    main()
