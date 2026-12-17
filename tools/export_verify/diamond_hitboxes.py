"""Build the two Studio PNG collision cases through the SDK's MCP authoring path.

PATINA_WEB_PLAYER=target/web-dist/authored_scene PATINA_NATIVE_PLAYER=target/debug/examples/authored_scene \
  python3 -B tools/export_verify/diamond_hitboxes.py target/debug/patina-mcp target/diamond-png --native
Then run diamond_hitboxes.mjs on target/diamond-png for each browser backend.
"""
import argparse
import json
import os
import platform
import struct
import subprocess
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "distribution"))
from authored_smoke import HOST_DESKTOP_TARGETS, _run_batch

SOURCE = "sprites/flags/flags.sprite.json"
PICTURE = "sprites/flags/flags.png"


def flag_png():
    """The same opaque flag as engine_editor's diamond_tests/hitboxes.rs."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", 32, 64, 8, 6, 0, 0, 0)
    rows = (b"\0" + bytes([222, 47, 99, 255]) * 32) * 64
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
            + chunk(b"IEND", b""))


def author(mcp, project, starter, native):
    if project.exists():
        raise ValueError(f"Use a fresh proof directory. {project} already exists.")
    _run_batch(mcp, project, [
        ("project_create", dict(project=dict(name="Diamond flags", tile_size=32),
                                expected_revision="0", dry_run=False)),
        ("project_history", dict(expected_revision="1", operation="persist")),
    ])
    (project / "flags.png").write_bytes(flag_png())
    definition = dict(version=1, id="flags", name="Flags", layout=dict(kind="images"),
                      sources=[dict(id="flag", path=PICTURE)],
                      clips=[dict(id="default", name="Wave", frames=[dict(frame="flag", pivot=[16, 56])])])
    shape = dict(op="set_hitboxes", scope="clip", key="default",
                 rectangles=[dict(id=7, rect=[8, 48, 16, 16], sensor=False)])
    calls = [
        ("sprite_import_stage", dict(name="flags", paths=["flags.png"])),
        ("sprite_import_edit", dict(source=SOURCE, expected_revision="0", dry_run=False,
                                    edit=dict(op="replace", definition=definition))),
        ("sprite_import_edit", dict(source=SOURCE, expected_revision="1", dry_run=False, edit=shape)),
        ("sprite_import_history", dict(source=SOURCE, expected_revision="2", operation="persist")),
    ]
    edits = [dict(op="scene.property.set", field="game_projection", value="isometric_2_to_1")]
    edits += [dict(op="tile.paint", layer="Ground", cell=[x, y], tile=1)
              for y in range(-2, 2) for x in range(-2, 2)]
    if starter:
        edits.append(dict(op="entity.spawn", name="Pip", prefab="player.spawn", position=[0, 0]))
        positions = [[64, -16], [48, -32]]
    else:
        edits += [dict(op="tile.paint", layer="Collision", cell=cell, tile=1)
                  for cell in [[1, 0], [1, -1], [1, -2], [0, -2]]]
        positions = [[0, 0]]
    calls.append(("transaction_apply", dict(expected_revision="0", label="Set diamond corner",
                                            dry_run=False, edits=edits)))
    for revision, position in enumerate(positions, 1):
        calls.append(("sprite_place", dict(source=SOURCE, sheet="merged", clip="default",
                                           position=position, dry_run=False, expected_revision=str(revision))))
    revision = str(1 + len(positions))
    calls += [("scene_save", dict(expected_revision=revision)),
              ("scene_export", dict(expected_revision=revision, target="web"))]
    web = project / _run_batch(mcp, project, calls)[-1]["directory"]
    assert (web / "assets" / PICTURE).read_bytes() == flag_png()
    if native:
        target = HOST_DESKTOP_TARGETS[platform.system()]
        receipt, = _run_batch(mcp, project, [("scene_export", dict(expected_revision="0", target=target))])
        binary = project / receipt["entry"]
        if target == "macos":
            binary, = (binary / "Contents" / "MacOS").iterdir()
        # Right is already held on the very first simulation tick. Both walls
        # must still block after a second, longer run from the same spawn.
        for ticks in [48, 96]:
            result = subprocess.run([binary, "--smoke-ticks", str(ticks), "--smoke-move", "1,0"],
                                    capture_output=True, text=True, timeout=30)
            if result.returncode:
                raise RuntimeError(f"{project.name} ({ticks} ticks) failed: {result.stdout} {result.stderr}")
            line, = [line for line in result.stdout.splitlines() if line.startswith("PATINA_AUTHORED_SCENE_READY ")]
            fields = dict(item.split("=", 1) for item in line.split()[1:])
            assert fields["actors"] == ("3" if starter else "1"), line
            assert fields["hitboxes"] == str(len(positions)), line
            assert fields["player"] == ("32,-32" if starter else "24,-24"), line
            print(project.name, ticks, line)
    return str(web.relative_to(project.parent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mcp", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", action="store_true", help="also export and check the native player")
    args = parser.parse_args()
    for key in ("PATINA_WEB_PLAYER", "PATINA_NATIVE_PLAYER"):
        if key in os.environ:
            os.environ[key] = str(Path(os.environ[key]).resolve())
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    exports = {name: author(args.mcp.resolve(), out / name, name == "obstacle", args.native)
               for name in ("actor", "obstacle")}
    (out / "web.json").write_text(json.dumps(exports) + "\n", encoding="utf-8")
