"""Review real source art, then prove that Play drew it with the declared pivot."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import zlib

from client import require
from play import PLAY, record, verify_strip

ROOT = Path(__file__).resolve().parents[2]


def stage(client, out):
    # The guide is an executable example. Only original input artwork and its
    # license come from the filesystem. All asset edits go through the bus.
    guide = (ROOT / "docs/sprite-import.md").read_text(encoding="utf-8")
    example = guide.split("## Check a sprite against an art brief", 1)[1].split("```json", 1)[1]
    request = json.loads(example.split("```", 1)[0])
    for filename in [*request["paths"], "LICENSE"]:
        shutil.copyfile(ROOT / "testdata/aseprite" / filename, client.project / filename)
    bad = deepcopy(request)
    bad["manifest"]["images"][0]["sha256"] = "0" * 64
    issue = client.call("sprite_import_stage", bad, failure="art_identity_mismatch")
    require(not issue["mutated"] and issue["path"] == "manifest.images[0].sha256",
            "invalid identity must be rejected before staging")
    source = client.call("sprite_import_stage", request, png=out / "contact.png")
    art = source["art_review"]
    require(art["manifest"] == request["manifest"], "manifest changed")
    require(art["contact_sheet"]["frames"][0]["pivot"] == [8, 16], "pivot changed")
    path = source["source"]
    preview, applied = client.preview_apply("sprite_import_edit", {
        "source": path, "expected_revision": source["revision"], "manifest": request["manifest"],
        "expected_source_digest": source["preview"]["source_digest"],
        "edit": {"op": "replace", "definition": source["definition"]},
    })
    client.call("sprite_import_history", {"source": path, "operation": "persist",
                                           "expected_revision": applied["revision"]})
    fresh = client.call("sprite_reimport", {"source": path, "manifest": request["manifest"]})
    for result in (preview, applied, fresh):
        require(result["art_review"]["contact_sheet"] == art["contact_sheet"],
                "art changed between review and persistence")
    record(out / "art.json", {"rejected": issue, "accepted": art})
    return path


def place_and_check(client, goal, source, backend, out):
    preview, placed = client.preview_apply("sprite_place", {
        "source": source, "sheet": "merged", "clip": "default", "position": [32, 24],
        "expected_revision": client.revision(),
    })
    require(placed["entity"] == preview["entity"], "placement changed after preview")
    client.save()
    # Imported sprite runtime state is outside the starter restore contract.
    # Play the entire route with the prop before undoing placement for the slot test.
    journey = deepcopy(goal["journey"])
    journey["steps"] = [s for s in journey["steps"] if s["op"] not in ("save", "close", "reopen")]
    journey["entity"] = placed["entity"]
    run = client.call(PLAY, {"expected_revision": client.revision(), "journey": journey},
                      png=out / "placed.png")
    require(run["passed"] and run["complete"], "the placed art interrupted play")
    verify_strip(run, journey["captures"], backend)
    start = run["frames"][0]
    actor, = [e for e in start["entities"] if e["id"] == placed["entity"]]
    require(actor["enabled"] and actor["anchor_in_crop"] and actor["xy"] == [32, 24],
            "missing sprite at the requested position")
    record(out / "placed.json", run)
    client.call("undo", {"expected_revision": client.revision()})
    client.save()
    return actor["image_px"]


def rgba_rows(path, width, height):
    """Read just the known, non-interlaced RGBA8 tool output with the Python standard library."""
    data = path.read_bytes()
    require(data[24:29] == bytes([8, 6, 0, 0, 0]), f"expected RGBA8 output in {path}")
    require(int.from_bytes(data[16:20], "big") == width and int.from_bytes(data[20:24], "big") == height,
            f"unexpected image size in {path}")
    payload = bytearray()
    start = 8
    while start < len(data):
        count = int.from_bytes(data[start:start+4], "big")
        chunk = data[start+4:start+8+count]
        crc = data[start+8+count:start+12+count]
        require(zlib.crc32(chunk).to_bytes(4, "big") == crc, f"bad PNG checksum in {path}")
        if chunk[:4] == b"IDAT":
            payload.extend(chunk[4:])
        start += 12 + count
    stride = 4 * width
    expected = height * (stride + 1)
    decoder = zlib.decompressobj()
    data = decoder.decompress(payload, expected + 1)
    require(decoder.eof and len(data) == expected, f"wrong PNG payload in {path}")
    last = bytearray(stride)
    for start in range(0, expected, stride + 1):
        mode = data[start]
        require(mode <= 4, "unknown PNG row filter")
        row = bytearray(data[start+1:start+1+stride])
        # Only compare the first frame in a horizontal strip. None of the
        # PNG predictors use bytes to the right of the current sample.
        for i in range(min(stride, 4 * 640)):
            a, b, c = (row[i-4] if i >= 4 else 0), last[i], (last[i-4] if i >= 4 else 0)
            if mode == 4:
                p = a + b - c
                da, db, dc = abs(p - a), abs(p - b), abs(p - c)
                predictor = a if da <= db and da <= dc else (b if db <= dc else c)
            else:
                predictor = (0, a, b, (a + b) // 2)[mode]
            row[i] = (row[i] + predictor) % 256
        yield bytes(row[:4*640])
        last = row


def compare_art(out, anchor, plain):
    """At tick zero, match the 43 visible pixels and every transparent opening."""
    contact = list(rgba_rows(out / "contact.png", 16, 16))
    digest = json.loads((out / "art.json").read_text(encoding="utf-8"))["accepted"]["contact_sheet"]
    require(hashlib.sha256(b"".join(contact)).hexdigest() == digest["rgba_sha256"], "sheet mismatch")
    require(anchor == [480, 164], f"unexpected anchor {anchor}")
    changed = 0
    background = rgba_rows(out / plain, 2560, 360)
    placed = rgba_rows(out / "placed.png", 2560, 360)
    for y, (before, actual) in enumerate(zip(background, placed, strict=True)):
        expected = bytearray(before)
        # 2x nearest-neighbour display. Pivot (8, 16) in the underlying artwork.
        if 132 <= y < 164:
            src = contact[(y - 132) // 2]
            for x in range(16):
                rgba = src[4*x:4*x+4]
                if rgba[3]:
                    offset = (464 + 2*x) * 4
                    expected[offset:offset+8] = rgba * 2
                    changed += 2
        require(actual == expected, f"placed sprite or background differs on row {y}")
    require(changed == 172, "expected exactly 43 scaled texels")
    print("  Contact sheet and game match all 172 visible display pixels and transparent gaps.")
