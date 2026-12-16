import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile


CLI = Path(__file__).with_name("release_bundle.py").resolve()
MANIFEST = "patina.release.json"
ASSET = "assets/café/雪.png"
PAYLOAD = {
    "index.html": b"<!doctype html>\r\n<title>Meadow</title>\r\n",
    "game.wasm": b"\x00asm\x01\x00\x00\x00",
    ASSET: bytes(range(256)),
}


class ReleaseBundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.root = self.work / "input"
        self.bundle = self.work / "meadow.zip"
        self.write_input(self.root, PAYLOAD, 1_700_000_000)

    @staticmethod
    def write_input(root, names, mtime):
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(PAYLOAD[name])
            os.utime(path, (mtime, mtime))

    def run_cli(self, *args, success=True):
        result = subprocess.run(
            [sys.executable, str(CLI), *map(str, args)],
            cwd=self.work,
            capture_output=True,
            timeout=20,
        )
        message = (result.stdout + result.stderr).decode("utf-8", errors="replace")
        if success:
            self.assertEqual(result.returncode, 0, message)
        else:
            self.assertNotEqual(result.returncode, 0, message)

    def pack(self, root=None, output=None, entry="index.html", success=True):
        self.run_cli(
            "pack", "--root", root or self.root, "--game-id", "meadow",
            "--version", "1.0.0", "--entry", entry, "--output", output or self.bundle,
            success=success,
        )

    def verify_unchanged(self, path, *options, success=True):
        before = path.read_bytes()
        self.run_cli("verify", path, *options, success=success)
        self.assertEqual(path.read_bytes(), before)

    def test_reproducible_archive_and_exact_unicode_payload(self):
        self.pack()
        other_root = self.work / "different creation order"
        other_bundle = self.work / "second.zip"
        self.write_input(other_root, reversed(PAYLOAD), 1_750_000_000)
        self.pack(other_root, other_bundle)
        self.assertEqual(self.bundle.read_bytes(), other_bundle.read_bytes())
        self.verify_unchanged(self.bundle)

        with ZipFile(self.bundle) as archive:
            self.assertCountEqual(archive.namelist(), [MANIFEST, *("web/" + n for n in PAYLOAD)])
            manifest = json.loads(archive.read(MANIFEST))
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["game_id"], "meadow")
            self.assertEqual(manifest["version"], "1.0.0")
            self.assertEqual(len(manifest["targets"]), 1)
            target = manifest["targets"][0]
            self.assertEqual((target["kind"], target["entry"]), ("web", "index.html"))
            expected = []
            for path, data in PAYLOAD.items():
                self.assertEqual(archive.read("web/" + path), data)
                expected.append({"path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            self.assertCountEqual(target["files"], expected)

    def test_identical_retry_and_conflicting_output(self):
        self.pack()
        original = self.bundle.read_bytes()
        self.pack()
        self.assertEqual(self.bundle.read_bytes(), original)
        (self.root / "game.wasm").write_bytes(b"changed source")
        self.pack(success=False)
        self.assertEqual(self.bundle.read_bytes(), original)

        (self.root / "game.wasm").write_bytes(PAYLOAD["game.wasm"])
        self.bundle.write_bytes(b"existing output owned by caller")
        self.pack(success=False)
        self.assertEqual(self.bundle.read_bytes(), b"existing output owned by caller")

    def test_expected_digest_identifies_a_specific_release_build(self):
        self.pack()
        original_digest = hashlib.sha256(self.bundle.read_bytes()).hexdigest()
        self.verify_unchanged(self.bundle, "--expected-sha256", original_digest)

        (self.root / "index.html").write_bytes(b"<title>Meadow Garden</title>")
        next_build = self.work / "next-build.zip"
        self.pack(output=next_build)
        self.verify_unchanged(next_build)
        self.verify_unchanged(next_build, "--expected-sha256", original_digest, success=False)
        new_digest = hashlib.sha256(next_build.read_bytes()).hexdigest()
        self.verify_unchanged(next_build, "--expected-sha256", new_digest)

    def test_output_inside_input_is_refused_and_writes_nothing(self):
        # A bundle written into its own input would be packed into the next release.
        cases = [(self.root, self.root / "meadow.zip"),
                 (self.root, self.root / "assets" / "meadow.zip")]
        if os.name != "nt":
            # A link to the input is refused as well: links are never followed.
            alias = self.work / "alias"
            alias.symlink_to(self.root, target_is_directory=True)
            cases += [(self.root, alias / "meadow.zip"), (alias, self.root / "meadow.zip")]
        before = sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        for root, output in cases:
            with self.subTest(root=root.name, output=output.relative_to(self.work)):
                self.pack(root=root, output=output, success=False)
                self.assertEqual(sorted(p.relative_to(self.root) for p in self.root.rglob("*")), before)

    def test_entry_must_exist_inside_input(self):
        outside = self.work / "outside.html"
        outside.write_bytes(b"external")
        for entry in ("missing.html", "../outside.html", str(outside)):
            with self.subTest(entry=entry):
                self.pack(entry=entry, success=False)
                self.assertFalse(self.bundle.exists())
                self.assertEqual(outside.read_bytes(), b"external")

    def test_entry_link_cannot_import_a_file_outside_input(self):
        external_dir = self.work / "external"
        external_dir.mkdir()
        outside = external_dir / "outside.html"
        outside.write_bytes(b"external")
        if os.name == "nt":
            # Directory junctions work on Windows without symbolic-link privileges.
            subprocess.run(
                ["cmd.exe", "/d", "/c", "mklink", "/J", r"input\linked", "external"],
                cwd=self.work, check=True, capture_output=True, timeout=20,
            )
        else:
            (self.root / "linked").symlink_to(external_dir, target_is_directory=True)
        self.pack(entry="linked/outside.html", success=False)
        self.assertFalse(self.bundle.exists())
        self.assertEqual(outside.read_bytes(), b"external")

    def test_verify_rejects_extra_missing_and_changed_payloads(self):
        self.pack()
        with ZipFile(self.bundle) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        for case in ("extra", "missing", "changed", "missing entry", "escaped member"):
            with self.subTest(case=case):
                changed = members.copy()
                if case == "extra":
                    changed["web/undeclared.js"] = b"extra"
                elif case == "missing":
                    del changed["web/" + ASSET]
                elif case == "changed":
                    # Same length and valid ZIP CRC; only the manifest hash distinguishes it.
                    changed["web/" + ASSET] = PAYLOAD[ASSET][::-1]
                elif case == "missing entry":
                    manifest = json.loads(changed[MANIFEST])
                    manifest["targets"][0]["entry"] = "missing.html"
                    changed[MANIFEST] = json.dumps(manifest).encode()
                else:
                    # Include a matching manifest record so set equality alone cannot validate this path.
                    manifest = json.loads(changed[MANIFEST])
                    record = next(file for file in manifest["targets"][0]["files"] if file["path"] == ASSET)
                    record["path"] = "../outside.png"
                    changed[MANIFEST] = json.dumps(manifest).encode()
                    changed["web/../outside.png"] = changed.pop("web/" + ASSET)
                bad = self.work / (case + ".zip")
                with ZipFile(bad, "w") as archive:
                    for name, data in changed.items():
                        archive.writestr(name, data)
                self.verify_unchanged(bad, success=False)


if __name__ == "__main__":
    unittest.main()
