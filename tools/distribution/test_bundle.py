import json
import os
import plistlib
import re
import shlex
import tarfile
import tempfile
import zipfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import bundle
from bundle import check_archive, version_notes


def broken_sdk_links(sdk):
    """Check the installed Markdown, including workspace members and whole copied trees."""
    sdk = sdk.resolve()
    pages = {}
    headings = {}
    for source in sorted(sdk.rglob("*")):
        if source.suffix.lower() not in {".md", ".markdown"} or not source.is_file():
            continue
        text = source.read_text(encoding="utf-8")
        # Fenced examples are neither navigation nor headings.
        pages[source] = re.sub(r"(?ms)^ {0,3}(```+|~~~+)[^\n]*\n.*?^ {0,3}\1[ \t]*$", "", text)
        # The SDK uses ATX headings for cross-document fragments.
        headings[source] = {
            re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            for title in re.findall(r"(?m)^ {0,3}#{1,6}[ \t]+(.+)$", pages[source])
        }

    for source, text in pages.items():
        # Inline links, images and reference definitions. Leave footnotes alone.
        for match in re.finditer(r"`[^`\n]*`|\]\(([^)\n]+)\)|^ {0,3}\[(?!\^)[^\]\n]+\]:[ \t]+(\S+)", text, re.M):
            link = match[1] or match[2]
            if not link:  # inline code
                continue
            url = urlsplit(link.removeprefix("<").removesuffix(">"))
            if url.scheme or url.netloc or not url.path:
                continue
            target = (source.parent / unquote(url.path)).resolve()
            if not target.is_relative_to(sdk) or not target.exists():
                yield source.relative_to(sdk).as_posix(), link
            elif url.fragment and target in headings and unquote(url.fragment) not in headings[target]:
                yield source.relative_to(sdk).as_posix(), link


class ReleaseTests(unittest.TestCase):
    manifest = '[workspace.package]\nversion = "1.2.3"'
    changelog = "# Changes\n## [Unreleased]\nPreview changes\n## [1.2.3] - Today\nStable notes\n## [1.2.2]\nOld\n"

    def test_uses_versioned_notes_or_prerelease_changes(self):
        self.assertEqual("Stable notes\n", version_notes("v1.2.3", self.manifest, self.changelog))
        self.assertEqual("Preview changes\n", version_notes("v1.2.3-rc.1", self.manifest, self.changelog))
        named = self.changelog.replace("[Unreleased]", "[1.2.3-rc.1]")
        self.assertEqual("Preview changes\n", version_notes("v1.2.3-rc.1", self.manifest, named))

    def test_rejects_version_mismatch_invalid_tags_and_missing_notes(self):
        for tag in ["v1.2.4", "v1.2.03", "1.2.3", "v1.2.3-rc.01", "v1.2.3-", "v1.2.3/evil", "v1.2.3-.."]:
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                version_notes(tag, self.manifest, self.changelog)
        with self.assertRaisesRegex(ValueError, "missing release notes"):
            version_notes("v1.2.3", self.manifest, self.changelog.replace("[1.2.3]", "[1.2.0]"))

    def test_checksum_includes_exact_archive_and_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "archive.zip"
            archive.write_bytes(b"abc")
            sidecar = archive.with_suffix(".zip.sha256")
            digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            sidecar.write_text(f"{digest}  archive.zip\n")
            check_archive(archive)
            sidecar.write_text(f"{digest}  other.zip\n")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check_archive(archive)
            sidecar.write_text(f"{digest}  archive.zip\n")
            archive.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check_archive(archive)

    def test_local_instructions_build_every_player_before_packing(self):
        guide = (bundle.HERE / "README.md").read_text(encoding="utf-8")
        instructions = guide.split("## Verify locally", 1)[1].split("bundle.py pack", 1)[0]
        native, web = set(), set()
        for line in instructions.splitlines():
            if not line.strip().startswith("cargo "):
                continue
            args = shlex.split(line)
            if "--example" not in args:
                continue
            example = args[args.index("--example") + 1]
            if args[1] == "build" and "--release" in args:
                native.add(example)
            if "web-build" in args and "--release" in args[args.index("web-build") + 1:]:
                web.add(example)
        for files in (bundle.PLAYER_FILES, bundle.DYNAMICS_PLAYER_FILES, bundle.DESTRUCTION_PLAYER_FILES):
            example = files[1].removesuffix(".js")
            for target, built in (("native", native), ("web", web)):
                with self.subTest(example=example, target=target):
                    self.assertIn(example, built)

    def test_quickstart_previews_the_starter_export_without_writes(self):
        guide = (bundle.HERE / "QUICKSTART.md").read_text(encoding="utf-8")
        batches = [json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", guide, re.S)]
        self.assertIn([bundle.STARTER_PREVIEW], batches)

    def test_sdk_includes_starter_files_used_by_workspace_tests(self):
        with tempfile.TemporaryDirectory() as temporary:
            sdk = Path(temporary) / "sdk"
            bundle.copy_sdk(sdk)
            for name in ("templates/Meadowbrook/patina.project.json",
                         "templates/Meadowbrook/behaviors/guide.pscript",
                         "templates/Meadowbrook/scenes/meadowbrook.scene.json",
                         "replay/session_journal.jsonl", "replay/starting_save_redacted.json",
                         "replay/comment.json", "replay/frame_clean.png", "replay/frame_annotated.png"):
                with self.subTest(name=name):
                    installed = sdk / "tools/distribution" / name
                    self.assertTrue(installed.is_file(), name)
                    self.assertEqual(installed.read_bytes(), (bundle.HERE / name).read_bytes())

    def test_download_includes_readme_guides_and_their_local_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            sdk = Path(temporary) / "sdk"
            bundle.copy_sdk(sdk)
            # QUICKSTART becomes README at the archive root, one level above the SDK.
            quickstart = (bundle.HERE / "QUICKSTART.md").read_text(encoding="utf-8")
            paths = re.findall(r"`(sdk/[^`]+\.md)`", quickstart)
            paths += re.findall(r"\]\((sdk/[^)]+)\)", quickstart)
            for path in paths:
                with self.subTest(guide="QUICKSTART.md", path=path):
                    self.assertTrue((sdk.parent / path.partition("#")[0]).is_file())
            # Preserve the original minimum contents check even for guides with no
            # inbound links. The link scan below discovers its own inputs on disk.
            for guide in ["README.md", "CONTRIBUTING.md", "STATUS.md", "ARCHITECTURE.md",
                          "docs/design/EDITOR_DESIGN.md", "docs/design/SCRIPTING_DESIGN.md",
                          "docs/design/NETWORKING_DESIGN.md"]:
                self.assertTrue((sdk / guide).is_file(), guide)
            for guide, link in broken_sdk_links(sdk):
                with self.subTest(guide=guide, link=link):
                    self.fail(f"Broken SDK link in {guide}: {link}")

    def test_sdk_links_include_unlisted_guides_and_cannot_escape_the_sdk(self):
        with tempfile.TemporaryDirectory() as temporary:
            sdk = Path(temporary) / "sdk"
            guide = sdk / "member" / "guide.md"
            guide.parent.mkdir(parents=True)
            (sdk.parent / "outside.md").touch()
            (sdk / "other.md").write_text("## A guide (part 1)\n", encoding="utf-8")
            guide.write_text(
                "[ok](../other.md#a-guide-part-1) [folder](../member) [here](#here)\n"
                "[web](https://example.org) [mail](mailto:someone@example.org)\n"
                "`[example](inline.md)`\n```md\n[example](fenced.md)\n```\n"
                "[omitted](missing.md) ![image](photo.png) [outside](../../outside.md)\n"
                "[typo](../other.md#missing) [more][extra]\n\n[extra]: missing-ref.md\n",
                encoding="utf-8")
            self.assertEqual(list(broken_sdk_links(sdk)), [
                ("member/guide.md", link) for link in
                ("missing.md", "photo.png", "../../outside.md", "../other.md#missing", "missing-ref.md")
            ])

    def test_notices_cover_native_and_web_players_exactly_once(self):
        # The version job runs before Cargo downloads the locked sources.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dest = root / "third-party"
            web = {"console_error_panic_hook", "console_log", "js-sys", "wasm-bindgen", "web-sys"}
            host = {"native-only"}
            shared = {"both"}
            for name in host | web | shared:
                (root / name).mkdir()
                (root / name / "LICENSE").write_text(name)

            def metadata(args, **kwargs):
                if args[0] == "rustc":
                    return "host: x86_64-unknown-linux-gnu\n"
                self.assertIn("--locked", args)
                features = args[args.index("--features") + 1].split(",")
                for feature in ("engine/scene", "engine/dynamic-physics", "engine/destruction-2d"):
                    self.assertIn(feature, features)
                target = args[args.index("--filter-platform") + 1]
                names = web if target == "wasm32-unknown-unknown" else host
                return json.dumps({"packages": [
                    {"id": name + "@1", "source": "registry", "name": name, "version": "1",
                     "manifest_path": str(root / name / "Cargo.toml"), "license": "MIT",
                     "repository": None} for name in sorted(names | shared)
                ]})

            with patch("bundle.subprocess.check_output", side_effect=metadata):
                bundle.copy_notices(dest)
            entries = json.loads((dest / "crates.json").read_text())
            self.assertCountEqual([p["crate"] for p in entries], [n + "-1" for n in host | web | shared])
            for name in host | web | shared:
                self.assertEqual(name, (dest / (name + "-1") / "LICENSE").read_text())

    def test_windows_zip_keeps_pre_1980_dependency_notices(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage = root / "patina"
            notice = stage / "third-party" / "example" / "LICENSE"
            notice.parent.mkdir(parents=True)
            notice.write_bytes(b"dependency notice")
            os.utime(notice, (86_400, 86_400))
            archive = bundle.archive_payload(stage, root, windows=True)
            with zipfile.ZipFile(archive) as output:
                entry = output.getinfo("patina/third-party/example/LICENSE")
                self.assertEqual(entry.date_time[:3], (1980, 1, 1))
                self.assertEqual(output.read(entry), notice.read_bytes())

    def test_archive_layout_and_incomplete_rebuild(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            binaries = work / "build"
            tag = "v1.2.3-preview.1"
            downloads = work / "downloads"
            suffix = ".exe" if os.name == "nt" else ""
            for source in bundle.TOOLS:
                file = binaries / (source + suffix)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(source)
            for example in ("authored_scene", "authored_scene_dynamics", "authored_scene_destruction"):
                native_player = binaries / ("examples/" + example + suffix)
                native_player.parent.mkdir(parents=True, exist_ok=True)
                native_player.write_text(example)
            for example, files in (("authored_scene", bundle.PLAYER_FILES),
                                   ("authored_scene_dynamics", bundle.DYNAMICS_PLAYER_FILES),
                                   ("authored_scene_destruction", bundle.DESTRUCTION_PLAYER_FILES)):
                player = binaries.parent / "web-dist" / example
                player.mkdir(parents=True)
                for name in files:
                    (player / name).write_bytes(name.encode())
            # The matrix smoke runs the actual binaries and Cargo sources; this fixture
            # checks that a missing tool cannot replace a previously complete archive.
            with patch.object(bundle, "copy_sdk", lambda sdk: sdk.mkdir()), \
                 patch.object(bundle, "copy_notices", lambda dst: dst.mkdir()), \
                 patch.object(bundle, "assemble_macos_app"):
                bundle.build(tag, binaries, downloads)
                archive = downloads / bundle.archive_name(tag)
                check_archive(archive)
                original = bundle.checksum(archive)
                if os.name == "nt":
                    with zipfile.ZipFile(archive) as packed:
                        members = set(packed.namelist())
                else:
                    with tarfile.open(archive) as packed:
                        members = set(packed.getnames())
                required = {
                    "README.md", "VERSION", "LICENSE-MIT", "LICENSE-APACHE",
                    "templates/Meadowbrook/scenes/meadowbrook.scene.json",
                    "templates/Meadowbrook/patina.project.json",
                    "examples/starter-replay/session_journal.jsonl",
                    *(name + suffix for name in bundle.TOOLS.values()),
                    *("player/" + name for name in bundle.PLAYER_FILES),
                    "player/patina-player" + suffix,
                    *("player-dynamics/" + name for name in bundle.DYNAMICS_PLAYER_FILES),
                    "player/patina-player-dynamics" + suffix,
                    *("player-destruction/" + name for name in bundle.DESTRUCTION_PLAYER_FILES),
                    "player/patina-player-destruction" + suffix,
                }
                self.assertTrue({f"{bundle.package_name(tag)}/{name}" for name in required} <= members)
                (binaries / ("xtask" + suffix)).unlink()
                with self.assertRaises(FileNotFoundError):
                    bundle.build(tag, binaries, downloads)
                check_archive(archive)
                self.assertEqual(original, bundle.checksum(archive))

    @unittest.skipIf(os.name == "nt", "POSIX app symlinks")
    def test_macos_launcher_keeps_studio_and_video_helper_together(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary)
            for name in ("patina-studio", "patina-debug-capture"):
                (stage / name).write_text(name)
            with patch("bundle.subprocess.run") as codesign:
                bundle.assemble_macos_app(stage, "v1.2.3-preview.1")
            contents = stage / "Patina Studio.app" / "Contents"
            info = plistlib.loads((contents / "Info.plist").read_bytes())
            self.assertEqual("1.2.3", info["CFBundleShortVersionString"])
            self.assertEqual("patina-studio", info["CFBundleExecutable"])
            for name in ("patina-studio", "patina-debug-capture"):
                self.assertEqual((stage / name).resolve(), contents / "MacOS" / name)
            self.assertEqual("codesign", codesign.call_args.args[0][0])
            self.assertIn("--verify", codesign.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
