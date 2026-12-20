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

MARKDOWN_SUFFIXES = {".md", ".markdown"}


def broken_sdk_links(sdk):
    """Check the installed Markdown, including workspace members and whole copied trees."""
    sdk = sdk.resolve()
    pages = {}
    headings = {}
    for source in sorted(sdk.rglob("*")):
        if source.suffix.lower() not in MARKDOWN_SUFFIXES or not source.is_file():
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

    def test_only_generated_builds_allow_empty_unreleased_notes(self):
        cut = self.changelog.replace("Preview changes", "\n## [1.2.3-preview.2]\nPreview changes")
        label, notes = bundle.build_version(None, "734", self.manifest, cut)
        self.assertEqual(label, "v1.2.3-dev.734")
        self.assertIn("Development build", notes)
        self.assertNotIn("Preview changes", notes)
        self.assertEqual(bundle.build_version("v1.2.3-preview.2", None, self.manifest, cut),
                         ("v1.2.3-preview.2", "Preview changes\n"))
        for explicit in (label, "v1.2.3-preview.3"):
            with self.subTest(tag=explicit), self.assertRaisesRegex(ValueError, "missing release notes"):
                bundle.build_version(explicit, None, self.manifest, cut)
        self.assertEqual(bundle.build_version(None, "735", self.manifest, self.changelog),
                         ("v1.2.3-dev.735", "Preview changes\n"))
        for number in ("", "0", "01", "-3", "2.1", "abc", "1\nother"):
            with self.subTest(number=number), self.assertRaises(ValueError):
                bundle.build_version(None, number, self.manifest, cut)
        with self.assertRaisesRegex(ValueError, "missing release notes"):
            bundle.build_version(None, "734", self.manifest, cut.replace("[Unreleased]", "[Other]"))
        with self.assertRaises(ValueError):
            bundle.build_version("v1.2.3-preview.2", "734", self.manifest, cut)
        with self.assertRaises(ValueError):
            bundle.build_version(None, None, self.manifest, cut)

    def test_development_run_does_not_reuse_a_prerelease_workspace_label(self):
        manifest = self.manifest.replace("1.2.3", "1.2.3-preview.2")
        self.assertEqual(bundle.build_version(None, "15", manifest, self.changelog),
                         ("v1.2.3-dev.15", "Preview changes\n"))
        self.assertEqual(version_notes("v1.2.3-preview.2", manifest, self.changelog), "Preview changes\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            version_notes("v1.2.3-dev.15", manifest, self.changelog)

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

    def test_quickstart_opens_a_copied_starter_directory_not_bundled_templates(self):
        guide = (bundle.HERE / "QUICKSTART.md").read_text(encoding="utf-8")
        for line in guide.splitlines():
            if "--verify-replay" in line:
                continue
            if "patina-studio" in line or "patina-mcp" in line:
                self.assertNotRegex(
                    line,
                    r"--project\s+templates/",
                    f"QUICKSTART points --project directly at bundled templates/: {line}",
                )

    def test_quickstart_uses_installed_tool_paths(self):
        guide = (bundle.HERE / "QUICKSTART.md").read_text(encoding="utf-8")
        for name in ("patina-build", "patina-mcp", "patina-proxy-fit", "patina-save", "patina-debug-capture"):
            self.assertIn("tools/" + name, guide)
            self.assertNotIn("./" + name, guide)
        self.assertIn("examples/overworld", guide)

    def test_sdk_includes_starter_files_used_by_workspace_tests(self):
        with tempfile.TemporaryDirectory() as temporary:
            sdk = Path(temporary) / "sdk"
            bundle.copy_sdk(sdk)
            for name in ("templates/FireflyCrossing/patina.project.json",
                         "templates/FireflyCrossing/scenes/main.scene.json",
                         "templates/Meadowbrook/patina.project.json",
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
            # copy_sdk selects tracked files. A stale declaration with no inbound
            # links would otherwise disappear before the staged Markdown scan.
            declared = {name for name in bundle.SDK_FILES
                        if Path(name).suffix.lower() in MARKDOWN_SUFFIXES}
            # Keep the minimum even if a guide is removed from SDK_FILES itself.
            minimum = {"README.md", "CONTRIBUTING.md", "STATUS.md", "ARCHITECTURE.md",
                       "docs/build-plan.md", "docs/isometric.md",
                       "docs/design/EDITOR_DESIGN.md", "docs/design/SCRIPTING_DESIGN.md",
                       "docs/design/NETWORKING_DESIGN.md"}
            for guide in sorted(minimum | declared):
                with self.subTest(guide=guide):
                    self.assertTrue((sdk / guide).is_file(), f"Missing SDK guide: {guide}")
            for guide, link in broken_sdk_links(sdk):
                with self.subTest(guide=guide, link=link):
                    self.fail(f"Broken SDK link in {guide}: {link}")
            # Use the checked-in workflow definitions in the guide, including
            # the two that build the workspace and assemble the download.
            for workflow in ("ci", "browser-2d", "performance-2d", "release"):
                path = Path(".github/workflows") / f"{workflow}.yml"
                with self.subTest(path=path):
                    self.assertEqual((sdk / path).read_bytes(), (bundle.ROOT / path).read_bytes())
            # Recreate the missing soak plan in this temporary SDK. The networking
            # guide must report its own broken link even if README also links there.
            (sdk / "docs/netem-soak.md").rename(sdk.parent / "netem-soak.md")
            self.assertIn(("docs/networking.md", "netem-soak.md"), list(broken_sdk_links(sdk)))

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

            targets = []

            def metadata(args, **kwargs):
                if args[0] == "rustc":
                    return "host: aarch64-apple-darwin\n"
                self.assertIn("--locked", args)
                features = args[args.index("--features") + 1].split(",")
                for feature in ("engine/scene", "engine/dynamic-physics", "engine/destruction-2d"):
                    self.assertIn(feature, features)
                target = args[args.index("--filter-platform") + 1]
                targets.append(target)
                names = web if target == "wasm32-unknown-unknown" else host
                return json.dumps({"packages": [
                    {"id": name + "@1", "source": "registry", "name": name, "version": "1",
                     "manifest_path": str(root / name / "Cargo.toml"), "license": "MIT",
                     "repository": None} for name in sorted(names | shared)
                ]})

            with patch("bundle.subprocess.check_output", side_effect=metadata):
                bundle.copy_notices(dest)
            self.assertCountEqual(targets, ["aarch64-apple-darwin", "wasm32-unknown-unknown"])
            entries = json.loads((dest / "crates.json").read_text())
            self.assertCountEqual([p["crate"] for p in entries], [n + "-1" for n in host | web | shared])
            for name in host | web | shared:
                self.assertEqual(name, (dest / (name + "-1") / "LICENSE").read_text())

    def test_browser_notices_check_prereleases_and_exclude_sibling_crates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = root / "crates.json"
            prerelease = "wasm-bindgen-0.2.131-rc.1+build-2"
            stable = "wasm-bindgen-0.2.130"
            others = ["console_error_panic_hook-0.1.7", "console_log-1.0.0", "js-sys-0.3.0",
                      "web-sys-0.3.0", "wasm-bindgen-macro-0.2.131"]
            for crate in [*others, prerelease, stable]:
                (root / crate).mkdir()
                for license_file in ("LICENSE-APACHE", "LICENSE-MIT"):
                    (root / crate / license_file).write_bytes(b"notice")

            def verify(*versions):
                index.write_text(json.dumps([{"crate": c} for c in [*others, *versions]]))
                bundle.verify_notices(root)

            verify(prerelease)
            with self.assertRaisesRegex(ValueError, "missing browser dependency notice for wasm-bindgen"):
                verify()
            (root / prerelease / "LICENSE-MIT").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "empty LICENSE-MIT"):
                verify(stable, prerelease)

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
            for source in ("patina-studio", "patina-mcp", "patina-save", "patina-debug-capture",
                           "patina-proxy-fit", "xtask", "examples/overworld"):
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
                    "patina-studio" + suffix, "examples/overworld" + suffix,
                    *("tools/" + name + suffix for name in ("patina-mcp", "patina-save",
                        "patina-debug-capture", "patina-proxy-fit", "patina-build")),
                    *("player/" + name for name in bundle.PLAYER_FILES),
                    "player/patina-player" + suffix,
                    *("player-dynamics/" + name for name in bundle.DYNAMICS_PLAYER_FILES),
                    "player/patina-player-dynamics" + suffix,
                    *("player-destruction/" + name for name in bundle.DESTRUCTION_PLAYER_FILES),
                    "player/patina-player-destruction" + suffix,
                }
                self.assertTrue({f"{bundle.package_name(tag)}/{name}" for name in required} <= members)
                # The signing operation is mocked in this fixture, so there is no .app here.
                roots = {Path(name).parts[1] for name in members if len(Path(name).parts) > 1}
                self.assertEqual(roots, {
                    "patina-studio" + suffix, "README.md", "VERSION", "LICENSE-MIT", "LICENSE-APACHE",
                    "sdk", "tools", "templates", "examples", "third-party",
                    "player", "player-dynamics", "player-destruction",
                })
                (binaries / ("xtask" + suffix)).unlink()
                with self.assertRaises(FileNotFoundError):
                    bundle.build(tag, binaries, downloads)
                check_archive(archive)
                self.assertEqual(original, bundle.checksum(archive))

    @unittest.skipIf(os.name == "nt", "POSIX app symlinks")
    def test_macos_launcher_keeps_studio_and_video_helper_together(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary).resolve()
            (stage / "tools").mkdir()
            (stage / "patina-studio").write_text("studio")
            helper = stage / "tools/patina-debug-capture"
            helper.write_text("capture")
            with patch("bundle.subprocess.run") as codesign:
                bundle.assemble_macos_app(stage, "v1.2.3-preview.1")
            contents = stage / "Patina Studio.app" / "Contents"
            info = plistlib.loads((contents / "Info.plist").read_bytes())
            self.assertEqual("1.2.3", info["CFBundleShortVersionString"])
            self.assertEqual("patina-studio", info["CFBundleExecutable"])
            self.assertEqual({p.name for p in stage.iterdir()}, {"Patina Studio.app", "patina-studio", "tools"})
            for link in (stage / "patina-studio", helper):
                self.assertFalse(link.readlink().is_absolute())
                self.assertEqual(link.resolve(), contents / "MacOS" / link.name)
            self.assertEqual(codesign.call_args_list[0].args[0][-1], contents / "MacOS/patina-debug-capture")
            self.assertEqual(codesign.call_args_list[1].args[0][-1], stage / "Patina Studio.app")
            self.assertEqual("codesign", codesign.call_args.args[0][0])
            self.assertIn("--verify", codesign.call_args.args[0])
            # The tools/ link climbs one level. Exercise the same extraction policy
            # as the downloaded tarball after moving the app to a different root.
            with tempfile.TemporaryDirectory() as output:
                archive = bundle.archive_payload(stage, Path(output), windows=False)
                with tarfile.open(archive) as source:
                    source.extractall(output, filter="data")
                moved = Path(output) / stage.name
                self.assertEqual((moved / "tools/patina-debug-capture").read_text(), "capture")
                self.assertEqual((moved / "patina-studio").read_text(), "studio")


if __name__ == "__main__":
    unittest.main()
