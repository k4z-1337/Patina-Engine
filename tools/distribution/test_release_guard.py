"""Exercise the tag job without a token, a release or a network connection."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

import bundle

TAG = "v1.2.3-preview.2"
NOTES = "Update the starter.\n"
TITLE = "Patina 1.2.3-preview.2"


class WorkflowTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bash"), "version selection runs in Bash on the Linux runner")
    def test_only_tag_pushes_take_the_version_from_the_ref(self):
        # Run the workflow's selector without downloading or creating a release.
        workflow = (bundle.ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        version = workflow.split("      - id: version\n", 1)[1].split("run: |\n", 1)[1]
        select, notes = version.split("python tools/distribution/bundle.py notes ", 1)
        self.assertTrue(notes.startswith('"$option" "$value"'))
        cases = [
            ("push", "branch", "", "--dev-run", "734"),
            ("push", "tag", "", "--tag", "v1.2.3-preview.1"),
            ("workflow_dispatch", "branch", "", "--dev-run", "734"),
            ("workflow_dispatch", "branch", TAG, "--tag", TAG),
            ("workflow_dispatch", "tag", "", "--dev-run", "734"),
            ("workflow_dispatch", "tag", TAG, "--tag", TAG),
        ]
        for event, kind, candidate, flag, value in cases:
            with self.subTest(event=event, ref=kind, candidate=candidate):
                env = dict(os.environ, GITHUB_EVENT_NAME=event, GITHUB_REF_TYPE=kind,
                           GITHUB_REF_NAME="main" if kind == "branch" else "v1.2.3-preview.1",
                           CANDIDATE=candidate, GITHUB_RUN_NUMBER="734")
                command = select + r'printf "%s\n" "$option" "$value"'
                selected = subprocess.check_output(["bash", "-eu", "-c", command], env=env, text=True)
                self.assertEqual(selected.splitlines(), [flag, value])

    def test_only_a_verified_tag_push_can_publish(self):
        workflow = (bundle.ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        self.assertNotIn("--draft=false", workflow)
        self.assertNotIn("gh release ", workflow)
        self.assertIn("python tools/distribution/release_guard.py", workflow)
        self.assertIn("github.event_name == 'push' && github.ref_type == 'tag'", workflow)
        before, publish = workflow.split("\n  publish:\n")
        self.assertNotIn("contents: write", before)
        self.assertNotIn("release_guard.py", before)
        self.assertIn("  checksums:\n    needs: [version, package]", before)
        self.assertIn("needs: checksums", publish)
        self.assertIn("if: github.event_name == 'push' && github.ref_type == 'tag' "
                      "&& !github.event.deleted && !github.event.forced", publish)
        self.assertIn("contents: write", publish)
        self.assertEqual(workflow.count("--publish"), 1)
        self.assertIn('release_guard.py --tag "$GITHUB_REF_NAME" --artifacts bundles --publish', publish)
        for action in ("pack", "verify", "checksums"):
            self.assertIn(f'bundle.py {action} "$VERSION_OPTION" "$VERSION_VALUE"', before)

    def test_publish_cli_rejects_manual_branch_and_other_tag_events(self):
        script = bundle.HERE / "release_guard.py"
        for event, ref in (("workflow_dispatch", f"refs/tags/{TAG}"),
                           ("push", "refs/heads/main"), ("push", "refs/tags/v1.2.3")):
            with self.subTest(event=event, ref=ref):
                result = subprocess.run([sys.executable, "-B", str(script), "--tag", TAG,
                                         "--artifacts", "missing", "--publish"],
                                        env=dict(os.environ, GITHUB_EVENT_NAME=event, GITHUB_REF=ref),
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn("requires a matching tag push", result.stderr)


class DraftTests(unittest.TestCase):
    def setUp(self):
        import release_guard
        self.guard = release_guard
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.files = {}
        for platform, ext in (("linux-x86_64", "tar.gz"), ("windows-x86_64", "zip"),
                              ("macos-aarch64", "tar.gz")):
            directory = self.root / ("patina-" + platform)
            directory.mkdir()
            archive = directory / f"patina-1.2.3-preview.2-{platform}.{ext}"
            archive.write_bytes(platform.encode())
            sidecar = directory / (archive.name + ".sha256")
            sidecar.write_text(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n")
            self.files.update({archive.name: archive, sidecar.name: sidecar})

        self.releases = [{"id": 17, "tag_name": TAG, "draft": True, "prerelease": False, "target_commitish": "main",
                          "name": "Stale title", "body": "Stale notes"}]
        self.assets = []
        # Optional snapshots returned by successive listings before they catch up.
        self.release_views = []
        self.asset_views = []
        self.write_reply = {}
        self.publish_reply = {}
        self.verified_inventory = False
        self.sleep = self.enterContext(patch("time.sleep"))
        self.writes = []
        self.after_upload = lambda: None
        self.after_write = lambda: None
        self.tag_object = {"type": "commit", "sha": "abc123"}
        mock = patch("release_guard.subprocess.run", side_effect=self.gh)
        self.addCleanup(mock.stop)
        self.run_gh = mock.start()

    def gh(self, args, **kwargs):
        """Model paginated reads, metadata writes and a tag-scoped upload."""
        if args == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args, 0, stdout="abc123\n")
        self.assertEqual(args[0], "gh")
        if args[1:3] == ["release", "upload"]:
            self.assertEqual(args[3], self.releases[0]["tag_name"])
            self.writes.append("upload")
            for filename in args[4:]:
                if filename == "--clobber":
                    continue
                path = Path(filename)
                self.assets = [a for a in self.assets if a["name"] != path.name]
                self.assets.append({"name": path.name, "state": "uploaded", "size": path.stat().st_size,
                                    "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()})
            self.after_upload()
            return subprocess.CompletedProcess(args, 0)
        self.assertEqual(args[1], "api")
        if "/git/ref/tags/" in args[-1]:
            reply = {"object": self.tag_object}
        elif args[-1].endswith("/git/tags/annotated"):
            reply = {"object": {"type": "commit", "sha": "abc123"}}
        elif "--method" in args:
            method = args[args.index("--method") + 1]
            fields = json.loads(kwargs["input"])
            if fields.get("draft") is False:
                self.assertEqual(method, "PATCH")
                self.assertTrue(any(a.endswith("/releases/17") for a in args))
                self.assertTrue(self.verified_inventory)
                self.assertIs(self.releases[0]["draft"], True)
                self.assertEqual(fields["tag_name"], self.releases[0]["tag_name"])
                self.assertEqual(fields["target_commitish"], "abc123")
                self.assertEqual(fields["prerelease"], self.releases[0]["prerelease"])
                self.writes.append("publish")
                self.releases[0].update(fields)
                reply = {**self.releases[0], **self.publish_reply}
                return subprocess.CompletedProcess(args, 0, stdout=json.dumps(reply))
            self.writes.append(method)
            if method == "POST":
                self.assertEqual(self.releases, [])
                self.assertIs(fields["draft"], True)
                self.releases.append({"id": 17, **fields})
            else:
                self.assertEqual(method, "PATCH")
                self.assertTrue(any(a.endswith("/releases/17") for a in args))
                self.assertNotIn("draft", fields)
                # A draft update can drop its pending tag if the request omits
                # tag_name. The placeholder here is synthetic (cli/cli#5422).
                if "tag_name" not in fields:
                    self.releases[0]["tag_name"] = "untagged-fixture"
                self.releases[0].update(fields)
            reply = {**self.releases[0], **self.write_reply}
            self.after_write()
        else:
            self.assertIn("--paginate", args)
            self.assertIn("--slurp", args)
            assets = any("/releases/17/assets" in a for a in args)
            views = self.asset_views if assets else self.release_views
            rows = views.pop(0) if views else (self.assets if assets else self.releases)
            if assets and "upload" in self.writes and len(rows) == 6:
                self.verified_inventory = True
            reply = [[], rows]
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(reply))

    def prepare(self):
        self.guard.prepare_draft(TAG, NOTES, self.root)

    def publish(self):
        self.guard.prepare_draft(TAG, NOTES, self.root, publish=True)

    def test_publish_new_draft_only_after_all_checks(self):
        self.tag_object = {"type": "tag", "sha": "annotated"}
        self.releases.clear()
        self.after_write = lambda: self.release_views.append([])
        self.after_upload = lambda: self.asset_views.append(self.assets[:-1])
        self.publish()
        self.assertEqual(self.writes, ["POST", "upload", "publish"])
        self.assertEqual(self.sleep.call_args_list, [call(1), call(1)])
        self.assertIs(self.releases[0]["draft"], False)
        self.assertIs(self.releases[0]["prerelease"], True)
        self.assertEqual(self.releases[0]["target_commitish"], "abc123")
        self.assertCountEqual([a["name"] for a in self.assets], self.files)
        with self.assertRaisesRegex(ValueError, "published"):
            self.publish()
        self.assertEqual(self.writes, ["POST", "upload", "publish"])

    def test_publish_reconciles_empty_draft_at_old_target_in_place(self):
        self.releases[0]["target_commitish"] = "old-commit"
        self.publish()
        self.assertEqual(self.writes, ["PATCH", "upload", "publish"])
        self.assertEqual(self.releases, [{"id": 17, "tag_name": TAG, "draft": False,
                                         "target_commitish": "abc123", "prerelease": True,
                                         "name": TITLE, "body": NOTES}])
        self.assertCountEqual([a["name"] for a in self.assets], self.files)

    def test_recover_only_the_empty_untagged_preview_two_draft(self):
        tag = "v0.1.0-preview.2"
        old = dict(self.releases[0], tag_name="untagged-0123456789", name="Patina " + tag[1:],
                   prerelease=True, author={"login": "github-actions[bot]"}, body=NOTES)
        for path in self.files.values():
            renamed = path.with_name(path.name.replace(TAG[1:], tag[1:]))
            path.rename(renamed)
            if renamed.suffix == ".sha256":
                renamed.write_text(renamed.read_text().replace(TAG[1:], tag[1:]))
        for changes in ({"author": {"login": "someone-else"}}, {"body": "different"},
                        {"author": None}, {"tag_name": False}, {"prerelease": False},
                        {"tag_name": "v0.1.0-preview.1"}):
            self.releases = [dict(old, **changes)]
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "cannot identify"):
                self.guard.prepare_draft(tag, NOTES, self.root, publish=True)
        self.releases = [old.copy(), dict(old, id=18)]
        with self.assertRaisesRegex(ValueError, "multiple releases"):
            self.guard.prepare_draft(tag, NOTES, self.root, publish=True)
        self.releases = [old.copy()]
        self.assets = [{"name": f"patina-{tag[1:]}-windows-x86_64.zip"}]
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.guard.prepare_draft(tag, NOTES, self.root, publish=True)
        self.assertEqual(self.writes, [])
        self.assets.clear()
        self.after_write = lambda: self.release_views.append([old])
        self.guard.prepare_draft(tag, NOTES, self.root, publish=True)
        self.sleep.assert_called_once_with(1)
        self.assertEqual(self.writes, ["PATCH", "upload", "publish"])
        self.assertEqual(self.releases[0]["id"], old["id"])
        self.assertEqual(self.releases[0]["tag_name"], tag)
        self.assertIs(self.releases[0]["draft"], False)
        self.assertEqual(len(self.assets), 6)

    def test_wrong_draft_target_stops_before_upload(self):
        self.after_write = lambda: self.releases[0].update(target_commitish="different")
        with self.assertRaisesRegex(ValueError, "target_commitish"):
            self.publish()
        self.assertEqual(self.writes, ["PATCH"])

    def test_no_publication_if_post_upload_checks_fail(self):
        for label, change in (
            ("moved tag", lambda: self.tag_object.update(sha="elsewhere")),
            ("wrong target", lambda: self.releases[0].update(target_commitish="elsewhere")),
            ("malformed flag", lambda: self.releases[0].update(prerelease=1)),
            ("replacement", lambda: self.releases[0].update(id=18)),
            ("published", lambda: self.releases[0].update(draft=False)),
            ("renamed", lambda: self.releases[0].update(tag_name="another")),
            ("extra", lambda: self.assets.append({"name": "stray"})),
            ("missing", lambda: self.assets.pop()),
            ("corrupted", lambda: self.assets[0].update(digest="sha256:wrong")),
            ("size", lambda: self.assets[0].update(size=0)),
        ):
            with self.subTest(label=label):
                self.tag_object.update(sha="abc123")
                self.releases[0].update(id=17, draft=True, tag_name=TAG)
                self.assets.clear()
                self.writes.clear()
                self.after_upload = change
                with self.assertRaises(ValueError):
                    self.publish()
                self.assertEqual(self.writes, ["PATCH", "upload"])

    def test_bad_publication_response_is_terminal(self):
        for field, value in (("draft", True), ("prerelease", False), ("prerelease", 1),
                             ("tag_name", "another"), ("target_commitish", "elsewhere"), ("id", 18)):
            with self.subTest(field=field, value=value):
                self.releases[0]["draft"] = True
                self.writes.clear()
                self.publish_reply = {field: value}
                with self.assertRaisesRegex(ValueError, field):
                    self.publish()
                self.assertEqual(self.writes, ["PATCH", "upload", "publish"])

    def test_new_release_is_draft_and_retry_refreshes_partial_draft(self):
        self.tag_object = {"type": "tag", "sha": "annotated"}
        self.releases.clear()
        self.prepare()
        self.assertEqual(self.writes, ["POST", "upload"])
        self.assets.pop()
        self.releases[0].update(name="Old", body="Outdated", prerelease=False)
        self.prepare()
        self.assertEqual(self.writes[-2:], ["PATCH", "upload"])
        self.assertEqual(self.releases, [{"id": 17, "tag_name": TAG, "draft": True,
                                        "prerelease": True, "name": TITLE, "body": NOTES,
                                        "target_commitish": "abc123"}])
        self.assertCountEqual([a["name"] for a in self.assets], self.files)
        self.sleep.assert_not_called()

    def test_new_draft_may_be_missing_from_both_post_write_listings(self):
        self.releases.clear()
        other = {"tag_name": "v1.2.2", "id": 16, "draft": False}
        self.after_write = lambda: self.release_views.extend([[other], []])
        self.after_upload = lambda: self.release_views.append([other])
        self.prepare()
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(1)])
        self.assertEqual(self.writes, ["POST", "upload"])
        self.assertCountEqual([a["name"] for a in self.assets], self.files)

    def test_patch_waits_for_the_previous_metadata_to_clear(self):
        old = dict(self.releases[0])
        self.after_write = lambda: self.release_views.extend([[], [old]])
        self.prepare()
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
        self.assertEqual(self.writes, ["PATCH", "upload"])

    def test_resume_empty_draft_after_creation_timed_out(self):
        self.releases.clear()
        self.after_write = lambda: self.release_views.extend([[] for _ in range(5)])
        with self.assertRaisesRegex(ValueError, "17.*not visible"):
            self.prepare()
        self.assertEqual(self.writes, ["POST"])
        self.assertEqual(self.assets, [])

        # The next invocation can now see the draft created in the first one.
        self.after_write = lambda: None
        self.prepare()
        self.assertEqual(self.writes, ["POST", "PATCH", "upload"])
        self.assertEqual(self.releases[0]["tag_name"], TAG)
        self.assertEqual(self.releases[0]["id"], 17)
        self.assertCountEqual([asset["name"] for asset in self.assets], self.files)
        calls = [c.args[0] for c in self.run_gh.call_args_list]
        upload = next(i for i, args in enumerate(calls) if args[1:3] == ["release", "upload"])
        self.assertTrue(any(args[-1].endswith("/releases/17/assets") for args in calls[upload + 1:]))

    def test_patch_reply_metadata_is_checked_against_the_server(self):
        self.write_reply = {"name": "Old name", "body": "Old notes", "prerelease": False}
        self.prepare()
        self.assertEqual(self.writes, ["PATCH", "upload"])
        self.assertEqual(self.releases[0]["body"], NOTES)
        self.assertIs(self.releases[0]["prerelease"], True)

    def test_invalid_listing_id_stops_before_patch(self):
        for invalid in (None, False, "17", 0, -1):
            with self.subTest(invalid=invalid):
                self.releases[0]["id"] = invalid
                with self.assertRaisesRegex(ValueError, "listing.*invalid release id"):
                    self.prepare()
                self.assertEqual(self.writes, [])

    def test_wrong_write_identity_reports_only_the_failed_field_and_safe_values(self):
        for field, value, diagnosis in (
            ("draft", False, r"PATCH.*draft=False"),
            ("tag_name", "private-tag", r"PATCH.*tag_name.*match.*False"),
            ("id", 18, r"PATCH.*id=18.*id=17"),
            ("id", True, r"PATCH.*invalid.*id"),
            ("id", "private-id", r"PATCH.*invalid.*id"),
        ):
            with self.subTest(field=field, value=value):
                self.writes.clear()
                self.write_reply = {field: value, "name": "private-name", "body": "private-notes"}
                with self.assertRaisesRegex(ValueError, diagnosis) as error:
                    self.prepare()
                self.assertNotIn("private-", str(error.exception))
                self.assertEqual(self.writes, ["PATCH"])
                self.sleep.assert_not_called()

    def test_new_draft_never_visible_stops_before_upload(self):
        self.releases.clear()
        self.after_write = self.releases.clear
        with self.assertRaisesRegex(ValueError, "17.*not visible"):
            self.prepare()
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4), call(8)])
        self.assertEqual(self.writes, ["POST"])
        self.assertEqual(self.assets, [])

    def test_stale_patch_cannot_pass_on_timeout(self):
        old = dict(self.releases[0])
        self.after_write = lambda: self.releases[0].update(old)
        with self.assertRaisesRegex(ValueError, "stale name"):
            self.prepare()
        self.assertEqual(self.sleep.call_count, 4)
        self.assertEqual(self.writes, ["PATCH"])

    def test_never_wait_past_a_conflicting_release(self):
        for change in ({"id": 18}, {"draft": False}, {"tag_name": "v1.2.2"},
                       {"body": "Another edit"}):
            with self.subTest(change=change):
                self.writes.clear()
                self.release_views.clear()
                self.after_write = lambda: self.release_views.append([dict(self.releases[0], **change)])
                with self.assertRaises(ValueError):
                    self.prepare()
                self.assertEqual(self.writes, ["PATCH"])
                self.sleep.assert_not_called()

    def test_duplicate_after_missing_draft_stops_the_wait(self):
        self.releases.clear()
        self.after_write = lambda: self.release_views.extend([
            [], [self.releases[0], dict(self.releases[0], id=18)]])
        with self.assertRaisesRegex(ValueError, "multiple releases"):
            self.prepare()
        self.sleep.assert_called_once_with(1)
        self.assertEqual(self.writes, ["POST"])

    def test_invalid_paginated_response_after_write_is_fatal(self):
        self.after_write = lambda: self.release_views.append({"not": "a page"})
        with self.assertRaisesRegex(ValueError, "unexpected response listing"):
            self.prepare()
        self.sleep.assert_not_called()
        self.assertEqual(self.writes, ["PATCH"])

    def test_api_error_after_write_is_fatal(self):
        def fail_read():
            self.run_gh.side_effect = subprocess.CalledProcessError(1, ["gh", "api"])

        self.releases.clear()
        self.after_write = fail_read
        with self.assertRaises(subprocess.CalledProcessError):
            self.prepare()
        self.sleep.assert_not_called()
        self.assertEqual(self.writes, ["POST"])

    def test_moved_tag_during_wait_prevents_upload(self):
        self.after_write = lambda: self.release_views.append([])
        self.sleep.side_effect = lambda delay: self.tag_object.update(sha="moved")
        with self.assertRaisesRegex(ValueError, "checked-out commit"):
            self.prepare()
        self.assertEqual(self.writes, ["PATCH"])

    def test_delayed_asset_listing_does_not_repeat_upload(self):
        def delayed_assets():
            self.asset_views.extend([self.assets[:-1], [dict(a, state="starter") for a in self.assets],
                                     [dict(a, digest=None) for a in self.assets]])

        self.after_upload = delayed_assets
        self.prepare()
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4)])
        self.assertEqual(self.writes, ["PATCH", "upload"])

    def test_wrong_digest_is_fatal_even_if_another_asset_is_missing(self):
        self.after_upload = lambda: self.asset_views.append([dict(self.assets[0], digest="sha256:wrong")])
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.prepare()
        self.sleep.assert_not_called()
        self.assertEqual(self.writes, ["PATCH", "upload"])

    def test_recheck_identity_while_waiting_for_assets(self):
        self.after_upload = lambda: self.asset_views.append([])
        self.sleep.side_effect = lambda delay: self.releases[0].update(id=18)
        with self.assertRaisesRegex(ValueError, "17 was replaced by 18"):
            self.prepare()
        self.sleep.assert_called_once_with(1)
        self.assertEqual(self.writes, ["PATCH", "upload"])

    def test_final_listing_never_catches_up(self):
        self.after_upload = self.releases.clear
        with self.assertRaisesRegex(ValueError, "17.*not visible"):
            self.prepare()
        self.assertEqual(self.sleep.call_count, 4)
        self.assertEqual(self.writes, ["PATCH", "upload"])

    def test_stable_tag_clears_stale_prerelease_flag(self):
        tag = "v1.2.3"
        self.releases[0].update(tag_name=tag, prerelease=True)
        for path in self.files.values():
            renamed = path.with_name(path.name.replace("-preview.2", ""))
            path.rename(renamed)
            if renamed.suffix == ".sha256":
                renamed.write_text(renamed.read_text().replace("-preview.2", ""))
        self.guard.prepare_draft(tag, NOTES, self.root)
        self.assertIs(self.releases[0]["prerelease"], False)
        self.assertEqual(self.releases[0]["name"], "Patina 1.2.3")

    def test_development_builds_never_create_drafts(self):
        with self.assertRaisesRegex(ValueError, "development"):
            self.guard.prepare_draft("v1.2.3-dev.12", NOTES, self.root)
        self.run_gh.assert_not_called()

    def test_candidate_checks_all_downloads_without_release_access(self):
        lines = bundle.candidate_checksums(TAG, self.root)
        expected = sorted(path.read_text().strip() for path in self.files.values()
                          if path.suffix == ".sha256")
        self.assertEqual(sorted(lines), expected)
        archive = next(p for p in self.files.values() if p.suffix == ".zip")
        archive.write_bytes(b"wrong bits")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            bundle.candidate_checksums(TAG, self.root)
        archive.write_bytes(b"windows-x86_64")
        (archive.parent / "stray.txt").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "expected exactly"):
            bundle.candidate_checksums(TAG, self.root)
        (archive.parent / "stray.txt").unlink()
        archive.parent.rename(self.root / "unexpected-platform")
        with self.assertRaisesRegex(ValueError, "each desktop platform"):
            bundle.candidate_checksums(TAG, self.root)
        self.run_gh.assert_not_called()

    def test_published_collision_or_ambiguous_tag_never_writes(self):
        self.releases[0]["draft"] = False
        with self.assertRaises(ValueError):
            self.prepare()
        self.releases[0]["draft"] = True
        self.releases.append(dict(self.releases[0], id=18))
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual(self.writes, [])

    def test_extra_or_wrong_version_asset_blocks_retry_before_changes(self):
        for name in ("loose-helper", "patina-1.2.3-preview.1-windows-x86_64.zip"):
            self.assets = [{"name": name}]
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.prepare()
        self.assertEqual(self.writes, [])

    def test_bad_checksum_or_missing_local_sidecar_stops_before_lookup(self):
        sidecar = next(p for p in self.files.values() if p.suffix == ".sha256")
        sidecar.write_text(sidecar.read_text().replace("patina-", "other-"))
        with self.assertRaises(ValueError):
            self.prepare()
        sidecar.unlink()
        with self.assertRaises(ValueError):
            self.prepare()
        self.run_gh.assert_not_called()

    def test_post_upload_rereads_draft_metadata_and_complete_inventory(self):
        for label, change in (
            ("extra", lambda: self.assets.append({"name": "extra"})),
            ("duplicate", lambda: self.assets.append(self.assets[0])),
            ("missing sidecar", lambda: self.assets.remove(next(a for a in self.assets
                                                              if a["name"].endswith(".sha256")))),
            ("wrong version", lambda: self.assets[0].update(name="patina-0.1.0-linux-x86_64.tar.gz")),
            ("wrong bytes", lambda: self.assets[0].update(digest="sha256:wrong")),
            ("absent digest", lambda: self.assets[0].update(digest=None)),
            ("wrong size", lambda: self.assets[0].update(size=0)),
            ("incomplete", lambda: self.assets[0].update(state="starter")),
            ("prerelease", lambda: self.releases[0].update(prerelease=False)),
            ("title", lambda: self.releases[0].update(name="Stale")),
            ("body", lambda: self.releases[0].update(body="Stale")),
            ("published", lambda: self.releases[0].update(draft=False)),
            ("replaced", lambda: self.releases[0].update(id=18)),
        ):
            self.assets.clear()
            self.releases[0].update(draft=True, id=17)
            self.after_upload = change
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.prepare()

    def test_moved_tag_prevents_writes(self):
        self.tag_object["sha"] = "different"
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual(self.writes, [])

    def test_publication_after_metadata_write_prevents_upload(self):
        self.after_write = lambda: self.releases[0].update(draft=False)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual(self.writes, ["PATCH"])

    def test_failed_lookup_does_not_trigger_creation(self):
        self.run_gh.side_effect = subprocess.CalledProcessError(1, ["gh", "api"])
        with self.assertRaises(subprocess.CalledProcessError):
            self.prepare()
        self.assertEqual(self.run_gh.call_count, 1)
