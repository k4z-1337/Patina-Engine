"""Stage verified tag artifacts for manual inspection. Never publish a release."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import bundle

REPO = "repos/{owner}/{repo}"
RELEASES = REPO + "/releases"


class NotYetVisible(ValueError):
    """A successful listing still lacks evidence of the preceding write."""


def check_tag(tag):
    """Reject reruns for a deleted or retargeted tag, including annotated tags."""
    def git_object(path):
        result = subprocess.run(["gh", "api", f"{REPO}/git/{path}"],
                                check=True, text=True, stdout=subprocess.PIPE)
        return json.loads(result.stdout)["object"]

    obj = git_object("ref/tags/" + tag)
    if obj["type"] == "tag":
        obj = git_object("tags/" + obj["sha"])
    head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, text=True, stdout=subprocess.PIPE)
    if obj["type"] != "commit" or obj["sha"] != head.stdout.strip():
        raise ValueError(f"{tag} no longer points to the checked-out commit")


def listing(endpoint):
    # Listing includes drafts visible to the job. An API error is never evidence of absence.
    result = subprocess.run(["gh", "api", "--paginate", "--slurp", endpoint],
                            check=True, text=True, stdout=subprocess.PIPE)
    pages = json.loads(result.stdout)
    if not pages or not isinstance(pages, list) or not all(isinstance(page, list) for page in pages):
        raise ValueError(f"unexpected response listing {endpoint}")
    return [item for page in pages for item in page]


def checked_id(release, source):
    if not isinstance(release, dict) or type(release.get("id")) is not int or release["id"] <= 0:
        raise ValueError(f"{source} returned an invalid release id")
    return release["id"]


def find_draft(tag, expected_id=None):
    releases = listing(RELEASES)
    if expected_id is not None and any(
            r["id"] == expected_id and r["tag_name"] != tag for r in releases):
        raise ValueError(f"draft {expected_id} no longer targets {tag}")
    matches = [r for r in releases if r["tag_name"] == tag]
    if not matches:
        return None
    if len(matches) != 1 or matches[0]["draft"] is not True:
        raise ValueError(f"{tag} already published or matches multiple releases")
    found_id = checked_id(matches[0], "release listing")
    if expected_id is not None and found_id != expected_id:
        raise ValueError(f"{tag} draft {expected_id} was replaced by {found_id}")
    return matches[0]


def inventory(release_id, files):
    assets = listing(f"{RELEASES}/{release_id}/assets")
    names = [a["name"] for a in assets]
    extra = set(names) - files.keys()
    if extra or len(names) != len(set(names)):
        raise ValueError(f"unexpected or duplicate draft assets: {names}")
    return assets


def check_metadata(tag, release_id, fields, previous=None):
    current = find_draft(tag, release_id)
    if current is None:
        raise NotYetVisible(f"{tag} draft {release_id} not visible in the release listing")
    for key, value in fields.items():
        if current[key] != value:
            # Wait only for an exact pre-PATCH snapshot. Reject other edits.
            if previous and all(current[k] == previous[k] for k in fields):
                raise NotYetVisible(f"{tag} draft {release_id} has stale {key}")
            raise ValueError(f"{tag} draft {release_id} has unexpected {key}")


def verify_assets(release_id, files):
    assets = inventory(release_id, files)
    pending = files.keys() - {a["name"] for a in assets}
    for asset in assets:
        path = files[asset["name"]]
        if asset["state"] == "starter":
            pending.add(path.name)
            continue
        if asset["state"] != "uploaded" or asset["size"] != path.stat().st_size:
            raise ValueError(f"incomplete upload: {path.name}")
        if asset.get("digest") is None:
            pending.add(path.name)
        elif asset["digest"] != "sha256:" + bundle.checksum(path):
            raise ValueError(f"draft checksum mismatch: {path.name}")
    if pending:
        raise NotYetVisible(f"draft {release_id} awaiting verified assets: {sorted(pending)}")


def verify_draft(tag, release_id, fields, previous, files=None):
    # Retry only reads. Confirm identity after any asset checks, just before
    # returning. API errors and conflicting observations always propagate.
    for delay in (1, 2, 4, 8, None):
        try:
            if files is not None:
                verify_assets(release_id, files)
            check_metadata(tag, release_id, fields, previous)
            return
        except NotYetVisible as error:
            if delay is None:
                raise
            print(f"{error}. Checking again in {delay}s.", flush=True)
            time.sleep(delay)


def check_write_response(method, reply, tag, existing):
    # Only report IDs and flags. Check mutable metadata via the independent
    # listing, never by accepting the echoed title, notes or prerelease flag.
    release_id = checked_id(reply, method)
    if reply.get("draft") is not True:
        flag = "False" if reply.get("draft") is False else "invalid"
        raise ValueError(f"{method} release id={release_id} returned draft={flag}, expected True")
    if reply.get("tag_name") != tag:
        raise ValueError(f"{method} release id={release_id} returned tag_name_matches=False")
    if existing and release_id != existing["id"]:
        raise ValueError(f"{method} returned id={release_id}, expected id={existing['id']}")
    return release_id


def prepare_draft(tag, notes, root):
    if re.search(r"-dev\.[0-9]+$", tag):
        raise ValueError("development builds cannot be drafted")
    files = bundle.local_assets(tag, root)
    version = tag[1:]
    fields = {"name": "Patina " + version, "body": notes, "prerelease": "-" in version}
    existing = find_draft(tag)
    if existing:
        # An interrupted upload may have a subset. Never remove unexpected files.
        inventory(existing["id"], files)
        method, endpoint = "PATCH", f"{RELEASES}/{existing['id']}"
        # GitHub can clear a draft's pending tag when PATCH omits tag_name.
        # Preserve it explicitly, as gh release edit does (cli/cli#5422).
        payload = dict(fields, tag_name=tag)
    else:
        method, endpoint = "POST", RELEASES
        payload = dict(fields, tag_name=tag, draft=True)

    check_tag(tag)
    result = subprocess.run(["gh", "api", "--method", method, endpoint, "--input", "-"],
                            input=json.dumps(payload), check=True, text=True, stdout=subprocess.PIPE)
    release_id = check_write_response(method, json.loads(result.stdout), tag, existing)

    # Replace only this version's six files. Verify the server's final state independently.
    verify_draft(tag, release_id, fields, existing)
    check_tag(tag)
    subprocess.run(["gh", "release", "upload", tag, "--clobber", *map(str, files.values())], check=True)
    verify_draft(tag, release_id, fields, existing, files)
    check_tag(tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    notes = bundle.version_notes(args.tag, (bundle.ROOT / "Cargo.toml").read_text(encoding="utf-8"),
                                 (bundle.ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    prepare_draft(args.tag, notes, args.artifacts)
    print(f"Verified six assets on draft {args.tag}. Awaiting separate manual review and publication.")
