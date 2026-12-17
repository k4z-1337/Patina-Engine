"""Stage tag artifacts and publish only after the draft and all six files pass verification."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import bundle

REPO = "repos/{owner}/{repo}"
RELEASES = REPO + "/releases"


class NotYetVisible(ValueError):
    """A successful listing still lacks evidence of the preceding write."""


def check_tag(tag, expected=None):
    """Reject reruns for a deleted or retargeted tag, including annotated tags."""
    def git_object(path):
        result = subprocess.run(["gh", "api", f"{REPO}/git/{path}"],
                                check=True, text=True, stdout=subprocess.PIPE)
        return json.loads(result.stdout)["object"]

    obj = git_object("ref/tags/" + tag)
    if obj["type"] == "tag":
        obj = git_object("tags/" + obj["sha"])
    head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, text=True, stdout=subprocess.PIPE)
    if (obj["type"] != "commit" or obj["sha"] != head.stdout.strip()
            or (expected is not None and obj["sha"] != expected)):
        raise ValueError(f"{tag} no longer points to the checked-out commit")
    return obj["sha"]


def write_release(method, endpoint, payload):
    # Never retry a write, even if the response cannot be decoded.
    result = subprocess.run(["gh", "api", "--method", method, endpoint, "--input", "-"],
                            input=json.dumps(payload), check=True, text=True, stdout=subprocess.PIPE)
    return json.loads(result.stdout)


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


def find_draft(tag, expected_id=None, *, recovery_notes=None, previous=None):
    releases = listing(RELEASES)
    matches = [r for r in releases if r["tag_name"] == tag]
    if expected_id is not None:
        wrong_tag = [r for r in releases if r["id"] == expected_id and r["tag_name"] != tag]
        if wrong_tag:
            # An exact pre-repair snapshot may briefly persist in the listing.
            if not matches and wrong_tag == [previous]:
                raise NotYetVisible(f"draft {expected_id} still has its previous tag association")
            raise ValueError(f"draft {expected_id} no longer targets {tag}")
    elif tag == "v0.1.0-preview.2" and recovery_notes is not None:
        # The original Preview 2 PATCH omitted tag_name. Only recover this
        # workflow's empty draft if the pending tag was cleared (cli/cli#5422).
        for release in releases:
            if (release["draft"] is not True or release["tag_name"] == tag
                    or release.get("name") != "Patina 0.1.0-preview.2"):
                continue
            pending = release["tag_name"]
            unlinked = pending in (None, "") or (
                isinstance(pending, str) and re.fullmatch(r"untagged-[0-9a-f]+", pending))
            if (not unlinked or (release.get("author") or {}).get("login") != "github-actions[bot]"
                    or release.get("body") != recovery_notes or release.get("prerelease") is not True):
                raise ValueError("cannot identify the unlinked Preview 2 draft safely")
            matches.append(release)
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


def mismatched_field(release, fields):
    # Python considers 1 equal to True. Require the JSON types as well as the values.
    for key, expected in fields.items():
        actual = release.get(key)
        if type(actual) is not type(expected) or actual != expected:
            return key
    return None


def check_metadata(tag, release_id, fields, previous=None):
    current = find_draft(tag, release_id, previous=previous)
    if current is None:
        raise NotYetVisible(f"{tag} draft {release_id} not visible in the release listing")
    key = mismatched_field(current, fields)
    if key:
        # Wait only for an exact pre-PATCH snapshot. Reject other edits.
        if previous and not mismatched_field(current, {k: previous.get(k) for k in fields}):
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


def check_write_response(method, reply, tag, expected_id, *, draft=True):
    # Only report IDs and flags. Check mutable metadata via the independent
    # listing, never by accepting the echoed title, notes or prerelease flag.
    release_id = checked_id(reply, method)
    if reply.get("draft") is not draft:
        flag = reply["draft"] if type(reply.get("draft")) is bool else "invalid"
        raise ValueError(f"{method} release id={release_id} returned draft={flag}, expected {draft}")
    if reply.get("tag_name") != tag:
        raise ValueError(f"{method} release id={release_id} returned tag_name_matches=False")
    if expected_id is not None and release_id != expected_id:
        raise ValueError(f"{method} returned id={release_id}, expected id={expected_id}")
    return release_id


def prepare_draft(tag, notes, root, *, publish=False):
    if re.search(r"-dev\.[0-9]+$", tag):
        raise ValueError("development builds cannot be drafted")
    files = bundle.local_assets(tag, root)
    version = tag[1:]
    existing = find_draft(tag, recovery_notes=notes)
    if existing:
        # An interrupted upload may have a subset. Never remove unexpected files.
        assets = inventory(existing["id"], files)
        if existing["tag_name"] != tag and assets:
            raise ValueError("the unlinked Preview 2 draft is not empty")
    target = check_tag(tag)
    fields = {"name": "Patina " + version, "body": notes, "prerelease": "-" in version,
              "target_commitish": target}
    if existing:
        method, endpoint = "PATCH", f"{RELEASES}/{existing['id']}"
        # GitHub can clear a draft's pending tag when PATCH omits tag_name.
        # Preserve it explicitly, as gh release edit does (cli/cli#5422).
        payload = dict(fields, tag_name=tag)
    else:
        method, endpoint = "POST", RELEASES
        payload = dict(fields, tag_name=tag, draft=True)

    reply = write_release(method, endpoint, payload)
    release_id = check_write_response(method, reply, tag, existing["id"] if existing else None)

    # Replace only this version's six files. Verify the server's final state independently.
    verify_draft(tag, release_id, fields, existing)
    check_tag(tag, target)
    subprocess.run(["gh", "release", "upload", tag, "--clobber", *map(str, files.values())], check=True)
    verify_draft(tag, release_id, fields, existing, files)
    check_tag(tag, target)
    if publish:
        # Promote the exact verified draft by ID. Do not replace its notes or files.
        release = write_release("PATCH", f"{RELEASES}/{release_id}", {
            "tag_name": tag, "target_commitish": target,
            "draft": False, "prerelease": fields["prerelease"],
        })
        check_write_response("publish", release, tag, release_id, draft=False)
        key = mismatched_field(release, fields)
        if key:
            raise ValueError(f"published release id={release_id} has unexpected {key}")
        check_tag(tag, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--publish", action="store_true", help="Publish only on a verified tag push")
    args = parser.parse_args()
    if args.publish and (os.environ.get("GITHUB_EVENT_NAME") != "push"
                         or os.environ.get("GITHUB_REF") != f"refs/tags/{args.tag}"):
        parser.error("--publish requires a matching tag push")
    notes = bundle.version_notes(args.tag, (bundle.ROOT / "Cargo.toml").read_text(encoding="utf-8"),
                                 (bundle.ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    prepare_draft(args.tag, notes, args.artifacts, publish=args.publish)
    print(f"Verified six assets on {args.tag}. " + ("Published." if args.publish else "Draft saved."))
