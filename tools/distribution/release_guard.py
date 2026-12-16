"""Stage verified tag artifacts for manual inspection. Never publish a release."""

import argparse
import json
import subprocess
from pathlib import Path

import bundle

REPO = "repos/{owner}/{repo}"
RELEASES = REPO + "/releases"


def local_assets(tag, root):
    """Keep each runner's pair separate so one upload cannot overwrite another."""
    files = {}
    if {p.name for p in root.iterdir()} != {"patina-" + p for p in bundle.PLATFORMS.values()}:
        raise ValueError("expected one download artifact for each desktop platform")
    for platform in bundle.PLATFORMS.values():
        folder = root / ("patina-" + platform)
        extension = ".zip" if platform.startswith("windows-") else ".tar.gz"
        archive = folder / f"patina-{tag[1:]}-{platform}{extension}"
        pair = {archive.name, archive.name + ".sha256"}
        if {p.name for p in folder.iterdir()} != pair:
            raise ValueError(f"expected exactly {sorted(pair)} in {folder}")
        bundle.check_archive(archive)
        for name in sorted(pair):
            files[name] = folder / name
    return files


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


def find_draft(tag):
    matches = [r for r in listing(RELEASES) if r["tag_name"] == tag]
    if not matches:
        return None
    if len(matches) != 1 or matches[0]["draft"] is not True:
        raise ValueError(f"{tag} already published or matches multiple releases")
    return matches[0]


def inventory(release_id, files):
    assets = listing(f"{RELEASES}/{release_id}/assets")
    names = [a["name"] for a in assets]
    extra = set(names) - files.keys()
    if extra or len(names) != len(set(names)):
        raise ValueError(f"unexpected or duplicate draft assets: {names}")
    return assets


def check_metadata(tag, release_id, fields):
    current = find_draft(tag)
    if not current or current["id"] != release_id:
        raise ValueError(f"{tag} draft disappeared or was replaced")
    for key, value in fields.items():
        if current.get(key) != value:
            raise ValueError(f"{tag} draft has stale {key}")


def verify_assets(release_id, files):
    assets = inventory(release_id, files)
    missing = files.keys() - {a["name"] for a in assets}
    if missing:
        raise ValueError(f"missing draft assets: {sorted(missing)}")
    for asset in assets:
        path = files[asset["name"]]
        if asset["state"] != "uploaded" or asset["size"] != path.stat().st_size:
            raise ValueError(f"incomplete upload: {path.name}")
        if asset.get("digest") != "sha256:" + bundle.checksum(path):
            raise ValueError(f"draft checksum mismatch: {path.name}")


def prepare_draft(tag, notes, root):
    files = local_assets(tag, root)
    version = tag[1:]
    fields = {"name": "Patina " + version, "body": notes, "prerelease": "-" in version}
    existing = find_draft(tag)
    if existing:
        # An interrupted upload may have a subset. Never remove unexpected files.
        inventory(existing["id"], files)
        method, endpoint = "PATCH", f"{RELEASES}/{existing['id']}"
        payload = fields
    else:
        method, endpoint = "POST", RELEASES
        payload = dict(fields, tag_name=tag, draft=True)

    check_tag(tag)
    result = subprocess.run(["gh", "api", "--method", method, endpoint, "--input", "-"],
                            input=json.dumps(payload), check=True, text=True, stdout=subprocess.PIPE)
    draft = json.loads(result.stdout)
    if (draft["draft"] is not True or draft["tag_name"] != tag
            or (existing and draft["id"] != existing["id"])):
        raise ValueError(f"unexpected release returned for {tag}")

    # Replace only this version's six files. Verify the server's final state independently.
    check_metadata(tag, draft["id"], fields)
    subprocess.run(["gh", "release", "upload", tag, "--clobber", *map(str, files.values())], check=True)
    verify_assets(draft["id"], files)
    check_metadata(tag, draft["id"], fields)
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
