"""Assemble and verify a single, relocatable Patina Studio + Engine SDK download."""

import argparse
import hashlib
import json
import os
import platform
import plistlib
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile

from authored_smoke import HOST_DESKTOP_TARGETS, author, verify_desktop_export
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLATFORMS = {
    ("Linux", "x86_64"): "linux-x86_64",
    ("Windows", "amd64"): "windows-x86_64",
    ("Darwin", "arm64"): "macos-aarch64",
}
TOOLS = {
    "patina-studio": "patina-studio",
    "patina-mcp": "tools/patina-mcp",
    "patina-save": "tools/patina-save",
    "patina-debug-capture": "tools/patina-debug-capture",
    "patina-proxy-fit": "tools/patina-proxy-fit",
    "xtask": "tools/patina-build",
    "examples/overworld": "examples/overworld",
}
PLAYER_FILES = ("index.html", "authored_scene.js", "authored_scene_bg.wasm", "icon-192.png", "icon-512.png", "manifest.webmanifest")
# Scenes with destructibles export with the player built with destruction; every other scene
# keeps the plain player, which carries no destruction code.
DESTRUCTION_PLAYER_FILES = ("index.html", "authored_scene_destruction.js", "authored_scene_destruction_bg.wasm",
                            "icon-192.png", "icon-512.png", "manifest.webmanifest")
# Scenes with authored rigid bodies or hinge joints and no destructibles export with the player
# built with the 2D dynamics solver; the plain player carries no solver.
DYNAMICS_PLAYER_FILES = ("index.html", "authored_scene_dynamics.js", "authored_scene_dynamics_bg.wasm",
                         "icon-192.png", "icon-512.png", "manifest.webmanifest")
SDK_FILES = {
    # Local references from the shipped guides, including the exact CI configurations.
    ".github/workflows/browser-2d.yml", ".github/workflows/performance-2d.yml",
    ".github/workflows/ci.yml", ".github/workflows/release.yml", "docs/build-plan.md", "docs/isometric.md",
    "docs/play-and-repair.md",
    "docs/authoring-checks.md", "tools/export_verify/crossing.py",
    "docs/ai-preview.md", "docs/design/references/simple-map.png",
    "docs/frame-budgets.md", "docs/material-authoring.md", "docs/destruction.md", "docs/sprite-animator.md", "docs/game-accessibility.md",
    "docs/crash-replay.md", "docs/dynamics-spike.md", "docs/networking.md", "docs/rig2d.md", "docs/spline-terrain.md", "docs/sprite-import.md",
    "docs/renderer-head-to-head.md", "docs/netem-soak.md", "docs/project-upgrades.md",
    "docs/lean-3d-gate.md", "docs/lean-3d-results.md", "docs/lean-3d-a.md",
    ".cargo/config.toml", "Cargo.toml", "Cargo.lock", "README.md", "CHANGELOG.md",
    "LICENSE-MIT", "LICENSE-APACHE", "ARCHITECTURE.md", "STATUS.md", "TODO.md",
    "CONTRIBUTING.md", "AGENTS.md", "docs/HANDOFF.md", "docs/LOCALIZATION.md", "docs/save-slots.md",
    "docs/design/EDITOR_DESIGN.md", "docs/design/SCRIPTING_DESIGN.md", "docs/design/NETWORKING_DESIGN.md",
    "tools/distribution/README.md", "tools/distribution/QUICKSTART.md",
}


def version_notes(tag, manifest, changelog):
    return build_version(tag, None, manifest, changelog)[1]


def build_version(tag, dev_run, manifest, changelog):
    """Resolve either an explicit tag with real notes or a numbered CI snapshot."""
    core = tomllib.loads(manifest)["workspace"]["package"]["version"]
    if dev_run is not None:
        if tag is not None or not re.fullmatch(r"[1-9][0-9]*", dev_run):
            raise ValueError("development builds need a positive run number and no explicit tag")
        core = core.partition("-")[0]
        tag = f"v{core}-dev.{dev_run}"
    elif not tag:
        raise ValueError("expected a release tag or development run number")
    # Cargo may already carry the full prerelease or just the common SDK base.
    match = re.fullmatch(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?", tag)
    if not match or core not in (tag[1:], ".".join(match.groups()[:3])):
        raise ValueError(f"release tag {tag!r} does not match workspace version {core}")
    prerelease = match[4]
    if prerelease and any(len(p) > 1 and p.startswith("0") and p.isdigit() for p in prerelease.split(".")):
        raise ValueError("invalid numeric prerelease identifier")
    sections = re.split(r"(?m)^## \[([^]\n]+)\][^\n]*\n", changelog)
    sections = dict(zip(sections[1::2], sections[2::2]))
    notes = sections.get(tag[1:]) or (sections.get("Unreleased") if prerelease else None)
    if not notes or not notes.strip():
        if dev_run is not None and "Unreleased" in sections:
            return tag, f"Development build {tag}.\n"
        raise ValueError(f"missing release notes in CHANGELOG.md for {tag}")
    return tag, notes.strip() + "\n"


def workspace_data(sdk, *, target=None, features=()):
    args = ["cargo", "metadata", "--locked", "--format-version", "1"]
    if target:
        args += ["--filter-platform", target, "--features", ",".join(features)]
    else:
        args += ["--no-deps"]
    return json.loads(subprocess.check_output(args, cwd=sdk))


def copy_sdk(sdk):
    members = [Path(p["manifest_path"]).parent.relative_to(ROOT).as_posix() + "/"
               for p in workspace_data(ROOT)["packages"]]
    # Rust tests load the starter and its replay relative to the SDK workspace.
    # The editable project at the archive root can be moved or changed independently.
    prefixes = tuple(members + [
        "testdata/", "docs/adr/", "docs/studio-design/", "docs/screenshots/", "docs/design/studio-",
        "docs/benchmarks/renderer-head-to-head/",
        "tools/distribution/templates/", "tools/distribution/replay/",
        "tools/authoring_verify/", "tools/distribution/recipes/",
    ])
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    for name in files:
        if name in SDK_FILES or name.startswith(prefixes):
            dest = sdk / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name == "tools/distribution/QUICKSTART.md":
                # The original becomes the archive README. Only this nested copy
                # needs links relative to sdk/tools/distribution/.
                guide = (ROOT / name).read_text(encoding="utf-8")
                dest.write_text(guide.replace("](sdk/", "](../../"), encoding="utf-8")
            else:
                shutil.copy2(ROOT / name, dest)


def notice_packages():
    # Keep workspace defaults for Studio and the tools. Like xtask, read the
    # player examples' required features from their manifest.
    with (ROOT / "crates/engine/Cargo.toml").open("rb") as source:
        examples = {e["name"]: e for e in tomllib.load(source)["example"]}
    features = sorted({
        "engine/" + feature
        for player in ("authored_scene", "authored_scene_dynamics", "authored_scene_destruction")
        for feature in examples[player]["required-features"]
    })
    rustc = subprocess.check_output(["rustc", "-vV"], text=True)
    host = re.search(r"(?m)^host: (.+)$", rustc)[1].strip()
    packages = {}
    for target in (host, "wasm32-unknown-unknown"):
        data = workspace_data(ROOT, target=target, features=features)
        packages.update((p["id"], p) for p in data["packages"] if p["source"])
    return [packages[key] for key in sorted(packages)]


def copy_notices(dest):
    """Include license declarations and the publisher's accompanying license/notice files."""
    dest.mkdir()
    entries = []
    for package in notice_packages():
        name = f'{package["name"]}-{package["version"]}'
        source = Path(package["manifest_path"]).parent
        names = [p for p in source.iterdir() if p.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE"))]
        if package.get("license_file"):
            declared = source / package["license_file"]
            if declared not in names and declared.is_file():
                names.append(declared)
        for path in names:
            to = dest / name / path.name
            to.parent.mkdir(exist_ok=True)
            if path.is_dir():
                shutil.copytree(path, to)
            else:
                shutil.copy2(path, to)
        entries.append({"crate": name, "license": package["license"], "repository": package["repository"]})
    (dest / "crates.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def host_platform():
    return PLATFORMS[(platform.system(), platform.machine().lower())]


def package_name(tag):
    return f"patina-{tag[1:]}-{host_platform()}"


def archive_name(tag):
    return package_name(tag) + (".zip" if os.name == "nt" else ".tar.gz")


def assemble_macos_app(stage, tag):
    app = stage / "Patina Studio.app"
    executables = app / "Contents" / "MacOS"
    executables.mkdir(parents=True)
    base_version = tag[1:].split("-", 1)[0]
    info = {
        "CFBundleExecutable": "patina-studio",
        "CFBundleIdentifier": "io.github.mclol0.patina-studio",
        "CFBundleName": "Patina Studio",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": base_version,
        "CFBundleVersion": base_version,
        "NSHighResolutionCapable": True,
    }
    with (app / "Contents" / "Info.plist").open("wb") as output:
        plistlib.dump(info, output)
    # Also keep the documented CLI entry points. The video helper must sit beside Studio.
    for launcher in (stage / "patina-studio", stage / "tools/patina-debug-capture"):
        installed = executables / launcher.name
        launcher.rename(installed)
        launcher.symlink_to(os.path.relpath(installed, launcher.parent))
    subprocess.run(["codesign", "--force", "--sign", "-", executables / "patina-debug-capture"], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", app], check=True)
    subprocess.run(["codesign", "--verify", "--strict", app], check=True)


def archive_payload(stage, temp, windows):
    if windows:
        archive = temp / "payload.zip"
        # Cargo packages preserve upstream file dates. ZIP stores years 1980 through 2107.
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED,
                             strict_timestamps=False) as output:
            for entry in sorted(stage.rglob("*")):
                output.write(entry, entry.relative_to(stage.parent))
        return archive
    return Path(shutil.make_archive(str(temp / "payload"), "gztar", stage.parent, stage.name))


def build(tag, binary_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        stage = Path(temporary) / package_name(tag)
        stage.mkdir()
        copy_sdk(stage / "sdk")
        suffix = ".exe" if os.name == "nt" else ""
        for source, dest in TOOLS.items():
            destination = stage / (dest + suffix)
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(binary_dir / (source + suffix), destination)
        for web, files in (("player", PLAYER_FILES), ("player-dynamics", DYNAMICS_PLAYER_FILES),
                           ("player-destruction", DESTRUCTION_PLAYER_FILES)):
            built = binary_dir.parent / "web-dist" / files[1].removesuffix(".js")
            (stage / web).mkdir()
            for name in files:
                shutil.copy2(built / name, stage / web / name)
        for example, installed in (("authored_scene", "patina-player"),
                                   ("authored_scene_dynamics", "patina-player-dynamics"),
                                   ("authored_scene_destruction", "patina-player-destruction")):
            shutil.copy2(
                binary_dir / ("examples/" + example + suffix),
                stage / "player" / (installed + suffix),
            )
        if platform.system() == "Darwin":
            assemble_macos_app(stage, tag)
        for name in ("LICENSE-MIT", "LICENSE-APACHE"):
            shutil.copy2(ROOT / name, stage / name)
        shutil.copy2(HERE / "QUICKSTART.md", stage / "README.md")
        shutil.copytree(HERE / "templates", stage / "templates")
        shutil.copytree(HERE / "replay", stage / "examples" / "starter-replay")
        copy_notices(stage / "third-party")
        (stage / "VERSION").write_text(tag[1:] + "\n", encoding="ascii")
        archive = out / archive_name(tag)
        built = archive_payload(stage, Path(temporary), windows=os.name == "nt")
        digest = checksum(built)
        built.replace(archive)
        (out / (archive.name + ".sha256")).write_text(f"{digest}  {archive.name}\n", encoding="ascii")
        print(f"{archive}: {digest}")


def local_assets(tag, root):
    """Keep each runner's pair separate so one upload cannot overwrite another."""
    files = {}
    if {p.name for p in root.iterdir()} != {"patina-" + p for p in PLATFORMS.values()}:
        raise ValueError("expected one download artifact for each desktop platform")
    for platform in PLATFORMS.values():
        folder = root / ("patina-" + platform)
        extension = ".zip" if platform.startswith("windows-") else ".tar.gz"
        archive = folder / f"patina-{tag[1:]}-{platform}{extension}"
        pair = {archive.name, archive.name + ".sha256"}
        if {p.name for p in folder.iterdir()} != pair:
            raise ValueError(f"expected exactly {sorted(pair)} in {folder}")
        check_archive(archive)
        for name in sorted(pair):
            files[name] = folder / name
    return files


def candidate_checksums(tag, root):
    files = local_assets(tag, root)
    return [path.read_text(encoding="ascii").strip() for path in files.values()
            if path.suffix == ".sha256"]


def check_archive(path):
    sidecar = path.with_name(path.name + ".sha256").read_text(encoding="ascii")
    if sidecar.strip() != f"{checksum(path)}  {path.name}":
        raise ValueError(f"SHA-256 mismatch for {path.name}")


# Keep the Quickstart's read-only export example covered by the extracted bundle smoke.
STARTER_PREVIEW = {"name": "scene_export", "arguments": {
    "expected_revision": "0", "target": "web", "dry_run": True,
}}


def verify_mcp(executable, project, cwd):
    scene = "scenes/meadowbrook.scene.json"
    requests = [
        {"id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "Patina release smoke", "version": "1"},
        }},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/call", "params": {"name": "scene_summary", "arguments": {}}},
        {"id": 3, "method": "tools/call", "params": STARTER_PREVIEW},
    ]
    payload = "".join(json.dumps({"jsonrpc": "2.0", **request}) + "\n" for request in requests)
    result = subprocess.run(
        [executable, "--stdio", "--project", project, "--scene", scene],
        cwd=cwd, input=payload, text=True, stdout=subprocess.PIPE, check=True, timeout=30,
    )
    responses = [json.loads(line) for line in result.stdout.splitlines()]
    results = {r["id"]: r["result"]["structuredContent"] for r in responses if r.get("id") in (2, 3)}
    summary, plan = results[2], results[3]
    if not (plan["dry_run"] and plan["ready"] and "behaviors/guide.pscript" in plan["scripts"]):
        raise ValueError(f"the bundled starter is not ready for web export: {plan}")
    template = json.loads((project / scene).read_text(encoding="utf-8"))
    if summary["name"] != template["name"] or summary["entity_count"] != len(template["entities"]):
        raise ValueError("the MCP server did not inspect the bundled scene")


# The destruction proofs' settled states 600 ticks after their smoke hits
# (tools/export_verify/README.md): the recipe wall, the dollhouse from a cooked file, and the
# wall its own script breaks when the player interacts.
SETTLED = {
    "wall": (["--smoke-hit", "1,100,90,explosive,60000"],
             "destruction=0xf3a52dd6e81add87 destruction_tick=600 intact=180 falling=0 rubble=70"),
    "cooked": (["--smoke-hit", "2,230,192,explosive,60000"],
               "destruction=0x9acde81a0317bdc3 destruction_tick=600 intact=50 falling=0 rubble=4"),
    "scripthit": (["--smoke-interact"],
                  "destruction=0x9c1fe4eb35ddb243 destruction_tick=600 intact=126 falling=0 rubble=124"),
}


def verify_destruction_export(bundle, where, suffix):
    """Export the destruction proofs through the installed patina-mcp, which must find the
    bundled destruction players on its own, and break them in the exported desktop games."""
    mcp = bundle / "tools" / ("patina-mcp" + suffix)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PATINA_WEB_PLAYER", "PATINA_NATIVE_PLAYER"))}
    build = HERE.parent / "export_verify" / "build_scenes.py"
    player = checksum(bundle / "player" / ("patina-player-destruction" + suffix))
    wasm = "authored_scene_destruction_bg.wasm"
    for kind, (hit, settled) in SETTLED.items():
        def export(target):
            out = subprocess.check_output([sys.executable, build, mcp, where / f"{kind}-{target}", kind, target],
                                          cwd=where, env=env, text=True, timeout=300)
            return Path(out.strip())

        web = export("web")
        if checksum(web / wasm) != checksum(bundle / "player-destruction" / wasm):
            raise ValueError("installed authoring tool used a different destruction web player")
        if (web / "authored_scene_bg.wasm").exists():
            raise ValueError("a destructible scene exported with the plain web player")
        if kind == "cooked" and not (web / "assets" / "structures" / "dollhouse.structure.json").is_file():
            raise ValueError("the web export does not carry the cooked structure file")
        desktop = export(HOST_DESKTOP_TARGETS[platform.system()])
        binaries = [p for p in desktop.rglob("*") if p.is_file() and checksum(p) == player]
        if len(binaries) != 1:
            raise ValueError(f"the desktop {kind} export does not carry the bundled destruction player: {binaries}")
        smoke = subprocess.check_output([binaries[0], "--smoke-ticks", "600", *hit],
                                        cwd=where, text=True, timeout=120, stderr=subprocess.PIPE)
        if settled not in smoke:
            raise ValueError(f"the exported {kind} did not break and settle as pinned: {smoke}")
        print(f"Exported and broke the {kind} destructible at {desktop}: {smoke.strip()}")


def verify_dynamics_export(bundle, where, suffix):
    """Export testdata's crate yard through the installed patina-mcp, which must find the bundled
    dynamics players on its own, and step it in the exported desktop game to the digest Studio's
    Play and MCP's debug_session reach (testdata/dynamics/yard/digests.json)."""
    mcp = bundle / "tools" / ("patina-mcp" + suffix)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PATINA_WEB_PLAYER", "PATINA_NATIVE_PLAYER"))}
    build = HERE.parent / "export_verify" / "build_scenes.py"
    pinned = json.loads((ROOT / "testdata" / "dynamics" / "yard" / "digests.json").read_text(encoding="utf-8"))
    settled = f"dynamics={pinned['digests']['600']} dynamics_steps=600 bodies=6"
    player = checksum(bundle / "player" / ("patina-player-dynamics" + suffix))
    wasm = "authored_scene_dynamics_bg.wasm"

    def export(target):
        out = subprocess.check_output([sys.executable, build, mcp, where / f"yard-{target}", "yard", target],
                                      cwd=where, env=env, text=True, timeout=300)
        return Path(out.strip())

    web = export("web")
    if checksum(web / wasm) != checksum(bundle / "player-dynamics" / wasm):
        raise ValueError("installed authoring tool used a different dynamics web player")
    if (web / "authored_scene_bg.wasm").exists() or (web / "authored_scene_destruction_bg.wasm").exists():
        raise ValueError("a scene with rigid bodies exported with another web player")
    desktop = export(HOST_DESKTOP_TARGETS[platform.system()])
    binaries = [p for p in desktop.rglob("*") if p.is_file() and checksum(p) == player]
    if len(binaries) != 1:
        raise ValueError(f"the desktop yard export does not carry the bundled dynamics player: {binaries}")
    smoke = subprocess.check_output([binaries[0], "--smoke-ticks", "600"], cwd=where, text=True, timeout=120,
                                    stderr=subprocess.PIPE)
    if settled not in smoke:
        raise ValueError(f"the exported yard did not step as pinned: {smoke}")
    print(f"Exported and stepped the crate yard at {desktop}: {smoke.strip().splitlines()[-1]}")


def export_template(bundle, where, suffix, template):
    """Export both targets with the installed players and relocate the complete desktop game."""
    project = where / template
    shutil.copytree(bundle / "templates" / template, project)
    host = HOST_DESKTOP_TARGETS[platform.system()]
    calls = [{"name": "scene_export", "arguments": {"expected_revision": "0", "target": target}}
             for target in ("web", host)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PATINA_WEB_PLAYER", "PATINA_NATIVE_PLAYER"))}
    web, native = json.loads(subprocess.check_output(
        [bundle / "tools" / ("patina-mcp" + suffix), "--batch", "--project", project, "--write"],
        input=json.dumps(calls), cwd=where, env=env, text=True, timeout=120, stderr=subprocess.PIPE))
    site = project / web["directory"]
    desktop = project / native["directory"]
    game = where / f"standalone-{template.lower()}"
    shutil.copytree(desktop, game)
    entry = game / (project / native["entry"]).relative_to(desktop)
    if host == "macos":
        binary, = [game / path for path in native["files"] if "/Contents/MacOS/" in path]
        assets = entry / "Contents" / "Resources" / "assets"
    else:
        binary = entry
        assets = game / "assets"
    for exported, installed in [(site / "authored_scene_bg.wasm", "authored_scene_bg.wasm"),
                                (binary, "patina-player" + suffix)]:
        if checksum(exported) != checksum(bundle / "player" / installed):
            raise ValueError(f"{template} export did not use the bundled {installed}")
    for name in ("scene.json", "patina/starter_atlas.png"):
        if checksum(assets / name) != checksum(site / "assets" / name):
            raise ValueError(f"{template} web and desktop exports disagree on {name}")
    scene = json.loads((assets / "scene.json").read_text(encoding="utf-8"))
    manifest = json.loads((project / "patina.project.json").read_text(encoding="utf-8"))
    original = json.loads((project / manifest["default_scene"]).read_text(encoding="utf-8"))
    if (scene["scene"]["tile_layers"] != original["tile_layers"]
            or scene["scene"]["entities"].keys() != original["entities"].keys()):
        raise ValueError(f"{template} export changed the starter map or entity IDs")
    return project, scene, binary, host


def verify_crossing(bundle, where, suffix):
    _, scene, binary, host = export_template(bundle, where, suffix, "FireflyCrossing")
    if scene["scene"]["properties"]["game_projection"] != "isometric_2_to_1":
        raise ValueError("Firefly Crossing lost its game projection")
    smoke = subprocess.check_output([binary, "--smoke-ticks", "180", "--smoke-move", "1,0"],
                                    cwd=where, text=True, timeout=120, stderr=subprocess.PIPE)
    if not re.search(r"^PATINA_AUTHORED_SCENE_READY .* particles=[1-9][0-9]* .* player=104,-104 point_lights=1 ", smoke, re.MULTILINE):
        raise ValueError(f"Firefly Crossing did not reach the lit wall with live particles: {smoke}")
    print(f"Exported Firefly Crossing for web and {host} and reached the wall: {smoke.strip()}")


def verify_meadowbrook(bundle, where, suffix):
    project, scene, binary, host = export_template(bundle, where, suffix, "Meadowbrook")
    guide = "behaviors/guide.pscript"
    if scene["scripts"][guide].encode("utf-8") != (project / guide).read_bytes():
        raise ValueError("Meadowbrook export changed the guide script")

    # Walk diagonally past Rowan into the painted wall below the cottage.
    smoke = subprocess.check_output([binary, "--smoke-ticks", "115", "--smoke-move", "-11,-6",
                                     "--smoke-interact", "--smoke-interact"],
                                    cwd=where, text=True, timeout=120, stderr=subprocess.PIPE)
    if re.findall(r"^PATINA_DIALOGUE (.*)$", smoke, re.MULTILINE) != [
        "Rowan: Welcome to Meadowbrook! The old bridge is east of here.",
        "Rowan: Take care near the tall grass north of the path!",
    ]:
        raise ValueError(f"Meadowbrook guide did not greet then give the hint: {smoke}")
    player = re.search(r"^PATINA_AUTHORED_SCENE_READY .* player=([^,\s]+),(\S+)", smoke, re.MULTILINE)
    if not player or not -192 <= float(player[1]) <= -170 or float(player[2]) != -8:
        raise ValueError(f"Meadowbrook player did not stop at the painted wall: {smoke}")
    print(f"Exported Meadowbrook for web and {host} and played the standalone game: {smoke.strip()}")


def verify_notices(directory):
    """Check actual browser dependencies after extraction, independent of the host graph."""
    entries = json.loads((directory / "crates.json").read_text(encoding="utf-8"))
    crates = {entry["crate"] for entry in entries}
    if len(crates) != len(entries):
        raise ValueError("duplicate third-party notice entries")
    for name in ("console_error_panic_hook", "console_log", "js-sys", "wasm-bindgen", "web-sys"):
        # Cargo versions can contain hyphens. A prefix alone also matches sibling
        # crates such as wasm-bindgen-macro.
        package = re.compile(re.escape(name) + r"-[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")
        versions = [crate for crate in crates if package.fullmatch(crate)]
        if not versions:
            raise ValueError(f"missing browser dependency notice for {name}")
        for crate in versions:
            for license_file in ("LICENSE-APACHE", "LICENSE-MIT"):
                if not (directory / crate / license_file).read_bytes():
                    raise ValueError(f"empty {license_file} for {crate}")


def verify_helpers(bundle, where, suffix):
    """Exercise installed commands outside the bundle, without requiring FFmpeg or a display."""
    tools = bundle / "tools"
    for name, command in (("patina-save", "inspect"), ("patina-proxy-fit", "check")):
        help_text = subprocess.check_output([tools / (name + suffix), "--help"], cwd=where,
                                            text=True, timeout=30)
        if f"{name} {command}" not in help_text:
            raise ValueError(f"unexpected {name} usage: {help_text}")
    # Even inside a valid checkout, a copied build tool must report its missing SDK.
    partial = where / "incomplete" / "tools"
    partial.mkdir(parents=True)
    build = shutil.copy2(tools / ("patina-build" + suffix), partial)
    result = subprocess.run([build, "web-build", "--example", "distribution_probe"],
                            cwd=bundle / "sdk", text=True, capture_output=True, timeout=30)
    if result.returncode == 0 or "Missing SDK" not in result.stderr:
        raise ValueError(f"build tool did not diagnose missing SDK: {result.stderr}")
    # Pause before sending a frame. The worker acknowledges the epoch without encoding video.
    capture = tools / ("patina-debug-capture" + suffix)
    reply = subprocess.check_output([capture, "2", "2", where], cwd=where,
                                    input=b"P" + struct.pack("<QQ", 0, 7), timeout=30)
    if reply.splitlines() != [b"EMPTY 7"]:
        raise ValueError(f"unexpected capture worker reply: {reply!r}")


def verify(tag, archives, scratch, render):
    archive = archives / archive_name(tag)
    check_archive(archive)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        where = Path(temp).resolve()
        if os.name == "nt":
            with zipfile.ZipFile(archive) as source:
                source.extractall(where)
        else:
            with tarfile.open(archive, "r:gz") as source:
                source.extractall(where, filter="data")
        bundle = where / package_name(tag)
        if (bundle / "VERSION").read_text().strip() != tag[1:]:
            raise ValueError("extracted bundle version mismatch")
        if platform.system() == "Darwin":
            subprocess.run(["codesign", "--verify", "--strict", bundle / "Patina Studio.app"], check=True)
        verify_notices(bundle / "third-party")
        sdk = bundle / "sdk"
        workspace_data(sdk)
        suffix = ".exe" if os.name == "nt" else ""
        studio = bundle / ("patina-studio" + suffix)
        project = bundle / "templates" / "Meadowbrook"
        verify_helpers(bundle, where, suffix)
        mcp = bundle / "tools" / ("patina-mcp" + suffix)
        verify_mcp(mcp, project, where)
        game = author(mcp, where / "authored-project", sdk / "testdata" / "aseprite")
        if checksum(game / "authored_scene_bg.wasm") != checksum(bundle / "player" / "authored_scene_bg.wasm"):
            raise ValueError("installed authoring tool used a different player")
        desktop, desktop_bin = verify_desktop_export(mcp, where / "authored-project")
        if checksum(desktop_bin) != checksum(bundle / "player" / ("patina-player" + suffix)):
            raise ValueError("installed authoring tool used a different native player")
        # Run the exported standalone desktop game from a clean directory outside the project and SDK.
        standalone = where / "standalone-game"
        shutil.copytree(desktop, standalone)
        standalone_bin = standalone / desktop_bin.relative_to(desktop)
        smoke = subprocess.check_output([standalone_bin, "--smoke-ticks", "6"], cwd=where, text=True, timeout=30)
        if "PATINA_AUTHORED_SCENE_READY actors=1 hitboxes=1 tilemaps=1" not in smoke:
            raise ValueError(f"standalone exported desktop game failed smoke check: {smoke}")
        print(f"Packaged and reloaded authored scenes at {game} and {desktop}: {smoke.strip()}")
        verify_destruction_export(bundle, where, suffix)
        verify_dynamics_export(bundle, where, suffix)
        verify_meadowbrook(bundle, where, suffix)
        verify_crossing(bundle, where, suffix)
        report = subprocess.check_output([studio, "--project", project, "--verify-replay",
                                          bundle / "examples" / "starter-replay"], cwd=where, text=True)
        if "Verified 1 checkpoints across 60 fixed ticks." not in report:
            raise ValueError(f"unexpected Studio replay result: {report}")
        print(report, end="")
        if render:
            screenshot = where / "studio.png"
            subprocess.run([studio, "--headless", "--project", project, "--play", "--size", "640x360",
                            "--screenshot", screenshot], cwd=where, check=True, timeout=120)
            with screenshot.open("rb") as img:
                header = img.read(24)
            if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:]) != (640, 360):
                raise ValueError("Studio did not render the requested 640×360 PNG")
        # A new example that exists only in the extracted SDK catches accidental use of the producer checkout.
        examples = sdk / "crates" / "engine" / "examples"
        shutil.copy2(examples / "clear.rs", examples / "distribution_probe.rs")
        subprocess.run([bundle / "tools" / ("patina-build" + suffix), "web-build", "--example", "distribution_probe",
                        "--release"], cwd=where, check=True)
        output = Path(workspace_data(sdk)["target_directory"]) / "web-dist" / "distribution_probe"
        if not (output / "index.html").is_file() or not any(output.rglob("*.wasm")):
            raise ValueError("the extracted SDK did not export a playable web sample")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    notes = command.add_parser("notes")
    pack = command.add_parser("pack")
    pack.add_argument("--binary-dir", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    test = command.add_parser("verify")
    test.add_argument("--archives", type=Path, required=True)
    test.add_argument("--scratch", type=Path, required=True)
    test.add_argument("--render", action="store_true")
    check = command.add_parser("checksums", help="verify all three downloaded archive pairs offline")
    check.add_argument("--artifacts", type=Path, required=True)
    for action in (notes, pack, test, check):
        version = action.add_mutually_exclusive_group(required=True)
        version.add_argument("--tag")
        version.add_argument("--dev-run", help="use a numbered development build for an untagged run")
    args = parser.parse_args()
    tag, release_notes = build_version(args.tag, args.dev_run, (ROOT / "Cargo.toml").read_text(encoding="utf-8"),
                                       (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    if args.command == "notes":
        print(release_notes, end="")
    elif args.command == "pack":
        build(tag, args.binary_dir.resolve(), args.out.resolve())
    elif args.command == "checksums":
        for line in candidate_checksums(tag, args.artifacts):
            print(line)
    else:
        verify(tag, args.archives, args.scratch, args.render)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, subprocess.SubprocessError, shutil.Error) as error:
        message = f"release bundle: {type(error).__name__}: {error}"
        # A failed command's own words, so the annotation says why without the job log.
        for stream in ("stdout", "stderr"):
            text = getattr(error, stream, None)
            if isinstance(text, bytes):
                text = text.decode("utf-8", "replace")
            if text and text.strip():
                message += f"\n{stream} (last 2000 characters):\n{text.strip()[-2000:]}"
        if os.environ.get("GITHUB_ACTIONS") == "true":
            escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::error title=Patina package::{escaped}", flush=True)
        sys.exit(message)
