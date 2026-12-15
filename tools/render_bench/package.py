#!/usr/bin/env python3
"""Builds the renderer head-to-head package: one folder (and a zip of it) that runs the whole
comparison on a machine with no Rust toolchain.

    python3 tools/render_bench/package.py --out DIR [--platform windows-x86_64]

The folder holds the suite and renderer binaries, the pre-extracted Meadowbrook scene, the
launch scripts, README.txt, the licenses and SHA256SUMS.txt. It builds each binary in turn
(each renderer binary with its own features) and prints the package zip's SHA-256 last.
"""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXE = ".exe" if os.name == "nt" else ""

# (cargo features, binary, name in the package). Each renderer binary links one renderer only.
BUILDS = [
    ("timestamps", "render-bench-current", "render-bench-current-timed"),
    ("current", "render-bench-current", "render-bench-current"),
    ("lean", "render-bench-lean", "render-bench-lean"),
    ("", "render-bench-suite", "render-bench-suite"),
    ("meadowbrook", "render-bench-extract-meadowbrook", None),
]


def default_platform():
    system = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}.get(platform.system(), platform.system().lower())
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}.get(machine, machine)
    return f"{system}-{arch}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def commit_id():
    return os.environ.get("PATINA_BUILD_COMMIT") or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def cargo_env():
    """The build's environment: the commit the binaries record and, on Windows, the static C
    runtime, so a package built here matches CI's and needs no Visual C++ redistributable."""
    env = os.environ.copy()
    env["PATINA_BUILD_COMMIT"] = commit_id()
    if os.name == "nt" and "crt-static" not in env.get("RUSTFLAGS", ""):
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-feature=+crt-static").strip()
    return env


def cargo_build(features, binary, target_dir):
    cmd = ["cargo", "build", "--release", "--locked", "--target-dir", target_dir, "-p", "render_bench", "--bin", binary]
    if features:
        cmd += ["--features", features]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, env=cargo_env())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--platform", default=default_platform())
    parser.add_argument("--target-dir", default=os.environ.get("CARGO_TARGET_DIR", os.path.join(ROOT, "target")))
    args = parser.parse_args()

    name = f"patina-render-bench-{args.platform}"
    pkg = os.path.join(os.path.abspath(args.out), name)
    if os.path.exists(pkg):
        shutil.rmtree(pkg)
    os.makedirs(pkg)
    release = os.path.join(args.target_dir, "release")

    for features, binary, packaged in BUILDS:
        cargo_build(features, binary, args.target_dir)
        built = os.path.join(release, binary + EXE)
        if packaged is None:
            # The extractor reads the template from this checkout, so it runs here, not there.
            subprocess.run([built, os.path.join(pkg, "meadowbrook-scene")], check=True)
            continue
        shutil.copy2(built, os.path.join(pkg, packaged + EXE))

    windows = args.platform.startswith("windows")
    scripts = ["Run-Benchmark.bat", "Run-Quick-Check.bat"] if windows else ["run-benchmark.sh", "run-quick-check.sh"]
    for script in scripts:
        shutil.copy2(os.path.join(HERE, "package", script), os.path.join(pkg, script))
        if not windows:
            os.chmod(os.path.join(pkg, script), 0o755)
    shutil.copy2(os.path.join(HERE, "package", "README.txt"), os.path.join(pkg, "README.txt"))
    for licence in ["LICENSE-APACHE", "LICENSE-MIT"]:
        shutil.copy2(os.path.join(ROOT, licence), os.path.join(pkg, licence))
    commit = commit_id()
    with open(os.path.join(pkg, "BUILD.txt"), "w", newline="\n") as f:
        f.write(f"Patina renderer head-to-head package\nplatform: {args.platform}\ncommit: {commit}\n")

    files = []
    for base, _, names in os.walk(pkg):
        for n in names:
            files.append(os.path.relpath(os.path.join(base, n), pkg).replace(os.sep, "/"))
    files.sort()
    with open(os.path.join(pkg, "SHA256SUMS.txt"), "w", newline="\n") as f:
        for rel in files:
            f.write(f"{sha256(os.path.join(pkg, rel))}  {rel}\n")

    zip_path = pkg + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files + ["SHA256SUMS.txt"]:
            info = zipfile.ZipInfo(f"{name}/{rel}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            # Executable bits for the Linux binaries and scripts.
            mode = os.stat(os.path.join(pkg, rel)).st_mode & 0o777
            info.external_attr = (0o100000 | mode) << 16
            with open(os.path.join(pkg, rel), "rb") as src:
                z.writestr(info, src.read())
    digest = sha256(zip_path)
    with open(zip_path + ".sha256", "w", newline="\n") as f:
        f.write(f"{digest}  {os.path.basename(zip_path)}\n")
    print(f"package folder: {pkg}")
    print(f"package zip:    {zip_path}")
    print(f"sha256:         {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
