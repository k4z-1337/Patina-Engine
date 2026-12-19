"""Prepare matched local Windows or Linux clients. This does not build, run or upload them."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT, text=True).strip()


def bundle(revision, native, site, windows, sides, destination):
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("use the full client revision")
    tree = git("rev-parse", f"{revision}^{{tree}}")
    if git("diff", "--name-only", revision, "--", "Cargo.toml", "Cargo.lock", "crates",
           "tools/render_bench/Cargo.toml", "tools/render_bench/src"):
        raise ValueError("build inputs changed relative to the client revision")
    files = {name:(HERE/name).read_bytes() for name in
             ("compare.py", "pixels.py", "run.py", "browser.mjs", "RUN.md")}
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        files[name] = (PROJECT/name).read_bytes()
    for side in sides.lower():
        exe = "render-bench-3d-" + side + (".exe" if windows else "")
        binary = (native/exe).read_bytes()
        wasm_name = f"bench_{side}_bg.wasm"
        wasm = (site/wasm_name).read_bytes()
        if not binary.startswith(b"MZ" if windows else b"\x7fELF") or not wasm.startswith(b"\0asm"):
            raise ValueError(f"wrong file type for {side}")
        if any(revision.encode() not in data for data in (binary, wasm)):
            raise ValueError(f"{side} client revision absent, build with PATINA_GATE_REVISION")
        files[exe] = binary
        files["site/" + wasm_name] = wasm
        glue = f"bench_{side}.js"
        files["site/" + glue] = (site/glue).read_bytes()
    metadata = dict(schema=1, revision=revision, tree=tree, sides=sides,
                    devices=["integrated", "5080"] if windows else ["integrated", "software"],
                    platform="Windows x64" if windows else "Linux x64",
                    lock_sha256=sha256((PROJECT/"Cargo.lock").read_bytes()).hexdigest(),
                    files={name:sha256(data).hexdigest() for name, data in sorted(files.items())})
    files["bundle.json"] = (json.dumps(metadata, indent=2) + "\n").encode()
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = (0o100755 if name.startswith("render-bench-") else 0o100644) << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    with ZipFile(destination) as archive:
        if archive.testzip() is not None or any(archive.read(k) != v for k, v in files.items()):
            raise ValueError("archive readback failed")
    print(sha256(destination.read_bytes()).hexdigest(), destination.name, sep="  ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("revision", help="full Git SHA embedded by the clients")
    p.add_argument("native", type=Path, help="directory with release executables")
    p.add_argument("site", type=Path, help="directory with matching bindgen outputs")
    p.add_argument("output", type=Path, help="new zip file")
    p.add_argument("--windows", action="store_true")
    p.add_argument("--with-a", action="store_true", help="require A and B, with matching revisions")
    args = p.parse_args()
    bundle(args.revision, args.native, args.site, args.windows, "AB" if args.with_a else "B", args.output)
