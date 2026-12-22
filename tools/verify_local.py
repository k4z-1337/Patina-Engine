#!/usr/bin/env python3
"""Run the Linux merge checks from the repository root, with timed logs under target/local-gate.

Use the project's Rust toolchain and installed Linux CI prerequisites including
Chromium and Playwright. No workflow dispatch, tag or external publication.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"
WEB = TARGET / "web-dist"
PLAYER = "scene,aseprite-native,sprite-import,input,tilemap,animator,script,text,materials,accessibility"

# .github/workflows/ci.yml, check-and-test. These are argv, never shell input.
# Keep runner provisioning and hosted-only commands out of the local check.
LINUX = (
    "python3 -W error .github/scripts/test_report_test_failure.py",
    "python3 -W error -B -m unittest discover -s tools/net_verify -p 'test_*.py'",
    "python3 -W error -B -m unittest discover -s tools/release_bundle -p 'test_*.py'",
    "cargo fmt --all -- --check",
    "cargo clippy --workspace --all-targets --features \"net,debug,steam\" -- -D warnings",
    "cargo clippy --locked -p engine_platform --all-targets --features linux-portal -- -D warnings",
    "cargo test --locked -p engine_platform --features linux-portal",
    "cargo clippy --workspace --lib --examples --exclude xtask --exclude engine_steam --target wasm32-unknown-unknown -- -D warnings",
    ".github/scripts/check-tooling-boundary.sh",
    "cargo clippy --locked -p engine_mesh -p engine_render -p engine --features \"engine/mesh3d,engine_render/mesh3d\" --all-targets -- -D warnings",
    "cargo clippy --locked -p engine_mesh -p engine_render -p engine --features \"engine/mesh3d,engine_render/mesh3d\" --lib --examples --target wasm32-unknown-unknown -- -D warnings",
    "cargo test --locked -p engine --features mesh3d --example first_light_3d",
    # On its own, so that no other crate turns the 3D components on or off.
    "cargo clippy --locked -p engine_scene --features mesh3d --all-targets -- -D warnings",
    "cargo test --locked -p engine_scene --features mesh3d --lib --test scene3d --test component_policy",
    "cargo test --locked -p engine_core --features mesh3d --lib content3d",
    "cargo test --locked -p engine_scene --test component_policy --test transform_spaces --test edit_3d --test field_rules",
    "cargo clippy --locked -p engine_assets --features mesh3d --all-targets -- -D warnings",
    "cargo clippy --locked -p engine_assets --features mesh3d --lib --target wasm32-unknown-unknown -- -D warnings",
    "cargo test --locked -p engine_assets --features mesh3d --lib",
    "cargo test --locked -p engine_text -p engine_ui --features engine_ui/i18n",
    "cargo test --locked -p engine --features i18n --example ui_audio",
    "cargo check --locked -p engine --features i18n --example ui_audio --target wasm32-unknown-unknown",
    "cargo xtask loc-check crates/engine/examples/ui_audio_locales en crates/engine/examples/ui_audio_locales/content",
    "cargo test --locked -p engine_audio --features adaptive --test adaptive",
    "cargo test --locked -p engine --features adaptive-audio --lib acoustics",
    "cargo test --locked -p engine_sprite --features animator,sprite-import --test animator_binding",
    "node --test tools/performance_verify/browser_report.test.mjs",
    "cargo test --locked -p engine_render -p engine_core --features profiling --lib",
    "cargo build --locked --workspace --bins --examples --features debug",
    "python3 .github/scripts/report-test-failure.py --idle-seconds 600 --total-seconds 1500 cargo test --locked --workspace",
    "cargo clippy --locked -p engine_net --features quic --all-targets -- -D warnings",
    "cargo test --locked -p engine_net --features quic",
    "cargo test --locked -p engine_net --features test-hooks --lib pinned_",
    "tools/check_destruction_off.sh",
    "cargo clippy --locked -p engine_destruction --all-targets --all-features -- -D warnings",
    "cargo test --locked -p engine_destruction --all-features",
    "cargo clippy --locked -p engine_destruction_2d --all-targets --features ecs -- -D warnings",
    "cargo test --locked -p engine_destruction_2d --features ecs",
    "cargo clippy --locked -p engine_destruction_2d --all-targets --features art-files -- -D warnings",
    "cargo test --locked -p engine_destruction_2d --features art-files --lib",
    "cargo clippy --locked -p engine_destruction_2d --features art-files --target wasm32-unknown-unknown -- -D warnings",
    "cargo clippy --locked -p engine_physics_rapier3d --all-targets -- -D warnings",
    "cargo clippy --locked -p engine_physics_rapier3d --all-targets --features solver -- -D warnings",
    "cargo test --locked -p engine_physics_rapier3d --features solver",
    "cargo clippy --locked -p engine_destruction_3d --all-targets -- -D warnings",
    "cargo test --locked -p engine_destruction_3d",
    "cargo check --locked -p engine --features destruction",
    "cargo clippy --locked -p engine --features destruction-2d --lib --tests --example breaking_wall -- -D warnings",
    "cargo test --locked -p engine --features destruction-2d,save --lib destruction2d",
    "cargo test --locked -p engine --features destruction-2d --example breaking_wall",
    "cargo check -p engine --no-default-features --features \"sprites,audio\"",
    "cargo check -p engine --no-default-features --features \"sprites,audio\" --target wasm32-unknown-unknown",
    "cargo run -p xtask -- size-report --release",
)
FRAMES = (
    ("navigation_town", "nav"),
    ("town_day", "town-example"),
    ("dynamics_depot", "dynamic-physics"),
    ("echo_quarry", "adaptive-audio"),
    ("authored_scene", PLAYER),
)


def tree():
    subprocess.run(["git", "diff", "--quiet"], check=True)
    if subprocess.check_output(["git", "ls-files", "-o", "--exclude-standard"]):
        raise RuntimeError("Stage all source files first. The SDK includes only indexed files.")
    return subprocess.check_output(["git", "write-tree"], text=True).strip()


def elapsed(start):
    return (time.monotonic_ns() - start) // 1_000_000


class Gate:
    def __init__(self):
        self.start = time.monotonic_ns()
        stamp = datetime.now(timezone.utc)
        self.output = TARGET / "local-gate" / stamp.strftime("%Y%m%dT%H%M%S.%fZ")
        self.output.mkdir(parents=True)
        self.report = {"started": stamp.isoformat(), "tree": tree(), "steps": [], "status": "running"}
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("PATINA_")}
        for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUST_LOG", "WGPU_BACKEND"):
            self.env.pop(key, None)
        runtime = self.output / "runtime"
        runtime.mkdir(mode=0o700)
        self.env.update(CARGO_TARGET_DIR=str(TARGET), CARGO_INCREMENTAL="0",
                        CARGO_PROFILE_DEV_DEBUG="0", CARGO_PROFILE_TEST_DEBUG="0",
                        XDG_RUNTIME_DIR=str(runtime), PYTHONDONTWRITEBYTECODE="1")
        self.env.setdefault("CARGO_BUILD_JOBS", "8")
        self.env.update(PATINA_PLAYWRIGHT_ROOT=os.environ.get("PATINA_PLAYWRIGHT_ROOT", str(TARGET / "browser-tools")),
                        PATINA_BROWSER_ARTIFACTS=str(self.output / "frames"), PATINA_SOFTWARE_GPU="1")
        self.env.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(TARGET / "browser-tools/browsers"))
        print("Local verification", self.output, self.report["tree"], flush=True)
        self.save()

    def save(self):
        self.report["elapsed_ms"] = elapsed(self.start)
        path = self.output / "report.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.report, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    def run(self, *argv, **env):
        name = shlex.join(map(str, argv))
        log = self.output / f"{len(self.report['steps']) + 1:03}.log"
        row = {"command": name, "log": log.name, "status": "running"}
        self.report["steps"].append(row)
        self.save()
        print(f"[{elapsed(self.start) / 1000:.1f}s] {log.name}  {name}", flush=True)
        start = time.monotonic_ns()
        try:
            space = os.statvfs("/")
            used = space.f_blocks - space.f_bfree
            if 10 * used > 9 * (used + space.f_bavail):
                raise RuntimeError("Root exceeds 90% usage. Prune stale outputs before building.")
            with log.open("wb") as out:
                subprocess.run(argv, env={**self.env, **env}, check=True,
                               stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
            row["status"] = "passed"
        except BaseException:
            row["status"] = "failed"
            if log.exists():
                with log.open("rb") as out:
                    out.seek(max(0, log.stat().st_size - 4096))
                    print(out.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            row["elapsed_ms"] = elapsed(start)
            self.save()
        return log

    def linux(self):
        self.run("rustc", "--version")
        self.run("node", "--version")
        for command in LINUX:
            self.run(*shlex.split(command), RUSTFLAGS="-D warnings")
        self.run("python3", "-B", "-m", "unittest", "discover", "-s", "tools/distribution")
        deny = shutil.which("cargo-deny") or TARGET / "local-tools/bin/cargo-deny"
        if not Path(deny).exists():
            self.run("cargo", "install", "--locked", "--root", TARGET / "local-tools",
                     "cargo-deny", "--version", "0.22.3")
        self.run(deny, "check", "licenses", "bans", "sources")
        # The portable storage fixtures have their own job on hosted runners.
        runner = self.env.get("CARGO_TARGET_WASM32_WASIP1_RUNNER") or shutil.which("wasmtime")
        self.run("cargo", "test", "--locked", "-p", "engine_upgrade", "--lib", "--test", "owner_outputs",
                 "--target", "wasm32-wasip1", RUSTFLAGS="-D warnings",
                 CARGO_TARGET_WASM32_WASIP1_RUNNER=runner or str(TARGET / "wasmtime/v51.0.1/wasmtime"))
        self.run("cargo", "test", "--locked", "-p", "engine_assets", "--features", "mesh3d",
                 "--target", "wasm32-wasip1", "--lib", RUSTFLAGS="-D warnings",
                 CARGO_TARGET_WASM32_WASIP1_RUNNER=runner or str(TARGET / "wasmtime/v51.0.1/wasmtime"))
        self.run("cargo", "clippy", "--locked", "-p", "engine_mesh", "--all-targets",
                 "--target", "wasm32-wasip1", "--", "-D", "warnings")
        self.run("cargo", "test", "--locked", "-p", "engine_mesh", "--target", "wasm32-wasip1",
                 "--lib", "--tests", RUSTFLAGS="-D warnings",
                 CARGO_TARGET_WASM32_WASIP1_RUNNER=runner or str(TARGET / "wasmtime/v51.0.1/wasmtime"))
        self.run("cargo", "test", "--locked", "-p", "engine_scene", "--features", "materials",
                 "--target", "wasm32-wasip1", "--test", "storage_baseline", "--test", "transform_spaces",
                 "--test", "edit_3d", "--test", "field_rules",
                 RUSTFLAGS="-D warnings",
                 CARGO_TARGET_WASM32_WASIP1_RUNNER=runner or str(TARGET / "wasmtime/v51.0.1/wasmtime"))
        self.run("cargo", "test", "--locked", "-p", "engine_scene", "--features", "mesh3d",
                 "--target", "wasm32-wasip1", "--lib", "--test", "scene3d", "--test", "component_policy",
                 "--test", "edit_3d", "--test", "field_rules",
                 RUSTFLAGS="-D warnings",
                 CARGO_TARGET_WASM32_WASIP1_RUNNER=runner or str(TARGET / "wasmtime/v51.0.1/wasmtime"))
        self.run("cargo", "test", "--locked", "-p", "engine_core", "--features", "mesh3d",
                 "--target", "wasm32-wasip1", "--lib", "content3d",
                 RUSTFLAGS="-D warnings",
                 CARGO_TARGET_WASM32_WASIP1_RUNNER=runner or str(TARGET / "wasmtime/v51.0.1/wasmtime"))
        # Studio's tests build without its desktop-only half.
        self.run("cargo", "test", "--locked", "-p", "engine_editor", "--target", "wasm32-wasip1",
                 "--lib", "--tests", RUSTFLAGS="-D warnings",
                 CARGO_TARGET_WASM32_WASIP1_RUNNER=runner or str(TARGET / "wasmtime/v51.0.1/wasmtime"))
        # The hosted gpu-tests job. Without these variables the test skips when it finds no GPU.
        for backend in ("vulkan", "gl"):
            for test in (["engine_editor", "--test", "m7_renderer_controls"],
                         ["engine_mcp", "--test", "stdio", "renderer3d_controls::"],
                         ["engine_mcp", "--lib", "renderer3d::tests::"],
                         ["engine_render", "--features", "mesh3d", "--test", "gpu_authored_assets",
                          "--test", "gpu_authored_lights", "--test", "gpu_authored_order"]):
                self.run("cargo", "test", "--locked", "-p", *test, "--", "--test-threads=1", "--show-output",
                         RUSTFLAGS="-D warnings", ENGINE_GPU_TESTS="1",
                         WGPU_BACKEND=backend, PATINA_EXPECT_GPU_BACKEND=backend,
                         EGL_PLATFORM="surfaceless", LIBGL_ALWAYS_SOFTWARE="1")

    def frames(self, work):
        # Run measurements serially, after all builds for the scene have stopped.
        dest = self.env["PATINA_BROWSER_ARTIFACTS"]
        for scene, features in FRAMES:
            crossing = scene == "authored_scene"
            release = ["--release"] if crossing else []
            self.run("cargo", "build", "--locked", "-p", "engine", "--example", scene,
                     "--features", f"profiling,{features}", *release)
            self.run("cargo", "run", "--locked", "-p", "xtask", "--", "web-build",
                     "--profile-frames", "--example", scene, *release)
            if crossing:
                self.run("cargo", "build", "--locked", "-p", "engine_mcp", "--bin", "patina-mcp")
                build = ("python3", "-B", "tools/export_verify/build_scenes.py", "target/debug/patina-mcp")
                native = self.run(*build, work / "desktop", "crossing", "linux",
                                  PATINA_NATIVE_PLAYER=str(TARGET / "release/examples" / scene))
                web = self.run(*build, work / "browser", "crossing", "web",
                               PATINA_WEB_PLAYER=str(WEB / scene))
                game, site = [Path(log.read_text().strip().splitlines()[-1]) for log in (native, web)]
                self.run("cmp", game / "assets/scene.json", site / "assets/scene.json")
                check = "tools/performance_verify/authored.mjs"
                self.run("xvfb-run", "-a", "node", check, game / "firefly-crossing", "vulkan", dest,
                         LIBGL_ALWAYS_SOFTWARE="1")
                for move in ([], ["--right"]):
                    self.run("xvfb-run", "-a", "node", check, site, "webgpu", dest, *move, PATINA_HEADED_GPU="1")
                    self.run("node", check, site, "webgl2", dest, *move)
            else:
                self.run("xvfb-run", "-a", "python3", "tools/performance_verify/native.py",
                         TARGET / "debug/examples" / scene, dest, WGPU_BACKEND="vulkan", LIBGL_ALWAYS_SOFTWARE="1")
                self.run("xvfb-run", "-a", "node", "tools/performance_verify/browser.mjs",
                         WEB / scene, "webgpu", PATINA_HEADED_GPU="1")
                self.run("node", "tools/performance_verify/browser.mjs", WEB / scene, "webgl2")

    def bundle(self, work):
        # Build uninstrumented players last. Never package the profiled web bundle.
        self.run("cargo", "build", "--locked", "--release", "--workspace", "--bins")
        self.run("cargo", "build", "--locked", "--release", "-p", "engine", "--example", "overworld")
        for suffix, extra in [("", ""), ("_dynamics", ",dynamic-physics"), ("_destruction", ",destruction-2d")]:
            scene = "authored_scene" + suffix
            self.run("cargo", "build", "--locked", "--release", "-p", "engine", "--example", scene,
                     "--features", PLAYER + extra)
            self.run("cargo", "run", "--locked", "--release", "-p", "xtask", "--",
                     "web-build", "--example", scene, "--release")
        self.run("python3", "-B", "tools/distribution/authored_smoke.py", TARGET / "release/patina-mcp",
                 work / "author", ROOT / "testdata/aseprite", "--verify-desktop",
                 PATINA_NATIVE_PLAYER=str(TARGET / "release/examples/authored_scene"),
                 PATINA_WEB_PLAYER=str(WEB / "authored_scene"))
        bundle = ("python3", "-B", "tools/distribution/bundle.py")
        archives = work / "archives"
        self.run(*bundle, "pack", "--dev-run", "1", "--binary-dir", TARGET / "release", "--out", archives)
        self.run("xvfb-run", "-a", *bundle, "verify", "--dev-run", "1", "--archives", archives,
                 "--scratch", work / "extracted", "--render", LIBGL_ALWAYS_SOFTWARE="1")
        for receipt in archives.glob("*.sha256"):
            shutil.copy2(receipt, self.output)

    def verify(self):
        try:
            self.linux()
            with tempfile.TemporaryDirectory(dir=self.output) as scratch:
                self.frames(Path(scratch))
                self.bundle(Path(scratch))
            if tree() != self.report["tree"]:
                raise RuntimeError("Source changed during verification. Run again on the final tree.")
            self.report["status"] = "passed"
        except BaseException as error:
            self.report.update(status="failed", error=str(error))
            raise
        finally:
            self.save()
            print(f"{self.report['status'].upper()} in {self.report['elapsed_ms'] / 60000:.2f} min",
                  self.output / "report.json", flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    if not sys.platform.startswith("linux"):
        sys.exit("Run this gate on Linux.")
    Gate().verify()
