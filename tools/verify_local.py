#!/usr/bin/env python3
"""Run the Linux merge checks from the repository root, with timed logs under target/local-gate.

Requires the Linux CI prerequisites, PyYAML, Mesa, Chromium and Playwright.
See docs/HANDOFF.md. No workflow dispatch, tag or external publication.
"""

import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import verify_local_gpu as gpu


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"
WEB = TARGET / "web-dist"
PLAYER = "scene,aseprite-native,sprite-import,input,tilemap,animator,script,text,materials,accessibility"

# .github/workflows/ci.yml, check-and-test. These are argv, never shell input.
# Keep runner provisioning and hosted-only commands out of the local check.
PRELIMINARY = (
    "python3 -W error .github/scripts/test_report_test_failure.py",
    "python3 -W error -B tools/test_verify_local_gpu_parity.py",
    "python3 -W error -B tools/test_verify_local_schedule.py",
    "python3 -W error -B -m unittest discover -s tools/net_verify -p 'test_*.py'",
    "python3 -W error -B -m unittest discover -s tools/release_bundle -p 'test_*.py'",
    "cargo fmt --all -- --check",
)
NATIVE_CLIPPY = (
    "cargo clippy --workspace --all-targets --features \"net,debug,steam\" -- -D warnings",
    "cargo clippy --locked -p engine_platform --all-targets --features linux-portal -- -D warnings",
)
PORTAL = (
    "cargo test --locked -p engine_platform --features linux-portal",
)
CROSS_CHECKS = (
    "cargo clippy --workspace --lib --examples --exclude xtask --exclude engine_steam --target wasm32-unknown-unknown -- -D warnings",
    ".github/scripts/check-tooling-boundary.sh",
    "cargo clippy --locked -p engine_mesh -p engine_render -p engine --features \"engine/mesh3d,engine_render/mesh3d\" --all-targets -- -D warnings",
    "cargo clippy --locked -p engine_mesh -p engine_render -p engine --features \"engine/mesh3d,engine_render/mesh3d\" --lib --examples --target wasm32-unknown-unknown -- -D warnings",
)
FEATURE_TESTS = (
    "cargo test --locked -p engine --features mesh3d --example first_light_3d",
    "cargo test --locked -p engine_text -p engine_ui --features engine_ui/i18n",
    "cargo test --locked -p engine --features i18n --example ui_audio",
    "cargo check --locked -p engine --features i18n --example ui_audio --target wasm32-unknown-unknown",
    "cargo xtask loc-check crates/engine/examples/ui_audio_locales en crates/engine/examples/ui_audio_locales/content",
    "cargo test --locked -p engine_audio --features adaptive --test adaptive",
    "cargo test --locked -p engine --features adaptive-audio --lib acoustics",
    "cargo test --locked -p engine_sprite --features animator,sprite-import --test animator_binding",
    "node --test tools/performance_verify/browser_report.test.mjs",
    "cargo test --locked -p engine_render -p engine_core --features profiling --lib",
)
WORKSPACE_BUILD = (
    "cargo build --locked --workspace --bins --examples --features debug",
)
WORKSPACE_AND_NETWORK = (
    "python3 .github/scripts/report-test-failure.py --idle-seconds 600 --total-seconds 1500 cargo test --locked --workspace",
    "cargo clippy --locked -p engine_net --features quic --all-targets -- -D warnings",
    "cargo test --locked -p engine_net --features quic",
    "cargo test --locked -p engine_net --features test-hooks --lib pinned_",
)
DESTRUCTION_AND_MINIMAL = (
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
)
SIZE_REPORT = "cargo run -p xtask -- size-report --release"
FRAMES = (
    ("navigation_town", "nav"),
    ("town_day", "town-example"),
    ("dynamics_depot", "dynamic-physics"),
    ("echo_quarry", "adaptive-audio"),
    ("authored_scene", PLAYER),
)


def wasm_plan(metadata):
    """Warm repeated, identical feature sets. Never union feature lists."""
    groups, examples = {}, {}
    try:
        engine, = (p for p in metadata["packages"] if p["name"] == "engine")
        for target in engine["targets"]:
            kinds = target["kind"]
            if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
                raise ValueError("Invalid Cargo target kind")
            if "example" not in kinds:
                continue
            name = target["name"]
            features = target.get("required-features", [])
            if not isinstance(name, str) or not name or name in examples:
                raise ValueError(f"Invalid or duplicate engine example: {name!r}")
            if not isinstance(features, list) or not all(isinstance(f, str) and f for f in features):
                raise ValueError(f"Invalid required features for {name}")
            examples[name] = features
            groups.setdefault(tuple(features), []).append(name)
    except (TypeError, KeyError) as error:
        raise ValueError("Invalid Cargo metadata for engine examples") from error
    if not examples:
        raise ValueError("No engine examples in Cargo metadata")

    builds = []
    for features, names in groups.items():
        if len(names) > 1:
            command = ["cargo", "build", "--locked", "--package", "engine",
                       "--target", "wasm32-unknown-unknown", "--profile", "wasm-release"]
            for name in sorted(names):
                command.extend(["--example", name])
            if features:
                command.extend(["--features", ",".join(features)])
            builds.append(tuple(command))
    return dict(sorted(examples.items())), sorted(builds, key=lambda argv: (argv.count("--example"), argv))


def cpu_pressure_us():
    """Linux host time with runnable work waiting for a CPU. Evidence only."""
    try:
        content = Path("/proc/pressure/cpu").read_text(encoding="ascii")
        match = re.search(r"^some\b[^\n]*\btotal=(\d+)\b", content, re.M)
        return int(match[1]) if match else None
    except (OSError, ValueError):
        return None


def tree():
    subprocess.run(["git", "diff", "--quiet"], check=True)
    if subprocess.check_output(["git", "ls-files", "-o", "--exclude-standard"]):
        raise RuntimeError("Stage all source files first. The SDK includes only indexed files.")
    return subprocess.check_output(["git", "write-tree"], text=True).strip()


def elapsed(start):
    return (time.monotonic_ns() - start) // 1_000_000


class StepFailed(RuntimeError):
    """One mirrored command failed. Other independent legs still run."""


class Gate:
    def __init__(self):
        self.start = time.monotonic_ns()
        stamp = datetime.now(timezone.utc)
        self.output = TARGET / "local-gate" / stamp.strftime("%Y%m%dT%H%M%S.%fZ")
        self.output.mkdir(parents=True)
        self.report = {"started": stamp.isoformat(), "tree": tree(), "gate_pid": os.getpid(),
                       "steps": [], "status": "running"}
        prior = gpu.prior_red_runs(self.output.parent, self.report["tree"])
        self.report.update(prior_red_runs=prior, deviations=gpu.DEVIATIONS, red_legs=[])
        for failed in prior:
            print(f"Warning: same tree failed in {failed['run']}: {failed['steps']}", file=sys.stderr)
        self.runner = os.environ.get("CARGO_TARGET_WASM32_WASIP1_RUNNER")
        self.env = gpu.base_environment(os.environ)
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
        return self.execute(argv, env)

    @contextmanager
    def _record(self, argv, env, step=None, lane=None):
        # A single event loop owns the step list, log numbers and report.tmp,
        # including when two independent Cargo profiles are building at once.
        name = shlex.join(map(str, argv))
        log = self.output / f"{len(self.report['steps']) + 1:03}.log"
        row = {"command": name, "log": log.name, "status": "running",
               "started_ms": elapsed(self.start)}
        if step:
            row.update(leg=step.leg, step=step.name, hosted_job=step.hosted_job,
                       hosted_step=step.hosted_step, argv=argv, env_delta=env)
        if lane:
            row.update(lane=lane, argv=list(map(str, argv)), env_delta=env)
        self.report["steps"].append(row)
        start = time.monotonic_ns()
        pressure = cpu_pressure_us()
        try:
            self.save()
            print(f"[{elapsed(self.start) / 1000:.1f}s] {log.name}  {name}", flush=True)
            space = os.statvfs("/")
            used = space.f_blocks - space.f_bfree
            if 10 * used > 9 * (used + space.f_bavail):
                raise RuntimeError("Root exceeds 90% usage. Prune stale outputs before building.")
            yield row, log
            if row["exit_code"]:
                raise subprocess.CalledProcessError(row["exit_code"], argv)
            row["status"] = "passed"
        except asyncio.CancelledError:
            # Both children can fail before the first error reaches TaskGroup.
            code = row.get("exit_code")
            stopped = code == -signal.SIGKILL and row.get("cancel_requested")
            if code and not stopped:
                row.update(status="failed", error=f"Process exited with {code} during cancellation")
            else:
                row.update(status="cancelled", error="Parallel build interrupted")
            raise
        except BaseException as error:
            row.update(status="failed", error=str(error) or type(error).__name__)
            if log.exists():
                with log.open("rb") as out:
                    out.seek(max(0, log.stat().st_size - 4096))
                    print(out.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            row["elapsed_ms"] = elapsed(start)
            end = cpu_pressure_us()
            if pressure is not None and end is not None and end >= pressure:
                row["cpu_pressure_us"] = end - pressure
            self.save()

    def execute(self, argv, env, step=None, baseline=None):
        with self._record(argv, env, step) as (row, log):
            with log.open("wb") as out:
                result = subprocess.run(argv, env={**self.env, **env}, stdin=subprocess.DEVNULL,
                                        stdout=out, stderr=subprocess.STDOUT)
            row["exit_code"] = result.returncode
            if step:
                contents = log.read_text(encoding="utf-8", errors="replace")
                details, errors = gpu.evidence(step.leg, step.name, contents, baseline)
                row.update(details)
                # Some tests still render with just the backend selector.
                # A successful readback cannot prove the full GPU cfg was set.
                required = step.env.copy()
                if step.leg in ("gl", "vulkan"):
                    required.update(ENGINE_GPU_TESTS="1", PATINA_REQUIRE_PINNED_SHA256="1")
                for key, value in required.items():
                    if env.get(key) != value:
                        errors.append(f"Invalid environment evidence for {key}: "
                                      f"expected {value!r}, got {env.get(key)!r}")
                adapter = re.search(r"llvmpipe \(LLVM [^)]+\)", contents)
                if adapter:
                    self.report["host"]["adapter"] = adapter.group()
                if result.returncode:
                    errors.insert(0, f"exit {result.returncode}")
                if errors:
                    raise StepFailed(f"{step.leg}/{step.name}: " + ", ".join(errors))
        return log

    def _wasm_groups(self):
        argv = ("cargo", "metadata", "--locked", "--no-deps", "--format-version", "1")
        env = {"RUSTFLAGS": "-D warnings"}
        with self._record(argv, env) as (row, log):
            with log.open("wb") as out:
                result = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=out, env={**self.env, **env})
            row["exit_code"] = result.returncode
            result.check_returncode()
            metadata = json.loads(result.stdout)
            examples, groups = wasm_plan(metadata)
            target = metadata.get("target_directory")
            if not isinstance(target, str) or Path(target) != TARGET:
                raise ValueError(f"Expected one Cargo target at {TARGET}, got {target!r}")
            row.update(target_directory=target, example_features=examples)
            # There are three pre-test windows. Remaining groups are
            # still built, one example at a time, by the size report.
            scheduled = groups[:3]
            row["groups"] = [list(cmd) for cmd in scheduled]
            return iter(scheduled)

    def jobs(self):
        value = self.env["CARGO_BUILD_JOBS"]
        return int(value) if value.isdecimal() else 1

    def overlap(self, native, web, **env):
        # Limit total jobs to the same budget as a serial invocation. No
        # unbounded fan-out. Finish both streams before returning to the gate.
        jobs = self.jobs()
        if jobs < 4:
            for argv in (*native, *web):
                self.run(*argv, **env)
            return

        live = {"native", "web"}
        stopping = False

        async def build(lane, commands, budget):
            nonlocal stopping
            try:
                for argv in commands:
                    if stopping:
                        return
                    limit = jobs if len(live) == 1 else budget
                    settings = dict(env, CARGO_BUILD_JOBS=str(limit))
                    with self._record(argv, settings, lane=lane) as (row, log):
                        with log.open("wb") as out:
                            child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out,
                                                     stderr=subprocess.STDOUT, start_new_session=True,
                                                     env={**self.env, **settings})
                        # Keep the group leader waitable until its children
                        # have been stopped, so its ID cannot be reused.
                        status = None
                        try:
                            flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
                            while (status := os.waitid(os.P_PID, child.pid, flags)) is None:
                                await asyncio.sleep(0.05)
                        except asyncio.CancelledError:
                            # Check for an already-dead peer before requesting
                            # cancellation. In particular, keep a prior SIGKILL
                            # as a failure. A later -9 does not prove its cause.
                            status = os.waitid(os.P_PID, child.pid, flags)
                            row["cancel_requested"] = status is None
                            raise
                        finally:
                            if not status or status.si_code != os.CLD_EXITED or status.si_status:
                                try:
                                    os.killpg(child.pid, signal.SIGKILL)
                                except ProcessLookupError:
                                    pass
                            row["exit_code"] = child.wait()
            except BaseException:
                stopping = True
                raise
            finally:
                live.remove(lane)

        async def both():
            loop = asyncio.get_running_loop()
            previous = signal.getsignal(signal.SIGTERM)
            loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
            try:
                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(build("web", web, jobs // 2))
                    tasks.create_task(build("native", native, jobs - jobs // 2))
            except ExceptionGroup as errors:
                reasons = ", ".join(map(str, errors.exceptions))
                raise RuntimeError("Parallel builds failed: " + reasons) from errors
            finally:
                loop.remove_signal_handler(signal.SIGTERM)
                signal.signal(signal.SIGTERM, previous)

        asyncio.run(both())

    def linux(self):
        self.run("rustc", "--version")
        self.run("node", "--version")

        def serial(commands):
            for command in commands:
                self.run(*shlex.split(command), RUSTFLAGS="-D warnings")

        serial(PRELIMINARY)

        # Cache only the Cargo compilation. The original size-report below
        # still discovers, builds, binds, compresses and checks every example.
        warm = self._wasm_groups() if self.jobs() >= 4 else iter(())

        def build_window(commands):
            group = next(warm, None)
            if group:
                self.overlap(tuple(map(shlex.split, commands)), (group,), RUSTFLAGS="-D warnings")
            else:
                serial(commands)

        # Join before the portal, workspace and transport tests with deadlines.
        build_window(NATIVE_CLIPPY)
        serial(PORTAL)
        build_window(CROSS_CHECKS)
        serial(FEATURE_TESTS)
        build_window(WORKSPACE_BUILD)
        serial(WORKSPACE_AND_NETWORK)
        self.overlap(tuple(map(shlex.split, DESTRUCTION_AND_MINIMAL)),
                     (shlex.split(SIZE_REPORT),), RUSTFLAGS="-D warnings")
        self.run("python3", "-B", "-m", "unittest", "discover", "-s", "tools/distribution")
        deny = shutil.which("cargo-deny", path=self.env["PATH"]) or TARGET / "local-tools/bin/cargo-deny"
        if not Path(deny).exists():
            self.run("cargo", "install", "--locked", "--root", TARGET / "local-tools",
                     "cargo-deny", "--version", "0.22.3")
        self.run(deny, "check", "licenses", "bans", "sources")

    def mirror(self):
        # Run alone. The GPU cfg changes in-place cargo outputs, and Studio,
        # timing probes, Xvfb and AT-SPI must not race a build or one another.
        host = self.report["host"]
        host["loadavg"] = list(os.getloadavg())
        rows = list(gpu.steps(ROOT, self.output, host["icd"], host["runner"]))
        baseline = gpu.load_baseline(rows)
        red = self.report["red_legs"]
        for step in rows:
            if step.leg in red:
                continue
            argv, env = gpu.invocation(step, self.output)
            try:
                self.execute(argv, env, step, baseline[f"{step.leg}/{step.name}"])
            except StepFailed as error:
                print(error, file=sys.stderr, flush=True)
                red.append(step.leg)
                self.save()
        if red:
            raise StepFailed("Failed local CI legs: " + ", ".join(red))

    def frames(self, work):
        # Run measurements serially, after all builds for the scene have stopped.
        dest = self.env["PATINA_BROWSER_ARTIFACTS"]
        for scene, features in FRAMES:
            crossing = scene == "authored_scene"
            release = ["--release"] if crossing else []
            native = ("cargo", "build", "--locked", "-p", "engine", "--example", scene,
                      "--features", f"profiling,{features}", *release)
            web = ("cargo", "run", "--locked", "-p", "xtask", "--", "web-build",
                   "--profile-frames", "--example", scene, *release)
            if crossing:
                # Only Crossing builds native in release and xtask in debug.
                self.overlap((native,), (web,))
            else:
                self.run(*native)
                self.run(*web)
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
        base = ("cargo", "build", "--locked", "--release", "-p", "engine", "--example")
        native, web = [(*base, "overworld")], []
        for suffix, extra in [("", ""), ("_dynamics", ",dynamic-physics"), ("_destruction", ",destruction-2d")]:
            scene = "authored_scene" + suffix
            native.append((*base, scene, "--features", PLAYER + extra))
            web.append(("cargo", "run", "--locked", "--release", "-p", "xtask", "--",
                        "web-build", "--example", scene, "--release"))
        if self.jobs() < 4:
            self.run(*native[0])
            for player, site in zip(native[1:], web, strict=True):
                self.run(*player)
                self.run(*site)
        else:
            self.overlap(native, web)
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
            self.report["host"] = gpu.preflight(ROOT, self.env, self.runner)
            self.report["host"]["cargo_build_jobs"] = self.env["CARGO_BUILD_JOBS"]
            self.save()
            self.linux()
            self.mirror()
            with tempfile.TemporaryDirectory(dir=self.output) as scratch:
                self.frames(Path(scratch))
                self.bundle(Path(scratch))
            if tree() != self.report["tree"]:
                raise RuntimeError("Source changed during verification. Run again on the final tree.")
            self.report["status"] = "passed"
        except BaseException as error:
            self.report.update(status="failed", error=str(error) or type(error).__name__)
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
