"""Hosted commands, Linux prerequisites and evidence for the local merge gate.

The checked-in command table is never generated at run time. The workflow
is read only by the parity tests. Each libtest case is identified by both
its Cargo binary and its name, independent of its build fingerprint.
"""

from dataclasses import dataclass
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


@dataclass(frozen=True)
class Step:
    leg: str
    name: str
    hosted_job: str
    hosted_step: str
    argv: tuple[str, ...]
    env: dict[str, str]


# Each suffix follows 'cargo test --locked -p'. Three native comparisons stay
# in this leg, with the same runner variable as the surrounding WASI tests.
WASI_TESTS = (
    "engine_camera -p engine_mesh --target wasm32-wasip1 --lib --tests",
    "engine_ecs --target wasm32-wasip1 --lib physics2d",
    "engine_physics_rapier2d --features solver --test stack --test polygon --test compound",
    "engine_physics_rapier2d --features solver --target wasm32-wasip1 --test stack --test polygon --test compound",
    "engine_scene --target wasm32-wasip1 --lib command_bus",
    "engine_scene --features materials --target wasm32-wasip1 --test tile_filter_upgrade --test game_projection --test review --test storage_baseline",
    "engine_upgrade --target wasm32-wasip1 --lib --test owner_outputs",
    "engine_save --target wasm32-wasip1 --test portable",
    "engine_core --features profiling --target wasm32-wasip1 --lib profiling",
    "engine_playtest --lib town_gate",
    "engine_playtest --target wasm32-wasip1 --lib",
    "engine_nav --features agents --target wasm32-wasip1 --test agents --test flow_queue --test routing",
    "engine_core --target wasm32-wasip1 --lib projection",
    "engine_core --target wasm32-wasip1 --lib atmosphere",
    "engine_timeline --target wasm32-wasip1 --test gate_intro",
    "engine_core --target wasm32-wasip1 --lib tween",
    "engine_destruction --all-features --target wasm32-wasip1 --test support_graph --test journal --test breakable --test measure",
    "engine_destruction_2d --target wasm32-wasip1 --test dollhouse",
    "engine_destruction_2d --features ecs --target wasm32-wasip1 --test runtime --test runtime_save --test blast",
    "engine_destruction_3d --target wasm32-wasip1",
    "engine_physics_rapier3d --features solver --target wasm32-wasip1 --test gate --test mass",
    "engine_core --features animator --test animator",
    "engine_core --features animator --target wasm32-wasip1 --test animator",
    "engine_script --target wasm32-wasip1 --lib --tests",
    "engine_aseprite --target wasm32-wasip1 --test budget_width",
    "engine_scene --features save --target wasm32-wasip1 --test persistent_entities",
    "engine_scene --features nav --target wasm32-wasip1 --test navigation_sources",
    "engine_ai --features town-example --target wasm32-wasip1 --lib --test decisions",
    "engine_terrain --target wasm32-wasip1 --test painting",
    "engine_scene --features terrain --target wasm32-wasip1 --test terrain_live",
    "engine_core --target wasm32-wasip1 --lib rig2d",
    "engine_core --target wasm32-wasip1 --lib spline_terrain",
    "engine_sprite_import --target wasm32-wasip1 --lib",
    "engine_net --target wasm32-wasip1 --lib",
    "engine_net --target wasm32-wasip1 --test resume_adverse",
    "engine_editor --target wasm32-wasip1 --lib --tests",
)

_REPORT = "python3 .github/scripts/report-test-failure.py"
_GL = dict(WGPU_BACKEND="gl", PATINA_EXPECT_GPU_BACKEND="gl",
           EGL_PLATFORM="surfaceless", LIBGL_ALWAYS_SOFTWARE="1")
_READBACK = {
    "game_view_frame": ("Studio's game frame is the game's 320 x 180 view, upscaled exactly, on {}",
                        "engine_editor --test game_view_frame"),
    "diamond": ("Match Studio picks, imported assets and diamond pixels on {}",
                "engine_editor --lib viewport_gpu::diamond"),
    "tile_filter": ("Compare Studio tile surface selections in Edit and Play on {}",
                    "engine_mcp --test stdio tile_filter"),
    "game_frame": ("Compare the Studio MCP game frame with direct {} readback",
                   "engine_mcp --test stdio game_frame::"),
}


def _gpu_test(packages, *, report=True):
    prefix = _REPORT + " " if report else ""
    return f"{prefix}cargo test --locked -p {packages} -- --test-threads=1 --show-output"


def _step(leg, name, title, command, **env):
    job = {"wasi": "wasi-camera", "studio": "studio-gl-fallback"}.get(leg, "gpu-tests")
    return Step(leg, name, job, title, tuple(shlex.split(command)), dict(RUSTFLAGS="-D warnings", **env))


def steps(root: Path, out: Path, icd: str, runner: str):
    """Yield serial rows in gate order. No workflow text is executed."""
    yield _step("wasi", "clippy", "Clippy (engine_camera & engine_mesh, wasm32-wasip1)",
                "cargo clippy --locked -p engine_camera -p engine_mesh --all-targets --target wasm32-wasip1 -- -D warnings")
    for i, args in enumerate(WASI_TESTS, 1):
        yield _step("wasi", f"t{i:02}", "engine_camera & engine_mesh tests under wasmtime",
                    f"cargo test --locked -p {args}", CARGO_TARGET_WASM32_WASIP1_RUNNER=runner)

    fallback = f"{_REPORT} cargo test --locked -p engine_editor --test studio_gl_fallback -- --ignored --exact"
    yield _step("studio", "headless", "Headless Studio falls back to GL (surfaceless EGL)",
                f"{fallback} studio_falls_back_to_gl_and_draws_meadowbrook_without_vulkan --nocapture")
    yield _step("studio", "xvfb", "Windowed Studio falls back to GL (X11 under Xvfb)",
                f"xvfb-run -a -s '-screen 0 1440x900x24 -nolisten tcp' {fallback} "
                "studio_draws_a_window_without_vulkan --nocapture")
    for name, (title, args) in _READBACK.items():
        yield _step("studio", name, title.format("GL"), _gpu_test(args), **_GL)

    for leg in ("vulkan", "gl"):
        backend = _GL if leg == "gl" else dict(WGPU_BACKEND="vulkan", PATINA_EXPECT_GPU_BACKEND="vulkan",
                                              EGL_PLATFORM="", LIBGL_ALWAYS_SOFTWARE="")
        env = dict(backend, ENGINE_GPU_TESTS="1", VK_DRIVER_FILES=icd, VK_ICD_FILENAMES=icd)
        yield _step(leg, "suites", "GPU suites (readback, look goldens, lighting and camera Off pins, UI, text, tilemap)",
                    _gpu_test("engine_render -p engine_ui -p engine_text -p engine_tilemap --features engine_render/materials",
                              report=False), **env)
        yield _step(leg, "phase_timing", "Split profiled GPU frames at each render phase on this backend",
                    _gpu_test("engine_render --features profiling --test gpu_phase_timing", report=False), **env)
        yield _step(leg, "area_streaming", "Stream Studio-painted area tiles and check every pixel on this backend",
                    _gpu_test("engine --test area_streaming", report=False), **env)
        if leg == "vulkan":
            for name in ("tile_filter", "game_view_frame", "diamond", "game_frame"):
                title, args = _READBACK[name]
                yield _step(leg, name, title.format("Vulkan"), _gpu_test(args), **env)

        # One hosted shell block. Its export applies only after both binaries build.
        title = "Compare Studio checkpoint strips with individual game frames and replay a broken route"
        play = dict(env, PATINA_TEST_GPU="1")
        yield _step(leg, "build_bins", title,
                    "cargo build --locked -p engine_editor --bin patina-studio -p engine_mcp --bin patina-mcp", **play)
        play["PATINA_STUDIO_BIN"] = str(root / "target/debug/patina-studio")
        yield _step(leg, "journey_observation", title, _gpu_test("engine_mcp --test journey --test observation"), **play)
        recipes = shlex.quote(str(out / "gpu" / f"recipes-{leg}"))
        yield _step(leg, "authoring_verify", title,
                    f"python3 -B tools/authoring_verify/run.py --mcp target/debug/patina-mcp --out {recipes} --backend {leg}",
                    **play)
        yield _step(leg, "mesh3d", "GPU 3D M2/M3/M4/M5/M6 Route A2 and two-frame 2D cross-build pin (--features mesh3d)",
                    _gpu_test("engine_render --features mesh3d --test gpu_2d_cross_build_pin --test gpu_3d_m2 "
                              "--test gpu_3d_m3 --test gpu_3d_m4 --test gpu_3d_m5 --test gpu_3d_m6"), **env)
        yield _step(leg, "gpu_layers", "GPU layer and 3D renderer suites (engine_gpu, engine_gpu_3d)",
                    _gpu_test("engine_gpu -p engine_gpu_3d --all-features"), **env)
        yield _step(leg, "render_bench", "Renderer benchmark smoke (tools/render_bench)",
                    _gpu_test("render_bench --features current,meadowbrook"), **env)
        yield _step(leg, "modern_text", "Check modern glyph pixels against the independently rasterized silhouette",
                    _gpu_test("engine_text --features modern-text --test gpu_text --test modern_atlas --test modern_shaping"),
                    **env)
        if leg == "vulkan":
            title = "Exercise a game menu through the native AT-SPI accessibility bus"
            yield _step(leg, "atspi_build", title,
                        "cargo build --locked -p engine --features accessibility --example harbor_menu", **env)
            yield _step(leg, "atspi_run", title, "dbus-run-session -- xvfb-run -a /usr/bin/python3 "
                        "tools/accessibility_verify/desktop.py target/debug/examples/harbor_menu", **env)


TOOLCHAIN = "1.100.1"
WASMTIME = "51.0.1"
RUNNER_HINT = f"Set CARGO_TARGET_WASM32_WASIP1_RUNNER to a working wasmtime {WASMTIME} executable."
ICD_DIR = Path("/usr/share/vulkan/icd.d")
MESA_EGL = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
MESA_PACKAGES = ("mesa-vulkan-drivers", "libgl1-mesa-dri", "libegl-mesa0")
STRIP_PREFIXES = (
    "PATINA_", "WGPU_", "VK_", "EGL_", "LIBGL_", "MESA_", "LP_", "GALLIUM_",
    "__EGL_", "__GLX_", "RUST_TEST_", "CARGO_PROFILE_",
)
STRIP_KEYS = {
    "ENGINE_GPU_TESTS", "DISPLAY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS",
    "RUSTFLAGS", "RUST_LOG", "RUSTDOCFLAGS", "RUSTC", "RUSTDOC", "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER", "CARGO_ENCODED_RUSTFLAGS", "CARGO_ENCODED_RUSTDOCFLAGS",
    "CARGO_BUILD_RUSTFLAGS", "CARGO_BUILD_RUSTDOCFLAGS", "CARGO_BUILD_RUSTC",
    "CARGO_BUILD_RUSTDOC", "CARGO_BUILD_RUSTC_WRAPPER", "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
    "CARGO_BUILD_TARGET", "PYTHONOPTIMIZE",
    # These optional proof writers are outside the hosted test receipt.
    "M2_PROOF_PNG", "M3_PROOF_PNG", "M4_PROOF_PNG", "M5_PROOF_PNG", "M6_PROOF_PNG",
}


def base_environment(inherited: dict) -> dict:
    """Call before adding Gate settings, after saving any explicit WASI runner."""
    env = {k: v for k, v in inherited.items()
           if k not in STRIP_KEYS and not k.startswith(STRIP_PREFIXES)
           and not (k.startswith("CARGO_TARGET_") and k.endswith(("_RUSTFLAGS", "_RUNNER")))}
    cargo = str(Path(env.get("HOME") or Path.home()) / ".cargo/bin")
    paths = env.get("PATH", os.defpath).split(os.pathsep)
    env["PATH"] = os.pathsep.join([cargo, *(p for p in paths if p and p != cargo)])
    env["RUSTUP_TOOLCHAIN"] = env.get("RUSTUP_TOOLCHAIN") or TOOLCHAIN
    env["RUSTUP_AUTO_INSTALL"] = "0"
    env["CARGO_TERM_COLOR"] = "never"
    return env


def _missing(item, hint):
    return RuntimeError(f"prerequisite missing: {item}. {hint}")


def _manifest(path, item, hint):
    try:
        library = json.loads(path.read_text(encoding="utf-8"))["ICD"]["library_path"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _missing(item, hint) from error
    if not isinstance(library, str) or not library.strip():
        raise _missing(item, hint)


def _runner(root, path, override):
    # An invalid explicit selection must fail even if another installation works.
    if override is not None:
        candidates = [str(root / override) if "/" in override else override]
    else:
        candidates = ["wasmtime", str(root / f"target/wasmtime/v{WASMTIME}/wasmtime"),
                      str(root / "target/wasmtime/wasmtime")]
    for candidate in candidates:
        executable = shutil.which(candidate, path=path)
        if executable:
            return executable
    raise _missing("wasmtime runner", RUNNER_HINT)


def preflight(root: Path, env: dict, runner_override: str | None) -> dict:
    """Check the exact child environment. The caller adds adapter evidence from test logs."""
    def query(item, hint, *args):
        try:
            return subprocess.run(
                args, cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                text=True, check=True, timeout=15,
            ).stdout.strip()
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise _missing(item, hint) from error

    path = env["PATH"]
    rust_hint = "Check RUSTUP_TOOLCHAIN and put $HOME/.cargo/bin on PATH."
    versions = {}
    for tool in ("cargo", "rustc"):
        version = query(tool, rust_hint, tool, "-V")
        if not version.startswith(tool + " "):
            raise _missing(tool, rust_hint)
        versions[tool] = version
    target = "wasm32-wasip1"
    target_hint = f"Check rustup target add {target} --toolchain {env['RUSTUP_TOOLCHAIN']}."
    libdir = Path(query(target, target_hint, "rustc", "--print", "target-libdir", "--target", target))
    # rustc prints a prospective path even when the target is absent.
    if not libdir.is_absolute() or not any(p.is_file() for p in libdir.glob("libstd-*.rlib")):
        raise _missing(target, target_hint)

    icds = sorted(ICD_DIR.glob("lvp_icd*.json"))
    hint = f"Check mesa-vulkan-drivers and {ICD_DIR}/lvp_icd*.json."
    if not icds:
        raise _missing("lavapipe ICD", hint)
    _manifest(icds[0], f"lavapipe ICD {icds[0]}", hint)
    _manifest(MESA_EGL, f"Mesa EGL {MESA_EGL}", "Check the libegl-mesa0 vendor manifest.")
    for tool, package in (
        ("xvfb-run", "xvfb"), ("Xvfb", "xvfb"), ("xauth", "xauth"),
        ("dbus-run-session", "dbus-daemon"),
        ("/usr/libexec/at-spi-bus-launcher", "at-spi2-core"),
        ("/usr/libexec/at-spi2-registryd", "at-spi2-core"),
    ):
        if not shutil.which(tool, path=path):
            raise _missing(tool, f"Check the {package} installation and PATH.")
    query("/usr/bin/python3 with dbus", "Check python3-dbus for the system interpreter.",
          "/usr/bin/python3", "-I", "-B", "-c", "import dbus")

    runner = _runner(root, path, runner_override)
    version = query("wasmtime --version", RUNNER_HINT, runner, "--version")
    if not re.fullmatch(rf"wasmtime {re.escape(WASMTIME)}(?: \([^()\n]+\))?", version):
        raise _missing(f"wasmtime {WASMTIME} (got {version!r})", RUNNER_HINT)

    packages = {}
    for package in MESA_PACKAGES:
        hint = f"Check the {package} package with dpkg-query -W."
        status = query(package, hint, "dpkg-query", "-W", "-f=${db:Status-Status}\t${Version}", package)
        state, _, installed = status.partition("\t")
        if state != "installed" or not installed:
            raise _missing(package, hint)
        packages[package] = installed
    hint = "Run on a Linux host with glibc and CPU/load information."
    try:
        glibc = os.confstr("CS_GNU_LIBC_VERSION")
        cpus = os.cpu_count()
        loadavg = list(os.getloadavg())
    except (AttributeError, ValueError, OSError) as error:
        raise _missing("host details", hint) from error
    if not glibc or not cpus:
        raise _missing("glibc version" if not glibc else "CPU count", hint)
    return {
        **versions, "toolchain": env["RUSTUP_TOOLCHAIN"], "icd": str(icds[0]),
        "runner": runner, "wasmtime": version, "mesa": packages,
        "kernel": os.uname().release, "cpu_count": cpus, "loadavg": loadavg, "glibc": glibc,
    }


# Local differences are visible in every receipt. The tested arguments and
# the hosted job and step environments are checked independently against CI.
DEVIATIONS = [
    "Default Rust toolchain 1.100.1. See host for the selected versions.",
    "WASI uses debug=0 in place of line tables. Cargo logs omit ANSI colors.",
    "The four --show-output changes apply both here and in CI.",
    "Each mirrored command has a 600 s idle and 1800 s total timeout.",
    "Local GPU readbacks require exact SHA-256 pins on llvmpipe LLVM 22.1.2. Hosted Mesa may differ.",
]
BASELINE = Path(__file__).with_name("verify_local_gpu_tests.json")


def load_baseline(rows):
    """A missing row or an empty cargo-test baseline cannot disable a check."""
    data = json.loads(BASELINE.read_text(encoding="utf-8"))
    expected = {f"{s.leg}/{s.name}" for s in rows}
    if expected != data.keys() or len(expected) != len(rows):
        raise ValueError(f"Check {BASELINE.name} for duplicate or missing steps: {expected ^ data.keys()}")
    for step in rows:
        key = f"{step.leg}/{step.name}"
        tests = data[key]
        if (tests.keys() != {"required", "ignored"}
                or any(not isinstance(names, list) or names != sorted(set(names))
                       or any(not name or "::" not in name for name in names)
                       for names in tests.values())
                or set(tests["required"]).intersection(tests["ignored"])
                or bool(tests["required"]) != ("test" in step.argv)):
            raise ValueError(f"Invalid or missing test names for {key} in {BASELINE.name}")
    return data


def invocation(step, output):
    # Start the whole command in one timed process group, including xvfb-run
    # and dbus-run-session. Keep just one copy of the hosted reporter.
    argv = list(step.argv)
    reporter = shlex.split(_REPORT)
    if reporter[-1] in argv:
        i = argv.index(reporter[-1])
        if not i or argv[i - 1] != reporter[0]:
            raise ValueError(f"Unexpected reporter invocation: {argv}")
        del argv[i - 1:i + 1]
    cmd = [*reporter, "--idle-seconds", "600", "--total-seconds", "1800", *argv]
    env = step.env.copy()
    if step.leg in ("vulkan", "gl"):
        env["PATINA_REQUIRE_PINNED_SHA256"] = "1"
    if "xvfb-run" in argv or "dbus-run-session" in argv:
        # AT-SPI appends its own socket name. Leave room in sockaddr_un.
        runtime = output / ("bus" if "dbus-run-session" in argv else "x11")
        runtime.mkdir(mode=0o700, parents=True)
        env["XDG_RUNTIME_DIR"] = str(runtime)
    return cmd, env


def prior_red_runs(directory, tree):
    """Keep earlier failures visible when a checkout is verified again."""
    red = []
    for path in sorted(directory.glob("*/report.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(f"Cannot read previous gate report {path}: {error}", file=sys.stderr)
            continue
        if report.get("tree") != tree:
            continue
        # Frame and package checks have a numbered log but no mirror leg.
        # Retain those failures too when the same tree runs again.
        failed = [f"{row['leg']}/{row['step']}" if row.get("leg") else row["log"]
                  for row in report["steps"] if row["status"] == "failed"]
        if not failed and report.get("status") == "failed":
            # An interrupt or a failed preflight can leave no failed command.
            failed = [row["log"] for row in report["steps"] if row["status"] == "cancelled"]
            if not failed:
                failed = ["report.json"]
        if failed:
            red.append({"run": path.parent.name, "steps": failed})
    return red


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RUNNING = re.compile(r"^\s*Running (\S+(?: \S+)?) \((?:.*/)?([^/()]+?)(?:-[0-9a-f]{16})?(?:\.wasm)?\)")
_DOC = re.compile(r"^\s*Doc-tests (\S+)")
_TEST = re.compile(r"^test (.+?) \.\.\. ?(.*)$")
_SUMMARY = re.compile(r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored\b")
_RESULT = {"ok": "passed", "FAILED": "failed", "ignored": "ignored"}


_OWNER = re.compile(r"/build/([^/]+)/[0-9a-f]{16}/out/[^/]+$")


def _binaries(lines, errors):
    """Package-qualify every binary in a multi-crate run.

    Two crates can add identically named integration targets independently.
    Qualifying only after a collision would rename the older target. Keep
    hashes out of the manifest and never infer a package from a fingerprint.
    """
    headers, owners = {}, set()
    for line in lines:
        if start := _RUNNING.match(line):
            owner = _OWNER.search(start[0])
            if owner:
                owners.add(owner[1])
            headers[line] = (f"{start[2]}:{start[1]}", owner)
    if len(owners) > 1:
        for name, owner in headers.values():
            if owner is None:
                errors.append(f"Missing Cargo package for {name} in a multi-crate run")
    return {line: f"{owner[1]}/{name}" if owner and len(owners) > 1 else name
            for line, (name, owner) in headers.items()}


def parse_tests(log: str):
    """Keep names stable across Cargo hashes. Reconcile every harness before adding totals."""
    totals = dict.fromkeys(_RESULT.values(), 0)
    names = {k: set() for k in totals}
    batch = dict.fromkeys(totals, 0)
    errors = []
    binary = pending = announced = None
    waiting = False
    lines = _ANSI.sub("", log).splitlines()
    binaries = _binaries(lines, errors)
    for line in lines:
        start = binaries.get(line)
        doc = _DOC.match(line)
        if start or doc:
            if waiting:
                errors.append(f"{binary}: missing libtest summary before {line.strip()}")
                batch = dict.fromkeys(totals, 0)
                pending = announced = None
            binary = start or f"doctest:{doc[1]}"
            waiting = True
            continue
        if count := re.fullmatch(r"running (\d+) tests?", line):
            waiting = True
            announced = int(count[1])
            continue
        if line.startswith("test result:"):
            summary = _SUMMARY.match(line)
            if not summary:
                errors.append(f"Malformed libtest summary: {line}")
                continue
            if pending:
                errors.append(f"Unfinished libtest result: {pending}")
            counts = dict(zip(totals, map(int, summary.groups()[1:]), strict=True))
            if not binary or counts != batch:
                errors.append(f"{binary}: named test counts {batch} disagree with {line}")
            if announced is not None and sum(counts.values()) != announced:
                errors.append(f"{binary}: announced {announced} tests but got {line}")
            if summary[1] != "ok" or counts["failed"]:
                errors.append(f"{binary}: {line}")
            for key in totals:
                totals[key] += counts[key]
            batch = dict.fromkeys(totals, 0)
            pending = announced = None
            waiting = False
            continue

        if test := _TEST.match(line):
            if pending:
                errors.append(f"Unfinished libtest result: {pending}")
            if not binary:
                errors.append(f"No Cargo Running or Doc-tests header for {test[1]}")
            waiting = True
            pending, line = f"{binary}::{test[1]}", test[2]
        if not pending:
            continue
        # With --nocapture a driver can print before libtest writes its verdict.
        if line.startswith("ignored,"):
            line = "ignored"
        elif line.endswith(" ok") and not line[0].isspace():
            line = "ok"
        if line in _RESULT:
            key = _RESULT[line]
            if any(pending in seen for seen in names.values()):
                errors.append(f"Duplicate libtest result: {pending}")
            if key == "failed":
                errors.append(f"Failed test: {pending}")
            names[key].add(pending)
            batch[key] += 1
            pending = None
    if waiting:
        errors.append(f"Missing libtest summary for {pending or binary}")
    return sorted(names["passed"]), sorted(names["ignored"]), totals, errors


# Only observations of a selected device count, never the requested environment.
# The first capture of each marker is the observed backend.
_BACKEND = r"((?i:gl|vulkan|dx12|metal|browserwebgpu|noop|unknown))\b"
_MARKERS = {
    "reported": r'(?:\bbackend=|"backend"[ \t]*:[ \t]*")' + _BACKEND,
    "gpu_backend": r"\[gpu_backend\] backend=(\w+)\b",
    "adapter": r"engine_render adapter: [^\n]+? \((\w+), (\w+)\)",
    "painted": r"Studio painted tiles on (\w+) ",
    "view": r"game view frame: (\w+) ",
    "viewport": r"viewport: " + _BACKEND + " ",
    "llvmpipe": "^" + _BACKEND + r" on (\w+)",
    "strip": r'offscreen strip on "(\w+)"',
    "studio": r"Patina Studio GPU backend: (\w+)",
    "stencil": r"\[stencil_proof\] ok: backend=(\w+)",
    "render_formats": r"\[render_formats_proof\] ok: backend=(\w+)",
    "layers_3d": r"\[gpu_3d_proof\][^\n]*?\bbackend=(\w+)",
    "gpu_adapter": r"engine_gpu adapter: [^\n]+? \((\w+), (\w+)\)",
    "bench": r"^(\w+) engine_render \(scale .+\): \d+ sprites, \d+ draws",
    "modern": r"modern text on (\w+):",
    "ui": r"\bgpu_ui on (\w+)",
    "chunk": r"\bgpu_chunk on (\w+)",
    "palette_cycle": r"\bgpu_palette_cycle on (\w+)",
    "text": r"\bgpu_text on (\w+)",
}
_PROBES = {key: re.compile(pattern, re.MULTILINE) for key, pattern in _MARKERS.items()}
_REQUIRED = {
    "suites": ("gpu_backend", "adapter", "ui", "chunk", "palette_cycle", "text"),
    "phase_timing": ("gpu_backend",),
    "mesh3d": ("gpu_backend",),
    "area_streaming": ("adapter",),
    "tile_filter": ("painted", "llvmpipe", "adapter"),
    "game_view_frame": ("view",),
    "diamond": ("viewport", "adapter"),
    "game_frame": ("llvmpipe",),
    "journey_observation": ("strip",),
    "gpu_layers": ("gpu_adapter", "stencil", "render_formats", "layers_3d"),
    "render_bench": ("bench",),
    "modern_text": ("modern",),
    "atspi_run": ("adapter",),
}
# The two fallback tests assert the selected backend in a captured child process.
_FALLBACK = {
    "headless": "studio_falls_back_to_gl_and_draws_meadowbrook_without_vulkan",
    "xvfb": "studio_draws_a_window_without_vulkan",
}
_FORBIDDEN = re.compile(
    r"skipped: no GPU adapter|skipped Studio's GPU frame|skipped, no offscreen adapter|"
    r"GPU test fail-closed|SKIP exact SHA-256 digest check on unpinned adapter|"
    r"skipping .+set ENGINE_GPU_TESTS=1", re.IGNORECASE)
_FINISHED = re.compile(
    r"^[ \t]*Finished `?(\w+)`? .+ target\(s\) in (?:(\d+)m\s*)?(\d+(?:\.\d+)?)s\s*$", re.MULTILINE)
_BUILD = {"clippy", "build_bins", "atspi_build"}


# The renderer owns the expected byte digests. Verify it actually compared
# each image here, including both 2D controls with and without mesh3d.
def _strict_images(log, step, expected, errors):
    frames = ("canonical_d1", "frac_d2")
    required = {"gpu_2d_cross_build_pin": frames}
    if step == "mesh3d":
        required.update(gpu_3d_m2=("round_trip",), gpu_3d_m3=frames,
                        gpu_3d_m4=(*frames, "shadow"), gpu_3d_m5=(*frames, "m5"),
                        gpu_3d_m6=(*frames, "m6"))

    images = {}
    harness = None
    for line in log.splitlines():
        if start := _RUNNING.match(line):
            harness = start
            continue
        if _DOC.match(line) or _SUMMARY.match(line):
            harness = None
            continue
        match = re.fullmatch(
            r"\[(gpu_\w+)\] STRICT (?:3D (\w+) golden )?SHA-256 verified on pinned driver: (.+)", line)
        if not match:
            continue
        producer, golden, fields = match.groups()
        if producer not in required:
            continue
        if not re.search(r'\bname="llvmpipe \(LLVM 22\.1\.2(?:, \d+ bits)?\)"', fields):
            errors.append(f"Expected pinned llvmpipe for {producer}")
        if producer == "gpu_2d_cross_build_pin":
            flag = "true" if step == "mesh3d" else "false"
            if f"mesh3d={flag}" not in fields.split():
                errors.append(f"Expected mesh3d={flag} for {producer}")
        owner = _OWNER.search(harness[0]) if harness else None
        if (not harness or harness[1] != f"tests/{producer}.rs" or harness[2] != producer
                or (owner and owner[1] != "engine_render")):
            errors.append(f"Strict image proof outside the {producer} harness")
            continue
        fields_seen = re.findall(r"\b(\w+)=(\S+)", fields)
        values = dict(fields_seen)
        if len(values) != len(fields_seen):
            errors.append(f"Repeated strict image field for {producer}")
        if values.get("backend", "").lower() != expected:
            errors.append(f"Expected {expected} strict image proof for {producer}")
        if golden:
            frame = golden.lower()
            keys = [f"{frame}_3d_output_sha256"]
        else:
            frame = values.get("frame", "round_trip")
            keys = ["scene_sha256", "output_sha256"]
            if frame == "frac_d2":
                keys.append("filt_output_sha256")
        label = f"{producer}/{frame}"
        if frame not in required[producer] or bool(golden) != (frame in ("shadow", "m5", "m6")):
            errors.append(f"Unexpected strict image proof for {label}")
            continue
        if label in images:
            errors.append(f"Repeated strict image proof for {label}")
        if not all(re.fullmatch(r"[0-9a-f]{64}", values.get(key, "")) for key in keys):
            errors.append(f"Invalid strict image digest for {label}")
            continue
        images[label] = {key: values[key] for key in keys}
    for producer, frames in required.items():
        for frame in frames:
            if f"{producer}/{frame}" not in images:
                errors.append(f"Missing strict image proof for {producer}/{frame}")
    return images


def _gpu(log, leg, step, passed, errors):
    expected = "gl" if leg == "studio" else leg
    proof = {}
    for key, pattern in _PROBES.items():
        for hit in pattern.finditer(log):
            end = log.find("\n", hit.end())
            line = log[hit.start():end if end >= 0 else None]
            if hit[1].lower() != expected:
                errors.append(f"Expected {expected}, observed {line[:200]}")
            if key == "llvmpipe" and hit[2] != "llvmpipe":
                errors.append(f"Expected llvmpipe, observed {line[:200]}")
            if key in ("adapter", "gpu_adapter") and hit[2] != "Cpu":
                errors.append(f"Expected a software adapter, observed {line[:200]}")
            if key == "gpu_backend" and step == "suites" and not re.search(
                    r"\bname=.*\bllvmpipe\b.* driver=", line):
                errors.append(f"Expected llvmpipe, observed {line[:200]}")
            proof.setdefault(key, {"count": 0, "sample": line[:200]})["count"] += 1
    if step not in _REQUIRED and step not in _FALLBACK and step not in _BUILD and step != "authoring_verify":
        errors.append(f"No GPU evidence policy for {step}")
    for key in _REQUIRED.get(step, ()):
        if key not in proof:
            errors.append(f"Missing {expected} evidence for {step}: {_MARKERS[key]}")
    if step in ("suites", "mesh3d"):
        proof["strict_images"] = _strict_images(log, step, expected, errors)
    if step in _FALLBACK:
        name = "studio_gl_fallback:tests/studio_gl_fallback.rs::" + _FALLBACK[step]
        if name not in passed:
            errors.append(f"Missing GL fallback check: {name}")
        else:
            proof["asserted_in_test"] = name
    return proof


def _recipes(log, errors):
    # run.py prints one completion per project, after playing all its routes.
    created = reached = reopened = 0
    for line in log.splitlines():
        if re.match(r"Creating .+ in .+", line):
            if created != reopened:
                errors.append(f"Recipe {created} did not reopen")
            created += 1
            reached = 0
        elif re.match(r"  .+ reached .+, [1-9]\d* checks, [1-9]\d* steps, CPU p95 ", line):
            reached += 1
        elif line.startswith("  Reopened and reproduced all checkpoints."):
            reopened += 1
            if not reached or created != reopened:
                errors.append(f"Recipe {reopened} lacks a matching run before reopening")
    if not created or created != reopened:
        errors.append(f"Recipe verification started {created} and reopened {reopened} projects")
    return reopened


def _harbor(log):
    for line in log.splitlines():
        if line.lstrip().startswith("{"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if (row.get("textbox") in (61, 79) and row.get("button") == 43
                    and row.get("captions") == ["Harbor bell: Two bells ring.",
                                                "Ferryman: The tide is turning."]):
                return True
    return False


def evidence(leg: str, step: str, log: str, baseline: dict):
    """Return the evidence for one step and all reasons to reject it."""
    passed, ignored, counts, errors = parse_tests(log)
    clean = _ANSI.sub("", log)
    finished = _FINISHED.findall(clean)
    compile_ms = sum(int(minutes or 0) * 60000 + int(Decimal(seconds) * 1000)
                     for _, minutes, seconds in finished)
    missing = sorted(set(baseline["required"]).difference(passed))
    unexpected = sorted(set(ignored).difference(baseline["ignored"]))
    if missing:
        errors.append("Missing required tests: " + ", ".join(missing))
    if unexpected:
        errors.append("Unexpected ignored tests: " + ", ".join(unexpected))
    proof, skips = {}, []
    if leg != "wasi":
        proof = _gpu(clean, leg, step, passed, errors)
        skips = [line.strip() for line in clean.splitlines() if _FORBIDDEN.search(line)]
        if skips:
            errors.append(f"{len(skips)} forbidden GPU banner(s), first: {skips[0]}")
    if step in _BUILD:
        if not any(profile == "dev" for profile, _, _ in finished):
            errors.append("Missing Cargo Finished line for the dev profile")
    elif step == "authoring_verify":
        proof["recipes_reopened"] = _recipes(clean, errors)
    elif step == "atspi_run":
        if not _harbor(clean):
            errors.append("Missing Harbor AT-SPI textbox, button and captions JSON")
    elif not passed or not baseline["required"]:
        errors.append(f"{step} needs both passing libtests and a required test baseline")

    return {
        **counts, "compile_ms": compile_ms, "missing_required": missing,
        "unexpected_ignored": unexpected, "backend_evidence": proof, "skip_banners": skips,
    }, errors
