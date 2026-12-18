"""Check the Linux merge gate against hosted CI and controlled failure cases."""

from contextlib import redirect_stderr, redirect_stdout
import io
from itertools import groupby
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

import verify_local as local
import verify_local_gpu as gate
from verify_local_gpu import evidence, parse_tests, steps


WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
HOSTED = "runner.environment == 'github-hosted'"
SELF = "runner.environment != 'github-hosted'"
VULKAN = "matrix.backend == 'vulkan'"
ROOT = Path("/repo with spaces")
OUT = ROOT / "target/local-gate/example"
ICD = "/drivers/lvp_icd.x86_64.json"
RUNNER = "/tools/wasmtime"
MATRIX = [{"backend": "vulkan"}, {"backend": "gl", "egl_platform": "surfaceless", "gl_software": "1"}]
CARGO = dict(CARGO_INCREMENTAL="0", CARGO_PROFILE_DEV_DEBUG="0", CARGO_PROFILE_TEST_DEBUG="0")
GPU = dict(CARGO, ENGINE_GPU_TESTS="1", WGPU_BACKEND="${{ matrix.backend }}",
           PATINA_EXPECT_GPU_BACKEND="${{ matrix.backend }}", EGL_PLATFORM="${{ matrix.egl_platform }}",
           LIBGL_ALWAYS_SOFTWARE="${{ matrix.gl_software }}")
JOBS = {
    "wasi-camera": {"name": "engine_camera & engine_mesh on wasm32-wasip1 (wasmtime)", "runs-on": "ubuntu-latest"},
    "studio-gl-fallback": {"name": "Studio GL fallback on Mesa llvmpipe", "runs-on": "ubuntu-24.04", "env": CARGO},
    "gpu-tests": {"name": "GPU readback tests on Mesa (${{ matrix.backend }})", "runs-on": "ubuntu-24.04",
                  "strategy": {"fail-fast": False, "matrix": {"include": MATRIX}}, "env": GPU},
}

# Exclude only these provisioning steps. An extra command even inside an
# install block must be reviewed. The two ICD exports apply to both GPU legs.
MESA = {
    "name": "Install Mesa software drivers (lavapipe Vulkan, llvmpipe EGL/GL) and build headers",
    "if": HOSTED,
    "run": r"""sudo apt-get update
sudo apt-get install -y mesa-vulkan-drivers libvulkan1 libegl1 libegl-mesa0 libgl1-mesa-dri libgles2 \
  pkg-config libx11-dev libxi-dev libxcursor-dev libxrandr-dev libxkbcommon-dev libwayland-dev libasound2-dev libudev-dev
# Point the Vulkan loader at lavapipe whatever the ICD file is called on this image.
drivers=(/usr/share/vulkan/icd.d/lvp_icd*.json)
icd="${drivers[0]}"
test -f "$icd"
echo "VK_DRIVER_FILES=$icd" >> "$GITHUB_ENV"
echo "VK_ICD_FILENAMES=$icd" >> "$GITHUB_ENV"
""",
}
STUDIO_MESA = {
    "name": "Install Mesa software GL, Xvfb and build headers",
    "if": HOSTED,
    "run": r"""sudo apt-get update
sudo apt-get install -y libegl1 libegl-mesa0 libgl1-mesa-dri libgles2 xvfb xauth \
  pkg-config libx11-dev libxi-dev libxcursor-dev libxrandr-dev libxkbcommon-dev libxkbcommon-x11-0 libwayland-dev libasound2-dev libudev-dev
""",
}
ATSPI = {
    "name": "Install AT-SPI and Xvfb for the native accessibility check",
    "if": f"{VULKAN} && {HOSTED}",
    "run": "sudo apt-get install -y xvfb xauth at-spi2-core python3-dbus libxkbcommon-x11-0",
}
WASMTIME = {
    "name": "Set up wasmtime in the runner tool cache (self-hosted runner)",
    "if": SELF,
    "run": r"""v=v51.0.1
d="$RUNNER_TOOL_CACHE/wasmtime/$v"
if [ ! -x "$d/wasmtime" ]; then
  mkdir -p "$d"
  curl -sSfL "https://github.com/bytecodealliance/wasmtime/releases/download/$v/wasmtime-$v-x86_64-linux.tar.xz" \
    | tar -xJ --strip-components=1 -C "$d" "wasmtime-$v-x86_64-linux/wasmtime"
fi
echo "$d" >> "$GITHUB_PATH"
""",
}


def provisioning(job):
    rust = {"uses": "dtolnay/rust-toolchain@stable", "if": HOSTED}
    prefix = [{"uses": "actions/checkout@v4"}]
    keys = {"wasi-camera": "wasip1", "gpu-tests": "gpu-${{ matrix.backend }}", "studio-gl-fallback": "studio-gl-fallback"}
    if job == "wasi-camera":
        rust["with"] = {"targets": "wasm32-wasip1", "components": "clippy"}
    else:
        prefix.append(MESA if job == "gpu-tests" else STUDIO_MESA)
    prefix.extend([rust, {"name": "Use the host Rust toolchain (self-hosted runner)", "if": SELF,
                          "run": 'echo "$HOME/.cargo/bin" >> "$GITHUB_PATH"'},
                   {"uses": "Swatinem/rust-cache@v2", "if": HOSTED, "with": {"key": keys[job]}}])
    if job == "wasi-camera":
        prefix.extend([{"uses": "bytecodealliance/actions/wasmtime/setup@v1", "if": HOSTED,
                        "with": {"version": "v51.0.1"}}, WASMTIME])
    return prefix


class HostedParity(unittest.TestCase):
    maxDiff = None

    def compare(self, workflow):
        # The Gate supplies an absolute target path, plain logs and zero
        # debug info, including on WASI. Compare the inner argv before the
        # Gate's timeout, private XDG directory and local golden enforcement.
        self.assertNotIn("defaults", workflow)
        self.assertEqual(workflow["env"], dict(CARGO_TERM_COLOR="always", CARGO_TARGET_DIR="target",
                                               RUSTFLAGS="-D warnings", CARGO_PROFILE_DEV_DEBUG="line-tables-only"))
        rows = list(steps(ROOT, OUT, ICD, RUNNER))
        self.assertEqual([(leg, len(list(group))) for leg, group in groupby(rows, lambda r: r.leg)],
                         [("wasi", 37), ("studio", 6), ("vulkan", 16), ("gl", 10)])
        self.assertEqual(len({(r.leg, r.name) for r in rows}), len(rows))
        self.assertEqual([r.name for r in rows[:37]], ["clippy", *(f"t{i:02}" for i in range(1, 37))])

        for job, metadata in JOBS.items():
            hosted = workflow["jobs"][job].copy()
            commands = hosted.pop("steps")
            self.assertEqual(hosted, metadata, job)
            setup = provisioning(job)
            self.assertEqual(commands[:len(setup)], setup, job)
            commands = commands[len(setup):]
            env = {"RUSTFLAGS": workflow["env"]["RUSTFLAGS"]}
            if job == "gpu-tests":
                self.assertEqual(commands.pop(-2), ATSPI)
                env.update(VK_DRIVER_FILES=ICD, VK_ICD_FILENAMES=ICD)
                for matrix in hosted["strategy"]["matrix"]["include"]:
                    leg = matrix["backend"]
                    for key, value in hosted["env"].items():
                        if key not in CARGO:
                            # GitHub expands an absent matrix field to the empty string.
                            if value.startswith("${{ matrix."):
                                field = value.removeprefix("${{ matrix.").removesuffix(" }}")
                                value = matrix.get(field, "")
                            env[key] = value
                    self.compare_leg(rows, job, leg, commands, env)
            else:
                leg = "wasi" if job == "wasi-camera" else "studio"
                self.compare_leg(rows, job, leg, commands, env)

    def compare_leg(self, rows, job, leg, commands, env):
        hosted = []
        for step in commands:
            self.assertLessEqual(step.keys(), {"name", "if", "run", "env"})
            if "if" in step:
                self.assertEqual((job, step["if"]), ("gpu-tests", VULKAN))
                if leg == "gl":
                    continue
            hosted.append(step)

        # Keep the same shell boundaries. In particular the Studio binary
        # export must follow the build and expire after authoring verification.
        expected = [r for r in rows if r.leg == leg]
        groups = [list(group) for _, group in groupby(expected, lambda r: r.hosted_step)]
        self.assertEqual(len(hosted), len(groups), leg)
        for step, group in zip(hosted, groups, strict=True):
            extra = step.get("env", {})
            self.assertFalse(env.keys() & extra.keys())
            local = {**env, **extra}
            key = "CARGO_TARGET_WASM32_WASIP1_RUNNER"
            if key in local:
                self.assertEqual(local[key], "wasmtime")
                local[key] = RUNNER
            lines = step["run"].replace("\\\n  ", "").splitlines()
            if group[0].name == "build_bins":
                self.assertEqual(len(lines), 4)
                self.assertEqual(lines.pop(1), 'export PATINA_STUDIO_BIN="$PWD/target/debug/patina-studio"')
            self.assertEqual(len(lines), len(group), step["name"])
            for line, row in zip(lines, group, strict=True):
                if row.name == "journey_observation":
                    local["PATINA_STUDIO_BIN"] = str(ROOT / "target/debug/patina-studio")
                if row.name == "authoring_verify":
                    options = '--out "$RUNNER_TEMP/recipes-$WGPU_BACKEND" --backend "$WGPU_BACKEND"'
                    self.assertTrue(line.endswith(options))
                    path = shlex.quote(str(OUT / "gpu" / f"recipes-{leg}"))
                    line = line.removesuffix(options) + f"--out {path} --backend {leg}"
                self.assertEqual((job, step["name"], line, local),
                                 (row.hosted_job, row.hosted_step, shlex.join(row.argv), row.env),
                                 f"{leg}/{row.name}")

    def test_hosted_commands_and_environment(self):
        self.compare(yaml.safe_load(WORKFLOW.read_text()))

    def test_reviewed_baseline_has_only_the_known_benchmarks_ignored(self):
        tests = gate.load_baseline(list(steps(ROOT, OUT, ICD, RUNNER)))
        # Keep the original 2,378 cases, 13 upgrade cases and 21 more per GPU backend.
        self.assertGreaterEqual(sum(len(row["required"]) for row in tests.values()), 2433)
        ignored = {key: row["ignored"] for key, row in tests.items() if row["ignored"]}
        self.assertEqual(ignored, {
            "wasi/t17": ["measure:tests/measure.rs::analysis_time_against_the_gates"],
            "wasi/t18": ["dollhouse:tests/dollhouse.rs::the_dollhouse_cut_against_the_gates"],
            "wasi/t19": ["blast:tests/blast.rs::the_wall_against_the_gates"],
            "wasi/t20": ["blast:tests/blast.rs::the_3d_wall_against_the_gates"],
            "wasi/t21": ["gate:tests/gate.rs::dump_trail"],
            "wasi/t34": ["engine_net:unittests src/lib.rs::dedicated::tests::v3_journal_cost"],
            "vulkan/suites": ["engine_render/gpu_look_post:tests/gpu_look_post.rs::post_stack_cost"],
            "gl/suites": ["engine_render/gpu_look_post:tests/gpu_look_post.rs::post_stack_cost"],
        })

    def test_drift_is_rejected(self):
        text = WORKFLOW.read_text()
        for before, after in (
            ("--test area_streaming -- --test-threads=1 --show-output", "--test area_streaming -- --test-threads=1"),
            ("--test owner_outputs\n", "--test owner_outputs altered\n"),
            ("WGPU_BACKEND: ${{ matrix.backend }}", "WGPU_BACKEND: gl"),
            ("CARGO_TARGET_WASM32_WASIP1_RUNNER: wasmtime", "CARGO_TARGET_WASM32_WASIP1_RUNNER: other"),
            ("runs-on: ubuntu-24.04", "runs-on: ubuntu-latest"),
            ("fail-fast: false", "fail-fast: true"),
            ("v51.0.1", "v51.0.2"),
            ('export PATINA_STUDIO_BIN="', 'export PATINA_STUDIO_BIN="different/'),
            (ATSPI["if"], VULKAN),
            ('test -f "$icd"', 'test -f "$icd"\n          cargo test'),
        ):
            with self.subTest(before=before):
                self.assertIn(before, text)
                with self.assertRaises(AssertionError):
                    self.compare(yaml.safe_load(text.replace(before, after)))


class EnvironmentTests(unittest.TestCase):
    def test_operator_settings_do_not_leak_into_the_gate(self):
        bad = """PATINA_BUILD_COMMIT PATINA_EXPECT_GPU_BACKEND PATINA_TEST_GPU
            WGPU_BACKEND WGPU_POWER_PREF VK_DRIVER_FILES VK_ICD_FILENAMES EGL_PLATFORM
            LIBGL_ALWAYS_SOFTWARE MESA_GL_VERSION_OVERRIDE LP_NUM_THREADS GALLIUM_DRIVER
            DISPLAY WAYLAND_DISPLAY DBUS_SESSION_BUS_ADDRESS ENGINE_GPU_TESTS RUST_LOG PYTHONOPTIMIZE
            RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_RUSTFLAGS RUSTC_WRAPPER
            CARGO_PROFILE_TEST_OVERFLOW_CHECKS CARGO_PROFILE_DEV_DEBUG_ASSERTIONS
            CARGO_PROFILE_RELEASE_OPT_LEVEL CARGO_PROFILE_WASM_RELEASE_LTO
            M2_PROOF_PNG M3_PROOF_PNG M4_PROOF_PNG M5_PROOF_PNG M6_PROOF_PNG
            CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS CARGO_TARGET_WASM32_WASIP1_RUNNER
            CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS""".split()
        inherited = dict.fromkeys(bad, "unexpected")
        inherited.update(HOME="/home/test", PATH="/bin:/usr/bin", CARGO_TERM_COLOR="always")
        before = inherited.copy()
        env = gate.base_environment(inherited)
        self.assertEqual(inherited, before)
        self.assertEqual(set(bad).intersection(env), set())
        self.assertEqual(env["RUSTUP_TOOLCHAIN"], "1.100.1")
        self.assertEqual(env["CARGO_TERM_COLOR"], "never")
        self.assertEqual(env["PATH"], "/home/test/.cargo/bin:/bin:/usr/bin")
        self.assertEqual(gate.base_environment(env), env)

    def test_explicit_rustup_selection_is_recordable(self):
        env = gate.base_environment({"HOME": "/home/test", "RUSTUP_TOOLCHAIN": "stable"})
        self.assertEqual(env["RUSTUP_TOOLCHAIN"], "stable")
        self.assertTrue(env["PATH"].startswith("/home/test/.cargo/bin:"))


class HostTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("/gate")
        self.env = gate.base_environment({"HOME": "/home/test", "PATH": "/bin"})
        self.version = "wasmtime 51.0.1 (af889753a 2026-12-04)"
        self.packages = dict.fromkeys(gate.MESA_PACKAGES, "installed\t26.2.4")
        self.icds = [gate.ICD_DIR / f"lvp_icd.{s}.json" for s in ("z", "a")]
        self.std = [Path("/toolchain/lib/libstd-1.rlib")]
        self.absent = set()
        self.error = None

        def run(argv, **options):
            self.assertEqual(options["cwd"], self.root)
            self.assertIs(options["env"], self.env)
            self.assertTrue(options["check"])
            if argv[0] == self.error:
                raise subprocess.CalledProcessError(1, argv)
            if argv[0] == "dpkg-query":
                stdout = self.packages[argv[-1]]
            elif argv[1] == "--version":
                stdout = self.version
            elif argv[1] == "--print":
                stdout = "/toolchain/lib"
            else:
                stdout = argv[0] + " 1.100.1"
            return subprocess.CompletedProcess(argv, 0, stdout)

        def which(name, *, path):
            self.assertEqual(path, self.env["PATH"])
            return None if name in self.absent else str(Path("/bin") / name)

        self.enterContext(patch.object(subprocess, "run", side_effect=run))
        self.enterContext(patch.object(gate.shutil, "which", side_effect=which))
        def glob(directory, pattern):
            if directory == gate.ICD_DIR:
                self.assertEqual(pattern, "lvp_icd*.json")
                return self.icds
            self.assertEqual(directory, Path("/toolchain/lib"))
            self.assertEqual(pattern, "libstd-*.rlib")
            return self.std

        self.enterContext(patch.object(Path, "glob", glob))
        self.enterContext(patch.object(Path, "is_file", return_value=True))
        self.read = self.enterContext(patch.object(
            Path, "read_text", return_value='{"ICD":{"library_path":"lib.so"}}'))

    def check(self, override=None):
        return gate.preflight(self.root, self.env, override)

    def test_runner_order_and_first_sorted_icd(self):
        host = self.check("tools/wasmtime")
        self.assertEqual(host["runner"], "/gate/tools/wasmtime")
        self.assertEqual(host["icd"], str(self.icds[1]))
        self.assertEqual(host["wasmtime"], self.version)
        self.assertEqual(host["toolchain"], "1.100.1")
        self.assertEqual(host["mesa"], dict.fromkeys(gate.MESA_PACKAGES, "26.2.4"))
        self.assertEqual(self.check()["runner"], "/bin/wasmtime")
        self.absent.add("wasmtime")
        pinned = "/gate/target/wasmtime/v51.0.1/wasmtime"
        self.assertEqual(self.check()["runner"], pinned)
        self.absent.add(pinned)
        flat = "/gate/target/wasmtime/wasmtime"
        self.assertEqual(self.check()["runner"], flat)
        self.absent.add(flat)
        with self.assertRaisesRegex(RuntimeError, "prerequisite missing: wasmtime runner.*Set "):
            self.check()

    def test_broken_override_or_wrong_version_never_selects_a_fallback(self):
        self.absent.add("/broken")
        with self.assertRaisesRegex(RuntimeError, "prerequisite missing: wasmtime runner.*Set "):
            self.check("/broken")
        for version in ("51.0.10", "51.0.1-dev", "52.0.0", "51x0x1"):
            self.version = f"wasmtime {version}"
            with self.subTest(version=version), self.assertRaisesRegex(RuntimeError, "wasmtime 51.0.1.*got"):
                self.check()

    def test_target_directory_without_std_is_insufficient(self):
        self.std = []
        with self.assertRaisesRegex(RuntimeError, "prerequisite missing: wasm32-wasip1.*rustup target add"):
            self.check()

    def test_absent_or_malformed_driver_is_fatal(self):
        self.read.side_effect = [self.read.return_value, FileNotFoundError()]
        with self.assertRaisesRegex(RuntimeError, "prerequisite missing: Mesa EGL.*libegl-mesa0"):
            self.check()
        self.read.side_effect = None
        self.read.return_value = "{}"
        with self.assertRaisesRegex(RuntimeError, "prerequisite missing: lavapipe ICD.*lvp_icd.a"):
            self.check()
        self.icds = []
        with self.assertRaisesRegex(RuntimeError, "prerequisite missing: lavapipe ICD.*mesa-vulkan-drivers"):
            self.check()

    def test_x_dbus_and_tool_failures_name_the_prerequisite(self):
        for name in ("Xvfb", "xauth", "dbus-run-session", "/usr/libexec/at-spi2-registryd"):
            self.absent = {name}
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, f"prerequisite missing: {name}.*Check"):
                self.check()
        self.absent.clear()
        for name in ("cargo", "rustc", "/usr/bin/python3"):
            self.error = name
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, f"prerequisite missing: {name}.*Check"):
                self.check()

    def test_removed_package_with_leftover_configuration_is_missing(self):
        self.packages["libegl-mesa0"] = "config-files\t26.2.4"
        with self.assertRaisesRegex(RuntimeError, "prerequisite missing: libegl-mesa0.*dpkg-query"):
            self.check()

    def test_incomplete_host_details_are_not_a_green_receipt(self):
        with patch.object(gate.os, "confstr", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "prerequisite missing: glibc version.*Linux"):
                self.check()


EMPTY = {"required": [], "ignored": []}
HEADER = "     Running tests/camera_rig.rs (target/debug/deps/camera_rig-ffae57683a7efced)"
NAME = "camera_rig:tests/camera_rig.rs::camera_view"
ONE = {"required": [NAME], "ignored": []}
OK = f"{HEADER}\nrunning 1 test\ntest camera_view ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored\n"
CPU = "engine_render adapter: llvmpipe (LLVM 22.1.2, 256 bits) (Vulkan, Cpu)"
BACKEND = "[gpu_backend] backend=Vulkan name=llvmpipe (LLVM 22.1.2, 256 bits) driver=llvmpipe"


def strict_lines(mesh3d):
    message = "SHA-256 verified on pinned driver:"
    adapter = 'backend=Vulkan name="llvmpipe (LLVM 22.1.2, 256 bits)"'
    digest = "ab" * 32
    pair = f"scene_sha256={digest} output_sha256={digest}"
    producers = ["gpu_2d_cross_build_pin"]
    if mesh3d:
        producers.extend(f"gpu_3d_m{num}" for num in range(2, 7))
    for producer in producers:
        prefix = f"[{producer}] STRICT"
        path = f"target/debug/build/engine_render/0123456789abcdef/out/{producer}-0123456789abcdef"
        block = [f"     Running tests/{producer}.rs ({path})", "running 1 test", "test images ... ok"]
        if producer == "gpu_3d_m2":
            block.append(f"{prefix} {message} {adapter} {pair}")
        else:
            flag = f" mesh3d={str(mesh3d).lower()}" if producer == producers[0] else ""
            for frame in ("canonical_d1", "frac_d2"):
                extra = f" filt_output_sha256={digest}" if frame == "frac_d2" else ""
                block.append(f"{prefix} {message} frame={frame} {adapter}{flag} {pair}{extra}")
            label = {"gpu_3d_m4": "shadow", "gpu_3d_m5": "M5", "gpu_3d_m6": "M6"}.get(producer)
            if label:
                block.append(f"{prefix} 3D {label} golden {message} {adapter} "
                             f"{label.lower()}_3d_output_sha256={digest}")
        block.append("test result: ok. 1 passed; 0 failed; 0 ignored")
        yield "\n".join(block)


SUITE_MARKERS = [CPU, BACKEND, *strict_lines(False), "gpu_ui on Vulkan", "gpu_text on Vulkan",
                 "gpu_chunk on Vulkan: llvmpipe", "gpu_palette_cycle on Vulkan: llvmpipe"]


class Harness(unittest.TestCase):
    def test_mixed_crates_wasi_doctest_and_delayed_verdict(self):
        log = OK + """     Running unittests src/lib.rs (/path with spaces/engine_net-1234567890abcdef.wasm)
running 3 tests
test dedicated::tests::v3_journal_cost ... ignored, run in release
test a ... logging starts here
    this indented line ends in ok
progress ok
test b ...
ok
test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 3 filtered out
   Doc-tests engine_text
running 1 test
test crates/engine_text/src/lib.rs - (line 20) ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
"""
        passed, ignored, counts, errors = parse_tests(log)
        self.assertFalse(errors)
        self.assertEqual(passed, [
            NAME, "doctest:engine_text::crates/engine_text/src/lib.rs - (line 20)",
            "engine_net:unittests src/lib.rs::a", "engine_net:unittests src/lib.rs::b",
        ])
        self.assertEqual(ignored, ["engine_net:unittests src/lib.rs::dedicated::tests::v3_journal_cost"])
        self.assertEqual(counts, {"passed": 4, "failed": 0, "ignored": 1})

    def test_same_target_in_two_crates_keeps_both_identities(self):
        def run(owner, fingerprint):
            path = f"target/debug/build/{owner}/{fingerprint}/out/camera_rig-{fingerprint}"
            return OK.replace(HEADER, f"     Running tests/camera_rig.rs ({path})")

        first = run("engine_gpu", "a" * 16)
        second = run("engine_gpu_3d", "b" * 16)
        required = [f"engine_gpu/{NAME}", f"engine_gpu_3d/{NAME}"]
        baseline = {"required": required, "ignored": []}
        for log in (first + second, second + run("engine_gpu", "c" * 16)):
            self.assertEqual(parse_tests(log)[0], required)
            row, errors = evidence("wasi", "t01", log, baseline)
            self.assertFalse(errors, errors)
            self.assertEqual(row["passed"], 2)
        for bad in (first, second, first + run("other", "b" * 16),
                    first + second.replace("camera_view", "renamed")):
            row, errors = evidence("wasi", "t01", bad, baseline)
            self.assertTrue(row["missing_required"])
            self.assertTrue(errors)
        self.assertIn("Missing Cargo package", str(parse_tests(first + second + OK)[3]))
        again = run("engine_gpu", "d" * 16)
        ignored = again.replace("... ok", "... ignored").replace(
            "1 passed; 0 failed; 0 ignored", "0 passed; 0 failed; 1 ignored")
        for bad in (first + OK, first + again, first + second + again, first + second + ignored):
            self.assertIn("Duplicate libtest result", str(parse_tests(bad)[3]))

    def test_new_target_cannot_rename_or_replace_an_existing_package(self):
        def run(owner, target):
            return OK.replace("debug/deps/", f"debug/build/{owner}/0123456789abcdef/out/").replace(
                "camera_rig", target)

        left = run("engine_gpu", "camera_rig")
        right = run("engine_gpu_3d", "extra")
        baseline = {"required": [f"engine_gpu/{NAME}"], "ignored": []}
        addition = run("engine_gpu_3d", "camera_rig").replace("camera_view", "other")
        for log in (left + right, left + right + addition):
            self.assertFalse(evidence("wasi", "t01", log, baseline)[1])
        moved = run("engine_gpu_3d", "camera_rig") + run("engine_gpu", "extra")
        self.assertTrue(evidence("wasi", "t01", moved, baseline)[0]["missing_required"])

    def test_results_must_reconcile_even_when_the_total_looks_right(self):
        failed = OK.replace("... ok", "... FAILED").replace("ok. 1 passed; 0 failed",
                                                             "FAILED. 0 passed; 1 failed")
        self.assertEqual(parse_tests(failed)[2]["failed"], 1)
        for bad in (
            failed,
            OK + OK,
            OK + HEADER,
            OK.replace("... ok", "... unfinished"),
            OK.split("test result:")[0],
            OK.replace(HEADER, ""),
            OK.replace("1 passed", "two passed"),
            OK.replace("1 passed", "0 passed") + OK.replace("camera_view", "other").replace(
                "1 passed", "2 passed"),
        ):
            with self.subTest(bad=bad):
                self.assertTrue(parse_tests(bad)[3])

    def test_baseline_is_by_full_name_with_explicit_ignores(self):
        ignored = "camera_rig:tests/camera_rig.rs::benchmark"
        log = OK.replace("1 test\n", "2 tests\ntest benchmark ... ignored\n").replace(
            "0 ignored", "1 ignored")
        baseline = {"required": [NAME], "ignored": [ignored]}
        for valid in [log, OK, OK + OK.replace("camera_view", "added")]:
            self.assertFalse(evidence("wasi", "t01", valid, baseline)[1])
        row, errors = evidence("wasi", "t01", log.replace("camera_view", "renamed"), ONE)
        self.assertTrue(errors)
        self.assertEqual(row["missing_required"], [NAME])
        self.assertEqual(row["unexpected_ignored"], [ignored])
        self.assertIn(NAME, str(errors))
        self.assertTrue(evidence("wasi", "t01", OK, EMPTY)[1])
        self.assertTrue(evidence("wasi", "t01", "", EMPTY)[1])


class Backends(unittest.TestCase):
    def test_renamed_viewport_case_fails_even_at_the_same_pass_count(self):
        rows = gate.load_baseline(list(steps(ROOT, OUT, ICD, RUNNER)))
        baseline = rows["vulkan/tile_filter"]
        name = ("stdio:tests/stdio.rs::viewport_tile_filter::"
                "studios_viewport_shades_only_the_tiles_a_tile_surface_filter_selects")
        others = [case.removeprefix("stdio:tests/stdio.rs::") for case in baseline["required"]]
        self.assertIn(name, baseline["required"])
        names = [s.replace("studios_viewport_shades_only_the_tiles_", "renamed_") for s in others]
        log = "\n".join([
            "     Running tests/stdio.rs (target/debug/deps/stdio-0123456789abcdef)",
            f"running {len(names)} tests", *(f"test {case} ... ok" for case in names),
            f"test result: ok. {len(names)} passed; 0 failed; 0 ignored",
            CPU, "Studio painted tiles on Vulkan llvmpipe", "vulkan on llvmpipe",
        ])
        row, errors = evidence("vulkan", "tile_filter", log, baseline)
        self.assertEqual(row["passed"], len(baseline["required"]))
        self.assertEqual(row["missing_required"], [name])
        self.assertEqual(len(errors), 1)
        self.assertIn(name, errors[0])

    def test_gpu_steps_need_each_class_of_evidence(self):
        cases = {
            "suites": SUITE_MARKERS,
            "phase_timing": [BACKEND],
            "mesh3d": [BACKEND, *strict_lines(True)],
            "area_streaming": [CPU],
            "tile_filter": [CPU, "Studio painted tiles on Vulkan llvmpipe", "vulkan on llvmpipe"],
            "game_view_frame": ["game view frame: Vulkan llvmpipe"],
            "diamond": [CPU, "viewport: Vulkan llvmpipe"],
            "game_frame": ["vulkan on llvmpipe"],
            "journey_observation": ['offscreen strip on "vulkan" "llvmpipe"'],
            "modern_text": ["modern text on Vulkan: intersection 72"],
            "render_bench": ["Vulkan engine_render (scale 1, bounded): 256 sprites, 10 draws"],
            "gpu_layers": [CPU.replace("engine_render", "engine_gpu"), "[stencil_proof] ok: backend=Vulkan",
                           "[render_formats_proof] ok: backend=Vulkan", "[gpu_3d_proof] backend=Vulkan"],
        }
        for step, lines in cases.items():
            for leg in ("gl", "vulkan"):
                obs = [s.replace("Vulkan", leg.title()).replace("vulkan", leg) for s in lines]
                with self.subTest(leg=leg, step=step):
                    log = OK + "\n".join(obs) + "\n"
                    row, errors = evidence(leg, step, log, ONE)
                    self.assertFalse(errors, errors)
                    self.assertTrue(row["backend_evidence"])
                    for line in obs:
                        with self.subTest(missing=line):
                            self.assertTrue(evidence(leg, step, log.replace(line, ""), ONE)[1])
                    other = "Gl" if leg == "vulkan" else "Vulkan"
                    self.assertTrue(evidence(leg, step, log + "viewport: " + other + " llvmpipe", ONE)[1])

    def test_skip_is_red_even_with_correct_backend_and_summary(self):
        for banner in ("skipped: no GPU adapter", "skipped Studio's GPU frame",
                       "skipped, no offscreen adapter", "GPU test fail-closed",
                       "SKIP exact SHA-256 digest check on unpinned adapter/driver: LLVM 21.1.8"):
            with self.subTest(banner=banner):
                row, errors = evidence("studio", "game_frame", OK + "gl on llvmpipe\n" + banner, ONE)
                self.assertEqual(row["skip_banners"], [banner])
                self.assertTrue(errors)

    def test_positive_strict_proof_matches_every_cross_build_frame_and_golden(self):
        for step, markers, count in (("suites", SUITE_MARKERS, 2),
                                     ("mesh3d", [BACKEND, *strict_lines(True)], 14)):
            log = OK + "\n".join(markers)
            row, errors = evidence("vulkan", step, log, ONE)
            self.assertFalse(errors, errors)
            self.assertEqual(len(row["backend_evidence"]["strict_images"]), count)
            flag = "mesh3d=" + str(step == "mesh3d").lower()
            for old, new in [(flag, "mesh3d=other"), ("22.1.2,", "22.1.20,"),
                             ("frame=frac_d2", "frame=canonical_d1"),
                             ("filt_output_sha256=", "filt_output_sha256=x"),
                             ("STRICT", "unverified")]:
                with self.subTest(step=step, mutation=old):
                    bad = log.replace(old, new)
                    self.assertNotEqual(log, bad)
                    self.assertTrue(evidence("vulkan", step, bad, ONE)[1])

    def test_strict_proof_must_belong_to_its_test_binary(self):
        good = OK + "\n".join(SUITE_MARKERS)
        pin = next(line for line in good.splitlines() if "] STRICT " in line)
        for bad in (good.replace(pin, "") + "\n" + pin,
                    good.replace("tests/gpu_2d_cross_build_pin.rs", "tests/other.rs"),
                    good.replace("/build/engine_render/", "/build/other/"),
                    good.replace(pin, pin + " mesh3d=true"),
                    good.replace(pin, pin + " output_sha256=" + "cd" * 32)):
            with self.subTest(mutation=bad):
                self.assertTrue(evidence("vulkan", "suites", bad, ONE)[1])

    def test_cpu_llvmpipe_and_mixed_adapters(self):
        good = OK + "\n".join(SUITE_MARKERS)
        self.assertFalse(evidence("vulkan", "suites", good, ONE)[1])
        for bad in [good.replace("Cpu", "Other"), good.replace("llvmpipe", "unknown"),
                    good + "\nengine_gpu adapter: dedicated (Vulkan, DiscreteGpu)",
                    good + "\n" + BACKEND.replace("Vulkan", "Gl"),
                    good + '\n{"backend": "gl"}',
                    good + "\n[gpu_3d_m3] STRICT SHA-256 verified on pinned driver: backend=Gl",
                    good + "\ngl on virgl",
                    good + "\n" + CPU.replace("Vulkan", "Dx12")]:
            self.assertTrue(evidence("vulkan", "suites", bad, ONE)[1])

    def test_studio_fallback_demands_the_specific_passing_test(self):
        name = "studio_draws_a_window_without_vulkan"
        log = OK.replace("camera_rig", "studio_gl_fallback").replace("camera_view", name)
        baseline = {"required": parse_tests(log)[0], "ignored": []}
        self.assertFalse(evidence("studio", "xvfb", log, baseline)[1])
        self.assertTrue(evidence("studio", "headless", log, baseline)[1])
        self.assertTrue(evidence("studio", "xvfb", log + "Patina Studio GPU backend: Vulkan", baseline)[1])


class OutsideLibtest(unittest.TestCase):
    def test_build_proof_and_compile_time_with_multiple_cargo_invocations(self):
        first = "\x1b[1;32m    Finished\x1b[0m \x60dev\x60 profile [unoptimized] target(s) in "
        for leg, step in [("wasi", "clippy"), ("gl", "build_bins"), ("vulkan", "atspi_build")]:
            with self.subTest(leg=leg, step=step):
                proof, errors = evidence(leg, step, first + "1m 03s\n" + first + "0.32s\n", EMPTY)
                self.assertFalse(errors)
                self.assertEqual(proof["compile_ms"], 63320)
                for bad in ("", OK, "Compiling...", "Finished in 1s", first.replace("dev", "test") + "2s"):
                    self.assertTrue(evidence(leg, step, bad, EMPTY)[1])

    def test_atspi_requires_real_roles_and_captions_with_live_backend(self):
        obj = ('{"textbox": 79, "button": 43, "captions": ["Harbor bell: Two bells ring.", '
               '"Ferryman: The tide is turning."]}')
        log = CPU + "\n" + obj
        for valid in (log, log.replace("79", "61")):
            self.assertFalse(evidence("vulkan", "atspi_run", valid, EMPTY)[1])
        for bad in ("", CPU, obj, log.replace("43", "0"), log.replace("Two bells", "Silence")):
            self.assertTrue(evidence("vulkan", "atspi_run", bad, EMPTY)[1])

    def test_recipe_runs_must_reopen_each_game(self):
        start = "Creating Lantern Workshop in out/inventory\n"
        route = "  earn reached lit, 5 checks, 17 steps, CPU p95 35 us\n"
        done = "  Reopened and reproduced all checkpoints. Press E.\n"
        story = start + route + done
        row, errors = evidence("gl", "authoring_verify", story + start + route * 2 + done, EMPTY)
        self.assertFalse(errors)
        self.assertEqual(row["backend_evidence"]["recipes_reopened"], 2)
        for bad in ("", "Lantern Workshop\n", story + start + route, route + done,
                    start + done, done + start + route):
            self.assertTrue(evidence("gl", "authoring_verify", bad, EMPTY)[1])


class LocalMirror(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(local, "TARGET", self.directory))
        self.enterContext(patch.object(local, "tree", return_value="test-tree"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))

    def test_only_local_deltas_survive_into_the_outer_command(self):
        runtime = []
        for step in steps(ROOT, OUT, ICD, RUNNER):
            cmd, env = gate.invocation(step, self.directory)
            self.assertEqual(cmd[:6], ["python3", ".github/scripts/report-test-failure.py",
                                      "--idle-seconds", "600", "--total-seconds", "1800"])
            original = list(step.argv)
            if cmd[1] in original:
                offset = original.index(cmd[1]) - 1
                self.assertEqual(original[offset:offset + 2], cmd[:2])
                del original[offset:offset + 2]
            self.assertEqual(cmd[6:], original)
            if step.leg in ("vulkan", "gl"):
                self.assertEqual(env.pop("PATINA_REQUIRE_PINNED_SHA256"), "1")
                self.assertEqual(env["ENGINE_GPU_TESTS"], "1")
            if "xvfb-run" in original:
                folder = Path(env.pop("XDG_RUNTIME_DIR"))
                self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
                runtime.append(folder)
            self.assertEqual(env, step.env)
        self.assertEqual(len(set(runtime)), 2)

    def test_run_all_independent_legs_once_and_remember_red_on_same_tree(self):
        # Use real child commands under the same outer timeout. The Vulkan
        # step reports GL despite passing its test. GL must still run.
        def stub(leg, name, log, code=0):
            argv = (sys.executable, "-c", f"print({log!r}); raise SystemExit({code})")
            env = {"ENGINE_GPU_TESTS": "1"} if leg in ("gl", "vulkan") else {}
            return gate.Step(leg, name, "ci", name, argv, env)

        rows = [
            stub("wasi", "t01", OK, 9),
            stub("wasi", "t02", OK),
            stub("studio", "diamond", OK + "viewport: Gl llvmpipe\n" + CPU.replace("Vulkan", "Gl")),
            stub("vulkan", "game_frame", OK + "gl on llvmpipe"),
            stub("vulkan", "tile_filter", ""),
            stub("gl", "game_frame", OK + "gl on llvmpipe"),
        ]
        for attr in ("linux", "frames", "bundle"):
            self.enterContext(patch.object(local.Gate, attr))
        self.enterContext(patch.object(gate, "preflight", return_value={"icd": ICD, "runner": RUNNER}))
        self.enterContext(patch.object(gate, "steps", return_value=rows))
        self.enterContext(patch.object(gate, "load_baseline",
                                      return_value={f"{s.leg}/{s.name}": ONE for s in rows}))
        run = local.Gate()
        with self.assertRaisesRegex(local.StepFailed, "wasi, vulkan"):
            run.verify()
        run.frames.assert_not_called()
        run.bundle.assert_not_called()
        report = json.loads((run.output / "report.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["red_legs"], ["wasi", "vulkan"])
        self.assertEqual([(r["leg"], r["status"], r["exit_code"]) for r in report["steps"]], [
            ("wasi", "failed", 9), ("studio", "passed", 0), ("vulkan", "failed", 0), ("gl", "passed", 0),
        ])
        self.assertIn("gl on llvmpipe", self.errors.getvalue())
        self.assertEqual(gate.prior_red_runs(run.output.parent, "changed-tree"), [])
        again = local.Gate()
        self.assertEqual(again.report["prior_red_runs"], [
            {"run": run.output.name, "steps": ["wasi/t01", "vulkan/game_frame"]},
        ])
        self.assertIn("same tree failed", self.errors.getvalue())

    def test_rendered_pixels_cannot_replace_the_required_gpu_environment(self):
        # area_streaming still renders when just PATINA_EXPECT_GPU_BACKEND is set.
        # Even genuine pixels and an exit code of zero must not hide a lost flag.
        step = next(s for s in steps(ROOT, OUT, ICD, RUNNER)
                    if s.leg == "vulkan" and s.name == "area_streaming")
        run = local.Gate()
        run.report["host"] = {}
        _, env = gate.invocation(step, run.output)
        argv = [sys.executable, "-c", f"print({(OK + CPU)!r})"]
        run.execute(argv, env, step, ONE)
        for key, value in (("ENGINE_GPU_TESTS", ""), ("ENGINE_GPU_TESTS", "true"),
                           ("ENGINE_GPU_TESTS", None), ("PATINA_REQUIRE_PINNED_SHA256", "0"),
                           ("RUSTFLAGS", ""), ("VK_DRIVER_FILES", None),
                           ("PATINA_EXPECT_GPU_BACKEND", "gl")):
            bad = env.copy()
            if value is None:
                del bad[key]
            else:
                bad[key] = value
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(local.StepFailed, key):
                    run.execute(argv, bad, step, ONE)
                row = run.report["steps"][-1]
                self.assertEqual((row["status"], row["exit_code"], row["passed"]), ("failed", 0, 1))
                self.assertIn("adapter", row["backend_evidence"])

    def test_real_timeout_is_red(self):
        run = local.Gate()
        step = gate.Step("wasi", "t01", "ci", "slow", (sys.executable, "-c", "import time; time.sleep(10)"), {})
        argv, env = gate.invocation(step, run.output)
        argv[3] = "1"
        with self.assertRaisesRegex(local.StepFailed, "exit 124"):
            run.execute(argv, env, step, ONE)
        self.assertIn("idle for 1s", self.errors.getvalue())
        self.assertEqual(run.report["steps"][0]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
