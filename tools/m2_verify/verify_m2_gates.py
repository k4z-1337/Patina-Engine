#!/usr/bin/env python3
"""Committed Patina Phase 2 3D Milestones M2, M3, M4, M5 & M6 multi-gate verification runner (`ADR-0010` §6)."""

import ast
import glob
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

if sys.flags.optimize:
    raise RuntimeError(
        "Refusing to run tools/m2_verify/verify_m2_gates.py under python -O / PYTHONOPTIMIZE"
    )


def ensure(condition: object, message: str) -> None:
    """Fail-closed invariant check immune to `python -O` / `PYTHONOPTIMIZE`."""
    if not condition:
        raise RuntimeError(message)


MAX_RECEIPT_BYTES = 180 * 1024
TARGET_R3_RECEIPT_BYTES = 168 * 1024
TARGET_M6_COMPACT_RECEIPT_BYTES = 162 * 1024
LOGGED_BYTES = 0

PINNED_FILT_SHA256 = "e19466b74a28e780fba7c2b1be733db9cad409b4a176134ad5a2961c8deefe4f"

ALL_15_GPU_BINARIES = (
    "gpu_2d_cross_build_pin",
    "gpu_3d_m2",
    "gpu_3d_m3",
    "gpu_3d_m4",
    "gpu_3d_m5",
    "gpu_3d_m6",
    "gpu_camera_off",
    "gpu_camera_zoom",
    "gpu_lighting_off",
    "gpu_look_grade",
    "gpu_look_post",
    "gpu_look_shadow",
    "gpu_look_sway",
    "gpu_palette",
    "gpu_readback",
)
DEFAULT_10_GPU_BINARIES = tuple(
    b
    for b in ALL_15_GPU_BINARIES
    if b not in ("gpu_3d_m2", "gpu_3d_m3", "gpu_3d_m4", "gpu_3d_m5", "gpu_3d_m6")
)
MESH3D_6_GPU_BINARIES = (
    "gpu_2d_cross_build_pin",
    "gpu_3d_m2",
    "gpu_3d_m3",
    "gpu_3d_m4",
    "gpu_3d_m5",
    "gpu_3d_m6",
)

WASM_SECTION_NAMES = {
    1: "type",
    2: "import",
    3: "function",
    4: "table",
    5: "memory",
    6: "global",
    7: "export",
    8: "start",
    9: "element",
    10: "code",
    11: "data",
    12: "datacount",
}


def emit(text: str, end: str = "\n") -> None:
    """Prints to stdout while tracking cumulative output bytes for the receipt cap."""
    global LOGGED_BYTES
    chunk = f"{text}{end}"
    LOGGED_BYTES += len(chunk.encode("utf-8", errors="replace"))
    sys.stdout.write(chunk)
    sys.stdout.flush()


ROOT = Path(__file__).resolve().parents[2]
WORKDIR = Path(os.environ.get("PATINA_WORKDIR", "/home/ubuntu/WorkDIR")).resolve()
BASE_ENGINE_REPO = Path(
    os.environ.get("PATINA_BASE_ENGINE_REPO", str(WORKDIR / "engine"))
).resolve()

PATINA_TMPDIR = Path(
    os.environ.get("TMPDIR", "/home/ubuntu/.cache/patina-tmp")
).resolve()

TARGET_DIR = Path(
    os.environ.get("CARGO_TARGET_DIR", "/home/ubuntu/.cargo-target/p2-3d-m6")
).resolve()
BASE_WASM_TARGET_DIR = Path("/home/ubuntu/.cargo-target/p2-3d-m6-basewasm").resolve()
DOWNSTREAM_TARGET_DIR = Path("/home/ubuntu/.cargo-target/p2-3d-m6-downstream").resolve()

M2_PROOF_STRIP_PNG = Path(
    os.environ.get(
        "M2_PROOF_PNG", "/home/ubuntu/WorkDIR/engine-wt/m2_route_a2_dawn_to_dusk_strip.png"
    )
).resolve()
M3_PROOF_STRIP_PNG = Path(
    os.environ.get(
        "M3_PROOF_PNG", "/home/ubuntu/WorkDIR/engine-wt/m3_glb_hierarchy_mip_strip.png"
    )
).resolve()
M4_PROOF_STRIP_PNG = Path(
    os.environ.get(
        "M4_PROOF_PNG", "/home/ubuntu/WorkDIR/engine-wt/m4_cascaded_shadows_strip.png"
    )
).resolve()
M5_PROOF_STRIP_PNG = Path(
    os.environ.get(
        "M5_PROOF_PNG", "/home/ubuntu/WorkDIR/engine-wt/m5_local_lights_bloom_strip.png"
    )
).resolve()
M6_PROOF_STRIP_PNG = Path(
    os.environ.get(
        "M6_PROOF_PNG", "/home/ubuntu/WorkDIR/engine-wt/m6_sky_and_height_fog_strip.png"
    )
).resolve()
WEBGL2_SMOKE_PNG = Path(
    os.environ.get(
        "M2_WEBGL2_PNG", "/home/ubuntu/WorkDIR/engine-wt/m2_webgl2_chromium_smoke.png"
    )
).resolve()
WEBGL2_SMOKE_MJS = ROOT / "tools/m2_verify/webgl2_smoke_m2.mjs"
WASI_HOSTILE_MEM_MJS = ROOT / "tools/m2_verify/wasi_hostile_mem_m3.mjs"

RUN_WASI = """#!/opt/node24/bin/node
import { readFile } from 'node:fs/promises';
import { WASI } from 'node:wasi';
import { argv, env } from 'node:process';

const wasmPath = argv[2];
const wasmArgs = ['wasm-test', ...argv.slice(3)];
const tmpHostDir = env.TMPDIR || '/home/ubuntu/.cache/patina-tmp';
const wasi = new WASI({
  version: 'preview1',
  args: wasmArgs,
  env,
  preopens: { '/tmp': tmpHostDir },
});

const wasmBytes = await readFile(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, wasi.getImportObject());
const code = wasi.start(instance);
process.exit(code ?? 0);
"""

TEST_RESULT_RE = re.compile(
    r"test result: ok\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;"
)
RUNNING_HEADER_RE = re.compile(
    r"^\s*Running\s+(?:unittests\s+\S+|tests/([A-Za-z0-9_]+)\.rs)\s+\(",
    re.MULTILINE,
)


def verify_zero_bare_asserts_in_self() -> None:
    self_path = Path(__file__).resolve()
    tree = ast.parse(self_path.read_text(encoding="utf-8"), filename=str(self_path))
    assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    ensure(
        not assert_nodes,
        f"Found {len(assert_nodes)} bare assert statement(s) in {self_path}; use ensure(...) only",
    )


def verify_test_results_zero_unexpected_ignored(
    step_name: str,
    full_out: str,
    allow_single_look_post_benchmark: bool = False,
) -> None:
    matches = TEST_RESULT_RE.findall(full_out)
    ensure(
        len(matches) >= 1,
        f"Step {step_name} produced zero `test result: ok.` summary lines",
    )
    nonzero_ignored: list[tuple[int, int, int]] = []
    for passed_s, failed_s, ignored_s in matches:
        passed, failed, ignored = int(passed_s), int(failed_s), int(ignored_s)
        ensure(failed == 0, f"Step {step_name} had failed={failed} in test result")
        if ignored != 0:
            nonzero_ignored.append((passed, failed, ignored))
    if not allow_single_look_post_benchmark:
        ensure(
            not nonzero_ignored,
            f"Step {step_name} had unexpected ignored tests: {nonzero_ignored}",
        )
    else:
        ensure(
            len(nonzero_ignored) <= 1
            and all(t == (7, 0, 1) for t in nonzero_ignored),
            f"Step {step_name} had unexpected ignored test counts outside gpu_look_post's 1 benchmark: {nonzero_ignored}",
        )


def verify_test_results_zero_failed(step_name: str, full_out: str, min_passed: int = 1) -> None:
    matches = TEST_RESULT_RE.findall(full_out)
    ensure(
        len(matches) >= 1,
        f"Step {step_name} produced zero `test result: ok.` summary lines",
    )
    total_passed = 0
    total_ignored = 0
    for passed_s, failed_s, ignored_s in matches:
        passed, failed, ignored = int(passed_s), int(failed_s), int(ignored_s)
        ensure(failed == 0, f"Step {step_name} had failed={failed} in test result")
        total_passed += passed
        total_ignored += ignored
    ensure(
        total_passed >= min_passed,
        f"Step {step_name} total_passed={total_passed} < min_passed={min_passed}",
    )
    emit(
        f"TEST_SUMMARY[{step_name}]: suites={len(matches)} passed={total_passed} failed=0 ignored={total_ignored}"
    )


def verify_distinct_gpu_binaries_have_backend_banner(
    step_name: str,
    full_out: str,
    expected_backend_title: str,
    expected_binaries: tuple[str, ...],
) -> None:
    """Verifies `[gpu_backend] backend=<Vulkan|Gl> ` inside EACH distinct `Running tests/gpu_*.rs` section."""
    headers = list(RUNNING_HEADER_RE.finditer(full_out))
    sections_by_bin: dict[str, str] = {}
    for idx, match in enumerate(headers):
        bin_name = match.group(1)
        if not bin_name:
            continue
        start = match.end()
        end = headers[idx + 1].start() if (idx + 1) < len(headers) else len(full_out)
        sections_by_bin[bin_name] = sections_by_bin.get(bin_name, "") + full_out[start:end]

    banner_needle = f"[gpu_backend] backend={expected_backend_title} "
    missing_headers: list[str] = []
    missing_banners: list[str] = []
    for req_bin in expected_binaries:
        sec = sections_by_bin.get(req_bin)
        if sec is None:
            missing_headers.append(req_bin)
        elif banner_needle not in sec:
            missing_banners.append(req_bin)

    ensure(
        not missing_headers and not missing_banners,
        f"Step {step_name} missing `Running tests/<bin>.rs` headers={missing_headers} or `{banner_needle}` banners={missing_banners}",
    )
    emit(
        f"GPU_BACKEND_DISTINCT_BINARIES[{step_name}]={len(expected_binaries)}/{len(expected_binaries)} backend={expected_backend_title}"
    )


def verify_gpu_binary_passed_count(
    step_name: str,
    full_out: str,
    bin_name: str,
    expected_passed: int,
) -> None:
    """Verifies the exact `passed` count (`failed=0, ignored=0`) of a named `Running tests/<bin>.rs` suite."""
    headers = list(RUNNING_HEADER_RE.finditer(full_out))
    sec = ""
    for idx, match in enumerate(headers):
        if match.group(1) == bin_name:
            start = match.end()
            end = headers[idx + 1].start() if (idx + 1) < len(headers) else len(full_out)
            sec += full_out[start:end]
    ensure(bool(sec), f"Step {step_name} missing `Running tests/{bin_name}.rs` section")
    matches = TEST_RESULT_RE.findall(sec)
    ensure(
        matches == [(str(expected_passed), "0", "0")],
        f"Step {step_name} `{bin_name}` expected {expected_passed} passed / 0 failed / 0 ignored, got {matches}",
    )
    emit(f"GPU_BINARY_PASSED_COUNT[{step_name}:{bin_name}]={expected_passed}")


def read_uleb128(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        ensure(pos < len(data), "Truncated LEB128 in Wasm binary")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7
        ensure(shift <= 35, "Overlong LEB128 in Wasm binary")


def parse_wasm_sections(wasm_bytes: bytes) -> list[tuple[str, int, str]]:
    """Parses all WebAssembly 1.0 binary sections, returning `(section_label, payload_len, payload_sha256)`."""
    ensure(
        len(wasm_bytes) >= 8 and wasm_bytes[:8] == b"\x00asm\x01\x00\x00\x00",
        "Invalid WebAssembly magic/version header",
    )
    pos = 8
    sections: list[tuple[str, int, str]] = []
    while pos < len(wasm_bytes):
        sec_id = wasm_bytes[pos]
        pos += 1
        payload_len, pos = read_uleb128(wasm_bytes, pos)
        end = pos + payload_len
        ensure(end <= len(wasm_bytes), f"Wasm section {sec_id} exceeds EOF")
        payload = wasm_bytes[pos:end]
        if sec_id == 0:
            name_len, name_pos = read_uleb128(payload, 0)
            ensure(name_pos + name_len <= len(payload), "Invalid Wasm custom section name length")
            custom_name = payload[name_pos : name_pos + name_len].decode("utf-8", errors="replace")
            label = f"custom:{custom_name}"
        else:
            label = WASM_SECTION_NAMES.get(sec_id, f"id_{sec_id}")
        digest = hashlib.sha256(payload).hexdigest()
        sections.append((label, payload_len, digest))
        pos = end
    return sections


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def format_cmd_line(
    cmd: list[str],
    extra_env: dict[str, str] | None,
    unset_keys: list[str] | None,
) -> str:
    parts: list[str] = []
    if unset_keys:
        parts.append("env")
        for k in unset_keys:
            parts.append(f"-u {shlex.quote(k)}")
    if extra_env:
        for k, v in extra_env.items():
            parts.append(f"{k}={shlex.quote(v)}")
    parts.extend(shlex.quote(c) for c in cmd)
    return " ".join(parts)


def run_step(
    name: str,
    cmd: list[str],
    base_env: dict[str, str],
    cwd: Path = ROOT,
    extra_env: dict[str, str] | None = None,
    unset_keys: list[str] | None = None,
    expect_exit: int | None = 0,
    require_substrings: list[str] | None = None,
    require_regexes: list[str] | None = None,
    require_absent_regexes: list[str] | None = None,
    require_regex_counts: dict[str, int] | None = None,
    compact_show_output_chatter: bool = False,
) -> str:
    env = dict(base_env)
    if unset_keys:
        for k in unset_keys:
            env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    cmd_str = format_cmd_line(cmd, extra_env, unset_keys)
    emit(f"\n>>> STEP [{name}] (cwd={cwd})")
    emit(f">>> CMD: {cmd_str}")
    if compact_show_output_chatter:
        emit(
            ">>> LOG_COMPACTION: preserving all Running/Doc-tests headers, [gpu_*]/STRICT/SKIP/WARN/ERROR lines & test result summaries; collapsing non-GPU `test ... ok` & `--show-output` duplicate echo blocks"
        )

    keep_Important = (
        "Running ",
        "Doc-tests ",
        "Compiling ",
        "Checking ",
        "Finished ",
        "running ",
        "test result:",
        "test gpu_m4_",
        "test gpu_m5_",
        "test gpu_m6_",
        "[hostile_mem_child]",
        "[gpu_backend]",
        "[gpu_",
        "STRICT ",
        "SKIP ",
        "FAILED",
        "panicked",
        "error",
        "WARN",
        "ERROR",
    )

    collected: list[str] = []
    compacted_lines = 0
    seen_gpu_backend_in_section = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if proc.stdout is None:
        raise RuntimeError(f"Failed to capture stdout pipe for step {name}")
    for line in proc.stdout:
        collected.append(line)
        if not compact_show_output_chatter:
            emit(line, end="")
        else:
            if "Running " in line or "Doc-tests " in line:
                seen_gpu_backend_in_section = False
            stripped = line.strip()
            if "[gpu_backend]" in line:
                if not seen_gpu_backend_in_section:
                    seen_gpu_backend_in_section = True
                    emit(line, end="")
                else:
                    compacted_lines += 1
            elif stripped and any(tok in line for tok in keep_Important):
                emit(line, end="")
            else:
                compacted_lines += 1
    rc = proc.wait()
    if compact_show_output_chatter:
        if rc != 0:
            # Always dump 100% of raw uncompacted lines on any non-zero exit!
            emit(">>> NONZERO_EXIT_FULL_RAW_TRANSCRIPT:")
            for line in collected:
                emit(line, end="")
        else:
            emit(f">>> COMPACTED_ROUTINE_LINES[{name}]={compacted_lines}")
    emit(f"STEP_EXIT[{name}]={rc}")
    if expect_exit is not None:
        if rc != expect_exit:
            raise RuntimeError(f"Step {name} exited with {rc}, expected {expect_exit}")
    else:
        if rc == 0:
            raise RuntimeError(f"Negative probe step {name} unexpectedly exited 0")

    full_out = "".join(collected)
    if require_substrings:
        for sub in require_substrings:
            ensure(
                sub in full_out,
                f"Step {name} output missing required substring {sub!r}",
            )
    if require_regexes:
        for pat in require_regexes:
            ensure(
                re.search(pat, full_out) is not None,
                f"Step {name} output did not match required regex {pat!r}",
            )
    if require_absent_regexes:
        for pat in require_absent_regexes:
            ensure(
                re.search(pat, full_out) is None,
                f"Step {name} output matched forbidden regex {pat!r}",
            )
    if require_regex_counts:
        for pat, expected_count in require_regex_counts.items():
            actual_count = len(re.findall(pat, full_out))
            ensure(
                actual_count == expected_count,
                f"Step {name} regex {pat!r} count {actual_count} != expected {expected_count}",
            )
    return full_out


def find_downstream_repo(workdir: Path) -> Path:
    override = os.environ.get("PATINA_DOWNSTREAM_REPO")
    if override:
        return Path(override).resolve()
    for child in sorted(workdir.iterdir()):
        cargo_toml = child / "Cargo.toml"
        if child.is_dir() and cargo_toml.is_file():
            txt = cargo_toml.read_text(encoding="utf-8", errors="ignore")
            if "../engine/crates/" in txt:
                return child.resolve()
    raise RuntimeError(f"No downstream workspace referencing ../engine/crates/ found in {workdir}")


def discover_workspace_packages(repo_dir: Path) -> tuple[list[str], str | None, dict[str, str]]:
    crates_dir = repo_dir / "crates"
    pkg_names: list[str] = []
    client_pkg: str | None = None
    mute_env: dict[str, str] = {"PATINA_MUTE": "1"}
    if crates_dir.is_dir():
        for sub in sorted(crates_dir.iterdir()):
            ct = sub / "Cargo.toml"
            if sub.is_dir() and ct.is_file():
                m = re.search(r'^name\s*=\s*"([^"]+)"', ct.read_text(encoding="utf-8"), re.M)
                if m:
                    name = m.group(1)
                    pkg_names.append(name)
                    prefix = name.split("-")[0].upper()
                    mute_env[f"{prefix}_MUTE"] = "1"
                    if name.endswith("-client"):
                        client_pkg = name
    pkg_names.sort()
    return pkg_names, client_pkg, mute_env


def decode_png_distinct_rgb5(png_path: Path) -> tuple[int, int, int]:
    png_raw = png_path.read_bytes()
    ensure(png_raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {png_path}")
    pos = 8
    idat = bytearray()
    w = h = color_type = 0
    while pos < len(png_raw):
        ln = struct.unpack(">I", png_raw[pos : pos + 4])[0]
        tag = png_raw[pos + 4 : pos + 8]
        payload = png_raw[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, _bit_depth, color_type = struct.unpack(">IIBB", payload[:10])
        elif tag == b"IDAT":
            idat.extend(payload)
    decomp = zlib.decompress(bytes(idat))
    bpp = 4 if color_type == 6 else 3
    stride = w * bpp
    prev_row = bytearray(stride)
    distinct_buckets = set()
    for y in range(h):
        f_type = decomp[y * (stride + 1)]
        row = bytearray(decomp[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
        if f_type == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif f_type == 2:
            for i in range(stride):
                row[i] = (row[i] + prev_row[i]) & 0xFF
        elif f_type == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif f_type == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev_row[i]
                c = prev_row[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        prev_row = row
        if y % 4 == 0:
            for x in range(0, w, 4):
                off = x * bpp
                distinct_buckets.add((row[off] >> 3, row[off + 1] >> 3, row[off + 2] >> 3))
    return w, h, len(distinct_buckets)


def find_latest_artifact(pattern: str, executable_only: bool = False) -> Path:
    matches = sorted(glob.glob(pattern), key=os.path.getmtime)
    filtered = [
        Path(p)
        for p in matches
        if not p.endswith(".d") and (not executable_only or os.access(p, os.X_OK))
    ]
    ensure(len(filtered) >= 1, f"No built artifact matched {pattern!r}")
    return filtered[-1]


def main() -> None:
    verify_zero_bare_asserts_in_self()
    emit("VERIFY_RUNNER_ZERO_BARE_ASSERTS=PASS")

    PATINA_TMPDIR.mkdir(parents=True, exist_ok=True)
    ensure(
        not str(PATINA_TMPDIR).startswith("/tmp"),
        f"TMPDIR must not point inside /tmp: got {PATINA_TMPDIR}",
    )

    wasi_runner_fd, wasi_runner_str = tempfile.mkstemp(
        prefix="patina_wasi_m3_", suffix=".mjs", dir=str(PATINA_TMPDIR)
    )
    os.close(wasi_runner_fd)
    wasi_runner = Path(wasi_runner_str)
    wasi_runner.write_bytes(RUN_WASI.encode("utf-8"))
    wasi_runner.chmod(0o755)

    incoming_env = dict(os.environ)
    runner_overrides = {
        "CARGO_TARGET_DIR": str(TARGET_DIR),
        "TMPDIR": str(PATINA_TMPDIR),
        "TEMP": str(PATINA_TMPDIR),
        "TMP": str(PATINA_TMPDIR),
        "CARGO_TARGET_WASM32_WASIP1_RUNNER": str(wasi_runner),
        "PATINA_MUTE": "1",
        "RUST_LOG": incoming_env.get("RUST_LOG", "warn"),
    }
    base_env = dict(incoming_env)
    path_prepend = "/home/ubuntu/.cargo/bin:/opt/node24/bin"
    base_env["PATH"] = f"{path_prepend}:{incoming_env.get('PATH', '')}"
    base_env.update(runner_overrides)

    try:
        # Filtered incoming environment + runner baseline overrides (#2047 Nit 14)
        filtered_keys = (
            "CARGO_TARGET_DIR",
            "TMPDIR",
            "PATINA_MUTE",
            "RUST_LOG",
            "RUSTFLAGS",
            "RUSTDOCFLAGS",
            "ENGINE_GPU_TESTS",
            "WGPU_BACKEND",
            "PATINA_EXPECT_GPU_BACKEND",
            "PATINA_REQUIRE_PINNED_SHA256",
            "VK_ICD_FILENAMES",
            "VK_DRIVER_FILES",
            "EGL_PLATFORM",
            "LIBGL_ALWAYS_SOFTWARE",
            "CARGO_TARGET_WASM32_WASIP1_RUNNER",
            "REQUIRE_CLEAN_ENGINE_FOR_RECEIPT",
        )
        incoming_summary = " ".join(
            f"{k}={incoming_env.get(k, '<unset>')!r}" for k in filtered_keys
        )
        override_summary = " ".join(
            [f"PATH_PREPEND={path_prepend!r}"]
            + [f"{k}={v!r}" for k, v in runner_overrides.items()]
        )
        emit(f"VERIFY_INCOMING_ENV: {incoming_summary}")
        emit(f"VERIFY_RUNNER_ENV_OVERRIDES: {override_summary}")

        for tool_name, tool_cmd in [
            ("rustc", ["rustc", "-V"]),
            ("cargo", ["cargo", "-V"]),
            ("node", ["/opt/node24/bin/node", "-v"]),
            ("wasm_bindgen", ["/home/ubuntu/.cargo/bin/wasm-bindgen", "-V"]),
        ]:
            ver = (
                subprocess.check_output(tool_cmd, env=base_env, cwd=str(ROOT))
                .decode("utf-8", errors="replace")
                .strip()
            )
            emit(f"TOOL_VERSION[{tool_name}]={ver}")

        head_sha = run_step("engine_rev_parse_head", ["git", "rev-parse", "HEAD"], base_env).strip()
        status_out = run_step("engine_git_status_short", ["git", "status", "--short"], base_env).strip()
        emit(f"ENGINE_HEAD_SHA={head_sha}")
        emit(f"ENGINE_STATUS_LINES={0 if not status_out else len(status_out.splitlines())}")
        if os.environ.get("REQUIRE_CLEAN_ENGINE_FOR_RECEIPT") == "1":
            ensure(
                status_out == "",
                f"Expected clean engine worktree for receipt, got:\n{status_out}",
            )

        run_step(
            "m3_verify_tool_sha256",
            [
                "sha256sum",
                "tools/m2_verify/verify_m2_gates.py",
                "tools/m2_verify/webgl2_smoke_m2.mjs",
                "tools/m2_verify/wasi_hostile_mem_m3.mjs",
            ],
            base_env,
        )

        run_step(
            "negative_probe_python_optimize_refused",
            [sys.executable, "-O", "tools/m2_verify/verify_m2_gates.py"],
            base_env,
            expect_exit=None,
            require_substrings=[
                "Refusing to run tools/m2_verify/verify_m2_gates.py under python -O / PYTHONOPTIMIZE"
            ],
        )

        # 0. LF & zero-game-name hygiene across engine crates, ADR-0010, ci.yml, and tools/m2_verify.
        banned = (
            "keep" + "kin",
            "monster" + "game",
            "wen" + "dle",
            "moss" + "let",
            "kil" + "nip",
            "fizz" + "bill",
        )
        banned_hits: list[tuple[str, str]] = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            if ".git" in dirnames:
                dirnames.remove(".git")
            for fn in filenames:
                if not fn.endswith((".rs", ".toml", ".wgsl", ".md", ".py", ".mjs", ".yml")):
                    continue
                p = Path(dirpath) / fn
                raw = p.read_bytes()
                if b"\r" in raw:
                    raise RuntimeError(f"CR byte found in {p}")
                rel = p.relative_to(ROOT).as_posix()
                if rel.startswith(
                    (
                        ".github/workflows/",
                        "crates/engine_assets/",
                        "crates/engine_mesh/",
                        "crates/engine_render/",
                        "crates/engine_core/",
                        "crates/engine/src/",
                        "crates/engine/examples/first_light_3d.rs",
                        "docs/adr/0010",
                        "tools/m2_verify/",
                    )
                ):
                    low = raw.decode("utf-8", errors="replace").lower()
                    for b in banned:
                        if b in low:
                            banned_hits.append((rel, b))
        ensure(not banned_hits, f"Banned proper nouns found: {banned_hits}")
        ci_yml_txt = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        req_ci_gpu_cmd = (
            "cargo test --locked -p engine_render --features mesh3d "
            "--test gpu_2d_cross_build_pin --test gpu_3d_m2 --test gpu_3d_m3 "
            "--test gpu_3d_m4 --test gpu_3d_m5 --test gpu_3d_m6 -- --test-threads=1 --show-output"
        )
        req_ci_fl_cmd = "cargo test --locked -p engine --features mesh3d --example first_light_3d"
        ensure(
            req_ci_gpu_cmd in ci_yml_txt,
            f".github/workflows/ci.yml missing exact mesh3d GPU suite command: {req_ci_gpu_cmd!r}",
        )
        ensure(
            req_ci_fl_cmd in ci_yml_txt,
            f".github/workflows/ci.yml missing exact first_light_3d unit-test command: {req_ci_fl_cmd!r}",
        )
        emit(
            "ENGINE_LF_AND_GAME_NAME_HYGIENE=PASS (0 CR, 0 game names, ci.yml mesh3d m2..m6 + first_light_3d wired)"
        )

        # 1. Formatting & Truly Fresh Clippy (native, wasm32-unknown-unknown, wasm32-wasip1)
        run_step("cargo_fmt_check", ["cargo", "fmt", "--all", "--", "--check"], base_env)

        run_step(
            "prewarm_deps_native",
            [
                "cargo",
                "check",
                "-q",
                "--locked",
                "-p",
                "engine_assets",
                "-p",
                "engine_mesh",
                "-p",
                "engine_render",
                "-p",
                "engine_ui",
                "-p",
                "engine_text",
                "-p",
                "engine_tilemap",
                "-p",
                "engine",
                "--features",
                "engine/mesh3d,engine_render/mesh3d",
                "--all-targets",
            ],
            base_env,
        )
        run_step(
            "prewarm_deps_wasm32",
            [
                "cargo",
                "check",
                "-q",
                "--locked",
                "--target",
                "wasm32-unknown-unknown",
                "-p",
                "engine_assets",
                "-p",
                "engine_mesh",
                "-p",
                "engine_render",
                "-p",
                "engine",
                "--features",
                "engine/mesh3d,engine_render/mesh3d",
                "--lib",
                "--examples",
            ],
            base_env,
        )
        run_step(
            "prewarm_deps_wasip1",
            [
                "cargo",
                "check",
                "-q",
                "--locked",
                "--target",
                "wasm32-wasip1",
                "-p",
                "engine_camera",
                "-p",
                "engine_mesh",
                "--all-targets",
            ],
            base_env,
        )

        fresh_clippy_regexes = [
            r"(Checking|Compiling) engine_assets v0\.1\.0",
            r"(Checking|Compiling) engine_mesh v0\.1\.0",
            r"(Checking|Compiling) engine_render v0\.1\.0",
            r"(Checking|Compiling) engine v0\.1\.0",
        ]
        four_pkgs = [
            "-p",
            "engine_assets",
            "-p",
            "engine_mesh",
            "-p",
            "engine_render",
            "-p",
            "engine",
        ]

        run_step(
            "clean_before_clippy_default_native",
            ["cargo", "clean", "-q", *four_pkgs],
            base_env,
        )
        run_step(
            "clippy_default_native",
            ["cargo", "clippy", "--locked", *four_pkgs, "--all-targets", "--", "-D", "warnings"],
            base_env,
            require_regexes=fresh_clippy_regexes,
        )

        run_step(
            "clean_before_clippy_mesh3d_native",
            ["cargo", "clean", "-q", *four_pkgs],
            base_env,
        )
        run_step(
            "clippy_mesh3d_native",
            [
                "cargo",
                "clippy",
                "--locked",
                *four_pkgs,
                "--features",
                "engine/mesh3d,engine_render/mesh3d",
                "--all-targets",
                "--",
                "-D",
                "warnings",
            ],
            base_env,
            require_regexes=fresh_clippy_regexes,
        )

        run_step(
            "clean_before_clippy_default_wasm32",
            ["cargo", "clean", "-q", "--target", "wasm32-unknown-unknown", *four_pkgs],
            base_env,
        )
        run_step(
            "clippy_default_wasm32",
            [
                "cargo",
                "clippy",
                "--locked",
                "--target",
                "wasm32-unknown-unknown",
                *four_pkgs,
                "--lib",
                "--examples",
                "--",
                "-D",
                "warnings",
            ],
            base_env,
            require_regexes=fresh_clippy_regexes,
        )

        run_step(
            "clean_before_clippy_mesh3d_wasm32",
            ["cargo", "clean", "-q", "--target", "wasm32-unknown-unknown", *four_pkgs],
            base_env,
        )
        run_step(
            "clippy_mesh3d_wasm32",
            [
                "cargo",
                "clippy",
                "--locked",
                "--target",
                "wasm32-unknown-unknown",
                *four_pkgs,
                "--features",
                "engine/mesh3d,engine_render/mesh3d",
                "--lib",
                "--examples",
                "--",
                "-D",
                "warnings",
            ],
            base_env,
            require_regexes=fresh_clippy_regexes,
        )

        run_step(
            "clean_before_clippy_wasip1",
            [
                "cargo",
                "clean",
                "-q",
                "--target",
                "wasm32-wasip1",
                "-p",
                "engine_camera",
                "-p",
                "engine_mesh",
            ],
            base_env,
        )
        run_step(
            "clippy_wasip1_camera_and_mesh",
            [
                "cargo",
                "clippy",
                "--locked",
                "-p",
                "engine_camera",
                "-p",
                "engine_mesh",
                "--all-targets",
                "--target",
                "wasm32-wasip1",
                "--",
                "-D",
                "warnings",
            ],
            base_env,
            require_regexes=[
                r"(Checking|Compiling) engine_camera v0\.1\.0",
                r"(Checking|Compiling) engine_mesh v0\.1\.0",
            ],
        )

        # 2. Fresh Rustdoc (`$CARGO_TARGET_DIR/doc` deleted first + echoed `RUSTDOCFLAGS="-D warnings"`)
        run_step("clean_rustdoc_cache", ["rm", "-rf", str(TARGET_DIR / "doc")], base_env)
        run_step(
            "rustdoc_fresh_workspace_all_features",
            ["cargo", "doc", "--locked", "--no-deps", "--workspace", "--all-features"],
            base_env,
            extra_env={"RUSTDOCFLAGS": "-D warnings"},
            require_substrings=[
                "Documenting engine_assets",
                "Documenting engine_mesh",
                "Documenting engine_render",
                "Documenting engine ",
            ],
        )

        # 3. Pure-CPU, Out-of-Process Native Hostile Memory, & Fresh-Instance 32-bit WASI Memory Gates
        out_ws = run_step(
            "test_engine_core_world_space",
            ["cargo", "test", "-q", "--locked", "-p", "engine_core", "--lib", "world_space"],
            base_env,
        )
        verify_test_results_zero_unexpected_ignored("test_engine_core_world_space", out_ws)

        out_assets = run_step(
            "test_native_engine_assets",
            ["cargo", "test", "-q", "--locked", "-p", "engine_assets"],
            base_env,
        )
        verify_test_results_zero_unexpected_ignored("test_native_engine_assets", out_assets)

        out_mesh_nat = run_step(
            "test_native_engine_mesh_and_out_of_process_memory",
            ["cargo", "test", "--locked", "-p", "engine_mesh", "--", "--nocapture"],
            base_env,
            compact_show_output_chatter=True,
            require_substrings=[
                "mikktspace_weld_by_sort_welds_same_handed_seams_and_isolates_mirrored_or_mixed_seams ... ok",
                "to_uniform_sanitizes_all_nan_and_infinite_public_fields_to_finite_values ... ok",
                "glb_m3_r3_blocker_png_span_dedup_input_budget_framing_and_iccp_policy ... ok",
                "glb_m3_r3_shared_deser_budgets_instanced_draw_budget_and_all_nits ... ok",
                "glb_m3_r3_1_sanitizes_control_and_long_strings_in_post_parse_errors ... ok",
                "glb_rejects_u32_overflow_counts_offsets_sparse_and_invalid_scenes_on_native_and_wasi ... ok",
                "shadow::tests::one_vs_two_cascades_enclose_frustum_slices_and_stay_within_webgl2_2048_and_4096_limits ... ok",
                "shadow::tests::stationary_world_points_have_zero_texel_crawl_under_camera_translation_and_rotation ... ok",
                "shadow::tests::zenith_sun_arc_is_continuous_and_degenerate_cartesian_grid_never_panics_or_emits_nan ... ok",
                "atmosphere::tests::height_fog_cpu_matches_riemann_quadrature_and_is_continuous_across_horizontal_taylor_seam ... ok",
                "atmosphere::tests::hostile_nan_and_infinite_sky_and_fog_parameters_never_panic_or_emit_nan ... ok",
                "atmosphere::tests::height_fog_cpu_mirror_pins_exact_ieee754_f32_to_bits_and_color_override ... ok",
                "[hostile_mem_child] case=calibration_8mib ",
                "[hostile_mem_child] case=max_budget_valid_glb ",
                "[hostile_mem_child] case=max_budget_no_tangent_consistent_uv ",
                "[hostile_mem_child] case=max_budget_no_tangent_mixed_uv ",
                "[hostile_mem_child] case=max_budget_no_tangent_mixed_uv_data_uri_png ",
                "out_of_process_hostile_and_max_budget_glb_memory_gate",
            ],
        )
        verify_test_results_zero_unexpected_ignored(
            "test_native_engine_mesh_and_out_of_process_memory", out_mesh_nat
        )

        out_mesh_wasi = run_step(
            "test_wasi_engine_mesh_standalone",
            [
                "cargo",
                "test",
                "--locked",
                "--target",
                "wasm32-wasip1",
                "-p",
                "engine_mesh",
                "--lib",
                "--tests",
            ],
            base_env,
            compact_show_output_chatter=True,
            require_substrings=[
                "mikktspace_weld_by_sort_welds_same_handed_seams_and_isolates_mirrored_or_mixed_seams ... ok",
                "to_uniform_sanitizes_all_nan_and_infinite_public_fields_to_finite_values ... ok",
                "glb_m3_r3_blocker_png_span_dedup_input_budget_framing_and_iccp_policy ... ok",
                "glb_m3_r3_shared_deser_budgets_instanced_draw_budget_and_all_nits ... ok",
                "glb_m3_r3_1_sanitizes_control_and_long_strings_in_post_parse_errors ... ok",
                "shadow::tests::one_vs_two_cascades_enclose_frustum_slices_and_stay_within_webgl2_2048_and_4096_limits ... ok",
                "shadow::tests::stationary_world_points_have_zero_texel_crawl_under_camera_translation_and_rotation ... ok",
                "shadow::tests::zenith_sun_arc_is_continuous_and_degenerate_cartesian_grid_never_panics_or_emits_nan ... ok",
                "atmosphere::tests::height_fog_cpu_matches_riemann_quadrature_and_is_continuous_across_horizontal_taylor_seam ... ok",
                "atmosphere::tests::hostile_nan_and_infinite_sky_and_fog_parameters_never_panic_or_emit_nan ... ok",
                "atmosphere::tests::height_fog_cpu_mirror_pins_exact_ieee754_f32_to_bits_and_color_override ... ok",
                "out_of_process_hostile_and_max_budget_glb_memory_gate ... ok",
            ],
        )
        verify_test_results_zero_unexpected_ignored(
            "test_wasi_engine_mesh_standalone", out_mesh_wasi
        )

        nat_hostile_bin = find_latest_artifact(
            str(TARGET_DIR / "debug/deps/gltf_hostile_memory-*"), executable_only=True
        )
        wasi_hostile_wasm = find_latest_artifact(
            str(TARGET_DIR / "wasm32-wasip1/debug/deps/gltf_hostile_memory-*.wasm")
        )
        run_step(
            "wasi_out_of_process_hostile_and_max_budget_memory",
            [
                "/opt/node24/bin/node",
                "--no-warnings",
                str(WASI_HOSTILE_MEM_MJS),
                str(nat_hostile_bin),
                str(wasi_hostile_wasm),
            ],
            base_env,
            require_substrings=[
                "[hostile_mem_child] case=calibration_8mib ",
                "[hostile_mem_child] case=children_4079x2049 ",
                "[hostile_mem_child] case=aliased_1024_views_66mb_png ",
                "[hostile_mem_child] case=instanced_4096x3m_indices ",
                "[hostile_mem_child] case=max_budget_valid_glb ",
                "[hostile_mem_child] case=max_budget_no_tangent_consistent_uv ",
                "[hostile_mem_child] case=max_budget_no_tangent_mixed_uv ",
                "[hostile_mem_child] case=max_budget_no_tangent_mixed_uv_data_uri_png ",
                "WASI_OUT_OF_PROCESS_HOSTILE_MEM_PASS=1 CASES=15",
            ],
        )

        out_rl = run_step(
            "test_engine_render_lib_mesh3d",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--lib",
            ],
            base_env,
        )
        verify_test_results_zero_unexpected_ignored("test_engine_render_lib_mesh3d", out_rl)

        run_step(
            "test_engine_facade_default_and_mesh3d",
            ["cargo", "test", "-q", "--locked", "-p", "engine", "--features", "mesh3d"],
            base_env,
        )

        # #2169 Item 10: Run `first_light_3d` `smoke_clock` precedence unit tests live in receipt!
        out_fl_unit = run_step(
            "test_first_light_3d_smoke_clock_precedence",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine",
                "--features",
                "mesh3d",
                "--example",
                "first_light_3d",
                "--",
                "--show-output",
            ],
            base_env,
            require_substrings=[
                "smoke_clock_precedence_last_valid_wins_and_invalid_never_clears_valid_fallback ... ok"
            ],
        )
        verify_test_results_zero_unexpected_ignored(
            "test_first_light_3d_smoke_clock_precedence", out_fl_unit
        )

        # 4. Live Fail-Closed & `PATINA_SIMULATE_UNPINNED_FOR_TEST=1` Probes
        run_step(
            "build_gpu_2d_pin_test_binary",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "--no-run",
                "-p",
                "engine_render",
                "--test",
                "gpu_2d_cross_build_pin",
            ],
            base_env,
            extra_env={"ENGINE_GPU_TESTS": "1"},
        )
        run_step(
            "negative_probe_fail_closed_unset_backend_env",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--test",
                "gpu_2d_cross_build_pin",
                "cross_build_2d_frame_matches_checked_in_sha256_on_vulkan_and_gl",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={"ENGINE_GPU_TESTS": "1"},
            unset_keys=["PATINA_EXPECT_GPU_BACKEND", "WGPU_BACKEND"],
            expect_exit=101,
            require_substrings=[
                "GPU test fail-closed: neither PATINA_EXPECT_GPU_BACKEND nor WGPU_BACKEND is set; set one explicitly"
            ],
        )
        run_step(
            "negative_probe_fail_closed_live_backend_mismatch",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--test",
                "gpu_2d_cross_build_pin",
                "cross_build_2d_frame_matches_checked_in_sha256_on_vulkan_and_gl",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "vulkan",
                "PATINA_EXPECT_GPU_BACKEND": "gl",
                "ENGINE_GPU_TESTS": "1",
            },
            expect_exit=101,
            require_substrings=["PATINA_EXPECT_GPU_BACKEND required Gl adapter, got Vulkan"],
        )

        sim_out = run_step(
            "live_probe_simulated_unpinned_skip_banner",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--test",
                "gpu_2d_cross_build_pin",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "vulkan",
                "PATINA_EXPECT_GPU_BACKEND": "vulkan",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "ENGINE_GPU_TESTS": "1",
            },
            unset_keys=["PATINA_REQUIRE_PINNED_SHA256"],
            require_regex_counts={
                r"\[gpu_2d_cross_build_pin\] SKIP exact SHA-256 digest check on unpinned adapter/driver: [^\n]+ digest_matches_pinned=true \(frame=canonical_d1 [^\n]+ exact SHA-256 pins not enforced on unpinned adapter": 1,
                rf"\[gpu_2d_cross_build_pin\] SKIP exact SHA-256 digest check on unpinned adapter/driver: [^\n]+ filt_output_sha256={PINNED_FILT_SHA256} digest_matches_pinned=true \(frame=frac_d2 [^\n]+ exact SHA-256 pins not enforced on unpinned adapter": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "live_probe_simulated_unpinned_skip_banner", sim_out
        )
        for line in sim_out.splitlines():
            if "[gpu_2d_cross_build_pin] SKIP " in line:
                ensure(
                    "  " not in line and "pins verified" not in line,
                    f"Simulated unpinned SKIP banner violated single-space or Nit 9 wording: {line!r}",
                )

        run_step(
            "negative_probe_fail_closed_simulated_unpinned_with_require",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--test",
                "gpu_2d_cross_build_pin",
                "cross_build_2d_frame_matches_checked_in_sha256_on_vulkan_and_gl",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "vulkan",
                "PATINA_EXPECT_GPU_BACKEND": "vulkan",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "1",
                "ENGINE_GPU_TESTS": "1",
            },
            expect_exit=101,
            require_substrings=[
                "PATINA_REQUIRE_PINNED_SHA256=1 required pinned Mesa llvmpipe (LLVM 22.1.2), got unpinned adapter"
            ],
        )

        # 5. Live `WGPU_BACKEND` Fallback Runs (`PATINA_EXPECT_GPU_BACKEND` unset) Across BOTH Backends
        vk_fallback_env = {
            "WGPU_BACKEND": "vulkan",
            "PATINA_REQUIRE_PINNED_SHA256": "1",
            "ENGINE_GPU_TESTS": "1",
        }
        gl_fallback_env = {
            "WGPU_BACKEND": "gl",
            "PATINA_REQUIRE_PINNED_SHA256": "1",
            "ENGINE_GPU_TESTS": "1",
            "EGL_PLATFORM": "surfaceless",
            "LIBGL_ALWAYS_SOFTWARE": "1",
        }
        fb_vk = run_step(
            "fallback_wgpu_backend_vulkan_gpu_2d_pin",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--test",
                "gpu_2d_cross_build_pin",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env=vk_fallback_env,
            unset_keys=["PATINA_EXPECT_GPU_BACKEND"],
            require_regexes=[r"\[gpu_backend\] backend=Vulkan "],
            require_regex_counts={
                r"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Vulkan mesh3d=false ": 1,
                rf"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Vulkan mesh3d=false [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "fallback_wgpu_backend_vulkan_gpu_2d_pin", fb_vk
        )

        fb_gl = run_step(
            "fallback_wgpu_backend_gl_gpu_2d_pin",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--test",
                "gpu_2d_cross_build_pin",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env=gl_fallback_env,
            unset_keys=["PATINA_EXPECT_GPU_BACKEND"],
            require_regexes=[r"\[gpu_backend\] backend=Gl "],
            require_regex_counts={
                r"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Gl mesh3d=false ": 1,
                rf"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Gl mesh3d=false [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored("fallback_wgpu_backend_gl_gpu_2d_pin", fb_gl)

        # 6. Exact `.github/workflows/ci.yml` `gpu-tests` Steps + Full 12-Binary `--features mesh3d`
        #    Across BOTH Backends, Enforcing `PATINA_REQUIRE_PINNED_SHA256=1` AND Per-Distinct-Binary
        #    `[gpu_backend]` Verification Across All 12/12 `gpu_*.rs` Binaries (#2047 Nit 11 & Nit 15)!
        ci_vk_env = {
            "RUSTFLAGS": "-Dwarnings",
            "ENGINE_GPU_TESTS": "1",
            "WGPU_BACKEND": "vulkan",
            "PATINA_EXPECT_GPU_BACKEND": "vulkan",
            "PATINA_REQUIRE_PINNED_SHA256": "1",
        }
        ci_gl_env = {
            "RUSTFLAGS": "-Dwarnings",
            "ENGINE_GPU_TESTS": "1",
            "WGPU_BACKEND": "gl",
            "PATINA_EXPECT_GPU_BACKEND": "gl",
            "PATINA_REQUIRE_PINNED_SHA256": "1",
            "EGL_PLATFORM": "surfaceless",
            "LIBGL_ALWAYS_SOFTWARE": "1",
        }

        # 6a. Vulkan (10/10 default + 3/3 mesh3d `--show-output` + 12/12 all-mesh3d `--nocapture`)
        ci_def_vk = run_step(
            "ci_step_default_4crates_show_output_vulkan",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "-p",
                "engine_ui",
                "-p",
                "engine_text",
                "-p",
                "engine_tilemap",
                "--",
                "--test-threads=1",
                "--show-output",
            ],
            base_env,
            extra_env=ci_vk_env,
            compact_show_output_chatter=True,
            require_regex_counts={
                r"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Vulkan mesh3d=false ": 1,
                rf"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Vulkan mesh3d=false [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "ci_step_default_4crates_show_output_vulkan",
            ci_def_vk,
            allow_single_look_post_benchmark=True,
        )
        verify_distinct_gpu_binaries_have_backend_banner(
            "ci_step_default_4crates_show_output_vulkan",
            ci_def_vk,
            "Vulkan",
            DEFAULT_10_GPU_BINARIES,
        )

        pre_strip_ts = time.time()
        for strip_p in (
            M2_PROOF_STRIP_PNG,
            M3_PROOF_STRIP_PNG,
            M4_PROOF_STRIP_PNG,
            M5_PROOF_STRIP_PNG,
            M6_PROOF_STRIP_PNG,
        ):
            strip_p.unlink(missing_ok=True)

        ci_m3d_vk = run_step(
            "ci_step_mesh3d_show_output_vulkan",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_2d_cross_build_pin",
                "--test",
                "gpu_3d_m2",
                "--test",
                "gpu_3d_m3",
                "--test",
                "gpu_3d_m4",
                "--test",
                "gpu_3d_m5",
                "--test",
                "gpu_3d_m6",
                "--",
                "--test-threads=1",
                "--show-output",
            ],
            base_env,
            extra_env={
                **ci_vk_env,
                "M2_PROOF_PNG": str(M2_PROOF_STRIP_PNG),
                "M3_PROOF_PNG": str(M3_PROOF_STRIP_PNG),
                "M4_PROOF_PNG": str(M4_PROOF_STRIP_PNG),
                "M5_PROOF_PNG": str(M5_PROOF_STRIP_PNG),
                "M6_PROOF_PNG": str(M6_PROOF_STRIP_PNG),
            },
            compact_show_output_chatter=True,
            require_substrings=[
                "test gpu_m4_downlevel_webgl2_2048_limit_clamps_without_validation_errors ... ok",
                "test gpu_m4_high_limit_4096_atlas_cascade1_variant_and_fallback_rebind_pins ... ok",
                "test gpu_m5_point_and_spot_light_height_ppm_and_g_light_band_parity ... ok",
                "test gpu_m5_frustum_culling_40_to_32_deterministic_cap_webgl2_limits_and_hostile_grid ... ok",
                "test gpu_m5_mikktspace_normal_map_directionality_scale_zero_and_mirrored_cw_parity ... ok",
                "test gpu_m5_emissive_post_bloom_halo_and_zero_2d_post_lights_or_post_fog_bleed ... ok",
                "test gpu_m5_strict_golden_visual_proof_strip_and_2d_post_stack_round_trip ... ok",
                "test gpu_m6_sky_dome_diurnal_dawn_noon_dusk_night_cloud_cover_early_z_and_blend_order ... ok",
                "test gpu_m6_exponential_height_fog_integral_cpu_parity_weather_coupling_hostile_and_zero_2d_post_fog ... ok",
                "test gpu_m6_downlevel_webgl2_2048_device_sky_and_height_fog_smoke ... ok",
                "test gpu_m6_strict_golden_five_panel_dawn_noon_dusk_night_fog_strip_and_2d_post_fog_round_trip ... ok",
                "[gpu_3d_m4] wrote M4 3-panel cascaded shadow proof strip",
                "(backend=vulkan,",
                "[gpu_3d_m5] wrote 3-panel M5 proof strip",
                "[gpu_3d_m6] sky_dome_1080p_early_z_cost backend=Vulkan ",
                "[gpu_3d_m6] wrote 5-panel M6 sky & height-fog proof strip",
            ],
            require_regex_counts={
                r"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Vulkan mesh3d=true ": 1,
                rf"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Vulkan mesh3d=true [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
                r"\[gpu_3d_m2\] STRICT SHA-256 verified on pinned driver: backend=Vulkan ": 1,
                r"\[gpu_3d_m3\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Vulkan ": 1,
                rf"\[gpu_3d_m3\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Vulkan [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
                r"\[gpu_3d_m4\] STRICT 3D shadow golden SHA-256 verified on pinned driver: backend=Vulkan ": 1,
                r"\[gpu_3d_m4\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Vulkan ": 1,
                rf"\[gpu_3d_m4\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Vulkan [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
                r"\[gpu_3d_m5\] STRICT 3D M5 golden SHA-256 verified on pinned driver: backend=Vulkan ": 1,
                r"\[gpu_3d_m5\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Vulkan ": 1,
                rf"\[gpu_3d_m5\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Vulkan [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
                r"\[gpu_3d_m6\] STRICT 3D M6 golden SHA-256 verified on pinned driver: backend=Vulkan ": 1,
                r"\[gpu_3d_m6\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Vulkan ": 1,
                rf"\[gpu_3d_m6\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Vulkan [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored("ci_step_mesh3d_show_output_vulkan", ci_m3d_vk)
        verify_distinct_gpu_binaries_have_backend_banner(
            "ci_step_mesh3d_show_output_vulkan",
            ci_m3d_vk,
            "Vulkan",
            MESH3D_6_GPU_BINARIES,
        )
        verify_gpu_binary_passed_count("ci_step_mesh3d_show_output_vulkan", ci_m3d_vk, "gpu_3d_m4", 6)
        verify_gpu_binary_passed_count("ci_step_mesh3d_show_output_vulkan", ci_m3d_vk, "gpu_3d_m5", 5)
        verify_gpu_binary_passed_count("ci_step_mesh3d_show_output_vulkan", ci_m3d_vk, "gpu_3d_m6", 4)

        # Nit 9 (#2129) + #2175 Nit: Live-test the FULL `gpu_3d_m4` (6/6) and FULL `gpu_3d_m5` (5/5)
        # suites under `PATINA_SIMULATE_UNPINNED_FOR_TEST=1 PATINA_REQUIRE_PINNED_SHA256=0` (verifying
        # every non-golden test & single-space `SKIP` banner) plus fail-closed `101` with `REQUIRE=1`!
        sim_m4_out = run_step(
            "live_probe_simulated_unpinned_m4_full_suite_vulkan",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m4",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "vulkan",
                "PATINA_EXPECT_GPU_BACKEND": "vulkan",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "0",
                "ENGINE_GPU_TESTS": "1",
            },
            compact_show_output_chatter=True,
            require_regex_counts={
                r"\[gpu_3d_m4\] SKIP exact SHA-256 digest check on unpinned adapter/driver: [^\n]+ shadow_3d_output_sha256=[0-9a-f]{64} digest_matches_pinned=true \([^\n]+ exact SHA-256 pins not enforced on unpinned adapter": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "live_probe_simulated_unpinned_m4_full_suite_vulkan", sim_m4_out
        )
        verify_gpu_binary_passed_count(
            "live_probe_simulated_unpinned_m4_full_suite_vulkan", sim_m4_out, "gpu_3d_m4", 6
        )
        for line in sim_m4_out.splitlines():
            if "[gpu_3d_m4] SKIP " in line:
                ensure(
                    "  " not in line and "pins verified" not in line,
                    f"Simulated unpinned M4 shadow SKIP banner violated single-space formatting: {line!r}",
                )

        run_step(
            "negative_probe_fail_closed_simulated_unpinned_m4_shadow_with_require",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m4",
                "gpu_m4_deterministic_shadow_golden",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "vulkan",
                "PATINA_EXPECT_GPU_BACKEND": "vulkan",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "1",
                "ENGINE_GPU_TESTS": "1",
            },
            expect_exit=101,
            require_substrings=[
                "PATINA_REQUIRE_PINNED_SHA256=1 required pinned Mesa llvmpipe (LLVM 22.1.2), got unpinned adapter"
            ],
        )

        sim_m5_vk_out = run_step(
            "live_probe_simulated_unpinned_m5_full_suite_vulkan",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m5",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "vulkan",
                "PATINA_EXPECT_GPU_BACKEND": "vulkan",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "0",
                "ENGINE_GPU_TESTS": "1",
            },
            compact_show_output_chatter=True,
            require_regex_counts={
                r"\[gpu_3d_m5\] SKIP exact SHA-256 digest check on unpinned adapter/driver: backend=Vulkan [^\n]+ m5_3d_output_sha256=[0-9a-f]{64} digest_matches_pinned=true \([^\n]+ exact SHA-256 pins not enforced on unpinned adapter": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "live_probe_simulated_unpinned_m5_full_suite_vulkan", sim_m5_vk_out
        )
        verify_gpu_binary_passed_count(
            "live_probe_simulated_unpinned_m5_full_suite_vulkan", sim_m5_vk_out, "gpu_3d_m5", 5
        )
        for line in sim_m5_vk_out.splitlines():
            if "[gpu_3d_m5] SKIP " in line:
                ensure(
                    "  " not in line and "pins verified" not in line,
                    f"Simulated unpinned Vulkan M5 SKIP banner violated single-space formatting: {line!r}",
                )

        run_step(
            "negative_probe_fail_closed_simulated_unpinned_m5_golden_with_require_vulkan",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m5",
                "gpu_m5_strict_golden",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "vulkan",
                "PATINA_EXPECT_GPU_BACKEND": "vulkan",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "1",
                "ENGINE_GPU_TESTS": "1",
            },
            expect_exit=101,
            require_substrings=[
                "PATINA_REQUIRE_PINNED_SHA256=1 required pinned Mesa llvmpipe (LLVM 22.1.2), got unpinned adapter"
            ],
        )

        sim_m6_vk_out = run_step(
            "live_probe_simulated_unpinned_m6_full_suite_vulkan",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m6",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "vulkan",
                "PATINA_EXPECT_GPU_BACKEND": "vulkan",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "0",
                "ENGINE_GPU_TESTS": "1",
            },
            compact_show_output_chatter=True,
            require_regex_counts={
                r"\[gpu_3d_m6\] SKIP exact SHA-256 digest check on unpinned adapter/driver: backend=Vulkan [^\n]+ m6_3d_output_sha256=[0-9a-f]{64} digest_matches_pinned=true \([^\n]+ exact SHA-256 pins not enforced on unpinned adapter": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "live_probe_simulated_unpinned_m6_full_suite_vulkan", sim_m6_vk_out
        )
        verify_gpu_binary_passed_count(
            "live_probe_simulated_unpinned_m6_full_suite_vulkan", sim_m6_vk_out, "gpu_3d_m6", 4
        )
        for line in sim_m6_vk_out.splitlines():
            if "[gpu_3d_m6] SKIP " in line:
                ensure(
                    "  " not in line and "pins verified" not in line,
                    f"Simulated unpinned Vulkan M6 SKIP banner violated single-space formatting: {line!r}",
                )

        run_step(
            "negative_probe_fail_closed_simulated_unpinned_m6_golden_with_require_vulkan",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m6",
                "gpu_m6_strict_golden",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "vulkan",
                "PATINA_EXPECT_GPU_BACKEND": "vulkan",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "1",
                "ENGINE_GPU_TESTS": "1",
            },
            expect_exit=101,
            require_substrings=[
                "PATINA_REQUIRE_PINNED_SHA256=1 required pinned Mesa llvmpipe (LLVM 22.1.2), got unpinned adapter"
            ],
        )

        for strip_label, strip_p in (
            ("M2", M2_PROOF_STRIP_PNG),
            ("M3", M3_PROOF_STRIP_PNG),
            ("M4", M4_PROOF_STRIP_PNG),
            ("M5", M5_PROOF_STRIP_PNG),
            ("M6", M6_PROOF_STRIP_PNG),
        ):
            ensure(
                strip_p.is_file()
                and strip_p.stat().st_size > 50_000
                and strip_p.stat().st_mtime >= pre_strip_ts - 1.0,
                f"Missing or stale {strip_label} proof strip PNG at {strip_p} (pre_strip_ts={pre_strip_ts})",
            )
        m2_sha = sha256_file(M2_PROOF_STRIP_PNG)
        m3_sha = sha256_file(M3_PROOF_STRIP_PNG)
        m4_sha = sha256_file(M4_PROOF_STRIP_PNG)
        m5_sha = sha256_file(M5_PROOF_STRIP_PNG)
        m6_sha = sha256_file(M6_PROOF_STRIP_PNG)
        mw, mh, mbuckets = decode_png_distinct_rgb5(M3_PROOF_STRIP_PNG)
        m4w, m4h, m4buckets = decode_png_distinct_rgb5(M4_PROOF_STRIP_PNG)
        m5w, m5h, m5buckets = decode_png_distinct_rgb5(M5_PROOF_STRIP_PNG)
        m6w, m6h, m6buckets = decode_png_distinct_rgb5(M6_PROOF_STRIP_PNG)
        emit(
            f"M2_PROOF_STRIP={M2_PROOF_STRIP_PNG} BACKEND=vulkan BYTES={M2_PROOF_STRIP_PNG.stat().st_size} SHA256={m2_sha}"
        )
        emit(
            f"M3_PROOF_STRIP={M3_PROOF_STRIP_PNG} BACKEND=vulkan BYTES={M3_PROOF_STRIP_PNG.stat().st_size} DIM={mw}x{mh} RGB5_BUCKETS={mbuckets} SHA256={m3_sha}"
        )
        emit(
            f"M4_PROOF_STRIP={M4_PROOF_STRIP_PNG} BACKEND=vulkan BYTES={M4_PROOF_STRIP_PNG.stat().st_size} DIM={m4w}x{m4h} RGB5_BUCKETS={m4buckets} SHA256={m4_sha}"
        )
        emit(
            f"M5_PROOF_STRIP={M5_PROOF_STRIP_PNG} BACKEND=vulkan BYTES={M5_PROOF_STRIP_PNG.stat().st_size} DIM={m5w}x{m5h} RGB5_BUCKETS={m5buckets} SHA256={m5_sha}"
        )
        emit(
            f"M6_PROOF_STRIP={M6_PROOF_STRIP_PNG} BACKEND=vulkan BYTES={M6_PROOF_STRIP_PNG.stat().st_size} DIM={m6w}x{m6h} RGB5_BUCKETS={m6buckets} SHA256={m6_sha}"
        )
        ensure(
            (mw, mh) == (1928, 360) and mbuckets >= 30,
            f"Invalid M3 strip {mw}x{mh} buckets={mbuckets}",
        )
        ensure(
            (m4w, m4h) == (1928, 360) and m4buckets >= 30,
            f"Invalid M4 strip {m4w}x{m4h} buckets={m4buckets}",
        )
        ensure(
            (m5w, m5h) == (1928, 360) and m5buckets >= 30,
            f"Invalid M5 strip {m5w}x{m5h} buckets={m5buckets}",
        )
        ensure(
            (m6w, m6h) == (3216, 360) and m6buckets >= 30,
            f"Invalid M6 strip {m6w}x{m6h} buckets={m6buckets}",
        )

        all_15_test_flags: list[str] = []
        for gpu_bin in ALL_15_GPU_BINARIES:
            all_15_test_flags.extend(["--test", gpu_bin])

        all_vk = run_step(
            "gpu_engine_render_all_15_tests_mesh3d_vulkan",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                *all_15_test_flags,
                "--",
                "--test-threads=1",
                "--nocapture",
            ],
            base_env,
            extra_env=ci_vk_env,
            compact_show_output_chatter=True,
        )
        verify_test_results_zero_unexpected_ignored(
            "gpu_engine_render_all_15_tests_mesh3d_vulkan",
            all_vk,
            allow_single_look_post_benchmark=True,
        )
        verify_distinct_gpu_binaries_have_backend_banner(
            "gpu_engine_render_all_15_tests_mesh3d_vulkan",
            all_vk,
            "Vulkan",
            ALL_15_GPU_BINARIES,
        )

        # 6b. GL (10/10 default + 4/4 mesh3d `--show-output` + 13/13 all-mesh3d `--nocapture`)
        ci_def_gl = run_step(
            "ci_step_default_4crates_show_output_gl",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "-p",
                "engine_ui",
                "-p",
                "engine_text",
                "-p",
                "engine_tilemap",
                "--",
                "--test-threads=1",
                "--show-output",
            ],
            base_env,
            extra_env=ci_gl_env,
            compact_show_output_chatter=True,
            require_regex_counts={
                r"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Gl mesh3d=false ": 1,
                rf"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Gl mesh3d=false [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "ci_step_default_4crates_show_output_gl",
            ci_def_gl,
            allow_single_look_post_benchmark=True,
        )
        verify_distinct_gpu_binaries_have_backend_banner(
            "ci_step_default_4crates_show_output_gl",
            ci_def_gl,
            "Gl",
            DEFAULT_10_GPU_BINARIES,
        )

        ci_m3d_gl = run_step(
            "ci_step_mesh3d_show_output_gl",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_2d_cross_build_pin",
                "--test",
                "gpu_3d_m2",
                "--test",
                "gpu_3d_m3",
                "--test",
                "gpu_3d_m4",
                "--test",
                "gpu_3d_m5",
                "--test",
                "gpu_3d_m6",
                "--",
                "--test-threads=1",
                "--show-output",
            ],
            base_env,
            extra_env=ci_gl_env,
            compact_show_output_chatter=True,
            require_substrings=[
                "test gpu_m4_downlevel_webgl2_2048_limit_clamps_without_validation_errors ... ok",
                "test gpu_m4_high_limit_4096_atlas_cascade1_variant_and_fallback_rebind_pins ... ok",
                "test gpu_m5_point_and_spot_light_height_ppm_and_g_light_band_parity ... ok",
                "test gpu_m5_frustum_culling_40_to_32_deterministic_cap_webgl2_limits_and_hostile_grid ... ok",
                "test gpu_m5_mikktspace_normal_map_directionality_scale_zero_and_mirrored_cw_parity ... ok",
                "test gpu_m5_emissive_post_bloom_halo_and_zero_2d_post_lights_or_post_fog_bleed ... ok",
                "test gpu_m5_strict_golden_visual_proof_strip_and_2d_post_stack_round_trip ... ok",
                "test gpu_m6_sky_dome_diurnal_dawn_noon_dusk_night_cloud_cover_early_z_and_blend_order ... ok",
                "test gpu_m6_exponential_height_fog_integral_cpu_parity_weather_coupling_hostile_and_zero_2d_post_fog ... ok",
                "test gpu_m6_downlevel_webgl2_2048_device_sky_and_height_fog_smoke ... ok",
                "test gpu_m6_strict_golden_five_panel_dawn_noon_dusk_night_fog_strip_and_2d_post_fog_round_trip ... ok",
                "[gpu_3d_m6] sky_dome_1080p_early_z_cost backend=Gl ",
            ],
            require_regex_counts={
                r"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Gl mesh3d=true ": 1,
                rf"\[gpu_2d_cross_build_pin\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Gl mesh3d=true [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
                r"\[gpu_3d_m2\] STRICT SHA-256 verified on pinned driver: backend=Gl ": 1,
                r"\[gpu_3d_m3\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Gl ": 1,
                rf"\[gpu_3d_m3\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Gl [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
                r"\[gpu_3d_m4\] STRICT 3D shadow golden SHA-256 verified on pinned driver: backend=Gl ": 1,
                r"\[gpu_3d_m4\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Gl ": 1,
                rf"\[gpu_3d_m4\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Gl [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
                r"\[gpu_3d_m5\] STRICT 3D M5 golden SHA-256 verified on pinned driver: backend=Gl ": 1,
                r"\[gpu_3d_m5\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Gl ": 1,
                rf"\[gpu_3d_m5\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Gl [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
                r"\[gpu_3d_m6\] STRICT 3D M6 golden SHA-256 verified on pinned driver: backend=Gl ": 1,
                r"\[gpu_3d_m6\] STRICT SHA-256 verified on pinned driver: frame=canonical_d1 backend=Gl ": 1,
                rf"\[gpu_3d_m6\] STRICT SHA-256 verified on pinned driver: frame=frac_d2 backend=Gl [^\n]+ filt_output_sha256={PINNED_FILT_SHA256}": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored("ci_step_mesh3d_show_output_gl", ci_m3d_gl)
        verify_distinct_gpu_binaries_have_backend_banner(
            "ci_step_mesh3d_show_output_gl",
            ci_m3d_gl,
            "Gl",
            MESH3D_6_GPU_BINARIES,
        )
        verify_gpu_binary_passed_count("ci_step_mesh3d_show_output_gl", ci_m3d_gl, "gpu_3d_m4", 6)
        verify_gpu_binary_passed_count("ci_step_mesh3d_show_output_gl", ci_m3d_gl, "gpu_3d_m5", 5)
        verify_gpu_binary_passed_count("ci_step_mesh3d_show_output_gl", ci_m3d_gl, "gpu_3d_m6", 4)

        sim_m4_gl_out = run_step(
            "live_probe_simulated_unpinned_m4_full_suite_gl",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m4",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "gl",
                "PATINA_EXPECT_GPU_BACKEND": "gl",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "0",
                "ENGINE_GPU_TESTS": "1",
                "EGL_PLATFORM": "surfaceless",
                "LIBGL_ALWAYS_SOFTWARE": "1",
            },
            compact_show_output_chatter=True,
            require_regex_counts={
                r"\[gpu_3d_m4\] SKIP exact SHA-256 digest check on unpinned adapter/driver: backend=Gl [^\n]+ shadow_3d_output_sha256=[0-9a-f]{64} digest_matches_pinned=true \([^\n]+ exact SHA-256 pins not enforced on unpinned adapter": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "live_probe_simulated_unpinned_m4_full_suite_gl", sim_m4_gl_out
        )
        verify_gpu_binary_passed_count(
            "live_probe_simulated_unpinned_m4_full_suite_gl", sim_m4_gl_out, "gpu_3d_m4", 6
        )
        for line in sim_m4_gl_out.splitlines():
            if "[gpu_3d_m4] SKIP " in line:
                ensure(
                    "  " not in line and "pins verified" not in line,
                    f"Simulated unpinned GL M4 shadow SKIP banner violated single-space formatting: {line!r}",
                )

        run_step(
            "negative_probe_fail_closed_simulated_unpinned_m4_shadow_with_require_gl",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m4",
                "gpu_m4_deterministic_shadow_golden",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "gl",
                "PATINA_EXPECT_GPU_BACKEND": "gl",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "1",
                "ENGINE_GPU_TESTS": "1",
                "EGL_PLATFORM": "surfaceless",
                "LIBGL_ALWAYS_SOFTWARE": "1",
            },
            expect_exit=101,
            require_substrings=[
                "PATINA_REQUIRE_PINNED_SHA256=1 required pinned Mesa llvmpipe (LLVM 22.1.2), got unpinned adapter"
            ],
        )

        sim_m5_gl_out = run_step(
            "live_probe_simulated_unpinned_m5_full_suite_gl",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m5",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "gl",
                "PATINA_EXPECT_GPU_BACKEND": "gl",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "0",
                "ENGINE_GPU_TESTS": "1",
                "EGL_PLATFORM": "surfaceless",
                "LIBGL_ALWAYS_SOFTWARE": "1",
            },
            compact_show_output_chatter=True,
            require_regex_counts={
                r"\[gpu_3d_m5\] SKIP exact SHA-256 digest check on unpinned adapter/driver: backend=Gl [^\n]+ m5_3d_output_sha256=[0-9a-f]{64} digest_matches_pinned=true \([^\n]+ exact SHA-256 pins not enforced on unpinned adapter": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "live_probe_simulated_unpinned_m5_full_suite_gl", sim_m5_gl_out
        )
        verify_gpu_binary_passed_count(
            "live_probe_simulated_unpinned_m5_full_suite_gl", sim_m5_gl_out, "gpu_3d_m5", 5
        )
        for line in sim_m5_gl_out.splitlines():
            if "[gpu_3d_m5] SKIP " in line:
                ensure(
                    "  " not in line and "pins verified" not in line,
                    f"Simulated unpinned GL M5 SKIP banner violated single-space formatting: {line!r}",
                )

        run_step(
            "negative_probe_fail_closed_simulated_unpinned_m5_golden_with_require_gl",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m5",
                "gpu_m5_strict_golden",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "gl",
                "PATINA_EXPECT_GPU_BACKEND": "gl",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "1",
                "ENGINE_GPU_TESTS": "1",
                "EGL_PLATFORM": "surfaceless",
                "LIBGL_ALWAYS_SOFTWARE": "1",
            },
            expect_exit=101,
            require_substrings=[
                "PATINA_REQUIRE_PINNED_SHA256=1 required pinned Mesa llvmpipe (LLVM 22.1.2), got unpinned adapter"
            ],
        )

        sim_m6_gl_out = run_step(
            "live_probe_simulated_unpinned_m6_full_suite_gl",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m6",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "gl",
                "PATINA_EXPECT_GPU_BACKEND": "gl",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "0",
                "ENGINE_GPU_TESTS": "1",
                "EGL_PLATFORM": "surfaceless",
                "LIBGL_ALWAYS_SOFTWARE": "1",
            },
            compact_show_output_chatter=True,
            require_regex_counts={
                r"\[gpu_3d_m6\] SKIP exact SHA-256 digest check on unpinned adapter/driver: backend=Gl [^\n]+ m6_3d_output_sha256=[0-9a-f]{64} digest_matches_pinned=true \([^\n]+ exact SHA-256 pins not enforced on unpinned adapter": 1,
            },
        )
        verify_test_results_zero_unexpected_ignored(
            "live_probe_simulated_unpinned_m6_full_suite_gl", sim_m6_gl_out
        )
        verify_gpu_binary_passed_count(
            "live_probe_simulated_unpinned_m6_full_suite_gl", sim_m6_gl_out, "gpu_3d_m6", 4
        )
        for line in sim_m6_gl_out.splitlines():
            if "[gpu_3d_m6] SKIP " in line:
                ensure(
                    "  " not in line and "pins verified" not in line,
                    f"Simulated unpinned GL M6 SKIP banner violated single-space formatting: {line!r}",
                )

        run_step(
            "negative_probe_fail_closed_simulated_unpinned_m6_golden_with_require_gl",
            [
                "cargo",
                "test",
                "-q",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                "--test",
                "gpu_3d_m6",
                "gpu_m6_strict_golden",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            base_env,
            extra_env={
                "WGPU_BACKEND": "gl",
                "PATINA_EXPECT_GPU_BACKEND": "gl",
                "PATINA_SIMULATE_UNPINNED_FOR_TEST": "1",
                "PATINA_REQUIRE_PINNED_SHA256": "1",
                "ENGINE_GPU_TESTS": "1",
                "EGL_PLATFORM": "surfaceless",
                "LIBGL_ALWAYS_SOFTWARE": "1",
            },
            expect_exit=101,
            require_substrings=[
                "PATINA_REQUIRE_PINNED_SHA256=1 required pinned Mesa llvmpipe (LLVM 22.1.2), got unpinned adapter"
            ],
        )

        all_gl = run_step(
            "gpu_engine_render_all_15_tests_mesh3d_gl",
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "engine_render",
                "--features",
                "mesh3d",
                *all_15_test_flags,
                "--",
                "--test-threads=1",
                "--nocapture",
            ],
            base_env,
            extra_env=ci_gl_env,
            compact_show_output_chatter=True,
        )
        verify_test_results_zero_unexpected_ignored(
            "gpu_engine_render_all_15_tests_mesh3d_gl",
            all_gl,
            allow_single_look_post_benchmark=True,
        )
        verify_distinct_gpu_binaries_have_backend_banner(
            "gpu_engine_render_all_15_tests_mesh3d_gl",
            all_gl,
            "Gl",
            ALL_15_GPU_BINARIES,
        )

        # 7. Default 2D `sprites.wasm` Section-Level Identity Gate vs Raw `main` (`+0 B` & 100%
        #    byte-identical `SHA-256` across EVERY non-`name` Wasm section against untouched `main`!)
        #    PLUS Explicitly Logged `engine_assets/src/lib.rs` Overlay Full-File `SHA-256` Gate
        #    (`#2047` Should-Fix 5)!
        wasm_base_wt = PATINA_TMPDIR / "m3-wasm2d-asset-baseline-wt"
        try:
            base_main_sha = run_step(
                "base_engine_rev_parse_head",
                ["git", "rev-parse", "HEAD"],
                base_env,
                cwd=BASE_ENGINE_REPO,
            ).strip()
            base_main_status = run_step(
                "base_engine_git_status_short",
                ["git", "status", "--short"],
                base_env,
                cwd=BASE_ENGINE_REPO,
            ).strip()
            ensure(
                base_main_status == "",
                f"Expected clean base engine main worktree, got:\n{base_main_status}",
            )
            run_step(
                "verify_base_main_is_ancestor_of_head",
                ["git", "merge-base", "--is-ancestor", base_main_sha, "HEAD"],
                base_env,
                cwd=ROOT,
            )

            run_step(
                "build_raw_main_2d_sprites_wasm",
                [
                    "cargo",
                    "build",
                    "-q",
                    "--locked",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--profile",
                    "wasm-release",
                    "-p",
                    "engine",
                    "--example",
                    "sprites",
                ],
                base_env,
                cwd=BASE_ENGINE_REPO,
                extra_env={"CARGO_TARGET_DIR": str(BASE_WASM_TARGET_DIR)},
            )
            base_wasm = (
                BASE_WASM_TARGET_DIR / "wasm32-unknown-unknown/wasm-release/examples/sprites.wasm"
            )
            raw_main_wasm_data = base_wasm.read_bytes()
            raw_main_bytes = len(raw_main_wasm_data)
            raw_main_sha256 = hashlib.sha256(raw_main_wasm_data).hexdigest()
            raw_main_sections = parse_wasm_sections(raw_main_wasm_data)

            run_step(
                "build_head_default_2d_sprites_wasm",
                [
                    "cargo",
                    "build",
                    "-q",
                    "--locked",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--profile",
                    "wasm-release",
                    "-p",
                    "engine",
                    "--example",
                    "sprites",
                ],
                base_env,
                cwd=ROOT,
                extra_env={"CARGO_TARGET_DIR": str(TARGET_DIR)},
            )
            head_wasm = (
                TARGET_DIR / "wasm32-unknown-unknown/wasm-release/examples/sprites.wasm"
            )
            head_wasm_data = head_wasm.read_bytes()
            head_bytes = len(head_wasm_data)
            head_sha256 = hashlib.sha256(head_wasm_data).hexdigest()
            head_sections = parse_wasm_sections(head_wasm_data)

            # Section-level comparison against UNTOUCHED RAW `main` (zero overlay!):
            ensure(
                len(raw_main_sections) == len(head_sections),
                f"Wasm section count changed vs raw main: raw={len(raw_main_sections)} head={len(head_sections)}",
            )
            non_name_mismatches: list[str] = []
            for idx, ((r_lbl, r_len, r_sha), (h_lbl, h_len, h_sha)) in enumerate(
                zip(raw_main_sections, head_sections)
            ):
                ensure(
                    r_lbl == h_lbl,
                    f"Wasm section[{idx}] label changed vs raw main: {r_lbl!r} != {h_lbl!r}",
                )
                matched = r_len == h_len and r_sha == h_sha
                emit(
                    f"WASM_2D_RAW_MAIN_SECTION[{idx}] section={r_lbl} raw_bytes={r_len} head_bytes={h_len} identical={matched} raw_sha256={r_sha[:16]}.. head_sha256={h_sha[:16]}.."
                )
                if r_lbl != "custom:name" and not matched:
                    non_name_mismatches.append(
                        f"{r_lbl}(raw={r_len}/{r_sha}, head={h_len}/{h_sha})"
                    )
            ensure(
                not non_name_mismatches,
                f"Non-`name` Wasm sections drifted vs untouched raw main {base_main_sha}: {non_name_mismatches}",
            )

            wasm_delta_vs_raw_main = head_bytes - raw_main_bytes
            identical_section_count = sum(
                1
                for (_, r_len, r_sha), (_, h_len, h_sha) in zip(raw_main_sections, head_sections)
                if r_len == h_len and r_sha == h_sha
            )
            all_sections_identical = identical_section_count == len(raw_main_sections)
            emit(
                f"WASM_2D_RAW_MAIN_SHA={base_main_sha} WASM_2D_RAW_MAIN_BYTES={raw_main_bytes} WASM_2D_RAW_MAIN_SHA256={raw_main_sha256}"
            )
            emit(
                f"WASM_2D_HEAD_SHA={head_sha} WASM_2D_HEAD_BYTES={head_bytes} WASM_2D_HEAD_SHA256={head_sha256}"
            )
            emit(
                f"WASM_2D_DELTA_VS_RAW_MAIN={wasm_delta_vs_raw_main:+d} WASM_2D_SECTIONS_IDENTICAL={identical_section_count}/{len(raw_main_sections)} WASM_2D_FULL_FILE_IDENTICAL_TO_RAW_MAIN={int(raw_main_sha256 == head_sha256)}"
            )
            ensure(
                wasm_delta_vs_raw_main == 0,
                f"Expected +0 B default 2D sprites.wasm delta vs untouched raw main {base_main_sha}, got {wasm_delta_vs_raw_main:+d}",
            )
            ensure(
                all_sections_identical and raw_main_sha256 == head_sha256,
                f"Expected 100% section ({len(head_sections)}/{len(raw_main_sections)}) & full-file SHA-256 identity vs untouched raw main {base_main_sha}, got raw={raw_main_sha256} != head={head_sha256}",
            )
            emit("STEP_EXIT[wasm_2d_section_and_full_sha256_identity]=0")
        finally:
            if wasm_base_wt.exists():
                run_step(
                    "wasm_2d_asset_baseline_worktree_remove",
                    ["git", "worktree", "remove", "--force", str(wasm_base_wt)],
                    base_env,
                    cwd=ROOT,
                )
                shutil.rmtree(wasm_base_wt, ignore_errors=True)
            shutil.rmtree(BASE_WASM_TARGET_DIR, ignore_errors=True)

        # 8. Build `first_light_3d.wasm` & Run Headless Chromium WebGL2 Runtime Smoke Test (#2047 Nit 12)
        run_step(
            "build_first_light_3d_wasm",
            [
                "cargo",
                "build",
                "-q",
                "--locked",
                "--target",
                "wasm32-unknown-unknown",
                "--profile",
                "wasm-release",
                "-p",
                "engine",
                "--features",
                "mesh3d",
                "--example",
                "first_light_3d",
            ],
            base_env,
        )
        fl_wasm = (
            TARGET_DIR / "wasm32-unknown-unknown/wasm-release/examples/first_light_3d.wasm"
        )
        web_dir = Path(tempfile.mkdtemp(prefix="patina_m3_web_", dir=str(PATINA_TMPDIR)))
        try:
            run_step(
                "wasm_bindgen_first_light_3d",
                [
                    "/home/ubuntu/.cargo/bin/wasm-bindgen",
                    "--target",
                    "web",
                    "--no-typescript",
                    "--out-dir",
                    str(web_dir),
                    str(fl_wasm),
                ],
                base_env,
            )
            index_html = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Patina M5 First Light WebGL2 Smoke</title>
  <style>html, body { margin: 0; padding: 0; background: #0e121c; overflow: hidden; }</style>
</head>
<body>
  <canvas id="engine-canvas" tabindex="0" style="display:block;width:960px;height:540px;image-rendering:pixelated;"></canvas>
  <script type="module">
    import init from './first_light_3d.js';
    init().catch((err) => {
      if (!String(err).includes('Using exceptions for control flow')) {
        console.error(err);
      }
    });
  </script>
</body>
</html>
"""
            (web_dir / "index.html").write_bytes(index_html.encode("utf-8"))
            pre_webgl_ts = time.time()
            WEBGL2_SMOKE_PNG.unlink(missing_ok=True)
            webgl_smoke_out = run_step(
                "headless_chromium_webgl2_smoke",
                [
                    "/opt/node24/bin/node",
                    str(WEBGL2_SMOKE_MJS),
                    str(web_dir),
                    str(WEBGL2_SMOKE_PNG),
                ],
                base_env,
                require_substrings=[
                    "PLAYWRIGHT_PROVENANCE pkg=",
                    "browser_version=",
                    "backend=Some(Gl)",
                    "local_lights=5",
                    "shadow_passes=2",
                    "WEBGL2_TAB_MODE_1=first_light_3d: shading mode -> All PBR (Cook-Torrance GGX)",
                    "WEBGL2_TAB_MODE_2=first_light_3d: shading mode -> All StylizedBanded (ADR-0007)",
                    "WEBGL2_TAB_MODE_3=first_light_3d: shading mode -> Side-by-Side (Left=PBR, Right=StylizedBanded)",
                    "WEBGL2_CLOCK_PAUSE=",
                    "frozen_hour = 9.7500, frozen_secs = 35100.0, arm_angle = 0.2500",
                    "WEBGL2_SHADOW_MODE_1=",
                    "[first_light_3d] shadow_mode=One Cascade (3x3 PCF)",
                    "WEBGL2_SHADOW_MODE_2=",
                    "[first_light_3d] shadow_mode=Shadows Off",
                    "WEBGL2_SHADOW_MODE_3=",
                    "[first_light_3d] shadow_mode=Two Cascades (3x3 PCF)",
                    "WEBGL2_LAMP_BLOOM_MODE_1=",
                    "[first_light_3d] lamp_bloom_mode=Local Lamps Only (Bloom Off)",
                    "WEBGL2_LAMP_BLOOM_MODE_2=",
                    "[first_light_3d] lamp_bloom_mode=Local Lamps & Bloom Off",
                    "WEBGL2_LAMP_BLOOM_MODE_3=",
                    "[first_light_3d] lamp_bloom_mode=Local Lamps + Bloom On",
                    "post_lights_drawn=0",
                    "WEBGL2_FOG_MODE_1=",
                    "[first_light_3d] fog_mode=Morning Mist (fog_density=0.35)",
                    "WEBGL2_FOG_MODE_2=",
                    "[first_light_3d] fog_mode=Dense Valley Fog (fog_density=0.80)",
                    "WEBGL2_FOG_MODE_3=",
                    "[first_light_3d] fog_mode=Clear (fog_density=0.00)",
                    "sky_drawn=true",
                    "post_fog_active=false",
                    "WEBGL2_PIXEL_SHADOW_VERIFY ",
                    "WEBGL2_PIXEL_M5_LAMP_BLOOM_VERIFY ",
                    "WEBGL2_PIXEL_M6_SKY_FOG_VERIFY ",
                    "WEBGL2_2X_LOAD_SHA256 ",
                    "MATCH=1",
                    "SHADOW_MODES=3",
                    "LAMP_MODES=3",
                    "FOG_MODES=3",
                    "WEBGL2_SMOKE_PASS=1",
                ],
            )
            m_halo = re.search(r"bloom_halo_gain=([0-9.]+)", webgl_smoke_out)
            ensure(
                m_halo is not None and float(m_halo.group(1)) >= 0.015,
                f"Expected WebGL2 bloom_halo_gain >= 0.015 (>= 2.5x above 0.006 threshold), got:\n{webgl_smoke_out}",
            )
            ensure(
                WEBGL2_SMOKE_PNG.is_file()
                and WEBGL2_SMOKE_PNG.stat().st_size > 10_000
                and WEBGL2_SMOKE_PNG.stat().st_mtime >= pre_webgl_ts - 1.0,
                f"WebGL2 smoke PNG missing, stale, or too small at {WEBGL2_SMOKE_PNG}",
            )
            webgl_png_sha = sha256_file(WEBGL2_SMOKE_PNG)
            w, h, bucket_count = decode_png_distinct_rgb5(WEBGL2_SMOKE_PNG)
            emit(
                f"WEBGL2_PNG_DECODED={w}x{h} BYTES={WEBGL2_SMOKE_PNG.stat().st_size} DISTINCT_RGB5_BUCKETS={bucket_count} SHA256={webgl_png_sha}"
            )
            ensure((w, h) == (960, 540), f"Unexpected WebGL2 PNG dimensions {w}x{h}")
            ensure(
                bucket_count >= 25,
                f"Expected >= 25 distinct shaded colours in WebGL2 frame, got {bucket_count}",
            )
            emit("STEP_EXIT[webgl2_nonblank_pixel_verify]=0")
        finally:
            shutil.rmtree(web_dir, ignore_errors=True)

        # 8b. #2169 Item 11 + #2175/#2176 #4: `xtask size-report --release` 5 MB Brotli Wasm Budget
        #     Across All 7 Examples (emitting all 7 `SIZE_REPORT_ROW` lines into the receipt!)
        size_report_out = run_step(
            "xtask_wasm_brotli_size_report_release",
            ["cargo", "run", "-q", "--locked", "-p", "xtask", "--", "size-report", "--release"],
            base_env,
            compact_show_output_chatter=True,
            require_substrings=[
                "| `clear` |",
                "| `editor_e1_workflow` |",
                "| `first_light_3d` |",
                "| `multithreaded_jobs_bench` |",
                "| `overworld` |",
                "| `sprites` |",
                "| `ui_audio` |",
            ],
            require_regex_counts={r"\|\s*PASS\s*\|": 7},
        )
        size_table_rows = [
            ln.strip()
            for ln in size_report_out.splitlines()
            if ln.strip().startswith("|")
        ]
        size_pass_rows = [ln for ln in size_table_rows if "| `"+"" in ln and "PASS" in ln]
        for row_ln in size_table_rows:
            emit(f"SIZE_REPORT_ROW {row_ln}")
        ensure(
            len(size_pass_rows) == 7,
            f"Expected 7 PASS rows in xtask size-report table, got {len(size_pass_rows)}: {size_table_rows}",
        )

        # 9. Strictly Read-Only `--no-local` Clone Downstream Workspace CI Gate Against `main`
        #    (`#2175` #1 / `#2176` #1: `git clone -q --no-local --no-checkout` + `git checkout --detach`
        #    so ZERO hardlinks, `nlink`, or `ctime` modifications ever touch `<downstream>/.git/objects/**`!)
        downstream_repo = find_downstream_repo(WORKDIR)
        ds_git_objects = downstream_repo / ".git" / "objects"
        pre_objects_stat: dict[str, tuple[int, int]] = {}
        if ds_git_objects.is_dir():
            for obj_p in sorted(ds_git_objects.rglob("*")):
                st = obj_p.lstat()
                pre_objects_stat[str(obj_p.relative_to(ds_git_objects))] = (
                    st.st_nlink,
                    st.st_ctime_ns,
                )
        check_root = PATINA_TMPDIR / "m6-downstream-readonly-clone"
        downstream_wt = check_root / downstream_repo.name
        if check_root.exists():
            shutil.rmtree(check_root, ignore_errors=True)
        check_root.mkdir(parents=True, exist_ok=True)
        (check_root / "engine").symlink_to(ROOT)

        ds_main_sha = run_step(
            "downstream_repo_rev_parse_main",
            ["git", "-C", str(downstream_repo), "rev-parse", "main"],
            base_env,
        ).strip()
        run_step(
            "downstream_readonly_no_local_clone",
            [
                "git",
                "clone",
                "-q",
                "--no-local",
                "--no-checkout",
                str(downstream_repo),
                str(downstream_wt),
            ],
            base_env,
        )
        run_step(
            "downstream_checkout_detached_main",
            ["git", "-C", str(downstream_wt), "checkout", "-q", "--detach", ds_main_sha],
            base_env,
        )
        try:
            ds_head = run_step(
                "downstream_rev_parse_head",
                ["git", "rev-parse", "HEAD"],
                base_env,
                cwd=downstream_wt,
            ).strip()
            ensure(
                ds_head == ds_main_sha,
                f"Downstream detached clone HEAD {ds_head} != main {ds_main_sha}",
            )
            ds_status = run_step(
                "downstream_git_status_short",
                ["git", "status", "--short"],
                base_env,
                cwd=downstream_wt,
            ).strip()
            resolved_engine = run_step(
                "downstream_sibling_engine_readlink",
                ["readlink", "-f", "../engine"],
                base_env,
                cwd=downstream_wt,
            ).strip()
            sibling_engine_sha = run_step(
                "downstream_sibling_engine_rev_parse",
                ["git", "-C", "../engine", "rev-parse", "HEAD"],
                base_env,
                cwd=downstream_wt,
            ).strip()
            sibling_engine_status = run_step(
                "downstream_sibling_engine_status_short",
                ["git", "-C", "../engine", "status", "--short"],
                base_env,
                cwd=downstream_wt,
            ).strip()

            emit(f"DOWNSTREAM_MAIN_SHA={ds_main_sha} DOWNSTREAM_CHECK_HEAD_SHA={ds_head}")
            emit(
                f"DOWNSTREAM_CLONE_STATUS_LINES={0 if not ds_status else len(ds_status.splitlines())}"
            )
            emit(f"DOWNSTREAM_SIBLING_ENGINE_READLINK={resolved_engine}")
            emit(f"DOWNSTREAM_SIBLING_ENGINE_REV_PARSE={sibling_engine_sha}")
            ensure(
                ds_status == "",
                f"Expected clean detached downstream clone, got:\n{ds_status}",
            )
            ensure(
                Path(resolved_engine) == ROOT.resolve(),
                f"readlink ../engine {resolved_engine} != {ROOT.resolve()}",
            )
            ensure(
                sibling_engine_sha == head_sha,
                f"sibling engine SHA {sibling_engine_sha} != {head_sha}",
            )
            if os.environ.get("REQUIRE_CLEAN_ENGINE_FOR_RECEIPT") == "1":
                ensure(
                    sibling_engine_status == "",
                    f"Expected clean sibling ../engine in receipt, got:\n{sibling_engine_status}",
                )

            png_corpus_out = run_step(
                "downstream_png_corpus_gate",
                [
                    "cargo",
                    "test",
                    "-q",
                    "--locked",
                    "-p",
                    "engine_assets",
                    "--test",
                    "downstream_png_corpus",
                    "--",
                    "--nocapture",
                ],
                base_env,
                cwd=ROOT,
                extra_env={
                    "PATINA_DOWNSTREAM_PNG_ROOT": str(downstream_wt),
                    "PATINA_DOWNSTREAM_MIN_PNG_FILES": "1186",
                },
                require_substrings=["DOWNSTREAM_PNG_CORPUS_PASS=1 PNG_FILES="],
            )
            m_png = re.search(r"DOWNSTREAM_PNG_CORPUS_PASS=1 PNG_FILES=(\d+)", png_corpus_out)
            ensure(
                m_png is not None and int(m_png.group(1)) >= 1186,
                f"Expected DOWNSTREAM_PNG_CORPUS_PASS=1 with PNG_FILES >= 1186, got:\n{png_corpus_out}",
            )

            pkg_names, client_pkg, mute_env = discover_workspace_packages(downstream_wt)
            ds_env = {
                "CARGO_TARGET_DIR": str(DOWNSTREAM_TARGET_DIR),
                "RUST_LOG": "error",
                **mute_env,
            }
            fmt_cmd = ["cargo", "fmt"]
            for pkg in pkg_names:
                fmt_cmd.extend(["-p", pkg])
            fmt_cmd.extend(["--", "--check"])

            run_step("downstream_fmt_check", fmt_cmd, base_env, cwd=downstream_wt, extra_env=ds_env)
            run_step(
                "downstream_clippy_locked",
                ["cargo", "clippy", "-q", "--locked", "--workspace", "--all-targets", "--", "-D", "warnings"],
                base_env,
                cwd=downstream_wt,
                extra_env=ds_env,
            )
            ds_test_out = run_step(
                "downstream_test_locked",
                ["cargo", "test", "-q", "--locked", "--workspace"],
                base_env,
                cwd=downstream_wt,
                extra_env=ds_env,
                compact_show_output_chatter=True,
            )
            verify_test_results_zero_failed("downstream_test_locked", ds_test_out, min_passed=438)
            if client_pkg:
                run_step(
                    "downstream_wasm32_check_locked",
                    [
                        "cargo",
                        "check",
                        "-q",
                        "--locked",
                        "-p",
                        client_pkg,
                        "--target",
                        "wasm32-unknown-unknown",
                    ],
                    base_env,
                    cwd=downstream_wt,
                    extra_env=ds_env,
                )
        finally:
            shutil.rmtree(check_root, ignore_errors=True)
            shutil.rmtree(DOWNSTREAM_TARGET_DIR, ignore_errors=True)

        if ds_git_objects.is_dir():
            post_objects_stat: dict[str, tuple[int, int]] = {}
            for obj_p in sorted(ds_git_objects.rglob("*")):
                st = obj_p.lstat()
                post_objects_stat[str(obj_p.relative_to(ds_git_objects))] = (
                    st.st_nlink,
                    st.st_ctime_ns,
                )
            ensure(
                post_objects_stat == pre_objects_stat,
                "Downstream `.git/objects/**` nlink or ctime changed during --no-local clone verification!",
            )
            emit(
                f"DOWNSTREAM_GIT_OBJECTS_ZERO_NLINK_CTIME_TOUCH=1 OBJECT_ENTRIES={len(post_objects_stat)}"
            )

        emit(
            f"VERIFY_TOTAL_OUTPUT_BYTES={LOGGED_BYTES} TARGET_M6_COMPACT_RECEIPT_BYTES={TARGET_M6_COMPACT_RECEIPT_BYTES} TARGET_R3_RECEIPT_BYTES={TARGET_R3_RECEIPT_BYTES} MAX_RECEIPT_BYTES={MAX_RECEIPT_BYTES}"
        )
        ensure(
            LOGGED_BYTES <= TARGET_M6_COMPACT_RECEIPT_BYTES,
            f"Verification output {LOGGED_BYTES} B exceeded <= 162 KiB ({TARGET_M6_COMPACT_RECEIPT_BYTES} B) M6 compact receipt target!",
        )
        emit(
            f"\nALL_M6_GATES_PASSED=1 ALL_M5_GATES_PASSED=1 ALL_M4_GATES_PASSED=1 ALL_M3_GATES_PASSED=1 ENGINE_HEAD_SHA={head_sha}"
        )
    finally:
        wasi_runner.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
