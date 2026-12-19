# Local 3D measurements

Keep the extracted folder together. `bundle.json` identifies the binary
revision, source tree, lockfile, included sides, eligible devices and SHA-256
of every payload. Compare the ZIP digest with its adjacent `.sha256` before
extraction. The collector checks the payload before starting. Use a new
results directory for each launch. Nothing is uploaded.

**Read `sides` first.** A bundle marked `B` measures the standalone client
only. Keep these as preliminary observations. A decision needs an `AB`
bundle with both clients built together. Run the matched sequence anew
when available. Pairing old and new runs would hide order and load effects.

## Windows x64

Use Python 3.11 or newer and Node 20 or newer. Open a terminal in the
extracted folder. For a native-only check, Python suffices. The full
sequence uses Playwright 1.65.2 and its Chromium. If missing, install them
locally once with `npm install --no-save --no-package-lock --ignore-scripts
playwright@1.65.2` followed by `npx playwright install chromium`. This setup
requires network access. The measurement itself uses local files.

Choose one physical adapter per session. Keep Chromium visible and the
computer awake. Close other GPU work. Record the adapter, driver version,
power setting, thermal state when available and other load in `--notes`.
If a driver or browser hides the device, leave that row open. The runner
will reject a mismatched API or software fallback. It never changes the
machine's graphics settings.

Use these commands for the RTX 5080. Substitute `integrated` for `5080` on
the integrated machine, including in the output directory names.

```powershell
py -3 -B run.py 5080 preflight-5080 --smoke
py -3 -B run.py 5080 results-5080 --notes "Replace with machine and power details"
py -3 -B compare.py results-5080/data results-5080/report
```

Review `preflight-5080/attempts.jsonl` and logs before the full run. To
isolate native rows if Chromium is unavailable, add `--backend dx12 --backend
vulkan` to the two run commands. Use `--backend vulkan` alone for an
integrated adapter. Keep missing browser rows pending. Use fresh directory
names and separate `--backend webgpu --backend webgl2` runs to fill them.

## Linux x64

On a physical integrated GPU use `python3 -B` in place of `py -3 -B` with
`integrated` above. Set the executable permission on the native clients if
the ZIP tool did not preserve it. Use a full visible desktop with the same
Node, Playwright and Chromium setup.

Only the Linux bundle also supports the separate software checks. Select
the Mesa lavapipe ICD and llvmpipe for GL, set `EGL_PLATFORM=surfaceless`
and use a visible X11 display or Xvfb. Choose `software` as the device.
The browser controller requests SwiftShader only for these controls.

## What to retain

Keep the full result directory, including `host.json`, `attempts.jsonl`,
`logs/`, `data/` and `report/`. A nonzero exit leaves existing attempts
in place. A refused backend is a result. Record the reason. Stop on invalid
data, a timeout or an unexpected harness error. A test without a verified
hardware identity, a working matching client or a reviewed image cannot
establish a speed win.

`report/summary.md` links each run and its image. `report/summary.json`
retains separate CPU stages, submission to idle where supported, callback
intervals, pass coverage, raw-file hashes and image probes. The browser
canvas screenshot is independent of the offscreen capture. Time to idle
includes CPU work. Callback cadence alone cannot establish display cadence.
Physical GPU residency, when unexposed, remains unavailable. Browser
recovery covers a simulated loss on the offscreen device. The independent
surface frame precedes that loss. No browser reload substitutes for recovery.
