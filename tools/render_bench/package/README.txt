PATINA RENDERER HEAD-TO-HEAD
============================

This package measures Patina's two 2D renderers on your GPU: the current one (engine_render,
which games use today) and the lean one (engine_gpu_2d). They draw the same scenes, offscreen
and uncapped, and the package writes down how long each frame takes, what each draws, and
anything either one refuses or leaves out. It needs no Rust, no install, no account and no
admin rights. It sends nothing anywhere and opens no network port.


WHAT TO DO (WINDOWS)
--------------------

0. Extract the whole zip into a folder first (right-click > Extract All); the .bat files do
   not run from inside the zip.
1. Plug the PC in. Set the power mode to Best performance (Settings > System > Power), close
   games, browsers and anything else busy, and let the PC sit for a minute.
2. Double-click Run-Quick-Check.bat. In a few minutes it shows whether everything runs.
   Its numbers are too short to compare.
3. Double-click Run-Benchmark.bat for the real run. How long it takes on your GPU is not
   known yet (we guess 15 to 60 minutes; it was never timed on a real GPU or on Windows). It
   shows the minutes left. Leave the PC alone meanwhile.
4. When it finishes, the window names the results zip on the line "RESULTS ZIP". It is in the
   "results" folder next to these files. Send that zip back. Nothing else is needed.

Both .bat files expect a GPU whose name contains "5080". On another GPU the run stops before
measuring and says so. To measure another GPU, open the .bat file in Notepad and change
EXPECT=5080 to part of its name. EXPECT= drops the name check only: the run still stops on a
software rasterizer, on an integrated GPU while a discrete one is present, and on an unnamed
choice among several discrete GPUs.

On Linux, run sh run-quick-check.sh, then sh run-benchmark.sh (Vulkan and GL). Set EXPECT
the same way: EXPECT= sh run-benchmark.sh


WINDOWS SECURITY PROMPTS
------------------------

These programs are not code-signed. Windows SmartScreen may say "Windows protected your PC",
and antivirus software may ask about them. That is expected of an unsigned download; it does
not mean anything was found. Before running anything, check the package against the SHA-256
checksum you were given (PowerShell: Get-FileHash <the zip> -Algorithm SHA256), and check
SHA256SUMS.txt for the files inside. If they match and you trust where the zip came from,
SmartScreen's "More info" lets you run this one file. If anything does not match, do not run
it. Do not turn off SmartScreen or your antivirus for this.


WHAT IT CHECKS BEFORE MEASURING
-------------------------------

For each backend (DX12 and Vulkan on Windows; Vulkan and GL on Linux) it lists every adapter
wgpu offers and the one both renderers will take, with its vendor and device IDs and driver.
It stops before measuring, and says why, if that adapter:
  - is a software rasterizer (such as Microsoft Basic Render Driver or llvmpipe);
  - is an integrated GPU while a discrete GPU is present;
  - is one of several discrete GPUs and was not named with EXPECT;
  - does not contain the EXPECT text.
Every run then reports the adapter it used, and the suite stops if one differs.
Even when it stops, it writes the results zip with the adapter list, so it can be sent back.


WHAT IT MEASURES
----------------

Scenes: the Meadowbrook template's first frame; 10,000 and 100,000 sprites; 31 and 256
textures; a tilemap; text glyphs; 64 and 300 lights; a UI HUD. Renderers: current, lean
(native table mode) and lean (bounded table mode). Each runs as its own process, 5 times,
interleaved, after 60 warm-up frames, plus 3 GPU-timed runs and one presorted run for pixel
parity.

Per frame: CPU time to record and submit; time until the GPU is idle; the sustained frame
time with 2 frames in flight; GPU time from timestamp queries where the backend has them (DX12
and Vulkan; GL has none, and the summary says so); draw calls; heap allocations; startup;
memory; and the last frame's pixels compared between renderers.

Refusals and caps are results, not failures. Known ones: lean refuses a 32nd texture (so
"textures-256" is refused); lean draws only 256 lights and drops the rest without an error
("lights-300"); lean's 65,536 lit-sprite and UI-quad caps are not reached by these scenes;
and lean breaks ties between sprites at the same depth in another order, so some pixels
differ. The summary lists every one it meets.


THE RESULTS
-----------

results\patina-render-bench-<date-time>\    one folder per run
  summary.md        the plain summary: machine, adapters, tables, caps, method, caveats
  summary.json      every median with its spread (min to max)
  raw.json, raw\    every process: command, exit status, full report
  adapters.json     the adapter proof
  machine.json      OS, CPU, memory, power plan and Windows power mode
  nvidia-smi-*.txt  GPU clocks and temperature before and after, if NVIDIA's tool is installed
  captures\, diffs\ the last frames and their differences
  logs\, suite.log  every process's messages and the screen output
results\patina-render-bench-<date-time>.zip   the same folder, zipped: send this one

Numbers are medians over all finished runs. No run is picked as the best, and no threshold
names a winner.


CAVEATS
-------

- Offscreen and uncapped: no window, no vsync. These are not display frame rates.
- Power plan, clocks, heat, other programs and the driver version all change the numbers.
  The power plan, the Windows power mode and nvidia-smi readings are recorded; Windows
  background load is not.
- GPU time comes from timestamp passes the harness places around each frame, the same way
  for both renderers. When the CPU is the bottleneck it includes time the GPU waited, so it
  is an upper bound on the GPU's work.
- Heap allocations count Rust's allocator only, not the driver's.


EXIT CODES
----------

0 finished; 2 bad arguments, or the results folder could not be made (no zip); 3 the adapter
check stopped the run; 4 a run used another adapter; 5 some runs broke (the summary lists
them); 7 the results zip could not be written (send the results folder instead). Codes 0, 3,
4 and 5 write the zip. A renderer refusing a scene is a result, not a broken run.


OPTIONS
-------

render-bench-suite --help lists them: --backends dx12,vulkan, --scenes ..., --runs N,
--gpu-runs N, --frames N, --warmup N, --pipelined-frames N, --quick, --expect-adapter TEXT,
--allow-integrated, --allow-software (CI only: software times are CPU times), --adapters-only,
--out DIR. Extra arguments given to the .bat files are passed on.

Licenses: LICENSE-APACHE, LICENSE-MIT. BUILD.txt names the source commit.
