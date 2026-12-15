#!/bin/sh
# Patina renderer head-to-head: the full run, on Vulkan and GL.
# EXPECT is text the GPU's name must contain (default 5080); EXPECT= drops only the name check.
cd "$(dirname "$0")" || exit 2
chmod +x render-bench-suite render-bench-current render-bench-current-timed render-bench-lean 2>/dev/null
EXPECT="${EXPECT-5080}"
echo "Patina renderer head-to-head, full run. Never timed on a real GPU (a guess: 15 to 60 minutes)."
echo "Close other programs and leave the machine alone. Nothing is uploaded; the results stay in ./results."
./render-bench-suite --expect-adapter "$EXPECT" "$@"
code=$?
echo
case $code in
  0) echo "Finished. Send back the zip named on the line 'RESULTS ZIP' above." ;;
  2) echo "Stopped: the options or the results folder were refused; see the message above. No zip was written." ;;
  3) echo "Stopped before benchmarking: the adapter check refused this GPU. The zip above holds the adapter list; send it back." ;;
  4) echo "Stopped: a run used another adapter than the one checked. The zip above holds what ran; send it back." ;;
  5) echo "Finished, but some runs broke; the zip above lists them. Send it back anyway." ;;
  7) echo "Finished, but the zip could not be written. Send back the results folder named above." ;;
  *) echo "Stopped with unexpected exit code $code. Send back this output and any results folder above." ;;
esac
exit $code
