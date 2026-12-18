# Firefly Crossing visual review

**18 December 2026 · Awaiting Matthew’s review**

[Walk the map](isometric.md#walk-through-firefly-crossing) · [Review the checklist](2d-acceptance.md#art-performance-and-devices) · [See the timing records](visual-review/timings.json)

**Can you still follow Pip through the second crossing?** Pip passes behind
Wren and in front of Bram. The depth tests pass. Bram uses a tinted copy of
Pip’s sprite, so the two green hats and yellow shirts read as one silhouette
for a moment. The first crossing is easier to follow. If the second is hard
to read at walking speed, give Bram a distinct outline or costume.

![Pip at spawn, behind Wren, in front of Bram, standing on the path and stopping beside the porch lantern.](visual-review/depth.png)

## What to look for

Walk right from spawn in **Firefly Crossing**, the starter map. Hold against
the rocks. Repeat at normal size after looking at the enlarged frames.

- **Feet and contact.** Pip’s soles meet the path. There is no separate
  contact shadow under the shoes. Decide whether Pip looks grounded as
  the scene scrolls. All 83 opaque pixels in the last five rows matched
  the shoe art. The 103 clear positions between and below the shoes matched
  that same patch of path after Pip moved away.
- **Depth.** Wren’s coat and cane stay in front. Pip covers Bram’s centre
  while Bram’s hat remains visible behind Pip’s. At these two positions the
  correct character won 1,114 of 1,114 and 883 of 883 distinguishable
  overlap pixels. All 190 and 355 exposed hero pixels also matched.
- **Light.** Watch the warm patch by the door and the two banks of
  fireflies. Of 128 meadow samples, 114 lit and 14 outside the falloff
  matched the porch light calculation. Seven pixels near the oaks and
  five near the reeds brightened between the first two captures. Check
  whether the two brightest rocks still read as stone.
- **Camera.** Look for vertical jumps in the bridge and a twitch when
  Pip stops. The sampled creek and bridge agreed with a horizontal shift
  at over 99.8% of the probes in every moving or held frame. The view
  stopped 104 logical pixels from spawn and stayed there through another
  750 ms of Right. The Linux smoke test stopped at logical position
  `(104, -104)` at tick 180. These stills cannot establish smooth motion.

## Frame comparisons

The [reference](visual-review/reference/crossing-webgpu-report.json) is
a 17 December local WebGPU walk from the `52dcc27d` camera investigation,
before the [sampling correction](https://github.com/k4z-1337/Patina-Engine/commit/5628c18e6f211e3f3c5104d54a3201407cf41654)
was committed. It has no human sign-off. The
[current walk](visual-review/current/crossing-webgpu-report.json) uses
`b89e68e1` on 18 December. Both used Chromium 159.0.8154.6 with SwiftShader.
The scene and starter atlas matched byte for byte in the retained exports.
The current [WebGL2](visual-review/crossing-webgl2-report.json) and
[Linux Vulkan](visual-review/crossing-vulkan-report.json) walks passed
the same checks.

Open a frame number for the original 960 × 540 PNG. The sheet uses the
centre pixel of every 3 × 3 block. A logical pixel counts as changed if
any RGB channel differs by more than two levels. The direct count compares
the same screen coordinates. For the aligned count, shift the reference by
the measured change in camera position and compare only the shared area.

| Frame | Reference | Current | Camera, earlier → current (px) | Direct | Aligned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spawn | [01](visual-review/reference/crossing-webgpu-01-spawn.png) | [01](visual-review/current/crossing-webgpu-01-spawn.png) | 0 → 0 | 23 | 23 |
| Fireflies | [02](visual-review/reference/crossing-webgpu-01-fireflies.png) | [02](visual-review/current/crossing-webgpu-01-fireflies.png) | 0 → 0 | 16 | 16 |
| Behind Wren | [03](visual-review/reference/crossing-webgpu-02-behind-guide.png) | [03](visual-review/current/crossing-webgpu-02-behind-guide.png) | 46 → 46 | 18 | 18 |
| In front of Bram | [04](visual-review/reference/crossing-webgpu-03-in-front-of-villager.png) | [04](visual-review/current/crossing-webgpu-03-in-front-of-villager.png) | 78 → 78 | 15 | 15 |
| Approach | [05](visual-review/reference/crossing-webgpu-04-approach.png) | [05](visual-review/current/crossing-webgpu-04-approach.png) | 87 → 88 | 21,943 | 728 |
| At the rocks | [06](visual-review/reference/crossing-webgpu-05-stopped.png) | [06](visual-review/current/crossing-webgpu-05-stopped.png) | 104 → 104 | 16 | 16 |
| Right held | [07](visual-review/reference/crossing-webgpu-06-held.png) | [07](visual-review/current/crossing-webgpu-06-held.png) | 104 → 104 | 16 | 16 |

The approach was captured while Right was down. After shifting the ground
by one pixel, 712 differences lie around Pip and 16 in the firefly windows.
The other six comparisons changed only within the firefly windows. The
[comparison record](visual-review/comparison.json) includes the original
PNG hashes and compared areas. Keep any frames Matthew approves with
their hashes and approval date before changing the reference.

![Seven earlier and current frames, with differences marked in gold after aligning the ground.](visual-review/contacts.png)

## Frame times

Separate release builds with frame profiling used the same map and atlas on
a Linux Ryzen 7 9700X. Vulkan used Mesa llvmpipe (LLVM 22.1.2). Chromium
used SwiftShader for WebGPU and ANGLE over Vulkan SwiftShader for WebGL2.
Each row shows the largest p95 and largest observation in **milliseconds**
from three runs at 960 × 540, rounded up to the next microsecond. Each run
measured 60 CPU frames. GPU counts are completed timestamp samples per run.
The moving runs measure a walk, without synchronising profiler frames to
the screenshots. CPU and GPU work can overlap.

| Backend and input | CPU p95 | CPU peak | GPU samples | GPU p95 | GPU peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vulkan, still | 12.925 | 17.492 | 59 | 12.469 | 16.098 |
| WebGPU, still | 1.500 | 3.900 | 15–19 | 14.940 | 14.940 |
| WebGPU, Right | 2.400 | 5.400 | 19–20 | 13.382 | 16.416 |
| WebGL2, still | 1.600 | 4.100 | 0 | unavailable | unavailable |
| WebGL2, Right | 1.800 | 2.600 | 0 | unavailable | unavailable |

All 15 runs passed the [p95 limits](frame-budgets.md#read-a-report).
**Vulkan CPU frame 90 in run 1 exceeded the 16.67 ms target** at
17.492 ms, including 17.299 ms in the render system. The cause is unknown.
The slowest completed WebGPU submission while moving was frame 102 in
run 1. Drawing the world took 9.522 ms and upscaling took 4.809 ms.

We compared the saved `7dd5a2c1` player and `b89e68e1` four more times
each, alternating which ran first on the same host. The Vulkan CPU p95
ranges were 3.580–6.315 ms and 2.354–5.322 ms respectively. Moving WebGPU
GPU p95 ranged from 7.875 to 14.387 ms and 7.760 to 9.526 ms. The spike
did not recur. The [31 timing records](visual-review/timings.json) keep
both series. Physical GPUs and sustained frame pacing remain unverified.

## Top-down starter art

The three original recipes expose two different Studio problems in the
Preview 2 download. A 31-pixel sprite rounded one pixel left at a negative
world position. Studio also put a six-pixel-high rectangle beneath starter
art. The newer source shares the exported player’s pivot and removes the
extra rectangle. Authored shadow sprites and the diamond billboard draw
path are unchanged.

![At spawn, each earlier Studio crop has a dark strip and a left shift. New Studio and WebGPU crops agree.](visual-review/top-down.png)

The left column comes from testing the changes merged in `5f345f62`.
The other columns use the `b89e68e1` renderer. At 320 × 180, the left edge of the hero’s sprite rectangle
now lands at x = 145 in all three games. All 1,304 opaque hero pixels match
the atlas. Studio Vulkan and GL match Linux Vulkan, WebGPU and WebGL2
around the feet. Differences above the two-level tolerance elsewhere
fall inside the firefly and crown particle windows. No project upgrade
is needed.

## Repeat the comparisons

Follow [the export walk](../tools/export_verify/README.md#walk-a-diamond-map)
to produce a fresh proof directory. With the same Playwright installation,
run the following from the checkout root. Choose a new output directory.
Use `"$work/proof"` in place of `docs/visual-review/current` to compare a
fresh walk. The [timing workflow](../.github/workflows/performance-2d.yml)
builds separate profiled players.

```sh
node --test tools/export_verify/crossing.test.mjs
node tools/export_verify/review.mjs docs/visual-review/reference \
  docs/visual-review/current target/crossing-comparison
```

Record the build, frame names and any problems with the walk. A decision
on art, hardware or playability still belongs on the [2D checklist](2d-acceptance.md).
