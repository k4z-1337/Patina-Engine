# Firefly Crossing device record

Copy this page as `record.md` for each [physical run](physical-proof.md).
Use **Pass**, **Fail**, **Blocked** or **Not run** for each check. Leave
unknown values explicit. Preserve partial runs and give retries new names.

## Run

- Tester, UTC start and end, run folder
- Machine model, CPU, GPU(s), OS and build
- Release tag, archive filename, SHA-256, companion match and extracted VERSION
- Screen in use, resolution in pixels, scale, refresh rate, power mode
- Export directory names, receipt filename, any settings changed or restored
- Homebase destination under `/home/ubuntu/results/<run-folder>`

## Display and movement

| Check | Result | Selected adapter, driver, backend | Actual surface or canvas pixels | Log and image filenames |
| --- | --- | --- | --- | --- |
| Studio Play | Not run | | | |
| Desktop game | Not run | | | |
| Safari | Not run | | | |

- Intended GPU, actual Studio and player log lines, display and window sizes
- Safari version, Mac chip, zoom, Web Inspector adapter line, console capture
- Spawn, light, fireflies, feet and contact shadows
- Behind Wren, in front of Bram, how easy Pip was to follow
- Stop at stones, camera on return, time of any hitch or visual glitch
- Screenshots or clip timestamps for spawn, Wren, Bram and stones by player

## Windows timing

- Result, PresentMon version, warm-up and measured duration
- Process ID, swap chain, valid sample count, maximum **MsBetweenPresents**
  in ms, over 16.67 ms, capture or focus interruptions
- Route, visible stutter and time of worst event if known
- Raw and summary CSV filenames, separate results for each chain or gaps

## Physical controller

- Result, model, connection and physical button labels
- Studio and game separately, D-pad movement, stick release, drift and reconnect
- Harbor open, focus, activate, back, close and resume
- Missed or repeated presses, clip or notes

## Spoken menu

Reader and version, OS, speech settings, result and keys intercepted.
Write the words actually heard. Distinguish automatic speech from manual
navigation. Use a separate copy of the table for each reader.

| Action | Focus and visible change | Words heard automatically | Manual readout, omissions or delay |
| --- | --- | --- | --- |
| Esc to open | | | |
| Type 7 | | | |
| Tab | | | |
| Enter to visit ferry | | | |
| Enter to return | | | |
| Esc and Right | | | |

## Follow-up

- Failed or unrun steps, exact message, last good action and repeatability
- Evidence files, missing measurements and limitations
- What should change before acceptance
