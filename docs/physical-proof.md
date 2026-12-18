# Play Firefly Crossing on physical devices

Use [Preview 2][release] from [`f6a57271`][source]. This is the original
walking map. The quest **Firefly Crossing at Dusk** belongs to newer source.
No Rust build is needed. Start with the RTX 5080 PC and send that record
even if another device is unavailable.

1. [Verify the Windows download](#verify-the-windows-download) and [export the map](#export-the-map).
2. [Walk in Studio and the game](#walk-in-studio-and-the-game) and [measure the worst frame interval](#measure-the-worst-frame-interval).
3. [Repeat on integrated graphics](#repeat-on-integrated-graphics) and [try a controller](#try-a-controller).
4. [Walk in Safari](#walk-in-safari) on a real Mac.
5. [Listen with NVDA and VoiceOver](#listen-with-nvda-and-voiceover) on separate menu copies.
6. [Return the evidence](#return-the-evidence) with a [record for each device](physical-proof-record.md).

Stop the affected check on an error. Keep the error text, last successful step
and any partial captures. Leave missing evidence open on the [checklist](2d-acceptance.md#art-performance-and-devices).

## Verify the Windows download

On the RTX 5080 PC open [the release page][release]. Under **Assets** save
both files together with these exact names.

- `patina-0.1.0-preview.2-windows-x86_64.zip`
- `patina-0.1.0-preview.2-windows-x86_64.zip.sha256`

Open a regular PowerShell window in that download folder. Keep the same
window through the Windows checks. Run one block at a time. This checks the
companion's filename and digest against the [published hash](../STATUS.md#preview-2),
hashes the ZIP, then extracts it into a fresh directory under your home folder.

```powershell
. {
    $ErrorActionPreference = 'Stop'
    $stem = 'patina-0.1.0-preview.2-windows-x86_64'
    $leaf = "$stem.zip"
    $zip = (Get-Item -LiteralPath $leaf).FullName
    $want = '3badc9c8edc1aa5ff23472e94c62ac8675f13492198387148d7b309147f42c76'
    $line = (Get-Content -LiteralPath "$zip.sha256" -Raw).Trim()
    $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    if ($line -cne "$want  $leaf" -or $hash -ne $want) { throw 'Checksum mismatch' }

    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $work = Join-Path $HOME "p2-$stamp"
    $run = Join-Path $work "patina-preview2-$stamp-win"
    $root = Join-Path $work $stem
    $project = Join-Path $work 'MyCrossing'
    New-Item -ItemType Directory -Path $work | Out-Null
    New-Item -ItemType Directory -Path $run | Out-Null
    Expand-Archive -LiteralPath $zip -DestinationPath $work
    $version = (Get-Content -LiteralPath (Join-Path $root 'VERSION') -Raw).Trim()
    if ($version -cne '0.1.0-preview.2') { throw 'Wrong version' }
    "$hash  $leaf", $version | Set-Content -LiteralPath (Join-Path $run 'build.txt')
    Copy-Item -LiteralPath "$zip.sha256" -Destination $run
    Copy-Item -LiteralPath (Join-Path $root 'templates\FireflyCrossing') -Destination $project -Recurse
    Get-Item -LiteralPath (Join-Path $project 'patina.project.json'), (Join-Path $project 'scenes\main.scene.json')
    $run
}
```

Both project files must be listed. Keep the printed `$run` folder for results.
Save a copy of the [blank record](physical-proof-record.md) there as `record.md`.
Use `winver` for the Windows build. In **Settings → System → Display** record
scale and pixel resolution. In **Advanced display** record the refresh rate
of the screen running the game. Save the driver inventory too.

```powershell
Get-CimInstance Win32_VideoController |
    Select-Object Name, DriverVersion, CurrentHorizontalResolution, CurrentVerticalResolution, CurrentRefreshRate |
    Format-List | Out-File -LiteralPath (Join-Path $run 'display.txt')
```

## Export the map

With Studio closed, run the bundled MCP tool on `MyCrossing`. This exports
the saved scene for Windows and the web and checks every file against the
exporter's receipt. Keep both export directories intact.

```powershell
. {
    $mcp = Join-Path $root 'tools\patina-mcp.exe'
    $batch = @'
[
  {"name":"scene_export","arguments":{"target":"windows","expected_revision":"0"}},
  {"name":"scene_export","arguments":{"target":"web","expected_revision":"0"}}
]
'@
    $json = $batch | & $mcp --batch --project $project --write
    if ($LASTEXITCODE -ne 0) { throw 'Export failed' }
    $exports = $json | ConvertFrom-Json
    if ($exports[0].target -ne 'windows' -or $exports[1].target -ne 'web') { throw 'Check export results' }
    $json | Set-Content -LiteralPath (Join-Path $run 'exports.json') -Encoding UTF8
    foreach ($item in $exports) {
        $folder = Join-Path $project $item.directory
        foreach ($file in $item.files.PSObject.Properties) {
            $path = Join-Path $folder $file.Name
            if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $file.Value) { throw $path }
        }
    }
    $studio = Join-Path $root 'patina-studio.exe'
    $exe = Join-Path $project $exports[0].entry
    $web = Join-Path $project $exports[1].directory
    Get-Item -LiteralPath $studio, $exe, (Join-Path $web 'index.html')
    $studio, $exe, $web
}
```

Expect `patina-studio.exe`, `firefly-crossing.exe` and `index.html`.
`$web` is the directory to take to Safari. Keep `exports.json` so you can
identify the exact players, scene and art used.

## Walk in Studio and the game

Launch Studio on your copy. Select **Play** and click inside the running
map. If you see Meadowbrook, stop and check the project path.

```powershell
$openProject = '--project "' + $project + '" --size 1280x720'
Start-Process -FilePath $studio -WorkingDirectory $root -ArgumentList $openProject -RedirectStandardError (Join-Path $run 'studio.log')
```

**The walk.** [Pip starts on the path](screenshots/firefly-crossing.png)
in a green hat. Wren has a walking stick. Bram stands by the cottage.
Start with the arrow keys released. Keep the pointer away from the
characters. Use the same route in every player.

| Action | What to watch | Capture |
| --- | --- | --- |
| Stand still at spawn | Pip's shoes touch the path. Check the lantern and moving fireflies. | `01-spawn.png` |
| Hold **Right** | Wren covers Pip at the first crossing. | `02-wren.png` |
| Continue right | Pip covers Bram. Can you still follow Pip past the two similar hats and shirts? | `03-bram.png` |
| Keep holding for three seconds | The stones stop Pip. Look for foot sliding, camera jitter or detached shadows. | `04-stones.png` |
| Release, then hold **Left** | The camera follows back smoothly. Check for a jump or a flash. | Note any hitch or save a clip. |

Use window captures at the original pixel size. Prefix each name with
`studio-`, `game-` or `safari-`. The crossings take a fraction of a second.
Record a short window video on a separate pass and step through it to save
those two frames, or include the clip with timestamps. Stop and restart
Play to reset. Compare with the [reference frames](firefly-review.md).
Record your own impression at walking speed.

Stop Play and close Studio. Read the **Patina Studio GPU backend** line in
`studio.log`. Now run the exported game, repeat the walk and leave it open
for timing. Save the process ID printed by PowerShell.

```powershell
$game = Start-Process -FilePath $exe -WorkingDirectory (Split-Path -Parent $exe) -RedirectStandardError (Join-Path $run 'game.log') -PassThru
$game.Id
```

Read **engine_render adapter** and **engine_render surface** in `game.log`.
Record the adapter name and backend for **each** launch, plus driver, actual
game surface dimensions and capture dimensions. Studio's requested 1280 × 720
window, the game's 320 × 180 logical view and the monitor's pixel resolution
are different measurements. A GPU in the inventory alone proves no selection.
If either launch picked another GPU, use the [per-app steps](#repeat-on-integrated-graphics)
and repeat in a fresh run folder.

## Measure the worst frame interval

Use a separate, uninterrupted pass on the running Windows export. Preview 2
doesn't print a worst rendered frame. Use the [PresentMon console][pm] if
available. Check its version and that its help lists the switches below.
If the tool or capture permissions are missing, record **timing blocked** and
send the walk and logs. Keep the other checks moving.

1. Warm up for 10 seconds. Stop screen recording. Keep the same window size.
2. Run the block, enter the full path to the console executable, and switch
   back to the game during the 10-second delay.
3. Walk right to the stones and back left past Wren repeatedly through the
   30-second capture. Keep focus in the game. Avoid resizing and screenshots.
4. Keep `presents.csv` and `worst.csv`. Record the worst milliseconds, sample
   count, process ID and swap chain. Keep all rows, including stalls.

```powershell
. {
    $pm = Read-Host 'Full path to the PresentMon console executable without quotes'
    $csv = Join-Path $run 'presents.csv'
    if ($game.HasExited -or (Test-Path -LiteralPath $csv)) { throw 'Check game or existing capture' }
    & $pm --process_id $game.Id --delay 10 --timed 30 --terminate_after_timed --output_file $csv
    if ($LASTEXITCODE -ne 0) { throw 'Capture failed' }
    $rows = Import-Csv -LiteralPath $csv | Where-Object {
        $_.ProcessID -eq "$($game.Id)" -and $_.SwapChainAddress -and $_.MsBetweenPresents -match '^[0-9]+(\.[0-9]+)?$'
    }
    if (-not $rows) { throw 'No usable present intervals' }
    $peaks = $rows | Group-Object SwapChainAddress | ForEach-Object {
        $stats = $_.Group | ForEach-Object {
            [double]::Parse($_.MsBetweenPresents, [Globalization.CultureInfo]::InvariantCulture)
        } | Measure-Object -Maximum
        [pscustomobject]@{PID=$game.Id; Chain=$_.Name; Samples=$stats.Count; WorstMs=$stats.Maximum}
    }
    $peaks | Export-Csv -LiteralPath (Join-Path $run 'worst.csv') -NoTypeInformation
    $peaks
}
```

`MsBetweenPresents` measures time between successive [Present calls][pm].
Use the **maximum** on the game swap chain. If several chains appear, keep
each result separate and flag any uncertainty. If the run lost focus, has
only a few samples or didn't cover the route, keep it as incomplete.
Record whether the peak exceeded 16.67 ms (one frame at 60 Hz) and any
visible stall. This metric cannot establish CPU cost, GPU execution time
or time on screen. Average FPS and Play tick times cannot supply it either.
Close the game after the capture. For extra passes, launch from the
printed paths or choose new log names to preserve the first pair.

## Repeat on integrated graphics

Use the same ZIP on a PC with integrated graphics. Repeat the [Windows
steps](#verify-the-windows-download) from a fresh PowerShell window. Compare
`build.txt` and the file hashes in `exports.json` with the 5080 run.
Use the same display settings where possible and write down any differences.

On a dual-GPU Windows 11 PC, after exporting and **before launching**, go
to [Settings → System → Display → Graphics][graphics]. Add each desktop app
using the exact paths in `$studio` and `$exe`. Note the prior preferences.
Choose **Options**, select the named integrated adapter if offered (often
**Power saving**), then **Save** for each. For the RTX run choose the named
5080. Relaunch both, repeat the walk, screenshots and timing, and restore
the previous preferences afterward. Count only the adapters the two logs
confirm. A software renderer or a second 5080 run leaves this check open.

## Try a controller

Connect a real controller. Record the model and USB or wireless connection.
Repeat on a fresh Studio Play and a fresh native game. Focus the game once,
then leave the keyboard alone. Use the unedited map for the first three steps.

1. Hold D-pad Right to cross behind Wren, pass Bram and stop at the stones.
2. Return with the left stick. Release it partway and check for drift.
3. Disconnect, reconnect and try moving again. Record stuck movement,
   missed presses and whether focus had to be restored.
4. In the [separate Harbor game](#listen-with-nvda-and-voiceover), try
   **Start/Options**, D-pad Down, **South** (A on Xbox) to open the ferry
   page, then **Back/B** twice. Record the focus and whether play resumes.
   Keep a short clip or an input-by-input note.

## Walk in Safari

Use Safari on physical Apple hardware. Copy the **entire** `$web` folder from
the verified Windows export to the Mac. Include `assets/`, the JavaScript,
Wasm and `index.html`. Each OS archive has its own web player build. Keep
the Windows `exports.json` alongside the folder for comparison.
Record the Mac model, chip, macOS build, Safari version, display resolution,
scale and zoom. Create a fresh results folder and copy the [record](physical-proof-record.md).

1. Open Terminal **inside** the copied web folder. With Python 3 available,
   serve just that folder on loopback. Leave the terminal running.

   ```sh
   python3 -m http.server 8765 --bind 127.0.0.1
   ```

2. In Safari enable [features for web developers][safari] under
   **Settings → Advanced**. Visit `http://127.0.0.1:8765/`. Open **Develop →
   Show Web Inspector → Console**, include informational messages, then reload.
3. Save the complete `engine_render adapter:` line and a console screenshot.
   `BrowserWebGpu` indicates WebGPU. `Gl` in this web player indicates WebGL2.
   Record blank or hidden adapter names as shown. If the line is missing,
   record the errors and leave backend selection unknown. A browser's list
   of supported APIs cannot identify the one this game used.
4. Undock the inspector so opening it won't resize the game. Check the
   width and height of `canvas#engine-canvas` in Elements. Record the pixel
   dimensions and browser zoom. Click the canvas, then
   [walk the route](#walk-in-studio-and-the-game)
   and capture the same four moments. Record any scrolling, input lag,
   stutter or device loss. Use a reload for a fresh start.
5. Stop the server with **Ctrl+C**. Keep the console evidence and note the
   web export folder name on the Mac record.

## Listen with NVDA and VoiceOver

The walking template has no pause menu. These steps copy the template
again, read `sdk/testdata/accessibility/menu.json` from the matching archive,
preview and apply a validated scene command, save, then export a separate
native game. Keep the walk and timing results from the unedited copy.

### Windows with NVDA

Close the first game. In the original PowerShell window prepare `MyHarbor`.

```powershell
. {
    $menu = Join-Path $work 'MyHarbor'
    if (Test-Path -LiteralPath $menu) { throw 'Use a new folder' }
    Copy-Item -LiteralPath (Join-Path $root 'templates\FireflyCrossing') -Destination $menu -Recurse
    Get-Item -LiteralPath (Join-Path $menu 'patina.project.json'), (Join-Path $menu 'scenes\main.scene.json')
    $value = Get-Content -Raw -LiteralPath (Join-Path $root 'sdk\testdata\accessibility\menu.json')
    $edit = '{"op":"scene.property.set","field":"accessible_menu","value":' + $value + '}'
    $batch = @"
[
  {"name":"transaction_apply","arguments":{"label":"Harbor","expected_revision":"0",
    "edits":[$edit],"review":{"require_valid":true},"dry_run":true}},
  {"name":"transaction_apply","arguments":{"label":"Harbor","expected_revision":"0",
    "edits":[$edit],"review":{"require_valid":true},"dry_run":false}},
  {"name":"scene_save","arguments":{"expected_revision":"1"}},
  {"name":"scene_export","arguments":{"target":"windows","expected_revision":"1"}}
]
"@
    $json = $batch | & $mcp --batch --project $menu --write
    if ($LASTEXITCODE -ne 0) { throw 'Menu setup failed' }
    $reply = $json | ConvertFrom-Json
    if ($reply[2].dirty -ne $false -or $reply[3].target -ne 'windows') { throw 'Check menu export' }
    $harbor = Join-Path $menu $reply[3].entry
    Get-Item -LiteralPath $harbor
}
```

Start NVDA, check that you hear it in another window and record its version.
Launch the new export and [test the spoken menu](#test-the-spoken-menu).

```powershell
Start-Process -FilePath $harbor -WorkingDirectory (Split-Path -Parent $harbor) -RedirectStandardError (Join-Path $run 'menu.log')
```

### Mac with VoiceOver

On an Apple Silicon Mac, get both of these [Preview 2 assets][release].
Keep the compressed archive intact.

- `patina-0.1.0-preview.2-macos-aarch64.tar.gz`
- `patina-0.1.0-preview.2-macos-aarch64.tar.gz.sha256`

Start VoiceOver and confirm speech in another app. Open Terminal in the
folder containing both files. This checks the pinned name and digest before
extraction. Keep the printed work path and the checksum result. If macOS
blocks the app, record the message and stop that check. Keep the Terminal
output with the Mac record.

```sh
(
    set -eu
    stem=patina-0.1.0-preview.2-macos-aarch64
    archive="$stem.tar.gz"
    want=c8e6f4cbfc1e68f83dd611a6820f459fcf5e18c3d3b607a032aca8d8795718fd
    test "$(cat "$archive.sha256")" = "$want  $archive" || { echo 'Wrong checksum file'; exit 1; }
    shasum -a 256 -c "$archive.sha256"
    work=$(mktemp -d "$HOME/p2.XXXXXXXX")
    root="$work/$stem"
    menu="$work/MyHarbor"
    echo "$work"
    tar -xzf "$archive" -C "$work"
    test "$(cat "$root/VERSION")" = '0.1.0-preview.2'
    cp -R "$root/templates/FireflyCrossing" "$menu"
    test -f "$menu/patina.project.json" && test -f "$menu/scenes/main.scene.json" || exit 1
    value=$(cat "$root/sdk/testdata/accessibility/menu.json")
    edit='{"op":"scene.property.set","field":"accessible_menu","value":'"$value"'}'
    "$root/tools/patina-mcp" --batch --project "$menu" --write <<JSON
[
  {"name":"transaction_apply","arguments":{"label":"Harbor","expected_revision":"0",
    "edits":[$edit],"review":{"require_valid":true},"dry_run":true}},
  {"name":"transaction_apply","arguments":{"label":"Harbor","expected_revision":"0",
    "edits":[$edit],"review":{"require_valid":true},"dry_run":false}},
  {"name":"scene_save","arguments":{"expected_revision":"1"}},
  {"name":"scene_export","arguments":{"target":"macos","expected_revision":"1"}}
]
JSON
    open "$menu"/exports/macos-*/"Firefly Crossing.app"
)
```

### Test the spoken menu

Use the **exported game** with each reader in turn. Give the game focus.
Allow speech to finish at each step. Record what you actually hear,
including silence, omissions, duplicate words and delays. Separate
automatic announcements from anything you had to navigate to manually.

| Press | Check by ear and on screen |
| --- | --- |
| **Esc** | Play pauses at **Harbor office**. Focus is on **Sailor name**, a text field containing **Ari**. |
| **7** | The value becomes **Ari7**. Record the edit feedback. |
| **Tab** | Focus moves to the **Speak to the ferryman** button. |
| **Enter** | **Ferry crossing** opens. Listen for **Harbor bell: Two bells ring.** and **Ferryman: The tide is turning.** Check focus on **Return to office**. |
| **Enter** again | The text field returns with **Ari7**. Check whether its label and value are spoken. |
| **Esc**, then **Right** | The menu closes and Pip moves. Check for stranded focus or continuing announcements. |

The bell caption describes a sound. This copy has no bell audio mapped.
A cue warning is expected. A correct screen image or accessibility tree
alone cannot demonstrate speech. If the reader intercepted a key, note
the key and any pass-through command you needed. In Studio **F1** opens
the menu and **Esc** stops Play. Keep Studio observations separate.

## Return the evidence

Keep each run in its own directory, for example
`patina-preview2-20261218T120000Z-win` or `patina-preview2-20261218T131500Z-mac`.
Use the actual UTC start time. Include `record.md`, build and driver
details, logs, export receipt, relevant CSVs, screenshots or clips, controller
observations and separate speech notes. Omit unrelated desktop content,
private data, downloads and the project itself.

Use the usual private transfer to put each folder under
`/home/ubuntu/results/<run-folder>` on Homebase. Confirm the record, images
and logs open from that copy. Send the exact folder path and flag any
failure or missing measurement. Leave [acceptance](2d-acceptance.md) open
for review.

[release]: https://github.com/k4z-1337/Patina-Engine/releases/tag/v0.1.0-preview.2
[source]: https://github.com/k4z-1337/Patina-Engine/commit/f6a57271fdbf84b42ba5e879fc82046962e70461
[pm]: https://github.com/GameTechDev/PresentMon/blob/main/README-ConsoleApplication.md
[graphics]: https://support.microsoft.com/en-us/windows/hardware/display-graphics/optimizations-for-windowed-games-in-windows-11
[safari]: https://support.apple.com/guide/safari/use-the-developer-tools-in-the-develop-menu-sfri20948/mac
