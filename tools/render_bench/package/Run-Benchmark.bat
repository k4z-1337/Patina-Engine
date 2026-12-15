@echo off
rem Patina renderer head-to-head: the full run. Double-click this file.
setlocal
cd /d "%~dp0"
rem The run stops before benchmarking unless the GPU's name contains this text.
rem Change it if the GPU to measure is not an RTX 5080. Empty drops only the name check.
set "EXPECT=5080"
if not exist "render-bench-suite.exe" (
  echo render-bench-suite.exe is not next to this file. Extract the whole zip into a folder first,
  echo then run this file from that folder.
  pause
  exit /b 9009
)
echo Patina renderer head-to-head, full run.
echo It measures the current and lean 2D renderers on this PC's GPU, on DX12 and Vulkan.
echo The window shows the minutes left; it has never been timed on a real GPU (a guess: 15 to 60 minutes).
echo Please close other programs and leave the PC alone until it finishes.
echo Nothing is uploaded. The results stay in the "results" folder next to this file.
echo.
render-bench-suite.exe --expect-adapter "%EXPECT%" %*
set "CODE=%ERRORLEVEL%"
echo.
if "%CODE%"=="0" (
  echo Finished. Send back the zip named on the line "RESULTS ZIP" above.
) else if "%CODE%"=="2" (
  echo Stopped: the options or the results folder were refused; see the message above. No zip was written.
) else if "%CODE%"=="3" (
  echo Stopped before benchmarking: the adapter check above refused this GPU. The zip above holds the adapter list; send it back.
) else if "%CODE%"=="4" (
  echo Stopped: a run used another adapter than the one checked. The zip above holds what ran; send it back.
) else if "%CODE%"=="5" (
  echo Finished, but some runs broke; the zip above lists them. Send it back anyway.
) else if "%CODE%"=="7" (
  echo Finished, but the zip could not be written. Send back the results folder named above.
) else (
  echo Stopped with unexpected exit code %CODE%. Send back this window's text and any results folder above.
)
echo.
pause
exit /b %CODE%
