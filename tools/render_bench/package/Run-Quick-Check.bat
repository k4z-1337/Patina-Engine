@echo off
rem Patina renderer head-to-head: a check of a few minutes that everything runs. Not the real numbers.
setlocal
cd /d "%~dp0"
set "EXPECT=5080"
if not exist "render-bench-suite.exe" (
  echo render-bench-suite.exe is not next to this file. Extract the whole zip into a folder first,
  echo then run this file from that folder.
  pause
  exit /b 9009
)
echo Quick check: one short run of each scene, to see that the package works on this PC.
echo Its numbers are too short to compare; use Run-Benchmark.bat for those.
echo.
render-bench-suite.exe --quick --expect-adapter "%EXPECT%" %*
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
