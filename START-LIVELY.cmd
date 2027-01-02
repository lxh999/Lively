@echo off
REM =====================================================================
REM  START-LIVELY.cmd - one-click launcher for Lively (DSH console)
REM
REM    1) stop any engine currently on :8080 / :8081
REM    2) start 4B fast VLM basalt on :8081 FIRST (Qwen3.5-4B-Fast)
REM       Uses bin-4b/basalt.exe which has qwen35 architecture compiled in.
REM       4B loads first (~4 GB) so 35B sees plenty of free VRAM after.
REM    3) wait until the 4B model is loaded (~5 s)
REM    4) start 35B basalt with the Lively config
REM       (Qwen4-35B-A3B-abliterated-NVFP4 / 512K context / 2 slots)
REM    5) wait until the 35B model is loaded (40-90 s warm)
REM    6) launch Lively.exe (API bridge on :5003; no browser window)
REM    7) start the DSH harness on :3080 (the dialogue console: timeline
REM       page + voice-chat button) unless it is already running. DSH is
REM       started detached via D:\DSH\_run_dsh.bat, which sets DSH_HOME
REM       and resolves node dynamically.
REM
REM  Pure ASCII + CRLF on purpose: a UTF-8 or LF-only .cmd breaks cmd.exe.
REM =====================================================================
setlocal EnableExtensions

set "BASALT_SRC=D:\basalt\src\basalt"
set "BASALT_CFG=D:\basalt2\config\basalt_config-lively.json"
set "BASALT_LAUNCHER=D:\basalt\scripts\engine-window.cmd"
set "BASALT4B_CFG=D:\basalt2\config\basalt_config-fastloop-4b.json"
set "BASALT4B_EXE=D:\basalt\src\basalt\bin-4b\basalt.exe"
REM Phase5: FastLoop only uses the local 4B engine on :8081. Do NOT point
REM LIVELY_BASALT_URL (:8080 35B slow brain) at this address.
set "LIVELY_FASTLOOP_URL=http://127.0.0.1:8081"
set "LIVELY_EXE=D:\workbuddy\2026-12-21-16-31-09\Lively\Lively.exe"
set "DSH_RUNNER=D:\DSH\_run_dsh.bat"
set "HEALTH_TMP=%TEMP%\lively-health.json"
set "HEALTH4B_TMP=%TEMP%\lively-health-4b.json"

set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;D:\basalt\src\basalt\bin;%PATH%"

echo ======================================================================
echo   Lively one-click launcher (dialogue console = DSH)
echo   35B config    : %BASALT_CFG%
echo   4B config     : %BASALT4B_CFG%
echo   App           : %LIVELY_EXE%
echo   Dialogue      : http://127.0.0.1:3080   (DSH + timeline + voice)
echo ======================================================================
echo.

if not exist "%BASALT_CFG%" goto :missing_cfg
if not exist "%LIVELY_EXE%" goto :missing_exe

REM --- 1. stop any engine on :8080 and :8081 ---------------------------
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:"TCP.*:8080.*LISTENING"') do (
  echo [1/7] Stopping engine on :8080 ^(PID %%P^)...
  taskkill /PID %%P /F >NUL 2>&1
)
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:"TCP.*:8081.*LISTENING"') do (
  echo [1/7] Stopping engine on :8081 ^(PID %%P^)...
  taskkill /PID %%P /F >NUL 2>&1
)
timeout /t 2 /nobreak >NUL

REM --- 2. start 4B fast VLM engine on :8081 FIRST ----------------------
if not exist "%BASALT4B_CFG%" goto :missing_4b_cfg
if not exist "%BASALT4B_EXE%" goto :missing_4b_exe
echo [2/7] Starting 4B fast VLM engine on :8081...
start "Basalt 4B :8081 (FastLoop)" /D "%BASALT_SRC%" cmd /c ""%BASALT4B_EXE%" serve --config "%BASALT4B_CFG%""

REM --- 3. wait until the 4B model reports loaded -----------------------
echo [3/7] Waiting for 4B engine to load...
set "READY4B="
for /L %%I in (1,1,30) do (
  if not defined READY4B (
    curl -s --max-time 2 http://127.0.0.1:8081/health -o "%HEALTH4B_TMP%" 2>NUL
    if exist "%HEALTH4B_TMP%" (
      findstr /R /C:"loaded..true" /C:"loaded...true" "%HEALTH4B_TMP%" >NUL
      if not errorlevel 1 set "READY4B=1"
    )
    if not defined READY4B timeout /t 2 /nobreak >NUL
  )
)
if not defined READY4B goto :not_ready_4b
echo       4B engine ready: http://127.0.0.1:8081/health
echo.

REM --- 4. start 35B basalt engine in its own console -------------------
echo [4/7] Starting 35B basalt engine with the Lively config...
start "Basalt engine :8080 (Lively)" /D "%BASALT_SRC%" cmd /c call "%BASALT_LAUNCHER%" "%BASALT_CFG%" "Qwen4-35B-A3B-abliterated-NVFP4 Lively 512K 2slot"

REM --- 5. wait until the 35B model reports loaded ----------------------
echo [5/7] Waiting for 35B engine to load ^(40-90 s^)...
set "READY="
for /L %%I in (1,1,100) do (
  if not defined READY (
    curl -s --max-time 2 http://127.0.0.1:8080/health -o "%HEALTH_TMP%" 2>NUL
    if exist "%HEALTH_TMP%" (
      findstr /R /C:"loaded..true" /C:"loaded...true" "%HEALTH_TMP%" >NUL
      if not errorlevel 1 set "READY=1"
    )
    if not defined READY timeout /t 2 /nobreak >NUL
  )
)
if not defined READY goto :not_ready
echo       35B engine ready: http://127.0.0.1:8080/health
echo.

REM --- 6. launch Lively (API bridge on :5003) --------------------------
REM Kill any existing Lively instances FIRST: repeated launches otherwise
REM stack up multiple instances all capturing the screen at 30 fps and all
REM binding :5003, which starves the engine's decode thread (20 tok/s).
echo [6/7] Stopping any existing Lively instances...
taskkill /IM Lively.exe /F >NUL 2>&1
timeout /t 2 /nobreak >NUL
REM Low screen-diff trigger: 0.25 missed game wait/load screens (diff 0.02-0.03),
REM so the decision loop only woke on heartbeats (3-143 s gaps). 0.05 still ignores
REM idle-desktop noise but catches any real game-state change.
set "LIVELY_DIFF=0.05"
echo       Launching Lively.exe ^(API bridge on :5003, diff trigger 0.05^)...
start "Lively" "%LIVELY_EXE%"
echo       Ensuring board HID bridge (tft_bridge.py) is running...
powershell -NoProfile -Command "try { $s = Invoke-RestMethod -Uri 'http://192.168.1.152:8080/api/algorithm/status' -TimeoutSec 3; if (-not $s.status.running) { Invoke-RestMethod -Uri 'http://192.168.1.152:8080/api/algorithm/start' -Method Post -ContentType 'application/json' -Body '{"filename":"tft_bridge.py"}' -TimeoutSec 5 | Out-Null; Write-Host '       Board bridge start requested (v2, SCALE=1.5).'; } else { Write-Host '       Board bridge already running.'; } } catch { Write-Host '       Board bridge unreachable (skipped).' }"

REM --- 7. start the DSH harness on :3080 (dialogue console) -----------
REM DSH is the dialogue console: the timeline page + voice-chat button.
REM _run_dsh.bat sets DSH_HOME and resolves node dynamically; it is
REM detached so this script returns. If DSH is already up, skip it -
REM a second instance cannot bind :3080.
netstat -ano | findstr ":3080" | findstr "LISTENING" >NUL 2>&1
if not errorlevel 1 (
  echo [7/7] DSH harness already running on :3080 - reusing it.
) else (
  if exist "%DSH_RUNNER%" (
    echo [7/7] Starting DSH harness on :3080 ^(detached^)...
    start "DSH harness :3080" cmd /c ""%DSH_RUNNER%""
  ) else (
    echo [7/7] WARNING: DSH runner not found: %DSH_RUNNER%
    echo             Start DSH manually if you need the dialogue console.
  )
)
echo.
echo   Dialogue console : http://127.0.0.1:3080   (DSH: timeline page
echo                        + voice-chat button in the input bar)
echo   Lively API     : http://127.0.0.1:5003   (/events /talk /voicechat)
echo   35B engine     : http://127.0.0.1:8080   (Qwen4-35B-A3B-abliterated-NVFP4)
echo   4B fast VLM    : http://127.0.0.1:8081   (Qwen3.5-4B-Fast / FastLoop)
echo   If the DSH page was already open, press F5 once to reload it.
echo.
timeout /t 3 /nobreak >NUL
endlocal
exit /b 0

:missing_cfg
echo [ERROR] 35B config not found: %BASALT_CFG%
goto :fail
:missing_exe
echo [ERROR] Lively.exe not found: %LIVELY_EXE%
goto :fail
:missing_4b_cfg
echo [ERROR] 4B config not found: %BASALT4B_CFG%
goto :fail
:missing_4b_exe
echo [ERROR] 4B engine not found: %BASALT4B_EXE%
goto :fail
:not_ready
echo [ERROR] 35B engine did not become ready within 200 s.
echo         Check log: D:\basalt\logs\serve-win.log
goto :fail
:not_ready_4b
echo [ERROR] 4B engine did not become ready within 60 s.
echo         Check log: D:\basalt2\logs\serve-fastloop-4b.log
goto :fail
:fail
echo.
pause
endlocal
exit /b 1