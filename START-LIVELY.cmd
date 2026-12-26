@echo off
REM =====================================================================
REM  START-LIVELY.cmd - one-click launcher for Lively (DSH console)
REM
REM    1) stop any engine currently on :8080 (WorkBuddy's own engine;
REM       Lively needs the GPU to itself - the user closes WorkBuddy
REM       before enabling Lively)
REM    2) start basalt with the Lively config
REM       (Qwen4-35B-A3B-Agentic387-UD-IQ4_XS / 512K context / 2 slots)
REM       Dual-slot design (the tri-state landing): the engine runs TWO slots -
REM       one for the FRONT END (chat1/chat2, fast command stream) and one for
REM       the BACK END (coord/worker1/2/3, deep reasoning). Lively splits the
REM       two roles and compresses each side's history at its own trigger ratio:
REM       front 20% (~102K tokens), back 50% (~256K tokens) of the 512K context.
REM       The KV pool is shared (kv-pool on): slots grow/shrink with conversations,
REM       so 2 slots cost less VRAM than 2 full contexts.
REM       Engine runs the new live-route code (handler_live.py): the Python
REM       serve layer starts as a child of basalt.exe and exposes /v1/live/*.
REM    3) wait until the model is loaded (40-90 s warm)
REM    4) launch Lively.exe (API bridge on :5003; no browser window)
REM    5) start the DSH harness on :3080 (the dialogue console: timeline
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
set "LIVELY_EXE=D:\workbuddy\2026-12-21-16-31-09\Lively\Lively.exe"
set "DSH_RUNNER=D:\DSH\_run_dsh.bat"
set "HEALTH_TMP=%TEMP%\lively-health.json"

set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;D:\basalt\src\basalt\bin;%PATH%"

echo ======================================================================
echo   Lively one-click launcher (dialogue console = DSH)
echo   Engine config : %BASALT_CFG%
echo   App           : %LIVELY_EXE%
echo   Dialogue      : http://127.0.0.1:3080   (DSH + timeline + voice)
echo ======================================================================
echo.

if not exist "%BASALT_CFG%" goto :missing_cfg
if not exist "%LIVELY_EXE%" goto :missing_exe

REM --- 1. stop any engine on :8080 -------------------------------------
set "OLD_PID="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:"TCP.*:8080.*LISTENING"') do set "OLD_PID=%%P"
if defined OLD_PID (
  echo [1/5] Stopping the engine on :8080 ^(PID %OLD_PID%^)...
  taskkill /PID %OLD_PID% /F >NUL 2>&1
  timeout /t 2 /nobreak >NUL
) else (
  echo [1/5] Port 8080 is free.
)

REM --- 2. start basalt engine in its own console -----------------------
echo [2/5] Starting basalt engine with the Lively config...
start "Basalt engine :8080 (Lively)" /D "%BASALT_SRC%" cmd /c call "%BASALT_LAUNCHER%" "%BASALT_CFG%" "Qwen4-35B-A3B-Agentic387-UD-IQ4_XS Lively 512K 2slot"

REM --- 3. wait until the model reports loaded --------------------------
echo [3/5] Waiting for the engine to load ^(40-90 s^)...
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

echo       Engine ready: http://127.0.0.1:8080/health
echo.

REM --- 4. launch Lively (API bridge on :5003) -----------------------
REM Kill any existing Lively instances FIRST: repeated launches otherwise
REM stack up multiple instances all capturing the screen at 30 fps and all
REM binding :5003, which starves the engine's decode thread (20 tok/s).
echo [4/5] Stopping any existing Lively instances...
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

REM --- 5. start the DSH harness on :3080 (dialogue console) -----------
REM DSH is the dialogue console: the timeline page + voice-chat button.
REM _run_dsh.bat sets DSH_HOME and resolves node dynamically; it is
REM detached so this script returns. If DSH is already up, skip it -
REM a second instance cannot bind :3080.
netstat -ano | findstr ":3080" | findstr "LISTENING" >NUL 2>&1
if not errorlevel 1 (
  echo [5/5] DSH harness already running on :3080 - reusing it.
) else (
  if exist "%DSH_RUNNER%" (
    echo [5/5] Starting DSH harness on :3080 ^(detached^)...
    start "DSH harness :3080" cmd /c ""%DSH_RUNNER%""
  ) else (
    echo [5/5] WARNING: DSH runner not found: %DSH_RUNNER%
    echo             Start DSH manually if you need the dialogue console.
  )
)
echo.
echo   Dialogue console : http://127.0.0.1:3080   (DSH: timeline page
echo                        + voice-chat button in the input bar)
echo   Lively API     : http://127.0.0.1:5003   (/events /talk /voicechat)
echo   Basalt engine    : http://127.0.0.1:8080
echo   If the DSH page was already open, press F5 once to reload it.
echo.
timeout /t 3 /nobreak >NUL
endlocal
exit /b 0

:missing_cfg
echo [ERROR] Config not found: %BASALT_CFG%
goto :fail
:missing_exe
echo [ERROR] Lively.exe not found: %LIVELY_EXE%
goto :fail
:not_ready
echo [ERROR] Engine did not become ready within 200 s.
echo         Check log: D:\basalt\logs\serve-win.log
goto :fail
:fail
echo.
pause
endlocal
exit /b 1