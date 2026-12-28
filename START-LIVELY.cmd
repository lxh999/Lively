@echo off
REM =====================================================================
REM  START-LIVELY.cmd - one-click launcher for Lively dual-model stack
REM
REM    1) stop any engine currently on :8080 / :8081
REM    2) start 4B fast VLM basalt on :8081 FIRST (Qwen3.5-4B-Fast)
REM       Uses bin-4b/basalt.exe which has the qwen35 architecture compiled in.
REM       4B loads first (~4 GB VRAM) so 35B sees plenty of free VRAM after.
REM    3) wait until the 4B model is loaded
REM    4) start 35B slow brain basalt on :8080 (Qwen4-35B-A3B-abliterated-NVFP4)
REM    5) wait until the 35B model is loaded (40-90 s warm)
REM    6) launch Lively.exe (API bridge on :5003; no browser window)
REM       and ensure the board HID bridge (tft_bridge.py) is running
REM    7) start the DSH harness on :3080 (dialogue console) if not running
REM
REM  All paths and LIVELY_BOARD_IP can be overridden via environment variables.
REM  Pure ASCII + CRLF on purpose: a UTF-8 BOM or LF-only .cmd can break cmd.exe.
REM =====================================================================
setlocal EnableExtensions

if not defined BASALT_SRC set "BASALT_SRC=D:\basalt\src\basalt"
if not defined BASALT_CFG set "BASALT_CFG=D:\basalt2\config\basalt_config-lively.json"
if not defined BASALT_LAUNCHER set "BASALT_LAUNCHER=D:\basalt\scripts\engine-window.cmd"
if not defined BASALT4B_CFG set "BASALT4B_CFG=D:\basalt2\config\basalt_config-fastloop-4b.json"
if not defined BASALT4B_EXE set "BASALT4B_EXE=%BASALT_SRC%\bin-4b\basalt.exe"
if not defined LIVELY_EXE set "LIVELY_EXE=%~dp0Lively.exe"
if not defined DSH_RUNNER set "DSH_RUNNER=D:\DSH\_run_dsh.bat"
if not defined LIVELY_BOARD_IP set "LIVELY_BOARD_IP=192.168.1.152"
set "HEALTH_TMP=%TEMP%\lively-health.json"
set "HEALTH4B_TMP=%TEMP%\lively-health-4b.json"

set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;%BASALT_SRC%\bin;%PATH%"

echo ======================================================================
echo   Lively one-click launcher (dual-model: 35B slow brain + 4B fast VLM)
echo   35B config    : %BASALT_CFG%
echo   4B config     : %BASALT4B_CFG%
echo   App           : %LIVELY_EXE%
echo   Board bridge  : http://%LIVELY_BOARD_IP%:8080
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
REM binding :5003, which starves the engine's decode thread.
echo [6/7] Stopping any existing Lively instances...
taskkill /IM Lively.exe /F >NUL 2>&1
timeout /t 2 /nobreak >NUL
set "LIVELY_DIFF=0.05"
echo       Launching Lively.exe ^(API bridge on :5003, diff trigger 0.05^)...
start "Lively" "%LIVELY_EXE%"
echo       Ensuring board HID bridge (tft_bridge.py) is running...
powershell -NoProfile -Command "try { $s = Invoke-RestMethod -Uri 'http://%LIVELY_BOARD_IP%:8080/api/algorithm/status' -TimeoutSec 3; if (-not $s.status.running) { Invoke-RestMethod -Uri 'http://%LIVELY_BOARD_IP%:8080/api/algorithm/start' -Method Post -ContentType 'application/json' -Body '{\"filename\":\"tft_bridge.py\"}' -TimeoutSec 5 | Out-Null; Write-Host '       Board bridge start requested (v2, SCALE=1.5).'; } else { Write-Host '       Board bridge already running.'; } } catch { Write-Host '       Board bridge unreachable (skipped).' }"

REM --- 7. start the DSH harness on :3080 (dialogue console) -----------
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
echo   Dialogue console : http://127.0.0.1:3080   (DSH: timeline page + voice)
echo   Lively API       : http://127.0.0.1:5003   (/events /talk /fastloop)
echo   35B slow brain   : http://127.0.0.1:8080   (Qwen4-35B-A3B-abliterated-NVFP4)
echo   4B fast VLM      : http://127.0.0.1:8081   (Qwen3.5-4B-Fast / FastLoop)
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
goto :fail
:not_ready_4b
echo [ERROR] 4B engine did not become ready within 60 s.
goto :fail
:fail
echo.
pause
endlocal
exit /b 1
