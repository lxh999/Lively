param(
  [string]$Exe = 'D:\workbuddy\2026-12-21-16-31-09\Lively\Lively.exe',
  [string]$WorkDir = 'D:\workbuddy\2026-12-21-16-31-09\Lively',
  [int]$Port = 5003,
  [string]$PidFile = 'D:\DSH\tftbot\driver.pid'
)
# 冒烟：启动打包后的 Lively.exe，验证「云顶驱动在跑 -> /fastloop start 被拒」的硬互锁真的在 exe 里生效。
$ErrorActionPreference = 'Stop'
$hadPid = Test-Path $PidFile
if ($hadPid) { throw "driver.pid already exists ($PidFile) - a real driver may be running; abort" }
$env:LIVELY_DIFF = '0.05'
$proc = Start-Process -FilePath $Exe -WorkingDirectory $WorkDir -PassThru
try {
  $base = "http://127.0.0.1:$Port"
  $ok = $false
  for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 500
    try { $h = Invoke-RestMethod "$base/health" -TimeoutSec 2; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
  }
  if (-not $ok) { throw "Lively :$Port/health not ready" }
  "health ok (pid=$($proc.Id))"

  $st0 = Invoke-RestMethod "$base/fastloop" -TimeoutSec 5
  "before: running=$($st0.running) driver_holds_mouse=$($st0.driver_holds_mouse)"

  # 把 driver.pid 写成当前 PowerShell 进程的 PID = 等价于「驱动进程活着」
  Set-Content -Path $PidFile -Value $PID -Encoding ascii -NoNewline
  $body = @{ op = 'start'; goal = 'smoke'; dry_run = $true; interval_ms = 200 } | ConvertTo-Json -Compress
  $r = Invoke-RestMethod "$base/fastloop" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 8
  "with driver.pid: ok=$($r.ok) blocked=$($r.blocked)"
  $st1 = Invoke-RestMethod "$base/fastloop" -TimeoutSec 5
  "with driver.pid: running=$($st1.running) driver_holds_mouse=$($st1.driver_holds_mouse) driver_blocked=$($st1.driver_blocked)"
  if ($r.ok -ne $false -or $r.blocked -ne 'tft-driver' -or $st1.running -ne $false) { throw "INTERLOCK FAILED" }

  Remove-Item -Path $PidFile -Force
  $st2 = Invoke-RestMethod "$base/fastloop" -TimeoutSec 5
  "driver.pid removed: running=$($st2.running) driver_holds_mouse=$($st2.driver_holds_mouse)"
  if ($st2.driver_holds_mouse -ne $false) { throw "detector did not clear after driver.pid removed" }
  "SMOKE PASSED: exe refuses fastloop start while TFT driver is alive"
} finally {
  if (Test-Path $PidFile) { Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue }
  try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
  Get-Process Lively -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}