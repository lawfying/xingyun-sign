@echo off
chcp 65001 >nul
setlocal EnableExtensions
title Stop All Services

echo ========================================
echo   Stopping sign language system...
echo ========================================

echo [1/4] Closing service windows...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-Process | Where-Object { $_.Id -ne $PID -and $_.MainWindowTitle -match 'Django|Vue|GPT-SoVITS' } | ForEach-Object { taskkill /F /T /PID $_.Id | Out-Null }"

echo [2/4] Killing leftover service processes...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$pat='manage\.py\s+runserver|npm(\.cmd)?\s+run\s+dev|vite|api_server\.py|api_v2\.py'; Get-CimInstance Win32_Process | Where-Object { $_.Name -ne 'powershell.exe' -and $_.Name -ne 'pwsh.exe' -and $_.ProcessId -ne $PID -and $_.CommandLine -match $pat } | Select-Object -ExpandProperty ProcessId -Unique | ForEach-Object { taskkill /F /T /PID $_ | Out-Null; Write-Host ('  killed PID ' + $_) }"

echo [3/4] Freeing ports 8000 / 5173 / 9870 / 9880...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ports=@(8000,5173,9870,9880); foreach($p in $ports){ Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { taskkill /F /T /PID $_ | Out-Null; Write-Host ('  port ' + $p + ' -> killed PID ' + $_) } }"

echo [4/4] Checking ports...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ports=@(8000,5173,9870,9880); $left=@($ports | Where-Object { Get-NetTCPConnection -LocalPort $_ -State Listen -ErrorAction SilentlyContinue }); if($left.Count -gt 0){ Write-Host ('  still in use: ' + ($left -join ', ')) } else { Write-Host '  all ports released, all services stopped' }"

echo ========================================
echo   Done. Press any key to close this window.
echo ========================================
pause
