@echo off
setlocal
powershell -NoProfile -Command "$ps=Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'python.exe' -and $_.CommandLine -match 'polystrata' -and $_.CommandLine -match 'serve[\\/]server\.py') -or ($_.Name -eq 'strata-poly.exe' -and $_.ExecutablePath -like 'D:\AI\polystrata\*') -or ($_.Name -eq 'strata-vision.exe' -and $_.ExecutablePath -like 'D:\AI\polystrata\*') }; if(-not $ps){ Write-Host 'PolyStrata is not running.'; exit 0 }; foreach($p in $ps){ Write-Host ('Stopping ' + $p.Name + ' PID ' + $p.ProcessId); taskkill /PID $p.ProcessId /T /F 2>$null | Out-Null }; Write-Host 'Stopped.'"
endlocal
