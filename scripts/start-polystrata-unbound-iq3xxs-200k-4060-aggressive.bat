@echo off
setlocal
set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\runtime\python\python.exe"
set "URL=http://127.0.0.1:8080/"
set "CFG=%ROOT%\strata-qwen4-unbound-iq3xxs-4060-aggressive.json"
set "DRAFTER=%ROOT%\downloads\dflash2"
set "VOCAB=%ROOT%\repo\terminal\data\draft_vocab.bin"

powershell -NoProfile -Command "$c=Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue; if($c){exit 0}else{exit 1}"
if not errorlevel 1 (
  echo Port 8080 is already in use. Run stop-polystrata.bat first.
  exit /b 1
)
if not exist "%PY%" (
  echo Python runtime not found: %PY%
  exit /b 1
)
if not exist "%CFG%" (
  echo Config not found: %CFG%
  exit /b 1
)
if not exist "%DRAFTER%\model.safetensors" (
  echo DFlash2 drafter not found: %DRAFTER%
  exit /b 1
)
if not exist "%VOCAB%" (
  echo Draft vocabulary not found: %VOCAB%
  exit /b 1
)
if not exist "%ROOT%\logs" mkdir "%ROOT%\logs"
cd /d "%ROOT%\repo\terminal"
echo Thinking budget (from config):
findstr /c:"reasoning_budget_tokens" "%CFG%"
echo Starting PolyStrata Unbound (RTX 4060 8GB MOST AGGRESSIVE): Qwen4 RCO-IQ3_XXS, 200K ctx, nvfp4 KV, PLE direct, vram-physical, tail-skip 1, defer-rank 0, prefill-cache-bias 2.0, prefill-skip-weight 0.05, lookup 1 ...
echo NOTE: approximate speed flags change answers; use the 4060 non-aggressive script for higher accuracy.
start "PolyStrata Unbound IQ3_XXS 4060 aggressive" /min cmd /c ""%PY%" serve\server.py --engine strata --config "%CFG%" --host 127.0.0.1 --port 8080 --gpu 0 >> "%ROOT%\logs\server-unbound-4060-aggressive.out.log" 2>&1"
echo Waiting for the model to load ...
for /l %%i in (1,1,240) do (
  "%SystemRoot%\System32\PING.EXE" -n 3 127.0.0.1 >nul
  "%SystemRoot%\System32\curl.exe" -s --max-time 2 %URL%health >nul 2>&1 && goto ready
)
echo The server did not answer in time. See %ROOT%\logs\server-unbound-4060-aggressive.out.log
exit /b 1
:ready
echo Ready: %URL%  (model: kvmem-polystrata-qwen4-unbound, PolyStrata Unbound, 200K, nvfp4, window 8, DFlash2, 4060 aggressive)
echo Monitor: %URL%
endlocal
