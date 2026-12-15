@echo off
setlocal
cd /d "%~dp0"
title Opti Matrix AI Launcher

echo ============================================
echo   Opti Matrix Local AI Assistant Launcher
echo ============================================
echo.

:: 1. Start llama-server.exe on port 1510 if not already running
netstat -ano | findstr ":1510 " | findstr "LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo [OK] llama-server is already running on port 1510.
) else (
    echo [..] Starting llama-server.exe on port 1510...
    start "OptiMatrix-LLM" /min cmd /k ".\llama-server.exe -m .\Qwen_Qwen3-1.7B-Q4_K_M.gguf -c 2048 -np 1 -t 4 --port 1510"
    powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { $null = Invoke-RestMethod -Uri 'http://127.0.0.1:1510/v1/models' -TimeoutSec 2; exit 0 } catch { Start-Sleep -Milliseconds 500 } } exit 1"
    if errorlevel 1 (
        echo [WARN] llama-server is still loading; continuing...
    ) else (
        echo [OK] llama-server is ready on http://127.0.0.1:1510
    )
)

:: 2. Start Python RAG backend on port 2004 if not already running
netstat -ano | findstr ":2004 " | findstr "LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo [OK] RAG backend is already running on port 2004.
) else (
    echo [..] Starting RAG backend on port 2004...
    start "OptiMatrix-RAG" /min cmd /k "python .\backend\server.py"
    powershell -NoProfile -Command "for ($i=0; $i -lt 20; $i++) { try { $null = Invoke-RestMethod -Uri 'http://127.0.0.1:2004/health' -TimeoutSec 2; exit 0 } catch { Start-Sleep -Milliseconds 500 } } exit 1"
    if errorlevel 1 (
        echo [WARN] RAG backend did not respond yet; check the OptiMatrix-RAG window.
    ) else (
        echo [OK] RAG backend is ready on http://127.0.0.1:2004
    )
)

:: 3. Open ChatUI in default browser
echo [..] Opening ChatUI\index.html...
start "" ".\ChatUI\index.html"
echo.
echo [DONE] Opti Matrix AI is ready! (Keep the two minimized windows open while chatting.)
timeout /t 3 /nobreak >nul
