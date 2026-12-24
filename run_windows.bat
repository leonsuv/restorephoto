@echo off
setlocal
cd /d "%~dp0"

:: Run first-time Windows CUDA setup automatically if venv or CUDA binaries are missing
if not exist ".venv\Scripts\python.exe" goto :setup
if not exist "bin\sd\sd-cli.exe" goto :setup
if not exist "bin\llama\llama-mtmd-cli.exe" goto :setup
goto :launch

:setup
echo [RestorePhoto Studio] Ersteinrichtung fuer Windows + NVIDIA CUDA wird ausgefuehrt ...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1"
if errorlevel 1 (
    echo.
    echo [FEHLER] Setup fehlgeschlagen. Bitte Fehlermeldung oben pruefen.
    pause
    exit /b 1
)

:launch
:: If native Rust WebView2 .exe was built, launch it directly
if exist "dist\RestorePhoto\RestorePhoto Studio.exe" (
    start "" "dist\RestorePhoto\RestorePhoto Studio.exe"
    exit /b 0
)

:: Otherwise start local engine server and open chromeless Edge WebView2 App Window (zero Rust/Node needed!)
echo [RestorePhoto Studio] Starte lokale Engine auf http://127.0.0.1:8420 ...
start "RestorePhoto Engine" /min "%~dp0.venv\Scripts\python.exe" -m restorephoto.server --host 127.0.0.1 --port 8420

timeout /t 2 /nobreak >nul
where msedge >nul 2>nul
if %errorlevel%==0 (
    start "" msedge --app=http://127.0.0.1:8420
) else (
    start "" "http://127.0.0.1:8420"
)
