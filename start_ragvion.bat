@echo off
setlocal

REM Resolve repository root safely (handles spaces and '&' in folder path)
set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"

echo ==================================================
echo   Starting Ragvion Production RAG SaaS Platform
echo ==================================================
echo.

REM 1. Ensure frontend .env.local matches backend port 8001
if not exist "%ROOT_DIR%\frontend\.env.local" (
    echo NEXT_PUBLIC_API_URL=http://localhost:8001/api/v1> "%ROOT_DIR%\frontend\.env.local"
)

REM 2. Start FastAPI Backend on port 8001 via dual-stack serve.py (accepts localhost ::1 + 127.0.0.1 IPv4)
echo [1/3] Launching FastAPI Backend on http://localhost:8001 ...
pushd "%ROOT_DIR%\backend"
start "Ragvion Backend (8001)" cmd /k "python -m alembic upgrade head && python serve.py 8001"
popd

REM 3. Start Next.js 14 Frontend directly via Node (bypasses '&' path issue in .bin shims)
echo [2/3] Launching Next.js Frontend on http://localhost:3000 ...
pushd "%ROOT_DIR%\frontend"
start "Ragvion Frontend (3000)" cmd /k "node node_modules\next\dist\bin\next dev -p 3000"
popd

REM 4. Wait briefly then open Ragvion in the default browser
echo [3/3] Opening http://localhost:3000 ...
timeout /t 4 /nobreak >nul
start "" "http://localhost:3000"

echo.
echo Both Ragvion servers are starting in separate windows:
echo   Frontend : http://localhost:3000
echo   Backend  : http://127.0.0.1:8001
echo   API Docs : http://127.0.0.1:8001/docs
echo.
endlocal
