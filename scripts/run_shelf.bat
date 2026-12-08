@echo off
setlocal EnableExtensions
REM Shelf Windows launcher — matches current app (venv + deps + browser UI).
cd /d "%~dp0\.."
set "ROOT=%CD%"
set "PYTHONPATH=%ROOT%"
if not exist "%ROOT%\data" mkdir "%ROOT%\data"
set "LOG=%ROOT%\data\shelf-launch.log"

echo [%DATE% %TIME%] Starting Shelf...>> "%LOG%"
echo.
echo ========================================
echo   Shelf — local file search
echo ========================================
echo Folder: %ROOT%
echo.
echo Tip: Add files FIRST in the app, then ask.
echo      If Add is locked, click "Stop indexing".
echo.

where py >nul 2>&1
if %ERRORLEVEL%==0 (
  set "PYLAUNCHER=1"
) else (
  set "PYLAUNCHER=0"
  where python >nul 2>&1
  if errorlevel 1 (
    echo Python was not found.
    echo.
    echo Install Python 3 from:
    echo   https://www.python.org/downloads/
    echo.
    echo IMPORTANT: check "Add python.exe to PATH"
    echo Then close this window and double-click Run-Shelf.bat again.
    echo [%DATE% %TIME%] No Python on PATH>> "%LOG%"
    echo.
    pause
    exit /b 1
  )
)

if not exist "%ROOT%\.venv\Scripts\python.exe" (
  echo First run: creating virtualenv...
  echo [%DATE% %TIME%] Creating venv>> "%LOG%"
  if "%PYLAUNCHER%"=="1" (
    py -3 -m venv "%ROOT%\.venv"
  ) else (
    python -m venv "%ROOT%\.venv"
  )
  if errorlevel 1 (
    echo Could not create .venv.
    echo Reinstall Python and enable pip / venv, then try again.
    echo [%DATE% %TIME%] venv failed>> "%LOG%"
    pause
    exit /b 1
  )
)

set "VPY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%VPY%" (
  echo Virtualenv python missing: %VPY%
  echo Delete the .venv folder and run this again.
  pause
  exit /b 1
)

call "%ROOT%\.venv\Scripts\activate.bat"

"%VPY%" -c "import fastapi, uvicorn, PIL, numpy" >nul 2>&1
if errorlevel 1 (
  echo.
  echo First run: installing packages.
  echo Needs internet. This can take several minutes...
  echo [%DATE% %TIME%] pip install requirements>> "%LOG%"
  "%VPY%" -m pip install --upgrade pip
  if errorlevel 1 (
    echo pip upgrade failed. Check internet / proxy.
    echo Log: %LOG%
    pause
    exit /b 1
  )
  "%VPY%" -m pip install -r "%ROOT%\requirements.txt"
  if errorlevel 1 (
    echo Package install failed. Check your internet, then try again.
    echo Details: %LOG%
    echo [%DATE% %TIME%] pip requirements failed>> "%LOG%"
    pause
    exit /b 1
  )
  echo Setup done.
  echo.
)

if exist "%ROOT%\models\all-MiniLM-L6-v2-onnx\model.onnx" (
  echo Bundled ONNX MiniLM found — search can run offline after packages install.
  echo [%DATE% %TIME%] Bundled ONNX MiniLM OK>> "%LOG%"
) else if exist "%ROOT%\models\all-MiniLM-L6-v2-onnx\model.int8.onnx" (
  echo Bundled ONNX MiniLM found — search can run offline after packages install.
  echo [%DATE% %TIME%] Bundled ONNX MiniLM OK>> "%LOG%"
) else (
  echo Note: models\all-MiniLM-L6-v2-onnx missing — run scripts\vendor_minilm_onnx.sh before shipping.
  echo [%DATE% %TIME%] ONNX MiniLM missing>> "%LOG%"
)

where ollama >nul 2>&1
if %ERRORLEVEL%==0 (
  echo Local AI ^(Ollama^) found — Shelf will ensure the model on launch.
  echo [%DATE% %TIME%] Ollama on PATH>> "%LOG%"
) else if exist "%ROOT%\vendor\ollama\ollama.exe" (
  echo Bundled Ollama found.
  echo [%DATE% %TIME%] Bundled Ollama>> "%LOG%"
) else (
  echo Local AI: install Ollama from https://ollama.com/download ^(required for full answers^).
  echo [%DATE% %TIME%] Ollama missing>> "%LOG%"
)

if not exist "%ROOT%\.env" if exist "%ROOT%\.env.example" (
  copy /Y "%ROOT%\.env.example" "%ROOT%\.env" >nul
  echo Created .env — optional Gemini key via Settings in the app, or GEMINI_API_KEY here.
)

echo [%DATE% %TIME%] Launching desktop_app.py>> "%LOG%"
echo Opening Shelf in your browser...
echo Keep this window open while you use Shelf.
echo.
"%VPY%" "%ROOT%\desktop_app.py" --browser %*
set "EC=%ERRORLEVEL%"
if not "%EC%"=="0" (
  echo.
  echo Shelf exited with error %EC%.
  echo See log: %LOG%
  echo Also read START_HERE.txt
  echo [%DATE% %TIME%] Exit %EC%>> "%LOG%"
  pause
)
exit /b %EC%
