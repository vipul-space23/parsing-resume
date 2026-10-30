@echo off
rem Start the resume parser and open it in the browser.
rem   run.bat        rules only
rem   run.bat llm    with the local language model (first start downloads about 3 GB)
setlocal
cd /d "%~dp0"

if not exist venv\Scripts\python.exe (
  echo Creating the Python environment, this takes a minute...
  py -3 -m venv venv 2>nul || python -m venv venv || goto :fail
  venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto :fail
)

if /i "%~1"=="llm" (
  set CV_LLM_BACKEND=local
  venv\Scripts\python.exe -c "import torch, transformers" 2>nul || venv\Scripts\python.exe -m pip install -r requirements-llm.txt || goto :fail
  echo Loading the language model, the page is ready when "Serving on" appears below.
)

if not defined PORT set PORT=8000
start "" /min cmd /c "timeout /t 4 >nul & start http://localhost:%PORT%"
venv\Scripts\waitress-serve.exe --listen=127.0.0.1:%PORT% app:app
goto :eof

:fail
echo.
echo Setup failed. Check that Python 3.9 or newer is installed and on PATH.
pause
