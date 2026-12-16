@echo off
rem Parser vs LLM comparison page: http://127.0.0.1:8200
cd /d "%~dp0\.."
start "" /min cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8200"
venv\Scripts\python.exe compare_ui\compare_app.py %*
