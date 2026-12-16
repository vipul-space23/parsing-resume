@echo off
REM Human-feedback dashboard: http://127.0.0.1:8100  (run from anywhere)
cd /d "%~dp0.."
venv\Scripts\python.exe Testing_OCR\review_app.py %*
