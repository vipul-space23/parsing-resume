@echo off
rem Start the resume parser and open it in the browser.
rem   run.bat               rules only
rem   run.bat llm           with the local language model (first start downloads about 3 GB)
rem   run.bat ner           with the NER model (oksomu/resume-ner, ~260 MB, no LLM)
rem   run.bat docling       Docling as the primary extractor (Docling -> rules -> NER)
rem   run.bat ner docling   Docling extraction + NER
setlocal
cd /d "%~dp0"

if not exist venv\Scripts\python.exe (
  echo Creating the Python environment, this takes a minute...
  py -3 -m venv venv 2>nul || python -m venv venv || goto :fail
)
venv\Scripts\python.exe -c "import fastapi, uvicorn, multipart" 2>nul || venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto :fail

set WANT_LLM=
set WANT_NER=
set WANT_DOCLING=
for %%A in (%*) do (
  if /i "%%~A"=="llm" set WANT_LLM=1
  if /i "%%~A"=="ner" set WANT_NER=1
  if /i "%%~A"=="docling" set WANT_DOCLING=1
)

if defined WANT_NER (
  set CV_NER=on
  venv\Scripts\python.exe -c "import onnxruntime, tokenizers, huggingface_hub" 2>nul || venv\Scripts\python.exe -m pip install -r requirements-ner.txt || goto :fail
  echo NER model enabled. The first start downloads about 260 MB.
)
if defined WANT_LLM (
  set CV_LLM_BACKEND=local
  venv\Scripts\python.exe -c "import torch, transformers" 2>nul || venv\Scripts\python.exe -m pip install -r requirements-llm.txt || goto :fail
  echo Loading the language model, the page is ready when "Uvicorn running" appears below.
)
if defined WANT_DOCLING (
  set CV_EXTRACTOR=docling
  set CV_DOCLING_PRELOAD=1
  venv\Scripts\python.exe -c "import docling" 2>nul || venv\Scripts\python.exe -m pip install -r requirements-docling.txt || goto :fail
  echo Docling is the primary extractor. The first start downloads its layout/table models.
)

if not defined PORT set PORT=8000
start "" /min cmd /c "timeout /t 4 >nul & start http://localhost:%PORT%"
venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port %PORT%
goto :eof

:fail
echo.
echo Setup failed. Check that Python 3.9 or newer is installed and on PATH.
pause
