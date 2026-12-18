@echo off
rem Start the resume parser and open it in the browser.
rem   run.bat               rules only
rem   run.bat llm           with the local language model (first start downloads about 3 GB)
rem   run.bat ner           all models, no LLM: NER (oksomu/resume-ner, ~260 MB) + MiniLM headings
rem                         + MiniLM/BiLSTM line model (when models\line_tagger.pt exists)
rem                         + GLiNER + JobBERT (Experience; set CV_GLINER=off / CV_JOBBERT=off to skip)
rem   run.bat docling       Docling as the primary extractor (Docling -> rules -> NER)
rem   run.bat ner docling   Docling extraction + NER
rem   run.bat ner docling line     ... + MiniLM/BiLSTM line model after NER (train: line_train.py)
rem   run.bat ner docling verify   ... + Qwen verifier last (SmartResume Qwen3-0.6B-v2, offline)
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
set WANT_VERIFY=
set WANT_LINE=
for %%A in (%*) do (
  if /i "%%~A"=="llm" set WANT_LLM=1
  if /i "%%~A"=="ner" set WANT_NER=1
  if /i "%%~A"=="docling" set WANT_DOCLING=1
  if /i "%%~A"=="verify" set WANT_VERIFY=1
  if /i "%%~A"=="line" set WANT_LINE=1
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

rem "ner" runs every model: NER + MiniLM headings (forced on) + the BiLSTM line model when trained
if defined WANT_NER (
  set CV_SECTION_MINILM=on
  if exist models\line_tagger.pt set WANT_LINE=1
  if not defined CV_GLINER set CV_GLINER=on
  if not defined CV_JOBBERT set CV_JOBBERT=on
  echo GLiNER + JobBERT for the Experience section: needs requirements-gliner.txt and the models folder.
)

if defined WANT_LINE (
  set CV_LINE_MODEL=on
  echo Line model enabled: MiniLM + BiLSTM after NER ^(models\line_tagger.pt^).
)

if defined WANT_VERIFY (
  set CV_VERIFY=on
  echo Qwen verifier enabled: runs last and corrects the JSON. Loading takes about 15 s.
)

if not defined PORT set PORT=8000
start "" /min cmd /c "timeout /t 4 >nul & start http://localhost:%PORT%"
venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port %PORT%
goto :eof

:fail
echo.
echo Setup failed. Check that Python 3.9 or newer is installed and on PATH.
pause
