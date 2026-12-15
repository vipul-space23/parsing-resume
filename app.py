"""
HTTP service for the resume parser (FastAPI).

    GET  /            web interface (ui/index.html)
    GET  /health      liveness + which optional features are active
    POST /parse       multipart form, field "file"  ->  parsed resume as JSON, plus an
                      "insights" block (statistics, completeness score, suggestions)
                      ?llm=0 skips the LLM refinement for that request
                      ?ner=0 skips the NER refinement for that request
                      ?extractor=auto|native|docling overrides CV_EXTRACTOR for that request
    GET  /docs        interactive API documentation (Swagger UI)

Run (development):   python app.py
Run (production):    uvicorn app:app --host 0.0.0.0 --port 8000

Environment: PORT (default 8000), MAX_UPLOAD_MB (default 10), CV_DOCLING_PRELOAD (1 loads
the Docling models at start-up), the CV_NER* variables documented in ner_refiner.py, the
CV_LLM_* variables documented in llm_refiner.py and
the CV_EXTRACTOR / CV_DOCLING_* variables documented in docling_extractor.py.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse

import cvparsing
import docling_extractor
from cv_insights import analyze
from llm_refiner import refiner_from_env

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("cvparsing.app")

ALLOWED = {".pdf", ".docx", ".doc", ".txt", ".md", ".rtf", ".odt", ".html", ".htm",
           ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024
UI_DIR = Path(__file__).resolve().parent / "ui"

_refined: Optional[cvparsing.ResumeParser] = None
_llm_error: Optional[str] = None
_ner = None                           # ner_refiner.NERRefiner when CV_NER=on
_ner_error: Optional[str] = None
_docling_error: Optional[str] = None
_llm_lock = threading.Lock()          # one generation at a time: the model is not re-entrant


def _load_llm() -> None:
    """Load the model once at start-up so the first request is not slow."""
    global _refined, _llm_error
    try:
        refiner = refiner_from_env()
        if refiner is not None:
            _refined = cvparsing.ResumeParser(refiner)
            logger.info("LLM refinement enabled: %s", refiner.backend.name)
    except Exception as exc:  # noqa: BLE001 - the service still works without the model
        _llm_error = str(exc)
        logger.error("LLM refinement disabled: %s", exc)


def _load_ner() -> None:
    """Load the NER model once at start-up (CV_NER=on). onnxruntime sessions are thread-safe."""
    global _ner, _ner_error
    try:
        from ner_refiner import ner_from_env
        _ner = ner_from_env()
        if _ner is not None:
            logger.info("NER refinement enabled: %s", _ner.model.name)
    except Exception as exc:  # noqa: BLE001 - the service still works without the model
        _ner_error = str(exc)
        logger.error("NER refinement disabled: %s", exc)


def _load_docling() -> None:
    global _docling_error
    if not docling_extractor.available():
        return
    if os.environ.get("CV_DOCLING_PRELOAD", "0") in ("1", "true", "yes"):
        _docling_error = docling_extractor.warm_up()
        if _docling_error:
            logger.error("Docling unavailable: %s", _docling_error)
        else:
            logger.info("Docling models loaded")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_ner()
    _load_llm()
    _load_docling()
    yield


app = FastAPI(title="Resume Parser", version=cvparsing.PARSER_VERSION, lifespan=lifespan)


def _error(status: int, message: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message, **extra})


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(UI_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "parser_version": cvparsing.PARSER_VERSION,
        "llm": _refined.refiner.backend.name if _refined else None,
        "llm_error": _llm_error,
        "ner": _ner.model.name if _ner else None,
        "ner_error": _ner_error,
        "extractor": docling_extractor.mode(),
        "docling": docling_extractor.available(),
        "docling_error": _docling_error,
    }


def _save_upload(upload: UploadFile, ext: str) -> Optional[str]:
    """Copy the upload to a temporary file; None if it is larger than MAX_BYTES."""
    fd, tmp = tempfile.mkstemp(suffix=ext)
    size = 0
    with os.fdopen(fd, "wb") as out:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_BYTES:
                break
            out.write(chunk)
    if size > MAX_BYTES:
        os.remove(tmp)
        return None
    return tmp


# A plain `def` endpoint: FastAPI runs it in its thread pool, so the CPU-bound parsing
# does not block the event loop and several requests can be parsed at once.
@app.post("/parse")
def parse(
    file: Optional[UploadFile] = File(None, description="The resume file"),
    llm: str = Query("1", description="0 skips the LLM refinement for this request"),
    ner: str = Query("1", description="0 skips the NER refinement for this request"),
    extractor: Optional[str] = Query(None, description="auto, native or docling"),
    user_id: Optional[str] = Query(None, description="Stored as user_id; default: file name without extension"),
):
    if file is None or not file.filename:
        return _error(400, "Send the resume as multipart form field 'file'.")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED:
        return _error(415, f"Unsupported file type {ext or '(none)'}.", supported=sorted(ALLOWED))
    if extractor is not None and extractor.lower() not in ("auto", "native", "docling"):
        return _error(400, "extractor must be auto, native or docling.")
    use_llm = _refined is not None and llm.lower() not in ("0", "false", "no")
    use_ner = _ner is not None and ner.lower() not in ("0", "false", "no")
    refiners = ([_ner] if use_ner else []) + ([_refined.refiner] if use_llm else [])
    parser = cvparsing.ResumeParser(refiners or None)     # cheap: only holds references
    started = time.time()
    tmp = _save_upload(file, ext)
    if tmp is None:
        return _error(413, "File too large.")
    try:
        if use_llm:
            with _llm_lock:
                result = parser.parse(tmp, extractor)
        else:
            result = parser.parse(tmp, extractor)
    except ValueError as exc:                 # unreadable / empty / scanned without OCR
        return _error(422, str(exc))
    except Exception:  # noqa: BLE001
        logger.exception("parse failed for %s", file.filename)
        return _error(500, "The file could not be parsed.")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    result["metadata"]["source"] = Path(file.filename).name
    # the parser saw a temp file: take the id from the real upload name (or the query)
    result["user_id"] = (user_id or "").strip() or Path(file.filename).stem
    result["insights"] = analyze(result)
    result["metadata"]["seconds"] = round(time.time() - started, 2)
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
