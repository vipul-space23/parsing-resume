"""
HTTP service for the resume parser (FastAPI).

    GET  /            web interface (ui/index.html)
    GET  /health      liveness + which optional features are active
    POST /parse       multipart form, field "file"  ->  parsed resume as JSON, plus an
                      "insights" block (statistics, completeness score, suggestions)
                      ?llm=0 skips the LLM refinement for that request
                      ?ner=0 skips the NER refinement for that request
                      ?line=0 skips the line model (MiniLM + BiLSTM) for that request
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

import json
import logging
import os
import re
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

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
_gliner = None                        # gliner_refiner.GLiNERRefiner (GLiNER and / or JobBERT)
_gliner_errors: dict = {}
_line = None                          # line_model.LineRefiner when CV_LINE_MODEL=on
_line_error: Optional[str] = None
_verifier = None                      # qwen_verifier.VerifierRefiner when CV_VERIFY=on
_verifier_error: Optional[str] = None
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


def _load_gliner() -> None:
    """GLiNER and JobBERT, once at start-up (CV_GLINER=on, CV_JOBBERT=on). They run after NER."""
    global _gliner, _gliner_errors
    try:
        from gliner_refiner import models_from_env
        _gliner, _gliner_errors = models_from_env()
    except Exception as exc:  # noqa: BLE001 - the service still works without the models
        _gliner_errors = {"gliner": str(exc)}
        logger.warning("GLiNER / JobBERT disabled: %s", exc)


def _load_line_model() -> None:
    """Load the MiniLM + BiLSTM line model once at start-up (CV_LINE_MODEL=on). Runs after NER."""
    global _line, _line_error
    try:
        from line_model import line_model_from_env
        _line = line_model_from_env()
        if _line is not None:
            logger.info("Line model enabled: %s", _line.model.name)
    except Exception as exc:  # noqa: BLE001 - the service still works without the model
        _line_error = str(exc)
        logger.error("Line model disabled: %s", exc)


def _load_verifier() -> None:
    """Load the Qwen verifier once at start-up (CV_VERIFY=on). It runs after NER."""
    global _verifier, _verifier_error
    try:
        from qwen_verifier import verifier_from_env
        _verifier = verifier_from_env()
        if _verifier is not None:
            logger.info("Qwen verifier enabled: %s on %s", _verifier.model.name, _verifier.model.device)
    except Exception as exc:  # noqa: BLE001 - the service still works without the model
        _verifier_error = str(exc)
        logger.error("Qwen verifier disabled: %s", exc)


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
    _load_gliner()
    _load_line_model()
    _load_llm()
    _load_verifier()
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
        "gliner": _gliner.model.name if _gliner and _gliner.model else None,
        "gliner_error": _gliner_errors.get("gliner"),
        "jobbert": _gliner.validator.name if _gliner and _gliner.validator else None,
        "jobbert_error": _gliner_errors.get("jobbert"),
        "line_model": _line.model.name if _line else None,
        "line_model_error": _line_error,
        "verifier": _verifier.model.name if _verifier else None,
        "verifier_error": _verifier_error,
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


@app.post("/preview")
def preview(file: Optional[UploadFile] = File(None, description="A Word file (.docx)")):
    """The Word file as a web page (docx_preview.py, python-docx). Nothing is stored."""
    if file is None or not file.filename:
        return _error(400, "Send the resume as multipart form field 'file'.")
    if Path(file.filename).suffix.lower() != ".docx":
        return _error(415, "Only .docx files have a web preview.")
    tmp = _save_upload(file, ".docx")
    if tmp is None:
        return _error(413, "File too large.")
    try:
        import docx_preview
        return HTMLResponse(docx_preview.to_html(tmp), headers={
            "Content-Security-Policy": "default-src 'none'; img-src data:; style-src 'unsafe-inline'; sandbox allow-popups"})
    except Exception as exc:  # noqa: BLE001 - the UI shows the plain text instead
        logger.warning("preview failed for %s: %s", file.filename, exc)
        return _error(422, "This Word file cannot be shown.")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


# A plain `def` endpoint: FastAPI runs it in its thread pool, so the CPU-bound parsing
# does not block the event loop and several requests can be parsed at once.
@app.post("/parse")
def parse(
    file: Optional[UploadFile] = File(None, description="The resume file"),
    llm: str = Query("1", description="0 skips the LLM refinement for this request"),
    ner: str = Query("1", description="0 skips the NER refinement for this request"),
    gliner: str = Query("1", description="0 skips GLiNER and JobBERT for this request"),
    line: str = Query("1", description="0 skips the line model (MiniLM + BiLSTM) for this request"),
    extractor: Optional[str] = Query(None, description="auto, native or docling"),
    verify: str = Query("1", description="0 skips the Qwen verifier for this request"),
    trace: str = Query("0", description="1 adds every step's output in metadata.trace"),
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
    use_gliner = _gliner is not None and gliner.lower() not in ("0", "false", "no")
    use_line = _line is not None and line.lower() not in ("0", "false", "no")
    use_verify = _verifier is not None and verify.lower() not in ("0", "false", "no")
    refiners = ([_ner] if use_ner else []) + ([_gliner] if use_gliner else []) + ([_line] if use_line else []) \
        + ([_refined.refiner] if use_llm else []) \
        + ([_verifier] if use_verify else [])
    parser = cvparsing.ResumeParser(refiners or None)     # cheap: only holds references
    parser.trace = trace.lower() in ("1", "true", "yes")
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
    if parser.trace:
        _save_debug(result)
    return result


DEBUG_DIR = Path(__file__).resolve().parent / "debug"


def _save_debug(result: dict) -> None:
    """Traced uploads are also written to debug/<file>_<time>.json (gitignored; delete freely)."""
    try:
        DEBUG_DIR.mkdir(exist_ok=True)
        stem = re.sub(r"[^\w.-]+", "_", Path(result["metadata"].get("source") or "upload").stem)[:60]
        path = DEBUG_DIR / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        result["metadata"]["debug_file"] = str(path)
    except Exception as exc:  # noqa: BLE001 - debugging only
        logger.warning("debug save failed: %s", exc)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
