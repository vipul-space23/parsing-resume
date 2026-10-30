"""
HTTP service for the resume parser.

    GET  /            web interface (ui/index.html)
    GET  /health      liveness + which optional features are active
    POST /parse       multipart form, field "file"  ->  parsed resume as JSON, plus an
                      "insights" block (statistics, completeness score, suggestions)
                      ?llm=0 skips the LLM refinement for that request

Run (development):   python app.py
Run (production):    waitress-serve --listen=0.0.0.0:8000 app:app

Environment: PORT (default 8000), MAX_UPLOAD_MB (default 10), and the CV_LLM_*
variables documented in llm_refiner.py.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

import cvparsing
from cv_insights import analyze
from llm_refiner import refiner_from_env

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("cvparsing.app")

ALLOWED = {".pdf", ".docx", ".doc", ".txt", ".md", ".rtf", ".odt", ".html", ".htm",
           ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024

_plain = cvparsing.ResumeParser()
_refined = None
_llm_error = None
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


_load_llm()

UI_DIR = Path(__file__).resolve().parent / "ui"


@app.get("/")
def index():
    return send_from_directory(UI_DIR, "index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", parser_version=cvparsing.PARSER_VERSION,
                   llm=_refined.refiner.backend.name if _refined else None, llm_error=_llm_error)


@app.post("/parse")
def parse():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify(error="Send the resume as multipart form field 'file'."), 400
    ext = Path(upload.filename).suffix.lower()
    if ext not in ALLOWED:
        return jsonify(error=f"Unsupported file type {ext or '(none)'}.",
                       supported=sorted(ALLOWED)), 415
    use_llm = _refined is not None and request.args.get("llm", "1") not in ("0", "false", "no")
    fd, tmp = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    started = time.time()
    try:
        upload.save(tmp)
        if use_llm:
            with _llm_lock:
                result = _refined.parse(tmp)
        else:
            result = _plain.parse(tmp)
    except ValueError as exc:                 # unreadable / empty / scanned without OCR
        return jsonify(error=str(exc)), 422
    except Exception:  # noqa: BLE001
        logger.exception("parse failed for %s", upload.filename)
        return jsonify(error="The file could not be parsed."), 500
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    result["metadata"]["source"] = Path(upload.filename).name
    result["insights"] = analyze(result)
    result["metadata"]["seconds"] = round(time.time() - started, 2)
    return jsonify(result)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
