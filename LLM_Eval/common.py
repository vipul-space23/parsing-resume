"""Shared paths, field list and helpers for the LLM_Eval scripts."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Testing_OCR"))

import review_app as ra                         # noqa: E402  same fields / files as the review dashboard

CACHE_DIR = HERE / "cache"
PARSER_CACHE = CACHE_DIR / "parser_cache.json"  # service 1: our parser output, compact
HUMAN_CACHE = CACHE_DIR / "human_cache.json"    # service 2: human review, as 0/1
HUMAN_FILE = ROOT / "Testing_OCR" / "evaluations.json"
RESULTS_FILE = HERE / "llm_evaluations.json"    # LLM review
EXCEL_FILE = HERE / "evaluation_report.xlsx"
JSON_DIR = Path(ra.CFG["json_dir"])

FIELDS = ra.FIELDS
ALL_KEYS = ra.FIELD_KEYS
LLM_KEYS = [k for k in ALL_KEYS if k != "user_id"]    # user_id is the file name: nothing to check
LABEL = {f["key"]: f["label"] for f in FIELDS}


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:20]


def sha_obj(o: Any) -> str:
    return sha_bytes(json.dumps(o, sort_keys=True, ensure_ascii=False).encode())


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:20]
