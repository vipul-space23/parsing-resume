"""Is this phrase a job title? JobBERT-v2 compares it with a list of real job titles.

Model: TechWolf/JobBERT-v2 (MIT), loaded with sentence-transformers from a local folder.
Title list: "Job Titles" of the O*NET 31.1 Database by the U.S. Department of Labor,
Employment and Training Administration (USDOL/ETA), used under the CC BY 4.0 license
(https://creativecommons.org/licenses/by/4.0/). O*NET(R) is a trademark of USDOL/ETA. The list
is modified here: cleaned, without duplicates, and with our own titles added
(job_titles_extra.txt). USDOL/ETA has not approved, endorsed, or tested these modifications.

The list is embedded once and kept on disk; a changed list or model rebuilds it. All
settings are in model_config.json ("jobbert").

It answers only "does this read like a job title". It cannot tell WHOSE title it is:
"Finance Manager" in "reported to the Finance Manager" is a perfect title. The rules decide that.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("cvparsing.jobbert")

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "model_config.json"


def load_config(name: str) -> Dict[str, Any]:
    """One block of model_config.json ("jobbert")."""
    with open(CONFIG, encoding="utf-8") as fh:
        return json.load(fh)[name]


def _clean(title: str) -> str:
    """'Business Development Officer (BD Officer)' -> 'Business Development Officer'."""
    return re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", title or "")).strip(" ,;-")


def load_titles(titles_csv: Path, extra: Optional[Path]) -> List[str]:
    """The O*NET titles plus our own, cleaned, each once (upper / lower case ignored)."""
    if not titles_csv.exists():
        raise FileNotFoundError(f"job-title list not found: {titles_csv}")
    raw: List[str] = []
    with open(titles_csv, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            raw += [row.get("Job Title") or "", row.get("Short Title") or ""]
    if extra and extra.exists():
        raw += [l for l in extra.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    seen: Dict[str, str] = {}
    for title in map(_clean, raw):
        if len(title) >= 2 and title.lower() != "n/a":
            seen.setdefault(title.lower(), title)
    if not seen:
        raise ValueError(f"no titles in {titles_csv}: is there a 'Job Title' column?")
    return list(seen.values())


class TitleValidator:
    """Load once (start-up), then ``check`` / ``check_many`` for every candidate."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = config or load_config("jobbert")
        model_dir = ROOT / self.cfg["model_dir"]
        if not (model_dir / "modules.json").exists():
            raise FileNotFoundError(f"JobBERT not found in {model_dir}")
        from sentence_transformers import SentenceTransformer

        self.name = "TechWolf/JobBERT-v2"
        self.strong, self.weak = float(self.cfg["strong"]), float(self.cfg["weak"])
        self.titles = load_titles(ROOT / self.cfg["titles_csv"], ROOT / self.cfg["extra_titles"])
        self._exact = {t.lower(): i for i, t in enumerate(self.titles)}
        self.model = SentenceTransformer(str(model_dir))
        self.matrix = self._title_matrix(model_dir)
        self._cache: Dict[str, Dict[str, Any]] = {}

    def _encode(self, texts: List[str], progress: bool = False) -> np.ndarray:
        # no ``task``: JobBERT's first route ("anchor" = job titles) is the default one
        out = self.model.encode(texts, batch_size=int(self.cfg["batch_size"]), show_progress_bar=progress,
                                convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(out, dtype=np.float32)

    def _title_matrix(self, model_dir: Path) -> np.ndarray:
        """Embeddings of the list, from disk when the list and the model are unchanged."""
        weights = model_dir / "model.safetensors"
        size = weights.stat().st_size if weights.exists() else 0
        key = hashlib.sha256(f"{self.name}|{size}\n".encode() + "\n".join(self.titles).encode("utf-8"))
        folder = ROOT / self.cfg["cache_dir"]
        path = folder / f"embeddings_{key.hexdigest()[:16]}.npy"
        if path.exists():
            try:
                matrix = np.load(path, mmap_mode="r", allow_pickle=False)
                if matrix.shape[0] == len(self.titles):
                    return matrix
            except (OSError, ValueError) as exc:
                logger.warning("title embeddings unreadable, building them again: %s", exc)
        logger.info("Embedding %d job titles (only once, several minutes on a CPU)", len(self.titles))
        started = time.time()
        matrix = self._encode(self.titles, progress=True)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"{path.stem}.{os.getpid()}.tmp.npy"       # never a half-written cache
        np.save(tmp, matrix, allow_pickle=False)
        os.replace(tmp, path)
        logger.info("Saved %s in %.0f s", path.name, time.time() - started)
        return matrix

    def check_many(self, phrases: List[str]) -> List[Dict[str, Any]]:
        """Per phrase: {text, vote, score, match}. ``match`` = the closest listed title; vote =
        strong | unsure (needs a title word or a model label) | weak (see model_config.json)."""
        clean = [_clean(p) for p in phrases]
        res: Dict[str, Dict[str, Any]] = {}                           # own dict: requests run in parallel
        todo = []
        for c in dict.fromkeys(clean):
            known = self._cache.get(c)
            if known is not None:
                res[c] = known
                continue
            if not re.search(r"[A-Za-z]{2}", c) or len(c.split()) > int(self.cfg["max_words"]):
                res[c] = {"score": 0.0, "match": None}        # a sentence is never a title
            elif c.lower() in self._exact:
                res[c] = {"score": 1.0, "match": self.titles[self._exact[c.lower()]]}
            else:
                todo.append(c)
        if todo:
            sims = self._encode(todo) @ self.matrix.T
            for c, row in zip(todo, sims):
                i = int(row.argmax())
                res[c] = {"score": round(float(row[i]), 3), "match": self.titles[i]}
        if len(self._cache) > 20000:                                  # a long-running server
            self._cache = {}
        self._cache.update(res)
        return [{"text": p, "vote": self._vote(res[c]["score"]), **res[c]} for p, c in zip(phrases, clean)]

    def _vote(self, score: float) -> str:
        return "strong" if score >= self.strong else "weak" if score < self.weak else "unsure"

    def check(self, phrase: str) -> Dict[str, Any]:
        return self.check_many([phrase])[0]


class Judge:
    """JobBERT for one resume: remembers what was asked (shown in the UI). An error switches it
    off for this resume and the rules go on."""

    def __init__(self, validator: Any) -> None:
        self.validator = validator
        self.asked: Dict[str, Dict[str, Any]] = {}
        self.error: Optional[str] = None

    def check(self, phrase: Optional[str]) -> Optional[Dict[str, Any]]:
        if not phrase or self.error:
            return None
        if phrase not in self.asked:
            try:
                self.asked[phrase] = self.validator.check(phrase)
            except Exception as exc:  # noqa: BLE001 - never breaks a parse
                self.error = str(exc)
                logger.warning("JobBERT failed: %s", exc)
                return None
        return self.asked[phrase]

    def vote(self, phrase: Optional[str]) -> Optional[str]:
        seen = self.check(phrase)
        return seen["vote"] if seen else None

    def report(self) -> Dict[str, Any]:
        v = self.validator
        return {"model": getattr(v, "name", "jobbert"), "strong": getattr(v, "strong", None),
                "weak": getattr(v, "weak", None), "checks": list(self.asked.values()), "error": self.error}
