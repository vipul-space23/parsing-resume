"""
Optional NER refinement on top of cvparsing.py
==============================================

A small token-classification model, ``oksomu/resume-ner`` (DistilBERT, ONNX
export, Apache-2.0), tags words of the resume as NAME, EMAIL, PHONE, LOCATION,
COMPANY, TITLE, DATE, DEGREE, FIELD, INSTITUTION, SKILL, CERT or LANGUAGE.

The rule-based parser stays in charge. The model only fills fields the rules
left empty; it never overwrites a value the rules found. Every value is a span
cut out of the resume text, so nothing can be invented. No language model,
no text generation, no torch: onnxruntime + tokenizers only.

Install: ``pip install -r requirements-ner.txt``. The model (~260 MB, or ~65 MB
quantized) downloads from Hugging Face on first use and is cached.

Configuration (environment variables, all optional)
---------------------------------------------------
CV_NER            off | on                  (default: off)
CV_NER_MODEL      Hugging Face repo id or a local folder with config.json,
                  tokenizer.json and onnx/model.onnx  (default: oksomu/resume-ner)
CV_NER_QUANTIZED  1 to use onnx/model_quantized.onnx (smaller, slightly less exact)
CV_NER_MIN_SCORE  minimum confidence for a span, 0-1  (default: 0.80)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cvparsing.ner")

DEFAULT_MODEL = "oksomu/resume-ner"
_WIN = 510                    # 512 positions minus [CLS] and [SEP]
_STRIDE = 384                 # windows overlap by 126 tokens
_EDGE = (_WIN - _STRIDE) // 2

_JUNK = {"city", "state", "city state", "company name", "current", "present", "n a", "na"}


def _fold(s: str) -> str:
    return re.sub(r"[^a-z0-9+#]+", " ", s.lower()).strip()


def _clean_span(s: str) -> str:
    """'Pandas,' -> 'Pandas', 'Flask)' -> 'Flask', '(MySQL' -> 'MySQL'; keeps 'B.S.', 'C++'."""
    s = re.sub(r"\s+", " ", s).strip(" \t,;:|/•·-")
    if s.endswith(")") and "(" not in s:
        s = s[:-1]
    if s.startswith("(") and ")" not in s:
        s = s[1:]
    if s.endswith(".") and s.count(".") == 1:
        s = s[:-1]
    return s.strip(" ,;:")


def _part_of_phrase(text: str, start: int, end: int) -> bool:
    """True when a capitalised word touches the span with only a space between: the span
    is then a piece of a longer name ("Customer" of "Customer Segmentation", "Quality
    Prediction" of "Wine Quality Prediction"). "Skilled in React.js" is not."""
    after = re.match(r" ([A-Za-z]\w*)", text[end:end + 40])
    before = re.search(r"(\w+) $", text[max(0, start - 40):start])
    return bool((after and after.group(1)[0].isupper())
                or (before and before.group(1)[0].isupper()))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class NERModel:
    """The ONNX token classifier plus its tokenizer, loaded once."""

    def __init__(self, model: str = DEFAULT_MODEL, quantized: bool = False) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        onnx_file = "onnx/model_quantized.onnx" if quantized else "onnx/model.onnx"
        if os.path.isdir(model):
            path = lambda f: os.path.join(model, *f.split("/"))   # noqa: E731
        else:
            from huggingface_hub import hf_hub_download
            path = lambda f: hf_hub_download(model, f)            # noqa: E731

        self.name = model + (" (int8)" if quantized else "")
        self._np = np
        with open(path("config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.id2label = {int(k): v for k, v in cfg["id2label"].items()}
        self.tok = Tokenizer.from_file(path("tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        self.cls, self.sep = self.tok.token_to_id("[CLS]"), self.tok.token_to_id("[SEP]")
        self.sess = ort.InferenceSession(path(onnx_file), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def _token_labels(self, ids: List[int]):
        """Label and confidence per token, sliding a 512-token window over long text."""
        np = self._np
        labels: List[Optional[str]] = [None] * len(ids)
        scores = [0.0] * len(ids)
        start = 0
        while start < len(ids):
            chunk = ids[start:start + _WIN]
            inp = np.array([[self.cls] + chunk + [self.sep]], dtype=np.int64)
            feed = {"input_ids": inp, "attention_mask": np.ones_like(inp)}
            logits = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0][0][1:-1]
            ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs = ex / ex.sum(axis=-1, keepdims=True)
            for j, row in enumerate(probs):
                k = start + j
                # in the overlap, trust the window where the token has more context
                if labels[k] is None or j >= _EDGE:
                    best = int(row.argmax())
                    labels[k], scores[k] = self.id2label[best], float(row[best])
            if start + _WIN >= len(ids):
                break
            start += _STRIDE
        return labels, scores

    def entities(self, text: str) -> List[Dict[str, Any]]:
        """[{label, text, start, end, score}] - spans never cross a line break."""
        if not text.strip():
            return []
        enc = self.tok.encode(text, add_special_tokens=False)
        if not enc.ids:
            return []
        labels, scores = self._token_labels(enc.ids)
        out: List[Dict[str, Any]] = []
        cur: Optional[Dict[str, Any]] = None
        prev_word = None
        for (s, e), word, lab, sc in zip(enc.offsets, enc.word_ids, labels, scores):
            if word is not None and word == prev_word and cur is not None:
                cur["end"], cur["_s"] = e, cur["_s"] + [sc]     # rest of a split word
                continue
            prev_word = word
            if lab == "O":
                cur = None
                continue
            bio, kind = lab.split("-", 1)
            if cur and cur["label"] == kind and bio == "I" and "\n" not in text[cur["end"]:s]:
                cur["end"], cur["_s"] = e, cur["_s"] + [sc]
            else:
                cur = {"label": kind, "start": s, "end": e, "_s": [sc]}
                out.append(cur)
        # the model sometimes opens a new span mid-name ("Cadence PCB" + "Viewer"): join
        # same-label spans separated by a single space
        merged: List[Dict[str, Any]] = []
        for ent in out:
            prev = merged[-1] if merged else None
            if (prev and prev["label"] == ent["label"] and text[prev["end"]:ent["start"]] == " "
                    and text[prev["end"] - 1].isalnum() and text[ent["start"]].isalnum()):
                prev["end"], prev["_s"] = ent["end"], prev["_s"] + ent["_s"]
            else:
                merged.append(ent)
        result = []
        for ent in merged:
            s, e = ent["start"], ent["end"]
            if (s > 0 and text[s - 1].isalnum()) or (e < len(text) and text[e].isalnum()):
                continue                     # a piece of a longer word (".js" of "Next.js")
            value = _clean_span(text[s:e])
            if len(value) < 2 or not re.search(r"[A-Za-z0-9]", value) or _fold(value) in _JUNK:
                continue
            result.append({"label": ent["label"], "text": value, "start": ent["start"],
                           "end": ent["end"], "score": round(sum(ent["_s"]) / len(ent["_s"]), 3)})
        return result


# ---------------------------------------------------------------------------
# Refiner
# ---------------------------------------------------------------------------
class NERRefiner:
    """Fills empty fields of a parsed resume from NER spans, in place."""

    kind = "ner"                             # used in the warning if refinement fails

    def __init__(self, model: NERModel, min_score: float = 0.80) -> None:
        self.model = model
        self.backend = model                 # app.py / UI read refiner.backend.name
        self.min_score = min_score

    def _best(self, ents: List[Dict[str, Any]], label: str, max_words: int = 9) -> Optional[str]:
        for e in ents:
            if e["label"] == label and e["score"] >= self.min_score \
                    and len(e["text"].split()) <= max_words:
                return e["text"]
        return None

    def refine(self, result: Dict[str, Any]) -> None:
        from cvparsing import _clean_skill, parse_location

        started = time.time()
        filled: List[str] = []
        text = result.get("_text") or ""
        ents = self.model.entities(text)
        top = max(400, len(text) // 4)       # header zone: where name / contacts / location live
        ok = [e for e in ents if e["score"] >= self.min_score]

        # --- basic info ------------------------------------------------------
        basic = result["basic_info"]
        if not basic.get("name"):
            for e in ok:
                words = e["text"].split()
                if (e["label"] == "NAME" and e["start"] < top and 2 <= len(words) <= 5
                        and not re.search(r"\d", e["text"])
                        and sum(len(w) == 1 for w in words) * 2 < len(words)):
                    basic["name"] = e["text"]
                    filled.append("basic_info.name")
                    break
        contacts = basic["contacts"]
        if not contacts.get("email"):
            emails = [e["text"] for e in ok if e["label"] == "EMAIL" and "@" in e["text"]]
            if emails:
                contacts["email"] = list(dict.fromkeys(emails))[:3]
                filled.append("contacts.email")
        if not contacts.get("phone"):
            phones = [e["text"] for e in ok if e["label"] == "PHONE"
                      and len(re.sub(r"\D", "", e["text"])) >= 7]
            if phones:
                contacts["phone"] = list(dict.fromkeys(phones))[:3]
                filled.append("contacts.phone")
        loc = basic.get("location") or {}
        if not loc.get("raw"):
            for e in ok:
                if e["label"] == "LOCATION" and e["start"] < top:
                    parsed = parse_location(e["text"], allow_single=True) or {"raw": e["text"]}
                    basic["location"] = {**{"raw": None, "city": None, "region": None,
                                            "country": None, "postal_code": None,
                                            "is_remote": False}, **loc, **parsed}
                    filled.append("basic_info.location")
                    break

        # --- entries: each entry's own text is tagged separately --------------
        for key in ("experience", "volunteer", "activities"):
            for i, entry in enumerate(result.get(key, [])):
                raw = entry.get("_raw")
                if not raw or (entry.get("title") and entry.get("company")):
                    continue
                local = self.model.entities(raw)
                title, company = self._best(local, "TITLE"), self._best(local, "COMPANY")
                if title and company and _fold(title) == _fold(company):
                    continue
                # a place is not an employer ("Chicago" under the job header)
                if company and (parse_location(company, allow_single=True)
                                or (entry.get("location")
                                    and _fold(company) in _fold(entry["location"]))):
                    company = None
                # the rules left "Cook County Sheriff - Correctional Officer" whole as the
                # title: when the model calls one side the company or the title, split there
                cur = entry.get("title") or ""
                if cur and not entry.get("company") and (company or title):
                    pieces = [p for p in (x.strip(" ,|") for x in re.split(
                        r"\s+[-–—|]\s+|\s+at\s+|\s*,\s+(?=[A-Z])", cur)) if p]
                    if len(pieces) == 2:
                        a, b = pieces
                        split = None
                        if company and _fold(company) in (_fold(a), _fold(b)):
                            split = (b, a) if _fold(company) == _fold(a) else (a, b)
                        elif title and _fold(title) in (_fold(a), _fold(b)):
                            split = (a, b) if _fold(title) == _fold(a) else (b, a)
                        if split:
                            entry["title"], entry["company"] = split
                            filled += [f"{key}[{i}].company", f"{key}[{i}].title (split)"]
                            continue
                if title and not entry.get("title") and _fold(title) != _fold(entry.get("company") or ""):
                    entry["title"] = title
                    filled.append(f"{key}[{i}].title")
                if company and not entry.get("company") and _fold(company) != _fold(entry.get("title") or ""):
                    entry["company"] = company
                    filled.append(f"{key}[{i}].company")

        for i, entry in enumerate(result.get("education", [])):
            raw = entry.get("_raw")
            missing = [k for k in ("institution", "degree", "field_of_study") if not entry.get(k)]
            if not raw or not missing:
                continue
            local = self.model.entities(raw)
            taken = {_fold(entry.get(k) or "") for k in ("institution", "degree", "field_of_study")}
            for key, label in (("institution", "INSTITUTION"), ("degree", "DEGREE"),
                               ("field_of_study", "FIELD")):
                value = self._best(local, label, max_words=12) if key in missing else None
                if value and _fold(value) not in taken:
                    entry[key] = value
                    taken.add(_fold(value))
                    filled.append(f"education[{i}].{key}")

        # --- skills: add ones mentioned anywhere but not listed --------------
        skills = result["skills"]
        known = {_fold(s) for s in skills.get("flat", [])}
        added: List[str] = []
        for e in ents:
            if e["label"] != "SKILL" or e["score"] < max(self.min_score, 0.90):
                continue
            if _part_of_phrase(text, e["start"], e["end"]):
                continue                     # "Customer" of "Customer Segmentation"
            s = _clean_skill(e["text"].rsplit(": ", 1)[-1])     # "Frontend: HTML" -> "HTML"
            if s and _fold(s) and _fold(s) not in known and len(s.split()) <= 4:
                known.add(_fold(s))
                added.append(s)
        if added:
            skills.setdefault("flat", []).extend(added)
            skills.setdefault("structured", {}).setdefault("Detected (NER)", []).extend(added)
            filled.append(f"skills (+{len(added)})")

        # --- certifications / languages, only when the rules found none -------
        if not result.get("certifications"):
            certs = list(dict.fromkeys(e["text"] for e in ok if e["label"] == "CERT"))
            if certs:
                result["certifications"] = [{"name": c, "issuer": None, "date": None} for c in certs]
                filled.append(f"certifications (+{len(certs)})")
        if not result.get("languages"):
            langs = list(dict.fromkeys(e["text"].title() for e in ok if e["label"] == "LANGUAGE"
                                       and len(e["text"].split()) <= 2))
            if langs:
                result["languages"] = [{"language": l, "proficiency": None} for l in langs]
                filled.append(f"languages (+{len(langs)})")

        counts: Dict[str, int] = {}
        for e in ents:
            counts[e["label"]] = counts.get(e["label"], 0) + 1
        result["metadata"]["ner"] = {"model": self.model.name, "entities": counts,
                                     "fields_filled": filled,
                                     "seconds": round(time.time() - started, 2)}


def ner_from_env() -> Optional[NERRefiner]:
    """Build the NER refiner the environment asks for, or None when it is switched off."""
    if os.environ.get("CV_NER", "off").strip().lower() not in ("1", "on", "true", "yes"):
        return None
    model = NERModel(os.environ.get("CV_NER_MODEL") or DEFAULT_MODEL,
                     quantized=os.environ.get("CV_NER_QUANTIZED", "0") in ("1", "true", "yes"))
    return NERRefiner(model, float(os.environ.get("CV_NER_MIN_SCORE", "0.80")))
