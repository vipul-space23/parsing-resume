"""
NER refinement on top of cvparsing.py: run on every resume, compare, resolve
============================================================================

A small token-classification model, ``oksomu/resume-ner`` (DistilBERT, ONNX
export, Apache-2.0), tags words of the resume as NAME, EMAIL, PHONE, LOCATION,
COMPANY, TITLE, DATE, DEGREE, FIELD, INSTITUTION, SKILL, CERT or LANGUAGE.

NER runs on every resume (the whole text, plus each job / degree header on its
own) and every supported field is compared with the rule-based value:

  A both agree       -> keep the value
  B rules only       -> keep the rule value (flagged for review if it fails validation)
  C NER only         -> use the NER value if it passes field validation
  D they disagree    -> the better-supported value; NER confidence alone never decides.
                        Evidence: field validation (a company is not a place, a title is
                        not a responsibility, a date parses), the field's word lists,
                        whether one value is a cleaner / fuller form of the other.
                        Unclear -> rule value kept and the field flagged for review.

Every decision goes to ``metadata.ner.comparison`` (rule value, NER value, NER
confidence, selected value, reason, original text and position); all NER spans go
to ``metadata.ner.predictions``. Every value is a span cut out of the resume text,
so nothing can be invented. No language model, no text generation, no torch:
onnxruntime + tokenizers only.

Install: ``pip install -r requirements-ner.txt``. The model (~260 MB, or ~65 MB
quantized) downloads from Hugging Face on first use and is cached.

Configuration (environment variables, all optional)
---------------------------------------------------
CV_NER              off | on                  (default: off)
CV_NER_MODEL        Hugging Face repo id or a local folder with config.json,
                    tokenizer.json and onnx/model.onnx  (default: oksomu/resume-ner)
CV_NER_QUANTIZED    1 to use onnx/model_quantized.onnx (smaller, slightly less exact)
CV_NER_MIN_SCORE    minimum confidence for a NER value to be used, 0-1  (default: 0.80)
CV_NER_STRONG_SCORE confidence for skills and for review flags, 0-1     (default: 0.90)
CV_NER_PREDICTIONS  0 to leave the raw NER spans out of metadata.ner     (default: 1)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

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
# Comparison: rule-based value vs NER prediction, field by field
# ---------------------------------------------------------------------------
# A job title / company that starts like this is a responsibility, not a name.
_DESC_START = re.compile(
    r"(?i)^(?:responsible|worked|working|managed|managing|developed|developing|handled|"
    r"handling|led|leading|created|creating|designed|designing|built|building|maintained|"
    r"maintaining|implemented|implementing|assisted|assisting|supported|supporting|involved|"
    r"coordinated|coordinating|prepared|preparing|conducted|ensured|ensuring|performed|"
    r"achieved|delivered|analy[sz]ed|analy[sz]ing|monitored|monitoring|reporting)\b")
# Words the model sometimes tags as SKILL that are not skills on their own.
_GENERIC_SKILL = {
    "management", "communication", "team", "teamwork", "leadership", "data", "design",
    "development", "testing", "support", "analysis", "research", "sales", "marketing",
    "business", "work", "project", "projects", "software", "hardware", "system", "systems",
    "tools", "technology", "technologies", "skills", "knowledge", "experience", "planning",
    "operations", "service", "services", "training", "reports", "reporting", "documentation",
    "process", "processes", "application", "applications", "programming", "computer",
    "internet", "email", "office", "client", "clients", "customer", "customers",
}
_MIN_YEAR = 1950


def _context(text: str, start: int, end: int) -> str:
    """The line of ``text`` around a span: what a reviewer needs to check the value."""
    a = text.rfind("\n", 0, start) + 1
    b = text.find("\n", end)
    return text[a:len(text) if b < 0 else b].strip()[:200]


def _contains(longer: str, shorter: str) -> bool:
    return bool(_fold(shorter)) and f" {_fold(shorter)} " in f" {_fold(longer)} "


def _rest(longer: str, shorter: str) -> str:
    """``longer`` with ``shorter`` taken out (case-insensitive), separators trimmed."""
    out = re.sub(re.escape(shorter), " ", longer, count=1, flags=re.I)
    return re.sub(r"\s+", " ", out).strip(" ,;:|/-–—()[]")


def _is_noise(extra: str) -> bool:
    """True when ``extra`` is only a date, a place, an employment type or punctuation."""
    import cvparsing as cv
    e = extra.strip(" ,;:|/-–—()[]")
    if not re.search(r"\w", e):
        return True
    if cv.is_date_only(e) or cv._DURATION_RX.fullmatch(e):
        return True
    if cv.EMPLOYMENT_RX.fullmatch(e) or cv.REMOTE_RX.fullmatch(e):
        return True
    return len(e.split()) <= 4 and cv.parse_location(e, allow_single=True) is not None


_PICK_KIND = {"NAME": "name", "LOCATION": "location", "COMPANY": "company", "TITLE": "title",
              "INSTITUTION": "institution", "DEGREE": "degree", "FIELD": "field_of_study"}


def validate(kind: str, value: Optional[str]) -> Tuple[bool, str]:
    """Field-specific check of one value -> (ok, why not)."""
    import cvparsing as cv
    v = (value or "").strip()
    if not v:
        return False, "empty"
    words = v.split()
    if kind in ("name", "title", "company", "institution", "degree", "field_of_study", "location"):
        if cv.EMAIL_RX.search(v) or cv.find_urls(v):
            return False, "contains an email or a link"
        if cv.is_date_only(v):
            return False, "is only a date"
        if kind != "location" and cv.classify_heading(v):
            return False, "is a section heading"
    if kind == "name":
        if not 2 <= len(words) <= 5:
            return False, "a name has 2-5 words"
        if re.search(r"[\d@/|]", v):
            return False, "contains digits or symbols"
        if not cv._name_shape(v):
            return False, "does not look like a person's name"
    elif kind == "title":
        if len(words) > 8:
            return False, "too long for a job title (a description?)"
        if _DESC_START.match(v) or (v.endswith(".") and len(words) > 4):
            return False, "reads like a responsibility, not a title"
        if cv.parse_location(v, allow_single=True) and not cv._title_score(v):
            return False, "is a place, not a job title"
    elif kind == "company":
        if len(words) > 10:
            return False, "too long for a company name"
        if _DESC_START.match(v) or (v.endswith(".") and len(words) > 4):
            return False, "reads like a sentence, not a company"
        if cv.parse_location(v, allow_single=True) and not cv._org_score(v):
            return False, "is a place, not a company"
        if cv.find_degree(v) and not cv.has_institution(v):
            return False, "is a degree, not a company"
    elif kind == "institution":
        if len(words) > 14:
            return False, "too long for a school name"
        if cv.find_degree(v) and not cv.has_institution(v) and len(words) <= 4:
            return False, "is a degree, not a school"
    elif kind == "degree":
        if len(words) > 14:
            return False, "too long for a degree"
        if cv.has_institution(v) and not cv.find_degree(v):
            return False, "is a school, not a degree"
    elif kind == "field_of_study":
        if len(words) > 10 or re.search(r"\d", v):
            return False, "not a field of study (too long or has digits)"
        if cv.has_institution(v):
            return False, "is a school, not a field of study"
    elif kind == "location":
        if len(words) > 10:
            return False, "too long for a location"
        if cv.parse_location(v, allow_single=True) is None:
            return False, "not a recognised place"
    return True, ""


def _evidence(kind: str, v: str) -> int:
    """How much the field's own word lists support a value (0 = none)."""
    import cvparsing as cv
    if kind == "title":
        return cv._title_score(v)
    if kind == "company":
        return cv._org_score(v)
    if kind == "institution":
        return 3 if cv.has_institution(v) else 0
    if kind == "degree":
        return 3 if cv.find_degree(v) else 0
    return 0


def _date_ok(start: Optional[str], end: Optional[str]) -> Tuple[bool, str]:
    """A date range is valid when its years are plausible and it does not run backwards."""
    import datetime as dt
    if not (start or end):
        return False, "no date"
    last = dt.date.today().year + 1
    for d in (start, end):
        if d and not _MIN_YEAR <= int(d[:4]) <= last:
            return False, f"year {d[:4]} out of range"
    if start and end and start > end:
        return False, "start is after end"
    return True, ""


def _skill_ok(s: str, score: float) -> Tuple[bool, str]:
    import cvparsing as cv
    if cv.fold(s) in cv.SKILL_TAXONOMY:
        return True, ""
    if len(s) < 2 or len(s.split()) > 4:
        return False, "too short or too long for a skill"
    if _fold(s) in _GENERIC_SKILL:
        return False, "common word, not a skill on its own"
    if s.islower() and " " not in s and not re.search(r"[\d+#.]", s) and score < 0.97:
        return False, "plain lowercase word"
    return True, ""


class _Book:
    """The comparison records of one resume (one per refine call: requests never share it)."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []
        self.filled: List[str] = []          # NER value used where the rules had nothing
        self.changed: List[str] = []         # NER value replaced a rule value

    def add(self, rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if rec is not None:
            self.records.append(rec)
        return rec

    def finish(self) -> None:
        for rec in self.records:
            if rec["source"] == "ner" and rec.get("tag", rec["field"]) not in self.filled + self.changed:
                (self.changed if rec["rule"] else self.filled).append(rec.get("tag", rec["field"]))
            elif rec.get("tag") and rec.get("added"):          # list fields: "skills (+3)"
                self.filled.append(rec["tag"])
            rec.pop("tag", None)


class NERRefiner:
    """Runs NER on every resume and compares it with the rule-based values, field by field.

    Cases (see ``_decide``):
      A both agree       -> keep the value
      B rules only       -> keep the rule value (flagged for review when it fails validation)
      C NER only         -> use the NER value when it passes validation
      D they disagree    -> the better-supported value, never on NER confidence alone;
                            flagged for review when neither is clearly better
    Every decision is written to ``metadata.ner.comparison`` with its reason and the
    original text, so a field can always be checked by hand.
    """

    kind = "ner"                             # used in the warning if refinement fails

    def __init__(self, model: NERModel, min_score: float = 0.80, strong_score: float = 0.90,
                 keep_entities: bool = True) -> None:
        self.model = model
        self.backend = model                 # app.py / UI read refiner.backend.name
        self.min_score = min_score           # below this a NER value is never used
        self.strong_score = strong_score     # needed for skills, and to raise a review flag
        self.keep_entities = keep_entities   # all predictions in metadata.ner.predictions

    # -- helpers ----------------------------------------------------------------
    def _best(self, ents: List[Dict[str, Any]], label: str, max_words: int = 9) -> Optional[str]:
        for e in ents:
            if e["label"] == label and e["score"] >= self.min_score \
                    and len(e["text"].split()) <= max_words:
                return e["text"]
        return None

    @staticmethod
    def _pick(ents: List[Dict[str, Any]], label: str, rule: Optional[str],
              max_words: int = 12) -> Optional[Dict[str, Any]]:
        """The NER span to compare with ``rule``: the one that matches it, else one that
        contains / is contained in it, else the most confident. Under 0.5 is no prediction."""
        cands = [e for e in ents if e["label"] == label and e["score"] >= 0.5
                 and len(e["text"].split()) <= max_words]
        if not cands:
            return None
        if rule:
            for e in cands:
                if _fold(e["text"]) == _fold(rule):
                    return e
            for e in cands:
                if _contains(e["text"], rule) or _contains(rule, e["text"]):
                    return e
        # the most confident span that passes the field's own check ("MS OFFICE" 0.90 is
        # no name; "Shweta Honmurgi" 0.70 is): only then the most confident of all, which
        # _decide records as rejected
        kind = _PICK_KIND.get(label)
        if kind:
            valid = [e for e in cands if validate(kind, e["text"])[0]]
            if valid:
                return max(valid, key=lambda e: e["score"])
        return max(cands, key=lambda e: e["score"])

    @staticmethod
    def _evid(ent: Optional[Dict[str, Any]], text: str, scope: str) -> Optional[Dict[str, Any]]:
        """Where the NER value comes from: offsets in ``scope`` and the original line."""
        if not ent:
            return None
        return {"scope": scope, "start": ent["start"], "end": ent["end"],
                "original": text[ent["start"]:ent["end"]],
                "line": _context(text, ent["start"], ent["end"])}

    def _decide(self, field: str, kind: str, rule: Optional[str], ent: Optional[Dict[str, Any]],
                text: str, scope: str) -> Optional[Dict[str, Any]]:
        """One comparison record; ``selected`` / ``source`` say what the final JSON gets."""
        rule = rule if rule and str(rule).strip() else None
        ner = ent["text"] if ent else None
        if not rule and not ner:
            return None
        conf = round(ent["score"], 3) if ent else None
        rec: Dict[str, Any] = {"field": field, "rule": rule, "ner": ner, "ner_confidence": conf,
                               "selected": rule, "source": "rule", "status": "", "reason": "",
                               "review": False}
        if ent:
            rec["evidence"] = self._evid(ent, text, scope)
        r_ok, r_why = validate(kind, rule) if rule else (False, "empty")
        n_ok, n_why = validate(kind, ner) if ner else (False, "no prediction")
        if ner and conf < self.min_score:
            n_ok, n_why = False, f"confidence {conf:.2f} is below {self.min_score:.2f}"

        if rule and not ner:                                            # case B
            rec.update(status="rule_only", reason="NER found nothing here; rule value kept")
            if not r_ok:
                rec.update(review=True, reason=rec["reason"] + f", but it fails validation ({r_why})")
            return rec
        if ner and not rule:                                            # case C
            rec["status"] = "ner_only"
            if n_ok:
                rec.update(selected=ner, source="ner",
                           reason="rules found nothing; NER value passes validation")
            else:
                rec.update(selected=None, source="none", reason=f"NER value rejected: {n_why}")
            return rec
        if _fold(rule) == _fold(ner):                                   # case A
            rec.update(status="agree", source="both", reason="rules and NER agree")
            return rec

        rec["status"] = "disagree"                                      # case D
        if r_ok and not n_ok:
            rec["reason"] = f"NER value rejected: {n_why}; rule value kept"
        elif n_ok and not r_ok:
            rec.update(selected=ner, source="ner",
                       reason=f"rule value fails validation ({r_why}); NER value passes")
        elif not r_ok and not n_ok:
            rec.update(review=True, reason=f"neither value passes validation (rule: {r_why}; "
                                           f"NER: {n_why}); rule value kept")
        elif _contains(ner, rule):                    # "Developer" vs "Software Developer"
            extra = _rest(ner, rule)
            if _is_noise(extra):
                rec["reason"] = f"NER value only adds '{extra}' (date / place / type); rule value kept"
            elif len(extra.split()) <= 3:
                rec.update(selected=ner, source="ner",
                           reason=f"NER value is the fuller form of the rule value (adds '{extra}')")
            else:
                rec.update(review=True, reason="NER value is much longer than the rule value; "
                                               "rule value kept")
        elif _contains(rule, ner):                    # "Developer, Pune" vs "Developer"
            extra = _rest(rule, ner)
            if _is_noise(extra):
                rec.update(selected=ner, source="ner",
                           reason=f"rule value carries extra text '{extra}' (date / place / type)")
            else:
                rec["reason"] = "rule value is the fuller form of the NER value; rule value kept"
        else:
            er, en = _evidence(kind, rule), _evidence(kind, ner)
            if en > er and conf >= self.strong_score:
                rec.update(review=True, reason=f"different values; the NER value has more {kind} "
                                               f"words ({en} vs {er}) but that alone is not enough "
                                               "to replace the rule value: check it")
            else:
                rec["reason"] = (f"different values, both valid; rule value kept ({kind} evidence "
                                 f"rule {er} / NER {en}, NER confidence {conf:.2f})")
        return rec

    # -- main -------------------------------------------------------------------
    def refine(self, result: Dict[str, Any]) -> None:
        import cvparsing as cv

        started = time.time()
        book = _Book()
        text = result.get("_text") or ""
        ents = self.model.entities(text)
        top = max(400, len(text) // 4)       # header zone: where name / contacts / location live
        head = [e for e in ents if e["start"] < top]
        ok = [e for e in ents if e["score"] >= self.min_score]

        # --- basic info ----------------------------------------------------------
        basic = result["basic_info"]
        rec = book.add(self._decide("basic_info.name", "name", basic.get("name"),
                                    self._pick(head, "NAME", basic.get("name"), 5), text, "resume text"))
        if rec and rec["source"] == "ner":
            basic["name"] = rec["selected"]

        contacts = basic["contacts"]
        self._compare_contacts(book, "email", contacts, [e for e in ents if e["label"] == "EMAIL"],
                               text, valid=lambda s: bool(cv.EMAIL_RX.fullmatch(s)),
                               key=lambda s: s.lower())
        self._compare_contacts(book, "phone", contacts, [e for e in ents if e["label"] == "PHONE"],
                               text, valid=lambda s: 7 <= len(re.sub(r"\D", "", s)) <= 15
                               and not cv.is_date_only(s),
                               key=lambda s: re.sub(r"\D", "", s)[-10:])

        loc = basic.get("location") or {}
        rec = book.add(self._decide("basic_info.location", "location", loc.get("raw"),
                                    self._pick(head, "LOCATION", loc.get("raw"), 8), text, "resume text"))
        if rec and rec["source"] == "ner":
            parsed = cv.parse_location(rec["selected"], allow_single=True) or {"raw": rec["selected"]}
            basic["location"] = {**{"raw": None, "city": None, "region": None, "country": None,
                                    "postal_code": None, "is_remote": False}, **loc, **parsed}

        # --- entries: each entry's own header text is tagged on its own -----------
        for key in ("experience", "volunteer", "activities"):
            for i, entry in enumerate(result.get(key, [])):
                if entry.get("_raw"):
                    self._compare_job(book, key, i, entry, cv)
        for i, entry in enumerate(result.get("education", [])):
            if entry.get("_raw"):
                self._compare_school(book, i, entry)

        # --- skills, certifications, languages -------------------------------------
        self._compare_skills(book, result, ents, text, cv)
        self._compare_items(book, result, "certifications", "name",
                            [e for e in ok if e["label"] == "CERT"],
                            make=lambda s: {"name": s, "issuer": None, "date": None},
                            can_add=None)
        self._compare_items(book, result, "languages", "language",
                            [e for e in ok if e["label"] == "LANGUAGE" and len(e["text"].split()) <= 2],
                            make=lambda s: {"language": s.title(), "proficiency": None},
                            can_add=lambda s: cv.fold(s) in cv.LANGUAGE_NAMES)

        book.finish()
        counts: Dict[str, int] = {}
        for e in ents:
            counts[e["label"]] = counts.get(e["label"], 0) + 1
        meta = {"model": self.model.name, "entities": counts,
                "fields_filled": book.filled, "fields_changed": book.changed,
                "review": [r["field"] for r in book.records if r["review"]],
                "agreement": {s: sum(r["status"] == s for r in book.records)
                              for s in ("agree", "disagree", "rule_only", "ner_only")},
                "comparison": book.records,
                "seconds": round(time.time() - started, 2)}
        if self.keep_entities:
            meta["predictions"] = [{k: e[k] for k in ("label", "text", "start", "end", "score")}
                                   for e in ents]
        result["metadata"]["ner"] = meta
        result["_ner_ents"] = ents           # for relations.py (labels per line); removed in _refine

    # -- per field group ----------------------------------------------------------
    def _compare_contacts(self, book: _Book, name: str, contacts: Dict[str, Any],
                          ents: List[Dict[str, Any]], text: str, valid, key) -> None:
        """Email / phone: the rules' regex is the stronger check, so NER only fills an
        empty list; a different NER value is reported for review, not used."""
        rule = list(contacts.get(name) or [])
        if not rule and not ents:
            return
        good = [e for e in ents if e["score"] >= self.min_score and valid(e["text"])]
        ner_vals = list(dict.fromkeys(e["text"] for e in good))
        best = max(good or ents, key=lambda e: e["score"]) if ents else None
        rec: Dict[str, Any] = {"field": f"contacts.{name}", "rule": rule or None,
                               "ner": ner_vals or ([best["text"]] if best else None),
                               "ner_confidence": round(best["score"], 3) if best else None,
                               "selected": rule or None, "source": "rule", "review": False}
        if best:
            rec["evidence"] = self._evid(best, text, "resume text")
        rkeys = {key(v) for v in rule}
        if rule and not ents:
            rec.update(status="rule_only", reason="NER found nothing; rule value kept")
        elif not rule:
            rec["status"] = "ner_only"
            if ner_vals:
                contacts[name] = ner_vals[:3]
                rec.update(selected=ner_vals[:3], source="ner",
                           reason="rules found nothing; NER value passes validation")
            else:
                rec.update(selected=None, source="none",
                           reason=f"NER value rejected: not a valid {name} or low confidence")
        elif rkeys & {key(v) for v in ner_vals}:
            extra = [v for v in ner_vals if key(v) not in rkeys]
            rec.update(status="agree", source="both",
                       reason="rules and NER agree" + (f"; NER also saw {extra}, not added" if extra else ""))
        else:
            rec.update(status="disagree", review=bool(ner_vals),
                       reason=f"different {name}; the rule regex is the stronger check, rule value kept")
        book.add(rec)

    def _compare_job(self, book: _Book, key: str, i: int, entry: Dict[str, Any], cv) -> None:
        raw = entry["_raw"]
        local = self.model.entities(raw)
        scope = f"{key}[{i}] header"
        title_e = self._pick(local, "TITLE", entry.get("title"), 9)
        comp_e = self._pick(local, "COMPANY", entry.get("company"), 9)
        t, c = entry.get("title"), entry.get("company")

        # the rules swapped title and company: NER says so for both and the title words agree
        if (t and c and title_e and comp_e
                and min(title_e["score"], comp_e["score"]) >= self.min_score
                and _fold(title_e["text"]) == _fold(c) and _fold(comp_e["text"]) == _fold(t)
                and cv._title_score(c) > cv._title_score(t)):
            entry["title"], entry["company"] = c, t
            for f, old, new, e in (("title", t, c, title_e), ("company", c, t, comp_e)):
                book.add({"field": f"{key}[{i}].{f}", "rule": old, "ner": new,
                          "ner_confidence": round(e["score"], 3), "selected": new, "source": "ner",
                          "status": "disagree", "review": False,
                          "reason": "rules swapped title and company; NER and the title words agree",
                          "evidence": self._evid(e, raw, scope)})
            self._compare_dates(book, key, i, entry, raw, local, cv, scope)
            return

        # the rules left "Cook County Sheriff - Correctional Officer" whole as the title
        ce = comp_e if comp_e and comp_e["score"] >= self.min_score else None
        te = title_e if title_e and title_e["score"] >= self.min_score else None
        if t and not c and (ce or te):
            pieces = [p for p in (x.strip(" ,|") for x in re.split(
                r"\s+[-–—|]\s+|\s+at\s+|\s*,\s+(?=[A-Z])", t)) if p]
            split = None
            if len(pieces) == 2:
                a, b = pieces
                if ce and _fold(ce["text"]) in (_fold(a), _fold(b)):
                    split = (b, a) if _fold(ce["text"]) == _fold(a) else (a, b)
                elif te and _fold(te["text"]) in (_fold(a), _fold(b)):
                    split = (a, b) if _fold(te["text"]) == _fold(a) else (b, a)
            if split and validate("company", split[1])[0] and validate("title", split[0])[0]:
                entry["title"], entry["company"] = split
                e = ce or te
                why = f"rules left title and company joined ('{t}'); NER marks where to split"
                book.add({"field": f"{key}[{i}].company", "rule": None, "ner": e["text"],
                          "ner_confidence": round(e["score"], 3), "selected": split[1],
                          "source": "ner", "status": "ner_only", "review": False, "reason": why,
                          "evidence": self._evid(e, raw, scope)})
                book.add({"field": f"{key}[{i}].title", "rule": t, "ner": split[0],
                          "ner_confidence": round(e["score"], 3), "selected": split[0],
                          "source": "ner", "status": "disagree", "review": False, "reason": why,
                          "evidence": self._evid(e, raw, scope)})
                self._compare_dates(book, key, i, entry, raw, local, cv, scope)
                return

        for f, e in (("title", title_e), ("company", comp_e)):
            rec = self._decide(f"{key}[{i}].{f}", f, entry.get(f), e, raw, scope)
            if rec and rec["source"] == "ner":
                other = entry.get("company" if f == "title" else "title")
                loc = entry.get("location")
                if other and _fold(rec["selected"]) == _fold(other):
                    rec.update(selected=rec["rule"], source="rule" if rec["rule"] else "none",
                               reason="NER value equals the entry's other field; not used")
                elif f == "company" and loc and _contains(loc, rec["selected"]):
                    rec.update(selected=rec["rule"], source="rule" if rec["rule"] else "none",
                               reason="NER value is the entry's location, not a company")
                else:
                    entry[f] = rec["selected"]
            book.add(rec)
        self._compare_dates(book, key, i, entry, raw, local, cv, scope)

    def _compare_dates(self, book: _Book, key: str, i: int, entry: Dict[str, Any], raw: str,
                       local: List[Dict[str, Any]], cv, scope: str) -> None:
        """Employment dates: both sides are parsed into start / end and checked."""
        dates = [e for e in local if e["label"] == "DATE" and e["score"] >= 0.5]
        rs, rend = entry.get("start_date"), entry.get("end_date")
        has_rule = bool(rs or rend)
        if not has_rule and not dates:
            return
        span = None
        if dates:
            s, e = min(d["start"] for d in dates), max(d["end"] for d in dates)
            found = cv.find_dates(raw[s:e])
            span = max(found, key=lambda d: (d.is_range, len(d.raw))) if found else None
        conf = round(sum(d["score"] for d in dates) / len(dates), 3) if dates else None
        rule_txt = entry.get("date_range") or (" - ".join(x for x in (rs, rend) if x) or None)
        ner_out = cv._date_out(span, point_is_start=True) if span else None
        rec: Dict[str, Any] = {"field": f"{key}[{i}].dates", "rule": rule_txt,
                               "ner": span.raw if span else (dates[0]["text"] if dates else None),
                               "ner_confidence": conf, "selected": rule_txt, "source": "rule",
                               "review": False}
        if dates:
            s, e = min(d["start"] for d in dates), max(d["end"] for d in dates)
            rec["evidence"] = {"scope": scope, "start": s, "end": e, "original": raw[s:e],
                               "line": _context(raw, s, e)}
        r_ok, r_why = _date_ok(rs, rend)
        n_ok, n_why = (_date_ok(ner_out["start_date"], ner_out["end_date"]) if ner_out
                       else (False, "NER date is not a valid date or range"))
        if conf is not None and conf < self.min_score:
            n_ok, n_why = False, f"confidence {conf:.2f} is below {self.min_score:.2f}"

        def use_ner(reason: str) -> None:
            entry.update(ner_out)
            entry["duration_months"] = span.months() if span.is_range else None
            rec.update(selected=span.raw, source="ner", reason=reason)

        if has_rule and not dates:
            rec.update(status="rule_only", review=not r_ok,
                       reason="NER found no date; rule dates kept" + ("" if r_ok else f" ({r_why})"))
        elif not has_rule:
            rec["status"] = "ner_only"
            if n_ok:
                use_ner("rules found no date; NER date parses as a valid date")
            else:
                rec.update(selected=None, source="none", reason=f"NER date rejected: {n_why}")
        elif n_ok and (ner_out["start_date"], ner_out["end_date"]) == (rs, rend):
            rec.update(status="agree", source="both", reason="rules and NER give the same dates")
        else:
            rec["status"] = "disagree"
            if r_ok:
                rec["reason"] = ("rule dates come from the date parser and are valid; rule kept"
                                 + ("" if n_ok else f" (NER: {n_why})"))
            elif n_ok:
                use_ner(f"rule dates invalid ({r_why}); NER dates are valid")
            else:
                rec.update(review=True, reason=f"neither date is valid (rule: {r_why}; NER: {n_why})")
        book.add(rec)

    def _compare_school(self, book: _Book, i: int, entry: Dict[str, Any]) -> None:
        raw = entry["_raw"]
        local = self.model.entities(raw)
        scope = f"education[{i}] header"
        for f, label in (("institution", "INSTITUTION"), ("degree", "DEGREE"),
                         ("field_of_study", "FIELD")):
            rec = self._decide(f"education[{i}].{f}", f, entry.get(f),
                               self._pick(local, label, entry.get(f), 12), raw, scope)
            if rec and rec["source"] == "ner":
                taken = {_fold(entry.get(k) or "") for k in ("institution", "degree", "field_of_study")
                         if k != f}
                if _fold(rec["selected"]) in taken:
                    rec.update(selected=rec["rule"], source="rule" if rec["rule"] else "none",
                               reason="NER value is already another field of this entry; not used")
                else:
                    entry[f] = rec["selected"]
            book.add(rec)

    def _compare_skills(self, book: _Book, result: Dict[str, Any], ents, text: str, cv) -> None:
        """Rule skills are always kept; NER adds validated, confident skills it found elsewhere."""
        skills = result["skills"]
        rule = list(skills.get("flat", []))
        known = {_fold(s) for s in rule}
        agreed: List[str] = []
        added: List[str] = []
        rejected: List[Dict[str, Any]] = []
        for e in ents:
            if e["label"] != "SKILL":
                continue
            s = cv._clean_skill(e["text"].rsplit(": ", 1)[-1])     # "Frontend: HTML" -> "HTML"
            if not s or not _fold(s):
                continue
            if _fold(s) in known:
                if _fold(s) not in {_fold(a) for a in agreed + added}:
                    agreed.append(s)
                continue
            if e["score"] < max(self.min_score, self.strong_score):
                why = f"confidence {e['score']:.2f} is below {self.strong_score:.2f}"
            elif _part_of_phrase(text, e["start"], e["end"]):
                why = "piece of a longer phrase"          # "Customer" of "Customer Segmentation"
            else:
                good, why = _skill_ok(s, e["score"])
                if good:
                    known.add(_fold(s))
                    added.append(s)
                    continue
            if len(rejected) < 30 and all(r["skill"] != s for r in rejected):
                rejected.append({"skill": s, "confidence": round(e["score"], 3), "reason": why,
                                 "line": _context(text, e["start"], e["end"])})
        if added:
            skills.setdefault("flat", []).extend(added)
            skills.setdefault("structured", {}).setdefault("Detected (NER)", []).extend(added)
        if not (rule or agreed or added or rejected):
            return
        status = ("rule_only" if not (agreed or added) else "ner_only" if not rule
                  else "agree" if not added else "disagree")
        book.add({"field": "skills", "rule": len(rule) or None, "ner": len(agreed) + len(added) or None,
                  "ner_confidence": None, "selected": len(rule) + len(added),
                  "source": "ner" if added and not rule else "both" if added else "rule",
                  "status": status, "review": False, "tag": f"skills (+{len(added)})",
                  "reason": (f"{len(agreed)} found by both, {len(added)} added from NER (confidence "
                             f"≥ {self.strong_score:.2f} and validated), {len(rejected)} NER skills "
                             "rejected; rule skills are always kept"),
                  "agreed": agreed, "added": added, "rejected": rejected})

    def _compare_items(self, book: _Book, result: Dict[str, Any], key: str, name: str,
                       ents, make, can_add) -> None:
        """Certifications / languages: NER fills an empty list; next to a rule list it
        only adds items it can validate (a language from the language list)."""
        rule = [x.get(name) for x in result.get(key) or [] if isinstance(x, dict) and x.get(name)]
        ner_vals = list(dict.fromkeys(e["text"] for e in ents))
        if not rule and not ner_vals:
            return
        agreed = [v for v in ner_vals if any(_fold(v) == _fold(r) or _contains(r, v) for r in rule)]
        extra = [v for v in ner_vals if v not in agreed]
        rec: Dict[str, Any] = {"field": key, "rule": rule or None, "ner": ner_vals or None,
                               "ner_confidence": round(max(e["score"] for e in ents), 3) if ents else None,
                               "selected": rule or None, "source": "rule", "review": False}
        if not rule:
            result[key] = [make(v) for v in ner_vals]
            rec.update(status="ner_only", selected=ner_vals, source="ner", added=ner_vals,
                       tag=f"{key} (+{len(ner_vals)})", reason="rules found none; NER items used")
            book.add(rec)
            return
        added = [v for v in extra if can_add and can_add(v)]
        skipped = [v for v in extra if v not in added]
        if added:
            result[key] = list(result[key]) + [make(v) for v in added]
        rec.update(status="rule_only" if not ner_vals else "agree" if not extra else "disagree",
                   source="both" if added else "rule", selected=rule + added, added=added,
                   tag=f"{key} (+{len(added)})",
                   reason=(f"{len(agreed)} found by both"
                           + (f"; added {added} (validated)" if added else "")
                           + (f"; NER also saw {skipped}, not added (not validated)" if skipped else "")))
        book.add(rec)


def ner_from_env() -> Optional[NERRefiner]:
    """Build the NER refiner the environment asks for, or None when it is switched off."""
    if os.environ.get("CV_NER", "off").strip().lower() not in ("1", "on", "true", "yes"):
        return None
    model = NERModel(os.environ.get("CV_NER_MODEL") or DEFAULT_MODEL,
                     quantized=os.environ.get("CV_NER_QUANTIZED", "0") in ("1", "true", "yes"))
    return NERRefiner(model, float(os.environ.get("CV_NER_MIN_SCORE", "0.80")),
                      strong_score=float(os.environ.get("CV_NER_STRONG_SCORE", "0.90")),
                      keep_entities=os.environ.get("CV_NER_PREDICTIONS", "1") not in ("0", "false", "no"))
