"""Evidence for extracted fields: where each value was found in the document.

Runs last in ``ResumeParser._refine`` (after NER), on the final values, and writes
``result["metadata"]["evidence"]``; the rest of the JSON is not touched.

For every field value it records:
  field       JSON path, e.g. ``experience[0].company``
  value       the final value
  original    the text of the line it was found in (None if not found)
  page, line  page number and index into the document's lines
  bbox        [x0, top, x1, bottom] of that line (PDF points; 0s for DOCX / plain text)
  method      ``rules`` | ``table`` | ``ner`` (NER replaced or filled the value) |
              ``layout`` (relations.py filled or repaired it from the layout) |
              ``description`` (title_finder.py) | ``gliner`` (gliner_refiner.py)
  confidence  0..1 (see ``_confidence``: a heuristic, not a calibrated probability)
  checks      every part's vote: rules (field check: pass / fail), ner (agree / disagree /
              silent / not_run), section (agree / disagree / unknown: the line's section from
              the regex / dictionary / MiniLM heading), layout (agree / weak / disagree),
              bilstm (the trained line model reads the line as the same role / section),
              gliner (label on that text; ``source`` when GLiNER supplied the value: it does
              not vote for itself), jobbert (is it a job title); ``scores`` holds their scores;
              each agreement adds 0.05, a disagreement takes 0.20 (a failed rule 0.30) and
              puts the field in review with ``why``
  status      ``located`` (inside its entry) | ``located_far`` (found elsewhere) |
              ``not_found`` (value is normalised or composed: check it) | ``review``

Entries are located in document order with a cursor, so two jobs at the same company map
to their own lines.  ``CV_EVIDENCE=off`` disables the step.
"""
from __future__ import annotations

import os
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple

# fields located per entry list; the first ones present anchor the entry
_ENTRY_FIELDS = {
    "experience": ("title", "company", "date_range", "location"),
    "education": ("institution", "degree", "field_of_study", "date_range", "gpa"),
    "projects": ("name", "date_range"),
    "certifications": ("name", "issuer"),
    "volunteer": ("title", "company", "date_range"),
}
_WINDOW_BEFORE, _WINDOW_AFTER = 3, 10      # lines around an entry's anchor


def enabled() -> bool:
    return os.environ.get("CV_EVIDENCE", "on").strip().lower() not in ("0", "off", "false", "no")


def norm(s: Any) -> str:
    """Lowercase, accents and punctuation removed, single spaces: the form used to match."""
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w%+#.@]+", " ", s)).strip(" .")


def _loc_text(v: Any) -> Optional[str]:
    if isinstance(v, dict):
        return v.get("raw") or ", ".join(x for x in (v.get("city"), v.get("region"),
                                                     v.get("country")) if x) or None
    return v if isinstance(v, str) else None


class _Index:
    """The document's lines, normalised once."""

    def __init__(self, records: List[Dict[str, Any]]) -> None:
        self.recs = records
        self.norm = [norm(r.get("text", "")) for r in records]

    def find(self, value: str, lo: int = 0, hi: Optional[int] = None) -> Optional[int]:
        v = norm(value)
        if len(v) < 2:
            return None
        hi = len(self.norm) if hi is None else min(hi, len(self.norm))
        pat = re.compile(r"(?<!\w)" + re.escape(v) + r"(?!\w)")
        for i in range(max(lo, 0), hi):
            if pat.search(self.norm[i]):
                return i
        # a value wrapped over two lines ("Senior Software" / "Engineer")
        for i in range(max(lo, 0), hi - 1):
            if pat.search(self.norm[i] + " " + self.norm[i + 1]):
                return i
        return None


def _ner_records(result: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    ner = (result.get("metadata") or {}).get("ner") or {}
    return {r["field"]: r for r in ner.get("comparison") or [] if r.get("field")}


def _confidence(status: str, method: str, ner: Optional[Dict[str, Any]]) -> float:
    """Heuristic: being found where it belongs counts most, NER agreement adds, a NER
    disagreement or a value that cannot be found in the text lowers it."""
    base = {"located": 0.85, "located_far": 0.6, "not_found": 0.4}[status]
    if method == "table" and status == "located":
        base = 0.9
    if ner:
        st = ner.get("status")
        if st == "agree":
            base = min(1.0, base + 0.1)
        elif st == "disagree" and ner.get("source") == "ner":
            base = min(base, float(ner.get("ner_confidence") or 0.6))
        elif st == "disagree":
            base -= 0.15
        elif st == "ner_only":
            base = min(base, float(ner.get("ner_confidence") or 0.6))
    return round(max(0.05, min(1.0, base)), 2)


def _record(field: str, value: Any, idx: Optional[int], ix: _Index, status: str,
            ner: Optional[Dict[str, Any]], layout: bool = False) -> Dict[str, Any]:
    rec = ix.recs[idx] if idx is not None else None
    method = "layout" if layout else "ner" if ner and ner.get("source") == "ner" else (
        "table" if rec and rec.get("table") else "rules")
    conf = _confidence(status, method, ner)
    review = bool(ner and ner.get("review")) or status == "not_found" and method != "ner"
    out = {"field": field, "value": value,
           "original": rec.get("text") if rec else None,
           "page": rec.get("page") if rec else None, "line": idx,
           "bbox": [rec.get("x0", 0), rec.get("top", 0), rec.get("x1", 0), rec.get("bottom", 0)]
           if rec else None,
           "method": method, "confidence": conf,
           "status": "review" if review and status != "not_found" else status}
    return out


def _entry_evidence(ix: _Index, key: str, i: int, entry: Dict[str, Any], cursor: int,
                    ner: Dict[str, Dict[str, Any]],
                    layout: frozenset = frozenset()) -> Tuple[List[Dict[str, Any]], int]:
    fields = [(f, entry.get(f)) for f in _ENTRY_FIELDS[key]]
    fields = [(f, _loc_text(v) if f == "location" else v) for f, v in fields]
    fields = [(f, v) for f, v in fields if isinstance(v, str) and v.strip()]
    # the anchor: first field found at or after the cursor (entries come in order)
    anchor = None
    for _, v in fields:
        anchor = ix.find(v, cursor)
        if anchor is not None:
            break
    out = []
    for f, v in fields:
        path = f"{key}[{i}].{f}"
        idx, status = None, "not_found"
        if anchor is not None:
            idx = ix.find(v, anchor, anchor + _WINDOW_AFTER)
            if idx is None:                  # a header line above the anchor (company line)
                idx = ix.find(v, max(cursor, anchor - _WINDOW_BEFORE), anchor)
            status = "located" if idx is not None else status
        if idx is None:
            idx = ix.find(v)
            status = "located_far" if idx is not None else status
        out.append(_record(path, v, idx, ix, status, ner.get(path), path in layout))
    return out, (anchor + 1 if anchor is not None else cursor)


def _values(v: Any) -> Iterable[str]:
    if isinstance(v, str) and v.strip():
        yield v
    elif isinstance(v, list):
        for x in v:
            if isinstance(x, str) and x.strip():
                yield x


# ---------------------------------------------------------------------------
# Cross-check: rules, NER, sections (regex / MiniLM) and layout vote on every value
# ---------------------------------------------------------------------------
_NER_LABEL = {"title": "TITLE", "job_title": "TITLE", "company": "COMPANY",
              "institution": "INSTITUTION", "degree": "DEGREE", "field_of_study": "FIELD",
              "location": "LOCATION", "name": "NAME", "email": "EMAIL", "phone": "PHONE"}
_FIELD_LABELS = {"TITLE", "COMPANY", "INSTITUTION", "DEGREE", "NAME", "LOCATION", "SKILL", "CERT"}
_SECTIONS = {"experience": {"experience", "volunteer", "activities"},
             "volunteer": {"volunteer", "experience", "activities"},
             "education": {"education"},
             "projects": {"projects", "experience"},
             "certifications": {"certifications", "awards", "education", "skills"}}
_AGREE, _DISAGREE, _FAIL = 0.05, 0.20, 0.30


def ner_by_line(result: Dict[str, Any], min_score: float = 0.80) -> Dict[int, List[Dict[str, Any]]]:
    """NER entities (``result["_ner_ents"]``, offsets in ``result["_text"]``) per line index."""
    text = result.get("_text") or ""
    out: Dict[int, List[Dict[str, Any]]] = {}
    for e in result.get("_ner_ents") or []:
        if e.get("score", 0) >= min_score and text:
            out.setdefault(text.count("\n", 0, e["start"]), []).append(e)
    return out


def _kind(field: str) -> str:
    return re.sub(r"\[\d+\]$", "", field.split(".")[-1])


def _rules_check(kind: str, value: str) -> Tuple[str, str]:
    import cvparsing as cv
    if kind == "date_range":
        return ("pass", "") if cv.find_dates(value) else ("fail", "no date in the value")
    if kind == "email":
        return ("pass", "") if cv.EMAIL_RX.fullmatch(value.strip()) else ("fail", "not an email")
    if kind == "phone":
        n = len(re.sub(r"\D", "", value))
        return ("pass", "") if 7 <= n <= 15 else ("fail", "not a phone number")
    vkind = {"job_title": "title"}.get(kind, kind)
    if vkind in ("name", "title", "company", "institution", "degree", "field_of_study", "location"):
        try:
            from ner_refiner import validate            # the field checks (no model needed)
        except Exception:  # noqa: BLE001
            return "n/a", ""
        ok, why = validate(vkind, value)
        return ("pass", "") if ok else ("fail", why)
    return "n/a", ""


def _ner_check(kind: str, value: str, ents: List[Dict[str, Any]], ran: bool) -> Tuple[str, str]:
    if not ran:
        return "not_run", ""
    want = _NER_LABEL.get(kind)
    if not want:
        return "n/a", ""
    v = norm(value)
    best_other = None
    for e in ents:
        t = norm(e["text"])
        if not t or not v:
            continue
        overlap = t == v or (t in v and len(t) >= 0.6 * len(v)) or (v in t and len(v) >= 0.6 * len(t))
        if not overlap:
            continue
        if e["label"] == want:
            return "agree", f"NER {want} {e['score']:.2f}"
        if e["label"] in _FIELD_LABELS and e["score"] >= 0.85:
            best_other = best_other or e
    if best_other:
        return "disagree", f"NER says {best_other['label']} ({best_other['score']:.2f})"
    return "silent", ""


_LINE_ROLE = {"title": "title", "job_title": "title", "company": "company", "date_range": "date",
              "institution": "institution", "degree": "degree", "name": "name"}
_LINE_SECTION = {"experience": "experience", "volunteer": "experience", "education": "education",
                 "projects": "projects", "certifications": "certifications"}


def _bilstm_check(field: str, kind: str, pred: Optional[Dict[str, Any]], ran: bool) -> Tuple[str, str]:
    """The trained line model (MiniLM + BiLSTM): does it read this line as the same role, in
    the same section? (roles: title / company / date / degree / institution / name)"""
    if not ran:
        return "not_run", ""
    role = _LINE_ROLE.get(kind)
    if not role or not pred:
        return "n/a", ""
    roles = pred.get("roles") or {}
    p = roles.get(role, 0.0)
    want_sec = _LINE_SECTION.get(field.split("[")[0].split(".")[0])
    sec_ok = want_sec is None or pred.get("section") == want_sec or pred.get("section_p", 0) < 0.6
    if p >= 0.5 and sec_ok:
        return "agree", f"BiLSTM {role} {p:.2f}"
    rival = max(((r, v) for r, v in roles.items() if r not in (role, "bullet", "skill", "heading")),
                key=lambda x: x[1], default=(None, 0.0))
    if p < 0.2 and rival[1] >= 0.8:
        return "disagree", f"BiLSTM reads the line as {rival[0]} ({rival[1]:.2f})"
    if not sec_ok and pred.get("section_p", 0) >= 0.8:
        return "disagree", f"BiLSTM puts the line in {pred.get('section')} ({pred.get('section_p'):.2f})"
    return "silent", ""


def _section_check(field: str, rec: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    key = field.split("[")[0].split(".")[0]
    want = _SECTIONS.get(key)
    if not want or rec is None:
        return "n/a", ""
    got = rec.get("section")
    if got is None:
        return "unknown", ""
    if got in want:
        return "agree", got
    if got in ("header", "other", "contact", "summary"):
        return "unknown", got
    return "disagree", f"the line is in the {got} section"


def _gliner_check(r: Dict[str, Any], kind: str, value: str,
                  entries: Optional[List[Dict[str, Any]]]) -> Tuple[str, str, Optional[float]]:
    m = re.match(r"experience\[(\d+)\]\.", r["field"])
    if not m:
        return "n/a", "", None
    g = entries[int(m.group(1))].get("_gliner") if entries and int(m.group(1)) < len(entries) else None
    if not g:
        return "not_run", "", None
    import gliner_refiner
    verdict, why, score = gliner_refiner.vote(kind, value, g)
    if r["method"] == "gliner":                  # it supplied the value: no vote for itself
        return "source", "", score
    return verdict, why, score


def _jobbert_check(r: Dict[str, Any], kind: str, value: str, judge: Any) -> Tuple[str, str, Optional[float]]:
    if kind not in ("title", "job_title") or not r["field"].startswith(("experience", "basic_info")):
        return "n/a", "", None
    seen = judge.check(value) if judge is not None else None
    if not seen:
        return "not_run", "", None
    if seen["vote"] == "strong":
        return "agree", "", seen["score"]
    import cvparsing as cv
    if seen["vote"] == "weak" and cv._title_score(value) < 3:
        return "disagree", f"JobBERT finds no similar job title ({seen['score']:.2f})", seen["score"]
    return "silent", "", seen["score"]


def crosscheck(out: List[Dict[str, Any]], ix: "_Index", ents_by_line: Dict[int, List[Dict[str, Any]]],
               ner_ran: bool, line_preds: Optional[List[Dict[str, Any]]] = None,
               entries: Optional[List[Dict[str, Any]]] = None, judge: Any = None) -> int:
    """Adds ``checks`` to every record and adjusts confidence / status. -> number of conflicts."""
    conflicts = 0
    for r in out:
        kind, value = _kind(r["field"]), str(r["value"])
        rec = ix.recs[r["line"]] if r["line"] is not None else None
        rules = _rules_check(kind, value)
        nerc = _ner_check(kind, value, ents_by_line.get(r["line"], []) if r["line"] is not None else [],
                          ner_ran)
        sect = _section_check(r["field"], rec)
        pred = line_preds[r["line"]] if line_preds and r["line"] is not None and r["line"] < len(line_preds) else None
        bil = _bilstm_check(r["field"], kind, pred, bool(line_preds))
        layout = {"located": "agree", "located_far": "weak", "review": "agree",
                  "not_found": "disagree"}.get(r["status"], "n/a")
        gli = _gliner_check(r, kind, value, entries)
        job = _jobbert_check(r, kind, value, judge)
        r["checks"] = {"rules": rules[0], "ner": nerc[0], "section": sect[0], "layout": layout,
                       "bilstm": bil[0], "gliner": gli[0], "jobbert": job[0]}
        scores = {k: v for k, v in (("gliner", gli[2]), ("jobbert", job[2])) if v is not None}
        if scores:
            r["scores"] = scores
        why = [w for w in (rules[1] if rules[0] == "fail" else "",
                           nerc[1] if nerc[0] == "disagree" else "",
                           sect[1] if sect[0] == "disagree" else "",
                           bil[1] if bil[0] == "disagree" else "", gli[1], job[1]) if w]
        c = r["confidence"]
        c += _AGREE * sum(1 for x in (rules[0], nerc[0], sect[0], bil[0], gli[0], job[0]) if x in ("pass", "agree"))
        c -= _FAIL * (rules[0] == "fail") + _DISAGREE * ((nerc[0] == "disagree") + (sect[0] == "disagree")
                                                         + (bil[0] == "disagree") + (gli[0] == "disagree")
                                                         + (job[0] == "disagree"))
        r["confidence"] = round(max(0.05, min(1.0, c)), 2)
        if why:
            conflicts += 1
            r["why"] = "; ".join(why)
            if r["status"] in ("located", "located_far"):
                r["status"] = "review"
    return conflicts


def build(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Evidence for the basic info and the entry fields of ``result`` (needs ``_lines``)."""
    lines = (result.get("_lines") or {}).get("lines")
    if not lines:
        return None
    ix = _Index(lines)
    ner = _ner_records(result)
    rel = (result.get("metadata") or {}).get("relations") or {}
    docc = (result.get("metadata") or {}).get("document") or {}
    layout = frozenset((rel.get("fields_changed") or []) + (docc.get("fields_changed") or []))
    out: List[Dict[str, Any]] = []

    basic = result.get("basic_info") or {}
    singles = [("basic_info.name", basic.get("name")),
               ("basic_info.job_title", basic.get("job_title")),
               ("basic_info.location", _loc_text(basic.get("location")))]
    contacts = basic.get("contacts") or {}
    for k in ("email", "phone"):
        for j, v in enumerate(_values(contacts.get(k))):
            singles.append((f"basic_info.contacts.{k}[{j}]", v))
    for path, v in singles:
        if not (isinstance(v, str) and v.strip()):
            continue
        idx = ix.find(v)
        if idx is None and path.endswith("]") and ".phone" in path:      # "+91 98..." vs digits
            digits = re.sub(r"\D", "", v)[-10:]
            idx = next((n for n, t in enumerate(ix.norm)
                        if digits and digits in re.sub(r"\D", "", t)), None)
        n = ner.get(path) or ner.get(path.split("[")[0])
        out.append(_record(path, v, idx, ix, "located" if idx is not None else "not_found", n))

    for key in _ENTRY_FIELDS:
        cursor = 0
        for i, entry in enumerate(result.get(key) or []):
            if not isinstance(entry, dict):
                continue
            recs, cursor = _entry_evidence(ix, key, i, entry, cursor, ner, layout)
            out.extend(recs)

    source = {c["field"]: c["source"] for c in rel.get("changes") or [] if c.get("source")}
    for r in out:
        if r["field"] in source:                 # read from a sentence / by a model: less sure than a header
            r["method"], r["confidence"] = source[r["field"]], min(r["confidence"], 0.6)

    ner_ran = bool((result.get("metadata") or {}).get("ner"))
    conflicts = crosscheck(out, ix, ner_by_line(result), ner_ran, result.get("_line_preds"),
                           result.get("experience"), result.get("_jobbert"))
    counts: Dict[str, int] = {"conflicts": conflicts}
    for r in out:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"fields": out, "summary": counts,
            "review": [r["field"] for r in out if r["status"] in ("review", "not_found")]}
