"""Relationship repair for experience entries: which title, company, dates and place
belong together.  No model of its own: it reads the document's lines with their layout
(``result["_lines"]``: page, x/y, table flag) and, when NER ran, the pretrained NER labels
mapped to those lines (``result["_ner_ents"]``).

It runs in ``ResumeParser._refine`` after NER and before ``evidence``. The rules stay in
charge: a value is changed only when it is missing or fails a check, never because
another reading is merely possible.  Every change is recorded in
``metadata.relations.changes`` (field, old, new, reason, line) and anything doubtful in
``metadata.relations.review``.

Per entry:
  1. locate the entry's anchor line (evidence._Index, in document order)
  2. collect candidates: the cells of the entry's header lines (a few lines around the
     anchor, never a bullet or a sentence) plus lines on the SAME ROW of the page
     (same page, same height, another x: "Title ......... Jan 2020 - Present")
  3. repairs, each with a reason:
     - title that is a responsibility sentence / only a date -> best title candidate,
       else emptied and flagged (step 5 guard: a sentence is never a title)
     - dates / "Till Date" stuck to a title or company -> removed (and used when the
       entry has no dates)
     - the job line is a sentence ("Currently working as English teacher in ABC School since
       2019, ...") -> only title and company are kept, the sentence goes to the bullets;
       no title at all -> the one written in the description (title_finder.py: phrase
       rules + NER + MiniLM)
     - title and company swapped (title words in the company and vice versa) -> swap
     - missing title / company / dates -> best candidate from the header or same row
     - several roles under one company line -> the roles below inherit the company
     - still empty, or failing a check -> gliner_refiner.apply (GLiNER entity + evidence in the
       text + JobBERT), when those models are loaded
  4. validation (step 6): start after end, duplicates, missing fields -> review flags;
     exact duplicates are merged.

``CV_RELATIONS=off`` disables it.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import evidence

_HEADER_UP, _HEADER_DOWN = 2, 3        # header zone: lines around the anchor
_SAME_ROW_TOL = 3.0                    # points: two lines on one row
_TILL_RX = re.compile(r"(?i)[\s,(\-–|]*\b(?:till\s+(?:date|now)|to\s+date|present|current(?:ly)?|"
                      r"ongoing|now)\b[\s)]*$")
_VERB_START = re.compile(
    r"(?i)^(?:responsib|work|manag|develop|handl|led\b|lead|creat|design|buil|maint|implement|"
    r"assist|support|involv|coordinat|prepar|conduct|ensur|perform|achiev|deliver|analy[sz]|"
    r"monitor|report|participat|collaborat|execut|plann|organi[sz]|provid|train|review|"
    r"generat|test|enter|resolv|negotiat|interact|identif|research|assess|evaluat|overs[ae]|"
    r"supervis|guid|mentor|establish|improv|increas|reduc|streamlin|automat|drove|driv|"
    r"spearhead|liais|attend|ensur|track|draft|process|maintain|operat)\w*\b")


def _verb_led(s: str) -> bool:
    """Starts with an action verb and is not itself a job title ('Training Coordinator',
    'Lead Engineer' and 'Research Analyst' start with such words too)."""
    import cvparsing as cv
    words = s.split()
    if not _VERB_START.match(s.strip()) or len(words) < 3:
        return False
    if cv._org_score(s) >= 3 and len(words) <= 6:
        return False                         # "Build Future Pvt Ltd": a company name
    if re.fullmatch(r"(?i)[a-z]+ed", words[0]) or words[0].lower() == "led":
        return True                          # "Managed ...", "Developed ...": never a title
    return not cv._title_score(" ".join(words[:2]))


def enabled() -> bool:
    return os.environ.get("CV_RELATIONS", "on").strip().lower() not in ("0", "off", "false", "no")


# ---------------------------------------------------------------------------
# small checks
# ---------------------------------------------------------------------------
def is_sentence(s: Optional[str]) -> bool:
    """A responsibility / description line, never a title or company (step 5 guard)."""
    s = (s or "").strip()
    if not s:
        return False
    words = s.split()
    if _verb_led(s):
        return True
    if len(words) > 10:
        return True
    if len(words) >= 5 and s.endswith((".", ";")):
        return True
    letters = [c for c in s if c.isalpha()]
    if len(words) >= 4 and letters and letters[0].islower():
        return True
    return False


def _strip_dates(cv, s: Optional[str]) -> Tuple[Optional[str], Any]:
    """'Software Engineer - MERN, - Till Date' -> ('Software Engineer - MERN', None);
    'Analyst (Jan 2020 - Mar 2021)' -> ('Analyst', DateSpan)."""
    if not s:
        return s, None
    span = None
    out = s
    for d in cv.find_dates(s):
        span = span or d
        out = out[:d.pos[0]] + " " + out[d.pos[1]:] if d.pos else out.replace(d.raw, " ")
        break
    if span is not None and not span.is_range and not span.current and _TILL_RX.search(out):
        import dataclasses                     # "Jan 2020 - Till Date": open range, current
        span = dataclasses.replace(span, is_range=True, current=True, start=span.start or span.end, end=None,
                                   raw=s[span.pos[0]:].strip(" ()") if span.pos else span.raw)
    out = _TILL_RX.sub("", out)
    out = re.sub(r"\(\s*\)", " ", out)
    out = cv.strip_seps(re.sub(r"\s+", " ", out))
    out = out.rstrip(" ,-–(")
    return (out or None), span


def _cells(text: str) -> List[str]:
    parts = re.split(r"\s+\|\s+|\t+|\s{3,}", text)
    return [p.strip(" \u2022\u00b7*-–") for p in parts if p.strip(" \u2022\u00b7*-–")]


_LABEL_RX = re.compile(r"^[A-Za-z][\w /&().-]{0,30}?\s*[:\u2013]\s*\S")


def _name_like(cv, c: str) -> bool:
    """Could be a title / company / date cell: not a sentence, a sentence piece
    ('employees.', 'research of various companies,'), a 'Label: value' line or a heading."""
    c = c.strip()
    if not c or is_sentence(c) or _LABEL_RX.match(c):
        return False
    if c.endswith((",", ";")) or (c.endswith(".") and not re.search(r"\b(?:ltd|inc|co|corp|pvt)\.$", c, re.I)):
        return False
    first = next((ch for ch in c if ch.isalpha()), "")
    if first.islower():
        return False
    if cv.classify_heading(c):
        return False
    return True


class _Doc:
    def __init__(self, result: Dict[str, Any]) -> None:
        self.recs = (result.get("_lines") or {}).get("lines") or []
        self.ix = evidence._Index(self.recs)
        self.ner: Dict[int, List[Dict[str, Any]]] = evidence.ner_by_line(result)

    def ner_label(self, line: int, value: str) -> Optional[str]:
        v = evidence.norm(value)
        for e in self.ner.get(line, []):
            t = evidence.norm(e["text"])
            if t and (t == v or (len(t) >= 4 and (t in v or v in t))):
                return e["label"]
        return None

    def same_row(self, a: int) -> List[int]:
        r = self.recs[a]
        top, bot = r.get("top") or 0, r.get("bottom") or 0
        if not (top or bot):
            return []
        out = []
        for j, o in enumerate(self.recs):
            if j == a or o.get("page") != r.get("page"):
                continue
            if abs((o.get("top") or 0) - top) <= _SAME_ROW_TOL and (
                    (o.get("x0") or 0) >= (r.get("x1") or 0) - 1 or (o.get("x1") or 0) <= (r.get("x0") or 0) + 1):
                out.append(j)
        return out


# ---------------------------------------------------------------------------
# candidates and scoring
# ---------------------------------------------------------------------------
def _candidates(doc: _Doc, cv, lines: List[int]) -> List[Dict[str, Any]]:
    out = []
    for j in lines:
        rec = doc.recs[j]
        if rec.get("marker") in ("glyph", "num"):
            continue
        for c in _cells(rec.get("text", "")):
            if not _name_like(cv, c):
                continue
            dates = cv.find_dates(c)
            bare, _ = _strip_dates(cv, c)
            label = doc.ner_label(j, bare or c)
            out.append({"line": j, "text": c, "bare": bare, "dates": dates,
                        "ner": label,
                        "title": (cv._title_score(bare) if bare else 0) + (2 if label == "TITLE" else 0),
                        "org": 0 if (bare and cv.has_institution(bare)) else
                        (cv._org_score(bare) if bare else 0) + (2 if label == "COMPANY" else 0),
                        "loc": bool(bare and cv.parse_location(bare, allow_single=False))})
    return out


def _best(cands: List[Dict[str, Any]], key: str, other: str, exclude: List[Optional[str]]):
    ex = {evidence.norm(x) for x in exclude if x}
    pool = [c for c in cands if c["bare"] and c[key] > 0 and c[key] > c[other]
            and evidence.norm(c["bare"]) not in ex and not c["loc"]
            and len(c["bare"].split()) <= 8 and not cv_date_only(c)]
    return max(pool, key=lambda c: (c[key], -c["line"])) if pool else None


def cv_date_only(c: Dict[str, Any]) -> bool:
    return not re.search(r"[A-Za-z]{2}", c["bare"] or "")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
class _Log:
    def __init__(self) -> None:
        self.changes: List[Dict[str, Any]] = []
        self.review: List[Dict[str, Any]] = []

    def change(self, field: str, old: Any, new: Any, reason: str, line: Optional[int]) -> None:
        self.changes.append({"field": field, "old": old, "new": new, "reason": reason, "line": line})

    def flag(self, field: str, reason: str) -> None:
        self.review.append({"field": field, "reason": reason})


def _anchors(doc: _Doc, entries: List[Dict[str, Any]]) -> List[Optional[int]]:
    out, cursor = [], 0
    for e in entries:
        a = None
        for f in ("title", "company", "date_range"):
            v = e.get(f)
            if isinstance(v, str) and v.strip():
                a = doc.ix.find(v, cursor)
                if a is not None:
                    break
        out.append(a)
        if a is not None:
            cursor = a + 1
    return out


def _bad_company(co: Optional[str], found: Optional[str]) -> bool:
    """The company is empty, a piece of a sentence, or the found name plus left-over words."""
    import title_finder
    co = (co or "").strip()
    if not co or is_sentence(co) or co[0].islower() or re.match(r"I(?:\s+am|\s*['\u2019]m|\s+was)\b", co) or title_finder.find(co):
        return True
    return bool(found) and evidence.norm(co) != evidence.norm(found) and \
        evidence.norm(co).startswith(evidence.norm(found)) and bool(_TILL_RX.search(co.rstrip(" .")))


def _title_from_header(e: Dict[str, Any], p: str, a: Optional[int], doc: "_Doc", log: "_Log") -> None:
    """The job line itself is a sentence ("Currently working as English teacher in ABC School
    since 2019, teaching ..."): keep only the title and the company; the sentence goes to the bullets."""
    import title_finder
    t, co = e.get("title"), e.get("company")
    line = doc.recs[a].get("text", "") if a is not None else ""
    in_line = bool(line) and doc.recs[a].get("marker") not in ("glyph", "num")
    source = next((s for s in (t, co, line if in_line else "") if s and title_finder.find(s)), None)
    if source is not None:
        # the full line first: it also names the company that the title / company lost
        got = title_finder.best([line]) if in_line and title_finder.find(line) else title_finder.best([source])
        if t and source != t and not evidence.norm(t).startswith(evidence.norm(got["title"])):
            return                                         # the entry has its own, different title
    else:
        got = title_finder.split_title(t or "")
        if not got or not (_bad_company(co, got["company"])
                           or evidence.norm(got["company"]) == evidence.norm(co or "")):
            return
    sentence = source is not None
    lost = False
    new = title_finder.shorten(t, got["title"]) if t else got["title"]
    if new and evidence.norm(new) != evidence.norm(t or ""):
        e["title"] = new
        log.change(f"{p}.title", t, new, "only the job title is kept from the sentence"
                   if sentence else "the company was inside the title", a)
        lost = True
    if _bad_company(co, got["company"]) and (got["company"] or (co and title_finder.find(co))):
        e["company"] = got["company"]
        log.change(f"{p}.company", co, got["company"], "company taken from the same sentence", a)
        lost = True
    if sentence and lost:
        bullets = e.get("bullets") if isinstance(e.get("bullets"), list) else []
        full = (line if in_line else source).strip()
        if not any(evidence.norm(full) in evidence.norm(b) for b in bullets):
            e["bullets"] = [full] + bullets


def _title_from_description(e: Dict[str, Any], p: str, a: Optional[int], doc: "_Doc", log: "_Log",
                            judge: Any = None) -> None:
    """No title on the header: the one written in the job's own description, if any."""
    import title_finder
    texts = [b for b in e.get("bullets") or [] if isinstance(b, str)]
    ner = [x["text"] for ents in doc.ner.values() for x in ents if x["label"] == "TITLE"]
    ner += [x["text"] for x in (e.get("_gliner") or {}).get("ents", []) if x["kind"] == "title"]
    got = title_finder.best(texts, ner, judge)
    if not got:
        return
    j = doc.ix.find(got["title"], a or 0)
    e["title"] = got["title"]
    log.change(f"{p}.title", None, got["title"], "title found in the description: \""
               + got["text"][:120] + "\"", j)
    log.changes[-1]["source"] = "description"
    log.review = [r for r in log.review if r["field"] != f"{p}.title"]
    if got.get("others"):
        log.flag(f"{p}.title", "the description names other titles too: " + ", ".join(got["others"]))
    if not e.get("company") and got["company"]:
        e["company"] = got["company"]
        log.change(f"{p}.company", None, got["company"], "company named in the same sentence as the title", j)


def _set_dates(cv, entry: Dict[str, Any], d) -> None:
    entry.update(cv._date_out(d, point_is_start=True))
    entry["duration_months"] = d.months() if d.is_range else None


def refine(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    import cvparsing as cv
    import title_finder

    from_text = title_finder.enabled()
    judge = result.get("_jobbert")                         # JobBERT, when it is loaded
    entries = result.get("experience") or []
    doc = _Doc(result)
    log = _Log()
    _guard_projects(result.get("projects") or [], log)
    _repair_education(result.get("education") or [], log)
    if not entries:
        return {"changes": log.changes, "review": log.review,
                "fields_changed": sorted({c["field"] for c in log.changes})}
    anchors = _anchors(doc, entries) if doc.recs else [None] * len(entries)
    used_date_lines = set()
    group_company: Optional[Tuple[str, int]] = None        # (company, its own line)

    for i, e in enumerate(entries):
        p = f"experience[{i}]"
        a = anchors[i]

        # -- dates / "Till Date" stuck to the title or company ------------------
        for f in ("title", "company"):
            v = e.get(f)
            if not v:
                continue
            clean, d = _strip_dates(cv, v)
            if clean != v and (d or _TILL_RX.search(v)):
                e[f] = clean
                log.change(f"{p}.{f}", v, clean, "removed a date / 'till date' from the value", a)
                if d and not e.get("date_range"):
                    _set_dates(cv, e, d)
                    log.change(f"{p}.date_range", None, d.raw, f"date found inside the {f}", a)

        # -- the job line is a sentence: "Currently working as English teacher in ..." --
        if from_text:
            _title_from_header(e, p, a, doc, log)

        # -- responsibility sentence as title (never allowed) -------------------
        t = e.get("title")
        # hard: only a date / a responsibility ("Managed ...") -> replaced or emptied;
        # soft: long or sentence-like but may hold the real title -> kept, flagged
        hard_bad = bool(t) and (not re.search(r"[A-Za-z]{2}", t) or _verb_led(t))
        soft_bad = bool(t) and not hard_bad and is_sentence(t)

        # -- candidates from the header zone and the same row --------------------
        cands: List[Dict[str, Any]] = []
        if a is not None:
            nxt = next((x for x in anchors[i + 1:] if x is not None), len(doc.recs))
            prv = next((x for x in reversed(anchors[:i]) if x is not None), -1)
            zone = list(range(max(prv + 1, a - _HEADER_UP), min(nxt, a + _HEADER_DOWN + 1)))
            zone = [j for j in zone if not is_sentence(doc.recs[j].get("text", ""))
                    or len(_cells(doc.recs[j].get("text", ""))) > 1]
            row = [j for j in doc.same_row(a) if j not in zone]
            cands = _candidates(doc, cv, zone + row)

        if soft_bad:
            c = _best(cands, "title", "org", [e.get("company"), t])
            if c and c["title"] >= 2:
                e["title"] = c["bare"]
                log.change(f"{p}.title", t, c["bare"], "the title read like a sentence; the "
                           "header has a clear job title", c["line"])
            else:
                log.flag(f"{p}.title", "title reads like a sentence (kept: it may contain the "
                         "real title)")
        if hard_bad:
            c = _best(cands, "title", "org", [e.get("company"), t])
            new = c["bare"] if c else None
            e["title"] = new
            log.change(f"{p}.title", t, new, "the title read like a responsibility sentence or a "
                       "date" + ("; replaced by the title on the header line" if c else "; emptied"),
                       c["line"] if c else a)
            if not c:
                log.flag(f"{p}.title", "no valid job title found for this entry")

        # -- title / company swapped -------------------------------------------
        t, co = e.get("title"), e.get("company")
        if t and co and cv._org_score(t) > 0 and cv._title_score(t) == 0 \
                and cv._title_score(co) > 0 and cv._org_score(co) == 0:
            e["title"], e["company"] = co, t
            log.change(f"{p}.title", t, co, "title and company were swapped (title words in the "
                       "company, company words in the title)", a)
            log.change(f"{p}.company", co, t, "swapped with the title", a)

        # -- missing title -------------------------------------------------------
        if not e.get("title") and cands:
            c = _best(cands, "title", "org", [e.get("company")])
            if c:
                e["title"] = c["bare"]
                log.change(f"{p}.title", None, c["bare"], "title found on the entry's header "
                           + ("line" if c["line"] != a and c["line"] not in doc.same_row(a)
                              else "row") + (" (NER: TITLE)" if c["ner"] == "TITLE" else ""), c["line"])

        if not e.get("title") and from_text:
            _title_from_description(e, p, a, doc, log, judge)

        # -- missing company: header / same row, else the company line above a group
        if not e.get("company"):
            c = _best(cands, "org", "title", [e.get("title")]) if cands else None
            if c:
                e["company"] = c["bare"]
                log.change(f"{p}.company", None, c["bare"], "company found on the entry's header "
                           "line or row" + (" (NER: COMPANY)" if c["ner"] == "COMPANY" else ""), c["line"])
            elif group_company and a is not None and group_company[1] < a:
                e["company"] = group_company[0]
                log.change(f"{p}.company", None, group_company[0], "several roles under one "
                           "company: the company line above this role", group_company[1])

        # -- missing dates: a date range on the header zone / same row -----------
        if not e.get("date_range") and cands:
            for c in sorted(cands, key=lambda c: (not any(d.is_range for d in c["dates"]), c["line"])):
                if c["dates"] and c["line"] not in used_date_lines:
                    d = c["dates"][0]
                    _set_dates(cv, e, d)
                    log.change(f"{p}.date_range", None, d.raw, "date on the entry's header line / "
                               "same row", c["line"])
                    break
        # -- GLiNER: what the rules left empty, or a value that fails a check ------
        if e.get("_gliner"):
            import gliner_refiner
            try:
                gliner_refiner.apply(e, p, a, doc, log, judge)
            except Exception as exc:  # noqa: BLE001 - the rule values stay
                gliner_refiner.logger.warning("GLiNER step failed for %s: %s", p, exc)
                result["metadata"].setdefault("warnings", []).append(f"GLiNER step failed for {p}: {exc}")

        if e.get("date_range"):
            j = doc.ix.find(e["date_range"], max(0, (a or 0) - _HEADER_UP))
            if j is not None:
                used_date_lines.add(j)

        # -- remember a company that sits on its own line (heads a group of roles)
        co = e.get("company")
        if group_company and co == group_company[0]:
            pass                                   # inherited: the group goes on
        elif co and a is not None and _name_like(cv, co):
            j = doc.ix.find(co, max(0, a - _HEADER_UP), a + 1)
            own = j is not None and evidence.norm(cv.strip_seps(_strip_dates(cv, doc.recs[j]["text"])[0] or "")) \
                .startswith(evidence.norm(co)) and not (e.get("title") and evidence.norm(e["title"])
                                                      in doc.ix.norm[j])
            group_company = (co, j) if own else None
        else:
            group_company = None

    # a headline copied from a job title that was shortened follows it
    basic = result.get("basic_info") or {}
    for c in log.changes:
        if c["old"] and c["new"] and re.fullmatch(r"experience\[\d+\]\.title", c["field"]) \
                and evidence.norm(basic.get("job_title") or "") == evidence.norm(c["old"]):
            basic["job_title"] = c["new"]
            log.change("basic_info.job_title", c["old"], c["new"], "same repair as the job title", c["line"])
            break

    _validate(cv, entries, log)
    return {"changes": log.changes, "review": log.review,
            "fields_changed": sorted({c["field"] for c in log.changes})}


def _initials_of(abbr: str, words: str) -> bool:
    """'BBM' / 'B.E' are the initials of 'BACHELOROF BUSINESS MANAGEMENT' / 'Bachelor of Engineering'."""
    a = re.sub(r"[^a-z]", "", abbr.lower())
    ws = [w for w in re.findall(r"[a-z]+", words.lower()) if w not in ("of", "in", "and", "the")]
    return bool(a) and len(a) <= 6 and "".join(w[0] for w in ws).startswith(a[:2]) and len(a) <= len(ws) + 1


def _repair_education(entries: List[Dict[str, Any]], log: _Log) -> None:
    """Degree left in the school field, field of study in brackets, junk rows, duplicates."""
    import cvparsing as cv
    drop = []
    seen: Dict[Tuple[str, str, str], int] = {}
    for i, e in enumerate(entries):
        p = f"education[{i}]"
        inst, deg = e.get("institution"), e.get("degree")
        # 1. "PGDM in HR" / "12 th Science" / "XYZ University (b-Tech)" in the school field
        if inst and not deg:
            d = cv.find_degree(inst)
            if d:
                start, end, level = d
                before, phrase, after = inst[:start], inst[start:end], inst[end:]
                if cv.has_institution(before):
                    new_inst = cv.strip_seps(before).rstrip(" ([{-,") or None
                    new_field = cv.strip_seps(re.sub(r"^\s*\)?\s*", "", after)) or None
                else:
                    new_inst = cv.strip_seps(after) if cv.has_institution(after) else None
                    rest = None if new_inst else cv.strip_seps(re.sub(r"(?i)^\s*(?:in|of|-|,|:)\s+", "", after))
                    new_field = rest if rest and len(rest.split()) <= 6 and not re.search(r"\d", rest) else None
                e["degree"] = re.sub(r"\s+(?=th\b)", "", cv.strip_seps(phrase))
                e["degree_level"] = level
                e["institution"] = new_inst
                if new_field and not e.get("field_of_study"):
                    e["field_of_study"] = new_field.strip("() ")
                log.change(f"{p}.degree", None, e["degree"], f"the degree was in the school field "
                           f"('{inst}')", None)
                if new_inst != inst:
                    log.change(f"{p}.institution", inst, new_inst, "degree moved out of the school field", None)
                deg, inst = e["degree"], e["institution"]
        # 2. "MMS (Finance)" / "B. E. (IT)": the brackets hold the field of study
        m = re.match(r"^(.+?)\s*\(([^()]{2,40})\)\s*$", deg or "")
        if m and not e.get("field_of_study"):
            head, inner = m.group(1).strip(), m.group(2).strip()
            if not (cv.find_degree(inner) or _initials_of(inner, head)
                    or re.search(r"\d", inner) or cv.has_institution(inner)):
                e["degree"], e["field_of_study"] = head, inner
                log.change(f"{p}.field_of_study", None, inner, "field of study in brackets after "
                           "the degree", None)
        # 3. a row that is neither a degree, a school nor dated: not education
        if not e.get("degree") and not e.get("date_range") and not cv.has_institution(e.get("institution") or ""):
            drop.append(i)
            log.change(p, e.get("institution"), None, "no degree, no school and no date: not an "
                       "education entry (removed)", None)
            continue
        # 4. validation
        s0, e0 = e.get("start_date"), e.get("end_date")
        if s0 and e0 and s0[:7] > e0[:7]:
            log.flag(f"{p}.date_range", f"start {s0} is after end {e0}")
        if not e.get("degree"):
            log.flag(f"{p}.degree", "missing degree")
        if not e.get("institution"):
            log.flag(f"{p}.institution", "missing school / university")
        key = (cv.fold(e.get("degree") or ""), cv.fold(e.get("institution") or ""), e.get("end_date") or "")
        if key[0] and key[1] and key in seen:
            drop.append(i)
            log.change(p, e.get("degree"), None, f"duplicate of education[{seen[key]}]: removed", None)
        else:
            seen[key] = i
    for i in sorted(set(drop), reverse=True):
        del entries[i]


def _guard_projects(projects: List[Dict[str, Any]], log: _Log) -> None:
    """A description sentence is never a project name: it goes back to the bullets. When most
    'projects' are only such sentences (no name, no date), the section is a list of duties,
    not projects: those rows become ONE entry (text kept, flagged), not one project each."""
    for i, pr in enumerate(projects):
        name = pr.get("name")
        if name and is_sentence(name) and (name.rstrip().endswith((".", ";")) or len(name.split()) > 10
                                           or re.fullmatch(r"(?i)[a-z]+ed", name.split()[0])):
            pr["name"] = None
            pr["bullets"] = [name] + [b for b in pr.get("bullets") or [] if b != name]
            log.change(f"projects[{i}].name", name, None, "a description sentence, not a project "
                       "name: moved to the bullets", None)
            log.flag(f"projects[{i}].name", "no project name found")
    bare = [i for i, pr in enumerate(projects)
            if not pr.get("name") and not pr.get("date_range") and not pr.get("url")
            and not pr.get("technologies")]
    if len(projects) >= 3 and len(bare) >= 0.6 * len(projects):
        keep = bare[0]
        for i in bare[1:]:
            projects[keep].setdefault("bullets", [])
            projects[keep]["bullets"] += [b for b in projects[i].get("bullets") or []]
        for i in reversed(bare[1:]):
            del projects[i]
        log.change("projects", len(bare), 1, f"{len(bare)} rows without a name or date read like "
                   "duties, not projects: merged into one entry", None)
        log.flag(f"projects[{keep}]", "this 'projects' section reads like a list of duties")


# ---------------------------------------------------------------------------
# step 6: validation
# ---------------------------------------------------------------------------
def _validate(cv, entries: List[Dict[str, Any]], log: _Log) -> None:
    seen: Dict[Tuple[str, str, str], int] = {}
    drop = []
    for i, e in enumerate(entries):
        p = f"experience[{i}]"
        s, en = e.get("start_date"), e.get("end_date")
        if s and en and s[:7] > en[:7]:
            log.flag(f"{p}.date_range", f"start {s} is after end {en}")
        if e.get("title") and e.get("company") and evidence.norm(e["title"]) == evidence.norm(e["company"]):
            log.flag(p, "title and company are the same text")
        if not e.get("title") and not e.get("company"):
            log.flag(p, "entry has neither a title nor a company")
        elif not e.get("title"):
            log.flag(f"{p}.title", "missing job title")
        elif not e.get("company"):
            log.flag(f"{p}.company", "missing company")
        key = (evidence.norm(e.get("title") or ""), evidence.norm(e.get("company") or ""),
               e.get("start_date") or "")
        if key[0] and key[1] and key in seen:
            first = entries[seen[key]]
            for b in e.get("bullets") or []:
                if b not in (first.get("bullets") or []):
                    first.setdefault("bullets", []).append(b)
            drop.append(i)
            log.change(p, e.get("title"), None, f"duplicate of experience[{seen[key]}] "
                       "(same title, company and start): merged", None)
        else:
            seen[key] = i
    for i in reversed(drop):
        del entries[i]
