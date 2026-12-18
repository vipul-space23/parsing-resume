"""
Company names and jobs written as sentences (rules only, no model).

  split_company("CEAT Ltd. Nagpur.")           -> ("CEAT Ltd.", "Nagpur")
  clean_job(entry)                             -> labels, quotes, addresses and junk taken out of title / company
  sentence_jobs(lines, strict=...)             -> jobs written as "Worked with X from A to B as a Y"

The legal endings are data: company_suffixes.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_DATA = json.loads((Path(__file__).with_name("company_suffixes.json")).read_text(encoding="utf-8"))


def _alternatives(words: List[str]) -> str:
    """Longest first; blanks and dots inside an ending are optional ("pvt.ltd", "Pvt . Ltd")."""
    out = []
    for w in sorted(words, key=len, reverse=True):
        out.append(r"[\s.,]*".join(re.escape(p) for p in re.split(r"[\s.]+", w) if p))
    return "|".join(dict.fromkeys(out))


_STRONG = rf"(?:{_alternatives(_DATA['strong'])})"
# the name ends after the last ending of the first run: "Pvt . Ltd", "Private Limited"
_ENDING_RX = re.compile(rf"(?i)(?<![\w&])(?<!\w[.])({_STRONG}(?:[\s.,]*{_STRONG})*)(?!\w)\.?")
_PREFIX_RX = re.compile(r"(?i)^\s*(?:" + "|".join(re.escape(p) for p in sorted(_DATA["prefixes"], key=len, reverse=True))
                        + r")(?![a-z])[\s.:\-]*")
_LABEL_RX = re.compile(r"(?i)^\s*(?:profile|designation|role|position|post|job\s+title|organi[sz]ation|company|employer)"
                       r"(?:\s+name)?\s*[:\-\u2013]\s*(?=\S)")
_VERB_PREFIX_RX = re.compile(r"(?i)^\s*(?:(?:i\s+(?:am|have|was)\s+)?(?:currently|presently|previously|now|at\s+present)?\s*"
                             r"(?:work(?:ed|ing)|employed|associated)\s+)?(?:with|in|at|for)\s+(?=[A-Z0-9])")
_QUOTED_RX = re.compile(r"[\"\u201c\u201d]\s*([^\"\u201c\u201d]{3,60}?)\s*(?:[\"\u201c\u201d]|$)")
_FILLER = {"from", "to", "at", "in", "with", "and", "the", "for", "of", "till", "since", "as", "on", "by", "until"}


def _cv():
    import cvparsing
    return cvparsing


def is_junk(text: Optional[str]) -> bool:
    """Nothing a title or company could be: symbols, numbers, "from", "to ."."""
    words = re.findall(r"[^\W\d_]+", text or "")
    return not words or all(w.lower() in _FILLER for w in words) or len("".join(words)) < 2


def split_company(text: str) -> Tuple[str, str]:
    """Cut after the legal ending. -> (company, what stood behind it)."""
    m = next((m for m in _ENDING_RX.finditer(text) if re.search(r"\w{2}", text[:m.start()])), None)
    if not m:
        return text, ""
    rest = text[m.end():]
    # "Tata Motors LTD Business Services Limited": one long name, not a name and an address
    later = _ENDING_RX.search(rest)
    if later and not re.search(r"[,(|]", rest[:later.start()]) and len(rest[:later.start()].split()) <= 4:
        return text[:m.end() + later.end()].strip(), rest[later.end():].strip(" ,-.;:|")
    return text[:m.end()].strip(" ,-;:|"), rest.strip(" ,-;:|")


def _city(rest: str) -> Optional[str]:
    """A known city in the address behind the name."""
    cv = _cv()
    for piece in re.split(r"[,|()]|\s-\s|\s-(?=[A-Z])|-\s", rest):
        p = re.sub(r"\b\d[\d\s-]*\b", " ", piece).strip(" .-")
        if p and cv.fold(p) in cv.MAJOR_CITIES:
            return p
    return None


def clean_job(e: Dict[str, Any]) -> None:
    """Tidy the title and company of one job, in place. Only text that is certainly not part of
    the value goes; a title or place found behind the company name fills an empty field."""
    cv = _cv()
    title, company = e.get("title"), e.get("company")
    for text in (title, company):                              # ... 400053, "Support Engineer"
        for q in _QUOTED_RX.findall(text or ""):
            if cv._title_score(q) > 0 and not (text == company and title and cv._title_score(title) > 0
                                               and '"' not in title):
                title = q.strip(" .,")
                break
    if title:
        title = _LABEL_RX.sub("", title)
    if company:
        company = _PREFIX_RX.sub("", _VERB_PREFIX_RX.sub("", _LABEL_RX.sub("", company)))
        name, rest = split_company(company)
        if rest:
            company = name
            if not e.get("location"):
                e["location"] = _city(rest)
            role = re.sub(r"(?i)^\s*(?:as\s+)?(?:an?\s+)?", "", rest).strip(" ().\"")
            if not title and cv._title_score(role) > 0 and len(role.split()) <= 6:
                title = role
    e["title"] = None if is_junk(title) else title
    e["company"] = None if is_junk(company) else company


# ---------------------------------------------------------------------------
# Jobs written as sentences
# ---------------------------------------------------------------------------
_WORK = (r"(?:(?:i\s+(?:have|am|was|had)\s+)?(?:been\s+)?(?:currently|presently|previously|earlier|now|at\s+present|also)?\s*"
         r"(?:started\s+)?work(?:ed|ing)?\b|joined\b|employed\b)")
_AMOUNT = r"(?:\d+(?:\.\d+)?\s*\+?\s*(?:years?|yrs?|months?)'?\s*(?:and\s+\d+\s*months?\s*)?(?:of\s+)?(?:work(?:ed|ing)?|experience)\b)"
_START_RX = re.compile(rf"(?i)^\W*(?:{_WORK}|{_AMOUNT})")
_PREP = r"(?:with|in|at|for|under)"
_AS_RX = re.compile(rf"(?i)\bas\s+(?:an?\s+|the\s+)?(?P<t>[^\u00a6]+?)(?=\s+(?:{_PREP}|from|of|since)\s|\s*[,;\u00a6(]|\s*\.(?:\s|$)|\s*$)")
_AT_RX = re.compile(rf"(?i)\b{_PREP}\s+(?:the\s+|an?\s+)?(?P<c>(?:m/s\b|[A-Z0-9(]).*?)(?=\s+as\s+(?:an?\s+)?|\s+(?:from|since)\s*\u00a6|\s*\u00a6|\s*$)")
_ABBREV_END_RX = re.compile(r"(?i)\b(?:sr|jr|asst|st|dr|mr|ms|no|pvt|ltd|dec|jan|feb|mar|apr|aug|sept?|oct|nov)\.$")


def _join(lines: List[Any], i: int) -> Tuple[str, int]:
    """The sentence that starts on line i (a job sentence may wrap over up to 4 lines)."""
    cv = _cv()
    text, k = lines[i].flat, i + 1
    while k < len(lines) and k - i < 4:
        nxt = lines[k].flat
        if lines[k].marker or _START_RX.match(nxt):
            break
        done = any(d.is_range for d in cv.find_dates(text))
        ended = text.rstrip().endswith(".") and not _ABBREV_END_RX.search(text.rstrip())
        if done and not re.match(r"(?:as\s|[a-z(])", nxt):
            break
        if ended and not done and not cv.find_dates(nxt):
            break
        text, k = cv.join_wrapped(text, nxt), k + 1
    return text, k


def _read(text: str) -> Optional[Dict[str, Any]]:
    """One job sentence -> job, or None when it names no employer / role or no period."""
    cv = _cv()
    dates = [d for d in cv.find_dates(text) if d.is_range]
    if not dates:
        return None
    d = dates[0]
    body = text
    for x in sorted(cv.find_dates(text), key=lambda x: x.pos[0], reverse=True):
        body = body[:x.pos[0]] + " \u00a6 " + body[x.pos[1]:]
    body = re.sub(r"\s+", " ", re.sub(r"(?i)\b(?:from|since)\s*(?=\u00a6)", "", body))
    title = company = location = None
    m = _AS_RX.search(body)
    if m:
        t = m.group("t").strip(" .,-\"'")
        if len(t.split()) <= 8 and (cv._title_score(t) > 0 or len(t.split()) <= 4):
            title = t
    for c in _AT_RX.finditer(body):
        if title and c.group("c").strip().startswith(title):
            continue
        raw = _PREFIX_RX.sub("", c.group("c")).strip()
        name, rest = split_company(raw)
        if name == raw.strip(" ,-;:|") or not rest:
            name = re.split(r"\s*[,(]|\s-\s|\.\s", name)[0] if not _ENDING_RX.search(name) else name
            rest = raw[len(name):]
        name = name.strip(" ,-;:|\"'")
        if not is_junk(name) and len(name.split()) <= 10 and not cv.find_dates(name):
            company, location = name, _city(rest)
            break
    if not company:
        return None
    return {"title": cv.smart_case(title), "company": cv.smart_case(company), "location": location,
            **cv._date_out(d, point_is_start=True), "duration_months": d.months(),
            "employment_type": None, "technologies": [], "description": None, "bullets": [], "_raw": text[:400]}


def sentence_jobs(lines: List[Any], strict: bool = True) -> Optional[List[Dict[str, Any]]]:
    """Jobs of a section written as sentences; the lines between two sentences are the duties of
    the first. strict: None unless every dated line of the section belongs to such a sentence (a
    section with normal job headers is left to the header rules). strict=False: pick the sentences
    out of other text (summary, preamble) and ignore the rest."""
    cv = _cv()
    jobs: List[Dict[str, Any]] = []
    body: List[Any] = []
    before, i = 0, 0

    def close() -> None:
        if jobs and strict:
            jobs[-1]["bullets"] = cv.body_to_bullets(body)
        body.clear()

    while i < len(lines):
        l = lines[i]
        if _START_RX.match(l.flat):
            text, k = _join(lines, i)
            job = _read(text)
            if job:
                close()
                jobs.append(job)
                i = k
                continue
        if strict and any(d.is_range for d in l.dates):
            return None
        if jobs:
            body.append(l)
        else:
            before += 1
        i += 1
    close()
    if not jobs or (strict and before > 1):
        return None
    return jobs
