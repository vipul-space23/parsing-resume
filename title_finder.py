"""Job title (and employer) written inside a sentence.

"Currently working as English teacher in ABC Public School since June 2019, teaching ..."
-> title "English Teacher", company "ABC Public School". Used by relations.py only when the
entry has no proper title; the sentence itself always stays in the description.

  1. a phrase that says what the person IS: "working as", "joined as", "promoted to",
     "position of", "designation:", "I am a" (never "reported to the Finance Manager")
  2. the words after it, up to the first word that ends a title ("in", "at", "since", ",")
  3. the words must hold a known title word, or be marked TITLE by NER, or be close in
     meaning to real job titles (JobBERT when loaded, else MiniLM). These models cannot
     cut words out of a sentence, so they only judge the phrase found in 1-2.

Nothing is guessed: a title that is not written is not returned. ``CV_DESC_TITLE=off``
disables it.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List, Optional

_ART = r"(?:\s+(?:an?|the|our|their)\b)?"
_AS = r"(?P<gap>\s+(?:with|at|for|in)\s+[^,;.]{2,50}?)?\s+(?:as|like)\b"
_PROMOTED_RX = re.compile(
    rf"(?i)\b(?:promoted|promotion|elevated|redesignated|re-designated)"
    rf"(?:\s+(?:in|within|after)\s+[^,;.]{{2,30}}?)?\s+(?:to|as)\b"
    rf"(?:\s+(?:the\s+)?(?:position|post|role|level|rank)\s+of)?{_ART}")
_HELD_RX = re.compile(
    rf"(?i)(?:\b(?:work(?:ing|ed|s)?|serv(?:ing|ed)|employed|engaged|associated|join(?:ed|ing)|"
    rf"hired|appointed|designated|recruited|started){_AS}{_ART}"
    rf"|\b(?:in|at|on|to|for|hold(?:ing)?|held)\s+(?:the\s+|my\s+)?(?:position|post|role|capacity|designation)"
    rf"\s+(?:of|as){_ART}"
    rf"|\b(?:designation|job\s+title|position|role)\s*(?::-?|\bis\b|\bwas\b){_ART}"
    rf"|\bI(?:\s+am|\s*['\u2019]m|\s+was)(?:\s+(?:currently|presently|now))?\s+an?\b)")
_CURRENT_RX = re.compile(r"(?i)\b(?:curr?ently|presently|now|at\s+present|till\s+date)\b")
# the sentence is about somebody else: "trained juniors to work as ...", "... who worked as ..."
_OTHERS_RX = re.compile(
    r"(?i)\b(?:who|whom|they|he|she|them|candidates?|juniors?|subordinates|students|team\s+members?|"
    r"mentees?|employees|staff|people|someone|trained|helped|hiring)\b[^.;]*$")
_STOP = set("in at for with from since to till until on by under where who which that while when during "
            "within through via having handling doing managing responsible reporting involved "
            "looking taking working worked is was were has have had till my our their his her "
            "or between under as per based over after before the a an i he she we they it".split())
_LINK = {"and", "of", "&", "cum", "-", "/"}
# title words that prove nothing alone ("worked as a member", "as a volunteer")
_WEAK = set("member staff employee expert student worker chair stage charge cadre partner resident "
            "lead head assistant associate senior junior fellow captain team key part".split())
_QUOTES = "\"'\u201c\u201d\u2018\u2019\u00ab\u00bb*"
_SMALL = {"of", "and", "cum", "the"}

TITLE_PROTOTYPES = ["English teacher", "software engineer", "accountant", "sales executive", "HR manager",
                    "civil site engineer", "staff nurse", "data entry operator", "office assistant",
                    "graphic designer", "security guard", "store keeper", "telecaller", "quality inspector",
                    "relationship manager", "business analyst", "legal counsel", "machine fitter"]
NOT_TITLE_PROTOTYPES = ["team", "a single point of contact", "part of the project", "a bridge between teams",
                        "backup support", "an individual contributor", "per customer requirement",
                        "full time", "a fresher", "an organisation", "hard working and honest person",
                        "a product", "a company", "quick learner", "a group", "the first step"]
_MIN, _MARGIN = 0.50, 0.12


def enabled() -> bool:
    return os.environ.get("CV_DESC_TITLE", "on").strip().lower() not in ("0", "off", "false", "no")


def _means_title(phrase: str) -> bool:
    """MiniLM: is the phrase closer to job titles than to other things said after "as"?"""
    import section_classifier as sc
    sem = sc.get_semantic()
    if sem is None:
        return False
    proto = getattr(sem, "_titles", None)
    if proto is None:
        proto = sem._titles = (sem.enc.encode(TITLE_PROTOTYPES), sem.enc.encode(NOT_TITLE_PROTOTYPES))
    v = sem.enc.encode([phrase])[0]
    yes, no = float((proto[0] @ v).max()), float((proto[1] @ v).max())
    return yes >= _MIN and yes - no >= _MARGIN


def _is_title(phrase: str, judge: Any) -> bool:
    """JobBERT (title_validator.Judge) when it is loaded, else MiniLM."""
    vote = judge.vote(phrase) if judge is not None else None
    return vote == "strong" if vote else _means_title(phrase)


def _case(words: List[str]) -> str:
    return " ".join(w if not w.islower() or (w in _SMALL and i) else w[0].upper() + w[1:]
                    for i, w in enumerate(words))


def _phrase(rest: str) -> tuple:
    """Words after the cue that can belong to a title, and the text after them."""
    words, pos = [], 0
    for m in re.finditer(r"\S+", rest):
        raw = m.group()
        w = raw.strip(_QUOTES + "()")
        bare = w.rstrip(".,;:-\u2013" + _QUOTES)
        if not bare or raw.startswith("(") or re.search(r"\d{2,}", bare) or len(words) >= 8:
            if not bare and raw.strip(_QUOTES) == "" and not words:
                continue
            break
        if bare.lower() in _STOP:
            break
        words.append(bare)
        pos = m.end()
        if bare != w or (raw[-1] in _QUOTES + ")" and len(words) > 1):
            break                                        # "teacher," / 'Executive"'
    return words, rest[pos:]


def _title(words: List[str], ner_titles: Iterable[str], judge: Any = None) -> Optional[tuple]:
    """(title, how many words it took)."""
    import cvparsing as cv
    low = [re.sub(r"[^a-z/&-]", "", w.lower()) for w in words]

    def is_title_word(t: str) -> bool:
        return any(cv._title_score(p) >= 3 for p in re.split(r"[/&-]", t) if p)

    hits = [i for i, t in enumerate(low) if is_title_word(t)]
    if hits:
        # "teacher and handling classes": only a joined second title is kept
        end = hits[0]
        for h in hits[1:]:
            if not any(x in ("and", "&") for x in low[end + 1:h]) or h - end == 2 or \
                    all(x not in ("and", "&") for x in low[end + 1:end + 2]):
                end = h
        if end + 1 < len(low) and low[end + 1] == "of" and end + 2 < len(words) \
                and low[end] in ("head", "director", "president", "vp", "dean", "chief"):
            end = min(len(words), end + 4) - 1           # "Head of Marketing"
            while low[end] in _LINK:
                end -= 1
        elif end + 1 < len(low) and re.fullmatch(r"i{1,3}|iv", low[end + 1]):
            end += 1                                     # "Engineer II"
        out = words[:end + 1]
        if len(out) == 1 and low[0] in _WEAK or all(t in _WEAK or t in _LINK for t in low[:end + 1]) \
                and set(low[:end + 1]) & {"member", "part", "key"}:
            return None
        return _case(out), len(out)
    while words and low[-1] in _LINK:
        words, low = words[:-1], low[:-1]
    cut = next((i for i, t in enumerate(low) if t in ("and", "&")), len(words))
    words = words[:cut]
    if not words or len(words) > 4:
        return None
    text = " ".join(words)
    if any(text.lower() == (t or "").strip().lower() for t in ner_titles) or _is_title(text, judge):
        return _case(words), len(words)
    return None


_COMPANY_RX = re.compile(r"^[\s\"'\u201d\u2019,]*(?P<p>in|at|with|for|@)\s+(?:the\s+)?(?:M/[sS]\.?\s*)?(?P<c>[A-Z0-9].*)")
_COMPANY_END = re.compile(r"(?i)\s+(?:(?:since|from|as|at|in|till|until|where|which|who|during|having|handling)\b|and\s+(?=[a-z]+ing\b)|"
                          r"for\s+(?=\d|the\b|last\b|past\b|two\b|three\b)|on\s)|[,;(|]|\.(?=\s+[A-Z][a-z]+ed\b)|\s+-\s*")


def _company(rest: str) -> Optional[str]:
    import cvparsing as cv
    m = _COMPANY_RX.match(rest)
    if not m:
        return None
    text = m.group("c")
    for d in cv.find_dates(text):
        if d.pos:
            text = text[:d.pos[0]]
        break
    c = _COMPANY_END.split(text, maxsplit=1)[0].strip(" .\"'\u201c\u201d")
    c = re.sub(r"(?i)(?:\s+(?:to|and|of|in|at|from|for|with|as|the))+$", "", c)
    if c.lower().endswith(("ltd", "inc", "co", "corp")) and c + "." in text:
        c += "."
    words = c.split()
    if not words or len(words) > 9 or re.search(
            r"(?i)\b(?:department|dept|team|division|project|field|sector|industry)$", c):
        return None
    # a place, a department or a field is not an employer ("in Pune", "in Finance")
    if not (cv._org_score(c) >= 2 or cv.has_institution(c)):
        if m.group("p") == "in" or len(words) < 2 or re.fullmatch(r"[A-Z]\.\s?[A-Z]\.?", words[-1]) or \
                cv.parse_location(c, allow_single=True) or \
                cv.parse_location(words[0].strip(","), allow_single=True) or \
                not all(w[0].isupper() or not w[0].isalpha() or w in ("of", "and") for w in words):
            return None
    return c


def find(text: str, ner_titles: Iterable[str] = (), judge: Any = None) -> List[Dict[str, Any]]:
    """Every title the sentence gives to the person: {title, company, kind, current}."""
    out = []
    text = re.sub(r"\s+", " ", text or "")
    for kind, rx in (("promoted", _PROMOTED_RX), ("held", _HELD_RX)):
        for m in rx.finditer(text):
            start = max(text.rfind(". ", 0, m.start()), text.rfind("; ", 0, m.start())) + 1
            before = text[start:m.start()]
            if _OTHERS_RX.search(before):
                continue
            words, _ = _phrase(text[m.end():])
            got = _title(words, ner_titles, judge)
            if not got:
                continue
            title, n = got
            rest = text[m.end():]
            ends = [w.end() for w in re.finditer(r"\S+", rest) if w.group().strip(_QUOTES + "().,;:")]
            stop = ends[n - 1]
            while stop and rest[stop - 1] in ",;.":       # keep the comma for the company check
                stop -= 1
            out.append({"title": title, "company": _company(rest[stop:]) or _company(m.groupdict().get("gap") or ""),
                        "kind": kind, "pos": m.start(),
                        "current": bool(_CURRENT_RX.search(before[-30:] + m.group()))})
    return sorted(out, key=lambda x: x["pos"])


_LABEL_RX = re.compile(r"(?i)^\s*(?:(?:function|job)\s+)?(?:designation|title|position|role)\s*(?::\s*-?|-)\s*(?=\S)")


def shorten(title: str, found: str) -> Optional[str]:
    """The header's title without the sentence around it, or None when it is fine as it is.
    "Role: Project Manager & QA" only loses its label; "Manager Sales", "Area Supervisor (BD)"
    and "Receptionist cum Admin" are complete titles and stay."""
    bare = _LABEL_RX.sub("", title).strip().rstrip(".")
    i = bare.lower().find(found.lower())
    if i < 0:
        return found
    rest = bare[i + len(found):].strip()
    tail = re.match(r"(?i)(?:in|at|with|for|from|since|under|to|on|where|who|and\s+\w+ing)\b|,", rest)
    if i == 0 and not tail:
        return bare if bare != title.strip() else None
    return found


def split_title(title: str) -> Optional[Dict[str, Any]]:
    """'English Teacher in New Horizon School' -> title + company; None when the part after
    "in / at / for" is not clearly an employer ("Officer in Charge", "Teacher for Maths")."""
    got = next((f for f in find("worked as " + (title or "")) if f["pos"] == 0), None)
    return got if got and got["company"] and len(got["title"]) < len(title) else None


def best(texts: List[str], ner_titles: Iterable[str] = (), judge: Any = None) -> Optional[Dict[str, Any]]:
    """The title to use for one job: the last promotion, else the "currently" one, else the first."""
    found = [dict(f, text=t, index=i) for i, t in enumerate(texts) for f in find(t, ner_titles, judge)]
    if not found:
        return None
    promoted = [f for f in found if f["kind"] == "promoted"]
    if promoted:
        return promoted[-1]
    top = next((f for f in found if f["current"]), found[0])
    top["others"] = sorted({f["title"] for f in found if f["title"].lower() != top["title"].lower()})
    return top
