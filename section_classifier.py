"""
Section-heading classifier for headings the built-in regex does not know
========================================================================

cvparsing.classify_heading (regex, many languages) runs first and is never
overridden. For a heading-looking line it does not recognise, this module tries:

  1. dictionary, exact   section_headings.json (350 variations, editable)
  2. dictionary, fuzzy   spelling slips only ("Profesional Experiance"), ratio >= 0.88
  2b. head noun          the last 1-3 words are a dictionary heading ("Information Technology
                         Professional Summary" -> summary, "Fintech Experience" -> experience)
  3. MiniLM similarity   pretrained all-MiniLM-L6-v2, no training: the heading vs every
                         dictionary heading, best section must win clearly
  4. context check       the lines below: dates + job words -> experience, degree /
                         school -> education, comma lists of skills -> skills ...

Decision (``classify``):
  high     exact / near-exact / strong MiniLM -> assigned (flagged for review when the
           content clearly says another section: never moved silently)
  medium   ambiguous word, weaker fuzzy or MiniLM -> assigned only if the context agrees
  low      -> "unknown": the line is not used as a heading, its text is kept

Every decision is returned as a record (heading, normalised text, section, method,
confidence, context support, decision, review) for metadata.section_detection.

Environment
-----------
CV_SECTION_MINILM   auto | on | off   (default auto: used when torch + transformers are
                    installed; the model, ~90 MB, downloads on first use)
CV_SECTION_HEADINGS path of another heading dictionary (default: section_headings.json)
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("cvparsing.sections")

HERE = Path(__file__).resolve().parent
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"

FUZZY_MIN, FUZZY_HIGH = 0.88, 0.93
MINILM_MIN, MINILM_HIGH, MINILM_MARGIN = 0.60, 0.75, 0.04
CONTEXT_AGREES = 0.30          # medium confidence needs this much support from the content
CONTEXT_STRONG = 0.60          # another section this well supported = contradiction
LOOKAHEAD = 8


# ---------------------------------------------------------------------------
# Dictionary
# ---------------------------------------------------------------------------
class Dictionary:
    def __init__(self, path: Optional[str] = None) -> None:
        import cvparsing as cv
        self.path = Path(path or os.environ.get("CV_SECTION_HEADINGS") or HERE / "section_headings.json")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.entries: Dict[str, Tuple[str, bool]] = {}         # normalised heading -> (section, ambiguous)
        for kind, v in data["sections"].items():
            for h in v.get("headings", []):
                self.entries[cv._norm_heading(h)] = (kind, False)
            for h in v.get("ambiguous", []):
                self.entries[cv._norm_heading(h)] = (kind, True)
        self.names = list(self.entries)

    def exact(self, norm: str) -> Optional[Tuple[str, bool]]:
        return self.entries.get(norm)

    def fuzzy(self, norm: str) -> Optional[Tuple[str, bool, float, str]]:
        """Closest heading with the same number of words (±1): spelling slips only."""
        if len(norm) < 5:
            return None
        n = len(norm.split())
        best: Optional[Tuple[str, bool, float, str]] = None
        for h in self.names:
            if len(h) < 5 or abs(len(h.split()) - n) > 1:
                continue
            r = difflib.SequenceMatcher(None, norm, h).ratio()
            if r >= FUZZY_MIN and (best is None or r > best[2]):
                kind, amb = self.entries[h]
                best = (kind, amb, r, h)
        return best


# ---------------------------------------------------------------------------
# MiniLM (optional, lazy)
# ---------------------------------------------------------------------------
class SemanticMatcher:
    """Cosine similarity of a heading to every dictionary heading, best per section."""

    def __init__(self, dictionary: Dictionary, encoder: Any = None) -> None:
        self.dict = dictionary
        if encoder is None:
            from line_model import MiniLMEncoder          # transformers, frozen, no training
            encoder = MiniLMEncoder(ENCODER)
        self.enc = encoder
        self.kinds = [dictionary.entries[h][0] for h in dictionary.names]
        self.ambig = [dictionary.entries[h][1] for h in dictionary.names]
        self.matrix = self.enc.encode(dictionary.names)       # (n_headings, 384), L2-normalised
        self._cache: Dict[str, Any] = {}

    def scores(self, norm: str) -> List[Tuple[str, float, str]]:
        """[(section, best similarity, closest heading)] sorted best first."""
        if norm not in self._cache:
            v = self.enc.encode([norm])[0]
            self._cache[norm] = self.matrix @ v
        sims = self._cache[norm]
        best: Dict[str, Tuple[float, str]] = {}
        for k, s, h, amb in zip(self.kinds, sims, self.dict.names, self.ambig):
            s = float(s) - (0.05 if amb else 0.0)             # generic words prove less
            if s > best.get(k, (-1.0, ""))[0]:
                best[k] = (s, h)
        return sorted(((k, s, h) for k, (s, h) in best.items()), key=lambda x: -x[1])


_dictionary: Optional[Dictionary] = None
_semantic: Optional[SemanticMatcher] = None
_semantic_failed = False


def get_dictionary() -> Dictionary:
    global _dictionary
    if _dictionary is None:
        _dictionary = Dictionary()
    return _dictionary


_installed = False


def get_semantic() -> Optional[SemanticMatcher]:
    """The MiniLM matcher, loaded on first need; None when switched off or unavailable."""
    global _semantic, _semantic_failed
    if _installed:
        return _semantic                         # set_semantic() wins over the env switch
    mode = os.environ.get("CV_SECTION_MINILM", "auto").strip().lower()
    if mode in ("off", "0", "false", "no") or _semantic_failed:
        return None
    if _semantic is None:
        try:
            _semantic = SemanticMatcher(get_dictionary())
        except Exception as exc:  # noqa: BLE001 - dictionary + context still work
            _semantic_failed = True
            (logger.warning if mode == "on" else logger.info)(
                "MiniLM heading matcher unavailable: %s", exc)
            return None
    return _semantic


def set_semantic(matcher: Optional[SemanticMatcher]) -> None:
    """Install a matcher (tests use a fake encoder); None resets to lazy loading."""
    global _semantic, _semantic_failed, _installed
    _semantic, _semantic_failed, _installed = matcher, False, matcher is not None


# ---------------------------------------------------------------------------
# Context: what the lines under the heading look like
# ---------------------------------------------------------------------------
_CERT_RX = re.compile(r"(?i)\b(?:certif\w*|course|udemy|coursera|nptel|edx|linkedin learning|"
                      r"workshop|training|licen[cs]e\w*)\b")
_AWARD_RX = re.compile(r"(?i)\b(?:award\w*|winner|won|rank\w*|prize|honou?r\w*|scholarship|"
                       r"achiev\w*|recogni[sz]\w*|medal|topper|first place|1st|felicitated)\b")
_PUB_RX = re.compile(r"(?i)\b(?:journal|conference|proceedings|ieee|springer|elsevier|doi|"
                     r"published|publication|vol\.|pp\.)\b")
_ACT_RX = re.compile(r"(?i)\b(?:volunteer\w*|ngo|club|society|committee|member|organi[sz]ed|"
                     r"coordinator|participat\w*|event|fest|council|nss|ncc)\b")
_CONTACT_RX = re.compile(r"(?i)\b(?:date of birth|dob|nationality|marital|gender|address|"
                         r"father'?s name|passport|mobile|phone|e-?mail)\b")
_PROJ_RX = re.compile(r"(?i)\b(?:project|built|developed|implemented|github|tech(?:nologies)?|"
                      r"stack|tools used|module|application|system|website|app)\b")
_INTEREST_RX = re.compile(r"(?i)\b(?:reading|travel\w*|music|sports?|cricket|football|chess|"
                          r"painting|dancing|singing|cooking|photography|gaming|yoga|hobb\w*)\b")
_REF_RX = re.compile(r"(?i)\b(?:references?|referees?|available (?:up)?on request)\b")


def context_lines(lines: List[Any], i: int, used: int = 1) -> List[Any]:
    """The lines under heading ``i`` up to the next heading-looking line (at most LOOKAHEAD)."""
    import cvparsing as cv
    out = []
    for l in lines[i + used:i + used + LOOKAHEAD]:
        if cv.classify_heading(l.flat) or (cv.is_caps(l.flat) and l.nwords <= 3 and not l.dates
                                            and not l.marker and len(out) >= 2):
            break
        out.append(l)
    return out


def context_support(lines: List[Any]) -> Dict[str, float]:
    """Evidence per section type in [0, 1] from the lines under a heading."""
    import cvparsing as cv
    if not lines:
        return {}
    n = len(lines)
    flats = [l.flat for l in lines]
    text = "\n".join(flats)
    words = sum(l.nwords for l in lines)
    ranges = sum(1 for l in lines if any(d.is_range for d in l.dates))
    dated = sum(1 for l in lines if l.dates)
    titles = sum(1 for f in flats if cv._title_score(f) > 0 and len(f.split()) <= 8)
    orgs = sum(1 for f in flats if cv._org_score(f) > 0 and len(f.split()) <= 10)
    bullets = sum(1 for l in lines if l.marker or l.nwords >= 10)
    degrees = sum(1 for f in flats if cv.find_degree(f))
    schools = sum(1 for f in flats if cv.has_institution(f))
    gpa = bool(cv.GPA_RX.search(text))
    items = [p.strip() for f in flats for p in re.split(r"[,;|•]", f) if p.strip()]
    known_skills = sum(1 for p in items if cv.fold(p) in cv.SKILL_TAXONOMY)
    short_items = sum(1 for p in items if len(p.split()) <= 3)
    langs = sum(1 for p in items if cv.fold(re.sub(r"\(.*?\)|[-:].*$", "", p)).strip() in cv.LANGUAGE_NAMES)
    prose = words / n >= 12 and dated == 0

    def clip(x: float) -> float:
        return round(max(0.0, min(1.0, x)), 2)

    return {
        "experience": clip(0.35 * min(ranges, 2) + 0.15 * min(titles, 2) + 0.15 * min(orgs, 2)
                           + 0.1 * min(bullets, 2) - 0.3 * (degrees + schools > ranges)),
        "education": clip(0.3 * min(degrees, 2) + 0.25 * min(schools, 2) + 0.2 * gpa
                          + 0.1 * min(dated, 2)),
        "skills": clip(0.15 * min(known_skills, 4) + 0.05 * min(short_items, 6)
                       - 0.3 * (ranges > 0) - 0.3 * prose),
        "projects": clip(0.12 * len(_PROJ_RX.findall(text)) + 0.05 * min(known_skills, 4)
                         + 0.1 * min(bullets, 2) - 0.2 * (degrees > 0)),
        "summary": clip(0.6 * prose + 0.2 * (n <= 6 and words >= 25) - 0.3 * (ranges > 0)),
        "certifications": clip(0.25 * len(_CERT_RX.findall(text)) - 0.2 * (ranges > 1)),
        "awards": clip(0.25 * len(_AWARD_RX.findall(text))),
        "publications": clip(0.3 * len(_PUB_RX.findall(text))),
        "languages": clip(0.35 * langs),
        "interests": clip(0.2 * len(_INTEREST_RX.findall(text))),
        "activities": clip(0.2 * len(_ACT_RX.findall(text))),
        "volunteer": clip(0.2 * len(_ACT_RX.findall(text))),
        "references": clip(0.5 * bool(_REF_RX.search(text)) + 0.2 * bool(cv.EMAIL_RX.search(text))),
        "contact": clip(0.2 * len(_CONTACT_RX.findall(text)) + 0.3 * bool(cv.EMAIL_RX.search(text))),
        "other": 0.0,
    }


# ---------------------------------------------------------------------------
# Content by meaning (MiniLM): what the LINES of a section are about
# ---------------------------------------------------------------------------
# A few typical lines per section; every line of a section is compared with them.
CONTENT_PROTOTYPES = {
    "experience": ["Software Engineer at Infosys Limited, Pune, Jan 2019 - Present",
                   "Senior Sales Executive, HDFC Bank, June 2016 to March 2019",
                   "Assistant Manager - Operations | Tata Motors | 2015 - 2018",
                   "Responsible for managing a team of 10 people and client deliverables",
                   "Handled customer escalations and achieved monthly sales targets"],
    "education": ["B.Tech in Computer Science, Pune University, 2018, CGPA 8.2",
                  "Master of Business Administration (MBA) in Finance, 2020",
                  "HSC, Maharashtra State Board, 2014, 78%",
                  "Bachelor of Commerce from Mumbai University with first class"],
    "skills": ["Python, Java, SQL, Excel, Power BI", "MS Office, Tally ERP, Advanced Excel",
               "Communication, leadership, team management, problem solving",
               "AutoCAD, Revit, SketchUp, Photoshop"],
    "summary": ["Result-oriented professional with 6 years of experience in sales and marketing, "
                "seeking a challenging role in a growing organisation",
                "Motivated graduate looking for an opportunity to apply my skills and grow with the company"],
    "projects": ["Developed an inventory management system using React and Node.js",
                 "Project: Online Food Ordering App - built the backend with Django and MySQL",
                 "Final year project on machine learning based crop prediction"],
    "certifications": ["AWS Certified Solutions Architect - Associate, Amazon Web Services, 2021",
                       "Completed Google Digital Marketing certification course on Coursera",
                       "Six Sigma Green Belt training certificate"],
    "languages": ["English, Hindi, Marathi", "English - fluent, German - basic"],
    "contact": ["Date of Birth: 12/05/1995", "Nationality: Indian, Marital Status: Single",
                "Address: 21, MG Road, Pune 411001", "Father's Name: Ramesh Patil"],
    "interests": ["Reading books, travelling, playing cricket and listening to music"],
    "awards": ["Won first prize in the national level hackathon", "Received best employee award in 2020"],
}
CONTENT_MIN, CONTENT_MARGIN = 0.40, 0.04


def content_vote(texts: List[str]) -> Optional[Dict[str, float]]:
    """Share of the lines whose meaning is closest to each section type (MiniLM), or None
    when MiniLM is not available. A line votes only when it is clearly closest to one type."""
    sem = get_semantic()
    if sem is None or not texts:
        return None
    import numpy as np
    proto = getattr(sem, "_content", None)
    if proto is None:
        kinds, sents = [], []
        for k, lst in CONTENT_PROTOTYPES.items():
            kinds += [k] * len(lst)
            sents += lst
        proto = (kinds, sem.enc.encode(sents))
        sem._content = proto
    kinds, mat = proto
    texts = [t for t in texts if len(t.split()) >= 2][:40]
    if not texts:
        return None
    sims = sem.enc.encode(texts) @ mat.T                    # (lines, prototypes)
    votes: Dict[str, float] = {}
    for row in sims:
        best: Dict[str, float] = {}
        for k, v in zip(kinds, row):
            best[k] = max(best.get(k, -1.0), float(v))
        ranked = sorted(best.items(), key=lambda x: -x[1])
        if ranked[0][1] >= CONTENT_MIN and ranked[0][1] - ranked[1][1] >= CONTENT_MARGIN:
            votes[ranked[0][0]] = votes.get(ranked[0][0], 0) + 1
    return {k: round(v / len(texts), 2) for k, v in votes.items()}


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------
def head_noun(norm: str, d: "Dictionary") -> Optional[Tuple[str, bool, str]]:
    """English headings end in the word that names the section: "Information Technology
    Professional Summary" is a summary, whatever the words before it say (MiniLM averages
    all the words and can be pulled the wrong way). -> (section, ambiguous, matched tail)."""
    words = norm.split()
    if len(words) < 2 or set(words) & _ENTRY_LABEL_WORDS:
        return None                          # "Roles and Projects:" is a label inside a job
    for n in (3, 2, 1):
        if len(words) > n:
            tail = " ".join(words[-n:])
            hit = d.exact(tail)
            if hit and not hit[1]:           # a generic tail ("exposure") proves nothing
                return hit[0], hit[1], tail
    return None


_ENTRY_LABEL_WORDS = {"role", "roles", "responsibility", "responsibilities", "duties", "duty",
                      "tasks", "task", "client", "clients", "result", "kra", "kras", "handled"}


def classify(heading: str, below: List[Any], use_semantic: bool = True) -> Dict[str, Any]:
    """Classify an unrecognised heading -> record with ``section`` (None = unknown)."""
    import cvparsing as cv
    d = get_dictionary()
    norm = cv._norm_heading(heading)
    rec: Dict[str, Any] = {"heading": heading, "normalized": norm, "section": None,
                           "method": None, "matched": None, "confidence": 0.0,
                           "context_support": None, "decision": "unknown", "review": False,
                           "reason": ""}
    if not norm or cv._SUBLABEL_RX.fullmatch(norm):
        rec["reason"] = "label inside an entry (responsibilities / duties), not a section"
        return rec

    kind, conf, method, matched, amb = None, 0.0, None, None, False
    hit = d.exact(norm)
    if hit:
        kind, amb = hit
        conf, method, matched = (0.70 if amb else 0.95), "dictionary_exact", norm
    else:
        fz = d.fuzzy(norm)
        if fz:
            kind, amb, ratio, matched = fz
            conf, method = round(ratio * (0.8 if amb else 1.0), 3), "dictionary_fuzzy"
    if kind is None and use_semantic:          # same guard as MiniLM: never on entry lines
        hn = head_noun(norm, d)
        if hn:
            kind, amb, matched = hn
            conf, method = (0.65 if amb else 0.85), "head_noun"
    second = None
    if kind is None and use_semantic:
        sem = get_semantic()
        if sem is not None:
            ranked = sem.scores(norm)
            if ranked:
                kind, s, matched = ranked[0]
                second = ranked[1][1] if len(ranked) > 1 else 0.0
                conf, method = round(s, 3), "minilm"
                if s - second < MINILM_MARGIN:
                    conf = round(min(conf, MINILM_HIGH - 0.01), 3)   # no clear winner: medium at most
    rec.update(method=method, matched=matched, confidence=conf)
    if kind is None:
        rec["reason"] = "not in the dictionary" + ("" if use_semantic else " (MiniLM not used here)")
        return rec

    support = context_support(below)
    mine = support.get(kind, 0.0)
    rival = max(((k, v) for k, v in support.items() if k != kind), key=lambda x: x[1], default=(None, 0.0))
    rec["context_support"] = mine
    contradicted = rival[1] >= CONTEXT_STRONG and mine < 0.2 and kind != "other"

    if method == "dictionary_exact" and not amb:
        band = "high"
    elif method == "dictionary_fuzzy" and conf >= FUZZY_HIGH:
        band = "high"
    elif method == "minilm" and conf >= MINILM_HIGH:
        band = "high"
    elif method == "head_noun" and not amb:
        band = "high"
    elif method == "minilm" and conf < MINILM_MIN:
        band = "low"
    else:
        band = "medium"
    rec["band"] = band

    if band == "high":
        rec.update(section=kind, decision="assigned",
                   reason=f"{method} match '{matched}' ({conf:.2f})")
        if contradicted:
            rec.update(review=True, reason=rec["reason"] + f"; but the content looks like "
                                                           f"{rival[0]} ({rival[1]:.2f}): check it")
    elif band == "medium":
        if mine >= CONTEXT_AGREES and not contradicted:
            rec.update(section=kind, decision="assigned",
                       reason=f"{method} match '{matched}' ({conf:.2f}) confirmed by the content "
                              f"({mine:.2f})")
        else:
            rec.update(decision="unknown",
                       reason=f"{method} match '{matched}' ({conf:.2f}) not confirmed by the content "
                              f"({kind} {mine:.2f}" + (f", {rival[0]} {rival[1]:.2f}" if rival[0] else "")
                              + ")")
    else:
        rec["reason"] = f"best guess {kind} ({conf:.2f}) is too weak"
    return rec
