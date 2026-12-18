"""GLiNER on the Experience section: job title, company, date and location in any text.

Model: urchade/gliner_medium-v2.1 (Apache-2.0; v0 / v1 are non-commercial, do not use them).
NER (ner_refiner.py) reads mainly an entry's header; GLiNER also reads its description and
bullets, so it helps with jobs written as paragraphs.

Two parts:
  ``GLiNERRefiner.refine``  runs after NER: predicts per entry, changes nothing, keeps the result
                            in ``entry["_gliner"]`` and ``metadata.gliner``
  ``apply``                 called by relations.py AFTER its own rules: fills what is still empty,
                            or replaces a value that fails a check. The model's confidence alone
                            is never a reason. A title needs a place in the text that says it is
                            this person's job (header, "worked as", next to the company / date),
                            must not belong to somebody else ("reported to the Finance Manager")
                            and must not be rejected by JobBERT (title_validator.py).

Settings: model_config.json ("gliner"). ``CV_GLINER=on`` / ``CV_JOBBERT=on`` load the models
(run.bat ner sets both); a model that cannot load is a warning, the rules go on without it.
"""
from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import evidence
import title_finder
from title_validator import Judge, TitleValidator, load_config

logger = logging.getLogger("cvparsing.gliner")

ROOT = Path(__file__).resolve().parent
KIND = {"job title": "title", "company name": "company", "date": "date", "location": "location"}

_HOSPITAL_RX = re.compile(r"(?i)\b(?:hospital|clinic|nursing\s+home|medical\s+cent(?:re|er))\b")
# the title after these words is somebody else's
_OTHERS_RX = re.compile(
    r"(?i)\b(?:report(?:ed|ing|s)?(?:\s+directly)?\s+to|assist(?:ed|ing)|support(?:ed|ing)|coordinat(?:ed|ing|ion)|"
    r"liais(?:ed|ing|on)|interact(?:ed|ing|ion)?|collaborat(?:ed|ing|ion)|work(?:ed|ing)?\s+(?:closely\s+)?(?:with|under)|"
    r"under\s+(?:the\s+)?(?:guidance|supervision|leadership)|train(?:ed|ing)|mentor(?:ed|ing)|guid(?:ed|ing|ance)|"
    r"supervis(?:ed|ing)|manag(?:ed|ing)|handl(?:ed|ing)|led|leading|hir(?:ed|ing)|recruit(?:ed|ing|ment)|"
    r"interview(?:ed|ing)|consist(?:ed|ing|s)|team\s+of|clients?|customers?|who|they)\b")
_AS_RX = re.compile(r"(?i)(?<!such )\bas\b(?!\s+(?:per|well|a\s+result|part))(?:\s+(?:an?|the))?")
_JOINED_RX = re.compile(
    r"(?i)\b(?:join(?:ed|ing)?|work(?:ed|ing|s)?|employ(?:ed|ee|er)|associated|serv(?:ed|ing)|intern(?:ed|ing|ship)|"
    r"start(?:ed|ing)|began|career|organi[sz]ation|company|employer)\b[^.;]{0,45}$")
# the name after these words is a client, a tool or a partner, not the employer
_NOT_EMPLOYER_RX = re.compile(
    r"(?i)\b(?:clients?|customers?|vendors?|coordinat\w*|collaborat\w*|liais\w*|projects?|tools?|using|software|"
    r"such\s+as|like|including|report\w*\s+to|products?\s+of)\b[^,;.]{0,30}$")
# a label that the rules took as a value
_LABEL_ONLY_RX = re.compile(
    r"(?i)^(?:period|duration|role|designation|position|scope\s+of\s+work|responsibilit(?:y|ies)|key\s+skills?|"
    r"job\s+profile|company(?:\s+name)?|organi[sz]ation(?:\s+name)?|client|project|location|department|"
    r"roles?\s+(?:and|&)\s+responsibilities|description|from|present|till\s+date)\s*[:\-]*$")
_NO_BREAK_RX = re.compile(r"(?i)\b(?:pvt|mr|mrs|ms|dr|sr|jr|st|no|m/s)$")


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------
class GLiNERModel:
    """Loaded once at start-up from a local folder."""

    name = "urchade/gliner_medium-v2.1"

    def __init__(self, cfg: Dict[str, Any]) -> None:
        folder = ROOT / cfg["model_dir"]
        if not (folder / "gliner_config.json").exists():
            raise FileNotFoundError(f"GLiNER not found in {folder}")
        from gliner import GLiNER

        self.cfg = cfg
        self.model = GLiNER.from_pretrained(str(folder))
        self.model.eval()

    def predict(self, texts: List[str]) -> List[List[Dict[str, Any]]]:
        if not texts:
            return []
        return self.model.inference(texts, list(KIND), threshold=float(self.cfg["threshold"]),
                                    batch_size=int(self.cfg["batch_size"]))


def _entry_text(entry: Dict[str, Any]) -> Tuple[str, int]:
    """The entry as one text (header lines, description, bullets) and the header's length."""
    head = (entry.get("_raw") or "").strip()
    rest = [entry.get("description") or ""] + [b for b in entry.get("bullets") or [] if isinstance(b, str)]
    body = "\n".join(re.sub(r"\s+", " ", x).strip() for x in rest if x and x.strip())
    return (head + "\n" + body if head else body), len(head)


def _chunks(text: str, max_words: int) -> List[Tuple[int, str]]:
    """(offset, piece) of at most ``max_words``: GLiNER cuts off longer texts."""
    out: List[Tuple[int, str]] = []
    start = end = words = 0
    for m in re.finditer(r"[^\n]+", text):
        n = len(re.findall(r"\w+|[^\w\s]", m.group()))
        if words and words + n > max_words:
            out.append((start, text[start:end]))
            start, words = m.start(), 0
        if n > max_words:                                  # one very long paragraph
            toks = list(re.finditer(r"\w+|[^\w\s]", m.group()))
            for i in range(0, n, max_words):
                a = m.start() + toks[i].start()
                b = m.start() + toks[min(i + max_words, n) - 1].end()
                out.append((a, text[a:b]))
            start, end, words = m.end(), m.end(), 0
            continue
        if not words:
            start = m.start()
        end, words = m.end(), words + n
    if words:
        out.append((start, text[start:end]))
    return out


class GLiNERRefiner:
    """``model`` or ``validator`` may be None: each works without the other."""

    kind = "gliner"

    def __init__(self, model: Any = None, validator: Any = None, cfg: Optional[Dict[str, Any]] = None) -> None:
        self.model = model
        self.validator = validator
        self.cfg = cfg or load_config("gliner")

    def refine(self, result: Dict[str, Any]) -> None:
        if self.validator is not None:                     # used by relations.py and evidence.py
            result["_jobbert"] = Judge(self.validator)
        if self.model is None:
            return
        started = time.time()
        jobs, pieces = [], []
        for i, entry in enumerate(result.get("experience") or []):
            text, head = _entry_text(entry)
            jobs.append((i, entry, text, head))
            pieces += [(len(jobs) - 1, off, piece) for off, piece in
                       _chunks(text, int(self.cfg["max_words"]))[:int(self.cfg["max_chunks_per_job"])]]
        found: Dict[int, List[Dict[str, Any]]] = {}
        for (j, off, _), ents in zip(pieces, self.model.predict([p for _, _, p in pieces])):
            for e in ents:
                kind = KIND.get(e["label"])
                if kind:
                    found.setdefault(j, []).append(
                        {"kind": kind, "text": e["text"].strip(), "score": round(float(e["score"]), 3),
                         "start": off + int(e["start"]), "end": off + int(e["end"]), "decision": ""})
        shown = []
        for j, (i, entry, text, head) in enumerate(jobs):
            ents = sorted(found.get(j, []), key=lambda e: e["start"])
            entry["_gliner"] = {"text": text, "head": head, "ents": ents, "cfg": self.cfg}
            shown.append({"field": f"experience[{i}]", "entities": ents})      # same objects: decisions show up
        result["metadata"]["gliner"] = {"model": getattr(self.model, "name", "gliner"),
                                        "threshold": self.cfg["threshold"], "entries": shown,
                                        "seconds": round(time.time() - started, 2)}


# ---------------------------------------------------------------------------
# evidence around a candidate
# ---------------------------------------------------------------------------
def _sentence(g: Dict[str, Any], pos: int) -> Tuple[int, int]:
    """(start, end) of the sentence at ``pos``; the header counts as one."""
    text, head = g["text"], g["head"]
    if pos < head:
        return 0, head
    lo, hi = head, len(text)
    for m in re.finditer(r"\n|;\s+|\.\s+(?=[A-Z])", text):
        if m.start() < head or (m.group()[0] == "." and _NO_BREAK_RX.search(text[max(0, m.start() - 6):m.start()])):
            continue
        if m.end() <= pos:
            lo = m.end()
        else:
            hi = m.start()
            break
    return lo, hi


def _last(rx: "re.Pattern", s: str) -> int:
    return max((m.end() for m in rx.finditer(s)), default=-1)


def _whose(before: str) -> str:
    """'own' ("worked as a"), 'promoted', 'other' ("reported to the") or '' (nothing says)."""
    promoted = _last(title_finder._PROMOTED_RX, before)
    own = max(promoted, _last(title_finder._HELD_RX, before), _last(_AS_RX, before))
    other = _last(_OTHERS_RX, before)
    if other > own:
        return "other"
    if own >= 0 and len(before) - own <= 40:
        return "promoted" if promoted == own else "own"
    return ""


def _overlap(a: str, b: str) -> bool:
    a, b = evidence.norm(a), evidence.norm(b)
    return bool(a and b) and (a == b or (a in b and len(a) >= 0.6 * len(b)) or (b in a and len(b) >= 0.6 * len(a)))


def _is_employer_kind(cv, e: Dict[str, Any]) -> bool:
    """GLiNER calls schools and hospitals "location"; the name shows that they can employ."""
    return e["kind"] == "company" or (e["kind"] == "location" and bool(
        cv.has_institution(e["text"]) or _HOSPITAL_RX.search(e["text"])))


def _next_to(g: Dict[str, Any], e: Dict[str, Any], kinds: Tuple[str, ...], dist: int = 120) -> bool:
    lo, hi = _sentence(g, e["start"])
    return any(o is not e and o["kind"] in kinds and lo <= o["start"] < hi
               and min(abs(o["start"] - e["end"]), abs(e["start"] - o["end"])) <= dist for o in g["ents"])


def _titles(cv, g: Dict[str, Any], judge: Optional[Judge]) -> List[Dict[str, Any]]:
    """Titles with evidence that they are this person's, best first."""
    from ner_refiner import validate
    from relations import _verb_led
    out = []
    for e in g["ents"]:
        if e["kind"] != "title":
            continue
        text = e["text"].strip(" .,;:-\"'")
        lo, _ = _sentence(g, e["start"])
        header = e["start"] < g["head"]
        whose = _whose(g["text"][lo:e["start"]]) if not header else ""
        ok, why = validate("title", text)
        word = cv._title_score(text) >= 3
        if not ok or _verb_led(text):
            e["decision"] = "rejected: " + (why or "reads like a responsibility")
        elif not word and (cv._org_score(text) >= 3 or cv.has_institution(text)):
            e["decision"] = "rejected: is a company or school"
        elif whose == "other":
            e["decision"] = "rejected: somebody else's title"
        elif not (header or whose or _next_to(g, e, ("company", "date"))):
            e["decision"] = "rejected: nothing near it says this was the person's job"
        else:
            vote = judge.vote(text) if judge else None
            if vote == "weak":
                e["decision"] = "rejected: JobBERT finds no similar job title"
            elif vote is None and not word and e["score"] < float(g["cfg"]["strong"]):
                e["decision"] = "rejected: no known title word and a low score"
            else:
                low, _ = _sentence(g, e["start"])
                current = bool(title_finder._CURRENT_RX.search(g["text"][low:e["start"]]))
                out.append({"ent": e, "value": title_finder._case(text.split()), "whose": whose,
                            "rank": (header, whose == "promoted", current, whose == "own", e["score"], -e["start"])})
    return sorted(out, key=lambda c: c["rank"], reverse=True)


def _companies(cv, g: Dict[str, Any], title: Optional[str]) -> List[Dict[str, Any]]:
    """Employers with evidence, best first (the one in the title's own sentence wins)."""
    from ner_refiner import validate
    title_at = [_sentence(g, e["start"]) for e in g["ents"]
                if e["kind"] == "title" and title and _overlap(e["text"], title)]
    out = []
    for e in g["ents"]:
        if not _is_employer_kind(cv, e):
            continue
        text = e["text"].strip(" ,;:-\"'")
        lo, hi = _sentence(g, e["start"])
        before = g["text"][max(lo, e["start"] - 80):e["start"]]
        header = e["start"] < g["head"]
        named = cv._org_score(text) >= 2 or cv.has_institution(text) or _HOSPITAL_RX.search(text)
        joined = bool(_JOINED_RX.search(before))
        ok, why = validate("company", text)
        if not ok:
            e["decision"] = f"rejected: {why}"
        elif cv._title_score(text) >= 3 and not named:
            e["decision"] = "rejected: is a job title"
        elif _NOT_EMPLOYER_RX.search(before):
            e["decision"] = "rejected: a client, tool or partner"
        elif not (header or joined or _next_to(g, e, ("title", "date"))):
            e["decision"] = "rejected: nothing near it says this was the employer"
        elif not named and e["score"] < float(g["cfg"]["strong"]):
            e["decision"] = "rejected: no company word and a low score"
        else:
            out.append({"ent": e, "value": text,
                        "rank": ((lo, hi) in title_at, header, joined, e["score"], -e["start"])})
    return sorted(out, key=lambda c: c["rank"], reverse=True)


# ---------------------------------------------------------------------------
# when is a rule value wrong enough to be replaced
# ---------------------------------------------------------------------------
def _labelled(g: Dict[str, Any], value: str) -> Optional[Dict[str, Any]]:
    """GLiNER's strongest reading of exactly this text."""
    v = evidence.norm(value)
    return max((e for e in g["ents"] if evidence.norm(e["text"]) == v), key=lambda e: e["score"], default=None)


def _title_problem(cv, g, title: Optional[str], judge: Optional[Judge]) -> Optional[str]:
    from ner_refiner import validate
    if not title:
        return "empty"
    if _LABEL_ONLY_RX.match(title.strip()):
        return "is only a label"
    ok, why = validate("title", title)
    if not ok:
        return why
    if cv._title_score(title) < 3:
        if cv._org_score(title) >= 3 or cv.has_institution(title):
            return "is a company name"
        read = _labelled(g, title)                        # two models and no title word
        if read and read["kind"] != "title" and judge and judge.vote(title) == "weak":
            return f"has no title word, GLiNER reads it as {read['kind']} and JobBERT finds no similar title"
    return None


def _company_problem(cv, g, company: Optional[str]) -> Optional[str]:
    from ner_refiner import validate
    from relations import _bad_company
    if not company:
        return "empty"
    if _LABEL_ONLY_RX.match(company.strip()):
        return "is only a label"
    if _bad_company(company, None):
        return "is part of a sentence"
    ok, why = validate("company", company)
    if not ok:
        return why
    if cv._title_score(company) >= 3 and not cv._org_score(company) and not cv.has_institution(company):
        read = _labelled(g, company)
        if read and read["kind"] == "title":
            return "is a job title"
    return None


def _keep_text(entry: Dict[str, Any], old: Optional[str]) -> None:
    """A replaced sentence is not lost: it goes to the bullets."""
    if not old or len(old.split()) < 5:
        return
    bullets = entry.get("bullets") if isinstance(entry.get("bullets"), list) else []
    if not any(evidence.norm(old) in evidence.norm(b) for b in bullets if isinstance(b, str)):
        entry["bullets"] = [old] + bullets


# ---------------------------------------------------------------------------
# decision (called by relations.py for every experience entry)
# ---------------------------------------------------------------------------
def apply(entry: Dict[str, Any], p: str, a: Optional[int], doc: Any, log: Any, judge: Optional[Judge]) -> None:
    g = entry.get("_gliner")
    if not g or not g["ents"]:
        return
    import cvparsing as cv

    def put(field: str, old: Any, new: Any, problem: str, ent: Dict[str, Any], extra: str = "") -> None:
        line = doc.ix.find(str(new), a or 0)
        log.change(f"{p}.{field}", old, new, f"GLiNER {ent['score']:.2f}{extra}; the rule value "
                   + ("was empty" if problem == "empty" else problem), line)
        log.changes[-1]["source"] = "gliner"
        log.review = [r for r in log.review if r["field"] != f"{p}.{field}"]
        ent["decision"] = f"used for {field}"

    # -- title --------------------------------------------------------------------
    titles = _titles(cv, g, judge)
    old = entry.get("title")
    problem = _title_problem(cv, g, old, judge)
    if problem:
        c = next((c for c in titles if evidence.norm(c["value"]) not in
                  (evidence.norm(old or ""), evidence.norm(entry.get("company") or ""))), None)
        if c:
            entry["title"] = c["value"]
            seen = judge.check(c["ent"]["text"]) if judge else None
            put("title", old, c["value"], problem, c["ent"],
                f", JobBERT {seen['score']:.2f} (closest: {seen['match']})" if seen else "")
            if problem == "is a company name" and not entry.get("company"):
                entry["company"] = old
                log.change(f"{p}.company", None, old, "the title field held the company name", a)
            else:
                _keep_text(entry, old)
        elif problem != "empty":
            log.flag(f"{p}.title", f"the title {problem}; no better one found")

    # -- company ------------------------------------------------------------------
    companies = _companies(cv, g, entry.get("title"))
    old = entry.get("company")
    problem = _company_problem(cv, g, old)
    if problem:
        c = next((c for c in companies if evidence.norm(c["value"]) not in
                  (evidence.norm(old or ""), evidence.norm(entry.get("title") or ""))), None)
        if c:
            entry["company"] = c["value"]
            put("company", old, c["value"], problem, c["ent"])
            _keep_text(entry, old)
        elif problem != "empty":
            log.flag(f"{p}.company", f"the company {problem}; no better one found")

    # -- dates and place: only beside this job's own title or company, read by our own rules
    own = [e for e in g["ents"] if any(v and _overlap(e["text"], v) for v in (entry.get("title"), entry.get("company")))]
    zones = {_sentence(g, e["start"]) for e in own}
    if not entry.get("date_range"):
        for e in (e for e in g["ents"] if e["kind"] == "date" and _sentence(g, e["start"]) in zones):
            lo, hi = _sentence(g, e["start"])
            around = g["text"][max(lo, e["start"] - 20):min(hi, e["end"] + 30)]
            span = max(cv.find_dates(around), key=lambda d: (d.is_range or d.current, len(d.raw)), default=None)
            if span and (span.is_range or span.current):       # a lone date may be anything
                from relations import _set_dates
                _set_dates(cv, entry, span)
                put("date_range", None, span.raw, "empty", e)
                break
    if not entry.get("location"):
        for e in (e for e in g["ents"] if e["kind"] == "location" and _sentence(g, e["start"]) in zones):
            loc = None if _is_employer_kind(cv, e) else cv.parse_location(e["text"], allow_single=True)
            if loc and loc.get("raw") and not _overlap(e["text"], entry.get("company") or ""):
                entry["location"] = loc["raw"]
                put("location", None, loc["raw"], "empty", e)
                break

    for e in g["ents"]:
        if not e["decision"]:
            value = entry.get("date_range" if e["kind"] == "date" else e["kind"])
            e["decision"] = "agrees with the rules" if isinstance(value, str) and _overlap(e["text"], value) \
                else "not needed"

    # a paragraph with several jobs is one entry: GLiNER sees it, but does not split it
    t = {evidence.norm(c["value"]) for c in titles if c["whose"] in ("own", "promoted")}
    o = {evidence.norm(c["value"]) for c in companies if c["ent"]["start"] >= g["head"]}
    if len(t) >= 2 and len(o) >= 2:
        log.flag(p, "several jobs may be merged into this entry (titles: " + ", ".join(sorted(t)) + ")")


def vote(kind: str, value: str, g: Optional[Dict[str, Any]]) -> Tuple[str, str, Optional[float]]:
    """GLiNER's opinion on a final value for evidence.py -> (vote, why, score)."""
    if not g:
        return "not_run", "", None
    want = {"title": "title", "company": "company", "date_range": "date", "location": "location"}.get(kind)
    if not want:
        return "n/a", "", None
    import cvparsing as cv
    hits = [e for e in g["ents"] if _overlap(e["text"], value)]
    same = [e for e in hits if e["kind"] == want or (want == "company" and _is_employer_kind(cv, e))]
    if same:
        return "agree", "", max(e["score"] for e in same)
    other = max((e for e in hits if want != "date"), key=lambda e: e["score"], default=None)
    if other and other["score"] >= float(g["cfg"]["strong"]):
        return "disagree", f"GLiNER reads it as {other['kind']} ({other['score']:.2f})", other["score"]
    return "silent", "", None


# ---------------------------------------------------------------------------
# start-up
# ---------------------------------------------------------------------------
def _on(name: str) -> bool:
    return os.environ.get(name, "off").strip().lower() in ("1", "on", "true", "yes")


def build(use_gliner: bool, use_jobbert: bool) -> Tuple[Optional[GLiNERRefiner], Dict[str, str]]:
    """The refiner with the models that could be loaded, and the errors of the others."""
    errors: Dict[str, str] = {}
    model = validator = None
    if use_gliner:
        try:
            model = GLiNERModel(load_config("gliner"))
            logger.info("GLiNER enabled: %s", model.name)
        except Exception as exc:  # noqa: BLE001 - the rules work without it
            errors["gliner"] = str(exc)
            logger.warning("GLiNER disabled: %s", exc)
    if use_jobbert:
        try:
            validator = TitleValidator()
            logger.info("JobBERT enabled: %d titles", len(validator.titles))
        except Exception as exc:  # noqa: BLE001
            errors["jobbert"] = str(exc)
            logger.warning("JobBERT disabled: %s", exc)
    return (GLiNERRefiner(model, validator) if model or validator else None), errors


def models_from_env() -> Tuple[Optional[GLiNERRefiner], Dict[str, str]]:
    return build(_on("CV_GLINER"), _on("CV_JOBBERT"))
