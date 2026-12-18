"""Whole-document consistency: every part of the resume checked against the rest.

Runs in ``ResumeParser._refine`` after relations.py and before evidence.py (so its
changes are cross-checked too). Gaps / overlaps / the current role are already in
``cv_insights._career``; this module checks what makes the JSON wrong or unclear:

  1. one company written differently ("TCS" / "Tata Consultancy Services",
     "Infosys Ltd" / "INFOSYS LIMITED") -> one name (the fullest form)
  2. more than one "current" job -> flagged (only the latest start is likely current)
  3. "6+ years of experience" in the summary / headline vs the years the job dates
     add up to -> flagged when they differ by more than 1.5 years
  4. dates that cannot be right (future, before 1960) -> flagged
  5. empty headline -> the current (else the latest) job title, with
     ``basic_info.job_title_source = "latest_experience"``
  6. a project / certification that is really one of the jobs -> flagged

Output ``metadata.document`` = {changes [field, old, new, reason], review [field, reason]}.
Nothing is invented: values only move or merge between fields the resume already has.
``CV_DOCCHECK=off`` disables it.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
from typing import Any, Dict, List, Optional

_SUFFIX = {"pvt", "private", "ltd", "limited", "llp", "inc", "incorporated", "corp", "corporation",
           "co", "company", "plc", "llc", "gmbh", "the", "india", "of", "and", "&"}
_CLAIM_RX = re.compile(r"(?i)\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+"
                       r"(?:\w+\s+){0,3}?(?:experience|exp\b)")


def enabled() -> bool:
    return os.environ.get("CV_DOCCHECK", "on").strip().lower() not in ("0", "off", "false", "no")


def _core(name: str) -> List[str]:
    import cvparsing as cv
    toks = re.findall(r"[a-z0-9]+", cv.fold(name))
    return [t for t in toks if t not in _SUFFIX]


def _same_company(a: str, b: str) -> bool:
    ca, cb = _core(a), _core(b)
    if not ca or not cb:
        return False
    if ca == cb:
        return True
    short, long_ = (ca, cb) if len(ca) < len(cb) else (cb, ca)
    if len(short) == 1 and len(long_) >= 2 and len(short[0]) >= 2:      # "TCS" / "Tata Consultancy Services"
        return short[0] == "".join(w[0] for w in long_)
    return False


def _year(iso: Optional[str]) -> Optional[int]:
    return int(iso[:4]) if iso and re.match(r"\d{4}", iso) else None


def check(result: Dict[str, Any], today: Optional[_dt.date] = None) -> Dict[str, Any]:
    import cvparsing as cv
    today = today or _dt.date.today()
    changes: List[Dict[str, Any]] = []
    review: List[Dict[str, Any]] = []
    exp = result.get("experience") or []

    # 1. one company, one name
    names = [(i, e["company"]) for i, e in enumerate(exp) if e.get("company")]
    for i, a in names:
        group = [(j, b) for j, b in names if _same_company(a, b)]
        if len({b for _, b in group}) < 2:
            continue
        best = max((b for _, b in group), key=lambda b: (len(_core(b)), not cv.is_caps(b), len(b)))
        for j, b in group:
            if exp[j]["company"] != best:
                changes.append({"field": f"experience[{j}].company", "old": exp[j]["company"], "new": best,
                                "reason": "the same company is written differently elsewhere in the resume"})
                exp[j]["company"] = best

    # 2. several "current" jobs
    cur = [i for i, e in enumerate(exp) if e.get("is_current")]
    if len(cur) > 1:
        latest = max(cur, key=lambda i: exp[i].get("start_date") or "")
        for i in cur:
            if i != latest:
                review.append({"field": f"experience[{i}].is_current",
                               "reason": f"{len(cur)} jobs are marked current; experience[{latest}] starts last"})

    # 3. claimed years vs the dates
    claim_text = " ".join(str(x) for x in (result.get("summary"), (result.get("basic_info") or {}).get("job_title")) if x)
    m = _CLAIM_RX.search(claim_text)
    total = result.get("total_experience_years")
    if m and total:
        claimed = float(m.group(1))
        if abs(claimed - float(total)) > 1.5:
            review.append({"field": "total_experience_years",
                           "reason": f"the resume says {m.group(0).strip()!r}, the job dates add up to "
                                     f"{total} years: a job or a date may be missing or wrong"})

    # 4. impossible dates
    for key in ("experience", "education", "projects"):
        for i, e in enumerate(result.get(key) or []):
            for f in ("start_date", "end_date"):
                y = _year(e.get(f))
                if y and (y > today.year + (6 if key == "education" else 1) or y < 1960):
                    review.append({"field": f"{key}[{i}].{f}", "reason": f"year {y} is not plausible"})

    # 5. empty headline: the current / latest job title
    basic = result.get("basic_info") or {}
    if not basic.get("job_title") and exp:
        pick = next((e for e in exp if e.get("is_current") and e.get("title")), None) or max(
            (e for e in exp if e.get("title")), key=lambda e: e.get("start_date") or "", default=None)
        if pick:
            basic["job_title"] = pick["title"]
            basic["job_title_source"] = "latest_experience"
            changes.append({"field": "basic_info.job_title", "old": None, "new": pick["title"],
                            "reason": "no headline: the title of the current / latest job"})

    # 6. a project / certification that is one of the jobs
    jobs = {cv.fold(x) for e in exp for x in (e.get("title"), e.get("company")) if x}
    for key, f in (("projects", "name"), ("certifications", "name")):
        for i, e in enumerate(result.get(key) or []):
            if e.get(f) and cv.fold(e[f]) in jobs:
                review.append({"field": f"{key}[{i}].{f}", "reason": "same text as a job title / company: "
                                                                     "may be a job read as a " + key[:-1]})

    return {"changes": changes, "review": review,
            "fields_changed": sorted({c["field"] for c in changes})}
