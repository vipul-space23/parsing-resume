"""
Statistics and a completeness check computed from a parsed resume.

    from cvparsing import parse_resume
    from cv_insights import analyze
    insights = analyze(parse_resume("resume.pdf"))

Everything here is arithmetic over the parser's output: no model, no network.
The score is a checklist of what recruiters and applicant-tracking systems expect
to find in a resume. It measures completeness, not the quality of the candidate.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any, Dict, List, Optional, Tuple

_ACTION_VERBS = set("""
led built ran wrote drove won made grew took held sold taught spoke oversaw began set cut
lead build run write drive manage develop design create implement improve reduce increase
deliver launch maintain support analyze collaborate coordinate conduct perform provide ensure
automate optimize migrate deploy train mentor negotiate organize plan prepare present research
test teach supervise resolve handle monitor establish generate execute spearhead streamline
work use contribute participate assist serve help
""".split())
_FR_NOUN_START = re.compile(r"(?i)^[a-zà-ÿ]+(?:tion|ment|age|ance|ise|ure|yse|ie)s?$|^mise$|^suivi$|^gestion$")
_FR_HINT = re.compile(r"(?i)\b(?:et|des|les|une|avec|pour|dans|du|sur|aux)\b")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_LEVEL_RANK = {"doctorate": 5, "master": 4, "bachelor": 3, "associate": 2, "diploma": 1, "high_school": 0}
_LEVEL_NAME = {"doctorate": "Doctorate", "master": "Master's level", "bachelor": "Bachelor's level",
               "associate": "Associate / 2-year", "diploma": "Diploma / certificate",
               "high_school": "High school"}


_CATEGORY_NAMES = {
    "programming_languages": "Programming languages", "web_frameworks": "Web frameworks",
    "databases": "Databases", "cloud_platforms": "Cloud", "devops_tools": "DevOps",
    "data_science_ml": "Data science & ML", "version_control": "Version control", "mobile": "Mobile",
    "methodologies": "Methods", "testing": "Testing", "design_tools": "Design tools",
    "embedded_hardware": "Embedded & hardware", "business_tools": "Business tools",
}


def _ym(iso: Optional[str], end: bool = False) -> Optional[int]:
    """'2021-03' -> month index; a bare year counts as January (start) or December (end)."""
    if not iso:
        return None
    year = int(iso[:4])
    month = int(iso[5:7]) if len(iso) >= 7 else (12 if end else 1)
    return year * 12 + month - 1


def _iso(index: int) -> str:
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _pretty(iso: str) -> str:
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    return f"{months[int(iso[5:7]) - 1]} {iso[:4]}"


def _months_label(months: Optional[int]) -> str:
    if not months:
        return "0 mo"
    y, m = divmod(int(months), 12)
    return " ".join(p for p in (f"{y} yr" if y else "", f"{m} mo" if m else "") if p)


def _starts_with_action(bullet: str, french: bool) -> bool:
    words = re.findall(r"[A-Za-zÀ-ÿ'-]+", bullet)
    if not words:
        return False
    first = re.sub(r"(?i)^co-", "", words[0]).lower()
    if first in _ACTION_VERBS or first.rstrip("sd") in _ACTION_VERBS or first.rstrip("ed") in _ACTION_VERBS:
        return True
    if len(first) > 4 and first.endswith(("ed", "ized", "ised")):
        return True
    if french and (_FR_NOUN_START.match(first) or first.endswith(("er", "ir", "é", "ée"))):
        return True                     # French resumes open bullets with a noun or infinitive
    return False


# ---------------------------------------------------------------------------
def _career(result: Dict[str, Any], today: _dt.date) -> Dict[str, Any]:
    now = today.year * 12 + today.month - 1
    jobs, timeline = [], []
    for e in result.get("experience", []):
        start = _ym(e.get("start_date"))
        if start is None:
            continue
        end = now if e.get("is_current") else (_ym(e.get("end_date"), end=True) or start)
        end = max(end, start)
        jobs.append((start, end, e))
        timeline.append({"title": e.get("title"), "company": e.get("company"),
                         "start": _iso(start), "end": _iso(end), "is_current": bool(e.get("is_current")),
                         "months": end - start + 1})
    jobs.sort(key=lambda j: j[0])
    tenures = [end - start + 1 for start, end, _ in jobs]
    gaps: List[Dict[str, Any]] = []
    overlaps = 0
    covered_to = None
    for start, end, _ in jobs:
        if covered_to is not None:
            if start - covered_to - 1 >= 4:
                gaps.append({"from": _iso(covered_to + 1), "to": _iso(start - 1),
                             "months": start - covered_to - 1})
            elif start < covered_to:
                overlaps += 1
        covered_to = end if covered_to is None else max(covered_to, end)
    # a gap spent studying is not a gap: flag those the education dates explain
    studies = [(_ym(e.get("start_date")), _ym(e.get("end_date"), end=True))
               for e in result.get("education", [])]
    for gap in gaps:
        a, b = _ym(gap["from"]), _ym(gap["to"], end=True)
        covered = sum(max(0, min(b, e) - max(a, s) + 1) for s, e in studies if s is not None and e is not None)
        gap["during_education"] = covered >= 0.5 * gap["months"]
    longest = max(jobs, key=lambda j: j[1] - j[0], default=None)
    current = next((j for j in reversed(jobs) if j[2].get("is_current")), None)
    companies = {(e.get("company") or "").strip().lower() for _, _, e in jobs if e.get("company")}
    return {
        "total_years": result.get("total_experience_years"),
        "positions": len(result.get("experience", [])),
        "dated_positions": len(jobs),
        "companies": len(companies),
        "average_tenure_months": round(sum(tenures) / len(tenures)) if tenures else None,
        "longest_tenure": {"title": longest[2].get("title"), "company": longest[2].get("company"),
                           "months": longest[1] - longest[0] + 1} if longest else None,
        "current_role": {"title": current[2].get("title"), "company": current[2].get("company"),
                         "months": current[1] - current[0] + 1} if current else None,
        "first_year": jobs[0][0] // 12 if jobs else None,
        "gaps": gaps,
        "overlapping_positions": overlaps,
        "timeline": sorted(timeline, key=lambda t: t["start"], reverse=True),
    }


def _skills(result: Dict[str, Any]) -> Dict[str, Any]:
    skills = result.get("skills", {})
    flat: List[str] = skills.get("flat", [])
    evidence_text = " \n ".join(
        " ".join([e.get("description") or "", " ".join(e.get("bullets") or []),
                  " ".join(e.get("technologies") or [])])
        for key in ("experience", "projects", "volunteer", "activities") for e in result.get(key, []))
    mentions = []
    for s in flat:
        pattern = r"(?<![\w+#])" + re.escape(s).replace(r"\ ", r"\s+") + r"(?![\w+#])"
        n = len(re.findall(pattern, evidence_text, re.I)) if len(s) > 1 else \
            len(re.findall(r"(?<![\w+#])" + re.escape(s) + r"(?![\w+#])", evidence_text))
        mentions.append((s, n))
    used = sorted((m for m in mentions if m[1]), key=lambda m: -m[1])
    structured = {k: v for k, v in (skills.get("structured") or {}).items() if v}
    named = {k: v for k, v in structured.items() if k != "General"}
    if len(named) >= 2 and sum(len(v) for v in named.values()) >= 0.5 * max(len(flat), 1):
        source, groups = "resume", [(k, v) for k, v in structured.items()]
    else:
        source = "taxonomy"
        cat = skills.get("categorized") or {}
        known = {s.lower() for v in cat.values() for s in v}
        groups = [(_CATEGORY_NAMES.get(k, k.replace("_", " ").capitalize()), v) for k, v in cat.items()]
        other = [s for s in flat if s.lower() not in known]
        if other:
            groups.append(("Other", other))
    groups = [(("Other" if k == "General" else k), v) for k, v in groups]
    groups.sort(key=lambda g: -len(g[1]))
    return {
        "total": len(flat),
        "category_source": source,
        "by_category": [{"category": k, "count": len(v), "skills": v} for k, v in groups],
        "used_in_experience": [{"skill": s, "mentions": n} for s, n in used[:12]],
        "used_count": len(used),
        "not_evidenced": [s for s, n in mentions if not n],
        "mentioned_not_listed": skills.get("mentioned_in_text", []),
    }


def _bullets(result: Dict[str, Any]) -> Dict[str, Any]:
    per_job = [(e, e.get("bullets") or []) for e in result.get("experience", [])]
    bullets = [b for _, bs in per_job for b in bs]
    french = sum(1 for b in bullets if _FR_HINT.search(b)) > 0.5 * max(len(bullets), 1)
    quantified = [b for b in bullets if re.search(r"\d", _YEAR.sub("", b))]
    action = [b for b in bullets if _starts_with_action(b, french)]
    words = [len(b.split()) for b in bullets]
    n = len(bullets)
    return {
        "total": n,
        "per_position": round(n / len(per_job), 1) if per_job else 0,
        "positions_without_bullets": sum(1 for _, bs in per_job if not bs),
        "average_words": round(sum(words) / n) if n else 0,
        "quantified": len(quantified),
        "quantified_pct": round(100 * len(quantified) / n) if n else 0,
        "action_start": len(action),
        "action_start_pct": round(100 * len(action) / n) if n else 0,
        "long": sum(1 for w in words if w > 40),
        "short": sum(1 for w in words if w < 5),
        "examples_without_numbers": [b for b in bullets if b not in quantified][:3],
    }


def _education(result: Dict[str, Any]) -> Dict[str, Any]:
    edu = result.get("education", [])
    ranked = [e for e in edu if e.get("degree_level") in _LEVEL_RANK]
    top = max(ranked, key=lambda e: _LEVEL_RANK[e["degree_level"]], default=None)
    return {
        "entries": len(edu),
        "highest_level": top["degree_level"] if top else None,
        "highest_label": _LEVEL_NAME[top["degree_level"]] if top else None,
        "highest_degree": " ".join(x for x in (top.get("degree"), top.get("field_of_study")) if x) if top else None,
        "institution": top.get("institution") if top else None,
    }


def _score(result: Dict[str, Any], career: Dict[str, Any], bullets: Dict[str, Any]) -> Dict[str, Any]:
    b = result.get("basic_info", {})
    c = b.get("contacts", {})
    exp, edu = result.get("experience", []), result.get("education", [])
    meta = result.get("metadata", {})
    pages, words = meta.get("pages"), meta.get("total_words") or 0
    summary_words = len((result.get("summary") or "").split())
    link = c.get("linkedin") or c.get("github") or c.get("websites") or c.get("other_profiles")
    length_ok = (pages is None or pages <= 2) and (not words or 200 <= words <= 1100)
    checks: List[Tuple[str, str, bool, int, str]] = [
        ("name", "Name is clearly identifiable", bool(b.get("name")), 6,
         "Put your full name alone on the first line, in the largest text on the page."),
        ("email", "Email address", bool(c.get("email")), 6, "Add an email address in the header."),
        ("phone", "Phone number", bool(c.get("phone")), 6, "Add a phone number with its country code."),
        ("location", "Location", bool((b.get("location") or {}).get("raw")), 4,
         "Add your city and country so recruiters can place you."),
        ("link", "LinkedIn, GitHub or portfolio link", bool(link), 4,
         "Add a LinkedIn or portfolio URL written out in full, not just the word 'LinkedIn'."),
        ("summary", "Summary of at least 25 words", summary_words >= 25, 8,
         "Add a 2-4 line summary under your name saying what you do and what you are looking for."),
        ("experience", "Work experience section", bool(exp), 10,
         "Add a work experience section, most recent position first."),
        ("dates", "Every position has dates", bool(exp) and all(e.get("start_date") for e in exp), 8,
         "Give each position a start and end date (month and year)."),
        ("title_company", "Every position has a title and an employer",
         bool(exp) and all(e.get("title") and e.get("company") for e in exp), 6,
         "Make sure each position shows both the job title and the employer."),
        ("bullets", "At least two bullet points per position", bool(exp) and bullets["per_position"] >= 2, 8,
         "Describe each position with two to five bullet points."),
        ("numbers", "At least 30% of bullets contain a number", bullets["quantified_pct"] >= 30, 8,
         "Quantify results: percentages, amounts, team sizes, time saved."),
        ("verbs", "At least 60% of bullets start with an action word", bullets["action_start_pct"] >= 60, 6,
         "Start bullets with a verb such as Built, Led, Reduced, Designed."),
        ("skills", "At least 8 skills listed", len(result.get("skills", {}).get("flat", [])) >= 8, 6,
         "List your main tools and skills in a dedicated skills section."),
        ("education", "Education with institution", bool(edu) and any(e.get("institution") for e in edu), 8,
         "Add your education with the institution name, degree and year."),
        ("length", "Length of one to two pages", length_ok, 6,
         "Keep the resume to one or two pages (roughly 250 to 1,000 words)."),
    ]
    earned = sum(w for _, _, ok, w, _ in checks if ok)
    total = sum(w for _, _, _, w, _ in checks)
    value = round(100 * earned / total)
    label = "Strong" if value >= 85 else "Good" if value >= 70 else "Fair" if value >= 50 else "Needs work"
    return {
        "value": value, "label": label,
        "checks": [{"id": i, "label": lab, "passed": ok, "weight": w, "advice": None if ok else adv}
                   for i, lab, ok, w, adv in checks],
    }


def analyze(result: Dict[str, Any], today: Optional[_dt.date] = None) -> Dict[str, Any]:
    """Statistics, a completeness score and suggestions for one parsed resume."""
    today = today or _dt.date.today()
    career = _career(result, today)
    skills = _skills(result)
    bullets = _bullets(result)
    education = _education(result)
    score = _score(result, career, bullets)
    meta = result.get("metadata", {})

    suggestions = [c["advice"] for c in sorted(score["checks"], key=lambda c: -c["weight"]) if not c["passed"]]
    for gap in career["gaps"]:
        if gap["during_education"]:
            continue
        suggestions.append(f"There is a gap of {_months_label(gap['months'])} between "
                           f"{_pretty(gap['from'])} and {_pretty(gap['to'])}. If you studied, freelanced "
                           f"or took leave then, say so.")
    if bullets["long"]:
        suggestions.append(f"{bullets['long']} bullet point(s) run over 40 words; split or shorten them.")
    if skills["total"] >= 6 and len(skills["not_evidenced"]) > 0.6 * skills["total"] and bullets["total"]:
        suggestions.append("Most listed skills never appear in your experience bullets. Mention the key ones "
                           "where you used them.")
    if skills["mentioned_not_listed"]:
        suggestions.append("Skills used in your experience but missing from the skills section: "
                           + ", ".join(skills["mentioned_not_listed"][:8]) + ".")

    return {
        "score": score,
        "career": career,
        "skills": skills,
        "bullets": bullets,
        "education": education,
        "document": {"pages": meta.get("pages"), "words": meta.get("total_words"),
                     "sections": len(meta.get("sections_detected") or []),
                     "languages": len(result.get("languages", [])),
                     "certifications": len(result.get("certifications", [])),
                     "projects": len(result.get("projects", []))},
        "suggestions": suggestions,
    }
