"""
Convert SmartResume output (runs/smartresume_raw/<id>.json, written by run_smartresume.py)
into OUR parser's JSON shape (runs/smartresume/<id>.json), so compare_ui/smart_compare.py
and the compare page can score it against the LLM reference like any parser run.

    venv\\Scripts\\python.exe automation_json_script\\smartresume_convert.py
    venv\\Scripts\\python.exe compare_ui\\smart_compare.py 1000 --quiet --new automation_json_script\\runs\\smartresume

SmartResume -> ours
    basicInfo.name / personalEmail / phoneNumber / currentLocation / jobIntention
    workExperience[].companyName / position / employmentPeriod / internship / jobDescription
    education[].school / degreeLevel / major / period / gpa / educationDescription
    projectExperience[].projectName / projectPeriod / position / projectDescription
    professionalSkills, personalStrengths, honorList, socialProfileList
SmartResume has no languages / certifications sections: those stay empty.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent

_DEGREE_ZH = {"本科": "Bachelor", "学士": "Bachelor", "硕士": "Master", "研究生": "Master",
              "博士": "PhD", "专科": "Diploma", "大专": "Diploma", "高中": "Higher Secondary",
              "中专": "Diploma", "初中": "Secondary", "MBA": "MBA"}
_PRESENT = {"present", "至今", "现在", "目前", "now", "till date", "current"}


def _find_root(obj: Any) -> Dict[str, Any]:
    """The dict that holds basicInfo / workExperience, wherever the pipeline nests it."""
    if isinstance(obj, dict):
        if "basicInfo" in obj or "workExperience" in obj or "education" in obj:
            return obj
        for v in obj.values():
            r = _find_root(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_root(v)
            if r:
                return r
    return {}


def _s(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, list):
        v = ", ".join(str(x) for x in v if str(x).strip())
    v = str(v).strip()
    return v or None


def _date(v: Any) -> Optional[str]:
    """'2021.6' / '2021.06.15' / '2021' -> '2021-06' / '2021'; present -> None."""
    v = _s(v)
    if not v or v.lower() in _PRESENT:
        return None
    m = re.search(r"(\d{4})(?:[.\-/年](\d{1,2}))?", v)
    if not m:
        return None
    return f"{m.group(1)}-{int(m.group(2)):02d}" if m.group(2) and 1 <= int(m.group(2)) <= 12 else m.group(1)


def _period(p: Any, start_key: str = "startDate", end_key: str = "endDate") -> Dict[str, Any]:
    p = p if isinstance(p, dict) else {}
    start, end_raw = p.get(start_key), _s(p.get(end_key))
    current = bool(end_raw and end_raw.lower() in _PRESENT)
    s, e = _date(start), _date(end_raw)
    rng = " - ".join(x for x in (_s(start), "Present" if current else _s(end_raw)) if x) or None
    return {"date_range": rng, "start_date": s, "end_date": None if current else e, "is_current": current}


def _lines(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, list):
        parts = [str(x) for x in v]
    else:
        parts = re.split(r"\n+", str(v))
    out = []
    for p in parts:
        p = re.sub(r"^\s*(?:[•●▪◦\-*·]|\d{1,2}[.)])\s*", "", p).strip()
        if p:
            out.append(p)
    return out


def _skills(v: Any) -> List[str]:
    out: List[str] = []
    for line in _lines(v):
        line = re.sub(r"^[^:：]{1,40}[:：]\s*", "", line)          # "Languages: Python, Java"
        for item in re.split(r"[,;|/、，；]", line):
            item = item.strip(" .")
            if 1 < len(item) <= 40 and item.lower() not in {x.lower() for x in out}:
                out.append(item)
    return out


def convert(raw: Dict[str, Any], user_id: str) -> Dict[str, Any]:
    r = _find_root(raw)
    b = r.get("basicInfo") or {}
    social = r.get("socialProfileList") or []

    def profile(kind: str) -> Optional[str]:
        for s in social:
            if kind in str(s.get("type", "")).lower():
                return _s(s.get("url")) or _s(s.get("account"))
        return None

    email = [e for e in re.split(r"[,;\s]+", _s(b.get("personalEmail")) or "") if "@" in e]
    phone = [p.strip() for p in re.split(r"[,;/]", _s(b.get("phoneNumber")) or "") if re.search(r"\d{6}", p)]
    city = _s(b.get("currentLocation"))

    experience = []
    for w in r.get("workExperience") or []:
        experience.append({
            "title": _s(w.get("position")), "company": _s(w.get("companyName")), "location": None,
            **_period(w.get("employmentPeriod")),
            "duration_months": None,
            "employment_type": "Internship" if str(w.get("internship")) == "1" else None,
            "technologies": [], "description": None,
            "bullets": _lines(w.get("jobDescription")),
        })

    education = []
    for e in r.get("education") or []:
        level = _s(e.get("degreeLevel"))
        education.append({
            "institution": _s(e.get("school")),
            "degree": _DEGREE_ZH.get(level or "", level),
            "degree_level": _DEGREE_ZH.get(level or "", level),
            "field_of_study": _s(e.get("major")) or _s(e.get("department")),
            "location": None, **_period(e.get("period")),
            "gpa": _s(e.get("gpa")),
            "details": _lines(e.get("educationDescription")),
        })
        if not education[-1]["end_date"] and e.get("expectedGraduationDate"):
            education[-1]["end_date"] = _date(e.get("expectedGraduationDate"))

    projects = []
    for p in r.get("projectExperience") or []:
        projects.append({
            "name": _s(p.get("projectName")), **_period(p.get("projectPeriod")),
            "role": _s(p.get("position")), "technologies": [], "url": None,
            "bullets": _lines(p.get("projectDescription")),
        })

    awards = [x for x in (_s(h.get("name")) for h in r.get("honorList") or []) if x]
    awards += [x for x in (_s(c.get("experience")) for c in r.get("competitionList") or []) if x]
    flat = _skills(r.get("professionalSkills"))
    summary = " ".join(_lines(r.get("personalStrengths"))) or None

    return {
        "user_id": user_id,
        "basic_info": {
            "name": _s(b.get("name")), "job_title": _s(b.get("jobIntention")),
            "contacts": {"email": email, "phone": phone, "linkedin": profile("linkedin"),
                         "github": profile("github"), "websites": [], "other_profiles": []},
            "location": {"raw": city, "city": city, "region": None, "country": None,
                         "postal_code": None, "is_remote": False},
        },
        "summary": summary,
        "skills": {"flat": flat, "structured": {"General": flat} if flat else {}},
        "experience": experience, "education": education, "projects": projects,
        "certifications": [], "languages": [], "awards": awards,
        "publications": [_s(p.get("title")) for p in r.get("publicationList") or [] if _s(p.get("title"))],
        "interests": [], "total_experience_years": None,
        "metadata": {"generator": "smartresume", "source": user_id},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", default=str(HERE / "runs" / "smartresume_raw"))
    ap.add_argument("--output", default=str(HERE / "runs" / "smartresume"))
    a = ap.parse_args()
    src, out = Path(a.input), Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    n = bad = 0
    for f in sorted(src.glob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
            res = convert(raw, f.stem)
            (out / f.name).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            n += 1
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print(f"{f.name}: {type(exc).__name__}: {exc}")
    print(f"Converted {n} file(s), {bad} failed -> {out}")
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
