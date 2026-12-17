"""
Parser vs LLM comparison page.

Left: the original resume PDF.  Right: our parser's values next to the LLM's values
(LLM_Eval/llm_json), field by field, with a status per field:
    match    same value (ignoring case, punctuation, date / phone format)
    partial  close, or only part of it (same year but different month, some skills ...)
    wrong    both have a value and they differ
    missing  the LLM found it, our parser did not
    extra    our parser has a value the LLM did not find (check the PDF: either may be right)
List sections (jobs, education, projects ...) are paired entry by entry first.
No tokens are used: the comparison is plain Python on the two JSON files.

Run:
    venv\\Scripts\\python.exe compare_ui\\compare_app.py
    open http://127.0.0.1:8200

Options: --run <folder in automation_json_script/runs> (default: newest), --llm-dir, --assets, --port
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS_DIR = ROOT / "automation_json_script" / "runs"
CFG: Dict[str, Any] = {"llm_dir": ROOT / "LLM_Eval" / "llm_json",
                       "assets": ROOT / "automation_json_script" / "assets"}
SCORE = {"match": 1.0, "partial": 0.5, "extra": 0.5, "wrong": 0.0, "missing": 0.0}

app = FastAPI(title="Parser vs LLM")


# --------------------------------------------------------------------------- files
def runs() -> List[str]:
    if not RUNS_DIR.exists():
        return []
    # *_raw folders hold another tool's own JSON (e.g. smartresume_raw), not our shape.
    # Newest first (last JSON written), so the run just made opens by default.
    def newest(p: Path) -> float:
        return max((f.stat().st_mtime for f in p.glob("*.json")), default=0.0)
    dirs = [p for p in RUNS_DIR.iterdir()
            if p.is_dir() and not p.name.endswith("_raw") and any(p.glob("*.json"))]
    return [p.name for p in sorted(dirs, key=newest, reverse=True)]


def run_dir(run: Optional[str]) -> Path:
    names = runs()
    if not names:
        raise HTTPException(404, "No parser runs in automation_json_script/runs")
    name = run if run in names else names[0]
    return RUNS_DIR / name


def user_id_of(path: Path) -> str:
    return re.sub(r"[-_ ]?resume$", "", path.stem, flags=re.I) or path.stem


_files: Dict[str, Path] = {}


def resume_file(uid: str) -> Optional[Path]:
    if not _files:
        for p in Path(CFG["assets"]).rglob("*"):
            if p.is_file():
                _files[user_id_of(p)] = p
    return _files.get(uid)


def load(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def common_ids(rd: Path) -> List[str]:
    llm = {p.stem for p in Path(CFG["llm_dir"]).glob("*.json") if not p.name.startswith("_")}
    ours = {p.stem for p in rd.glob("*.json") if not p.name.startswith("_")}
    return sorted(llm & ours)


# --------------------------------------------------------------------------- normalising
def norm(s: Any) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9+#%]+", " ", s.lower()).strip()


def sim(a: Any, b: Any) -> float:
    x, y = norm(a), norm(b)
    if not x or not y:
        return 0.0
    if x == y or x.replace(" ", "") == y.replace(" ", ""):
        return 1.0
    if min(len(x), len(y)) >= 4 and (x in y or y in x):
        return 0.85 * min(len(x), len(y)) / max(len(x), len(y)) + 0.15
    return SequenceMatcher(None, x, y).ratio()


def empty(v: Any) -> bool:
    return v is None or v == "" or v == [] or v == {}


def text_status(ours: Any, llm: Any, good: float = 0.85, ok: float = 0.6) -> str:
    if empty(ours) and empty(llm):
        return "empty"
    if empty(ours):
        return "missing"
    if empty(llm):
        return "extra"
    s = sim(ours, llm)
    return "match" if s >= good else "partial" if s >= ok else "wrong"


def phone_key(p: str) -> str:
    return re.sub(r"\D", "", p or "")[-10:]


def set_status(ours: List[str], llm: List[str], key=norm) -> str:
    o, l = {key(x) for x in ours if key(x)}, {key(x) for x in llm if key(x)}
    if not o and not l:
        return "empty"
    if not o:
        return "missing"
    if not l:
        return "extra"
    hit = len(o & l)
    if hit == len(l) and hit == len(o):
        return "match"
    return "partial" if hit else "wrong"


def date_key(d: Any) -> str:
    m = re.match(r"(\d{4})(?:-(\d{2}))?", str(d or ""))
    return (m.group(1) + ("-" + m.group(2) if m.group(2) else "")) if m else ""


def date_status(ours: Any, llm: Any, ours_cur: bool = False, llm_cur: bool = False) -> str:
    if ours_cur or llm_cur:
        if ours_cur and llm_cur:
            return "match"
        if llm_cur:
            return "missing" if empty(ours) else "wrong"
        return "extra" if empty(llm) else "wrong"
    a, b = date_key(ours), date_key(llm)
    if not a and not b:
        return "empty"
    if not a:
        return "missing"
    if not b:
        return "extra"
    if a == b:
        return "match"
    if a[:4] == b[:4]:
        return "partial"                       # same year, month differs / missing
    return "wrong"


def show_date(d: Any, cur: bool) -> str:
    return "Present" if cur else (str(d) if d else "")


def row(label: str, ours: Any, llm: Any, status: str, note: str = "") -> Dict[str, Any]:
    def fmt(v: Any) -> Any:
        if isinstance(v, list):
            return [str(x) for x in v if not empty(x)]
        return "" if v is None else str(v)
    return {"label": label, "ours": fmt(ours), "llm": fmt(llm), "status": status, "note": note}


# --------------------------------------------------------------------------- list sections
def pair_entries(ours: List[Dict[str, Any]], llm: List[Dict[str, Any]],
                 keyfn) -> List[Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]]:
    """Pair entries by similarity (greedy, best pairs first); the LLM order is kept."""
    scores = []
    for i, o in enumerate(ours):
        for j, l in enumerate(llm):
            s = keyfn(o, l)
            if s >= 0.45:
                scores.append((s, i, j))
    scores.sort(reverse=True)
    used_o, used_l, pairs = set(), set(), {}
    for s, i, j in scores:
        if i in used_o or j in used_l:
            continue
        used_o.add(i)
        used_l.add(j)
        pairs[j] = i
    out: List[Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]] = []
    for j, l in enumerate(llm):
        out.append((ours[pairs[j]] if j in pairs else None, l))
    out += [(o, None) for i, o in enumerate(ours) if i not in used_o]
    return out


def _avg(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def exp_key(o, l) -> float:
    parts = [sim(o.get(k), l.get(k)) for k in ("company", "title") if o.get(k) and l.get(k)]
    if date_key(o.get("start_date"))[:4] and date_key(o.get("start_date"))[:4] == date_key(l.get("start_date"))[:4]:
        parts.append(1.0)
    return _avg(parts)


def edu_key(o, l) -> float:
    parts = [sim(o.get(k), l.get(k)) for k in ("degree", "institution") if o.get(k) and l.get(k)]
    if date_key(o.get("end_date"))[:4] and date_key(o.get("end_date"))[:4] == date_key(l.get("end_date"))[:4]:
        parts.append(1.0)
    return _avg(parts)


def name_key(field: str):
    return lambda o, l: sim(o.get(field), l.get(field))


def count_status(n_o: int, n_l: int) -> str:
    if n_o == n_l:
        return "empty" if n_o == 0 else "match"
    if n_o == 0:
        return "missing"
    return "partial" if abs(n_o - n_l) <= max(1, n_l // 3) else "wrong"


def exp_rows(o: Dict[str, Any], l: Dict[str, Any]) -> List[Dict[str, Any]]:
    nb_o, nb_l = len(o.get("bullets") or []), len(l.get("bullets") or [])
    return [
        row("Title", o.get("title"), l.get("title"), text_status(o.get("title"), l.get("title"))),
        row("Company", o.get("company"), l.get("company"), text_status(o.get("company"), l.get("company"))),
        row("Location", o.get("location"), l.get("location"), text_status(o.get("location"), l.get("location"))),
        row("Start", o.get("start_date"), l.get("start_date"), date_status(o.get("start_date"), l.get("start_date"))),
        row("End", show_date(o.get("end_date"), o.get("is_current")), show_date(l.get("end_date"), l.get("is_current")),
            date_status(o.get("end_date"), l.get("end_date"), bool(o.get("is_current")), bool(l.get("is_current")))),
        row("Bullets", f"{nb_o} lines", f"{nb_l} lines", count_status(nb_o, nb_l)),
    ]


def edu_rows(o: Dict[str, Any], l: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        row("Degree", o.get("degree"), l.get("degree"), text_status(o.get("degree"), l.get("degree"), ok=0.5)),
        row("Institution", o.get("institution"), l.get("institution"),
            text_status(o.get("institution"), l.get("institution"))),
        row("Field of study", o.get("field_of_study"), l.get("field_of_study"),
            text_status(o.get("field_of_study"), l.get("field_of_study"))),
        row("Year", show_date(o.get("end_date"), o.get("is_current")), show_date(l.get("end_date"), l.get("is_current")),
            date_status(o.get("end_date"), l.get("end_date"), bool(o.get("is_current")), bool(l.get("is_current")))),
        row("GPA / %", o.get("gpa"), l.get("gpa"), text_status(o.get("gpa"), l.get("gpa"))),
    ]


def proj_rows(o: Dict[str, Any], l: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [row("Name", o.get("name"), l.get("name"), text_status(o.get("name"), l.get("name"), ok=0.5)),
            row("Technologies", o.get("technologies") or [], l.get("technologies") or [],
                set_status(o.get("technologies") or [], l.get("technologies") or []))]


def cert_rows(o: Dict[str, Any], l: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [row("Name", o.get("name"), l.get("name"), text_status(o.get("name"), l.get("name"), ok=0.5)),
            row("Issuer", o.get("issuer"), l.get("issuer"), text_status(o.get("issuer"), l.get("issuer")))]


def lang_rows(o: Dict[str, Any], l: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [row("Language", o.get("language"), l.get("language"),
                text_status(o.get("language"), l.get("language")))]


def entry_section(title: str, noun: str, ours: List[Any], llm: List[Any], keyfn, rowfn,
                  headfn) -> Dict[str, Any]:
    ours = [x for x in ours or [] if isinstance(x, dict)]
    llm = [x for x in llm or [] if isinstance(x, dict)]
    entries = []
    for o, l in pair_entries(ours, llm, keyfn):
        if o is not None and l is not None:
            rows = rowfn(o, l)
            st = [r["status"] for r in rows if r["status"] != "empty"]
            status = ("match" if all(s == "match" for s in st)
                      else "wrong" if sum(SCORE[s] for s in st) < len(st) / 2 else "partial")
            entries.append({"head": headfn(l), "status": status, "rows": rows})
        elif l is not None:
            entries.append({"head": headfn(l), "status": "missing", "rows": rowfn({}, l)})
        else:
            entries.append({"head": headfn(o), "status": "extra", "rows": rowfn(o, {})})
    return {"title": title, "kind": "entries",
            "count": row(f"Number of {noun}", str(len(ours)), str(len(llm)), count_status(len(ours), len(llm))),
            "entries": entries}


def _head(*keys):
    return lambda d: " · ".join(str(d.get(k)) for k in keys if d.get(k)) or "(no name)"


# --------------------------------------------------------------------------- one resume
def compare(ours: Dict[str, Any], llm: Dict[str, Any]) -> Dict[str, Any]:
    bo, bl = ours.get("basic_info") or {}, llm.get("basic_info") or {}
    co, cl = bo.get("contacts") or {}, bl.get("contacts") or {}
    lo, ll = bo.get("location") or {}, bl.get("location") or {}
    emails_o, emails_l = co.get("email") or [], cl.get("email") or []
    phones_o, phones_l = co.get("phone") or [], cl.get("phone") or []

    loc_o = lo.get("raw") or ", ".join(x for x in (lo.get("city"), lo.get("region"), lo.get("country")) if x)
    loc_l = ll.get("raw") or ", ".join(x for x in (ll.get("city"), ll.get("region"), ll.get("country")) if x)
    loc_status = text_status(loc_o, loc_l, good=0.8, ok=0.4)
    if loc_status in ("partial", "wrong") and ll.get("city") and norm(ll["city"]) in norm(loc_o):
        loc_status = "match"

    so, sl = ours.get("summary") or "", llm.get("summary") or ""
    basic = [
        row("Name", bo.get("name"), bl.get("name"), text_status(bo.get("name"), bl.get("name"), good=0.9)),
        row("Job title", bo.get("job_title"), bl.get("job_title"),
            text_status(bo.get("job_title"), bl.get("job_title"), ok=0.5)),
        row("Email", emails_o, emails_l, set_status(emails_o, emails_l, key=lambda e: str(e).lower().strip())),
        row("Phone", phones_o, phones_l, set_status(phones_o, phones_l, key=phone_key)),
        row("LinkedIn", co.get("linkedin"), cl.get("linkedin"),
            text_status(re.sub(r"(?i)^(https?://)?(www\.)?", "", str(co.get("linkedin") or "")).rstrip("/"),
                        re.sub(r"(?i)^(https?://)?(www\.)?", "", str(cl.get("linkedin") or "")).rstrip("/"))),
        row("Location", loc_o, loc_l, loc_status),
        row("Summary", so, sl, text_status(so[:600], sl[:600], good=0.75, ok=0.4)),
        row("Total experience (years)", ours.get("total_experience_years"), llm.get("total_experience_years"),
            "empty" if empty(ours.get("total_experience_years")) and empty(llm.get("total_experience_years"))
            else "missing" if empty(ours.get("total_experience_years"))
            else "extra" if empty(llm.get("total_experience_years"))
            else "match" if abs(float(ours["total_experience_years"]) - float(llm["total_experience_years"])) <= 1
            else "wrong"),
    ]

    sk_o = (ours.get("skills") or {}).get("flat") or []
    sk_l = (llm.get("skills") or {}).get("flat") or []
    matched, missing, used = [], [], set()
    for s in sk_l:
        best = max(((sim(s, x), i) for i, x in enumerate(sk_o) if i not in used), default=(0, -1))
        if best[0] >= 0.85:
            used.add(best[1])
            matched.append(s)
        else:
            missing.append(s)
    extra = [x for i, x in enumerate(sk_o) if i not in used]
    if not sk_o and not sk_l:
        sk_status = "empty"
    elif not sk_o:
        sk_status = "missing"
    elif not sk_l:
        sk_status = "extra"
    else:
        recall = len(matched) / len(sk_l)
        sk_status = "match" if recall >= 0.8 else "partial" if recall >= 0.4 else "wrong"
    skills = {"title": "Skills", "kind": "skills", "status": sk_status, "matched": matched,
              "missing": missing, "extra": extra, "n_ours": len(sk_o), "n_llm": len(sk_l)}

    ints_o = [str(x) for x in ours.get("interests") or []]
    ints_l = [str(x) for x in llm.get("interests") or []]
    awards_o = [x if isinstance(x, str) else (x.get("title") or x.get("name") or "") for x in ours.get("awards") or []]
    awards_l = [str(x) for x in llm.get("awards") or []]

    sections = [
        {"title": "Basic info", "kind": "fields", "rows": basic},
        entry_section("Experience", "jobs", ours.get("experience"), llm.get("experience"),
                      exp_key, exp_rows, _head("title", "company")),
        entry_section("Education", "qualifications", ours.get("education"), llm.get("education"),
                      edu_key, edu_rows, _head("degree", "institution")),
        skills,
        entry_section("Projects", "projects", ours.get("projects"), llm.get("projects"),
                      name_key("name"), proj_rows, _head("name")),
        entry_section("Certifications", "certifications", ours.get("certifications"), llm.get("certifications"),
                      name_key("name"), cert_rows, _head("name")),
        entry_section("Languages", "languages", ours.get("languages"), llm.get("languages"),
                      name_key("language"), lang_rows, _head("language")),
        {"title": "Other", "kind": "fields", "rows": [
            row("Awards", awards_o, awards_l, count_status(len(awards_o), len(awards_l))),
            row("Interests", ints_o, ints_l, set_status(ints_o, ints_l)),
        ]},
    ]

    # score: every non-empty field / entry field counts once
    tally = {k: 0 for k in ("match", "partial", "wrong", "missing", "extra")}
    flat: List[Tuple[str, str]] = []
    for sec in sections:
        if sec["kind"] == "fields":
            flat += [(f"{sec['title']} · {r['label']}", r["status"]) for r in sec["rows"]]
        elif sec["kind"] == "skills":
            flat.append(("Skills", sec["status"]))
        else:
            flat.append((f"{sec['title']} · count", sec["count"]["status"]))
            for e in sec["entries"]:
                if e["status"] in ("missing", "extra"):
                    flat.append((f"{sec['title']} · entry found", e["status"]))
                else:
                    flat.append((f"{sec['title']} · entry found", "match"))
                    flat += [(f"{sec['title']} · {r['label']}", r["status"]) for r in e["rows"]]
    scored = [(k, s) for k, s in flat if s != "empty"]
    for _, s in scored:
        tally[s] += 1
    score = round(100 * sum(SCORE[s] for _, s in scored) / len(scored)) if scored else 0
    return {"score": score, "tally": tally, "sections": sections, "flat": scored,
            "name": bl.get("name") or bo.get("name") or "",
            "extraction": ((ours.get("metadata") or {}).get("extraction") or {}).get("used"),
            "llm_model": (llm.get("metadata") or {}).get("model")}


def compare_uid(rd: Path, uid: str) -> Dict[str, Any]:
    o, l = rd / f"{uid}.json", Path(CFG["llm_dir"]) / f"{uid}.json"
    if not o.exists() or not l.exists():
        raise HTTPException(404, "JSON not found for this resume")
    return compare(load(o), load(l))


# --------------------------------------------------------------------------- api
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(HERE / "index.html")


@app.get("/api/list")
def api_list(run: Optional[str] = Query(None)) -> Dict[str, Any]:
    rd = run_dir(run)
    items = []
    for uid in common_ids(rd):
        try:
            c = compare_uid(rd, uid)
            items.append({"uid": uid, "name": c["name"], "score": c["score"], "tally": c["tally"]})
        except Exception as exc:  # noqa: BLE001 - one broken file must not hide the rest
            items.append({"uid": uid, "name": f"(error: {exc})", "score": 0, "tally": {}})
    n_llm = sum(1 for p in Path(CFG["llm_dir"]).glob("*.json") if not p.name.startswith("_"))
    n_ours = sum(1 for p in rd.glob("*.json") if not p.name.startswith("_"))
    return {"runs": runs(), "run": rd.name, "llm_dir": str(CFG["llm_dir"]), "items": items,
            "n_llm": n_llm, "n_ours": n_ours}


@app.get("/api/item/{uid}")
def api_item(uid: str, run: Optional[str] = Query(None)) -> Dict[str, Any]:
    rd = run_dir(run)
    c = compare_uid(rd, uid)
    c.pop("flat", None)
    f = resume_file(uid)
    c.update({"uid": uid, "file": f.name if f else None,
              "file_type": f.suffix.lower() if f else None})
    return c


@app.get("/api/overview")
def api_overview(run: Optional[str] = Query(None)) -> Dict[str, Any]:
    """Per field: how often our parser agrees with the LLM over all compared resumes."""
    rd = run_dir(run)
    fields: Dict[str, Dict[str, int]] = {}
    order: List[str] = []
    scores = []
    for uid in common_ids(rd):
        c = compare_uid(rd, uid)
        scores.append(c["score"])
        for k, s in c["flat"]:
            if k not in fields:
                fields[k] = {x: 0 for x in ("match", "partial", "wrong", "missing", "extra")}
                order.append(k)
            fields[k][s] += 1
    rows = []
    for k in order:
        t = fields[k]
        n = sum(t.values())
        rows.append({"field": k, "n": n, **t,
                     "accuracy": round(100 * sum(SCORE[s] * v for s, v in t.items()) / n) if n else 0})
    return {"run": rd.name, "resumes": len(scores),
            "avg_score": round(sum(scores) / len(scores)) if scores else 0, "fields": rows}


@app.get("/api/file/{uid}")
def api_file(uid: str) -> FileResponse:
    f = resume_file(uid)
    if not f:
        raise HTTPException(404, "Resume file not found")
    media = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg",
             ".jpeg": "image/jpeg"}.get(f.suffix.lower(), "application/octet-stream")
    return FileResponse(f, media_type=media)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--llm-dir", default=str(CFG["llm_dir"]))
    ap.add_argument("--assets", default=str(CFG["assets"]))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    args = ap.parse_args()
    CFG["llm_dir"], CFG["assets"] = Path(args.llm_dir), Path(args.assets)
    import uvicorn
    print(f"Parser vs LLM: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
