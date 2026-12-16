"""
Human-feedback dashboard for the resume parser.

Left: the original resume (PDF / image / Word).  Middle: the parsed JSON from json_output.
Right: a checklist; for each field the reviewer marks
  "<field> present"   yes / no   (is it in the resume?)
  "<field> parsed"    yes / no   (did the parser get it right? absent and nothing parsed = yes)
Save writes ONLY the marks (no resume data) into one file, Testing_OCR/evaluations.json,
keyed by user_id. Next moves to the next resume.

Run (next to .\\run.bat, which uses port 8000):
    venv\\Scripts\\python.exe Testing_OCR\\review_app.py
    open http://127.0.0.1:8100

Options: --json-dir (parsed JSON files), --assets (resume files), --port, --reviewer
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

DEFAULT_JSON = ROOT / "automation_json_script" / "json_output"
DEFAULT_ASSETS = ROOT / "automation_json_script" / "assets"
EVAL_FILE = HERE / "evaluations.json"

RESUME_EXTS = {".pdf", ".docx", ".doc", ".txt", ".md", ".rtf", ".odt", ".html", ".htm",
               ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

# key, label, group  (order = order on screen)
FIELDS: List[Dict[str, str]] = [
    {"key": "user_id", "label": "User ID", "group": "Basic info"},
    {"key": "name", "label": "Name", "group": "Basic info"},
    {"key": "headline", "label": "Job title / headline", "group": "Basic info"},
    {"key": "email", "label": "Email", "group": "Basic info"},
    {"key": "phone", "label": "Mobile / phone", "group": "Basic info"},
    {"key": "location", "label": "Location / address", "group": "Basic info"},
    {"key": "linkedin", "label": "LinkedIn", "group": "Links"},
    {"key": "github", "label": "GitHub", "group": "Links"},
    {"key": "other_links", "label": "Other links / websites", "group": "Links"},
    {"key": "headings", "label": "Section headings", "group": "Sections"},
    {"key": "summary", "label": "Summary / objective", "group": "Sections"},
    {"key": "skills", "label": "Skills", "group": "Sections"},
    {"key": "experience", "label": "Experience", "group": "Sections"},
    {"key": "education", "label": "Education", "group": "Sections"},
    {"key": "projects", "label": "Projects", "group": "Sections"},
    {"key": "certifications", "label": "Certifications", "group": "Sections"},
    {"key": "languages", "label": "Languages", "group": "Sections"},
]
FIELD_KEYS = [f["key"] for f in FIELDS]
PRESENT = {"yes", "no"}          # is it in the resume?
PARSED = {"yes", "no"}           # did the parser get it right? (absent + nothing parsed = yes)
ENTRY_SECTIONS = ("experience", "education", "projects", "certifications")
# fields a reviewer can correct on one entry (same keys as the UI form)
ENTRY_FIELDS = {
    "experience": ("title", "company", "start_date", "end_date", "location", "employment_type", "description"),
    "education": ("degree", "field_of_study", "institution", "start_date", "end_date", "location", "gpa", "details"),
    "projects": ("name", "subtitle", "start_date", "end_date", "url", "description"),
    "certifications": ("name", "issuer", "date"),
}


def _clean_entry(sec: str, d: Any) -> Dict[str, str]:
    if not isinstance(d, dict):
        return {}
    return {k: str(v)[:4000] for k, v in d.items() if k in ENTRY_FIELDS[sec] and v is not None and str(v).strip()}
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

app = FastAPI(title="Resume parser – human feedback")
CFG: Dict[str, Any] = {"json_dir": DEFAULT_JSON, "assets": DEFAULT_ASSETS, "reviewer": ""}
_lock = threading.Lock()


# --------------------------------------------------------------------------- files
def user_id_of(path: Path) -> str:
    """Same rule as automation_json_script/batch_parse.py."""
    return re.sub(r"[-_ ]?resume$", "", path.stem, flags=re.I) or path.stem


def resume_index() -> Dict[str, Path]:
    assets = Path(CFG["assets"])
    if not assets.exists():
        return {}
    return {user_id_of(p): p for p in assets.rglob("*")
            if p.is_file() and p.suffix.lower() in RESUME_EXTS}


def parsed_ids() -> List[str]:
    d = Path(CFG["json_dir"])
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.json") if not p.name.startswith("_"))


def load_parsed(uid: str) -> Dict[str, Any]:
    if uid not in set(parsed_ids()):                 # never build a path from raw input
        raise HTTPException(404, f"No parsed JSON for {uid}")
    with open(Path(CFG["json_dir"]) / f"{uid}.json", encoding="utf-8") as fh:
        return json.load(fh)


def load_evals() -> Dict[str, Any]:
    if not EVAL_FILE.exists():
        return {"schema": 1, "fields": FIELD_KEYS, "evaluations": {}}
    with open(EVAL_FILE, encoding="utf-8") as fh:
        data = json.load(fh)
    data.setdefault("evaluations", {})
    return data


def save_evals(data: Dict[str, Any]) -> None:
    data["fields"] = FIELD_KEYS
    tmp = EVAL_FILE.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, EVAL_FILE)                       # atomic: never a half-written file


# --------------------------------------------------------------------------- parsed values
def _list(x) -> List[Any]:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _join(*parts) -> str:
    return " | ".join(str(p) for p in parts if p)


def field_values(r: Dict[str, Any]) -> Dict[str, List[str]]:
    """What the parser found for each field, as short display lines."""
    b = r.get("basic_info") or {}
    c = b.get("contacts") or {}
    loc = b.get("location") or {}
    skills = r.get("skills") or {}
    others = _list(c.get("websites")) + _list(c.get("other_profiles"))
    return {
        "user_id": _list(r.get("user_id")),
        "name": _list(b.get("name")),
        "headline": _list(b.get("job_title")),
        "email": _list(c.get("email")),
        "phone": _list(c.get("phone")),
        "location": _list(loc.get("raw") if isinstance(loc, dict) else loc),
        "linkedin": _list(c.get("linkedin")),
        "github": _list(c.get("github")),
        "other_links": [o.get("url") or json.dumps(o) if isinstance(o, dict) else str(o) for o in others],
        "headings": [f"{s.get('title')}  →  {s.get('type')}"
                     for s in (r.get("metadata") or {}).get("sections_detected") or []],
        "summary": _list(r.get("summary")),
        "skills": [str(s) for s in skills.get("flat") or []],
        "experience": [_join(e.get("title"), e.get("company"), e.get("location"),
                             e.get("date_range")) or "(empty entry)" for e in r.get("experience") or []],
        "education": [_join(e.get("degree"), e.get("field_of_study"), e.get("institution"),
                            e.get("date_range"), e.get("gpa")) or "(empty entry)"
                      for e in r.get("education") or []],
        "projects": [_join(p.get("name"), p.get("date_range")) or "(empty entry)"
                     for p in r.get("projects") or []],
        "certifications": [_join(x.get("name"), x.get("issuer"), x.get("date")) if isinstance(x, dict)
                           else str(x) for x in r.get("certifications") or []],
        "languages": [_join(x.get("language") or x.get("name"), x.get("proficiency"))
                      if isinstance(x, dict) else str(x) for x in r.get("languages") or []],
    }


def overall_of(fields: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    done = [k for k in FIELD_KEYS if fields.get(k, {}).get("present") and fields.get(k, {}).get("parsed")]
    correct = sum(1 for k in done if fields[k]["parsed"] == "yes")
    complete = len(done) == len(FIELD_KEYS)
    return {"complete": complete, "correct": correct, "total": len(FIELD_KEYS),
            "score": round(correct / len(FIELD_KEYS), 3),
            "result": ("pass" if correct == len(FIELD_KEYS) else "fail") if complete else "incomplete"}


# --------------------------------------------------------------------------- API
@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(HERE / "index.html")


@app.get("/api/list")
def api_list() -> Dict[str, Any]:
    ev = load_evals()["evaluations"]
    files = resume_index()
    items = [{"user_id": u, "file": files[u].name if u in files else None,
              "reviewed": u in ev, "result": (ev.get(u) or {}).get("overall", {}).get("result")}
             for u in parsed_ids()]
    return {"items": items, "fields": FIELDS, "reviewer": CFG["reviewer"]}


@app.get("/api/item/{uid}")
def api_item(uid: str) -> Dict[str, Any]:
    r = load_parsed(uid)
    f = resume_index().get(uid)
    ext = f.suffix.lower() if f else None
    view = ("pdf" if ext == ".pdf" else "image" if ext in IMAGE_TYPES else "docx" if ext == ".docx"
            else "other" if f else "none")
    return {"user_id": uid, "file": f.name if f else None, "view": view,
            "values": field_values(r), "warnings": (r.get("metadata") or {}).get("warnings") or [],
            "evaluation": load_evals()["evaluations"].get(uid)}


@app.get("/api/json/{uid}")
def api_json(uid: str) -> Dict[str, Any]:
    """The parsed JSON exactly as it is in json_output/<uid>.json."""
    return load_parsed(uid)


@app.get("/api/file/{uid}")
def api_file(uid: str, download: int = 0) -> Response:
    f = resume_index().get(uid)
    if not f:
        raise HTTPException(404, "Resume file not found")
    ext = f.suffix.lower()
    media = ("application/pdf" if ext == ".pdf" else DOCX if ext == ".docx"
             else IMAGE_TYPES.get(ext, "application/octet-stream"))
    if download:                                       # open in Word / save
        return FileResponse(f, media_type=media, filename=f.name)
    return FileResponse(f, media_type=media)          # no filename -> shown inline


@app.post("/api/eval/{uid}")
def api_save(uid: str, payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    if uid not in set(parsed_ids()):
        raise HTTPException(404, f"No parsed JSON for {uid}")
    fields: Dict[str, Dict[str, str]] = {}
    for k in FIELD_KEYS:
        v = (payload.get("fields") or {}).get(k) or {}
        present = v.get("present") if v.get("present") in PRESENT else None
        parsed = v.get("parsed") if v.get("parsed") in PARSED else None
        fields[k] = {"present": present, "parsed": parsed, "note": str(v.get("note") or "")[:500]}
        correct = str(v.get("correct") or "").strip()[:4000]
        if correct:                                   # what the value should have been
            fields[k]["correct"] = correct
    # per-entry review: {"experience": ["yes", "no", null, ...], ...} in the order of the JSON
    entries: Dict[str, List[Optional[str]]] = {}
    for sec, marks in (payload.get("entries") or {}).items():
        if sec in ENTRY_SECTIONS and isinstance(marks, list):
            entries[sec] = [m if m in PARSED else None for m in marks[:200]]
    # corrections of parsed entries: {"experience": {"0": {"company": "Infosys"}}}
    fixes: Dict[str, Dict[str, Dict[str, str]]] = {}
    for sec, by_index in (payload.get("fixes") or {}).items():
        if sec in ENTRY_SECTIONS and isinstance(by_index, dict):
            clean = {str(int(i)): _clean_entry(sec, d) for i, d in list(by_index.items())[:200]
                     if str(i).isdigit()}
            clean = {i: d for i, d in clean.items() if d}
            if clean:
                fixes[sec] = clean
    # entries the parser missed completely, typed in by the reviewer
    added: Dict[str, List[Dict[str, str]]] = {}
    for sec, lst in (payload.get("added") or {}).items():
        if sec in ENTRY_SECTIONS and isinstance(lst, list):
            clean_l = [d for d in (_clean_entry(sec, x) for x in lst[:50]) if d]
            if clean_l:
                added[sec] = clean_l
    f = resume_index().get(uid)
    record = {
        "user_id": uid,
        "file_name": f.name if f else None,
        "reviewer": str(payload.get("reviewer") or CFG["reviewer"] or "")[:80],
        "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fields": fields,
        "entries": entries,
        "fixes": fixes,
        "added": added,
        "comment": str(payload.get("comment") or "")[:2000],
        "overall": overall_of(fields),
    }
    with _lock:
        data = load_evals()
        data["evaluations"][uid] = record
        save_evals(data)
    return record


@app.get("/api/stats")
def api_stats() -> Dict[str, Any]:
    ev = load_evals()["evaluations"]
    per: Dict[str, Dict[str, int]] = {k: {"present_yes": 0, "present_no": 0, "parsed_yes": 0,
                                          "parsed_no": 0} for k in FIELD_KEYS}
    results = {"pass": 0, "fail": 0, "incomplete": 0}
    entry_stats = {s: {"yes": 0, "no": 0} for s in ENTRY_SECTIONS}
    for rec in ev.values():
        for s, ms in (rec.get("entries") or {}).items():
            for m in ms:
                if s in entry_stats and m in PARSED:
                    entry_stats[s][m] += 1
        results[rec.get("overall", {}).get("result", "incomplete")] = \
            results.get(rec.get("overall", {}).get("result", "incomplete"), 0) + 1
        for k, v in (rec.get("fields") or {}).items():
            if k not in per:
                continue
            if v.get("present") in PRESENT:
                per[k][f"present_{v['present']}"] += 1
            if v.get("parsed") in PARSED:
                per[k][f"parsed_{v['parsed']}"] += 1
    for k, p in per.items():
        marked = p["parsed_yes"] + p["parsed_no"]
        p["accuracy"] = round(p["parsed_yes"] / marked, 3) if marked else None
    return {"reviewed": len(ev), "parsed_total": len(parsed_ids()), "results": results, "fields": per,
            "entries": entry_stats}


@app.get("/api/export.csv")
def api_export() -> Response:
    """All evaluations as one row per resume (for Excel)."""
    ev = load_evals()["evaluations"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["user_id", "file_name", "reviewer", "reviewed_at", "result", "score"]
               + [f"{k}_{x}" for k in FIELD_KEYS for x in ("present", "parsed")]
               + ["corrections", "comment"])
    for uid in sorted(ev):
        r = ev[uid]
        w.writerow([uid, r.get("file_name"), r.get("reviewer"), r.get("reviewed_at"),
                    r["overall"]["result"], r["overall"]["score"]]
                   + [(r["fields"].get(k) or {}).get(x) or "" for k in FIELD_KEYS
                      for x in ("present", "parsed")]
                   + [json.dumps({"fields": {k: v["correct"] for k, v in r["fields"].items() if v.get("correct")},
                                  "fixes": r.get("fixes") or {}, "added": r.get("added") or {}},
                                 ensure_ascii=False) if (r.get("fixes") or r.get("added")
                                 or any(v.get("correct") for v in r["fields"].values())) else ""]
                   + [r.get("comment", "")])
    return Response("﻿" + buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=evaluations.csv"})


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--json-dir", default=str(DEFAULT_JSON))
    ap.add_argument("--assets", default=str(DEFAULT_ASSETS))
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 lets other laptops on the same Wi-Fi/LAN open it")
    ap.add_argument("--reviewer", default="", help="your name, saved with each evaluation")
    args = ap.parse_args()
    CFG.update(json_dir=Path(args.json_dir), assets=Path(args.assets), reviewer=args.reviewer)
    print(f"Parsed JSON : {CFG['json_dir']}  ({len(parsed_ids())} files)")
    print(f"Resumes     : {CFG['assets']}")
    print(f"Saving to   : {EVAL_FILE}")
    print(f"Open        : http://127.0.0.1:{args.port}")
    import uvicorn
    if args.host != "127.0.0.1":
        print(f"Shared on the network: http://<this-PC-IP>:{args.port}  (find the IP with: ipconfig)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
