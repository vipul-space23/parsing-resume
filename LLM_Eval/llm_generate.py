"""
LLM reference JSON: send each resume PDF straight to Gemini and get back JSON in the
SAME shape as our parser output (basic_info, skills, experience, education ...).
These files are the "answer key" that our parser's runs/ JSON will be compared with.

    resumes:  automation_json_script/assets/  (same order as batch_parse.py: by file name)
    output:   LLM_Eval/llm_json/<user_id>.json   (+ _usage.csv, _errors.txt)

Batching: several PDFs go in ONE request (--batch-size, default 3). The long instruction
and the JSON schema are sent once per request instead of once per resume, so fewer tokens.
If a batch fails (e.g. the answer was cut off) its resumes are retried one by one.

Cache: a resume is skipped when its JSON already exists for the same PDF, model and prompt.
Change the PDF, model or prompt -> it is generated again. --force redoes everything.

Setup: GEMINI_API_KEY / GEMINI_MODEL / GEMINI_RPM in LLM_Eval/.env (already used by llm_eval.py).

    venv\\Scripts\\python.exe -u LLM_Eval\\llm_generate.py --limit 20 --dry-run   # shows batches, no cost
    venv\\Scripts\\python.exe -u LLM_Eval\\llm_generate.py --limit 20
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT / "automation_json_script" / "assets"
OUT_DIR = HERE / "llm_json"
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_BATCH_BYTES = 14 * 1024 * 1024        # inline request limit is 20 MB (base64 adds a third)
OUT_TOKENS_PER_RESUME = 8000

PROMPT = """ROLE
You are a meticulous resume data-entry specialist. You read the ORIGINAL resume (the PDF
itself, exactly as a human sees it: side columns, tables, headers, footers) and fill in a
JSON record. You produce the reference answer that an automatic parser will be graded
against, so be exact and complete, and never invent anything.

INPUT
Several resumes, each introduced by:  === RESUME n | user_id: <id> ===
Return one result per resume, in the same order, with the same user_id.

RULES
- Copy text as written in the resume (fix only broken spacing). Do not translate or summarise,
  except "summary", which is the resume's own profile / objective paragraph (copied, not rewritten).
- Unknown or absent -> null (single values) or [] (lists). Never guess.
- Dates: start_date / end_date as "YYYY-MM" when a month is given, else "YYYY".
  date_range = the date text exactly as written ("Jun 2019 - Present").
  Present / Current / Till date -> end_date null and is_current true.
  A degree with one year only -> end_date = that year, start_date null.
- basic_info.job_title: the headline / current designation written near the name, else the
  title of the most recent job, else null.
- contacts: every email and phone found; linkedin / github as full URL or handle as written;
  other personal sites in websites.
- location: the candidate's own address / city (not an employer's). raw = as written.
- experience: one item per job (or per role if titles at one company have separate dates),
  newest first as in the resume. title = job title only, company = employer only.
  bullets = the responsibility / achievement lines, one per bullet. Internships count as jobs.
- education: one item per qualification (degree, diploma, HSC/12th, SSC/10th ...), including
  rows of education tables. degree = the qualification as written ("T.Y.B.B.A.", "B.E.", "H.S.C.");
  institution = college / university / school / board; field_of_study = branch or major;
  degree_level one of: doctorate, master, bachelor, associate, diploma, high_school, other.
  gpa = CGPA / percentage / class as written.
- skills.flat: every skill listed in skill sections (technical, software, soft skills), one per item,
  without category labels. Do not mine skills from job descriptions.
- projects, certifications, languages (spoken languages only), awards, interests: as listed.
- total_experience_years: only if the resume states it ("5+ years of experience" -> 5), else null.
"""
PROMPT_VERSION = "g1-" + hashlib.sha256(PROMPT.encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- schema
def _s() -> Dict[str, Any]:
    return {"type": "STRING", "nullable": True}


def _list(item: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "ARRAY", "items": item}


def _obj(props: Dict[str, Any], required: bool = True) -> Dict[str, Any]:
    o: Dict[str, Any] = {"type": "OBJECT", "properties": props, "propertyOrdering": list(props)}
    if required:
        o["required"] = list(props)
    return o


STR_LIST = _list({"type": "STRING"})
DATES = {"date_range": _s(), "start_date": _s(), "end_date": _s(), "is_current": {"type": "BOOLEAN"}}

RESUME_SCHEMA = _obj({
    "user_id": {"type": "STRING"},
    "basic_info": _obj({
        "name": _s(), "job_title": _s(),
        "contacts": _obj({"email": STR_LIST, "phone": STR_LIST, "linkedin": _s(), "github": _s(),
                          "websites": STR_LIST}),
        "location": _obj({"raw": _s(), "city": _s(), "region": _s(), "country": _s(),
                          "postal_code": _s()}),
    }),
    "summary": _s(),
    "skills": _obj({"flat": STR_LIST}),
    "experience": _list(_obj({"title": _s(), "company": _s(), "location": _s(), **DATES,
                              "employment_type": _s(), "bullets": STR_LIST})),
    "education": _list(_obj({"institution": _s(), "degree": _s(),
                             "degree_level": {"type": "STRING", "nullable": True,
                                              "enum": ["doctorate", "master", "bachelor", "associate",
                                                       "diploma", "high_school", "other"]},
                             "field_of_study": _s(), "location": _s(), **DATES, "gpa": _s(),
                             "details": STR_LIST})),
    "projects": _list(_obj({"name": _s(), **DATES, "technologies": STR_LIST, "url": _s(),
                            "bullets": STR_LIST})),
    "certifications": _list(_obj({"name": _s(), "issuer": _s(), "date": _s()})),
    "languages": _list(_obj({"language": _s(), "proficiency": _s()})),
    "awards": STR_LIST,
    "interests": STR_LIST,
    "total_experience_years": {"type": "NUMBER", "nullable": True},
})
SCHEMA = _obj({"results": _list(RESUME_SCHEMA)})


# --------------------------------------------------------------------------- helpers
def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.strip().strip('"').strip("'")
            if v:
                os.environ[k.strip()] = v


def user_id_of(path: Path) -> str:
    return re.sub(r"[-_ ]?resume$", "", path.stem, flags=re.I) or path.stem


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:20]


def http_message(exc: urllib.error.HTTPError) -> str:
    msg = exc.read().decode("utf-8", "replace")
    m = re.search(r'"message":\s*"([^"]+)"', msg)
    return f"HTTP {exc.code}: {m.group(1) if m else msg[:300]}"


class RateLimiter:
    def __init__(self, rpm: int) -> None:
        self.gap, self.next = 60.0 / max(rpm, 1), 0.0

    def wait(self) -> None:
        now = time.time()
        t = max(now, self.next)
        self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


def make_batches(jobs: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    out, cur, cur_bytes = [], [], 0
    for j in jobs:
        b = j["path"].stat().st_size
        if cur and (len(cur) >= size or cur_bytes + b > MAX_BATCH_BYTES):
            out.append(cur)
            cur, cur_bytes = [], 0
        cur.append(j)
        cur_bytes += b
    if cur:
        out.append(cur)
    return out


def request_body(batch: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    parts: List[Dict[str, Any]] = []
    for n, j in enumerate(batch, 1):
        parts.append({"text": f"=== RESUME {n} | user_id: {j['user_id']} ==="})
        parts.append({"inline_data": {"mime_type": "application/pdf",
                                      "data": base64.b64encode(j["path"].read_bytes()).decode()}})
    parts.append({"text": f"Return results for all {len(batch)} resumes."})
    gen: Dict[str, Any] = {"temperature": 0, "responseMimeType": "application/json",
                           "responseSchema": SCHEMA,
                           "maxOutputTokens": min(OUT_TOKENS_PER_RESUME * len(batch) + 1000, 65000)}
    if cfg["thinking"] != "":
        gen["thinkingConfig"] = {"thinkingBudget": int(cfg["thinking"])}
    return {"systemInstruction": {"parts": [{"text": PROMPT}]},
            "contents": [{"role": "user", "parts": parts}], "generationConfig": gen}


def call(batch: List[Dict[str, Any]], cfg: Dict[str, Any], limiter: RateLimiter) -> Dict[str, Any]:
    body = json.dumps(request_body(batch, cfg)).encode()
    delay = 5.0
    for attempt in range(7):
        limiter.wait()
        try:
            req = urllib.request.Request(API.format(model=cfg["model"]), data=body, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "x-goog-api-key": cfg["key"]})
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.loads(r.read().decode("utf-8"))
            cand = (data.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts") or [])
            if cand.get("finishReason") == "MAX_TOKENS":
                raise ValueError("answer cut off (MAX_TOKENS)")
            if not text:
                raise ValueError(f"empty answer (finishReason={cand.get('finishReason')})")
            return {"answer": json.loads(text), "usage": data.get("usageMetadata") or {}}
        except urllib.error.HTTPError as exc:
            msg = http_message(exc)
            if exc.code in (429, 500, 502, 503, 504) and attempt < 6:
                m = re.search(r"retry in ([\d.]+)s", msg, re.I)
                wait = float(m.group(1)) + 1 if m else delay
                print(f"   {msg[:90]} -> retrying in {wait:.0f}s")
                time.sleep(wait)
                delay = min(delay * 2, 120)
                continue
            raise RuntimeError(msg) from None
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < 6:
                print(f"   {type(exc).__name__}: {str(exc)[:80]} -> retrying in {delay:.0f}s")
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            raise RuntimeError(str(exc)) from None
    raise RuntimeError("gave up after retries")


def save(j: Dict[str, Any], rec: Dict[str, Any], cfg: Dict[str, Any], usage: Dict[str, Any],
         n_in_batch: int) -> None:
    rec["user_id"] = j["user_id"]
    rec["metadata"] = {"source": j["path"].name, "generator": "llm", "model": cfg["model"],
                       "prompt_version": PROMPT_VERSION, "file_sha": j["sha"],
                       "batch_size": n_in_batch,
                       "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = j["target"].with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, j["target"])


def is_cached(j: Dict[str, Any], cfg: Dict[str, Any]) -> bool:
    if not j["target"].exists():
        return False
    try:
        meta = json.loads(j["target"].read_text(encoding="utf-8")).get("metadata") or {}
    except (OSError, ValueError):
        return False
    return (meta.get("file_sha") == j["sha"] and meta.get("model") == cfg["model"]
            and meta.get("prompt_version") == PROMPT_VERSION)


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", default=str(ASSETS), help="folder with resume PDFs (recursive)")
    ap.add_argument("--output", default=str(OUT_DIR), help="folder for the LLM JSON files")
    ap.add_argument("--limit", type=int, default=20, help="first N PDFs (default 20, 0 = all)")
    ap.add_argument("--start", type=int, default=1, help="start at PDF number N (1-based)")
    ap.add_argument("--batch-size", type=int, default=3, help="PDFs per request (default 3)")
    ap.add_argument("--force", action="store_true", help="ignore the cache and regenerate")
    ap.add_argument("--dry-run", action="store_true", help="show the batches, send nothing")
    args = ap.parse_args()

    load_env(HERE / ".env")
    cfg = {"key": os.environ.get("GEMINI_API_KEY", ""),
           "model": os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
           "thinking": os.environ.get("GEMINI_THINKING_BUDGET", "0").strip(),
           "rpm": int(os.environ.get("GEMINI_RPM", "10") or 10)}
    if not cfg["key"] and not args.dry_run:
        print("GEMINI_API_KEY is missing in LLM_Eval/.env")
        return 1

    src, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    pdfs = sorted((p for p in src.rglob("*.pdf") if p.is_file()), key=lambda p: p.name.lower())
    pdfs = pdfs[max(args.start, 1) - 1:]
    if args.limit > 0:
        pdfs = pdfs[:args.limit]
    if not pdfs:
        print(f"No PDFs found in {src}")
        return 1

    jobs, cached = [], 0
    for p in pdfs:
        j = {"path": p, "user_id": user_id_of(p), "sha": sha_file(p)}
        j["target"] = out / f"{j['user_id']}.json"
        if not args.force and is_cached(j, cfg):
            cached += 1
            continue
        jobs.append(j)

    batches = make_batches(jobs, max(args.batch_size, 1))
    print(f"Model: {cfg['model']}  prompt: {PROMPT_VERSION}  output: {out}")
    print(f"{len(pdfs)} PDFs: {cached} already done (cache), {len(jobs)} to generate "
          f"in {len(batches)} request(s) of up to {args.batch_size}")
    if args.dry_run:
        for i, b in enumerate(batches, 1):
            kb = sum(j["path"].stat().st_size for j in b) // 1024
            print(f"  request {i}: {len(b)} PDFs, {kb} KB: " + ", ".join(j["path"].name for j in b))
        return 0

    limiter = RateLimiter(cfg["rpm"])
    usage_rows, errors = [], []
    ok = failed = 0
    started = time.time()

    def run(batch: List[Dict[str, Any]]) -> None:
        nonlocal ok, failed
        t0 = time.time()
        try:
            res = call(batch, cfg, limiter)
            results = (res["answer"] or {}).get("results") or []
            by_id = {r.get("user_id"): r for r in results}
            if len(results) == len(batch) and not all(j["user_id"] in by_id for j in batch):
                by_id = {j["user_id"]: r for j, r in zip(batch, results)}   # ids mangled: use order
            missing = [j for j in batch if j["user_id"] not in by_id]
            if missing and len(batch) > 1:
                raise ValueError(f"{len(missing)} resume(s) missing in the answer")
            u = res["usage"]
            secs = round(time.time() - t0, 1)
            for j in batch:
                if j["user_id"] not in by_id:
                    raise ValueError("resume missing in the answer")
                save(j, by_id[j["user_id"]], cfg, u, len(batch))
                ok += 1
                print(f"   OK  {j['path'].name}")
            usage_rows.append({"files": " ".join(j["user_id"] for j in batch), "resumes": len(batch),
                               "input_tokens": u.get("promptTokenCount", 0),
                               "output_tokens": u.get("candidatesTokenCount", 0),
                               "total_tokens": u.get("totalTokenCount", 0), "seconds": secs})
            print(f"   tokens in {u.get('promptTokenCount', 0)} / out {u.get('candidatesTokenCount', 0)}"
                  f"  ({secs}s)")
        except Exception as exc:  # noqa: BLE001 - one bad batch must not stop the run
            if len(batch) > 1:
                print(f"   batch failed ({exc}); retrying its {len(batch)} resumes one by one")
                for j in batch:
                    run([j])
                return
            failed += 1
            errors.append(f"{batch[0]['path'].name}: {exc}")
            print(f"   FAILED {batch[0]['path'].name}: {exc}")

    try:
        for i, batch in enumerate(batches, 1):
            print(f"[request {i}/{len(batches)}] {len(batch)} PDF(s)")
            run(batch)
    except KeyboardInterrupt:
        print("\nStopped by user; finished files are kept.")

    if usage_rows:
        f = out / "_usage.csv"
        new = not f.exists()
        with open(f, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(usage_rows[0]))
            if new:
                w.writeheader()
            w.writerows(usage_rows)
    if errors:
        with open(out / "_errors.txt", "a", encoding="utf-8") as fh:
            fh.write("\n".join(errors) + "\n")
    tin = sum(r["input_tokens"] for r in usage_rows)
    tout = sum(r["output_tokens"] for r in usage_rows)
    print(f"\nDone in {round(time.time() - started, 1)}s: {ok} OK, {failed} failed, {cached} cached. "
          f"Tokens: {tin} in / {tout} out. Output: {out}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
