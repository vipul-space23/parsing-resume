"""
LLM check of the parser (Gemini), in BATCHES, compared with the human review.

Flow
  1. Service 1 (cache_parser.py): our parser JSON -> compact values, cached
  2. Service 2 (cache_human.py):  human review    -> 0/1, cached
  3. Here: resumes not checked yet are grouped, N per request (--batch-size, default 5):
       one instruction + field list for the whole batch (sent once, not per resume),
       then per resume: its file (PDF / image) or text (Word) + its compact parser values.
     Gemini returns structured JSON per resume:
       present: [16 x 0/1], parsed: [16 x 0/1], problems: only the wrong fields, summary.
  4. Results -> llm_evaluations.json (cache: never sent again unless file / values / model /
     prompt change), Excel rebuilt after every batch (report.py).

Setup: GEMINI_API_KEY in LLM_Eval/.env (it wins over Windows environment variables).

    venv\\Scripts\\python.exe LLM_Eval\\llm_eval.py --dry-run                 # one batch: show it + token count, no cost
    venv\\Scripts\\python.exe -u LLM_Eval\\llm_eval.py --limit 10             # check 10 resumes (2 requests of 5)
    venv\\Scripts\\python.exe -u LLM_Eval\\llm_eval.py --only-human --limit 20
    venv\\Scripts\\python.exe LLM_Eval\\report.py                             # only rebuild the Excel
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import cache_human
import cache_parser
import report
from common import EXCEL_FILE, HERE, LLM_KEYS, RESULTS_FILE, load_json, ra, save_json, sha_obj

PROMPT_FILE = HERE / "prompt.txt"           # edit the wording there; a change re-checks resumes
CAUSES = ["table", "two_columns", "scanned_image", "icons_symbols", "header_footer", "graphic_text",
          "unusual_heading", "formatting", "parser_logic", "other"]
LAYOUTS = ["single_column", "two_columns", "table_based", "scanned", "creative", "mixed"]
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:{method}"
MAX_BATCH_BYTES = 14 * 1024 * 1024        # inline request limit is 20 MB (base64 adds a third)

FIELD_HELP = {
    "name": "candidate's full name", "headline": "current job title / headline",
    "email": "email address(es)", "phone": "phone number(s)", "location": "candidate's address / city",
    "linkedin": "LinkedIn URL", "github": "GitHub URL", "other_links": "other websites / profiles",
    "headings": "section headings and the section type each was mapped to",
    "summary": "profile summary / objective", "skills": "skills list",
    "experience": "jobs: title | company | location | dates", "education": "degree | field | institution | dates | grade",
    "projects": "projects: name | dates", "certifications": "certificates: name | issuer | date",
    "languages": "spoken languages",
}

SYSTEM = (PROMPT_FILE.read_text(encoding="utf-8")
          .replace("{FIELDS}", "\n".join(f"{i + 1:>2}. {k}: {FIELD_HELP[k]}" for i, k in enumerate(LLM_KEYS)))
          .replace("{N}", str(len(LLM_KEYS))))
PROMPT_VERSION = "v3-" + sha_obj(SYSTEM)[:8]    # changes whenever prompt.txt changes


def schema() -> Dict[str, Any]:
    ints = {"type": "ARRAY", "items": {"type": "INTEGER"}}
    item = {"type": "OBJECT", "properties": {
        "user_id": {"type": "STRING"}, "present": ints, "parsed": ints,
        "problems": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "field": {"type": "STRING", "enum": LLM_KEYS}, "why": {"type": "STRING"},
            "cause": {"type": "STRING", "enum": CAUSES}},
            "required": ["field", "why", "cause"]}},
        "layout": {"type": "STRING", "enum": LAYOUTS},
        "summary": {"type": "STRING"}},
        "required": ["user_id", "present", "parsed", "problems", "layout", "summary"]}
    return {"type": "OBJECT", "properties": {"results": {"type": "ARRAY", "items": item}}, "required": ["results"]}


# --------------------------------------------------------------------------- config / http
def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.strip().strip('"').strip("'")
            if v:                                   # .env wins over Windows environment variables
                os.environ[k.strip()] = v


def post(cfg: Dict[str, Any], method: str, body: Dict[str, Any], timeout: int = 300) -> Dict[str, Any]:
    req = urllib.request.Request(API.format(model=cfg["model"], method=method), data=json.dumps(body).encode(),
                                 method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": cfg["key"]})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_message(exc: urllib.error.HTTPError) -> str:
    msg = exc.read().decode("utf-8", "replace")
    m = re.search(r'"message":\s*"([^"]+)"', msg)
    return f"HTTP {exc.code}: {m.group(1) if m else msg[:300]}"


class RateLimiter:
    def __init__(self, rpm: int) -> None:
        self.gap, self.next, self.lock = 60.0 / max(rpm, 1), 0.0, threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


# --------------------------------------------------------------------------- request
def resume_part(entry: Dict[str, Any], send: str) -> Dict[str, Any]:
    path, ext = Path(entry["file_path"]), entry["ext"]
    if send == "file" and ext == ".pdf":
        return {"inline_data": {"mime_type": "application/pdf", "data": base64.b64encode(path.read_bytes()).decode()}}
    if send == "file" and ext in ra.IMAGE_TYPES:
        return {"inline_data": {"mime_type": ra.IMAGE_TYPES[ext], "data": base64.b64encode(path.read_bytes()).decode()}}
    import cvparsing                                     # Word files (or --send text)
    doc = cvparsing.extract_document(str(path))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(l.text.replace("\t", "  ") for l in doc.lines))[:20000]
    return {"text": text}


def values_text(values: Dict[str, List[str]]) -> str:
    return "\n".join(f"{k}: " + (" || ".join(values[k]) if values[k] else "-") for k in LLM_KEYS)


def batch_parts(batch: List[Dict[str, Any]], send: str) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = []
    for n, e in enumerate(batch, 1):
        parts.append({"text": f"=== RESUME {n} | user_id: {e['user_id']} ==="})
        parts.append(resume_part(e, send))
        parts.append({"text": f"--- PARSER OUTPUT for {e['user_id']} ('-' = nothing) ---\n" + values_text(e["values"])})
    parts.append({"text": f"Return results for all {len(batch)} resumes."})
    return parts


def input_hash(e: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    return sha_obj([PROMPT_VERSION, cfg["model"], cfg["send"], e["file_sha"], e["values_sha"]])


def make_batches(jobs: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    out, cur, cur_bytes = [], [], 0
    for e in jobs:
        b = Path(e["file_path"]).stat().st_size if e["ext"] in (".pdf", *ra.IMAGE_TYPES) else 50_000
        if cur and (len(cur) >= size or cur_bytes + b > MAX_BATCH_BYTES):
            out.append(cur)
            cur, cur_bytes = [], 0
        cur.append(e)
        cur_bytes += b
    if cur:
        out.append(cur)
    return out


def call(batch: List[Dict[str, Any]], cfg: Dict[str, Any], limiter: RateLimiter) -> Dict[str, Any]:
    gen: Dict[str, Any] = {"temperature": 0, "responseMimeType": "application/json", "responseSchema": schema(),
                           "maxOutputTokens": 600 * len(batch) + 500}
    if cfg["thinking"] != "":
        gen["thinkingConfig"] = {"thinkingBudget": int(cfg["thinking"])}
    body = {"systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": [{"role": "user", "parts": batch_parts(batch, cfg["send"])}], "generationConfig": gen}
    delay = 5.0
    for attempt in range(7):
        limiter.wait()
        try:
            data = post(cfg, "generateContent", body)
            cand = (data.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts") or [])
            if not text:
                raise RuntimeError(f"empty answer (finishReason={cand.get('finishReason')})")
            return {"answer": json.loads(text), "usage": data.get("usageMetadata") or {},
                    "finish": cand.get("finishReason")}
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
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt < 6:
                print(f"   {type(exc).__name__}: {str(exc)[:80]} -> retrying in {delay:.0f}s")
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            raise RuntimeError(str(exc)) from None
    raise RuntimeError("gave up after retries")


def to_record(e: Dict[str, Any], res: Dict[str, Any], cfg: Dict[str, Any], usage: Dict[str, int],
              secs: float) -> Dict[str, Any]:
    present, parsed = res.get("present") or [], res.get("parsed") or []
    if len(present) != len(LLM_KEYS) or len(parsed) != len(LLM_KEYS):
        raise ValueError(f"expected {len(LLM_KEYS)} values, got {len(present)}/{len(parsed)}")
    probs = {p.get("field"): p for p in res.get("problems") or []}
    fields = {}
    for i, k in enumerate(LLM_KEYS):
        p = (probs.get(k) or {}) if not parsed[i] else {}
        fields[k] = {"present": 1 if present[i] else 0, "parsed": 1 if parsed[i] else 0,
                     "problem": str(p.get("why") or "")[:200],
                     "cause": p.get("cause") if p.get("cause") in CAUSES else ("" if parsed[i] else "other")}
    return {"user_id": e["user_id"], "file": e["file"], "model": cfg["model"], "prompt_version": PROMPT_VERSION,
            "send": cfg["send"], "input_hash": input_hash(e, cfg),
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "fields": fields, "layout": res.get("layout") if res.get("layout") in LAYOUTS else None,
            "summary": str(res.get("summary") or "")[:300], "usage": usage, "seconds": secs}


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="check at most N resumes this run (0 = all)")
    ap.add_argument("--start", type=int, default=1, help="start at resume number N (sorted by user_id)")
    ap.add_argument("--ids", default="", help="comma-separated user_ids to check")
    ap.add_argument("--only-human", action="store_true", help="only resumes already reviewed by a human")
    ap.add_argument("--batch-size", type=int, default=5, help="resumes per request (1-10)")
    ap.add_argument("--send", choices=["file", "text"], default="file",
                    help="file: PDF/image as file, Word as text (default). text: always extracted text")
    ap.add_argument("--force", action="store_true", help="ignore the cache and ask again")
    ap.add_argument("--dry-run", action="store_true", help="show the first batch and its token count; no cost")
    args = ap.parse_args()

    load_env(HERE / ".env")
    cfg = {"key": os.environ.get("GEMINI_API_KEY", "").strip(),
           "model": os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip(),
           "thinking": os.environ.get("GEMINI_THINKING_BUDGET", "0").strip(), "send": args.send}
    rpm = int(os.environ.get("GEMINI_RPM", "10") or 10)
    size = max(1, min(args.batch_size, 10))

    parser = cache_parser.refresh()                     # service 1
    human = cache_human.refresh()                       # service 2
    store = load_json(RESULTS_FILE, {"evaluations": {}})
    results: Dict[str, Any] = store["evaluations"]
    ids = sorted(parser)
    print(f"[llm results]  {len(results)} checked so far")
    if not cfg["key"]:
        print(f"No GEMINI_API_KEY: put it in {HERE / '.env'}")
        return 1

    todo = ids
    if args.ids:
        want = {x.strip() for x in args.ids.split(",") if x.strip()}
        todo = [u for u in todo if u in want]
    if args.only_human:
        todo = [u for u in todo if u in human]
    todo = todo[max(args.start, 1) - 1:]
    jobs, cached = [], 0
    for uid in todo:
        e = parser[uid]
        if not e.get("file_path"):
            continue
        if not args.force and (results.get(uid) or {}).get("input_hash") == input_hash(e, cfg):
            cached += 1
            continue
        jobs.append(e)
        if args.limit and len(jobs) >= args.limit:
            break
    batches = make_batches(jobs, size)
    print(f"To check: {len(jobs)} resumes in {len(batches)} request(s) of up to {size}   "
          f"cached (skipped): {cached}   model: {cfg['model']}")
    if not batches:
        print(report.build_excel(results, human, ids, parser) or f"Report: {EXCEL_FILE}")
        return 0

    if args.dry_run:
        b = batches[0]
        parts = batch_parts(b, cfg["send"])
        print("\n--- SYSTEM (sent once per request) ---\n" + SYSTEM)
        print("\n--- REQUEST ---")
        for p in parts:
            print(f"[file {p['inline_data']['mime_type']}]" if "inline_data" in p else p["text"][:1500])
        try:
            n = post(cfg, "countTokens", {"contents": [{"role": "user", "parts": parts + [{"text": SYSTEM}]}]})
            t = n.get("totalTokens") or 0
            print(f"\nInput tokens for this batch of {len(b)}: {t}  (~{t // len(b)} per resume, "
                  f"+ ~120-200 output tokens per resume)")
        except urllib.error.HTTPError as exc:
            print("\nCould not count tokens: " + http_message(exc))
        return 0

    limiter = RateLimiter(rpm)
    done = failed = tokens = 0
    errors: List[str] = []
    started = time.time()
    warned = False
    queue = list(batches)
    try:
        while queue:
            batch = queue.pop(0)
            t0 = time.time()
            label = f"[batch of {len(batch)}]"
            try:
                out = call(batch, cfg, limiter)
            except Exception as exc:  # noqa: BLE001
                if len(batch) > 1:                       # split and try the resumes one by one
                    print(f"{label} FAILED ({str(exc)[:100]}) -> retrying one by one")
                    queue[:0] = [[e] for e in batch]
                    continue
                failed += 1
                errors.append(f"{batch[0]['user_id']}: {exc}")
                print(f"  {batch[0]['user_id']}  FAILED  {str(exc)[:140]}")
                continue
            u = out["usage"]
            total = u.get("totalTokenCount", 0)
            tokens += total
            share = {"prompt": u.get("promptTokenCount", 0) // len(batch),
                     "output": u.get("candidatesTokenCount", 0) // len(batch),
                     "thinking": u.get("thoughtsTokenCount", 0) // len(batch), "total": total // len(batch),
                     "batch_size": len(batch)}
            secs = round((time.time() - t0) / len(batch), 1)
            got = {str(r.get("user_id", "")).strip(): r for r in (out["answer"].get("results") or [])}
            print(f"{label} {total} tokens ({total // len(batch)} per resume), {round(time.time() - t0)}s")
            retry = []
            for e in batch:
                res = got.get(e["user_id"])
                try:
                    if res is None:
                        raise ValueError("missing from the answer")
                    rec = to_record(e, res, cfg, share, secs)
                except ValueError as exc:
                    if len(batch) > 1:
                        retry.append([e])
                        print(f"  {e['user_id']}  {exc} -> will retry alone")
                    else:
                        failed += 1
                        errors.append(f"{e['user_id']}: {exc}")
                        print(f"  {e['user_id']}  FAILED  {exc}")
                    continue
                results[e["user_id"]] = rec
                done += 1
                bad = [k for k in LLM_KEYS if rec["fields"][k]["parsed"] == 0]
                print(f"  {e['user_id']}  [{rec['layout'] or '?'}]  "
                      + (", ".join(f"{k} ({rec['fields'][k]['cause']})" for k in bad) if bad else "all correct"))
            queue[:0] = retry
            save_json(RESULTS_FILE, store)
            err = report.build_excel(results, human, ids, parser)
            if err and not warned:
                print("   " + err)
                warned = True
    except KeyboardInterrupt:
        print("\nStopped: finished results are saved.")

    if errors:
        with open(HERE / "llm_errors.txt", "a", encoding="utf-8") as fh:
            fh.write("\n".join(f"{datetime.now():%Y-%m-%d %H:%M} {x}" for x in errors) + "\n")
    save_json(RESULTS_FILE, store)
    err = report.build_excel(results, human, ids, parser)
    print(f"\nDone in {round(time.time() - started)}s: {done} checked, {failed} failed, {tokens} tokens "
          f"({tokens // max(done, 1)} per resume).")
    print(err or f"Report: {EXCEL_FILE}")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
