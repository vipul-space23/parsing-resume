"""
Batch resume parsing: resumes in automation_json_script/assets/ (any sub-folder)
-> automation_json_script/runs/<date_time>_<extractor>_<ner>/<user_id>.json

Every run writes into a NEW folder, so results of the current code never mix with
older ones (the old json_output/ folder is left as it is). The folder also gets
_run_info.json (parser version, extractor, NER, date).

    venv\\Scripts\\python.exe automation_json_script\\batch_parse.py --limit 100
    venv\\Scripts\\python.exe automation_json_script\\batch_parse.py --limit 100 --api
    venv\\Scripts\\python.exe automation_json_script\\batch_parse.py              # all files
    ... --extractor native          # old pdfplumber path instead of Docling
    ... --output some\\folder        # fixed folder instead of a new one per run
    ... --match-llm                  # only resumes with an LLM_Eval/llm_json reference
    ... --testing                    # always runs/testing, same user_id is replaced
                                     # (while changing the code; the compare page shows
                                     # it first because "testing" sorts above the dates)

Two ways to run:
  default   loads the parser + NER model inside this script (no server needed)
  --api     sends each file to the running server (.\\run.bat ner) at --url, exactly
            like uploading on the web UI

user_id: file name without extension and without a trailing "-resume":
    00029d32-31bb-4cc5-ea4a-08dc3d909fc9-resume.pdf -> 00029d32-31bb-4cc5-ea4a-08dc3d909fc9
Files already in json_output are skipped (use --force to redo). Also writes
json_output/_summary.csv (one row per resume) and _errors.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))                 # import the parser from the project folder

RESUME_EXTS = {".pdf", ".docx", ".doc", ".txt", ".md", ".rtf", ".odt", ".html", ".htm",
               ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def user_id_of(path: Path) -> str:
    return re.sub(r"[-_ ]?resume$", "", path.stem, flags=re.I) or path.stem


# --------------------------------------------------------------------------- local mode
class LocalParser:
    """Parser + NER loaded once in this process."""

    def __init__(self, use_ner: bool, extractor: str, verify: bool = False,
                 line: bool = False, gliner: bool = False, jobbert: bool = False) -> None:
        import cvparsing
        from cv_insights import analyze
        self.analyze = analyze
        refiners = []
        if use_ner:
            try:
                import ner_refiner as nr
                print("Loading NER model...")
                refiners.append(nr.NERRefiner(nr.NERModel()))
                print("NER: on")
            except Exception as exc:  # noqa: BLE001 - rules-only still works
                print(f"NER could not load ({exc}); continuing with rules only")
        else:
            print("NER: off (rules only)")
        if gliner or jobbert:                    # after NER, as in app.py
            import gliner_refiner
            print("Loading GLiNER / JobBERT...")
            models, problems = gliner_refiner.build(gliner, jobbert)
            if problems:                         # a comparison without the model would mislead
                raise SystemExit(f"Could not load: {problems}")
            refiners.append(models)
            print(f"GLiNER: {'on' if gliner else 'off'}, JobBERT: {'on' if jobbert else 'off'}")
        if line:
            import line_model
            print("Loading line model (MiniLM + BiLSTM)...")
            refiners.append(line_model.LineRefiner(line_model.LineModel()))
            print("Line model: on")
        if verify:
            import qwen_verifier
            print("Loading Qwen verifier (runs last)...")
            v = qwen_verifier._build()
            refiners.append(v)
            print(f"Verifier: {v.model.name} on {v.model.device}, mode {v.mode}, prompt {v.style}")
        self.parser = cvparsing.ResumeParser(refiners or None, extractor=extractor)

    def __call__(self, path: Path) -> dict:
        result = self.parser.parse(str(path))
        result["insights"] = self.analyze(result)
        return result


# --------------------------------------------------------------------------- api mode
class ApiParser:
    """POST each file to the running FastAPI server, like the web UI does."""

    def __init__(self, url: str, use_ner: bool, extractor: str) -> None:
        self.url = url.rstrip("/")
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=10) as r:
                print(f"Server OK: {r.read().decode('utf-8', 'replace')[:200]}")
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"Server not reachable at {self.url} ({exc}). "
                             f"Start it first with .\\run.bat ner") from exc
        self.query = "?llm=0" + ("" if use_ner else "&ner=0") + f"&extractor={extractor}"

    def __call__(self, path: Path) -> dict:
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                f"filename=\"{path.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(self.url + "/parse" + self.query, data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from None


# --------------------------------------------------------------------------- main
def count(x) -> int:
    return len(x) if isinstance(x, (list, dict)) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", default=str(HERE / "assets"), help="folder with resumes (searched recursively)")
    ap.add_argument("--output", default=None,
                    help="folder for JSON files (default: a new runs/<date_time>_... folder)")
    ap.add_argument("--extractor", choices=("docling", "native", "auto", "layout"), default=None,
                    help="extraction layer (default: docling if installed, else native)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N resumes (0 = all)")
    ap.add_argument("--start", type=int, default=1, help="start at resume number N (1-based)")
    ap.add_argument("--api", action="store_true", help="use the running server instead of loading the model here")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="server address for --api")
    ap.add_argument("--no-ner", action="store_true", help="skip the NER model")
    ap.add_argument("--force", action="store_true", help="re-parse files that already have a JSON")
    ap.add_argument("--verify", action="store_true",
                    help="run the Qwen verifier last (qwen_verifier.py; local mode only)")
    ap.add_argument("--line", action="store_true",
                    help="run the MiniLM + BiLSTM line model after NER (line_model.py; local mode only)")
    ap.add_argument("--gliner", action="store_true", help="GLiNER on the Experience section (local mode only)")
    ap.add_argument("--jobbert", action="store_true", help="JobBERT job-title check (local mode only)")
    ap.add_argument("--testing", action="store_true",
                    help="write to runs/testing and replace the JSON of the same user_id")
    ap.add_argument("--match-llm", nargs="?", const=str(ROOT / "LLM_Eval" / "llm_json"), default=None,
                    metavar="DIR", help="only resumes that have an LLM reference JSON (default LLM_Eval/llm_json)")
    args = ap.parse_args()
    if args.testing:
        args.output = args.output or str(HERE / "runs" / "testing")
        args.force = True

    logging.basicConfig(level=logging.WARNING)
    import cvparsing
    import docling_extractor
    extractor = args.extractor or docling_extractor.mode()
    ner_tag = ("rules" if args.no_ner else "ner") + ("_line" if args.line else "") \
        + ("_verify" if args.verify else "") + ("_gliner" if args.gliner else "") \
        + ("_jobbert" if args.jobbert else "")
    src = Path(args.input)
    if args.output:
        out = Path(args.output)
    else:
        out = HERE / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{extractor}_{ner_tag}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {out}")
    print(f"Extractor: {extractor}")
    with open(out / "_run_info.json", "w", encoding="utf-8") as fh:
        json.dump({"parser_version": cvparsing.PARSER_VERSION, "extractor": extractor,
                   "ner": not args.no_ner, "verify": args.verify, "gliner": args.gliner,
                   "jobbert": args.jobbert, "mode": "api" if args.api else "local",
                   "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "input": str(src)}, fh, indent=2)

    files = sorted((p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in RESUME_EXTS),
                   key=lambda p: p.name.lower())
    if not files:
        print(f"No resumes found in {src}")
        return 1
    if args.match_llm:
        ref = {p.stem for p in Path(args.match_llm).glob("*.json")}
        files = [p for p in files if user_id_of(p) in ref]
        print(f"--match-llm: {len(files)} resumes have an LLM JSON in {args.match_llm}")
    first = max(args.start, 1)
    files = files[first - 1:]
    if args.limit > 0:
        files = files[:args.limit]

    seen: dict = {}
    for p in files:
        seen.setdefault(user_id_of(p), []).append(p.name)
    for k, v in seen.items():
        if len(v) > 1:
            print(f"Warning: same user_id {k} for {', '.join(v)} (last one wins)")

    parse = (ApiParser(args.url, not args.no_ner, extractor) if args.api
             else LocalParser(not args.no_ner, extractor, args.verify, args.line,
                              args.gliner, args.jobbert))
    total, ok, skipped, failed = len(files), 0, 0, 0
    rows, errors = [], []
    started = time.time()

    for n, path in enumerate(files, first):
        user_id = user_id_of(path)
        target = out / f"{user_id}.json"
        tag = f"[{n - first + 1}/{total}] {path.name}"
        if target.exists() and not args.force:
            skipped += 1
            print(f"{tag}  skipped (already done)")
            continue
        t0 = time.time()
        try:
            result = parse(path)
            result["user_id"] = user_id
            result.setdefault("metadata", {})["source"] = path.name
            secs = round(time.time() - t0, 2)
            out.mkdir(parents=True, exist_ok=True)       # folder moved away during the run
            with open(target, "w", encoding="utf-8") as fh:
                json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
            info = result.get("basic_info") or {}
            contacts = info.get("contacts") or {}
            rows.append({
                "s_no": n, "user_id": user_id, "file_name": path.name, "status": "OK",
                "name": info.get("name") or "",
                "email": contacts.get("email") or "", "phone": contacts.get("phone") or "",
                "summary": "yes" if result.get("summary") else "",
                "jobs": count(result.get("experience")),
                "education": count(result.get("education")),
                "projects": count(result.get("projects")),
                "skills": count((result.get("skills") or {}).get("flat")),
                "extractor_used": (result["metadata"].get("extraction") or {}).get("used", ""),
                "warnings": "; ".join(result["metadata"].get("warnings") or []),
                "seconds": secs, "error": "",
            })
            ok += 1
            v = result["metadata"].get("verifier")
            qwen = (f"  | qwen: fixed {v.get('corrected')}, confirmed {v.get('confirmed')}, "
                    f"review {len(v.get('review') or [])}"
                    + (f", errors {len(v['errors'])}" if v.get("errors") else "")) if v else ""
            print(f"{tag}  OK  {secs}s{qwen}")
        except KeyboardInterrupt:
            print("\nStopped by user; finished files are kept.")
            break
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
            failed += 1
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            rows.append({"s_no": n, "user_id": user_id, "file_name": path.name,
                         "status": "FAILED", "error": str(exc)})
            print(f"{tag}  FAILED  {exc}")

    out.mkdir(parents=True, exist_ok=True)
    if rows:
        fields =["s_no", "user_id", "file_name", "status", "name", "email", "phone", "summary",
                  "jobs", "education", "projects", "skills", "extractor_used", "warnings",
                  "seconds", "error"]
        summary = out / "_summary.csv"
        if args.force and summary.exists():
            # re-parsed resumes replace their old row instead of adding a second one
            with open(summary, newline="", encoding="utf-8-sig") as fh:
                old = [r for r in csv.DictReader(fh)]
            redone = {r["user_id"] for r in rows}
            rows = [r for r in old if r.get("user_id") not in redone] + rows
            rows.sort(key=lambda r: r.get("user_id") or "")
            summary.unlink()
        new = not summary.exists()
        with open(summary, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(rows)
    if errors:
        with open(out / "_errors.txt", "a", encoding="utf-8") as fh:
            fh.write("\n".join(errors) + "\n")

    print(f"\nDone in {round(time.time() - started, 1)}s: {ok} OK, {failed} failed, "
          f"{skipped} skipped. Output: {out}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
