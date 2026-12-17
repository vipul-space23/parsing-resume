"""
Run Alibaba SmartResume on our resumes, with live progress and ETA.

Runs with SmartResume's OWN environment (srvenv), not the parser's venv:

    cd D:\\TATVA_TECHNOLOGUY\\re-pa\\SmartResume
    srvenv\\Scripts\\python.exe ..\\resume-parser\\automation_json_script\\run_smartresume.py --limit 1
    srvenv\\Scripts\\python.exe ..\\resume-parser\\automation_json_script\\run_smartresume.py --match-llm
    ... --file <one.pdf>             # a single file
    ... --types basic_info           # only some sections (faster test)
    ... --cpu                        # force CPU even when a GPU is there

Output: resume-parser/automation_json_script/runs/smartresume_raw/<user_id>.json
(SmartResume's own JSON, unchanged; converted to our format in a later step).
Files already done are skipped (--force redoes them). _timing.csv: seconds per resume.

Progress: a status line every --tick seconds while a resume is running (elapsed,
device, GPU memory), then the resume's time and the ETA for the rest.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXTS = {".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg"}


# the SmartResume sections that map to fields we compare (the other 5 are academic extras)
OUR_TYPES = ("basic_info", "work_experience", "education", "project_experience", "skills_strengths")


def _failed_tasks(obj) -> list:
    """Task names listed in SmartResume's extractionErrors, wherever they are nested."""
    out = []
    if isinstance(obj, dict):
        for e in obj.get("extractionErrors") or []:
            out.append(e.get("task") if isinstance(e, dict) else str(e))
        for k, v in obj.items():
            if k != "extractionErrors":
                out += _failed_tasks(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _failed_tasks(v)
    return out


def user_id_of(path: Path) -> str:
    return re.sub(r"[-_ ]?resume$", "", path.stem, flags=re.I) or path.stem


def fmt(sec: float) -> str:
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{s}s"


class LiveBar:
    """Terminal progress bar over all resumes; the current resume's running time is
    refreshed every second in the bar's text:

    resumes  42%|████████▍           | 5/12 [03:10<04:26, 38.1s/resume] now 00029d32 0:21 on cuda
    """

    def __init__(self, total: int, device: str) -> None:
        from tqdm import tqdm
        self.bar = tqdm(total=total, unit="resume", desc="resumes", dynamic_ncols=True,
                        bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                                   "[{elapsed}<{remaining}, {rate_fmt}] {postfix}")
        self.device = device
        self.current, self.t0 = "", time.time()
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._tick, daemon=True)
        self.th.start()

    def _tick(self) -> None:
        while not self.stop.wait(1.0):
            self._show()

    def _show(self) -> None:
        if not self.current:
            return
        extra = ""
        if self.device == "cuda":
            try:
                import torch
                extra = f" GPU {torch.cuda.memory_allocated() / 2**30:.1f}GB"
            except Exception:  # noqa: BLE001
                pass
        self.bar.set_postfix_str(f"now {self.current} {fmt(time.time() - self.t0)} on {self.device}{extra}")

    def begin(self, label: str) -> None:
        self.current, self.t0 = label, time.time()
        self._show()

    def end(self, msg: str) -> None:
        self.current = ""
        self.bar.write(msg)
        self.bar.update(1)

    def write(self, msg: str) -> None:
        self.bar.write(msg)

    def close(self) -> None:
        self.stop.set()
        self.bar.close()


class Heartbeat:
    """Prints 'still working' with elapsed time every `tick` seconds."""

    def __init__(self, label: str, tick: float, device: str) -> None:
        self.label, self.tick, self.device = label, tick, device
        self.stop = threading.Event()
        self.t0 = time.time()
        self.th = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        while not self.stop.wait(self.tick):
            extra = ""
            if self.device == "cuda":
                try:
                    import torch
                    extra = f"  GPU mem {torch.cuda.memory_allocated() / 2**30:.2f} GB"
                except Exception:  # noqa: BLE001
                    pass
            print(f"      ... {self.label}: working {fmt(time.time() - self.t0)} on {self.device}{extra}",
                  flush=True)

    def __enter__(self) -> "Heartbeat":
        self.th.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop.set()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", default=str(HERE / "assets"))
    ap.add_argument("--file", help="one resume file instead of the folder")
    ap.add_argument("--output", default=str(HERE / "runs" / "smartresume_raw"))
    ap.add_argument("--match-llm", nargs="?", const=str(ROOT / "LLM_Eval" / "llm_json"), default=None,
                    metavar="DIR", help="only resumes that have an LLM reference JSON")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--types", nargs="*", default=None,
                    help="sections (default: basic_info work_experience education "
                         "project_experience skills_strengths)")
    ap.add_argument("--workers", type=int, default=0,
                    help="sections at the same time (default: 1 on a GPU under 7 GB)")
    ap.add_argument("--cpu", action="store_true", help="hide the GPU")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tick", type=float, default=10.0, help="seconds between lines while loading")
    ap.add_argument("--logs", action="store_true", help="keep SmartResume's INFO log lines")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("SMARTRESUME_ONNX_DEVICE", "cpu")     # layout + OCR on CPU, LLM on GPU
    if a.types is None:
        a.types = list(OUR_TYPES)                               # the sections we compare

    # ---- files
    if a.file:
        files = [Path(a.file)]
    else:
        files = sorted((p for p in Path(a.input).rglob("*") if p.is_file() and p.suffix.lower() in EXTS),
                       key=lambda p: p.name.lower())
        if a.match_llm:
            ref = {p.stem for p in Path(a.match_llm).glob("*.json")}
            files = [p for p in files if user_id_of(p) in ref]
        files = files[max(a.start, 1) - 1:]
        if a.limit > 0:
            files = files[:a.limit]
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for p in files if a.force or not (out / f"{user_id_of(p)}.json").exists()]
    print(f"{len(files)} resumes, {len(files) - len(todo)} already done, {len(todo)} to run -> {out}")
    if not todo:
        return 0

    # ---- device + model load
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
        print(f"Device for the LLM: {device} ({name}), torch {torch.__version__}")
    except ImportError:
        device = "cpu"
    if device == "cpu":
        print("  note: on CPU one resume can take several minutes. GPU: see the torch cu124 install.")

    # SmartResume runs all sections at the same time (ThreadPoolExecutor without a limit);
    # on a small GPU (4 GB RTX 3050) they run out of memory together. Limit the workers.
    workers = a.workers
    if workers <= 0:
        workers = 4
        if device == "cuda":
            gb = torch.cuda.get_device_properties(0).total_memory / 2**30
            workers = 1 if gb < 7 else 2 if gb < 11 else 4
    print(f"Sections run {workers} at a time")

    t_load = time.time()
    print("Loading SmartResume (layout, OCR, LLM)...", flush=True)
    with Heartbeat("loading models", a.tick, device):
        import functools
        from concurrent.futures import ThreadPoolExecutor
        import smartresume.model.llm_client as llm_client
        llm_client.ThreadPoolExecutor = functools.partial(ThreadPoolExecutor, max_workers=workers)
        from smartresume import ResumeAnalyzer
        analyzer = ResumeAnalyzer(init_ocr=True, init_llm=True)
    types = a.types
    print(f"Loaded in {fmt(time.time() - t_load)}. Sections: {', '.join(types)}\n", flush=True)
    if not a.logs:                       # INFO lines would break the progress bar
        import logging
        logging.disable(logging.INFO)
        try:
            import transformers
            transformers.logging.set_verbosity_error()
        except Exception:  # noqa: BLE001
            pass

    # ---- run
    timing_file = out / "_timing.csv"
    new_csv = not timing_file.exists()
    done_secs: list = []
    bar = LiveBar(len(todo), device)
    try:
        with open(timing_file, "a", newline="", encoding="utf-8") as tf:
            w = csv.writer(tf)
            if new_csv:
                w.writerow(["user_id", "file", "seconds", "device", "status", "error"])
            for n, path in enumerate(todo, 1):
                uid = user_id_of(path)
                bar.begin(uid[:8])
                t0 = time.time()
                status, err = "OK", ""
                try:
                    result = analyzer.pipeline(cv_path=str(path), resume_id=uid, extract_types=types)
                    failed = _failed_tasks(result)
                    if result.get("error") or len(failed) >= len(types):
                        status = "FAILED"            # no JSON saved: the next run retries it
                        err = str(result.get("error") or f"all sections failed: {failed}")
                    else:
                        if failed:
                            status, err = "PARTIAL", f"failed sections: {failed}"
                        with open(out / f"{uid}.json", "w", encoding="utf-8") as fh:
                            json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
                    if device == "cuda":
                        torch.cuda.empty_cache()
                except KeyboardInterrupt:
                    bar.write("\nStopped by user; finished files are kept.")
                    break
                except Exception as exc:  # noqa: BLE001 - one bad file must not stop the run
                    status, err = "FAILED", f"{type(exc).__name__}: {exc}"
                    bar.write(traceback.format_exc())
                secs = time.time() - t0
                w.writerow([uid, path.name, round(secs, 1), device, status, err[:300]])
                tf.flush()
                if status != "FAILED":
                    done_secs.append(secs)
                avg = sum(done_secs) / len(done_secs) if done_secs else secs
                mark = {"OK": "✔", "PARTIAL": "~"}.get(status, "✘")
                bar.end(f"  {mark} {uid[:8]}  {status} in {fmt(secs)}"
                        f"   (average {fmt(avg)}, ETA {fmt(avg * (len(todo) - n))})"
                        + (f"\n      {err[:200]}" if err else ""))
    finally:
        bar.close()
    print(f"Done. Output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
