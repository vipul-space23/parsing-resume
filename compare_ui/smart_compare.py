"""
Two-stage evaluation (SmartResume Part III): our parser JSON vs the reference JSON.

Stage 1 - entity alignment: jobs / degrees / projects / certificates of the two sides are
          paired one-to-one with the Hungarian algorithm (scipy linear_sum_assignment), so
          order does not matter and one job is never counted twice.
Stage 2 - multi-strategy field matching, per field type:
          exact (email), digits (phone: last 10), fuzzy text (names, companies, titles;
          "Pvt Ltd" = "Private Limited", "Mr." dropped), dates (YYYY-MM; a missing month on
          one side still matches the same year), sets (skills, languages).

Scores per field: precision (of what we filled, how much is right), recall (of what the
reference has, how much we got) and F1. Old run vs new run side by side.

    venv\\Scripts\\python.exe compare_ui\\smart_compare.py                  # first 5, with details
    venv\\Scripts\\python.exe compare_ui\\smart_compare.py 1000 --quiet     # all, table only
    venv\\Scripts\\python.exe compare_ui\\smart_compare.py 1000 --worst exp_company
    venv\\Scripts\\python.exe compare_ui\\smart_compare.py 1000 --csv errors.csv
    ... --old <run folder> --new <run folder> --llm <reference folder>
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Optional, Tuple

from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------------- normalising
_ABBR = {
    "pvt": "private", "ltd": "limited", "co": "company", "corp": "corporation", "inc": "",
    "llp": "", "univ": "university", "dept": "department", "engg": "engineering",
    "mgmt": "management", "intl": "international", "tech": "technology", "sr": "senior",
    "jr": "junior", "asst": "assistant", "mgr": "manager", "exec": "executive", "&": "and",
}
_HONORIFIC = re.compile(r"\b(?:mr|mrs|ms|miss|dr|er|shri|smt)\b\.?\s*", re.I)


def norm(s: Any) -> str:
    s = _HONORIFIC.sub(" ", str(s or "").lower().replace("&", " and "))
    toks = re.findall(r"[a-z0-9]+", s)
    return " ".join(t for t in (_ABBR.get(t, t) for t in toks) if t)


def text_sim(a: Any, b: Any) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if f" {a} " in f" {b} " or f" {b} " in f" {a} ":       # whole-word containment
        return 0.9
    ta, tb = set(a.split()), set(b.split())
    jacc = len(ta & tb) / len(ta | tb)
    seq = SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio()
    return max(jacc, seq)


def digits(s: Any) -> str:
    return re.sub(r"\D", "", str(s or ""))[-10:]


def ym(s: Any) -> Tuple[Optional[str], Optional[str]]:
    m = re.match(r"\s*(\d{4})(?:-(\d{2}))?", str(s or ""))
    return (m.group(1), m.group(2)) if m else (None, None)


# --------------------------------------------------------------------------- strategies
def fuzzy(threshold: float) -> Callable[[Any, Any], bool]:
    return lambda a, b: text_sim(a, b) >= threshold


def date_match(a: Any, b: Any) -> bool:
    (ya, ma), (yb, mb) = ym(a), ym(b)
    return bool(ya) and ya == yb and (ma == mb or not ma or not mb)


def present(v: Any) -> bool:
    return v not in (None, "", [], {})


# entity type -> (fields with strategy, keys used for alignment with weights)
ENTITIES: Dict[str, Dict[str, Any]] = {
    "experience": {
        "fields": {"title": fuzzy(0.8), "company": fuzzy(0.8), "start_date": date_match,
                   "end_date": "end", "location": fuzzy(0.7)},
        "align": {"company": 0.4, "title": 0.3, "start_date": 0.3},
    },
    "education": {
        "fields": {"institution": fuzzy(0.7), "degree": fuzzy(0.7), "end_date": date_match},
        "align": {"institution": 0.4, "degree": 0.4, "end_date": 0.2},
    },
    "projects": {"fields": {"name": fuzzy(0.7)}, "align": {"name": 1.0}},
    "certifications": {"fields": {"name": fuzzy(0.7)}, "align": {"name": 1.0}},
}
SHORT = {"experience": "exp", "education": "edu", "projects": "proj", "certifications": "cert"}


def pair_sim(gold: Dict, pred: Dict, weights: Dict[str, float]) -> float:
    s = 0.0
    for k, w in weights.items():
        if k.endswith("date"):
            s += w * (1.0 if date_match(gold.get(k), pred.get(k)) else 0.0)
        else:
            s += w * text_sim(gold.get(k), pred.get(k))
    return s


def align(gold: List[Dict], pred: List[Dict], weights: Dict[str, float],
          min_sim: float = 0.35) -> List[Tuple[int, int]]:
    """Stage 1: Hungarian one-to-one pairing, pairs below min_sim are dropped."""
    if not gold or not pred:
        return []
    sim = [[pair_sim(g, p, weights) for p in pred] for g in gold]
    rows, cols = linear_sum_assignment([[-x for x in r] for r in sim])
    return [(i, j) for i, j in zip(rows, cols) if sim[i][j] >= min_sim]


# --------------------------------------------------------------------------- scoring
class Tally:
    """per field: tp, number we filled (pred), number in reference (gold)"""

    def __init__(self) -> None:
        self.c: Dict[str, List[int]] = {}

    def add(self, field: str, tp: int, pred: int, gold: int) -> None:
        a = self.c.setdefault(field, [0, 0, 0])
        a[0] += tp; a[1] += pred; a[2] += gold

    def merge(self, other: "Tally") -> None:
        for f, (t, p, g) in other.c.items():
            self.add(f, t, p, g)

    def prf(self, field: str) -> Tuple[float, float, float]:
        t, p, g = self.c.get(field, (0, 0, 0))
        prec = t / p if p else (1.0 if not g else 0.0)
        rec = t / g if g else (1.0 if not p else 0.0)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return prec, rec, f1


def score(gold: Dict, pred: Dict) -> Tuple[Tally, List[Tuple[str, str]]]:
    t, problems = Tally(), []

    def note(field: str, msg: str) -> None:
        problems.append((field, msg))

    gb, pb = gold.get("basic_info") or {}, pred.get("basic_info") or {}
    gn, pn = gb.get("name"), pb.get("name")
    ok = present(gn) and present(pn) and text_sim(gn, pn) >= 0.85
    t.add("name", int(ok), int(present(pn)), int(present(gn)))
    if not ok and (present(gn) or present(pn)):
        note("name", f"ours={pn!r}  ref={gn!r}")

    gc, pc = gb.get("contacts") or {}, pb.get("contacts") or {}
    for field, key, fn in (("email", "email", lambda x: str(x).lower().strip()),
                           ("phone", "phone", digits)):
        G = {fn(x) for x in gc.get(key) or [] if fn(x)}
        P = {fn(x) for x in pc.get(key) or [] if fn(x)}
        t.add(field, len(G & P), len(P), len(G))
        if G - P:
            note(field, f"missing {sorted(G - P)}")
        if P - G:
            note(field, f"extra {sorted(P - G)}")

    gl, pl = (gb.get("location") or {}), (pb.get("location") or {})
    gcity, pcity = gl.get("city"), pl.get("city")
    ok = present(gcity) and text_sim(gcity, pcity) >= 0.8
    t.add("location_city", int(ok), int(present(pcity)), int(present(gcity)))
    if not ok and present(gcity):
        note("location_city", f"ours={pcity!r}  ref={gcity!r}")

    for kind, spec in ENTITIES.items():
        G, P = gold.get(kind) or [], pred.get(kind) or []
        pairs = align(G, P, spec["align"])
        s = SHORT[kind]
        t.add(f"{s}_entries", len(pairs), len(P), len(G))
        paired_g = {i for i, _ in pairs}
        paired_p = {j for _, j in pairs}
        for i, g in enumerate(G):
            if i not in paired_g:
                note(f"{s}_entries", "missing " + _label(kind, g))
        for j, p in enumerate(P):
            if j not in paired_p:
                note(f"{s}_entries", "extra " + _label(kind, p))
        for f, strat in spec["fields"].items():
            name = f"{s}_{f}"
            tp = 0
            for i, j in pairs:
                g, p = G[i], P[j]
                if strat == "end":
                    gcur, pcur = bool(g.get("is_current")), bool(p.get("is_current"))
                    hit = (gcur and pcur) or (not gcur and not pcur and date_match(g.get(f), p.get(f)))
                    gv, pv = (g.get(f) or ("present" if gcur else None)), (p.get(f) or ("present" if pcur else None))
                else:
                    gv, pv = g.get(f), p.get(f)
                    hit = present(gv) and present(pv) and strat(gv, pv)
                tp += int(bool(hit))
                if not hit and present(gv):
                    note(name, f"{_label(kind, g)}  ours={pv!r}  ref={gv!r}")
            n_pred = sum(1 for p in P if present(p.get(f)) or (strat == "end" and p.get("is_current")))
            n_gold = sum(1 for g in G if present(g.get(f)) or (strat == "end" and g.get("is_current")))
            t.add(name, tp, n_pred, n_gold)

    for field, getter in (("skills", lambda d: (d.get("skills") or {}).get("flat") or []),
                          ("languages", lambda d: [x.get("language") for x in d.get("languages") or []])):
        G = {norm(x) for x in getter(gold) if norm(x)}
        P = {norm(x) for x in getter(pred) if norm(x)}
        t.add(field, len(G & P), len(P), len(G))
        if G - P and field == "languages":
            note(field, f"missing {sorted(G - P)}")
    return t, problems


def _label(kind: str, e: Dict) -> str:
    if kind == "experience":
        return f"[{e.get('title')} @ {e.get('company')} {e.get('start_date') or ''}]"
    if kind == "education":
        return f"[{e.get('degree')} | {e.get('institution')}]"
    return f"[{e.get('name')}]"


# --------------------------------------------------------------------------- main
FIELD_ORDER = ["name", "email", "phone", "location_city",
               "exp_entries", "exp_title", "exp_company", "exp_start_date", "exp_end_date", "exp_location",
               "edu_entries", "edu_institution", "edu_degree", "edu_end_date",
               "proj_entries", "proj_name", "cert_entries", "cert_name", "skills", "languages"]


def load(folder: str, uid: str) -> Optional[Dict]:
    p = os.path.join(folder, uid + ".json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("limit", nargs="?", type=int, default=5)
    ap.add_argument("--old", default="automation_json_script/old_runs/20261216_114552_docling_ner")
    ap.add_argument("--new", default="automation_json_script/runs/testing")
    ap.add_argument("--llm", default="LLM_Eval/llm_json", help="reference (ground truth) folder")
    ap.add_argument("--quiet", action="store_true", help="only the score table")
    ap.add_argument("--worst", metavar="FIELD", help="list the resumes with the most errors in FIELD")
    ap.add_argument("--csv", metavar="FILE", help="write every problem as a row (user_id, field, detail)")
    a = ap.parse_args()
    os.chdir(ROOT)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    new_ids = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(a.new, "*.json"))
                     if not os.path.basename(p).startswith("_"))
    ids = [u for u in new_ids if os.path.exists(os.path.join(a.llm, u + ".json"))][:a.limit]
    if not ids:
        print(f"No resumes with both {a.new} and {a.llm} JSON.")
        return 1
    has_old = os.path.isdir(a.old)
    tot_old, tot_new = Tally(), Tally()
    rows, worst = [], []
    for uid in ids:
        gold = load(a.llm, uid)
        new = load(a.new, uid)
        t_new, probs = score(gold, new)
        tot_new.merge(t_new)
        old = load(a.old, uid) if has_old else None
        if old is not None:
            tot_old.merge(score(gold, old)[0])
        rows += [(uid, f, m) for f, m in probs]
        if a.worst:
            worst.append((sum(1 for f, _ in probs if f == a.worst), uid,
                          [m for f, m in probs if f == a.worst]))
        if not a.quiet and not a.worst:
            print(f"\n=== {uid}")
            for f, m in probs:
                print(f"    {f:16} {m[:220]}")

    if a.worst:
        print(f"\nResumes with the most '{a.worst}' problems:")
        for n, uid, msgs in sorted(worst, reverse=True)[:15]:
            if n:
                print(f"\n  {uid}  ({n})")
                for m in msgs[:6]:
                    print(f"      {m[:200]}")

    print(f"\n{len(ids)} resumes  (reference: {a.llm})")
    head = f"{'field':16} {'P':>5} {'R':>5} {'F1':>5}   {'n_ref':>5}"
    print(head + (f"   {'old F1':>6}  change" if has_old else ""))
    for f in FIELD_ORDER:
        if f not in tot_new.c:
            continue
        p, r, f1 = tot_new.prf(f)
        line = f"{f:16} {p:5.0%} {r:5.0%} {f1:5.0%}   {tot_new.c[f][2]:>5}"
        if has_old and f in tot_old.c:
            of1 = tot_old.prf(f)[2]
            d = f1 - of1
            line += f"   {of1:6.0%}  {'+' if d >= 0 else ''}{d:.0%}"
        print(line)
    for label, tal in (("MACRO F1 (new)", tot_new),) + ((("MACRO F1 (old)", tot_old),) if has_old and tot_old.c else ()):
        fs = [tal.prf(f)[2] for f in FIELD_ORDER if f in tal.c]
        print(f"{label:16} {sum(fs) / len(fs):17.0%}")

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["user_id", "field", "detail"])
            w.writerows(rows)
        print(f"\n{len(rows)} problems written to {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
