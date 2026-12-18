"""Step 4: Experience accuracy before / after the new models, against the Gemini reference.

    venv\\Scripts\\python.exe compare_ui\\experience_report.py
    ... --runs before=<folder> gliner=<folder> both=<folder> --examples 5

The first run is "before", the last one "after" (the examples compare these two). Only resumes
present in every run and in the reference count, so all columns use the same resumes.
Matching is smart_compare.py's. The reference was made by Gemini: it can be wrong too, so
read the "worse" examples before believing them.
"""
import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smart_compare as sc  # noqa: E402

FIELDS = [("exp_entries", "jobs found"), ("exp_title", "title"), ("exp_company", "company"),
          ("exp_start_date", "start date"), ("exp_end_date", "end date"), ("exp_location", "location")]
SPEC = sc.ENTITIES["experience"]
R = "automation_json_script/runs/"


def value(entry, field):
    v = entry.get(field)
    return v or ("present" if field == "end_date" and entry.get("is_current") else None)


def hit(field, gold, ours):
    g, o = value(gold, field), value(ours, field)
    if not g or not o:
        return False
    if field == "end_date":
        a, b = bool(gold.get("is_current")), bool(ours.get("is_current"))
        return (a and b) or (not a and not b and sc.date_match(gold.get(field), ours.get(field)))
    return bool(SPEC["fields"][field](g, o))


def outcomes(gold, pred):
    """{(reference job, field): (right?, our value)} for title, company and dates."""
    G, P = gold.get("experience") or [], pred.get("experience") or []
    pair = dict(sc.align(G, P, SPEC["align"]))
    out = {}
    for i, g in enumerate(G):
        o = P[pair[i]] if i in pair else {}
        for f in ("title", "company", "start_date", "end_date"):
            if value(g, f):
                out[i, f] = (hit(f, g, o), value(o, f) if i in pair else "(job not found)")
    return out


def supplied(gold, pred):
    """Values that GLiNER supplied: [(field, right?)] (needs a reference value to judge)."""
    G, P = gold.get("experience") or [], pred.get("experience") or []
    pair = {j: i for i, j in sc.align(G, P, SPEC["align"])}
    out = []
    for c in ((pred.get("metadata") or {}).get("relations") or {}).get("changes") or []:
        m = re.fullmatch(r"experience\[(\d+)\]\.(title|company)", c.get("field", ""))
        if c.get("source") != "gliner" or not m:
            continue
        j = next((k for k, e in enumerate(P) if e.get(m.group(2)) == c["new"]), None)
        if j is not None:
            out.append((m.group(2), j in pair and hit(m.group(2), G[pair[j]], P[j])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[f"before={R}s4_before", f"gliner={R}s4_gliner", f"both={R}s4_both"])
    ap.add_argument("--llm", default="LLM_Eval/llm_json")
    ap.add_argument("--examples", type=int, default=5)
    a = ap.parse_args()
    os.chdir(sc.ROOT)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    runs = [r.split("=", 1) for r in a.runs]
    missing = [f for _, f in runs if not os.path.isdir(f)]
    if missing or len(runs) < 2:
        print(f"Need at least two runs; folder(s) not found: {missing}")
        return 1
    ids = set.intersection(*[{p.stem for p in Path(f).glob("*.json") if not p.name.startswith("_")}
                             for f in [x[1] for x in runs] + [a.llm]])
    ids = sorted(ids)
    if not ids:
        print("No resume is in every run and in the reference.")
        return 1
    gold = {u: sc.load(a.llm, u) for u in ids}
    data = {n: {u: sc.load(f, u) for u in ids} for n, f in runs}
    names = [n for n, _ in runs]

    tallies = {}
    for n in names:
        tallies[n] = sc.Tally()
        for u in ids:
            tallies[n].merge(sc.score(gold[u], data[n][u])[0])
    print(f"{len(ids)} resumes, the same in every run\n")
    print("F1 (precision / recall)\n" + f"{'field':<12}" + "".join(f"{n:>22}" for n in names) + f"{'change':>9}")
    for key, label in FIELDS:
        prf = [tallies[n].prf(key) for n in names]
        print(f"{label:<12}" + "".join(f"{f1:>9.1%} ({p:>4.0%}/{r:>4.0%})" for p, r, f1 in prf)
              + f"{(prf[-1][2] - prf[0][2]) * 100:>+8.1f}")

    print("\nTitles and companies that GLiNER supplied")
    for n in names:
        got = [x for u in ids for x in supplied(gold[u], data[n][u])]
        secs = [s for u in ids if (s := ((data[n][u].get("metadata") or {}).get("gliner") or {}).get("seconds")) is not None]
        print(f"  {n:<8}" + ", ".join(f"{f}: {sum(ok for k, ok in got if k == f)} right of {sum(k == f for k, _ in got)}"
                                      for f in ("title", "company"))
              + (f"; GLiNER {sum(secs) / len(secs):.1f} s per resume" if secs else ""))

    better, worse = [], []
    for u in ids:
        old, new = outcomes(gold[u], data[names[0]][u]), outcomes(gold[u], data[names[-1]][u])
        for (i, f), (ok, v) in new.items():
            was, before = old[i, f]
            if ok != was:
                (better if ok else worse).append((u, f, gold[u]["experience"][i], before, v))
    for label, rows in (("BETTER", better), ("WORSE", worse)):
        print(f"\n{label}: {len(rows)} value(s), from '{names[0]}' to '{names[-1]}'")
        seen, first, rest = set(), [], []
        for r in rows:                                     # different resumes first
            (rest if r[0] in seen else first).append(r)
            seen.add(r[0])
        for u, f, g, before, after in (first + rest)[:a.examples]:
            print(f"  {u[:8]}  {f}\n      reference: {value(g, f)}\n      before:    {before}\n      after:     {after}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
