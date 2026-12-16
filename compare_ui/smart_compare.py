"""Smart compare: our parser JSON vs the LLM reference JSON, field by field, fuzzy
("Mr. Vibhav Jodh" = "Vibhav Jodh", jobs paired by best match, not by position).
Prints the problems per resume and a field table old run -> new run.

    venv\\Scripts\\python.exe compare_ui\\smart_compare.py                 # first 5
    venv\\Scripts\\python.exe compare_ui\\smart_compare.py 250 --quiet     # table only
    ... 250 --old automation_json_script\\old_runs\\<run> --new automation_json_script\\runs\\testing
"""
import argparse, glob, json, os, re, sys
from difflib import SequenceMatcher

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
_ap = argparse.ArgumentParser()
_ap.add_argument("limit", nargs="?", type=int, default=5)
_ap.add_argument("--old", default="automation_json_script/old_runs/20261216_114552_docling_ner")
_ap.add_argument("--new", default="automation_json_script/runs/testing")
_ap.add_argument("--llm", default="LLM_Eval/llm_json")
_ap.add_argument("--quiet", action="store_true", help="only the field table")
_A = _ap.parse_args()
LIMIT, OLD, NEW = _A.limit, _A.old, _A.new
HONOR = r'\b(?:mr|mrs|ms|miss|dr|er)\.?\s+'


def norm(s):
    s = re.sub(HONOR, '', str(s or '').lower())
    return re.sub(r'[^a-z0-9]+', ' ', s).strip()


def sim(a, b):
    a, b = norm(a), norm(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 0.9
    return SequenceMatcher(None, a, b).ratio()


def ok(a, b, t=0.8):
    return sim(a, b) >= t


def digits(s):
    return re.sub(r'\D', '', s or '')[-10:]


def pair(llm, ours, key):
    """best one-to-one pairing of LLM entries to ours (greedy on similarity)"""
    cand = sorted(((sum(sim(l.get(k), o.get(k)) for k in key), i, j)
                   for i, l in enumerate(llm) for j, o in enumerate(ours)), reverse=True)
    used_i, used_j, out = set(), set(), {}
    for s, i, j in cand:
        if i not in used_i and j not in used_j and s > 0.5:
            out[i] = j; used_i.add(i); used_j.add(j)
    return out


def score(L, O):
    """returns {field: (hits, total)} and a list of problems"""
    res, probs = {}, []

    def add(f, hit, why=None):
        h, t = res.get(f, (0, 0)); res[f] = (h + bool(hit), t + 1)
        if not hit and why:
            probs.append(f'{f:14} {why}')

    lb, ob = L.get('basic_info') or {}, O.get('basic_info') or {}
    add('name', ok(lb.get('name'), ob.get('name'), .85), f"ours={ob.get('name')!r}  llm={lb.get('name')!r}")
    lc, oc = lb.get('contacts') or {}, ob.get('contacts') or {}
    le = {e.lower() for e in lc.get('email') or []}; oe = {e.lower() for e in oc.get('email') or []}
    for e in le:
        add('email', e in oe, f'missing {e}  (ours={sorted(oe)})')
    lp = {digits(p) for p in lc.get('phone') or []}; op = {digits(p) for p in oc.get('phone') or []}
    for p in lp:
        add('phone', p in op, f'missing {p}  (ours={sorted(op)})')

    LE, OE = L.get('experience') or [], O.get('experience') or []
    m = pair(LE, OE, ('company', 'title', 'start_date'))
    for i, l in enumerate(LE):
        o = OE[m[i]] if i in m else {}
        tag = f"[{l.get('title')} @ {l.get('company')}]"
        if not o:
            add('exp_found', False, f'{tag} not found')
            for f in ('exp_title', 'exp_company', 'exp_start', 'exp_end'):
                add(f, False)
            continue
        add('exp_found', True)
        add('exp_title', ok(l.get('title'), o.get('title')), f"{tag} title ours={o.get('title')!r}")
        add('exp_company', ok(l.get('company'), o.get('company')), f"{tag} company ours={o.get('company')!r}")
        add('exp_start', (l.get('start_date') or '')[:7] == (o.get('start_date') or '')[:7],
            f"{tag} start ours={o.get('start_date')} llm={l.get('start_date')}")
        add('exp_end', (l.get('end_date') or '')[:7] == (o.get('end_date') or '')[:7]
            and bool(l.get('is_current')) == bool(o.get('is_current')),
            f"{tag} end ours={o.get('end_date')}/{o.get('is_current')} llm={l.get('end_date')}/{l.get('is_current')}")
    extra = len(OE) - len(m)
    if extra > 0:
        probs.append(f"{'exp_extra':14} {extra} job(s) only in ours: " +
                     '; '.join(f"[{o.get('title')} @ {o.get('company')}]" for j, o in enumerate(OE)
                               if j not in m.values())[:300])

    LP, OP = L.get('projects') or [], O.get('projects') or []
    m = pair(LP, OP, ('name',))
    for i, l in enumerate(LP):
        add('project', i in m and ok(l.get('name'), OP[m[i]].get('name'), .7),
            f"{l.get('name')!r} ours={OP[m[i]].get('name')!r}" if i in m else f"{l.get('name')!r} not found")

    LD, OD = L.get('education') or [], O.get('education') or []
    m = pair(LD, OD, ('institution', 'degree'))
    for i, l in enumerate(LD):
        o = OD[m[i]] if i in m else {}
        add('edu', bool(o) and (ok(l.get('institution'), o.get('institution'), .7)
                                or ok(l.get('degree'), o.get('degree'), .7)),
            f"[{l.get('degree')} | {l.get('institution')}] " + ('not found' if not o else
                                                               f"ours=[{o.get('degree')} | {o.get('institution')}]"))

    ol = {norm(x.get('language')) for x in O.get('languages') or []}
    for x in L.get('languages') or []:
        add('languages', norm(x.get('language')) in ol, f"missing {x.get('language')}")
    return res, probs


def load(d, uid):
    p = os.path.join(d, uid + '.json')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


new_ids = sorted(os.path.basename(p)[:-5] for p in glob.glob(NEW + '/*.json') if not os.path.basename(p).startswith('_'))
ids = [u for u in new_ids if os.path.exists(f'{_A.llm}/{u}.json')][:LIMIT]
tot_old, tot_new = {}, {}
for uid in ids:
    L = json.load(open(f'{_A.llm}/{uid}.json', encoding='utf-8'))
    old, new = load(OLD, uid), load(NEW, uid)
    so, _ = score(L, old) if old else ({}, [])
    sn, probs = score(L, new)
    for tot, s in ((tot_old, so), (tot_new, sn)):
        for f, (h, t) in s.items():
            a, b = tot.get(f, (0, 0)); tot[f] = (a + h, b + t)
    hn = sum(h for h, _ in sn.values()); tn = sum(t for _, t in sn.values())
    ho = sum(h for h, _ in so.values()); to = sum(t for _, t in so.values())
    if _A.quiet:
        continue
    print(f'\n=== {uid[:8]}   old {ho}/{to} -> new {hn}/{tn}')
    for p in probs:
        print('   ', p)

print(f'\n{len(ids)} resumes\n{"field":14} {"old":>10} {"new":>10}')
for f in tot_new:
    (ho, to), (hn, tn) = tot_old.get(f, (0, 0)), tot_new[f]
    arrow = '  up' if hn / tn > (ho / to if to else 0) else ('  DOWN' if to and hn / tn < ho / to else '')
    print(f'{f:14} {ho:>3}/{to:<3}{100*ho//max(to,1):>3}% {hn:>3}/{tn:<3}{100*hn//tn:>3}%{arrow}')
H = sum(h for h, _ in tot_new.values()); T = sum(t for _, t in tot_new.values())
Ho = sum(h for h, _ in tot_old.values()); To = sum(t for _, t in tot_old.values())
print(f'{"OVERALL":14} {Ho:>3}/{To:<3}{100*Ho//max(To,1):>3}% {H:>3}/{T:<3}{100*H//max(T,1):>3}%')
