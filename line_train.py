"""
Train / evaluate the line model (line_model.py)
===============================================

  build   extract each resume that has a Gemini reference (LLM_Eval/llm_json), label
          every line automatically from that reference (weak labels), embed the lines
          with MiniLM, and save one .npz per resume under models/line_data/<extractor>/
  train   train the BiLSTM on those files -> models/line_tagger.pt
  eval    scores of the saved model on the held-out resumes (never seen in training),
          next to what the rules alone give for the section of each line
  show    print the label of every line of one resume (a PDF, or a built .npz)

Typical run (PowerShell, from the project folder):

  venv\\Scripts\\python.exe line_train.py build --extractor both
  venv\\Scripts\\python.exe line_train.py train
  venv\\Scripts\\python.exe line_train.py eval
  venv\\Scripts\\python.exe line_train.py show automation_json_script\\assets\\Resumes\\Resumes\\<id>-resume.pdf

The weak labels: a line is "experience / title" when it contains the title Gemini
wrote for a job, "education / institution" when it contains a school name, and so on;
the first line of each job / degree / project is an entry start; unmatched lines
between two lines of one section take that section; a short heading-looking line just
before a section is its heading. ``build`` prints how many lines got a label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import cvparsing as cv
import line_model as lm

ROOT = Path(__file__).resolve().parent
GOLD_DIR = ROOT / "LLM_Eval" / "llm_json"
PDF_DIR = ROOT / "automation_json_script" / "assets"
DATA_DIR = ROOT / "models" / "line_data"


# ---------------------------------------------------------------------------
# Weak labels from the Gemini JSON
# ---------------------------------------------------------------------------
def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9+#%@]+", " ", cv.fold(str(s or "")))).strip()


def _strs(x: Any) -> List[str]:
    if not x:
        return []
    if isinstance(x, str):
        return [x]
    return [s for s in x if isinstance(s, str)]


def _gold_items(gold: Dict[str, Any]) -> List[Tuple[str, Optional[str], Optional[int], str, bool]]:
    """(section, role, entry index, value, long_text) for every value of the reference."""
    items = []

    def add(section, role, k, value, long=False):
        for v in _strs(value):
            if _norm(v):
                items.append((section, role, k, v, long))

    b = gold.get("basic_info") or {}
    add("header", "name", None, b.get("name"))
    c = b.get("contacts") or {}
    for key in ("email", "phone", "websites"):
        add("header", None, None, c.get(key))
    for key in ("linkedin", "github"):
        add("header", None, None, c.get(key))
    add("header", None, None, (b.get("location") or {}).get("raw"))
    for part in re.split(r"\n+", gold.get("summary") or ""):
        add("summary", None, None, part, True)
    for k, e in enumerate(gold.get("experience") or []):
        add("experience", "title", k, e.get("title"))
        add("experience", "company", k, e.get("company"))
        add("experience", "date", k, e.get("date_range"))
        add("experience", None, k, e.get("location"))
        for x in _strs(e.get("bullets")):
            add("experience", "bullet", k, x, True)
    for k, e in enumerate(gold.get("education") or []):
        add("education", "institution", k, e.get("institution"))
        add("education", "degree", k, e.get("degree"))
        add("education", "degree", k, e.get("field_of_study"))
        add("education", "date", k, e.get("date_range"))
        add("education", None, k, e.get("gpa"))
        for x in _strs(e.get("details")):
            add("education", "bullet", k, x, True)
    for k, e in enumerate(gold.get("projects") or []):
        add("projects", "title", k, e.get("name"))
        add("projects", "date", k, e.get("date_range"))
        for x in _strs(e.get("bullets")):
            add("projects", "bullet", k, x, True)
    for x in (gold.get("skills") or {}).get("flat") or []:
        add("skills", "skill", None, x)
    for e in gold.get("certifications") or []:
        add("certifications", None, None, e.get("name") if isinstance(e, dict) else e)
    for e in gold.get("languages") or []:
        add("languages", None, None, e.get("language") if isinstance(e, dict) else e)
    for x in _strs(gold.get("awards")):
        add("awards", None, None, x, True)
    for x in _strs(gold.get("interests")):
        add("interests", None, None, x)
    return items


def _match(line_n: str, val_n: str, long: bool) -> float:
    """How strongly the line contains the value (0 = not at all), by matched length."""
    if not line_n or not val_n:
        return 0.0
    if len(val_n) < 3 and line_n != val_n:
        return 0.0
    if f" {val_n} " in f" {line_n} ":
        return float(len(val_n))
    if long and len(line_n) >= 20 and line_n in val_n:       # a wrapped piece of a bullet
        return float(len(line_n))
    vt, lt = val_n.split(), set(line_n.split())
    if long and len(lt) >= 5:                                # "Objective : <piece of the summary>"
        vs = set(vt)
        hit = [t for t in line_n.split() if t in vs]
        if len(hit) / len(line_n.split()) >= 0.8:
            return float(sum(len(t) for t in hit))
    if len(vt) >= 3:
        hit = sum(1 for t in vt if t in lt)
        if hit / len(vt) >= 0.8:
            return float(sum(len(t) for t in vt if t in lt))
    return 0.0


_KIND_TO_SECTION = {"contact": "header", "doc_title": "header"}


def auto_label(recs: List[Dict[str, Any]], gold: Dict[str, Any]
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """-> section ids (n,), entry starts (n,), roles (n, len(ROLES)), stats."""
    n = len(recs)
    texts = [lm.line_text(r) for r in recs]
    norms = [_norm(t) for t in texts]
    items = _gold_items(gold)
    sec: List[Optional[str]] = [None] * n
    entry: List[Optional[int]] = [None] * n
    roles = np.zeros((n, len(lm.ROLES)), dtype=np.float32)
    name_zone = max(15, n // 4)

    for i in range(n):
        votes: Dict[Tuple[str, Optional[int]], float] = {}
        role_hits: Dict[Tuple[str, Optional[int]], set] = {}
        skill_hits = 0
        only_dates = True
        bare_years: List[Tuple[str, Optional[int]]] = []
        line_dates = cv.find_dates(texts[i])
        for section, role, k, value, long in items:
            if role == "name" and i > name_zone:
                continue
            if role == "date":
                # compare parsed dates ("Oct'23 - Present" = "October 2023 - Present"); a bare
                # year only counts on a short line that really has that date
                vd = cv.find_dates(value)
                if not (line_dates and vd):
                    continue
                if not any(d.start_iso == vd[0].start_iso and d.end_iso == vd[0].end_iso
                           for d in line_dates):
                    continue
                if not (vd[0].is_range or len(vd[0].raw) > 4) and not cv.is_date_only(texts[i]):
                    bare_years.append((section, k))          # kept only if the entry matches too
                    continue
                s = 6.0
            else:
                s = _match(norms[i], _norm(value), long)
            if not s:
                continue
            if role != "date":
                only_dates = False
            if section == "skills":
                skill_hits += 1
                s = s * 0.5                                   # skills appear inside bullets too
            key = (section, k)
            votes[key] = votes.get(key, 0.0) + s
            if role:
                role_hits.setdefault(key, set()).add(role)
        for key in bare_years:
            if key in votes:
                role_hits.setdefault(key, set()).add("date")
        if not votes or (only_dates and len(texts[i].split()) > 8):
            continue
        # a line that only names skills, and names several or nothing else, is a skills line
        best = max(votes, key=votes.get)
        if best[0] == "skills" and skill_hits < 2 and len(norms[i].split()) > 4:
            continue
        sec[i], entry[i] = best
        for r in role_hits.get(best, ()):
            roles[i, lm.ROLES.index(r)] = 1.0
        if best[0] == "skills" and roles[i].sum() == 0:
            roles[i, lm.ROLES.index("skill")] = 1.0

    matched = sum(s is not None for s in sec)

    # headings: a heading-shaped line just before content of a section
    for i in range(n):
        if sec[i] is not None:
            continue
        kind = cv.classify_heading(texts[i])
        nxt = next((j for j in range(i + 1, min(n, i + 4)) if sec[j] is not None), None)
        prv = next((j for j in range(i - 1, -1, -1) if sec[j] is not None), None)
        target = sec[nxt] if nxt is not None else None
        # an unknown heading-looking line counts only where the section changes
        headish = kind is not None or (
            len(texts[i].split()) <= 4 and not cv.find_dates(texts[i])
            and (recs[i]["bold"] or recs[i]["heading"] or cv.is_caps(texts[i]))
            and target is not None and (prv is None or sec[prv] != target))
        if not headish:
            continue
        if kind is not None:
            kind = _KIND_TO_SECTION.get(kind, kind)
            if kind not in lm.SECTIONS:
                kind = "other"
            if target and kind != target and kind != "other":
                target = kind
            target = target or kind
        if target:
            sec[i] = target
            roles[i, lm.ROLES.index("heading")] = 1.0

    # unmatched lines between two lines of one section (and entry) belong to it
    i = 0
    while i < n:
        if sec[i] is not None:
            i += 1
            continue
        j = i
        while j < n and sec[j] is None:
            j += 1
        before = i - 1 if i > 0 else None
        if before is None:
            for t in range(i, j):
                sec[t] = "header"
        elif j < n and sec[before] == sec[j]:
            for t in range(i, j):
                sec[t] = sec[j]
                entry[t] = entry[before] if entry[before] == entry[j] else None
        i = j
    sec = [s or "other" for s in sec]

    starts = np.zeros(n, dtype=np.float32)
    seen = set()
    for i in range(n):
        if sec[i] in lm.ENTRY_SECTIONS and entry[i] is not None \
                and not roles[i, lm.ROLES.index("heading")]:
            key = (sec[i], entry[i])
            if key not in seen:
                seen.add(key)
                starts[i] = 1.0
    sec_ids = np.array([lm.SECTIONS.index(s) for s in sec], dtype=np.int64)
    found = {s: len({k for (x, k) in seen if x == s}) for s in lm.ENTRY_SECTIONS}
    want = {s: len(gold.get(s) or []) for s in lm.ENTRY_SECTIONS}
    stats = {"lines": n, "matched": matched, "other": sec.count("other"),
             "entries_found": found, "entries_gold": want}
    return sec_ids, starts, roles, stats


# ---------------------------------------------------------------------------
# Rules baseline: the section the rule-based parser gives each line
# ---------------------------------------------------------------------------
def rules_sections(doc: "cv.Document") -> List[str]:
    """Section per line according to cvparsing (doc.lines already normalised)."""
    pre, sections = cv.split_sections(doc)
    sections = cv.route_labelled_lines(sections)
    cv.infer_other_roles(sections)
    where: Dict[int, str] = {id(l): "header" for l in pre}
    for s in sections:
        kind = _KIND_TO_SECTION.get(s.kind, s.kind)
        kind = kind if kind in lm.SECTIONS else "other"
        for l in s.lines:
            where[id(l)] = kind
    out: List[Optional[str]] = [where.get(id(l)) for l in doc.lines]
    for i in range(len(out) - 2, -1, -1):          # a heading line: section of what follows
        if out[i] is None:
            out[i] = out[i + 1]
    return [s or "other" for s in out]


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def _user_id_of(path: Path) -> str:
    """Same id rule as LLM_Eval/llm_generate.py: '<id>-resume.pdf' -> '<id>'."""
    return re.sub(r"[-_ ]?resume$", "", path.stem, flags=re.I) or path.stem


def _pdf_index() -> Dict[str, Path]:
    return {_user_id_of(p): p for p in PDF_DIR.rglob("*.pdf")}


def _extract(path: Path, extractor: str) -> "cv.Document":
    if extractor == "docling":
        import docling_extractor as dx
        d = dx.extract(str(path), dx.pdf_links(str(path)))
    else:
        d = cv.extract_document(str(path))
    d.meta["source"] = path.name
    return d


def records_of(doc: "cv.Document") -> Dict[str, Any]:
    """The exact ``_lines`` the parser hands to the refiner at run time."""
    res = cv.ResumeParser().parse_document(doc, refine=False)
    return res["_lines"]


def cmd_build(a) -> int:
    pdfs = _pdf_index()
    golds = sorted(GOLD_DIR.glob("*.json"))
    golds = [g for g in golds if not g.name.startswith("_")]
    if a.limit:
        golds = golds[:a.limit]
    extractors = ["native", "docling"] if a.extractor == "both" else [a.extractor]
    print(f"{len(golds)} reference files, extractors: {', '.join(extractors)}")
    print("Loading MiniLM (first time downloads ~90 MB)...")
    enc = lm.MiniLMEncoder()
    tot = {"lines": 0, "matched": 0, "other": 0, "ef": 0, "eg": 0}
    for ex in extractors:
        out_dir = DATA_DIR / ex
        out_dir.mkdir(parents=True, exist_ok=True)
        for n, g in enumerate(golds, 1):
            uid = g.stem
            dst = out_dir / f"{uid}.npz"
            if dst.exists() and not a.force:
                continue
            pdf = pdfs.get(uid)
            if pdf is None:
                print(f"[{ex} {n}/{len(golds)}] {uid}: PDF not found, skipped")
                continue
            t0 = time.time()
            try:
                doc = _extract(pdf, ex)
                recs = records_of(doc)
                rules = rules_sections(doc)
            except Exception as exc:  # noqa: BLE001
                print(f"[{ex} {n}/{len(golds)}] {uid}: extraction failed ({exc})")
                continue
            gold = json.loads(g.read_text(encoding="utf-8"))
            sec, starts, roles, st = auto_label(recs["lines"], gold)
            emb = enc.encode([lm.line_text(r) for r in recs["lines"]])
            feats = lm.line_features(recs)
            rules_ids = np.array([lm.SECTIONS.index(s) for s in rules], dtype=np.int64) \
                if len(rules) == len(recs["lines"]) else np.full(len(sec), -1, dtype=np.int64)
            np.savez_compressed(dst, emb=emb, feats=feats, section=sec, start=starts, roles=roles,
                                rules=rules_ids,
                                records=np.array(json.dumps(recs, ensure_ascii=False)))
            tot["lines"] += st["lines"]
            tot["matched"] += st["matched"]
            tot["other"] += st["other"]
            tot["ef"] += sum(st["entries_found"].values())
            tot["eg"] += sum(st["entries_gold"].values())
            print(f"[{ex} {n}/{len(golds)}] {uid}: {st['lines']} lines, "
                  f"{st['matched']} matched, {st['other']} other, entries "
                  f"{st['entries_found']} / gold {st['entries_gold']}  ({time.time() - t0:.1f}s)")
    if tot["lines"]:
        print(f"\nLabelled: {tot['matched']}/{tot['lines']} lines matched the reference "
              f"({100 * tot['matched'] / tot['lines']:.0f}%), {tot['other']} left as 'other'; "
              f"entries located {tot['ef']}/{tot['eg']}")
    return 0


# ---------------------------------------------------------------------------
# train / eval
# ---------------------------------------------------------------------------
def _is_val(uid: str, frac: float) -> bool:
    return int(hashlib.md5(uid.encode()).hexdigest(), 16) % 1000 < frac * 1000


def _load(exts: List[str]) -> List[Dict[str, Any]]:
    docs = []
    for ex in exts:
        for f in sorted((DATA_DIR / ex).glob("*.npz")):
            z = np.load(f, allow_pickle=False)
            if len(z["section"]) == 0:
                continue
            docs.append({"uid": f.stem, "ex": ex, **{k: z[k] for k in
                         ("emb", "feats", "section", "start", "roles", "rules")}})
    return docs


def _batch(torch, docs: List[Dict[str, Any]], dev):
    L = max(len(d["section"]) for d in docs)
    B, E, F, R = len(docs), docs[0]["emb"].shape[1], docs[0]["feats"].shape[1], len(lm.ROLES)
    emb, feats = np.zeros((B, L, E), np.float32), np.zeros((B, L, F), np.float32)
    sec = np.full((B, L), -100, np.int64)
    st, ro, mask = np.zeros((B, L), np.float32), np.zeros((B, L, R), np.float32), np.zeros((B, L), np.float32)
    for b, d in enumerate(docs):
        n = len(d["section"])
        emb[b, :n], feats[b, :n], sec[b, :n] = d["emb"], d["feats"], d["section"]
        st[b, :n], ro[b, :n], mask[b, :n] = d["start"], d["roles"], 1.0
    t = lambda x: torch.from_numpy(x).to(dev)     # noqa: E731
    return t(emb), t(feats), t(sec), t(st), t(ro), t(mask), torch.tensor([len(d["section"]) for d in docs])


def _f1(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _evaluate(torch, net, docs, dev) -> Dict[str, Any]:
    net.eval()
    S = len(lm.SECTIONS)
    conf = np.zeros((S, S))
    rconf = np.zeros((S, S))
    st_c = [0.0, 0.0, 0.0]
    ro_c = np.zeros((len(lm.ROLES), 3))
    with torch.no_grad():
        for i in range(0, len(docs), 8):
            chunk = docs[i:i + 8]
            emb, feats, sec, st, ro, mask, lens = _batch(torch, chunk, dev)
            ps, pst, pro = net(emb, feats, lens)
            ps, pst, pro = ps.argmax(-1).cpu().numpy(), (torch.sigmoid(pst) >= 0.5).cpu().numpy(), \
                (torch.sigmoid(pro) >= 0.5).cpu().numpy()
            for b, d in enumerate(chunk):
                n = len(d["section"])
                for j in range(n):
                    conf[d["section"][j], ps[b, j]] += 1
                    if d["rules"][j] >= 0:
                        rconf[d["section"][j], d["rules"][j]] += 1
                g, p = d["start"][:n] > 0.5, pst[b, :n]
                st_c[0] += (g & p).sum(); st_c[1] += (~g & p).sum(); st_c[2] += (g & ~p).sum()
                g, p = d["roles"][:n] > 0.5, pro[b, :n]
                ro_c[:, 0] += (g & p).sum(0); ro_c[:, 1] += (~g & p).sum(0); ro_c[:, 2] += (g & ~p).sum(0)

    def sec_scores(c):
        acc = np.trace(c) / max(c.sum(), 1)
        per = {}
        for k, name in enumerate(lm.SECTIONS):
            if c[k].sum() == 0:
                continue
            per[name] = round(_f1(c[k, k], c[:, k].sum() - c[k, k], c[k].sum() - c[k, k])[2], 3)
        return round(float(acc), 3), per, round(float(np.mean(list(per.values()))) if per else 0.0, 3)

    acc, per, macro = sec_scores(conf)
    racc, rper, rmacro = sec_scores(rconf)
    sp, sr, sf = _f1(*st_c)
    roles = {r: round(_f1(*ro_c[k])[2], 3) for k, r in enumerate(lm.ROLES) if ro_c[k, 0] + ro_c[k, 2]}
    net.train()
    return {"section_acc": acc, "section_macro_f1": macro, "section_f1": per,
            "rules_section_acc": racc, "rules_section_macro_f1": rmacro, "rules_section_f1": rper,
            "start_p": round(sp, 3), "start_r": round(sr, 3), "start_f1": round(sf, 3),
            "role_f1": roles, "lines": int(conf.sum())}


def _exts(a) -> List[str]:
    return ["native", "docling"] if a.extractor == "both" else [a.extractor]


def cmd_train(a) -> int:
    import torch
    from torch import nn

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    docs = _load(_exts(a))
    if not docs:
        print("No training data: run  line_train.py build  first.")
        return 1
    train = [d for d in docs if not _is_val(d["uid"], a.val)]
    val = [d for d in docs if _is_val(d["uid"], a.val)]
    print(f"{len(train)} training / {len(val)} held-out resumes "
          f"({sum(len(d['section']) for d in train)} / {sum(len(d['section']) for d in val)} lines)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb_dim = docs[0]["emb"].shape[1]
    cfg = {"hidden": a.hidden, "layers": 2, "dropout": 0.3}
    net = lm.build_net(emb_dim, len(lm.FEATURES), **cfg).to(dev)

    # class balance: rare sections / roles / starts weigh more
    sec_counts = np.bincount(np.concatenate([d["section"] for d in train]), minlength=len(lm.SECTIONS))
    sec_w = torch.tensor(np.clip((sec_counts.sum() / np.maximum(sec_counts, 1)) ** 0.5, 1, 10)
                         / 3, dtype=torch.float32, device=dev)
    all_roles = np.concatenate([d["roles"] for d in train])
    pos = all_roles.sum(0)
    role_w = torch.tensor(np.clip((len(all_roles) - pos) / np.maximum(pos, 1), 1, 20) ** 0.5,
                          dtype=torch.float32, device=dev)
    all_st = np.concatenate([d["start"] for d in train])
    st_w = torch.tensor(min(20.0, (len(all_st) - all_st.sum()) / max(all_st.sum(), 1)) ** 0.5,
                        device=dev)

    ce = nn.CrossEntropyLoss(weight=sec_w, ignore_index=-100)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    best, best_state, best_m, bad = -1.0, None, {}, 0
    for epoch in range(1, a.epochs + 1):
        order = np.random.permutation(len(train))
        tot = 0.0
        for i in range(0, len(order), a.batch):
            chunk = [train[k] for k in order[i:i + a.batch]]
            emb, feats, sec, st, ro, mask, lens = _batch(torch, chunk, dev)
            ps, pst, pro = net(emb, feats, lens)
            l_sec = ce(ps.reshape(-1, ps.shape[-1]), sec.reshape(-1))
            l_st = (nn.functional.binary_cross_entropy_with_logits(pst, st, pos_weight=st_w,
                                                                   reduction="none") * mask).sum() / mask.sum()
            l_ro = (nn.functional.binary_cross_entropy_with_logits(pro, ro, pos_weight=role_w,
                                                                   reduction="none")
                    * mask[..., None]).sum() / (mask.sum() * len(lm.ROLES))
            loss = l_sec + l_st + l_ro
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(chunk)
        m = _evaluate(torch, net, val or train, dev)
        score = m["section_macro_f1"] + m["start_f1"] + float(np.mean(list(m["role_f1"].values()) or [0]))
        flag = ""
        if score > best:
            best, bad, flag = score, 0, "  *"
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_m = m
        else:
            bad += 1
        print(f"epoch {epoch:3d}  loss {tot / len(train):.3f}  section acc {m['section_acc']:.3f} "
              f"macro-F1 {m['section_macro_f1']:.3f}  start F1 {m['start_f1']:.3f}{flag}")
        if bad >= a.patience:
            print(f"no improvement for {a.patience} epochs: stop")
            break
    out = Path(a.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": lm.ENCODER, "emb_dim": emb_dim, "features": lm.FEATURES,
                "sections": lm.SECTIONS, "roles": lm.ROLES, "net": cfg, "state": best_state,
                "metrics": best_m, "val_ids": sorted({d["uid"] for d in val}),
                "extractors": _exts(a)}, out)
    print(f"\nSaved {out}")
    _print_metrics(best_m)
    return 0


def _print_metrics(m: Dict[str, Any]) -> None:
    print(f"\nHeld-out lines: {m['lines']}")
    print(f"Section of each line   model: acc {m['section_acc']:.3f}  macro-F1 {m['section_macro_f1']:.3f}"
          f"   |  rules: acc {m['rules_section_acc']:.3f}  macro-F1 {m['rules_section_macro_f1']:.3f}")
    print(f"  {'section':15s} {'model':>6s} {'rules':>6s}")
    for k, v in m["section_f1"].items():
        print(f"  {k:15s} {v:6.3f} {m['rules_section_f1'].get(k, 0):6.3f}")
    print(f"Entry start            P {m['start_p']:.3f}  R {m['start_r']:.3f}  F1 {m['start_f1']:.3f}")
    print("Roles F1               " + "  ".join(f"{k} {v:.2f}" for k, v in m["role_f1"].items()))


def cmd_eval(a) -> int:
    import torch
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    net = lm.build_net(ck["emb_dim"], len(lm.FEATURES), **ck["net"])
    net.load_state_dict(ck["state"])
    val_ids = set(ck["val_ids"])
    docs = [d for d in _load(_exts(a)) if d["uid"] in val_ids]
    if not docs:
        print("No held-out data found (build with the same --extractor as training).")
        return 1
    _print_metrics(_evaluate(torch, net, docs, "cpu"))
    return 0


def cmd_show(a) -> int:
    model = lm.LineModel(a.model)
    p = Path(a.file)
    if p.suffix == ".npz":
        recs = json.loads(str(np.load(p)["records"]))
    else:
        recs = records_of(_extract(p, a.extractor if a.extractor != "both" else "native"))
    preds = model.predict(recs)
    for r, pr in zip(recs["lines"], preds):
        roles = ",".join(k for k, v in pr["roles"].items() if v >= 0.5)
        start = ">" if pr["start_p"] >= 0.5 else " "
        print(f"{start} {pr['section']:14s} {pr['section_p']:.2f} {roles:22s} | {lm.line_text(r)[:90]}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "train", "eval", "show"):
        s = sub.add_parser(name)
        s.add_argument("--extractor", choices=("native", "docling", "both"),
                       default="native" if name == "show" else "both")
        s.add_argument("--model", default=str(lm.DEFAULT_PATH))
        if name == "build":
            s.add_argument("--limit", type=int, default=0, help="first N reference files (0 = all)")
            s.add_argument("--force", action="store_true", help="rebuild files that exist")
        if name == "train":
            s.add_argument("--epochs", type=int, default=60)
            s.add_argument("--batch", type=int, default=8)
            s.add_argument("--lr", type=float, default=1e-3)
            s.add_argument("--hidden", type=int, default=128)
            s.add_argument("--val", type=float, default=0.15, help="held-out fraction")
            s.add_argument("--patience", type=int, default=12)
            s.add_argument("--seed", type=int, default=13)
        if name == "show":
            s.add_argument("file", help="a resume (PDF / DOCX ...) or a built .npz")
    a = ap.parse_args(argv)
    return {"build": cmd_build, "train": cmd_train, "eval": cmd_eval, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
