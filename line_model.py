"""
Line model: MiniLM sentence embeddings + layout features -> BiLSTM -> classifiers
================================================================================

The rules (cvparsing.py) and NER (ner_refiner.py) read words. This model reads
the resume one *line* at a time, the way a person skims it, and labels every line:

    section   which part of the resume the line belongs to (one of SECTIONS)
    start     "a new entry (job / degree / project) starts on this line"
    roles     what the line contains, several at once (ROLES: title, company, date ...)

How a line becomes a prediction
-------------------------------
1. MiniLM (sentence-transformers/all-MiniLM-L6-v2, a 6-layer BERT, frozen) turns the
   text of each line into a 384-number vector that captures its *meaning*:
   "Software Developer" and "SDE-II" land close together, which no regex can do.
2. ``line_features`` adds ~45 layout / regex numbers per line: font size, bold, gap
   above, indent, bullet, "has a date", "has a degree", "looks like a heading",
   title / organisation word scores ... (the rules of cvparsing.py become features).
3. A 2-layer bidirectional LSTM reads the sequence of lines top to bottom and bottom
   to top, so each line is judged with its neighbours: "a short line after the
   EXPERIENCE heading, followed by a date line" is a job title.
4. Three small linear classifiers on top of the BiLSTM give section / start / roles.

How it is used
--------------
``LineRefiner`` runs after NER (rules stay in charge). It only fills what is still
empty: name, summary, skills, missing title / company of a job, and whole
experience / education lists when the rules found none. Every value is text cut
from the resume, so nothing is invented.

Training: line_train.py (weak labels from the Gemini reference JSON).
Install: torch + transformers (already in the venv).

Environment
-----------
CV_LINE_MODEL       off | on                      (default: off)
CV_LINE_MODEL_PATH  checkpoint                    (default: models/line_tagger.pt)
CV_LINE_MIN_SCORE   minimum probability to use a prediction (default: 0.60)
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("cvparsing.line")

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_PATH = Path(__file__).resolve().parent / "models" / "line_tagger.pt"

SECTIONS = ["other", "header", "summary", "experience", "education", "skills", "projects",
            "certifications", "languages", "awards", "interests"]
ROLES = ["heading", "name", "title", "company", "date", "degree", "institution", "bullet",
         "skill"]
ENTRY_SECTIONS = ("experience", "education", "projects")

_HEAD_KINDS = ["experience", "education", "skills", "projects", "summary", "certifications",
               "languages", "contact"]

FEATURES = (["styled", "size_ratio", "bold", "italic", "heading_style", "all_caps",
             "bullet_glyph", "bullet_gfx", "bullet_num", "blank_before", "pitch_ratio", "x0",
             "right_column", "position", "page", "n_words", "n_cells", "has_date", "date_range",
             "date_current", "email", "phone", "url", "degree", "institution", "title_words",
             "org_words", "ends_colon", "digit_ratio", "name_shape", "gpa", "location",
             "first_line", "last_line", "short_line"]
            + [f"head_{k}" for k in _HEAD_KINDS] + ["head_other"])


# ---------------------------------------------------------------------------
# Features (no torch)
# ---------------------------------------------------------------------------
def line_text(rec: Dict[str, Any]) -> str:
    """The text of a line record with its cells joined by spaces."""
    return re.sub(r"\s+", " ", rec["text"].replace(" | ", " ")).strip()


def line_features(doc: Dict[str, Any]) -> np.ndarray:
    """(n_lines, len(FEATURES)) float32, every value in [0, 1]. ``doc`` = result["_lines"]."""
    import cvparsing as cv

    lines = doc["lines"]
    n = len(lines)
    out = np.zeros((n, len(FEATURES)), dtype=np.float32)
    if not n:
        return out
    body = doc.get("body_size") or 0.0
    styled = float(bool(doc.get("styled")))
    xmax = max([l["x1"] for l in lines] + [1.0])
    pitches = sorted(l["pitch"] for l in lines if l["pitch"] > 0)
    med_pitch = pitches[len(pitches) // 2] if pitches else 0.0
    first_page = min(l["page"] for l in lines)
    for i, l in enumerate(lines):
        t = line_text(l)
        words = t.split()
        dates = cv.find_dates(t)
        kind = cv.classify_heading(t)
        size = l["size"] / body if body and l["size"] else 1.0
        f = [
            styled,
            min(size, 2.0) / 2.0,
            float(l["bold"]), float(l["italic"]), float(l["heading"]),
            float(cv.is_caps(t)) if any(c.isalpha() for c in t) else 0.0,
            float(l["marker"] == "glyph"), float(l["marker"] == "gfx"), float(l["marker"] == "num"),
            float(l["blank"]),
            min(l["pitch"] / med_pitch, 3.0) / 3.0 if med_pitch and l["pitch"] > 0 else 0.0,
            min(l["x0"] / xmax, 1.0) if xmax else 0.0,
            float(l["col"] > 0),
            i / max(n - 1, 1),
            min(l["page"] - first_page, 4) / 4.0,
            min(len(words), 30) / 30.0,
            min(l["ncells"], 4) / 4.0,
            float(bool(dates)),
            float(any(d.is_range for d in dates)),
            float(any(d.current for d in dates)),
            float(bool(cv.EMAIL_RX.search(t))),
            float(bool(cv._find_phones(t))),
            float(bool(cv.find_urls(t))),
            float(cv.find_degree(t) is not None),
            float(cv.has_institution(t)),
            min(cv._title_score(t), 6) / 6.0,
            min(cv._org_score(t), 6) / 6.0,
            float(t.endswith(":")),
            sum(c.isdigit() for c in t) / max(len(t), 1),
            float(cv._name_shape(t)),
            float(bool(cv.GPA_RX.search(t))),
            float(len(words) <= 6 and cv.parse_location(t) is not None),
            float(i == 0), float(i == n - 1),
            float(len(words) <= 4),
        ]
        f += [float(kind == k) for k in _HEAD_KINDS]
        f.append(float(kind is not None and kind not in _HEAD_KINDS))
        out[i] = f
    return out


# ---------------------------------------------------------------------------
# MiniLM encoder (frozen BERT)
# ---------------------------------------------------------------------------
class MiniLMEncoder:
    """Mean-pooled, L2-normalised MiniLM sentence embeddings (same as sentence-transformers)."""

    def __init__(self, name: str = ENCODER, device: Optional[str] = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)

    def encode(self, texts: List[str], batch: int = 64) -> np.ndarray:
        torch = self.torch
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self.tok([t or "." for t in texts[i:i + batch]], padding=True,
                               truncation=True, max_length=64, return_tensors="pt").to(self.device)
                hid = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vec = (hid * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(torch.nn.functional.normalize(vec, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------------------
# BiLSTM tagger
# ---------------------------------------------------------------------------
def build_net(emb_dim: int, feat_dim: int, hidden: int = 128, layers: int = 2,
              dropout: float = 0.3) -> Any:
    """The network: [MiniLM vector + features] -> dense -> BiLSTM -> 3 classifier heads."""
    import torch
    from torch import nn

    class LineTagger(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb_drop = nn.Dropout(0.2)
            self.proj = nn.Sequential(nn.Linear(emb_dim + feat_dim, 256), nn.ReLU(),
                                      nn.Dropout(dropout))
            self.lstm = nn.LSTM(256, hidden, num_layers=layers, bidirectional=True,
                                batch_first=True, dropout=dropout if layers > 1 else 0.0)
            self.drop = nn.Dropout(dropout)
            self.section = nn.Linear(2 * hidden, len(SECTIONS))
            self.start = nn.Linear(2 * hidden, 1)
            self.roles = nn.Linear(2 * hidden, len(ROLES))

        def forward(self, emb, feats, lengths):
            x = self.proj(torch.cat([self.emb_drop(emb), feats], dim=-1))
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                       enforce_sorted=False)
            h, _ = self.lstm(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
            h = self.drop(h)
            return self.section(h), self.start(h).squeeze(-1), self.roles(h)

    return LineTagger()


class LineModel:
    """A trained checkpoint (line_train.py) ready to label the lines of one resume."""

    def __init__(self, path: Optional[str] = None, device: Optional[str] = None) -> None:
        import torch

        self.torch = torch
        self.path = str(path or DEFAULT_PATH)
        if not Path(self.path).exists():
            raise FileNotFoundError(f"{self.path} not found: train it with "
                                    f"venv\\Scripts\\python.exe line_train.py train")
        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        if ck["features"] != FEATURES or ck["sections"] != SECTIONS or ck["roles"] != ROLES:
            raise ValueError("checkpoint was trained with other features / labels: retrain it")
        self.encoder = MiniLMEncoder(ck["encoder"], device)
        self.net = build_net(ck["emb_dim"], len(FEATURES), **ck["net"])
        self.net.load_state_dict(ck["state"])
        self.net.to(self.encoder.device).eval()
        self.name = f"{Path(self.path).name} (MiniLM + BiLSTM)"
        self.metrics = ck.get("metrics", {})

    def predict(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Per line: {section, section_p, start_p, roles: {role: p}}."""
        torch = self.torch
        lines = doc.get("lines") or []
        if not lines:
            return []
        emb = self.encoder.encode([line_text(l) for l in lines])
        feats = line_features(doc)
        dev = self.encoder.device
        with torch.no_grad():
            sec, st, ro = self.net(torch.from_numpy(emb)[None].to(dev),
                                   torch.from_numpy(feats)[None].to(dev),
                                   torch.tensor([len(lines)]))
        sec_p = torch.softmax(sec[0], -1).cpu().numpy()
        st_p = torch.sigmoid(st[0]).cpu().numpy()
        ro_p = torch.sigmoid(ro[0]).cpu().numpy()
        out = []
        for i in range(len(lines)):
            k = int(sec_p[i].argmax())
            out.append({"section": SECTIONS[k], "section_p": float(sec_p[i][k]),
                        "start_p": float(st_p[i]),
                        "roles": {r: float(ro_p[i][j]) for j, r in enumerate(ROLES)}})
        return out


# ---------------------------------------------------------------------------
# Refiner: fill what the rules (and NER) left empty
# ---------------------------------------------------------------------------
_BULLET_LEAD = re.compile(r"^[\s•●▪‣⁃◦○■□➢➤►▶✓✔\-*·]+")


def _strip_dates(s: str) -> str:
    import cvparsing as cv
    for d in cv.find_dates(s):
        s = s.replace(d.raw, " ")
    s = cv._DURATION_RX.sub(" ", s)
    return cv.strip_seps(re.sub(r"\s+", " ", s)).strip(" ,|-–—:()")


def _cells(rec: Dict[str, Any]) -> List[str]:
    return [c.strip() for c in rec["text"].split(" | ") if c.strip()]


class LineRefiner:
    kind = "line"

    def __init__(self, model: LineModel, min_score: float = 0.60) -> None:
        self.model = model
        self.min = min_score

    # -- helpers --------------------------------------------------------------
    def _role(self, p: Dict[str, Any], role: str) -> bool:
        return p["roles"][role] >= self.min

    def _field(self, recs, preds, idx: List[int], role: str, other: str) -> Optional[str]:
        """Best cell for ``role`` among lines ``idx`` (not a line that is mostly ``other``)."""
        import cvparsing as cv
        best, best_p = None, 0.0
        for i in idx:
            p = preds[i]
            if not self._role(p, role) or p["roles"][other] > p["roles"][role]:
                continue
            cells = [_strip_dates(c) for c in _cells(recs[i])]
            cells = [c for c in cells if c and len(c.split()) <= 10]
            if not cells:
                continue
            score = cv._title_score if role == "title" else cv._org_score
            cell = max(cells, key=lambda c: (score(c), -cells.index(c)))
            if p["roles"][role] > best_p:
                best, best_p = cell, p["roles"][role]
        return best

    def _groups(self, preds, section: str) -> List[List[int]]:
        """Entries of ``section``: runs of lines split where an entry starts."""
        groups: List[List[int]] = []
        prev = -2
        for i, p in enumerate(preds):
            if p["section"] != section or self._role(p, "heading"):
                continue
            if not groups or p["start_p"] >= 0.5 or i > prev + 3:
                groups.append([])
            groups[-1].append(i)
            prev = i
        return groups

    @staticmethod
    def _date(recs, idx: List[int]):
        import cvparsing as cv
        for i in idx:
            ds = [d for d in cv.find_dates(line_text(recs[i]))]
            if ds:
                return max(ds, key=lambda d: (d.is_range, len(d.raw)))
        return None

    def _bullets(self, recs, preds, idx: List[int], skip: set) -> List[str]:
        out = []
        for i in idx:
            if i in skip:
                continue
            t = _BULLET_LEAD.sub("", line_text(recs[i])).strip()
            if not t:
                continue
            if out and not recs[i]["marker"] and t[:1].islower():
                out[-1] = out[-1] + " " + t                # wrapped bullet
            else:
                out.append(t)
        return out

    # -- main -----------------------------------------------------------------
    def refine(self, result: Dict[str, Any]) -> None:
        import cvparsing as cv

        started = time.time()
        doc = result.get("_lines") or {}
        recs = doc.get("lines") or []
        preds = self.model.predict(doc) if recs else []
        filled: List[str] = []
        if preds:
            self._fill(result, recs, preds, filled, cv)
        counts: Dict[str, int] = {}
        for p in preds:
            counts[p["section"]] = counts.get(p["section"], 0) + 1
        result["_line_preds"] = preds        # for evidence.crosscheck (BiLSTM vote); removed in _refine
        result["metadata"]["line_model"] = {"model": self.model.name, "sections": counts,
                                            "fields_filled": filled,
                                            "seconds": round(time.time() - started, 2)}

    def _fill(self, result, recs, preds, filled, cv) -> None:
        basic = result["basic_info"]
        # name: the most name-like line near the top
        if not basic.get("name"):
            top = max(12, len(recs) // 6)
            cands = [(preds[i]["roles"]["name"], i) for i in range(min(top, len(recs)))
                     if self._role(preds[i], "name")]
            for _, i in sorted(cands, reverse=True):
                t = _cells(recs[i])[0] if _cells(recs[i]) else ""
                if 2 <= len(t.split()) <= 5 and not re.search(r"[\d@/]", t):
                    basic["name"] = cv.smart_case(t)
                    filled.append("basic_info.name")
                    break

        # summary
        if not result.get("summary"):
            idx = [i for i, p in enumerate(preds) if p["section"] == "summary"
                   and p["section_p"] >= self.min and not self._role(p, "heading")]
            if idx:
                text = ""
                for i in idx:
                    text = cv.join_wrapped(text, _BULLET_LEAD.sub("", line_text(recs[i])))
                if len(text.split()) >= 8:
                    result["summary"] = text
                    filled.append("summary")

        # skills
        skills = result.setdefault("skills", {})
        if not skills.get("flat"):
            items: List[str] = []
            for i, p in enumerate(preds):
                if p["section"] != "skills" or p["section_p"] < self.min or self._role(p, "heading"):
                    continue
                text = _BULLET_LEAD.sub("", line_text(recs[i]))
                text = text.split(":", 1)[1] if re.match(r"^[^:]{2,30}:", text) else text
                for part in re.split(r"[,;|•]|\s{2,}", text):
                    s = cv._clean_skill(part.strip())
                    if s and len(s.split()) <= 4 and s not in items:
                        items.append(s)
            if items:
                skills["flat"] = items
                skills.setdefault("structured", {})["Detected (line model)"] = items
                filled.append(f"skills (+{len(items)})")

        # experience: fill a missing title / company of an existing entry
        for e in result.get("experience", []):
            raw = e.get("_raw") or ""
            if not raw or (e.get("title") and e.get("company")):
                continue
            idx = [i for i, r in enumerate(recs) if line_text(r) and line_text(r) in raw]
            for key, other in (("title", "company"), ("company", "title")):
                if e.get(key):
                    continue
                v = self._field(recs, preds, idx, key, other)
                if v and v != e.get(other) and not (key == "company" and cv.parse_location(
                        v, allow_single=True)):
                    e[key] = cv.smart_case(v)
                    filled.append(f"experience.{key}")

        # whole lists the rules missed
        if not result.get("experience"):
            exp = []
            for g in self._groups(preds, "experience"):
                title = self._field(recs, preds, g, "title", "company")
                company = self._field(recs, preds, g, "company", "title")
                if not (title or company):
                    continue
                d = self._date(recs, g)
                head = {i for i in g if self._role(preds[i], "title") or self._role(preds[i], "company")
                        or (self._role(preds[i], "date") and not self._role(preds[i], "bullet"))}
                exp.append({"title": cv.smart_case(title), "company": cv.smart_case(company),
                            "location": None, **cv._date_out(d, point_is_start=True),
                            "duration_months": d.months() if d and d.is_range else None,
                            "employment_type": None, "technologies": [], "description": None,
                            "bullets": self._bullets(recs, preds, g, head), "source": "line_model"})
            if exp:
                result["experience"] = exp
                result["total_experience_years"] = cv.ResumeParser._total_years(exp)
                filled.append(f"experience (+{len(exp)})")

        if not result.get("education"):
            edu = []
            for g in self._groups(preds, "education"):
                degree = next((line_text(recs[i]) for i in g if self._role(preds[i], "degree")), None)
                inst = next((_strip_dates(line_text(recs[i])) for i in g
                             if self._role(preds[i], "institution")), None)
                if not (degree or inst):
                    continue
                if degree and inst and degree == inst:
                    found = cv.find_degree(degree)
                    degree = found[2] if found else degree
                d = self._date(recs, g)
                level = cv._degree_level(degree) if degree else None
                edu.append({"institution": cv.smart_case(inst) if inst else None,
                            "degree": _strip_dates(degree) if degree else None,
                            "degree_level": level, "field_of_study": None, "location": None,
                            **cv._date_out(d), "gpa": None, "details": [],
                            "source": "line_model"})
            if edu:
                result["education"] = edu
                filled.append(f"education (+{len(edu)})")


def line_model_from_env() -> Optional[LineRefiner]:
    """Build the line refiner the environment asks for, or None when it is switched off."""
    if os.environ.get("CV_LINE_MODEL", "off").strip().lower() not in ("1", "on", "true", "yes"):
        return None
    model = LineModel(os.environ.get("CV_LINE_MODEL_PATH") or None)
    return LineRefiner(model, float(os.environ.get("CV_LINE_MIN_SCORE", "0.60")))
