"""
Resume tables: keep the structure, find the records, hand them to the parser
============================================================================

Every extractor gives its tables to this module *before* anything is flattened:

  Docling      item.data.table_cells   (row / column offsets, spans, boxes, header flags)
  pdfplumber   page.find_tables()      (ruled tables: cell boxes; text read per cell box)
  python-docx  table rows / cells      (gridSpan / vMerge merges, paragraphs per cell)

All of them become one structure (``Table`` of ``Cell``: row, col, row_span, col_span,
text with its line breaks, bbox, header flag). Then:

  classify   title row ("EDUCATION" across the table), then the table kind:
             kv          labels in a column ("Company | ABC") or in the cells ("Role: X")
             grid        a header row, matched with table_headers.json synonyms
             layout      a page laid out with a table (sidebar | main column)
             headerless  no header: column types from the cells (dates, %, degree, school,
                         company / title words), checked over all rows
             plain       anything else: read as before (one line per row, cells by TAB)
  records    one record per row (grid) or label cycle (kv). A merged cell's value goes to
             every row it covers; a row with only a description continues the record
             above; a repeated "Company" label starts the next record.
  merge_continued   a table split over two pages is joined back.
  compare_sources   the same table read by Docling and pdfplumber: differing cells are
                    flagged in ``disagreements``.

The parser gets one ``Line`` per record (cells joined by TAB, readable as text) that
carries the record in ``Line.table``; parse_experience / parse_education /
parse_projects / parse_certifications turn records into entries with the same JSON
fields as always (``*_entry`` below). The original cells, spans, boxes and records of
every table are kept in ``metadata.tables`` for debugging.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger("cvparsing.tables")

HERE = Path(__file__).resolve().parent
DATA_KINDS = ("grid", "headerless", "kv")
_KEY_FIELDS = {"education": ("degree", "institution"), "experience": ("company", "title"),
               "projects": ("name",), "certifications": ("name",), "contact": ()}
_ORDER = {"education": ("degree", "field", "institution", "location", "year", "score"),
          "experience": ("title", "company", "location", "employment_type", "dates", "start", "end",
                         "description"),
          "projects": ("name", "client", "role", "dates", "team_size", "technologies", "description"),
          "certifications": ("name", "issuer", "date"),
          "contact": ("name", "email", "phone", "address", "dob", "other")}
_SECTION_PREF = ("education", "experience", "projects", "certifications", "contact")


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------
@dataclass
class Cell:
    row: int
    col: int
    text: str                                   # line breaks inside the cell are kept
    row_span: int = 1
    col_span: int = 1
    bbox: Optional[Tuple[float, float, float, float]] = None
    header: bool = False                        # the extractor says it is a column header


@dataclass
class Table:
    cells: List[Cell]
    n_rows: int
    n_cols: int
    page: int = 1                               # 1-based
    bbox: Optional[Tuple[float, float, float, float]] = None   # x0, top, x1, bottom
    source: str = ""
    page_height: Optional[float] = None         # known for pdfplumber tables (top-left origin)
    text_before: Optional[int] = None           # text items between this and the previous table
    tid: str = ""
    kind: str = ""
    section: Optional[str] = None
    title: Optional[str] = None
    title_rows: List[int] = field(default_factory=list)
    header_rows: List[int] = field(default_factory=list)
    columns: Dict[int, str] = field(default_factory=dict)      # column -> field
    kv_pairs: List[Tuple[int, int]] = field(default_factory=list)
    records: List[Dict[str, Any]] = field(default_factory=list)
    parts: List[Tuple[int, Optional[Tuple[float, float, float, float]]]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    disagreements: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        seen: Dict[Tuple[int, int], Cell] = {}
        for c in self.cells:                    # one cell per start position
            seen.setdefault((c.row, c.col), c)
        self.cells = sorted(seen.values(), key=lambda c: (c.row, c.col))
        if not self.parts:
            self.parts = [(self.page, self.bbox)]

    def matrix(self) -> List[List[Optional[Cell]]]:
        """Grid position -> the cell covering it (a merged cell fills all its positions)."""
        m: List[List[Optional[Cell]]] = [[None] * self.n_cols for _ in range(self.n_rows)]
        for c in self.cells:
            for r in range(c.row, min(c.row + c.row_span, self.n_rows)):
                for k in range(c.col, min(c.col + c.col_span, self.n_cols)):
                    m[r][k] = c
        return m

    def row_cells(self, r: int, m: Optional[List[List[Optional[Cell]]]] = None) -> List[Cell]:
        """The distinct cells of row ``r`` in column order (a merged cell once)."""
        m = m or self.matrix()
        out: List[Cell] = []
        for c in m[r]:
            if c is not None and all(c is not o for o in out):
                out.append(c)
        return out

    def debug(self) -> Dict[str, Any]:
        return {"id": self.tid, "source": self.source, "page": self.page,
                "pages": [p for p, _ in self.parts], "n_rows": self.n_rows, "n_cols": self.n_cols,
                "kind": self.kind, "section": self.section, "title": self.title,
                "header_rows": self.header_rows, "columns": {str(k): v for k, v in self.columns.items()},
                "bbox": [round(x, 1) for x in self.bbox] if self.bbox else None,
                "cells": [{"row": c.row, "col": c.col, "row_span": c.row_span, "col_span": c.col_span,
                           "text": c.text, "header": c.header,
                           "bbox": [round(x, 1) for x in c.bbox] if c.bbox else None}
                          for c in self.cells],
                "records": [{"fields": r["fields"], "extra": r["extra"], "rows": r["rows"]}
                            for r in self.records],
                "notes": self.notes, "disagreements": self.disagreements}


def _one(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


# ---------------------------------------------------------------------------
# Header / label synonyms (table_headers.json)
# ---------------------------------------------------------------------------
def _key(s: str) -> str:
    import cvparsing as cv
    s = re.sub(r"\([^)]*\)", " ", cv.fold(s or ""))           # "Percentage (%)" -> "percentage"
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


_FILLER = {"of", "the", "and", "or", "name", "your", "no", "s", "in", "with", "obtained", "held",
           "details", "total", "sr", "sl", "number", "nos", "for", "at", "a", "an", "any", "if",
           "x", "xii", "10th", "12th", "attended", "completed", "current", "previous", "last"}


class Headers:
    def __init__(self, path: Optional[Path] = None) -> None:
        data = json.loads((path or HERE / "table_headers.json").read_text(encoding="utf-8"))
        self.by_name: Dict[str, List[Tuple[str, str]]] = {}
        self.starts: Dict[str, List[str]] = {}
        for sec, v in data["sections"].items():
            self.starts[sec] = list(v.get("starts_record", []))
            for fld, names in v["fields"].items():
                for n in names:
                    self.by_name.setdefault(_key(n), []).append((sec, fld))
        self.names = sorted(self.by_name, key=len, reverse=True)
        self.vocab = {w for n in self.by_name for w in n.split()} | _FILLER

    def match(self, text: str) -> List[Tuple[str, str]]:
        """[(section, field)] a header / label text stands for ([] = not a known name).
        A word broken over two lines in a narrow cell ("QUALIFICATIO\nN") is joined."""
        found = self._match(text)
        if not found and "\n" in (text or ""):
            found = self._match(re.sub(r"(?<=\w)\n(?=\w)", "", text))
        return found

    def _match(self, text: str) -> List[Tuple[str, str]]:
        k = _key(text)
        if not k or len(k.split()) > 7:
            return []
        if k in self.by_name:
            return self.by_name[k]
        if not all(w in self.vocab for w in k.split()):
            return []                 # "Wipro Technologies" is a value, not a header
        for n in self.names:          # "Name of the Board / University" contains "university"
            if len(n) >= 4 and len(k.split()) <= len(n.split()) + 3 \
                    and re.search(rf"(?:^| ){re.escape(n)}(?: |$)", k):
                return self.by_name[n]
        return []


_headers: Optional[Headers] = None


def headers() -> Headers:
    global _headers
    if _headers is None:
        _headers = Headers()
    return _headers


def _vote(matches: Iterable[List[Tuple[str, str]]]) -> Optional[str]:
    votes: Counter = Counter()
    for m in matches:
        for sec in {s for s, _ in m}:
            votes[sec] += 1
    if not votes:
        return None
    best = max(votes.values())
    return next(s for s in _SECTION_PREF if votes.get(s) == best)


def _field_in(m: List[Tuple[str, str]], section: Optional[str]) -> Optional[str]:
    return next((f for s, f in m if s == section), None)


# ---------------------------------------------------------------------------
# Content types (headerless tables)
# ---------------------------------------------------------------------------
_SCORE_RX = re.compile(r"(?i)\d\s*%|%$|\b[cs]?gpa\b|\bcpi\b|^\d{1,2}\.\d{1,2}(?:\s*/\s*10)?$|"
                       r"^\d(?:\.\d+)?\s*/\s*[45](?:\.0)?$|\b(?:first|second|third|1st|2nd)\s+"
                       r"(?:class|division)\b|\bdistinction\b|^\d{2}(?:\.\d+)?$")
_SCHOOL_LEVEL_RX = re.compile(r"(?i)^(?:10th|12th|x|xii|ssc|hsc|sslc|puc|matriculation|"
                              r"intermediate|class\s+(?:x|xii|10|12)|std\.?\s*(?:x|xii|10|12)|"
                              r"graduation|post[\s-]?graduation|under[\s-]?graduation)\b")
_YEARISH_RX = re.compile(r"^(?:19|20)\d{2}(?:\s*[-–/]\s*(?:(?:19|20)?\d{2}|present|current))?$", re.I)


def cell_type(text: str) -> Optional[str]:
    import cvparsing as cv
    s = _one(text)
    if not s:
        return None
    if cv.EMAIL_RX.search(s):
        return "email"
    words = len(s.split())
    if words > 14 or ("\n" in text.strip() and words > 8):
        return "description"
    if _SCORE_RX.search(s):
        return "score"
    if _YEARISH_RX.match(s) or cv.is_date_only(s):
        return "dates"
    if words <= 4 and len(re.sub(r"\D", "", s)) >= 10 and cv._find_phones(s):
        return "phone"
    if (cv.find_degree(s) and words <= 10) or _SCHOOL_LEVEL_RX.match(s):
        return "degree"
    if cv.has_institution(s) or cv._BOARD_RX.search(s):
        return "institution"
    if cv._org_score(s) >= 3:
        return "company"
    if cv._title_score(s) >= 3:
        return "title"
    if words <= 4 and cv.parse_location(s, allow_single=True):
        return "location"
    return None


_TYPE_FIELD = {"education": {"degree": "degree", "institution": "institution", "dates": "year",
                             "score": "score", "location": "location"},
               "experience": {"company": "company", "title": "title", "dates": "dates",
                              "location": "location", "description": "description"}}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
_INLINE_KV_RX = re.compile(r"^\s*(?P<label>[A-Za-z][A-Za-z .'/&()-]{0,40}?)\s*[:：]\s*(?P<val>\S.*)$", re.S)


def _is_label(text: str, H: Headers) -> bool:
    s = _one(text)
    return bool(s) and len(s.split()) <= 6 and (bool(H.match(s)) or s.endswith(":"))


def _kv_layout(t: Table, start: int, m) -> Optional[List[Tuple[int, int]]]:
    """Column pairs (label, value) when the table is key-value, else None."""
    H = headers()
    if t.n_cols == 2:
        pairs = [(0, 1)]
    elif t.n_cols == 3:
        mids = [_one(m[r][1].text) if m[r][1] else "" for r in range(start, t.n_rows)]
        pairs = [(0, 2)] if sum(1 for x in mids if x in (":", "-", ":-", "")) >= 0.8 * len(mids) else [(0, 1)]
    elif t.n_cols in (4, 6):
        pairs = [(k, k + 1) for k in range(0, t.n_cols, 2)]
    else:
        return None
    labels = total = 0
    for r in range(start, t.n_rows):
        for a, b in pairs:
            c = m[r][a]
            if c is None or c.row != r or c.col != a or not _one(c.text):
                continue
            if m[r][b] is c:                       # one cell over label + value: not a pair
                continue
            total += 1
            labels += _is_label(c.text, H)
    return pairs if labels >= 2 and labels >= 0.6 * total else None


def _inline_kv(t: Table, start: int, m) -> bool:
    H = headers()
    cells = [c for r in range(start, t.n_rows) for c in t.row_cells(r, m) if _one(c.text)]
    hits = 0
    for c in cells:
        mm = _INLINE_KV_RX.match(c.text.strip())
        if mm and H.match(mm.group("label")):
            hits += 1
    return hits >= 2 and hits >= 0.5 * len(cells)


def classify(t: Table) -> Table:
    """Set kind, section, title, header rows, columns and records of ``t``."""
    import cvparsing as cv
    H = headers()
    m = t.matrix()
    start = 0
    t.title_rows, t.header_rows, t.columns, t.kv_pairs, t.records = [], [], {}, [], []
    hint = None
    # title row: one cell across the table ("EDUCATION", "Work Experience")
    while start < t.n_rows - 1:
        rc = [c for c in t.row_cells(start, m) if _one(c.text)]
        if len(rc) == 1 and t.n_cols >= 2 and len(_one(rc[0].text).split()) <= 5:
            kind = cv.classify_heading(_one(rc[0].text))
            spans = rc[0].col_span >= t.n_cols
            if kind or (spans and (H.match(rc[0].text) or cv.is_caps(_one(rc[0].text)))):
                t.title = _one(rc[0].text)
                t.title_rows.append(start)
                hint = {"work": "experience", "employment": "experience"}.get(kind or "", kind)
                start += 1
                continue
        break

    # header row(s) matched with the synonyms
    for hr in range(start, min(start + 2, t.n_rows - 1)):
        rc = [c for c in t.row_cells(hr, m) if _one(c.text)]
        matches = [H.match(c.text) for c in rc]
        nm = sum(1 for x in matches if x)
        flagged = rc and all(c.header for c in rc)
        if len(rc) >= 2 and nm >= 2 and (nm >= len(rc) - 1 or (flagged and nm >= len(rc) // 2)):
            section = _vote(matches) if hint not in _KEY_FIELDS else hint
            if section is None:
                continue
            t.header_rows = [hr]
            for c, mt in zip(rc, matches):
                f = _field_in(mt, section)
                for k in range(c.col, c.col + c.col_span):
                    t.columns[k] = f
            # a second header row under a spanning one ("Duration" over "From | To")
            if hr + 1 < t.n_rows - 1:
                sub = [c for c in t.row_cells(hr + 1, m) if _one(c.text) and c.row == hr + 1]
                sm = [H.match(c.text) for c in sub]
                if sub and all(sm):
                    t.header_rows.append(hr + 1)
                    for c, mt in zip(sub, sm):
                        f = _field_in(mt, section) or next((f for _, f in mt), None)
                        if f in ("start", "end") and section != "experience":
                            f = "year" if section == "education" else "dates"
                        t.columns[c.col] = f or t.columns.get(c.col)
            t.kind, t.section = "grid", section
            _grid_records(t, max(t.header_rows) + 1, m)
            return t

    pairs = _kv_layout(t, start, m)
    if pairs or _inline_kv(t, start, m):
        t.kind, t.kv_pairs = "kv", pairs or []
        _kv_records(t, start, m, hint)
        return t

    # a table used for page layout: few columns, very long cells
    longest = max((len(c.text) for c in t.cells), default=0)
    most_lines = max((c.text.count("\n") + 1 for c in t.cells), default=0)
    if t.n_cols <= 3 and (longest > 180 or most_lines >= 8):
        t.kind = "layout"
        return t

    # headerless: column types from the content of every data row
    types: Dict[int, str] = {}
    for col in range(t.n_cols):
        seen = [cell_type(m[r][col].text) for r in range(start, t.n_rows)
                if m[r][col] is not None and m[r][col].col == col and _one(m[r][col].text)]
        seen_known = [x for x in seen if x]
        if seen and seen_known:
            top, n = Counter(seen_known).most_common(1)[0]
            if n >= 0.5 * len(seen):
                types[col] = top
    edu = sum(1 for v in types.values() if v in ("degree", "institution", "score"))
    exp = sum(1 for v in types.values() if v in ("company", "title"))
    has_dates = "dates" in types.values()
    section = None
    if hint in _TYPE_FIELD:
        section = hint
    elif edu >= 2 or (edu >= 1 and has_dates and exp == 0):
        section = "education"
    elif exp >= 1 and (has_dates or exp >= 2):
        section = "experience"
    if section and len(types) >= 2 and t.n_rows - start >= 1:
        t.kind, t.section = "headerless", section
        t.columns = {k: _TYPE_FIELD[section].get(v) for k, v in types.items()}
        t.notes.append("headers inferred from cell content: "
                       + ", ".join(f"col {k}={v}" for k, v in sorted(types.items())))
        _grid_records(t, start, m)
        if t.records:
            return t
    t.kind, t.section, t.columns, t.records = "plain", None, {}, []
    return t


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
def _grid_records(t: Table, first: int, m) -> None:
    keys = _KEY_FIELDS.get(t.section or "", ())
    for r in range(first, t.n_rows):
        fields: Dict[str, str] = {}
        own: Dict[str, str] = {}
        extra: List[str] = []
        own_key = False
        for c in t.row_cells(r, m):
            text = c.text.strip()
            if not text:
                continue
            f = t.columns.get(c.col)
            if f is None and re.fullmatch(r"\d{1,2}\.?|[ivx]{1,4}\.?", text, re.I):
                continue                                     # a "Sr. No." column
            spanned = c.row < r
            if f:
                if f in fields and text not in fields[f]:
                    # two columns of one field in a row ("Institute | University") read as one
                    # value; a merged cell from above comes first
                    fields[f] = fields[f] + ", " + text
                else:
                    fields.setdefault(f, text)
                if not spanned:
                    own[f] = fields[f]
                    own_key = own_key or f in keys
            elif not spanned:
                extra.append(text)
        if not own and not extra:
            continue                                         # only merged cells from above
        prev = t.records[-1] if t.records else None
        if prev is not None and keys and not own_key:
            # a row without its own degree / company: more of the record above
            for f, v in own.items():
                prev["fields"][f] = prev["fields"][f] + "\n" + v if prev["fields"].get(f) else v
            prev["extra"].extend(extra)
            prev["rows"].append(r)
            continue
        t.records.append({"fields": fields, "extra": extra, "rows": [r], "labels": {}})


def _kv_records(t: Table, start: int, m, hint: Optional[str]) -> None:
    H = headers()
    items: List[Tuple[int, str, str]] = []                 # (row, label, value)
    if t.kv_pairs:
        for r in range(start, t.n_rows):
            for a, b in t.kv_pairs:
                la, va = m[r][a], m[r][b]
                if la is None or la.row != r or la.col != a:
                    if va is not None and va.row == r and items and _one(va.text):
                        items[-1] = (items[-1][0], items[-1][1], items[-1][2] + "\n" + va.text.strip())
                    continue
                label = _one(la.text).rstrip(":").strip()
                value = va.text.strip() if va is not None and va is not la else ""
                if label or value:
                    items.append((r, label, value))
    else:
        for r in range(start, t.n_rows):
            for c in t.row_cells(r, m):
                mm = _INLINE_KV_RX.match(c.text.strip())
                if mm and H.match(mm.group("label")):
                    items.append((r, _one(mm.group("label")), mm.group("val").strip()))
                elif _one(c.text):
                    items.append((r, "", c.text.strip()))
    section = hint if hint in _KEY_FIELDS else _vote(H.match(l) for _, l, _v in items if l)
    t.section = section
    starts = H.starts.get(section or "", [])
    cur: Optional[Dict[str, Any]] = None
    for r, label, value in items:
        f = _field_in(H.match(label), section) if label else None
        new = cur is None or (f is not None and (f in cur["fields"] or (
            f in starts and any(s in cur["fields"] for s in starts))))
        if new and (f is not None or cur is None):
            if cur and (cur["fields"] or cur["extra"]):
                t.records.append(cur)
            cur = {"fields": {}, "extra": [], "rows": [], "labels": {}}
        if r not in cur["rows"]:
            cur["rows"].append(r)
        if f and value:
            cur["fields"][f] = value
            cur["labels"][f] = label
        elif value or label:
            cur["extra"].append(f"{label}: {value}" if label and value else value or label)
    if cur and (cur["fields"] or cur["extra"]):
        t.records.append(cur)
    if section is None:
        t.notes.append("key-value table of unknown section: kept as 'Label: value' lines")


# ---------------------------------------------------------------------------
# Tables over several pages
# ---------------------------------------------------------------------------
def _header_texts(t: Table) -> List[str]:
    m = t.matrix()
    return [_key(c.text) for r in t.header_rows for c in t.row_cells(r, m)]


def _adjacent(prev: Table, t: Table) -> bool:
    """Nothing stands between the two tables: the first ends low on its page and the
    second starts high on the next one (or no text came between them)."""
    if t.text_before:
        return False
    box, h = prev.parts[-1][1], prev.page_height
    if box is not None and t.bbox is not None and h and t.page_height:
        return box[3] >= 0.70 * h and t.bbox[1] <= 0.30 * t.page_height
    return t.text_before == 0


def merge_continued(tables: List[Table]) -> List[Table]:
    """Join a table with the one starting the next page when it continues it: same column
    count, and no header row of its own (or the same header repeated)."""
    out: List[Table] = []
    for t in tables:
        classify(t)
        prev = out[-1] if out else None
        if (prev is not None and t.page == prev.parts[-1][0] + 1 and t.n_cols == prev.n_cols
                and prev.kind in DATA_KINDS and not t.title and _adjacent(prev, t)
                and (t.kind not in ("grid",) or _header_texts(t) == _header_texts(prev))):
            skip = set(t.header_rows) if t.kind == "grid" else set()
            off = prev.n_rows
            keep = [c for c in t.cells if c.row not in skip]
            shift = min((c.row for c in keep), default=0)
            for c in keep:
                prev.cells.append(Cell(c.row - shift + off, c.col, c.text, c.row_span, c.col_span,
                                       c.bbox, c.header))
            prev.n_rows += max((c.row - shift + c.row_span for c in keep), default=0)
            prev.parts.append((t.page, t.bbox))
            prev.notes.append(f"continued on page {t.page}")
            kind, section, columns = prev.kind, prev.section, dict(prev.columns)
            classify(prev)
            if prev.kind != kind and kind == "grid":      # keep the first page's header reading
                prev.kind, prev.section, prev.columns, prev.records = kind, section, columns, []
                _grid_records(prev, max(prev.header_rows or [-1]) + 1, prev.matrix())
            continue
        out.append(t)
    for i, t in enumerate(out):
        t.tid = t.tid or f"{t.source}-t{i + 1}"
    return out


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------
def from_rows(rows: List[List[str]], page: int = 1, source: str = "rows") -> Table:
    cells = [Cell(r, k, txt or "") for r, row in enumerate(rows) for k, txt in enumerate(row)]
    return Table(cells, len(rows), max((len(r) for r in rows), default=0), page=page, source=source)


def from_docling(item: Any, page: int) -> Table:
    data = item.data
    cells = []
    for c in data.table_cells:
        b = getattr(c, "bbox", None)
        bb = (float(b.l), float(b.t), float(b.r), float(b.b)) if b is not None else None
        cells.append(Cell(int(c.start_row_offset_idx), int(c.start_col_offset_idx),
                          (c.text or "").strip(),
                          max(1, int(c.end_row_offset_idx) - int(c.start_row_offset_idx)),
                          max(1, int(c.end_col_offset_idx) - int(c.start_col_offset_idx)),
                          bb, bool(getattr(c, "column_header", False))))
    bbox = None
    prov = getattr(item, "prov", None) or []
    if prov and getattr(prov[0], "bbox", None) is not None:
        b = prov[0].bbox
        bbox = (float(b.l), float(b.t), float(b.r), float(b.b))
    return Table(cells, int(data.num_rows), int(data.num_cols), page=page, bbox=bbox, source="docling")


def from_docx(tbl: Any, cell_text: Callable[[Any], str]) -> Table:
    """python-docx table: a merged cell is the same <w:tc> at several grid positions."""
    owners: Dict[Any, Cell] = {}
    keep: List[Any] = []                        # keeps the lxml proxies (and their ids) alive
    for r, row in enumerate(tbl.rows):
        for k, cell in enumerate(row.cells):
            tc = cell._tc
            keep.append(tc)
            cl = owners.get(tc)
            if cl is None:
                owners[tc] = Cell(r, k, cell_text(cell))
            else:
                cl.row_span = max(cl.row_span, r - cl.row + 1)
                cl.col_span = max(cl.col_span, k - cl.col + 1)
    n_cols = max((len(row.cells) for row in tbl.rows), default=0)
    return Table(list(owners.values()), len(tbl.rows), n_cols, source="python-docx")


def from_pdfplumber(page: Any, page_index: int) -> List[Table]:
    """Ruled tables of a pdfplumber page (cell borders drawn). Borderless tables are left
    to the layout code / Docling."""
    out: List[Table] = []
    try:
        found = page.find_tables()
    except Exception as exc:  # noqa: BLE001
        logger.debug("pdfplumber table finder failed: %s", exc)
        return out
    px0, ptop, px1, pbottom = page.bbox
    for tb in found:
        boxes = []
        for row in tb.rows:
            for bb in row.cells:
                if bb and bb not in boxes:
                    boxes.append(bb)
        if len(tb.rows) < 2 or len(boxes) < 3:
            continue
        xs = _cluster(sorted(b[0] for b in boxes))
        ys = _cluster(sorted(b[1] for b in boxes))
        cells = []
        for b in boxes:
            r, k = _nearest(ys, b[1]), _nearest(xs, b[0])
            rs = max(1, sum(1 for y in ys if b[1] - 1 <= y < b[3] - 1))
            cs = max(1, sum(1 for x in xs if b[0] - 1 <= x < b[2] - 1))
            box = (max(b[0], px0), max(b[1], ptop), min(b[2], px1), min(b[3], pbottom))
            try:
                text = page.within_bbox(box).extract_text(x_tolerance=1.5) or ""
            except Exception:  # noqa: BLE001
                text = ""
            cells.append(Cell(r, k, text.strip(), rs, cs, tuple(float(v) for v in b)))
        t = Table(cells, len(ys), len(xs), page=page_index + 1,
                  bbox=tuple(float(v) for v in tb.bbox), source="pdfplumber",
                  page_height=float(page.height))
        if sum(1 for c in t.cells if _one(c.text)) >= 3 and t.n_cols >= 2:
            out.append(t)
    return out


def _cluster(vals: List[float], tol: float = 2.0) -> List[float]:
    out: List[float] = []
    for v in vals:
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def _nearest(vals: List[float], v: float) -> int:
    return min(range(len(vals)), key=lambda i: abs(vals[i] - v))


# ---------------------------------------------------------------------------
# Docling vs pdfplumber
# ---------------------------------------------------------------------------
def compare_sources(primary: List[Table], other: List[Table]) -> None:
    """Flag the cells where two extractors read the same table differently."""
    for t in primary:
        same = [o for o in other if o.page == t.page and o.n_cols == t.n_cols]
        if not same:
            continue
        o = min(same, key=lambda o: abs(o.n_rows - t.n_rows))
        if o.n_rows != t.n_rows:
            t.disagreements.append({"issue": f"row count differs ({t.source} {t.n_rows}, "
                                             f"{o.source} {o.n_rows})"})
            continue
        mt, mo = t.matrix(), o.matrix()
        for r in range(t.n_rows):
            for k in range(t.n_cols):
                a = _key(mt[r][k].text) if mt[r][k] else ""
                b = _key(mo[r][k].text) if mo[r][k] else ""
                if a != b and len(t.disagreements) < 30:
                    t.disagreements.append({"row": r, "col": k, t.source: _one(mt[r][k].text if mt[r][k] else ""),
                                            o.source: _one(mo[r][k].text if mo[r][k] else "")})


# ---------------------------------------------------------------------------
# To the parser
# ---------------------------------------------------------------------------
def layout_text(t: Table) -> List[str]:
    """A page-layout table read column by column (as before)."""
    m = t.matrix()
    out: List[str] = []
    for k in range(t.n_cols):
        for r in range(t.n_rows):
            c = m[r][k]
            if c is not None and c.col == k and c.row == r and c.text.strip():
                out.extend(x for x in c.text.split("\n") if x.strip())
        out.append("")
    return out


def to_lines(t: Table) -> List[Any]:
    """Lines for the parser: a heading for a title row, then one Line per record carrying
    the record (``Line.table``); contact / unknown key-value tables as 'Label: value'."""
    import cvparsing as cv
    out: List[Any] = []
    if t.title:
        out += cv.lines_from_text("# " + t.title)
    if t.section in (None, "contact"):
        texts = []
        for rec in t.records:
            for f, v in rec["fields"].items():
                texts.append(f"{rec['labels'].get(f, f.replace('_', ' ').title())}: {_one(v)}")
            texts += [_one(x) for x in rec["extra"]]
        return out + cv.lines_from_text("\n".join(texts))
    for i, rec in enumerate(t.records):
        f = rec["fields"]
        vals = [_one(f[k]) for k in _ORDER[t.section] if f.get(k)] + [_one(x) for x in rec["extra"]]
        line = cv.Line("\t".join(v for v in vals if v) or "-")
        line.table = {"section": t.section, "fields": dict(f), "extra": list(rec["extra"]),
                      "labels": dict(rec.get("labels", {})),
                      "table": t.tid, "record": i, "source": t.source}
        out.append(line)
    return out


# ---------------------------------------------------------------------------
# Records -> the parser's entry fields (same keys as the rule-based parsers)
# ---------------------------------------------------------------------------
_BULLET_RX = re.compile(r"^[\s•●▪‣⁃◦○■□➢➤►▶✓✔\-*·]+")


def _bullets(text: Optional[str]) -> List[str]:
    out: List[str] = []
    for raw in re.split(r"\n|(?<=\S)\s*[•●▪➢➤►]\s*", text or ""):
        s = _BULLET_RX.sub("", raw).strip()
        if not s:
            continue
        if out and s[:1].islower() and not out[-1].endswith((".", ";", ":")):
            out[-1] += " " + s                                   # a wrapped line
        else:
            out.append(s)
    return out


def _raw(rec: Dict[str, Any]) -> str:
    return " | ".join(f"{k}: {_one(v)}" for k, v in rec["fields"].items() if k != "description")[:400]


def _best_date(text: str):
    import cvparsing as cv
    ds = cv.find_dates(_one(text))
    return max(ds, key=lambda d: (d.is_range, len(d.raw))) if ds else None


def experience_entry(rec: Dict[str, Any]) -> Dict[str, Any]:
    import cvparsing as cv
    f = rec["fields"]
    d = _best_date(f.get("dates") or "")
    if (d is None or not d.is_range) and (f.get("start") or f.get("end")):
        d = _best_date(f"{_one(f.get('start'))} to {_one(f.get('end')) or 'present'}") or d
    title, company = _one(f.get("title")) or None, _one(f.get("company")) or None
    return {"title": cv.smart_case(title), "company": cv.smart_case(company),
            "location": _one(f.get("location")) or None,
            **cv._date_out(d, point_is_start=True),
            "duration_months": d.months() if d and d.is_range else None,
            "employment_type": _one(f.get("employment_type")) or None,
            "technologies": [], "description": "; ".join(_one(x) for x in rec["extra"]) or None,
            "bullets": _bullets(f.get("description")), "_raw": _raw(rec)}


def education_entry(rec: Dict[str, Any]) -> Dict[str, Any]:
    import cvparsing as cv
    f = rec["fields"]
    deg = _one(f.get("degree")) or None
    field_ = _one(f.get("field")) or None
    level = None
    if deg:
        d = cv.find_degree(deg)
        if d:
            level = d[2]
            if not field_:
                deg_text = deg
                deg, field_ = cv._degree_and_field(deg, d)
                m = re.match(r"^\s*\(([^)]{2,60})\)", deg_text[d[1]:])     # "B.E. (Mechanical)"
                if field_ is None and m and not re.search(r"\d", m.group(1)):
                    field_ = m.group(1).strip()
    d = _best_date(f.get("year") or "")
    inst = _one(f.get("institution")) or None
    return {"institution": cv.smart_case(inst) if inst else None, "degree": deg,
            "degree_level": level, "field_of_study": field_,
            "location": _one(f.get("location")) or None, **cv._date_out(d),
            "gpa": _one(f.get("score")) or None, "details": [_one(x) for x in rec["extra"]],
            "_raw": _raw(rec)}


def project_entry(rec: Dict[str, Any]) -> Dict[str, Any]:
    import cvparsing as cv
    f = rec["fields"]
    tech = cv.split_top_level(_one(f.get("technologies"))) if f.get("technologies") else []
    sub = " | ".join(x for x in (_one(f.get("role")), _one(f.get("client"))) if x) or None
    bullets = _bullets(f.get("description")) + [_one(x) for x in rec["extra"]]
    if f.get("team_size"):
        bullets.append(f"Team size: {_one(f['team_size'])}")
    return {"name": _one(f.get("name")) or None, "subtitle": sub,
            **cv._date_out(_best_date(f.get("dates") or "")),
            "technologies": [x.strip() for x in tech if x.strip()], "url": None, "bullets": bullets}


def certification_entry(rec: Dict[str, Any]) -> Dict[str, Any]:
    f = rec["fields"]
    return {"name": _one(f.get("name")) or "; ".join(_one(x) for x in rec["extra"]) or None,
            "issuer": _one(f.get("issuer")) or None, "date": _one(f.get("date")) or None}


ENTRY_BUILDERS = {"experience": experience_entry, "education": education_entry,
                  "projects": project_entry, "certifications": certification_entry}
