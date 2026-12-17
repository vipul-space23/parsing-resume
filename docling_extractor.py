"""
Docling extraction, the primary extraction layer of cvparsing.ResumeParser
==========================================================================

When Docling is installed it extracts every file it can read (pipeline:
Docling -> rules -> NER). The native extractors (pdfplumber, python-docx,
Tesseract) are used only if Docling fails or finds no entries. Docling
(https://github.com/docling-project/docling) runs a layout model, table-structure
recognition and OCR. It reads some files better:

* resumes laid out as ruled tables (cells, borders)
* scanned PDFs and photos, especially when Tesseract is missing
* files where the native extraction produced a result with no structure

Docling's output is turned into the same ``Line`` / ``Document`` model as the
other text formats: section headers become headings, list items become bullets
and every table row becomes one line whose cells are separated by TAB.

Configuration (environment variables, all optional)
---------------------------------------------------
CV_EXTRACTOR   auto | native | docling   (default: docling if installed, else native)
               docling  Docling first (native only if it fails or finds no entries)
               native   never use Docling
               auto     native first, Docling when a fallback rule fires
CV_DOCLING_OCR 1 | 0     let Docling OCR scanned pages (default: 1)

Install with ``pip install -r requirements-docling.txt``. The first conversion
downloads Docling's layout and table models (a few hundred MB).
"""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

logger = logging.getLogger("cvparsing.docling")

# file types the fallback is tried for; DOCX tables are already read cell by cell
# by python-docx, so Docling adds nothing there unless it is forced
FALLBACK_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
# file types Docling can read when it is forced with CV_EXTRACTOR=docling
DOCLING_EXTS = FALLBACK_EXTS | {".docx", ".pptx", ".html", ".htm", ".md"}

_converter: Any = None
_converter_error: Optional[str] = None
_available: Optional[bool] = None
_lock = threading.Lock()          # one conversion at a time: the models are shared


def available() -> bool:
    """True if the docling package is installed (the models load on first use)."""
    global _available
    if _available is None:
        import importlib.util
        _available = importlib.util.find_spec("docling") is not None
    return _available


def mode() -> str:
    """CV_EXTRACTOR, or by default: docling when installed, else native."""
    m = os.environ.get("CV_EXTRACTOR", "").strip().lower()
    if m in ("auto", "native", "docling"):
        return m
    return "docling" if available() else "native"


def pdf_links(path: str) -> List[str]:
    """Hyperlinks (LinkedIn, GitHub ...) from a PDF; Docling's text does not keep them."""
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return [h["uri"] for page in pdf.pages for h in (page.hyperlinks or [])
                    if h.get("uri")]
    except Exception as exc:  # noqa: BLE001 - links are best effort
        logger.debug("link extraction failed for %s: %s", path, exc)
        return []


def _get_converter() -> Any:
    global _converter, _converter_error
    if _converter is not None:
        return _converter
    if _converter_error is not None:
        raise RuntimeError(_converter_error)
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        opts = PdfPipelineOptions()
        opts.do_ocr = os.environ.get("CV_DOCLING_OCR", "1") not in ("0", "false", "no")
        opts.do_table_structure = True
        _converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        return _converter
    except ImportError as exc:
        _converter_error = ("Docling is not installed: pip install -r requirements-docling.txt "
                            f"({exc})")
        raise RuntimeError(_converter_error) from exc


def warm_up() -> Optional[str]:
    """Build the converter at start-up. Returns an error message, or None."""
    try:
        with _lock:
            _get_converter()
        return None
    except Exception as exc:  # noqa: BLE001
        return str(exc)


# ---------------------------------------------------------------------------
# When to fall back
# ---------------------------------------------------------------------------
def pdf_has_tables(path: str, max_pages: int = 4) -> bool:
    """A PDF whose content sits in ruled tables (cells with borders).

    pdfplumber's line-based table finder only fires on drawn grids, so the
    borderless columns of ordinary templates (handled by the native layout code)
    do not count. A table must have 2+ rows and 2+ columns and either cover a
    real part of the page or be one of several tables.
    """
    try:
        import pdfplumber
    except ImportError:
        return False
    try:
        with pdfplumber.open(path) as pdf:
            found = 0
            for page in pdf.pages[:max_pages]:
                area = float(page.width * page.height) or 1.0
                for t in page.find_tables():
                    rows = t.extract() or []
                    filled = [r for r in rows if sum(1 for c in r if c and c.strip()) >= 1]
                    ncols = max((sum(1 for c in r if c and c.strip()) for r in rows), default=0)
                    if len(filled) < 2 or ncols < 2:
                        continue
                    x0, top, x1, bottom = t.bbox
                    if (x1 - x0) * (bottom - top) / area >= 0.12:
                        return True
                    found += 1
            return found >= 3
    except Exception as exc:  # noqa: BLE001 - detection is best effort
        logger.debug("table detection failed for %s: %s", path, exc)
        return False


def fallback_reason(path: str, doc: Any) -> Optional[str]:
    """Why the native extraction of ``path`` should be compared with Docling's, or None."""
    ext = Path(path).suffix.lower()
    if ext not in FALLBACK_EXTS:
        return None
    if doc.meta.get("backend") == "tesseract-ocr":
        return "scanned"
    if sum(len(l.text) for l in doc.lines) < 300:
        return "little_text"
    if ext == ".pdf" and pdf_has_tables(path):
        return "tables"
    return None


# ---------------------------------------------------------------------------
# Docling document -> text the line model understands
# ---------------------------------------------------------------------------
_PAGE_NO = re.compile(r"(?i)(?:page\s*)?\d{1,2}(?:\s*(?:/|of|sur|de)\s*\d{1,2})?")


def _label(item: Any) -> str:
    lab = getattr(item, "label", "")
    return str(getattr(lab, "value", lab) or "").lower()


def _one_line(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _table_rows(item: Any) -> List[List[str]]:
    grid = getattr(getattr(item, "data", None), "grid", None) or []
    rows: List[List[str]] = []
    for row in grid:
        cells: List[str] = []
        for cell in row:
            t = _one_line(getattr(cell, "text", ""))
            if t and (not cells or cells[-1] != t):      # a spanned cell repeats its text
                cells.append(t)
        if cells:
            rows.append(cells)
    return rows


def _table_text(rows: List[List[str]]) -> List[str]:
    """Rows -> text lines.

    A narrow table with long cells is a page layout (sidebar | main column):
    read it column by column. Anything else is data: one line per row, cells
    separated by TAB, like DOCX tables.
    """
    ncols = max((len(r) for r in rows), default=0)
    longest = max((len(c) for r in rows for c in r), default=0)
    if ncols <= 3 and longest > 180:
        out: List[str] = []
        for ci in range(ncols):
            for r in rows:
                if ci < len(r):
                    out.append(r[ci])
            out.append("")
        return out
    return ["\t".join(r) for r in rows]


_TABLE_SLOT = "TABLESLOT{}X"


def docling_to_text(ddoc: Any, slots: Optional[List[Any]] = None) -> str:
    """Flatten a DoclingDocument into markdown-like text for cvparsing.lines_from_text.

    With ``slots`` (a list), a table that resume_tables reads as records is not flattened:
    the table goes to ``slots`` and its place in the text gets a placeholder line."""
    out: List[str] = []
    since_table = 0                                      # text items since the last table
    for item, _level in ddoc.iterate_items():
        label = _label(item)
        page = 1
        prov = getattr(item, "prov", None) or []
        if prov:
            page = getattr(prov[0], "page_no", 1) or 1
        if label == "table" and slots is not None:
            t = _structured(item, page)
            if t is not None:
                t.text_before = since_table
                out += ["", _TABLE_SLOT.format(len(slots)), ""]
                slots.append(t)
                since_table = 0
                continue
        if label == "table":
            rows = _table_rows(item)
            if rows:
                out.append("")
                out.extend(_table_text(rows))
                out.append("")
            continue
        text = _one_line(getattr(item, "text", ""))
        if not text or label in ("page_footer", "picture", "formula"):
            continue
        if label == "page_header" and page > 1:
            continue                                     # running header on later pages
        if _PAGE_NO.fullmatch(text):
            continue
        since_table += 1
        if label == "section_header":
            out.append("")
            out.append("# " + text)
        elif label == "list_item":
            text = re.sub(r"^[•●▪‣⁃\-*·]\s*", "", text)
            out.append("- " + text)
        else:                                            # title, text, paragraph, caption ...
            out.append(text)
    return "\n".join(out)


def extract(path: str, links: Optional[List[str]] = None) -> Any:
    """Read ``path`` with Docling into a cvparsing.Document (no typography)."""
    import cvparsing

    with _lock:
        res = _get_converter().convert(path)
    ddoc = res.document
    lines, tables = docling_to_lines(ddoc)
    if tables and Path(path).suffix.lower() == ".pdf":
        _check_with_pdfplumber(path, tables)
    try:
        pages = len(ddoc.pages) or None
    except Exception:  # noqa: BLE001
        pages = None
    return cvparsing.Document(lines, list(links or []), False,
                              {"backend": "docling", "pages": pages, "columns_per_page": [],
                               "tables": [t.debug() for t in tables]})


def _check_with_pdfplumber(path: str, tables: List[Any]) -> None:
    """Read the pages holding Docling's data tables with pdfplumber too; cells the two
    read differently go to the table's ``disagreements`` (metadata.tables)."""
    try:
        import pdfplumber
        import resume_tables as rt
        pages = sorted({p for t in tables for p, _ in t.parts})
        with pdfplumber.open(path) as pdf:
            other = [t for p in pages if 0 < p <= len(pdf.pages)
                     for t in rt.from_pdfplumber(pdf.pages[p - 1], p - 1)]
        if other:
            rt.compare_sources(tables, other)
    except Exception as exc:  # noqa: BLE001 - only a cross-check
        logger.debug("pdfplumber cross-check failed: %s", exc)


def _structured(item: Any, page: int) -> Any:
    """Docling table -> classified resume_tables.Table, or None (read as rows of text)."""
    import cvparsing
    if not cvparsing._tables_on() or getattr(getattr(item, "data", None), "table_cells", None) is None:
        return None
    try:
        import resume_tables as rt
        t = rt.from_docling(item, page)
        t.item = item                    # plain tables are read from Docling's own grid
        return t
    except Exception as exc:  # noqa: BLE001
        logger.debug("docling table not structured: %s", exc)
        return None


def docling_to_lines(ddoc: Any) -> Tuple[List[Any], List[Any]]:
    """DoclingDocument -> (cvparsing Lines, data tables). Tables holding resume records
    (grid / headerless / key-value, joined over pages) become one Line per record;
    every other table is read as text, as before."""
    import cvparsing
    import resume_tables as rt

    slots: List[Any] = []
    text = docling_to_text(ddoc, slots)
    merged = rt.merge_continued(slots) if slots else []
    keep = {id(t): t for t in merged}
    # a slot whose table was joined to the one before it simply disappears
    lines: List[Any] = []
    data: List[Any] = []
    for l in cvparsing.lines_from_text(text):
        m = re.fullmatch(_TABLE_SLOT.format(r"(\d+)"), l.text.strip())
        if not m:
            lines.append(l)
            continue
        t = slots[int(m.group(1))]
        if id(t) not in keep:
            continue
        if t.kind in rt.DATA_KINDS and (t.records or t.title):
            t.tid = f"docling-t{len(data) + 1}"
            data.append(t)
            recs = cvparsing._table_record_lines(t)
        else:
            recs = cvparsing.lines_from_text(
                "\n".join(_table_text(_table_rows(t.item))))  # as before
        for k, rl in enumerate(recs):
            rl.top, rl.bottom = l.top + k * 0.01, l.bottom + k * 0.01
            rl.blank_before = k == 0
        lines.extend(recs)
    return lines, data

