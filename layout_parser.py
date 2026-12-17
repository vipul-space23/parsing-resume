"""
Layout-aware parsing and regeneration (SmartResume Part I) for PDF resumes.

    PDF parser + metadata   pdfplumber words with box, font size, font name (bold)
    text block masked       page image with the PDF's own words painted white
    OCR                     Tesseract reads only what is left (text inside pictures);
                            a scanned page (no text layer) is OCRed whole
    content fusion          PDF words + OCR words in one list
    layout regions          detector = "yolo"    DocLayout-YOLO (YOLOv10)   [AGPL-3.0]
                                       "docling" Docling's layout model      [MIT]
                                       "none"    whole page, gutter split only
    hierarchical re-order   INTER-segment: page -> horizontal band (split at full-width
                            blocks) -> column (left to right) -> region (top to bottom);
                            INTRA-segment: lines top to bottom, words left to right
    indexed linearization   "[0] Carly Kayes", "[1] MARKETING DIRECTOR", ...

Use from the parser:  CV_EXTRACTOR=layout   CV_LAYOUT_MODEL=yolo|docling|none
Weights for yolo:     CV_YOLO_WEIGHTS=<path to .pt> (a resume fine-tuned model later);
                      default downloads juliozhao/DocLayout-YOLO-DocStructBench.
OCR of masked area:   CV_LAYOUT_OCR=1 (default) / 0

Check one file (prints the indexed text, saves page images with the regions drawn):
    venv\\Scripts\\python.exe layout_parser.py resume.pdf --detector yolo --draw out_dir
"""
from __future__ import annotations

import logging
import os
import re
import statistics
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DPI = 144                      # page image for the detector / mask check
OCR_DPI = 300                  # page image for Tesseract
DETECTORS = ("yolo", "docling", "none")
YOLO_REPO = "juliozhao/DocLayout-YOLO-DocStructBench"
YOLO_FILE = "doclayout_yolo_docstructbench_imgsz1024.pt"

_lock = threading.Lock()
_yolo_model: Any = None


# --------------------------------------------------------------------------- data
@dataclass
class Word:
    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    size: float = 0.0
    font: str = ""
    source: str = "pdf"        # pdf | ocr

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def bold(self) -> bool:
        return bool(re.search(r"bold|black|heavy|semibold|demi", self.font, re.I))


@dataclass
class Region:
    x0: float
    top: float
    x1: float
    bottom: float
    label: str = "text"
    score: float = 1.0
    words: List[Word] = field(default_factory=list)
    order: int = -1            # reading order after re-ordering
    col: int = 0

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    def contains(self, w: Word, pad: float = 2.0) -> bool:
        return (self.x0 - pad <= w.cx <= self.x1 + pad) and (self.top - pad <= w.cy <= self.bottom + pad)

    @property
    def area(self) -> float:
        return max(self.x1 - self.x0, 0) * max(self.bottom - self.top, 0)


@dataclass
class Page:
    number: int
    width: float
    height: float
    words: List[Word]
    regions: List[Region]
    ocr_words: int = 0


# --------------------------------------------------------------------------- 1-2 PDF words
def _pdf_words(page: Any) -> List[Word]:
    out = []
    for w in page.extract_words(extra_attrs=["size", "fontname"], keep_blank_chars=False,
                                use_text_flow=False, x_tolerance=1.5, y_tolerance=2):
        t = w["text"].strip()
        if t:
            out.append(Word(t, float(w["x0"]), float(w["top"]), float(w["x1"]), float(w["bottom"]),
                            float(w.get("size") or 0), str(w.get("fontname") or ""), "pdf"))
    return out


# --------------------------------------------------------------------------- 3-4 mask + OCR
def _tesseract() -> Any:
    import shutil
    import pytesseract
    if not shutil.which("tesseract"):
        for cand in (os.environ.get("TESSERACT_CMD", ""),
                     r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                     os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")):
            if cand and os.path.exists(cand):
                pytesseract.pytesseract.tesseract_cmd = cand
                break
    return pytesseract


def _masked_ocr(pdf_page: Any, words: List[Word]) -> List[Word]:
    """Paint the PDF's own words white and OCR what is left (text inside pictures).
    A page without a text layer is OCRed whole."""
    try:
        import numpy as np
        from PIL import ImageDraw
        pytesseract = _tesseract()
    except ImportError:
        return []
    scale = OCR_DPI / 72
    img = pdf_page.render(scale=scale).to_pil().convert("L")
    if words:
        draw = ImageDraw.Draw(img)
        for w in words:
            draw.rectangle([(w.x0 - 1) * scale, (w.top - 1) * scale,
                            (w.x1 + 1) * scale, (w.bottom + 1) * scale], fill=255)
        dark = (np.asarray(img) < 110).mean()
        if dark < 0.004:                       # nothing left that could be text
            return []
    try:
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT,
                                         config="--psm 3")
    except Exception as exc:  # noqa: BLE001 - OCR is optional
        logger.warning("layout OCR failed: %s", exc)
        return []
    out = []
    for i, t in enumerate(data["text"]):
        t = (t or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1
        if not t or conf < (60 if words else 40) or not re.search(r"[A-Za-z0-9@]", t):
            continue
        x, y, w, h = (data[k][i] / scale for k in ("left", "top", "width", "height"))
        out.append(Word(t, x, y, x + w, y + h, h * 0.85, "", "ocr"))
    return out


# --------------------------------------------------------------------------- 5 fusion
def _fuse(pdf: List[Word], ocr: List[Word]) -> List[Word]:
    """OCR words that overlap a PDF word are duplicates; the PDF text wins."""
    keep = []
    for o in ocr:
        if not any(o.x0 < p.x1 and p.x0 < o.x1 and o.top < p.bottom and p.top < o.bottom for p in pdf):
            keep.append(o)
    return pdf + keep


# --------------------------------------------------------------------------- 6 regions
def _yolo() -> Any:
    global _yolo_model
    if _yolo_model is None:
        try:
            from doclayout_yolo import YOLOv10
        except ImportError as exc:
            raise RuntimeError("YOLO layout needs: pip install doclayout-yolo  (AGPL-3.0)") from exc
        path = os.environ.get("CV_YOLO_WEIGHTS")
        if not path:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(YOLO_REPO, YOLO_FILE)
        _yolo_model = YOLOv10(path)
    return _yolo_model


def _regions_yolo(pdf_page: Any, width: float, height: float) -> List[Region]:
    import numpy as np
    img = pdf_page.render(scale=DPI / 72).to_pil().convert("RGB")
    sx = width / img.width
    sy = height / img.height
    with _lock:
        res = _yolo().predict(np.asarray(img)[:, :, ::-1], imgsz=1024, conf=0.2,
                              device="cpu", verbose=False)[0]
    names = res.names
    out = []
    for box, cls, conf in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
        x0, y0, x1, y1 = box
        out.append(Region(x0 * sx, y0 * sy, x1 * sx, y1 * sy, str(names[int(cls)]), float(conf)))
    return out


def _regions_docling(path: str) -> Dict[int, List[Region]]:
    import docling_extractor as dx
    with dx._lock:
        ddoc = dx._get_converter().convert(path).document
    out: Dict[int, List[Region]] = {}
    for item, _level in ddoc.iterate_items():
        for prov in getattr(item, "prov", None) or []:
            page_no = getattr(prov, "page_no", 1) or 1
            try:
                h = ddoc.pages[page_no].size.height
                b = prov.bbox.to_top_left_origin(page_height=h)
            except Exception:  # noqa: BLE001
                continue
            label = getattr(getattr(item, "label", None), "value", None) or str(getattr(item, "label", "text"))
            out.setdefault(page_no, []).append(Region(b.l, b.t, b.r, b.b, label))
    return out


def _gutter_regions(words: List[Word], width: float, height: float) -> List[Region]:
    """No detector: one region per column, split at a vertical white gap that runs
    through most of the page."""
    if not words:
        return []
    step = 2.0
    bins = int(width / step) + 1
    cover = [0.0] * bins
    for w in words:
        for b in range(int(w.x0 / step), min(int(w.x1 / step) + 1, bins)):
            cover[b] += w.bottom - w.top
    lo, hi = int(width * 0.2 / step), int(width * 0.8 / step)
    best, best_len, run_start = None, 0, None
    for b in range(lo, hi + 1):
        if b < hi and cover[b] == 0:
            run_start = b if run_start is None else run_start
        elif run_start is not None:
            if b - run_start > best_len:
                best, best_len = (run_start + b) / 2 * step, b - run_start
            run_start = None
    if best is None or best_len * step < 8:
        return [Region(0, 0, width, height, "page")]
    return [Region(0, 0, best, height, "column"), Region(best, 0, width, height, "column")]


def _assign(words: List[Word], regions: List[Region], width: float, height: float) -> List[Region]:
    """Each word goes to the smallest region holding its centre; words outside every
    region form extra regions (one per gutter column)."""
    for r in regions:
        r.words = []
    regions = [r for r in regions if r.area > 0]
    loose: List[Word] = []
    for w in words:
        inside = [r for r in regions if r.contains(w)]
        if inside:
            min(inside, key=lambda r: r.area).words.append(w)
        else:
            loose.append(w)
    if loose:
        extra = _gutter_regions(loose, width, height)
        for w in loose:
            next(r for r in extra if r.x0 <= w.cx <= r.x1 or r is extra[-1]).words.append(w)
        for r in extra:
            if r.words:                         # shrink to the words it holds
                r.x0, r.x1 = min(w.x0 for w in r.words), max(w.x1 for w in r.words)
                r.top, r.bottom = min(w.top for w in r.words), max(w.bottom for w in r.words)
                r.label = "loose"
                regions.append(r)
    out = []
    for r in regions:
        if r.words:                             # fit the box to its words
            r.x0, r.x1 = min(r.x0, min(w.x0 for w in r.words)), max(r.x1, max(w.x1 for w in r.words))
            out.append(r)
    return out


# --------------------------------------------------------------------------- 7 re-ordering
def _x_overlap(a: Region, b: Region) -> float:
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))


def reorder(regions: List[Region], width: float) -> List[Region]:
    """INTER-segment order. Full-width blocks cut the page into horizontal bands; in a
    band the regions are grouped into columns (overlapping x), columns go left to right,
    regions in a column top to bottom."""
    if not regions:
        return []
    regions = sorted(regions, key=lambda r: (r.top, r.x0))
    full = [r for r in regions if r.width >= 0.6 * width]
    cuts = sorted({r.top for r in full})
    bands: List[List[Region]] = []
    current: List[Region] = []
    for r in regions:
        if r in full:
            if current:
                bands.append(current)
            bands.append([r])
            current = []
        else:
            current.append(r)
    if current:
        bands.append(current)
    del cuts
    ordered: List[Region] = []
    for band in bands:
        cols: List[List[Region]] = []
        for r in sorted(band, key=lambda r: r.x0):
            for c in cols:
                cx0, cx1 = min(x.x0 for x in c), max(x.x1 for x in c)
                ov = max(0.0, min(cx1, r.x1) - max(cx0, r.x0))
                if ov >= 0.3 * min(r.width, cx1 - cx0):
                    c.append(r)
                    break
            else:
                cols.append([r])
        cols.sort(key=lambda c: min(x.x0 for x in c))
        for ci, c in enumerate(cols):
            for r in sorted(c, key=lambda r: r.top):
                r.col = ci
                ordered.append(r)
    for i, r in enumerate(ordered):
        r.order = i
    return ordered


def region_lines(r: Region) -> List[List[Word]]:
    """INTRA-segment order: words grouped into lines top to bottom, left to right."""
    words = sorted(r.words, key=lambda w: (w.cy, w.x0))
    lines: List[List[Word]] = []
    for w in words:
        h = max(w.bottom - w.top, 1.0)
        for ln in reversed(lines[-3:]):
            ref = statistics.median(x.cy for x in ln)
            if abs(w.cy - ref) <= 0.5 * h:
                ln.append(w)
                break
        else:
            lines.append([w])
    for ln in lines:
        ln.sort(key=lambda w: w.x0)
    lines.sort(key=lambda ln: statistics.median(w.cy for w in ln))
    return lines


# --------------------------------------------------------------------------- driver
def read_pages(path: str, detector: str = "yolo", ocr: Optional[bool] = None) -> List[Page]:
    import pdfplumber
    import pypdfium2
    detector = (detector or "yolo").lower()
    if detector not in DETECTORS:
        raise ValueError(f"Unknown layout detector {detector!r}: use {', '.join(DETECTORS)}")
    if ocr is None:
        ocr = os.environ.get("CV_LAYOUT_OCR", "1") not in ("0", "false", "no")
    docling_regions = _regions_docling(path) if detector == "docling" else {}
    pages: List[Page] = []
    pdf = pypdfium2.PdfDocument(path)
    with pdfplumber.open(path) as plumb:
        for i, pp in enumerate(plumb.pages):
            width, height = float(pp.width), float(pp.height)
            words = _pdf_words(pp)
            ocr_words = _masked_ocr(pdf[i], words) if ocr else []
            words = _fuse(words, ocr_words)
            if detector == "yolo":
                regions = _regions_yolo(pdf[i], width, height)
            elif detector == "docling":
                regions = docling_regions.get(i + 1, [])
            else:
                regions = _gutter_regions(words, width, height)
            regions = reorder(_assign(words, regions, width, height), width)
            pages.append(Page(i + 1, width, height, words, regions, len(ocr_words)))
    return pages


def to_document(pages: List[Page], links: Optional[List[str]] = None, detector: str = "") -> Any:
    """Pages -> cvparsing.Document (typography kept, so the rules can use it)."""
    import cvparsing as cv
    lines: List[Any] = []
    sizes = [w.size for p in pages for w in p.words if w.size]
    body = statistics.median(sizes) if sizes else 10.0
    for p in pages:
        prev_bottom: Optional[float] = None
        prev_col: Optional[int] = None
        for r in p.regions:
            for ln in region_lines(r):
                # cells: a wide gap inside a line separates two pieces of text
                cells, cur = [], [ln[0]]
                for a, b in zip(ln, ln[1:]):
                    gap = b.x0 - a.x1
                    if gap > max(12.0, 2.5 * (a.size or body)):
                        cells.append(cur)
                        cur = []
                    cur.append(b)
                cells.append(cur)
                text = cv.TAB.join(" ".join(w.text for w in c) for c in cells)
                text = cv.clean_text(text)
                marker, rest = cv._split_text_bullet(text)
                if not re.search(r"\w", rest):
                    continue
                top, bottom = min(w.top for w in ln), max(w.bottom for w in ln)
                size = statistics.median([w.size for w in ln if w.size] or [body])
                bold_share = sum(1 for w in ln if w.bold) / len(ln)
                lead = ln[0]
                blank = prev_bottom is not None and prev_col == r.order and \
                    top - prev_bottom > 0.9 * (bottom - top)
                lines.append(cv.Line(
                    rest, page=p.number - 1, col=r.col, x0=min(w.x0 for w in ln),
                    x1=max(w.x1 for w in ln), top=top + (p.number - 1) * 10000, bottom=bottom +
                    (p.number - 1) * 10000, size=size, bold=bold_share >= 0.6, font=lead.font,
                    lead_size=lead.size or size, lead_bold=lead.bold, lead_font=lead.font,
                    marker=marker, blank_before=blank or (prev_col is not None and prev_col != r.order),
                    pitch=(top - prev_bottom) if prev_bottom is not None else 0.0))
                prev_bottom, prev_col = bottom, r.order
    styled = len({round(s) for s in sizes}) > 1 or any(w.bold for p in pages for w in p.words)
    meta = {"backend": f"layout-{detector}", "pages": len(pages), "columns_per_page": [],
            "body_size": body,
            "regions": [{"page": p.number, "n": len(p.regions)} for p in pages],
            "ocr_words": sum(p.ocr_words for p in pages)}
    return cv.Document(lines, list(links or []), styled, meta)


def extract(path: str, detector: Optional[str] = None, links: Optional[List[str]] = None) -> Any:
    """PDF -> cvparsing.Document through the layout pipeline."""
    detector = detector or os.environ.get("CV_LAYOUT_MODEL", "yolo")
    pages = read_pages(path, detector)
    if not any(p.words for p in pages):
        raise ValueError("No usable text found in the document")
    return to_document(pages, links, detector)


def indexed_text(doc: Any) -> str:
    """Indexed linearization for the extractor model: one numbered line per Line."""
    return "\n".join(f"[{i}] {l.flat}" for i, l in enumerate(doc.lines))


def draw_regions(path: str, pages: List[Page], out_dir: str) -> List[str]:
    """Save each page as PNG with the regions and their reading order drawn."""
    import pypdfium2
    from PIL import ImageDraw
    os.makedirs(out_dir, exist_ok=True)
    pdf = pypdfium2.PdfDocument(path)
    saved = []
    for p in pages:
        scale = DPI / 72
        img = pdf[p.number - 1].render(scale=scale).to_pil().convert("RGB")
        d = ImageDraw.Draw(img)
        for r in p.regions:
            color = (220, 40, 40) if r.col == 0 else (40, 90, 220) if r.col == 1 else (30, 160, 60)
            d.rectangle([r.x0 * scale, r.top * scale, r.x1 * scale, r.bottom * scale], outline=color, width=2)
            d.text((r.x0 * scale + 3, r.top * scale + 2), f"{r.order}:{r.label}", fill=color)
        f = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(path))[0]}_p{p.number}.png")
        img.save(f)
        saved.append(f)
    return saved


def main() -> int:
    import argparse
    import sys
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--detector", choices=DETECTORS, default=os.environ.get("CV_LAYOUT_MODEL", "yolo"))
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--draw", metavar="DIR", help="save page images with the regions drawn")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pages = read_pages(a.pdf, a.detector, ocr=not a.no_ocr)
    for p in pages:
        print(f"# page {p.number}: {len(p.regions)} regions, {len(p.words)} words "
              f"({p.ocr_words} from OCR)")
    print(indexed_text(to_document(pages, detector=a.detector)))
    if a.draw:
        for f in draw_regions(a.pdf, pages, a.draw):
            print("saved", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
