"""A Word file (.docx) as a web page, for the resume preview in the UI.

Browsers cannot open Word files, so python-docx reads the document and this module writes
simple HTML: headings, bold / italic / underline, colours, sizes, alignment, bullets, tables,
links, pictures, text boxes, page header and footer. It is a readable copy, not an exact
print: page breaks, columns and floating shapes are not reproduced.

Every text is escaped and only http(s) / mailto / tel links are kept; the UI also shows
the page in a sandboxed frame, so nothing in an uploaded file can run.
"""
from __future__ import annotations

import base64
import html
import re
from typing import Any, List, Optional

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_V = "{urn:schemas-microsoft-com:vml}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_IMAGES = {"image/png", "image/jpeg", "image/gif", "image/bmp", "image/webp"}
_ALIGN = {"center": "center", "right": "right", "end": "right", "both": "justify"}
_CSS = """
body { margin: 0; background: #eceff3; font: 11pt/1.4 Calibri, Carlito, 'Segoe UI', Arial, sans-serif; color: #111; }
main { background: #fff; max-width: 800px; margin: 12px auto; padding: 40px 48px; box-shadow: 0 1px 4px #0003;
       box-sizing: border-box; overflow-wrap: anywhere; }
p { margin: 0 0 4px; min-height: 1em; } h1, h2, h3 { margin: 12px 0 4px; line-height: 1.25; }
h1 { font-size: 17pt; } h2 { font-size: 14pt; } h3 { font-size: 12pt; }
.li { padding-left: 1.3em; text-indent: -1em; } .li::before { content: "\\2022\\00a0\\00a0"; }
table { border-collapse: collapse; width: 100%; margin: 6px 0; } td { vertical-align: top; padding: 3px 6px; }
table.grid td { border: 1px solid #b8bec8; } img { max-width: 100%; height: auto; }
.box { margin: 4px 0; } header, footer { color: #555; }
"""


def _val(el: Any, tag: str) -> Optional[str]:
    """The w:val of a child element; "" when the child has none; None without the child."""
    child = el.find(_W + tag) if el is not None else None
    return None if child is None else child.get(_W + "val", "")


def _on(props: Any, tag: str) -> bool:
    v = _val(props, tag)
    return v is not None and v not in ("0", "false", "none", "off")


def _picture(rid: Optional[str], part: Any) -> str:
    rel = part.rels.get(rid) if rid else None
    if rel is None or rel.is_external:
        return ""
    kind = getattr(rel.target_part, "content_type", "")
    if kind not in _IMAGES:
        return ""
    return f'<img alt="" src="data:{kind};base64,{base64.b64encode(rel.target_part.blob).decode()}">'


def _run(r: Any, part: Any, boxes: List[str]) -> str:
    out = []
    for c in r:
        if c.tag == _W + "t":
            out.append(html.escape(c.text or ""))
        elif c.tag == _W + "tab":
            out.append("&emsp;")
        elif c.tag in (_W + "br", _W + "cr"):
            out.append("<br>")
        elif c.tag == _W + "noBreakHyphen":
            out.append("-")
        elif c.tag == _MC + "AlternateContent":      # the same shape twice: take the first form
            choice = c.find(_MC + "Choice")
            out.append(_drawing(choice if choice is not None else c, part, boxes))
        elif c.tag in (_W + "drawing", _W + "pict", _W + "object"):
            out.append(_drawing(c, part, boxes))
    text = "".join(out)
    if not text:
        return ""
    props, css = r.find(_W + "rPr"), []
    if props is not None:
        if _on(props, "vanish"):
            return ""
        for tag, style in (("b", "font-weight:bold"), ("i", "font-style:italic"),
                           ("u", "text-decoration:underline"), ("caps", "text-transform:uppercase")):
            if _on(props, tag):
                css.append(style)
        colour, size = _val(props, "color") or "", _val(props, "sz") or ""
        if re.fullmatch(r"[0-9A-Fa-f]{6}", colour) and colour.upper() != "FFFFFF":
            css.append(f"color:#{colour}")             # white text needs its dark shape: kept black
        if size.isdigit():
            css.append(f"font-size:{min(int(size), 80) / 2}pt")
    return f'<span style="{";".join(css)}">{text}</span>' if css else text


def _drawing(el: Any, part: Any, boxes: List[str]) -> str:
    pics = [_picture(b.get(_R + "embed"), part) for b in el.iter(_A + "blip")]
    pics += [_picture(b.get(_R + "id"), part) for b in el.iter(_V + "imagedata")]
    for box in el.iter(_W + "txbxContent"):
        boxes.append(f'<div class="box">{_blocks(box, part)}</div>')
    return "".join(pics)


def _inline(el: Any, part: Any, boxes: List[str]) -> str:
    out = []
    for c in el:
        if c.tag == _W + "r":
            out.append(_run(c, part, boxes))
        elif c.tag == _W + "hyperlink":
            rel = part.rels.get(c.get(_R + "id") or "")
            url = rel.target_ref if rel is not None and rel.is_external else ""
            inner = _inline(c, part, boxes)
            if re.match(r"(?i)(?:https?://|mailto:|tel:)", url):
                inner = f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{inner}</a>'
            out.append(inner)
        elif c.tag in (_W + "ins", _W + "smartTag", _W + "fldSimple"):
            out.append(_inline(c, part, boxes))
        elif c.tag == _W + "sdt":
            content = c.find(_W + "sdtContent")
            out.append(_inline(content, part, boxes) if content is not None else "")
    return "".join(out)


def _paragraph(p: Any, part: Any) -> str:
    boxes: List[str] = []
    text = _inline(p, part, boxes)
    props = p.find(_W + "pPr")
    style = (_val(props, "pStyle") or "").lower()
    align = _ALIGN.get(_val(props, "jc") or "")
    heading = re.fullmatch(r"heading([1-9])", style)
    tag = f"h{min(int(heading.group(1)), 3)}" if heading else "h1" if style == "title" else "p"
    bullet = props is not None and props.find(_W + "numPr") is not None or style.startswith("listbullet")
    attrs = (' class="li"' if bullet and tag == "p" and text else "") + (f' style="text-align:{align}"' if align else "")
    return f"<{tag}{attrs}>{text}</{tag}>" + "".join(boxes)


def _table(t: Any, part: Any) -> str:
    props = t.find(_W + "tblPr")
    borders = props.find(_W + "tblBorders") if props is not None else None
    grid = (_val(props, "tblStyle") or "").lower().endswith("grid") or borders is not None and any(
        b.get(_W + "val") not in (None, "nil", "none") for b in borders)
    rows = []
    for tr in t.iter(_W + "tr"):
        if next((a for a in tr.iterancestors(_W + "tbl")), None) is not t:
            continue                                   # a row of a table inside a cell
        cells = []
        for tc in tr.iter(_W + "tc"):
            if next((a for a in tc.iterancestors(_W + "tr")), None) is not tr:
                continue
            span = _val(tc.find(_W + "tcPr"), "gridSpan") or ""
            attr = f' colspan="{int(span)}"' if span.isdigit() and int(span) > 1 else ""
            cells.append(f"<td{attr}>{_blocks(tc, part)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table{" class=grid" if grid else ""}>{"".join(rows)}</table>'


def _blocks(parent: Any, part: Any) -> str:
    out = []
    for c in parent:
        if c.tag == _W + "p":
            out.append(_paragraph(c, part))
        elif c.tag == _W + "tbl":
            out.append(_table(c, part))
        elif c.tag == _W + "sdt":
            content = c.find(_W + "sdtContent")
            out.append(_blocks(content, part) if content is not None else "")
    return "".join(out)


def to_html(path: str) -> str:
    """The document as one self-contained HTML page. Raises when the file is not a .docx."""
    import docx

    d = docx.Document(path)
    first = d.sections[0] if len(d.sections) else None

    def edge(part_owner: Any, tag: str) -> str:
        if part_owner is None or part_owner.is_linked_to_previous:
            return ""
        body = _blocks(part_owner._element, part_owner.part)
        return f"<{tag}>{body}</{tag}>" if re.sub(r"<(?!img)[^>]+>", "", body).strip() else ""

    return ('<!DOCTYPE html><html><head><meta charset="utf-8"><title>Resume</title>'
            f"<style>{_CSS}</style></head><body><main>"
            + edge(first.header if first else None, "header") + _blocks(d.element.body, d.part)
            + edge(first.footer if first else None, "footer") + "</main></body></html>")
