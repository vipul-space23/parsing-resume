"""
Excel report: human review vs LLM review of the parser, one row per user_id.

    venv\\Scripts\\python.exe LLM_Eval\\report.py        (also rebuilt by llm_eval.py after every batch)
Output: LLM_Eval/evaluation_report.xlsx  – close it in Excel while scripts run.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from common import ALL_KEYS, EXCEL_FILE, LABEL, LLM_KEYS, RESULTS_FILE, load_json


def build_excel(results: Dict[str, Any], human: Dict[str, Any], ids: List[str],
                parser: Dict[str, Any]) -> Optional[str]:
    try:
        from openpyxl import Workbook
        from openpyxl.comments import Comment
        from openpyxl.formatting.rule import CellIsRule
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter as L
    except ImportError:
        return "openpyxl is not installed: venv\\Scripts\\python.exe -m pip install openpyxl"

    F = "Arial"
    head, sub = PatternFill("solid", fgColor="1F4E78"), PatternFill("solid", fgColor="D9E1F2")
    green, red = PatternFill("solid", fgColor="C6EFCE"), PatternFill("solid", fgColor="FFC7CE")
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)

    wb = Workbook()
    ws = wb.active
    ws.title = "Comparison"
    fixed = ["S.No", "User ID", "File", "Human result", "Reviewer", "Layout (LLM)", "LLM summary"]
    for i, h in enumerate(fixed, 1):
        ws.cell(row=1, column=i, value=h)
        ws.merge_cells(start_row=1, end_row=2, start_column=i, end_column=i)
    col, cols = len(fixed) + 1, {}
    for k in ALL_KEYS:
        ws.cell(row=1, column=col, value=LABEL[k])
        ws.merge_cells(start_row=1, end_row=1, start_column=col, end_column=col + 4)
        for j, s in enumerate(["Human present", "Human parsed", "LLM present", "LLM parsed", "Match"]):
            ws.cell(row=2, column=col + j, value=s)
        cols[k] = {"hp": col, "hd": col + 1, "lp": col + 2, "ld": col + 3, "m": col + 4}
        col += 5
    last_col = col - 1
    for r in (1, 2):
        for c in range(1, last_col + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = Font(name=F, bold=True, color="FFFFFF" if r == 1 else "000000", size=10 if r == 1 else 9)
            cell.fill = head if r == 1 else sub
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = box
    ws.row_dimensions[2].height = 30

    # every parsed resume gets a row (empty until checked)
    rows = list(ids) + sorted(u for u in set(results) | set(human) if u not in set(ids))
    for n, uid in enumerate(rows, 1):
        r = n + 2
        h, l = human.get(uid) or {}, results.get(uid) or {}
        for i, v in enumerate([n, uid, (parser.get(uid) or {}).get("file") or h.get("file") or l.get("file"),
                               h.get("result"), h.get("reviewer"), l.get("layout"), l.get("summary")], 1):
            ws.cell(row=r, column=i, value=v)
        for k in ALL_KEYS:
            c = cols[k]
            hf, lf = (h.get("fields") or {}).get(k) or {}, (l.get("fields") or {}).get(k)
            if hf.get("present") is not None:
                ws.cell(row=r, column=c["hp"], value=hf["present"])
            if hf.get("parsed") is not None:
                ws.cell(row=r, column=c["hd"], value=hf["parsed"])
                why = " | ".join(x for x in (hf.get("note"), hf.get("correct")) if x)
                if why:
                    ws.cell(row=r, column=c["hd"]).comment = Comment(why, "Human")
            if lf:
                ws.cell(row=r, column=c["lp"], value=lf["present"])
                ws.cell(row=r, column=c["ld"], value=lf["parsed"])
                if lf.get("problem"):
                    ws.cell(row=r, column=c["ld"]).comment = Comment(lf["problem"], "LLM")
            hd, ld = L(c["hd"]), L(c["ld"])
            ws.cell(row=r, column=c["m"], value=f'=IF(OR({hd}{r}="",{ld}{r}=""),"",IF({hd}{r}={ld}{r},1,0))')
        for cc in range(1, last_col + 1):
            cell = ws.cell(row=r, column=cc)
            cell.font, cell.border = Font(name=F, size=10), box
            if cc > len(fixed) or cc == 1:
                cell.alignment = Alignment(horizontal="center")
    last_row = max(len(rows) + 2, 3)
    rng = f"{L(len(fixed) + 1)}3:{L(last_col)}{last_row}"
    ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=["1"], fill=green))
    ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=["0"], fill=red))
    for i, w in enumerate([6, 38, 34, 11, 12, 14, 40], 1):
        ws.column_dimensions[L(i)].width = w
    for c in range(len(fixed) + 1, last_col + 1):
        ws.column_dimensions[L(c)].width = 8.5
    ws.freeze_panes = "C3"

    pr = wb.create_sheet("Problems")
    ph = ["User ID", "Field", "LLM present", "LLM parsed", "LLM: what went wrong", "Cause (from PDF)",
          "Layout", "Human parsed", "Human note / correct value"]
    for i, t in enumerate(ph, 1):
        c = pr.cell(row=1, column=i, value=t)
        c.font, c.fill, c.border = Font(name=F, bold=True, color="FFFFFF"), head, box
    pr_row = 2
    causes: Dict[str, int] = {}
    for uid in rows:
        l, h = results.get(uid) or {}, human.get(uid) or {}
        for k in LLM_KEYS:
            lf = (l.get("fields") or {}).get(k)
            if not lf or lf["parsed"] == 1:
                continue
            hf = (h.get("fields") or {}).get(k) or {}
            note = " | ".join(x for x in (hf.get("note"), hf.get("correct")) if x)
            causes[lf.get("cause") or "other"] = causes.get(lf.get("cause") or "other", 0) + 1
            for i, v in enumerate([uid, LABEL[k], lf["present"], lf["parsed"], lf.get("problem"), lf.get("cause"),
                                   l.get("layout"), hf.get("parsed"), note], 1):
                c = pr.cell(row=pr_row, column=i, value=v)
                c.font, c.border = Font(name=F, size=10), box
            pr_row += 1
    for i, w in enumerate([38, 22, 11, 11, 55, 16, 14, 12, 45], 1):
        pr.column_dimensions[L(i)].width = w
    pr.freeze_panes = "A2"
    pr.auto_filter.ref = f"A1:I{max(pr_row - 1, 1)}"

    sm = wb.create_sheet("Summary")
    sm["A1"] = "Parser accuracy – human vs LLM"
    sm["A1"].font = Font(name=F, bold=True, size=14)
    sh = ["Field", "Human checked", "Parser correct (human)", "LLM checked", "Parser correct (LLM)",
          "Both checked", "Human–LLM agreement"]
    for i, t in enumerate(sh, 1):
        c = sm.cell(row=3, column=i, value=t)
        c.font, c.fill, c.border = Font(name=F, bold=True, color="FFFFFF"), head, box
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    sm.row_dimensions[3].height = 32
    for j, k in enumerate(ALL_KEYS):
        rr, c = 4 + j, cols[k]
        rg = lambda key: f"Comparison!${L(c[key])}$3:${L(c[key])}${last_row}"  # noqa: E731
        vals = [LABEL[k], f"=COUNT({rg('hd')})", f'=IFERROR(AVERAGE({rg("hd")}),"")',
                f"=COUNT({rg('ld')})", f'=IFERROR(AVERAGE({rg("ld")}),"")',
                f"=COUNT({rg('m')})", f'=IFERROR(AVERAGE({rg("m")}),"")']
        for i, v in enumerate(vals, 1):
            cell = sm.cell(row=rr, column=i, value=v)
            cell.font, cell.border = Font(name=F, size=10), box
            if i in (3, 5, 7):
                cell.number_format = "0.0%"
    tr = 4 + len(ALL_KEYS) + 1
    used = [results[u].get("usage") or {} for u in results]
    info = [("Resumes parsed", len(ids)), ("Resumes checked by LLM", len(results)),
            ("Resumes reviewed by human", len(human)),
            ("LLM input tokens (total)", sum(u.get("prompt", 0) for u in used)),
            ("LLM output tokens (total)", sum(u.get("output", 0) + u.get("thinking", 0) for u in used)),
            ("Average tokens per resume", round(sum(u.get("total", 0) for u in used) / len(used)) if used else 0),
            ("Model", ", ".join(sorted({results[u].get("model", "") for u in results})) or "-"),
            ("Updated", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))]
    for i, (a, b) in enumerate(info):
        sm.cell(row=tr + i, column=1, value=a).font = Font(name=F, bold=True, size=10)
        sm.cell(row=tr + i, column=2, value=b).font = Font(name=F, size=10)
    sm.cell(row=tr + len(info) + 1, column=1,
            value="Counts and tokens are written by the scripts (tokens from Gemini usageMetadata); the table above is formulas.") \
        .font = Font(name=F, italic=True, size=9, color="666666")
    # why the parser fails, counted over all LLM problems (formulas over the Problems sheet)
    cr = tr + len(info) + 3
    sm.cell(row=cr, column=1, value="Why fields fail (cause seen by the LLM in the PDF)").font = Font(name=F, bold=True, size=12)
    for i, t in enumerate(["Cause", "Fields failed", "Share"], 1):
        c = sm.cell(row=cr + 1, column=i, value=t)
        c.font, c.fill, c.border = Font(name=F, bold=True, color="FFFFFF"), head, box
    last_pr = max(pr_row - 1, 2)
    order = sorted(causes, key=lambda c: -causes[c]) or ["table"]
    first = cr + 2
    for j, cause in enumerate(order):
        rr = first + j
        sm.cell(row=rr, column=1, value=cause)
        sm.cell(row=rr, column=2, value=f'=COUNTIF(Problems!$F$2:$F${last_pr},A{rr})')
        sm.cell(row=rr, column=3, value=f'=IFERROR(B{rr}/SUM($B${first}:$B${first + len(order) - 1}),"")')
        sm.cell(row=rr, column=3).number_format = "0.0%"
        for i in (1, 2, 3):
            sm.cell(row=rr, column=i).font, sm.cell(row=rr, column=i).border = Font(name=F, size=10), box
    sm.column_dimensions["A"].width = 30
    for ch in "BCDEFG":
        sm.column_dimensions[ch].width = 16

    hw = wb.create_sheet("How to read")
    for i, t in enumerate([
        "1 = yes, 0 = no, empty = not checked yet. Every parsed resume has a row.",
        "Present: the information is in the resume.  Parsed: our parser (rules + NER) got it right.",
        "Human columns: Testing_OCR/evaluations.json (review dashboard), via LLM_Eval/cache/human_cache.json.",
        "LLM columns: LLM_Eval/llm_evaluations.json (Gemini). Hover a 0 to see the reason (LLM or human note).",
        "Match = 1 when human and LLM agree on 'parsed'.",
        "This file is rebuilt by the scripts; edits here are overwritten. Close it in Excel while scripts run."], 1):
        hw.cell(row=i, column=1, value=t).font = Font(name=F, size=11)
    hw.column_dimensions["A"].width = 120

    wb.move_sheet("Summary", offset=-2)
    wb.active = 0
    tmp = EXCEL_FILE.with_suffix(".tmp.xlsx")
    wb.save(tmp)
    try:
        os.replace(tmp, EXCEL_FILE)
    except PermissionError:
        return f"{EXCEL_FILE.name} is open in Excel: close it to see updates (latest is in {tmp.name})"
    return None


if __name__ == "__main__":
    import cache_human
    import cache_parser
    p, h = cache_parser.refresh(), cache_human.refresh()
    res = load_json(RESULTS_FILE, {"evaluations": {}})["evaluations"]
    print(build_excel(res, h, sorted(p), p) or f"Report written: {EXCEL_FILE}")
