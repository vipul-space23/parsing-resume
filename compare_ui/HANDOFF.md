# Handoff: finding parser problems with the Parser vs LLM page

Goal of the next session: use the comparison page to find WHY our parser output differs
from the LLM reference, then fix the parser (rules in cvparsing.py; NER fills gaps only).

## What exists (built 2026-12-16)
| Piece | Path | What it does |
|---|---|---|
| Parser batch | `automation_json_script/batch_parse.py` | resumes in `automation_json_script/assets/` -> `automation_json_script/runs/<date_time>_<extractor>_<ner>/<user_id>.json` (new folder per run, `_summary.csv`) |
| LLM reference | `LLM_Eval/llm_generate.py` | Gemini reads each PDF -> `LLM_Eval/llm_json/<user_id>.json` in our JSON shape; batches of 3, cached (skips done files); `--limit N` |
| Compare page | `compare_ui/compare_app.py` + `index.html` | http://127.0.0.1:8200 ; left PDF, right ours vs LLM per field; Overview = per-field agreement over all resumes. No tokens. |

Pipeline order of the parser: Docling (primary extractor) -> rules -> NER.
Docling falls back to native only if it fails or finds no experience/education.

Files are read fresh on every request: new LLM / parser JSON appear with the ↻ Reload button
(or F5); no restart needed. Top bar shows "N compared · LLM x · parser y".
As of 2026-12-16 evening: 40 LLM JSON, all 40 compared against run 20261216_114552_docling_ner.

## Status words on the page
match / partial / wrong / missing (LLM has it, we don't) / only in ours (we have it, LLM doesn't).
The LLM can also be wrong: always confirm against the PDF on the left.

## First findings (20 resumes, run 20261216_114552_docling_ner): average 51%
Share of LLM entries that we also found:
- Languages 9%  -> "Languages Known: English, Hindi ..." inside Personal Details is not extracted.
- Projects 19%
- Certifications 45%
- Education 48% -> HSC/SSC lines end up in `details` of one entry instead of own entries
  (table form now handled by `_edu_table`; the "X from School in 2014" line form is not).
- Experience 54% -> e.g. project names glued into titles ("HR Management System - Developer"),
  "Tech Stack: ..." taken as company; some resumes give dates but no title/company.

## How to investigate (suggested loop)
1. Overview (O): pick the worst field.
2. Open the worst resumes for that field, read the PDF, decide who is right.
3. Reproduce: `cv.ResumeParser().parse(path, extractor="docling")` or parse_text on the lines.
4. Fix the rule (code map in CLAUDE.md), add a test in tests/test_parser.py, run tests.
5. Re-run `batch_parse.py --limit 40` (new runs/ folder) and refresh the page: score must go up.

## Notes
- User runs terminal commands themselves (PowerShell, `venv\Scripts\python.exe`).
- llm_json and runs contain real personal data: git-ignored / never commit.
