# Resume parser – handoff / code map

**Read this first. Do NOT read whole files.** `cvparsing.py` is 3,700 lines: find the function
below, then `grep -n "def name" cvparsing.py` and read only ~60 lines around it (`sed -n A,Bp`).
Line numbers drift; function names don't.

## Pipeline
file → **extract** (Docling first when installed: `ResumeParser.parse` + `docling_extractor.py`;
native §5/§6 only if Docling fails or finds no entries; `CV_EXTRACTOR=native|auto|docling`) → **lines** (§4) → **sections** (§8) → **entries** (§9) → **fields**
→ `ResumeParser.parse_document` builds JSON → `_refine` runs refiners (**NER**, then optional LLM)
→ `cv_insights.analyze` (score, timeline) → `app.py` `/parse` → `ui/index.html`.
Rules are in charge; NER only fills empty/undecided fields, never overwrites.

## Where to look (symptom → function)
| Problem | Look at (cvparsing.py unless noted) |
|---|---|
| Scan / image / OCR text, junk symbols | `_ocr_pages` (§5, Tesseract), `_OCR_BULLETS` |
| PDF columns / reading order | `_build_lines`, `_find_gutter`, `_layout_region`, `_apply_grids` |
| DOCX / RTF / ODT / HTML | `extract_docx`, `_rtf_to_text`, `_odt_to_text`, `_html_to_text`, `extract_document` |
| Heading not detected as section | `classify_heading`, `_norm_heading`, `split_sections` (§8) |
| Jobs merged / split wrongly | `segment_entries`, `_leader_starts`, `_anchor_starts` (§9) |
| Title vs company wrong | `_split_title_company`, `_title_score`, `_org_score`, `parse_header_cells`, `parse_experience` |
| Location wrong | `parse_location`, `peel_trailing_location`, `extract_location` (§7) |
| Email / phone / links | `extract_contacts`, `_find_phones`, `find_urls` |
| Dates | `find_dates`, `DateSpan`, `_parse_single` (§2) |
| Education fields | `parse_education`, `_parse_edu_flat`, `_degree_and_field`, `find_degree` |
| Skills / languages / certs | `parse_skills`, `build_skills`, `_clean_skill`, `parse_languages`, `parse_certifications` |
| Name / headline | `extract_name`, `_name_shape`, `extract_headline` (§11) |
| Result JSON shape, refiner hook | `ResumeParser.parse_document` (end), `ResumeParser._refine` (§12) |
| CLI flags (`--ner`, `--llm`) | `main` (§13) |

Sections in cvparsing.py are marked `# N. Title` (grep `^# [0-9]`): 1 text helpers, 2 dates,
3 lexicons, 4 line model, 5 PDF+OCR, 6 other formats, 7 locations/contacts, 8 sections,
9 entries, 10 lists/skills, 11 identity, 12 parser, 13 CLI.

## Other files
- `ner_refiner.py` – NER (oksomu/resume-ner, ONNX via onnxruntime, no torch/LLM).
  `NERModel.entities` (chunking, span merge, fragment filter), `_clean_span`, `_part_of_phrase`,
  `NERRefiner.refine` (fill rules: basic info → entries incl. "X - Y" split + place-is-not-company
  guard → education → skills ≥0.90 into `Detected (NER)` → certs/langs). Env: `CV_NER*`.
  Gets full text via internal `result["_text"]` (cells joined by ` | `), removed in `_refine`.
- `app.py` – FastAPI: `_load_ner`, `_load_llm`, `/health`, `/parse?ner=0&llm=0`.
- `ui/index.html` – single file; NER checkbox `#ner`, “About this result” block, `init()` reads `/health`.
- `llm_refiner.py` – optional Qwen LLM refiner (off; user does NOT want LLM).
- `cv_insights.py` – `analyze` → score/career/skills/bullets. `docling_extractor.py` – primary extractor when installed (`mode`, `extract`, `pdf_links`, `docling_to_text`). Tests pin `CV_EXTRACTOR=native`.
- `tests/test_parser.py` – NER tests at the end use `FakeNER` (no model download).
- Evaluation loop: `automation_json_script/batch_parse.py` (parser → `runs/<date>_…/`),
  `LLM_Eval/llm_generate.py` (Gemini reference → `LLM_Eval/llm_json/`),
  `compare_ui/compare_app.py` (page :8200, ours vs LLM). **Read `compare_ui/HANDOFF.md` first.**

## Environment (Windows, PowerShell)
- Project env is **`venv`** (not `.venv`). Always `venv\Scripts\python.exe ...`.
- Run app: `.\run.bat ner` (PowerShell needs `.\`). Or `$env:CV_NER="on"; venv\Scripts\python.exe -m uvicorn app:app --port 8000`.
- Tests: `venv\Scripts\python.exe -m pytest -q tests` (~10 s). One test: `-k name`.
- Quick repro without a file: `cv.ResumeParser().parse_text(TEXT)`; with NER:
  `import ner_refiner as nr; cv.ResumeParser(nr.NERRefiner(nr.NERModel())).parse_text(TEXT)`.
- Model cache: `%USERPROFILE%\.cache\huggingface\hub\models--oksomu--resume-ner`.
- OCR needs Tesseract (`winget install UB-Mannheim.TesseractOCR`); RapidOCR not added yet.

## Rules
- Ask the user before running terminal commands that install or change things.
- `samples/` contains 5 untracked **real resumes** (Sayali, Adarsh, Sneha, Vaibhav, Harsh):
  never commit them; repo is public.
- Keep the rules-only path working without NER installed; refiner failures become warnings.
