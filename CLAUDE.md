# Resume parser – handoff / code map

**Read this first. Do NOT read whole files.** `cvparsing.py` is 3,700 lines: find the function
below, then `grep -n "def name" cvparsing.py` and read only ~60 lines around it (`sed -n A,Bp`).
Line numbers drift; function names don't.

## Pipeline
file → **extract** (Docling first when installed: `ResumeParser.parse` + `docling_extractor.py`;
native §5/§6 only if Docling fails or finds no entries; `CV_EXTRACTOR=native|auto|docling`) → **lines** (§4) → **sections** (§8) → **entries** (§9) → **fields**
→ `ResumeParser.parse_document` builds JSON → `_refine` runs refiners (**NER**, then optional LLM)
→ `cv_insights.analyze` (score, timeline) → `app.py` `/parse` → `ui/index.html`.
Rules are in charge. NER runs on every resume and every field is compared (agree / rule_only /
ner_only / disagree); NER replaces a rule value only with evidence (rule value fails validation,
NER value is the fuller/cleaner form, title-company swap) — never on confidence alone.

## Where to look (symptom → function)
| Problem | Look at (cvparsing.py unless noted) |
|---|---|
| Scan / image / OCR text, junk symbols | `_ocr_pages` (§5, Tesseract), `_OCR_BULLETS` |
| PDF columns / reading order | `_build_lines`, `_find_gutter`, `_layout_region`, `_apply_grids` |
| Tables (grid / key-value / headerless / merged / multi-page) | `resume_tables.py`: `classify`, `_grid_records`, `_kv_records`, `merge_continued`, `cell_type`, `*_entry`; synonyms `table_headers.json`; hooks in cvparsing `_structured_table`, `_pdf_tables`, `_place_tables`, `extract_docx.table_lines`, `_table_entries` (in `parse_document`), Docling `docling_to_lines`; debug `metadata.tables`; `CV_TABLES=off` = old reading |
| DOCX / RTF / ODT / HTML | `extract_docx`, `_rtf_to_text`, `_odt_to_text`, `_html_to_text`, `extract_document` |
| Heading not detected as section | `classify_heading` (regex, first), then `section_classifier.py` (`section_headings.json` dictionary exact/fuzzy → `head_noun` → MiniLM → `context_support` → `classify`; MiniLM gate `_minilm_heading_ok`), hooks (A)(B)(C) in `split_sections`; debug: `metadata.section_detection` |
| Jobs merged / split wrongly | `segment_entries`, `_leader_starts`, `_anchor_starts` (§9) |
| Title vs company wrong | `_split_title_company`, `_title_score`, `_org_score`, `parse_header_cells`, `parse_experience` |
| Location wrong | `parse_location`, `peel_trailing_location`, `extract_location` (§7) |
| Email / phone / links | `extract_contacts`, `_find_phones`, `find_urls` |
| Dates | `find_dates`, `DateSpan`, `_parse_single` (§2) |
| Education fields | `parse_education`, `_parse_edu_flat`, `_degree_and_field`, `find_degree` |
| Skills / languages / certs | `parse_skills`, `build_skills`, `_clean_skill`, `parse_languages` (+ `languages.json`: names, multi-word names, level words → `_load_languages`, `_LANG_PHRASE_RX`, `_only_levels`), `parse_certifications` |
| Name / headline | `extract_name` (preamble → `Name:` label → email-matched name on page 1), `_unhead_names`, `_name_shape`, `extract_headline` (§11) |
| Docling order wrong (fields under wrong heading) | `ResumeParser.parse` docling branch: native parse too, `_quality`, `_cross_fill` → `metadata.extraction.scores/filled_from_other`; `CV_CROSSCHECK=off` = Docling only |
| Title/company/dates linked wrongly after rules+NER; sentence as title; duplicates | `relations.py` (`refine`, `_candidates`, `is_sentence`/`_verb_led`, `_guard_projects`, `_validate`); debug `metadata.relations`; `CV_RELATIONS=off` |
| Title only inside a sentence ("Currently working as English teacher in ABC School ...") or only in the description | `title_finder.py` (`find`: cue phrase → words → title word / NER / MiniLM `_means_title`; `best`, `shorten`, `_company`), called by `relations._title_from_header` / `_title_from_description`; method `description` in `metadata.evidence`; `CV_DESC_TITLE=off` |
| Title / company missing or wrong in paragraph-style jobs | `gliner_refiner.py` (GLiNER v2.1: `GLiNERRefiner.refine` predicts per entry, `apply` decides after the rules in `relations.refine`, `_titles` / `_companies` = evidence, `_title_problem` / `_company_problem` = when a rule value may be replaced), `title_validator.py` (JobBERT-v2 + O*NET list, `Judge`); thresholds `model_config.json`; debug `metadata.gliner`, `metadata.jobbert`; `CV_GLINER` / `CV_JOBBERT` = on/off, `batch_parse.py --gliner --jobbert`; versions fixed in `requirements-gliner.txt` |
| Text of one section inside another (duties / companies / degrees in skills, skills in education, duties in certifications) | `section_guard.py` (`check`, `skill_problem`, `is_duty`), last step before evidence; debug `metadata.section_guard`; `CV_SECTION_GUARD=off` |
| Word file not shown in the UI | `docx_preview.py` (`to_html`, python-docx → HTML), `app.py` `/preview`, `ui/index.html` `loadWordPreview` / `renderPreview` (sandboxed iframe) |
| Section heading right but content belongs elsewhere | `cvparsing.recheck_sections` + `section_classifier.content_vote` (MiniLM, `CONTENT_PROTOTYPES`); method `content_minilm` in `metadata.section_detection` |
| Resume inconsistent with itself (company two ways, several current jobs, claimed years, empty headline) | `document_check.py` (`check`); debug `metadata.document`; `CV_DOCCHECK=off` |
| Where a value came from (page, bbox, method, confidence) | `evidence.py` (`build`); debug `metadata.evidence`; `CV_EVIDENCE=off` |
| Result JSON shape, refiner hook | `ResumeParser.parse_document` (end), `ResumeParser._refine` (§12) |
| CLI flags (`--ner`, `--llm`) | `main` (§13) |

Sections in cvparsing.py are marked `# N. Title` (grep `^# [0-9]`): 1 text helpers, 2 dates,
3 lexicons, 4 line model, 5 PDF+OCR, 6 other formats, 7 locations/contacts, 8 sections,
9 entries, 10 lists/skills, 11 identity, 12 parser, 13 CLI.

## Other files
- `ner_refiner.py` – NER (oksomu/resume-ner, ONNX via onnxruntime, no torch/LLM).
  `NERModel.entities` (chunking, span merge, fragment filter), `_clean_span`, `_part_of_phrase`,
  `NERRefiner.refine` → `_decide` (cases A–D) with `validate` (per-field checks), `_evidence`,
  `_date_ok`, `_skill_ok`; `_compare_job` (swap, "X - Y" split, title/company/dates),
  `_compare_school`, `_compare_skills`, `_compare_contacts`, `_compare_items`. Output:
  `metadata.ner.comparison` (rule, ner, confidence, selected, status, reason, review, evidence),
  `fields_filled`, `fields_changed`, `review`, `agreement`, `predictions`. Env: `CV_NER*`.
  Gets full text via internal `result["_text"]` (cells joined by ` | `), removed in `_refine`.
- `line_model.py` – line model after NER (off unless `CV_LINE_MODEL=on` / `run.bat line` /
  `batch_parse.py --line`): MiniLM line embeddings (frozen, via transformers) + `line_features`
  (layout + regex) → BiLSTM → heads: section / entry start / roles. `LineRefiner` fills only
  empty fields. Reads internal `result["_lines"]` (`cvparsing.line_records`), removed in `_refine`.
  Training: `line_train.py build|train|eval|show` (weak labels `auto_label` from Gemini JSON →
  `models/line_data/`, weights `models/line_tagger.pt`; `models/` is gitignored). LLM/Qwen: keep off.
- `app.py` – FastAPI: `_load_ner`, `_load_llm`, `/health`, `/parse?ner=0&llm=0`.
- `ui/index.html` – single file; NER checkbox `#ner`, “About this result” block, `init()` reads `/health`.
- `llm_refiner.py` – optional Qwen LLM refiner (off; user does NOT want LLM).
- `resume_tables.py` – tables keep their structure: adapters (Docling `table_cells`, python-docx merges,
  pdfplumber ruled cells) → `Table`/`Cell` (row, col, spans, bbox, header) → `classify` (title row,
  grid with synonym header, kv label/value or "Label: value" cells, headerless by `cell_type`, layout,
  plain) → records → one `Line` per record with `Line.table`; `_table_entries` builds entries with
  `experience_entry`/`education_entry`/`project_entry`/`certification_entry` (same JSON keys).
  Layout / plain tables are read exactly as before.
- `cv_insights.py` – `analyze` → score/career/skills/bullets. `docling_extractor.py` – primary extractor when installed (`mode`, `extract`, `pdf_links`, `docling_to_text`, `docling_to_lines`). Tests pin `CV_EXTRACTOR=native`.
- `tests/test_parser.py` – NER tests at the end use `FakeNER` (no model download).
- Evaluation loop: `automation_json_script/batch_parse.py` (parser → `runs/<date>_…/`),
  `LLM_Eval/llm_generate.py` (Gemini reference → `LLM_Eval/llm_json/`),
  `compare_ui/compare_app.py` (page :8200, ours vs LLM). **Read `compare_ui/HANDOFF.md` first.**
  `compare_ui/smart_compare.py` (Hungarian + per-field P/R/F1, CLI). `batch_parse.py --testing --match-llm`.
- SmartResume track (Alibaba, Apache-2.0): `layout_parser.py` (Part I, `CV_EXTRACTOR=layout`,
  `CV_LAYOUT_MODEL=yolo|docling|none`).
- Unused files (SmartResume scripts, `qwen_server.py`, one-time checks, old runs) were moved on 2026-12-18 to
  `..\resume-parser_removed_2026-12-18`. Qwen: only `qwen_verifier.py` is left (off).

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
