# Handoff (updated 2026-12-16, end of session 2)

Read this first in a new session. Code map for cvparsing.py is in CLAUDE.md.

## 1. Goal and decisions
- **Goal:** parser accuracy from ~56% (macro F1 vs Gemini reference) toward ~90%.
- **No paid API / no Gemini at runtime.** Gemini is used only OFFLINE as the "teacher":
  reference answers (`LLM_Eval/llm_json/`) and later training data.
- A **small local model is allowed** (user chose the SmartResume design, 2026-12-16):
  layout model -> reading order -> indexed lines -> small fine-tuned LLM (Qwen3-0.6B) -> rules.
- Rules + NER path must keep working as fallback.
- **Commercial use matters**: avoid AGPL/GPL/NC licences in the product (see section 6).
- **User runs all PowerShell commands** and pastes the output. Give commands; do not run them.
  Ask before anything that installs packages.

## 2. What SmartResume (Alibaba, github.com/alibaba/SmartResume) does
Paper diagram, 3 parts:
- **I. Layout-aware parsing:** PDF text + positions; page image with the PDF's own text masked
  white, OCR (RapidOCR / PP-OCRv4) reads what is left; fusion; **YOLOv10 fine-tuned on resumes**
  finds regions (header, main column, sidebar); hierarchical re-ordering (inter-segment: which
  region first; intra-segment: lines top->bottom); **indexed linearization** `[0] Name`, `[1] ...`.
- **II. Extractor:** indexed text -> **Qwen3-0.6B-v2 (SFT)**, separate prompts per section run in
  parallel (basic_info, work_experience, education, project_experience, skills_strengths, + 5
  academic ones). Descriptions are returned as **line-index ranges** (`jobDescription_refer_index_range`)
  so the model cannot invent bullets. Post-processing normalises dates (`2021.06`, `present`).
- **III. Evaluation:** Hungarian one-to-one entity alignment + per-field matching strategies.

Facts checked in the repo:
- Code **Apache-2.0**; ModelScope weights page (`Alibaba-EI/SmartResume`) shows **Apache-2.0** (user checked).
  The layout model is `yolov10/best.onnx` (YOLOv10 architecture itself is AGPL -> grey area).
- Prompts are **Chinese**, model trained mostly on Chinese resumes -> Indian formats may be weaker.
- No `languages` / `certifications` sections in its output.
- README: Linux + NVIDIA GPU; Windows not listed. On this PC (Windows, RTX 3050 **4 GB**) it
  installs and runs in its own env. vLLM is Linux-only (not needed; transformers is used).
- By default it runs **all 10 sections at once** (ThreadPoolExecutor, no limit) -> **CUDA out of
  memory on 4 GB**. Our runner patches this to 1 section at a time (see section 4).

## 3. Evaluation results and WHY we fail
`compare_ui/smart_compare.py` (Hungarian alignment + fuzzy/date/set field matching), 160 resumes,
runs/testing vs LLM_Eval/llm_json:

| field | P | R | F1 |
|---|---|---|---|
| email | 97% | 92% | 95% |
| phone | 100% | 76% | 86% |
| name | 93% | 78% | 84% |
| exp_entries | 68% | 53% | 60% |
| exp_title | 68% | 48% | 56% |
| exp_company | 67% | 39% | 49% |
| exp_start / end date | 79 / 65% | 48 / 40% | 60 / 50% |
| edu_entries | 79% | 49% | 61% |
| proj_name | 68% | 33% | 44% |
| skills | 56% | 61% | 58% |
| languages | 99% | 31% | 47% |
| location_city | 68% | 14% | 23% |
| **macro F1** | | | **56%** |

**Main pattern: precision OK, recall low** -> entries are not found at all, not filled wrongly.
Root causes seen while reading resumes (most Indian formats):
1. Date formats `Jun'19`, `Mar-19`, `Dec-2022`, `2022-12 to 2023-09` -> **fixed**.
2. Section headings: "Organizational Experience" unknown; "Key Responsibilities" treated as a
   new section and cut jobs off -> **fixed**.
3. Jobs as labelled lines `Company Name : X / Period : ... / Designation : Y` -> **fixed**
   (`_parse_kv_experience`).
4. Title/company in one line: "HDFC Bank, Mumbai as Deputy Manager" -> **fixed** (`_split_as_title`);
   "WideCare Pvt Ltd, Mumbai Customer service Executive" + "since" as company -> **open**.
5. Label lines taken as company: "Key Responsibilities", "Achievements Tasks", "Tech Stack: ..."
   -> **fixed** (`_ENTRY_LABEL_RX`, `_TECH_LABEL_RX` in `parse_header_cells`).
6. Languages written "Languages Known: English, Hindi and Marathi" inside Personal Details /
   Hobbies, label and values on two lines, "and"/"&" separators -> **open** (plan in section 5).
7. Education: HSC/SSC "X from School in 2014" lines stay in one entry's details -> **open**.
8. Name/phone missing on ~10/40: header in side column / text box not returned by Docling -> **open**
   (layout problem).
9. Two-column / sidebar reading order -> **open** (layout model, section 5).
10. ~30% of files are DOCX/DOC: a page-image layout model does not help them.
Earlier check on 5 resumes after fixes 1-5: overall 40% -> 69% (exp found 50->87%, dates 37->83%).

## 4. What exists (files)
| File | Purpose | Status |
|---|---|---|
| `cvparsing.py` | rules parser; new: date formats, `_YM_RANGE_RX`, `_SUBLABEL_RX`/`_KV_COMPANY_RX` in `infer_other_roles`, `_parse_kv_experience`, `_split_as_title`, `_ENTRY_LABEL_RX`/`_TECH_LABEL_RX`/`_TOTAL_EXP_RX`; extractor `layout` (`_parse_layout`) | tests: 92 pass, 3 old failures (docling fallback x2, user_id test) not caused by this work |
| `layout_parser.py` | Part I: pdfplumber words + masked Tesseract OCR + fusion + regions (`CV_LAYOUT_MODEL=yolo|docling|none`) + reorder + indexed text; `--draw DIR` saves pages with boxes | written, **not run yet**; `yolo` needs `pip install doclayout-yolo` (AGPL, test only) |
| `compare_ui/smart_compare.py` | Part III evaluation, P/R/F1 per field, old vs new, `--worst FIELD`, `--csv` | done |
| `automation_json_script/batch_parse.py` | parser batch; new `--testing` (fixed folder runs/testing, replaces same id), `--match-llm` (only resumes with LLM JSON), `--extractor layout` | done |
| `automation_json_script/run_smartresume.py` | runs SmartResume (in ITS env `srvenv`) with tqdm progress + ETA; 5 sections by default; `--workers` (auto 1 on <7 GB GPU); FAILED/PARTIAL detection | OOM fix written, **re-run pending** |
| `automation_json_script/smartresume_convert.py` | SmartResume JSON -> our JSON (`runs/smartresume_raw` -> `runs/smartresume`) | done, tested on a sample |
| `compare_ui/compare_app.py` | page :8200, hides `*_raw` run folders | done |

Folders (all git-ignored, contain personal data): `automation_json_script/assets/Resumes/Resumes/`
(1000 resumes: 663 pdf, 276 docx, 60 doc, 1 jpeg), `runs/testing`, `runs/smartresume_raw`,
`runs/smartresume`, `old_runs/`, `LLM_Eval/llm_json/` (~160).
SmartResume clone + env: `D:\TATVA_TECHNOLOGUY\re-pa\SmartResume\srvenv` (torch 2.6 cu124, transformers 4.55).
Note: rapidocr seems to load from the system Python user site (AppData\Roaming\Python\Python312) — check if odd errors appear.

## 5. Plan (in order)
**A. Finish the SmartResume test (Part II, their trained model)** - in progress
   ```
   cd D:\TATVA_TECHNOLOGUY\re-pa\SmartResume
   srvenv\Scripts\python.exe ..\resume-parser\automation_json_script\run_smartresume.py --limit 1 --force
   srvenv\Scripts\python.exe ..\resume-parser\automation_json_script\run_smartresume.py --match-llm
   cd ..\resume-parser
   venv\Scripts\python.exe automation_json_script\smartresume_convert.py
   venv\Scripts\python.exe compare_ui\smart_compare.py 1000 --quiet --new automation_json_script\runs\smartresume --old automation_json_script\runs\testing
   ```
   Decision: SmartResume better -> integrate as extractor (our layout + their Qwen + our rules as
   safety net). Weak on Indian formats -> fine-tune their Qwen on Gemini JSON (Colab).
**B. Measure whether layout is the real problem before training a layout model**
   - script: count two-column resumes among the 1000 (not written yet);
   - run `layout_parser.py --detector none|docling` (+ SmartResume ONNX) on 20-30 two-column
     resumes with `--draw`, check reading order by eye.
   - Only if free models fail often: train our own layout model (YOLOX or RF-DETR, Apache-2.0)
     on ~150-200 resumes, boxes pre-drawn by SmartResume's YOLO, corrected locally in
     X-AnyLabeling / Label Studio (NOT Roboflow public projects: personal data).
   - Free layout option to add: **PP-DocLayout via RapidLayout ONNX (Apache-2.0)**.
**C. Rule fixes still open** (cheap): languages from "Languages Known" anywhere (+ "and"/"&",
   caps, "LANGUANGE"), HSC/SSC line form, "Company, City Title" split, "since/till" words.
**D. Later:** fine-tune (Qwen or NER) on 500+ Gemini JSONs; check Gemini ToS for training use and
   DPDP consent for resume data.

## 6. Licences
OK: Qwen3-0.6B (Apache-2.0), SmartResume code + weights (Apache-2.0 per ModelScope), RapidOCR /
PP-OCR (Apache-2.0), PP-DocLayout (Apache-2.0), YOLOX, RT-DETR, RF-DETR (Apache-2.0), Docling (MIT),
pdfplumber (MIT), Tesseract (Apache-2.0), scipy, torch, transformers.
Avoid in product: Ultralytics YOLOv5/8/11, YOLOv10, DocLayout-YOLO (AGPL-3.0); YOLOv6/7 (GPL-3.0);
LayoutLMv3 (CC-BY-NC-SA). Unknown: oksomu/resume-ner (check model card).

## 7. Compare page
`.\compare_ui\run_compare.bat` -> http://127.0.0.1:8200 ; run list shows runs/ folders (testing,
smartresume). Status words: match / partial / wrong / missing / only in ours. The LLM can be
wrong too: confirm against the PDF.
