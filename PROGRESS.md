# Hybrid no-LLM upgrade: progress log

Plan: 0 baseline → 1 evidence → 2 sections (MiniLM) → 3 NER per block → 4 relationship matcher
→ 5 responsibility guard → 6 validation pass → 7 BiLSTM-CRF study → 8 final compare.

## Baseline (step 0, 2026-12-17)
- pytest: 138 passed, 3 failed (known, older than this work):
  `test_docling_primary_without_entries_compares_native`, `test_docling_primary_failure_uses_native`,
  `test_user_id_comes_from_file_name`.
- Batch: `automation_json_script\runs\baseline` (frozen "before" run, --match-llm, Docling + NER),
  stopped after 49 resumes. Later quick checks use `--limit 40` in a fresh folder, compared with `--old runs\baseline`.
- smart_compare on 49 resumes: **macro F1 66%**. name 91, email 98, phone 98, location_city 26,
  exp_entries 73, exp_title 70, exp_company 69, exp_start 73, exp_end 61, exp_location 65,
  edu_entries 78, edu_inst 70, edu_degree 72, edu_end 74, proj_entries 39, proj_name 37,
  cert_entries 55, cert_name 54, skills 57, languages 52 (P 100 / R 35).

## Step 1: evidence layer (done, waiting for the batch check)
- New `evidence.py`: `build(result)` → `metadata.evidence = {fields, summary, review}`.
  Each field: field, value, original line text, page, line, bbox, method (rules/table/ner),
  confidence (heuristic), status (located / located_far / not_found / review).
- `cvparsing.line_records`: added `top`, `bottom`, `table` (extra keys, the line model ignores them).
- `ResumeParser._refine`: calls `evidence.build` after the refiners. Failures become a warning. `CV_EVIDENCE=off` disables it.
- Tests: 3 new (`-k evidence`). Suite: 141 passed, 3 known failures.
- The JSON schema is otherwise unchanged (only a new `metadata.evidence` key).

## Step 2: section headings (done, waiting for the batch check)
- Measured first: your example headings (Career History, Core Competencies...) were already right.
  On 49 real resumes only 5 headings were unknown. The real problem: degree / company / name lines
  styled like headings opened an "other" section and pulled the text out of education/experience.
- `cvparsing.split_sections` hook (B): a heading-styled line that the classifier does not recognise
  and that is an entry line (degree, company, title, place) or the person's name (name shape +
  matches the email) is now `not_heading` and stays in the current section.
- `section_headings.json`: +20 headings (assignments handled, software known, tools and technologies used,
  strength(s), personal qualities, personal dossier, other details, future aspiration...).
- Tests: 2 new. Suite: 143 passed, 3 known failures.
- Batch check `runs\step2` (40 resumes vs baseline): exp_title +2, exp_start +2, exp_entries +1,
  exp_end +1, edu fields +1, nothing lower (company/skills -0 = rounding). Macro 64% → 64%.

## Step 2b: full MiniLM heading process (done)
- Before: MiniLM was only asked in hook (B) (styled exactly like known headings) and (C) (no heading
  at all in a column). Hook (A), every other bold / CAPS / "Label:" line, used the dictionary only, so an unusual
  heading in a normal resume never reached MiniLM.
- `cvparsing.split_sections` hook (A): regex → dictionary → head noun → MiniLM → content check.
  MiniLM is asked only when `_minilm_heading_ok` (clearly emphasised, 1-5 words, not a company / title /
  school / degree / place / the person's own name). Its answer counts only when strong (>= 0.75 with a
  margin) or confirmed by the lines below.
- Headings found by MiniLM / head noun do not vote on the column's dominant heading style (that vote
  had pushed out the real "Tools and Technologies" heading).
- `section_classifier.head_noun`: the last 1-3 words name the section ("Information Technology
  Professional Summary" → summary; MiniLM had said skills). Only strong (non-ambiguous) tails, never on entry
  lines, never on labels inside a job ("Roles and Projects:", "Key Result Areas").
- 40 real resumes (native, MiniLM on), before → after: 7 resumes changed, none lost anything.
  002b3c35 skills 16 → 31 (reference 33), 003010b1 +1 job, 001549ec +3 certifications,
  "Contact Address" / "Areas of Interests" / "SKILLS, EXCELLENT" found.
- Tests: +3 (one proves the old path missed "LEARNING JOURNEY" and the new one finds it).

## Steps 4-6 for education (done)
- `cvparsing` lexicons: degrees PGDM, PGDBM, PGDCA, MMS, BMS, BBM, BBI, BAF, BMM, BHM, MBBS, BDS, BAMS,
  BHMS, ITI, B/M/D.Pharm, SSLC, PUC (`DEGREE_ABBR_RX`); new `DEGREE_INDIAN_RX`: "B.com", "b-Tech",
  "m.sc", "10th / 12 th / 12 std", "Matriculation", "Higher / Senior Secondary"; levels in `_LEVELS` / `_LEVEL_ABBR`.
  Schools (`INSTITUTION_RX`): "Board" (capital B only), CBSE, ICSE, Vidyapith, (Maha)vidyalaya,
  Vidya Mandir, Shala, Institute typos, Chartered Accountants / ICAI / ICSI / ICWAI.
  Rejected on purpose: "intermediate" (a skill level), lowercase "board".
- `relations._repair_education`: degree left in the school field ("PGDM in HR" → PGDM + field HR,
  "XYZ University (b-Tech)" → b-Tech + XYZ University); field in brackets ("MMS (Finance)", "B. E. (IT)";
  not when the brackets repeat the degree: "(B.E)", "(BBM)", "(12th)"); rows with no degree, no school
  and no date removed ("Expected CTC", "Ms-Office [...]", "th"); start after end / missing degree / missing school
  → review; duplicates removed.
- 40 real resumes (native): 8 junk rows removed (one false removal, a misspelled "Instiute", fixed), 1 field found.
- Tests: +2. Suite: 157 passed, 3 known failures.

## Final cross-check (done)
- `cvparsing.line_records`: every line carries its `section` (from the regex / dictionary / MiniLM headings).
- `evidence.crosscheck`: every final value gets `checks` = rules (field check pass/fail), ner
  (agree / disagree / silent / not_run, labels per line via `evidence.ner_by_line`), section (agree /
  disagree / unknown), layout (agree / weak / disagree). Each agreement +0.05 confidence, disagreement -0.20,
  failed rule -0.30 → status `review` + `why`. `metadata.evidence.summary.conflicts`.

## Partial Docling+NER check `runs\step4` (40 resumes, code up to steps 4-6 only)
- vs baseline: exp_entries +6, exp_title +5, exp_start +8, exp_end +6, exp_location +2, edu +0..1;
  projects -6 (entries) / -2 (name): resume 004d3323 (reference: 0 projects) turned its duty list into 17 projects.
- Fixed in `relations._guard_projects`: mostly nameless, undated "projects" are merged into one
  flagged entry (17 → 1). A name is a sentence when it ends with "." / ";", has > 10 words, or starts with a
  past-tense verb ("Coordinated ..."). Present-tense names stay ("Reduce Idle Freight ..." is a real project).
- Tests: 160 passed, 3 known failures.

## UI (done)
- `ui/index.html` "Pipeline steps" tab: new step 6 "Linking and repair" (`metadata.relations`: changes with
  before / after / why / line + review list), new step 7 "Final cross-check" (`metadata.evidence`: per value page,
  line, method, confidence, the 4 votes rules / NER / section / layout in colour, status, why, original line;
  review rows highlighted). Final JSON is now step 8.
- Resume preview (left side, every tab): PDF / TXT in the browser's viewer, images as pictures, DOCX / DOC /
  RTF / ODT as the text the parser read (browsers cannot render Word). "Hide resume / Show resume" button,
  "Open in new tab" link; page width 1180 → 1680 px; one column under 1100 px. `renderPreview`, `showPreview`. Overview "About this result" has a "Checked" line
  (values, conflicts, fields to review, repairs). JS syntax checked with node.

## All models together (done)
- `.\run.bat ner` now = NER + MiniLM headings (`CV_SECTION_MINILM=on`) + BiLSTM line model (`CV_LINE_MODEL=on`
  when `models\line_tagger.pt` exists). The trained model (held-out): section acc 0.85 (rules 0.65), entry start F1
  0.77, roles title 0.74 / company 0.70 / date 0.80 / institution 0.80.
- `line_model.LineRefiner.refine` keeps `result["_line_preds"]`; `evidence._bilstm_check` = 5th vote (does the
  BiLSTM read the line as the same role / section?). UI step 7 has a BiLSTM column.
- The BiLSTM vote found a real bug at once (resume 001aeeb3): a narrow date column wraps "November" / "2022 -" /
  "May 2023", the rules took "November" as the job title. Fixed in `normalise_lines` (`_DATE_PIECE_RX`: wrapped
  date pieces in the same column are joined into one range). Conflicts on that resume 13 → 2.
- NER contribution (runs\step4, 40 resumes): filled 34 empty fields (skills 19, experience 7, education 6,
  activities 2), corrected 11 rule values (experience 8, education 3); ~2.3 s per resume. Kept on, optional:
  UI checkbox, `/parse?ner=0`, `batch_parse.py --no-ner`, `run.bat` without `ner`.
- Tests: 161 passed, 3 known failures.

## Whole-document checks (written 2026-12-17, NOT tested yet: user asked for no testing now)
- Part 1, sections by content: `section_classifier.content_vote` (MiniLM compares every line of a section with
  `CONTENT_PROTOTYPES`, lines vote) + `cvparsing.recheck_sections` (after `infer_other_roles`). A summary / other /
  skills / interests / activities / awards / contact section is MOVED to experience / education / projects / skills /
  certifications / languages only when MiniLM (>= 0.5 of the lines) AND the rules (`context_support` >= 0.5) agree,
  its own kind is weak (< 0.25) and the resume has no section of that kind yet; otherwise flagged.
  Logged in `section_detection` (method `content_minilm`, decision `moved_by_content` / `flagged`).
  Needs MiniLM (off in tests → no change).
- Part 2, `document_check.py` `check` (in `_refine` after relations, before evidence) → `metadata.document`:
  one company written two ways → fullest name (TCS = Tata Consultancy Services by initials); several current jobs;
  "6+ years of experience" vs `total_experience_years` (> 1.5 y apart); impossible years; empty headline → current /
  latest job title (`job_title_source = latest_experience`); a project / certification equal to a job. `CV_DOCCHECK=off`.
- Evidence marks document changes as method `layout`. UI step "6b Whole-resume check".
- To do when testing is allowed: pytest + unit tests for both parts, the 40-resume content check (was started, stopped).

## Existing line model (checked 2026-12-17)
- `line_model.py` = MiniLM + layout features → BiLSTM → per line: section, entry start, roles
  (title/company/date/degree/institution...). `line_train.py` trains it from Gemini JSON (offline teacher).
- Never trained: `models/` does not exist, so it currently does nothing.
- Decision (user): not used and not trained in this task. Pretrained NER + MiniLM only.

## Steps 4-6: relations.py (done, waiting for the final batch check)
- Line model is NOT used or trained (user decision 2026-12-17: pretrained models only). Step 7 dropped.
- New `relations.py`, run in `ResumeParser._refine` after NER, before evidence. Output `metadata.relations`
  = {changes [field, old, new, reason, line], review [field, reason], fields_changed}. `CV_RELATIONS=off` disables it.
  - Step 3 (NER per line): `ner_refiner.NERRefiner.refine` keeps its entities in internal `result["_ner_ents"]`.
    relations maps them to lines (no extra model run). A NER TITLE/COMPANY on a cell adds to its score.
  - Step 4 linking per experience entry: anchor line → header zone (2 up, 3 down, never bullets/sentences)
    + lines on the same row of the page (same page/height, other x) → candidates scored with
    `_title_score` / `_org_score` / NER label / dates / location.
    Repairs: date or "Till Date" stuck in title/company (removed, used as the dates; "Jan 2020 - Till Date"
    = current), title/company swap, missing title/company/dates from header or same row, roles under one
    company line inherit the company.
  - Step 5 guard: `is_sentence` / `_verb_led` (verb start but not a title: "Training Coordinator",
    "Lead Engineer", "Build Future Pvt Ltd" are safe). A sentence is never a title, company or
    project name. Label lines ("Tools : ...") and sentence pieces are never candidates. Schools are never companies.
    Title only a date / verb-led → replaced or emptied. Long title → kept + review flag.
  - Step 6 `_validate`: start after end, title = company, missing title/company → review. Exact
    duplicates (same title+company+start) merged.
- `cvparsing.normalise_lines`: bullet symbols "o" on their own lines (also several in a row) and
  "o<TAB>text" become the bullet of the text line (bug: 6 projects named "o").
- `evidence.py`: method `layout` for values relations changed.
- Real check (native, no NER, 40 resumes): 26 changes, all checked by eye, no wrong ones left after fixes.
- Tests: +10. Suite now: 155 passed, 3 known failures.

## Titles inside sentences + Word preview (2026-12-18)
- New `title_finder.py`, called from `relations.py`. "Currently working as English teacher in ABC School since ..."
  -> title "English Teacher" + company, the sentence goes to the bullets. No title on the header -> the one written in
  the description ("worked as / joined as / promoted to / designation:"). Titles without a known title word need NER or
  MiniLM. Titles are never guessed from duties. `CV_DESC_TITLE=off` disables it.
- Checked on real resumes (native, no NER), each parsed with the step off / on, changes read by eye; cut-off titles
  ("Manager Sales", "Project Manager & QA") and places taken as companies were found there and fixed (tests added).
  Not yet measured with Docling + NER or against the Gemini reference.
- New `docx_preview.py` + `/preview`: .docx shown as a web page in the UI (274 of 276 real files; the other 2 are
  damaged: "no item named 'NULL'", the native parser cannot read them either). .doc / .rtf / .odt still show text only.

## GLiNER + JobBERT for Experience (step 3 written 2026-12-18, NOT run or tested yet)
- Step 1 (`gliner_check.py`): 5 made-up paragraphs, real titles >= 0.83, wrong ones <= 0.35; a school came back as "location".
- Step 2 (`jobbert_check.py`): real titles 0.696-0.939, non-titles 0.626-0.742. They overlap, so JobBERT is one vote with
  two cutoffs (strong 0.80, weak 0.65), never the decision. Chosen on those 10 phrases: step 4 is the real check.
- `gliner_refiner.py` predicts after NER; `relations.refine` calls `apply` after its own rules (empty or failing values only).
  evidence.py: votes `gliner`, `jobbert` + `scores`. UI steps 5b / 5c. Settings in `model_config.json`.
- Not solved: a paragraph with several jobs stays one entry (flagged "several jobs may be merged").
- The app venv needs `requirements-gliner.txt` (transformers 5.27.1 -> 5.22.2).
- Step 4: the old `runs\baseline` is older than title_finder.py: make a new "before" run with the same code and no flags.

## Strict section check (2026-12-18)
- New `section_guard.py`, last step before evidence.py (UI step 6c): each section keeps only its own content; removed text is
  listed in `metadata.section_guard`. Doubtful rows stay and are flagged.
- Tried on the saved `runs\final` JSONs (160 resumes, checked against the Gemini reference). Not yet run in a full parse.

## Modified files
- cvparsing.py (line_records, _refine, split_sections hooks A+B, _minilm_heading_ok, normalise_lines), evidence.py (new),
  relations.py (new), ner_refiner.py (refine keeps _ner_ents), section_classifier.py (head_noun),
  section_headings.json,
  ui/index.html (steps 6-8, Checked line), tests/test_parser.py, PROGRESS.md (new)

## Known issues / notes
- Confidence is a heuristic, not calibrated. It is calibrated later against the smart_compare results.
- Bboxes are 0 for DOCX/plain text (no coordinates in those formats).
- "MBA (MARKETING & HUMAN RESOURCES)": degree found, but field_of_study inside brackets is not taken yet.
- "PROFILE SUMMARY" / "CAREER PROFILE" sometimes hold experience or skills (flagged for review, not moved).
