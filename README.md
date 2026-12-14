# Resume Parser

**Turn any resume into structured data, statistics and improvement advice, entirely on your own machine.**

Drop in a PDF, Word file, text file or a scanned page. You get the person's profile, contact details,
work history, education, skills, languages and certifications as JSON, plus a completeness score, a
career timeline and a list of concrete suggestions.

**[Project page](https://menjliaymen.github.io/resume-parser/)** · **[Interactive preview](https://menjliaymen.github.io/resume-parser/demo.html)** (pre-parsed samples, no install)

![Overview of a parsed resume](docs/screenshots/overview.png)

## Highlights

- **Layout-aware parsing.** Fonts and positions are read from the file to find columns, sidebars,
  skill grids and section headers, so two-column and designed templates come out in the right order.
- **Rules first, small model second.** The rule-based core needs no model at all. An optional
  1.5B-parameter local model (Qwen2.5-1.5B-Instruct) corrects school, degree and field of study.
  Every answer must be copied word for word from the resume, so the model cannot invent content.
- **Insights.** A 15-point completeness checklist scored out of 100, years of experience, tenure,
  employment gaps (ignoring gaps spent studying), skills that are listed but never used in a
  position and vice versa, and how many bullet points are quantified.
- **Many inputs.** PDF, DOCX, TXT, Markdown, RTF, ODT, HTML, and scanned PDFs or images via
  Tesseract OCR. English and French headings and dates, with basic Spanish, German, Italian and
  Portuguese support.
- **Several ways to use it.** Web interface, HTTP API, command line, Python library, Docker.
- **Private by default.** Nothing leaves your machine unless you point the model at a remote API.

| Insights | Light theme | JSON |
|---|---|---|
| ![Insights tab](docs/screenshots/insights.png) | ![Overview, light theme](docs/screenshots/overview-light.png) | ![JSON tab](docs/screenshots/json.png) |

## Quick start

```
git clone https://github.com/MenjliAymen/resume-parser.git
cd resume-parser
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000 and drop a resume on the page. On Windows, `run.bat` does all of this
(`run.bat llm` also switches on the language model, `run.bat docling` installs the Docling
fallback). On macOS or Linux use `venv/bin/...`.

## How it works

1. **Extract** words with their font, size and position (pdfplumber, python-docx; Tesseract for scans).
   If Docling is installed it is tried as well for scans, resumes built from ruled tables and
   weak results, and the better of the two extractions is kept (see [Docling fallback](#docling-fallback)).
2. **Lay out** the page: find column gutters, fold label sidebars back next to their content, read
   skill grids column by column.
3. **Find sections** with a multilingual heading vocabulary, using the dominant header style to
   reject look-alikes.
4. **Split entries** by the repeating style of each entry's first line, by date anchors, or by
   structure for plain text.
5. **Read fields**: dates to ISO months, title vs. employer, degree level, institution, field, GPA,
   locations, skills by the resume's own categories.
6. **Refine** (optional) the hardest fields with the local model, checking every answer against the
   source text.
7. **Analyse** the result into statistics, a checklist score and suggestions (`cv_insights.py`).

## Results

Run over a public Kaggle dataset of 2,484 anonymised resumes (24 job categories) and a set of
designed templates:

| Measure | Result |
|---|---|
| Resumes processed without error | 2,483 of 2,484 (the other is a blank page) |
| Positions with a title / dates / bullet points | 96% / 94% / 97% |
| Education entries with an institution: rules only / with the model (240-resume sample) | 93% / 97% |
| Average time per resume: rules only / with the model on a laptop GPU | ~1.5 s / ~5.5 s |

These figures say a value was found, not that it is correct. Reading samples by hand, about nine in
ten positions and roughly five in six education entries (with the model) were fully right. There is
no labelled benchmark yet: treat the output as a draft for a person to review, not as the basis for
automatic decisions about candidates.

## Files

| File | Purpose |
|---|---|
| `cvparsing.py` | The parser. Usable as a library or from the command line. |
| `docling_extractor.py` | Optional Docling extraction, used as a fallback for scans and table resumes. |
| `ner_refiner.py` | Optional NER gap-filling with `oksomu/resume-ner` (ONNX, no LLM). |
| `llm_refiner.py` | Optional LLM refinement (local model or any OpenAI-compatible server). |
| `cv_insights.py` | Statistics, completeness score and suggestions computed from a parsed resume. |
| `app.py` | HTTP service (FastAPI): web interface, `/parse`, `/health`, `/docs`. |
| `ui/index.html` | The web interface (one self-contained file, no external assets). |
| `samples/` | Example resumes (public templates) used by the tests and the preview. |
| `run.bat` | Windows: start the service and open the browser. |
| `tests/test_parser.py` | Regression tests (49). |
| `docs/` | Project page, interactive preview and screenshots (GitHub Pages). |
| `Dockerfile` | Container image with Tesseract included. |

## Install

```
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Scanned PDFs and images also need the Tesseract engine:
`winget install UB-Mannheim.TesseractOCR` (Windows) or `apt-get install tesseract-ocr` (Linux).
If it is installed somewhere unusual, set `TESSERACT_CMD` to the full path of the executable.

## Command line

```
venv\Scripts\python.exe cvparsing.py resume.pdf                 # -> resume.parsed.json
venv\Scripts\python.exe cvparsing.py folder_of_cvs -o out_dir   # batch
venv\Scripts\python.exe cvparsing.py resume.pdf --stdout
venv\Scripts\python.exe cvparsing.py resume.pdf --debug         # show lines and sections
venv\Scripts\python.exe cvparsing.py resume.pdf --ner           # fill gaps with the NER model
venv\Scripts\python.exe cvparsing.py resume.pdf --llm           # with LLM refinement
venv\Scripts\python.exe cvparsing.py resume.pdf --extractor docling   # force Docling
```

## Library

```python
from cvparsing import parse_resume
data = parse_resume("resume.pdf")

# with the LLM refinement
from llm_refiner import LLMRefiner, LocalBackend
data = parse_resume("resume.pdf", refiner=LLMRefiner(LocalBackend()))
```

## Web interface and HTTP service

On Windows, double-click `run.bat` (add `llm` and/or `docling` as arguments), or:

```
venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000. The service is built with FastAPI; interactive API
documentation is at http://localhost:8000/docs.

- `GET /` – web interface: drop one or more resumes, read the result as a profile page or as
  JSON, copy or download it
- `GET /health` – status, parser version, active LLM
- `POST /parse` – multipart form with field `file`; returns the JSON. Add `?llm=0` to skip the
  LLM for one request, `?extractor=native|docling|auto` to choose the extraction.

```
curl -F "file=@resume.pdf" http://localhost:8000/parse
```

Errors: `400` no file, `413` too large, `415` unsupported type, `422` unreadable or empty file.

The service has no authentication and keeps nothing on disk (uploads are deleted after
parsing). Put it behind your own gateway or reverse proxy before exposing it to a network.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8000` | Port used by `python app.py` and the Docker image |
| `MAX_UPLOAD_MB` | `10` | Upload size limit |
| `CV_NER` | `off` | `on` loads the NER model at start-up (`run.bat ner` sets it) |
| `CV_NER_MODEL` | `oksomu/resume-ner` | Hugging Face repo id, or a local folder with `config.json`, `tokenizer.json`, `onnx/model.onnx` |
| `CV_NER_QUANTIZED` | `0` | `1` uses the int8 model (65 MB instead of 260 MB, slightly less exact) |
| `CV_NER_MIN_SCORE` | `0.80` | Minimum confidence for a span (skills always need 0.90) |
| `CV_LLM_BACKEND` | `off` | `off`, `local` or `api` |
| `CV_LLM_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Model id (local) or model name (api) |
| `CV_LLM_BASE_URL` | – | OpenAI-compatible base URL, e.g. `http://localhost:11434/v1` |
| `CV_LLM_API_KEY` | – | Bearer token for the api backend, if it needs one |
| `CV_LLM_DEVICE` | auto | `cuda` or `cpu` for the local backend |
| `TESSERACT_CMD` | auto | Path to `tesseract` if it is not on `PATH` |
| `CV_EXTRACTOR` | `auto` | `auto`, `native` or `docling` (see below) |
| `CV_DOCLING_OCR` | `1` | `0` stops Docling from running OCR on scanned pages |
| `CV_DOCLING_PRELOAD` | `0` | `1` loads the Docling models at start-up instead of on first use |

## Docling fallback

[Docling](https://github.com/docling-project/docling) runs a layout model, table-structure
recognition and OCR. It is optional: `pip install -r requirements-docling.txt` (adds PyTorch and
a few hundred MB of models, downloaded on first use; about 1–5 s per page on a CPU).

The native extraction stays first because it keeps fonts and positions, which the rules rely on.
With `CV_EXTRACTOR=auto` (the default) and Docling installed, a PDF or image is also read with
Docling when:

| Reason (`metadata.extraction.fallback_reason`) | When |
|---|---|
| `tables` | the PDF is built from ruled tables (cells with borders) |
| `scanned` | the PDF has no text layer and was read with Tesseract |
| `no_text_layer` | the PDF is a scan and Tesseract is not installed |
| `little_text` | the native extraction found very little text |
| `weak_result` | the native result has no experience and no education |

Both results are scored (entries, dates, sections, name, contacts, skills) and the better one is
kept; for `tables`, `scanned` and `little_text` Docling wins ties. `metadata.extraction` shows
which one was used and both scores. Docling table rows are passed to the rules one row per line
with the cells kept apart, the same way DOCX tables are read. DOCX files already have their
tables read cell by cell, so they only go through Docling with `CV_EXTRACTOR=docling`.

- `native` never uses Docling.
- `docling` always uses it (and falls back to the native result if it fails).

## The NER refinement

[`oksomu/resume-ner`](https://huggingface.co/oksomu/resume-ner) is a small DistilBERT model
(Apache-2.0) that tags words as NAME, EMAIL, PHONE, LOCATION, COMPANY, TITLE, DATE, DEGREE,
FIELD, INSTITUTION, SKILL, CERT or LANGUAGE. It runs with onnxruntime: no PyTorch, no language
model, about 0.1–1 s per resume on a CPU. Install with `pip install -r requirements-ner.txt`;
the model (about 260 MB) downloads on first use. Start with `run.bat ner`, `CV_NER=on` or `--ner`.

The rules stay in charge. NER only **fills fields the rules left empty** and never overwrites a
value they found:

- name, email, phone and location, from spans near the top of the resume;
- a missing job title or company, from that entry's own lines;
- a missing institution, degree or field of study;
- skills mentioned in the text but not listed (confidence 0.90 or more, pieces of longer
  capitalised phrases dropped), under the `Detected (NER)` skill category;
- certifications and languages, only when the rules found none.

Every value is a span cut out of the resume text. `metadata.ner` lists what was filled.
The model is English only and weaker on OCR text. `?ner=0` skips it for one API request.

## The LLM refinement

It is off by default. When on, the model is asked two narrow questions:

1. for each education entry: which words are the institution, the degree and the field;
2. for a job entry, only when the rules left the title or company empty: which is which.

Dates, sections, bullets, skills and contacts always come from the rules. Each answer is checked
against the entry's own text and discarded if it is not a literal copy, so the model cannot add
content that is not in the resume. If the model fails, the rule-based result is returned with a
warning in `metadata.warnings`.

- `local` runs the model on this machine with `transformers`
  (`pip install -r requirements-llm.txt`). The default model is about 3 GB and is downloaded on
  first use. Resumes stay on the machine.
- `api` sends the entry text to the server you configure. With a hosted provider this means
  personal data leaves your infrastructure; use a self-hosted server (Ollama, llama.cpp, vLLM) if
  that is not acceptable.

## Insights

`POST /parse` also returns an `insights` block, shown in the interface's Insights tab:

- **Completeness score** out of 100 from a 15-point checklist (contact details, summary, dated
  positions, bullet points, quantified results, skills, education, length). It measures whether
  the resume contains what recruiters and screening software look for, not the candidate.
- **Career**: years of experience, positions, employers, average and longest tenure, a timeline,
  and gaps of four months or more (gaps that fall during studies are marked as such).
- **Skills**: counts by category, which listed skills actually appear in the experience, and
  skills used in the experience but missing from the skills section.
- **Writing**: share of bullets with a number, share starting with an action word, length.
- **Suggestions**: one line of advice for each failed check.

From Python: `from cv_insights import analyze; analyze(parse_resume("resume.pdf"))`.

## Docker

```
docker build -t resume-parser .
docker run -p 8000:8000 resume-parser

# with the local model (CPU build of torch; mount a volume so the model is downloaded once)
docker build --build-arg WITH_LLM=1 -t resume-parser-llm .
docker run -p 8000:8000 -e CV_LLM_BACKEND=local -v cv_models:/models resume-parser-llm

# with the Docling fallback
docker build --build-arg WITH_DOCLING=1 -t resume-parser-docling .
docker run -p 8000:8000 -v cv_models:/models resume-parser-docling
```

## Tests

```
venv\Scripts\python.exe -m pip install -r requirements-dev.txt
venv\Scripts\python.exe -m pytest tests -q
```

## Output

Top-level keys: `basic_info` (name, job_title, contacts, location), `summary`, `skills`
(`flat`, `structured` by the resume's own categories, `categorized` by a built-in taxonomy),
`experience`, `education`, `projects`, `certifications`, `languages`, `awards`, `publications`,
`volunteer`, `activities`, `interests`, `references`, `other_sections`,
`total_experience_years`, `metadata` (sections found, warnings, LLM usage).

Dates are ISO strings (`2021-03` or `2021`); `is_current` marks open-ended ranges.

## Known limits

- Tuned mainly on English and French resumes; Spanish, German, Italian and Portuguese have
  header and date coverage only. Right-to-left scripts are not supported.
- Education entries typed as one unformatted line are the least reliable field without the LLM.
- Scanned documents lose bold and font-size information, so header and entry detection is
  weaker on them than on digital files.
- Legacy `.doc` files need Apache Tika (Java); convert them to `.docx` or PDF instead.

## Licence

MIT, see [LICENSE](LICENSE). The resumes in `samples/` are publicly available templates and
examples, included only to test and demonstrate the parser.
