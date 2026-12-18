# Resume Parser

**Turns resumes (PDF, Word, scans) into clean, structured JSON, on your own machine and without an LLM.**

Drop in a resume and get the person's contact details, work history, education, skills, projects,
certifications and languages as JSON, together with a score, a career timeline and the source of
every value. The rules are tuned for Indian resumes as well as international ones.

![Overview of a parsed resume](docs/screenshots/overview.png)

*Screenshot from an earlier version, showing a public sample resume.*

## Features

- **Rules first.** Clear rules read the layout, headings, dates and tables. The core runs without any model.
- **Small local models help, they don't decide.** NER, GLiNER and JobBERT fill empty fields, or
  replace a value only when the text gives evidence for it, never on confidence alone.
- **Many file types.** PDF, DOCX, DOC, TXT, Markdown, RTF, ODT, HTML, and images or scanned PDFs through OCR.
- **Difficult layouts.** Two columns, sidebars, skill grids, and tables (merged cells, several pages).
- **You can check every value.** The result shows which page, line and method a value came from,
  how sure the parser is, and what a person should review.
- **Several ways to use it.** Web page, HTTP API, command line, Python library and batch script.

## Quick start (Windows)

You need Python 3.9 or newer. Python 3.10+ is recommended for the optional models.

```powershell
git clone https://github.com/vipul-space23/parsing-resume.git
cd parsing-resume
.\run.bat
```

The first start creates `venv`, installs the packages and opens http://localhost:8000.

| Command | What runs |
|---|---|
| `.\run.bat` | Rules only |
| `.\run.bat ner` | Rules + NER + MiniLM headings, and GLiNER + JobBERT if installed (recommended) |
| `.\run.bat ner docling` | The same, with Docling reading the file |

<details>
<summary>macOS / Linux</summary>

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

In the commands below, use `venv/bin/python` instead of `venv\Scripts\python.exe`.
</details>

**Scanned files** also need Tesseract: `winget install UB-Mannheim.TesseractOCR` on Windows, or
`apt-get install tesseract-ocr` on Linux.

## How it works

```
file
 → extract      Docling and/or pdfplumber, python-docx, Tesseract for scans
 → lines        reading order, columns, tables
 → sections     heading patterns → heading dictionary → MiniLM for unknown headings
 → entries      one block per job, degree or project
 → fields       title, company, dates, degree, school, skills ...
 → models       NER → GLiNER + JobBERT (optional)
 → checks       relations → whole-resume check → strict section check
 → evidence     page, method, confidence and review list for each value
 → JSON + insights
```

If an optional model is missing or fails, the parser adds a warning and continues with the rules.

## Optional models

| Model | Used for | Install |
|---|---|---|
| [Docling](https://github.com/docling-project/docling) | Page layout, tables, OCR | `requirements-docling.txt` |
| [oksomu/resume-ner](https://huggingface.co/oksomu/resume-ner) | Names, titles, companies, dates, skills | `requirements-ner.txt` |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Unknown section headings | comes with `requirements-gliner.txt` |
| [GLiNER medium v2.1](https://huggingface.co/urchade/gliner_medium-v2.1) | Title and company in the Experience section | `requirements-gliner.txt` |
| [JobBERT-v2](https://huggingface.co/TechWolf/JobBERT-v2) | Checks whether a phrase reads like a job title | `requirements-gliner.txt` |

Set up GLiNER and JobBERT once (the `models/` folder is not in git):

```powershell
venv\Scripts\python.exe -m pip install -r requirements-gliner.txt
venv\Scripts\hf.exe download urchade/gliner_medium-v2.1 --local-dir models\gliner_medium-v2.1
venv\Scripts\hf.exe download TechWolf/JobBERT-v2 --local-dir models\JobBERT-v2
```

JobBERT also needs the "Job Titles" list of the [O*NET database](https://www.onetcenter.org/database.html),
saved as `models\job_titles\job_titles.csv`. Thresholds and paths are in `model_config.json`.

Keep the versions in `requirements-gliner.txt`: newer `transformers` and `torch` releases don't work
with this GLiNER version.

## Usage

### Command line

```powershell
venv\Scripts\python.exe cvparsing.py resume.pdf                # writes resume.parsed.json
venv\Scripts\python.exe cvparsing.py folder_of_cvs -o out_dir  # a whole folder
venv\Scripts\python.exe cvparsing.py resume.pdf --stdout       # print the JSON
venv\Scripts\python.exe cvparsing.py resume.pdf --ner          # with the NER model
venv\Scripts\python.exe cvparsing.py resume.pdf --debug        # show lines and sections
```

### Python

```python
from cvparsing import parse_resume

data = parse_resume("resume.pdf")
print(data["basic_info"]["name"], len(data["experience"]))
```

### HTTP API

```powershell
curl.exe -F "file=@resume.pdf" http://localhost:8000/parse
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Web page |
| `POST /parse` | Form field `file` → JSON. `?ner=0` and `?gliner=0` skip a model, `?extractor=native\|docling\|auto` picks the reader |
| `POST /preview` | Shows a `.docx` file as a web page |
| `GET /health` | Status, and which models are loaded |
| `GET /docs` | Interactive API documentation |

Errors: `400` no file, `413` too large, `415` unsupported type, `422` unreadable or empty.

## Output

Shortened example with made-up data:

```json
{
  "user_id": "resume",
  "basic_info": {
    "name": "Asha Rao",
    "job_title": "Design Engineer",
    "contacts": {"email": "asha.rao@example.com"}
  },
  "experience": [
    {
      "title": "Design Engineer",
      "company": "Example Engineers Pvt. Ltd",
      "location": "Mumbai",
      "start_date": "2020-10",
      "end_date": null,
      "is_current": true,
      "bullets": ["Designed fire-fighting systems"]
    }
  ],
  "education": [
    {"degree": "B.Tech", "field_of_study": "Mechanical Engineering", "end_date": "2015"}
  ],
  "total_experience_years": 6.2,
  "metadata": {"warnings": []}
}
```

Other keys: `summary`, `skills`, `projects`, `certifications`, `languages`, `awards`, `publications`,
`volunteer`, `activities`, `interests`, `references`, `other_sections`. The API also adds `insights`.
Dates are `YYYY-MM`, or `YYYY` when the month is unknown.

## Accuracy

Measured on 160 real resumes on 17 December 2026 with Docling + NER, before GLiNER and JobBERT were
added. The reference was created with Gemini and **not checked by hand**, so it contains some
mistakes of its own.

| Field | Precision | Recall | F1 |
|---|---|---|---|
| Phone | 100.0% | 96.6% | 98.3% |
| Email | 96.8% | 95.0% | 95.9% |
| Name | 94.8% | 91.9% | 93.3% |
| Degree | 87.7% | 70.9% | 78.4% |
| School | 81.8% | 69.0% | 74.9% |
| Job start date | 87.6% | 72.6% | 79.4% |
| Job end date | 70.0% | 58.4% | 63.7% |
| Job title | 71.2% | 69.1% | 70.1% |
| Company | 66.3% | 57.9% | 61.8% |
| Skills | 56.0% | 72.6% | 63.2% |

Contact details are reliable. Work history and skills still need a human look, so don't use the
output for automatic decisions about candidates.

## Privacy

- **Parsing is local.** No resume text is sent to an online service with the settings above. The
  models are downloaded from Hugging Face.
- **The web page keeps results.** Each resume parsed there is also saved as JSON in `debug/`, with the
  person's details, for troubleshooting. Delete that folder whenever you like. A direct call to
  `/parse` saves nothing unless you add `?trace=1`.
- **The evaluation script is different.** `LLM_Eval/llm_generate.py` sends the resumes to Google Gemini
  to create reference data. Parsing never uses it.
- **There is no login.** Add your own protection before opening the service to a network.
- **Never commit real resumes.** `samples/` is for public templates only.

## Settings

Set these as environment variables before starting.

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8000` | Port used by `run.bat` |
| `MAX_UPLOAD_MB` | `10` | Largest upload |
| `CV_EXTRACTOR` | Docling if installed, else native | `native`, `docling` or `auto` |
| `CV_NER` | `off` | NER model (`run.bat ner` turns it on) |
| `CV_GLINER`, `CV_JOBBERT` | on with `run.bat ner` | `off` skips the model |
| `CV_SECTION_MINILM` | `auto` | MiniLM for unknown headings |
| `CV_RELATIONS`, `CV_DOCCHECK`, `CV_SECTION_GUARD`, `CV_EVIDENCE` | `on` | `off` skips that check |
| `TESSERACT_CMD` | found automatically | Full path to `tesseract` |

## Project structure

| Path | Purpose |
|---|---|
| `cvparsing.py` | Main parser and command line |
| `docling_extractor.py`, `layout_parser.py`, `resume_tables.py` | Reading files, layouts and tables |
| `section_classifier.py`, `section_headings.json` | Section headings |
| `company_rules.py`, `company_suffixes.json` | Company names, and jobs written as sentences |
| `ner_refiner.py`, `gliner_refiner.py`, `title_validator.py` | Optional models |
| `title_finder.py`, `relations.py` | Job titles inside text; linking title, company and dates |
| `document_check.py`, `section_guard.py`, `evidence.py` | Final checks, and the source of each value |
| `cv_insights.py` | Score, timeline and suggestions |
| `app.py`, `ui/`, `docx_preview.py` | API, web page and Word preview |
| `automation_json_script/`, `compare_ui/`, `LLM_Eval/` | Batch runs and accuracy comparison |
| `tests/` | Automated tests |

`llm_refiner.py`, `qwen_verifier.py` and `line_model.py` are experiments and are not needed for normal use.

## Tests

```powershell
venv\Scripts\python.exe -m pip install -r requirements-dev.txt
venv\Scripts\python.exe -m pytest -q tests
```

## Known limits

- Several jobs written in one paragraph can stay together as one entry (marked for review).
- Scans are less accurate, because font sizes and bold text are lost.
- The NER model is English only. Right-to-left scripts are not supported.
- Old `.doc` files need Apache Tika (Java). Converting them to `.docx` works better.

## Credits and licence

MIT, see [LICENSE](LICENSE). Based on [resume-parser](https://github.com/MenjliAymen/resume-parser) by MenjliAymen.

The models and data have their own licences. The job-title check uses the O\*NET® Database by the
U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The list was modified (cleaned and extended);
USDOL/ETA has not approved, endorsed or tested these changes. O\*NET® is a trademark of USDOL/ETA.
