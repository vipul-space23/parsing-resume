"""Regression tests: run with  venv\\Scripts\\python.exe -m pytest tests -q"""
import io
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# the rule regression tests check the native extraction; Docling tests pass extractor= explicitly
os.environ.setdefault("CV_EXTRACTOR", "native")
# no MiniLM download in tests: the heading tests install a fake encoder where they need one
os.environ.setdefault("CV_SECTION_MINILM", "off")

import cvparsing as cv  # noqa: E402
import cv_insights  # noqa: E402
import llm_refiner  # noqa: E402

PARSER = cv.ResumeParser()


# ----------------------------------------------------------------- building blocks
@pytest.mark.parametrize("text,start,end,current", [
    ("Jan 2023 - Present", "2023-01", None, True),
    ("Sep 2022-Dec 2024", "2022-09", "2024-12", False),
    ("(2020 -2023)", "2020", "2023", False),
    ("06/2016 - 02/2020", "2016-06", "2020-02", False),
    ("Since Jan 2025", "2025-01", None, True),
    ("Septembre 2020 - Décembre 2021", "2020-09", "2021-12", False),
    ("Depuis janvier 2022", "2022-01", None, True),
    ("2021 - heute", "2021", None, True),
    ("2010-11", "2010", "2011", False),
    # two-digit years after a month, hyphenated month-year, year-month ranges
    ("Jun'19-Jul'19", "2019-06", "2019-07", False),
    ("October'23 - Present", "2023-10", None, True),
    ("Jan '19 - Dec '20", "2019-01", "2020-12", False),
    ("Mar-19 to Feb-21", "2019-03", "2021-02", False),
    ("May'98 - Jun'02", "1998-05", "2002-06", False),
    ("Dec-2022 to Sep-2023", "2022-12", "2023-09", False),
    ("2022-12 to 2023-09", "2022-12", "2023-09", False),
    ("Worked from Jan-2020 till date", "2020-01", None, True),
])
def test_date_ranges(text, start, end, current):
    d = cv.find_dates(text)[0]
    assert (d.start_iso, d.end_iso, d.current) == (start, end, current)


def test_dates_ignore_phone_numbers_and_money():
    assert cv.find_dates("+216 71234567") == []
    assert cv.find_dates("saved $2000 per month") == []


@pytest.mark.parametrize("header,kind", [
    ("WORK EXPERIENCE", "experience"), ("Expériences professionnelles", "experience"),
    ("Education", "education"), ("FORMATION", "education"), ("Technical Skills", "skills"),
    ("Compétences", "skills"), ("Languages", "languages"), ("Programming Languages", "skills"),
    ("Honors & Awards", "awards"), ("Centres d'intérêt", "interests"), ("About Me", "summary"),
    ("Seminar and Courses", "certifications"), ("Berufserfahrung", "experience"),
    ("Senior Accountant", None), ("Project Management", None),
])
def test_heading_classification(header, kind):
    assert cv.classify_heading(header) == kind


def test_locations():
    assert cv.parse_location("Chapel Hill, NC")["region"] == "NC"
    assert cv.parse_location("Borj Cedria, Tunisia")["country"] == "Tunisia"
    assert cv.parse_location("Stripe, San Francisco, CA") is None
    assert cv.parse_location("Python, Pandas") is None


def test_degrees():
    assert cv.find_degree("B.S. Computer Science")[2] == "bachelor"
    assert cv.find_degree("Diplôme national d'ingénieur en informatique")[2] == "master"
    assert cv.find_degree("Baccalauréat Mathématiques")[2] == "high_school"
    assert cv.find_degree("Boston, MA") is None


# ----------------------------------------------------------------- whole resumes (text)
EN = """JOHN A. SMITH
Senior Software Engineer
San Francisco, CA | john.smith@gmail.com | +1 (415) 555-0199 | linkedin.com/in/johnasmith

EXPERIENCE

Stripe, San Francisco, CA
Senior Software Engineer                                         Mar 2020 - Present
- Designed a ledger reconciliation service in Go and Kafka
- Mentored 4 junior engineers

Acme Analytics Inc.
Software Engineer, 06/2016 - 02/2020
- Built ETL pipelines with Airflow and Spark

EDUCATION

University of California, Berkeley
M.S. in Computer Science, 2014 - 2016
GPA: 3.9/4.0

SKILLS
Languages: Python, Go, Java, SQL
Infrastructure: AWS, Kubernetes, Docker

LANGUAGES
English (Native), Hindi (Fluent)
"""


def test_english_text_resume():
    r = PARSER.parse_text(EN)
    b = r["basic_info"]
    assert b["name"] == "John A. Smith"
    assert b["job_title"] == "Senior Software Engineer"
    assert b["contacts"]["email"] == ["john.smith@gmail.com"]
    assert b["contacts"]["linkedin"].endswith("linkedin.com/in/johnasmith")
    assert b["location"]["city"] == "San Francisco"
    jobs = [(e["title"], e["company"], e["start_date"], e["end_date"]) for e in r["experience"]]
    assert jobs == [("Senior Software Engineer", "Stripe", "2020-03", None),
                    ("Software Engineer", "Acme Analytics Inc.", "2016-06", "2020-02")]
    assert len(r["experience"][0]["bullets"]) == 2
    edu = r["education"][0]
    assert (edu["institution"], edu["degree_level"], edu["field_of_study"], edu["gpa"]) == (
        "University of California, Berkeley", "master", "Computer Science", "3.9/4.0")
    assert r["skills"]["structured"]["Infrastructure"] == ["AWS", "Kubernetes", "Docker"]
    assert r["languages"] == [{"language": "English", "proficiency": "Native"},
                              {"language": "Hindi", "proficiency": "Fluent"}]


def test_french_text_resume():
    r = PARSER.parse_text("""Amira BEN SALAH
Ingénieure en informatique
Tunis, Tunisie
Email : amira.bensalah@outlook.fr

EXPÉRIENCES PROFESSIONNELLES

Depuis janvier 2022 : Ingénieure Développement Full Stack - Vermeg, Tunis
• Conception de microservices avec Spring Boot

Septembre 2020 - Décembre 2021 : Développeuse Web - Sofrecom Tunisie
• Développement d'une application en React

FORMATION

2017 - 2020 : Diplôme national d'ingénieur en informatique
École Nationale d'Ingénieurs de Tunis (ENIT)

LANGUES
Arabe : langue maternelle
Français : courant
""")
    assert r["basic_info"]["name"] == "Amira BEN SALAH"
    assert [(e["title"], e["company"], e["is_current"]) for e in r["experience"]] == [
        ("Ingénieure Développement Full Stack", "Vermeg", True),
        ("Développeuse Web", "Sofrecom Tunisie", False)]
    assert r["education"][0]["institution"].startswith("École Nationale")
    assert r["education"][0]["field_of_study"] == "informatique"
    assert [l["language"] for l in r["languages"]] == ["Arabe", "Français"]


def test_too_short_input_is_rejected():
    with pytest.raises(ValueError):
        PARSER.parse_text("hi")


# ----------------------------------------------------------------- sample PDFs
SAMPLES = {
    "data-engineer-resume-example.pdf": ("Alan Susa", 3, 1, "Consumer Reports"),
    "data-scientist-resume-example.pdf": ("Kandace Loudor", 3, 1, "Grubhub"),
    "machine-learning-resume-example.pdf": ("Atticus Hawthorn", 3, 1, "Hulu"),
    "Modern Minimalist CV Resume.pdf": ("Isabel Schumacher", 2, 2, "Fauget studio"),
    "Science and Engineering Resume in White Black Simple Style.pdf":
        ("Samira Alcaraz", 2, 2, "The Innovation Lab"),
    "senior-data-scientist-resume-example.pdf": ("Terrence Coleman", 3, 2, "Best Buy"),
    "Revised-Technical-Resume-Template-Spring-2025-2.pdf":
        ("Ada Lovelace", 3, 1, "UNC-Chapel Hill Department of Computer Science"),
    "Black and White Simple Infographic Resume.pdf": ("Daniel Gallego", 2, 2, "Morcelle Program"),
    "Black and White Minimalist Accountant Resume.pdf": ("Sebastian Bennett", 2, 2, "Salford & Co."),
}


@pytest.mark.parametrize("filename", sorted(SAMPLES))
def test_sample_pdf(filename):
    path = ROOT / "samples" / filename
    if not path.exists():
        path = ROOT / filename
    if not path.exists():
        pytest.skip("sample not present")
    name, n_exp, n_edu, first_company = SAMPLES[filename]
    r = PARSER.parse(str(path))
    assert r["basic_info"]["name"] == name
    assert len(r["experience"]) == n_exp
    assert len(r["education"]) == n_edu
    assert r["experience"][0]["company"] == first_company
    assert all(e["start_date"] for e in r["experience"])
    assert all("_raw" not in e for e in r["experience"] + r["education"])
    json.dumps(r)                                   # the result must be JSON-serialisable


# ----------------------------------------------------------------- LLM refiner (no model needed)
class FakeBackend:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def chat(self, messages, max_tokens=120):
        return self.reply


FLAT = """ACCOUNTANT
Experience
Accountant
01/2015 to Current Company Name | City , State
Reconciled accounts for twelve subsidiaries and prepared the monthly statements.
Education
Master of Science : Electronics Engineering Instituto Tecnologico de Monterrey campus Monterrey (ITESM) | City , State , Mexico
"""


def test_refiner_applies_grounded_answers():
    reply = json.dumps({"institution": "Instituto Tecnologico de Monterrey",
                        "degree": "Master of Science", "field_of_study": "Electronics Engineering"})
    r = cv.ResumeParser(llm_refiner.LLMRefiner(FakeBackend(reply))).parse_text(FLAT)
    edu = r["education"][0]
    assert edu["institution"] == "Instituto Tecnologico de Monterrey"
    assert edu["field_of_study"] == "Electronics Engineering"
    assert r["metadata"]["llm"]["calls"] >= 1


def test_refiner_rejects_invented_values():
    base = PARSER.parse_text(FLAT)["education"][0]
    reply = json.dumps({"institution": "Harvard University", "degree": "PhD",
                        "field_of_study": "Astrophysics"})
    r = cv.ResumeParser(llm_refiner.LLMRefiner(FakeBackend(reply))).parse_text(FLAT)
    assert r["education"][0]["institution"] == base["institution"]
    assert r["education"][0]["field_of_study"] == base["field_of_study"]
    assert r["metadata"]["llm"]["fields_changed"] == 0


def test_refiner_failure_keeps_rule_based_result():
    class Broken:
        name = "broken"

        def chat(self, messages, max_tokens=120):
            raise RuntimeError("model down")

    r = cv.ResumeParser(llm_refiner.LLMRefiner(Broken())).parse_text(FLAT)
    assert r["education"] and any("llm refinement failed" in w for w in r["metadata"]["warnings"])


# ----------------------------------------------------------------- insights
def test_insights_on_text_resume():
    import datetime
    ins = cv_insights.analyze(PARSER.parse_text(EN), today=datetime.date(2026, 1, 15))
    assert 0 <= ins["score"]["value"] <= 100
    failed = {c["id"] for c in ins["score"]["checks"] if not c["passed"]}
    assert "summary" in failed and "email" not in failed and "experience" not in failed
    career = ins["career"]
    assert career["positions"] == 2 and career["companies"] == 2
    assert career["current_role"]["title"] == "Senior Software Engineer"
    assert career["gaps"] == []                       # Feb 2020 -> Mar 2020 is continuous
    assert ins["bullets"]["total"] == 3 and ins["bullets"]["action_start_pct"] == 100
    assert ins["education"]["highest_level"] == "master"
    assert any(s["skill"] == "Go" for s in ins["skills"]["used_in_experience"])
    assert ins["suggestions"]


def test_insights_flag_gaps_but_not_study_periods():
    import datetime
    base = {"basic_info": {"contacts": {}}, "skills": {"flat": []}, "metadata": {},
            "experience": [
                {"title": "A", "company": "X", "start_date": "2015-01", "end_date": "2016-12", "bullets": []},
                {"title": "B", "company": "Y", "start_date": "2019-01", "end_date": "2020-06", "bullets": []},
                {"title": "C", "company": "Z", "start_date": "2022-01", "end_date": None, "is_current": True,
                 "bullets": []}],
            "education": [{"start_date": "2017-01", "end_date": "2018-12", "degree_level": "master"}]}
    gaps = cv_insights.analyze(base, today=datetime.date(2026, 1, 1))["career"]["gaps"]
    assert [(g["from"], g["to"], g["during_education"]) for g in gaps] == [
        ("2017-01", "2018-12", True), ("2020-07", "2021-12", False)]


def test_insights_survive_an_empty_resume():
    ins = cv_insights.analyze({"basic_info": {"contacts": {}}, "skills": {"flat": []}, "metadata": {}})
    assert ins["score"]["value"] < 30 and ins["career"]["timeline"] == []


# ----------------------------------------------------------------- Docling fallback (no model needed)
import docling_extractor as dx  # noqa: E402


class _Label:
    def __init__(self, value):
        self.value = value


class _Cell:
    def __init__(self, text):
        self.text = text


class _Item:
    def __init__(self, label, text="", rows=None):
        self.label = _Label(label)
        self.text = text
        self.prov = []
        if rows is not None:
            self.data = type("D", (), {"grid": [[_Cell(c) for c in r] for r in rows]})()


class _DDoc:
    def __init__(self, items):
        self.items, self.pages = items, {1: None}

    def iterate_items(self):
        return [(i, 0) for i in self.items]


TABLE_DOC = _DDoc([
    _Item("title", "Priya Sharma"),
    _Item("text", "priya.sharma@example.com | +91 98765 43210"),
    _Item("section_header", "Experience"),
    _Item("table", rows=[["Period", "Company", "Role"],
                         ["Jan 2021 - Present", "Infosys", "Senior Software Engineer"],
                         ["Jun 2018 - Dec 2020", "Wipro", "Software Engineer"]]),
    _Item("section_header", "Education"),
    _Item("table", rows=[["2014 - 2018", "Pune University", "Bachelor of Engineering : Computer Science"]]),
    _Item("section_header", "Skills"),
    _Item("list_item", "• Python, FastAPI, SQL"),
    _Item("page_footer", "1"),
])


def test_docling_text_keeps_table_rows_and_headings():
    text = dx.docling_to_text(TABLE_DOC)
    assert "# Experience" in text and "- Python, FastAPI, SQL" in text
    assert "Jan 2021 - Present\tInfosys\tSenior Software Engineer" in text
    lines = cv.lines_from_text(text)
    row = next(l for l in lines if "Infosys" in l.text)
    assert row.cells == ["Jan 2021 - Present", "Infosys", "Senior Software Engineer"]


def test_docling_layout_table_is_read_by_column():
    long = "Led the migration of the billing platform to event-driven services. " * 4
    out = dx._table_text([["Skills", long], ["Python", "More text"]])
    assert out == ["Skills", "Python", "", long, "More text", ""]


def test_docling_document_parses_into_entries():
    doc = cv.Document(cv.lines_from_text(dx.docling_to_text(TABLE_DOC)), [], False,
                      {"backend": "docling"})
    r = PARSER.parse_document(doc)
    assert r["basic_info"]["name"] == "Priya Sharma"
    assert len(r["experience"]) == 2 and r["education"]


def _fake_docling(monkeypatch, ddoc):
    def fake_extract(path, links=None):
        return cv.Document(cv.lines_from_text(dx.docling_to_text(ddoc)), list(links or []), False,
                           {"backend": "docling", "pages": 1, "columns_per_page": []})
    monkeypatch.setattr(dx, "available", lambda: True)
    monkeypatch.setattr(dx, "extract", fake_extract)


def _a_sample():
    path = ROOT / "samples" / "data-engineer-resume-example.pdf"
    if not path.exists():
        pytest.skip("sample not present")
    return str(path)


def test_auto_keeps_native_when_no_reason(monkeypatch):
    _fake_docling(monkeypatch, TABLE_DOC)
    monkeypatch.setattr(dx, "pdf_has_tables", lambda path, max_pages=4: False)
    r = cv.ResumeParser(extractor="auto").parse(_a_sample())
    assert r["metadata"]["extraction"]["used"] == "native"
    assert r["metadata"]["extraction"]["fallback_reason"] is None
    assert r["basic_info"]["name"] == "Alan Susa"


def test_auto_compares_with_docling_on_tables(monkeypatch):
    _fake_docling(monkeypatch, TABLE_DOC)
    monkeypatch.setattr(dx, "pdf_has_tables", lambda path, max_pages=4: True)
    r = cv.ResumeParser(extractor="auto").parse(_a_sample())
    ext = r["metadata"]["extraction"]
    assert ext["fallback_reason"] == "tables"
    assert set(ext["scores"]) == {"native", "docling"}
    # the real resume has more structure than the tiny fake Docling document
    assert ext["used"] == "native" and r["basic_info"]["name"] == "Alan Susa"


def test_forced_docling_and_native(monkeypatch):
    monkeypatch.setenv("CV_CROSSCHECK", "off")          # pure Docling, no native comparison
    _fake_docling(monkeypatch, TABLE_DOC)
    r = cv.ResumeParser(extractor="docling").parse(_a_sample())
    assert r["metadata"]["extraction"]["used"] == "docling"
    assert r["basic_info"]["name"] == "Priya Sharma"
    assert all("_raw" not in e for e in r["experience"] + r["education"])
    r = cv.ResumeParser().parse(_a_sample(), extractor="native")
    assert r["metadata"]["extraction"]["used"] == "native"


def test_education_table_with_header_row():
    text = ("Rahul Patil\nrahul@example.com\n\n# Education\n"
            "Standers\tUniversity\tYear\n"
            "T.Y.B.B.A.\tPune University\t2012\n"
            "H.S.C.\tMaharashtra Board\t2009\n"
            "S.S.C.\tMaharashtra Board\t2007\n")
    edu = PARSER.parse_text(text)["education"]
    assert [(e["degree"], e["institution"], e["end_date"]) for e in edu] == [
        ("T.Y.B.B.A.", "Pune University", "2012"),
        ("H.S.C.", "Maharashtra Board", "2009"),
        ("S.S.C.", "Maharashtra Board", "2007"),
    ]
    assert edu[0]["degree_level"] == "bachelor" and edu[1]["degree_level"] == "high_school"
    assert all(e["field_of_study"] is None and not e["details"] for e in edu)


def test_docling_primary_without_entries_compares_native(monkeypatch):
    class Empty:
        def iterate_items(self):
            return iter([])
    _fake_docling(monkeypatch, Empty())
    r = cv.ResumeParser(extractor="docling").parse(_a_sample())
    ext = r["metadata"]["extraction"]
    assert ext["fallback_reason"] == "weak_docling"
    assert ext["used"] == "native" and r["basic_info"]["name"] == "Alan Susa"


def test_docling_primary_failure_uses_native(monkeypatch):
    monkeypatch.setattr(dx, "available", lambda: True)

    def broken(path, links=None):
        raise RuntimeError("models missing")
    monkeypatch.setattr(dx, "extract", broken)
    r = cv.ResumeParser(extractor="docling").parse(_a_sample())
    ext = r["metadata"]["extraction"]
    assert ext["used"] == "native" and ext["fallback_reason"] == "docling_failed"


def test_default_mode_is_docling_when_installed(monkeypatch):
    monkeypatch.delenv("CV_EXTRACTOR", raising=False)
    monkeypatch.setattr(dx, "available", lambda: True)
    assert dx.mode() == "docling"
    monkeypatch.setattr(dx, "available", lambda: False)
    assert dx.mode() == "native"


def test_docling_failure_keeps_native(monkeypatch):
    monkeypatch.setattr(dx, "available", lambda: True)
    monkeypatch.setattr(dx, "pdf_has_tables", lambda path, max_pages=4: True)

    def broken(path, links=None):
        raise RuntimeError("models missing")
    monkeypatch.setattr(dx, "extract", broken)
    r = cv.ResumeParser(extractor="auto").parse(_a_sample())
    assert r["metadata"]["extraction"]["used"] == "native"
    assert "models missing" in r["metadata"]["extraction"]["docling_error"]


def test_unknown_extractor_is_rejected():
    with pytest.raises(ValueError):
        PARSER.parse(_a_sample(), extractor="magic")


# ----------------------------------------------------------------- HTTP service (FastAPI)
@pytest.fixture(scope="module")
def client():
    import os
    from fastapi.testclient import TestClient
    os.environ["CV_LLM_BACKEND"] = "off"
    import app as service
    with TestClient(service.app) as c:
        yield c


def test_web_interface_is_served(client):
    resp = client.get("/")
    assert resp.status_code == 200 and b"Resume Parser" in resp.content


def test_api_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm"] is None
    assert body["extractor"] in ("auto", "native", "docling") and "docling" in body


def test_api_parse_text_upload(client):
    resp = client.post("/parse", files={"file": ("cv.txt", io.BytesIO(EN.encode("utf-8")), "text/plain")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["basic_info"]["name"] == "John A. Smith"
    assert body["insights"]["score"]["checks"] and body["insights"]["career"]["positions"] == 2
    assert body["metadata"]["extraction"]["used"] == "native"


def test_api_parse_pdf_with_extractor_param(client):
    with open(_a_sample(), "rb") as f:
        resp = client.post("/parse?extractor=native", files={"file": ("cv.pdf", f, "application/pdf")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["basic_info"]["name"] == "Alan Susa" and body["metadata"]["source"] == "cv.pdf"


def test_api_rejects_bad_requests(client):
    assert client.post("/parse").status_code == 400
    bad = client.post("/parse", files={"file": ("cv.exe", io.BytesIO(b"x"))})
    assert bad.status_code == 415
    empty = client.post("/parse", files={"file": ("cv.txt", io.BytesIO(b"hi"))})
    assert empty.status_code == 422
    wrong = client.post("/parse?extractor=magic", files={"file": ("cv.txt", io.BytesIO(b"hi"))})
    assert wrong.status_code == 400


def test_api_rejects_large_upload(client, monkeypatch):
    import app as service
    monkeypatch.setattr(service, "MAX_BYTES", 10)
    resp = client.post("/parse", files={"file": ("cv.txt", io.BytesIO(b"x" * 100))})
    assert resp.status_code == 413


# ----------------------------------------------------------------- NER refiner (no model download)
import ner_refiner  # noqa: E402


class FakeNER:
    """Stands in for NERModel: tags the given phrases wherever they occur."""
    name = "fake-ner"

    def __init__(self, tags):
        self.tags = tags                       # [(label, phrase, score)]

    def entities(self, text):
        out = []
        for label, phrase, score in self.tags:
            i = text.find(phrase)
            if i >= 0:
                out.append({"label": label, "text": phrase, "start": i, "end": i + len(phrase),
                            "score": score})
        return sorted(out, key=lambda e: e["start"])


@pytest.mark.parametrize("raw,clean", [
    ("Pandas,", "Pandas"), ("Flask)", "Flask"), ("(MySQL", "MySQL"), ("B.S.", "B.S."),
    ("C++", "C++"), ("Python.", "Python"), ("NoSQL (MongoDB)", "NoSQL (MongoDB)"),
])
def test_ner_clean_span(raw, clean):
    assert ner_refiner._clean_span(raw) == clean


def test_ner_part_of_phrase():
    t = "Customer Segmentation\nSkilled in React.js, Node.js\nWine Quality Prediction: x"
    assert ner_refiner._part_of_phrase(t, 0, 8)                       # Customer
    i = t.index("React.js")
    assert not ner_refiner._part_of_phrase(t, i, i + 8)
    i = t.index("Quality Prediction")
    assert ner_refiner._part_of_phrase(t, i, i + 18)                  # after "Wine"


def test_ner_only_fills_gaps():
    text = "Quantum Widgets, Data Engineer, Dagster, Snowflake"
    tags = [("COMPANY", "Totally Different Co", 0.99), ("SKILL", "Dagster", 0.99),
            ("SKILL", "Snowflake", 0.5), ("NAME", "Jane Roe", 0.99)]
    fake = FakeNER(tags)
    result = PARSER.parse_text(EN)
    result["_text"] = "Jane Roe\n" + text
    result["experience"][0]["_raw"] = "Totally Different Co"
    before = (result["basic_info"]["name"], result["experience"][0]["company"])
    ner_refiner.NERRefiner(fake).refine(result)
    # values the rules found are never overwritten
    assert (result["basic_info"]["name"], result["experience"][0]["company"]) == before
    assert "Dagster" in result["skills"]["flat"]                       # new, confident
    assert "Snowflake" not in result["skills"]["flat"]                 # below 0.90
    assert result["metadata"]["ner"]["model"] == "fake-ner"


def test_ner_fills_missing_company_and_school():
    result = PARSER.parse_text(EN)
    result["_text"] = ""
    job, school = result["experience"][0], result["education"][0]
    job["company"], job["_raw"] = None, "Engineer at Acme Robotics"
    school["institution"], school["_raw"] = None, "BSc Physics, Lakeside University"
    fake = FakeNER([("COMPANY", "Acme Robotics", 0.97), ("INSTITUTION", "Lakeside University", 0.95)])
    ner_refiner.NERRefiner(fake).refine(result)
    assert job["company"] == "Acme Robotics" and school["institution"] == "Lakeside University"
    assert "experience[0].company" in result["metadata"]["ner"]["fields_filled"]


def _mini(**over):
    """A small rule-based result to compare against fake NER predictions."""
    r = {"basic_info": {"name": "Asha Verma", "job_title": None,
                        "contacts": {"email": ["asha@example.com"], "phone": ["+91 98765 43210"]},
                        "location": {"raw": "Pune, India", "city": "Pune"}},
         "experience": [{"title": "Developer", "company": "Infosys", "location": None,
                         "date_range": "Jan 2020 - Mar 2022", "start_date": "2020-01",
                         "end_date": "2022-03", "is_current": False,
                         "_raw": "Software Developer | Infosys | Jan 2020 - Mar 2022"}],
         "education": [], "skills": {"flat": ["Python"], "structured": {}},
         "certifications": [], "languages": [], "metadata": {"warnings": []},
         "_text": "Asha Verma\nasha@example.com\nSoftware Developer | Infosys"}
    r.update(over)
    return r


def _rec(result, field):
    return next(r for r in result["metadata"]["ner"]["comparison"] if r["field"] == field)


def test_ner_fuller_title_replaces_rule_title():
    r = _mini()
    ner_refiner.NERRefiner(FakeNER([("TITLE", "Software Developer", 0.93),
                                    ("COMPANY", "Infosys", 0.95)])).refine(r)
    job = r["experience"][0]
    assert (job["title"], job["company"]) == ("Software Developer", "Infosys")
    t = _rec(r, "experience[0].title")
    assert (t["rule"], t["ner"], t["selected"], t["status"], t["source"]) == \
        ("Developer", "Software Developer", "Software Developer", "disagree", "ner")
    assert t["ner_confidence"] == 0.93 and "fuller form" in t["reason"]
    assert t["evidence"]["original"] == "Software Developer"
    assert _rec(r, "experience[0].company")["status"] == "agree"
    assert "experience[0].title" in r["metadata"]["ner"]["fields_changed"]


def test_ner_company_that_is_a_place_is_rejected_or_replaced():
    r = _mini()
    r["experience"][0].update(company="Pune", _raw="Developer | Pune | Tata Consultancy Services")
    ner_refiner.NERRefiner(FakeNER([("COMPANY", "Tata Consultancy Services", 0.9)])).refine(r)
    assert r["experience"][0]["company"] == "Tata Consultancy Services"
    assert "is a place" in _rec(r, "experience[0].company")["reason"]

    r = _mini()                                          # NER calls a city the company
    r["experience"][0]["_raw"] = "Developer | Infosys | Pune"
    ner_refiner.NERRefiner(FakeNER([("COMPANY", "Pune", 0.99)])).refine(r)
    assert r["experience"][0]["company"] == "Infosys"
    assert "NER value rejected" in _rec(r, "experience[0].company")["reason"]


def test_ner_title_that_is_a_responsibility_is_rejected():
    r = _mini()
    r["experience"][0].update(title=None, _raw="Infosys\nManaged a team of five engineers.")
    ner_refiner.NERRefiner(FakeNER([("TITLE", "Managed a team of five engineers", 0.97)])).refine(r)
    rec = _rec(r, "experience[0].title")
    assert r["experience"][0]["title"] is None
    assert (rec["status"], rec["source"]) == ("ner_only", "none") and "responsibility" in rec["reason"]


def test_ner_different_valid_values_keep_rule_and_flag_review():
    r = _mini()
    r["experience"][0]["_raw"] = "Developer | Infosys | Wipro Technologies Ltd"
    ner_refiner.NERRefiner(FakeNER([("COMPANY", "Wipro Technologies Ltd", 0.97)])).refine(r)
    rec = _rec(r, "experience[0].company")
    assert r["experience"][0]["company"] == "Infosys"                # confidence alone never wins
    assert rec["status"] == "disagree" and rec["review"]
    assert "experience[0].company" in r["metadata"]["ner"]["review"]


def test_ner_dates_fill_and_validate():
    r = _mini()
    r["experience"][0].update(date_range=None, start_date=None, end_date=None,
                              _raw="Developer | Infosys | Jan 2020 - Mar 2022")
    ner_refiner.NERRefiner(FakeNER([("DATE", "Jan 2020 - Mar 2022", 0.95)])).refine(r)
    job = r["experience"][0]
    assert (job["start_date"], job["end_date"]) == ("2020-01", "2022-03")
    assert _rec(r, "experience[0].dates")["source"] == "ner"

    r = _mini()                                                     # same dates: agreement
    ner_refiner.NERRefiner(FakeNER([("DATE", "Jan 2020 - Mar 2022", 0.95)])).refine(r)
    assert _rec(r, "experience[0].dates")["status"] == "agree"


def test_ner_skills_validated_and_rules_kept():
    r = _mini(_text="Python, Kubernetes and management\nmanagement")
    ner_refiner.NERRefiner(FakeNER([("SKILL", "Kubernetes", 0.95), ("SKILL", "management", 0.99),
                                    ("SKILL", "Python", 0.99)])).refine(r)
    rec = _rec(r, "skills")
    assert r["skills"]["flat"] == ["Python", "Kubernetes"]
    assert rec["agreed"] == ["Python"] and rec["added"] == ["Kubernetes"]
    assert [x["skill"] for x in rec["rejected"]] == ["management"]
    assert "skills (+1)" in r["metadata"]["ner"]["fields_filled"]


def test_ner_contacts_keep_rule_regex_values():
    r = _mini(_text="Asha Verma\nother@example.com")
    ner_refiner.NERRefiner(FakeNER([("EMAIL", "other@example.com", 0.99)])).refine(r)
    rec = _rec(r, "contacts.email")
    assert r["basic_info"]["contacts"]["email"] == ["asha@example.com"]
    assert rec["status"] == "disagree" and rec["review"]


def test_ner_comparison_records_and_cleanup():
    fake = FakeNER([("NAME", "JOHN A. SMITH", 0.99), ("COMPANY", "Stripe", 0.96),
                    ("TITLE", "Senior Software Engineer", 0.95), ("SKILL", "Kafka", 0.99)])
    r = cv.ResumeParser(ner_refiner.NERRefiner(fake)).parse_text(EN)
    meta = r["metadata"]["ner"]
    assert "_text" not in r and "_lines" not in r
    assert all("_raw" not in e for e in r["experience"] + r["education"])
    for rec in meta["comparison"]:
        assert {"field", "rule", "ner", "ner_confidence", "selected", "status", "reason",
                "review"} <= set(rec)
        assert rec["status"] in ("agree", "disagree", "rule_only", "ner_only")
    assert {"label", "text", "start", "end", "score"} <= set(meta["predictions"][0])
    assert set(meta["agreement"]) == {"agree", "disagree", "rule_only", "ner_only"}


def test_ner_failure_keeps_rule_based_result():
    class Broken:
        name = "broken"

        def entities(self, text):
            raise RuntimeError("model down")

    r = cv.ResumeParser(ner_refiner.NERRefiner(Broken())).parse_text(FLAT)
    assert r["education"] and "_text" not in r
    assert any("ner refinement failed" in w for w in r["metadata"]["warnings"])


@pytest.mark.parametrize("text,raw", [
    ("Nashville, TN =", "Nashville, TN"), ("Chicago, IL +", "Chicago, IL"),
    ("South Georgia, GA »", "South Georgia, GA"),
])
def test_location_ignores_ocr_icon_symbols(text, raw):
    assert cv.parse_location(text)["raw"] == raw


def test_ocr_icon_symbol_does_not_become_company():
    t = ("JOHN DOE\njohn@example.com\n\nEXPERIENCE\n"
         "L3harris Technologies, Inc. - Linux System Administrator\nNashville, TN =\n"
         "March 2018 to December 2020\n- Managed RHEL servers\n")
    job = cv.ResumeParser().parse_text(t)["experience"][0]
    assert (job["title"], job["company"], job["location"]) == (
        "Linux System Administrator", "L3harris Technologies, Inc.", "Nashville, TN")


def test_user_id_comes_from_file_name():
    doc = cv.Document(cv.lines_from_text("JOHN DOE\njohn@example.com\n"), [], False,
                      {"backend": "text", "pages": None, "columns_per_page": [],
                       "source": "EMP-1042.pdf"})
    assert cv.ResumeParser().parse_document(doc)["user_id"] == "EMP-1042"
    assert cv.ResumeParser().parse_text("JOHN DOE\n")["user_id"] is None


def test_ner_splits_undecided_header_and_rejects_place_as_company():
    result = PARSER.parse_text(EN)
    result["_text"] = ""
    job = result["experience"][0]
    job.update(title="Cook County Sheriff - Correctional Officer", company=None,
               location="Chicago, IL",
               _raw="Cook County Sheriff - Correctional Officer\nChicago, IL")
    fake = FakeNER([("TITLE", "Correctional Officer", 0.98), ("COMPANY", "Chicago", 0.86)])
    ner_refiner.NERRefiner(fake).refine(result)
    assert (job["title"], job["company"]) == ("Correctional Officer", "Cook County Sheriff")


# ----------------------------------------------------------------- Indian resume layouts
def test_key_value_experience_blocks():
    text = """Ravi Kumar
ravi@example.com

CAREER PROFILE
Company Name : Oxford Global Service
Period: - November 2012 to February 2014.
Designation: - Office Administration cum Computer Operator.
Company Name : Kedia Hospital.
Period: - May 2015 to November 2016.
Designation: - Back Office
Company name : First Flight Courier Pvt. Ltd.
Period :- March 2017 to Dec 2017
Designation :- Receptionist cum Admin Executive
"""
    exp = PARSER.parse_text(text)["experience"]
    assert [(e["company"], e["title"], e["start_date"], e["end_date"]) for e in exp] == [
        ("Oxford Global Service", "Office Administration cum Computer Operator", "2012-11", "2014-02"),
        ("Kedia Hospital", "Back Office", "2015-05", "2016-11"),
        ("First Flight Courier Pvt. Ltd", "Receptionist cum Admin Executive", "2017-03", "2017-12"),
    ]


def test_organizational_experience_heading():
    assert cv.classify_heading("Organizational Experience") == "experience"
    assert cv.classify_heading("Organisational Experience") == "experience"


def test_key_responsibilities_label_stays_inside_the_job():
    sections = [cv.Section("experience", "Work Experience", [cv.Line("x")], 0),
                cv.Section("other", "Key Responsibilities", [cv.Line("y")], 0),
                cv.Section("other", "Roles & Responsibilities", [cv.Line("z")], 0)]
    cv.infer_other_roles(sections)
    assert [l.flat for l in sections[0].lines] == ["x", "y", "z"]
    assert not sections[1].lines and not sections[2].lines


@pytest.mark.parametrize("title,company,want", [
    ("Mumbai as Deputy Manager", "HDFC Bank", ("Deputy Manager", "HDFC Bank", "Mumbai")),
    ("in Tata AIG as Researcher", None, ("Researcher", "Tata AIG", None)),
    ("Worked as Sales Executive", None, ("Sales Executive", None, None)),
    ("Senior Manager", "Acme", ("Senior Manager", "Acme", None)),
])
def test_role_after_as(title, company, want):
    assert cv._split_as_title(title, company, None)[:3] == want


# ----------------------------------------------------------------- line model (MiniLM + BiLSTM)
import line_model as lm  # noqa: E402
import line_train as lt  # noqa: E402

LINE_TEXT = """Asha Verma
asha.verma@example.com | +91 98765 43210
EXPERIENCE
Data Analyst
Acme Analytics Pvt Ltd | Jan 2021 - Present
- Built weekly sales dashboards in Power BI
EDUCATION
B.Tech in Computer Science
Pune University | 2016 - 2020
SKILLS
Python, SQL, Power BI
"""


def _line_doc():
    res = PARSER.parse_document(cv.Document(cv.lines_from_text(LINE_TEXT)), refine=False)
    return res, res["_lines"]


def test_line_records_follow_the_text_lines():
    res, doc = _line_doc()
    assert [r["text"] for r in doc["lines"]] == res["_text"].split("\n")
    assert "_lines" not in PARSER.parse_text(LINE_TEXT)          # internal, removed by _refine


def test_line_features_shape_and_range():
    _, doc = _line_doc()
    f = lm.line_features(doc)
    assert f.shape == (len(doc["lines"]), len(lm.FEATURES))
    assert f.min() >= 0.0 and f.max() <= 1.0
    head = lm.FEATURES.index("head_experience")
    exp_line = [lm.line_text(r) for r in doc["lines"]].index("EXPERIENCE")
    assert f[exp_line, head] == 1.0


def test_auto_label_from_reference():
    _, doc = _line_doc()
    gold = {"basic_info": {"name": "Asha Verma", "contacts": {"email": ["asha.verma@example.com"]}},
            "experience": [{"title": "Data Analyst", "company": "Acme Analytics Pvt Ltd",
                            "date_range": "Jan 2021 - Present",
                            "bullets": ["Built weekly sales dashboards in Power BI"]}],
            "education": [{"institution": "Pune University", "degree": "B.Tech",
                           "field_of_study": "Computer Science", "date_range": "2016 - 2020"}],
            "skills": {"flat": ["Python", "SQL", "Power BI"]}}
    sec, starts, roles, stats = lt.auto_label(doc["lines"], gold)
    lab = {lm.line_text(r): (lm.SECTIONS[s], b, {lm.ROLES[k] for k in range(len(lm.ROLES)) if ro[k]})
           for r, s, b, ro in zip(doc["lines"], sec, starts, roles)}
    assert lab["Asha Verma"][0] == "header" and "name" in lab["Asha Verma"][2]
    assert lab["EXPERIENCE"] == ("experience", 0.0, {"heading"})
    assert lab["Data Analyst"][:2] == ("experience", 1.0) and "title" in lab["Data Analyst"][2]
    assert {"company", "date"} <= lab["Acme Analytics Pvt Ltd Jan 2021 - Present"][2]
    assert lab["B.Tech in Computer Science"][:2] == ("education", 1.0)
    assert lab["Python, SQL, Power BI"][0] == "skills"
    assert stats["entries_found"] == {"experience": 1, "education": 1, "projects": 0}


class FakeLineModel:
    """Stands in for LineModel: labels lines from a {text: (section, start, roles)} table."""
    name = "fake-line"

    def __init__(self, table):
        self.table = table

    def predict(self, doc):
        out = []
        for r in doc["lines"]:
            sec, start, roles = self.table.get(lm.line_text(r), ("other", 0.0, ()))
            out.append({"section": sec, "section_p": 0.95, "start_p": start,
                        "roles": {k: (0.9 if k in roles else 0.05) for k in lm.ROLES}})
        return out


def test_line_refiner_builds_experience_the_rules_missed():
    res, _ = _line_doc()
    res["experience"], res["skills"] = [], {"flat": [], "structured": {}}
    table = {"Data Analyst": ("experience", 0.9, ("title",)),
             "Acme Analytics Pvt Ltd Jan 2021 - Present": ("experience", 0.1, ("company", "date")),
             "Built weekly sales dashboards in Power BI": ("experience", 0.1, ("bullet",)),
             "Python, SQL, Power BI": ("skills", 0.1, ("skill",))}
    lm.LineRefiner(FakeLineModel(table)).refine(res)
    (e,) = res["experience"]
    assert (e["title"], e["company"], e["start_date"], e["is_current"]) == \
        ("Data Analyst", "Acme Analytics Pvt Ltd", "2021-01", True)
    assert e["bullets"] == ["Built weekly sales dashboards in Power BI"]
    assert res["skills"]["flat"] == ["Python", "SQL", "Power BI"]
    assert "experience (+1)" in res["metadata"]["line_model"]["fields_filled"]


def test_line_refiner_never_overwrites_rules():
    res, _ = _line_doc()
    before = json.dumps({k: res[k] for k in ("experience", "education", "skills")}, default=str)
    table = {"Data Analyst": ("experience", 0.9, ("company",))}
    lm.LineRefiner(FakeLineModel(table)).refine(res)
    assert json.dumps({k: res[k] for k in ("experience", "education", "skills")}, default=str) == before


def test_line_net_forward_shapes():
    torch = pytest.importorskip("torch")
    net = lm.build_net(384, len(lm.FEATURES), hidden=16)
    sec, st, ro = net(torch.zeros(2, 7, 384), torch.zeros(2, 7, len(lm.FEATURES)), torch.tensor([7, 4]))
    assert sec.shape == (2, 7, len(lm.SECTIONS)) and st.shape == (2, 7) and ro.shape == (2, 7, len(lm.ROLES))


# ----------------------------------------------------------------- heading dictionary / MiniLM / context
import section_classifier as sc  # noqa: E402

JOURNEY = """RAVI KUMAR
ravi.kumar@example.com

MY PROFESSIONAL JOURNEY
TATVA Technologies Pvt Ltd
AI Engineer                         Nov 2024 - Present
- Developed CCTV surveillance systems with YOLO

LEARNING HISTORY
B.Tech in Computer Science, Pune University      2019 - 2023
"""


def _lines(text):
    return cv.lines_from_text(text)


def test_dictionary_heading_finds_sections_the_regex_misses():
    r = PARSER.parse_text(JOURNEY)
    assert r["experience"] and (r["experience"][0]["company"] or "").lower().startswith("tatva")
    assert r["education"] and r["education"][0]["institution"]
    recs = {x["normalized"]: x for x in r["metadata"]["section_detection"]}
    j = recs["my professional journey"]
    assert (j["section"], j["method"], j["decision"]) == ("experience", "dictionary_exact", "assigned")
    assert j["context_support"] > 0


def test_fuzzy_heading_handles_spelling_slips_only():
    below = _lines("Infosys Ltd\nSoftware Engineer   Jan 2020 - Mar 2022")
    rec = sc.classify("PROFESIONAL EXPERIANCE", below, use_semantic=False)
    assert (rec["section"], rec["method"]) == ("experience", "dictionary_fuzzy")
    rec = sc.classify("Personal Statement Of Faith Here", below, use_semantic=False)
    assert rec["section"] is None                          # a different phrase is not a typo


def test_ambiguous_heading_needs_the_content_to_agree():
    jobs = _lines("Infosys Ltd\nSoftware Engineer   Jan 2020 - Mar 2022\nTCS Ltd\nAnalyst  2018 - 2019")
    rec = sc.classify("TRAINING", jobs, use_semantic=False)
    assert rec["section"] is None and rec["decision"] == "unknown"
    certs = _lines("AWS Certified Solutions Architect - Udemy course\nAzure Fundamentals certification")
    rec = sc.classify("TRAINING", certs, use_semantic=False)
    assert rec["section"] == "certifications" and rec["decision"] == "assigned"


def test_exact_heading_with_contradicting_content_is_flagged_not_moved():
    jobs = _lines("Infosys Ltd\nSoftware Engineer   Jan 2020 - Mar 2022\nTCS Ltd\nAnalyst  2018 - 2019")
    rec = sc.classify("Interests", jobs, use_semantic=False)
    assert rec["section"] == "interests" and rec["review"]


def test_responsibilities_label_is_never_a_section():
    assert sc.classify("Key Responsibilities", [], use_semantic=False)["section"] is None
    assert sc.classify("Roles and Responsibilities", [], use_semantic=False)["section"] is None


class FakeEncoder:
    """Stands in for MiniLM: one axis per section, from a few keywords."""
    AXES = {"experience": "experience work employment career job journey professional path",
            "education": "education academic school study learning qualification",
            "skills": "skills competencies expertise toolbox abilities strengths"}

    def encode(self, texts):
        import zlib
        import numpy as np
        out = []
        for t in texts:
            toks = set(t.lower().split())
            keys = np.array([float(len(toks & set(w.split()))) for w in self.AXES.values()])
            # every text also gets its own random direction, so unrelated texts are not similar
            noise = np.random.RandomState(zlib.crc32(t.encode())).randn(256) * 0.02
            v = np.concatenate([keys, noise]).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)


def test_minilm_matches_unseen_headings_with_context():
    sc.set_semantic(sc.SemanticMatcher(sc.get_dictionary(), FakeEncoder()))
    try:
        jobs = _lines("Infosys Ltd\nSoftware Engineer   Jan 2020 - Mar 2022")
        rec = sc.classify("Where My Work Took Me", jobs)
        assert (rec["section"], rec["method"]) == ("experience", "minilm")
        rec = sc.classify("What I Bring", _lines("Hard work and honesty"))
        assert rec["section"] is None                  # nothing similar enough: unknown
    finally:
        sc.set_semantic(None)


# ----------------------------------------------------------------- language dictionary (languages.json)
def _langs(text):
    return [(x["language"], x["proficiency"]) for x in cv.parse_languages(cv.lines_from_text(text))]


def test_language_dictionary_adds_indian_and_world_languages():
    assert _langs("English, Hindi, Marathi, Konkani, Odia, Tulu, Bhojpuri") == [
        ("English", None), ("Hindi", None), ("Marathi", None), ("Konkani", None),
        ("Odia", None), ("Tulu", None), ("Bhojpuri", None)]
    assert {"konkani", "swahili", "sinhala"} <= cv.LANGUAGE_NAMES


def test_multi_word_language_names():
    assert _langs("American Sign Language (Fluent), Bahasa Indonesia - Basic") == [
        ("American Sign Language", "Fluent"), ("Bahasa Indonesia", "Basic")]


def test_language_levels_written_after_the_name():
    assert _langs("Hindi - Read, Write, Speak\nMarathi (Speak only)") == [
        ("Hindi", "Read, Write, Speak"), ("Marathi", "Speak only")]


def test_unknown_name_is_not_a_language_because_of_a_level_word():
    assert _langs("Communication (Good), English (Fluent)") == [("English", "Fluent")]


def test_language_names_written_in_other_languages():
    assert _langs("Deutsch (Muttersprache), Englisch - sehr gut, Français, Inglés, Čeština") == [
        ("Deutsch", "Muttersprache"), ("Englisch", "sehr gut"), ("Français", None),
        ("Inglés", None), ("Čeština", None)]


# ---------------------------------------------------------------------------
# resume_tables: structure-preserving table reading
# ---------------------------------------------------------------------------
import resume_tables as rt  # noqa: E402


def _tbl(rows):
    return rt.classify(rt.from_rows(rows))


def _fields(t):
    return [r["fields"] for r in t.records]


def test_table_header_synonyms_education_grid():
    t = _tbl([["Qualification", "Board / University", "Year of Passing", "Percentage (%)"],
              ["B.E. (Computer)", "Pune University", "2018", "72.4%"],
              ["HSC", "Maharashtra Board", "2014", "81%"]])
    assert (t.kind, t.section) == ("grid", "education")
    assert _fields(t)[1] == {"degree": "HSC", "institution": "Maharashtra Board", "year": "2014",
                             "score": "81%"}


def test_table_company_name_is_not_a_header():
    # "Wipro Technologies" contains the header word "technologies" but is a value
    t = _tbl([["Company", "Designation", "Duration"],
              ["Infosys Ltd", "Senior Software Engineer", "Jan 2021 - Present"],
              ["Wipro Technologies", "Software Engineer", "Jun 2018 - Dec 2020"]])
    assert (t.kind, t.section) == ("grid", "experience")
    assert [f["company"] for f in _fields(t)] == ["Infosys Ltd", "Wipro Technologies"]


def test_table_key_value_repeated_label_starts_next_record():
    t = _tbl([["Company", "ABC Pvt Ltd"], ["Role", "Engineer"], ["Duration", "Jan 2020 - Mar 2022"],
              ["Responsibilities", "Built APIs\nWrote tests"],
              ["Company", "XYZ Ltd"], ["Role", "Intern"], ["Duration", "2019"]])
    assert (t.kind, t.section, len(t.records)) == ("kv", "experience", 2)
    assert _fields(t)[0]["description"] == "Built APIs\nWrote tests"      # multi-line cell kept whole
    assert _fields(t)[1] == {"company": "XYZ Ltd", "title": "Intern", "dates": "2019"}


def test_table_inline_key_value_cells():
    t = _tbl([["Company: ABC Corp", "Role: Developer"], ["Duration: 2019 - 2021", "Location: Mumbai"]])
    assert t.kind == "kv"
    assert _fields(t) == [{"company": "ABC Corp", "title": "Developer", "dates": "2019 - 2021",
                           "location": "Mumbai"}]


def test_table_without_header_inferred_from_content():
    t = _tbl([["B.Tech Computer Science", "VIT University", "2016 - 2020", "8.4 CGPA"],
              ["Class XII", "DAV Public School", "2016", "91%"]])
    assert (t.kind, t.section) == ("headerless", "education")
    assert t.columns == {0: "degree", 1: "institution", 2: "year", 3: "score"}
    t = _tbl([["Tata Consultancy Services", "Software Engineer", "2019 - 2022"],
              ["Accenture Solutions Pvt Ltd", "Analyst", "2017 - 2019"]])
    assert (t.kind, t.section) == ("headerless", "experience")
    assert _fields(t)[1]["title"] == "Analyst"


def test_table_merged_cell_belongs_to_every_row():
    c = rt.Cell
    t = rt.classify(rt.Table([c(0, 0, "Degree"), c(0, 1, "University"), c(0, 2, "Year"),
                              c(1, 0, "M.Tech"), c(1, 1, "IIT Bombay", row_span=2), c(1, 2, "2020"),
                              c(2, 0, "B.Tech"), c(2, 2, "2018")], 3, 3))
    assert [f["institution"] for f in _fields(t)] == ["IIT Bombay", "IIT Bombay"]


def test_table_two_header_rows_from_to():
    t = _tbl([["Organization", "Duration", ""], ["", "From", "To"],
              ["ABC Ltd", "Jan 2019", "Mar 2021"], ["XYZ Corp", "Apr 2021", "Present"]])
    e = rt.experience_entry(t.records[0])
    assert (e["company"], e["start_date"], e["end_date"]) == ("ABC Ltd", "2019-01", "2021-03")


def test_table_row_without_key_continues_record():
    t = _tbl([["Company", "Role", "Responsibilities"],
              ["ABC Ltd", "Developer", "Built APIs"],
              ["", "", "Wrote tests"],
              ["XYZ Ltd", "Tester", "Manual testing"]])
    assert len(t.records) == 2
    assert t.records[0]["fields"]["description"] == "Built APIs\nWrote tests"


def test_table_title_row_and_plain_tables():
    t = _tbl([["EDUCATION", "", ""], ["Degree", "Institute", "Year"], ["MBA", "Symbiosis Institute", "2022"]])
    assert (t.title, t.section, len(t.records)) == ("EDUCATION", "education", 1)
    assert _tbl([["Python", "Expert"], ["Java", "Intermediate"]]).kind == "plain"


def test_table_continued_on_next_page_is_joined():
    a = rt.from_rows([["Company", "Designation", "Duration"],
                      ["Infosys Ltd", "Engineer", "2019 - 2021"]], page=1, source="pdfplumber")
    b = rt.from_rows([["Wipro Ltd", "Analyst", "2017 - 2019"]], page=2, source="pdfplumber")
    b.text_before = 0                          # nothing between the two tables
    out = rt.merge_continued([a, b])
    assert len(out) == 1 and [p for p, _ in out[0].parts] == [1, 2]
    assert [r["fields"]["company"] for r in out[0].records] == ["Infosys Ltd", "Wipro Ltd"]
    # text in between (another job's heading): two separate tables
    b2 = rt.from_rows([["Wipro Ltd", "Analyst", "2017 - 2019"]], page=2, source="pdfplumber")
    b2.text_before = 3
    a2 = rt.from_rows([["Company", "Designation", "Duration"],
                       ["Infosys Ltd", "Engineer", "2019 - 2021"]], page=1, source="pdfplumber")
    assert len(rt.merge_continued([a2, b2])) == 2


def test_table_sources_disagreement_is_flagged():
    a = rt.from_rows([["Degree", "Year"], ["MBA", "2020"]], source="docling")
    b = rt.from_rows([["Degree", "Year"], ["MBA", "2021"]], source="pdfplumber")
    rt.compare_sources([a], [b])
    assert a.disagreements == [{"row": 1, "col": 1, "docling": "2020", "pdfplumber": "2021"}]


class _DCell:
    def __init__(self, r, c, text, rs=1, cs=1, header=False):
        self.start_row_offset_idx, self.end_row_offset_idx = r, r + rs
        self.start_col_offset_idx, self.end_col_offset_idx = c, c + cs
        self.text, self.column_header, self.bbox = text, header, None


def test_table_from_docling_cells_keeps_spans():
    cells = [_DCell(0, 0, "Degree", header=True), _DCell(0, 1, "University", header=True),
             _DCell(0, 2, "Year", header=True),
             _DCell(1, 0, "M.Tech"), _DCell(1, 1, "IIT Bombay", rs=2), _DCell(1, 2, "2020"),
             _DCell(2, 0, "B.Tech"), _DCell(2, 2, "2018")]
    item = type("I", (), {"data": type("D", (), {"table_cells": cells, "num_rows": 3, "num_cols": 3})(),
                          "prov": []})()
    t = rt.classify(rt.from_docling(item, 1))
    assert t.kind == "grid" and t.cells[4].row_span == 2
    assert [f["institution"] for f in _fields(t)] == ["IIT Bombay", "IIT Bombay"]


def _docx_with_tables(path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("SNEHAL PATIL")
    d.add_paragraph("snehal.patil@example.com | +91 90110 22334")

    def table(rows):
        t = d.add_table(rows=len(rows), cols=len(rows[0]))
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                t.cell(i, j).text = v
    d.add_heading("Education", 2)
    table([["Qualification", "Institute", "Year", "CGPA / %"],
           ["MCA", "MIT College", "2020", "8.2 CGPA"],
           ["B.Sc (Computer Science)", "Fergusson College", "2017", "71%"]])
    d.add_heading("Professional Experience", 2)
    table([["Company", "Infosys Limited"], ["Role", "Senior Systems Engineer"],
           ["Duration", "Aug 2020 - Present"], ["Location", "Pune"],
           ["Responsibilities", "Developed REST APIs\nWrote unit tests"]])
    d.add_paragraph("")
    table([["Company", "Persistent Systems"], ["Role", "Intern"], ["Duration", "Jan 2020 - Jun 2020"],
           ["Location", "Nagpur"], ["Responsibilities", "Built an internal dashboard"]])
    d.save(path)
    return str(path)


def test_docx_tables_parse_into_separate_records(tmp_path):
    r = PARSER.parse(_docx_with_tables(tmp_path / "t.docx"))
    exp = [(e["company"], e["title"], e["location"], e["start_date"]) for e in r["experience"]]
    assert exp == [("Infosys Limited", "Senior Systems Engineer", "Pune", "2020-08"),
                   ("Persistent Systems", "Intern", "Nagpur", "2020-01")]
    assert r["experience"][0]["bullets"] == ["Developed REST APIs", "Wrote unit tests"]
    edu = [(e["degree"], e["field_of_study"], e["institution"], e["gpa"]) for e in r["education"]]
    assert edu == [("MCA", None, "MIT College", "8.2 CGPA"),
                   ("B.Sc", "Computer Science", "Fergusson College", "71%")]
    assert [t["kind"] for t in r["metadata"]["tables"]] == ["grid", "kv", "kv"]


def test_tables_off_keeps_old_reading(tmp_path, monkeypatch):
    monkeypatch.setenv("CV_TABLES", "off")
    r = PARSER.parse(_docx_with_tables(tmp_path / "t.docx"))
    assert r["metadata"]["tables"] == []


def test_name_under_a_heading_found_by_email():
    # Docling can put the name under the first heading, after a stray skills line
    text = ("MS OFFICE, EXCEL. STRONG DECISION-MAKING SKILLS\n# SUMMARY\n# Priya Kulkarni\n"
            "kulkarnipriya25@example.com 9876543210\nHSC from Maharashtra Board in 2016 with 48%.\n"
            "# EXPERIENCE\nTelecaller, ABC Insurance  Jan 2018 - Dec 2018\n")
    r = PARSER.parse_text(text)
    assert r["basic_info"]["name"] == "Priya Kulkarni"


def test_name_fallback_needs_the_email():
    text = ("MS OFFICE, EXCEL.\n# SUMMARY\n# Project Manager\nsomeone123@example.com\n"
            "# EXPERIENCE\nManager, ABC Ltd  Jan 2018 - Dec 2018\n")
    assert PARSER.parse_text(text)["basic_info"]["name"] is None


def test_phone_on_the_email_line_inside_a_section():
    text = ("Priya Kulkarni\n# SUMMARY\nkulkarnipriya25@example.com 9930186253\n"
            "# EXPERIENCE\nTelecaller, ABC Insurance  Jan 2018 - Dec 2018\n")
    assert PARSER.parse_text(text)["basic_info"]["contacts"]["phone"]


def test_name_from_a_name_label_line():
    text = ("MS OFFICE, EXCEL.\n# EXPERIENCE\nTelecaller, ABC Insurance  Jan 2018 - Dec 2018\n"
            "# PERSONAL DETAILS\nName : Priya Kulkarni\nNationality : Indian\n")
    assert PARSER.parse_text(text)["basic_info"]["name"] == "Priya Kulkarni"


def test_docling_name_heading_becomes_a_normal_line():
    lines = cv.lines_from_text("# SUMMARY\n# Priya Kulkarni\nkulkarnipriya25@example.com")
    cv._unhead_names(lines)
    assert [l.heading for l in lines] == [True, False, False]


def test_cross_fill_fills_only_empty_fields():
    best = PARSER.parse_text("Priya Kulkarni\npriya@example.com\n# EDUCATION\nB.Sc, Pune University 2017\n")
    other = PARSER.parse_text("Someone Else\npriya@example.com 9930186253\n# EXPERIENCE\n"
                              "Telecaller, ABC Insurance  Jan 2018 - Dec 2018\n")
    filled = cv._cross_fill(best, other)
    assert best["basic_info"]["name"] == "Priya Kulkarni"          # never overwritten
    assert "experience" in filled and best["experience"]
    assert "contacts.phone" in filled


def test_ner_pick_prefers_a_valid_name_over_a_confident_skill():
    import ner_refiner as nr
    ents = [{"label": "NAME", "text": "MS OFFICE", "start": 0, "end": 9, "score": 0.90},
            {"label": "NAME", "text": "Shweta Honmurgi", "start": 40, "end": 55, "score": 0.70}]
    assert nr.NERRefiner._pick(ents, "NAME", None, 5)["text"] == "Shweta Honmurgi"


# ----------------------------------------------------------------- evidence layer (evidence.py)
_EVID_TEXT = """Jane Roe
jane.roe@example.com | +1 555 010 2030

EXPERIENCE
Senior Engineer | Acme Corp | Jan 2020 - Present
- Built the billing platform used by 2M customers.
Engineer | Acme Corp | Jun 2016 - Dec 2019
- Maintained internal tools.

EDUCATION
B.Sc. in Computer Science, State University, 2016
"""


def test_evidence_locates_entry_fields_in_order():
    r = PARSER.parse_text(_EVID_TEXT)
    ev = r["metadata"]["evidence"]
    by = {f["field"]: f for f in ev["fields"]}
    assert r["experience"][0]["company"] == r["experience"][1]["company"]
    # the same company twice maps to each job's own line, not the first one twice
    assert by["experience[0].company"]["line"] < by["experience[1].company"]["line"]
    assert by["experience[1].title"]["status"] == "located"
    assert by["experience[0].date_range"]["original"].startswith("Senior Engineer")
    assert by["basic_info.contacts.email[0]"]["status"] == "located"
    assert all(0 < f["confidence"] <= 1 for f in ev["fields"])
    assert all(f["method"] in ("rules", "table", "ner", "layout") for f in ev["fields"])
    assert "_lines" not in r and "_text" not in r


def test_evidence_flags_values_not_in_the_text():
    import evidence
    res = {"_lines": {"lines": [{"text": "Acme Corp", "page": 1}]}, "basic_info": {},
           "experience": [{"title": "Invented Title", "company": "Acme Corp"}]}
    by = {f["field"]: f for f in evidence.build(res)["fields"]}
    assert by["experience[0].company"]["status"] == "located"
    assert by["experience[0].title"]["status"] == "not_found"
    assert by["experience[0].title"]["confidence"] < by["experience[0].company"]["confidence"]


def test_evidence_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("CV_EVIDENCE", "off")
    assert "evidence" not in PARSER.parse_text(_EVID_TEXT)["metadata"]


# ----------------------------------------------------------------- step 2: false headings
def test_degree_line_in_caps_is_not_a_section_heading():
    text = """RAHUL SHARMA
rahul.sharma@example.com | 9876543210

EDUCATION
MBA (MARKETING & HUMAN RESOURCES)
Pune University, 2018

EXPERIENCE
Sales Manager | Tata Motors | Jan 2019 - Present
- Managed dealer network.
"""
    r = PARSER.parse_text(text)
    assert not any("MBA" in str(s) for s in r["other_sections"] or [])
    assert any("MBA" in (e.get("degree") or "") for e in r["education"])


def test_new_dictionary_headings():
    import section_classifier as sc
    for h, kind in (("Assignments Handled", "experience"), ("Software Known", "skills"),
                    ("Personal Dossier", "contact")):
        assert sc.classify(h, [], use_semantic=False)["section"] == kind


# ----------------------------------------------------------------- step 4-6: relations.py
def _rel(entries, lines):
    import relations
    res = {"experience": entries, "_lines": {"lines": [
        {"text": t, "page": 1, "top": top, "bottom": top + 10, "x0": x0, "x1": x0 + 200}
        for t, top, x0 in lines]}}
    return res, relations.refine(res)


def test_relations_strip_till_date_and_fill_dates():
    res, log = _rel([{"title": "Software Engineer (Jan 2020 - Till Date)", "company": "Acme Pvt Ltd",
                      "date_range": None}],
                    [("Software Engineer (Jan 2020 - Till Date)", 0, 0), ("Acme Pvt Ltd", 12, 0)])
    e = res["experience"][0]
    assert e["title"] == "Software Engineer"
    assert e["start_date"] == "2020-01" and e["is_current"]


def test_relations_date_on_the_same_row():
    res, log = _rel([{"title": "Data Analyst", "company": "Acme Pvt Ltd", "date_range": None}],
                    [("Data Analyst", 0, 0), ("Jun 2018 - Mar 2021", 0, 400), ("Acme Pvt Ltd", 12, 0)])
    assert res["experience"][0]["start_date"] == "2018-06"
    assert any("same row" in c["reason"] for c in log["changes"])


def test_relations_never_keeps_a_responsibility_as_title():
    res, log = _rel([{"title": "Managed a team of 12 engineers", "company": "Acme Pvt Ltd",
                      "date_range": "2019 - 2021"}],
                    [("Acme Pvt Ltd | Senior Engineer | 2019 - 2021", 0, 0),
                     ("Managed a team of 12 engineers", 12, 0)])
    assert res["experience"][0]["title"] == "Senior Engineer"


def test_relations_roles_under_one_company_line():
    res, log = _rel([{"title": "Senior Developer", "company": "Infosys Limited", "date_range": "2020 - 2022"},
                     {"title": "Developer", "company": None, "date_range": "2018 - 2020"}],
                    [("Infosys Limited", 0, 0), ("Senior Developer | 2020 - 2022", 12, 0),
                     ("- Built APIs for banking clients.", 24, 10), ("Developer | 2018 - 2020", 36, 0),
                     ("- Wrote tests for the payment module.", 48, 10)])
    assert res["experience"][1]["company"] == "Infosys Limited"


def test_relations_rejects_label_lines_and_sentence_pieces():
    res, log = _rel([{"title": "Developer", "company": None, "date_range": "2018 - 2020"}],
                    [("Developer | 2018 - 2020", 0, 0), ("Tools : VSCode, XCode", 12, 0),
                     ("research of various companies,", 24, 0)])
    assert res["experience"][0]["company"] is None
    assert any(r["field"] == "experience[0].company" for r in log["review"])


def test_relations_merges_exact_duplicates():
    res, log = _rel([{"title": "Analyst", "company": "Acme Pvt Ltd", "start_date": "2019-01", "bullets": ["a"]},
                     {"title": "Analyst", "company": "Acme Pvt Ltd", "start_date": "2019-01", "bullets": ["b"]}],
                    [("Analyst | Acme Pvt Ltd", 0, 0), ("Analyst | Acme Pvt Ltd", 12, 0)])
    assert len(res["experience"]) == 1 and res["experience"][0]["bullets"] == ["a", "b"]


def test_lone_bullet_o_line_is_not_a_project_name():
    texts = ["Ravi Kumar", "ravi@example.com", "PROJECTS", "Cairn EHS Upgrade | 2021",
             "o", "Implementation of EHS policy at the construction sites.",
             "o", "Inspections of camp sites and storage yards."]
    lines = [cv.Line(text=t, page=1) for t in texts]
    lines[2] = cv.Line(text="PROJECTS", page=1, heading=True)
    r = PARSER.parse_document(cv.Document(lines=lines))
    assert r["projects"] and all((p.get("name") or "") != "o" for p in r["projects"])
    assert any("Implementation of EHS policy" in b for p in r["projects"] for b in p["bullets"])


def test_tab_bullet_o_and_bullet_runs_are_bullets():
    lines = [cv.Line(text=t, page=1) for t in ["o", "o", "First duty line.", "Second duty line.",
                                                 "o\tThird duty line."]]
    out = cv.normalise_lines(lines)
    assert [l.text for l in out] == ["First duty line.", "Second duty line.", "Third duty line."]
    assert all(l.marker == "glyph" for l in out)


def test_relations_sentence_is_not_a_project_name():
    import relations
    res = {"experience": [], "_lines": {"lines": []},
           "projects": [{"name": "Implementation of the EHS policy at all construction sites.", "bullets": []}]}
    relations.refine(res)
    assert res["projects"][0]["name"] is None and res["projects"][0]["bullets"]


# ----------------------------------------------------------------- MiniLM headings (full process)
def test_head_noun_decides_long_headings():
    import section_classifier as sc
    for h, kind in (("INFORMATION TECHNOLOGY PROFESSIONAL SUMMARY", "summary"),
                    ("Overall Experience", "experience"), ("Professional Training attended", "certifications")):
        r = sc.classify(h, [], use_semantic=True)
        assert r["section"] == kind and r["method"] in ("head_noun", "dictionary_exact"), (h, r)
    # entry lines (use_semantic=False) never get it: "Head of Education" is a job title
    assert sc.classify("Head of Education", [], use_semantic=False)["section"] is None


def test_minilm_is_asked_about_unknown_emphasised_headings():
    import section_classifier as sc
    sc.set_semantic(sc.SemanticMatcher(sc.get_dictionary(), FakeEncoder()))
    try:
        text = """PRIYA NAIR
priya.nair@example.com | 9876543210

WORK EXPERIENCE
Analyst | Acme Pvt Ltd | Jan 2020 - Present
- Built dashboards.

LEARNING JOURNEY
B.Com, Mumbai University, 2019
"""
        r = PARSER.parse_text(text)
        det = {d["heading"]: d for d in r["metadata"]["section_detection"]}
        assert det["LEARNING JOURNEY"]["method"] == "minilm"
        assert r["education"]
    finally:
        sc.set_semantic(None)


def test_minilm_never_judges_entry_lines():
    l = cv.Line(text="TATA CONSULTANCY SERVICES LIMITED", page=1)
    assert not cv._minilm_heading_ok(l, False, [])
    assert cv._minilm_heading_ok(cv.Line(text="CAREER SNAPSHOT", page=1), False, [])


# ----------------------------------------------------------------- education repair (relations.py)
def test_indian_degrees_are_found():
    for t, deg in (("PGDM in HR", "PGDM"), ("B.com", "B.com"), ("12 th Science", "12 th"),
                   ("MMS (Finance)", "MMS"), ("b-Tech", "b-Tech")):
        d = cv.find_degree(t)
        assert d and t[d[0]:d[1]] == deg, t
    assert cv.find_degree("Intermediate level Python") is None
    assert cv.has_institution("Maharashtra State Board") and not cv.has_institution("member of the board")


def test_education_repair():
    import relations
    edu = [{"institution": "PGDM in HR", "degree": None, "date_range": "2018 to 2020"},
           {"institution": "Guru Gobind Singh Indraprastha University (b-Tech)", "degree": None,
            "date_range": "2013-2017"},
           {"institution": "MET Institute", "degree": "MMS (Finance)", "date_range": "2021"},
           {"institution": "Y College", "degree": "Bachelor of Engineering (B.E)", "date_range": "2020"},
           {"institution": "Expected CTC", "degree": None, "date_range": None}]
    res = {"experience": [], "education": edu}
    relations.refine(res)
    got = [(e["degree"], e["institution"], e.get("field_of_study")) for e in res["education"]]
    assert got == [("PGDM", None, "HR"), ("b-Tech", "Guru Gobind Singh Indraprastha University", None),
                   ("MMS", "MET Institute", "Finance"), ("Bachelor of Engineering (B.E)", "Y College", None)]


# ----------------------------------------------------------------- final cross-check (evidence.crosscheck)
def test_crosscheck_all_parts_agree():
    text = """Ramesh Patil
ramesh.patil@example.com

WORK EXPERIENCE
Assistant Manager Mines
Thriveni Earthmovers Pvt Ltd
December 2021 - Present
"""
    r = PARSER.parse_text(text)
    by = {f["field"]: f for f in r["metadata"]["evidence"]["fields"]}
    t = by["experience[0].title"]
    assert t["checks"] == {"rules": "pass", "ner": "not_run", "section": "agree", "layout": "agree",
                           "bilstm": "not_run", "gliner": "not_run", "jobbert": "not_run"}
    assert t["status"] == "located" and t["confidence"] >= 0.9
    assert by["experience[0].date_range"]["checks"]["rules"] == "pass"
    assert r["metadata"]["evidence"]["summary"]["conflicts"] == 0


def test_crosscheck_flags_ner_and_section_conflicts():
    import evidence
    lines = ["SKILLS", "Python Developer", "EXPERIENCE", "Acme Pvt Ltd | Software Engineer | 2020 - 2022"]
    text = "\n".join(lines)
    start = text.index("Software Engineer")
    res = {"_text": text,
           "_lines": {"lines": [{"text": t, "page": 1, "section": sec} for t, sec in
                                zip(lines, (None, "skills", None, "experience"))]},
           "_ner_ents": [{"label": "COMPANY", "text": "Software Engineer", "start": start,
                          "end": start + 17, "score": 0.95}],
           "metadata": {"ner": {"comparison": []}}, "basic_info": {},
           "experience": [{"title": "Software Engineer", "company": "Acme Pvt Ltd"},
                          {"title": "Python Developer", "company": None}]}
    ev = evidence.build(res)
    by = {f["field"]: f for f in ev["fields"]}
    assert by["experience[0].title"]["checks"]["ner"] == "disagree"
    assert by["experience[0].title"]["status"] == "review" and "NER says COMPANY" in by["experience[0].title"]["why"]
    assert by["experience[1].title"]["checks"]["section"] == "disagree"      # found in the skills section
    assert by["experience[0].company"]["status"] == "located"
    assert ev["summary"]["conflicts"] == 2


def test_duty_list_under_projects_is_not_many_projects():
    import relations
    pr = [{"name": None, "bullets": [f"Monitoring of site number {i} for compliance."]} for i in range(8)]
    pr.append({"name": "Sampark Project", "date_range": "2019", "bullets": []})
    res = {"experience": [], "projects": pr}
    relations.refine(res)
    assert len(res["projects"]) == 2 and len(res["projects"][0]["bullets"]) == 8


def test_crosscheck_bilstm_vote():
    import evidence
    lines = ["EXPERIENCE", "Software Engineer", "Acme Pvt Ltd"]
    res = {"_text": "\n".join(lines), "basic_info": {}, "metadata": {},
           "_lines": {"lines": [{"text": t, "page": 1, "section": s} for t, s in zip(lines, (None, "experience", "experience"))]},
           "_line_preds": [{"section": "experience", "section_p": 0.9, "roles": {"heading": 0.9}},
                           {"section": "experience", "section_p": 0.9, "roles": {"title": 0.93, "company": 0.05}},
                           {"section": "experience", "section_p": 0.9, "roles": {"title": 0.02, "date": 0.9}}],
           "experience": [{"title": "Software Engineer", "company": "Acme Pvt Ltd"}]}
    by = {f["field"]: f for f in evidence.build(res)["fields"]}
    assert by["experience[0].title"]["checks"]["bilstm"] == "agree"
    assert by["experience[0].company"]["checks"]["bilstm"] == "disagree"
    assert "BiLSTM reads the line as date" in by["experience[0].company"]["why"]


# ----------------------------------------------------------------- title_finder.py: titles inside sentences
def _job(body):
    return PARSER.parse_text("Ravi Kumar\nravi@example.com\n\nWORK EXPERIENCE\n\n" + body
                             + "\n\nEDUCATION\nB.Com, Pune University, 2019\n")


def test_title_from_a_long_job_sentence():
    line = "Currently working as English teacher in ABC Public School since June 2019, teaching grammar to classes 8 to 10."
    r = _job(line)
    e = r["experience"][0]
    assert (e["title"], e["company"]) == ("English Teacher", "ABC Public School")
    assert line in e["bullets"] and e["start_date"] == "2019-06"      # the sentence is not lost
    assert r["basic_info"]["job_title"] == "English Teacher"


@pytest.mark.parametrize("duty, title", [
    ("Working as a Senior Accountant in the finance department.", "Senior Accountant"),
    ("Responsible for GST filing and worked as Accounts Executive for two years.", "Accounts Executive"),
    ("Joined as Trainee Engineer and later promoted to Production Engineer.", "Production Engineer"),
    ("Handled payroll and reported to the Finance Manager.", None),
    ("Trained juniors to work as Sales Executive.", None),
    ("Worked as a team member on the migration project.", None),
    ("Designed and tested REST APIs in Java and fixed production bugs.", None)])
def test_missing_title_is_read_from_the_description(duty, title):
    r = _job(f"ABC Industries Pvt Ltd\nJan 2020 - Mar 2022\n- {duty}\n- Prepared monthly reports.")
    e = r["experience"][0]
    assert e.get("title") == title and duty in e["bullets"]
    if title:
        f = next(x for x in r["metadata"]["evidence"]["fields"] if x["field"] == "experience[0].title")
        assert f["method"] == "description" and f["confidence"] < 0.8        # 0.6 + votes


def test_header_title_is_never_replaced_by_the_description():
    e = _job("Data Analyst | ABC Industries Pvt Ltd | Jan 2020 - Mar 2022\n- Worked as Team Lead for a month.")["experience"][0]
    assert e["title"] == "Data Analyst"


# ----------------------------------------------------------------- docx_preview.py: Word files in the UI
def test_word_preview(client):
    import docx
    d = docx.Document()
    d.add_heading("Ravi Kumar", 1)
    d.add_paragraph("Built <script>alert(1)</script> & shipped", style="List Bullet")
    d.add_table(rows=1, cols=2).rows[0].cells[1].text = "Pune"
    buf = io.BytesIO()
    d.save(buf)
    resp = client.post("/preview", files={"file": ("cv.docx", buf.getvalue())})
    assert resp.status_code == 200 and "<h1>Ravi Kumar</h1>" in resp.text and "Pune" in resp.text
    assert "<script>" not in resp.text and "&lt;script&gt;" in resp.text
    assert client.post("/preview", files={"file": ("cv.docx", b"not a word file")}).status_code == 422
    assert client.post("/preview", files={"file": ("cv.pdf", b"x")}).status_code == 415


@pytest.mark.parametrize("title, found, want", [
    ("Manager Sales", "Manager", None), ("Area Supervisor (BD)", "Area Supervisor", None),
    ("Designation: Receptionist cum Admin", "Receptionist", "Receptionist cum Admin"),
    ("Role :Software Developer.", "Software Developer", "Software Developer"),
    ("Role : Project Manager & QA", "Project Manager", "Project Manager & QA"),
    ("Software Engineer for Firstzen Solutions Private Limited to", "Software Engineer", "Software Engineer")])
def test_complete_titles_are_not_cut(title, found, want):
    import title_finder
    assert title_finder.shorten(title, found) == want


def test_company_in_the_same_sentence():
    import title_finder
    def company(s):
        return title_finder.find(s)[0]["company"]
    assert company("Presently Associated with Ananta Landwise Pvt Ltd as a Senior Legal Manager at Fort") == "Ananta Landwise Pvt Ltd"
    assert company("Worked as Software Engineer for Firstzen Solutions Private Limited to") == "Firstzen Solutions Private Limited"
    assert company("Working as Software Developer in Friday Media Tech India Pvt. Ltd.") == "Friday Media Tech India Pvt. Ltd."
    assert company("Worked as Analyst at Blue Asia Atlas Solutions in Chennai") == "Blue Asia Atlas Solutions"
    assert company("Working as Executive at Lucknow U.P.") is None        # a place, not an employer
    assert company("Worked as Accountant in Finance department") is None


# ----------------------------------------------------------------- GLiNER + JobBERT (fake models, no download)
class FakeGLiNER:
    """Finds the given phrases: {phrase: (label, score)}."""
    name = "fake-gliner"

    def __init__(self, phrases):
        self.phrases = phrases

    def predict(self, texts):
        import re                                # every place, like the real model
        return [[{"label": l, "text": p, "score": s, "start": m.start(), "end": m.end()}
                 for p, (l, s) in self.phrases.items() for m in re.finditer(re.escape(p), t)] for t in texts]


class FakeTitles:
    name, strong, weak = "fake-jobbert", 0.80, 0.65

    def __init__(self, scores=None, broken=False):
        self.scores, self.broken = scores or {}, broken

    def check(self, phrase):
        if self.broken:
            raise RuntimeError("no model")
        s = self.scores.get(phrase.lower(), 0.9)
        return {"text": phrase, "score": s, "match": "x", "vote": "strong" if s >= 0.8 else "weak" if s < 0.65 else "unsure"}


def _with_models(body, phrases, titles=None):
    import gliner_refiner as gr
    p = cv.ResumeParser(gr.GLiNERRefiner(FakeGLiNER(phrases), titles))
    return p.parse_text("Ravi Kumar\nravi@example.com\n\nWORK EXPERIENCE\n\n" + body
                        + "\n\nEDUCATION\nB.Com, Pune University, 2019\n")


_PARA = "ABC Industries Pvt Ltd\nJan 2020 - Mar 2022\n- {}\n- Prepared monthly reports."


def test_gliner_fills_a_title_that_the_rules_missed():
    r = _with_models(_PARA.format("My job at ABC Industries Pvt Ltd was plant chemist, testing raw material."),
                     {"ABC Industries Pvt Ltd": ("company name", 0.97), "plant chemist": ("job title", 0.9)}, FakeTitles())
    e = r["experience"][0]
    assert e["title"] == "Plant Chemist" and "_gliner" not in e
    f = next(x for x in r["metadata"]["evidence"]["fields"] if x["field"] == "experience[0].title")
    assert f["method"] == "gliner" and f["checks"]["gliner"] == "source" and f["checks"]["jobbert"] == "agree"
    assert any(x["decision"] == "used for title" for x in r["metadata"]["gliner"]["entries"][0]["entities"])


def test_gliner_never_takes_somebody_elses_title():
    r = _with_models(_PARA.format("Handled payroll at ABC Industries Pvt Ltd and reported to the Finance Manager."),
                     {"ABC Industries Pvt Ltd": ("company name", 0.97), "Finance Manager": ("job title", 0.95)}, FakeTitles())
    assert not r["experience"][0].get("title")


def test_jobbert_can_reject_a_gliner_title():
    r = _with_models(_PARA.format("Raw material testing at ABC Industries Pvt Ltd with vendor follow-up daily."),
                     {"ABC Industries Pvt Ltd": ("company name", 0.97), "vendor follow-up": ("job title", 0.95)},
                     FakeTitles({"vendor follow-up": 0.6}))
    assert not r["experience"][0].get("title")


def test_gliner_never_replaces_a_good_rule_value():
    r = _with_models("Data Analyst | ABC Industries Pvt Ltd | Jan 2020 - Mar 2022\n- Worked as Team Lead at Zenith Labs Pvt Ltd.",
                     {"Team Lead": ("job title", 0.99), "Zenith Labs Pvt Ltd": ("company name", 0.99)}, FakeTitles())
    e = r["experience"][0]
    assert (e["title"], e["company"]) == ("Data Analyst", "ABC Industries Pvt Ltd")


def test_broken_models_only_give_a_warning():
    class Broken:
        def predict(self, texts):
            raise RuntimeError("out of memory")
    import gliner_refiner as gr
    text = "Ravi Kumar\n\nWORK EXPERIENCE\n\nData Analyst | ABC Industries Pvt Ltd | Jan 2020 - Mar 2022\n- Built reports."
    r = cv.ResumeParser(gr.GLiNERRefiner(Broken(), FakeTitles(broken=True))).parse_text(text)
    assert r["experience"][0]["title"] == "Data Analyst"
    assert any("out of memory" in w for w in r["metadata"]["warnings"])
    assert any("JobBERT" in w for w in r["metadata"]["warnings"])


def test_gliner_chunks_keep_their_offsets():
    import gliner_refiner as gr
    text = "\n".join(f"line {i} with some words" for i in range(40)) + "\n" + "word " * 70
    parts = gr._chunks(text, 30)
    assert all(text[o:o + len(p)] == p and len(p.split()) <= 30 for o, p in parts)
    assert sum(len(p.split()) for _, p in parts) == len(text.split())


# ----------------------------------------------------------------- section_guard.py: only its own content
def _guarded(**kw):
    import section_guard
    res = {"basic_info": {"name": "Ravi Kumar"}, "experience": [], "education": [], "certifications": [], "languages": [],
           "skills": {"flat": [], "structured": {}, "categorized": {}}, "metadata": {}, **kw}
    return res, section_guard.check(res)


def test_skills_keep_only_skills():
    good = ["Python", "MS Office", ".Net Framework 4.7", "Quality Control and Assurance", "Windows 95/98/2000",
            "Excellent problem solving and analytical skills", "Process improvement and control"]
    bad = ["Managing purchase requisitions and orders", "Create SQL queries for data manipulation", "MBA",
           "Aimtoz Technologies Private Limited", "Ravi Kumar", "Jan 2020 - Mar 2022", "ravi@example.com",
           "Date of Birth: 12/05/1995"]
    res, log = _guarded(skills={"flat": good + bad, "structured": {"General": good + bad}, "categorized": {}},
                        experience=[{"title": "Analyst", "company": "Aimtoz Technologies Private Limited", "bullets": []}])
    assert [s for s in res["skills"]["flat"] if s in bad] == []
    assert all(s in res["skills"]["flat"] for s in good) and "SQL" in res["skills"]["flat"]
    assert res["skills"]["structured"]["General"] == good
    assert {c["value"] for c in log["changes"] if c["action"] == "removed"} == set(bad)      # nothing disappears silently


def test_education_keeps_only_education():
    res, log = _guarded(education=[
        {"degree": "B.Com", "institution": "Pune University"}, {"degree": "Python, Java, SQL", "institution": None},
        {"degree": "H. S. C.", "institution": "Mumbai"}, {"degree": "CCNA (Cisco Certified Network Associate)"}, {"degree": "04"}],
        metadata={"relations": {"changes": [{"field": "education[2].degree"}], "review": []}})
    assert [e["degree"] for e in res["education"]] == ["B.Com", "H. S. C."]
    assert {"Python", "Java", "SQL"} <= set(res["skills"]["flat"])
    assert "CCNA" in res["certifications"][0]["name"]
    assert res["metadata"]["relations"]["changes"][0]["field"] == "education[1].degree"       # renumbered


def test_certifications_and_languages_keep_only_their_own():
    res, _ = _guarded(certifications=[{"name": "AWS Certified Developer"}, {"name": "Conducting software project audits with the team"},
                                      {"name": "Coursera Python for Everybody Ravi Kumar ravi@example.com"}],
                      languages=[{"language": "Hindi"}, {"language": "Java"}])
    assert [c["name"] for c in res["certifications"]] == ["AWS Certified Developer", "Coursera Python for Everybody"]
    assert [x["language"] for x in res["languages"]] == ["Hindi"] and "Java" in res["skills"]["flat"]
