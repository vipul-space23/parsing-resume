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
