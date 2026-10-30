"""Regression tests: run with  venv\\Scripts\\python.exe -m pytest tests -q"""
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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


# ----------------------------------------------------------------- HTTP service
@pytest.fixture(scope="module")
def client(monkeypatch_module=None):
    import os
    os.environ["CV_LLM_BACKEND"] = "off"
    import app as service
    return service.app.test_client()


def test_web_interface_is_served(client):
    resp = client.get("/")
    assert resp.status_code == 200 and b"Resume Parser" in resp.data


def test_api_health(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and body["llm"] is None


def test_api_parse_text_upload(client):
    resp = client.post("/parse", data={"file": (io.BytesIO(EN.encode("utf-8")), "cv.txt")},
                       content_type="multipart/form-data")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["basic_info"]["name"] == "John A. Smith"
    assert body["insights"]["score"]["checks"] and body["insights"]["career"]["positions"] == 2


def test_api_rejects_bad_requests(client):
    assert client.post("/parse").status_code == 400
    bad = client.post("/parse", data={"file": (io.BytesIO(b"x"), "cv.exe")},
                      content_type="multipart/form-data")
    assert bad.status_code == 415
    empty = client.post("/parse", data={"file": (io.BytesIO(b"hi"), "cv.txt")},
                        content_type="multipart/form-data")
    assert empty.status_code == 422
