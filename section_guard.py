"""Last strict check: every section holds only its own kind of content.

Runs in ``ResumeParser._refine`` after all models and repairs, before evidence.py.

  skills          no job duties, companies, schools, degrees, job titles, dates, contact or
                  personal details, headings, nor pieces of the summary / job descriptions
  education       no skill lists (moved to skills), job duties or companies
  experience      no row that is only a degree / school; no degree line or personal detail in bullets
  certifications  no job duties, companies, contact or personal details
  languages       only spoken languages (a known skill such as Java moves to skills)
  interests, awards   no contact / personal details or headings

Clear cases are moved or taken out; doubtful ones stay and are flagged. Nothing disappears
silently: ``metadata.section_guard`` = {changes [section, value, action, reason], review}.
Skills named inside a removed duty ("Create SQL queries ...") stay as skills (SQL).
``CV_SECTION_GUARD=off`` disables it.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from evidence import norm

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_PERIOD_RX = re.compile(rf"(?i)\b{_MONTH}[\s,'-]*(?:19|20)\d\d\b|\b(?:19|20)\d\d\s*(?:-|\u2013|to|till)\s*"
                        r"(?:(?:19|20)\d\d|present|till|date|now)\b")
_PERSONAL_RX = re.compile(
    r"(?i)^\W*(?:date\s+of\s+birth|d\.?o\.?b\b|father'?s?\s+name|mother'?s?\s+name|husband'?s?\s+name|marital\s+status|"
    r"nationality|gender|sex|religion|passport(?:\s+no)?|permanent\s+address|present\s+address|current\s+address|"
    r"address|(?:current|expected)\s+(?:ctc|salary)|notice\s+period|pin\s*code)\b\s*(?:[:\-\u2013]|$)")
# a duty: "Managing purchase requisitions and orders", "Prepared the monthly reports"
_ING_ED = re.compile(
    r"(?i)^(?:manag|develop|handl|creat|prepar|maintain|monitor|coordinat|co-ordinat|perform|conduct|ensur|implement|"
    r"provid|assist|support|work|look|resolv|identify|identifi|analy[sz]|generat|supervis|deliver|review|execut|"
    r"facilitat|participat|collaborat|involv|lead|obtain|achiev|responsib|optimi[sz]|negotiat|process|organi[sz]|"
    r"troubleshoot|deploy|configur|design|build|writ|report|check|verif|track|follow|arrang|issu|receiv|"
    r"interact|gather|updat|automat|integrat|migrat|track|hav)(?:t?ing|ed|led|red|ble|ied)\b")
# only words that cannot also start a noun phrase (not "process", "design", "report", "support")
_BASE = re.compile(
    r"(?i)^(?:manage|develop|handle|create|prepare|maintain|coordinate|co-ordinate|perform|conduct|ensure|implement|"
    r"provide|assist|resolve|identify|analy[sz]e|generate|supervise|deliver|execute|facilitate|participate|"
    r"collaborate|obtain|achieve|optimi[sz]e|negotiate|organi[sz]e|troubleshoot|adapt|monitor|interact|led|built|wrote)\b")
_SKILL_END = re.compile(r"(?i)\b(?:skills?|abilit(?:y|ies)|knowledge|management|techniques?|methods?|tools?)\W*$")
_CERT_WORD = re.compile(r"(?i)\b(?:certif\w*|courses?|diploma|licen[cs]e\w*|exam|workshops?|seminars?|credential|six\s+sigma|"
                        r"(?:completed|attended|acquired|undergone|received|passed|cleared)\b.*\btraining)\b")
_EDU_WORD = re.compile(r"(?i)\b(?:hsc|ssc|sslc|puc|cbse|icse|btech|mtech|be|bsc|msc|bcom|mcom|bba|mba|bca|mca|diploma|"
                       r"degree|graduat\w*|school|std|standard|matric\w*|secondary|stud(?:y|ies)|education|"
                       r"intermediate|metric|pgp\w*|pgd\w*|gate|class\s+(?:[xiv]+|\d+))\b")


def enabled() -> bool:
    return os.environ.get("CV_SECTION_GUARD", "on").strip().lower() not in ("0", "off", "false", "no")


def is_duty(s: str) -> bool:
    """A job responsibility, not a skill: 4+ words led by an action. "Planning and organising
    skills" or "Testing of web applications" name a skill and pass."""
    words = s.strip(" .*-\u2022").split()
    if len(words) < 4 or _SKILL_END.search(s):
        return False
    text = " ".join(words)
    if _BASE.match(text):
        return True
    return bool(_ING_ED.match(text)) and words[1].lower() not in ("and", "&", "of", "/")


def _details(cv, s: str) -> Optional[str]:
    """Contact, personal detail or heading: wrong in every list."""
    if cv.EMAIL_RX.search(s) or cv._find_phones(s):
        return "an email or phone number"
    if _PERSONAL_RX.match(s):
        return "a personal detail"
    return None


def _only_degree(cv, s: str) -> bool:
    d = cv.find_degree(s)
    return bool(d) and len(re.sub(r"\W", "", s[:d[0]] + s[d[1]:])) <= 2


class _Guard:
    def __init__(self, result: Dict[str, Any]) -> None:
        import cvparsing as cv
        self.cv, self.r = cv, result
        self.changes: List[Dict[str, Any]] = []
        self.review: List[Dict[str, Any]] = []
        exp, edu = result.get("experience") or [], result.get("education") or []
        self.companies = {norm(e["company"]) for e in exp if e.get("company")}
        self.titles = {norm(e["title"]) for e in exp if e.get("title") and cv._title_score(e["title"]) >= 3}
        self.schools = {norm(e["institution"]) for e in edu if e.get("institution")}
        self.name = norm((result.get("basic_info") or {}).get("name") or "")
        texts = [result.get("summary") or ""] if isinstance(result.get("summary"), str) else []
        for e in exp:
            texts += [e.get("description") or ""] + [b for b in e.get("bullets") or [] if isinstance(b, str)]
        self.prose = [f" {norm(t)} " for t in texts if t and len(t.split()) >= 5]

    def log(self, section: str, value: Any, action: str, reason: str) -> None:
        self.changes.append({"section": section, "value": str(value)[:200], "action": action, "reason": reason})

    def flag(self, section: str, value: Any, reason: str) -> None:
        self.review.append({"section": section, "value": str(value)[:200], "reason": reason})

    def drop(self, key: str, i: int) -> None:
        """Delete a row and renumber the paths that other steps stored ("education[2].degree")."""
        del self.r[key][i]
        rx = re.compile(rf"^{key}\[(\d+)\]")

        def new(path: Any) -> Any:
            m = rx.match(path) if isinstance(path, str) else None
            if not m or int(m.group(1)) < i:
                return path
            n = int(m.group(1))
            return f"{key}(removed)" + path[m.end():] if n == i else f"{key}[{n - 1}]" + path[m.end():]

        meta = self.r.get("metadata") or {}
        for block, lists in (("ner", ("comparison",)), ("relations", ("changes", "review")),
                             ("document", ("changes", "review")), ("gliner", ("entries",))):
            part = meta.get(block) or {}
            for name in lists:
                for row in part.get(name) or []:
                    if isinstance(row, dict) and "field" in row:
                        row["field"] = new(row["field"])
            if part.get("fields_changed") and isinstance(part["fields_changed"], list):
                part["fields_changed"] = [new(x) for x in part["fields_changed"]]

    # -- skills ---------------------------------------------------------------------
    def skill_problem(self, s: str) -> Optional[str]:
        cv, v = self.cv, norm(s)
        if cv.fold(s) in cv.SKILL_TAXONOMY:
            return None
        bad = _details(cv, s)
        if bad:
            return bad
        if v and v == self.name:
            return "the person's name"
        if v in self.companies or v in self.schools:
            return "a company or school of this resume"
        if v in self.titles:
            return "a job title of this resume"
        toks = re.findall(r"[a-z]+", cv.fold(s))
        if len(toks) >= 2 and toks[-1] in ("ltd", "limited", "llp", "inc", "pvt"):
            return "a company name"
        if _only_degree(cv, s):
            return "a degree"
        if cv.has_institution(s) and len(toks) >= 2 and not _SKILL_END.search(s):
            return "a school"
        if _PERIOD_RX.search(s):
            return "a date"
        kind = cv.classify_heading(s)
        if kind in ("experience", "education", "projects", "certifications", "references", "contact"):
            return "a section heading"
        if is_duty(s):
            return "a job duty"
        words = re.findall(r"[A-Za-z]+", s)
        named = cv._SKILL_SCAN_RX.search(s) or sum(w[0].isupper() for w in words) >= 0.6 * len(words)
        if len(v.split()) >= 4 and not named and any(f" {v} " in t for t in self.prose):
            return "a piece of the summary or a job description"
        if len(v.split()) >= 3 and re.match(r"^\s*(?:[.,;]\s|(?:with|that|which|to|for|from|by|is|are|was|it)\s)", s):
            return "a piece of a sentence"
        return None

    def skills(self) -> None:
        sk = self.r.get("skills")
        if not isinstance(sk, dict) or not sk.get("flat"):
            return
        bad = {s: why for s in sk["flat"] if isinstance(s, str) and (why := self.skill_problem(s))}
        if not bad:
            return
        keep = [s for s in sk["flat"] if s not in bad]
        named: List[str] = []                        # skills named inside the removed text
        for s in bad:
            for m in self.cv._SKILL_SCAN_RX.finditer(s):
                if norm(m.group(1)) not in {norm(x) for x in keep + named}:
                    named.append(m.group(1))
        for s, why in bad.items():
            self.log("skills", s, "removed", why)
        for s in named:
            self.log("skills", s, "kept as a skill", "named inside a removed duty")
        sk["flat"] = keep + named
        for part in ("structured", "categorized"):
            groups = sk.get(part)
            if isinstance(groups, dict):
                for cat in list(groups):
                    if isinstance(groups[cat], list):
                        groups[cat] = [x for x in groups[cat] if x not in bad]
                        if not groups[cat]:
                            del groups[cat]
        if not sk["flat"]:
            self.flag("skills", "", "nothing in the skills section looked like a skill")

    def add_skills(self, items: List[str], source: str) -> None:
        sk = self.r.get("skills")
        if not isinstance(sk, dict):
            return
        flat = sk.setdefault("flat", [])
        have = {norm(x) for x in flat if isinstance(x, str)}
        for s in items:
            if norm(s) and norm(s) not in have:
                have.add(norm(s))
                flat.append(s)
                self.log("skills", s, f"moved from {source}", "a skill, not " + source)

    # -- education --------------------------------------------------------------------
    def education(self) -> None:
        cv, rows = self.cv, self.r.get("education") or []
        for i in range(len(rows) - 1, -1, -1):
            e = rows[i]
            vals = [str(e[f]) for f in ("degree", "field_of_study", "institution") if e.get(f)]
            text = " ".join(vals)
            plain = re.sub(r"\b(\w)\.\s*(?=\w\b)", r"\1", text)      # "H. S. C." -> "HSC."
            if not vals or any(cv.find_degree(v) or cv.has_institution(v) for v in vals) or \
                    _EDU_WORD.search(plain) or _EDU_WORD.search(re.sub(r"\b(B|M)\s+(?=\w)", r"\1", plain)):
                continue
            items = [x.strip(" .") for v in vals for x in re.split(r"[,;&\[\]()|/]", v) if x.strip(" .")]
            known = [x for x in items if cv.fold(x) in cv.SKILL_TAXONOMY or cv._SKILL_SCAN_RX.fullmatch(x)]
            bad = _details(cv, text)
            if len(known) >= 2 and len(known) >= 0.4 * len(items):
                self.log("education", text, "moved to skills", "a list of skills")
                self.add_skills([x for x in items if not self.skill_problem(x)], "education")
            elif bad or is_duty(text):
                self.log("education", text, "removed", bad or "a job duty")
            elif not re.search(r"[A-Za-z]{3}", cv.strip_seps(text)) or re.fullmatch(
                    r"(?i)\W*(?:present|till\s+date|current|duration|year|passing)\W*", text):
                self.log("education", text, "removed", "only a number or a date word")
            elif _CERT_WORD.search(text) or re.search(r"(?i)\bcertified\b", text):
                if isinstance(self.r.get("certifications"), list):
                    if norm(text) not in {norm(c.get("name") or "") for c in self.r["certifications"] if isinstance(c, dict)}:
                        self.r["certifications"].append({"name": text, "issuer": None, "date": e.get("date_range")})
                self.log("education", text, "moved to certifications", "a certificate, not a degree")
            elif norm(text) in self.companies or re.search(r"(?i)\b(?:pvt|private|ltd|limited|llp|employer)\b", text):
                self.log("education", text, "removed", "a company, not a school")
                if norm(text) not in self.companies:
                    self.flag("education", text, "removed from education: check whether a job is missing")
            else:
                self.flag("education", text, "no degree and no school in this row")
                continue
            self.drop("education", i)

    # -- experience ---------------------------------------------------------------------
    def experience(self) -> None:
        cv, rows = self.cv, self.r.get("experience") or []
        edu = [norm(" ".join(str(e.get(f) or "") for f in ("degree", "field_of_study", "institution")))
               for e in self.r.get("education") or []]

        def in_education(s: str) -> bool:
            d = cv.find_degree(s)
            key = norm(s[d[0]:d[1]]) if d else ""
            return bool(key) and any(f" {key} " in f" {t} " for t in edu)

        for i in range(len(rows) - 1, -1, -1):
            e = rows[i]
            for b in [b for b in e.get("bullets") or [] if isinstance(b, str)]:
                why = "a personal detail" if _PERSONAL_RX.match(b) else None
                if not why and len(b.split()) <= 18 and cv.find_degree(b) and cv.has_institution(b) and not is_duty(b):
                    if in_education(b):
                        why = "a degree that is already in education"
                    else:
                        self.flag(f"experience[{i}]", b, "looks like an education line inside a job")
                if why:
                    e["bullets"].remove(b)
                    self.log(f"experience[{i}]", b, "removed", why)
            head = " ".join(str(e.get(f) or "") for f in ("title", "company")).strip()
            if head and cv.find_degree(head) and cv._title_score(head) < 3 and cv._org_score(head) < 3 \
                    and not e.get("bullets"):
                if in_education(head):
                    self.log("experience", head, "removed", "a degree that is already in education")
                    self.drop("experience", i)
                else:
                    self.flag(f"experience[{i}]", head, "this job looks like an education row")

    # -- the other lists ------------------------------------------------------------------
    def certifications(self) -> None:
        rows = self.r.get("certifications") or []
        for i in range(len(rows) - 1, -1, -1):
            name = (rows[i].get("name") if isinstance(rows[i], dict) else rows[i]) or ""
            if not isinstance(name, str) or not name:
                continue
            why = _details(self.cv, name)
            if why and why.startswith("an email") and isinstance(rows[i], dict):
                cut = self.cv.EMAIL_RX.split(name)[0]             # "Python course Ravi Kumar ravi@x.com ..."
                person = (self.r.get("basic_info") or {}).get("name") or ""
                at = cut.lower().find(person.lower()) if person else -1
                cut = (cut[:at] if at > 0 else cut).strip(" ,;|-")
                if cut != name and len(cut.split()) >= 2 and not _details(self.cv, cut):
                    self.log("certifications", name, "shortened", why + " was stuck to the certificate")
                    rows[i]["name"] = cut
                    continue
            if not why and not _CERT_WORD.search(name):
                if is_duty(name):
                    why = "a job duty"
                elif norm(name) in self.companies:
                    why = "a company of this resume"
                elif len(name.split()) > 12:
                    self.flag("certifications", name, "long text without a certificate word")
            if why:
                self.log("certifications", name, "removed", why)
                self.drop("certifications", i)

    def languages(self) -> None:
        cv, rows = self.cv, self.r.get("languages") or []
        for i in range(len(rows) - 1, -1, -1):
            name = (rows[i].get("language") if isinstance(rows[i], dict) else rows[i]) or ""
            if not isinstance(name, str) or not name or cv.fold(name) in cv.LANGUAGE_NAMES:
                continue
            if cv.fold(name) in cv.SKILL_TAXONOMY:
                self.add_skills([name], "languages")
                self.drop("languages", i)
            elif _details(cv, name) or len(name.split()) > 4:
                self.log("languages", name, "removed", _details(cv, name) or "not a language")
                self.drop("languages", i)
            else:
                self.flag("languages", name, "not a known language")

    def simple_lists(self) -> None:
        for key in ("interests", "awards"):
            rows = self.r.get(key)
            if not isinstance(rows, list):
                continue
            for i in range(len(rows) - 1, -1, -1):
                v = rows[i] if isinstance(rows[i], str) else \
                    next((rows[i].get(k) for k in ("name", "title") if rows[i].get(k)), "") if isinstance(rows[i], dict) else ""
                why = _details(self.cv, v) if isinstance(v, str) and v else None
                if why:
                    self.log(key, v, "removed", why)
                    self.drop(key, i)


def check(result: Dict[str, Any]) -> Dict[str, Any]:
    g = _Guard(result)
    g.experience()
    g.education()                                  # may move items to skills, so before skills
    g.languages()
    g.certifications()
    g.simple_lists()
    g.skills()
    return {"changes": g.changes, "review": g.review}
