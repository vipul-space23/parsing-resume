#!/usr/bin/env python3
"""
Resume / CV parser - layout-aware and rule-based (no LLM, no ML model)
======================================================================

Pipeline
--------
1. Extraction   PDF (pdfplumber, with fonts and positions), DOCX (python-docx,
                with styles), TXT/MD/RTF/ODT/HTML (plain text).  Scanned PDFs
                and images go through Tesseract when it is installed.
                Optional Docling fallback (docling_extractor.py) for scans,
                resumes built from ruled tables, and weak native results.
2. Layout       Words are grouped into lines; page columns are found from the
                vertical whitespace gutter and read column by column.  Label
                sidebars (section names in a narrow left margin) are folded
                back in front of their content, and small grids (skills in 3
                columns, certificates 2 by 2) are read column-major.
3. Sections     A multilingual header lexicon (EN/FR + common ES/DE/IT/PT)
                is combined with typography: the dominant header style of a
                column decides which look-alike lines are real headers.
4. Entries      Experience / education / projects are segmented with the
                "leader signature" (the style of the first line of an entry
                repeats at every entry), falling back to date anchors and
                finally to bullet / blank-line structure for plain text.
5. Fields       Dates are parsed to ISO months, title vs company is decided by
                lexicon evidence plus a positional vote across the section,
                degrees / institutions / GPA, skills, languages, contacts.

Usage
-----
    python cvparsing.py resume.pdf                 # -> resume.parsed.json
    python cvparsing.py resume.docx -o out.json
    python cvparsing.py folder_with_cvs -o out_dir # batch
    python cvparsing.py resume.pdf --debug         # show lines and sections

    from cvparsing import parse_resume
    data = parse_resume("resume.pdf")
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import logging
import os
import re
import sys
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import company_rules

logger = logging.getLogger("cvparsing")

PARSER_VERSION = "2.0"
TAB = "\t"


# ===========================================================================
# 1. Text helpers
# ===========================================================================
_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]")
_CID = re.compile(r"\(cid:\d+\)")
_PUA = re.compile(r"[\ue000-\uf8ff]")
_TRANS = str.maketrans({
    "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u00b4": "'",
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2010": "-", "\u2011": "-",
    "\u2015": "-", "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u2002": " ",
    "\u2003": " ", "\u2027": "\u00b7", "\u2219": "\u2022", "\u25cf": "\u2022",
})

BULLET_GLYPHS = set("\u2022\u2023\u25e6\u2043\u00b7\u25aa\u25ab\u25cb\u25a0\u25a1\u25c6\u25c7"
                    "\u25ba\u25b6\u25b8\u27a2\u27a4\u2794\u2192\u2713\u2714\u2726\u2727\u2605"
                    "\u2606\u2756\u2b25\u2666\u00bb\u203a*-\u00a7")
STRONG_BULLETS = BULLET_GLYPHS - set("-*\u00a7")


def _fix_mojibake(m: "re.Match[str]") -> str:
    try:
        return m.group(0).encode("latin-1").decode("utf-8")      # "Ã³" -> "ó"
    except UnicodeError:
        return m.group(0)


def clean_text(s: str) -> str:
    """Normalise unicode (ligatures, quotes, dashes) and drop invisible characters."""
    if not s:
        return ""
    if re.search("[Â-ô]", s):
        # UTF-8 read as Latin-1 by the tool that made the file (HTML-to-PDF exports)
        s = s.replace("ï¼", " | ")
        s = re.sub("â[—–€-][¢“”]?", " • ", s)
        s = re.sub("Â(?=\\s|$)", "", s)
        s = re.sub("[Â-ô][\u0080-¿]+", _fix_mojibake, s)
    s = unicodedata.normalize("NFKC", s)
    s = _CID.sub(" ", s)
    s = _INVISIBLE.sub("", s)
    return s.translate(_TRANS)


def fold(s: str) -> str:
    """Lowercase and strip accents - the form every lexicon lookup uses."""
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower()


def is_caps(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 2 and all(c.isupper() for c in letters)


def first_alpha_lower(s: str) -> bool:
    for c in s:
        if c.isalpha():
            return c.islower()
    return False


def strip_seps(s: str) -> str:
    s = re.sub(r"\(\s*\)", " ", s)
    return re.sub(r"\s+", " ", s).strip(" \t,;|/-\u00b7\u2022:").strip()


def join_wrapped(base: str, addition: str) -> str:
    """Join a wrapped continuation line onto the text accumulated so far."""
    base, addition = base.rstrip(), addition.strip()
    if not addition:
        return base
    if not base:
        return addition
    if base.endswith("-") and len(base) >= 2 and base[-2].isalpha() and addition[:1].islower():
        return base + addition
    return base + " " + addition


_ACRONYMS = {"ux", "ui", "it", "qa", "hr", "vp", "ceo", "cto", "cfo", "coo", "cio", "ai",
             "ml", "bi", "pr", "seo", "sem", "crm", "erp", "sap", "aws", "gcp", "sql",
             "api", "ios", "r&d", "rh", "pmo", "sre", "nlp", "qc", "pcb", "ii", "iii", "iv"}
_SMALL_WORDS = {"of", "and", "in", "the", "for", "to", "at", "de", "du", "des", "et", "la",
                "le", "en", "a", "an", "on", "with", "y", "und"}
_COMMON_SHORT = _SMALL_WORDS | {
    "new", "art", "web", "app", "lab", "law", "tax", "car", "air", "big", "one", "two", "bay",
    "sun", "sky", "red", "top", "pro", "key", "all", "our", "job", "net", "les", "une", "par",
    "sur", "aux", "inc", "ltd", "llc", "co", "plc", "by", "any", "city", "data", "team", "lead",
    "head", "tech", "bank", "club", "shop", "life", "care", "home", "food", "east", "west",
    "day", "pay", "fit", "bar", "tv", "my", "we", "go", "up", "st", "dr", "mr", "ms", "sr", "jr"}


def smart_case(s: Optional[str]) -> Optional[str]:
    """ALL-CAPS display text -> Title Case, keeping acronyms. Mixed case is left alone."""
    if not s or not is_caps(s):
        return s
    out = []
    for i, w in enumerate(s.split()):
        lw = w.lower()
        core = re.sub(r"[^\w&]", "", lw)
        acronym = core in _ACRONYMS or (len(core) <= 4 and core not in _COMMON_SHORT
                                        and (len(core) <= 3 or not re.search(r"[aeiouy]", core)))
        if acronym or any(ch.isdigit() for ch in w):
            out.append(w)                 # IBM, KPMG, UX, 2U stay as written
        elif i and core in _SMALL_WORDS:
            out.append(lw)
        else:
            out.append("-".join(p[:1].upper() + p[1:] for p in lw.split("-")))
    return " ".join(out)


def split_top_level(text: str, seps: str = ",;") -> List[str]:
    """Split on separators that are not inside parentheses / brackets."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(depth - 1, 0)
        if ch in seps and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


# ===========================================================================
# 2. Dates
# ===========================================================================
_MONTHS_RAW = {
    1: "january jan janvier janv enero ene januar gennaio janeiro",
    2: "february feb février fevrier févr fevr fév fev febrero februar febbraio fevereiro",
    3: "march mar mars marzo märz marz março marco",
    4: "april apr avril avr abril abr aprile",
    5: "may mai mayo maggio maio",
    6: "june jun juin junio juni giugno junho",
    7: "july jul juillet juil julio juli luglio julho",
    8: "august aug août aout agosto ago",
    9: "september sept sep septembre septiembre settembre setembro",
    10: "october oct octobre octubre oktober okt ottobre outubro",
    11: "november nov novembre noviembre novembro",
    12: "december dec décembre decembre déc diciembre dic dezember dez dicembre dezembro",
}
_MONTH_NUM = {fold(name): num for num, names in _MONTHS_RAW.items() for name in names.split()}
_SEASON_NUM = {"spring": 3, "printemps": 3, "summer": 6, "ete": 6, "fall": 9, "autumn": 9,
               "automne": 9, "winter": 12, "hiver": 12}
_MON = "(?:" + "|".join(sorted({re.escape(n) for names in _MONTHS_RAW.values()
                                for n in names.split()}, key=len, reverse=True)) + ")"
_Y = r"(?:19[4-9]\d|20\d{2})"
_MONTH_Y = (rf"(?:(?:\d{{1,2}}\s*(?:st|nd|rd|th|er)?[\s\-./,]*)?{_MON}\.?,?(?:\s*-\s*|\s*)"
            rf"(?:\d{{1,2}}(?:st|nd|rd|th)?,\s*)?(?:de\s+|del\s+)?'?{_Y})")
# two-digit year after a month name: "Jun'19", "Jan '19", "Mar-19", "Oct-'23"
_MONTH_YY = rf"(?:{_MON}\.?(?:\s*-?\s*'\s*|-)\d{{2}}(?![\d/.]))"
_NUM_FULL = rf"(?:\d{{1,2}}[/.\-]\d{{1,2}}[/.\-]{_Y})"
_NUM_MY = rf"(?:(?:0?[1-9]|1[0-2])[/.\-]{_Y})"
_NUM_YM = rf"(?:{_Y}[/.](?:0[1-9]|1[0-2])(?!\d))"
_SEASON = rf"(?:(?:spring|summer|fall|autumn|winter|printemps|été|ete|automne|hiver)\s+{_Y})"
_SINGLE = rf"(?:{_MONTH_Y}|{_MONTH_YY}|{_NUM_FULL}|{_NUM_MY}|{_NUM_YM}|{_SEASON}|{_Y})"
_PRESENT = (r"(?:(?:till|to)\s+(?:date|now|present|today)|still(?:\s+(?:continu\w*|working))?|"
            r"continu(?:e|ing)|onwards?|currently\s+working|present|currently|current|now|ongoing|today|date|actuellement|actuel|"
            r"aujourd'?\s?hui|ce\s+jour|en\s+cours|pr[ée]sent|maintenant|heute|jetzt|"
            r"actualidad|actualmente|presente|actual|atual|oggi|attuale|in\s+corso)")
_SEP = (r"(?:\s*(?:-{1,2}|\u2192|>|/)\s*|(?:\s+|(?<=\d))(?:to|till|until|through|thru|à|a|au|bis|hasta|"
        r"al|até|ate|fino\s+a|jusqu'(?:à|a|en))\s+)")
_G0 = r"(?<![\w.$€£#])"
_G1 = r"(?!\w)(?!\.\d)"
_RANGE_RX = re.compile(rf"{_G0}(?P<a>{_SINGLE})(?:{_SEP})(?P<b>{_SINGLE}|{_PRESENT}){_G1}"
                       r"(?:\s+till\b(?!\s*\w))?", re.I)          # "... to 25 March 2022 till."
# "2022-12 to 2023-09": year-month with a hyphen only as a range ("2011-12" alone is a
# school year, handled by _SHORT_RX)
_YM_H = r"(?:19[4-9]\d|20\d{2})-(?:0[1-9]|1[0-2])"
_YM_RANGE_RX = re.compile(rf"{_G0}(?P<a>{_YM_H})(?:{_SEP})(?P<b>{_YM_H}|{_PRESENT}){_G1}", re.I)
_MM_RX = re.compile(rf"{_G0}(?P<m1>{_MON})\.?(?:{_SEP})(?P<m2>{_MON})\.?,?\s*(?P<y>{_Y}){_G1}", re.I)
_SHORT_RX = re.compile(rf"{_G0}(?P<y1>{_Y})\s*[-/]\s*(?P<y2>\d{{2}})(?![\d/.-]){_G1}")
_SINCE_RX = re.compile(rf"(?<!\w)(?:since|from|depuis|desde|seit|dal|à\s+partir\s+de|starting)\s+"
                       rf"(?P<s>{_SINGLE}){_G1}(?:\s+(?:onwards?|(?:till|to)\s+(?:date|now|present))\b)?", re.I)
_SINGLE_RX = re.compile(rf"{_G0}(?P<s>{_SINGLE}){_G1}", re.I)
_DURATION_RX = re.compile(r"\(?\s*\d+\s*(?:\+\s*)?(?:years?|yrs?|months?|mos?|ans?|mois)"
                          r"(?:\s*,?\s*\d+\s*(?:months?|mos?|mois))?\s*\)?", re.I)


@dataclass
class DateSpan:
    raw: str
    start: Optional[Tuple[int, int]]      # (year, month) - month 0 when unknown
    end: Optional[Tuple[int, int]]
    current: bool
    is_range: bool
    pos: Tuple[int, int]

    @staticmethod
    def _iso(d: Optional[Tuple[int, int]]) -> Optional[str]:
        if not d:
            return None
        return f"{d[0]:04d}-{d[1]:02d}" if d[1] else f"{d[0]:04d}"

    @property
    def start_iso(self) -> Optional[str]:
        return self._iso(self.start)

    @property
    def end_iso(self) -> Optional[str]:
        return self._iso(self.end)

    def months(self, today: Optional[_dt.date] = None) -> Optional[int]:
        if not self.start:
            return None
        today = today or _dt.date.today()
        end = (today.year, today.month) if self.current or not self.end else self.end
        s = self.start[0] * 12 + (self.start[1] or 1)
        e = end[0] * 12 + (end[1] or 12)
        return e - s + 1 if e >= s else None


def _parse_single(s: str) -> Optional[Tuple[int, int]]:
    f = fold(s)
    years = re.findall(r"(?:19|20)\d{2}", f)
    if not years:
        m = re.fullmatch(r"\s*([a-z]+)\.?\s*-?\s*'?\s*(\d{2})\s*", f)     # "jun'19", "mar-19"
        if m and m.group(1) in _MONTH_NUM:
            yy = int(m.group(2))
            year = 2000 + yy if yy <= _dt.date.today().year % 100 + 1 else 1900 + yy
            return (year, _MONTH_NUM[m.group(1)])
        return None
    year = int(years[-1])
    m = re.search(r"(\d{1,2})[/.\-](\d{1,2})[/.\-](?:19|20)\d{2}", f)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return (year, b if b <= 12 else (a if a <= 12 else 0))
    m = re.fullmatch(r"\s*(\d{1,2})[/.\-](?:19|20)\d{2}\s*", f)
    if m:
        return (year, int(m.group(1)))
    m = re.fullmatch(r"\s*(?:19|20)\d{2}[/.-](\d{2})\s*", f)
    if m:
        return (year, int(m.group(1)))
    for tok in re.findall(r"[a-z]+", f):
        if tok in _MONTH_NUM:
            return (year, _MONTH_NUM[tok])
        if tok in _SEASON_NUM:
            return (year, _SEASON_NUM[tok])
    return (year, 0)


def find_dates(text: str) -> List[DateSpan]:
    """All dates / date ranges in ``text``, ranges first, never overlapping."""
    out: List[DateSpan] = []

    def free(a: int, b: int) -> bool:
        return all(b <= d.pos[0] or a >= d.pos[1] for d in out)

    for m in list(_YM_RANGE_RX.finditer(text)) + list(_RANGE_RX.finditer(text)):
        if not free(m.start(), m.end()):
            continue
        start = _parse_single(m.group("a"))
        end = _parse_single(m.group("b"))
        current = end is None
        if start and end and (end[0], end[1] or 12) < (start[0], start[1] or 1):
            continue                       # "2021 - 2019" is not a range
        out.append(DateSpan(m.group(0).strip(), start, end, current, True, m.span()))
    for m in _MM_RX.finditer(text):
        if free(m.start(), m.end()):
            y = int(m.group("y"))
            m1, m2 = _MONTH_NUM.get(fold(m.group("m1"))), _MONTH_NUM.get(fold(m.group("m2")))
            if m1 and m2:
                out.append(DateSpan(m.group(0).strip(), (y, m1), (y, m2), False, True, m.span()))
    for m in _SHORT_RX.finditer(text):
        if free(m.start(), m.end()):
            y1, y2 = int(m.group("y1")), int(m.group("y2"))
            y2 += (y1 // 100) * 100
            if y1 < y2 <= y1 + 15:
                out.append(DateSpan(m.group(0).strip(), (y1, 0), (y2, 0), False, True, m.span()))
    for m in _SINCE_RX.finditer(text):
        if free(m.start(), m.end()):
            out.append(DateSpan(m.group(0).strip(), _parse_single(m.group("s")), None, True,
                                True, m.span()))
    for m in _SINGLE_RX.finditer(text):
        if free(m.start(), m.end()):
            d = _parse_single(m.group("s"))
            if d:
                out.append(DateSpan(m.group(0).strip(), None, d, False, False, m.span()))
    out.sort(key=lambda d: d.pos[0])
    return out


def is_date_only(text: str) -> bool:
    """True when nothing but punctuation is left once the dates are removed."""
    ds = find_dates(text)
    if not ds:
        return False
    rest = text
    for d in sorted(ds, key=lambda d: d.pos[0], reverse=True):
        rest = rest[:d.pos[0]] + rest[d.pos[1]:]
    return not re.search(r"\w", _DURATION_RX.sub("", rest))


# ===========================================================================
# 3. Lexicons
# ===========================================================================
def _words(s: str) -> set:
    return set(s.split())


TITLE_WORDS = _words("""
engineer developer manager analyst consultant specialist director lead architect designer
scientist administrator coordinator officer intern internship trainee apprentice assistant
associate supervisor head president vp founder cofounder ceo cto cfo coo cio cmo owner partner
principal executive representative agent advisor adviser counselor therapist nurse physician
doctor surgeon pharmacist dentist attorney lawyer paralegal accountant auditor bookkeeper
controller treasurer underwriter broker trader banker teller economist statistician researcher
fellow professor lecturer instructor teacher tutor trainer coach mentor facilitator producer
editor writer copywriter author journalist reporter photographer videographer illustrator
animator artist curator librarian translator interpreter mechanic electrician plumber carpenter
welder machinist operator driver pilot chef cook baker bartender barista waiter waitress server
cashier clerk receptionist secretary buyer merchandiser planner strategist marketer recruiter
programmer coder tester technician technologist webmaster devops sre dba freelancer contractor
volunteer member chair chairman captain ambassador postdoc investigator inspector estimator
surveyor foreman laborer worker salesperson stylist guard caregiver paramedic expert
evangelist practitioner resident dean generalist employee staff student
ingenieur ingenieure developpeur developpeuse stagiaire stage alternant alternante alternance
apprenti apprentie responsable directeur directrice gerant gerante technicien technicienne
consultante analyste charge chargee assistante conseiller conseillere commercial commerciale
comptable enseignant enseignante formateur formatrice professeur chercheur chercheuse
doctorant doctorante redacteur redactrice infirmier infirmiere vendeur vendeuse serveur
serveuse ouvrier cadre concepteur conceptrice administrateur administratrice architecte
graphiste benevole presidente tresorier secretaire fondateur fondatrice associe animateur
animatrice coordinateur coordinatrice superviseur auditeur juriste avocat avocate pharmacien
medecin employe employee chef
ingeniero desarrollador gerente analista pasante practicante becario jefe tecnico consultor
entwickler leiter praktikant werkstudent berater mitarbeiter sviluppatore ingegnere
tirocinante estagiario engenheiro desenvolvedor
""")
SENIORITY_WORDS = _words("senior junior sr jr staff chief mid entry graduate deputy interim "
                         "confirme debutant adjoint")
ORG_SUFFIX = _words("inc incorporated llc ltd limited corp corporation co plc gmbh ag sarl sas "
                    "sa bv nv pvt pte llp lp srl spa oy ab kk")
ORG_WORDS = _words("""
company companies group groupe holding holdings solutions technologies systems labs lab
laboratory laboratories studio studios bank banque university universite college institute
institut school ecole academy hospital clinic clinique agency agence consulting consultancy
partners associates industries services enterprises ventures capital foundation fondation
association society societe council committee department ministry ministere government
authority bureau center centre network networks media entertainment pharmaceuticals pharma
motors airlines airways insurance assurance assurances telecom communications analytics
logistics retail foods energy electronics robotics games interactive global international
worldwide club firm cabinet startup board federal reserve program programme
""")
EMPLOYMENT_RX = re.compile(r"(?:full|part)[\s-]?time|internship|contract(?:or)?|freelance|temporary|"
                           r"seasonal|permanent|cdi|cdd|stage|alternance|apprenticeship|temps\s+"
                           r"(?:plein|partiel)|self[\s-]employed")
REMOTE_RX = re.compile(r"(?:fully\s+)?remote|hybrid|on[\s-]?site|teletravail|a\s+distance|"
                       r"work\s+from\s+home|wfh")

NAME_STOP = _words("""
resume cv curriculum vitae profile profil contact email mail phone tel mobile address adresse
linkedin github portfolio website page summary objective about me references
""")

US_STATES = _words("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT "
                   "NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC "
                   "ON QC BC AB MB SK NS NB NL PE NSW VIC QLD")
NOT_REGION_CODES = _words("AI ML BI IT QA UX UI HR PR VP II IV CS EE RD")
REGION_NAMES = {fold(x) for x in """
Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|
Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|
Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|
New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|
South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|
Wisconsin|Wyoming|Ontario|Quebec|British Columbia|Alberta|Manitoba|Nova Scotia|England|Scotland|
Wales|Northern Ireland|Bavaria|Catalonia|Ile-de-France|Karnataka|Maharashtra|Tamil Nadu|
Telangana|Kerala|Gujarat|Rajasthan|Punjab|Haryana|Uttar Pradesh|West Bengal|Andhra Pradesh|
Delhi|New South Wales|Victoria|Queensland
""".replace("\n", "").split("|") if x.strip()}
COUNTRIES = {fold(x) for x in """
Afghanistan|Albania|Algeria|Algerie|Argentina|Armenia|Australia|Austria|Azerbaijan|Bahrain|
Bangladesh|Belarus|Belgium|Belgique|Bolivia|Bosnia|Brazil|Brasil|Bulgaria|Cambodia|Cameroon|
Cameroun|Canada|Chile|China|Colombia|Costa Rica|Croatia|Cuba|Cyprus|Czech Republic|Czechia|
Denmark|Dominican Republic|Ecuador|Egypt|Egypte|El Salvador|Estonia|Ethiopia|Finland|France|
Georgia|Germany|Allemagne|Deutschland|Ghana|Greece|Guatemala|Honduras|Hong Kong|Hungary|Iceland|
India|Indonesia|Iran|Iraq|Ireland|Israel|Italy|Italie|Italia|Ivory Coast|Cote d'Ivoire|Jamaica|
Japan|Jordan|Kazakhstan|Kenya|Kuwait|Latvia|Lebanon|Liban|Libya|Libye|Lithuania|Luxembourg|
Malaysia|Mali|Malta|Mauritania|Mauritius|Mexico|Moldova|Monaco|Morocco|Maroc|Myanmar|Nepal|
Netherlands|Pays-Bas|New Zealand|Nicaragua|Niger|Nigeria|Norway|Oman|Pakistan|Palestine|Panama|
Paraguay|Peru|Philippines|Poland|Portugal|Qatar|Romania|Russia|Rwanda|Saudi Arabia|
Arabie Saoudite|Senegal|Serbia|Singapore|Slovakia|Slovenia|South Africa|South Korea|Korea|Spain|
Espagne|Espana|Sri Lanka|Sudan|Sweden|Switzerland|Suisse|Syria|Taiwan|Tanzania|Thailand|Tunisia|
Tunisie|Turkey|Turkiye|Uganda|Ukraine|United Arab Emirates|UAE|Emirats Arabes Unis|
United Kingdom|UK|Royaume-Uni|United States|USA|US|Etats-Unis|Uruguay|Uzbekistan|Venezuela|
Vietnam|Yemen|Zambia|Zimbabwe
""".replace("\n", "").split("|") if x.strip()}
MAJOR_CITIES = {fold(x) for x in """
London|Paris|Berlin|Madrid|Rome|Amsterdam|Brussels|Vienna|Zurich|Geneva|Dublin|Lisbon|Stockholm|
Oslo|Copenhagen|Helsinki|Warsaw|Prague|Budapest|Athens|Istanbul|Moscow|Dubai|Abu Dhabi|Doha|
Riyadh|Cairo|Tunis|Sfax|Sousse|Algiers|Alger|Casablanca|Rabat|Lagos|Nairobi|Johannesburg|
Cape Town|Mumbai|Delhi|New Delhi|Bangalore|Bengaluru|Hyderabad|Chennai|Pune|Kolkata|Karachi|
Lahore|Dhaka|Singapore|Hong Kong|Shanghai|Beijing|Shenzhen|Tokyo|Seoul|Bangkok|Jakarta|Manila|
Sydney|Melbourne|Auckland|Toronto|Vancouver|Montreal|Ottawa|New York|San Francisco|Los Angeles|
Chicago|Boston|Seattle|Austin|Washington|Miami|Atlanta|Dallas|Houston|Denver|Mexico City|
Sao Paulo|Buenos Aires|Bogota|Lima|Santiago|Lyon|Marseille|Toulouse|Nantes|Lille|Bordeaux|
Munich|Hamburg|Frankfurt|Barcelona|Milan|Manchester|Edinburgh
""".replace("\n", "").split("|") if x.strip()}

LANGUAGE_NAMES = {fold(x) for x in """
english french spanish german italian portuguese russian chinese mandarin cantonese japanese
korean arabic hindi dutch swedish norwegian danish finnish polish turkish greek hebrew thai
vietnamese indonesian malay filipino tagalog bengali urdu persian farsi czech romanian hungarian
ukrainian catalan swahili punjabi tamil telugu marathi gujarati kannada malayalam amazigh
berber latin serbian croatian bulgarian slovak afrikaans
anglais francais français espagnol allemand italien portugais russe chinois japonais coreen
arabe neerlandais turc grec hebreu tunisien
ingles español frances aleman italiano portugues deutsch englisch franzosisch spanisch
italienisch arabisch inglese francese spagnolo tedesco
""".split()}


def _load_languages() -> Tuple[List[str], List[str]]:
    """languages.json (editable): more names / spellings, multi-word names and level
    words, added to the built-in list. -> (multi-word names, extra level words)."""
    try:
        data = json.loads(Path(__file__).with_name("languages.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.debug("languages.json not loaded: %s", exc)
        return [], []
    names = [n for canon, aliases in data.get("languages", {}).items() for n in [canon, *aliases]]
    multi = list(data.get("multi_word", []))
    LANGUAGE_NAMES.update(fold(n).strip() for n in names + multi if n.strip())
    phrases = sorted({n for n in names + multi if len(n.split()) >= 2}, key=len, reverse=True)
    return phrases, [fold(x).strip() for x in data.get("proficiency_levels", []) if x.strip()]


_LANG_PHRASES, _LANG_LEVELS = _load_languages()
# "American Sign Language (fluent)": a known name of 2+ words at the start of an item
_LANG_PHRASE_RX = re.compile(
    r"^(" + "|".join(re.escape(p) for p in _LANG_PHRASES) + r")\b\s*(?:[(:\-,]+\s*(.*?)\)?)?$",
    re.I) if _LANG_PHRASES else None
_LANG_LEVEL_RX = re.compile(
    r"\b(?:" + "|".join(re.escape(x) for x in sorted(_LANG_LEVELS, key=len, reverse=True)) + r")\b"
) if _LANG_LEVELS else None
LEVEL_RX = re.compile(
    r"\b(native|mother\s+tongue|bilingual|fluent|proficient|professional(?:\s+working)?"
    r"(?:\s+proficiency)?|full\s+professional(?:\s+proficiency)?|limited\s+working"
    r"(?:\s+proficiency)?|working\s+(?:knowledge|proficiency)|advanced|upper[\s-]intermediate|"
    r"intermediate|elementary|basic|beginner|conversational|[abc][12]|"
    r"langue\s+maternelle|maternelle|natif|native|bilingue|courant|couramment|avance|"
    r"intermediaire|scolaire|debutant|notions|professionnel|technique|lu,?\s+ecrit|"
    r"muttersprache|fliessend|verhandlungssicher|grundkenntnisse|nativo|fluido|avanzado|"
    r"intermedio|basico|madrelingua|fluente)\b")

SKILL_TAXONOMY: Dict[str, str] = {}
for _cat, _names in {
    "programming_languages": "python|java|javascript|typescript|c|c++|c#|go|golang|rust|ruby|php|"
        "swift|kotlin|scala|matlab|perl|bash|shell|powershell|objective-c|r|dart|lua|haskell|"
        "elixir|vba|sas|julia|assembly|cobol|fortran|groovy|solidity|html|css|html5|css3|sass|less",
    "web_frameworks": "django|flask|fastapi|react|react.js|reactjs|angular|angularjs|vue|vue.js|"
        "express|express.js|spring|spring boot|rails|ruby on rails|laravel|symfony|next.js|nuxt|"
        "svelte|asp.net|.net|redux|node.js|nodejs|jquery|bootstrap|tailwind|tailwindcss|"
        "wordpress|streamlit|nestjs",
    "databases": "sql|mysql|postgresql|postgres|mongodb|redis|cassandra|dynamodb|elasticsearch|"
        "oracle|sqlite|mariadb|snowflake|redshift|bigquery|neo4j|nosql|sql server|firebase|"
        "supabase|hive|hbase|couchdb|pl/sql|t-sql",
    "cloud_platforms": "aws|azure|gcp|google cloud|heroku|digitalocean|vercel|netlify|cloudflare|"
        "vertex ai|sagemaker|lambda|s3|ec2|athena|databricks",
    "devops_tools": "docker|kubernetes|k8s|jenkins|ansible|terraform|circleci|github actions|"
        "gitlab ci|argocd|helm|vagrant|puppet|prometheus|grafana|linux|unix|nginx|apache|ci/cd",
    "data_science_ml": "pandas|numpy|scikit-learn|sklearn|tensorflow|pytorch|keras|matplotlib|"
        "seaborn|plotly|jupyter|spark|pyspark|hadoop|kafka|airflow|tableau|power bi|excel|spss|"
        "nltk|spacy|opencv|xgboost|lightgbm|mlflow|hugging face|transformers|machine learning|"
        "deep learning|nlp|computer vision|data analysis|data visualization|statistics|etl|"
        "feature engineering|time series forecasting|a/b testing|llm|langchain|scipy|dbt|looker",
    "version_control": "git|github|gitlab|bitbucket|svn|mercurial",
    "mobile": "android|ios|react native|flutter|xamarin|swiftui|ionic",
    "methodologies": "agile|scrum|kanban|waterfall|tdd|bdd|microservices|rest|rest api|graphql|"
        "grpc|jira|confluence|devops|oop|design patterns|uml",
    "testing": "pytest|unittest|selenium|junit|testng|jest|cypress|mocha|playwright|postman",
    "design_tools": "figma|sketch|adobe xd|photoshop|illustrator|indesign|after effects|"
        "premiere pro|canva|autocad|solidworks|blender|invision",
    "embedded_hardware": "arduino|esp32|raspberry pi|nodemcu|stm32|fpga|vhdl|verilog|plc|pcb|"
        "iot|embedded c|rtos|nfc",
    "business_tools": "salesforce|sap|hubspot|google analytics|ms office|microsoft office|word|"
        "powerpoint|outlook|quickbooks|sharepoint|notion|trello|asana|slack",
}.items():
    for _n in _names.split("|"):
        SKILL_TAXONOMY.setdefault(_n, _cat)
# Too ambiguous to be picked out of free text; trusted only inside a skills section.
_AMBIGUOUS_SKILLS = _words("c r go rest spring express excel swift rails ruby word less shell "
                           "lambda apache oracle s3 looker notion slack outlook unix dart lua "
                           "julia assembly statistics sketch canva react vue hive iot")
_SKILL_SCAN_RX = re.compile(
    r"(?<![\w+#.-])(" + "|".join(re.escape(k).replace(r"\ ", r"\s+") for k in
                                 sorted(SKILL_TAXONOMY, key=len, reverse=True)
                                 if k not in _AMBIGUOUS_SKILLS) + r")(?![\w+#-])", re.I)

# ---- section headers ------------------------------------------------------
_EXP_MOD = (r"(?:professional|work|working|relevant|related|industry|career|employment|job|"
            r"practical|additional|other|research|teaching|leadership|internship|clinical|"
            r"military|technical|selected|recent|previous|freelance|consulting|academic|"
            r"international|field|engineering|development|management|corporate|key|my|"
            r"organi[sz]ational|organi[sz]ation)")
_SECTION_RX: List[Tuple[str, "re.Pattern[str]"]] = [(k, re.compile(p)) for k, p in [
    ("doc_title", r"resume|cv|curriculum\s+vitae|curriculum"),
    ("summary",
     r"(?:(?:professional|career|executive|personal|brief|profile|qualifications?)\s+)?"
     r"(?:summary|profile|objectives?|overview|statement|bio|biography|introduction|"
     r"presentation|highlights)(?:\s+of\s+qualifications)?|about(?:\s+me)?|profil(?:\s+"
     r"(?:professionnel|personnel))?|a\s+propos(?:\s+de\s+moi)?|objectif(?:\s+(?:professionnel|"
     r"de\s+carriere))?|resume\s+(?:professionnel|du\s+profil)|qui\s+suis[\s-]je|career\s+"
     r"(?:goal|focus|highlights)|perfil(?:\s+profesional)?|resumen|sobre\s+mi|uber\s+mich|"
     r"profilo|kurzprofil|who\s+(?:am\s+i|i\s+am)|personal\s+profile"),
    ("volunteer",
     r"(?:volunteer(?:ing)?|voluntary|community)(?:\s+(?:experiences?|work|service|activities|"
     r"involvement|engagement))?|benevolat|engagements?(?:\s+associatifs?)?|vie\s+associative|"
     r"activites?\s+associatives?|experiences?\s+associatives?|voluntariado|ehrenamt|"
     r"social\s+work|civic\s+engagement"),
    ("education",
     r"education(?:al)?(?:\s+(?:background|history|qualifications?|and\s+training|details|record|"
     r"credentials|and\s+certifications?|and\s+qualifications?))?|academic(?:s|\s+(?:background|"
     r"history|qualifications?|record|credentials|profile|education|details))|studies|schooling|"
     r"formations?(?:\s+(?:academiques?|universitaires?|initiale|and\s+diplomes?))?|diplomes?"
     r"(?:\s+and\s+formations?)?|etudes|cursus(?:\s+(?:scolaire|universitaire|academique))?|"
     r"parcours\s+(?:academique|scolaire|universitaire)|scolarite|educacion|formacion(?:\s+"
     r"academica)?|ausbildung|bildung|studium|istruzione|formazione|educacao|formacao(?:\s+"
     r"academica)?|degrees?"),
    ("languages",
     r"languages?(?:\s+(?:skills?|proficienc(?:y|ies)|spoken|known|competenc(?:e|ies)))?|"
     r"(?:spoken|foreign)\s+languages|linguistic\s+skills|langues?(?:\s+(?:parlees|etrangeres|"
     r"vivantes))?|competences\s+linguistiques|idiomas|sprachen|sprachkenntnisse|lingue|linguas"),
    ("skills",
     r"(?:(?:technical|core|key|professional|relevant|additional|other|computer|it|software|hard|"
     r"soft|personal|interpersonal|digital|functional|transferable|main|top|general|business|"
     r"analytical|programming|design)\s+)*(?:skills?(?:\s+(?:set|summary|and\s+(?:abilities|"
     r"competenc(?:ies|es)|expertise|tools|technologies|interests|qualifications)))?|skillset|"
     r"competenc(?:ies|es|e)|proficienc(?:ies|y)|expertise|technologies|tools|toolbox|"
     r"tech(?:nology|nical)?\s+stack|stack|abilities|strengths|capabilities|know[\s-]?how)|"
     r"areas?\s+of\s+(?:expertise|strength|knowledge)|competences?(?:\s+(?:techniques?|"
     r"professionnelles?|informatiques?|cles?|personnelles?|transversales|"
     r"comportementales))?|savoir[\s-]faire|connaissances(?:\s+(?:techniques|informatiques))?|"
     r"aptitudes|atouts|outils(?:\s+(?:informatiques|techniques))?|informatique|habilidades|"
     r"competencias|conocimientos|kenntnisse|fahigkeiten|competenze|programming\s+languages|"
     r"languages\s+and\s+(?:tools|technologies|frameworks)|tools\s+and\s+(?:technologies|"
     r"frameworks)|technical\s+(?:proficiency|knowledge|summary|expertise)|frameworks(?:\s+and"
     r"\s+libraries)?|software"),
    ("projects",
     r"(?:(?:personal|academic|side|key|notable|selected|relevant|major|recent|university|school|"
     r"class|course|research|technical|software|open[\s-]source|independent|capstone|"
     r"professional|featured|engineering|data\s+science|ml)\s+)*projects?(?:\s+(?:experience|"
     r"work|portfolio|highlights|undertaken))?|projets?(?:\s+(?:academiques?|personnels?|"
     r"professionnels?|realises|universitaires?|de\s+fin\s+d'etudes))?|realisations|proyectos|"
     r"projekte|progetti|projetos|portfolio|open\s+source(?:\s+contributions?)?|hackathons?"),
    ("experience",
     rf"(?:{_EXP_MOD}\s+)*(?:experiences?|employment|work\s+history|employment\s+history|"
     rf"career\s+history|professional\s+background|background)(?:\s+(?:summary|highlights|"
     rf"details))?|internships?|stages?(?:\s+and\s+experiences?)?|experiences?\s+"
     rf"professionnelles?|parcours\s+professionnel|emplois?|experiencia(?:\s+(?:laboral|"
     rf"profesional|profissional))?|berufserfahrung|berufspraxis|esperienz[ae](?:\s+"
     rf"(?:lavorativ[ae]|professional[ei]))?|positions?\s+held|work|career|where\s+i(?:'| ha)?ve"
     rf"\s+worked|experiences?\s+(?:de\s+)?(?:stage|travail)"),
    ("certifications",
     r"(?:(?:professional|technical|relevant|online|additional|industry)\s+)*(?:certifications?|"
     r"certificates?|certificats?|licen[sc]es?|licen[sc]ures?|accreditations?|credentials|"
     r"courses?|coursework|trainings?|workshops?|seminars?|moocs?)(?:\s+and\s+(?:certifications?|"
     r"certificates?|licen[sc]es?|trainings?|courses?|workshops?|seminars?|awards?|"
     r"formations?))?|professional\s+development|continuing\s+education|formations?\s+"
     r"(?:complementaires?|continues?|professionnelles?)|zertifikate|weiterbildung|"
     r"certificaciones|cursos|certificazioni|corsi"),
    ("awards",
     r"(?:(?:key|major|notable|selected|academic|professional)\s+)?(?:honou?rs?|awards?|"
     r"achievements?|accomplishments?|distinctions?|recognitions?|scholarships?|fellowships?|"
     r"grants?|prizes?|accolades)(?:\s+and\s+(?:honou?rs?|awards?|achievements?|"
     r"accomplishments?|distinctions?|recognitions?|scholarships?|fellowships?|grants?|prizes?|"
     r"activities))?|prix(?:\s+and\s+distinctions)?|recompenses|realisations\s+cles|logros|"
     r"premios|auszeichnungen|riconoscimenti"),
    ("publications",
     r"(?:(?:selected|recent|research|peer[\s-]reviewed|journal|conference)\s+)*(?:publications?|"
     r"papers?|articles?|patents?|talks?|presentations?|conferences?)(?:\s+and\s+(?:publications?"
     r"|papers?|patents?|talks?|presentations?))?|research(?:\s+(?:interests?|work|papers?))?|"
     r"communications"),
    ("activities",
     r"(?:(?:extra[\s-]?curricular|co[\s-]?curricular|leadership|campus|student|professional)"
     r"\s+)?(?:activities|involvement|affiliations?|memberships?|organizations?|associations?|"
     r"leadership)(?:\s+and\s+(?:activities|involvement|leadership|affiliations?|memberships?|"
     r"societies|honors|awards|interests))?|extra[\s-]?curriculars?|activites?(?:\s+(?:extra"
     r"[\s-]?scolaires?|para[\s-]?scolaires?|extra[\s-]?professionnelles?))?|positions\s+of\s+"
     r"responsibility"),
    ("interests",
     r"(?:personal\s+)?(?:interests?|hobbies|pastimes|passions?)(?:\s+and\s+(?:interests?|"
     r"hobbies|activities|passions?))?|centres?\s+d'?\s*interets?|loisirs(?:\s+and\s+(?:interets|"
     r"passions|activites))?|interets|intereses|aficiones|hobbys|interessen|interessi|"
     r"outside\s+interests|activities\s+and\s+interests"),
    ("references", r"references?|referees|referents?|referenzen|referencias|recommendations?"),
    ("contact",
     r"contacts?(?:\s+(?:info(?:rmation)?|details|me))?|personal\s+(?:info(?:rmation)?|details|"
     r"data|particulars)|coordonnees|informations?\s+personnelles?|infos?\s+personnelles?|"
     r"etat\s+civil|contacto|kontakt|contatti|datos\s+personales|personliche\s+daten|links|"
     r"social(?:\s+(?:media|links|networks|profiles))?|online\s+(?:presence|profiles?)|"
     r"get\s+in\s+touch|reach\s+me|reseaux\s+sociaux|address|details"),
    ("other",
     r"(?:additional|other|further|supplementary|miscellaneous|general|more)\s+"
     r"(?:info(?:rmation)?|details|data)|miscellaneous|misc|divers|autres?(?:\s+informations?)?|"
     r"informations?\s+(?:complementaires?|additionnelles?|diverses)|sonstiges|otros(?:\s+datos)?"
     r"|varios|additional"),
]]


def _norm_heading(text: str) -> str:
    t = fold(text).replace("&", " and ").replace("+", " and ")
    t = re.sub(r"^[\W\d_]+", "", t)
    t = re.sub(r"[\s:;.\-_|*#=~>]+$", "", t)
    t = re.sub(r"[^\w\s'/-]", " ", t)
    t = re.sub(r"\s*/\s*", " / ", t)
    t = re.sub(r"\b(?:et|y|und)\b", "and", t)
    return re.sub(r"\s+", " ", t).strip()


_HEAD_YEARS_RX = re.compile(r"(?i)\(?\s*[:\-]*\s*\+?\s*\d+(?:\.\d+)?\s*\+?\s*(?:years?|yrs?|months?)\b"
                            r"(?:\s*(?:and|,)?\s*\d+\s*(?:months?|mos?))?\s*\)?")
_EXP_HEAD_RX = re.compile(
    r"(?:(?:total|overall|work(?:ing)?|job|prof+es+ional|organi[sz]ational|industr(?:y|ial)|corporate|"
    r"employment|career|relevant|past|previous|current|on|and)\s*)*exp[ei]r[ie]+[ae]?nces?"
    r"(?:\s*(?:details?|summary|profile|history|highlights|in\s+brief|and\s+(?:certifications?|internships?|training)))?")


def _experience_heading(text: str) -> bool:
    """Headings the main pattern misses: "TOTAL EXPERIENCE (+7 YEARS): -", "WORKINGEXPERIENCE",
    "PROFFESSIONAL EXPERIENCE", "Organizational Experience", "Work Experience 1 :"."""
    s = (text or "").strip()
    if len(s) > 60 or len(s.split()) > 8:
        return False
    bare = _HEAD_YEARS_RX.sub(" ", s)
    # "Total experience: 14 years" inside a profile is a fact, not a heading
    if bare != s and not (is_caps(s) or re.match(r"(?i)\s*(?:work\s+|professional\s+)?experience\b", s)):
        return False
    t = re.sub(r"[\s\d:;.\-_|*#=~>]+$", "", _norm_heading(bare))
    return bool(t) and bool(_EXP_HEAD_RX.fullmatch(t))


def classify_heading(text: str) -> Optional[str]:
    """Canonical section for a header-shaped piece of text, or None."""
    if _experience_heading(text):
        return "experience"
    t = _norm_heading(text)
    if not t or len(t) > 48 or len(t.split()) > 6 or re.search(r"\d", t):
        return None
    for kind, rx in _SECTION_RX:
        if rx.fullmatch(t):
            return kind
    parts = [p for p in re.split(r"\s+(?:and|/)\s+|\s*,\s*", t) if p]
    if 2 <= len(parts) <= 3:
        kinds = [next((k for k, rx in _SECTION_RX if rx.fullmatch(p)), None) for p in parts]
        if all(kinds):
            return kinds[0]
    return None


# ---- education --------------------------------------------------------------
_OF_LIST = (r"(?:sciences?|arts|engineering|technology|business\s+administration|business|"
            r"commerce|laws?|fine\s+arts|education|design|medicine|philosophy|architecture|"
            r"applied\s+sciences?|computer\s+applications|public\s+health|public\s+administration"
            r"|music|nursing|pharmacy|social\s+work|management|finance|accounting)")
DEGREE_LONG_RX = re.compile(
    rf"(?<![A-Za-z])(?:(?:professional|executive|honou?rs|integrated|research|applied)\s+)?(?:"
    rf"bachelor(?:'?s)?(?:\s+degree)?(?:\s+of\s+{_OF_LIST})?"
    rf"|master\s+(?:professionnel|de\s+recherche|recherche|sp[ée]cialis[ée])"
    rf"|masters?(?:'s)?(?:\s+degree)?(?:\s+of\s+{_OF_LIST})?"
    rf"|doctor\s+of\s+{_OF_LIST}|doctorate|doctorat|ph\.?\s?d\.?"
    rf"|associate(?:'?s)?(?:\s+degree|\s+of\s+{_OF_LIST})"
    rf"|licence(?:\s+(?:professionnelle|appliqu[ée]e|fondamentale|nationale))?"
    rf"|mast[eè]re(?:\s+(?:professionnel|sp[ée]cialis[ée]|de\s+recherche))?|ma[iî]trise"
    rf"|dipl[oô]me(?:\s+national)?(?:\s+d['e]\s*ing[ée]nieur|\s+universitaire(?:\s+de\s+"
    rf"technologie)?)?"
    rf"|cycle\s+(?:d')?(?:ing[ée]nieur|pr[ée]paratoire)|classes?\s+pr[ée]paratoires?"
    rf"|engineer(?:ing|'?s)?\s+degree|baccalaur[ée]at|bac\s*\+\s*\d"
    rf"|high\s+school(?:\s+diploma)?|secondary\s+school(?:\s+certificate)?|a[- ]levels?|gcse"
    rf"|abitur|post[- ]?graduate(?:\s+(?:diploma|certificate|degree))?"
    rf"|graduate\s+(?:diploma|certificate)|diploma|nanodegree|bootcamp"
    rf"|licenciatura|grado\s+en|m[aá]ster\s+en|maestr[ií]a|laurea(?:\s+(?:magistrale|triennale))?"
    rf")(?![A-Za-z])", re.I)
DEGREE_ABBR_RX = re.compile(
    r"(?<![A-Za-z.])(?:[FST]\.?\s?Y\.?\s?(?=[BM]))?"          # F.Y./S.Y./T.Y. (Indian year prefix)
    r"(?:S\.S\.C\.?|H\.S\.C\.?|SSC|HSC|Ph\.?\s?D\.?|D\.?Phil\.?|M\.?B\.?A\.?|B\.?B\.?A\.?|M\.?Sc\.?|B\.?Sc\.?|"
    r"M\.?Eng\.?|B\.?Eng\.?|M\.?Tech\.?|B\.?Tech\.?|M\.?Phil\.?|M\.?Ed\.?|B\.?Ed\.?|Ed\.?D\.?|"
    r"LL\.?[BM]\.?|M\.?F\.?A\.?|B\.?F\.?A\.?|M\.?P\.?H\.?|M\.?P\.?A\.?|B\.?C\.?A\.?|M\.?C\.?A\.?|"
    r"B\.?Com\.?|M\.?Com\.?|B\.?Arch\.?|D\.?B\.?A\.?|BTS|DUT|DEUG|DEUST|DESS|HND|GED|"
    r"A\.A\.S\.?|B\.S\.?|B\.A\.?|M\.S\.?|M\.A\.?|B\.E\.?|M\.E\.?|A\.A\.?|A\.S\.?|J\.D\.?|M\.D\.?|"
    # Indian degrees / diplomas
    r"PGDBM|PGDCA|PGDM|P\.G\.D\.?M\.?|MMS|BMS|BBM|BBI|BAF|BMM|BHM|MBBS|BDS|BAMS|BHMS|ITI|"
    r"B\.?\s?Pharm\.?|M\.?\s?Pharm\.?|D\.?\s?Pharm\.?|SSLC|PUC"
    r")(?![A-Za-z])")
# lower / mixed case with a dot or hyphen ("B.com", "b-Tech", "m.sc") and Indian school
# levels ("12 th Science", "10th", "Matriculation", "Higher Secondary")
DEGREE_INDIAN_RX = re.compile(
    r"(?i)(?<![A-Za-z])(?:[bm][.\-]\s?(?:com|tech|sc|e|pharm|ed|arch|cs)\.?"
    r"|(?:10|12)\s*(?:th|std\.?)|(?:post[\s\-]*)?matriculation|higher\s+secondary"
    r"|senior\s+secondary|10\s?\+\s?2|H\.?S\.?C\.?|S\.?S\.?C\.?|matric(?:ulate)?"
    r"|(?:metric|intermediate)(?=\s+(?:from|in|passed|exam))|(?:X|XII)(?:th|\s+std)\b)(?![A-Za-z])")
DEGREE_BARE_RX = re.compile(r"^(?:BS|BA|MS|MA|BE|ME|AS|AA)(?=\s+(?:in\b|of\b|[A-Z])|\s*,|\s*$)")
_LEVELS = [                       # whole words first; abbreviations are looked up exactly
    ("doctorate", r"\b(?:doctor\w*|ph\.?\s?d)\b"),
    ("high_school", r"\b(?:high school|secondary|baccalaureat|a[- ]levels?|gcse|abitur|"
                    r"(?:10|12)\s*(?:th|std)|10\s?\+\s?2|matric\w*|metric|intermediate|sslc|puc|xii?th|"
                    r"h\.?s\.?c|s\.?s\.?c)\b"),
    ("master", r"\b(?:masters?|mastere|maitrise|maestria|magistrale|post[- ]?graduate|"
               r"ingenieur|engineer\w*)\b"),
    ("bachelor", r"\b(?:bachelors?|licence|licenciatura|grado|laurea|triennale)\b"),
    ("associate", r"\b(?:associates?|preparatoires?)\b"),
    ("diploma", r"\b(?:diploma|diplome|certificate|nanodegree|bootcamp)\b"),
]
_LEVEL_ABBR = {
    "doctorate": _words("phd dphil edd dba jd md"),
    "master": _words("mba msc ms ma meng mtech mphil med llm mfa mph mpa mca mcom me dess "
                     "pgdm pgdbm mms mpharm"),
    "bachelor": _words("bba bsc bs ba beng btech bed llb bfa bca bcom barch be "
                       "bms bbm bbi baf bmm bhm mbbs bds bams bhms bpharm bcs"),
    "diploma": _words("pgdca iti dpharm"),
    "associate": _words("aa as aas bts dut deug deust hnd"),
    "high_school": _words("ged ssc hsc"),
}
INSTITUTION_RX = re.compile(
    r"(?i)(?<![A-Za-z])(?:universit(?:y|é|e|ät|at|à|a)|universidad|universidade|college|coll[eè]ge|"
    r"institut[eo]?s?|school|[ée]cole|academy|acad[ée]mie|polytechni(?:c|que)|politecnico|"
    r"facult[yé]|faculdade|facultad|lyc[ée]e|hochschule|conservatoire|seminary|"
    r"(?-i:Board|BOARD)|cbse|icse|instiute|institue|insitute|intitute|"
    r"chartered\s+accountants|company\s+secretaries|cost\s+accountants|icai|icsi|icwai|"
    r"vidyap(?:i|ee)th|(?:maha)?vidyalaya?|vidya\s+mandir|vidyalay|shala|vidyamandir)(?![A-Za-z])")
INSTITUTION_ACR_RX = re.compile(
    r"\b(?:MIT|IIT|NIT|UCLA|USC|NYU|CMU|ETH|EPFL|KAIST|ISET|INSAT|ENIT|ENSI|ESPRIT|ENSIT|IHEC|"
    r"ENSTA|INSA|HEC|ESSEC|LSE|UCL|KTH|Caltech|Georgia\s+Tech|Virginia\s+Tech|SUP'?COM)\b")
GPA_RX = re.compile(r"(?i)\b(?:c?gpa|grade(?:\s+point\s+average)?|moyenne|average|score)\s*"
                    r"[:\-]?\s*(\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?\s*%?)")
_GPA_BARE_RX = re.compile(r"[0-4]\.\d{1,2}(?:\s*/\s*[45](?:\.0+)?)?")
FIELD_WORDS = _words("""
science sciences engineering arts business mathematics maths physics economics computer
computing informatique genie management finance law medicine biology chemistry psychology
design marketing statistics studies administration technology technologies systems accounting
literature history philosophy sociology communication communications electronics mechanics
mechanical electrical civil software data robotics architecture nursing education gestion
commerce droit telecommunications analytics linguistics journalism
""")


def find_degree(text: str) -> Optional[Tuple[int, int, str]]:
    """(start, end, level) of the first degree phrase in ``text``."""
    best = None
    for rx in (DEGREE_LONG_RX, DEGREE_ABBR_RX, DEGREE_BARE_RX, DEGREE_INDIAN_RX):
        m = rx.search(text)
        if m and (best is None or m.start() < best.start()):
            best = m
    if not best:
        return None
    return best.start(), best.end(), _degree_level(best.group(0))


def _degree_level(phrase: str) -> str:
    f = fold(phrase).strip()
    m = re.search(r"bac\s*\+\s*(\d)", f)
    if m:
        return {"2": "associate", "3": "bachelor"}.get(m.group(1), "master")
    for level, pat in _LEVELS:
        if re.search(pat, f):
            return level
    abbr = re.sub(r"[^a-z]", "", f)
    abbr = re.sub(r"^[fst]y(?=[bm])", "", abbr)            # "T.Y.B.B.A." -> bba
    return next((lv for lv, names in _LEVEL_ABBR.items() if abbr in names), "other")


def has_institution(text: str) -> bool:
    return bool(INSTITUTION_RX.search(text) or INSTITUTION_ACR_RX.search(text))


# ===========================================================================
# 4. Line model
# ===========================================================================
@dataclass
class Line:
    """One visual line of the document, with whatever typography is known.

    ``text`` holds the cells of the line separated by TAB: two pieces of text
    on the same baseline but far apart ("Company<TAB>Jan 2020 - Present").
    """
    text: str
    page: int = 0
    col: int = 0
    x0: float = 0.0
    x1: float = 0.0
    top: float = 0.0
    bottom: float = 0.0
    size: float = 0.0
    bold: bool = False
    italic: bool = False
    font: str = ""
    lead_size: float = 0.0
    lead_bold: bool = False
    lead_font: str = ""
    marker: str = ""              # "glyph" | "gfx" | "num" | ""
    heading: bool = False         # DOCX heading style / markdown '#'
    label: bool = False           # came from a label sidebar
    blank_before: bool = False
    pitch: float = 0.0            # distance to the previous line's top
    segs: list = field(default_factory=list, repr=False)
    table: Optional[Dict[str, Any]] = field(default=None, repr=False, compare=False)  # resume_tables record
    _dates: Optional[List[DateSpan]] = field(default=None, repr=False, compare=False)

    @property
    def cells(self) -> List[str]:
        return [c for c in self.text.split(TAB) if c.strip()]

    @property
    def flat(self) -> str:
        return re.sub(r"\s+", " ", self.text.replace(TAB, " ")).strip()

    @property
    def dates(self) -> List[DateSpan]:
        if self._dates is None:
            self._dates = find_dates(self.flat)
        return self._dates

    @property
    def nwords(self) -> int:
        return len(self.flat.split())

    def with_text(self, text: str, **kw) -> "Line":
        return dataclasses.replace(self, text=text, _dates=None, **kw)


@dataclass
class Document:
    lines: List[Line]
    links: List[str] = field(default_factory=list)
    styled: bool = False          # font sizes / weights are meaningful
    meta: Dict[str, Any] = field(default_factory=dict)


def _is_bullet_token(tok: str) -> bool:
    return 0 < len(tok) <= 2 and all(c in BULLET_GLYPHS or _PUA.match(c) for c in tok)


def _split_text_bullet(text: str) -> Tuple[str, str]:
    """(marker, rest) for a raw text line that may start with a bullet glyph or number."""
    s = text.lstrip()
    if not s:
        return "", s
    if s[0] in STRONG_BULLETS or _PUA.match(s[0]):
        return "glyph", s[1:].lstrip(" \t")
    m = re.match(r"^(?:[-*]|o(?=\s+[A-Z]))\s+(?=\S)", s)
    if m:
        return "glyph", s[m.end():]
    m = re.match(r"^\(?\d{1,2}[.)]\s+(?=\S)", s)
    if m:
        return "num", s[m.end():]
    return "", s


def _collapse_letter_spacing(text: str) -> str:
    """'J O H N   D O E' -> 'JOHN DOE' (word breaks are the wider gaps)."""
    toks = text.split()
    if len(toks) < 4 or sum(1 for t in toks if len(t) == 1 and t.isalpha()) < 0.7 * len(toks):
        return text
    groups = [g for g in re.split(r"\s{2,}", text.strip()) if g]
    if len(groups) == 1:
        return "".join(toks)
    return " ".join(g.replace(" ", "") for g in groups)


def lines_from_text(text: str) -> List[Line]:
    """Plain text -> Lines. Indentation, blank lines, tabs and '#' headings are kept."""
    out: List[Line] = []
    blank = False
    for i, raw in enumerate(clean_text(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")):
        raw = _PUA.sub("\u2022", raw.expandtabs(4) if "\t" not in raw.strip() else raw)
        if not re.search(r"\w", raw):
            blank = True
            continue
        indent = len(raw) - len(raw.lstrip(" \t"))
        body = raw.strip()
        heading = False
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*$", body)
        if m:
            heading, body = True, m.group(1)
        bold = False
        m = re.fullmatch(r"(\*\*|__)(.+?)\1:?", body)
        if m:
            bold, body = True, m.group(2)
        body = re.sub(r"(\*\*|__)(.+?)\1", r"\2", body)
        marker, body = _split_text_bullet(body)
        body = _collapse_letter_spacing(body)
        cells = [c.strip() for c in re.split(r"\t+|\s{3,}", body) if re.search(r"\w", c)]
        if not cells:
            continue
        out.append(Line(TAB.join(cells), x0=indent * 5.0, top=i * 20.0, bottom=i * 20.0 + 10,
                        bold=bold or heading, lead_bold=bold or heading, heading=heading,
                        marker=marker, blank_before=blank))
        blank = False
    return out


# ===========================================================================
# 5. PDF extraction and layout analysis
# ===========================================================================
@dataclass
class _W:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float
    font: str

    @property
    def cy(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def h(self) -> float:
        return max(self.bottom - self.top, 1.0)


_BOLD_RX = re.compile(r"bold|black|heavy|semib|demi|extrab|ultra|medium", re.I)
_ITALIC_RX = re.compile(r"italic|oblique|ital\b|[-_]it\b", re.I)


def _cluster_rows(words: List[_W]) -> List[List[_W]]:
    """Group words that share a baseline (their vertical centres agree)."""
    rows: List[Dict[str, Any]] = []
    for w in sorted(words, key=lambda w: (w.cy, w.x0)):
        best = None
        for r in rows[-8:]:
            tol = max(1.5, 0.45 * min(w.h, r["h"]))
            d = abs(w.cy - r["cy"])
            if d <= tol and (best is None or d < abs(w.cy - best["cy"])):
                best = r
        if best is None:
            rows.append({"cy": w.cy, "h": w.h, "ws": [w]})
        else:
            best["ws"].append(w)
            best["cy"] = sum(x.cy for x in best["ws"]) / len(best["ws"])
            best["h"] = min(best["h"], w.h)
    rows.sort(key=lambda r: r["cy"])
    return [sorted(r["ws"], key=lambda w: w.x0) for r in rows]


def _mode_size(ws: List[_W]) -> float:
    c: Counter = Counter()
    for w in ws:
        c[round(w.size, 1)] += len(w.text)
    return c.most_common(1)[0][0] if c else 0.0


def _seg_text(ws: List[_W]) -> str:
    """Text of one segment; letter-spaced runs ('J O H N  D O E') are collapsed."""
    if len(ws) >= 4 and sum(1 for w in ws if len(w.text) <= 2 and w.text.isalpha()) >= 0.7 * len(ws):
        gaps = sorted(b.x0 - a.x1 for a, b in zip(ws, ws[1:]))
        med = gaps[len(gaps) // 2]
        out = ws[0].text
        for a, b in zip(ws, ws[1:]):
            gap = b.x0 - a.x1
            out += (" " if gap > max(1.7 * med, med + 4) else "") + b.text
        return out
    return " ".join(w.text for w in ws)


def _build_lines(words: List[_W], marks: List[Tuple[float, float, float]], page: int) -> List[Line]:
    """Words of one column -> Lines (bullets stripped, cells split on wide gaps)."""
    lines: List[Line] = []
    pending = ""
    for ws in _cluster_rows(words):
        marker = ""
        first = ws[0].text
        if _is_bullet_token(first):
            marker, ws = "glyph", ws[1:]
            if not ws:
                pending = "glyph"
                continue
        elif first[0] in STRONG_BULLETS and len(first) > 1:
            ws = [dataclasses.replace(ws[0], text=first[1:])] + ws[1:]
            marker = "glyph"
        elif re.fullmatch(r"\(?\d{1,2}[.)]", first) and len(ws) > 1:
            marker, ws = "num", ws[1:]
        if pending and not marker:
            marker = pending
        pending = ""

        size = _mode_size(ws)
        thr = max(8.0, 0.9 * size)
        segs_w: List[List[_W]] = [[ws[0]]]
        for a, b in zip(ws, ws[1:]):
            if b.x0 - a.x1 > thr:
                segs_w.append([b])
            else:
                segs_w[-1].append(b)
        segs = []
        for sw in segs_w:
            txt = _seg_text(sw)
            if not re.search(r"\w", txt):
                continue
            nchars = sum(len(w.text) for w in sw) or 1
            font = Counter(w.font for w in sw).most_common(1)[0][0]
            segs.append({
                "x0": sw[0].x0, "x1": sw[-1].x1, "text": txt, "size": _mode_size(sw),
                "font": font,
                "bold": sum(len(w.text) for w in sw if _BOLD_RX.search(w.font)) / nchars >= 0.6,
                "italic": sum(len(w.text) for w in sw if _ITALIC_RX.search(w.font)) / nchars >= 0.6,
                "lead_bold": bool(_BOLD_RX.search(sw[0].font)),
                "lead_size": round(sw[0].size, 1), "lead_font": sw[0].font,
            })
        if not segs:
            continue
        main = [w for w in ws if abs(w.size - size) < 0.6] or ws
        nchars = sum(len(w.text) for w in ws) or 1
        line = Line(
            TAB.join(s["text"] for s in segs), page=page,
            x0=segs[0]["x0"], x1=segs[-1]["x1"],
            top=min(w.top for w in main), bottom=max(w.bottom for w in main), size=size,
            bold=sum(len(w.text) for w in ws if _BOLD_RX.search(w.font)) / nchars >= 0.6,
            italic=sum(len(w.text) for w in ws if _ITALIC_RX.search(w.font)) / nchars >= 0.6,
            font=Counter(w.font for w in ws).most_common(1)[0][0],
            lead_size=segs[0]["lead_size"], lead_bold=segs[0]["lead_bold"],
            lead_font=segs[0]["lead_font"], marker=marker, segs=segs)
        if not line.marker:
            for mx1, mcy, _ in marks:
                if line.top - 1 <= mcy <= line.bottom + 1 and -1.5 <= line.x0 - mx1 <= 28:
                    line.marker = "gfx"
                    break
        lines.append(line)
    return lines


def _find_gutter(rows: List[List[_W]], x_lo: float, x_hi: float) -> Optional[Tuple[float, set]]:
    """Find a vertical whitespace band that almost no row crosses.

    Returns (cut_x, indices of the rows that do span it) or None.
    """
    width = x_hi - x_lo
    if len(rows) < 10 or width < 250:
        return None
    n = int(width) + 2
    cover = [0] * n
    for ws in rows:
        seen = bytearray(n)
        for w in ws:
            a, b = max(0, int(w.x0 - x_lo)), min(n - 1, int(w.x1 - x_lo))
            for x in range(a, b + 1):
                seen[x] = 1
        for x in range(n):
            cover[x] += seen[x]
    tol = max(2, int(len(rows) * 0.15))
    lo, hi = int(width * 0.12), int(width * 0.88)
    best, best_score = None, 0.0
    x = lo
    while x < hi:
        if cover[x] > tol:
            x += 1
            continue
        a = x
        while x < hi and cover[x] <= tol:
            x += 1
        if x - a < 9:
            continue
        mn = min(cover[a:x])
        cands = [i for i in range(a, x) if cover[i] == mn]
        cut = x_lo + cands[len(cands) // 2]
        gap_w = len(cands)
        span, n_left, n_right = set(), 0, 0
        for i, ws in enumerate(rows):
            left = [w for w in ws if (w.x0 + w.x1) / 2 < cut]
            right = [w for w in ws if (w.x0 + w.x1) / 2 >= cut]
            if any(w.x0 < cut < w.x1 for w in ws):
                span.add(i)
                continue
            if left and right:
                a, b = max(left, key=lambda w: w.x1), min(right, key=lambda w: w.x0)
                if b.x0 - a.x1 < max(4.0, 0.5 * max(a.size, b.size)):
                    span.add(i)          # just a word space that happens to sit on the cut
                    continue
            n_left += bool(left)
            n_right += bool(right)
        if min(n_left, n_right) < 2:
            continue
        score = min(n_left, n_right) * min(gap_w, 40)
        if score > best_score:
            best, best_score = (cut, span), score
    return best


def _aligned_fraction(minor: List[Line], major: List[Line]) -> float:
    if not minor:
        return 0.0
    tops = [m.top for m in major]
    return sum(1 for l in minor if any(abs(l.top - t) <= 2.0 for t in tops)) / len(minor)


def _merge_label_blocks(lines: List[Line]) -> List[Line]:
    """Join a label wrapped over two short lines ('PROFESSIONAL' / 'EXPERIENCE')."""
    out: List[Line] = []
    for l in lines:
        if out and l.top - out[-1].bottom < 0.8 * max(l.size, 6) and out[-1].nwords <= 3:
            prev = out[-1]
            out[-1] = prev.with_text(prev.flat + " " + l.flat, bottom=l.bottom,
                                     x1=max(prev.x1, l.x1))
        else:
            out.append(l)
    return out


def _column_mode(left: List[Line], right: List[Line]) -> str:
    """How two side-by-side groups of lines relate: 'label', 'cols' or 'none'."""
    if not left or not right:
        return "none"
    minor, major, minor_is_left = (left, right, True) if len(left) <= len(right) else (right, left, False)
    sparse = len(minor) <= 0.5 * len(major)
    if minor_is_left and len(minor) <= max(3, 0.4 * len(major)):
        blocks = _merge_label_blocks(minor)
        known = sum(1 for b in blocks if classify_heading(b.flat)) / len(blocks)
        short = all(b.nwords <= 4 for b in blocks)
        if known >= 0.6 or (short and len(blocks) <= 14
                            and _aligned_fraction(blocks, major) >= 0.75):
            return "label"
    if sparse and _aligned_fraction(minor, major) >= 0.75:
        meta = sum(1 for l in minor if is_date_only(l.flat) or parse_location(l.flat)) / len(minor)
        if meta >= 0.5:
            return "none"                 # a column of dates / places beside the entries
    if len(minor) < 4:
        return "none"
    lo = max(min(l.top for l in left), min(l.top for l in right))
    hi = min(max(l.bottom for l in left), max(l.bottom for l in right))
    if hi - lo < 5 * max(minor[0].size, 8):
        return "none"                     # stacked, not side by side
    return "cols"


def _layout_region(words: List[_W], marks, page: int, depth: int = 0) -> List[Dict[str, Any]]:
    """Recursively split a region into column blocks: [{x0, x1, lines}]."""
    def single() -> List[Dict[str, Any]]:
        return [{"x0": min(w.x0 for w in words), "x1": max(w.x1 for w in words),
                 "lines": _build_lines(words, marks, page)}]

    if depth >= 2 or len(words) < 40:
        return single()
    rows = _cluster_rows(words)
    x_lo, x_hi = min(w.x0 for w in words), max(w.x1 for w in words)
    found = _find_gutter(rows, x_lo, x_hi)
    if not found:
        return single()
    cut, span_idx = found
    span_w = [w for i in span_idx for w in rows[i]]
    rest = [w for i, r in enumerate(rows) if i not in span_idx for w in r]
    left_w = [w for w in rest if (w.x0 + w.x1) / 2 < cut]
    right_w = [w for w in rest if (w.x0 + w.x1) / 2 >= cut]
    if not left_w or not right_w:
        return single()
    left, right = _build_lines(left_w, marks, page), _build_lines(right_w, marks, page)
    mode = _column_mode(left, right)
    if mode == "none":
        return single()
    if mode == "label":
        labels = [l.with_text(l.text, label=True) for l in _merge_label_blocks(left)]
        merged = sorted(right + _build_lines(span_w, marks, page) if span_w else right,
                        key=lambda l: l.top)
        for lab in labels:
            pos = next((i for i, l in enumerate(merged) if l.top >= lab.top - 3), len(merged))
            merged.insert(pos, lab)
        return [{"x0": x_lo, "x1": x_hi, "lines": merged}]
    blocks = (_layout_region(left_w, marks, page, depth + 1)
              + _layout_region(right_w, marks, page, depth + 1))
    if span_w:
        widest = max(blocks, key=lambda b: b["x1"] - b["x0"])
        widest["lines"] = sorted(widest["lines"] + _build_lines(span_w, marks, page),
                                 key=lambda l: l.top)
    return blocks


def _grid_is_rowwise(run: List[Line], cols: List[float]) -> bool:
    """A grid whose column is all dates / levels / 'Key:' labels is a table: keep rows."""
    for c in cols:
        cells = [s["text"] for l in run for s in l.segs if abs(s["x0"] - c) <= 4]
        if not cells:
            continue
        meta = sum(1 for t in cells if is_date_only(t) or t.rstrip().endswith(":")
                   or LEVEL_RX.fullmatch(fold(t).strip(" ().")) or re.fullmatch(r"[\d\s.,%/+-]+", t))
        if meta >= 0.5 * len(cells):
            return True
    return False


def _apply_grids(lines: List[Line]) -> List[Line]:
    """Consecutive rows whose cells start at the same x positions form a grid.

    Unless a column is pure metadata, the grid is re-read column by column so
    that "Category / items" pairs stacked in each column stay together.
    """
    out: List[Line] = []
    i, n = 0, len(lines)
    while i < n:
        l = lines[i]
        if len(l.segs) >= 2:
            cols = [s["x0"] for s in l.segs]
            j = i
            while j + 1 < n:
                nx = lines[j + 1]
                if len(nx.segs) < 2 or nx.top - lines[j].bottom > 3 * max(l.size, 8):
                    break
                xs = [s["x0"] for s in nx.segs]
                fits = all(any(abs(x - c) <= 4 for c in cols) for x in xs)
                covers = all(any(abs(x - c) <= 4 for x in xs) for c in cols)
                if abs(xs[0] - cols[0]) > 4 or not (fits or covers):
                    break
                cols += [x for x in xs if not any(abs(x - c) <= 4 for c in cols)]
                j += 1
            if j > i:
                run, cols = lines[i:j + 1], sorted(cols)
                if _grid_is_rowwise(run, cols):
                    out.extend(run)
                else:
                    for ci, c in enumerate(cols):
                        shift = c - cols[0]      # every column reads as if it were the first
                        for r in run:
                            for s in r.segs:
                                if abs(s["x0"] - c) <= 4:
                                    out.append(r.with_text(
                                        s["text"], x0=s["x0"] - shift, x1=s["x1"] - shift,
                                        size=s["size"],
                                        bold=s["bold"], italic=s["italic"], font=s["font"],
                                        lead_bold=s["lead_bold"], lead_size=s["lead_size"],
                                        lead_font=s["lead_font"], segs=[s],
                                        marker=r.marker if ci == 0 else ""))
                i = j + 1
                continue
        out.append(l)
        i += 1
    return out


def _finish_streams(streams: Dict[int, List[Line]]) -> List[Line]:
    """Number the columns, compute line pitch / blank-line flags, flatten."""
    out: List[Line] = []
    for col in sorted(streams):
        prev: Optional[Line] = None
        for l in streams[col]:
            l.col = col
            if prev is not None and prev.page == l.page and l.top > prev.top:
                l.pitch = l.top - prev.top
                l.blank_before = l.pitch > 1.75 * max(prev.size, l.size, 6) + 2
            else:
                l.pitch, l.blank_before = 0.0, prev is not None
            out.append(l)
            prev = l
    return out


def _pdf_words(page) -> Tuple[List[_W], List[Tuple[float, float, float]]]:
    try:
        page = page.dedupe_chars()
    except Exception:  # noqa: BLE001
        pass
    words: List[_W] = []
    # x_tolerance_ratio: PDFs without space glyphs (LaTeX) separate words by ~0.25em only
    for w in page.extract_words(x_tolerance_ratio=0.15, y_tolerance=3, keep_blank_chars=False,
                                use_text_flow=False, extra_attrs=["fontname", "size"]):
        if w.get("upright") is False:
            continue
        text = clean_text(w["text"])
        if text and _PUA.fullmatch(text[0]) and len(text) <= 2:
            text = "\u2022"                        # symbol-font bullet / icon
        text = _PUA.sub("", text).strip()
        if not text:
            continue
        font = (w.get("fontname") or "").split("+")[-1]
        words.append(_W(text, float(w["x0"]), float(w["x1"]), float(w["top"]),
                        float(w["bottom"]), float(w.get("size") or 0), font))
    # small filled shapes are drawn bullets - unless they are a detail of an icon
    shapes = [(o["x0"], o["x1"], o["top"], o["bottom"]) for o in list(page.rects) + list(page.curves)]
    icons = [s for s in shapes if 7.5 < max(s[1] - s[0], s[3] - s[2]) <= 40]
    marks = []
    for x0, x1, top, bottom in shapes:
        w, h, cx, cy = x1 - x0, bottom - top, (x0 + x1) / 2, (top + bottom) / 2
        if not (1.8 <= w <= 7.5 and 1.8 <= h <= 7.5 and abs(w - h) <= 2.0):
            continue
        if any(i[0] - 1 <= cx <= i[1] + 1 and i[2] - 1 <= cy <= i[3] + 1 for i in icons):
            continue
        marks.append((x1, cy, w))
    return words, marks


def _assemble_pages(pages: List[Tuple[List[_W], list, float]]) -> Tuple[List[Line], List[int]]:
    """pages: [(words, marks, page_height)] -> reading-ordered lines, columns per page."""
    streams: Dict[int, List[Line]] = {}
    ncols: List[int] = []
    for pno, (words, marks, _h) in enumerate(pages):
        if not words:
            ncols.append(0)
            continue
        blocks = _layout_region(words, marks, pno)
        ncols.append(len(blocks))
        main = max(blocks, key=lambda b: b["x1"] - b["x0"])
        mcx = (main["x0"] + main["x1"]) / 2
        left_n = right_n = 0
        for b in sorted(blocks, key=lambda b: b["x0"]):
            if b is main:
                key = 0
            elif (b["x0"] + b["x1"]) / 2 < mcx:
                left_n += 1
                key = 2 * left_n - 1
            else:
                right_n += 1
                key = 2 * right_n
            streams.setdefault(key, []).extend(_apply_grids(sorted(b["lines"], key=lambda l: l.top)))
    lines = _finish_streams(streams)
    # running headers / footers and page numbers
    if len(pages) > 1:
        seen: Counter = Counter()
        for l in lines:
            h = pages[l.page][2] or 800
            if l.top < 0.07 * h or l.top > 0.93 * h:
                seen[re.sub(r"\d+", "#", fold(l.flat))] += 1
        lines = [l for l in lines if not (
            (l.top < 0.07 * (pages[l.page][2] or 800) or l.top > 0.93 * (pages[l.page][2] or 800))
            and l.page > 0 and seen[re.sub(r"\d+", "#", fold(l.flat))] >= len(pages))]
    lines = [l for l in lines
             if not re.fullmatch(r"(?:page\s*)?\d{1,2}(?:\s*(?:/|of|sur|de)\s*\d{1,2})?", fold(l.flat))]
    return lines, ncols


# --- tables (resume_tables.py keeps their structure; CV_TABLES=off disables it) -----------
def _tables_on() -> bool:
    return os.environ.get("CV_TABLES", "on").strip().lower() not in ("0", "off", "false", "no")


def _structured_table(build) -> Optional[Any]:
    """build(resume_tables) -> Table; the classified table when it holds resume records
    (grid / headerless / key-value), else None (layout and plain tables are read as before)."""
    if not _tables_on():
        return None
    try:
        import resume_tables as rt
        t = rt.classify(build(rt))
    except Exception as exc:  # noqa: BLE001 - a table we cannot read is read as before
        logger.debug("table module failed: %s", exc)
        return None
    return t if t.kind in rt.DATA_KINDS and (t.records or t.title) else None


def _table_record_lines(t: Any) -> List[Line]:
    import resume_tables as rt
    return rt.to_lines(t)


def _pdf_tables(pdf) -> List[Any]:
    """Ruled data tables of a native PDF (pdfplumber cell boxes), continued tables joined."""
    if not _tables_on():
        return []
    try:
        import resume_tables as rt
        found = [t for i, page in enumerate(pdf.pages) for t in rt.from_pdfplumber(page, i)]
        return [t for t in rt.merge_continued(found) if t.kind in rt.DATA_KINDS and t.records]
    except Exception as exc:  # noqa: BLE001
        logger.debug("pdf table detection failed: %s", exc)
        return []


def _in_box(w: _W, box) -> bool:
    cx, cy = (w.x0 + w.x1) / 2, (w.top + w.bottom) / 2
    return box[0] - 1 <= cx <= box[2] + 1 and box[1] - 1 <= cy <= box[3] + 1


def _place_tables(lines: List[Line], tables: List[Any]) -> List[Line]:
    """Put each table's record lines where the table stood: before the first line of the
    same page below the table's top that overlaps it horizontally."""
    for t in tables:
        page = t.page - 1
        x0, top, x1, _b = t.bbox
        rec_lines = _table_record_lines(t)
        at = next((i for i, l in enumerate(lines) if l.page == page and l.top >= top - 1
                   and l.x0 < x1 and l.x1 > x0), None)
        if at is None:
            at = max((i + 1 for i, l in enumerate(lines) if l.page <= page), default=len(lines))
        ref = lines[at] if at < len(lines) else (lines[-1] if lines else None)
        for k, rl in enumerate(rec_lines):
            rl.page, rl.top, rl.bottom = page, top + k * 0.01, top + k * 0.01
            rl.x0, rl.x1 = x0, x1
            rl.col = ref.col if ref is not None else 0
            rl.size = ref.size if ref is not None else 0.0
            rl.blank_before = k == 0
        lines[at:at] = rec_lines
    return lines


def extract_pdf(path: str) -> Document:
    import pdfplumber
    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    pages, links, tables = [], [], []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words, marks = _pdf_words(page)
            pages.append((words, marks, float(page.height)))
            try:
                links += [h["uri"] for h in page.hyperlinks if h.get("uri")]
            except Exception:  # noqa: BLE001
                pass
        backend, styled = "pdfplumber", True
        if sum(len(w.text) for p in pages for w in p[0]) < 80:
            pages = _ocr_pages(path)               # scanned document
            backend, styled = "tesseract-ocr", False
        else:
            tables = _pdf_tables(pdf)
    for t in tables:                           # the table's words become its records
        for pno, box in t.parts:
            if box is not None and 0 < pno <= len(pages):
                words, marks, h = pages[pno - 1]
                pages[pno - 1] = ([w for w in words if not _in_box(w, box)], marks, h)
    lines, ncols = _assemble_pages(pages)
    lines = _place_tables(lines, tables)
    return Document(lines, links, styled, {"backend": backend, "pages": len(pages),
                                           "columns_per_page": ncols,
                                           "tables": [t.debug() for t in tables]})


_OCR_BULLETS = {"e", "¢", "«", "»", "©", "®", "°", "o", "*", "+", "-", ">", ".", "=", "~", "■", "□"}


def _ocr_pages(path: str) -> List[Tuple[List[_W], list, float]]:
    """OCR a scanned PDF or an image into positioned words (needs Tesseract)."""
    try:
        import pytesseract
        from pytesseract import Output
    except ImportError as exc:
        raise ValueError("This file has no text layer (it is a scan). Install Tesseract and "
                         "'pytesseract' to parse it.") from exc
    import shutil
    if not shutil.which("tesseract"):               # default Windows install is not on PATH
        for cand in (os.environ.get("TESSERACT_CMD", ""),
                     r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                     os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")):
            if cand and os.path.exists(cand):
                pytesseract.pytesseract.tesseract_cmd = cand
                break
    images = []
    if path.lower().endswith(".pdf"):
        import pypdfium2
        pdf = pypdfium2.PdfDocument(path)
        scale = 300 / 72
        images = [(p.render(scale=scale).to_pil(), scale) for p in pdf]
    else:
        from PIL import Image
        images = [(Image.open(path), 300 / 72)]
    pages = []
    for img, scale in images:
        try:
            data = pytesseract.image_to_data(img, output_type=Output.DICT)
        except Exception as exc:  # noqa: BLE001 - tesseract binary missing
            raise ValueError("This file has no text layer (it is a scan) and the Tesseract "
                             f"OCR engine is not available: {exc}") from exc
        # Word boxes hug each word ("ace" is shorter than "Apply"), which would scatter a
        # line's words over several rows. Use Tesseract's own line grouping instead and
        # give every word of a line the same vertical extent.
        by_line: Dict[tuple, List[int]] = {}
        for i, txt in enumerate(data["text"]):
            if clean_text(txt).strip() and float(data["conf"][i]) >= 30:
                key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                by_line.setdefault(key, []).append(i)
        words = []
        for idxs in by_line.values():
            tops = sorted(data["top"][i] for i in idxs)
            bottoms = sorted(data["top"][i] + data["height"][i] for i in idxs)
            top, bottom = tops[len(tops) // 2] / scale, bottoms[len(bottoms) // 2] / scale
            size = max(round((bottom - top) * 0.95, 1), 4.0)
            ordered = sorted(idxs, key=lambda i: data["left"][i])
            for n, i in enumerate(ordered):
                txt = clean_text(data["text"][i]).strip()
                if n == 0 and len(idxs) >= 3 and txt in _OCR_BULLETS:
                    txt = "•"                  # a bullet dot read as a letter
                elif (n == len(ordered) - 1 and n > 0 and len(txt) <= 2
                      and not re.search(r"\w", txt)):
                    continue                   # an icon read as a symbol: "Chicago, IL +"
                x, w = data["left"][i] / scale, data["width"][i] / scale
                words.append(_W(txt, x, x + w, top, bottom, size, ""))
        pages.append((words, [], img.height / scale))
    return pages


# ===========================================================================
# 6. Other formats
# ===========================================================================
def extract_docx(path: str) -> Document:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(path)

    def style_attr(style, attr):
        while style is not None:
            val = getattr(style.font, attr, None) if getattr(style, "font", None) is not None else None
            if val is not None:
                return val
            style = getattr(style, "base_style", None)
        return None

    try:
        base = style_attr(d.styles["Normal"], "size")
        default_size = base.pt if base else 11.0
    except Exception:  # noqa: BLE001
        default_size = 11.0

    counter = [0]
    state = {"blank": False}

    def para_lines(p, col: int) -> List[Line]:
        text = clean_text(p.text or "")
        if not re.search(r"\w", text):
            state["blank"] = True
            return []
        style = p.style
        sname = fold(style.name) if style is not None and style.name else ""
        heading = sname.startswith(("heading", "title", "titre", "subtitle", "uberschrift"))
        runs = [r for r in p.runs if r.text and r.text.strip()]
        sizes: Counter = Counter()
        bold_chars = italic_chars = total = 0
        for r in runs:
            n = len(r.text.strip())
            total += n
            rs = r.font.size.pt if r.font.size else None
            if rs is None:
                ps = style_attr(style, "size")
                rs = ps.pt if ps else None
            sizes[round(rs or default_size, 1)] += n
            b = r.bold if r.bold is not None else style_attr(style, "bold")
            it = r.italic if r.italic is not None else style_attr(style, "italic")
            bold_chars += n if b else 0
            italic_chars += n if it else 0
        size = sizes.most_common(1)[0][0] if sizes else default_size
        if heading and size <= default_size:
            m = re.search(r"\d", sname)
            size = default_size + {"1": 5, "2": 3, "3": 2}.get(m.group(0) if m else "1", 1)
        lead = runs[0] if runs else None
        lead_bold = bool(lead is not None and (lead.bold if lead.bold is not None
                                               else style_attr(style, "bold")))
        ppr = p._p.pPr
        marker = "glyph" if (ppr is not None and ppr.numPr is not None) or \
            sname.startswith(("list bullet", "list number")) else ""
        try:
            indent = p.paragraph_format.left_indent
            x0 = indent.pt if indent else 0.0
        except Exception:  # noqa: BLE001
            x0 = 0.0
        out = []
        for piece in text.split("\n"):
            if not re.search(r"\w", piece):
                continue
            mk, body = _split_text_bullet(piece)
            cells = [c.strip() for c in re.split(r"\t+|\s{4,}", body) if re.search(r"\w", c)]
            if not cells:
                continue
            counter[0] += 1
            out.append(Line(TAB.join(cells), col=col, x0=x0, top=counter[0] * 20.0,
                            bottom=counter[0] * 20.0 + size, size=size,
                            bold=heading or (total > 0 and bold_chars / total >= 0.6),
                            italic=total > 0 and italic_chars / total >= 0.6,
                            lead_size=size, lead_bold=heading or lead_bold, heading=heading,
                            marker=marker or mk, blank_before=state["blank"]))
            state["blank"] = False
        return out

    def cell_paragraphs(cell) -> List[Any]:
        return [Paragraph(el, cell) for el in cell._tc.iter()
                if el.tag.endswith("}p")]

    streams: Dict[int, List[Line]] = {0: []}
    next_col = [1]
    docx_tables: List[Any] = []

    def cell_text(c) -> str:
        return "\n".join((p.text or "").strip() for p in cell_paragraphs(c) if (p.text or "").strip())

    def table_lines(tbl) -> None:
        t = _structured_table(lambda rt: rt.from_docx(tbl, cell_text))
        if t is not None:                       # a data table: one line per record
            t.tid = f"python-docx-t{len(docx_tables) + 1}"
            docx_tables.append(t)
            streams[0].extend(_table_record_lines(t))
            return
        grid: List[List[Any]] = []
        for row in tbl.rows:
            seen, cells = set(), []
            for c in row.cells:
                if id(c._tc) not in seen:
                    seen.add(id(c._tc))
                    cells.append(c)
            grid.append(cells)
        ncols = max((len(r) for r in grid), default=0)
        biggest = max((sum(1 for p in cell_paragraphs(c) if (p.text or "").strip())
                       for r in grid for c in r), default=0)
        if ncols <= 3 and biggest >= 5:            # a table used for page layout
            col_lines: List[List[Line]] = [[] for _ in range(ncols)]
            for r in grid:
                for ci, c in enumerate(r):
                    for p in cell_paragraphs(c):
                        col_lines[ci].extend(para_lines(p, 0))
            main = max(range(ncols), key=lambda k: sum(len(l.text) for l in col_lines[k]))
            for ci, ls in enumerate(col_lines):
                if ci == main:
                    streams[0].extend(ls)
                elif ls:
                    streams.setdefault(next_col[0], []).extend(ls)
                    next_col[0] += 1
            return
        for r in grid:
            per_cell = [[l for p in cell_paragraphs(c) for l in para_lines(p, 0)] for c in r]
            for group in zip_longest(*per_cell):
                present = [g for g in group if g is not None]
                if present:
                    streams[0].append(present[0].with_text(TAB.join(g.text for g in present)))

    try:
        for p in d.sections[0].header.paragraphs:
            streams[0].extend(para_lines(p, 0))
    except Exception:  # noqa: BLE001
        pass
    for child in d.element.body.iterchildren():
        if child.tag.endswith("}p"):
            streams[0].extend(para_lines(Paragraph(child, d), 0))
        elif child.tag.endswith("}tbl"):
            table_lines(Table(child, d))
    # text boxes (python-docx ignores them); Choice/Fallback duplicates are skipped
    seen_boxes = set()
    for box in d.element.body.iter():
        if not box.tag.endswith("}txbxContent"):
            continue
        paras = [Paragraph(el, d) for el in box.iter() if el.tag.endswith("}p")]
        key = tuple((p.text or "").strip() for p in paras)
        if key in seen_boxes or not any(key):
            continue
        seen_boxes.add(key)
        for p in paras:
            streams.setdefault(99, []).extend(para_lines(p, 0))

    lines: List[Line] = []
    for col in sorted(streams):
        for l in streams[col]:
            l.col = col
            lines.append(l)
    links = [rel.target_ref for rel in d.part.rels.values()
             if "hyperlink" in rel.reltype and isinstance(rel.target_ref, str)]
    return Document(lines, links, True, {"backend": "python-docx", "pages": None,
                                         "columns_per_page": [len(streams)],
                                         "tables": [t.debug() for t in docx_tables]})


def _rtf_to_text(rtf: str) -> str:
    rtf = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m.group(1)).decode("cp1252", "ignore"), rtf)
    rtf = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m.group(1)) % 65536), rtf)
    rtf = re.sub(r"\{\\\*?\\(?:fonttbl|colortbl|stylesheet|info|pict|generator)[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", rtf)
    rtf = re.sub(r"\\(?:par|line|row)\b ?", "\n", rtf)
    rtf = re.sub(r"\\(?:tab|cell)\b ?", "\t", rtf)
    rtf = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", rtf)
    return re.sub(r"[{}]", "", rtf).replace("\\", "")


def _odt_to_text(path: str) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("content.xml").decode("utf-8", "ignore")
    xml = re.sub(r"<text:tab[^>]*/>", "\t", xml)
    xml = re.sub(r"<text:line-break[^>]*/>", "\n", xml)
    xml = re.sub(r"</text:(?:p|h)>", "\n", xml)
    xml = re.sub(r"<[^>]+>", "", xml)
    for a, b in (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&apos;", "'"), ("&quot;", '"')):
        xml = xml.replace(a, b)
    return xml


def _html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", "", html)
    html = re.sub(r"(?i)<h[1-6][^>]*>", "\n# ", html)
    html = re.sub(r"(?i)<li[^>]*>", "\n- ", html)
    html = re.sub(r"(?i)<(?:br|/p|/div|/h[1-6]|/li|/tr)[^>]*>", "\n", html)
    html = re.sub(r"<[^>]+>", "", html)
    import html as _html
    return _html.unescape(html)


def _read_text_file(path: str) -> str:
    data = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeError:
            continue
    return data.decode("utf-8", "ignore")


def extract_document(path: str) -> Document:
    """Read any supported file into a Document (lines + links + typography flag)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        try:
            return extract_pdf(path)
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001 - damaged PDF: fall back to a text dump
            logger.warning("pdfplumber failed (%s); falling back to plain text", exc)
            from pdfminer.high_level import extract_text
            return Document(lines_from_text(extract_text(path)), [], False,
                            {"backend": "pdfminer-text", "pages": None, "columns_per_page": []})
    if ext in (".docx", ".docm", ".dotx"):
        return extract_docx(path)
    if ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"):
        lines, ncols = _assemble_pages(_ocr_pages(path))
        return Document(lines, [], False, {"backend": "tesseract-ocr", "pages": 1,
                                           "columns_per_page": ncols})
    if ext == ".doc":
        try:
            from tika import parser as tika_parser
            text = (tika_parser.from_file(path) or {}).get("content") or ""
        except Exception as exc:  # noqa: BLE001
            raise ValueError("Legacy .doc files need Apache Tika (Java). Save the file as "
                             ".docx or .pdf instead.") from exc
        return Document(lines_from_text(text), [], False, {"backend": "tika", "pages": None,
                                                           "columns_per_page": []})
    if ext == ".rtf":
        text = _rtf_to_text(_read_text_file(path))
    elif ext == ".odt":
        text = _odt_to_text(path)
    elif ext in (".html", ".htm"):
        text = _html_to_text(_read_text_file(path))
    else:
        text = _read_text_file(path)
    return Document(lines_from_text(text), [], False, {"backend": "text", "pages": None,
                                                       "columns_per_page": []})


# ===========================================================================
# 7. Locations and contacts
# ===========================================================================
_STREET_RX = re.compile(
    r"(?i)\b(?:st|street|ave|avenue|rd|road|blvd|boulevard|drive|dr|lane|ln|way|court|ct|place|"
    r"pl|square|rue|impasse|all[ée]e|chemin|cit[ée]|route|stra[sß]e|strasse|calle|via|"
    r"apt|suite|bp)\b\.?")


def _is_place_word(part: str) -> bool:
    ws = part.split()
    if not 1 <= len(ws) <= 4 or re.search(r"\d", part):
        return False
    toks = set(re.findall(r"[a-z]+", fold(part)))
    if toks & (TITLE_WORDS | ORG_SUFFIX | {"university", "college", "institute", "school"}):
        return False
    return all(w[:1].isupper() or fold(w) in {"de", "la", "le", "sur", "of", "el", "al", "di", "du", "les"}
               for w in ws)


def parse_location(text: str, allow_single: bool = False) -> Optional[Dict[str, Any]]:
    """'City, ST' / 'City, Country' / 'Remote' -> dict, else None."""
    # also strip icons an OCR engine reads as symbols ("Nashville, TN =", "Chicago, IL +")
    s = text.strip(" \t,;|/-()\u00b7\u2022\u00bb\u00ab=+~*>\u00a9\u00ae\u00b0")
    if not s or len(s) > 60 or re.search(r"[@:]|https?|www\.", s):
        return None
    if REMOTE_RX.fullmatch(fold(s)):
        return {"raw": s, "city": None, "region": None, "country": None, "is_remote": True}
    parts = [p.strip() for p in s.split(",")]
    if any(not p for p in parts) or len(parts) > 3:
        return None
    if len(parts) == 1:
        f = fold(s)
        if allow_single and (f in MAJOR_CITIES or f in COUNTRIES) and s[:1].isupper():
            return {"raw": s, "city": s if f in MAJOR_CITIES else None, "region": None,
                    "country": s if f in COUNTRIES else None, "is_remote": False}
        return None
    city, last = parts[0], parts[-1]
    if not _is_place_word(city):
        return None
    region = country = postal = None
    m = re.fullmatch(r"([A-Z]{2,3})(?:\s+(\d{4,5}(?:-\d{4})?))?", last)
    lf = fold(last)
    if lf in COUNTRIES:
        country = last
    elif m and (m.group(1) in US_STATES or (len(m.group(1)) == 2 and m.group(1) not in NOT_REGION_CODES)):
        region, postal = m.group(1), m.group(2)
    elif lf in REGION_NAMES:
        region = last
    elif fold(city) in MAJOR_CITIES and _is_place_word(last):
        region = last
    else:
        return None
    if len(parts) == 3:
        mid = parts[1]
        if country is None or not _is_place_word(mid):
            return None                       # only "City, Region, Country" has three parts
        region = mid
    return {"raw": s, "city": city, "region": region, "country": country,
            "postal_code": postal, "is_remote": False}


_TRAIL_LOC_RX = re.compile(r"(?:^|[\s,|(/-])([A-Z][A-Za-z.'\-]+(?: [A-Z][A-Za-z.'\-]+){0,2}, "
                           r"(?:[A-Z]{2}|[A-Z][a-z]+(?: [A-Z][a-z]+)?))\)?\s*$")


def peel_trailing_location(s: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """'Software Engineer, Acme, Austin, TX' -> ('Software Engineer, Acme', {...})."""
    m = _TRAIL_LOC_RX.search(s)
    if m:
        cand = m.group(1)
        while cand:
            loc = parse_location(cand)
            before = s[:s.rfind(cand)].rstrip()
            city_words = len(cand.split(",")[0].split())
            # a 3-word city glued to the text before it is usually 1 stray word + the city
            glued = city_words >= 3 and before and before[-1] not in ",|(/-" \
                and fold(cand.split(",")[0]) not in MAJOR_CITIES
            if loc and (loc["country"] or loc["region"]) and not glued:
                return strip_seps(before), loc
            if " " not in cand.split(",")[0]:
                break
            cand = cand.split(" ", 1)[1]      # drop a word glued in front of the city
    m = re.match(r"^(.*\w.*?)\s*,\s*([A-Z][A-Za-zÀ-ÿ .'\-]{2,24})$", s)
    if m and fold(m.group(2)) in (MAJOR_CITIES | COUNTRIES):      # "Acme GmbH, Berlin"
        loc = parse_location(m.group(2), allow_single=True)
        if loc:
            return strip_seps(m.group(1)), loc
    return s, None


def parse_address(s: str) -> Optional[Dict[str, Any]]:
    """A postal address line -> location dict (best effort)."""
    s = strip_seps(s)
    if not s or not (re.match(r"\d{1,5}[,\s]", s) and _STREET_RX.search(s)
                     or re.search(r"\b\d{4,5}\b", s) and "," in s and _STREET_RX.search(s)):
        return None
    parts = [p.strip() for p in s.split(",") if p.strip()]
    city = region = postal = country = None
    for i, p in enumerate(parts):
        m = re.fullmatch(r"([A-Z]{2})\s+(\d{5}(?:-\d{4})?)", p)
        if m:
            region, postal = m.group(1), m.group(2)
            if i:
                city = parts[i - 1]
        elif fold(p) in COUNTRIES:
            country = p
    if city is None:
        tail = [p for p in parts[1:] if not re.search(r"\d", p) and fold(p) not in COUNTRIES]
        city = tail[-1] if tail else None
    return {"raw": s, "city": city, "region": region, "country": country,
            "postal_code": postal, "is_remote": False}


EMAIL_RX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_URL_FULL_RX = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'|,;)\]]+")
_URL_BARE_RX = re.compile(                      # lowercase only: "B.Tech" is not a website
    r"(?<![@\w.])(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|me|ai|co|app|tech|fr|tn|de|uk|in|ca|es|"
    r"it|pt|nl|be|ch|edu|xyz|info|site|online|page|sh|gg)(?:/[^\s<>\"'|,;)\]]*)?(?![\w@])")


def find_urls(text: str, bare: str = "all") -> List[str]:
    """URLs in ``text``. Scheme-less domains are tech-name look-alikes ('asp.net',
    'socket.io'), so ``bare`` restricts them: 'all', 'path' (must have a /path) or 'none'."""
    out = [u.rstrip(".,;:") for u in _URL_FULL_RX.findall(text)]
    if bare != "none":
        for m in _URL_BARE_RX.finditer(text):
            u = m.group(0).rstrip(".,;:")
            if any(u in f for f in out) or fold(u) in SKILL_TAXONOMY:
                continue
            if bare == "all" or "/" in u:
                out.append(u)
    return out
PHONE_RX = re.compile(r"(?<![\w/.-])(\+?\(?\d[\d\s().\-]{6,18}\d)(?![\w/-])")
_PHONE_LABEL_RX = re.compile(r"(?i)\b(?:tel|t[ée]l[ée]phone|phone|mobile|gsm|cell|portable|whatsapp|mob)\b")
_PROFILE_HOSTS = ("linkedin.com", "github.com", "gitlab.com", "behance.net", "dribbble.com",
                  "kaggle.com", "medium.com", "stackoverflow.com", "twitter.com", "x.com",
                  "bitbucket.org", "huggingface.co", "leetcode.com", "hackerrank.com")


def _find_phones(text: str) -> List[str]:
    out = []
    masked = text
    for d in find_dates(text):
        masked = masked[:d.pos[0]] + " " * (d.pos[1] - d.pos[0]) + masked[d.pos[1]:]
    for m in PHONE_RX.finditer(masked):
        raw = m.group(1).strip()
        digits = re.sub(r"\D", "", raw)
        if not 8 <= len(digits) <= 15:
            continue
        if re.fullmatch(r"\d{5}(?:-\d{4})?", raw) or re.fullmatch(r"[\d.]+", raw) and "." in raw and len(digits) < 9:
            continue
        out.append(raw)
    return out


def extract_contacts(zone_lines: List[Line], all_text: str, links: List[str]) -> Dict[str, Any]:
    """Emails, phones and profile links. Phones are only trusted in the header/contact zone."""
    emails = list(dict.fromkeys(EMAIL_RX.findall(all_text)))
    for link in links:
        if link.lower().startswith("mailto:"):
            addr = link[7:].split("?")[0]
            if not emails and EMAIL_RX.fullmatch(addr) and "domain.tld" not in addr:
                emails.append(addr)

    phones: List[str] = []
    seen = set()
    zone_text = [l.flat for l in zone_lines]
    # a labelled phone, or one printed on the email's line, wherever that line ended up
    labelled = [ln for ln in all_text.split("\n") if _PHONE_LABEL_RX.search(ln) or EMAIL_RX.search(ln)]
    for chunk in zone_text + labelled:
        for cell in chunk.split(TAB):
            for p in _find_phones(cell):
                key = re.sub(r"\D", "", p)[-9:]
                if key not in seen:
                    seen.add(key)
                    phones.append(p)

    urls: List[str] = []
    for u in ([u for t in zone_text for u in find_urls(t)] + find_urls(all_text, bare="path")
              + [l for l in links if l.lower().startswith("http")]):
        u = u.rstrip(".,;:)")
        if "@" in u or EMAIL_RX.fullmatch(u):
            continue
        urls.append(u)

    def norm(u: str) -> str:
        return u if u.lower().startswith("http") else "https://" + u

    def key(u: str) -> str:
        return re.sub(r"^(?:https?://)?(?:www\.)?", "", u.lower()).rstrip("/")

    linkedin = github = None
    websites, profiles, seen_u = [], [], set()
    for u in urls:
        k = key(u)
        if k in seen_u:
            continue
        seen_u.add(k)
        path = k.split("/", 1)[1] if "/" in k else ""
        if "linkedin.com" in k:
            if path and linkedin is None:
                linkedin = norm(u)
        elif "github.com" in k or "github.io" in k:
            if path or "github.io" in k:
                github = github or norm(u)
        elif any(h in k for h in _PROFILE_HOSTS):
            if path:
                profiles.append(norm(u))
        else:
            websites.append(norm(u))
    for name in ("linkedin", "github"):
        m = re.search(rf"(?i)\b{name}\s*[:/]\s*@?([\w\-.]+(?:/[\w\-.]+)*)", all_text)
        if m and "." not in m.group(1).split("/")[0]:
            handle = m.group(1).strip("/")
            if name == "linkedin" and linkedin is None:
                linkedin = "https://linkedin.com/in/" + handle.split("/")[-1]
            elif name == "github" and github is None:
                github = "https://github.com/" + handle.split("/")[-1]
    return {"email": emails[:3], "phone": phones[:3], "linkedin": linkedin, "github": github,
            "websites": websites[:5], "other_profiles": profiles[:5]}


def extract_location(zone_lines: List[Line]) -> Dict[str, Any]:
    empty = {"raw": None, "city": None, "region": None, "country": None,
             "postal_code": None, "is_remote": False}
    cells: List[str] = []
    for i, l in enumerate(zone_lines):
        for c in l.cells:
            for piece in re.split(r"\s+[|\u2022\u00b7]\s+", c):
                cells.append(piece.strip())
        # an address wrapped onto a short second line ("123 Any Street, Any" / "City")
        if (i + 1 < len(zone_lines) and cells and _STREET_RX.search(cells[-1])
                and re.match(r"\d", cells[-1]) and zone_lines[i + 1].nwords <= 2
                and zone_lines[i + 1].col == l.col
                and re.fullmatch(r"[A-Za-zÀ-ÿ .'-]+", zone_lines[i + 1].flat)):
            cells[-1] = cells[-1] + " " + zone_lines[i + 1].flat
    for c in cells:
        m = re.match(r"(?i)^(?:address|adresse|location|localisation|lieu|ville|city|based\s+in|"
                     r"domicile|direccion|adres)\s*[:\-]\s*(.+)$", c)
        if m:
            val = m.group(1).strip()
            return {**empty, **(parse_address(val) or parse_location(val, True) or {"raw": val})}
    for c in cells:
        loc = parse_location(c, allow_single=False)
        if loc and not loc["is_remote"]:
            return {**empty, **loc}
    for c in cells:                       # "mail@x.org  (212) 555-0142  Brooklyn, NY"
        bare = EMAIL_RX.sub(" ", c)
        for p in _find_phones(bare):
            bare = bare.replace(p, " ")
        if bare != c:
            loc = parse_location(strip_seps(bare)) or peel_trailing_location(strip_seps(bare))[1]
            if loc and not loc["is_remote"]:
                return {**empty, **loc}
    for c in cells:
        loc = parse_address(c)
        if loc:
            return {**empty, **loc}
    for c in cells:
        loc = parse_location(c, allow_single=True)
        if loc and not loc["is_remote"]:
            return {**empty, **loc}
    return empty


# ===========================================================================
# 8. Sections
# ===========================================================================
@dataclass
class Section:
    kind: str
    title: str
    lines: List[Line]
    col: int = 0
    inline: bool = False          # content came from a "Label: a, b, c" line


def _strength(l: Line, label: Optional[str] = None) -> float:
    """How emphasised a header candidate is (size + bold + caps)."""
    t = label if label is not None else l.flat
    s = 0.5 * is_caps(t) + 0.5 * l.heading
    if l.size:
        return round(l.lead_size or l.size, 1) + 0.5 * (l.lead_bold or l.bold) + s
    return s + 0.25 * t.rstrip().endswith(":")


_INLINE_HEAD_RX = re.compile(r"^(?P<label>[^:\t]{2,40}?)\s*(?::|\s-\s|\t)\s*(?P<rest>\S.*)$")


def _heading_shaped(l: Line, styled: bool) -> bool:
    """A line that could be a section heading by its shape alone (short, emphasised, no
    dates / digits / sentence end). Used before asking the heading dictionary."""
    t = l.flat
    if l.marker or len(l.cells) != 1 or not 1 <= l.nwords <= 6 or l.dates or len(t) > 50:
        return False
    if re.search(r"\d", t) or t.endswith((".", ",", ";")) or EMAIL_RX.search(t) or find_urls(t):
        return False
    return bool(l.heading or l.label or is_caps(t) or t.rstrip().endswith(":")
                or (styled and (l.lead_bold or l.bold))
                or (not styled and l.blank_before and t[:1].isupper() and l.nwords <= 4))


def _not_a_name_line(t: str) -> bool:
    """MiniLM is only asked about lines that do not look like a company, title, school,
    degree or place: those are entry lines, however much they resemble a heading."""
    return not (_org_score(t) or _title_score(t) or has_institution(t) or find_degree(t)
                or parse_location(t, allow_single=True))


def _minilm_heading_ok(l: Line, styled: bool, emails: List[str]) -> bool:
    """May MiniLM judge this heading-shaped line (hook A)? Strong emphasis, 1-5 words, and
    not an entry line or the person's name."""
    t = l.flat
    if not 1 <= l.nwords <= 5 or not _not_a_name_line(t):
        return False
    if _name_shape(t) and _email_matches(t, emails):
        return False                       # the person's own name (other names score low)
    return bool(l.heading or l.label or t.rstrip().endswith(":") or is_caps(t)
                or (styled and (l.lead_bold or l.bold)))


_RECHECK_FROM = {"summary", "other", "skills", "interests", "activities", "awards", "contact"}
_RECHECK_TO = {"experience", "education", "projects", "skills", "certifications", "languages"}


def recheck_sections(sections: List["Section"], detection: List[Dict[str, Any]]) -> None:
    """Whole-document check of every section by its CONTENT: MiniLM (what the lines mean) and
    the rules (dates, degrees, skill words...) must both say the lines belong to another
    section. The section is moved only when the resume has no section of that kind yet (the
    content would otherwise be lost); else it is only flagged. Logged in section_detection."""
    sc = _section_classifier()
    if sc is None:
        return
    present = {s.kind for s in sections}
    for s in sections:
        if s.kind not in _RECHECK_FROM or len(s.lines) < 2 or s.inline:
            continue
        mv = sc.content_vote([l.flat for l in s.lines])
        if not mv:
            continue
        rx = sc.context_support(s.lines[:sc.LOOKAHEAD * 2])
        mine = max(mv.get(s.kind, 0.0), rx.get(s.kind, 0.0))
        cands = [(k, min(mv.get(k, 0.0), rx.get(k, 0.0))) for k in _RECHECK_TO if k != s.kind]
        rival, both = max(cands, key=lambda x: x[1])
        if both < 0.5 or mine >= 0.25 or mv.get(rival, 0.0) < 0.5:
            continue
        rec = {"heading": s.title, "normalized": _norm_heading(s.title), "section": rival,
               "method": "content_minilm", "matched": None, "confidence": round(both, 2),
               "context_support": rx.get(rival), "content_vote": mv, "review": False}
        if rival in present:
            rec.update(decision="flagged", section=s.kind, review=True,
                       reason=f"heading says {s.kind}, but MiniLM ({mv.get(rival, 0):.2f} of the lines) "
                              f"and the rules ({rx.get(rival, 0):.2f}) read the content as {rival}; "
                              f"a {rival} section exists already, so it is not moved: check it")
        else:
            rec.update(decision="moved_by_content",
                       reason=f"heading says {s.kind}, but MiniLM ({mv.get(rival, 0):.2f} of the lines) "
                              f"and the rules ({rx.get(rival, 0):.2f}) both read the content as {rival}")
            s.kind = rival
            present.add(rival)
        detection.append(rec)


def _section_classifier():
    """section_classifier.py (dictionary + MiniLM + context); None if it is missing."""
    try:
        import section_classifier
        section_classifier.get_dictionary()
        return section_classifier
    except Exception as exc:  # noqa: BLE001 - the regex headings still work alone
        logger.debug("section classifier unavailable: %s", exc)
        return None


def _detection_record(sc, rec: Optional[Dict[str, Any]], title: str, kind: str,
                      body: List[Line], inline: bool) -> Dict[str, Any]:
    """The debug record of one heading used for a section. Regex / layout headings get
    a record too, with the context check: content that clearly belongs to another
    section flags the heading for review (it is never moved silently)."""
    if rec is not None:
        rec = dict(rec)
        if rec.get("decision") == "kept_as_other":
            rec["section"] = kind
        return rec
    method = "regex" if kind != "other" else "layout"
    out: Dict[str, Any] = {"heading": title.strip(" :-"), "normalized": _norm_heading(title),
                           "section": kind, "method": "inline_" + method if inline else method,
                           "matched": None, "confidence": 1.0 if method == "regex" else 0.5,
                           "context_support": None, "decision": "assigned", "review": False,
                           "reason": "built-in heading pattern" if method == "regex"
                           else "styled like the other headings; no section word for it"}
    if sc and body and kind not in ("other", "doc_title"):
        support = sc.context_support(body[:sc.LOOKAHEAD])
        mine = support.get(kind, 0.0)
        rival = max(((k, v) for k, v in support.items() if k != kind),
                    key=lambda x: x[1], default=(None, 0.0))
        out["context_support"] = mine
        if rival[1] >= sc.CONTEXT_STRONG and mine < 0.2:
            out.update(review=True, reason=out["reason"] + f"; but the content looks like "
                                                           f"{rival[0]} ({rival[1]:.2f}): check it")
    return out


def split_sections(doc: Document) -> Tuple[List[Line], List[Section]]:
    """Cut the document into (preamble lines, sections).

    Headings are found by the regex of classify_heading first; lines it does not know go
    to section_classifier (dictionary -> MiniLM -> context -> confidence). Every heading
    decision is logged in doc.meta["section_detection"]."""
    sc = _section_classifier()
    detection: List[Dict[str, Any]] = []
    doc.meta["section_detection"] = detection
    by_col: Dict[int, List[Line]] = {}
    for l in doc.lines:
        by_col.setdefault(l.col, []).append(l)

    preamble: List[Line] = []
    sections: List[Section] = []
    any_standalone = False
    plans = []
    emails = list(dict.fromkeys(e for l in doc.lines[:80] for e in EMAIL_RX.findall(l.text)))
    for col in sorted(by_col):
        lines = by_col[col]
        cands: Dict[int, Tuple[str, str, int]] = {}       # idx -> (kind, title, lines used)
        how: Dict[int, Dict[str, Any]] = {}                # idx -> section_classifier record
        for i, l in enumerate(lines):
            if l.marker in ("glyph", "num") or (len(l.cells) != 1 and not l.label
                                                and not (len(l.cells) == 2 and _HEAD_YEARS_RX.fullmatch(l.cells[1].strip()))):
                continue
            kind = classify_heading(l.flat)
            if kind:
                cands[i] = (kind, l.flat, 1)
            elif (i + 1 < len(lines) and l.nwords <= 3 and lines[i + 1].nwords <= 3
                  and len(lines[i + 1].cells) == 1 and not lines[i + 1].marker
                  and round(l.size, 1) == round(lines[i + 1].size, 1)
                  and l.lead_bold == lines[i + 1].lead_bold
                  and is_caps(l.flat) == is_caps(lines[i + 1].flat)
                  and (not classify_heading(lines[i + 1].flat)
                       or re.search(r"(?i)(?:\band|&)$", l.flat.strip()))):
                merged = l.flat + " " + lines[i + 1].flat      # header wrapped on two lines
                kind = classify_heading(merged)
                if kind:
                    cands[i] = (kind, merged, 2)
            # (A) a heading the regex does not know: the heading dictionary (exact / typo),
            # then MiniLM - but only on clearly emphasised lines that are not a company,
            # title, school, degree, place or the person's name (those look like headings
            # to MiniLM); its answer counts only when strong or confirmed by the content
            if sc and i not in cands and _heading_shaped(l, doc.styled):
                rec = sc.classify(l.flat, sc.context_lines(lines, i),
                                  use_semantic=_minilm_heading_ok(l, doc.styled, emails))
                if rec["method"]:
                    how[i] = rec
                    if rec["section"]:
                        cands[i] = (rec["section"], l.flat, 1)
        # (C) nothing recognised in this column: MiniLM, strictly, on heading-shaped lines
        if sc and not cands:
            for i, l in enumerate(lines):
                if (_heading_shaped(l, doc.styled) and 1 <= l.nwords <= 4
                        and _not_a_name_line(l.flat) and i not in how):
                    rec = sc.classify(l.flat, sc.context_lines(lines, i))
                    if rec["method"]:
                        how[i] = rec
                        if rec["section"]:
                            cands[i] = (rec["section"], l.flat, 1)
        # the dominant header look of this column decides which look-alikes are real
        # (headings only MiniLM recognised do not vote: they must not push out the
        # headings the regex / dictionary are sure of)
        sure = [i for i in cands if how.get(i, {}).get("method") not in ("minilm", "head_noun")] \
            or list(cands)
        strengths = Counter(round(_strength(lines[i]), 1) for i in sure)
        dominant = None
        if strengths:
            top = max(strengths.values())
            if top >= 2:
                dominant = max(s for s, c in strengths.items() if c == top)
        if dominant is not None:
            cands = {i: v for i, v in cands.items()
                     if _strength(lines[i]) >= dominant - 0.4 or lines[i].label or lines[i].heading}
        any_standalone = any_standalone or bool(cands)
        plans.append((col, lines, cands, dominant, how))

    for col, lines, cands, dominant, how in plans:
        headers: Dict[int, Tuple[str, str, int, Optional[str]]] = {
            i: (k, t, n, None) for i, (k, t, n) in cands.items()}
        first_known = min(cands) if cands else None

        # "Summary - text ..." / "SKILLS: a, b": a header sharing its line with content
        for i, l in enumerate(lines):
            if i in headers or l.marker in ("glyph", "num"):
                continue
            m = _INLINE_HEAD_RX.match(l.text)
            if not m:
                continue
            kind = classify_heading(m.group("label"))
            if not kind or kind == "doc_title":
                continue
            st = _strength(l, m.group("label"))
            if dominant is not None:
                ok = st >= dominant - 0.4
            elif doc.styled:
                ok = not any_standalone and (l.lead_bold or is_caps(m.group("label")))
            else:
                ok = is_caps(m.group("label")) or l.blank_before or not any_standalone
            if ok:
                headers[i] = (kind, m.group("label").strip(), 1, m.group("rest"))

        # headers we have no word for, recognised by looking exactly like the known ones
        if dominant is not None and first_known is not None:
            ref = [lines[i] for i in cands if round(_strength(lines[i]), 1) == dominant]
            sig = {(r.lead_font, round(r.lead_size, 1), r.lead_bold, is_caps(r.flat)) for r in ref}
            unknown = []
            for i, l in enumerate(lines):
                if i <= first_known or i in headers or l.marker in ("glyph", "num"):
                    continue
                if len(l.cells) != 1 or l.nwords > 5 or l.dates or re.search(r"\d", l.flat):
                    continue
                if l.flat.endswith((".", ",")) or classify_heading(l.flat) == "doc_title":
                    continue
                if doc.styled:
                    if (l.lead_font, round(l.lead_size, 1), l.lead_bold, is_caps(l.flat)) not in sig:
                        continue
                    if l.size <= doc.meta.get("body_size", 0) + 0.2 and not is_caps(l.flat):
                        continue
                else:
                    if not (is_caps(l.flat) and all(is_caps(r.flat) for r in ref)):
                        continue
                    toks = set(re.findall(r"[a-z]+", fold(l.flat)))
                    if toks & TITLE_WORDS or has_institution(l.flat) or l.nwords < 2:
                        continue
                unknown.append(i)
            if len(unknown) <= max(3, len(cands)):
                emails = list(dict.fromkeys(e for l in lines for e in EMAIL_RX.findall(l.text)))
                for i in unknown:
                    kind = "other"
                    # (B) styled exactly like the known headings: dictionary -> MiniLM ->
                    # context decide the section; uncertain stays "other" (text kept)
                    if sc:
                        t = lines[i].flat
                        entry_like = not _not_a_name_line(t)
                        rec = sc.classify(t, sc.context_lines(lines, i), use_semantic=not entry_like)
                        how[i] = rec
                        if rec["section"]:
                            kind = rec["section"]
                        elif entry_like or (_name_shape(t) and _email_matches(t, emails)):
                            # a degree / company / title / place line, or the person's own
                            # name, styled like a heading: it belongs to the current section
                            rec.update(decision="not_heading",
                                       reason=rec["reason"] + "; an entry line or the person's "
                                                              "name, kept in the current section")
                            continue
                        else:
                            rec["decision"] = "kept_as_other"
                    headers[i] = (kind, lines[i].flat, 1, None)
        for i, l in enumerate(lines):                  # label-sidebar lines are headers by layout
            if l.label and i not in headers and l.nwords <= 4:
                headers[i] = ("other", l.flat, 1, None)

        order = sorted(headers)
        for i, rec in how.items():               # classifier said yes, the layout said no
            if i not in headers and rec["decision"] == "assigned":
                rec.update(decision="dropped", section=None,
                           reason=rec["reason"] + "; styled weaker than this resume's other headings")
        if not order:
            preamble.extend(lines)
            detection.extend(how[i] for i in sorted(how))
            continue
        preamble.extend(lines[:order[0]])
        for i in sorted(how):
            if i not in headers:
                detection.append(how[i])
        for k, i in enumerate(order):
            kind, title, used, rest = headers[i]
            end = order[k + 1] if k + 1 < len(order) else len(lines)
            body = lines[i + used:end]
            if rest:
                body = [lines[i].with_text(rest, marker="", lead_bold=lines[i].bold,
                                           lead_size=lines[i].size)] + body
            detection.append(_detection_record(sc, how.get(i), title, kind, body, rest is not None))
            if kind == "doc_title":
                preamble.extend(body)
                continue
            sections.append(Section(kind, title.strip(" :-"), body, col))
    return preamble, sections


def route_labelled_lines(sections: List[Section]) -> List[Section]:
    """'Languages: English, French' inside an 'Additional information' block becomes its
    own section."""
    out: List[Section] = []
    for sec in sections:
        if sec.kind != "other":
            out.append(sec)
            continue
        keep: List[Line] = []
        current: Optional[Section] = None
        for l in sec.lines:
            m = re.match(r"^([^:\t]{2,40}?)\s*:\s*(\S.*)$", l.text)
            kind = classify_heading(m.group(1)) if m else None
            if kind and kind not in ("doc_title", "other"):
                current = Section(kind, m.group(1).strip(), [l.with_text(m.group(2), marker="")],
                                  sec.col, inline=True)
                out.append(current)
            elif current is not None and not l.marker and not m:
                current.lines.append(l)                # wrapped continuation
            else:
                current = None
                keep.append(l)
        if keep:
            out.append(Section(sec.kind, sec.title, keep, sec.col))
    return out


_SUBLABEL_RX = re.compile(r"(?:(?:key|major|main|primary|job|my)\s+)?(?:roles?\s+(?:and\s+)?)?"
                          r"(?:responsibilit(?:y|ies)|duties|tasks)(?:\s+handled)?")
_KV_COMPANY_RX = re.compile(r"\s*(?:company|organi[sz]ation|employer|firm)(?:'s)?(?:\s+name)?"
                            r"\s*(?::|-\s)", re.I)


def infer_other_roles(sections: List[Section]) -> None:
    """Give an unrecognised header a role from what its content looks like."""
    # "Education" directly followed by a bare "Certificate" / "Diploma" line: that line is
    # the degree type of the first entry, not a new section
    for a, b in zip(sections, sections[1:]):
        if (a.kind == "education" and not a.lines and b.kind == "certifications" and b.col == a.col
                and re.fullmatch(r"certificates?|diplomas?|degrees?|dipl[oô]mes?", fold(b.title).strip())):
            a.lines, b.lines = b.lines, []
    # "Key Responsibilities" / "Roles & Responsibilities" under a job is a label inside the
    # entry, not a new section: give its lines back to the section above
    host: Optional[Section] = None
    for sec in sections:
        if (host is not None and sec.kind == "other" and sec.col == host.col
                and _SUBLABEL_RX.fullmatch(_norm_heading(sec.title))):
            host.lines, sec.lines = host.lines + sec.lines, []
            continue                          # the next "Key Responsibilities" joins the same job list
        host = sec if sec.kind in ("experience", "projects", "volunteer") else None
    # "Company Name : X / Period : ... / Designation : Y" blocks are jobs whatever the
    # heading says ("Career Profile")
    for sec in sections:
        if sec.kind in ("summary", "other") and sum(
                1 for l in sec.lines if _KV_COMPANY_RX.match(l.flat)) >= 2:
            sec.kind = "experience"
    kinds = {s.kind for s in sections}
    for sec in sections:
        # "Highlights" is a profile paragraph on some resumes and a skill list on others
        if (sec.kind == "summary" and "highlight" in fold(sec.title) and len(sec.lines) >= 3
                and sum(l.nwords for l in sec.lines) / len(sec.lines) <= 6):
            sec.kind = "skills"
        if sec.kind != "other" or not sec.lines:
            continue
        ranges = sum(1 for l in sec.lines if any(d.is_range for d in l.dates) and l.nwords <= 14)
        edu = sum(1 for l in sec.lines if find_degree(l.flat) or has_institution(l.flat))
        bodies = sum(1 for l in sec.lines if l.marker or l.nwords >= 10)
        if edu >= 2 and "education" not in kinds:
            sec.kind = "education"
        elif ranges >= 2 and bodies >= 2 and "experience" not in kinds:
            sec.kind = "experience"
        kinds.add(sec.kind)


# ===========================================================================
# 9. Entry segmentation (experience / education / projects / certificates)
# ===========================================================================
def _sig(l: Line) -> tuple:
    return (l.font, round(l.size * 2) / 2, l.lead_bold, l.italic, bool(l.marker))


def _xmatch(a: Line, b: Line) -> bool:
    return abs(a.x0 - b.x0) <= 3.5 or (a.x1 > 0 and b.x1 > 0 and abs(a.x1 - b.x1) <= 2.0
                                       and abs(a.x0 - b.x0) > 3.5 and a.segs and b.segs
                                       and len(a.segs) == 1 and len(b.segs) == 1)


def _bodyish(l: Line, kind: str = "") -> bool:
    """Reads like description text (a bullet, a sentence) rather than an entry header."""
    t = l.flat
    nw = l.nwords
    if l.marker in ("glyph", "num"):
        return True
    if kind == "education" and nw <= 28 and (find_degree(t) or has_institution(t)
                                             or GPA_RX.search(t)):
        return False
    sentence_end = nw >= 4 and (t.endswith((".", ";")) or first_alpha_lower(t)) \
        and not any(d.is_range for d in l.dates)
    if l.dates and nw <= 14 and not sentence_end:
        return False
    if nw <= 18 and " | " in t and not t.endswith("."):
        return False                       # "Title | Company | City, ST" header rows run long
    if nw >= 11:
        return True
    if nw >= 5 and t.endswith((".", ";")):
        return True
    if nw >= 4 and first_alpha_lower(t):
        return True
    return False


def _is_body_line(l: Line, lead: Line, kind: str, styled: bool) -> bool:
    if l.marker and (not styled or _sig(l) != _sig(lead)):
        return True
    if _bodyish(l, kind):
        return True
    # indented under the header - unless it lines up with one of the header's own cells
    lead_xs = [s["x0"] for s in lead.segs] or [lead.x0]
    if (styled and l.x1 and not l.dates and l.x0 > min(lead_xs) + 5 and l.nwords >= 2
            and not any(abs(l.x0 - x) <= 3.5 for x in lead_xs)):
        centred = l.x1 < lead.x1 - 5 and abs((l.x0 + l.x1) - (lead.x0 + lead.x1)) < 12
        if not centred and not parse_location(l.flat) and not (
                kind == "education" and (find_degree(l.flat) or has_institution(l.flat))):
            return True
    return False


def _leader_starts(lines: List[Line], kind: str) -> Optional[List[int]]:
    """Entry starts = lines that look exactly like the first line of the section."""
    if len(lines) < 2 or not lines[0].size:
        return None
    lead = lines[0]
    # in a right-aligned column the lines share their right edge instead of the left one
    right_aligned = sum(1 for l in lines if abs(l.x1 - lead.x1) <= 2.0) >= 0.6 * len(lines)
    idx = [i for i, l in enumerate(lines) if _sig(l) == _sig(lead)
           and (abs(l.x0 - lead.x0) <= 3.5 or (right_aligned and _xmatch(l, lead)))]
    if len(idx) == len(lines) or (len(lines) >= 4 and len(idx) > 0.5 * len(lines)):
        return None                        # that style is not specific to entry headers
    starts = [idx[0]]
    for a, b in zip(idx, idx[1:]):
        if b == a + 1 and not (lines[a].dates and lines[b].dates):
            continue                       # two-line header in the same style
        starts.append(b)
    dated = sum(1 for l in lines if l.dates and l.nwords <= 14 and l.marker != "glyph"
                and (kind == "education" or any(d.is_range for d in l.dates)))
    if dated >= 2 and len(starts) < 0.6 * dated:
        return None
    return starts


def _anchor_starts(lines: List[Line], kind: str) -> Optional[List[int]]:
    """Entry starts derived from the lines that carry a date."""
    anchors = [i for i, l in enumerate(lines) if l.dates and not _bodyish(l, kind)]
    if not anchors:
        anchors = [i for i, l in enumerate(lines)
                   if l.marker and l.nwords <= 14 and any(d.is_range for d in l.dates)]
        return anchors or None
    first = anchors[0]
    n_before = 0
    while n_before < min(first, 3) and not _bodyish(lines[first - 1 - n_before], kind):
        n_before += 1
    starts, prev = [], -1
    for a in anchors:
        s, k = a, 0
        while (s - 1 > prev and k < n_before and not _bodyish(lines[s - 1], kind)
               and not lines[s - 1].dates):
            s -= 1
            k += 1
        s = _outdented_header(lines, s, prev)
        if not starts or s > starts[-1]:
            starts.append(s)
        prev = a
    return starts


def _outdented_header(lines: List[Line], a: int, prev: int) -> int:
    """First line of a long header ("Adaptify Pty. Ltd, 582 Swan St, ..." above its dates) that
    follows a bullet list: it stands clearly left of the bullets, a wrapped bullet does not."""
    for j in range(a - 1, max(prev, a - 4), -1):
        l = lines[j]
        if l.marker or l.dates or not l.x0:
            return a
        above = lines[j - 1] if j else None
        if above is not None and above.marker and above.page == l.page and above.x0 - l.x0 > 15:
            return j
        if above is not None and above.page != l.page and company_rules.split_company(l.flat)[1]:
            return j
        if above is not None and not above.marker and above.x0 - l.x0 > 15:
            return j
    return a


def _structural_starts(lines: List[Line], kind: str) -> List[int]:
    """No dates and no usable typography: use bullets, blank lines, degree repetition."""
    starts = [0]
    if kind == "education":
        has_deg = has_inst = False
        for i, l in enumerate(lines):
            d, ins = bool(find_degree(l.flat)), has_institution(l.flat)
            if i and ((d and has_deg) or (ins and has_inst)) and not l.marker:
                starts.append(i)
                has_deg = has_inst = False
            has_deg, has_inst = has_deg or d, has_inst or ins
        return starts
    seen_body = False
    for i, l in enumerate(lines[1:], 1):
        if _bodyish(l, kind):
            seen_body = True
        elif seen_body or l.blank_before:
            starts.append(i)
            seen_body = False
    return starts


@dataclass
class Entry:
    header: List[Line]
    body: List[Line]


def segment_entries(lines: List[Line], kind: str, styled: bool) -> List[Entry]:
    if not lines:
        return []
    starts = (_leader_starts(lines, kind) if styled else None) \
        or ((_edu_bullet_starts(lines) or _edu_starts(lines)) if kind == "education" else None) \
        or _anchor_starts(lines, kind) or _structural_starts(lines, kind)
    starts = sorted(set(starts))
    if starts[0] != 0:
        starts[0] = 0                      # stray lines before the first entry join it
    entries = []
    for k, s in enumerate(starts):
        chunk = lines[s:starts[k + 1] if k + 1 < len(starts) else len(lines)]
        lead = chunk[0]
        header, i = [lead], 1
        if lead.marker in ("glyph", "num") and not lead.dates and not styled:
            header, i = [], 0              # a bare bullet list: no header at all
        while i < len(chunk) and len(header) < 5 and not _is_body_line(chunk[i], lead, kind, styled):
            header.append(chunk[i])
            i += 1
        entries.append(Entry(header, chunk[i:]))
    return entries


def body_to_bullets(body: List[Line], base_pitch: float = 0.0) -> List[str]:
    """Rebuild bullet points / paragraphs from the description lines of an entry."""
    if not body:
        return []
    items: List[str] = []
    if any(l.marker for l in body):
        for l in body:
            if l.marker or not items:
                items.append(l.flat)
            else:
                items[-1] = join_wrapped(items[-1], l.flat)
        return _split_inline_bullets([i for i in items if i])
    right = max(l.x1 for l in body)
    left = min(l.x0 for l in body)
    for i, l in enumerate(body):
        t = l.flat
        new = i == 0
        if not new and t[:1].isupper():
            prev = body[i - 1]
            pt = prev.flat
            first = re.sub(r"[^A-Za-z-]", "", t.split()[0]) if t.split() else ""
            verbish = bool(re.fullmatch(r"(?:Co-)?[A-Z][a-z]+ed|Led|Built|Ran|Wrote|Drove|Won|Made|"
                                        r"Grew|Took|Held|Sold|Taught|Spoke|Oversaw|Began|Set|Cut",
                                        first))
            connector = bool(re.search(r"(?i)(?:\b(?:and|or|the|of|to|a|an|in|for|with|by|on|at|"
                                       r"from|et|de|des|du|la|le)|[,&])$", pt))
            new = (pt.endswith((".", "!", "?", ";"))
                   or l.blank_before
                   or (base_pitch and l.pitch > base_pitch * 1.07 + 0.2)
                   or (right - left > 80 and prev.x1 and prev.x1 < right - 0.25 * (right - left)
                       and not connector)
                   or (verbish and not connector))
        if new:
            items.append(t)
        else:
            items[-1] = join_wrapped(items[-1], t)
    return _split_inline_bullets([i for i in items if i])


def _split_inline_bullets(items: List[str]) -> List[str]:
    """'Did A. * Did B * Did C' typed as one paragraph -> three items."""
    out: List[str] = []
    for it in items:
        parts = re.split(r"\s+[*•]+(?:\s+[*•]+)*\s+(?=[A-Z])", it)
        out += [p.strip(" *•") for p in parts if p.strip(" *•")] if len(parts) >= 3 else [it]
    return out


def _base_pitch(lines: List[Line]) -> float:
    """Typical distance between two wrapped lines of the same paragraph."""
    pitches = sorted(l.pitch for l in lines if l.pitch > 0 and not l.marker)
    return pitches[len(pitches) // 3] if len(pitches) >= 3 else 0.0


# ---- header cells -----------------------------------------------------------
def _title_score(s: str) -> int:
    toks = re.findall(r"[a-z]+", fold(s))
    score = 0
    for t in toks:
        if t in TITLE_WORDS or (t.endswith("s") and t[:-1] in TITLE_WORDS and t not in ORG_WORDS):
            score += 3
        elif t in SENIORITY_WORDS:
            score += 1
    return score


def _org_score(s: str) -> int:
    toks = re.findall(r"[a-z]+", fold(s))
    score = 3 if toks and toks[-1] in ORG_SUFFIX else 0
    score += min(4, 2 * sum(1 for t in toks if t in ORG_WORDS))
    if re.search(r"(?i)&\s*(?:co|sons|associates|partners)\b", s):
        score += 2
    return score


def _loc_from_paren(inner: str) -> Optional[Tuple[Optional[Dict[str, Any]], bool]]:
    remote, loc = False, None
    for piece in re.split(r"\s+-\s+|\s*/\s*|\s*\|\s*", inner):
        piece = piece.strip()
        if REMOTE_RX.fullmatch(fold(piece)):
            remote = True
        else:
            pl = parse_location(piece, allow_single=True)
            if not pl:
                return None
            loc = pl
    return (loc, remote) if (loc or remote) else None


_PLACEHOLDER_LOC_RX = re.compile(r"\bCity\s*,\s*State(?:\s*,\s*(?:USA?|[A-Z][a-z]+))?(?![a-z])")
_PLACEHOLDER_HEAD_RX = re.compile(
    r"^(?P<head>.*?\bCompany Name\b(?:\s*\|)?(?:\s*City\s*,\s*State(?:\s*,\s*USA?)?)?)\s+(?P<rest>\S.*)$")
_RANGE_WORD_RX = re.compile(r"(?i)^(?:to|till|until|-+|à|au|bis)$")


_DATE_PIECE_RX = re.compile(rf"(?i)(?:{_MON}\.?|{_MON}\.?\s*'?\d{{2,4}}|'?\d{{4}})?\s*"
                            rf"(?:-|–|to|till|until)?\s*(?:{_PRESENT})?\s*")
_LONE_BULLET_RX = re.compile(r"[oO\-*\u2022\u25e6\u25aa\u25cf\u27a2\u27a4\u2023\u00b7]")


def _wrapped_column_range(a: Line, b: Line) -> Optional[List[Line]]:
    """"May 2021 -<TAB>Associate" / "November 2021<TAB>SS&C Globeop" is one job: the range is
    completed on the first line, the second keeps the rest."""
    ca, cb = a.text.split(TAB), b.text.split(TAB)
    if len(ca) < 2 or len(cb) < 2 or a.page != b.page or a.col != b.col or abs(a.x0 - b.x0) > 4:
        return None
    left, right = ca[0].strip(), cb[0].strip()
    if not re.search(r"(?i)(?:-|\bto)$", left) or not is_date_only(re.sub(r"(?i)(?:-|\bto)$", "", left)):
        return None
    joined = f"{left} {right}"
    ds = find_dates(joined)
    if not (ds and ds[0].is_range and is_date_only(joined)):
        return None
    return [a.with_text(TAB.join([joined] + ca[1:])), b.with_text(TAB.join(cb[1:]))]


def normalise_lines(lines: List[Line]) -> List[Line]:
    """Repair two extraction artefacts before any parsing:

    * a date range broken over lines ("April 2012" / "to" / "January 2013");
    * an entry header with its description glued on the same line, which is only
      detectable when the header ends in the anonymisation placeholders.
    """
    out: List[Line] = []
    i = 0
    lines = [l.with_text(re.sub(r"\s+[\u2022\u25cf\u25aa]\s*$", "", l.text))
             if re.search(r"\w.*\s[\u2022\u25cf\u25aa]\s*$", l.text) else l for l in lines]
    while i < len(lines):
        l = lines[i]
        # bullet symbols on their own lines ("o" / "-" of Word lists, split off by the
        # extractor, sometimes several in a row before their texts): each one is the
        # bullet of one of the following text lines, never text (a project named "o")
        if _LONE_BULLET_RX.fullmatch(l.text.strip()):
            k = i
            while k < len(lines) and _LONE_BULLET_RX.fullmatch(lines[k].text.strip()):
                k += 1
            for j in range(k, min(len(lines), k + (k - i))):
                if lines[j].page == l.page:
                    lines[j] = lines[j].with_text(lines[j].text, marker=lines[j].marker or "glyph")
            i = k
            continue
        # "o<TAB>text" / "o text": the first cell is the bullet symbol
        cells = l.text.split(TAB)
        if len(cells) > 1 and _LONE_BULLET_RX.fullmatch(cells[0].strip()) and cells[1].strip():
            l = l.with_text(TAB.join(cells[1:]), marker=l.marker or "glyph")
        elif l.marker == "glyph" and re.match(r"^\s*[oO]\s+(?=\S)", l.text):
            l = l.with_text(re.sub(r"^\s*[oO]\s+", "", l.text, count=1))
        pair = _wrapped_column_range(l, lines[i + 1]) if i + 1 < len(lines) else None
        if pair:
            out += pair
            i += 2
            continue
        # a date range wrapped in a narrow column: "November" / "2022 -" / "May 2023"
        if _DATE_PIECE_RX.fullmatch(l.flat):
            joined, k = l.flat, i + 1
            while k < len(lines) and k - i < 4:
                nx = lines[k]
                if (nx.page != l.page or nx.col != l.col or abs(nx.x0 - l.x0) > 4
                        or not _DATE_PIECE_RX.fullmatch(nx.flat)
                        or (nx.top and lines[k - 1].top and nx.top - lines[k - 1].top > 25)):
                    break
                joined, k = joined + " " + nx.flat, k + 1
                ds = find_dates(joined)
                if ds and ds[0].is_range and is_date_only(joined):
                    break
            ds = find_dates(joined)
            if k > i + 1 and ds and ds[0].is_range and is_date_only(joined) \
                    and not (find_dates(l.flat) and find_dates(l.flat)[0].is_range):
                out.append(l.with_text(joined))
                i = k
                continue
        if (i + 2 < len(lines) and is_date_only(l.flat) and _RANGE_WORD_RX.match(lines[i + 1].flat)
                and (is_date_only(lines[i + 2].flat)
                     or re.fullmatch(_PRESENT, lines[i + 2].flat, re.I))):
            out.append(l.with_text(f"{l.flat} {lines[i + 1].flat} {lines[i + 2].flat}"))
            i += 3
            continue
        m = _PLACEHOLDER_HEAD_RX.match(l.flat) if "Company Name" in l.text else None
        if m and len(m.group("rest").split()) >= 9 and not find_dates(m.group("rest")[:60]):
            out.append(l.with_text(m.group("head")))
            out.append(l.with_text(m.group("rest"), x0=l.x0 + 12, marker=l.marker or "glyph"))
        else:
            out.append(l)
        i += 1
    return out


_TECH_LABEL_RX = re.compile(r"(?i)^\s*(?:tech(?:nology|nologies|nical)?\s*stack|technologies(?:\s+used)?|"
                            r"tools?(?:\s+(?:used|and\s+technologies))?|environment|skills\s+used|"
                            r"tech|technology\s+used)\s*[:\-]\s*(\S.*)$")
_ENTRY_LABEL_WORD = (r"(?:(?:key|major|main|primary|job|my|work|daily)\s+)?(?:roles?|responsibilit(?:y|ies)|"
                     r"duties|tasks|achievements?|accomplishments?|kras?|key\s+result\s+areas|"
                     r"profile|description|deliverables|highlights|contributions?)")
_ENTRY_LABEL_RX = re.compile(rf"{_ENTRY_LABEL_WORD}(?:\s+(?:and\s+)?{_ENTRY_LABEL_WORD})*(?:\s+handled)?")
_TOTAL_EXP_RX = re.compile(r"(?i)^\s*total\s+(?:work\s+|professional\s+)?experience\b")


# what is left of "... from 07/01/2018 to 30/4/2020." once the dates are taken out
_DATE_INTRO_RX = re.compile(r"""(?i)(?:(?<=[\s("',])|^)(?:from|since|during|till|until|to|w\.?e\.?f\.?)\s*(?=["'().,\s]*$)""")


def parse_header_cells(header: List[Line], kind: str) -> Dict[str, Any]:
    """Pull dates, place, work mode and tech lists out of an entry header.

    What is left ("parts") is the raw material for title / company / degree.
    """
    res: Dict[str, Any] = {"date": None, "location": None, "remote": False,
                           "employment": None, "tech": [], "parts": []}
    for li, l in enumerate(header):
        for cell in l.cells:
            # anonymised resumes keep the literal placeholders "Company Name" / "City, State"
            cell = _PLACEHOLDER_LOC_RX.sub(" | ", re.sub(r"\s+,", ",", cell))
            cell = re.sub(r"\s*\bCompany Name\b\s*", " | Company Name | ", cell).strip(" |")
            for sub in re.split(r"\s+\|\s+|\s+[\u2022\u00b7]\s+|\s\|\s*$", cell):
                s = sub
                ds = find_dates(s)
                if ds:
                    best = next((d for d in ds if d.is_range), ds[0])
                    if res["date"] is None or (best.is_range and not res["date"].is_range):
                        res["date"] = best
                    for d in sorted(ds, key=lambda d: d.pos[0], reverse=True):
                        s = s[:d.pos[0]] + " " + s[d.pos[1]:]
                    s = _DURATION_RX.sub(" ", s)
                    s = _DATE_INTRO_RX.sub(" ", s)
                s = strip_seps(s)
                if not s:
                    continue
                m = re.search(r"\(([^()]{2,90})\)\s*$", s)
                if m:
                    inner = m.group(1).strip()
                    lp = _loc_from_paren(inner)
                    if lp:
                        res["location"] = res["location"] or lp[0]
                        res["remote"] = res["remote"] or lp[1]
                        s = strip_seps(s[:m.start()])
                    elif EMPLOYMENT_RX.fullmatch(fold(inner)):
                        res["employment"] = inner
                        s = strip_seps(s[:m.start()])
                    elif kind in ("experience", "project") and (
                            "," in inner or fold(inner) in SKILL_TAXONOMY):
                        res["tech"] += [strip_seps(x) for x in split_top_level(inner) if strip_seps(x)]
                        s = strip_seps(s[:m.start()])
                    if not s:
                        continue
                if kind in ("experience", "project"):
                    m = _TECH_LABEL_RX.match(s)
                    if m:                       # "Tech Stack: React, Redux" is not the company
                        res["tech"] += [strip_seps(x) for x in split_top_level(m.group(1))
                                        if strip_seps(x)]
                        continue
                    if _ENTRY_LABEL_RX.fullmatch(_norm_heading(s)) or _TOTAL_EXP_RX.match(s):
                        continue                # "Key Responsibilities", "Achievements / Tasks"
                f = fold(s)
                if REMOTE_RX.fullmatch(f):
                    res["remote"] = True
                    continue
                pl = parse_location(s)
                if pl:
                    res["location"] = res["location"] or pl
                    continue
                s2, pl = peel_trailing_location(s)
                if pl and s2:
                    res["location"] = res["location"] or pl
                    s = s2
                m = re.search(r"(?i)[\s,(-]+(remote|hybrid|on-?site)\)?$", s)
                if m and len(s) > len(m.group(0)) + 2:
                    res["remote"] = res["remote"] or fold(m.group(1)) == "remote"
                    s = strip_seps(s[:m.start()])
                if s:
                    res["parts"].append((s, li))
    return res


def _loc_out(loc: Optional[Dict[str, Any]], remote: bool) -> Optional[str]:
    if loc and loc.get("raw") and not loc.get("is_remote"):
        return loc["raw"] + (" (Remote)" if remote else "")
    return "Remote" if remote or (loc and loc.get("is_remote")) else None


def _date_out(d: Optional[DateSpan], point_is_start: bool = False) -> Dict[str, Any]:
    """``point_is_start``: a lone date on a job ("Summer 2015") is when it happened; on a
    degree it is the graduation date, so only the end is filled."""
    if not d:
        return {"date_range": None, "start_date": None, "end_date": None, "is_current": False}
    start = d.end_iso if point_is_start and not d.is_range else d.start_iso
    return {"date_range": d.raw, "start_date": start, "end_date": d.end_iso,
            "is_current": d.current}


def _split_title_company(parts: List[str]) -> Tuple[List[str], Optional[int], Optional[int]]:
    """-> (candidate strings, title index or None, company index or None).

    Only decides when the lexicon gives evidence; None means "undecided" and
    the section-wide positional vote settles it afterwards.
    """
    cands = list(parts)
    if not cands:
        return cands, None, None
    if len(cands) == 1:
        s = cands[0]
        m = re.match(r"^(.+?)\s+(?:at|@|chez)\s+(.+)$", s)
        if m and _title_score(m.group(1)) > 0 and _title_score(m.group(2)) == 0:
            cands = [m.group(1), m.group(2)]
        else:
            pieces = [p for p in (strip_seps(x) for x in re.split(r"\s+-\s+|\s+-(?=[A-Z])", s)) if p]
            if len(pieces) >= 2:
                orgish = [_org_score(p) > 0 or _title_score(p) == 0 for p in pieces]
                if any(orgish) and any(_title_score(p) > 0 for p in pieces):
                    cands = pieces if len(pieces) == 2 else [pieces[0], " - ".join(pieces[1:])]
                elif not any(_title_score(p) > 0 for p in pieces):
                    cands = pieces if len(pieces) == 2 else cands
            elif s.count(",") >= 1:
                a, b = (strip_seps(x) for x in s.rsplit(",", 1))
                toks = re.findall(r"[a-z]+", fold(b))
                if a and b and not (toks and all(t in ORG_SUFFIX for t in toks)) and len(b) > 2:
                    cands = [a, b]
    if len(cands) == 1:
        t, o = _title_score(cands[0]), _org_score(cands[0])
        if t > o:
            return cands, 0, None
        if o > 0:
            return cands, None, 0
        return cands, None, None
    diffs = [_title_score(c) - _org_score(c) for c in cands]
    best = max(range(len(cands)), key=lambda i: diffs[i])
    if diffs[best] > 0 and sum(1 for d in diffs if d == diffs[best]) == 1:
        rest = [i for i in range(len(cands)) if i != best]
        comp = max(rest, key=lambda i: (_org_score(cands[i]) - max(_title_score(cands[i]), 0), -i))
        return cands, best, comp
    orgs = [i for i in range(len(cands)) if _org_score(cands[i]) > 0 and diffs[i] < 0]
    if len(orgs) == 1 and len(cands) == 2:
        return cands, 1 - orgs[0], orgs[0]
    return cands, None, None


_KV_LINE_RX = re.compile(r"^\s*(?P<label>[A-Za-z][A-Za-z'/ ]{1,30}?)\s*(?::\s*-?|-\s*:?\s)\s*(?P<val>.*)$")
_KV_FIELDS = [
    ("company", re.compile(r"(?:name\s+of\s+(?:the\s+)?)?(?:company|organi[sz]ation|employer|firm)"
                           r"(?:'s)?(?:\s+name)?", re.I)),
    ("title", re.compile(r"designation|position(?:\s+held)?|role|job\s+title|title|post", re.I)),
    ("period", re.compile(r"period|duration|tenure|dates?|working\s+(?:since|period)|from|"
                          r"time\s+period|work\s+period|experience", re.I)),
    ("location", re.compile(r"location|place|city|work\s+location", re.I)),
]


def _parse_kv_experience(sec_lines: List[Line]) -> Optional[List[Dict[str, Any]]]:
    """Jobs written as labelled lines:
        Company Name : Oxford Global Service
        Period : November 2012 to February 2014
        Designation : Office Administrator
    A label seen again starts the next job. None when the section is not written this way."""
    if sum(1 for l in sec_lines if _KV_COMPANY_RX.match(l.flat)) < 2:
        return None
    base = _base_pitch(sec_lines)
    blocks: List[Tuple[Dict[str, str], List[Line]]] = []
    fields: Dict[str, str] = {}
    body: List[Line] = []
    waiting: Optional[str] = None                  # "Company Name :" with the value below
    for l in sec_lines:
        text = l.flat.strip()
        if waiting:
            fields[waiting], waiting = text.strip(" :-."), None
            continue
        m = _KV_LINE_RX.match(text)
        key = None
        if m:
            key = next((k for k, rx in _KV_FIELDS if rx.fullmatch(m.group("label").strip())), None)
        if key is None:
            if fields or body:
                body.append(l)
            continue
        if key in fields or (key == "company" and "company" not in fields and body and fields):
            blocks.append((fields, body))
            fields, body = {}, []
        val = m.group("val").strip(" :-.")
        if val:
            fields[key] = val
        else:
            waiting = key
    if fields:
        blocks.append((fields, body))
    out = []
    for fields, body in blocks:
        dates = find_dates(fields.get("period", "")) or [d for l in body for d in l.dates][:1]
        d = dates[0] if dates else None
        body = [l for l in body if re.search(r"[A-Za-z]{2}", l.flat)]   # page numbers, "1 -"
        out.append({
            "title": smart_case(fields.get("title")), "company": smart_case(fields.get("company")),
            "location": fields.get("location"),
            **_date_out(d, point_is_start=True),
            "duration_months": d.months() if d and d.is_range else None,
            "employment_type": None, "technologies": [], "description": None,
            "bullets": body_to_bullets(body, base),
            "_raw": " | ".join(f"{k}: {v}" for k, v in fields.items())[:400],
        })
    return out if len(out) >= 2 else None


_AS_RX = re.compile(r"^(?:(?:in|at|with|for)\s+)?(?P<left>.+?)\s+as\s+(?:an?\s+)?(?P<right>[^,;|]+?)\.?$",
                    re.I)
_AS_VERBS = {"worked", "working", "work", "served", "serving", "joined", "employed", "appointed",
             "promoted", "hired", "intern", "interned", "currently", "presently"}


def _split_as_title(title: str, company: Optional[str], location: Optional[str]
                    ) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """"HDFC Bank, Mumbai as Deputy Manager" / "in Tata AIG as Researcher": the role is
    after "as". Returns (title, company, location, leftover description)."""
    m = _AS_RX.match(title.strip())
    if not m:
        return title, company, location, None
    left, right = m.group("left").strip(" ,-:"), m.group("right").strip(" ,-:")
    if not right or (len(right.split()) > 4 and _title_score(right) == 0):
        return title, company, location, None
    if fold(left).split()[-1] in _AS_VERBS:              # "Worked as Sales Executive"
        return right, company, location, None
    why = None
    if company is None:
        parts = [p.strip() for p in left.split(",")]
        if len(parts) > 1 and not location and len(parts[-1].split()) <= 3:
            location = parts.pop()
        company = ", ".join(parts)
        words = company.split()
        if len(words) > 5 and re.search(r"\s(?:of|at|for|in)\s", company):
            why = company                               # "Study of X at Reliance Market"
            company = re.split(r"\s(?:of|at|for|in)\s", company)[-1].strip()
    elif len(left.split()) <= 3 and _org_score(left) == 0 and not location:
        location = left                                 # company already known: left is the city
    elif fold(left) not in fold(company):
        return title, company, location, None
    return right, company, location, why


def parse_experience(sec_lines: List[Line], styled: bool, section_title: str = "") -> List[Dict[str, Any]]:
    kv = _parse_kv_experience(sec_lines) or company_rules.sentence_jobs(sec_lines)
    if kv:
        if section_title:
            for e in kv:
                e["section"] = section_title
        return kv
    entries = segment_entries(sec_lines, "experience", styled)
    base = _base_pitch(sec_lines)
    staged = []
    for e in entries:
        info = parse_header_cells(e.header, "experience")
        cands, ti, ci = _split_title_company([p for p, _ in info["parts"]])
        staged.append((e, info, cands, ti, ci))
    # positional vote: where does the title sit in the entries we are sure about?
    votes = Counter((len(c), ti) for _, _, c, ti, ci in staged if ti is not None and len(c) >= 2)
    out = []
    for e, info, cands, ti, ci in staged:
        if ti is None and ci is None and cands:
            same = {k[1]: v for k, v in votes.items() if k[0] == len(cands)}
            ti = max(same, key=same.get) if same else 0
            ci = next((i for i in range(len(cands)) if i != ti), None)
        elif ti is None and ci is not None and len(cands) >= 2:
            ti = next(i for i in range(len(cands)) if i != ci)
        elif ci is None and ti is not None and len(cands) >= 2:
            ci = next(i for i in range(len(cands)) if i != ti)
        title = cands[ti] if ti is not None and ti < len(cands) else None
        company = cands[ci] if ci is not None and ci < len(cands) else None
        extra = [c for i, c in enumerate(cands) if i not in (ti, ci)]
        bullets = body_to_bullets(e.body, base)
        if not (title or company or bullets or info["date"]):
            continue
        d = info["date"]
        location = _loc_out(info["location"], info["remote"])
        if title:
            title, company, location, why = _split_as_title(title, company, location)
            if why:
                extra.append(why)
        entry = {
            "title": smart_case(title), "company": smart_case(company),
            "location": location,
            **_date_out(d, point_is_start=True),
            "duration_months": d.months() if d and d.is_range else None,
            "employment_type": info["employment"],
            "technologies": list(dict.fromkeys(info["tech"])),
            "description": " ".join(extra) or None,
            "bullets": bullets,
            "_raw": "\n".join(l.flat for l in e.header)[:400],
        }
        if section_title:
            entry["section"] = section_title
        company_rules.clean_job(entry)
        out.append(entry)
    return out


def _degree_and_field(p: str, deg: Tuple[int, int, str]) -> Tuple[str, Optional[str]]:
    start, end, _ = deg
    degree = p[:end].strip(" ,-")
    rest = p[end:]
    m = re.match(r"(?i)\s*(?:degree\s+)?(?:,|:|\bin\b|\ben\b|\bof\b|\b[eè]s\b|\bde\b|d'|\bwith\s+"
                 r"(?:a\s+)?(?:major|specialization|concentration)\s+in\b)\s*(.+)$", rest)
    field_ = m.group(1) if m else (rest.strip() if re.match(r"\s+[A-ZÀ-Ý]", rest) else None)
    if field_:
        field_ = re.split(r"\s*[|(;]|\s+-\s+|,\s*(?=(?:minors?|concentration|gpa|honou?rs|magna|"
                          r"summa|cum|with|specializ\w*|major|mention|first|second|upper|lower|"
                          r"1st|2nd|2:[12]|distinction|merit|thesis)\b)", field_, 1, flags=re.I)[0]
        field_ = strip_seps(field_).rstrip(".")
        if not field_ or len(field_.split()) > 12 or has_institution(field_):
            field_ = None
    return degree, field_


_EDU_PLACEHOLDER_RX = re.compile(
    r"(?:[-|]\s*)?\bCity\b(?!\s+(?:University|College|Colleges|Institute|School|Tech|of)\b)"
    r"(?:\s*,\s*State)?(?:\s*,\s*(?P<c1>[A-Z][A-Za-z]+))?|[-|]\s*State\b(?:\s*,\s*(?P<c2>[A-Z][A-Za-z]+))?")
_EDU_LABEL_RX = re.compile(r"^(?P<label>[A-Z][^:|¦]{1,45}?)\s+:\s")
_INST_MODIFIERS = _words("State Community Technical International National Central Northern Southern "
                         "Eastern Western Junior Christian Baptist City Polytechnic Bible Business "
                         "Medical Law High Middle Senior Vocational Career Graduate Area Regional "
                         "County Public Catholic Lutheran Methodist Valley")
_NAME_PREFIXES = _words("New San Saint St. St North South East West Los Las El La Fort Mount Mt. Santa")
_INST_CONNECTORS = _words("of at for in the and & de del la du des y")
_DELIM = "¦"


def _edu_is_start(l: Line) -> bool:
    """Does this line open a one-line education entry ("Degree : Field ... School")?"""
    if l.marker:
        return False
    t = l.flat
    for d in sorted(l.dates, key=lambda d: d.pos[0], reverse=True):
        t = t[:d.pos[0]] + " " + t[d.pos[1]:]
    t = strip_seps(t)
    d = find_degree(t)
    return bool((d and d[0] <= 2) or _EDU_LABEL_RX.match(t) or (d and has_institution(t[:d[0]])))


def _edu_starts(lines: List[Line]) -> Optional[List[int]]:
    """Entry starts for typography-free education sections whose entries begin with the
    degree. Sections that list the school first are left to the date-anchor logic."""
    first = next((i for i, l in enumerate(lines) if not is_date_only(l.flat)), None)
    if first is None or not _edu_is_start(lines[first]):
        return None
    starts = []
    for i, l in enumerate(lines):
        if _edu_is_start(l) and not is_date_only(l.flat):
            starts.append(i - 1 if i and is_date_only(lines[i - 1].flat) and not lines[i - 1].marker else i)
    return starts


_EDU_SENTENCE_RX = re.compile(r"(?i)^(?P<deg>.+?)\s+from\s+(?P<inst>.+)$")
_EDU_YEAR_WORDS_RX = re.compile(r"(?i)\s*(?:(?:passed|completed)\s+)?(?:in|since|during)?\s*(?:the\s+)?(?:year(?:\s+of\s+passing)?)?"
                                r"\s*[:\-]?\s*$")


def _edu_opens(l: Line) -> bool:
    d = find_degree(l.flat)
    return bool(d and d[0] <= 2)


def _edu_bullet_starts(lines: List[Line]) -> Optional[List[int]]:
    """A list with one degree per bullet ("M.Tech ..." / "Higher Secondary, ..."): each is an entry."""
    starts = [i for i, l in enumerate(lines) if l.marker and _edu_opens(l)]
    return starts if len(starts) >= 2 and starts[0] == 0 else None


def _edu_sentence(e: "Entry") -> Optional[Dict[str, Any]]:
    """"B.Tech in Mechanical Engineering from Biju Patnaik University, Odisha in the year 2015"."""
    text = ""
    for l in e.header + e.body:
        text = join_wrapped(text, l.flat) if text else l.flat
    ds = find_dates(text)
    if len(ds) > 1 or len(text.split()) > 35:
        return None
    body = text
    if ds:
        a, b = ds[0].pos
        if len(text[b:].strip(" .)")) > 25:
            return None
        body = _EDU_YEAR_WORDS_RX.sub("", text[:a].rstrip(" ("))
    m = _EDU_SENTENCE_RX.match(body.strip(" .,"))
    d = find_degree(m.group("deg")) if m else None
    if not d or d[0] > 2 or not has_institution(m.group("inst")) or find_degree(m.group("inst")):
        return None
    degree, field_ = _degree_and_field(m.group("deg"), d)
    if field_ is None:
        p = re.search(r"\(\s*([^()]{2,40}?)\s*\)", m.group("deg")[d[1]:])
        field_ = p.group(1) if p else None
    inst, _, place = m.group("inst").partition(",")
    if not has_institution(inst):
        inst, place = m.group("inst"), ""
    return {"institution": smart_case(re.sub(r"^\(\s*[A-Z]{2,8}\s*\)\s*", "", inst).strip(" .,")), "degree": degree,
            "degree_level": d[2], "field_of_study": field_, "location": place.strip(" .,") or None,
            **_date_out(ds[0] if ds else None), "gpa": None, "details": []}


def _split_glued_institution(seg: str, need_field: bool) -> Tuple[Optional[str], Optional[str], str]:
    """'Journalism California State University Willing to relocate' ->
    (field, institution, leftover). There is no delimiter, so the school is grown
    outwards from its keyword ('University', 'College', ...)."""
    m = INSTITUTION_RX.search(seg) or INSTITUTION_ACR_RX.search(seg)
    if not m:
        return (seg or None), None, ""
    left, right = seg[:m.start()].split(), seg[m.end():].split()
    take = len(left)
    if need_field:
        take = 0
        followed_by_of = bool(right) and right[0].lower() in ("of", "at", "for")
        univ = fold(m.group(0)).startswith("univ")
        while take < len(left) and left[-1 - take] in _INST_MODIFIERS:
            take += 1
        if not (univ and followed_by_of) and take < len(left) and left[-1 - take][:1].isupper():
            take += 1                                  # the proper name: "Dillard" University
            pair = " ".join(left[-1 - take:len(left) - take + 1]) if take < len(left) else ""
            if take < len(left) and (left[-1 - take] in _NAME_PREFIXES or fold(pair) in REGION_NAMES):
                take += 1                              # "New Mexico", "San Diego"
        if take < len(left) and left[-1 - take] == "The":
            take += 1
        take = min(take, max(len(left) - 1, 0))        # the field keeps at least one word
    keep = 0
    while keep < len(right):
        w = right[keep]
        nxt = right[keep + 1] if keep + 1 < len(right) else ""
        if w.lower() in _INST_CONNECTORS and nxt[:1].isupper():
            keep += 2
        elif w[:1].isupper() and not (nxt[:1].islower() and nxt.lower() not in _INST_CONNECTORS):
            keep += 1
        else:
            break
    inst = " ".join(left[len(left) - take:] + [m.group(0)] + right[:keep])
    field_ = " ".join(left[:len(left) - take]) or None
    return field_, strip_seps(inst), " ".join(right[keep:])


def _parse_edu_flat(e: Entry) -> Optional[Dict[str, Any]]:
    """One-line entries without any typography, as produced by resume builders:
        Degree : Field , 2015 School Name | City , State Field
        School Name City , State Degree : Field Field
    The field is usually printed twice; that repetition is the most reliable delimiter."""
    def is_detail(i: int, l: Line) -> bool:           # bullets and "Minor: ..." lines
        return bool(l.marker) or (i > 0 and bool(re.match(r"^[A-Za-z()]{3,20}\s*:", l.flat))
                                  and not find_degree(l.flat))

    every = e.header + e.body
    lines = [l for i, l in enumerate(every) if not is_detail(i, l)]
    details = [c for i, l in enumerate(every) if is_detail(i, l) for c in l.cells]
    text = " ".join(l.flat for l in lines)
    ds = find_dates(text)
    date = next((d for d in ds if d.is_range), ds[0] if ds else None)
    for d in sorted(ds, key=lambda d: d.pos[0], reverse=True):
        text = text[:d.pos[0]] + f" {_DELIM} " + text[d.pos[1]:]
    text = re.sub(r"(?i)\b(?:expected(?:\s+in)?|anticipated|graduat(?:ed|ion)(?:\s+(?:in|date))?)\s*"
                  + _DELIM, _DELIM, text)
    country = None

    def _ph(m: "re.Match[str]") -> str:
        nonlocal country
        c = m.group("c1") or m.group("c2")
        if c and fold(c) in COUNTRIES and fold(c) not in ("us", "usa"):
            country = c
        return f" {_DELIM} "

    text = _EDU_PLACEHOLDER_RX.sub(_ph, re.sub(r"\s+,", ",", text))
    gpa = None
    g = GPA_RX.search(text)
    if g:
        gpa, text = g.group(1).strip(), text[:g.start()] + f" {_DELIM} " + text[g.end():]
    else:
        g = re.search(r"(?<![\d.$/])([0-4]\.\d{1,2})(?![\d.%])", text)
        if g:
            gpa, text = g.group(1), text[:g.start()] + f" {_DELIM} " + text[g.end():]
    text = re.sub(r"\s+", " ", text).strip()

    lab = _EDU_LABEL_RX.match(strip_seps(text.lstrip(_DELIM + " ")))
    d = find_degree(text)
    if lab and not (d and d[0] <= len(lab.group("label")) + 6):
        start = text.find(lab.group("label"))          # "Gold Certification : ...": label = degree
        d = (start, start + len(lab.group("label")), _degree_level(lab.group("label")))
    if not d:
        return None
    before, degree, after = text[:d[0]], text[d[0]:d[1]], text[d[1]:]
    after = re.sub(r"^\s*Degree\b", "", after)
    has_colon = bool(re.match(r"\s*(?::|(?:in|en)\s)", after))     # a field follows
    after = re.sub(r"^\s*(?::|(?:in|en)\s)\s*", "", after)
    inst = field_ = None
    pre = [strip_seps(x) for x in re.split(rf"\s*{_DELIM}\s*|\s+\|\s+", before)]
    pre = [x for x in pre if x]
    if pre and has_institution(pre[-1]):
        inst = pre[-1]
    elif pre and len(pre[-1].split()) <= 4:
        degree = pre[-1] + " " + degree                # "Nursing" + "Diploma"
    segs = [strip_seps(x) for x in re.split(rf"\s*{_DELIM}\s*|\s+\|\s+", after)]
    first, rest = (segs[0] if segs else ""), [s for s in segs[1:] if s]
    leftover: List[str] = []
    if first:
        # the field printed twice brackets the school: "Biology Dillard University Biology"
        wa = first.split()
        tail_text = f" {_DELIM} ".join(rest)
        for n in range(min(7, len(wa)), 0, -1):
            cand = " ".join(wa[:n]).rstrip(",")
            if not cand[:1].isupper() or has_institution(cand) or (n == 1 and len(cand) < 4):
                continue
            hay = " ".join(wa[n:]) + f" {_DELIM} " + tail_text
            m = re.search(r"(?<!\w)" + re.escape(cand) + r"(?!\w)", hay, re.I)
            mid = strip_seps(hay[:m.start()].replace(_DELIM, " ")) if m else ""
            if m and mid and (mid.split()[-1].lower() in _INST_CONNECTORS
                              or (len(mid.split()) < 2 and not has_institution(mid))):
                m = None                 # the "repeat" is part of the name: Institute of <Field>
            if m:
                field_ = cand
                after_rep = hay[m.end():]
                if mid and inst is None:
                    inst = mid
                leftover += [strip_seps(x) for x in after_rep.split(_DELIM) if strip_seps(x)]
                first, rest = "", []
                break
        if first:
            if inst is None and has_institution(first):
                head, _, tail = first.rpartition(", ")
                if has_colon and head and not has_institution(head) and len(tail.split()) <= 4 \
                        and has_institution(tail):
                    field_, (_, inst, extra) = head, _split_glued_institution(tail, False)
                else:
                    field_, inst, extra = _split_glued_institution(first, has_colon)
                leftover += [extra] if extra else []
            else:
                field_ = first if has_colon or inst is not None else None
                if field_ is None:
                    leftover.append(first)
    for seg in rest:
        if inst is None and (has_institution(seg) or (seg[:1].isupper() and len(seg.split()) <= 8
                                                      and not leftover)):
            _, inst, extra = _split_glued_institution(seg, False) if has_institution(seg) else (None, seg, "")
            leftover += [extra] if extra else []
        elif field_ and fold(seg) == fold(field_):
            continue
        else:
            leftover.append(seg)
    if field_:
        half = field_.split()
        if len(half) % 2 == 0 and half[:len(half) // 2] == half[len(half) // 2:]:
            field_ = " ".join(half[:len(half) // 2])   # "Finance Finance"
        field_ = strip_seps(field_).rstrip(".") or None
    if inst and not re.search(r"[A-Za-z]{3}", inst):
        inst = None
    degree = strip_seps(degree)
    return {
        "institution": smart_case(inst), "degree": smart_case(degree) if len(degree) > 4 else degree,
        "degree_level": d[2] if d[2] != "other" else _degree_level(degree),
        "field_of_study": smart_case(field_),
        "location": country, **_date_out(date), "gpa": gpa,
        "details": [x for x in details + leftover if x and len(x) > 2],
    }


def _entry_raw(e: Entry) -> str:
    """The entry's own text (bullets excluded) - what an optional LLM refiner gets to read."""
    return "\n".join(l.flat for l in e.header + e.body if not l.marker)[:500]


# column titles of an education table ("Standard | University/Board | Year | Percentage")
_EDU_COLS = [
    ("gpa", re.compile(r"(?i)^(?:percent\w*|marks?|grades?|c?gpa|cpi|results?|score|division|"
                       r"class|aggregate)\b|^%$")),
    ("year", re.compile(r"(?i)\b(?:years?|passing|passed|batch|duration|dates?|period)\b")),
    ("inst", re.compile(r"(?i)\b(?:universit\w*|boards?|institut\w*|colleges?|schools?)\b")),
    ("degree", re.compile(r"(?i)^(?:stand\w*|std\.?|qualifications?|degrees?|courses?|exam\w*|"
                          r"educations?|programm?e?s?|certificates?|streams?|branch)\b")),
]
_BOARD_RX = re.compile(r"(?i)\b(?:board|vidyalaya|vidyapeeth|mahavidyalaya|cbse|icse)\b")


_EDU_COL_FILLER = _words("of the name in and or no sr s obtained with")


def _edu_col_type(cell: str) -> Optional[str]:
    """Column kind of a header cell, or None. Every word must be a column-title word,
    so a data cell ("Certificate in Python") is never taken for a header."""
    words = re.findall(r"[A-Za-z%]+", cell)
    if not words or len(words) > 5 or re.search(r"\d", cell):
        return None
    for w in words:
        if w.lower() not in _EDU_COL_FILLER and not any(rx.search(w) for _, rx in _EDU_COLS):
            return None
    return next((kind for kind, rx in _EDU_COLS
                 if any(rx.search(w) for w in words)), None)


def _edu_table(sec_lines: List[Line]) -> Optional[Tuple[List[Dict[str, Any]], List[Line], List[Line]]]:
    """An education section laid out as a table with a header row.

    -> (entries, lines before the table, lines after it), or None when there is
    no header row. Each data row is read column by column, so the header row
    is never taken for a degree and the cells never land in the wrong field.
    """
    for hi, head in enumerate(sec_lines):
        cells = head.cells
        if len(cells) < 2:
            continue
        cols = [_edu_col_type(c) for c in cells]
        known = [c for c in cols if c]
        if len(known) < 2 or len(known) < len(cols) - 1 or len(set(known)) < len(known):
            continue
        out: List[Dict[str, Any]] = []
        end = hi + 1
        for l in sec_lines[hi + 1:]:
            row = l.cells
            if len(row) < 2:
                break
            end += 1
            rec: Dict[str, Optional[str]] = {"gpa": None, "year": None, "inst": None, "degree": None}
            extra: List[str] = []
            positional = len(row) == len(cols)
            for i, cell in enumerate(row):
                kind = cols[i] if positional else None
                if positional and kind is None and re.fullmatch(r"\d{1,2}\.?", cell):
                    continue                           # a "Sr. No." column
                if kind is None:                       # read by content
                    if is_date_only(cell):
                        kind = "year"
                    elif re.search(r"\d\s*%|^\d{1,3}(?:[.,]\d+)?$|^[0-9]\.\d+\s*/", cell) \
                            or re.search(r"(?i)\b(?:first|second|third|distinction)\b", cell):
                        kind = "gpa"
                    elif has_institution(cell) or _BOARD_RX.search(cell):
                        kind = "inst"
                    elif find_degree(cell):
                        kind = "degree"
                if kind and rec[kind] is None:
                    rec[kind] = cell
                else:
                    extra.append(cell)
            if not (rec["degree"] or rec["inst"]):
                continue
            deg = rec["degree"]
            d = find_degree(deg) if deg else None
            field_ = None
            if deg and d:
                deg, field_ = _degree_and_field(deg, d)
            dates = find_dates(rec["year"] or "")
            out.append({
                "institution": smart_case(rec["inst"]) if rec["inst"] else None,
                "degree": deg, "degree_level": d[2] if d else None,
                "field_of_study": field_, "location": None,
                **_date_out(dates[0] if dates else None),
                "gpa": rec["gpa"], "details": extra,
                "_raw": " | ".join(row),
            })
        if out:
            return out, sec_lines[:hi], sec_lines[end:]
    return None


def parse_education(sec_lines: List[Line], styled: bool) -> List[Dict[str, Any]]:
    table = _edu_table(sec_lines)
    if table is not None:
        rows, before, after = table
        rest = [e for e in _parse_education_entries(before + after, styled)
                if e["degree"] or (e["institution"] and has_institution(e["institution"]))
                or e["end_date"]]
        return rows + rest
    return _parse_education_entries(sec_lines, styled)


def _parse_education_entries(sec_lines: List[Line], styled: bool) -> List[Dict[str, Any]]:
    if not sec_lines:
        return []
    out = []
    flat_mode = not styled or _leader_starts(sec_lines, "education") is None
    for e in segment_entries(sec_lines, "education", styled):
        sentence = _edu_sentence(e)
        if sentence:
            sentence["_raw"] = _entry_raw(e)
            out.append(sentence)
            continue
        lead = next((l.flat for l in e.header if not is_date_only(l.flat)), "")
        if flat_mode and e.header and (_EDU_LABEL_RX.match(lead) or (
                find_degree(lead) and has_institution(lead) and len(e.header[0].cells) == 1
                and not re.search(r"\s[-|]\s(?!\s*(?:City|State)\b)", lead))):
            flat = _parse_edu_flat(e)
            if flat and (flat["institution"] or flat["degree"]):
                flat["_raw"] = _entry_raw(e)
                out.append(flat)
                continue
        info = parse_header_cells(e.header, "education")
        inst = degree = field_ = gpa = level = None
        leftovers: List[str] = []
        pieces: List[str] = []
        for p, _ in info["parts"]:
            pieces += [x for x in (strip_seps(y) for y in re.split(r"\s+-\s+", p)) if x]
        expanded: List[str] = []
        for p in pieces:                     # "Degree, University" on one line
            if find_degree(p) and has_institution(p) and "," in p:
                expanded += [x for x in (strip_seps(y) for y in p.split(",")) if x]
            else:
                expanded.append(p)
        for p in expanded:
            g = GPA_RX.search(p)
            if g:
                gpa = gpa or g.group(1).strip()
                p = strip_seps(p[:g.start()] + " " + p[g.end():])
                if not p:
                    continue
            if _GPA_BARE_RX.fullmatch(p):
                gpa = gpa or p
                continue
            d = find_degree(p)
            if d and degree is None:
                degree, field_ = _degree_and_field(p, d)
                level = d[2]
                if d[0] > 0 and has_institution(p[:d[0]]) and inst is None:
                    inst, degree = strip_seps(p[:d[0]]), strip_seps(p[d[0]:d[1]])
            elif has_institution(p) and inst is None:
                inst = p
            else:
                leftovers.append(p)
        if degree is None and inst and leftovers:
            degree = leftovers.pop(0)        # a programme name without a degree keyword
        if inst is None and leftovers and degree is not None:
            if field_ is None and len(leftovers) >= 2:
                field_, inst = leftovers.pop(0), leftovers.pop(0)
            elif field_ is not None or not (set(re.findall(r"[a-z]+", fold(leftovers[0]))) & FIELD_WORDS):
                inst = leftovers.pop(0)
        if field_ is None and degree is not None and leftovers and len(leftovers[0].split()) <= 8 \
                and not re.search(r"\d", leftovers[0]):
            field_ = leftovers.pop(0)
        if inst is None and degree is None and leftovers:
            inst = leftovers.pop(0)
        details = leftovers + body_to_bullets(e.body, _base_pitch(sec_lines))
        kept = []
        for det in details:
            if _GPA_BARE_RX.fullmatch(det.strip()):
                gpa = gpa or det.strip()
                continue
            g = GPA_RX.search(det)
            if g and gpa is None:
                gpa = g.group(1).strip()
                if len(det.split()) <= 4:
                    continue
            m = re.match(r"(?i)^(?:major|majeure|sp[ée]cialit[ée]|specialization|concentration)\s*"
                         r"(?:in|en|:)?\s+(.+?)\.?$", det)
            if m and field_ is None:
                field_ = m.group(1)
                continue
            kept.append(det)
        if not (inst or degree):
            continue
        out.append({
            "institution": smart_case(inst), "degree": degree, "degree_level": level,
            "field_of_study": field_, "location": _loc_out(info["location"], False),
            **_date_out(info["date"]), "gpa": gpa, "details": kept,
            "_raw": _entry_raw(e),
        })
    return out


def parse_projects(sec_lines: List[Line], styled: bool) -> List[Dict[str, Any]]:
    out = []
    base = _base_pitch(sec_lines)
    for e in segment_entries(sec_lines, "project", styled):
        info = parse_header_cells(e.header, "project")
        parts = [p for p, _ in info["parts"]]
        name, tech, subtitle, url = None, list(info["tech"]), None, None
        if parts:
            head = parts[0]
            found = find_urls(head, bare="path")
            if found:
                url, head = found[0], strip_seps(head.replace(found[0], " "))
            m = re.match(r"^(.{2,60}?)\s*(?::|\s-\s)\s*(.+)$", head)
            if m and (len(m.group(2).split()) > 3 or "," in m.group(2)):
                head, tail = m.group(1), m.group(2)
                if "," in tail and all(len(x.split()) <= 3 for x in split_top_level(tail)):
                    tech += split_top_level(tail)
                else:
                    subtitle = tail
            name = head
            for p in parts[1:]:
                items = split_top_level(p)
                if len(items) >= 2 and all(len(x.split()) <= 3 for x in items):
                    tech += items
                elif subtitle is None:
                    subtitle = p
        bullets = body_to_bullets(e.body, base)
        kept = []
        for b in bullets:
            m = re.match(r"(?i)^(?:tech(?:nologies|nologie|\s+stack)?|stack|tools|built\s+with|"
                         r"outils|environnement)\s*(?:used)?\s*[:\-]\s*(.+)$", b)
            if m:
                tech += split_top_level(m.group(1).rstrip("."))
                continue
            if url is None:
                found = find_urls(b, bare="path")
                if found and len(b.split()) <= 3:
                    url = found[0]
                    continue
            kept.append(b)
        if not (name or kept):
            continue
        out.append({"name": name, "subtitle": subtitle, **_date_out(info["date"]),
                    "technologies": list(dict.fromkeys(t for t in tech if t)), "url": url,
                    "bullets": kept})
    return out


def _cert_from_text(s: str) -> Optional[Dict[str, Any]]:
    ds = find_dates(s)
    date = None
    if ds:
        d = ds[-1]
        date = d.end_iso or d.start_iso
        for x in sorted(ds, key=lambda d: d.pos[0], reverse=True):
            s = s[:x.pos[0]] + " " + s[x.pos[1]:]
    s = strip_seps(re.sub(r"(?i)\b(?:issued|obtained|completed|expires?|valid\s+until|d[ée]livr[ée])"
                          r"\s*(?:on|in|le|en)?\s*$", "", strip_seps(s)))
    if not s:
        return None
    issuer = None
    m = re.match(r"(?i)^(.+?)\s+(?:-|\||issued\s+by|by|from|par|chez)\s+(.+)$", s)
    if m and len(m.group(1)) > 3:
        s, issuer = strip_seps(m.group(1)), strip_seps(m.group(2))
    return {"name": s.rstrip("."), "issuer": issuer, "date": date}


def parse_certifications(sec: Section, styled: bool) -> List[Dict[str, Any]]:
    lines = sec.lines
    out = []
    starts = _leader_starts(lines, "cert") if styled and not sec.inline else None
    if starts and len(starts) >= 2:
        for e in segment_entries(lines, "cert", styled):
            c = _cert_from_text(e.header[0].flat) if e.header else None
            if not c:
                continue
            rest = [l.flat for l in e.header[1:]] + [l.flat for l in e.body]
            if rest and not c["issuer"] and len(rest[0].split()) <= 8:
                c["issuer"] = strip_seps(rest[0])
            out.append(c)
        return out
    for item in list_items(lines, split_commas=sec.inline):
        c = _cert_from_text(item)
        if c:
            out.append(c)
    return out


# ===========================================================================
# 10. Lists: skills, languages, simple items
# ===========================================================================
def list_items(lines: List[Line], split_commas: bool = False) -> List[str]:
    """Section lines -> clean items (bullets rejoined, cells separated)."""
    raw: List[str] = []
    marked = any(l.marker for l in lines)
    for l in lines:
        if split_commas or (marked and not l.marker and raw and len(l.cells) == 1):
            if raw and not l.marker:
                raw[-1] = join_wrapped(raw[-1], l.flat)
                continue
        raw.extend(l.cells if len(l.cells) > 1 else [l.flat])
    out = []
    for r in raw:
        pieces = split_top_level(r, ",;") if split_commas else split_top_level(r, ";")
        for p in pieces:
            p = strip_seps(p).rstrip(".")
            if p and re.search(r"\w", p):
                out.append(p)
    return out


_RATING_RX = re.compile(r"[\s:\-]*(?:[\u2605\u2606\u25cf\u25cb\u25a0\u25a1\u2b24\u25c9\u2022]{2,}|"
                        r"\d{1,3}\s*%|\d\s*/\s*\d{1,2})\s*$")
_SKILL_LEVEL_RX = re.compile(r"(?i)^(?:expert|advanced|intermediate|beginner|basic|proficient|"
                             r"familiar|fluent|avanc[ée]|interm[ée]diaire|d[ée]butant|notions|"
                             r"ma[iî]trise|bon niveau|working knowledge)$")


def _clean_skill(item: str) -> Optional[str]:
    item = _RATING_RX.sub("", item)
    item = re.sub(r"(?i)^(?:and|et|&)\s+", "", strip_seps(item)).rstrip(".").strip()
    if not item or len(item) > 60 or len(item.split()) > 6 or not re.search(r"[A-Za-z]", item):
        return None
    if _SKILL_LEVEL_RX.fullmatch(item) or EMAIL_RX.search(item):
        return None
    return item


def parse_skills(lines: List[Line], styled: bool, inline: bool = False) -> Dict[str, List[str]]:
    """Skills section -> {category: [skills]} following the section's own structure."""
    # 1. rebuild logical lines (wrapped parentheses, wrapped comma lists)
    logical: List[Tuple[str, Line]] = []
    list_like = sum(1 for l in lines if re.search(r"[,;]", l.text)) >= 0.5 * max(len(lines), 1)
    right = max((l.x1 for l in lines), default=0)
    for l in lines:
        text = l.text
        if logical:
            prev_text, prev_line = logical[-1]
            labelled = bool(re.match(r"^[^:(),;\t]{2,45}(?:\s*\([^)]*\))?\s*:", text))
            wrap = prev_text.count("(") > prev_text.count(")")
            if not wrap and not l.marker and not labelled and list_like and len(l.cells) == 1:
                wrap = prev_text.rstrip().endswith((",", ";", "&", "/")) or (
                    styled and right and prev_line.x1 >= right - 25 and prev_line.nwords >= 6
                    and not (l.lead_bold and not prev_line.lead_bold))
            if wrap:
                logical[-1] = (join_wrapped(prev_text, text), l)
                continue
        logical.append((text, l))

    tree: Dict[str, List[str]] = {}
    current = "General"

    def add(cat: str, raw_item: str) -> None:
        raw_item = raw_item.strip()
        m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*(.*)$", raw_item)
        if m and m.group(1).strip():
            parent = _clean_skill(m.group(1))
            children = [c for c in (_clean_skill(x) for x in split_top_level(m.group(2))) if c]
            if parent:
                tree.setdefault(cat, []).append(parent)
                if children and (len(children) > 1 or len(children[0].split()) <= 3):
                    tree.setdefault(parent, []).extend(children)
            tail = _clean_skill(m.group(3)) if m.group(3) else None
            if tail:
                tree.setdefault(cat, []).append(tail)
            return
        for piece in re.split(r"\s+-\s+", raw_item):
            c = _clean_skill(piece)
            if c:
                tree.setdefault(cat, []).append(c)

    n = len(logical)
    for i, (text, l) in enumerate(logical):
        m = re.match(r"^([^:(),;\t]{2,45}?)(?:\s*\([^)]*\))?\s*:\s*(.*)$", text)
        cells = text.split(TAB)
        if (not m and len(cells) == 2 and len(cells[0].split()) <= 4
                and not re.search(r"[,;]", cells[0]) and re.search(r"[,;]", cells[1])):
            current = strip_seps(cells[0])           # table row: "Category | a, b, c"
            tree.setdefault(current, [])
            rest = cells[1]
        elif m and not re.match(r"https?$", m.group(1)):
            current = strip_seps(m.group(1))
            tree.setdefault(current, [])
            rest = m.group(2)
        else:
            nxt = logical[i + 1][1] if i + 1 < n else None
            plain = not re.search(r"[,;|\t\u2022\u00b7]", text) and l.nwords <= 5 and not l.marker
            sub = plain and nxt is not None and (
                (styled and l.lead_bold and not nxt.lead_bold)
                or (not styled and re.search(r"[,;]", nxt.text) and not nxt.marker
                    and (l.blank_before or is_caps(text))))
            if sub:
                current = strip_seps(text)
                tree.setdefault(current, [])
                continue
            rest = text
        for cell in rest.split(TAB):
            for item in split_top_level(cell, ",;|\u2022\u00b7"):
                add(current, item)

    out: Dict[str, List[str]] = {}
    orphans = [c for c, items in tree.items() if not items and c != "General"]
    for cat, items in tree.items():
        if not items:
            continue
        seen, uniq = set(), []
        for it in items:
            if fold(it) not in seen:
                seen.add(fold(it))
                uniq.append(it)
        out[cat] = uniq
    if orphans:
        out["General"] = [o for o in orphans if _clean_skill(o)] + out.get("General", [])
    return out


def _parse_language_item(item: str) -> Optional[Dict[str, Any]]:
    item = _RATING_RX.sub("", item).strip(" .")
    m = _LANG_PHRASE_RX.match(item) if _LANG_PHRASE_RX else None
    if m:                                            # "American Sign Language (fluent)"
        level = (m.group(2) or "").strip(" ()") or None
        return {"language": m.group(1).strip(), "proficiency": level}
    # letters incl. all accented Latin ones ("Čeština", "Română", "Tiếng Việt")
    m = re.match(r"^([A-Za-zÀ-ɏḀ-ỿ]+(?:\s[A-Za-zÀ-ɏḀ-ỿ]+)?)\s*(?:[(:\-,]+\s*(.*?)\)?)?$", item)
    if not m:
        return None
    name, level = m.group(1).strip(), (m.group(2) or "").strip(" (") or None
    if level and level.count("(") > level.count(")"):
        level += ")"                                 # "professionnel (TOEIC 890"
    elif level and level.count(")") > level.count("("):
        level = level.rstrip(") ")
    if fold(name) not in LANGUAGE_NAMES:
        first = name.split()[0]
        if fold(first) in LANGUAGE_NAMES:            # "English fluent"
            level = level or name[len(first):].strip() or None
            name = first
        elif level is None or not LEVEL_RX.search(fold(level)):
            return None
    return {"language": name[:1].upper() + name[1:], "proficiency": level}


def _is_language_level(item: str) -> bool:
    """A proficiency on its own: the built-in level words plus languages.json levels."""
    f = fold(item).strip(" ().")
    return bool(LEVEL_RX.search(f) or _only_levels(f))


def _only_levels(s: str) -> bool:
    """'Read, Write & Speak' -> every part is a level word."""
    parts = [p.strip(" ().") for p in re.split(r"[,/&]|\band\b", fold(s)) if p.strip(" ().")]
    return bool(parts) and all(LEVEL_RX.fullmatch(p) or (_LANG_LEVEL_RX and _LANG_LEVEL_RX.fullmatch(p))
                               for p in parts)


def parse_languages(lines: List[Line]) -> List[Dict[str, Any]]:
    text = " , ".join(c for l in lines for c in l.cells)
    out, seen = [], set()
    pending: Optional[Dict[str, Any]] = None
    for item in split_top_level(text, ",;|\u2022\u00b7/"):
        lang = _parse_language_item(item)
        if lang:
            if fold(lang["language"]) not in seen:
                seen.add(fold(lang["language"]))
                out.append(lang)
                pending = lang
        elif pending is not None and _is_language_level(item):
            # level on the following item / line: "Hindi" then "Read, Write, Speak"
            level, cur = item.strip(" ()."), pending["proficiency"]
            if cur is None:
                pending["proficiency"] = level
            elif _only_levels(cur):                         # "Read" + "Write" + "Speak"
                pending["proficiency"] = cur + ", " + level
    return out


def build_skills(sections: List[Section], styled: bool, body_text: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    structured: Dict[str, List[str]] = {}
    for sec in sections:
        if sec.kind != "skills":
            continue
        tree = parse_skills(sec.lines, styled, sec.inline)
        general_name = sec.title if sec.title and len([s for s in sections if s.kind == "skills"]) > 1 else "General"
        for cat, items in tree.items():
            cat = general_name if cat == "General" else cat
            bucket = structured.setdefault(cat, [])
            bucket += [i for i in items if fold(i) not in {fold(b) for b in bucket}]
    # a "Languages" sub-category holding spoken languages belongs to languages
    spoken: List[Dict[str, Any]] = []
    for cat in list(structured):
        if classify_heading(cat) == "languages":
            parsed = [_parse_language_item(i) for i in structured[cat]]
            if sum(1 for p in parsed if p) >= 0.6 * len(parsed):
                spoken += [p for p in parsed if p]
                children = {fold(p["language"]) for p in parsed if p}
                del structured[cat]
                for sub in [c for c in structured if fold(c) in children]:
                    for p in spoken:
                        if fold(p["language"]) == fold(sub) and not p["proficiency"]:
                            p["proficiency"] = ", ".join(structured[sub])
                    del structured[sub]
    flat, seen = [], set()
    for items in structured.values():
        for it in items:
            if fold(it) not in seen:
                seen.add(fold(it))
                flat.append(it)
    mentioned = []
    for m in _SKILL_SCAN_RX.finditer(body_text):
        k = re.sub(r"\s+", " ", m.group(1).lower())
        if k not in {x.lower() for x in mentioned}:
            mentioned.append(m.group(1))
    if not flat:
        flat = list(mentioned)
    categorized: Dict[str, List[str]] = {}
    for it in flat:
        cat = SKILL_TAXONOMY.get(re.sub(r"\s+", " ", it.lower()))
        if cat:
            categorized.setdefault(cat, []).append(it)
    return {"flat": flat, "structured": structured, "categorized": categorized,
            "mentioned_in_text": [m for m in mentioned if fold(m) not in seen]}, spoken


# ===========================================================================
# 11. Identity: name, headline, summary
# ===========================================================================
def _units(lines: List[Line]) -> List[Dict[str, Any]]:
    """Cells of the given lines with their own typography."""
    out = []
    for li, l in enumerate(lines):
        segs = l.segs if l.segs and len(l.segs) == len(l.cells) else None
        for ci, c in enumerate(l.cells):
            s = segs[ci] if segs else None
            out.append({"text": c.strip(), "size": s["size"] if s else l.size,
                        "bold": s["bold"] if s else l.bold, "font": s["font"] if s else l.font,
                        "line": li, "cell": ci, "ncells": len(l.cells), "top": l.top,
                        "col": l.col, "page": l.page, "marker": l.marker})
    return out


def _name_shape(text: str) -> bool:
    toks = text.split()
    if not 1 <= len(toks) <= 5 or len(text) < 3 or len(text) > 45:
        return False
    if not all(re.fullmatch(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'.\-]*", t) for t in toks):
        return False
    folded = [re.sub(r"[^a-z]", "", fold(t)) for t in toks]
    if any(f in NAME_STOP or f in TITLE_WORDS or f in SENIORITY_WORDS for f in folded):
        return False
    if fold(text) in SKILL_TAXONOMY or fold(text) in LANGUAGE_NAMES or fold(text) in COUNTRIES:
        return False
    if classify_heading(text) or not all(t[:1].isupper() for t in toks if len(t) > 3):
        return False
    return True


def _email_matches(name: str, emails: List[str]) -> bool:
    toks = [re.sub(r"[^a-z]", "", fold(t)) for t in name.split()]
    toks = [t for t in toks if t]
    for e in emails:
        local = re.sub(r"[^a-z]", "", fold(e.split("@")[0]))
        if any(len(t) >= 3 and t in local for t in toks):
            return True
        if len(toks) >= 2 and toks[0][:1] + toks[-1] in local:
            return True
    return False


_NAME_LABEL_RX = re.compile(r"(?i)^\s*(?:full\s+|candidate'?s?\s+|applicant'?s?\s+)?name\s*[:\-–]+\s*(.+?)\s*$")


def extract_name(preamble: List[Line], all_lines: List[Line], emails: List[str],
                 styled: bool, need_email: bool = False) -> Tuple[Optional[str], set]:
    """-> (name, {(line index in pool, cell index)} used by the name).

    When the lines before the first heading hold no name (Docling can put the name
    under a heading: "SUMMARY / Shweta Honmurgi"), the first 12 lines of page 1 are
    tried, accepting only a name that matches the email address."""
    pool = preamble if preamble else [l for l in all_lines if l.page == 0][:40 if need_email else 12]
    units = [u for u in _units(pool) if u["page"] == 0 and u["marker"] not in ("glyph", "num")]
    if not units:
        return None, set()
    max_size = max((u["size"] for u in units), default=0) or 1
    cands = []
    for i, u in enumerate(units):
        if not _name_shape(u["text"]) or parse_location(u["text"], True):
            continue
        cands.append((u["text"], [u], i))
        nxt = units[i + 1] if i + 1 < len(units) else None       # name stacked on two lines
        if (nxt and nxt["col"] == u["col"] and nxt["line"] == u["line"] + 1
                and u["ncells"] == 1 and nxt["ncells"] == 1 and _name_shape(nxt["text"])
                and len(u["text"].split()) <= 2 and len(nxt["text"].split()) <= 2
                and (not styled or (u["size"] == nxt["size"] and u["font"] == nxt["font"]))
                and (styled or i <= 2)):
            cands.append((u["text"] + " " + nxt["text"], [u, nxt], i))
    best, best_score = None, 2.4
    for text, us, i in cands:
        if need_email and not _email_matches(text, emails):
            continue
        n = len(text.split())
        score = 2.0 if 2 <= n <= 4 else (0.5 if n == 5 else 0.0)
        if styled:
            score += 4.0 * us[0]["size"] / max_size + (0.3 if us[0]["bold"] else 0)
            score -= 1.5 * min(us[0]["top"] / 800.0, 1.0)
        else:
            score += 2.0 - 0.4 * i
        if _email_matches(text, emails):
            score += 3.0
        if len(us) == 2:
            score += 0.4
        if first_alpha_lower(text):
            score -= 2.0
        if score > best_score:
            best, best_score = (text, us), score
    if not best:
        if need_email:
            return None, set()
        for l in all_lines:                           # "Name : Shweta Honmurgi" (personal details)
            m = _NAME_LABEL_RX.match(l.flat)
            if m and _name_shape(m.group(1).strip(" .,")):
                v = m.group(1).strip(" .,")
                return (v.title() if is_caps(v) else v), set()
        if emails:
            return extract_name([], all_lines, emails, styled, need_email=True)[0], set()
        return None, set()
    text, us = best
    name = " ".join(w if not w.isupper() or len(w) <= 1 else w.title() for w in text.split()) \
        if is_caps(text) else text
    return name, {(u["line"], u["cell"]) for u in us}


def extract_headline(preamble: List[Line], used: set, body_size: float, styled: bool) -> Optional[str]:
    units = _units(preamble)
    name_lines = {li for li, _ in used}
    cands = []
    for i, u in enumerate(units):
        t = u["text"]
        if (u["line"], u["cell"]) in used or not t or len(t.split()) > 8 or re.search(r"\d|@", t):
            continue
        if find_urls(t) or parse_location(t) or classify_heading(t) or u["marker"] in ("glyph", "num"):
            continue
        if fold(t) in ("linkedin", "github", "portfolio", "website", "email", "phone"):
            continue
        cands.append((t, u, i))
        nxt = units[i + 1] if i + 1 < len(units) else None       # title wrapped on two lines
        if (nxt and styled and nxt["col"] == u["col"] and nxt["line"] == u["line"] + 1
                and u["size"] == nxt["size"] and u["font"] == nxt["font"]
                and u["ncells"] == 1 and nxt["ncells"] == 1 and (nxt["line"], nxt["cell"]) not in used
                and len((t + " " + nxt["text"]).split()) <= 6 and not re.search(r"\d|@", nxt["text"])
                and _title_score(t) == 0 and _title_score(nxt["text"]) > 0):
            cands.append((t + " " + nxt["text"], u, i))
    best, best_score = None, 2.9
    for t, u, i in cands:
        score = float(min(_title_score(t), 6))
        near = any(abs(u["line"] - nl) <= 2 for nl in name_lines) or not name_lines
        big = styled and body_size and u["size"] >= 1.15 * body_size
        if big:
            score += 1.5
        if near:
            score += 1.0
        if score < 3 and big and near and "," not in t and len(t.split()) <= 6:
            score = 3.0                       # a prominent line right under the name
        if len(t.split()) > 6:
            score -= 1.0
        if score > best_score:
            best, best_score = t, score
    return smart_case(best) if best else None


def implicit_summary(preamble: List[Line], used: set) -> Optional[str]:
    """A profile paragraph sitting under the name without any 'Summary' header."""
    name_lines = {li for li, _ in used}
    parts: List[str] = []
    for i, l in enumerate(preamble):
        t = l.flat
        if i in name_lines or EMAIL_RX.search(t) or find_urls(t) or _find_phones(t):
            if parts:
                break
            continue
        if l.nwords >= 8 or (parts and l.nwords >= 3 and not l.blank_before):
            parts.append(t)
        elif parts:
            break
    text = ""
    for p in parts:
        text = join_wrapped(text, p)
    return text if len(text.split()) >= 12 else None


# ===========================================================================
# 12. Parser
# ===========================================================================
_ENTRY_KINDS = {"experience", "volunteer", "activities"}


def line_records(lines: List[Line], body_size: float, styled: bool,
                 kinds: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """The document's lines with their layout, as plain data (no torch): what the line
    model (line_model.py) reads. ``text`` is built exactly like ``result["_text"]``."""
    return {"body_size": body_size, "styled": bool(styled), "lines": [
        {"text": " | ".join(re.sub(r"\s+", " ", c).strip() for c in l.cells),
         "page": l.page, "col": l.col, "x0": round(l.x0, 1), "x1": round(l.x1, 1),
         "top": round(l.top, 1), "bottom": round(l.bottom, 1), "table": bool(l.table),
         "size": round(l.size, 1), "bold": l.bold, "italic": l.italic, "heading": l.heading,
         "marker": l.marker, "blank": l.blank_before, "pitch": round(l.pitch, 1),
         "ncells": len(l.cells), "section": (kinds or {}).get(id(l))}
        for l in lines]}


def _unhead_names(lines: List[Line]) -> None:
    """A heading that is the person's name (name-shaped, matches the email, no section word)
    is a normal line: Docling sometimes marks the name as a section header."""
    emails = list(dict.fromkeys(e for l in lines[:60] for e in EMAIL_RX.findall(l.text)))
    if not emails:
        return
    for l in lines[:60]:
        if l.heading and _name_shape(l.flat) and not classify_heading(l.flat) \
                and _email_matches(l.flat, emails):
            l.heading = l.bold = l.lead_bold = False


def _crosscheck_on() -> bool:
    """CV_CROSSCHECK=off: Docling mode uses Docling alone (no native comparison)."""
    return os.environ.get("CV_CROSSCHECK", "on").strip().lower() not in ("0", "off", "false", "no")


_FILL_LISTS = ("experience", "education", "projects", "certifications", "languages", "awards",
               "publications", "volunteer", "activities", "interests", "references")


def _cross_fill(best: Dict[str, Any], other: Dict[str, Any]) -> List[str]:
    """Fill what ``best`` left empty with ``other``'s value (never overwrite). -> filled fields."""
    filled: List[str] = []
    bi, oi = best["basic_info"], other["basic_info"]
    for k in ("name", "job_title"):
        if not bi.get(k) and oi.get(k):
            bi[k] = oi[k]
            if k == "job_title":
                bi["job_title_source"] = oi.get("job_title_source")
            filled.append(f"basic_info.{k}")
    bc, oc = bi["contacts"], oi["contacts"]
    for k, v in oc.items():
        if v and not bc.get(k):
            bc[k] = v
            filled.append(f"contacts.{k}")
    bl, ol = bi.get("location") or {}, oi.get("location") or {}
    if not bl.get("raw") and ol.get("raw"):
        bi["location"] = ol
        filled.append("basic_info.location")
    if not best.get("summary") and other.get("summary"):
        best["summary"] = other["summary"]
        filled.append("summary")
    if not best["skills"].get("flat") and other["skills"].get("flat"):
        best["skills"] = other["skills"]
        filled.append("skills")
    for k in _FILL_LISTS:
        if not best.get(k) and other.get(k):
            best[k] = other[k]
            filled.append(k)
    if "experience" in filled:
        best["total_experience_years"] = other.get("total_experience_years")
    return filled


def _trace_line(l: Line) -> str:
    """One extracted line for the UI trace: 'p1 c0 [H|T|•] text'."""
    tag = "H" if l.heading else "T" if l.table else "•" if l.marker else " "
    return f"p{l.page + 1} c{l.col} {tag} " + l.text.replace(TAB, "  |  ")


def _table_entries(lines: List[Line], sec_kind: Optional[str],
                   entries: Dict[str, List[Dict[str, Any]]],
                   out: Dict[str, List[Dict[str, Any]]]) -> List[Line]:
    """Turn the table records among ``lines`` into entries (resume_tables builders) and
    return the other lines. A record goes where its own table says (the header names),
    except that experience records in an internship / volunteer section stay there."""
    import resume_tables as rt
    rest: List[Line] = []
    for l in lines:
        rec = l.table
        build = rt.ENTRY_BUILDERS.get(rec["section"]) if rec else None
        if build is None:
            rest.append(l)
            continue
        entry = build(rec)
        if rec["section"] == "experience":
            if not entry.get("company"):
                # the company is written outside the table (a line above it): give the
                # rows back as "Label: value" text so they stay with that entry
                pairs = [f"{rec.get('labels', {}).get(k) or k.replace('_', ' ').title()}: {v}"
                         for k, v in rec["fields"].items()] + list(rec["extra"])
                rest += [l.with_text(" ".join(p.split()), table=None) for p in pairs if p.strip()]
                continue
            entries[sec_kind if sec_kind in entries else "experience"].append(entry)
        elif any(v for k, v in entry.items() if k not in ("_raw", "details", "bullets")):
            out[rec["section"]].append(entry)
    return rest


class ResumeParser:
    """Rule-based resume parser. No network calls, no model downloads.

    ``refiner`` is optional: any object with ``refine(result) -> None`` (see
    llm_refiner.py) gets to correct individual fields after the rules have run.
    """

    def __init__(self, refiner: Any = None, extractor: Optional[str] = None) -> None:
        self.refiner = refiner
        self.extractor = extractor           # auto | native | docling; None = CV_EXTRACTOR
        self.trace = False                   # True: every step's output in metadata.trace (UI)
        self._trace_runs: List[Dict[str, Any]] = []
        self._trace_plumber: Optional[List[str]] = None

    def _parse_layout(self, filepath: str, source: str, info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Layout extraction; compared with the native one when it finds no entries.
        None when the layout pipeline cannot run (missing package, broken PDF)."""
        import docling_extractor as dx
        import layout_parser as lp
        detector = os.environ.get("CV_LAYOUT_MODEL", "yolo").strip().lower()
        try:
            ldoc = lp.extract(filepath, detector, dx.pdf_links(filepath))
            ldoc.meta["source"] = source
            primary = self.parse_document(ldoc, refine=False)
        except Exception as exc:  # noqa: BLE001 - the native extraction stays usable
            logger.warning("Layout extraction (%s) failed for %s: %s", detector, source, exc)
            info["layout_error"] = str(exc)
            info["fallback_reason"] = "layout_failed"
            return None
        info["used"] = f"layout-{detector}"
        if primary["experience"] or primary["education"]:
            return primary
        info["fallback_reason"] = "weak_layout"
        try:
            ndoc = extract_document(filepath)
            ndoc.meta["source"] = source
            native = self.parse_document(ndoc, refine=False)
        except Exception as exc:  # noqa: BLE001
            info["native_error"] = str(exc)
            return primary
        ns, ls = self._quality(native), self._quality(primary)
        info["scores"] = {"native": ns, "layout": ls}
        if ns > ls:
            info["used"] = "native"
            return native
        return primary

    def parse(self, filepath: str, extractor: Optional[str] = None) -> Dict[str, Any]:
        """Parse a file. ``extractor`` overrides the instance / CV_EXTRACTOR setting.

        docling (default when Docling is installed): Docling extracts the file, the
        rules parse its text, then the refiners (NER) run. The native extraction is
        only used when Docling fails or finds no experience and no education.
        native: pdfplumber / python-docx / Tesseract only.
        auto: the native extraction is used, and Docling (if installed) is tried as
        well when the file is a scan, has ruled tables, yields little text, or gives
        a result with no experience and no education; the better result is kept.
        """
        import docling_extractor as dx
        mode = (extractor or self.extractor or dx.mode()).strip().lower()
        if mode not in ("auto", "native", "docling", "layout"):
            raise ValueError(f"Unknown extractor {mode!r}: use auto, native, docling or layout.")
        source = os.path.basename(filepath)
        ext = Path(filepath).suffix.lower()
        self._trace_runs, self._trace_plumber = [], None
        if self.trace and ext == ".pdf":         # pdfplumber's own reading, for comparison
            try:
                self._trace_plumber = [_trace_line(l) for l in extract_document(filepath).lines]
            except Exception as exc:  # noqa: BLE001
                self._trace_plumber = [f"(pdfplumber failed: {exc})"]
        info: Dict[str, Any] = {"mode": mode, "used": "native", "fallback_reason": None,
                                "docling_available": dx.available(), "scores": {}}

        if mode == "layout" and ext == ".pdf":
            # layout pipeline (layout_parser.py): PDF words + masked OCR -> layout regions
            # (CV_LAYOUT_MODEL = yolo | docling | none) -> reading order -> rules -> NER
            result = self._parse_layout(filepath, source, info)
            if result is not None:
                return self._finish(result, info)
            mode = "native"                     # layout failed: plain native extraction

        def via_docling(links: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
            try:
                ddoc = dx.extract(filepath, links)
                ddoc.meta["source"] = source
                return self.parse_document(ddoc, refine=False)
            except Exception as exc:  # noqa: BLE001 - the native result stays usable
                logger.warning("Docling extraction failed for %s: %s", source, exc)
                info["docling_error"] = str(exc)
                return None

        if mode == "docling" and ext in dx.DOCLING_EXTS:
            # Docling is the primary extraction layer: Docling -> rules -> NER.
            primary = via_docling(dx.pdf_links(filepath) if ext == ".pdf" else None)
            if primary is not None:
                info["used"] = "docling"
                if (primary["experience"] or primary["education"]) and _crosscheck_on():
                    # Docling's reading order can be wrong (name under a heading, jobs inside
                    # the summary): parse the native reading too, keep the clearly better one
                    # and fill the fields it left empty from the other.
                    try:
                        ndoc = extract_document(filepath)
                        ndoc.meta["source"] = source
                        native = self.parse_document(ndoc, refine=False)
                    except Exception as exc:  # noqa: BLE001 - the Docling result stays usable
                        info["native_error"] = str(exc)
                        return self._finish(primary, info)
                    ns, ds = self._quality(native), self._quality(primary)
                    info["scores"] = {"native": ns, "docling": ds}
                    best, other = (native, primary) if ns > ds + 3 else (primary, native)
                    info["used"] = "native" if best is native else "docling"
                    info["filled_from_other"] = _cross_fill(best, other)
                    return self._finish(best, info)
                if primary["experience"] or primary["education"]:
                    return self._finish(primary, info)
                # Docling gave no entries at all: compare with the native extraction
                info["fallback_reason"] = "weak_docling"
                try:
                    ndoc = extract_document(filepath)
                    ndoc.meta["source"] = source
                    native = self.parse_document(ndoc, refine=False)
                except Exception as exc:  # noqa: BLE001 - the Docling result stays usable
                    info["native_error"] = str(exc)
                    return self._finish(primary, info)
                ns, ds = self._quality(native), self._quality(primary)
                info["scores"] = {"native": ns, "docling": ds}
                if ns > ds:
                    info["used"] = "native"
                    return self._finish(native, info)
                return self._finish(primary, info)
            info["fallback_reason"] = "docling_failed"

        try:
            doc = extract_document(filepath)
        except ValueError as exc:                    # a scan without Tesseract, or no text
            if mode != "auto" or ext not in dx.FALLBACK_EXTS or not info["docling_available"]:
                raise
            info["fallback_reason"] = "no_text_layer"
            result = via_docling()
            if result is None:
                raise exc
            info["used"] = "docling"
            return self._finish(result, info)
        doc.meta["source"] = source

        reason = dx.fallback_reason(filepath, doc) \
            if mode == "auto" and info["docling_available"] else None
        try:
            native = self.parse_document(doc, refine=False)
        except ValueError:                           # no usable text in the native lines
            if mode != "auto" or not info["docling_available"] or ext not in dx.FALLBACK_EXTS:
                raise
            native, reason = None, "little_text"
        if native is not None and reason is None and mode == "auto" and info["docling_available"] \
                and ext in dx.FALLBACK_EXTS and not native["experience"] and not native["education"]:
            reason = "weak_result"
        info["fallback_reason"] = reason
        if reason is None:
            if native is None:
                raise ValueError("No usable text found in the document")
            return self._finish(native, info)

        alt = via_docling(doc.links)
        if alt is None:
            if native is None:
                raise ValueError("No usable text found in the document")
            return self._finish(native, info)
        if native is None:
            info["used"] = "docling"
            return self._finish(alt, info)
        ns, ds = self._quality(native), self._quality(alt)
        info["scores"] = {"native": ns, "docling": ds}
        # tables / scans are what Docling is for: it wins ties there
        prefer_docling = ds > ns or (ds == ns and reason in ("tables", "scanned", "little_text"))
        if prefer_docling:
            info["used"] = "docling"
            return self._finish(alt, info)
        return self._finish(native, info)

    @staticmethod
    def _quality(r: Dict[str, Any]) -> float:
        """How much structure a result has, to choose between two extractions."""
        info = r["basic_info"]
        score = 3.0 * min(len(r["experience"]), 10) + 3.0 * min(len(r["education"]), 5)
        score += sum(1.0 for e in r["experience"] if e.get("start_date"))
        score += sum(1.0 for e in r["experience"] if e.get("title") and e.get("company"))
        score += sum(1.0 for e in r["education"] if e.get("institution"))
        score += 2.0 * len(r["metadata"]["sections_detected"])
        score += 4.0 if info.get("name") else 0.0
        score += 2.0 if info["contacts"].get("email") else 0.0
        score += 1.0 if info["contacts"].get("phone") else 0.0
        score += min(len(r["skills"].get("flat", [])), 20) / 4.0
        score -= 2.0 * len(r["metadata"]["warnings"])
        return round(score, 2)

    def _finish(self, result: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
        result["metadata"]["extraction"] = info
        return self._refine(result)

    def parse_text(self, raw_text: str) -> Dict[str, Any]:
        """Parse resume text that was extracted elsewhere."""
        return self.parse_document(Document(lines_from_text(raw_text), [], False,
                                            {"backend": "text", "pages": None,
                                             "columns_per_page": []}))

    # ------------------------------------------------------------------
    def parse_document(self, doc: Document, refine: bool = True) -> Dict[str, Any]:
        """Parse an extracted Document. With refine=False the LLM step and the clean-up
        of internal fields are left to a later ``_refine`` call."""
        doc.lines = normalise_lines([l for l in doc.lines if re.search(r"\w", l.text)])
        if sum(len(l.text) for l in doc.lines) < 40:
            raise ValueError("No usable text found in the document")
        sizes: Counter = Counter()
        for l in doc.lines:
            if l.size:
                sizes[round(l.size, 1)] += len(l.text)
        body_size = sizes.most_common(1)[0][0] if sizes else 0.0
        doc.meta["body_size"] = body_size

        _unhead_names(doc.lines)
        preamble, sections = split_sections(doc)
        table_pre = [l for l in preamble if l.table]        # records before any heading
        preamble = [l for l in preamble if not l.table]
        sections = route_labelled_lines(sections)
        infer_other_roles(sections)
        recheck_sections(sections, doc.meta.setdefault("section_detection", []))
        final_kind = {_norm_heading(s.title): s.kind for s in sections}
        if self.trace:
            self._trace_runs.append({
                "backend": doc.meta.get("backend"),
                "lines": [_trace_line(l) for l in doc.lines],
                "preamble": [l.flat for l in preamble],
                "sections": [{"kind": sc.kind, "title": sc.title, "n_lines": len(sc.lines),
                              "lines": [l.flat for l in sc.lines]} for sc in sections]})
        for rec in doc.meta.get("section_detection", []):
            if rec.get("decision") in ("assigned", "kept_as_other"):
                rec["final_section"] = final_kind.get(rec["normalized"], rec["section"])
        warnings: List[str] = []
        if not sections:
            warnings.append("no section headers recognised; structure inferred from dates")
            preamble, sections = self._headerless_sections(preamble)

        def lines_of(kind: str) -> List[Line]:
            return [l for s in sections if s.kind == kind for l in s.lines]

        all_text = "\n".join(l.text for l in doc.lines)
        zone = preamble + lines_of("contact")
        contacts = extract_contacts(zone, all_text, doc.links)
        name, used = extract_name(preamble, doc.lines, contacts["email"], doc.styled)
        headline = extract_headline(preamble, used, body_size, doc.styled)
        location = extract_location(zone)

        skills, spoken = build_skills(
            sections, doc.styled,
            "\n".join(l.flat for s in sections if s.kind in ("experience", "projects", "summary")
                      for l in s.lines))

        entries: Dict[str, List[Dict[str, Any]]] = {k: [] for k in _ENTRY_KINDS}
        education: List[Dict[str, Any]] = []
        projects: List[Dict[str, Any]] = []
        certifications: List[Dict[str, Any]] = []
        simple: Dict[str, List[str]] = {k: [] for k in ("awards", "interests", "publications",
                                                         "references")}
        languages: List[Dict[str, Any]] = list(spoken)
        summary_parts: List[str] = []
        other: Dict[str, List[str]] = {}
        # entries only say which section they came from when the resume has several
        # ("Relevant experience" / "Leadership experience")
        multi = len({_norm_heading(s.title) for s in sections if s.kind == "experience"}) > 1
        tbl_out = {"education": education, "projects": projects, "certifications": certifications}
        _table_entries(table_pre, None, entries, tbl_out)
        for sec in sections:
            if any(l.table for l in sec.lines):         # table records -> entries directly
                rest = _table_entries(sec.lines, sec.kind, entries, tbl_out)
                sec = dataclasses.replace(sec, lines=rest)
            if not sec.lines:
                continue
            if sec.kind in _ENTRY_KINDS:
                dated = any(l.dates for l in sec.lines)
                if sec.kind == "experience" or dated:
                    title = smart_case(sec.title) if multi and sec.kind == "experience" else ""
                    entries[sec.kind] += parse_experience(sec.lines, doc.styled, title or "")
                else:
                    entries[sec.kind] += [{"title": None, "company": None, "bullets": [i]}
                                          for i in list_items(sec.lines)]
            elif sec.kind == "education":
                education += parse_education(sec.lines, doc.styled)
            elif sec.kind == "projects":
                projects += parse_projects(sec.lines, doc.styled)
            elif sec.kind == "certifications":
                certifications += parse_certifications(sec, doc.styled)
            elif sec.kind == "languages":
                langs = parse_languages(sec.lines)
                if not langs:                       # "Languages: Python, Java" = programming
                    items = list_items(sec.lines, split_commas=True)
                    skills["structured"].setdefault(sec.title or "Languages", []).extend(items)
                    skills["flat"] += [i for i in items if i not in skills["flat"]]
                languages += [l for l in langs
                              if fold(l["language"]) not in {fold(x["language"]) for x in languages}]
            elif sec.kind == "summary":
                text = ""
                for l in sec.lines:
                    text = join_wrapped(text, l.flat)
                summary_parts.append(text)
            elif sec.kind in simple:
                simple[sec.kind] += list_items(sec.lines, split_commas=sec.inline or sec.kind == "interests")
            elif sec.kind in ("contact", "skills"):
                continue
            else:
                other.setdefault(sec.title or "Other", []).extend(l.flat for l in sec.lines)

        summary = " ".join(p for p in summary_parts if p) or implicit_summary(preamble, used)
        experience = entries["experience"]
        if not experience:
            for zone_lines in [preamble] + [s.lines for s in sections
                                            if s.kind in ("summary", "other", "contact", "certifications")]:
                experience += company_rules.sentence_jobs(zone_lines, strict=False) or []
        title_source = "header"
        if not headline and experience and experience[0].get("title"):
            headline, title_source = experience[0]["title"], "latest_experience"
        elif not headline:
            title_source = None

        if not name:
            warnings.append("name not found")
        if not experience:
            warnings.append("no work experience found")
        if not education:
            warnings.append("no education found")

        source = doc.meta.get("source")
        result = {
            # who the resume belongs to: the file name without its extension by default
            "user_id": doc.meta.get("user_id") or (Path(source).stem if source else None),
            "basic_info": {"name": name, "job_title": headline, "job_title_source": title_source,
                           "contacts": contacts, "location": location},
            "summary": summary or None,
            "skills": skills,
            "experience": experience,
            "education": education,
            "projects": projects,
            "certifications": certifications,
            "languages": languages,
            "awards": simple["awards"],
            "publications": simple["publications"],
            "volunteer": entries["volunteer"],
            "activities": entries["activities"],
            "interests": simple["interests"],
            "references": simple["references"],
            "other_sections": other,
            "total_experience_years": self._total_years(experience),
            "metadata": {
                "parser_version": PARSER_VERSION,
                "source": doc.meta.get("source"),
                "backend": doc.meta.get("backend"),
                "pages": doc.meta.get("pages"),
                "columns_per_page": doc.meta.get("columns_per_page"),
                "sections_detected": [{"title": s.title, "type": s.kind} for s in sections],
                # how every heading was recognised (regex / dictionary / MiniLM / context)
                "section_detection": doc.meta.get("section_detection", []),
                "tables": doc.meta.get("tables", []),
                "total_lines": len(doc.lines),
                "total_words": sum(l.nwords for l in doc.lines),
                "warnings": warnings,
                "llm": None,
                "ner": None,
            },
            # for a refiner (cells kept apart); removed in _refine
            "_text": "\n".join(" | ".join(re.sub(r"\s+", " ", c).strip() for c in l.cells)
                               for l in doc.lines),
            # the same lines with their layout, for the line model (line_model.py)
            "_lines": line_records(doc.lines, body_size, doc.styled,
                                   {**{id(l): "header" for l in preamble},
                                    **{id(l): s.kind for s in sections for l in s.lines}}),
        }
        return self._refine(result) if refine else result

    def _refine(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Run the optional refiner(s) (NER, LLM), then drop the internal ``_raw`` / ``_text``."""
        refiners = self.refiner if isinstance(self.refiner, (list, tuple)) else [self.refiner]
        if self.trace:                           # the rule-based result, before NER
            import copy
            result["metadata"]["trace"] = {
                "pdfplumber_lines": self._trace_plumber, "runs": self._trace_runs,
                "rules": copy.deepcopy({k: v for k, v in result.items()
                                        if not k.startswith("_") and k not in ("metadata", "insights")})}
        for refiner in refiners:
            if refiner is None:
                continue
            try:
                refiner.refine(result)
            except Exception as exc:  # noqa: BLE001 - the rule-based result stays valid
                kind = getattr(refiner, "kind", "llm")          # "llm" | "ner"
                logger.warning("%s refinement failed: %s", kind.upper(), exc)
                result["metadata"]["warnings"].append(f"{kind} refinement failed: {exc}")
        try:                                     # which title / company / dates belong together
            import relations
            if relations.enabled():
                result["metadata"]["relations"] = relations.refine(result)
        except Exception as exc:  # noqa: BLE001 - the rule-based result stays valid
            logger.warning("relations failed: %s", exc)
            result["metadata"]["warnings"].append(f"relations failed: {exc}")
        try:                                     # the whole resume checked against itself
            import document_check
            if document_check.enabled():
                result["metadata"]["document"] = document_check.check(result)
        except Exception as exc:  # noqa: BLE001 - the result stays valid
            logger.warning("document check failed: %s", exc)
            result["metadata"]["warnings"].append(f"document check failed: {exc}")
        try:                                     # every section holds only its own kind of content
            import section_guard
            if section_guard.enabled():
                result["metadata"]["section_guard"] = section_guard.check(result)
        except Exception as exc:  # noqa: BLE001 - the result stays valid
            logger.warning("section guard failed: %s", exc)
            result["metadata"]["warnings"].append(f"section guard failed: {exc}")
        try:                                     # where each final value was found
            import evidence
            if evidence.enabled():
                result["metadata"]["evidence"] = evidence.build(result)
        except Exception as exc:  # noqa: BLE001 - evidence is debug data only
            logger.warning("evidence failed: %s", exc)
            result["metadata"]["warnings"].append(f"evidence failed: {exc}")
        judge = result.pop("_jobbert", None)     # JobBERT (title_validator.Judge)
        if judge is not None:
            result["metadata"]["jobbert"] = judge.report()
            if judge.error:
                result["metadata"]["warnings"].append(f"JobBERT failed: {judge.error}")
        result.pop("_text", None)
        result.pop("_lines", None)
        result.pop("_ner_ents", None)
        result.pop("_line_preds", None)
        for key in ("experience", "education", "volunteer", "activities"):
            for entry in result[key]:
                entry.pop("_raw", None)
                entry.pop("_gliner", None)
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _headerless_sections(lines: List[Line]) -> Tuple[List[Line], List[Section]]:
        """A resume without any header: the body starts at the first dated or degree line;
        education-looking lines are split from the rest."""
        def contact(l: Line) -> bool:
            return bool(EMAIL_RX.search(l.flat) or _find_phones(l.flat) or find_urls(l.flat))

        def edu_like(l: Line) -> bool:
            return bool(find_degree(l.flat) or has_institution(l.flat))

        first = next((i for i, l in enumerate(lines) if i and not contact(l) and (
            edu_like(l) or (l.dates and not _bodyish(l)))), None)
        if first is None:
            return lines, []
        start = first
        if lines[first].nwords <= 5:                 # a bare date line: its title sits above
            while (start - 1 > 0 and first - start < 2 and not contact(lines[start - 1])
                   and not _bodyish(lines[start - 1])):
                start -= 1
        edu, exp = [], []
        in_edu = False
        for l in lines[start:]:
            if edu_like(l):
                in_edu = True
            elif in_edu and l.dates and not _bodyish(l) and _title_score(l.flat) > 0:
                in_edu = False
            (edu if in_edu else exp).append(l)
        out = []
        if exp:
            out.append(Section("experience", "", exp))
        if edu:
            out.append(Section("education", "", edu))
        return lines[:start], out

    @staticmethod
    def _total_years(experience: List[Dict[str, Any]]) -> Optional[float]:
        today = _dt.date.today()
        now = today.year * 12 + today.month
        spans = []
        for e in experience:
            if not e.get("start_date"):
                continue
            sy, sm = int(e["start_date"][:4]), int(e["start_date"][5:7] or 1) if len(e["start_date"]) > 4 else 1
            if e.get("is_current") or not e.get("end_date"):
                end = max(now, sy * 12 + sm)
            else:
                ed = e["end_date"]
                end = int(ed[:4]) * 12 + (int(ed[5:7]) if len(ed) > 4 else 12)
            spans.append((sy * 12 + sm, end))
        if not spans:
            return None
        spans.sort()
        total, (cs, ce) = 0, spans[0]
        for s, e in spans[1:]:
            if s <= ce + 1:
                ce = max(ce, e)
            else:
                total += ce - cs + 1
                cs, ce = s, e
        total += ce - cs + 1
        return round(total / 12, 1)


def parse_resume(filepath: str, refiner: Any = None, extractor: Optional[str] = None) -> Dict[str, Any]:
    """Parse a resume file (PDF, DOCX, TXT, MD, RTF, ODT, HTML) into a dict.

    extractor: auto (default, from CV_EXTRACTOR), native or docling.
    """
    return ResumeParser(refiner, extractor).parse(filepath)


# ===========================================================================
# 13. CLI
# ===========================================================================
_SUPPORTED = {".pdf", ".docx", ".doc", ".txt", ".md", ".rtf", ".odt", ".html", ".htm",
              ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _debug_dump(path: str) -> None:
    doc = extract_document(path)
    print(f"# backend={doc.meta.get('backend')} styled={doc.styled} "
          f"columns={doc.meta.get('columns_per_page')}")
    for l in doc.lines:
        flags = ("B" if l.bold else "-") + ("I" if l.italic else "-") + (l.marker[:1] or "-") + \
                ("L" if l.label else "-")
        print(f"p{l.page} c{l.col} x{l.x0:5.0f} s{l.size:4.1f} {flags} | {l.text.replace(TAB, '  ||  ')}")
    doc.lines = [l for l in doc.lines if re.search(r"\w", l.text)]
    preamble, sections = split_sections(doc)
    print("\n# PREAMBLE")
    for l in preamble:
        print("   ", l.flat)
    for s in route_labelled_lines(sections):
        print(f"\n# SECTION [{s.kind}] {s.title!r} ({len(s.lines)} lines, col {s.col})")
        for l in s.lines:
            print("   ", l.flat)
    print()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Layout-aware, rule-based resume/CV parser (no LLM)")
    ap.add_argument("path", help="resume file, or a folder of resumes")
    ap.add_argument("-o", "--output", help="output JSON file (or folder when parsing a folder)")
    ap.add_argument("--stdout", action="store_true", help="print the JSON instead of writing a file")
    ap.add_argument("-d", "--debug", action="store_true",
                    help="print the extracted lines and the detected sections first")
    ap.add_argument("--llm", action="store_true",
                    help="refine education / unclear job headers with a small LLM "
                         "(see llm_refiner.py; local model unless CV_LLM_BACKEND says otherwise)")
    ap.add_argument("--ner", action="store_true",
                    help="fill fields the rules missed with the oksomu/resume-ner model "
                         "(ONNX, no LLM; see ner_refiner.py and requirements-ner.txt)")
    ap.add_argument("--extractor", choices=("auto", "native", "docling", "layout"), default=None,
                    help="text extraction: native readers, Docling, or auto (native, with Docling "
                         "as a fallback for scans, ruled tables and weak results; the default)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    src = Path(args.path)
    if not src.exists():
        logger.error("Not found: %s", src)
        return 1
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in _SUPPORTED) if src.is_dir() else [src]
    if not files:
        logger.error("No resume files in %s", src)
        return 1
    out_dir = Path(args.output) if args.output and src.is_dir() else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    refiners: List[Any] = []
    if args.ner:
        import ner_refiner
        os.environ["CV_NER"] = "on"
        refiners.append(ner_refiner.ner_from_env())
    if args.llm:
        import llm_refiner
        os.environ.setdefault("CV_LLM_BACKEND", "local")
        refiners.append(llm_refiner.refiner_from_env())
    parser, failed = ResumeParser(refiners or None, args.extractor), 0
    for f in files:
        try:
            if args.debug:
                _debug_dump(str(f))
            result = parser.parse(str(f))
        except Exception as exc:  # noqa: BLE001
            failed += 1
            logger.error("%s: %s", f.name, exc, exc_info=args.verbose)
            continue
        text = json.dumps(result, indent=2, ensure_ascii=False)
        if args.stdout:
            print(text)
            continue
        if out_dir:
            target = out_dir / (f.stem + ".parsed.json")
        elif args.output and not src.is_dir():
            target = Path(args.output)
        else:
            target = f.with_name(f.stem + ".parsed.json")
        target.write_text(text, encoding="utf-8")
        b = result["basic_info"]
        logger.info("%s -> %s | %s | %s | exp=%d edu=%d skills=%d", f.name, target.name, b["name"],
                    b["job_title"], len(result["experience"]), len(result["education"]),
                    len(result["skills"]["flat"]))
    return 1 if failed == len(files) else 0


if __name__ == "__main__":
    sys.exit(main())
