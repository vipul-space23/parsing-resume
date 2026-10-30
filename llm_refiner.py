"""
Optional small-LLM refinement on top of cvparsing.py
====================================================

The rule-based parser does the heavy lifting (layout, sections, dates, bullets).
A small language model is only asked the questions rules are bad at:

* education entries  -> which words are the school, the degree, the field
* experience headers -> title vs company, but only when the rules were unsure

Every answer is checked against the source text: a value the model did not
copy from the entry is discarded, so the model cannot invent content.

Backends
--------
local  a small instruct model run with ``transformers`` on this machine
       (default: Qwen/Qwen2.5-1.5B-Instruct, ~3 GB, GPU if available).
       Resumes never leave the machine.
api    any OpenAI-compatible ``/chat/completions`` endpoint (Ollama, llama.cpp,
       LM Studio, vLLM, or a hosted provider). Resume text is sent to that server.

Configuration (environment variables, all optional)
---------------------------------------------------
CV_LLM_BACKEND   off | local | api          (default: off)
CV_LLM_MODEL     model id / name            (default: Qwen/Qwen2.5-1.5B-Instruct)
CV_LLM_BASE_URL  e.g. http://localhost:11434/v1   (api backend)
CV_LLM_API_KEY   bearer token                     (api backend, if required)
CV_LLM_DEVICE    cuda | cpu                 (local backend, default: auto)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cvparsing.llm")

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

_EDU_SYSTEM = (
    "You extract fields from ONE education entry of a resume. "
    "Copy the words exactly as they appear in the entry; never add or rephrase anything. "
    "Ignore placeholders such as 'City', 'State', dates, GPA and honours. "
    "If the field of study is printed twice, give it once. "
    'Answer with one JSON object: {"institution": ..., "degree": ..., "field_of_study": ...}. '
    "Use null for anything that is not in the entry."
)
_EDU_SHOTS = [
    ("Bachelor of Arts : Journalism California State University - City",
     {"institution": "California State University", "degree": "Bachelor of Arts",
      "field_of_study": "Journalism"}),
    ("2014\nSpokane Community College City , State Associate of Arts Degree : Health Information "
     "Technology Health Information Technology\nRHIT Pending",
     {"institution": "Spokane Community College", "degree": "Associate of Arts",
      "field_of_study": "Health Information Technology"}),
    ("Master of Science : Electronics Engineering Instituto Tecnologico de Monterrey campus "
     "Monterrey (ITESM) | City , State , Mexico",
     {"institution": "Instituto Tecnologico de Monterrey", "degree": "Master of Science",
      "field_of_study": "Electronics Engineering"}),
    ("High School Diploma : 04/2010\nBuffalo High School - City , State",
     {"institution": "Buffalo High School", "degree": "High School Diploma",
      "field_of_study": None}),
    ("University of Warwick 2013 - 2016\nBSc Economics, First Class Honours",
     {"institution": "University of Warwick", "degree": "BSc", "field_of_study": "Economics"}),
]
_EXP_SYSTEM = (
    "You read the header lines of ONE job entry of a resume. "
    "Copy the words exactly as they appear; never add or rephrase anything. Ignore dates and places. "
    'Answer with one JSON object: {"title": ..., "company": ...}. '
    "title is the job title, company is the employer. Use null when one is not in the lines."
)
_EXP_SHOTS = [
    ("Best Buy - Senior Data Scientist\nOctober 2018 - current Remote",
     {"title": "Senior Data Scientist", "company": "Best Buy"}),
    ("Marketing Coordinator, Lumen Agency, March 2016 - December 2018",
     {"title": "Marketing Coordinator", "company": "Lumen Agency"}),
    ("10/2011 to Current\nCompany Name | City , State",
     {"title": None, "company": "Company Name"}),
]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _is_date(value: str) -> bool:
    from cvparsing import is_date_only
    return is_date_only(value)


def grounded(value: Any, source: str) -> Optional[str]:
    """The value, if it is text copied from the source; otherwise None."""
    if not isinstance(value, str):
        return None
    value = re.sub(r"\s+", " ", value).strip(" ,;:-|")
    if not value or len(value) > 160 or _norm(value) in ("", "null", "none", "n a", "city", "state",
                                                         "city state", "company name", "current",
                                                         "present"):
        return None
    if not re.search(r"[A-Za-z]{2}", value) or _is_date(value):
        return None                                  # "2013", "May 2010", "09/2008 to 04/2013"
    return value if _norm(value) in _norm(source) else None


def _first_json(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class LocalBackend:
    """A small instruct model loaded once with transformers."""

    def __init__(self, model: str = DEFAULT_MODEL, device: Optional[str] = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype).to(self.device)
        except RuntimeError as exc:                 # typically: not enough GPU memory
            if self.device != "cuda":
                raise
            logger.warning("GPU load failed (%s); using CPU", str(exc).splitlines()[0])
            torch.cuda.empty_cache()
            self.device = "cpu"
            self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float32)
        self.model.eval()

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 120) -> str:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class ApiBackend:
    """Any OpenAI-compatible chat-completions server."""

    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None,
                 timeout: float = 60.0) -> None:
        self.name = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.timeout = api_key, timeout

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 120) -> str:
        body = json.dumps({"model": self.name, "messages": messages, "temperature": 0,
                           "max_tokens": max_tokens}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(self.url, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Refiner
# ---------------------------------------------------------------------------
class LLMRefiner:
    """Corrects individual fields of a parsed resume in place."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def _ask(self, system: str, shots: list, text: str) -> Optional[Dict[str, Any]]:
        messages = [{"role": "system", "content": system}]
        for q, a in shots:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": json.dumps(a, ensure_ascii=False)})
        messages.append({"role": "user", "content": text})
        return _first_json(self.backend.chat(messages))

    def refine(self, result: Dict[str, Any]) -> None:
        started = time.time()
        calls = changed = 0
        for entry in result.get("education", []):
            raw = entry.get("_raw")
            if not raw:
                continue
            calls += 1
            answer = self._ask(_EDU_SYSTEM, _EDU_SHOTS, raw)
            if not answer:
                continue
            original = {k: entry.get(k) for k in ("institution", "degree", "field_of_study")}
            for key in ("field_of_study", "degree", "institution"):     # field first: see below
                value = grounded(answer.get(key), raw)
                current = entry.get(key) or ""
                if value and key == "institution" and _norm(value) in (
                        _norm(entry.get("field_of_study") or ""), _norm(entry.get("degree") or "")):
                    continue                        # the field or degree repeated as the school
                if value and key == "institution" and current and _norm(current) in _norm(value):
                    # the model only added words to the school: keep them unless they are
                    # the field of study or the place glued onto the name
                    extra = _norm(value).replace(_norm(current), " ").strip()
                    if extra and (extra in _norm(entry.get("field_of_study") or "")
                                  or extra in _norm(entry.get("location") or "")):
                        continue
                # the model may fill or correct a field, but not blank out a rule-based one
                if value and _norm(value) != _norm(entry.get(key) or ""):
                    if key == "degree" and entry.get("degree_level"):
                        continue                    # the degree lexicon is more reliable
                    if key == "field_of_study" and (
                            _norm(value) in _norm(entry.get("degree") or "")
                            or _norm(value) in _norm(entry.get("institution") or "")):
                        continue                    # a word of the degree / school, not a field
                    entry[key] = value
                    changed += 1
            # one piece of text cannot be two things: undo an answer that says so
            inst = _norm(entry.get("institution") or "")
            for key in ("degree", "field_of_study"):
                if inst and _norm(entry.get(key) or "") == inst and entry[key] != original[key]:
                    entry[key] = original[key]
                    changed -= 1
        for key in ("experience", "volunteer", "activities"):
            for entry in result.get(key, []):
                raw = entry.get("_raw")
                unsure = not entry.get("title") or not entry.get("company") \
                    or len((entry.get("title") or "").split()) > 9
                if not raw or not unsure:
                    continue
                calls += 1
                answer = self._ask(_EXP_SYSTEM, _EXP_SHOTS, raw)
                if not answer:
                    continue
                title, company = grounded(answer.get("title"), raw), grounded(answer.get("company"), raw)
                if title and company and _norm(title) == _norm(company):
                    continue
                old_title = entry.get("title") or ""
                if title and (not old_title or len(old_title.split()) > 9) and len(title.split()) <= 9:
                    entry["title"] = title
                    changed += 1
                    if _norm(entry.get("company") or "") == _norm(title):
                        entry["company"] = None      # the rules had put the title there
                # a company is only filled from a short header, and never with a piece of the title
                if (company and not entry.get("company") and len(raw.split()) <= 14
                        and not re.search(r"\d", company)
                        and _norm(company) not in _norm(entry.get("title") or "")):
                    entry["company"] = company
                    changed += 1
        result["metadata"]["llm"] = {"model": getattr(self.backend, "name", "?"), "calls": calls,
                                     "fields_changed": changed,
                                     "seconds": round(time.time() - started, 2)}


def refiner_from_env() -> Optional[LLMRefiner]:
    """Build the refiner the environment asks for, or None when it is switched off."""
    kind = os.environ.get("CV_LLM_BACKEND", "off").strip().lower()
    if kind in ("", "off", "none", "0", "false"):
        return None
    model = os.environ.get("CV_LLM_MODEL") or DEFAULT_MODEL
    if kind == "local":
        return LLMRefiner(LocalBackend(model, os.environ.get("CV_LLM_DEVICE") or None))
    if kind == "api":
        base = os.environ.get("CV_LLM_BASE_URL")
        if not base:
            raise ValueError("CV_LLM_BACKEND=api needs CV_LLM_BASE_URL")
        return LLMRefiner(ApiBackend(base, model, os.environ.get("CV_LLM_API_KEY")))
    raise ValueError(f"Unknown CV_LLM_BACKEND: {kind!r} (use off, local or api)")
