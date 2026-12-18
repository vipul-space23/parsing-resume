"""
Verifier layer: checks the parsed JSON (rules + Docling + NER) with SmartResume's
resume-trained Qwen3-0.6B-v2 model and returns a corrected JSON.

How it works
------------
The model was fine-tuned on fixed task prompts (SmartResume ``utils/prompts.py``): it reads
the resume as numbered lines ``[0]:...`` and answers one JSON per task. It was NOT trained to
review someone else's JSON, so we do not ask it to. Instead:

1. the model extracts ``basic_info``, ``work_experience`` and ``education`` itself, with its
   own trained prompts, from the same text our parser used;
2. ``reconcile`` compares its answer with our JSON field by field and
   * fills fields we left empty,
   * swaps title / company when the model has them the other way round,
   * replaces a value of ours when ours is not in the resume text, or has the other
     field / the location glued on, and the model's value is;
   * adds a job the parser missed (only when company and title are both in the text);
   * anything else it disagrees on goes to ``review`` (kept as ours, for a human).
3. Every model value must be found in the resume text (``grounded``): nothing invented.

Every change is listed in ``metadata.verifier.corrections`` with old / new value.

Use
---
CLI (parse one file, write before / after / report):
    venv\\Scripts\\python.exe qwen_verifier.py "samples\\data-engineer-resume-example.pdf"
    venv\\Scripts\\python.exe qwen_verifier.py samples --limit 3      # a folder
    ... --no-ner        # rules + Docling only, then the verifier
    ... --mode fill     # only fill empty fields, never change ours

App: ``$env:CV_VERIFY="on"`` then start the app; ``/parse?verify=0`` skips it per request.

Environment (all optional)
--------------------------
CV_VERIFY          off | on                       (app only; default off)
CV_VERIFY_MODEL    model folder   (default: ..\\SmartResume\\models\\Qwen3-0.6B-v2)
CV_VERIFY_DEVICE   cuda | cpu                     (default: cuda when available)
CV_VERIFY_MODE     correct | fill                 (default: correct)
CV_VERIFY_TASKS    comma list of basic_info,work_experience,education
CV_VERIFY_PROMPT   trained | india   (india adds a guide to Indian resume formats)
CV_VERIFY_URL      http://127.0.0.1:8765 to use a separate Qwen server (GPU) instead of loading here
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("cvparsing.verifier")

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = str(HERE.parent / "SmartResume" / "models" / "Qwen3-0.6B-v2")
TASKS = ("basic_info", "work_experience", "education")

# ---------------------------------------------------------------------------
# The prompts the model was trained on (copied from SmartResume utils/prompts.py,
# Apache-2.0). Do not translate or reword them: the model answers best to these.
# ---------------------------------------------------------------------------
_SYSTEM = """
您是一个专业的简历分析助手。您的任务是将给定的简历文本转换为下面给定的 JSON 输出。(如果有中英文简历同时出现时，只关注中文简历)
"""
_BASIC = """
提取如下信息到json ，若某些字段不存在则输出 "" 空
{
  "basicInfo": {
    "name": "", # 姓名 如: 张三
    "personalEmail": "", # 邮箱 如:610730297@qq.com
    "phoneNumber": "", #电话/手机 如:13915732235 请保留原文中的形式 保留国家码 区号括号 例如:"+1（201）706 1136"
    "age":"", # 当前年龄
    "born": "", # 出生年  如 1996-11
    "gender": "", # 男/女 若不存在 则不填
    "desiredLocation": ["城市名", ...],
    # 意向期望目标工作地/城市 可以填写多个 如果仅存在一个 只需要填写一个
    # e.g: "[北京市,上海市]" **简历中需要明确说明是期望城市**
    # 一般出现在同一行(若多个则使用"," ";" 隔开) 若不存在填 []
    # 例如("求职目标：填写意向岗位) 应该填写为 "desiredLocation": []
    "jobIntention": "", # 原文明示的求职意向岗位，不从历史职位推测；不存在填 ""
    "currentLocation": "城市名"
    # 现居地/当前城市 xxx省xx市 **不要出现籍贯中的地址**
    # **不要从工作经历中推测现居地 要写明现居地**
    "placeOfOrigin": "" # 籍贯 不要和 现居地/当前城市 混淆
  },
}
"""
_WORK = """{
  "workExperience": [  #工作经历 工作经验 实习经验
    {
      "companyName": "", # 公司名称  如阿里巴巴
      "employmentPeriod": {  #  经历开始时间和结束时间
        "startDate": "",# 入职时间 开始时间 若不存在 填写""(不要编造) 格式为 %Y.%m 或 %Y 如 2024 ,2024.1
        "endDate": "" #若至今 填写  "至今"  若不存在 填写""(不要编造) 格式为 %Y.%m 或 %Y 如 2024 ,2024.1
      },
      "position": "", #职位  如  算法工程师 TeamLeader 业务组专家 遵循原文不要编造或者不要推测职位
      "internship": 0, #该段经历是否是实习 如果是实习则为1  不是实习为0
      "jobDescription_refer_index_range": [start_index,end_index]   # List
       # 如果不存在 就写 []。请勿和项目描述混淆
       # jobDescription_refer_index_range字段的定义:
       # 指工作经历描述的原文引用的段落index范围
       # 一般情况下包括了工作成果 业绩 主要工作 项目背景
       # 使用的技术栈 工作描述等 尽可能写全 直到下一段工作经历为止。
       # jobDescription_refer_index_range不包括
       # companyName字段 employmentPeriod字段 position字段。
       # 请勿将companyName字段 employmentPeriod字段
       # position字段写入描述范围。
       # jobDescription_refer_index_range不包括
       # companyName字段 employmentPeriod字段 position字段。
       # 请勿将companyName字段 employmentPeriod字段
       # position字段写入描述范围。
       # 如下示例1
       # [22]: 阿里巴巴 2021.11-2022.11
       # [22]: 工作描述: 从事地推工作完成xx业绩
       # [23]: 在地推任务中考核为A
       # [24]: 公司：阿里云
       # 若 "jobDescription_refer_index_range":[22,23] 则代表从段落index 从22到23的所有内容。(包含22和23本身) 即 22 + 23
       # 如下示例2
       # [22]: 工作描述: 从事地推工作完成xx业绩
       # [23]: 在地推任务中考核为A
       # [...]:  ...
       # [40]: 为公司地推活动的圆满结束贡献了xxx销售业绩。
       # 若 "jobDescription_refer_index_range": [22,40]
       # 则代表从段落index 从22到40的所有内容。
       # (包含22和40本身) 即 22 + 23 + 24 .... + 39 + 40
    }, ...
  ]
  }
"""
_EDU = """
{
  "education": [  #教育经历
    {
      "degreeLevel": "", #学位 本科/硕士/博士/专科/高中/初中 若不存在则填""
      "period": {  # 教育经历开始时间和结束时间 格式为 "yyyy.mm" 或 "yyyy" 如 "2021.2"
        "startDate": "", # 开始时间 格式为 %Y.%m 或 %Y 如 2024 ,2024.1
        "endDate":""  #若至今 填写  "至今"  若不存在 填写""
      },
      "school": "", #学校名称: 如厦门大学 MIT 中英文都可以
      "department": "", # 系: 如信息工程系
      "major": "", # 专业: 如机械工程
      "advisorList": [], # 导师姓名数组，可多个；只提取明确标为导师/指导老师/Advisor/Supervisor的人名，不含职称；不存在填 []
      "labName": "", # 该段教育经历所属的实验室、课题组或研究组名称，遵循原文，不存在填 ""
      "expectedGraduationDate": "", # 预计毕业时间，格式 YYYY 或 YYYY-MM；仅原文明示预计/Expected等时填写，不由入学或结束时间推算；不存在填 ""
      "gpa": "", # 绩点或均分，如 3.8/4.0、88/100，保留原文满分制，不自行换算；排名、名次、百分比不填此处；不存在填 ""
      "educationDescription": "" # 教育描述，包括该段教育经历的课程、排名、研究方向、荣誉等原文补充信息；不重复已单独填写的学位、导师、实验室、GPA等；不存在填 ""
    }, ...
  ]
}
"""
_NO_THINK = " /no_think"
PROMPTS = {"basic_info": _SYSTEM + _BASIC + _NO_THINK,
           "work_experience": _SYSTEM + _WORK + _NO_THINK,
           "education": _SYSTEM + _EDU + _NO_THINK}

# ---------------------------------------------------------------------------
# Indian resume guide (CV_VERIFY_PROMPT=india). Appended to the trained prompt, before
# /no_think. Edit freely; compare runs with and without it (the model was fine-tuned on
# the plain prompt, so extra text can help or hurt: measure).
# ---------------------------------------------------------------------------
_INDIA_COMMON = """
# Notes for Indian resumes (written in English):
# - Section titles vary: Career Objective, Profile Summary, Work Experience, Professional
#   Experience, Employment History, Organizational Experience, Internship, Academic /
#   Educational Qualification, Academic Projects, Technical Skills, Key Skills,
#   Certifications, Personal Details, Languages Known, Hobbies, Declaration.
# - IGNORE "Personal Details" lines (Date of Birth, Father's Name, Marital Status,
#   Nationality, Gender, Permanent Address), the "Declaration" ("I hereby declare that ...")
#   and the "Place: ... Date: ..." signature lines.
# - Date forms: Jun'19, Mar-19, Dec-2022, June 2019, 06/2019, 2019-20, 2022-12 to 2023-09.
#   "Till Date", "Till Now", "Present", "Currently Working", "Ongoing" mean 至今.
# - Copy every value exactly as written in the resume; never translate it into Chinese.
"""
_INDIA = {
    "basic_info": _INDIA_COMMON + """
# - phoneNumber: Indian mobile numbers have 10 digits, often with +91 or 0 in front,
#   e.g. "+91 98765 43210", "9876543210". Keep the form written in the resume.
# - currentLocation: the city of the current / present address (e.g. "Pune",
#   "Navi Mumbai, Maharashtra"); not the Permanent Address or native place.
# - jobIntention: only a role the candidate explicitly asks for ("Position Applied For:
#   ...", "Seeking a role as ..."); not the current job title.
# - name: the candidate's own name, usually the first line; not the father's name.
""",
    "work_experience": _INDIA_COMMON + """
# - Labelled jobs are common: "Company Name: / Organization:" -> companyName,
#   "Designation: / Role: / Position:" -> position, "Duration: / Period: / Tenure:" -> dates.
# - One-line forms: "Worked as <position> at <company>", "<company>, <city> as <position>",
#   "<position> | <company> | <dates>".
# - Company names often end with Pvt. Ltd., Private Limited, Ltd., LLP, Technologies,
#   Solutions, Services, Infotech, Consultancy. Never put the city into companyName.
# - "Key Responsibilities", "Roles & Responsibilities", "Achievements", "Tech Stack",
#   "Environment" are part of the job description, never a company or position.
# - Intern, Internship, Trainee, Apprentice, Summer Training -> "internship": 1.
# - Put only real jobs / internships here; academic projects belong to projects.
""",
    "education": _INDIA_COMMON + """
# - degreeLevel mapping: SSC / 10th / Matriculation / Secondary -> 初中;
#   HSC / 12th / Intermediate / Higher Secondary / PUC -> 高中;
#   Diploma / Polytechnic -> 专科;
#   B.E., B.Tech, B.Sc, B.Com, B.A., BCA, BBA, B.Pharm, MBBS -> 本科;
#   M.E., M.Tech, M.Sc, M.Com, M.A., MCA, MBA, PGDM -> 硕士; Ph.D. -> 博士.
# - school: the college / school name (e.g. "XYZ College of Engineering"). Board or
#   university names after "affiliated to", "Board:", "CBSE", "ICSE", "State Board",
#   "University:" are not the school unless no college name is given.
# - major: the branch / specialisation, e.g. "Computer Engineering", "Mechanical",
#   "Information Technology", "Commerce", "Science (PCM)".
# - gpa: marks as written: "8.2 CGPA", "8.2/10", "78%", "78.5 %", "First Class".
# - Education is often a table: Qualification | Institute | Board/University | Year | Marks.
#   Each row is one education entry; "Year" or "Year of Passing" is the endDate.
""",
}


def build_prompt(task: str, style: str = "trained") -> str:
    """The system prompt for a task. style: trained (as fine-tuned) | india (+ Indian guide)."""
    if style == "india":
        base = PROMPTS[task][:-len(_NO_THINK)]
        return base + _INDIA[task] + _NO_THINK
    return PROMPTS[task]

_DEGREE_ZH = {"本科": "Bachelor", "学士": "Bachelor", "硕士": "Master", "研究生": "Master",
              "博士": "PhD", "专科": "Diploma", "大专": "Diploma", "高中": "Higher Secondary",
              "中专": "Diploma", "初中": "Secondary"}
_PRESENT = {"present", "至今", "现在", "目前", "now", "till date", "current", "ongoing"}
_JUNK = {"", "null", "none", "n a", "na", "city", "state", "city state", "company name",
         "present", "current", "至今"}


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _norm(s: Any) -> str:
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"[^a-z0-9一-鿿+#]+", " ", s).strip()


def _s(v: Any) -> Optional[str]:
    if v is None or isinstance(v, (dict, list)):
        return None
    v = re.sub(r"\s+", " ", str(v)).strip(" ,;:|-")
    return None if _norm(v) in _JUNK else v


def grounded(value: Any, text_norm: str) -> Optional[str]:
    """The value when it is copied from the resume text, else None."""
    v = _s(value)
    if not v or len(v) > 160 or not re.search(r"[A-Za-z一-鿿]", v):
        return None
    return v if f" {_norm(v)} " in f" {text_norm} " else None


def _digits(s: Any) -> str:
    return re.sub(r"\D", "", str(s or ""))


def _date(v: Any) -> Optional[str]:
    """'2021.6' / '2021-06' / '2021' -> '2021-06' / '2021'; present / empty -> None."""
    v = _s(v)
    if not v or v.lower() in _PRESENT:
        return None
    m = re.search(r"(\d{4})(?:[.\-/年](\d{1,2}))?", v)
    if not m:
        return None
    mon = int(m.group(2)) if m.group(2) else 0
    return f"{m.group(1)}-{mon:02d}" if 1 <= mon <= 12 else m.group(1)


def _is_present(v: Any) -> bool:
    return bool(_s(v)) and str(v).strip().lower() in _PRESENT


def _tokens(s: Any) -> set:
    return set(_norm(s).split())


def _sim(a: Any, b: Any) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def _same(a: Any, b: Any) -> bool:
    return bool(_norm(a)) and _norm(a) == _norm(b)


def _contains(big: Any, small: Any) -> bool:
    b, s = _norm(big), _norm(small)
    return bool(s) and b != s and f" {s} " in f" {b} "


def indexed_lines(text: str) -> Tuple[List[str], str]:
    """Our parser text -> SmartResume's input: non-empty lines as '[i]:line'."""
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.split("\n")]
    lines = [l for l in lines if l]
    table = str.maketrans("", "", '"\'\\')
    return lines, "\n".join(f"[{i}]:{l.translate(table)}" for i, l in enumerate(lines))


def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b <= a:
        return None
    chunk = text[a:b + 1]
    try:
        obj = json.loads(chunk)
    except ValueError:
        try:
            import json_repair                      # optional; SmartResume uses it too
            obj = json_repair.loads(chunk)
        except Exception:                           # noqa: BLE001
            return None
    return obj if isinstance(obj, dict) else None


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class QwenResumeModel:
    """SmartResume's fine-tuned Qwen3-0.6B, run with transformers on this machine."""

    def __init__(self, path: str = DEFAULT_MODEL, device: Optional[str] = None,
                 max_new_tokens: int = 1536) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not Path(path).is_dir():
            raise FileNotFoundError(f"model folder not found: {path}")
        self.name = Path(path).name
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(path)
        import transformers                         # 'dtype' is new in 4.56; srvenv has 4.55
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        kw = {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}
        self.model = AutoModelForCausalLM.from_pretrained(path, **kw).to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.lock = threading.Lock()                # generate() is not re-entrant

    def run(self, task: str, indexed_text: str,
            style: str = "trained") -> Tuple[Optional[Dict[str, Any]], str]:
        messages = [{"role": "system", "content": build_prompt(task, style)},
                    {"role": "user", "content": indexed_text}]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        with self.lock, self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.eos_token_id)
        reply = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
        return _parse_json(reply), reply


class RemoteQwen:
    """The same model served by a separate server (e.g. on the GPU in SmartResume's srvenv)."""

    def __init__(self, url: str, timeout: float = 600.0) -> None:
        import urllib.request
        self.url, self.timeout, self._req = url.rstrip("/"), timeout, urllib.request
        with urllib.request.urlopen(self.url + "/health", timeout=10) as r:
            info = json.loads(r.read().decode("utf-8"))
        self.name, self.device = info.get("model", "?"), "server:" + str(info.get("device"))

    def run(self, task: str, indexed_text: str,
            style: str = "trained") -> Tuple[Optional[Dict[str, Any]], str]:
        body = json.dumps({"task": task, "text": indexed_text, "style": style}).encode("utf-8")
        req = self._req.Request(self.url + "/run", data=body,
                                headers={"Content-Type": "application/json"})
        with self._req.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        if data.get("error"):
            raise RuntimeError(data["error"])
        return data.get("json"), data.get("raw", "")


# ---------------------------------------------------------------------------
# Reconcile: our JSON + the model's answer -> corrected JSON
# ---------------------------------------------------------------------------
class _Log:
    def __init__(self) -> None:
        self.corrections: List[Dict[str, Any]] = []
        self.review: List[Dict[str, Any]] = []
        self.confirmed = 0

    def fix(self, where: str, field: str, old: Any, new: Any, why: str) -> None:
        self.corrections.append({"where": where, "field": field, "old": old, "new": new, "why": why})

    def ask(self, where: str, field: str, ours: Any, model: Any, why: str) -> None:
        self.review.append({"where": where, "field": field, "ours": ours, "model": model, "why": why})


def _fix_text_field(entry: Dict[str, Any], key: str, model_val: Optional[str], other_key: str,
                    where: str, log: _Log, text_norm: str, mode: str) -> None:
    """One text field (title, company, institution, ...) of a matched entry."""
    if not model_val:
        return
    ours = entry.get(key)
    if not _s(ours):
        if not _contains(entry.get(other_key), model_val) and not _same(entry.get(other_key), model_val):
            entry[key] = model_val
            log.fix(where, key, ours, model_val, "empty in ours, found by model")
        return
    if _same(ours, model_val):
        log.confirmed += 1
        return
    if mode != "correct":
        log.ask(where, key, ours, model_val, "model disagrees")
        return
    if not grounded(ours, text_norm):
        entry[key] = model_val
        log.fix(where, key, ours, model_val, "ours is not in the resume text, model's is")
        return
    if _contains(ours, model_val):
        extra = f" {_norm(ours)} ".replace(f" {_norm(model_val)} ", " ").strip()
        loc = (entry.get("location") or {}) if isinstance(entry.get("location"), dict) else {}
        glued = [_norm(entry.get(other_key)), _norm(loc.get("raw")), _norm(loc.get("city")),
                 _norm(entry.get("date_range")), _norm(entry.get("degree"))]
        if extra and any(g and (extra in g or g in extra) for g in glued):
            entry[key] = model_val
            log.fix(where, key, ours, model_val, "removed text that belongs to another field")
            return
    log.ask(where, key, ours, model_val, "both values are in the text; kept ours")


def _fix_dates(entry: Dict[str, Any], start: Any, end: Any, where: str, log: _Log) -> None:
    s, e, cur = _date(start), _date(end), _is_present(end)
    if s and not entry.get("start_date"):
        log.fix(where, "start_date", None, s, "empty in ours, found by model")
        entry["start_date"] = s
    elif s and entry.get("start_date") and entry["start_date"][:4] != s[:4]:
        log.ask(where, "start_date", entry["start_date"], s, "start year differs")
    if cur and not entry.get("end_date") and not entry.get("is_current"):
        entry["is_current"] = True
        log.fix(where, "is_current", False, True, "model reads the end date as present")
    elif e and not entry.get("end_date") and not entry.get("is_current"):
        entry["end_date"] = e
        log.fix(where, "end_date", None, e, "empty in ours, found by model")
    elif e and entry.get("end_date") and entry["end_date"][:4] != e[:4]:
        log.ask(where, "end_date", entry["end_date"], e, "end year differs")


def _match(ours: List[Dict[str, Any]], theirs: List[Dict[str, Any]], keys) -> List[Tuple[int, int]]:
    """Greedy pairs (our index, model index) by name overlap plus same start year."""
    (ka, kb), start_of = keys
    cands = []
    for i, o in enumerate(ours):
        for j, t in enumerate(theirs):
            score = max(_sim(o.get(ka), t["a"]), _sim(o.get(kb), t["b"]),
                        _sim(o.get(ka), t["b"]), _sim(o.get(kb), t["a"]))     # swapped too
            ys, yt = (o.get("start_date") or "")[:4], (start_of(t) or "")[:4]
            if ys and ys == yt:
                score += 0.5
            if score >= 0.5:
                cands.append((score, i, j))
    pairs, used_i, used_j = [], set(), set()
    for _, i, j in sorted(cands, reverse=True):
        if i not in used_i and j not in used_j:
            pairs.append((i, j))
            used_i.add(i)
            used_j.add(j)
    return pairs


def _blank_like(sample: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in (sample or {}).items():
        out[k] = [] if isinstance(v, list) else ({} if isinstance(v, dict) else (False if isinstance(v, bool) else None))
    return out


def reconcile(result: Dict[str, Any], answers: Dict[str, Any], lines: List[str],
              mode: str = "correct") -> _Log:
    log = _Log()
    text_norm = _norm("\n".join(lines))

    # ---- basic info -------------------------------------------------------
    b = (answers.get("basic_info") or {}).get("basicInfo") or {}
    if isinstance(b, dict) and b:
        bi = result.setdefault("basic_info", {})
        name = grounded(b.get("name"), text_norm)
        if name:
            ours = bi.get("name")
            if not _s(ours):
                bi["name"] = name
                log.fix("basic_info", "name", ours, name, "empty in ours, found by model")
            elif _same(ours, name):
                log.confirmed += 1
            elif mode == "correct" and (re.search(r"[\d@]", ours) or len(ours.split()) > 5
                                        or not grounded(ours, text_norm)):
                bi["name"] = name
                log.fix("basic_info", "name", ours, name, "ours does not look like a name")
            else:
                log.ask("basic_info", "name", ours, name, "model disagrees")
        contacts = bi.setdefault("contacts", {})
        emails = contacts.setdefault("email", [])
        for e in re.split(r"[,;\s]+", str(b.get("personalEmail") or "")):
            if "@" in e and e.lower() in "\n".join(lines).lower() \
                    and e.lower() not in [x.lower() for x in emails]:
                emails.append(e)
                log.fix("basic_info", "email", None, e, "missing in ours")
        phones = contacts.setdefault("phone", [])
        for p in re.split(r"[,;/]", str(b.get("phoneNumber") or "")):
            d = _digits(p)
            if len(d) >= 7 and d in _digits("\n".join(lines)) \
                    and not any(d[-8:] in _digits(x) or _digits(x)[-8:] in d for x in phones):
                phones.append(p.strip())
                log.fix("basic_info", "phone", None, p.strip(), "missing in ours")
        job = grounded(b.get("jobIntention"), text_norm)
        if job and not _s(bi.get("job_title")):
            bi["job_title"] = job
            log.fix("basic_info", "job_title", None, job, "empty in ours, found by model")
        city = grounded(b.get("currentLocation"), text_norm)
        loc = bi.get("location")
        if city and (not isinstance(loc, dict) or not _s(loc.get("raw"))):
            bi["location"] = {**(loc or {}), "raw": city, "city": (loc or {}).get("city") or city}
            log.fix("basic_info", "location", None, city, "empty in ours, found by model")

    # ---- work experience --------------------------------------------------
    work = (answers.get("work_experience") or {}).get("workExperience") or []
    model_jobs = []
    for w in work if isinstance(work, list) else []:
        if not isinstance(w, dict):
            continue
        p = w.get("employmentPeriod") if isinstance(w.get("employmentPeriod"), dict) else {}
        model_jobs.append({"a": grounded(w.get("position"), text_norm),
                           "b": grounded(w.get("companyName"), text_norm),
                           "start": p.get("startDate"), "end": p.get("endDate"),
                           "intern": str(w.get("internship")) == "1",
                           "range": w.get("jobDescription_refer_index_range")})
    exp = result.setdefault("experience", [])
    pairs = _match(exp, model_jobs, (("title", "company"), lambda t: _date(t["start"])))
    for i, j in pairs:
        o, t, where = exp[i], model_jobs[j], f"experience[{i}]"
        if (t["a"] and t["b"] and _same(o.get("title"), t["b"]) and _same(o.get("company"), t["a"])):
            if mode == "correct":
                log.fix(where, "title/company", [o.get("title"), o.get("company")],
                        [t["a"], t["b"]], "title and company were swapped")
                o["title"], o["company"] = t["a"], t["b"]
            else:
                log.ask(where, "title/company", [o.get("title"), o.get("company")],
                        [t["a"], t["b"]], "looks swapped")
            continue
        _fix_text_field(o, "title", t["a"], "company", where, log, text_norm, mode)
        _fix_text_field(o, "company", t["b"], "title", where, log, text_norm, mode)
        _fix_dates(o, t["start"], t["end"], where, log)
        if t["intern"] and not o.get("employment_type"):
            o["employment_type"] = "Internship"
            log.fix(where, "employment_type", None, "Internship", "model marks it an internship")
    matched = {j for _, j in pairs}
    for j, t in enumerate(model_jobs):
        if j in matched or not (t["a"] and t["b"]):
            continue
        rng = t["range"] if isinstance(t["range"], list) and len(t["range"]) == 2 else None
        bullets = []
        if rng and all(isinstance(x, int) for x in rng) and 0 <= rng[0] <= rng[1] < len(lines):
            bullets = [re.sub(r"^[•●▪◦\-*·]\s*", "", l) for l in lines[rng[0]:rng[1] + 1]]
        if mode == "correct" and (_date(t["start"]) or _is_present(t["end"]) or _date(t["end"])):
            new = _blank_like(exp[0] if exp else None)
            new.update({"title": t["a"], "company": t["b"], "start_date": _date(t["start"]),
                        "end_date": _date(t["end"]), "is_current": _is_present(t["end"]),
                        "bullets": bullets, "source": "verifier",
                        "employment_type": "Internship" if t["intern"] else None})
            exp.append(new)
            log.fix(f"experience[{len(exp) - 1}]", "entry", None,
                    {"title": t["a"], "company": t["b"]}, "job missed by the parser")
        else:
            log.ask("experience", "entry", None, {"title": t["a"], "company": t["b"],
                                                  "start": t["start"], "end": t["end"]},
                    "model found a job the parser did not")

    # ---- education ----------------------------------------------------------
    edu_ans = (answers.get("education") or {}).get("education") or []
    model_edu = []
    for e in edu_ans if isinstance(edu_ans, list) else []:
        if not isinstance(e, dict):
            continue
        p = e.get("period") if isinstance(e.get("period"), dict) else {}
        level = _s(e.get("degreeLevel"))
        model_edu.append({"a": grounded(e.get("school"), text_norm),
                          "b": grounded(e.get("major"), text_norm) or grounded(e.get("department"), text_norm),
                          "level": _DEGREE_ZH.get(level or "", level),
                          "gpa": _s(e.get("gpa")), "start": p.get("startDate"),
                          "end": p.get("endDate") or e.get("expectedGraduationDate")})
    edu = result.setdefault("education", [])
    pairs = _match(edu, model_edu, (("institution", "field_of_study"), lambda t: _date(t["start"])))
    for i, j in pairs:
        o, t, where = edu[i], model_edu[j], f"education[{i}]"
        _fix_text_field(o, "institution", t["a"], "field_of_study", where, log, text_norm, mode)
        _fix_text_field(o, "field_of_study", t["b"], "institution", where, log, text_norm, mode)
        if t["level"] and not _s(o.get("degree_level")) and not _s(o.get("degree")):
            o["degree_level"] = t["level"]
            log.fix(where, "degree_level", None, t["level"], "empty in ours, found by model")
        if t["gpa"] and not _s(o.get("gpa")) and _norm(t["gpa"]) in text_norm:
            o["gpa"] = t["gpa"]
            log.fix(where, "gpa", None, t["gpa"], "empty in ours, found by model")
        _fix_dates(o, t["start"], t["end"], where, log)
    matched = {j for _, j in pairs}
    for j, t in enumerate(model_edu):
        if j not in matched and t["a"]:
            log.ask("education", "entry", None, {"institution": t["a"], "field": t["b"],
                                                 "start": t["start"], "end": t["end"]},
                    "model found an education entry the parser did not")
    return log


# ---------------------------------------------------------------------------
# Refiner (plugs into cvparsing.ResumeParser._refine, after NER)
# ---------------------------------------------------------------------------
class VerifierRefiner:
    kind = "verifier"

    def __init__(self, model: Any, mode: str = "correct", tasks=TASKS,
                 keep_debug: bool = False, style: str = "trained") -> None:
        self.model, self.mode, self.tasks, self.keep_debug = model, mode, tuple(tasks), keep_debug
        self.style = style
        self.last_before: Optional[Dict[str, Any]] = None

    def refine(self, result: Dict[str, Any]) -> None:
        started = time.time()
        text = result.get("_text") or ""
        if not text.strip():
            return
        self.last_before = _public(result)
        lines, indexed = indexed_lines(text)
        answers, raw, errors, timing = {}, {}, [], {}
        for task in self.tasks:
            t0 = time.time()
            try:
                answers[task], raw[task] = self.model.run(task, indexed, self.style)
                if answers[task] is None:
                    errors.append(f"{task}: no JSON in the model reply")
            except Exception as exc:                # noqa: BLE001 - one task failing is fine
                errors.append(f"{task}: {exc}")
            timing[task] = round(time.time() - t0, 1)
        log = reconcile(result, answers, lines, self.mode)
        meta = {"model": self.model.name, "device": self.model.device, "mode": self.mode,
                "prompt": self.style,
                "seconds": round(time.time() - started, 1), "task_seconds": timing,
                "confirmed": log.confirmed, "corrected": len(log.corrections),
                "corrections": log.corrections, "review": log.review, "errors": errors}
        if self.keep_debug:
            meta["model_output"] = answers
            meta["model_raw"] = raw
        result.setdefault("metadata", {})["verifier"] = meta


def _public(result: Dict[str, Any]) -> Dict[str, Any]:
    """A copy without the parser's internal fields."""
    out = copy.deepcopy({k: v for k, v in result.items() if k != "_text"})
    for key in ("experience", "education", "volunteer", "activities"):
        for e in out.get(key) or []:
            e.pop("_raw", None)
    return out


def verifier_from_env() -> Optional[VerifierRefiner]:
    if os.environ.get("CV_VERIFY", "off").strip().lower() not in ("1", "on", "true", "yes"):
        return None
    return _build()


def _build(mode: Optional[str] = None, keep_debug: bool = False) -> VerifierRefiner:
    url = os.environ.get("CV_VERIFY_URL")
    if url:                                         # model served by a separate server (GPU)
        model: Any = RemoteQwen(url)
    else:
        model = QwenResumeModel(os.environ.get("CV_VERIFY_MODEL") or DEFAULT_MODEL,
                                os.environ.get("CV_VERIFY_DEVICE") or None)
    tasks = [t.strip() for t in os.environ.get("CV_VERIFY_TASKS", ",".join(TASKS)).split(",")
             if t.strip() in TASKS]
    style = os.environ.get("CV_VERIFY_PROMPT", "trained").strip().lower()
    return VerifierRefiner(model, mode or os.environ.get("CV_VERIFY_MODE", "correct"),
                           tasks or TASKS, keep_debug,
                           style if style in ("trained", "india") else "trained")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    import argparse

    import cvparsing

    ap = argparse.ArgumentParser(description="Parse resumes, then verify / correct them with Qwen.")
    ap.add_argument("path", help="resume file or folder")
    ap.add_argument("-o", "--out", default=str(HERE / "automation_json_script" / "runs" / "verified"),
                    help="output folder")
    ap.add_argument("--no-ner", action="store_true", help="skip the NER layer")
    ap.add_argument("--mode", choices=("correct", "fill"), default=None)
    ap.add_argument("--limit", type=int, default=0, help="only the first N files of a folder")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    src = Path(args.path)
    exts = {".pdf", ".docx", ".doc", ".txt", ".rtf", ".odt", ".png", ".jpg", ".jpeg"}
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in exts) if src.is_dir() else [src]
    if args.limit:
        files = files[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    refiners: List[Any] = []
    if not args.no_ner:
        import ner_refiner
        refiners.append(ner_refiner.NERRefiner(ner_refiner.NERModel(
            os.environ.get("CV_NER_MODEL") or ner_refiner.DEFAULT_MODEL)))
    print("loading Qwen verifier ...", flush=True)
    t0 = time.time()
    verifier = _build(args.mode, keep_debug=True)
    print(f"  {verifier.model.name} on {verifier.model.device} in {time.time() - t0:.1f}s", flush=True)
    refiners.append(verifier)
    parser = cvparsing.ResumeParser(refiners)

    for f in files:
        print(f"\n=== {f.name}", flush=True)
        t0 = time.time()
        try:
            after = parser.parse(str(f))
        except Exception as exc:                    # noqa: BLE001
            print(f"  FAILED: {exc}")
            continue
        meta = after.get("metadata", {}).get("verifier") or {}
        report = {"file": f.name, **{k: meta.get(k) for k in (
            "model", "device", "mode", "seconds", "task_seconds", "confirmed", "corrected",
            "corrections", "review", "errors", "model_output", "model_raw")}}
        for k in ("model_output", "model_raw"):
            meta.pop(k, None)
        stem = f.stem
        (out / f"{stem}.before.json").write_text(json.dumps(verifier.last_before or {}, indent=2,
                                                            ensure_ascii=False), encoding="utf-8")
        (out / f"{stem}.after.json").write_text(json.dumps(after, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
        (out / f"{stem}.verify.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
        print(f"  {time.time() - t0:.1f}s total, model {meta.get('seconds')}s "
              f"{meta.get('task_seconds')} | confirmed {meta.get('confirmed')}, "
              f"corrected {meta.get('corrected')}, to review {len(meta.get('review') or [])}")
        for c in meta.get("corrections") or []:
            print(f"  FIX    {c['where']}.{c['field']}: {c['old']!r} -> {c['new']!r}  ({c['why']})")
        for r in meta.get("review") or []:
            print(f"  REVIEW {r['where']}.{r['field']}: ours {r['ours']!r} / model {r['model']!r}  ({r['why']})")
        for e in meta.get("errors") or []:
            print(f"  ERROR  {e}")
    print(f"\noutput: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
