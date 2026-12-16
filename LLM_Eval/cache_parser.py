"""
Service 1 – cache of OUR parser output.

Reads automation_json_script/json_output/<id>.json and keeps, per user_id, only what the
LLM needs: the 16 checklist values, trimmed (no metadata / insights / bullets), plus a
fingerprint of the resume file. Only new or changed files are processed again.

    venv\\Scripts\\python.exe LLM_Eval\\cache_parser.py
Output: LLM_Eval/cache/parser_cache.json
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from common import JSON_DIR, LLM_KEYS, PARSER_CACHE, load_json, ra, save_json, sha_file, sha_obj

MAX_ITEMS = 40          # per field
MAX_CHARS = 180         # per value


def compact(parsed: Dict[str, Any]) -> Dict[str, List[str]]:
    vals = ra.field_values(parsed)
    return {k: [re.sub(r"\s+", " ", str(v)).strip()[:MAX_CHARS] for v in vals.get(k) or []][:MAX_ITEMS]
            for k in LLM_KEYS}


def refresh(verbose: bool = True) -> Dict[str, Any]:
    cache = load_json(PARSER_CACHE, {"version": 1, "items": {}})
    items: Dict[str, Any] = cache["items"]
    files = ra.resume_index()
    ids = ra.parsed_ids()
    new = changed = 0
    for uid in ids:
        jp = JSON_DIR / f"{uid}.json"
        rf = files.get(uid)
        js, rs = jp.stat(), (rf.stat() if rf else None)
        stamp = [js.st_mtime_ns, js.st_size, rf.name if rf else None,
                 rs.st_mtime_ns if rs else None, rs.st_size if rs else None]
        old = items.get(uid)
        if old and old.get("stamp") == stamp:
            continue
        with open(jp, encoding="utf-8") as fh:
            values = compact(json.load(fh))
        items[uid] = {"user_id": uid, "file": rf.name if rf else None, "file_path": str(rf) if rf else None,
                      "ext": rf.suffix.lower() if rf else None, "file_sha": sha_file(rf) if rf else None,
                      "values": values, "values_sha": sha_obj(values), "stamp": stamp}
        changed += 1 if old else 0
        new += 0 if old else 1
    gone = [u for u in items if u not in set(ids)]
    for u in gone:
        del items[u]
    if new or changed or gone:
        save_json(PARSER_CACHE, cache)
    if verbose:
        print(f"[parser cache] {len(items)} resumes  (+{new} new, {changed} changed, {len(gone)} removed)")
    return items


if __name__ == "__main__":
    refresh()
