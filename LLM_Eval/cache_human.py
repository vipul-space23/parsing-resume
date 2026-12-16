"""
Service 2 – cache of the HUMAN review.

Reads Testing_OCR/evaluations.json (written by the review dashboard) and keeps, per
user_id, the marks as 1 / 0 (None = not marked), the note and the correct value.

    venv\\Scripts\\python.exe LLM_Eval\\cache_human.py
Output: LLM_Eval/cache/human_cache.json
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from common import ALL_KEYS, HUMAN_CACHE, HUMAN_FILE, load_json, save_json

YN = {"yes": 1, "no": 0}


def _bit(v: Any) -> Optional[int]:
    return YN.get(v) if isinstance(v, str) else None


def convert(rec: Dict[str, Any]) -> Dict[str, Any]:
    fields = {}
    for k in ALL_KEYS:
        f = (rec.get("fields") or {}).get(k) or {}
        fields[k] = {"present": _bit(f.get("present")), "parsed": _bit(f.get("parsed")),
                     "note": f.get("note") or "", "correct": f.get("correct") or ""}
    return {"user_id": rec.get("user_id"), "file": rec.get("file_name"), "reviewer": rec.get("reviewer"),
            "reviewed_at": rec.get("reviewed_at"), "result": (rec.get("overall") or {}).get("result"),
            "score": (rec.get("overall") or {}).get("score"), "comment": rec.get("comment") or "",
            "fields": fields,
            "wrong_entries": {s: sum(1 for m in ms if m == "no") for s, ms in (rec.get("entries") or {}).items()},
            "has_corrections": bool(rec.get("fixes") or rec.get("added")
                                    or any(f.get("correct") for f in (rec.get("fields") or {}).values()))}


def refresh(verbose: bool = True) -> Dict[str, Any]:
    src = load_json(HUMAN_FILE, {}).get("evaluations", {})
    cache = load_json(HUMAN_CACHE, {"version": 1, "items": {}})
    items: Dict[str, Any] = cache["items"]
    changed = 0
    for uid, rec in src.items():
        if (items.get(uid) or {}).get("reviewed_at") == rec.get("reviewed_at"):
            continue
        items[uid] = convert(rec)
        changed += 1
    gone = [u for u in items if u not in src]
    for u in gone:
        del items[u]
    if changed or gone:
        save_json(HUMAN_CACHE, cache)
    if verbose:
        print(f"[human cache]  {len(items)} reviewed  ({changed} new/updated, {len(gone)} removed)")
    return items


if __name__ == "__main__":
    refresh()
