"""
Serve the Qwen verifier model on the GPU, from SmartResume's env (srvenv has CUDA torch;
the parser's venv has CPU torch). Standard library only, besides torch + transformers.

Start (window 1):
    cd D:\\TATVA_TECHNOLOGUY\\re-pa\\resume-parser
    ..\\SmartResume\\srvenv\\Scripts\\python.exe qwen_server.py

Use (window 2): set CV_VERIFY_URL=http://127.0.0.1:8765 and run the parser with --verify.

    GET  /health                       -> {"model": ..., "device": ...}
    POST /run {"task": ..., "text": ...} -> {"json": {...}, "raw": "...", "seconds": ...}
"""
from __future__ import annotations

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_verifier as qv  # noqa: E402

PORT = int(os.environ.get("CV_VERIFY_PORT", "8765"))
print("loading model ...", flush=True)
t0 = time.time()
MODEL = qv.QwenResumeModel(os.environ.get("CV_VERIFY_MODEL") or qv.DEFAULT_MODEL,
                           os.environ.get("CV_VERIFY_DEVICE") or None)
print(f"{MODEL.name} on {MODEL.device} in {time.time() - t0:.1f}s", flush=True)


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj: dict, code: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send({"model": MODEL.name, "device": MODEL.device})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/run":
            self._send({"error": "not found"}, 404)
            return
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if req.get("task") not in qv.PROMPTS:
                raise ValueError(f"unknown task {req.get('task')!r}")
            t = time.time()
            style = req.get("style") or "trained"
            obj, raw = MODEL.run(req["task"], req.get("text") or "", style)
            secs = round(time.time() - t, 1)
            print(f"  {req['task']:<16} {style:<8} {secs:>6}s", flush=True)
            self._send({"json": obj, "raw": raw, "seconds": secs})
        except Exception as exc:  # noqa: BLE001 - report to the client, keep serving
            self._send({"error": f"{type(exc).__name__}: {exc}"}, 200)

    def log_message(self, *args) -> None:  # quiet: one line per task is printed above
        pass


if __name__ == "__main__":
    print(f"ready on http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
