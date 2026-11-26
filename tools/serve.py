"""验证用本地服务：静态文件 + 接收浏览器回传的 WAV/结果。

浏览器（Chrome headless / ArkWeb）跑完 WASM 推理后 POST /save，
本脚本把音频和结果落盘，便于自动断言。
"""
from __future__ import annotations

import base64
import http.server
import json
import socketserver
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "web"
OUT = Path(__file__).resolve().parents[1] / "out"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def log_message(self, fmt, *args):  # 安静一点
        pass

    def end_headers(self):
        # WASM 多线程需要跨域隔离
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        super().end_headers()

    def do_POST(self):
        if self.path != "/save":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        OUT.mkdir(parents=True, exist_ok=True)
        wav_b64 = body.pop("wav", None)
        if wav_b64:
            (OUT / "out.wav").write_bytes(base64.b64decode(wav_b64))
        (OUT / "result.json").write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[save]", json.dumps(body, ensure_ascii=False)[:200], flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), Handler) as httpd:
        print(f"serving {ROOT} on http://127.0.0.1:{PORT}", flush=True)
        httpd.serve_forever()
