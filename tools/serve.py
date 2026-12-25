"""Static dev server for web/ with cross-origin isolation (lets onnxruntime-web use threads).

Usage: python3 tools/serve.py [port] [host]    -> listens on 0.0.0.0:8000 (all interfaces) by default
"""
import http.server, sys
from functools import partial
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream", ".woff2": "font/woff2"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    host = sys.argv[2] if len(sys.argv) > 2 else "0.0.0.0"
    print(f"serving {WEB} on http://{host}:{port} (open http://localhost:{port} on this machine)")
    http.server.ThreadingHTTPServer((host, port), partial(Handler, directory=str(WEB))).serve_forever()
