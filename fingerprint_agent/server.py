"""Local web application. The browser and CLI share the same Workbench instance API."""
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


ASSETS = Path(__file__).with_name("static")
ROUTES = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8"),
          "/inter.woff2": ("inter.woff2", "font/woff2")}


def serve(bench, port):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, content, mime="application/json; charset=utf-8"):
            body = content if isinstance(content, bytes) else json.dumps(content, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path in ROUTES:
                    name, mime = ROUTES[path]
                    self.send(200, (ASSETS / name).read_bytes(), mime)
                elif path == "/api/state":
                    self.send(200, bench.state())
                elif path == "/api/report":
                    self.send(200, bench.report())
                elif path == "/api/health":
                    self.send(200, {"service": "FingerprintAgent", "release": bench.release})
                elif path == "/favicon.ico":
                    self.send(204, b"")
                else:
                    self.send(404, {"error": "页面不存在。"})
            except (OSError, ValueError, KeyError):
                logging.exception("GET failed")
                self.send(500, {"error": "无法读取当前发布版本。"})

        def do_POST(self):
            try:
                path = urlsplit(self.path).path
                if path not in ("/api/attribute", "/api/research"):
                    return self.send(404, {"error": "接口不存在。"})
                origin = self.headers.get("Origin")
                valid_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
                if self.headers.get("Host") not in valid_hosts or (origin and origin not in {"http://" + h for h in valid_hosts}):
                    return self.send(403, {"error": "请从本机工作台提交。"})
                if self.headers.get_content_type() != "application/json":
                    return self.send(415, {"error": "请求需要使用 JSON。"})
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 200000:
                    return self.send(413, {"error": "请求体为空或超过大小限制。"})
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("请求应为 JSON 对象。")
                if path == "/api/attribute":
                    result = bench.attribute(body.get("text"), body.get("budget", 3), body.get("variant", "adaptive"))
                else:
                    result = bench.experiment(body.get("budget", 3), body.get("strategy", "guided"),
                                              body.get("start", "balanced"))
                self.send(200, result)
            except (ValueError, TypeError, UnicodeError) as exc:
                self.send(400, {"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                logging.exception("POST failed")
                self.send(500, {"error": "运行失败，详情见本地服务日志。"})

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"FingerprintAgent http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
