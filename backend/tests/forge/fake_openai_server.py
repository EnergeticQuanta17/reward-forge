"""Minimal fake OpenAI-compatible server (llama-server lookalike) for tests.

In-process:  srv = FakeOpenAIServer(responses=[...]).start(); srv.base_url; srv.requests; srv.stop()
Subprocess:  python fake_openai_server.py --port 18081   (answers every chat call with --default)

``responses`` items are strings (message content), ``(content, finish_reason)`` tuples, or callables
``(body) -> str``. When the queue is empty, ``default`` is used.
"""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, List, Optional, Union

Response = Union[str, Callable[[dict], str]]


class FakeOpenAIServer:
    def __init__(self, responses: Optional[List[Response]] = None, default: Response = "{}",
                 port: int = 0, model: str = "fake-model"):
        self.responses = list(responses or [])
        self.default = default
        self.requests: List[dict] = []
        self.model = model
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _send(self, code: int, payload: Any):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    return self._send(200, {"status": "ok"})
                if self.path == "/v1/models":
                    return self._send(200, {"object": "list", "data": [{"id": outer.model, "object": "model"}]})
                return self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/v1/chat/completions":
                    outer.requests.append(body)
                    item = outer.responses.pop(0) if outer.responses else outer.default
                    content = item(body) if callable(item) else item
                    finish = "stop"
                    if isinstance(content, tuple):
                        content, finish = content
                    return self._send(200, {
                        "id": "chatcmpl-fake", "object": "chat.completion", "model": body.get("model"),
                        "choices": [{"index": 0, "finish_reason": finish,
                                     "message": {"role": "assistant", "content": content}}],
                        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                    })
                return self._send(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self.httpd.server_address[1]
        self.thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> "FakeOpenAIServer":
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--default", default='{"ok": true}')
    a = ap.parse_args()
    srv = FakeOpenAIServer(default=a.default, port=a.port)
    srv.httpd.serve_forever()
