"""A local stand-in for the Anthropic Messages API, for running the Agent SDK backend end to end
with no API call and no cost.

The SDK starts the bundled Claude Code CLI; with ``ANTHROPIC_BASE_URL`` pointing here, the CLI
sends its model requests to this server instead of api.anthropic.com. Everything else is real:
the SDK session, the in-process MCP server, the ``@tool`` handlers, ``EditSession.dispatch``,
the forward-pass budget, the 60-call cap and the transcript logging.

The "model" is a fixed script (``MockPolicy``). It is built to exercise the limits, not to edit
well: it inspects the model, makes one no-op edit, sends one schema-invalid call, spends all K
forward passes plus one more (refused), then reads statistics until the harness refuses further
calls, and then submits. Token counts in the replies are estimates (characters / 2.5, the same
rule as ``wsl.llm.client.MockClient``), so the CLI's cost field is a price for made-up tokens,
not a bill.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

PREFIX = "mcp__wsl__"


def _text(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return " ".join(_text(v) for v in x)
    if isinstance(x, dict):
        return _text(x.get("text", "")) + _text(x.get("content", ""))
    return ""


def _tokens(obj: Any) -> int:
    return int(len(obj if isinstance(obj, str) else json.dumps(obj)) / 2.5) + 1


class MockPolicy:
    """Next action from the conversation so far (stateless: everything is read from the request)."""

    def __call__(self, body: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
        tools = {t.get("name", ""): t for t in body.get("tools") or []}
        if not any(n.startswith(PREFIX) for n in tools):         # side requests of the CLI (titles etc.)
            return [{"type": "text", "text": "OK."}], "end_turn"
        msgs = body.get("messages") or []
        uses = [b for m in msgs if m.get("role") == "assistant" for b in (m.get("content") or [])
                if isinstance(b, dict) and b.get("type") == "tool_use"]
        last_result = ""                                         # the CLI may append a budget note after it
        last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), {})
        if isinstance(last_user.get("content"), list):
            last_result = " ".join(_text(b.get("content")) for b in last_user["content"]
                                   if isinstance(b, dict) and b.get("type") == "tool_result")
        if uses and uses[-1]["name"] == PREFIX + "submit":
            return [{"type": "text", "text": "Submitted."}], "end_turn"

        layers = tools[PREFIX + "get_weights"]["input_schema"]["properties"]["layer"]["enum"]
        W, b = layers[-2], layers[-1]                            # output layer weight and bias
        plan = [("describe_model", {}),
                ("weight_stats", {"model": "working", "layer": W}),
                ("get_weights", {"model": "old", "layer": W, "row_start": 0, "row_end": 2}),
                ("checkpoint", {}),
                ("forward_pass", {"not_a_field": 1}),           # schema-invalid: rejected by the SDK
                ("add_low_rank", {"layer": b, "u": [0.0] * 10, "scale": 1.0})]
        plan += [("forward_pass", {"model": "working", "return": "predictions"})] * 26   # K = 25, then refused
        n = len(uses)
        if n < len(plan):
            name, args = plan[n]
        elif "tool-call budget exhausted" in last_result or n > 70:
            name, args = "submit", {"reason": "mock policy: tool-call cap reached"}
        else:
            name, args = "weight_stats", {"model": "working", "layer": W}
        return ([{"type": "text", "text": f"Step {n + 1}: calling {name}."},
                 {"type": "tool_use", "id": f"toolu_mock_{n + 1:04d}", "name": PREFIX + name, "input": args}],
                "tool_use")


class MockApi:
    """``with MockApi() as api:`` serves on ``api.url`` in a background thread; ``api.requests`` logs every request."""

    def __init__(self, policy=None):
        self.policy = policy or MockPolicy()
        self.requests: List[Dict[str, Any]] = []
        self._prev_in = 0
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                api.requests.append({"t": time.time(), "method": "GET", "path": self.path})
                self._json({})

            do_HEAD = do_GET

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                path = self.path.split("?")[0]
                rec = {"t": time.time(), "method": "POST", "path": self.path, "model": body.get("model"),
                       "stream": bool(body.get("stream")), "n_messages": len(body.get("messages") or []),
                       "tools": [t.get("name") for t in body.get("tools") or []]}
                api.requests.append(rec)
                if path.endswith("/count_tokens"):
                    return self._json({"input_tokens": _tokens(body)})
                if not path.endswith("/v1/messages"):
                    return self._json({})
                content, stop = api.policy(body)
                rec["reply"] = [c.get("name") or c.get("text") for c in content]
                req = _tokens(body)
                cache_read = min(api._prev_in, req) if rec["tools"] else 0
                api._prev_in = req if rec["tools"] else api._prev_in
                usage = {"input_tokens": 0, "cache_creation_input_tokens": req - cache_read,
                         "cache_read_input_tokens": cache_read, "output_tokens": _tokens(content) + 200}
                msg = {"id": f"msg_mock_{len(api.requests):05d}", "type": "message", "role": "assistant",
                       "model": body.get("model", "mock"), "content": content, "stop_reason": stop,
                       "stop_sequence": None, "usage": usage}
                if not body.get("stream"):
                    return self._json(msg)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def ev(kind, data):
                    self.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode())

                ev("message_start", {"message": {**msg, "content": [], "stop_reason": None,
                                                 "usage": {**usage, "output_tokens": 1}}})
                for i, blk in enumerate(content):
                    if blk["type"] == "text":
                        ev("content_block_start", {"index": i, "content_block": {"type": "text", "text": ""}})
                        ev("content_block_delta", {"index": i, "delta": {"type": "text_delta", "text": blk["text"]}})
                    else:
                        ev("content_block_start", {"index": i, "content_block": {**blk, "input": {}}})
                        ev("content_block_delta", {"index": i, "delta": {"type": "input_json_delta",
                                                                         "partial_json": json.dumps(blk["input"])}})
                    ev("content_block_stop", {"index": i})
                ev("message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None},
                                     "usage": {"output_tokens": usage["output_tokens"]}})
                ev("message_stop", {})
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
