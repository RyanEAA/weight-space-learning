"""The weight harness as an MCP server (stdio), for the ``claude-cli`` backend.

Claude Code (``claude -p``) talks to this process over stdin/stdout using the Model
Context Protocol and sees exactly the tools of ``wsl.llm.tools`` (same names, same JSON
schemas as the Messages-API backend). The server owns the editing session: it loads the
pickled ``EditSession`` written by ``wsl.llm.cli_backend``, executes every tool call
through ``EditSession.dispatch`` (which enforces the forward-pass budget, the tool-call
cap, shape checks and the no-test-set rule), appends each call to an append-only JSONL
log, and re-pickles the session after every call so that the orchestrator can read the
final working model when ``claude`` exits.

    python -m wsl.llm.mcp_server --state <session.pkl> --log <tool_log.jsonl>

Nothing here can run code, read files or reach the network on the model's behalf: the
only operations are the tool methods of EditSession.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from typing import Any, Dict

import anyio

from .tools import EditSession, tool_specs

SERVER_NAME = "wsl"


def load_session(path: str) -> EditSession:
    with open(path, "rb") as f:
        return pickle.load(f)


def save_session(session: EditSession, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(session, f)
    os.replace(tmp, path)


def serve(state_path: str, log_path: str, with_forward: bool, with_blend: bool, with_sandbox: bool = False) -> None:
    import mcp.types as types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    session = load_session(state_path)
    session.sandbox_enabled = bool(with_sandbox)
    specs = tool_specs(with_forward=with_forward, with_blend=with_blend, layers=session.layers, with_sandbox=with_sandbox)
    if hasattr(session, "extra_tool_specs"):
        specs = specs + session.extra_tool_specs()
    tools = [types.Tool(name=s["name"], description=s["description"], inputSchema=s["input_schema"]) for s in specs]
    names = {s["name"] for s in specs}
    server = Server(SERVER_NAME)

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx, params):
        name = params.name
        args: Dict[str, Any] = dict(params.arguments or {})
        t0 = time.time()
        if name not in names:
            text, err = json.dumps({"error": f"unknown tool '{name}'"}), True
            session.tool_calls += 1
        elif session.done:
            text, err = json.dumps({"error": "episode already ended (submit was called)"}), True
        else:
            text, err = session.dispatch(name, args)
        save_session(session, state_path)
        with open(log_path, "a") as f:
            f.write(json.dumps({"t": t0, "kind": "tool_call", "name": name, "input": args, "error": err,
                                "result": text if len(text) < 200000 else text[:200000] + "...[truncated in log]", "result_chars": len(text),
                                "dt": round(time.time() - t0, 4)}, default=str) + "\n")
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], isError=bool(err))

    server.add_request_handler("tools/list", types.PaginatedRequestParams, on_list_tools)
    server.add_request_handler("tools/call", types.CallToolRequestParams, on_call_tool)

    async def main():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", required=True, help="pickled EditSession (read, then rewritten after every call)")
    ap.add_argument("--log", required=True, help="append-only JSONL log of every tool call")
    ap.add_argument("--no-forward", action="store_true", help="hide the forward_pass tool (condition C1)")
    ap.add_argument("--no-blend", action="store_true", help="hide the blend_weights tool")
    ap.add_argument("--sandbox", action="store_true", help="expose run_python (numpy sandbox over the weight arrays)")
    a = ap.parse_args(argv)
    serve(a.state, a.log, with_forward=not a.no_forward, with_blend=not a.no_blend, with_sandbox=a.sandbox)


if __name__ == "__main__":
    cli()
