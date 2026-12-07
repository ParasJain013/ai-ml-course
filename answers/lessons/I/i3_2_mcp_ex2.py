# %% [markdown]
# # I3.2 exercise 2 — solution: the scratch MCP server with lifecycle rules, a third tool and schema validation
# Run: uv run python answers/lessons/I/i3_2_mcp_ex2.py   (Postgres running with I2.3's docs loaded; ~10 s)
# The same file is the server (`--serve`, started as a subprocess) and the test driver (no arguments).

# %%
from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psycopg

SUPPORTED = ["2025-11-25", "2025-06-18", "2025-03-26"]
DSN = os.environ.get("PG_DOCS_DSN", "postgresql://docs_reader:docs@127.0.0.1:5433/postgres")
OR_QUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '))"
TOOLS = [
    {"name": "search_docs",
     "description": "Full-text search of the PostgreSQL 18 documentation. Returns the best-matching passages with "
                    "their document slug and section heading.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"},
                                                      "k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 10}},
                     "required": ["query"]}},
    {"name": "get_document",
     "description": "The text of one documentation page by its slug (for example 'sql-vacuum'), cut at max_chars.",
     "inputSchema": {"type": "object", "properties": {"slug": {"type": "string"},
                                                      "max_chars": {"type": "integer", "default": 3000, "minimum": 1}},
                     "required": ["slug"]}},
    {"name": "list_documents",
     "description": "Slugs and titles of the documentation pages whose slug starts with prefix (all pages if empty).",
     "inputSchema": {"type": "object", "properties": {"prefix": {"type": "string", "default": ""}}, "required": []}},
]
METHODS = {"initialize", "ping", "tools/list", "tools/call", "resources/list", "resources/read"}
JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


# %%
# The server: the lab's scratch server plus (i) lifecycle rules, (ii) list_documents, (iii) argument validation.
class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def validate(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """The subset of JSON Schema the tools use: required keys, no unknown keys, types, minimum and maximum."""
    problems = [f"missing required argument {k!r}" for k in schema.get("required", []) if k not in args]
    for key, value in args.items():
        spec = schema["properties"].get(key)
        if spec is None:
            problems.append(f"unknown argument {key!r}")
            continue
        want = JSON_TYPES[spec["type"]]
        if isinstance(value, bool) and spec["type"] in ("integer", "number"):  # bool is an int subclass in Python
            problems.append(f"{key}: expected {spec['type']}, got boolean")
        elif not isinstance(value, want):
            problems.append(f"{key}: expected {spec['type']}, got {type(value).__name__}")
        elif "minimum" in spec and value < spec["minimum"]:
            problems.append(f"{key}: {value} is below the minimum {spec['minimum']}")
        elif "maximum" in spec and value > spec["maximum"]:
            problems.append(f"{key}: {value} is above the maximum {spec['maximum']}")
    return problems


def search_docs(query: str, k: int = 5) -> dict[str, Any]:
    with psycopg.connect(DSN) as con:
        rows = con.execute(f"SELECT d.slug, c.heading_path, c.text FROM rag.chunks c JOIN rag.documents d ON "
                           f"d.id = c.document_id, {OR_QUERY} q WHERE c.tsv @@ q "
                           f"ORDER BY ts_rank(c.tsv, q) DESC, c.id LIMIT %(k)s", {"q": query, "k": k}).fetchall()
    return {"results": [{"slug": s, "heading": h, "passage": " ".join(t.split())[:400]} for s, h, t in rows]}


def document_text(slug: str) -> tuple[str, str] | None:
    with psycopg.connect(DSN) as con:
        return con.execute("SELECT d.title, string_agg(c.text, E'\\n' ORDER BY c.ordinal) FROM rag.documents d "
                           "JOIN rag.chunks c ON c.document_id = d.id WHERE d.slug = %s GROUP BY d.title",
                           [slug]).fetchone()


def get_document(slug: str, max_chars: int = 3000) -> dict[str, Any]:
    row = document_text(slug)
    if row is None:
        raise ValueError(f"no document with slug {slug!r}")
    return {"slug": slug, "title": row[0], "text": row[1][:max_chars], "truncated": len(row[1]) > max_chars}


def list_documents(prefix: str = "") -> dict[str, Any]:
    with psycopg.connect(DSN) as con:
        rows = con.execute("SELECT slug, title FROM rag.documents WHERE starts_with(slug, %s) ORDER BY slug",
                           [prefix]).fetchall()
    return {"documents": [{"slug": s, "title": t} for s, t in rows]}


FNS = {"search_docs": search_docs, "get_document": get_document, "list_documents": list_documents}
STATE = {"initialized": False}


def handle(method: str, params: dict[str, Any]) -> dict[str, Any]:
    # Unknown methods first: a client that probes for a newer protocol revision before initialize must get
    # "method not found" (-32601), or it cannot fall back to the handshake.
    if method not in METHODS:
        raise RpcError(-32601, f"Method not found: {method}")
    if method == "initialize":
        if STATE["initialized"]:
            raise RpcError(-32600, "Invalid request: the session is already initialized")
        STATE["initialized"] = True
        asked = params.get("protocolVersion")
        return {"protocolVersion": asked if asked in SUPPORTED else SUPPORTED[0],
                "capabilities": {"tools": {"listChanged": False}, "resources": {}},
                "serverInfo": {"name": "pgdocs-ex2", "version": "0.2.0"}}
    if method == "ping":
        return {}
    if not STATE["initialized"]:
        raise RpcError(-32600, f"Invalid request: {method} before initialize")
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        tool = next((t for t in TOOLS if t["name"] == name), None)
        if tool is None:
            raise RpcError(-32602, f"Unknown tool: {name}")
        problems = validate(tool["inputSchema"], args)
        if problems:
            raise RpcError(-32602, f"Invalid arguments for {name}: " + "; ".join(problems))
        try:
            out = FNS[name](**args)
            return {"content": [{"type": "text", "text": json.dumps(out)}], "structuredContent": out, "isError": False}
        except (ValueError, psycopg.Error) as e:
            return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
    if method == "resources/list":
        return {"resources": [{"uri": f"pgdocs://{d['slug']}", "name": d["slug"], "title": d["title"],
                               "mimeType": "text/plain"} for d in list_documents()["documents"]]}
    uri = str(params.get("uri", ""))  # resources/read
    row = document_text(uri.removeprefix("pgdocs://")) if uri.startswith("pgdocs://") else None
    if row is None:
        raise RpcError(-32002, f"Resource not found: {uri}")
    return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": row[1]}]}


def serve() -> None:
    def send(message: dict[str, Any]) -> None:
        sys.stdout.buffer.write(json.dumps(message).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()

    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as e:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {e}"}})
            continue
        method, msg_id = msg.get("method"), msg.get("id")
        if method is None or msg_id is None:  # a stray response, or a notification: never answered
            print(f"[ex2-server] notification {method}", file=sys.stderr, flush=True)
            continue
        try:
            send({"jsonrpc": "2.0", "id": msg_id, "result": handle(method, msg.get("params") or {})})
        except RpcError as e:
            send({"jsonrpc": "2.0", "id": msg_id, "error": {"code": e.code, "message": e.message}})


# %%
# The test driver: the lab's raw StdioRpc client (copied from labs/I/i3_2_mcp.py), then the SDK client in both modes.
class StdioRpc:
    def __init__(self, cmd: list[str], log_path: Path) -> None:
        self.log = log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.inbox: queue.Queue[dict[str, Any]] = queue.Queue()
        self.next_id = 1
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:  # type: ignore[union-attr]
            self.inbox.put(json.loads(line))

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        msg_id, self.next_id = self.next_id, self.next_id + 1
        msg = {"jsonrpc": "2.0", "id": msg_id, "method": method, **({"params": params} if params else {})}
        self.proc.stdin.write(json.dumps(msg).encode("utf-8") + b"\n")  # type: ignore[union-attr]
        self.proc.stdin.flush()  # type: ignore[union-attr]
        reply = self.inbox.get(timeout=15)
        assert reply["id"] == msg_id
        return reply

    def notify(self, method: str) -> None:
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}).encode() + b"\n")  # type: ignore[union-attr]
        self.proc.stdin.flush()  # type: ignore[union-attr]

    def close(self) -> None:
        self.proc.stdin.close()  # type: ignore[union-attr]
        self.proc.wait(timeout=10)
        self.log.close()


def call(rpc: StdioRpc, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return rpc.request("tools/call", {"name": name, "arguments": args})


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()
    out = Path(__file__).resolve().parents[3] / "outputs" / "i3_2"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--serve"]
    print("\n== raw client: lifecycle ==")
    rpc = StdioRpc(cmd, out / "ex2_server.stderr.log")
    early = rpc.request("tools/list")
    assert early["error"]["code"] == -32600, early
    print(f"tools/list before initialize -> {early['error']}")
    assert "result" in rpc.request("ping")
    print("ping before initialize -> result {}")
    init = rpc.request("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                      "clientInfo": {"name": "ex2", "version": "0"}})
    rpc.notify("notifications/initialized")
    again = rpc.request("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                       "clientInfo": {"name": "ex2", "version": "0"}})
    assert again["error"]["code"] == -32600
    print(f"initialize -> protocol {init['result']['protocolVersion']}; a second initialize -> {again['error']}")
    print("\n== raw client: the new tool and validation ==")
    names = [t["name"] for t in rpc.request("tools/list")["result"]["tools"]]
    assert names == ["search_docs", "get_document", "list_documents"]
    docs = call(rpc, "list_documents", {"prefix": "sql-"})["result"]["structuredContent"]["documents"]
    assert docs and all(d["slug"].startswith("sql-") for d in docs)
    print(f"list_documents(prefix='sql-') -> {len(docs)} pages, e.g. {docs[0]}")
    n_all = len(call(rpc, "list_documents", {})["result"]["structuredContent"]["documents"])
    assert n_all == 34
    print(f"list_documents() -> {n_all} pages")
    cases = [("search_docs", {}), ("search_docs", {"query": 7}), ("search_docs", {"query": "vacuum", "k": 0}),
             ("search_docs", {"query": "vacuum", "k": 11}), ("search_docs", {"query": "vacuum", "k": True}),
             ("get_document", {"slug": "sql-vacuum", "format": "html"}), ("list_documents", {"prefix": None})]
    for name, args in cases:
        r = call(rpc, name, args)
        assert r["error"]["code"] == -32602, (name, args, r)
        print(f"{name}({json.dumps(args)}) -> {r['error']['code']}: {r['error']['message']}")
    ok = call(rpc, "search_docs", {"query": "vacuum", "k": 2})["result"]
    bad = call(rpc, "get_document", {"slug": "no-such-page"})["result"]
    assert not ok["isError"] and len(ok["structuredContent"]["results"]) == 2 and bad["isError"]
    print(f"valid call -> 2 results; a tool failure is still a result: isError {bad['isError']}")
    rpc.close()

    print("\n== SDK client, both modes ==")
    from mcp import Client, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def with_sdk(mode: str) -> tuple[str, list[str], int]:
        params = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).resolve()), "--serve"],
                                       env={"PG_DOCS_DSN": DSN})
        with (out / f"ex2_sdk_{mode}.stderr.log").open("w", encoding="utf-8") as err:
            async with Client(stdio_client(params, errlog=err), mode=mode) as c:
                tools = [t.name for t in (await c.list_tools()).tools]
                r = await c.call_tool("list_documents", {"prefix": "sql-"})
                return c.protocol_version, tools, len(r.structured_content["documents"])

    for mode in ("auto", "legacy"):
        version, tools, n_sql = asyncio.run(with_sdk(mode))
        assert n_sql == len(docs)
        print(f"mode={mode:6s}: protocol {version}; tools {tools}; list_documents('sql-') -> {n_sql} pages")
    print("\n== done ==")
    print(f"~ elapsed: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    serve() if "--serve" in sys.argv else main()
