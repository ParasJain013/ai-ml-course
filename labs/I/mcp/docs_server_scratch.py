"""An MCP server from scratch: JSON-RPC 2.0 over stdio, no SDK. Used by labs/I/i3_2_mcp.py.

It serves the PostgreSQL documentation that labs/I/i2_3_rag_pipeline.py loaded into rag.chunks: two tools
(search_docs, get_document) and one resource per document. Run it by hand to talk to it yourself:

    uv run python labs/I/mcp/docs_server_scratch.py

then paste one JSON message per line (the lesson shows the handshake). stdout carries protocol messages only;
every log line goes to stderr, because one stray print() on stdout corrupts the stream.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import psycopg

SUPPORTED = ["2025-11-25", "2025-06-18", "2025-03-26"]  # handshake-era revisions this server speaks, newest first
DSN = os.environ.get("PG_DOCS_DSN", "postgresql://docs_reader:docs@127.0.0.1:5433/postgres")  # read-only role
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
                                                      "max_chars": {"type": "integer", "default": 3000}},
                     "required": ["slug"]}},
]
OR_QUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '))"  # I2.2


def log(*parts: Any) -> None:
    print("[scratch-server]", *parts, file=sys.stderr, flush=True)


def search_docs(query: str, k: int = 5) -> dict[str, Any]:
    with psycopg.connect(DSN) as con:
        rows = con.execute(f"SELECT d.slug, c.heading_path, c.text FROM rag.chunks c JOIN rag.documents d ON "
                           f"d.id = c.document_id, {OR_QUERY} q WHERE c.tsv @@ q "
                           f"ORDER BY ts_rank(c.tsv, q) DESC, c.id LIMIT %(k)s", {"q": query, "k": k}).fetchall()
    return {"results": [{"slug": s, "heading": h, "passage": " ".join(t.split())[:400]} for s, h, t in rows]}


def document_text(slug: str) -> tuple[str, str] | None:
    with psycopg.connect(DSN) as con:
        row = con.execute("SELECT d.title, string_agg(c.text, E'\\n' ORDER BY c.ordinal) FROM rag.documents d "
                          "JOIN rag.chunks c ON c.document_id = d.id WHERE d.slug = %s GROUP BY d.title",
                          [slug]).fetchone()
    return row


def get_document(slug: str, max_chars: int = 3000) -> dict[str, Any]:
    row = document_text(slug)
    if row is None:
        raise ValueError(f"no document with slug {slug!r}")
    return {"slug": slug, "title": row[0], "text": row[1][:max_chars], "truncated": len(row[1]) > max_chars}


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def handle(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """One request -> its result, or RpcError. Codes are JSON-RPC 2.0's plus MCP's -32002 (resource not found)."""
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {"protocolVersion": asked if asked in SUPPORTED else SUPPORTED[0],
                "capabilities": {"tools": {"listChanged": False}, "resources": {}},
                "serverInfo": {"name": "pgdocs-scratch", "version": "0.1.0"},
                "instructions": "Search the PostgreSQL 18 docs with search_docs; read a page with get_document."}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        fns = {"search_docs": search_docs, "get_document": get_document}
        if name not in fns:
            raise RpcError(-32602, f"Unknown tool: {name}")
        try:  # a failure inside the tool is a result the model can read, not a protocol error
            out = fns[name](**args)
            return {"content": [{"type": "text", "text": json.dumps(out)}], "structuredContent": out, "isError": False}
        except (TypeError, ValueError, psycopg.Error) as e:
            return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
    if method == "resources/list":
        with psycopg.connect(DSN) as con:
            docs = con.execute("SELECT slug, title FROM rag.documents ORDER BY slug").fetchall()
        return {"resources": [{"uri": f"pgdocs://{s}", "name": s, "title": t, "mimeType": "text/plain"} for s, t in docs]}
    if method == "resources/read":
        uri = str(params.get("uri", ""))
        row = document_text(uri.removeprefix("pgdocs://")) if uri.startswith("pgdocs://") else None
        if row is None:
            raise RpcError(-32002, f"Resource not found: {uri}")
        return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": row[1]}]}
    raise RpcError(-32601, f"Method not found: {method}")


def send(message: dict[str, Any]) -> None:
    sys.stdout.buffer.write(json.dumps(message).encode("utf-8") + b"\n")  # one message per line, no embedded newlines
    sys.stdout.buffer.flush()


def main() -> None:
    log("ready; reading JSON-RPC messages from stdin")
    for raw in sys.stdin.buffer:  # newline-delimited JSON, UTF-8
        if not raw.strip():
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as e:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {e}"}})
            continue
        method, params, msg_id = msg.get("method"), msg.get("params") or {}, msg.get("id")
        if method is None:
            continue  # a response to a request we never sent; this server sends none
        if msg_id is None:  # a notification: never answered
            log(f"notification {method}")
            continue
        log(f"request {msg_id}: {method}")
        try:
            send({"jsonrpc": "2.0", "id": msg_id, "result": handle(method, params)})
        except RpcError as e:
            send({"jsonrpc": "2.0", "id": msg_id, "error": {"code": e.code, "message": e.message}})


if __name__ == "__main__":
    main()
