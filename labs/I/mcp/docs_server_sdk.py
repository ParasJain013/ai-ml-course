"""The same MCP server as docs_server_scratch.py, written with the official Python SDK (mcp 2.x, MCPServer).

    uv run python labs/I/mcp/docs_server_sdk.py                 # stdio (a client starts it as a subprocess)
    uv run python labs/I/mcp/docs_server_sdk.py --http 8765     # Streamable HTTP on http://127.0.0.1:8765/mcp

The SDK reads each function's type hints and docstring to build the tool's name, description and input schema,
validates the arguments, frames the JSON-RPC messages and answers initialize, ping and the list methods.
VERIFY (as of 2026-12): mcp 2.x renamed FastMCP to MCPServer (mcp.server.mcpserver); check the SDK docs.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import psycopg
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resources import FunctionResource
from pydantic import Field

DSN = os.environ.get("PG_DOCS_DSN", "postgresql://docs_reader:docs@127.0.0.1:5433/postgres")  # read-only role
OR_QUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '))"  # I2.2
server = MCPServer("pgdocs-sdk", version="0.1.0", log_level="WARNING",
                   instructions="Search the PostgreSQL 18 docs with search_docs; read a page with get_document.")


def document_text(slug: str) -> tuple[str, str] | None:
    with psycopg.connect(DSN) as con:
        return con.execute("SELECT d.title, string_agg(c.text, E'\\n' ORDER BY c.ordinal) FROM rag.documents d "
                           "JOIN rag.chunks c ON c.document_id = d.id WHERE d.slug = %s GROUP BY d.title",
                           [slug]).fetchone()


@server.tool()
def search_docs(query: str, k: int = Field(default=5, ge=1, le=10)) -> dict[str, Any]:
    """Full-text search of the PostgreSQL 18 documentation. Returns the best-matching passages with their document
    slug and section heading."""
    with psycopg.connect(DSN) as con:
        rows = con.execute(f"SELECT d.slug, c.heading_path, c.text FROM rag.chunks c JOIN rag.documents d ON "
                           f"d.id = c.document_id, {OR_QUERY} q WHERE c.tsv @@ q "
                           f"ORDER BY ts_rank(c.tsv, q) DESC, c.id LIMIT %(k)s", {"q": query, "k": k}).fetchall()
    return {"results": [{"slug": s, "heading": h, "passage": " ".join(t.split())[:400]} for s, h, t in rows]}


@server.tool()
def get_document(slug: str, max_chars: int = 3000) -> dict[str, Any]:
    """The text of one documentation page by its slug (for example 'sql-vacuum'), cut at max_chars."""
    row = document_text(slug)
    if row is None:
        # ToolError: an anticipated failure, sent to the model with this message. Any other exception reaches the
        # client only as "Error executing tool get_document", so internal details never leak.
        raise ToolError(f"no document with slug {slug!r}")
    return {"slug": slug, "title": row[0], "text": row[1][:max_chars], "truncated": len(row[1]) > max_chars}


def add_document_resources() -> None:
    """One resource per page, read lazily: listing them costs one query, reading one costs one more."""
    with psycopg.connect(DSN) as con:
        docs = con.execute("SELECT slug, title FROM rag.documents ORDER BY slug").fetchall()
    for slug, title in docs:
        server.add_resource(FunctionResource(uri=f"pgdocs://{slug}", name=slug, title=title, mime_type="text/plain",
                                             fn=lambda s=slug: document_text(s)[1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", type=int, default=0, help="serve Streamable HTTP on this port instead of stdio")
    a = ap.parse_args()
    add_document_resources()
    if a.http:
        server.run("streamable-http", host="127.0.0.1", port=a.http)  # bound to localhost only; no auth here
    else:
        server.run()
