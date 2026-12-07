# Answer key: I3.2 The Model Context Protocol: servers, tools and resources; build a small MCP server

Lesson: [`lessons/I/i3_2_mcp.md`](../../../lessons/I/i3_2_mcp.md)

## Exercise 1 (by hand)

**Solution:**

(a) One message per line, as stdio requires (the `text` of message 5 is shortened here):

```json
{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "me", "version": "0.1"}}}
{"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}, "serverInfo": {"name": "pgdocs", "version": "0.1"}}}
{"jsonrpc": "2.0", "method": "notifications/initialized"}
{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_document", "arguments": {"slug": "sql-vacuum", "max_chars": 500}}}
{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "{\"slug\": \"sql-vacuum\", \"title\": \"VACUUM\", ...}"}], "isError": false}}
{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "drop_table", "arguments": {}}}
{"jsonrpc": "2.0", "id": 3, "error": {"code": -32602, "message": "Unknown tool: drop_table"}}
```

| # | Kind | id |
|---|---|---|
| 1 | request (client → server) | 1 |
| 2 | response | 1 |
| 3 | notification | none |
| 4 | request | 2 |
| 5 | response (a result) | 2 |
| 6 | request | 3 |
| 7 | response (an error) | 3 |

The server's `capabilities` contain only `tools`, so a client must not call `resources/list` on it. Ids are chosen
by the client and must be unique among its requests in flight; any increasing integers are fine.

(b)
- **Unknown tool:** a protocol error (JSON-RPC `-32602`, invalid params). The request cannot be routed; it is a client
  bug (the host offered the model a tool that does not exist, or the model invented one and the host did not catch
  it). The host should handle it, for example by telling the model the tool does not exist, not by passing a raw
  protocol error to the user.
- **The tool's query times out:** an `isError: true` result. The tool exists and ran; it failed in a way the model
  can act on (try again, try another tool, tell the user).
- **Arguments of the wrong type:** either is defensible, with a reason. Classic JSON-RPC says invalid params is
  `-32602`. But a model fills the arguments, and an `isError` result with a clear message lets it correct itself, the
  I1.4 rule. The specification's guidance on input validation has changed between revisions (VERIFY (as of 2026-12)
  which your revision asks for). The answer must say who will read the error and whether they can fix it.
- **A resource URI that does not exist:** a protocol error, MCP's `-32002` (resource not found). Resources are read by
  the application, not the model, so there is no model to correct itself.

(c) Tools: $8 + 12 + 5 + 25 = 50$, so $50 \times 150 = 7{,}500$ tokens of definitions per call. Over 6 calls:
$7{,}500 \times 6 = 45{,}000$ tokens, $45{,}000 \times 1.00 / 10^6 = \$0.045$. With only the first server's 8 tools:
$8 \times 150 \times 6 = 7{,}200$ tokens, \$0.0072. The saving is $45{,}000 - 7{,}200 = 37{,}800$ tokens, \$0.0378
per run (84%), and the model chooses among 8 tools instead of 50.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) all seven messages valid JSON-RPC 2.0, one per line, right fields | 2 |
| (a) kinds and ids right; the notification has no id; responses echo the request's id | 1.5 |
| (a) error response uses `error` with a code and message, not `result` | 0.5 |
| (b) unknown tool and missing resource are protocol errors, with the reason | 1.5 |
| (b) a tool that ran and failed is an `isError` result, with the reason | 1 |
| (b) wrong-type arguments: a choice argued from who reads the error | 1 |
| (c) 45,000 tokens, \$0.045 | 1.5 |
| (c) saving 37,800 tokens, \$0.0378 (84%), and the selection benefit | 1 |

**Likely mistakes:**
- Giving the notification an id, or expecting a response to it.
- Putting the error inside `result` (`{"result": {"error": ...}}`). In JSON-RPC a response has either `result` or
  `error`, never both.
- Reporting a tool's own failure as a protocol error, so the model never sees it and cannot recover.
- Counting the tool definitions once per run instead of once per model call.
- Writing the JSON across several lines. Over stdio each message is one line, so the JSON may not contain raw
  newlines.

## Exercise 2 (code)

**Solution:** [`i3_2_mcp_ex2.py`](i3_2_mcp_ex2.py). One file is both the server (`--serve`) and the test driver.
Three changes to the scratch server:

1. **Lifecycle.** A flag records whether `initialize` has happened. Before it, any request other than `initialize`
   and `ping` gets `-32600` (invalid request); a second `initialize` gets `-32600` too. The order of the checks
   matters. An unknown method is answered with `-32601` *before* the lifecycle check, because the SDK client in
   `auto` mode probes for a newer protocol revision before any handshake and falls back to `initialize` only when it
   gets "method not found". With the checks the other way round, `auto` mode breaks. (The specification does not fix
   the code for "not initialized"; VERIFY (as of 2026-12).)
2. **`list_documents(prefix="")`** with `starts_with(slug, %s)`: parameterized, read-only.
3. **Validation** of `required` keys, unknown keys, types (a JSON boolean is rejected for an integer, because Python's
   `bool` is a subclass of `int`), `minimum` and `maximum`, answered with `-32602`. Rejecting unknown keys is a choice:
   the schemas do not say `additionalProperties: false`, but a strict server catches a model that invents arguments.

```text
== raw client: lifecycle ==
tools/list before initialize -> {'code': -32600, 'message': 'Invalid request: tools/list before initialize'}
ping before initialize -> result {}
initialize -> protocol 2025-11-25; a second initialize -> {'code': -32600, 'message': 'Invalid request: the session is already initialized'}

== raw client: the new tool and validation ==
list_documents(prefix='sql-') -> 6 pages, e.g. {'slug': 'sql-createindex', 'title': 'CREATE INDEX'}
list_documents() -> 34 pages
search_docs({}) -> -32602: Invalid arguments for search_docs: missing required argument 'query'
search_docs({"query": 7}) -> -32602: Invalid arguments for search_docs: query: expected string, got int
search_docs({"query": "vacuum", "k": 0}) -> -32602: Invalid arguments for search_docs: k: 0 is below the minimum 1
search_docs({"query": "vacuum", "k": 11}) -> -32602: Invalid arguments for search_docs: k: 11 is above the maximum 10
search_docs({"query": "vacuum", "k": true}) -> -32602: Invalid arguments for search_docs: k: expected integer, got boolean
get_document({"slug": "sql-vacuum", "format": "html"}) -> -32602: Invalid arguments for get_document: unknown argument 'format'
list_documents({"prefix": null}) -> -32602: Invalid arguments for list_documents: prefix: expected string, got NoneType
valid call -> 2 results; a tool failure is still a result: isError True

== SDK client, both modes ==
mode=auto  : protocol 2025-11-25; tools ['search_docs', 'get_document', 'list_documents']; list_documents('sql-') -> 6 pages
mode=legacy: protocol 2025-11-25; tools ['search_docs', 'get_document', 'list_documents']; list_documents('sql-') -> 6 pages

== done ==
```

A real server would use a JSON Schema library (the `jsonschema` package) or the SDK, which validates against the
Pydantic model built from the signature. Writing the subset by hand is the point of the exercise: it shows what the
SDK does for you.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Requests before `initialize` refused (except `ping`); second `initialize` refused | 2 |
| Unknown methods still answered `-32601` before the lifecycle check, so `auto` mode still works | 1.5 |
| `list_documents` correct, parameterized, documented as a tool definition | 1.5 |
| Validation covers required, unknown keys, types (including the bool-as-int trap), minimum and maximum | 2 |
| Tests drive every new path with the raw client and assert the codes | 2 |
| The SDK client works in both modes against the new server | 1 |

**Likely mistakes:**
- Refusing `ping` before `initialize`: a host may ping to check that the process is alive.
- Lifecycle check before the method check, which breaks `auto` mode's fallback, as above.
- `isinstance(True, int)` is `True` in Python, so `k: true` passes a naive type check.
- Building the `LIKE` or `starts_with` pattern with an f-string instead of a parameter.
- Printing debug output to stdout: the client fails to parse the next message.

## Exercise 3 (think)

**Strong answer:** Write the ticket server in house and consider community servers only for the read-only wiki, after
review. **Transport:** the wiki and the metrics servers are shared, read-only services, so Streamable HTTP inside the
network, behind the company's identity provider; the ticket server too, since it needs per-user identity and audit,
never a stdio process holding a shared token on every laptop. **Identity:** the host authenticates the user (the
specification describes OAuth-based authorization for HTTP servers; VERIFY (as of 2026-12)); the ticket server
receives the user's token and creates tickets *as that user*, so permissions and audit stay in the ticket system.
The model never supplies the user's identity. **Credentials:** wiki, read-only scoped to public spaces; metrics,
read-only, aggregated metrics only, no raw customer data, with rate limits; tickets, create and read in the user's
own projects, no delete. **Community servers:** read the code, pin an exact version and its hash, run it in a
container with no network access beyond its target, pin the tool definitions (the lab's definitions hash) and alert
when they change, and treat its descriptions and results as untrusted input. **Logging:** every `tools/call` with
user, tool, arguments (secrets redacted), result size, latency and errors, tied to the host's trace id.
**Confirmation:** `create_ticket` shows the user the ticket before it is filed, because it pages humans; reads need
none. Also limit which tools are offered per task, so the model does not see the ticket tool when it is only
answering a docs question.

**Weak answer:** "Install the three community servers from the registry with stdio and give them an admin API token
from a shared `.env`, because MCP standardizes the integration and they are popular." No review, a shared
over-privileged credential on every machine, no per-user identity or audit, no confirmation on a write, and no
awareness that a server's descriptions go into the prompt.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| A decision per server with the reason (ownership, write access, data sensitivity) | 2 |
| Transport per server, with why shared services use HTTP | 1.5 |
| User identity flows from the host's authentication, not from the model; per-user audit | 2 |
| Least-privilege credentials named per server | 1.5 |
| Review and pinning of third-party servers; descriptions and results untrusted | 1.5 |
| Logging and the confirmation step on the write tool | 1.5 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: exercise 1 (a) and (b), I3.2 (messages and
errors); exercise 1 (c), I3.2 and I1.4 (definitions on every call); exercise 2, I3.2 and I1.3 (schemas); exercise 3,
I3.2 (transports and trust) and I4.2 (least privilege, injection).
