# %% [markdown]
# # I4.5 exercise 2 — solution: guardrail spans, latency of real model calls, and a PII test over the obs store
# Run: docker compose -f labs/I/docker-compose.yml up -d     (Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python answers/lessons/I/i4_5_observability_ex2.py   (CPU, ~1.5 min: it runs the lab quietly first,
#      which rebuilds the obs schema; no new model calls after the lab's own)
# The lab is executed with runpy and its printed output discarded; the new code is below.

# %%
from __future__ import annotations

import contextlib
import io
import os
import re
import runpy
import sys
import time
from pathlib import Path
from typing import Any

import psycopg

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]


def run_lab(rel: str) -> dict:
    """Execute a lab and return its globals; its prints go to /dev/null (a text stream that supports reconfigure)."""
    sink = io.TextIOWrapper(open(os.devnull, "wb"), encoding="utf-8")
    with contextlib.redirect_stdout(sink):
        return runpy.run_path(str(ROOT / rel), run_name="lab")


lab = run_lab("labs/I/i4_5_observability.py")
G = lab["traced_answer"].__globals__
conn, TRACER, export, redact, parse_answer = G["conn"], G["TRACER"], G["export"], G["redact"], G["parse_answer"]
print("lab executed: obs.spans, obs.payloads, obs.evals and obs.feedback are filled")

# %%
# (a) One child span per guardrail check, with its decision as an attribute. The lab's request traces are already
# written, so the checks run here in an audit trace per answered request: the same spans you would put under
# guardrails.output (and an input-side span) inside the request trace in your own pipeline.
MAX_CHARS, MIN_LATIN = 1000, 0.6


def check_length(text: str) -> str:
    return "Block" if len(text) > MAX_CHARS else "Allow"


def check_language(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    return "Block" if sum(c.isascii() for c in letters) / max(len(letters), 1) < MIN_LATIN else "Allow"


def check_pii(text: str) -> str:
    return "Transform" if redact(text)[1] else "Allow"


def check_grounded(text: str) -> str:
    a = parse_answer(text)
    ok = a["refused"] or (bool(a["sentences"]) and all(s["citations"] for s in a["sentences"]))
    return "Allow" if ok else "Block"


INPUT = {"length": check_length, "language": check_language, "pii": check_pii}
OUTPUT = {"grounded": check_grounded, "pii": check_pii}
start = len(TRACER.finished)
for tid, r in G["RESULTS"].items():
    with TRACER.span("guardrails.audit", trace_key=tid, **{"audit.of_trace": tid}):
        for side, checks, text in (("input", INPUT, r["g"]["question"]), ("output", OUTPUT, r["answer"])):
            for name, fn in checks.items():
                with TRACER.span(f"guardrail.{side}.{name}") as s:
                    t = time.perf_counter()
                    decision = fn(text)
                    s.set(**{"guardrail.decision": decision, "guardrail.ms": round(1000 * (time.perf_counter() - t),
                                                                                   3)})
export(TRACER.finished[start:])
BLOCK_RATE_SQL = """
    SELECT name, count(*) AS n,
           count(*) FILTER (WHERE attributes->>'guardrail.decision' = 'Block') AS blocked,
           count(*) FILTER (WHERE attributes->>'guardrail.decision' = 'Transform') AS transformed,
           round(100.0 * count(*) FILTER (WHERE attributes->>'guardrail.decision' = 'Block') / count(*), 1)
               AS block_pct
    FROM obs.spans WHERE name LIKE 'guardrail.%%' GROUP BY name ORDER BY name"""
print("\n(a) block rate per guardrail check, from the spans")
print("   check | n | blocked | transformed | block %")
for row in conn.execute(BLOCK_RATE_SQL):
    print("   " + " | ".join(str(x) for x in row))

# %%
# (b) Latency of the model span for real calls only: cache hits (replayed, 0 ms) excluded.
LAT_SQL = """
    SELECT (attributes->>'llm.cache_hit')::boolean AS cache_hit, count(*) AS n,
           round(percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM end_ts - start_ts) * 1000)::numeric,
                 1) AS p50_ms,
           round(percentile_cont(0.95) WITHIN GROUP (ORDER BY extract(epoch FROM end_ts - start_ts) * 1000)::numeric,
                 1) AS p95_ms
    FROM obs.spans WHERE name LIKE 'chat %%' AND status = 'OK' GROUP BY 1 ORDER BY 1"""
print("\n(b) model-span latency split by cache_hit (varies run to run)")
for hit, n, p50, p95 in conn.execute(LAT_SQL):
    print(f"~  cache_hit={hit!s:5s} n={n:2d} p50 {p50:9.1f} ms  p95 {p95:9.1f} ms")

# %%
# (c) A test that fails if PII reaches span attributes or redacted payloads. Run it on the store, then prove it can
# fail by planting one violation inside a transaction that is rolled back.
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])")
PHONE = re.compile(r"(?<![\w-])\+\d{1,3}[ -]?\d{2,5}(?:[ -]\d{2,5}){1,3}(?![\w-])")


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        total += d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2)
    return total % 10 == 0


def pii_findings(c: Any) -> list[tuple[str, str]]:
    texts = [("span", t) for (t,) in c.execute("SELECT attributes::text FROM obs.spans")]
    texts += [("payload", t) for (t,) in c.execute("SELECT body FROM obs.payloads WHERE NOT full_text")]
    texts += [("feedback", t) for (t,) in c.execute("SELECT comment FROM obs.feedback")]
    out = []
    for where, t in texts:
        out += [(where, m.group()) for m in EMAIL.finditer(t)]
        out += [(where, m.group()) for m in CARD.finditer(t) if luhn_ok(re.sub(r"\D", "", m.group()))]
        out += [(where, m.group()) for m in PHONE.finditer(t)]
    return out


def test_no_pii_in_obs(c: Any) -> None:
    found = pii_findings(c)
    assert not found, f"PII in the observability store: {found[:3]}"


print("\n(c) PII test over obs.spans attributes, redacted payloads and feedback comments")
test_no_pii_in_obs(conn)
n = conn.execute("SELECT (SELECT count(*) FROM obs.spans) + (SELECT count(*) FROM obs.payloads WHERE NOT full_text) "
                 "+ (SELECT count(*) FROM obs.feedback)").fetchone()[0]
print(f"  test_no_pii_in_obs on {n} rows: passed")
with conn.transaction() as tx:
    conn.execute("INSERT INTO obs.spans VALUES ('bad', 'bad', NULL, 'oops', now(), now(), 'OK', "
                 "'{\"user.email\": \"asha.k@example.com\", \"card\": \"4539 1488 0343 6467\"}'::jsonb)")
    try:
        test_no_pii_in_obs(conn)
        print("  planted violation NOT caught: the test is broken")
    except AssertionError as e:
        print(f"  planted violation caught: {str(e)[:110]}")
    raise psycopg.Rollback(tx)  # leave the store as it was
left = conn.execute("SELECT count(*) FROM obs.spans WHERE name = 'oops'").fetchone()[0]
print(f"  rows named 'oops' after rollback: {left}")
