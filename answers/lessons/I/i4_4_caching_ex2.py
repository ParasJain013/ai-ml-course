# %% [markdown]
# # I4.4 exercise 2 — solution: more near-misses and paraphrases, and a second-stage check on semantic hits
# Run: docker compose -f labs/I/docker-compose.yml up -d     (Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i4_5_observability.py   (first, if obs.spans is empty: the lab reads its traces)
#      uv run python answers/lessons/I/i4_4_caching_ex2.py   (CPU, ~1 min; no new model calls)
# The lab is executed with runpy and its printed output discarded; the new code is below.

# %%
from __future__ import annotations

import contextlib
import io
import os
import re
import runpy
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]


def run_lab(rel: str) -> dict:
    """Execute a lab and return its globals; its prints go to /dev/null (a text stream that supports reconfigure)."""
    sink = io.TextIOWrapper(open(os.devnull, "wb"), encoding="utf-8")
    with contextlib.redirect_stdout(sink):
        return runpy.run_path(str(ROOT / rel), run_name="lab")


lab = run_lab("labs/I/i4_4_caching.py")
pair_cosines, PARAPHRASES, NEAR_MISSES = lab["pair_cosines"], lab["PARAPHRASES"], lab["NEAR_MISSES"]
print("lab executed: the embedder and the two test sets are available")

# %%
# (a) Ten new near-misses in categories the lab's set lacks (negation, units, versions, quantifiers, direction), and
# ten new paraphrases.
MY_NEAR = [
    ("Can I drop a column that is used in a view?", "Can't I drop a column that is used in a view?"),
    ("Should autovacuum be turned on?", "Should autovacuum be turned off?"),
    ("Is the default work_mem 4 MB?", "Is the default work_mem 4 GB?"),
    ("Is shared_buffers measured in kB?", "Is shared_buffers measured in pages?"),
    ("What is new in PostgreSQL 16?", "What is new in PostgreSQL 17?"),
    ("Is MERGE supported in PostgreSQL 15?", "Is MERGE supported in PostgreSQL 14?"),
    ("How do I delete all rows from a table?", "How do I delete some rows from a table?"),
    ("Does a unique index allow one NULL?", "Does a unique index allow many NULLs?"),
    ("How do I convert a timestamp to a date?", "How do I convert a date to a timestamp?"),
    ("How do I copy data from a file into a table?", "How do I copy data from a table into a file?"),
]
MY_PARA = [
    ("How do I see the query plan?", "How can I view the execution plan of a query?"),
    ("How do I drop a database?", "What is the command to delete a database?"),
    ("What does VACUUM do?", "What is the purpose of running VACUUM?"),
    ("How do I rename a table?", "What is the syntax to give a table a new name?"),
    ("How do I add a NOT NULL constraint to a column?", "How can I make an existing column NOT NULL?"),
    ("How do I create a read-only user?", "How can I set up a user who can only read data?"),
    ("How do I import a CSV file into a table?", "How can I load CSV data into a table?"),
    ("How do I check the PostgreSQL version?", "Which query tells me what version of PostgreSQL is running?"),
    ("How do I kill a running query?", "How can I cancel a query that is still running?"),
    ("What is a CTE?", "What is a common table expression?"),
]
PARA, NEAR = PARAPHRASES + MY_PARA, NEAR_MISSES + MY_NEAR
s_para, s_near = pair_cosines(PARA), pair_cosines(NEAR)
s_my_near = pair_cosines(MY_NEAR)
print(f"\n(a) {len(PARA)} paraphrases and {len(NEAR)} near-misses (lab's 30 + my 10 each)")
print(f"  my near-misses: cosine min {s_my_near.min():.3f}, median {np.median(s_my_near):.3f}, "
      f"max {s_my_near.max():.3f}")
for s, (a, b) in sorted(zip(s_my_near, MY_NEAR), reverse=True)[:4]:
    print(f"    {s:.3f}  {a!r} ~ {b!r}")
for t in (0.80, 0.85, 0.90, 0.95):
    print(f"  threshold {t:.2f}: paraphrase hit rate {(s_para >= t).mean():.0%}, "
          f"near-miss wrong-answer rate {(s_near >= t).mean():.0%}")

# %%
# (b) A second stage on every candidate hit: the "critical tokens" of the two questions must be identical. Critical
# tokens are anything with a digit or an underscore (ids, settings, versions, error codes), all-caps words (SQL
# keywords, units), and polarity words (enable/disable, add/remove, not, all/some, ...).
POLARITY = {"enable", "disable", "on", "off", "add", "remove", "create", "drop", "grant", "revoke", "start", "stop",
            "not", "can't", "cannot", "never", "no", "all", "some", "one", "many", "min",
            "max", "maximum", "minimum", "strictest", "default", "plain", "nullable"}


def critical(q: str) -> set[str]:
    words = re.findall(r"[A-Za-z0-9_']+", q)
    out = {w.lower() for w in words if re.search(r"[\d_]", w) or (w.isupper() and len(w) >= 2)}
    return out | {w.lower() for w in words if w.lower() in POLARITY}


def same_critical(a: str, b: str) -> bool:
    return critical(a) == critical(b)


TAU = 0.85
print(f"\n(b) second-stage check on candidate hits at threshold {TAU}")
for name, use_check in (("cosine only", False), ("cosine + critical tokens", True)):
    para_hits = [(s >= TAU) and (not use_check or same_critical(a, b)) for s, (a, b) in zip(s_para, PARA)]
    near_hits = [(s >= TAU) and (not use_check or same_critical(a, b)) for s, (a, b) in zip(s_near, NEAR)]
    print(f"  {name:26s} paraphrase hit rate {np.mean(para_hits):.0%} ({sum(para_hits)}/{len(PARA)}), "
          f"near-miss wrong-answer rate {np.mean(near_hits):.0%} ({sum(near_hits)}/{len(NEAR)})")
lost = [(a, b) for s, (a, b) in zip(s_para, PARA) if s >= TAU and not same_critical(a, b)]
left = [(a, b) for s, (a, b) in zip(s_near, NEAR) if s >= TAU and same_critical(a, b)]
print(f"  paraphrases the check wrongly rejects: {lost}")
print(f"  near-misses that still get through: {left}")
for t in (0.70, 0.75, 0.80):
    ph = np.mean([(s >= t) and same_critical(a, b) for s, (a, b) in zip(s_para, PARA)])
    nh = np.mean([(s >= t) and same_critical(a, b) for s, (a, b) in zip(s_near, NEAR)])
    print(f"  with the check at threshold {t:.2f}: paraphrase hit rate {ph:.0%}, near-miss wrong-answer rate {nh:.0%}")
