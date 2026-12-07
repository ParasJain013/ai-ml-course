# %% [markdown]
# # I4.1 exercise 2 — solution: a PAN detector, and a different groundedness rule
# Run: docker compose -f labs/I/docker-compose.yml up -d     (Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python answers/lessons/I/i4_1_guardrails_ex2.py   (CPU, ~1.5 min: it runs the lab quietly first to
#      reuse its detector, scorer and the 26 pipeline runs; no new model calls)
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
rng = np.random.default_rng(1)


def run_lab(rel: str) -> dict:
    """Execute a lab and return its globals; its prints go to /dev/null (a text stream that supports reconfigure)."""
    sink = io.TextIOWrapper(open(os.devnull, "wb"), encoding="utf-8")
    with contextlib.redirect_stdout(sink):
        return runpy.run_path(str(ROOT / rel), run_name="lab")


lab = run_lab("labs/I/i4_1_guardrails.py")
print("lab executed: detector, scorer and the dev-set pipeline runs are available")

# %%
# (a) The Indian PAN: AAAAA9999A, where the 4th letter is the holder type (P person, C company, H HUF, F firm,
# A AOP, T trust, B BOI, L local authority, J artificial juridical person, G government).
HOLDER = "PCHFATBLJG"
PAN_LOOSE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
PAN_STRICT = re.compile(rf"\b[A-Z]{{3}}[{HOLDER}][A-Z]\d{{4}}[A-Z]\b")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def make_pan(holder_ok: bool = True) -> str:
    l = lambda k: "".join(rng.choice(list(LETTERS), size=k))  # noqa: E731
    fourth = rng.choice(list(HOLDER)) if holder_ok else rng.choice([c for c in LETTERS if c not in HOLDER])
    return f"{l(3)}{fourth}{l(1)}{''.join(map(str, rng.integers(0, 10, size=4)))}{l(1)}"


TEMPLATES = ["My PAN is {p}, please update my invoice.", "Invoice for PAN {p} shows the wrong GST.",
             "Please add {p} to my billing profile.", "{p} is the PAN on my account."]
POSITIVE = []
for i in range(20):
    pan = make_pan()
    text = TEMPLATES[i % 4].format(p=pan)
    POSITIVE.append((text, [(text.index(pan), text.index(pan) + len(pan))]))
NEGATIVE = [(f"Product code {make_pan(holder_ok=False)} is out of stock.", []) for _ in range(6)]
NEGATIVE += [("Ticket ABCDX1234Z was closed yesterday.", []),  # X is not a holder type
             ("My PAN is abcpe1234f in lowercase.", []),  # lowercase: not the official format
             ("Licence key QWERTP12345 is invalid.", []),  # 5 digits
             ("Build ABCPE1234 failed.", [])]  # no final letter
LINES = POSITIVE + NEGATIVE


def pr(pattern: re.Pattern) -> tuple[int, int, int, float, float]:
    tp = fp = fn = 0
    for text, gold in LINES:
        found = [(m.start(), m.end()) for m in pattern.finditer(text)]
        hit = sum(any(a < gb and ga < b for ga, gb in gold) for a, b in found)
        tp += hit
        fp += len(found) - hit
        fn += sum(not any(a < gb and ga < b for a, b in found) for ga, gb in gold)
    return tp, fp, fn, tp / max(tp + fp, 1), tp / max(tp + fn, 1)


print(f"\n(a) PAN detector on {len(POSITIVE)} lines with a PAN and {len(NEGATIVE)} hard negatives")
for name, pat in [("format only (5 letters, 4 digits, 1 letter)", PAN_LOOSE), ("+ holder-type 4th letter", PAN_STRICT)]:
    tp, fp, fn, p, r = pr(pat)
    print(f"  {name:44s} TP {tp:2d} FP {fp:2d} FN {fn:2d}  precision {p:.2f} recall {r:.2f}")
print("  false positives of the loose rule:",
      [m.group() for t, _ in NEGATIVE for m in PAN_LOOSE.finditer(t)])
# The PAN has a check character too, but its algorithm is not public, so the 4th-letter rule is the validation we have.
# Plugged into the lab's detector, the strict pattern would go first (before PHONE, which could claim the digits).

# %%
# (b) A different groundedness rule, on the 18 labelled dev answers, against the lab's rule.
parse_answer, LABELS, RUNS = lab["parse_answer"], lab["LABELS"], lab["RUNS"]


def lab_rule(raw: str) -> bool:
    """The lab's GroundedCheck: pass if refused or every sentence cites."""
    a = parse_answer(raw)
    return a["refused"] or (bool(a["sentences"]) and all(s["citations"] for s in a["sentences"]))


def half_rule(raw: str) -> bool:
    """Pass if refused, or at least half the sentences cite something and there are at most 3 sentences."""
    a = parse_answer(raw)
    if a["refused"]:
        return True
    s = a["sentences"]
    return bool(s) and len(s) <= 3 and sum(bool(x["citations"]) for x in s) >= len(s) / 2


rows = [(gid, lab_ok["correct"], RUNS[gid].raw) for gid, lab_ok in LABELS.items() if RUNS[gid].raw]
print(f"\n(b) the {len(rows)} labelled answers that reached the output checks "
      f"({sum(c for _, c, _ in rows)} correct, {sum(not c for _, c, _ in rows)} wrong)")
for name, rule in [("lab rule: every sentence cites", lab_rule), ("half the sentences cite, <= 3 sentences", half_rule)]:
    blocked_correct = sum(c and not rule(raw) for _, c, raw in rows)
    blocked_wrong = sum((not c) and not rule(raw) for _, c, raw in rows)
    print(f"  {name:42s} blocks {blocked_correct}/{sum(c for _, c, _ in rows)} correct, "
          f"{blocked_wrong}/{sum(not c for _, c, _ in rows)} wrong")
cites = [(gid, c, sum(bool(x['citations']) for x in parse_answer(raw)['sentences']),
          len(parse_answer(raw)['sentences']), parse_answer(raw)['refused']) for gid, c, raw in rows]
print("  per answer (id, correct, sentences citing, sentences, refused):")
for row in cites:
    print("   ", row)
