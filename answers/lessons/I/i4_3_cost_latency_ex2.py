# %% [markdown]
# # I4.3 exercise 2 — solution: a max_tokens sweep, and routing on a looser signal
# Run: docker compose -f labs/I/docker-compose.yml up -d     (Postgres 18 + pgvector on 127.0.0.1:5433)
#      uv run python labs/I/i4_5_observability.py   (first, if obs.spans is empty: the lab reads its traces)
#      uv run python answers/lessons/I/i4_3_cost_latency_ex2.py   (CPU, ~1.5 min; the first run makes 3 timed calls,
#      about 1 min more)
# The lab is executed with runpy and its printed output discarded; the new code is below.

# %%
from __future__ import annotations

import contextlib
import io
import os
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


lab = run_lab("labs/I/i4_3_cost_latency.py")
G = lab["correct"].__globals__
llm, SYSTEM, SHOTS, BASE = G["llm"], G["SYSTEM"], G["SHOTS"], G["BASE"]
print("lab executed: traces, the regex check, the four strategies and the small model's answers are available")

# %%
# (a) The sweep: one long-answer question on q05's context, max_tokens 8, 32 and 96, in that order, timed.
SWEEP_Q = ("Explain in detail how VACUUM, autovacuum and VACUUM FULL differ, with examples. Use the context. "
           "Write at least five sentences.")
ctx = BASE["q05"][0]
rows = []
print("\n(a) max_tokens sweep on one prompt (timings vary run to run)")
for mt in (8, 32, 96):
    r = llm(SYSTEM, SHOTS + [{"role": "user", "content": f"<context>\n{ctx.text}\n</context>\n\nQuestion: "
                                                         f"{SWEEP_Q}"}], max_tokens=mt, tag="sweep", timed=True)
    rows.append((mt, r.output_tokens, r.ttft, r.seconds, r.cached_tokens, r.input_tokens))
    print(f"~ max_tokens {mt:3d}: {r.output_tokens:3d} tokens out, TTFT {r.ttft:5.2f} s, total {r.seconds:5.2f} s, "
          f"prompt {r.input_tokens} tokens of which {r.cached_tokens} reused from the previous call")
T = np.array([(o, tt, s) for _, o, tt, s, _, _ in rows], dtype=float)
gen = (T[:, 2] - T[:, 1]) / np.maximum(T[:, 0] - 1, 1)
print(f"~ seconds per token after the first: {np.round(gen, 3).tolist()}")
slope, icpt = np.polyfit(T[:, 0], T[:, 2] - T[:, 1], 1)
print(f"~ generation time (total - TTFT) ~= {icpt:.2f} s + {slope * 1000:.0f} ms x tokens out")

# %%
# (b) Routing on a looser signal: keep the small model's answer unless it refuses (all 13 EVAL questions are
# answerable) or cites nothing at all. Compared with the lab's strict signal and the other strategies.
EVAL, SMALL, traces, correct, cost_of = G["EVAL"], G["SMALL"], G["traces"], G["correct"], G["cost_of"]
parse_answer, STRATS = G["parse_answer"], G["STRATS"]


def escalate_loose(text: str) -> bool:
    a = parse_answer(text)
    return a["refused"] or not any(s["citations"] for s in a["sentences"])


ok, cost, esc = [], [], 0
for g in EVAL:
    s = SMALL[g["id"]]
    c_small = cost_of(s.input_tokens, s.output_tokens, "small")
    if escalate_loose(s.text):
        esc += 1
        a = traces[g["id"]][0]
        ok.append(correct(g["id"], BASE[g["id"]][1]))
        cost.append(c_small + cost_of(a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"], "large"))
    else:
        ok.append(correct(g["id"], s.text))
        cost.append(c_small)
n = len(EVAL)
rows = dict(STRATS)
rows["routed, loose signal"] = {"acc": float(np.mean(ok)), "cost": float(np.mean(cost))}
print(f"\n(b) loose signal: escalated {esc}/{n} (break-even escalation rate {1 - 0.25:.2f})")
print(f"{'strategy':24s}{'correct':>10s}{'cost per question':>20s}")
for k, v in rows.items():
    print(f"{k:24s}{int(round(v['acc'] * n)):>6d}/{n}{v['cost']:>20.6f}")
kept = [g["id"] for g in EVAL if not escalate_loose(SMALL[g["id"]].text)]
print(f"small answers kept by the loose signal: {kept}; wrong by the regex check: "
      f"{[gid for gid in kept if not correct(gid, SMALL[gid].text)]}")
cites_any = sum(any(s["citations"] for s in parse_answer(SMALL[g["id"]].text)["sentences"]) for g in EVAL)
print(f"small answers that cite anything at all: {cites_any}/{n}")
