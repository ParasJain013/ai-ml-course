# %% [markdown]
# # L1.1 Scoping and a design doc — lab
# Lesson: lessons/L/l1_1_scoping_design_doc.md
# Run: uv run python labs/L/l1_1_scoping_design_doc.py   (CPU, defaults: ~5 s)
# GPU: no
#
# Two command-line tools live in this file too, for your own capstone:
#   uv run python labs/L/l1_1_scoping_design_doc.py size --requests-per-day 2000 --in-tokens 1400 \
#       --out-tokens 40 --cache-hit 0.2 --price-in 1.0 --price-out 5.0 --ttft 0.4 --tok-per-s 40
#   uv run python labs/L/l1_1_scoping_design_doc.py lint my-work/P12/DESIGN.md
# Prices are arguments, not constants, because they change: VERIFY (as of 2026-12) with your provider.

# %%
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
T0 = time.perf_counter()
# `size ...` or `lint PATH` on the command line: run the tool only, with the lab's own printing silenced.
CLI_MODE = __name__ == "__main__" and "ipykernel" not in sys.modules and len(sys.argv) > 1
REAL_STDOUT = sys.stdout
if CLI_MODE:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 (restored before the tool runs)


def repo_root() -> Path:
    """Find the course folder (works under `uv run` and in VS Code cells)."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run labs from inside the ai-ml-course folder.")


ROOT = repo_root()
OUT = ROOT / "outputs" / "l1_1"  # the generated design doc and scratch files, gitignored
IMG = ROOT / "lessons" / "L" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: no GPU is needed. True only draws more Monte Carlo samples for smoother latency percentiles.
GPU_SCALE = False
N_SIM = 400_000 if GPU_SCALE else 100_000  # simulated requests per latency estimate
DAYS_PER_MONTH = 30
SECONDS_PER_DAY = 86_400
CACHE_HIT_LATENCY_S = 0.02  # an exact-cache hit (I4.4) answers from Redis/Postgres, not the model
OUT_TOKENS_SIGMA = 0.6  # spread of output length (log scale): answers vary from a line to a paragraph
TTFT_SIGMA = 0.3  # spread of time to first token (log scale): queueing and prompt length vary

# %%
# Error costs, in minutes of a user's time, for the worked example's docs assistant (B4.2: the metric must match the
# cost of errors). A confident wrong answer costs the most: the user acts on it and debugs. A refusal costs a little:
# the user searches the docs themselves.
ERROR_COST_MIN = {"correct": 0.0, "wrong": 10.0, "refused": 2.0}


def error_cost(counts: dict[str, int]) -> float:
    """Mean error cost per question (minutes) from outcome counts {'correct', 'wrong', 'refused'}."""
    n = sum(counts.values())
    return sum(ERROR_COST_MIN[k] * v for k, v in counts.items()) / n


section("worked example by hand")
sys_a = {"correct": 80, "wrong": 15, "refused": 5}
sys_b = {"correct": 70, "wrong": 5, "refused": 25}
for name, c in [("A", sys_a), ("B", sys_b)]:
    print(f"system {name}: accuracy {c['correct'] / 100:.2f}; error cost ({c['wrong']} x 10 + {c['refused']} x 2) / 100 "
          f"= {error_cost(c):.2f} min per question")
print("B is less accurate but cheaper in user time: it refuses instead of guessing")

c_call = (1_400 * 1.00 + 40 * 5.00) / 1e6
calls_per_day = 2_000 * (1 - 0.2)
print(f"one call: (1400 x 1.00 + 40 x 5.00) / 1e6 = ${c_call:.4f}")
print(f"2,000 requests a day, 20% exact-cache hits -> {calls_per_day:,.0f} calls x ${c_call:.4f} x 30 days "
      f"= ${calls_per_day * c_call * 30:.2f} a month")
print(f"latency of one uncached answer: 0.4 s + 39 x (1 / 40) s = {0.4 + 39 / 40:.3f} s")
api_per_daily_request = DAYS_PER_MONTH * (1 - 0.2) * c_call  # $ a month per request a day
print(f"API cost a month per request a day: 30 x 0.8 x {c_call:.4f} = ${api_per_daily_request:.4f}")
print(f"self-host break-even, box only: 150 / {api_per_daily_request:.4f} = {150 / api_per_daily_request:,.0f} "
      f"requests a day")
print(f"self-host break-even, box + 4 h ops at $100/h: 550 / {api_per_daily_request:.4f} = "
      f"{550 / api_per_daily_request:,.0f} requests a day")
service_s = 1_400 / 1_000 + 40 / 25
per_box_rps = 4 / service_s * 0.7
print(f"box service time: 1400 / 1000 + 40 / 25 = {service_s:.1f} s; capacity 4 slots / {service_s:.1f} s x 0.7 "
      f"= {per_box_rps:.3f} requests/s at peak")
print(f"one box carries up to {per_box_rps:.3f} x 86400 / (0.8 x 3) = {per_box_rps * SECONDS_PER_DAY / (0.8 * 3):,.0f} "
      f"requests a day (peak = 3 x average)")
tasks = {"golden set": 2.0, "eval harness": 1.5, "retrieval (reuse P7)": 1.0, "generation + citations": 1.5,
         "two tools": 2.0, "chat history": 1.0, "deploy": 1.5, "monitoring": 1.0, "model card + cost report": 1.0}
raw = sum(tasks.values())
print(f"time budget: {raw} h of estimates x 1.5 = {raw * 1.5:.2f} h > 15 h; cut 'two tools' and 'chat history' "
      f"-> {raw - 3.0} x 1.5 = {(raw - 3.0) * 1.5:.2f} h")


# %%
# From scratch: the sizing model. Every input is an argument; nothing about prices is hard-coded.
@dataclass(frozen=True)
class Workload:
    """What one deployment of an LLM feature has to carry, and what the API charges for it."""

    requests_per_day: float
    in_tokens: float  # mean input tokens per model call (prompt + retrieved context)
    out_tokens: float  # mean output tokens per model call
    cache_hit: float  # share of requests answered by an exact cache, in [0, 1)
    price_in: float  # US$ per million input tokens (VERIFY with your provider)
    price_out: float  # US$ per million output tokens
    ttft_s: float  # median time to first token, measured
    tok_per_s: float  # output tokens per second after the first, measured
    peak_factor: float = 3.0  # peak-hour traffic / average traffic


@dataclass(frozen=True)
class SelfHost:
    """A machine that serves an open-weights model instead of the API."""

    monthly_box: float  # US$ a month for one machine (VERIFY: cloud prices change)
    prefill_tok_per_s: float  # input tokens per second the machine reads (measured)
    decode_tok_per_s: float  # output tokens per second per request (measured)
    slots: int  # requests it serves at once
    ops_hours_month: float = 0.0  # your time spent keeping it running
    ops_rate: float = 100.0  # US$ per hour of that time
    utilization: float = 0.7  # plan to run at most this busy at peak


def cost_per_call(w: Workload) -> float:
    """US$ for one model call: (T_in c_in + T_out c_out) / 1e6."""
    return (w.in_tokens * w.price_in + w.out_tokens * w.price_out) / 1e6


def api_monthly(w: Workload) -> float:
    """US$ a month on the API: requests/day x (1 - cache hit) x cost per call x 30."""
    return w.requests_per_day * (1 - w.cache_hit) * cost_per_call(w) * DAYS_PER_MONTH


def latency_samples(w: Workload, n: int, gen: np.random.Generator) -> FloatArray:
    """Simulate n end-to-end latencies (s): cache hits are fast, misses take TTFT + (T_out - 1) / tokens per s."""
    mu_out = math.log(w.out_tokens) - OUT_TOKENS_SIGMA**2 / 2  # lognormal with mean w.out_tokens
    out = np.maximum(1.0, gen.lognormal(mu_out, OUT_TOKENS_SIGMA, size=n))  # (n,)
    ttft = gen.lognormal(math.log(w.ttft_s), TTFT_SIGMA, size=n)  # (n,), median w.ttft_s
    miss = ttft + (out - 1) / w.tok_per_s  # (n,)
    hit = gen.random(n) < w.cache_hit  # (n,) bool
    return np.where(hit, CACHE_HIT_LATENCY_S, miss)


def boxes_needed(w: Workload, s: SelfHost) -> int:
    """Machines needed at peak, by Little's law: in-flight = rate x service time, at most slots x utilization each."""
    service_s = w.in_tokens / s.prefill_tok_per_s + w.out_tokens / s.decode_tok_per_s
    peak_rps = w.requests_per_day * (1 - w.cache_hit) / SECONDS_PER_DAY * w.peak_factor
    return max(1, math.ceil(peak_rps * service_s / (s.slots * s.utilization)))


def selfhost_monthly(w: Workload, s: SelfHost) -> float:
    """US$ a month to self-host: machines x their price + ops time."""
    return boxes_needed(w, s) * s.monthly_box + s.ops_hours_month * s.ops_rate


def break_even_rpd(w: Workload, s: SelfHost) -> float:
    """Requests a day at which self-hosting costs the same as the API (machine count is a step function)."""
    api_per_rpd = DAYS_PER_MONTH * (1 - w.cache_hit) * cost_per_call(w)  # API $ a month per request a day
    for k in range(1, 10_000):  # 1 machine, then 2, ...: the first k that can carry its own break-even volume
        rpd = (k * s.monthly_box + s.ops_hours_month * s.ops_rate) / api_per_rpd
        if boxes_needed(replace(w, requests_per_day=rpd), s) <= k:
            return rpd
    return float("inf")


def size(w: Workload, s: SelfHost | None = None, gen: np.random.Generator | None = None) -> dict[str, float]:
    """The numbers that go in the design doc's cost and latency section."""
    gen = gen if gen is not None else np.random.default_rng(SEED)
    lat = latency_samples(w, N_SIM, gen)
    res = {"cost_per_call": cost_per_call(w), "api_monthly": api_monthly(w),
           "p50_s": float(np.percentile(lat, 50)), "p95_s": float(np.percentile(lat, 95)),
           "peak_rps": w.requests_per_day * w.peak_factor / SECONDS_PER_DAY}
    if s is not None:
        res |= {"boxes": boxes_needed(w, s), "selfhost_monthly": selfhost_monthly(w, s),
                "break_even_rpd": break_even_rpd(w, s)}
    return res


def print_sizing(name: str, r: dict[str, float]) -> None:
    """Print one sizing result in the form the design doc quotes."""
    print(f"[{name}] cost per call ${r['cost_per_call']:.6f}; API ${r['api_monthly']:,.2f} a month; "
          f"latency p50 {r['p50_s']:.2f} s, p95 {r['p95_s']:.2f} s; peak {r['peak_rps']:.3f} requests/s")
    if "selfhost_monthly" in r:
        print(f"[{name}] self-host: {r['boxes']:.0f} machine(s), ${r['selfhost_monthly']:,.2f} a month; "
              f"break-even at {r['break_even_rpd']:,.0f} requests a day")


DOCSQA = Workload(requests_per_day=2_000, in_tokens=1_400, out_tokens=40, cache_hit=0.2, price_in=1.00,
                  price_out=5.00, ttft_s=0.4, tok_per_s=40)
BOX = SelfHost(monthly_box=150, prefill_tok_per_s=1_000, decode_tok_per_s=25, slots=4)
BOX_OPS = replace(BOX, ops_hours_month=4)

section("from scratch: sizing the worked example")
docsqa = size(DOCSQA, BOX)
print_sizing("box only", docsqa)
print_sizing("box + 4 h ops a month", size(DOCSQA, BOX_OPS))
for rpd in [2_000, 20_000, 200_000]:
    r = size(replace(DOCSQA, requests_per_day=rpd), BOX_OPS)
    print(f"{rpd:>7,} requests a day: API ${r['api_monthly']:>9,.2f}; self-host {r['boxes']:.0f} machine(s) "
          f"${r['selfhost_monthly']:>9,.2f}")

# %%
section("latency: what the cache does to p50 and p95")
for h in [0.0, 0.2, 0.5]:
    r = size(replace(DOCSQA, cache_hit=h))
    print(f"cache hit {h:.0%}: p50 {r['p50_s']:.2f} s, p95 {r['p95_s']:.2f} s, API ${r['api_monthly']:,.2f} a month")
print("a cache moves the median when hits are common; the p95 is set by the misses until hits pass 95%")

# %%
# The design doc. The template's headings are fixed; the linter checks that a doc answers what a reviewer asks.
DESIGN_SECTIONS = ["Summary", "Problem and users", "Goals and non-goals", "Primary metric and target",
                   "Data and leakage risks", "Baseline", "Approach and alternatives considered", "Architecture",
                   "Cost and latency estimate", "Evaluation plan", "Risks", "Cut list", "Milestones"]


def split_sections(md: str) -> dict[str, str]:
    """Map each '## Heading' (lower case) to the text under it."""
    parts = re.split(r"^##\s+(.+?)\s*$", md, flags=re.MULTILINE)
    return {parts[i].strip().lower(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def table_rows(text: str) -> list[list[str]]:
    """Body rows of the first Markdown table in text (header and separator dropped)."""
    rows = [ln for ln in text.splitlines() if ln.strip().startswith("|")]
    return [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows[2:]]


def lint_design_doc(md: str) -> list[tuple[str, bool, str]]:
    """Check a design doc for what a reviewer asks first. -> [(check, ok, detail)]."""
    sec = split_sections(md)
    get = lambda name: sec.get(name.lower(), "")  # noqa: E731
    checks: list[tuple[str, bool, str]] = []
    missing = [s for s in DESIGN_SECTIONS if s.lower() not in sec]
    checks.append(("all sections present", not missing, f"missing: {missing}" if missing else "13 of 13"))
    m = get("Primary metric and target")
    ok = bool(re.search(r"\d", m)) and "target" in m.lower() and "baseline" in m.lower()
    checks.append(("metric has a number, a target and a baseline", ok, "" if ok else "say: metric, target, baseline"))
    ok = "leak" in get("Data and leakage risks").lower()
    checks.append(("data section names a leakage risk", ok, ""))
    ok = bool(re.search(r"\d", get("Baseline")))
    checks.append(("baseline has a number", ok, "" if ok else "give the baseline's score or expected score"))
    options = ["rules", "classical", "prompt", "rag", "fine-tun"]
    named = [o for o in options if o in get("Approach and alternatives considered").lower()]
    checks.append(("approach weighs at least 3 options (J1.4)", len(named) >= 3, f"named: {named}"))
    c = get("Cost and latency estimate")
    ok = "$" in c and "p95" in c.lower()
    checks.append(("cost in $ and a p95 latency", ok, ""))
    sizes = [int(x.replace(",", "")) for x in re.findall(r"(\d[\d,]*)\s+(?:labelled |hand-labelled )?cases",
                                                          get("Evaluation plan"))]
    ok = any(n >= 50 for n in sizes)
    checks.append(("golden set of at least 50 cases", ok, f"sizes found: {sizes}"))
    risks = table_rows(get("Risks"))
    mitigated = [r for r in risks if len(r) >= 2 and r[-1] not in ("", "-", "TBD", "TODO")]
    rai = [r for r in risks if "[RAI]" in " ".join(r)]
    checks.append(("at least 5 risks, each with a mitigation", len(mitigated) >= 5,
                   f"{len(mitigated)} of {len(risks)} rows mitigated"))
    checks.append(("at least one [RAI] risk", len(rai) >= 1, f"{len(rai)} found"))
    cuts = re.findall(r"^\s*(?:[-*]|\d+\.)\s+\S", get("Cut list"), flags=re.MULTILINE)
    checks.append(("cut list has at least 3 items", len(cuts) >= 3, f"{len(cuts)} items"))
    todo = re.findall(r"\b(?:TBD|TODO)\b|\?\?\?", md)
    checks.append(("no TBD / TODO", not todo, f"{len(todo)} found" if todo else ""))
    words = len(re.findall(r"\b\w+\b", md))
    checks.append(("600 to 2,500 words (2-4 pages)", 600 <= words <= 2_500, f"{words} words"))
    return checks


def print_lint(name: str, checks: list[tuple[str, bool, str]]) -> None:
    """Print the lint result, failures with their detail."""
    n_ok = sum(ok for _, ok, _ in checks)
    print(f"[{name}] {n_ok}/{len(checks)} checks pass")
    for check, ok, detail in checks:
        if not ok:
            print(f"    FAIL {check}" + (f" ({detail})" if detail else ""))


def docsqa_design(r: dict[str, float], r_ops: dict[str, float]) -> str:
    """The worked example's design doc, with every number taken from the sizing results."""
    return f"""# DocsQA: a cited question-answering assistant over the PostgreSQL docs

## Summary

An assistant that answers questions about PostgreSQL configuration and SQL from the official documentation, cites
the passages it used, and says "I don't know" when the docs do not answer. It ships if its mean error cost on the
held-out golden set is at most 1.0 minute per question, below the "always refuse" baseline's, with a wrong-answer rate
of at most 5%.

## Problem and users

Backend engineers on a team of about 40 search the PostgreSQL docs several times a day for defaults, error codes
and syntax. A search returns pages, not answers; a general chatbot answers fluently but sometimes invents a default
value, and a wrong default costs a debugging session. Users want a short answer with a link they can check.

## Goals and non-goals

Goals: answer single-fact and two-passage questions about PostgreSQL 17 with citations; refuse what the docs do not
cover; p95 latency under 3 s; under $100 a month at the expected volume.

Non-goals: questions about our own databases (no access to live data); writing or running SQL; other databases;
multi-turn conversation; any version but 17.

## Primary metric and target

Mean error cost per question, in minutes of a user's time: 0 for a correct answer or a correct refusal, 2 for a
refusal of an answerable question, 10 for a wrong answer or an answer to an out-of-scope question. Target: at most 1.0
on the held-out test split, with the upper end of the 95% bootstrap CI below the "always refuse" baseline. Guardrails:
wrong-answer rate at most 5%, and at least 60% of all cases pass, so that refusing everything cannot meet the target.
Correctness is judged by reference facts per case, and by me where the check is unsure.

## Data and leakage risks

The PostgreSQL 17 documentation (about 3,000 pages of HTML, PostgreSQL Licence), chunked as in P7. The golden set is
written by hand from the docs before the system exists. Leakage risks: tuning the prompt or the retriever on the test
split (mitigation: a seeded 60/40 dev/test split, test scored once per milestone); golden-set questions copied into
few-shot examples; the docs updated after the golden set was labelled (mitigation: pin the docs version and store its
hash with every run).

## Baseline

Two baselines, both scored by the same harness. "Always refuse" has error cost 2.0 on answerable questions and 0 on
out-of-scope ones: (45 x 2 + 15 x 0) / 60 = 1.5 on the planned mix. P7's best configuration (hybrid retrieval + rerank, 0.46 correct on 13
dev questions in I4.3) is the system to beat on accuracy.

## Approach and alternatives considered

RAG with citations, grown from P7. Rules (regex over the docs index) cannot answer paraphrased questions. A classical
model has no labels to learn from. Prompting alone fails on exact defaults, which change between versions: the facts
must come from the docs (knowledge, not behaviour, J1.4). Fine-tuning is not justified: the volume of {DOCSQA.requests_per_day:,.0f}
requests a day is far below any break-even, and the knowledge changes with every release.

## Architecture

Question -> exact cache -> hybrid retrieval (pgvector + full-text) -> cross-encoder rerank -> context under a
1,500-token budget -> generation with citations (Pydantic schema) -> citation check -> answer or refusal. One FastAPI
service, Postgres with pgvector, the LLM API. Every request logs one JSON line (I4.5).

## Cost and latency estimate

From the L1.1 sizing script: {DOCSQA.in_tokens:,.0f} input and {DOCSQA.out_tokens:,.0f} output tokens per call,
{DOCSQA.cache_hit:.0%} exact-cache hits, ${DOCSQA.price_in:.2f} / ${DOCSQA.price_out:.2f} per million tokens (VERIFY
prices): ${r['cost_per_call']:.4f} per call, ${r['api_monthly']:,.2f} a month at {DOCSQA.requests_per_day:,.0f}
requests a day. Latency p50 {r['p50_s']:.2f} s, p95 {r['p95_s']:.2f} s from a measured {DOCSQA.ttft_s} s time to first
token and {DOCSQA.tok_per_s:.0f} tokens per second. Self-hosting a small open model breaks even at about
{r_ops['break_even_rpd']:,.0f} requests a day once 4 hours a month of operations are counted: not before 10x growth.

## Evaluation plan

A golden set of 60 hand-labelled cases: 45 answerable (single-fact, two-passage, exact identifiers, paraphrases) and
15 adversarial or out of scope (other databases, live data, prompt injection). Slices are tagged per case. The L1.2
harness reports pass rate and error cost per slice with bootstrap CIs, retrieval recall@5 and MRR, and runs in CI with
a threshold and a no-regression check against the last release. A judge is used only for free-text answers, after
checking its agreement with my labels (kappa) and its position bias.

## Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Wrong defaults stated with confidence | medium | citation check; refuse when the cited passage lacks the fact |
| Prompt injection through a question or a doc page | medium | injection cases in the golden set; docs are trusted input only from the pinned version |
| [RAI] A user pastes a connection string or personal data | medium | redact before logging; log prompt hashes, not text |
| API price or model change | medium | price as config; pinned model version; nightly eval |
| Golden set too small to see a 5-point change | high | report CIs; grow the set from production failures |

## Cut list

1. Streaming responses (keep the non-streaming endpoint).
2. The reranker (fall back to hybrid retrieval only, and measure the drop).
3. The exact cache (costs rise by about a quarter).
4. Two-passage questions (narrow the scope statement).

## Milestones

M1 design doc (week 34); M2 golden set, harness and first version scored next to both baselines (week 34); M3
deployed, monitored, model card and cost report (week 35); README and demo (week 36). Estimated 12.5 hours x 1.5 =
18.75 > 15: tools and chat history are cut, leaving 9.5 x 1.5 = 14.25 hours.
"""


WEAK_DRAFT = """# Smart docs bot

## Summary

An AI assistant for the docs using the latest LLM. It will be very accurate.

## Problem and users

People find the docs hard to search.

## Primary metric and target

Accuracy. We want it to be high.

## Approach and alternatives considered

Use RAG with GPT, maybe fine-tune later. TBD which vector database.

## Evaluation plan

We will test it on some questions and see if the answers look good.

## Risks

| Risk | Mitigation |
|---|---|
| Hallucinations | use a good prompt |
| Cost | TBD |
"""

section("design doc: the worked example and a weak draft, linted")
design_md = docsqa_design(docsqa, size(DOCSQA, BOX_OPS))
(OUT / "DESIGN_docsqa.md").write_text(design_md, encoding="utf-8")
print(f"wrote {(OUT / 'DESIGN_docsqa.md').relative_to(ROOT).as_posix()} "
      f"({len(re.findall(r'[A-Za-z0-9]+', design_md)):,} words)")
print_lint("worked example", lint_design_doc(design_md))
print_lint("weak draft", lint_design_doc(WEAK_DRAFT))

# %%
# With scipy: check the simulation against the exact quantiles. With no cache and a fixed TTFT, latency is a monotone
# function of the lognormal output length, so its quantiles are that function applied to the lognormal's quantiles.
section("with scipy: the simulation against exact quantiles")
w0 = replace(DOCSQA, cache_hit=0.0)
mu_out = math.log(w0.out_tokens) - OUT_TOKENS_SIGMA**2 / 2
dist = stats.lognorm(s=OUT_TOKENS_SIGMA, scale=math.exp(mu_out))
gen = np.random.default_rng(SEED)
out = np.maximum(1.0, gen.lognormal(mu_out, OUT_TOKENS_SIGMA, size=N_SIM))
lat_sim = w0.ttft_s + (out - 1) / w0.tok_per_s
for q in [0.50, 0.95]:
    exact = w0.ttft_s + (max(1.0, float(dist.ppf(q))) - 1) / w0.tok_per_s
    sim = float(np.quantile(lat_sim, q))
    print(f"p{q * 100:.0f}: simulated {sim:.4f} s, exact {exact:.4f} s")
    # 100,000 draws estimate a p95 to about 0.3% (its standard error); 1% leaves a margin for that noise
    np.testing.assert_allclose(sim, exact, rtol=0.01)
print(f"mean output tokens: simulated {out.mean():.2f}, scipy {dist.mean():.2f}")
print("matches scipy: OK")

# %%
section("key plot")
rpd_grid = np.unique(np.round(np.logspace(2.5, 5.7, 600)))
api_curve = np.array([api_monthly(replace(DOCSQA, requests_per_day=float(x))) for x in rpd_grid])
box_curve = np.array([selfhost_monthly(replace(DOCSQA, requests_per_day=float(x)), BOX) for x in rpd_grid])
ops_curve = np.array([selfhost_monthly(replace(DOCSQA, requests_per_day=float(x)), BOX_OPS) for x in rpd_grid])
be_box, be_ops = break_even_rpd(DOCSQA, BOX), break_even_rpd(DOCSQA, BOX_OPS)
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
ax.plot(rpd_grid, api_curve, label=r"API (\$1 / \$5 per M tokens, 20% cached)", lw=2)
ax.plot(rpd_grid, box_curve, label="self-host, machines only", ls="--", lw=2)
ax.plot(rpd_grid, ops_curve, label="self-host + 4 h ops a month", ls=":", lw=2.5)
for be, mk in [(be_box, "o"), (be_ops, "s")]:
    ax.plot([be], [api_monthly(replace(DOCSQA, requests_per_day=be))], mk, color="black", ms=7)
    ax.annotate(f"{be:,.0f}/day", (be, api_monthly(replace(DOCSQA, requests_per_day=be))),
                textcoords="offset points", xytext=(-62, 8), fontsize=8)
ax.axvline(DOCSQA.requests_per_day, color="gray", lw=1)
ax.text(DOCSQA.requests_per_day * 1.05, 20, "expected\n2,000/day", fontsize=8, color="gray")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("requests per day (log scale)")
ax.set_ylabel("US$ per month (log scale)")
ax.set_title("At 2,000 requests a day the API is cheaper; counting ops time\nmoves self-hosting's break-even 3.7x further out")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(IMG / "l1_1_api_vs_selfhost.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved lessons/L/img/l1_1_api_vs_selfhost.png; break-even {be_box:,.0f} (machines only), "
      f"{be_ops:,.0f} (with ops) requests a day")

# %%
# Try this (not graded):
# - Double the output tokens to 80: which number in the doc moves more, the cost or the p95?
# - Set cache_hit=0.6. When does a cache stop helping the p95 at all?
# - Make the self-host box a GPU at $600 a month with decode 60 tokens/s and 16 slots: where is break-even now?
# - Lint your own draft: uv run python labs/L/l1_1_scoping_design_doc.py lint my-work/P12/DESIGN.md


# %%
def cli(argv: list[str]) -> None:
    """`size ...` prints the sizing numbers for your capstone; `lint PATH` lints your design doc."""
    p = argparse.ArgumentParser(prog="l1_1_scoping_design_doc.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("size", help="cost, latency and break-even for one workload")
    for name, default in [("requests-per-day", 2_000), ("in-tokens", 1_400), ("out-tokens", 40), ("cache-hit", 0.2),
                          ("price-in", 1.0), ("price-out", 5.0), ("ttft", 0.4), ("tok-per-s", 40.0),
                          ("peak-factor", 3.0), ("box-monthly", 150.0), ("box-prefill", 1_000.0),
                          ("box-decode", 25.0), ("box-slots", 4), ("ops-hours", 4.0), ("ops-rate", 100.0)]:
        s.add_argument(f"--{name}", type=type(default), default=default)
    lint = sub.add_parser("lint", help="check a design doc against the L1.1 template")
    lint.add_argument("path", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "lint":
        print_lint(str(a.path), lint_design_doc(a.path.read_text(encoding="utf-8")))
        return
    w = Workload(a.requests_per_day, a.in_tokens, a.out_tokens, a.cache_hit, a.price_in, a.price_out, a.ttft,
                 a.tok_per_s, a.peak_factor)
    box = SelfHost(a.box_monthly, a.box_prefill, a.box_decode, a.box_slots, a.ops_hours, a.ops_rate)
    print_sizing("your workload", size(w, box))


if CLI_MODE:
    sys.stdout.close()
    sys.stdout = REAL_STDOUT
    cli(sys.argv[1:])
    raise SystemExit(0)

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
