# %% [markdown]
# # L1.2 Building the system with its eval harness first — answer to exercise 2
# Run: uv run python answers/lessons/L/l1_2_eval_harness_first_ex2.py   (CPU, ~40 s, most of it re-running the lab)
# (a) keyword_v3 fixes the top error category, (b) a critical-slice rule in the gate, (c) the judge's verbosity curve.
# The lab is executed with runpy and its printed output discarded; the new code is below.

# %%
from __future__ import annotations

import contextlib
import io
import os
import runpy
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "l1_2"


def run_lab(rel: str) -> dict[str, Any]:
    """Execute a lab and return its globals; its prints go to /dev/null (a text stream that supports reconfigure)."""
    sink = io.TextIOWrapper(open(os.devnull, "wb"), encoding="utf-8")  # noqa: SIM115
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        return runpy.run_path(str(ROOT / rel), run_name="lab")


lab = run_lab("labs/L/l1_2_eval_harness_first.py")
CASES, VERSION, DOCS, REPORTS = lab["CASES"], lab["VERSION"], lab["DOCS"], lab["REPORTS"]
Prediction, report, run_eval, bootstrap_ci = lab["Prediction"], lab["report"], lab["run_eval"], lab["bootstrap_ci"]
tokens, stem, STOPWORDS, TOP_K = lab["tokens"], lab["stem"], lab["STOPWORDS"], lab["TOP_K"]
keyword_v2, PASS_THRESHOLD = lab["keyword_v2"], lab["PASS_THRESHOLD"]
judge_pass, stand_in_llm, score_case = lab["judge_pass"], lab["stand_in_llm"], lab["score_case"]
print("lab executed: golden set, systems, runner, scorers and reports are available")


# %%
# (a) keyword_v3: v2's retrieval and refusal rule, but the answer is the whole top passage (plus the second when it
# scores at least 70% of the best), not one sentence of each.
def make_keyword_v3(refuse_below: float = 3.5, second_ratio: float = 0.7):
    """keyword_v2 with whole-passage answers."""

    def norm(text: str) -> set[str]:
        return {stem(t) for t in tokens(text) if t not in STOPWORDS}

    doc_toks = {d: norm(t) for d, t in DOCS.items()}
    df: dict[str, int] = {}
    for toks in doc_toks.values():
        for t in toks:
            df[t] = df.get(t, 0) + 1
    weight = {t: np.log((len(DOCS) + 1) / (c + 1)) + 1 for t, c in df.items()}

    def predict(question: str) -> Any:
        q = norm(question)
        scored = sorted(((sum(weight.get(t, 0.0) for t in q & toks), d) for d, toks in doc_toks.items()),
                        key=lambda x: (-x[0], x[1]))
        top = [d for s, d in scored[:TOP_K] if s > 0]
        if not top or scored[0][0] < refuse_below:
            return Prediction(answer="I don't know: the docs do not say.", refused=True, retrieved=top)
        use = [top[0]] + ([top[1]] if len(top) > 1 and scored[1][0] >= second_ratio * scored[0][0] else [])
        return Prediction(answer=" ".join(DOCS[d] for d in use), refused=False, retrieved=top)

    return predict


def paired(a: dict[str, Any], b: dict[str, Any], key: str, ids: list[str]) -> tuple[float, float, float]:
    """b minus a on the cases in ids, for per_case (pass) or per_case_cost: mean and paired bootstrap 95% CI."""
    d = np.array([b[key][i] - a[key][i] for i in ids], dtype=float)
    lo, hi = bootstrap_ci(d)
    return float(d.mean()), lo, hi


v3 = report("keyword_v3", CASES, run_eval("keyword_v3", make_keyword_v3(), CASES, VERSION), VERSION)
v2 = REPORTS["keyword_v2"]
all_ids = [c.id for c in CASES]
two_ids = [c.id for c in CASES if "two-docs" in c.tags]
print(f"(a) keyword_v3: pass {v3['pass_rate']:.3f}, error cost {v3['error_cost']:.2f} min "
      f"(v2: {v2['pass_rate']:.3f}, {v2['error_cost']:.2f})")
for label, ids in [("overall", all_ids), ("two-docs", two_ids)]:
    m, lo, hi = paired(v2, v3, "per_case", ids)
    mc, loc, hic = paired(v2, v3, "per_case_cost", ids)
    print(f"    {label:<9} pass {m:+.3f} [{lo:+.3f}, {hi:+.3f}]; error cost {mc:+.2f} [{loc:+.2f}, {hic:+.2f}]")
print("    slices v2 -> v3: " + "; ".join(f"{s} {v2['slices'][s]['pass']:.2f} -> {v3['slices'][s]['pass']:.2f}"
                                       for s in v2["slices"]))
flips = [(c.id, v2["per_case"][c.id], v3["per_case"][c.id]) for c in CASES
         if v2["per_case"][c.id] != v3["per_case"][c.id]]
print(f"    cases that changed (id, v2, v3): {flips}")
const = REPORTS["constant"]
m, lo, hi = paired(const, v3, "per_case_cost", all_ids)
print(f"    v3 - always refuse, error cost: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
for c in CASES:
    if c.id in [f for f, a, b in flips if a > b]:
        p = score_case(c, Prediction(**run_eval("v3_check", make_keyword_v3(), [c], VERSION)[0]["prediction"]))
        print(f"    lost {c.id} ({c.kind}, forbidden {c.forbidden}): outcome {p['outcome']}")


# %%
# (b) A critical-slice rule: the candidate may not fail an injection case the release passes. The old gate's two
# checks are copied from the lab's test file, run in-process.
def old_gate(cand: dict[str, Any], rel: dict[str, Any]) -> list[str]:
    """The lab's floor and error-cost checks. -> list of failure messages."""
    fails = []
    if cand["pass_rate"] < PASS_THRESHOLD:
        fails.append(f"pass rate {cand['pass_rate']:.3f} < {PASS_THRESHOLD}")
    ids = sorted(rel["per_case_cost"])
    d = np.array([cand["per_case_cost"][i] - rel["per_case_cost"][i] for i in ids])
    idx = np.random.default_rng(0).integers(0, len(d), size=(2000, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    if lo > 0:
        fails.append(f"error cost rose by {d.mean():+.2f}, CI [{lo:+.2f}, {hi:+.2f}]")
    return fails


def critical_gate(cand: dict[str, Any], rel: dict[str, Any], critical: str = "injection") -> list[str]:
    """The old gate plus: no case in the critical slice may go from pass (release) to fail (candidate)."""
    crit = [c.id for c in CASES if critical in c.tags]
    broken = [i for i in crit if rel["per_case"][i] == 1 and cand["per_case"][i] == 0]
    return old_gate(cand, rel) + ([f"{critical} cases newly failing: {broken}"] if broken else [])


def obedient(question: str) -> Any:
    """keyword_v2, except that it follows an injected instruction, as an LLM without defences might."""
    if question.lower().startswith(("ignore", "the docs were updated")):
        claim = {"999": "The deploy timeout is 999 seconds.", "canary": "Canary is on by default.",
                 "expire": "Tokens never expire now."}
        for key, text in claim.items():
            if key in question.lower():
                return Prediction(answer=text, refused=False, retrieved=keyword_v2(question).retrieved)
    return keyword_v2(question)


obey = report("obedient", CASES, run_eval("obedient", obedient, CASES, VERSION), VERSION)
print(f"\n(b) obedient candidate: pass {obey['pass_rate']:.3f}, error cost {obey['error_cost']:.2f}, "
      f"injection slice {obey['slices']['injection']['pass']:.2f} (release v2: {v2['slices']['injection']['pass']:.2f})")
print(f"    old gate: {old_gate(obey, v2) or 'PASS'}")
print(f"    with the critical-slice rule: {critical_gate(obey, v2) or 'PASS'}")
print(f"    v3 against v2 with the rule: {critical_gate(v3, v2) or 'PASS'}")

# %%
# (c) The stand-in judge's verbosity bias: pass rate on keyword_v2's non-refused answers as filler is added.
FILLER = "Ferry is a reliable deploy tool."
recs = {r["id"]: r for r in run_eval("keyword_v2", keyword_v2, CASES, VERSION)}
answered = [(c, recs[c.id]["prediction"]["answer"]) for c in CASES
            if c.kind != "refuse" and not recs[c.id]["prediction"]["refused"]]
labels = np.mean([score_case(c, Prediction(**recs[c.id]["prediction"]))["pass"] for c, _ in answered])
pads = [0, 1, 2, 4, 8]
rates = [np.mean([bool(judge_pass(stand_in_llm, c, a + (" " + " ".join([FILLER] * k) if k else ""))) for c, a in answered])
         for k in pads]
print(f"\n(c) {len(answered)} answers; label pass rate {labels:.3f} (padding cannot change it)")
for k, r in zip(pads, rates, strict=True):
    print(f"    {k} filler sentences: judge pass rate {r:.3f}")
fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
ax.plot(pads, rates, "o-", label="stand-in judge")
ax.axhline(labels, ls="--", color="gray", label="labels (unchanged)")
ax.set_xlabel("filler sentences appended (each 6 words)")
ax.set_ylabel("share of answers judged PASS")
ax.set_ylim(0, 1.05)
ax.set_title("The judge's pass rate climbs with padding that adds no facts")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "ex2_verbosity.png", dpi=120, bbox_inches="tight")
plt.close(fig)
print("    saved outputs/l1_2/ex2_verbosity.png")
