# %% [markdown]
# # J2.3 CI for ML — answer to exercise 2
# Run: uv run python answers/lessons/J/j2_3_ci_for_ml_ex2.py   (CPU, ~1 min; run labs/J/j2_3_ci_for_ml.py first)
# (a) a fairness gate, (b) how often the regression gate fails an equally good candidate, (c) a pass^k-aware cache.

# %%
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEED = 0
T0 = time.perf_counter()
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
REPO = ROOT / "outputs" / "j2_3" / "repo"
if not (REPO / "artifacts" / "candidate.skops").exists():
    sys.exit("Run labs/J/j2_3_ci_for_ml.py first: it writes the project this answer uses.")
sys.path.insert(0, str(REPO / "src"))
import project  # noqa: E402  (the lab project's shared code)

ev = project.load_split("eval")
tr = project.load_split("train")
y = ev["income"].to_numpy()

# (a) Fairness gate: |AUC(women) - AUC(men)| < 0.05, judged on the upper end of a bootstrap interval.
s = project.score("candidate", ev)
women, men = (ev["sex"] == "Female").to_numpy(), (ev["sex"] == "Male").to_numpy()
gen = np.random.default_rng(SEED)
gaps = []
for _ in range(500):
    i = gen.integers(0, len(y), len(y))
    w, m = i[women[i]], i[men[i]]
    gaps.append(roc_auc_score(y[w], s[w]) - roc_auc_score(y[m], s[m]))
gap = roc_auc_score(y[women], s[women]) - roc_auc_score(y[men], s[men])
lo, hi = np.quantile(gaps, [0.025, 0.975])
print(f"(a) AUC women {roc_auc_score(y[women], s[women]):.4f} (n = {women.sum()}), men "
      f"{roc_auc_score(y[men], s[men]):.4f} (n = {men.sum()}); gap {gap:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]")
print(f"    gate |gap| < 0.05 on the whole interval: {'pass' if max(abs(lo), abs(hi)) < 0.05 else 'FAIL'}")
print(f"    base rates: women {y[women].mean():.3f}, men {y[men].mean():.3f}")

# (b) Flakiness: 20 candidates that are as good as the champion by construction (the champion's recipe retrained on
# a different 95% subsample), each gated with its own bootstrap seed, at three margins.
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OrdinalEncoder  # noqa: E402


def make_model(features: list[str], max_iter: int = 60):
    """The lab's model recipe (labs/J/j2_3_ci_for_ml.py), monotonic in capital_gain and education_num."""
    num = [f for f in features if f in project.NUMERIC]
    cat = [f for f in features if f not in project.NUMERIC]
    mono = [1 if f in ("capital_gain", "education_num") else 0 for f in num] + [0] * len(cat)
    return Pipeline([
        ("encode", ColumnTransformer([("num", "passthrough", num),
                                      ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                       cat)])),
        ("model", HistGradientBoostingClassifier(categorical_features=list(range(len(num), len(num) + len(cat))),
                                                 monotonic_cst=mono, max_iter=max_iter, random_state=SEED)),
    ])


features = project.load_model("champion")[1]
s_champ = project.score("champion", ev)
fails = {0.0: 0, 0.002: 0, 0.005: 0}
lows = []
for k in range(20):
    sub = tr.sample(frac=0.95, random_state=100 + k)
    cand = make_model(features, max_iter=30).fit(sub[features], sub["income"])
    g, lo_k, _ = project.paired_auc_gap(y, cand.predict_proba(ev[features])[:, 1], s_champ, seed=200 + k)
    lows.append(lo_k)
    for margin in fails:
        fails[margin] += lo_k <= -margin
print(f"(b) 20 equally good candidates: lower ends of the interval from {min(lows):+.4f} to {max(lows):+.4f}")
for margin, n in fails.items():
    print(f"    margin {margin}: failed {n} of 20")

# (c) A cache whose key includes the sample index, so pass^3 makes three distinct calls per case.
cache: dict[str, str] = {}
calls = {"n": 0}


def fake_call(prompt: str, temperature: float, sample: int) -> str:
    calls["n"] += 1
    rng = np.random.default_rng(int(hashlib.sha256(f"{prompt}|{sample}".encode()).hexdigest(), 16) % 2**32)
    return "right" if rng.random() < 0.9 else "wrong"  # a model that is right 90% of the time at temperature 0.7


def cached(prompt: str, model: str, temperature: float, sample: int) -> str:
    key = hashlib.sha256(json.dumps([prompt, model, temperature, sample]).encode()).hexdigest()
    if key not in cache:
        cache[key] = fake_call(prompt, temperature, sample)
    return cache[key]


cases = [f"case {i}" for i in range(25)]
for run in (1, 2):
    before = calls["n"]
    pass_k = np.mean([all([cached(c, "m", 0.7, j) == "right" for j in range(3)]) for c in cases])  # list: no short-circuit
    print(f"(c) run {run}: pass^3 {pass_k:.2f}, new API calls {calls['n'] - before}, cache size {len(cache)}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
