# %% [markdown]
# # J2.2 Monitoring and drift — answer to exercise 2
# Run: uv run python answers/lessons/J/j2_2_monitoring_drift_ex2.py   (CPU, ~40 s; needs data/adult/ from the lab)
# (a) a calibration check on delayed labels; (b) Bonferroni versus Benjamini-Hochberg on 30 features.

# %%
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

SEED = 0
T0 = time.perf_counter()
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation", "relationship",
        "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]
X_COLS = NUMERIC + CATEGORICAL
WINDOW, N_WEEKS, LABEL_DELAY, N_BOOT = 1_500, 12, 2, 1_000

# Same data, model and injected changes as the lab (labs/J/j2_2_monitoring_drift.py).
adult = pd.read_csv(ROOT / "data" / "adult" / "adult-all.csv", header=None, names=COLS, skipinitialspace=True)
adult["income"] = (adult["income"] == ">50K").astype(np.int64)
adult = adult[X_COLS + ["income"]].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
train, pool = adult.iloc[:6_000], adult.iloc[9_000:].reset_index(drop=True)


def make_week(week: int) -> pd.DataFrame:
    w = pool.iloc[(week - 1) * WINDOW:week * WINDOW].copy().reset_index(drop=True)
    g = np.random.default_rng(SEED + week)
    if week in {4, 5}:
        w["hours_per_week"] = (w["hours_per_week"] + 8).clip(1, 99)
    if week in {7, 8}:
        w.loc[g.random(len(w)) < 0.4, "occupation"] = "Gig-platform"
    if week in {10, 11, 12}:
        married_pos = (w["marital_status"] == "Married-civ-spouse") & (w["income"] == 1)
        w.loc[married_pos & (g.random(len(w)) < 0.5), "income"] = 0
    return w


model = Pipeline([
    ("encode", ColumnTransformer([("num", "passthrough", NUMERIC),
                                  ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                                   CATEGORICAL)])),
    ("model", HistGradientBoostingClassifier(categorical_features=list(range(5, 12)), random_state=SEED)),
]).fit(train[X_COLS], train["income"])

# (a) Calibration check: when week k's labels arrive (report week k + 2), compare the realized positive rate with
# the mean predicted probability. Under calibration, the realized count of positives is a sum of independent
# Bernoulli(p_i) draws, so simulate that sum to get the interval (a parametric bootstrap).
print("(a) calibration check on delayed labels")
for k in range(1, N_WEEKS + 1):
    w = make_week(k)
    probs = model.predict_proba(w[X_COLS])[:, 1]
    g = np.random.default_rng(SEED + 100 + k)
    sims = (g.random((N_BOOT, len(probs))) < probs).mean(axis=1)  # (N_BOOT,) positive rates if calibrated
    lo, hi = np.quantile(sims, [0.025, 0.975])
    realized = w["income"].mean()
    flag = "ALERT" if not lo <= realized <= hi else "-"
    print(f"    week {k:2d} (known in report week {k + LABEL_DELAY:2d}): mean predicted {probs.mean():.3f} "
          f"[{lo:.3f}, {hi:.3f}], realized {realized:.3f}  {flag}")

# (b) Bonferroni versus Benjamini-Hochberg: weekly false-alarm rate with no drift, power with one shifted feature.
print("(b) 30 features, KS tests, 500 simulated weeks each")
rng = np.random.default_rng(SEED)
N_FEATURES, ALPHA, TRIALS = 30, 0.05, 500


def bh_reject(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg step-up at false discovery rate q. p (d,) -> boolean rejections (d,)."""
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    reject = np.zeros(len(p), dtype=bool)
    if passed.any():
        reject[order[:np.flatnonzero(passed).max() + 1]] = True  # everything up to the largest passing rank
    return reject


for shift in (0.0, 0.2):
    any_bonf = any_bh = hit_bonf = hit_bh = 0
    for _ in range(TRIALS):
        ref = rng.standard_normal((3_000, N_FEATURES))
        cur = rng.standard_normal((WINDOW, N_FEATURES))
        cur[:, 0] += shift  # feature 0 drifts (or not)
        p = np.array([stats.ks_2samp(ref[:, j], cur[:, j]).pvalue for j in range(N_FEATURES)])
        bonf, bh = p < ALPHA / N_FEATURES, bh_reject(p, ALPHA)
        noise = slice(1, None) if shift else slice(None)
        any_bonf += bonf[noise].any()
        any_bh += bh[noise].any()
        hit_bonf += bonf[0]
        hit_bh += bh[0]
    if shift == 0.0:
        print(f"    no drift: weeks with a false alarm, Bonferroni {any_bonf / TRIALS:.3f}, BH {any_bh / TRIALS:.3f}")
    else:
        print(f"    feature 0 shifted by {shift} sd: power Bonferroni {hit_bonf / TRIALS:.3f}, BH {hit_bh / TRIALS:.3f}; "
              f"weeks with a false alarm on the other 29: Bonferroni {any_bonf / TRIALS:.3f}, BH {any_bh / TRIALS:.3f}")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
