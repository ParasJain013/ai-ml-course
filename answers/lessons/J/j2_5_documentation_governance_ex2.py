# %% [markdown]
# # J2.5 Documentation and governance — answer to exercise 2 (b) and (c)
# Run: uv run python answers/lessons/J/j2_5_documentation_governance_ex2.py   (CPU, ~10 s; needs data/adult/ from the lab)
# (a) is the learner's own P9 card: see the key for what it must contain.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 0
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation", "relationship",
        "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]
adult = pd.read_csv(ROOT / "data" / "adult" / "adult-all.csv", header=None, names=COLS, skipinitialspace=True)
adult["income"] = (adult["income"] == ">50K").astype(np.int64)


# (b) A privacy-budget tracker.
class BudgetExceeded(Exception):
    pass


class PrivateCounter:
    """Answers Laplace count queries on a dataframe and refuses any query that would exceed the total budget."""

    def __init__(self, df: pd.DataFrame, total_epsilon: float, seed: int = SEED) -> None:
        self.df, self.total, self.spent = df, total_epsilon, 0.0
        self.gen = np.random.default_rng(seed)

    def count(self, mask_fn, epsilon: float) -> float:
        if self.spent + epsilon > self.total + 1e-12:  # tolerance: 10 x 0.1 is 0.9999999999999999 in floats
            raise BudgetExceeded(f"spent {self.spent:.2f} of {self.total}; a query at {epsilon} would exceed it")
        self.spent += epsilon
        return float(mask_fn(self.df).sum() + self.gen.laplace(0.0, 1.0 / epsilon))  # sensitivity 1


pc = PrivateCounter(adult, total_epsilon=1.0)
answers = []
try:
    for i in range(20):
        answers.append(pc.count(lambda d: (d["income"] == 1) & (d["age"] >= 60), epsilon=0.1))
except BudgetExceeded as exc:
    print(f"(b) answered {len(answers)} queries, then refused: {exc}")
print(f"    mean of the {len(answers)} answers {np.mean(answers):.1f} (true 985): repeated queries average the noise "
      f"away, which is exactly why they must spend budget")

# (c) DP-SGD noise against batch size, at sigma = 4.
train_df, test_df = train_test_split(adult, test_size=0.25, stratify=adult["income"], random_state=SEED)
NUM = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
Xn = train_df[NUM].to_numpy(float)
mu, sd = Xn.mean(0), Xn.std(0)
X_tr = np.c_[(Xn - mu) / sd, np.ones(len(Xn))]
y_tr = train_df["income"].to_numpy(float)
X_te = np.c_[(test_df[NUM].to_numpy(float) - mu) / sd, np.ones(len(test_df))]
y_te = test_df["income"].to_numpy()


def dp_sgd(sigma: float, batch: int, steps: int, clip: float = 1.0, lr: float = 0.5) -> np.ndarray:
    gen = np.random.default_rng(SEED)
    w = np.zeros(X_tr.shape[1])
    for _ in range(steps):
        idx = gen.choice(len(X_tr), batch, replace=False)
        g = (1 / (1 + np.exp(-X_tr[idx] @ w)) - y_tr[idx])[:, None] * X_tr[idx]
        g = g / np.maximum(1.0, np.linalg.norm(g, axis=1, keepdims=True) / clip)
        w -= lr * (g.sum(0) + gen.normal(0.0, sigma * clip, size=w.shape)) / batch
    return w


print("(c) sigma 4, 600 steps; noise std in the averaged gradient = sigma * C / batch")
for batch in (32, 128, 512):
    acc = np.mean(((X_te @ dp_sgd(4.0, batch, 600)) > 0) == y_te)
    clean = np.mean(((X_te @ dp_sgd(0.0, batch, 600)) > 0) == y_te)
    print(f"    batch {batch:3d}: noise std {4.0 / batch:.4f}; accuracy {acc:.4f} (no noise {clean:.4f}, cost "
          f"{clean - acc:+.4f})")
