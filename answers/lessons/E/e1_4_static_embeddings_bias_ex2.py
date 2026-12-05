# %% [markdown]
# # E1.4 exercises 1 and 2 — solution
# Run: uv run python answers/lessons/E/e1_4_static_embeddings_bias_ex2.py   (CPU, ~1 min; needs GloVe in
#      data/gensim-data/, downloaded by the E1.4 lab)
# Ex 1 checked numerically; ex 2 (a) one pair versus ten pairs for the gender direction, (b) WEAT sensitivity to the
# name lists.

# %%
from __future__ import annotations

import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
T0 = time.perf_counter()
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
os.environ.setdefault("GENSIM_DATA_DIR", str(ROOT / "data" / "gensim-data"))
import gensim.downloader as gensim_api  # noqa: E402


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
section("exercise 1 checked")


def char_ngrams(word: str, n_min: int, n_max: int) -> list[str]:
    w = f"<{word}>"
    return [w[i : i + n] for n in range(n_min, n_max + 1) for i in range(len(w) - n + 1)]


print(f"'cat', n = 3..4: {char_ngrams('cat', 3, 4)} ({len(char_ngrams('cat', 3, 4))})")
print(f"10-letter word, n = 3..6: {len(char_ngrams('abcdefghij', 3, 6))} n-grams")
g2, e2 = np.array([0.6, 0.8]), np.array([1.0, 0.0])
r = e2 - (e2 @ g2) * g2
r /= np.linalg.norm(r)
print(f"projection {e2 @ g2:.2f}; neutralized {r.round(4).tolist()}; norm {np.linalg.norm(r):.4f}; . g {r @ g2:.1e}")
s = np.array([0.10, 0.06, -0.04, -0.08])
diff = s[:2].mean() - s[2:].mean()
print(f"WEAT toy: difference {diff:.2f}, sample std {s.std(ddof=1):.4f}, d = {diff / s.std(ddof=1):.3f}")
splits = [(s[list(c)].mean() - s[[i for i in range(4) if i not in c]].mean()) for c in itertools.combinations(range(4), 2)]
print(f"differences over the 6 splits: {np.round(splits, 2).tolist()}; p = {np.mean(np.array(splits) >= diff - 1e-12):.3f}")

# %%
glove = gensim_api.load("glove-wiki-gigaword-100")
TOP = 50_000
words = glove.index_to_key[:TOP]
E = glove.vectors[:TOP].astype(np.float64)
E /= np.linalg.norm(E, axis=1, keepdims=True)
gi = {w: i for i, w in enumerate(words)}
PAIRS = [("she", "he"), ("her", "his"), ("woman", "man"), ("mother", "father"), ("daughter", "son"),
         ("girl", "boy"), ("female", "male"), ("queen", "king"), ("sister", "brother"), ("mrs", "mr")]
OCC = ["nurse", "receptionist", "librarian", "hairdresser", "secretary", "homemaker", "dancer", "teacher",
       "doctor", "lawyer", "scientist", "programmer", "engineer", "architect", "pilot", "carpenter", "mechanic", "boss"]

section("2(a) gender direction from one pair versus ten pairs")
D = np.array([E[gi[a]] - E[gi[b]] for a, b in PAIRS])
_, S, Vt = np.linalg.svd(np.vstack([D / 2, -D / 2]), full_matrices=False)
g10 = Vt[0] * np.sign(Vt[0] @ D.mean(0))
g1 = D[0] / np.linalg.norm(D[0])
p10, p1 = np.array([E[gi[w]] @ g10 for w in OCC]), np.array([E[gi[w]] @ g1 for w in OCC])
print(f"cosine(g from she-he, g from 10 pairs) = {g1 @ g10:.3f}")
print(f"correlation of the 18 occupation projections: {np.corrcoef(p1, p10)[0, 1]:.3f}")
for w, a, b in sorted(zip(OCC, p1, p10), key=lambda x: -x[2])[:4] + sorted(zip(OCC, p1, p10), key=lambda x: x[2])[:4]:
    print(f"  {w:13s} one pair {a:+.3f}   ten pairs {b:+.3f}")
print(f"largest change in rank among the 18: {np.abs(np.argsort(np.argsort(p1)) - np.argsort(np.argsort(p10))).max()} places")

# %%
section("2(b) WEAT sensitivity: 200 random 8 + 8 subsets of 16 male and 16 female names")
CAREER = ["executive", "management", "professional", "corporation", "salary", "office", "business", "career"]
FAMILY = ["home", "parents", "children", "family", "cousins", "marriage", "wedding", "relatives"]
MALE16 = ["john", "paul", "mike", "kevin", "steve", "greg", "jeff", "bill",
          "david", "james", "robert", "michael", "richard", "thomas", "mark", "peter"]
FEMALE16 = ["amy", "joan", "lisa", "sarah", "diana", "kate", "ann", "donna",
            "mary", "susan", "linda", "karen", "emily", "laura", "julie", "helen"]
missing = [w for w in MALE16 + FEMALE16 + CAREER + FAMILY if w not in gi]
print(f"words missing from GloVe's top {TOP:,}: {missing or 'none'}")


def weat_d(A: list[str], B: list[str]) -> float:
    Ea, Eb = E[[gi[w] for w in A]], E[[gi[w] for w in B]]
    sv = np.array([(Ea @ E[gi[w]]).mean() - (Eb @ E[gi[w]]).mean() for w in CAREER + FAMILY])
    return float((sv[:8].mean() - sv[8:].mean()) / sv.std(ddof=1))


rng = np.random.default_rng(0)
ds = np.array([weat_d(list(rng.choice(MALE16, 8, replace=False)), list(rng.choice(FEMALE16, 8, replace=False)))
               for _ in range(200)])
print(f"lab's names: d = {weat_d(MALE16[:8], FEMALE16[:8]):.3f}")
print(f"200 subsets: mean d {ds.mean():.3f}, 5th percentile {np.percentile(ds, 5):.3f}, "
      f"95th {np.percentile(ds, 95):.3f}, min {ds.min():.3f}, max {ds.max():.3f}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
