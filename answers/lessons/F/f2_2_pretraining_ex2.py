# %% [markdown]
# # F2.2 exercise 2 — solution: a language filter, a per-rule audit, and near-duplicates across splits
# Run: uv run python answers/lessons/F/f2_2_pretraining_ex2.py   (CPU, ~1 min; uses data/imdb/ like the lab)

# %%
from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
rng = np.random.default_rng(SEED)
T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "f2_2"
OUT.mkdir(parents=True, exist_ok=True)
N_PERM, BANDS, ROWS, SHINGLE, NGRAM_DECON, NEAR = 128, 32, 4, 5, 13, 0.8


def section(name: str) -> None:
    print(f"\n== {name} ==")


with gzip.open(ROOT / "data" / "imdb" / "imdb.json.gz", "rt", encoding="utf-8") as f:  # cached by the lab
    imdb = json.load(f)
crawl, bench = imdb["train"]["text"], imdb["test"]["text"]


# from labs/F/f2_2_pretraining.py (unchanged)
def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " ", text.lower())).strip()


def clean(text: str) -> str:
    text = re.sub(r"(<br\s*/?>\s*)+", "\n", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def shingles(text: str, k: int) -> set[str]:
    w = text.split()
    return {" ".join(w[i : i + k]) for i in range(max(1, len(w) - k + 1))}


PRIME = 4_294_967_311
ha = rng.integers(1, 2**32, N_PERM).astype(np.uint64)
hb = rng.integers(0, 2**32, N_PERM).astype(np.uint64)


def minhash(text: str) -> np.ndarray:
    x = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in shingles(text, SHINGLE)), dtype=np.uint64)
    return ((np.outer(x, ha) + hb) % PRIME).min(axis=0)


def ngrams(text: str, n: int) -> set[bytes]:
    w = text.split()
    return {hashlib.blake2b(" ".join(w[i : i + n]).encode("utf-8"), digest_size=8).digest()
            for i in range(len(w) - n + 1)}


def letter_ratio(text: str) -> float:
    return sum(c.isalpha() for c in text) / max(1, sum(not c.isspace() for c in text))


def quality(text: str) -> str | None:
    words = text.split()
    if len(words) < 30:
        return "too short"
    if letter_ratio(text) < 0.75:
        return "too few letters"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4 and len(set(lines)) / len(lines) < 0.7:
        return "repeated lines"
    if max(Counter(words).values()) / len(words) > 0.2:
        return "one dominant word"
    return None


def exact_dedup(texts: list[str]) -> list[int]:
    seen, keep = set(), []
    for i, s in enumerate(texts):
        h = hashlib.sha1(normalize(s).encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            keep.append(i)
    return keep


def lsh_pairs(sigs: np.ndarray) -> set[tuple[int, int]]:
    """Candidate pairs (row indices of sigs) that share at least one LSH band."""
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for j in range(len(sigs)):
        for band in range(BANDS):
            buckets[(band, sigs[j, band * ROWS : (band + 1) * ROWS].tobytes())].append(j)
    return {(x, y) for js in buckets.values() if len(js) > 1 for x in js for y in js if x < y}


# %%
# The lab's pipeline, unchanged, recording which rule removed each document.
section("the lab's pipeline, with the reason each document was removed")
removed_by: dict[str, list[int]] = defaultdict(list)
keep = exact_dedup(crawl)
docs = [normalize(crawl[i]) for i in keep]
sigs = np.stack([minhash(s) for s in docs])
near = [p for p in lsh_pairs(sigs) if (sigs[p[0]] == sigs[p[1]]).mean() >= NEAR]
drop = {max(p) for p in near}
removed_by["near duplicate"] = [i for j, i in enumerate(keep) if j in drop]
keep = [i for j, i in enumerate(keep) if j not in drop]
bench_grams: set[bytes] = set()
for s in bench:
    bench_grams |= ngrams(normalize(s), NGRAM_DECON)
contaminated = {i for i in keep if ngrams(normalize(crawl[i]), NGRAM_DECON) & bench_grams}
removed_by["contaminated"] = sorted(contaminated)
keep = [i for i in keep if i not in contaminated]
for i in keep:
    r = quality(clean(crawl[i]))
    if r:
        removed_by[r].append(i)
keep = [i for i in keep if quality(clean(crawl[i])) is None]
print(f"after the lab's pipeline: {len(keep):,} documents (the lab printed the same counts per stage)")
print("removed: " + ", ".join(f"{k} {len(v)}" for k, v in removed_by.items()))

# %%
# (a) A crude English detector: the fraction of a document's words among the 1,000 most frequent words of the
# deduplicated crawl. Words: lower-case runs of letters and apostrophes.
section("(a) language score: fraction of words among the crawl's 1,000 most frequent")
WORD = re.compile(r"[a-z']+")
dedup_ids = exact_dedup(crawl)
freq = Counter(w for i in dedup_ids for w in WORD.findall(normalize(crawl[i])))
top = {w for w, _ in freq.most_common(1_000)}


def english_score(text: str) -> float:
    w = WORD.findall(normalize(text))
    return sum(x in top for x in w) / max(1, len(w))


scores = np.array([english_score(crawl[i]) for i in keep])
print(f"top words: {[w for w, _ in freq.most_common(12)]}")
qs = np.quantile(scores, [0.0, 0.001, 0.01, 0.05, 0.5, 0.95, 1.0])
print("score quantiles  min {:.3f}  0.1% {:.3f}  1% {:.3f}  5% {:.3f}  median {:.3f}  95% {:.3f}  max {:.3f}".format(*qs))
mu, sd = scores.mean(), scores.std()
THRESH = 0.5
print(f"mean {mu:.3f}, sd {sd:.3f}; threshold {THRESH} = {(mu - THRESH) / sd:.1f} sd below the mean")
low = [keep[j] for j in np.argsort(scores)[:5]]
for i in low:
    print(f"  score {english_score(crawl[i]):.3f}: {clean(crawl[i])[:90]!r}")
removed_by["language < 0.5"] = [i for i in keep if english_score(crawl[i]) < THRESH]
print(f"documents below {THRESH}: {len(removed_by['language < 0.5'])}")
# Sanity check that the score separates languages: a few non-English sentences written for this check.
probe = {
    "German": "Der Film war viel zu lang und die Schauspieler haben mich nicht überzeugt, aber die Musik war schön.",
    "French": "Le film était beaucoup trop long et les acteurs ne m'ont pas convaincu, mais la musique était belle.",
    "Spanish": "La película fue demasiado larga y los actores no me convencieron, pero la música era bonita.",
    "English": "The film was far too long and the actors did not convince me, but the music was beautiful.",
}
print("probe sentences: " + ", ".join(f"{k} {english_score(v):.2f}" for k, v in probe.items()))
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.hist(scores, bins=80, color="#4C72B0")
ax.axvline(THRESH, color="#C44E52", ls="--", label=f"threshold {THRESH}")
ax.set_xlabel("fraction of words among the 1,000 most frequent")
ax.set_ylabel("documents")
ax.set_yscale("log")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "ex2_language_score.png", dpi=120)
print(f"histogram: outputs/f2_2/ex2_language_score.png")

# %%
# (b) Per-rule audit: 5 random removed documents per rule, printed for a human judgement.
section("(b) audit: 5 random removed documents per rule")
for rule, ids in removed_by.items():
    if not ids:
        print(f"[{rule}] nothing removed")
        continue
    pick = rng.choice(ids, size=min(5, len(ids)), replace=False)
    print(f"[{rule}] {len(ids)} removed; sample:")
    for i in pick:
        print(f"  #{i}: {clean(crawl[i])[:110]!r}")

# %%
# (c) The test split as a second crawl: how many of its documents near-duplicate a training document?
section("(c) test-split documents that near-duplicate a training document (MinHash J >= 0.8)")
t = time.perf_counter()
test_keep = exact_dedup(bench)
test_sigs = np.stack([minhash(normalize(bench[i])) for i in test_keep])
train_ids = exact_dedup(crawl)  # all distinct training reviews, before any filtering
train_sigs = np.stack([minhash(normalize(crawl[i])) for i in train_ids])
allsigs = np.concatenate([train_sigs, test_sigs])
n_tr = len(train_sigs)
cross = [(x, y) for x, y in lsh_pairs(allsigs) if x < n_tr <= y]  # one training row, one test row
hits = [(x, y) for x, y in cross if (allsigs[x] == allsigs[y]).mean() >= NEAR]
test_docs_hit = {y for _, y in hits}
print(f"~ {time.perf_counter() - t:.1f} s")
print(f"test: {len(bench):,} documents, {len(test_keep):,} after exact dedup within the test split")
print(f"cross-split LSH candidates {len(cross)}; pairs with estimated J >= {NEAR}: {len(hits)}; "
      f"test documents involved: {len(test_docs_hit)}")
exact_same = sum(normalize(crawl[train_ids[x]]) == normalize(bench[test_keep[y - n_tr]]) for x, y in hits)
print(f"of those pairs, {exact_same} are identical after normalization")
for x, y in hits[:3]:
    a, b = shingles(normalize(crawl[train_ids[x]]), SHINGLE), shingles(normalize(bench[test_keep[y - n_tr]]), SHINGLE)
    print(f"  true J {len(a & b) / len(a | b):.3f}: {clean(bench[test_keep[y - n_tr]])[:80]!r}")
print(f"\n~ elapsed: {time.perf_counter() - T0:.1f} s")
