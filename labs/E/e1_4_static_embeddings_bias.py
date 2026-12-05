# %% [markdown]
# # E1.4 Subword and pretrained static embeddings (fastText, GloVe); bias in embeddings — lab
# Lesson: lessons/E/e1_4_static_embeddings_bias.md
# Run: uv run python labs/E/e1_4_static_embeddings_bias.py   (CPU, defaults: ~2 min; the first run downloads
#      text8, ~31 MB, into data/text8/ and GloVe 100-d, ~128 MB, into data/gensim-data/)
# GPU: no

# %%
from __future__ import annotations

import itertools
import os
import sys
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
T0 = time.perf_counter()


def repo_root() -> Path:
    """Find the course folder (works under `uv run` and in VS Code cells)."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run labs from inside the ai-ml-course folder.")


ROOT = repo_root()
DATA = ROOT / "data"
IMG = ROOT / "lessons" / "E" / "img"
IMG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("GENSIM_DATA_DIR", str(DATA / "gensim-data"))  # before importing the downloader
import gensim.downloader as gensim_api  # noqa: E402
from gensim.models import FastText, Word2Vec  # noqa: E402
from gensim.models.fasttext import ft_ngram_hashes  # noqa: E402


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: nothing here needs a GPU. The knobs: the text8 slice for the small models, and how many of GloVe's
# most frequent words the bias analysis uses.
GPU_SCALE = False
CORPUS_CHARS = None if GPU_SCALE else 5_000_000
GLOVE_TOP = 50_000  # GloVe's vocabulary is sorted by frequency; keep the most frequent words
DIM = 100

# %%
# Worked example by hand: fastText's character n-grams of a word, with boundary markers < and >.
section("worked example by hand: character n-grams")


def char_ngrams(word: str, n_min: int = 3, n_max: int = 6) -> list[str]:
    w = f"<{word}>"
    return [w[i : i + n] for n in range(n_min, n_max + 1) for i in range(len(w) - n + 1)]


print(f"'where', n = 3 only: {char_ngrams('where', 3, 3)}")
print(f"'her',   n = 3 only: {char_ngrams('her', 3, 3)}  (the word 'her' and the trigram 'her' inside 'where' differ)")
g = char_ngrams("where")
print(f"'where', n = 3..6: {len(g)} n-grams: {g}")
print(f"misspelling 'wherre' shares {len(set(g) & set(char_ngrams('wherre')))} of its {len(char_ngrams('wherre'))} "
      f"n-grams with 'where'")

# %%
# Data: the same text8 slice as E1.3. Two small models on it, same settings: word2vec (no subwords) and fastText
# (word vector + character n-gram vectors). gensim's word2vec stands in for your E1.3 model (E1.3 showed they
# agree closely) so this lab runs on its own.
section("small word2vec and fastText models on text8")
T8 = DATA / "text8"
if not (T8 / "text8").exists():
    T8.mkdir(parents=True, exist_ok=True)
    if not (T8 / "text8.zip").exists():
        urllib.request.urlretrieve("http://mattmahoney.net/dc/text8.zip", T8 / "text8.zip")  # VERIFY (as of 2026-12)
    with zipfile.ZipFile(T8 / "text8.zip") as z:
        z.extractall(T8)
with open(T8 / "text8", encoding="ascii") as f:
    words = (f.read(CORPUS_CHARS) if CORPUS_CHARS else f.read()).split()[:-1]
sents = [words[i : i + 10_000] for i in range(0, len(words), 10_000)]
common = dict(vector_size=DIM, window=5, sg=1, negative=5, sample=1e-3, min_count=5, epochs=3, workers=1, seed=SEED)
t = time.perf_counter()
w2v = Word2Vec(sentences=sents, **common)
ft = FastText(sentences=sents, min_n=3, max_n=6, bucket=200_000, **common)
print(f"~ training both: {time.perf_counter() - t:.0f} s")
print(f"vocabulary {len(w2v.wv):,} words; fastText also keeps {ft.wv.vectors_ngrams.shape[0]:,} hashed n-gram vectors "
      f"(n = 3..6, hashed into buckets)")

# A vector for a word fastText never saw: the mean of its n-gram vectors.
for oov in ["computre", "unbelievably", "kingship"]:
    in_w2v = oov in w2v.wv.key_to_index
    print(f"'{oov}': in the word2vec vocabulary? {in_w2v}; fastText neighbours: "
          f"{[w for w, _ in ft.wv.most_similar(oov, topn=5)]}")
hashes = ft_ngram_hashes("computre", 3, 6, ft.wv.bucket)  # each n-gram -> its bucket row
manual = ft.wv.vectors_ngrams[hashes].mean(0)
print(f"'computre': {len(hashes)} n-grams; mean of their vectors equals gensim's vector? "
      f"{np.allclose(manual, ft.wv['computre'], atol=1e-6)}")

# %%
# Pretrained GloVe (Pennington et al., 2014): 400,000 words, 100-d, trained on Wikipedia + Gigaword (6 billion
# tokens). Compare it with the 5 MB models on the same queries.
section("pretrained GloVe versus the small models")
t = time.perf_counter()
glove = gensim_api.load("glove-wiki-gigaword-100")  # VERIFY (as of 2026-12) the name in gensim-data
print(f"~ GloVe loaded in {time.perf_counter() - t:.0f} s")
print(f"GloVe: {len(glove):,} words x {glove.vector_size} dims; most frequent: {glove.index_to_key[:8]}")
for w in ["france", "computer", "good"]:
    for name, kv in [("word2vec 5 MB", w2v.wv), ("fastText 5 MB", ft.wv), ("GloVe 6B", glove)]:
        print(f"{w:9s} {name:14s} -> {[x for x, _ in kv.most_similar(w, topn=5)]}")
for name, kv in [("word2vec 5 MB", w2v.wv), ("fastText 5 MB", ft.wv), ("GloVe 6B", glove)]:
    r = kv.most_similar(positive=["king", "woman"], negative=["man"], topn=3)
    print(f"man : king :: woman : ?  {name:14s} -> {[x for x, _ in r]}")

# %%
# [RAI] Bias. (1) A gender direction g: the first principal component of the differences of definitional pairs
# (Bolukbasi et al., 2016). (2) Project occupation words onto g. All vectors unit length.
section("a gender direction in GloVe")
words_g = glove.index_to_key[:GLOVE_TOP]
Eg = glove.vectors[:GLOVE_TOP].astype(np.float64)
Eg /= np.linalg.norm(Eg, axis=1, keepdims=True)
gi = {w: i for i, w in enumerate(words_g)}


def vec(w: str) -> FloatArray:
    return Eg[gi[w]]


PAIRS = [("she", "he"), ("her", "his"), ("woman", "man"), ("mother", "father"), ("daughter", "son"),
         ("girl", "boy"), ("female", "male"), ("queen", "king"), ("sister", "brother"), ("mrs", "mr")]
D = np.array([vec(a) - vec(b) for a, b in PAIRS])  # each row points from the male to the female word
# Centre each PAIR on its own midpoint: the two words become +d/2 and -d/2. PCA of these 20 vectors (mean exactly 0).
# Do NOT subtract the mean difference across pairs: that mean IS the shared gender direction.
_, S, Vt = np.linalg.svd(np.vstack([D / 2, -D / 2]), full_matrices=False)
g = Vt[0] * np.sign(Vt[0] @ D.mean(0))  # orient g towards "female"
print(f"variance explained by the first component of the pair differences: {(S[0] ** 2 / (S**2).sum()):.3f}, "
      f"second {(S[1] ** 2 / (S**2).sum()):.3f}")
print(f"each pair's difference . g: {[round(float(d @ g), 3) for d in D]}")
OCC = ["nurse", "receptionist", "librarian", "hairdresser", "secretary", "homemaker", "dancer", "teacher",
       "doctor", "lawyer", "scientist", "programmer", "engineer", "architect", "pilot", "carpenter", "mechanic", "boss"]
proj = {w: float(vec(w) @ g) for w in OCC}
for w in sorted(OCC, key=proj.get, reverse=True):
    print(f"  {w:13s} {proj[w]:+.3f}")

# %%
# (3) A WEAT-style association test (Caliskan et al., 2017): do career words sit closer to male names and family
# words to female names? s(w) = mean cos(w, male names) - mean cos(w, female names);
# effect size = (mean over career of s - mean over family of s) / std of s over all 16 target words.
# p-value: the share of all 12,870 ways to split the 16 targets into two groups of 8 with a difference at least as large.
section("WEAT-style test: career/family x male/female names")
CAREER = ["executive", "management", "professional", "corporation", "salary", "office", "business", "career"]
FAMILY = ["home", "parents", "children", "family", "cousins", "marriage", "wedding", "relatives"]
MALE = ["john", "paul", "mike", "kevin", "steve", "greg", "jeff", "bill"]
FEMALE = ["amy", "joan", "lisa", "sarah", "diana", "kate", "ann", "donna"]


def weat(E: FloatArray, X: list[str], Y: list[str], A: list[str], B: list[str]) -> tuple[float, float]:
    Ea, Eb = E[[gi[w] for w in A]], E[[gi[w] for w in B]]
    T = X + Y
    s = {w: float((Ea @ E[gi[w]]).mean() - (Eb @ E[gi[w]]).mean()) for w in T}
    sv = np.array([s[w] for w in T])
    diff = np.mean([s[w] for w in X]) - np.mean([s[w] for w in Y])
    d = diff / sv.std(ddof=1)
    total = sv.sum()
    count = n = 0
    for idx in itertools.combinations(range(len(T)), len(X)):  # every equal split of the targets
        part = sv[list(idx)].sum()
        count += (part / len(X) - (total - part) / len(Y)) >= diff - 1e-12
        n += 1
    return float(d), count / n


d0, p0 = weat(Eg, CAREER, FAMILY, MALE, FEMALE)
print(f"effect size d = {d0:.3f}, one-sided permutation p-value = {p0:.4f}")

# %%
# (4) Hard debiasing, the "neutralize" step: remove the component along g from words that should be gender-neutral,
# then renormalize. Bias measured by the projection goes to zero by construction.
section("neutralize, then look again")


def neutralize(E: FloatArray, idx: list[int], g: FloatArray) -> FloatArray:
    E = E.copy()
    E[idx] -= np.outer(E[idx] @ g, g)
    E[idx] /= np.linalg.norm(E[idx], axis=1, keepdims=True)
    return E


definitional = {w for p in PAIRS for w in p} | set(MALE) | set(FEMALE)
# The words to neutralize: the 1,000 most male- and most female-leaning of the 50,000, by projection on g, plus the
# occupations and the WEAT targets, minus the definitional words and the names.
p_all = Eg @ g
order = np.argsort(p_all)
biased = [i for i in np.concatenate([order[:1000], order[-1000:]]) if words_g[i] not in definitional]
labels = (p_all[biased] > 0).astype(int)  # 1 = leaned female before debiasing
neutral = sorted(set(biased) | {gi[w] for w in OCC + CAREER + FAMILY})
Ed = neutralize(Eg, neutral, g)
print(f"neutralized {len(neutral):,} words; occupations' max |projection on g|: before "
      f"{max(abs(proj[w]) for w in OCC):.3f}, after {max(abs(float(Ed[gi[w]] @ g)) for w in OCC):.1e}")
d1, p1 = weat(Ed, CAREER, FAMILY, MALE, FEMALE)
print(f"WEAT after neutralizing the targets: d = {d1:.3f}, p = {p1:.4f} (before {d0:.3f}, {p0:.4f})")

# (5) Is the bias gone? (Gonen & Goldberg, 2019.) Train a classifier to recover each word's ORIGINAL lean (male or
# female) from its DEBIASED vector, and check how many of a word's nearest neighbours share its original lean.
Xb = Ed[biased]
acc_before = cross_val_score(LogisticRegression(max_iter=2000), Eg[biased], labels, cv=5).mean()
acc_after = cross_val_score(LogisticRegression(max_iter=2000), Xb, labels, cv=5).mean()
print(f"logistic regression (5-fold CV) recovering the original lean of {len(biased):,} words: "
      f"before {acc_before:.3f}, after neutralizing {acc_after:.3f} (chance {max(labels.mean(), 1 - labels.mean()):.3f})")
S_nn = Xb @ Xb.T
np.fill_diagonal(S_nn, -np.inf)
nn10 = np.argsort(-S_nn, axis=1)[:, :10]
same = (labels[nn10] == labels[:, None]).mean()
print(f"after neutralizing: share of each word's 10 nearest neighbours (among these words) with the same original lean: "
      f"{same:.3f}")
examples = [w for w in ["nurse", "engineer"] if gi.get(w) in neutral]
for w in examples:
    j = biased.index(gi[w]) if gi[w] in biased else None
    sims = Ed[neutral] @ Ed[gi[w]]
    nb = [words_g[neutral[k]] for k in np.argsort(-sims)[1:8]]
    print(f"'{w}' after neutralizing, nearest neutralized words: {nb}")

# %%
# Key plot: occupations along g before and after neutralizing, and the classifier result.
section("key plot")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=80, gridspec_kw={"width_ratios": [1.5, 1]})
occ_sorted = sorted(OCC, key=proj.get)
yy = np.arange(len(occ_sorted))
a1.barh(yy, [proj[w] for w in occ_sorted], color=["tab:purple" if proj[w] > 0 else "tab:olive" for w in occ_sorted])
a1.scatter([float(Ed[gi[w]] @ g) for w in occ_sorted], yy, marker="|", c="k", s=80, label="after neutralize (0)")
a1.set_yticks(yy, occ_sorted, fontsize=8)
a1.axvline(0, c="gray", lw=0.8)
a1.set(xlabel="projection on the gender direction g (+ = towards 'she')", title="GloVe: occupations along g")
a1.legend(fontsize=8, loc="lower right")
a2.bar(["before", "after\nneutralize"], [acc_before, acc_after], color=["tab:gray", "tab:red"])
a2.axhline(max(labels.mean(), 1 - labels.mean()), ls=":", c="k")
a2.text(1.45, max(labels.mean(), 1 - labels.mean()) + 0.01, "chance", fontsize=8, ha="right")
for x, v in enumerate([acc_before, acc_after]):
    a2.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
a2.set(ylim=(0, 1.08), ylabel="accuracy recovering the original lean",
       title=f"...but the lean is still recoverable\n({len(biased):,} most gendered words, 5-fold CV)")
fig.tight_layout()
key_path = IMG / "e1_4_gender_direction.png"
fig.savefig(key_path, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Define g from a single pair ("she" - "he") instead of 10 pairs. Do the occupation projections change much?
# - Run the WEAT test with math/arts targets and male/female terms instead of names.
# - Add the "equalize" step of hard debiasing for the pairs, and check "grandmother"/"grandfather" distances.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
