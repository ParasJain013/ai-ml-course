# E1.3 word2vec (skip-gram with negative sampling) from scratch, and embedding geometry

**Core** · Part E, week E1 (course week 19) · ~4 h (including ~1 h for the paper) · Lab:
[`labs/E/e1_3_word2vec.py`](../../labs/E/e1_3_word2vec.py) · Paper:
[`papers/2013_word2vec.md`](../../papers/2013_word2vec.md)

## Why it matters

In E1.2 every word was its own column: "good" and "great" were as unrelated as "good" and "carburettor". word2vec
learns a short dense vector per word (100 numbers instead of 30,000 mostly-zero ones) in which words used in similar
contexts end up close together. That one idea, a learned lookup table of vectors trained by predicting context, is the
**embedding layer** at the bottom of every model from E2 onwards, including every transformer; and "find the nearest
vectors by cosine similarity" is the core operation of semantic search and RAG (I2.1). Building it from scratch also
gives you your first full gradient derivation for a model with two weight matrices, checked against finite
differences and autograd.

## Prerequisite check

- Can you compute a dot product, a norm and a cosine similarity, and explain what cosine 0 means? If not, revisit
  [A1.5](../A/a1_5_vectors.md).
- Can you differentiate $-\ln\sigma(z)$ with respect to $z$, use the chain rule through a dot product, and check a
  gradient with central differences? If not, revisit [A4.1](../A/a4_1_derivatives.md) and
  [A4.3](../A/a4_3_chain_rule_graphs.md).
- Can you sample from a categorical distribution with a cumulative sum and `searchsorted`? If not, revisit
  [A5.2](../A/a5_2_common_distributions.md).
- Do you know why a softmax over $V$ classes costs $O(V)$ per example? If not, revisit
  [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Can you use `nn.Embedding` and run PCA with an SVD? If not, revisit [C2.1](../C/c2_1_tensors_autograd_modules.md)
  and [B5.4](../B/b5_4_pca.md).
- Have you built a vocabulary from a corpus ([E1.1](e1_1_text_preprocessing.md))?

## Intuition

**One-hot vectors know nothing.** Write each word as a vector of length $V$ with a single 1. Any two different words have
dot product 0: cosine similarity 0, the same distance apart. Nothing in the representation says "good" is closer to
"great" than to "carburettor". A model has to learn every word separately.

**"A word is known by the company it keeps"** (J. R. Firth, 1957). This is the **distributional hypothesis**: words
that appear in similar contexts have similar meanings. "Paris" and "Berlin" both appear near "capital", "city",
"mayor"; "three" and "four" both appear before plural nouns. So if we can learn vectors that are good at predicting a
word's neighbours, words with similar neighbours will be forced to have similar vectors.

**Skip-gram** turns this into a training task: take each word in the text as a **centre**, and for each word within a
few positions of it (its **context**), ask the model "is this a real neighbour?". Every word gets two vectors: $\mathbf{u}$
for when it is the centre, $\mathbf{v}$ for when it is the context. The score of a (centre, context) pair is the dot product
$\mathbf{u}\cdot\mathbf{v}$: high means "likely neighbours".

**Negative sampling** makes it cheap. The obvious loss is a softmax over all $V$ words ("which of the 12,515 words is
the neighbour?"), which costs $V$ dot products per pair. Instead, for every real pair, draw $K$ random words (the
**negatives**, here $K = 5$) and train a binary classifier: push $\sigma(\mathbf{u}\cdot\mathbf{v}_{\text{real}})$ towards 1 and
each $\sigma(\mathbf{u}\cdot\mathbf{v}_{\text{random}})$ towards 0. Six dot products instead of 12,515.

**Two tricks with frequencies.** "the" and "of" appear next to everything and teach little, so **subsampling** randomly
drops very frequent words (on our corpus, only 12% of the occurrences of "the" are kept). And negatives are drawn not
in proportion to a word's count but to count$^{0.75}$: this flattens the distribution so rare words are drawn as negatives
more often than their frequency alone would give. (Both are empirical choices from the original papers; they help in
practice, nobody derived them.)

> **Bridge:** an embedding table is a key–value store from a word id to a learned vector, like a Postgres table
> `embeddings(id int primary key, vec float[100])`; `nn.Embedding(V, d)` is that table, and a lookup is
> `SELECT vec WHERE id = ?`. Nearest neighbours by cosine is what pgvector's `<=>` operator computes (I2.2).
> **Where it breaks:** a database row holds what you wrote into it; an embedding row is *learned*, and it is only
> meaningful relative to the other rows (rotate all of them and nothing changes). Two separately trained tables are not
> comparable row by row, even for the same word.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $V$ | vocabulary size | integer |
| $d$ | embedding dimension (100 here) | integer |
| $\mathbf{W}_\text{in}$ | centre-word vectors; row $c$ is $\mathbf{u}_c$ | `(V, d)` |
| $\mathbf{W}_\text{out}$ | context-word vectors; row $o$ is $\mathbf{v}_o$ | `(V, d)` |
| $c$, $o$ | ids of a centre word and of one of its true context words | integers |
| $n_1, \dots, n_K$ | ids of $K$ negative words drawn from the noise distribution | integers |
| $\sigma(z)$ | sigmoid $1/(1+e^{-z})$; note $1 - \sigma(z) = \sigma(-z)$ | scalar |
| $f_w$ | relative frequency of word $w$ in the corpus | scalar |
| $t$ | subsampling threshold ($10^{-3}$ here) | scalar |
| $P_n(w)$ | noise distribution for negatives | `(V,)` |

**The loss for one (centre, context) pair and its $K$ negatives:**

$$L = -\ln\sigma(\mathbf{u}_c\cdot\mathbf{v}_o) \;-\; \sum_{k=1}^{K}\ln\sigma(-\mathbf{u}_c\cdot\mathbf{v}_{n_k}).$$

The first term is the log-loss (B2.1) of labelling the true pair "1"; each term of the sum is the log-loss of labelling
a negative pair "0" (because $1 - \sigma(z) = \sigma(-z)$). The total loss is the average of $L$ over all pairs.

**The gradients.** Two scalar facts (A4.1): $\frac{d}{dz}\big[-\ln\sigma(z)\big] = \sigma(z) - 1$ and
$\frac{d}{dz}\big[-\ln\sigma(-z)\big] = \sigma(z)$. Write $s_o = \sigma(\mathbf{u}_c\cdot\mathbf{v}_o)$ and
$s_k = \sigma(\mathbf{u}_c\cdot\mathbf{v}_{n_k})$. The gradient of a dot product $\mathbf{u}\cdot\mathbf{v}$ with respect to
$\mathbf{u}$ is $\mathbf{v}$, and with respect to $\mathbf{v}$ is $\mathbf{u}$. The chain rule (A4.3) gives

$$\frac{\partial L}{\partial\mathbf{u}_c} = (s_o - 1)\,\mathbf{v}_o + \sum_{k} s_k\,\mathbf{v}_{n_k}, \qquad
\frac{\partial L}{\partial\mathbf{v}_o} = (s_o - 1)\,\mathbf{u}_c, \qquad
\frac{\partial L}{\partial\mathbf{v}_{n_k}} = s_k\,\mathbf{u}_c.$$

Read them as forces. $s_o - 1$ is negative, so a gradient step ($-$lr × gradient) moves $\mathbf{u}_c$ *towards*
$\mathbf{v}_o$, harder the less sure the model is ($s_o$ far from 1). Each negative pushes $\mathbf{u}_c$ *away* from
$\mathbf{v}_{n_k}$ in proportion to $s_k$, how much the model wrongly believes the random pair. Only $1 + 1 + K$ rows of
the two matrices change per pair.

**Before training.** $\mathbf{W}_\text{out}$ starts at zero, so every dot product is 0, every $\sigma$ is $0.5$ and
$L = (1 + K)\ln 2 = 4.159$ for $K = 5$: the loss of a model that knows nothing.

**Subsampling.** Keep each occurrence of word $w$ with probability $\min\big(1, \sqrt{t/f_w}\big)$. A word with $f_w \le t$ is
always kept; "the" ($f = 0.0675$ in our corpus) is kept with probability $\sqrt{0.001/0.0675} = 0.122$. (The papers and
the reference C code use slightly different versions of this formula; VERIFY if you need to match one exactly.)

**Noise distribution.** $P_n(w) = \text{count}_w^{0.75} / \sum_{w'}\text{count}_{w'}^{0.75}$.

**Cosine similarity and analogies.** Neighbours of $w$: the words with the largest
$\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert}$, using rows of
$\mathbf{W}_\text{in}$ (the usual choice). "$a$ is to $b$ as $c$ is to ?": the word whose vector is most cosine-similar to
$\mathbf{u}_b - \mathbf{u}_a + \mathbf{u}_c$, **excluding $a$, $b$ and $c$ themselves** (the nearest word to the query is very
often $b$ or $c$; without the exclusion, analogies look far worse).

## Worked example by hand

$d = 2$, one centre vector, its true context and one negative ($K = 1$):
$\mathbf{u} = (0.5, 1)$, $\mathbf{v}_o = (1, 0.5)$, $\mathbf{v}_n = (-0.5, 1)$.

1. Scores: $\mathbf{u}\cdot\mathbf{v}_o = 0.5 + 0.5 = 1$, so $s_o = \sigma(1) = 0.7311$.
   $\mathbf{u}\cdot\mathbf{v}_n = -0.25 + 1 = 0.75$, so $s_n = \sigma(0.75) = 0.6792$: the model wrongly thinks the negative
   is likely.
2. Loss: $-\ln 0.7311 - \ln(1 - 0.6792) = 0.3133 + 1.1369 = 1.4501$. Most of it comes from the negative.
3. Gradients:
   - $\partial L/\partial\mathbf{u} = (0.7311 - 1)(1, 0.5) + 0.6792(-0.5, 1) = (-0.2689 - 0.3396,\; -0.1345 + 0.6792) = (-0.6085, 0.5447)$
   - $\partial L/\partial\mathbf{v}_o = -0.2689\,(0.5, 1) = (-0.1345, -0.2689)$
   - $\partial L/\partial\mathbf{v}_n = 0.6792\,(0.5, 1) = (0.3396, 0.6792)$
4. A step with learning rate 1 would move $\mathbf{u}$ to $(1.1085, 0.4553)$: towards $\mathbf{v}_o$ (more of its first
   coordinate) and away from $\mathbf{v}_n$ (less of the second).

**Subsampling** with $t = 0.001$: a word with $f = 0.04$ is kept with probability $\sqrt{0.001/0.04} = 0.158$; a word with
$f = 0.001$ or less is always kept.

**Noise distribution** for counts (100, 10, 1): unigram probabilities $(0.901, 0.090, 0.009)$. Raised to $0.75$: $100^{0.75} =
31.62$, $10^{0.75} = 5.62$, $1^{0.75} = 1$, total 38.25, so $(0.827, 0.147, 0.026)$. The rarest word is drawn almost 3
times as often as its frequency alone would give.

```text
== worked example by hand ==
u.v_o = 1.0000, sigma = 0.7311; u.v_n = 0.7500, sigma = 0.6792
loss = -ln 0.7311 - ln (1 - 0.6792) = 1.4501
dL/du = [-0.6085, 0.5447], dL/dv_o = [-0.1345, -0.2689], dL/dv_neg = [0.3396, 0.6792]
subsampling, t = 0.001: keep probability sqrt(t / f) for f = 0.04 is 0.158; for f = 0.001 it is 1.000
counts [100, 10, 1]: unigram [0.901, 0.09, 0.009], ^(3/4) [0.827, 0.147, 0.026]
```

## Key plot

![Left: the skip-gram training loss per pair falls from about 4.0, just below the know-nothing level (1 + K) ln 2 = 4.16, to 2.5 over about 9,000 batches, quickly at first and then slowly. Right: a 2-D PCA of 26 word vectors: countries cluster at the top, capitals in the middle, past-tense verbs at the bottom left, and the number words form a tight group far to the right](img/e1_3_loss_pca.png)

Nobody told the model what a country, a number or a verb is; it learned groups from co-occurrence alone, in 2 minutes on
5 MB of text. Note the capitals sit between the countries and the rest, not in a neat parallel copy of them: with this
little data, the geometry is rough.

## From scratch in NumPy

**The loss and gradients** for one centre word, its context and $K$ negatives, exactly as derived:

```python
def sgns_loss_grads(u, v_o, v_neg):                     # u (d,), v_o (d,), v_neg (K, d)
    s_o, s_n = sigmoid(u @ v_o), sigmoid(v_neg @ u)
    loss = -np.log(s_o) - np.sum(np.log(1 - s_n))
    return loss, (s_o - 1) * v_o + s_n @ v_neg, (s_o - 1) * u, s_n[:, None] * u[None, :]
```

**Gradient check** (A4.1) with random $d = 5$, $K = 3$ and central differences, $h = 10^{-6}$:

```text
== gradient check against finite differences ==
dL/du      max relative error 1.4e-10
dL/dv_o    max relative error 4.4e-10
dL/dv_neg  max relative error 9.1e-10
```

Relative errors near $10^{-10}$: the formulas are right (a wrong sign or a missing term gives errors near 1).

**Data.** `text8` is the first 100 MB of an English Wikipedia dump, cleaned to lowercase letters and single spaces
(numbers spelled out, no punctuation). The CPU default uses its first 5 MB.

```text
== data: text8 ==
5 MB of text, 846,986 words, 47,046 distinct; vocabulary (count >= 5, at most 20,000): 12,515 words covering 93.5% of the corpus
most frequent: ['the', 'of', 'and', 'one', 'in', 'a', 'to', 'zero', 'nine', 'is', 'two', 'as']
```

("zero", "nine", "one" are frequent because text8 spells out every digit, including in dates.)

**Training pairs.** For each epoch: subsample, then for every kept centre word draw a window size $b$ between 1 and 5 and
emit a pair with every word up to $b$ positions away (so closer words are paired more often). The lab builds all pairs
of an epoch at once with array offsets instead of a Python loop over words, then shuffles them:

```python
def make_pairs(corpus, gen):
    kept = corpus[gen.uniform(size=len(corpus)) < p_keep[corpus]]     # subsampling
    b = gen.integers(1, WINDOW + 1, size=len(kept))                    # window size of each centre
    centres, contexts = [], []
    for off in range(1, WINDOW + 1):
        ok = np.flatnonzero(b >= off)                                  # centres whose window reaches this offset
        for sign in (1, -1):
            j = ok + sign * off
            valid = (j >= 0) & (j < len(kept))
            centres.append(kept[ok[valid]]); contexts.append(kept[j[valid]])
    ...                                                                # concatenate and shuffle
```

**The training step** on a mini-batch of 1,024 pairs is the same three gradients, batched with `np.einsum` (the subscripts name the axes: `"bd,bd->b"` multiplies matching
entries and sums over `d`, one dot product per row of the batch). Negatives are
drawn by inverting the cumulative noise distribution (A5.2), and the learning rate decays linearly from 0.025 to about 0,
as in the original code:

```python
n = np.searchsorted(noise_cdf, gen.uniform(size=(len(c), NEG)))       # (B, K) negative ids
u, vo, vn = W_in[c], W_out[o], W_out[n]                                 # (B, d), (B, d), (B, K, d)
s_o = sigmoid(np.einsum("bd,bd->b", u, vo))
s_n = sigmoid(np.einsum("bkd,bd->bk", vn, u))
g_u = (s_o - 1)[:, None] * vo + np.einsum("bk,bkd->bd", s_n, vn)
g_o = (s_o - 1)[:, None] * u
g_n = s_n[:, :, None] * u[:, None, :]
np.add.at(W_in, c, -lr * g_u)          # add.at: a word that appears twice in the batch gets both updates
np.add.at(W_out, o, -lr * g_o)
np.add.at(W_out, n.ravel(), -lr * g_n.reshape(-1, DIM))
```

`np.add.at` matters: with plain `W_in[c] -= ...`, if "the" appears 30 times in a batch only one of its 30 updates
survives (NumPy writes repeated indices once). Note also that each pair's gradient is applied in full, not divided by
the batch size: word2vec is per-pair SGD, and the batch is only for speed.

```text
== skip-gram with negative sampling, from scratch in NumPy ==
keep probability: 'the' 0.122, 'century' 1.000, 'lake' 1.000
noise distribution P(w) ~ count^0.75: 'the' 0.0189 (unigram 0.0675), 'lake' 0.000098 (unigram 0.000061)
loss per pair, averaged over blocks of 200 batches: first 4.026, then 3.456 2.677 2.601 2.559 2.531 2.509 2.501, last 2.501
(a model that knows nothing, u = 0, scores (1 + 5) ln 2 = 4.159)
```

Training takes about 100 seconds for 3 epochs. The noise distribution cuts "the" from 6.75% of draws to 1.89% and
raises "lake" by 60%. The loss stops near 2.5, far from 0, and that is expected: real contexts are genuinely uncertain
(many words can follow "the"), and a random negative is sometimes a plausible neighbour.

## With PyTorch

The same model as an `nn.Module` with two `nn.Embedding` tables. `F.logsigmoid` computes $\ln\sigma$ without
overflow:

```python
class SGNS(nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.inp = nn.Embedding(V, d)   # W_in
        self.out = nn.Embedding(V, d)   # W_out
    def forward(self, c, o, n):
        u, vo, vn = self.inp(c), self.out(o), self.out(n)                    # (B, d), (B, d), (B, K, d)
        pos = F.logsigmoid((u * vo).sum(-1))                                  # ln s(u.v_o)
        neg = F.logsigmoid(-(vn @ u.unsqueeze(-1)).squeeze(-1)).sum(-1)      # sum_k ln s(-u.v_k)
        return -(pos + neg).mean()
```

Loaded with the trained NumPy weights (in float64), it must give the same loss and, through autograd, the same gradient
on one batch:

```text
== the same model in PyTorch, checked on one batch ==
loss: NumPy 2.5117733495, PyTorch 2.5117733495
gradient of W_in: max |NumPy - autograd| = 7.6e-19
```

`nn.Embedding(V, d)` is just the matrix; `self.inp(c)` is row indexing, which equals multiplying a one-hot vector by the
matrix without ever building it. Autograd's gradient for an embedding is sparse in the same way: only the looked-up
rows get non-zero gradients. The `GPU_SCALE` setting trains this PyTorch version on the full 100 MB.

**What it learned:**

```text
== nearest neighbours and analogies (NumPy model) ==
france     -> ['spain', 'italy', 'portugal', 'colonies', 'confederation', 'netherlands']
king       -> ['philip', 'lord', 'mary', 'iii', 'philosopher', 'commander']
computer   -> ['animation', 'fictional', 'newton', 'science', 'video', 'collection']
three      -> ['four', 'five', 'two', 'six', 'eight', 'seven']
good       -> ['truth', 'write', 'someone', 'nothing', 'else', 'knowing']
war        -> ['civil', 'ii', 'union', 'iraq', 'revolutionary', 'independence']
man : king :: woman : ? -> ['bishop', 'emperor', 'philip']
france : paris :: germany : ? -> ['shortly', 'rome', 'third']
big : bigger :: small : ? -> ['relatively', 'particularly', 'flow']
analogy accuracy (top-1, 4,957 questions with all words in the vocabulary): 0.023
```

- Neighbours for frequent, concrete words are good: countries next to countries, numbers next to numbers. "war" mixes
  similarity with *relatedness* ("civil", "ii" are words that appear next to "war", not words like it): skip-gram
  measures shared contexts, which includes both.
- "king" is near "philip", "lord", "iii": in Wikipedia, kings appear with names and regnal numbers.
- Analogies **fail** (2.3% top-1). The famous "king − man + woman = queen" needs a lot of data: the original paper
  trained on billions of words; we used under a million. Neighbour quality appears long before analogy quality.
- "good" has poor neighbours: it is used in so many different contexts ("good faith", "for good", "good and evil")
  that 5 MB is not enough to pin it down.

**gensim, same settings:**

```text
== gensim Word2Vec, same settings ==
france     -> ['spain', 'portugal', 'italy', 'confederate', 'germany', 'forces']
king       -> ['philip', 'son', 'doyle', 'lord', 'henry', 'queen']
computer   -> ['animation', 'physics', 'science', 'game', 'video', 'apple']
three      -> ['four', 'five', 'six', 'seven', 'two', 'eight']
good       -> ['truth', 'else', 'knowing', 'bad', 'chance', 'absurd']
war        -> ['civil', 'ii', 'vietnam', 'battle', 'union', 'revolutionary']
analogy accuracy, gensim: 0.020 (ours 0.023)
overlap of the 10 nearest neighbours, ours vs gensim, words ranked 100-600: 0.425
gensim is single-threaded here (workers=1) for reproducibility; a C loop over pairs, not NumPy batches.
```

gensim trains in about 6 seconds instead of 100 (compiled code), and gets the same kind of model: similar neighbours,
the same (poor) analogy accuracy. Only 42.5% of the 10 nearest neighbours agree, though: two runs of word2vec with
different random streams give different vectors, and the order of the 10 nearest neighbours is noisy beyond the first
few. Do not read much into one word's 7th neighbour. Note gensim's "good" → "bad": antonyms appear in the same contexts
("a good/bad movie"), so distributional vectors put them close together.

## In practice

- **When to use it:** static word vectors are mostly superseded by contextual embeddings from transformers (F2.1) and
  sentence-embedding models (I2.1) for meaning. They remain useful as cheap features, to initialize an embedding layer
  when data is small (E2.2), for domain vocabularies where you have lots of unlabelled text (product catalogues, logs,
  code identifiers), and as the mental model for every embedding table you will meet.
- **Failure modes:**
  - *Similar is not synonymous:* antonyms ("good"/"bad") and related words ("war"/"civil") are close. Query expansion
    or deduplication with word2vec neighbours will produce such mistakes; evaluate on your task.
  - *One vector per word:* "bank", "apple", "secretary" (a job and a cabinet post) get one blended vector. Contextual
    embeddings (F2) fix this.
  - *Rare words:* fewer than ~5 occurrences give noisy or no vectors; unseen words get none (fastText, E1.4, helps).
  - *Analogy benchmarks mislead:* results depend on excluding the input words, on the vocabulary restriction and on
    the question set; good analogies do not imply good downstream performance. Evaluate on the task you care about.
  - *Comparing vectors across separately trained models:* meaningless without alignment; every retrain rotates the space.
  - *Bias:* vectors absorb the associations in the text (E1.4).
- **Defaults that work:** skip-gram with negative sampling, $d$ = 100–300, window 5, $K$ = 5–15 (smaller $K$ on bigger
  data), subsampling $t = 10^{-3}$ to $10^{-5}$, `min_count` 5, a few epochs, learning rate 0.025 decaying linearly; use
  gensim, not your own loop; and use $\mathbf{W}_\text{in}$ (or $\mathbf{W}_\text{in} + \mathbf{W}_\text{out}$) as the
  embeddings.

## Exercises

Save your work to `my-work/E/e1_3_word2vec.md` (or `.py`) and ask for a review.

1. **By hand:** (a) With $\mathbf{u} = (1, 0)$, $\mathbf{v}_o = (0.5, 0.5)$ and two negatives $\mathbf{v}_1 = (1, 1)$,
   $\mathbf{v}_2 = (-1, 0)$, compute the loss and the three gradients (to 3 decimals). (b) Take one SGD step with learning
   rate 0.5 on $\mathbf{u}$ only and recompute $\mathbf{u}\cdot\mathbf{v}_o$ and $\mathbf{u}\cdot\mathbf{v}_1$: did they move in
   the right direction? (c) Explain why the gradient with respect to $\mathbf{v}_2$ is small. (d) Show that with
   $\mathbf{W}_\text{out} = 0$ the loss is $(1 + K)\ln 2$ whatever $\mathbf{W}_\text{in}$ is, and say what the gradient with
   respect to $\mathbf{W}_\text{in}$ is at that point. Why does the original code start $\mathbf{W}_\text{in}$ random but
   $\mathbf{W}_\text{out}$ at zero, and what would go wrong if both started at zero?
2. **Code:** (a) **Ablation:** with gensim on the same 5 MB of text8 (it is fast), train with the noise exponent at 0
   (uniform), 0.75 and 1 (unigram), and with subsampling off (`sample=0`) and on ($10^{-3}$). Report analogy accuracy,
   the neighbours of "three" and "france", and the training time for each. Which setting matters most here? (b)
   **Embeddings as features:** train gensim word2vec (100-d, 5 epochs) on the E1.2 training reviews only, represent each
   review by the average of its word vectors, and train logistic regression. Compare its validation accuracy with E1.2's
   TF-IDF baseline (0.8965) on the same split. Explain the result.
3. **Think:** An e-commerce team wants to expand search queries with word2vec neighbours trained on their product
   titles and search logs, so that "sofa" also matches "couch". What will the neighbours get wrong (give at least three
   kinds of mistakes, with examples you would expect from a product catalogue)? How would you evaluate whether expansion
   helps before launching, and why is analogy accuracy the wrong metric? What happens with brand-new products and
   misspelled queries?

## Takeaways

1. One-hot vectors are all orthogonal; learned dense vectors put words with similar contexts close together (the
   distributional hypothesis).
2. Skip-gram with negative sampling: $L = -\ln\sigma(\mathbf{u}_c\cdot\mathbf{v}_o) - \sum_k\ln\sigma(-\mathbf{u}_c\cdot\mathbf{v}_{n_k})$;
   gradients $(s_o - 1)\mathbf{v}_o + \sum_k s_k\mathbf{v}_{n_k}$, $(s_o - 1)\mathbf{u}_c$, $s_k\mathbf{u}_c$; checked to
   $10^{-10}$ against finite differences and exactly against autograd.
3. Subsampling ($\sqrt{t/f}$) and the count$^{0.75}$ noise distribution are cheap empirical tricks that improve vectors
   for frequent and rare words.
4. On 5 MB of text8: good neighbours for concrete frequent words, 2% analogy accuracy (ours 0.023, gensim 0.020).
   Neighbours appear long before analogies; analogies need far more data, and are a fragile benchmark anyway.
5. Neighbours mix similarity with relatedness and antonyms; one vector per word blends senses. That is what contextual
   embeddings fix.

**What builds on this:** [E1.4](e1_4_static_embeddings_bias.md) (fastText, GloVe and bias in embeddings);
[E2.2](e2_2_lstm_gru.md) (an embedding layer initialized from pretrained vectors); [F1.1](../F/f1_1_self_attention.md)
(token embeddings and dot-product similarity inside attention); [I2.1](../I/i2_1_embeddings_semantic_search.md)
(embedding search with cosine similarity).

**References:** T. Mikolov, K. Chen, G. Corrado, J. Dean, "Efficient Estimation of Word Representations in Vector
Space", 2013, arXiv:1301.3781 (VERIFY; reading guide in [`papers/`](../../papers/2013_word2vec.md)). T. Mikolov,
I. Sutskever, K. Chen, G. Corrado, J. Dean, "Distributed Representations of Words and Phrases and their
Compositionality", NeurIPS 2013 (negative sampling and subsampling; VERIFY). Y. Goldberg, O. Levy, "word2vec Explained:
deriving Mikolov et al.'s negative-sampling word-embedding method", 2014, arXiv:1402.3722 (VERIFY). T. Linzen, "Issues
in evaluating semantic spaces using word analogies", RepEval 2016 (VERIFY). M. Mahoney, the `text8` corpus (VERIFY
link: http://mattmahoney.net/dc/textdata.html).
