# Answer key: E1.3 word2vec (skip-gram with negative sampling) from scratch, and embedding geometry

Lesson: [`lessons/E/e1_3_word2vec.md`](../../../lessons/E/e1_3_word2vec.md)

## Exercise 1 (by hand)

**Solution.** Checked in the first cell of [`e1_3_word2vec_ex2.py`](e1_3_word2vec_ex2.py).

(a) Scores: $\mathbf{u}\cdot\mathbf{v}_o = 0.5$, $s_o = \sigma(0.5) = 0.6225$; $\mathbf{u}\cdot\mathbf{v}_1 = 1$, $s_1 = 0.7311$;
$\mathbf{u}\cdot\mathbf{v}_2 = -1$, $s_2 = 0.2689$.

Loss: $-\ln 0.6225 - \ln(1 - 0.7311) - \ln(1 - 0.2689) = 0.474 + 1.313 + 0.313 = $ **2.101**.

Gradients:

- $\partial L/\partial\mathbf{u} = (s_o - 1)\mathbf{v}_o + s_1\mathbf{v}_1 + s_2\mathbf{v}_2 = -0.3775(0.5, 0.5) + 0.7311(1, 1) + 0.2689(-1, 0)
  = (-0.189 + 0.731 - 0.269,\; -0.189 + 0.731) = $ **(0.273, 0.542)**
- $\partial L/\partial\mathbf{v}_o = (s_o - 1)\mathbf{u} = $ **(−0.378, 0)**
- $\partial L/\partial\mathbf{v}_1 = s_1\mathbf{u} = $ **(0.731, 0)**; $\partial L/\partial\mathbf{v}_2 = s_2\mathbf{u} = $ **(0.269, 0)**

(b) $\mathbf{u}' = \mathbf{u} - 0.5\,(0.273, 0.542) = (0.863, -0.271)$. Then $\mathbf{u}'\cdot\mathbf{v}_1 = 0.592$ (down from 1:
right direction) and $\mathbf{u}'\cdot\mathbf{v}_2 = -0.863$ (up from −1, slightly the wrong way, but $s_2$ was already small).
But $\mathbf{u}'\cdot\mathbf{v}_o = 0.296$, **down** from 0.5: the wrong direction for the positive. The reason: $\mathbf{v}_1 =
(1, 1)$ is parallel to $\mathbf{v}_o = (0.5, 0.5)$, so $\mathbf{u}$ cannot move away from one without moving away from the
other, and the negative's push ($s_1 = 0.73$, a confident mistake) is stronger than the positive's pull ($1 - s_o =
0.38$). The total loss still falls (2.101 → 1.940): gradient descent decreases the sum, not every term. In real training
$\mathbf{v}_o$ and $\mathbf{v}_1$ also move, and a true context is rarely parallel to a random negative.

(c) $\partial L/\partial\mathbf{v}_2 = s_2\mathbf{u}$ and $s_2 = 0.27$ is small: the model already scores this negative
low, so it has little to correct. Negatives the model gets right barely move; that is why easy negatives teach little.

(d) With $\mathbf{W}_\text{out} = 0$ every dot product is 0, every $\sigma$ is 1/2, so $L = -\ln\frac{1}{2} - K\ln\frac{1}{2} =
(1 + K)\ln 2$ for any $\mathbf{u}$. $\partial L/\partial\mathbf{u} = (s_o - 1)\mathbf{v}_o + \sum s_k\mathbf{v}_k = 0$, because every
$\mathbf{v}$ is 0. But $\partial L/\partial\mathbf{v}_o = -\frac{1}{2}\mathbf{u} \ne 0$ and $\partial L/\partial\mathbf{v}_k =
\frac{1}{2}\mathbf{u} \ne 0$, so the first steps update $\mathbf{W}_\text{out}$, and then $\mathbf{W}_\text{in}$ starts to move too.
If both started at zero, every gradient would be zero forever (each gradient is a multiple of the *other* matrix's rows):
a stationary point that training never leaves. One random matrix breaks the symmetry (as random initialization does in
C1.3); starting the other at zero makes the initial loss exactly the know-nothing value.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Correct sigmoids and loss | 2 |
| (a) Correct three (four) gradients | 3 |
| (b) Correct step and new dot products | 2 |
| (b) Notices $\mathbf{u}\cdot\mathbf{v}_o$ went down and explains why (parallel vectors; the loss is a sum) | 2 |
| (c) Small gradient because $s_2$ is small | 1 |
| (d) $(1 + K)\ln 2$, zero gradient for $\mathbf{W}_\text{in}$, and the all-zero stationary point | 2 |

**Likely mistakes:**

- Sign errors: using $(1 - s_o)$ instead of $(s_o - 1)$, or $-s_k$ for the negatives.
- Writing $-\ln\sigma(\mathbf{u}\cdot\mathbf{v}_k)$ for a negative instead of $-\ln\sigma(-\mathbf{u}\cdot\mathbf{v}_k)$.
- (b) Assuming every score moves the right way after a step, and not checking.
- (d) Saying "zero initialization makes the loss zero".

## Exercise 2 (code)

**Solution:** [`e1_3_word2vec_ex2.py`](e1_3_word2vec_ex2.py).

```text
== 2(a) ablation with gensim on 5 MB of text8 (dim 100, window 5, K 5, 3 epochs, 1 thread) ==
ns_exponent 0.00, sample 0.001: analogy 0.007 (4,957 questions)  ~7 s
    three -> ['five', 'four', 'two', 'six', 'seven']
    france -> ['army', 'civil', 'prime', 'saint', 'british']
ns_exponent 0.75, sample 0.001: analogy 0.020 (4,957 questions)  ~6 s
    three -> ['four', 'five', 'six', 'seven', 'two']
    france -> ['spain', 'portugal', 'italy', 'confederate', 'germany']
ns_exponent 1.00, sample 0.001: analogy 0.022 (4,957 questions)  ~5 s
    three -> ['four', 'five', 'six', 'two', 'seven']
    france -> ['spain', 'england', 'germany', 'portugal', 'italy']
ns_exponent 0.75, sample 0: analogy 0.023 (4,957 questions)  ~8 s
    three -> ['four', 'five', 'six', 'seven', 'two']
    france -> ['spain', 'italy', 'germany', 'japan', 'korea']

== 2(b) averaged word2vec vectors as IMDB features (same 8,000 / 2,000 split as E1.2) ==
vocabulary 16,900; neighbours of 'good': ['great', 'decent', 'bad', 'rotten', 'nice', 'passable']
neighbours of 'awful': ['terrible', 'abysmal', 'pathetic', 'atrocious', 'horrible', 'horrendous']
averaged word2vec + logistic regression: val accuracy 0.8435 (C=10); E1.2 TF-IDF uni+bigram baseline 0.8965
similarity of the averaged vectors of a random positive and a random negative review: 0.971 (mean of 200 pairs)
```

**(a) Reading it.** The one setting that clearly matters is the **uniform noise distribution** (exponent 0): analogy
accuracy drops to 0.007 and "france" gets meaningless neighbours. With uniform negatives, most negatives are rare words
the model separates easily, so frequent words are almost never pushed apart, and their vectors stay vague. Exponents 0.75
and 1 and subsampling on or off are indistinguishable here: the standard error of an accuracy near 0.02 on 4,957
questions is $\sqrt{0.02 \cdot 0.98/4957} \approx 0.002$, so 0.020, 0.022 and 0.023 are the same. Subsampling's benefits
(faster training, better rare-word vectors) show on large corpora; on 5 MB it saves only about 25% of the time. The
honest conclusion: "on this scale, only exponent 0 hurts; 0.75 is not shown to beat 1 here".

**(b)** Averaged word2vec reaches 0.8435, **5.3 points below** the TF-IDF baseline. The neighbours are sentiment-aware
(IMDB-trained "awful" is surrounded by "terrible", "abysmal"), so the vectors are good, but averaging throws most of it
away: the average of 270 word vectors is dominated by the many neutral words, and the averaged vectors of a positive and
a negative review have cosine 0.971. TF-IDF + logistic regression gives each sentiment word its *own* learned weight; a
100-d average forces all words through 100 shared dimensions, and "good"'s neighbour "bad" shows that distributional
vectors partly mix opposite sentiments. Dense vectors win when labelled data is scarce (they carry knowledge from
unlabelled text) or when they are fed to a model that keeps the sequence (E2.2), not when averaged into a single vector
on a task with 8,000 labels.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Four or more runs changing one setting at a time, same seed and data | 2 |
| (a) Analogy accuracy computed correctly (excluding the question words, restricted vocabulary) | 2 |
| (a) Identifies the uniform noise distribution as the harmful one and explains why | 2 |
| (a) Judges the remaining differences against the noise (SE ≈ 0.002) | 2 |
| (b) word2vec trained on the training reviews only, averaged vectors, $C$ chosen on validation | 3 |
| (b) Explains why averaging loses to TF-IDF (dilution by neutral words, shared dimensions, antonyms close) | 3 |

**Likely mistakes:**

- Training the IMDB word2vec on train + validation reviews (an unsupervised leak; small, but a leak).
- Using gensim's `evaluate_word_analogies` and comparing its number with the lab's without checking that it uses the
  same vocabulary restriction.
- Concluding "word2vec is worse than TF-IDF" in general, instead of "averaged word2vec with 8,000 labels".
- Ranking 0.020 / 0.022 / 0.023 as a real ordering.

## Exercise 3 (think)

**Strong answer:** Expected mistakes:

1. *Related, not similar:* neighbours of "sofa" will include "cushion", "living room", "cover" (they share
   contexts), so "sofa" also matches sofa covers.
2. *Antonyms and siblings:* "iphone 14" next to "iphone 13", "small" next to "large", "men's" next to "women's":
   sibling products appear in identical contexts, and expansion returns the wrong variant.
3. *Brands and attributes:* "nike" next to "adidas" (a user searching one brand does not want the other), colours next
   to colours.
4. *Polysemy and rare words:* "apple" (fruit or brand) gets one vector; long-tail product words have noisy vectors.

Evaluation: offline, with past search logs: for a sample of queries, measure recall and precision of the results
(clicked or purchased items as relevance labels, or human judgements on a few hundred queries), with and without
expansion, and look at the queries where it hurts. Then an online A/B test on conversion, null-result rate and
reformulation rate. Restrict expansion to high-similarity neighbours, use a blocklist for siblings/brands, or only
expand queries with few results. Analogy accuracy measures linear offsets on a general-English question set; it says
nothing about whether "couch" is an acceptable substitute for "sofa" in this catalogue.

New products: their names are not in the vocabulary until retraining, so they get no vector and no expansion;
misspellings ("sofaa") likewise. Fix with character n-gram models (fastText, E1.4), which build vectors for unseen
strings, spelling correction before expansion, and a scheduled retrain.

**Weak answer:** "Neighbours might be wrong sometimes. Evaluate on the analogy benchmark and retrain often."

**Why the weak one fails:** no concrete failure types, uses the metric the question says is wrong, and has no plan for
unseen words.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| At least three concrete kinds of wrong neighbours with catalogue examples | 3 |
| An offline evaluation on the real task (logs or judgements) plus an online test | 2 |
| Why analogy accuracy is the wrong metric | 1 |
| Unseen products and misspellings: the problem and a fix (subwords / fastText, spelling, retraining) | 2 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: SGNS loss and gradients (E1.3); the
chain rule (A4.3); finite-difference checks (A4.1); noise when comparing scores (B4.1); subword vectors for unseen
words (E1.4).
