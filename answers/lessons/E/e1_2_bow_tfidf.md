# Answer key: E1.2 Bag-of-words and TF-IDF with a linear classifier, the baseline every text model must beat

Lesson: [`lessons/E/e1_2_bow_tfidf.md`](../../../lessons/E/e1_2_bow_tfidf.md)

## Exercise 1 (by hand)

**Solution.** The numbers are checked in the first cell of [`e1_2_bow_tfidf_ex2.py`](e1_2_bow_tfidf_ex2.py).

(a) Vocabulary: bad, film, good, not. Counts: "good film" (0, 1, 1, 0); "bad film" (1, 1, 0, 0); "not good film"
(0, 1, 1, 1). Document frequencies: bad 1, film 3, good 2, not 1. With $n = 3$:

- bad, not: $\ln(4/2) + 1 = 1.6931$
- good: $\ln(4/3) + 1 = 1.2877$
- film: $\ln(4/4) + 1 = 1$: a word in every document keeps weight 1 (not 0) because of the "+1" outside the log.

Third document: tf × idf = (0, 1, 1.2877, 1.6931); length $\sqrt{1 + 1.6582 + 2.8666} = \sqrt{5.5248} = 2.3505$;
normalized **(0, 0.425, 0.548, 0.720)**.

(b) The other rows: "good film" (0, 0.6133, 0.7898, 0); "bad film" (0.8610, 0.5085, 0, 0). Cosines: (good film, bad
film) 0.312; **(good film, not good film) 0.694**; (bad film, not good film) 0.216. The most similar pair is "good film"
and "not good film", which mean opposite things: a bag of words measures shared vocabulary, not meaning.

(c) Counts as features: "not good film": $z = -1 + 2 + 0 = +1$, $P = \sigma(1) = 0.731$ (wrong: positive).
"not bad film": $z = -1 - 3 + 0 = -4$, $P = 0.018$ (wrong: negative). Both negated phrases are misclassified.

Why no unigram weights can work: with bias $b$, we need

- positives: $b + w_\text{good} + w_\text{film} > 0$ and $b + w_\text{not} + w_\text{bad} + w_\text{film} > 0$;
- negatives: $b + w_\text{bad} + w_\text{film} < 0$ and $b + w_\text{not} + w_\text{good} + w_\text{film} < 0$.

Adding the two positive inequalities gives $2b + w_\text{good} + w_\text{bad} + w_\text{not} + 2w_\text{film} > 0$; adding
the two negative ones gives *the same sum* $< 0$. Contradiction. The label depends on an interaction ("not" flips
"good"), which a model that adds independent word scores cannot represent (the XOR problem of C1.1). A bigram
feature "not good" or a negation-marked token `NOT_good` adds the interaction as a new feature.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Counts and document frequencies | 2 |
| (a) idf values with smoothing, including film = 1 and why | 2 |
| (a) Normalized row (0, 0.425, 0.548, 0.720) | 2 |
| (b) Cosines and the observation that the most similar pair has opposite meanings | 2 |
| (c) Both scores and probabilities | 2 |
| (c) The sum argument (or an equivalent proof), naming the missing interaction | 2 |

**Likely mistakes:**

- Unsmoothed idf $\ln(n/\text{df})$, which gives film weight 0 and different numbers.
- Forgetting the L2 normalization, or normalizing columns instead of rows.
- (c) Using TF-IDF values when the question says counts.
- (c) "Just make 'not' very negative": that fixes "not good" but makes "not bad" even more negative. The proof shows
  no weights work, not just the given ones.

## Exercise 2 (code)

**Solution:** [`e1_2_bow_tfidf_ex2.py`](e1_2_bow_tfidf_ex2.py) (same 8,000 / 2,000 split as the lab).

```text
== 2(a) negation marking, validation accuracy (C chosen on validation from 1, 10, 100) ==
ngrams (1, 1) plain            vocab  28,641  val acc 0.8850 (C=10)
    weights: -;  P(positive) 'not good' / 'not bad': good 0.254, bad 0.000
ngrams (1, 1) negation-marked  vocab  33,798  val acc 0.8890 (C=10)
    weights: NOT_good -4.11, NOT_bad -4.27;  P(positive) 'not good' / 'not bad': good 0.008, bad 0.007
ngrams (1, 2) plain            vocab 191,868  val acc 0.8965 (C=100)
    weights: not good -3.77, not bad -1.56;  P(positive) 'not good' / 'not bad': good 0.011, bad 0.000
ngrams (1, 2) negation-marked  vocab 203,490  val acc 0.9015 (C=100)
    weights: NOT_good -6.08, NOT_bad -6.38;  P(positive) 'not good' / 'not bad': good 0.001, bad 0.002
standard error of one accuracy here: 0.0070; a difference needs to be ~2 SE (1.4 points) to be convincing

== 2(b) learning curve: uni+bigram TF-IDF logistic (C=10) versus multinomial NB on uni+bigram counts ==
n =   500: logistic 0.8105   naive Bayes 0.8275   difference (NB - LR) +0.0170
n = 1,000: logistic 0.8420   naive Bayes 0.8460   difference (NB - LR) +0.0040
n = 2,000: logistic 0.8585   naive Bayes 0.8580   difference (NB - LR) -0.0005
n = 4,000: logistic 0.8850   naive Bayes 0.8650   difference (NB - LR) -0.0200
n = 8,000: logistic 0.8920   naive Bayes 0.8740   difference (NB - LR) -0.0180
```

**(a) Reading it.** Negation marking adds +0.4 (unigrams) and +0.5 (bigrams) points. On its own, each difference is
below 2 SE. Because both models are scored on the *same* 2,000 reviews, the errors are correlated and a paired test
(McNemar's test, which uses only the reviews where the two models disagree, or a bootstrap of the difference, A6.3a) would be more sensitive than comparing two separate CIs; without it,
the honest conclusion is "consistent small gain, not demonstrated". It now gives "this movie is not good" the right
answer confidently (0.008 / 0.001). But **`NOT_bad` is strongly negative (−6.38)**, so "not bad" is still classified
negative. This is the data, not a bug: of the 153 reviews in the full IMDB training set that contain "not bad", only
41% are positive ("not bad enough to be funny", "the acting is not bad, but…"), and `NOT_bad` also collects "nothing bad"
and "don't … bad" contexts. A learned model reflects how a phrase is used in this corpus, not its dictionary meaning.

**(b)** (Plot: [`e1_2_learning_curve.png`](e1_2_learning_curve.png).) Naive Bayes wins at 500 reviews (+1.7 points) and loses from about 2,000 on (−2 points at 4,000 and 8,000).
This is the classic generative-versus-discriminative pattern (Ng and Jordan, 2002; B2.4): NB's strong independence
assumption is a form of heavy regularization, so it reaches its (lower) ceiling with few examples; logistic regression
makes fewer assumptions and needs more data, but its ceiling is higher. Practical reading: with a few hundred labels,
NB is a strong, tuning-free baseline.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Correct negation scope (starts after the negator, stops at punctuation, includes "n't" words) | 2 |
| (a) Vectorizer refitted on train only for each tokenizer; $C$ re-chosen on validation | 2 |
| (a) Reports accuracy, vocabulary sizes, the `NOT_` weights and the two predictions | 2 |
| (a) Judges the gain against the noise (SE, or better, a paired test) | 2 |
| (a) Explains why `NOT_bad` is negative from the data (checks contexts or label shares) | 2 |
| (b) Learning curve with both models on identical subsets, plotted with a log x-axis | 2 |
| (b) Crossover identified and explained (generative vs discriminative, bias–variance) | 2 |

**Likely mistakes:**

- Negation scope that never ends (everything after the first "not" in a review becomes `NOT_…`).
- Declaring +0.5 points "an improvement" without looking at the noise.
- Concluding the tokenizer is broken because `NOT_bad` is negative, instead of checking how the phrase is used.
- Re-sampling the validation set for each training size, which adds noise to the curve.
- Fitting the vectorizer on all 8,000 reviews and then training on the first 500 (a mild leak of vocabulary and idf).

## Exercise 3 (think)

**Strong answer:**

1. *Vectorizer fitted on all 50,000 reviews, including the evaluation split:* a leak of vocabulary and idf. For
   TF-IDF the effect is **small** (a few tenths of a point, at most): idf values move little, and the classifier
   weights are still learned only from training labels. It is still a bug, and the same habit is large elsewhere
   (a target encoder, B1.4).
2. *A random 80/20 split of the merged data:* the official IMDB split keeps different movies in train and test (as
   described by Maas et al., 2011; VERIFY). Mixing them puts reviews of the same movie in both sets, and the model can
   learn movie titles, actors and plot words that are tied to one movie's reviews. Likely a **medium** inflation; the
   only way to know is to measure it with a split grouped by movie.
3. *40 configurations tuned on the split that is then reported:* selection bias. The reported number is the maximum
   of 40 noisy estimates, so it is optimistically biased. With 10,000 evaluation reviews (SE ≈ 0.003) the inflation is
   maybe **small to medium** (around a point at most), but the number is no longer an unbiased test score.
4. *Twice the training data:* **not a problem** in itself. More data legitimately helps (our lab used 8,000 reviews on
   purpose, for speed). But it makes the comparison with our 0.889 unfair in the other direction: compare like with
   like.

Protocol to ask for: keep the official test set untouched until the end; inside the official training set, use a
validation split (or k-fold CV) grouped by movie; put the vectorizer inside a `Pipeline` so it is fitted on the
training fold only; tune all 40 configurations on validation; evaluate the single chosen configuration once on the
official test set and report it with a 95% CI; compare with our baseline retrained on the same amount of data.

**Weak answer:** "The vectorizer leaks, so the result is invalid; they should use a test set."

**Why the weak one fails:** it flags one problem, misses the selection bias and the split-by-movie issue, wrongly calls
more training data a methodological error, gives no sense of which problem matters most, and gives no protocol.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Vectorizer leak identified, sized as small for TF-IDF | 1 |
| Random split across the official split: same-movie leakage | 2 |
| Selection bias from reporting the best of 40 on the evaluation split | 2 |
| More training data correctly judged as not a flaw, but an unfair comparison | 1 |
| A complete protocol (Pipeline, grouped validation, test once, CI, like-for-like comparison) | 2 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: TF-IDF and the baseline (E1.2);
leakage and splits (B1.4); logistic regression and its limits (B2.1); naive Bayes (B2.4); comparing models within
noise (B4.1, A6.3a).
