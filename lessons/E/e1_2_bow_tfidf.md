# E1.2 Bag-of-words and TF-IDF with a linear classifier, the baseline every text model must beat

**Core** · Part E, week E1 (course week 19) · ~2.5 h · Lab:
[`labs/E/e1_2_bow_tfidf.py`](../../labs/E/e1_2_bow_tfidf.py)

## Why it matters

A TF-IDF vectorizer plus logistic regression trains in seconds on a laptop, needs no GPU, is easy to explain weight by
weight, and on many text-classification tasks it lands within a few points of models a thousand times larger. That makes
it the **baseline**: the number you measure first, and the number every neural model in this course (E2's LSTM, F2's
pretrained transformer features, I1's LLM classifier) has to beat before it earns its cost. Teams that skip this step ship an
expensive model that is no better than the cheap one, and never find out. TF-IDF also lives on in production as the
keyword half of hybrid search (I2.2).

## Prerequisite check

- Can you tokenize text and build a vocabulary from the training split only? If not, revisit
  [E1.1](e1_1_text_preprocessing.md) and [B1.4](../B/b1_4_data_leakage.md).
- Can you write the logistic-regression loss and its gradient, and say what $C$ does in scikit-learn? If not, revisit
  [B2.1](../B/b2_1_logistic_regression.md).
- Can you explain multinomial naive Bayes and Laplace smoothing? If not, revisit [B2.4](../B/b2_4_naive_bayes.md).
- Can you compute accuracy, precision, recall and F1, and a confidence interval for an accuracy? If not, revisit
  [B4.1](../B/b4_1_classification_metrics.md).
- Do you know what the L2 norm and cosine similarity of two vectors are? If not, revisit [A1.5](../A/a1_5_vectors.md).

## Intuition

**Bag of words.** Forget word order: represent a document by how many times each vocabulary word appears in it. "Great
movie, great plot" becomes {great: 2, movie: 1, plot: 1} and zeros everywhere else. With a 30,000-word vocabulary each
document is a 30,000-dimensional vector that is almost all zeros, so it is stored as a **sparse matrix** (only the
non-zero entries and their positions).

**Raw counts overweight common words.** "the" appears in every review and says nothing about sentiment; "dreadful"
appears in few reviews and says a lot. **TF-IDF** multiplies each count (the *term frequency*, tf) by a weight that is
large for rare words and small for words that appear in most documents (the *inverse document frequency*, idf). Then it
scales each document vector to length 1, so a long review and a short one with the same word mix get the same vector.

**A linear classifier on top.** Logistic regression learns one weight per vocabulary word: positive for evidence of a
positive review, negative for the opposite. The score of a review is the weighted sum of its TF-IDF values. That is
fully inspectable: you can print the words the model relies on, and you will find a few surprises.

**What it cannot do.** Order is gone, so "not good" and "good, not" are the same bag. Adding **bigrams** (pairs of
neighbouring words, E1.1) as extra features recovers a little order at the cost of a much larger vocabulary.

> **Bridge:** TF-IDF is the ranking idea behind classic full-text search: PostgreSQL's `ts_rank` and engines such as
> Lucene score a document higher when it contains the query's rare terms, and a term that appears everywhere barely
> counts. A sparse matrix is like a table that stores only non-NULL cells. **Where it breaks:** search uses TF-IDF to
> *rank documents for a query*; here the TF-IDF vector is a *feature vector* for a learned classifier, and the
> classifier's weights, not the idf, decide what matters. A word with a high idf can still get a zero weight.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $n$ | number of training documents | integer |
| $V$, $\lvert V\rvert$ | vocabulary (terms seen in at least `min_df` training documents), its size | set, integer |
| $c_{dt}$ | count of term $t$ in document $d$ (the term frequency) | integer |
| $\text{df}_t$ | number of training documents that contain $t$ | integer |
| $\text{idf}_t$ | inverse document frequency of $t$ | scalar |
| $\mathbf{x}_d$ | TF-IDF vector of document $d$ | `(|V|,)` |
| $\mathbf{X}$ | TF-IDF matrix, one row per document | `(n, |V|)` sparse |
| $\mathbf{w}$, $b$ | logistic-regression weights and bias | `(|V|,)`, scalar |
| $y_d$ | label, 1 = positive | 0 or 1 |
| $\sigma(z)$ | sigmoid $1/(1 + e^{-z})$ | scalar |
| $\lambda$, $C$ | L2 penalty; scikit-learn's inverse penalty | scalars |

**TF-IDF (scikit-learn's default, which the lab reproduces):**

$$\text{idf}_t = \ln\frac{1 + n}{1 + \text{df}_t} + 1, \qquad \tilde{x}_{dt} = c_{dt}\, \text{idf}_t, \qquad
\mathbf{x}_d = \frac{\tilde{\mathbf{x}}_d}{\lVert\tilde{\mathbf{x}}_d\rVert_2}.$$

Read the idf from the inside out. $\frac{n}{\text{df}_t}$ is "one in how many documents contains $t$": 1 for a word in
every document, $n$ for a word in one. The log squashes that range (a word in 1 of 8,000 documents is not 8,000 times
more important than one in every document). The "+1" inside the fraction (*smoothing*) acts as if one extra document
contained every word, so nothing divides by zero; the "+1" outside keeps a word that is in every document at weight 1
instead of 0. After the L2 normalization every row has length 1, so the dot product of two rows is their **cosine
similarity**.

**Logistic regression with L2 (B2.1):** $P(y_d = 1 \mid \mathbf{x}_d) = \sigma(\mathbf{w}^\top\mathbf{x}_d + b)$, fitted by
minimizing

$$J(\mathbf{w}, b) = \frac{1}{n}\sum_{d=1}^{n} \Big[\ln\big(1 + e^{z_d}\big) - y_d z_d\Big] + \frac{\lambda}{2}\lVert\mathbf{w}\rVert^2,
\qquad z_d = \mathbf{w}^\top\mathbf{x}_d + b.$$

The bracket is the log-loss of B2.1 written in terms of $z$. Its gradient is
$\nabla_{\mathbf{w}} J = \frac{1}{n}\mathbf{X}^\top(\mathbf{p} - \mathbf{y}) + \lambda\mathbf{w}$, with $\mathbf{p} = \sigma(\mathbf{X}\mathbf{w} + b)$.

**Matching scikit-learn.** scikit-learn minimizes $\frac{1}{2}\lVert\mathbf{w}\rVert^2 + C\sum_d \text{loss}_d$. Divide by $Cn$
(which does not move the minimum) and you get $J$ with $\lambda = 1/(Cn)$. Large $C$ = weak penalty.

**A safe step size.** The curvature of $J$ is at most $\frac{1}{4}\lambda_{\max}(\mathbf{X}^\top\mathbf{X}/n) + \lambda$:
$\sigma'(z) \le 1/4$ everywhere, and with unit-length rows the largest eigenvalue of $\mathbf{X}^\top\mathbf{X}/n$ is at most
the average squared row length, 1. Gradient descent with step $1/(1/4 + \lambda)$ therefore never overshoots ([A4.4](../A/a4_4_gradient_descent.md)'s
rule: step at most 1 / curvature).

**Multinomial naive Bayes (B2.4)** on counts: predict the class $k$ maximizing
$\ln P(k) + \sum_t c_{dt}\ln P(t \mid k)$, with $P(t \mid k) = \frac{\text{count of } t \text{ in class } k + \alpha}{\text{all tokens in class } k + \alpha\lvert V\rvert}$
(Laplace smoothing, $\alpha = 1$).

## Worked example by hand

Three tiny documents: "great movie", "bad movie", "great great plot". Vocabulary (sorted): bad, great, movie, plot.

**Counts** (rows = documents):

| | bad | great | movie | plot |
|---|---|---|---|---|
| doc 0 | 0 | 1 | 1 | 0 |
| doc 1 | 1 | 0 | 1 | 0 |
| doc 2 | 0 | 2 | 0 | 1 |

**Document frequencies:** bad 1, great 2, movie 2, plot 1. With $n = 3$:

- $\text{idf}_{\text{bad}} = \ln\frac{4}{2} + 1 = 0.6931 + 1 = 1.6931$ (same for plot)
- $\text{idf}_{\text{great}} = \ln\frac{4}{3} + 1 = 0.2877 + 1 = 1.2877$ (same for movie)

**tf × idf, doc 1:** $(1.6931, 0, 1.2877, 0)$. Its length is $\sqrt{1.6931^2 + 1.2877^2} = \sqrt{2.8666 + 1.6582} = 2.1272$.
Divide: $(0.7960, 0, 0.6053, 0)$. "bad" ends up heavier than "movie" because it is rarer.

**doc 0:** $(0, 1.2877, 1.2877, 0)$, length $1.2877\sqrt{2}$, normalized $(0, 0.7071, 0.7071, 0)$.
**doc 2:** $(0, 2.5754, 0, 1.6931)$, length 3.0821, normalized $(0, 0.8356, 0, 0.5494)$. The count of 2 for "great" beats
plot's higher idf.

**Cosine of docs 0 and 1:** only "movie" is shared: $0.7071 \times 0.6053 = 0.4280$.

```text
== worked example by hand ==
vocabulary (sorted): ['bad', 'great', 'movie', 'plot']
counts (rows = documents):
[[0, 1, 1, 0], [1, 0, 1, 0], [0, 2, 0, 1]]
document frequency [1, 2, 2, 1]; idf = ln((1 + n) / (1 + df)) + 1 = [1.6931, 1.2877, 1.2877, 1.6931]
tf x idf:
[[0.0, 1.2877, 1.2877, 0.0], [1.6931, 0.0, 1.2877, 0.0], [0.0, 2.5754, 0.0, 1.6931]]
L2-normalized rows:
[[0.0, 0.7071, 0.7071, 0.0], [0.796, 0.0, 0.6053, 0.0], [0.0, 0.8356, 0.0, 0.5494]]
scikit-learn TfidfVectorizer: max |difference| = 0.0e+00
cosine(doc 0, doc 1) = 0.4280: they share only 'movie'
```

## Key plot

![Left: validation accuracy of the best setting of each model, as dots on an axis from 0.85 to 0.91: unigram counts 0.867, unigram TF-IDF 0.885, unigram plus bigram TF-IDF 0.897, naive Bayes on unigram plus bigram counts 0.874. Right: the 12 most negative weights of the bigram model (worst, bad, the worst, awful, a question mark, waste, boring, poor, nothing, no, worse, stupid) and the 12 most positive (great, excellent, wonderful, best, the best, perfect, loved, beautiful, the digit 7, love, well, is a)](img/e1_2_baselines_weights.png)

TF-IDF beats raw counts, bigrams add about another point, and the weights read like a sentiment dictionary, plus a few
surprises ("?", "7", "is a") that tell you about the data rather than about language.

## From scratch in NumPy

**Data.** 10,000 reviews sampled from the IMDB training set, split 8,000 train / 2,000 validation; 5,000 reviews sampled
from the official test set, used once at the end. Same `normalize` and word tokenizer as E1.1.

```text
== data: IMDB, train / validation / test ==
train 8,000 (positive 0.500), validation 2,000 (positive 0.485), test 5,000 (positive 0.511)
```

**Vocabulary, counts and TF-IDF on a SciPy sparse matrix.** The vocabulary is fitted on the training texts only, and so
is the idf: computing document frequencies over validation or test text would leak (B1.4).

```python
def build_vocab(token_lists, min_df):                 # terms in >= min_df documents, sorted (as scikit-learn)
    df = {}
    for toks in token_lists:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    return {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= min_df))}

def count_matrix(token_lists, vocab):                  # (n_docs, |V|) sparse; unknown terms are dropped
    rows, cols = [], []
    for r, toks in enumerate(token_lists):
        for t in toks:
            if (j := vocab.get(t)) is not None:
                rows.append(r); cols.append(j)
    X = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(token_lists), len(vocab)))
    X.sum_duplicates()                                  # repeated (row, col) entries add up to the count
    return X

def fit_idf(X_counts):
    n = X_counts.shape[0]
    df = np.bincount(X_counts.indices, minlength=X_counts.shape[1])   # documents containing each term
    return np.log((1 + n) / (1 + df)) + 1

def tfidf(X_counts, idf):
    X = X_counts @ sp.diags(idf)                                       # scale column t by idf_t
    norms = np.sqrt(np.asarray(X.multiply(X).sum(1))).ravel()
    return sp.diags(1 / np.maximum(norms, 1e-12)) @ X                  # scale row d by 1 / ||x_d||
```

Two sparse tricks: `X.indices` holds the column of every stored entry, so counting how often each column occurs gives
the document frequency in one `bincount`; and multiplying by a diagonal matrix scales columns (on the right) or rows (on
the left) without ever making the matrix dense. Unlike E1.1's `Vocab`, there is no `<unk>` column: a term the model has
never seen is simply dropped, which is what scikit-learn does too.

```text
== count vectors and TF-IDF from scratch, checked against scikit-learn ==
unigrams, min_df 2: vocabulary 28,641; X_train (8000, 28641), 1,160,430 non-zeros = 0.506% of the entries
counts: max |ours - CountVectorizer| = 0.0e+00
TF-IDF: max |ours - TfidfVectorizer| = 5.6e-16 (target < 1e-6)
unigrams + bigrams, min_df 2: vocabulary 191,868
validation tokens not in the unigram vocabulary (dropped): 1.89%
```

- 99.5% of the matrix is zeros. Dense, it would be 8,000 × 28,641 × 8 bytes ≈ 1.8 GB; sparse, about 14 MB.
- The match with scikit-learn is exact to rounding, *with matching flags*: the same tokenizer and preprocessor,
  `lowercase=False` (our `normalize` already lowercased) and the same `min_df`.
- Adding bigrams multiplies the vocabulary by 6.7 (28,641 → 191,868) even with `min_df = 2`.

**Logistic regression from scratch** (B2.1), full-batch gradient descent with momentum on the sparse matrix, using the
safe step from the math section:

```python
def fit_logreg(X, y, lam, steps=6000, mu=0.9):
    n, d = X.shape
    w, b, vw, vb = np.zeros(d), 0.0, np.zeros(d), 0.0
    lr = 1 / (0.25 + lam)
    for _ in range(steps):
        r = sigmoid(X @ w + b) - y                      # (n,) residuals p - y
        gw, gb = X.T @ r / n + lam * w, r.mean()
        vw, vb = mu * vw + gw, mu * vb + gb
        w, b = w - lr * vw, b - lr * vb
    return w, b
```

With $C = 10$, so $\lambda = 1/(10 \cdot 8000)$:

```text
== logistic regression from scratch versus scikit-learn ==
objective: ours 0.198814, scikit-learn 0.199476
max |w_ours - w_sklearn| = 0.7361 (largest |w| = 13.96); validation predictions that agree: 0.9935
```

Our objective is slightly *lower* than scikit-learn's: its solver stopped at its default tolerance, ours ran 6,000
steps. The weights still differ by up to 0.74 because the objective is very flat in some directions (many rare words
appear in a handful of reviews, so moving their weights barely changes the loss). Two fits that agree on 99.35% of the
validation predictions and on the objective to 3 decimals are the same model for practical purposes. Compare objectives
and predictions, not individual weights.

## With scikit-learn

From here on the lab uses scikit-learn (same objective, a faster solver), and picks $C$ on the validation set for each
feature set:

```text
== models compared on validation ==
majority class                             val accuracy 0.5145
logistic, unigram counts, C=1              val accuracy 0.8670  F1 0.8647
logistic, unigram counts, C=10             val accuracy 0.8655  F1 0.8628
logistic, unigram counts, C=100            val accuracy 0.8635  F1 0.8599
logistic, unigram TF-IDF, C=1              val accuracy 0.8645  F1 0.8612
logistic, unigram TF-IDF, C=10             val accuracy 0.8850  F1 0.8818
logistic, unigram TF-IDF, C=100            val accuracy 0.8810  F1 0.8781
logistic, uni+bigram TF-IDF, C=1           val accuracy 0.8755  F1 0.8724
logistic, uni+bigram TF-IDF, C=10          val accuracy 0.8920  F1 0.8889
logistic, uni+bigram TF-IDF, C=100         val accuracy 0.8965  F1 0.8934
multinomial naive Bayes, uni+bigram counts val accuracy 0.8740  F1 0.8682
best on validation: logistic, uni+bigram TF-IDF, C=100  -> accuracy 0.8965, F1 0.8934  (the number every later text model must beat)
```

How to read the differences: with 2,000 validation reviews, the standard error of an accuracy near 0.89 is
$\sqrt{0.89 \cdot 0.11 / 2000} \approx 0.007$ (B4.1). So TF-IDF over counts (+1.8 points) and bigrams over unigrams
(+1.2) are probably real, but $C = 100$ versus $C = 10$ for bigrams (+0.45) is within noise. TF-IDF features need a
larger $C$ (a weaker penalty) than counts, because their values are smaller (each row has length 1). Classes are
balanced, so accuracy and F1 tell the same story here; on imbalanced data report F1 or per-class metrics (B4.1).
Naive Bayes, with no tuning at all, is 2.2 points behind.

**Reading the weights:**

```text
== what the model learned ==
20 most positive (logistic, uni+bigram TF-IDF, C=100): ['great', 'excellent', 'wonderful', 'best', 'the best', 'perfect', 'loved', 'beautiful', '7', 'love', 'well', 'is a', 'a great', 'fun', 'amazing', 'favorite', 'true', 'very', 'still', 'today']
20 most negative: ['worst', 'bad', 'the worst', 'awful', '?', 'waste', 'boring', 'poor', 'nothing', 'no', 'worse', 'stupid', 'terrible', '4', 'horrible', 'dull', 'poorly', 'script', 'fails', 'waste of']
weights: 'good' +3.73, 'bad' -17.53, 'not' -6.20, 'not good' -3.77, 'not bad' -1.56
'this movie is not good'     P(positive): unigram 0.254, uni+bigram 0.011
'this movie is not bad'      P(positive): unigram 0.000, uni+bigram 0.000
```

- Most of the list is a sentiment dictionary. Then the surprises. **"7" and "4"** are ratings that reviewers write in
  the text ("7/10", "4/10"): the model learned to read the score. That is real signal on IMDB and would not transfer to
  reviews without ratings. **"?"** is negative: rhetorical questions ("what were they thinking?"). **"script"** is
  negative: people mention the script mostly to complain about it. Reading the top weights is how you find such
  shortcuts (and leaks, such as a template phrase only one class has).
- **"not good".** The unigram model sees "not" (negative) and "good" (positive) separately; "good" is a weak
  positive (+3.73, against "bad" at −17.53), so it gives "this movie is not good" a 0.254 chance of being positive. It
  only gets the right answer because "not" happens to be negative. The bigram model has a feature for the phrase itself,
  "not good" (−3.77), and becomes confident: 0.011.
- **"not bad" is not fixed by bigrams.** "not bad" usually means "fairly good", but its weight is −1.56: still
  negative. In IMDB the phrase appears in mixed and negative reviews too ("the acting is not bad, but…"), and its
  TF-IDF value is small next to "bad", whose weight of −17.53 dominates a five-word input. Bigrams help with frequent
  phrases whose meaning the data supports; they do not give the model an understanding of negation.

**Three mistakes** (the shortest misclassified validation reviews):

```text
true neg, predicted pos (P(pos) 0.59): 'oh, man! this thing scared the heck out of me when i first watched it... and i was sixteen!!! that creepy animated barbie is scary as hell! i want to stop talking about her now.'
true pos, predicted neg (P(pos) 0.18): "simon's best comedy is superbly crafted by director gene saks and given life by the immense talents of lemmon and matthau. no one delivers these lines better. no one times them better. nobody does it better."
true neg, predicted pos (P(pos) 0.80): "long on action and stunt work, but so short on character delineation and development that it failed to hold our interest. not always easy to figure out which side a character is on and who's doing what to whom."
```

The first is arguably mislabelled or at least ambiguous (it is about being scared, not about quality). The second is
praise built from negative words ("no one … better", "nobody does it better"): a bag of words sees "no", "nobody".
The third is criticism in neutral vocabulary ("short on", "failed to hold"): the negative evidence is in the
structure, not in individual words. These are exactly the cases a sequence model (E2) or a transformer (F2.1) should win.

**The test set, once**, for the model chosen on validation:

```text
== test set, used once ==
logistic, uni+bigram TF-IDF, C=100: test accuracy 0.8892 (95% CI 0.8805 to 0.8979), F1 0.8915
```

The test accuracy is 0.7 points below validation, inside the confidence interval. Some drop is expected: we picked the
best of nine settings on validation, so its validation score is slightly optimistic, and the official test reviews are
of different movies from the training reviews. **0.8965 on validation (0.889 on test) is this course's IMDB baseline:**
with 8,000 training reviews, a model in E2 or later must beat it or justify why not (with the full 25,000 training
reviews, the same pipeline scores higher; run `GPU_SCALE = True` to see the number for that setting).

## In practice

- **When to use it:** as the first model on any text-classification task, always; as the production model when it is
  within a point or two of the expensive one, when latency or cost matters, or when you need to explain decisions; as
  the keyword side of hybrid search (I2.2). Move on when the errors are about order, negation, long-range context or
  meaning that no single word carries (the three mistakes above), or when you have little labelled data and a pretrained
  model can transfer knowledge.
- **Failure modes:**
  - *Leakage:* fitting the vectorizer (vocabulary and idf) on train + test. Small for TF-IDF in practice, but it is the
    same bug that is large elsewhere (B1.4). Notice it by checking where `fit` is called; the vectorizer belongs inside
    the scikit-learn `Pipeline` so cross-validation refits it per fold.
  - *Shortcut features:* ratings, signatures, boilerplate, or a label leaked into the text. Notice it by reading the
    top weights, as above.
  - *Training/serving skew:* the vectorizer at serving time differs from training (another tokenizer, a re-fitted
    vocabulary). Save the fitted vectorizer and the classifier together and load both.
  - *Vocabulary drift:* new words have no column and are silently dropped. Monitor the share of dropped tokens (1.89%
    here) in production.
  - *Comparing within noise:* two settings 0.5 points apart on 2,000 examples are not different. Compute the SE.
- **Defaults that work:** `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` (`sublinear_tf` replaces a count $c$ by $1 + \ln c$, so
  the tenth "great" adds less than the first) + `LogisticRegression`
  with $C$ tuned over $\{1, 10, 100\}$ (or `LinearSVC`); multinomial NB as a second baseline that needs no tuning; keep
  punctuation and digits unless you have checked they are noise; fit inside a `Pipeline`. VERIFY (as of 2026-12) the
  scikit-learn defaults if you rely on them: the lab sets every flag it depends on explicitly.

## Exercises

Save your work to `my-work/E/e1_2_bow_tfidf.md` (or `.py`) and ask for a review.

1. **By hand:** (a) For the corpus "good film", "bad film", "not good film", write the count matrix (vocabulary sorted
   alphabetically), the document frequencies, the smoothed idf, and the L2-normalized TF-IDF row of the third document
   (3 decimals). (b) Which pair of documents is most similar by cosine? Compute it. (c) A unigram logistic model has
   weights good +2, bad −3, not −1, film 0 and bias 0. Using **counts** as features (not TF-IDF), compute the score
   $z$ and $P(\text{positive})$ for "not good film" and for "not bad film". Explain in one sentence why no choice of
   unigram weights can make both "good film" and "not bad film" positive *and* "bad film" and "not good film" negative
   when "not" has a single weight. (Hint: add up the scores of the two positive and the two negative phrases.)
2. **Code:** (a) **Negation marking:** add a rule to the tokenizer that prefixes every token after "not", "no",
   "never" or a word ending in "n't", up to the next punctuation mark, with `NOT_` (so "not bad at all ." becomes "not
   NOT_bad NOT_at NOT_all ."). Retrain the unigram and the uni+bigram TF-IDF models. Report validation accuracy, the
   vocabulary sizes, the weights of `NOT_good` and `NOT_bad`, and the predictions for the two "not good / not bad"
   sentences. Did it help, and is the difference outside the noise? (b) **Learning curve:** train uni+bigram TF-IDF
   logistic regression ($C$ = 10) and multinomial NB on the first 500, 1,000, 2,000, 4,000 and 8,000 training reviews and
   plot validation accuracy against training size. Where (if anywhere) does NB win, and why would you expect that?
3. **Think:** A colleague reports 0.94 accuracy on IMDB with TF-IDF + logistic regression, against our 0.889. Their
   notebook: (1) fits `TfidfVectorizer` on all 50,000 reviews, (2) splits 80/20 at random, (3) tries 40 combinations of
   `ngram_range`, `min_df` and `C`, and reports the best score on the 20% split, (4) uses all 50,000 reviews (so twice
   our training data). List each methodological problem, say how much each could inflate the number (big, small, or
   not a problem at all), and write the evaluation protocol you would ask for before believing the score.

## Takeaways

1. Bag of words = a sparse count vector per document (99.5% zeros on IMDB); TF-IDF reweights counts by
   $\ln\frac{1+n}{1+\text{df}} + 1$ and L2-normalizes rows, so rare words weigh more and length stops mattering.
2. Your from-scratch TF-IDF matches `TfidfVectorizer` to 6e-16 only with matching flags; your gradient-descent
   logistic regression matches scikit-learn's on the objective and on 99.35% of predictions ($\lambda = 1/(Cn)$).
3. On 8,000 IMDB reviews: counts 0.867, TF-IDF 0.885, + bigrams **0.8965** (test 0.889), NB 0.874. Differences under
   about 0.7 points on 2,000 validation reviews are noise.
4. Read the weights: they reveal shortcuts ("7", "4" are ratings in the text) and limits ("not bad" stays negative
   even with bigrams).
5. This number is the baseline every later text model must beat; a bag of words fails on structure (negation, contrast,
   sarcasm), which is where sequence models start to earn their cost.

**What builds on this:** [E1.3](e1_3_word2vec.md) (dense word vectors instead of sparse one-hot columns);
[E2.2](e2_2_lstm_gru.md) (an LSTM sentiment classifier that must beat this baseline); [F2.1](../F/f2_1_bert_gpt_t5.md)
(BERT and GPT-2 features against this baseline on IMDB); [I2.1](../I/i2_1_embeddings_semantic_search.md) and
[I2.2](../I/i2_2_postgres_pgvector.md) (TF-IDF as a retrieval baseline and the keyword half of hybrid search).

**References:** K. Spärck Jones, "A statistical interpretation of term specificity and its application in retrieval",
*Journal of Documentation*, 1972 (the idea of idf; VERIFY). A. L. Maas et al., "Learning Word Vectors for Sentiment
Analysis", ACL 2011 (the IMDB dataset; VERIFY). S. Wang, C. D. Manning, "Baselines and Bigrams: Simple, Good Sentiment
and Topic Classification", ACL 2012 (strong bag-of-words baselines; VERIFY). scikit-learn user guide, "Text feature
extraction" (VERIFY link: https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction).
