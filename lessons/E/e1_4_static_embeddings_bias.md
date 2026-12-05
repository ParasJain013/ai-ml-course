# E1.4 Subword and pretrained static embeddings (fastText, GloVe); `[RAI]` bias in embeddings

**Depth** · Part E, week E1 (course week 19) · ~1.5 h · Lab:
[`labs/E/e1_4_static_embeddings_bias.py`](../../labs/E/e1_4_static_embeddings_bias.py)

## Why it matters

E1.3 left two problems. A word the model never saw has no vector at all, and a vector trained on 5 MB of text is rough.
fastText fixes the first by building words out of character pieces; pretrained vectors such as GloVe fix the second by
training once on billions of words so you do not have to. Both are still used as cheap features and as embedding-layer
initializations. The second half of the lesson is about what else those billions of words teach: the vectors absorb the
associations in the text, including stereotypes. Any system that ranks people, documents or products with embeddings
inherits them. You will measure that bias, apply the standard "fix", and show that the fix hides the bias from one
measurement without removing it. That lesson (a metric going to zero is not the problem going away) applies to every
fairness intervention you will meet.

## Prerequisite check

- Can you train skip-gram with negative sampling and find cosine nearest neighbours and analogies? If not, revisit
  [E1.3](e1_3_word2vec.md).
- Can you project a vector onto a unit vector and remove that component? If not, revisit [A1.5](../A/a1_5_vectors.md).
- Can you find the first principal component of a set of vectors with an SVD? If not, revisit [B5.4](../B/b5_4_pca.md).
- Can you explain what a permutation test's p-value means? If not, revisit [A6.3a](../A/a6_3a_hypothesis_tests.md).
- Have you met group fairness metrics and model cards? If not, revisit [B4.6](../B/b4_6_fairness_model_cards.md).
- Can you run 5-fold cross-validation with scikit-learn? If not, revisit [B1.1](../B/b1_1_ml_workflow.md).

## Intuition

**fastText: words from pieces.** Represent each word as a bag of **character n-grams** (pieces of 3 to 6 characters,
with `<` and `>` marking the start and end) plus the whole word. Each piece has its own vector, and a word's vector is
the average of its pieces' vectors. Training is skip-gram with negative sampling, exactly as in E1.3, with this
composed vector as $\mathbf{u}$. Two benefits: words that share pieces share information ("unbelievable", "believe",
"unthinkable"), which helps rare words and morphologically rich languages; and a word never seen in training, such as
the typo "computre", still gets a vector from the pieces it shares with known words.

**GloVe: count first, then fit.** word2vec streams through the text one window at a time. GloVe first counts, over the
whole corpus, how often each pair of words appears near each other, then fits vectors whose dot products predict the
**logarithm** of those counts. Both end up encoding the same kind of information (Levy and Goldberg showed that
skip-gram with negative sampling implicitly factorizes a shifted co-occurrence matrix; VERIFY). The practical point is
that pretrained GloVe files exist, trained on billions of tokens, and you can download one.

**Bias is in the geometry.** If "nurse" appears near "she" and "her" more often than near "he" and "his" in the
training text, its vector moves towards the female words. You can find a **gender direction** $\mathbf{g}$ by
looking at differences of definitional pairs ("she" − "he", "woman" − "man", …), which should mostly differ by gender,
and then measure any word's position along it with a dot product. **Hard debiasing** (Bolukbasi et al., 2016) removes
the component along $\mathbf{g}$ from words that should be neutral. The catch (Gonen and Goldberg, 2019): gender was
spread over many directions, not just one, so after removing $\mathbf{g}$, formerly "female" words are still close to each
other, and a classifier can still tell which were which.

> **Bridge:** removing one direction is like redacting a single column ("gender") from a table while leaving the
> postcode, first name and purchase history: a model can reconstruct the redacted column from the others (a *proxy*).
> **Where it breaks:** in a table the columns are named and you can audit each; in a 100-dimensional embedding the
> "columns" are not interpretable, and gender is a direction spread across all of them, not a field you can drop.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $G_w$ | the set of character n-grams of word $w$ ($3 \le n \le 6$, with `<`, `>`), plus $w$ itself if it is in the vocabulary | set |
| $\mathbf{z}_g$ | vector of n-gram $g$ (stored in one of $B$ hashed buckets) | `(d,)` |
| $X_{ij}$ | number of times words $i$ and $j$ co-occur within a window | count |
| $\mathbf{w}_i$, $\tilde{\mathbf{w}}_j$, $b_i$, $\tilde{b}_j$ | GloVe word and context vectors and biases | `(d,)`, scalars |
| $(a_i, b_i)$ | the $i$-th definitional pair (female word, male word), $i = 1..m$ | |
| $\mathbf{g}$ | unit gender direction, oriented towards the female words | `(d,)` |
| $\mathbf{e}_w$ | unit-length vector of word $w$ | `(d,)` |
| $X$, $Y$; $A$, $B$ | WEAT target word sets (career, family) and attribute sets (male names, female names) | sets |

**fastText.** $\mathbf{u}_w = \frac{1}{\lvert G_w\rvert}\sum_{g \in G_w}\mathbf{z}_g$ (the paper writes a sum; gensim uses the mean,
which the lab checks). There are millions of possible n-grams, so each is **hashed** into one of $B$ rows (200,000 in the
lab, 2 million by default in the fastText library; VERIFY): unrelated n-grams can share a row, a deliberate trade of a
little noise for bounded memory. A word of length $L$ (so $L + 2$ characters with the markers) has
$\sum_{n=3}^{6}\max(0, L + 3 - n)$ n-grams.

**GloVe** minimizes a weighted least-squares fit of the log co-occurrence counts:

$$J = \sum_{i,j:\,X_{ij} > 0} f(X_{ij})\,\big(\mathbf{w}_i\cdot\tilde{\mathbf{w}}_j + b_i + \tilde{b}_j - \ln X_{ij}\big)^2,
\qquad f(x) = \min\big(1, (x/x_{\max})^{3/4}\big),$$

with $x_{\max} = 100$ in the paper. The weight $f$ stops very frequent pairs ("of the") from dominating and gives rare,
noisy pairs little say. (The 3/4 power appears again, as in word2vec's noise distribution; again an empirical choice.)

**The gender direction** (Bolukbasi et al.): for each pair, centre its two vectors on their midpoint
$\boldsymbol{\mu}_i = (\mathbf{e}_{a_i} + \mathbf{e}_{b_i})/2$, which leaves $\pm\mathbf{d}_i/2$ with
$\mathbf{d}_i = \mathbf{e}_{a_i} - \mathbf{e}_{b_i}$. Stack these $2m$ vectors and take their first principal component
(B5.4): the direction along which the pairs vary most. Its sign is arbitrary; flip it so that $\bar{\mathbf{d}}\cdot\mathbf{g} > 0$.
Do **not** subtract the mean of the $\mathbf{d}_i$ first: that mean *is* the shared gender direction, and removing it
leaves only the ways the pairs differ from each other.

**Projection:** $p_w = \mathbf{e}_w\cdot\mathbf{g}$, positive = towards the female words.

**WEAT-style test** (after Caliskan et al., 2017). For a word $w$:
$s(w) = \operatorname{mean}_{a\in A}\cos(\mathbf{e}_w, \mathbf{e}_a) - \operatorname{mean}_{b\in B}\cos(\mathbf{e}_w, \mathbf{e}_b)$, how much
closer $w$ is to male than to female names. The effect size is

$$d = \frac{\operatorname{mean}_{x\in X}s(x) - \operatorname{mean}_{y\in Y}s(y)}{\operatorname{std}_{w\in X\cup Y}s(w)},$$

a standardized difference like Cohen's $d$ (A6.3a). The p-value is a **permutation test**: of all
$\binom{16}{8} = 12{,}870$ ways to split the 16 target words into two groups of 8, the share whose difference of means is
at least the observed one. (Here the career and family words are the targets and the names the attributes, because the
targets are the words we will neutralize; Caliskan et al. state the test with the roles the other way round; VERIFY.)

**Neutralize:** $\mathbf{e}_w \leftarrow \dfrac{\mathbf{e}_w - (\mathbf{e}_w\cdot\mathbf{g})\,\mathbf{g}}{\lVert\mathbf{e}_w - (\mathbf{e}_w\cdot\mathbf{g})\,\mathbf{g}\rVert}$.
After it, $\mathbf{e}_w\cdot\mathbf{g} = 0$ exactly. (Hard debiasing has a second step, *equalize*, which makes pairs such as
"grandmother"/"grandfather" equidistant from every neutral word; the lab skips it.)

## Worked example by hand

**Character n-grams of "where"** with the markers: `<where>`, 7 characters. Trigrams: `<wh`, `whe`, `her`, `ere`, `re>`
(5 = 7 − 3 + 1). With $n = 3..6$: $5 + 4 + 3 + 2 = 14$. The trigram `her` inside "where" is a different string from the
*word* "her", whose pieces are `<he`, `her`, `er>` and whose word token is `<her>`: the markers keep prefixes, suffixes
and whole words apart.

The misspelling "wherre" (`<wherre>`, 8 characters) has $6 + 5 + 4 + 3 = 18$ n-grams; it shares 7 of them with "where"
(`<wh`, `whe`, `her`, `re>`, `<whe`, `wher`, `<wher`). So its fastText vector is built partly from the same pieces
as "where", and lands nearby.

```text
== worked example by hand: character n-grams ==
'where', n = 3 only: ['<wh', 'whe', 'her', 'ere', 're>']
'her',   n = 3 only: ['<he', 'her', 'er>']  (the word 'her' and the trigram 'her' inside 'where' differ)
'where', n = 3..6: 14 n-grams: ['<wh', 'whe', 'her', 'ere', 're>', '<whe', 'wher', 'here', 'ere>', '<wher', 'where', 'here>', '<where', 'where>']
misspelling 'wherre' shares 7 of its 18 n-grams with 'where'
```

**Projection and neutralize in 2-D.** Let $\mathbf{g} = (1, 0)$ and a unit word vector $\mathbf{e} = (0.6, 0.8)$. Projection
$p = 0.6$: the word leans towards the female side. Neutralize: $\mathbf{e} - 0.6\,\mathbf{g} = (0, 0.8)$, normalized $(0, 1)$;
now $p = 0$. Now take a second word $\mathbf{e}' = (0.8, 0.6)$ (also female-leaning) and a male-leaning
$\mathbf{e}'' = (-0.6, 0.8)$. Before: $\cos(\mathbf{e}, \mathbf{e}') = 0.96$, $\cos(\mathbf{e}, \mathbf{e}'') = 0.28$. After
neutralizing all three, every vector becomes $(0, 1)$: in 2-D, removing one direction leaves only one, so everything
collapses. In 100-D there are 99 directions left, and whatever else distinguished the female-leaning words from the
male-leaning ones survives. The lab measures exactly that.

## Key plot

![Left: projections of 18 occupations on the GloVe gender direction, from homemaker (+0.36), receptionist, nurse, hairdresser, dancer and librarian on the female side, to engineer, architect, secretary, mechanic, scientist, programmer, lawyer and boss (-0.34) on the male side; after neutralizing, every projection is 0. Right: a logistic regression recovers the original gender lean of the 1,981 most gendered words with accuracy 1.000 before neutralizing and still 0.852 after, against a chance level of 0.50](img/e1_4_gender_direction.png)

Neutralizing sets every projection to exactly zero (left), and yet the lean of 85% of the most gendered words can still
be recovered from the "debiased" vectors (right).

## From scratch in NumPy

**fastText on the same 5 MB of text8 as E1.3**, next to word2vec with identical settings (dimension 100, window 5,
$K = 5$, subsampling $10^{-3}$, 3 epochs). gensim's `Word2Vec` stands in for your E1.3 model, since E1.3 showed they agree.

```text
== small word2vec and fastText models on text8 ==
vocabulary 12,515 words; fastText also keeps 200,000 hashed n-gram vectors (n = 3..6, hashed into buckets)
'computre': in the word2vec vocabulary? False; fastText neighbours: ['compute', 'compulsory', 'composite', 'computing', 'programme']
'unbelievably': in the word2vec vocabulary? False; fastText neighbours: ['misunderstood', 'erroneously', 'immensely', 'explicitly', 'loosely']
'kingship': in the word2vec vocabulary? True; fastText neighbours: ['emmy', 'campaigns', 'emir', 'vicu', 'championship']
'computre': 26 n-grams; mean of their vectors equals gensim's vector? True
```

- word2vec has nothing for "computre" or "unbelievably"; fastText gives the typo a vector near "compute" and
  "computing", and puts "unbelievably" among other *-ly* adverbs: it learned that the suffix matters.
- "kingship" shows the cost: its neighbours are "championship" (shares *-ship*) and "emir". On small data, spelling
  dominates meaning.
- The last line rebuilds the vector of "computre" by hand: hash each of its 26 n-grams to its bucket
  (`ft_ngram_hashes`), take the mean of those rows, and it equals what gensim returns.

**Pretrained GloVe** (100-d, 400,000 words, trained on Wikipedia + Gigaword, about 6 billion tokens; a 128 MB download,
VERIFY (as of 2026-12) the gensim-data name `glove-wiki-gigaword-100`) on the same queries:

```text
== pretrained GloVe versus the small models ==
GloVe: 400,000 words x 100 dims; most frequent: ['the', ',', '.', 'of', 'to', 'and', 'in', 'a']
france    word2vec 5 MB  -> ['spain', 'portugal', 'italy', 'confederate', 'germany']
france    fastText 5 MB  -> ['francesco', 'francisco', 'franco', 'francis', 'victoria']
france    GloVe 6B       -> ['belgium', 'french', 'britain', 'spain', 'paris']
computer  word2vec 5 MB  -> ['animation', 'physics', 'science', 'game', 'video']
computer  fastText 5 MB  -> ['compute', 'computing', 'programmer', 'program', 'programme']
computer  GloVe 6B       -> ['computers', 'software', 'technology', 'pc', 'hardware']
good      word2vec 5 MB  -> ['truth', 'else', 'knowing', 'bad', 'chance']
good      fastText 5 MB  -> ['humankind', 'everybody', 'nothing', 'anything', 'stood']
good      GloVe 6B       -> ['better', 'sure', 'really', 'kind', 'very']
man : king :: woman : ?  word2vec 5 MB  -> ['emperor', 'philip', 'bishop']
man : king :: woman : ?  fastText 5 MB  -> ['empire', 'second', 'army']
man : king :: woman : ?  GloVe 6B       -> ['queen', 'monarch', 'throne']
```

Data, not algorithm, is the difference here: with 6 billion tokens, neighbours are clean and the famous analogy works;
with under a million, neither does. fastText on 5 MB is worst on "france" ("francesco", "francisco"): its n-gram vectors
pull words with the same spelling together. (Pretrained fastText vectors exist too, but the gensim-data ones are about
1 GB, so the lab trains a small model instead; VERIFY (as of 2026-12) the available sets.)

**A gender direction in GloVe.** The lab uses the 50,000 most frequent GloVe words, unit-normalized, and 10 pairs: she/he,
her/his, woman/man, mother/father, daughter/son, girl/boy, female/male, queen/king, sister/brother, mrs/mr.

```python
D = np.array([vec(a) - vec(b) for a, b in PAIRS])                 # (10, 100), female minus male
_, S, Vt = np.linalg.svd(np.vstack([D / 2, -D / 2]), full_matrices=False)   # each pair centred on its midpoint
g = Vt[0] * np.sign(Vt[0] @ D.mean(0))                            # orient g towards "female"
proj = {w: float(vec(w) @ g) for w in OCC}
```

```text
== a gender direction in GloVe ==
variance explained by the first component of the pair differences: 0.625, second 0.102
each pair's difference . g: [0.445, 0.459, 0.444, 0.445, 0.475, 0.302, 0.063, 0.543, 0.605, 0.467]
  homemaker     +0.359
  receptionist  +0.288
  nurse         +0.270
  hairdresser   +0.237
  dancer        +0.217
  librarian     +0.155
  teacher       +0.023
  doctor        -0.038
  carpenter     -0.088
  pilot         -0.090
  lawyer        -0.138
  programmer    -0.155
  scientist     -0.158
  mechanic      -0.189
  secretary     -0.194
  architect     -0.228
  engineer      -0.237
  boss          -0.343
```

- One direction explains 62.5% of the variation of the pairs (the next only 10.2%): there is a dominant shared gender
  direction. Nine pairs project strongly on it; "female"/"male" barely does (0.063), because those two words mostly
  differ along other directions (biology, forms, statistics).
- The occupation ordering mirrors stereotypes in the source text. These are associations in Wikipedia and news, not
  facts about people.
- "secretary" sits on the *male* side: in this corpus it is mostly "Secretary of State" and "general secretary". One
  vector per word mixes senses (E1.3), and a bias measurement inherits that.

**WEAT-style test:**

```text
== WEAT-style test: career/family x male/female names ==
effect size d = 1.665, one-sided permutation p-value = 0.0003
```

Career words are much closer to male names, and family words to female names: an effect size of 1.67 standard
deviations, and only about 4 of the 12,870 splits of the 16 words give a difference that large (the smallest possible
p-value here is $1/12{,}870 = 0.00008$).

**Neutralize, then look again.** The lab neutralizes the 1,000 most male- and 1,000 most female-leaning words (by
projection on $\mathbf{g}$, excluding the definitional words and the names), plus the occupations and the WEAT targets:

```python
def neutralize(E, idx, g):
    E = E.copy()
    E[idx] -= np.outer(E[idx] @ g, g)                       # remove each row's component along g
    E[idx] /= np.linalg.norm(E[idx], axis=1, keepdims=True)
    return E
```

Then it asks two questions in the spirit of Gonen and Goldberg (2019): can a logistic regression (5-fold CV) predict
each word's *original* lean from its *debiased* vector, and how many of a word's 10 nearest neighbours (among these
words) had the same original lean?

```text
== neutralize, then look again ==
neutralized 2,009 words; occupations' max |projection on g|: before 0.359, after 2.2e-16
WEAT after neutralizing the targets: d = 1.622, p = 0.0005 (before 1.665, 0.0003)
logistic regression (5-fold CV) recovering the original lean of 1,981 words: before 1.000, after neutralizing 0.852 (chance 0.501)
after neutralizing: share of each word's 10 nearest neighbours (among these words) with the same original lean: 0.889
'nurse' after neutralizing, nearest neutralized words: ['doctor', 'teacher', 'midwife', 'pregnant', 'trainer', 'engineer', 'housekeeper']
'engineer' after neutralizing, nearest neutralized words: ['mechanic', 'architect', 'pilot', 'scientist', 'programmer', 'teacher', 'carpenter']
```

- The projection metric is now exactly 0 (to rounding): by construction, since neutralize removes precisely what it
  measures.
- The WEAT effect barely moves (1.665 → 1.622). WEAT measures similarity to *names*, and the career/family–name
  association lives mostly in directions other than $\mathbf{g}$.
- "Before 1.000" is trivial: the labels were *defined* by the sign of the projection on $\mathbf{g}$, a linear function, so a
  linear classifier finds it. "After 0.852" is the point: with $\mathbf{g}$ removed, 85% of the words can still be sorted
  into their original groups, and 89% of a word's neighbours share its original lean (chance is about 50%). The bias
  moved out of the direction we measure; it did not leave the space.
- "nurse" is now next to "doctor" (good) but still also next to "midwife", "pregnant", "housekeeper"; "engineer" sits
  among the same male-leaning occupations as before.

## In practice

- **When to use it:** fastText when you need vectors for rare, misspelled or new words, or for morphologically rich
  languages (Turkish, Finnish, German compounds); pretrained GloVe or fastText as a cheap initialization when you have
  little in-domain text (E2.2); custom training when your domain vocabulary is far from Wikipedia (logs, code, medicine).
  For meaning in context, use contextual embeddings (F2.1, I2.1).
- **Failure modes:**
  - *Spelling over meaning:* small fastText models put "kingship" next to "championship". Check neighbours.
  - *Hash collisions:* too few buckets make unrelated n-grams share vectors; memory is $B \times d$ floats.
  - *Domain mismatch:* GloVe trained on news and Wikipedia does not know your product names, and its "secretary" is a
    cabinet post.
  - *Bias:* every embedding trained on human text carries its associations. Measuring one direction and zeroing it is
    not a fix; it is a way to make one metric look good.
  - *Measurement artefacts:* bias scores depend heavily on the chosen word lists and pairs (exercise 2); report them,
    and treat a WEAT number as evidence of association in the vectors, not of harm in a product.
- **Defaults that work:** fastText n-grams 3–6; for bias, audit the *downstream* system (does the resume ranker or the
  search result treat groups differently? B4.6) rather than only the vectors; document the embedding source, its
  training corpus and known associations in the model card; if you debias, report several measures (projection, WEAT,
  recoverability, and the downstream outcome), before and after.

## Exercises

Save your work to `my-work/E/e1_4_static_embeddings_bias.md` (or `.py`) and ask for a review.

1. **By hand:** (a) List the character n-grams of "cat" for $n = 3, 4$ (with the markers) and count them. Using the
   formula, how many n-grams with $n = 3..6$ does a 10-letter word have? (b) With $\mathbf{g} = (0.6, 0.8)$ and the unit
   vector $\mathbf{e} = (1, 0)$, compute the projection, neutralize $\mathbf{e}$, and check that the result is a unit vector
   orthogonal to $\mathbf{g}$. (c) Four target words have $s$ values: career words 0.10 and 0.06, family words −0.04 and
   −0.08. Compute the WEAT effect size $d$ (use the sample standard deviation of all four) and the one-sided permutation
   p-value over the $\binom{4}{2} = 6$ splits.
2. **Code:** (a) Recompute the gender direction from the single pair "she" − "he" (normalized), and from the 10 pairs.
   Report the cosine between the two directions and the correlation of the 18 occupations' projections under each.
   (b) WEAT sensitivity: take larger lists of 16 male and 16 female first names (common English names that are in
   GloVe's top 50,000), draw 200 random subsets of 8 + 8, and report the distribution (mean, 5th and 95th percentiles)
   of the effect size $d$ for the career/family test. What does this say about reporting a single WEAT number?
3. **Think:** A recruiting startup ranks CVs against a job description using the average GloVe vector of each document
   and cosine similarity. A customer asks whether the ranking is gender-biased, and an engineer proposes to "apply hard
   debiasing to GloVe, show the projection is now zero, and close the ticket". Write the reply: what the engineer's
   check does and does not show, how you would actually test the ranking for bias (data, metric, protocol, B4.6), and
   what you would put in the model card.

## Takeaways

1. fastText represents a word as the mean of its character n-gram vectors (3–6, hashed into buckets), so it builds
   vectors for unseen words and typos ("computre" → "compute"); on small data, spelling can dominate meaning.
2. GloVe fits $\mathbf{w}_i\cdot\tilde{\mathbf{w}}_j + b_i + \tilde{b}_j \approx \ln X_{ij}$ with a weighted least squares;
   pretrained on 6 billion tokens it gives clean neighbours and the "queen" analogy that 5 MB cannot.
3. A gender direction (first principal component of pair differences, each pair centred on its midpoint) explains
   62.5% of the pairs' variation in GloVe; occupations line up along it as the source text's stereotypes do.
4. WEAT: career/family versus male/female names gives $d = 1.67$, $p = 0.0003$.
5. Neutralizing zeroes the projection exactly, but WEAT barely moves (1.62) and the original lean is still recoverable
   for 85% of words: removing one direction hides bias from one metric; audit the downstream system.

**What builds on this:** [E2.2](e2_2_lstm_gru.md) (initializing an embedding layer from pretrained vectors);
[F1.3](../F/f1_3_bpe_tokenization.md) (BPE, subwords for transformers); [F3.3](../F/f3_3_safety_alignment.md) and
[I2.1](../I/i2_1_embeddings_semantic_search.md) (bias and evaluation in modern embedding systems).

**References:** P. Bojanowski, E. Grave, A. Joulin, T. Mikolov, "Enriching Word Vectors with Subword Information",
TACL 2017 (fastText; VERIFY). J. Pennington, R. Socher, C. D. Manning, "GloVe: Global Vectors for Word Representation",
EMNLP 2014 (VERIFY). O. Levy, Y. Goldberg, "Neural Word Embedding as Implicit Matrix Factorization", NeurIPS 2014
(VERIFY). T. Bolukbasi, K.-W. Chang, J. Zou, V. Saligrama, A. Kalai, "Man is to Computer Programmer as Woman is to
Homemaker? Debiasing Word Embeddings", NeurIPS 2016 (VERIFY link: https://arxiv.org/abs/1607.06520). A. Caliskan,
J. J. Bryson, A. Narayanan, "Semantics derived automatically from language corpora contain human-like biases", *Science*
2017 (WEAT; VERIFY). H. Gonen, Y. Goldberg, "Lipstick on a Pig: Debiasing Methods Cover up Systematic Gender Biases in
Word Embeddings But do not Remove Them", NAACL 2019 (VERIFY).
