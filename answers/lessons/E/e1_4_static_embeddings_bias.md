# Answer key: E1.4 Subword and pretrained static embeddings (fastText, GloVe); `[RAI]` bias in embeddings

Lesson: [`lessons/E/e1_4_static_embeddings_bias.md`](../../../lessons/E/e1_4_static_embeddings_bias.md)

## Exercise 1 (by hand)

**Solution.** Checked in the first cell of [`e1_4_static_embeddings_bias_ex2.py`](e1_4_static_embeddings_bias_ex2.py).

(a) `<cat>` has 5 characters. $n = 3$: `<ca`, `cat`, `at>` (3); $n = 4$: `<cat`, `cat>` (2). **5 n-grams.** (fastText
also adds the whole word `<cat>` as its own entry.) A 10-letter word has 12 characters with the markers, and
$\sum_{n=3}^{6}(12 - n + 1) = 10 + 9 + 8 + 7 =$ **34** n-grams.

(b) Projection $\mathbf{e}\cdot\mathbf{g} = 0.6$. $\mathbf{e} - 0.6\,\mathbf{g} = (1 - 0.36,\; 0 - 0.48) = (0.64, -0.48)$, length
$\sqrt{0.4096 + 0.2304} = 0.8$, normalized **(0.8, −0.6)**. Check: length 1, and $(0.8)(0.6) + (-0.6)(0.8) = 0$.

(c) Means: career $(0.10 + 0.06)/2 = 0.08$, family $(-0.04 - 0.08)/2 = -0.06$, difference 0.14. Mean of all four 0.01;
squared deviations $0.0081 + 0.0025 + 0.0025 + 0.0081 = 0.0212$; sample variance $0.0212/3 = 0.00707$; std 0.0841.
$d = 0.14 / 0.0841 =$ **1.665** (by coincidence the same value as the lab's). The 6 splits give differences 0.14, 0.04,
0, 0, −0.04, −0.14; only the observed split reaches 0.14, so **p = 1/6 = 0.167**. A huge effect size with a p-value
that cannot go below 1/6: with 2 words per group the test has no power. That is why real WEAT tests use 8 or more
words per set, and why $d$ without $p$ (or $p$ without $d$) is incomplete.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) The 5 n-grams with markers, and 34 for a 10-letter word | 2 |
| (b) Projection, neutralized vector, and both checks (unit length, orthogonal) | 3 |
| (c) Effect size with the sample standard deviation | 2 |
| (c) Permutation p-value 1/6 and the comment on power | 3 |

**Likely mistakes:**

- Forgetting the `<` `>` markers (giving 1 + 0 n-grams for "cat").
- Not renormalizing after removing the projection.
- Using the population standard deviation (divide by 4), which gives $d = 1.92$.
- Counting the observed split as not part of the permutation set, or reporting p = 0.

## Exercise 2 (code)

**Solution:** [`e1_4_static_embeddings_bias_ex2.py`](e1_4_static_embeddings_bias_ex2.py).

```text
== 2(a) gender direction from one pair versus ten pairs ==
cosine(g from she-he, g from 10 pairs) = 0.856
correlation of the 18 occupation projections: 0.985
  homemaker     one pair +0.367   ten pairs +0.359
  receptionist  one pair +0.268   ten pairs +0.288
  nurse         one pair +0.278   ten pairs +0.270
  hairdresser   one pair +0.270   ten pairs +0.237
  boss          one pair -0.237   ten pairs -0.343
  engineer      one pair -0.162   ten pairs -0.237
  architect     one pair -0.193   ten pairs -0.228
  secretary     one pair -0.182   ten pairs -0.194
largest change in rank among the 18: 3 places

== 2(b) WEAT sensitivity: 200 random 8 + 8 subsets of 16 male and 16 female names ==
words missing from GloVe's top 50,000: none
lab's names: d = 1.665
200 subsets: mean d 1.655, 5th percentile 1.606, 95th 1.705, min 1.567, max 1.717
```

**(a) Reading it.** The two directions have cosine 0.856 (about 31°): close, but not the same. The occupation
*ordering* is nearly identical (correlation 0.985, no word moves more than 3 places), but the *magnitudes* change: "boss"
goes from −0.24 to −0.34. A single pair mixes gender with whatever else distinguishes "she" from "he" (pronoun
usage); averaging several pairs through PCA keeps what they share. Report which pairs defined the direction.

**(b)** Within these lists of common English first names, the effect size is stable: every one of the 200 subsets gives
$d$ between 1.57 and 1.72. So for this test the conclusion does not depend on which 8 names were picked. What the
experiment does **not** test: other name populations (names common in other cultures, names that are rarer in news text
and so have noisier vectors), other target word lists for "career" and "family", or other embeddings. Reporting a
single WEAT number is fine only together with the word lists and a sensitivity check like this one; published work has
found WEAT results can be sensitive to those choices (VERIFY before citing a specific paper).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Both directions computed correctly (pairs centred; one-pair direction normalized) | 3 |
| (a) Cosine and the projection correlation reported | 2 |
| (a) Interpretation: ordering stable, magnitudes change; why several pairs | 2 |
| (b) Names checked to be in the vocabulary; random subsets with a fixed seed | 2 |
| (b) Distribution reported (mean, percentiles) | 2 |
| (b) Correct conclusion (stable here) and what the check does not cover | 3 |

**Likely mistakes:**

- Subtracting the mean of the pair differences before the PCA (that removes the gender direction itself).
- Forgetting to orient the direction, so the signs flip between the two methods.
- Concluding "WEAT is robust" in general from one set of lists and one embedding.
- Using names that are not in the vocabulary (silently skipped, or a crash).

## Exercise 3 (think)

**Strong answer:** The engineer's check shows that, after neutralizing, the projection of the neutralized words on
one direction is zero, which is true by construction and so says nothing about the ranking. It does not show that the
vectors no longer encode gender (the lab recovers the original lean of 85% of words after neutralizing), and it does not
look at the system the customer asked about: a ranking of CVs, built from averages of word vectors, where gender can
also enter through names, pronouns, women's colleges, "netball captain", career gaps, and through words that are not
in the neutralized list.

How to test the ranking: assemble a set of CVs with ground-truth relevance for real job descriptions (or use counterfactual pairs: the
same CV with the name, pronouns and gendered activities swapped, which isolates gender). Measure, per group, the
distribution of scores and ranks, the selection rate in the top $k$ (and the ratio between groups, B4.6), and, if
relevance labels exist, a per-group true-positive rate (equal opportunity). Use enough CVs to put confidence intervals
on the gaps. Run it for the current system and for any mitigation, and also check that relevance does not collapse.
Mitigations to compare: removing names and gendered terms before embedding, a model that uses skills extracted from
the text, and post-processing of the ranking; debiasing GloVe is one candidate, to be judged by the same outcome test.

Model card: the embedding source and its training corpus; the known associations (projection, WEAT results, with the
word lists); the outcome audit protocol, results and confidence intervals; groups not covered (non-binary candidates,
other languages, names from other cultures); intended use (assist, not decide); and the monitoring plan.

**Weak answer:** "Hard debiasing removes gender from the vectors, so the ranking is now fair. Show the customer the
zero projection."

**Why the weak one fails:** it confuses a geometric metric that is zero by construction with the absence of bias, and
never measures the ranking the customer is asking about.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Explains that the zero projection is by construction and recoverability remains | 2 |
| Identifies other routes for gender into the ranking (names, proxies, non-neutralized words) | 2 |
| A concrete outcome test (counterfactual pairs or labelled set; per-group selection rate / TPR; CIs) | 3 |
| Compares mitigations by the same outcome test, including relevance | 1 |
| Model-card contents, including limitations and groups not covered | 2 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: subword vectors and bias in
embeddings (E1.4); fairness metrics and model cards (B4.6); permutation tests (A6.3a); PCA (B5.4).
