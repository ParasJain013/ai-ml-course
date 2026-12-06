# Answer key: F2.2 Pretraining: data pipelines, the objective, perplexity and compute cost

Lesson: [`lessons/F/f2_2_pretraining.md`](../../../lessons/F/f2_2_pretraining.md)

## Exercise 1 (by hand)

**Solution.** (Numbers checked in code.)

(a) Negative log-likelihoods: $-\ln 0.9 = 0.1054$, $-\ln 0.6 = 0.5108$, $-\ln 0.3 = 1.2040$, $-\ln 0.1 = 2.3026$. Mean
**1.0307 nats** per token, which is $1.0307/\ln 2 = $ **1.487 bits**. Perplexity $e^{1.0307} = $ **2.803**.

(b) Convert both to bits per byte: nats per token × tokens per character gives nats per character, ÷ ln 2 gives bits
per character, which is bits per byte on ASCII text.

- X: $\ln 80 = 4.382$ nats per token × 0.39 = 1.709 nats per character = **2.466 bits per byte**.
- Y: $\ln 60 = 4.094$ × 0.32 = 1.310 nats per character = **1.890 bits per byte**.

**Y is better, by 0.575 bits per byte.** Per-token perplexities cannot be compared across tokenizers. The conversion
is what decides it, not the fact that 60 is smaller than 80. (With other tokens-per-character ratios, a lower
perplexity can be the worse model, as the lab's bigram showed.)

(c) The fraction of equal signature entries is an average of $K$ yes/no trials, each "yes" with probability $J$.
Its standard error is $\sqrt{J(1-J)/K} = \sqrt{0.25/256} = $ **0.031**. A pair becomes a candidate if at least
one band of $r$ rows matches entirely: $1 - (1 - J^r)^b$.

- $J = 0.8$: $0.8^8 = 0.168$, so $1 - 0.832^{32} = $ **0.997**.
- $J = 0.5$: $0.5^8 = 0.0039$, so $1 - 0.9961^{32} = $ **0.118**.

(d) $C = 6ND = 6 \times 1.3\times10^9 \times 26\times10^9 = 2.03\times10^{20}$ FLOPs. The cluster delivers
$8 \times 312\times10^{12} \times 0.4 = 9.98\times10^{14}$ FLOP/s. Time $= 2.03\times10^{20} / 9.98\times10^{14} =
2.03\times10^5$ s = **56.4 hours** (about 2.4 days).

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Mean NLL, bits, perplexity | 3 |
| (b) Both converted to bits per byte in the right direction; Y better by ~0.58 | 3 |
| (c) Standard error; both candidate probabilities with the band formula | 3 |
| (d) 6ND, the cluster's achieved rate, hours | 3 |

**Likely mistakes:**

- (a) Averaging the probabilities first and then taking the log (gives $-\ln 0.475 = 0.744$). The mean of the logs
  is not the log of the mean.
- (b) Dividing by tokens per character instead of multiplying, or comparing perplexities directly.
- (c) Using $J^r$ alone (the chance that one band matches) instead of the chance that any of 32 bands match.
- (d) Forgetting the factor 6, or using the peak rate instead of 40% of it.

## Exercise 2 (code)

**Solution:** [`f2_2_pretraining_ex2.py`](f2_2_pretraining_ex2.py). Real output (abridged: the first-pipeline section, two of the five lowest scores and four of the five samples per rule are cut; the near-duplicate rule is shown in the table below):

```text
== (a) language score: fraction of words among the crawl's 1,000 most frequent ==
top words: ['the', 'and', 'a', 'of', 'to', 'is', 'in', 'it', 'i', 'this', 'that', 'was']
score quantiles  min 0.413  0.1% 0.503  1% 0.589  5% 0.653  median 0.779  95% 0.885  max 1.000
mean 0.775, sd 0.071; threshold 0.5 = 3.9 sd below the mean
  score 0.413: 'Corbin Bernsen gives a terrifically intense and riveting performance as Dr. Alan Feinstone'
  score 0.430: 'Loopy, but shrewd and formidable mob boss Vic (an excellent performance by Richard Dreyfus'
  ...
documents below 0.5: 21
probe sentences: German 0.26, French 0.11, Spanish 0.17, English 0.94

== (b) audit: 5 random removed documents per rule ==
[too short] 49 removed; sample:
  #17496: "I don't know why I like this movie so well, but I never get tired of watching it."
[too few letters] 5 removed; sample:
  #15618: 'Smallville episode Justice is the best episode of Smallville ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !'
[repeated lines] 4 removed; sample:
  #12006: "I really didn't have high expectations and I must admit that I wasn't disappointed. This movie is so terrible "
[language < 0.5] 21 removed; sample:
  #1922: 'Investigative reporter Darren McGavin (as Carl Kolchak) is back; this time, he\'s after "The Night Strangler". '

== (c) test-split documents that near-duplicate a training document (MinHash J >= 0.8) ==
test: 25,000 documents, 24,799 after exact dedup within the test split
cross-split LSH candidates 131; pairs with estimated J >= 0.8: 123; test documents involved: 123
of those pairs, 123 are identical after normalization
```

(a) **The honest result is that this crawl needs no language filter.** IMDB is English, so the score has a single
peak (mean 0.775, sd 0.071) with no second mode for other languages. The probe sentences score 0.11–0.26, far below
every real review. A threshold should sit in the gap between the two populations. Here there is no second population,
so the defensible choice is low enough to remove nothing English: about **0.35–0.4**, below the minimum (0.413) and
above the probes. The 0.5 threshold in the script was chosen as "4 sd below the mean" to show what goes wrong: it
removes 21 documents, and all of them are English reviews rich in names and rare words. A strong answer reads the
histogram, notices that it has one mode, tests the detector on known non-English text, and says that the threshold
must come from mixed-language data (or a real language-ID model, such as fastText's, VERIFY) before it can be trusted.

(b) Precision from the samples, judged on the full texts:

| Rule | Removed | Deserved removal (of the sample) | Comment |
|---|---|---|---|
| near duplicate | 15 | 5/5 | copies of a kept review (the lab confirmed the J estimate) |
| contaminated | 185 | 5/5 by definition | the rule is about the benchmark, not quality; 123 are whole benchmark reviews |
| too short | 49 | 0/5 as "low quality" | short but well-written reviews; the rule exists for *other* junk (menus, captions) |
| too few letters | 5 | 3/5 | punctuation spam yes; a list of episode ratings and a documentary's chapter list are useful text |
| repeated lines | 4 | 3/4 | three paste-twice reviews; one review repeats "Wow..." as a stylistic refrain |
| language < 0.5 | 21 | 0/5 | all English |

The lesson: every rule removes some good text, and the only way to know how much is to read samples. A strong answer
reports precision per rule, not one number for the pipeline, and suggests changing the rule rather than the threshold
when the errors share a cause (for example: count repeated *paragraphs* only when they are long).

(c) **123 test reviews are exact copies of training reviews** (all 123 near-duplicate pairs are identical after
normalization). This is the same number the lab's decontamination step found as "whole benchmark reviews", seen from
the other side. Any model trained on IMDB train and evaluated on IMDB test sees 0.5% of the test set in training.
Removing those 123 from the test set, or from training, would be the clean fix.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Language score implemented on the deduplicated crawl; histogram plotted | 2 |
| Threshold justified from the distribution, and the "no second mode" finding stated | 3 |
| Detector tested on known non-English text | 1 |
| Per-rule samples saved and read; a precision per rule | 3 |
| Cross-split near-duplicates computed with MinHash/LSH on the test split | 3 |
| Interpretation: what the cross-split copies mean for an IMDB evaluation | 2 |

**Likely mistakes:**

- Picking a threshold from a percentile ("drop the lowest 1%"), which always removes something even when nothing is
  wrong.
- Building the top-1,000 list from the raw crawl, before deduplication, so that copied reviews inflate their words.
- Comparing test documents only against the *filtered* training set, which already had the contaminated documents
  removed. You then find almost nothing and conclude there is no overlap.
- Comparing test signatures with training signatures made with *different* hash functions (a new random seed). The
  signatures must come from the same hash family to be comparable.

## Exercise 3 (think)

**Strong answer:** "A 3× drop in perplexity on 'held-out tickets' is far too good to announce before checking how it
was measured. In order:

1. **The held-out set**: was it split by time or by customer, or randomly by ticket? Support tickets come in threads
   and templates, so a random split puts near-copies in both halves, and the fine-tuned model has memorized them. I
   would run near-duplicate detection (MinHash) between train and held-out sets and re-split by time.
2. **Duplicates and templates within tickets**: auto-replies, signatures and macro text are easy to predict and
   inflate the gain. Measure perplexity with those removed, or per section.
3. **The tokenizer and units**: both numbers must use the same tokenizer and the same text. If the team added tokens
   or changed formatting, compare in bits per byte.
4. **Context and windowing**: same context length and same windowing for both models. Scoring the base model with
   short windows and the fine-tuned model with long ones changes perplexity by itself (the lab's GPT-2 went from 93 to
   54 just from context).
5. **Whether perplexity measures the product goal**: a lower perplexity means the model predicts ticket text better,
   including boilerplate. It does not mean the answers are correct, helpful or safe.

I would report: bits per byte on a time-split, deduplicated held-out set for both models, plus a task metric on a
sample of real tickets (answer accuracy or resolution rate judged by support staff, or a rubric-based LLM judge
checked against humans, I2.4), and say '3× lower perplexity' only if it survives the re-split."

**Weak answer:** "Perplexity went from 9.4 to 3.1, which is about three times better, so the claim is right; maybe also
check a few outputs."

**Why the weak one fails:** it treats perplexity as a linear quality scale, ignores leakage in the split, which is the
most likely explanation for a drop this large, and proposes no metric for what the product needs.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Suspects the split; proposes a time or group split and near-duplicate checking | 3 |
| Boilerplate and templates inflate the gain | 1 |
| Same tokenizer, or bits per byte | 2 |
| Same context and windowing | 1 |
| Perplexity is not the product metric; proposes a task metric | 2 |
| "3× better" is not what a perplexity ratio means | 1 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: perplexity, bits per byte and the
pipeline (F2.2); tokenization and units (F1.3); splits and leakage (B1.4); evaluation of LLM outputs (I2.4).
