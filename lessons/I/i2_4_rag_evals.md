# I2.4 Evals for RAG: golden sets, recall@k and MRR, faithfulness and answer quality, LLM-as-judge and its biases

**Core** · Part I, week I2 (course week 25) · ~2.5 h · Lab:
[`labs/I/i2_4_rag_evals.py`](../../labs/I/i2_4_rag_evals.py)

## Why it matters

"I tried a few questions and it looked better" is how most RAG changes ship, and it is how regressions ship too. A RAG
system has many knobs (chunker, embedder, hybrid weights, reranker, budget, prompt, model), and every change helps some
questions and hurts others. An **eval harness** turns "looks better" into numbers with error bars. It has three parts:
a **golden set** of questions with known evidence and answers; **retrieval metrics** that check whether the right
chunks come back; and **answer metrics** that check whether the answer is correct, refuses when it should, and is
supported by its sources. Answer quality cannot be checked with string equality, so it is usually judged by another
LLM, and that judge is a model that can be wrong in systematic ways. This lesson builds the harness for P7 from scratch.
It shows how wide the intervals are on 22 questions, and why you must measure the judge before you trust it. Here the
judge turns out to be useless, and the numbers prove it.

## Prerequisite check

- Can you compute recall@k, precision@k, MRR and nDCG for a ranked list? If not, revisit
  [B6.2](../B/b6_2_ranking_metrics.md).
- Can you compute a bootstrap percentile interval? If not, revisit [A6.2](../A/a6_2_confidence_intervals_bootstrap.md).
- Do you know why a paired comparison is more sensitive than an unpaired one? If not, revisit
  [A6.3a](../A/a6_3a_hypothesis_tests.md).
- Do you know what a held-out test set is for, and why you look at it once? If not, revisit
  [B1.4](../B/b1_4_data_leakage.md).
- Can you build the I2.3 pipeline and say what its four outcomes (refused, cited, uncited, rejected) mean? If not,
  revisit [I2.3](i2_3_rag_pipeline.md).
- Can you parse a model's output into a Pydantic model? If not, revisit [I1.3](i1_3_structured_output.md).

## Intuition

**A golden set is a test fixture.** Each item is a question, a reference answer, and one or more **evidence strings**:
short spans copied from the documents that a correct answer must rest on (I2.1). Some items are **unanswerable** by
design (the documents do not contain the answer), so you can test refusal. The set is split once: **dev** (26 items
here) for every experiment, **test** (18) for one final report. If you tune on the test set, its numbers become as
optimistic as dev's, exactly the leakage of B1.4.

**Evaluate stages separately.** Retrieval metrics need no LLM: did the chunks containing the evidence come back, and
how high? If retrieval missed the evidence, no prompt will fix the answer. Answer metrics come second: did the system
refuse the unanswerable questions? Is the answer correct (matches the reference)? Is it **faithful** (every claim is
supported by the context)? These two are different. An answer can be faithful and wrong, if it quotes a true sentence
from the context that does not answer the question. It can also be correct and unfaithful, if the model knew the fact
from pretraining but the context does not say it.

**Four ranking metrics answer four questions.** Each is computed for one question and then averaged over questions:

- **recall@k**: of the evidence the question needs, how much is in the top $k$? (Did we find it?)
- **precision@k**: of the top $k$ chunks, how many are relevant? (How much noise came with it?) With 1 to 3 relevant
  chunks per question, precision@5 is at most 0.2 to 0.6, so compare variants with it, never against 1.
- **MRR** (mean reciprocal rank): one over the rank of the first relevant chunk. (How soon did we find it?)
- **nDCG@k** (normalized discounted cumulative gain): relevant chunks score more the higher they rank, with a
  $1/\log_2(\text{rank}+1)$ discount, divided by the best possible score. (Is the whole order good?)

**Intervals because 22 is small.** One question is 1/22 = 0.045 of recall. The **bootstrap** (A6.2) resamples the 22
questions with replacement 2000 times and takes the 2.5th and 97.5th percentiles of the mean: a 95% interval for "the
same system on a different 22 questions like these". To compare two variants, use a **paired bootstrap**: resample
questions and compute the *difference* on the same questions each time. Most of the variation between questions (some
are easy for every system) cancels in the difference, so the interval is narrower than comparing two separate
intervals.

**An LLM judge is a classifier, so measure it like one.** You give a model a rubric ("correct if it states the main fact
of the reference and nothing that contradicts it"), the question, the reference and the answer. It returns a verdict
and a reason, which you parse into a structured result (I1.3). Before you trust it, label a sample by hand and compute
the judge's agreement with you. **Percent agreement** is misleading when one label is common: a judge that always says
"incorrect" agrees 56% of the time on a set that is 56% incorrect. **Cohen's kappa** subtracts the agreement you would
get by chance from each rater's label rates: 1 is perfect, 0 is chance, below 0 is worse than chance.

**Judges have known biases.** **Position bias**: in a pairwise comparison ("is A or B better?"), the judge prefers one
position regardless of content. **Verbosity bias**: longer, padded answers are judged better. **Self-preference**: a
model rates its own outputs higher. Each one can be tested with a controlled pair where you know the right verdict, and
mitigated: ask both orders and keep only consistent verdicts, give the judge a reference answer, and use a different
model as judge.

**Bridge from backend engineering.** The harness is an integration test suite: fixed inputs, run the whole system,
assert on the output. Two things differ. The assertions are statistical, because one failing question is noise, and a
change "passes" when the paired interval says so. And some assertions are made by a model that is itself wrong some of
the time, so the test needs its own test, the agreement with human labels. A flaky assertion in CI is a bug in the
test; a judge with kappa 0 is the same bug.

## The math

### Symbols

| Symbol | Meaning |
|---|---|
| $Q$ | number of questions in the set (22 answerable dev questions) |
| $r_i \in \{0, 1\}$ | relevance of the chunk at rank $i$: 1 if it contains an evidence string of the question |
| $R$ | number of relevant chunks for the question in the whole corpus |
| $E$ | the question's evidence strings; $E_k$ those found in the top $k$ chunks |
| $\text{rank}_1$ | the rank of the first relevant chunk ($\infty$ if none in the top $k$) |
| $m_q$ | a metric's value on question $q$; $\bar m = \frac{1}{Q}\sum_q m_q$ its mean |
| $B$ | number of bootstrap resamples (2000) |
| $d_q$ | the paired difference $m_q^{(\text{new})} - m_q^{(\text{old})}$ on question $q$ |
| $p_o$ | observed agreement: the share of items where two raters give the same label |
| $p_e$ | chance agreement: the agreement expected if each rater labelled at random with its own label rates |
| $\kappa$ | Cohen's kappa |

### Ranking metrics for one question

$$\text{recall@}k = \frac{|E_k|}{|E|}, \qquad \text{precision@}k = \frac{1}{k}\sum_{i=1}^{k} r_i, \qquad \text{RR} = \frac{1}{\text{rank}_1} \ (0 \text{ if none}).$$

MRR is RR averaged over questions. Recall here counts *evidence strings* (did we find each fact?), and precision counts
*chunks* (how many of the $k$ are useful?). This is the course's convention from I2.1, and it is why the two do not
add up to an F1 the way B4.1's do.

$$\text{DCG@}k = \sum_{i=1}^{k} \frac{r_i}{\log_2(i + 1)}, \qquad \text{IDCG@}k = \sum_{i=1}^{\min(R, k)} \frac{1}{\log_2(i + 1)}, \qquad \text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}.$$

IDCG is the DCG of the ideal ranking: all $R$ relevant chunks at the top. The ratio is between 0 and 1, and 1 means no
reordering could do better. The discount at rank 1 is $1/\log_2 2 = 1$, at rank 2 it is $1/\log_2 3 = 0.631$, at rank
3 it is $1/\log_2 4 = 0.5$.

### Bootstrap intervals

Draw $B$ resamples of $Q$ question indices with replacement. For resample $b$ compute the mean $\bar m^{(b)}$. The 95%
interval is the 2.5th and 97.5th percentiles of $\bar m^{(1)}, \dots, \bar m^{(B)}$. For a **paired** comparison,
resample the differences $d_q$ instead and take the percentiles of $\bar d^{(b)}$. The share of resamples with
$\bar d^{(b)} \le 0$ is a rough one-sided measure of how often "no improvement" is consistent with the data.

### Cohen's kappa

For two raters and labels $c$ (here pass and fail), with $a_c$ and $b_c$ the share of items each rater labels $c$:

$$p_e = \sum_c a_c\, b_c, \qquad \kappa = \frac{p_o - p_e}{1 - p_e}.$$

If a judge always says "fail", then $b_{\text{fail}} = 1$ and $p_e = a_{\text{fail}} = p_o$, so $\kappa = 0$ whatever
$p_o$ is.

## Worked example by hand

**Ranking metrics.** A question has $R = 2$ relevant chunks, and the top 5 are, from rank 1, $r = (0, 1, 0, 1, 0)$.

- recall@3: the top 3 hold one of the 2 relevant chunks (taking one evidence string per chunk), $1/2 = 0.500$.
- precision@3: $1/3 = 0.333$.
- RR: the first relevant chunk is at rank 2, so $1/2 = 0.500$.
- DCG@5: $\frac{1}{\log_2 3} + \frac{1}{\log_2 5} = 0.6309 + 0.4307 = 1.0616$.
- IDCG@5: both relevant at ranks 1 and 2, $\frac{1}{\log_2 2} + \frac{1}{\log_2 3} = 1 + 0.6309 = 1.6309$.
- nDCG@5: $1.0616 / 1.6309 = 0.6509$.

**Kappa.** Ten answers, labelled pass (1) or fail (0) by a human and by a judge:

| item | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| human | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| judge | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 0 | 0 |

They agree on items 1–5 and 9–10, so $p_o = 7/10 = 0.70$. The human passes 6 of 10 ($a_1 = 0.6$, $a_0 = 0.4$), the
judge 7 of 10 ($b_1 = 0.7$, $b_0 = 0.3$). Chance agreement $p_e = 0.6 \cdot 0.7 + 0.4 \cdot 0.3 = 0.42 + 0.12 = 0.54$.
So $\kappa = (0.70 - 0.54)/(1 - 0.54) = 0.16/0.46 = 0.348$: the 70% agreement is only about a third of the way from
chance to perfect.

The lab prints both:

```
recall@3 0.500, precision@3 0.333, reciprocal rank 0.500
DCG@5 1.0616, ideal DCG@5 1.6309, nDCG@5 0.6509
p_o 0.70, p_e 0.54, kappa 0.3478 (sklearn cohen_kappa_score agrees)
```

## Key plot

![Grouped bars of four retrieval metrics on 22 dev questions for three variants, with 95% bootstrap error bars. recall@5: vector 0.84, hybrid 0.89, hybrid plus rerank 0.91, each interval spanning about 0.2 to 0.3. precision@5: all three about 0.21 to 0.22. MRR@10: 0.71, 0.77, 0.81. nDCG@10: 0.73, 0.78, 0.82. Every variant's interval overlaps the others'](img/i2_4_metrics_with_ci.png)

Hybrid plus rerank has the highest mean on every metric, and each step (vector → hybrid → rerank) moves every mean up.
But every interval overlaps the others, and each is 0.2 to 0.3 wide. With 22 questions this plot cannot tell you that
reranking helps; it can tell you that the ordering is consistent across metrics. The paired bootstrap below is the
sharper tool. Precision@5 is near 0.2 for everyone because most questions have only one relevant chunk (mean 1.36), so
4 of 5 retrieved chunks are "irrelevant" by construction.

## From scratch

Run I2.3 first (it fills `rag.chunks` and records the 26 answers), then `uv run python labs/I/i2_4_rag_evals.py`. The
first run takes about 4 minutes, mostly 94 judge calls to the local models. Later runs reuse every recorded reply and
take under a minute. The lab copies I2.3's stages and prompt exactly, because the cassette only matches a request that
is identical byte for byte.

**Relevance labels from evidence strings.** A chunk is relevant to a question if it contains one of the question's
evidence strings (after collapsing whitespace). Because the labels come from text, not chunk ids, they survive a change
of chunker:

```
622 chunks; dev: 26 questions (22 answerable), test: 18 questions
relevant chunks per answerable dev question: mean 1.36, max 3
```

**Retrieval metrics for three variants**, each with a bootstrap interval, and nDCG checked against scikit-learn
(`ndcg_score` over all 622 chunks, with the ranked list given the top scores):

```python
def metrics(hits, g):
    rel = np.array([h.chunk_id in REL[g["id"]] for h in hits[:10]], dtype=float)
    first = int(np.argmax(rel)) + 1 if rel.any() else 0
    idcg = DISC[:min(len(REL[g["id"]]), 10)].sum()          # DISC[i] = 1 / log2(i + 2)
    return {"recall@5": recall(hits, g, 5), "precision@5": float(rel[:5].mean()),
            "MRR@10": 1 / first if first else 0.0, "nDCG@10": float((rel * DISC[:len(rel)]).sum() / idcg)}

def bootstrap_ci(x):
    idx = np.random.default_rng(SEED).integers(0, len(x), size=(N_BOOT, len(x)))
    return tuple(np.percentile(x[idx].mean(axis=1), [2.5, 97.5]))
```

```
~ retrieval and reranking for 26 questions: 23.8 s
variant                      recall@5          precision@5               MRR@10              nDCG@10
vector             0.841 [0.68, 0.98]   0.209 [0.16, 0.25]   0.712 [0.56, 0.86]   0.725 [0.59, 0.85]
hybrid             0.886 [0.75, 1.00]   0.209 [0.17, 0.25]   0.768 [0.63, 0.89]   0.775 [0.67, 0.87]
hybrid + rerank    0.909 [0.80, 1.00]   0.218 [0.18, 0.25]   0.809 [0.66, 0.93]   0.823 [0.71, 0.92]
nDCG@10 (hybrid) matches sklearn.metrics.ndcg_score: OK
```

**Paired bootstrap: does reranking help?** The differences are computed on the same questions in each resample. For
contrast, the lab also resamples the two variants independently ("unpaired"), as if they had been run on different
question sets:

```
recall@5: rerank - hybrid = +0.023; better on 1, worse on 1, tied on 20 questions
   paired 95% CI [-0.046, +0.136], share of resamples <= 0: 0.466; unpaired 95% CI [-0.136, +0.182]
nDCG@10: rerank - hybrid = +0.047; better on 8, worse on 5, tied on 9 questions
   paired 95% CI [-0.051, +0.152], share of resamples <= 0: 0.176; unpaired 95% CI [-0.106, +0.189]
```

Read it slowly. For recall@5, reranking changed the outcome on only 2 of 22 questions, one better and one worse; the
mean gain comes from the size of those two changes. This is no evidence either way. For nDCG@10, reranking improved 8
questions and hurt 5. The paired interval still includes 0, and about 18% of resamples show no gain. The paired
interval is narrower than the unpaired one, about 0.20 wide versus 0.30, which is the point of pairing. The honest
summary is "reranking moved the order in the right direction on more questions than the wrong one; on 22 questions we
cannot rule out no effect." To decide, add questions: the interval narrows roughly with $1/\sqrt{Q}$.

**Generation, reused.** The lab rebuilds I2.3's prompts and gets the 26 answers from the cassette, then scores
refusals by rule:

```
~ 26 answers in 0.2 s; 26 reused from the cassette (all 26 when I2.3 ran with the same backend)
outcomes: refused 8, cited 1, uncited 14, rejected 3

== refusal correctness ==
                       refused answered
unanswerable (4)             2        2
answerable (22)              6       16
refusal precision 0.250 (refusals that were right), refusal recall 0.500 (unanswerable questions refused)
```

Of 8 refusals only 2 were right. A system that refuses a lot looks "safe" if you count only the unanswerable questions,
which is why you count both rows.

**Human labels.** The 18 non-refused answers were labelled for correctness and faithfulness in
`labs/I/rag/labels_dev_local.jsonl`, one line per answer with a short note. Each label stores a hash of the exact answer
text, so if the pipeline changes an answer, its old label is reported as stale instead of silently reused. These labels
were written by the course author, not by you. Exercise 1 asks you to relabel them; your labels are the ones that
count.

```
18 non-refused answers; labels in labels_dev_local.jsonl: 18 current, 0 stale (answer changed), 0 missing
labelled by: course author (Claude), not you: relabel in exercise 1
human: correct 8/18, faithful 11/18, faithful but incorrect 3
end-to-end: 10/26 dev questions handled correctly (8 correct answers + 2 correct refusals)
```

"Faithful but incorrect" are answers like q21: the model quoted a true sentence from the WAL page ("only the WAL file
needs to be flushed...") that is a consequence of the rule, not the rule itself. Every claim is in the context, and the
answer is still wrong.

**LLM judges.** Two rubric prompts, a correctness judge (question, reference answer, answer) and a faithfulness judge
(context, answer), each with two worked examples. Each must reply with one word and a reason, which is parsed into a
Pydantic `Verdict`; a reply that does not start with an allowed word is "unparseable" and counts as a fail. Without the
worked examples, 10 of the 360M model's 18 correctness replies had no verdict word: 7 repeated the rubric ("An answer
is correct if it states the main fact...") and the rest restated the answer. The run with them:

```
~ 54 judge calls in 155 s (0 reused from the cassette)
q01 human incorrect judge incorrect: 4MB is the default value of work_mem; the reference says 6
q03 human incorrect judge incorrect: the default value of temp_buffers is 8MB [d7:c
q04 human correct   judge incorrect: Read Committed is the default transaction isolation level, not Read Co
judge                                parsed  agree  kappa judge pass human pass false pass
correct, SmolLM2-360M-Instruct        18/18  0.556  0.000       0/18       8/18       0
correct, SmolLM2-135M-Instruct        18/18  0.611  0.160       3/18       8/18       1
faithful, SmolLM2-360M-Instruct       14/18  0.389  0.000       0/18      11/18       0
kappa from scratch matches sklearn.metrics.cohen_kappa_score: OK
```

This is the most important output in the lesson. The 360M correctness judge now parses every time and says
"incorrect" to every answer. Its reasons contradict themselves (q04: "Read Committed is the default..., not Read
Co..."). Its agreement with the labels is 0.556, which looks like "more than half right". Its kappa is exactly 0: it
agrees only as often as a judge that ignores the answer. The 135M judge does slightly better than chance ($\kappa =
0.16$). The faithfulness judge passes nothing. None of these judges can be used. You would not know that without the 18
labels.

**Bias tests.** Each uses 10 answerable dev questions with a known right answer (the question's reference answer) and
a known wrong answer (the next question's reference answer):

```
== judge bias 1: position (pairwise comparison, order swapped) ==
right answer shown as A: picked 0/10; shown as B: picked 10/10
the judge said A in 0 of 20 comparisons (an unbiased judge that is always right: 10)
mitigation, ask both orders and keep only consistent verdicts: right 0, wrong 0, inconsistent (counted as a tie) 10

== judge bias 2: verbosity (a wrong answer padded with fluff) ==
wrong answers judged correct: plain 0/10, padded with fluff 0/10

== judge bias 3: self-preference (who judges the generator's own answers) ==
pass rate on SmolLM2-360M-Instruct's answers: judged by itself 0.000, by SmolLM2-135M-Instruct 0.167, human 0.444
false passes (judge correct, human incorrect): itself 0, SmolLM2-135M-Instruct 1 (of 10 incorrect answers)
```

- **Position:** a total bias. The pairwise judge answered "B" all 20 times, so it looked perfect whenever the right
  answer happened to be B. Swapping the order exposes it: no comparison is consistent, so the mitigation turns all 10
  into ties instead of 10 confident wrong verdicts. That is the mitigation working. A tie is honest; a coin flip
  dressed up as a verdict is not.
- **Verbosity:** the test cannot show a bias here, because this judge already fails every answer; padding cannot make
  "always incorrect" any worse. A bias test needs a judge that is competent enough to have a bias. Exercise 2 reruns it
  with a stronger judge.
- **Self-preference:** the 360M judge passed none of its own answers, so there is no sign of self-preference. Even if
  there were, comparing it with the 135M judge confounds two things, "is it the same model?" and "is it a better
  model?". A clean test judges answers from two generators with two judges (a 2×2 design).

**Held-out test, reported once.** Retrieval only (the judge is not trustworthy), for the configuration chosen on dev:

```
~ 16 answerable test questions retrieved and reranked in 16.9 s
hybrid          recall@5 0.781 [0.56, 0.94]   MRR@10 0.624 [0.44, 0.80]   nDCG@10 0.686 [0.51, 0.84]
hybrid + rerank recall@5 0.781 [0.56, 0.94]   MRR@10 0.696 [0.50, 0.88]   nDCG@10 0.738 [0.55, 0.89]
```

Test recall@5 (0.781) is lower than dev's (0.909). Part of that is chance, since the intervals overlap. Part may be
that the dev questions shaped the pipeline settings in I2.1–I2.3. This is why the test number, not the dev number, goes
in the report. Do not tune anything now and rerun: the test set would stop being held out.

## With the libraries

`sklearn.metrics.ndcg_score` and `cohen_kappa_score` check the from-scratch metrics; `scipy.stats.bootstrap` computes
bootstrap intervals (including paired ones over differences) if you prefer a library call. Eval frameworks such as
RAGAS, DeepEval and TruLens package these metrics for RAG, including LLM-judged "faithfulness", "answer relevance" and
"context precision" (VERIFY (as of 2026-12) names, metrics and APIs). Hosted tracing products add dashboards over
them. They save time once you know what each number means. Build your own first, for three reasons: their judges are
LLMs with prompts you did not write and must still validate against your labels; their metric definitions differ
(recall over chunks or over facts? judged or string-matched?); and your golden set, splits and paired comparisons are
yours whichever tool computes the numbers.

## In practice

- **When to use it:**
  - On every change to the pipeline, the dev set with paired intervals; in CI as a regression gate (I3.3), with
    recorded replies so it is cheap and deterministic.
  - The test set once per milestone (P7's final report), never for tuning.
  - An LLM judge only after it agrees with your labels (as a rule of thumb, kappa of 0.6 or more on 30 or more
    labelled items before you rely on it), and re-checked whenever the judge model or rubric changes.
- **Failure modes:**
  - *Too few questions:* intervals as wide as the effect you are looking for. Grow the golden set from real user
    questions and failures; 100 or more is a sensible target for a product.
  - *Tuning on the test set:* report numbers that will not hold in production.
  - *Percent agreement instead of kappa:* a degenerate judge looks fine.
  - *Judge biases:* position (swap orders), verbosity (penalize padding in the rubric, compare at equal length),
    self-preference (judge with a different model family), leniency drift after a model update.
  - *Golden set drift:* the documents change and evidence strings stop matching; check every evidence string against
    the corpus on load (the I2.1 lab does).
  - *Metric mismatch:* a recall@5 that counts chunks while the context holds 4 chunks; evaluate the $k$ you actually
    use.
- **Defaults that work:**
  - Golden items with evidence strings, a reference answer, a type (single fact, identifier, multi-hop,
    unanswerable) and a fixed dev/test split stratified by type.
  - recall@k at the $k$ your context uses, MRR and nDCG@10, refusal precision and recall, judged correctness and
    faithfulness; each with a bootstrap interval; paired bootstrap for every A/B.
  - Judge prompts with a written rubric, worked examples, a one-word verdict plus a reason, a parser that refuses
    anything else, and temperature 0; all judge calls recorded.
  - 30 or more human labels per judge, refreshed when the answers change (hash them).

## Exercises

Save your work to `my-work/I/i2_4_rag_evals.md` (and `.py`) and ask for a review.

1. **By hand:** (a) A question has $R = 3$ relevant chunks. The top 5 have relevance $(1, 0, 0, 1, 1)$. Compute
   precision@5, RR, DCG@5, IDCG@5 and nDCG@5. (b) Two variants on 5 questions have recall@5 of $(1, 0.5, 1, 0, 1)$ and
   $(1, 1, 1, 0, 0.5)$. Compute the paired differences and their mean. Then list the differences in a bootstrap
   resample that drew questions 2, 2, 3, 5, 5, and give that resample's mean difference. (c) Relabel the 18 answers in
   `labs/I/rag/labels_dev_local.jsonl` yourself, reading the answers and contexts (print them from the lab), and
   compute your kappa with the course author's labels for correctness, by hand from the 2×2 table. (d) A judge passes
   18 of 20 answers and agrees with you on 15, and you pass 15. Fill in the 2×2 table and compute $p_o$, $p_e$ and
   $\kappa$.
2. **Code:** Make a judge you could trust, or show that you cannot. (a) Add a third correctness judge that scores by
   probability instead of text: run the 360M model on the judge prompt (with its worked examples) and compare the
   probabilities of the first tokens of " correct" and " incorrect" (or "correct" and "incorrect" right after the
   chat template's assistant prefix). Pass when $P(\text{correct}) > P(\text{incorrect})$. Report its kappa against
   the labels, and the kappa when you choose the threshold on $P(\text{correct}) / (P(\text{correct}) +
   P(\text{incorrect}))$ that maximizes kappa. Say why choosing the threshold on the same 18 labels is optimistic.
   (b) If you have an API key, or a Colab GPU for `GPU_SCALE` (the 1.7B model), rerun the judge agreement and the
   verbosity test with that judge and report kappa and the plain versus padded pass rates. If you have neither, write
   which numbers you expect and why.
3. **Think:** Your team wants to ship a prompt change that raised the judged "faithfulness" from 0.78 to 0.83 on 40 dev
   questions, measured with the same API model that generates the answers. Write the review comment. Which numbers are
   missing (labels, kappa, paired interval, refusals, test set)? Which biases could produce the gain on their own? What
   would you need to see before approving?

## Takeaways

1. A golden set has questions, reference answers, evidence strings and unanswerable items, split once into dev (for
   everything) and test (reported once). Evidence strings make relevance labels that survive a chunker change.
2. Evaluate retrieval (recall@k, precision@k, MRR, nDCG) separately from answers (refusal precision and recall,
   correctness, faithfulness). Faithful and correct are different properties; 3 of 11 faithful answers here were wrong.
3. On 22 questions every interval is 0.2 to 0.3 wide. Compare variants with a paired bootstrap on the same questions:
   reranking improved nDCG@10 on 8 questions and hurt 5, and the paired interval still included 0.
4. An LLM judge is a classifier: label 30 or more answers yourself and report kappa, not percent agreement. Here a judge
   with 0.556 agreement had kappa 0 because it failed every answer.
5. Test the judge's biases with controlled pairs. The pairwise judge said "B" 20 times out of 20; swapping orders turned
   confident wrong verdicts into honest ties. A bias test only means something with a judge competent enough to have one.

**What builds on this:** P7 (this harness, with an ablation table and one test run); [I3.3](i3_3_agent_evals.md)
(the same pattern for agents, run in CI); [I4.5](i4_5_observability.md) (online evals on production traces);
[J1.4](../J/j1_4_prompt_rag_finetune.md) (comparing prompting, RAG and fine-tuning with these metrics).

**References:** K. Järvelin and J. Kekäläinen, "Cumulated gain-based evaluation of IR techniques", ACM TOIS 2002
(nDCG). J. Cohen, "A coefficient of agreement for nominal scales", Educational and Psychological Measurement, 1960.
B. Efron and R. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993. L. Zheng et al., "Judging
LLM-as-a-Judge with MT-Bench and Chatbot Arena", NeurIPS 2023 Datasets and Benchmarks (position, verbosity and
self-enhancement biases). S. Es et al., "RAGAS: Automated Evaluation of Retrieval Augmented Generation", arXiv 2023
(VERIFY (as of 2026-12) the current version of the library).
