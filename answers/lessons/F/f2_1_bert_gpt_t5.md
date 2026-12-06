# Answer key: F2.1 BERT, GPT and T5: encoder, decoder, encoder–decoder

Lesson: [`lessons/F/f2_1_bert_gpt_t5.md`](../../../lessons/F/f2_1_bert_gpt_t5.md)

## Exercise 1 (by hand)

**Solution.** (Numbers checked in code.)

(a) Rows are queries, columns keys; 1 = may attend.

- Encoder self-attention, shape **(4, 4)**, all ones: every source token sees every source token.
- Decoder self-attention, shape **(3, 3)**, lower triangular: `[1,0,0] [1,1,0] [1,1,1]`.
- Cross-attention, shape **(3, 4)** (target queries × source keys), all ones: every target position sees the whole
  source.

(b) 510 tokens are eligible (the 2 special tokens are never selected). 15% are selected: **76.5** expected. Of
those, 80% become `[MASK]` (**61.2**), 10% a random token (**7.65**), and 10% stay unchanged (**7.65**). **76.5**
positions contribute to the loss (all selected ones, including the unchanged ones). A causal LM on the same 512
tokens gets a loss at every position that has a next token: **511**. That is about 6.7× more training signal per
sequence, one reason MLM pretraining needs more steps for the same data.

(c) Words: the model **reads the** whole input **before it** writes a single word.

- Input: `the model <extra_id_0> whole input <extra_id_1> writes a single word`
- Target: `<extra_id_0> reads the <extra_id_1> before it <extra_id_2>`

(d) Row 2 is the query $[0, 1]$. Under the causal mask it sees keys 1 and 2, $[1,0]$ and $[0,1]$. Dot products are
$0$ and $1$. With $d_k = 1$ they are divided by $\sqrt{1} = 1$: scores $0, 1$, exponentials $1, 2.718$, weights
**0.2689, 0.7311**, output **[0.2689, 0.7311]**. With $d_k = 2$ it was $[0.3302, 0.6698]$. A smaller divisor makes
the score gaps bigger, so the softmax is sharper and leans further toward the best-matching key. This is why the
scale must match the real head size: with the wrong one, attention is too peaked (or too flat) at initialization.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Three masks with correct shapes, cross-attention not square | 3 |
| (b) Expected counts, loss positions for MLM and causal LM | 3 |
| (c) Input and target with sentinels in order, the final sentinel in the target | 3 |
| (d) Correct output, and the reason (sharper softmax) | 3 |

**Likely mistakes:**

- (a) Making cross-attention causal. The decoder may see the whole source; only its own future is hidden.
- (b) Counting only the `[MASK]` positions as contributing to the loss (the random and unchanged ones do too), or
  taking 15% of 512 instead of 510.
- (c) Forgetting the closing `<extra_id_2>` in the target, or reusing `<extra_id_0>` for both spans.
- (d) Changing $d_k$ in the scale but also cutting the vectors to one dimension. The exercise changes only the scale.

## Exercise 2 (code)

**Solution:** [`f2_1_bert_gpt_t5_ex2.py`](f2_1_bert_gpt_t5_ex2.py), 500 reviews, mean pooling, 5 folds. Real output:

```text
500 reviews, positive 0.492; GPT-2 tokens per review: median 212; longer than 64: 98%, 128: 88%, 256: 40%
TF-IDF (whole review): 0.786 +/- 0.035

== (a) accuracy against MAX_LEN (first tokens), mean pooling, 5-fold CV ==
MAX_LEN  64  distilbert-base-uncased  0.696 +/- 0.038
MAX_LEN  64  distilgpt2               0.718 +/- 0.040
MAX_LEN 128  distilbert-base-uncased  0.746 +/- 0.064
MAX_LEN 128  distilgpt2               0.760 +/- 0.052
MAX_LEN 256  distilbert-base-uncased  0.824 +/- 0.047
MAX_LEN 256  distilgpt2               0.794 +/- 0.048

== (b) the last 128 tokens instead of the first 128 ==
distilbert-base-uncased  last 128: 0.794 +/- 0.050; first 128: 0.746; fold-by-fold difference +0.048 +/- 0.023 (folds where last > first: 5 of 5)
distilgpt2               last 128: 0.798 +/- 0.047; first 128: 0.760; fold-by-fold difference +0.038 +/- 0.044 (folds where last > first: 4 of 5)
```

(a) Both models improve steadily with more tokens: about +0.05 per doubling for the encoder, +0.04 for the decoder.
88% of reviews are longer than 128 tokens, so at 128 the models never see most of the text. At 256 the encoder
(0.824) passes TF-IDF (0.786). With these fold standard deviations (0.035–0.05) the gap is suggestive, not
established. The numbers also differ from the lab's because of the sample: TF-IDF on 500 reviews (400 to train per
fold) is weaker than on the lab's 1,000 (0.858). A strong answer notices both: the comparison depends on the sample
size, because TF-IDF learns its vocabulary from the labelled data, while the transformer features are already
pretrained.

(b) The **last** 128 tokens beat the first 128: +0.048 for the encoder (better in 5 of 5 folds, fold differences
0.048 ± 0.023), +0.038 for the decoder (4 of 5, ± 0.044). The encoder's difference is consistent across folds and
larger than its spread. The decoder's is within noise. Reviews tend to put the verdict at the end ("Overall, avoid
it", "8/10"), while the start often retells the plot. The practical lesson: when you must truncate, think about where
the signal is. Head + tail truncation (first 64 + last 64) is a common trick for long documents.

The fold-by-fold comparison is the right one. Both settings use the same folds, so comparing the differences fold by
fold removes the variation between folds (which reviews land in which fold). Comparing the two means with their
separate standard deviations would hide a consistent effect.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Features for 64 / 128 / 256, same reviews and folds for every setting | 3 |
| Plot with TF-IDF as a reference line | 2 |
| Left truncation done with `truncation_side="left"` (special tokens kept) | 2 |
| Standard deviations reported; paired (fold-by-fold) comparison | 3 |
| Interpretation: more context helps, the verdict is at the end, which differences exceed the noise | 3 |
| Notes that the sample size changes TF-IDF's number | 1 |

**Likely mistakes:**

- Truncating the *string* (last 500 characters) instead of the tokens, then comparing settings with different
  amounts of text.
- Using a different random subset of reviews for each setting, which adds sampling noise to every difference.
- Fitting the scaler or the TF-IDF vocabulary on all 500 reviews before cross-validation (leakage, B1.4): keep them
  inside the pipeline.
- Calling a 0.01–0.02 difference "better" when the fold standard deviation is 0.04–0.06.

## Exercise 3 (think)

**Strong answer:**

"(1) **Ticket router, 12 categories, 20,000 labels:** start with a fine-tuned encoder (DistilBERT, or a BERT-base-size
model), with TF-IDF + logistic regression as the baseline to beat. With 20k labels, a small fine-tuned encoder is
accurate, cheap and fast (milliseconds on a CPU), and its probabilities can be calibrated for a 'send to a human'
threshold. Measure macro-F1 and per-class recall on a time-split test set, plus latency and cost per ticket. Could
be wrong if the categories depend on long threads (past 512 tokens) or change often. Then an LLM with the category
descriptions in the prompt adapts without retraining.

(2) **Semantic search over 2 million documents:** an encoder-based embedding model (a bi-encoder from the sentence
embedding family, I2.1), with documents embedded once and stored in a vector index. A reranker (cross-encoder) can be
added on the top results. Decoders are the wrong tool for embedding 2M documents at query time. Measure recall@10 and
nDCG on a set of real queries with judged relevant documents, against BM25. Could be wrong if the documents are full
of internal jargon, codes and IDs. There BM25 or a hybrid often wins, and the embedding model may need fine-tuning on
in-domain pairs.

(3) **One-paragraph summaries of long incident reports:** a hosted LLM (decoder) with a long context, or an open
instruction-tuned decoder if the data cannot leave. Encoder–decoders like T5 are trained for summarization, but
their input length (512 tokens for the original T5, VERIFY) is too short for long reports without chunking. Measure
faithfulness (no invented facts: check claims against the report), coverage of the key fields, and a human or LLM
judge with a rubric on a sample (I2.4), plus cost per report. Could be wrong if reports contain sensitive data that
cannot go to a hosted API, or if a fine-tuned smaller model is cheaper at volume once a few hundred good summaries
exist."

**Weak answer:** "Use GPT for all three because it is the most powerful model; it can classify, search and summarize."

**Why the weak one fails:** it ignores cost and latency at 2 million documents, ignores that classification with 20k
labels is a solved, cheap problem for encoders, gives no metric to decide, and names no way the choice could be
wrong.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Router: encoder fine-tune with a baseline, and a metric | 3 |
| Search: embedding model plus index, a retrieval metric, BM25 compared | 3 |
| Summaries: decoder/LLM with a reason about length, a faithfulness metric | 3 |
| A credible way each choice could be wrong | 1 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: model families and pretraining
objectives (F2.1); attention and masks (F1.1); text classification baselines (E1.2); embeddings and retrieval (I2.1);
cross-validation and leakage (B1.4).
