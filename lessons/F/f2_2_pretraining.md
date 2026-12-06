# F2.2 Pretraining: data pipelines, objective, perplexity, compute cost

**Core** · Part F, week F2 (course week 22) · ~2 h · Lab:
[`labs/F/f2_2_pretraining.py`](../../labs/F/f2_2_pretraining.py)

## Why it matters

Your F1.4 GPT and a frontier model share one objective: predict the next token. What separates them is the data,
how it is cleaned, how many tokens of it are seen, and how much compute that costs. In practice you will rarely
pretrain from scratch, but you will judge models by their pretraining (what data, how many tokens, what perplexity),
compare language models with a metric that is easy to get wrong, and estimate what a training or fine-tuning run
costs before you ask for the GPUs. Without this, you compare perplexities that measure different things, train on
your own test set by accident, and budget a run that is off by a factor of ten.

## Prerequisite check

- Can you define cross-entropy in nats and convert nats to bits? If not, revisit
  [A6.4](../A/a6_4_entropy_cross_entropy_kl.md).
- Can you explain why a test set must not leak into training, including through near-copies? If not, revisit
  [B1.4](../B/b1_4_data_leakage.md).
- Can you say what tokens per character is and why per-token losses from different tokenizers cannot be compared? If
  not, revisit [F1.3](f1_3_bpe_tokenization.md) and [F1.4](f1_4_small_gpt.md).
- Do you know what a FLOP is and roughly what a GPU's peak throughput means? If not, revisit
  [C4.1](../C/c4_1_gpu_training.md) and [C4.2](../C/c4_2_mixed_precision.md).

## Intuition

**Pretraining is F1.4 at a larger scale, on cleaned data.** The model, the loss and the loop do not change. Three
things change: the data goes through a pipeline before training, the result is reported as perplexity or bits per
byte, and the cost is planned in FLOPs.

**The data pipeline** turns a raw crawl into a token file, in five steps. Each step prevents one failure:

1. **Normalize and remove exact duplicates.** Hash each document after normalization (lower-case, HTML removed,
   whitespace collapsed). Equal hashes mean equal text, so you keep one copy. *Prevents:* the model memorizing
   text it saw many times. A page copied 1,000 times gets 1,000 times the gradient. Lee et al. (2022) showed that
   deduplicated training data gives models that emit memorized text less often.
2. **Remove near-duplicates.** Two reviews that differ by one appended line have different hashes but are the same
   text for training. Comparing every pair is impossible ($n^2/2$ pairs: 310 million for 25,000 documents), so you
   use **MinHash** with **locality-sensitive hashing** (LSH). These find likely pairs without comparing every pair
   (the math is below). *Prevents:* the same memorization problem, from boilerplate and copies that were edited
   slightly.
3. **Decontaminate.** Remove training documents that overlap the benchmarks you will evaluate on, for example
   anything that shares a 13-word sequence with a test item (the GPT-3 paper used 13-grams). *Prevents:* inflated
   scores. A model that saw the test set reports memorization, not ability.
4. **Filter for quality** with cheap rules: too short, too few letters (symbol spam, tables), too many repeated
   lines. Production pipelines add language identification and model-based quality classifiers. *Prevents:* wasting
   tokens, and so compute, on text that teaches nothing.
5. **Tokenize, separate, pack.** Encode every document, append `<|endoftext|>` after each, concatenate everything into
   one long array of token ids, and cut it into fixed blocks of $T + 1$ tokens. Write the array as a **memmap**: a
   raw binary file that NumPy reads like an array without loading it into memory. *Prevents:* wasted computation on
   padding, and a slow data loader.

> **Bridge:** the pipeline is an ETL job. Exact dedup is a `SELECT DISTINCT` on a hash column, near-dedup is a fuzzy
> join, decontamination is an anti-join against the test table, the quality filters are data-quality checks, and the
> memmap is a columnar file the trainer scans. **Where it breaks:** in a warehouse, a duplicate row is a counting bug
> you can fix later. Here the consumer *memorizes* what it reads, and it cannot be un-trained cheaply. A duplicate or a
> leaked test item that reaches training is baked into the weights.

**Packing crosses document boundaries.** A block of 1,024 tokens usually holds the end of one review, a separator,
and the start of the next. Attention can then look across the separator. Most pretraining runs accept this and let
`<|endoftext|>` tell the model that a new document began. Masking attention per document is possible, but it costs
more code and some speed.

**Perplexity** is the exponential of the average cross-entropy per token. Read it as "the model is as unsure as if it
picked uniformly among this many tokens". A perplexity of 1 is certainty; a uniform guess over $V$ tokens gives $V$.
The catch: it is *per token of the model's own tokenizer*. A tokenizer with longer tokens makes each prediction
harder, which raises perplexity per token, while the model can be better per character. Comparing perplexities across
tokenizers compares different units. **Bits per byte** fixes this: total information over the raw UTF-8 bytes of the
text, which every model sees in the same way.

**Compute** has a convenient rule: training costs about $6ND$ floating-point operations, for $N$ parameters and $D$
training tokens. The next section derives the 6.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $x_1, \dots, x_{n+1}$ | the evaluation text as token ids | integers in $[0, V)$ |
| $p_\theta(x_{t+1} \mid x_{\le t})$ | the model's probability of the actual next token | scalar in $(0, 1]$ |
| $n$ | number of predicted tokens | integer |
| $\bar\ell$ | mean negative log-likelihood, nats per token | scalar |
| $n_{\text{char}}$, $n_{\text{byte}}$ | characters and UTF-8 bytes covered by the predicted tokens | integers |
| $A$, $B$ | the sets of shingles (word $k$-grams) of two documents | sets |
| $h_1, \dots, h_K$ | $K$ random hash functions | functions to integers |
| $N$, $D$, $C$ | parameters, training tokens, training FLOPs | scalars |

**Perplexity.** With the model scoring every token of the text from its left context:

$$\bar\ell = -\frac{1}{n}\sum_{t=1}^{n}\log p_\theta(x_{t+1} \mid x_{\le t}), \qquad \text{PPL} = e^{\bar\ell}.$$

This is the same number as the mean cross-entropy loss (A6.4), so training loss and log-perplexity are one quantity.
Because $\bar\ell$ is an average of logs, $e^{\bar\ell}$ is the geometric mean of $1/p$: perplexity 4 means "on
average, as unsure as a fair four-way choice".

**Per character and per byte.** Sum the nats first, then divide by what they covered:

$$\text{nats/char} = \frac{n\,\bar\ell}{n_{\text{char}}}, \qquad \text{bits/byte} = \frac{n\,\bar\ell}{n_{\text{byte}}\,\ln 2}.$$

Since $n / n_{\text{char}}$ is the number of tokens per character, the first formula is also
$\text{nats/char} = \bar\ell \times (\text{tokens per character})$: a per-token number converts to a per-character
one by *multiplying* by tokens per character. Dividing by $\ln 2$ turns nats into bits
($\log_2 z = \ln z / \ln 2$). On ASCII text one character is one byte, so bits per byte is nats per character divided
by 0.693. Two models with different tokenizers produce different $n$ on the
same text. $n_{\text{byte}}$ is the same for both, so bits per byte compares them fairly.

**Context matters too.** $p_\theta(x_{t+1} \mid x_{\le t})$ depends on how much left context the model gets. Text
scored in non-overlapping windows of 1,024 tokens gives the first token of each window no context. With windows of
128, that happens eight times as often. Always report the context used.

**Jaccard similarity and MinHash.** Near-duplicate means a large Jaccard similarity of the shingle sets:

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}.$$

MinHash estimates $J$ without comparing the sets. For one random hash function $h$, look at $\min_{a \in A} h(a)$ and
$\min_{b \in B} h(b)$. Take the shingle in $A \cup B$ with the smallest hash overall. It is equally likely to be any
shingle of the union, and the two minima are equal exactly when that shingle is in both sets. So:

$$P\Big(\min_{a \in A} h(a) = \min_{b \in B} h(b)\Big) = \frac{|A \cap B|}{|A \cup B|} = J(A, B).$$

With $K$ independent hash functions, each document gets a **signature** of $K$ minima. The fraction of equal signature
entries estimates $J$, with a standard error of about $\sqrt{J(1 - J)/K}$ (a binomial proportion, A5.2).

**LSH banding.** Cut each signature into $b$ bands of $r$ rows ($K = br$). Two documents become a *candidate pair* if
any band is identical. One band matches with probability $J^r$, so at least one of $b$ bands matches with probability
$1 - (1 - J^r)^b$. With $b = 32$, $r = 4$: a pair at $J = 0.8$ becomes a candidate with probability
$1 - (1 - 0.41)^{32} \approx 1$, and a pair at $J = 0.2$ with probability $1 - (1 - 0.0016)^{32} = 0.05$. Only
candidates are compared, so the $n^2$ comparisons drop to the few pairs that share a bucket.

**Compute: $C \approx 6ND$.** A linear layer with weight matrix `(d_in, d_out)` does one multiply and one add per weight
per token: $2 \times$ (number of weights) FLOPs in the forward pass. Over all layers, the forward pass costs about $2N$
FLOPs per token. The backward pass computes two products per weight (the gradient with respect to the input, to pass
back, and with respect to the weight, to update it), so it costs about $4N$. The total is $6N$ per token and $6ND$ for
the run (Kaplan et al., 2020, who count only non-embedding parameters). The attention scores $\mathbf{Q}\mathbf{K}^\top$
have no weights, so they are not in $N$. They add about $2 L T d$ forward FLOPs per token for $L$ layers and context
$T$, against $2N \approx 24 L d^2$ for the weights (a block has $12d^2$ parameters, F1.2), so they are small when
$d \gg T/12$. Hoffmann et al. (2022) computed the exact count for their models and found it within 10% of
$6ND$ (their Table A4).

**From FLOPs to GPU-hours.** Divide by the throughput you actually get:

$$\text{seconds} = \frac{6ND}{\text{peak FLOP/s} \times \text{MFU}},$$

where **MFU** (model FLOPs utilization) is the fraction of the hardware peak your run achieves. Large, well-tuned runs
reach roughly 40–60% on modern GPUs; small models and slow data loaders get far less (VERIFY (as of 2026-12) current
reports).

## Worked example by hand

**Perplexity.** A model gives the actual next tokens probabilities 0.5, 0.25, 0.125 and 0.5. The negative logs are
$\ln 2 = 0.6931$, $\ln 4 = 1.3863$, $\ln 8 = 2.0794$ and $0.6931$; their mean is $\bar\ell = 1.2130$ nats. So
$\text{PPL} = e^{1.2130} = 3.3636$. In bits, the four values are 1, 2, 3 and 1 bits (mean 1.75), and
$2^{1.75} = 3.3636$: the same number.

**Bits per byte.** If those 4 tokens cover 10 bytes: total $4 \times 1.2130 = 4.852$ nats $= 4.852 / 0.6931 = 7$ bits,
so $7 / 10 = 0.7$ bits per byte.

**Jaccard.** "the cat sat on the mat" and "the cat sat on a mat", with 3-word shingles:
$A = \{$the cat sat, cat sat on, sat on the, on the mat$\}$ and $B = \{$the cat sat, cat sat on, sat on a, on a
mat$\}$. They share 2 shingles, and the union has 6, so $J = 2/6 = 0.333$. One changed word breaks every shingle that
contains it, so $J$ drops fast. That is why near-duplicate thresholds look high (0.8) even for documents that read
almost the same.

**Compute.** GPT-2 small ($N = 124$M) on $D = 10$B tokens: $6 \times 1.24\times10^8 \times 10^{10} = 7.44\times10^{18}$
FLOPs. A T4's fp16 tensor-core peak is about 65 TFLOP/s (VERIFY on NVIDIA's datasheet). At 40% MFU, that is
$7.44\times10^{18} / (0.4 \times 6.5\times10^{13}) = 286{,}000$ s $\approx 79.5$ GPU-hours.

```text
== worked example by hand ==
probabilities of the actual tokens [0.5, 0.25, 0.125, 0.5]
negative log-likelihoods (nats) [0.6931, 1.3863, 2.0794, 0.6931]; mean 1.2130
perplexity exp(mean) = 3.3636 (= 2^1.75: as unsure as a fair choice among 3.36 tokens)
if those 4 tokens are 10 bytes of text: total 4.8520 nats = 7.0000 bits -> 0.7000 bits per byte
3-shingles A ['cat sat on', 'on the mat', 'sat on the', 'the cat sat']
3-shingles B ['cat sat on', 'on a mat', 'sat on a', 'the cat sat']
Jaccard |A & B| / |A | B| = 2 / 6 = 0.3333
compute for N = 124M parameters on D = 10B tokens: 6 N D = 7.440e+18 FLOPs; at 40% of a T4's 65 TFLOP/s: 79.5 GPU-hours
```

## Key plot

![Left: GPT-2 tokens left after each pipeline stage, from 7.28M raw to 7.19M after quality filtering; decontamination removes the most (0.81% of the raw tokens). Right: for the character bigram, the 1.07M-parameter GPT and GPT-2 small at contexts 128 and 1024, perplexity per token (orange) is lowest for the bigram at about 12, while bits per byte (green) is highest for the bigram at about 3.6 and lowest for GPT-2 with 1024 tokens of context at about 1.9](img/f2_2_pipeline_and_units.png)

On the left, each stage removes a little from this fairly clean corpus (the y-axis does not start at 0). On the right
is the unit trap. Perplexity per token ranks the bigram best because its "tokens" are single characters, which are
easy to predict one at a time. Bits per byte, the fair unit, ranks it worst.

## From scratch in NumPy

The lab treats IMDB's 25,000 training reviews as a small web crawl, and its 25,000 test reviews as a benchmark that
must not leak into pretraining. Tokens are counted with GPT-2's tokenizer (`tiktoken`), because a real pipeline uses
one fixed, already-trained tokenizer.

```text
== data: a small 'crawl' (IMDB train) and a 'benchmark' (IMDB test) ==
crawl: 25,000 documents, 33,126,741 characters; benchmark: 25,000 documents
raw HTML line breaks: 14,665 crawl documents contain '<br />'
```

**Step 1, exact dedup.** Hash the normalized text with SHA-1 and keep the first document for each digest. The kept text
is the original, cleaned (`<br />` becomes a newline). Normalization is only for comparing:

```python
def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " ", text.lower())).strip()

h = hashlib.sha1(normalize(s).encode("utf-8")).hexdigest()   # same text -> same digest
```

```text
== pipeline 1: normalize, exact dedup ==
exact dedup            kept 24,902 docs,  7,257,628 tokens  (removed    98 docs,    21,265 tokens = 0.29% of the raw tokens)
most copies of one review: 3
```

Ninety-eight reviews in a curated research dataset are exact copies. A web crawl has far more: boilerplate, mirrors,
and pages that quote each other.

**Step 2, MinHash and LSH.** Each document becomes a set of 5-word shingles, each shingle a 32-bit `crc32`. The
$K = 128$ hash functions are $h_i(x) = (a_i x + b_i) \bmod p$ with random $a_i, b_i$ and a prime $p$ just above
$2^{32}$. The signature is the minimum of each, computed for all shingles at once:

```python
def minhash(text):
    x = np.fromiter((zlib.crc32(s.encode()) for s in shingles(text, 5)), dtype=np.uint64)   # (n_sh,)
    return ((np.outer(x, ha) + hb) % PRIME).min(axis=0)                                      # (n_sh, K) -> (K,)
```

Each band of 4 signature entries is a dictionary key. Documents that land in the same bucket for any band become
candidates, and only candidates get their estimated $J$ computed:

```text
== pipeline 2: near-duplicate removal with MinHash + LSH ==
two sentences one word apart: true Jaccard 0.3571, MinHash estimate 0.2969 (128 hashes)
LSH (32 bands x 4 rows): 28 candidate pairs out of 310,042,351 possible; 15 with estimated Jaccard >= 0.8
example pair (estimate 0.984): 284 and 292 words, identical for the first 284; then '' vs 'rated r for graphic violence and'
near dedup (MinHash)   kept 24,887 docs,  7,253,982 tokens  (removed    15 docs,     3,646 tokens = 0.05% of the raw tokens)
```

The first line is the estimator's noise. With $J = 0.36$ and $K = 128$, the standard error is
$\sqrt{0.36 \times 0.64 / 128} = 0.042$, so 0.297 is 1.4 standard errors low: normal. LSH looked at 28 pairs instead of
310 million. The example is a typical near-duplicate: the same review posted twice, once with an extra line at the
end.

**Step 3, decontamination.** Hash every 13-word sequence of every benchmark review into a set, then drop any crawl
document that shares one:

```text
== pipeline 3: decontamination against the benchmark (13-gram overlap) ==
crawl documents sharing at least one 13-gram with the benchmark: 185; of these, 123 are the whole benchmark review
documents with exactly 1 shared 13-gram: 10 (often a quoted line or a stock phrase)
decontamination        kept 24,702 docs,  7,195,104 tokens  (removed   185 docs,    58,878 tokens = 0.81% of the raw tokens)
```

One hundred twenty-three test reviews appear word for word in the training split of the same dataset. A model
pretrained on this "crawl" and then evaluated on IMDB test would have seen those answers.

A bug worth knowing about came up while writing this lab. With 32-bit `crc32` hashes for the 13-grams, 5,665
documents (23%) were flagged, almost all by accident. The benchmark has 5.3 million 13-grams, so a random 32-bit value
collides with one of them with probability $5.3\times10^6 / 2^{32} \approx 1/800$. A review has about 240 13-grams, so
about a quarter of reviews collide at least once. This is the birthday problem, and the lab now uses 64-bit hashes
(`blake2b`, 8 bytes). The MinHash step can keep 32-bit shingle hashes because there a collision only nudges one
estimate between two documents.

**Step 4, quality filters.** Four rules: fewer than 30 words; letters under 75% of the non-space characters; more than
30% repeated lines; one word more than 20% of the text.

```text
== pipeline 4: quality filters ==
  too short (< 30 words): 49
  too few letters (< 75% of non-space characters): 5
  repeated lines (> 30% duplicates): 4
  letters 0.229: 'Smallville episode Justice is the best episode of Smallville ! ! ! ! ! !'
  letters 0.578: 'This movie is the only movie to feature a scene in which Michael Jackson'
  letters 0.663: 'As so many others have written, this is a wonderful documentary. Here is'
  letters 0.725: '>>>>>>>>>>>>> >>>>>>>>>>>>>>>>> >>>>>>>>>>>>>>>>>>>>>> >>>>>>>> >>>>>>> '
  letters 0.733: 'This is my favorite show. I think it is utterly brilliant. Thanks to Dav'
quality filters        kept 24,644 docs,  7,191,667 tokens  (removed    58 docs,     3,437 tokens = 0.05% of the raw tokens)
```

Look at what the letter rule removed. Two are spam ("! ! ! !", ">>>>"). Three are real reviews: one ends with a long
run of dots, one lists a documentary's chapters with their dates, and one lists every episode with a score ("46 Long:
4.5/5"). Heuristics have false positives, so always print a sample of what each rule removes before trusting it.

**Step 5, tokenize, separate, pack.** Append `<|endoftext|>` (id 50256) after each document, store the ids as
`uint16` (GPT-2 ids are below 65,536, so 2 bytes per token), cut into blocks of 1,025 tokens (1,024 inputs plus the
shifted target), and write a memmap:

```python
mm = np.memmap(path, dtype=np.uint16, mode="w+", shape=(n_blocks * (PACK_BLOCK + 1),))
mm[:] = arr[: n_blocks * (PACK_BLOCK + 1)]
reader = np.memmap(path, dtype=np.uint16, mode="r").reshape(n_blocks, PACK_BLOCK + 1)   # no loading, no parsing
```

```text
== pipeline 5: tokenize, add <|endoftext|>, pack, write a memmap ==
stream 7,216,311 tokens (24,644 documents + 24,644 separators); 7,040 blocks of 1024 + 1 tokens; 311 leftover tokens dropped
file outputs/f2_2/imdb_train_gpt2.uint16: 14.4 MB
block 7: 3 separators inside it; a block spans documents, so attention crosses document boundaries unless you mask it (the usual choice: don't, and let <|endoftext|> mark the edge)
blocks containing at least one separator: 6979 of 7040
```

```text
== pipeline summary ==
raw                    25,000 docs   7,278,893 tokens (100.00%)
exact dedup            24,902 docs   7,257,628 tokens (99.71%)
near dedup (MinHash)   24,887 docs   7,253,982 tokens (99.66%)
decontamination        24,702 docs   7,195,104 tokens (98.85%)
quality filters        24,644 docs   7,191,667 tokens (98.80%)
```

This corpus loses 1.2%. On a raw web crawl, the same steps typically remove most of the text (VERIFY (as of 2026-12)
figures from public data reports such as FineWeb's).

**Perplexity from scratch.** The second half of the lab trains F1.4's GPT on tiny Shakespeare for 500 steps (a
shortened P6 run), then scores the validation text in non-overlapping 128-token windows. It takes the log-softmax by
hand, picks the log-probability of each actual next token, and sums:

```python
logprobs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)        # (T, V), log softmax
total += -logprobs[torch.arange(len(y)), y].sum().item()                 # log p(actual next token)
```

```text
== perplexity from scratch, and three units ==
our GPT (128-token windows): 43,755 predicted tokens covering 111,539 characters = 111,539 bytes
  mean NLL 4.4865 nats/token -> perplexity 88.81 per token
  total nats / characters = 1.7600 nats/char; / (bytes x ln 2) = 2.5391 bits/byte
character bigram: 2.4819 nats/char -> perplexity 11.96 per character, 3.5806 bits/byte
perplexity says the bigram (12.0) beats our GPT (88.8); bits per byte says the GPT is better by 1.04 bits on every byte: the two perplexities count different things
```

## With Hugging Face

GPT-2 small scores the same validation text. Its own `loss` (from `model(x, labels=x)`, which shifts the labels by one
inside) must equal the from-scratch computation on the same window:

```text
== with Hugging Face: GPT-2 small on the same text ==
GPT-2: 124,439,808 parameters, vocabulary 50,257; first 40,000 validation characters = 12,943 GPT-2 tokens (0.324 tokens/char)
first window: Hugging Face loss 4.118312, from scratch 4.118325
matches Hugging Face: OK
on the first 40,000 validation characters:
model                      context  ppl/token  nats/char  bits/byte
character bigram                 1      12.02     2.4864     3.5872
our GPT (1.07M, V=2000)        128      84.84     1.7387     2.5084
GPT-2 small (124M)             128      93.26     1.4675     2.1171
GPT-2 small (124M)            1024      53.92     1.2902     1.8613
(the bigram's 'perplexity' is per character, the GPTs' per token of their own tokenizer)
```

(The two losses differ in the fifth decimal because Hugging Face averages in float32 inside the model, while the lab
sums in float64. That gap is rounding, not a bug; the lab's check allows $10^{-4}$.)

Read the table row by row:

- **The bigram has the "best" perplexity and the worst model.** Its unit is characters, which are easier to predict
  one at a time than BPE tokens.
- **Our GPT has a lower perplexity than GPT-2 at the same context (128 tokens), but GPT-2 is better.** GPT-2's tokens
  are longer (0.324 tokens per character against our 0.392), so each of its predictions carries more text. Per byte,
  GPT-2 wins by about 0.4 bits.
- **Context changes the number.** The same GPT-2 drops from 2.12 to 1.86 bits per byte when each window has 1,024
  tokens instead of 128.

GPT-2 was never trained on Shakespeare specifically, and the comparison still favours it. It has 117 times more
parameters and saw billions of tokens of web text (VERIFY (as of 2026-12) the size of WebText in the GPT-2 report).

**Compute.** The lab applies $6ND$ to its own run and measures how fast this CPU really is:

```text
== compute: 6 N D ==
N = 1,065,728 parameters, D = 500 x 16 x 128 = 1,024,000 tokens
C = 6 N D = 6.548e+12 FLOPs; the attention-score term adds 6.1% at block 128
F1.4 GPU_SCALE run: 6 N D = 5.659e+15 FLOPs; on a T4 at 20% of 65 TFLOP/s: 7.3 minutes
F1.4 GPU_SCALE run: 6 N D = 5.659e+15 FLOPs; on a T4 at 40% of 65 TFLOP/s: 3.6 minutes
```

The timing lines, which vary by machine, showed about 60–80 GFLOP/s achieved during training, against roughly
140–160 GFLOP/s for one large matrix multiply on this CPU: about half of what the CPU can do. A model this small has
many small operations, Python overhead and LayerNorms that run far below peak. The same is true on a GPU, which is why
F1.4 budgets about 30 minutes for a run that $6ND$ says needs under 10 minutes at 20% MFU. Small models rarely reach
the MFU of large ones; the estimate is a lower bound on time.

## In practice

- **When to use it:**
  - **Bits per byte** (or nats per character) to compare language models with different tokenizers.
  - **Perplexity** only within one tokenizer and one evaluation setup (same text, same context, same windowing).
  - **$6ND$** to size any training or fine-tuning run before asking for hardware.
  - **Dedup and decontamination** before any training run whose evaluation you will report, fine-tuning included
    (F3.1, J1.3).
- **Failure modes:**
  - *Comparing perplexities across tokenizers:* the ranking can flip, as above. You notice it when vocabularies or
    tokens per character differ; convert to bits per byte.
  - *Hash collisions:* 32-bit hashes on millions of items flag large numbers of documents at random. You notice it when
    a filter removes far more than expected: print examples. Use 64-bit hashes or larger.
  - *Contamination:* test items in training inflate scores. Check n-gram overlap against every benchmark you report.
    Newer benchmarks are less likely to be in older crawls.
  - *Over-filtering:* heuristics remove lists, tables, code and non-English text. You notice it by printing samples of
    each rule's removals and checking the language mix before and after.
  - *Different context or windowing between two perplexities:* the same model scored 1.86 or 2.12 bits per byte here.
    Report the context and the stride.
  - *Budgets taken from $6ND$ at peak FLOP/s:* real runs reach 20–60% MFU. Small ones are lower still.
- **Defaults that work:**
  - Exact dedup by a hash of normalized text.
  - MinHash with 5-gram shingles, 128 permutations, about 0.8 Jaccard, banded to taste.
  - 13-gram decontamination.
  - `uint16` memmaps when the vocabulary is under 65,536; `uint32` otherwise.
  - Report bits per byte with the context length.
  - For real pipelines, use a maintained library rather than this lab's code (for example `datatrove`; VERIFY (as of
    2026-12) the current tools).

## Exercises

Save your work to `my-work/F/f2_2_pretraining.md` (and `.py`) and ask for a review.

1. **By hand:** (a) A model assigns probabilities 0.9, 0.6, 0.3 and 0.1 to the four actual next tokens of a text.
   Compute the mean negative log-likelihood in nats and in bits, and the perplexity. (b) Model X (vocabulary 2,000,
   0.39 tokens per character) has perplexity 80 per token. Model Y (vocabulary 50,257, 0.32 tokens per character) has
   perplexity 60 per token on the same ASCII text. Which is better, by how many bits per byte? (c) With MinHash
   signatures of $K = 256$ and a true Jaccard of 0.5, what is the standard error of the estimate? With LSH at
   $b = 32$, $r = 8$, what is the probability that a pair with $J = 0.8$ becomes a candidate, and one with $J = 0.5$?
   (d) A 1.3B-parameter model is trained on 26B tokens on 8 GPUs, each with a peak of 312 TFLOP/s (VERIFY: an A100's
   bf16 dense peak), at 40% MFU. How many hours does it take?
2. **Code:** Extend the pipeline with a **language filter** and a **per-rule audit**. (a) Implement a crude English
   detector from scratch: the fraction of a document's words that are in the 1,000 most frequent words of the
   (deduplicated) crawl. Choose a threshold and justify it from the score's distribution (plot a histogram). (b) For
   every rule (the four quality rules and yours), save 5 random removed documents and report each rule's precision:
   how many of the 5 deserved removal, by your judgement. (c) Run the same pipeline on the IMDB *test* split as a
   second crawl, and report how many of its documents near-duplicate (MinHash $J \ge 0.8$) a document in the *train*
   split.
3. **Think:** Your team fine-tunes an open 7B model on 50,000 support tickets and reports perplexity 3.1 on a held-out
   set, down from 9.4 for the base model, and wants to announce "a 3× better model". Write down what you would check
   before agreeing, in order (think about how the held-out set was built, duplicates between tickets, the tokenizer,
   the context and windowing, and whether perplexity measures what the product needs), and what you would report
   instead.

## Takeaways

1. A pretraining pipeline is: normalize and exact-dedup, near-dedup with MinHash + LSH, decontaminate against
   benchmarks, filter for quality, then tokenize, separate with `<|endoftext|>`, pack into fixed blocks and write a
   memmap. Print what every step removes.
2. MinHash's equal-minimum probability is the Jaccard similarity. LSH bands turn $n^2$ comparisons into a bucket
   lookup (28 candidate pairs instead of 310 million here).
3. Perplexity is $e^{\text{mean NLL per token}}$, in the model's own tokens. It cannot compare tokenizers: the bigram's
   12 "beats" a GPT's 89 while being 1 bit per byte worse. Use bits per byte, and state the context.
4. Decontamination found 123 IMDB test reviews inside the training split. Contamination is the default, not the
   exception.
5. Training costs $C \approx 6ND$ FLOPs (2 forward, 4 backward per parameter per token). Time = $6ND$ / (peak × MFU),
   and small models run well below peak.

**What builds on this:** [F2.3](f2_3_scaling_laws.md) (loss against $N$, $D$ and $C = 6ND$);
[F2.4](f2_4_decoding.md) (generating from the trained model); [J1.3](../J/j1_3_lora_qlora.md) and P9 (perplexity and
bits per byte as evaluation metrics); [J1.4](../J/j1_4_prompt_rag_finetune.md) (compute cost in the fine-tune decision);
P6 (perplexity and bits per byte in your report).

**References:** J. Kaplan et al., "Scaling Laws for Neural Language Models", 2020, arXiv:2001.08361 ($C \approx 6N$
per token, Section 2.1; VERIFY link). J. Hoffmann et al., "Training Compute-Optimal Large Language Models", 2022,
arXiv:2203.15556 (Table A4 compares exact FLOPs with $6ND$; VERIFY link). K. Lee et al., "Deduplicating Training Data
Makes Language Models Better", ACL 2022, arXiv:2107.06499 (VERIFY link). A. Broder, "On the resemblance and
containment of documents", 1997 (MinHash). T. Brown et al., "Language Models are Few-Shot Learners", 2020,
arXiv:2005.14165 (13-gram decontamination; VERIFY link). J. Leskovec, A. Rajaraman, J. Ullman, *Mining of Massive
Datasets*, chapter 3 (MinHash and LSH banding).
