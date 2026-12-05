# E2.3 Sequence-to-sequence encoder–decoder models and teacher forcing

**Core** · Part E, week E2 (course week 20) · ~2.5 h · Lab: [`labs/E/e2_3_seq2seq.py`](../../labs/E/e2_3_seq2seq.py)

## Why it matters

Many jobs map one sequence to another of a different length: translation, summarization, speech to text, turning a
question into SQL, normalizing messy dates and addresses. The **encoder–decoder** (or **seq2seq**) model is the
pattern for all of them: one network reads the input, another writes the output one token at a time. Three ideas
from this lesson run every large language model you will use: **teacher forcing** (exactly how GPT is trained, F1.4),
**greedy decoding** and **beam search** (how outputs are generated, F2.4), and **exposure bias** (why one early mistake
can derail a whole generated answer). And the weakness you will measure here, squeezing the whole input into one
vector, is what attention (E2.4) and then transformers were invented to remove.

## Prerequisite check

- Can you write the GRU update and say what $\mathbf{h}_t$ summarizes? If not, revisit [E2.2](e2_2_lstm_gru.md).
- Can you explain the sampling loop of a character model (feed the output back as the next input)? If not, revisit
  [E2.1](e2_1_rnn_bptt.md).
- Do you know what `ignore_index` does in `F.cross_entropy`, and why padded positions must not count in the loss? If
  not, revisit [C1.4](../C/c1_4_stable_softmax_cross_entropy.md) and [E1.1](e1_1_text_preprocessing.md).
- Can you multiply probabilities along a path by adding their logarithms? If not, revisit
  [A6.4](../A/a6_4_entropy_cross_entropy_kl.md).

## Intuition

**Two networks and a hand-off.** The **encoder** is an RNN that reads the input "16 Oct 2026" character by character.
Its final hidden state, the **context vector** $\mathbf{c}$, is all it hands over. The **decoder** is a second RNN that
starts from $\mathbf{c}$ and writes "2026-10-16" one character at a time; at each step it gets the character it wrote
last, so it knows where it is in the output. It stops when it writes a special end token, `<eos>`. A start token,
`<sos>`, is its first input.

> **Bridge:** encoder and decoder are like a serializer and a deserializer: the encoder writes the input into a
> buffer, the decoder rebuilds an output from it, field by field. **Where it breaks:** the buffer here has a *fixed*
> size (128 floats) whatever the input length, it is lossy, and both the format and the two programs are learned
> together from examples. Long inputs do not fit, and nothing tells you which part was dropped.

**Teacher forcing.** During training, what does the decoder receive as "the character it wrote last"? Its own guess
would be mostly garbage early in training, and every later step would be learning to recover from garbage. Instead, we
feed it the **true** previous character from the target. Every step is then trained on a correct prefix, all steps of
all examples can be scored in one pass, and training is fast and stable.

> **Bridge:** teacher forcing is like unit-testing each step with known-good fixtures; free-running generation is the
> integration test, where each step consumes the previous step's real output. **Where it breaks:** a unit test suite
> that always passes known-good inputs never exercises error handling, and neither does teacher forcing.

That last point has a name. **Exposure bias:** at inference there is no teacher; the decoder consumes its own outputs.
A model trained only on correct prefixes has never seen a wrong one, so after one mistake it is in unfamiliar
territory, and the error can spread to the rest of the output. A **teacher forcing ratio** below 1 (feed the true token
with probability $r$, the model's own guess otherwise; "scheduled sampling" lowers $r$ during training) exposes the
model to its own mistakes, at the price of slower, noisier training.

**Decoding.** At inference, **greedy decoding** takes the most probable token at each step. It is fast but short-sighted:
the best first token can lead to a poor whole sequence. **Beam search** keeps the $k$ best partial outputs (the "beam")
at every step, extends each by every possible token, and keeps the $k$ best of those by total log-probability. Greedy
is beam search with $k = 1$.

**The bottleneck.** However long the input, the decoder sees one vector of $H$ numbers. Reversing 4 digits fits easily;
reversing 20 means storing 20 digits in an order the decoder can read back, and the first digit it must write is the
one the encoder read last, while the last it must write was read first, about 40 steps ago. Expect accuracy to fall
with input length.

## The math

**Symbols** (one example)

| Symbol | Meaning | Shape |
|---|---|---|
| $S$, $n$ | source length, target length (without `<eos>`) | integers |
| $x_1, \dots, x_S$ | source token ids | integers |
| $y_1, \dots, y_n$; $y_{n+1}$ | target token ids; $y_{n+1}$ = `<eos>` | integers |
| $y_0$ | the start token `<sos>` | integer |
| $\mathbf{e}(\cdot)$ | an embedding lookup (separate tables for encoder and decoder) | `(E,)` |
| $\mathbf{h}_i$ | encoder state after reading $x_i$ | `(H,)` |
| $\mathbf{c}$ | context vector, $\mathbf{c} = \mathbf{h}_S$ (the last *real* position, not padding) | `(H,)` |
| $\mathbf{s}_t$ | decoder state after step $t$; $\mathbf{s}_0 = \mathbf{c}$ | `(H,)` |
| $\mathbf{W}_o$, $\mathbf{b}_o$ | output layer | `(V, H)`, `(V,)` |
| $\mathbf{p}_t$ | decoder's distribution over the next token at step $t$ | `(V,)` |
| $r$ | teacher forcing ratio, in $[0, 1]$ | scalar |

In batched code: sources `(B, S)` padded with `<pad>` = 0 plus lengths `(B,)`; decoder inputs `tgt_in` = `<sos>` $y_1 \dots
y_n$ and targets `tgt_out` = $y_1 \dots y_n$ `<eos>`, both `(B, T)` with $T = n_{\max} + 1$.

**Encoder:** $\mathbf{h}_i = \text{GRU}(\mathbf{e}(x_i), \mathbf{h}_{i-1})$, $\mathbf{h}_0 = \mathbf{0}$; $\mathbf{c} = \mathbf{h}_S$.

**Decoder** (the version of Cho et al., 2014, which also feeds $\mathbf{c}$ at every step):

$$\mathbf{s}_t = \text{GRU}\big([\mathbf{e}(y_{t-1});\,\mathbf{c}],\ \mathbf{s}_{t-1}\big), \qquad
\mathbf{p}_t = \operatorname{softmax}(\mathbf{W}_o\mathbf{s}_t + \mathbf{b}_o), \qquad t = 1, \dots, n + 1,$$

where $[\mathbf{a}; \mathbf{b}]$ is concatenation, shape `(E + H,)`.

**What is being modelled.** By the chain rule of probability, the probability of a whole output is a product of
next-token probabilities:

$$P(y_1, \dots, y_{n+1} \mid \mathbf{x}) = \prod_{t=1}^{n+1} P(y_t \mid y_0, \dots, y_{t-1}, \mathbf{x}) = \prod_{t=1}^{n+1} p_{t, y_t}.$$

The decoder's step $t$ computes exactly the factor $P(y_t \mid y_{<t}, \mathbf{x})$, with $y_{<t}$ summarized in $\mathbf{s}_{t-1}$
and $\mathbf{x}$ in $\mathbf{c}$.

**Training loss with teacher forcing:** the inputs $y_{t-1}$ are the *true* tokens, and the loss is the mean negative
log-probability of the true next token over all real (non-padding) target positions in the batch:

$$\mathcal{L} = -\frac{1}{N}\sum_{\text{examples}}\ \sum_{t=1}^{n+1}\log p_{t, y_t},$$

with $N$ the number of real target tokens (`F.cross_entropy(..., ignore_index=PAD)` computes exactly this). Minimizing
it maximizes the log of the product above: maximum likelihood (A5.5). With ratio $r < 1$, each input $y_{t-1}$ is
replaced, with probability $1 - r$, by the decoder's own previous argmax (with no gradient through that choice).

**Greedy decoding:** $\hat{y}_t = \arg\max_v p_{t, v}$, fed back as the next input, until `<eos>` or a length limit.

**Beam search** with width $k$: keep the $k$ partial outputs with the highest $\sum_t\log p_{t, \hat{y}_t}$; at each step
extend each by every token, and keep the best $k$ of the $kV$ candidates; a candidate that ends in `<eos>` is finished.
Return the finished output with the highest total log-probability. Because each extra token adds a negative number,
plain sums favour short outputs; production decoders divide by a length penalty (F2.4). On our tasks the output length
is fixed by the input, so this does not matter.

**Exact match**: the fraction of test inputs whose whole decoded output equals the target. It is strict (one wrong
character fails the example), which is right for dates; the per-character accuracy tells you how close the misses were.

## Worked example by hand

**Loss of one target under teacher forcing.** Target "x y" (then `<eos>`). With the true prefixes fed in, the model gives
the true next token probabilities 0.5, 0.25 and 0.8 at steps 1, 2 and 3. The losses are $-\ln 0.5 = 0.6931$,
$-\ln 0.25 = 1.3863$, $-\ln 0.8 = 0.2231$; their mean is **0.7675**. The probability of the whole target is $0.5 \cdot 0.25 \cdot 0.8
= 0.1 = e^{-2.3026}$, and $2.3026$ is the sum of the three losses: maximizing the product and minimizing the summed loss are
the same thing.

**Greedy against beam search.** A toy decoder whose next-token probabilities are a table:

| After | Next token probabilities |
|---|---|
| (start) | A 0.6, B 0.4 |
| A | x 0.4, y 0.35, `<eos>` 0.25 |
| B | x 0.9, y 0.05, `<eos>` 0.05 |
| A x, B x, … | `<eos>` 1.0 |

- **Greedy:** A (0.6 is the larger), then x (0.4), then `<eos>`: probability $0.6 \cdot 0.4 \cdot 1 = $ **0.24**.
- **Beam, $k = 2$:** step 1 keeps both A (0.6) and B (0.4). Step 2 scores every extension: A x 0.24, A y 0.21, A `<eos>`
  0.15, B x $0.4 \cdot 0.9 = 0.36$, B y 0.02, B `<eos>` 0.02; it keeps B x (0.36) and A x (0.24). Step 3 adds `<eos>` to both.
  Result: **B x** with **0.36**, better than greedy's answer.

Greedy lost because B looked worse after one step but was followed by a near-certain token. Beam search is still not
guaranteed to find the most probable output (that would mean scoring all $V^n$ outputs); it just looks further.

```text
== worked example by hand ==
-log p of the true tokens: [0.6931, 1.3863, 0.2231]; mean loss 0.7675; P(whole target) = 0.1000 = exp(-2.3026)
greedy: A x <eos>, probability 0.2400 (log -1.4271)
beam step 1: A (0.6000), B (0.4000)
beam step 2: B x (0.3600), A x (0.2400)
beam step 3: B x <eos> (0.3600), A x <eos> (0.2400)
```

## Key plot

![Left: reversal of digit strings with a GRU encoder-decoder. Characters correct falls from 1.0 at length 4 to about 0.5 at length 15 and 0.28 at length 24; exact match falls faster, from 1.0 at length 4 to 0.51 at length 9, 0.11 at length 12 and zero from about 15 on. Right: test exact match on dates after epochs 1, 2 and 3 for teacher forcing ratios 1.0, 0.5 and 0.0: ratio 1.0 reaches 0.62 after epoch 2 and 1.00 after epoch 3, ratio 0.5 reaches 0.49 and 0.99, ratio 0.0 only 0.19 and 0.92](img/e2_3_length_tf.png)

Left: the bottleneck. Up to about 6 digits the 128-number context vector holds the whole string; beyond that the model
recovers fewer and fewer characters, and whole strings fail from about 12 digits on. Right: with less teacher forcing,
the dates take longer to learn.

## From scratch in PyTorch

This topic has no NumPy part: the cells come from E2.2 (`nn.GRU`, `nn.GRUCell`), and what is new is the wiring, the
special tokens and the decoding loops, all written by hand here.

**Data.** Two synthetic tasks, so we know exactly what must be learned. *Dates*: random dates from 1950–2049 written in
10 human formats, to be rewritten as ISO `YYYY-MM-DD`. *Reversal*: random digit strings of length 4–24, to be reversed.
10,000 training pairs each, and 2,000 freshly generated test pairs.

```text
== data: digit reversal and date normalization ==
dates: 10,000 train, 2,000 test; test inputs also in train: 46
  'wednesday, january 24, 2035'      -> '2035-01-24'
  'SEP 12, 2013'                     -> '2013-09-12'
  'Feb 11 2001'                      -> '2001-02-11'
  'thursday, december 23, 1976'      -> '1976-12-23'
reversal: lengths 4-24, e.g. ('9044', '4409'), ('55399935030886', '68803053999355')
one character vocabulary for inputs and outputs: 59 symbols
batch of 2: src (2, 27), src_len [27, 12], tgt_in (2, 11)
  tgt_in[0]  = ['<sos>', '2', '0', '3', '5', '-', '0', '1', '-', '2', '4']
  tgt_out[0] = ['2', '0', '3', '5', '-', '0', '1', '-', '2', '4', '<eos>']
```

46 of the 2,000 test date strings also occur in the training set (there are only about 365,000 distinct strings), so
up to 2.3% of the dates score is memory, not generalization; for reversal, repeats are negligible. `tgt_in` is `tgt_out`
shifted right by one with `<sos>` in front: at step $t$ the decoder sees $y_{t-1}$ and must predict $y_t$.

**The encoder** packs the padded batch (E2.2) so that its final state is each input's last *real* state:

```python
packed = pack_padded_sequence(self.emb(src), src_len, batch_first=True, enforce_sorted=False)
out, h_n = self.gru(packed)                              # h_n (1, B, H): the context c
```

**One decoder step** takes the previous token, the state and the context:

```python
def step(self, y_prev, s, ctx):                          # (B,), (B, H), (B, H)
    s = self.cell(torch.cat([self.emb(y_prev), ctx], dim=-1), s)      # GRUCell on (B, E + H)
    return self.out(s), s                                # logits (B, V), new state (B, H)
```

**Training** runs the decoder over the target; with ratio `tf_ratio`, each example at each step gets the true token with
that probability, otherwise the model's own argmax (detached: no gradient flows through a discrete choice):

```python
for t in range(T):
    lg, s = self.dec.step(y_prev, s, ctx); logits.append(lg)
    if t + 1 < T:                                        # the last step has no next input
        use_true = torch.rand(B, generator=gen) < tf_ratio
        y_prev = torch.where(use_true, tgt_in[:, t + 1], lg.argmax(-1).detach())
loss = F.cross_entropy(logits.reshape(-1, V), tgt_out.reshape(-1), ignore_index=PAD)
```

```text
== the encoder-decoder ==
src (64, 28) -> encoder outputs (64, 28, 128), context (64, 128)
tgt_in (64, 11) -> logits (64, 11, 59)
parameters: encoder 64,096, decoder 120,859
loss before training 4.1057 (uniform guess ln 59 = 4.0775)
```

The untrained loss is close to $\ln V$: the model starts by spreading probability evenly, as it should (C4.3's first
check).

**Greedy decoding** is the same loop with the model's argmax fed back and no targets; it stops reading each row at
`<eos>`. Dates train for 3 epochs, reversal (harder) for 6, teacher forcing 1.0:

```text
== training: dates (3 epochs) and reversal (6 epochs), teacher forcing ratio 1.0 ==
dates, epoch 1: train loss 0.9977, test exact match 0.0385
dates, epoch 2: train loss 0.2586, test exact match 0.6250
dates, epoch 3: train loss 0.0436, test exact match 0.9975
  '24th of november 1971'            -> '1971-11-24'   ok
  '20 Oct 2006'                      -> '2006-10-20'   ok
  'Sat 21 Mar 1998'                  -> '1998-03-21'   ok
  'Apr 1 2046'                       -> '2046-04-01'   ok
  'NOV 23, 1992'                     -> '1992-11-23'   ok
reversal, epoch 1: train loss 2.0526, test exact match 0.0485
reversal, epoch 2: train loss 1.3100, test exact match 0.1345
reversal, epoch 3: train loss 1.0151, test exact match 0.1590
reversal, epoch 4: train loss 0.8771, test exact match 0.2385
reversal, epoch 5: train loss 0.7846, test exact match 0.2670
reversal, epoch 6: train loss 0.7090, test exact match 0.2930
```

Dates: 99.75% exact match after 3 epochs (5 errors in 2,000). The model learned ten formats, month names, ordinals
and zero-padding from 10,000 examples. Reversal is far harder for this architecture: 29% after 6 epochs, still rising
slowly.

**Accuracy against input length**, on 200 new strings per length:

```text
== accuracy against input length (reversal) ==
length:          4     5     6     7     8     9    10    11    12    13    14    15    16    17    18    19    20    21    22    23    24
exact match:  1.00  0.96  0.90  0.79  0.64  0.51  0.35  0.15  0.11  0.05  0.02  0.01  0.00  0.00  0.01  0.00  0.00  0.00  0.00  0.00  0.00
char acc:     1.00  0.99  0.97  0.94  0.90  0.86  0.82  0.74  0.69  0.62  0.58  0.53  0.48  0.45  0.42  0.38  0.37  0.35  0.33  0.31  0.28
```

The training set has as many 24-digit strings as 4-digit ones, so this is not a lack of long examples; it is capacity
in one vector plus the distance the information has to travel. Even at 24 digits, 28% of characters are right, well
above the 10% of guessing: the model gets the first few output digits (the last ones read, still fresh in the state)
and loses the middle.

**Teacher forcing ratio**, on dates:

```text
== teacher forcing ratio: 1.0 vs 0.5 vs 0.0 (dates) ==
dates, tf 0.5, epoch 1: train loss 1.1687, test exact match 0.0210
dates, tf 0.5, epoch 2: train loss 0.3482, test exact match 0.4930
dates, tf 0.5, epoch 3: train loss 0.0813, test exact match 0.9870
dates, tf 0.0, epoch 1: train loss 1.3592, test exact match 0.0055
dates, tf 0.0, epoch 2: train loss 0.4674, test exact match 0.1940
dates, tf 0.0, epoch 3: train loss 0.1556, test exact match 0.9160
```

Full teacher forcing learns fastest (0.9975 after 3 epochs); ratio 0.0, which always feeds the model its own guesses,
learns slowest (0.916). Early in training its own guesses are wrong, so most steps learn from a corrupted prefix. (The
train losses are not comparable across ratios: each ratio sees different decoder inputs.)

**Exposure bias.** Take 1,000 test dates, let the decoder run, but force a wrong third character (the year's tens digit
shifted by 5), and check whether *everything after it* is still right. The correct answer after a wrong "decade" is
still fully determined by the input, so a robust decoder should recover:

```text
== exposure bias: one forced mistake at output step 3 ==
tf 1.0: characters after the forced one all correct: 0.999 without the mistake, 0.562 with it
tf 0.5: characters after the forced one all correct: 0.988 without the mistake, 0.829 with it
tf 0.0: characters after the forced one all correct: 0.921 without the mistake, 0.743 with it
example (tf 1.0): '20 Oct 2006': expected 2006-10-20, forced '5' at step 3 -> 2056-01-20
```

The fully teacher-forced model, the best on clean inputs, recovers from one forced error only 56% of the time: in the
example, a wrong decade also turned October into January. The model trained with ratio 0.5 has seen its own mistakes
and recovers 83% of the time. That is exposure bias, measured. (Ratio 0.0 recovers less well than 0.5 here only because
it is less trained after 3 epochs.)

**Beam search, width 3:**

```text
== beam search, width 3, against greedy ==
dates: greedy exact match 1.000, beam (width 3) 1.000  (500 test pairs)
reversal: greedy exact match 0.334, beam (width 3) 0.336  (500 test pairs)
```

Beam search changed nothing here, and that is a real result, not a bug: on dates the model is almost always confident
and right, and on long reversals it is wrong because the context vector has lost the digits, not because greedy made a
locally bad choice that a wider search could undo. Beam search helps when there are several plausible continuations
with different futures (translation, summarization); it cannot recover information the model does not have. (The
reversal number on 500 pairs, 0.334, differs from the 0.293 on 2,000 pairs above because it is a different, smaller
sample.)

## In practice

- **When to use it:** an RNN encoder–decoder is rarely the right production choice now: a pretrained transformer
  encoder–decoder (T5, F2.1) or a decoder-only LLM with a prompt (I1) is usually better. The pattern, though, is
  everywhere: Whisper (speech to text), T5, and any "read input, generate output" system. For narrow, structured tasks
  with lots of synthetic data (date or address normalization, log parsing), a small seq2seq model is cheap, fast and
  private, and a rule-based parser is often better still. Measure both.
- **Failure modes:**
  - *Context from the wrong position:* taking the encoder's output at the last *padded* position instead of the last
    real one; short inputs in a long batch get a context full of padding. Pack, or gather by length.
  - *Loss on padding:* forgetting `ignore_index`, so the model is rewarded for predicting `<pad>` after `<eos>`.
  - *Exposure bias:* great teacher-forced validation loss, poor generated outputs. Always evaluate by *decoding*
    (exact match, task metric), never only by teacher-forced loss.
  - *No length limit:* a decoder that never emits `<eos>` loops forever; cap the length.
  - *Train/test overlap in synthetic data:* count duplicates (46 here) and report it.
  - *Expecting beam search to fix a weak model:* it fixes search errors, not modelling errors.
- **Defaults that work:** teacher forcing 1.0 to start (lower it, or use scheduled sampling, only if generation is
  brittle); greedy decoding for structured outputs, beam width 3–5 with a length penalty for free text; clip gradients
  at 1; exact match plus a per-token metric; a held-out set generated with a different seed.

## Exercises

Save your work to `my-work/E/e2_3_seq2seq.md` (and `.py`) and ask for a review.

1. **By hand:** (a) A decoder trained on "cat" gives, under teacher forcing, probabilities 0.7 for "c", 0.5 for "a"
   given "c", 0.9 for "t" given "ca" and 0.6 for `<eos>` given "cat". Give the mean loss and the probability of the whole
   output. (b) For the toy table in the lesson, change P(x | B) to 0.5 and P(y | B) to 0.45. What do greedy and beam
   search ($k = 2$) return now, with which probabilities? (c) For a batch with targets "2026" and "7", write out `tgt_in`
   and `tgt_out` (as token lists, padded) and say which positions `ignore_index` skips. (d) Why is the teacher-forced
   training loss of the ratio-0.0 model in the lab not comparable with that of the ratio-1.0 model?
2. **Code:** (a) Implement **scheduled sampling**: a teacher forcing ratio that falls linearly from 1.0 to 0.5 over the
   training run. Train it on dates for 3 epochs and report exact match and the lab's exposure-bias test (forced error at
   step 3) next to the lab's ratios 1.0 and 0.5. (b) Sutskever et al. (2014) found that feeding the source sentence
   *reversed* helped. Train the lab's reversal model with each input reversed before encoding (the target unchanged) and
   plot exact match against length next to the lab's curve. Explain what changed and why this trick does not fix the
   bottleneck in general.
3. **Think:** Your team wants a seq2seq model to turn free-text addresses typed by customers into a structured format
   (street, number, postcode, city). Training data: 200,000 addresses that a rules engine already parsed, plus 2,000
   hand-checked ones. How would you split and evaluate it (what metric, on which data), and what will go wrong with
   exposure bias and with the rules-engine labels? When would you keep the rules engine, use a pretrained model or an
   LLM with structured output (I1.3) instead?

## Takeaways

1. An encoder RNN reads the input into a context vector; a decoder RNN, started from it, generates the output token by
   token from `<sos>` until `<eos>`, modelling $P(\mathbf{y} \mid \mathbf{x}) = \prod_t P(y_t \mid y_{<t}, \mathbf{x})$.
2. Teacher forcing trains every step on the true prefix: fast and stable (dates: 99.75% in 3 epochs, against 91.6%
   without it). It is how GPT is trained.
3. Exposure bias: a model never shown its own mistakes recovers from a forced error only 56% of the time; with
   teacher forcing ratio 0.5, 83%. Evaluate by decoding, not by teacher-forced loss.
4. Greedy picks the best token per step; beam search keeps $k$ candidates and can find better sequences, but here it
   changed nothing: it fixes search errors, not missing information.
5. One fixed-size context vector is a bottleneck: reversal exact match falls from 1.00 at 4 digits to 0.11 at 12 and 0
   by 16. Attention (E2.4) removes it.

**What builds on this:** [E2.4](e2_4_bahdanau_attention.md) (attention over all encoder states);
[F1.1](../F/f1_1_self_attention.md) and [F1.4](../F/f1_4_small_gpt.md) (teacher forcing with a causal mask is GPT
training); [F2.1](../F/f2_1_bert_gpt_t5.md) (encoder–decoder transformers such as T5); [F2.4](../F/f2_4_decoding.md)
(beam search with length normalization and sampling-based decoding).

**References:** I. Sutskever, O. Vinyals, Q. V. Le, "Sequence to Sequence Learning with Neural Networks", NeurIPS
2014, arXiv:1409.3215 (VERIFY). K. Cho et al., "Learning Phrase Representations using RNN Encoder–Decoder for
Statistical Machine Translation", EMNLP 2014, arXiv:1406.1078 (VERIFY). S. Bengio, O. Vinyals, N. Jaitly, N. Shazeer,
"Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks", NeurIPS 2015, arXiv:1506.03099 (VERIFY).
PyTorch tutorial, "NLP From Scratch: Translation with a Sequence to Sequence Network and Attention" (VERIFY link:
https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html).
