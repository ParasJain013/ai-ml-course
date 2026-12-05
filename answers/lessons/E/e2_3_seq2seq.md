# Answer key: E2.3 Sequence-to-sequence encoder–decoder models and teacher forcing

Lesson: [`lessons/E/e2_3_seq2seq.md`](../../../lessons/E/e2_3_seq2seq.md)

## Exercise 1 (by hand)

**Solution.** (a) and (b) are checked in the first cell of [`e2_3_seq2seq_ex2.py`](e2_3_seq2seq_ex2.py).

(a) Four targets: "c", "a", "t", `<eos>`. Mean loss
$-\frac{1}{4}(\ln 0.7 + \ln 0.5 + \ln 0.9 + \ln 0.6) = \frac{1}{4}(0.3567 + 0.6931 + 0.1054 + 0.5108) = $ **0.4165**.
Probability of the whole output $0.7 \cdot 0.5 \cdot 0.9 \cdot 0.6 = $ **0.189** $= e^{-4 \times 0.4165}$. The `<eos>` step counts:
the model must also learn when to stop.

(b) Whole-output probabilities (after the second token `<eos>` has probability 1): A x 0.24, A y 0.21, B x 0.20,
B y 0.18, A `<eos>` 0.15, B `<eos>` 0.02.

- Greedy: A (0.6), then x (0.4): **"A x", 0.24**.
- Beam, $k = 2$: step 1 keeps A (0.6) and B (0.4); step 2 candidates A x 0.24, A y 0.21, B x 0.20, …; keeps A x and A y;
  step 3 both end. **"A x", 0.24**, the same as greedy.

With P(x | B) = 0.9 (the lesson's table) B x was worth 0.36 and beam search won; now B's best continuation is worth
$0.4 \times 0.5 = 0.20 < 0.24$. Beam search beats greedy only when a token that loses locally leads to continuations
good enough to make up the difference (here P(x | B) > 0.6).

(c) Targets "2026" and "7", padded to the longer one plus one:

| | position 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `tgt_in[0]` | `<sos>` | 2 | 0 | 2 | 6 |
| `tgt_out[0]` | 2 | 0 | 2 | 6 | `<eos>` |
| `tgt_in[1]` | `<sos>` | 7 | `<pad>` | `<pad>` | `<pad>` |
| `tgt_out[1]` | 7 | `<eos>` | `<pad>` | `<pad>` | `<pad>` |

`ignore_index=PAD` skips the positions where the **target** (`tgt_out`) is `<pad>`: positions 3, 4 and 5 of the second
row. The loss is the mean over the remaining 7 positions. The decoder still runs on the `<pad>` inputs in `tgt_in[1]`
(it is cheaper than slicing), but its predictions there contribute nothing.

(d) The training loss is computed under the ratio being trained. With ratio 1.0 each step predicts the next token
from the *true* prefix. With ratio 0.0 each step predicts it from the model's *own* prefix, which early in training
is often wrong: the target at step $t$ then follows a prefix that does not match it (after "205", the target is still
the true "2006"'s next character), so the loss measures a harder, different task. The two numbers are averages over
different conditioning, not two models measured on the same thing. Compare models by decoding the same test set
(exact match), or by teacher-forced validation loss computed the same way for both.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Mean over 4 targets including `<eos>`, and the product | 2 |
| (b) Both decoders traced step by step; same answer; why beam no longer helps | 3 |
| (c) Correct shifted sequences and padding; `ignore_index` applies to targets, 3 positions | 3 |
| (d) The two losses condition on different prefixes; compare by decoding | 2 |

**Likely mistakes:**

- (a) Forgetting `<eos>` (mean over 3), or reporting the sum instead of the mean.
- (b) Assuming beam search always finds something better than greedy, without tracing it.
- (c) Writing `tgt_in` and `tgt_out` unshifted, or putting `<sos>` in `tgt_out`; padding `tgt_in` and `tgt_out` to
  different lengths.
- (d) "Ratio 0.0 has higher loss so it is worse": true here for other reasons, but not shown by this comparison.

## Exercise 2 (code)

**Solution:** [`e2_3_seq2seq_ex2.py`](e2_3_seq2seq_ex2.py). The lab's `train` accepts a function of training progress
$p \in [0, 1)$ as the ratio: `lambda p: 1.0 - 0.5 * p`, evaluated once per batch. The reversed-source run passes
`(s[::-1], t)` pairs to the unchanged `train`, and reverses the test inputs the same way.

```text
ratio                  exact match by epoch      rest correct: clean / after forced error
tf 1.0                 0.0385 0.6250 0.9975   0.999 / 0.562
tf 0.5                 0.0210 0.4930 0.9870   0.988 / 0.829
scheduled 1.0 -> 0.5   0.0360 0.5955 0.9990   0.999 / 0.587

length:              4     5     6     7     8     9    10    11    12    13    14    15    16    17    18    19    20    21    22    23    24
lab (as is):      1.00  0.96  0.90  0.79  0.64  0.51  0.35  0.15  0.11  0.05  0.02  0.01  0.00  0.00  0.01  0.00  0.00  0.00  0.00  0.00  0.00
source reversed:  1.00  0.96  0.84  0.58  0.37  0.20  0.12  0.04  0.01  0.00  0.00  0.00  0.01  0.00  0.00  0.00  0.00  0.00  0.00  0.00  0.00
```

Reversal test exact match after 6 epochs: 0.293 as in the lab, 0.225 with the source reversed.

**(a) Reading it.** Scheduled sampling learned as fast as teacher forcing (0.999, the best of the three) because it
*is* teacher forcing for most of the run: the ratio is above 0.75 for the first half. For the same reason it barely
improved recovery from a forced mistake (0.587 against 0.562 for ratio 1.0, against 0.829 for a constant 0.5): the
model spent little training time conditioned on its own errors. The result is a trade-off curve, not a free lunch:
the more training time on the model's own outputs, the more robust and the slower to learn. A schedule that reaches 0.5
earlier (or goes lower) moves along that curve. One seed and one task, so treat the small differences (0.999 vs
0.9975) as noise.

**(b) Reading it.** Reversing the source *hurt* here (0.225 vs 0.293; at length 8, 0.37 vs 0.64). That is the point
of the exercise. Sutskever et al. reversed the source for translation, where the first output words correspond to the
first input words; reversing the input puts them next to each other in time (the last thing the encoder read is the
first thing the decoder needs), which creates many short dependencies that get learning started. Digit reversal is
already in that favourable order: the first output digit is the last input digit. Reversing the source turns the task
into copying, where the first output digit is the first input digit, read $L$ steps ago, so every output has a
dependency of about $L$ steps and none is short. In both versions the *average* distance between an input and its
output is about the same, and the information must still pass through one 128-number vector; the trick changes which
dependencies are short, not how much fits through the bottleneck. Attention (E2.4) is the general fix.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Ratio schedule changes during training (per batch or per epoch), from 1.0 to 0.5 | 2 |
| (a) Exact match and the forced-error test reported for all three, same test set | 2 |
| (a) Explains why scheduled sampling sits between the two (time spent on own predictions) | 3 |
| (b) Source reversed for training *and* test; target unchanged | 2 |
| (b) Length curves side by side, and the honest reading (worse here) | 2 |
| (b) Explains via which dependencies are short, and that the bottleneck remains | 3 |

**Likely mistakes:**

- (a) Changing the ratio once per epoch from a list but forgetting to pass it to the model (training all at 1.0).
- (a) Reporting only exact match: scheduled sampling looks best and the exposure-bias question goes unanswered.
- (b) Reversing the target too (the task becomes reversal of a reversed string, i.e. the original problem), or
  reversing training inputs but not test inputs (near-zero test accuracy that means nothing).
- (b) Expecting the trick to help because "the paper said so", and explaining away the result instead of reasoning
  about the alignment.

## Exercise 3 (think)

**Strong answer:** Split by *customer* or source and by time where possible, not by random row: the same address (or
the same customer's typing habits) must not appear on both sides; deduplicate after normalizing whitespace and case. Use
the 200,000 rules-parsed addresses for training only, and the 2,000 hand-checked ones as the test set (and part as a
validation set): they are the only labels you trust. Metric: field-level exact match (street, number, postcode, city
each correct) and whole-record exact match, plus the rate of *invalid* outputs (a postcode that does not exist, a
number in the street field); report by segment (country, input length, typed with typos or not). Decode the test set;
never judge by teacher-forced loss. Exposure bias: a long free-text input yields a long output, and one wrong token
early (a wrong street name character) can derail the rest; mitigate with constrained decoding (the output format is
known: fields in order, postcodes from a list), beam search, and validation against a postcode/city database. Rules-
engine labels: the model learns the rules engine's mistakes, so on the hand-checked set it can at best match it plus
noise; measure the rules engine itself on the 2,000 first, and look at where they disagree. Its errors are also
systematic (the same unusual formats always wrong), so the model will be confidently wrong on exactly the cases that
motivated replacing the rules. When to choose what: keep the rules engine where it is already accurate and auditable
(well-formed addresses), and route only its failures to a model; a pretrained model (a small fine-tuned transformer
for token tagging is simpler than seq2seq, since every output is a span of the input) when you have the data; an LLM
with structured output (I1.3) as a quick baseline or for rare formats, judged on the same 2,000 with cost and latency
per address and a check that it does not invent postcodes.

**Weak answer:** "Train the seq2seq model on all 202,000 addresses with a random 80/20 split and measure accuracy. Use
beam search to avoid errors. An LLM would be more accurate."

**Why the weak one fails:** it tests on rules-engine labels (measuring agreement with the rules, not correctness),
leaks duplicates across a random split, uses an undefined "accuracy", treats beam search as a cure for exposure bias,
and asserts an LLM is better without measuring cost or errors.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Split by customer/source/time, deduplication; hand-checked set held out for testing | 3 |
| Field-level and record-level exact match from decoding; invalid-output rate; by segment | 2 |
| Exposure bias on long outputs, with concrete mitigations (constrained decoding, validation) | 2 |
| Noisy rules-engine labels: model inherits them; measure the rules engine on the clean set | 3 |
| A justified choice between rules, tagging/pretrained model, and LLM with structured output | 2 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: seq2seq, teacher forcing and decoding
(E2.3); attention as the fix for the bottleneck (E2.4); cross-entropy (C1.4); grouped splits and leakage (B4.3,
B1.4); LLM structured output (I1.3).
