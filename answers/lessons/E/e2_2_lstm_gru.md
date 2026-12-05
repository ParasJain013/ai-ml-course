# Answer key: E2.2 LSTM and GRU: what the gates do

Lesson: [`lessons/E/e2_2_lstm_gru.md`](../../../lessons/E/e2_2_lstm_gru.md)

## Exercise 1 (by hand)

**Solution.** Checked in the first cell of [`e2_2_lstm_gru_ex2.py`](e2_2_lstm_gru_ex2.py).

(a) With $x = 2$: $a_i = 1$, $a_f = -1$, $a_g = 1$, $a_o = 1$.

- $i = \sigma(1) = $ **0.7311**, $f = \sigma(-1) = $ **0.2689**, $g = \tanh 1 = $ **0.7616**, $o = \sigma(1) = $ **0.7311**
- $c_t = f c_{t-1} + i g = 0.2689 \cdot (-0.5) + 0.7311 \cdot 0.7616 = -0.1345 + 0.5568 = $ **0.4223**
- $h_t = o \tanh c_t = 0.7311 \cdot 0.3989 = $ **0.2916**

In words: the forget gate kept only 27% of the old memory (−0.5 became −0.13), the input gate wrote 73% of a positive
candidate, and the memory changed sign: this step *overwrote* what was stored. The output gate exposed 73% of it.

(b) $r = \sigma(2) = $ **0.8808**, $z = \sigma(-2) = $ **0.1192**, $n = \tanh(-0.5 + 0.8808) = \tanh(0.3808) = $ **0.3634**,
$h_t = (1 - z)n + z h_{t-1} = 0.8808 \cdot 0.3634 + 0.1192 \cdot 1 = $ **0.4393**. A small $z$ means "mostly take the new
candidate": the state fell from 1 to 0.44.

(c) One block (gate or candidate) has $H \cdot D + H \cdot H + 2H$ parameters (PyTorch keeps two bias vectors). With
$D = 100$, $H = 256$: $25{,}600 + 65{,}536 + 512 = 91{,}648$. LSTM, 4 blocks: **366,592**. GRU, 3 blocks: **274,944**.
`nn.RNN(100, 512)`: $51{,}200 + 262{,}144 + 1{,}024 = $ **314,368**. Equal LSTM: $4(H^2 + 102H) = 314{,}368$, so
$H^2 + 102H - 78{,}592 = 0$, $H = \frac{-102 + \sqrt{102^2 + 4 \cdot 78{,}592}}{2} = 233.9$: **234** (314,496 parameters).

(d) $0.97^n < 0.01 \iff n > \ln 0.01/\ln 0.97 = 4.605/0.0305 = 151.2$: **152 steps**. With 0.35 per step:
$4.605/1.050 = 4.4$: **5 steps**. A forget gate near 1 keeps a value about 30 times longer than the vanilla RNN's
typical factor.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Four gate values, $c_t$, $h_t$ | 3 |
| (a) Description: forgot most, wrote new, sign flipped (overwrite) | 1 |
| (b) $r, z, n, h_t$ with $z$ weighting the *old* state (PyTorch convention) | 3 |
| (c) Both counts with two bias vectors, and the equal-parameter hidden size | 3 |
| (d) Both step counts via logarithms | 2 |

**Likely mistakes:**

- (b) Using the other GRU convention, $h_t = z n + (1 - z)h_{t-1}$, which gives 0.9241: both appear in the literature;
  the lesson and PyTorch use $z$ on the old state.
- (b) Applying $r$ after the matrix in the wrong place; here it multiplies the old-state term, $r \cdot 1$.
- (c) One bias vector per block (gives 365,568 and 274,176), or forgetting the input weights.
- (a) $h_t = o \cdot c_t$ (no tanh).

## Exercise 2 (code)

**Solution:** [`e2_2_lstm_gru_ex2.py`](e2_2_lstm_gru_ex2.py). (a) reuses the lab's `CharLM`, data, batches and
`stream_loss`, with `train_char(kind, hidden, steps)`. (b) changes only the pooling: with a packed sequence,
`h_n[-1]` is each review's state after its last real token.

```text
RNN  hidden 128,  37,377 parameters, 2000 steps: val 1.7550 nats/char, 20 s
LSTM hidden 128, 111,873 parameters, 2000 steps: val 1.6833 nats/char, 32 s
GRU  hidden 128,  87,041 parameters, 2000 steps: val 1.6478 nats/char, 57 s
   LSTM 59, step 2000: val 1.8248
   LSTM 59, step 4000: val 1.7657
   LSTM 59, step 6000: val 1.7356
LSTM hidden  59,  37,560 parameters, 6000 steps: val 1.7356 nats/char, 63 s

mean pooling: val accuracy by epoch 0.7355 0.8005 0.8225
last pooling: val accuracy by epoch 0.6485 0.6950 0.7510
```

(Times were measured with another job running and vary by machine; the losses do not.)

**(a) Reading it.** At the same hidden size the gated cells win clearly: GRU 1.648 and LSTM 1.683 against the RNN's
1.755, but with 2.3 and 3 times the parameters. With equal parameters (the lab), the RNN won at 2,000 steps. Given 3
times the steps, the 59-unit LSTM keeps improving (1.825 → 1.766 → 1.736) and ends below the RNN's 2,000-step value,
but that compares unequal compute; a fair version also trains the RNN for 6,000 steps (left out to keep the run short;
the reviewer should ask for it if the learner claims "the LSTM wins"). What survives: *at equal parameters and a short
budget on 64-character windows, the plain RNN is not worse*. What changes: "LSTM worse than RNN" was a statement about
that budget, not about the cell; with more units or more steps the gated cells pull ahead, and this task (short
dependencies, 64-character windows) is where gating helps least. Report architecture comparisons with the budget
(parameters, steps, time) attached.

**(b) Reading it.** The final state is clearly worse: 0.751 against 0.8225 after 3 epochs (and it learns more slowly
every epoch). With mean pooling, the loss's gradient reaches every position's output directly, so a strong word at
position 10 gets a learning signal through a short path. With `h_n`, the gradient enters only at the last token and
must flow back through up to 200 LSTM steps to reach early words, which is exactly the vanishing problem of E2.1,
softened but not removed by the gates. The final state also has to carry the whole review in 64 numbers, where the
mean pools over every step. (It is correct here only because the sequence was packed; on an unpacked padded batch,
`h_n` is the state after the padding.)

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Three cells at hidden 128 and LSTM 59 for 6,000 steps, same data and evaluation as the lab | 2 |
| (a) Table with validation loss, parameters, time | 2 |
| (a) What survives and what changes, with the unequal parameters/compute named | 4 |
| (b) `h_n` from the *packed* LSTM (the last real token), everything else unchanged | 2 |
| (b) Comparison with 0.8225, explained by where the gradient enters (path length) | 4 |

**Likely mistakes:**

- (a) Concluding "LSTM beats RNN" from the hidden-128 table without mentioning that it has 3 times the parameters.
- (a) Comparing the 6,000-step LSTM with the 2,000-step RNN as if the budgets were equal.
- (b) Taking `out[:, -1]` of the padded output (the state at the last *padded* position, zeros after
  `pad_packed_sequence`), which gives near-chance accuracy for short reviews.
- (b) Explaining the gap as "the mean has more information" without the gradient-path argument.

## Exercise 3 (think)

**Strong answer:** Recommend shipping the TF-IDF model: it is 7.6 points better on validation (0.8965 vs 0.82, far
outside the noise on 2,000 reviews, a standard error of about 0.7 points), faster, cheaper and easier to explain.
"Understands word order" is a hypothesis about where the LSTM should win; test it before acting on it. Experiment 1:
error analysis by slice: collect the validation reviews the baseline gets wrong and label why (negation "not good",
contrast "great cast, but boring", sarcasm, very long reviews); build a small challenge set of minimal pairs where word
order flips the label ("not bad, actually good" vs "good, actually not bad"), and compare both models on it. If the
LSTM does not win on those slices, order is not what it is using. Experiment 2: the relevant sequence model today is a
pretrained transformer (F2.1): fine-tune a small one or use frozen sentence embeddings with logistic regression, on the
same split; if that does not beat 0.8965 by a margin that matters for the product, nothing sequential is worth it. A
learning curve (accuracy against training size for both models) also shows whether more data would change the answer.
Costs besides accuracy: latency and hardware for serving (an LSTM or transformer per request vs a sparse dot product),
model size and retraining time, monitoring and debugging (TF-IDF weights can be read; B3.4), the team's ability to
maintain it, and the cost of errors on the slices that matter to the product.

**Weak answer:** "Ship the LSTM: it is a deep learning model that understands word order, so it will improve with more
data. TF-IDF is old technology."

**Why the weak one fails:** it ignores a 7.6-point gap, never tests the word-order claim, and weighs no costs.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Clear recommendation backed by the gap and its size relative to the noise | 2 |
| Two concrete experiments targeting where order should matter (slices, challenge set, pretrained model, learning curve) | 4 |
| At least three non-accuracy costs (latency, infrastructure, interpretability, maintenance) | 3 |
| Treats "understands word order" as a hypothesis to measure | 1 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: gates and the cell update (E2.2);
BPTT and vanishing gradients (E2.1); TF-IDF baseline (E1.2); standard errors of accuracy (A6.2); interpretability (B3.4);
pretrained transformers (F2.1).
