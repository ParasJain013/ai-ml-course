# E2.2 LSTM and GRU: what the gates do

**Core** · Part E, week E2 (course week 20) · ~2.5 h · Lab: [`labs/E/e2_2_lstm_gru.py`](../../labs/E/e2_2_lstm_gru.py)

## Why it matters

E2.1 showed that a plain RNN cannot learn from anything more than a few dozen steps back: its gradient is multiplied
by $\operatorname{diag}(1 - \mathbf{h}^2)\mathbf{W}_{hh}$ at every step and shrinks exponentially. The **LSTM** and the **GRU**
fix this with **gates**: small learned switches, between 0 and 1, that decide at every step how much of the memory to
keep and how much new information to write. For about five years (2014–2018) they were the default model for
translation, speech recognition and text classification, and they are still the sensible choice for streaming data
and small sequence problems. "Explain the LSTM gates and why the LSTM helps with vanishing gradients" is one of the
most common deep-learning interview questions. This lesson also teaches the practical side of batching real text:
padding, masks and packed sequences.

## Prerequisite check

- Can you explain, with the Jacobian product, why a vanilla RNN's gradient vanishes over long sequences? If not,
  revisit [E2.1](e2_1_rnn_bptt.md).
- Do you know the sigmoid's range and what $\sigma(2)$ is roughly? And what an elementwise product $\odot$ does? If not,
  revisit [A4.1](../A/a4_1_derivatives.md) and [A1.2](../A/a1_2_numpy_arrays.md).
- Can you write a module with two `nn.Linear` layers and copy weights between models with `torch.no_grad()`? If not,
  revisit [C2.1](../C/c2_1_tensors_autograd_modules.md).
- Can you turn reviews of different lengths into a padded tensor and a mask built from the lengths? If not, revisit
  [E1.1](e1_1_text_preprocessing.md).
- Do you remember the IMDB baseline score from E1.2 (0.8965)? If not, revisit [E1.2](e1_2_bow_tfidf.md).

## Intuition

**A memory with control lines.** The LSTM adds a second state next to $\mathbf{h}_t$: the **cell state** $\mathbf{c}_t$, a
vector of $H$ numbers that is the network's long-term memory. At each step three gates, each a vector of $H$ numbers
between 0 and 1 computed from the current input and the previous output, control it:

- the **forget gate** $\mathbf{f}_t$: how much of each memory unit to keep (1 = keep all, 0 = erase);
- the **input gate** $\mathbf{i}_t$: how much of a new candidate value $\mathbf{g}_t$ to write in;
- the **output gate** $\mathbf{o}_t$: how much of the memory to expose as the output $\mathbf{h}_t$.

The update is $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \mathbf{g}_t$: keep some of the old, **add** some
of the new.

> **Bridge:** each memory unit is like a register with three control lines: *clear* (forget), *write-enable*
> (input) and *read-enable* (output). **Where it breaks:** the control lines are not on/off; they are soft (0.88, not 1),
> different for each of the $H$ units, recomputed at every step from the data, and learned. Nothing is ever kept
> exactly: a unit with forget gate 0.95 keeps $0.95^{50} = 8\%$ of its value after 50 steps.

**Why the additive update helps gradients.** In a vanilla RNN, the only way from $\mathbf{h}_{t-1}$ to $\mathbf{h}_t$ goes
through $\mathbf{W}_{hh}$ and a tanh. In an LSTM, the path from $\mathbf{c}_{t-1}$ to $\mathbf{c}_t$ is just "multiply by
$\mathbf{f}_t$ and add something". No weight matrix, no squashing. If the network learns to set $\mathbf{f}_t \approx 1$ for a
unit, both the value and its gradient pass through that unit almost unchanged, step after step. The network can
*choose* to remember, and gradient descent can see the benefit of remembering, because the gradient survives.

**The GRU** (gated recurrent unit) is a slimmer version: no separate cell state, two gates instead of three. An
**update gate** $\mathbf{z}_t$ interpolates between the old state and a new candidate (in PyTorch's convention, $\mathbf{z}_t
= 1$ keeps the old state), and a **reset gate** $\mathbf{r}_t$ decides how much of the old state to use when computing the
candidate. Fewer parameters, usually similar accuracy.

**A practical warning from the lab.** Gates only help if they start in a useful place. PyTorch initializes every bias
near 0, so every forget gate starts near $\sigma(0) = 0.5$, and $0.5^{50} \approx 10^{-15}$: at initialization an LSTM
forgets as fast as an RNN. On a task that needs 50 steps of memory, it then never discovers that remembering pays.
Initializing the forget-gate bias to a positive value (1 is the common recommendation; this lab's task needs 2) fixes
it.

**Batching real text.** IMDB reviews have different lengths. A batch is a padded `(B, L)` tensor; the recurrent layer
must not treat the padding as text. `pack_padded_sequence` tells PyTorch each row's true length, so the LSTM stops at
each review's last real token; anything you pool afterwards must use a mask built from the same lengths.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{x}_t$ | input at step $t$ | `(d_in,)` |
| $\mathbf{h}_t$ | hidden state (the output) | `(H,)` |
| $\mathbf{c}_t$ | LSTM cell state | `(H,)` |
| $\mathbf{i}_t, \mathbf{f}_t, \mathbf{o}_t$ | LSTM input, forget, output gates, entries in $(0, 1)$ | `(H,)` each |
| $\mathbf{g}_t$ | LSTM candidate values, entries in $(-1, 1)$ | `(H,)` |
| $\mathbf{r}_t, \mathbf{z}_t$ | GRU reset and update gates | `(H,)` each |
| $\mathbf{n}_t$ | GRU candidate state | `(H,)` |
| $\mathbf{W}_{x\star}$, $\mathbf{W}_{h\star}$, $\mathbf{b}_{x\star}$, $\mathbf{b}_{h\star}$ | weights and biases of gate $\star$ | `(H, d_in)`, `(H, H)`, `(H,)`, `(H,)` |
| $\sigma$, $\odot$ | sigmoid, elementwise product | |

As in E2.1, weights are written `(out, in)`, the layout PyTorch stores, and PyTorch keeps two bias vectors per gate
(input side and hidden side) that simply add.

**LSTM**, for $t = 1, \dots, T$, with $\mathbf{h}_0 = \mathbf{c}_0 = \mathbf{0}$:

$$\mathbf{i}_t = \sigma(\mathbf{W}_{xi}\mathbf{x}_t + \mathbf{W}_{hi}\mathbf{h}_{t-1} + \mathbf{b}_i), \quad
\mathbf{f}_t = \sigma(\mathbf{W}_{xf}\mathbf{x}_t + \mathbf{W}_{hf}\mathbf{h}_{t-1} + \mathbf{b}_f),$$
$$\mathbf{g}_t = \tanh(\mathbf{W}_{xg}\mathbf{x}_t + \mathbf{W}_{hg}\mathbf{h}_{t-1} + \mathbf{b}_g), \quad
\mathbf{o}_t = \sigma(\mathbf{W}_{xo}\mathbf{x}_t + \mathbf{W}_{ho}\mathbf{h}_{t-1} + \mathbf{b}_o),$$
$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \mathbf{g}_t, \qquad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t).$$

Every line is `(H, d_in) @ (d_in,) + (H, H) @ (H,) + (H,)` = `(H,)`. In practice the four input matrices are stacked into
one `(4H, d_in)` matrix and the four hidden ones into one `(4H, H)` matrix, so one matrix multiply computes all four
pre-activations, which are then split into four `(H,)` pieces. PyTorch stacks them in the order **i, f, g, o**
(`weight_ih_l0` has shape `(4H, d_in)`; VERIFY (as of 2026-12) in the `nn.LSTM` docs).

**GRU** (PyTorch's version; stacked order **r, z, n**):

$$\mathbf{r}_t = \sigma(\mathbf{W}_{xr}\mathbf{x}_t + \mathbf{b}_{xr} + \mathbf{W}_{hr}\mathbf{h}_{t-1} + \mathbf{b}_{hr}), \quad
\mathbf{z}_t = \sigma(\mathbf{W}_{xz}\mathbf{x}_t + \mathbf{b}_{xz} + \mathbf{W}_{hz}\mathbf{h}_{t-1} + \mathbf{b}_{hz}),$$
$$\mathbf{n}_t = \tanh\big(\mathbf{W}_{xn}\mathbf{x}_t + \mathbf{b}_{xn} + \mathbf{r}_t \odot (\mathbf{W}_{hn}\mathbf{h}_{t-1} + \mathbf{b}_{hn})\big), \qquad
\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{n}_t + \mathbf{z}_t \odot \mathbf{h}_{t-1}.$$

Two details to watch when you read other sources: some papers write the last line with $\mathbf{z}_t$ and $1 - \mathbf{z}_t$
swapped, and the original GRU puts $\mathbf{r}_t$ on $\mathbf{h}_{t-1}$ *before* the matrix multiply rather than after. Both
change which weights mean what, so a from-scratch cell matches `nn.GRUCell` only if it follows PyTorch's form.

**The gradient path.** Hold the gates fixed and follow only the cell state: $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1} =
\operatorname{diag}(\mathbf{f}_t)$. Over $T$ steps the direct path multiplies by $\prod_t\operatorname{diag}(\mathbf{f}_t)$:
elementwise, $\prod_t f_{t,j}$ for unit $j$. Compare E2.1's $\prod_t\operatorname{diag}(1 - \mathbf{h}_t^2)\mathbf{W}_{hh}$: there is no
matrix to shrink or rotate the gradient, and each unit's factor is a number the network controls. (The full Jacobian
also has paths through $\mathbf{h}_{t-1}$ into the gates; those can still vanish. The point is that one path does not
have to.) For the GRU the direct path is the term $\mathbf{z}_t \odot \mathbf{h}_{t-1}$ in the last line, whose derivative
with respect to $\mathbf{h}_{t-1}$ (gates held fixed) is $\operatorname{diag}(\mathbf{z}_t)$: the same idea.

**Initialization.** If a gate's pre-activation is dominated by its bias $b$, the gate value is about $\sigma(b)$, and a
memory held for $T$ steps survives as $\sigma(b)^T$: $\sigma(0)^{50} = 8.9 \times 10^{-16}$, $\sigma(1)^{50} = 1.6 \times 10^{-7}$,
$\sigma(2)^{50} = 1.8 \times 10^{-3}$, $\sigma(3)^{50} = 0.088$.

**Parameter counts** (PyTorch, one layer, two bias vectors): RNN $H(d_{\text{in}} + H + 2)$, GRU $3H(d_{\text{in}} + H + 2)$,
LSTM $4H(d_{\text{in}} + H + 2)$. At the same hidden size an LSTM has four times the recurrent parameters of an RNN; at the
same parameter count it has a smaller state.

**Masked mean pooling** over a padded batch, with outputs $\mathbf{O}$ `(B, L, H)`, lengths $\boldsymbol{\ell}$ `(B,)` and mask
$M_{bt} = 1$ if $t \le \ell_b$: the review vector is $\frac{1}{\ell_b}\sum_{t} M_{bt}\,\mathbf{O}_{bt}$, shape `(B, H)`.

## Worked example by hand

**One LSTM step**, $H = d_{\text{in}} = 1$, with $x = 1$, $h_{t-1} = 0.5$, $c_{t-1} = 1$ and weights chosen so the
pre-activations are $a_i = 1$, $a_f = 1 \cdot x + 2 \cdot h_{t-1} = 2$, $a_g = 0.5$, $a_o = 0$:

1. Gates: $i = \sigma(1) = 0.7311$, $f = \sigma(2) = 0.8808$, $g = \tanh 0.5 = 0.4621$, $o = \sigma(0) = 0.5$.
2. Cell: $c_t = 0.8808 \cdot 1 + 0.7311 \cdot 0.4621 = 0.8808 + 0.3378 = 1.2186$. It kept 88% of the old memory and added 0.34.
3. Output: $h_t = 0.5 \cdot \tanh(1.2186) = 0.5 \cdot 0.8393 = 0.4196$.
4. Along the cell path, $\partial c_t/\partial c_{t-1} = f = 0.8808$. Compare the RNN's factor $w_{hh}(1 - h^2)$ in E2.1,
   which was 0.21–0.48 per step.

**One GRU step**, same $x$ and $h_{t-1}$, with $a_r = 0$, $a_z = 1$, and the candidate's input term $0.5x$ and hidden term
$1.0 \cdot h_{t-1}$:

1. $r = \sigma(0) = 0.5$, $z = \sigma(1) = 0.7311$.
2. $n = \tanh(0.5 + 0.5 \cdot 0.5) = \tanh 0.75 = 0.6351$: the reset gate halved the old state's contribution.
3. $h_t = (1 - 0.7311) \cdot 0.6351 + 0.7311 \cdot 0.5 = 0.1708 + 0.3655 = 0.5363$: 73% old state, 27% candidate.

```text
== worked example by hand ==
LSTM: a = (i 1.0, f 2.0, g 0.5, o 0.0) -> i = 0.7311, f = 0.8808, g = 0.4621, o = 0.5000
      c = f*c_prev + i*g = 0.8808*1.0 + 0.7311*0.4621 = 1.2186; h = o*tanh(c) = 0.4196
      dc_t/dc_prev along the cell path = f = 0.8808
GRU:  r = 0.5000, z = 0.7311, n = tanh(0.5 x + r * (1.0 h_prev)) = 0.6351; h = (1 - z) n + z h_prev = 0.5363
forget gate held at sigmoid(0) = 0.500 for 50 steps: product 8.9e-16
forget gate held at sigmoid(1) = 0.731 for 50 steps: product 1.6e-07
forget gate held at sigmoid(2) = 0.881 for 50 steps: product 1.8e-03
forget gate held at sigmoid(3) = 0.953 for 50 steps: product 8.8e-02
```

## Key plot

![Left: training loss on tiny Shakespeare for an RNN, an LSTM and a GRU with about 37,400 parameters each: the RNN is lowest throughout (validation 1.755), then the GRU (1.794), then the LSTM (1.825), all far below the bigram baseline of 2.482. Middle: test accuracy on a task that requires remembering the first of 52 tokens: the RNN, the LSTM and GRU with default initialization, and the LSTM with forget bias 1 stay at chance (0.125) for 400 steps; the LSTM with forget-gate bias 2 is at 0.92 after 50 steps and 1.0 after 100; the GRU with update-gate bias 2 jumps to 0.93 at step 200 and 1.0 at 250. Right: the mean cell value of one LSTM unit over the 52 steps for each of the 8 symbols: eight separate curves that never merge](img/e2_2_gates_loss.png)

Left: at equal parameters and on short windows, gating does not help; the RNN's bigger state wins. Middle: on a task
that needs 50 steps of memory, gating is the difference between learning and not learning, but only with a gate bias
that starts the memory open. Right: what the trained LSTM keeps: the cell value moves with time but stays different
for each symbol all the way to the question mark.

## From scratch in PyTorch

An LSTM cell from two `nn.Linear` layers and elementwise operations, in PyTorch's gate order:

```python
class LSTMCellScratch(nn.Module):
    def __init__(self, d_in, hidden):
        super().__init__()
        self.x2h = nn.Linear(d_in, 4 * hidden)        # W_ih (4H, d_in), b_ih
        self.h2h = nn.Linear(hidden, 4 * hidden)      # W_hh (4H, H),    b_hh
    def forward(self, x, state):                      # x (B, d_in); h, c (B, H)
        h, c = state
        a_i, a_f, a_g, a_o = (self.x2h(x) + self.h2h(h)).chunk(4, dim=-1)   # each (B, H)
        i, f, g, o = torch.sigmoid(a_i), torch.sigmoid(a_f), torch.tanh(a_g), torch.sigmoid(a_o)
        c_new = f * c + i * g                         # the additive cell update
        return o * torch.tanh(c_new), c_new, i, f, g, o
```

The GRU cell is the same pattern with `chunk(3)` and PyTorch's candidate `torch.tanh(x_n + r * h_n)`, where `h_n`
already includes $\mathbf{b}_{hn}$. Copy `weight_ih`, `bias_ih`, `weight_hh`, `bias_hh` from `nn.LSTMCell` / `nn.GRUCell`
into `x2h` and `h2h`, run 6 steps on random float64 inputs, and compare:

```text
== from scratch: LSTM and GRU cells against nn.LSTMCell / nn.GRUCell ==
nn.LSTMCell weight_ih (16, 5) = 4 gates x H rows; weight_hh (16, 4)
nn.GRUCell  weight_ih (12, 5) = 3 gates x H rows
6 steps, batch 3: LSTM max |scratch - nn.LSTMCell| (h and c) = 0.0e+00
6 steps, batch 3: GRU  max |scratch - nn.GRUCell| = 2.2e-16
gradient of W_hh after one step: max |scratch - nn.LSTMCell| = 0.0e+00
scratch cells match PyTorch: OK
```

Exact agreement (the LSTM even bit-for-bit) means the gate order and the GRU's placement of $\mathbf{r}_t$ are right. Swap
two chunks (say, f and g) and the outputs stop matching: the weight layout is the whole difficulty of this exercise. These scratch cells loop over time in Python; use `nn.LSTM` / `nn.GRU` (fused kernels) for real training.

## With PyTorch

**RNN vs LSTM vs GRU on E2.1's character model**, each sized to about 37,400 parameters, 2,000 steps, the same seed,
data and optimizer as E2.1:

```text
== RNN vs LSTM vs GRU on the character model, same parameter count ==
RNN  hidden 128, 37,377 parameters: train loss (last 200) 1.6378, val 1.7550 nats/char
LSTM hidden  59, 37,560 parameters: train loss (last 200) 1.7281, val 1.8248 nats/char
GRU  hidden  70, 37,335 parameters: train loss (last 200) 1.6790, val 1.7940 nats/char
```

The plain RNN wins this comparison. That is a real result and worth understanding rather than explaining away. At
equal parameters the LSTM's state is less than half as wide (59 units against 128), and on 64-character windows of
Shakespeare most of the predictive information is in the last few characters, where a vanilla RNN's gradient is still
healthy. Gating costs capacity and buys long memory, and this task, at this budget, does not need much long memory.
With more training, larger models and longer windows the ranking usually changes (exercise 2 tests this); the honest
claim is "gated cells learn long dependencies", not "gated cells are always better".

**The copy task** isolates long memory: the first token is one of 8 symbols, then come 50 noise tokens (8 other
symbols), then a "?"; the model must output the first symbol. Chance is 1/8. Each model has 64 units, Adam at
$3 \times 10^{-3}$, 400 steps of 64 sequences; "gate bias" sets the forget-gate bias (LSTM) or the update-gate bias (GRU,
where $z = 1$ keeps the old state):

```text
== copy task: remember the first token for 50 steps ==
RNN default init       test accuracy after 100/200/400 steps: 0.131 0.139 0.123 (chance 0.125)
LSTM default init      test accuracy after 100/200/400 steps: 0.128 0.123 0.132 (chance 0.125)
LSTM gate bias 1       test accuracy after 100/200/400 steps: 0.127 0.126 0.132 (chance 0.125)
LSTM gate bias 2       test accuracy after 100/200/400 steps: 1.000 1.000 1.000 (chance 0.125)
GRU default init       test accuracy after 100/200/400 steps: 0.126 0.139 0.132 (chance 0.125)
GRU gate bias 2        test accuracy after 100/200/400 steps: 0.132 0.927 1.000 (chance 0.125)
```

The RNN never leaves chance, as E2.1 predicts. More surprising: the LSTM with default initialization also fails, and
so does the usual recommendation of forget bias 1. The worked example's table explains it: at bias 1 the memory decays
to $1.6 \times 10^{-7}$ over 50 steps, so at the start of training the gradient from the answer back to the first token
is too small to teach the model anything. At bias 2 ($1.8 \times 10^{-3}$) it is large enough, and the LSTM solves the
task perfectly within 100 steps; the GRU needs a little longer. The architecture makes long memory *possible*;
initialization decides whether training *finds* it.

**Inside the trained LSTM.** Run its weights through the scratch cell, one step at a time, on 500 test sequences, and
record the gates and cell states:

```text
== inside the trained LSTM: forget gates and cell state ==
forget-gate bias: initialized to 2.0, mean after training 2.103
mean forget gate during the noise steps: 0.898 (sigmoid(2) = 0.881); product over the 50 noise steps, median 1.6e-02
units whose cell value separates the 8 symbols best (between / within spread): 58 (21.0), 19 (20.7), 35 (20.3), 38 (19.9), 40 (19.6)
median ratio over all 64 units 15.4
```

This is not the textbook picture of a few units holding their value with $f = 1$. The forget gates barely moved from
their initial 0.88 to 0.90, and a stored value is multiplied by about 0.016 over the noise. Yet the symbol is clearly
readable at the end: for unit 58, the spread between the 8 symbols' average cell values is 21 times the spread within
a symbol, and the median unit manages 15. The key plot's right panel shows how: the cell values do not sit still; each
symbol starts a different *trajectory* that the gates keep re-feeding from the hidden state, and the trajectories never
cross into each other. The memory is distributed over many units and dynamic, and it works. Treat clean "this unit
stores X" stories about trained networks with suspicion until you have measured them.

**IMDB sentiment with an LSTM**, on exactly E1.2's split (the first draw of a fresh seed-0 generator), with the
vocabulary fitted on the 8,000 training reviews only:

```text
== data: IMDB, the E1.2 split ==
train 8,000, validation 2,000; vocabulary 16,902 (min count 5, from train only)
review length in tokens: median 201, 90th percentile 531; 0.503 of reviews are cut to 200
padded batch tensor (10000, 200); share of positions that are padding 0.150
```

Each review keeps its **last** 200 tokens (half of them are longer; reviews tend to end with the verdict). The model:
an embedding (64), an LSTM (64), the masked mean of its outputs over the real tokens, and a linear layer. Each batch is
trimmed to its longest review and packed:

```python
x = self.emb(ids)                                                       # (B, L, E)
out, _ = self.lstm(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.shape[1])   # (B, L, H), 0 at padding
mask = (torch.arange(ids.shape[1])[None, :] < lengths[:, None]).unsqueeze(-1)   # (B, L, 1), from lengths
return self.head((out * mask).sum(1) / lengths[:, None]).squeeze(-1)    # mean over real tokens -> (B,)
```

```text
== LSTM sentiment classifier ==
parameters 1,115,073 (1,081,728 of them in the embedding table)
epoch 1: val accuracy 0.7355
epoch 2: val accuracy 0.8005
epoch 3: val accuracy 0.8225
same weights, read correctly (packed, masked mean):          val accuracy 0.8225
same weights, no packing + mean over all 200 positions (bug): val accuracy 0.8035
E1.2 TF-IDF uni+bigram + logistic regression on the same split: val accuracy 0.8965
```

The LSTM reaches 0.8225 after 3 epochs and about 2.5 minutes of CPU, **7.4 points below the TF-IDF baseline** that took
seconds. This is the expected, honest result at this budget, for three reasons. (1) 97% of its parameters are the
embedding table, learned from scratch from 8,000 reviews; TF-IDF needs no learning to represent a word, and its linear
model has one weight per n-gram. (2) Sentiment on IMDB is mostly carried by individual words and short phrases, which
TF-IDF bigrams capture; word order beyond that helps only at the margin. (3) The LSTM is still improving after 3
epochs. The `GPU_SCALE` setting (full IMDB, GloVe initialization from E1.4, 5 epochs) closes much of the gap; in
practice, a pretrained transformer (F2.1) is what beats TF-IDF clearly. Per E1.2's rule, the LSTM has not earned its
place here: it is slower, larger and worse.

The last two lines show what masking is for. The *same* trained weights, run without packing (so the LSTM also reads
the `<pad>` tokens) and averaged over all 200 positions, lose 1.9 points: the padding positions feed garbage into the
mean, and more of it for short reviews. Nothing crashes; the number just gets worse.

## In practice

- **When to use it:** streaming or on-device sequence models where each step must be cheap and the state small
  (keyword spotting, sensor monitoring, online prediction); small sequence problems where a transformer is overkill;
  as a baseline. GRU and LSTM perform similarly on most tasks; the GRU is a little smaller and faster. For text with a
  pretrained model available, use a transformer (F2).
- **Failure modes:**
  - *Wrong gate order when copying or converting weights* (i, f, g, o in PyTorch; other frameworks differ): no error,
    just a broken model. Test against the reference cell on random inputs, as here.
  - *Forget (update) gates starting near 0.5:* the model never learns long dependencies. Check by training on a copy
    task with your delay; set the bias.
  - *Padding read as text:* no packing and an unmasked pool, or the final state taken at the padded end; accuracy drops
    by a few points, with no error. Pack, and build masks from lengths.
  - *Comparing models at different sizes* and crediting the architecture; fix the parameter count (or the compute) and
    the training budget.
  - *Bidirectional LSTMs on causal tasks:* the backward direction reads the future; fine for classification of a whole
    text, leakage for next-step prediction or streaming.
- **Defaults that work:** `nn.LSTM` or `nn.GRU` with `batch_first=True`, hidden 128–512, 1–2 layers (dropout between
  layers if 2), forget-gate bias 1–2, Adam at $10^{-3}$, gradient clipping at 1, `pack_padded_sequence(...,
  enforce_sorted=False)` with masked pooling, and the TF-IDF baseline on the same split before you trust any number.

## Exercises

Save your work to `my-work/E/e2_2_lstm_gru.md` (and `.py`) and ask for a review.

1. **By hand:** (a) One LSTM step with $c_{t-1} = -0.5$, $h_{t-1} = 0$, $x = 2$ and pre-activations $a_i = 0.5x$,
   $a_f = -0.5x$, $a_g = x - 1$, $a_o = 1$: give $i, f, g, o, c_t, h_t$ (4 decimals) and describe in words what this step did
   to the memory. (b) One GRU step with $h_{t-1} = 1$, $a_r = 2$, $a_z = -2$ and candidate $n = \tanh(-0.5 + r \cdot 1)$: give
   $r, z, n, h_t$. (c) Count the parameters of `nn.LSTM(100, 256)` and `nn.GRU(100, 256)` (one layer), and find the LSTM
   hidden size with about the same parameter count as `nn.RNN(100, 512)`. (d) A forget gate averages 0.97. After how
   many steps has a stored value dropped below 1% of its size? What does the vanilla RNN's factor in E2.1's worked
   example (about 0.35 per step) give?
2. **Code:** (a) Rerun the character-model comparison with all three cells at **hidden size 128** (unequal parameter
   counts), and the equal-parameter LSTM (hidden 59) for **6,000** steps. Report validation loss, parameters and time.
   Which conclusion about LSTM against RNN survives, and which changes? (b) Replace the IMDB model's masked mean with the
   packed LSTM's final state `h_n` (its state at each review's last real token). Compare validation accuracy after 3
   epochs with the lab's 0.8225, and explain the difference in terms of where the gradient enters the sequence.
3. **Think:** Your team has an LSTM sentiment model at 0.82 validation accuracy and the TF-IDF baseline at 0.8965. A
   product manager wants to ship the LSTM "because it understands word order". What do you recommend and why? Name two
   experiments that would tell you whether a sequence model is worth it for this product (think about which inputs the
   baseline gets wrong), and the costs you would weigh besides accuracy.

## Takeaways

1. LSTM: $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \mathbf{g}_t$, $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$;
   forget keeps, input writes, output exposes. GRU: $\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{n}_t + \mathbf{z}_t \odot \mathbf{h}_{t-1}$,
   with a reset gate inside the candidate.
2. The additive update gives a gradient path through $\operatorname{diag}(\mathbf{f}_t)$ with no weight matrix and no tanh
   derivative: the network can choose to keep a gradient alive. Scratch cells match `nn.LSTMCell` / `nn.GRUCell`
   exactly once the gate order (i, f, g, o; r, z, n) is right.
3. Gates need a good start: with forget bias 0 or 1 the LSTM fails a 50-step copy task (chance level); with bias 2 it
   solves it within 100 steps ($\sigma(b)^{50}$: $1.6 \times 10^{-7}$ against $1.8 \times 10^{-3}$).
4. Gating buys long memory at the cost of state size: at equal parameters on 64-character windows the RNN (1.755)
   beat the GRU (1.794) and the LSTM (1.825). Compare architectures at equal budgets, on the task you care about.
5. Pack padded batches and pool with a mask from the lengths (reading the padding cost 1.9 points). On 8,000 IMDB
   reviews the LSTM (0.8225) does not beat the TF-IDF baseline (0.8965): it has not earned its place.

**What builds on this:** [E2.3](e2_3_seq2seq.md) (GRU encoder and decoder); [E2.4](e2_4_bahdanau_attention.md) (reading
all the states, not just the last); [F1.2](../F/f1_2_transformer_block.md) (residual connections, the transformer's
version of an additive path for gradients); [F2.1](../F/f2_1_bert_gpt_t5.md) (pretrained transformers, which do beat
TF-IDF on IMDB); P6 (the LSTM baseline).

**References:** S. Hochreiter, J. Schmidhuber, "Long Short-Term Memory", *Neural Computation*, 1997 (VERIFY). F. A.
Gers, J. Schmidhuber, F. Cummins, "Learning to Forget: Continual Prediction with LSTM", *Neural Computation*, 2000
(the forget gate; VERIFY). K. Cho et al., "Learning Phrase Representations using RNN Encoder–Decoder for Statistical
Machine Translation", EMNLP 2014, arXiv:1406.1078 (the GRU; VERIFY). R. Jozefowicz, W. Zaremba, I. Sutskever, "An
Empirical Exploration of Recurrent Network Architectures", ICML 2015 (forget-gate bias 1; VERIFY). C. Olah,
"Understanding LSTM Networks" (blog post, 2015; VERIFY link: https://colah.github.io/posts/2015-08-Understanding-LSTMs/).
PyTorch `nn.LSTM` and `nn.GRU` documentation for the gate order (VERIFY (as of 2026-12)).
