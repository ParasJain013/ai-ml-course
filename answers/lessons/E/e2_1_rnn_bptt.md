# Answer key: E2.1 Recurrent networks and backpropagation through time; why gradients vanish

Lesson: [`lessons/E/e2_1_rnn_bptt.md`](../../../lessons/E/e2_1_rnn_bptt.md)

## Exercise 1 (by hand)

**Solution.** Checked in the first cell of [`e2_1_rnn_bptt_ex2.py`](e2_1_rnn_bptt_ex2.py).

(a) Forward, with $a_t = w_x x_t + w_h h_{t-1}$:

- $h_1 = \tanh(0.5 \cdot 2 + 0) = \tanh 1 = 0.7616$
- $h_2 = \tanh(0 - 0.7616) = -0.6420$
- $h_3 = \tanh(0.5 + 0.6420) = \tanh 1.1420 = 0.8151$
- $\mathcal{L} = \frac{1}{2}(0.8151 - 0.5)^2 = \frac{1}{2} \cdot 0.3151^2 = $ **0.0496**

(b) Backward, $\delta_t = \frac{\partial\mathcal{L}}{\partial h_t}(1 - h_t^2)$ and $\frac{\partial\mathcal{L}}{\partial h_{t-1}} = w_h\delta_t$:

- $\partial\mathcal{L}/\partial h_3 = 0.3151$; $1 - h_3^2 = 0.3356$; $\delta_3 = $ **0.1058**
- $\partial\mathcal{L}/\partial h_2 = -1 \cdot 0.1058 = -0.1058$; $1 - h_2^2 = 0.5878$; $\delta_2 = $ **−0.0622**
- $\partial\mathcal{L}/\partial h_1 = -1 \cdot (-0.0622) = 0.0622$; $1 - h_1^2 = 0.4200$; $\delta_1 = $ **0.0261**
- $\partial\mathcal{L}/\partial w_h = \delta_3 h_2 + \delta_2 h_1 + \delta_1 h_0 = 0.1058 \cdot (-0.6420) + (-0.0622)(0.7616) + 0 = $ **−0.1152**
  (−0.1153 if you add the rounded terms)
- $\partial\mathcal{L}/\partial w_x = \delta_3 x_3 + \delta_2 x_2 + \delta_1 x_1 = 0.1058 + 0 + 0.0522 = $ **0.1580**

(c) $\partial h_3/\partial h_0 = \prod_t w_h(1 - h_t^2) = (-1)(0.4200)(-1)(0.5878)(-1)(0.3356) = $ **−0.0829**. Three negative
signs: a negative recurrent weight flips the sign of the influence at every step.

(d) In the linear regime $\partial h_{50}/\partial h_0 = w_h^{50}$: $0.9^{50} = $ **0.0052**, $1^{50} = $ **1**, $1.1^{50} = $ **117**.
A 10% change in the recurrent weight is the difference between a 200-fold shrink and a 117-fold growth over 50 steps.
Only $|w_h| = 1$ preserves the gradient, and the tanh factors push even that below 1.

(e) $\lVert(3, -4, 12)\rVert = \sqrt{9 + 16 + 144} = 13 > 2$, so multiply by $2/13$: **(0.4615, −0.6154, 1.8462)**, norm 2,
same direction.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Correct three states and loss | 2 |
| (b) Correct $\delta_3, \delta_2, \delta_1$, including the sign flips from $w_h = -1$ | 3 |
| (b) Weight gradients summed over all three steps, with $h_{t-1}$ (not $h_t$) for $w_h$ | 2 |
| (c) Correct product with its sign | 1 |
| (d) Three values and the conclusion (only $|w_h| = 1$ keeps it, tanh shrinks further) | 2 |
| (e) Correct clipped vector, direction kept | 2 |

**Likely mistakes:**

- Using $h_t$ instead of $h_{t-1}$ in $\partial\mathcal{L}/\partial w_h$ (the weight multiplies the *previous* state).
- Taking only the last step's contribution to the weight gradients (forgetting that shared weights sum over time).
- Multiplying by $(1 - h_t^2)$ at the wrong step, or by $(1 - a_t^2)$ (the pre-activation) instead.
- Dropping the minus signs from $w_h = -1$, which gives $|\partial h_3/\partial h_0|$ right but $\delta_2$ wrong.
- (e) Clipping each component to $[-2, 2]$ (value clipping, `clip_grad_value_`), which changes the direction to
  $(2, -2, 2)$. Norm clipping is what the lesson means.

## Exercise 2 (code)

**Solution:** [`e2_1_rnn_bptt_ex2.py`](e2_1_rnn_bptt_ex2.py). The Jacobian product is accumulated step by step:
$\mathbf{J}_t = \operatorname{diag}(1 - \mathbf{h}_t^2)\mathbf{W}_{hh}\mathbf{J}_{t-1}$, $\mathbf{J}_0 = \mathbf{I}$, and its largest singular value is
`np.linalg.norm(J, 2)`.

```text
== exercise 2(a): largest singular value of dh_T/dh_0, W_hh = gamma * Q ==
T:                               1       10       25       50      100
gamma 0.9, zero input :    9.00e-01 3.49e-01 7.18e-02 5.15e-03 2.66e-05   gamma^100 = 2.66e-05
gamma 0.9, input std 1:    9.00e-01 1.51e-02 3.82e-06 4.56e-12 8.27e-24   gamma^100 = 2.66e-05
gamma 1.0, zero input :    1.00e+00 1.00e+00 9.98e-01 9.96e-01 9.91e-01   gamma^100 = 1.00e+00
gamma 1.0, input std 1:    1.00e+00 4.03e-02 3.76e-05 4.39e-10 4.38e-20   gamma^100 = 1.00e+00
gamma 1.1, zero input :    1.10e+00 2.59e+00 1.05e+01 5.13e+01 1.15e+02   gamma^100 = 1.38e+04
gamma 1.1, input std 1:    1.10e+00 9.62e-02 2.86e-04 2.72e-08 9.90e-17   gamma^100 = 1.38e+04

== exercise 2(b): window length at equal training characters ==
window   8: 16000 steps, val loss 1.7874
window  32:  4000 steps, val loss 1.7450
window 128:  1000 steps, val loss 1.7984
```

**(a) Reading it.** An orthogonal matrix has every singular value equal to 1, so $\gamma\mathbf{Q}$ stretches every
direction by exactly $\gamma$. With zero inputs and a tiny state the tanh is almost linear ($1 - h^2 \approx 1$), and the
product follows $\gamma^T$ exactly for $\gamma = 0.9$ and $\gamma = 1$. For $\gamma = 1.1$ it follows $1.1^T$ until the state
itself has grown into the saturated part of the tanh (around $T = 40$), then the growth stops: 115 instead of
$1.4 \times 10^4$. With real inputs (standard deviation 1), many units sit in the flat part of the tanh at every step, the
diagonal factors are well below 1, and the product vanishes for **all three** $\gamma$, even the "exploding" 1.1:
$10^{-16}$ to $10^{-24}$ at $T = 100$. Conclusion: $\gamma^T$ is an upper bound; saturation makes vanishing the normal
case for a tanh RNN, and a good $\mathbf{W}_{hh}$ initialization (orthogonal, $\gamma = 1$) helps only while the units stay
out of saturation.

**(b)** Windows of 32 win (1.745), ahead of 8 (1.787) and 128 (1.798), at equal training characters. Windows of 8 are
too short: the model is trained to predict from at most 8 characters of context (often fewer, since the state starts
at zero), and it never learns to use more, even though evaluation gives it the whole past. Windows of 128 give the
model more context, but (a) shows that the gradient from more than about 20–30 steps back is negligible, so most of the
extra length buys nothing in learning, while the run gets only 1,000 updates instead of 4,000. The sweet spot is where
the window is about as long as the gradient's useful reach. Timing: 8 is the slowest per character (36 s), because
16,000 small steps pay Python and kernel-launch overhead 16,000 times. The differences (0.04–0.05) are about three
times the seed-to-seed spread measured in the lesson (about 0.015), so the ordering 32 < 8 is believable; checking
with 2 more seeds is the right next step before concluding.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Correct Jacobian recursion (diag of the *current* $1 - h_t^2$, times $\mathbf{W}_{hh}$, times the previous product) | 3 |
| (a) Largest singular value (not the largest entry, not the Frobenius norm), plotted on a log scale with $\gamma^T$ | 2 |
| (a) Explains why inputs make it vanish for every $\gamma$ (saturation), and why $\gamma = 1.1$ stops growing | 3 |
| (b) Equal training characters across window lengths, same validation measurement | 2 |
| (b) Explains the U shape: too little context vs too few updates and useless long gradients | 3 |
| (b) Notes the noise level before ranking | 1 |

**Likely mistakes:**

- Building $\mathbf{J}$ as $\mathbf{W}_{hh}\operatorname{diag}(1 - \mathbf{h}_t^2)$ (wrong order); for a non-diagonal matrix it gives
  different numbers.
- Equal *steps* instead of equal characters in (b), which hands the long windows 16 times more data.
- Evaluating each model only on windows of its own length, which makes the comparison measure the evaluation, not the
  model.
- Attributing (b) to "overfitting" without evidence (training loss is not lower for 128).

## Exercise 3 (think)

**Strong answer:** With $k = 60$ the model gets gradient signal only for patterns within the last hour of minutes
(and in practice, from the lesson's measurements, mostly within the last 10–30 minutes for a vanilla RNN; an LSTM
reaches further). It can learn short-term precursors: a rising error rate, memory climbing over 20 minutes. It cannot
learn daily or weekly patterns (a leak that takes three days, a cron job at 03:00) from the gradient, even though the
state carries information forward; anything it does with them is accidental. Deployment problems: (1) *restarts*: the
state is lost on every deploy or crash, and a fresh zero state differs from the warm states seen in training, so
predictions right after a restart are unreliable; it needs a warm-up period or a defined reset policy that training
also uses. (2) *Missing minutes*: an RNN assumes evenly spaced steps; gaps silently compress time. Fill or mark them
(a "missing" flag) the same way in training and serving. (3) *A new server*: a state carried "forever" is
per-server; a new server starts cold, and server-specific drifts in the metrics (a bigger machine) shift the inputs
(normalize per server or per class of machine). (4) *Carrying state across days* makes the model's input depend on its
whole history: a bad hour can corrupt the state for a long time, and debugging a prediction means replaying days.
Monitor: prediction rate and calibration against actual incidents, input distributions, the state's norm (saturation),
and alerts per server. **What to build first:** a gradient-boosted model on lag and rolling-window features (last 5,
15, 60 minutes; same hour yesterday), with a time-based split (B6.3–B6.4). It is stateless (no restart problem),
easier to debug and to explain to an on-call engineer, and the explicit "same hour yesterday" feature captures the
long patterns the RNN cannot. Move to a sequence model only if it clearly beats that on a time-based validation set.
A transformer over a fixed window is an option for richer patterns but costs more to serve and to maintain.

**Weak answer:** "An RNN is good for time series because it has memory. Carrying the state forever lets it remember
everything, and TBPTT makes training efficient. Monitor the accuracy."

**Why the weak one fails:** it confuses carrying a state with learning to use it (the gradient stops at 60 steps), it
ignores restarts, gaps and new servers, "accuracy" is the wrong metric for rare failures (B4.4), and it never compares
with a simpler baseline.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| What $k = 60$ allows and forbids (no gradient beyond 60 steps; carried state is not learned use) | 3 |
| At least three concrete deployment problems (restarts, gaps, new servers, state corruption) with mitigations | 3 |
| Sensible monitoring, with a metric suited to rare events | 2 |
| A justified first model (lag-feature GBM or similar) and when to move to a sequence model | 2 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: BPTT and the chain rule (E2.1, A4.3,
C1.3); singular values (A3.2); exploding and vanishing gradients, initialization (C3.3); gradient clipping and
monitoring (C4.3); time-series validation and lag features (B6.3, B6.4); metrics for rare events (B4.4).
