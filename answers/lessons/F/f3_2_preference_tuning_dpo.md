# Answer key: F3.2 Preference tuning: the RLHF pipeline and DPO

Lesson: [`lessons/F/f3_2_preference_tuning_dpo.md`](../../../lessons/F/f3_2_preference_tuning_dpo.md)

## Exercise 1 (by hand)

**Solution.** (Numbers checked in code.)

(a) $\hat r_w = 0.2 \times (-20.0 - (-21.0)) = +0.2$; $\hat r_l = 0.2 \times (-24.0 - (-22.0)) = -0.4$. Margin $0.6$.
Loss $-\ln\sigma(0.6) = \ln(1 + e^{-0.6}) = \ln 1.5488 = 0.4375$. Gradient weight $\sigma(-0.6) = 0.3543$.

(b) $\hat r_w = 0.2 \times (-23.0 + 21.0) = -0.4$; $\hat r_l = 0.2 \times (-30.0 + 22.0) = -1.6$. Margin $1.2$. Loss
$\ln(1 + e^{-1.2}) = 0.2633$, lower than before. Weight $\sigma(-1.2) = 0.2315$. The loss fell, yet the chosen
response is now **less** likely than under the reference: its log-ratio is $-2$ nats, a factor $e^{-2} = 0.135$. The
margin grew only because the rejected response fell faster ($-8$ nats). This is likelihood displacement on paper.

(c) $\sigma(1.9 - 0.3) = \sigma(1.6) = 0.8320$. Adding 10 to both rewards changes nothing: Bradley–Terry depends only
on the difference.

(d) A loss of 0.049 needs a margin of about 3 ($-\ln\sigma(3) = 0.0486$). In nats that is $3/\beta = 3/0.05 = 60$ nats
of log-ratio difference: a small β lets (and asks) the policy move far from the reference.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Both implicit rewards with signs, margin, loss, weight | 4 |
| (b) Recomputed values, and the statement that the chosen response became less likely than under the reference | 4 |
| (c) 0.832, unchanged by the shift, with the reason | 2 |
| (d) 60 nats via margin / β | 2 |

**Likely mistakes:**

- Subtracting in the wrong order ($\log\pi_{\text{ref}} - \log\pi_\theta$) and getting every sign flipped.
- Forgetting β, so the margin is in nats (3.0) instead of reward units (0.6).
- (b) Concluding "the loss fell, so the model got better at the chosen answer". The loss only sees the difference.
- (d) Multiplying by β instead of dividing.

## Exercise 2 (code)

**Solution:** [`f3_2_preference_tuning_dpo_ex2.py`](f3_2_preference_tuning_dpo_ex2.py). Real output:

```text
== IPO vs DPO, and easy vs near-miss rejected answers (200 steps, beta 0.1, tau 0.1) ==
held-out metrics are on the lab's 200 near-miss pairs; exact match on 4 tasks x 50 held-out words
run                                pair acc  d chosen d rejected      KL  exact
SFT model (start)                         -      0.00       0.00   0.000  0.775
DPO, near-miss rejected (the lab)      0.95     -8.56     -31.81   2.033  0.215   (~69 s)
IPO, near-miss rejected                0.96     -1.10      -5.46   0.485  0.680   (~74 s)
DPO, easy rejected                     0.67     -2.70     -12.03   1.108  0.560   (~60 s)

== done ==
~ elapsed: 206.4 s
```

(The DPO row repeats the lab's run; its exact match, 0.215 against the lab's 0.210, differs by one answer out of 200.
The most likely cause is float rounding that differs slightly between the two scripts and flips one near-tied greedy
choice. Treat differences of one or two answers as noise.)

(a) The key line of IPO, with $h$ the log-ratio difference in nats:

```python
h = (logp_w - ref_w) - (logp_l - ref_l)          # (B,)
loss = ((h - 1 / (2 * tau)) ** 2).mean()         # IPO: pull h to 1/(2 tau) = 5 nats, no further
```

What a strong answer concludes:

- **IPO limits how far the policy moves.** DPO's loss keeps rewarding a larger margin forever (it only flattens), so
  the policy kept pushing: a 23-nat gap, KL 2.03 nats per token. IPO's squared loss has its minimum at a 5-nat gap and
  pushes *back* when the gap overshoots. It reached a 4.4-nat gap ($-1.10 - (-5.46)$) with KL 0.49 and the same pair
  accuracy (0.96).
- **It reduced the damage, but did not remove it.** Exact match 0.680 against DPO's 0.215, still below the SFT
  model's 0.775, and the chosen log-probability still fell (−1.1 nats). Like DPO, IPO only constrains the difference.
  The lab's fix (an SFT term on the chosen answers) anchors the chosen answer directly.

(b) With easy rejected answers (the answer for a different word):

- **Pair accuracy on the near-miss pairs is only 0.67.** The model learned to rank obviously wrong answers below right
  ones, which does not transfer to near-misses. Preference data teaches the distinctions it contains.
- **Likelihood displacement is smaller but still there:** the chosen answers fell 2.7 nats (against 8.6 with
  near-misses), KL 1.11, exact match 0.560.
- **Why, from the gradient:** the update is $\beta\,\sigma(\hat r_l - \hat r_w)\,[\nabla\log\pi(y_w) - \nabla\log\pi(y_l)]$.
  When $y_l$ is a near-miss, most of its tokens and contexts are the same as $y_w$'s, so the two gradient terms are
  highly correlated. Pushing $y_l$ down then drags $y_w$ down with it, and the policy can grow the margin only through
  the one or two differing tokens. An easy $y_l$ shares less (different letters), so the correlation, and the drag,
  are smaller. They are not zero: both responses end with `<|end|>`, and for the counting tasks both are single digits
  in the same context.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) IPO loss implemented on the log-ratio difference in nats, with the target $1/(2\tau)$ | 3 |
| (a) Same steps, data and evaluation as the DPO baseline (a fair comparison) | 2 |
| (a) Reports pair accuracy, KL, the change in the chosen log-probability and exact match | 2 |
| (b) Easy rejected answers built correctly (a different word's correct answer, never equal to the right one) | 2 |
| (b) Result compared with the near-miss run on the same held-out pairs | 2 |
| Explanation that uses the gradient formula: what the shared tokens and the bounded target do | 3 |

**Likely mistakes:**

- Implementing IPO with β inside the square as well as $\tau$ (mixing up which constant plays which role), or with
  per-token averaged log-probabilities against a target meant for sums (trl's IPO averages per token, VERIFY; either
  is fine if stated and the target is chosen accordingly).
- Evaluating the easy-rejected model only on easy pairs: of course it ranks those. The comparison must use the same
  near-miss held-out pairs.
- Reading pair accuracy alone and calling the run a success.

## Exercise 3 (think)

**Strong answer:**

(a) DPO needs two responses *to the same prompt*, one preferred over the other. A thumbs-up or thumbs-down is a label
on one response, not a comparison. Ways to build pairs:

- Where the product shows two answers (regenerate, A/B), use the user's choice.
- For prompts that have both a thumbs-up and a thumbs-down answer (after regeneration), pair them.
- Otherwise, sample two or more answers from the current model for logged prompts and rank them with labellers or a
  judge model checked against labellers on a sample, then pair the best with a worse one.
- Or skip pairs: use a method designed for unpaired binary feedback (KTO is one; VERIFY (as of 2026-12)) or train a
  classifier/reward model on single labels.

(b) Biases (any three, each with its effect):

- **Who clicks:** few users rate, and they are not typical (angry or delighted users, power users). The model learns
  their taste.
- **Exposure:** users only rate answers the old model wrote. The data never covers better answers it could not write
  (off-policy and narrow).
- **What earns a thumbs-up:** confident, long, flattering answers that agree with the user, even when wrong. The model
  learns sycophancy and verbosity, not correctness.
- **Position and timing:** the first answer, or a fast answer, gets more thumbs-up. **Topic mix:** popular tasks
  dominate, so rare but important tasks barely count.

(c) Before and after, on the same held-out prompts: win rate against the current model judged blind by people or a
calibrated judge (with an interval); task metrics on a golden set (I2.4); safety and over-refusal rates (F3.3);
response length (to detect length hacking); factuality on a fixed set; and the KL or the share of changed answers. Ship
only through an online A/B test with a guardrail metric (complaints, escalations), not on offline win rate alone.

**Weak answer:** "Use the thumbs-up answers as chosen and the thumbs-down answers as rejected and run DPOTrainer, then
check that the reward accuracy is high."

It is weak because the up and down answers are usually for *different* prompts, so they are not a valid pair. It
ignores who rates and what they reward, so it will amplify sycophancy and length. And reward accuracy on the training
signal says nothing about whether users are better served.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Explains why single ratings are not pairs, and gives at least two valid ways to build pairs or an alternative method | 3 |
| (b) Three distinct biases, each with what it would teach the model | 4 |
| (c) Offline evaluation beyond reward accuracy (win rate, task, safety, length) and an online test | 3 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: Bradley–Terry and logistic loss →
B2.1, C1.4; implicit rewards, β and likelihood displacement → F3.2; KL → A6.4; preference data and reward hacking →
H2.3, H2.4; evaluation design → I2.4, A6.3b.
