# Answer key: H2.1 Policy gradients: REINFORCE and baselines

Lesson: [`lessons/H/h2_1_policy_gradients.md`](../../../lessons/H/h2_1_policy_gradients.md)

## Exercise 1 (by hand)

**(a)** $e^{\boldsymbol\theta} = (1, 1, 2)$, sum 4, so $\boldsymbol\pi = $ **$(0.25,\ 0.25,\ 0.5)$** and
$J = 0.25 \times 1 + 0.25 \times 2 + 0.5 \times 4 = $ **2.75**.

**(b)** $\pi_k(\mu_k - J)$: $0.25(1 - 2.75) = -0.4375$, $0.25(2 - 2.75) = -0.1875$, $0.5(4 - 2.75) = 0.625$. Gradient
**$(-0.4375,\ -0.1875,\ 0.625)$**. (Check: the three sum to 0, as every softmax-logit gradient must, because adding the same
constant to all logits changes nothing.)

**(c)** Scores $\mathbf{e}_a - \boldsymbol\pi$ and estimates $r\,(\mathbf{e}_a - \boldsymbol\pi)$:

| $a$ | prob. | $r$ | score | estimate |
|---|---|---|---|---|
| 0 | 0.25 | 1 | $(0.75, -0.25, -0.5)$ | $(0.75, -0.25, -0.5)$ |
| 1 | 0.25 | 2 | $(-0.25, 0.75, -0.5)$ | $(-0.5, 1.5, -1.0)$ |
| 2 | 0.5 | 4 | $(-0.25, -0.25, 0.5)$ | $(-1.0, -1.0, 2.0)$ |

Weighted average: $0.25(0.75, -0.25, -0.5) + 0.25(-0.5, 1.5, -1) + 0.5(-1, -1, 2) = (0.1875 - 0.125 - 0.5,\ -0.0625 + 0.375 - 0.5,\
-0.125 - 0.25 + 1) = (-0.4375, -0.1875, 0.625)$, equal to (b).

**(d)** With $b = 2.75$ the weights are $r - b = (-1.75, -0.75, 1.25)$, and the estimates are
$(-1.3125, 0.4375, 0.875)$, $(0.1875, -0.5625, 0.375)$, $(-0.3125, -0.3125, 0.625)$. Their weighted average is again
$(-0.4375, -0.1875, 0.625)$.

Variance of the first coordinate (mean $-0.4375$ both times):

- Without baseline: $\mathbb{E}[x^2] = 0.25(0.5625) + 0.25(0.25) + 0.5(1) = 0.703125$; variance $0.703125 - 0.4375^2 = $ **0.512**.
- With baseline: $\mathbb{E}[x^2] = 0.25(1.7227) + 0.25(0.0352) + 0.5(0.0977) = 0.48828$; variance $0.48828 - 0.19141 = $ **0.297**.

A 42% reduction, not to zero: with three arms the single number $b$ cannot cancel all three weights at once.

**(e)** Backwards with $G_t = r_{t+1} + 0.9\,G_{t+1}$: $G_4 = 2$, $G_3 = 0 + 0.9 \times 2 = 1.8$, $G_2 = 1 + 0.9 \times 1.8 = 2.62$,
$G_1 = 0 + 0.9 \times 2.62 = 2.358$, $G_0 = 0 + 0.9 \times 2.358 = $ **2.1222**. So $G = (2.1222, 2.358, 2.62, 1.8, 2)$.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) $\boldsymbol\pi = (0.25, 0.25, 0.5)$ and $J = 2.75$ | 1 |
| (b) exact gradient, correct signs | 2 |
| (c) three scores and estimates, and the weighted average checked against (b) | 2 |
| (d) estimates with the baseline, same mean, variances 0.512 and 0.297 | 3 |
| (e) all five $G_t$ computed backwards | 2 |

**Likely mistakes:**

- Averaging the three estimates with equal weights $\tfrac13$ instead of $\boldsymbol\pi$. The estimator's expectation is over
  the policy's own sampling distribution; an equal average gives a different (wrong) vector.
- Using the score $\mathbf{e}_a$ (forgetting $-\boldsymbol\pi$), which makes every estimate point toward the sampled arm with
  no penalty for the others; the estimates then do not average to (b).
- Computing variance with the uncentred second moment, or around a mean that changed with the baseline (it does not).
- In (e), summing forward or discounting the first reward ($G_0$ should not multiply $r_1$ by $\gamma$).

## Exercise 2 (code)

**Solution:** [`h2_1_policy_gradients_ex2.py`](h2_1_policy_gradients_ex2.py). One agent per run, a policy MLP and a value MLP
as in the lab; the batched setting collects 4 episodes, concatenates all their steps, computes $w = G_t - V(s_t)$ under
`no_grad`, normalizes $w$ within the batch, and minimizes $-\operatorname{mean}(w \log\pi)$. The "lab" setting is one episode
per update, unnormalized, summed. Real output (run 2026-12):

```text
setting                          | return (mean of 3 seeds, last 20 episodes) at episodes 100..500 | updates | entropy at updates 25%, 50%, 100% | env steps used
1 episode / update (lab)         |  207.5  251.8  453.6  474.3  499.8     |     500 | 0.542 0.471 0.483            | 177,672
4 episodes / update, normalized  |   57.1  150.5  252.2  305.3  420.8     |     125 | 0.605 0.580 0.541            | 99,962
1 episode / update (lab): first update at which the mean smoothed return reaches 400: 224
4 episodes / update, normalized: first update at which the mean smoothed return reaches 400: 116
~ elapsed 73 s
```

**Reading it.** It depends on what you count.

- *Per episode (environment data):* one episode per update wins here, 499.8 against 420.8 after 500 episodes. With 4
  episodes per update the agent makes 4× fewer updates from the same data, and on CartPole each extra update is worth
  more than the noise it adds.
- *Per update (gradient steps):* the batch wins, reaching 400 at update 116 against 224. Each batched update averages
  4 episodes, so its gradient is less noisy (variance about ¼), and normalizing the weights makes the step size
  predictable.
- *Entropy* stays higher with batching (0.541 against 0.483 at the end): smaller, less noisy steps push the policy
  toward determinism more slowly. That keeps exploration alive but also slows convergence.

So batching trades sample efficiency for update efficiency. When environment steps are cheap and can be run in parallel
(vectorized environments, H2.2), batching is what everyone does; when episodes are expensive and serial, more frequent
updates can win. A strong answer also notes that 3 seeds give wide bands, so "1 episode wins per episode" is a tendency
here, not a law. (Different single-agent runs from the lab's ensemble numbers are expected: the random streams differ.)

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Correct single-agent REINFORCE: sampled actions, reward-to-go, `-` sign, weight detached | 3 |
| Batch of 4 episodes concatenated, weights normalized within the batch, loss averaged | 2 |
| Value network fitted to $G_t$ after each update, separate optimizer | 1 |
| 3 seeds, curves against episodes and against updates, entropy logged | 2 |
| Interpretation distinguishes sample efficiency from update efficiency, mentions seed noise | 2 |

**Likely mistakes:**

- Normalizing $G_t$ *before* subtracting $V(s_t)$, or fitting $V$ to normalized returns: the value network then learns the
  wrong scale and the baseline stops working.
- Forgetting `.detach()` / `no_grad` on $V(s_t)$ in the policy loss: the policy loss then pushes the value network to make
  the weights large.
- Comparing the two settings at equal *updates* only, which hides that the batched agent saw 4× more data.
- Computing entropy from sampled actions ($-\log\pi(a)$ of the action taken) instead of the full distribution; it is
  an unbiased estimate but noisy. Either is accepted if labelled.

## Exercise 3 (think)

**Strong answer:** The proposed baseline depends only on information available *before* the current send (the same
user's previous reward for that template), not on which template is sampled now... but it is indexed by the template,
which is the action. A baseline $b(s, a)$ that depends on the action biases the gradient: step 4 of the derivation needs $b$
to come out of $\sum_a$, and it cannot. Concretely, templates that did well last time get a larger baseline and are
pushed *down* when they do well again. Use a baseline that depends on the user and context only: a learned
$V(\text{user features})$ predicting the open probability whatever the template, or the user's recent open rate across all
templates. The problem is high variance because the reward is binary and rare (open rates of a few percent), delayed by
up to 24 hours, confounded by things the policy did not do (the user was going to open the app anyway), and 20 actions
spread the signal thin. In the first week I would monitor: the policy's entropy (collapse onto one template), each
template's share of sends, the open rate against a held-out random-template control group (the only unbiased comparison),
unsubscribe and notification-disable rates (the reward does not see them, so the policy may increase them), and the
gradient-norm and baseline-error logs. I would also cap how fast template probabilities can move, which is PPO's idea.

**Weak answer:** "Yes, any baseline is fine because baselines do not add bias; it reduces variance." This repeats the
slogan without checking its condition: the baseline must not depend on the action. It also ignores the product risks
(the reward is a proxy that does not see unsubscribes) and how to evaluate fairly.

**Rubric (6 pts):**

| Criterion | Points |
|---|---|
| Identifies that the proposed baseline depends on the action (template) and is biased, with the reason | 2 |
| Proposes a state-only baseline (user/context value, recent open rate across templates) | 1 |
| Names sources of variance (binary, rare, delayed, confounded reward; many actions) | 1 |
| Monitoring: entropy/template share, a randomized control for evaluation, at least one harm the reward misses | 2 |

## Scoring

Total 26 pts. Pass ≥ 70% (19 pts). Topic ids to revisit for each lost criterion: Exercise 1 (a)–(d) → H2.1 (math, steps
1–6) and C1.4 (softmax gradient); (e) → H1.1; Exercise 2 → H2.1 (with PyTorch) and C2.2 (training loop); Exercise 3 →
H2.1 (step 4), A6.2 (comparison against a control), H2.4 (proxy rewards).
