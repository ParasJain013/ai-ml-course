# Answer key: H2.2 Actor–critic and PPO: advantage estimation and the clipped objective

Lesson: [`lessons/H/h2_2_actor_critic_ppo.md`](../../../lessons/H/h2_2_actor_critic_ppo.md)

## Exercise 1 (by hand)

**(a) Truncated after step 3** (bootstrap from $V(s_4) = 1$). $\gamma\lambda = 0.72$.

- $\delta_1 = 0 + 0.9 \times 2 - 2 = -0.2$
- $\delta_2 = 1 + 0.9 \times 1 - 2 = -0.1$
- $\delta_3 = 1 + 0.9 \times 1 - 1 = 0.9$

Backwards: $A_3 = 0.9$; $A_2 = -0.1 + 0.72 \times 0.9 = 0.548$; $A_1 = -0.2 + 0.72 \times 0.548 = 0.19456$.
Value targets $A_t + V(s_t)$: **$(2.19456,\ 2.548,\ 1.9)$**.

**Terminated after step 3** (no bootstrap: the value after a terminal state is 0). Only $\delta_3$ changes:
$\delta_3 = 1 + 0 - 1 = 0$. Then $A_3 = 0$, $A_2 = -0.1$, $A_1 = -0.2 + 0.72 \times (-0.1) = -0.272$. Value targets
**$(1.728,\ 1.9,\ 1.0)$**.

The difference, 0.9 in $\delta_3$, flows back with weight $0.72$ per step. Treating a time limit as a real end would teach
the critic that the last state is worth 1 instead of 1.9.

**(b)** $\epsilon = 0.2$, range $[0.8, 1.2]$:

| $(\rho, A)$ | $\rho A$ | clipped term | objective | $\partial/\partial\rho$ |
|---|---|---|---|---|
| $(1.1, 3)$ | 3.3 | $1.1 \times 3 = 3.3$ | 3.3 | **3** (inside the range) |
| $(1.3, 3)$ | 3.9 | $1.2 \times 3 = 3.6$ | 3.6 | **0** (moved enough) |
| $(0.7, -2)$ | −1.4 | $0.8 \times (-2) = -1.6$ | −1.6 | **0** (lowered enough) |
| $(1.3, -2)$ | −2.6 | $1.2 \times (-2) = -2.4$ | −2.6 | **−2** (gradient flows: undo the increase) |

**(c)** $f(\rho) = (\rho - 1) - \log\rho$. $f'(\rho) = 1 - 1/\rho$, zero only at $\rho = 1$; $f''(\rho) = 1/\rho^2 > 0$, so that is the
minimum, and $f(1) = 0$. Hence $f \ge 0$ everywhere. $f(0.5) = -0.5 + 0.6931 = $ **0.1931**; $f(2) = 1 - 0.6931 = $ **0.3069**.
The two changes are the same *factor* (halving and doubling), and doubling costs more: the estimator penalizes making a
sampled action more likely more heavily than making it less likely by the same factor. (In log-ratio terms
$x = \log\rho$, $f = e^x - 1 - x$, which grows exponentially for $x > 0$ and only linearly for $x < 0$.)

**Rubric (9 pts):**

| Criterion | Points |
|---|---|
| (a) truncated: three $\delta$, three $A$, three targets | 2 |
| (a) terminated: only $\delta_3$ changes; correct $A$ and targets; says why the two differ | 2 |
| (b) four objectives and four derivatives, including that $(1.3, -2)$ still has gradient | 3 |
| (c) minimum at $\rho = 1$ via the derivative; both values; the asymmetry stated correctly | 2 |

**Likely mistakes:**

- Bootstrapping from $V(s_4)$ in the terminated case, or dropping it in the truncated case (H1.1's terminated versus
  truncated).
- Forgetting $\lambda$ in the backward recursion ($A_t = \delta_t + \gamma A_{t+1}$ is GAE with $\lambda = 1$).
- Value targets computed as discounted returns instead of $A_t + V(s_t)$ (they agree only at $\lambda = 1$).
- Saying $(1.3, -2)$ is clipped "because $\rho > 1.2$". The min picks the unclipped, *lower* term, so the gradient flows.
  This is the single most common misreading of PPO's objective.
- Claiming $f$ is symmetric in $\rho$ around 1.

## Exercise 2 (code)

**Solution:** [`h2_2_actor_critic_ppo_ex2.py`](h2_2_actor_critic_ppo_ex2.py). The lab's batched training with 9 members
(3 variants × 3 seeds). The early-stopping rule: before each minibatch step, a member whose approximate KL on that
minibatch is above `target_kl = 0.02` is set inactive for the rest of the update (`MemberAdam.step(lr, active)` skips it).
Real output (run 2026-12, 48 s):

```text
variant                              | training return (mean of 3 seeds) at 10k..50k | per seed at 50k | largest approx KL per seed | entropy (last 5) | minibatch steps taken
PPO eps 0.2 (base)                   |  171.0  205.1  220.1  324.2  386.9            |  329  434  398  |  0.025  0.019  0.021     |            0.560 | 3,880 of 3,880
no clipping, constant lr             |  223.8  210.4  112.7  122.9  209.7            |  313  135  181  |  9.813  4.281  5.270     |            0.122 | 3,880 of 3,880
no clipping, constant lr, target_kl  |  140.8  217.7  207.5  162.6  123.6            |  124  131  116  |  0.020  0.020  0.020     |            0.450 | 1,155 of 3,880
```

(The "largest approx KL" here is the largest *minibatch* value in any update, so the base run shows 0.02 where the
lab's per-update mean showed 0.008. The base curve differs from the lab's because the random streams differ with 9
members instead of 30.)

**Reading it.**

- **Early stopping did what it promises:** the largest KL is capped at the target, against single updates of 4–10 nats
  without it, and the entropy stays at 0.450 instead of collapsing to 0.122.
- **It did not make unclipped PPO good.** It ended at 116–131, below both other variants, using only 30% of the
  minibatch steps. Without the clip, the first one or two minibatch steps on high-advantage samples already move the
  policy 0.02 nats, so most of each rollout's information is thrown away. The rest of the update is skipped, not
  redirected.
- **The cost:** wasted data (70% of the planned steps skipped); a new hyperparameter that now sets the step size;
  and a step that is checked only *before* it is taken, so one minibatch step can still overshoot.
- **The point:** the clip shapes each sample's incentive inside the update, while early stopping is an emergency brake on
  the whole update. Practitioners use both. SB3's `target_kl` (default off, VERIFY (as of 2026-12)) is a guard on top of
  the clip, not a replacement for it.

A strong answer also notes 3 seeds and wide bands: "unclipped constant-lr collapses" depends on the seed (one seed ended
at 313).

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Early stopping implemented correctly: KL checked per minibatch, the rest of *this* update skipped, resumed next update | 3 |
| Three variants × 3 seeds at the same budget, from the lab's code or an equivalent single-agent version | 2 |
| Reports curves, KL per update, final entropy and the number of steps actually taken | 2 |
| Interpretation: early stopping bounds KL and protects entropy but does not replace the clip; names the cost | 3 |

**Likely mistakes:**

- Stopping *all* members when any member's KL passes the target (in a batched version), which couples the runs.
- Stopping permanently instead of for the rest of the current update.
- Measuring KL with $-\log\rho$ alone (can be negative per batch) or with $\log\rho$ (wrong sign).
- Comparing at equal minibatch steps instead of equal environment steps.

## Exercise 3 (think)

**Strong answer:** a KL of $10^{-5}$ with clip fraction 0 means the policy is not moving at all; a falling value loss
means the critic is learning, so data collection and the value pipeline work. Check, in this order:

1. **Learning rate actually applied to the actor.** Print the optimizer's parameter groups and the actor's gradient
   norm. A schedule that starts at 0, an actor missing from the optimizer, or a `requires_grad=False` all give exactly
   this picture. (One line: log `grad_norm(actor)` per update.)
2. **Advantages.** Log their mean, std and range before normalization. Tiny or constant advantages give a tiny policy
   gradient. The usual causes: rewards that are all zero or constant (a sparse reward the policy never reaches); the
   advantage computed from returns that are already equal to the critic (`detach` or indexing bug); or no advantage
   normalization with rewards of order $10^{-3}$. Fix by normalizing advantages, scaling rewards, or shaping (carefully,
   H2.4).
3. **Entropy coefficient too large.** If $c_e$ times the entropy gradient dominates the policy loss, the optimum is the
   uniform policy, which matches "entropy flat at maximum". Rerun with $c_e = 0$.
4. **Policy-head initialization and output scale.** A head initialized with gain 0.01 starts near uniform (intended),
   but if the logits are also squashed (a tanh on the output) or the actions are mapped wrongly, the gradient can
   vanish. Check that the logits change between updates.
5. **Sign or detach errors in the loss**, for example `old_logp` computed from the current network *with* gradient, so
   the ratio is always exactly 1 and its gradient cancels. Compare one update against a reference implementation (SB3)
   on the same batch.
6. **The environment.** Do actions affect anything? Step it by hand with fixed actions and confirm that the
   observations and rewards differ.

**Weak answer:** "The learning rate is too low, increase it." This might be right, but it skips the evidence (the
critic learning means the optimizer works for some parameters) and the other causes that produce the same logs. It also
gives no way to tell them apart.

**Rubric (7 pts):**

| Criterion | Points |
|---|---|
| Reads the logs correctly: policy not moving, critic learning, so the problem is the policy gradient's size | 2 |
| At least four distinct causes (lr/optimizer, tiny advantages/reward scale, entropy coefficient, loss bug, environment) | 3 |
| A concrete check for each, in a sensible order (cheapest and most likely first) | 2 |

## Scoring

Total 26 pts. Pass ≥ 70% (19 pts). Topic ids to revisit for each lost criterion: Exercise 1 (a) → H2.2 (GAE) and H1.1
(terminated vs truncated); (b), (c) → H2.2 (the clipped objective, monitoring KL) and A6.4; Exercise 2 → H2.2 (with
PyTorch); Exercise 3 → H2.2 (in practice), H2.1 (variance and the baseline), C3.1 (optimizers).
