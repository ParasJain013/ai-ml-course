# Answer key: H1.3 Q-learning: tabular, epsilon-greedy exploration

Lesson: [`lessons/H/h1_3_q_learning.md`](../../../lessons/H/h1_3_q_learning.md)

## Exercise 1 (by hand)

**Solution.** Start from the table after update 3: $Q(0, 1) = 0.225$, $Q(1, 1) = 0.5$, every other entry 0.

(a) *Update 4*, $(s=1, a=0, r=0, s'=0)$: target $y = 0 + 0.9\max(Q(0, 0), Q(0, 1)) = 0.9 \times 0.225 = 0.2025$; TD error
$0.2025 - 0 = 0.2025$; **$Q(1, 0) \leftarrow 0 + 0.5 \times 0.2025 = 0.10125$**. (Going left from 1 back to 0 is now worth
something, because state 0 is worth something: values leak into every action that leads to a valued state.)

*Update 5*, $(s=0, a=1, r=0, s'=1)$: target $y = 0 + 0.9\max(0.10125, 0.5) = 0.45$; TD error $0.45 - 0.225 = 0.225$;
**$Q(0, 1) \leftarrow 0.225 + 0.5 \times 0.225 = 0.3375$**.

(b) $Q^*(1, 1) = 1$ (reward 1, then terminal) and $Q^*(0, 1) = 0 + 0.9 \times Q^*(1, 1) = $ **0.9**. Repeating the path
"right from 0, then right from 1", each repetition halves $Q(1, 1)$'s error ($1 - Q \to 0.5(1 - Q)$), and $Q(0, 1)$ chases
$0.9\,Q(1, 1)$, which is itself still moving. Iterating the two updates from the table above, $Q(0, 1)$ first gets within
0.01 of 0.9 after **9 repetitions** (0.8908, with $Q(1, 1) = 0.9990$). Any answer of about 8–10 with the reasoning "the
error roughly halves per repetition but the second entry lags the first" gets full marks; one that assumes the target
for $Q(0, 1)$ is already 0.9 from the start (giving about 6) loses a point.

(c) $\epsilon = 0.2$, 6 actions: greedy $1 - 0.2 + 0.2/6 = $ **0.8333**; each specific other action $0.2/6 = $ **0.0333**.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Update 4: target 0.2025 from $\max Q(0, \cdot)$, $Q(1, 0) = 0.10125$ | 2 |
| (a) Update 5: target uses $\max(0.10125, 0.5)$, $Q(0, 1) = 0.3375$ | 2 |
| (b) $Q^* = 0.9$ with the reasoning | 2 |
| (b) Repetition count with the "lagging target" argument | 2 |
| (c) 0.8333 and 0.0333 | 2 |

**Likely mistakes:**

- Using $Q(s', a)$ (the same action) instead of $\max_{a'} Q(s', a')$ in the target.
- Starting from an all-zero table instead of the table after update 3.
- In (c), giving $1 - \epsilon = 0.8$ for the greedy action (forgetting the random branch can also pick it).

## Exercise 2 (code)

**Solution:** [`h1_3_q_learning_ex2.py`](h1_3_q_learning_ex2.py): `train(seed)` runs Q-learning and calls `evaluate`
every 250 episodes on a *separate* environment instance with seeds disjoint from training; after training, each seed's
policy is scored on 1,000 more held-out episodes. The plot is saved to `outputs/h1_3_ex2/harness_curves.png`. Real output
(run 2026-12):

```text
zero init, eps 0            : final greedy success over 1,000 held-out episodes per seed 0.285 0.019 0.050 0.244 0.053 (mean 0.130 +/- 0.111)
optimistic init 1.0, eps 0  : final greedy success over 1,000 held-out episodes per seed 0.722 0.742 0.769 0.742 0.744 (mean 0.744 +/- 0.015)
zero init, eps 1 -> 0.05    : final greedy success over 1,000 held-out episodes per seed 0.722 0.732 0.771 0.655 0.744 (mean 0.725 +/- 0.039)
ceiling 0.740; plot saved to outputs/h1_3_ex2/harness_curves.png
```

**Why optimism explores:** every entry starts at 1.0, the largest possible return, so every untried action looks as
good as anything can be. When the agent tries an action, its estimate falls toward the truth (below 1), so the greedy
choice moves on to an action it has not tried yet. Exploration happens because the agent is repeatedly *disappointed*,
with no random actions at all, and it stops on its own once the estimates are accurate. Here it matches the ceiling
(0.744 against 0.740: the held-out estimate over 1,000 episodes has a ±0.03 interval, so "above the ceiling" is noise)
with the smallest spread across seeds. Zero init with $\epsilon = 0$ locks in early (0.02–0.29). Optimism works when the
reward scale is known and the problem is small; with function approximation (H1.4) the network does not keep an
optimistic value for every unseen state, so it is not a replacement for epsilon there.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| `train(seed)` and `evaluate(Q, n, seed)` separate; exploration off; evaluation seeds disjoint from training | 3 |
| At least 5 seeds, mean ± spread plot with the H1.2 ceiling line, labelled axes | 3 |
| Optimistic init implemented (initial value ≥ the largest possible return) with $\epsilon = 0$ | 2 |
| Three configurations compared with numbers | 2 |
| The "disappointment" explanation of why optimism explores, and one limit of it | 2 |

**Likely mistakes:**

- Evaluating with the training environment mid-episode, or with epsilon still on: the curve then measures behaviour,
  not the learned policy.
- Reusing the same evaluation seeds every time *and* reporting "above the ceiling" as a win: an estimate from 100
  episodes is ±0.09.
- Optimistic init at 0.1 (below the true values of good states): it does not explore, because tried actions can look
  *better* than untried ones.
- Plotting one seed.

## Exercise 3 (think)

**Strong answer:** With $\epsilon = 0.1$ forever, 10% of visitors get a uniformly random discount level, including the
most expensive one, so the deployed system permanently earns less than its greedy policy would (the lab's
training-versus-greedy gap: 0.40 against 0.73 success with $\epsilon = 0.1$ on FrozenLake). What it buys is continued data on
every action, which matters if customer behaviour drifts. Because exploration continues *in production*, what matters
is the value of the policy actually running, exploration included, which is what SARSA (on-policy) learns; Q-learning
would rank actions by the value of a greedy policy that is never deployed, like the CliffWalking agent that plans the
edge path but falls off it while exploring. Better still, explore less wastefully: decay $\epsilon$, restrict exploration to
plausible actions, or explore in proportion to uncertainty. Before switching traffic to a new Q-table: estimate its
value off-policy from logs (importance weighting with the logged action probabilities, which epsilon-greedy makes
available because every action has probability at least $\epsilon/5$), then run it on a small random share of traffic
against the current policy as an A/B test with a pre-registered metric (margin per visitor, not click rate) and a
guardrail on discount cost, and ramp up only if the confidence interval excludes harm. One more caution: (segment,
page) is probably not Markov for a returning visitor who has seen discounts before.

**Weak answer:** "Exploration is good because the model keeps learning; use Q-learning because it finds the optimal
policy; test it offline on last month's data." Weak because it ignores the cost of the 10% random actions, picks the
method whose values do not describe the deployed (exploring) policy, and "test offline on last month" ignores that the
logs only show the outcomes of the old policy's actions.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Cost of permanent exploration, with the training-versus-greedy gap | 2 |
| SARSA (on-policy) when exploration continues in deployment, with the CliffWalking reasoning | 2 |
| Safe evaluation: off-policy estimate from logged probabilities, then a small A/B test with a business metric and guardrails | 3 |
| One more concrete point (smarter exploration, non-Markov state, drift) | 1 |

**Likely mistakes:** treating the greedy evaluation number as what production earns while epsilon is still on; proposing
a full switch without a ramp-up; measuring clicks instead of margin.

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: Exercise 1 →
[H1.3](../../../lessons/H/h1_3_q_learning.md). Exercise 2 → [H1.3](../../../lessons/H/h1_3_q_learning.md),
[A6.2](../../../lessons/A/a6_2_confidence_intervals_bootstrap.md), [B1.1](../../../lessons/B/b1_1_ml_workflow.md).
Exercise 3 → [H1.3](../../../lessons/H/h1_3_q_learning.md), [A6.3b](../../../lessons/A/a6_3b_multiple_comparisons_ab_tests.md).
