# Answer key: H1.2 Dynamic programming: value iteration and policy iteration on a gridworld

Lesson: [`lessons/H/h1_2_dynamic_programming.md`](../../../lessons/H/h1_2_dynamic_programming.md)

## Exercise 1 (by hand)

**Solution.**

(a) $\gamma = 0.5$, $V_0 = (0, 0)$, synchronous sweeps ($Q(A, \textit{jump}) = 5$ always):

| Sweep | $Q(A, \textit{walk})$ | $V(A)$ | $V(B) = 8.9 + 0.5 \times 0.1 \times V_{\text{prev}}(A)$ | Greedy in A |
|---|---|---|---|---|
| 1 | $-1 + 0.5(0.2 \times 0 + 0.8 \times 0) = -1$ | 5 | $8.9 + 0 = 8.9$ | jump |
| 2 | $-1 + 0.5(0.2 \times 5 + 0.8 \times 8.9) = -1 + 0.5 \times 8.12 = 3.06$ | 5 | $8.9 + 0.05 \times 5 = 9.15$ | jump |
| 3 | $-1 + 0.5(0.2 \times 5 + 0.8 \times 9.15) = -1 + 0.5 \times 8.32 = 3.16$ | 5 | $9.15$ | jump |

Jump is greedy after every sweep, and the values stop changing after sweep 3 (sweep 4 would reproduce row 3):
**$V^*(A) = 5$, $V^*(B) = 9.15$**, the same as H1.1 Exercise 1 found by reasoning about the two policies.

(b) Policy iteration from "walk". *Evaluate:* the H1.1 solve, $V = (2.9091, 9.0455)$. *Improve:* $Q(A, \textit{walk}) = -1 +
0.5(0.2 \times 2.9091 + 0.8 \times 9.0455) = 2.9091$ (consistent, as it must be) $< 5$: switch to jump. *Evaluate* jump:
$V(A) = 5$, $V(B) = 8.9 + 0.05 \times 5 = 9.15$. *Improve:* $Q(A, \textit{walk}) = 3.16 < 5$: jump stays. **Two rounds**
(two evaluations; the second improvement step confirms the policy is stable).

(c) The error after $k$ sweeps is at most $\gamma^k$ times the initial error, so we need $\gamma^k < 10^{-6}$, that is
$k > \ln(10^{-6})/\ln\gamma = -13.8155/\ln\gamma$:

- $\gamma = 0.5$: $13.8155/0.6931 = 19.9$, so **20 sweeps**;
- $\gamma = 0.9$: $13.8155/0.1054 = 131.1$, so **132 sweeps**;
- $\gamma = 0.99$: $13.8155/0.01005 = 1{,}374.6$, so **1,375 sweeps**.

Going from 0.9 to 0.99 multiplies the worst-case work by about 10: the bound scales like $1/(1 - \gamma)$ because
$-\ln\gamma \approx 1 - \gamma$ for $\gamma$ near 1. (Real problems with terminal states often converge faster, as the lab's
157 sweeps for $\gamma = 0.99$ show.)

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Three sweeps correct, using the *previous* sweep's values (synchronous) | 3 |
| (a) Greedy action per sweep and $V^* = (5, 9.15)$ | 2 |
| (b) Evaluate–improve–evaluate–improve with the right numbers; stops after two rounds | 3 |
| (c) The inequality $\gamma^k < 10^{-6}$ and the three counts (20, 132, 1,375) | 3 |
| (c) The $1/(1 - \gamma)$ scaling noticed | 1 |

**Likely mistakes:**

- Updating $V(B)$ with the *new* $V(A)$ from the same sweep. That is in-place value iteration (Exercise 2), also
  correct, but it changes the intermediate numbers; say which one you used.
- Forgetting that B can fall back to A, so $V(B)$ changes when $V(A)$ does.
- In (c), using $\log_{10}$ for one log and $\ln$ for the other, or rounding $k$ down (19 sweeps is not enough).

## Exercise 2 (code)

**Solution:** [`h1_2_dynamic_programming_ex2.py`](h1_2_dynamic_programming_ex2.py). In-place value iteration loops over
states in Python and writes `V[s]` immediately, so a state later in the sweep already sees its neighbour's new value.
Real output (run 2026-12):

```text
(a) synchronous versus in-place value iteration (tolerance 1e-8)
    gridworld, slip 0.2, gamma 0.99: synchronous 157 sweeps, in-place 136 sweeps; same policy True; max |V_sync - V_inplace| 2.7e-08
    FrozenLake-v1 slippery, gamma 0.99: synchronous 438 sweeps, in-place 324 sweeps; same policy True; max |V_sync - V_inplace| 8.0e-08
(b) FrozenLake8x8-v1, slippery
    time limit from env.spec: 200 steps
    gamma   0.9:   123 sweeps; success within 200 steps 0.7386, with no limit 0.7488
    gamma  0.99:   516 sweeps; success within 200 steps 0.8630, with no limit 0.8938
    gamma 0.999:  1036 sweeps; success within 200 steps 0.8857, with no limit 1.0000
```

(a) In-place needs 13–26% fewer sweeps and reaches the same policy (values agree to within the tolerance). Each in-place
sweep is slower in Python, though, because it cannot use one vectorized `P @ V`; on a 16-state problem the synchronous
version wins on wall-clock time. In-place pays off when sweeps are expensive and states are ordered so that value flows
along the sweep (for example, sweeping from the goal outwards).

(b) A more patient agent does better on the 8×8 lake: with $\gamma = 0.999$ there is a policy that *never* falls in a hole
(success 1.0 with unlimited time), by walking into walls and waiting for safe slips, but it is slow, so within the
200-step limit it succeeds 88.6% of the time. **Why the ranking can differ between the columns:** $\gamma$ trades speed
against safety. A policy optimized with a large $\gamma$ accepts long detours to avoid risk; if the time limit cuts those
detours off, a faster, riskier policy (smaller $\gamma$) can succeed more often *within the limit*. In this run the
ranking happened to be the same in both columns (0.999 > 0.99 > 0.9), but the gaps shrink a lot under the limit (0.114 →
0.023 between 0.99 and 0.999), which is the effect starting to show; with a shorter limit it could flip. The point for
P11: optimize for the objective you report. The best policy for "success within 200 steps" is not exactly any of these;
finite-horizon value iteration (a time-indexed $V_t$) would compute it.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| In-place VI correct (writes `V[s]` inside the sweep, stopping rule on the largest change) | 3 |
| Sweep counts compared on both problems, same policy checked | 2 |
| FrozenLake8x8 model built from `env.unwrapped.P`, time limit read from `env.spec` | 2 |
| Three $\gamma$ values with both success columns | 1 |
| The speed-versus-safety explanation of why rankings can differ (and an honest note if they did not) | 2 |

**Likely mistakes:**

- Building `R` from the reward of the *state* instead of the *transition*: FrozenLake pays 1 for the transition into G,
  so `R[s, a]` must be $\sum_{s'} p(s' \mid s, a)\, r$ over the listed tuples. A sanity check: every success probability
  must lie in $[0, 1]$, and the non-slippery lake must give exactly 1.0 for a policy that walks to G.
- Hard-coding the time limit as 100 (the 4×4 lake's) for the 8×8 lake.
- Claiming in-place is "faster" from sweep counts alone, without timing.

## Exercise 3 (think)

**Strong answer:** (1) *State size.* The warehouse state is the joint position of every robot, every order's status and
shelf locations: with 50 robots on a 100×100 floor the joint state is astronomically large, and a value table over it
cannot even be stored. Measure the size of the state you actually need; decompose (per-robot policies with reservations),
aggregate states, or use function approximation (H1.4) and simulation-based learning. (2) *Transitions are not known as
probabilities.* The simulator samples outcomes; it does not hand you $p(s' \mid s, a)$. DP needs the probabilities, so you
would have to estimate them from simulator runs (with error) or switch to sample-based methods (Q-learning, policy
gradients) that use the simulator directly. Measure how stochastic the outcomes are and how many samples an estimate
needs. (3) *The simulator is not the warehouse.* The policy will be optimal for the simulator's assumptions (robot speeds,
order arrival rates, failure rates), and DP will exploit any of its errors, because it optimizes exactly. Validate the
simulator against logged operations, test the policy's sensitivity to its parameters, and roll out with a shadow mode or
a small A/B test before switching. A fourth reason worth naming: the objective (throughput, deadlines, energy, safety
constraints) has to be one scalar reward with a $\gamma$, which is itself a design decision to review.

**Weak answer:** "Value iteration is slow, so use deep RL instead." Weak because it names a tool, not the reasons (state
size, unknown transition probabilities, model error), and deep RL trained on the same simulator inherits the same
simulator-versus-reality gap.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| State-space size, with an estimate or argument, and a remedy | 2 |
| Transition probabilities not available from a simulator; estimating them or using sample-based methods | 2 |
| Model error: optimal for the simulator, not the world; how to validate | 3 |
| Something to measure first, stated concretely | 1 |

**Likely mistakes:** assuming "we know the rules" means "we know the probabilities"; forgetting that an exact optimizer
finds and exploits every flaw in the model.

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: Exercise 1 →
[H1.2](../../../lessons/H/h1_2_dynamic_programming.md), [H1.1](../../../lessons/H/h1_1_mdps.md). Exercise 2 →
[H1.2](../../../lessons/H/h1_2_dynamic_programming.md). Exercise 3 → [H1.2](../../../lessons/H/h1_2_dynamic_programming.md),
[H1.3](../../../lessons/H/h1_3_q_learning.md), [H1.4](../../../lessons/H/h1_4_dqn.md).
