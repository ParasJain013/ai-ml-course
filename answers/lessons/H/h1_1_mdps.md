# Answer key: H1.1 MDPs: states, actions, rewards, returns, value functions, the Bellman equations

Lesson: [`lessons/H/h1_1_mdps.md`](../../../lessons/H/h1_1_mdps.md)

## Exercise 1 (by hand)

**Solution.**

(a) With $\gamma = 0.5$ and the "always walk" policy, over the non-terminal states (A, B):

$$\mathbf{I} - 0.5\,\mathbf{P}^\pi = \begin{pmatrix} 1 - 0.5 \times 0.2 & -0.5 \times 0.8 \\ -0.5 \times 0.1 & 1 \end{pmatrix} = \begin{pmatrix} 0.9 & -0.4 \\ -0.05 & 1 \end{pmatrix}, \qquad \mathbf{r}^\pi = \begin{pmatrix} -1 \\ 8.9 \end{pmatrix}.$$

Row B: $V(B) = 8.9 + 0.05\,V(A)$. Row A: $0.9\,V(A) - 0.4(8.9 + 0.05\,V(A)) = -1$, so $0.9\,V(A) - 3.56 - 0.02\,V(A) = -1$,
$0.88\,V(A) = 2.56$, **$V^{\textit{walk}}(A) = 2.9091$**, **$V^{\textit{walk}}(B) = 8.9 + 0.05 \times 2.9091 = 9.0455$**. (The lab prints
the same numbers.)

Since $2.9091 < 5 = Q(A, \textit{jump})$, walking forever is worse than jumping: **jump is optimal in A**. With jump chosen in
A, $V^*(A) = 5$, and B (one action) has $V^*(B) = 8.9 + 0.5 \times 0.1 \times V^*(A) = 8.9 + 0.25 = $ **9.15**.

Check the optimality equation. In A: $Q^*(A, \textit{walk}) = -1 + 0.5(0.2 \times 5 + 0.8 \times 9.15) = -1 + 0.5 \times 8.32 = 3.16$, and
$\max(3.16, 5) = 5 = V^*(A)$ ✓. In B: $8.9 + 0.5 \times 0.1 \times 5 = 9.15 = V^*(B)$ ✓.

Note that $Q^*(A, \textit{walk}) = 3.16$ is *not* the 2.9091 from the solve: $Q^*$ means "walk once, then act optimally" (jump
if you are back in A), while 2.9091 is "walk forever".

(b) At the indifference point $V^*(A) = 5$ and $Q^*(A, \textit{walk}) = 5$. With $V^*(B) = 8.9 + 0.1\gamma \times 5 = 8.9 + 0.5\gamma$:

$$-1 + \gamma\big(0.2 \times 5 + 0.8(8.9 + 0.5\gamma)\big) = 5 \;\Rightarrow\; -1 + \gamma + 7.12\gamma + 0.4\gamma^2 = 5 \;\Rightarrow\; 0.4\gamma^2 + 8.12\gamma - 6 = 0.$$

$\gamma = \dfrac{-8.12 + \sqrt{8.12^2 + 4 \times 0.4 \times 6}}{2 \times 0.4} = \dfrac{-8.12 + \sqrt{75.5344}}{0.8} = \dfrac{-8.12 + 8.6911}{0.8} =$
**0.7138**. Above it walking is optimal, below it jumping. (Solving $V^{\textit{walk}}(A) = 5$ directly, with
$V^{\textit{walk}}(A) = (7.12\gamma - 1)/(1 - 0.2\gamma - 0.08\gamma^2)$, gives the same quadratic: at the crossing point both
descriptions agree. Plugging $\gamma = 0.7138$ into the linear solve gives $V(A) = 5.0000$.)

(c) $G_0 = \sum_{k \ge 0} \gamma^k = 1/(1 - \gamma)$: **10** for $\gamma = 0.9$, **100** for $\gamma = 0.99$. With $\gamma = 1$ the sum
$1 + 1 + 1 + \dots$ diverges: every policy that keeps the episode going has infinite return, so values cannot rank them
and the Bellman equations have no finite solution ($\mathbf{I} - \mathbf{P}^\pi$ is singular for a policy that never ends).

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Correct $\mathbf{I} - \gamma\mathbf{P}^\pi$ and $\mathbf{r}^\pi$ (row B summing to 0.1, T left out) | 2 |
| (a) $V^{\textit{walk}} = (2.9091, 9.0455)$ by substitution | 2 |
| (a) Jump optimal; $V^* = (5, 9.15)$; optimality checked in both states | 3 |
| (b) Correct quadratic and $\gamma \approx 0.714$ | 3 |
| (c) 10, 100, and why $\gamma = 1$ fails | 2 |

**Likely mistakes:**

- Keeping T as a third unknown with a row of zeros and a 1 on the diagonal is fine; putting T's *reward* into $\mathbf{P}^\pi$
  or forgetting that B's expected reward mixes $+10$ and $-1$ (using 10 instead of 8.9) is not.
- Reusing $V^{\textit{walk}}(B) = 9.0455$ as $V^*(B)$ after deciding to jump. Once the policy in A changes, B's value changes
  too, because B can fall back to A.
- In (b), setting $V^{\textit{walk}}(A) = 5$ but solving with $\gamma = 0.9$'s matrix: $\gamma$ is the unknown in every entry.
- Writing $\gamma^k$ starting from $k = 1$ in (c), which gives $\gamma/(1 - \gamma)$ (9 instead of 10).

## Exercise 2 (code)

**Solution:** [`h1_1_mdps_ex2.py`](h1_1_mdps_ex2.py). `q_from_v` is one line, `R + gamma * P @ V`, with shapes
`(S, A) + (S, A, S) @ (S,) -> (S, A)`. The policy array has a 1 in column 2 (right) unless the cell to the right is a wall
or the edge, then in column 1 (down). Real output (run 2026-12):

```text
(a) Q shape (16, 4); sum_a pi(a|s) Q(s, a) = V(s) on all 12 live states: OK
    Q(start, .) = [-0.0473, -0.0351, -0.084, -0.0542], V(start) = -0.0552
(b) policy: >>>v | v#>v | v#Pv | >>>G
    slip 0.0: V(start) exact = 0.5905
    slip 0.2: V(start) exact = 0.3816
    slip 0.5: V(start) exact = 0.0320
(c) slip 0.0: MC 0.5905 +/- 0.0000; exact 0.5905; inside: True
(c) slip 0.2: MC 0.3806 +/- 0.0161; exact 0.3816; inside: True
(c) slip 0.5: MC 0.0298 +/- 0.0177; exact 0.0320; inside: True
```

With slip 0 the policy walks right along the top row and down the right column, 6 moves, so $V = 0.9^5 = 0.5905$. Slip
0.2 costs a third of that (sideways slips into the pit from cells 11 and 14, and wasted steps), and slip 0.5 nearly all of
it. **Why the slip-0 interval has zero width:** with no slip and a deterministic policy, every episode is the same 6-step
path with the same return, so the sample standard deviation is 0 and Monte Carlo is exact after one episode. Randomness
in the returns, not the number of episodes alone, is what makes Monte Carlo expensive.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| `q_from_v` correct, shapes stated, and the $\sum_a \pi Q = V$ check passes on live states | 3 |
| Policy built correctly as a `(16, 4)` array (wall and edge handling) | 2 |
| Exact values for the three slips | 2 |
| Monte Carlo with a correct 95% CI (standard error = std / √n), exact value inside | 2 |
| Zero-width interval explained (deterministic returns) | 1 |

**Likely mistakes:**

- Checking $\sum_a \pi Q = V$ on wall or terminal states, where `R` and `P` are zero and the check is vacuous, or
  including them and getting confused by the walls' value 0.
- Writing `P @ V` as `V @ P` (shape error, or a silent wrong answer if the shapes happen to line up).
- Using `np.std` without `ddof=1` (a negligible difference here) or forgetting the √n (an interval 45 times too wide).
- Rolling out Monte Carlo episodes with the random policy instead of the fixed one.

## Exercise 3 (think)

**Strong answer:** *State:* the driver's current zone, time of day and day of week, the driver's recent acceptance rate
and hours online, current demand and supply in the zone, and whether a bonus was shown recently and how the driver
responded; the tempting omission is the driver's recent history with bonuses, without which the next state depends on
the past (a driver who just got three bonuses reacts differently), so the state is not Markov. *Actions:* show no bonus,
or one of a few bonus sizes. *Reward:* completed trips' margin minus the bonus paid, possibly with a term for rider wait
time; not acceptance alone, which pays for bonuses that buy nothing. *Episode:* a driver's shift (ends when they go
offline; a fixed cut-off at midnight would be a truncation, not a termination). *$\gamma$:* how much the platform values
tomorrow's behaviour against today's margin; within a shift close to 1, across days it encodes the long-term effect of
training drivers to wait for bonuses. *Feedback loop:* a policy that shows many bonuses teaches drivers to wait for them,
so logged data from that policy describe drivers shaped by it; a new policy changes who is online and when, so its
outcomes are not in the log. Evaluating it on logged data needs off-policy evaluation (importance weighting by the
ratio of the new and old policies' action probabilities, which needs the old policy's probabilities logged and fails
when the new policy does things the old one never did) or an online experiment, unlike a classifier whose test labels do
not depend on its predictions.

**Weak answer:** "State = location, action = bonus or not, reward = acceptance. Train Q-learning on the logs and check
accuracy on a held-out month." Weak because acceptance is the wrong reward (it ignores cost), the state omits history so
it is not Markov, and a held-out month of logs does not contain the outcomes of actions the new policy would take: the
data were produced by the old policy.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| A state with the variables that matter, and one named omission that breaks the Markov property, with why | 2 |
| Actions, a reward that includes the cost, and episode end with termination versus truncation distinguished | 2 |
| A meaning for $\gamma$ in this business | 1 |
| The feedback loop named, and why logged data cannot evaluate a new policy as a test set evaluates a classifier (and what to do instead) | 3 |

**Likely mistakes:** treating the problem as supervised ("predict acceptance") and calling it RL; a reward with no cost
term; ignoring that the log only contains the old policy's actions.

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: Exercise 1 (a), (b) →
[H1.1](../../../lessons/H/h1_1_mdps.md), [A2.3](../../../lessons/A/a2_3_linear_systems_rank.md); (c) →
[H1.1](../../../lessons/H/h1_1_mdps.md). Exercise 2 → [H1.1](../../../lessons/H/h1_1_mdps.md),
[A5.4](../../../lessons/A/a5_4_lln_clt_monte_carlo.md), [A6.2](../../../lessons/A/a6_2_confidence_intervals_bootstrap.md).
Exercise 3 → [H1.1](../../../lessons/H/h1_1_mdps.md), [B1.1](../../../lessons/B/b1_1_ml_workflow.md).
