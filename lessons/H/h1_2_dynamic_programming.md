# H1.2 Dynamic programming: value iteration and policy iteration on a gridworld

**Core** · Part H, week H1 (course week 32) · ~2 h · Lab:
[`labs/H/h1_2_dynamic_programming.py`](../../labs/H/h1_2_dynamic_programming.py)

## Why it matters

When you know the rules of the world, the transition probabilities $p(s' \mid s, a)$ and the rewards, you do not need to
learn anything from trial and error: you can *compute* the best policy. That is **dynamic programming** (DP) in the RL
sense, and its two algorithms, value iteration and policy iteration, are the foundation every learning method in this
part approximates. Q-learning (H1.3) is value iteration run on samples instead of the model; DQN (H1.4) is that with a
neural network; actor–critic (H2.2) is policy iteration with both halves done approximately. DP also gives you
something learning methods never do: the exact optimum, which is the ceiling you measure H1.3's agent against. And
"implement value iteration on a grid" is a standard ML coding-interview question (L3.1).

## Prerequisite check

- Can you write the Bellman expectation and optimality equations, and say which one is linear? If not, revisit
  [H1.1](h1_1_mdps.md).
- Can you evaluate a fixed policy with one call to `np.linalg.solve`, and say what `P^pi` and `R^pi` are? If not,
  revisit [H1.1](h1_1_mdps.md) and [A2.3](../A/a2_3_linear_systems_rank.md).
- Can you explain why an iteration $x_{k+1} = f(x_k)$ converges if each step shrinks the distance to the answer by a fixed
  factor below 1? If not, revisit the step-size discussion in [A4.4](../A/a4_4_gradient_descent.md).
- Can you sum a geometric series $1 + \gamma + \gamma^2 + \dots$? If not, revisit the return in [H1.1](h1_1_mdps.md).

## Intuition

**Planning, not learning.** In this lesson the agent is handed the whole MDP: the arrays `P` and `R` from H1.1. It never
takes a step in the environment. It plans, the way a route planner computes directions from a map without driving.
Learning from experience (H1.3) is what you do when there is no map.

**Value iteration: let value flow backwards from the goal.** Start with every value at 0. In one *sweep*, update every
state with the Bellman optimality equation, using the current (wrong) values of its neighbours:

$$V(s) \leftarrow \max_a \Big[R(s, a) + \gamma \sum_{s'} p(s' \mid s, a)\, V(s')\Big].$$

After sweep 1, only the cells next to the goal know anything: stepping into the goal pays. After sweep 2, the cells two
steps away learn that they are next to a good cell. Each sweep, value spreads one step further out, like a wave from
the goal (the key plot shows it). Once nothing changes any more, every state's value is consistent with its neighbours',
which is exactly what the Bellman optimality equation demands, and acting greedily on those values is optimal.

**Policy iteration: guess a policy, judge it, improve it.** Start with any policy, for example "always go left".
*Evaluate* it exactly (the H1.1 linear solve). Then *improve* it: in every state, switch to the action that looks best
one step ahead given those values. Evaluate the new policy, improve again, and stop when the policy no longer changes.
It usually takes only a handful of rounds, because each improvement uses the full consequences of the current policy.

**Why "dynamic programming".** It is the same idea as in algorithms courses: a big problem (the best plan from here to
the end) is solved by reusing the answers to smaller ones (the best plan from each next state), stored in a table
($V$) instead of recomputed.

> **Bridge:** value iteration is Bellman–Ford, the shortest-path algorithm behind distance-vector routing protocols: every
> node repeatedly sets its distance to "cost of the edge + the neighbour's distance", minimized over neighbours, and
> distances settle after at most (number of nodes − 1) rounds. With deterministic moves and a reward of −1 per step, value
> iteration computes exactly the shortest distances to the goal (the lab checks it against breadth-first search).
> **Where it breaks:** once moves are random, there is no single path to minimize. The agent maximizes an *expected*
> return over all the ways a move can go wrong, which is why, next to the pit, the optimal action can be to walk *into a
> wall*.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $V_k$ | the value estimate after sweep $k$ ($V_0 = \mathbf{0}$) | $(\lvert\mathcal{S}\rvert,)$ |
| $\mathcal{T}^\pi$ | the Bellman expectation operator: $(\mathcal{T}^\pi V)(s) = \sum_a \pi(a \mid s)[R(s, a) + \gamma\sum_{s'} p(s' \mid s, a) V(s')]$ | maps $(\lvert\mathcal{S}\rvert,)$ to $(\lvert\mathcal{S}\rvert,)$ |
| $\mathcal{T}^*$ | the Bellman optimality operator: $(\mathcal{T}^* V)(s) = \max_a [R(s, a) + \gamma\sum_{s'} p(s' \mid s, a) V(s')]$ | maps $(\lvert\mathcal{S}\rvert,)$ to $(\lvert\mathcal{S}\rvert,)$ |
| $\lVert V - U \rVert_\infty$ | the largest absolute difference over states, $\max_s \lvert V(s) - U(s)\rvert$ | scalar |
| $Q_V(s, a)$ | one-step lookahead from $V$: $R(s, a) + \gamma\sum_{s'} p(s' \mid s, a) V(s')$ | $(\lvert\mathcal{S}\rvert, \lvert\mathcal{A}\rvert)$; in code `R + gamma * P @ V` |
| $\pi_k$ | the policy at round $k$ of policy iteration | $(\lvert\mathcal{S}\rvert,)$ of action indices |

Everything else ($p$, $R$, $\gamma$, $\pi$, $V^\pi$, $V^*$, $Q^*$) is as in H1.1. An **operator** here is just a function
that takes a whole value vector and returns a new one; writing the Bellman equations as $V^\pi = \mathcal{T}^\pi V^\pi$ and
$V^* = \mathcal{T}^* V^*$ says "the true values are the vectors these functions leave unchanged" (their **fixed points**).

**The one-step lookahead in code.** `P` has shape `(|S|, |A|, |S|)` and `V` has shape `(|S|,)`; `P @ V` sums over the last
axis and gives `(|S|, |A|)`, the expected next value for every state and action. (NumPy treats the leading axes of a 3-D
array as a batch: `(P @ V)[s, a]` is `P[s, a] @ V` $= \sum_{s'} p(s' \mid s, a)\,V(s')$, one dot product per state–action
pair.) So the whole table $Q_V$ is one line:
`Q = R + gamma * P @ V`. Value iteration is `V = Q.max(axis=1)` in a loop; the greedy policy is `Q.argmax(axis=1)`.

**Iterative policy evaluation.** Instead of solving $(\mathbf{I} - \gamma\mathbf{P}^\pi)\mathbf{v} = \mathbf{r}^\pi$, repeat
$V_{k+1} = \mathcal{T}^\pi V_k = \mathbf{r}^\pi + \gamma\mathbf{P}^\pi V_k$ from $V_0 = \mathbf{0}$ until the largest change is
tiny. Each sweep costs one matrix–vector product, $O(|\mathcal{S}|^2)$, instead of the solve's $O(|\mathcal{S}|^3)$, and it
never needs the matrix written out (only a way to compute the next-state average), which is why it scales to models too
big to factor.

**Why the iterations converge: contraction.** Take any two value vectors $V$ and $U$. For one state $s$ and a fixed
policy,

$$(\mathcal{T}^\pi V)(s) - (\mathcal{T}^\pi U)(s) = \gamma \sum_{s'} P^\pi(s, s')\,\big(V(s') - U(s')\big).$$

The rewards cancel (they are the same in both). The right side is $\gamma$ times a weighted average of the differences
(the weights $P^\pi(s, \cdot)$ are non-negative and sum to at most 1), and a weighted average is never larger in size than
the largest term, so

$$\big|(\mathcal{T}^\pi V)(s) - (\mathcal{T}^\pi U)(s)\big| \le \gamma\, \lVert V - U \rVert_\infty \quad\text{for every } s, \qquad\text{so}\qquad \lVert \mathcal{T}^\pi V - \mathcal{T}^\pi U \rVert_\infty \le \gamma\, \lVert V - U \rVert_\infty.$$

Applying the update brings any two vectors at least a factor $\gamma$ closer. Now let $U = V^\pi$, which the update leaves
unchanged: $\lVert V_{k+1} - V^\pi\rVert_\infty \le \gamma\lVert V_k - V^\pi\rVert_\infty$, so after $k$ sweeps the error is at most
$\gamma^k$ times the starting error. With $\gamma = 0.99$ that needs about $\ln(10^{-8})/\ln(0.99) \approx 1{,}833$ sweeps in the
worst case to shrink an error by $10^8$; in the lab the episodes end quickly, so far fewer are needed.

The same holds for $\mathcal{T}^*$, with one extra fact: *the max of two lists differs by no more than their largest
item-by-item difference*, $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$. (Say $f$'s max is at $a_1$. Then
$\max f - \max g = f(a_1) - \max g \le f(a_1) - g(a_1) \le \max_a |f(a) - g(a)|$; swap the roles for the other direction.)
Apply it with $f(a) = Q_V(s, a)$ and $g(a) = Q_U(s, a)$, whose difference is $\gamma\sum_{s'} p(s' \mid s, a)(V(s') - U(s'))$,
at most $\gamma\lVert V - U \rVert_\infty$ in size for every $a$. So value iteration also shrinks its error by at least $\gamma$
per sweep and converges to the unique fixed point $V^*$ from any start. (This is the **contraction mapping** argument; the
general theorem is Banach's fixed-point theorem, which you do not need beyond this.)

**Value iteration** is therefore: $V_{k+1} = \mathcal{T}^* V_k$ until $\lVert V_{k+1} - V_k\rVert_\infty < \text{tol}$, then return the
greedy policy $\pi(s) = \arg\max_a Q_{V}(s, a)$.

**How far off you are when you stop.** Say the last sweep changed no value by more than $\delta$ (below tol). The
contraction means the next sweep changes values by at most $\gamma\delta$, the one after by at most $\gamma^2\delta$, and so
on, and $V^*$ is where all those future changes add up to. So the distance still to go is at most
$\gamma\delta + \gamma^2\delta + \dots = \delta\,\gamma/(1 - \gamma)$ (the geometric series from H1.1). With
$\gamma = 0.99$ that factor is 99: a change below $10^{-8}$ guarantees an error below about $10^{-6}$.

**Policy improvement.** Given $V^\pi$, define the greedy policy $\pi'(s) = \arg\max_a Q^\pi(s, a)$. In every state,
$Q^\pi(s, \pi'(s)) \ge Q^\pi(s, \pi(s)) = V^\pi(s)$ for a deterministic $\pi$: taking the greedy action *once* and then
following $\pi$ is at least as good as following $\pi$ throughout. Doing the same at the next step, and the next, and so
on, only adds more such improvements. Written out for one step, with $s'$ the state reached by acting with $\pi'$:
$V^\pi(s) \le Q^\pi(s, \pi'(s)) = \mathbb{E}[r + \gamma V^\pi(s')] \le \mathbb{E}[r + \gamma\, Q^\pi(s', \pi'(s'))]$, and the
last expression is "follow $\pi'$ for two steps, then $\pi$". Unrolling forever turns the right side into "follow $\pi'$
always", which is $V^{\pi'}(s)$. So $V^{\pi'}(s) \ge V^\pi(s)$ in every state (the **policy improvement theorem**,
Sutton and Barto §4.2). If the greedy policy equals $\pi$, then $V^\pi$ satisfies the optimality equation and $\pi$ is
optimal.

**Policy iteration** alternates the two: $\pi_0$ arbitrary; evaluate $V^{\pi_k}$ exactly; $\pi_{k+1} = $ greedy on $V^{\pi_k}$;
stop when $\pi_{k+1} = \pi_k$. Each policy is at least as good as the one before, and there are only $|\mathcal{A}|^{|\mathcal{S}|}$
deterministic policies, so it stops after finitely many rounds, in practice a handful. One detail: when two actions tie,
keep the current one, or the policy can flip between equally good actions forever.

**Which to use.** A policy-iteration round costs a linear solve, $O(|\mathcal{S}|^3)$, but few rounds are needed. A
value-iteration sweep costs $O(|\mathcal{S}|^2|\mathcal{A}|)$, but many sweeps are needed when $\gamma$ is close to 1.
In between is *modified policy iteration*: evaluate with a few sweeps instead of an exact solve. The general pattern,
"make the values a bit more consistent with the policy, make the policy a bit greedier with respect to the values,
repeat", is called **generalized policy iteration**, and it is the skeleton of almost every RL algorithm.

**The limits of DP.** It needs the model ($p$ and $R$), and it touches every state on every sweep. A grid with 16 cells
is nothing; a robot's continuous joint angles or a Go board ($\sim 10^{170}$ states) is impossible. Those two limits,
an unknown model and too many states, are what H1.3 (learn from samples) and H1.4 (generalize with a network) remove.

## Worked example by hand

**Value iteration on the 3-state MDP of H1.1** ($\gamma = 0.9$; A has *walk* and *jump*, B has one action). Start with
$V_0 = (0, 0)$. Each sweep uses only the previous sweep's values (a *synchronous* update):

*Sweep 1.* $Q(A, \textit{walk}) = -1 + 0.9(0.2 \times 0 + 0.8 \times 0) = -1$; $Q(A, \textit{jump}) = 5$; so $V_1(A) = 5$.
$V_1(B) = 8.9 + 0.9(0.1 \times 0) = 8.9$.

*Sweep 2.* $Q(A, \textit{walk}) = -1 + 0.9(0.2 \times 5 + 0.8 \times 8.9) = -1 + 0.9 \times 8.12 = 6.308$; the max with 5 is
$V_2(A) = 6.308$. $V_2(B) = 8.9 + 0.09 \times 5 = 9.35$.

*Sweep 3.* $Q(A, \textit{walk}) = -1 + 0.9(0.2 \times 6.308 + 0.8 \times 9.35) = -1 + 0.9 \times 8.7416 = 6.8674$;
$V_3(B) = 8.9 + 0.09 \times 6.308 = 9.4677$.

After sweep 1 the agent thought jumping was best (it had not yet "seen" the +10 behind B); from sweep 2 on, walking
wins. The error to $V^* = (7.1610, 9.5445)$ shrinks by a factor between 0.23 and 0.40 per sweep, always below
$\gamma = 0.9$.

**Policy iteration on the same MDP**, starting from "jump in A". *Evaluate:* $V(A) = 5$ (jump ends the episode),
$V(B) = 8.9 + 0.09 \times 5 = 9.35$. *Improve:* $Q(A, \textit{walk}) = -1 + 0.9(0.2 \times 5 + 0.8 \times 9.35) =
-1 + 0.9 \times 8.48 = 6.632 > 5$, so switch to walk. *Evaluate* walk: $(7.1610, 9.5445)$ (H1.1's solve). *Improve:*
$7.1610 > 5$, walk stays. The policy did not change: stop. Two rounds, against many sweeps for value iteration.

```text
== worked example by hand ==
sweep 1: Q(A, walk) = -1.0000, Q(A, jump) = 5.0000, V = (5.0000, 8.9000); max error 2.1610, ratio to previous 0.226
sweep 2: Q(A, walk) = 6.3080, Q(A, jump) = 5.0000, V = (6.3080, 9.3500); max error 0.8530, ratio to previous 0.395
sweep 3: Q(A, walk) = 6.8674, Q(A, jump) = 5.0000, V = (6.8674, 9.4677); max error 0.2936, ratio to previous 0.344
sweep 4: Q(A, walk) = 7.0529, Q(A, jump) = 5.0000, V = (7.0529, 9.5181); max error 0.1081, ratio to previous 0.368
sweep 5: Q(A, walk) = 7.1225, Q(A, jump) = 5.0000, V = (7.1225, 9.5348); max error 0.0385, ratio to previous 0.356
V* = (7.1610, 9.5445); every ratio is at most gamma = 0.9
policy iteration 1: policy in A = jump, V = (5.0000, 9.3500), Q(A, walk) = 6.6320, Q(A, jump) = 5.0000 -> greedy: walk
policy iteration 2: policy in A = walk, V = (7.1610, 9.5445), Q(A, walk) = 7.1610, Q(A, jump) = 5.0000 -> greedy: walk
policy stable: stop
```

## Key plot

![Four 4 by 4 grids showing value iteration on the gridworld with slip 0.2 and gamma 0.99. After sweep 1 only the two cells next to the goal have a value, 0.70, with arrows into the goal. After sweep 3 values up to 0.78 reach three cells away along the right column and the bottom row. After sweep 6 every cell has a value between 0.27 at the start and 0.81. At convergence, after sweep 157, all values are between 0.85 and 0.91; the cell right of the pit points right into the wall and the cell left of the goal points down into the wall](img/h1_2_value_iteration_sweeps.png)

Value spreads from the goal one step per sweep: after sweep 1 only the goal's neighbours know about it, after sweep 6
every cell does, and the rest of the 157 sweeps refine the numbers. Watch the cell to the right of the pit: after sweep
1 its arrow points down, into the goal; once the values settle it points *right*, into the wall. With slip, "down" risks
a sideways slip into the pit, while "right" bumps the wall 80% of the time and slips into the goal 10% of the time,
never into the pit. With $\gamma = 0.99$, waiting a few extra steps costs almost nothing, so the safe action wins.

## From scratch in NumPy

**Iterative policy evaluation** matches H1.1's linear solve for the random policy (now with $\gamma = 0.99$, so the random
walker's value is lower: the pit gets more chances). The difference of $2.4 \times 10^{-7}$ is what is left when the
largest change per sweep falls below $10^{-8}$: by the stopping bound in the math section, the remaining error is at most
$10^{-8}\gamma/(1 - \gamma) \approx 10^{-6}$.

```text
== the gridworld and policy evaluation by iteration ==
slip 0.2, gamma 0.99: random policy evaluated by iteration in 349 sweeps; max |V_iter - V_solve| = 2.4e-07
V^random(start): iterative -0.278855, linear solve -0.278855
```

**Policy iteration** from "always left". Each line shows the policy being evaluated and how many actions the
improvement step changed:

```python
V = evaluate_policy_exact(P, R, one_hot(policy), gamma)
new_policy, Q = greedy(P, R, V, gamma)          # Q = R + gamma * P @ V; argmax over actions
keep = Q[np.arange(len(policy)), policy] >= Q.max(axis=1) - 1e-12
new_policy = np.where(keep, policy, new_policy)  # ties: keep the old action, so PI cannot cycle
```

```text
== policy iteration ==
iteration 1: V(start) = +0.000000, actions changed  6, policy <<<< | <#<< | <#P< | <<<G
iteration 2: V(start) = +0.000000, actions changed  2, policy <<^^ | <#^^ | <#Pv | <<>G
iteration 3: V(start) = +0.000000, actions changed  6, policy <<^^ | <#^v | <#Pv | <>>G
iteration 4: V(start) = +0.520190, actions changed  6, policy <<vv | <#>v | <#P> | >>vG
iteration 5: V(start) = +0.850993, actions changed  0, policy v>>v | v#^v | v#P> | >>vG
```

(Each policy prints as four rows of the grid separated by `|`: arrows for live cells, `#` walls, `P` pit, `G` goal.) The
first three policies keep the start cell pushing left into the edge, so the agent never leaves it and its value is 0.
Meanwhile, improvement spreads from the goal backwards, exactly as in value iteration, until in round 4 the start cell is
reached. Five rounds in total, each one an exact solve.

**Value iteration**, with the error to $V^*$ printed after selected sweeps. The ratio between consecutive errors is the
measured contraction factor:

```text
== value iteration ==
value iteration converged in 157 sweeps; V*(start) = 0.850993
  after sweep   1: max |V_k - V*| = 8.96e-01, ratio to sweep 0: 0.9875
  after sweep   2: max |V_k - V*| = 8.83e-01, ratio to sweep 1: 0.9860
  after sweep   5: max |V_k - V*| = 8.51e-01, ratio to sweep 4: 0.9879
  after sweep  10: max |V_k - V*| = 1.48e-01, ratio to sweep 9: 0.8064
  after sweep  20: max |V_k - V*| = 4.94e-02, ratio to sweep 19: 0.9072
  after sweep  50: max |V_k - V*| = 2.76e-03, ratio to sweep 49: 0.9084
  after sweep 100: max |V_k - V*| = 2.26e-05, ratio to sweep 99: 0.9081
largest ratio over all sweeps: 0.9879 (the contraction bound is gamma = 0.99)
```

The first few sweeps barely reduce the *largest* error (0.896 to 0.851), because the start cell is still 0 while its true
value is 0.85: the wave has not reached it yet. Once it has (around sweep 6–10), the error shrinks by about 0.91 per
sweep. The proof's bound, $\gamma = 0.99$, is never exceeded; the actual rate is faster because episodes end.

**All three agree.** Same greedy action in every live cell, and value iteration's $V^*$ equals the exact value of its own
greedy policy, which equals policy iteration's:

```text
== three methods agree ==
policy iteration (5 iterations): v>>v | v#^v | v#P> | >>vG
value iteration  (157 sweeps):    v>>v | v#^v | v#P> | >>vG
same greedy action in all 12 live states: True
V from value iteration = linear-solve value of its own greedy policy = policy iteration's V: OK
V*(start) 0.8510 versus random policy -0.2789
```

**Slip and $\gamma$ change what "optimal" is.** State 11 is right of the pit, state 14 left of the goal (both next to the
pit and the goal):

```text
== how slip and gamma change the optimal policy ==
slip 0.0, gamma 0.90: V*(start) 0.5905, state 11 -> v, state 14 -> >,    7 sweeps | v>vv | v#>v | v#Pv | >>>G
slip 0.0, gamma 0.99: V*(start) 0.9510, state 11 -> v, state 14 -> >,    7 sweeps | v>vv | v#>v | v#Pv | >>>G
slip 0.2, gamma 0.90: V*(start) 0.3998, state 11 -> v, state 14 -> >,   37 sweeps | v>>v | v#^v | v#Pv | >>>G
slip 0.2, gamma 0.99: V*(start) 0.8510, state 11 -> >, state 14 -> v,  157 sweeps | v>>v | v#^v | v#P> | >>vG
slip 0.5, gamma 0.90: V*(start) 0.2353, state 11 -> >, state 14 -> v,   90 sweeps | v>>v | v#^v | v#P> | >>vG
slip 0.5, gamma 0.99: V*(start) 0.8486, state 11 -> >, state 14 -> v,  184 sweeps | v>>v | v#^v | v#P> | >>vG
```

- *No slip:* go straight to the goal; the pit is irrelevant because you never fall in. $V^*(\text{start}) = \gamma^5$ (the
  goal is 6 moves away and its +1 arrives with the 6th reward): $0.9^5 = 0.5905$, $0.99^5 = 0.9510$.
- *Slip 0.2:* the impatient agent ($\gamma = 0.9$) still steps straight into the goal from cells 11 and 14 and accepts a
  10% chance of the pit; the patient one ($\gamma = 0.99$) walks into the wall and waits for a safe slip. Walking into a
  wall looks absurd until you compute it. From cell 14 (the goal's +1 is a reward, so it is not discounted; the goal and
  pit themselves are worth 0 afterwards): "right" scores $0.8 \times 1 + 0.1 \times (-1) + 0.1\,\gamma V(14)$ (goal, pit,
  stay), "down" scores $0.1 \times 1 + 0.1\,\gamma V(13) + 0.8\,\gamma V(14)$ (goal, slip left, bump). With the converged
  $V(13) = 0.90$, $V(14) = 0.91$ and $\gamma = 0.99$: right $= 0.7 + 0.090 = 0.790$, down $= 0.1 + 0.089 + 0.721 = 0.910$.
- *Slip 0.5:* even the impatient agent avoids the pit. And the patient agent loses almost nothing from the slip (0.849
  against 0.951 with no slip, both at $\gamma = 0.99$), because it can always wait.
- More slip and larger $\gamma$ both need more sweeps: values propagate along slower, longer chains.

**Value iteration as shortest paths.** With no slip, reward −1 per step (including the step into the goal), −100 for the
pit and $\gamma = 1$, $-V^*$ is the number of steps to the goal, identical to breadth-first search. It converged in 7
sweeps: the farthest cell is 6 steps away, plus one sweep to confirm nothing changes, as in Bellman–Ford.

```text
== value iteration as shortest paths ==
slip 0, reward -1 per step, gamma 1: value iteration converged in 7 sweeps
-V* = steps to the goal: 6 5 4 3 | 5 # 3 2 | 4 # P 1 | 3 2 1 G
matches breadth-first search distances: OK
```

## With Gymnasium's FrozenLake

FrozenLake's map is `SFFF | FHFH | FFFH | HFFG` (S start, F frozen, H hole, G goal: reward 1 for reaching G, 0 otherwise,
holes end the episode). `model_from_gym` copies `env.unwrapped.P` into the same `(S, A, S)` and `(S, A)` arrays, so
the value-iteration code runs unchanged. One detail: Gymnasium lists self-loops for holes and the goal; we zero them,
because an absorbing terminal state contributes no further value. `success_probability` computes, exactly, the chance of
reaching the goal within $h$ steps under a policy. It runs $h$ sweeps of iterative policy evaluation from $V = 0$ with
$\gamma = 1$. Because the only reward is a single 1 on entering the goal, the return of an episode is 1 if it reached the
goal and 0 otherwise, so its expected value is a probability; $V_h(s)$ is the expected return when only $h$ steps are
left, which is the probability of reaching the goal within $h$ steps.

```text
== FrozenLake: the optimum from the environment's own model ==
FrozenLake 4x4 map: SFFF | FHFH | FFFH | HFFG
slippery=False, gamma 0.99:    7 sweeps; success within 100 steps 1.0000, with no limit 1.0000 | v>v< | vHvH | >vvH | H>>G
slippery=False, gamma 1.00:    7 sweeps; success within 100 steps 0.0000, with no limit 0.0000 | <<<< | <HvH | <<<H | Hv<G
slippery=True , gamma 0.99:  571 sweeps; success within 100 steps 0.7402, with no limit 0.8235 | <^^^ | <H<H | ^v<H | H>vG
slippery=True , gamma 1.00:  806 sweeps; success within 100 steps 0.7402, with no limit 0.8235 | <^^^ | <H<H | ^v<H | H>vG
simulated 10,000 episodes of slippery FrozenLake-v1 with the gamma-0.99 policy: success 0.7367 +/- 0.0086 (95% CI); exact 0.7402
the ceiling for H1.3 on slippery FrozenLake (100-step limit): 0.7402
```

Four things to read in this table:

1. **Non-slippery, $\gamma = 1$: a 0% success rate from an "optimal" policy.** With no discount and no step cost, every
   cell from which the goal can be reached has value exactly 1: reaching it in 6 steps or in 6,000 is worth the same.
   All actions that do not fall in a hole tie, `argmax` returns the first one ("left"), and the agent bumps the left edge
   forever. The values are correct; the policy read from them is useless. $\gamma < 1$ (or a small cost per step) is what
   makes "sooner" better than "later". Ties are real in RL; know how your code breaks them.
2. **Slippery: the optimum is 74%, not 100%.** The ice moves you in the intended direction only one time in three, and
   some cells are next to two holes. Even perfect play loses about a quarter of the time within the 100-step limit, and
   about 18% with unlimited time. **74.0% is the ceiling for H1.3:** a learned agent that reaches 70–74% is near-optimal,
   not mediocre. (Gymnasium's "solved" threshold for this environment is 0.7.)
3. **The policy looks strange and is right.** From the start it pushes *left*, into the edge: the only moves that can
   happen are down (slip) or staying put, never into danger. Several cells point away from where you want to go for
   the same reason as the gridworld's wall-walking.
4. **The simulation agrees with the exact number** (0.7367 ± 0.0086 contains 0.7402). The exact computation needs the
   model; the simulation is what you will use in H1.3 and P11, where you do not have one.

## In practice

- **When to use it:** whenever the model is known and the state space is small enough to enumerate (inventory
  problems with a few hundred stock levels, small games, grid planning, queueing with a few servers): DP gives the exact
  optimum and needs no tuning. Use it to compute the ceiling for a learned agent, and as the reference implementation in
  tests. Use policy iteration when the solve is cheap ($|\mathcal{S}|$ up to a few thousand) and $\gamma$ is near 1; value
  iteration when $|\mathcal{S}|$ is large or the model is easier to apply than to write as a matrix.
- **Failure modes:**
  - *$\gamma = 1$ with no step cost* gives tied values and a policy that never finishes (the lab's 0% row). You notice
    it as a value table full of identical numbers. Use $\gamma < 1$ or a step cost.
  - *Stopping too early.* A tolerance of $10^{-2}$ with $\gamma = 0.99$ can leave errors up to $10^{-2} \times 99 \approx 1$,
    enough to pick wrong actions. The error after stopping is at most $\text{tol}\cdot\gamma/(1 - \gamma)$; set the tolerance
    from that.
  - *Policy iteration cycling between tied actions.* Notice it as an iteration count that hits its limit; keep the old
    action on ties.
  - *A model that is wrong.* DP's answer is optimal for the model, not for the world. If the slip probability is
    estimated from data, the policy can be confidently wrong where the estimate is (model bias); compare its simulated
    performance with real outcomes before trusting it.
  - *Too many states.* Memory and time grow with $|\mathcal{S}|^2|\mathcal{A}|$; past about $10^6$ states, use
    sampling-based methods (H1.3) or function approximation (H1.4).
- **Defaults that work:** value iteration with synchronous NumPy sweeps, tolerance $10^{-8}$, `Q = R + gamma * P @ V`;
  policy iteration with an exact `solve` and "keep the old action on ties"; $\gamma = 0.99$ for success-type tasks, and
  always report the success rate within the environment's own time limit as well as without it.

## Exercises

Save your work to `my-work/H/h1_2_dynamic_programming.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Run value iteration on the 3-state MDP with $\gamma = 0.5$ for three sweeps from $V_0 = (0, 0)$, showing
   $Q(A, \textit{walk})$, $Q(A, \textit{jump})$ and $V(B)$ each time. Which action is greedy after each sweep, and what are
   $V^*(A)$ and $V^*(B)$? (b) Run policy iteration with $\gamma = 0.5$ starting from "walk". How many rounds until it stops?
   (c) Using the contraction bound, how many sweeps of value iteration guarantee that an initial error of 1 has shrunk
   below $10^{-6}$ for $\gamma = 0.5$, $0.9$ and $0.99$?
2. **Code:** (a) Write *in-place* value iteration (update `V[s]` one state at a time inside a sweep, so later states in
   the same sweep already use the new values) and compare the number of sweeps with the lab's synchronous version on the
   gridworld for slip 0.2 and $\gamma = 0.99$, and on slippery FrozenLake. Check both give the same policy. (b) On
   `FrozenLake8x8-v1` (slippery), compute the optimal policy for $\gamma = 0.9$, $0.99$ and $0.999$, and report each
   policy's exact success probability within the environment's time limit (read it from `env.spec`) and with no limit.
   Explain why the ranking of the three policies can differ between the two columns.
3. **Think:** A logistics team has a simulator of their warehouse (robots, shelves, orders) and wants the best routing
   policy. Someone says "we know the rules, so just run value iteration." Give three reasons this may not work as stated
   (think about the size of the state, what is actually known about the transitions, and whether the simulator is the
   world), and for each say what you would do instead or measure first.

## Takeaways

1. With a known model, the optimal policy is computed, not learned: value iteration applies
   $V \leftarrow \max_a[R + \gamma\, \mathbf{P}V]$ until it stops changing, then acts greedily; in NumPy one sweep is
   `(R + gamma * P @ V).max(axis=1)`.
2. Both Bellman updates are contractions: each sweep shrinks the error by at least $\gamma$, so they converge to a unique
   answer from any start, and the error after stopping is at most $\text{tol}\cdot\gamma/(1 - \gamma)$.
3. Policy iteration (exact evaluation + greedy improvement) needs a handful of expensive rounds; value iteration needs many
   cheap sweeps; both give the same policy, and "make values consistent, make the policy greedy, repeat" is the pattern
   behind every later method.
4. Optimal behaviour depends on slip and $\gamma$: with risk and patience, walking into a wall next to a pit is optimal;
   with $\gamma = 1$ and no step cost, ties make an "optimal" policy that never reaches the goal.
5. On slippery FrozenLake the best possible success rate within 100 steps is 74.0%: that, not 100%, is the ceiling H1.3's
   learned agent is measured against.

**What builds on this:** [H1.3](h1_3_q_learning.md) (Q-learning: value iteration on sampled transitions, no model);
[H1.4](h1_4_dqn.md) (the same with a neural network); [H2.2](h2_2_actor_critic_ppo.md) (actor–critic as approximate
policy iteration); [L3.1](../L/l3_1_ml_coding_interviews.md) (value iteration from a blank file); P11 (the ceiling your
tabular agent is judged against).

**References:** R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd edition, 2018, chapter 4
(dynamic programming; §4.2 policy improvement theorem), http://incompleteideas.net/book/the-book-2nd.html (VERIFY link).
R. Bellman, *Dynamic Programming*, Princeton University Press, 1957. R. A. Howard, *Dynamic Programming and Markov
Processes*, MIT Press, 1960 (policy iteration). Gymnasium documentation for FrozenLake,
https://gymnasium.farama.org/environments/toy_text/frozen_lake/ (VERIFY link).
