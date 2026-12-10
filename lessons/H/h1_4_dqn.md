# H1.4 DQN: function approximation, replay buffer, target network

**Depth** · Part H, week H1 (course week 32) · ~3 h (including the DQN paper) · Lab:
[`labs/H/h1_4_dqn.py`](../../labs/H/h1_4_dqn.py)

## Why it matters

A Q-table needs one entry per state. CartPole's state is four real numbers; an Atari screen is 84×84×4 pixels; a
recommender's state is a user's history. You cannot list those states, and you would never visit the same one twice.
The fix is to replace the table with a function that *generalizes*, a neural network $Q(s, a; \boldsymbol\theta)$ that
predicts the action values of states it has never seen from similar ones it has. Done naively, this is famously unstable:
the network chases its own predictions and the values blow up or oscillate. **DQN** (Mnih et al., 2015, this week's paper)
made it work with two ideas, a **replay buffer** and a **target network**, and those ideas (and the reasons for them) are
still a standard interview question and part of most value-based and actor–critic methods. This topic is Depth: for new
work, PPO (H2.2) or an off-the-shelf library is the usual first choice, but you should be able to explain why DQN is
built the way it is and to debug one.

## Prerequisite check

- Can you write the tabular Q-learning update and say why it is off-policy? If not, revisit [H1.3](h1_3_q_learning.md).
- Can you explain why a time limit is `truncated`, not `terminated`, and what that means for the target? If not, revisit
  [H1.1](h1_1_mdps.md).
- Can you write a PyTorch training step (forward, loss, `zero_grad`, `backward`, `step`) and use `torch.no_grad()`? If
  not, revisit [C2.1](../C/c2_1_tensors_autograd_modules.md) and
  [C2.2](../C/c2_2_dataset_dataloader_training_loop.md).
- Can you say what gradient clipping by global norm does and why it helps with exploding gradients? If not, revisit
  [E2.1](../E/e2_1_rnn_bptt.md).
- Do you know what to look at when a loss curve looks fine but the model gets worse? If not, revisit
  [C4.3](../C/c4_3_debugging_training.md).

## Intuition

**Q-learning as regression.** In H1.3 each update moved one table entry toward a target $y = r + \gamma\max_{a'}Q(s', a')$.
With a network, the same idea becomes supervised learning: input $s$, output one value per action (one forward pass
gives all of them), and a squared-error loss between the output for the action taken and the target $y$. The network's
weights are shared across all states, so an update for one state also changes the predictions for similar states. That is
the point (generalization) and also the danger.

**Why the naive version is unstable.** Three things go wrong at once:

1. *Correlated data.* Consecutive transitions in an episode are nearly identical (the pole moved a little). Training on
   them in order is like training a classifier on a dataset sorted by label: the network overfits to whatever part of
   the state space it is in right now and forgets the rest.
2. *A moving target.* The label $y$ is computed with the same network being trained. Every gradient step changes the
   labels for the next step. Supervised learning assumes fixed labels; here the regression chases its own tail, and an
   overestimate in one state raises the targets of the states that lead to it, which raises their estimates, and so on.
3. *The policy changes the data.* The agent acts greedily on $Q$; when $Q$ changes, the states it visits change, so
   the data distribution shifts under the network.

Sutton and Barto call the combination of function approximation, bootstrapping (targets built from estimates) and
off-policy learning the **deadly triad**: each is fine alone, and all three together can diverge.

**The two fixes.**

- **Replay buffer:** store every transition $(s, a, r, s', \text{terminated})$ in a large ring buffer (the last 10,000
  in the lab, 1 million in the paper) and train on random mini-batches from it. Random sampling breaks the correlation
  (fix for 1); the buffer mixes transitions from many past versions of the policy, which smooths the data shift (fix for
  3); and each transition is reused many times, which saves environment steps. It only works because Q-learning is
  off-policy: old transitions are still valid evidence about the greedy policy (H1.3).
- **Target network:** a second copy of the network, $Q(\cdot\,; \boldsymbol\theta^-)$, used only to compute targets, and
  refreshed by copying the online weights every $C$ steps (500 in the lab, 10,000 in the paper). Between copies the labels
  are fixed, so each stretch of training is an ordinary regression (fix for 2).

Two smaller choices matter too: the **Huber loss** (quadratic for small errors, linear for large ones, so one huge
wrong target produces a bounded gradient) and **gradient clipping** (E2.1). The DQN paper clips the error term, which is
the same thing as the Huber loss.

**Overestimation and Double DQN.** The target takes a max over *estimated* values. If the estimates are noisy, the max
picks whichever action happens to be overestimated most, so the max of the estimates is biased upwards even when each
estimate is unbiased. **Double DQN** (van Hasselt, Guez, Silver, 2016) decouples the two jobs of the max: the online
network *chooses* the next action, the target network *scores* it. Noise that made one network overrate an action is
unlikely to be shared by the other, so the bias shrinks. It is a one-line change.

> **Bridge:** the replay buffer is a ring buffer you sample from at random, like a fixed-size log you replay for
> training instead of processing events in arrival order. The target network is a periodically refreshed snapshot, a
> little like reading from a replica that lags the primary on purpose. **Where it breaks:** in a database a lagging
> replica is a cost you tolerate; here the lag *is* the feature, because it keeps the regression target still long enough
> to fit, and its period $C$ is a hyperparameter with a cost on both sides (too short: a moving target again; too long:
> values propagate slowly, which the lab shows). And a replay log in a backend replays events faithfully; here the
> events are replayed against a *newer* policy than the one that produced them, which is only valid for an off-policy
> learner.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $s$ | state (CartPole: cart position, cart velocity, pole angle, pole angular velocity) | `(4,)`; a batch `(B, 4)` |
| $Q(s, \cdot\,; \boldsymbol\theta)$ | the online network's action values, one per action | `(2,)`; a batch `(B, 2)` |
| $\boldsymbol\theta$, $\boldsymbol\theta^-$ | online and target network parameters | same shapes |
| $\mathcal{D}$ | the replay buffer, capacity $N$ | ring buffer of $N$ transitions |
| $B$ | mini-batch size | int (32 in the lab's CPU default) |
| $C$ | steps between target-network copies | int (500) |
| $y_j$ | target for transition $j$ of the batch | `(B,)` |
| $\delta_j$ | TD error $y_j - Q(s_j, a_j; \boldsymbol\theta)$, target minus prediction (as in H1.3) | `(B,)` |
| $d_j$ | 1 if transition $j$ ended in a real terminal state (`terminated`), else 0 | `(B,)` |
| $h(\delta)$ | Huber loss with threshold 1 | scalar per element |

**The DQN loss.** Sample a batch of $B$ transitions uniformly from $\mathcal{D}$. For each,

$$y_j = r_j + \gamma\,(1 - d_j)\,\max_{a'} Q(s'_j, a'; \boldsymbol\theta^-), \qquad \mathcal{L}(\boldsymbol\theta) = \frac{1}{B}\sum_{j=1}^{B} h(\delta_j), \qquad \delta_j = y_j - Q(s_j, a_j; \boldsymbol\theta).$$

$(1 - d_j)$ removes the bootstrap after a real end (`terminated`), never after a time limit (H1.1). In code,
`q_net(s)` has shape `(B, 2)`, `.gather(1, a.unsqueeze(1)).squeeze(1)` picks the entry of the action taken, shape `(B,)`,
and the target is computed under `torch.no_grad()`.

**Why the target gets no gradient.** $y_j$ depends on parameters too ($\boldsymbol\theta^-$, or $\boldsymbol\theta$ in the naive
version). DQN treats it as a constant label: the gradient flows only through $Q(s_j, a_j; \boldsymbol\theta)$. This is
called a **semi-gradient** method. Differentiating through the target as well would train the network to move its
targets toward its predictions, the wrong way round. With a separate target network the question does not even arise,
because $\boldsymbol\theta^-$ is not being trained.

**The Huber loss** with threshold 1:

$$h(\delta) = \begin{cases} \tfrac12\delta^2 & |\delta| \le 1, \\ |\delta| - \tfrac12 & |\delta| > 1, \end{cases} \qquad h'(\delta) = \operatorname{clip}(\delta, -1, 1).$$

Since $\delta = y - Q$, the gradient with respect to the prediction $Q$ is $-\operatorname{clip}(\delta, -1, 1)$: a positive TD error
(target above prediction) pushes the prediction up, by at most 1 per element however large the error.

The two pieces meet with the same value ($\tfrac12$) and the same slope (1) at $|\delta| = 1$, so it is smooth. PyTorch calls
it `F.smooth_l1_loss` (with `beta=1`, the default) or `F.huber_loss` (with `delta=1`); for threshold 1 the two agree.

**Double DQN target.** Choose with the online network, score with the target network:

$$a^*_j = \arg\max_{a'} Q(s'_j, a'; \boldsymbol\theta), \qquad y_j = r_j + \gamma(1 - d_j)\, Q(s'_j, a^*_j; \boldsymbol\theta^-).$$

**Why the max overestimates.** Let the true values of all actions in $s'$ be equal, $q$, and the estimates be
$\hat Q_a = q + \varepsilon_a$ with independent zero-mean noise. Each estimate is unbiased, but
$\mathbb{E}[\max_a \hat Q_a] = q + \mathbb{E}[\max_a \varepsilon_a] > q$, because the max of several zero-mean numbers is
positive on average (it can be negative only if *all* of them are). The bias grows with the number of actions and the
noise level, and it compounds: the inflated target becomes the next state's inflated estimate. If the action is chosen by
one set of estimates and scored by an independent set, the scoring noise is not correlated with the choice, and its
expectation is 0.

**The DQN algorithm** (the lab's training loop; Algorithm 1 in the paper):

1. Act epsilon-greedily on $Q(s, \cdot\,; \boldsymbol\theta)$; store $(s, a, r, s', \text{terminated})$ in $\mathcal{D}$.
2. After a warm-up of `LEARNING_STARTS` steps, every step: sample a batch, compute targets with $\boldsymbol\theta^-$,
   take one optimizer step on the Huber loss, clip the gradient norm.
3. Every $C$ steps: $\boldsymbol\theta^- \leftarrow \boldsymbol\theta$.

## Worked example by hand

**A DQN target.** $r = 1$, $\gamma = 0.99$, the target network says $Q(s', \cdot\,; \boldsymbol\theta^-) = (11, 9)$ and the online
network says $Q(s', \cdot\,; \boldsymbol\theta) = (10, 12)$. DQN: $y = 1 + 0.99 \times \max(11, 9) = 1 + 10.89 = 11.89$. Double DQN: the
online network picks $a^* = 1$ (12 > 10), the target network scores it, $y = 1 + 0.99 \times 9 = 9.91$. The two networks
disagree about which action is best, which is a sign that at least one is wrong; Double DQN's target is the more cautious
one. If the transition was `terminated`, both targets are just $r = 1$.

**The Huber gradient.** A prediction of 14 against the DQN target 11.89 is a TD error of $11.89 - 14 = -2.11$. With
respect to the prediction, the squared error $\tfrac12\delta^2$ has gradient $+2.11$; Huber gives $-\operatorname{clip}(-2.11, -1, 1) = +1$. For a TD error of 0.5 the two agree (0.125 loss,
gradient 0.5); for 4.0 the squared loss is $\tfrac12 \times 16 = 8$ with gradient 4, Huber is $4 - 0.5 = 3.5$ with gradient 1.

**Overestimation in four outcomes.** Two actions, both truly worth 0, each estimate off by +1 or −1 with equal
probability, independently. The four equally likely pairs are $(-1, -1), (-1, 1), (1, -1), (1, 1)$ with maxima $-1, 1, 1, 1$:
$\mathbb{E}[\max] = (−1 + 1 + 1 + 1)/4 = 0.5$, although the true max is 0. With Gaussian noise and more actions it gets worse
(the lab simulates it): 0.57 for 2 actions, 1.03 for 4, 1.54 for 10, all in units of the noise's standard deviation.

```text
== worked example by hand ==
r = 1.0, gamma = 0.99, online Q(s',.) = [10.0, 12.0], target Q(s',.) = [11.0, 9.0]
DQN target:        r + gamma max_a' Q_target(s', a') = 1.0 + 0.99 x 11 = 11.89
Double DQN target: a* = argmax online = 1; r + gamma Q_target(s', a*) = 1.0 + 0.99 x 9 = 9.91
terminated transition: target = r = 1.0 (no bootstrap)
TD error 0.5: MSE/2 = 0.125 (gradient 0.5); Huber = 0.125 (gradient 0.5)
TD error 4.0: MSE/2 = 8.000 (gradient 4.0); Huber = 3.500 (gradient 1.0)
prediction 14.0 vs DQN target 11.89: TD error y - Q = -2.11; Huber gradient with respect to the prediction +1.0
two actions with true value 0 and independent noise +/-1: E[max of estimates] = mean[-1, 1, 1, 1] = 0.50 > max of true values = 0
   2 actions, true values 0, noise N(0, 1): E[max] = 0.567; double estimate (choose with one copy, score with another) = +0.001
   4 actions, true values 0, noise N(0, 1): E[max] = 1.031; double estimate (choose with one copy, score with another) = +0.000
  10 actions, true values 0, noise N(0, 1): E[max] = 1.539; double estimate (choose with one copy, score with another) = +0.005
```

**The environment.** CartPole gives +1 for every step the pole stays up; an episode ends (`terminated`) when the pole
tilts past 12° or the cart leaves the track, and is cut off (`truncated`) at 500 steps. A random policy lasts 26 steps on
average. With $\gamma = 0.99$, no state can be worth more than $\sum_{k<500} 0.99^k = 99.34$: a predicted Q above that is
certainly an overestimate, a useful sanity line for the plots.

```text
== data: CartPole-v1 ==
observation (4,) (cart position, cart velocity, pole angle, pole angular velocity), actions 2 (push left, push right)
reward +1 per step; terminated when |angle| > 12 degrees or |position| > 2.4; truncated at 500 steps; reward_threshold 475.0
first observation: [0.0137, -0.023, -0.0459, -0.0483]
random policy over 100 episodes: mean return 26.0, max 82
largest possible discounted return with gamma 0.99: sum of 0.99^k for k < 500 = 99.34
```

## Key plot

![Two panels over 25,000 environment steps, 3 seeds per variant. Left: training return. The naive online agent stays below about 150; the replay-only agent rises fastest, to about 320 by 13,000 steps and stays between 260 and 320; the DQN with a target network and the Double DQN rise to about 200 to 230 and then drift between 140 and 200; none reaches the 475 threshold line. Right: mean predicted Q on 500 fixed states on a log scale. Replay-only climbs fastest and overshoots the line of the largest possible discounted return, 99.3, peaking above 200 around 9,000 to 12,000 steps before falling back to about 90; the naive agent climbs to about 70; DQN and Double DQN climb smoothly and slowly to about 39](img/h1_4_dqn_variants.png)

Two different stories in two panels. On the left, at this small budget the replay buffer is what makes learning work;
the target network does not improve the return here. On the right is what the target network does do: without it, the
replay-only agent's predicted values shoot past the largest return that is even possible (overestimation feeding on
itself) before settling back; with it, values rise smoothly and stay well below the truth, because each copy of the target
network only lets value propagate a little further. Neither panel alone would tell you this; DQN's paper plotted both
for the same reason.

## From scratch in NumPy

**The replay buffer** is a set of preallocated arrays and a write pointer that wraps around; when it is full, the oldest
transition is overwritten:

```python
def buffer_add(buf, ptr, size, s, a, r, s2, terminated):
    buf["s"][ptr], buf["a"][ptr], buf["r"][ptr], buf["s2"][ptr], buf["term"][ptr] = s, a, r, s2, terminated
    return (ptr + 1) % capacity, min(size + 1, capacity)
```

**The targets**, for DQN and Double DQN, written in NumPy and checked against the PyTorch `gather` version the training
loop uses; and the Huber gradient checked against autograd:

```python
def dqn_targets(r, term, q2_online, q2_target, gamma, double):
    a_star = q2_online.argmax(axis=1) if double else q2_target.argmax(axis=1)
    return r + gamma * (1.0 - term) * q2_target[np.arange(len(r)), a_star]
```

```text
== from scratch: replay buffer and targets ==
ring buffer of capacity 3 after 5 writes: stored s = [3.0, 4.0, 2.0], next write at 2, size 3
DQN        targets, NumPy versus torch.gather: OK  (first three [0.6612, 0.2197, 0.5121])
Double DQN targets, NumPy versus torch.gather: OK  (first three [0.6612, 0.2197, 0.5121])
Huber (smooth_l1, beta 1) gradient = clip(error, -1, 1): OK  [-1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0]
```

(The first three targets happen to coincide for DQN and Double DQN: on those rows both networks agree on the best next
action, or the transition was terminal. They differ on rows where the networks disagree.)

## With PyTorch

**Four variants, built up one fix at a time,** 3 seeds each, 25,000 environment steps, same hyperparameters otherwise
(Adam $5 \times 10^{-4}$, $\gamma = 0.99$, epsilon from 1.0 to 0.05 over 10,000 steps, a $4 \to 64 \to 64 \to 2$ MLP, learning
from step 1,000):

| Variant | Batch | Target computed with | Loss | Gradient clipping |
|---|---|---|---|---|
| naive online | the latest transition only | the online network | squared error | no |
| + replay | 32 sampled from the last 10,000 | the online network | squared error | no |
| + target net (DQN) | 32 sampled | target network, copied every 500 steps | Huber | norm 10 |
| Double DQN | 32 sampled | online chooses, target scores | Huber | norm 10 |

**Twelve agents in one network.** Twelve separate runs of 25,000 steps would take about 10 minutes on the laptop. The lab
trains them together: `EnsembleMLP` keeps 12 independent sets of weights stacked along a leading "member" dimension and
evaluates them all with one batched matrix multiply, `torch.baddbmm`, on input of shape `(M, B, 4)`. Each member has its own
environment, replay buffer, random stream and Adam state (Adam is elementwise, so members never mix), and its own flags
for replay, target network and double. The loss is the *sum* of the members' losses, so each member's gradient is exactly
what it would be alone. Members with the same seed start from identical weights and environment seeds, so the variants
are compared paired, as in an A/B test with matched users. The core of the update, for all members at once:

```python
with torch.no_grad():
    q2_online = q_net(s2)                                              # (M, B, 2)
    q2_target = torch.where(flag["target"].view(M, 1, 1), target_net(s2), q2_online)
    a_star = torch.where(flag["double"].view(M, 1), q2_online.argmax(-1), q2_target.argmax(-1))
    y = r_b + GAMMA * (1.0 - term) * q2_target.gather(-1, a_star.unsqueeze(-1)).squeeze(-1)   # (M, B)
pred = q_net(s).gather(-1, a_b.unsqueeze(-1)).squeeze(-1)              # (M, B)
loss = torch.where(flag["target"], huber(pred, y), mse(pred, y)).sum()
```

Read it as the single-agent DQN update with an extra leading dimension; the `torch.where` calls switch each fix on or off
per member. If you write your own DQN for P11, write the single-agent version (no `M`); it is the same code with that
dimension removed.

```text
== DQN on CartPole: naive, + replay, + target network, Double DQN ==
variant              | training return, mean of seeds, at steps 5k, 10k, 15k, 20k, 25k | greedy eval at the end (per seed) | Q on probe states at the end
naive online         |   30.2   38.4   70.9  141.6  150.9                      | 204.7  34.0 149.2                 |   60.1   85.9   72.7
+ replay             |   67.0  248.0  313.7  276.7  279.7                      | 243.1 287.7 304.7                 |   86.1   90.8   92.0
+ target net (DQN)   |   75.0  190.0  224.1  190.2  175.1                      | 119.5 104.7 272.4                 |   38.9   39.4   38.8
Double DQN           |   73.5  206.4  178.2  168.8  192.9                      | 158.5 304.7 102.4                 |   39.1   38.4   39.5
training-return peak and end, per seed:
  naive online: peak 175 175 222 -> end 143 155 154
  + replay: peak 330 339 326 -> end 260 280 300
  + target net (DQN): peak 236 200 293 -> end 140 135 250
  Double DQN: peak 272 319 220 -> end 188 319 72
```

How to read this honestly:

- **The replay buffer is the fix that matters most at this budget.** The naive agent, training on each transition once
  in order, learns slowly and erratically (one seed's greedy policy lasts 34 steps); adding replay doubles its return.
  This matches the DQN paper's ablation, where removing replay hurt more than removing the target network.
- **The target network did not raise the return within 25,000 steps; it changed the values.** Without it, the replay-only
  agent's predicted Q overshoots the largest possible return (99.3) by more than a factor of two before falling back:
  the moving-target feedback loop from the intuition, visible in numbers. With it, the values climb slowly and smoothly.
  The price is speed: the target only changes every 500 steps, and with $\gamma = 0.99$ the true values here are 65–95 (the
  discounted returns the agents actually received, below), so after 48 copies the estimates (about 39) are still far
  below the truth. On a longer run this is the trade the paper makes: slower but stable. Our run is too short to show the
  stable end of it: set `GPU_SCALE = True` (100,000 steps, 5 seeds) in a Colab/Kaggle session to see it, and P11 asks
  for runs of that length.
- **No variant solved CartPole** (mean greedy return ≥ 475) in 25,000 steps, and every variant has seeds that rise and
  then fall back (peak → end). Forgetting after a good stretch is normal for DQN; it is why P11 asks for curves, many seeds
  and a separate evaluation, not the best checkpoint of one run.
- **Three seeds are not enough to rank DQN against Double DQN.** Their ranges overlap entirely. Do not conclude anything
  from a difference that the seed band covers (A6.2).

**Predicted Q against reality.** First the peak of the mean predicted Q during training against the largest possible
discounted return, 99.3; then, for the two target-network variants, the predicted $\max_a Q(s_0, a)$ at the start of each
greedy evaluation episode against the discounted return the agent then actually received:

```text
== predicted Q versus what is possible and what is received ==
naive online        : peak of mean predicted Q on probe states during training, per seed   61.9   85.9   85.6 (largest possible discounted return 99.3)
+ replay            : peak of mean predicted Q on probe states during training, per seed  246.3  251.4  219.4 (largest possible discounted return 99.3)
+ target net (DQN)  : peak of mean predicted Q on probe states during training, per seed   38.9   39.4   38.8 (largest possible discounted return 99.3)
Double DQN          : peak of mean predicted Q on probe states during training, per seed   39.1   38.4   39.5 (largest possible discounted return 99.3)
+ target net (DQN)  : predicted max_a Q(s0, a)  39.41  39.59  39.44; received discounted G_0  69.84  65.08  93.47; gap -30.43 -25.49 -54.04
Double DQN          : predicted max_a Q(s0, a)  39.46  38.83  39.80; received discounted G_0  79.52  95.14  63.59; gap -40.06 -56.31 -23.79
mean predicted Q on 500 probe states, averaged over training: DQN 20.83, Double DQN 20.82
```

Both *underestimate* by 25–55: at this budget the target network's lag dominates, so there is no overestimation for Double
DQN to remove, and the two are indistinguishable (20.83 against 20.82 on average). Double DQN's benefit is real, but it
shows where overestimation is the problem: long runs, many actions, noisy rewards (the paper's Atari results). In the
lab, the variant with a real overestimation problem is replay-only, and the fix that controlled it was the target network.
This is a good example of why you measure the thing a method claims to fix before crediting it with an improvement.

**On the time budget.** The `GPU_SCALE` block (5 seeds, 100,000 steps, width 128, batch 64) is not a GPU job: the
time goes into stepping 20 Python environments and the evaluation episodes, which get longer as the agents improve. On
this laptop it reached only 30,000 steps in about two hours (measured 2026-12, with another job running), so run it in a
free Colab/Kaggle CPU session and leave it for several hours, or cut `SEEDS` and the variants you do not need.

**Checked against stable-baselines3.** SB3's `DQN` with the same settings (network $[64, 64]$, learning rate, buffer, batch,
learning starts, target interval, epsilon schedule, gradient clipping; SB3 uses the Huber loss by default), 3 seeds,
15,000 steps (SB3 took 97 s for 3 × 15,000 steps on this laptop, about 2.2 ms per step, so 25,000 steps would not fit the budget). VERIFY (as of
2026-12) the argument names against the pinned `stable-baselines3==2.9.0`:

```python
DQN("MlpPolicy", env, learning_rate=LR, buffer_size=BUFFER, learning_starts=LEARNING_STARTS, batch_size=BATCH,
    gamma=GAMMA, train_freq=1, gradient_steps=1, target_update_interval=TARGET_EVERY,
    exploration_fraction=EPS_DECAY_STEPS / SB3_STEPS, exploration_initial_eps=1.0, exploration_final_eps=EPS_END,
    max_grad_norm=MAX_GRAD_NORM, policy_kwargs=dict(net_arch=[HIDDEN, HIDDEN]), seed=seed)
```

```text
== check against stable-baselines3 DQN ==
training return (mean of 3 seeds, +/- std) at steps 5k, 10k, 15k:
  ours (+ target net) :   75.0 +/-  13.6   190.0 +/-  19.6   224.1 +/-  51.6
  stable-baselines3   :   65.1 +/-   6.0   190.4 +/-  25.8   190.9 +/-  26.8
greedy eval at 15,000 steps (10 episodes, same start states), per seed: ours 236.9 127.8 259.6; stable-baselines3 183.6 200.5 181.4
mean training curves within the sum of the two seed std bands at 14 of 15 checkpoints
```

The two implementations track each other within the seed bands at 14 of 15 checkpoints, and their greedy evaluations
overlap. That is the check to make: not "identical numbers" (different random streams, a different epsilon schedule
detail: SB3 measures the decay as a fraction of *its* total steps, which the lab converts), but "the same distribution of
outcomes". Settings that are easy to mismatch: SB3's `train_freq` default (4) and `target_update_interval` (10,000), and
its `exploration_fraction`, which is relative to `total_timesteps`.

## In practice

- **When to use it:** discrete actions (a handful to a few dozen), a state that is too large for a table, and either a
  cheap simulator or a lot of logged off-policy data (the replay buffer can hold transitions from anywhere). For continuous
  actions use an actor–critic (SAC, TD3) or PPO (H2.2); for a first attempt on a new problem, use a maintained library
  (SB3, CleanRL) before your own code, and your own code when you need to understand or change it.
- **Failure modes:**
  - *Q-values that grow without bound* or exceed the largest possible return. Plot the mean predicted Q on a fixed set of
    states, with the bound $r_{\max}/(1 - \gamma)$ drawn in. Check the target network is used, the `(1 - terminated)` factor
    is there, and rewards are scaled.
  - *Truncation treated as termination* (`done = terminated or truncated` used in the target). CartPole's 500-step cut-off
    then teaches the agent that being upright at step 500 is worth nothing, and the value of good states drops near the
    end of long episodes.
  - *Learning, then collapsing.* The return rises, then falls and recovers. Common in DQN; mitigate with a larger buffer,
    a lower learning rate, a longer target period, and judge by evaluation over seeds, not by the best moment.
  - *Silent shape bugs.* `q_net(s).gather(1, a)` with `a` of shape `(B,)` instead of `(B, 1)`, or broadcasting a `(B,)`
    target against a `(B, 1)` prediction into a `(B, B)` loss. Assert shapes.
  - *Evaluating with exploration on* or on the training episodes.
- **Defaults that work** (CartPole-scale; VERIFY (as of 2026-12) library defaults): MLP 2×64–256 ReLU; Adam $10^{-4}$ to
  $10^{-3}$; batch 32–128; buffer $10^4$–$10^5$; learning starts $10^3$; target copy every 500–1,000 steps (or soft updates,
  $\boldsymbol\theta^- \leftarrow \tau\boldsymbol\theta + (1 - \tau)\boldsymbol\theta^-$ with $\tau \approx 0.005$ every step); Huber loss; gradient clipping
  at norm 10; epsilon 1.0 → 0.05 over the first 10–20% of training; Double DQN on by default (it costs nothing); 100,000+
  steps to solve CartPole reliably.

## Exercises

Save your work to `my-work/H/h1_4_dqn.md` (or `.py`) and ask for a review.

1. **By hand:** A batch of three transitions, $\gamma = 0.9$. (1) $r = 1$, `terminated` = False, `truncated` = False,
   $Q(s', \cdot\,; \boldsymbol\theta^-) = (2, 5)$, $Q(s', \cdot\,; \boldsymbol\theta) = (4, 3)$. (2) $r = 1$, `terminated` = True,
   $Q(s', \cdot\,; \boldsymbol\theta^-) = (6, 1)$. (3) $r = 1$, `terminated` = False, `truncated` = True (time limit),
   $Q(s', \cdot\,; \boldsymbol\theta^-) = (3, 3.5)$, $Q(s', \cdot\,; \boldsymbol\theta) = (3, 3.5)$. (a) Compute the DQN and the Double DQN
   target for each. (b) The online network predicted $Q(s, a) = 4.0, 0.2, 2.0$ for the three. Compute the mean Huber loss and
   each element's gradient with respect to its prediction (remember the $1/B$). (c) Three actions, true values all 0,
   each estimate independently $+1$ or $-1$ with probability ½. What is $\mathbb{E}[\max]$? (List the 8 cases.)
2. **Code:** Replace the hard target copy with **soft (Polyak) updates**, $\boldsymbol\theta^- \leftarrow \tau\boldsymbol\theta + (1 -
   \tau)\boldsymbol\theta^-$ after every gradient step, and compare $\tau \in \{0.001, 0.01\}$ with hard copies every 500 steps (the
   lab's DQN variant): 3 seeds each, 25,000 steps, same everything else. Report training curves, greedy evaluation at the
   end, and the mean predicted Q on the probe states, and explain the result in terms of how fast value can propagate.
   (Hint: the lab's ensemble makes this cheap; give each member its own $\tau$.) What hard-copy period $C$ is roughly
   equivalent to $\tau = 0.01$, and why?
3. **Think:** A team proposes training a DQN-style agent *only from logged data* (no environment access) to choose which
   notification to send each user, using two years of logs from the current rule-based system. Using the deadly triad
   and what you saw in the lab's Q-value plot, explain what is likely to go wrong with the learned Q-values for actions
   the rule-based system rarely took, how you would detect it before deployment, and one change to the method or the data
   collection that addresses it.

## Takeaways

1. DQN is Q-learning with a neural network: regression of $Q(s, a; \boldsymbol\theta)$ onto $r + \gamma(1 - d)\max_{a'}Q(s', a';
   \boldsymbol\theta^-)$ with the target treated as a constant (semi-gradient), one output per action.
2. Function approximation + bootstrapping + off-policy data (the deadly triad) can diverge; the replay buffer breaks
   correlations and smooths the data distribution, the target network holds the regression target still for $C$ steps,
   and Huber loss and gradient clipping bound the damage of large errors.
3. In the lab at 25,000 steps, replay made the biggest difference to the return; without a target network, predicted Q
   overshot the largest possible return by more than 2×; with one, Q rose slowly and underestimated, which is the
   stability-for-speed trade.
4. The max over noisy estimates is biased upwards (0.5 for two ±1 estimates, 1.54σ for ten Gaussian ones); Double DQN
   chooses with the online network and scores with the target network, a one-line fix whose effect you should measure
   before you credit it.
5. Judge a DQN by curves over seeds, the predicted Q against a known bound and against the returns actually received,
   and a greedy evaluation; check your implementation against a reference (SB3) with matched settings, which agreed
   within the seed bands here.

**What builds on this:** [H2.1](h2_1_policy_gradients.md) (learning the policy directly instead of the values);
[H2.2](h2_2_actor_critic_ppo.md) (a value network as a critic, and PPO as the on-policy, replay-free contrast); P11 (your
DQN with an ablation of the replay buffer or the target network); the paper guide [`papers/2015_dqn.md`](../../papers/2015_dqn.md).

**References:** V. Mnih et al., "Human-level control through deep reinforcement learning", *Nature* 518, 529–533, 2015
(VERIFY link: https://www.nature.com/articles/nature14236). V. Mnih et al., "Playing Atari with Deep Reinforcement
Learning", NIPS Deep Learning Workshop 2013, arXiv:1312.5602 (VERIFY link). H. van Hasselt, A. Guez, D. Silver, "Deep
Reinforcement Learning with Double Q-learning", AAAI 2016, arXiv:1509.06461 (VERIFY link). L.-J. Lin, "Self-improving
reactive agents based on reinforcement learning, planning and teaching", *Machine Learning* 8, 293–321, 1992 (experience
replay). R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd edition, 2018, chapter 11 (the
deadly triad). A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations", *JMLR* 22(268), 2021
(VERIFY link: https://stable-baselines3.readthedocs.io/).
