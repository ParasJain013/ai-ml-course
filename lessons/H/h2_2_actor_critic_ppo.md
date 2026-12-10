# H2.2 Actor–critic and PPO: advantage estimation and the clipped objective

**Depth** · Part H, week H2 (course week 33) · ~3 h · Lab:
[`labs/H/h2_2_actor_critic_ppo.py`](../../labs/H/h2_2_actor_critic_ppo.py)

## Why it matters

REINFORCE (H2.1) has two problems that stop it being used for real work: its gradient is noisy, and nothing limits the
size of an update, so one unlucky batch can throw a good policy off a cliff. It also throws every episode away after a
single gradient step. **PPO** (Schulman et al., 2017) fixes all three with a learned critic, a better advantage estimate
(GAE) and a clipped objective that lets it reuse each batch for several epochs without moving too far. It has been the
default deep-RL algorithm for years and the RL step of the original RLHF pipeline (H2.3), so "write PPO's objective and
say what the clip prevents" is a common interview question. This topic is Depth: the job-relevant core is that objective
and the RLHF use of it; the implementation details at the end matter when you have to debug or reproduce a run.

## Prerequisite check

- Can you write the REINFORCE estimator with a baseline and say why the baseline adds no bias? If not, revisit
  [H2.1](h2_1_policy_gradients.md).
- Can you define the advantage $A(s, a) = Q(s, a) - V(s)$ and the TD error $r + \gamma V(s') - V(s)$? If not, revisit
  [H1.1](h1_1_mdps.md) and [H1.3](h1_3_q_learning.md).
- Do you know the difference between `terminated` and `truncated`, and on- versus off-policy data? If not, revisit
  [H1.1](h1_1_mdps.md) and [H1.4](h1_4_dqn.md).
- Can you define $D_{\mathrm{KL}}(p \,\|\, q)$ and say why it is never negative? If not, revisit
  [A6.4](../A/a6_4_entropy_cross_entropy_kl.md).
- Do you know what Adam's state is and what orthogonal initialization does? If not, revisit [C3.1](../C/c3_1_optimizers.md)
  and [C3.3](../C/c3_3_initialization.md).

## Intuition

**Actor–critic.** Keep REINFORCE's policy (the **actor**) and add a value network (the **critic**) that predicts
$V(s)$. The critic is H2.1's learned baseline, with one more job: instead of waiting for the episode to end and using the
whole noisy return, it can *bootstrap*. After one step, $r + \gamma V(s')$ is already an estimate of the return from $s$, and
$\delta = r + \gamma V(s') - V(s)$ is an estimate of the advantage ("was that step better than the critic expected?"). It is
low-variance (one reward, one guess) but biased whenever the critic is wrong.

**GAE: a dial between the two.** The full return $G_t - V(s_t)$ is unbiased but noisy; the one-step $\delta_t$ is steady but
biased. **Generalized advantage estimation** (Schulman et al., 2016) averages all the in-between estimates (use 1 real
reward then the critic, 2 rewards then the critic, and so on) with weights that decay by $\lambda$. $\lambda = 0$ is the one-step
TD error; $\lambda = 1$ is the full return minus the baseline; $\lambda = 0.95$ is the usual compromise. In code it is a
backwards loop over the rollout, like reward-to-go.

**PPO: reuse the data, but do not move too far.** Collecting experience is the expensive part, so we would like to take
many gradient steps on each batch. After the first step, though, the batch was produced by an *older* policy. An
**importance ratio** $\rho = \pi_\theta(a \mid s)/\pi_{\text{old}}(a \mid s)$ corrects for that: it reweights each old sample by how
much more (or less) likely the new policy is to take the same action. That correction is only trustworthy while the two
policies are close. PPO's answer is blunt and effective: **clip** the ratio to $[1 - \epsilon, 1 + \epsilon]$ inside the objective,
so once an action's probability has moved by more than $\epsilon$ (20%) in the helpful direction, that sample stops pushing.
It is a cheap version of the "trust region" of TRPO (Schulman et al., 2015), which enforced a hard KL limit with
second-order maths.

> **Bridge:** the clip is a rate limiter on change. A deployment pipeline that lets a canary take at most 20% more
> traffic per step, however good its metrics look, is doing the same thing: it trusts recent measurements only for small
> moves, because those measurements were taken under the old configuration. **Where it breaks:** a rate limiter caps the
> change itself; PPO caps the *incentive*. The gradient simply goes to zero for samples past the clip, but other samples
> and the shared network can still carry the policy further, which is why you also log the actual KL between the old
> and new policy, and why without annealing or early stopping it can still overshoot.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $N$, $T$ | parallel environments, steps per environment per rollout | ints (4, 128 in the lab) |
| $V_\phi(s)$ | critic: predicted return from $s$, parameters $\phi$ | scalar; a rollout `(T, N)` |
| $\delta_t$ | TD error $r_{t+1} + \gamma(1 - d_t)V_\phi(s_{t+1}) - V_\phi(s_t)$ | `(T, N)` |
| $d_t$ | 1 if the episode **terminated** after step $t$, else 0 | `(T, N)` |
| $e_t$ | 1 if the episode ended after step $t$ for any reason (terminated or truncated) | `(T, N)` |
| $\lambda$ | GAE parameter in $[0, 1]$ (the reserved $\lambda$ for regularization is not used in this lesson) | scalar |
| $A_t$ | advantage estimate (GAE) | `(T, N)` |
| $\pi_{\text{old}}$ | the policy that collected the rollout (frozen during the update) | — |
| $\rho_t$ | ratio $\pi_\theta(a_t \mid s_t)/\pi_{\text{old}}(a_t \mid s_t)$ | `(B,)` per minibatch |
| $\epsilon$ | clip range | scalar (0.2) |
| $c_v$, $c_e$ | value-loss and entropy coefficients | scalars (0.5, 0.01) |

Rewards follow H1.1's convention: $r_{t+1}$ follows action $a_t$ (`rew[t]` in code).

**GAE.** Define the $k$-step advantage estimate as "$k$ real rewards, then the critic, minus the critic now". Writing it
out, it telescopes into a sum of TD errors:
$\hat A^{(k)}_t = \sum_{l=0}^{k-1}\gamma^l\delta_{t+l}$. GAE is the $\lambda$-weighted average of all of them, which works out to

$$A_t = \sum_{l \ge 0} (\gamma\lambda)^l\,\delta_{t+l} \qquad\text{computed backwards as}\qquad A_t = \delta_t + \gamma\lambda(1 - e_t)A_{t+1}.$$

The value target for the critic is $A_t + V_\phi(s_t)$ (with $\lambda = 1$, that is exactly the discounted return). Two flags,
because the two kinds of end are different (H1.1): $d_t$ removes the bootstrap only after a real terminal state, while
$e_t$ stops the sum from leaking into the *next* episode after any end. After a truncation the critic's value of the
final state is still used: that is the `info["final_obs"]` handling in the lab.

**Why a ratio.** The policy-gradient objective needs actions sampled from the *current* policy. For a fixed batch from
$\pi_{\text{old}}$, the surrogate

$$L^{\text{PG}}(\boldsymbol\theta) = \mathbb{E}_{\pi_{\text{old}}}\big[\rho_t(\boldsymbol\theta)\,A_t\big]$$

has the right gradient at the start: $\nabla\rho_t = \rho_t\nabla\log\pi_\theta(a_t \mid s_t)$ (the log-derivative trick again), and at
$\boldsymbol\theta = \boldsymbol\theta_{\text{old}}$ every $\rho_t = 1$, so $\nabla L^{\text{PG}} = \mathbb{E}[\nabla\log\pi_\theta(a_t \mid s_t)A_t]$, H2.1's
estimator. As $\boldsymbol\theta$ moves away, the surrogate becomes an increasingly poor stand-in for the real return, and maximizing it
blindly rewards taking huge steps on the actions with large advantages.

**The clipped objective.**

$$L^{\text{CLIP}}(\boldsymbol\theta) = \mathbb{E}_t\Big[\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\,A_t\big)\Big].$$

Take the two signs of $A_t$ separately:

- $A_t > 0$ (good action): the objective grows with $\rho_t$ until $\rho_t = 1 + \epsilon$, then is flat. Once the action's
  probability is up by 20%, this sample contributes no gradient.
- $A_t < 0$ (bad action): the objective grows as $\rho_t$ falls, until $\rho_t = 1 - \epsilon$, then is flat.
- The $\min$ makes it **pessimistic**: if a step went the *wrong* way ($\rho_t > 1 + \epsilon$ for a bad action), the unclipped
  term is smaller, so it is the one used and its gradient still pulls back. The clip only ever removes incentive to move
  further in the direction the sample wants, never the incentive to undo a mistake.

**The full loss** (minimized) per minibatch, with a value loss and an **entropy bonus** that keeps exploration alive:

$$\mathcal{L} = -L^{\text{CLIP}} + c_v\cdot\tfrac12\,\mathbb{E}\big[(V_\phi(s_t) - (A_t + V_{\text{old}}(s_t)))^2\big] - c_e\,\mathbb{E}\big[H(\pi_\theta(\cdot \mid s_t))\big].$$

PPO then loops: collect $N \times T$ transitions, compute GAE once, and run $E$ epochs of shuffled minibatch updates (10 epochs
of 4 minibatches in the lab).

**Monitoring KL.** The quantity that actually says how far an update moved the policy is
$D_{\mathrm{KL}}(\pi_{\text{old}} \,\|\, \pi_\theta)$. With only the log-ratios of the sampled actions available, PPO implementations
log the estimator $\widehat{\mathrm{KL}} = \mathbb{E}[(\rho_t - 1) - \log\rho_t]$. Why it works: under $\pi_{\text{old}}$,
$\mathbb{E}[\rho_t] = \sum_a \pi_{\text{old}}(a)\frac{\pi_\theta(a)}{\pi_{\text{old}}(a)} = 1$, so $\mathbb{E}[\rho_t - 1] = 0$ and the expectation is
$\mathbb{E}[-\log\rho_t] = \mathbb{E}_{\pi_{\text{old}}}[\log\pi_{\text{old}} - \log\pi_\theta] = D_{\mathrm{KL}}(\pi_{\text{old}} \,\|\, \pi_\theta)$. Every
single term is $\ge 0$ (because $x - 1 \ge \log x$), so it is a lower-variance estimate than $-\log\rho_t$ alone. Also log the
**clip fraction**, the share of samples with $|\rho_t - 1| > \epsilon$.

## Worked example by hand

**GAE on four steps.** Rewards $(1, 0, 0, 1)$, the critic says 1 everywhere, $\gamma = 0.5$, the episode terminates after step 4
(so $V$ after it is 0). TD errors: $\delta_1 = 1 + 0.5 \times 1 - 1 = 0.5$, $\delta_2 = 0 + 0.5 - 1 = -0.5$, $\delta_3 = -0.5$, $\delta_4 = 1 + 0 - 1 = 0$.
With $\lambda = 0.5$ ($\gamma\lambda = 0.25$), backwards: $A_4 = 0$; $A_3 = -0.5 + 0.25 \times 0 = -0.5$; $A_2 = -0.5 + 0.25 \times (-0.5) = -0.625$;
$A_1 = 0.5 + 0.25 \times (-0.625) = 0.34375$. With $\lambda = 1$ the advantages equal the discounted return minus 1:
returns $(1 + 0.5^3, 0.5^2, 0.5, 1) = (1.125, 0.25, 0.5, 1)$, advantages $(0.125, -0.75, -0.5, 0)$. With $\lambda = 0$ they are
the $\delta_t$ themselves. Step 1's advantage moves from 0.5 to 0.125 as $\lambda$ grows: the critic's optimistic guess for step 2
is replaced by what actually happened.

**The clip on four samples** ($\epsilon = 0.2$, so the clip range is $[0.8, 1.2]$):

| $\rho$ | $A$ | $\rho A$ | clipped term | objective (min) | gradient |
|---|---|---|---|---|---|
| 1.5 | +2 | 3.0 | $1.2 \times 2 = 2.4$ | 2.4 | 0: moved enough already |
| 0.9 | +2 | 1.8 | $0.9 \times 2 = 1.8$ | 1.8 | flows: raise this action |
| 0.5 | −1 | −0.5 | $0.8 \times (-1) = -0.8$ | −0.8 | 0: lowered enough already |
| 1.5 | −1 | −1.5 | $1.2 \times (-1) = -1.2$ | −1.5 | flows: undo the mistake |

**Approximate KL** for three samples with ratios $0.9, 1.0, 1.2$: $(-0.1 - \ln 0.9) + 0 + (0.2 - \ln 1.2) = 0.00536 + 0 + 0.01768$,
mean $0.00768$ nats.

```text
== worked example by hand ==
rewards [1.0, 0.0, 0.0, 1.0], values [1.0, 1.0, 1.0, 1.0], gamma 0.5, terminated after step 4
TD errors delta_t = r_t + gamma V(s_t+1) - V(s_t) = [0.5, -0.5, -0.5, 0.0]
lambda 0.0: advantages [0.5, -0.5, -0.5, 0.0]  value targets [1.5, 0.5, 0.5, 1.0]
lambda 0.5: advantages [0.34375, -0.625, -0.5, 0.0]  value targets [1.34375, 0.375, 0.5, 1.0]
lambda 1.0: advantages [0.125, -0.75, -0.5, 0.0]  value targets [1.125, 0.25, 0.5, 1.0]
check: lambda 1 advantages = discounted return - V = [0.125, -0.75, -0.5, 0.0]
clipped objective, epsilon 0.2: min(rho A, clip(rho, 0.8, 1.2) A)
  rho 1.5, A +2: rho A = +3.00, clipped = +2.40, objective +2.40, gradient is zero (clipped)
  rho 0.9, A +2: rho A = +1.80, clipped = +1.80, objective +1.80, gradient flows (d/d rho = A)
  rho 0.5, A -1: rho A = -0.50, clipped = -0.80, objective -0.80, gradient is zero (clipped)
  rho 1.5, A -1: rho A = -1.50, clipped = -1.20, objective -1.50, gradient flows (d/d rho = A)
approximate KL for ratios [0.9, 1.0, 1.2]: mean((rho - 1) - log rho) = 0.00768
```

## Key plot

![Three panels for CartPole, 50,000 steps, 3 seeds. Left: training return. PPO with epsilon 0.1, 0.2 and 0.3 climbs to 360 to 460; the one-pass actor-critic reaches about 250; PPO without clipping and with a constant learning rate climbs to 230 by 12,000 steps, falls to about 105 around 30,000, and recovers to 350 with a band from 0 to 500. Middle: approximate KL per update on a log scale. Clipped PPO stays between 0.001 and 0.01 until the learning rate anneals; the one-pass actor-critic stays near 0.0001; PPO without clipping sits between 0.03 and 1. Right: greedy evaluation return at the end with one detail switched off each: base 485, no advantage normalization 307, no value clipping 444, no learning-rate annealing 500, no orthogonal initialization 438, with wide error bars](img/h2_2_ppo_clipping.png)

The middle panel is the point of PPO: with the clip, each update moves the policy by about 0.002–0.008 nats; without it,
the same number of epochs moves it 10–100 times further, and the left panel shows what that costs, an erratic curve
that falls apart in the middle of training. The right panel is a warning about "implementation details": with three
seeds, only one switch (advantage normalization) clearly matters here.

## From scratch in NumPy

**GAE** for one environment, with the two end flags (the batched PyTorch version in the training loop is the same loop
over a `(T, N)` tensor, and the lab checks the two agree, including truncated ends):

```python
def gae(rewards, values, next_values, terminated, episode_end, gamma, lam):
    adv, running = np.zeros(len(rewards)), 0.0
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        running = delta + gamma * lam * (1.0 - episode_end[t]) * running
        adv[t] = running
    return adv, adv + values          # advantages, value targets
```

**The PPO loss** for one agent and one minibatch:

```python
logp = torch.log_softmax(logits, -1).gather(-1, act.unsqueeze(-1)).squeeze(-1)
ratio = (logp - old_logp).exp()
adv = (adv - adv.mean()) / (adv.std() + 1e-8)                           # advantage normalization
policy_obj = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
v_clipped = old_v + torch.clamp(v - old_v, -clip, clip)                 # value clipping (optional detail)
value_loss = 0.5 * torch.max((v - ret) ** 2, (v_clipped - ret) ** 2).mean()
loss = -policy_obj.mean() + vf_coef * value_loss - ent_coef * entropy
```

```text
== from scratch: PPO loss, batched GAE and a per-run Adam ==
batched GAE over 3 environments x 50 steps (with terminated and truncated ends) = per-environment gae(): OK
MemberAdam after 20 steps = torch.optim.Adam (lr 1e-2, eps 1e-5): OK
```

`MemberAdam` exists for the batching trick below: one PyTorch Adam would share a learning-rate schedule between all runs,
so the lab implements Adam's update (C3.1) per member, with its own learning rate and the option to skip a step, and
checks it against `torch.optim.Adam` step for step.

## With PyTorch

**The vector API.** Gymnasium steps several copies of an environment together: actions of shape `(N,)` in, observations
`(N, 4)` out. When one copy's episode ends, it resets itself. With `autoreset_mode=SAME_STEP` (VERIFY (as of 2026-12) the
Gymnasium 1.4 interface), `step()` returns the *new* episode's first observation and puts the old episode's last
observation in `info["final_obs"]`; the lab uses that state for $V(s_{t+1})$ when an episode was truncated:

```text
== data: CartPole-v1, 4 environments with Gymnasium's vector API ==
single observation space (4,), actions 2; batched observation (4, 4)
after 60 steps of 'always push right': 24 episodes ended; on the last end, step() returned the new episode's first observation and info['final_obs'] held the old one: pole angle -0.246 rad (beyond the 0.2095 limit)
```

**The runs.** Separate actor and critic MLPs ($4 \to 64 \to 64$, tanh), Adam $10^{-3}$ annealed linearly to 0, $\gamma = 0.99$,
$\lambda = 0.95$, rollouts of $4 \times 128$, 10 epochs of 4 minibatches, $c_v = 0.5$, $c_e = 0.01$, gradient norm clipped at 0.5, 50,000
steps. Ten variants × 3 seeds = 30 runs, trained together as one batched network as in H1.4 and H2.1 (the lab checks that
the batched loss equals the sum of the 30 single-agent losses). The actor–critic variant is the same code with one pass
over each rollout and no clipping: four plain advantage-weighted gradient steps.

```text
== PPO on CartPole-v1: 10 variants x 3 seeds, 50,000 steps each ==
batched loss for 30 members = sum of the single-agent ppo_loss of each member: OK
variant                         | training return (mean of seeds) at 10k, 20k, 30k, 40k, 50k | greedy eval per seed | approx KL | clip frac | max ratio
actor-critic (1 pass, no clip)  |   60.3  142.1  217.7  244.4  249.2               |   438   478   451    |    0.0000 |     0.000 |       1.1
PPO eps 0.1                     |  161.3  268.6  221.9  298.8  356.9               |   500   483   500    |    0.0007 |     0.031 |       1.4
PPO eps 0.2 (base)              |  184.0  232.7  232.3  307.1  457.8               |   500   456   500    |    0.0020 |     0.020 |       1.6
PPO eps 0.3                     |  209.3  241.4  233.8  383.9  452.7               |   500   500   500    |    0.0031 |     0.013 |       2.4
PPO no clipping                 |  168.5  221.8  249.9  353.1  420.0               |   300   500   500    |    0.0884 |     0.000 |     273.6
PPO no clipping, constant lr    |  196.5  123.0  107.5  227.2  352.3               |   500   500   114    |    0.2409 |     0.000 |     759.0
base, no advantage norm         |  258.0  250.8  274.1  268.6  289.4               |   404   186   332    |    0.0019 |     0.022 |       6.0
base, no value clipping         |  199.1  285.2  376.0  332.5  342.3               |   332   500   500    |    0.0026 |     0.028 |       2.0
base, no lr annealing           |  174.0  218.9  225.5  319.3  447.1               |   500   500   500    |    0.0034 |     0.038 |       1.9
base, no orthogonal init        |  184.0  296.8  350.4  345.0  310.4               |   500   443   369    |    0.0028 |     0.029 |       1.7
PPO eps 0.2 (base): per seed, peak training return 489 432 453 -> at the end 489 432 453; largest approx KL in one update 0.008 0.009 0.007
PPO no clipping: per seed, peak training return 478 500 500 -> at the end 260 500 500; largest approx KL in one update 0.953 0.788 1.306
PPO no clipping, constant lr: per seed, peak training return 500 433 416 -> at the end 500 349 208; largest approx KL in one update 3.237 2.435 1.834
policy entropy over the last 5 updates (ln 2 = 0.693 is uniform): PPO eps 0.2 (base) 0.560, PPO no clipping 0.376, PPO no clipping, constant lr 0.106
```

How to read it honestly:

- **Reusing data pays.** The one-pass actor–critic (same data, one pass) is at 249 after 50,000 steps; PPO with 10 epochs
  is at 360–460. (Its greedy evaluation, 438–478, is better than its training return suggests, because training returns
  include sampling noise from a policy that is still near-random in places; evaluation and training numbers answer
  different questions.)
- **The clip controls the step.** Approximate KL per update: 0.0007, 0.0020, 0.0031 for $\epsilon$ = 0.1, 0.2, 0.3, and 0.09–0.24
  without clipping, with single updates reaching 3.2 nats. Ratios went to 759: one action became 759 times more likely
  in a single update. The entropy shows the consequence: 0.106 nats for the unclipped constant-lr run, a nearly
  deterministic policy that has stopped exploring, against 0.560 for the base.
- **Collapse, and how lucky the protection is.** Without clipping and with a constant learning rate, the mean return
  fell from 197 to 108 mid-training, one seed ended with a greedy return of 114, and two seeds ended well below their
  peak. Without clipping but with the annealed learning rate, the shrinking steps late in training rescued two seeds;
  you cannot rely on that.
- **$\epsilon$ between 0.1 and 0.3 hardly matters here**; the seed bands overlap. 0.2 is the standard default for a reason:
  it is rarely wrong by much.
- **Implementation details, three seeds each:** turning off advantage normalization clearly hurt (final evaluations 404,
  186, 332, below every other clipped variant). The other three switches are within noise at this budget: value clipping
  and LR annealing even look harmless or helpful to remove. This matches the large-scale study by Andrychowicz et al.
  (2021), which found value clipping does not help and advantage normalization matters little in some settings and a lot
  in others. The lesson is the method, not a ranking: switch one detail off at a time, over seeds, and measure.

**Checked against stable-baselines3.** SB3's `PPO` with matched settings, 3 seeds. One mismatch to know about: SB3's
`clip_range_vf` clips the *prediction* and takes a plain squared error (no max), and SB3's value loss has no $\tfrac12$. The
matched comparison is therefore SB3 without value clipping and with `vf_coef` halved, against our "no value clipping"
variant (VERIFY (as of 2026-12) against the pinned `stable-baselines3==2.9.0`):

```python
PPO("MlpPolicy", env, learning_rate=lambda progress: BASE.lr * progress, n_steps=128, batch_size=128, n_epochs=10,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2, clip_range_vf=None, normalize_advantage=True, ent_coef=0.01,
    vf_coef=0.25, max_grad_norm=0.5, policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])), seed=seed)
```

```text
== check against stable-baselines3 PPO ==
training return (mean of 3 seeds, +/- std) at steps 10k, 20k, 30k, 40k, 50k:
  ours (no value clip):  199.1 +/-  18.1   285.2 +/-  92.2   376.0 +/- 133.1   332.5 +/- 118.4   342.3 +/- 120.4
  stable-baselines3   :  213.7 +/-  23.0   319.5 +/-  28.1   390.9 +/-  43.2   364.9 +/-  87.9   328.3 +/- 122.1
greedy eval at the end (10 episodes, same start states), per seed: ours 332 500 500; stable-baselines3 500 296 500
mean training curves within the sum of the two seed std bands at 24 of 25 checkpoints
```

The two track each other within the seed bands at 24 of 25 checkpoints, and both have one seed that ends around 300 and
two that reach 500. SB3 uses the same orthogonal initialization, Adam $\epsilon = 10^{-5}$ and truncation bootstrapping by
default; settings easy to mismatch are `n_steps` (default 2,048), `batch_size` (default 64) and `ent_coef` (default 0).

**On the budget.** 30 runs of 50,000 steps took about 110 s batched, and SB3 about 26 s per run. `GPU_SCALE` switches to
LunarLander for 500,000 steps and 5 seeds; like H1.4 it is bound by stepping environments, so run it in a free
Colab/Kaggle *CPU* session (Box2D installs easily there) and leave it for a few hours.

## In practice

- **When to use it:** the default first choice for deep RL with a simulator, discrete or continuous actions (for
  continuous actions the policy outputs a Gaussian's mean and log standard deviation), and the RL step in PPO-style RLHF
  (H2.3). If data is expensive and actions continuous, off-policy actor–critics (SAC, TD3) reuse data better.
- **Failure modes:**
  - *KL explodes or entropy collapses early:* steps too large. Lower the learning rate or epochs, or stop an update early
    when the approximate KL passes a target (SB3's `target_kl`).
  - *Clip fraction near 0 and KL near $10^{-5}$ from early on:* the policy is barely moving. Learning rate too low,
    advantages tiny (rewards badly scaled, no normalization), or entropy bonus too large.
  - *Value loss huge or explained variance near 0:* the critic is not tracking returns; check the value targets and
    the reward scale, and whether truncation is bootstrapped.
  - *Truncation treated as termination:* the critic learns that states near the time limit are worth nothing.
  - *Bugs that still learn:* PPO is robust enough that a wrong sign on the entropy term or a missing `old_logp.detach()`
    can still give a rising curve. Compare against a reference implementation with matched settings, as the lab does.
- **Defaults that work** (VERIFY (as of 2026-12) library defaults): $\epsilon = 0.2$; $\gamma = 0.99$; $\lambda = 0.95$; Adam
  $2.5 \times 10^{-4}$ to $10^{-3}$ with $\epsilon_{\text{Adam}} = 10^{-5}$, annealed; 4–10 epochs; 4–32 minibatches; advantage normalization on; entropy
  0–0.01; gradient norm 0.5; orthogonal init with a small policy-head gain; 8+ parallel environments; and the logs:
  approximate KL, clip fraction, entropy, value loss, explained variance.

## Exercises

Save your work to `my-work/H/h2_2_actor_critic_ppo.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A rollout of 3 steps in one environment: rewards $(0, 1, 1)$, critic values $V(s_1), V(s_2), V(s_3) =
   (2, 2, 1)$, $\gamma = 0.9$, $\lambda = 0.8$. The rollout stops after step 3 because of a **time limit** (truncated), and the
   critic's value of the final state is $V(s_4) = 1$. Compute every $\delta_t$, every $A_t$ and every value target. Then redo
   it as if step 3 had **terminated**. (b) For $\epsilon = 0.2$, compute the clipped objective and its derivative with respect
   to $\rho$ for $(\rho, A) = (1.1, 3), (1.3, 3), (0.7, -2), (1.3, -2)$. (c) Show that $(\rho - 1) - \log\rho \ge 0$ for every
   $\rho > 0$ (hint: where is its minimum?) and compute it for $\rho = 0.5$ and $\rho = 2$. Which direction of change does it
   penalize more?
2. **Code:** Add **early stopping on approximate KL** to the lab's PPO: after each minibatch, if the mean approximate KL of
   the current epoch exceeds `target_kl = 0.02`, skip the remaining epochs of this update (per member in the batched
   version, or write a single-agent version). Compare, over 3 seeds and 50,000 steps: clipped PPO, no clipping with a
   constant learning rate, and no clipping with a constant learning rate plus early stopping. Report the training
   curves, the approximate KL per update, the entropy at the end, and how many minibatch steps each variant actually
   took. Does early stopping make unclipped PPO safe? What does it cost?
3. **Think:** A colleague's PPO run on a new environment shows, from the first few updates on: approximate KL around
   $10^{-5}$, clip fraction 0.000, entropy flat at its maximum, value loss falling steadily, and a training return that does
   not improve. List the possible causes in the order you would check them, the one-line experiment or log that
   confirms or rules out each, and what you would change.

## Takeaways

1. Actor–critic adds a value network that serves as baseline and bootstrap; GAE blends one-step TD errors ($\lambda = 0$,
   low variance, biased) with full returns ($\lambda = 1$, unbiased, noisy) via $A_t = \delta_t + \gamma\lambda(1 - e_t)A_{t+1}$.
2. PPO reuses each rollout for several epochs through the ratio $\rho_t = \pi_\theta/\pi_{\text{old}}$ and clips it:
   $\min(\rho A, \operatorname{clip}(\rho, 1 - \epsilon, 1 + \epsilon)A)$ removes the incentive to move an action's probability
   by more than $\epsilon$, but never the incentive to undo a step in the wrong direction.
3. Log the approximate KL $\mathbb{E}[(\rho - 1) - \log\rho]$ and the clip fraction: clipped PPO moved 0.002 nats per update in the
   lab, unclipped 0.09–0.24 with single updates of 3 nats, entropy collapse and mid-training failure.
4. Many "implementation details" are small effects that need seeds to see; advantage normalization was the one that
   clearly mattered here. Change one at a time and measure.
5. Check your implementation against a reference with *really* matched settings (SB3's value clipping is a different
   formula); ours matched within the seed bands at 24 of 25 checkpoints.

**What builds on this:** [H2.3](h2_3_rlhf.md) (PPO with tokens as actions, a reward model and a KL penalty to a reference
model); [H2.4](h2_4_reward_hacking.md) (what PPO does when the reward is wrong); P11 (your PPO with an ablation of clipping or
GAE $\lambda$, checked against SB3).

**References:** J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms",
arXiv:1707.06347, 2017 (VERIFY link). J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel, "High-Dimensional Continuous
Control Using Generalized Advantage Estimation", ICLR 2016, arXiv:1506.02438 (VERIFY link). J. Schulman, S. Levine,
P. Moritz, M. Jordan, P. Abbeel, "Trust Region Policy Optimization", ICML 2015. V. Mnih et al., "Asynchronous Methods for Deep
Reinforcement Learning" (A2C/A3C), ICML 2016. M. Andrychowicz et al., "What Matters in On-Policy Reinforcement Learning? A
Large-Scale Empirical Study", ICLR 2021. S. Huang et al., "The 37 Implementation Details of Proximal Policy
Optimization", ICLR Blog Track 2022 (VERIFY link: https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/).
A. Raffin et al., "Stable-Baselines3", *JMLR* 22(268), 2021 (VERIFY link: https://stable-baselines3.readthedocs.io/).
