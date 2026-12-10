# H2.1 Policy gradients: REINFORCE and baselines

**Core** · Part H, week H2 (course week 33) · ~2.5 h · Lab:
[`labs/H/h2_1_policy_gradients.py`](../../labs/H/h2_1_policy_gradients.py)

## Why it matters

Everything in H1 learned *values* and then acted greedily on them. That needs a max over actions, which is easy for
two actions and hopeless when the action is a real number (a steering angle), a combination of many choices, or the next
token out of 50,000. A **policy gradient** method skips the values: it puts the policy itself in a network
$\pi_\theta(a \mid s)$ and pushes its parameters uphill on the expected return. This is the family that PPO (H2.2) and
RLHF (H2.3) belong to, so it is how language models are tuned with rewards, and "derive REINFORCE" and "why does a
baseline reduce variance" are standard interview questions. The production failure it teaches you to expect: policy
gradients are *unbiased but noisy*, so a run that is not given variance reduction (and several seeds) wanders for a long
time and you cannot tell a bad idea from a bad seed.

## Prerequisite check

- Can you estimate a derivative by central differences and use it to check an analytic gradient? If not, revisit
  [A4.1](../A/a4_1_derivatives.md).
- Can you write an expectation as a probability-weighted sum, $\mathbb{E}[f(X)] = \sum_x p(x) f(x)$? If not, revisit
  [A5.1](../A/a5_1_random_variables_expectation.md).
- Do you know why the average of $n$ independent samples has variance $\sigma^2/n$? If not, revisit
  [A5.4](../A/a5_4_lln_clt_monte_carlo.md).
- Can you compute log-softmax and say what $\partial \log\operatorname{softmax}(\mathbf{z})_a / \partial z_k$ is? If not,
  revisit [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Can you compute a discounted return $G_t$ and say what $V^\pi(s)$ means? If not, revisit [H1.1](h1_1_mdps.md).

## Intuition

**Make good actions more likely.** Run the policy for an episode. If the episode went well, raise the probability of
every action you took; if it went badly, lower it. Average over many episodes and the actions that tend to lead to good
outcomes get more probable. That is all of REINFORCE (Williams, 1992). It needs no model of the environment and no max
over actions: only the ability to sample an action and to compute the gradient of its log-probability.

**Why the log-probability.** You cannot backpropagate through the environment: the return depends on $\theta$ only
through which actions were *sampled*. The trick is to differentiate the probabilities instead of the outcomes. The
gradient of $\log \pi_\theta(a \mid s)$ points in the direction of parameter space that makes $a$ more likely in $s$, and
weighting it by how good the outcome was turns "make it more likely" into "make it more likely in proportion to how well
it went". You met the same estimator in G1.2 as the **score-function estimator**.

**Why it is noisy, and three fixes.** The weight on each action is a random return. In CartPole every reward is $+1$, so
every return is positive and every update raises the probability of *every* action taken; the good actions win only
because their episodes were a little longer. Most of each update is noise that has to cancel over many episodes. Three
fixes, each kept in the lab:

1. **Reward-to-go:** weight action $a_t$ only by the rewards that came *after* it. An action cannot have caused what
   happened before it, so those earlier rewards are pure noise in its weight.
2. **A baseline:** subtract a reference value $b$ from the weight. If the episode was better than usual the action is
   pushed up, if worse it is pushed down, instead of everything going up by different amounts.
3. **A learned baseline $V(s_t)$:** the best simple reference is "what return do I usually get from this state". The
   weight then becomes "better or worse than expected *from here*", an estimate of the **advantage** (H1.1).

The non-obvious part, which the math section proves and the lab measures: baselines change the variance, *not* the
expected gradient.

> **Bridge:** a softmax policy is a weighted load balancer, and REINFORCE is the rule "after each request, nudge the
> weight of the backend you picked by how good the response was". The baseline is comparing each latency to the usual
> latency, so a merely average backend is not rewarded just for answering. **Where it breaks:** a load balancer sees
> the outcome of each decision right away; an RL agent makes hundreds of decisions and gets one delayed signal, so it
> cannot tell which decision mattered (credit assignment), and that is where the variance comes from. And the "weights"
> here are a network shared across all states, so one update changes the choice everywhere.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\boldsymbol\theta$ | policy parameters (the network's weights) | all of them, flattened: `(n_params,)` |
| $\pi_\theta(a \mid s)$ | probability of action $a$ in state $s$; a softmax over logits $\mathbf{z}_\theta(s)$ | scalar; logits `(\|A\|,)` |
| $\tau$ | one episode (trajectory) $s_0, a_0, r_1, s_1, a_1, r_2, \dots, s_T$ | $T$ steps |
| $p_\theta(\tau)$ | probability of the whole episode under $\pi_\theta$ | scalar |
| $R(\tau)$ | return of the episode, $\sum_{t=0}^{T-1}\gamma^t r_{t+1}$ | scalar |
| $r_{t+1}$ | reward that follows action $a_t$ (H1.1's convention; `r[t]` in code) | scalar |
| $G_t$ | reward-to-go, $\sum_{k=t}^{T-1}\gamma^{k-t} r_{k+1}$ | scalar per step |
| $J(\boldsymbol\theta)$ | expected return, $\mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$ | scalar |
| $b(s)$ | baseline: any function of the state (not of the action) | scalar |

Time steps start at 0, as in H1. $\nabla$ means $\nabla_{\boldsymbol\theta}$ throughout.

**Step 1: the log-derivative trick.** For any probability $p_\theta(x) > 0$, the chain rule gives
$\nabla \log p_\theta(x) = \nabla p_\theta(x) / p_\theta(x)$, so $\nabla p_\theta(x) = p_\theta(x)\,\nabla \log p_\theta(x)$.

**Step 2: differentiate the expectation.** Write $J$ as a sum over episodes and move the gradient inside (the sum does not
depend on $\theta$; only the probabilities do):

$$\nabla J = \nabla \sum_\tau p_\theta(\tau) R(\tau) = \sum_\tau \nabla p_\theta(\tau)\, R(\tau) = \sum_\tau p_\theta(\tau)\,\nabla\log p_\theta(\tau)\, R(\tau) = \mathbb{E}_{\tau\sim\pi_\theta}\big[\nabla \log p_\theta(\tau)\, R(\tau)\big].$$

An expectation can be estimated by sampling (A5.4): run episodes, average. That is the whole reason for the trick.

**Step 3: the environment drops out.** The probability of an episode is a product of the start distribution, the
policy's choices and the environment's transitions:
$p_\theta(\tau) = p(s_0)\prod_{t} \pi_\theta(a_t \mid s_t)\, p(s_{t+1} \mid s_t, a_t)$. The log turns the product into a sum,
and only the policy terms contain $\theta$, so their gradients are the only ones left:

$$\nabla \log p_\theta(\tau) = \sum_{t=0}^{T-1} \nabla \log \pi_\theta(a_t \mid s_t) \qquad\Rightarrow\qquad \nabla J = \mathbb{E}\Big[\sum_{t=0}^{T-1} \nabla\log\pi_\theta(a_t \mid s_t)\, R(\tau)\Big].$$

You never need $p(s_{t+1} \mid s_t, a_t)$: this is why policy gradients are model-free.

**Step 4: a baseline adds no bias.** For one state $s$ and any $b(s)$ that does not depend on the action,

$$\mathbb{E}_{a\sim\pi_\theta}\big[\nabla\log\pi_\theta(a \mid s)\, b(s)\big] = b(s)\sum_a \pi_\theta(a \mid s)\frac{\nabla\pi_\theta(a \mid s)}{\pi_\theta(a \mid s)} = b(s)\,\nabla\sum_a\pi_\theta(a \mid s) = b(s)\,\nabla 1 = 0.$$

So subtracting $b(s_t)$ from the weight changes every *sample* of the gradient but not its *average*. If the baseline
depended on the action $a_t$, the step "$b$ comes out of the sum" would fail and bias would appear.

**Step 5: reward-to-go adds no bias either.** Split $R(\tau)$ into rewards before and after $a_t$. A reward that came
before $a_t$ is already decided when $a_t$ is sampled, so given the history up to $s_t$ it acts like a baseline for
$a_t$, and by step 4 its term has expectation zero. Dropping those terms leaves the estimator the syllabus writes:

$$\nabla J = \mathbb{E}\Big[\sum_{t=0}^{T-1}\nabla\log\pi_\theta(a_t \mid s_t)\,\big(G_t - b(s_t)\big)\Big].$$

(With discounting there is one more honest detail: the exact gradient of the discounted objective carries an extra factor
$\gamma^t$ on step $t$, which down-weights late steps. Practical implementations, including this lab and PPO, drop it;
the result is a slightly different but well-behaved update. Sutton and Barto, chapter 13, keep it.)

**Step 6: the score of a softmax.** With logits $\mathbf{z}$ and $\pi = \operatorname{softmax}(\mathbf{z})$,
$\partial \log \pi_a / \partial z_k = \mathbb{1}[k = a] - \pi_k$, that is $\nabla_{\mathbf{z}} \log\pi_a = \mathbf{e}_a - \boldsymbol\pi$
(C1.4). For a two-armed bandit whose "network" is just the two logits, this is the whole gradient.

**Why a good baseline lowers the variance.** For a single step with weight $w = G - b$, the estimate is
$\mathbf{g} = \nabla\log\pi(a \mid s)\,(G - b)$. Its mean does not depend on $b$ (step 4), so lowering
$\mathbb{E}[\lVert\mathbf{g}\rVert^2]$ lowers the variance. When the size of the score is roughly independent of $G$,
$\mathbb{E}[\lVert\mathbf{g}\rVert^2] \approx \mathbb{E}[\lVert\nabla\log\pi\rVert^2]\,\mathbb{E}[(G - b)^2]$, and
$\mathbb{E}[(G - b)^2]$ is smallest at $b = \mathbb{E}[G \mid s] = V^\pi(s)$. This is an approximation, which is why
the lab measures the variance instead of trusting the formula.

**The loss you actually code.** Optimizers minimize, so the training step uses

$$\mathcal{L}(\boldsymbol\theta) = -\sum_{t=0}^{T-1} \log\pi_\theta(a_t \mid s_t)\,\big(G_t - b(s_t)\big),$$

with the weights $G_t - b(s_t)$ treated as constants (no gradient flows into $b$ from this loss). $\mathcal{L}$ is not a loss in
the usual sense: its value going up or down means nothing; only its gradient is meaningful.

## Worked example by hand

**A two-armed bandit.** One state, two actions, logits $\boldsymbol\theta = (0, 0)$, so $\boldsymbol\pi = (0.5, 0.5)$. Arm 0 pays 1 and arm 1
pays 3 (no noise, for now). The expected reward is $J = 0.5 \times 1 + 0.5 \times 3 = 2$.

*Exact gradient.* $J = \sum_a \pi_a \mu_a$ and $\partial\pi_a/\partial\theta_k = \pi_a(\mathbb{1}[a=k] - \pi_k)$, which gives
$\partial J/\partial\theta_k = \sum_a \mu_a\pi_a(\mathbb{1}[a=k] - \pi_k) = \pi_k\mu_k - \pi_k\sum_a\pi_a\mu_a = \pi_k(\mu_k - J)$: $(0.5 \times (1 - 2),\ 0.5 \times (3 - 2)) = (-0.5,\ 0.5)$. Raise arm 1, lower arm 0.

*Sampled estimates.* The score is $\mathbf{e}_a - \boldsymbol\pi$.

| Sample | Score $\mathbf{e}_a - \boldsymbol\pi$ | Estimate $r \times$ score | With baseline $b = 2$: $(r - b)\times$ score |
|---|---|---|---|
| $a = 0$, $r = 1$ | $(0.5, -0.5)$ | $(0.5, -0.5)$ | $(-0.5, 0.5)$ |
| $a = 1$, $r = 3$ | $(-0.5, 0.5)$ | $(-1.5, 1.5)$ | $(-0.5, 0.5)$ |

Both outcomes are equally likely. Without a baseline the two estimates average to $(-0.5, 0.5)$, the exact gradient, but
each single estimate is far from it: drawing arm 0 even pushes the wrong way. Their variance in the first coordinate is
$\tfrac12[(0.5 - (-0.5))^2 + (-1.5 - (-0.5))^2] = 1$. With $b = 2 = J$, *both* samples give exactly $(-0.5, 0.5)$: variance
0. A perfect baseline is rarely available, but this is the effect in its purest form.

**Reward-to-go.** Three rewards of 1 and $\gamma = 0.5$, computed backwards with $G_t = r_{t+1} + \gamma G_{t+1}$:
$G_2 = 1$, $G_1 = 1 + 0.5 \times 1 = 1.5$, $G_0 = 1 + 0.5 \times 1.5 = 1.75$. The raw-return estimator would weight all three
actions by $1.75$; reward-to-go weights them $1.75, 1.5, 1$.

```text
== worked example by hand ==
theta = [0.0, 0.0], pi = [0.5, 0.5], mean rewards mu = [1.0, 3.0], J = pi . mu = 2.0
exact gradient dJ/dtheta_k = pi_k (mu_k - J) = [-0.5, 0.5]
sample a = 0, reward 1: score grad log pi(a) = e_a - pi = [0.5, -0.5]; estimate r x score = [0.5, -0.5]; with baseline b = 2: (r - b) x score = [-0.5, 0.5]
sample a = 1, reward 3: score grad log pi(a) = e_a - pi = [-0.5, 0.5]; estimate r x score = [-1.5, 1.5]; with baseline b = 2: (r - b) x score = [-0.5, 0.5]
average of the two equally likely estimates: without baseline [-0.5, 0.5], with baseline [-0.5, 0.5] (both = exact)
baseline 0: variance of the estimate of dJ/dtheta_1 over the two outcomes = 1.00
baseline 2: variance of the estimate of dJ/dtheta_1 over the two outcomes = 0.00
REINFORCE return weights: rewards (1, 1, 1), gamma 0.5 -> reward-to-go G_t = [1.75, 1.5, 1.0]; raw return weight G_0 = 1.75 at every step
```

## Key plot

![Left: REINFORCE on CartPole over 500 episodes, 5 seeds per variant, moving average of 20 episodes with a min-max band. The sign-bug variant falls to about 9 steps; raw returns rise slowly to about 90; reward-to-go reaches about 325; reward-to-go minus the episode mean reaches about 450; reward-to-go minus a learned value baseline rises fastest, near 500 by episode 250, then drifts between 400 and 450. Right: total variance of the one-episode gradient estimate at one fixed policy, log scale: 4.3 million for raw returns, 1.09 million for reward-to-go, 0.59 million for a constant baseline, 0.21 million for a learned value baseline](img/h2_1_reinforce_baselines.png)

Left, the order of the curves is the order of the fixes: each one makes learning faster, and the learned baseline is
fastest. Right is the reason: at one fixed policy, the four estimators point the same way on average (the lab checks
this) but differ twenty-fold in noise. Notice also that no curve is smooth and every band is wide: this is what five
seeds of a policy-gradient method look like.

## From scratch in NumPy

**The bandit, checked three ways.** At $\boldsymbol\theta = (0.3, -0.2)$ with noisy rewards (arm mean plus $\mathcal{N}(0, 1)$), the lab
computes the exact gradient $\pi_k(\mu_k - J)$, checks it against central differences of the exact $J$ (A4.1), then
averages 100,000 single-sample score-function estimates with and without the baseline $b = J$:

```python
def score_function_estimates(th, n, baseline, r_gen):
    p = softmax(th)
    a = (r_gen.random(n) < p[1]).astype(int)          # sample arms
    r = mu[a] + NOISE * r_gen.standard_normal(n)       # noisy rewards
    score = np.eye(2)[a] - p                           # grad of log pi(a) w.r.t. the logits, (n, 2)
    return (r - baseline)[:, None] * score             # (n, 2)
```

```text
== from scratch: bandit gradient vs finite differences ==
theta = [0.3, -0.2]: finite-difference gradient [-0.47, 0.47] = pi_k (mu_k - J): OK
no baseline    : mean of 100,000 estimates [-0.4641, 0.4641] +/- [0.0075, 0.0075] (2 s.e.); per-sample variance [1.418, 1.418]
baseline b = J : mean of 100,000 estimates [-0.4698, 0.4698] +/- [0.0034, 0.0034] (2 s.e.); per-sample variance [0.292, 0.292]
both sample means are within 4 standard errors of the exact gradient: OK
autograd of Categorical(logits).log_prob(1) = e_1 - pi = [-0.6225, 0.6225]: OK
200 steps of gradient ascent (lr 0.1, 16 samples per step, baseline J): pi(arm 1) = 0.986, J = 2.972 (best possible 3.0)
```

Both means agree with the exact $-0.47$ within their error bars; the baseline cuts the per-sample variance by a factor of
about 5 (with reward noise, even the perfect $b = J$ cannot reach 0). Gradient ascent with 16 samples per step then finds
the better arm. The autograd line is the check that matters for the CartPole code: PyTorch's
`Categorical(logits=...).log_prob(a)` has exactly the gradient $\mathbf{e}_a - \boldsymbol\pi$.

**Reward-to-go**, backwards in one pass:

```python
def reward_to_go(r, gamma):
    G, running = np.zeros_like(r), 0.0
    for t in range(len(r) - 1, -1, -1):
        running = r[t] + gamma * running
        G[t] = running
    return G
```

```text
== from scratch: reward-to-go ==
rewards [1.0, 1.0, 1.0], gamma 0.5: reward-to-go [1.75, 1.5, 1.0]; raw return (weight at every step) 1.75
CartPole episode of 10 steps, gamma 0.99: reward-to-go [9.56, 8.65, 7.73, 6.79, 5.85, 4.9, 3.94, 2.97, 1.99, 1.0]
```

The CartPole line shows why the raw return is a poor weight: the last action before the pole fell (weight 1.0 under
reward-to-go) was probably the worst one, yet the raw-return estimator gives it the same weight, 9.56, as the first.

## With PyTorch

**REINFORCE on CartPole.** A policy MLP $4 \to 64 \to 2$ outputs logits; actions are sampled from the softmax; one
episode gives one update with Adam ($5 \times 10^{-3}$), $\gamma = 0.99$, 500 episodes, 5 seeds. The single-agent update is:

```python
logp = torch.log_softmax(policy(states), dim=-1).gather(1, actions.unsqueeze(1)).squeeze(1)  # (T,)
weights = G - value(states).squeeze(-1).detach()      # (T,): G_t - V(s_t), a constant for this loss
loss = -(weights * logp).sum()                        # the minus sign: optimizers minimize
opt.zero_grad(); loss.backward(); opt.step()
value_loss = ((value(states).squeeze(-1) - G) ** 2).mean()   # then fit the baseline to the returns
```

Five variants differ only in `weights` (and the sign): the raw return $G_0$ at every step; reward-to-go $G_t$; $G_t$ minus
the mean of $G_t$ over the episode; $G_t$ minus a value network $V_\phi(s_t)$ (a second MLP fitted by squared error to the
returns after each episode, Adam $10^{-2}$); and the most common bug, reward-to-go with `+` instead of `-` in the loss. As
in H1.4, the 25 agents are trained in one batched network (`EnsembleMLP`, copied from that lab), each with its own
weights, environment and random stream; the update is the single-agent one above with a leading member dimension.
Members with the same seed start from the same weights, so the variants are compared paired.

```text
== REINFORCE on CartPole: return weights and baselines ==
variant       | mean return over seeds (last 20 episodes) at episodes 100, 200, 300, 400, 500 | per seed, last 50 episodes
raw return    |   34.1    34.8    59.6    74.7    88.2       |  21.1  73.4 112.1 148.6 102.5
reward-to-go  |   76.4   117.0   224.6   231.3   325.9       | 290.7 159.0 457.6 428.3 240.9
rtg - mean    |  111.5   288.1   352.8   400.9   451.2       | 465.5 375.2 479.3 347.7 466.0
rtg - V(s)    |  164.5   458.5   495.8   421.9   416.5       | 377.8 415.2 288.1 493.0 455.4
sign bug      |   11.1    10.3     9.4     9.6     9.3       |   9.3   9.5   9.4   9.2   9.9
seeds whose last 50 training episodes average >= 475: raw return 0/5, reward-to-go 0/5, rtg - mean 1/5, rtg - V(s) 1/5, sign bug 0/5
```

How to read it:

- **Each fix speeds learning up.** By episode 200 the learned baseline averages 458, the episode-mean baseline 288,
  reward-to-go 117 and raw returns 35. The raw-return agent is still near random after 500 updates.
- **The sign bug is unmistakable once you know the symptom:** the return *falls* below the random policy's 26 (measured
  in H1.4) to about 9 (CartPole's minimum is about 8: the agent learns to drop the pole as fast as possible). Any time an RL agent gets
  steadily worse than random, check the sign first.
- **Late in training the value baseline drifts down** (496 at episode 300, 417 at 500), and only 1 of 5 seeds of either
  baseline ends above 475. REINFORCE takes large, noisy steps with a fixed learning rate, and nothing stops a good policy
  from being pushed off its peak. That is the problem PPO's clipping addresses in H2.2.
- **"rtg − mean" is a slight cheat:** the mean of $G_t$ over the same episode depends on the actions in it, so it is not
  strictly independent of $a_t$. Each step's own return is one of hundreds averaged into that mean, so the
  bias it adds is tiny. The learned $V(s)$ baseline has no such issue: it is fitted on earlier episodes.

**The variance itself.** To separate noise from learning speed, the lab freezes one policy (the "rtg − V(s)" agent of
seed 0 after 100 updates, which balances for about 157 steps), samples 1,000 fresh episodes, and computes all four
estimators on *the same* episodes. Per-step gradients come from `torch.func.vmap(grad(...))`; each episode's estimate is
the weighted sum of its per-step gradients. The constant baseline and the value baseline are fitted on 300 *other*
episodes, so they are truly independent of the actions being scored.

```text
== variance of the gradient estimate at a fixed policy ==
fixed policy: agent 'rtg - V(s)', seed 0, after 100 updates. 300 fitting episodes, mean length 155.6; value baseline fitted, MSE 241.5 (variance of G_t 575.8); constant baseline b = mean G_t = 51.23
1000 episodes, mean length 157.6, 450 parameters; bias test: distance of each mean gradient from the rtg - V(s) mean, against the distance noise alone gives
raw return     : total variance    4319180 | norm of mean gradient  53.22 | distance from reference  70.82 vs noise  71.39
reward-to-go   : total variance    1088145 | norm of mean gradient  74.12 | distance from reference  26.74 vs noise  37.89
rtg - constant : total variance     590055 | norm of mean gradient  76.91 | distance from reference  14.29 vs noise  21.73
rtg - V(s)     : total variance     214782 | norm of mean gradient  79.53 | distance from reference (reference)
variance ratio, raw return / (rtg - V(s)): 20.1x
```

"Total variance" is the sum over the 450 parameters of each parameter's variance across episodes: the expected squared
distance of one episode's gradient from the true gradient. It falls 20-fold from raw returns to the value baseline. The
**bias test** asks whether the four estimators have the same mean: the distance between two estimated means is compared
with the distance that sampling noise alone would produce (its standard error). Every distance is at or below the noise
level, so the data are consistent with "same expected gradient", as steps 4 and 5 promise. Note what the raw-return
estimator's noise does to its *own* mean: with 1,000 episodes it is still so noisy that its mean is 70 units from the
others. In training you average one episode, not 1,000.

## In practice

- **When to use it:** large or continuous action spaces, stochastic policies, and anywhere the "action" is a sequence of
  discrete choices such as tokens. Plain REINFORCE is the teaching version and a quick baseline; with a learned value
  baseline it is called "REINFORCE with baseline" or vanilla policy gradient. For real work use PPO (H2.2). Note that
  REINFORCE-style methods with simple baselines (RLOO, GRPO) are back in use for tuning LLMs, where a "state" is a prompt
  and the baseline is the mean reward of several responses to the same prompt (H2.3). VERIFY (as of 2026-12) which of
  these your library ships.
- **Failure modes:**
  - *The sign:* the loss must be $-\sum \log\pi \cdot$ weight. Symptom: return falls below the random policy's.
  - *Gradient through the weight:* computing $G_t - V(s_t)$ without `.detach()` lets the policy loss train the value
    network to *increase* the weight. Symptom: the value loss behaves strangely and learning is erratic.
  - *Off by one in reward-to-go* (including $r_t$ that came before $a_t$, or forgetting the last reward). Check
    `reward_to_go(np.ones(3), 0.5)` gives `[1.75, 1.5, 1.0]`.
  - *Truncation:* CartPole cuts episodes at 500 steps. Reward-to-go from a truncated episode underestimates the true return
    near the end; with a value network you can add $\gamma V(s_T)$ as H1.1 did for targets (PPO does this in H2.2).
  - *Judging from one seed or one curve:* the band in the key plot spans 100 to 500 for most of training.
  - *Policy collapse:* entropy falls to 0, the agent becomes deterministic early and stops exploring. Log the entropy.
- **Defaults that work** (CartPole scale): MLP 1–2 layers of 64–128; Adam $10^{-3}$ to $10^{-2}$; $\gamma = 0.99$; reward-to-go
  and a value baseline always; several episodes (or a few thousand steps) per update once it works; normalize the weights
  per batch; at least 5 seeds.

## Exercises

Save your work to `my-work/H/h2_1_policy_gradients.md` (or `.py`) and ask for a review.

1. **By hand:** A three-armed bandit with logits $\boldsymbol\theta = (0, 0, \ln 2)$ and deterministic rewards $\mu = (1, 2, 4)$.
   (a) Compute $\boldsymbol\pi$ and $J$. (b) Compute the exact gradient $\partial J / \partial\theta_k = \pi_k(\mu_k - J)$. (c) For each of
   the three possible samples, compute the single-sample estimate $r\,(\mathbf{e}_a - \boldsymbol\pi)$ and check that their
   $\boldsymbol\pi$-weighted average equals (b). (d) Repeat (c) with $b = J$ and compute the variance of the first coordinate
   with and without the baseline. (e) An episode has rewards $(0, 0, 1, 0, 2)$ after actions $a_0 \dots a_4$, $\gamma = 0.9$:
   compute every $G_t$.
2. **Code:** Implement REINFORCE on CartPole for one agent (no ensemble) with reward-to-go and a learned value baseline,
   updating on a **batch of 4 episodes** at a time (average the loss over all steps of the batch, and normalize the
   weights $G_t - V(s_t)$ to mean 0 and standard deviation 1 within the batch). Run 3 seeds for the same total number of
   episodes as the lab (500) and compare with the lab's one-episode-per-update "rtg − V(s)" curve: return against
   *episodes* and against *updates*. Then plot the policy's mean entropy per update for both. Which uses the
   environment more efficiently, and why?
3. **Think:** A product team wants to use REINFORCE to choose which of 20 notification templates to send, with the
   reward "user opened the app within 24 hours". They propose a baseline equal to *the reward the user got last time
   they received the same template*. Is that a valid baseline (does it bias the gradient)? What baseline would you
   suggest instead, what makes this problem high-variance, and what would you monitor in the first week?

## Takeaways

1. The policy gradient is $\nabla J = \mathbb{E}\big[\sum_t \nabla\log\pi_\theta(a_t \mid s_t)\,(G_t - b(s_t))\big]$, derived with
   the log-derivative trick; the environment's dynamics drop out, so it is model-free and needs no max over actions.
2. Any baseline that does not depend on the action leaves the expected gradient unchanged, because
   $\sum_a \nabla\pi_\theta(a \mid s) = \nabla 1 = 0$; reward-to-go drops past rewards for the same reason.
3. Baselines reduce variance: 20× from raw returns to a learned $V(s)$ at a fixed CartPole policy, and learning to
   near 500 within 200 episodes instead of staying near random.
4. Code it as the loss $-\sum_t \log\pi(a_t \mid s_t)\cdot$ weight with the weight detached; a flipped sign makes the agent
   worse than random, which is the symptom to recognize.
5. REINFORCE is unbiased but noisy and takes unbounded steps: good policies get pushed off their peak, which is why you
   judge it over seeds and why PPO limits each step.

**What builds on this:** [H2.2](h2_2_actor_critic_ppo.md) (the value baseline becomes a critic, GAE estimates the advantage,
and PPO limits each update); [H2.3](h2_3_rlhf.md) (the same gradient with tokens as actions and a reward model's score as
the return); [L3.1](../L/l3_1_ml_coding_interviews.md) (implementing REINFORCE under time pressure); P11.

**References:** R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement
learning", *Machine Learning* 8, 229–256, 1992. R. S. Sutton, D. McAllester, S. Singh, Y. Mansour, "Policy Gradient
Methods for Reinforcement Learning with Function Approximation", NeurIPS 1999. R. S. Sutton and A. G. Barto,
*Reinforcement Learning: An Introduction*, 2nd edition, 2018, chapter 13 (VERIFY link:
http://incompleteideas.net/book/the-book-2nd.html). OpenAI, *Spinning Up in Deep RL*, "Intro to Policy Optimization"
(VERIFY link: https://spinningup.openai.com/).
