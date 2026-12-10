# Part H cheat sheet: Reinforcement learning

Two pages for the whole of Part H. Details, more code and more pitfalls are in the weekly sheets:
[H1 Value-based RL](w32_h1.md) · [H2 Policy-based RL](w33_h2.md).

## Formulas
| Name | Formula | Notes |
|---|---|---|
| Return | $G_t = r_{t+1} + \gamma G_{t+1}$ | bound $r_{\max}/(1-\gamma)$; horizon ≈ $1/(1-\gamma)$ |
| Values | $V^\pi(s) = \mathbb{E}_\pi[G_t \mid s]$, $Q^\pi(s,a)$, advantage $Q^\pi - V^\pi$ | terminal states worth 0 |
| Bellman optimality | $V^*(s) = \max_a[R(s,a) + \gamma\sum_{s'}p(s' \mid s,a)V^*(s')]$ | value iteration contracts by γ per sweep |
| Q-learning / SARSA | target $r + \gamma(1-d)\max_{a'}Q(s',a')$ / $r + \gamma(1-d)Q(s',a'_{\text{taken}})$ | off- / on-policy |
| DQN (Double) | $y = r + \gamma(1-d)Q(s', \arg\max_{a}Q(s',a;\boldsymbol\theta); \boldsymbol\theta^-)$, Huber loss | replay + target network |
| REINFORCE | $\nabla J \approx \sum_t (G_t - b(s_t))\nabla\log\pi(a_t \mid s_t)$ | baseline must not depend on $a$ |
| GAE | $\delta_t = r + \gamma(1-d_t)V' - V$; $A_t = \delta_t + \gamma\lambda(1-e_t)A_{t+1}$ | $d$ terminated, $e$ any end |
| PPO | $\min(\rho A, \operatorname{clip}(\rho, 1\pm\epsilon)A)$; approx KL $\mathbb{E}[(\rho-1) - \log\rho]$ | ε 0.2; log KL, clip fraction |
| RLHF | RM: $-\log\sigma(R_w - R_l)$; $r_t = -\beta(\log\pi - \log\pi_{\text{ref}}) + \mathbb{1}[t=T]R$ | optimum $\pi_{\text{ref}}e^{R/\beta}$ |
| Shaping | $F = \gamma\Phi(s') - \Phi(s)$ keeps the optimal policy | per-lap bonuses do not |

## Code
```python
V = (R + gamma * P @ V).max(axis=1)                                     # value iteration sweep
Q[s, a] += alpha * (r + gamma * (not terminated) * Q[s2].max() - Q[s, a])  # tabular Q-learning
with torch.no_grad(): y = r + gamma * (1 - term) * target_net(s2).max(1).values
loss = F.smooth_l1_loss(q_net(s).gather(1, a[:, None]).squeeze(1), y)   # DQN
w = (G - value(obs)).detach(); loss = -(w * dist.log_prob(a)).mean()    # REINFORCE with a baseline
pg = -torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()  # PPO
rewards = -beta * (logp_pol - logp_ref) * mask; rewards[rows, L - 1] += rm_score   # RLHF
```

## Defaults and rules of thumb
- Is it really sequential? If an action does not change the next situation, use a bandit or supervised learning.
- Choosing: tabular Q-learning for small discrete problems; DQN for discrete actions when data is expensive (off-policy
  replay); PPO as the robust default with a simulator and for RLHF; SAC/TD3 for continuous control with costly data.
- Truncated ≠ terminated: bootstrap after a time limit, never after a real end.
- Evaluate greedily on held-out seeds over ≥ 5 training seeds, with bands; check against a reference implementation
  (SB3) at matched settings to tell a bug from a hard problem. VERIFY (as of 2026-12) library defaults.
- Rewards are proxies: log an independent measure of the real goal and watch the gap; use a KL penalty when the reward is
  learned.

## Pitfalls
- `done = terminated or truncated` in a target; non-Markov state; ties always broken toward action 0.
- Reporting training return (exploration on) as performance; one seed; the best checkpoint of one run.
- DQN: targets with gradient, Q-values above the return bound unnoticed. REINFORCE: missing minus sign.
- PPO: no KL logging; GAE across episode boundaries; bootstrapping from the autoreset observation.
- RLHF: trusting the reward curve; β = 0; a reward model trained on one kind of mistake.
- Specification gaming: a respawning bonus, a step cost that makes ending early optimal.

## Interview one-liners
- **MDP / Bellman:** a state's value is the reward now plus the discounted value of where you land.
- **Q-learning:** value iteration from samples, off-policy. **DQN:** with a network, replay and a target network.
- **Policy gradient:** raise the log-probability of actions in proportion to how much better than expected they did.
- **PPO:** several epochs per batch, with the ratio clipped so the policy moves a little per update.
- **RLHF vs DPO:** RM + PPO with a KL leash, versus the same objective solved directly on pairs.
- **Reward hacking / Goodhart:** the optimizer finds where the proxy and the goal differ; measure the goal independently.
