# %% [markdown]
# # H2.2 exercise 2 solution: early stopping on approximate KL
# Run: uv run python answers/lessons/H/h2_2_actor_critic_ppo_ex2.py   (CPU, ~1 min)
# Three variants x 3 seeds on CartPole-v1, 50,000 steps each, batched as in labs/H/h2_2_actor_critic_ppo.py:
# clipped PPO, unclipped PPO with a constant learning rate, and the same plus early stopping (target_kl 0.02).

# %%
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np
import torch
from torch import nn

sys.stdout.reconfigure(encoding="utf-8")
T0 = time.perf_counter()
torch.set_num_threads(1)
SEEDS = (0, 1, 2)
TOTAL_STEPS = 50_000
TARGET_KL = 0.02


@dataclass(frozen=True)
class Config:
    """The lab's base PPO settings (labs/H/h2_2_actor_critic_ppo.py), plus target_kl."""

    n_envs: int = 4
    n_steps: int = 128
    epochs: int = 10
    minibatches: int = 4
    lr: float = 1e-3
    anneal_lr: bool = True
    gamma: float = 0.99
    lam: float = 0.95
    clip: float | None = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    target_kl: float | None = None  # None = never stop early


BASE = Config()
VARIANTS = {
    "PPO eps 0.2 (base)": dict(),
    "no clipping, constant lr": dict(clip=None, anneal_lr=False),
    "no clipping, constant lr, target_kl": dict(clip=None, anneal_lr=False, target_kl=TARGET_KL),
}
members = [(name, s) for name in VARIANTS for s in SEEDS]
cfgs = [replace(BASE, **VARIANTS[name]) for name, _ in members]
M = len(members)


def per_member(key: str, none_as: float = np.inf) -> torch.Tensor:
    """A Config field as a tensor over members (None -> none_as)."""
    return torch.tensor([none_as if getattr(c, key) is None else getattr(c, key) for c in cfgs])


# from labs/H/h2_2_actor_critic_ppo.py
class EnsembleMLP(nn.Module):
    """M independent tanh MLPs with orthogonal init. x (M, B, d_in) -> (M, B, d_out)."""

    def __init__(self, sizes: tuple[int, ...], out_gain: float, seeds: list[int], salt: int) -> None:
        super().__init__()
        self.Ws, self.bs = nn.ParameterList(), nn.ParameterList()
        for li, (d_in, d_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            W = torch.empty(len(seeds), d_in, d_out)
            gain = out_gain if li == len(sizes) - 2 else 2**0.5
            for m, seed in enumerate(seeds):
                W_t = torch.empty(d_out, d_in)
                nn.init.orthogonal_(W_t, gain, generator=torch.Generator().manual_seed(10_000 * seed + 100 * li + salt))
                W[m] = W_t.T
            self.Ws.append(nn.Parameter(W))
            self.bs.append(nn.Parameter(torch.zeros(len(seeds), 1, d_out)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (W, b) in enumerate(zip(self.Ws, self.bs)):
            x = torch.baddbmm(b, x, W)
            if i < len(self.Ws) - 1:
                x = torch.tanh(x)
        return x


# from labs/H/h2_2_actor_critic_ppo.py
class MemberAdam:
    """Adam per member, with a per-member learning rate and the option to skip a member's step."""

    def __init__(self, params: list[nn.Parameter], n_members: int, betas=(0.9, 0.999), eps: float = 1e-5) -> None:
        self.params, self.betas, self.eps = params, betas, eps
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = torch.zeros(n_members)

    @torch.no_grad()
    def step(self, lr: torch.Tensor, active: torch.Tensor) -> None:
        b1, b2 = self.betas
        self.t += active.float()
        bc1, bc2 = 1 - b1 ** self.t.clamp(min=1), 1 - b2 ** self.t.clamp(min=1)
        for p, m, v in zip(self.params, self.m, self.v):
            shape = (-1,) + (1,) * (p.dim() - 1)
            act = active.view(shape)
            m.copy_(torch.where(act, b1 * m + (1 - b1) * p.grad, m))
            v.copy_(torch.where(act, b2 * v + (1 - b2) * p.grad**2, v))
            update = (lr / bc1).view(shape) * m / ((v / bc2.view(shape)).sqrt() + self.eps)
            p.sub_(torch.where(act, update, torch.zeros_like(update)))


def clip_grad_norm_per_member(params: list[nn.Parameter], max_norm: float) -> None:
    """Scale each member's gradient so its global norm is <= max_norm."""
    norms = torch.sqrt(sum((p.grad.flatten(1) ** 2).sum(dim=1) for p in params))
    scale = torch.clamp(max_norm / (norms + 1e-6), max=1.0)
    for p in params:
        p.grad.mul_(scale.view(-1, *([1] * (p.grad.dim() - 1))))


def ppo_loss(logits, v, act, old_logp, adv, ret, old_v):
    """The lab's batched PPO loss (advantage normalization on; value clipping only for clipped members)."""
    clip = per_member("clip").float().view(M, 1)
    logp_all = torch.log_softmax(logits, -1)
    log_ratio = logp_all.gather(-1, act.unsqueeze(-1)).squeeze(-1) - old_logp
    ratio = log_ratio.exp()
    adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
    policy_obj = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
    v_clipped = old_v + torch.clamp(v - old_v, -clip, clip)
    value_loss = torch.where(torch.isfinite(clip.squeeze(1)),
                             0.5 * torch.max((v - ret) ** 2, (v_clipped - ret) ** 2).mean(1),
                             0.5 * ((v - ret) ** 2).mean(1))
    entropy = -(logp_all.exp() * logp_all).sum(-1).mean(1)
    loss = -policy_obj.mean(1) + BASE.vf_coef * value_loss - BASE.ent_coef * entropy
    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean(1)
    return loss.sum(), approx_kl, entropy.detach()


def train() -> dict:
    """Train all members; early-stopping members skip the rest of an update once a minibatch's approx KL > target."""
    N, T = BASE.n_envs, BASE.n_steps
    envs = gym.make_vec("CartPole-v1", num_envs=M * N, vectorization_mode="sync",
                        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})
    seeds = [s for _, s in members]
    obs_np, _ = envs.reset(seed=[1_000 * s + i for s in seeds for i in range(N)])
    actor = EnsembleMLP((4, BASE.hidden, BASE.hidden, 2), 0.01, seeds, salt=0)
    critic = EnsembleMLP((4, BASE.hidden, BASE.hidden, 1), 1.0, seeds, salt=1)
    params = list(actor.parameters()) + list(critic.parameters())
    opt = MemberAdam(params, M)
    gen = torch.Generator().manual_seed(0)
    lr0, anneal, target = per_member("lr").float(), per_member("anneal_lr"), per_member("target_kl").float()
    obs = torch.as_tensor(obs_np, dtype=torch.float32).view(M, N, 4)
    buf = {k: torch.zeros((T, M, N)) for k in ("logp", "val", "rew", "next_val", "term", "end")}
    obs_buf, act_buf = torch.zeros((T, M, N, 4)), torch.zeros((T, M, N), dtype=torch.long)
    ep_ret, episodes = np.zeros(M * N), [[] for _ in range(M)]
    n_updates = TOTAL_STEPS // (N * T)
    kl_log, ent_log, steps_taken, step = [], [], torch.zeros(M), 0
    for update in range(n_updates):
        lr = torch.where(anneal, lr0 * (1 - update / n_updates), lr0)
        for t in range(T):
            with torch.no_grad():
                probs = torch.softmax(actor(obs), -1)
                a = torch.multinomial(probs.view(M * N, -1), 1, generator=gen).view(M, N)
                logp, v = torch.log(probs.gather(-1, a.unsqueeze(-1)).squeeze(-1)), critic(obs).squeeze(-1)
            o2, r, te, tr, info = envs.step(a.view(-1).numpy())
            step += N
            ep_ret += r
            done = te | tr
            nxt = torch.as_tensor(o2, dtype=torch.float32).clone()
            for i in np.flatnonzero(done):
                nxt[i] = torch.as_tensor(info["final_obs"][i], dtype=torch.float32)
                episodes[i // N].append((step, ep_ret[i]))
                ep_ret[i] = 0.0
            with torch.no_grad():
                buf["next_val"][t] = critic(nxt.view(M, N, 4)).squeeze(-1)
            obs_buf[t], act_buf[t], buf["logp"][t], buf["val"][t] = obs, a, logp, v
            buf["rew"][t] = torch.as_tensor(r, dtype=torch.float32).view(M, N)
            buf["term"][t] = torch.as_tensor(te, dtype=torch.float32).view(M, N)
            buf["end"][t] = torch.as_tensor(done, dtype=torch.float32).view(M, N)
            obs = torch.as_tensor(o2, dtype=torch.float32).view(M, N, 4)
        adv, running = torch.zeros_like(buf["rew"]), torch.zeros(M, N)
        for t in range(T - 1, -1, -1):  # GAE, as gae_batched in the lab
            delta = buf["rew"][t] + BASE.gamma * buf["next_val"][t] * (1 - buf["term"][t]) - buf["val"][t]
            running = delta + BASE.gamma * BASE.lam * (1 - buf["end"][t]) * running
            adv[t] = running
        ret = adv + buf["val"]
        flat = lambda x: x.transpose(0, 1).reshape(M, T * N, *x.shape[3:])
        b_obs, b_act, b_logp, b_adv, b_ret, b_val = (flat(x) for x in (obs_buf, act_buf, buf["logp"], adv, ret,
                                                                       buf["val"]))
        mb = (T * N) // BASE.minibatches
        active = torch.ones(M, dtype=torch.bool)
        kls, ents = [], []
        for epoch in range(BASE.epochs):
            perm = torch.randperm(T * N, generator=gen)
            for k in range(BASE.minibatches):
                if not active.any():
                    break
                idx = perm[k * mb:(k + 1) * mb]
                loss, kl, ent = ppo_loss(actor(b_obs[:, idx]), critic(b_obs[:, idx]).squeeze(-1), b_act[:, idx],
                                         b_logp[:, idx], b_adv[:, idx], b_ret[:, idx], b_val[:, idx])
                # Early stopping: a member whose KL already passed its target takes no step on this minibatch and
                # none for the rest of this update (SB3's target_kl rule uses 1.5 x target; the idea is the same).
                active &= ~(kl > target)
                for p in params:
                    p.grad = None
                loss.backward()
                clip_grad_norm_per_member(params, BASE.max_grad_norm)
                opt.step(lr, active)
                steps_taken += active.float()
                kls.append(torch.where(active, kl, torch.full_like(kl, np.nan)).numpy())
                ents.append(ent.numpy())
        kl_log.append(np.nanmax(np.stack(kls), axis=0))  # the largest KL reached in this update (after a step)
        ent_log.append(np.mean(np.stack(ents), axis=0))
    envs.close()
    return {"episodes": episodes, "kl": np.array(kl_log), "entropy": np.array(ent_log), "steps": steps_taken.numpy(),
            "max_steps": n_updates * BASE.epochs * BASE.minibatches}


def curve(episodes: list[tuple[int, float]], grid: np.ndarray, window: int = 20) -> np.ndarray:
    """Mean return of the last `window` episodes finished by each step of grid."""
    ends, rets = np.array([e for e, _ in episodes]), np.array([r for _, r in episodes])
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        k = np.searchsorted(ends, g, side="right")
        out[i] = rets[max(0, k - window):k].mean() if k else np.nan
    return out


res = train()
grid = np.arange(10_000, TOTAL_STEPS + 1, 10_000)
print(f"{'variant':36} | training return (mean of 3 seeds) at 10k..50k | per seed at 50k | largest approx KL "
      f"per seed | entropy (last 5) | minibatch steps taken")
for name in VARIANTS:
    idx = [i for i, (n, _) in enumerate(members) if n == name]
    c = np.array([curve(res["episodes"][i], grid) for i in idx])
    print(f"{name:36} | {' '.join(f'{x:6.1f}' for x in c.mean(0)):45} | {' '.join(f'{x:4.0f}' for x in c[:, -1]):15} | "
          f"{' '.join(f'{x:6.3f}' for x in np.nanmax(res['kl'][:, idx], axis=0)):24} | "
          f"{res['entropy'][-5:, idx].mean():16.3f} | {res['steps'][idx].mean():,.0f} of {res['max_steps']:,}")
print(f"~ elapsed {time.perf_counter() - T0:.0f} s")
