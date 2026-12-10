# %% [markdown]
# # H2.2 Actor–critic and PPO: advantage estimation and the clipped objective — lab
# Lesson: lessons/H/h2_2_actor_critic_ppo.md
# Run: uv run python labs/H/h2_2_actor_critic_ppo.py   (CPU, defaults: ~3.5 min)
# GPU: no (the bottleneck is stepping CartPole in Python; GPU_SCALE is meant for a free Colab/Kaggle CPU session)

# %%
from __future__ import annotations

import os
import sys
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

# OpenBLAS's default thread count oversubscribes this hybrid laptop CPU (measured 2026-12); four threads avoid it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from torch import nn

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()


def repo_root() -> Path:
    """Find the course folder (works under `uv run` and in VS Code cells)."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run labs from inside the ai-ml-course folder.")


ROOT = repo_root()
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "h2_2"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "H" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings. PPO with small MLPs is limited by stepping the environment, so run GPU_SCALE in a
# free Colab/Kaggle *CPU* session (LunarLander needs `uv sync --group box2d`, or `pip install "gymnasium[box2d]"` there).
GPU_SCALE = False
ENV_ID = "LunarLander-v3" if GPU_SCALE else "CartPole-v1"  # VERIFY (as of 2026-12) the LunarLander version suffix
SEEDS = (0, 1, 2, 3, 4) if GPU_SCALE else (0, 1, 2)
TOTAL_STEPS = 500_000 if GPU_SCALE else 50_000  # environment steps per run, summed over the parallel environments
SB3_SEEDS = SEEDS


@dataclass(frozen=True)
class Config:
    """PPO settings; the defaults are the lab's base run."""

    n_envs: int = 4
    n_steps: int = 128  # steps per environment per rollout -> rollout of n_envs x n_steps = 512 transitions
    epochs: int = 10  # passes over each rollout
    minibatches: int = 4  # rollout split into this many minibatches per pass (128 transitions each)
    lr: float = 1e-3
    anneal_lr: bool = True  # linearly to 0 over training
    gamma: float = 0.99
    lam: float = 0.95  # GAE lambda
    clip: float | None = 0.2  # epsilon; None = no clipping at all
    clip_value: bool = True  # clip the value update to +/- clip around the old value prediction
    norm_adv: bool = True  # normalize advantages per minibatch
    ortho_init: bool = True  # orthogonal initialization (gains sqrt(2), 0.01 for the policy head, 1 for the value)
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64


BASE = Config()
torch.set_num_threads(1)  # tiny networks: one thread avoids threading overhead (measured faster on this laptop)
print(f"~ torch {torch.__version__}, gymnasium {gym.__version__}, stable-baselines3 {stable_baselines3.__version__}, "
      f"device {DEVICE} (CPU is used: the environment, not the network, is the bottleneck)")

# %%
# Worked example by hand: GAE on 4 steps, and the clipped objective on four (ratio, advantage) pairs.
section("worked example by hand")


def gae(rewards: FloatArray, values: FloatArray, next_values: FloatArray, terminated: FloatArray,
        episode_end: FloatArray, gamma: float, lam: float) -> tuple[FloatArray, FloatArray]:
    """Generalized advantage estimation for one environment's rollout. All inputs (T,).

    next_values[t] is V(s_{t+1}) (for the last step: the value of the state after the rollout, or of the final state
    of an episode that was truncated). terminated[t] = 1 removes the bootstrap; episode_end[t] = 1 (terminated or
    truncated) stops the advantage from flowing back across an episode boundary. Returns (advantages, value targets).
    """
    T = len(rewards)
    adv = np.zeros(T)
    running = 0.0
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        running = delta + gamma * lam * (1.0 - episode_end[t]) * running
        adv[t] = running
    return adv, adv + values


r_h = np.array([1.0, 0.0, 0.0, 1.0])
v_h = np.array([1.0, 1.0, 1.0, 1.0])
nv_h = np.array([1.0, 1.0, 1.0, 0.0])  # V(s_{t+1}); the episode terminates after step 4
term_h = np.array([0.0, 0.0, 0.0, 1.0])
gamma_h = 0.5
deltas = r_h + gamma_h * nv_h * (1 - term_h) - v_h
print(f"rewards {r_h.tolist()}, values {v_h.tolist()}, gamma {gamma_h}, terminated after step 4")
print(f"TD errors delta_t = r_t + gamma V(s_t+1) - V(s_t) = {deltas.tolist()}")
for lam_h in (0.0, 0.5, 1.0):
    adv_h, ret_h = gae(r_h, v_h, nv_h, term_h, term_h, gamma_h, lam_h)
    print(f"lambda {lam_h}: advantages {np.round(adv_h, 5).tolist()}  value targets {np.round(ret_h, 5).tolist()}")
G_h = np.array([1 + 0.5**3, 0.5**2, 0.5, 1.0])
print(f"check: lambda 1 advantages = discounted return - V = {(G_h - v_h).tolist()}")
eps_h = 0.2
print(f"clipped objective, epsilon {eps_h}: min(rho A, clip(rho, {1 - eps_h}, {1 + eps_h}) A)")
for rho, A in ((1.5, 2.0), (0.9, 2.0), (0.5, -1.0), (1.5, -1.0)):
    unclipped, clipped = rho * A, np.clip(rho, 1 - eps_h, 1 + eps_h) * A
    obj = min(unclipped, clipped)
    grad_flows = obj == unclipped and not (clipped == unclipped and rho != np.clip(rho, 1 - eps_h, 1 + eps_h))
    print(f"  rho {rho}, A {A:+.0f}: rho A = {unclipped:+.2f}, clipped = {clipped:+.2f}, objective {obj:+.2f}, "
          f"gradient {'flows (d/d rho = A)' if grad_flows else 'is zero (clipped)'}")
ratios_h = np.array([0.9, 1.0, 1.2])
print(f"approximate KL for ratios {ratios_h.tolist()}: mean((rho - 1) - log rho) = "
      f"{np.mean((ratios_h - 1) - np.log(ratios_h)):.5f}")

# %%
# The environment and the vector API.
section(f"data: {ENV_ID}, {BASE.n_envs} environments with Gymnasium's vector API")


def make_envs(n: int, seed: int) -> gym.vector.VectorEnv:
    """n copies of the environment stepped together. SAME_STEP autoreset: when an episode ends, step() returns the
    first observation of the next episode, and the last observation of the old one is in info["final_obs"]."""
    envs = gym.make_vec(ENV_ID, num_envs=n, vectorization_mode="sync",
                        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})
    envs.reset(seed=seed)  # seeds env i with seed + i
    return envs


demo = make_envs(BASE.n_envs, SEED)
print(f"single observation space {demo.single_observation_space.shape}, actions {demo.single_action_space.n}; "
      f"batched observation {demo.observation_space.shape}")
obs_d, _ = demo.reset(seed=SEED)
ends = 0
for _ in range(60):
    obs_d, r_d, te_d, tr_d, info_d = demo.step(np.ones(BASE.n_envs, dtype=np.int64))  # always push right: falls fast
    if (te_d | tr_d).any():
        ends += int((te_d | tr_d).sum())
        k = int(np.flatnonzero(te_d | tr_d)[0])
        final_k = info_d["final_obs"][k]
print(f"after 60 steps of 'always push right': {ends} episodes ended; on the last end, step() returned the new "
      f"episode's first observation and info['final_obs'] held the old one: pole angle {final_k[2]:.3f} rad "
      f"(beyond the 0.2095 limit)")
demo.close()

# %%
# From scratch: the single-agent pieces (the loss, GAE over a batch of environments, Adam), each checked.
section("from scratch: PPO loss, batched GAE and a per-run Adam")


def ppo_loss(logits: torch.Tensor, v: torch.Tensor, act: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor,
             ret: torch.Tensor, old_v: torch.Tensor, clip: float | None, clip_value: bool, norm_adv: bool,
             ent_coef: float, vf_coef: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """PPO loss on one minibatch for ONE agent. logits (B, |A|); v, act, old_logp, adv, ret, old_v (B,).
    -> loss to minimize, diagnostics."""
    logp_all = torch.log_softmax(logits, -1)
    logp = logp_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    log_ratio = logp - old_logp
    ratio = log_ratio.exp()  # rho_t = pi_theta(a_t|s_t) / pi_old(a_t|s_t)
    if norm_adv:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    if clip is None:
        policy_obj = ratio * adv
    else:
        policy_obj = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
    if clip_value and clip is not None:
        v_clipped = old_v + torch.clamp(v - old_v, -clip, clip)
        value_loss = 0.5 * torch.max((v - ret) ** 2, (v_clipped - ret) ** 2).mean()
    else:
        value_loss = 0.5 * ((v - ret) ** 2).mean()
    entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
    loss = -policy_obj.mean() + vf_coef * value_loss - ent_coef * entropy
    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean()  # estimates KL(pi_old || pi_theta), never negative
        clip_frac = ((ratio - 1).abs() > (clip if clip is not None else np.inf)).float().mean()
    return loss, {"approx_kl": approx_kl, "clip_frac": clip_frac, "entropy": entropy.detach(),
                  "max_ratio": ratio.max().detach()}


def gae_batched(rew: torch.Tensor, val: torch.Tensor, next_val: torch.Tensor, term: torch.Tensor, end: torch.Tensor,
                gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """gae() for every environment at once. Inputs (T, ...) with time first -> advantages, value targets (T, ...)."""
    adv = torch.zeros_like(rew)
    running = torch.zeros_like(rew[0])
    for t in range(rew.shape[0] - 1, -1, -1):
        delta = rew[t] + gamma * next_val[t] * (1 - term[t]) - val[t]
        running = delta + gamma * lam * (1 - end[t]) * running
        adv[t] = running
    return adv, adv + val


chk = np.random.default_rng(SEED)
T_c, N_c = 50, 3
rew_c, val_c, nval_c = chk.normal(size=(T_c, N_c)), chk.normal(size=(T_c, N_c)), chk.normal(size=(T_c, N_c))
end_c = (chk.random((T_c, N_c)) < 0.1).astype(float)
term_c = end_c * (chk.random((T_c, N_c)) < 0.5)  # some episode ends are time limits (truncated), not terminal
adv_t, _ = gae_batched(*(torch.as_tensor(x) for x in (rew_c, val_c, nval_c, term_c, end_c)), 0.99, 0.95)
for i in range(N_c):
    np.testing.assert_allclose(adv_t[:, i].numpy(), gae(rew_c[:, i], val_c[:, i], nval_c[:, i], term_c[:, i],
                                                        end_c[:, i], 0.99, 0.95)[0], rtol=1e-10)
print(f"batched GAE over {N_c} environments x {T_c} steps (with terminated and truncated ends) = per-environment "
      f"gae(): OK")


class MemberAdam:
    """Adam for parameters stacked along a leading 'member' dimension (one PPO run per member), with a learning rate
    per member and the option to skip a member's step entirely (its moments and step count stay unchanged)."""

    def __init__(self, params: list[nn.Parameter], n_members: int, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-5) -> None:
        self.params, self.betas, self.eps = params, betas, eps
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = torch.zeros(n_members)

    @torch.no_grad()
    def step(self, lr: torch.Tensor, active: torch.Tensor) -> None:
        """lr (M,) learning rates; active (M,) bool, False = this member does not update now."""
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


w_mine = nn.Parameter(torch.randn(1, 5, generator=torch.Generator().manual_seed(SEED)))
w_torch = nn.Parameter(w_mine.detach().clone().squeeze(0))
mine_opt, torch_opt = MemberAdam([w_mine], 1), torch.optim.Adam([w_torch], lr=1e-2, eps=1e-5)
for k in range(20):
    target = torch.linspace(-1, 1, 5) * (k % 3)
    for w in (w_mine, w_torch):
        w.grad = None
    ((w_mine[0] - target) ** 2).sum().backward()
    ((w_torch - target) ** 2).sum().backward()
    mine_opt.step(torch.tensor([1e-2]), torch.tensor([True]))
    torch_opt.step()
np.testing.assert_allclose(w_mine[0].detach().numpy(), w_torch.detach().numpy(), rtol=1e-5, atol=1e-7)
print("MemberAdam after 20 steps = torch.optim.Adam (lr 1e-2, eps 1e-5): OK")

# %%
# With PyTorch: nine variants x 3 seeds, trained together. Each member is one (variant, seed) run with its own
# networks, environments, Adam state and learning-rate schedule; the batched maths is the single-agent maths above with
# a leading member dimension.
VARIANTS = {
    "actor-critic (1 pass, no clip)": dict(epochs=1, clip=None),
    "PPO eps 0.1": dict(clip=0.1),
    "PPO eps 0.2 (base)": dict(),
    "PPO eps 0.3": dict(clip=0.3),
    "PPO no clipping": dict(clip=None),
    "PPO no clipping, constant lr": dict(clip=None, anneal_lr=False),
    "base, no advantage norm": dict(norm_adv=False),
    "base, no value clipping": dict(clip_value=False),
    "base, no lr annealing": dict(anneal_lr=False),
    "base, no orthogonal init": dict(ortho_init=False),
}
members = [(name, seed) for name in VARIANTS for seed in SEEDS]
cfgs = [replace(BASE, **VARIANTS[name]) for name, _ in members]
M = len(members)
section(f"PPO on {ENV_ID}: {len(VARIANTS)} variants x {len(SEEDS)} seeds, {TOTAL_STEPS:,} steps each")


class EnsembleMLP(nn.Module):
    """M independent tanh MLPs. x (M, B, d_in) -> (M, B, d_out). Per member: orthogonal init with the given output
    gain, or PyTorch's nn.Linear default (uniform in +/- 1/sqrt(d_in))."""

    def __init__(self, sizes: tuple[int, ...], out_gain: float, seeds: list[int], ortho: list[bool], salt: int) -> None:
        super().__init__()
        self.Ws, self.bs = nn.ParameterList(), nn.ParameterList()
        n_layers = len(sizes) - 1
        for li, (d_in, d_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            W, b = torch.empty(len(seeds), d_in, d_out), torch.zeros(len(seeds), 1, d_out)
            gain = out_gain if li == n_layers - 1 else 2**0.5
            for m, (seed, o) in enumerate(zip(seeds, ortho)):
                g = torch.Generator().manual_seed(10_000 * seed + 100 * li + salt)
                if o:
                    W_t = torch.empty(d_out, d_in)  # nn.Linear's (out, in) layout, as in the single-agent version
                    nn.init.orthogonal_(W_t, gain, generator=g)
                    W[m] = W_t.T
                else:
                    bound = 1 / np.sqrt(d_in)
                    W[m].uniform_(-bound, bound, generator=g)
                    b[m].uniform_(-bound, bound, generator=g)
            self.Ws.append(nn.Parameter(W))
            self.bs.append(nn.Parameter(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (W, b) in enumerate(zip(self.Ws, self.bs)):
            x = torch.baddbmm(b, x, W)  # (M, B, d_in) @ (M, d_in, d_out) + (M, 1, d_out)
            if i < len(self.Ws) - 1:
                x = torch.tanh(x)
        return x


# from labs/H/h1_4_dqn.py
def clip_grad_norm_per_member(params: list[nn.Parameter], max_norm: float) -> torch.Tensor:
    """Scale each member's gradient (leading dim M) so its global norm is <= max_norm."""
    norms = torch.sqrt(sum((p.grad.flatten(1) ** 2).sum(dim=1) for p in params))  # (M,)
    scale = torch.clamp(max_norm / (norms + 1e-6), max=1.0)
    for p in params:
        p.grad.mul_(scale.view(-1, *([1] * (p.grad.dim() - 1))))
    return norms


def per_member(key: str) -> torch.Tensor:
    """A Config field as a tensor over members (clip None -> inf)."""
    vals = [getattr(c, key) for c in cfgs]
    if key == "clip":
        vals = [np.inf if v is None else v for v in vals]
    return torch.tensor(vals)


def ensemble_ppo_loss(logits: torch.Tensor, v: torch.Tensor, act: torch.Tensor, old_logp: torch.Tensor,
                      adv: torch.Tensor, ret: torch.Tensor, old_v: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """ppo_loss for all members at once. logits (M, B, |A|); the rest (M, B). -> sum of members' losses, (M,) stats."""
    clip = per_member("clip").float().view(M, 1)
    logp_all = torch.log_softmax(logits, -1)
    logp = logp_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    log_ratio = logp - old_logp
    ratio = log_ratio.exp()
    adv_n = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
    adv = torch.where(per_member("norm_adv").view(M, 1), adv_n, adv)
    policy_obj = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)  # clip inf = no clipping
    v_clipped = old_v + torch.clamp(v - old_v, -clip, clip)
    vl_clip = 0.5 * torch.max((v - ret) ** 2, (v_clipped - ret) ** 2).mean(1)
    vl_plain = 0.5 * ((v - ret) ** 2).mean(1)
    use_vclip = per_member("clip_value") & torch.isfinite(per_member("clip"))
    value_loss = torch.where(use_vclip, vl_clip, vl_plain)
    entropy = -(logp_all.exp() * logp_all).sum(-1).mean(1)
    loss = -policy_obj.mean(1) + BASE.vf_coef * value_loss - BASE.ent_coef * entropy  # (M,)
    with torch.no_grad():
        stats = {"approx_kl": ((ratio - 1) - log_ratio).mean(1), "clip_frac": ((ratio - 1).abs() > clip).float().mean(1),
                 "entropy": entropy.detach(), "max_ratio": ratio.max(1).values}
    return loss.sum(), stats


# The batched loss must equal the single-agent loss for every member (random minibatch, random networks).
_lg, _v = torch.randn(M, 16, 2, generator=torch.Generator().manual_seed(1)), torch.randn(M, 16)
_act = torch.randint(0, 2, (M, 16), generator=torch.Generator().manual_seed(2))
_olp, _adv, _ret, _ov = (torch.randn(M, 16, generator=torch.Generator().manual_seed(s)) * 0.3 for s in (3, 4, 5, 6))
_olp = torch.log_softmax(_lg + 0.3 * _olp.unsqueeze(-1), -1).gather(-1, _act.unsqueeze(-1)).squeeze(-1)
_, ens_stats = ensemble_ppo_loss(_lg, _v, _act, _olp, _adv, _ret, _ov)
ens_each = []
for m, c in enumerate(cfgs):
    l_m, s_m = ppo_loss(_lg[m], _v[m], _act[m], _olp[m], _adv[m], _ret[m], _ov[m], c.clip, c.clip_value, c.norm_adv,
                        BASE.ent_coef, BASE.vf_coef)
    ens_each.append(l_m.item())
    np.testing.assert_allclose(ens_stats["approx_kl"][m].item(), s_m["approx_kl"].item(), rtol=1e-5)
ens_total, _ = ensemble_ppo_loss(_lg, _v, _act, _olp, _adv, _ret, _ov)
np.testing.assert_allclose(ens_total.item(), sum(ens_each), rtol=1e-5)
print(f"batched loss for {M} members = sum of the single-agent ppo_loss of each member: OK")


def train_members(total_steps: int) -> dict:
    """Train all M members for total_steps environment steps each."""
    seeds = [s for _, s in members]
    ortho = [c.ortho_init for c in cfgs]
    N, T = BASE.n_envs, BASE.n_steps
    envs = make_envs(M * N, 0)  # member m owns environments m*N ... m*N + N - 1
    obs_np, _ = envs.reset(seed=[1_000 * s + i for s in seeds for i in range(N)])
    d, n_actions = envs.single_observation_space.shape[0], envs.single_action_space.n
    actor = EnsembleMLP((d, BASE.hidden, BASE.hidden, n_actions), 0.01, seeds, ortho, salt=0)
    critic = EnsembleMLP((d, BASE.hidden, BASE.hidden, 1), 1.0, seeds, ortho, salt=1)
    params = list(actor.parameters()) + list(critic.parameters())
    opt = MemberAdam(params, M)
    gen = torch.Generator().manual_seed(SEED)
    lr0, anneal, epochs = per_member("lr").float(), per_member("anneal_lr"), per_member("epochs")
    obs = torch.as_tensor(obs_np, dtype=torch.float32).view(M, N, d)
    buf = {k: torch.zeros((T, M, N)) for k in ("logp", "val", "rew", "next_val", "term", "end")}
    obs_buf, act_buf = torch.zeros((T, M, N, d)), torch.zeros((T, M, N), dtype=torch.long)
    ep_ret = np.zeros(M * N)
    episodes: list[list[tuple[int, float]]] = [[] for _ in range(M)]
    log = {k: [] for k in ("step", "approx_kl", "clip_frac", "entropy", "max_ratio")}
    n_updates = total_steps // (N * T)
    step = 0
    for update in range(n_updates):
        lr = torch.where(anneal, lr0 * (1 - update / n_updates), lr0)
        for t in range(T):
            with torch.no_grad():
                logits = actor(obs)  # (M, N, |A|)
                v = critic(obs).squeeze(-1)  # (M, N)
                probs = torch.softmax(logits, -1)
                a = torch.multinomial(probs.view(M * N, -1), 1, generator=gen).view(M, N)
                logp = torch.log(probs.gather(-1, a.unsqueeze(-1)).squeeze(-1))
            o2, r, te, tr, info = envs.step(a.view(-1).numpy())
            step += N
            ep_ret += r
            done = te | tr
            nxt = torch.as_tensor(o2, dtype=torch.float32).clone()
            for i in np.flatnonzero(done):  # SAME_STEP autoreset: the old episode's last state is in info
                nxt[i] = torch.as_tensor(info["final_obs"][i], dtype=torch.float32)
                episodes[i // N].append((step, ep_ret[i]))
                ep_ret[i] = 0.0
            with torch.no_grad():
                buf["next_val"][t] = critic(nxt.view(M, N, d)).squeeze(-1)  # V(s_t+1), bootstrapped unless terminated
            obs_buf[t], act_buf[t] = obs, a
            buf["logp"][t], buf["val"][t] = logp, v
            buf["rew"][t] = torch.as_tensor(r, dtype=torch.float32).view(M, N)
            buf["term"][t] = torch.as_tensor(te, dtype=torch.float32).view(M, N)
            buf["end"][t] = torch.as_tensor(done, dtype=torch.float32).view(M, N)
            obs = torch.as_tensor(o2, dtype=torch.float32).view(M, N, d)
        adv, ret = gae_batched(buf["rew"], buf["val"], buf["next_val"], buf["term"], buf["end"], BASE.gamma, BASE.lam)
        flat = lambda x: x.transpose(0, 1).reshape(M, T * N, *x.shape[3:])  # (T, M, N, ...) -> (M, T*N, ...)
        b_obs, b_act, b_logp, b_adv, b_ret, b_val = (flat(x) for x in (obs_buf, act_buf, buf["logp"], adv, ret,
                                                                       buf["val"]))
        mb = (T * N) // BASE.minibatches
        stats_upd = []
        for epoch in range(BASE.epochs):
            active = epochs > epoch  # the actor-critic members make one pass only
            perm = torch.randperm(T * N, generator=gen)
            for k in range(BASE.minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                loss, stats = ensemble_ppo_loss(actor(b_obs[:, idx]), critic(b_obs[:, idx]).squeeze(-1),
                                                b_act[:, idx], b_logp[:, idx], b_adv[:, idx], b_ret[:, idx],
                                                b_val[:, idx])
                for p in params:
                    p.grad = None
                loss.backward()
                clip_grad_norm_per_member(params, BASE.max_grad_norm)
                opt.step(lr, active)
                stats_upd.append({k_: torch.where(active, v_, torch.full_like(v_, np.nan)) for k_, v_ in
                                  stats.items()})
        log["step"].append(step)
        for k_ in ("approx_kl", "clip_frac", "entropy"):
            log[k_].append(np.nanmean(np.stack([s[k_].numpy() for s in stats_upd]), axis=0))
        log["max_ratio"].append(np.nanmax(np.stack([s["max_ratio"].numpy() for s in stats_upd]), axis=0))
        if (update + 1) % 20 == 0:
            print(f"~ update {update + 1}/{n_updates}, step {step:,}", flush=True)
    envs.close()
    return {"episodes": episodes, "log": {k: np.array(v) for k, v in log.items()}, "actor": actor}


@torch.no_grad()
def greedy_eval(actor: EnsembleMLP, n_episodes: int, seed_offset: int) -> np.ndarray:
    """Greedy (argmax) episodes for every member on the same start states. -> returns (M, n_episodes)."""
    envs = [gym.make(ENV_ID) for _ in range(M)]
    out = np.zeros((M, n_episodes))
    for ep in range(n_episodes):
        obs = np.stack([e.reset(seed=seed_offset + ep)[0] for e in envs]).astype(np.float32)
        alive = np.ones(M, dtype=bool)
        while alive.any():
            acts = actor(torch.as_tensor(obs).unsqueeze(1)).squeeze(1).argmax(-1).numpy()
            for m in np.flatnonzero(alive):
                o2, r, te, tr, _ = envs[m].step(int(acts[m]))
                out[m, ep] += r
                obs[m] = o2
                alive[m] = not (te or tr)
    return out


t_train = time.perf_counter()
res = train_members(TOTAL_STEPS)
print(f"~ trained {M} runs x {TOTAL_STEPS:,} steps in {time.perf_counter() - t_train:.0f} s")
final_eval = greedy_eval(res["actor"], 10, seed_offset=70_000)


# from labs/H/h1_4_dqn.py
def curve_on_grid(episodes: list[tuple[int, float]], grid: np.ndarray, window: int = 20) -> FloatArray:
    """Mean return of the last `window` episodes finished by each step of `grid` (NaN before any episode)."""
    ends = np.array([e for e, _ in episodes])
    rets = np.array([r for _, r in episodes])
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        k = np.searchsorted(ends, g, side="right")
        if k > 0:
            out[i] = rets[max(0, k - window):k].mean()
    return out


GRID = np.arange(2_000, TOTAL_STEPS + 1, 2_000)
marks = [k for k, g in enumerate(GRID) if g % (TOTAL_STEPS // 5) == 0]
print(f"{'variant':31} | training return (mean of seeds) at {', '.join(f'{GRID[k] // 1000}k' for k in marks):22} | "
      f"greedy eval per seed | approx KL | clip frac | max ratio")
summary = {}
for name in VARIANTS:
    idx = [i for i, (n, _) in enumerate(members) if n == name]
    curves = np.array([curve_on_grid(res["episodes"][i], GRID) for i in idx])
    kl = res["log"]["approx_kl"][:, idx]
    summary[name] = {"curves": curves, "eval": final_eval[idx].mean(axis=1), "kl": kl,
                     "clip_frac": res["log"]["clip_frac"][:, idx], "max_ratio": res["log"]["max_ratio"][:, idx]}
    print(f"{name:31} | {' '.join(f'{x:6.1f}' for x in curves.mean(axis=0)[marks]):48} | "
          f"{' '.join(f'{x:5.0f}' for x in summary[name]['eval']):20} | {np.nanmean(kl):9.4f} | "
          f"{np.nanmean(summary[name]['clip_frac']):9.3f} | {np.nanmax(summary[name]['max_ratio']):9.1f}")
for name in ("PPO eps 0.2 (base)", "PPO no clipping", "PPO no clipping, constant lr"):
    c = summary[name]["curves"]
    print(f"{name}: per seed, peak training return {' '.join(f'{x:.0f}' for x in np.nanmax(c, axis=1))} -> at the end "
          f"{' '.join(f'{x:.0f}' for x in c[:, -1])}; largest approx KL in one update "
          f"{' '.join(f'{x:.3f}' for x in np.nanmax(summary[name]['kl'], axis=0))}")
mean_ent = {name: np.nanmean(res["log"]["entropy"][-5:, [i for i, (n, _) in enumerate(members) if n == name]])
            for name in ("PPO eps 0.2 (base)", "PPO no clipping", "PPO no clipping, constant lr")}
print(f"policy entropy over the last 5 updates (ln 2 = {np.log(2):.3f} is uniform): "
      + ", ".join(f"{k} {v:.3f}" for k, v in mean_ent.items()))

# %%
# With stable-baselines3: PPO with matched settings, as a reference implementation. SB3's value clipping is a different
# formula (it clips the prediction and takes a plain MSE, no max), and its value loss has no 1/2, so the matched
# comparison is SB3 without value clipping and vf_coef / 2 against our "base, no value clipping". VERIFY (as of 2026-12).
section("check against stable-baselines3 PPO")
MATCH = "base, no value clipping"
sb3_curves, sb3_eval = [], []
t_sb3 = time.perf_counter()
for seed in SB3_SEEDS:
    env = make_vec_env(ENV_ID, n_envs=BASE.n_envs, seed=1_000 * seed)
    model = PPO("MlpPolicy", env, learning_rate=lambda progress: BASE.lr * progress, n_steps=BASE.n_steps,
                batch_size=BASE.n_envs * BASE.n_steps // BASE.minibatches, n_epochs=BASE.epochs, gamma=BASE.gamma,
                gae_lambda=BASE.lam, clip_range=BASE.clip, clip_range_vf=None, normalize_advantage=True,
                ent_coef=BASE.ent_coef, vf_coef=BASE.vf_coef / 2, max_grad_norm=BASE.max_grad_norm,
                policy_kwargs=dict(net_arch=dict(pi=[BASE.hidden, BASE.hidden], vf=[BASE.hidden, BASE.hidden])),
                seed=seed, device="cpu", verbose=0)
    model.learn(total_timesteps=TOTAL_STEPS)
    eps_sb3: list[tuple[int, float]] = []
    lengths = [env.get_attr("episode_lengths", i)[0] for i in range(BASE.n_envs)]  # SB3's Monitor wrappers
    returns = [env.get_attr("episode_returns", i)[0] for i in range(BASE.n_envs)]
    for L_i, R_i in zip(lengths, returns):  # environment i's episode ends, converted to global step counts
        eps_sb3 += [(int(e) * BASE.n_envs, r) for e, r in zip(np.cumsum(L_i), R_i)]
    sb3_curves.append(curve_on_grid(sorted(eps_sb3), GRID))
    ev_env = gym.make(ENV_ID)
    rets = []
    for ep in range(10):
        o, _ = ev_env.reset(seed=70_000 + ep)
        done, tot = False, 0.0
        while not done:
            act, _ = model.predict(o, deterministic=True)
            o, r, te, tr, _ = ev_env.step(int(act))
            tot += r
            done = te or tr
        rets.append(tot)
    sb3_eval.append(np.mean(rets))
print(f"~ stable-baselines3: {len(SB3_SEEDS)} seeds x {TOTAL_STEPS:,} steps in {time.perf_counter() - t_sb3:.0f} s")
sb3_arr = np.array(sb3_curves)
ours = summary[MATCH]["curves"]
print(f"training return (mean of {len(SEEDS)} seeds, +/- std) at steps {', '.join(f'{GRID[k] // 1000}k' for k in marks)}:")
for label, c in (("ours (no value clip)", ours), ("stable-baselines3", sb3_arr)):
    print(f"  {label:20}: " + "  ".join(f"{np.nanmean(c[:, k]):6.1f} +/- {np.nanstd(c[:, k]):5.1f}" for k in marks))
print(f"greedy eval at the end (10 episodes, same start states), per seed: ours "
      f"{' '.join(f'{x:.0f}' for x in summary[MATCH]['eval'])}; stable-baselines3 "
      f"{' '.join(f'{x:.0f}' for x in sb3_eval)}")
gap = np.abs(np.nanmean(ours, axis=0) - np.nanmean(sb3_arr, axis=0))
band = np.nanstd(ours, axis=0) + np.nanstd(sb3_arr, axis=0)
print(f"mean training curves within the sum of the two seed std bands at {int((gap <= band).sum())} of {len(GRID)} "
      f"checkpoints")

# %%
# Key plot: training curves for the clipping sweep, and the approximate KL per update.
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 4.2), dpi=110)
styles = {"actor-critic (1 pass, no clip)": ":", "PPO eps 0.1": "--", "PPO eps 0.2 (base)": "-", "PPO eps 0.3": "-.",
          "PPO no clipping, constant lr": (0, (1, 2))}
steps_log = res["log"]["step"]
for name, ls in styles.items():
    c = summary[name]["curves"]
    m_, s_ = np.nanmean(c, axis=0), np.nanstd(c, axis=0)
    ax0.plot(GRID, m_, linestyle=ls, label=name)
    ax0.fill_between(GRID, m_ - s_, m_ + s_, alpha=0.12)
    ax1.plot(steps_log, np.nanmean(summary[name]["kl"], axis=1), linestyle=ls, label=name)
ax0.set(xlabel="environment steps", ylabel="training return (last 20 episodes)",
        title="CartPole: clipped PPO learns steadily;\nwithout the clip it can collapse")
ax0.legend(fontsize=7, loc="upper left")
ax1.set_yscale("log")
ax1.set(xlabel="environment steps", ylabel="approx KL(old || new) per update (log scale)",
        title="Without the clip, each update moves the policy\nfar more")
abl = ["PPO eps 0.2 (base)", "base, no advantage norm", "base, no value clipping", "base, no lr annealing",
       "base, no orthogonal init"]
vals = [summary[n]["eval"].mean() for n in abl]
errs = [summary[n]["eval"].std() for n in abl]
ax2.bar(range(len(abl)), vals, yerr=errs, capsize=3, color="tab:gray")
for i, v in enumerate(vals):
    ax2.annotate(f"{v:.0f}", (i, v), textcoords="offset points", xytext=(8, 3), fontsize=8)
ax2.set_xticks(range(len(abl)), [n.replace("base, ", "").replace(" (base)", "\n(base)") for n in abl], fontsize=7,
               rotation=20)
ax2.set_ylim(0, 560)
ax2.set(ylabel="greedy eval return at the end (mean of seeds)", title="Implementation details, each switched off once")
fig.tight_layout()
fig.savefig(IMG / "h2_2_ppo_clipping.png", dpi=110, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(IMG / 'h2_2_ppo_clipping.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - BASE = replace(BASE, lam=0.0) and lam=1.0: one-step TD advantages versus Monte Carlo ones. Which learns faster?
# - BASE = replace(BASE, epochs=30): more passes per rollout. Watch the approx KL and the clip fraction.
# - BASE = replace(BASE, n_envs=8, n_steps=64): the same rollout size from more environments. What changes?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
