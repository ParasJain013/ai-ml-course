# %% [markdown]
# # H2.1 Policy gradients: REINFORCE and baselines — lab
# Lesson: lessons/H/h2_1_policy_gradients.md
# Run: uv run python labs/H/h2_1_policy_gradients.py   (CPU, defaults: ~2 min)
# GPU: no (the bottleneck is stepping CartPole in Python; GPU_SCALE is meant for a free Colab/Kaggle CPU session)

# %%
from __future__ import annotations

import os
import sys
import time
import warnings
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
import torch
from torch import nn
from torch.func import functional_call, grad, vmap

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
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
OUT = ROOT / "outputs" / "h2_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "H" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings. Like H1.4, this is limited by stepping CartPole in Python, so run GPU_SCALE in a free
# Colab/Kaggle *CPU* session; a GPU gives no speedup.
GPU_SCALE = False
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9) if GPU_SCALE else (0, 1, 2, 3, 4)
EPISODES = 1_000 if GPU_SCALE else 500  # one episode per update, per agent
GAMMA = 0.99
LR = 5e-3  # policy (Adam)
LR_VALUE = 1e-2  # value network used as a baseline (Adam)
HIDDEN = 64
SNAPSHOT_EPISODE = 100  # the variance test uses a copy of one agent's policy from this point of training
N_VAR_EPISODES = 1_000  # episodes from one fixed policy, to measure the variance of each gradient estimator
torch.set_num_threads(1)  # tiny networks: one thread avoids threading overhead (measured faster on this laptop)
print(f"~ torch {torch.__version__}, gymnasium {gym.__version__}, device {DEVICE} (CPU is used: the environment is "
      f"the bottleneck)")

# %%
# Worked example by hand: a two-armed bandit with a softmax policy over two logits.
section("worked example by hand")
theta_h = np.array([0.0, 0.0])
mu_h = np.array([1.0, 3.0])  # mean reward of each arm


def softmax(z: FloatArray) -> FloatArray:
    """Softmax over the last axis. z (..., K) -> (..., K)."""
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


pi_h = softmax(theta_h)
J_h = float(pi_h @ mu_h)
exact_h = pi_h * (mu_h - J_h)  # dJ/dtheta_k = pi_k (mu_k - J)
print(f"theta = {theta_h.tolist()}, pi = {pi_h.tolist()}, mean rewards mu = {mu_h.tolist()}, J = pi . mu = {J_h:.1f}")
print(f"exact gradient dJ/dtheta_k = pi_k (mu_k - J) = {exact_h.tolist()}")
for a in (0, 1):
    score = np.eye(2)[a] - pi_h  # grad of log pi(a) with respect to the logits
    print(f"sample a = {a}, reward {mu_h[a]:.0f}: score grad log pi(a) = e_a - pi = {score.tolist()}; "
          f"estimate r x score = {(mu_h[a] * score).tolist()}; with baseline b = {J_h:.0f}: "
          f"(r - b) x score = {((mu_h[a] - J_h) * score).tolist()}")
print("average of the two equally likely estimates: without baseline "
      f"{np.mean([mu_h[a] * (np.eye(2)[a] - pi_h) for a in (0, 1)], axis=0).tolist()}, with baseline "
      f"{np.mean([(mu_h[a] - J_h) * (np.eye(2)[a] - pi_h) for a in (0, 1)], axis=0).tolist()} (both = exact)")
for b in (0.0, J_h):
    ests = np.array([(mu_h[a] - b) * (np.eye(2)[a] - pi_h) for a in (0, 1)])
    print(f"baseline {b:.0f}: variance of the estimate of dJ/dtheta_1 over the two outcomes = "
          f"{ests[:, 0].var():.2f}")
print(f"REINFORCE return weights: rewards (1, 1, 1), gamma 0.5 -> reward-to-go G_t = "
      f"{[1 + 0.5 + 0.25, 1 + 0.5, 1.0]}; raw return weight G_0 = 1.75 at every step")

# %%
# From scratch in NumPy: the score-function estimate on a noisy bandit, checked against a finite-difference gradient of
# the exact expected reward, and the score function checked against PyTorch autograd.
section("from scratch: bandit gradient vs finite differences")
theta = np.array([0.3, -0.2])
mu = np.array([1.0, 3.0])
NOISE = 1.0  # reward = mu_a + N(0, NOISE^2)


def expected_reward(th: FloatArray) -> float:
    """Exact J(theta) = sum_a pi_a mu_a for the bandit."""
    return float(softmax(th) @ mu)


def finite_difference(f, th: FloatArray, h: float = 1e-5) -> FloatArray:
    """Central differences, one coordinate at a time (A4.1)."""
    g = np.zeros_like(th)
    for k in range(len(th)):
        e = np.zeros_like(th)
        e[k] = h
        g[k] = (f(th + e) - f(th - e)) / (2 * h)
    return g


def score_function_estimates(th: FloatArray, n: int, baseline: float, r_gen: np.random.Generator) -> FloatArray:
    """n single-sample estimates (r - b) grad log pi(a). -> (n, 2)."""
    p = softmax(th)
    a = (r_gen.random(n) < p[1]).astype(int)  # arm 1 with probability p_1
    r = mu[a] + NOISE * r_gen.standard_normal(n)
    score = np.eye(2)[a] - p  # (n, 2)
    return (r - baseline)[:, None] * score


fd = finite_difference(expected_reward, theta)
p_t = softmax(theta)
analytic = p_t * (mu - expected_reward(theta))
np.testing.assert_allclose(fd, analytic, rtol=1e-6, atol=1e-8)
print(f"theta = {theta.tolist()}: finite-difference gradient {np.round(fd, 4).tolist()} = pi_k (mu_k - J): OK")
bandit_rng = np.random.default_rng(SEED)
for b, label in ((0.0, "no baseline"), (expected_reward(theta), "baseline b = J")):
    est = score_function_estimates(theta, 100_000, b, bandit_rng)
    mean, se = est.mean(axis=0), est.std(axis=0) / np.sqrt(len(est))
    print(f"{label:15}: mean of 100,000 estimates {np.round(mean, 4).tolist()} +/- {np.round(2 * se, 4).tolist()} "
          f"(2 s.e.); per-sample variance {np.round(est.var(axis=0), 3).tolist()}")
    assert np.all(np.abs(mean - fd) < 4 * se), "sample mean should be within 4 standard errors of the exact gradient"
print("both sample means are within 4 standard errors of the exact gradient: OK")
th_t = torch.tensor(theta, requires_grad=True)
torch.distributions.Categorical(logits=th_t).log_prob(torch.tensor(1)).backward()
np.testing.assert_allclose(th_t.grad.numpy(), np.eye(2)[1] - p_t, rtol=1e-6, atol=1e-8)
print(f"autograd of Categorical(logits).log_prob(1) = e_1 - pi = {np.round(th_t.grad.numpy(), 4).tolist()}: OK")
# Plain gradient ascent on the bandit with the score-function estimate (16 samples per step).
th_run = np.array([0.0, 0.0])
for step in range(200):
    th_run = th_run + 0.1 * score_function_estimates(th_run, 16, expected_reward(th_run), bandit_rng).mean(axis=0)
print(f"200 steps of gradient ascent (lr 0.1, 16 samples per step, baseline J): pi(arm 1) = "
      f"{softmax(th_run)[1]:.3f}, J = {expected_reward(th_run):.3f} (best possible 3.0)")

# %%
# Returns for REINFORCE: raw return, reward-to-go, computed backwards with gamma.
section("from scratch: reward-to-go")


def reward_to_go(r: FloatArray, gamma: float) -> FloatArray:
    """G_t = r_{t+1} + gamma G_{t+1}, computed backwards. r (T,) -> (T,). r[t] is the reward after action t."""
    G = np.zeros_like(r)
    running = 0.0
    for t in range(len(r) - 1, -1, -1):
        running = r[t] + gamma * running
        G[t] = running
    return G


r_demo = np.array([1.0, 1.0, 1.0])
print(f"rewards {r_demo.tolist()}, gamma 0.5: reward-to-go {reward_to_go(r_demo, 0.5).tolist()}; "
      f"raw return (weight at every step) {reward_to_go(r_demo, 0.5)[0]}")
print(f"CartPole episode of 10 steps, gamma {GAMMA}: reward-to-go "
      f"{np.round(reward_to_go(np.ones(10), GAMMA), 2).tolist()}")

# %%
# With PyTorch: REINFORCE on CartPole in five variants, 5 seeds each, all trained together.
section("REINFORCE on CartPole: return weights and baselines")
VARIANTS = {
    "raw return": "the full episode return G_0 at every step",
    "reward-to-go": "G_t: only rewards after step t",
    "rtg - mean": "G_t minus the mean of G_t over the episode",
    "rtg - V(s)": "G_t minus a learned value network V(s_t)",
    "sign bug": "reward-to-go, but the loss is +sum (minimizes return)",
}
members = [(name, seed) for name in VARIANTS for seed in SEEDS]
M = len(members)


# from labs/H/h1_4_dqn.py
class EnsembleMLP(nn.Module):
    """M independent MLPs (sizes[0] -> ... -> sizes[-1]) evaluated together. x (M, B, d_in) -> (M, B, d_out)."""

    def __init__(self, n_members: int, sizes: tuple[int, ...], seeds: list[int], salt: int = 0) -> None:
        super().__init__()
        self.Ws, self.bs = nn.ParameterList(), nn.ParameterList()
        for d_in, d_out in zip(sizes[:-1], sizes[1:]):
            bound = 1 / np.sqrt(d_in)  # nn.Linear's default uniform initialization range
            W, b = torch.empty(n_members, d_in, d_out), torch.empty(n_members, 1, d_out)
            for m, seed in enumerate(seeds):  # same seed -> same initial weights, so variants are compared paired
                g = torch.Generator().manual_seed(1_000 * seed + d_in * 7 + d_out + salt)
                W[m].uniform_(-bound, bound, generator=g)
                b[m].uniform_(-bound, bound, generator=g)
            self.Ws.append(nn.Parameter(W))
            self.bs.append(nn.Parameter(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (W, b) in enumerate(zip(self.Ws, self.bs)):
            x = torch.baddbmm(b, x, W)  # (M, B, d_in) @ (M, d_in, d_out) + (M, 1, d_out) -> (M, B, d_out)
            if i < len(self.Ws) - 1:
                x = torch.relu(x)
        return x


def run_episodes(policy: EnsembleMLP, envs: list[gym.Env], rngs: list[np.random.Generator]
                 ) -> tuple[list[FloatArray], list[IntArray], list[FloatArray]]:
    """One episode per member, in lockstep. Returns per member: states (T, 4), actions (T,), rewards (T,)."""
    n = len(envs)
    obs = np.stack([e.reset()[0] for e in envs]).astype(np.float32)
    states: list[list] = [[] for _ in range(n)]
    actions: list[list] = [[] for _ in range(n)]
    rewards: list[list] = [[] for _ in range(n)]
    alive = np.ones(n, dtype=bool)
    while alive.any():
        with torch.no_grad():
            p_right = torch.softmax(policy(torch.as_tensor(obs).unsqueeze(1)).squeeze(1), dim=-1)[:, 1].numpy()
        for m in np.flatnonzero(alive):
            a = int(rngs[m].random() < p_right[m])  # sample from the policy
            states[m].append(obs[m].copy())
            o2, r, terminated, truncated, _ = envs[m].step(a)
            actions[m].append(a)
            rewards[m].append(r)
            obs[m] = o2
            if terminated or truncated:
                alive[m] = False
    return ([np.array(s) for s in states], [np.array(a) for a in actions], [np.array(r) for r in rewards])


def pad(seqs: list[np.ndarray], T: int) -> np.ndarray:
    """Stack variable-length arrays (T_m, ...) into (M, T, ...) with zeros after the end."""
    out = np.zeros((len(seqs), T, *seqs[0].shape[1:]), dtype=np.float32)
    for m, s in enumerate(seqs):
        out[m, : len(s)] = s
    return out


def train_reinforce() -> dict[str, np.ndarray]:
    """Train all M members for EPISODES episodes, one update per episode. Returns logs."""
    member_seeds = [seed for _, seed in members]
    policy = EnsembleMLP(M, (4, HIDDEN, 2), member_seeds)
    value = EnsembleMLP(M, (4, HIDDEN, 1), member_seeds, salt=1)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)  # elementwise, so members do not interact
    opt_v = torch.optim.Adam(value.parameters(), lr=LR_VALUE)
    envs = [gym.make("CartPole-v1") for _ in range(M)]
    for env, seed in zip(envs, member_seeds):
        env.reset(seed=seed)  # later resets continue this environment's own random stream
    rngs = [np.random.default_rng(seed) for seed in member_seeds]
    names = [name for name, _ in members]
    returns = np.zeros((M, EPISODES))
    snapshot: dict[str, np.ndarray] = {}
    for ep in range(EPISODES):
        if ep == SNAPSHOT_EPISODE:  # policy weights of member ("rtg - V(s)", first seed), for the variance test
            m_snap = members.index(("rtg - V(s)", SEEDS[0]))
            snapshot = {f"W{i}": W[m_snap].detach().numpy().copy() for i, W in enumerate(policy.Ws)}
            snapshot |= {f"b{i}": b[m_snap, 0].detach().numpy().copy() for i, b in enumerate(policy.bs)}
        S, A, R = run_episodes(policy, envs, rngs)
        T = max(len(r) for r in R)
        lengths = np.array([len(r) for r in R])
        returns[:, ep] = [r.sum() for r in R]
        G = [reward_to_go(r, GAMMA) for r in R]
        s_t = torch.as_tensor(pad(S, T))  # (M, T, 4)
        a_t = torch.as_tensor(pad(A, T)).long()  # (M, T)
        mask = torch.as_tensor(np.arange(T)[None, :] < lengths[:, None]).float()  # (M, T)
        with torch.no_grad():
            v_pred = value(s_t).squeeze(-1)  # (M, T)
        weights = np.zeros((M, T), dtype=np.float32)
        for m, name in enumerate(names):
            if name == "raw return":
                weights[m, : lengths[m]] = G[m][0]
            elif name == "rtg - mean":
                weights[m, : lengths[m]] = G[m] - G[m].mean()
            elif name == "rtg - V(s)":
                weights[m, : lengths[m]] = G[m] - v_pred[m, : lengths[m]].numpy()
            else:  # "reward-to-go" and "sign bug"
                weights[m, : lengths[m]] = G[m]
        sign = torch.tensor([1.0 if n == "sign bug" else -1.0 for n in names]).view(M, 1)
        logp = torch.log_softmax(policy(s_t), dim=-1).gather(-1, a_t.unsqueeze(-1)).squeeze(-1)  # (M, T)
        loss = (sign * torch.as_tensor(weights) * logp * mask).sum()  # -sum_t w_t log pi(a_t|s_t), summed over members
        opt.zero_grad()
        loss.backward()
        opt.step()
        g_t = torch.as_tensor(pad(G, T))
        loss_v = (((value(s_t).squeeze(-1) - g_t) ** 2 * mask).sum(dim=1) / mask.sum(dim=1)).sum()  # MSE per member
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
        if (ep + 1) % 100 == 0:
            print(f"~ episode {ep + 1}: mean return per variant "
                  + ", ".join(f"{n} {returns[[i for i, (nm, _) in enumerate(members) if nm == n], ep - 9:ep + 1].mean():.0f}"
                              for n in VARIANTS), flush=True)
    return {"returns": returns, "snapshot": snapshot}


t_train = time.perf_counter()
logs = train_reinforce()
print(f"~ trained {M} agents x {EPISODES} episodes in {time.perf_counter() - t_train:.0f} s")


def smooth(x: FloatArray, window: int = 20) -> FloatArray:
    """Trailing moving average over the last `window` episodes."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


marks = [99, 199, 299, 399, 499] if not GPU_SCALE else [199, 399, 599, 799, 999]
print(f"{'variant':13} | mean return over seeds (last 20 episodes) at episodes {', '.join(str(k + 1) for k in marks)} "
      f"| per seed, last 50 episodes")
curves = {}
for name in VARIANTS:
    idx = [i for i, (n, _) in enumerate(members) if n == name]
    sm = np.array([smooth(logs["returns"][i]) for i in idx])
    curves[name] = sm
    last50 = logs["returns"][idx, -50:].mean(axis=1)
    print(f"{name:13} | {'  '.join(f'{sm.mean(axis=0)[k]:6.1f}' for k in marks):44} | "
          f"{' '.join(f'{x:5.1f}' for x in last50)}")
solved = {name: int((logs["returns"][[i for i, (n, _) in enumerate(members) if n == name], -50:].mean(axis=1) >= 475).sum())
          for name in VARIANTS}
print("seeds whose last 50 training episodes average >= 475: " + ", ".join(f"{k} {v}/{len(SEEDS)}" for k, v in solved.items()))

# %%
# Variance of the gradient estimate: freeze one policy, sample many episodes, and compute each estimator's per-episode
# gradient. Same policy, so the expected gradient is the same for every unbiased estimator; only the spread differs.
section("variance of the gradient estimate at a fixed policy")
torch.manual_seed(SEED)
pol_fixed = nn.Sequential(nn.Linear(4, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 2))
with torch.no_grad():  # the policy of one agent ("rtg - V(s)", seed 0) after SNAPSHOT_EPISODE updates
    for i, layer in enumerate((pol_fixed[0], pol_fixed[2])):
        layer.weight.copy_(torch.as_tensor(logs["snapshot"][f"W{i}"]).T)  # ensemble stores W as (d_in, d_out)
        layer.bias.copy_(torch.as_tensor(logs["snapshot"][f"b{i}"]))
params = {k: v.detach() for k, v in pol_fixed.named_parameters()}
var_env = gym.make("CartPole-v1")
var_rng = np.random.default_rng(SEED + 1)


def sample_episodes(n: int, seed_offset: int) -> list[tuple[FloatArray, IntArray, FloatArray]]:
    """n episodes from the fixed policy."""
    eps = []
    for i in range(n):
        o, _ = var_env.reset(seed=seed_offset + i)
        S_, A_, R_ = [], [], []
        done = False
        while not done:
            with torch.no_grad():
                p1 = torch.softmax(pol_fixed(torch.as_tensor(o, dtype=torch.float32)), -1)[1].item()
            a = int(var_rng.random() < p1)
            S_.append(o)
            A_.append(a)
            o, r, te, tr, _ = var_env.step(a)
            R_.append(r)
            done = te or tr
        eps.append((np.array(S_, dtype=np.float32), np.array(A_), np.array(R_)))
    return eps


def logp_single(p: dict[str, torch.Tensor], s: torch.Tensor, a_onehot: torch.Tensor) -> torch.Tensor:
    """log pi(a | s) for one state s (4,) and the action as a one-hot vector (2,) (vmap cannot index by a tensor)."""
    return (torch.log_softmax(functional_call(pol_fixed, p, (s,)), -1) * a_onehot).sum()


per_step_grad = vmap(grad(logp_single), in_dims=(None, 0, 0))  # per-sample gradients: (N, *param shape) per param

# A value baseline for this policy: regression of G_t on s_t, fitted on separate episodes.
fit_eps = sample_episodes(300, seed_offset=200_000)
Xf = torch.as_tensor(np.concatenate([e[0] for e in fit_eps]))
yf = torch.as_tensor(np.concatenate([reward_to_go(e[2], GAMMA) for e in fit_eps]), dtype=torch.float32)
v_fixed = nn.Sequential(nn.Linear(4, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
opt_f = torch.optim.Adam(v_fixed.parameters(), lr=1e-2)
for _ in range(500):
    loss_f = ((v_fixed(Xf).squeeze(-1) - yf) ** 2).mean()
    opt_f.zero_grad()
    loss_f.backward()
    opt_f.step()
mean_G = float(yf.mean())
print(f"fixed policy: agent 'rtg - V(s)', seed {SEEDS[0]}, after {SNAPSHOT_EPISODE} updates. {len(fit_eps)} fitting episodes, mean length {np.mean([len(e[2]) for e in fit_eps]):.1f}; "
      f"value baseline fitted, MSE {loss_f.item():.1f} (variance of G_t {yf.var().item():.1f}); constant baseline "
      f"b = mean G_t = {mean_G:.2f}")

var_eps = sample_episodes(N_VAR_EPISODES, seed_offset=300_000)
estimators = {"raw return": [], "reward-to-go": [], "rtg - constant": [], "rtg - V(s)": []}
for S_, A_, R_ in var_eps:
    g = per_step_grad(params, torch.as_tensor(S_), torch.as_tensor(np.eye(2, dtype=np.float32)[A_]))
    g_flat = torch.cat([g[k].reshape(len(A_), -1) for k in params], dim=1).numpy()  # (T, n_params)
    G_ = reward_to_go(R_, GAMMA)
    with torch.no_grad():
        v_ = v_fixed(torch.as_tensor(S_)).squeeze(-1).numpy()
    weights_by = {"raw return": np.full(len(R_), G_[0]), "reward-to-go": G_, "rtg - constant": G_ - mean_G,
                  "rtg - V(s)": G_ - v_}
    for k, w in weights_by.items():
        estimators[k].append(w @ g_flat)  # (n_params,): this episode's gradient estimate
n_params = estimators["raw return"][0].shape[0]
E_ref = np.array(estimators["rtg - V(s)"])  # the least noisy estimator is the reference for the bias test
var_summary = {}
print(f"{N_VAR_EPISODES} episodes, mean length {np.mean([len(e[2]) for e in var_eps]):.1f}, {n_params} parameters; "
      f"bias test: distance of each mean gradient from the rtg - V(s) mean, against the distance noise alone gives")
for k, ests in estimators.items():
    E = np.array(ests)  # (N, n_params)
    total_var = E.var(axis=0).sum()  # trace of the covariance: expected squared distance from the mean
    var_summary[k] = total_var
    diff = E - E_ref  # per-episode difference of the two estimates (same episodes)
    dist = np.linalg.norm(diff.mean(axis=0))
    noise = np.sqrt(diff.var(axis=0).sum() / len(E))  # standard error of that distance if the true means are equal
    noise_txt = f"{dist:6.2f} vs noise {noise:6.2f}" if k != "rtg - V(s)" else "(reference)"
    print(f"{k:15}: total variance {total_var:10.0f} | norm of mean gradient {np.linalg.norm(E.mean(axis=0)):6.2f} | "
          f"distance from reference {noise_txt}")
print(f"variance ratio, raw return / (rtg - V(s)): {var_summary['raw return'] / var_summary['rtg - V(s)']:.1f}x")

# %%
# Key plot: learning curves (mean and band over seeds) and the variance of each gradient estimator.
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120, gridspec_kw={"width_ratios": [1.6, 1]})
styles = {"raw return": ":", "reward-to-go": "--", "rtg - mean": "-.", "rtg - V(s)": "-", "sign bug": (0, (1, 3))}
x = np.arange(1, EPISODES + 1)
for name in VARIANTS:
    sm = curves[name]
    ax0.plot(x, sm.mean(axis=0), linestyle=styles[name], label=name)
    ax0.fill_between(x, sm.min(axis=0), sm.max(axis=0), alpha=0.12)
ax0.axhline(475, color="black", lw=1, label="reward threshold 475")
ax0.set(xlabel="episode (one update each)", ylabel="return (moving average of 20 episodes)",
        title=f"REINFORCE on CartPole, {len(SEEDS)} seeds: baselines learn faster")
ax0.legend(fontsize=8, loc="upper left")
names_v = list(var_summary)
ax1.bar(names_v, [var_summary[k] for k in names_v], color=["tab:blue", "tab:orange", "tab:green", "tab:red"])
for i, k in enumerate(names_v):
    ax1.annotate(f"{var_summary[k]:,.0f}", (i, var_summary[k]), textcoords="offset points", xytext=(0, 3), ha="center",
                 fontsize=8)
ax1.set_yscale("log")
ax1.set(ylabel="total variance of one-episode gradient (log scale)",
        title="Same expected gradient,\nvery different noise")
ax1.tick_params(axis="x", labelsize=8, rotation=15)
fig.tight_layout()
fig.savefig(IMG / "h2_1_reinforce_baselines.png", dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {(IMG / 'h2_1_reinforce_baselines.png').relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - GAMMA = 1.0. Does reward-to-go without discounting still learn? What happens to the size of the weights?
# - LR = 5e-2. Which variant collapses first, and does it recover?
# - Several episodes per update (average the loss over 4 episodes). Fewer, smoother updates: faster or slower per
#   environment step?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
