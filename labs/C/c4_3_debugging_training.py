# %% [markdown]
# # C4.3 Debugging training runs: overfit one batch, loss curves, gradient norms, the common bugs — lab
# Lesson: lessons/C/c4_3_debugging_training.md
# Run: uv run python labs/C/c4_3_debugging_training.py   (CPU, defaults: ~60 s; uses the Fashion-MNIST files
#      in data/fashion_mnist/, downloading them if they are missing)
# GPU: no

# %%
from __future__ import annotations

import math
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.datasets import load_diabetes
from torch import nn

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
OUT = ROOT / "outputs" / "c4_3"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU. Defaults fit the laptop CPU in < 5 min.
# The bug zoo is about symptoms, not scale: GPU_SCALE only uses more data and epochs.
GPU_SCALE = False
N_TRAIN = 50_000 if GPU_SCALE else 4_000
N_VAL = 5_000 if GPU_SCALE else 1_000
N_TEST = 5_000 if GPU_SCALE else 1_000
EPOCHS = 20 if GPU_SCALE else 8
BATCH_SIZE = 64
HIDDEN = 256
LR = 0.05  # SGD with momentum 0.9: the healthy setting
MOMENTUM = 0.9
REVEAL = False  # True prints which planted bug is behind each letter (the answer key has it too)
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Data: Fashion-MNIST as in-memory tensors, split into train / validation / test (disjoint).
section("data")
fm = torchvision.datasets.FashionMNIST(DATA / "fashion_mnist", train=True, download=True)
perm = torch.randperm(len(fm), generator=torch.Generator().manual_seed(SEED))
X_all = fm.data[perm].float().div(255).reshape(-1, 784)
y_all = fm.targets[perm]
splits = np.cumsum([0, N_TRAIN, N_VAL, N_TEST])
X_tr, X_va, X_te = (X_all[a:b].to(DEVICE) for a, b in zip(splits[:-1], splits[1:]))
y_tr, y_va, y_te = (y_all[a:b].to(DEVICE) for a, b in zip(splits[:-1], splits[1:]))
print(f"train {tuple(X_tr.shape)}, val {tuple(X_va.shape)}, test {tuple(X_te.shape)}; 10 classes")
print(f"expected starting loss for 10 balanced classes: ln 10 = {math.log(10):.4f}")


def make_mlp() -> nn.Sequential:
    """784-256-10 MLP with dropout, seeded: every run starts from the same weights."""
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(784, HIDDEN), nn.ReLU(), nn.Dropout(0.2), nn.Linear(HIDDEN, 10)).to(DEVICE)


# %%
# Worked example by hand: the numbers the lesson computes with pen and paper.
section("worked example by hand")
print(f"starting loss with uniform predictions: K=3 -> ln 3 = {math.log(3):.4f}; K=10 -> ln 10 = {math.log(10):.4f}")
for k in (3, 10):  # softmax applied twice: the best case is a one-hot probability vector fed to softmax again
    floor = nn.functional.cross_entropy(torch.eye(k)[:1], torch.tensor([0])).item()
    print(f"softmax before cross-entropy, K={k}: lowest reachable loss ln(e + {k - 1}) - 1 = {floor:.4f}")
p = torch.tensor([[1.0], [2.0], [3.0]])  # predictions, shape (3, 1)
t = torch.tensor([1.0, 2.0, 6.0])  # targets, shape (3,)
print(f"(p - t) has shape {tuple((p - t).shape)}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    bc = nn.functional.mse_loss(p, t).item()
    bc_mean = nn.functional.mse_loss(torch.full((3, 1), t.mean().item()), t).item()
    bc_perfect = nn.functional.mse_loss(t[:, None], t).item()
print(f"correct MSE {nn.functional.mse_loss(p.squeeze(1), t).item():.4f}; broadcast 'MSE' {bc:.4f}")
print(f"broadcast loss at p = mean(t) = {t.mean().item():.1f}: {bc_mean:.4f} (the biased variance of t); "
      f"at the perfect p = t: {bc_perfect:.4f}")
g = torch.tensor([3.0, 4.0])
print(f"clip g = (3, 4) to norm 1: {[round(v, 4) for v in (g * min(1.0, 1.0 / g.norm().item())).tolist()]}")
theta, acc_grad, steps = 0.0, 0.0, []
for _ in range(4):  # constant gradient 1, lr 0.1, SGD without zero_grad: .grad keeps growing
    acc_grad += 1.0
    theta -= 0.1 * acc_grad
    steps.append(round(theta, 4))
print(f"no zero_grad, constant gradient 1, lr 0.1: theta after each step {steps} (with zero_grad: -0.4 after 4)")


# %%
# The gradient-norm logger, from scratch with hooks. register_post_accumulate_grad_hook fires after a
# parameter's .grad has been accumulated in backward(), so it sees exactly what the optimizer will use.


class GradNormLogger:
    """Record the L2 norm of each layer's gradient (all of its parameters together) at every step."""

    def __init__(self, model: nn.Module) -> None:
        self.history: dict[str, list[float]] = {}
        self._sq: dict[str, float] = {}
        self.handles = []
        for mod_name, module in model.named_modules():
            params = list(module.parameters(recurse=False))
            if not params:
                continue
            self.history[mod_name] = []
            for p in params:
                self.handles.append(p.register_post_accumulate_grad_hook(self._hook(mod_name)))

    def _hook(self, name: str):  # noqa: ANN202 - returns the hook closure
        def hook(p: torch.Tensor) -> None:
            self._sq[name] = self._sq.get(name, 0.0) + p.grad.detach().pow(2).sum().item()

        return hook

    def step(self) -> None:
        """Close the current step: store sqrt(sum of squares) per layer and reset."""
        for name in self.history:
            self.history[name].append(math.sqrt(self._sq.get(name, 0.0)))
        self._sq = {}

    def total(self) -> list[float]:
        """Global gradient norm per step: sqrt of the sum of the squared layer norms."""
        return [math.sqrt(sum(v[i] ** 2 for v in self.history.values())) for i in range(len(self))]

    def __len__(self) -> int:
        return len(next(iter(self.history.values())))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


section("gradient-norm logger: one step, checked against torch")
model = make_mlp()
logger = GradNormLogger(model)
loss = nn.functional.cross_entropy(model(X_tr[:BATCH_SIZE]), y_tr[:BATCH_SIZE])
loss.backward()
logger.step()
for name, vals in logger.history.items():
    print(f"layer {name}: grad norm {vals[0]:.4f}")
torch_total = torch.nn.utils.get_total_norm([p.grad for p in model.parameters()]).item()
print(f"total from the logger {logger.total()[0]:.6f}; torch.nn.utils.get_total_norm {torch_total:.6f}")
assert math.isclose(logger.total()[0], torch_total, rel_tol=1e-5)
print("matches torch: OK")
logger.remove()

# %%
# Gradient clipping from scratch: if the global norm exceeds max_norm, scale every gradient by
# max_norm / norm. Checked against torch.nn.utils.clip_grad_norm_.
section("gradient clipping, from scratch versus torch")


def clip_grad_norm(params: list[torch.Tensor], max_norm: float) -> float:
    """Scale all gradients in place so their global L2 norm is at most max_norm; return the norm before."""
    total = math.sqrt(sum(p.grad.pow(2).sum().item() for p in params))
    scale = max_norm / (total + 1e-6)  # same epsilon as torch
    if scale < 1:
        for p in params:
            p.grad.mul_(scale)
    return total


grads_before = [p.grad.clone() for p in model.parameters()]
mine_norm = clip_grad_norm(list(model.parameters()), max_norm=0.5)
mine = [p.grad.clone() for p in model.parameters()]
for p, g in zip(model.parameters(), grads_before):
    p.grad = g.clone()
theirs_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5).item()
for a, b in zip(mine, (p.grad for p in model.parameters())):
    # rtol 1e-5: the scale factor is computed in float64 here and in float32 by torch
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
after = torch.nn.utils.get_total_norm([p.grad for p in model.parameters()]).item()
print(f"norm before {mine_norm:.4f} (torch {theirs_norm:.4f}); after clipping to 0.5: {after:.4f}")
print("matches torch.nn.utils.clip_grad_norm_: OK")

# %%
# The overfit-one-batch test: a healthy model must drive the loss on one fixed batch to ~0.
section("overfit one batch")
model = make_mlp()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
Xb, yb = X_tr[:32], y_tr[:32]
model.train()
for step in range(201):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(Xb), yb)
    if step in (0, 25, 50, 100, 200):
        print(f"step {step:>3}: loss {loss.item():.4f}")
    loss.backward()
    opt.step()
model.eval()
with torch.no_grad():
    acc = (model(Xb).argmax(1) == yb).float().mean().item()
print(f"accuracy on the batch it was trained on: {acc:.2f} (a healthy model and loop memorize it)")

# %%
# The training harness used by the healthy run and the bug zoo. Each bug is one flag; the harness
# records everything the lesson asks you to look at.

BUGS = ["no_zero_grad", "softmax_before_ce", "lr_100x", "no_eval", "shuffled_labels",
        "broadcast_loss", "layer_not_in_optimizer", "val_leak"]


@dataclass
class Run:
    """Everything logged during one training run."""

    step_loss: list[float] = field(default_factory=list)
    epoch_train: list[float] = field(default_factory=list)
    epoch_val: list[float] = field(default_factory=list)
    epoch_val_acc: list[float] = field(default_factory=list)
    grad_norm: dict[str, list[float]] = field(default_factory=dict)
    update_ratio: dict[str, list[float]] = field(default_factory=dict)
    test_acc: float = float("nan")
    eval_repeat_diff: float = 0.0
    nan_step: int | None = None
    dead_units: float = 0.0
    pred_classes: int = 0
    warnings: list[str] = field(default_factory=list)


def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor, call_eval: bool) -> tuple[float, float]:
    """Mean loss and accuracy; call_eval=False is the 'model.eval() never called' bug."""
    if call_eval:
        model.eval()
    with torch.no_grad():
        logits = model(X)
        return nn.functional.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def train_classifier(bug: str | None = None) -> Run:
    """Train the MLP on Fashion-MNIST with SGD + momentum, with at most one planted bug."""
    run = Run()
    model = make_mlp()
    lr = LR * 100 if bug == "lr_100x" else LR
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
    if bug == "layer_not_in_optimizer":  # the head is replaced after the optimizer was built
        torch.manual_seed(SEED + 1)
        model[3] = nn.Linear(HIDDEN, 10).to(DEVICE)
    X_fit, y_fit = X_tr, y_tr
    if bug == "val_leak":
        X_fit, y_fit = torch.cat([X_tr, X_va]), torch.cat([y_tr, y_va])
    if bug == "shuffled_labels":  # labels shuffled with a different permutation from the inputs
        y_fit = y_fit[torch.randperm(len(y_fit), generator=torch.Generator().manual_seed(SEED + 2)).to(DEVICE)]
    logger = GradNormLogger(model)
    gen = torch.Generator().manual_seed(SEED)
    step = 0
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(X_fit), generator=gen).to(DEVICE)
        total, count = 0.0, 0
        for i in range(0, len(X_fit), BATCH_SIZE):
            idx = order[i : i + BATCH_SIZE]
            X, y = X_fit[idx], y_fit[idx]
            if bug != "no_zero_grad":
                opt.zero_grad()
            logits = model(X)
            if bug == "softmax_before_ce":
                logits = torch.softmax(logits, dim=1)  # CrossEntropyLoss applies log_softmax itself
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            logger.step()
            before = {n: m.weight.detach().clone() for n, m in model.named_modules() if isinstance(m, nn.Linear)}
            opt.step()
            for n, m in model.named_modules():
                if isinstance(m, nn.Linear):
                    ratio = ((m.weight - before[n]).norm() / before[n].norm()).item()
                    run.update_ratio.setdefault(n, []).append(ratio)
            run.step_loss.append(loss.item())
            if run.nan_step is None and not math.isfinite(loss.item()):
                run.nan_step = step
            total, count, step = total + loss.item() * len(y), count + len(y), step + 1
        run.epoch_train.append(total / count)
        vl, va = evaluate(model, X_va, y_va, call_eval=bug != "no_eval")
        run.epoch_val.append(vl)
        run.epoch_val_acc.append(va)
    vl2, _ = evaluate(model, X_va, y_va, call_eval=bug != "no_eval")
    run.eval_repeat_diff = abs(vl2 - run.epoch_val[-1])
    run.test_acc = evaluate(model, X_te, y_te, call_eval=True)[1]
    with torch.no_grad():  # (eval mode now) hidden units that output 0 for every validation image are dead
        hidden = model[1](model[0](X_va))  # (n_val, HIDDEN), after the ReLU
        run.dead_units = (hidden.amax(0) == 0).float().mean().item()
        run.pred_classes = int(model(X_va).argmax(1).unique().numel())
    run.grad_norm = logger.history
    logger.remove()
    return run


# A small regression task for the broadcasting bug: scikit-learn's diabetes data (bundled, 442 rows).
Xd, yd = load_diabetes(return_X_y=True)
Xd_t = torch.tensor(Xd, dtype=torch.float32, device=DEVICE)
yd_t = torch.tensor(yd, dtype=torch.float32, device=DEVICE)
d_perm = torch.randperm(len(Xd_t), generator=torch.Generator().manual_seed(SEED)).to(DEVICE)
d_tr, d_va = d_perm[:342], d_perm[342:]
y_mu, y_sd = yd_t[d_tr].mean(), yd_t[d_tr].std()
yd_t = (yd_t - y_mu) / y_sd  # standardized target: predicting the training mean gives MSE ~ 1


def train_regressor(bug: str | None = None) -> Run:
    """Train a 10-64-1 MLP on the diabetes data with Adam, full batch; optionally the broadcasting bug."""
    run = Run()
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 1)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    logger = GradNormLogger(model)
    for _ in range(EPOCHS * 25):
        model.train()
        opt.zero_grad()
        pred = model(Xd_t[d_tr])  # (n, 1)
        if bug != "broadcast_loss":
            pred = pred.squeeze(1)  # (n,), the same shape as the target
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loss = nn.functional.mse_loss(pred, yd_t[d_tr])  # with (n, 1) - (n,): an (n, n) matrix
        first = [str(w.message).split(". ")[0] for w in caught]  # the first sentence of each warning
        run.warnings += [m for m in dict.fromkeys(first) if m not in run.warnings]
        loss.backward()
        logger.step()
        opt.step()
        run.step_loss.append(loss.item())
        model.eval()
        with torch.no_grad():
            pv = model(Xd_t[d_va]).squeeze(1)
            run.epoch_val.append(nn.functional.mse_loss(pv, yd_t[d_va]).item())
    run.epoch_train = run.step_loss
    run.test_acc = float(pv.std())  # for the regressor: the spread of its predictions
    run.grad_norm = logger.history
    logger.remove()
    return run


def summarize(label: str, run: Run, regression: bool = False) -> None:
    """Print the symptoms of one run: what you would see on a dashboard."""
    total_gn = [math.sqrt(sum(v[i] ** 2 for v in run.grad_norm.values())) for i in range(len(run.step_loss))]
    finite = [g for g in total_gn if math.isfinite(g)]
    print(f"[{label}]")
    if regression:
        print(f"  start MSE {run.step_loss[0]:.4f}  final train MSE {run.step_loss[-1]:.4f}  "
              f"final val MSE {run.epoch_val[-1]:.4f}  (val MSE of predicting the mean ~ 1)")
        print(f"  std of predictions on val {run.test_acc:.4f}  (std of the target ~ 1)")
    else:
        print(f"  start loss {run.step_loss[0]:.4f}  train loss by epoch "
              + " ".join(f"{v:.3f}" if math.isfinite(v) else "nan" for v in run.epoch_train))
        print(f"  val loss by epoch   " + " ".join(f"{v:.3f}" if math.isfinite(v) else "nan" for v in run.epoch_val))
        print(f"  val acc by epoch    " + " ".join(f"{v:.3f}" for v in run.epoch_val_acc))
        print(f"  final val acc {run.epoch_val_acc[-1]:.3f}  test acc {run.test_acc:.3f}  "
              f"val loss of the same model evaluated twice differs by {run.eval_repeat_diff:.4f}")
        print(f"  classes predicted on val {run.pred_classes} of 10; dead hidden units {run.dead_units:.0%}")
        if run.update_ratio:
            last = {n: v[-1] for n, v in run.update_ratio.items()}
            print("  last update/weight ratio per linear layer: "
                  + ", ".join(f"{n} {v:.1e}" for n, v in last.items()))
    print(f"  grad norm: step 0 {total_gn[0]:.3f}, step 10 {total_gn[10]:.3f}, max {max(finite):.3g}, "
          f"last {total_gn[-1]:.3g}" if finite else "  grad norm: never finite")
    if run.nan_step is not None:
        print(f"  loss first non-finite at step {run.nan_step}")
    for w in run.warnings:
        print(f"  warning: {w}")


# %%
# The healthy references. Read these first: they are what "normal" looks like on these two tasks.
section("healthy references")
healthy = train_classifier()
summarize("healthy classifier", healthy)
healthy_reg = train_regressor()
summarize("healthy regressor", healthy_reg, regression=True)

# %%
# The bug zoo: 8 runs, each with one planted bug, behind letters A-H in a seeded random order.
# Diagnose each from its symptoms before you set REVEAL = True or open the answer key.
section("bug zoo: symptoms")
letters = "ABCDEFGH"
order = [BUGS[i] for i in rng.permutation(len(BUGS))]
zoo: dict[str, Run] = {}
for letter, bug in zip(letters, order):
    regression = bug == "broadcast_loss"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # overflow in the diverging run
        zoo[letter] = train_regressor(bug) if regression else train_classifier(bug)
    summarize(f"run {letter}" + (" (regression)" if regression else ""), zoo[letter], regression)
if REVEAL:
    section("reveal")
    for letter, bug in zip(letters, order):
        print(f"run {letter}: {bug}")

# %%
# NaN hunting with anomaly detection: a pairwise-distance loss whose gradient is NaN although the
# loss itself is finite. detect_anomaly names the backward function that produced the first NaN.
section("anomaly detection")
torch.manual_seed(SEED)
emb = torch.randn(4, 3, requires_grad=True)  # (4, 3): four embeddings


def mean_pairwise_distance(E: torch.Tensor) -> torch.Tensor:
    """Mean Euclidean distance over all pairs, including each point with itself. E (m, k) -> scalar."""
    diff = E[:, None, :] - E[None, :, :]  # (m, m, k); the diagonal is exactly zero
    return diff.pow(2).sum(-1).sqrt().mean()  # sqrt(0) = 0 is fine forward; its derivative is infinite


loss = mean_pairwise_distance(emb)
loss.backward()
print(f"loss {loss.item():.4f} (finite); gradient has NaN: {torch.isnan(emb.grad).any().item()}")
emb.grad = None
with torch.autograd.set_detect_anomaly(True), warnings.catch_warnings():
    warnings.simplefilter("ignore")  # the anomaly warning repeats the forward traceback
    try:
        mean_pairwise_distance(emb).backward()
    except RuntimeError as err:
        print(f"detect_anomaly: {str(err).splitlines()[0]}")
emb.grad = None
fixed = (lambda E: ((E[:, None, :] - E[None, :, :]).pow(2).sum(-1) + 1e-12).sqrt().mean())(emb)
fixed.backward()
print(f"with + 1e-12 inside the sqrt: loss {fixed.item():.4f}; gradient has NaN: "
      f"{torch.isnan(emb.grad).any().item()}")

# %%
# Key plot: the healthy run and the eight bug runs, loss against step, with the gradient norm.
section("key plot")
def smooth(v: list[float], w: int = 10) -> np.ndarray:
    """Trailing moving average over w steps (for display only; non-finite values pass through)."""
    a = np.asarray(v, dtype=float)
    c = np.convolve(np.nan_to_num(a, nan=np.nan), np.ones(w) / w, mode="full")[: len(a)]
    c[: w - 1] = a[: w - 1]
    return c


fig, axes = plt.subplots(3, 3, figsize=(14, 10.5), dpi=90, sharex=False)
panels = [("healthy", healthy, False)] + [(f"run {k}", zoo[k], order[i] == "broadcast_loss")
                                           for i, k in enumerate(letters)]
for ax, (title, run, regression) in zip(axes.flat, panels):
    steps = np.arange(len(run.step_loss))
    ax.plot(steps[::4], smooth(run.step_loss)[::4], lw=1.2, color="tab:blue", label="train loss (10-step average)")
    if not regression:
        spe = len(run.step_loss) // EPOCHS
        ax.plot(spe * np.arange(1, EPOCHS + 1), run.epoch_val, "o--", color="tab:orange", ms=4,
                label="val loss (per epoch)")
        ax.axhline(math.log(10), color="gray", ls=":", lw=1, label="ln 10")
    else:
        ax.axhline(1.0, color="gray", ls=":", lw=1, label="MSE of predicting the mean")
    ax.set_yscale("log")
    ax.set(title=title + (" (regression, MSE)" if regression else ""), xlabel="step",
           ylabel="loss (log scale)")
    tw = ax.twinx()
    gn = [math.sqrt(sum(v[i] ** 2 for v in run.grad_norm.values())) for i in steps]
    tw.plot(steps[::4], smooth(gn)[::4], lw=1, color="tab:green", ls="-.", label="grad norm (10-step average)")
    tw.set_yscale("log")
    tw.set_ylabel("grad norm (log scale)", color="tab:green")
    if title == "healthy":
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = tw.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7)
fig.suptitle("Bug zoo: each run has one planted bug; diagnose it from the curves", y=1.0)
fig.tight_layout()
key_path = IMG / "c4_3_bug_zoo.png"
fig.savefig(key_path, dpi=90, bbox_inches="tight")
with Image.open(key_path) as im:  # nine panels: a 64-colour palette keeps the committed PNG under ~150 KB
    im.convert("RGB").quantize(colors=64).save(key_path, optimize=True)
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Plant two bugs at once (for example "no_eval" and "val_leak") and see which symptom hides the other.
# - Add torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) to the lr_100x run: does it still diverge?
# - Run the overfit-one-batch test with each bug: which bugs does that test catch, and which does it miss?

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
