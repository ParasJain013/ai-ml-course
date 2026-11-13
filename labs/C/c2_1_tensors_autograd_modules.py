# %% [markdown]
# # C2.1 Tensors, autograd and `nn.Module`, checked against your C1.3 engine — lab
# Lesson: lessons/C/c2_1_tensors_autograd_modules.md
# Run: uv run python labs/C/c2_1_tensors_autograd_modules.py   (CPU, defaults: ~5 s)
# GPU: no

# %%
from __future__ import annotations

import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
from sklearn.datasets import make_moons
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
OUT = ROOT / "outputs" / "c2_1"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "C" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


def show(M: FloatArray | torch.Tensor) -> str:
    """Format a small array or tensor on one line, rounded to 4 decimals, without -0.0."""
    arr = M.detach().cpu().numpy() if isinstance(M, torch.Tensor) else np.asarray(M)
    return str((np.round(arr.astype(np.float64), 4) + 0.0).tolist())


# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU. Defaults fit the laptop CPU in < 5 min.
# Nothing here needs a GPU and everything is tiny, so GPU_SCALE changes nothing in this lab.
GPU_SCALE = False
N_MOONS = 200  # points for the zero_grad demo
STEPS = 300  # full-batch steps in the zero_grad demo
LR = 0.5
print(f"~ torch {torch.__version__}, device {DEVICE}")

# %%
# Data: the worked-example tensors are typed in by hand; make_moons feeds the zero_grad demo at the end.
section("data")
X_moons, y_moons = make_moons(n_samples=N_MOONS, noise=0.2, random_state=SEED)
print(f"make_moons: X {X_moons.shape} {X_moons.dtype}, y {y_moons.shape}, class balance {y_moons.mean():.2f}")

# %%
# Worked example by hand: a tensor is (storage, shape, strides). Views share storage; copies do not.
section("worked example: views, strides and copies")
x = torch.arange(6.0)  # storage [0, 1, 2, 3, 4, 5]
v = x.view(2, 3)  # same storage, shape (2, 3), strides (3, 1)
t = v.T  # same storage, shape (3, 2), strides (1, 3)
print(f"x {show(x)} shape {tuple(x.shape)} stride {x.stride()}")
print(f"v = x.view(2, 3) {show(v)} stride {v.stride()}")
print(f"t = v.T {show(t)} stride {t.stride()}  contiguous: {t.is_contiguous()}")
print(f"t[2, 1] lives at offset 2*{t.stride(0)} + 1*{t.stride(1)} = {2 * t.stride(0) + 1 * t.stride(1)} -> {x[2 * t.stride(0) + t.stride(1)].item()}")
v[0, 0] = 100.0
print(f"after v[0, 0] = 100: x[0] = {x[0].item()}  (a view writes through)")
c = x.clone()
c[1] = -1.0
print(f"after c = x.clone(); c[1] = -1: x[1] = {x[1].item()}  (a copy does not)")
print(f"same storage? v: {v.data_ptr() == x.data_ptr()}  t: {t.data_ptr() == x.data_ptr()}  c: {c.data_ptr() == x.data_ptr()}")
try:
    t.view(6)
except RuntimeError as exc:
    print(f"t.view(6) fails: {str(exc).splitlines()[0][:52]}...")
r = t.reshape(6)
print(f"t.reshape(6) {show(r)} shares storage with x: {r.data_ptr() == x.data_ptr()} (reshape copied)")

# %%
# NumPy to PyTorch: the same array code, translated, and checked to give the same numbers.
section("numpy to pytorch")
A_np = rng.normal(size=(3, 4))
b_np = rng.normal(size=(4,))
col_np = rng.normal(size=(3, 1))
A, b_t, col = torch.from_numpy(A_np), torch.from_numpy(b_np), torch.from_numpy(col_np)
print(f"torch.tensor([1.0, 2.0]).dtype = {torch.tensor([1.0, 2.0]).dtype}   torch.from_numpy(float64).dtype = {A.dtype}")
pairs = [
    ("A + b       (3, 4) + (4,)", A_np + b_np, A + b_t),
    ("A * col     (3, 4) * (3, 1)", A_np * col_np, A * col),
    ("col + b     (3, 1) + (4,)", col_np + b_np, col + b_t),
    ("A @ A.T     (3, 4) @ (4, 3)", A_np @ A_np.T, A @ A.T),
    ("A.sum(axis=0) / A.sum(dim=0)", A_np.sum(axis=0), A.sum(dim=0)),
    ("A.mean(axis=1, keepdims=True)", A_np.mean(axis=1, keepdims=True), A.mean(dim=1, keepdim=True)),
    ("A.max(axis=1) / A.max(dim=1).values", A_np.max(axis=1), A.max(dim=1).values),
    ("A[A > 0].sum()", A_np[A_np > 0].sum(), A[A > 0].sum()),
    ("np.where / torch.where", np.where(A_np > 0, A_np, 0.0), torch.where(A > 0, A, 0.0)),
]
for label, ours, theirs in pairs:
    np.testing.assert_allclose(theirs.numpy(), ours, rtol=1e-12, atol=1e-12)
    print(f"{label:<38} shape {str(tuple(theirs.shape)):<8} matches NumPy: OK")
A_np[0, 0] = 99.0
print(f"from_numpy shares memory: after A_np[0, 0] = 99, A[0, 0] = {A[0, 0].item()}")
print(f"torch.tensor(A_np) copies: shares memory = {torch.tensor(A_np).data_ptr() == A.data_ptr()}")

# %%
# Worked example by hand: autograd in PyTorch. e = (a b + b)^2 at a = 2, b = -3 (the C1.3 example).
section("worked example: autograd in pytorch")
a = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
b = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
c_ = a * b
d_ = c_ + b
e = d_**2
print(f"forward: c = {c_.item()}  d = {d_.item()}  e = {e.item()}")
print(f"e.grad_fn = {type(e.grad_fn).__name__}, its inputs: {[type(f[0]).__name__ for f in e.grad_fn.next_functions]}")
print(f"leaves: a.is_leaf = {a.is_leaf}  c.is_leaf = {c_.is_leaf}  c.requires_grad = {c_.requires_grad}")
e.backward(retain_graph=True)  # keep the graph so the next cell can call backward() on it again
with warnings.catch_warnings():  # reading .grad of a non-leaf warns; the None is the point here
    warnings.simplefilter("ignore", UserWarning)
    print(f"after 1 backward: a.grad = {a.grad.item()}  b.grad = {b.grad.item()}  c.grad = {c_.grad}")

# %%
# .grad accumulates: a second backward() adds to it. zero_grad() (here: setting to None) resets it.
section("gradients accumulate")
e.backward()
print(f"after 2 backward calls: a.grad = {a.grad.item()}  b.grad = {b.grad.item()}  (twice the true value)")
a.grad, b.grad = None, None  # what optimizer.zero_grad() does by default (set_to_none=True)
e2 = (a * b + b) ** 2
e2.backward()
print(f"after zeroing and one fresh backward: a.grad = {a.grad.item()}  b.grad = {b.grad.item()}")

# %%
# no_grad and detach: two ways to stop recording.
section("no_grad and detach")
w = torch.ones(3, requires_grad=True)
with torch.no_grad():
    y_ng = w * 2
print(f"inside no_grad: y.requires_grad = {y_ng.requires_grad}, y.grad_fn = {y_ng.grad_fn}")
y_rec = w * 2
y_det = y_rec.detach()
print(f"detach: y.requires_grad = {y_rec.requires_grad} -> detached {y_det.requires_grad}, same storage = {y_det.data_ptr() == y_rec.data_ptr()}")
with torch.no_grad():
    w -= 0.5 * torch.ones(3)  # an in-place update of a leaf: allowed only outside the graph
print(f"in-place update under no_grad: w = {show(w)}, still a leaf that requires grad: {w.is_leaf and w.requires_grad}")
try:
    w -= 0.5
except RuntimeError as exc:
    print(f"the same update with recording on fails: {str(exc)[:70]}...")

# %%
# The C1.3 tensor engine, copied (labs are self-contained), to compare its gradients with PyTorch's.
# from labs/C/c1_3_autograd_engine.py
section("your C1.3 engine versus pytorch")


def topological_order(root: Tensor) -> list[Tensor]:
    """Every node reachable from root, each after all of its inputs (iterative DFS post-order)."""
    order: list[Tensor] = []
    visited: set[int] = set()
    stack: list[tuple[Tensor, bool]] = [(root, False)]
    while stack:
        node, inputs_done = stack.pop()
        if inputs_done:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))
        for child in node._prev:
            if id(child) not in visited:
                stack.append((child, False))
    return order


def unbroadcast(grad: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """Sum a gradient down to `shape`, undoing NumPy broadcasting. grad (broadcast shape) -> shape."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """A NumPy array that records the operations producing it, for reverse-mode autodiff."""

    def __init__(self, data: FloatArray | float, _prev: tuple[Tensor, ...] = (), op: str = "") -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._prev = _prev
        self._backward: Callable[[], None] = lambda: None
        self.op = op

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __add__(self, other: Tensor | float) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    def __mul__(self, other: Tensor | float) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += unbroadcast(other.data * out.grad, self.shape)
            other.grad += unbroadcast(self.data * out.grad, other.shape)

        out._backward = _backward
        return out

    def __matmul__(self, other: Tensor) -> Tensor:
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward() -> None:
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def sum(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward() -> None:
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.shape)

        out._backward = _backward
        return out

    def mean(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        count = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / count)

    def reshape(self, *shape: int) -> Tensor:
        out = Tensor(self.data.reshape(shape), (self,), "reshape")

        def _backward() -> None:
            self.grad += out.grad.reshape(self.shape)

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        out = Tensor(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward() -> None:
            self.grad += (self.data > 0) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> Tensor:
        out = Tensor(np.exp(self.data), (self,), "exp")

        def _backward() -> None:
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = Tensor(np.log(self.data), (self,), "log")

        def _backward() -> None:
            self.grad += out.grad / self.data

        out._backward = _backward
        return out

    def backward(self) -> None:
        """Backpropagate from a scalar (size-1) tensor."""
        if self.data.size != 1:
            raise ValueError(f"backward() needs a scalar output, got shape {self.shape}")
        order = topological_order(self)
        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            node._backward()


def compare_with_torch(f: Callable[..., object], shapes: tuple[tuple[int, ...], ...], positive: bool) -> float:
    """Run f on our Tensors and on float64 torch tensors; return the worst |grad difference|."""
    gen = np.random.default_rng(1)
    arrays = [gen.uniform(0.5, 2.0, s) if positive else gen.normal(size=s) for s in shapes]
    ours = [Tensor(arr.copy()) for arr in arrays]
    theirs = [torch.tensor(arr, dtype=torch.float64, requires_grad=True) for arr in arrays]
    out_ours = f(*ours)
    R = gen.normal(size=out_ours.shape)  # random output weights, as in C1.3's gradient checks
    (out_ours * Tensor(R)).sum().backward()
    (f(*theirs) * torch.from_numpy(R)).sum().backward()
    return max(float(np.max(np.abs(o.grad - t.grad.numpy()))) for o, t in zip(ours, theirs))


# Each lambda works on both engines: the method names match (sum, mean, reshape, relu, exp, log) except
# that torch spells the axis argument `dim`, so the reductions are written positionally.
checks: list[tuple[str, Callable[..., object], tuple[tuple[int, ...], ...], bool]] = [
    ("add (3, 4) + (4,)      [broadcast]", lambda p, q: p + q, ((3, 4), (4,)), False),
    ("add (3, 1) + (1, 4)    [broadcast]", lambda p, q: p + q, ((3, 1), (1, 4)), False),
    ("mul (3, 4) * (3, 1)    [broadcast]", lambda p, q: p * q, ((3, 4), (3, 1)), False),
    ("matmul (3, 4) @ (4, 2)", lambda p, q: p @ q, ((3, 4), (4, 2)), False),
    ("sum axis 0", lambda p: p.sum(0), ((3, 4),), False),
    ("mean all", lambda p: p.mean(), ((3, 4),), False),
    ("reshape (3, 4) -> (2, 6)", lambda p: p.reshape(2, 6), ((3, 4),), False),
    ("relu", lambda p: p.relu(), ((3, 4),), False),
    ("exp", lambda p: p.exp(), ((3, 4),), False),
    ("log (positive inputs)", lambda p: p.log(), ((3, 4),), True),
    ("x used twice: x * x + x", lambda p: p * p + p, ((3, 4),), False),
    ("dense layer relu(X W + b)", lambda p, q, r: (p @ q + r).relu(), ((5, 3), (3, 4), (4,)), False),
]
worst_all = 0.0
for label, fn, shapes, positive in checks:
    diff = compare_with_torch(fn, shapes, positive)
    worst_all = max(worst_all, diff)
    print(f"{label:<38} max |ours - torch| {'< 1e-12' if diff < 1e-12 else f'{diff:.1e}'}  {'PASS' if diff <= 1e-6 else 'FAIL'}")
assert worst_all <= 1e-6, worst_all
print("every C1.3 gradient matches PyTorch (float64, tolerance 1e-6): OK")

# %%
# Worked example by hand: nn.Linear stores its weight as (d_out, d_in) and computes X @ W.T + b.
section("worked example: nn.Linear by hand")
lin = nn.Linear(2, 1).double()
with torch.no_grad():
    lin.weight.copy_(torch.tensor([[0.5, -1.0]]))
    lin.bias.copy_(torch.tensor([0.25]))
Xh = torch.tensor([[1.0, 2.0], [3.0, -1.0]], dtype=torch.float64)
out = lin(Xh)  # (2, 1)
print(f"weight {show(lin.weight)} shape {tuple(lin.weight.shape)} (d_out, d_in)   bias {show(lin.bias)}")
print(f"out = X @ W.T + b = {show(out)}")
out.sum().backward()
print(f"L = sum(out): dL/dweight = {show(lin.weight.grad)} (column sums of X)  dL/dbias = {show(lin.bias.grad)} (n = 2)")

# %%
# From scratch: your own Linear module with nn.Parameter, compared with nn.Linear.
section("your own Linear module")


class MyLinear(nn.Module):
    """A dense layer y = x W + b with W stored as (d_in, d_out), as in the course notation."""

    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        bound = 1.0 / d_in**0.5  # nn.Linear's default range, so the two start alike in distribution
        self.W = nn.Parameter(torch.empty(d_in, d_out).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(d_out).uniform_(-bound, bound))
        self.scale = torch.ones(d_out)  # a plain tensor attribute: NOT registered (the classic bug)
        self.register_buffer("calls", torch.zeros((), dtype=torch.long))  # state that is not trained

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (n, d_in) -> (n, d_out)."""
        self.calls += 1
        return x @ self.W + self.b


torch.manual_seed(SEED)
mine = MyLinear(4, 3).double()
ref = nn.Linear(4, 3).double()
with torch.no_grad():
    ref.weight.copy_(mine.W.T)  # (d_in, d_out) -> (d_out, d_in)
    ref.bias.copy_(mine.b)
Xl = torch.from_numpy(rng.normal(size=(5, 4)))
out_mine, out_ref = mine(Xl), ref(Xl)
np.testing.assert_allclose(out_mine.detach().numpy(), out_ref.detach().numpy(), rtol=1e-12, atol=1e-12)
print("forward matches nn.Linear: OK")
out_mine.pow(2).sum().backward()
out_ref.pow(2).sum().backward()
np.testing.assert_allclose(mine.W.grad.numpy(), ref.weight.grad.T.numpy(), rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(mine.b.grad.numpy(), ref.bias.grad.numpy(), rtol=1e-12, atol=1e-12)
print("gradients match nn.Linear (W.grad == weight.grad.T): OK")
print("named_parameters:", [(name, tuple(p.shape)) for name, p in mine.named_parameters()])
print("state_dict:      ", [(key, tuple(val.shape)) for key, val in mine.state_dict().items()])
print("nn.Linear state_dict:", [(key, tuple(val.shape)) for key, val in ref.state_dict().items()])
print(f"`scale` registered? {'scale' in mine.state_dict()}   .double() converted it? {mine.scale.dtype}")
print(f"parameter count: {sum(p.numel() for p in mine.parameters())} (4*3 + 3)")

# %%
# A custom autograd.Function: ReLU with a hand-written backward, verified with gradcheck.
section("custom autograd.Function and gradcheck")


class MyReLU(torch.autograd.Function):
    """ReLU with a hand-written backward: grad_in = grad_out * 1[x > 0]."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)  # what backward needs, kept by autograd until backward runs
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_out * (x > 0).to(grad_out.dtype)


class BrokenReLU(torch.autograd.Function):
    """The same forward with a wrong backward (it forgets the mask)."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out


gen_t = torch.Generator().manual_seed(SEED)
x_check = torch.randn(4, 5, dtype=torch.float64, generator=gen_t)
x_check = (x_check + 0.1 * torch.sign(x_check)).requires_grad_()  # push values away from the kink at 0
print(f"inputs: shape {tuple(x_check.shape)}, float64, min |x| = {x_check.abs().min().item():.3f}")
print(f"gradcheck(MyReLU): {torch.autograd.gradcheck(MyReLU.apply, (x_check,), eps=1e-6, atol=1e-6)}")
print(f"gradcheck(BrokenReLU): {torch.autograd.gradcheck(BrokenReLU.apply, (x_check,), eps=1e-6, atol=1e-6, raise_exception=False)}")
x32 = x_check.detach().float().requires_grad_()
warnings.filterwarnings("ignore", message="Input #0 requires gradient and is not a double")  # we know
print(f"gradcheck(MyReLU) in float32: {torch.autograd.gradcheck(MyReLU.apply, (x32,), eps=1e-6, atol=1e-6, raise_exception=False)}  (float32 rounding, not a bug)")
y_custom = MyReLU.apply(x_check)
y_custom.sum().backward()
np.testing.assert_allclose(x_check.grad.numpy(), (x_check.detach() > 0).double().numpy())
print("MyReLU gradient equals torch.relu's mask: OK")

# %%
# Key plot: the same MLP trained with and without zero_grad(). Without it, gradients pile up.
section("key plot: forgetting zero_grad")
X_m = torch.tensor(X_moons, dtype=torch.float32)
y_m = torch.tensor(y_moons, dtype=torch.float32)


def train_moons(zero_grad: bool) -> list[float]:
    """Full-batch SGD on make_moons for STEPS steps; returns the loss at every step."""
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(STEPS):
        if zero_grad:
            opt.zero_grad()
        loss = loss_fn(model(X_m).squeeze(1), y_m)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


loss_ok = train_moons(zero_grad=True)
loss_bad = train_moons(zero_grad=False)
for step in (0, 50, 100, 150, STEPS - 1):
    print(f"step {step:>3}: with zero_grad {loss_ok[step]:.4f}   without {loss_bad[step]:.4f}")
fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
ax.plot(loss_ok, "-", label="opt.zero_grad() every step")
ax.plot(loss_bad, "--", label="zero_grad() forgotten")
ax.set(title="Without zero_grad(): faster at first, then the loss blows up",
       xlabel="full-batch SGD step", ylabel="training loss (BCE, log scale)", yscale="log")
ax.legend(loc="best")
fig.tight_layout()
key_path = IMG / "c2_1_zero_grad.png"
fig.savefig(key_path, dpi=120, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Replace `self.W = nn.Parameter(...)` with a plain tensor and print list(mine.parameters()):
#   the optimizer would never see it, and the layer would never train.
# - Call e.backward() twice without retain_graph=True: PyTorch frees the graph after the first call
#   and the second raises "Trying to backward through the graph a second time".
# - Change MyReLU.backward to use (x >= 0) and run gradcheck on an input containing an exact 0.0:
#   both versions fail, because the numerical derivative at a kink is 0.5, not 0 or 1.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
