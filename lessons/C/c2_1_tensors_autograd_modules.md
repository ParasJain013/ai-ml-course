# C2.1 Tensors, autograd and `nn.Module`, checked against your C1.3 engine

**Core** · Part C, week C2 (course week 14) · ~2.5 h · Lab:
[`labs/C/c2_1_tensors_autograd_modules.py`](../../labs/C/c2_1_tensors_autograd_modules.py)

## Why it matters

Every model from here to the end of the course is written in PyTorch. You already built its core idea in C1.3: arrays
that record the operations made on them, and a `backward()` that replays the record in reverse. This lesson maps each
part of your engine to PyTorch's (`requires_grad`, `.grad_fn`, `.grad`, `zero_grad()`, `no_grad()`), proves the two agree
to $10^{-12}$, and adds the three things your engine lacked: tensors that share memory (views), modules that collect their
parameters for you (`nn.Module`), and a supported way to write your own backward (`torch.autograd.Function`). In a job,
the bugs this prevents are real and silent: a weight that never trains because it was not registered, an evaluation loop
that runs out of memory because it recorded a graph, a tensor changed through a view you did not know was one.

## Prerequisite check

- Can you predict the shape of `A + b` for `A` `(3, 4)` and `b` `(4,)`, and say what `.reshape` does to the order of the
  entries? If not, revisit [A1.2](../A/a1_2_numpy_arrays.md).
- Can you say why a value used twice in a graph gets the *sum* of two gradient contributions, and why the gradients must
  be zeroed before each step? If not, revisit [C1.3](c1_3_autograd_engine.md).
- Can you write the gradients of a dense layer, $\mathbf{G}_{\mathbf{W}} = \mathbf{X}^\top\boldsymbol{\Delta}$ and $\mathbf{G}_{\mathbf{b}} = $ the column sums of $\boldsymbol{\Delta}$? If not, revisit
  [C1.2](c1_2_backprop_by_hand.md).
- Can you check a gradient with central differences, and say why it is done in float64? If not, revisit
  [C1.3](c1_3_autograd_engine.md) and [C1.4](c1_4_stable_softmax_cross_entropy.md).

## Intuition

**A tensor is a NumPy array with two extras.** A **tensor** can live on a GPU (C2.3), and it can record the operations made on it for **autograd** (C1.3).
Almost everything else (shapes, broadcasting, indexing, `@`, reductions) works the way it does in NumPy, with small
spelling differences: `dim` for `axis`, `keepdim` for `keepdims`, `max(dim=1)` returning both values and indices.

**A tensor is a window onto memory.** Underneath every tensor is a flat block of numbers (its **storage**). The tensor
itself is just a description of how to read that block: a shape, and **strides**, the number of storage steps to move
one position along each axis. `x.view(2, 3)` and `x.T` create new descriptions of the same block, called **views**; no number is copied.
That makes them free, and it means writing through a view changes the original. A tensor whose rows sit one after
another in storage is **contiguous**. A transpose is not, so asking for a `view` of it in a shape that would need the
numbers in a different order fails, and `reshape` quietly copies instead. NumPy works the same way (A1.2); PyTorch just
makes it more visible because `view` refuses rather than copies.

**Autograd is your engine, in C++.** Set `requires_grad=True` on a tensor (a **leaf tensor**: one you created, not computed) and every operation on it records a node
(`.grad_fn`) holding its inputs and its backward rule, exactly like your `_prev` and `_backward`. `loss.backward()` walks the
nodes in reverse topological order and adds into `.grad` with `+=`. Two consequences carry over unchanged from C1.3:
gradients **accumulate** across `backward()` calls (so `optimizer.zero_grad()` before each step), and the recorded graph
keeps every intermediate tensor alive until `backward()` runs (so evaluation code turns recording off with
`torch.no_grad()`).

**Forgetting `zero_grad()` does not crash.** Each step then moves by the sum of every gradient so far. Early on, those
gradients point roughly the same way and the sum makes bigger steps, so training can even look *faster*. Then the sum
carries the network past the minimum and keeps pushing, and the loss blows up. The key plot shows exactly this, and it is
why the bug survives a quick glance at the first epoch.

**`nn.Module` is a container that knows its parameters.** Assign an **`nn.Parameter`** (or another module) as an attribute in
`__init__` of an **`nn.Module`** and it is registered: `parameters()` finds it for the optimizer, the **`state_dict`** (a dict
from names to tensors) includes it when you
save, and `.to(device)` and `.double()` convert it. Assign a plain tensor and none of that happens.

> **Bridge:** `nn.Module` is like a NestJS module with dependency injection: you declare the parts as class members and the
> framework discovers them, so `optimizer = SGD(model.parameters())` is the container resolving every provider for you.
> **Where it breaks:** NestJS fails loudly when a dependency is missing; PyTorch silently skips a tensor you forgot to wrap
> in `nn.Parameter`, and the model trains everything except that tensor.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{X}$ | a batch of inputs | `(n, d_in)` |
| $\mathbf{W}$ | a dense layer's weight in course notation | `(d_in, d_out)` |
| $\mathbf{W}_{\text{pt}}$ | the same weight as `nn.Linear` stores it, $\mathbf{W}^\top$ | `(d_out, d_in)` |
| $\mathbf{b}$ | bias | `(d_out,)` |
| $s_k$ | stride of axis $k$: storage steps per index step along axis $k$ | int |
| $\mathcal{L}$ | the scalar `backward()` is called on | scalar |
| $\mathbf{G}_v$ | $\partial\mathcal{L}/\partial v$, stored in `v.grad`; same shape as $v$ | shape of $v$ |
| $\mathbf{g}_t$ | the gradient computed at training step $t$ | shape of $\boldsymbol{\theta}$ |
| $\varepsilon$ | finite-difference step in `gradcheck` (`eps`) | scalar |

**Strides.** A 2-D tensor with strides $(s_0, s_1)$ and storage offset 0 finds entry $[i, j]$ (0-based, as in the code) at

$$\text{storage index} = i\,s_0 + j\,s_1.$$

A contiguous `(r, c)` tensor has strides $(c, 1)$: one step along a row moves 1 slot, one step down moves past a whole row
of $c$ slots. Transposing swaps the shape *and* the strides, so `t = v.T` of a `(2, 3)` tensor has shape `(3, 2)` and
strides $(1, 3)$. `view(new_shape)` only re-describes storage, so the new shape must be reachable with *some* strides. For a 1-D view there
is only one stride, so consecutive entries (in row-major order) must sit a fixed number of slots apart; in general, `view`
works when each group of axes you merge is evenly spaced in storage. `reshape` does the same when it can and copies when it cannot.

**`nn.Linear`.** PyTorch stores the weight transposed relative to this course's notation:

$$\texttt{nn.Linear}(\mathbf{X}) = \mathbf{X}\mathbf{W}_{\text{pt}}^\top + \mathbf{b} = \mathbf{X}\mathbf{W} + \mathbf{b}, \qquad \mathbf{W}_{\text{pt}} = \mathbf{W}^\top \text{ of shape } (d_{\text{out}}, d_{\text{in}}).$$

Its gradients are C1.2's, transposed to match the stored shape. Using $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$: $\mathbf{G}_{\mathbf{W}_{\text{pt}}} = (\mathbf{X}^\top\boldsymbol{\Delta})^\top = \boldsymbol{\Delta}^\top\mathbf{X}$, shape `(d_out, d_in)`,
where $\boldsymbol{\Delta} = \partial\mathcal{L}/\partial(\text{output})$ has shape `(n, d_out)`. When you copy weights between your own code and `nn.Linear`, transpose.

**Accumulation.** `backward()` does `v.grad += ` (the new gradient), never `=`. Without zeroing, the update at step $t$ is

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\,(\mathbf{g}_1 + \mathbf{g}_2 + \dots + \mathbf{g}_t).$$

While successive $\mathbf{g}$ agree, the bracket grows and the steps lengthen. Near a minimum the gradients change sign, but the
bracket still holds the whole history, so the parameters overshoot. (Momentum, C3.1, keeps a *decaying* sum of past
gradients on purpose; forgetting `zero_grad()` is the same thing with no decay at all.)

**What `gradcheck` tests.** For a function $f$ with input $\mathbf{x}$ (any shape), PyTorch builds the Jacobian (A4.2: one row per output
entry, one column per input entry) two ways: row by row from your `backward()`, called once per output entry with that
entry's incoming gradient set to 1 and all others 0; and column by column from central differences
$\frac{f(\mathbf{x} + \varepsilon\mathbf{e}_j) - f(\mathbf{x} - \varepsilon\mathbf{e}_j)}{2\varepsilon}$, where $\mathbf{e}_j$ is 1 in position $j$ and 0 elsewhere. It passes when every entry agrees
within `atol + rtol * |numerical|`. Each evaluation of $f$ is rounded, with a relative error of about **machine epsilon** (A3.4: about $2 \times 10^{-16}$ in float64,
$1.2 \times 10^{-7}$ in float32), so the difference quotient divides an error of about (machine epsilon) $\times |f|$ by $2\varepsilon$:
in float64 that is about $10^{-16}/10^{-6} = 10^{-10}$, far below the tolerance; in float32 it is about $10^{-7}/10^{-6} = 0.1$, so a correct
function fails. Always gradcheck in float64.

## Worked example by hand

**1. Strides.** `x = torch.arange(6.0)` has storage `[0, 1, 2, 3, 4, 5]`.

- `v = x.view(2, 3)`: shape `(2, 3)`, strides $(3, 1)$. $v[1, 2]$ is at $1 \cdot 3 + 2 \cdot 1 = 5$, the value 5. Row 0 is `[0, 1, 2]`, row 1 is `[3, 4, 5]`.
- `t = v.T`: shape `(3, 2)`, strides $(1, 3)$. $t[2, 1]$ is at $2 \cdot 1 + 1 \cdot 3 = 5$: the value 5, which is $v[1, 2]$ as a transpose should give.
- Reading `t` row by row visits storage slots $0, 3, 1, 4, 2, 5$. A 1-D view has a single stride, so it can only visit
  slots a fixed step apart ($0, 1, 2, \dots$ or $0, 2, 4, \dots$); this order steps $+3, -2, +3, \dots$, so `t.view(6)` is impossible and
  `t.reshape(6)` must copy.
- `v[0, 0] = 100` writes storage slot 0, which `x` also reads: `x[0]` becomes 100. `c = x.clone()` copies the storage, so
  `c[1] = -1` leaves `x[1] = 1`.

**2. Autograd, and what accumulation does.** The C1.3 example $e = (ab + b)^2$ at $a = 2$, $b = -3$: $c = ab = -6$, $d = c + b = -9$,
$e = 81$. Backward (C1.3): $\partial e/\partial d = 2d = -18$, then $\partial e/\partial a = b \cdot (-18) = 54$ and $\partial e/\partial b = -18 + a \cdot (-18) = -54$. A second `backward()` on the
same graph adds the same amounts again: `a.grad` $= 54 + 54 = 108$, `b.grad` $= -108$. Only leaves (tensors you created with
`requires_grad=True`) keep a `.grad`; $c$ is an intermediate, so `c.grad` is `None`.

**3. `nn.Linear(2, 1)` by hand.** $\mathbf{W}_{\text{pt}} = (0.5, -1.0)$ as a `(1, 2)` row, $\mathbf{b} = (0.25)$, and two examples
$\mathbf{X} = \begin{pmatrix}1 & 2\\ 3 & -1\end{pmatrix}$ (shape `(2, 2)`).

- Output row 1: $1 \cdot 0.5 + 2 \cdot (-1) + 0.25 = -1.25$. Row 2: $3 \cdot 0.5 + (-1)(-1) + 0.25 = 2.75$. Output shape `(2, 1)`.
- With $\mathcal{L} = $ the sum of the outputs, $\boldsymbol{\Delta}$ is a `(2, 1)` column of ones, so $\mathbf{G}_{\mathbf{W}_{\text{pt}}} = \boldsymbol{\Delta}^\top\mathbf{X} = (1 + 3, 2 - 1) = (4, 1)$: the column sums
  of $\mathbf{X}$, shape `(1, 2)`. $\mathbf{G}_{\mathbf{b}} = 1 + 1 = 2$, one per example.

```text
== worked example: views, strides and copies ==
x [0.0, 1.0, 2.0, 3.0, 4.0, 5.0] shape (6,) stride (1,)
v = x.view(2, 3) [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]] stride (3, 1)
t = v.T [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]] stride (1, 3)  contiguous: False
t[2, 1] lives at offset 2*1 + 1*3 = 5 -> 5.0
after v[0, 0] = 100: x[0] = 100.0  (a view writes through)
after c = x.clone(); c[1] = -1: x[1] = 1.0  (a copy does not)
same storage? v: True  t: True  c: False
t.view(6) fails: view size is not compatible with input tensor's size...
t.reshape(6) [100.0, 3.0, 1.0, 4.0, 2.0, 5.0] shares storage with x: False (reshape copied)
```

```text
== worked example: autograd in pytorch ==
forward: c = -6.0  d = -9.0  e = 81.0
e.grad_fn = PowBackward0, its inputs: ['AddBackward0']
leaves: a.is_leaf = True  c.is_leaf = False  c.requires_grad = True
after 1 backward: a.grad = 54.0  b.grad = -54.0  c.grad = None

== gradients accumulate ==
after 2 backward calls: a.grad = 108.0  b.grad = -108.0  (twice the true value)
after zeroing and one fresh backward: a.grad = 54.0  b.grad = -54.0
```

`e.grad_fn` is the node for `**2`; its input is the node for `+`. That chain of `grad_fn`s is your `_prev` list. The first
`backward()` passes `retain_graph=True`: by default PyTorch frees the graph's saved tensors after one backward pass, to
save memory, so calling it twice needs that flag.

```text
== worked example: nn.Linear by hand ==
weight [[0.5, -1.0]] shape (1, 2) (d_out, d_in)   bias [0.25]
out = X @ W.T + b = [[-1.25], [2.75]]
L = sum(out): dL/dweight = [[4.0, 1.0]] (column sums of X)  dL/dbias = [2.0] (n = 2)
```

## Key plot

![The training loss with zero_grad falls smoothly from 0.68 to 0.20 over 300 steps; without zero_grad it falls faster to about 0.1 for 140 steps, then jumps above 10 and oscillates between 1 and 6](img/c2_1_zero_grad.png)

The same network, data, seed and learning rate ($\eta = 0.5$, full-batch SGD on 200 `make_moons` points). The dashed run never
calls `zero_grad()`. For 140 steps it looks *better*, which is how this bug gets past a quick check. Then the accumulated
gradient overshoots and training is wrecked for good.

## From scratch in NumPy

Your NumPy code from Part A and your C1.3 engine are the reference implementations; PyTorch has to reproduce them.

**NumPy to PyTorch.** The lab writes the same array expressions in both libraries and asserts the results are equal. The
spellings that differ: `dim`/`keepdim` instead of `axis`/`keepdims`; `A.max(dim=1)` returns a pair `(values, indices)`;
`torch.where(cond, a, b)` as in NumPy. Two traps about dtype and memory:

- `torch.tensor([1.0, 2.0])` is **float32**, PyTorch's default; NumPy's default is float64. Mixing them in one operation
  either upcasts or raises, depending on the operation.
- `torch.from_numpy(arr)` **shares** memory with `arr` (a view across libraries, keeping `arr`'s dtype); `torch.tensor(arr)`
  copies. Changing the NumPy array afterwards changes the first and not the second.

```text
== numpy to pytorch ==
torch.tensor([1.0, 2.0]).dtype = torch.float32   torch.from_numpy(float64).dtype = torch.float64
A + b       (3, 4) + (4,)              shape (3, 4)   matches NumPy: OK
A * col     (3, 4) * (3, 1)            shape (3, 4)   matches NumPy: OK
col + b     (3, 1) + (4,)              shape (3, 4)   matches NumPy: OK
A @ A.T     (3, 4) @ (4, 3)            shape (3, 3)   matches NumPy: OK
A.sum(axis=0) / A.sum(dim=0)           shape (4,)     matches NumPy: OK
A.mean(axis=1, keepdims=True)          shape (3, 1)   matches NumPy: OK
A.max(axis=1) / A.max(dim=1).values    shape (3,)     matches NumPy: OK
A[A > 0].sum()                         shape ()       matches NumPy: OK
np.where / torch.where                 shape (3, 4)   matches NumPy: OK
from_numpy shares memory: after A_np[0, 0] = 99, A[0, 0] = 99.0
torch.tensor(A_np) copies: shares memory = False
```

**Your C1.3 engine against PyTorch's autograd.** The lab copies your `Tensor` class (labs are self-contained) and runs each
C1.3 test expression twice, once on your engine and once on float64 torch tensors with `requires_grad=True`, from the same
random inputs and with the same random output weighting $\mathcal{L} = \sum(\mathbf{R} \odot f(\dots))$. One lambda serves both engines, because
the method names match:

```python
def compare_with_torch(f, shapes, positive):
    arrays = [...]                                                    # the same random inputs
    ours = [Tensor(arr.copy()) for arr in arrays]
    theirs = [torch.tensor(arr, dtype=torch.float64, requires_grad=True) for arr in arrays]
    R = gen.normal(size=f(*ours).shape)                               # weight every output entry
    (f(*ours) * Tensor(R)).sum().backward()
    (f(*theirs) * torch.from_numpy(R)).sum().backward()
    return max(np.max(np.abs(o.grad - t.grad.numpy())) for o, t in zip(ours, theirs))
```

```text
== your C1.3 engine versus pytorch ==
add (3, 4) + (4,)      [broadcast]     max |ours - torch| < 1e-12  PASS
add (3, 1) + (1, 4)    [broadcast]     max |ours - torch| < 1e-12  PASS
mul (3, 4) * (3, 1)    [broadcast]     max |ours - torch| < 1e-12  PASS
matmul (3, 4) @ (4, 2)                 max |ours - torch| < 1e-12  PASS
sum axis 0                             max |ours - torch| < 1e-12  PASS
mean all                               max |ours - torch| < 1e-12  PASS
reshape (3, 4) -> (2, 6)               max |ours - torch| < 1e-12  PASS
relu                                   max |ours - torch| < 1e-12  PASS
exp                                    max |ours - torch| < 1e-12  PASS
log (positive inputs)                  max |ours - torch| < 1e-12  PASS
x used twice: x * x + x                max |ours - torch| < 1e-12  PASS
dense layer relu(X W + b)              max |ours - torch| < 1e-12  PASS
every C1.3 gradient matches PyTorch (float64, tolerance 1e-6): OK
```

Agreement to $10^{-12}$, far inside the $10^{-6}$ that P4 asks for, because both sides compute the same formulas in float64; the
only differences are the order of floating-point additions. In float32 the same comparison would differ around $10^{-7}$
relative, which is why P4 compares in float64.

## With PyTorch

**Turning recording off.** Two tools, for two jobs:

- **`torch.no_grad()`**, as `with torch.no_grad():`, records nothing inside the block. Results have `requires_grad=False` and no `grad_fn`, and no
  intermediate tensors are kept for a backward pass. Use it for evaluation (C2.2) and for updating weights by hand.
- `t.detach()` returns a tensor that shares storage with `t` but is cut out of the graph. Use it to take a value out
  (for logging, for a target that must not receive gradient) while the rest of the graph stays.

A leaf that requires grad cannot be changed in place while recording is on, because autograd would lose track of which
value it used; the same update inside `no_grad()` is how an optimizer step works.

```text
== no_grad and detach ==
inside no_grad: y.requires_grad = False, y.grad_fn = None
detach: y.requires_grad = True -> detached False, same storage = True
in-place update under no_grad: w = [0.5, 0.5, 0.5], still a leaf that requires grad: True
the same update with recording on fails: a leaf Variable that requires grad is being used in an in-place operat...
```

**Your own `Linear`.** A module subclasses `nn.Module`, calls `super().__init__()` first (that sets up the registries), assigns
its parameters in `__init__` and defines `forward`. Calling `module(x)` runs `forward(x)`.

```python
class MyLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        bound = 1.0 / d_in**0.5                                       # nn.Linear's default range
        self.W = nn.Parameter(torch.empty(d_in, d_out).uniform_(-bound, bound))   # (d_in, d_out)
        self.b = nn.Parameter(torch.empty(d_out).uniform_(-bound, bound))
        self.scale = torch.ones(d_out)                                # plain tensor: NOT registered
        self.register_buffer("calls", torch.zeros((), dtype=torch.long))  # saved, not trained

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x @ self.W + self.b                                    # (n, d_in) @ (d_in, d_out)
```

Three kinds of attribute: an `nn.Parameter` is trained and saved; a **buffer** is saved and moved with the module but not
trained (BatchNorm's running averages in C3.4 are buffers); a plain tensor is neither. The lab copies `MyLinear`'s weight
into an `nn.Linear` (transposed) and checks that outputs and gradients agree:

```text
== your own Linear module ==
forward matches nn.Linear: OK
gradients match nn.Linear (W.grad == weight.grad.T): OK
named_parameters: [('W', (4, 3)), ('b', (3,))]
state_dict:       [('W', (4, 3)), ('b', (3,)), ('calls', ())]
nn.Linear state_dict: [('weight', (3, 4)), ('bias', (3,))]
`scale` registered? False   .double() converted it? torch.float32
parameter count: 15 (4*3 + 3)
```

`.double()` converted `W` and `b` to float64 but left `scale` as float32: the module does not know it exists. The same
happens with `.to("cuda")`, and the next forward pass fails with a device mismatch (C2.3).

**A custom `autograd.Function`.** When an operation needs a backward that autograd cannot derive (a non-differentiable step
you want to give a "straight-through" gradient, a fused kernel, a numerically better formula), you write the pair
yourself. `forward` computes the output and saves what `backward` needs on `ctx`; `backward` receives
$\mathbf{G}_{\text{out}}$ and returns $\mathbf{G}_{\text{in}}$, one gradient per input of `forward`. You call it through `.apply`, and you prove it with **`gradcheck`**.

```python
class MyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)                     # kept by autograd until backward runs
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out * (x > 0).to(grad_out.dtype)  # C1.3's relu rule
```

`gradcheck` passes it, fails a version that forgets the mask, and fails the *correct* version in float32, for the
rounding reason in the math section. The inputs are pushed at least 0.1 away from 0, because a finite difference that
straddles the kink measures a slope of about 0.5, which no correct backward returns.

```text
== custom autograd.Function and gradcheck ==
inputs: shape (4, 5), float64, min |x| = 0.120
gradcheck(MyReLU): True
gradcheck(BrokenReLU): False
gradcheck(MyReLU) in float32: False  (float32 rounding, not a bug)
MyReLU gradient equals torch.relu's mask: OK
```

**The training step, assembled.** With modules and an optimizer, the loop from C1.3 becomes:

```python
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.SGD(model.parameters(), lr=0.5)       # the optimizer holds references to the parameters
for _ in range(steps):
    opt.zero_grad()                                     # p.grad = None for every parameter
    loss = nn.BCEWithLogitsLoss()(model(X).squeeze(1), y)   # logistic loss from logits (B2.1)
    loss.backward()                                     # fills p.grad
    opt.step()                                          # p -= lr * p.grad, under no_grad
```

```text
== key plot: forgetting zero_grad ==
step   0: with zero_grad 0.6794   without 0.6794
step  50: with zero_grad 0.3186   without 0.1130
step 100: with zero_grad 0.2979   without 0.1126
step 150: with zero_grad 0.2811   without 13.9063
step 299: with zero_grad 0.2007   without 3.9979
saved lessons/C/img/c2_1_zero_grad.png
```

## In practice

- **When to use it:** all of it, every day. `nn.Module` for every model; `no_grad()` (or `torch.inference_mode()`, a
  stricter, slightly faster variant) for every evaluation and prediction; a custom `autograd.Function` rarely, and
  always with a float64 `gradcheck` next to it.
- **Failure modes:**
  - *Missing `zero_grad()`.* Training looks fine, even fast, then diverges. Notice it by a loss that drops unusually fast
    and then spikes; check that `zero_grad()` sits inside the loop, before `backward()`.
  - *An unregistered parameter.* A tensor or a Python `list` of layers stored on the module is invisible to
    `parameters()`. Use `nn.Parameter`, and `nn.ModuleList` / `nn.ModuleDict` for collections. Notice it by printing
    `sum(p.numel() for p in model.parameters())` and comparing with your own count.
  - *Writing through a view.* Changing a slice, a `view` or a `from_numpy` tensor changes the original. Use `.clone()` when
    you need an independent copy. Autograd raises an error if a tensor it saved for backward was modified in place.
  - *dtype mix-ups.* float64 NumPy data meeting float32 weights raises "expected scalar type Float but found Double". Convert
    data once, at the edge: `torch.from_numpy(X).float()`.
  - *Holding on to graphs.* Accumulating `total += loss` (a tensor) instead of `total += loss.item()` keeps every step's graph
    alive and memory grows each step.
  - *`nn.Linear`'s transposed weight.* Copying weights from your own `(d_in, d_out)` code without `.T` gives a shape error when
    $d_{\text{in}} \ne d_{\text{out}}$, and silently wrong results when they are equal.
- **Defaults that work:** float32 for training and float64 for gradient checks; `optimizer.zero_grad()` (its default,
  `set_to_none=True`, sets gradients to `None` rather than zero; VERIFY (as of 2026-11), torch 2.14.1); `.item()` for anything you
  log; `print(model)` and a parameter count after building any model.

## Exercises

Save your work to `my-work/C/c2_1_tensors_autograd_modules.md` (or `.py`) and ask for a review.

1. **By hand:** (a) `x = torch.arange(12.0).view(3, 4)`. Give the strides of `x`, of `x.T`, and of `x[:, 1:3]` (a slice is
   also a view; its storage offset is 1), and the storage index of `x.T[3, 2]`. Which of the three is contiguous?
   (b) `lin = nn.Linear(3, 2)` with weight $\begin{pmatrix}1 & 0 & -1\\ 2 & 1 & 0\end{pmatrix}$ and bias $(0, 1)$, input $\mathbf{x} = (1, 2, 3)$ as a `(1, 3)` batch, and
   $\mathcal{L} = \sum(\text{out}^2)$. Compute the output, `lin.weight.grad` and `lin.bias.grad` with their shapes. (c) If the training loop
   calls `loss.backward()` twice per step (by mistake) and `zero_grad()` once, what update does SGD make, compared with the
   correct loop?
2. **Code:** Write a module `MLP(sizes: list[int])` that builds `len(sizes) - 1` instances of your `MyLinear` with ReLU
   between them (none after the last). Store the layers so that they are registered. Then: (a) show that a version
   storing them in a plain Python `list` reports 0 parameters; (b) copy the weights of your `MLP([4, 8, 3])` into an
   `nn.Sequential` of `nn.Linear` and `nn.ReLU` and assert the outputs and every parameter's gradient match to $10^{-12}$ in
   float64; (c) write `Square` as a custom `autograd.Function` ($f(x) = x^2$) and pass `gradcheck`; then show a version whose
   backward returns `grad_out * x` fails.
3. **Think:** A colleague's evaluation function computes the validation loss with the model in training mode and without
   `torch.no_grad()`, and adds `loss` (not `loss.item()`) to a running total. List each problem this causes, what you
   would see (in memory, in speed, in the numbers), and the fix for each. Which of them change the reported metric and
   which only waste resources?

## Takeaways

1. A PyTorch tensor is a NumPy-like array that can record operations and live on a GPU; its spelling differs (`dim`,
   `keepdim`), its default float type is float32, and `from_numpy` shares memory.
2. A tensor is storage plus shape and strides. `view` and transposes share storage; `clone` copies; `reshape` copies only when
   it must. A write through a view changes the original.
3. PyTorch's autograd is your C1.3 engine: `grad_fn` nodes, reverse topological order, `+=` into `.grad`. Your engine's
   gradients match it to $10^{-12}$ in float64.
4. Gradients accumulate across `backward()` calls, so call `zero_grad()` every step. Forgetting it can look faster at first
   and then diverge.
5. `nn.Module` registers `nn.Parameter`s, sub-modules and buffers, and only those are trained, saved and moved. `nn.Linear`
   stores its weight as `(d_out, d_in)`.
6. A custom `torch.autograd.Function` pairs a forward with a hand-written backward; prove it with `gradcheck` in float64,
   away from kinks.

**What builds on this:** [C2.2](c2_2_dataset_dataloader_training_loop.md) (the data pipeline and the reusable training and
evaluation loops); [C2.3](c2_3_saving_reproducibility_devices.md) (saving `state_dict`s and moving modules between devices);
[C3.1](c3_1_optimizers.md) (momentum, a decaying version of the accumulation you saw here); [C4.3](c4_3_debugging_training.md)
(debugging training runs); P4 (your engine matched against PyTorch, parameter by parameter).

**References:** A. Paszke et al., "PyTorch: an imperative style, high-performance deep learning library", *NeurIPS*, 2019.
PyTorch documentation: "Autograd mechanics" (VERIFY link: https://pytorch.org/docs/stable/notes/autograd.html), "Extending
PyTorch" (VERIFY link: https://pytorch.org/docs/stable/notes/extending.html), and "Tensor Views" (VERIFY link:
https://pytorch.org/docs/stable/tensor_view.html). PyTorch tutorials, "Learn the Basics" (VERIFY link:
https://pytorch.org/tutorials/beginner/basics/intro.html).
