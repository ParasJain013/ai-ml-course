# Answer key: C2.1 Tensors, autograd and `nn.Module`, checked against your C1.3 engine

Lesson: [`lessons/C/c2_1_tensors_autograd_modules.md`](../../../lessons/C/c2_1_tensors_autograd_modules.md)

## Exercise 1 (by hand)

**Solution (a).** `x = torch.arange(12.0).view(3, 4)` is contiguous with shape `(3, 4)`, so its strides are $(4, 1)$: one step down a
column skips a row of 4 slots.

- `x.T`: shape `(4, 3)`, strides swapped to $(1, 4)$. `x.T[3, 2]` is at storage index $3 \cdot 1 + 2 \cdot 4 = 11$, the value 11. Check: it should be
  `x[2, 3]` $= 2 \cdot 4 + 3 = 11$ ✓.
- `x[:, 1:3]`: shape `(3, 2)`, strides unchanged $(4, 1)$, storage offset 1 (it starts at `x[0, 1]`). Entry $[i, j]$ is at $1 + 4i + j$.
- Only `x` is contiguous. `x.T` reads storage in the order 0, 4, 8, 1, ...; the slice reads 1, 2, then jumps to 5, 6: its rows
  are not adjacent in storage.

**(b)** $\mathbf{W}_{\text{pt}} = \begin{pmatrix}1 & 0 & -1\\ 2 & 1 & 0\end{pmatrix}$ `(2, 3)`, $\mathbf{b} = (0, 1)$, $\mathbf{x} = (1, 2, 3)$ as `(1, 3)`.

- out $= \mathbf{x}\mathbf{W}_{\text{pt}}^\top + \mathbf{b}$: unit 1: $1 + 0 - 3 + 0 = -2$; unit 2: $2 + 2 + 0 + 1 = 5$. out $= (-2, 5)$, shape `(1, 2)`.
- $\mathcal{L} = (-2)^2 + 5^2 = 29$. $\boldsymbol{\Delta} = \partial\mathcal{L}/\partial\text{out} = 2\,\text{out} = (-4, 10)$, shape `(1, 2)`.
- `weight.grad` $= \boldsymbol{\Delta}^\top\mathbf{x} = \begin{pmatrix}-4\\ 10\end{pmatrix}(1, 2, 3) = \begin{pmatrix}-4 & -8 & -12\\ 10 & 20 & 30\end{pmatrix}$, shape `(2, 3)` like the weight.
- `bias.grad` $= $ column sums of $\boldsymbol{\Delta}$ $= (-4, 10)$, shape `(2,)`.

**(c)** On the same graph, the second `backward()` raises "Trying to backward through the graph a second time", because
the saved tensors were freed after the first. If the code re-runs the forward pass (or passes `retain_graph=True`), the
second call *adds* the same gradient again: `p.grad` $= 2\mathbf{g}$, and SGD steps by $\eta \cdot 2\mathbf{g}$. That is the correct loop with the learning rate
doubled. With dropout in the model the two forwards differ and the step is the sum of two different noisy gradients.

```text
== exercise 1 check ==
(a) x stride (4, 1)  x.T stride (1, 4)  x[:, 1:3] stride (4, 1) offset 1
    x.T[3, 2] = 11.0 at storage index 3*1 + 2*4 = 11
    contiguous: x True  x.T False  x[:, 1:3] False
(b) out [[-2.0, 5.0]]  weight.grad [[-4.0, -8.0, -12.0], [10.0, 20.0, 30.0]] (2, 3)  bias.grad [-4.0, 10.0]
```

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Strides of `x` and `x.T` | 2 |
| (a) Slice strides $(4, 1)$ with offset 1 | 1 |
| (a) Storage index 11, checked against `x[2, 3]` | 1 |
| (a) Only `x` contiguous, with a reason | 1 |
| (b) Output $(-2, 5)$ using $\mathbf{x}\mathbf{W}_{\text{pt}}^\top$, not $\mathbf{x}\mathbf{W}_{\text{pt}}$ | 2 |
| (b) `weight.grad` correct, shape `(2, 3)` | 2 |
| (b) `bias.grad` $(-4, 10)$ | 1 |
| (c) Error on a freed graph, or $2\mathbf{g}$ = doubled learning rate | 2 |

**Likely mistakes:**

- Treating the slice as contiguous because its strides "look normal". Equal strides to the parent do not make a slice
  contiguous; the rows have gaps.
- Multiplying by $\mathbf{W}_{\text{pt}}$ without the transpose (the shapes `(1, 3) @ (2, 3)` do not even match; a rusty engineer then
  transposes $\mathbf{x}$ instead and gets nonsense).
- Forgetting the factor 2 from the square in $\boldsymbol{\Delta}$, giving `weight.grad` half the right size.
- Answering (c) with "it is fine, gradients are the same": they are the same direction but twice the size.

## Exercise 2 (code)

**Solution:** [`c2_1_tensors_autograd_modules_ex2.py`](c2_1_tensors_autograd_modules_ex2.py). The key lines:

```python
class MLP(nn.Module):
    def __init__(self, sizes: list[int]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(MyLinear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))

with torch.no_grad():                                   # copying weights is not part of the graph
    for mine, theirs in zip(mlp.layers, [ref[0], ref[2]]):
        theirs.weight.copy_(mine.W.T)                   # (d_in, d_out) -> (d_out, d_in)
        theirs.bias.copy_(mine.b)

class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x
    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out * 2 * x
```

```text
== exercise 2a: registration ==
ModuleList MLP parameters: 67 (4*8 + 8 + 8*3 + 3 = 67)
plain-list MLP parameters: 0

== exercise 2b: matches nn.Sequential ==
outputs match; max |grad difference| over 4 parameters: < 1e-12

== exercise 2c: Square as an autograd.Function ==
gradcheck(Square): True
gradcheck(SquareWrong): False
```

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| `MLP` uses `nn.ModuleList` (or `nn.Sequential`); no ReLU after the last layer | 2 |
| Plain-list version shown to report 0 parameters | 2 |
| Weights copied with the transpose, under `no_grad()` (or `.data`/`copy_` with a reason) | 2 |
| Outputs and every gradient compared in float64, with a random output weighting or a real loss | 3 |
| `Square` passes `gradcheck` in float64 | 2 |
| The wrong backward is shown to fail | 1 |
| Type hints, shapes in docstrings, readable | 2 |

**Likely mistakes:**

- Comparing only outputs, not gradients; or only `.sum()` of the output, which hides some backward errors.
- Copying weights with plain assignment (`theirs.weight = mine.W.T`): it raises, because a non-leaf tensor cannot be
  assigned as a parameter. Or using `.data` assignment and sharing storage, so the "two" models are the same weights.
- Running `gradcheck` in float32 and concluding the correct `Square` is wrong.
- Calling `Square.forward(...)` directly instead of `Square.apply(...)`: no graph is recorded.

## Exercise 3 (think)

**Strong answer:** Three separate problems.

1. *No `torch.no_grad()`.* Every forward pass records a graph and keeps its activations until `loss` is freed. Wasted compute
   (recording) and memory, but the numbers are unchanged.
2. *`total += loss` instead of `loss.item()`.* `total` becomes a tensor whose graph links every batch's graph, so none of them
   is ever freed: memory grows with every batch and a large validation set runs out of memory (on a GPU this is the
   classic "OOM during validation"). Again the number is right, but it is a tensor, and logging it may also force a
   device sync per batch. Fix: `total += loss.item() * len(y)`.
3. *Training mode.* Dropout drops units at random and BatchNorm uses batch statistics and *updates its running averages
   with validation data*. This **changes the metric** (it is noisy and biased low for dropout) and, for BatchNorm, changes
   the model itself. Fix: `model.eval()` before and `model.train()` after.

Only the third changes the reported number; the first two waste resources (the second until it crashes). The fix for all
three is one reusable `evaluate()` function (C2.2) with `model.eval()`, `torch.no_grad()` and `.item()`.

**Weak answer:** "Add `torch.no_grad()` to make it faster." It finds one problem, misses the memory leak from accumulating
tensors (the one that crashes), and misses that training mode changes the metric and even the weights' running
statistics.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| `no_grad` problem: graph and activations kept; numbers unchanged | 2 |
| `loss` vs `loss.item()`: graphs chained, memory grows per batch | 2 |
| Training mode: dropout noise, BatchNorm statistics updated; the metric changes | 3 |
| Correctly separates "changes the metric" from "wastes resources" | 1 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: strides and views → A1.2 and this
lesson's worked example 1; `nn.Linear` gradients → C1.2; accumulation, `zero_grad` and `gradcheck` → C1.3; train and eval
mode → C2.2.
