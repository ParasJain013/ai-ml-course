# Part C cheat sheet: Deep learning

Two pages for the whole of Part C. Details, more code and more pitfalls are in the weekly sheets:
[C1 Neural networks from scratch](w13_c1.md) · [C2 PyTorch](w14_c2.md) · [C3 Making training work](w15_c3.md) ·
[C4 GPU training & debugging](w16_c4.md).

## Formulas
| Name | Formula | Shapes |
|---|---|---|
| Dense layer | $\mathbf{H} = f(\mathbf{X}\mathbf{W} + \mathbf{b})$; PyTorch stores `weight` as $\mathbf{W}^\top$ `(d_out, d_in)` | `(n, d_in) -> (n, d_out)` |
| Dense backward | $\mathbf{G}_{\mathbf{W}} = \mathbf{X}^\top\boldsymbol{\Delta}$, $\mathbf{G}_{\mathbf{b}} = \sum_i\boldsymbol{\delta}_i$, $\mathbf{G}_{\mathbf{X}} = \boldsymbol{\Delta}\mathbf{W}^\top$; activation: $\mathbf{G}_{\mathbf{Z}} = \mathbf{G}_{\mathbf{H}}\odot f'(\mathbf{Z})$ | grad shape = param shape |
| Autograd | record the graph forward; local rules in reverse topological order; `grad +=`; unbroadcast | |
| Softmax + CE | $\ell = \operatorname{LSE}(\mathbf{z}) - z_y$, $\operatorname{LSE} = m + \log\sum e^{z_k - m}$; gradient $(\mathbf{P} - \mathbf{Y})/n$ | `(n, K)` |
| Momentum | $\mathbf{v}_t = \mu\mathbf{v}_{t-1} + \mathbf{g}_t$, $\boldsymbol\theta \mathrel{-}= \eta\mathbf{v}_t$; constant $g$: ×$\frac{1}{1-\mu}$ | shape of $\boldsymbol\theta$ |
| Adam / AdamW | $\hat{\mathbf{m}} = \mathbf{m}/(1-\beta_1^t)$, $\hat{\mathbf{s}} = \mathbf{s}/(1-\beta_2^t)$, step $\eta\hat{\mathbf{m}}/(\sqrt{\hat{\mathbf{s}}} + \epsilon)$; AdamW: $\boldsymbol\theta \leftarrow (1 - \eta\lambda)\boldsymbol\theta$ first | elementwise |
| Warmup + cosine | $\eta_{\max}(t+1)/W$ for $t < W$; then $\eta_{\min} + \frac12(\eta_{\max} - \eta_{\min})(1 + \cos\pi u/U)$ | $t$ in steps |
| Init | He $\operatorname{Var} = 2/d_{\text{in}}$ (ReLU); Xavier $2/(d_{\text{in}} + d_{\text{out}})$; LeCun $1/d_{\text{in}}$ | |
| BatchNorm / LayerNorm | $\hat{x} = (x - \mu)/\sqrt{\sigma^2 + \epsilon}$, $y = \gamma\hat{x} + \beta$; BN: per feature over the batch (running stats in eval); LN: per example | `(B, d)` |
| Dropout | $r\,a/(1-p)$, $r \sim \text{Bern}(1-p)$ in train; identity in eval | |
| Clipping | $\mathbf{g} \cdot \min(1, c/\lVert\mathbf{g}\rVert_2)$, global norm | |
| Starting loss | $\ln K$; update ratio $\lVert\Delta\mathbf{W}\rVert/\lVert\mathbf{W}\rVert \approx 10^{-3}$ (heuristic) | |
| Compute | matmul $2nkm$ FLOP; training $\approx 6P$ per example; roofline $\min(\Pi, \beta I)$ | |
| Memory | Adam: $16P + Ba$ bytes; checkpointing: $(k + L/k)$ activations | |
| fp16 / bf16 | 10 / 7 significand bits; fp16 range $6 \times 10^{-8}$–65,504 (needs loss scaling), bf16 = fp32's range | |
| Accumulation / data parallel | $\frac1k\sum_j\mathcal{L}_j = \mathcal{L}$; $\frac1K\sum_k\mathbf{g}_k = \mathbf{g}$ (equal sizes; BatchNorm breaks both) | |
| Ring / ZeRO | sent per worker $2N(1 - 1/K)$; per-GPU state DDP $16P$, Z1 $4P + 12P/K$, Z2 $2P + 14P/K$, Z3 $16P/K$ | |

## Code
```python
class MLP(nn.Module):
    def __init__(self, d, h, k):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, k))
    def forward(self, x): return self.net(x)                          # logits; F.cross_entropy applies log_softmax
model = MLP(d, h, k).to(DEVICE)                                        # move, then build the optimizer
decay = [p for p in model.parameters() if p.ndim >= 2]; no_decay = [p for p in model.parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], lr=3e-4)
for X, y in loader:                                                    # model.train() at the start of every epoch
    X, y = X.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
    with torch.autocast(DEVICE, dtype=torch.bfloat16): loss = F.cross_entropy(model(X), y)
    opt.zero_grad(set_to_none=True); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()   # schedule per batch
@torch.no_grad()                                                       # evaluate: + model.eval(), weighted mean loss
torch.save({"model": ..., "optimizer": ..., "scheduler": ..., "epoch": e, "rng": ...}, tmp); os.replace(tmp, path)
torch.autograd.gradcheck(fn, (x.double().requires_grad_(),))           # every hand-written backward
```

## Defaults and rules of thumb
- ReLU hidden layers, logits out; He init; LayerNorm for transformers or small batches, BatchNorm for CNNs.
- AdamW 3e-4 (1e-5–1e-4 fine-tuning), weight decay 0.01–0.1 on matrices only; warmup ~2% + cosine; LR range test.
- Batch 64–256 on the CPU; multiples of 8 on a GPU; new batch size → re-tune the learning rate.
- Before a long run: data + labels, starting loss $\ln K$, overfit one batch, eval twice, short fully logged run.
- Checkpoint every epoch (model, optimizer, scheduler, RNG); test resume once. `weights_only=True` on load.
- GPU: time with `synchronize()`; `pin_memory`, `non_blocking`, workers under `__main__`; bf16 autocast, or fp16 + `GradScaler`.
- Out of memory: micro-batch + accumulation → mixed precision → checkpointing; ZeRO/FSDP across GPUs.
- Gradient-check new ops in float64 ($h = 10^{-6}$, relative error $< 10^{-6}$).

## Pitfalls
- Softmax before `CrossEntropyLoss`; `(n, 1)` against `(n,)` targets broadcasting into an `(n, n)` loss.
- Missing `zero_grad()`; `=` instead of `+=` in a hand-written backward; `total += loss` keeping graphs alive.
- `eval()`/`train()` not switched; evaluating without `no_grad()`; BatchNorm served in train mode.
- Layers in a plain list, or parameters left out of the optimizer; optimizer built before `.to(device)`.
- `Adam(weight_decay=)` with an AdamW recipe; schedules sized in steps but stepped per epoch.
- `std = 2 / fan_in` (a variance used as a std); `model.apply(init)` after loading weights.
- Validation leak or shuffled labels: invisible to the overfit test. Assert split disjointness.
- Timing without sync; clipping before `scaler.unscale_`; unequal micro-batches or shards averaged equally.

## Interview one-liners
- **Backpropagation:** the chain rule run backwards, reusing cached activations; all gradients for ~2 forward passes.
- **Autograd:** a recorded graph plus local backward rules, accumulated with `+=`.
- **Log-sum-exp trick:** subtract the max; exact because softmax is shift-invariant.
- **Adam:** per-parameter steps ≈ η in the consistent gradient direction; bias correction fixes the zero start.
- **AdamW:** weight decay applied to the weights, outside Adam's normalization.
- **Warmup:** small steps while weights and moment estimates are unreliable; cosine decay to settle at the end.
- **He init:** Var 2/d_in keeps ReLU activations at a constant scale through depth.
- **BatchNorm vs LayerNorm:** over the batch per feature (train ≠ eval) vs over features per example.
- **Overfit one batch:** the unit test of a training pipeline.
- **Mixed precision:** 16-bit matmuls with float32 master weights; fp16 needs loss scaling, bf16 does not.
- **Memory of training:** 16 bytes per parameter with Adam, plus activations that grow with the batch.
- **DDP vs FSDP:** replicate and all-reduce gradients, or shard weights, gradients and optimizer state.
