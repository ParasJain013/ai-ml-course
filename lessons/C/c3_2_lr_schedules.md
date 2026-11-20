# C3.2 Learning-rate schedules: warmup, cosine decay, one-cycle, the LR range test

**Core** · Part C, week C3 (course week 15) · ~2 h · Lab:
[`labs/C/c3_2_lr_schedules.py`](../../labs/C/c3_2_lr_schedules.py)

## Why it matters

The learning rate is the single most important hyperparameter, and the best value is not constant: a run wants a
large rate in the middle to make progress, a small one at the end to settle, and often a small one at the very start
while the weights are still random. A **learning-rate schedule** encodes that as a function of the step number. Nearly
every modern training recipe (ResNets, BERT, GPT, LoRA fine-tunes) is "AdamW or SGD with warmup and a decay", and when
you reproduce one, a schedule stepped per epoch instead of per batch, or sized for the wrong number of steps, is a quiet
way to lose several points. The **LR range test** gives you a starting learning rate in one short run instead of a
day of grid search.

## Prerequisite check

- Can you say why gradient descent diverges when $\eta$ is too large and crawls when it is too small? If not, revisit
  [A4.4](../A/a4_4_gradient_descent.md).
- Can you write the momentum and Adam updates and say where $\eta$ enters? If not, revisit [C3.1](c3_1_optimizers.md).
- Can you say why a mini-batch gradient is a noisy estimate of the full gradient, and how the noise scales with the
  batch size? If not, revisit [C2.2](c2_2_dataset_dataloader_training_loop.md).
- Can you compute the variance of $aX + Y$ for independent $X$ and $Y$? If not, revisit
  [A5.1](../A/a5_1_random_variables_expectation.md).
- Can you say why a hyperparameter is chosen on the validation set? If not, revisit
  [B4.3](../B/b4_3_cross_validation_tuning.md).

## Intuition

**Why decay.** A mini-batch gradient is the true gradient plus noise (C2.2). Far from a minimum the true gradient
dominates and a large step makes fast progress. Near the minimum the true gradient is small and the noise is not, so
each step kicks the parameters in a random direction: with a constant learning rate they never settle, they bounce
around in a "noise ball" that grows with $\eta$ (its variance is proportional to $\eta$). C3.1's Adam rattling around the minimum of the quadratic was the
same thing without any noise: a step that does not shrink cannot land in a hole smaller than itself. Shrinking $\eta$ at the
end shrinks the ball.

**Why warm up.** At step 0 the weights are random, the gradients can be large and erratic, and Adam's estimate of each
gradient's scale is built from one or two samples. A large learning rate applied to that can push the network into a
bad region it never recovers from (or overflow in low precision). Starting small and ramping up over the first few
hundred or thousand steps costs little and avoids it. Warmup matters most for large batches, Adam, and transformers.

**The common shapes.**

- **Step decay:** constant, then divide by 10 at fixed epochs (the classic ResNet recipe).
- **Cosine decay:** a smooth half cosine from the peak to (nearly) zero over the whole run: no milestones to choose.
- **Warmup + cosine:** a linear ramp for the first few percent of steps, then cosine. The default for transformers.
- **One-cycle:** rise for the first ~30% of training to a high peak, then fall far below the start. The high middle acts as
  a regularizer and lets short runs converge fast.

**The LR range test.** Run training for one short pass while multiplying the learning rate by a constant factor every
batch, from far too small to far too large, and plot the loss against the learning rate on a log axis. At first nothing
happens (too small to move), then the loss falls, then it flattens, then it explodes. The useful range is where it
falls; the peak of a schedule goes towards the upper end of it.

> **Bridge:** a learning-rate schedule is a deployment rollout plan: canary at low traffic (warmup), full traffic once
> nothing breaks (peak), then a ramp-down. Like a Terraform plan, it is fixed before the run starts and depends on
> knowing the total length. **Where it breaks:** a rollout reacts to health checks; a fixed schedule does not look at
> the loss at all. Schedules that do react (`ReduceLROnPlateau`) exist, but they add a validation-set feedback loop whose
> own hyperparameters (patience, threshold) need tuning.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $t$ | step (batch) index, $t = 0, 1, \dots, T - 1$; the learning rate $\eta_t$ is used for the update after batch $t$ | int |
| $T$ | total number of steps in the run, $E \times$ batches per epoch (in this lesson; not sequence length) | int |
| $\eta_{\max}$, $\eta_{\min}$ | peak and final learning rates | scalars |
| $W$ | number of warmup steps | int |
| $\gamma$, $k$ | step decay's factor and interval (steps) | scalar, int |
| $h$ | curvature (second derivative) of a 1-D quadratic loss | scalar |
| $\xi_t$ | noise in step $t$'s gradient, mean 0, variance $\sigma^2$ | scalar |
| $V_t$ | variance of the parameter after step $t$ | scalar |

**Step decay:** $\eta_t = \eta_{\max}\,\gamma^{\lfloor t/k\rfloor}$.

**Cosine decay** over $T$ steps:

$$\eta_t = \eta_{\min} + \tfrac12(\eta_{\max} - \eta_{\min})\Big(1 + \cos\frac{\pi t}{T}\Big).$$

At $t = 0$ the cosine is 1 and $\eta = \eta_{\max}$; at $t = T/2$ it is 0 and $\eta$ is halfway; at $t = T$ it is $-1$ and $\eta = \eta_{\min}$. The curve is flat at both
ends: it stays near the peak for a while and spends a while near the bottom.

**Linear warmup + cosine:** for $t < W$, $\eta_t = \eta_{\max}(t + 1)/W$, so step 0 uses $\eta_{\max}/W$ and step $W - 1$ uses $\eta_{\max}$; from $t = W$ on, cosine
over the remaining $T - W$ steps with $t - W$ in place of $t$. (Some libraries start the ramp at exactly 0, which wastes step 0; the
difference is one step.)

**One-cycle** (PyTorch's `OneCycleLR` defaults): start at $\eta_{\max}/25$, rise along a half cosine to $\eta_{\max}$ at step $0.3T - 1$, then fall
along a half cosine to $\eta_{\max}/(25 \times 10^4)$ at step $T - 1$. "Along a half cosine from $a$ to $b$" means $b + \frac{a - b}{2}(1 + \cos\pi f)$ for the fraction $f$ of the
phase completed: $a$ at $f = 0$, $b$ at $f = 1$.

**Why a smaller learning rate settles lower: the noise ball.** Take a 1-D quadratic loss $\mathcal{L}(\theta) = \frac{h}{2}\theta^2$, minimum at 0, gradient $h\theta$.
Each step sees the gradient plus independent noise $\xi_t$ with mean 0 and variance $\sigma^2$:

$$\theta_{t+1} = \theta_t - \eta(h\theta_t + \xi_t) = (1 - \eta h)\,\theta_t - \eta\,\xi_t.$$

Take the variance of both sides. $\theta_t$ and $\xi_t$ are independent ($\theta_t$ was built from the noise of earlier steps only,
and step $t$'s noise is fresh), and $\operatorname{Var}[aX + bY] = a^2\operatorname{Var}[X] + b^2\operatorname{Var}[Y]$ for independent $X, Y$ (A5.1):

$$V_{t+1} = (1 - \eta h)^2\,V_t + \eta^2\sigma^2.$$

If $\lvert 1 - \eta h\rvert < 1$ (the stability condition of A4.4), $V_t$ settles where $V_{t+1} = V_t = V$:

Expand $(1 - \eta h)^2 = 1 - 2\eta h + \eta^2h^2$, so $1 - (1 - \eta h)^2 = 2\eta h - \eta^2h^2$:

$$V = (1 - \eta h)^2 V + \eta^2\sigma^2 \;\Rightarrow\; V\big(1 - (1 - \eta h)^2\big) = \eta^2\sigma^2 \;\Rightarrow\; V = \frac{\eta^2\sigma^2}{2\eta h - \eta^2h^2} = \frac{\eta\,\sigma^2}{h\,(2 - \eta h)}.$$

For small $\eta h$ this is about $\eta\sigma^2/(2h)$: **the variance of the parameter around the minimum is proportional to the learning
rate** (its standard deviation to $\sqrt{\eta}$). The mean goes to 0 ($\mathbb{E}[\theta_{t+1}] = (1 - \eta h)\,\mathbb{E}[\theta_t]$, the noise has mean 0), so $\mathbb{E}[\theta^2] = V$ and the
expected excess loss, $\mathbb{E}[\frac{h}{2}\theta^2] = \frac{h}{2}V \approx \eta\sigma^2/4$, is proportional to $\eta$ too. Halving $\eta$ halves it; no number of extra steps at a constant $\eta$
does. That is the whole case for decaying the learning rate at the end. (The same argument says a larger batch, which
divides $\sigma^2$ by the batch size, has the same effect as a smaller $\eta$, which is why batch size and learning rate are tuned
together.)

**The range test's sweep.** With $N$ steps from $\eta_{\text{lo}}$ to $\eta_{\text{hi}}$, step $i$ uses $\eta_i = \eta_{\text{lo}}\,r^{\,i}$ with $r = (\eta_{\text{hi}}/\eta_{\text{lo}})^{1/(N-1)}$, so that
$\eta_{N-1} = \eta_{\text{hi}}$. Taking logs, $\log\eta_i$ rises by the same amount every step: equal time per decade. With $10^{-5}$ to $10$ over 100 steps, $r = 10^{6/99} = 1.150$.
The raw per-batch losses are noisy, so the test plots an exponential moving average $a_i = \beta a_{i-1} + (1 - \beta)\ell_i$ with the bias correction
$a_i/(1 - \beta^{i+1})$, exactly Adam's first moment (C3.1).

## Worked example by hand

**Warmup + cosine:** $\eta_{\max} = 0.1$, $W = 2$, $T = 10$, $\eta_{\min} = 0$. The cosine part runs over $T - W = 8$ steps with $u = t - 2$.

| $t$ | phase | computation | $\eta_t$ |
|---|---|---|---|
| 0 | warmup | $0.1 \times 1/2$ | 0.050000 |
| 1 | warmup | $0.1 \times 2/2$ | 0.100000 |
| 2 | cosine, $u = 0$ | $0.05(1 + \cos 0) = 0.05 \times 2$ | 0.100000 |
| 3 | $u = 1$ | $0.05(1 + \cos\frac{\pi}{8}) = 0.05 \times 1.923880$ | 0.096194 |
| 4 | $u = 2$ | $0.05(1 + \cos\frac{\pi}{4}) = 0.05 \times 1.707107$ | 0.085355 |
| 5 | $u = 3$ | $0.05(1 + \cos\frac{3\pi}{8}) = 0.05 \times 1.382683$ | 0.069134 |
| 6 | $u = 4$ | $0.05(1 + \cos\frac{\pi}{2}) = 0.05 \times 1$ | 0.050000 |
| 7 | $u = 5$ | $0.05(1 - 0.382683)$ | 0.030866 |
| 8 | $u = 6$ | $0.05(1 - 0.707107)$ | 0.014645 |
| 9 | $u = 7$ | $0.05(1 - 0.923880)$ | 0.003806 |

The values after the midpoint mirror those before it ($\cos(\pi - x) = -\cos x$). The last step's rate is small but not 0: 0 would be
reached at $u = 8$, which is past the end of the run.

**Step decay:** $\eta = 0.1$, halved every 4 steps: $0.1$ for $t = 0$–3, $0.05$ for $t = 4$–7, $0.025$ from $t = 8$.

```text
== worked example: warmup + cosine by hand ==
t:         0        1        2        3        4        5        6        7        8        9
lr: 0.050000 0.100000 0.100000 0.096194 0.085355 0.069134 0.050000 0.030866 0.014645 0.003806
step decay (0.1, x0.5 every 4 steps): [0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.025, 0.025]
```

## Key plot

![Left: four schedules over 940 steps peaking at 0.1. Middle: in the LR range test the smoothed loss is flat until about 1e-2, falls to a minimum of 1.40 at a learning rate of 0.13, and explodes above 1. Right: at 3 times the pick (0.040), warmup plus cosine reaches the lowest validation loss, 0.464, while the constant learning rate ends at 0.534](img/c3_2_schedules_range_test.png)

Left: the shapes. Middle: the range test on the Fashion-MNIST MLP with SGD and momentum 0.9 finds the useful range,
about $10^{-2}$ to $0.5$. Right: at the cautious pick (0.013) the schedule makes little difference; at three times the pick, the
constant rate is noisy from epoch to epoch while warmup + cosine falls steadily and ends lowest.

## From scratch in NumPy

**The schedules are functions of the step.** Nothing else: no optimizer, no state. That makes them easy to test, plot
and reason about.

```python
def cosine(t, lr_max, total, lr_min=0.0):
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t / total))

def warmup_cosine(t, lr_max, warmup, total, lr_min=0.0):
    if t < warmup:
        return lr_max * (t + 1) / warmup
    return cosine(t - warmup, lr_max, total - warmup, lr_min)

def one_cycle(t, lr_max, total, pct_start=0.3, div=25.0, final_div=1e4):
    lr_start, lr_end = lr_max / div, lr_max / div / final_div
    peak = pct_start * total - 1                          # the step at which lr_max is reached
    def anneal(a, b, frac):                               # half cosine from a to b
        return b + (a - b) / 2 * (1 + math.cos(math.pi * frac))
    if t <= peak:
        return anneal(lr_start, lr_max, t / peak)
    return anneal(lr_max, lr_end, (t - peak) / (total - 1 - peak))
```

**Applying one** is a line in the training loop: before each update, write the rate into every parameter group. This is
all a PyTorch scheduler does.

```python
for group in opt.param_groups:
    group["lr"] = schedule(t)
```

**Checked against `torch.optim.lr_scheduler`** over 940 steps (10 epochs of 94 batches) with peak 0.1 and one epoch of
warmup. PyTorch builds warmup + cosine by chaining `LinearLR(start_factor=1/W, total_iters=W-1)` and `CosineAnnealingLR(T_max=T-W)` with
`SequentialLR(milestones=[W])`. `CosineAnnealingLR` computes each rate from the previous one (a recursive form), so it agrees
with the closed form only up to rounding, hence `rtol=1e-6`.

```text
== from scratch versus torch.optim.lr_scheduler ==
step decay       940 steps: first 0.100000  max 0.100000  last 1.00e-04; matches torch: OK
cosine           940 steps: first 0.100000  max 0.100000  last 2.79e-07; matches torch: OK
warmup + cosine  940 steps: first 0.001064  max 0.100000  last 3.45e-07; matches torch: OK
one-cycle        940 steps: first 0.004000  max 0.100000  last 4.00e-07; matches torch: OK
```

Check two numbers: warmup's first rate is $0.1/94 = 0.001064$; one-cycle starts at $0.1/25 = 0.004$ and ends at $0.004/10^4 = 4 \times 10^{-7}$.

**The LR range test.** A fresh model, SGD with momentum 0.9, the rate set by hand each batch, the smoothed loss recorded,
and an early stop once the loss passes four times its best (there is nothing to learn from the explosion):

```python
factor = (hi / lo) ** (1 / (steps - 1))
for i in range(steps):
    lr = lo * factor**i
    ...                                                   # one ordinary training step at lr
    avg = beta * avg + (1 - beta) * loss.item()
    smoothed = avg / (1 - beta ** (i + 1))                # bias-corrected moving average
    if smoothed > 4 * best:
        break
```

Two heuristics turn the curve into a number: the rate where the smoothed loss falls fastest (the steepest negative
slope against $\log\eta$), and one tenth of the rate at the minimum. Neither is exact; both point at the upper part of the
range where the loss falls.

```text
== data: Fashion-MNIST ==
train 6000, val 1000; 94 batches per epoch

== LR range test ==
swept 94 batches from 1e-05 to 4.33e+00 (stopped when the loss passed 4x its best)
  lr 1.00e-05  smoothed loss 2.3003
  lr 4.04e-05  smoothed loss 2.3041
  lr 1.63e-04  smoothed loss 2.3002
  lr 6.58e-04  smoothed loss 2.2894
  lr 2.66e-03  smoothed loss 2.2570
  lr 1.07e-02  smoothed loss 2.1374
  lr 4.33e-02  smoothed loss 1.7695
  lr 1.75e-01  smoothed loss 1.4136
  lr 7.05e-01  smoothed loss 1.5807
  lr 2.85e+00  smoothed loss 4.3956
lowest smoothed loss 1.3980 at lr 0.132; steepest fall at lr 0.057
pick: a tenth of the lr at the minimum = 0.013
```

The loss starts at 2.30 $= \ln 10$, the cross-entropy of a uniform guess over 10 classes (C1.4): below about $10^{-3}$ nothing
is learned in a few dozen steps. The run stopped at 4.33 after 94 batches.

## With PyTorch

**Constant versus warmup + cosine.** The same MLP, the same initial weights and batches, SGD with momentum 0.9 for 10
epochs (940 steps), at two peaks: the cautious pick 0.013, and three times that, 0.040 (close to the steepest-fall
point). Warmup is one epoch; the schedule is stepped every batch.

```text
== constant versus warmup + cosine ==
constant 0.013        final train loss 0.4050  val loss 0.5195  val acc 0.8140  best val loss 0.5060 (epoch 8)
warmup+cosine 0.013   final train loss 0.4181  val loss 0.5259  val acc 0.8150  best val loss 0.5259 (epoch 10)
constant 0.040        final train loss 0.3590  val loss 0.5342  val acc 0.8200  best val loss 0.5000 (epoch 6)
warmup+cosine 0.040   final train loss 0.3104  val loss 0.4636  val acc 0.8350  best val loss 0.4636 (epoch 10)
```

Read it in two halves. At 0.013 the schedule does not help: the rate was already small, so decaying it mostly slowed
learning down, and the warmup cost the first epoch (0.908 versus 0.775 validation loss after epoch 1; the lab prints
every epoch on `~` lines). At 0.040 the constant run trains faster but bounces: its best validation loss came at epoch 6
and it ended worse than it had been. With warmup + cosine the same peak gives the lowest final loss of the four, 0.464,
and the best epoch is the last one, which is what a good schedule should produce: the end of the run is the best
model, so you do not depend on catching a lucky epoch. The usual pattern is the one seen here: **a decaying schedule
lets you use a higher peak learning rate than a constant one tolerates.** One seed and 1,000 validation images are a
small experiment; the differences at 0.040 are large enough to trust, those at 0.013 are not.

**In PyTorch** you create the scheduler next to the optimizer and step it right after `optimizer.step()`:

```python
opt = torch.optim.SGD(model.parameters(), lr=0.04, momentum=0.9)
sched = lr_scheduler.SequentialLR(opt, [
    lr_scheduler.LinearLR(opt, start_factor=1 / W, total_iters=W - 1),
    lr_scheduler.CosineAnnealingLR(opt, T_max=T - W)], milestones=[W])
for X, y in loader:
    ...; loss.backward(); opt.step(); sched.step()    # every batch, after the optimizer
```

`LambdaLR(opt, lambda t: warmup_cosine(t, 1.0, W, T))` does the same from your own function (it multiplies the optimizer's
`lr` by the returned factor), and is how most libraries implement warmup schedules. The scheduler has a `state_dict()`; it
belongs in the checkpoint (C2.3), or a resumed run restarts its warmup.

## In practice

- **When to use it:**
  - *Warmup + cosine* (warmup 1–5% of the steps) with AdamW: transformers, fine-tuning, most new work (F1.4, J1.3).
  - *Step decay or cosine* with SGD + momentum: CNNs on images (D1.3).
  - *One-cycle*: short runs where you want the best result in a fixed small budget.
  - *Range test*: once per new model, optimizer or batch size, before any longer run.
- **Failure modes:**
  - *Stepping per epoch a schedule sized in steps* (or the reverse). With `T_max` in steps but `sched.step()` once per epoch, the
    rate barely moves; the reverse finishes the cosine in the first epoch and trains the rest at $\eta_{\min}$. Notice it by
    logging `opt.param_groups[0]["lr"]` every step and plotting it once.
  - *Changing the run length without changing $T$.* Training longer than $T$ steps with `CosineAnnealingLR` continues the
    cosine *upwards* (it is periodic); with a function like the lab's, the rate rises again past $T$ too. Size the schedule
    from the real number of steps.
  - *Calling `sched.step()` before `opt.step()`.* PyTorch warns; the first rate of the schedule is skipped.
  - *No warmup with a large batch or with Adam on a transformer.* Loss spikes or `nan` in the first few hundred steps.
  - *Picking the range test's minimum as the learning rate.* At the minimum the loss is about to explode; use a value
    below it (the steepest fall, or a tenth of the minimum, then a short check).
  - *Resuming without the scheduler's state*: the warmup reruns from step 0 with trained weights.
- **Defaults that work:** warmup + cosine with $W \approx 2\%$ of $T$ and $\eta_{\min} = 0$ or $\eta_{\max}/10$; a range test of about 100 batches from $10^{-7}$
  to $10$ (stop at a 4× loss rise); when you multiply the batch size by $k$ with SGD, try multiplying $\eta$ by $k$ and lengthen
  the warmup (Goyal et al., 2017's "linear scaling rule"; it fails at very large batches). PyTorch: `OneCycleLR` defaults
  `pct_start=0.3`, `div_factor=25`, `final_div_factor=1e4`, and it also cycles momentum unless `cycle_momentum=False`; `LinearLR`
  needs `start_factor > 0` (VERIFY (as of 2026-11), torch 2.14.1).

## Exercises

Save your work to `my-work/C/c3_2_lr_schedules.md` (or `.py`) and ask for a review.

1. **By hand:** (a) One-cycle with $\eta_{\max} = 0.01$, $T = 100$ and the default `pct_start`, `div_factor` and `final_div_factor`: the starting rate, the
   step at which the peak is reached, the final rate, and the rate at $t = 64$. (b) The noise ball: for $h = 2$ and $\sigma^2 = 1$, compute the
   stationary variance $V$ and the expected excess loss $\frac{h}{2}V$ for $\eta = 0.1$ and for $\eta = 0.01$. By what factor does dividing the learning rate
   by 10 reduce the excess loss? What is the largest $\eta$ for which $V$ is finite? (c) A range test sweeps from $10^{-6}$ to $1$ in 100
   steps. Compute the factor $r$, the rate at step 50, and the first step whose rate is at least $10^{-2}$.
2. **Code:** Write a `WarmupCosine` class that subclasses `torch.optim.lr_scheduler.LRScheduler` (override `get_lr()`), matches your
   `warmup_cosine` function for every step, and round-trips through `state_dict()`. Prove the round trip: run 300 steps, save the
   optimizer and scheduler state dicts, build fresh objects, load them, run to $T = 940$, and assert the learning rates equal an
   uninterrupted run's. Then run the LR range test with `torch.optim.AdamW` instead of SGD and report its suggested range;
   train the lab's MLP with AdamW and warmup + cosine at a peak of your choice from that range with warmup lengths of 0, 47
   and 282 steps, and report the final validation loss of each.
3. **Think:** Your team moves a training job from 4 GPUs (total batch 256) to 32 GPUs (total batch 2,048) to finish faster,
   keeping the same learning rate, number of epochs and cosine schedule. Validation accuracy drops by 3 points. Explain
   the likely causes in terms of this lesson (steps per epoch, noise, the schedule's length), what you would change, how
   you would choose the new learning rate and warmup, and what you would watch in the first few hundred steps.

## Takeaways

1. A schedule is a pure function of the step number; applying it is writing `lr` into the optimizer's parameter groups
   before each update. Step it per batch, sized in steps.
2. With noisy gradients the parameters settle in a region whose variance is proportional to $\eta$ ($V \approx \eta\sigma^2/2h$): decaying $\eta$ at
   the end is what lets training settle lower.
3. Warmup ramps the rate up over the first few percent of steps, protecting random weights and Adam's young statistics
   from large early steps. Warmup + cosine is the default for transformers.
4. The LR range test sweeps $\eta$ exponentially over about 100 batches; use the region where the smoothed loss falls fastest,
   below the minimum, never the minimum itself.
5. A decaying schedule tolerates a higher peak than a constant rate and makes the final epoch the best one; the scheduler's
   `state_dict()` belongs in every checkpoint.

**What builds on this:** [C3.5](c3_5_regularization.md) (schedules and early stopping together);
[C4.3](c4_3_debugging_training.md) (loss curves that diagnose a wrong learning rate); [D1.3](../D/d1_3_lenet_to_resnet.md) (step
decay and cosine for CNNs); [F1.4](../F/f1_4_small_gpt.md) (warmup + cosine with AdamW for a small GPT);
[J1.3](../J/j1_3_lora_qlora.md) (schedules for LoRA fine-tuning).

**References:** L. N. Smith, "Cyclical Learning Rates for Training Neural Networks", WACV 2017, arXiv:1506.01186 (the LR range
test; VERIFY link: https://arxiv.org/abs/1506.01186). L. N. Smith, N. Topin, "Super-Convergence: Very Fast Training of
Neural Networks Using Large Learning Rates", 2017, arXiv:1708.07120 (one-cycle; VERIFY link). I. Loshchilov, F. Hutter,
"SGDR: Stochastic Gradient Descent with Warm Restarts", ICLR 2017, arXiv:1608.03983 (cosine decay; VERIFY link). P. Goyal et
al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", 2017, arXiv:1706.02677 (warmup and the linear scaling
rule; VERIFY link). PyTorch documentation, "How to adjust learning rate" in `torch.optim` (VERIFY link:
https://pytorch.org/docs/stable/optim.html).
