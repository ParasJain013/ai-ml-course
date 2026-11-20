# Answer key: C3.2 Learning-rate schedules: warmup, cosine decay, one-cycle, the LR range test

Lesson: [`lessons/C/c3_2_lr_schedules.md`](../../../lessons/C/c3_2_lr_schedules.md)

## Exercise 1 (by hand)

**Solution (a).** Defaults: `pct_start = 0.3`, `div_factor = 25`, `final_div_factor = 1e4`.

- Starting rate: $0.01/25 = 4 \times 10^{-4}$.
- Peak at step $0.3 \times 100 - 1 = 29$ (steps are counted from 0, so this is the 30th step).
- Final rate (step 99): $4 \times 10^{-4}/10^4 = 4 \times 10^{-8}$.
- $t = 64$ is in the decay phase, which runs from step 29 to step 99 (70 steps). The fraction done is $f = (64 - 29)/70 = 0.5$, and
  $\cos(\pi \times 0.5) = 0$, so the rate is $b + \frac{a - b}{2}(1 + 0) = \frac{a + b}{2} = (0.01 + 4 \times 10^{-8})/2 \approx 0.005$: halfway between peak and end.

**(b)** $V = \eta\sigma^2/\big(h(2 - \eta h)\big)$, excess loss $\frac{h}{2}V$.

- $\eta = 0.1$: $V = 0.1/(2 \times 1.8) = 0.027778$; excess loss $= 1 \times 0.027778 = 0.027778$.
- $\eta = 0.01$: $V = 0.01/(2 \times 1.98) = 0.0025253$; excess loss $0.0025253$.
- Ratio $0.027778/0.0025253 = 11.0$: dividing $\eta$ by 10 divides the excess loss by a little more than 10 (the $2 - \eta h$ factor). For small
  $\eta h$ the excess loss is proportional to $\eta$.
- $V$ is finite only if $\lvert 1 - \eta h\rvert < 1$, i.e. $0 < \eta < 2/h = 1$. At $\eta = 1$ the denominator $2 - \eta h$ is 0.

**(c)** $r = (1/10^{-6})^{1/99} = 10^{6/99} = 1.14976$. Step 50: $\eta = 10^{-6} \times 10^{300/99} = 10^{-6 + 3.0303} = 10^{-2.9697} = 1.07 \times 10^{-3}$. The rate reaches $10^{-2}$
when $6i/99 \ge 4$, i.e. $i \ge 66$: step 66 has exactly $10^{-6 + 396/99} = 10^{-2}$.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Start $4 \times 10^{-4}$, peak at step 29, end $4 \times 10^{-8}$ | 2 |
| (a) Rate at $t = 64$ is about 0.005, with the phase fraction 0.5 | 1 |
| (b) Both variances and excess losses correct | 2 |
| (b) Ratio about 11 (≈ 10), and the stability limit $\eta < 1$ | 2 |
| (c) $r$, step-50 rate, step 66 | 3 |

**Likely mistakes:**

- In (a), putting the peak at step 30 (forgetting the $-1$, or counting from 1), or computing the decay fraction over 100
  steps instead of the 70 of the decay phase.
- In (b), using $\operatorname{Var}[a\xi] = a\operatorname{Var}[\xi]$ instead of $a^2\operatorname{Var}[\xi]$ when deriving or reusing the formula: the result is no longer
  proportional to $\eta$.
- In (c), using $1/N$ instead of $1/(N - 1)$ in the exponent, so the last step stops short of $\eta_{\text{hi}}$.

## Exercise 2 (code)

**Solution:** [`c3_2_lr_schedules_ex2.py`](c3_2_lr_schedules_ex2.py). The scheduler class:

```python
class WarmupCosine(lr_scheduler.LRScheduler):
    def __init__(self, optimizer, warmup, total, lr_min=0.0, last_epoch=-1):
        if warmup < 1 or warmup >= total:
            raise ValueError(...)
        self.warmup, self.total, self.lr_min = warmup, total, lr_min
        super().__init__(optimizer, last_epoch)           # calls step() once: last_epoch = 0

    def get_lr(self):
        return [warmup_cosine(self.last_epoch, base, self.warmup, self.total, self.lr_min)
                for base in self.base_lrs]
```

Attributes must be set *before* `super().__init__`, which calls `get_lr()` immediately. `LRScheduler.state_dict()` saves every
attribute except the optimizer, so `warmup`, `total` and the step counter come back on `load_state_dict()`.

```text
== scheduler class and state_dict round trip ==
WarmupCosine equals warmup_cosine() for all 940 steps: OK
stop at 300, save, rebuild, load, continue: all 940 rates identical to the straight run: OK
scheduler state_dict keys: ['_get_lr_called_within_step', '_is_initial', '_last_lr', '_step_count', 'base_lrs', 'last_epoch', 'lr_min', 'total', 'warmup']

== data ==
train 6000, val 1000

== LR range test with AdamW ==
swept 88 batches; minimum 1.1985 at lr 5.34e-02; steepest fall at lr 1.87e-03
suggested range: about 6e-04 to 2e-02 (SGD's was about 1e-2 to 0.5)
chosen peak: 2e-03

== AdamW + warmup + cosine, three warmup lengths ==
warmup   0 steps: mean loss over the first 20 steps 1.3340, max 2.3003;  final val loss 0.4630
warmup  47 steps: mean loss over the first 20 steps 1.9765, max 2.3003;  final val loss 0.4608
warmup 282 steps: mean loss over the first 20 steps 2.2342, max 2.3087;  final val loss 0.4613
```

What to conclude: AdamW's useful range sits about an order of magnitude below SGD-with-momentum's (momentum multiplies
SGD's effective step by up to $1/(1 - \mu) = 10$; Adam's step is about $\eta$ itself). On this small, shallow MLP warmup makes **no
difference** to the final loss (0.4630, 0.4608, 0.4613 are within noise); it only slows the first steps. That is a correct
and useful result: warmup is insurance against early instability, and a two-layer MLP at a moderate rate is not
unstable. An answer that claims warmup clearly helped here is reading noise.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| `LRScheduler` subclass matching the function at every step | 3 |
| Round trip through `state_dict()` proven with an assert against an uninterrupted run (optimizer state saved too) | 3 |
| AdamW range test run, range reported, compared with SGD's | 3 |
| Three warmup lengths trained from the same initial weights and batches | 2 |
| Honest conclusion (no significant difference here, with the reason) | 2 |
| Readable, typed | 1 |

**Likely mistakes:**

- Setting `self.warmup` after `super().__init__()`: an `AttributeError` from the first `get_lr()` call.
- Comparing only the last learning rate after the resume instead of every step.
- Saving the scheduler but not the optimizer: the scheduler restores its step, but momentum or Adam's moments restart.
- Using `get_last_lr()` before any `step()` in older code paths, or calling `sched.step()` before `opt.step()`.
- Treating a 0.002 difference in validation loss from one seed as a real effect.

## Exercise 3 (think)

**Strong answer:** With the same epochs and 8 times the batch, the run makes 8 times fewer optimizer steps. At the same
learning rate each step is about as large as before, so the model has travelled much less far: it is under-trained. The
cosine schedule is also sized in steps, so it decays over a run 8 times shorter. The larger batch divides the gradient
noise variance by 8 (C2.2), which by the noise-ball argument acts like a smaller learning rate; the "implicit
regularization" of noisy small-batch training is reduced too.

What to change: scale the learning rate up with the batch, starting from the linear scaling rule (multiply by 8 for SGD;
for Adam a square-root rule, ×2.8, is a common starting point), lengthen the warmup (large batches with large rates are
unstable early; Goyal et al. used 5 epochs), and re-size the schedule from the new total number of steps. Then confirm
with a quick LR range test at the new batch size rather than trusting a rule: rules break down at very large batches.
Compare runs on equal footing: plot validation loss against epochs (data seen) and against steps.

Watch in the first few hundred steps: the loss (spikes or `nan` mean the warmup is too short or the rate too high), the
gradient norm (spikes before divergence), and the logged learning rate (to check the schedule really is per step and
sized correctly).

**Weak answer:** "Large batches generalize worse, so use the smaller batch." It names one possible effect without
checking the simpler one (8 times fewer steps at the same rate), does not adjust the learning rate or the schedule,
and gives up the speed-up the team wanted.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| 8 times fewer steps at the same rate; schedule sized in steps | 2 |
| Less gradient noise (noise ball / implicit regularization) | 1 |
| Scale the learning rate with the batch, lengthen warmup, verified with a range test | 3 |
| What to monitor early (loss, gradient norm, logged rate) | 2 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: schedule formulas → this lesson's math;
variance algebra → A5.1; stability limit → A4.4; batches and noise → C2.2; optimizer state in checkpoints → C2.3, C3.1.
