# Answer key: C2.3 Saving, loading, reproducibility and device handling

Lesson: [`lessons/C/c2_3_saving_reproducibility_devices.md`](../../../lessons/C/c2_3_saving_reproducibility_devices.md)

## Exercise 1 (by hand)

**Solution (a).** $\eta = 0.5$, $\mu = 0.5$, $\theta_0 = 0$; $v_1 = g_1$, then $v_t = \mu v_{t-1} + g_t$ and $\theta_t = \theta_{t-1} - \eta v_t$.

| Step | $g_t$ | $v_t$ | $\theta_t$ |
|---|---|---|---|
| 1 | 1 | $1$ | $0 - 0.5 \times 1 = -0.5$ |
| 2 | 1 | $0.5 \times 1 + 1 = 1.5$ | $-0.5 - 0.5 \times 1.5 = -1.25$ |
| 3 | −1 | $0.5 \times 1.5 - 1 = -0.25$ | $-1.25 - 0.5 \times (-0.25) = -1.125$ |

Resumed after step 2 without optimizer state: the fresh optimizer has no buffer, so $v_3 = g_3 = -1$ and
$\theta_3 = -1.25 - 0.5 \times (-1) = -0.75$. The kept momentum (still pointing the old way, $0.75$) would have mostly cancelled the reversed
gradient; without it, the step is four times larger.

**(b)** $\lceil 50000/128\rceil = \lceil 390.625\rceil = 391$ steps per epoch (the last batch has $50000 - 390 \times 128 = 80$ images). Epochs 1–3 use steps 1 to
$3 \times 391 = 1173$, so epoch 4 starts at step **1174**.

**(c)** $2^{24} = 16{,}777{,}216$. With 24 significant bits, float32 can represent every integer up to $2^{24}$, but above it only even
integers. $2^{24} + 1$ lies exactly halfway between $2^{24}$ and $2^{24} + 2$ and rounds to the even neighbour, $2^{24}$; subtracting $2^{24}$ gives
**0**. The other order computes $2^{24} - 2^{24} = 0$ exactly, then $0 + 1 = $ **1**. Floating-point addition is not associative, so summing the same numbers
in a different order (other threads, another GPU) changes the result.

```text
== exercise 1 check ==
(a) theta_1..3 = [-0.5, -1.25, -1.125]   theta_3 after resume without optimizer state = -0.75
(b) steps per epoch 391; epoch 4 starts at global step 1174
(c) float32: (2^24 + 1) - 2^24 = 0.0   (2^24 - 2^24) + 1 = 1.0
```

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) $\theta_1, \theta_2, \theta_3$ correct, with $v_t$ shown | 3 |
| (a) $-0.75$ for the stateless resume, with the reason (buffer restarts at $g_3$) | 2 |
| (b) 391 steps and step 1174 | 2 |
| (c) 0 and 1 | 1 |
| (c) Explanation by rounding at $2^{24}$ (only even integers representable) | 2 |

**Likely mistakes:**

- Starting the buffer at 0 and computing $v_1 = \mu \cdot 0 + g_1$: the same number here, but a learner who writes $v_1 = (1 - \mu)g_1$ (the
  "exponential moving average" form some texts use) gets different values. Follow PyTorch's form from the lesson.
- Sign errors with $g_3 = -1$.
- (b) Using $\lfloor\cdot\rfloor$ (390 steps) although `drop_last=False`, or off by one in the start step (1173).
- (c) "They are the same because addition is commutative": commutativity holds in floating point, associativity does not.

## Exercise 2 (code)

**Solution:** [`c2_3_saving_reproducibility_devices_ex2.py`](c2_3_saving_reproducibility_devices_ex2.py). The idea: the loader
draws an epoch's whole order from its generator when the epoch's iteration starts. So save the generator state *from the
start of the current epoch*, plus how many batches of it were already used. On resume, rewind the generator, start the
epoch's iteration (which reproduces the same order) and skip that many batches without training on them. Skipping only
fetches data, so the global torch RNG (dropout) is not touched. Saving the generator's *current* state instead would give
the next epoch's order.

```python
for epoch in range(start_epoch, EPOCHS):
    epoch_start_gen = gen.get_state()                    # where this epoch's shuffle comes from
    for i, (Xb, yb) in enumerate(loader):
        if epoch == start_epoch and i < skip:
            continue                                     # already trained on before the stop
        ...                                              # train step
        if step == stop_at:
            save(path, model, opt, epoch, i + 1, epoch_start_gen, best_acc)

# on resume
gen.set_state(st["rng"]["loader_epoch_start"])
start_epoch, skip = st["epoch"], st["step_in_epoch"]
```

```text
== exercise 2: resume mid-epoch ==
straight run:
  epoch 1: val accuracy 0.7427 (new best, saved best.pt)
  epoch 2: val accuracy 0.8373 (new best, saved best.pt)
  epoch 3: val accuracy 0.9110 (new best, saved best.pt)
  epoch 4: val accuracy 0.9235 (new best, saved best.pt)
first part (stops after global step 40):
  epoch 1: val accuracy 0.7427 (new best, saved best.pt)
  epoch 2: val accuracy 0.8373 (new best, saved best.pt)
resumed run:
  epoch 3: val accuracy 0.9110 (new best, saved best.pt)
  epoch 4: val accuracy 0.9235 (new best, saved best.pt)
steps: straight 68, resumed 40 + 28
step losses identical: True   final weights identical: True
```

Step 40 falls in epoch 3 (17 steps per epoch: 34 steps in epochs 1–2, then 6 more), so the resume skips 6 batches. The
best-checkpoint logic must also survive a resume: `best_acc` is part of the checkpoint, or the first epoch after resuming
would always count as "new best" and overwrite a better file. (Here accuracy rises every epoch, so every epoch is a new best.)

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Saves the generator state from the start of the epoch (or an equivalent, e.g. the epoch's index order) plus the step within the epoch | 4 |
| Skips used batches without consuming the global RNG (no forward pass on them) | 2 |
| Rebuilds everything from a different seed before loading, so the match cannot be accidental | 2 |
| Step losses and final weights compared bitwise (`==`, `torch.equal`), both identical | 3 |
| Best checkpoint written only on improvement, `best_acc` saved and restored | 2 |
| Atomic write, `weights_only=True`, checkpoints in a gitignored folder | 1 |

**Likely mistakes:**

- Saving `gen.get_state()` at the moment of the stop: the resumed epoch then gets a new order, and the losses diverge at
  step 41.
- Running a forward pass on the skipped batches (in train mode) to "fast-forward": dropout draws from the global RNG and
  the state no longer matches.
- Comparing with a tolerance (`allclose`) instead of exact equality. On the same CPU the match should be exact; needing a
  tolerance means some state is missing.
- Resuming with the same seed as the original run, so a missing piece of state is masked by reseeding.

## Exercise 3 (think)

**Strong answer:**

- *(i) Resume on Colab.* Save a full training checkpoint each epoch: model and optimizer `state_dict`s, scheduler state, epoch,
  RNG states (CPU and `torch.cuda.get_rng_state_all()`), the loader generator's state, and the config needed to rebuild the
  model (sizes, hyperparameters, data split seed, library versions). Download it before the Kaggle session ends (or save
  a notebook version), since `/kaggle/working` is not permanent. Load with `torch.load(path, map_location=device,
  weights_only=True)` *after* moving the model to the device, then create the optimizer and load its state. Can go wrong:
  a different GPU model or PyTorch/CUDA version means the continued run is not bitwise identical (acceptable; record it);
  missing optimizer or RNG state gives a different run; Colab's own disk is wiped on disconnect, so save to Drive.
- *(ii) Serve on CPU.* Save only the weights (`model.state_dict()`, ideally from the best checkpoint) and the model config;
  load with `map_location="cpu"`, `weights_only=True`, call `model.eval()` and run under `torch.inference_mode()`. Can go wrong:
  missing `map_location` (a CUDA error on a machine without a GPU), forgetting `eval()` (dropout at serving time), a model
  class that changed since training (key mismatches), a different PyTorch version (pin it and record it, J1.2). Optimizer state is dead
  weight here: it would triple the file with Adam.
- *(iii) Publish.* Weights only, in `safetensors` (cannot execute code), plus the config, the exact library versions, a
  model card (B4.6) and the licence of the data. Can go wrong: publishing a pickle (`.pt` with `weights_only=False` loading
  required) exposes users to code execution; leaking training data or secrets kept in the checkpoint dict; no config, so
  nobody can rebuild the architecture.

**Weak answer:** "Save the model with `torch.save(model, 'model.pt')` and load it everywhere with `torch.load`." It pickles
classes (breaks when code moves), cannot be loaded with `weights_only=True`, has no optimizer or RNG state for resuming, no
`map_location` for the CPU server, and publishing a pickle is a security risk for everyone who downloads it.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| (i) Full state listed, saved somewhere persistent, loaded with `map_location`; cross-hardware non-identity noted | 3 |
| (ii) Weights + config, `map_location="cpu"`, `eval()`, inference mode | 2 |
| (iii) `safetensors`, config, versions, model card; pickle risk named | 2 |
| Distinguishes training checkpoints from inference/published weights | 1 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: optimizer state → C3.1 and this lesson's
worked example 1; data order and generators → C2.2; floating-point order → C1.3 and this lesson's math section; model cards
and publishing → B4.6, J1.2.
