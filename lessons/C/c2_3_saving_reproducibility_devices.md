# C2.3 Saving, loading, reproducibility and device handling

**Core** · Part C, week C2 (course week 14) · ~1.5 h · Lab:
[`labs/C/c2_3_saving_reproducibility_devices.py`](../../labs/C/c2_3_saving_reproducibility_devices.py)

## Why it matters

Free Colab and Kaggle sessions disconnect, laptops sleep, and long runs crash at hour five. A **checkpoint** that holds
everything the next step depends on lets you resume as if nothing happened; one that holds only the weights resumes a
*different* run, and you will not notice. Reproducibility is the same discipline seen from the other side: if two runs
with the same settings give different numbers, you cannot tell whether a change helped or you got a luckier seed.
Finally, code that hard-codes `"cuda"` crashes on your laptop, and code that loads a downloaded checkpoint with
`weights_only=False` will run whatever code the file contains. This lesson fixes all four, with tests that prove it.

## Prerequisite check

- Can you say what `state_dict()` contains and why a plain tensor attribute is missing from it? If not, revisit
  [C2.1](c2_1_tensors_autograd_modules.md).
- Can you write `train_one_epoch()` and `evaluate()` and say why the training `DataLoader` gets its own seeded `generator`? If
  not, revisit [C2.2](c2_2_dataset_dataloader_training_loop.md).
- Can you explain why a pseudo-random generator seeded the same way produces the same numbers? If not, revisit
  [A1.2](../A/a1_2_numpy_arrays.md) (`default_rng`).
- Can you say why the same float numbers added in a different order can give a slightly different sum? If not, revisit
  [C1.3](c1_3_autograd_engine.md) (the engines agreed to $10^{-10}$, not exactly).

## Intuition

**A training run is a deterministic program fed by random generators.** Given the same starting weights, the same batch
order, the same dropout masks and the same arithmetic, every step produces exactly the same numbers. So to stop and resume
a run you must save every piece of *state* the remaining steps read:

1. the model's parameters and buffers (`model.state_dict()`);
2. the **optimizer state** (`optimizer.state_dict()`): plain SGD keeps none, but SGD with momentum keeps a running sum of
   past gradients per parameter, and Adam (C3.1) keeps two;
3. where you are: the number of completed epochs (and the learning-rate scheduler's state once you use one, C3.2);
4. the position of every random generator: PyTorch's global one (dropout uses it), the `DataLoader`'s (shuffling), NumPy's and
   Python's if anything uses them, and the GPU's.

Leave out 2 and the first steps after resuming move differently; leave out 4 and the data order and dropout masks
differ. The run still trains, still converges, and is quietly not the run you meant.

**Seeding makes the start reproducible; determinism makes every step reproducible.** A **seed** fixes where each generator
starts. But some GPU operations add numbers in a different order on every call (parallel threads finishing in whatever
order they finish), and floating-point addition is not associative, so results drift by tiny amounts that grow over
training. **Deterministic algorithms**, switched on by `torch.use_deterministic_algorithms(True)`, make PyTorch use reproducible implementations, or raise an error
where it has none. On the laptop CPU everything is deterministic already; the setting matters on a GPU.

**A checkpoint file is a pickle.** `torch.save` uses Python's **pickle** format, and unpickling can call any function the file
names. Loading a file from the internet with `weights_only=False` is running a stranger's code. **`weights_only=True`** (the
default since PyTorch 2.6) only rebuilds tensors, numbers, strings and plain containers, and refuses anything else.

**Devices.** A tensor lives on one **device** (`cpu`, `cuda`, `mps`), and an operation needs all its inputs on the same one. Pick
the device once, move the model and each batch to it, create new tensors `device=x.device`, and load checkpoints with
`map_location` so a file saved on a GPU opens on a laptop.

> **Bridge:** a checkpoint is a database backup taken for point-in-time recovery: the data files alone are not enough,
> you also need the write-ahead log position so recovery replays from exactly the right place. The optimizer state and
> RNG positions are that position. Writing it to a temporary file and then renaming it is the same atomic-rename trick a
> config writer uses. **Where it breaks:** a database restored on another machine gives the same rows; a training run
> restored on different hardware (another GPU model, another thread count) can give slightly different floats from the
> first step on, so "bitwise identical" is a same-machine promise only.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\boldsymbol{\theta}_t$ | parameters after $t$ steps | — |
| $\mathbf{g}_t$ | gradient at step $t$ | shape of $\boldsymbol{\theta}$ |
| $\mathbf{v}_t$ | momentum buffer after step $t$ (optimizer state) | shape of $\boldsymbol{\theta}$ |
| $\mu$ | momentum coefficient (`momentum`, 0.9 here) | scalar |
| $\eta$ | learning rate | scalar |
| $\mathbf{r}_t$ | the state of every random generator after step $t$ | — |
| $F$ | one training step as a function | — |

**A training step is a function of state.** Write one step as

$$(\boldsymbol{\theta}_{t+1}, \mathbf{v}_{t+1}, \mathbf{r}_{t+1}) = F(\boldsymbol{\theta}_t, \mathbf{v}_t, \mathbf{r}_t).$$

The batch and the dropout mask at step $t$ are drawn from $\mathbf{r}_t$; the gradient $\mathbf{g}_t$ depends on $\boldsymbol{\theta}_t$, the batch and the mask. If $F$ is
deterministic, then saving $(\boldsymbol{\theta}_t, \mathbf{v}_t, \mathbf{r}_t)$ and the step count $t$ is enough to continue exactly; leaving out any part replaces it
with a fresh value and changes every later step.

**Momentum SGD**, the optimizer state used here (PyTorch's form, taught properly in C3.1):

$$\mathbf{v}_{t} = \mu\,\mathbf{v}_{t-1} + \mathbf{g}_{t}, \qquad \boldsymbol{\theta}_{t} = \boldsymbol{\theta}_{t-1} - \eta\,\mathbf{v}_{t}, \qquad \mathbf{v}_1 = \mathbf{g}_1 \text{ (the buffer starts as the first gradient)}.$$

$\mathbf{v}$ is a decaying sum of past gradients. A new optimizer starts with no buffer, so its first step uses $\mathbf{g}$ alone.

**Why seeds do not survive different hardware.** Floating-point addition rounds after each operation, so
$(a + b) + c$ and $a + (b + c)$ can differ in the last bit. Example in float32: $(10^8 + 1) - 10^8 = 0$ (the 1 is lost when rounded to
$10^8$'s precision), while $(10^8 - 10^8) + 1 = 1$. A GPU summing a gradient over many threads, or a CPU using a different number of
threads, adds in a different order; after thousands of steps the tiny differences become visible ones.

## Worked example by hand

**1. Optimizer state matters.** One parameter $\theta_0 = 1$, $\eta = 0.1$, $\mu = 0.9$, gradients $g_1 = 2$ then $g_2 = 1$.

*With the state kept:*

- Step 1: $v_1 = g_1 = 2$; $\theta_1 = 1 - 0.1 \times 2 = 0.8$.
- Step 2: $v_2 = 0.9 \times 2 + 1 = 2.8$; $\theta_2 = 0.8 - 0.1 \times 2.8 = 0.52$.

*Optimizer rebuilt after step 1 (a checkpoint without optimizer state):*

- Step 2: no buffer, so $v_2 = g_2 = 1$; $\theta_2 = 0.8 - 0.1 \times 1 = 0.7$.

Same weights after step 1, same gradient at step 2, different result: $0.52$ against $0.7$. The momentum the run had built up
was lost. `optimizer.state_dict()` holds exactly this buffer, one per parameter.

**2. A generator's state is a position.** A seeded generator produces a fixed sequence. With seed 0, `torch.rand(3)` gives
$(0.4963, 0.7682, 0.0885)$ and the next call $(0.132, 0.3074, 0.6341)$. Save the state after the first call, draw, then restore
it: the next draw is $(0.132, 0.3074, 0.6341)$ again. Saving a generator's state saves its position in that sequence (here
5,056 bytes, the internal state of the Mersenne Twister algorithm PyTorch uses on CPU).

**3. Steps in the lab's run.** 1,078 training images at batch size 64: $\lceil 1078/64\rceil = 17$ steps per epoch, 68 steps in 4 epochs,
and the resume happens after step 34.

```text
== worked example: momentum state ==
with optimizer state:    theta after step 1, 2 = [0.8, 0.52]
optimizer rebuilt after step 1: theta = [0.8, 0.7]
optimizer.state_dict() after one step: state {0: {'momentum_buffer': tensor([1., 1.])}}

== worked example: generator state ==
draws 1-3 [0.4963, 0.7682, 0.0885]  draws 4-6 [0.132, 0.3074, 0.6341]
after set_state(saved): [0.132, 0.3074, 0.6341]  identical to draws 4-6: True
generator state: a torch.uint8 tensor of 5056 bytes
```

## Key plot

![The per-step training loss of 4 epochs straight and of 2 epochs plus checkpoint plus 2 epochs lie exactly on top of each other for all 68 steps; a run resumed without optimizer state follows the same curve until the resume at step 34, then runs above it](img/c2_3_resume_curves.png)

The thick and dashed curves are bitwise identical at every one of the 68 steps: resuming from a full checkpoint is
invisible. The dotted run reloaded the weights and the random generators but not the optimizer; it diverges from the
first step after the resume, because its momentum restarted from zero.

## From scratch in NumPy

Nothing here is maths you would write in NumPy; the from-scratch part is the checkpoint itself, written by hand so you
know what is in it.

**Seeding everything.**

```python
def seed_everything(seed: int) -> np.random.Generator:
    random.seed(seed)
    torch.manual_seed(seed)                  # CPU and every GPU
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # required for deterministic cuBLAS
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False   # do not choose kernels by timing them
    return np.random.default_rng(seed)       # NumPy randomness is passed around, never global
```

NumPy is seeded by creating a `Generator` from the seed and passing it to whatever needs it (STYLE_GUIDE §3.2), never
with the legacy global `np.random.seed`: a global generator is shared by every library you import, so any of them can
shift your sequence. (If a third-party library insists on the global state, seed it there and save it too.) The
training `DataLoader` gets its own
`torch.Generator` (C2.2), so the data order does not depend on how many random numbers the model drew. Two runs from seed 0
end with bitwise-identical weights; seed 1 ends somewhere else entirely:

```text
== reproducibility: seeding ==
two runs with seed 0: weights bitwise identical = True
seed 0 versus seed 1: max |weight difference| = 0.5633
deterministic algorithms on: True
```

**Saving.** A checkpoint is a dict; `torch.save` writes it.

```python
def save_checkpoint(path, model, optimizer, epoch, gens) -> None:      # gens: {"loader": ..., "numpy": ...}
    state = {
        "epoch": epoch,                                   # completed epochs
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": gens["numpy"].bit_generator.state,  # plain ints and strings
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": gens["loader"].get_state(),
        },
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)                                 # atomic: never half a checkpoint
```

Two details. Everything in the dict is a tensor, a number, a string or a plain container, which is what
`weights_only=True` loading accepts; a NumPy array or a custom object in it would make loading fail (convert those to
tensors or lists before saving). And `os.replace` swaps the finished file into place in one operation, so a crash during `torch.save` leaves the previous checkpoint
intact rather than a truncated one. Loading mirrors saving: `load_state_dict` for model and optimizer, `set_state` /
`set_rng_state` for each generator, and the epoch to continue from.

```text
== saving a checkpoint ==
saved outputs/c2_3/checkpoints/demo.pt (outputs/ is gitignored)
top-level keys: ['epoch', 'model', 'optimizer', 'rng']
model keys: [('0.weight', (128, 64)), ('0.bias', (128,)), ('3.weight', (10, 128)), ('3.bias', (10,))]
optimizer keys: ['state', 'param_groups']; momentum buffers for 4 parameters
rng keys: ['python', 'numpy', 'torch_cpu', 'torch_cuda', 'loader']
git check-ignore says the checkpoint is ignored: True
```

The model keys are named by position in the `nn.Sequential` (`0`, `3`; the ReLU and dropout at 1 and 2 have no parameters).
`param_groups` holds the hyperparameters (learning rate, momentum). The checkpoint is about 100 KB here, and the momentum buffers are as big as the weights.
With Adam (C3.1) the optimizer keeps two buffers per parameter, so a large model's checkpoint is about three times the size of
its weights; Part J treats checkpoints as artifacts with their own storage. Never commit them: `.gitignore` excludes `outputs/`, `*.pt` and `*.ckpt`, and the lab checks it.

## With PyTorch

**The test that proves it: straight versus resumed.** Four runs from seed 0, each 4 epochs (68 steps):

- *straight*: 4 epochs without stopping.
- *resumed (full checkpoint)*: 2 epochs, save, delete every object, rebuild model, optimizer and loader **with a different
  seed** (so nothing can match by accident), load the checkpoint, 2 more epochs.
- *no optimizer state* and *no RNG states*: the same, each leaving one part out.

```text
== straight versus resumed ==
straight                     steps 68  max |loss - straight| 0.000000  weights identical True   val accuracy 0.9192
resumed (full checkpoint)    steps 68  max |loss - straight| 0.000000  weights identical True   val accuracy 0.9192
resumed, no optimizer state  steps 68  max |loss - straight| 0.175955  weights identical False  val accuracy 0.9053
resumed, no RNG states       steps 68  max |loss - straight| 0.310154  weights identical False  val accuracy 0.8997
```

The full resume matches to the last bit. The partial ones still train to around 90% accuracy, which is the danger: nothing
looks broken, but they are different runs, and comparing "before the crash" with "after" would mix two experiments.

**Loading safely.** The lab saves a file containing an object whose unpickling calls `print` (it could as easily delete
files or open a network connection), then loads it three ways:

```text
== weights_only and untrusted files ==
torch.load(..., weights_only=False):
   !! code from inside the file just ran: this could have been anything
torch.load(..., weights_only=True) refuses: GLOBAL print was not an allowed global by default.
torch.load(..., the default) refuses: GLOBAL print was not an allowed global by default.
a whole pickled model (torch.save(model)) cannot be loaded with weights_only=True: save state_dict() instead
```

`torch.save(model)` pickles the model's *classes* by their import path, so loading needs `weights_only=False` and the same
code at the same import path: rename a file and old checkpoints stop loading. Save `state_dict()`s, rebuild the model in
code, and load the numbers into it. For weights you publish or download, the **safetensors** format stores only tensors and
cannot execute anything (Hugging Face uses it by default; VERIFY (as of 2026-11)). The `weights_only` default changed from
`False` to `True` in PyTorch 2.6 (VERIFY (as of 2026-11); this course pins 2.14.1).

**Devices.**

```python
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():        # Apple silicon
        return torch.device("mps")
    return torch.device("cpu")

device = get_device()
model = make_model().to(device)                  # moves parameters and buffers, in place
X, y = X.to(device), y.to(device)                # every batch, inside the loop (C2.2)
noise = torch.randn(X.shape, device=X.device)    # new tensors follow their inputs
state = torch.load(path, map_location=device, weights_only=True)   # GPU checkpoint -> any device
```

```text
== device handling ==
map_location='cpu' puts every tensor on cpu: True
the same code runs on cpu, cuda or mps: device chosen once by get_device(), never hard-coded
```

`model.to(device)` changes the module in place and returns it; `tensor.to(device)` returns a *new* tensor, so `X.to(device)`
without assigning the result does nothing. Build the optimizer *after* moving the model, so it holds the parameters that
will actually be trained. The laptop has neither CUDA nor MPS, so `get_device()` returns `cpu` here; C4.1 runs the same lab
on a Colab GPU unchanged.

## In practice

- **When to use it:** save a checkpoint at the end of every epoch (or every N minutes on Colab) for any run longer than a
  few minutes, plus a separate "best on validation" copy for early stopping (C3.5). Seed every experiment and record the
  seed with the results.
- **Failure modes:**
  - *Weights-only checkpoints used for resuming.* Training continues but is a different run. Test resume once per
    project: straight versus resumed, step losses compared.
  - *`.to(device)` result discarded.* `X.to(device)` alone does nothing. The error is "Expected all tensors to be on the same
    device".
  - *Optimizer created before `.to(device)`.* Mostly fine today (`.to` moves parameters in place), but loading an optimizer
    `state_dict` before the model is on its device puts the state on the wrong one. Order: build, move, create optimizer,
    load.
  - *Loading untrusted files with `weights_only=False`.* Arbitrary code execution. Only for files you created yourself.
  - *Renamed layers.* `load_state_dict` raises with lists of missing and unexpected keys. `strict=False` silences it and
    leaves those layers at random initialization; use it only on purpose (fine-tuning a new head, Part D).
  - *Expecting bitwise reproducibility across machines.* Different GPUs, library versions or thread counts change the
    order of floating-point operations. Reproducibility across machines means "same results within seed-to-seed noise",
    which you measure by running several seeds.
  - *Deterministic mode errors on GPU.* Some operations have no deterministic CUDA version and raise under
    `use_deterministic_algorithms(True)`. Use `warn_only=True` while developing, or accept the nondeterminism for that op.
  - *A half-written checkpoint.* A crash during `torch.save` truncates the file. Write to a temporary file and `os.replace`.
- **Defaults that work:** checkpoint = model, optimizer, scheduler, epoch, RNG states, and the config that built the model;
  `torch.load(path, map_location=device, weights_only=True)`; checkpoints under a gitignored folder (on Colab, on mounted
  Drive); `get_device()` called once; on GPU, `torch.use_deterministic_algorithms(True)` for debugging and comparisons, off
  when you need the last bit of speed (VERIFY (as of 2026-11) the list of ops without deterministic kernels).

## Exercises

Save your work to `my-work/C/c2_3_saving_reproducibility_devices.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Momentum SGD with $\eta = 0.5$, $\mu = 0.5$, one parameter $\theta_0 = 0$, gradients $g_1 = 1, g_2 = 1, g_3 = -1$. Compute $\theta_1, \theta_2, \theta_3$. Then
   compute $\theta_3$ when the run is checkpointed after step 2 *without* the optimizer state and resumed. (b) A training set of
   50,000 images, batch size 128, `drop_last=False`: how many steps per epoch, and at which global step number does epoch 4
   start (counting the first step as step 1)? (c) In float32, compute $(2^{24} + 1) - 2^{24}$ and $(2^{24} - 2^{24}) + 1$; why do they differ?
   (float32 has 24 significant bits.)
2. **Code:** Extend the lab's checkpointing so that training can resume from the middle of an epoch, not only at an epoch
   boundary. Save after step 40 of a 4-epoch run on the digits MLP (batch size 64), rebuild everything, resume, and show
   that the per-step losses and final weights are bitwise identical to a straight run. Hint: you need the step within the
   epoch and a way to skip the batches already used, without consuming the loader's generator differently. Also add a
   "best validation accuracy" checkpoint that is written only when validation accuracy improves.
3. **Think:** You fine-tune a model on Kaggle (GPU), save a checkpoint each epoch to `/kaggle/working`, and later want to (i)
   resume training on Colab, (ii) serve the model on a CPU-only server, (iii) publish the weights for others. For each,
   say exactly what you save, in what format, how you load it, and what can go wrong (devices, library versions, security,
   reproducibility).

## Takeaways

1. A resumable checkpoint holds the model's `state_dict`, the optimizer's `state_dict`, the epoch (and scheduler), and every
   random generator's state; the weights alone resume a different run.
2. Prove it once per project: a straight run and a stop-save-rebuild-load-continue run must give identical step losses.
3. Seed Python, NumPy and PyTorch, give the `DataLoader` its own generator, and turn on
   `torch.use_deterministic_algorithms(True)`; bitwise reproducibility holds on the same machine and software only.
4. `torch.load` unpickles, and unpickling can run code. Load with `weights_only=True`, save `state_dict`s rather than whole
   models, and use `safetensors` for weights you share.
5. Pick the device once with `get_device()`, move the model and every batch, create tensors on `x.device`, and load with
   `map_location`. Never hard-code `"cuda"`.

**What builds on this:** [C3.5](c3_5_regularization.md) (early stopping keeps the best checkpoint);
[C4.1](c4_1_gpu_training.md) (the same code on a Colab GPU, checkpoints on Drive); [C4.3](c4_3_debugging_training.md)
(reproducible runs make bugs findable); [J1.2](../J/j1_2_data_model_versioning.md) (checkpoints as versioned artifacts in a
model registry); P4 (fixed seeds and identical batches for the engine-versus-PyTorch comparison).

**References:** PyTorch documentation, "Reproducibility" (VERIFY link: https://pytorch.org/docs/stable/notes/randomness.html),
"Saving and Loading Models" (VERIFY link: https://pytorch.org/tutorials/beginner/saving_loading_models.html), and
`torch.load` (VERIFY link: https://pytorch.org/docs/stable/generated/torch.load.html). Python documentation, "pickle — Python
object serialization", which warns that unpickling untrusted data can execute arbitrary code (VERIFY link:
https://docs.python.org/3/library/pickle.html). D. Goldberg, "What every computer scientist should know about
floating-point arithmetic", *ACM Computing Surveys*, 1991. M. Matsumoto and T. Nishimura, "Mersenne Twister: a
623-dimensionally equidistributed uniform pseudo-random number generator", *ACM TOMACS*, 1998.
