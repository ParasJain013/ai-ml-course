# C2.2 Dataset, DataLoader and the training loop; train versus eval mode

**Core** · Part C, week C2 (course week 14) · ~2.5 h · Lab:
[`labs/C/c2_2_dataset_dataloader_training_loop.py`](../../labs/C/c2_2_dataset_dataloader_training_loop.py)

## Why it matters

A model is a few lines; the code around it decides whether its numbers mean anything. Every training run in this
course, and in a job, has the same skeleton: a **dataset** that returns one example, a **data loader** that shuffles and
groups examples into batches, a training loop that updates the model, and an evaluation loop that measures it without
changing it. Get the skeleton wrong and the bugs are quiet: a validation score measured with dropout still on, a loss
average that over-weights the last small batch, a shuffle that differs on every run so no two experiments can be
compared. This lesson builds each piece from scratch, shows it matches PyTorch's exactly, and ends with two functions,
`train_one_epoch()` and `evaluate()`, that every later lab reuses unchanged.

## Prerequisite check

- Can you say why the data is split into training, validation and test sets, and which one is touched only once? If
  not, revisit [B1.1](../B/b1_1_ml_workflow.md).
- Can you say why standardization statistics come from the training rows only? If not, revisit
  [B1.4](../B/b1_4_data_leakage.md).
- Can you compute accuracy from predicted and true labels? If not, revisit [B4.1](../B/b4_1_classification_metrics.md).
- Can you write one training step (`zero_grad`, forward, loss, `backward`, `step`) and say what `torch.no_grad()` turns off? If
  not, revisit [C2.1](c2_1_tensors_autograd_modules.md).
- Can you say why the loss is computed from logits with `CrossEntropyLoss`, never from a softmax? If not, revisit
  [C1.4](c1_4_stable_softmax_cross_entropy.md).

## Intuition

**Mini-batches.** Computing the gradient on all $n$ examples per step is exact but slow; on one example it is fast but
noisy. A **mini-batch** of $B$ examples (32–256 is usual) is the compromise: the mean gradient over a random batch is an
unbiased estimate of the full gradient, and a GPU (or a CPU's vector units) processes $B$ examples nearly as fast as one.
One pass over all the training data is an **epoch**; with $n$ examples and batch size $B$ it has $\lceil n/B\rceil$ steps.

**Why shuffle.** If the data arrives sorted (all the T-shirts, then all the trousers), consecutive batches pull the
weights back and forth between classes, and the batch mean is no longer a fair estimate of the full gradient. A fresh
random order every epoch fixes both. The shuffle comes from a random generator, so seeding that generator makes the
order, and therefore the whole run, repeatable (C2.3).

**Three jobs, three objects.** A `Dataset` answers "what is example $i$?" (`__len__` and `__getitem__`). A **sampler**
answers "in what order?" (`shuffle=True` gives a random permutation per epoch). A **collate function** answers "how do $B$
examples become one batch?" (stack each field into a tensor with a new leading axis of size $B$). `DataLoader` wires the
three together and optionally runs `__getitem__` in parallel worker processes.

> **Bridge:** a `DataLoader` is a paginated cursor over a table: `Dataset` is the table with random access by primary
> key, the sampler is the `ORDER BY random()` with a fixed seed, and the batch size is the page size. **Where it breaks:**
> a database cursor returns rows as they are stored; a `Dataset` can do work per row (decode an image, augment it, C3.5)
> every time the row is read, and the order is recomputed on every epoch, not once per query.

**Train mode and eval mode.** A few layers behave differently while learning and while being used. **Dropout** (C3.5)
zeroes a random fraction of activations during training and does nothing at evaluation; batch normalization (C3.4) uses
the current batch's statistics during training and stored running averages at evaluation. **Train mode** and **eval mode**, set by `model.train()` and
`model.eval()`, are a flag, `module.training`, on the model and every sub-module, and those layers read it. Nothing else
changes: `eval()` does not stop gradients (that is `torch.no_grad()`), and `no_grad()` does not switch dropout off (that is
`eval()`). Evaluation needs both.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $n$ | number of training examples | int |
| $B$ | batch size | int |
| $\mathcal{B}_t$ | the set of example indices in batch $t$ | $\lvert\mathcal{B}_t\rvert \le B$ |
| $\ell_i$ | loss of example $i$ | scalar |
| $\mathcal{L}_t$ | mean loss of batch $t$, what `loss_fn` returns | scalar |
| $\boldsymbol{\theta}$ | all trainable parameters | — |
| $\eta$ | learning rate | scalar |
| $T$ | number of batches in an epoch (in this lesson only; not sequence length) | int |

**One SGD step on batch $t$:**

$$\mathcal{L}_t = \frac{1}{\lvert\mathcal{B}_t\rvert}\sum_{i \in \mathcal{B}_t}\ell_i, \qquad \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\,\nabla_{\boldsymbol{\theta}}\mathcal{L}_t.$$

If $\mathcal{B}_t$ is a uniformly random subset, then on average over the shuffle $\nabla_{\boldsymbol{\theta}}\mathcal{L}_t$ equals the full-data gradient
$\nabla_{\boldsymbol{\theta}}\frac1n\sum_{i=1}^n\ell_i$. Why: write $\mathbf{g}_i = \nabla_{\boldsymbol{\theta}}\ell_i$ and let the batch be $B$ positions, each holding an example drawn uniformly. Each
position's expected gradient is $\frac1n\sum_{i=1}^n\mathbf{g}_i$, the full mean $\bar{\mathbf{g}}$; the expectation of an average is the average of the
expectations, so $\mathbb{E}\big[\frac1B\sum_{\text{positions}}\mathbf{g}\big] = \frac1B \cdot B\,\bar{\mathbf{g}} = \bar{\mathbf{g}}$: unbiased. (A shuffled epoch draws *without* replacement, which
keeps the same expectation.)
Its noise shrinks as $B$ grows (the variance of a mean of $B$ draws is the per-example variance divided by $B$, A3.3).

**Batches per epoch.** With `drop_last=False` the last batch holds whatever is left:

$$T = \left\lceil \frac{n}{B} \right\rceil, \quad \text{last batch size } n - (T - 1)B.$$

With `drop_last=True`, $T = \lfloor n/B\rfloor$ and the $n \bmod B$ leftover examples are skipped this epoch (a different few each epoch,
because the order is reshuffled). `drop_last=True` is for training when every batch must have the same size (batch norm
with a batch of 1 fails, C3.4); evaluation always keeps every example.

**The epoch's mean loss.** The quantity you want to report is the mean over examples, $\frac1n\sum_i\ell_i$. Since $\lvert\mathcal{B}_t\rvert\,\mathcal{L}_t = \sum_{i\in\mathcal{B}_t}\ell_i$,

$$\frac1n\sum_{i=1}^{n}\ell_i = \frac{\sum_t \lvert\mathcal{B}_t\rvert\,\mathcal{L}_t}{\sum_t \lvert\mathcal{B}_t\rvert}.$$

Averaging the $\mathcal{L}_t$ directly gives every batch the same weight, so the examples in a small last batch count more than
the others. The bias is small when $T$ is large, but it is a bias, and it makes metrics depend on the batch size.

**What the training-loop loss measures.** `train_one_epoch` returns the mean of losses computed *while* the model changes,
with dropout on. It is not the loss of the final model on the training set. That is why, in the key plot, the
training loss of epoch 1 is *above* the validation loss: most of it was measured on the early, bad weights.

## Worked example by hand

**1. Batches.** $n = 10$ examples numbered 0 to 9, $B = 4$. The `DataLoader` with `shuffle=True` and a generator seeded with 0
produced the order `[3, 7, 5, 2, 0, 8, 1, 6, 9, 4]` for epoch 1 (the lab prints it; you cannot compute a random permutation by
hand, only what follows from it).

- `drop_last=False`: $T = \lceil 10/4\rceil = 3$ batches: `[3, 7, 5, 2]`, `[0, 8, 1, 6]`, and the last one of size $10 - 2 \cdot 4 = 2$: `[9, 4]`.
- `drop_last=True`: $T = \lfloor 10/4\rfloor = 2$ batches; examples 9 and 4 are not seen this epoch.
- Fashion-MNIST in the lab: $n = 6{,}000$, $B = 64$: $T = \lceil 93.75\rceil = 94$ steps per epoch, the last with $6000 - 93 \cdot 64 = 48$ examples.

**2. Averaging the epoch loss.** Those three batches return mean losses $0.5$, $0.7$ and $1.0$ with sizes 4, 4, 2.

- Mean of batch means: $(0.5 + 0.7 + 1.0)/3 = 0.7333$.
- Per-example mean: the batch sums are $4 \times 0.5 = 2.0$, $4 \times 0.7 = 2.8$, $2 \times 1.0 = 2.0$, total 6.8 over 10 examples: $0.68$.
- The two examples in the last batch carry a third of the weight in the first number instead of a fifth. This is why the
  loops below accumulate `loss.item() * len(y)` and divide by the count.

```text
== worked example: batches by hand ==
epoch-1 order from DataLoader(shuffle=True), generator seed 0: [3, 7, 5, 2, 0, 8, 1, 6, 9, 4]
drop_last=False: 3 batches [[3, 7, 5, 2], [0, 8, 1, 6], [9, 4]]
drop_last=True:  2 batches [[3, 7, 5, 2], [0, 8, 1, 6]]
batch mean losses [0.5, 0.7, 1.0], sizes [4, 4, 2]
mean of batch means 0.7333   true per-example mean 0.6800
```

## Key plot

![Left: training loss falls from 1.19 to 0.46 and validation loss from 0.87 to 0.52 over 10 epochs, with training above validation in epoch 1 and below it from epoch 4. Right: validation accuracy rises from 68% to 81%, with dips at epochs 4 and 8](img/c2_2_fashion_mnist_curves.png)

A 784-256-10 MLP trained with plain SGD on 6,000 Fashion-MNIST images. Both losses fall. The training curve starts above the
validation curve because it is a running mean over a model that was still improving during the epoch, and it is measured
with dropout on; by epoch 4 the training loss is below the validation loss, the usual gap between data the model has
fitted and data it has not. The validation accuracy is noisy from epoch to epoch (plain SGD at a fixed learning rate;
C3.1 and C3.2 smooth this).

## From scratch in NumPy

The data pipeline has no maths worth doing in NumPy; what is worth building from scratch is the loader, so that nothing
in `DataLoader` is magic. It is written with torch tensors because the point is to match `DataLoader` batch for batch.

**A `Dataset` for a CSV file.** Any class with `__len__` and `__getitem__` is a map-style dataset. This one reads a CSV once,
standardizes with statistics passed in (computed on the training rows only, so the validation rows do not leak into
them, B1.4), and returns one `(x, y)` pair per index. The lab writes scikit-learn's wine data to `data/wine/wine.csv` first, so
there is a real file to read.

```python
class CsvDataset(Dataset):
    def __init__(self, frame, target, mean, std):
        features = frame.drop(columns=[target]).to_numpy(dtype=np.float32)       # (n, d)
        self.X = torch.from_numpy((features - mean) / std).float()               # (n, d)
        self.y = torch.tensor(frame[target].to_numpy(), dtype=torch.long)        # (n,) class indices

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]                                              # x (d,), y ()
```

Class labels are `int64` (`torch.long`): `CrossEntropyLoss` wants class indices, not floats and not one-hot vectors.

```text
== data: a CSV file ==
source: sklearn.datasets.load_wine -> data/wine/wine.csv
data/wine/wine.csv: 178 rows, 13 features + target
class counts: [59, 71, 48]
train 128 rows, val 50 rows; ds[0] -> x (13,) torch.float32, y 2 torch.int64
```

**A minimal loader.** Shuffle the indices with a seeded generator, slice them into batches, fetch each example, collate.

```python
def collate(examples):
    """[(x, y), ...] of length B -> (X (B, ...), y (B,))."""
    return tuple(torch.stack(field) for field in zip(*examples))

class SimpleLoader:
    def __len__(self):
        n = len(self.ds)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self):                                   # called once per epoch: a new order each time
        n = len(self.ds)
        torch.empty((), dtype=torch.int64).random_(generator=self.gen)       # (1) DataLoader's worker seed
        order = torch.randperm(n, generator=self.gen).tolist()               # (2) the shuffle
        torch.randperm(n, generator=self.gen)                                # (3) RandomSampler's extra draw
        for start in range(0, len(self) * self.batch_size, self.batch_size):
            yield collate([self.ds[i] for i in order[start : start + self.batch_size]])
```

`zip(*examples)` turns a list of pairs into a pair of lists (all the `x`s, all the `y`s), and `torch.stack` adds the new leading
batch axis: 32 tensors of shape `(13,)` become one `(32, 13)`.

Lines (1) and (3) are the honest part of the story. A first version without them matched `DataLoader` for zero epochs, and
with only (1) it matched epoch 1 and then diverged. Reading the PyTorch source showed why: per epoch, `DataLoader` draws one
random number from the generator to seed its worker processes before shuffling, and its `RandomSampler`, once exhausted,
generates one more permutation that it discards. Two loaders "with the same seed" agree only if they consume the generator
identically. In practice you will never copy these lines; the lesson is that reproducibility is a property of the whole
sequence of random draws, not of the seed alone (C2.3).

```text
== from scratch: a minimal data loader ==
len: ours 4  DataLoader 4   (128 rows / 32)
epoch 0: 4 batches of sizes [32, 32, 32, 32], identical to DataLoader: OK
epoch 1: 4 batches of sizes [32, 32, 32, 32], identical to DataLoader: OK
val set, 50 rows, batch 16, drop_last=True: 3 batches, 2 rows dropped; identical to DataLoader: OK
```

## With PyTorch

**Fashion-MNIST through `torchvision`.** 70,000 grayscale 28×28 images of clothing in 10 classes (Xiao, Rasul and Vollgraf,
2017). `torchvision.datasets.FashionMNIST(root, train, download=True, transform=...)` downloads it once into `data/fashion_mnist/`
(gitignored) and is a `Dataset` whose `__getitem__` returns a PIL image passed through `transform`. The transform used here
converts it to a float32 tensor of shape `(1, 28, 28)` (channels first, $C = 1$) scaled to $[0, 1]$. `Subset(ds, indices)` picks a
fixed random subset: 6,000 training and 1,000 validation images from the official training split (disjoint), and 2,000
test images from the official test split.

```text
== data: Fashion-MNIST ==
source: torchvision.datasets.FashionMNIST -> data/fashion_mnist
full splits: train 60000, test 10000; used: train 6000, val 1000, test 2000
one example: x (1, 28, 28) torch.float32 in [0.0, 1.0], y 6 (Shirt)
train class counts: [606, 605, 588, 571, 576, 585, 632, 621, 602, 614]
one batch: X (64, 1, 28, 28) torch.float32, y (64,) torch.int64; 94 batches per epoch
```

The training loader shuffles, with its own seeded `generator`; the validation and test loaders do not shuffle (order does
not change a mean, and a fixed order makes debugging easier) and use a bigger batch, since no gradients are stored.

**The two loops.** These are the functions every later lab copies. Neither knows anything about the model, the data or
the loss.

```python
def train_one_epoch(model, loader, loss_fn, optimizer, device) -> float:
    model.train()                                   # dropout / batch norm in training behaviour
    total, count = 0.0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)                 # mean over the batch
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)               # .item(): a float, no graph kept
        count += len(y)
    return total / count                            # per-example mean (worked example 2)

@torch.no_grad()                                    # no graph, no saved activations
def evaluate(model, loader, loss_fn, device) -> tuple[float, float]:
    model.eval()                                    # dropout off, batch norm uses running stats
    total, correct, count = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        total += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        count += len(y)
    return total / count, correct / count
```

Each function sets the mode it needs at the top, rather than trusting whatever mode the model was left in. The
`.to(device)` calls make the loops run unchanged on a GPU (C2.3). The first model they train is multinomial logistic
regression (a single `nn.Linear(13, 3)`) on the wine CSV; the second is an MLP on Fashion-MNIST:

```python
model = nn.Sequential(
    nn.Flatten(),                 # (B, 1, 28, 28) -> (B, 784)
    nn.Linear(784, 256), nn.ReLU(),
    nn.Dropout(p=0.2),            # C3.5; here only to show train versus eval
    nn.Linear(256, 10),           # logits
)
```

```text
== the training and evaluation loops ==
wine, logistic regression, 20 epochs: train loss 0.0998  val loss 0.1709  val accuracy 0.9600

== training an MLP on Fashion-MNIST ==
parameters: 203530
epoch 1: train loss 1.1884  val loss 0.8733  val accuracy 0.6830
epoch 2: train loss 0.7572  val loss 0.6872  val accuracy 0.7570
epoch 3: train loss 0.6505  val loss 0.6252  val accuracy 0.7880
epoch 4: train loss 0.5958  val loss 0.6211  val accuracy 0.7750
epoch 5: train loss 0.5645  val loss 0.6070  val accuracy 0.7840
epoch 6: train loss 0.5183  val loss 0.5813  val accuracy 0.7990
epoch 7: train loss 0.5099  val loss 0.5721  val accuracy 0.7960
epoch 8: train loss 0.4802  val loss 0.6049  val accuracy 0.7610
epoch 9: train loss 0.4596  val loss 0.5480  val accuracy 0.7990
epoch 10: train loss 0.4553  val loss 0.5230  val accuracy 0.8080
```

The parameter count: $784 \times 256 + 256 = 200{,}960$ for the first layer and $256 \times 10 + 10 = 2{,}570$ for the second, 203,530 in total. Each
epoch takes about a second on the laptop CPU (the lab prints the time on `~` lines).

**Train versus eval, measured.** The same input through the same model twice: in train mode dropout picks different
units each time and the logits differ by up to 1.8; in eval mode they are identical. Measuring validation accuracy
without `model.eval()` gives a different number on every run, and on average a lower one, because each prediction comes
from a randomly thinned network. And without `no_grad()` the output carries a `grad_fn`: a graph is being recorded for
nothing.

```text
== train versus eval mode ==
train mode: model.training = True, dropout child training = True
  two forward passes, same input: max |difference| = 1.8251
eval mode:  model.training = False, dropout child training = False
  two forward passes, same input: max |difference| = 0.0000
val accuracy, forgot model.eval(), 3 runs: [0.806, 0.805, 0.811]
val accuracy, with model.eval(),   3 runs: [0.808, 0.808, 0.808]
output under no_grad: requires_grad = False; without: requires_grad = True, grad_fn = AddmmBackward0
```

One of the three train-mode runs (0.811) happened to beat the correct number. That is the danger: the error is not
always in the same direction, so it can pass unnoticed and make a worse model look better.

**The test set, once.** Everything above was chosen on the validation set; the test images are used one time, at the
end (B1.1). The test accuracy is a little higher than validation here, which is ordinary sampling noise for 1,000 and 2,000
images (a 95% interval on 2,000 images at 83% is about ±1.7 points, A6.2).

```text
== test set, once ==
test loss 0.4789  test accuracy 0.8260  (2000 images from the official test split)
```

## In practice

- **When to use it:** always. Wrap your data in a `Dataset`, iterate with a `DataLoader`, and keep `train_one_epoch` and
  `evaluate` as two small functions you test once and reuse.
- **Failure modes:**
  - *Evaluating in train mode.* Noisy, usually lower validation scores; with batch norm, validation data also changes the
    stored statistics. Notice it by evaluating the same model twice: the numbers should be identical.
  - *No `torch.no_grad()` in evaluation.* Correct numbers, but memory and time wasted; with large validation sets on a GPU, an
    out-of-memory error during validation.
  - *Mean of batch means.* Metrics that change with the batch size. Weight by `len(y)`.
  - *Not shuffling the training data, or shuffling the validation data.* The first biases the gradient when the data is
    sorted by class or time; the second is harmless but hides bugs that depend on order.
  - *Leaking through the dataset.* Normalization statistics, vocabularies or imputations computed on all rows inside
    `Dataset.__init__` before the split. Compute them on the training split and pass them in.
  - *Workers on Windows.* With `num_workers > 0`, each worker is a new Python process that re-imports your script, so the
    training code must sit under `if __name__ == "__main__":`. Leave it at 0 for small data in memory; workers help when
    `__getitem__` does real work (decoding JPEGs, augmentation).
  - *Labels with the wrong dtype or shape.* `CrossEntropyLoss` needs `int64` class indices of shape `(B,)`; float labels or
    `(B, 1)` raise an error, and one-hot targets are interpreted as probabilities (allowed, but rarely what you meant).
- **Defaults that work:** batch size 64–256 for training; `shuffle=True` with a seeded `generator` for training and
  `shuffle=False` for evaluation; `drop_last=False` unless batch norm needs it; `num_workers=0` on the laptop and 2–4 on
  Colab with `pin_memory=True` (C4.1; VERIFY (as of 2026-11) the core counts of free runtimes); torchvision's
  `transforms.v2` API (VERIFY (as of 2026-11), torchvision 0.29.1).

## Exercises

Save your work to `my-work/C/c2_2_dataset_dataloader_training_loop.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A training set of 1,000 examples with batch size 128: how many steps per epoch with `drop_last=False`
   and with `drop_last=True`, and how big is the last batch? How many examples are skipped in 10 epochs with
   `drop_last=True`, and is it always the same ones? (b) A validation loop returns batch mean losses $0.2, 0.4, 0.9$ for
   batches of 256, 256 and 8 examples. Compute the mean of batch means and the per-example mean. Which one should be
   reported, and how large is the error here? (c) A model with dropout $p = 0.5$ on a hidden layer is evaluated with
   `torch.no_grad()` but without `model.eval()`. What happens to its predictions, and do they change between two runs?
2. **Code:** Write a `Dataset` that serves scikit-learn's digits (`load_digits`, 1,797 images of 8×8 pixels) as
   `(x (1, 8, 8) float32 in [0, 1], y int64)`, with a stratified 60/20/20 train/validation/test split (B1.1). Train an
   MLP with your `train_one_epoch` and `evaluate`. Then write a **top-k accuracy** option for `evaluate` (counted correct
   if the true class is among the $k$ highest logits) and report top-1 and top-3 on the validation set. Finally, show by
   running both that averaging batch means with an evaluation batch size of 100 gives a different validation loss from the
   per-example mean, and that the per-example mean does not depend on the batch size.
3. **Think:** Your team's training script reports a validation accuracy that is 2 points lower when run on a GPU
   machine with batch size 512 than on a laptop with batch size 32, with the same seed and the same number of epochs.
   List the explanations you would check, in order, and for each say how you would confirm or rule it out. Which of
   them are bugs and which are real differences in training?

## Takeaways

1. A `Dataset` returns one example by index; a sampler decides the order; a collate function stacks examples into a
   batch; `DataLoader` combines the three.
2. Mini-batch SGD uses the mean gradient of a random batch, an unbiased estimate of the full gradient. An epoch has
   $\lceil n/B\rceil$ steps; `drop_last=True` makes it $\lfloor n/B\rfloor$.
3. Report per-example means: accumulate `loss.item() * len(y)` and divide by the count. A mean of batch means
   over-weights the last batch.
4. `model.train()` / `model.eval()` switch dropout and batch norm; `torch.no_grad()` switches off graph recording.
   Evaluation needs both, and each loop sets its own mode.
5. A shuffle is reproducible only if the generator is seeded *and* consumed identically. `DataLoader` draws numbers you
   do not see, which is why you give it its own `generator`.

**What builds on this:** [C2.3](c2_3_saving_reproducibility_devices.md) (checkpoints, seeding and devices for these loops);
[C3.1](c3_1_optimizers.md) to [C3.5](c3_5_regularization.md) (better optimizers, schedules, batch norm and dropout, all run with
these two functions); [C4.1](c4_1_gpu_training.md) (the same loops on a GPU with workers and pinned memory);
[C4.3](c4_3_debugging_training.md) (debugging training runs); P4 (your own mini-batch loop, compared with these).

**References:** H. Xiao, K. Rasul, R. Vollgraf, "Fashion-MNIST: a novel image dataset for benchmarking machine learning
algorithms", arXiv:1708.07747, 2017 (VERIFY link: https://arxiv.org/abs/1708.07747). PyTorch documentation,
"torch.utils.data" (VERIFY link: https://pytorch.org/docs/stable/data.html). PyTorch tutorials, "Datasets & DataLoaders"
(VERIFY link: https://pytorch.org/tutorials/beginner/basics/data_tutorial.html). L. Bottou, F. E. Curtis, J. Nocedal,
"Optimization methods for large-scale machine learning", *SIAM Review*, 2018 (mini-batch SGD).
