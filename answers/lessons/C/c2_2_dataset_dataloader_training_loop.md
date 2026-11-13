# Answer key: C2.2 Dataset, DataLoader and the training loop; train versus eval mode

Lesson: [`lessons/C/c2_2_dataset_dataloader_training_loop.md`](../../../lessons/C/c2_2_dataset_dataloader_training_loop.md)

## Exercise 1 (by hand)

**Solution (a).** $n = 1000$, $B = 128$, $n/B = 7.8125$.

- `drop_last=False`: $T = \lceil 7.8125\rceil = 8$ steps; the last batch has $1000 - 7 \times 128 = 104$ examples.
- `drop_last=True`: $T = \lfloor 7.8125\rfloor = 7$ steps; $1000 \bmod 128 = 104$ examples are skipped per epoch, $1{,}040$ example-visits over 10 epochs.
- Not the same ones: the order is reshuffled every epoch, so a different random 104 are left out each time. Every
  example is still seen in most epochs; the loss is a small amount of wasted data, not a biased dataset. (Without
  shuffling, `drop_last=True` would skip the *same* last 104 every epoch: those examples would never be trained on.)

**(b)** Batch sums: $0.2 \times 256 = 51.2$, $0.4 \times 256 = 102.4$, $0.9 \times 8 = 7.2$; total $160.8$ over $520$ examples.

- Mean of batch means: $(0.2 + 0.4 + 0.9)/3 = 0.5$.
- Per-example mean: $160.8 / 520 = 0.3092$.
- Report the per-example mean. The mean of batch means is too high by $0.19$, a 62% overstatement, because the 8 examples in
  the last batch get a third of the weight instead of $8/520 = 1.5\%$.

**(c)** Dropout stays active: each forward pass zeroes a random half of that layer's units and, because PyTorch uses
*inverted* dropout, doubles the survivors ($1/(1 - p) = 2$) (C3.5). Predictions come from a random thinned network, so they
are noisier and usually worse than the full network's, and two runs give different predictions and different metrics.
`no_grad()` does not help; it only switches off graph recording.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) 8 and 7 steps, last batch 104 | 2 |
| (a) 1,040 skipped over 10 epochs, different ones each epoch, with the reason (reshuffling) | 2 |
| (b) Both averages correct (0.5 and 0.3092) | 2 |
| (b) Per-example mean chosen, with the reason | 1 |
| (c) Dropout active, random and different each run; `no_grad` irrelevant to it | 2 |
| (c) Mentions the $1/(1-p)$ scaling or that predictions are usually worse | 1 |

**Likely mistakes:**

- Rounding $1000/128$ the wrong way, or computing the last batch as $1000 \bmod 128$ for `drop_last=True` (it is skipped, not kept).
- In (b), weighting the batches by their *count* of batches instead of their size.
- In (c), assuming `torch.no_grad()` also switches the model to evaluation behaviour. It does not; the two are independent.

## Exercise 2 (code)

**Solution:** [`c2_2_dataset_dataloader_training_loop_ex2.py`](c2_2_dataset_dataloader_training_loop_ex2.py). The new parts:

```python
class DigitsDataset(Dataset):
    def __init__(self, images, labels):
        self.X = torch.tensor(images / 16.0, dtype=torch.float32).unsqueeze(1)   # (n, 1, 8, 8)
        self.y = torch.tensor(labels, dtype=torch.long)                           # (n,)

# stratified 60 / 20 / 20: split off 40%, then halve it, stratifying both times
idx_tr, idx_rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=SEED)
idx_va, idx_te = train_test_split(idx_rest, test_size=0.5, stratify=y[idx_rest], random_state=SEED)

top = logits.topk(max(ks), dim=1).indices                          # (B, max k), best first
hits[k] += (top[:, :k] == y[:, None]).any(dim=1).sum().item()      # true class among the top k
```

```text
== data ==
train 1078  val 359  test 360;  x (1, 8, 8) torch.float32 max 1.00, y torch.int64

== training ==
epoch 1: train loss 2.2440  val loss 2.1558  top-1 0.5822  top-3 0.8106
epoch 10: train loss 0.5199  val loss 0.5108  top-1 0.9053  top-3 0.9889
epoch 30: train loss 0.1697  val loss 0.1900  top-1 0.9582  top-3 0.9944

== mean of batch means versus per-example mean ==
batch size 100 (4 batches, last  59): mean of batch means 0.186164   per-example 0.189978
batch size   7 (52 batches, last   2): mean of batch means 0.187603   per-example 0.189978
batch size 359 (1 batches, last 359): mean of batch means 0.189978   per-example 0.189978
```

The per-example mean is the same for every batch size (it is just the mean over 359 examples); the mean of batch means
changes with it and agrees only when there is one batch. The test split is created but not used: nothing in this
exercise is a final result.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| `Dataset` returns `(1, 8, 8)` float32 in $[0, 1]$ and int64 labels | 2 |
| Stratified 60/20/20 split, seeded, test untouched | 2 |
| Training uses the lesson's two functions unchanged in structure (mode set inside, `.item()`, weighted by `len(y)`) | 3 |
| Top-k correct (any of the top $k$, not only the $k$-th), top-3 ≥ top-1 | 3 |
| Batch-size comparison run and explained | 2 |
| Readable, typed, shapes stated | 2 |

**Likely mistakes:**

- Forgetting `unsqueeze(1)` and producing `(n, 8, 8)`. It still trains through `nn.Flatten()`, but a CNN (Part D) would read
  the 8 rows as channels.
- Dividing pixels by 255 instead of 16 (digits pixels are 0–16), giving inputs in $[0, 0.063]$ and slow training.
- Top-k as `top[:, k - 1] == y` (only the $k$-th guess), which can make top-3 smaller than top-1.
- Stratifying the first split but not the second.

## Exercise 3 (think)

**Strong answer:** Check the cheap explanations that are bugs first, then the real training differences.

1. *Different number of updates.* With the same epochs, batch 512 makes 16 times fewer steps than batch 32. At the same
   learning rate the large-batch run is simply less trained. Confirm: compare the training loss curves against *steps*,
   not epochs; train longer or scale the learning rate up (C3.1, C3.2). Real difference, not a bug, but the comparison is
   unfair as set up.
2. *Evaluation code that depends on batch size.* A mean of batch means, or a last partial batch handled differently.
   Confirm: evaluate the *same* saved model with both batch sizes; the numbers must be identical (up to float rounding). Bug.
3. *Train/eval mode.* If `model.eval()` is missing, batch norm uses batch statistics, which depend on batch size. Confirm:
   evaluate twice in a row; any difference means the mode is wrong. Bug.
4. *Precision and nondeterminism on the GPU.* TF32 or mixed precision on the GPU, nondeterministic kernels (C2.3, C4.2).
   Confirm: run the GPU job twice with the same seed; if the results differ by about this much between themselves, it is
   noise, not a systematic gap. Real difference (or a reproducibility setting).
5. *Seed variance.* "The same seed" on two different devices does not give the same random numbers or the same order of
   floating-point additions, so the runs are effectively different seeds. Confirm: run 3–5 seeds on each setup and compare
   the spread with the 2-point gap. On a 1,000-image validation set a 2-point gap is close to sampling noise.

Bugs: 2 and 3. Real differences: 1, 4, 5 (1 is a real difference that makes the experiment unfair).

**Weak answer:** "GPUs are less accurate than CPUs" or "large batches generalize worse." Each may contribute, but neither is
checked, the evaluation bugs are not ruled out first, and "same epochs, 16 times fewer steps" (the likeliest cause) is
missed.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Fewer optimizer steps at larger batch size, with how to compare fairly | 2 |
| Evaluation depending on batch size (averaging, mode), with the "evaluate one saved model twice" test | 3 |
| Precision / nondeterminism / seed variance, with repeated runs to measure noise | 2 |
| Separates bugs from real differences | 1 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: batching and averaging → this lesson's
worked examples; splits and stratification → B1.1; train and eval mode → this lesson and C3.5; batch size and learning
rate → C3.1, C3.2; reproducibility → C2.3.
