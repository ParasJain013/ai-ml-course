# Answer key: C3.5 Regularization: dropout, weight decay, early stopping

Lesson: [`lessons/C/c3_5_regularization.md`](../../../lessons/C/c3_5_regularization.md)

## Exercise 1 (by hand)

**Solution (a).** $1/(1 - p) = 1/0.8 = 1.25$. Output $= (5, 0, 10, 2.5) \odot (1, 1, 0, 1) \times 1.25 = (6.25, 0, 0, 3.125)$. Unit 3 ($a = 10$) over masks: it is $12.5$ with
probability $0.8$ and $0$ with probability $0.2$, so $\mathbb{E} = 0.8 \times 12.5 = 10$ and $\operatorname{Var} = a^2p/(1 - p) = 100 \times 0.2/0.8 = 25$ (check: $\mathbb{E}[\tilde{a}^2] = 0.8 \times 156.25 = 125$, minus
$10^2$ is 25). Without the scaling and without a test-time correction, training sees an expected input of $(1 - p)a = 0.8a$ and
evaluation sees $a$: the next layer receives inputs 1.25 times larger at evaluation than anything it was trained on, which
shifts every pre-activation and usually hurts accuracy, worse with more dropout layers stacked.

**(b)** SGD: shrink factor $1 - \eta\lambda = 1 - 0.01 \times 5 \times 10^{-4} = 1 - 5 \times 10^{-6} = 0.999995$. Halving needs $(1 - 5 \times 10^{-6})^t = 0.5$, so $t = \ln 0.5/\ln(1 - 5 \times 10^{-6}) \approx 0.6931/(5 \times 10^{-6})
= 138{,}629$ steps (about 280 epochs of 500 batches). AdamW: $1 - 10^{-3} \times 0.1 = 0.9999$; $t \approx 0.6931/10^{-4} = 6{,}931$ steps. The two classic settings differ by a
factor of 20 in decay speed although both "look small".

**(c)** (i) No margin: improvements at epochs 1, 2, 3, 4 (0.715 < 0.72), 5, then 6 is worse (wait 1), 7 improves (0.69), 8, 9, 10 are worse
(wait 1, 2, 3): **stop after epoch 10, restore epoch 7** (0.69). (ii) `min_delta = 0.01`: epoch 4 (0.715) is not below $0.72 - 0.01 = 0.71$, so wait 1;
epoch 5 (0.70 < 0.71) improves, wait 0; epoch 6 (0.705) wait 1; epoch 7 (0.69) is not *strictly* below $0.70 - 0.01 = 0.69$, so wait 2; epoch 8 wait 3:
**stop after epoch 8, restore epoch 5** (0.70), even though epoch 7 had a lower loss. A margin trades sensitivity to noise
for missing small real improvements, and it means "restored" is not always "lowest seen".

```text
== EarlyStopping on exercise 1(c) ==
min_delta 0.0: stop after epoch 10, restore epoch 7 (val loss 0.69)
min_delta 0.01: stop after epoch 8, restore epoch 5 (val loss 0.7)
(0.70 - 0.01 in float64 is 0.69; 0.69 < that: False)
```

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Output (6.25, 0, 0, 3.125) | 1 |
| (a) Expectation 10 and variance 25 | 2 |
| (a) Factor 1.25 between evaluation and training without scaling | 1 |
| (b) Both shrink factors and both halving times | 3 |
| (c) (i) stop 10, restore 7 | 1 |
| (c) (ii) stop 8, restore 5, with the strict-inequality reasoning | 2 |

**Likely mistakes:**

- Scaling by $1/p$ instead of $1/(1 - p)$ (confusing the drop probability with the keep probability; some older code and
  papers use $p$ for *keep*).
- In (b), using $\lambda$ alone as the per-step shrink, or forgetting that the factor is $\eta\lambda$, which makes the two settings look 200
  times apart instead of 20.
- In (c)(ii), counting epoch 7 as an improvement (0.69 is equal to, not below, $0.70 - 0.01$), or restarting the patience
  counter on any decrease rather than on an improvement over the *best*.

## Exercise 2 (code)

**Solution:** [`c3_5_regularization_ex2.py`](c3_5_regularization_ex2.py). The class:

```python
class EarlyStopping:
    def step(self, val_loss, model=None) -> bool:
        self.epoch += 1
        if val_loss < self.best - self.min_delta:
            self.best, self.best_epoch, self.wait = val_loss, self.epoch, 0
            if model is not None:
                self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.wait += 1
        return self.wait >= self.patience
```

`copy.deepcopy` matters: `state_dict()` returns references to the live parameter tensors, so storing it without copying keeps
"the best weights" pointing at weights that keep training. Monte Carlo dropout: keep the model in train mode (this
model has no BatchNorm, so that only switches dropout on), run 30 passes under `no_grad`, average the softmax
probabilities (not the logits).

```text
== Monte Carlo dropout ==
eval mode (dropout off)  val loss 0.8233  val acc 0.7940
MC dropout, 30 passes    val loss 0.6715  val acc 0.7920
spread (std of the predicted class's probability over 30 passes): correct mean 0.0906, wrong mean 0.2123
AUROC of spread for flagging wrong predictions: 0.7973 (0.5 = useless)
for comparison, AUROC of (1 - max probability): 0.8253
```

Reading it: averaging 30 thinned networks improves the validation loss (0.82 → 0.67) at the same accuracy: the average is
less overconfident. The spread is more than twice as large on the images the model gets wrong, so it carries real
information about errors (AUROC 0.80), but here it is no better than the simpler signal "1 − top probability" (0.83). MC
dropout costs 30 forward passes per prediction; it earns its keep when calibrated probabilities (B4.1) matter and a cheaper
fix, such as temperature scaling (dividing the logits by one constant fitted on the validation set), is not enough. The eval-mode numbers differ slightly from the lab's
(0.8233 versus 0.8107) because the lab's evaluation `DataLoader`s draw from the global random generator every epoch (C2.2),
which changes the later dropout masks: the same seed with different code is a different run.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| `EarlyStopping` correct, with `min_delta` as a strict improvement over the best | 3 |
| Best weights deep-copied (not a reference) and restorable | 2 |
| Tested against exercise 1(c), both cases | 2 |
| MC dropout with dropout on, probabilities averaged over passes | 3 |
| Compared with eval mode (loss and accuracy) and spread analysed for wrong versus correct | 2 |
| Readable, typed, shapes stated | 2 |

**Likely mistakes:**

- `self.best_state = model.state_dict()` without a copy: the "restored" model is just the last one.
- Averaging logits or argmax votes instead of probabilities (averaging logits of thinned networks is a different,
  sharper estimate).
- Calling `model.train()` on a model with BatchNorm for MC dropout: that also switches BatchNorm to batch statistics.
  Set only the dropout modules to train mode in that case.
- Reading the higher spread on errors as "MC dropout detects errors well" without comparing it with a baseline.

## Exercise 3 (think)

**Strong answer:** The test set has been used three times to make decisions: to pick the stopping epoch, the dropout rate
and the weight decay. Each decision picks the option that happened to score best *on these 2,000 images*, so the reported
91.0% includes that luck and is biased **upwards**: it is a validation score, not a test score. How much: the standard error
of an accuracy of 91% on 2,000 images is $\sqrt{0.91 \times 0.09/2000} \approx 0.64$ points; choosing the best of many correlated configurations and
epochs can easily inflate the result by one or two standard errors, so 1–2 points is a realistic order of magnitude, more
if many configurations were tried. The number cannot be corrected after the fact; it has to be re-measured on data that
played no part in any choice.

Restructure: split off a validation set from the training data (or use k-fold cross-validation on the training data,
B4.3) for early stopping and all tuning; keep a test set that is touched once, at the end, with the final configuration.
If the test set has already been used, collect or set aside fresh data for the final estimate. Report the test accuracy
with a confidence interval (A6.2) rather than a single number. Make sure the split matches production: if production
data come from later dates or other users, split by time or by user, not at random (B1.4).

After deployment: monitor the input distribution (drift in pixel statistics or class mix, J2.2), the distribution of the
model's confidence, and, as soon as labels arrive, accuracy on a labelled sample of production traffic, compared with the
test estimate and its interval.

**Weak answer:** "Early stopping is a standard technique, so using it is fine; 91% is what the model got on held-out data."
It misses that the data were not held out from the decisions, and gives no direction or size for the bias.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| The test set was used for selection, so it is a validation score | 2 |
| The bias is upwards, with a rough size (standard error, best-of-many) | 2 |
| Correct restructure: validation (or CV) for stopping and tuning, test once, fresh data if needed, CI | 2 |
| Production monitoring: drift, confidence, labelled sample against the test estimate | 2 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: dropout arithmetic → this lesson's
math; weight decay per step → C3.1; validation and test discipline → B1.1, B4.3; confidence intervals → A6.2; learning
curves → B4.5.
