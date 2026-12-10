# Answer key: G2.2 CLIP: contrastive image–text training and zero-shot classification

Lesson: [`lessons/G/g2_2_clip.md`](../../../lessons/G/g2_2_clip.md)

## Exercise 1 (by hand)

**Solution.**

(a) Cosine similarities (row = image, column = caption): image 1 · caption 1 $= 1 \cdot 0.6 + 0 \cdot 0.8 = 0.6$; image 1 · caption 2
$= 1$; image 2 · caption 1 $= 0.8 \cdot 0.6 + 0.6 \cdot 0.8 = 0.96$; image 2 · caption 2 $= 0.8$. Divide by $\tau = 0.5$:

$$\mathbf{S} = \begin{pmatrix} 1.2 & 2 \\ 1.92 & 1.6 \end{pmatrix}.$$

- Row 1 (target 1.2): $\log(e^{1.2} + e^{2}) - 1.2 = \log(3.3201 + 7.3891) - 1.2 = 2.3711 - 1.2 = $ **1.1711**.
- Row 2 (target 1.6): $\log(e^{1.92} + e^{1.6}) - 1.6 = \log(6.8210 + 4.9530) - 1.6 = 2.4659 - 1.6 = $ **0.8659**. Row mean **1.0185**.
- Column 1 $(1.2, 1.92)$, target 1.2: $\log(3.3201 + 6.8210) - 1.2 = $ **1.1166**.
- Column 2 $(2, 1.6)$, target 1.6: $\log(7.3891 + 4.9530) - 1.6 = $ **0.9130**. Column mean **1.0148**.
- $\mathcal{L}_{\text{CLIP}} = (1.0185 + 1.0148)/2 = $ **1.0167**, *worse* than chance ($\log 2 = 0.6931$).

Why: each image is closer to the *other* image's caption (image 1 matches caption 2 with cosine 1, its own with 0.6;
image 2 matches caption 1 with 0.96, its own with 0.8). The embeddings are confidently wrong, and a wrong answer costs
more than a uniform guess.

(b) Cosines with $\mathbf{i} = (0.6, 0.8)$: cat $0.48 + 0.48 = 0.96$; dog $0.168 + 0.768 = 0.936$; car $-0.36 + 0.64 = 0.28$.
Prediction: **cat**. Logits at $\tau = 0.1$: $(9.6, 9.36, 2.8)$; subtract the max: $(0, -0.24, -6.8)$; exponentiate:
$(1, 0.7866, 0.0011)$, sum 1.7877; probabilities **(0.559, 0.440, 0.0006)**. A cosine gap of 0.024 between cat and dog is a
coin flip even at a sharp temperature: zero-shot predictions with close cosines deserve low trust.

(c) A batch of 1,024 from 4 equally common classes holds about 256 items per class, with captions that mean the same.
The best the model can do is score all 256 same-class captions equally high, so the softmax gives the "correct" one
about $1/256$, and each cross-entropy is about $\log 256 = $ **5.55** (in both directions, so the loss is about 5.5).
Chance is $\log 1024 = 6.93$. The floor comes from false negatives, not from a bad model.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) correct $\mathbf{S}$ (cosines, then divided by $\tau$) | 2 |
| (a) both row and both column cross-entropies, and the mean of the two means | 2 |
| (a) compares with $\log 2$ and explains why it is worse than chance | 1 |
| (b) cosines, prediction, softmax at $\tau = 0.1$, comment on the close call | 3 |
| (c) $\log 256$ floor, with the false-negative reason | 2 |

**Likely mistakes:**

- Taking the softmax over the wrong axis for the columns (using row sums twice).
- Forgetting to divide by $\tau$, or multiplying by it. With $\tau = 0.5$ the logits are *twice* the cosines.
- In (b), computing the softmax on the cosines and then "dividing the probabilities by $\tau$".
- In (c), answering $\log 4$ (the number of classes) instead of the number of indistinguishable captions per class in the batch.

## Exercise 2 (code)

**Solution.** [`g2_2_clip_ex2.py`](g2_2_clip_ex2.py) retrains the lab's tiny CLIP (same data, captions, seed and 4
epochs) with the temperature frozen at three values and learned, then with the false negatives masked out of both
softmaxes (same-digit off-diagonal entries set to $-\infty$). Zero-shot accuracy uses the lab's held-out ensemble of three
prompts. Real output (run 2026-12):

```text
chance loss log 256 = 5.545; false-negative floor about log(256 / 10) = 3.243
== (a) temperature ==
fixed tau = 1.0 : last-epoch loss 4.640, zero-shot accuracy 0.9825, final 1/tau 1.0
fixed tau = 0.1 : last-epoch loss 3.310, zero-shot accuracy 0.9815, final 1/tau 10.0
fixed tau = 0.01: last-epoch loss 3.400, zero-shot accuracy 0.9605, final 1/tau 100.0
learned tau     : last-epoch loss 3.313, zero-shot accuracy 0.9815, final 1/tau 14.2
== (b) false negatives masked (learned tau) ==
masked          : last-epoch loss 0.046, zero-shot accuracy 0.9795, final 1/tau 15.5
~ elapsed: 268.9 s
```

**Reading it.**

- **(a) The loss and the accuracy disagree.** At $\tau = 1$ the loss is the worst (4.640): the logits are cosines in
  $[-1, 1]$, so even perfect embeddings give a nearly flat softmax over 256 captions and the loss cannot drop far below
  $\log 256 = 5.545$. Yet its zero-shot accuracy is the *best* of the four (0.9825). Zero-shot only needs the right
  *ranking* of 10 class prompts, and a flat softmax still pushes the right pair up and the wrong pairs down; it just
  pushes gently. The loss value mostly measures the temperature, not the embeddings.
- **Too sharp hurts.** At $\tau = 0.01$ (scale 100, CLIP's cap) accuracy drops to 0.9605. With logits 100 times the
  cosines the softmax puts almost all its weight on the single hardest negative in each row, which in this data is
  usually a *false* negative (another caption of the same digit), so the gradient is noisy and partly wrong.
- **Learned lands in between.** The learned temperature ends at $1/\tau = 14.2$, next to the fixed 0.1 (scale 10), with
  the same accuracy (0.9815); this matches the lab's run. Learning $\tau$ saves you a sweep; it does not beat a good
  fixed value.
- **(b) Masking false negatives** removes the floor: the loss falls from 3.313 to 0.046, below the $\log(256/10) = 3.243$
  floor, because the only competitors left are captions of other digits, which the model separates easily. Accuracy
  does not improve (0.9795 against 0.9815, a 4-image difference on 2,000, within noise). On a 10-class toy the false
  negatives distort the loss *number* more than the learned *ranking*; on real web data, where near-duplicate captions
  are rarer and harder to find, masking needs labels you usually do not have.
- **Caveats.** One seed, four epochs, an easy task: the differences between 0.9815 and 0.9825 are noise. The robust
  findings are the extreme $\tau = 0.01$ drop and that loss values are not comparable across temperatures or masks.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Temperature frozen correctly (`requires_grad=False` on `logit_scale`, or a constant), all other settings equal | 2 |
| (a) loss and zero-shot accuracy for all four settings | 2 |
| (a) explains why $\tau = 1$ has the worst loss but not worse accuracy (logits squeezed into $[-1, 1]$; ranking is what zero-shot needs) and the drop at $\tau = 0.01$ | 2 |
| (b) mask is same-label *and* off-diagonal, applied before both cross-entropies | 2 |
| (b) explains the lower loss (the floor is gone) and what happens to accuracy | 2 |
| Notes that the loss is not comparable across masked and unmasked runs, so accuracy is the yardstick | 1 |
| Code quality: shapes, seeds, runs end to end | 1 |

**Likely mistakes:**

- Masking the diagonal too: the positive disappears and the loss becomes `nan` or meaningless.
- Masking only the rows (image → text) and not the columns.
- Comparing losses across temperatures and concluding the lowest loss is the best model: a loss at $\tau = 1$ cannot go
  below about $\log B - 2$ even with perfect embeddings, so lower loss at small $\tau$ says nothing by itself. Compare
  zero-shot accuracy.

## Exercise 3 (think)

**Strong answer:** "Embed every photo once with the CLIP image encoder (normalized, 512 floats, about 4 GB for 2M in
float32, half that in halfvec), store the vector with the product id, the photo id and the *model id and version* in
pgvector, with an HNSW index on cosine distance (I2.2). At query time embed the text with the same model's text encoder.
Before launch, build a golden set: sample a few hundred real search queries from logs (or write them with the
merchandising team), and for each have people mark the relevant photos among the top 50 from CLIP and from the
current keyword search, pooled; measure recall@10 and precision@10 (I2.4) for both, and NDCG if order matters. Expect
failures on: attribute and relation queries ('red dress with white dots', 'without box'), negation, brand names and
model numbers (OCR-like text), very domain-specific categories, and non-English queries for an English-trained model.
Find them by slicing the golden-set metrics by query type and by reading the worst queries. Mitigate with hybrid search
(CLIP plus keyword/BM25 over titles, I2.3), filters on structured attributes, and re-ranking the top 50 with a
vision-language model for relation queries. Fine-tune (or train a probe or adapter) only if a measured slice stays bad
and I have paired data from the catalogue, such as photos with their product titles; re-embed the whole catalogue
after any model change, and A/B test before switching."
**Weak answer:** "Embed all photos with CLIP, put them in pgvector, and return the nearest photos to the query
embedding. Fine-tune CLIP on our data to make it better."
**Why the weak one fails:** no evaluation set or metric, no versioning of embeddings, no expected failure modes or
hybrid fallback, and fine-tuning proposed without a measured reason or the paired data to do it.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| What is stored (normalized vectors, ids, model version) and the index | 2 |
| Golden set from real queries, pooled relevance judgments, recall@k and precision@k | 2 |
| Named failure modes (relations, negation, text, domain, language) and how to find them | 2 |
| Mitigations (hybrid search, filters, re-ranking) and a reasoned fine-tuning trigger | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: contrastive loss, temperature and zero-shot
→ G2.2; softmax cross-entropy → C1.4; cosine similarity → A1.5; vector search and indexes → I2.1, I2.2; retrieval
metrics and golden sets → I2.4; hybrid search → I2.3.
