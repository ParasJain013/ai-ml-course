# Answer key: J1.3 LoRA and QLoRA

Lesson: [`lessons/J/j1_3_lora_qlora.md`](../../../lessons/J/j1_3_lora_qlora.md)

## Exercise 1 (by hand)

**Solution:**

(a) Per matrix, $r(d_{\text{in}} + d_{\text{out}})$ with $r = 16$:

| matrix | shape `(d_out, d_in)` | $16 \times (d_{\text{in}} + d_{\text{out}})$ |
|---|---|---|
| `q_proj` | (2048, 2048) | $16 \times 4096 = 65{,}536$ |
| `k_proj` | (512, 2048) | $16 \times 2560 = 40{,}960$ |
| `v_proj` | (512, 2048) | $40{,}960$ |
| `o_proj` | (2048, 2048) | $65{,}536$ |
| `gate_proj` | (8192, 2048) | $16 \times 10{,}240 = 163{,}840$ |
| `up_proj` | (8192, 2048) | $163{,}840$ |
| `down_proj` | (2048, 8192) | $163{,}840$ |

(i) Attention only: $2 \times 65{,}536 + 2 \times 40{,}960 = 212{,}992$ per layer, $\times 16 = $ **3,407,872**.
(ii) All seven: $212{,}992 + 3 \times 163{,}840 = 704{,}512$ per layer, $\times 16 = $ **11,272,192**. Adapting the
MLP too more than triples the adapter, and it is still under 1% of a ~1.2B-parameter model. `k_proj` and `v_proj` are
smaller than `q_proj` because of grouped-query attention: 512 = 4 KV heads × 128 dimensions.

(b) 1.5B parameters, 20M trainable (weights + gradients + AdamW state; activations extra):

- Full: $1.5 \times 10^9 \times 16 = $ **24 GB**: it does not fit a 16 GB T4 at all.
- LoRA: $1.5 \times 10^9 \times 2 + 2 \times 10^7 \times 16 = 3.0 + 0.32 = $ **3.32 GB**.
- QLoRA: $1.5 \times 10^9 \times 4.127/8 + 0.32 = 0.774 + 0.32 = $ **1.09 GB**.

QLoRA fits a T4 with about 14 GB left for activations and the CUDA context (~0.5–1 GB). LoRA on a 16-bit base fits too
at this size (stored in fp16 on a T4, which has no bf16); QLoRA's advantage decides the matter for 7B-class models
(14 GB in 16-bit against about 3.6 GB in NF4). Then the activations, not the weights, decide the batch size and
sequence length, and gradient checkpointing trades compute for that memory.

(c) Absmax $0.12$; scaled block $(0.333, -0.083, 1, -0.5)$.

| value | uniform: $\text{round}(7x)/7 \times 0.12$ | sq. error | NF4: nearest level $\times 0.12$ | sq. error |
|---|---|---|---|---|
| 0.04 | $2/7 \to 0.0343$ | $3.27 \times 10^{-5}$ | $0.3379 \to 0.0405$ | $3.0 \times 10^{-7}$ |
| −0.01 | $-1/7 \to -0.0171$ | $5.10 \times 10^{-5}$ | $-0.0911 \to -0.0109$ | $8.6 \times 10^{-7}$ |
| 0.12 | $1 \to 0.12$ | 0 | $1 \to 0.12$ | 0 |
| −0.06 | $-4/7 \to -0.0686$ ($-3.5$ is a tie; $-3/7$ has the same error) | $7.35 \times 10^{-5}$ | $-0.5251 \to -0.0630$ | $9.05 \times 10^{-6}$ |
| **sum** | | $1.57 \times 10^{-4}$ | | $1.02 \times 10^{-5}$ |

NF4's error is about 15× smaller on this block: three of the four values are small relative to the absmax, and NF4
has its levels there. (The lab's 27–28% is an average over many blocks of Gaussian weights; one block can differ a lot
either way.) The absmax value is exact in both schemes, because it maps to ±1.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) per-matrix formula $r(d_{\text{in}} + d_{\text{out}})$ applied to the right shapes | 2 |
| (a) both totals (3,407,872 and 11,272,192) | 2 |
| (b) 24 / 3.32 / 1.09 GB (±0.05), with 16 / 2 / 0.52 bytes and 16 bytes per trainable parameter | 3 |
| (c) correct scaled block and both quantized blocks | 2 |
| (c) both errors and why NF4 wins here | 1 |

**Likely mistakes:**
- Counting LoRA parameters as $r \times d_{\text{in}} \times d_{\text{out}}$, or counting only one of $\mathbf{A}$, $\mathbf{B}$.
- Taking `k_proj` as `(2048, 2048)`: the question says grouped-query attention, so the KV projections are smaller.
- Using 4 bytes per parameter for full fine-tuning (forgetting gradients and AdamW's two moments), or charging
  gradients and optimizer state to the frozen base in LoRA.
- Putting QLoRA at exactly 0.5 bytes per parameter: the scales cost extra (4.5 bits without double quantization).
- Dividing by the block's mean or sum instead of its absmax, or forgetting to multiply back by the absmax.

## Exercise 2 (code)

**Solution:** [`j1_3_lora_qlora_ex2.py`](j1_3_lora_qlora_ex2.py). It runs the lab's part 1 (silenced) to get the data,
the pretrained model, the full fine-tune's $\Delta\mathbf{W}$ and the trained $r = 8$ LoRA model, then does (a)–(c).

```text
lab part 1 reproduced: LoRA r = 8 on attention, code loss 2.6913, full fine-tune 2.3608

(a) attention + MLP targets
wrapped 16 layers; trainable 32,768, formula 32,768 (per block: qkv 8x(64+192)=2048, proj 8x(64+64)=1024, mlp.0 8x(64+256)=2560, mlp.2 8x(256+64)=2560)
code loss: attention only 2.6828, attention + MLP 2.6262; Shakespeare 2.8175 vs 2.8569

(b) random B at initialization
before training: base code 4.6218 / Shakespeare 2.3828; random-B model code 4.5886 / Shakespeare 2.3903
after 150 steps: random B code 2.6679 / Shakespeare 2.8148; zero B (same seed) code 2.6828 / Shakespeare 2.8175

(c) top singular vectors: LoRA update vs full fine-tune change, blocks.1.attn.qkv
rank of the LoRA update: 8 (at most r = 8)
  direction 1: |cos| left 0.554, right 0.318
  direction 2: |cos| left 0.101, right 0.189
  direction 3: |cos| left 0.083, right 0.253
chance level |cos| for random unit vectors: left (192 dims) ~ sqrt(2 / (pi x 192)) = 0.058, right (64 dims) ~ 0.100
top-8 subspace overlap ||U_full^T U_lora||_F^2 / 8: left 0.362 (random ~ 8/192 = 0.042), right 0.238 (random ~ 8/64 = 0.125); 1 = the same subspace
~ elapsed: 57 s
```

Reading it:

- **(a)** 16 wrapped layers (4 per block), 32,768 trainable parameters, matching the formula. Adding the MLP lowers
  the code loss from 2.6828 to 2.6262 (the attention-only run here is a fresh model with the same seed, so it differs
  slightly from the lab's 2.6913). That is about 0.06 nats per byte, the same size as going from $r = 4$ to $r = 16$
  in the sweep, for 2.7× the parameters; it also forgets slightly more Shakespeare (2.857 vs 2.818). One seed, so the
  direction is believable but the size is not precise. This mirrors the LoRA paper and QLoRA's finding that adapting
  more matrix types helps more than raising the rank (see the paper guide).
- **(b)** With random $\mathbf{B}$, the model before training is no longer the pretrained model: the Shakespeare loss
  moved from 2.3828 to 2.3903 and the code loss from 4.6218 to 4.5886 before a single step. Here the noise is small
  (scale 0.02) and the final losses are almost the same (2.668 vs 2.683: one seed, within noise). The reason for
  zero init is not that random init trains worse: it is that the step-0 model is exactly the pretrained one, so
  nothing you measured on the base model is invalidated by attaching an adapter, and a larger random $\mathbf{B}$
  would start from a damaged model.
- **(c)** The LoRA update has rank 8, as it must. Its top left singular vector has $|\cos| = 0.55$ with the full
  fine-tune's, about 10× the chance level of 0.058: LoRA finds the same dominant output direction. Lower directions
  match less one-to-one (0.10, 0.08), but the top-8 subspaces overlap 0.36 against 0.04 by chance on the output
  side, and 0.24 against 0.125 on the input side. So LoRA learns a related but not identical change: the dominant
  direction, plus others that full fine-tuning spreads differently. The LoRA paper reports the same kind of partial
  overlap between ranks (its Section 7).

An answer that matches singular vectors $i$ to $i$ with signed cosines, and concludes "no overlap" from a negative
number, loses the (c) marks.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) 16 wrapped layers; trainable count equals the formula (32,768) | 2 |
| (a) the loss change reported against a like-for-like attention-only run, honestly if it is small | 1 |
| (b) losses before training printed and different from the base; explains why | 2 |
| (b) trained, compared with zero init; says why zero init is the default | 1 |
| (c) SVD of the LoRA update in the same layout as $\Delta\mathbf{W}$ | 1 |
| (c) absolute cosines (signs are arbitrary) compared with a chance level | 2 |
| (c) notes that directions 2, 3, … can swap order, or uses a subspace measure | 1 |

**Likely mistakes:**
- Comparing singular vectors with a signed cosine: $\mathbf{u}$ and $-\mathbf{u}$ are the same direction.
- Forgetting the $\alpha/r$ scale (harmless for directions, wrong for magnitudes), or comparing the Conv1D layout of one
  matrix with the Linear layout of the other.
- Re-seeding differently for the two runs in (a) or (b), so the difference mixes the change being tested with noise.
- Reading a 0.01–0.02 loss difference from one seed as a real effect.

## Exercise 3 (think)

**Strong answer:** compares the three designs on every axis, then chooses.

| | 200 merged models | 1 base + 200 LoRA adapters | 1 model, customer id in prompt |
|---|---|---|---|
| GPU memory | 200 × full weights (for a 7B model, 200 × 14 GB); few fit at once, the rest load on demand (cold starts of tens of seconds) | one base (14 GB) + 200 adapters of ~10–80 MB; many fit in GPU memory at once | one model |
| Latency | base latency once loaded; very slow on a cold load | a few % overhead unmerged; multi-adapter servers batch requests for different adapters together (VERIFY (as of 2026-12) current vLLM features) | base latency |
| Cost | highest | close to one model | lowest |
| Data isolation | strongest | strong: each adapter saw one customer's data, the shared base saw none | weakest: one customer's tickets can surface in another's answers (memorization); often ruled out by contract |
| Retrain one customer | retrain and redeploy one model | retrain one adapter and hot-swap it | retrain everything; every customer's behaviour can shift |
| Monitoring | per model | per adapter: quality per customer, adapter and base versions | per customer slice; regressions are coupled |

Choice: one base with per-customer adapters, each registered (J1.2: a model name per customer, an alias per
environment) with the base model revision, the data snapshot id and its eval scores. Monitor quality per customer on a
held-out set from that customer, adapter load latency and cache hit rate, and plan base-model upgrades as a project:
every adapter must be retrained or re-validated, because an adapter only fits the base it was trained on. The shared
model is acceptable only if contracts allow pooling data and the tasks are similar; even then it is better as the
*starting point* for per-customer adapters.

**Weak answer:** "Merged models, because merging gives better quality, and one model per customer keeps it simple."

**Why it is weak:** a merged model computes exactly the same function as the unmerged adapter, so there is no quality
gain; it ignores GPU memory and cold starts for 200 full copies; it says nothing about isolation, retraining or base
upgrades.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| GPU memory and latency, with orders of magnitude | 2 |
| Cost | 1 |
| Data isolation, including memorization in the shared model | 2 |
| Retraining one customer, and base-model upgrades invalidating adapters | 2 |
| Monitoring per customer | 1 |
| A clear choice with the conditions that would change it | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: parameter counts and shapes → F1.2,
F2.5; memory per parameter → C3.1, C4.2; quantization → F3.4; SVD and singular vectors → A3.2; serving many adapters
→ J2.1; registry and lineage → J1.2.
