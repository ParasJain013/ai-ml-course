# Answer key: F3.4 Running open models with Hugging Face `transformers` on CPU

Lesson: [`lessons/F/f3_4_open_models_cpu.md`](../../../lessons/F/f3_4_open_models_cpu.md)

## Exercise 1 (by hand)

**Solution.** (Numbers checked in code.)

(a) Per layer, with $d = 2{,}048$, $n_h d_k = 32 \times 64 = 2{,}048$ and $g\,d_k = 4 \times 64 = 256$:

- Attention: $q$ and $o$ are $2{,}048 \times 2{,}048 = 4{,}194{,}304$ each; $k$ and $v$ are $2{,}048 \times 256 = 524{,}288$
  each. Total $2 \times 4{,}194{,}304 + 2 \times 524{,}288 = 9{,}437{,}184$.
- MLP: $3 \times 2{,}048 \times 5{,}632 = 34{,}603{,}008$. Norms: $2 \times 2{,}048 = 4{,}096$.
- Layer: $44{,}044{,}288$; 22 layers: $968{,}974{,}336$.
- Embedding $32{,}000 \times 2{,}048 = 65{,}536{,}000$, untied head another $65{,}536{,}000$, final norm $2{,}048$.

**Total $N = 1{,}100{,}048{,}384$** (the "1.1B" in the name).

(b) fp32: $4.40$ GB ($4.10$ GiB). bf16: $2.20$ GB. int8: $1.10$ GB. 4-bit with one fp16 scale per 32 weights:
$4 + 16/32 = 4.5$ bits per weight, so $N \times 4.5 / 8 = 0.619$ GB if *every* parameter is quantized. In practice the
embedding and head often stay in higher precision: with those two in bf16 (262 MB) and the 968M block weights at 4.5
bits (545 MB), about 0.81 GB. Either answer is accepted if the assumption is stated.

(c) $2 \times L \times g \times d_k \times 2$ bytes $= 2 \times 22 \times 4 \times 64 \times 2 = 22{,}528$ bytes per token;
for 2,048 tokens, $46{,}137{,}344$ bytes $= 44.0$ MiB. With 32 KV heads (no GQA) it would be 8 times larger.

(d) $\mathbf{w} = [0.8, -0.1, 0.05, -2.4]$.

- One scale: $s = 2.4/7 = 0.3429$. $w/s = [2.33, -0.29, 0.15, -7]$, codes $[2, 0, 0, -7]$, dequantized
  $[0.6857, 0, 0, -2.4]$. Largest error $|0.6857 - 0.8| = 0.114$; the two small weights become 0.
- Groups of 2: group 1 $[0.8, -0.1]$: $s = 0.8/7 = 0.1143$, codes $[7, -1]$, values $[0.8, -0.1143]$, error 0.014.
  Group 2 $[0.05, -2.4]$: $s = 0.3429$, codes $[0, -7]$, values $[0, -2.4]$, error 0.05.

Grouping fixed the group *without* the outlier; the small weight that shares a group with the outlier still rounds to
zero. Smaller groups reduce how many weights each outlier can damage; they do not remove the damage.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Attention with 4 KV heads (not 32), SwiGLU's 3 matrices, untied head counted, correct total | 5 |
| (b) Four memory figures; 4-bit includes the scale overhead and states what is quantized | 3 |
| (c) Per-token and 2,048-token cache with $g = 4$, both factors of 2 explained | 2 |
| (d) Both quantizations with codes, values and errors, plus the observation about the outlier's group | 4 |

**Likely mistakes:**

- (a) Using $4d^2$ for attention (assumes $g = n_h$), forgetting the untied head (counts 1.03B), or using a 2-matrix
  MLP ($2 d\,d_{\text{ff}}$, the GPT-2 shape).
- (b) Mixing GB and GiB; forgetting the scales (0.55 GB instead of 0.62 GB).
- (c) Using 32 heads (8× too big) or forgetting the K-and-V factor of 2.
- (d) Using 8 or 15 as $q_{\max}$, or rounding $0.15$ up to 1.

## Exercise 2 (code)

**Solution:** [`f3_4_open_models_cpu_ex2.py`](f3_4_open_models_cpu_ex2.py). Real output:

```text
== (a) packing 4-bit codes into bytes ==
layer 0 q_proj (576, 576): codes (576, 576) int8 -> packed (576, 288) uint8; round trip exact: True
bytes: codes 165,888 + fp16 scales 20,736 = 186,624 vs fp32 1,327,104 (7.1x smaller); bits/weight 4.50
max |dequantized - W| = 0.3516; max scale/2 = 0.3750

== (b) 4-bit group size against perplexity ==
group    8: 6.000 bits/weight, perplexity  25.39
group   16: 5.000 bits/weight, perplexity  25.92
group   32: 4.500 bits/weight, perplexity  30.19
group   64: 4.250 bits/weight, perplexity  29.54
group  192: 4.083 bits/weight, perplexity  39.01
group  row: 4.023 bits/weight, perplexity  47.92
fp32 reference: perplexity 25.35
```

(a) The key lines of the packing:

```python
u = (q.to(torch.int16) & 0xF).to(torch.uint8)      # 4-bit two's complement: -1 -> 0b1111
packed = u[..., 0::2] | (u[..., 1::2] << 4)         # even index in the low nibble, odd in the high
both = torch.stack([packed & 0xF, packed >> 4], -1).flatten(-2)
codes = torch.where(both > 7, both - 16, both)      # sign-extend
```

The check that matters is the exact round trip, `torch.equal(unpack(pack(q)), q)`, on real weights and on the
extreme codes $-7$ and $7$. The real storage is 4.5 bits per weight: 7.1 times smaller than fp32, not 8 times,
because of the scales. The largest error is below half the largest scale, as the math predicts.

(b) Quality degrades smoothly down to groups of 64, then falls off a cliff: groups of 192 and whole rows (perplexity
39 and 48) let one outlier set the scale for too many weights. A strong answer:

- **Chooses 32 or 64** (4.25–4.5 bits), the range real 4-bit formats use, or 16 if quality matters more than 0.5 bit
  per weight. It justifies the choice by the shape of the curve, not by one point.
- **Notes that groups of 64 scoring slightly better than 32** (29.5 against 30.2) is noise. One 132-token paragraph
  cannot separate them; a real choice needs thousands of tokens or a task metric.
- **Notes the dependence on divisibility**: the group must divide every layer's input width (576 and 1,536 here), so
  128 is impossible for this model. Real formats pad or use block layouts.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Packing and unpacking correct for negative codes (sign extension), exact round trip asserted | 4 |
| (a) Real byte count including scales; bits per weight stated | 2 |
| (b) Sweep over at least 5 group sizes, with bits per weight including scales | 3 |
| (b) Plot with labelled axes and a takeaway title | 2 |
| (b) A justified choice that treats the small differences as noise | 3 |

**Likely mistakes:**

- Packing without masking to 4 bits first (`q & 0xF`). Negative int8 values have all high bits set, so `|` corrupts the
  neighbour.
- Unpacking without sign extension: $-1$ comes back as 15.
- Counting only the codes (4.0 bits) and calling it "8× smaller".
- Reading a 0.7-point perplexity difference on 132 tokens as a real ranking.

## Exercise 3 (think)

**Strong answer:** Name the causes by layer, then make each one pinned or tested.

- **Model repository:** the weights, tokenizer, chat template or `generation_config.json` were updated, because the
  code loads `name` without `revision=`. The tokenizer and template matter as much as the weights.
- **Libraries:** a new `transformers`, `torch` or `tokenizers` version changed a default (dtype, top-k, padding side,
  the template's rendering) or a kernel.
- **Numerics and hardware:** a different dtype, CPU/GPU type, thread count or batch size changes the order of
  floating-point sums. Near-tied greedy choices then flip, and one flipped token changes the rest of the output.
  Quantization makes ties more common.
- **Inputs:** the prompt template, the system prompt, truncation, or upstream preprocessing of the tickets changed.
- **Sampling:** `do_sample=True` anywhere, or a seed not set.

Checklist: pin the model by commit hash for weights, tokenizer and config (or vendor the files into an artifact
store); pin the library versions in a lock file; set `dtype`, every decoding argument, padding side and thread count
explicitly; store the exact prompt template with the code; log the model revision and library versions with every
prediction.

The test is a **golden set**: a few hundred labelled tickets run in CI and before each deploy. It compares accuracy
with a threshold (the real goal), and the raw predictions with the last accepted run (the change detector). It fails
the deploy if agreement drops below, say, 99% or accuracy drops by more than its confidence interval (A6.2), and shows
the changed examples to a human. Exact equality of outputs is the wrong test across hardware changes. Agreement plus
accuracy is the right one.

**Weak answer:** "Set `temperature=0` and a random seed so the model is deterministic."

It is weak because it addresses only sampling. Greedy decoding was probably already in use, and the likely causes are
an unpinned revision, a library default or a hardware/numerics change. It also proposes no test, so the next change
would again reach production unnoticed.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Causes cover the repository (weights, tokenizer, template, generation config) | 2 |
| Causes cover library versions and defaults | 2 |
| Causes cover numerics and hardware (dtype, batch, threads, near-ties) | 2 |
| A pinning checklist that includes `revision=` and explicit decoding settings | 2 |
| A golden-set test with a sensible pass criterion, not exact-match only | 2 |

## Scoring

Total 38 pts. Pass ≥ 70% (27 pts). Topic ids to revisit for each lost criterion: parameter and cache counting → F1.4,
F2.4, F2.5; quantization arithmetic and outliers → F3.4; noise in small evaluations → A6.2; pinning and
reproducibility → C2.3.
