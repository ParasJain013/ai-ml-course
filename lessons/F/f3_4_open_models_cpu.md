# F3.4 Running open models with Hugging Face `transformers` on CPU

**Core** · Part F, week F3 (course week 23) · ~2 h · Lab:
[`labs/F/f3_4_open_models_cpu.py`](../../labs/F/f3_4_open_models_cpu.py)

## Why it matters

Until now every model in Part F was one you built. In a job you will more often download one: an open-weights model
from the Hugging Face Hub, run as a free fallback, an offline evaluator, a private on-premises model, or the starting
point for fine-tuning (F3.1, J1.3). You need to load it with the right tokenizer and dtype, estimate its memory before
you run out of it, generate with settings you chose rather than defaults you never saw, and feed an instruct model
the exact chat format it was trained on. **Quantization** decides whether a model fits on the machine at all. Each of
these can fail silently: the model loads and answers, just worse than it should.

## Prerequisite check

- Can you count the parameters of a transformer block from $d_{\text{model}}$ and the MLP width? If not, revisit
  [F1.4](f1_4_small_gpt.md).
- Can you explain greedy decoding, temperature, top-p and the KV cache, and the formula for the cache's size? If not,
  revisit [F2.4](f2_4_decoding.md).
- Do you know what fp32, fp16 and bf16 are and how many bytes each takes? If not, revisit
  [C4.2](../C/c4_2_mixed_precision.md).
- Do you know what special tokens are for? If not, revisit [E1.1](../E/e1_1_text_preprocessing.md).
- Do you know why you pin versions and seeds to reproduce a result? If not, revisit
  [C2.3](../C/c2_3_saving_reproducibility_devices.md).

## Intuition

**A checkpoint is three things.** A `config.json` that describes the architecture (layers, widths, heads, vocabulary
size), a tokenizer (vocabulary, merges, special tokens and often a chat template), and the weights (a
`model.safetensors` file of named tensors). `AutoModelForCausalLM.from_pretrained` reads the config, builds the same
kind of module tree you wrote in F1.4, and copies the tensors into it. Nothing about the model is hidden: the lab
recomputes its parameter count from the config by hand.

**Generating is the F2.4 loop.** `model.generate()` runs a prefill pass over the prompt, then one decode step per new
token with the KV cache, applying temperature, top-k and top-p if you sample. The lab checks that our own greedy loop
gives the same token ids as `generate()`.

**Base and instruct models share an architecture, not behaviour.** SmolLM2-135M (the **base model**) was pretrained to
continue text. SmolLM2-135M-Instruct has the same shapes but different weights. It was post-trained (F3.1, F3.2) to
answer a user and then stop. It learned that on text in one exact format, its **chat template**. Fed the template, it
answers and emits its end-of-turn token. Fed plain text, it behaves more like a base model again.

**Quantization stores each weight with fewer bits.** A float32 weight takes 32 bits. Quantization keeps a scale per
row, or per group of weights, and stores each weight as a small integer on a grid of evenly spaced levels between
$-\max$ and $+\max$. With 8 bits there are 255 levels and the rounding error is tiny. With 4 bits there are only 15,
and one large weight (an **outlier**) stretches the grid so far that the small weights round to zero. Smaller groups
contain fewer outliers, at the cost of storing more scales. The same problem is worse for **activations**, the values
flowing between layers: a few channels are much larger than the rest (Dettmers et al., 2022).

> **Bridge:** a model checkpoint is a large immutable artifact you pin by revision, like a Docker image pinned by
> digest rather than by `:latest`. `from_pretrained(name, revision="93efa2f…")` is `image@sha256:…`.
> **Where it breaks:** pinning the image pins a program; the same weights can still give different outputs under a
> different dtype, a different decoding setting, a different library version, or a different chat template. To
> reproduce an output you must pin all of those too.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $N$ | number of parameters | integer |
| $b$ | bytes per parameter (fp32 4, bf16 2, int8 1, 4-bit 0.5) | scalar |
| $V$, $d$, $L$ | vocabulary size, model width $d_{\text{model}}$, number of layers | integers |
| $n_h$, $g$, $d_k$ | query heads, key/value heads, head size | integers |
| $d_{\text{ff}}$ | width of the MLP's hidden layer | integer |
| $\mathbf{W}$ | one weight matrix of a linear layer | `(out, in)` |
| $\mathbf{w}$ | one row of $\mathbf{W}$, or one group of $G$ weights in it | `(in,)` or `(G,)` |
| $q_{\max}$ | largest integer level: 127 for int8, 7 for signed 4-bit | integer |
| $s$ | scale of a row or group | scalar |
| $q_j$ | stored integer for weight $w_j$ | integer in $[-q_{\max}, q_{\max}]$ |
| $\hat w_j$ | dequantized weight, $q_j s$ | scalar |

**Memory.** Weights take $N \times b$ bytes. Training needs more (F3.1); inference adds the KV cache (F2.4) and
activations, which are small for one short prompt.

**Parameter count of a Llama-style block** (SmolLM2 is one: RMSNorm, grouped-query attention, a SwiGLU MLP, no
biases). Queries and the output projection are `(d, n_h d_k)`. Keys and values are `(d, g d_k)` each, because only $g$
key/value heads exist (F2.5). The SwiGLU MLP has three matrices of $d \times d_{\text{ff}}$: gate, up and down.

$$N_{\text{layer}} = \underbrace{d \cdot n_h d_k + 2\,d \cdot g\,d_k + n_h d_k \cdot d}_{\text{attention}} +
\underbrace{3\,d\,d_{\text{ff}}}_{\text{MLP}} + \underbrace{2d}_{\text{norms}},\qquad
N = Vd + L\,N_{\text{layer}} + d\ (+\,Vd \text{ if the head is not tied}).$$

**Absmax quantization** of one row or group $\mathbf{w}$:

$$s = \frac{\max_j |w_j|}{q_{\max}},\qquad q_j = \operatorname{clamp}\!\big(\operatorname{round}(w_j / s),\,-q_{\max},\,q_{\max}\big),\qquad \hat w_j = q_j\, s.$$

The largest weight maps exactly to $\pm q_{\max}$. Every other weight is rounded to the nearest level, so its error is
at most half a step: $|\hat w_j - w_j| \le s/2$. The step $s$ is the largest weight divided by 127 (int8) or by 7
(4-bit), so 4-bit steps are 18 times coarser. One outlier makes $s$ large for the whole row, which is why
**group-wise quantization** gives every $G$ consecutive weights their own scale. The cost is the scales. With
$G = 32$ and a 16-bit scale, each weight costs $4 + 16/32 = 4.5$ bits.

**Activations** are quantized on the fly, once per forward pass, usually per tensor and **asymmetrically**: with
$x_{\min}, x_{\max}$ of the tensor, $s = (x_{\max} - x_{\min})/255$ and a **zero point** $z = \operatorname{round}(-x_{\min}/s)$,
so that the integer $z$ stands for 0.0. Then $q = \operatorname{clamp}(\operatorname{round}(x/s) + z,\ 0,\ 255)$ and
$\hat x = (q - z)\,s$. A single activation of 20 among values of 0.1 sets $s \approx 20/255 = 0.08$, and most values round to a handful of
levels.

**Speed.** F2.4 showed that decoding one token at a time is memory-bandwidth bound: each step reads every weight once.
Halving the bytes can therefore nearly double the speed, *if* the kernel reads the small integers and multiplies
without first expanding them back to float32. Whether it does depends on the library and the hardware.

## Worked example by hand

**Parameters of SmolLM2-135M** from its `config.json`: $V = 49{,}152$, $d = 576$, $L = 30$, $n_h = 9$, $g = 3$,
$d_k = 64$, $d_{\text{ff}} = 1{,}536$, head tied to the embedding.

- Embedding: $49{,}152 \times 576 = 28{,}311{,}552$.
- Attention per layer: $576 \cdot 576 + 2 \cdot 576 \cdot 192 + 576 \cdot 576 = 331{,}776 + 221{,}184 + 331{,}776 = 884{,}736$.
- MLP per layer: $3 \cdot 576 \cdot 1{,}536 = 2{,}654{,}208$. Norms: $2 \cdot 576 = 1{,}152$. Layer total: $3{,}540{,}096$.
- Total: $28{,}311{,}552 + 30 \times 3{,}540{,}096 + 576 = 134{,}515{,}008$.

**Memory:** $134.5$M $\times$ 4 bytes = 538.1 MB in fp32, 269.0 MB in bf16, 134.5 MB in int8, 67.3 MB at 4 bits.

**KV cache** per token in bf16 (F2.4's formula): $2 \times 30 \times 3 \times 64 \times 2 = 23{,}040$ bytes. Grouped-query
attention (3 KV heads for 9 query heads) makes it 3 times smaller than full multi-head attention would be.

**Quantize four weights** $\mathbf{w} = [0.12, -0.50, 0.33, 0.04]$. The largest magnitude is 0.50.

- **int8:** $s = 0.50/127 = 0.003937$. Divide: $[30.48, -127, 83.82, 10.16]$, round: $[30, -127, 84, 10]$. Multiply back
  by $s$: $[0.1181, -0.5, 0.3307, 0.0394]$. The largest error is $|0.1181 - 0.12| = 0.0019$, under $s/2 = 0.00197$.
- **4-bit:** $s = 0.50/7 = 0.0714$. Divide: $[1.68, -7, 4.62, 0.56]$, round: $[2, -7, 5, 1]$. Back:
  $[0.1429, -0.5, 0.3571, 0.0714]$. The largest error is $0.0314$, 16 times worse.
- **4-bit with an outlier:** replace 0.04 by 5.0. Now $s = 5.0/7 = 0.714$, and $0.12/0.714 = 0.17$ rounds to 0,
  $0.33/0.714 = 0.46$ rounds to 0, $-0.50/0.714 = -0.7$ rounds to $-1$. The row becomes $[0, -0.714, 0, 5.0]$: every
  small weight is destroyed to represent one large one.

```text
== worked example by hand ==
embedding 49,152 x 576 = 28,311,552
per layer: attention 884,736 + MLP 2,654,208 + norms 1,152 = 3,540,096
total 28,311,552 + 30 x 3,540,096 + 576 = 134,515,008 parameters
  fp32    4 bytes/param ->   538.1 MB
  bf16    2 bytes/param ->   269.0 MB
  int8    1 bytes/param ->   134.5 MB
  4-bit 0.5 bytes/param ->    67.3 MB
KV cache per token in bf16: 2 x 30 layers x 3 KV heads x 64 x 2 bytes = 23,040 bytes
8-bit absmax: scale 0.003937, q [30, -127, 84, 10], dequantized [0.1181, -0.5, 0.3307, 0.0394], max error 0.0019
4-bit absmax: scale 0.071429, q [2, -7, 5, 1], dequantized [0.1429, -0.5, 0.3571, 0.0714], max error 0.0314
4-bit with an outlier 5.0: scale 0.7143, q [0, -1, 0, 7] -> the small weights collapse to [0.0, -0.7143, 0.0, 5.0]
```

## Key plot

![Left: bars of weight memory for fp32 (538 MB), bf16 (269), int8 per-row (164), 4-bit per-row (110) and 4-bit in groups of 32 (116), with a perplexity line that stays at 25 for fp32, bf16 and int8, jumps to 48 for 4-bit per-row and comes back to 31 with groups. Right: tokens per second at batch 1, roughly 20 for fp32 and bf16 and 15 for PyTorch's dynamic int8](img/f3_4_quantization.png)

Left: int8 costs almost nothing in quality; 4-bit with one scale per row nearly doubles perplexity, and groups of 32
weights recover most of it for 6 MB more. Right: on this laptop's CPU, the smaller formats were not faster (timings vary
by machine and run).

## From scratch in PyTorch

**Our F2.4 decoding loop drives a Hugging Face model.** The model returns `logits` and `past_key_values` (its KV
cache). We feed the prompt once, then one token at a time with the cache:

```python
out = model(input_ids=ids, use_cache=True)                         # prefill
for _ in range(n_new):
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)               # (1, 1) greedy
    seq = torch.cat([seq, nxt], dim=1)
    out = model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)   # decode
```

```text
== generate() with explicit settings = our F2.4 loop ==
base, greedy: ' red, yellow, and blue. |  | The three primary colours are red, yellow, and blue. |  | The three primary co...'
token ids identical to generate(do_sample=False): True
base, T 0.7, top-p 0.9, seed 0: ' red, blue, and green. The colours can be used to make all sorts of things, from the colour of a particular...'
```

(Line breaks are shown as `|`.) The base model answers, then loops, exactly the greedy behaviour of F2.4. Sampling
breaks the loop and gets a fact wrong (green is a primary colour of light, not of paint). The lab passes `top_k=0`
because Hugging Face otherwise applies a default top-k of 50 when sampling (VERIFY (as of 2026-12)).

**Weight quantization from scratch.** One function quantizes and immediately dequantizes a weight matrix, per row or
per group. The model keeps running in float32, but its weights now hold only the values a real int8 or 4-bit format
could store. This is called *fake quantization*; it measures the quality loss without writing special kernels:

```python
def quantize_absmax(W, qmax, group):                       # W (out, in)
    Wg = W.reshape(rows, cols // group, group) if group else W.reshape(rows, 1, cols)   # (out, n_groups, G)
    scale = Wg.abs().amax(dim=-1, keepdim=True) / qmax      # (out, n_groups, 1)
    q = torch.clamp(torch.round(Wg / scale), -qmax, qmax)
    return (q * scale).reshape(rows, cols)
```

It is applied to the 210 linear layers inside the 30 blocks (79% of the parameters). The embedding, which is also the
output head, stays at higher precision, as most real schemes do. Quality is measured three ways: the perplexity of a
132-token paragraph the lab wrote, how often the argmax next token agrees with fp32, and whether the greedy answers to
the five prompts are unchanged:

```text
== from scratch: int8 and 4-bit weight quantization ==
210 Linear layers in the blocks hold 106,168,320 of 134,515,008 parameters; embeddings and norms (28,346,688) stay in bf16
132 tokens of held-out text; top-1 = argmax next token agrees with fp32
fp32                 NLL 3.2327 nats/token  perplexity  25.35  top-1 agree 1.000  weights  538.1 MB
bf16                 NLL 3.2342 nats/token  perplexity  25.39  top-1 agree 1.000  weights  269.0 MB
int8 per-row         NLL 3.2288 nats/token  perplexity  25.25  top-1 agree 0.977  weights  163.5 MB
4-bit per-row        NLL 3.8778 nats/token  perplexity  48.32  top-1 agree 0.550  weights  110.4 MB
4-bit groups of 32   NLL 3.4191 nats/token  perplexity  30.54  top-1 agree 0.756  weights  116.4 MB
int8 per-row: greedy answers identical to fp32 on 2/5 prompts; prompt 4 -> 'A hash table is a data structure that stores key-value pairs in a way that allows fast ...'
4-bit groups of 32: greedy answers identical to fp32 on 1/5 prompts; prompt 4 -> 'A hash table is a data structure that stores elements in a linear manner, using a hash ...'
4-bit per-row: greedy answers identical to fp32 on 0/5 prompts; prompt 4 -> 'A hash table is a data structure designed to store key-value pairs in a way that is fas...'
input to layer 20's down_proj: max |x| 19.8, 99.9th percentile 2.87, median 0.099 -> a per-tensor scale is set by outliers
fp32 weights, 8-bit per-tensor ACTIVATIONS: NLL 3.6603  perplexity  38.87  top-1 agree 0.649
```

How to read it:

- **bf16 and int8 per-row are free** on this text: perplexity 25.4 and 25.3 against 25.35. The int8 number is slightly
  *lower* than fp32. That is noise on 132 tokens, not an improvement.
- **Small changes still flip greedy outputs.** int8 agrees with fp32 on 97.7% of next-token argmaxes, yet only 2 of
  the 5 greedy answers are identical. One flipped token early in an answer changes everything after it. "The outputs
  changed" is therefore a weak test of a quantized model. Measure perplexity or task accuracy instead.
- **4-bit per row is not acceptable** (perplexity 48), while **4-bit in groups of 32** is usable (30.5) for 6 MB more:
  the outlier effect from the worked example, at scale.
- **Activations are harder than weights.** The input to one MLP projection has a maximum of 19.8 while its median is
  0.1. Quantizing every layer's input to 8 bits per tensor, with float32 weights, raises perplexity from 25 to 39:
  worse than 4-bit weights in groups. This is why most CPU and GPU schemes for LLMs quantize the weights only, or treat
  the outlier channels separately (Dettmers et al., 2022).

The memory column counts what a real format would store: int8 or 4-bit codes for the block weights, one fp32 scale per
row or group, and the embedding in bf16. Our fake-quantized models still hold float32 tensors; exercise 2 packs real
4-bit codes.

## With Hugging Face and PyTorch

**Loading.** Pin the revision, and ask for the dtype you want:

```python
tok = AutoTokenizer.from_pretrained(INSTRUCT, revision=REV)
model = AutoModelForCausalLM.from_pretrained(INSTRUCT, revision=REV, dtype=torch.float32).eval()
```

```text
== loading: parameters, dtype and memory ==
no dtype given -> torch.bfloat16 (transformers 5 keeps the checkpoint's dtype; VERIFY (as of 2026-12))
HuggingFaceTB/SmolLM2-135M-Instruct: 134,515,008 parameters (by hand: 134,515,008), dtype torch.float32
weights: 134,515,008 x 4 bytes = 538.1 MB; get_memory_footprint() = 538.1 MB
tied head: lm_head.weight is embed_tokens.weight -> True
vocabulary 49,152; eos '<|im_end|>' = id 2; generation_config: {'pad_token_id': 2, 'bos_token_id': 1, 'eos_token_id': 2, '_from_model_config': True, 'transformers_version': '5.20.0'}
```

- **The dtype default changed between library versions.** Older `transformers` loaded float32 unless told otherwise;
  version 5 keeps the dtype stored in the checkpoint, here bf16 (VERIFY (as of 2026-12)). Always pass `dtype`
  explicitly. The lab uses float32 for training and for exact comparisons; bf16 halves memory, and its perplexity
  above is 25.39 against 25.35.
- **The count matches the hand calculation.** The output head shares its tensor with the embedding (weight tying,
  F1.4), so it is counted once.
- **`generation_config` holds defaults** shipped with the checkpoint. Here it only sets token ids. Other models ship
  a temperature or top-p in it, which `generate()` then uses silently. Pass every decoding argument yourself.

**The chat template.** The instruct tokenizer carries a Jinja template that turns a list of messages into one string.
SmolLM2 uses the ChatML format:

```text
== the chat template ==
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is 2 + 2?<|im_end|>
<|im_start|>assistant
4.<|im_end|>
<|im_start|>user
And times 3?<|im_end|>
<|im_start|>assistant
(end of string)
without a system message: 'You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>'  <- a default system prompt is inserted
special tokens: ['<|im_start|>', '<|im_end|>'] = ids [1, 2]; '<|im_start|>' encodes to [1] (one token, not 12 characters)
base tokenizer has a chat template: False
```

Three things to notice:

- `add_generation_prompt=True` appends `<|im_start|>assistant\n`, so the model's next token is the start of its answer.
- With no system message, this template inserts a default one. The template is code, and it can add text you did not
  write.
- `<|im_start|>` is one special token (id 1), not 12 characters. If special tokens are split into ordinary text, or a
  different model's template is used, the model sees a format it never trained on.

**Base against instruct** on five prompts, greedy, 40 new tokens. The base model gets the plain prompt; the instruct
model gets its template. Both run as one batch with **left padding**, so every prompt ends at the last position and
generation continues from there:

```text
== base vs instruct on five prompts (greedy, 40 new tokens) ==
PROMPT   Give three tips for staying focused while studying.
  base     ' |  | The first tip is to keep a notebook handy. This will help you keep track of what you are studying and...'
  instruct '1. Create a conducive study environment: Ensure your study space is quiet, comfortable, and free from distr...'
PROMPT   What is the capital of Australia?
  base     ' |  | The capital of Australia is Canberra. |  | What is the capital of New Zealand? |  | New Zealand is th...'
  instruct 'The capital of Australia is Canberra.'
PROMPT   Write a haiku about autumn.
  base     ' |  | A haiku is a short poem that consists of just three lines. The first line is called the “zenzen” and ...'
  instruct "In autumn's gentle hue, | A world of beauty unfolds, | The leaves dance, a symphony of life. |  | This haik..."
PROMPT   Explain what a hash table is in one sentence.
  base     ' |  | A hash table is a data structure that stores data in a linear array of buckets. Each bucket is a set ...'
  instruct 'A hash table is a data structure that stores key-value pairs in a way that allows fast lookup and insertion...'
PROMPT   Translate 'good morning' into French.
  base     " |  | The French word for good morning is 'bon jour' (bon = good, jour = day). |  | The word for good night..."
  instruct '"Good morning."'
stopped at their end token within 40 tokens: instruct 3/5 (<|im_end|>), base 0/5 (<|endoftext|>)
```

The base model often knows the answer (Canberra, "bon jour") but writes it as a document would: a blank line, the
answer, then the next quiz question. The instruct model answers in the assistant's voice and stops on 3 of 5 prompts.
Post-training changed the format and the stopping, not the knowledge. It is also not more accurate: the instruct
model "translates" good morning into English, and its haiku has the wrong syllable counts. Lesson F3.3 measures this
kind of failure.

**PyTorch's dynamic int8 quantization.** `torch.ao.quantization.quantize_dynamic` replaces each `nn.Linear` with an
int8 version that stores int8 weights and quantizes each input on the fly. The lab first checks that its stored weights
equal ours, then measures quality and size:

```text
== with PyTorch: quantize_dynamic (int8) ==
default (per-tensor): layer 0 q_proj scheme torch.per_tensor_affine; our int8 weights match quantize_dynamic: OK
per-channel qconfig: layer 0 q_proj scheme torch.per_channel_affine; our int8 weights match quantize_dynamic: OK
per-tensor scale of layer 0 q_proj = absmax / 127.5 = 0.041176; median per-row scale 0.008027
default (per-tensor) NLL 4.3573 (fp32 3.2327)  perplexity  78.05  top-1 agree 0.481  greedy answers identical to fp32: 0/5
per-channel qconfig  NLL 4.1702 (fp32 3.2327)  perplexity  64.73  top-1 agree 0.473  greedy answers identical to fp32: 1/5
saved state_dict: int8 blocks + fp32 embedding 222 MB vs all fp32 538 MB
```

To match exactly, our function had to copy two details of PyTorch's observer: the scale is $\max|w|/127.5$ (the
range $-128 \dots 127$ has 255 steps; we used 127), and it multiplies by $1/s$ instead of dividing by $s$. The two
round differently on a few hundred near-ties out of 331,776 weights.

The quality is the real lesson:

- **The default is one scale per tensor.** For layer 0's query projection that scale is 0.041, five times the
  median per-row scale of 0.008. Most weights get only a few levels.
- **Per-channel weights do not fix it.** Perplexity is still 65, because the inputs are quantized too, and our
  activation experiment showed that alone costs 25 → 39. PyTorch's exact activation scheme differs from our simulation
  (VERIFY (as of 2026-12) in its documentation), so its loss is larger still.
- **It is not faster here.** Speed at batch 1 was about 19–21 tokens/s for fp32 and bf16, and 15 for dynamic int8 (the
  `~` lines vary). At 135M parameters, with batch 1, the extra quantize/dequantize work outweighs the saved memory
  reads. Do not assume that fewer bits means faster: measure on the target hardware.
- **The API is deprecated.** `torch.ao.quantization` is being replaced by the `torchao` library, and LLMs on CPU are
  usually run as 4-bit GGUF files with `llama.cpp` (optional in this course: `uv sync --group local-llm`, VERIFY
  (as of 2026-12) that Windows wheels exist). Those formats use exactly the ideas above: weights only, groups of 32,
  and a scale per group.

## In practice

- **When to use it:**
  - **An open model** when data cannot leave your machines, when API cost or rate limits rule out a hosted model,
    when you need a model you can fine-tune (J1.3), or as an offline fallback and evaluator. The trade-off is quality:
    small open models are much weaker than frontier APIs (Part I).
  - **bf16** (or fp16 on GPUs without bf16) for inference by default: half the memory, almost no loss.
  - **int8 weight-only** when memory is tight.
  - **4-bit with small groups** (GGUF Q4-style or GPTQ/AWQ on GPUs) to fit a model that otherwise would not fit at
    all; check quality on your own task first.
- **Failure modes:**
  - *No chat template, or the wrong one:* the instruct model rambles, does not stop, or ignores the system prompt. You
    notice it by printing the raw string the model receives.
  - *Silent defaults:* a dtype you did not choose, `generation_config` sampling settings, Hugging Face's top-k 50. You
    notice outputs that differ between two scripts on the same model.
  - *Unpinned revisions:* a model repository is updated and your outputs change overnight. Pin `revision=`.
  - *Batching with right padding:* new tokens are appended after the padding, and the outputs degrade. Use
    `padding_side="left"` for decoder-only generation.
  - *Quantization that looks fine on a demo:* five good answers hide a perplexity jump. Evaluate on held-out text and
    on the task itself.
  - *Out of memory:* a 7B model in fp32 needs 28 GB for the weights alone. Do the $N \times b$ arithmetic before
    downloading.
- **Defaults that work:**
  - `from_pretrained(name, revision=<commit>, dtype=torch.bfloat16)`, then `.eval()` and `torch.no_grad()`.
  - `apply_chat_template(messages, add_generation_prompt=True)`.
  - `generate(..., do_sample=False, max_new_tokens=…)` for evaluation, with `do_sample`, `temperature`, `top_p` and
    `top_k` set explicitly when sampling.
  - On a 15 GB laptop: up to about 1B parameters in bf16, or about 7B at 4 bits (VERIFY (as of 2026-12) for the
    current CPU runtimes).

## Exercises

Save your work to `my-work/F/f3_4_open_models_cpu.md` (and `.py`) and ask for a review.

1. **By hand:** A 1.1B model has $V = 32{,}000$, $d = 2{,}048$, $L = 22$, $n_h = 32$ query heads and $g = 4$ key/value
   heads of $d_k = 64$, $d_{\text{ff}} = 5{,}632$, a SwiGLU MLP, two RMSNorms per layer plus a final one, and an
   output head that is **not** tied to the embedding (this is TinyLlama-1.1B's configuration; VERIFY). (a) Count its
   parameters. (b) Give the weight memory in fp32, bf16, int8, and 4-bit with one fp16 scale per group of 32. (c) Give
   its KV cache per token and for a 2,048-token context in bf16. (d) Quantize the row $[0.8, -0.1, 0.05, -2.4]$ to
   4 bits with absmax, first with one scale for the row, then with groups of 2. Give the dequantized values and the
   largest error in each case.
2. **Code:** (a) Real 4-bit storage: write `pack_int4(q)` that stores two 4-bit integers in each `uint8` byte, and
   `unpack_int4`. Check the round trip on a quantized layer of SmolLM2 and report the real number of bytes for the
   codes and the scales. (b) Sweep the group size (8, 16, 32, 64, 128, a whole row) for 4-bit weight quantization of
   SmolLM2-135M-Instruct. For each, record the bits per weight including the fp16 scales and the perplexity on the
   lab's held-out text. Plot perplexity against bits per weight and say which group size you would choose and why.
3. **Think:** Your team runs an open model in a nightly batch job that classifies support tickets. Last week the
   predictions changed for 8% of tickets with no code change of yours. List every reason this can happen, from the
   model repository to the hardware. Then write the checklist of what you will pin, and the automated test you will
   add, so that the next change is caught before it reaches production.

## Takeaways

1. A checkpoint is a config, a tokenizer and named weight tensors. You can count its parameters by hand from the
   config (134,515,008 for SmolLM2-135M), and its memory is parameters × bytes per parameter.
2. `generate()` is the F2.4 loop with a KV cache: our greedy loop reproduced it token for token. Pass every decoding
   argument and the dtype explicitly, because checkpoints and library versions carry defaults.
3. An instruct model shares the base model's architecture and most of its knowledge. What differs is that it answers
   in its chat template's format and stops at its end-of-turn token, so the template is part of the model's input
   contract.
4. Absmax quantization stores integers plus scales. int8 per row was free; 4-bit needed groups of 32 to stay usable,
   because one outlier sets the scale for everything that shares it. Activations have larger outliers than weights,
   which is why weight-only schemes dominate.
5. Fewer bits saves memory, but speed depends on the kernels: here PyTorch's dynamic int8 was slower than fp32 and
   much worse in quality. Measure quality and speed on the target hardware and task.

**What builds on this:** [F3.1](f3_1_instruction_tuning.md) (fine-tuning the base model you loaded here);
[F3.3](f3_3_safety_alignment.md) (red-teaming the instruct model); [I1.1](../I/i1_1_llm_apis.md) (chat messages and
decoding settings behind every API); [J1.3](../J/j1_3_lora_qlora.md) (QLoRA: fine-tuning on top of 4-bit weights);
[J2.1](../J/j2_1_model_serving.md) (serving open models, quantized formats and batching).

**References:** T. Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", NeurIPS 2022,
arXiv:2208.07339 (activation outliers; VERIFY link). E. Frantar et al., "GPTQ: Accurate Post-Training Quantization for
Generative Pre-trained Transformers", ICLR 2023, arXiv:2210.17323 (VERIFY link). J. Lin et al., "AWQ: Activation-aware
Weight Quantization for LLM Compression and Acceleration", MLSys 2024, arXiv:2306.00978 (VERIFY link). L. B. Allal et
al., "SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model", 2025, arXiv:2502.02737 (VERIFY
link). Hugging Face `transformers` documentation, "Chat templates" and "Generation" (VERIFY link).
