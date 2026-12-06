# Part F cheat sheet: Transformers & LLMs

Two pages for the whole of Part F. Details, more code and more pitfalls are in the weekly sheets:
[F1 The transformer from scratch](w21_f1.md) · [F2 Pretraining and inference](w22_f2.md) ·
[F3 Post-training](w23_f3.md).

## Formulas
| Name | Formula | Notes |
|---|---|---|
| Attention | $\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k} + \mathbf{M})\,\mathbf{V}$; causal $M_{ij} = -\infty$ for $j > i$ | scores `(B, h, T, T)` |
| Heads | `(B, T, d)` → view `(B, T, h, d/h)` → transpose `(B, h, T, d/h)`; merge; $\cdot\mathbf{W}_o$ | same cost as one head |
| Pre-LN block | $\mathbf{h} = \mathbf{x} + \operatorname{MHA}(\operatorname{LN}\mathbf{x})$; $\mathbf{y} = \mathbf{h} + \operatorname{MLP}(\operatorname{LN}\mathbf{h})$ | MLP $d \to 4d \to d$ |
| RoPE | rotate pair $i$ of $\mathbf{q}, \mathbf{k}$ at position $m$ by $m\theta_i$; scores depend on $n - m$ only | not on values |
| Parameters | GPT-2 style $\approx 12Ld^2 + Vd$; Llama style layer $2d^2 + 2d\,g\,d_k + 3d\,d_{\text{ff}}$ | GPT-2 small 124M; SmolLM2 134.5M |
| LM loss / units | $-\frac1N\sum\log p(x_{t+1}\mid x_{\le t})$; ppl $e^{\text{nats/token}}$; bits/byte = nats / ln 2 / bytes | compare across tokenizers per byte |
| Compute | $C \approx 6ND$; time $= C/(\text{GPUs}\times\text{peak}\times\text{MFU})$ | Chinchilla: $D \approx 20N$ |
| Decoding | $\operatorname{softmax}(\mathbf{z}/\tau)$; top-k; top-p (smallest set with mass $\ge p$); beam $\sum\log p/\text{len}^\alpha$ | greedy for extraction |
| KV cache | $2 \cdot L \cdot g \cdot d_{\text{head}} \cdot \text{bytes}$ per token | GQA: × $g/h$ |
| Online softmax | $m' = \max(m, \max s)$, $\ell' = \ell e^{m - m'} + \sum e^{s - m'}$ | FlashAttention: exact |
| Quantization | $s = \max\lvert w\rvert/q_{\max}$, $\hat w = \operatorname{round}(w/s)\,s$; bits/weight $b + 16/G$ | 4-bit needs groups |
| SFT loss | token-average NLL over response tokens (incl. the end token); prompt and padding `-100` | first target at $P - 1$ |
| Bradley–Terry / DPO | $P(y_w \succ y_l) = \sigma(r_w - r_l)$; $\mathcal{L} = -\log\sigma\big(\beta[(\log\pi_\theta - \log\pi_{\text{ref}})_w - (\ldots)_l]\big)$ | starts at $\ln 2$ |
| Wilson interval | centre $\frac{\hat p + z^2/2n}{1 + z^2/n}$, half $\frac{z\sqrt{\hat p(1-\hat p)/n + z^2/4n^2}}{1 + z^2/n}$ | $k = 0$: $[0, z^2/(n + z^2)]$ |

## Code
```python
a = F.scaled_dot_product_attention(q, k, v, is_causal=True)      # q, k, v (B, h, T, d_k)
x = x + self.attn(self.ln1(x)); x = x + self.mlp(self.ln2(x))      # pre-LN block; tie head to embedding
pos = torch.arange(past_len, past_len + T_new)                     # KV cache: positions continue
k = k.repeat_interleave(h // g, dim=1)                             # GQA (not .repeat)
model.generate(x, do_sample=True, temperature=0.8, top_k=0, top_p=0.9)   # top_k=0: no silent 50
from_pretrained(name, revision=COMMIT, dtype=torch.bfloat16); tok.padding_side = "left"
tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
labels[i, :n_prompt] = -100; completion = response + tok.eos_token     # SFT
loss = -F.logsigmoid(beta * ((pw - rw) - (pl - rl))).mean()            # DPO, ref frozen and eval()
```

## Defaults and rules of thumb
- Training a small GPT: $d_k$ 64, MLP $4d$, init $0.02$ (residual outputs $0.02/\sqrt{2L}$), AdamW (0.9, 0.95), warmup + cosine, clip 1.0; overfit one batch first.
- Data: dedup (exact + MinHash), quality filters, decontaminate with 64-bit hashes of 13-grams; read what each rule removes.
- Scaling: complete schedule per run, non-embedding $N$; serve-heavy models train past 20 tokens/param.
- Decoding: greedy for code and extraction; $\tau$ 0.7, top-p 0.9 for chat; beam only for translation and summaries.
- Long context costs memory (KV cache) and quality (lost in the middle); retrieval is often better than a longer prompt.
- Open models: pin revisions, bf16 by default, int8 weight-only when tight, 4-bit with groups of 32–64 to fit; measure quality on your task.
- SFT teaches format and stopping; DPO teaches preferences between two good-looking answers. Log the chosen reward and evaluate generations.
- Safety: factuality, policy and over-refusal sets; $k/n$ with Wilson intervals; human-checked grading; secrets never in prompts.

## Pitfalls
- Mask missing, transposed or applied after the softmax; targets not shifted; `view` without `transpose`.
- Perplexity compared across tokenizers or context lengths; `crc32` collisions in decontamination.
- Top-p that drops the top token; HF's `top_k=50`; KV-cache positions restarting at 0; `repeat` for GQA.
- No chat template or the wrong one; right padding for generation; unpinned model revisions.
- SFT mask off by one; end token without loss; loss on the prompt; forgetting unchecked.
- DPO with `ref = policy` or dropout in the reference; likelihood displacement hidden by a good margin.
- Keyword graders trusted without a human check; one blended safety score; fixes tuned on the test prompts.

## Interview one-liners
- **Self-attention:** each position mixes the values it may see, weighted by query–key match.
- **Pre-LN and residuals:** an identity path that lets deep stacks train.
- **Pretraining:** next-token prediction on cleaned, deduplicated, decontaminated text at $C \approx 6ND$.
- **Chinchilla:** for fixed compute, scale parameters and tokens together (~20 tokens/param).
- **KV cache / FlashAttention / GQA:** reuse past keys and values / exact tiled attention that moves less memory / fewer KV heads.
- **Quantization:** integers plus scales; small groups beat outliers; activations stay 16-bit.
- **SFT:** imitation of good answers with the loss on the answer only.
- **RLHF vs DPO:** reward model + PPO with a KL leash vs a closed-form logistic loss on log-ratios with a frozen reference.
- **Hallucination and red-teaming:** likely ≠ true; measure each failure family with intervals and read the answers.
