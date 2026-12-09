# Part J cheat sheet: MLOps and production

Two pages for the whole of Part J. Details, more code and more pitfalls are in the weekly sheets:
[J1 Tracking, versioning, fine-tuning](w28_j1.md) · [J2 Serving and operating](w29_j2.md).

## Formulas
| Name | Formula | Notes |
|---|---|---|
| Fold spread | $\mathrm{SE} = \hat\sigma/\sqrt k$; compare runs paired on the same folds | a gap under one std is a tie |
| Random search | $P(\ge 1 \text{ in top } q) = 1 - (1-q)^m$ | $q$ = 0.1: 30 runs 0.96, 44 runs 0.99 |
| Snapshot id | $h(\operatorname{sort}(h(f_1), \dots, h(f_m)))$ | content, not names or dates |
| LoRA | $\mathbf{W}\mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}$, $\mathbf{B}_0 = \mathbf{0}$; $r(d_{\text{in}} + d_{\text{out}})$ params | merge for zero latency |
| Training memory | full 16 B/param; LoRA 2 B/param + 16 B/trainable; QLoRA ≈ 0.52 B/param + 16 B/trainable | + activations |
| Break-even | $N^* = F/(c_a - c_b)$ | fine-tune fixed cost vs per-request saving |
| KV cache | $2 \cdot L \cdot n_{kv} \cdot d_k \cdot s$ bytes per token | the LLM serving memory limit |
| PSI | $\sum_b (q_b - p_b)\ln(q_b/p_b)$, reference-quantile bins | 0.1 warn, 0.25 alert |
| Multiple tests | $1 - (1-\alpha)^m$; Bonferroni $\alpha/m$ | 30 features: 0.785 → ≈ 0.05 |
| Paired gate | $\bar\delta \pm 1.96\,s_\delta/\sqrt n$, pass iff lower $> -$margin | size $n$ from the margin |
| Canary | exposure $wN$; paired rules on errors, positive rate, PSI ($n \ge 500$) | stage size from the smallest shift to catch |
| DP | randomized response $p = \frac{e^\varepsilon}{1+e^\varepsilon}$; Laplace $b = \Delta/\varepsilon$, SD $\sqrt2 b$ | budgets add per query |

## Code
```python
with mlflow.start_run(): mlflow.log_params(cfg); mlflow.set_tags({"git_commit": sha, "data_id": did})   # VERIFY
client.set_registered_model_alias("adult-income", "champion", "3"); load_model("models:/adult-income@champion")
LoraConfig(r=8, lora_alpha=16, target_modules=[...], task_type="CAUSAL_LM")   # + BitsAndBytesConfig(nf4) for QLoRA
probs = await asyncio.to_thread(model.predict_proba, X)                       # FastAPI; /healthz, /readyz, 422s
edges = np.quantile(ref, np.linspace(0, 1, 11)); edges[[0, -1]] = -np.inf, np.inf
lo, hi = np.quantile([d[rng.integers(0, n, n)].mean() for _ in range(2000)], [0.025, 0.975])  # paired gate
# CI: tests -> gate -> llm-evals (cached, capped) -> deploy (needs: [...], main only, HF_TOKEN secret)
# Image: FROM python:3.12-slim@sha256:... ; uv pip install -r requirements.txt ; USER app ; model by alias at start
release = count + rng.laplace(0, 1 / eps)                                     # Laplace mechanism, sensitivity 1
```

## Defaults and rules of thumb
- Every run logs params, seed, commit, versions, data id, CV mean and std, curves, model; choose on CV, test once.
- Freeze splits and snapshot them by content; data in a remote, pointers in git; registry aliases for promotion.
- Prompt first, RAG for missing facts, fine-tune (LoRA $r$ 8–16, QLoRA on a T4) for missing behaviour; decide on a
  frozen eval with CIs and cost per 1k.
- Serve with probes, schema limits, version in every response, JSON logs; batch where batches are cheaper.
- Monitor in layers: health, input drift, prediction distribution, labelled quality with intervals; runbooks.
- CI gates: data, behaviour, paired regression vs champion, cached LLM evals with a cost cap.
- Ship: reproducible slim non-root image; shadow, then canary with model-aware paired rules; rollback without a build.
- Document: generated model card and datasheet, per-group intervals; redact, pseudonymize, retain by class.

## Pitfalls
- Sorting runs by test AUC; re-splitting data; names as versions; unpickling someone else's model file.
- Random `B` at LoRA init; Conv1D merge without a transpose; evaluating on the dev set you tuned on.
- Blocking the event loop; one probe for liveness and readiness; PSI bins from current data.
- Fixed-threshold gates; margin 0; LLM evals uncached on every PR.
- Canaries that watch only 5xx; `latest` tags; secrets in images; root containers.
- Hand-typed model cards; "anonymized" unsalted hashes; promising deletion from trained weights.

## Interview one-liners
- **Lineage:** served version → run → commit → data snapshot → splits and label definition.
- **LoRA / QLoRA:** a trained low-rank update on frozen weights / the same on a 4-bit NF4 base.
- **Prompt vs RAG vs fine-tune:** facts → RAG; behaviour → fine-tune; unclear spec → evals first.
- **Serving:** a stateless HTTP service, except batching and (for LLMs) the KV cache change the economics.
- **Drift:** inputs moved ($P(x)$) or the rule changed ($P(y \mid x)$); only labels or proxies show the second.
- **ML CI:** tests on data and behaviour plus a paired gate against the champion.
- **Safe rollout:** shadow → canary with model-aware rules → full; rollback is an alias or weight change.
- **Governance:** a model card, a datasheet, a logging policy, and an ε when you promise privacy.
