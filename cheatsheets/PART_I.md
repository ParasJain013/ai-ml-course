# Part I cheat sheet: Applied LLM engineering

Two pages for the whole of Part I. Details, more code and more pitfalls are in the weekly sheets:
[I1 Talking to models](w24_i1.md) · [I2 Embeddings and RAG](w25_i2.md) · [I3 Agents & MCP](w26_i3.md) ·
[I4 LLM systems in production](w27_i4.md).

## Formulas
| Name | Formula | Notes |
|---|---|---|
| Cost of a call | $(T_{\text{in}} c_{\text{in}} + T_{\text{out}} c_{\text{out}})/10^6$ | RAG: input is ~98% of tokens; the context is the bill |
| Latency | $t_0 + (T_{\text{out}} - 1)\,t_{\text{tok}}$; $t_0$ = TTFT (prefill) | streaming shows text at $t_0$ |
| Conversation input | turn $j$: $S + u + (j-1)(u + a)$; total grows with $L^2$ | trim or summarize history |
| Backoff, full jitter | $w_k \sim U(0, \min(m, b\,2^{k-1}))$, at least `retry-after` | one retry owner |
| Throughput ceiling | $L/S$ requests per second | semaphore = provider limit |
| Compounding | $s^m$ for $m$ steps; all $k$ runs right: $p^k$ | why workflows beat agents on known steps |
| Cosine | $\mathbf{q}^\top\mathbf{e}/(\lVert\mathbf{q}\rVert\lVert\mathbf{e}\rVert)$ | normalize once; pgvector `<=>` is $1 - \cos$ |
| RRF | $\sum_\ell 1/(60 + r_\ell(d))$ | hybrid search from ranks only |
| Retrieval metrics | recall@k $= \lvert E_k\rvert/\lvert E\rvert$; MRR; nDCG@k | measure retrieval before generation |
| pass@k / pass^k | $1 - \binom{n-c}{k}/\binom{n}{k}$ / $\binom{c}{k}/\binom{n}{k}$ | gate on pass^k, not pass@k |
| Wilson interval | centre $\frac{\hat p + z^2/2n}{1 + z^2/n}$, half $\frac{z\sqrt{\hat p(1-\hat p)/n + z^2/4n^2}}{1 + z^2/n}$ | 0/$n$ upper $\frac{z^2/n}{1 + z^2/n}$ |
| Paired comparisons | bootstrap on per-item differences; McNemar on discordant items | same items for both systems |
| Cohen's kappa | $(p_o - p_e)/(1 - p_e)$ | judge vs human agreement |
| Guardrails | false blocks $1 - \prod_j(1 - f_j)$; Luhn for cards | measure on good traffic |
| Routing | $C_s + eC_\ell$, saves iff $e < 1 - C_s/C_\ell$ | measure $e$ first |
| Caches | $c_{\text{look}} + (1-h)C$; prompt cache pays if $n > (w - r)/(1 - r)$ | semantic hits can be wrong |
| Percentiles | rank $1 + p(n-1)$, linear interpolation | p50 and p95, never the mean |

## Code
```python
anthropic.Anthropic(max_retries=0, timeout=30)                          # VERIFY (as of 2026-12) SDK defaults
Invoice.model_validate(obj); RagAnswer.model_validate(parsed, context={"allowed": ctx.ids})  # schema + citation check
{"type": "tool_result", "tool_use_id": u["id"], "content": json.dumps(out), "is_error": False}
E = st.encode(texts, normalize_embeddings=True)                         # unit vectors; scores = E @ q
"CREATE INDEX ON rag.chunks USING hnsw (embedding vector_cosine_ops)"   # pgvector
CrossEncoder(name).predict([(q, p) for p in passages])                   # rerank the top K
tr = Agent(model_fn, TOOLS, budget=Budget(max_steps=6, max_tokens=20_000)).run(q)   # stop reason on every run
LLM_BACKEND=replay uv run pytest -q labs/I/test_i3_3_agent_suite.py      # eval suite as a merge gate
Guarded(rag, inputs=[LengthCheck(), TopicCheck(0.35), PIIRedact()], outputs=[SchemaCheck(), GroundedCheck()])
with tracer.start_as_current_span(f"chat {model}") as s: s.set_attributes({"gen_ai.usage.input_tokens": n})
```

## Defaults and rules of thumb
- Every prompt has a version; every call records model, tokens, cost, latency and that version on a trace.
- Structured output: schema + validation + one bounded repair; constrained decoding makes output valid, not correct.
- RAG: hybrid retrieval (vector + full text, RRF), rerank, pack to a token budget, cite chunk ids, refuse when absent.
- Evals: a golden set with evidence, deterministic checks first, a judge measured against humans (kappa), paired
  comparisons with intervals; 20–30 agent tasks with $k \ge 3$ and 10+ injection tasks.
- Agents only when the steps cannot be listed; budgets, stop reasons, trajectory logs; tools bound to the session user.
- Production: guardrails measured per check; least privilege, RLS and confirmation for writes; redacted traces with a
  small full-text sample; online judge on 5–10%; profile cost by stage; exact cache first.

## Pitfalls
- Retrying non-idempotent calls; two retry layers; unpinned model names in evals.
- Valid JSON treated as a correct answer; citations treated as faithfulness.
- Retrieval never measured on its own; chunking that splits answers; `ts_rank` mistaken for BM25.
- An eval of 30 items read as precise; a judge nobody checked; comparisons without pairing.
- Agents where a workflow would do; gating on pass@k; single runs; injection "resisted" by a model that never read it.
- Guardrails that block correct answers unnoticed; prompt rules as the security boundary; PII in logs and spans.
- Routing above the break-even escalation rate; cache keys without prompt version or user scope.

## Interview one-liners
- **RAG:** retrieve, rerank, pack, generate with citations; most failures are retrieval failures.
- **Structured output:** the model writes to a schema you validate; repair once, then fail loudly.
- **Tool use:** the model proposes a call, your code runs it and returns the result; the model never executes anything.
- **Agent:** a loop where the model picks the next tool; budgets and evals make it shippable.
- **MCP:** a JSON-RPC protocol that lets any host use any server's tools, resources and prompts.
- **LLM eval:** golden set, deterministic checks, a measured judge, intervals, paired comparisons, a CI gate.
- **Prompt injection:** instructions and data share one channel; limit what a fooled model can reach.
- **Observability:** traces with tokens, cost and prompt version; redacted payloads; online evals; a feedback loop.
- **Cost levers:** shorter context, capped outputs, caching, batch APIs, routing only below break-even.
