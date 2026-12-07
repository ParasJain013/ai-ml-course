# Answer key: I2.1 Embedding models and semantic search: chunking strategies and similarity search

Lesson: [`lessons/I/i2_1_embeddings_semantic_search.md`](../../../lessons/I/i2_1_embeddings_semantic_search.md)

## Exercise 1 (by hand)

**Solution.**

(a) $\lVert\mathbf{e}\rVert = \sqrt{4 + 0 + 1 + 4} = 3$, $\hat{\mathbf{e}} = (0.6667, 0, 0.3333, 0.6667)$.
$\lVert\mathbf{q}\rVert = \sqrt{1 + 1} = 1.4142$, $\hat{\mathbf{q}} = (0.7071, 0.7071, 0, 0)$.
$\cos = \hat{\mathbf{q}}^\top\hat{\mathbf{e}} = 0.7071 \times 0.6667 = 0.4714$ (or directly $2 / (3 \times 1.4142) =
0.4714$).

(b) $\hat{\mathbf{q}} - \hat{\mathbf{e}} = (0.0404, 0.7071, -0.3333, -0.6667)$; squares $0.0016 + 0.5 + 0.1111 +
0.4444 = 1.0572$. And $2 - 2 \times 0.4714 = 1.0572$. They agree, because both vectors have length 1:
$\lVert\hat{\mathbf{q}} - \hat{\mathbf{e}}\rVert^2 = 1 - 2\cos + 1$.

(c) Recall counts evidence strings: strings 1 and 3 are covered (string 1 twice, which still counts once), string 2
is not, so recall@5 $= 2/3 = 0.667$. Precision counts chunks: 3 of the 5 chunks are relevant, so precision@5 $= 3/5 =
0.6$.

(d) The model sees $30 + 230 + 2 = 262$ tokens (header, chunk text, and `[CLS]` and `[SEP]`) against a limit of 256, so
6 tokens are cut. Truncation keeps the start, so the cut tokens are the *last 6 tokens of the chunk text*. If the
evidence sits at the end of the chunk, it is never embedded. That is how the lab lost 3,370 tokens to headers without
any error.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) both normalized vectors and cos = 0.4714 | 3 |
| (b) 1.0572 both ways, with the reason | 3 |
| (c) recall 2/3 and precision 0.6, with "strings versus chunks" | 3 |
| (d) 6 tokens, the last 6 of the chunk text, and counting `[CLS]`/`[SEP]` | 3 |

**Likely mistakes:**

- (a) Normalizing only one vector, or dividing by the squared norm.
- (c) Counting string 1 twice (recall 3/3) or dividing by 5 for recall.
- (d) Forgetting the 2 special tokens (answer 4), or saying the header is cut (truncation drops the end).

## Exercise 2 (code)

**Solution:** [`i2_1_embeddings_semantic_search_ex2.py`](i2_1_embeddings_semantic_search_ex2.py). Real output, after
the lab downloaded the corpus:

```text
chunker         variant chunks mean tok    R@5   B=500  B=1000  cut
fixed 256/50    plain      622    248.0  0.841   0.591   0.795  9
fixed 256/50    header     622    248.0  0.818   0.568   0.773  3370
fixed 128/25    plain     1246    124.5  0.636   0.636   0.750  0
fixed 128/25    header    1246    124.5  0.682   0.614   0.750  0
structure 224   plain      784    158.0  0.705   0.659   0.750  0
structure 224   header     784    158.0  0.727   0.636   0.841  0
structure 112   plain     1602     77.3  0.614   0.568   0.795  0
structure 112   header    1602     77.3  0.682   0.682   0.773  0
sentences 224   plain      619    200.2  0.841   0.659   0.841  0
sentences 224   header     619    200.2  0.864   0.750   0.886  0
best at a 500-token budget: sentences 224 (header) 0.750
best at a 1000-token budget: sentences 224 (header) 0.886
~ elapsed: 187.0 s
```

`cut` is the number of tokens past the model's 256-token limit summed over all chunks. Fixed 256/50 plain shows 9
because re-tokenizing a decoded slice can give a token or two more than the window it came from.

Interpretation a strong answer gives:

- **The ranking changes at equal budget.** At recall@5, fixed 256/50 windows tie for best (0.841). At a 500-token
  budget they fall to 0.591, below every structure and sentence variant except structure 112 plain: two 248-token
  windows fill the budget, so only about two chunks are kept. Sentence groups of up to 224 tokens with the heading
  header are best at both budgets (0.750 and 0.886). Structure 224 with the header reaches 0.841 at 1,000 tokens.
- **Why.** Recall@5 rewarded big chunks for carrying more text at the same $k$. Capped by tokens, what wins is chunks
  that are whole, topical units (sentences or paragraphs), short enough that several fit, with the heading path to say
  what they are about. The header helps the shorter chunkers (whose text alone is ambiguous) and hurts fixed 256 windows
  (3,370 tokens pushed past the limit).
- **Caveats.** 22 questions, so one question is 0.045; 0.886 against 0.841 is a single question. Pick the chunker on
  dev at the budget P7 will use, and confirm on test once.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| `recall_at_budget` keeps chunks in rank order while the text tokens fit, and scores evidence on the kept chunks | 4 |
| Five configurations, plain and header, embedded with the same model and normalized | 3 |
| The table with recall@5, both budgets and the tokens cut | 3 |
| Says the ranking changes and why (chunk size at fixed $k$, header cost, whole units) | 3 |
| Notes the sample size | 1 |

**Likely mistakes:**

- Counting the header's tokens in the budget for one variant and not the other. The solution counts *text* tokens
  only, so plain and header compare on the same retrieved text; counting both is also fine if stated.
- Stopping at the first chunk that does not fit, against continuing to look for a shorter one. Either is defensible,
  but say which (the solution stops, which matches filling a prompt in rank order).
- Comparing chunkers with different embedders or without normalizing.
- Forgetting the 256-token limit for the header variant (silent truncation).

## Exercise 3 (think)

**Strong answer:**

- *Recall:* unknown until measured. Run both on the P7 golden set (dev split, recall@k at the context's $k$, with
  bootstrap intervals, I2.4), with BM25 or hybrid as a baseline. A bigger API model is not guaranteed to win on
  technical text; in the lab TF-IDF beat MiniLM.
- *Cost to embed:* 2 million chunks of about 250 tokens is about 500 million tokens. An API prices this per million
  tokens (VERIFY (as of 2026-12) current prices), and each re-embedding costs it again. Locally the cost is compute
  time: at the lab's ~30 chunks per second on this laptop CPU that is about 18 hours, and a free GPU is tens of times
  faster. Queries are cheap either way.
- *Storage and memory:* 384 dimensions × 4 bytes = 1.5 KB per vector, about 3.1 GB for 2 million. 1,536 dimensions is
  6 KB, about 12.3 GB, four times more. The HNSW index stores the vectors plus its graph, and it should fit in RAM.
  `halfvec` halves both.
- *Latency:* a local small model embeds a query in milliseconds on a CPU. An API adds a network round trip and rate
  limits (I1.1). For interactive search, that is often the larger number.
- *Data leaving the network:* every chunk and every user question goes to the provider. Check the data processing
  terms and retention, and whether the documents may leave at all.
- *Model retirement:* when the provider retires the model, every stored vector is useless for new queries (vectors
  from different models are not comparable), so a full re-embed is forced on their schedule. A local model is pinned
  to a revision and stays.
- *Migration without downtime:* add a column (or table) `embedding_v2` with its own index; backfill in batches; dual
  write during the backfill; evaluate v2 on the golden set; switch reads with a flag; keep v1 until v2 is proven; drop
  v1. Store the model name and revision with each row, and include it in the ingestion hash (I2.2).

**Weak answer:** "The API model is bigger and newer, so it will be more accurate; cost is low per token." No
measurement, no storage or memory estimate, no data-governance point, and no plan for model retirement or migration.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Decides by measured recall on the golden set, with a lexical baseline | 2 |
| Embedding cost in tokens (API) and time (local) | 2 |
| Storage and index memory at 384 versus 1,536 dimensions | 2 |
| Latency and data leaving the network | 2 |
| Model retirement and a zero-downtime migration with model versioning | 2 |

## Scoring

Total 36 pts (12 + 14 + 10). Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: cosine and norms →
A1.5, I2.1; recall and precision → B6.2, I2.4; tokenization limits → F1.3, I2.1; chunkers and fair comparisons → I2.1;
storage, indexes and migrations → I2.2.
