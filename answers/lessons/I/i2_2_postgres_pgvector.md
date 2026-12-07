# Answer key: I2.2 Postgres + pgvector: schema, HNSW / IVFFlat indexes, hybrid search with full-text search

Lesson: [`lessons/I/i2_2_postgres_pgvector.md`](../../../lessons/I/i2_2_postgres_pgvector.md)

## Exercise 1 (by hand)

**Solution.**

(a) Query "vacuum table". "vacuum" is in $D_0$ and $D_1$: $\text{idf} = \ln(1 + 1.5/2.5) = \ln 1.6 = 0.4700$, as in
the lesson. "table" is in $D_0$ only ("vacuum full locks the table"): $\text{idf} = \ln(1 + 2.5/1.5) = 0.9808$. The
per-term weights with $f = 1$ are unchanged from the worked example: 0.9072 for $D_0$ (5 words) and 1.1139 for $D_1$ (3
words).

- $D_0$: $(0.4700 + 0.9808) \times 0.9072 = 1.3162$.
- $D_1$: only "vacuum": $0.4700 \times 1.1139 = 0.5235$.
- $D_2$: neither word: 0.

Ranking $D_0, D_1, D_2$. The numbers equal the lesson's because "table" and "locks" each appear once, in $D_0$ only.

(b) With $b = 0$ the length term vanishes: denominator $f + k_1 = 1 + 1.2 = 2.2$, so the factor is $2.2/2.2 = 1$
and $D_1$'s score is just $\text{idf}(\text{vacuum}) = 0.4700$ (down from 0.5235). With $b = 0$, a short chunk no longer
gets a bonus for being shorter than average. Every document is treated as average length.

(c) $k_{\text{rrf}} = 60$:

| item | vector | full-text | BM25 | score |
|---|---|---|---|---|
| A | 1 | 3 | – | $1/61 + 1/63 = 0.03227$ |
| B | 2 | – | – | $1/62 = 0.01613$ |
| C | 3 | 1 | 2 | $1/63 + 1/61 + 1/62 = 0.04840$ |
| D | 4 | – | – | $1/64 = 0.01563$ |
| E | – | 2 | 1 | $1/62 + 1/61 = 0.03252$ |
| F | – | – | 3 | $1/63 = 0.01587$ |

Top 3: C (0.04840), E (0.03252), A (0.03227). C is first although no list put it first in two lists: it is the only
item in all three. RRF rewards consensus.

(d) Comparisons with the $L = 1{,}000$ list centres, plus the vectors in $p = 10$ lists of $N/L = 1{,}000$ each:
$1{,}000 + 10 \times 1{,}000 = 11{,}000$ distance computations, $11{,}000/1{,}000{,}000 = 1.1\%$ of an exact scan. (An
answer that counts only the $10{,}000$ list vectors, 1%, gets full marks if it says the centre comparisons were left
out.)

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) both idfs, three scores, ranking | 4 |
| (b) 0.4700 and the length-normalization explanation | 2 |
| (c) six RRF scores and the top 3 in order | 4 |
| (d) 11,000 and 1.1% | 2 |

**Likely mistakes:**

- (a) Using $\log_{10}$, or the IDF without the "1 +" inside the log (which goes negative for common terms).
- (b) Setting $k_1 = 0$ instead of $b = 0$ (that removes term frequency, a different change).
- (c) Using 0-based ranks ($1/60$ for the top item), or adding scores only for items in all lists.
- (d) Forgetting that a probe means a whole list is scanned.

## Exercise 2 (code)

**Solution:** [`i2_2_postgres_pgvector_ex2.py`](i2_2_postgres_pgvector_ex2.py). Real output, after the lab filled
`rag.chunks`:

```text
vector only R@5 0.841; full-text only 0.864
k_rrf w_fts  R@5 all R@5 ident
    1   0.5    0.886     0.750
    1   1.0    0.932     1.000
    1   2.0    0.932     1.000
   10   0.5    0.886     0.750
   10   1.0    0.886     0.750
   10   2.0    0.932     1.000
   60   0.5    0.886     0.750
   60   1.0    0.886     0.750
   60   2.0    0.932     1.000
  200   0.5    0.886     0.750
  200   1.0    0.886     0.750
  200   2.0    0.932     1.000
halfvec query plan: Limit / ->  Index Scan using half_half on chunks_half
HNSW on vector(384):  size 1256 kB, recall@10 vs exact 1.000
HNSW on halfvec(384): size 720 kB, recall@10 vs exact 1.000
recall@5 of the halfvec index on the golden set: 0.841 (exact float32: 0.841)
~ elapsed: 2.5 s
```

Interpretation a strong answer gives:

- **Weighted RRF.** Doubling the full-text weight ($w = 2$) lifts recall@5 from 0.886 to 0.932 at every $k_{\text{rrf}}$,
  entirely through the identifier questions (0.750 → 1.000): one more identifier question gets its evidence into the
  top 5. With equal weights, a very small $k_{\text{rrf}} = 1$ does the same. With $k_{\text{rrf}} = 1$ the scores fall
  fast with rank ($1/2, 1/3, 1/4, \dots$), so a chunk ranked first by full-text search alone outscores chunks that sit
  in the middle of both lists. With $k_{\text{rrf}} = 60$ the scores are nearly flat, and consensus wins. $w = 0.5$
  never helps. Caveats: this is one question out of 22, on the dev set the weights were tuned on; the 4 identifier
  questions decide everything. Keep $k_{\text{rrf}} = 60$ with $w = 1$ as the default unless
  the gain holds on held-out questions; or route identifier-shaped queries (codes, `snake_case` names) to a higher
  full-text weight.
- **halfvec.** The half-precision HNSW index is 720 kB against 1,256 kB (43% smaller; the vectors halve, the graph
  does not), with recall@10 against exact search 1.000 for both and the same golden-set recall@5 (0.841). On 622 rows
  this proves little about recall at scale, but the size ratio carries over. Ship it if recall against exact search
  stays within your target on a larger test set; 16-bit floats keep about 3 decimal digits, plenty for cosine ranking
  of normalized 384-dimensional vectors. Index sizes can differ by a few kB between builds, since the graph is random.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Weighted RRF implemented with ranks from 1 and a stable tie-break | 3 |
| The 12-cell sweep with overall and identifier recall@5 | 3 |
| Reads the table correctly (one identifier question; tuned on dev) and gives a default | 2 |
| `halfvec` column and HNSW index with `halfvec_cosine_ops`, sizes via `pg_relation_size` | 3 |
| Recall@10 against exact search for both indexes, and a ship decision tied to the numbers | 3 |

**Likely mistakes:**

- Comparing the halfvec index against itself, or against the vector HNSW index, instead of against exact search.
- Forgetting that on 622 rows the planner prefers a sequential scan, so the "index" recall is really exact search;
  check the plan (the solution prints it and forces the index with `enable_seqscan = off`).
- Casting the query to `vector` while ordering by the `halfvec` column, which silently skips the index.
- Declaring a winner from a 0.046 gain (one question).

## Exercise 3 (think)

**Strong answer:**

- *Layout:* one `chunks` table with `tenant_id` on every row and in every query, the tenant taken from the session and
  never from user input. Partition by tenant: list partitions for the largest customers (each with its own HNSW
  index), and hash partitions for the long tail. The planner prunes to one partition per query. Small tenants (up to
  about 100k chunks) can use exact search inside their partition with a B-tree on `tenant_id`, which is always correct
  and fast at that size. One shared HNSW index with a filter would return fewer than $k$ rows for small tenants (the
  I2.2 filter problem), unless iterative scans are on, and even then it wastes work.
- *Memory:* $50 \times 10^6 \times 384 \times 4$ bytes $= 76.8$ GB for float32 vectors alone. The HNSW graph adds
  about $2m$ neighbour ids per vector on the bottom layer (with $m = 16$, 32 ids of 4–8 bytes, roughly 6–13 GB) plus
  page overhead. Note that pgvector's HNSW index stores the vectors themselves too. So budget well over 80 GB for one
  index set; `halfvec` halves the vector part. Partitioning does not reduce the total, but only hot partitions need to
  be in memory.
- *Monitoring:* recall@10 of each index against exact search on a fixed query set per large tenant (nightly), query
  latency percentiles per tenant, the share of filtered queries returning fewer than $k$ rows, index size versus RAM,
  and build times.
- *Re-embedding without downtime:* add a new column (or a table) for the new model's vectors, backfill in batches
  (tenant by tenant), build the new index per partition, evaluate on the golden set, switch reads behind a feature flag
  per tenant, keep writing both during the transition, then drop the old column. Store the model name with the vectors
  so mixed states are detectable.

**Weak answer:** "Put everything in one table with an HNSW index and add `WHERE tenant_id = ?`." It ignores that the
approximate index returns its nearest candidates before the filter, so small tenants get too few rows. It also gives
no memory estimate, no monitoring and no re-embedding plan.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Tenant isolation from the session, and a layout that avoids filtered-ANN underfill (partitions, partial indexes, exact search for small tenants, or iterative scans) | 3 |
| Memory estimate of ~77 GB for the vectors plus what the graph adds | 3 |
| Monitoring of recall against exact search and of row counts | 2 |
| A zero-downtime re-embedding plan | 2 |

## Scoring

Total 36 pts once exercise 2 is added (12 + 14 + 10). Pass ≥ 70% (26 pts). Topic ids to revisit for each lost
criterion: BM25 and full-text search → I2.2, E1.2; RRF and hybrid search → I2.2; IVF and HNSW → I2.2, B5.1; halfvec
and index memory → I2.2, F3.4 (quantization); multi-tenant design → I2.2, L2.2.
