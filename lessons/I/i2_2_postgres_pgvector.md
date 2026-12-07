# I2.2 Postgres + pgvector: schema, HNSW / IVFFlat indexes, hybrid search with full-text search

**Core** · Part I, week I2 (course week 25) · ~2.5 h · Lab:
[`labs/I/i2_2_postgres_pgvector.py`](../../labs/I/i2_2_postgres_pgvector.py)

## Why it matters

You already run Postgres. With the pgvector extension it stores embeddings next to the rows they describe, so a RAG
system needs no second database: one transaction writes a document and its chunks, one SQL query filters by tenant or
source and ranks by similarity, and your backups, roles and migrations cover the vectors too. Two things are new and
both bite in production. Vector indexes are **approximate**: the same query can miss rows that an exact scan finds, and
how many it misses is a setting you choose. And pure vector search misses exact identifiers (error codes, function
names) that keyword search finds trivially, which is why most production retrieval is **hybrid**. This lesson builds
the schema, measures both indexes against exact search, and fuses vector and full-text rankings in one query.

## Prerequisite check

- Can you explain cosine similarity on unit vectors and run a brute-force top-k search? If not, revisit
  [I2.1](i2_1_embeddings_semantic_search.md).
- Can you run k-means and explain its assign and update steps? If not, revisit [B5.1](../B/b5_1_k_means.md).
- Can you compute recall@k and explain retrieve-then-rank? If not, revisit [B6.2](../B/b6_2_ranking_metrics.md).
- Do you know what TF-IDF's inverse document frequency rewards? If not, revisit [E1.2](../E/e1_2_bow_tfidf.md).
- Can you read an `EXPLAIN` plan and write a CTE? This is your backend knowledge; the PostgreSQL manual's "Using
  EXPLAIN" chapter is in this week's corpus.

## Intuition

**A new type, three operators, two index kinds.** pgvector adds a `vector(d)` column type and distance operators:
`<->` (Euclidean), `<#>` (negative inner product) and `<=>` (cosine distance, $1 - \cos$). An exact nearest-neighbour
query is ordinary SQL, `ORDER BY embedding <=> $1 LIMIT 10`: Postgres computes the distance for every row and sorts.
That is exact and fine for thousands of rows, too slow for tens of millions. Two index types make it fast by not
looking at most rows:

- **IVFFlat** (inverted file with flat lists): at build time, k-means splits the vectors into `lists` clusters. At
  query time, compare the query with the cluster centres only, then scan the vectors in the `probes` nearest clusters.
  A true neighbour sitting in a cluster whose centre was not among the nearest is missed.
- **HNSW** (Hierarchical Navigable Small World): a graph where each vector links to about `m` near neighbours, with a
  few sparse "express" layers on top. A search enters at the top layer, walks greedily towards the query, drops a
  layer, and repeats; on the bottom layer it keeps a candidate list of size `ef_search` and stops when no neighbour of a
  candidate is closer than the worst of the list. A neighbour that is not reachable through the walk is missed.

Both trade **recall against exact search** for speed, and both expose a knob (`ivfflat.probes`, `hnsw.ef_search`) that
moves along that trade-off per query.

**Full-text search is the other half.** A generated `tsvector` column stores each chunk's stemmed words
(**lexemes**) and a GIN index finds the chunks containing query words. It wins exactly where embeddings lose: the
question "What is error 42P01?" shares the token `42p01` with one chunk and almost no meaning with anything. **Hybrid
search** runs both and merges the two ranked lists. The merge must not add raw scores, because a cosine of 0.6 and a
`ts_rank` of 0.1 are on unrelated scales. **Reciprocal rank fusion** (RRF) uses only ranks: each list gives a document
$1/(60 + \text{rank})$, and the sums decide the final order.

> **Bridge:** this is the Postgres you know, with a new type, operator class and index. Schema design, batch inserts,
> transactions, `EXPLAIN ANALYZE`, `GRANT` and migrations all work as before. **Where it breaks:** a B-tree index never
> changes a query's result, only its speed. A vector index does change the result: the same `SELECT` can return
> different rows with and without it, or after a `SET hnsw.ef_search`. Recall is a number you tune, test in CI and
> monitor, not a guarantee, and a `WHERE` filter combined with an approximate index can return fewer rows than the
> `LIMIT` asked for.

## The math

**Symbols**

| Symbol | Meaning | Shape / type |
|---|---|---|
| $N$ | vectors in the table | int |
| $L$ | IVF lists (clusters) | int |
| $p$ | probes: lists searched per query | int, $1 \le p \le L$ |
| $\mathbf{c}_j$ | centre of list $j$ | `(d,)` |
| $t$, $\mathcal{D}$, $D$ | a query term, the set of chunks, one chunk | — |
| $f(t, D)$ | how many times $t$ occurs in $D$ | int |
| $\lvert D\rvert$, $\overline{\lvert D\rvert}$ | length of $D$ in words, and the average length | words |
| $n_t$ | number of chunks containing $t$ | int |
| $k_1$, $b$ | BM25 parameters: term-frequency saturation (1.2) and length normalization (0.75) | scalars |
| $r_\ell(D)$ | rank of $D$ in result list $\ell$, from 1 | int |
| $k_{\text{rrf}}$ | RRF constant (60) | scalar |

**IVF cost.** With $L$ lists of about $N/L$ vectors, a query compares with $L$ centres and then scans $p \cdot N/L$
vectors: $L + pN/L$ distance computations instead of $N$. With $L = \sqrt{N}$ and $p = 1$ that is $2\sqrt{N}$, for
$N = 4{,}145$ about 129 instead of 4,145. Recall@10 against exact search is the share of the true 10 nearest that
come back; it rises with $p$ and reaches 1 at $p = L$, where IVF has become an exact scan with extra steps.

**BM25** scores a chunk $D$ for a query $q$ by adding, over the query's terms,

$$\text{BM25}(q, D) = \sum_{t \in q} \text{idf}(t) \cdot \frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1\left(1 - b + b\,\frac{\lvert D\rvert}{\overline{\lvert D\rvert}}\right)}, \qquad \text{idf}(t) = \ln\!\left(1 + \frac{\lvert\mathcal{D}\rvert - n_t + 0.5}{n_t + 0.5}\right).$$

Read it in three parts. **idf** is large for rare terms: a word in every chunk tells you nothing, a word in one chunk
tells you a lot (the same idea as TF-IDF, E1.2). The **fraction** grows with the term count $f$ but saturates: with
$k_1 = 1.2$, going from 0 to 1 occurrence matters much more than going from 10 to 11 (it can never exceed $k_1 + 1$).
The **length factor** in the denominator makes a term count in a long chunk worth less than in a short one; $b = 0$
turns it off, $b = 1$ normalizes fully.

**Reciprocal rank fusion** of lists $\ell = 1, \dots, m$:

$$\text{RRF}(D) = \sum_{\ell :\, D \in \ell} \frac{1}{k_{\text{rrf}} + r_\ell(D)}.$$

A chunk ranked first in one list gets $1/61 = 0.0164$; ranked first in both, $2/61 = 0.0328$. The constant 60 keeps
the top few ranks from dominating: rank 1 versus rank 2 is $1/61$ versus $1/62$, a small difference, so agreement
between lists matters more than being first in one. It needs no score calibration and no training, which is why it is
the default fusion method.

## Worked example by hand

**BM25.** Three chunks and the query "vacuum locks" ($k_1 = 1.2$, $b = 0.75$):
$D_0$ = "vacuum full locks the table" (5 words), $D_1$ = "vacuum reclaims space" (3), $D_2$ = "the planner uses
statistics" (4). Average length $\overline{\lvert D\rvert} = (5 + 3 + 4)/3 = 4$.

1. "vacuum" is in 2 of 3 chunks: $\text{idf} = \ln(1 + (3 - 2 + 0.5)/(2 + 0.5)) = \ln 1.6 = 0.4700$. "locks" is in 1:
   $\ln(1 + 2.5/1.5) = \ln 2.6667 = 0.9808$. The rarer word is worth twice as much.
2. $D_0$, length 5: denominator $1 + 1.2(1 - 0.75 + 0.75 \times 5/4) = 1 + 1.2 \times 1.1875 = 2.425$, so each term
   with $f = 1$ contributes $\text{idf} \times 2.2/2.425 = \text{idf} \times 0.9072$. Score $(0.4700 + 0.9808) \times
   0.9072 = 1.3162$.
3. $D_1$, length 3, only "vacuum": denominator $1 + 1.2(0.25 + 0.5625) = 1.975$; score $0.4700 \times 2.2/1.975 =
   0.5235$. Being shorter than average raised its per-term weight from 0.9072 to 1.1139.
4. $D_2$ contains neither word: 0.

**RRF.** The vector list is $[c_7, c_2, c_9]$, the full-text list $[c_2, c_5, c_7]$:
$c_2 = 1/62 + 1/61 = 0.03252$; $c_7 = 1/61 + 1/63 = 0.03227$; $c_5 = 1/62 = 0.01613$; $c_9 = 1/63 = 0.01587$. The
vector search's favourite, $c_7$, ends second: $c_2$ was near the top of *both* lists.

```text
== worked example by hand ==
idf('vacuum') = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = 0.4700
idf('locks') = ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = 0.9808
avgdl = (5 + 3 + 4) / 3 = 4.0000
doc 0 (5 words): BM25('vacuum locks') = 1.3162
doc 1 (3 words): BM25('vacuum locks') = 0.5235
doc 2 (4 words): BM25('vacuum locks') = 0.0000
RRF c2: 1/(60+2) + 1/(60+1) = 0.03252
RRF c7: 1/(60+1) + 1/(60+3) = 0.03227
RRF c5: 1/(60+2) = 0.01613
RRF c9: 1/(60+3) = 0.01587
```

## Key plot

![Left: recall@10 against exact search versus IVF probes from 1 to 32 of 64 lists; the NumPy IVF and pgvector's IVFFlat curves lie on top of each other, rising from about 0.59 at 1 probe to 0.99 at 32, with the share of vectors scanned rising from 2% to 54%. Right: pgvector HNSW recall@10 versus ef_search from 10 to 160, already about 0.97 at 10 and 1.0 from 80](img/i2_2_recall_vs_probes_ef.png)

The IVF you write in NumPy and pgvector's IVFFlat give the same curve: the index is k-means plus "search only the
nearest lists". One probe scans 2% of the vectors and finds 59% of the true neighbours; 8 probes scan 14% and find
94%. HNSW reaches 0.97 at its smallest setting. Neither index is exact, and you pick the point on the curve.

## From scratch in NumPy (and SQL)

**The schema.** Start the database once with `docker compose -f labs/I/docker-compose.yml up -d` (Postgres 18 with
pgvector 0.8, on `127.0.0.1:5433`). If you started it in week 24, recreate it once (`down`, then `up -d`) to pick up the
new `shm_size` setting explained below. The lab chunks the corpus with the I2.1 winner (fixed 256-token windows with a
50-token overlap: 622 chunks), embeds them with MiniLM and creates:

```sql
CREATE TABLE rag.documents (
    id serial PRIMARY KEY, slug text UNIQUE NOT NULL, title text NOT NULL,
    source text NOT NULL,                 -- URL or path, for citations
    content_hash text NOT NULL            -- what was ingested, to skip unchanged documents
);
CREATE TABLE rag.chunks (
    id bigserial PRIMARY KEY,
    document_id int NOT NULL REFERENCES rag.documents ON DELETE CASCADE,
    ordinal int NOT NULL,                 -- position in the document, for reading order (I2.3)
    heading_path text NOT NULL,
    text text NOT NULL,
    embedding vector(384) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', heading_path || ' ' || text)) STORED,
    UNIQUE (document_id, ordinal)
);
CREATE INDEX chunks_tsv_gin ON rag.chunks USING gin (tsv);
```

The `tsv` column is computed by Postgres on every insert or update, so it can never drift from `text`.

**Idempotent ingestion.** `ingest` hashes each document together with the embedding model's name and the chunk
settings. In one transaction per document it skips an unchanged hash, or deletes the old chunks and inserts the new
ones with `executemany` (psycopg 3 sends the batch in a pipeline). The `pgvector` adapter (`register_vector(conn)`)
turns a NumPy array into a `vector` parameter. Running it twice writes nothing the second time:

```text
== schema and ingestion ==
~ Postgres 18.7 (Debian 18.7-1.pgdg12+2), pgvector 0.8.7
first ingest: (34, 622) (documents, chunks) written
~ first ingest took 0.9 s
second ingest: (0, 0) written (unchanged content is skipped)
rows: 622 chunks
~ table + indexes 3392 kB
generated tsv of one chunk: '128':26,51 '128mb':28 '1gb':111 '25':124 '40':163 '8kb':83 'alloc':159 'also':147 'amount ...
```

Hashing the model name too matters: if you change the embedder, every document's hash changes and everything is
re-embedded, instead of new vectors silently mixing with old ones (I2.1's "mixed models" failure).

**Exact search must equal NumPy.** `SELECT id FROM rag.chunks ORDER BY embedding <=> %s LIMIT 10` for each dev question,
against `np.argsort(-(E @ q))` on the same float32 vectors:

```text
== exact search in SQL vs NumPy ==
top-10 ids identical to NumPy's for 22/22 questions
<=> is cosine distance 1 - cos; on unit vectors <#> (negative inner product) ranks the same and is cheaper
plan without a vector index: Limit / ->  Sort / ->  Seq Scan on chunks  (every row's distance computed, then sorted)
vector search recall@5 on dev: 0.841
```

The 0.841 equals I2.1's recall@5 for the same chunks and model, as it must.

**IVF from scratch.** Indexes only matter with more vectors, so the lab also embeds the corpus's 4,345 sentences, holds
out 200 as queries, and indexes the other 4,145 (the ground truth is the exact top 10 for each held-out query).
`kmeans` is B5.1's algorithm with cosine instead of Euclidean distance (k-means++ start, assign each vector to the most
similar centre, set each centre to the normalized mean of its members). `ivf_search` compares the query with the 64
centres, keeps the `probes` nearest lists, and does an exact search inside them:

```python
near = np.argsort(-(C @ qv))[:probes]                 # (probes,) the nearest lists
cand = np.flatnonzero(np.isin(labels, near))          # rows in those lists
best = cand[np.argsort(-(S[cand] @ qv), kind="stable")[:k]]
```

```text
== from scratch: IVF (k-means lists, search the nearest probes) ==
4145 sentences to index, 200 held-out sentences as queries
k-means: 64 lists (sqrt of 4145), list sizes min 11, median 59, max 175
probes  1: recall@10 vs exact 0.590, vectors scanned   2.0%
probes  2: recall@10 vs exact 0.763, vectors scanned   3.7%
probes  4: recall@10 vs exact 0.871, vectors scanned   7.2%
probes  8: recall@10 vs exact 0.943, vectors scanned  13.6%
probes 16: recall@10 vs exact 0.974, vectors scanned  27.2%
probes 32: recall@10 vs exact 0.996, vectors scanned  53.6%
```

Why does one probe miss 41%? The 10 nearest neighbours of a query are often spread over several clusters, because a
cluster boundary is just the line where two centres are equally close, and nothing stops it from running between a
query and its neighbours. The list sizes also vary (11 to 175), so "scanned" is not exactly $p/L$.

## With pgvector's indexes

```sql
CREATE INDEX sent_ivf ON rag.sentences USING ivfflat (embedding vector_cosine_ops) WITH (lists = 64);
SET ivfflat.probes = 4;            -- per session or per transaction (SET LOCAL)
CREATE INDEX sent_hnsw ON rag.sentences USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
SET hnsw.ef_search = 40;
```

The operator class must match the operator in the query (`vector_cosine_ops` for `<=>`, `vector_ip_ops` for `<#>`,
`vector_l2_ops` for `<->`); with a mismatch the index is ignored and you get a sequential scan. The lab benchmarks
each setting on the 200 held-out queries:

```text
== pgvector: IVFFlat and HNSW ==
~ exact (sequential scan): median 3.31 ms per query
~ IVFFlat build 0.88 s, size 6952 kB
EXPLAIN ANALYZE with the index: Limit / ->  Index Scan using sent_ivf on sentences
~ IVFFlat probes  1: recall@10 0.588, median 1.12 ms
~ IVFFlat probes  2: recall@10 0.760, median 0.99 ms
~ IVFFlat probes  4: recall@10 0.886, median 1.07 ms
~ IVFFlat probes  8: recall@10 0.941, median 1.16 ms
~ IVFFlat probes 16: recall@10 0.975, median 1.41 ms
~ IVFFlat probes 32: recall@10 0.995, median 1.88 ms
~ HNSW build 1.52 s, size 8304 kB
~ HNSW ef_search  10: recall@10 0.972, median 1.04 ms
~ HNSW ef_search  20: recall@10 0.994, median 0.94 ms
~ HNSW ef_search  40: recall@10 0.998, median 1.19 ms
~ HNSW ef_search  80: recall@10 1.000, median 1.31 ms
~ HNSW ef_search 160: recall@10 1.000, median 1.81 ms
recall@10 of HNSW at ef_search 40 is >= 0.95: True; IVFFlat needs >= 8 probes for 0.9: True
```

How to read it:

- **pgvector's IVFFlat matches the NumPy IVF** within a few points at every probe count (its k-means starts from
  different random centres, which is also why these lines start with `~`: they move a little from run to run).
- **HNSW is more accurate at the same latency** and its recall barely depends on the setting here, but it is larger
  (8.3 MB versus 7.0 MB on disk for 4,145 vectors) and slower to build. At millions of rows the build takes minutes to
  hours and the index should fit in memory; IVFFlat builds faster and smaller but needs data present at build time
  (its k-means learns from the rows that exist, so rebuild it after large changes) and more probes for the same
  recall.
- **Latency is not the story at this size.** An exact scan of 4,145 vectors takes about 3 ms including the round trip,
  so the indexes save 2 ms. The difference grows linearly with $N$ for the exact scan and roughly logarithmically
  for HNSW, so at a few million rows it is hundreds of milliseconds versus a few.

**Shared memory.** The first HNSW build in this lab failed with `could not resize shared memory segment ... No space
left on device`. A parallel index build keeps `maintenance_work_mem` in shared memory, and Docker gives a container
64 MB of `/dev/shm` by default. The fix is `shm_size` in `docker-compose.yml` (now 512 MB) or a smaller
`maintenance_work_mem`; the lab sets 48 MB so it works either way.

**A filter can starve the index.** "Nearest chunks *from this document*" is `WHERE doc = $2 ORDER BY embedding <=> $1
LIMIT 10`. With an HNSW index, Postgres walks the graph to find `ef_search` candidates (40) and only then applies the
filter. If the filter keeps 17 of 4,145 rows, few of those 40 candidates survive:

```text
== filtered search on an approximate index ==
the planner's own choice for a 17-row filter: Limit / ->  Sort / ->  Seq Scan on sentences
through the HNSW index, WHERE doc = 'wal-intro' (17 of 4145 rows) ... LIMIT 10 at ef_search 40: fewer than 10 rows with iterative_scan off: True; 10 rows with relaxed_order: True
~ rows returned: 7 with iterative_scan off, 10 with relaxed_order (the graph is random)
```

Here the planner was smart: for a filter this selective it skipped the vector index and scanned. On a big table with a
looser filter it will use the index, so the lab forces it (`SET enable_seqscan = off`) to show the failure: 7 rows for
`LIMIT 10`, with no error. pgvector 0.8 added **iterative index scans** (`SET hnsw.iterative_scan = relaxed_order`):
when the filter leaves too few rows, the scan continues through the graph until it has enough or hits
`hnsw.max_scan_tuples` (VERIFY (as of 2026-12) the setting names and defaults in the pgvector README). Other
options: a B-tree index on the filter column so the planner can pre-filter, partial HNSW indexes per tenant, or
partitioning by the filter column. pgvector also limits indexed `vector` columns to 2,000 dimensions (4,000 with
`halfvec`, half precision; VERIFY (as of 2026-12)), which matters if your embedding API returns 3,072.

**Full-text search and BM25.** Two surprises on the dev questions:

```text
== from scratch: BM25 vs Postgres ts_rank ==
plainto_tsquery joins words with AND: 10/22 dev questions match no chunk at all
example: 'default' & 'valu' & 'work' & 'mem'  ->  OR: 'default' | 'valu' | 'work' | 'mem'
top-10 overlap, BM25 (ours) vs ts_rank (OR query): 0.695
recall@5: ts_rank 0.864, BM25 0.864
```

1. **`plainto_tsquery` is AND.** A natural question contains words the answer does not ("What does SQLSTATE 23505
   *mean*?"), so 10 of 22 questions returned nothing. For retrieval you want OR and a ranking, so the lab rewrites the
   query: `to_tsquery('simple', replace(plainto_tsquery('english', q)::text, ' & ', ' | '))` (the `'simple'`
   configuration so the already-stemmed lexemes are not stemmed twice). Note also `work_mem` became two lexemes,
   `work` and `mem`: the parser splits on underscores.
2. **`ts_rank` is not BM25.** It scores each chunk alone from how often and where the query lexemes occur. It has no
   IDF (a common word counts as much as a rare one, because Postgres keeps no corpus-wide term statistics for it) and
   no length normalization unless you pass a normalization flag. Our BM25 has both but does not stem. Their top 10
   share only 70% of chunks, yet recall@5 is the same here. For true BM25 inside Postgres there are extensions (VERIFY
   (as of 2026-12) which are maintained); many teams compute BM25 in a search engine instead.

**Hybrid search with RRF**, in Python (`rrf`) and as one SQL query:

```sql
WITH vec AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(v)s, id) AS rank
    FROM rag.chunks ORDER BY embedding <=> %(v)s, id LIMIT 30
), fts AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank(tsv, q) DESC, id) AS rank
    FROM rag.chunks, to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | ')) q
    WHERE tsv @@ q ORDER BY ts_rank(tsv, q) DESC, id LIMIT 30
)
SELECT id, sum(1.0 / (60 + rank)) AS score
FROM (SELECT * FROM vec UNION ALL SELECT * FROM fts) both_lists
GROUP BY id ORDER BY score DESC, id LIMIT %(k)s;
```

The `id` tie-breaks make both rankings deterministic, which is what lets the Python and SQL versions agree exactly:

```text
== hybrid search: reciprocal rank fusion ==
one SQL query with two CTEs gives the same top 10 as the Python fusion for 22/22 questions
vector        recall@5: all 0.841  identifier (4) 0.500  other (18) 0.917
full-text     recall@5: all 0.864  identifier (4) 1.000  other (18) 0.833
BM25          recall@5: all 0.864  identifier (4) 0.750  other (18) 0.889
hybrid (RRF)  recall@5: all 0.886  identifier (4) 0.750  other (18) 0.917
identifier question 'Which SQLSTATE code does PostgreSQL use for serialization_failure?': first relevant rank, vector 25, full-text 2
```

The pattern the syllabus predicts is there: on identifier questions full-text found all 4 and vector search 2 (the
`serialization_failure` row was 25th for vectors and 2nd for full-text), while on the other questions vector search
was best. Hybrid has the best overall recall@5 (0.886) and is never worst. With 4 identifier questions, though, each is
0.25 of that column: these are directions, not proof, until I2.4 puts intervals on them.

## In practice

- **When to use it:**
  - Exact search (no vector index) up to about a hundred thousand rows, or after a selective `WHERE` (one tenant, one
    document); it is always correct.
  - HNSW as the default approximate index when the data fits in memory; IVFFlat when build time or index size
    matters more than recall at a given speed, and the data is mostly loaded before the build.
  - Hybrid search with RRF by default for documentation, code, tickets and anything with identifiers.
- **Failure modes:**
  - *Recall drops silently* after an index change, a setting change or data growth. Keep a recall@10 test against
    exact search on a fixed query set in CI and in monitoring.
  - *Wrong operator class:* `<=>` with `vector_l2_ops` does not use the index; check with `EXPLAIN`.
  - *Filters plus an approximate index return fewer than k rows:* use iterative scans, pre-filtering indexes or
    partitions, and assert the row count in tests.
  - *AND semantics in full-text search:* natural questions match nothing; use OR (or `websearch_to_tsquery` for
    user-typed syntax) and rank.
  - *IVFFlat built on an empty or tiny table:* its lists are learned from whatever rows exist; build after loading.
  - *Out of shared memory* on index builds in Docker: set `shm_size`.
  - *Mixed embeddings* after a model change: hash the model with the content, or store the model name per row.
- **Defaults that work** (pgvector 0.8; VERIFY (as of 2026-12) in its README):
  - Normalized vectors with `vector_cosine_ops` (or `vector_ip_ops` and `<#>`, slightly cheaper on unit vectors).
  - HNSW `m = 16`, `ef_construction = 64`, `ef_search` 40 to 100, raised until recall@10 against exact is where you
    need it.
  - IVFFlat `lists` ≈ rows / 1000 up to a million rows and ≈ √rows beyond, `probes` ≈ √lists as a start.
  - A generated `tsvector` column with a GIN index, an OR query and RRF with $k_{\text{rrf}} = 60$ over the top 30 to
    100 of each list.
  - Ingestion in batches, one transaction per document, idempotent by content hash.

## Exercises

Save your work to `my-work/I/i2_2_postgres_pgvector.md` (and `.py`) and ask for a review.

1. **By hand:** (a) With the worked example's three chunks, compute BM25 for the query "vacuum table" and rank the
   chunks. (b) Recompute $D_1$'s score for "vacuum" with $b = 0$, and say in one sentence what changed and why.
   (c) Fuse three lists with RRF ($k_{\text{rrf}} = 60$): vector $[A, B, C, D]$, full-text $[C, E, A]$, BM25
   $[E, C, F]$. Give the top 3 with their scores. (d) An IVF index has $N = 1{,}000{,}000$ vectors and $L = 1{,}000$
   lists of equal size. How many distance computations does a query make with $p = 10$, and what fraction of an exact
   scan is that?
2. **Code:** Tune the hybrid search and test a cheaper index. (a) Implement weighted RRF, $\sum_\ell w_\ell / (k_{\text{rrf}}
   + r_\ell)$, and sweep $k_{\text{rrf}} \in \{1, 10, 60, 200\}$ and the full-text weight $w \in \{0.5, 1, 2\}$ (vector
   weight 1) on the dev questions; report recall@5 overall and on the identifier questions in a table. (b) Add a
   `halfvec(384)` column holding the same embeddings, build an HNSW index on it (`halfvec_cosine_ops`), and compare
   its size and recall@10 against exact search (on the full-precision column) with the `vector` HNSW index, at
   `ef_search` 40. Would you ship the half-precision index? Say why with your numbers.
3. **Think:** A multi-tenant SaaS will store 50 million chunks for 2,000 customers (from 100 to 5 million chunks each)
   in pgvector, and every query is filtered to one customer. Design the table layout and indexes: one shared HNSW
   index with iterative scans, partitions by customer (hash or list), partial indexes for the largest customers, or
   exact search for small ones. Estimate the memory an HNSW index over 50 million 384-dimensional float32 vectors needs
   (vectors only, then say what the graph adds), say what you would monitor, and how you would re-embed everything
   when the model changes without downtime.

## Takeaways

1. pgvector adds a `vector` type, distance operators and two approximate indexes to the Postgres you know; store
   chunks with their embedding, heading path and a generated `tsvector`, and ingest idempotently by a hash that
   includes the model.
2. Exact search (`ORDER BY embedding <=> q LIMIT k`) is correct and fast enough for thousands of rows; it matched
   NumPy exactly.
3. IVFFlat is k-means plus "search the nearest `probes` lists" (the NumPy version gave the same curve: 0.59 recall@10
   at 1 probe, 0.94 at 8); HNSW is a layered graph searched with an `ef_search` candidate list (0.97 to 1.0 here).
   Recall against exact search is a setting you choose and test.
4. A `WHERE` filter on an approximate index can return fewer rows than the `LIMIT` with no error (7 of 10 here);
   iterative scans, pre-filtering and partitioning fix it.
5. Full-text search wins on identifiers, vector search on paraphrases; use OR queries, know that `ts_rank` is not BM25,
   and fuse with reciprocal rank fusion, which uses ranks only (hybrid had the best recall@5, 0.886).

**What builds on this:** [I2.3](i2_3_rag_pipeline.md) (hybrid retrieval as the first stage of the pipeline);
[I2.4](i2_4_rag_evals.md) (intervals on these recall numbers); [I3.1](i3_1_agents.md) (agent memory in pgvector);
[I4.4](i4_4_caching.md) (a semantic cache in pgvector); P7 (this schema and these queries).

**References:** pgvector README, https://github.com/pgvector/pgvector (VERIFY (as of 2026-12) link, settings and limits).
Y. A. Malkov and D. A. Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable
Small World graphs", IEEE TPAMI 2020 (arXiv 2016). H. Jégou, M. Douze and C. Schmid, "Product Quantization for Nearest
Neighbor Search", IEEE TPAMI 2011 (the inverted-file idea). S. Robertson and H. Zaragoza, "The Probabilistic Relevance
Framework: BM25 and Beyond", Foundations and Trends in IR, 2009. G. V. Cormack, C. L. A. Clarke and S. Büttcher,
"Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods", SIGIR 2009. PostgreSQL 18
documentation, chapter 12 "Full Text Search" (VERIFY link).
