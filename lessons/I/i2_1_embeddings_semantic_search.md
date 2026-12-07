# I2.1 Embedding models and semantic search: chunking strategies and similarity search

**Core** · Part I, week I2 (course week 25) · ~1.5 h · Lab:
[`labs/I/i2_1_embeddings_semantic_search.py`](../../labs/I/i2_1_embeddings_semantic_search.py)

## Why it matters

Every RAG system, semantic cache, deduplicator and "related articles" box starts the same way: turn text into vectors
and find the nearest ones. Two decisions made here limit everything downstream: which model makes the vectors, and how
documents are cut into the pieces that get embedded. If the passage that answers a question is never retrieved, no
reranker, prompt or bigger model can recover it. Teams usually pick both by default ("use the popular model, 512-token
chunks") and never measure. This lesson measures both on a real documentation corpus with a golden set of questions,
and the results are not the ones you would guess.

## Prerequisite check

- Can you compute a dot product, an L2 norm and a cosine similarity by hand? If not, revisit [A1.5](../A/a1_5_vectors.md).
- Can you build TF-IDF vectors and say why they are sparse? If not, revisit [E1.2](../E/e1_2_bow_tfidf.md).
- Do you know why word vectors put similar words close together, and what averaging them loses? If not, revisit
  [E1.3](../E/e1_3_word2vec.md) and [E1.4](../E/e1_4_static_embeddings_bias.md).
- Do you know what an encoder like BERT outputs (one vector per token) and what mean pooling is? If not, revisit
  [F2.1](../F/f2_1_bert_gpt_t5.md).
- Can you define recall@k? If not, revisit [B6.2](../B/b6_2_ranking_metrics.md).

## Intuition

**An embedding model maps a text to one fixed-length vector**, here 384 numbers, so that texts with similar meaning get
vectors pointing in similar directions. **Semantic search** embeds every chunk of your documents once, embeds each
question when it arrives, and returns the chunks whose vectors are closest to the question's. That is
**nearest-neighbour search**, also called **dense retrieval** because the vectors are dense (every number is used),
unlike TF-IDF's sparse vectors where almost every entry is zero.

Two kinds of model can do this. A model trained only to fill in masked words (BERT, F2.1) produces token vectors that
are useful for classification after fine-tuning, but the *average* of its token vectors is a poor similarity
signal. A **sentence embedding model** (here `all-MiniLM-L6-v2`) is the same kind of encoder, fine-tuned on millions of
pairs of texts that belong together (a question and its answer, two paraphrases) so that the cosine between their
pooled vectors is high, and the cosine to unrelated texts is low. It is called a **bi-encoder**: the question and the
chunk are encoded *separately*, which is what lets you embed the chunks once in advance. (I2.3 meets the
**cross-encoder**, which reads both together: better, but nothing can be precomputed.)

**Why chunk at all?** Three reasons. The embedder has a maximum input length (256 tokens for this model; the rest is
silently dropped). One vector for a whole 10,000-word page averages many topics into mush. And the chunks you retrieve
are what you paste into the LLM's prompt (I2.3), so their size sets your context budget. **Chunking** is therefore a
design choice with a measurable effect, and there are three common strategies:

- **Fixed windows:** every 256 tokens, with 50 tokens of overlap so a sentence cut at one edge appears whole in the
  neighbour. Simple, ignores structure, may cut mid-word.
- **Sentence groups:** split into sentences and pack whole sentences up to a size limit. Never cuts a sentence.
- **Structure-aware:** split on headings first, then pack whole paragraphs; a chunk never crosses a heading and knows
  its **heading path** ("Resource Consumption > Memory").

**How do you score retrieval when chunking changes?** If the golden set said "the answer is chunk 17", a new chunker
would invalidate every label. So each golden question here names its evidence as a document plus a short exact
**evidence string** from it ("The default value is four megabytes (4MB)"). A chunk is relevant if it contains the
evidence string whole. The same golden set then scores any chunker, and an evidence string split across two chunks
counts as a miss, which is the right penalty: neither chunk alone contains the answer.

> **Bridge:** an embedding column is like a generated `tsvector` column (I2.2): a computed representation of the text
> that you store and index for search. **Where it breaks:** a `tsvector` is deterministic and exact, so a match is a
> match. An embedding is a lossy learned summary: there is no "match", only "closer", two texts can be close for the
> wrong reason (same topic, opposite meaning), and changing the model changes every vector, so you must re-embed the
> whole corpus and can never mix vectors from two models in one index.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $n$ | number of chunks | int |
| $d$ | embedding dimension (384 here) | int |
| $\mathbf{E}$ | chunk embeddings, one row per chunk | `(n, d)` |
| $\mathbf{e}_i$ | embedding of chunk $i$ | `(d,)` |
| $\mathbf{q}$ | embedding of the question | `(d,)` |
| $\mathbf{s}$ | similarity of the question to every chunk | `(n,)` |
| $\mathbf{h}_t$, $m_t$ | encoder output vector at token $t$, and the attention mask (1 for a real token, 0 for padding) | `(d,)`, scalar |
| $T$ | tokens in the input | int |
| $\mathcal{R}_q$ | the question's evidence strings | set |
| $\mathcal{T}_k$ | the top $k$ chunks returned | set |

**Pooling.** The encoder returns one vector per token, $\mathbf{h}_1, \dots, \mathbf{h}_T$. **Mean pooling** averages
the real tokens and ignores padding:

$$\mathbf{e} = \frac{\sum_{t=1}^{T} m_t \mathbf{h}_t}{\sum_{t=1}^{T} m_t} \qquad \text{shape } (d,).$$

**Cosine similarity and why we normalize.** The cosine of the angle between two vectors (A1.5) is

$$\cos(\mathbf{q}, \mathbf{e}) = \frac{\mathbf{q}^\top \mathbf{e}}{\lVert\mathbf{q}\rVert_2 \, \lVert\mathbf{e}\rVert_2}.$$

It measures direction only. A raw dot product $\mathbf{q}^\top\mathbf{e}$ also grows with the length of $\mathbf{e}$, so
a chunk with a long vector would win against a better-aimed short one. If we divide every vector by its norm once,
when we store it ($\hat{\mathbf{e}} = \mathbf{e} / \lVert\mathbf{e}\rVert_2$, so $\lVert\hat{\mathbf{e}}\rVert_2 = 1$),
the denominator becomes $1 \times 1$ and

$$\cos(\mathbf{q}, \mathbf{e}) = \hat{\mathbf{q}}^\top \hat{\mathbf{e}}.$$

So for unit vectors, cosine *is* the dot product, and scoring every chunk is one matrix-vector product:
$\mathbf{s} = \hat{\mathbf{E}}\hat{\mathbf{q}}$, `(n, d)` times `(d,)` gives `(n,)`. The same holds for Euclidean
distance: $\lVert\hat{\mathbf{q}} - \hat{\mathbf{e}}\rVert_2^2 = \hat{\mathbf{q}}^\top\hat{\mathbf{q}} -
2\hat{\mathbf{q}}^\top\hat{\mathbf{e}} + \hat{\mathbf{e}}^\top\hat{\mathbf{e}} = 1 - 2\cos + 1 = 2 - 2\cos$, a
decreasing function of the cosine, so the nearest chunk by distance is the most similar chunk by cosine. That is why a
vector database's "cosine", "inner product" and "L2" options rank unit vectors identically.

**Top $k$ without sorting everything.** Sorting $\mathbf{s}$ costs $O(n \log n)$. `np.argpartition` finds the $k$
largest in $O(n)$ without ordering them; you then sort only those $k$. For a batch of $m$ questions, $\mathbf{S} =
\hat{\mathbf{Q}}\hat{\mathbf{E}}^\top$ is `(m, d)` times `(d, n)`, giving `(m, n)`. Brute force costs $n \cdot d$
multiplications per question: 622 × 384 ≈ 240,000 here, well under a millisecond. It becomes a problem at tens of
millions of chunks, which is what the approximate indexes of I2.2 are for.

**Recall@k with evidence strings.** For one question,

$$\text{recall@}k = \frac{\lvert \{ r \in \mathcal{R}_q : \text{some chunk in } \mathcal{T}_k \text{ contains } r \} \rvert}{\lvert \mathcal{R}_q \rvert},$$

averaged over the answerable questions (an unanswerable question has $\mathcal{R}_q = \emptyset$ and is scored in I2.4
by whether the system refuses).

**What the sentence model was trained to do.** Given a batch of $B$ matching pairs (question $i$, passage $i$), the
usual training loss (a **contrastive loss**, often called in-batch negatives) treats the other $B - 1$ passages as wrong
answers and asks the model to pick the right one:

$$\ell_i = -\log \frac{\exp(\cos(\mathbf{q}_i, \mathbf{p}_i) / \tau)}{\sum_{j=1}^{B} \exp(\cos(\mathbf{q}_i, \mathbf{p}_j) / \tau)},$$

a softmax cross-entropy ([A6.4](../A/a6_4_entropy_cross_entropy_kl.md), [C1.4](../C/c1_4_stable_softmax_cross_entropy.md)) over cosines, where $\tau$ is a small temperature (around 0.05) that sharpens the
softmax. Minimizing it pulls matching pairs together and pushes everything else apart. Plain BERT never saw this
objective: its pooled vectors all point in roughly the same direction (the lab measures an average cosine of 0.85
between random chunks), so cosine differences between them are small and mostly noise. This property is called
**anisotropy**.

## Worked example by hand

Three chunks with $d = 3$, and a question $\mathbf{q} = (0, 1, 1)$:

$$\mathbf{e}_0 = (3, 4, 0), \quad \mathbf{e}_1 = (1, 0, 1), \quad \mathbf{e}_2 = (0, 2, 2).$$

1. **Norms:** $\lVert\mathbf{e}_0\rVert = \sqrt{9 + 16 + 0} = 5$, $\lVert\mathbf{e}_1\rVert = \sqrt{1 + 0 + 1} = 1.4142$,
   $\lVert\mathbf{e}_2\rVert = \sqrt{0 + 4 + 4} = 2.8284$, $\lVert\mathbf{q}\rVert = \sqrt{2} = 1.4142$.
2. **Dot products:** $\mathbf{q}^\top\mathbf{e}_0 = 0 + 4 + 0 = 4$, $\mathbf{q}^\top\mathbf{e}_1 = 0 + 0 + 1 = 1$,
   $\mathbf{q}^\top\mathbf{e}_2 = 0 + 2 + 2 = 4$. Chunks 0 and 2 tie.
3. **Cosines:** $4 / (5 \times 1.4142) = 0.5657$; $1 / (1.4142 \times 1.4142) = 0.5$; $4 / (2.8284 \times 1.4142) =
   4/4 = 1.0$. Chunk 2 points exactly the way the question does; chunk 0 only looked as good because its vector is long.
4. **Top 2** by cosine: chunks 2 then 0.
5. **Recall:** suppose the question has two evidence strings, one in chunk 2 and one in chunk 1. The top 1 (chunk 2)
   covers one of two: recall@1 = 0.5. The top 2 (chunks 2 and 0) still covers only one: recall@2 = 0.5.

```text
== worked example by hand ==
norms [5.0, 1.4142, 2.8284], query norm 1.4142
cosine scores [0.5657, 0.5, 1.0]
raw dot products [4.0, 1.0, 4.0]  <- a long vector wins without normalizing
top-2 chunks by cosine: [2, 0]; if the relevant chunks are {2, 1}, recall@1 = 0.50, recall@2 = 0.50
```

## Key plot

![Left: recall@5 on 22 dev questions over structure chunks: TF-IDF 0.77, averaged GloVe 0.23, mean-pooled DistilBERT 0.30, MiniLM sentence embedder 0.70. Right: MiniLM recall@5 by chunker: fixed 256/50 windows 0.84 plain and 0.82 with a heading header, sentence groups 0.84, structure-aware 0.70 plain and 0.73 with the header](img/i2_1_recall_by_embedder_chunker.png)

Left: the model trained for similarity (MiniLM) is far ahead of raw DistilBERT pooling and averaged word vectors, but
plain TF-IDF beats it on these technical docs. Right: on this corpus the fixed and sentence windows retrieve better
than structure-aware chunks, and adding the heading path helps only where it does not push text past the model's
256-token limit. With 22 questions, one question is 0.045 of recall, so differences under about 0.1 may be noise; I2.4
adds the intervals.

## From scratch in NumPy

**The corpus and the golden set.** The lab downloads 34 pages of the PostgreSQL 18 documentation (PostgreSQL Licence;
VERIFY (as of 2026-12)) into `data/pg_docs_18/` and converts each HTML page to text, keeping headings as `#` lines and
table rows as `cell | cell`. The golden set, [`labs/I/rag/golden_pgdocs.jsonl`](../../labs/I/rag/golden_pgdocs.jsonl),
was written by hand before any retrieval code existed: 44 questions, each with a reference answer, its evidence
strings, a type (single passage, multi-passage, identifier, unanswerable) and a split fixed once with a seed (26 dev,
18 test). The labs only ever use dev; test is for the P7-style final run in I2.4. The lab first checks that every
evidence string exists in its document, so a documentation update cannot silently break the labels:

```text
== data: the corpus and the golden set ==
34 documents, 86,679 words; source https://www.postgresql.org/docs/18/
golden set: 44 questions, dev 26 (22 answerable), test 18; every evidence string found in its document: OK
dev by type: {'identifier': 4, 'multi': 2, 'single': 16, 'unanswerable': 4}
example: 'What is the default value of work_mem?' -> evidence in runtime-config-resource: 'The default value is four megabytes (4MB)'
```

To run every I2 lab on your own P7 corpus, set `RAG_CORPUS_DIR` to a folder of `.md` or `.txt` files and `RAG_GOLDEN`
to your golden set in the same JSON-lines format.

**Three chunkers.** All three count tokens with the embedding model's own tokenizer, because that is the length limit
that matters. `fixed_chunks` tokenizes the whole page with `return_offsets_mapping=True`, which gives each token's
character span, so a window of tokens maps back to an exact slice of the original text (decoding the tokens instead
would lowercase it). The window is 254 text tokens, so with the model's `[CLS]` and `[SEP]` it is exactly 256.
`structure_chunks` splits on headings, then `pack` joins whole paragraphs while the total stays under 224 tokens (room
for a header), cutting a paragraph only if it alone is too long. `sentence_chunks` drops the headings, splits on
sentence ends, and packs sentences the same way. Each chunk records its document, its position and its heading path:

```text
== from scratch: three chunkers ==
fixed 256/50 :  622 chunks, text tokens mean 248.0, max 255; dev evidence strings inside one chunk: 24/24
sentences    :  619 chunks, text tokens mean 200.2, max 224; dev evidence strings inside one chunk: 24/24
structure    :  784 chunks, text tokens mean 158.0, max 224; dev evidence strings inside one chunk: 24/24
```

(The fixed windows' maximum is 255, not 254: re-tokenizing a cut-out slice can produce one more token at its edge.)

**Brute-force search.** Three small functions do all the work: `normalize` divides each row by its norm, `top_k` runs
one matrix product and `argpartition`, and `recall_at_k` applies the formula above:

```python
def top_k(Q: FloatArray, E: FloatArray, k: int) -> IntArray:
    """Indices of the k most similar rows of E for each query. Q (m, d), E (n, d), both unit rows -> (m, k)."""
    S = Q @ E.T                                            # (m, n) cosine similarities
    part = np.argpartition(-S, kth=k - 1, axis=1)[:, :k]   # (m, k) the k best, unordered
    order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)         # (m, k) best first
```

**Four embedders over the same 784 structure chunks.** TF-IDF (E1.2) with scikit-learn's `TfidfVectorizer`, whose rows
are already L2-normalized, so the sparse product is the cosine. Averaged GloVe 100-d word vectors (E1.4; a pretrained
stand-in for your E1.3 word2vec). DistilBERT, the F2.1 encoder, mean-pooled with the formula above (reading the first
128 tokens of each chunk to keep the CPU run short). And `all-MiniLM-L6-v2` with exactly the same pooling code:
the only difference from DistilBERT is how the weights were trained.

```text
== from scratch: four ways to embed the same chunks ==
TF-IDF: vocabulary 5,495 terms, sparse vectors; recall@5 = 0.773
GloVe mean: 400,000 words x 100 dims; recall@5 = 0.227
DistilBERT mean-pooled (first 128 tokens): 768 dims, never trained for similarity; recall@5 = 0.295
all-MiniLM-L6-v2 by hand (mean pool + normalize): 384 dims; recall@5 = 0.705
anisotropy, mean cosine between random chunk pairs: DistilBERT 0.847, MiniLM 0.165
~ TF-IDF             embedding time   0.1 s
~ GloVe mean         embedding time   0.5 s
~ DistilBERT mean    embedding time  55.0 s
~ MiniLM (sentence)  embedding time  28.9 s
```

Read it in three steps:

1. **Training objective beats size.** DistilBERT has 66M parameters and 768 dimensions; MiniLM has 22M and 384. MiniLM
   wins 0.705 to 0.295 because it was trained with the contrastive loss. The anisotropy line shows why raw DistilBERT
   fails: any two random chunks have cosine 0.847 on average, so every chunk looks "similar" to every question and the
   ranking is decided by small, meaningless differences. MiniLM's random pairs average 0.165: unrelated texts really
   are far apart.
2. **Averaged word vectors lose too much.** Averaging GloVe vectors over a 150-token chunk washes out the few words that
   matter ("work_mem" is not even in GloVe's vocabulary as one word), and the result is dominated by common words.
3. **TF-IDF wins here, and that is a real finding.** Questions about documentation reuse the documentation's exact
   words (`work_mem`, `VACUUM FULL`, `jsonb`, `23505`), which is what TF-IDF matches. A small general-purpose embedder
   has no special knowledge of `hash_mem_multiplier`. This is the case for hybrid search, which I2.2 builds: run both
   and fuse the rankings. Never assume the dense model wins; measure it against TF-IDF (or BM25) on your own questions.

## With sentence-transformers

The library does the same three steps: a `Transformer` module, a `Pooling` module (mean) and a `Normalize` module. The
lab checks that `encode()` returns the vectors built by hand, then shows a real query:

```text
== with sentence-transformers ==
max_seq_length 256 tokens; modules: ['Transformer', 'Pooling', 'Normalize']
embeddings of 256 chunks and 22 questions match sentence-transformers' encode(): OK
query: 'What is the default value of work_mem?'
  1. 0.630 [runtime-config-resource] 'Resource Consumption > Memory': 'Sets the base maximum amount of memory to be used by a query operation'
  2. 0.516 [runtime-config-resource] 'Resource Consumption > Memory': 'Consider increasing hash_mem_multiplier in environments where spilling'
  3. 0.508 [runtime-config-resource] 'Resource Consumption > Memory': 'Specifies the maximum amount of memory to be used by maintenance opera'
```

The top chunk is the `work_mem` paragraph, which says "The default value is four megabytes (4MB)". Notice that the
chunk starts with "Sets the base maximum amount of memory": the name `work_mem` is on a line above, in the previous
block. The absolute numbers (0.630) mean nothing on their own; only the ranking does, and a cosine of 0.5 can be
relevant for one model and noise for another, which is why a fixed similarity threshold ("return nothing below 0.6")
must be tuned per model.

**Chunking compared.** The lab embeds each chunker's output with MiniLM, then again with the title and heading path
prepended to each chunk's text (a **contextual header**, `"Resource Consumption > Memory\n\n<text>"`), and counts how
many tokens the 256-token limit cuts off:

```text
== chunking: three strategies, with and without a heading header ==
fixed 256/50 : recall@5 plain 0.841, with header 0.818; tokens cut by the 256-token limit: plain 9, with header 3370
sentences    : recall@5 plain 0.841; tokens cut by the 256-token limit: 0
structure    : recall@5 plain 0.705, with header 0.727; tokens cut by the 256-token limit: plain 0, with header 0
```

Three lessons are in these six numbers:

- **Bigger chunks win at a fixed $k$, partly unfairly.** Fixed windows average 248 tokens and structure chunks 158, so
  the top 5 fixed windows carry about 1,240 tokens of text and the top 5 structure chunks about 790. More text in the
  top $k$ means more chances to contain the evidence. A fair comparison fixes the *token budget*, not $k$ (exercise 2).
  Bigger chunks also cost more prompt tokens per retrieved chunk in I2.3, and their one vector averages more topics.
- **A header helps only if it fits.** The fixed windows already fill the 256-token limit, so the header pushed 3,370
  tokens of chunk text past the end, where the model silently drops them, and recall fell. On structure chunks, which
  left room for it, the header added context and recall rose slightly. Silent truncation is a real production bug:
  nothing errors, the tail of each chunk is just never embedded.
- **Sentence groups tie fixed windows** with no overlap and no cut sentences, at the same chunk count.

**Three failures by eye.**

```text
== three failures by eye ==
1. answer split across chunks: 256/50 windows cut 0 of 42 evidence strings (dev and test); 64-token windows cut 0 with a 16-token overlap and 7 with none
   'What kinds of comparisons can a hash index handle?': evidence 'such indexes can only handle simple equality comparisons'
   window 6 ends  ...'h code derived from the value of the indexed column. Hence, such index'
   window 7 starts 'es can only handle simple equality comparisons. The query planner will'...
2. a chunk with no context: the plain text of the chunk holding 40001 starts
   '3B000 | savepoint_exception 3B001 | invalid_savepoint_specification Class 3D — Invalid Cat'
   its header adds: 'Appendix A. PostgreSQL Error Codes'
3. a table broken up: the error-code table spans 16 structure chunks; the column header row 'Error Code | Condition Name' is in 1 of them
```

1. **A split answer.** With 256-token windows and a 50-token overlap no evidence string was cut, because each is shorter
   than the overlap. With small windows and no overlap, 7 of 42 were cut, and the example shows a token window
   cutting even a word in half ("index" | "es"). The overlap exists exactly for this.
2. **A chunk with no context.** The chunk holding `40001 | serialization_failure` is a list of codes that never says
   "error code"; only its heading path does. Without a header, a question that says "SQLSTATE" has nothing to match.
3. **A table broken in half.** The error-code table spans 16 chunks and only the first has the column names. For tables,
   repeat the header row in every chunk, or keep a table whole as one chunk if it fits.

## In practice

- **When to use it:**
  - Dense retrieval when users paraphrase ("how do I stop VACUUM blocking writes" against docs that say "lock
    mode"), across languages (with a multilingual model), and for short texts such as FAQ entries and support tickets.
  - Lexical search (TF-IDF, BM25, Postgres full-text) for identifiers, error codes, function and config names, part
    numbers. In practice you run both (I2.2).
  - Brute-force NumPy or exact SQL search up to roughly a million vectors per query batch on a server; an approximate
    index (I2.2) beyond that or when latency must be very low.
- **Failure modes:**
  - *Silent truncation:* chunks longer than the model's maximum lose their tail. Count tokens with the model's own
    tokenizer and log any chunk over the limit.
  - *Raw encoder pooling:* mean-pooled BERT or the last token of a decoder used as a search embedding. Spot it by a high
    average cosine between random texts.
  - *Mixed models:* vectors from two models or two versions in one table give meaningless cosines. Store the model name
    and revision with the vectors and re-embed everything on a change.
  - *Lost context:* chunks that do not say what they are about (tables, lists, "it" sentences). Add the heading path.
  - *Asymmetric models used symmetrically:* some models expect a prefix such as "query: " on questions and "passage: "
    on documents (VERIFY in the model card). Without it, recall drops with no error.
  - *Tuning on the test questions:* choose the chunker and model on dev only (B1.4).
- **Defaults that work:**
  - A small sentence-embedding model (384–768 dimensions) as a baseline, normalized vectors, cosine or inner product;
    compare at least one larger open model or a provider's embedding API on your golden set before paying for one
    (VERIFY (as of 2026-12) names, dimensions and prices).
  - Chunks of 200–500 tokens with 10–20% overlap, never longer than the model's limit including any header.
  - Heading path stored with every chunk, and prepended for embedding when it fits.
  - A golden set with evidence strings, so chunking can change without relabelling; recall@5 and recall@10 tracked per
    change.

## Exercises

Save your work to `my-work/I/i2_1_embeddings_semantic_search.md` (and `.py`) and ask for a review.

1. **By hand:** (a) Normalize $\mathbf{e} = (2, 0, 1, 2)$ and $\mathbf{q} = (1, 1, 0, 0)$ and compute their cosine.
   (b) For the same two unit vectors, compute $\lVert\hat{\mathbf{q}} - \hat{\mathbf{e}}\rVert_2^2$ directly, and check it
   equals $2 - 2\cos$. (c) A question has three evidence strings. The top 5 chunks contain the first string twice and
   the third once. What is recall@5? What would precision@5 be if exactly those three chunks are relevant? (d) A chunk
   has 230 text tokens and you prepend a 30-token header. With a 256-token model limit, how many tokens of the chunk
   are never embedded, and which ones?
2. **Code:** Make the chunking comparison fair. Write `recall_at_budget(ranked, chunks, items, budget)`: walk each
   question's ranking from the top, keep chunks while the total text tokens stay within `budget`, and score the
   evidence covered by the kept chunks. Compare at budgets of 500 and 1,000 tokens: fixed windows 256/50 and 128/25,
   structure chunks with limits 224 and 112, and sentence groups at 224, each with MiniLM, plain and with the header.
   Which chunker wins at equal budget, and does the answer change from the lab's recall@5 ranking? Include a table and
   two sentences on why.
3. **Think:** You are choosing the embedding setup for P7 and expect the corpus to grow to 2 million chunks in a year.
   Compare a small local model (384 dimensions) with a provider's embedding API (say 1,536 dimensions, priced per
   token; VERIFY (as of 2026-12) real prices) on: recall on your golden set, cost to embed the corpus and each query,
   storage and index memory in Postgres, latency, data leaving your network, and what happens when the provider
   retires the model. Then describe how you would migrate from one model to another without downtime.

## Takeaways

1. An embedding model maps text to one vector; normalize the vectors and cosine becomes a dot product, so scoring all
   chunks is one matrix product and `argpartition` finds the top $k$.
2. A model fine-tuned for similarity with a contrastive loss beats raw BERT pooling by a wide margin; raw encoder
   vectors are anisotropic (random pairs had cosine 0.85), so their ranking is noise.
3. On technical documentation TF-IDF beat the dense model (0.773 versus 0.705 recall@5): measure against a lexical
   baseline, and plan for hybrid search.
4. Chunking moved recall from 0.705 to 0.841 with the same model. Compare chunkers at equal token budget, never exceed
   the model's length limit (the header cost 3,370 silently dropped tokens), and keep heading paths with chunks.
5. A golden set with evidence strings instead of chunk ids scores any chunker without relabelling, and makes a split
   answer count as the miss it is.

**What builds on this:** [I2.2](i2_2_postgres_pgvector.md) (storing these vectors in Postgres, approximate indexes and
hybrid search); [I2.3](i2_3_rag_pipeline.md) (retrieval as the first stage of RAG, and the cross-encoder);
[I2.4](i2_4_rag_evals.md) (intervals on recall@k and the rest of the metrics); [I3.1](i3_1_agents.md) (long-term
memory by similarity); [I4.4](i4_4_caching.md) (a semantic cache keyed by question embeddings).

**References:** N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", EMNLP 2019.
V. Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering", EMNLP 2020. K. Ethayarajh, "How
Contextual are Contextualized Word Representations?", EMNLP 2019 (anisotropy). Sentence-Transformers documentation,
https://www.sbert.net/ (VERIFY link). Model card of `sentence-transformers/all-MiniLM-L6-v2` on Hugging Face (VERIFY
(as of 2026-12) its training data and limits). PostgreSQL 18 documentation, https://www.postgresql.org/docs/18/ (VERIFY
link and licence).
