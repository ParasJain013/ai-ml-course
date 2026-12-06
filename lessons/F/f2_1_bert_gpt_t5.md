# F2.1 Encoder, decoder and encoder–decoder models: BERT (masked LM) versus GPT (causal LM) versus T5

**Core** · Part F, week F2 (course week 22) · ~1.5 h · Lab:
[`labs/F/f2_1_bert_gpt_t5.py`](../../labs/F/f2_1_bert_gpt_t5.py)

## Why it matters

"Transformer" names three model families that share the same block and differ in two choices: which tokens each
token may attend to (the mask), and what the model is trained to predict (the objective). The choice decides what the
model is good for. Encoders like BERT produce one vector per token that sees the whole input, which suits
classification, search embeddings and reranking. Decoders like GPT generate text. Encoder–decoders like T5 turn one
text into another. When you pick an embedding model for RAG (I2.1), a reranker, or a model for a classification
service, or when an interviewer asks "why not just use GPT for this?", the answer comes from this lesson.

## Prerequisite check

- Can you write attention with a boolean mask, and say what the causal mask does? If not, revisit
  [F1.1](f1_1_self_attention.md).
- Do you remember the encoder–decoder seq2seq model, its cross-attention and teacher forcing? If not, revisit
  [E2.3](../E/e2_3_seq2seq.md) and [E2.4](../E/e2_4_bahdanau_attention.md).
- Can you train and cross-validate a logistic regression on fixed features? If not, revisit
  [B2.1](../B/b2_1_logistic_regression.md).
- Do you know the TF-IDF baseline and its accuracy on IMDB? If not, revisit [E1.2](../E/e1_2_bow_tfidf.md).

## Intuition

**Same block, three masks.** Every model here stacks F1.2's block: attention, MLP, residuals, LayerNorm. Only the mask
differs:

- **Encoder (BERT): bidirectional.** Every token attends to every token, left and right. Token 5's output vector
  "knows" the whole sentence. But such a model cannot be trained to predict the next token: the answer is visible.
- **Decoder (GPT): causal.** Token $t$ attends to tokens $1..t$ only (F1.1). Each position can be trained to predict
  the next token, and the model can generate. The price: a position's vector summarizes only what came before it.
- **Encoder–decoder (T5, the original transformer): both, plus cross-attention.** A bidirectional encoder reads the
  input. A causal decoder writes the output, and each decoder layer has an extra **cross-attention** sublayer whose
  queries come from the decoder and whose keys and values come from the encoder's final states. Every output token can
  look at the whole input and at the output so far.

**Each mask needs its own objective.**

- **Causal LM** (GPT): predict every next token. Every position is a training example.
- **Masked LM** (BERT): hide 15% of the tokens and predict them from both sides. Only the hidden positions are
  training examples, so BERT learns from 15% of its tokens per pass, against GPT's 100%.
- **Span corruption** (T5): replace random spans of the input with sentinel tokens (`<extra_id_0>`, ...); the decoder
  outputs only the missing spans, each after its sentinel. The decoder's output is short, so training is cheap.

**Which to use.**

- **Classification, tagging, retrieval embeddings, reranking:** encoders. Every position has seen the whole input.
- **Open-ended generation and chat:** decoders. They are also what scaled best, so today's general-purpose LLMs are
  decoders, and they do classification too when prompted or fine-tuned.
- **Input-to-output transformations** (translation, summarization) where the input is long and the output short:
  encoder–decoders do well. The encoder reads the input once, bidirectionally.

> **Bridge:** the three are one service compiled with different feature flags: the same handler code (the block)
> behind a different access policy. The encoder's policy is "every request may read the whole document". The
> decoder's is "a request may read only rows written before it", like a query against a point-in-time snapshot.
> Cross-attention is a join from the output table to the input table. **Where it breaks:** a feature flag can be
> flipped at runtime. A trained model cannot switch: BERT's weights were learned with bidirectional attention, so
> masking them causally does not give you a working generator.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{X}$ | input (source) token vectors | `(T_s, d)` |
| $\mathbf{Y}$ | output (target) token vectors in the decoder | `(T_t, d)` |
| $\mathbf{M}$ | boolean mask, True = may attend | `(T_q, T_k)` |
| $\mathcal{M}$ | set of positions selected for masked-LM | subset of $\{1..T\}$ |
| $\tilde{x}$ | corrupted input sequence | length $T$ |
| $\mathbf{H}$ | final hidden states of a model | `(T, d)` |

**Attention with a mask** (F1.1): $\operatorname{softmax}\big(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k} + \text{mask}\big)\mathbf{V}$,
where the mask adds 0 where $M_{ij}$ is True and $-\infty$ where it is False. The three cases:

- encoder self-attention: $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ from $\mathbf{X}$, $M_{ij} = 1$ for all $i, j$: shape `(T_s, T_s)`.
- decoder self-attention: from $\mathbf{Y}$, $M_{ij} = [j \le i]$: lower-triangular `(T_t, T_t)`.
- cross-attention: $\mathbf{Q}$ from $\mathbf{Y}$, $\mathbf{K}, \mathbf{V}$ from the encoder output, $M_{ij} = 1$: shape
  `(T_t, T_s)`, rectangular.

(Padding adds one more mask in practice: no query may attend to a padding key.)

**Causal LM loss** (F1.4): $-\frac{1}{T}\sum_{t=1}^{T}\log p(x_{t+1} \mid x_{\le t})$.

**Masked LM loss** (BERT). Pick each non-special position with probability 0.15 to form $\mathcal{M}$. For each
selected position, replace the token with `[MASK]` with probability 0.8, with a random token with probability 0.1, and
leave it unchanged with probability 0.1. That gives $\tilde{x}$. The loss is the cross-entropy at the selected
positions only:

$$\mathcal{L}_{\text{MLM}} = -\frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \log p(x_i \mid \tilde{x}).$$

Why not always `[MASK]`? `[MASK]` never appears when the model is used later, so the model must also produce good
vectors for ordinary tokens. The 10% random and 10% unchanged cases make it unable to tell which visible tokens are
targets. In code, the non-selected positions get the label $-100$, which PyTorch's `cross_entropy` ignores.

**Span corruption** (T5). Choose about 15% of the tokens in spans of mean length 3. Replace span $k$ by the sentinel
`<extra_id_k>` in the input. The target is each sentinel followed by the tokens it replaced, ending with one extra
sentinel. The decoder is trained with the causal LM loss on that short target, conditioned on the encoder's reading of
the corrupted input.

**Frozen-feature classification.** Run a pretrained model, keep its last-layer states $\mathbf{H}$, shape `(T, d)`,
and reduce them to one vector per text: the first position (`[CLS]` for BERT), the last real position (for a causal
model, the only one that has seen the whole text), or the mean over real positions. Then fit logistic regression
(B2.1) on those vectors. Nothing in the transformer is trained, which makes this a cheap probe of what its features
contain.

## Worked example by hand

**The masks** for the source "the cat sat" and the target "le chat assis":

```text
== worked example by hand: three masks ==
bidirectional (encoder self-attention): rows = queries ['the', 'cat', 'sat'], columns = keys ['the', 'cat', 'sat']
     the [1, 1, 1]
     cat [1, 1, 1]
     sat [1, 1, 1]
causal (decoder self-attention): rows = queries ['le', 'chat', 'assis'], columns = keys ['le', 'chat', 'assis']
      le [1, 0, 0]
    chat [1, 1, 0]
   assis [1, 1, 1]
cross-attention (decoder queries x encoder keys): rows = queries ['le', 'chat', 'assis'], columns = keys ['the', 'cat', 'sat']
      le [1, 1, 1]
    chat [1, 1, 1]
   assis [1, 1, 1]
```

"le" may look at all of "the cat sat" through cross-attention, but not at "chat" through self-attention: that word has
not been written yet.

**Attention under two masks.** Take 3 tokens with vectors $\mathbf{X} = [[1, 0], [0, 1], [1, 1]]$ and use them
directly as $\mathbf{Q} = \mathbf{K} = \mathbf{V}$, with $d_k = 2$.

- *Bidirectional, row 1:* the query is $[1, 0]$. Its dot products with the three keys are $1, 0, 1$; divided by
  $\sqrt{2}$: $0.7071, 0, 0.7071$. Exponentials: $2.028, 1, 2.028$, sum $5.056$, so the weights are
  $0.4011, 0.1978, 0.4011$. The output is $0.4011[1,0] + 0.1978[0,1] + 0.4011[1,1] = [0.8022, 0.5989]$.
- *Causal, row 1:* only key 1 is allowed, so its weight is 1 and the output is $[1, 0]$.
- *Causal, row 2:* the query $[0, 1]$ sees keys 1 and 2. The scores are $0, 0.7071$; the exponentials $1, 2.028$; the
  weights $0.3302, 0.6698$. The output is $[0.3302, 0.6698]$.
- *Row 3* sees everything under both masks, so it is the same in both.

The mask changed rows 1 and 2 and nothing else:

```text
bidirectional attention output, Q = K = V = X: [[0.8022, 0.5989], [0.5989, 0.8022], [0.7517, 0.7517]]
causal attention output, Q = K = V = X: [[1.0, 0.0], [0.3302, 0.6698], [0.7517, 0.7517]]
cross attention, 2 decoder queries over 3 encoder keys: [[0.708, 0.708], [0.86, 0.424]]
all three match torch scaled_dot_product_attention: OK
```

**The T5 example** from the T5 paper: corrupt "for inviting" and "last" in "Thank you for inviting me to your party last
week ." The input becomes "Thank you `<extra_id_0>` me to your party `<extra_id_1>` week ." and the target
"`<extra_id_0>` for inviting `<extra_id_1>` last `<extra_id_2>`". The decoder writes 6 pieces, not the whole sentence.

## Key plot

![Left: the three 3x3 masks as grids of 1s and 0s; the causal one is lower-triangular. Right: 5-fold accuracy of logistic regression on frozen features for 1,000 IMDB reviews: TF-IDF 0.858, encoder [CLS] 0.789 and mean 0.788, decoder last token 0.692, decoder mean 0.803, decoder first token 0.529](img/f2_1_masks_and_features.png)

The masks are the whole architectural difference. On the right, a decoder's single last position is a poor summary
(0.692), while the encoder's single first position is as good as its mean (0.789 against 0.788). And frozen features
from 128 tokens do not beat TF-IDF on the full review.

## From scratch in NumPy

`attention(Q, K, V, mask)` is F1.1's function with a mask argument; `mask_for(kind, t_q, t_k)` is the one flag that makes
it an encoder, decoder or cross-attention layer, and all three match PyTorch (above).

**Masked-LM corruption**, written from the rule:

```python
for i, t in enumerate(ids):
    if t in special_ids or rng.random() >= 0.15:
        continue
    labels[i] = t                       # predict the original token here, whatever the input shows
    r = rng.random()
    if r < 0.8:
        inputs[i] = MASK_ID
    elif r < 0.9:
        inputs[i] = int(rng.integers(len(tokenizer)))     # random token
    # else: unchanged
```

```text
== from scratch: BERT masked-LM corruption ==
original : ['[CLS]', 'the', 'quick', 'brown', 'fox', 'jumps', 'over', 'the', 'lazy', 'dog', 'while', 'the', 'cat', 'sleeps', 'on', 'the', 'warm', 'mat', '[SEP]']
input    : ['[CLS]', '[MASK]', 'quick', 'brown', '[MASK]', 'jumps', 'over', 'the', '[MASK]', 'dog', 'while', 'the', 'cat', 'sleeps', 'on', 'the', 'warm', 'mat', '[SEP]']
labels   : ['.', 'the', '.', '.', 'fox', '.', '.', '.', 'lazy', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.']
3 of 17 word-piece tokens are prediction targets; the loss ignores the other 16 positions
mine                  : selected 0.157 of tokens; of those [MASK] 0.812, random 0.094, unchanged 0.094
Hugging Face collator : selected 0.147 of tokens; of those [MASK] 0.802, random 0.103, unchanged 0.095
```

Both are random, so they cannot match token for token. What must match are the rates over 6,800 tokens: 15% selected,
and 80/10/10 among those. Both agree within sampling noise.

**Span corruption:**

```text
== from scratch: T5 span corruption ==
original: Thank you for inviting me to your party last week .
input   : Thank you <extra_id_0> me to your party <extra_id_1> week .
target  : <extra_id_0> for inviting <extra_id_1> last <extra_id_2>
random spans [(7, 3)] on a 17-word sentence:
input   : the quick brown fox jumps over the <extra_id_0> the cat sleeps on the warm mat
target  : <extra_id_0> lazy dog while <extra_id_1>
t5-small tokens: original 21, input 19, target 6: the decoder predicts 6 tokens, not 21
```

15% of 17 words is 2.55, which rounds to 3 corrupted words, in one span (3 / mean length 3).

## With Hugging Face

**Fill-mask** with DistilBERT (a 6-layer distilled BERT; Sanh et al., 2019) and **text-to-text** with `t5-small`:

```text
== with Hugging Face: fill-mask and text-to-text ==
'The capital of France is [MASK].': marseille 0.143, nantes 0.090, toulouse 0.088, paris 0.086, lyon 0.077
'This movie was [MASK], I want my money back.': ruined 0.033, canceled 0.031, cancelled 0.027, bullshit 0.021, awesome 0.021
t5-small: 'translate English to German: The house is won'... -> 'Das Haus ist wunderbar.'
t5-small: 'summarize: The transformer replaced recurrent'... -> 'transformer replaced recurrent networks in most language tasks. attention lets every token look at every other token in one step. computation runs in parallel'
```

**Fill-mask.**

- "Paris" comes fourth. A masked LM learned "a French city fits here", and this small model does not reliably store
  the fact. Do not use a fill-mask model as a knowledge base.
- The second sentence shows that its guesses for sentiment are spread thin. Masked LM pretraining does not teach
  sentiment directly; a classifier on top must.

**T5.** It treats every task as text in, text out, with the task named in a prefix. Its summary here mostly copies
sentences. That is common for small summarizers, and it is why summaries need evaluation (J-part), not trust.

**Cross-attention, as shapes.** A teacher-forced pass returns every attention matrix:

```text
teacher-forced pass: encoder states (1, 11, 512), decoder self-attention (1, 8, 6, 6), cross-attention (1, 8, 6, 11) = (batch, heads, target tokens, source tokens)
decoder self-attention above the diagonal (the future): max weight 0.0e+00; cross-attention row sums [1.0, 1.0, 1.0] (every source token visible)
```

The decoder's self-attention is square and causal (exactly zero weight above the diagonal). Cross-attention is
rectangular, `(6 target tokens, 11 source tokens)`, and every row is a distribution over the whole source.

**Frozen features against TF-IDF.** On 1,000 IMDB reviews (first 128 tokens of each), the lab extracts DistilBERT and
DistilGPT-2 states and compares the pooling choices with 5-fold cross-validation. Both models are distilled 6-layer,
768-wide models, which keeps the comparison fair and the run under 5 minutes on the CPU. Logistic regression has a
`StandardScaler` in front, and the TF-IDF vectorizer is fit inside each fold (no leakage, B1.4):

```text
TF-IDF 1-2 grams (E1.2), full review       accuracy 0.858 +/- 0.027
distilbert-base-uncased [CLS] (first token) accuracy 0.789 +/- 0.027
distilbert-base-uncased mean of tokens     accuracy 0.788 +/- 0.025
distilgpt2 last token                      accuracy 0.692 +/- 0.029
distilgpt2 mean of tokens                  accuracy 0.803 +/- 0.020
distilgpt2 first token                     accuracy 0.529 +/- 0.028
(the transformers see only the first 128 tokens; TF-IDF sees the whole review)
distilgpt2's first token sees only itself, so its feature is the same for every review that starts with the same token: distinct first-token features 253 of 1000
```

The honest reading:

1. **One position: the encoder wins clearly.** BERT's first position has attended to the whole review, so it is a
   usable summary (0.789). GPT's last position has also seen the whole text, but its vector is trained to predict the
   *next token*, not to summarize: 0.692. GPT's first position has seen nothing but the first token, so it carries no
   information about the review (0.529, close to the 0.507 of always guessing negative). Only 253 distinct vectors
   exist for 1,000 reviews.
2. **Mean pooling closes the gap.** Averaging over positions recovers information spread through the decoder's states
   (0.803, the same as the encoder within one standard deviation). With 1,000 reviews and 5 folds, differences under
   about 0.03 are noise.
3. **TF-IDF wins here, and that is not a contradiction.** TF-IDF sees the whole review, while the transformers see the
   first 128 tokens of reviews whose verdict often comes at the end. Their features are also *frozen*: never trained
   for sentiment. Fine-tuning the encoder end to end (F3.1, J1.3), or using an embedding model trained for sentence
   similarity (I2.1), is what beats TF-IDF in practice. The general claim that "a bidirectional encoder usually wins
   for classification" is about comparable fine-tuned models of the same size, and about single-vector features like
   point 1.

## In practice

- **When to use it:**
  - **Encoders** (BERT-family, and embedding and reranker models built on them) for classification, NER, search
    embeddings and reranking. They are small, fast and bidirectional.
  - **Decoders** for generation, chat, and for any task you would rather prompt than train.
  - **Encoder–decoders** for translation and summarization pipelines, especially with long inputs and short outputs.
  - For embeddings from a decoder, use mean pooling or a model trained for embeddings, never the raw last token of a
    base model.
- **Failure modes:**
  - *Using a base GPT's last-token state as a sentence embedding:* poor features (0.69 here). You notice weak
    retrieval or classification; switch to a trained embedding model.
  - *Forgetting the padding mask when pooling:* means and "last token" positions include padding. You notice results
    that change with batch composition; pool with the attention mask, as the lab does.
  - *Truncating long inputs silently:* tokenizers cut at `max_length` without warning. You notice it by checking the
    share of inputs that hit the limit.
  - *Fill-mask as fact lookup:* it ranks plausible words, not true ones (Marseille above Paris).
  - *Comparing a fine-tuned model with frozen features* and calling the architecture better: compare like with like.
- **Defaults that work:**
  - For a classifier: fine-tune a small encoder (DistilBERT- or BERT-base-sized) with a linear head, or start from
    logistic regression on a sentence-embedding model as a baseline.
  - For pooling: mean over non-padding tokens.
  - Model names and sizes change quickly: VERIFY (as of 2026-12) current small encoders on the Hugging Face Hub.

## Exercises

Save your work to `my-work/F/f2_1_bert_gpt_t5.md` (and `.py`) and ask for a review.

1. **By hand:** (a) For a source of 4 tokens and a target of 3, write out the encoder self-attention, decoder
   self-attention and cross-attention masks, with their shapes. (b) A 512-token BERT input with 2 special tokens goes
   through masked-LM corruption. What are the expected numbers of selected positions, `[MASK]` tokens, random
   replacements and unchanged targets? How many positions contribute to the loss, and how many would contribute for
   a causal LM on the same 512 tokens? (c) Apply span corruption by hand to "the model reads the whole input before it
   writes a single word" with the spans "reads the" and "before it": give the input and the target. (d) Using
   $\mathbf{X} = [[1,0],[0,1],[1,1]]$ from the worked example, compute the causal attention output for row 2 with
   $d_k = 1$ instead of 2 (no other change), and say why it differs.
2. **Code:** (a) Repeat the frozen-feature comparison with `MAX_LEN` 64 and 256 (on 500 reviews if time is short),
   and plot accuracy against `MAX_LEN` for TF-IDF (constant), encoder mean and decoder mean. (b) Instead of the first
   128 tokens, use the *last* 128 tokens of each review (truncate from the left: `tokenizer.truncation_side =
   "left"`). Does accuracy change, and what does that say about where reviews put their verdict? Report both with
   their fold standard deviations, and say which differences are larger than the noise.
3. **Think:** Your team needs (1) a support-ticket router into 12 categories with 20,000 labelled tickets, (2) semantic
   search over 2 million internal documents, and (3) one-paragraph summaries of long incident reports. For each, say
   which family (encoder, decoder, encoder–decoder, or a hosted LLM) you would start with and why, what you would
   measure to decide, and one reason your first choice could be wrong.

## Takeaways

1. Encoder, decoder and encoder–decoder transformers share the block and differ in the mask: bidirectional, causal, or
   causal plus a rectangular cross-attention from decoder queries to encoder keys.
2. Each mask comes with an objective. The causal LM predicts every next token. The masked LM predicts 15% of tokens
   from both sides (80% `[MASK]`, 10% random, 10% unchanged; loss only at selected positions). Span corruption makes
   the decoder write only the missing spans.
3. A position's vector summarizes what it attended to. The encoder's first token (0.789) is a usable review summary;
   the decoder's last (0.692) and first (0.529) tokens are not. Mean pooling fixes most of it (0.803).
4. Frozen 128-token features lost to TF-IDF on the full review (0.858): fine-tuning, input length and like-for-like
   comparisons decide such results, not the architecture name.
5. Encoders for classification, search and reranking; decoders for generation and chat; encoder–decoders for
   input-to-output tasks such as translation and summarization.

**What builds on this:** [F2.4](f2_4_decoding.md) (decoding, also for T5's decoder); [F3.1](f3_1_instruction_tuning.md)
(fine-tuning a decoder); [I2.1](../I/i2_1_embeddings_semantic_search.md) (encoder embedding models for search);
[I2.3](../I/i2_3_rag_pipeline.md) (rerankers in RAG); system-design interviews (choosing the family).

**References:** J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
NAACL 2019, arXiv:1810.04805 (VERIFY link). A. Radford et al., "Language Models are Unsupervised Multitask Learners"
(GPT-2), 2019 (VERIFY). C. Raffel et al., "Exploring the Limits of Transfer Learning with a Unified Text-to-Text
Transformer" (T5), JMLR 2020, arXiv:1910.10683 (span corruption and the example used here; VERIFY link). V. Sanh et
al., "DistilBERT, a distilled version of BERT", 2019, arXiv:1910.01108 (VERIFY link). Y. Liu et al., "RoBERTa", 2019,
arXiv:1907.11692 (BERT without next-sentence prediction; VERIFY link).
