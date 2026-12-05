# Part E cheat sheet: NLP foundations

Two pages for the whole of Part E. Details, more code and more pitfalls are in the weekly sheets:
[E1 Text representation](w19_e1.md) · [E2 Sequence models before transformers](w20_e2.md).

## Formulas
| Name | Formula | Shapes |
|---|---|---|
| Zipf's law | count $f(r) \propto r^{-s}$, $s \approx 1$ | rank $r$ |
| TF-IDF | $X_{dt}\,(\ln\frac{1+n}{1+\text{df}(t)} + 1)$, rows L2-normalized | `(n_docs, |V|)` sparse |
| SGNS loss | $-\log\sigma(\mathbf{u}\cdot\mathbf{v}_o) - \sum_{k=1}^{K}\log\sigma(-\mathbf{u}\cdot\mathbf{v}_k)$; noise $\propto \text{count}^{3/4}$ | $\mathbf{u}, \mathbf{v}$ `(d,)` |
| Analogy | $\arg\max_w \cos(\mathbf{v}_w, \mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c)$, $w \notin \{a, b, c\}$ | |
| Neutralize | $\mathbf{w} \leftarrow \mathbf{w} - (\mathbf{w}\cdot\mathbf{g})\mathbf{g}$; WEAT effect size $d$ with permutation p-value | |
| RNN step | $\mathbf{h}_t = \tanh(\mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b})$ | `(H,)` |
| Gradient over $T$ steps | $\prod_t\operatorname{diag}(1 - \mathbf{h}_t^2)\mathbf{W}_{hh}$: vanishes or explodes geometrically | `(H, H)` |
| Norm clipping | $\mathbf{g} \leftarrow \mathbf{g}\min(1, \tau/\lVert\mathbf{g}\rVert)$ | |
| LM units | nats/token $\mathcal{L}$, perplexity $e^{\mathcal{L}}$, bits $\mathcal{L}/\ln 2$ | |
| LSTM | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \mathbf{g}_t$, $\mathbf{h}_t = \mathbf{o}_t \odot \tanh\mathbf{c}_t$; order i, f, g, o | 4 blocks |
| GRU | $\mathbf{h}_t = (1-\mathbf{z}_t)\odot\mathbf{n}_t + \mathbf{z}_t\odot\mathbf{h}_{t-1}$, reset gate inside $\mathbf{n}$; order r, z, n | 3 blocks |
| Seq2seq | $P(\mathbf{y}\mid\mathbf{x}) = \prod_t P(y_t \mid y_{<t}, \mathbf{x})$; `tgt_in` = `<sos>` + y, `tgt_out` = y + `<eos>` | |
| Attention | $e_i = \text{score}(\mathbf{s}, \mathbf{h}_i)$, masked softmax $\to \alpha$, $\mathbf{c} = \sum_i\alpha_i\mathbf{h}_i$ | $\alpha$ `(B, S)` |
| Scores | additive $\mathbf{v}^\top\tanh(\mathbf{W}_s\mathbf{s} + \mathbf{W}_h\mathbf{h}_i)$; dot $\mathbf{s}^\top\mathbf{h}_i$; scaled $/\sqrt d$ | |

## Code
```python
text = unicodedata.normalize("NFKC", text).lower(); tokens = re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit(train_texts)      # fit on TRAIN only
Word2Vec(sentences, vector_size=100, window=5, sg=1, negative=5, sample=1e-3, min_count=5, seed=0)
mask = torch.arange(L)[None, :] < lengths[:, None]                         # from lengths, True = real
logits, h = model(x_chunk, h); h = h.detach(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
out, (h_n, c_n) = lstm(pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False))
loss = F.cross_entropy(logits.reshape(-1, V), tgt_out.reshape(-1), ignore_index=PAD)
e = e.masked_fill(~mask, float("-inf")); ctx = torch.bmm(e.softmax(-1)[:, None], enc).squeeze(1)
```

## Defaults and rules of thumb
- Baseline first: TF-IDF uni+bigrams + logistic regression (IMDB 8k: 0.8965); char bigram for language models (2.482).
- Vocabulary from training data only; `<pad>` 0, `<unk>` 1; report the OOV rate and watch it in production.
- word2vec: $d$ 100–300, window 5, $K$ 5–15; compare vectors with cosine on unit vectors.
- RNNs: clip at norm 1, TBPTT with `detach()`, forget bias ≥ 1, compare cells at equal parameters and several seeds.
- Seq2seq: teacher forcing to train, decoding to evaluate; beam for one-answer tasks, sampling for open text.
- Attention always with a mask built from lengths; scale dot products by $\sqrt d$.
- A sequence model must beat the bag-of-words baseline on the metric that matters before it ships (the E2.2 LSTM did not).

## Pitfalls
- Fitting vocabulary or idf on all data; random splits that share a movie, author or customer.
- Normalization that deletes signal ("7/10", ":)", "US"); unigram models cannot see negation.
- Debiasing by projection: the measured direction is gone, the bias is not.
- No `detach()` in TBPTT; wrong gate slices; mean over padding; `h_n` of an unpacked padded sequence.
- Missing `ignore_index`; judging seq2seq by teacher-forced loss (exposure bias stays hidden).
- Unmasked attention (output depends on the batch); attention maps read as explanations.

## Interview one-liners
- **TF-IDF:** counts down-weighted for common words, then length-normalized.
- **word2vec:** vectors learned by telling real (word, context) pairs from random ones.
- **Static vs contextual embeddings:** one vector per word type vs one per token in its sentence.
- **Embedding bias:** stereotypes in text become directions in vector space; audit outcomes, not just geometry.
- **Vanishing gradient (RNN):** a long product of Jacobians below 1; distant steps get no signal.
- **LSTM / GRU:** gated additive memory that lets the network keep values and gradients alive.
- **Teacher forcing / exposure bias:** true prefixes in training; own prefixes at inference.
- **Bottleneck → attention:** one context vector fails on long inputs; attention reads all states with learned weights.
- **What transformers keep:** attention (scaled dot product, masks, cross-attention); **drop:** recurrence.
