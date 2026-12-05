# Attention Is All You Need (Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin, 2017)

Read in week 21 with F1.1. Link: arXiv 1706.03762, https://arxiv.org/abs/1706.03762 (VERIFY link); published at NeurIPS
(then NIPS) 2017. Time: ~1 h.

## Why read it

This paper introduced the transformer: a sequence-to-sequence model built from attention, residual connections,
LayerNorm and position-wise MLPs, with no recurrence and no convolution. Its claim was practical, not philosophical:
removing recurrence lets every position of a sequence be computed in parallel, so the model trains much faster on GPUs
and, on machine translation, it was also more accurate than the recurrent and convolutional models of the time. Every
model in Parts F, G and I descends from it. It is short, and after F1.1 and F1.2 you already know almost every piece;
reading it shows you which details were there from the start and which came later. Interviewers expect you to know its
main equation, its three uses of attention, and the "why self-attention" argument.

## Before you start

- [F1.1](../lessons/F/f1_1_self_attention.md): scaled dot-product attention, multi-head attention and the causal mask.
  Do the lesson and its lab first.
- [F1.2](../lessons/F/f1_2_transformer_block.md): residuals, LayerNorm, the MLP, sinusoidal encodings. You can read the
  paper before F1.2; the sections it covers will then be your first pass at that lesson.
- [E2.3](../lessons/E/e2_3_seq2seq.md) and [E2.4](../lessons/E/e2_4_bahdanau_attention.md): encoder–decoder models and
  attention from a decoder to an encoder, which the paper keeps as "encoder–decoder attention".
- [C3.2](../lessons/C/c3_2_lr_schedules.md): warmup, for the learning-rate schedule in Section 5.3.

## How to read it

1. **Skim, Sections 1–2 (Introduction, Background).** The argument against recurrence (sequential computation prevents
   parallelism within a training example) and the earlier attempts to reduce it with convolutions. Two paragraphs are
   enough.
2. **Read closely, Section 3.1 and Figure 1.** The encoder and decoder stacks: what is in each layer, where the residual
   connections and LayerNorms are, and the model width. Draw Figure 1 yourself and label every shape for a batch.
3. **Read closely, Section 3.2 (3.2.1–3.2.3) and Figure 2.** Scaled dot-product attention (Equation 1, and the footnote
   on why it is scaled), multi-head attention, and the three ways the model uses attention. This is the core of the
   paper and of F1.1.
4. **Read closely, Sections 3.3–3.5.** The position-wise feed-forward network, the shared embedding and output weights,
   and the sinusoidal positional encoding.
5. **Read for the argument, Section 4 and Table 1.** Complexity per layer, sequential operations and maximum path length
   for self-attention, recurrent and convolutional layers. Work out when self-attention is cheaper.
6. **Read Section 5.3**, the optimizer and learning-rate schedule (Equation 3), and **5.4**, the regularization (residual
   dropout, label smoothing). Skim 5.1–5.2 (data and hardware).
7. **Skim Section 6.** Note the headline BLEU results (Table 2) and read Table 3 (model variations: heads, key size,
   dropout, learned positions), which is a small ablation study. Skip 6.3 (parsing) unless you are curious.

## Key ideas

- **Attention only.** Each layer is self-attention plus a position-wise MLP, each wrapped in a residual connection and a
  LayerNorm, in the post-LN form $\operatorname{LN}(\mathbf{x} + \operatorname{Sublayer}(\mathbf{x}))$. No recurrence: within a
  layer, all $T$ positions are computed at once.
- **Scaled dot-product attention**, $\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$, with the $\sqrt{d_k}$
  justified by the variance of a dot product of $d_k$ unit-variance terms.
- **Multi-head attention**: $n_h = 8$ heads of width $d_k = d_v = d_{\text{model}}/n_h = 64$, concatenated and projected by
  $\mathbf{W}^O$; about the cost of one full-width head, but able to attend to several things at once.
- **Three uses of attention**: encoder self-attention (every position sees every position), decoder *masked*
  self-attention (no position sees the future), and encoder–decoder attention (decoder queries, encoder keys and values,
  as in E2.4).
- **Position by addition**: fixed sinusoidal encodings added to the token embeddings; learned position embeddings gave
  nearly the same results.
- **Why self-attention**: a constant number of sequential operations and a constant path length between any two
  positions, at a cost of $O(T^2 d)$ per layer, cheaper than a recurrent layer's $O(T d^2)$ when $T < d$.

## The one equation or figure to understand

Equation 1 of Section 3.2.1, in this course's notation, with the decoder's mask written in:

$$\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V},
\qquad \mathbf{Q}, \mathbf{K} \text{ `(B, n_h, T, d_k)`},\ \mathbf{V} \text{ `(B, n_h, T, d_v)`},\ \mathbf{M} \text{ `(T, T)`}.$$

Make sure you can: (1) give the shape of every intermediate (scores `(B, n_h, T, T)`, output `(B, n_h, T, d_v)`); (2)
derive the footnote's claim that $\mathbf{q}\cdot\mathbf{k}$ has variance $d_k$; (3) say what $\mathbf{M}$ is in each of the three
uses of attention (all zeros, causal, or padding only); and (4) for encoder–decoder attention, say which sequence
$\mathbf{Q}$ comes from and which $\mathbf{K}$ and $\mathbf{V}$ come from, and why the scores matrix is then `(T_target, T_source)`
rather than square.

Then look at Figure 2 (right) and match each box to a line of your F1.1 `multi_head_attention`.

## Questions while reading

Answer these in `my-work/papers/2017_attention_is_all_you_need.md`; the reference answers are in
`answers/papers/2017_attention_is_all_you_need.md`.

1. (Section 3.1, Figure 1) What two sub-layers does an encoder layer have, and what three does a decoder layer have?
   Where exactly is LayerNorm applied, and is that pre-LN or post-LN in F1.2's terms? What are $N$ and $d_{\text{model}}$
   in the base model?
2. (Section 3.2.1 and its footnote) Why do the authors scale the dot products by $1/\sqrt{d_k}$? What do they say about
   additive attention compared with unscaled dot-product attention for large $d_k$, and why might that be?
3. (Section 3.2.2) Write multi-head attention with the paper's $\mathbf{W}_i^Q$, $\mathbf{W}_i^K$, $\mathbf{W}_i^V$, $\mathbf{W}^O$, giving
   each matrix's shape for the base model. Why is the total cost similar to single-head attention with full
   dimensionality?
4. (Section 3.2.3) Describe the three uses of attention. Which one needs a mask that prevents leftward information flow,
   how is it implemented, and why is it needed for an auto-regressive model?
5. (Sections 3.4–3.5) What weights are shared between the embedding layers and the output layer, and what are the
   embeddings multiplied by? Write the sinusoidal encoding formula. Why did the authors choose sinusoids over learned
   embeddings, and what did their comparison show?
6. (Section 4, Table 1) Give the complexity per layer, the number of sequential operations and the maximum path length
   for self-attention, recurrent and convolutional layers. For which sequence lengths is self-attention cheaper per layer
   than a recurrent layer, and why was that the common case for sentence-level translation?
7. (Section 5.3, Equation 3) Write the learning-rate schedule. At which step does it peak, what is the peak value for the
   base model, and what does it do after the peak? Compare it with the warmup + cosine schedule of F1.4.
8. (Section 6.2, Table 3) What happens to quality with one head, and with many heads at fixed compute? What happens when
   $d_k$ is reduced? What does row (E) show?

## What changed since

VERIFY (as of 2026-12): architectures and training recipes move fast; check current model reports before quoting them.

- **Kept:** scaled dot-product attention, multi-head attention, residual connections, LayerNorm (or a close relative),
  the position-wise MLP with a $4\times$ width, masking, and the general recipe of Adam with a warmup.
- **Decoder-only won for language models.** The paper is an encoder–decoder for translation. GPT (2018) and its
  successors keep only the decoder stack, without the encoder–decoder attention, trained on next-token prediction
  (F1.4, F2.1). Encoder-only models (BERT) and encoder–decoder models (T5) remain in use for classification, embeddings
  and some sequence-to-sequence tasks.
- **Pre-LN replaced post-LN.** The paper's $\operatorname{LN}(\mathbf{x} + \operatorname{Sublayer}(\mathbf{x}))$ needs warmup to
  train stably; most models since GPT-2 use $\mathbf{x} + \operatorname{Sublayer}(\operatorname{LN}(\mathbf{x}))$ plus a final
  LayerNorm (F1.2, and Xiong et al., 2020). Many recent models use RMSNorm instead of LayerNorm.
- **Positions:** learned absolute positions (GPT-2), then relative schemes; RoPE (Su et al., 2021) is now the most
  common choice in open models. Sinusoidal encodings added to the input are rare in new language models.
- **MLP:** ReLU gave way to GELU (GPT-2, BERT) and then to gated variants such as SwiGLU in many recent models.
- **Attention efficiency:** multi-query and grouped-query attention share keys and values across heads to shrink the KV
  cache; FlashAttention computes exact attention without materializing the $T \times T$ scores (F2.5).
- **Training:** AdamW with $\beta_2 \approx 0.95$ and warmup plus cosine (or similar) decay replaced the paper's
  inverse-square-root schedule for most large language models; label smoothing is common in translation but not in
  language-model pretraining. Scale changed everything else: the base model had about 65M parameters (VERIFY in Table 3).

## Connection to the course

- [F1.1](../lessons/F/f1_1_self_attention.md): Section 3.2 is the lesson; your lab reproduces Equation 1 and checks it
  against PyTorch.
- [F1.2](../lessons/F/f1_2_transformer_block.md): Sections 3.1, 3.3 and 3.5 (block, MLP, sinusoidal encodings) and the
  post-LN versus pre-LN experiment.
- [F1.4](../lessons/F/f1_4_small_gpt.md) and P6: the decoder half of Figure 1 without cross-attention, trained as a
  language model.
- [F2.1](../lessons/F/f2_1_bert_gpt_t5.md): encoder-only, decoder-only and encoder–decoder transformers, the three
  descendants of this architecture.
- [F2.5](../lessons/F/f2_5_efficient_attention.md): the $O(T^2 d)$ cost from Table 1, and how later work reduced it.
- [G2.1](../lessons/G/g2_1_vision_transformers.md): the encoder stack applied to image patches.
