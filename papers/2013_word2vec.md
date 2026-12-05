# Efficient Estimation of Word Representations in Vector Space (Tomas Mikolov, Kai Chen, Greg Corrado, Jeffrey Dean, 2013)

Read in week 19 with E1.3. Link: arXiv 1301.3781, https://arxiv.org/abs/1301.3781 (VERIFY link); a workshop paper at
ICLR 2013. Time: ~1 h.

## Why read it

This is the paper that made word embeddings a standard tool. Its argument is about *cost*, not cleverness: the neural
language models of the time learned good word vectors, but their hidden layers made training on billions of words too
slow, so the authors removed the hidden layer and kept only what the word vectors need. The two resulting models, CBOW
and skip-gram, train on billions of words in about a day and produce vectors in which simple arithmetic recovers
relationships ("king" − "man" + "woman" ≈ "queen"). The paper also introduced the analogy benchmark that people used for
years to compare embeddings. Your E1.3 lab implements skip-gram, but with the *negative sampling* training objective,
which comes from the follow-up paper; reading this one shows you what skip-gram is before that change.

## Before you start

- [E1.1](../lessons/E/e1_1_text_preprocessing.md): vocabularies and one-hot vectors.
- [E1.3](../lessons/E/e1_3_word2vec.md): skip-gram with negative sampling, cosine similarity and analogies. Do the lesson
  and run the lab first; the paper is much easier with the lab's code in front of you.
- [C1.4](../lessons/C/c1_4_stable_softmax_cross_entropy.md): softmax over a vocabulary of $V$ words, and why its cost grows with $V$.
- [A1.5](../lessons/A/a1_5_vectors.md): dot products and cosine similarity.

## How to read it

1. **Read closely, Section 1 (Introduction and 1.1 Goals).** The motivation (one-hot words carry no similarity), the goal
   (vectors from billions of words, with millions of words in the vocabulary) and the first appearance of the
   "King − Man + Woman" example.
2. **Read for the argument, Section 2 (Model Architectures).** Not to learn the older models, but to follow the cost
   accounting: training complexity $O = E \times T \times Q$, and the per-example cost $Q$ of a feedforward neural network
   language model (NNLM) and a recurrent one. Note where the cost goes (the hidden layer, and the output layer over the
   whole vocabulary) and the role of *hierarchical softmax*, which replaces the $V$-way output by about $\log_2 V$ binary decisions.
3. **Read closely, Section 3 (New Log-linear Models) and Figure 1.** CBOW and continuous skip-gram, and their costs $Q$.
   This is the core of the paper: two pages and one figure.
4. **Read closely, Sections 4.1–4.2.** The analogy test set (semantic and syntactic questions), how a question is
   answered (vector arithmetic, then the nearest word by cosine), and the exact-match scoring rule. Then the experiment on
   training-data size against vector dimension.
5. **Read for the comparison, Section 4.3 and its tables.** CBOW against skip-gram against the older models on the
   analogy test. Note which model is better on semantic and which on syntactic questions, and how the training times compare.
6. **Skim**, Sections 4.4–4.5 (large-scale parallel training; the sentence completion challenge), Section 5 (examples of
   learned relationships, and the honest error rate the authors report for them) and Section 6 (conclusion).

## Key ideas

- **Remove the hidden layer.** The cost of earlier neural language models was dominated by the non-linear hidden layer and the
  full-vocabulary output. Log-linear models (embeddings in, a softmax-like output, no hidden non-linearity) are far cheaper,
  so they can use far more data, and more data beats a more complex model for this purpose.
- **CBOW** predicts the current word from the average of its context words' vectors (word order inside the window is lost,
  hence "bag of words"). **Skip-gram** does the reverse: from the current word, predict each word around it, sampling a
  window size up to a maximum $C$ so nearby words count more.
- **Hierarchical softmax** makes the output cheap: a binary tree over the vocabulary (a Huffman tree, so frequent words have
  short paths) turns one $V$-way softmax into about $\log_2 V$ sigmoid decisions. Negative sampling (the follow-up paper,
  and your lab) is a different way to avoid the full softmax.
- **Linear regularities.** Relationships between words show up as roughly constant vector offsets, so analogies can be
  answered with $\mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c$ and a nearest-neighbour search.
- **A benchmark to measure it.** The semantic–syntactic word relationship test (capitals, currencies, family, plurals,
  tenses, comparatives…) scored by exact match of the top-1 word. It became the standard comparison for years.
- **Dimension and data must grow together.** Adding dimensions with the same data, or data with the same dimensions,
  quickly stops helping.

## The one equation or figure to understand

Figure 1 (the two architectures) together with the per-example costs from Section 3, in this course's notation
($N$ = context size for CBOW, $D$ = embedding size $d$, $C$ = maximum skip-gram distance, $V$ = vocabulary size):

$$Q_{\text{CBOW}} = N \times D + D \times \log_2 V, \qquad Q_{\text{skip-gram}} = C \times (D + D \times \log_2 V).$$

Make sure you can (1) say what each term counts (projecting the inputs; the hierarchical-softmax output); (2) explain why
skip-gram costs about $C$ times as much as CBOW per training word; (3) write the cost of the same output with a full softmax
($D \times V$) and with negative sampling with $K$ negatives ($D \times (K + 1)$), and compare them for $V = 10^6$, $D = 300$, $K = 5$.

Then connect it to your lab: your `sgns_loss_grads` replaces the paper's hierarchical softmax with one positive and $K$
negative sigmoid terms, and your `make_pairs` implements the paper's "sample $R$ in $[1, C]$" window.

## Questions while reading

Answer these in `my-work/papers/2013_word2vec.md`; the reference answers are in `answers/papers/2013_word2vec.md`.

1. (Section 1) What is wrong with treating words as atomic units (one-hot indices), and why did simple models such as
   n-gram counts still win in practice at the time? What did the authors want to change?
2. (Section 2) Write the training complexity $O = E \times T \times Q$ and say what each letter is. For the feedforward NNLM,
   which term of $Q$ dominates once hierarchical softmax is used, and why does that motivate removing the hidden layer?
3. (Section 2) What is hierarchical softmax, and why does a Huffman tree make it cheaper still? How does it compare with
   the negative sampling in your E1.3 lab?
4. (Section 3, Figure 1) Describe CBOW and skip-gram in one sentence each, with inputs and outputs. Why is CBOW called a
   bag-of-words model? How does skip-gram give nearby words more weight than distant ones?
5. (Section 4.1) How is an analogy question answered, and how is it scored? Why might a correct answer be counted as
   wrong, and what does that imply about the reported accuracies?
6. (Sections 4.2–4.3) What happens to analogy accuracy when you increase only the dimension, or only the amount of
   training data? Which of CBOW and skip-gram does better on semantic questions, and which on syntactic ones?
7. (Section 5 and the follow-up paper) Section 5's examples look impressive. What error rate do the authors themselves
   report for such relationships? Name the three changes the follow-up paper introduced (one is the objective your lab
   uses) and what each one does.

## What changed since

VERIFY (as of 2026-12): what follows is the standard history, but check the details before quoting them.

- **The follow-up paper** (Mikolov, Sutskever, Chen, Corrado, Dean, "Distributed Representations of Words and Phrases and
  their Compositionality", NeurIPS 2013, arXiv 1310.4546) added negative sampling, subsampling of frequent words and
  phrase vectors ("new_york"). Skip-gram with negative sampling (SGNS) is what "word2vec" usually means today, and what E1.3 builds.
- **Explained:** Levy and Goldberg ("Neural Word Embedding as Implicit Matrix Factorization", NeurIPS 2014) showed SGNS
  implicitly factorizes a shifted matrix of pointwise mutual information between words and contexts, connecting it to
  older count-based methods. GloVe (Pennington, Socher, Manning, EMNLP 2014) fits word–word co-occurrence counts directly.
- **Extended:** fastText (Bojanowski et al., "Enriching Word Vectors with Subword Information", TACL 2017) adds character
  n-grams so unseen and rare words get vectors (E1.4).
- **Analogy benchmark criticized:** later work showed that the "exclude the three input words" rule does much of the work
  and that analogy accuracy correlates poorly with performance on real tasks (e.g. Linzen, "Issues in evaluating semantic
  spaces using word analogies", 2016; Nissim, van Noord and van der Goot, "Fair is Better than Sensational", 2020). Report
  task performance, not only analogies.
- **Bias:** the same linear structure encodes social stereotypes ("man : computer programmer :: woman : homemaker",
  Bolukbasi et al., NeurIPS 2016), the subject of E1.4.
- **Superseded for most tasks:** contextual embeddings from pretrained language models (ELMo, 2018; BERT, 2018; and the
  transformer models of Part F) give a word a different vector in each sentence. Static vectors remain useful as fast
  features, and the idea of learning embeddings by predicting context is exactly how language models learn theirs.

## Connection to the course

- [E1.3](../lessons/E/e1_3_word2vec.md): the lab is skip-gram from Section 3, trained with the follow-up paper's negative
  sampling and subsampling, and evaluated with this paper's analogy questions.
- [E1.4](../lessons/E/e1_4_static_embeddings_bias.md): fastText, GloVe and the bias in the "linear regularities".
- [F1.1](../lessons/F/f1_1_self_attention.md) and [F1.4](../lessons/F/f1_4_small_gpt.md): every transformer starts with an
  `nn.Embedding` table learned the same way, by predicting text.
- [I2.1](../lessons/I/i2_1_embeddings_semantic_search.md) and P7: cosine-similarity search over embedding vectors.
