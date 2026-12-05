# Answer notes: Efficient Estimation of Word Representations in Vector Space (Mikolov, Chen, Corrado, Dean, 2013)

Guide: [`papers/2013_word2vec.md`](../../papers/2013_word2vec.md). The answers follow the section, table and figure numbers
of arXiv 1301.3781; notation as in E1.3. Anything stated about the paper's tables should be checked against the PDF
(VERIFY): it is here to orient a review, not to be memorized. When reviewing a learner's answers, check the reasoning,
not the wording.

## 1. One-hot words (Section 1)

A one-hot index treats every word as unrelated to every other: the vectors of "cat" and "dog" are as different as those of
"cat" and "carburettor" (all pairwise dot products are 0), so nothing learned about one word transfers to another. Simple
models (n-gram counts) still won because they could be trained on enormous amounts of data cheaply, and the authors
note that a simple model on much more data tends to beat a complex model on less. The goal of the paper is to get *both*:
dense vectors in which similar words are close, learned with models cheap enough to train on billions of words with a
vocabulary of millions.

**What a strong answer adds:** the dense vectors are a learned similarity, which is what lets a classifier or a language
model generalize from "the cat sat" to "the dog sat".

## 2. Training complexity (Section 2)

$O = E \times T \times Q$: $E$ = number of training epochs, $T$ = number of words in the training set, $Q$ = the cost per
training example, which depends on the architecture. For the feedforward NNLM with $N$ previous words, embedding size $D$,
hidden size $H$ and vocabulary $V$: $Q = N \times D + N \times D \times H + H \times V$. The output term $H \times V$ is
the largest, but hierarchical softmax cuts it to about $H \times \log_2 V$. After that, the dominant term is
$N \times D \times H$, the non-linear hidden layer. So the expensive part is the part that word vectors do not need;
removing it is the paper's central move.

## 3. Hierarchical softmax (Section 2)

The vocabulary is placed at the leaves of a binary tree. The probability of a word is the product of binary (sigmoid)
decisions along the path from the root to its leaf, so an output costs about $\log_2 V$ sigmoid evaluations instead of a
$V$-way softmax, and it is still a normalized distribution. A Huffman tree gives frequent words short paths (as Huffman codes
give frequent symbols short codes), so the *average* cost over a corpus drops further, since most tokens are frequent words.
Negative sampling (E1.3) is different: it does not compute a normalized probability at all. It turns the task into $K + 1$
binary classifications (the true context word against $K$ sampled noise words), costing $D \times (K + 1)$ per pair, which
is cheaper still and simpler to implement. The follow-up paper reports it works well, especially for frequent words.

**Common mistake:** saying hierarchical softmax is an approximation that gives unnormalized probabilities; it is exact for
the tree model, which is a different (factorized) model of $p(w \mid \text{context})$.

## 4. CBOW and skip-gram (Section 3, Figure 1)

- **CBOW:** input, the context words around a position (in the paper, words before and after); their vectors are averaged
  (projected into a shared layer); output, a prediction of the middle word. Because the vectors are averaged, the order
  of the context words is lost: it is a bag of words over the window, but a continuous one.
- **Skip-gram:** input, the current word; output, predictions of each word within distance $C$ before and after it.

Distance weighting: for each training word, a number $R$ is drawn uniformly from 1 to $C$ and only words within $R$ are
used as targets. A word at distance 1 is always used, a word at distance $C$ only when $R = C$, so on average nearby words
get more training pairs. Your lab's `make_pairs` does exactly this.

## 5. The analogy test (Section 4.1)

A question "$a$ is to $b$ as $c$ is to ?" is answered by computing $\mathbf{x} = \mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c$
and returning the vocabulary word whose vector has the highest cosine similarity with $\mathbf{x}$ (the input words
excluded). It is counted as correct only if that word is *exactly* the expected answer. Synonyms, alternative spellings
and equally valid answers count as errors, so the reported accuracies are lower bounds on what the vectors "know"; and the
results depend on choices such as excluding the input words and restricting the vocabulary (the paper restricts it to the
most frequent words), which later work showed matter a great deal (see "What changed since" in the guide).

## 6. Dimension, data, and CBOW against skip-gram (Sections 4.2–4.3)

The dimension-versus-data experiment shows diminishing returns along each axis alone: more dimensions with the same data,
or more data with the same dimensions, stop helping; both must grow together. In the architecture comparison,
skip-gram does markedly better on the semantic questions, and CBOW is about as good or slightly better on the syntactic
ones, while training faster. Both beat the NNLM and RNNLM vectors they are compared with, at a fraction of the
training time. (VERIFY the exact numbers in the paper's tables before quoting them.)

## 7. Section 5's examples, and the follow-up paper

The authors are candid: they report that, scored by exact match, relationships of the kind shown in Section 5's table are
answered correctly only around 60% of the time (VERIFY the figure in Section 5), and they expect larger data and
dimensions to help. The examples are selected illustrations, not a measure of reliability.

The follow-up paper (Mikolov et al., NeurIPS 2013, arXiv 1310.4546) introduced:

1. **Negative sampling:** replace the softmax (or hierarchical softmax) with a binary objective, one positive context word
   against $K$ noise words drawn from the unigram distribution raised to the 3/4 power. This is the objective your
   lab implements.
2. **Subsampling of frequent words:** discard each occurrence of a word with frequency $f$ with probability
   $1 - \sqrt{t/f}$. It speeds training and improves the vectors of rare words, because pairs like ("the", anything) carry
   little information.
3. **Phrases:** detect frequent collocations ("new york", "air canada") from counts and treat them as single tokens, so
   phrases get their own vectors.

**What a strong answer adds:** subsampling also effectively widens the context window, because discarded words no longer
take up window positions.
