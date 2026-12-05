# E1.1 Text preprocessing: normalization, word and character tokenization, vocabularies, n-grams

**Core** · Part E, week E1 (course week 19) · ~2 h · Lab:
[`labs/E/e1_1_text_preprocessing.py`](../../labs/E/e1_1_text_preprocessing.py)

## Why it matters

Every text model, from a TF-IDF baseline to a large language model, starts by turning a string into a list of integers.
The choices made there (which characters count as the same, where one token ends and the next begins, which words get
an id) decide what the model can ever distinguish. They are also a classic source of silent production bugs: a
tokenizer that differs by one rule between training and serving, a Unicode form that makes "café" two different words,
or a new product name that maps to `<unk>` and quietly loses the signal. This lesson builds the pieces you will reuse in
every Part E lab: `normalize`, two tokenizers, a `Vocab`, n-grams, and padded batches with a mask.

## Prerequisite check

- Can you index, slice and build NumPy arrays and PyTorch tensors of integers? If not, revisit
  [A1.2](../A/a1_2_numpy_arrays.md) and [C2.1](../C/c2_1_tensors_autograd_modules.md).
- Can you read a log–log plot and say what a straight line on it means? If not, revisit [A1.4](../A/a1_4_matplotlib.md).
- Can you explain why anything fitted on data (a scaler, a vocabulary) must be fitted on the training split only? If not,
  revisit [B1.4](../B/b1_4_data_leakage.md).
- Can you write a regular expression that matches a word? (Python's `re` module; no lesson, a quick search will do.)

## Intuition

**A pipeline of lossy steps.** Raw text goes through three stages before a model sees it:

1. **Normalize:** make strings that should be equal *be* equal. Unicode has several ways to write "é" (one code point, or
   "e" plus a combining accent) and compatibility characters such as fullwidth "Ｃ" or the ligature "ﬁ". Lowercasing
   merges "Great" and "great". Optional rules replace URLs or numbers with placeholders.
2. **Tokenize:** cut the string into units. *Word* tokens ("don't", "great", "!") are meaningful but there are many of
   them, and new ones appear all the time. *Character* tokens are few (dozens) and never unknown, but sequences become
   about 5 times longer and the model must learn spelling. (Subword tokens, the compromise used by modern language models,
   are F1.3.)
3. **Map to ids:** a **vocabulary** assigns an integer to each kept token. Two ids are reserved: `<pad>` (filler for
   batching) and `<unk>` (any token not in the vocabulary).

Each step throws information away, on purpose. The question is always *which* information your task can afford to lose.
Lowercasing loses "US" versus "us"; replacing numbers loses "7/10" (on IMDB, the rating the reviewer wrote in the text,
one of the strongest sentiment signals, as E1.2 will show); splitting on punctuation turns "U.S.A." into six tokens.

**Why a vocabulary needs a cut-off.** Word frequencies follow **Zipf's law**: the $r$-th most frequent word appears about
$1/r$ times as often as the most frequent one. A few hundred words make up half of all text, and a very long tail of words
appears once or twice. Those rare words cost one embedding row each, are seen too few times to learn anything, and
include typos and names. So you keep words above a minimum count and send the rest to `<unk>`.

**Batches need padding.** Reviews have different lengths, but a tensor is a rectangle. Pad every sequence to the longest in
the batch with the `<pad>` id, and keep a boolean **mask** saying which positions are real, so that later models can
ignore the padding (in averages, in the loss, and in attention).

> **Bridge:** a vocabulary is a lookup table with a fallback key, much like an enum with an `UNKNOWN` member that a parser
> maps unrecognized strings to. `<pad>` is like a nullable column's NULL: a placeholder that every downstream query must
> remember to exclude. **Where it breaks:** an enum is designed and closed; a vocabulary is *learned* from data frequencies,
> and it freezes what the model can distinguish. A new word in production does not raise an error: it silently becomes
> `<unk>`, and the model sees the same id for every new product name.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $V$ | vocabulary: the kept tokens, plus `<pad>` and `<unk>` | set, size $\lvert V\rvert$ |
| $r$ | a word's frequency rank (1 = most frequent) | integer |
| $f(r)$ | the count of the word of rank $r$ in the corpus | integer |
| $s$ | Zipf exponent | scalar, about 1 |
| $L_i$ | length of sequence $i$ in tokens | integer |
| $B$, $L$ | batch size, padded length $= \max_i L_i$ | integers |
| $\mathbf{X}$ | padded batch of ids | `(B, L)` int64 |
| $\mathbf{M}$ | mask, $M_{ij} = 1$ if $j < L_i$ | `(B, L)` bool |

**Zipf's law.** $f(r) \approx f(1)\, r^{-s}$ with $s \approx 1$. Take logarithms: $\log f(r) = \log f(1) - s \log r$, a straight
line of slope $-s$ on a log–log plot. With $s = 1$, if "the" appears 300,000 times, the 100th word appears about 3,000
times and the 10,000th about 30. The fraction of all tokens covered by the top $k$ words grows only like $\log k$
(the sum $1 + 1/2 + \dots + 1/k$ is about $\ln k + 0.58$), which is why coverage climbs fast at first and then crawls.

**Out-of-vocabulary (OOV) rate.** For a vocabulary fitted on the training text, the OOV rate of a test set is the share
of its *tokens* (not distinct words) that are not in the vocabulary, so they become `<unk>`. It is the number to report
when you choose `min_freq`.

**n-grams.** The $n$-grams of a sequence $t_1, \dots, t_L$ are the $L - n + 1$ windows $(t_i, \dots, t_{i+n-1})$. Bigrams
($n = 2$) capture short phrases such as "not good", at the cost of a much larger vocabulary.

**Padding and masking.** $X_{ij} = \text{id}(t_{ij})$ for $j < L_i$, and the pad id (0) otherwise; $M_{ij} = [j < L_i]$. A
masked average of per-token values $\mathbf{H}$ `(B, L)` is $\sum_j M_{ij} H_{ij} / \sum_j M_{ij}$, never the plain mean.
Build $\mathbf{M}$ from the lengths, not from "$X_{ij} \ne 0$", so that a real token can never be mistaken for padding.

## Worked example by hand

Three reviews: "The movie was great!", "The movie was not great.", "Great acting, great movie." After lowercasing and
word tokenization (words, and each punctuation mark on its own):

- doc 0: the, movie, was, great, !
- doc 1: the, movie, was, not, great, .
- doc 2: great, acting, ",", great, movie, .

**Counts:** great 4, movie 3, "." 2, the 2, was 2, and "!", ",", acting, not 1 each.

**Vocabulary with `min_freq = 2`:** `<pad>` = 0, `<unk>` = 1, then the kept words by count (ties alphabetical): great = 2,
movie = 3, "." = 4, the = 5, was = 6. Seven ids.

**Encode:** doc 1 → the 5, movie 3, was 6, not → `<unk>` 1, great 2, "." 4 = $(5, 3, 6, 1, 2, 4)$. Decoding gives back
"the movie was `<unk>` great .": **the vocabulary just deleted the negation**, because "not" appeared only once.

**Bigrams of doc 1:** $6 - 2 + 1 = 5$: (the, movie), (movie, was), (was, not), (not, great), (great, .).

**Pad:** lengths 5, 6, 6, so $L = 6$; doc 0 gets one 0 at the end. Mask row 0: $(1, 1, 1, 1, 1, 0)$.

```text
== worked example by hand ==
'The movie was great!'         -> ['the', 'movie', 'was', 'great', '!']
'The movie was not great.'     -> ['the', 'movie', 'was', 'not', 'great', '.']
'Great acting, great movie.'   -> ['great', 'acting', ',', 'great', 'movie', '.']
counts: {'great': 4, 'movie': 3, '.': 2, 'the': 2, 'was': 2, '!': 1, ',': 1, 'acting': 1, 'not': 1}
vocab (min_freq=2): {'<pad>': 0, '<unk>': 1, 'great': 2, 'movie': 3, '.': 4, 'the': 5, 'was': 6}
encode ['the', 'movie', 'was', 'great', '!'] -> [5, 3, 6, 2, 1] -> decode ['the', 'movie', 'was', 'great', '<unk>']
encode ['the', 'movie', 'was', 'not', 'great', '.'] -> [5, 3, 6, 1, 2, 4] -> decode ['the', 'movie', 'was', '<unk>', 'great', '.']
encode ['great', 'acting', ',', 'great', 'movie', '.'] -> [2, 1, 1, 2, 3, 4] -> decode ['great', '<unk>', '<unk>', 'great', 'movie', '.']
bigrams of doc 1: [('the', 'movie'), ('movie', 'was'), ('was', 'not'), ('not', 'great'), ('great', '.')]
padded batch (3, 6):
[[5, 3, 6, 2, 1, 0], [5, 3, 6, 1, 2, 4], [2, 1, 1, 2, 3, 4]]
mask:
[[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]
```

## Key plot

![Left: IMDB word counts against frequency rank on log-log axes, close to a straight line with fitted slope -1.22 between ranks 10 and 10,000. Right: the share of test tokens covered by the k most frequent training words rises quickly to about 80% at 1,000 words and then slowly to 98% at 30,000 words, where the min_freq 5 vocabulary sits](img/e1_1_zipf_coverage.png)

A few words are most of the text, and a long tail must be cut: a 30,000-word vocabulary already covers 98% of the test
tokens, and the remaining 50,000 words would add only about 1 point.

## From scratch in NumPy

The lab uses plain Python for the string work (NumPy has nothing to add there) and PyTorch only for the final tensor.

**Data.** The IMDB movie-review dataset (Maas et al., 2011): 25,000 training and 25,000 test reviews, half positive. The
lab reads the official archive once and caches both splits in one file. Real data has quirks: 59% of the reviews contain
HTML line breaks.

```text
== data: IMDB reviews ==
train 25,000 reviews (12,500 positive), test 25,000
review 0 starts: 'Story of a man who has unnatural feelings for a pig. Starts out with a opening scene that is a terrific exampl'
reviews containing an HTML line break '<br />': 0.587
```

**Normalization** is a sequence of explicit, optional steps:

```python
def normalize(text, lower=True, numbers=False, urls=True):
    text = unicodedata.normalize("NFKC", text)        # one canonical form per character
    text = text.replace("<br />", " ")                 # IMDB's HTML line breaks
    if urls:    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    if numbers: text = re.sub(r"\d+(?:[.,]\d+)*", " <num> ", text)
    if lower:   text = text.lower()
    return re.sub(r"\s+", " ", text).strip()           # one space between tokens
```

NFKC is the Unicode normalization form that composes accents (so both spellings of "café" become the same 4 code
points) and also replaces compatibility characters by their plain equivalents: fullwidth letters, ligatures, and
superscripts. That last one shows NFKC is lossy too: "x²" becomes "x2".

```text
== normalization ==
'café' composed vs decomposed: equal? False; lengths 4, 5
after NFKC: equal? True
'Ｃａｆé'               -> NFKC 'Café'           -> normalize() 'café'
'ﬁne'                -> NFKC 'fine'           -> normalize() 'fine'
'x²'                 -> NFKC 'x2'             -> normalize() 'x2'
'Apple vs apple'     -> NFKC 'Apple vs apple' -> normalize() 'apple vs apple'
numbers=True: 'i gave it <num> / <num> , not <num> / <num> .'
```

**Two tokenizers.** The word tokenizer is one regular expression with three alternatives, tried in order: a placeholder,
a word (letters, digits and underscores, allowing internal apostrophes as in "don't"), or any single character that is
neither a word character nor a space (punctuation, emoji):

```python
WORD_RE = re.compile(r"<url>|<num>|\w+(?:['’]\w+)*|[^\w\s]")
def word_tokenize(text): return WORD_RE.findall(text)
def char_tokenize(text): return list(text)
```

Every rule has a cost, visible on awkward inputs:

```text
== tokenizers on awkward inputs ==
"Don't stop, it's GREAT!"
  words (6): ["don't", 'stop', ',', "it's", 'great', '!']
  chars: 23
'a state-of-the-art U.S.A. film'
  words (15): ['a', 'state', '-', 'of', '-', 'the', '-', 'art', 'u', '.', 's', '.', 'a', '.', 'film']
  chars: 30
"Zoë and José's café 😀"
  words (5): ['zoë', 'and', "josé's", 'café', '😀']
  chars: 21
'I gave it 7/10 :)'
  words (8): ['i', 'gave', 'it', '7', '/', '10', ':', ')']
  chars: 17
'see https://example.com/review?id=3 now'
  words (3): ['see', '<url>', 'now']
  chars: 13
```

"Don't" and accented names stay whole (Python's `\w` is Unicode-aware); hyphenated words and abbreviations fall apart
("U.S.A." is six tokens, and its "a" is now the same token as the article "a"); the emoticon ":)" becomes two unrelated
punctuation marks. None of these is wrong in general; they are choices, and the test is whether your task needs what was lost.

**The `Vocab` class** keeps the counts, sorts the kept tokens by count (ties alphabetically, so ids are reproducible), and
reserves ids 0 and 1:

```python
class Vocab:
    def __init__(self, token_lists, min_freq=1, max_size=None):
        self.counts = Counter(t for toks in token_lists for t in toks)
        kept = sorted((t for t, c in self.counts.items() if c >= min_freq), key=lambda t: (-self.counts[t], t))
        self.itos = ["<pad>", "<unk>", *kept[: None if max_size is None else max_size - 2]]
        self.stoi = {t: i for i, t in enumerate(self.itos)}
    def encode(self, tokens): return [self.stoi.get(t, 1) for t in tokens]   # unknown -> <unk> = 1
    def decode(self, ids):    return [self.itos[i] for i in ids]
```

**On IMDB.** Tokenizing all 50,000 reviews takes about 5 seconds. Then the vocabulary statistics:

```text
== IMDB vocabulary and Zipf's law ==
train: 6,746,101 tokens, 81,535 distinct; mean review length 270 tokens, 95th percentile 690
20 most frequent: ['the', '.', ',', 'and', 'a', 'of', 'to', 'is', 'in', 'it', 'i', 'this', 'that', '-', '"', 'was', 'as', 'for', 'with', 'movie']
words seen exactly once: 31,420 (38.5% of the distinct words, 0.47% of the tokens)
min_freq  1: vocab 81,537 -> test tokens mapped to <unk>: 0.87%
min_freq  2: vocab 50,117 -> test tokens mapped to <unk>: 1.22%
min_freq  5: vocab 30,190 -> test tokens mapped to <unk>: 1.94%
min_freq 10: vocab 20,574 -> test tokens mapped to <unk>: 2.80%
min_freq 50: vocab  7,313 -> test tokens mapped to <unk>: 6.77%
Zipf fit on ranks 10-10,000: log f = 14.81 -1.223 log r  (Zipf's law predicts a slope near -1)
the    100 most frequent words cover 55.4% of the training tokens
the  1,000 most frequent words cover 79.1% of the training tokens
the 10,000 most frequent words cover 95.1% of the training tokens
the 20,000 most frequent words cover 97.7% of the training tokens
```

- 38.5% of the distinct words appear exactly once, but they are only 0.47% of the tokens: the long tail.
- Going from `min_freq` 1 to 5 shrinks the vocabulary by 63% (81,537 → 30,190) and costs about 1 point of test coverage
  (0.87% → 1.94% OOV). Even with every training word kept, 0.87% of test tokens are new: some OOV is unavoidable.
- The fitted slope is −1.22 rather than exactly −1. Zipf's law is an empirical regularity, not an exact law; the
  slope varies with the corpus and the range of ranks you fit.

**Characters versus words:**

```text
== characters versus words ==
character vocabulary (min_freq 5, first 2,000 reviews): 76 symbols
review 0: 121 word tokens, 655 character tokens
```

76 symbols instead of 30,000 words, and no `<unk>` problem, but 5.4 times longer sequences. Every sequence model in E2
pays for length (E2.1's character RNN does this on purpose).

## With PyTorch

The final step builds the tensor a model consumes. `pad_batch` truncates to a maximum length, pads on the right with id 0
and builds the mask from the lengths:

```python
def pad_batch(seqs, pad_id=0, max_len=None):
    seqs = [s[:max_len] if max_len else s for s in seqs]
    lengths = torch.tensor([len(s) for s in seqs])
    ids = torch.full((len(seqs), int(lengths.max())), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    mask = torch.arange(ids.shape[1])[None, :] < lengths[:, None]   # (B, L) bool, True = real token
    return ids, mask
```

The mask line broadcasts a row of positions `(1, L)` against a column of lengths `(B, 1)` (A1.2).

```text
== a padded batch of reviews ==
lengths [121, 876, 155, 184] -> batch (4, 256) torch.int64, mask (4, 256) torch.bool
real tokens per row [121, 256, 155, 184]; share of the batch that is padding 0.301
row 1, first 12 ids [4578, 46, 10367, 530, 18, 6, 3418, 172, 8576, 13057, 1718, 9] -> airport ' 77 starts as a brand new luxury 747 plane is
row 3, last 5 ids [0, 0, 0, 0, 0] (padding is id 0)
```

Review 1 had 876 tokens and was truncated to 256; 30% of this batch is padding, computation spent on nothing. Two
standard remedies: truncate at a high percentile of the length distribution (the 95th is 690 here), and put reviews
of similar length in the same batch (*bucketing*). Note "airport ' 77": the tokenizer split "'77" because an apostrophe
at the start of a word is not an *internal* apostrophe. Another rule, another trade-off.

## In practice

- **When to use it:** word tokenization with a vocabulary for classical models (E1.2), word embeddings (E1.3) and small
  sequence models (E2); character tokens for spelling-heavy or very small-vocabulary tasks; subword tokenizers (F1.3) for
  anything transformer-based, where you use the model's own tokenizer and never write one.
- **Failure modes:**
  - *Training/serving skew:* the serving code normalizes differently (no NFKC, a different regex, a different library
    version). Notice it by logging the OOV rate in production next to the training value; a jump means a mismatch.
  - *Normalization that deletes the signal:* lowercasing for named entities, number placeholders for ratings or prices,
    stripping punctuation for "!!!" or ":(" in sentiment. Notice it by reading what the top features are (E1.2) and by
    comparing a few normalization settings on validation.
  - *Vocabulary fitted on all data:* a leak (B1.4), small for vocabularies, larger for idf weights (E1.2).
  - *Masks built from `ids != 0`:* break if a real token ever gets id 0. Build them from lengths.
  - *Drift:* new words (products, slang, names) map to `<unk>`. Monitor the OOV rate over time.
- **Defaults that work:** NFKC, strip markup, lowercase (unless case matters for the task), keep punctuation as tokens,
  `min_freq` 2–5 or a top-$k$ vocabulary of 20,000–50,000 words, `<pad>` = 0 and `<unk>` = 1, truncate at the 95th
  percentile length, and always return a mask. Save the tokenizer settings and the vocabulary file with the model.

## Exercises

Save your work to `my-work/E/e1_1_text_preprocessing.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Tokenize "I didn't like it. I didn't hate it." and "Didn't like the ending!" with the lab's rules
   (lowercase, words with internal apostrophes, single punctuation marks). Build the vocabulary with `min_freq = 2`,
   with `<pad>` = 0, `<unk>` = 1 and ties broken alphabetically, then encode both sentences, pad them into one batch and
   write the mask. (b) List the bigrams and trigrams of the second sentence; how many $n$-grams does a sequence of length
   $L$ have, for general $n$? (c) With Zipf's law and $s = 1$, if the most frequent word appears 60,000 times, about how
   often do the words of rank 10, 1,000 and 60,000 appear? Roughly what share of tokens do the top 1,000 words cover if
   the vocabulary has 60,000 words (use $1 + 1/2 + \dots + 1/k \approx \ln k + 0.58$)?
2. **Code:** (a) Measure the effect of each normalization choice on IMDB: for lowercasing on/off, number placeholders
   on/off and NFKC on/off (one change at a time), report the number of distinct training tokens, the vocabulary size at
   `min_freq = 5` and the test OOV rate. Which choice matters most here, and which words does it split or merge? (b)
   Batches of 32 reviews truncated at 512 tokens: compute the share of padding for random batches and for batches formed
   after sorting the training reviews by length. How much computation would bucketing save?
3. **Think:** You are building a classifier that routes support tickets for a SaaS product used in English, German and
   Turkish. Tickets contain customer names, email addresses, error codes like `ERR-4012`, version numbers and pasted
   stack traces. Which normalization and tokenization steps would you apply, and which would destroy signal? What
   happens to the vocabulary when a new product module and its new error codes launch next quarter, and how would you
   detect and handle it in production?

## Takeaways

1. Text becomes integers in three lossy steps: normalize, tokenize, map to ids. Every step deletes something; choose what
   your task can lose, and check by reading features and comparing on validation.
2. NFKC makes visually identical strings equal (and is itself lossy: "x²" → "x2"); lowercasing, number placeholders and
   punctuation rules each trade vocabulary size for information.
3. Word frequencies follow Zipf's law (slope −1.22 on IMDB): 1,000 words cover 79% of tokens, and 38.5% of distinct words
   appear once. So vocabularies need a cut-off; report the test OOV rate (1.94% at `min_freq` 5).
4. A vocabulary is a learned lookup table with `<pad>` and `<unk>`; unseen tokens fail silently, so monitor OOV in production.
5. Batches are padded `(B, L)` id tensors plus a `(B, L)` mask built from the lengths; truncate long tails and bucket by
   length to waste less computation.

**What builds on this:** [E1.2](e1_2_bow_tfidf.md) (counts and TF-IDF over these tokens);
[E1.3](e1_3_word2vec.md) (an embedding row per vocabulary id); [E2.1](e2_1_rnn_bptt.md) (a character-level model);
[F1.3](../F/f1_3_bpe_tokenization.md) (subword tokenization, which removes most of the `<unk>` problem).

**References:** A. L. Maas, R. E. Daly, P. T. Pham, D. Huang, A. Y. Ng, C. Potts, "Learning Word Vectors for Sentiment
Analysis", ACL 2011 (the IMDB dataset; VERIFY). The Unicode Standard Annex #15, "Unicode Normalization Forms"
(NFC, NFKC; VERIFY link: https://unicode.org/reports/tr15/). D. Jurafsky, J. H. Martin, *Speech and Language Processing*,
3rd ed. draft, chapter on words and tokens (VERIFY link: https://web.stanford.edu/~jurafsky/slp3/).
