# F1.3 BPE tokenization from scratch, compared with a production tokenizer

**Core** · Part F, week F1 (course week 21) · ~2.5 h · Lab:
[`labs/F/f1_3_bpe_tokenization.py`](../../labs/F/f1_3_bpe_tokenization.py)

## Why it matters

A language model never sees text. It sees integer ids produced by a **tokenizer**, and that choice is frozen into
the model: the embedding table has one row per token, so a different tokenizer means a different model. The
tokenizer decides how long every sequence is, which sets the price of every API call (you pay per token), how much of
a document fits in the context window, and how hard some tasks are: a model whose tokenizer splits "3899.97" into
" 38", "99", ".", "97" has to learn arithmetic on those pieces. This lesson builds **byte-level BPE**, the algorithm
behind GPT-2 and most models since, from scratch, and measures why the same sentence costs 0.2 tokens per character in
English and up to 1.5 in Hindi with GPT-2's tokenizer. Part I (I1.1, I4.3) uses these numbers to estimate cost and
context limits.

## Prerequisite check

- Can you say what a vocabulary is, why it is fitted on training text only, and what `<pad>` and `<unk>` are for? If
  not, revisit [E1.1](../E/e1_1_text_preprocessing.md).
- Do you know what an embedding layer is, and that its size is (vocabulary × width)? If not, revisit
  [E1.3](../E/e1_3_word2vec.md).
- Do you know that UTF-8 stores a character in 1 to 4 bytes, and that a Python `str` and `bytes` are different types?
  It is explained below if not.
- Can you explain the E2.1 character model's loss in nats per character? If not, revisit
  [E2.1](../E/e2_1_rnn_bptt.md).

## Intuition

**Three ways to cut text, and why the middle one wins.**

- **Characters** (E2.1): a tiny vocabulary and nothing is ever unknown, but sequences are long. A 128-position context
  window holds about one line of verse, and the model spends its capacity learning to spell.
- **Words** (E1.1): short sequences, but the vocabulary is huge, every typo and new name is `<unk>`, and "run",
  "runs" and "running" are unrelated ids.
- **Subwords**: frequent words become one token ("the", " love"), rare words are spelled out of pieces ("Bolingbroke"
  might be " Bol" + "ing" + "broke"), and nothing is ever unknown because, at worst, a word is spelled one piece at a
  time.

**BPE builds the subword vocabulary by compression.** Start with the smallest units. Count every adjacent pair in the
training text. The most frequent pair, say "t" followed by "h", becomes a new symbol "th"; replace it everywhere.
Count again: now perhaps "th" + "e" is the most frequent; it becomes "the". Repeat until the vocabulary has the size
you want. Each merge is the single change that shortens the training text the most, so the vocabulary ends up holding
exactly the strings that occur often *in that text*. This is the original byte-pair encoding compression algorithm
(Gage, 1994), applied to tokenization by Sennrich et al. (2016).

**Byte-level: start from the 256 byte values, not from characters.** Every string is a sequence of UTF-8 bytes, and
there are only 256 possible byte values. Start the vocabulary with all 256 and no input can ever be unknown: an emoji,
a Chinese character or a binary blob is, at worst, a few byte tokens. That is why GPT-2's tokenizer is "byte-level BPE".

A UTF-8 refresher: ASCII characters (English letters, digits, punctuation) take 1 byte each. Accented Latin letters
such as "é" take 2 bytes (195, 169). Devanagari (Hindi), Chinese and Japanese take 3 bytes per character, and emoji
take 4. A byte-level tokenizer that has learned no merges for a script pays one token per *byte* of it.

**Pre-tokenization: merges do not cross word boundaries.** Before counting pairs, the text is cut into chunks with a
regular expression: words with their leading space (" love"), numbers, runs of punctuation, whitespace. Pairs are
counted only inside chunks. Without this, BPE would happily learn tokens like "e,\n" or "d the" that glue the end of
one word to the start of the next, wasting vocabulary on accidents of punctuation. Note the **leading space**: " love"
(with a space) and "love" (at the start of a line) are different tokens. That is why prompts that end in a trailing
space behave oddly with some models: the space would normally be the start of the next token.

**Encoding applies the merges in the order they were learned.** To encode new text, cut it into chunks the same way,
turn each chunk into bytes, and repeatedly apply the *earliest-learned* merge that applies, until none does. The
**merge list** (the ordered pairs) is the tokenizer; the vocabulary follows from it.

**Special tokens** such as `<|endoftext|>` (separates documents) are added to the vocabulary directly, with their own
ids, and never produced by merges. The encoder must find them *before* BPE runs, and only when you allow it: if a user
types the text `<|endoftext|>` into your chatbot, it should be encoded as ordinary characters, not as the real
document separator. Treating user text as able to produce control tokens is a prompt-injection hole (I4.2).

> **Bridge:** BPE is dictionary compression, like the dictionary inside gzip or a string-interning table: frequent
> substrings get short codes. **Where it breaks:** a compressor builds a new dictionary per file and optimizes for
> size alone; a tokenizer's dictionary is fixed when the model is trained, cannot change afterwards without
> retraining the embedding table, and is cheap only on text like its training data. Feed it another language and it
> falls back to bytes, which is the opposite of compression.

## The math

**Symbols**

| Symbol | Meaning | Shape / type |
|---|---|---|
| $\mathcal{C}$ | training corpus as a sequence of chunks, each a sequence of symbol ids | list of lists |
| $(a, b)$ | an adjacent pair of symbols | pair of ints |
| $c(a, b)$ | number of times $b$ directly follows $a$ inside a chunk, summed over the corpus | integer |
| $V$ | vocabulary size: 256 bytes + number of merges + number of special tokens | integer |
| $N_{\text{tok}}, N_{\text{char}}$ | tokens and characters in a text | integers |

**Training.** Start with every chunk as its bytes, vocabulary $\{0, \dots, 255\}$. For $k = 1, \dots, V - 256 -
n_{\text{special}}$:

1. Count $c(a, b)$ for every adjacent pair in every chunk.
2. Pick $(a^\*, b^\*) = \arg\max_{(a,b)} c(a, b)$; break ties by a fixed rule (this lab: the pair with the smaller ids)
   so training is repeatable.
3. Give it a new id $255 + k$, whose bytes are the bytes of $a^\*$ followed by those of $b^\*$, and replace every
   occurrence of $a^\*\,b^\*$ in every chunk, left to right, without overlaps ("aaa" with merge "aa" becomes "Z a").

Each merge with count $c$ removes exactly $c$ symbols from the corpus (two symbols become one, $c$ times), which is why
"most frequent pair" means "biggest compression step".

**Making it fast.** Recounting every pair after every merge costs one pass over the corpus per merge. Two tricks make
the lab's training take about 3 seconds on 1 MB:

- Count *distinct* chunks with their frequency, once. Tiny Shakespeare has about a million characters but only some
  tens of thousands of distinct chunks; " the" is stored once with its count.
- Keep the pair counts between merges, plus an index from each pair to the chunks that contain it. A merge then
  touches only those chunks: subtract their old pairs, merge, add their new pairs.

**Compression, measured.** Report **tokens per character**, $N_{\text{tok}}/N_{\text{char}}$, on held-out text (or its
inverse, characters per token). It sets cost and context: a 128-token window at 0.392 tokens per character covers about
$128/0.392 \approx 327$ characters, against 128 for a character model.

**Losses across tokenizers.** A model's loss per token depends on how much text a token holds, so comparing loss per
token across tokenizers is meaningless. Convert to nats per character (E2.1):

$$\text{nats/char} = \frac{\text{total nats}}{N_{\text{char}}} = \frac{\text{nats}}{\text{token}}\times\frac{N_{\text{tok}}}{N_{\text{char}}}.$$

F1.4 uses this to compare its GPT with the character bigram; F2.2 adds bits per byte.

## Worked example by hand

The string "aaabdaaabac" (11 bytes), no pre-tokenization, ties to the smaller pair (here "a" < "b" < ... and new ids are
larger than every byte, so "ab" beats "Za").

1. Pairs: aa ×4 (positions 1–2, 2–3, 6–7, 7–8), ab ×2, bd, da, ba, ac ×1 each. Merge **aa → Z**, left to right without
   overlap: "aa|a|b|d|aa|a|b|a|c" → Z a b d Z a b a c (9 symbols).
2. Pairs: Za ×2, ab ×2, bd, dZ, ba, ac ×1. A tie at 2: "ab" (ids 97, 98) beats "Za" (256, 97) under the rule. Merge
   **ab → Y**: Z Y d Z Y a c (7).
3. Pairs: ZY ×2, Yd, dZ, Ya, ac ×1. Merge **ZY → X** = "aaab": X d X a c (5).

Three merges, 11 bytes → 5 tokens. Note "a" alone is still needed (position 4 of the result): BPE keeps every base
symbol, so it can always fall back.

```text
== worked example by hand: BPE on 'aaabdaaabac' ==
pair counts {'aa': 4, 'ab': 2, 'ac': 1, 'ba': 1, 'bd': 1, 'da': 1} -> merge aa = Z: ZabdZabac (9 tokens)
pair counts {'ab': 2, 'Za': 2, 'ac': 1, 'ba': 1, 'bd': 1, 'dZ': 1} -> merge ab = Y: ZYdZYac (7 tokens)
pair counts {'ZY': 2, 'ac': 1, 'dZ': 1, 'Ya': 1, 'Yd': 1} -> merge ZY = X: XdXac (5 tokens)
vocabulary: 256 bytes + Z = aa, Y = ab, X = ZY = aaab; 11 bytes -> 5 tokens
```

**Encoding a new string** with these merges, "aaaab": bytes a a a a b. The earliest-learned merge that applies is aa
(rank 1): Z Z b. Next, ab does not occur, ZY does not occur: done, 3 tokens. Merges are applied by *rank*, not by
re-counting the new string.

## Key plot

![Grouped bars of tokens per character for six kinds of text and five tokenizers. On Shakespeare and modern English all are between 0.2 and 0.4. On French the two 2k-vocabulary Shakespeare tokenizers are at 0.55 against 0.22 to 0.33 for the large ones. On Hindi the 2k tokenizers are at 2.6 (one token per byte), GPT-2 at 1.5, cl100k at 1.05 and o200k at 0.30. Python code: 0.59 for the 2k tokenizers, 0.25 to 0.38 for the others. Numbers: 0.84 for the 2k tokenizers, 0.43 for GPT-2, 0.50 for cl100k and o200k](img/f1_3_tokens_per_char.png)

A tokenizer is cheap on the kind of text it was trained on. The 2,000-token Shakespeare BPE is competitive on
Shakespeare and pays one token per byte on Hindi; GPT-2 (trained mostly on English web text) is 7.7 times worse on Hindi
than on English; the newest vocabulary in the chart (o200k) brings Hindi close to English.

## From scratch in NumPy

(No NumPy is needed: BPE is counting and list surgery, so the lab uses plain Python.)

**Pre-tokenization** uses GPT-2's pattern, with the `regex` package because the standard `re` module has no `\p{L}`
("any letter in any script") or `\p{N}` ("any digit"):

```python
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

Read it left to right as alternatives: English contractions; letters with an optional leading space; digits with an
optional space; punctuation runs with an optional space; a run of whitespace that stops one short of the next
word (so that in "a", three spaces, "b", the last space stays attached as " b"); any other whitespace. On a sample line:

```text
pre-tokenized: ['ROMEO', ':', ' I', "'ll", ' be', ' there', ' at', ' 10', ':', '45', ',', ' ', ' sir', '!']
```

**Training** with incremental counts, the core of `train_bpe`:

```python
for k in range(n_merges):
    p = best_pair(counts)                       # max count, ties to the smaller pair
    new_id = 256 + k
    for wi in where.pop(p):                     # only the chunks that contain the pair
        w, f = words[wi], freqs[wi]
        for q in zip(w, w[1:]):                 # remove this chunk's old pairs (weighted by its frequency)
            counts[q] -= f
        w = words[wi] = merge(w, p, new_id)
        for q in zip(w, w[1:]):                 # add its new ones
            counts[q] += f
            where.setdefault(q, set()).add(wi)
    merges.append(p)
    vocab[new_id] = vocab[p[0]] + vocab[p[1]]   # bytes of the new token
```

Trained on the 1,003,854 training characters to $V = 2{,}000$ (256 bytes, 1,743 merges, one special token):

```text
== from scratch: train byte-level BPE on the train split ==
pre-tokenized: ['ROMEO', ':', ' I', "'ll", ' be', ' there', ' at', ' 10', ':', '45', ',', ' ', ' sir', '!']
~ training took 3.2 s
vocabulary 2000 = 256 bytes + 1743 merges + 1 special
first 12 merges: ' '+'t', 'h'+'e', ' '+'a', 'o'+'u', ' '+'s', ' '+'m', 'i'+'n', ' '+'w', 'r'+'e', 'h'+'a', ' t'+'he', 'n'+'d'
merges 1000-1005: 'eel', 'vy', ' boy', ' dou', ' state', 'esty'
longest tokens: ['NORTHUMBERLAND', ' BOLINGBROKE', ' Bolingbroke', ' Servingman', ' Buckingham', ' Gloucester']
merge list saved to outputs/f1_3/merges.json (1743 pairs; the vocabulary is rebuilt from it)
```

The first merges are the most common English pairs (" t", "he", then " t" + "he" = " the" at merge 11). The longest
tokens are speaker names in capitals: tiny Shakespeare is a play script, and "NORTHUMBERLAND:" opens hundreds of
speeches. The vocabulary is a portrait of its training text.

**Encoding** cuts the text into chunks, then applies the earliest-ranked merge present until none applies (with a
cache per distinct chunk, which is what makes encoding a megabyte fast). **Decoding** joins the bytes of all tokens and
decodes UTF-8 once at the end: a single token may hold half of a multi-byte character, which is not text on its own.

```text
== from scratch: encode, decode and the round trip ==
'ROMEO: But soft, what light' -> [813, 58, 1542, 365, 1064, 44, 435, 1272] -> ['ROMEO', ':', ' But', ' so', 'ft', ',', ' what', ' light']
validation: 111,540 characters -> 43,756 tokens = 0.392 tokens/char (2.55 chars/token)
round trip on the whole validation text: True
round trip on 10 awkward strings (accents, emoji, CJK, code, numbers, \r\n, empty): OK
'hello<|endoftext|>world' -> [257, 273, 111, 1999, 119, 270, 312] = ['he', 'll', 'o', '<|endoftext|>', 'w', 'or', 'ld']: <|endoftext|> is id 1999, one token (1 occurrence)
with specials disabled (as for untrusted user text): 15 ordinary tokens ['he', 'll', 'o', '<', '|', 'end', 'o', 'ft', 'e', 'xt', '|', '>', 'w', 'or', 'ld']
'naïve 😀' -> [b'n', b'a', b'\xc3', b'\xaf', b've', b' ', b'\xf0', b'\x9f', b'\x98', b'\x80']  (byte tokens; '😀' alone is 4 bytes)
decoding one emoji byte alone: '�' (U+FFFD: half a character is not text)
```

The round trip is exact on all 111,540 validation characters and on every awkward string, including ones whose
characters never appear in the training text (Shakespeare is pure ASCII): those fall back to byte tokens, which is
correct, just expensive. "naïve" costs two byte tokens for the "ï". Decoding a single byte of the emoji gives the
replacement character `�`; streaming APIs that send tokens one by one have to buffer incomplete characters for this
reason.

## With Hugging Face tokenizers and tiktoken

**Hugging Face `tokenizers`** implements the same algorithm in Rust. Trained on the same text with the same vocabulary
size and GPT-2 pre-tokenization (it prints spaces as `Ġ`, a printable stand-in for the byte 32):

```text
== with Hugging Face tokenizers: same text, same vocabulary size ==
~ training took 0.5 s
HF vocabulary 2000; validation 43,756 tokens = 0.392 tokens/char; round trip: True
merged tokens in both vocabularies: 1,743 of 1,743 (100%)
'ROMEO: But soft' -> mine ['ROMEO', ':', ' But', ' so', 'ft'], HF ['ROMEO', ':', 'ĠBut', 'Ġso', 'ft']
token counts on validation within 2% of each other: OK
```

The two tokenizations are the same; only the display differs (`' But'` and `'ĠBut'` are the same bytes). Every one of the 1,743 learned tokens is in both vocabularies and the token count
on validation is identical: same algorithm, same pre-tokenization, and here the same tie-breaking. That agreement is
your test that the from-scratch version is right. Rust is about 6 times faster here; on a gigabyte corpus that
difference decides which one you use.

**tiktoken** loads the vocabularies OpenAI's models use: GPT-2's (50,257 tokens) and two newer ones, `cl100k_base` and
`o200k_base` (names, sizes and which models use them: VERIFY (as of 2026-12) in the tiktoken README). Tokens per
character on six texts (the modern English, French, Hindi, Python and numbers samples are short paragraphs written for
the lab; read them in the lab file):

```text
== with tiktoken: tokens per character on different kinds of text ==
tokens per character         Shakespeare ( modern Englis        French         Hindi   Python code       numbers
mine (2k, Shakespeare)               0.381         0.393         0.551         2.609         0.592         0.837
HF BPE (2k, Shakespeare)             0.381         0.393         0.551         2.609         0.592         0.837
gpt2 (50k)                           0.307         0.200         0.330         1.540         0.379         0.430
cl100k_base (100k)                   0.265         0.196         0.260         1.052         0.250         0.496
o200k_base (200k)                    0.261         0.196         0.216         0.299         0.261         0.496
Hindi: 174 characters = 454 UTF-8 bytes (2.61 bytes/char); French 1.04 bytes/char
'1234'       gpt2 ['12', '34']                 cl100k ['123', '4']                   mine ['1', '2', '3', '4']
'12345'      gpt2 ['123', '45']                cl100k ['123', '45']                  mine ['1', '2', '3', '4', '5']
' 1234'      gpt2 [' 12', '34']                cl100k [' ', '123', '4']              mine [' ', '1', '2', '3', '4']
' 12345'     gpt2 [' 123', '45']               cl100k [' ', '123', '45']             mine [' ', '1', '2', '3', '4', '5']
'2026'       gpt2 ['20', '26']                 cl100k ['202', '6']                   mine ['2', '0', '2', '6']
' 3899.97'   gpt2 [' 38', '99', '.', '97']     cl100k [' ', '389', '9', '.', '97']   mine [' ', '3', '8', '9', '9', '.', '9', '7']
' 1000000'   gpt2 [' 100', '0000']             cl100k [' ', '100', '000', '0']       mine [' ', '1', '0', '0', '0', '0', '0', '0']
```

What it shows:

- **Training data decides cost.** On Hindi the Shakespeare BPE has no merges at all: 2.609 tokens per character is
  exactly the 2.61 UTF-8 bytes per character. GPT-2 is 7.7 times more expensive on the Hindi paragraph than on the
  English one (1.540 against 0.200). The larger, more multilingual vocabularies close the gap (o200k: 0.299). The same
  holds, less dramatically, for French. In money: an API priced per token charges the Hindi speaker several times more
  for the same message, and their context window holds several times less of it.
- **Vocabulary size helps, with diminishing returns** on English (0.200 → 0.196 → 0.196 from 50k to 200k tokens): the
  common English words were already single tokens at 50k.
- **Code** is cheaper with tokenizers that saw code: the newer vocabularies have tokens for runs of spaces
  (indentation) and common keywords.
- **Numbers are split unpredictably.** GPT-2 cuts "1234" as "12" + "34" but " 12345" as " 123" + "45"; the model has
  to learn that the "34" token in one number and the "45" token in another hold digits at different place values. The
  cl100k tokenizer cuts digits into groups of at most three from the left (VERIFY (as of 2026-12)), which is regular
  but still not aligned with place value ("1234" is "123" + "4", not "1" + "234"). This is one reason language models
  are unreliable at multi-digit arithmetic, and why tool use (a calculator, code execution, I1.4) is the production
  answer.

## In practice

- **When to use it:** byte-level BPE (or a close relative, such as SentencePiece's unigram model, VERIFY (as of
  2026-12) for a specific model) is the default for any model you train. If you use a pretrained model, you use *its*
  tokenizer, exactly, from the same checkpoint: never re-tokenize with another.
- **Failure modes:**
  - *Training the tokenizer on all the data, validation included:* a mild leak (B1.4); validation tokens per character
    looks better than it is. Fit on the training split only (P6 requires it).
  - *Comparing loss or perplexity per token across tokenizers:* meaningless; convert to nats per character or bits per
    byte (F2.2).
  - *Special tokens from user input:* encoding untrusted text with special tokens enabled lets a user inject a document
    boundary or a chat-role marker. tiktoken refuses by default (`disallowed_special`); keep it that way for user text.
  - *Decoding tokens one at a time* and printing each: broken characters (`�`) in a stream. Buffer bytes until they form
    a complete UTF-8 character.
  - *Whitespace surprises:* " Hello" and "Hello" are different tokens; a prompt ending in a space can degrade the next
    token. Strip trailing spaces from prompts unless you mean them.
  - *Counting cost in characters or words:* estimates for non-English text and code are off by factors of 2–8. Count
    with the model's own tokenizer (I4.3).
- **Defaults that work:** byte-level BPE with GPT-2-style pre-tokenization; 2k–8k tokens for a small model on a few MB
  of text (more tokens means a bigger embedding table, which a tiny model cannot afford); 32k–200k for production
  models (VERIFY (as of 2026-12)); at least one document-separator special token; the merge list saved next to the
  model and versioned with it.

## Exercises

Save your work to `my-work/F/f1_3_bpe_tokenization.md` (and `.py`) and ask for a review.

1. **By hand:** (a) Run BPE on the string "low lower lowest" *with* pre-tokenization into the chunks "low", " lower",
   " lowest" (write the space as ␣), learning 4 merges with ties broken by the smaller pair in ASCII order (␣ = 32 comes
   before letters, and new tokens come after every byte). List each merge and the chunks after it. (b) Encode the new
   word " lowly" with your merges. (c) How many bytes and how many tokens (with your merges) is " lowest"? (d) A model
   was trained with a tokenizer giving 0.25 tokens per character; its validation loss is 3.2 nats per token. Another
   model, tokenizer 0.40 tokens per character, has 2.3 nats per token. Which is better, in nats per character?
2. **Code:** (a) Train the lab's BPE with $V$ = 300, 500, 1,000, 2,000, 4,000 and 8,000 on the training split, and plot
   validation tokens per character against $V$ (log scale for $V$). Where do the returns diminish, and what does that
   suggest for a 1M-parameter model whose embedding table costs $V \times 128$ parameters? (b) Write a randomized test:
   generate 1,000 random strings from a mix of ASCII, Latin-1 letters, Devanagari, emoji and whitespace (seeded), and
   check `decode(encode(s)) == s` for each. Then break the decoder on purpose (decode each token's bytes separately and
   join the strings) and show the test catches it.
3. **Think:** Your company is choosing an LLM API for a customer-support product used in English, Hindi and Japanese.
   Two models are priced the same per million tokens and score the same on your English evaluation. What would you
   measure before choosing, how, and what could make the "same price" model several times more expensive in practice?
   Also name one quality risk (not cost) that the tokenizer creates for the non-English users.

## Takeaways

1. Byte-level BPE starts from the 256 byte values and repeatedly merges the most frequent adjacent pair; the ordered
   merge list *is* the tokenizer. Nothing is ever out of vocabulary: unseen scripts fall back to bytes.
2. Pre-tokenization (GPT-2's regex) keeps merges inside word-like chunks; words carry their leading space.
   Encoding applies merges by learned rank; decoding joins bytes, then decodes UTF-8 once.
3. The from-scratch BPE (2,000 tokens, 3 s) learns exactly the Hugging Face vocabulary and token counts on tiny
   Shakespeare: 0.392 tokens/char, 2.55 characters per token, exact round trip.
4. Token cost depends on what the tokenizer was trained on: GPT-2 needs 0.20 tokens/char for English and 1.54 for
   Hindi; o200k 0.20 and 0.30. Cost, context length and latency all scale with tokens, not characters.
5. Special tokens are added outside the merges and must not be produced from untrusted text; numbers are split
   unpredictably, which is one reason models are bad at arithmetic.

**What builds on this:** [F1.4](f1_4_small_gpt.md) (the GPT trains on these tokens, and its loss is converted to nats
per character); [F2.2](f2_2_pretraining.md) (tokenizing and packing a pretraining corpus, bits per byte);
[I1.1](../I/i1_1_llm_apis.md) (counting tokens for API calls); [I2.1](../I/i2_1_embeddings_semantic_search.md)
(chunking documents by tokens); [I4.2](../I/i4_2_llm_security.md) (special tokens and injection);
[I4.3](../I/i4_3_cost_latency.md) (cost and context budgets); P6.

**References:** P. Gage, "A New Algorithm for Data Compression", C Users Journal, 1994 (VERIFY). R. Sennrich, B.
Haddow, A. Birch, "Neural Machine Translation of Rare Words with Subword Units", ACL 2016, arXiv:1508.07909 (VERIFY
link). A. Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2, section 2.2 on byte-level BPE),
OpenAI, 2019 (VERIFY). Hugging Face `tokenizers` documentation and the `tiktoken` README (VERIFY (as of 2026-12)).
