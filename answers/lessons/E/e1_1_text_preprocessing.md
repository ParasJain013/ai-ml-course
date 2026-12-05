# Answer key: E1.1 Text preprocessing: normalization, word and character tokenization, vocabularies, n-grams

Lesson: [`lessons/E/e1_1_text_preprocessing.md`](../../../lessons/E/e1_1_text_preprocessing.md)

## Exercise 1 (by hand)

**Solution.**

(a) Tokens (lowercased; "didn't" stays whole because the apostrophe is internal):

- s1: i, didn't, like, it, ., i, didn't, hate, it, .
- s2: didn't, like, the, ending, !

Counts: didn't 3; i, it, like, "." 2 each; hate, the, ending, "!" 1 each. With `min_freq = 2` and ties alphabetical
("." sorts before letters): `<pad>` 0, `<unk>` 1, didn't 2, "." 3, i 4, it 5, like 6.

- s1 → $(4, 2, 6, 5, 3, 4, 2, 1, 5, 3)$ (hate → `<unk>`)
- s2 → $(2, 6, 1, 1, 1)$ (the, ending, ! → `<unk>`)

Batch `(2, 10)`: s2 padded with five 0s, $(2, 6, 1, 1, 1, 0, 0, 0, 0, 0)$. Mask: row 1 all ones; row 2 five ones then
five zeros. Note that "hate" (the word that makes s1 interesting) became `<unk>`, as "not" did in the lesson.

(b) s2 has $L = 5$ tokens. Bigrams ($5 - 1 = 4$): (didn't, like), (like, the), (the, ending), (ending, !). Trigrams
($5 - 2 = 3$): (didn't, like, the), (like, the, ending), (the, ending, !). In general a sequence of length $L$ has
$L - n + 1$ $n$-grams, and none if $L < n$.

(c) $f(r) = 60{,}000 / r$: rank 10 ≈ **6,000**, rank 1,000 ≈ **60**, rank 60,000 ≈ **1**. Coverage of the top 1,000:
$H_{1000}/H_{60000} \approx (\ln 1000 + 0.58)/(\ln 60000 + 0.58) = 7.49/11.58 \approx$ **0.65**. (The exact harmonic sums give
0.646.) The top 1.7% of the vocabulary covers about two thirds of the tokens.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Correct tokens, including "didn't" kept whole and punctuation as tokens | 2 |
| (a) Correct vocabulary and ids, with `<pad>`/`<unk>` reserved and the tie-break applied | 2 |
| (a) Correct encodings, padded batch and mask | 2 |
| (b) Bigrams, trigrams and the $L - n + 1$ formula (with the $L < n$ case) | 2 |
| (c) The three counts | 2 |
| (c) Coverage ≈ 0.65 via the harmonic-number approximation | 2 |

**Likely mistakes:**

- Splitting "didn't" into "didn", "'", "t" (that is what `\w+` alone does), or forgetting to lowercase "Didn't".
- Giving `<unk>` or `<pad>` an id after the words, or counting them as tokens that need `min_freq`.
- Building the mask from "id != 0" and getting it right here by luck; say it comes from the lengths.
- (c) Answering 1,000/60,000 ≈ 1.7% for the coverage (counting words, not tokens).

## Exercise 2 (code)

**Solution:** [`e1_1_text_preprocessing_ex2.py`](e1_1_text_preprocessing_ex2.py).

```text
== 2(a) one normalization change at a time (vocabulary from train, OOV on test) ==
lab default (NFKC, lower, numbers kept)  distinct  81,535  vocab(min_freq 5)  30,190  test OOV 1.94%
no lowercasing                           distinct 101,044  vocab(min_freq 5)  34,747  test OOV 2.42%
numbers -> <num>                         distinct  80,216  vocab(min_freq 5)  29,826  test OOV 1.91%
no NFKC                                  distinct  81,540  vocab(min_freq 5)  30,191  test OOV 1.94%
lowercasing merges, e.g.: 'the' 290,177 + 'The' 45,080; 'it' 66,648 + 'It' 12,304; 'bad' 8,825 + 'Bad' 338; 'great' 8,403 + 'Great' 564; 'us' 3,228 + 'Us' 27
'US' (capitals) appears 534 times and 'us' 3,228: lowercasing merges the country into the pronoun
numbers: 565 distinct digit tokens (32,911 occurrences) become one '<num>' (38,642); '10' alone appears 4,344 times, mostly in ratings like 7/10
NFKC changes the number of distinct tokens by +5 (IMDB is mostly plain ASCII)

== 2(b) padding waste in batches of 32, truncated at 512 tokens ==
random batches: 51.9% of the positions are padding; sorted by length: 0.13%
computation per epoch with bucketing / without: 0.48 (in padded token positions)
```

**(a) Reading it.** Lowercasing matters most: without it there are 24% more distinct tokens (101,044 against 81,535),
the `min_freq` 5 vocabulary grows by 4,557 words and the OOV rate rises, because every sentence-initial word
("The", "It", "Great") becomes a separate, rarer token. The cost of lowercasing is visible too: "US" (534) merges into
the pronoun "us" (3,228). For sentiment that is harmless; for a model that must recognize countries or companies it is
not. Number placeholders barely change the vocabulary size (565 digit tokens out of 81,535) but delete a strong signal:
"10" appears 4,344 times, mostly in ratings written as "7/10" or "10/10", and E1.2 finds "7" and "4" among the
strongest sentiment features. (The `<num>` count is higher than the count of pure-digit tokens because the regex also
replaces digits inside tokens such as "1980s" or "2nd".) NFKC changes almost nothing on IMDB because the reviews are
mostly plain ASCII; it matters on user-typed, multilingual or copy-pasted text, and it costs nothing, so keep it.

**(b)** With random batches about half of every padded tensor is padding (reviews range from tens to 512 tokens).
Sorting by length makes the lengths inside a batch nearly equal, so padding almost disappears and the work per epoch
drops to 0.48 of the random case. In practice you sort within large shuffled chunks and shuffle the order of the
batches, so the model does not see all the short reviews first (which biases the early updates).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) One change at a time against a fixed baseline, vocabulary fitted on train only, OOV on test | 3 |
| (a) Reports distinct tokens, vocabulary size and OOV for each setting | 2 |
| (a) Identifies lowercasing as the biggest effect and shows merged pairs, including a harmful merge (US/us) | 2 |
| (a) Explains the number placeholder's cost (ratings) despite its tiny vocabulary effect | 2 |
| (b) Correct padding computation for random and length-sorted batches | 3 |
| (b) Mentions shuffling buckets so training order is not sorted by length | 2 |

**Likely mistakes:**

- Changing several settings at once, so the effect of each is unknown.
- Fitting the vocabulary on train + test (the OOV rate then becomes 0 for `min_freq` 1).
- Reporting OOV over distinct words instead of tokens.
- Computing padding against the global maximum length instead of the per-batch maximum.

## Exercise 3 (think)

**Strong answer:** Keep: NFKC (users paste from many sources; Turkish and German text needs consistent accents) and
lowercasing for the free text, but with care: Turkish dotted/dotless i ("İ"/"i", "I"/"ı") lowercases differently from
English, so use a locale-aware casefold or accept the merge after checking it on Turkish tickets. Replace emails,
URLs and customer names with placeholders (`<email>`, `<url>`, and ideally a name detector): they carry no routing
signal, they blow up the vocabulary with one-off tokens, and they are personal data that should not end up in a
vocabulary file or embedding table. Do **not** apply a generic number placeholder: error codes (`ERR-4012`) and version
numbers are probably the strongest routing signals. Tokenize them as single tokens (a regex rule for `[A-Z]+-\d+` and
`v?\d+\.\d+(\.\d+)?`) rather than letting the word tokenizer split "ERR", "-", "4012". Stack traces: keep exception
class names and the top frames' module names, drop line numbers and memory addresses. New module next quarter: its error
codes are not in the vocabulary, so they all map to `<unk>` (or to an `<err>` placeholder) and the model routes them by
the remaining words, probably badly. Detect it by monitoring the OOV rate and the share of `<unk>` error codes per day,
and per-class accuracy on a weekly labelled sample; handle it with a prefix-based feature (`ERR-41xx` → module), a
character or subword tokenizer for codes, and a scheduled re-fit of the vocabulary and model with the new tickets, with
the tokenizer version stored next to the model.

**Weak answer:** "Lowercase everything, remove numbers and punctuation, and use a standard tokenizer. If new words
appear, retrain."

**Why the weak one fails:** it deletes the error codes and version numbers, ignores the multilingual (Turkish) and
privacy (names, emails) issues, and has no way to *notice* that new codes appeared.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Keeps error codes and versions intact (custom token rules), and explains why | 2 |
| Placeholders for emails, URLs, names, with the privacy argument | 2 |
| Language issue (Turkish casing, accents, NFKC) | 1 |
| New codes → `<unk>`: detection (OOV / `<unk>`-code monitoring, per-class accuracy) | 2 |
| A handling plan (prefix features, subwords, scheduled re-fit with versioned tokenizer) | 1 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: tokenization, vocabularies and padding
(E1.1); leakage when fitting on data (B1.4); subword tokenization as the fix for unseen words (F1.3, later).
