# P6 reference notes and rubric

Brief: [`projects/P6/BRIEF.md`](../../../projects/P6/BRIEF.md). These notes are for the reviewer. The reference run
[`reference_run.py`](reference_run.py) uses the brief's default corpus (tiny Shakespeare, last 10% as validation), the
M0 baselines, a byte-level BPE with 2,000 tokens (the Hugging Face `tokenizers` library, for speed; the learner writes
their own in F1.3), and a GPT at the brief's CPU size (4 layers, $d = 128$, 4 heads, block 128, tied embeddings,
AdamW with warmup and cosine decay, clipping at 1, 2,000 steps of 32 blocks). It also shows the six decoding
strategies and a KV-cache timing. It is not the learner's solution; it fixes what the numbers should look like.

## What a strong submission looks like

- **A data card and a leak-free split.** Source with its licence marked VERIFY and dated; size in characters and
  bytes; whether the text is ASCII (it matters for bits per byte); a contiguous split (last 10%, or every $k$-th large
  block), with the reason random lines would leak. The tokenizer is trained on the training split only, and the README
  says so.
- **Baselines recorded before the transformer.** The character bigram (add-one) and an LSTM, both in nats per
  character on the same validation text, with the LSTM's size and steps. On tiny Shakespeare the bigram is 2.482; the
  E2.2 lab LSTM (59 units, 2,000 steps) is 1.825, and a 256-unit LSTM trained for 3,000 steps reaches 1.538 (reference
  run). Either is acceptable as "your E2.2 LSTM"; the bigger one is the honest bar.
- **A tokenizer that round-trips.** `decode(encode(s)) == s` on the whole validation text and on awkward strings
  (accents, emoji, digits, leading spaces, `\r\n`); special tokens never produced by merges; the merge list saved. Tokens
  per character on validation reported (about 0.39 at 2,000 tokens on tiny Shakespeare, i.e. 2.5 characters per token),
  and compared with GPT-2's tokenizer on the same text (GPT-2's 50k vocabulary, trained on web text, is not
  automatically better on Shakespeare's spelling: a strong report measures instead of assuming).
- **A model whose pieces are checked.** A shape trace, the parameter count (about 1.07M at CPU size with a 2,000
  vocabulary and tied weights, of which 256k are the embedding), the initial loss near $\ln V$ (7.6 for $V = 2{,}000$),
  and an overfit-one-batch run whose loss goes towards 0 (0.03 after 300 steps in the reference run). The causal mask is
  tested (changing a future token does not change earlier logits).
- **Sound training.** AdamW with weight decay on matrices only; warmup then cosine decay; clipping; train and
  validation curves on one plot; validation evaluated on a fixed set of blocks.
- **The comparison table done right.** Nats per character computed as total validation nats divided by the number of
  characters those tokens cover (not loss per token, and not loss per token times tokens per character computed on a
  different text). Perplexity per token and bits per byte, with the conversions written out ($e^{\mathcal{L}}$;
  $\mathcal{L}_{\text{char}}/\ln 2$ for ASCII text). A sentence on context: the GPT sees at most 128 tokens (about 330
  characters), the LSTM baseline carries its state through the whole validation text.
- **Decoding with an honest paragraph.** Same prompt, fixed seeds, six strategies. Greedy and beam search loop
  (the reference run: "sir, sir, sir, sir" under greedy and an endless "JULIET: / Nurse:" list under beam search); temperature 1.2 produces non-words; 0.7, top-k and top-p
  are the most readable. The paragraph names these effects and links them to the distribution (low temperature and
  greedy concentrate on the mode; truncation removes the tail that produces non-words).
- **A KV cache that is shown to be correct.** Identical greedy outputs with and without the cache, then tokens per
  second for both, with prompt and output lengths. On CPU at this size the speed-up is about 2× for 120 tokens (the
  model is small and per-step overhead dominates); a strong report says why and predicts how it grows with context
  length.
- **A model card that does not oversell.** Intended use: learning, demonstration. Out of scope: anything factual, any
  user-facing text. Limitations: plausible nonsense, archaic style, the corpus's views (and Shakespeare's characters'
  insults) reproduced; the licence of the corpus.

## Reference approach and expected numbers

Real output (`uv run python answers/projects/P6/reference_run.py`, CPU; `~` lines vary by machine):

```text

== M0: corpus and contiguous split ==
tiny Shakespeare: 1,115,394 characters, all ASCII: True; train 1,003,854, validation 111,540 (last 10%, contiguous)

== M0: baselines in nats per character on validation ==
uniform over 65 characters: 4.1744
unigram (add-one): 3.3473
bigram (add-one): 2.4819
LSTM (hidden 256, 350,593 parameters, 3,000 steps of 32 x 64): 1.5378
~ LSTM: 116 s

== M1: byte-level BPE trained on the training split only ==
vocabulary 2000; train 348,578 tokens; validation 43,756 tokens, 0.392 tokens/char (2.55 chars/token)
round trip on validation text exact: True
'ROMEO: But soft' -> ['ROMEO', ':', 'ĠBut', 'Ġso', 'ft']

== GPT at CPU size: 4 layers, d 128, 4 heads, block 128 ==
parameters 1,065,728 (tied embedding 256,000); initial loss 7.613 (ln 2000 = 7.601)
overfit one batch: loss after 300 steps 0.0287
step  250: train 5.5104 nats/token, val 4.6860 nats/token = 1.8385 nats/char
step  500: train 4.3749 nats/token, val 4.2700 nats/token = 1.6753 nats/char
step  750: train 4.0222 nats/token, val 4.1075 nats/token = 1.6115 nats/char
step 1000: train 3.8156 nats/token, val 3.9954 nats/token = 1.5675 nats/char
step 1250: train 3.6652 nats/token, val 3.9474 nats/token = 1.5487 nats/char
step 1500: train 3.5453 nats/token, val 3.9067 nats/token = 1.5327 nats/char
step 1750: train 3.4627 nats/token, val 3.8724 nats/token = 1.5193 nats/char
step 2000: train 3.4159 nats/token, val 3.8572 nats/token = 1.5133 nats/char
~ GPT training: 602 s

validation, nats per character: bigram 2.4819 | LSTM 1.5378 | GPT 1.5133
GPT: perplexity per token 47.33, per character 4.54; bits per byte 2.1833 (ASCII text: 1 character = 1 byte)
(the LSTM reads the validation text as 16 long streams with its state carried; the GPT sees at most 128 tokens of context, on average 64)

== decoding from 'ROMEO:' ==
--- greedy:
ROMEO:
I'll be so, sir, sir, sir,
I'll be a bawd, sir.

AUTOLYCUS:
I'll be a bawd, sir, sir, sir, sir, sir,
I have a bawd, sir, a bawd
--- beam 4:
ROMEO:
O, my lord!

JULIET:

JULIET:

Nurse:

JULIET:

Nurse:

Nurse:

Nurse!

JULIET:

JULIET:

JULIET:

Nurse!

JULIET:

JULIET:


--- temperature 0.7:
ROMEO:
And, gentle Richard, shall the earthly stay;
And that he shall become on my state.

QUEEN MARGARET:
But not your highness' cure I weeping thee:
But I'll tell you then.

QUEEN MARGARET:
Yea, holy Edward
--- temperature 1.2:
ROMEO:
So true may proveter shall the heavy three stranger:
Romeo! Lordman is gone hither, brother, aged,
Up in the slood well hath keeping thee day.
How quickly murder man? be you swain; you pain,
That
--- top-k 20:
ROMEO:
And in thy brother's love the earth;
So many, that he shall be thy heartily be so,
And make her mouths in the whilstrawdle of death's woose.
I have been, nor to make thee, thy w
--- top-p 0.9:
ROMEO:
And while I may fly, the heavy bar;
And that he shall be spake the state of this:
I think, with wretched ear, ere well hath weeping
In tears that's tender treaven years of years.

Nurse:
Along stay

== generation speed with and without a KV cache (greedy, prompt + 120 tokens) ==
identical outputs: True; ~ without cache 423 tokens/s, with cache 829 tokens/s

== done ==
~ elapsed: 804.4 s
```

**Expected ranges for a learner's CPU-size run** on tiny Shakespeare (their own BPE, 1,000–4,000 tokens, 2,000 steps):
validation loss about 1.45–1.65 nats per character (reference 1.513), which beats the bigram (2.482) by a wide margin and lands
level with a well-trained LSTM (1.538). That is the honest CPU-size result: a 1M-parameter transformer with 128 tokens
of context and 2,000 steps is not yet better than a 350k-parameter LSTM that reads the text as one long stream; the
`GPU_SCALE` run (about 10M parameters, block 256) is where it pulls clearly ahead. A value **below about 1.3** at CPU size
should make you check the causal mask and the target shift before praising it. Loss per token is about 3.9 nats
(perplexity about 47) with a 2,000-token vocabulary; it is not comparable with the character models until converted.
Training time: the reference run's 2,000 steps took about 10 minutes on the course laptop (4 threads), longer than the
syllabus's "a few minutes"; a learner whose run takes 10–20 minutes on CPU is not doing anything wrong. The KV cache
roughly doubled greedy generation speed here (423 → 829 tokens/s for 120 new tokens); expect a larger factor with
longer contexts, since without a cache every step recomputes all previous positions.

## Rubric

| Criterion | Weight | Full marks | Partial | Zero |
|---|---|---|---|---|
| Corpus, licence, contiguous split; tokenizer fitted on train only | 10 | All present; split contiguous with the leakage reason; licence marked VERIFY with a date | Split right but licence or sizes missing | Random split of lines, or tokenizer trained on all text |
| Baselines in nats per character | 10 | Bigram and LSTM on the same validation text, LSTM size and steps stated, recorded before the GPT | Bigram only, or LSTM without its settings | No baseline, or baselines on a different split |
| Tokenizer | 10 | Own byte-level BPE, saved merges, round-trip tests including awkward strings, tokens per character, GPT-2 comparison | Works but tests only plain text, or no comparison | Uses a library tokenizer as the submission, or no round-trip check |
| Model and training | 20 | Correct causal pre-LN GPT with tied head; shape trace; initial loss near $\ln V$; overfit one batch; AdamW (decay on matrices only), warmup + cosine, clipping; train and validation curves | One or two of the checks missing, or a sound set-up with one flaw (decay on LayerNorm, no warmup) | Mask wrong (the model sees the future: suspiciously low loss), or no validation curve |
| Evaluation | 15 | Nats per character computed correctly beside both baselines; perplexity and bits per byte with conversions; beats the bigram; context lengths stated | Correct numbers but conversions not shown, or units mixed in one place | Loss per token compared with loss per character, or does not beat the bigram without comment |
| Decoding and KV cache | 15 | Six strategies from the same prompt with seeds; a paragraph tying each behaviour to the distribution; cache output identical to no-cache, both speeds reported | Strategies present but description thin, or cache timed without the correctness check | Strategies mislabelled (top-p implemented as top-k), or no cache and no description |
| README and model card | 15 | All sections; a real surprise with evidence; card with intended use, out of scope, licence, limitations, metrics | README thin or no surprise; card generic | Missing |
| Sample quality | 5 | `GPU_SCALE` run with readable verse-like samples, or a CPU run clearly below the LSTM | CPU run between LSTM and bigram, samples with real words | Samples mostly non-words at temperature 0.7 |

Pass ≥ 70. CP4 additionally requires the validation loss to beat the bigram baseline (2.482 on tiny Shakespeare).

## Common mistakes and how to spot them in a review

- **Comparing per-token loss with per-character loss.** A BPE model's loss per token (about 3.9 nats here) looks much
  worse than the bigram's 2.48 per character, or, divided by the wrong ratio, much better. Check the conversion line:
  total nats over the validation tokens divided by the characters those tokens decode to.
- **A causal-mask bug.** Validation loss far below the LSTM after a few hundred steps (for example under 1.0 nats per
  character at CPU size) is the signature of a model that can see the next token. Ask for the test that changes a future
  token and compares earlier logits.
- **Tokenizer trained on all the text.** Look at the tokenizer script's input path. The effect on the loss is small, but
  it is the leakage habit the course is drilling.
- **Off-by-one between inputs and targets.** Targets equal to inputs (no shift) give a loss that collapses to near 0;
  targets shifted by two give a loss that never gets near the LSTM.
- **Validation on random blocks that change every evaluation.** The curve becomes noisy and comparisons between runs
  meaningless; validation should use a fixed set of blocks (or the whole split).
- **Weight decay on embeddings, LayerNorm and biases**, or no warmup with a high learning rate: training is unstable
  early or slightly worse; not fatal, but the brief asks for decay on matrices only.
- **Top-p implemented without sorting**, or keeping tokens until the mass *exceeds* $p$ but dropping the one that
  crosses it (so the set can be empty). Ask for a tiny test on a hand-made distribution.
- **KV cache that silently differs.** Position indices restarted at 0 for each new token, or the cache not cleared
  between prompts: outputs drift from the no-cache version after the first token. The identical-output check catches it.
- **Generation past the block size.** Learned position embeddings have only `block_size` rows; generating beyond it
  either crashes or (with cropping) silently changes the positions the cache holds.

## Production questions to ask in the review

- Your model's validation loss is X nats per character. What would you need to change to halve the gap to the LSTM,
  and which of those changes would also hold at 100 times the data? (Bigger model and more steps, the GPU run; a scaling
  argument from F2.3.)
- If this tokenizer were deployed for a multilingual product, what would happen to tokens per character for languages
  it never saw, and what does that do to cost and context length (I4.3)?
- How would you serve this model to 100 concurrent users? Where does the KV cache's memory go, and how does it scale
  with batch size and context length?
- A user reports that the model "quoted a real person". How could that happen with your corpus, and what would you
  check (memorization of training text: search the training split for the generated span)?
- What in your model card would change if the corpus were scraped forum posts instead of public-domain plays?
