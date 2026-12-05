# P6 Small GPT from scratch

Part F · starts week 20 · due course week 22 · GPU: helpful · ~5.5 h of project time

## The goal

Build a small GPT end to end, with no pretrained parts: pick a plain-text corpus, train your own byte-level BPE
tokenizer on it, write a decoder-only transformer, train it, and generate text with several decoding strategies. Then
measure it honestly: validation loss in nats per character next to two baselines you trained before writing any
transformer code (a character bigram and an LSTM), perplexity and bits per byte, and how much a KV cache speeds up
generation. The question it answers: *do you understand every piece of a language model well enough to build one,
train it, and say with numbers how good it is?*

## Why it matters for the job

Every LLM engineering interview eventually asks how a GPT works, and "I built one" is only convincing with the details
right: the causal mask, the shift between inputs and targets, why validation loss must be compared per character when
the tokenizers differ, what temperature and top-p do to the distribution, and why a KV cache helps. An interviewer
reading this project sees whether you split text without leakage, beat a baseline before celebrating, compare models on
the same unit, and describe what your model cannot do. The model will produce plausible nonsense; the skill on show is
measuring and explaining it.

## Data

Choose one plain-text source of about 1–10 MB. It lives in `data/` (gitignored) and is never committed.

- **Tiny Shakespeare** (the default; 1.1 MB, the file the E2 labs already downloaded to
  `data/tiny_shakespeare/input.txt` from Andrej Karpathy's `char-rnn` repository). The texts are public domain; VERIFY
  (as of 2026-12) the repository's licence for the file itself before redistributing anything.
- **Public-domain books** from Project Gutenberg (for example several novels by one author, 2–10 MB). Strip the Project
  Gutenberg header and footer from each file, and VERIFY (as of 2026-12) the Project Gutenberg terms of use and the
  public-domain status in your country.
- **TinyStories** (short, simple stories written by language models; Eldan and Li, 2023) for the `GPU_SCALE` run: take
  a 5–10 MB slice. Available on the Hugging Face Hub; VERIFY (as of 2026-12) the dataset name, size and licence on its
  page.
- **Your own writing** (notes, a blog): fine if there is enough of it and nothing private or other people's data in it.

**Split rule (B1.4, applied to text).** Split into train and validation by **contiguous blocks** (for example the last
10% of the file, or every 10th block of 100 KB), never by random lines: neighbouring lines share names, phrases and
scenes, so a random split puts near-copies of validation text in training. Fit everything (the tokenizer included) on
the training split only.

## Milestones

| Milestone | Week | Deliverable | Hours |
|---|---|---|---|
| M0 Corpus and baselines (optional head start) | 20 | `my-work/P6/DATA_CARD.md` (source, licence, size, how you split), `m0_baselines.py`: validation loss in nats per character of the character bigram (E2.1) and your LSTM (E2.2) | 1 |
| M1 Tokenizer and first training run | 21 | your F1.3 BPE trained on the training split (saved), tokens per character on validation; the F1.4 GPT at CPU size overfitting one batch, then a first run with its validation loss in nats per character next to the M0 baselines | 1 |
| Due: the full project | 22 | everything in Requirements, `README.md`, `MODEL_CARD.md` | 3.5 |

F1.1–F1.4 (week 21) teach the model and the tokenizer; F2.2 (perplexity, bits per byte) and F2.4 (decoding, KV cache)
in week 22 teach what the due milestone needs. Ask for a review after M1 if you want feedback before the deadline.

## Requirements

1. **Data card and split** (M0). Source, licence (marked VERIFY with the date you checked), size in characters and
   bytes, the character set (ASCII or not), the contiguous split and its sizes.
2. **Baselines** (M0). On the validation split, in nats per character: the character bigram with add-one smoothing,
   and a character LSTM (your E2.2 model or a larger one; state its size and steps). Write both numbers down; P6 must
   beat the bigram (checkpoint CP4).
3. **Tokenizer.** Your own byte-level BPE (F1.3), trained on the training split only, with a vocabulary of about
   1,000–4,000 and at least one special token (`<|endoftext|>`). A test that `decode(encode(s)) == s` on the
   validation text and on awkward strings (accents, emoji, digits, leading spaces). Report tokens per character on
   validation, and compare with GPT-2's tokenizer (`tiktoken`) on the same text.
4. **Model.** Your decoder-only transformer (F1.4): token and position embeddings (or RoPE), pre-LN blocks with causal
   multi-head self-attention and an MLP, a final LayerNorm, and a language-model head with tied weights. A shape trace
   and the parameter count. Show that it overfits a single batch to near-zero loss before the real run (C4.3).
5. **Training.** AdamW with weight decay on matrices only, linear warmup and cosine decay, gradient clipping, random
   contiguous blocks from the training tokens, fixed seeds. At least the CPU size: 4 layers, $d = 128$, 4 heads, block
   size 128, about 2,000 steps (10–20 minutes on the course laptop's CPU). The `GPU_SCALE` run (6 layers, $d = 384$, 6 heads, block 256, fp16 with a gradient scaler
   on a T4; VERIFY the GPU you get) is encouraged; it is what the "sample quality" line of the rubric expects. Plot train
   and validation loss against steps.
6. **Evaluation.** Validation loss converted to **nats per character** (total nats over the validation tokens divided
   by the number of characters they cover), next to the bigram and the LSTM, in one table. Also perplexity per token
   and bits per byte (F2.2), with the conversions written out. Say how much context each model had when evaluated.
7. **Decoding.** From the same prompt, samples under greedy, beam search, temperature 0.7 and 1.2, top-k and top-p,
   with fixed seeds, and one paragraph on what each strategy did (repetition, coherence, variety, nonsense).
8. **KV cache.** Generation with and without your KV cache (F2.4): show the outputs are identical under greedy decoding,
   and report tokens per second for both, with the prompt and output lengths.
9. **README report** (800–1,500 words): corpus and split, tokenizer, model and training set-up, the loss curves, the
   comparison table, the samples, the KV-cache result, and **one thing that surprised you**, with the evidence.
10. **Model card** (`MODEL_CARD.md`, `[RAI]`, §6.10 of `course/STYLE_GUIDE.md`): training data and its licence, intended
    use (learning and demonstration), out-of-scope uses, limitations (it produces plausible nonsense; it repeats the
    corpus's style and biases; it is not a source of facts), and the metrics.
11. **Hygiene.** No weights, checkpoints or datasets in git. The command to reproduce each number is in the README. If
    you used Colab or Kaggle, say which GPU and how long the run took.

*Fast path:* requirements 1, 2 (bigram only), 3 (round-trip test, no tiktoken comparison), 4, 5 at CPU size, 6, 7
(greedy, temperature 0.7 and top-p only), a 500-word README and a half-page model card. The KV cache may be described
instead of measured.

## Deliverables

All in `my-work/P6/`:

- M0: `DATA_CARD.md`, `m0_baselines.py`
- M1: `tokenizer.py` (or your F1.3 file) and the saved merges, `model.py`, `train.py`, the first loss numbers in the
  README
- Due: `generate.py` (decoding strategies and the KV cache), `README.md`, `MODEL_CARD.md`, `figures/` with the loss
  curves and the comparison table

Ask for a review at the end with `Review my-work/P6/README.md`.

## How it is graded

The full rubric with its scoring guide is in `answers/projects/P6/REFERENCE.md` (you do not open it). Criteria and
weights, out of 100:

| Criterion | Weight |
|---|---|
| Corpus, licence and contiguous split; tokenizer fitted on train only | 10 |
| Baselines (bigram and LSTM) in nats per character, recorded before the GPT | 10 |
| Tokenizer: own BPE, round-trip tests, tokens per character, comparison with GPT-2's | 10 |
| Model and training: correct causal transformer, overfit-one-batch check, sound optimizer set-up, loss curves | 20 |
| Evaluation: nats per character beside the baselines, perplexity and bits per byte converted correctly, beats the bigram | 15 |
| Decoding strategies and KV cache: correct implementations, same prompt and seeds, honest description | 15 |
| README and model card | 15 |
| Sample quality (`GPU_SCALE` run, or a CPU run that clearly beats the LSTM) | 5 |

**Pass ≥ 70%.** P6 counts towards checkpoint CP4 (end of Part F), which also requires P6 to beat the bigram baseline
on validation loss.

## Stretch goals

- A small scaling study (F2.3): 4–6 model sizes on the same data and steps; plot validation loss against parameters.
- Compare your tokenizer's vocabulary size (500, 2,000, 8,000) on nats per character at a fixed compute budget.
- Replace learned position embeddings with RoPE and compare validation loss and samples.
- Train on a second corpus (a programming language, another natural language) and compare tokens per character and
  loss.

## Topics used

A6.4, B1.4, C3.1, C3.2, C4.1, C4.2, C4.3, E2.1, E2.2, E2.4, F1.1, F1.2, F1.3, F1.4, F2.2, F2.4
