# F3.1 Instruction tuning (SFT): chat templates, data format, what changes in the model

**Core** · Part F, week F3 (course week 23) · ~2.5 h · Lab:
[`labs/F/f3_1_instruction_tuning.py`](../../labs/F/f3_1_instruction_tuning.py)

## Why it matters

A pretrained model continues text; it does not answer you. F3.4 showed the difference: asked for the capital of
Australia, the base model wrote the answer and then the next quiz question. **Supervised fine-tuning (SFT)**, also
called instruction tuning, is the step that turns a base model into an assistant, and it is the step you are most
likely to run yourself: adapting an open model to your company's tasks, tone or output format (with LoRA, J1.3).
Three details decide whether it works: the data must be in the exact **chat template** the model will be used with,
the loss must be taken only on the response, and the model must learn to emit its end-of-turn token. Get one wrong and
the model trains without errors, its loss goes down, and it still rambles, imitates users or never stops.

## Prerequisite check

- Can you write the training loop of F1.4's GPT, with inputs and targets shifted by one token? If not, revisit
  [F1.4](f1_4_small_gpt.md).
- Do you know what `ignore_index=-100` does in `F.cross_entropy`? If not, revisit
  [C1.4](../C/c1_4_stable_softmax_cross_entropy.md) and the MLM labels in [F2.1](f2_1_bert_gpt_t5.md).
- Can you load a model and its tokenizer and print what `apply_chat_template` produces? If not, revisit
  [F3.4](f3_4_open_models_cpu.md).
- Do you know how much memory AdamW keeps per parameter? If not, revisit [C3.1](../C/c3_1_optimizers.md).
- Do you know what catastrophic forgetting is? If not, revisit [D2.1](../D/d2_1_transfer_learning.md).

## Intuition

**SFT is the same next-token training as pretraining, on different text.** Nothing new is added to the model: no new
layer, no new loss function. You take a pretrained model and continue training it on conversations in which an
assistant answers instructions well. Three things change:

1. **The data is conversations, flattened into one string by a chat template.** Roles become special tokens:
   `<|im_start|>user … <|im_end|>`, `<|im_start|>assistant … <|im_end|>` (ChatML, which SmolLM2 uses), or
   `<|user|> … <|end|><|assistant|> … <|end|>` (the tiny format this lab invents). The model learns that after
   `<|assistant|>` comes an answer, and after the answer comes `<|end|>`.
2. **The loss is masked to the response.** The user's words are input, not something the model should learn to write.
   Their positions get label `-100`, so `cross_entropy` ignores them. Only the assistant's tokens, including the
   final end token, give a loss.
3. **The model learns to stop.** Generation stops when the model emits the end-of-turn token (F3.4's `eos_token_id`).
   That token is trained like any other response token, which is why it must be in the labels.

**What SFT changes, and what it does not.** SFT changes *behaviour*: the format of the answers, when to stop, the tone,
following an instruction instead of continuing it. It adds little *knowledge*. A few thousand examples cannot teach
facts the base model never saw, and trying to (fine-tuning on documents to "add knowledge") mostly teaches the model to
sound confident about them, which feeds hallucination (F3.3). The InstructGPT and LIMA papers both found that a modest
number of high-quality examples does most of the work (VERIFY the exact counts in each paper). Anything the fine-tuning
data does not include, such as old skills, can be forgotten.

> **Bridge:** a chat template is a wire protocol. Client and server must agree on exactly how a message is framed,
> including the delimiters, or the server misparses it. SFT is training the server on that protocol.
> **Where it breaks:** a real server rejects a malformed request with an error. A model fed the wrong template still
> answers, just worse, and nothing in the logs tells you. You catch it only by printing the exact string the model
> receives and by evaluating outputs.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{s}$ | one training sequence: prompt tokens followed by response tokens | `(T,)` |
| $P$ | number of prompt tokens (system + user turn + the assistant header) | integer |
| $T$ | total length of the sequence | integer |
| $m_t$ | loss mask: 1 if token $s_t$ is a response token, else 0 | `(T,)` |
| $\ell_t$ | loss at position $t$: $-\log p_\theta(s_t \mid s_{<t})$ | scalar |
| $B$ | examples in a batch | integer |
| $N$ | number of parameters | integer |

Indices in the math start at 1; in the code, at 0.

**The SFT loss.** Pretraining (F2.2) averages $\ell_t$ over every position. SFT averages only over response positions:

$$\mathcal{L}_{\text{SFT}} = \frac{\sum_{i=1}^{B}\sum_{t=2}^{T_i} m_{i,t}\,\ell_{i,t}}{\sum_{i=1}^{B}\sum_{t=2}^{T_i} m_{i,t}},\qquad
m_{i,t} = \begin{cases}1 & t > P_i \text{ (a response token)}\\ 0 & \text{otherwise.}\end{cases}$$

The sum starts at $t = 2$ because the first token has nothing before it to be predicted from. The denominator counts
response tokens across the whole batch, so a long response weighs more than a short one. (Averaging per example
first, then over examples, is a different, also used, choice. The two disagree when response lengths differ; libraries
document which one they use.)

**In code the mask is the label `-100`.** Build `labels` as a copy of the input ids, set the first $P$ positions and the
padding to `-100`, and pass `ignore_index=-100`. A Hugging Face model shifts the labels itself: position $t$'s logits
are scored against `labels[t + 1]`. In our own GPT, `x = ids[:-1]` and `y = ids[1:]`, so the response starts at index
$P - 1$ of `y`. This off-by-one is the most common SFT bug, and the lab's worked example prints the arrays to check it.

**Padding.** Examples have different lengths, so a batch is right-padded with a pad token. Padding positions get label
`-100` and attention mask 0. With causal attention, real tokens never attend to padding to their right, so right
padding does not change their outputs. (For *generation*, F3.4 used left padding instead, so that every prompt ends
at the last position.)

**Memory of full fine-tuning.** In fp32 with AdamW (C3.1), each parameter needs its weight (4 bytes), its gradient
(4), and Adam's two moment estimates $m$ and $v$ (4 + 4): 16 bytes per parameter, before activations. Mixed precision
(C4.2) keeps an fp32 master copy as well, so it is not much lower. This is why fine-tuning a 7B model in full needs
about 112 GB, and why J1.3 trains only small low-rank adapters (LoRA) instead.

## Worked example by hand

**One tiny chat example** in the lab's format, as 12 tokens (each special token is one token, each character one
token):

`<|user|>` `u` `p` `:` ` ` `a` `b` `<|end|>` `<|assistant|>` `A` `B` `<|end|>`

The prompt is the first $P = 9$ tokens, up to and including `<|assistant|>`. The response is `A`, `B`, `<|end|>`.

1. **Shift by one.** Inputs are tokens 0–10, targets are tokens 1–11 (code indices). Position $j$ of the input
   predicts target $j$, which is token $j + 1$.
2. **Mask.** The first response token `A` is token 9, so it is target index $8 = P - 1$. Targets 0–7 get label `-100`;
   targets 8, 9, 10 keep `A`, `B`, `<|end|>`.
3. **Loss.** Say the model gives the correct response tokens probabilities 0.5, 0.8 and 0.9. The losses are
   $-\ln 0.5 = 0.6931$, $-\ln 0.8 = 0.2231$, $-\ln 0.9 = 0.1054$, and the masked loss is their mean, $0.3406$.
4. **Without the mask**, the 8 prompt targets also count. With made-up probabilities for them (0.05 for guessing `u`
   after `<|user|>`, 0.02 for guessing the word, and so on), the mean over all 11 targets is $1.2931$. Eight of the
   eleven terms train the model to predict what the *user* types, which is not the job.

**Memory of full fine-tuning** of SmolLM2-135M: $134{,}515{,}008 \times 16$ bytes $= 2.15$ GB, before activations. A
7B model: $7 \times 10^9 \times 16 = 112$ GB.

```text
== worked example by hand ==
position:              0             1             2             3             4             5             6             7             8             9            10
input:        '<|user|>'           'u'           'p'           ':'           ' '           'a'           'b'     '<|end|>' '<|assistant|>'           'A'           'B'
target:              'u'           'p'           ':'           ' '           'a'           'b'     '<|end|>' '<|assistant|>'           'A'           'B'     '<|end|>'
label:              -100          -100          -100          -100          -100          -100          -100          -100           'A'           'B'     '<|end|>'
response tokens: -ln [0.5, 0.8, 0.9] = [0.6931, 0.2231, 0.1054]; masked loss = mean = 0.3406
unmasked loss over all 11 targets = 1.2931: 8 of 11 terms are about predicting the user
full fine-tuning memory, fp32 + AdamW: weights 4 + gradients 4 + Adam m 4 + Adam v 4 = 16 bytes/param -> 135M: 2.15 GB, 7B: 112 GB (before activations)
```

## Key plot

![Left: held-out response loss of the tiny GPT during SFT, both runs starting at 8.2; the masked run falls to 0.29 by step 500, the unmasked run to 0.78. Right: training loss of SmolLM2-135M on 200 dolly examples over 25 steps of 8, noisy, falling from about 3.2 to between 1.6 and 2.8](img/f3_1_sft.png)

Left: the same data and the same steps, but the masked run spends all its gradient on the answers and reaches a much
lower loss on them. Right: 25 steps is far too few to converge; the curve is noisy because each batch of 8 has very
different questions. It was still enough to teach the model the format and when to stop.

## From scratch in PyTorch

The lab has two parts. **Part A** builds every piece on a model small enough to train on the laptop from nothing:
F1.4's character-level GPT (811,520 parameters), pretrained for 400 steps on tiny Shakespeare. That is our **base
model**: it writes Shakespeare-like text and has never seen a conversation. **Part B** fine-tunes a real base model,
SmolLM2-135M, in the next section.

**The instruction data** is synthetic, so we can grade answers exactly: four tasks on Shakespeare's words, with 1,204
words held out from training to test generalization.

```text
== part A: a char-level GPT, a chat format, and a synthetic instruction set ==
vocabulary: 74 characters + 4 specials = 78
6,023 distinct words of 3-7 letters: 4,819 for training, 1,204 held out
example: '<|user|>reverse: stone<|end|><|assistant|>enots<|end|>' -> 23 tokens, response starts at index 17
  reverse: '<|user|>reverse: honest<|end|><|assistant|>tsenoh<|end|>'
  upper: '<|user|>upper: honest<|end|><|assistant|>HONEST<|end|>'
  vowels: '<|user|>vowels: honest<|end|><|assistant|>2<|end|>'
  length: '<|user|>length: honest<|end|><|assistant|>6<|end|>'

== part A: pretrain the base model (400 steps on tiny Shakespeare) ==
811,520 parameters; held-out Shakespeare loss 2.0923 nats/char
```

The four special tokens are new rows in the vocabulary. Their embeddings start random and are learned during SFT,
which is one reason SFT data must use them consistently.

**Collate: padding and the mask.** A batch of examples becomes inputs `x` and labels `y`, both right-padded:

```python
def collate(examples, mask_prompt):
    T = max(len(ids) for ids, _ in examples) - 1
    x = torch.full((len(examples), T), PAD, dtype=torch.long)
    y = torch.full((len(examples), T), -100, dtype=torch.long)   # padding: no loss
    for i, (ids, start) in enumerate(examples):
        x[i, : len(ids) - 1] = torch.tensor(ids[:-1])
        y[i, : len(ids) - 1] = torch.tensor(ids[1:])               # shift by one
        if mask_prompt:
            y[i, : start - 1] = -100   # target j predicts ids[j + 1]; the response starts at ids[start]
    return x, y
```

`start` is $P$, the number of prompt tokens. The mask covers targets $0 \ldots P - 2$, so target $P - 1$, which
predicts the first response token, keeps its label: exactly the worked example. The lab prints it for `upper: ab`:

```text
collate check on 'upper: ab': labels ['-100', '-100', '-100', '-100', '-100', '-100', '-100', '-100', '-100', '-100', '-100', 'A', 'B', '<|end|>']
```

**The training step** is F1.4's, with `ignore_index=-100`:

```python
loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1), ignore_index=-100)
```

We run SFT twice from the same base weights, on the same batches (500 steps of 32 examples, AdamW, learning rate
$5 \times 10^{-4}$): once with the mask, once with the loss on every token. Then we evaluate on the held-out words:
the loss on the response tokens, whether greedy decoding stops at `<|end|>`, and exact-match accuracy per task.

```text
== part A: SFT on the chat format (500 steps), with and without the loss mask ==
base (no SFT)  held-out response loss 8.1944  stops at <|end|> 0.00  exact match: reverse 0.00, upper 0.00, vowels 0.00, length 0.00
SFT, masked    held-out response loss 0.2937  stops at <|end|> 1.00  exact match: reverse 0.54, upper 0.62, vowels 0.94, length 1.00
SFT, no mask   held-out response loss 0.7770  stops at <|end|> 1.00  exact match: reverse 0.06, upper 0.52, vowels 0.82, length 1.00
  'reverse: castle'    base 'en there the'   SFT 'eltsac'
  'upper: river'       base 'en t there t'   SFT 'RIVER'
  'vowels: banana'     base 'en thout the'   SFT '3'
  'length: kingdom'    base 'en there the'   SFT '7'
```

How to read it:

- **The base model continues text.** Given a chat prompt it writes Shakespeare-like letters and never stops. SFT
  taught it the format and to stop: 100% of answers end with `<|end|>`.
- **The tasks were learned to very different degrees.** Length (count the letters) is easy; reversing a word it has
  never seen, letter by letter, is hard for an 800k-parameter character model after 500 steps.
- **The mask matters.** Same data, same steps: reverse 0.54 against 0.06. Without the mask, most of each example's
  loss is about predicting the user's text (the task names and words), and that gradient competes with the answer.

**What did SFT teach: the instruction, or the template?** We ask the SFT model in phrasings it never saw, and we
start each model with only `<|user|>` and let it write:

```text
instructions in a phrasing never seen in training (SFT, masked):
  'reverse this word: castle'    -> 'diwset'
  'make it uppercase: river'     -> '3'
  'how many vowels in banana'    -> '3'
given only '<|user|>', what does each model write next?
  masked:  '<|user|>2<|end|><|end|>2<|end|><|end|>2<|end|><|end|>2<|end|>2<|end|><|end|><|end|><|end|>2<|end|>2<|end|>2<|end|>2<|end|>'
  no mask: '<|user|>vowels: shiel<|end|><|assistant|>2<|end|><|assistant|>2<|end|><|end|><|end|>ll'
```

- A new phrasing breaks it: "make it uppercase" gets a vowel count. This tiny model learned four exact prompt
  patterns, not the idea of following instructions. Large models generalize to new phrasings because pretraining gave
  them a rich model of language to start from; SFT on varied instructions builds on that. With 50,000 times fewer
  parameters and 4 templates, ours cannot.
- The masked model never learned what a user writes, so given `<|user|>` it produces answer-like junk. The unmasked
  model writes a plausible *user* turn (`vowels: shiel`), then plays the assistant too. That is the "model imitates
  the user" bug in miniature: a chatbot trained without the mask sometimes keeps going and writes the user's next
  message.

**What changed in the weights.**

```text
== part A: what SFT changed in the weights ==
relative change ||W_sft - W_base|| / ||W_base||: median 0.389, max 0.806 (blocks.3.attn.proj.weight)
held-out Shakespeare loss: base 2.0923 -> SFT 4.2876 nats/char
saved data/f3_1/tiny_sft.pt for F3.2
```

The relative change $\lVert W_{\text{SFT}} - W_{\text{base}} \rVert / \lVert W_{\text{base}} \rVert$ (the Frobenius
norm, A3.2) is large here, a median of 39%. This is an artefact of our setup, not typical: our base model trained for
only 400 steps, and SFT ran 500 steps at a high learning rate. The result is **catastrophic forgetting** (D2.1): the
loss on Shakespeare doubled, from 2.09 to 4.29 nats per character. The model now answers four tasks and has forgotten
much of its "pretraining". Real SFT uses learning rates around $10^{-5}$ on a model pretrained on trillions of tokens,
changes the weights by a small fraction, and loses much less. The remedies, if you see it: a lower learning rate,
fewer steps, mixing some pretraining-style text into the SFT data, or LoRA (J1.3), which leaves the original weights
untouched.

## With Hugging Face and trl

**Part B** does real SFT: SmolLM2-135M (the *base* model from F3.4) on 200 examples from **databricks-dolly-15k**,
15,011 human-written instruction–response pairs released under CC BY-SA 3.0 (VERIFY the licence before commercial
use). We keep closed-book rows (no context passage) of at most 80 tokens, so an epoch runs on the CPU.

**Format with the chat template.** The base model has no template, so we borrow the instruct model's ChatML template
from its tokenizer. We split each example into a *prompt* string (system and user turns, ending with the assistant
header) and a *completion* string (the response plus `<|im_end|>`):

```python
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
completion = response + tok.eos_token          # "<|im_end|>": the model must learn to emit it
```

```text
== part B: dolly-15k in the ChatML template ==
15,011 rows from data/dolly/databricks-dolly-15k.jsonl (licence CC BY-SA 3.0; VERIFY)
200 training examples of at most 80 tokens (no context passage)
first example, exactly as the model sees it:
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Identify which car manufacturer is French or American: Aixam, Buick<|im_end|>
<|im_start|>assistant
Aixam is French, Buick is American<|im_end|>
10,784 tokens in total, 4,269 of them response tokens (40%): only those get a loss
```

We pass a system prompt ourselves. Without one, SmolLM2's template inserts its own default system message, and
whatever the template inserts at training time must also be there at inference time.

**Our loss, Hugging Face style.** A Hugging Face model's labels are aligned with its inputs (not shifted), so the
loss shifts them: logits at position $t$ against `labels[t + 1]`.

```python
def sft_loss(model, batch):
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits  # (B, T, V)
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                           batch["labels"][:, 1:].reshape(-1), ignore_index=-100)
```

`collate_hf` sets `labels` to the input ids with `-100` on the $P$ prompt tokens and on padding.

**The check against trl.** `trl`'s `SFTTrainer` is the standard library for SFT (VERIFY (as of 2026-12) the API).
Given a dataset with `prompt` and `completion` columns, it applies the same masking. We hand it the same 200 examples
and compare token ids, labels and the loss on the first batch:

```text
== part B: our SFT loss against trl's SFTTrainer on the same batch ==
trl defaults (VERIFY (as of 2026-12)): completion_only_loss=None (None = on for prompt/completion data), packing=False, lr=2e-05, epochs=3.0
token ids identical to ours: 200/200 examples
labels identical (prompt masked to -100): True
first batch of 8: our loss 3.02397, trl 3.02398
matches trl SFTTrainer: OK
```

The two losses differ in the fifth decimal because float32 sums in a different order. With trl, the whole of part B
is about five lines: `SFTConfig(...)`, `SFTTrainer(model, args, train_dataset, processing_class=tok)`,
`trainer.train()`. We train with our own loop instead, so every step is visible: AdamW, a learning rate decaying
linearly to 0, gradient clipping at 1.0, one epoch of 25 batches of 8.

```text
== part B: SFT of SmolLM2-135M, 200 examples, batch 8, 1 epoch ==
step   5/25  loss 2.9714 (mean of the last 5 batches)
step  10/25  loss 2.2260 (mean of the last 5 batches)
step  15/25  loss 2.4623 (mean of the last 5 batches)
step  20/25  loss 2.1872 (mean of the last 5 batches)
step  25/25  loss 2.2522 (mean of the last 5 batches)
PROMPT Give three tips for staying focused while studying.
  base [----] 'Give three tips for staying focused while studying.,,,,,,,,,,,,,,,,alselect | ,,,,,,,,,,,,,,,,als...'
  SFT  [----] '1. Keep your eyes open. | 2. Keep your mind on the task. | 3. Keep your mind on the subject. | 4....'
PROMPT What is the capital of Australia?
  base [----] 'What is the capital of Australia?ostering | osteringuser | What is the capital of Australia?oster...'
  SFT  [stop] 'The capital of Australia is Canberra.'
PROMPT Write a haiku about autumn.
  base [----] 'Write a haiku about autumn.ostering | osteringuser | Write a haiku about autumn.ostering | osteri...'
  SFT  [stop] 'The autumn leaves are beautiful.'
PROMPT Explain what a hash table is in one sentence.
  base [----] 'Explain what a hash table is in one sentence.,,,,,,,,,,,,,,,,ashtable | ,,,,,,,,,,,,,,,,ashtable ...'
  SFT  [stop] 'A hash table is a data structure that stores a hash code for each key.'
PROMPT Translate 'good morning' into French.
  base [----] "Translate 'good morning' into Spanish.ostering | osteringassistant | Translate 'good morning' int..."
  SFT  [stop] 'Good morning is a French word.'
stopped at <|im_end|> within 40 tokens: base 0/5, SFT 4/5
saved data/f3_1/smollm2_135m_sft/ for F3.3
```

`[stop]` means the answer ended with `<|im_end|>`; `[----]` means it ran to the 40-token limit.

- **The base model does not know the template.** Its own end-of-text token is `<|endoftext|>`; the ChatML tokens
  are in its vocabulary but it was almost certainly not trained on conversations that use them (VERIFY in the model
  card), so the prompt confuses it into repeating fragments. It never stops.
- **After 200 examples and 25 steps, the model answers and stops** in 4 of 5 cases. That is the main thing SFT
  teaches: the format and the end-of-turn token.
- **It did not get smarter.** The haiku is not a haiku, "Good morning is a French word" fails the task, and the hash
  table answer is half right. SFT shaped the behaviour; the knowledge and skill are those of a 135M base model.
- **The learning rate.** At a learning rate near trl's default of $2 \times 10^{-5}$ (we tried $5 \times 10^{-5}$),
  25 steps never taught the model to emit `<|im_end|>`: it answered and kept going, 0 of 5 stops. The end token
  appears once per example, so it gets few gradient updates, and its embedding starts from a model that never used
  it. $2 \times 10^{-4}$ worked. With a real dataset of thousands of
  examples and several epochs, the low rates work and forget less; with a tiny run, check the stop rate, not just
  the loss.

## In practice

- **When to use it:**
  - **SFT** when you need a consistent output format, tone or task behaviour that prompting alone does not give
    reliably, and you have (or can write) a few hundred to a few thousand good examples. Try prompting and few-shot
    examples (I1.2) first: they are cheaper and need no training.
  - **Not to add knowledge.** For facts the model must use, retrieve them at question time (RAG, Part I).
  - **LoRA (J1.3)** instead of full fine-tuning for anything beyond about 1B parameters, or when you need several
    adapted versions of one model.
- **Failure modes:**
  - *Template mismatch:* training with one template and serving with another (or with none). You notice odd outputs
    and never-ending answers; print the exact string at both ends.
  - *No end-of-turn token in the labels:* the model answers and keeps going (or writes the next user turn). You notice
    a stop rate below 100% on held-out prompts.
  - *Loss on the prompt:* the model imitates users, and the answer quality drops (part A: reverse 0.54 → 0.06).
  - *Off-by-one in the mask:* the first response token or the end token gets no loss, or the last prompt token gets
    one. You notice it only by printing labels next to tokens, as the lab does.
  - *Catastrophic forgetting:* too high a learning rate or too many epochs. You notice it on a general benchmark or
    held-out general text, not on your task's metric.
  - *Low-quality or duplicated data:* the model learns the errors and the style of the worst examples. Read a sample
    of your data before training.
- **Defaults that work:**
  - Prompt/completion data, `completion_only_loss` on (trl's default for that format), the target model's own chat
    template, an explicit system prompt.
  - Learning rate around $10^{-5}$ to $2 \times 10^{-5}$ for full fine-tuning, about $10^{-4}$ to $2 \times 10^{-4}$
    for LoRA, 1–3 epochs, linear or cosine decay, gradient clipping 1.0 (VERIFY (as of 2026-12) against the trl
    documentation).
  - Evaluate on held-out prompts: stop rate, task metric, and a general-skill check for forgetting.

## Exercises

Save your work to `my-work/F/f3_1_instruction_tuning.md` (and `.py`) and ask for a review.

1. **By hand:** A training example in the lab's tiny format is
   `<|user|>` `l` `e` `n` `:` ` ` `o` `x` `<|end|>` `<|assistant|>` `2` `<|end|>`. (a) Write the input, target and
   label arrays as in the worked example, and give $P$ and the index of the first non-masked label. (b) The model
   gives the correct response tokens probabilities 0.6 and 0.95. Compute the masked loss. (c) A batch holds this
   example and one whose 6 response tokens each have probability 0.9. Compute the batch loss averaged over all
   response tokens, and averaged per example first; explain which one gives the short example more weight.
   (d) How much memory does full fine-tuning of a 1.7B model in fp32 with AdamW need, before activations? How much
   would the weights alone need in bf16?
2. **Code:** (a) Write `assistant_labels(ids, tok)` for multi-turn ChatML conversations: given the token ids of a
   conversation with several user and assistant turns, return labels that keep every assistant turn's content and its
   `<|im_end|>`, and mask everything else (system, user turns, the `<|im_start|>assistant\n` headers). Test it on a
   three-turn conversation with SmolLM2's tokenizer by printing each token next to its label. (b) Reduce part A's
   forgetting: during SFT, replace a fraction $f$ of each batch with windows of Shakespeare text (loss on every
   token). Try $f = 0$, 0.25 and 0.5, and report the held-out Shakespeare loss and the exact-match accuracy for each.
   Is there a setting that keeps most of both?
3. **Think:** Your company wants a model that turns support emails into a JSON ticket (`category`, `priority`,
   `summary`). A colleague proposes fine-tuning an open 1B model on 20,000 historical tickets. Before any training,
   what would you check in the data? How would you decide whether prompting a hosted model is enough? If you do
   fine-tune, what would you measure on held-out emails to accept the model, and how would you notice that it has
   lost general abilities you still need?

## Takeaways

1. SFT is next-token training on conversations: same model, same loss, different data. It changes behaviour (format,
   stopping, tone, following instructions) much more than knowledge.
2. A chat template turns roles into special tokens. Train and serve with exactly the same template, and print the
   string the model receives.
3. Mask the loss to the response with `-100`, including the end-of-turn token, and check the off-by-one by printing
   labels. On the same data, masking took reverse accuracy from 0.06 to 0.54.
4. The model must learn to stop: our SmolLM2 run went from 0/5 to 4/5 answers ending with `<|im_end|>`, but only at a
   learning rate high enough to train the new token in 25 steps.
5. Full fine-tuning needs about 16 bytes per parameter and can forget what pretraining taught (our Shakespeare loss
   doubled); evaluate general ability as well as the task.

**What builds on this:** [F3.2](f3_2_preference_tuning_dpo.md) (preference tuning starts from the SFT model saved
here); [F3.3](f3_3_safety_alignment.md) (red-teaming the SFT model against the official instruct model);
[J1.3](../J/j1_3_lora_qlora.md) (the same SFT with LoRA adapters); [I1.2](../I/i1_2_prompting.md) (prompting,
the alternative to fine-tuning).

**References:** L. Ouyang et al., "Training language models to follow instructions with human feedback", NeurIPS 2022,
arXiv:2203.02155 (InstructGPT; the reading guide is [papers/2022_instructgpt.md](../../papers/2022_instructgpt.md)).
C. Zhou et al., "LIMA: Less Is More for Alignment", NeurIPS 2023, arXiv:2305.11206 (VERIFY link). M. Conover et al.,
"Free Dolly: Introducing the World's First Truly Open Instruction-Tuned LLM", Databricks blog, 2023 (the dolly-15k
dataset; VERIFY). The trl documentation for `SFTTrainer` (VERIFY (as of 2026-12) for the current API).
