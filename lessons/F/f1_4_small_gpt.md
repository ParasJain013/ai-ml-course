# F1.4 Training a small GPT: tiny on CPU, scaled up on a free GPU

**Core** · Part F, week F1 (course week 21) · ~3 h · Lab:
[`labs/F/f1_4_small_gpt.py`](../../labs/F/f1_4_small_gpt.py)

## Why it matters

This is where the week's parts become a language model: your BPE tokens (F1.3) go into embeddings, through stacked
pre-LN blocks with causal attention (F1.1, F1.2), and out as a probability for every next token. The architecture is
small; what makes or breaks a run is the training discipline around it: overfitting one batch before anything else,
the right optimizer settings, warmup and decay, clipping, and an evaluation in a unit that can be compared with a
baseline. Fine-tuning (F3.1), preference tuning (F3.2) and everything in Part I assume you know what this loop does,
because it is the same loop at every scale. P6 milestone M1 is this lab run on your own corpus.

## Prerequisite check

- Can you write causal multi-head attention and a pre-LN block, and count a block's parameters? If not, revisit
  [F1.1](f1_1_self_attention.md) and [F1.2](f1_2_transformer_block.md).
- Can you encode text with your BPE and say what tokens per character is? If not, revisit
  [F1.3](f1_3_bpe_tokenization.md).
- Can you set up AdamW with weight decay on some parameters and not others? If not, revisit
  [C3.1](../C/c3_1_optimizers.md) and [C3.5](../C/c3_5_regularization.md).
- Can you write linear warmup followed by cosine decay? If not, revisit [C3.2](../C/c3_2_lr_schedules.md).
- Do you know why you overfit one batch before training, and what gradient clipping protects against? If not, revisit
  [C4.3](../C/c4_3_debugging_training.md) and [E2.1](../E/e2_1_rnn_bptt.md).

## Intuition

**The whole model on one line.** Token ids `(B, T)` → token embedding + position embedding `(B, T, d)` → $L$ pre-LN
blocks `(B, T, d)` → final LayerNorm → a linear **language-model head** `(B, T, V)`: at every position, a score for
every token in the vocabulary. Softmax gives the probability of each possible next token. That is a decoder-only
transformer, a GPT.

**Weight tying.** The token embedding is a `(V, d)` matrix: row $i$ is the vector for token $i$. The head is a linear
map from $d$ to $V$, whose weight is also `(V, d)` in PyTorch's layout: row $i$ scores how much the final vector looks
like token $i$. GPT-2 uses **the same matrix for both**. It saves $Vd$ parameters (24% of this lab's model) and works
well: a token that is read as a certain vector should be predicted when the model produces a vector like it.

**The data loader is trivial, on purpose.** Tokenize the training text once into one long array of ids. A batch is $B$
random starting positions; from each, take $T + 1$ consecutive tokens; inputs are the first $T$, targets the last
$T$ (the same window shifted by one). With the causal mask, each window trains $T$ predictions at once (F1.1).

**The recipe** (each part is from Part C, now used together):

1. **Check the initial loss.** With small random weights the model's prediction is close to uniform, so the loss
   should be close to $\ln V$ (7.60 for $V = 2000$). Much higher means something is broken (often the initialization).
2. **Overfit one batch** (C4.3). Train on a single fixed batch: the loss must go towards 0. If it cannot memorize 2,048
   tokens, it will not learn a million; the bug is in the model or the loop, not in the hyperparameters.
3. **AdamW** (C3.1) with $\beta_2 = 0.95$ (a common choice for transformers: the second-moment estimate adapts faster
   to the loss's sudden changes) and weight decay 0.1 on the weight *matrices* only. Biases, LayerNorm
   $\boldsymbol{\gamma}$/$\boldsymbol{\beta}$ and anything one-dimensional are not decayed: shrinking a LayerNorm gain
   towards 0 is not regularization, it is damage. (The tied embedding is a matrix, so it is decayed.)
4. **Linear warmup, then cosine decay** (C3.2) to 10% of the peak learning rate.
5. **Clip the gradient norm to 1** (E2.1). Transformers occasionally produce one huge gradient (a rare batch, an
   attention row that suddenly sharpens); clipping caps the step size without changing its direction.
6. **Evaluate on a fixed validation set, in nats per character**, against a baseline.

> **Bridge:** overfitting one batch is a smoke test before a load test: deploy to one instance with one request
> before you scale to a thousand. If the single request fails, no amount of autoscaling (more data, more steps) will
> fix it. **Where it breaks:** a passing smoke test says the plumbing works; it says nothing about whether the model
> will *generalize*, which is what the validation curve is for.

**Why nats per character.** The GPT's loss is per BPE token; the E2 bigram's is per character. A token here holds 2.55
characters on average, so the per-token loss is naturally larger. To compare, divide total nats by total characters
(F1.3). Even an untrained model shows why this matters: a uniform guess over 2,000 tokens costs $\ln 2000 = 7.60$ nats
per token but only $7.60 \times 0.392 = 2.98$ nats per character, better than a uniform guess over 65 characters
($\ln 65 = 4.17$). Tokenization alone moves the number; only nats per character keeps the comparison honest.

**CPU now, GPU later.** The laptop trains a 1.07M-parameter model for 800 steps in about 3 minutes; it clearly beats
the bigram and produces text with real words and play-script structure, but little sense. The `GPU_SCALE` settings
(6 layers, $d = 384$, block 256, 11.5M parameters, 5,000 steps of 64) are for a free Colab or Kaggle T4, where they use
**mixed precision**: fp16 autocast with a gradient scaler (C4.2), because a T4 has no bf16 support (VERIFY the GPU you
are given).

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $x_1, \dots, x_{T+1}$ | one window of token ids from the training array | integers in $[0, V)$ |
| $\mathbf{E}$ | token embedding, tied to the head | `(V, d)` |
| $\mathbf{P}$ | learned position embedding | `(T_max, d)` |
| $\mathbf{h}_t$ | final hidden vector at position $t$ (after the final LayerNorm) | `(d,)`; all `(B, T, d)` |
| $\mathbf{z}_t$ | logits at position $t$, $\mathbf{z}_t = \mathbf{E}\mathbf{h}_t$ | `(V,)`; all `(B, T, V)` |
| $\eta_s$ | learning rate at step $s$ | scalar |
| $\eta_{\max}$, $S$, $S_w$ | peak learning rate, total steps, warmup steps | scalars |
| $\tau$ | sampling temperature | scalar $> 0$ |

**Forward.** The input to the first block at position $t$ is $\mathbf{E}_{x_t} + \mathbf{P}_t$ (row $x_t$ of the embedding
plus row $t$ of the position table). After the blocks and the final LayerNorm, the logits are $\mathbf{z}_t =
\mathbf{E}\mathbf{h}_t$: one dot product of $\mathbf{h}_t$ with every token's embedding.

**Loss** over a batch of $B$ windows:

$$\mathcal{L} = -\frac{1}{BT}\sum_{b=1}^{B}\sum_{t=1}^{T}\log\operatorname{softmax}(\mathbf{z}_{b,t})_{x_{b,t+1}},$$

the mean cross-entropy of predicting each next token. This is `F.cross_entropy(logits.reshape(-1, V),
targets.reshape(-1))`: flatten `(B, T, V)` to `(BT, V)` and `(B, T)` to `(BT,)`.

**Validation in nats per character.** Cut the validation tokens into non-overlapping windows, sum the cross-entropy
(`reduction="sum"`) over every predicted token, and divide by the number of characters those predicted tokens decode to:

$$\text{nats/char} = \frac{\sum \text{nats}}{N_{\text{char}}}, \qquad \text{nats/token} = \frac{\sum \text{nats}}{N_{\text{tok}}}, \qquad
\text{perplexity per token} = e^{\text{nats/token}}.$$

Bits per character is nats per character divided by $\ln 2$ (F2.2 covers perplexity and bits per byte properly).

**Schedule.** For step $s = 0, 1, \dots, S - 1$:

$$\eta_s = \begin{cases}\eta_{\max}\,\dfrac{s + 1}{S_w} & s < S_w \\[2ex]
\eta_{\max}\left(0.1 + 0.9\cdot\tfrac{1}{2}\big(1 + \cos(\pi p)\big)\right),\quad p = \dfrac{s - S_w}{S - S_w} & s \ge S_w\end{cases}$$

During warmup the rate climbs in a straight line to $\eta_{\max}$. Then $p$ goes from 0 to 1, $\cos(\pi p)$ from 1 to $-1$,
so $\frac{1}{2}(1 + \cos\pi p)$ goes from 1 to 0, and the rate from $\eta_{\max}$ down to $0.1\,\eta_{\max}$, slowly at
first, fastest in the middle, slowly at the end.

**Initialization** (GPT-2's): every weight $\sim\mathcal{N}(0, 0.02^2)$, biases 0, and the two matrices that *write into*
the residual stream (attention's $\mathbf{W}_o$ and the MLP's second layer) at standard deviation $0.02/\sqrt{2L}$. The
stream is a sum of $2L$ such writes; scaling each by $1/\sqrt{2L}$ keeps the variance of the sum independent of depth
(variances of independent terms add, A5.1).

**Sampling.** Generation feeds the model its own output: take the last (up to $T$) tokens, run the model, keep only the
last position's logits $\mathbf{z}$, sample the next token from $\operatorname{softmax}(\mathbf{z}/\tau)$, append, repeat.
$\tau < 1$ sharpens the distribution (safer, more repetitive), $\tau > 1$ flattens it (more varied, more nonsense);
F2.4 covers top-k, top-p and beam search.

## Worked example by hand

**Inputs and targets.** "ROMEO: But soft" encodes to 5 tokens. A window of 4 gives inputs and targets shifted by one,
so one window yields 4 training predictions: "ROMEO" → ":", ":" → " But", " But" → " so", " so" → "ft".

**Initial loss.** $\ln 2000 = 7.6009$ nats per token for a uniform prediction.

**Unit conversion.** Suppose validation loss is 3.90 nats per token and the tokenizer gives 0.392 tokens per
character: $3.90 \times 0.392 = 1.53$ nats per character, against the bigram's 2.48.

**Schedule** with $\eta_{\max} = 2\times10^{-3}$, $S_w = 80$, $S = 800$: step 0: $2\times10^{-3}\cdot 1/80 = 2.5\times10^{-5}$;
step 39: $2\times10^{-3}\cdot 40/80 = 10^{-3}$; step 79: $2\times10^{-3}$ (the peak). Step 440: $p = 360/720 = 0.5$,
$\cos(\pi/2) = 0$, so $\eta = 2\times10^{-3}(0.1 + 0.45) = 1.1\times10^{-3}$. Step 799: $p = 719/720$, $\cos \approx -1$,
$\eta \approx 2\times10^{-4}$.

**Parameters** (F1.2's formula): $4(12\cdot128^2 + 13\cdot128) + 2000\cdot128 + 128\cdot128 + 256 = 1{,}065{,}728$.

```text
== worked example by hand ==
tokens [813, 58, 1542, 365, 1064] = ['ROMEO', ':', ' But', ' so', 'ft']
block of 4: inputs x = [813, 58, 1542, 365], targets y = [58, 1542, 365, 1064] (y[t] = x[t + 1]: 4 predictions from one window)
initial loss for a uniform guess over V = 2000: ln 2000 = 7.6009 nats/token
example conversion: 3.90 nats/token x 0.392 tokens/char = 1.5299 nats/char (vs bigram 2.4819)
learning rate at step 0: 2.50e-05, 39: 1.00e-03, 79: 2.00e-03, 440: 1.10e-03, 799: 2.00e-04
```

## Key plot

![Top: cross-entropy in nats per character against training step. Validation starts at 2.97 at step 1, crosses the character bigram line at 2.48 before step 100, reaches 2.05 at step 100, then falls slowly to 1.66 at step 800; the train curve tracks it closely, slightly below from step 400. Bottom: the learning rate rises linearly to 0.002 over 80 steps, then follows a cosine down to 0.0002](img/f1_4_gpt_loss.png)

The model passes the bigram before step 100 and is still improving at step 800: the CPU run is stopped by the time
budget, not by convergence. Train and validation are close, so there is no overfitting yet (and dropout is off).

## From scratch in PyTorch

The data, the bigram baseline and the tokenizer come first. The lab copies `train_bpe` and the encoder from F1.3
(labs never import from each other) and trains it on the training split only:

```text
== data and the bigram baseline ==
train 1,003,854 characters, validation 111,540
character bigram (add-one), validation: 2.4819 nats/char

== tokenizer: byte-level BPE from F1.3, train split only ==
vocabulary 2000; train 348,576 tokens, validation 43,756 tokens (0.392 tokens/char); round trip on validation: OK
```

The model is F1.1's attention inside F1.2's pre-LN block, stacked:

```python
class GPT(nn.Module):
    def __init__(self, vocab, d, n_layer, n_heads, block, dropout):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, n_heads, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight        # tied: one (V, d) Parameter used twice

    def forward(self, idx):                       # idx (B, T) -> logits (B, T, V)
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))
```

`self.head.weight = self.tok.weight` assigns the *same* `Parameter` object to both, so gradients from both uses
accumulate into one tensor and `model.parameters()` lists it once. The lab checks the count against F1.2's formula,
traces the shapes, checks the initial loss against $\ln V$, and runs F1.1's causality test on the whole model:

```text
== the model: shapes and parameter count ==
4 layers, d 128, 4 heads (d_k 32), block 128, V 2000
parameters 1,065,728 (formula agrees); token embedding = LM head 256,000, blocks 793,088
shape trace:
  idx (16, 128) -> token + position embeddings (16, 128, 128)
  after block 1 (16, 128, 128) (every block keeps the shape)
  final LayerNorm, LM head -> logits (16, 128, 2000)
initial loss 7.5819 (ln V = 7.6009)
causality: change token 128; max logit change at positions 1..127: 0.0e+00, at position 128: 1.0679
```

Then the smoke test: 200 steps on one fixed batch of $16 \times 128$ tokens.

```text
== overfit one batch: 200 steps on the same 16 x 128 tokens ==
step   1: loss 7.5819
step  50: loss 4.7308
step 100: loss 1.8360
step 200: loss 0.0231
```

0.023 nats per token: it has memorized the batch. The model, the loss and the optimizer are wired correctly.

## With PyTorch: training

The loop, with the parts the recipe names (the `scaler` and `autocast` do nothing on the CPU; they switch on under
`GPU_SCALE` on a CUDA device):

```python
decay = [p for p in model.parameters() if p.dim() >= 2]           # matrices
no_decay = [p for p in model.parameters() if p.dim() < 2]         # biases, LayerNorm
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / LR)
for step in range(1, STEPS + 1):
    xb, yb = get_batch(tr_ids, g)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
        loss = F.cross_entropy(model(xb).reshape(-1, V), yb.reshape(-1))
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)                                          # clip true gradients, not scaled ones
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    sched.step()
```

```text
== training: 800 steps of 16 x 128 tokens ==
step    1: lr 2.50e-05, train 7.5819 nats/token, val 7.5573 nats/token = 2.9650 nats/char
step  100: lr 2.00e-03, train 6.0681 nats/token, val 5.2357 nats/token = 2.0542 nats/char
step  200: lr 1.88e-03, train 4.9921 nats/token, val 4.8066 nats/token = 1.8858 nats/char
step  300: lr 1.62e-03, train 4.7085 nats/token, val 4.6491 nats/token = 1.8240 nats/char
step  400: lr 1.26e-03, train 4.5250 nats/token, val 4.4973 nats/token = 1.7645 nats/char
step  500: lr 8.71e-04, train 4.3652 nats/token, val 4.3962 nats/token = 1.7248 nats/char
step  600: lr 5.25e-04, train 4.2468 nats/token, val 4.3161 nats/token = 1.6934 nats/char
step  700: lr 2.86e-04, train 4.1722 nats/token, val 4.2586 nats/token = 1.6708 nats/char
step  800: lr 2.00e-04, train 4.1080 nats/token, val 4.2287 nats/token = 1.6591 nats/char
~ training: 172 s
gradient norm before clipping: median 0.762; clipped (> 1) on 7% of steps
validation nats per character: bigram 2.4819 | GPT 1.6591  (perplexity per token 68.6, bits per character 2.394)
```

How to read it:

- The "train" column is the mean over the last 100 steps, so at step 100 it still includes the warmup's high losses
  (6.07), which is why it sits above validation early on. Compare like with like: by step 800 train (4.11) is a
  little below validation (4.23), the normal small gap.
- **1.659 nats per character against the bigram's 2.482**: the model uses context. It is not converged (validation
  was still falling by 0.03 per 100 steps at the end), so this number says more about the 3-minute budget than about
  the architecture. P6 asks you to train longer and to put your E2.2 LSTM in the same table; expect a well-trained
  LSTM to be a strong competitor at this tiny size.
- Clipping fired on 7% of steps, mostly early: the median gradient norm (0.76) is below the threshold, so clipping
  only trims the spikes.

**Samples** at two temperatures, from the prompt "ROMEO:":

```text
== sampling with temperature ==
--- temperature 0.8:
ROMEO:
What, I should do you, you three danger
How is no more and hear.

DUKE VINCENTIO:
Fouble me your good friar
She is one first thy hand,
His name, unrepping.

ANGELO:
Carry be my lord.
--- temperature 1.0:
ROMEO:
What will go, so, or the three danger
How is noence and hear thyself with those tears
Or wis to win me your state.

First Citizen:
Prorors; me down is vicn thee;
This isquan berenge thou
```

The model has learned the format (speaker names in capitals followed by a colon, short verse lines, blank lines
between speeches), mostly real words, and some grammar within a few words. Meaning across a sentence is beyond a
1M-parameter model trained for 3 minutes. At $\tau = 1.0$ there are more invented words ("isquan", "berenge"), at 0.8
fewer: lower temperature trades variety for safety.

**On a free GPU.** Set `GPU_SCALE = True` in the lab and run it in Colab or Kaggle with a T4 (see "Running Part F on a
free GPU" in [`course/PART_F.md`](../../course/PART_F.md)): 6 layers, $d = 384$, 6 heads, block 256, batch 64, 5,000 steps,
dropout 0.1, fp16 autocast with a gradient scaler. Expect clearly better samples; the time depends on the GPU you get
(VERIFY on your session; budget 30 minutes, and save results, not checkpoints, to your drive). Bring back the loss
curve and samples for P6.

## In practice

- **When to use it:** this loop, with these defaults, is the starting point for any transformer you train; F2.2 scales
  the data side, F3.1 reuses it for fine-tuning a pretrained model with a lower learning rate.
- **Failure modes:**
  - *Initial loss far from $\ln V$* (say 20): weights initialized too large, so the logits are huge. Check before
    training; use the 0.02 standard deviation.
  - *Cannot overfit one batch:* a wiring bug (targets not shifted, a detached tensor, the optimizer given the wrong
    parameters, a learning rate of 0). Fix before running anything longer.
  - *Training loss near 0 on real data:* the causal mask is missing (F1.1), or targets equal inputs (no shift).
  - *Loss spikes, then `nan`:* learning rate too high for the warmup, or fp16 overflow without a gradient scaler.
    Look at the gradient-norm log; lower the peak rate or lengthen warmup.
  - *Weight decay on LayerNorm and biases:* trains, but worse; it is a common default-optimizer mistake.
  - *Validation computed on random windows each time:* noisy curves that move for no reason. Use a fixed set of
    windows (this lab uses all non-overlapping validation blocks).
  - *Comparing per-token losses across tokenizers:* use nats per character.
  - *Generation longer than the block size:* the position table has no row for position 129; crop the context to the
    last `BLOCK` tokens, as `generate` does.
- **Defaults that work** (small models): AdamW $\beta = (0.9, 0.95)$, weight decay 0.1 on matrices; peak learning rate
  $10^{-3}$–$3\times10^{-3}$ for $d \le 256$, lower for bigger models ($6\times10^{-4}$ for GPT-2 small, VERIFY (as of
  2026-12) in published configs); warmup 2–10% of steps; cosine to 10%; clip at 1.0; dropout 0 for short runs, 0.1 when
  the run is long enough to overfit; tied embeddings; batch × block of at least a few thousand tokens per step.

## Exercises

Save your work to `my-work/F/f1_4_small_gpt.md` (and `.py`) and ask for a review.

1. **By hand:** (a) Count the parameters of the `GPU_SCALE` model (6 layers, $d = 384$, $V = 2000$, block 256, tied),
   and of the same model with an untied head. (b) What is the expected initial loss for GPT-2's vocabulary ($V =
   50{,}257$)? (c) With $\eta_{\max} = 10^{-3}$, $S_w = 200$, $S = 5000$, compute the learning rate at steps 99, 199,
   2,600 and 4,999. (d) A model has validation loss 1.45 nats per character on ASCII text. What is that in bits per
   character, and what is the perplexity per token if the tokenizer gives 0.30 tokens per character?
2. **Code:** (a) Replace the learned position embedding with **RoPE** inside the attention (copy `rope` from F1.2 and
   rewrite it for tensors of shape `(B, h, T, d_k)`; apply it to `q` and `k` before `scaled_dot_product_attention`,
   and remove `self.pos`). Train with the lab's settings and compare validation nats per character and the parameter
   count with the learned-position model. (b) Measure how much **context** buys: evaluate the trained lab model on the
   validation text with windows of 8, 16, 32, 64 and 128 tokens (non-overlapping windows, nats per character), and plot
   the result. What does the curve tell you about what the model uses its context for?
3. **Think:** A colleague runs the `GPU_SCALE` configuration on Kaggle and reports: "validation loss 0.9 nats per
   character after 5,000 steps, much better than the CPU run". Before you believe it, list the four or five things you
   would check, in order, and what each would reveal (think about the split, the tokenizer, the unit, the mask, and the
   validation procedure). Then say what one more number you would ask for to judge whether the model is overfitting.

## Takeaways

1. A GPT is token + position embeddings → $L$ pre-LN blocks → final LayerNorm → a head tied to the embedding:
   `(B, T)` ids to `(B, T, V)` logits; 1,065,728 parameters at the CPU size, of which 256,000 are the shared embedding.
2. The recipe: initial loss ≈ $\ln V$ (7.58 vs 7.60), overfit one batch (0.023 after 200 steps), then AdamW (decay on
   matrices only, $\beta_2 = 0.95$), warmup + cosine, clipping at 1.0.
3. Report validation loss in nats per character (total nats ÷ characters). The CPU model reaches 1.659 against the
   bigram's 2.482 in 800 steps and is still improving.
4. The loader samples random contiguous windows; targets are inputs shifted by one; one window trains $T$ predictions.
5. Generate by feeding back the last `BLOCK` tokens and sampling from $\operatorname{softmax}(\mathbf{z}/\tau)$; the
   small model learns format and words long before meaning. Scale-up is a config change plus fp16 on a T4.

**What builds on this:** [F2.2](f2_2_pretraining.md) (pretraining data, perplexity, compute $6ND$);
[F2.4](f2_4_decoding.md) (decoding strategies and the KV cache, used in P6); [F3.1](f3_1_instruction_tuning.md) (the
same loop fine-tuning a pretrained model); P6 (this model on your corpus, milestone M1 this week).

**References:** A. Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2: pre-LN, the
$1/\sqrt{N}$ residual initialization, weight tying), OpenAI, 2019 (VERIFY). O. Press, L. Wolf, "Using the Output
Embedding to Improve Language Models", EACL 2017, arXiv:1608.05859 (weight tying; VERIFY link). I. Loshchilov,
F. Hutter, "Decoupled Weight Decay Regularization", ICLR 2019, arXiv:1711.05101 (VERIFY link). Andrej Karpathy,
nanoGPT (github.com/karpathy/nanoGPT) and "Let's build GPT" (VERIFY links), which follow the same design.
