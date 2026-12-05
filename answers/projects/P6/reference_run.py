# %% [markdown]
# # P6 reference run: baselines (M0), BPE tokenizer and a CPU-size GPT (M1 and the due milestone)
# Run: uv run python answers/projects/P6/reference_run.py   (CPU, ~14 min; needs data/tiny_shakespeare/input.txt,
#      which labs/E/e2_1_rnn_bptt.py downloads)
# Reviewer's reference, not the learner's solution: it fixes what the numbers should look like at CPU size.
# It uses the Hugging Face `tokenizers` BPE and torch's scaled_dot_product_attention for speed; the learner's
# project uses their own F1.3 tokenizer and F1.1-F1.4 model, which should land in the same range.

# %%
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch import nn

sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
torch.manual_seed(SEED)
torch.set_num_threads(4)
T0 = time.perf_counter()


def repo_root() -> Path:
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


ROOT = repo_root()
OUT = ROOT / "outputs" / "p6_reference"
OUT.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
section("M0: corpus and contiguous split")
text = (ROOT / "data" / "tiny_shakespeare" / "input.txt").read_text(encoding="utf-8")
n_split = int(0.9 * len(text))
train_text, val_text = text[:n_split], text[n_split:]
print(f"tiny Shakespeare: {len(text):,} characters, all ASCII: {text.isascii()}; "
      f"train {len(train_text):,}, validation {len(val_text):,} (last 10%, contiguous)")
chars = sorted(set(text))
V_CH = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
tr_ch = torch.tensor([stoi[c] for c in train_text])
va_ch = torch.tensor([stoi[c] for c in val_text])

# %%
section("M0: baselines in nats per character on validation")
uni = torch.bincount(tr_ch, minlength=V_CH).double() + 1
print(f"uniform over {V_CH} characters: {math.log(V_CH):.4f}")
print(f"unigram (add-one): {-(uni / uni.sum()).log()[va_ch].mean().item():.4f}")
big = torch.ones(V_CH, V_CH, dtype=torch.float64)
big.index_put_((tr_ch[:-1], tr_ch[1:]), torch.ones(len(tr_ch) - 1, dtype=torch.float64), accumulate=True)
bigram = -(big / big.sum(1, keepdim=True)).log()[va_ch[:-1], va_ch[1:]].mean().item()
print(f"bigram (add-one): {bigram:.4f}")


class CharLSTM(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.emb, self.rnn, self.head = nn.Embedding(V_CH, 64), nn.LSTM(64, hidden), nn.Linear(hidden, V_CH)

    def forward(self, idx, state=None):
        out, state = self.rnn(self.emb(idx), state)
        return self.head(out), state


@torch.no_grad()
def lstm_val(model, data, n_streams=16, chunk=256) -> float:
    model.eval()
    L = (len(data) - 1) // n_streams
    xs = torch.stack([data[i * L : (i + 1) * L] for i in range(n_streams)], 1)
    ys = torch.stack([data[i * L + 1 : (i + 1) * L + 1] for i in range(n_streams)], 1)
    state, tot = None, 0.0
    for s in range(0, L, chunk):
        lg, state = model(xs[s : s + chunk], state)
        tot += F.cross_entropy(lg.reshape(-1, V_CH), ys[s : s + chunk].reshape(-1), reduction="sum").item()
    model.train()
    return tot / (L * n_streams)


gen = torch.Generator().manual_seed(SEED)
lstm = CharLSTM(256)
opt = torch.optim.Adam(lstm.parameters(), lr=2e-3)
t_start = time.perf_counter()
for step in range(3000):
    s = torch.randint(0, len(tr_ch) - 65, (32,), generator=gen).tolist()
    x = torch.stack([tr_ch[i : i + 64] for i in s], 1)
    y = torch.stack([tr_ch[i + 1 : i + 65] for i in s], 1)
    loss = F.cross_entropy(lstm(x)[0].reshape(-1, V_CH), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(lstm.parameters(), 1.0)
    opt.step()
lstm_loss = lstm_val(lstm, va_ch)
print(f"LSTM (hidden 256, {sum(p.numel() for p in lstm.parameters()):,} parameters, 3,000 steps of 32 x 64): "
      f"{lstm_loss:.4f}")
print(f"~ LSTM: {time.perf_counter() - t_start:.0f} s")

# %%
section("M1: byte-level BPE trained on the training split only")
VOCAB = 2000
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator([train_text[i : i + 10_000] for i in range(0, len(train_text), 10_000)],
                        trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<|endoftext|>"], show_progress=False,
                                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(str(OUT / "bpe.json"))
tr_ids = torch.tensor(tok.encode(train_text).ids)
va_ids = torch.tensor(tok.encode(val_text).ids)
print(f"vocabulary {tok.get_vocab_size()}; train {len(tr_ids):,} tokens; validation {len(va_ids):,} tokens, "
      f"{len(va_ids) / len(val_text):.3f} tokens/char ({len(val_text) / len(va_ids):.2f} chars/token)")
print(f"round trip on validation text exact: {tok.decode(va_ids.tolist()) == val_text}")
print(f"'ROMEO: But soft' -> {tok.encode('ROMEO: But soft').tokens}")
tok_len = torch.tensor([len(tok.decode([i])) for i in range(tok.get_vocab_size())])  # chars per token (ASCII text)

# %%
section("GPT at CPU size: 4 layers, d 128, 4 heads, block 128")
N_LAYER, D, N_HEAD, BLOCK, BATCH, STEPS, LR, WARMUP = 4, 128, 4, 128, 32, 2000, 1e-3, 100


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x, cache=None):
        """x (B, T, D). cache: None, or a dict that keeps this layer's keys and values (B, h, T_past, D/h)."""
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, N_HEAD, D // N_HEAD).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        # causal within the new tokens; a single new token may attend to every cached position
        a = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, D), nn.Embedding(BLOCK, D)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYER))
        self.ln_f, self.head = nn.LayerNorm(D), nn.Linear(D, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, caches=None, start=0):
        x = self.tok(idx) + self.pos(torch.arange(start, start + idx.shape[1]))
        for i, b in enumerate(self.blocks):
            x = b(x, None if caches is None else caches[i])
        return self.head(self.ln_f(x))


def batch(data, g):
    s = torch.randint(0, len(data) - BLOCK - 1, (BATCH,), generator=g).tolist()
    return torch.stack([data[i : i + BLOCK] for i in s]), torch.stack([data[i + 1 : i + BLOCK + 1] for i in s])


def make_opt(model):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=LR, betas=(0.9, 0.95))


@torch.no_grad()
def val_nats(model) -> tuple[float, float]:
    """Non-overlapping blocks of the validation tokens. -> (nats per token, nats per character)."""
    model.eval()
    n = (len(va_ids) - 1) // BLOCK
    x = va_ids[: n * BLOCK].view(n, BLOCK)
    y = va_ids[1 : n * BLOCK + 1].view(n, BLOCK)
    tot = 0.0
    for i in range(0, n, 64):
        lg = model(x[i : i + 64])
        tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y[i : i + 64].reshape(-1), reduction="sum").item()
    model.train()
    return tot / y.numel(), tot / tok_len[y].sum().item()


V_TOK = tok.get_vocab_size()
torch.manual_seed(SEED)
g = torch.Generator().manual_seed(SEED)
probe = GPT(V_TOK)
print(f"parameters {sum(p.numel() for p in probe.parameters()):,} (tied embedding {V_TOK * D:,}); "
      f"initial loss {F.cross_entropy(probe(batch(tr_ids, g)[0]).reshape(-1, V_TOK), batch(tr_ids, g)[1].reshape(-1)).item():.3f} "
      f"(ln {V_TOK} = {math.log(V_TOK):.3f})")

# overfit one batch (C4.3): the loss must go towards 0
xb, yb = batch(tr_ids, g)
opt = make_opt(probe)
for step in range(300):
    loss = F.cross_entropy(probe(xb).reshape(-1, V_TOK), yb.reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"overfit one batch: loss after 300 steps {loss.item():.4f}")

torch.manual_seed(SEED)
g = torch.Generator().manual_seed(SEED)
model = GPT(V_TOK)
opt = make_opt(model)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / WARMUP if s < WARMUP else 0.1 + 0.45 * (1 + math.cos(math.pi * (s - WARMUP) / (STEPS - WARMUP))))
t_start, train_curve, val_curve = time.perf_counter(), [], []
for step in range(1, STEPS + 1):
    xb, yb = batch(tr_ids, g)
    loss = F.cross_entropy(model(xb).reshape(-1, V_TOK), yb.reshape(-1))
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    train_curve.append(loss.item())
    if step % 250 == 0:
        vt, vc = val_nats(model)
        val_curve.append((step, vt, vc))
        print(f"step {step:4d}: train {np.mean(train_curve[-250:]):.4f} nats/token, val {vt:.4f} nats/token = "
              f"{vc:.4f} nats/char")
print(f"~ GPT training: {time.perf_counter() - t_start:.0f} s")
vt, vc = val_curve[-1][1], val_curve[-1][2]
print(f"\nvalidation, nats per character: bigram {bigram:.4f} | LSTM {lstm_loss:.4f} | GPT {vc:.4f}")
print(f"GPT: perplexity per token {math.exp(vt):.2f}, per character {math.exp(vc):.2f}; "
      f"bits per byte {vc / math.log(2):.4f} (ASCII text: 1 character = 1 byte)")
print("(the LSTM reads the validation text as 16 long streams with its state carried; the GPT sees at most 128 "
      "tokens of context, on average 64)")
torch.save({"train": train_curve, "val": val_curve}, OUT / "curves.pt")

# %%
section("decoding from 'ROMEO:'")
prompt = torch.tensor([tok.encode("ROMEO:").ids])
N_NEW = 60


@torch.no_grad()
def generate(how: str, temperature=1.0, top_k=None, top_p=None, seed=0) -> str:
    model.eval()
    gs = torch.Generator().manual_seed(seed)
    idx = prompt.clone()
    for _ in range(N_NEW):
        logits = model(idx[:, -BLOCK:])[0, -1]
        if how == "greedy":
            nxt = logits.argmax().view(1)
        else:
            logits = logits / temperature
            if top_k is not None:
                logits[logits < logits.topk(top_k).values[-1]] = float("-inf")
            if top_p is not None:
                srt, order = logits.sort(descending=True)
                cum = srt.softmax(-1).cumsum(-1)
                drop = cum - srt.softmax(-1) > top_p  # keep the smallest prefix whose mass reaches top_p
                logits[order[drop]] = float("-inf")
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=gs)
        idx = torch.cat([idx, nxt.view(1, 1)], 1)
    return tok.decode(idx[0].tolist())


@torch.no_grad()
def beam(width: int = 4) -> str:
    model.eval()
    beams = [(prompt[0].tolist(), 0.0)]
    for _ in range(N_NEW):
        cand = []
        for seq, lp in beams:
            logp = model(torch.tensor([seq[-BLOCK:]]))[0, -1].log_softmax(-1)
            top = logp.topk(width)
            cand += [(seq + [int(t)], lp + float(v)) for v, t in zip(top.values, top.indices)]
        beams = sorted(cand, key=lambda c: -c[1])[:width]
    return tok.decode(beams[0][0])


for name, out in [("greedy", generate("greedy")), ("beam 4", beam()),
                  ("temperature 0.7", generate("sample", 0.7)), ("temperature 1.2", generate("sample", 1.2)),
                  ("top-k 20", generate("sample", top_k=20)), ("top-p 0.9", generate("sample", top_p=0.9))]:
    print(f"--- {name}:\n{out}")

# %%
section("generation speed with and without a KV cache (greedy, prompt + 120 tokens)")


@torch.no_grad()
def gen_timed(use_cache: bool, n_new: int = 120) -> tuple[list[int], float]:
    model.eval()
    idx = prompt.clone()
    t = time.perf_counter()
    if not use_cache:
        for _ in range(n_new):
            nxt = model(idx)[0, -1].argmax().view(1, 1)  # recomputes every position every step
            idx = torch.cat([idx, nxt], 1)
    else:
        caches = [{} for _ in range(N_LAYER)]
        logits = model(idx, caches, 0)  # prefill: the prompt once
        for _ in range(n_new):
            nxt = logits[0, -1].argmax().view(1, 1)
            idx = torch.cat([idx, nxt], 1)
            logits = model(nxt, caches, idx.shape[1] - 1)  # one new token against the cached keys/values
    return idx[0].tolist(), time.perf_counter() - t


gen_timed(True, 5)  # warm-up
a, t_plain = gen_timed(False)
b, t_cache = gen_timed(True)
print(f"identical outputs: {a == b}; ~ without cache {120 / t_plain:.0f} tokens/s, with cache {120 / t_cache:.0f} tokens/s")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
