# %% [markdown]
# # J1.3 LoRA and QLoRA — answer to exercise 2
# Run: uv run python answers/lessons/J/j1_3_lora_qlora_ex2.py   (CPU, ~1 min)
# Reuses the lab's part 1 (data, GPT, pretraining, full fine-tune, LoRALinear, inject_lora, the r = 8 LoRA run)
# by executing the lab's source up to its rank sweep, with that part's printing silenced.

# %%
from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

T_START = time.perf_counter()


def repo_root() -> Path:
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


LAB = repo_root() / "labs" / "J" / "j1_3_lora_qlora.py"
src = LAB.read_text(encoding="utf-8")
part1 = src[: src.index("# The rank sweep, logged to MLflow")]
part1 = part1.replace('sys.stdout.reconfigure(encoding="utf-8")', 'pass')  # stdout is redirected below
ns: dict = {"__file__": str(LAB), "__name__": "j1_3_part1"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(part1, str(LAB), "exec"), ns)  # noqa: S102 (our own lab file)
g = ns  # the lab's names: GPT, inject_lora, train, eval_loss, base_state, code_tr, ...
torch, np, nn = g["torch"], g["np"], g["nn"]
GPT, V, D_MODEL, N_LAYER, N_HEADS, BLOCK = g["GPT"], g["V"], g["D_MODEL"], g["N_LAYER"], g["N_HEADS"], g["BLOCK"]
train, eval_loss, inject_lora, dims = g["train"], g["eval_loss"], g["inject_lora"], g["dims"]
count_trainable, base_state = g["count_trainable"], g["base_state"]
code_tr, code_va, sh_va = g["code_tr"], g["code_va"], g["sh_va"]
FT_STEPS, LORA_LR, R, ALPHA, DEVICE, SEED = g["FT_STEPS"], g["LORA_LR"], g["R"], g["ALPHA"], g["DEVICE"], g["SEED"]
print(f"lab part 1 reproduced: LoRA r = {R} on attention, code loss {g['loss_lora']:.4f}, "
      f"full fine-tune {g['loss_full']:.4f}")


def fresh_lora(targets: list[str], seed: int = SEED) -> tuple[nn.Module, list]:
    torch.manual_seed(seed)
    m = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
    m.load_state_dict(base_state)
    return m, inject_lora(m, targets, R, ALPHA)


# %%
# (a) LoRA on the MLP matrices too.
print("\n(a) attention + MLP targets")
m_a, layers_a = fresh_lora(["attn.qkv", "attn.proj", "mlp.0", "mlp.2"])
formula = sum(R * sum(dims(lyr.base)) for lyr in layers_a)
print(f"wrapped {len(layers_a)} layers; trainable {count_trainable(m_a):,}, formula {formula:,} "
      f"(per block: qkv 8x(64+192)=2048, proj 8x(64+64)=1024, mlp.0 8x(64+256)=2560, mlp.2 8x(256+64)=2560)")
train(m_a, code_tr, FT_STEPS, LORA_LR)
m_att, _ = fresh_lora(["attn.qkv", "attn.proj"])  # same seed, attention only, for a like-for-like comparison
train(m_att, code_tr, FT_STEPS, LORA_LR)
print(f"code loss: attention only {eval_loss(m_att, code_va):.4f}, attention + MLP {eval_loss(m_a, code_va):.4f}; "
      f"Shakespeare {eval_loss(m_att, sh_va):.4f} vs {eval_loss(m_a, sh_va):.4f}")

# %%
# (b) B initialized randomly instead of at zero.
print("\n(b) random B at initialization")
m_b, layers_b = fresh_lora(["attn.qkv", "attn.proj"])
with torch.no_grad():
    for lyr in layers_b:
        lyr.B.copy_(torch.randn_like(lyr.B) * 0.02)
base_m = GPT(V, D_MODEL, N_LAYER, N_HEADS, BLOCK).to(DEVICE)
base_m.load_state_dict(base_state)
print(f"before training: base code {eval_loss(base_m, code_va):.4f} / Shakespeare {eval_loss(base_m, sh_va):.4f}; "
      f"random-B model code {eval_loss(m_b, code_va):.4f} / Shakespeare {eval_loss(m_b, sh_va):.4f}")
train(m_b, code_tr, FT_STEPS, LORA_LR)
print(f"after {FT_STEPS} steps: random B code {eval_loss(m_b, code_va):.4f} / Shakespeare "
      f"{eval_loss(m_b, sh_va):.4f}; zero B (same seed) code {eval_loss(m_att, code_va):.4f} / Shakespeare "
      f"{eval_loss(m_att, sh_va):.4f}")

# %%
# (c) Does LoRA find the full fine-tune's dominant direction?
print("\n(c) top singular vectors: LoRA update vs full fine-tune change, blocks.1.attn.qkv")
lora_model = g["lora"]  # the lab's trained r = 8 model (unmerged)
lyr = lora_model.blocks[1].attn.qkv
# float64 product: B A formed in float32 picks up rounding noise that makes numpy's rank test say 64
d_lora = (lyr.scale * lyr.B.detach().double() @ lyr.A.detach().double()).cpu().numpy()  # (192, 64), rank <= 8
d_full = g["dW"]  # (192, 64)
U_l, s_l, Vt_l = np.linalg.svd(d_lora, full_matrices=False)
U_f, s_f, Vt_f = np.linalg.svd(d_full, full_matrices=False)
print(f"rank of the LoRA update: {np.linalg.matrix_rank(d_lora)} (at most r = {R})")
for i in range(3):
    print(f"  direction {i + 1}: |cos| left {abs(U_l[:, i] @ U_f[:, i]):.3f}, right {abs(Vt_l[i] @ Vt_f[i]):.3f}")
print(f"chance level |cos| for random unit vectors: left (192 dims) ~ sqrt(2 / (pi x 192)) = {np.sqrt(2 / np.pi / 192):.3f}, right (64 dims) ~ {np.sqrt(2 / np.pi / 64):.3f}")
# Subspace overlap is more robust than matching vector i to vector i (directions 2 and 3 can swap order):
P = U_f[:, :8].T @ U_l[:, :8]  # (8, 8): how much of LoRA's top-8 column space lies in the full fine-tune's
Q = Vt_f[:8] @ Vt_l[:8].T  # (8, 8), the same for the input side
print(f"top-8 subspace overlap ||U_full^T U_lora||_F^2 / 8: left {(P**2).sum() / 8:.3f} (random ~ 8/192 = "
      f"{8 / 192:.3f}), right {(Q**2).sum() / 8:.3f} (random ~ 8/64 = {8 / 64:.3f}); 1 = the same subspace")
print(f"~ elapsed: {time.perf_counter() - T_START:.0f} s")
