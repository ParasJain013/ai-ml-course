# %% [markdown]
# # J1.4 Prompt versus RAG versus fine-tune — answer to exercise 2
# Run: uv run python labs/J/j1_3_lora_qlora.py                         (first: it saves the adapter)
#      uv run python answers/lessons/J/j1_4_prompt_rag_finetune_ex2.py  (CPU, ~7 min)
# Reuses the lab's data, prompts, parser and five options by executing the lab's source up to its quality cell, with
# that part's printing silenced.

# %%
from __future__ import annotations

import contextlib
import io
import itertools
import time
from pathlib import Path

T_START = time.perf_counter()


def repo_root() -> Path:
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


LAB = repo_root() / "labs" / "J" / "j1_4_prompt_rag_finetune.py"
src = LAB.read_text(encoding="utf-8")
head = src[: src.index("# Quality with bootstrap confidence intervals")]
head = head.replace('sys.stdout.reconfigure(encoding="utf-8")', "pass")  # stdout is redirected below
ns: dict = {"__file__": str(LAB), "__name__": "j1_4_head"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(head, str(LAB), "exec"), ns)  # noqa: S102 (our own lab file)
g = ns
np, torch, pd = g["np"], g["torch"], g["pd"]
tok, eval_df, y_eval, results = g["tok"], g["eval_df"], g["y_eval"], g["results"]
retrieve, parse, SYSTEM_LONG, SYSTEM_SHORT = g["retrieve"], g["parse"], g["SYSTEM_LONG"], g["SYSTEM_SHORT"]
MODEL, REVISIONS, DEVICE, SEED = g["MODEL"], g["REVISIONS"], g["DEVICE"], g["SEED"]
ft_model = g["ft_model"]
print("lab options reproduced: " + ", ".join(f"{k} {np.mean(v['pred'] == y_eval):.3f}" for k, v in results.items()))
# merge_and_unload() merged the adapter into the lab's `model` in place, so load a clean base model for (a).
base = g["AutoModelForCausalLM"].from_pretrained(MODEL, revision=REVISIONS[MODEL], dtype=torch.float32).to(DEVICE)


@torch.no_grad()
def predict(m, chats: list[list[dict[str, str]]]) -> tuple[np.ndarray, float]:
    """Greedy labels for a list of chats (batches of 16). -> (labels, mean prompt tokens)."""
    m.eval()
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
    preds = []
    for i in range(0, len(prompts), 16):
        enc = tok(prompts[i: i + 16], return_tensors="pt", padding=True).to(DEVICE)
        gen = m.generate(**enc, do_sample=False, max_new_tokens=10, pad_token_id=tok.pad_token_id)
        preds += [parse(s) for s in tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
    return np.array(preds, dtype=object), float(np.mean([len(tok(p).input_ids) for p in prompts]))


def with_examples(system: str, text: str, k: int) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}]
    for r in retrieve(text, k).itertuples():
        msgs += [{"role": "user", "content": r.text}, {"role": "assistant", "content": r.category}]
    return msgs + [{"role": "user", "content": text}]


# %%
# (a) RAG examples with k = 2, 6, 12.
print("\n(a) retrieved examples: accuracy and prompt length against k")
ks, accs, toks = [2, 6, 12], [], []
for k in ks:
    pred, t_in = predict(base, [with_examples(SYSTEM_LONG, x, k) for x in eval_df["text"]])
    accs.append(float(np.mean(pred == y_eval)))
    toks.append(t_in)
    # how often the majority label of the k neighbours is right: the kNN vote with no LLM at all
    vote = [retrieve(x, k)["category"].mode().iloc[0] for x in eval_df["text"]]
    print(f"k = {k:2d}: accuracy {accs[-1]:.3f}, {t_in:.0f} tokens in; majority vote of the {k} neighbours "
          f"alone {np.mean(np.array(vote) == y_eval):.3f}")
plt = g["plt"]
fig, ax1 = plt.subplots(figsize=(5, 3.2), dpi=110)
ax1.plot(ks, accs, "o-", color="tab:blue")
ax1.set_xlabel("retrieved examples k")
ax1.set_ylabel("accuracy", color="tab:blue")
ax2 = ax1.twinx()
ax2.plot(ks, toks, "s--", color="tab:orange")
ax2.set_ylabel("mean prompt tokens", color="tab:orange")
ax1.set_title("More retrieved examples: accuracy and prompt length")
fig.tight_layout()
out_png = repo_root() / "outputs" / "j1_4" / "ex2_rag_k.png"
fig.savefig(out_png)
plt.close(fig)
print(f"saved {out_png.relative_to(repo_root()).as_posix()}")

# %%
# (b) The fine-tuned model with 6 retrieved examples in its prompt.
print("\n(b) fine-tuned model + 6 retrieved examples")
pred_b, t_b = predict(ft_model, [with_examples(SYSTEM_SHORT, x, 6) for x in eval_df["text"]])
results["fine-tuned + RAG"] = {"pred": pred_b}
print(f"accuracy {np.mean(pred_b == y_eval):.3f} with {t_b:.0f} tokens in (fine-tuned alone "
      f"{np.mean(results['fine-tuned']['pred'] == y_eval):.3f} with {results['fine-tuned']['t_in']:.0f}); "
      f"unparseable {np.sum(pred_b == None)}")  # noqa: E711
changed = int(np.sum(pred_b != results["fine-tuned"]["pred"]))
print(f"predictions that changed: {changed} of {len(pred_b)}")

# %%
# (c) Paired bootstrap intervals for every pair of options.
print("\n(c) paired differences, 95% bootstrap intervals (row minus column)")
idx = np.random.default_rng(SEED).integers(0, len(y_eval), size=(10_000, len(y_eval)))  # one resample set for all
correct = {k: (v["pred"] == y_eval).astype(float) for k, v in results.items()}
for a, b in itertools.combinations(correct, 2):
    d = correct[a] - correct[b]
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    verdict = "significant" if lo > 0 or hi < 0 else "not significant"
    print(f"{a:16s} - {b:16s}: {d.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")
n_pairs = len(list(itertools.combinations(correct, 2)))
print(f"{n_pairs} comparisons: at 95% each, about {0.05 * n_pairs:.1f} false 'significant' results are expected "
      "if no option differed (multiple comparisons; A6.3b)")
print(f"~ elapsed: {time.perf_counter() - T_START:.0f} s")
