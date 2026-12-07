# %% [markdown]
# # I3.4 exercise 2 — solution: a copy check, and a fixed decomposition for the orchestrator
# Run: uv run python answers/lessons/I/i3_4_multi_agent_ex2.py   (Postgres with I2.3's docs; CPU, ~1 min after the
#      lab has run once: the single agent and the original orchestrator replay the lab's recorded replies from
#      data/llm_cassettes/i3_4_local.jsonl, only the new orchestrator's workers and merges call the model)

# %%
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import torch

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()
sys.stdout.reconfigure(encoding="utf-8")
T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951"
P_IN, P_OUT = 1.00, 5.00  # illustrative US$ per million tokens; VERIFY (as of 2026-12)
K_SINGLE, K_WORKER, COPY_WORDS = 4, 3, 12
ADMIN_DSN = os.environ.get("PG_ADMIN_DSN", "postgresql://postgres:course@127.0.0.1:5433/postgres")
torch.set_num_threads(min(8, os.cpu_count() or 4))


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# Copied from labs/I/i3_4_multi_agent.py: the questions (first four), retrieval, the backend with its cassette, the
# prompts, the scores, the single agent and the orchestrator.
QUESTIONS = [
    ("Compare the json and jsonb data types.", [
        ("json stores an exact copy of the input text", r"exact copy|stores? (the )?(input )?text|as text|reparse"),
        ("jsonb is stored in a decomposed binary format", r"binary|decomposed"),
        ("jsonb is slower to input but faster to process", r"faster to process|faster|slower to input|no reparsing"),
        ("jsonb supports indexing", r"index")]),
    ("Compare GIN and GiST indexes for full-text search.", [
        ("GIN is the preferred text search index type", r"preferred"),
        ("GIN is an inverted index with an entry per word", r"inverted|each word|lexeme"),
        ("GiST is lossy and can return false matches", r"lossy|false match"),
        ("GiST matches are rechecked against the table row", r"recheck|check the (actual )?table row")]),
    ("Compare stored and virtual generated columns.", [
        ("a stored column is computed when it is written", r"(computed|calculated).{0,25}(writ|insert|updat)|on write"),
        ("a stored column occupies storage", r"occup\w* (storage|space)|stored on disk|takes (up )?(storage|space)"),
        ("a virtual column is computed when it is read", r"(computed|calculated).{0,25}\bread|on read"),
        ("a virtual column occupies no storage", r"no storage|not stored|occup\w* no|without storage")]),
    ("Compare standard VACUUM with VACUUM FULL.", [
        ("VACUUM FULL can reclaim more disk space", r"reclaim more|more (disk )?space"),
        ("VACUUM FULL runs much more slowly", r"slow"),
        ("standard VACUUM can run alongside normal database operations", r"parallel with|concurrent|alongside|while"),
        ("VACUUM FULL takes an exclusive lock on the table", r"exclusive lock|ACCESS EXCLUSIVE|locks? the table")]),
]
OR_QUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '))"
conn = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)


@dataclass
class Passage:
    slug: str
    heading: str
    text: str


def retrieve(query: str, k: int) -> list[Passage]:
    rows = conn.execute(f"SELECT d.slug, c.heading_path, c.text FROM rag.chunks c JOIN rag.documents d ON "
                        f"d.id = c.document_id, {OR_QUERY} q WHERE c.tsv @@ q ORDER BY ts_rank(c.tsv, q) DESC, c.id "
                        f"LIMIT %(k)s", {"q": query, "k": k}).fetchall()
    return [Passage(s, h, " ".join(t.split())[:500]) for s, h, t in rows]


@dataclass
class Reply:
    content: list[dict[str, Any]]
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    seconds: float = 0.0

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b["type"] == "text")


class LocalBackend:
    """Greedy decoding with a prompt-prefix cache, one call at a time (as in the lab)."""

    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained(LOCAL_MODEL, revision=REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL, revision=REVISION, dtype=torch.float32).eval()
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.cache: list[tuple[list[int], Any]] = []
        self.lock = threading.Lock()

    @torch.no_grad()
    def __call__(self, system: str, messages: list[dict[str, Any]], max_tokens: int) -> Reply:
        with self.lock:
            t_call = time.perf_counter()
            full = self.tok.apply_chat_template([{"role": "system", "content": system}, *messages],
                                                add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
            best, past = 0, None
            for ids, kv in self.cache:
                n = min(len(ids), len(full) - 1)
                diff = np.flatnonzero(np.array(ids[:n]) != np.array(full[:n]))
                lcp = int(diff[0]) if len(diff) else n
                if lcp > best:
                    best, past = lcp, kv
            if best >= 32:
                past = copy.deepcopy(past)
                extra = past.get_seq_length() - best
                if extra > 0:
                    past.crop(-extra)
            else:
                best, past = 0, None
            out = self.model(input_ids=torch.tensor([full[best:]]), past_key_values=past, use_cache=True)
            self.cache = [*self.cache, (full, copy.deepcopy(out.past_key_values))][-4:]
            new: list[int] = []
            reason = "max_tokens"
            for _ in range(max_tokens):
                nxt = int(out.logits[0, -1].argmax())
                if nxt == self.eos:
                    reason = "end_turn"
                    break
                new.append(nxt)
                out = self.model(input_ids=torch.tensor([[nxt]]), past_key_values=out.past_key_values, use_cache=True)
            return Reply([{"type": "text", "text": self.tok.decode(new, skip_special_tokens=True)}], reason, len(full),
                         len(new) + (reason == "end_turn"), best, round(time.perf_counter() - t_call, 3))


LAB_CASSETTE = DATA / "llm_cassettes" / "i3_4_local.jsonl"  # read only: the lab's recorded replies
OWN_CASSETTE = DATA / "llm_cassettes" / "i3_4_ex2_local.jsonl"
RECORDS: dict[str, Any] = {}
for path in (LAB_CASSETTE, OWN_CASSETTE):
    if path.exists():
        RECORDS.update({r["key"]: r["reply"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())})
LOCK = threading.Lock()
_backend: LocalBackend | None = None
USAGE = {"calls": 0, "recorded": 0}


def llm(system: str, user: str, max_tokens: int) -> Reply:
    global _backend
    messages = [{"role": "user", "content": user}]
    request = {"model": LOCAL_MODEL, "system": system, "messages": messages, "max_tokens": max_tokens}
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]  # same key as the lab
    with LOCK:
        USAGE["calls"] += 1
        if key in RECORDS:
            USAGE["recorded"] += 1
            return Reply(**RECORDS[key])
        if _backend is None:
            _backend = LocalBackend()
    reply = _backend(system, messages, max_tokens)
    with LOCK:
        RECORDS[key] = reply.__dict__
        with OWN_CASSETTE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply.__dict__}) + "\n")
    return reply


async def allm(system: str, user: str, max_tokens: int) -> Reply:
    return await asyncio.to_thread(llm, system, user, max_tokens)


ANSWER_SYSTEM = ("You answer questions about PostgreSQL 18 using only the sources given. Cite the source slug in "
                 "brackets after each claim, like [sql-vacuum]. Answer in at most 4 sentences.")
DECOMPOSE_SYSTEM = ("Split a comparison question into exactly two short questions, one about each thing being "
                    "compared. Write one question per line and nothing else.")
MERGE_SYSTEM = ("Combine the findings into one comparison of at most 4 sentences. Keep the [slug] citations exactly "
                "as they appear and add no facts that are not in the findings.")


def sources_text(ps: list[Passage]) -> str:
    return "\n".join(f"[{p.slug}] {p.heading}: {p.text}" for p in ps)


@dataclass
class Result:
    answer: str
    passages: list[Passage]
    calls: list[Reply] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(c.input_tokens + c.output_tokens for c in self.calls)


def coverage(answer: str, facts: list[tuple[str, str]]) -> float:
    return float(np.mean([bool(re.search(rx, answer, re.IGNORECASE)) for _, rx in facts]))


def citations_ok(r: Result) -> bool:
    cited = set(re.findall(r"\[([a-z0-9-]+)\]", r.answer))
    return bool(cited) and cited <= {p.slug for p in r.passages}


def single_agent(q: str) -> Result:
    ps = retrieve(q, K_SINGLE)
    a = llm(ANSWER_SYSTEM, f"Sources:\n{sources_text(ps)}\n\nQuestion: {q}", 100)
    return Result(a.text.strip(), ps, [a])


# %%
# The two changes. (i) copy_check: a run of COPY_WORDS consecutive words shared with any retrieved passage.
# (ii) fixed_parts: "Compare X and Y" split in code; a one-word X borrows Y's tail ("stored and virtual generated
# columns" -> "stored generated columns", "virtual generated columns"). The model decomposes only when it does not match.
def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def copy_check(answer: str, passages: list[Passage], n: int = COPY_WORDS) -> bool:
    """True if the answer shares n or more consecutive words with any passage (a pasted source, not an answer)."""
    grams = {tuple(ws[i:i + n]) for p in passages for ws in [words(p.text)] for i in range(len(ws) - n + 1)}
    aw = words(answer)
    return any(tuple(aw[i:i + n]) in grams for i in range(len(aw) - n + 1))


COMPARE = re.compile(r"^Compare (?:the )?(.+?) (?:and|with) (.+?)\.?$", re.IGNORECASE)


def fixed_parts(q: str) -> list[str] | None:
    m = COMPARE.match(q.strip())
    if m is None:
        return None
    x, y = m.group(1), m.group(2)
    if len(x.split()) == 1 and len(y.split()) > 1:
        x = f"{x} {' '.join(y.split()[1:])}"
    return [f"What is {x}?", f"What is {y}?"]


async def orchestrator(q: str, fixed: bool) -> Result:
    calls: list[Reply] = []
    parts = fixed_parts(q) if fixed else None
    if parts is None:
        d = await allm(DECOMPOSE_SYSTEM, q, 40)
        calls.append(d)
        parts = [re.sub(r"^\s*(\d+[.)]|-)\s*", "", x).strip() for x in d.text.splitlines() if x.strip()][:3]
        parts = parts if len(parts) >= 2 else [q]

    async def worker(sub: str) -> tuple[Reply, list[Passage]]:
        ps = await asyncio.to_thread(retrieve, sub, K_WORKER)
        return await allm(ANSWER_SYSTEM, f"Sources:\n{sources_text(ps)}\n\nQuestion: {sub}", 60), ps

    done = await asyncio.gather(*(worker(p) for p in parts))
    findings = "\n".join(f"- {sub}: {r.text.strip()}" for sub, (r, _) in zip(parts, done))
    m = await allm(MERGE_SYSTEM, f"Question: {q}\nFindings:\n{findings}", 100)
    return Result(m.text.strip(), [p for _, ps in done for p in ps], [*calls, *(r for r, _ in done), m], parts)


# %%
section("the fixed decomposition")
for q, _ in QUESTIONS:
    print(f"{q} -> {fixed_parts(q)}")
assert fixed_parts("Which index should I use?") is None  # no match: the model decomposes

section("the copy check, tested")
src = [Passage("demo", "demo", "VACUUM reclaims storage occupied by dead tuples. In normal PostgreSQL operation, tuples "
                               "that are deleted or obsoleted by an update are not physically removed from their table.")]
pasted = "In normal PostgreSQL operation, tuples that are deleted or obsoleted by an update are not physically removed."
own = "VACUUM frees the space of dead rows, which deletes and updates leave behind in the table [demo]."
print(f"pasted sentence flagged: {copy_check(pasted, src)}; paraphrase flagged: {copy_check(own, src)}")
assert copy_check(pasted, src) and not copy_check(own, src)

section("three methods with the copy check")
rows = []
for q, facts in QUESTIONS:
    results = {"single": single_agent(q), "orchestrator": asyncio.run(orchestrator(q, fixed=False)),
               "orch-fixed": asyncio.run(orchestrator(q, fixed=True))}
    print(q)
    for name, r in results.items():
        cov, copied = coverage(r.answer, facts), copy_check(r.answer, r.passages)
        rows.append({"method": name, "coverage": cov, "copied": copied, "citations": citations_ok(r), "tokens": r.tokens})
        print(f"  {name:12s}: coverage {cov:.2f}, copied {copied}, citations ok {citations_ok(r)}, {r.tokens:,} tokens")
        print(f"                {r.answer[:130]!r}")
print(f"{'method':12s} coverage  coverage (copied = 0)  copied  citations  tokens")
for name in ["single", "orchestrator", "orch-fixed"]:
    rs = [r for r in rows if r["method"] == name]
    print(f"{name:12s} {np.mean([r['coverage'] for r in rs]):.2f}      "
          f"{np.mean([0.0 if r['copied'] else r['coverage'] for r in rs]):.2f}                   "
          f"{sum(r['copied'] for r in rs)}/{len(rs)}     {np.mean([r['citations'] for r in rs]):.2f}       "
          f"{np.mean([r['tokens'] for r in rs]):6,.0f}")
print(f"~ model calls {USAGE['calls']} ({USAGE['recorded']} recorded)")

section("done")
conn.close()
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
