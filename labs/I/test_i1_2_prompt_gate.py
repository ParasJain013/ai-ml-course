"""I1.2 regression gate: the chosen intent prompt must keep its dev accuracy.

Run: uv run pytest -q labs/I/test_i1_2_prompt_gate.py
It replays the responses recorded by `labs/I/i1_2_prompting.py` (data/llm_cassettes/i1_2_local.jsonl), so it makes
no model calls, costs nothing and takes about a second. A changed prompt file changes the request hash: the gate then
fails with "no recorded response", which is the signal to re-run the lab (and re-record) before merging.
Self-contained on purpose: tests do not import labs.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CASSETTE = ROOT / "data" / "llm_cassettes" / "i1_2_local.jsonl"
SPLIT = ROOT / "data" / "banking77" / "i1_2_split.json"
PROMPT_VERSION = "intent_v4_system_turns"  # the version chosen on dev in the lab; change it in the same pull request
THRESHOLD = 0.55  # the lab measured 19/30 = 0.633 on dev; 0.55 tolerates two items of noise, not a real drop
MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
INTENTS = {
    "card_arrival": "the customer is waiting for a new card to arrive",
    "lost_or_stolen_card": "the customer's card was lost or stolen",
    "exchange_rate": "questions about exchange rates or currency conversion",
    "top_up_failed": "adding money to the account (a top-up) did not work",
    "cash_withdrawal_charge": "a fee for taking cash out of an ATM",
    "card_payment_fee_charged": "a fee for paying with the card",
}


def load_prompt(version: str) -> dict[str, str]:
    """Read labs/I/prompts/<version>.txt into its sections (same rules as the lab)."""
    parts: dict[str, list[str]] = {}
    current = None
    for line in (ROOT / "labs" / "I" / "prompts" / f"{version}.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") and current is None:
            continue
        m = re.fullmatch(r"\[(system|shot_user|shot_assistant|user)\]", line.strip())
        if m:
            current = m.group(1)
            parts[current] = []
        elif current:
            parts[current].append(line)
    return {k: "\n".join(v).strip() for k, v in parts.items()}


def request_key(system: str | None, messages: list[dict[str, str]], max_tokens: int) -> str:
    """The cassette key: a hash of the exact request the lab sent."""
    request = {"model": MODEL, "system": system, "messages": messages,
               "max_tokens": max_tokens, "temperature": 0.0, "stop": []}
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]


def parse_label(output: str) -> str | None:
    """First line, stripped, must be an intent name; else accept exactly one intent name mentioned."""
    text = output.strip().splitlines()[0] if output.strip() else ""
    text = text.strip().strip("`'\".:").lower()
    if text in INTENTS:
        return text
    found = [name for name in INTENTS if name in output.lower()]
    return found[0] if len(found) == 1 else None


def test_chosen_prompt_keeps_dev_accuracy() -> None:
    if not CASSETTE.exists() or not SPLIT.exists():
        pytest.skip("run labs/I/i1_2_prompting.py once first: it records the responses this test replays")
    records = {}
    for line in CASSETTE.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        records[rec["key"]] = rec["reply"]
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    labels = "\n".join(f"- {name}: {desc}" for name, desc in INTENTS.items())
    examples = "\n".join(f"<message>{r['text']}</message> -> {r['category']}" for r in split["shots"])
    prompt = load_prompt(PROMPT_VERSION)
    correct = []
    for row in split["dev"]:
        fill = {"labels": labels, "examples": examples, "text": row["text"]}
        system = prompt["system"].format(**fill) if "system" in prompt else None
        messages = []
        if "shot_user" in prompt:
            for shot in split["shots"]:
                f = {"text": shot["text"], "label": shot["category"],
                     "description": INTENTS[shot["category"]].capitalize()}
                messages += [{"role": "user", "content": prompt["shot_user"].format(**f)},
                             {"role": "assistant", "content": prompt["shot_assistant"].format(**f)}]
        messages.append({"role": "user", "content": prompt["user"].format(**fill)})
        key = request_key(system, messages, max_tokens=12)
        assert key in records, f"no recorded response for {row['text']!r}: the prompt changed; re-run the lab"
        output = "".join(b["text"] for b in records[key]["content"] if b["type"] == "text")
        correct.append(parse_label(output) == row["category"])
    accuracy = sum(correct) / len(correct)
    assert accuracy >= THRESHOLD, f"{PROMPT_VERSION} dev accuracy {accuracy:.3f} < {THRESHOLD}"
