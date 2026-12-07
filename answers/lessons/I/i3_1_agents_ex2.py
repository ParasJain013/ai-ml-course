# %% [markdown]
# # I3.1 exercise 2 — solution: a pre-call token budget check, and error counts in the trajectory
# Run: uv run python answers/lessons/I/i3_1_agents_ex2.py   (CPU, ~10 s; no database, no model calls: the tokenizer of
#      SmolLM2-360M-Instruct, a few MB, is the only download)

# %%
from __future__ import annotations

import inspect
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import pydantic
from pydantic import ValidationError, create_model
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
sys.stdout.reconfigure(encoding="utf-8")
T0 = time.perf_counter()
P_IN, P_OUT = 1.00, 5.00  # illustrative US$ per million tokens, as in the lab; VERIFY (as of 2026-12)
TOKENIZER = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951"


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# Tools, as in labs/I/i3_1_agents.py, cut to one pure function so no database is needed.
def args_model(fn: Callable[..., Any]) -> type[pydantic.BaseModel]:
    fields = {}
    for name, p in inspect.signature(fn).parameters.items():
        hint = fn.__annotations__[name]
        hint = eval(hint) if isinstance(hint, str) else hint
        fields[name] = (hint, ... if p.default is inspect.Parameter.empty else p.default)
    return create_model(f"{fn.__name__}_args", __config__=pydantic.ConfigDict(extra="forbid"), **fields)


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args: type[pydantic.BaseModel]

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.args.model_json_schema()}


def calculate_shipping(weight_kg: float, country: Literal["IN", "US", "GB", "DE"], express: bool = False) -> dict[str, Any]:
    """Shipping cost in US$ for a parcel of weight_kg to a country code (IN, US, GB, DE); express costs 1.5x."""
    base, per_kg = {"IN": 3.0, "US": 8.0, "GB": 6.0, "DE": 6.5}, {"IN": 1.0, "US": 4.0, "GB": 3.0, "DE": 3.5}
    cost = (base[country] + per_kg[country] * weight_kg) * (1.5 if express else 1.0)
    return {"country": country, "weight_kg": weight_kg, "express": express, "cost_usd": round(cost, 2)}


TOOLS = {"calculate_shipping": Tool("calculate_shipping", inspect.getdoc(calculate_shipping) or "", calculate_shipping,
                                    args_model(calculate_shipping))}


def execute(block: dict[str, Any], tools: dict[str, Tool]) -> dict[str, Any]:
    tool = tools.get(block["name"])
    if tool is None:
        return {"type": "tool_result", "tool_use_id": block["id"], "is_error": True,
                "content": f"unknown tool {block['name']!r}; available: {sorted(tools)}"}
    try:
        args = tool.args.model_validate(block["input"])
        return {"type": "tool_result", "tool_use_id": block["id"], "is_error": False,
                "content": json.dumps(tool.fn(**args.model_dump()))}
    except ValidationError as e:
        msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors(include_url=False))
        return {"type": "tool_result", "tool_use_id": block["id"], "is_error": True, "content": "invalid arguments: " + msg}


# %%
# The agent: the lab's loop with two changes. (1) Before each model call, estimate that call's tokens (what is about
# to be sent, plus max_tokens for the reply) and stop with "token_budget_precheck" if the run would exceed its budget.
# (2) The end event counts tool errors and repeated calls.
@dataclass
class Reply:
    content: list[dict[str, Any]]
    stop_reason: str
    input_tokens: int
    output_tokens: int

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b["type"] == "text")


@dataclass
class Budget:
    max_steps: int = 6
    max_tokens: int = 20_000
    max_cost_usd: float = 0.02


@dataclass
class Trajectory:
    task: str
    answer: str = ""
    stop: str = "running"
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)


Estimator = Callable[[str, list[dict[str, Any]], list[dict[str, Any]]], int]


class Agent:
    def __init__(self, model: Callable[..., Reply], tools: dict[str, Tool], system: str = "GOAL: ...",
                 budget: Budget | None = None, precheck: Estimator | None = None, max_reply_tokens: int = 96) -> None:
        self.model, self.tools, self.system = model, tools, system
        self.budget, self.precheck, self.max_reply = budget or Budget(), precheck, max_reply_tokens

    def run(self, task: str) -> Trajectory:
        b, tr = self.budget, Trajectory(task)
        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        defs = [t.definition() for t in self.tools.values()]
        seen: dict[tuple[str, str], str] = {}
        counts = {"tool_errors": 0, "repeated_calls": 0}

        def finish(reason: str) -> Trajectory:
            tr.stop = reason
            tr.events.append({"type": "end", "reason": reason, "steps": tr.steps, "input_tokens": tr.input_tokens,
                              "output_tokens": tr.output_tokens, "cost_usd": round(tr.cost_usd, 6), **counts})
            return tr

        while True:
            if tr.steps >= b.max_steps:
                return finish("step_limit")
            if self.precheck is not None:  # the worst case of the next call: what we send plus a full-length reply
                worst = self.precheck(self.system, messages, defs) + self.max_reply
                if tr.input_tokens + tr.output_tokens + worst > b.max_tokens:
                    return finish("token_budget_precheck")
            reply = self.model(self.system, messages, defs)
            tr.steps += 1
            tr.input_tokens += reply.input_tokens
            tr.output_tokens += reply.output_tokens
            tr.cost_usd += (reply.input_tokens * P_IN + reply.output_tokens * P_OUT) / 1e6
            uses = [blk for blk in reply.content if blk["type"] == "tool_use"]
            tr.events.append({"type": "model_call", "step": tr.steps, "input_tokens": reply.input_tokens,
                              "output_tokens": reply.output_tokens, "tool_uses": len(uses)})
            if not uses:
                tr.answer = reply.text
                return finish("answer" if reply.text.strip() else "empty_reply")
            if tr.input_tokens + tr.output_tokens > b.max_tokens:
                return finish("token_budget")
            if tr.cost_usd > b.max_cost_usd:
                return finish("cost_budget")
            messages.append({"role": "assistant", "content": reply.content})
            results = []
            for u in uses:
                sig = (u["name"], json.dumps(u["input"], sort_keys=True))
                tr.events.append({"type": "tool_call", "step": tr.steps, "id": u["id"], "name": u["name"],
                                  "input": u["input"]})
                if sig in seen:
                    counts["repeated_calls"] += 1
                    r = {"type": "tool_result", "tool_use_id": u["id"], "is_error": True,
                         "content": f"repeated call: you already called {u['name']} with these arguments and got "
                                    f"{seen[sig][:200]}. Use that result or call a different tool."}
                else:
                    r = execute(u, self.tools)
                    seen[sig] = r["content"]
                    counts["tool_errors"] += r["is_error"]  # a repeated call is counted once, as repeated
                tr.events.append({"type": "tool_result", "step": tr.steps, "id": u["id"], "is_error": r["is_error"],
                                  "content": r["content"][:500]})
                results.append(r)
            messages.append({"role": "user", "content": results})


@dataclass
class ScriptedModel:
    script: list[tuple[list[dict[str, Any]], int, int]]
    calls: int = 0

    def __call__(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        content, n_in, n_out = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return Reply(content, "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn", n_in, n_out)


def use(i: int, name: str, **inp: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": inp}


def text(s: str) -> dict[str, Any]:
    return {"type": "text", "text": s}


# %%
# The real estimator: the local tokenizer applied to the JSON of everything the call sends.
section("the estimator")
TOK = AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION)


def estimate_tokens(system: str, messages: list[dict[str, Any]], defs: list[dict[str, Any]]) -> int:
    """Tokens of what one call sends: system prompt, messages and tool definitions, serialized as JSON."""
    return len(TOK.encode(system)) + len(TOK.encode(json.dumps(messages))) + len(TOK.encode(json.dumps(defs)))


demo_msgs = [{"role": "user", "content": "How much is express shipping for 2 kg to the US?"}]
print(f"first call of a shipping question: {estimate_tokens('GOAL: ...', demo_msgs, [TOOLS['calculate_shipping'].definition()])} "
      f"tokens estimated (+ {96} for the reply)")

# %%
# Tests. The scripted model reports 900 input + 30 output tokens per call; the test estimator knows that, so the
# check is exact here. With the tokenizer estimate it is approximate: keep a margin, or count with the provider's
# token-counting endpoint (VERIFY (as of 2026-12) that your provider has one).
section("tests")
LOOP = [([use(1, "calculate_shipping", weight_kg=1, country="DE")], 900, 30),
        ([use(2, "calculate_shipping", weight_kg=2, country="DE")], 900, 30),
        ([use(3, "calculate_shipping", weight_kg=3, country="DE")], 900, 30)]


def exact_900(system: str, messages: list[dict[str, Any]], defs: list[dict[str, Any]]) -> int:
    return 900


def test_old_agent_overshoots_and_new_one_does_not() -> None:
    old = Agent(ScriptedModel(LOOP), TOOLS, budget=Budget(max_tokens=1500)).run("x")
    new = Agent(ScriptedModel(LOOP), TOOLS, budget=Budget(max_tokens=1500), precheck=exact_900,
                max_reply_tokens=30).run("x")
    assert (old.stop, old.input_tokens + old.output_tokens) == ("token_budget", 1860)  # 360 over the budget
    assert (new.stop, new.input_tokens + new.output_tokens) == ("token_budget_precheck", 930)  # never over it
    print(f"old: stop {old.stop} at {old.input_tokens + old.output_tokens} tokens (budget 1500); "
          f"new: stop {new.stop} at {new.input_tokens + new.output_tokens} tokens")


def test_run_under_budget_is_unchanged() -> None:
    script = [([use(1, "calculate_shipping", weight_kg=2, country="DE")], 500, 20), ([text("$13.50")], 600, 10)]
    old = Agent(ScriptedModel(script), TOOLS).run("Ship 2 kg to DE?")
    new = Agent(ScriptedModel(script), TOOLS, precheck=estimate_tokens).run("Ship 2 kg to DE?")
    assert (old.stop, old.answer, old.steps, old.events) == (new.stop, new.answer, new.steps, new.events)
    print(f"under budget: both stop with {new.stop!r} after {new.steps} calls, identical events")


def test_end_event_counts_errors_and_repeats() -> None:
    script = [([use(1, "calculate_shipping", weight_kg="two", country="DE")], 500, 20),  # invalid argument
              ([use(2, "calculate_shipping", weight_kg=2, country="FR")], 550, 20),  # not an allowed country
              ([use(3, "calculate_shipping", weight_kg=2, country="DE")], 600, 20),
              ([use(4, "calculate_shipping", weight_kg=2, country="DE")], 650, 20),  # the same call again
              ([text("$13.50")], 700, 10)]
    tr = Agent(ScriptedModel(script), TOOLS).run("Ship 2 kg to DE?")
    end = tr.events[-1]
    assert (end["reason"], end["tool_errors"], end["repeated_calls"]) == ("answer", 2, 1), end
    print(f"end event: {json.dumps(end)}")


for test in [test_old_agent_overshoots_and_new_one_does_not, test_run_under_budget_is_unchanged,
             test_end_event_counts_errors_and_repeats]:
    test()
    print(f"PASS {test.__name__}")

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
