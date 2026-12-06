# %% [markdown]
# # Answer key, I1.3 exercise 2: fixing the token-boundary problem in the constrained decoder, and an honest total
# Run: uv run python answers/lessons/I/i1_3_structured_output_ex2.py   (CPU, ~2 min; SmolLM2-360M-Instruct weights,
#      fetched by labs/I/i1_3_structured_output.py)

# %%
from __future__ import annotations

import json
import re
import sys
import time
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)
T0 = time.perf_counter()
MODEL_NAME, REVISION = "HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"
N_DOCS = 8
FIELDS = ["vendor", "invoice_date", "currency", "total", "line_items"]


def section(name: str) -> None:
    print(f"\n== {name} ==")


# %%
# The lab's schema, documents, prompt and scoring, copied unchanged so the numbers are comparable.
class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=1)
    quantity: int = Field(ge=1)
    unit_price: float = Field(ge=0)


class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vendor: str = Field(min_length=1)
    invoice_date: date
    currency: Literal["USD", "EUR", "GBP", "INR"]
    line_items: list[LineItem] = Field(min_length=1)
    total: float = Field(ge=0)

    @model_validator(mode="after")
    def total_matches_items(self) -> Invoice:
        items = sum(li.quantity * li.unit_price for li in self.line_items)
        if abs(items - self.total) > 0.01:
            raise ValueError(f"total {self.total} does not equal the sum of the line items {items:.2f}")
        return self


VENDORS = ["Northwind Supplies", "Acme Paper Co.", "Blue Harbor Logistics", "Kestrel Software Ltd",
           "Patel & Sons Hardware", "Orchid Print Studio", "Granite Cloud Hosting", "Maple Office Furniture"]
ITEMS = [("printer paper (box)", 18, 40), ("toner cartridge", 45, 90), ("desk chair", 120, 260),
         ("cloud hosting (month)", 30, 300), ("support hours", 60, 150), ("shipping", 5, 25),
         ("USB-C cable", 6, 15), ("software licence", 50, 400)]
SYMBOL = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}
WORD = {"USD": "dollars", "EUR": "euros", "GBP": "pounds", "INR": "rupees"}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
       "seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + " hundred" + (" and " + number_words(n % 100) if n % 100 else "")
    return number_words(n // 1000) + " thousand" + (" " + number_words(n % 1000) if n % 1000 else "")


def make_doc(i: int, g: np.random.Generator) -> tuple[str, dict[str, Any], str]:
    vendor, cur = VENDORS[g.integers(len(VENDORS))], ["USD", "EUR", "GBP", "INR"][g.integers(4)]
    day = date(2026, 1, 5) + timedelta(days=int(g.integers(0, 300)))
    mess = ["clean", "clean", "date_in_words", "two_dates", "total_in_words", "code_not_symbol"][i % 6]
    picks = g.choice(len(ITEMS), size=int(g.integers(1, 3)), replace=False)
    items = []
    for j in picks:
        name, lo, hi = ITEMS[j]
        price = float(g.integers(lo, hi)) if mess == "total_in_words" else round(float(g.uniform(lo, hi)), 2)
        items.append({"description": name, "quantity": int(g.integers(1, 5)), "unit_price": price})
    total = round(sum(it["quantity"] * it["unit_price"] for it in items), 2)
    truth = {"vendor": vendor, "invoice_date": day.isoformat(), "currency": cur, "line_items": items, "total": total}

    def money(x: float) -> str:
        return f"{x:,.2f} {cur}" if mess == "code_not_symbol" else f"{SYMBOL[cur]}{x:,.2f}"

    date_text = f"{day:%B} {day.day}, {day.year}" if mess == "date_in_words" else day.isoformat()
    lines = [f"{it['quantity']} x {it['description']} at {money(it['unit_price'])} each" for it in items]
    total_text = f"{number_words(int(total))} {WORD[cur]}" if mess == "total_in_words" else money(total)
    if i % 2 == 0:
        text = f"INVOICE\nFrom: {vendor}\nInvoice date: {date_text}\n"
        if mess == "two_dates":
            text += f"Due date: {(day + timedelta(days=30)).isoformat()}\n"
        text += "\n".join(lines) + f"\nTotal due: {total_text}"
    else:
        due = f" Payment is due by {(day + timedelta(days=30)).isoformat()}." if mess == "two_dates" else ""
        text = (f"Hi there, this is {vendor}. On {date_text} we delivered " + "; ".join(lines) +
                f". That makes {total_text} in total.{due} Thanks!")
    return text, truth, mess


DOCS = [make_doc(i, rng) for i in range(50)][:N_DOCS]
EXAMPLE_DOC, EXAMPLE_TRUTH, _ = make_doc(1001, np.random.default_rng(SEED + 1))
SYSTEM = ("You extract invoice data from documents and reply with one JSON object on a single line, with exactly "
          "these keys: vendor (string), invoice_date (YYYY-MM-DD; the date of the invoice, not a due date), "
          "currency (one of USD, EUR, GBP, INR), line_items (a list of objects with description, quantity as an "
          "integer, unit_price as a number), total (a number). Write numbers without currency symbols or thousands "
          "separators. Reply with the JSON only.")


def messages_for(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"<document>\n{EXAMPLE_DOC}\n</document>"},
            {"role": "assistant", "content": json.dumps(EXAMPLE_TRUTH)},
            {"role": "user", "content": f"<document>\n{text}\n</document>"}]


def field_scores(obj: dict[str, Any], truth: dict[str, Any]) -> dict[str, int]:
    pairs = sorted((it.get("quantity"), it.get("unit_price")) for it in obj.get("line_items", []))
    want = sorted((it["quantity"], it["unit_price"]) for it in truth["line_items"])
    return {
        "vendor": int(str(obj.get("vendor", "")).strip().lower() == truth["vendor"].lower()),
        "invoice_date": int(obj.get("invoice_date") == truth["invoice_date"]),
        "currency": int(obj.get("currency") == truth["currency"]),
        "total": int(abs(obj.get("total", -1) - truth["total"]) <= 0.01),
        "line_items": int(len(pairs) == len(want) and all(
            q == wq and abs(p - wp) <= 0.01 for (q, p), (wq, wp) in zip(pairs, want))),
    }


# %%
# The model and the token tables.
TOK = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION)
MODEL = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=REVISION, dtype=torch.float32).eval()
TOKSTR = [TOK.decode([i]) for i in range(len(TOK))]
BAD = re.compile(r'["\\\x00-\x1f�]')
CLEAN = np.array([bool(s) and not BAD.search(s) for s in TOKSTR])
DIGITS = np.array([bool(re.fullmatch(r"\d+", s)) for s in TOKSTR])
DOT = np.array([bool(re.fullmatch(r"\d*\.\d*", s)) for s in TOKSTR])
ENDNUM = np.array([bool(s) and s[0] in ",}] \n" for s in TOKSTR])
for arr in (CLEAN, DIGITS, DOT, ENDNUM):
    arr[list(TOK.all_special_ids)] = False
# (a) Every token that closes a string: clean text, a quote, then a tail (possibly empty) that is not inside the string.
CLOSERS = [(i, s[s.index('"') + 1:]) for i, s in enumerate(TOKSTR)
           if i not in TOK.all_special_ids and '"' in s and not BAD.search(s[:s.index('"')])]
print(f"tokens that can close a string: {len(CLOSERS):,}, of which end with the quote: "
      f"{sum(t == '' for _, t in CLOSERS)}; e.g. {[TOKSTR[i] for i, t in CLOSERS if t in (',', '}', ':')][:4]}")
_close_masks: dict[tuple[str, bool], tuple[np.ndarray, dict[int, int]]] = {}


def close_mask(after: str, fixed: bool) -> tuple[np.ndarray, dict[int, int]]:
    """Allowed closers before the structure `after`: the quote must end the token (lab) or, if fixed, the token's
    tail must be a prefix of `after`. Returns the mask and, per token, how many characters of `after` it wrote."""
    key = (after, fixed)
    if key not in _close_masks:
        mask, used = np.zeros(len(TOKSTR), dtype=bool), {}
        for i, tail in CLOSERS:
            if tail == "" or (fixed and after.startswith(tail)):
                mask[i], used[i] = True, len(tail)
        _close_masks[key] = (mask, used)
    return _close_masks[key]


class Decoder:
    """The lab's decoder, with string() taking the structure that follows it."""

    def __init__(self, messages: list[dict[str, str]], fixed: bool) -> None:
        ids = TOK.apply_chat_template([{"role": "system", "content": SYSTEM}, *messages], add_generation_prompt=True,
                                      tokenize=True, return_dict=True)["input_ids"]
        self.out = MODEL(input_ids=torch.tensor([ids]), use_cache=True)
        self.text, self.fixed, self.skip = "", fixed, 0

    def feed(self, ids: list[int]) -> None:
        self.out = MODEL(input_ids=torch.tensor([ids]), past_key_values=self.out.past_key_values, use_cache=True)

    def force(self, s: str) -> None:
        s, self.skip = s[self.skip:], 0  # part of the structure may already have been written by a closing token
        if s:
            self.feed(TOK.encode(s, add_special_tokens=False))
            self.text += s

    def pick(self, allowed: np.ndarray) -> int:
        z = self.out.logits[0, -1].float()
        z[torch.from_numpy(~allowed)] = -torch.inf
        return int(z.argmax())

    def take(self, i: int) -> None:
        self.feed([i])
        self.text += TOKSTR[i]

    def string(self, after: str, limit: int = 24) -> None:
        close, used = close_mask(after, self.fixed)
        for _ in range(limit):
            i = self.pick(CLEAN | close)
            self.take(i)
            if close[i]:
                self.skip = used[i]
                return
        self.text += '"'
        self.feed(TOK.encode('"', add_special_tokens=False))

    def number(self, integer: bool, limit: int = 8) -> str:
        start = len(self.text)
        for _ in range(limit):
            body = self.text[start:]
            allowed = DIGITS.copy() if integer or "." in body else DIGITS | DOT
            if body:
                allowed |= ENDNUM
            i = self.pick(allowed)
            if ENDNUM[i]:
                break
            self.take(i)
        return self.text[start:]

    def next_is(self, options: list[str]) -> str:
        z = self.out.logits[0, -1].float()
        return options[int(np.argmax([float(z[TOK.encode(o, add_special_tokens=False)[0]]) for o in options]))]

    def choice(self, options: list[str]) -> None:
        cand = [i for i, s in enumerate(TOKSTR) if s and set(s) <= set("".join(options))]
        emitted = ""
        while emitted not in options:
            allowed = np.zeros(len(TOKSTR), dtype=bool)
            allowed[[i for i in cand if any(o.startswith(emitted + TOKSTR[i]) for o in options)]] = True
            i = self.pick(allowed)
            self.take(i)
            emitted += TOKSTR[i]

    def pattern(self, classes: str) -> None:
        cand = [i for i, s in enumerate(TOKSTR) if s and all(c.isdigit() or c == "-" for c in s)]
        pos = 0
        while pos < len(classes):
            ok = np.zeros(len(TOKSTR), dtype=bool)
            ok[[i for i in cand if len(TOKSTR[i]) <= len(classes) - pos and all(
                (c.isdigit() if k == "d" else c == k) for c, k in zip(TOKSTR[i], classes[pos:]))]] = True
            i = self.pick(ok)
            self.take(i)
            pos += len(TOKSTR[i])


@torch.no_grad()
def constrained_invoice(text: str, fixed: bool, max_items: int = 4) -> tuple[dict[str, Any], float]:
    """-> (the parsed object with the model's own total, the total computed from its line items)."""
    d = Decoder(messages_for(text), fixed)
    d.force('{"vendor": "')
    d.string(after=', "invoice_date": "')
    d.force(', "invoice_date": "')
    d.pattern("dddd-dd-dd")
    d.force('", "currency": "')
    d.choice(["USD", "EUR", "GBP", "INR"])
    d.force('", "line_items": [')
    for k in range(max_items):
        d.force('{"description": "')
        d.string(after=', "quantity": ')
        d.force(', "quantity": ')
        d.number(integer=True)
        d.force(', "unit_price": ')
        d.number(integer=False)
        d.force("}")
        if k == max_items - 1 or d.next_is([",", "]"]) == "]":
            break
        d.force(", ")
    d.force('], "total": ')
    d.number(integer=False)
    d.force("}")
    obj = json.loads(d.text)
    computed = round(sum(it["quantity"] * it["unit_price"] for it in obj["line_items"]), 2)
    return obj, computed


# %%
def is_valid(obj: dict[str, Any]) -> bool:
    try:
        Invoice.model_validate(obj)
        return True
    except ValidationError:
        return False


section("(b) the lab's decoder against the fixed one, same 8 documents")
results: dict[str, list[tuple[dict[str, Any], float]]] = {}
for name, fixed in [("lab decoder (quote must end the token)", False), ("fixed decoder (closers like '\",')", True)]:
    t = time.perf_counter()
    runs = [constrained_invoice(text, fixed) for text, _, _ in DOCS]
    results[name] = runs
    valid = np.mean([is_valid(o) for o, _ in runs])
    acc = {f: np.mean([field_scores(o, truth)[f] for (o, _), (_, truth, _) in zip(runs, DOCS)]) for f in FIELDS}
    print(f"{name:40s} schema-valid {valid:.2f}  " + "  ".join(f"{k} {v:.2f}" for k, v in acc.items()))
    print(f"~   {time.perf_counter() - t:.0f} s")
lab_runs, fixed_runs = results.values()
print(f"document 0, lab:   {json.dumps(lab_runs[0][0])}")
print(f"document 0, fixed: {json.dumps(fixed_runs[0][0])}")
for k, ((a, _), (b, _), (_, truth, _)) in enumerate(zip(lab_runs, fixed_runs, DOCS)):
    if a["vendor"] != b["vendor"]:
        print(f"doc {k} vendor: lab {a['vendor']!r} -> fixed {b['vendor']!r} (right: {truth['vendor']!r})")

# %%
section("(c) the model's total against the total computed from its line items (fixed decoder)")
disagree = 0
for k, ((obj, computed), (_, truth, mess)) in enumerate(zip(fixed_runs, DOCS)):
    same = abs(obj["total"] - computed) <= 0.01
    disagree += not same
    print(f"doc {k} ({mess:15s}) model total {obj['total']:>9}  computed {computed:>9}  right {truth['total']:>9}  "
          f"{'agree' if same else 'DISAGREE'}")
print(f"{disagree} of {len(DOCS)} documents disagree")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
