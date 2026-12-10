# %% [markdown]
# # G2.3 exercise 2 — solution: per-field extraction with a cross-field check, and item counting in code
# Run: uv run python answers/lessons/G/g2_3_vision_language_models_ex2.py   (CPU: ~2 min; SmolVLM-256M on 8 receipts)

# %%
from __future__ import annotations

import os
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
sys.stdout.reconfigure(encoding="utf-8")
SEED = 0
T0 = time.perf_counter()
VLM_NAME, VLM_REVISION = "HuggingFaceTB/SmolVLM-256M-Instruct", "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
torch.set_num_threads(8)

# The lab's receipt generator, copied (labs/G/g2_3_vision_language_models.py), so the 8 receipts are identical.
VENDORS = ["Corner Bakery", "Blue Lantern Cafe", "Hilltop Hardware", "Green Basket Market", "Northside Books",
           "Pixel Repair Shop"]
ITEMS = [("Croissant", 3.50), ("Coffee", 4.25), ("Bagel", 2.75), ("Hammer", 18.90), ("Screws (box)", 6.40),
         ("Apples 1kg", 4.10), ("Milk 2L", 3.15), ("Notebook", 7.80), ("Paperback", 12.99), ("USB cable", 9.50),
         ("Tea", 3.20), ("Muffin", 2.95)]
FONT, FONT_BIG = ImageFont.load_default(size=22), ImageFont.load_default(size=28)


def make_receipt(i: int, g: np.random.Generator) -> tuple[Image.Image, dict[str, Any]]:
    vendor = VENDORS[i % len(VENDORS)]
    day = date(2026, 1, 1) + timedelta(days=int(g.integers(0, 300)))
    n = int(g.integers(2, 5))
    picks = g.choice(len(ITEMS), size=n, replace=False)
    lines = [(ITEMS[k][0], int(g.integers(1, 4)), ITEMS[k][1]) for k in picks]
    subtotal = round(sum(q * p for _, q, p in lines), 2)
    tax = round(subtotal * 0.08, 2)
    total = round(subtotal + tax, 2)
    im = Image.new("RGB", (384, 512), "white")
    d = ImageDraw.Draw(im)
    d.text((20, 20), vendor.upper(), fill="black", font=FONT_BIG)
    d.text((20, 62), f"Date: {day.isoformat()}", fill="black", font=FONT)
    y = 110
    for name, q, p in lines:
        d.text((20, y), name, fill="black", font=FONT)
        d.text((250, y), f"{q} x {p:.2f}", fill="black", font=FONT)
        y += 34
    d.line((20, y + 6, 364, y + 6), fill="black", width=2)
    for label, val in [("Subtotal", subtotal), ("Tax 8%", tax), ("TOTAL", total)]:
        y += 34
        d.text((20, y), label, fill="black", font=FONT_BIG if label == "TOTAL" else FONT)
        d.text((250, y), f"{val:.2f}", fill="black", font=FONT_BIG if label == "TOTAL" else FONT)
    return im, {"vendor": vendor, "date": day.isoformat(), "subtotal": subtotal, "tax": tax, "total": total,
                "item_count": n}


g_r = np.random.default_rng(SEED)
receipts = [make_receipt(i, g_r) for i in range(30)][:8]

proc = AutoProcessor.from_pretrained(VLM_NAME, revision=VLM_REVISION)
vlm = AutoModelForImageTextToText.from_pretrained(VLM_NAME, revision=VLM_REVISION, dtype=torch.float32).eval()
STATS = {"calls": 0, "in": 0, "out": 0, "s": 0.0}


def ask(image: Image.Image, prompt: str, max_tokens: int = 24) -> str:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    inp = proc(text=proc.apply_chat_template(msgs, add_generation_prompt=True), images=[image], return_tensors="pt",
               do_image_splitting=False)
    t = time.perf_counter()
    with torch.no_grad():
        out = vlm.generate(**inp, max_new_tokens=max_tokens, do_sample=False)
    STATS["s"] += time.perf_counter() - t
    STATS["calls"] += 1
    STATS["in"] += int(inp["input_ids"].shape[1])
    STATS["out"] += int(out.shape[1] - inp["input_ids"].shape[1])
    return proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vendor: str = Field(min_length=1)
    date: date
    subtotal: float = Field(gt=0)
    tax: float = Field(ge=0)
    total: float = Field(gt=0)
    item_count: int = Field(ge=1, le=20)

    @model_validator(mode="after")
    def total_is_subtotal_plus_tax(self) -> Receipt:
        if abs(self.subtotal + self.tax - self.total) > 0.01:
            raise ValueError(f"subtotal {self.subtotal} + tax {self.tax} != total {self.total}")
        return self


def money(text: str) -> float:
    m = re.search(r"\d+\.\d{2}", text)
    return float(m.group(0)) if m else 0.0


QUESTIONS = {
    "vendor": "What is the name of the shop on this receipt? Answer with the name only.",
    "date": "What is the date on this receipt? Answer in YYYY-MM-DD format.",
    "subtotal": "What is the Subtotal amount on this receipt? Answer with the number only.",
    "tax": "What is the Tax amount on this receipt? Answer with the number only.",
    "total": "What is the TOTAL amount on this receipt? Answer with the number only.",
}
ITEM_Q = "List the item names on this receipt, one per line, and nothing else."

rows = []
for i, (im, truth) in enumerate(receipts):
    a = {k: ask(im, q) for k, q in QUESTIONS.items()}
    item_text = ask(im, ITEM_Q, 48)
    item_lines = [ln for ln in item_text.splitlines() if ln.strip()]
    d = re.search(r"\d{4}-\d{2}-\d{2}", a["date"])
    raw = {"vendor": re.sub(r"^.*\bis\s+", "", a["vendor"]).strip().rstrip("."), "date": d.group(0) if d else "",
           "subtotal": money(a["subtotal"]), "tax": money(a["tax"]), "total": money(a["total"]),
           "item_count": len(item_lines)}
    try:
        Receipt.model_validate(raw)
        verdict = "passes"
    except ValidationError as e:
        verdict = "REJECTED: " + str(e).splitlines()[1].strip()[:90]
    wrong = [k for k in ("subtotal", "tax", "total") if abs(raw[k] - truth[k]) > 0.005]
    rows.append({"pass": verdict == "passes", "wrong": wrong, "count_ok": raw["item_count"] == truth["item_count"],
                 "lines": item_lines})
    print(f"receipt {i + 1}: subtotal {raw['subtotal']} tax {raw['tax']} total {raw['total']} (truth "
          f"{truth['subtotal']}, {truth['tax']}, {truth['total']}); wrong {wrong or 'none'}; {verdict}")
    print(f"           item lines {item_lines} -> count {raw['item_count']} (truth {truth['item_count']})")
n_pass = sum(r["pass"] for r in rows)
n_wrong = sum(bool(r["wrong"]) for r in rows)
caught = sum(bool(r["wrong"]) and not r["pass"] for r in rows)
print(f"\npass the cross-field check: {n_pass}/8; receipts with a wrong amount: {n_wrong}; of those, rejected: {caught}")
print(f"item count from counted lines: {sum(r['count_ok'] for r in rows)}/8 correct (lab's direct question: 1/8)")
print(f"per receipt: {STATS['calls'] / 8:.0f} calls, {STATS['in'] / 8:.0f} input + {STATS['out'] / 8:.0f} output tokens "
      f"(lab's version: 4 calls, 368 + 28)")
print(f"~ mean latency per receipt {STATS['s'] / 8:.1f} s; elapsed {time.perf_counter() - T0:.1f} s")
