# %% [markdown]
# # G2.3 Vision-language models: how image features enter an LLM; using one through an API — lab
# Lesson: lessons/G/g2_3_vision_language_models.md
# Run: uv run python labs/G/g2_3_vision_language_models.py   (CPU, defaults: ~4 min; needs CIFAR-10 (~170 MB) in
#      data/, downloaded if missing, and three models in the Hugging Face cache: openai/clip-vit-base-patch32
#      (~600 MB), HuggingFaceTB/SmolLM2-135M-Instruct (~270 MB) and HuggingFaceTB/SmolVLM-256M-Instruct (~510 MB))
# GPU: no (GPU_SCALE: all 30 receipts and image tiling on, ~10 min on a T4)
# Backend: LLM_BACKEND=local (default: SmolVLM on the CPU), api (ANTHROPIC_API_KEY in .env; sends the same images to
#          the provider's vision model), or replay (re-read the responses an earlier run recorded).

# %%
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

# OpenBLAS's default thread count oversubscribes this hybrid laptop CPU (an SVD ran 50x slower, measured 2026-12);
# four threads avoid it. Must be set before NumPy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import matplotlib

if "ipykernel" not in sys.modules:  # plain `uv run`: draw to files, never open windows
    matplotlib.use("Agg")
    # matplotlib 3.11 warns when plt.show() runs under Agg; under `uv run` it is a harmless no-op
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import httpx
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from torch import nn
from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer,
                          CLIPModel, CLIPProcessor)
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
sys.stdout.reconfigure(encoding="utf-8")

FloatArray = npt.NDArray[np.float64]
SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.perf_counter()


def repo_root() -> Path:
    """Find the course folder (works under `uv run` and in VS Code cells)."""
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run labs from inside the ai-ml-course folder.")


ROOT = repo_root()
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "g2_3"  # scratch figures, gitignored
IMG = ROOT / "lessons" / "G" / "img"  # the lesson's key plot, committed
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)


def section(name: str) -> None:
    print(f"\n== {name} ==")


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env into os.environ (never overwrites a variable already set)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv(ROOT / ".env")

# %%
# GPU_SCALE: full-size settings for a free Colab/Kaggle GPU (sized for a T4). Defaults fit the laptop
# CPU in < 5 min.
GPU_SCALE = False
BACKEND = os.environ.get("LLM_BACKEND", "local")  # local | api | replay
N_RECEIPTS = 30 if GPU_SCALE or BACKEND == "api" else 8  # the generator always makes 30; the CPU run uses 8
N_PROBE_IMAGES = 30 if GPU_SCALE else 10  # CIFAR-10 images for the yes/no object-hallucination probe
TILING = GPU_SCALE  # SmolVLM's image splitting: 13 tiles (832 image tokens) instead of 1 (64) for a 384x512 receipt
CLIP_NAME, CLIP_REVISION = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
LLM_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"  # the small LLM whose embedding width we project into
VLM_NAME, VLM_REVISION = "HuggingFaceTB/SmolVLM-256M-Instruct", "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
API_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")  # VERIFY (as of 2026-12) which models accept images
PRICE_IN, PRICE_OUT = 1.00, 5.00  # US$ per million tokens: the illustrative I1.1/I4.3 prices, NOT a list price
torch.set_num_threads(8)
print(f"~ backend {BACKEND}, torch {torch.__version__}")

# %%
# Worked example by hand: how many tokens an image costs, and the projector's size.
section("worked example by hand")
print(f"CLIP ViT-B/32 at 224x224: (224/32)^2 = {(224 // 32) ** 2} patch tokens (+1 class token)")
print(f"a ViT-L/14 encoder at 336x336: (336/14)^2 = {(336 // 14) ** 2} patch tokens per image")
n_patch = (512 // 16) ** 2
print(f"SmolVLM's encoder at 512x512, patch 16: (512/16)^2 = {n_patch} patches; pixel shuffle with r = 4 merges each "
      f"4x4 block into one token: {n_patch} / 16 = {n_patch // 16} tokens per 512x512 tile")
print(f"a 384x512 receipt with tiling on: resized to 1536x2048 -> 3 x 4 = 12 tiles + 1 downscaled global view = 13 "
      f"tiles -> 13 x 64 = {13 * 64} image tokens")
proj_params = 768 * 576 + 576 + 576 * 576 + 576
print(f"a two-layer MLP projector 768 -> 576 -> 576: 768*576 + 576 + 576*576 + 576 = {proj_params:,} parameters")
for n_tok in (64, 832):
    per_img = n_tok * PRICE_IN / 1e6
    print(f"{n_tok:4d} image tokens at ${PRICE_IN:.2f} per million input tokens: ${per_img:.6f} per image, "
          f"${per_img * 1e6:,.0f} per million images (illustrative price)")

# %%
# The plumbing, on shapes: CLIP patch features -> MLP projector -> spliced between a small LLM's text embeddings.
section("plumbing: image features into an LLM's token sequence")
clip_proc = CLIPProcessor.from_pretrained(CLIP_NAME, revision=CLIP_REVISION)
clip = CLIPModel.from_pretrained(CLIP_NAME, revision=CLIP_REVISION).eval()
tok = AutoTokenizer.from_pretrained(LLM_NAME)
llm = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype=torch.float32).eval()
d_llm = llm.config.hidden_size
cifar = torchvision.datasets.CIFAR10(DATA / "cifar10", train=False, download=True)
print("source: torchvision.datasets.CIFAR10 -> data/cifar10")
with torch.no_grad():
    pix = clip_proc(images=[cifar[0][0], cifar[1][0]], return_tensors="pt")["pixel_values"]  # (2, 3, 224, 224)
    hidden = clip.vision_model(pixel_values=pix).last_hidden_state  # (2, 50, 768): class token + 49 patches
    patches = hidden[:, 1:]  # (2, 49, 768)
torch.manual_seed(SEED)
projector = nn.Sequential(nn.Linear(768, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm))  # untrained: stage 1 trains it
with torch.no_grad():
    vis_tokens = projector(patches)  # (2, 49, d_llm)
    before = tok("User: ", return_tensors="pt")["input_ids"]
    after = tok("\nWhat is in this picture?\nAssistant:", return_tensors="pt")["input_ids"]
    emb = llm.get_input_embeddings()
    seq = torch.cat([emb(before), vis_tokens[:1], emb(after)], dim=1)  # (1, T, d_llm)
    logits = llm(inputs_embeds=seq).logits
print(f"CLIP vision tower output {tuple(hidden.shape)} -> drop the class token -> patch features {tuple(patches.shape)}")
print(f"projector (untrained) 768 -> {d_llm} -> {d_llm}: {sum(p.numel() for p in projector.parameters()):,} parameters "
      f"-> visual tokens {tuple(vis_tokens.shape)}")
print(f"sequence: {before.shape[1]} text tokens + {vis_tokens.shape[1]} visual tokens + {after.shape[1]} text tokens = "
      f"{seq.shape[1]} positions, embeddings {tuple(seq.shape)}; LLM logits {tuple(logits.shape)}")
print(f"the LLM ({LLM_NAME}, context {llm.config.max_position_embeddings:,}) runs on the spliced sequence; its "
      f"next-token guess is {tok.decode(logits[0, -1].argmax())!r}, noise until the projector is trained")
del clip, llm

# %%
# The same plumbing inside a real VLM: our pixel shuffle and splice, checked against SmolVLM's own code.
section("SmolVLM's connector: our pixel shuffle and splice versus the library")
vlm_proc = AutoProcessor.from_pretrained(VLM_NAME, revision=VLM_REVISION)
vlm = AutoModelForImageTextToText.from_pretrained(VLM_NAME, revision=VLM_REVISION, dtype=torch.float32).eval()
cfg = vlm.config
print(f"{VLM_NAME}: {type(vlm).__name__}, parameters {sum(p.numel() for p in vlm.parameters()):,} (vision encoder "
      f"{sum(p.numel() for p in vlm.model.vision_model.parameters()):,}, connector "
      f"{sum(p.numel() for p in vlm.model.connector.parameters()):,}, language model "
      f"{sum(p.numel() for p in vlm.model.text_model.parameters()):,}); image size {cfg.vision_config.image_size}, "
      f"patch {cfg.vision_config.patch_size}, pixel-shuffle factor {cfg.scale_factor}, LLM width "
      f"{cfg.text_config.hidden_size}")


def pixel_shuffle(X: FloatArray, r: int) -> FloatArray:
    """Space-to-depth on a square grid of patch vectors: each r x r block becomes one token. (B, N, e) -> (B, N/r^2, r*r*e)."""
    B, N, e = X.shape
    s = int(round(N**0.5))
    X = X.reshape(B, s // r, r, s // r, r, e).transpose(0, 1, 3, 2, 4, 5)  # (B, s/r, s/r, r, r, e): G2.1's patchify
    return X.reshape(B, (s // r) ** 2, r * r * e)


H_r = rng.normal(size=(1, n_patch, cfg.vision_config.hidden_size))  # (1, 1024, 768) stand-in encoder output
mine = pixel_shuffle(H_r, cfg.scale_factor)
theirs = vlm.model.connector.pixel_shuffle(torch.tensor(H_r), cfg.scale_factor).numpy()
np.testing.assert_allclose(mine, theirs, rtol=0, atol=0)
print(f"pixel shuffle {H_r.shape} -> {mine.shape}: matches connector.pixel_shuffle exactly: OK")
print(f"connector projection: Linear({mine.shape[2]}, {cfg.text_config.hidden_size}), no bias; so one 512x512 tile "
      f"becomes {mine.shape[1]} tokens of width {cfg.text_config.hidden_size}")

# %%
# Synthetic receipts with known ground truth: a golden set with no personal data in it (B1.2).
section("data: synthetic receipts and CIFAR-10 images")
VENDORS = ["Corner Bakery", "Blue Lantern Cafe", "Hilltop Hardware", "Green Basket Market", "Northside Books",
           "Pixel Repair Shop"]
ITEMS = [("Croissant", 3.50), ("Coffee", 4.25), ("Bagel", 2.75), ("Hammer", 18.90), ("Screws (box)", 6.40),
         ("Apples 1kg", 4.10), ("Milk 2L", 3.15), ("Notebook", 7.80), ("Paperback", 12.99), ("USB cable", 9.50),
         ("Tea", 3.20), ("Muffin", 2.95)]
FONT = ImageFont.load_default(size=22)  # Pillow's bundled font, so the images are identical on every machine
FONT_BIG = ImageFont.load_default(size=28)


def make_receipt(i: int, g: np.random.Generator) -> tuple[Image.Image, dict[str, Any], str]:
    """Render one 384x512 receipt -> (image, ground-truth fields, every text line joined)."""
    vendor = VENDORS[i % len(VENDORS)]
    day = date(2026, 1, 1) + timedelta(days=int(g.integers(0, 300)))
    n = int(g.integers(2, 5))
    picks = g.choice(len(ITEMS), size=n, replace=False)
    lines_items = [(ITEMS[k][0], int(g.integers(1, 4)), ITEMS[k][1]) for k in picks]
    subtotal = round(sum(q * p for _, q, p in lines_items), 2)
    tax = round(subtotal * 0.08, 2)
    total = round(subtotal + tax, 2)
    im = Image.new("RGB", (384, 512), "white")
    d = ImageDraw.Draw(im)
    d.text((20, 20), vendor.upper(), fill="black", font=FONT_BIG)
    d.text((20, 62), f"Date: {day.isoformat()}", fill="black", font=FONT)
    y = 110
    for name, q, p in lines_items:
        d.text((20, y), f"{name}", fill="black", font=FONT)
        d.text((250, y), f"{q} x {p:.2f}", fill="black", font=FONT)
        y += 34
    d.line((20, y + 6, 364, y + 6), fill="black", width=2)
    for label, val in [("Subtotal", subtotal), ("Tax 8%", tax), ("TOTAL", total)]:
        y += 34
        d.text((20, y), label, fill="black", font=FONT_BIG if label == "TOTAL" else FONT)
        d.text((250, y), f"{val:.2f}", fill="black", font=FONT_BIG if label == "TOTAL" else FONT)
    truth = {"vendor": vendor, "date": day.isoformat(), "total": total, "item_count": n}
    text = " ".join([vendor, day.isoformat()] + [f"{nm} {q} {p:.2f}" for nm, q, p in lines_items]
                    + [f"{subtotal:.2f}", f"{tax:.2f}", f"{total:.2f}", "8"])
    return im, truth, text


g_r = np.random.default_rng(SEED)
receipts = [make_receipt(i, g_r) for i in range(30)][:N_RECEIPTS]
print(f"{len(receipts)} receipts of 384x512 px; first: {receipts[0][1]}")
probe_idx = rng.permutation(len(cifar))[:N_PROBE_IMAGES]
probe_imgs = [cifar[int(i)][0].resize((224, 224), Image.BICUBIC) for i in probe_idx]
probe_lbls = [cifar.classes[cifar.targets[int(i)]] for i in probe_idx]
print(f"{len(probe_imgs)} CIFAR-10 test images upscaled 32 -> 224 for the object probe; classes {probe_lbls}")

# %%
# The VLM backends: SmolVLM in-process, or the provider's API over HTTP, with a cassette for replay (as in I1).


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    image_tokens: int  # tokens spent on the image (the local model counts them exactly; the API reports only a total)
    seconds: float


class LocalVLM:
    """SmolVLM on the CPU, greedy decoding."""

    def __call__(self, image: Image.Image, prompt: str, max_tokens: int) -> Reply:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        chat = vlm_proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = vlm_proc(text=chat, images=[image], return_tensors="pt", do_image_splitting=TILING)
        t = time.perf_counter()
        with torch.no_grad():
            out = vlm.generate(**inp, max_new_tokens=max_tokens, do_sample=False)
        new = out[0, inp["input_ids"].shape[1]:]
        n_img = int((inp["input_ids"] == cfg.image_token_id).sum())
        return Reply(vlm_proc.decode(new, skip_special_tokens=True).strip(), int(inp["input_ids"].shape[1]),
                     int(len(new)), n_img, time.perf_counter() - t)


class APIVLM:
    """The provider's Messages API with an image content block (I1.1's client, plus base64 images)."""

    def __init__(self, model: str) -> None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise SystemExit("LLM_BACKEND=api needs ANTHROPIC_API_KEY (put it in .env at the repository root).")
        self.model = model
        self.http = httpx.Client(base_url="https://api.anthropic.com", timeout=httpx.Timeout(60.0, connect=5.0),
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01"})

    def __call__(self, image: Image.Image, prompt: str, max_tokens: int) -> Reply:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                "data": base64.b64encode(buf.getvalue()).decode()}},
                   {"type": "text", "text": prompt}]  # VERIFY (as of 2026-12) the image block format
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": 0.0,
                "messages": [{"role": "user", "content": content}]}
        for attempt in range(5):
            t = time.perf_counter()
            try:
                r = self.http.post("/v1/messages", json=body)
            except httpx.TransportError:
                r = None
            if r is not None and r.status_code == 200:
                d = r.json()
                text = "".join(b.get("text", "") for b in d["content"])
                return Reply(text.strip(), d["usage"]["input_tokens"], d["usage"]["output_tokens"], -1,
                             time.perf_counter() - t)
            if r is not None and r.status_code not in {408, 409, 429, 500, 502, 503, 504, 529}:
                raise RuntimeError(f"API error {r.status_code}: {r.text[:300]}")
            time.sleep(min(8.0, 0.5 * 2**attempt))
        raise RuntimeError("API still failing after 5 attempts")


@dataclass
class Cassette:
    """Every request -> response, keyed by a hash of the request (image bytes included)."""

    path: Path
    records: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.records[rec["key"]] = rec["reply"]

    def put(self, key: str, reply: Reply) -> None:
        self.records[key] = reply.__dict__
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply.__dict__}) + "\n")


SOURCE = "api" if BACKEND == "api" else "local"
CASSETTE = Cassette(DATA / "llm_cassettes" / f"g2_3_{os.environ.get('LLM_REPLAY_SOURCE', SOURCE)}.jsonl")
CASSETTE.path.parent.mkdir(parents=True, exist_ok=True)
backend = APIVLM(API_MODEL) if BACKEND == "api" else LocalVLM() if BACKEND == "local" else None


def ask(image: Image.Image, prompt: str, max_tokens: int = 64) -> Reply:
    """Ask the configured VLM one question about one image (or replay the recorded answer)."""
    key = hashlib.sha256(image.tobytes() + json.dumps([prompt, max_tokens, TILING, SOURCE]).encode()).hexdigest()[:24]
    if BACKEND == "replay":
        if key not in CASSETTE.records:
            raise SystemExit(f"replay: no recorded response for {key}; run once with LLM_BACKEND=local first")
        return Reply(**CASSETTE.records[key])
    reply = backend(image, prompt, max_tokens)
    CASSETTE.put(key, reply)
    return reply


print(f"backend {BACKEND}; cassette data/llm_cassettes/{CASSETTE.path.name}")

# %%
section("captioning and a question, on the CPU")
for im, lbl in list(zip(probe_imgs, probe_lbls))[:3]:
    r = ask(im, "Describe this image in one short sentence.", 40)
    print(f"[{lbl}] {r.text!r}  ({r.image_tokens} image tokens, {r.input_tokens} input, {r.output_tokens} output)")
    print(f"~ {r.seconds:.1f} s")
r = ask(receipts[0][0], "What is the name of the shop on this receipt?", 20)
print(f"[receipt 1, shop is {receipts[0][1]['vendor']!r}] {r.text!r}")

# %%
# Object hallucination, POPE-style: ask yes/no about an object that is in the image and one that is not.
section("object hallucination: yes/no questions")
answers = {"present": [], "absent": []}
for i, (im, lbl) in enumerate(zip(probe_imgs, probe_lbls)):
    absent = [c for c in cifar.classes if c != lbl][int(rng.integers(0, 9))]
    for kind, obj in (("present", lbl), ("absent", absent)):
        r = ask(im, f"Is there a {obj} in this image? Answer yes or no.", 3)
        answers[kind].append(r.text.strip().lower().startswith("yes"))
yes_p, yes_a = np.mean(answers["present"]), np.mean(answers["absent"])
print(f"{len(probe_imgs)} images: says 'yes' for the object that is there {yes_p:.0%}; for an object that is not "
      f"there {yes_a:.0%} (hallucination rate); accuracy {(np.sum(answers['present']) + np.sum(~np.array(answers['absent']))) / (2 * len(probe_imgs)):.0%}")

# %%
# Structured extraction with schema validation and one retry (I1.3), scored against the golden fields.
section("structured extraction from receipts")


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vendor: str = Field(min_length=1)
    date: date
    total: float = Field(gt=0)
    item_count: int = Field(ge=1, le=20)


KEYS_DOC = ('Reply with only one JSON object with exactly these keys: "vendor" (the shop name), "date" (YYYY-MM-DD), '
            '"total" (the final TOTAL as a number), "item_count" (how many different item lines).')
PROMPTS = {
    "JSON, with an example": f"Extract data from this receipt. {KEYS_DOC} Example: "
                             '{"vendor": "Acme Store", "date": "2026-05-01", "total": 12.34, "item_count": 2}',
    "JSON, no example": f"Extract data from this receipt. {KEYS_DOC}",
}
FIELD_QUESTIONS = {  # approach 3: one short question per field, the answers assembled and validated in code
    "vendor": "What is the name of the shop on this receipt? Answer with the name only.",
    "date": "What is the date on this receipt? Answer in YYYY-MM-DD format.",
    "total": "What is the TOTAL amount on this receipt? Answer with the number only.",
    "item_count": "How many different items are listed on this receipt? Answer with a number.",
}


def parse(text: str) -> tuple[Receipt | None, str]:
    """First {...} in the text -> validated Receipt, or the error to feed back."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None, "no JSON object found"
    try:
        return Receipt.model_validate(json.loads(m.group(0))), ""
    except (json.JSONDecodeError, ValidationError) as e:
        return None, str(e).splitlines()[0][:200]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def extract_json(im: Image.Image, prompt: str) -> tuple[Receipt | None, str, list[Reply]]:
    """One JSON request, and one repair request with the validation error if the first fails (I1.3)."""
    r = ask(im, prompt, 80)
    obj, err = parse(r.text)
    if obj is not None:
        return obj, "", [r]
    r2 = ask(im, f"{prompt}\nYour previous reply was invalid ({err}). Reply with only the JSON object.", 80)
    obj, err2 = parse(r2.text)
    return obj, err2 or err, [r, r2]


def extract_fields(im: Image.Image) -> tuple[Receipt | None, str, list[Reply]]:
    """Four short questions; pick each value out with a regex; validate the assembled object with the same schema."""
    rs = {k: ask(im, q, 24) for k, q in FIELD_QUESTIONS.items()}
    d = re.search(r"\d{4}-\d{2}-\d{2}", rs["date"].text)
    t = re.search(r"\d+\.\d{2}", rs["total"].text)
    c = re.search(r"\b\d{1,2}\b", rs["item_count"].text)
    raw = {"vendor": re.sub(r"^.*\bis\s+", "", rs["vendor"].text).strip().rstrip("."),
           "date": d.group(0) if d else "", "total": float(t.group(0)) if t else 0.0,
           "item_count": int(c.group(0)) if c else 0}
    try:
        return Receipt.model_validate(raw), "", list(rs.values())
    except ValidationError as e:
        return None, str(e).splitlines()[0][:200], list(rs.values())


results = {}
for name in list(PROMPTS) + ["one question per field"]:
    rows = []
    for i, (im, truth, text) in enumerate(receipts):
        obj, err, replies = extract_fields(im) if name not in PROMPTS else extract_json(im, PROMPTS[name])
        row = {"valid": obj is not None, "calls": len(replies), "in": sum(r.input_tokens for r in replies),
               "out": sum(r.output_tokens for r in replies), "s": sum(r.seconds for r in replies), "halluc": 0,
               **{k: 0 for k in truth}}
        if obj is not None:
            row.update({"vendor": int(norm(obj.vendor) == norm(truth["vendor"])),
                        "date": int(obj.date.isoformat() == truth["date"]),
                        "total": int(abs(obj.total - truth["total"]) < 0.005),
                        "item_count": int(obj.item_count == truth["item_count"])})
            # a number that appears nowhere on the receipt was made up (item counts 1-4 also appear as quantities)
            row["halluc"] = int(f"{obj.total:.2f}" not in text)
        rows.append(row)
        if i < 2:
            shown = obj.model_dump(mode="json") if obj is not None else f"invalid ({err[:60]})"
            print(f"[{name}] receipt {i + 1}: {shown}")
    results[name] = rows
    acc = {k: np.mean([r[k] for r in rows]) for k in ("vendor", "date", "total", "item_count")}
    n_valid = sum(r["valid"] for r in rows)
    print(f"{name:24s}: valid {n_valid}/{len(rows)}, calls {sum(r['calls'] for r in rows)}; accuracy "
          + ", ".join(f"{k} {v:.2f}" for k, v in acc.items())
          + f"; totals not on the receipt {sum(r['halluc'] for r in rows)}/{n_valid}")
    m_in, m_out = np.mean([r["in"] for r in rows]), np.mean([r["out"] for r in rows])
    print(f"{'':24s}  per receipt {m_in:.0f} input + {m_out:.0f} output tokens = "
          f"${(m_in * PRICE_IN + m_out * PRICE_OUT) / 1e6:.6f} at the illustrative prices")
    print(f"~ {name}: mean latency per receipt {np.mean([r['s'] for r in rows]):.1f} s on this machine")

# %%
# Key plot: one receipt, what the image costs in tokens, and the eval scores.
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=100, gridspec_kw={"width_ratios": [0.8, 1.1, 1.1]})
axes[0].imshow(receipts[0][0])
axes[0].set(xticks=[], yticks=[], title="a generated receipt (golden fields known)")
labels_c = ["CLIP B/32\n224 px", "ViT-L/14\n336 px", "SmolVLM\n1 tile", "SmolVLM\n13 tiles"]
counts = [49, 576, 64, 832]
axes[1].bar(labels_c, counts, color=["tab:blue", "tab:blue", "tab:orange", "tab:orange"])
for x, c in enumerate(counts):
    axes[1].text(x, c + 15, str(c), ha="center")
axes[1].set(ylabel="tokens per image", ylim=(0, 950),
            title="An image costs tens to hundreds of tokens;\ntiling multiplies it")
fields = ["vendor", "date", "total", "item_count"]
xs = np.arange(len(fields))
for j, ((name, rows), hatch) in enumerate(zip(results.items(), ["", "//", ".."])):
    axes[2].bar(xs + (j - 1) * 0.27, [np.mean([r[k] for r in rows]) for k in fields], width=0.27, hatch=hatch,
                label=name)
axes[2].set(xticks=xs, xticklabels=fields, ylabel="field accuracy", ylim=(0, 1.4),
            title=f"{VLM_NAME.split('/')[1]} on the CPU, {len(receipts)} receipts:\nthe prompt design decides the score")
axes[2].legend(loc="upper left", fontsize=8)
fig.tight_layout()
key_path = IMG / "g2_3_tokens_and_eval.png"
fig.savefig(key_path, dpi=80, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"saved {key_path.relative_to(ROOT).as_posix()}")

# %%
# Try this (not graded):
# - Set TILING = True: how many image tokens per receipt, how much slower, and does accuracy change?
# - Ask the probe question the other way round ("Is there no cat in this image?"). Does the model just say yes?
# - Run with LLM_BACKEND=api on all 30 receipts and compare field accuracy, made-up numbers, cost and latency.

# %%
section("done")
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
