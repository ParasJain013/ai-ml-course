# P5 CV transfer learning

Part D · starts week 17 · due course week 18 · GPU: helpful · ~4 h of project time

## The goal

Pick a small image classification problem (3–10 classes, a few hundred to a few thousand images), and solve it the way
vision problems are solved at work: start from a CNN pretrained on ImageNet and adapt it to your data. Compare
fine-tuning against a majority-class baseline and a frozen-feature baseline, measure which augmentations actually help
with a proper ablation, and then find out *how* the model fails: its most confident mistakes, where it looks
(Grad-CAM), and whether its errors concentrate in some group of images. The question it answers: *can you get a good
model from a small dataset, and can you show, with evidence, what it has and has not learned?*

## Why it matters for the job

Most applied vision work is transfer learning on a few thousand labelled images, not training from scratch. An
interviewer reading this project learns whether you split images without leaking the same subject across splits,
whether you report a mean and a spread instead of your luckiest run, whether you know that augmentation belongs on the
training set only, and whether you look at your errors instead of stopping at an accuracy number. The Grad-CAM and
per-group analysis is what separates "it scores 92%" from "it scores 92%, and here is why I believe it recognises the
object rather than the background". That last skill is what catches the expensive failures in production.

## Data

Choose one. Whatever you choose, it lives in `data/` (gitignored) and is never committed.

- **Oxford-IIIT Pet, a subset of breeds** (the default). 37 cat and dog breeds, about 200 images each, with class
  labels and segmentation masks (Parkhi, Vedaldi, Zisserman and Jawahar, CVPR 2012). Pick 3–10 breeds; choosing breeds
  that look alike (for example several terriers) makes the problem interesting. Download with
  `torchvision.datasets.OxfordIIITPet(DATA / "oxford_pets", download=True)` (about 800 MB, the same files D2.1 and D2.4 use). Licence: CC BY-SA 4.0
  according to the dataset page (VERIFY, as of 2026-12, at https://www.robots.ox.ac.uk/~vgg/data/pets/).
- **Oxford Flowers 102, a subset of species.** 102 flower species, 40–258 images each (Nilsback and Zisserman, 2008).
  `torchvision.datasets.Flowers102` (about 330 MB). VERIFY the licence and the download source on the dataset page before
  using it.
- **Your own photos.** For example 4–6 kinds of objects around your home, kitchen items, plants, or anything you can
  photograph 100+ times per class. This is the most realistic option and the most work. Photograph each object in
  several sessions (different rooms, lighting, backgrounds), and record the session of every photo: you will need it
  for the split and for the per-group analysis. Do not include people's faces or anything private.
- **Another public dataset** with a clear licence, 3–10 classes, a few hundred to a few thousand images. Ask for a review
  of your data card before you build on it.

**Split rule (B1.4, applied to images).** Images of the *same subject* (the same pet, the same physical object, burst
photos of one scene, near-duplicates) must not appear in two splits, or your test score measures memory of that subject.
For your own photos, split by object or by session (a group split), not by image. For a public dataset, check for
duplicates and near-duplicates (for example, by comparing small downscaled copies) and say what you found. Use a fixed
seed, a training / validation / test split (for example 70/15/15, stratified by class), choose everything on the
validation set, and touch the test set once, at the end.

## Milestones

| Milestone | Week | Deliverable | Hours |
|---|---|---|---|
| M0 Dataset and baseline | 17 | `my-work/P5/DATA_CARD.md` (source, licence, classes and counts per split, how you split, leakage risks and what you did about them), `my-work/P5/m0_baseline.py` (loads the data, makes the split, reports the majority-class baseline on validation and test), a grid of 4 sample images per class saved to `figures/samples.png` | 1 |
| Due: the full project | 18 | `train.py`, `README.md` report, `MODEL_CARD.md`, `figures/` (below) | 3 |

D2.1 (transfer learning), D2.2 (augmentation) and D2.5 (Grad-CAM) in week 18 teach what the due milestone needs; do them
first. Ask for a review after M0 (`Review my-work/P5/DATA_CARD.md`).

## Requirements

1. **Data card and split** (M0). Everything listed for M0 above. The split is reproducible (a seed and a saved list of
   file names per split), and the card says how you prevented the same subject from appearing in two splits.
2. **Baselines.** (a) The majority-class baseline on the test set. (b) A frozen-feature baseline (D2.1): a pretrained
   backbone's embeddings, extracted once with the backbone in `eval()` mode, with logistic regression (B2.1) or a single
   linear layer trained on top.
3. **Fine-tuning.** Fine-tune a pretrained torchvision CNN (`resnet18` is the default; `mobilenet_v3_large` or `efficientnet_b0` if you want a
   lighter one, D1.4) with the weights' own preprocessing: resize, crop and the ImageNet mean and standard deviation
   (VERIFY (as of 2026-12) with `weights.transforms()`). Use a new head for your classes, a lower learning rate for the
   backbone than for the head, and a schedule (C3.2). Report validation accuracy against epochs.
4. **Augmentation ablation.** At least three settings: none; basic (random resized crop, horizontal flip if it is valid for
   your classes, mild colour jitter); basic + Mixup or CutMix (D2.2). Augmentation on the training set only. With a GPU
   session, run 3 seeds per setting and report mean ± standard deviation; on CPU only, run 1 seed per setting and say
   so. Do not pick the best single run.
5. **Test-set evaluation, once.** The chosen model (chosen on validation) on the test set: accuracy with a 95% bootstrap
   confidence interval (A6.2), next to both baselines, and macro-F1 if your classes are imbalanced (B4.1).
6. **Error analysis.** On the test set: the confusion matrix; the 10 most confident mistakes shown as images with true label,
   predicted label and probability; Grad-CAM (D2.5) on at least 4 correct and 4 wrong predictions; and per-group accuracy
   for any grouping your data allows (lighting, background, indoor/outdoor, session, image source, cat versus dog), with
   group sizes. Say what you conclude about what the model relies on.
7. **README report** (800–1,500 words): problem, data and split, baselines, the fine-tuning set-up, the ablation table,
   the test result with its CI, the error analysis with figures, and **one thing that surprised you**, with the evidence.
8. **Model card** (`MODEL_CARD.md`, `[RAI]`), following §6.10 of `course/STYLE_GUIDE.md`: intended use, out-of-scope uses, data
   (who and what is in it and missing from it), metrics with CI, metrics by group, known limitations (for example
   backgrounds or lighting not seen in training), ethical considerations.
9. **Hygiene.** No weights, checkpoints or datasets in git (`*.pt` and `data/` are already ignored). Seeds fixed; the
   command to reproduce each table is in the README. If you used Colab or Kaggle, say which GPU and how long each run took.

*Fast path:* requirements 1, 2(a), 3, 5 and 6 (confusion matrix, top mistakes and Grad-CAM on 4 + 4 images); the ablation may be
two settings with one seed; the README may be 500 words; the model card may be half a page.

## Deliverables

All in `my-work/P5/`:

- M0: `DATA_CARD.md`, `m0_baseline.py`, `figures/samples.png`, the saved split (for example `split.csv` with file name, class, split)
- Due: `train.py` (or a few scripts), `README.md`, `MODEL_CARD.md`, `figures/` with at least the learning curves, the
  ablation plot or table, the confusion matrix, the top-10 mistakes grid and the Grad-CAM grid

Ask for a review after M0 (`Review my-work/P5/DATA_CARD.md`) and at the end (`Review my-work/P5/README.md`).

## How it is graded

The full rubric with its scoring guide is in `answers/projects/P5/REFERENCE.md` (you do not open it). Criteria and
weights, out of 100:

| Criterion | Weight |
|---|---|
| Data card and split: provenance, licence, counts, leakage prevented by subject/session | 15 |
| Baselines: majority class and frozen features, on the same split | 10 |
| Fine-tuning set-up: correct preprocessing, new head, backbone learning rate, schedule, validation-based choices | 15 |
| Augmentation ablation: ≥ 3 settings, training set only, seeds and spread reported honestly | 15 |
| Test evaluation: once, with CI, against baselines | 10 |
| Error analysis: confusion matrix, top mistakes, Grad-CAM, per-group table, and a conclusion supported by them | 20 |
| README and model card | 15 |

**Pass ≥ 70%.** P5 counts towards checkpoint CP4 (end of Part F).

## Stretch goals

- Compare two backbones (for example `resnet18` and `efficientnet_b0`) on accuracy *and* CPU latency per image (D1.4).
- Collect 20–50 extra test photos under conditions your training data lacks (a new room, dim light, a phone with a
  different camera) and report the accuracy drop: a small distribution-shift test.
- Test-time augmentation (average the predictions over a flip and a few crops) and whether it helps beyond the noise.
- Remove the backgrounds using the Pet dataset's segmentation masks and check whether accuracy, or Grad-CAM, changes.

## Topics used

A6.2, B1.4, B2.1, B4.1, B4.6, C2.2, C2.3, C3.2, C4.1, C4.2, D1.1, D1.2, D1.3, D1.4, D2.1, D2.2, D2.5
