# P5 reference notes and rubric

Brief: [`projects/P5/BRIEF.md`](../../../projects/P5/BRIEF.md). These notes are for the reviewer. The reference run
[`reference_run.py`](reference_run.py) uses the brief's default set-up: 6 Oxford-IIIT Pet breeds (Abyssinian, Bengal,
Egyptian_Mau, american_bulldog, american_pit_bull_terrier, staffordshire_bull_terrier), chosen so that two groups look alike: the
spotted cats and the bull-terrier-type dogs. Labels come from the dataset's annotation lists; the official trainval and test
lists are pooled and re-split 70/15/15, stratified by breed, `random_state=0`. Images are stored at 144×144 and cropped to 128×128 (CPU
budget; the brief's GPU setting is 256/224). It computes the majority baseline, a frozen ResNet-18 + logistic regression
baseline, a fine-tuning ablation (none / basic / basic + Mixup, 1 seed, 5 epochs), and the test evaluation of the
setting chosen on validation, with a bootstrap CI, confusion matrix, per-species accuracy and the most confident mistakes.
It is not the learner's solution; it fixes what the numbers should look like.

## What a strong submission looks like

- **A data card that answers the leakage question.** Source, licence (as stated on the dataset page, marked VERIFY),
  classes and counts per split, the split seed and a saved `split.csv`. For the Pet dataset: the file names give breed and
  a number, not the individual animal, so a same-pet check needs a near-duplicate search (small downscaled grayscale copies
  compared by a distance, or perceptual hashes), with the threshold, the number of near-duplicate pairs found across
  splits and what was done with them. For own photos: a group split by object or session (`GroupShuffleSplit`, B1.4).
- **Two baselines on the same split.** Majority class (about $1/K$ for balanced classes) and frozen features + logistic regression,
  with the backbone in `eval()` mode and embeddings computed once. The frozen baseline is usually strong on Pet breeds
  (ImageNet contains many dog breeds and several cat breeds), and a strong report says so instead of hiding it.
- **A correct fine-tuning set-up.** The weights' own preprocessing (ImageNet mean and standard deviation; the resize
  and crop sizes stated), a new head of the right size, a lower learning rate for the backbone than for the head (or a
  head-only warm-up epoch), a schedule, choices made on validation, and validation accuracy against epochs.
- **An honest ablation.** Three settings, augmentation applied in the training loader only (validation and test get the
  deterministic resize + centre crop), the seeds stated, mean ± standard deviation over 3 seeds with a GPU (or 1 seed on
  CPU, said plainly), and a conclusion that respects the noise: on ~150 validation images, one image is 0.7 points, so a
  1–2-point difference between settings with one seed is not evidence.
- **One test evaluation.** The setting chosen on validation, evaluated once; accuracy with a 95% bootstrap CI next to both
  baselines; macro-F1 if the classes are imbalanced.
- **Error analysis that reaches a conclusion.** The confusion matrix shows where errors concentrate (in the default
  breeds: within the bull-terrier group, and between Bengal and Egyptian Mau); the top mistakes are shown as images and
  are partly explained (a puppy, an unusual angle, two animals, a plausible label error); Grad-CAM on correct and wrong
  examples says whether the model looks at the animal or the background; per-group accuracy (species, and if possible
  indoor/outdoor or image size) with group sizes and the caveat that small groups have wide intervals.
- **A README with a real surprise.** For example: "the frozen baseline was within 2 points of fine-tuning", "Mixup
  lowered validation accuracy in 5 epochs", or "most errors were between two terrier breeds that the dataset's own
  documentation says are hard to tell apart" — each with the numbers that show it.
- **A model card that does not oversell.** Intended use (a demo classifier for these breeds; not a pedigree or
  veterinary tool); out of scope (other breeds, mixed breeds: it will confidently assign one of six labels); data limits
  (web photos of pets, mostly well-lit and centred); metrics with CI and by group.

## Reference approach and expected numbers

**Not yet run.** `reference_run.py` needs the Oxford-IIIT Pet images (about 800 MB, `data/oxford_pets/`), which had not finished
downloading when week 17 was generated. The manifest keeps `P5-reference` as `todo` until the script has run and its real
output is pasted here. No numbers are given until then; do not estimate them for a review.

What to check once the numbers exist: the majority baseline near $1/6 \approx 0.17$ (the breeds have about 200 images each); the frozen
baseline well above it; fine-tuning at or above the frozen baseline; the confusion concentrated in the two look-alike groups.

## Rubric

| Criterion | Weight | Full marks | Partial | Zero |
|---|---|---|---|---|
| Data card and split | 15 | Source, licence (VERIFY), counts per class and split, seed and saved split file; leakage risk named and a near-duplicate or group check done, with its result | Card present but the leakage check is missing or only asserted; split not saved | No card, or a random split of own photos that mixes sessions |
| Baselines | 10 | Majority and frozen-feature baselines on the same split; backbone in `eval()` mode for embeddings | One baseline, or the frozen one with the backbone in train mode (BatchNorm statistics drift) | None |
| Fine-tuning set-up | 15 | Weights' preprocessing; new head; lower backbone LR or head warm-up; schedule; validation curve; choices made on validation | One of these missing or unjustified | Trained from scratch, or tuned on the test set |
| Augmentation ablation | 15 | ≥ 3 settings; training set only; seeds stated; mean ± std (GPU) or one seed stated as such; conclusion within the noise | Fewer settings, or a winner declared from a difference smaller than the noise | Augmentation applied to validation/test, or best single run reported as the result |
| Test evaluation | 10 | Once, for the validation-chosen model; bootstrap CI; next to both baselines; macro-F1 if imbalanced | No CI, or baselines on a different split | Test used for choices, or not reported |
| Error analysis | 20 | Confusion matrix, top-10 confident mistakes as images, Grad-CAM on ≥ 4 correct and ≥ 4 wrong, per-group table with sizes, and a conclusion the evidence supports | Pieces present but no conclusion, or a conclusion the figures do not support | Accuracy only |
| README and model card | 15 | 800–1,500 words with all sections and a supported surprise; model card per §6.10 with by-group metrics and limitations | Thin or generic; surprise without evidence | Missing |

Score each criterion as full (100% of its weight), partial (40–70%, the reviewer's judgement, stated in the review) or zero.
**Pass ≥ 70.** Fast path (brief): grade the required subset; the ablation may be two settings with one seed.

## Common mistakes and how to spot them in a review

- **Augmentation on validation or test.** One transform pipeline used for all splits, often via `random_split` of a dataset
  that already has its training transform attached. Look for a separate evaluation transform, and for the split being
  made on indices with two dataset objects.
- **Wrong preprocessing.** No ImageNet normalization, or images in $[0, 255]$, or channels in BGR/HWC order. The fine-tuned model still
  learns, but the frozen baseline is much worse than it should be; a frozen baseline near the majority class is the clue.
- **BatchNorm in train mode during feature extraction**, or a frozen backbone whose BN layers still update running
  statistics during fine-tuning of the head. Ask where `model.eval()` is called.
- **The same learning rate for backbone and a random head**, high enough to wreck the pretrained features in epoch 1:
  validation accuracy drops after the first epoch and recovers slowly.
- **Tuning on the test set**: several "final" test numbers in the README, or the chosen setting is the one with the best
  test accuracy. Ask for the validation table that made the choice.
- **Near-duplicates ignored.** The Pet dataset has several photos of some animals; an own-photo dataset split by image puts
  burst shots in both splits. Test accuracy close to 100% on a hard breed pair is the clue.
- **Grad-CAM on the wrong layer** (the classifier, or an early block): blobs that are uniform or pixel-noise. It should use
  the last conv stage (`layer4` for a ResNet).
- **Per-group accuracies without group sizes**, and conclusions drawn from a group of 8 images.
- **Weights, checkpoints or the dataset committed.** Not allowed; ask for removal from history.

## Production questions to ask in the review

- The app's users will upload photos of breeds you did not train on, and of mixed breeds. What does your model do with
  them, and what would you add (a rejection threshold calibrated on validation, an "other" class, an out-of-distribution
  check), and how would you measure it?
- Your training photos are mostly centred, well lit and from the web. How would you build a test set that reflects phone
  photos from users, and what accuracy drop would make you hold the release?
- How would you monitor this model after launch without labels (prediction distribution, confidence, input statistics),
  and what would trigger a retraining?
- The product needs 30 ms per image on a phone. Which of your choices change (backbone, resolution, quantization), and
  how would you re-check accuracy after each (D1.4, J2.1)?
- Grad-CAM shows the model sometimes uses the background (a lawn for dogs, a sofa for cats). What data or training change
  would you try, and how would you show it helped?
