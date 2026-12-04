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
  CPU, said plainly), and a conclusion that respects the noise: on ~177 validation images, one image is 0.6 points, so a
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

Real output (`uv run python answers/projects/P5/reference_run.py`, CPU, 1 seed; `~` lines vary by machine):

```text
== M0: data and split ==
1177 images of 6 breeds; split train 823, val 177, test 177
per breed (train/val/test): {'Abyssinian': (138, 30, 30), 'Bengal': (140, 30, 30), 'Egyptian_Mau': (133, 28, 29), 'american_bulldog': (140, 30, 30), 'american_pit_bull_terrier': (140, 30, 30), 'staffordshire_bull_terrier': (132, 29, 28)}
majority-class baseline ('american_bulldog'): val acc 0.1695, test acc 0.1695
images (1177, 3, 144, 144) uint8, cached at data/oxford_pets/p5_ref_144.pt
near-duplicate check: test images with a training image within 0.02 mean abs. difference: 0 of 177

== frozen-feature baseline ==
frozen resnet18 + logistic regression: val acc 0.7966, test acc 0.8362
~ embeddings + fit: 11.3 s

== fine-tuning: augmentation ablation ==
aug none         val acc by epoch 0.559 0.791 0.774 0.774 0.774
~ none: 117 s
aug basic        val acc by epoch 0.571 0.819 0.797 0.791 0.797
~ basic: 119 s
aug basic+mixup  val acc by epoch 0.559 0.774 0.791 0.780 0.780
~ basic+mixup: 123 s

== test set, once ==
chosen on validation: aug 'basic'; test acc 0.8701 (95% bootstrap CI 0.819-0.915, n = 177)
against: majority 0.1695, frozen features 0.8362
confusion matrix (rows true, columns predicted): ['Abyssinian', 'Bengal', 'Egyptian_Mau', 'american_bulldog', 'american_pit_bull_terrier', 'staffordshire_bull_terrier']
[[25  1  1  1  1  1]
 [ 1 28  1  0  0  0]
 [ 0  2 27  0  0  0]
 [ 0  0  0 29  0  1]
 [ 0  0  0  3 24  3]
 [ 0  1  0  1  5 21]]
species cat: n = 89, accuracy 0.8989
species dog: n = 88, accuracy 0.8409
confident mistake: staffordshire_bull_terrier_101 true staffordshire_bull_terrier -> american_pit_bull_terrier (p = 0.97)
confident mistake: Egyptian_Mau_15 true Egyptian_Mau -> Bengal (p = 0.86)
confident mistake: staffordshire_bull_terrier_86 true staffordshire_bull_terrier -> american_bulldog (p = 0.83)
confident mistake: american_pit_bull_terrier_176 true american_pit_bull_terrier -> staffordshire_bull_terrier (p = 0.80)
confident mistake: Abyssinian_50 true Abyssinian -> Egyptian_Mau (p = 0.71)

== done ==
~ elapsed: 399.1 s
```

**What these numbers say, and how to use them in a review.**

- **Majority baseline 0.17**, as expected for six nearly balanced breeds ($1/6 \approx 0.167$). A learner's number far from this means the split or the labels are off.
- **The frozen baseline is strong: 0.797 on validation, 0.836 on test.** This is the surprise a good README should report. ImageNet features already separate most of these breeds. A learner whose frozen baseline is near 0.2–0.4 almost certainly has a preprocessing bug (missing normalization, $[0, 255]$ inputs, BatchNorm in train mode).
- **The ablation does not separate the settings.** On 177 validation images, one image is 0.56 points. The final-epoch spread (none 0.774, basic 0.797, Mixup 0.780) is 4 images. With one seed that is noise, and "basic" was picked only because it was highest. All three peak at epoch 2 and then drift down a little, a hint of overfitting with 823 training images. Mixup did not help in 5 epochs, which fits the usual finding that it needs longer training to pay off. A submission that declares a winner from these gaps loses the ablation's "within the noise" marks.
- **Fine-tuning versus the frozen baseline on test: 0.870 against 0.836.** That is 6 images. The 95% CI of the fine-tuned model (0.819–0.915) contains the frozen baseline's number. The honest reading is "at least as good, probably a little better, not shown at this sample size". On validation the two are equal (0.797 and 0.797). Test is higher than validation for both models, which is sampling noise in 177 images, not a property of the test set.
- **Errors concentrate where the brief predicted.** Of 23 test errors, 13 are between the three dog breeds, 8 of them american pit bull terrier ↔ staffordshire bull terrier. 6 are between the three cats; Bengal and Egyptian Mau account for 3 of these, and the other 3 involve Abyssinian. Only 4 cross species, and 3 of those are Abyssinians predicted as dogs, worth showing as images (one guess: unusual pose or crop; check, don't assume). Dogs are harder than cats (0.84 against 0.90, about 88 images each, CIs overlap). The most confident mistake (p = 0.97) is a staffordshire called a pit bull. A strong error analysis notes that this pair is hard even for people, and that some labels may be debatable.
- **Near-duplicate check found 0 of 177** at a mean absolute difference of 0.02 on 144-px images. This is a cheap check that catches exact and resized copies. It will not catch two different photos of the same animal, so a learner should state that limit rather than claim "no leakage".

What not to hold the learner to: the exact numbers. With a different split seed, resolution or schedule, expect differences of several points. Check the pattern instead: a majority baseline near 0.17, a frozen baseline around 0.8, fine-tuning at or a little above it, ablation differences within a few images, and confusion inside the two look-alike groups.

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
