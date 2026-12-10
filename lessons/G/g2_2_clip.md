# G2.2 CLIP: contrastive image–text training and zero-shot classification

**Core** · Part G, week G2 (course week 31) · ~2.5 h · Lab: [`labs/G/g2_2_clip.py`](../../labs/G/g2_2_clip.py)

## Why it matters

Most image classifiers can only output the labels they were trained on. **CLIP** (Radford et al., 2021) learns from
image–caption pairs instead, and ends up with an image encoder and a text encoder that map into *one* vector space, where
a photo of a dog and the sentence "a photo of a dog" land close together. That one property gives you, with no training,
a classifier for any set of labels you can write down (**zero-shot classification**), text-to-image search, image
deduplication, and the image encoder that vision-language models (G2.3) and text-to-image generators (G2.4) build on. In
production, CLIP-style embeddings are how you add image search to the pgvector RAG system you built in I2.2, how you
pre-label data, and how you filter large image collections. You need to know the loss that makes this work, what the
temperature does, why the wording of a prompt changes accuracy, and where these embeddings fail.

## Prerequisite check

- Can you compute softmax cross-entropy for one example from logits, stably? If not, revisit
  [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Can you say what cosine similarity is and why you L2-normalize before a dot product? If not, revisit
  [A1.5](../A/a1_5_vectors.md).
- Do you remember negative sampling in word2vec, where a true pair is scored against random wrong pairs? If not, revisit
  [E1.3](../E/e1_3_word2vec.md).
- Can you explain recall@k for a retrieval system? If not, revisit [I2.4](../I/i2_4_rag_evals.md).
- Do you know what a ViT's class-token output is? If not, revisit [G2.1](g2_1_vision_transformers.md).

## Intuition

**Matching, not labelling.** Imagine a batch of 32,768 images from the web, each with the caption someone wrote next to
it. CLIP is not asked "what is in this image?". It is asked a multiple-choice question: "which of these 32,768 captions
belongs to this image?", and the reverse, "which of these 32,768 images belongs to this caption?". To answer, it embeds
every image with an image encoder and every caption with a text encoder, scores every image against every caption with
a dot product, and is trained so that the true pairs score highest. Nobody labels anything; the web's captions are the
supervision. The original CLIP was trained this way on 400 million pairs.

**Why it generalizes.** To pick the right caption out of thousands, the model must learn what captions *say*: objects,
breeds, scenes, styles, text visible in the image. Since the captions describe the world in open vocabulary, the image
embedding ends up encoding whatever people write about images, which is a lot more than 1,000 ImageNet classes.

**Zero-shot classification falls out.** To classify an image into cat / dog / car, write one caption per class ("a photo
of a cat.", "a photo of a dog.", "a photo of a car."), embed the three captions, and pick the caption closest to the
image embedding. The class names *are* the classifier's weights. Change the label set and you change the classifier,
with no training at all. The wording matters, because the text encoder learned from real captions: "a photo of a dog."
looks like a caption; "dog" alone does not.

> **Bridge:** this is the embedding search you built on pgvector in I2.2, except the query and the documents come from
> different modalities and meet in one vector space: you can query images with text, or text with images, with the same
> `ORDER BY embedding <=> $1 LIMIT k`. **Where it breaks:** CLIP's text encoder was trained on short captions, so it
> behaves much like a bag of words. Long or compositional queries ("a red cube on a blue sphere" against "a blue cube on
> a red sphere") retrieve poorly, and word order or negation ("a street with no cars") is often ignored (Yuksekgonul et
> al., 2023). A text-embedding model built for retrieval does not have that limit to the same degree.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $B$ | batch size: number of image–caption pairs | int |
| $f(\cdot)$, $g(\cdot)$ | image encoder and text encoder, each followed by a linear projection to the shared space | — |
| $\mathbf{I}$ | L2-normalized image embeddings, row $i$ for image $i$ | `(B, d_e)` |
| $\mathbf{T}$ | L2-normalized text embeddings, row $i$ for the caption of image $i$ | `(B, d_e)` |
| $d_e$ | width of the shared embedding space (512 for CLIP ViT-B/32, 64 in the lab's tiny CLIP) | int |
| $\tau$ | the temperature; CLIP learns $s = 1/\tau$ (`logit_scale`) | scalar |
| $\mathbf{S}$ | logit matrix, $S_{ij}$ = scaled similarity of image $i$ and caption $j$ | `(B, B)` |
| $K$ | number of classes in zero-shot classification | int |

**Normalize, then compare.** $\mathbf{I}_i = f(\text{image}_i)/\lVert f(\text{image}_i)\rVert_2$ and $\mathbf{T}_j = g(\text{caption}_j)/\lVert g(\text{caption}_j)\rVert_2$.
For unit vectors the dot product is the cosine similarity (A1.5), between −1 and 1.

**The logit matrix.** $\mathbf{S} = \mathbf{I}\,\mathbf{T}^\top / \tau$, shape `(B, B)`. Row $i$ scores image $i$ against every caption in the batch;
column $j$ scores caption $j$ against every image. The correct pairs are on the diagonal, $S_{ii}$; every off-diagonal entry
is a wrong pair, a "negative" (the E1.3 idea, but with the negatives taken free from the rest of the batch).

**The symmetric loss.** Each row is a $B$-way classification problem whose correct answer is the diagonal entry, so it
gets a softmax cross-entropy (C1.4); so does each column:

$$\mathcal{L}_{\text{i→t}} = \frac{1}{B}\sum_{i=1}^{B}\Big(-S_{ii} + \log\sum_{j=1}^{B} e^{S_{ij}}\Big), \qquad
\mathcal{L}_{\text{t→i}} = \frac{1}{B}\sum_{j=1}^{B}\Big(-S_{jj} + \log\sum_{i=1}^{B} e^{S_{ij}}\Big),$$

$$\mathcal{L}_{\text{CLIP}} = \tfrac12\big(\mathcal{L}_{\text{i→t}} + \mathcal{L}_{\text{t→i}}\big).$$

The first sum runs along a row (all captions for one image), the second down a column (all images for one caption). In
code it is two calls to `F.cross_entropy` with targets `arange(B)`, on `S` and on `S.T`. This family of losses is often
called **InfoNCE**. A model that has learned nothing gives every entry the same logit, so each softmax is uniform and the
loss is $\log B$: that is the chance level to compare against.

**Why the batch is huge.** Every other item in the batch is a negative. More negatives make the multiple-choice question
harder and the gradient more informative, which is why CLIP used $B = 32{,}768$, spread over many GPUs (C4.4's all-gather
collects the embeddings so every device can score every pair).

**What the temperature does.** Cosine similarities live in $[-1, 1]$. A softmax over values that close together is nearly
uniform, so dividing by a small $\tau$ stretches them: with $\tau = 0.01$ a cosine gap of 0.1 becomes a logit gap of 10. Too
large a $\tau$ and the loss cannot get low however well the embeddings are arranged; too small and the gradients
concentrate on the single hardest negative and training becomes unstable. CLIP makes $s = 1/\tau$ a learned parameter,
initialized to $1/0.07 \approx 14.3$ and capped at 100. It is a **learned temperature**: one scalar that sets how sharp the
model's choices are.

**False negatives.** The loss treats every off-diagonal pair as wrong. If two images in a batch are both "a photo of a
dog", the dog caption of one is marked wrong for the other. On web-scale data with diverse captions this is rare and
mostly harmless noise; on a small dataset with few distinct captions it sets a floor on the loss (the lab shows it).

**Zero-shot classification.** For $K$ classes, write a prompt per class, embed and normalize them into $\mathbf{T}_{\text{cls}}$ of
shape `(K, d_e)`. For a normalized image embedding $\mathbf{i}$ of shape `(d_e,)`:

$$\hat{y} = \arg\max_{k}\ \mathbf{i}^\top\mathbf{T}_{\text{cls},k}, \qquad p(k \mid \text{image}) = \operatorname{softmax}_k\big(\mathbf{i}^\top\mathbf{T}_{\text{cls},k}/\tau\big).$$

The class prompts play the role of the weight matrix of a linear classifier, written in English instead of learned.
**Prompt ensembling** averages the normalized embeddings of several prompts per class ("a photo of a {c}.", "a blurry
photo of a {c}.", …), then renormalizes: a smoother, more robust class vector.

**Linear probe versus zero-shot.** A linear probe (G2.1) trains a logistic regression on the frozen image embeddings
using labelled examples. Zero-shot uses no labelled examples but is limited to what the prompts can express. Comparing
the two tells you how many labels the prompt is "worth".

## Worked example by hand

**A batch of 3, in 2-D, with $\tau = 0.5$.** The embeddings are already unit length:
$\mathbf{I} = \big((1, 0),\ (0, 1),\ (0.6, 0.8)\big)$ and $\mathbf{T} = \big((1, 0),\ (0, 1),\ (0.8, 0.6)\big)$.

*Cosine similarities* $\mathbf{I}\mathbf{T}^\top$ (row = image, column = caption):

$$\begin{pmatrix} 1 & 0 & 0.8 \\ 0 & 1 & 0.6 \\ 0.6 & 0.8 & 0.96 \end{pmatrix}$$

For example, image 3 against caption 3: $0.6 \times 0.8 + 0.8 \times 0.6 = 0.96$. *Logits*, dividing by $\tau = 0.5$ (doubling):

$$\mathbf{S} = \begin{pmatrix} 2 & 0 & 1.6 \\ 0 & 2 & 1.2 \\ 1.2 & 1.6 & 1.92 \end{pmatrix}$$

*Row 1* (image 1 against all captions): $e^{2} + e^{0} + e^{1.6} = 7.389 + 1 + 4.953 = 13.342$, so the cross-entropy is
$\log 13.342 - 2 = 2.5909 - 2 = 0.5909$. *Row 2*: $\log(1 + 7.389 + 3.320) - 2 = \log 11.709 - 2 = 0.4604$. *Row 3*:
$\log(3.320 + 4.953 + 6.821) - 1.92 = \log 15.094 - 1.92 = 0.7943$. Mean over rows: $(0.5909 + 0.4604 + 0.7943)/3 = 0.6152$.

*Columns*: column 1 is $(2, 0, 1.2)$, so $\log(7.389 + 1 + 3.320) - 2 = 0.4604$; column 2 is $(0, 2, 1.6)$: $0.5909$; column 3 is
$(1.6, 1.2, 1.92)$: $\log(4.953 + 3.320 + 6.821) - 1.92 = 0.7943$. Mean 0.6152 (the same here only because this example is
symmetric). $\mathcal{L}_{\text{CLIP}} = 0.6152$, well below chance, $\log 3 = 1.0986$.

**Row 3 is the hard one.** Image 3 is fairly close to caption 2 (cosine 0.8) as well as its own (0.96), so its loss is
highest. Row 3 is also a **zero-shot classification by hand**: read the three captions as three class prompts, and
image 3 is assigned to class 3 because 0.96 is the largest cosine. How confident it is depends on $\tau$:

```text
== worked example by hand ==
cosine similarities I T^T:
 1.00  0.00  0.80
 0.00  1.00  0.60
 0.60  0.80  0.96
logits (divided by tau = 0.5):
 2.00  0.00  1.60
 0.00  2.00  1.20
 1.20  1.60  1.92
row (image -> text) cross-entropies [0.5909, 0.4604, 0.7943], mean 0.6152
column (text -> image) cross-entropies [0.4604, 0.5909, 0.7943], mean 0.6152
CLIP loss = (row mean + column mean) / 2 = 0.6152; chance level log B = log 3 = 1.0986
```

## Key plot

![Left: a 20 by 20 heat map of cosine similarities between 20 MNIST test images (2 per digit, rows) and 20 captions 'a handwritten <digit>' (2 per digit, columns) from the tiny CLIP; bright 2 by 2 blocks run down the diagonal, off-diagonal entries are dark to mid. Right: CIFAR-10 test accuracy of pretrained CLIP ViT-B/32 against labelled images per class on a log axis; a solid line with circles for a linear probe rises from 0.69 at 1 image per class to 0.93 at about 50; three horizontal orange lines for zero-shot (bare class name 0.885, 'a photo of a {}.' 0.894, ensemble 0.906) sit near the top](img/g2_2_similarity_zero_shot.png)

Left: the tiny CLIP trained in 30 seconds on the CPU has learned one shared space; images and captions of the same digit
match, which is all zero-shot classification needs. Right: for pretrained CLIP on CIFAR-10, a single English prompt per
class is worth about 16 labelled images per class to a linear probe on the same features.

## From scratch in NumPy

The loss is a dozen lines: normalize, form `S`, and take a stable log-sum-exp (C1.4) along rows and along columns:

```python
def clip_loss(I, T, tau):
    S = l2_normalize(I) @ l2_normalize(T).T / tau            # (B, B)
    diag = np.diag(S)
    i2t = np.mean(logsumexp(S, axis=1) - diag)               # cross-entropy of every row
    t2i = np.mean(logsumexp(S, axis=0) - diag)               # cross-entropy of every column
    return (i2t + t2i) / 2
```

It matches PyTorch's `F.cross_entropy` on rows and on `S.T` to 10 digits, and the temperature experiment shows the
softmax over image 3's row (its probabilities over the three captions) at four temperatures:

```text
== the loss from scratch versus PyTorch, and the temperature ==
random batch of 8, tau 0.07: NumPy 4.399150, PyTorch cross_entropy on rows and columns 4.399150: OK
tau =  1.0: softmax over image 3's row [0.2736, 0.3342, 0.3922]  (correct text gets 0.3922)
tau =  0.5: softmax over image 3's row [0.22, 0.3281, 0.4519]  (correct text gets 0.4519)
tau = 0.07: softmax over image 3's row [0.0053, 0.0918, 0.9029]  (correct text gets 0.9029)
tau = 0.01: softmax over image 3's row [0.0, 0.0, 1.0]  (correct text gets 1.0000)
```

The embeddings are the same in every row; only $\tau$ changes. At $\tau = 1$ the model is "unsure" (39% on the right caption)
even though the right caption is the closest; at CLIP's initial 0.07 it is 90% sure; at 0.01, certain. Note also the
random batch of 8: a loss of 4.40 is *above* chance ($\log 8 = 2.08$), because random embeddings at $\tau = 0.07$ produce large,
confidently wrong logits. A small $\tau$ punishes wrong answers hard.

## With PyTorch and Hugging Face

**A tiny CLIP, trained on the CPU.** 20,000 MNIST digits, each paired at every step with a caption drawn from five
templates ("a handwritten seven", "the digit seven", "a photo of the number seven", "the number 7", "an image of a
seven"). The image encoder is a small CNN; the text encoder averages learned word embeddings and passes them through an
MLP (a bag of words, which is enough for these captions, and cheaper than F1's transformer blocks); both project to a
64-dimensional shared space, with CLIP's learned temperature:

```python
logits = self.logit_scale.exp().clamp(max=100) * self.encode_image(x) @ self.encode_text(ids).T   # (B, B)
target = torch.arange(len(x))
loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
```

Zero-shot classification then uses captions that never appeared whole in training (each word did):

```text
== a tiny CLIP trained on the CPU ==
parameters 447,105; loss by epoch 4.287 3.390 3.344 3.317 (chance log 256 = 5.545); learned 1/tau 14.2
zero-shot on 2,000 MNIST test images, prompt bare word ('seven')                     : accuracy 0.9810
zero-shot on 2,000 MNIST test images, prompt new template ('a photo of a seven')     : accuracy 0.9795
zero-shot on 2,000 MNIST test images, prompt new word order ('the digit 7')          : accuracy 0.9720
zero-shot on 2,000 MNIST test images, prompt ensemble of the three                   : accuracy 0.9815
```

- **Zero-shot works, on prompts it never saw:** 97–98% from the caption alone, with no classification head. The model
  learned that "seven" and "7" both mean the shape it sees; "the digit 7" never occurred in training (only "the number
  7" did), and it still scores 97%.
- **The loss stops at 3.32, not near 0, and that is the false-negative floor.** A batch of 256 drawn from 10 digits holds
  about 25.6 images of each digit, all with captions meaning the same thing. The best the model can do is give all of
  them the same high score; then the softmax puts about $1/25.6$ on the "correct" one, and the cross-entropy is about
  $\log 25.6 = 3.24$. The loss is near that floor: training succeeded, and the loss cannot show it. On real data with
  diverse captions this floor is near 0.
- **The temperature barely moved** (14.2 from an initial 14.3) in this short run; in long CLIP runs it climbs to the cap of 100.

**Pretrained CLIP, checked against our loss.** `openai/clip-vit-base-patch32` (VERIFY (as of 2026-12) the checkpoint and
its licence) has a ViT-B/32 image tower and a 12-layer text transformer. The lab feeds 8 CIFAR-10 images with captions
"a photo of a <class>." through `CLIPModel(..., return_loss=True)` and recomputes the loss and logits with the NumPy
function, using the model's own embeddings and temperature:

```text
== pretrained CLIP: our loss versus the library's ==
openai/clip-vit-base-patch32: parameters 151,277,313; image tower 87,456,000, text tower 63,165,952; shared space 512-d; learned 1/tau = 100.00
source: torchvision.datasets.CIFAR10 -> data/cifar10; classes ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
8 CIFAR-10 images with captions 'a photo of a <class>.': NumPy loss 1.5141, CLIPModel loss 1.5141; logits match logits_per_image: OK
note: some of the 8 captions repeat a class, so the 'wrong' column for a duplicate is really right
```

The trained temperature sits at the cap: $1/\tau = 100$, $\tau = 0.01$. The loss of 1.51 is high for a model this good
because of the duplicate captions in the batch, the same false-negative effect as in the tiny CLIP.

**Zero-shot on CIFAR-10,** 1,000 test images (upscaled from 32×32 by the processor), three ways of writing the class
prompts:

```text
== pretrained CLIP: zero-shot classification on CIFAR-10 ==
zero-shot, bare class name       : accuracy 0.8850
zero-shot, 'a photo of a {}.'    : accuracy 0.8940
zero-shot, ensemble of 6 prompts : accuracy 0.9060
largest confusions ('a photo of a {}.'): frog -> cat: 12; deer -> horse: 12; frog -> dog: 8
```

89–91% on ten classes the model was never trained to classify, from one line of English each. "a photo of a {}." beats
the bare word by about a point, and an ensemble of six prompts (written for small, blurry, pixelated photos, which
describes CIFAR's 32×32 images) adds another point. With 1,000 test images the standard error is about 1 point (B4.2),
so these prompt differences are suggestive, not proven; the CLIP paper reports the same direction on many datasets.
The errors are between similar animals (deer and horse, frog and cat), more so on tiny, upscaled images.

**Linear probe versus zero-shot,** on the same 512-dimensional image embeddings, with $n$ labelled training images per class:

```text
== pretrained CLIP: linear probe versus zero-shot ==
linear probe on CLIP image embeddings, 1 per class             : test accuracy 0.6900
linear probe on CLIP image embeddings, 4 per class             : test accuracy 0.8520
linear probe on CLIP image embeddings, 16 per class            : test accuracy 0.8950
linear probe on CLIP image embeddings, all 500 (~50 per class) : test accuracy 0.9270
```

- **One prompt is worth about 16 labelled images per class here.** With 1 or 4 labelled images per class the probe is
  *worse* than zero-shot (69% and 85% against 89%); at 16 per class it ties (89.5%); at about 50 per class it wins (93%).
  The probe and zero-shot use the same frozen image embeddings; they differ only in how each class's direction is
  chosen: from a few noisy examples, or from the text encoder, which has seen the word "truck" next to millions of
  images. With one example per class the probe cannot know which of the 512 dimensions matter.
- **Once you have labels, use them.** Even 50 per class beat the best prompt ensemble by 2 points. The practical recipe:
  zero-shot to start and to pre-label, a probe as soon as people have checked a few dozen labels per class.

**Text-to-image retrieval.** Each class prompt is a query over the 1,000 images; an image is relevant if it has that
class. Precision@k is the share of the top $k$ that is relevant; recall@k the share of all relevant images found in the
top $k$ (I2.4):

```text
== pretrained CLIP: text-to-image retrieval ==
k =  10: precision@k 0.9600, recall@k 0.0964 (each query has 88-110 relevant images)
k =  50: precision@k 0.9600, recall@k 0.4819 (each query has 88-110 relevant images)
k = 100: precision@k 0.8270, recall@k 0.8288 (each query has 88-110 relevant images)
```

Precision@10 of 0.96 means that, of the first ten images returned for "a photo of a truck.", 9.6 on average are trucks:
a good first page. Recall@10 is only 0.096, and that is not a failure: each query has about 100 relevant images, so ten
results can find at most a tenth of them. Which number matters depends on the product. A search page is judged by
precision at the first screenful; "find every photo of this product" (deduplication, takedowns, moderation) is judged by
recall at large $k$, here 0.83 at $k = 100$. Always report both, with $k$, and the number of relevant items per query.

## In practice

- **When to use it:** zero-shot CLIP for a quick classifier when you have no labels, for pre-labelling data to be
  checked by people, for text-to-image and image-to-image search, near-duplicate detection, and content filtering.
  Prefer a linear probe or fine-tuning once you have even a few dozen labels per class and need the accuracy. Newer
  image–text models (SigLIP, which replaces the softmax over the batch with a sigmoid per pair, Zhai et al., 2023;
  OpenCLIP models trained on public data) often beat the original checkpoints: VERIFY (as of 2026-12) current options
  and licences.
- **Failure modes:**
  - *Prompt wording and label names.* "crane" (bird or machine?), "mouse", "Apple". Symptom: one class with very low
    recall. Fix the class names, add context to the prompt ("a photo of a crane, a type of bird."), ensemble prompts.
  - *Compositional and negated queries.* "a dog on the left of a cat", "no people". Symptom: retrieval ignores the
    relation. CLIP's text side is close to a bag of words; re-rank with a vision-language model (G2.3) when relations
    matter.
  - *Domain shift.* Medical scans, satellite tiles, industrial parts, documents: zero-shot accuracy can be near chance.
    Symptom: a probe with a few labels is far better than zero-shot. Fine-tune or use a domain model.
  - *Text in the image.* CLIP reads text, so a handwritten label "iPod" on an apple can flip the prediction (the "typographic
    attack" described in OpenAI's analysis of CLIP, VERIFY). Do not use CLIP alone where an adversary controls the image.
  - *Bias.* Trained on web captions, CLIP associates people and occupations, races and crime labels in ways the CLIP
    paper itself documents. Never use zero-shot CLIP labels for decisions about people without a fairness audit (B4.6).
  - *Comparing embeddings from different checkpoints.* Embeddings from two CLIP models are not comparable; re-embed the
    whole collection when you change the model, and store the model id next to every vector.
- **Defaults that work:** L2-normalize everything; store normalized vectors and use cosine or inner-product distance in
  pgvector (I2.2); start with the template "a photo of a {}." and an ensemble when accuracy matters; probe with logistic
  regression on normalized embeddings; for fine-tuning, a small learning rate and a lot of care (it can destroy the
  zero-shot ability, which a probe never does).

## Exercises

Save your work to `my-work/G/g2_2_clip.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A batch of 2 pairs has unit embeddings $\mathbf{I} = ((1, 0), (0.8, 0.6))$ and $\mathbf{T} = ((0.6, 0.8), (1, 0))$, with
   $\tau = 0.5$. Compute $\mathbf{S}$, both row cross-entropies, both column cross-entropies and $\mathcal{L}_{\text{CLIP}}$. Is the model doing
   better or worse than chance, and why? (b) An image embedding is $\mathbf{i} = (0.6, 0.8)$ and three class prompts embed to
   cat $(0.8, 0.6)$, dog $(0.28, 0.96)$, car $(-0.6, 0.8)$. Give the zero-shot prediction and the class probabilities at
   $\tau = 0.1$. (c) A batch of 1,024 is drawn from a dataset with 4 equally common, identically captioned classes. What
   is the lowest loss you should expect, and why?
2. **Code:** Using the lab's tiny CLIP, (a) train it with the temperature fixed at $\tau \in \{1, 0.1, 0.01\}$ (freeze
   `logit_scale`) and with the learned temperature, and report the final loss and the zero-shot accuracy for each;
   (b) remove the false negatives: mask out the off-diagonal entries whose image has the *same digit* as the row's image
   (set their logits to $-\infty$ before the cross-entropy). What happens to the loss floor and to zero-shot accuracy?
   Explain both.
3. **Think:** You are adding "search photos by description" to a marketplace with 2 million product photos, using a CLIP
   model and the pgvector setup from I2.2. What do you embed and store, how do you build a golden set and measure
   recall@k before launch, which queries do you expect to fail and how will you find out, and when would you fine-tune
   instead of prompting?

## Takeaways

1. CLIP trains an image encoder and a text encoder so that, in a shared space, each image is closest to its own caption
   among all captions in the batch, and vice versa.
2. The loss is the mean of two cross-entropies over the `(B, B)` matrix $\mathbf{I}\mathbf{T}^\top/\tau$, one along rows and one along
   columns, with the diagonal as the target; chance is $\log B$, and duplicate captions in a batch (false negatives) set a
   floor above zero.
3. The learned temperature $\tau$ sharpens the softmax over cosine similarities; CLIP's ends at the cap, $\tau = 0.01$.
4. Zero-shot classification embeds one prompt per class and picks the nearest; prompt wording and ensembling move
   accuracy by points, and a linear probe on the same features wins once you have a modest number of labels.
5. CLIP embeddings power cross-modal search, but they are bag-of-words-like on the text side, sensitive to domain shift
   and to text in images, and carry the biases of web captions.

**What builds on this:** [G2.3](g2_3_vision_language_models.md) (CLIP-style encoders feed images into LLMs);
[G2.4](g2_4_latent_diffusion_guidance.md) (a CLIP text encoder conditions latent diffusion); I2 (image search in a RAG
system); P10 (zero-shot bonus); L2.2 (multimodal system design).

**References:** A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML 2021,
arXiv:2103.00020 (VERIFY link). A. van den Oord, Y. Li, O. Vinyals, "Representation Learning with Contrastive Predictive
Coding" (InfoNCE), 2018, arXiv:1807.03748 (VERIFY link). X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer, "Sigmoid Loss for
Language Image Pre-Training" (SigLIP), ICCV 2023, arXiv:2303.15343 (VERIFY link). M. Yuksekgonul et al., "When and why
vision-language models behave like bags-of-words, and what to do about it?", ICLR 2023, arXiv:2210.01936 (VERIFY link).
Hugging Face `transformers` documentation for `CLIPModel` (VERIFY (as of 2026-12) the API).
