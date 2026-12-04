# Answer key: D1.4 Efficient architectures: depthwise separable convolutions (MobileNet, EfficientNet)

Lesson: [`lessons/D/d1_4_efficient_architectures.md`](../../../lessons/D/d1_4_efficient_architectures.md)

## Exercise 1 (by hand)

**Solution (a).** $M = 28 \times 28 = 784$ positions.

- Standard: weights $256 \times 128 \times 25 = 819{,}200$; MACs $819{,}200 \times 784 = 642{,}252{,}800$.
- Depthwise: $128 \times 25 = 3{,}200$; pointwise: $256 \times 128 = 32{,}768$; separable total $35{,}968$ weights, $35{,}968 \times 784 = 28{,}198{,}912$ MACs.
- Ratio $35{,}968/819{,}200 = 0.0439 = 1/256 + 1/25 = 0.0039 + 0.04$: **22.8× cheaper**. With $k = 5$ the $1/k^2$ term is smaller, so the saving is bigger
  than for 3×3 kernels.

**(b)** Each output channel sees $128/4 = 32$ input channels: weight shape `(256, 32, 5, 5)`, weights $256 \times 32 \times 25 = 204{,}800$ (a quarter of the standard),
MACs $204{,}800 \times 784 = 160{,}563{,}200$.

**(c)** Inverted residual, $C = 32$, $t = 6$ (192 wide): expand $32 \times 192 = 6{,}144$; depthwise $192 \times 9 = 1{,}728$; project $192 \times 32 = 6{,}144$; total
$tC(2C + k^2) = 192 \times 73 = 14{,}016$ weights, $14{,}016 \times 1{,}024 = 14{,}352{,}384$ MACs at 32×32. BasicBlock: $2 \times 32 \times 32 \times 9 = 18{,}432$ weights, $18{,}874{,}368$ MACs. The inverted
residual is 24% cheaper in both, but its intermediate tensors are 192 channels wide: two of $192 \times 32 \times 32 = 196{,}608$ values per
image, against one of $32{,}768$ in the BasicBlock. During training those are saved for the backward pass (C4.1), so the
inverted residual needs about 12× the intermediate activation memory, even though its inputs and outputs are narrow.
(At inference the expanded tensor can be computed and consumed piece by piece, which is the MobileNetV2 paper's point
about memory; a plain PyTorch forward pass does not do that.)

```text
== check of exercise 1 ==
(a) standard: weights 819,200, MACs 642,252,800
(a) separable: weights 3,200 + 32,768 = 35,968, MACs 28,198,912; ratio 0.04391 (1/256 + 1/25 = 0.04391), 22.8x cheaper
(b) groups=4: weight shape (256, 32, 5, 5), weights 204,800, MACs 160,563,200
(c) inverted residual t=6  weights 14,016  MACs at 32x32 14,352,384  intermediate activations per image [196608, 196608]
(c) BasicBlock 32          weights 18,432  MACs at 32x32 18,874,368  intermediate activations per image [32768]
```

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Standard and separable weights and MACs | 2 |
| (a) Ratio from the formula, matching the counts | 1 |
| (b) Weights, MACs and the `(256, 32, 5, 5)` shape | 2 |
| (c) Both weight counts and MACs | 3 |
| (c) Activation memory: the expanded 192-channel tensors dominate | 2 |

**Likely mistakes:**

- Depthwise weights as $C_{\text{in}} \times C_{\text{out}} \times k^2$ (that is the standard conv), or $C_{\text{out}} \times k^2$ (the depthwise conv has $C_{\text{in}}$ outputs).
- Forgetting to multiply by the 784 positions for MACs, or multiplying the parameter count of the *whole* network by one layer's positions.
- For groups, dividing $C_{\text{out}}$ by the groups as well: the weight shape is `(C_out, C_in/g, k, k)`.
- Concluding that the inverted residual is "smaller in every way": it has fewer weights and MACs but much larger
  activations.

## Exercise 2 (code)

**Solution:** [`d1_4_efficient_architectures_ex2.py`](d1_4_efficient_architectures_ex2.py). (a) A grouped convolution is `groups` independent
convolutions: group $g$ takes input channels $g \cdot C_{\text{in}}/g$ to $(g+1)C_{\text{in}}/g - 1$ and the matching slice of output channels, and the outputs are
concatenated along the channel axis:

```python
outs = [conv2d_im2col(X[:, g*gi:(g+1)*gi], W[g*go:(g+1)*go], stride, padding) for g in range(groups)]
return np.concatenate(outs, axis=1)
```

(b) A forward hook per `Conv2d` computes MACs as `out.numel() × (C_in/groups) × k²`, and bytes as $4 \times$ (input elements + weights + output elements).

```text
== 2(a) grouped convolution from scratch ==
groups=1: W (16, 8, 3, 3) -> Y (2, 16, 7, 6) matches F.conv2d: OK
groups=2: W (16, 4, 3, 3) -> Y (2, 16, 7, 6) matches F.conv2d: OK
groups=4: W (16, 2, 3, 3) -> Y (2, 16, 7, 6) matches F.conv2d: OK
groups=8: W (16, 1, 3, 3) -> Y (2, 16, 7, 6) matches F.conv2d: OK

== 2(b) multiply-adds, bytes and arithmetic intensity per conv ==
C= 32 64x64 standard  3x3 32->32         MACs   301.99 M  bytes   8.43 MB  intensity   35.8 MAC/B
C= 32 64x64 separable depthwise 32->32   MACs     9.44 M  bytes   8.39 MB  intensity    1.1 MAC/B
C= 32 64x64 separable 1x1 32->32         MACs    33.55 M  bytes   8.39 MB  intensity    4.0 MAC/B
C=512 8x8 standard  3x3 512->512       MACs  1207.96 M  bytes  11.53 MB  intensity  104.7 MAC/B
C=512 8x8 separable depthwise 512->512 MACs     2.36 M  bytes   2.12 MB  intensity    1.1 MAC/B
C=512 8x8 separable 1x1 512->512       MACs   134.22 M  bytes   3.15 MB  intensity   42.7 MAC/B
```

**The explanation.** At C = 32, 64×64 the activations are large and the channel count is small. The standard conv does 36
MACs per byte; the separable block's two convs do 1.1 and 4.0. Both of its convs move about as many bytes as the standard
conv (8.4 MB each, so 16.8 MB for the block against 8.4 MB), while doing 7× less arithmetic in total. If the CPU is
limited by memory traffic for these low-intensity layers, the separable block's time is set by its 16.8 MB, not by its
MACs: the lab's time ratio of about 0.75 rather than 0.14. At C = 512, 8×8 the activations are tiny and the weights dominate: the standard conv
moves 11.5 MB for 1.2 billion MACs, the pointwise conv 3.2 MB at 43 MACs per byte (efficient), and the depthwise conv,
though still at 1.1 MAC/B, is so small (2.4 M MACs) that it hardly matters. The block saves both bytes and arithmetic,
hence the lab's 0.22. (The byte counts are a lower bound: real kernels re-read data that does not fit in cache, and
BatchNorm and ReLU add two more passes over each activation.)

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Grouped conv correct by channel slicing, checked for all four group counts | 4 |
| (b) MACs per conv correct, including groups | 2 |
| (b) Bytes and intensity computed consistently (stating the float32 and read-once assumptions) | 2 |
| (b) Explanation links low intensity of the depthwise (and small-C pointwise) conv to the lab's time ratios at both sizes | 3 |
| Readable, typed, shapes stated | 1 |

**Likely mistakes:**

- Slicing the weight tensor along its *second* axis per group (`W[:, g*gi:...]`): for grouped weights that axis is already only $C_{\text{in}}/g$ wide.
- Interleaving groups (taking every $g$-th channel) instead of contiguous blocks; it happens to pass for $g = 1$ and $g = C_{\text{in}}$ only.
- Reporting intensity in FLOP per byte in one place and MACs per byte in another (a factor of 2).
- Explaining the timing as "depthwise convs are not optimized in PyTorch" without the arithmetic intensity argument:
  partly true, but not the reason that holds on every runtime.

## Exercise 3 (think)

**Strong answer:** Treat the FLOP ratio as a hypothesis, not a forecast. The lab showed 32× fewer multiply–adds giving 2.9× lower
latency on a laptop CPU at batch 1; phone CPUs and NPUs have their own ratios.

1. **Measure first, on the real target.** Build a benchmark app (or use the runtime's benchmarking tool) on the
   mid-range phone the requirement names, with the deployment runtime (TFLite, ONNX Runtime Mobile, Core ML or
   ExecuTorch: VERIFY (as of 2026-12) which your app uses), at batch 1 (one photo at a time), with warm-up, reporting p50 and
   p95 over a few hundred runs, with the phone at a realistic temperature (it throttles). Measure ResNet-50, MobileNetV3-Large
   and -Small, EfficientNet-B0 and ResNet-18 the same way. Include preprocessing (decode, resize) in the timing: at 4 ms
   it may dominate.
2. **Accuracy on our data, not ImageNet.** ImageNet top-1 suggests a drop of about 8 points (76.1% to 67.7%) for MobileNetV3-Small,
   but our task may be easier or harder. Fine-tune each candidate on our training set (D2.1) and evaluate on our
   validation set with confidence intervals (A6.2), per important class or group (B4.6), since a smaller model may lose
   more on rare classes. Agree with the PM on the accuracy floor before choosing.
3. **Levers, cheapest first.** (a) *Input resolution*: MACs fall with its square; 224 → 160 halves the compute; check
   accuracy. (b) *Post-training int8 quantization*: often 2–4× faster on phone CPUs and NPUs for a small accuracy
   loss, but re-check accuracy, depthwise layers can be sensitive (J2.1). (c) *A mid-size efficient model*
   (MobileNetV3-Large, EfficientNet-B0) if the small one loses too much. (d) *Knowledge distillation* from the ResNet-50 to
   the small model to recover accuracy. (e) Pruning or a hardware-aware architecture search, last, as the most expensive.
4. **Decide with a table:** each candidate's p95 latency on the phone and accuracy on our validation set; pick the most
   accurate one under 50 ms with margin, then confirm on the test set once and with an A/B test in the app (A6.3b).

**Weak answer:** "Agree with the PM: switch to MobileNetV3-Small, it's 70× cheaper so it will easily be under 50 ms, and
accuracy will be about 68% according to ImageNet." It trusts FLOPs as latency, uses ImageNet accuracy as if it were
ours, does not measure on the device, and considers no other levers.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Measures latency on the target phone, deployment runtime, batch 1, warm-up, p50/p95 | 3 |
| Measures accuracy on our own validation data (fine-tuned), with an agreed floor and per-class/group check | 2 |
| At least three other levers in a sensible order (resolution, quantization, mid-size model, distillation) with reasons | 2 |
| A clear decision rule and a final test/A-B check | 1 |

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: convolution costs → D1.1 and this
lesson's math section; arithmetic intensity → C4.1; fine-tuning a pretrained backbone → D2.1; quantization and serving
latency → J2.1; confidence intervals and per-group metrics → A6.2 and B4.6.
