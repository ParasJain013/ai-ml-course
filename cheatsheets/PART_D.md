# Part D cheat sheet: Computer vision

Two pages for the whole of Part D. Details, more code and more pitfalls are in the weekly sheets:
[D1 Convolutional networks](w17_d1.md) · [D2 Applied vision](w18_d2.md).

## Formulas
| Name | Formula | Shapes |
|---|---|---|
| Conv (cross-correlation) | $Y_{o,i,j} = b_o + \sum_{c,u,v} W_{o,c,u,v}\,X_{c,\,si+u,\,sj+v}$ (no kernel flip) | $\mathbf{W}$ $(C_{\text{out}}, C_{\text{in}}, k, k)$ |
| Conv output size | $n_{\text{out}} = \lfloor (n + 2p - k)/s \rfloor + 1$; "same": $p = (k-1)/2$ | per side |
| Transposed conv size | $n_{\text{out}} = (n-1)s - 2p + k$ (+ `output_padding`); weight $(C_{\text{in}}, C_{\text{out}}, k, k)$ | per side |
| Conv cost | params $C_{\text{out}}(C_{\text{in}}k^2 + 1)$; MACs $C_{\text{out}}C_{\text{in}}k^2 H_{\text{out}}W_{\text{out}}$ | |
| Receptive field | $r_l = r_{l-1} + (k_l - 1)j_{l-1}$, $j_l = j_{l-1}s_l$ | pixels |
| Residual block | $\mathbf{y} = \text{ReLU}(F(\mathbf{x}) + \mathbf{x})$; 1×1 projection when the shape changes | |
| Depthwise separable | weights $C_{\text{in}}k^2 + C_{\text{in}}C_{\text{out}}$; cost ratio $1/C_{\text{out}} + 1/k^2$ | |
| ImageNet normalization | $(x/255 - \mu)/\sigma$, $\mu = (0.485, 0.456, 0.406)$, $\sigma = (0.229, 0.224, 0.225)$ | per channel |
| Mixup / CutMix | $\tilde{x} = \lambda x_i + (1-\lambda)x_j$, same for $y$, $\lambda \sim \text{Beta}(\alpha,\alpha)$; CutMix weight $= 1 -$ box area | |
| Box IoU | $\lvert A \cap B\rvert / (\lvert A\rvert + \lvert B\rvert - \lvert A \cap B\rvert)$ | $(x_1, y_1, x_2, y_2)$ |
| AP / mAP | area under the monotone precision–recall envelope per class; mean over classes (COCO: and IoU 0.5:0.95) | |
| Pixel IoU / Dice | $\text{TP}/(\text{TP}+\text{FP}+\text{FN})$; $2\text{TP}/(2\text{TP}+\text{FP}+\text{FN}) = 2\,\text{IoU}/(1+\text{IoU})$ | |
| Grad-CAM | $\alpha^c_k = \frac{1}{Z}\sum_{ij} \partial y^c/\partial A^k_{ij}$, $L^c = \text{ReLU}(\sum_k \alpha^c_k\mathbf{A}^k)$; GAP + linear: $\alpha^c_k = w_{ck}/Z$ | |

## Code
```python
conv = nn.Conv2d(3, 32, 3, padding=1, bias=False); bn = nn.BatchNorm2d(32)     # conv -> BN -> ReLU
for m in model: x = m(x); print(type(m).__name__, tuple(x.shape))              # shape trace before training
m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(512, K)
opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": m.fc.parameters(), "lr": 1e-3}])
torchvision.ops.box_iou(a, b); torchvision.ops.nms(boxes, scores, 0.5)
det.roi_heads.box_predictor = FastRCNNPredictor(1024, K + 1)                   # + 1 for background
F.interpolate(mask, size=s, mode="nearest")                                    # masks
layer.register_forward_hook(save_acts); layer.register_full_backward_hook(save_grads)  # Grad-CAM, model.eval()
```

## Defaults and rules of thumb
- 3×3 convs, Conv → BN → ReLU; downsample by 2 and double the channels; GAP + one linear layer at the end.
- Deep nets: residual connections, He init, BatchNorm. Edge devices: measure latency on the device, not FLOPs.
- Small data: start from pretrained weights; frozen embeddings + linear head is the baseline to beat.
- Fine-tune with a 10× lower backbone LR, top stage first; frozen BatchNorm in `eval()`.
- Augment training data only, label-preserving, with boxes and masks transformed together; ablate with several seeds.
- Detection from COCO weights; segmentation with a pretrained-encoder U-Net and BCE + Dice for small objects.
- Report metrics next to a trivial baseline, per group with $n$, and the worst group next to the average.

## Pitfalls
- Hard-coded flatten sizes; forgetting padding; expecting translation invariance from convs alone.
- Residual add with mismatched shapes; calling degradation "overfitting".
- Missing ImageNet normalization; BatchNorm stats drifting in a "frozen" backbone.
- Augmenting validation data, or augmenting before the split; Mixup without mixing labels.
- Box format mix-ups; normalizing inputs for a torchvision detector (it normalizes internally).
- Pixel accuracy on small objects; bilinear mask resizing; undefined IoU for empty masks.
- Trusting mAP or an i.i.d. test set as a deployment metric; treating a Grad-CAM heatmap as proof.

## Interview one-liners
- **Convolution:** one small learned kernel slid over every position: local, weight-shared, translation-equivariant.
- **Receptive field:** the input region that can affect a unit.
- **Residual connection:** learn $F(\mathbf{x}) = H(\mathbf{x}) - \mathbf{x}$; the identity is easy and gradients have a direct path.
- **Depthwise separable conv:** per-channel spatial filter, then a 1×1 to mix channels: ~8–9× fewer MACs.
- **Transfer learning:** reuse pretrained features; new head; optionally fine-tune the rest at a lower LR.
- **Mixup / CutMix:** blend images (or paste a patch) and their labels; a regularizer for long training.
- **Faster R-CNN:** backbone + FPN → RPN proposals from anchors → RoI Align → class + box head → NMS.
- **mAP:** area under the precision–recall curve per class, averaged over classes and IoU thresholds.
- **U-Net:** encoder–decoder with skip connections that carry detail to the decoder.
- **Semantic vs instance:** one class per pixel vs one mask per object.
- **Grad-CAM:** where the evidence for a class is, from gradient-weighted feature maps.
- **Shortcut learning:** a feature that predicts the label in training but not in deployment; catch it with
  per-group tables and interventions.
