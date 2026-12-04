# Answer key: D1.1 Convolution from scratch: kernels, stride, padding and the output-shape formula

Lesson: [`lessons/D/d1_1_convolution.md`](../../../lessons/D/d1_1_convolution.md)

## Exercise 1 (by hand)

**Solution (a).** Shape first: $\lfloor(5 + 2 \cdot 1 - 3)/2\rfloor + 1 = \lfloor 2\rfloor + 1 = 3$, so 3×3. With padding 1 and stride 2, the windows are centred on original
pixels $(r, c)$ with $r, c \in \{0, 2, 4\}$. Sobel y computes (row below, weighted 1, 2, 1) − (row above, weighted 1, 2, 1); entries outside the
image are padding zeros.

| Output | Centre | Row below, $1\cdot{} + 2\cdot{} + 1\cdot{}$ | Row above | Value |
|---|---|---|---|---|
| $(0,0)$ | $(0,0)$ | row 1, cols −1..1: $0 + 0 + 1 = 1$ | padding: 0 | **1** |
| $(0,1)$ | $(0,2)$ | row 1, cols 1..3: $1 + 2 + 0 = 3$ | 0 | **3** |
| $(0,2)$ | $(0,4)$ | row 1, cols 3..5: $0 + 4 + 0 = 4$ | 0 | **4** |
| $(1,0)$ | $(2,0)$ | row 3: $0 + 0 + 2 = 2$ | row 1: $0 + 0 + 1 = 1$ | **1** |
| $(1,1)$ | $(2,2)$ | row 3: $2 + 2 + 0 = 4$ | row 1: $1 + 2 + 0 = 3$ | **1** |
| $(1,2)$ | $(2,4)$ | row 3: $0 + 2 + 0 = 2$ | row 1: $0 + 4 + 0 = 4$ | **−2** |
| $(2,0)$ | $(4,0)$ | padding: 0 | row 3: $0 + 0 + 2 = 2$ | **−2** |
| $(2,1)$ | $(4,2)$ | 0 | row 3: $2 + 2 + 0 = 4$ | **−4** |
| $(2,2)$ | $(4,4)$ | 0 | row 3: $0 + 2 + 0 = 2$ | **−2** |

**(b)** $64 \to \lfloor(64 - 5)/1\rfloor + 1 = 60$: `(8, 60, 60)`, params $8(3 \cdot 25 + 1) = 608$. Then $\lfloor(60 + 2 - 3)/2\rfloor + 1 = \lfloor 29.5\rfloor + 1 = 30$: `(16, 30, 30)`, params $16(8 \cdot 9 + 1) = 1{,}168$.
Then $\lfloor(30 - 3)/2\rfloor + 1 = \lfloor 13.5\rfloor + 1 = 14$: `(16, 14, 14)`, params $16(16 \cdot 9 + 1) = 2{,}320$. Both stride-2 layers floor away half a position; in the last one
column 29 is never in a window.

**(c)** Only outputs $(0, 0)$ (weight 1) and $(1, 1)$ (weight 2) carry gradient. Kernel entry $(u, v)$ touched $X_{u,v}$ at output $(0, 0)$ and
$X_{u+1,v+1}$ at $(1, 1)$, so $\partial\mathcal{L}/\partial K_{u,v} = X_{u,v} + 2X_{u+1,v+1}$:

$$\frac{\partial\mathcal{L}}{\partial\mathbf{K}} = \begin{pmatrix}1 + 2 & 2 + 6 & 0 + 2\\ 0 + 2 & 1 + 0 & 3 + 4\\ 2 + 0 & 1 + 2 & 0 + 6\end{pmatrix} = \begin{pmatrix}3 & 8 & 2\\ 2 & 1 & 7\\ 2 & 3 & 6\end{pmatrix}.$$

$X_{1,2}$ sits in all four windows: at kernel position $(1, 2)$ for output $(0, 0)$, $(1, 1)$ for $(0, 1)$, $(0, 2)$ for $(1, 0)$, $(0, 1)$ for $(1, 1)$. The gradient is
$\sum$ upstream × kernel weight $= 1 \cdot K_{1,2} + 0 \cdot K_{1,1} + 0 \cdot K_{0,2} + 2 \cdot K_{0,1} = 1 \cdot (-1) + 0 + 0 + 2 \cdot 0 = -1$. Checked by autograd:

```text
== check of exercise 1 ==
(a) shape (3, 3) (formula 3):
[[ 1  3  4]
 [ 1  1 -2]
 [-2 -4 -2]]
(b) Conv2d(3, 8, 5, stride=1, padding=0) -> (8, 60, 60), params 608
(b) Conv2d(8, 16, 3, stride=2, padding=1) -> (16, 30, 30), params 1168
(b) Conv2d(16, 16, 3, stride=2, padding=0) -> (16, 14, 14), params 2320
(c) dL/dK:
[[3 8 2]
 [2 1 7]
 [2 3 6]]
(c) dL/dX[1, 2] = -1
```

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Shape from the formula before computing | 1 |
| (a) All nine values correct (−1 per wrong value, floor 0) | 3 |
| (b) Three shapes correct, with the floor applied | 2 |
| (b) Three parameter counts correct, including biases | 1 |
| (c) $\partial\mathcal{L}/\partial\mathbf{K}$ correct, with the "sum over positions where the weight was used" reasoning | 2 |
| (c) $\partial\mathcal{L}/\partial X_{1,2}$ correct | 1 |

**Likely mistakes:**

- Flipping the kernel (true convolution). Every sign in (a) comes out reversed, row for row: Sobel y flipped is −Sobel y.
- Placing stride-2 windows at padded positions 0, 2, 4 but forgetting that padded position 0 is *original* position −1, so the
  windows are centred on 0, 2, 4, not on 1, 3, 5.
- Rounding $29.5$ up to 30 then $13.5$ up to 14 by luck, or computing $(60 - 3)/2 + 1$ without the padding: get the formula exactly right.
- Forgetting the bias in the parameter counts (600, 1,152, 2,304).
- In (c), using only output $(0, 0)$, or multiplying instead of adding the contributions of the two outputs.

## Exercise 2 (code)

**Solution:** [`d1_1_convolution_ex2.py`](d1_1_convolution_ex2.py). (a) `sliding_window_view(Xp, (k, k), axis=(2, 3))` returns every stride-1 window as
a view of shape `(N, C_in, H_p−k+1, W_p−k+1, k, k)` with no copy; slicing `[:, :, ::stride, ::stride]` keeps the stride-$s$ starts, and one einsum sums
over the input channel and both kernel offsets:

```python
win = sliding_window_view(Xp, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]   # (N, C_in, H_out, W_out, k, k)
Y = np.einsum("ncijuv,ocuv->noij", win, W, optimize=True) + b[None, :, None, None]
```

(b) Row $r$ of $\mathbf{M}$ is output position $r = i \cdot W_{\text{out}} + j$; it holds $K_{u,v}$ at column $(i + u) W + (j + v)$ (row-major `vec`).

```text
== 2(a) conv2d with sliding_window_view + einsum ==
27 settings match F.conv2d (float64): OK

== 2(b) convolution as a matrix ==
M shape (9, 25); vec(Y) = M vec(X) matches F.conv2d: OK
non-zero entries 81 of 225 (36.0%); distinct non-zero values 9
M.T @ vec(dY) equals the col2im input gradient: OK
sparsity pattern of M (x = non-zero):
  xxx..xxx..xxx............
  .xxx..xxx..xxx...........
  ..xxx..xxx..xxx..........
  .....xxx..xxx..xxx.......
  ......xxx..xxx..xxx......
  .......xxx..xxx..xxx.....
  ..........xxx..xxx..xxx..
  ...........xxx..xxx..xxx.
  ............xxx..xxx..xxx
```

What the matrix shows: a convolution *is* a linear layer, $\mathbf{y} = \mathbf{M}\mathbf{x}$, but a very constrained one. Local connectivity is the zeros: each row has
only 9 non-zeros, one per pixel of its window (here 36%; for a 224×224 image, about 0.02%). Weight sharing is the 9 *distinct*
values: every row contains the same 9 numbers, shifted. A dense layer would have 225 free parameters here; the
convolution has 9. And the input gradient is $\mathbf{M}^\top\,\partial\mathcal{L}/\partial\mathbf{y}$, as for any linear layer: that multiplication by $\mathbf{M}^\top$ is exactly the
transposed convolution that decoders use (G1.1, D2.4).

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) No Python loops; correct einsum subscripts (sum over $c, u, v$) | 3 |
| (a) Stride handled by slicing window starts; padding before windowing | 2 |
| (a) Checked against `F.conv2d` on all 27 settings | 2 |
| (b) $\mathbf{M}$ correct (checked against `F.conv2d`) and $\mathbf{M}^\top\mathbf{dY}$ equals the lab's input gradient | 3 |
| (b) Explanation links zeros to local connectivity and repeated values to weight sharing | 2 |

**Likely mistakes:**

- Applying `sliding_window_view` with the default axes (all four), which makes windows over the batch and channel axes too.
- Taking every window and *then* subsampling the output (`Y[..., ::stride, ::stride]`): correct, but it computes $s^2$ times too much work. Fine for
  marks; worth a comment in a review.
- Column-major indexing in $\mathbf{M}$ (`(j + v) * H + (i + u)`) while comparing with a row-major `ravel()`: values in the wrong places, and a check
  that fails for a non-symmetric kernel only.
- Reporting "36% non-zero" without saying it falls like $k^2/(HW)$ as the image grows: the interesting part is the scaling.

## Exercise 3 (think)

**Strong answer:** The claim mixes up two properties. A convolution layer is translation *equivariant*: shift the scratch and
the feature map shifts with it, with the same values. That part is right and is why one set of kernels detects a scratch
anywhere in the interior. But a classifier's output is not automatically *invariant*: the final layers (a flatten into a
dense layer, in particular) can learn position-specific weights, and a model trained only on central scratches can
learn "scratch-like texture in the middle" as the cue. Global pooling over the whole map makes the output much closer to
invariant, which is one reason modern CNNs end with it (D1.2, D1.3).

Equivariance also fails in three concrete places. (1) *The border:* with zero padding, a kernel near the edge sees part
padding, so a scratch at the edge produces a different response than in the middle (the lab's window-count grid shows
border pixels get fewer windows). Zero padding also lets a network learn absolute position near the border. (2) *Stride
and pooling:* a stride-2 layer keeps every second position, so a 1-pixel shift of the input can change which positions
are kept and change the output; CNNs are equivariant only to shifts that are multiples of the total stride. (3) *Lighting
and perspective near the edges of real photos* differ from the centre, which is a data issue no architecture fixes.

What to test: build a test set of the same parts with scratches placed at controlled positions (centre, near each edge,
corners) and shifted by 1–8 pixels, and compare recall per position; also check prediction stability under small shifts.
If recall drops near the edges, add edge-scratch examples and random-crop/shift augmentation (D2.2). Augmentation is
cheap insurance, not pointless.

**Weak answer:** "CNNs are translation invariant because they share weights, so the colleague is right; maybe add some
augmentation to be safe." It confuses equivariance with invariance, ignores padding and stride, and proposes no test.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Distinguishes equivariance (conv layers) from invariance (the classifier's output), and says what gives invariance | 3 |
| Names at least two concrete ways it breaks (padding/border, stride/pooling aliasing, flatten + dense layers) | 3 |
| Proposes a position-controlled test and a remedy (edge examples, shift augmentation) | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: the output-shape formula and parameter
counts → this lesson's math section; the backward pass in (c) → A4.3 and C1.2; matrices as linear maps for 2(b) → A2.1;
equivariance and pooling in exercise 3 → D1.2; augmentation → D2.2.
