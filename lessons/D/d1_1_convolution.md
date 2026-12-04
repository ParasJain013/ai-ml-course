# D1.1 Convolution from scratch: kernels, stride, padding and the output-shape formula

**Core** · Part D, week D1 (course week 17) · ~3 h · Lab:
[`labs/D/d1_1_convolution.py`](../../labs/D/d1_1_convolution.py)

## Why it matters

An MLP treats an image as a flat list of numbers. It does not know that neighbouring pixels belong together, and it
needs a separate weight for every pixel-to-unit pair. A 32×32 colour image mapped to sixteen 32×32 feature maps by a
dense layer needs 50 million weights; a convolution does the same mapping with 1,216. Every vision model you will use
(the CNNs in this part, the U-Net inside a diffusion model, the patch embedding of a Vision Transformer) is built on
this operation. In the job you need three things from it: predicting the shape of every layer before you run it (shape
bugs are the most common CNN bug), counting parameters and compute, and knowing what the layer actually calculates,
so that "a convolution is a matrix multiplication" means something concrete to you. Interviewers ask for all three,
often as "write `conv2d` in NumPy".

## Prerequisite check

- Can you predict the shape of `A @ B` for `A` `(18, 27)` and `B` `(27, 4)`, and say which dimension has to agree? If not,
  revisit [A2.2](../A/a2_2_matrix_multiplication_inverse.md).
- Can you say what `x.reshape`, `x.transpose` and `np.pad` do to an array of shape `(2, 3, 5, 5)`? If not, revisit
  [A1.2](../A/a1_2_numpy_arrays.md).
- Can you apply the chain rule when one input feeds several outputs (the gradients add up)? If not, revisit
  [A4.3](../A/a4_3_chain_rule_graphs.md).
- Can you write the backward pass of `Y = X @ W + b` (`dW = X.T @ dY`, `dX = dY @ W.T`, `db = dY.sum(0)`)? If not, revisit
  [C1.2](../C/c1_2_backprop_by_hand.md).
- Can you count the parameters of `nn.Linear(784, 256)`? If not, revisit [C2.1](../C/c2_1_tensors_autograd_modules.md).

## Intuition

**A kernel is a small pattern detector that you slide over the image.** Take a 3×3 grid of weights, the **kernel**
(also called a filter). Place it on the top-left corner of the image, multiply each of the 9 weights by the pixel under
it, add the 9 products: that is one output number. Move one pixel right and repeat; at the end of the row, move one
pixel down. The grid of outputs is a **feature map**. Where the image looks like the kernel's pattern, the output is
large; where it does not, the output is small or negative.

The key plot shows this with kernels written by hand. A kernel of nine 1/9s averages each neighbourhood, which blurs.
The Sobel x kernel

$$\begin{pmatrix}-1 & 0 & 1\\ -2 & 0 & 2\\ -1 & 0 & 1\end{pmatrix}$$

subtracts the left column from the right column: zero on a flat patch (the weights sum to 0), large where brightness
changes from left to right, that is on a *vertical* edge. A CNN learns its kernels by gradient descent instead of
having them written by hand, and the first layer of a trained CNN typically ends up with blur-like and edge-like
kernels much like these.

Three ideas make this better than a dense layer for images:

1. **Local connectivity.** Each output depends only on a small neighbourhood (here 3×3), because what matters at a
   pixel is mostly nearby.
2. **Weight sharing.** The same 9 weights are used at every position. A vertical edge is a vertical edge whether it is
   at the top or the bottom of the photo, so one detector serves the whole image. That is where the parameter savings
   come from.
3. **Translation equivariance.** Shift the input 3 pixels down, and the feature map shifts 3 pixels down too, with the
   same values (the lab checks this: difference exactly 0 away from the border). "Equivariant" means the output moves
   *with* the input. It does not mean the network's final answer ignores position: that is *invariance*, and D1.2 shows
   how pooling gets part of the way there.

Two knobs control the output's size. **Padding** adds a border of zeros around the input so the kernel can be centred on
edge pixels; with a 3×3 kernel, 1 pixel of padding keeps the size unchanged. **Stride** is the step between positions:
stride 2 visits every second position and roughly halves the height and width.

A real image has several **channels** (red, green, blue), and a hidden layer's input has many (one per feature map of
the layer before). A kernel then has a 3×3 slice for each input channel, and one output number sums over all the
channels *and* the 3×3 window. A layer with 16 such kernels produces 16 output channels.

> **Bridge:** a convolution is like a middleware function applied to every request in a stream: the same code
> (weights), run at every position, looking at a small window of context. **Where it breaks:** middleware runs
> once per request and you write its logic; a convolution's "logic" is learned, and it runs on overlapping windows, so
> one input pixel influences several outputs. That overlap is why the backward pass has to *add up* gradients.

**Convolution or cross-correlation?** In signal processing, "convolution" flips the kernel before sliding it.
Deep-learning libraries skip the flip; strictly they compute a cross-correlation, but everybody calls it convolution.
Since the kernel is learned, the flip does not matter (the network would just learn the flipped kernel). It matters only
when you compare with SciPy: `scipy.signal.correlate2d` matches PyTorch, `scipy.signal.convolve2d` does not.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{X}$ | input batch: $N$ images, $C_{\text{in}}$ channels, height $H$, width $W$ | `(N, C_in, H, W)` |
| $\mathbf{W}$ | weights: $C_{\text{out}}$ kernels, each with a $k \times k$ slice per input channel | `(C_out, C_in, k, k)` |
| $\mathbf{b}$ | one bias per output channel | `(C_out,)` |
| $\mathbf{Y}$ | output feature maps | `(N, C_out, H_out, W_out)` |
| $k$ | kernel size (square kernels in this lesson) | int |
| $p$ | padding: zeros added on each side | int |
| $s$ | stride: step between window positions | int |
| $n$ | one input side length ($H$ or $W$) | int |
| $P$ | number of output positions, $N \cdot H_{\text{out}} \cdot W_{\text{out}}$ | int |

In this lesson $W$ is both the width and the weight tensor; bold $\mathbf{W}$ is the weights, plain $W$ the width. Indices start at 0
here, because the window arithmetic is simpler that way and matches the code.

**One output value.** With $\mathbf{X}_p$ the input after padding,

$$Y_{n,o,i,j} = b_o + \sum_{c=0}^{C_{\text{in}}-1}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} W_{o,c,u,v}\; X_{p;\,n,\,c,\,is+u,\,js+v}.$$

Read it as: output channel $o$ at position $(i, j)$ is the dot product of kernel $o$ with the window whose top-left
corner is at row $is$, column $js$ of the padded input, plus the bias. The window covers rows $is$ to $is + k - 1$.

**The output-shape formula.** The padded input has $n + 2p$ positions along one side. A window starting at position
$t$ needs $t + k - 1 \le n + 2p - 1$, so the last start is $n + 2p - k$. Starts go $0, s, 2s, \ldots$, so the number of starts is the number of
multiples of $s$ from 0 to $n + 2p - k$:

$$n_{\text{out}} = \left\lfloor\frac{n + 2p - k}{s}\right\rfloor + 1.$$

The floor $\lfloor\cdot\rfloor$ rounds down: when the stride does not divide evenly, the last few pixels are never the start of a window and
are silently dropped. Two special cases to memorize: with $s = 1$ and $p = (k-1)/2$ (odd $k$) the output has the same size
as the input ("same" padding); with $p = 0$ it shrinks by $k - 1$ ("valid").

**Parameters.** Each of the $C_{\text{out}}$ kernels has $C_{\text{in}} k^2$ weights plus one bias:

$$\#\text{params} = C_{\text{out}}(C_{\text{in}}k^2 + 1).$$

It does not depend on $H$ or $W$: the same layer works on a 32×32 or a 1024×1024 image. A dense layer between the same
sizes needs $(C_{\text{in}}HW)(C_{\text{out}}H_{\text{out}}W_{\text{out}}) + C_{\text{out}}H_{\text{out}}W_{\text{out}}$.

**Multiply–adds.** Each output value costs $C_{\text{in}}k^2$ multiply–adds, so a layer costs $N \cdot C_{\text{out}} \cdot H_{\text{out}} \cdot W_{\text{out}} \cdot C_{\text{in}} k^2$. Unlike the parameter count,
this *does* grow with the image size. D1.4 uses it.

**im2col: convolution as one matrix multiplication.** Every output value is a dot product between a flattened window
(length $C_{\text{in}}k^2$) and a flattened kernel (the same length). So:

1. Copy every window into one row of a matrix: `cols`, shape `(P, C_in·k·k)` with $P = N H_{\text{out}} W_{\text{out}}$ rows (one per output position).
2. Flatten each kernel into one row: `W_row`, shape `(C_out, C_in·k·k)`.
3. `cols @ W_row.T` has shape `(P, C_out)`: every window dotted with every kernel, in one call to a fast matrix routine.
   Add $\mathbf{b}$ (broadcast over rows) and reshape to `(N, H_out, W_out, C_out)`, then move the channel axis to get `(N, C_out, H_out, W_out)`.

The price is memory: each input pixel is copied into up to $k^2$ rows. It is the classic way to compute convolutions on
CPUs and GPUs (libraries now also use other algorithms, but the result is the same).

**The backward pass.** Since the forward pass is $\mathbf{Y}_{\text{flat}} = \text{cols}\;\mathbf{W}_{\text{row}}^\top + \mathbf{b}$, it is a dense layer (C1.2) whose "input rows" are the windows.
With $\mathbf{dY}_{\text{flat}}$, shape `(P, C_out)`, the upstream gradient $\partial\mathcal{L}/\partial\mathbf{Y}$ arranged in the same row order as `cols`:

$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}_{\text{row}}} = \mathbf{dY}_{\text{flat}}^\top\,\text{cols}\quad(C_{\text{out}}, C_{\text{in}}k^2),\qquad \frac{\partial\mathcal{L}}{\partial\mathbf{b}} = \sum_{\text{rows}}\mathbf{dY}_{\text{flat}}\quad(C_{\text{out}},),\qquad \frac{\partial\mathcal{L}}{\partial\,\text{cols}} = \mathbf{dY}_{\text{flat}}\,\mathbf{W}_{\text{row}}\quad(P, C_{\text{in}}k^2).$$

The last one is the gradient for the *copies*. A pixel that was copied into several rows (because several windows
contain it) influences the loss through each copy, so by the multivariate chain rule (A4.3) its gradient is the *sum*
of the gradients of its copies. `col2im` does that: it walks the windows like `im2col` but adds each row back into the
image with `+=`, then drops the padding's border. In index form,

$$\frac{\partial\mathcal{L}}{\partial W_{o,c,u,v}} = \sum_{n,i,j}\frac{\partial\mathcal{L}}{\partial Y_{n,o,i,j}}\,X_{p;\,n,c,is+u,js+v},\qquad \frac{\partial\mathcal{L}}{\partial b_o} = \sum_{n,i,j}\frac{\partial\mathcal{L}}{\partial Y_{n,o,i,j}}.$$

The weight gradient sums over every position where the weight was used: weight sharing in the forward pass becomes a
sum in the backward pass.

## Worked example by hand

Input $\mathbf{X}$ (one image, one channel, 4×4) and the vertical-edge kernel $\mathbf{K}$ (3×3, no bias):

$$\mathbf{X} = \begin{pmatrix}1 & 2 & 0 & 1\\ 0 & 1 & 3 & 1\\ 2 & 1 & 0 & 2\\ 1 & 0 & 1 & 3\end{pmatrix},\qquad \mathbf{K} = \begin{pmatrix}1 & 0 & -1\\ 1 & 0 & -1\\ 1 & 0 & -1\end{pmatrix}.$$

$\mathbf{K}$ computes (left column of the window) − (right column of the window).

**No padding, stride 1.** Shape: $\lfloor(4 + 0 - 3)/1\rfloor + 1 = 2$, so 2×2.

- $(0, 0)$: window rows 0–2, columns 0–2. Left column $1 + 0 + 2 = 3$, right column $0 + 3 + 0 = 3$; output $3 - 3 = 0$.
- $(0, 1)$: columns 1–3. Left $2 + 1 + 1 = 4$, right $1 + 1 + 2 = 4$; output $0$.
- $(1, 0)$: rows 1–3, columns 0–2. Left $0 + 2 + 1 = 3$, right $3 + 0 + 1 = 4$; output $-1$.
- $(1, 1)$: rows 1–3, columns 1–3. Left $1 + 1 + 0 = 2$, right $1 + 2 + 3 = 6$; output $-4$.

**Padding 1, stride 1.** Shape: $\lfloor(4 + 2 - 3)/1\rfloor + 1 = 4$, the same as the input. The top-left output sits on a window that is mostly
padding: rows −1 to 1, columns −1 to 1. Its left column is all padding (0); its right column is $X_{-1,1}, X_{0,1}, X_{1,1} = 0, 2, 1$, sum 3. Output $0 - 3 = -3$.

**Padding 1, stride 2.** Shape: $\lfloor(4 + 2 - 3)/2\rfloor + 1 = \lfloor 1.5\rfloor + 1 = 2$. Stride 2 keeps every second output of the padding-1 map, starting at $(0, 0)$:
rows 0 and 2, columns 0 and 2.

```text
== worked example by hand ==
top-left window:
[[1. 2. 0.]
 [0. 1. 3.]
 [2. 1. 0.]]
window * kernel summed: 0
padding 0, stride 1: formula floor((4 + 2*0 - 3) / 1) + 1 = 2; output (2, 2)
[[ 0  0]
 [-1 -4]]
padding 1, stride 1: formula floor((4 + 2*1 - 3) / 1) + 1 = 4; output (4, 4)
[[-3 -2  1  3]
 [-4  0  0  3]
 [-2 -1 -4  4]
 [-1  2 -4  1]]
padding 1, stride 2: formula floor((4 + 2*1 - 3) / 2) + 1 = 2; output (2, 2)
[[-3  1]
 [-2 -4]]
padding 1 result matches F.conv2d: OK
```

Check: the stride-2 output `[[-3, 1], [-2, -4]]` is entries $(0,0), (0,2), (2,0), (2,2)$ of the padding-1 map.

**Backward, by hand.** Take the no-padding case and suppose $\partial\mathcal{L}/\partial\mathbf{Y} = 1$ at all four outputs (as for $\mathcal{L} = \sum\mathbf{Y}$). Kernel entry $(u, v)$ touched
$X_{u,v}$ at output $(0, 0)$, $X_{u,v+1}$ at $(0, 1)$, $X_{u+1,v}$ at $(1, 0)$ and $X_{u+1,v+1}$ at $(1, 1)$, so $\partial\mathcal{L}/\partial K_{u,v}$ is the sum of the 2×2 block of $\mathbf{X}$ whose top-left corner is $(u, v)$.
For $(0, 0)$: $1 + 2 + 0 + 1 = 4$. For $(2, 1)$: $X_{2,1} + X_{2,2} + X_{3,1} + X_{3,2} = 1 + 0 + 0 + 1 = 2$. The bias gradient is the number of outputs, 4. For the input, pixel $X_{1,1}$ lies in
all four windows, at kernel positions $(1,1), (1,0), (0,1), (0,0)$, whose weights are $0, 1, 0, 1$: $\partial\mathcal{L}/\partial X_{1,1} = 2$.

```text
worked example, dY = ones (2, 2): dW = sum of the 2x2 block of X under each kernel entry:
[[4 6 5]
 [4 5 6]
 [4 2 6]]
db = 4; dX:
[[ 1  1 -1 -1]
 [ 2  2 -2 -2]
 [ 2  2 -2 -2]
 [ 1  1 -1 -1]]
```

**Parameters.** `nn.Conv2d(3, 16, kernel_size=5, padding=2)`: $16 \times (3 \times 25 + 1) = 16 \times 76 = 1{,}216$. On a 32×32 input: $\lfloor(32 + 4 - 5)/1\rfloor + 1 = 32$, output `(16, 32, 32)`.

## Key plot

![A synthetic image with a square, a disc and a diagonal bar, and five filtered versions: the two blurs soften the edges, Sobel x lights up only the vertical sides of the square, Sobel y only its horizontal sides, and sharpen amplifies edges and noise](img/d1_1_kernels.png)

The Sobel panels are signed: red is a dark-to-bright change in the kernel's direction, blue the reverse. Sobel x sees
the left and right sides of the square but not its top and bottom; Sobel y the opposite; both see the diagonal and the
round edge partly. That is a learned CNN's first layer in miniature: each channel answers one local question.

## From scratch in NumPy

**One channel, two loops.** The window at output $(i, j)$ starts at `(i * stride, j * stride)` of the padded image:

```python
def conv2d_single(x, k, stride=1, padding=0):
    xp = np.pad(x, padding)
    kh, kw = k.shape
    h_out = (x.shape[0] + 2 * padding - kh) // stride + 1
    w_out = (x.shape[1] + 2 * padding - kw) // stride + 1
    y = np.zeros((h_out, w_out))
    for i in range(h_out):
        for j in range(w_out):
            y[i, j] = np.sum(xp[i * stride : i * stride + kh, j * stride : j * stride + kw] * k)
    return y
```

```text
== hand-made kernels ==
box blur                    kernel sum  1.00  output (64, 64)  min  0.062  max  0.996
Gaussian blur               kernel sum  1.00  output (64, 64)  min  0.077  max  0.996
Sobel x (vertical edges)    kernel sum  0.00  output (64, 64)  min -3.945  max  3.228
Sobel y (horizontal edges)  kernel sum  0.00  output (64, 64)  min -3.951  max  3.217
sharpen                     kernel sum  1.00  output (64, 64)  min -2.199  max  3.719
Sobel x matches scipy.signal.correlate2d(mode='same'): OK
on a flat patch: box blur 0.700, Sobel x 0.000, sharpen 0.700

== translation equivariance ==
conv(shift(x)) vs shift(conv(x)), max |difference| away from the border: 0.00e+00
```

A kernel whose weights sum to 1 (the blurs, sharpen) leaves a flat region unchanged; one whose weights sum to 0 (Sobel)
outputs 0 on it. That is a quick way to read any kernel.

**Many channels, four loops.** Batch, output channel and the two output positions; the window is now `(C_in, k, k)` and
`np.sum(window * W[o])` sums over channels and the window at once:

```python
for n_i in range(N):
    for o in range(C_out):
        for i in range(h_out):
            for j in range(w_out):
                window = Xp[n_i, :, i * stride : i * stride + k, j * stride : j * stride + k]
                Y[n_i, o, i, j] = np.sum(window * W[o]) + b[o]
```

**im2col.** Instead of looping over output positions, loop over the $k^2$ kernel offsets $(u, v)$. For a fixed offset, the
pixels it touches across all windows form a strided slice of the padded input, `Xp[:, :, u : u + s*H_out : s, v : v + s*W_out : s]`,
shape `(N, C, H_out, W_out)`. Stack the $k^2$ slices, move the axes so that each output position is a row, and multiply:

```python
cols = np.empty((N, C, k, k, h_out, w_out))
for di in range(k):
    for dj in range(k):
        cols[:, :, di, dj] = Xp[:, :, di : di + stride * h_out : stride, dj : dj + stride * w_out : stride]
cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * h_out * w_out, C * k * k)
Y = cols @ W.reshape(C_out, -1).T + b                       # (P, C_out)
Y = Y.reshape(N, h_out, w_out, C_out).transpose(0, 3, 1, 2)  # (N, C_out, H_out, W_out)
```

The transpose before the reshape matters: rows must be output positions and columns must be in the same
`(channel, u, v)` order as `W.reshape(C_out, -1)` flattens each kernel. Get either order wrong and the shapes still work but
the numbers are wrong, which is why the lab checks against PyTorch.

```text
== from scratch: multi-channel conv2d, loops ==
X (2, 3, 5, 5), W (4, 3, 3, 3), b (4,) -> Y (2, 4, 3, 3)
Y[0, 0, 0, 0] = sum over 3 channels x 3 x 3 window + b = -3.6418
  the same by hand: -3.6418

== from scratch: im2col + one matmul ==
cols (18, 27) = (N * H_out * W_out, C_in * k * k) = (2 * 3 * 3, 3 * 3 * 3)
W as rows (4, 27); cols @ W_row.T -> (18, 4)
im2col version equals the loop version: OK
```

**Backward.** `conv2d_backward` computes `cols` again, arranges `dY` as `(P, C_out)` with the same row order
(`dY.transpose(0, 2, 3, 1).reshape(-1, C_out)`), applies the three matrix formulas, and folds `dcols` back with `col2im`, which is
`im2col` run backwards with `+=`. The lab checks every gradient against autograd, with a random weighting `R` of the
outputs so that no error can cancel out (the trick from P4):

```text
== backward pass from scratch, checked against autograd ==
stride 1, padding 0: dX (2, 3, 7, 6), dW (4, 3, 3, 3), db (4,) match autograd: OK
stride 1, padding 1: dX (2, 3, 7, 6), dW (4, 3, 3, 3), db (4,) match autograd: OK
stride 2, padding 1: dX (2, 3, 7, 6), dW (4, 3, 3, 3), db (4,) match autograd: OK
stride 3, padding 2: dX (2, 3, 7, 6), dW (4, 3, 3, 3), db (4,) match autograd: OK
```

```text
5x5 input, 3x3 kernel, no padding: dX with dY = 1 and W = 1 (windows covering each pixel):
[[1 2 3 2 1]
 [2 4 6 4 2]
 [3 6 9 6 3]
 [2 4 6 4 2]
 [1 2 3 2 1]]
```

The centre pixel is in all 9 windows; a corner pixel in one. Without padding, border pixels have less influence on
the output (and receive less gradient) than central ones. Padding reduces that imbalance.

## With PyTorch

`F.conv2d(X, W, b, stride, padding)` is the function; `nn.Conv2d` wraps it with learnable `weight` of shape `(C_out, C_in, k, k)`
and `bias` of shape `(C_out,)`, exactly the layout above. The lab checks both of your versions over 27 combinations of kernel
size, stride and padding on a non-square input, in float64, and every shape against the formula:

```text
== with PyTorch: F.conv2d on a grid of settings ==
27 settings (k in 1,3,5; stride in 1,2,3; padding in 0,1,2), input (2, 3, 9, 8), float64
loops and im2col match F.conv2d; every shape matches floor((n + 2p - k) / s) + 1: OK
float32 PyTorch vs float64 im2col: max |difference| 3.6e-06 (< 1e-5: OK)

== nn.Conv2d: weights, parameters and the MLP comparison ==
nn.Conv2d(3, 16, 5, padding=2): weight (16, 3, 5, 5), bias (16,)
parameters: 16 * 3 * 5 * 5 + 16 = 1216 (torch: 1216)
on a (1, 3, 32, 32) image -> (1, 16, 32, 32)
our im2col conv with nn.Conv2d's weights matches nn.Conv2d (float32, atol 1e-5): OK
a dense layer with the same input and output sizes: 3072 x 16384 + 16384 = 50,348,032 parameters
ratio dense / conv: 41,405x
```

The float32 comparison needs a looser tolerance: each output is a sum of 27 products, and float32 keeps about 7
significant digits, so differences of a few $10^{-6}$ are rounding, not a bug.

```text
== timing ==
batch (8, 3, 32, 32), 16 filters 3x3, padding 1:
~ loops   1051.8 ms   im2col   4.79 ms   F.conv2d (float32)   0.51 ms
~ im2col is 220x faster than the loops
```

Your timings will differ (the `~` lines are not checked). The shape of the result will not: Python loops are hundreds
of times slower than one matrix multiplication, and PyTorch's optimized kernels are faster again.

## In practice

- **When to use it:** any input with a grid structure where nearby values are related and the same pattern can appear
  anywhere: images, spectrograms, and (with `Conv1d`) time series and audio. Not for tabular data, where column order
  means nothing and neighbouring columns are not related.
- **Failure modes:**
  - *Shape mismatch at the first dense layer* (`mat1 and mat2 shapes cannot be multiplied`): you computed the flattened
    size wrong. Predict every layer's shape with the formula, or pass a dummy tensor through the conv part and print
    the shape.
  - *Channels-last data* (`(N, H, W, C)` from PIL, NumPy or TensorFlow) fed to PyTorch, which expects `(N, C, H, W)`: either an
    error about `in_channels`, or, worse, a 3×32 "image" with 32 channels when sizes happen to fit. Assert the shape of
    the first batch.
  - *A stride that does not divide evenly*: the floor silently drops the last rows and columns. With $k = 3$, $s = 2$, $p = 0$, a
    7×7 input gives windows starting at 0, 2, 4, which cover pixels 0–6, all of them. An 8×8 input gives $\lfloor 5/2\rfloor + 1 = 3$ windows
    too, so pixel 7 is never in any window and cannot affect the output. Check that $(n + 2p - k)/s$ is a whole number
    when the border matters.
  - *Forgetting padding in a deep stack*: each valid 3×3 conv eats 2 pixels; ten of them turn 28×28 into 8×8.
  - *Comparing with `scipy.signal.convolve2d`* and finding a mismatch: it flips the kernel; use `correlate2d`.
- **Defaults that work:** 3×3 kernels with `padding=1` (size-preserving) and stride 1; reduce the size with stride 2 or
  pooling (D1.2); `bias=False` when a BatchNorm follows (C3.4); He initialization (C3.3), which is what `nn.Conv2d` uses by
  default in a scaled form (VERIFY (as of 2026-12): `nn.Conv2d.reset_parameters` uses Kaiming-uniform with `a=√5`, which is not
  exactly He initialization for ReLU; torchvision's ResNets re-initialize with `kaiming_normal_`). `padding="same"` exists for
  stride 1.

## Exercises

Save your work to `my-work/D/d1_1_convolution.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Compute the convolution of
   $\mathbf{X} = \begin{pmatrix}1 & 0 & 2 & 1 & 0\\ 0 & 1 & 1 & 0 & 2\\ 3 & 1 & 0 & 1 & 1\\ 0 & 2 & 1 & 0 & 1\\ 1 & 0 & 0 & 2 & 1\end{pmatrix}$ with the Sobel y kernel
   $\begin{pmatrix}-1 & -2 & -1\\ 0 & 0 & 0\\ 1 & 2 & 1\end{pmatrix}$ with stride 2 and padding 1: give the output shape from the formula first,
   then every value. (b) A 64×64×3 input goes through `Conv2d(3, 8, 5, stride=1, padding=0)`, then `Conv2d(8, 16, 3, stride=2,
   padding=1)`, then `Conv2d(16, 16, 3, stride=2, padding=0)`. Give each output shape and each layer's parameter count.
   (c) For the no-padding, stride-1 convolution of the lesson's worked example ($\mathbf{X}$, $\mathbf{K}$ 4×4 and 3×3), take
   $\partial\mathcal{L}/\partial\mathbf{Y} = \begin{pmatrix}1 & 0\\ 0 & 2\end{pmatrix}$ and compute $\partial\mathcal{L}/\partial\mathbf{K}$ and $\partial\mathcal{L}/\partial X_{1,2}$.
2. **Code:** (a) Write `conv2d_strided(X, W, b, stride, padding)` with **no Python loops at all**, using
   `np.lib.stride_tricks.sliding_window_view` and `np.einsum`, and check it against `F.conv2d` on the lab's 27-setting grid.
   (b) For a single-channel 5×5 input and a 3×3 kernel (no padding, stride 1), build the dense matrix $\mathbf{M}$ such that
   $\operatorname{vec}(\mathbf{Y}) = \mathbf{M}\operatorname{vec}(\mathbf{X})$. Report its shape, the fraction of non-zero entries and the number of *distinct* non-zero values, and check that
   $\mathbf{M}^\top\operatorname{vec}(\partial\mathcal{L}/\partial\mathbf{Y})$ equals the input gradient from the lab's `col2im` backward. Explain in two sentences what the matrix shows about
   weight sharing and local connectivity.
3. **Think:** A colleague is building a classifier that flags scratches on 512×512 photos of metal parts. They say:
   "Convolutions are translation invariant, so the model will find a scratch anywhere. We don't need training photos with
   scratches near the edges, and shifting augmentation is pointless." Say what is right and wrong in this, using
   equivariance versus invariance, padding and the border, and stride. What would you test before trusting the claim?

## Takeaways

1. A convolution slides a small kernel over the input and takes a dot product at every position; with several channels,
   each output sums over all input channels and the $k \times k$ window, and there is one kernel per output channel.
2. Output size $= \lfloor(n + 2p - k)/s\rfloor + 1$ per side; parameters $= C_{\text{out}}(C_{\text{in}}k^2 + 1)$, independent of the image size; multiply–adds grow with the output size.
3. Local connectivity and weight sharing make convolutions tens of thousands of times cheaper in parameters than dense
   layers on images, and make them translation equivariant (not invariant).
4. im2col turns a convolution into one matrix multiplication, `(P, C_in·k²) @ (C_in·k², C_out)`, trading memory for speed.
5. The backward pass is a dense layer's backward on the windows, plus `col2im`: a pixel in several windows gets the sum of
   their gradients, and a shared weight gets the sum over every position it was used.

**What builds on this:** [D1.2](d1_2_pooling_cnn_pytorch.md) (pooling, receptive fields, a full CNN);
[D1.3](d1_3_lenet_to_resnet.md) (stacking convolutions into deep architectures); [D1.4](d1_4_efficient_architectures.md)
(cheaper convolutions, using the parameter and multiply–add counts); [G1.1](../G/g1_1_autoencoders.md) (convolutional
encoders and transposed convolutions, whose forward pass is this lesson's input gradient); [G2.1](../G/g2_1_vision_transformers.md)
(the patch embedding of a ViT is a convolution with stride equal to its kernel size).

**References:** Stanford CS231n course notes, "Convolutional Neural Networks" (im2col, the output-size formula; VERIFY link:
https://cs231n.github.io/convolutional-networks/). V. Dumoulin and F. Visin, "A guide to convolution arithmetic for deep
learning", 2016, arXiv:1603.07285 (VERIFY link). PyTorch documentation, `torch.nn.Conv2d` (VERIFY link:
https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html).
