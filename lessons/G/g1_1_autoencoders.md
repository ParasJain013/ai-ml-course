# G1.1 Autoencoders: bottlenecks, denoising, learned representations

**Core** · Part G, week G1 (course week 30) · ~2 h · Lab:
[`labs/G/g1_1_autoencoders.py`](../../labs/G/g1_1_autoencoders.py)

## Why it matters

Every image generator you will meet in Part G has an autoencoder somewhere inside it. A VAE (G1.2) is an autoencoder
you can sample from. A diffusion model (G1.4) is trained as a denoiser, which is the denoising autoencoder below with
the noise level made into an input. Latent diffusion (G2.4) runs the whole diffusion process inside an autoencoder's
compressed code, because for a typical 512×512 colour image that code holds about 48 times fewer numbers than the
pixels ($64 \times 64 \times 4$ against $512 \times 512 \times 3$; VERIFY for a given model). Autoencoders are also useful on their own: they compress,
they denoise, and their reconstruction error is a standard anomaly score in production (B5.6). This lesson builds the
plain version from scratch, shows that the linear case is exactly PCA, and then shows what the nonlinear version gains
and what it still cannot do: generate new images.

## Prerequisite check

- Can you say what PCA's top-$k$ components are and how much variance they keep? If not, revisit
  [B5.4](../B/b5_4_pca.md).
- Can you compute an SVD with NumPy and say what the columns of $\mathbf{V}$ mean? If not, revisit
  [A3.2](../A/a3_2_svd.md).
- Can you compute the output size of a strided convolution and of a transposed convolution? If not, revisit
  [D1.2](../D/d1_2_pooling_cnn_pytorch.md) and [D2.4](../D/d2_4_segmentation.md).
- Can you write a PyTorch training loop with Adam? If not, revisit
  [C2.2](../C/c2_2_dataset_dataloader_training_loop.md) and [C3.1](../C/c3_1_optimizers.md).
- Can you say what AUROC measures for an anomaly score? If not, revisit [B5.6](../B/b5_6_anomaly_detection.md).

## Intuition

**An autoencoder is a network trained to copy its input to its output through a narrow middle.** The first half, the
**encoder**, squeezes a 784-pixel image into a short vector, the **code** (or latent vector), here 16 numbers. The second
half, the **decoder**, rebuilds the 784 pixels from those 16 numbers. The loss is how different the rebuilt image is
from the original. No labels are needed: the image is its own target.

Copying would be trivial if the middle were wide. The **bottleneck** is what makes it interesting: 16 numbers cannot
store 784 pixels exactly, so the network has to find the 16 numbers that let it rebuild *typical* images best. That
forces it to learn what typical images have in common (a shirt has two sleeves and a collar, a sneaker is low and wide)
and to throw away what varies at random (exact texture, noise).

Three consequences you will see in the lab:

1. **A linear autoencoder rediscovers PCA.** With no activations, the best 16-number code is a projection onto the
   16 directions of largest variance: the same subspace PCA finds. Gradient descent gets there on its own.
2. **A nonlinear autoencoder beats PCA at the same size.** A curved "surface" of 16 dimensions fits the images better
   than a flat one, so the reconstructions keep more shape.
3. **It cannot generate.** Draw 16 random numbers with the same mean and spread as real codes, decode them, and you
   get blobs that belong to no class. Nothing in the training asked the codes to fill a region smoothly; the encoder
   put real images wherever it liked, with empty space between them, and a random point usually lands in the empty
   space. G1.2 fixes exactly this.

Two variations matter later. A **denoising autoencoder** is fed a noisy image and trained to output the *clean* one, so
it has to learn what clean images look like; diffusion models (G1.4) are a stack of these. And because an autoencoder
only learns to rebuild the kind of image it was trained on, an image that rebuilds badly is probably *not* that kind:
reconstruction error is an **anomaly score**.

> **Bridge:** the bottleneck is a lossy compression codec, like JPEG, except that the codec is learned from your data
> instead of designed by hand, so it spends its bits on what your images have in common. **Where it breaks:** a codec's
> compressed format is specified, and every valid file decodes to something sensible. An autoencoder's code space has
> no such guarantee: most of it was never visited in training, so a random code is like a random byte string handed to
> a JPEG decoder. That is why you cannot sample new images from it, and why G1.2 exists.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{X}$ | centred images, one per row (flattened 28×28) | `(n, d)`, $d = 784$ |
| $\mathbf{x}$ | one image as a row | `(d,)` |
| $k$ | bottleneck size (code length) | int, $k = 16$ in the lab |
| $\mathbf{W}_e$ | linear encoder | `(d, k)` |
| $\mathbf{W}_d$ | linear decoder | `(k, d)` |
| $\mathbf{z} = \mathbf{x}\mathbf{W}_e$ | code of one image | `(k,)` |
| $\hat{\mathbf{x}} = \mathbf{z}\mathbf{W}_d$ | reconstruction | `(d,)` |
| $\mathbf{R} = \mathbf{X}\mathbf{W}_e\mathbf{W}_d - \mathbf{X}$ | residuals (reconstruction minus input) | `(n, d)` |
| $f_{\boldsymbol\theta}$, $g_{\boldsymbol\phi}$ | nonlinear encoder and decoder networks | images → `(k,)` → images |
| $\lambda_j$, $\mathbf{v}_j$ | $j$-th eigenvalue and eigenvector of the covariance $\frac1n\mathbf{X}^\top\mathbf{X}$ | scalar, `(d,)` |
| $\theta_j$ | $j$-th principal angle between two subspaces | degrees |

Images are rows here, as everywhere in the course, so the code is $\mathbf{x}\mathbf{W}_e$ (row times matrix) and a batch
of codes is $\mathbf{Z} = \mathbf{X}\mathbf{W}_e$, shape `(n, k)`.

**The linear autoencoder's loss.** The mean over examples of the summed squared error:

$$\mathcal{L}(\mathbf{W}_e, \mathbf{W}_d) = \frac{1}{n}\sum_{i=1}^{n}\lVert \mathbf{x}_i\mathbf{W}_e\mathbf{W}_d - \mathbf{x}_i\rVert_2^2 = \frac{1}{n}\sum_{i,j} R_{ij}^2.$$

**Its gradients**, one step at a time (A4.3's chain rule; the matrix version follows the same pattern as linear
regression's gradient in B2.1). Write $\mathbf{Z} = \mathbf{X}\mathbf{W}_e$, `(n, k)`. The loss depends on $\mathbf{W}_d$
only through $\mathbf{R} = \mathbf{Z}\mathbf{W}_d - \mathbf{X}$, and $\partial \mathcal{L}/\partial \mathbf{R} =
\frac{2}{n}\mathbf{R}$ (the derivative of a sum of squares). One entry $R_{ij} = \sum_m Z_{im}(W_d)_{mj} - X_{ij}$ depends
on $(W_d)_{mj}$ with slope $Z_{im}$, so summing over examples $i$:

$$\frac{\partial\mathcal{L}}{\partial(W_d)_{mj}} = \frac{2}{n}\sum_i Z_{im}R_{ij} \quad\Longrightarrow\quad \frac{\partial\mathcal{L}}{\partial\mathbf{W}_d} = \frac{2}{n}\mathbf{Z}^\top\mathbf{R}, \quad (k, n)(n, d) = (k, d).$$

For the encoder, the loss reaches $\mathbf{W}_e$ through $\mathbf{Z}$: $\partial\mathcal{L}/\partial\mathbf{Z} =
\frac{2}{n}\mathbf{R}\mathbf{W}_d^\top$, shape `(n, k)` (same pattern, transposed), and $\mathbf{Z} = \mathbf{X}\mathbf{W}_e$
gives, exactly as above,

$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}_e} = \mathbf{X}^\top\frac{\partial\mathcal{L}}{\partial\mathbf{Z}} = \frac{2}{n}\mathbf{X}^\top\big(\mathbf{R}\mathbf{W}_d^\top\big), \quad (d, n)(n, k) = (d, k).$$

Each gradient has the shape of its weight, which is the first check to make.

**Why the optimum is PCA.** Only the product $\mathbf{M} = \mathbf{W}_e\mathbf{W}_d$, shape `(d, d)`, of rank at most $k$,
affects the output. Two facts finish the argument:

1. *For a fixed decoder, the best encoder projects.* The decoder's rows span a $k$-dimensional subspace $S$ of
   pixel space; every reconstruction $\mathbf{z}\mathbf{W}_d$ lies in $S$. The point of $S$ closest to $\mathbf{x}$ is the
   orthogonal projection of $\mathbf{x}$ onto $S$, so the best possible encoder produces the code of that projection.
2. *The best $k$-dimensional subspace keeps the most variance.* The error of projecting onto $S$ is the total variance
   minus the variance along $S$. B5.4 showed that the subspace that keeps the most variance is spanned by the top-$k$
   eigenvectors $\mathbf{v}_1, \dots, \mathbf{v}_k$, and the error that remains is the sum of the eigenvalues you dropped:

$$\mathcal{L}_{\min} = \sum_{j=k+1}^{d}\lambda_j.$$

So the linear autoencoder's best error equals PCA's, and its decoder must span PCA's subspace. It need *not* equal PCA's
axes: for any invertible `(k, k)` matrix $\mathbf{A}$, the pair $\mathbf{W}_e\mathbf{A}$, $\mathbf{A}^{-1}\mathbf{W}_d$ has the
same product, hence the same loss. Rotating, stretching or mixing the code dimensions changes nothing the loss can see.
The autoencoder finds the subspace, not the ordered, orthogonal, unit-length directions PCA reports.

**Principal angles** measure how far apart two $k$-dimensional subspaces are. Take orthonormal bases $\mathbf{Q}_a$ and
$\mathbf{Q}_b$, each `(d, k)` (a QR decomposition gives them). The singular values of $\mathbf{Q}_a^\top\mathbf{Q}_b$, shape
`(k, k)`, are the cosines of the $k$ principal angles $\theta_1 \le \dots \le \theta_k$. All angles 0 means the same
subspace; one angle of 90° means one direction of $S_a$ is perpendicular to all of $S_b$. The largest angle is the one to
watch.

**The nonlinear autoencoder** replaces the two matrices with networks, $\mathbf{z} = f_{\boldsymbol\theta}(\mathbf{x})$ and
$\hat{\mathbf{x}} = g_{\boldsymbol\phi}(\mathbf{z})$, trained on the same kind of loss,
$\mathcal{L} = \frac1n\sum_i \lVert g_{\boldsymbol\phi}(f_{\boldsymbol\theta}(\mathbf{x}_i)) - \mathbf{x}_i\rVert^2$. There is
no closed form; the reconstructions now lie on a curved $k$-dimensional surface, which can follow the data more closely
than a flat subspace.

**The denoising autoencoder** corrupts the input and keeps the clean target:

$$\mathcal{L}_{\text{DAE}} = \frac1n\sum_i \lVert g_{\boldsymbol\phi}(f_{\boldsymbol\theta}(\tilde{\mathbf{x}}_i)) - \mathbf{x}_i\rVert^2, \qquad \tilde{\mathbf{x}}_i = \mathbf{x}_i + \sigma\boldsymbol\epsilon_i,\ \boldsymbol\epsilon_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d),$$

with fresh noise $\boldsymbol\epsilon_i$ every time an image is seen (the lab also clips $\tilde{\mathbf{x}}$ to $[0, 1]$ so it
is still a valid image). The network cannot just copy its input any more: the input is wrong. To do well it must learn
what clean images look like and move the noisy input towards one. Keep this loss in mind: G1.4's diffusion loss is the
same idea, with many noise levels and the network told which one it is facing.

**The anomaly score** of a new image is its reconstruction error, $s(\mathbf{x}) = \lVert g(f(\mathbf{x})) -
\mathbf{x}\rVert^2$. Choose a threshold from normal data only (the lab uses the 95th percentile of the normal test
errors, so 5% of normal images are flagged by construction) and report AUROC to compare scores without a threshold.

## Worked example by hand

**Four points in 2-D, compressed to one number.** $\mathbf{X}$, shape `(4, 2)`, is already centred:

$$\mathbf{X} = \begin{pmatrix}2 & 2\\ -2 & -2\\ 1 & -1\\ -1 & 1\end{pmatrix}, \qquad \frac{1}{4}\mathbf{X}^\top\mathbf{X} = \frac{1}{4}\begin{pmatrix}4+4+1+1 & 4+4-1-1\\ 4+4-1-1 & 4+4+1+1\end{pmatrix} = \begin{pmatrix}2.5 & 1.5\\ 1.5 & 2.5\end{pmatrix}.$$

Its eigenvalues are $2.5 + 1.5 = 4$ (eigenvector $\mathbf{u} = (1, 1)/\sqrt2$, check: $(2.5 + 1.5, 1.5 + 2.5)/\sqrt2 = 4\mathbf{u}$)
and $2.5 - 1.5 = 1$ (eigenvector $(1, -1)/\sqrt2$). With $k = 1$, PCA keeps $\mathbf{u}$ and its error should be the dropped
eigenvalue, 1.

- **PCA as an autoencoder:** $\mathbf{W}_e = \mathbf{u}$ `(2, 1)`, $\mathbf{W}_d = \mathbf{u}^\top$ `(1, 2)`. Codes
  $z_i = \mathbf{x}_i\mathbf{u}$: $4/\sqrt2 = 2.8284$, $-2.8284$, $0$, $0$. The first two points lie on the line and rebuild
  exactly. The last two get code 0, so $\hat{\mathbf{x}} = (0, 0)$ and each has error $1^2 + 1^2 = 2$. Mean error
  $(0 + 0 + 2 + 2)/4 = 1$. Matches the dropped eigenvalue.
- **Same subspace, different scale:** $\mathbf{W}_e = (\tfrac12, \tfrac12)^\top$, $\mathbf{W}_d = (1, 1)$. Codes $2, -2, 0, 0$;
  reconstructions $z(1, 1)$: $(2, 2)$, $(-2, -2)$, $(0, 0)$, $(0, 0)$. Error 1 again. Different codes, same loss: this is
  the non-uniqueness from the math section ($\mathbf{A} = \sqrt2$ here, up to sign).
- **The wrong subspace:** $\mathbf{W}_e = (1, 0)^\top$, $\mathbf{W}_d = (1, 0)$ keeps only the first coordinate. Errors:
  $2^2$, $2^2$, $1^2$, $1^2$, mean $(4 + 4 + 1 + 1)/4 = 2.5$. Worse, as it must be.

**One gradient by hand.** Take the single example $\mathbf{x} = (2, 2)$ with $\mathbf{W}_e = (1, 0)^\top$ and
$\mathbf{W}_d = (\tfrac12, \tfrac12)$. Then $z = 2$, $\hat{\mathbf{x}} = 2 \cdot (\tfrac12, \tfrac12) = (1, 1)$, residual
$\mathbf{r} = \hat{\mathbf{x}} - \mathbf{x} = (-1, -1)$, loss $1 + 1 = 2$. With $n = 1$ the formulas above give
$\partial\ell/\partial\mathbf{W}_d = 2z\mathbf{r} = (-4, -4)$ and, since $\mathbf{r}\mathbf{W}_d^\top = -\tfrac12 - \tfrac12 = -1$,
$\partial\ell/\partial\mathbf{W}_e = 2\mathbf{x}^\top(-1) = (-4, -4)^\top$. A gradient step *subtracts* these, so both
weights grow along $(1, 1)$: the decoder learns to output bigger values, and the encoder starts to listen to the second
pixel too. Both move towards the subspace $\mathbf{u}$ spans.

**The convolutional autoencoder's shapes** (D1.2's and D2.4's formulas). Encoder: a 3×3 convolution with stride 2 and
padding 1 maps $28 \to \lfloor(28 + 2 - 3)/2\rfloor + 1 = 14$, then $14 \to \lfloor 13/2\rfloor + 1 = 7$. With 32 channels
that is $32 \cdot 7 \cdot 7 = 1568$ numbers, and a linear layer maps them to $k = 16$. The decoder mirrors it: a linear
layer back to 1568, reshape to `(32, 7, 7)`, then 3×3 transposed convolutions with stride 2, padding 1 and
`output_padding` 1: $(7 - 1)\cdot2 - 2 + 3 + 1 = 14$, then $(14 - 1)\cdot2 - 2 + 3 + 1 = 28$. Without `output_padding`
the first gives 13: the forward convolution maps both 13 and 14 to 7, so its reverse has to be told which one you want.
Compression: 784 pixels to 16 numbers, 49 times fewer.

```text
== worked example by hand ==
covariance [[2.5, 1.5], [1.5, 2.5]], eigenvalues [4.0, 1.0]
top eigenvector [0.7071, 0.7071] (sign is arbitrary)
PCA: W_e = u, W_d = u^T            codes [2.8284, -2.8284, 0.0, 0.0]  error 1.0000
W_e = (1/2, 1/2)^T, W_d = (1, 1)   codes [2.0, -2.0, 0.0, 0.0]  error 1.0000
W_e = (1, 0)^T, W_d = (1, 0)       codes [2.0, -2.0, 1.0, -1.0]  error 2.5000
discarded eigenvalue = 1.0000  (PCA's error is the sum of the eigenvalues it drops)
x = [2.0, 2.0]: z = [2.0], x_hat = [1.0, 1.0], residual = [-1.0, -1.0], loss 2.0000
  dl/dW_d = 2 z r^T = [[-4.0, -4.0]];  dl/dW_e = 2 x (r W_d^T) = [-4.0, -4.0]
encoder: 28 -> 14 -> 7 (3x3, stride 2, padding 1); flatten 32 x 7 x 7 = 1568 -> Linear -> 16
decoder: Linear 16 -> 1568 -> (32, 7, 7) -> 14 -> 28 (3x3 transposed, stride 2, padding 1, output_padding 1); without output_padding: 13
compression: 784 pixels -> 16 numbers = 49x fewer
```

## Key plot

![Seven rows of eight Fashion-MNIST images: the test originals (a patterned bag, a sneaker, a pullover, an ankle boot, a dress, a patterned dress, a handbag, a high-top shoe); PCA-16 reconstructions, blurry silhouettes with ghosting; conv autoencoder reconstructions, sharper, with the handbag's handle and the boot's heel; the same images under heavy Gaussian noise; the plain autoencoder's output on the noisy images, smeared and grey; the denoising autoencoder's output, clean silhouettes close to the conv autoencoder's row; and a last row of decoded random codes, which are shapeless bright blobs that are not any garment](img/g1_1_reconstructions_denoising.png)

Rows 2 and 3 spend the same 16 numbers per image; the nonlinear one keeps the handbag's handle and the boot's heel.
Row 5 is the plain autoencoder fed noise it never saw: it tries to reconstruct the noise and produces grey smears.
Row 6 was trained for exactly this and returns clean garments. Row 7 is the same decoder given random codes: blobs.

## From scratch in NumPy

**The data.** 10,000 Fashion-MNIST training images and 2,000 test images, plus 2,000 MNIST digits that play the
anomalies at the end. Pixels are scaled to $[0, 1]$.

```text
== data: Fashion-MNIST and MNIST ==
source: torchvision.datasets.FashionMNIST -> data/fashion_mnist, torchvision.datasets.MNIST -> data/mnist
Fashion-MNIST train (10000, 784), test (2000, 784); MNIST test (2000, 784); pixel range [0.0, 1.0]
mean pixel: Fashion-MNIST 0.2854, MNIST 0.1331; train class counts [1036, 989, 995, 975, 1002, 1010, 977, 1009, 1019, 988]
```

**The linear autoencoder**, trained on 2,000 centred images (full-batch, so every step uses all of them). The training
step is the two gradient formulas from the math section, followed by an Adam update (C3.1) written out by hand:

```python
Z = X @ W_e                          # (n, k): codes
R = Z @ W_d - X                      # (n, d): residuals
g_d = 2 / n * Z.T @ R                # (k, d)
g_e = 2 / n * X.T @ (R @ W_d.T)      # (d, k)
# Adam: m = 0.9 m + 0.1 g;  v = 0.999 v + 0.001 g^2;  W -= lr * m_hat / (sqrt(v_hat) + 1e-8)
```

Why Adam and not plain gradient descent: the loss is almost flat along the directions that separate eigenvector 16 from
eigenvector 17, because their eigenvalues are nearly equal (0.4166 and 0.3913). Plain gradient descent gets the *error*
right quickly but settles the last direction of the subspace far more slowly; Adam's per-parameter step sizes get
there in about 1,000 steps. (The "Try this" cell lets you count how long plain gradient descent takes.)

```text
== linear autoencoder in NumPy versus PCA ==
n = 2000, d = 784, k = 16; total variance 68.1409, kept by PCA 52.0446 (76.4%)
PCA reconstruction error 16.0962 = sum of the 768 discarded eigenvalues 16.0962
eigenvalues 15, 16, 17: 0.4434, 0.4166, 0.3913 (a small gap after 16)
  step   250: error 16.2304, principal angles to PCA: median 0.49 deg, max 39.18 deg
  step   500: error 16.1042, principal angles to PCA: median 0.09 deg, max 14.41 deg
  step  1000: error 16.0969, principal angles to PCA: median 0.03 deg, max 0.97 deg
  step  1500: error 16.0965, principal angles to PCA: median 0.01 deg, max 0.09 deg
linear autoencoder error 16.0965 vs PCA 16.0962 (ratio 1.00002)
best |cosine| of each decoder vector with any single principal direction: [0.43, 0.44, 0.51, 0.59, 0.63, 0.52, 0.42, 0.44, 0.46, 0.54, 0.49, 0.55, 0.46, 0.61, 0.43, 0.6]
decoder vectors orthogonal? max |cosine| between two of them 0.077; norms 0.978 to 1.053
```

Read it in three steps:

- **The error matches PCA** to 5 significant figures (16.0965 against 16.0962), and PCA's error is exactly the sum of
  the 768 dropped eigenvalues, as the math said.
- **The subspace matches too.** After 1,500 steps every principal angle between the decoder's row space and PCA's top-16
  space is under 0.1°. Note the step-500 line: the error was within 0.05% of the optimum while one direction was still
  14° off. A loss that looks converged does not mean the weights are.
- **The individual vectors are not the principal components.** Each decoder vector's best match with any single
  principal direction has a cosine of only 0.42–0.63: each one is a mixture of several components. Nothing in the loss
  asks for PCA's ordering or orthogonality. (They happen to come out nearly orthogonal and of length about 1 here,
  because Adam started from small random weights and stopped once the error was flat; there is no force pushing them
  there, and a different seed gives a different mixture.)

## With scikit-learn, scipy and PyTorch

**The checks.** scikit-learn's `PCA` (exact SVD solver; its default `"auto"` solver may switch to a randomized one,
which is close but not equal) gives the same error, and `scipy.linalg.subspace_angles` gives the same angles as the
QR-plus-SVD function above:

```text
== checked against scikit-learn PCA and scipy ==
scikit-learn PCA error 16.0962: matches the SVD: OK
scipy.linalg.subspace_angles: max 0.0905 deg: matches mine: OK
```

**A convolutional autoencoder** with the shapes worked out above, trained for 20 epochs on the 10,000 training images
with Adam ($10^{-3}$) and per-pixel MSE. The bottleneck `Linear` has no activation (a ReLU there would let code
dimensions die at 0); the last layer is a sigmoid so outputs are valid pixel values.

```python
self.encoder = nn.Sequential(
    nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),     # (B, 16, 14, 14)
    nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),    # (B, 32, 7, 7)
    nn.Flatten(), nn.Linear(32 * 7 * 7, k))                  # (B, 16)
self.decoder = nn.Sequential(
    nn.Linear(k, 32 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (32, 7, 7)),
    nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),   # (B, 16, 14, 14)
    nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid()) # (B, 1, 28, 28)
```

```text
== convolutional autoencoder in PyTorch ==
shape trace: Conv2d (16, 14, 14), Conv2d (32, 7, 7), Linear (16,), Linear (1568,), Unflatten (32, 7, 7), ConvTranspose2d (16, 14, 14), ConvTranspose2d (1, 28, 28)
parameters: 61,329
train MSE per pixel by epoch: 0.1009 0.0355 0.0260 0.0226 0.0207 0.0196 0.0187 0.0180 0.0174 0.0170 0.0165 0.0162 0.0158 0.0156 0.0153 0.0151 0.0148 0.0146 0.0145 0.0143
test error per image (summed squared, 2000 images): PCA-16 15.9372, conv autoencoder 11.3570, mean image 67.6537
```

The test error is per image, summed over pixels, in the same units as the NumPy part. Predicting the mean image scores
67.7; PCA with 16 numbers 15.9; the conv autoencoder with 16 numbers 11.4, about 29% lower. That gap is what the
nonlinearity buys: the same budget, a curved surface instead of a flat one. The training curve is still falling at
epoch 20, so more epochs would probably widen the gap; PCA has nothing left to gain.

**The denoising autoencoder** is the same network trained on inputs with $\sigma = 0.4$ Gaussian noise (clipped to
$[0, 1]$), targets clean:

```text
== denoising autoencoder ==
noise: N(0, 0.4^2) per pixel, clipped to [0, 1]; train MSE by epoch: 0.1072 0.0443 0.0296 0.0262 0.0243 0.0230 0.0221 0.0215 0.0209 0.0205 0.0201 0.0197 0.0195 0.0192 0.0190 0.0187 0.0186 0.0184 0.0182 0.0180
noisy input itself                     error vs the clean image  66.5137
plain autoencoder on noisy input       error vs the clean image  34.2095
denoising autoencoder on noisy input   error vs the clean image  14.1918
plain autoencoder on clean input       error vs the clean image  11.3570
denoising autoencoder on clean input   error vs the clean image  14.9739
```

- The noise is heavy: the noisy image is as far from the clean one (66.5) as the mean image is.
- The plain autoencoder halves that error by accident (its bottleneck cannot store noise), but it was never taught to
  remove noise and returns smears (34.2).
- The denoising autoencoder gets 14.2, close to what the plain one achieves on *clean* inputs (11.4).
- There is a price: on clean inputs the denoiser is worse (15.0 against 11.4). It learned to remove noise that is not
  there, which blurs fine detail. A denoiser is trained for one noise level; G1.4 gives the network the noise level as
  an input precisely so that one network can handle all of them.

**Using the code.** Two ways the 16 numbers are useful without any generation:

```text
== using the code: k-NN on 16 numbers and anomaly detection ==
5-NN test accuracy on raw pixels (784)         0.8305
5-NN test accuracy on PCA codes (16)           0.8175
5-NN test accuracy on autoencoder codes (16)   0.8415
reconstruction error, conv autoencoder: Fashion-MNIST test mean 11.3570, MNIST mean 36.7064
AUROC, MNIST digits as anomalies: conv autoencoder 0.9801, PCA-16 0.9702
threshold at the 95th percentile of normal errors (24.2172): flags 90.3% of MNIST, 5.0% of Fashion-MNIST
mean error by Fashion-MNIST class: T-shirt 9.7 Trouser 6.5 Pullover 11.6 Dress 10.5 Coat 9.9 Sandal 16.4 Shirt 11.1 Sneaker 9.0 Bag 16.9 Ankle boot 11.2
```

- **k-NN (B2.3)** on 16 autoencoder numbers is slightly *better* than on all 784 pixels (0.842 against 0.831) and
  49 times cheaper per distance. The autoencoder never saw a label; its code still groups garments by type, because
  similar garments need similar codes to be rebuilt well. PCA's 16 numbers do a little worse than raw pixels. These are
  single runs on 2,000 test images, so differences of a point are about the size of the noise (a 95% interval on
  0.84 with 2,000 items is about ±0.016, A6.2).
- **Anomaly detection (B5.6).** Digits rebuild badly through a garment autoencoder (mean error 36.7 against 11.4), so
  the error separates them with AUROC 0.98. At a threshold that flags 5% of normal images, 90% of digits are caught.
  PCA's error is almost as good (0.970): for anomalies this different, a simple score works. The per-class line is the
  caveat: sandals and bags, the classes with the most varied shapes, rebuild worst, so they are the normal images a
  threshold flags first. An anomaly score is partly a "rare or complex shape" score.

**Decoding random codes.** The test of whether this is a generator. Draw 2,000 codes from a Gaussian with the same
mean and standard deviation as the real codes, per dimension, decode them, and ask a pixel classifier (logistic
regression trained on the real images, used only as a judge) how sure it is of what it sees:

```text
== decoding random codes ==
pixel classifier (logistic regression) test accuracy 0.8395
real test images         classifier confidence: mean 0.873, share above 0.9 63.4%
decoded real test codes  classifier confidence: mean 0.840, share above 0.9 58.8%
decoded random codes     classifier confidence: mean 0.741, share above 0.9 33.7%
distance to the nearest training code: real test codes median 4.89, random codes median 19.52 (4.0x farther)
```

Decoded *real* codes are nearly as recognizable as the originals (0.840 against 0.873; the drop is the blur). Decoded
*random* codes are not: only a third are confidently anything, and the last row of the key plot shows why. The
distance line explains it: a real test image's code lands about 4.9 units from the nearest training code, a random one
about 19.5. The real codes occupy a thin, curved region of the 16-dimensional space; a Gaussian that only matches
each dimension's mean and spread ignores how the dimensions move together, so almost all of its samples fall outside
that region, where the decoder was never trained to produce anything sensible. (A classifier must output *some* class, so even its 0.74 overstates how garment-like
the blobs are; look at the images, not only the number.)

## In practice

- **When to use it:** compression of data for a downstream model (the 16 codes as features); denoising when you can
  simulate the corruption (noise, blur, missing pixels); reconstruction-error anomaly detection on images, sensor traces
  or logs when anomalies are rare and unlabelled; and as the compressor inside a larger generative system (G2.4). For
  plain dimensionality reduction on tabular data, try PCA first: it is exact, fast and nearly as good, as the lab shows.
- **Failure modes:**
  - *Using it as a generator.* Decoding random codes gives mush because the code space has holes. Use a VAE (G1.2) or a
    diffusion model (G1.4). You notice by decoding a few random points before promising "synthetic data".
  - *Too wide a bottleneck.* With $k$ close to $d$ (or an over-powerful decoder) the network learns something close to
    the identity and the code is useless as a representation, while the reconstruction loss looks excellent. Check the
    code on a downstream task (k-NN, a linear probe), not just the loss.
  - *Anomaly scores that only measure complexity.* Some anomalies are *simpler* than normal data and rebuild well (a
    blank image rebuilds almost perfectly); some normal classes rebuild badly (bags here). Validate on real anomalies
    and inspect the top-flagged normal items, per class.
  - *A denoiser trained on the wrong noise.* Trained on Gaussian noise, it may do nothing useful for blur or JPEG
    artefacts, and it degrades clean inputs. Train on the corruption you will see.
  - *Comparing errors across scalings.* Sum versus mean over pixels, $[0, 1]$ versus $[0, 255]$: say which.
- **Defaults that work:** strided convolutions down, transposed convolutions (or upsample + convolution) up; no
  activation at the bottleneck; sigmoid output with MSE or BCE for images in $[0, 1]$; Adam at $10^{-3}$; a bottleneck
  of 16–64 for 28×28 images; for anomaly detection, a threshold from a held-out set of normal data and AUROC reported
  next to a PCA baseline.

## Exercises

Save your work to `my-work/G/g1_1_autoencoders.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Five centred points in 2-D: $(3, 0)$, $(-3, 0)$, $(0, 0)$, $(0, 1)$ and $(0, -1)$. Compute the covariance, its eigenvalues, and the error of the best $k = 1$ linear autoencoder. Which
   direction does it keep? (b) For $\mathbf{x} = (1, 3)$, $\mathbf{W}_e = (1, 1)^\top$ and $\mathbf{W}_d = (1, 0)$, compute
   $z$, $\hat{\mathbf{x}}$, the loss and both gradients; say in words which way each weight moves after one gradient
   step. (c) Give an encoder–decoder pair, different from PCA's, with exactly the same error on the 5 points of (a).
   (d) A convolutional encoder for 32×32 colour images uses three 4×4 convolutions with stride 2 and padding 1, with 32,
   64 and 128 channels, then a linear layer to 64 numbers. Give every shape, and the parameter count of the linear
   layer (with bias).
2. **Code:** Starting from the lab, train the convolutional autoencoder with bottleneck sizes $k \in \{2, 4, 8, 16, 32,
   64\}$, keeping everything else fixed. For each, record the test reconstruction error, PCA's error at the same $k$, and
   the 5-NN accuracy on the codes. Plot the errors against $k$ (log scale) and the accuracy against $k$. Where does the
   autoencoder's advantage over PCA grow and where does it shrink? Then, with $k = 2$, decode 100 points drawn from
   $\mathcal{N}(\mathbf{0}, \mathbf{I}_2)$ scaled to the spread of the real codes, and show them next to 100 decoded
   real codes. Describe what goes wrong.
3. **Think:** A factory wants to detect defective parts from camera images. They have 50,000 images of good parts and
   40 images of known defects. A colleague proposes an autoencoder trained on good parts with a threshold on
   reconstruction error. Say how you would choose $k$ and the threshold without overfitting to the 40 defects, how you
   would report performance, which kinds of defects this method will miss and why, and what you would monitor once it
   is deployed.

## Takeaways

1. An autoencoder learns a short code by reconstructing its input through a bottleneck; no labels are needed.
2. A linear autoencoder's best error equals PCA's, $\sum_{j > k}\lambda_j$, and its decoder spans PCA's top-$k$ subspace
   (principal angles under 0.1° in the lab), but its individual vectors are arbitrary mixtures, because only the product
   $\mathbf{W}_e\mathbf{W}_d$ matters.
3. A nonlinear (convolutional) autoencoder at the same $k = 16$ reconstructs better than PCA (11.4 against 15.9), and its
   codes are good features (5-NN 0.842 on 16 numbers against 0.831 on 784 pixels).
4. A denoising autoencoder is trained on corrupted inputs and clean targets; it removes the noise it was trained on and
   slightly blurs clean inputs. Diffusion models are built from this idea.
5. Reconstruction error is a usable anomaly score (AUROC 0.98 for digits against garments), but an autoencoder is not
   a generator: its code space has holes, which is the problem G1.2 solves.

**What builds on this:** [G1.2](g1_2_vae.md) (the VAE: a probabilistic bottleneck you can sample from);
[G1.4](g1_4_diffusion_ddpm.md) (diffusion: denoising at every noise level); [G2.4](g2_4_latent_diffusion_guidance.md)
(latent diffusion runs inside an autoencoder's code space); P10.

**References:** G. E. Hinton, R. R. Salakhutdinov, "Reducing the Dimensionality of Data with Neural Networks", Science
313, 2006. P. Baldi, K. Hornik, "Neural networks and principal component analysis: learning from examples without local
minima", Neural Networks 2(1), 1989 (the linear autoencoder and PCA). P. Vincent, H. Larochelle, Y. Bengio,
P.-A. Manzagol, "Extracting and Composing Robust Features with Denoising Autoencoders", ICML 2008. I. Goodfellow,
Y. Bengio, A. Courville, *Deep Learning*, MIT Press 2016, chapter 14. H. Xiao, K. Rasul, R. Vollgraf, "Fashion-MNIST",
2017, arXiv:1708.07747 (VERIFY link).
