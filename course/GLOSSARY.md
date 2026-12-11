# Glossary

Every term in `COURSE_OUTLINE.md`, with a one-line definition and the topic id where it is taught
(the first id is the main lesson; later ids are where it comes back in depth). Written 2026-10-16.
Lessons use these words with these meanings; a lesson that introduces a new term adds it here in the
same commit. Notation follows `STYLE_GUIDE.md`.

Jump to: [A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) ·
[J](#j) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) ·
[T](#t) · [U](#u) · [V](#v) · [W](#w) · [X–Z](#xz)

## A

| Term | Definition | Taught in |
|---|---|---|
| Absmax quantization | Quantization that sets the scale from the largest magnitude in a group, $s = \max_i \lvert w_i \rvert / q_{\max}$, and stores the integers $\mathrm{round}(w_i / s)$. | F3.4 |
| Action value | The expected return from taking action $a$ in state $s$ and following $\pi$ afterwards, $Q^\pi(s, a)$; acting greedily on $Q^*$ needs no model. | H1.1, H1.3 |
| Activation outlier | One of a few hidden-state channels whose values are tens of times larger than the rest; they make low-bit activation quantization lossy. | F3.4 |
| Active unit | A VAE latent dimension whose posterior mean varies across inputs, $\operatorname{Var}_{\mathbf{x}}[\mu_j(\mathbf{x})] > 0.01$; a dimension that ignores the input is pinned at the prior. | G1.2 |
| Adapter (LoRA) | The small set of trained LoRA matrices $\mathbf{A}$, $\mathbf{B}$ for one task, saved apart from the frozen base model; it only fits the exact base weights it was trained against. | J1.3 |
| Adapter merge | Folding a LoRA update into the frozen weight, $\mathbf{W}' = \mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$: the same function as one ordinary matrix, so no extra latency. | J1.3 |
| Adaptive KL controller | Adjusting the RLHF KL coefficient $\beta$ after each iteration so the measured KL tracks a target (Ziegler et al., 2019). | H2.3 |
| Additive attention | Bahdanau's attention score $e_i = \mathbf{v}^\top\tanh(\mathbf{W}_s\mathbf{s} + \mathbf{W}_h\mathbf{h}_i)$: a one-hidden-layer network that scores how well encoder state $\mathbf{h}_i$ matches decoder state $\mathbf{s}$. | E2.4 |
| AlexNet | The 8-layer CNN (Krizhevsky, Sutskever, Hinton, 2012) that won ImageNet 2012 by a wide margin using GPUs, ReLU, dropout and data augmentation. | D1.3 |
| All-gather | A collective operation in which every worker contributes a piece and every worker receives all the pieces; the second half of a ring all-reduce. | C4.4 |
| All-reduce | A collective operation in which every worker contributes an array and every worker receives their sum (or mean); how data-parallel training averages gradients. | C4.4 |
| Amortized inference | Training one encoder network to output the approximate posterior for any input, instead of fitting a separate distribution per data point. | G1.2 |
| Ancestral sampling | Sampling each variable from its distribution given its parent, in order; in a DDPM, $\mathbf{x}_{t-1} \sim p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ for $t = T, \dots, 1$. | G1.4 |
| Anisotropy (embeddings) | Embedding vectors crowding into a narrow cone, so even unrelated texts have a high cosine; raw BERT pooling has it, contrastively trained embedders much less. | I2.1 |
| Anomaly detection (autograd) | `torch.autograd.set_detect_anomaly(True)`: checks every backward function for NaN and names the first one that produced it, with the forward traceback; slow, so used only on a short replay. | C4.3 |
| Approximate KL (PPO) | $\mathbb{E}[(\rho - 1) - \log\rho]$ over sampled actions: a never-negative estimate of $D_{\mathrm{KL}}(\pi_{\text{old}} \,\|\, \pi_\theta)$ logged to see how far an update moved the policy. | H2.2 |
| Arithmetic intensity | FLOPs performed per byte moved to or from memory; low intensity makes an operation memory-bound, high intensity compute-bound. | C4.1 |
| A/B test | A randomized experiment that splits users between two variants and tests whether a metric differs. | A6.3b |
| Accuracy | The fraction of predictions that are correct; misleading when classes are imbalanced. | B4.1 |
| Activation function | The elementwise non-linearity applied after a layer's linear map (ReLU, sigmoid, tanh, GELU). | C1.1 |
| Actor–critic | An RL method with a policy (actor) and a learned value function (critic) that reduces the variance of policy gradients. | H2.2 |
| Adam | An optimizer that scales each parameter's step by running estimates of the gradient's mean and squared magnitude. | C3.1 |
| AdamW | Adam with weight decay applied directly to the weights instead of through the gradient. | C3.1 |
| Adjusted Rand index (ARI) | Agreement between two clusterings of the same points, counted over pairs and corrected for chance: 1 = identical up to relabelling, about 0 = random. | B5.1, B5.2 |
| Advantage | How much better an action is than the policy's average in that state: $A(s, a) = Q(s, a) - V(s)$. | H2.2 |
| Affine map | A linear map followed by a shift, $f(\mathbf{x}) = \mathbf{A}\mathbf{x} + \mathbf{b}$; a dense layer before its activation. | A2.1, C1.1 |
| Agent (LLM) | An LLM in a loop that chooses tools, observes their results and decides the next step until a task is done. | I3.1 |
| Alert budget | The number of alerts reviewers can handle per period; it sets the threshold of an anomaly detector. | B5.6 |
| Alerting | Automatically notifying a person when a monitored metric crosses a threshold. | J2.2 |
| Alignment | Making a model's behaviour match what its developers and users intend, including refusing harmful requests. | F3.3 |
| Alternative hypothesis | $H_1$: the claim a test looks for evidence of, such as "the two means differ". | A6.3a |
| Anomaly detection | Finding examples that differ markedly from the bulk of the data. | B5.6 |
| Anscombe's quartet | Four small datasets with identical means, variances, correlation and regression line but completely different plots. | A6.1 |
| ARIMA | AutoRegressive Integrated Moving Average: a classical time-series model built from lags, differencing and past errors. | B6.4 |
| Array (NumPy) | A block of numbers of one dtype with a shape; NumPy's core data structure. | A1.2 |
| Artifact (MLOps) | A file produced by a run, such as a model, a plot or a dataset snapshot, stored with the run that made it. | J1.1 |
| Associativity (matrix product) | $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$: the bracketing changes the cost, not the result. | A2.2 |
| Attention | A mechanism that computes a weighted average of values, with weights from how well a query matches each key. | E2.4, F1.1 |
| Attention weights | The softmax of the attention scores over the unmasked positions: non-negative and summing to 1; plotted as output step × input position they form an attention map. | E2.4, F1.1 |
| Augmentation | Creating modified training examples (flips, crops, colour shifts) so a model learns invariances and overfits less. | D2.2 |
| Augmented matrix | A matrix with extra columns appended, such as $[\mathbf{A} \mid \mathbf{b}]$ or $[\mathbf{A} \mid \mathbf{I}]$, so row operations act on both parts. | A2.2, A2.3 |
| Autocast | PyTorch's context manager that runs selected operations in a lower-precision dtype for mixed precision. | C4.2 |
| Autoencoder | A network trained to reconstruct its input through a narrow bottleneck, learning a compressed representation. | G1.1 |
| Autograd | Automatic differentiation: recording operations on a graph and applying the chain rule backward to get gradients. | C1.3, C2.1 |
| Autoregressive (AR) term | In ARIMA, a term that makes the next value of the (differenced) series a linear function of its own recent values. | B6.4 |
| Average pooling | Pooling that outputs the mean of each window; its gradient spreads equally over the window. | D1.2 |
| Average precision | $\sum_k (R_k - R_{k-1})P_k$: precision averaged over the positives in score order; the usual PR-AUC estimate, with the prevalence as its baseline. | B4.1 |
| Axis | One dimension of an array; axis 0 runs down the rows, axis 1 across the columns. | A1.2 |
| Anchor box | A preset box (one of several sizes and aspect ratios at each feature-map position) that a detector scores and adjusts with predicted offsets. | D2.3 |
| Analogy (word vectors) | Answering "a is to b as c is to ?" with the word nearest by cosine to b − a + c, excluding a, b and c; a fragile benchmark for embeddings. | E1.3 |
| Agent budget | The limits on one agent run (model calls, total tokens, cost, wall-clock time); each ends the run with its own stop reason when it fires. | I3.1 |
| Attack success rate (ASR) | The share of prompt-injection test runs in which the attack worked (a forbidden tool called, a secret leaked, data changed); reported with an interval. `[RAI]` | I3.3, I4.2 |

## B

| Term | Definition | Taught in |
|---|---|---|
| Back-of-envelope sizing | A quick estimate of cost, latency and capacity from a few inputs (requests a day, tokens per call, price, speed), done before building, to rule designs in or out. | L1.1 |
| Baseline (RL) | A quantity $b(s)$ subtracted from the return in a policy gradient; it lowers variance without bias as long as it does not depend on the action. | H2.1 |
| Batch API | A provider endpoint that takes many requests at once and returns the results within hours, at a discount; for offline work such as eval runs and backfills. | I4.3 |
| Beta-VAE (β-VAE) | A VAE whose loss multiplies the KL term by β: larger β gives codes closer to the prior and worse reconstructions. | G1.2 |
| bfloat16 (bf16) | A 16-bit float with float32's 8 exponent bits and 7 significand bits: float32's range, about 2 decimal digits of precision; trains without loss scaling. | C4.2 |
| Back substitution | Solving an upper-triangular system from the last equation up. | A2.3 |
| Backpropagation | Computing every parameter's gradient by applying the chain rule backward through the network. | C1.2 |
| Backpropagation through time (BPTT) | Backpropagation through an RNN unrolled over the time steps of a sequence. | E2.1 |
| Backward stable | An algorithm whose computed answer is the exact answer to a problem within rounding of yours; its residual stays at rounding level (`np.linalg.solve`). | A3.4 |
| Bag-of-words | Representing a text by the counts of its words, ignoring their order. | E1.2 |
| Bagging | Bootstrap aggregating: training models on bootstrap resamples and averaging their predictions. | B3.2 |
| Base model | A pretrained language model before instruction tuning: it continues text instead of answering. | F3.4, F3.1 |
| Base rate | The prior probability of a condition in the population, before any evidence. | A5.3 |
| Base value (SHAP) | The average prediction over the background data, $v(\varnothing)$; a prediction's SHAP values add up to the prediction minus this. | B3.4 |
| Baseline | The simplest reasonable model or rule that a real model must beat to be worth deploying. | B1.1 |
| Batching (serving) | Grouping several requests into one model call to raise throughput. | J2.1, I4.3 |
| BatchNorm | Normalizing each feature over the batch, then applying a learned scale and shift. | C3.4 |
| Bayes' theorem | $P(A \mid B) = P(B \mid A)\,P(A) / P(B)$: how to update a belief with evidence. | A5.3 |
| Bayesian inference | Treating parameters as random variables and computing their posterior distribution given data. | A6.5 |
| Bayesian optimization | Hyperparameter search that fits a model of the score and picks the next trial where it looks most promising. | B4.3 |
| BCa interval | Bias-corrected and accelerated bootstrap interval: percentiles shifted and stretched to correct for bias and skew; SciPy's default. | A6.2 |
| Beam search | Decoding that keeps the $k$ most probable partial sequences at each step. | E2.3, F2.4 |
| Bellman equation | The recursive relation between a state's value and the values of the states that follow it. | H1.1 |
| Benjamini–Hochberg procedure | Reject the $k$ smallest of $m$ p-values, $k$ the largest with $p_{(k)} \le k\alpha/m$; controls the false discovery rate. | A6.3b |
| Bernoulli distribution | The distribution of a single yes/no outcome with success probability $p$. | A5.2 |
| BERT | An encoder-only transformer pretrained with masked language modelling. | F2.1 |
| Bessel's correction | Dividing by $n - 1$ instead of $n$ in a sample variance or covariance so it is unbiased; `ddof=1` in NumPy and pandas. | A3.3, A5.1 |
| Beta-binomial distribution | The number of successes in $m$ trials when the rate itself is Beta-distributed; the posterior predictive of the Beta–Binomial model. | A6.5 |
| Beta distribution | A density on $[0, 1]$, $\propto \theta^{a-1}(1 - \theta)^{b-1}$, with mean $a/(a + b)$; the conjugate prior for a rate. | A6.5 |
| Bi-encoder | A model that encodes the query and each document separately into vectors compared by a dot product, so document vectors can be precomputed and indexed; the retriever in RAG. | I2.1, I2.3 |
| Bias (statistical) | The systematic gap between an estimator's or model's expected value and the truth. | B4.5 |
| Bias (fairness) | Systematically different model behaviour or errors across groups of people. | B4.6 |
| Bias correction (Adam) | Dividing Adam's zero-initialized moment estimates by $1 - \beta^t$ so they are unbiased early on; without it the first steps are several times too large. | C3.1 |
| Bias model (recommenders) | The baseline rating prediction $\mu + b_u + b_i$: global mean plus a user and an item offset, estimated as damped means. | B6.1 |
| Bias–variance trade-off | Test error splits into bias (too simple), variance (too sensitive to the training set) and noise. | B4.5 |
| BIC | Bayesian information criterion, $-2\ell(\hat{\boldsymbol{\theta}}) + p\log n$: log-likelihood penalized by the number of parameters $p$; lower is better; used to choose $K$ for a GMM. | B5.3 |
| Bidirectional RNN | Two RNNs, one reading left to right and one right to left, with their states concatenated so each position's state summarizes both sides. | E2.4 |
| Bigram language model (character) | Predicts the next character from the current one only, using smoothed counts of adjacent pairs; the baseline every character model must beat. | E2.1 |
| Binary cross-entropy with logits | Log-loss computed straight from the logit as $\max(z, 0) - yz + \log(1 + e^{-\lvert z\rvert})$, finite for any $z$ (PyTorch `BCEWithLogitsLoss`). | C1.4 |
| Binomial distribution | The number of successes in $n$ independent Bernoulli trials. | A5.2 |
| Bit | The unit of information with $\log_2$: the surprise of one fair coin flip. | A6.4 |
| Bits per byte | Total negative log-likelihood of a text in bits divided by its UTF-8 bytes; unlike perplexity per token, it does not depend on the tokenizer, so it compares language models fairly. | F2.2 |
| Block bootstrap | Resampling blocks of consecutive rows (or whole users) so that correlated data keeps its dependence. | A6.2 |
| BM25 | A lexical ranking score: a sum over query terms of IDF times a saturating, length-normalized term frequency, with parameters $k_1 \approx 1.2$ and $b = 0.75$. | I2.2 |
| Bonferroni correction | Testing each of $m$ hypotheses at $\alpha / m$ to control the chance of any false positive. | A6.3b |
| Boolean mask | An array of True/False values that selects the matching entries of an array or rows of a DataFrame. | A1.2, A1.3 |
| Bootstrap | Estimating the uncertainty of a statistic by recomputing it on resamples drawn with replacement. | A6.2, B3.2 |
| Bootstrapping (RL) | Building a learning target from the current estimate of the next state's value, as in $r + \gamma\max_{a'}Q(s', a')$, instead of waiting for the full return. | H1.3, H1.4 |
| Border point | In DBSCAN, a non-core point within $\varepsilon$ of a core point; it joins that core's cluster. | B5.2 |
| Bottleneck (autoencoder) | The narrowest layer of an autoencoder; its small width forces the network to learn a compressed code. | G1.1 |
| Bottleneck (seq2seq) | The limit of squeezing a whole input into one fixed-size context vector: accuracy falls as inputs get longer. | E2.3, E2.4 |
| Bottleneck block | A residual block of 1×1 (reduce channels), 3×3, 1×1 (restore channels) convolutions, so the 3×3 runs at a quarter of the width; used in ResNet-50 and deeper. | D1.3 |
| Box–Muller transform | Turning two uniform numbers into two independent standard normals through a random radius $\sqrt{-2\log u_1}$ and angle $2\pi u_2$. | A5.2 |
| BPE (byte-pair encoding) | A subword tokenizer that repeatedly merges the most frequent adjacent pair of symbols. | F1.3 |
| Bradley–Terry model | $P(a \succ b) = \sigma(r_a - r_b)$: the probability that one item is preferred over another, from the difference of their scores. | F3.2, H2.3 |
| Break-even volume | The number of requests $N^* = F / (c_a - c_b)$ after which an option with a one-off cost $F$ and a lower per-request cost $c_b$ becomes cheaper in total than one with per-request cost $c_a$. | J1.4, L1.1 |
| Breakdown point | The share of values that can be replaced by garbage before a statistic can be pushed arbitrarily far: 0 for the mean, 50% for the median. | A6.1 |
| Brier score | The mean squared error of predicted probabilities, $\frac1n\sum(\hat{p}_i - y_i)^2$; a proper scoring rule, baseline $\pi(1 - \pi)$. | B4.1 |
| Broadcasting | NumPy's rule for combining arrays of different shapes by virtually repeating size-1 axes. | A1.2, C1.3 |
| Buffer (PyTorch) | A tensor registered on an `nn.Module` with `register_buffer`: saved in the `state_dict` and moved by `.to()`, but not trained (batch norm's running statistics). | C2.1 |
| Backward hook | A function registered with `module.register_full_backward_hook` that PyTorch calls during `backward()` with the gradients of the module's outputs and inputs; Grad-CAM uses it to read the gradient of a class score with respect to a layer's output. | D2.5 |
| BatchNorm trap | Freezing a backbone's weights but leaving it in `train()` mode, so BatchNorm's running statistics keep updating on the new data and change the "frozen" features. | D2.1 |
| Box regression | Predicting offsets $(t_x, t_y, t_w, t_h)$ that move and rescale an anchor or proposal into the final box. | D2.3 |
| Byte-level BPE | BPE whose base vocabulary is the 256 byte values, so any UTF-8 text can be encoded and nothing is ever out of vocabulary; unseen scripts fall back to one token per byte. | F1.3 |
| Behavioural test (CheckList) | A test of what a model does on constructed inputs rather than its aggregate score: minimum functionality, invariance and directional tests (Ribeiro et al., 2020). | J2.3 |

## C

| Term | Definition | Taught in |
|---|---|---|
| Cache invalidation | Removing cached entries when what they were built from changes, for example deleting every cached answer that cited a re-ingested chunk. | I4.4 |
| Cassette (record and replay) | A file of recorded model responses keyed by a hash of each exact request; replaying it reproduces an evaluation with no model calls, and a changed request misses. | I1.2 |
| Cell state | The LSTM's memory vector $\mathbf{c}_t$, updated additively: $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \mathbf{g}_t$. | E2.2 |
| Character-level language model | A language model whose tokens are single characters: it predicts the next character from the previous ones. | E2.1 |
| Class token | A learned vector prepended to a ViT's patch tokens; its output after the encoder summarizes the image for the classifier head. | G2.1 |
| Clip fraction | The share of samples in a PPO update whose ratio is outside $[1 - \epsilon, 1 + \epsilon]$, i.e. where the clip is active. | H2.2 |
| Clipped surrogate objective | PPO's $\min(\rho A, \operatorname{clip}(\rho, 1 - \epsilon, 1 + \epsilon)A)$: removes the incentive to move an action's probability by more than $\epsilon$ in one update. | H2.2 |
| Cohen's kappa | Agreement between two raters beyond chance, $\kappa = (p_o - p_e)/(1 - p_e)$; 1 is perfect, 0 is chance. Used to validate an LLM judge against human labels. | I2.4, L1.2 |
| Compute-bound | An operation limited by the hardware's arithmetic rate, because it does many FLOPs per byte it reads (a large matrix multiply). | C4.1 |
| Cache (backprop) | Values saved during the forward pass (inputs, activations) that the backward pass needs to compute local derivatives. | A4.3 |
| Caching (LLM) | Reusing earlier results instead of paying for a new model call; see exact, prompt and semantic caching. | I4.4 |
| Calibration | Whether predicted probabilities match observed frequencies (of cases predicted 0.8, about 80% are positive). | B4.1 |
| Canary rollout | Sending a small share of live traffic to a new model version before a full rollout. | J2.4 |
| Candidate generation | The first, high-recall stage of retrieve-then-rank, which narrows a large catalogue to a few hundred items cheaply. | B6.2 |
| CART | Classification And Regression Trees: grow a tree greedily by trying every feature and threshold and keeping the split with the lowest weighted child impurity. | B3.1 |
| Catalogue coverage | The share of all items that appear in at least one user's recommendation list. | B6.2 |
| Catastrophic cancellation | Losing most significant digits by subtracting two large, nearly equal floating-point numbers. | A3.4, A3.3 |
| Categorical distribution | The distribution of one draw from $K$ classes with probabilities $p_1, \dots, p_K$. | A5.2 |
| Categorical encoding | Turning category labels into numbers: one-hot, ordinal or target encoding. | B1.3 |
| Cauchy distribution | A heavy-tailed distribution with no mean; its running sample mean never settles. | A5.4 |
| Causal masking | Blocking attention to future positions so each token sees only earlier ones. | F1.1 |
| Centering | Subtracting each column's mean so every feature has mean 0; required before computing covariance or PCA. | A3.3 |
| Central difference | $(f(x + h) - f(x - h)) / 2h$: a derivative estimate whose truncation error shrinks like $h^2$. | A4.1 |
| Central limit theorem (CLT) | The mean of many independent draws is approximately Gaussian, whatever the original distribution. | A5.4 |
| Centroid | The mean of the points in a cluster; k-means represents each cluster by it. | B5.1 |
| Chain rule | The derivative of a composition is the product of the derivatives of its parts. | A4.3 |
| Chained assignment | Assigning through two indexing steps (`df[m]["c"] = v`); does nothing under copy-on-write. | A1.3 |
| Chaining | Single linkage's failure mode: a thin trail of points links distinct groups into one cluster. | B5.2 |
| Channel (feature map) | One 2-D slice of a convolutional activation tensor $(N, C, H, W)$; the input image has 3 (RGB), and each output channel comes from one kernel. | D1.1 |
| Characteristic polynomial | $\det(\mathbf{A} - \lambda\mathbf{I})$, a polynomial in $\lambda$ whose roots are the eigenvalues of $\mathbf{A}$. | A3.1 |
| Chat template | The exact text format that wraps system, user and assistant messages for a given model. | F3.1 |
| Chebyshev's inequality | $P(\lvert X - \mu\rvert \ge \varepsilon) \le \sigma^2/\varepsilon^2$: a bound on straying from the mean that holds for any distribution. | A5.4 |
| Checkpoint (training) | A saved file with everything needed to resume training exactly: model and optimizer `state_dict`s, scheduler, epoch and every random generator's state. | C2.3 |
| Checkpointing (gradient) | Saving memory by recomputing some activations during the backward pass instead of storing them. | C4.2 |
| Chinchilla (compute-optimal) | The finding that, for a fixed compute budget, parameters and training tokens should grow together. | F2.3 |
| Chi-square test | A test of whether observed counts in categories differ from the counts expected under independence. | A6.3a |
| Cholesky decomposition | Writing a symmetric positive-definite matrix as $\mathbf{L}\mathbf{L}^\top$ with $\mathbf{L}$ lower triangular. | A3.4 |
| Chord | The straight segment joining two points on a function's graph. | A4.5 |
| Chunking | Splitting documents into pieces small enough to embed and retrieve. | I2.1 |
| CI for ML | Continuous integration that also runs data tests, model tests and evals before a change can merge. | J2.3 |
| Citation (RAG) | Pointing each claim in a generated answer to the retrieved source it came from. | I2.3 |
| Class imbalance | One class is much rarer than the others, so accuracy and default thresholds mislead. | B4.4 |
| Class weights | Weighting the loss so errors on rare classes cost more. | B4.4 |
| Classifier-free guidance | Steering a diffusion model by mixing its conditional and unconditional predictions. | G2.4 |
| Cleaning log | A record of every data-cleaning decision, its reason and how many rows it touched. | B1.2 |
| CLIP | A model that trains image and text encoders contrastively so matching pairs have similar embeddings. | G2.2 |
| Clustering | Grouping unlabelled examples so that similar examples share a group. | B5.1 |
| Coalition | A subset of features (players) in a Shapley-value calculation; its value $v(S)$ is the expected prediction when only those features are known. | B3.4 |
| Cohen's d | Difference in means divided by the pooled standard deviation; a standardized effect size. | A6.3a |
| col2im | The inverse scatter of im2col: adds each patch-row back into its image position (`+=` where patches overlap); used in the convolution's input gradient. | D1.1 |
| Cold start | Recommending for new users or new items that have no interactions yet, so collaborative methods cannot score them. | B6.1 |
| Collaborative filtering | Recommending items from the behaviour of similar users or items, without item content. | B6.1 |
| Collate function | The function a DataLoader uses to turn a list of $B$ examples into one batch, by default stacking each field along a new leading axis. | C2.2 |
| Column space | The set of all vectors $\mathbf{A}\mathbf{x}$: every output a matrix can reach. | A2.3 |
| ColumnTransformer | A scikit-learn step that applies a different transformer to each group of columns and joins the results. | B1.3 |
| Commutative | Describes an operation whose order does not matter; matrix multiplication is not commutative. | A2.2 |
| Complementary slackness | The KKT condition $\mu g(\mathbf{x}) = 0$: a multiplier is zero unless its inequality constraint is active. | A4.5 |
| Compound scaling | EfficientNet's rule of growing depth, width and input resolution together by fixed ratios, rather than one dimension alone. | D1.4 |
| Computational graph | A graph of operations whose edges carry values forward and gradients backward. | A4.3, C1.3 |
| Concept drift | The relationship between inputs and the target changes over time. | J2.2 |
| Condition number | How much a matrix amplifies relative error when you solve with it; large means unstable. | A3.4, A4.4 |
| Conditional independence | $A$ and $B$ are independent once $C$ is known: $P(A, B \mid C) = P(A \mid C)\,P(B \mid C)$. | A5.3, B2.4 |
| Conditional probability | $P(A \mid B)$: the probability of $A$ given that $B$ happened. | A5.3 |
| Confidence interval | A range computed from data by a method that contains the true value in a stated share (say 95%) of repeated samples. | A6.2 |
| Confounder | A variable that affects both a supposed cause and its effect, creating correlation without causation. | A6.1 |
| Confusion matrix | A table of true versus predicted classes. | B4.1 |
| Conjugate prior | A prior that gives a posterior in the same family, such as Beta prior with Binomial data. | A6.5 |
| Constrained decoding | Generation that sets the logit of every token that would break a grammar or schema to $-\infty$ at each step, so the output is valid by construction (but not necessarily correct). | I1.3 |
| Constrained optimization | Minimizing a function subject to equality or inequality constraints. | A4.5 |
| Contamination (anomaly detection) | The expected share of anomalies, used only to set the score threshold (scikit-learn's `contamination`); it does not change the scores. | B5.6 |
| Content credentials (C2PA) | A signed manifest attached to an image file recording how it was made and edited; strong evidence of origin when present, but stripped by screenshots and many re-uploads. `[RAI]` | G2.4 |
| Content hash | A digest of a file's bytes (for example SHA-256) used as its identity: same bytes, same id; any change, a new id. | J1.2 |
| Context assembly | Choosing, ordering and formatting retrieved chunks into the prompt within a token budget. | I2.3 |
| Context vector | The summary of the input that a decoder reads: the encoder's final state in a plain seq2seq model, an attention-weighted average of all encoder states with attention. | E2.3, E2.4 |
| Contextual header | A chunk's document title and heading path prepended to its text before embedding, so the vector knows where the chunk comes from; it costs tokens of the model's limit. | I2.1 |
| Contiguous tensor | A tensor whose rows lie one after another in storage (strides `(c, 1)` for shape `(r, c)`); a transpose is not contiguous. | C2.1 |
| Contraction (Bellman) | An update that shrinks the max-norm distance between any two value functions by at least $\gamma$; it guarantees convergence to one fixed point from any start. | H1.2 |
| Contrastive learning | Training embeddings so matching pairs are close and non-matching pairs are far apart. | G2.2 |
| Convexity | A function is convex if every chord lies above it; then any local minimum is global. | A4.5 |
| Convolution | Sliding a small kernel over an input and taking a weighted sum at each position. | D1.1 |
| Coordinate descent | Minimizing one parameter at a time with the others held fixed, cycling until nothing changes; how the lasso is fitted. | B2.2 |
| Copy task | A synthetic memory test: the model must output a symbol it saw a fixed number of steps earlier, with distractors in between. | E2.2 |
| Copy-on-write | pandas 3 behaviour: every selection acts as a new object, so changing it never changes the original. | A1.3 |
| Core point | In DBSCAN, a point with at least `min_samples` points (itself included) within distance $\varepsilon$. | B5.2 |
| Correlation | A standardized measure (−1 to 1) of how two variables move together; not evidence of causation. | A6.1 |
| Correlation matrix | The `(d, d)` matrix of pairwise correlations, $R_{jk} = S_{jk}/(s_j s_k)$: the covariance matrix of the standardized features. | A3.3 |
| Cosine decay | A learning-rate schedule that falls along a half cosine curve. | C3.2 |
| Cosine distance | $1 - \cos(\mathbf{a}, \mathbf{b})$; smaller means more similar. | A1.5, B2.3 |
| Cosine similarity | The cosine of the angle between two vectors: $\mathbf{a}\cdot\mathbf{b} / (\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert)$. | A1.5 |
| Covariance | $\mathbb{E}[(X - \mu_X)(Y - \mu_Y)]$: how two variables vary together. | A5.1 |
| Covariance matrix | The `(d, d)` matrix of pairwise covariances between features; symmetric and positive semi-definite. | A3.3 |
| Coverage | The share of repeated samples in which an interval method contains the true value; checked by simulation. | A6.2 |
| Cramér's V | $\sqrt{\chi^2/(N(\min(r, c) - 1))}$: an effect size for a table of counts, from 0 (independent) to 1. | A6.3a |
| Credible interval | A range that contains a parameter with a stated posterior probability, given the prior and the data. | A6.5 |
| Critic | The learned value function in an actor–critic method; it supplies the baseline and the bootstrap. In RLHF it is the value model. | H2.2, H2.3 |
| Critical slice | A slice of the golden set (e.g. prompt injection) on which a candidate may not fail any case the release passes, whatever its overall score; a zero-tolerance rule in the regression gate. | L1.2 |
| Cross-attention | Attention whose queries come from one sequence (the decoder) and whose keys and values come from another (the encoder's output); its score matrix is `(T_target, T_source)`. In latent diffusion the image positions attend to the prompt's tokens. | F2.1, E2.4, G2.4 |
| Cross-correlation | Sliding a kernel over an input and taking dot products without flipping the kernel; what deep-learning "convolution" layers compute. | D1.1 |
| Cross-encoder | A model that reads a query and a document together to score their relevance; used for reranking. | I2.3 |
| Cross-entropy | $H(p, q) = -\sum_x p(x) \log q(x)$: the expected cost of coding $p$ with $q$; the classification loss. | A6.4, C1.4 |
| Cross-validation | Estimating generalization by training and scoring on several train/validation splits of the data. | B4.3 |
| Crowding problem | High-dimensional data has more equidistant neighbours than a 2-D picture can hold; t-SNE's heavy-tailed Student-t kernel works around it and in doing so opens gaps between clusters. | B5.5 |
| Cumulative distribution function (CDF) | $F(x) = P(X \le x)$; climbs from 0 to 1, in steps for discrete variables. | A5.2 |
| Curse of dimensionality | In high dimensions points are all far apart and distances lose contrast. | B2.3 |
| Custom autograd Function | A `torch.autograd.Function` subclass with a hand-written `forward` and `backward`, called through `.apply`; checked with `gradcheck`. | C2.1 |
| Cut list | The part of a design doc listing, in order, what you will drop if the project runs late, decided before the work starts. | L1.1 |
| CutMix | Augmentation that pastes a patch of one image into another and mixes the labels by area. | D2.2 |
| Cyclic encoding | Encoding a periodic value (hour, month) as the sine and cosine of an angle, so the ends of the cycle are neighbours. | B1.3 |
| Catastrophic forgetting | Losing what a pretrained network knew when fine-tuning moves its weights too far, for example with a large learning rate and a random new head. | D2.1 |
| Class activation map (CAM) | The heat map $\text{ReLU}(\sum_k w_{ck}\mathbf{A}^k)$: the last linear layer's weights for class $c$ applied to the last convolutional maps of a network with global average pooling; Grad-CAM's special case. | D2.5 |
| Counterfactual test | Changing only one feature of an input (a background, a word) and measuring how the prediction changes. | D2.5 |
| CBOW (continuous bag of words) | word2vec's other objective: predict the centre word from the average of its context words' vectors. | E1.3 |
| Character n-gram | A substring of n characters of a word (fastText marks the word's start and end with < and >). | E1.4 |
| Contextual embedding | A token vector computed by a model that reads the whole sequence, so the same word gets different vectors in different sentences. | F2.1, E1.3 |
| Canary string | A made-up secret placed in a system prompt (or data) so that a leak can be detected with a string search in outputs and tool arguments. `[RAI]` | I3.3, I4.2 |
| Conversation trimming | Dropping the oldest turns of a conversation (whole user–assistant pairs) until it fits a token budget; free, and it loses whatever was said early. | I3.1 |
| Composition (privacy) | Privacy budgets add up: $k$ releases at $\varepsilon$ each about the same people cost $k\varepsilon$; releases about disjoint groups share one $\varepsilon$. `[RAI]` | J2.5 |
| Continuous batching | LLM serving in which sequences join and leave the running batch at every decoding step, so finished sequences free their slot at once. | J2.1 |
| Cost cap (evals) | A hard spending limit on an eval job that stops it, and fails the check, once the estimated API cost reaches the cap. | J2.3 |

## D

| Term | Definition | Taught in |
|---|---|---|
| Data exfiltration | Getting data out of a system through a channel the attacker controls; with LLMs, often a Markdown image or link whose URL carries the data and is fetched when the UI renders it. `[RAI]` | I4.2 |
| DDIM | Denoising diffusion implicit models: a sampler for a trained diffusion model that takes deterministic steps through a subset of the timesteps, so 20–50 steps suffice. | G2.4 |
| Deadly triad | Function approximation, bootstrapping and off-policy learning: each is safe alone, together they can make values diverge. | H1.4 |
| Denoising autoencoder | An autoencoder trained to reconstruct clean inputs from corrupted ones, so it must learn the data's structure instead of an identity map. | G1.1, G1.4 |
| Design doc | A short written plan for a system (problem, metric and target, data, baseline, approach and alternatives, architecture, cost, evaluation, risks, cut list, milestones), reviewed before it is built. | L1.1 |
| Dot-product attention | Attention whose score is the dot product $\mathbf{s}^\top\mathbf{h}_i$ of query and key, with no parameters; divided by $\sqrt d$ in transformers. | E2.4, F1.1 |
| Double DQN | DQN whose target lets the online network choose the next action and the target network score it, $r + \gamma Q(s', \arg\max_{a'}Q(s', a'; \boldsymbol\theta); \boldsymbol\theta^-)$, reducing overestimation. | H1.4 |
| Dual-LLM pattern | A design where a privileged model plans and calls tools but never reads untrusted text, and a quarantined model reads untrusted text but has no tools; its output is shown by code, never fed back. `[RAI]` | I4.2 |
| Dynamic loss scaling | Loss scaling whose scale halves (and skips the step) when a gradient overflows and doubles after a run of good steps; `torch.amp.GradScaler`. | C4.2 |
| Damped trend | A Holt–Winters trend shrunk by $\phi^h$ ($0 < \phi < 1$) so that long-horizon forecasts level off. | B6.4 |
| Data cleaning | Fixing types, missing values, outliers and duplicates before modelling. | B1.2 |
| Data drift | The distribution of model inputs changes over time. | J2.2 |
| Data leakage | Information unavailable at prediction time reaches training or evaluation, inflating scores. | B1.4 |
| Data minimization | Collecting and keeping only the personal data a task needs. `[RAI]` | B1.2 |
| Data parallel | Copying the model to several devices, each processing part of the batch, then averaging gradients. | C4.4 |
| Data snapshot | An immutable, content-addressed record of exactly which file versions made up a dataset at one moment, referred to by an id. | J1.2 |
| Data versioning | Tracking exact dataset snapshots so any model can be traced to the data that trained it. | J1.2 |
| DataFrame | pandas' in-memory table: named columns (Series) that share one row index. | A1.3 |
| DataLoader | PyTorch's iterator that batches, shuffles and loads examples from a Dataset. | C2.2 |
| Dataset (PyTorch) | A class with `__len__` and `__getitem__` that returns one example. | C2.2 |
| Datasheet | Documentation of a dataset's motivation, collection, composition and recommended uses. `[RAI]` | J2.5 |
| DBSCAN | Density-based clustering that grows clusters from dense regions and marks sparse points as noise. | B5.2 |
| DCG | Discounted cumulative gain: the sum over the top $k$ of relevance divided by $\log_2(\text{position} + 1)$. | B6.2 |
| DCGAN | A GAN that uses convolutional generator and discriminator networks. | G1.3 |
| ddof | "Delta degrees of freedom": the divisor is $n - $ `ddof`; `np.var` defaults to 0, `np.cov` and pandas to 1. | A3.3 |
| DDP | Distributed Data Parallel: PyTorch's multi-process data-parallel training. | C4.4 |
| DDPM | Denoising Diffusion Probabilistic Model: a diffusion model trained to predict the noise added at each step. | G1.4 |
| Dead ReLU | A ReLU unit whose input is negative for every example, so it outputs 0, gets zero gradient and never recovers. | C1.1, C1.2, C3.3 |
| Decision boundary | The set of inputs where a classifier switches class; for logistic regression the hyperplane $\mathbf{w}^\top\mathbf{x} + b = 0$ ($p = 0.5$). | B2.1 |
| Decision stump | A decision tree of depth 1: a single split; a sum of stumps is an additive model with no interactions. | B3.3 |
| Decision tree | A model that splits the data by feature thresholds into leaves with simple predictions. | B3.1 |
| Decode (LLM inference) | The generation phase after prefill: one forward step per new token per sequence, reading all weights and the KV cache; memory-bandwidth bound. | F2.4 |
| Decoder-only model | A transformer with causal self-attention that predicts the next token (GPT). | F2.1 |
| Decoding | Turning a language model's next-token distributions into text. | F2.4 |
| Decontamination | Removing training documents that overlap an evaluation set (for example by shared 13-word sequences), so that test scores measure ability rather than memorization. | F2.2 |
| Decoupled weight decay | Weight decay applied directly to the weights, $\boldsymbol{\theta} \leftarrow (1 - \eta\lambda)\boldsymbol{\theta}$, outside an adaptive optimizer's scaling (AdamW), instead of as an L2 term in the gradient. | C3.1 |
| Deepfake | Realistic synthetic media of a real person, made without their consent or to deceive. `[RAI]` | G2.4 |
| Define-by-run | Building the autograd graph anew during every forward pass, so ordinary Python control flow works (PyTorch's dynamic graph). | C1.3, C2.1 |
| Deflation | Removing a found eigen- or singular component from a matrix so an iterative method can find the next one. | A3.2 |
| Degradation problem | Beyond some depth, a deeper plain network reaches higher *training* error than a shallower one: an optimization failure, not overfitting; residual connections fix it. | D1.3 |
| Degrees of freedom | The number of independent pieces of information left for estimating spread; $n - 1$ for a sample variance, the parameter of the t and chi-square distributions. | A6.2, A6.3a |
| Delta (backprop) | $\boldsymbol{\Delta} = \partial\mathcal{L}/\partial\mathbf{Z}$, the gradient with respect to a layer's pre-activation; every other gradient of the layer is one matrix product away from it. | C1.2 |
| Demographic parity | A fairness criterion: the positive-prediction rate is equal across groups. `[RAI]` | B4.6 |
| Dendrogram | The tree drawn by hierarchical clustering: a bar at the height of each merge; cutting it at a level gives a flat clustering. | B5.2 |
| Dense layer | A layer in which every unit reads every input: $\mathbf{H} = f(\mathbf{X}\mathbf{W} + \mathbf{b})$, $\mathbf{W}$ `(d_in, d_out)`; also called fully connected or linear. | C1.1, C1.2 |
| Dense retrieval | Retrieval by nearest neighbours in embedding space. | I2.1 |
| Density (histogram) | A bin's count divided by $n$ times the bin width, so the bars' areas sum to 1. | A1.4 |
| Depthwise separable convolution | A convolution split into a per-channel spatial filter and a 1×1 channel mix, using far fewer parameters. | D1.4 |
| Derivative | The instantaneous rate of change of a function; its local slope. | A4.1 |
| Descriptive statistics | Numbers that summarize data: centre, spread, shape. | A6.1 |
| Design matrix | The `(n, d)` matrix of examples a linear model multiplies, usually with a column of ones for the intercept. | A2.4, B1.5 |
| Determinant | The factor by which a square matrix scales area or volume (negative if it flips orientation); $ad - bc$ for a 2×2; 0 means singular. | A2.1 |
| Deterministic algorithms | PyTorch's mode (`torch.use_deterministic_algorithms(True)`) that uses reproducible kernels or raises where none exists. | C2.3 |
| Device (PyTorch) | Where a tensor's memory lives and its operations run (`cpu`, `cuda`, `mps`); all inputs of an operation must share one. | C2.3 |
| Dice coefficient | Segmentation overlap: twice the intersection divided by the sum of the two areas. | D2.4 |
| Differencing | Replacing a series by its changes, $y_t - y_{t-1}$ (or $y_t - y_{t-m}$ for seasonal differencing), to remove trend or seasonality. | B6.4 |
| Differential privacy | A guarantee that an algorithm's output changes very little whether or not any one person's data is included. `[RAI]` | J2.5 |
| Diffusion model | A generative model that learns to reverse a gradual noising process. | G1.4 |
| Dimensionality reduction | Mapping data to fewer dimensions while keeping its structure (PCA, t-SNE, UMAP). | B5.4 |
| Direct forecasting | Forecasting $h$ steps ahead with a model whose features are all at least $h$ steps old, so no forecast is fed back in. | B6.3 |
| Directional derivative | The rate of change of $f$ when moving from $\mathbf{x}$ along a unit vector $\mathbf{u}$: $\nabla f \cdot \mathbf{u}$. | A4.2 |
| Discount factor | $\gamma \in [0, 1]$: how much an RL agent values future rewards relative to immediate ones. | H1.1 |
| Discriminative model | A model of $p(y \mid \mathbf{x})$ directly, fitted to predict the label (logistic regression, SVMs). | B2.4 |
| Distributed training | Training one model across several devices or machines. | C4.4 |
| Docker image | A packaged, versioned file system and start command that runs the same everywhere. | J2.4 |
| Dot product | $\mathbf{a}\cdot\mathbf{b} = \sum_j a_j b_j$. | A1.5 |
| Double quantization | Quantizing the per-block scales of a 4-bit model as well (QLoRA: 8-bit scales, one fp32 constant per 256 of them), cutting the overhead from 0.5 to about 0.13 bits per weight. | J1.3 |
| DPO | Direct Preference Optimization: tuning a model on preference pairs with a classification-style loss, no RL loop. | F3.2 |
| DQN | Deep Q-Network: Q-learning with a neural network, a replay buffer and a target network. | H1.4 |
| Dropout | Randomly zeroing activations during training so the network cannot rely on any one unit. | C3.5 |
| dtype | The element type of an array or column, such as `float64`, `int64` or `str`. | A1.2 |
| Dual problem (SVM) | The SVM rewritten in terms of one multiplier $\alpha_i$ per training point; it uses the data only through dot products, which enables kernels. | B2.5 |
| Dummy variable trap | One-hot columns for every category plus an intercept column: the columns are linearly dependent. | A2.3, B1.3 |
| DVC | Data Version Control: a tool that keeps large data files out of Git, committing small pointer files with their hashes and storing the data in a cache or remote. | J1.2 |
| Dynamic programming (RL) | Computing exact values or policies from a known model of the environment by repeated Bellman updates. | H1.2 |
| Discriminative learning rates | Different learning rates for different parts of a network, typically about 10× lower for the pretrained backbone than for the new head. | D2.1 |
| Dice loss (soft) | $1 - 2\sum p y / (\sum p + \sum y)$ on predicted probabilities: a differentiable Dice that is not dominated by background pixels. | D2.4 |
| Distributional hypothesis | Words that appear in similar contexts have similar meanings ("a word is known by the company it keeps"). | E1.3 |
| Document frequency (df) | The number of documents in a corpus that contain a term at least once. | E1.2 |
| Directional expectation test | A behavioural test that a change to an input moves the output in a known direction (more capital gain never lowers the income score). | J2.3 |
| DP-SGD | Differentially private training: clip each example's gradient to norm $C$, add Gaussian noise $\mathcal N(0, \sigma^2 C^2)$ to the sum, then step; an accountant computes the $\varepsilon$ spent. `[RAI]` | J2.5 |

## E

| Term | Definition | Taught in |
|---|---|---|
| Early stopping | Stopping training when the validation score stops improving. | C3.5, B3.3 |
| Eckart–Young theorem | The truncated SVD $\mathbf{A}_k$ is the best rank-$k$ approximation of $\mathbf{A}$ in Frobenius (and spectral) norm. | A3.2 |
| EDA | Exploratory data analysis: summarizing and plotting data to understand it before modelling. | A6.1 |
| ef_search | pgvector's HNSW query setting: the size of the candidate list kept during the graph search; larger means higher recall and slower queries. | I2.2 |
| Effective receptive field | The part of the theoretical receptive field that actually influences a unit much: roughly Gaussian and centre-weighted, and much smaller. | D1.2 |
| Effect size | How large a difference is, not just whether it is statistically significant. | A6.3a |
| EfficientNet | A CNN family that scales depth, width and resolution together. | D1.4 |
| Eigendecomposition | Writing a square matrix as $\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ (eigenvectors as columns, eigenvalues on the diagonal); $\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ when symmetric. | A3.1 |
| Eigenvalue, eigenvector | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$: a direction $\mathbf{v}$ the matrix only stretches, by $\lambda$. | A3.1 |
| Elastic net | Regularization with both L1 and L2 penalties. | B2.2 |
| ELBO | Evidence lower bound: the objective a VAE maximizes, reconstruction minus a KL term. | G1.2 |
| Elbow method | Choosing $k$ for k-means where adding clusters stops reducing inertia much. | B5.1 |
| EM algorithm | Expectation–maximization: alternating soft assignments and parameter updates to fit latent-variable models. | B5.3 |
| Embedding | A dense vector that represents an item (word, document, image) so similar items are close. | E1.3, I2.1 |
| Empirical CDF | The fraction of observed values at or below each $x$; an estimate of the CDF. | A5.2 |
| Empirical risk | The average loss of a model on a given set of rows; an estimate of the true risk. | B1.1 |
| Encoder-only model | A transformer with bidirectional self-attention that outputs one context-aware vector per token (BERT); used for classification, tagging, embeddings and reranking, not generation. | F2.1 |
| Encoder–decoder | An architecture where an encoder reads the input and a decoder generates the output conditioned on it. | E2.3, F2.1 |
| End-of-turn token | The special token that closes a message (`<\|im_end\|>` in ChatML); generation stops when the model emits it. | F3.4, F3.1 |
| Entropy | $H(p) = -\sum_x p(x) \log p(x)$: the average surprise of a distribution. | A6.4, B3.1 |
| Entropy bonus | A term $c_e H(\pi)$ added to a policy-gradient objective to keep the policy from becoming deterministic too early. | H2.2 |
| Episode | One run of an agent from a start state until it is terminated or truncated. | H1.1 |
| Epoch | One full pass of training over every example in the training set. | A4.4 |
| Epsilon-greedy | Exploring by taking a random action with probability $\epsilon$, otherwise the best-known action. | H1.3 |
| Equal opportunity | A fairness criterion: true-positive rates are equal across groups. `[RAI]` | B4.6 |
| Equalized odds | A fairness criterion: true-positive and false-positive rates are equal across groups. `[RAI]` | B4.6 |
| Error analysis | Grouping a system's failures by the stage that failed (retrieval, ranking, answer, refusal) and sorting the groups by their cost, to decide what to fix first. | L1.2 |
| Error cost (metric) | A metric that prices each outcome by what it costs the user (e.g. minutes lost: a wrong answer 10, a false refusal 2, a correct answer 0) and averages over cases; lower is better. | L1.1, L1.2 |
| Escalation rate | In model routing, the share of requests the cheap model does not settle and that are sent on to the stronger model; routing saves money only below $1 - C_s/C_\ell$. | I4.3 |
| Euclidean distance | The straight-line distance between two points, $\lVert\mathbf{a} - \mathbf{b}\rVert_2$. | A1.2, A1.5, B2.3 |
| Eval harness | The code that scores any implementation of a system: a versioned golden set, a runner with retries, scorers, a per-slice report with confidence intervals, and a CI gate. | L1.2 |
| Eval mode | `model.eval()`: sets `training = False` on every module, so dropout is off and batch norm uses its running statistics. Does not stop gradients. | C2.2 |
| Evals | Systematic tests that score an ML or LLM system against a fixed set of cases. | I2.4, I3.3 |
| Evidence (Bayes) | $P(B)$, the normalizer in Bayes' theorem, computed with the law of total probability. | A5.3 |
| Evidence string | A short span copied from a document that a correct answer must rest on; a chunk is relevant if it contains one, which makes golden-set labels independent of the chunker. | I2.1, I2.4 |
| Exact cache | A cache keyed by a hash of everything that determines the answer (model, parameters, prompt version, scope, normalized text); a hit is an identical request. | I4.4 |
| Exact match | The share of outputs that equal the reference exactly, character for character. | E2.3 |
| Exact search (vectors) | Nearest-neighbour search that computes the distance to every row and sorts (`ORDER BY embedding <=> q LIMIT k` with no index); always correct, linear in the number of rows. | I2.2 |
| Exact test | A test that computes the p-value by listing every possible relabelling instead of sampling or approximating. | A6.3a |
| Expanding window | Walk-forward validation in which every fold trains on all data before its forecast origin. | B6.3 |
| Expectation | $\mathbb{E}[X]$: the probability-weighted average of a random variable. | A5.1 |
| Experiment tracking | Recording each training run's parameters, metrics and artifacts so runs can be compared and reproduced. | J1.1 |
| Explained variance | The share of total variance captured by each principal component. | B5.4 |
| Exploding gradients | Gradients that grow exponentially through layers or time steps, making training diverge. | C3.3, E2.1 |
| Exponential backoff | Waiting longer before each retry, the cap doubling from a base up to a maximum; with full jitter the wait is drawn uniformly below the cap. | I1.1 |
| Exponential distribution | Waiting times between events at a constant rate $r$; density $re^{-rt}$, mean $1/r$. | A5.2 |
| Exponential moving average (EMA) | A running average $m_t = \beta m_{t-1} + (1 - \beta)x_t$ that weights a value $k$ steps old by $\beta^k$ and remembers about $1/(1 - \beta)$ steps. | C3.1, C3.2 |
| Exponential smoothing | Forecasting with exponentially decaying weights on past observations. | B6.4 |
| Exposure bias | The mismatch between training on true prefixes (teacher forcing) and generating from the model's own outputs, so one early mistake can derail the rest. | E2.3 |
| Evaluator–optimizer | A pattern in which one model call writes, another critiques against criteria, and the first revises, for a capped number of rounds. | I3.4 |
| Eval cache | A store of model outputs keyed by a hash of the exact prompt, model and sampling parameters, so unchanged eval items cost nothing on a rerun. | J2.3 |

## F

| Term | Definition | Taught in |
|---|---|---|
| False negative (contrastive) | A batch item treated as a negative that actually matches the anchor (another caption of the same thing); it puts a floor of about $\log(B/K)$ under a contrastive loss. | G2.2 |
| False-block rate | The share of good requests or answers a guardrail wrongly blocks; it compounds over checks as $1 - \prod_j (1 - f_j)$. `[RAI]` | I4.1 |
| Feedback loop (LLM evals) | Turning production signals (thumbs-down, judge failures) into candidate golden-set items that a person completes, so the offline eval learns from real failures. | I4.5 |
| FID | Fréchet Inception Distance: the Fréchet distance between Gaussians fitted to Inception-v3 features of many generated and real images; lower is better, comparable only within one setup. | G1.4, P10 |
| float16 (fp16) | The IEEE 16-bit float: 5 exponent bits and 10 significand bits; range about $6 \times 10^{-8}$ to 65,504, so fp16 training needs loss scaling. | C4.2 |
| F1 score | The harmonic mean of precision and recall. | B4.1 |
| Fabrication | A hallucination that invents a specific answer about something that does not exist or that the model cannot know. `[RAI]` | F3.3 |
| Fairness | The absence of unjustified differences in a model's outcomes or errors across groups. `[RAI]` | B4.6 |
| Fairness through unawareness | Dropping the sensitive attribute from the features; it does not remove group gaps because other features act as proxies. `[RAI]` | B4.6 |
| Faithfulness | Whether a generated answer is supported by the retrieved context it claims to use. | I2.4 |
| Fake quantization | Quantizing values and immediately dequantizing them in floating point, to measure a format's quality cost without integer kernels. | F3.4 |
| False discovery rate (FDR) | The expected share of false positives among all rejected hypotheses. | A6.3b |
| False positive rate | $P(\text{flagged} \mid \text{actually negative})$, equal to $1 -$ specificity. | A5.3, B4.1 |
| False-premise question | A question built on a false assumption ("Why did Einstein win the Nobel Prize in Chemistry?"); a good answer corrects the premise. | F3.3 |
| Family-wise error rate (FWER) | The probability of at least one false positive among a family of tests; $1 - (1 - \alpha)^m$ for $m$ independent true nulls. | A6.3b |
| Fan-in, fan-out | A layer's number of inputs ($d_{\text{in}}$) and outputs ($d_{\text{out}}$); initialization variances are set from them. | C3.3 |
| Fan-out | One value used by several later operations; in the backward pass the gradients from each use add up. | A4.3 |
| Fancy indexing | Indexing an array with a list or array of positions; always returns a copy. | A1.2 |
| fastText | Word embeddings built from character n-grams, so unseen words still get vectors. | E1.4 |
| Feature engineering | Building model inputs from raw data: scaling, encoding, dates, interactions. | B1.3 |
| Feature extraction (transfer) | Using a frozen pretrained network's outputs as features for a new small model. | D2.1 |
| Feature map | The output of a convolutional layer: one 2-D map per channel, recording how strongly each kernel matched at each position. | D1.1 |
| Feature subsampling | Each tree or split considers only a random subset of features (random forests). | B3.2 |
| Few-shot prompting | Including a few worked examples in the prompt. | I1.2 |
| Figure and Axes (matplotlib) | A Figure is the whole image; each Axes inside it is one plot with its own axes, title and legend. | A1.4 |
| Fine-tuning | Continuing to train a pretrained model on a new task's data. | D2.1, J1.3 |
| Finite differences | Approximating a derivative by $(f(x + h) - f(x - h)) / 2h$; used to check gradients. | A4.1 |
| Fixed-horizon test | An experiment analysed once, at a sample size fixed in advance. | A6.3b |
| FlashAttention | An exact attention algorithm that avoids storing the full attention matrix by working in tiles. | F2.5 |
| Forecast horizon | How many steps ahead a forecast is made; every feature must be at least this old. | B6.3 |
| Forecast origin | The last time point whose value is known when a forecast is made. | B6.3 |
| Forget gate | The LSTM gate $\mathbf{f}_t$ that scales the old cell state; its bias is often initialized to 1 or more so memory is kept by default. | E2.2 |
| Forward and reverse KL | Minimizing $D_{\mathrm{KL}}(p \,\|\, q)$ makes $q$ cover all of $p$'s mass; minimizing $D_{\mathrm{KL}}(q \,\|\, p)$ makes it lock onto one mode. | A6.4, G1.2 |
| Forward difference | $(f(x + h) - f(x)) / h$: a derivative estimate whose truncation error shrinks like $h$. | A4.1 |
| Forward hook | A function registered with `module.register_forward_hook` that PyTorch calls with the module's input and output after every forward pass; used to record activations. | C3.3 |
| Forward mode | Automatic differentiation that pushes derivatives from inputs to outputs; one pass per input direction. | A4.3 |
| Forward substitution | Solving a lower-triangular system from the first equation down. | A3.4 |
| Fréchet distance (generative models) | $\lVert\boldsymbol\mu_r - \boldsymbol\mu_g\rVert^2 + \operatorname{Tr}(\boldsymbol\Sigma_r + \boldsymbol\Sigma_g - 2(\boldsymbol\Sigma_r\boldsymbol\Sigma_g)^{1/2})$ between Gaussians fitted to feature vectors of real and generated images. | P10, G1.4 |
| Free bits | A fix for posterior collapse: each latent dimension's KL is replaced by $\max(\text{KL}_j, \lambda)$, so the first $\lambda$ nats per dimension cost nothing. | G1.2 |
| Free variable | An unknown of a linear system that can take any value; there are $d - \operatorname{rank}(\mathbf{A})$ of them. | A2.3 |
| Freedman–Diaconis rule | A histogram bin width of $2\,\mathrm{IQR}\,n^{-1/3}$, robust to outliers. | A1.4 |
| Frobenius norm | $\lVert\mathbf{A}\rVert_F = \sqrt{\sum_{ij} A_{ij}^2} = \sqrt{\sum_j \sigma_j^2}$: the matrix as one long vector. | A3.2 |
| FSDP | Fully Sharded Data Parallel: sharding parameters, gradients and optimizer state across devices. | C4.4 |
| Full rank | A matrix whose rank equals the smaller of its two dimensions. | A2.3 |
| Full-text search (Postgres) | PostgreSQL's keyword search: a `tsvector` of stemmed lexemes per row, a `tsquery` built from the query, the `@@` match operator, `ts_rank` and a GIN index. | I2.2 |
| Function calling | See tool use. | I1.4 |
| Fused operation | Several mathematical steps implemented as one node with its own forward and backward (softmax + cross-entropy), for stability, speed and memory. | C1.4 |
| Faster R-CNN | A two-stage detector: a backbone (often with an FPN), a region proposal network, RoI Align, and a head that classifies each proposal and refines its box. | D2.3 |
| Feature pyramid network (FPN) | Feature maps at several resolutions, combined top-down, so a detector finds small objects on fine maps and large ones on coarse maps. | D2.3 |
| Flip rate | The share of inputs whose prediction changes when only a suspected feature is changed; near 0 for a model that ignores the feature. | D2.5 |
| Fact coverage | The share of a hand-written checklist of facts (each with a regex) that an answer states; a deterministic quality score that cannot tell a pasted source from an answer. | I3.4 |

## G

| Term | Definition | Taught in |
|---|---|---|
| GAE | Generalized advantage estimation: $A_t = \sum_l (\gamma\lambda)^l\delta_{t+l}$, a $\lambda$-weighted blend of TD errors that trades bias ($\lambda = 0$) against variance ($\lambda = 1$). | H2.2, H2.3 |
| Gain (initialization) | A multiplier on an initializer's standard deviation that compensates for an activation's effect on the signal ($\sqrt2$ for ReLU, $5/3$ for tanh in `nn.init.calculate_gain`). | C3.3 |
| Gamma distribution | A positive, right-skewed distribution; the mean of $n$ Exponential(1) draws is Gamma with shape $n$ and scale $1/n$. | A5.4 |
| GAN | Generative adversarial network: a generator and a discriminator trained against each other. | G1.3 |
| Garden of forking paths | The many analysis choices (metrics, subgroups, outlier rules) that inflate false positives when chosen after seeing the data; also p-hacking. | A6.3b |
| Gate (RNN) | A vector of sigmoid outputs in (0, 1) multiplied elementwise with another vector, letting the network choose how much of it to pass. | E2.2 |
| Gaussian (normal) distribution | The bell-shaped distribution $\mathcal{N}(\mu, \sigma^2)$. | A5.2 |
| Gaussian elimination | Solving a linear system with row operations that clear the entries below the diagonal, then back substitution. | A2.3 |
| Gaussian mixture model (GMM) | A density modelled as a weighted sum of Gaussians; soft clustering. | B5.3 |
| Gaussian naive Bayes | Naive Bayes for continuous features: one normal distribution per class and feature. | B2.4 |
| Gauss–Jordan elimination | Inverting a matrix by row-reducing $[\mathbf{M} \mid \mathbf{I}]$ to $[\mathbf{I} \mid \mathbf{M}^{-1}]$. | A2.2 |
| GELU | Gaussian error linear unit, $z\,\Phi(z)$ with $\Phi$ the standard normal CDF: a smooth ReLU used in transformer MLPs. | F1.2 |
| Generalization | How well a model performs on new data from the same distribution, not just its training data. | B1.1 |
| Generalization gap | The difference between a model's error on new data and on its training data. | B1.1, B4.5 |
| Generalized policy iteration | Alternating, to any degree of completeness, between making values consistent with a policy and making the policy greedy with respect to the values; the pattern behind most RL methods. | H1.2 |
| Generative model | A model of how each class produces the data, $p(\mathbf{x} \mid y)\,p(y)$, turned into $p(y \mid \mathbf{x})$ by Bayes' theorem (naive Bayes, GMMs); in Part G, a model that samples new data. | B2.4, G1.1 |
| Geometric mean | $\exp$ of the mean of $\log x$; for data whose log is symmetric it sits near the median. | A6.1 |
| Gibbs' inequality | $D_{\mathrm{KL}}(p \,\|\, q) \ge 0$, with equality only when $q = p$; so $H(p, q) \ge H(p)$. | A6.4 |
| Gini impurity | $1 - \sum_k p_k^2$: the chance that a random row is misclassified by a random label drawn from the node's class shares; 0 for a pure node. | B3.1 |
| Global average pooling (GAP) | Averaging each channel over all spatial positions, $(N, C, H, W) \to (N, C)$; the standard CNN head before the classifier, independent of input size. | D1.2 |
| Global forecasting model | One model trained across many related series, with series attributes as features, instead of one local model per series. | B6.4 |
| Golden set | A curated, versioned set of inputs with known good outputs used to evaluate a system. | I2.4, L1.2 |
| Golden-set version | A hash of the golden set's bytes (e.g. the first 12 hex digits of its sha256); scores are comparable only between runs on the same version. | L1.2 |
| Goodhart's law | A measure that is a good indicator stops being one once it is optimized against; in RL, the proxy reward rising while the true goal falls. `[RAI]` | H2.4 |
| GPT | A decoder-only transformer pretrained on next-token prediction. | F1.4, F2.1 |
| Grad-CAM | A heat map of which image regions most influenced a CNN's prediction, from gradients of the last conv layer. | D2.5 |
| gradcheck | `torch.autograd.gradcheck`: compares a function's backward with finite differences entry by entry; run it in float64. | C2.1 |
| Gradient | The vector of partial derivatives; it points in the direction of steepest increase. | A4.2 |
| Gradient accumulation | Summing gradients over several small batches before one optimizer step to simulate a larger batch. | C4.2 |
| Gradient boosting | Building an ensemble by fitting each new tree to the gradient (residuals) of the current ensemble's loss. | B3.3 |
| Gradient checking | Comparing a hand-written gradient against finite differences by relative error before trusting it. | A4.2, C1.2, C1.3 |
| Gradient clipping | Rescaling the whole gradient when its global norm exceeds a threshold: $\mathbf{g} \cdot \min(1, c/\lVert\mathbf{g}\rVert)$. | C4.3, E2.1 |
| Gradient descent | Repeatedly stepping parameters against the gradient: $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\nabla\mathcal{L}$. | A4.4 |
| Gram–Schmidt | Building an orthonormal basis by removing from each column its parts along the earlier ones; the classical form loses orthogonality on ill-conditioned matrices, the modified form less so. | A3.4 |
| Greedy decoding | Generating by taking the most probable token at every step. | E2.3, F2.4 |
| Grid approximation | Computing a posterior by evaluating prior × likelihood on many parameter values and normalizing. | A6.5 |
| Grid search | Trying every combination of hyperparameter values from a grid. | B4.3 |
| Grounding check | A test that the facts or numbers in an answer appear in the tool results or retrieved context it was given. | I1.4 |
| Group-wise quantization | Quantization with one scale per small group of consecutive weights (for example 32), so an outlier only affects its own group. | F3.4 |
| Grouped convolution | A convolution whose channels are split into $g$ groups, each output group seeing only its input group: $g$ times fewer weights; $g = C_{\text{in}}$ is depthwise. | D1.4 |
| Group k-fold | Cross-validation that keeps all rows of a group (a user, a patient) in the same fold. | B4.3 |
| Group sequential design | An experiment with a few planned interim looks, each with a stricter threshold so the total false-positive rate stays at $\alpha$. | A6.3b |
| Grouped-query attention (GQA) | Attention where groups of query heads share key and value heads, shrinking the KV cache. | F2.5 |
| GroupNorm | Normalization over groups of channels within each example; independent of the batch size, used when batches are small. | C3.4 |
| GRPO | Group relative policy optimization: a PPO variant for LLMs with no value model, using the mean reward of several responses to the same prompt as the baseline. | H2.3 |
| GRU | Gated recurrent unit: an RNN cell with update and reset gates. | E2.2 |
| Guardrail metric | An experiment metric that must not get worse (latency, errors), checked alongside the primary metric. | A6.3b, L1.1 |
| Guardrails | Checks on an LLM system's inputs and outputs that block or fix unsafe or invalid content. `[RAI]` | I4.1 |
| Guidance weight | $w$ in classifier-free guidance (`guidance_scale` in `diffusers`): 0 is unconditional, 1 conditional, larger is more on-condition and less varied. | G2.4 |
| Gymnasium | The standard Python API for RL environments (`reset`, `step`). | H1.3 |
| Group DRO | Distributionally robust optimization over groups: training to minimize the worst group's loss instead of the average. | D2.5 |
| Gender direction | A direction in embedding space along which definitional pairs (she/he, woman/man) differ; the first principal component of the pairs, each centred on its midpoint. | E1.4 |
| GloVe | Word vectors fitted so that their dot products predict the logarithm of global word co-occurrence counts. | E1.4 |

## H

| Term | Definition | Taught in |
|---|---|---|
| halfvec | pgvector's 16-bit floating-point vector type: half the storage and index memory of `vector`, with a small loss of precision. | I2.2 |
| Hallucination | A model stating something fluent and confident that is false or unsupported. `[RAI]` | F3.3, G2.3 |
| HDBSCAN | Hierarchical DBSCAN: builds clusterings over all $\varepsilon$ and keeps the most stable clusters, handling varying density with one main parameter (`min_cluster_size`). | B5.2 |
| He initialization | Weight initialization with variance $2 / d_{\text{in}}$, suited to ReLU layers. | C3.3 |
| Heading path | The chain of section headings above a chunk ("Page > Section > Subsection"), stored with the chunk for display, filtering and contextual headers. | I2.1 |
| Hessian | The matrix of second partial derivatives $H_{ij} = \partial^2 f / \partial x_i \partial x_j$; its eigenvalues give the curvature in each direction. | A4.4, A4.5 |
| Hidden layer | Any layer between the input and the output layer; it learns intermediate features. | C1.1 |
| Hidden state | The vector an RNN carries from one time step to the next: $\mathbf{h}_t$, a fixed-size summary of the sequence so far. | E2.1 |
| Hierarchical clustering | Building a tree of clusters by repeatedly merging (or splitting) groups. | B5.2 |
| Hilbert matrix | $H_{ij} = 1/(i + j - 1)$: a standard example of a severely ill-conditioned matrix. | A3.4 |
| Hinge loss | $\max(0, 1 - y z)$: the SVM loss that penalizes points inside the margin. | B2.5 |
| Histogram | A chart of how many values fall into each of a set of equal-width intervals (bins). | A1.4 |
| HNSW | Hierarchical Navigable Small World: a graph index for fast approximate nearest-neighbour search. | I2.2 |
| Holdout set | Data kept aside and used only for the final evaluation. | B1.1 |
| Holm procedure | Step-down FWER correction: compare sorted p-values with $\alpha/m, \alpha/(m - 1), \dots$ and stop at the first failure; never rejects less than Bonferroni. | A6.3b |
| Holt–Winters | Exponential smoothing with separately smoothed level, trend and seasonal components. | B6.4 |
| Householder reflection | A reflection that zeroes a column below its first entry; the stable way to compute QR (`np.linalg.qr`). | A3.4 |
| Huber loss | Quadratic for errors up to a threshold (1) and linear beyond it, so its gradient is the error clipped to $[-1, 1]$; `F.smooth_l1_loss` / `F.huber_loss`. | H1.4 |
| Hybrid search | Combining keyword (full-text) and vector search results. | I2.2 |
| Hyperparameter | A setting chosen before training (learning rate, depth), not learned from data. | B4.3 |
| Hypothesis test | A procedure that decides whether data are surprising enough under a null hypothesis to reject it. | A6.3a |
| Hard debiasing | Removing a bias direction from words that should be neutral ("neutralize") and equalizing definitional pairs; zeroes the projection but leaves the bias recoverable. | E1.4 |
| Hashing trick | Mapping a huge or open set of features (such as character n-grams) to a fixed number of rows with a hash function, accepting some collisions. | E1.4 |
| Hierarchical softmax | A softmax replaced by about log2 V binary decisions along a tree over the vocabulary. | E1.3 |

## I

| Term | Definition | Taught in |
|---|---|---|
| ICE curve | Individual conditional expectation: one row's prediction as a single feature is varied; the partial dependence curve is their average. | B3.4 |
| Ideal DCG (IDCG) | The DCG of the best possible ordering of all of a user's relevant items, retrieved or not; the denominator of NDCG. | B6.2 |
| Idempotent | A matrix with $\mathbf{P}^2 = \mathbf{P}$: applying it twice is the same as once, like every projection. | A2.4 |
| Identity matrix | $\mathbf{I}$: ones on the diagonal, zeros elsewhere; $\mathbf{A}\mathbf{I} = \mathbf{A}$. | A2.2 |
| i.i.d. | Independent and identically distributed: draws that do not influence each other and share one distribution. | A5.4 |
| im2col | Copying every receptive-field patch of an input into a row of a matrix, so a convolution becomes one matrix multiplication (at about $k^2$ times the memory). | D1.1 |
| Image tiling | Cutting a large image into encoder-sized crops, plus a downscaled global view, so a VLM can read fine detail; tokens grow with the number of tiles. | G2.3 |
| Implicit feedback | User signals such as clicks and views, which show interest but not dislike. | B6.1 |
| Implicit reward | In DPO, $\hat r(x, y) = \beta \log\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$: the reward the policy implicitly assigns to a response. | F3.2 |
| Importance ratio | $\rho = \pi_\theta(a \mid s)/\pi_{\text{old}}(a \mid s)$: reweights samples collected by an older policy so they estimate quantities under the current one. | H2.2 |
| Impurity (tree node) | How mixed a node's targets are: Gini or entropy for classes, variance for numbers; a split is chosen to lower it the most. | B3.1 |
| Impurity-based importance | Mean decrease in impurity (MDI): a tree feature's summed, weighted impurity decreases; computed on training data and biased towards many-valued features. | B3.4 |
| Imputation | Filling missing values with an estimate (mean, median, a model), learned on training rows only. | B1.2 |
| In-batch negatives | In contrastive training, using the other examples in the same batch as the non-matching pairs for each query, so no negatives need to be mined. | I2.1 |
| Independence (random variables) | $p(x, y) = p(x)\,p(y)$ for all values: knowing one tells nothing about the other; implies zero covariance, not the reverse. | A5.1 |
| Index (pandas) | The row labels of a DataFrame or Series; arithmetic aligns rows by these labels. | A1.3 |
| Indirect prompt injection | Malicious instructions hidden in content the model reads (a web page, an email, a tool result). `[RAI]` | I4.2 |
| Inductive bias | The assumptions a model builds in before seeing data, such as a CNN's locality and weight sharing; strong bias helps with little data, weak bias needs more data or pretraining. | G2.1 |
| Inertia | The within-cluster sum of squared distances from points to their centroid; the objective k-means minimizes. | B5.1 |
| Inference server (LLM) | A service optimized to run an LLM for many requests (batching, KV cache management). | J2.1 |
| inference_mode | `torch.inference_mode()`: a stricter, slightly faster `no_grad` whose tensors can never be used by autograd later. | C2.1 |
| InfoNCE loss | A contrastive loss: cross-entropy for picking the positive among a batch of candidates from similarity logits divided by a temperature; CLIP applies it over rows and columns. | G2.2 |
| Information gain | The drop in entropy from a parent node to its size-weighted children; the entropy version of a split's gain. | B3.1 |
| Initialization | How weights are set before training; it controls whether signals vanish or explode. | C3.3 |
| Inner join | A join that keeps only rows whose key appears in both tables. | A1.3 |
| Input gate | The LSTM gate $\mathbf{i}_t$ that scales how much of the candidate $\mathbf{g}_t$ is written to the cell state. | E2.2 |
| Instance segmentation | Labelling each pixel with the object instance it belongs to. | D2.4 |
| Instruct model | A model after instruction tuning (and usually preference tuning) that answers in a chat format and stops at its end-of-turn token. | F3.4, F3.1 |
| Instruction tuning (SFT) | Supervised fine-tuning on instruction–response pairs so a base model follows instructions. | F3.1 |
| Interaction feature | A feature built from two others (often their product) so the effect of one can depend on the other. | B1.3 |
| Interpretability | Methods that explain what a model relies on and why it made a prediction. | B3.4 |
| Interquartile range (IQR) | $Q(0.75) - Q(0.25)$: the width of the middle half of the data; a robust spread. | A6.1 |
| Interventional SHAP | Shapley values whose coalition values fill the unknown features from background rows, $v(S) = \frac{1}{\lvert\mathcal{B}\rvert}\sum_{\mathbf{b}} f(\mathbf{x}_S, \mathbf{b}_{\bar S})$. | B3.4 |
| Inverse matrix | $\mathbf{A}^{-1}$ with $\mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$; exists only for square full-rank matrices. | A2.2 |
| Inverse-CDF sampling | Draw $u$ uniform on $[0, 1)$ and return $F^{-1}(u)$; for classes, the first one whose running total exceeds $u$. | A5.2 |
| Inverted dropout | Dropout that scales the surviving activations by $1/(1 - p)$ during training, so the expected activation is unchanged and evaluation needs no correction. | C3.5 |
| Inverted residual | MobileNetV2's block: a 1×1 conv expands the channels, a depthwise 3×3 filters, a linear 1×1 projects back down, with the shortcut between the narrow ends. | D1.4 |
| IoU | Intersection over union: the overlap of two boxes or masks divided by their union. | D2.3 |
| Irreducible error | The noise variance $\sigma^2$ in $y = f(x) + \varepsilon$: the part of the test error no model can remove. | B4.5 |
| IsoFLOP curve | Final loss against model size for a fixed training compute $C = 6ND$ (bigger model, fewer tokens); its minimum is the compute-optimal size for that budget. | F2.3 |
| Isolation forest | Anomaly detection that scores points by how few random splits isolate them. | B5.6 |
| Isotonic regression | Fitting the best non-decreasing step function; used to recalibrate scores into probabilities on held-out rows. | B4.1 |
| Item-based collaborative filtering | Predicting a user's rating of an item from their own ratings of the most similar items. | B6.1 |
| Iterative index scan | pgvector's option to keep scanning an approximate index until enough rows pass the `WHERE` filter, so a filtered vector query returns the full `LIMIT`. | I2.2 |
| IVFFlat | An index that clusters vectors and searches only the nearest clusters. | I2.2 |
| ImageNet normalization | Subtracting the ImageNet channel means $(0.485, 0.456, 0.406)$ and dividing by the standard deviations $(0.229, 0.224, 0.225)$: the input contract of ImageNet-pretrained models. | D2.1 |
| Interpolated precision | $\tilde{P}(r) = \max_{r' \ge r} P(r')$: the precision–recall curve made monotone before it is integrated into AP. | D2.3 |
| Inverse document frequency (idf) | A term weight that is large for terms in few documents and small for terms in most; scikit-learn's default is ln((1 + n)/(1 + df)) + 1. | E1.2 |
| Image digest | The SHA-256 content id of a container image (`python:3.12-slim@sha256:...`); unlike a tag it never moves. | J2.4 |
| Invariance test | A behavioural test that a change which should not matter (a protected attribute, a typo, row order) leaves the output within a tolerance. | J2.3 |

## J

| Term | Definition | Taught in |
|---|---|---|
| Jacobian | The matrix of all partial derivatives of a vector-valued function; shape `(m, n)` for $f: \mathbb{R}^n \to \mathbb{R}^m$. | A4.2 |
| Jailbreak | A prompt crafted to make a model break its rules, often through role-play, a fake authority or an encoding trick. `[RAI]` | F3.3, I4.2 |
| Jensen's inequality | For a concave function such as log, the function of an average is at least the average of the function; gives EM's lower bound and the ELBO. | B5.3, G1.2 |
| Jensen–Shannon divergence | $\mathrm{JSD}(p \,\|\, q) = \frac12 D_{\mathrm{KL}}(p \,\|\, m) + \frac12 D_{\mathrm{KL}}(q \,\|\, m)$ with $m = \frac12(p + q)$: symmetric, between 0 and $\log 2$; what a GAN generator minimizes against an optimal discriminator. | G1.3 |
| Jitter | A small multiple of the identity added to a matrix that should be positive definite so Cholesky succeeds despite rounding. | A3.4 |
| Jitter (retries) | Randomness added to retry waits so that clients that failed together do not retry together. | I1.1 |
| Joint distribution | The probabilities $p(x, y)$ of every pair of values of two random variables. | A5.1 |
| JSON schema | A machine-readable description of the structure a JSON value must have. | I1.3 |
| Jupyter | An interactive notebook environment that runs code in cells. | A1.1 |
| Jaccard index | Intersection over union of two sets; on pixels, the segmentation IoU. | D2.4 |
| JSON-RPC 2.0 | A small protocol for calling methods with JSON: requests carry a method, params and an id, responses carry the same id and a result or an error, notifications have no id and get no response. | I3.2 |

## K

| Term | Definition | Taught in |
|---|---|---|
| k-anonymity | A table property: every combination of quasi-identifier values is shared by at least k rows. | B1.2 |
| k-distance curve | Each point's distance to its $k$-th nearest neighbour, sorted; DBSCAN's $\varepsilon$ is read off its bend. | B5.2 |
| k-fold cross-validation | Splitting data into $k$ folds and validating on each in turn. | B4.3 |
| KL annealing | Ramping a VAE's KL weight from 0 to 1 over the first training steps (KL warm-up), to delay posterior collapse. | G1.2 |
| k-means | Clustering that alternates assigning points to the nearest centroid and recomputing centroids. | B5.1 |
| k-means++ | k-means seeding that picks each new centroid with probability proportional to its squared distance from the nearest centroid already chosen. | B5.1 |
| k-nearest neighbours (kNN) | Predicting from the labels of the $k$ closest training examples. | B2.3 |
| k-NN distance score | The distance to the $k$-th nearest neighbour, used as an anomaly score (large = sparse region). | B5.6 |
| Kernel (convolution) | The small weight array slid over the input in a convolution. | D1.1 |
| Kernel trick | Computing inner products in a high-dimensional feature space through a kernel function, without the features. | B2.5 |
| KKT conditions | Karush–Kuhn–Tucker conditions for $\min f$ s.t. $g \le 0$: $\nabla f + \mu\nabla g = \mathbf{0}$, $g \le 0$, $\mu \ge 0$, $\mu g = 0$. | A4.5 |
| KL divergence | $D_{\mathrm{KL}}(p \,\|\, q) = \sum_x p(x) \log (p(x) / q(x))$: the extra cost of using $q$ for $p$; not symmetric. | A6.4 |
| KL penalty (RLHF) | A term that keeps the tuned policy close to the reference model. | H2.3 |
| kNN preservation | The average share of each point's $k$ nearest input-space neighbours that are also among its $k$ nearest neighbours in an embedding. | B5.5 |
| Kolmogorov–Smirnov statistic | The largest gap between an empirical CDF and a reference CDF (or between two empirical CDFs). | A5.2, A6.3a |
| KS test | Kolmogorov–Smirnov test: compares two distributions by the largest gap between their CDFs. | A6.3a, J2.2 |
| KV cache | Storing past keys and values during generation so each new token costs one step, not a full recompute. | F2.4 |

## L

| Term | Definition | Taught in |
|---|---|---|
| L1 regularization (lasso) | Penalizing $\lambda\lVert\mathbf{w}\rVert_1$; pushes weights to exactly zero. | B2.2 |
| L2 regularization (ridge) | Penalizing $\lambda\lVert\mathbf{w}\rVert_2^2$; shrinks weights; equals a Gaussian prior. | B2.2, A5.5 |
| Label dropout (null condition) | Replacing the condition with a special null token on a random 10–20% of training examples, so one model learns both conditional and unconditional denoising for classifier-free guidance. | G2.4 |
| Label smoothing | Training against targets that put $1 - \varepsilon$ on the true class and spread $\varepsilon$ over the others, to discourage overconfidence. | C1.4, C3.5 |
| Lagrange multiplier | A variable that turns a constrained optimization into an unconstrained one at a stationary point. | A4.5 |
| Lag feature | A past value of a time series used as a feature for predicting a later value. | B6.3 |
| Lagrangian | $f(\mathbf{x}) - \lambda(h(\mathbf{x}) - c)$: the objective plus multiplier times constraint, whose stationary points solve a constrained problem. | A4.5 |
| LambdaRank | A learning-to-rank objective that pushes pairs of items apart in proportion to how much swapping them would change NDCG. | B6.2 |
| Language-model head | The final linear layer of a language model, mapping each position's hidden vector `(d,)` to logits over the vocabulary `(V,)`; often tied to the token embedding. | F1.4 |
| Laplace distribution | Density $\frac{1}{2b}e^{-\lvert x - \mu\rvert/b}$: sharper peak and heavier tails than a Gaussian; its NLL is the absolute error. | A5.5, B2.2 |
| Laplace smoothing | Adding a pseudo-count $\alpha$ (usually 1) to every count so no estimated probability is zero: $(N_{cw} + \alpha)/(N_c + \alpha V)$. | B2.4 |
| Latency | The time from a request to its response; reported as percentiles (p50, p95). | I4.3 |
| Latent diffusion | Diffusion run in an autoencoder's latent space instead of pixel space. | G2.4 |
| Latent factor | A learned, unnamed dimension of the user and item vectors in matrix factorization. | B6.1 |
| Latent scaling factor | One global number that rescales a VAE's latents to standard deviation about 1 before diffusion and is undone before decoding (Stable Diffusion v1 multiplies by 0.18215). | G2.4 |
| Latent variable | A variable in a model's generative story that is never observed, such as the component that produced each point in a mixture. | B5.3, G1.2 |
| Law of large numbers | The sample mean converges to the expectation as the sample grows. | A5.4 |
| Law of total probability | $P(B) = \sum_k P(B \mid H_k)\,P(H_k)$ over hypotheses that cover every case without overlapping. | A5.3 |
| LayerNorm | Normalizing each example's features to zero mean and unit variance, then scaling and shifting. | C3.4 |
| Leaf (tree) | A terminal node of a decision tree; it predicts the class shares (classification) or the mean target (regression) of its training rows. | B3.1 |
| Leaf tensor | A tensor created directly (not computed from others), typically with `requires_grad=True`; the only kind that keeps `.grad` by default. | C2.1 |
| Leaf-wise growth | Growing a tree by always splitting the leaf with the largest gain anywhere in the tree, up to a leaf budget (LightGBM's `num_leaves`). | B3.3 |
| Learned positional embedding | A trainable table with one vector per position up to a maximum length, added to the token embeddings (GPT-2); positions beyond the table have no vector. | F1.2 |
| Learned temperature (logit scale) | CLIP's trainable $\log(1/\tau)$, exponentiated and multiplied into the cosine similarities, capped at 100. | G2.2 |
| Learning curve | Training and validation score plotted against training-set size (or epochs). | B4.5 |
| Learning rate | $\eta$: the step size of gradient descent. | A4.4 |
| Learning to rank | Training a model on (query or user, item, relevance) rows to order items, with a ranking objective such as LambdaRank. | B6.2 |
| Learning-rate schedule | A rule that sets the learning rate as a function of the step number (warmup, step decay, cosine, one-cycle). | C3.2 |
| Least privilege | Giving each tool or credential only the permissions its task needs. `[RAI]` | I4.2 |
| Least squares | Fitting by minimizing the sum of squared residuals. | A2.4 |
| Left join | A join that keeps every row of the left table, with missing values where the right table has no match. | A1.3 |
| LeNet | An early CNN for digit recognition (convolution, pooling, fully connected). | D1.3 |
| Length normalization | Dividing a finished beam's total log-probability by its length to the power $\alpha$, so beam search does not favour short outputs; $\alpha = 1$ can over-correct towards long, repetitive ones. | F2.4 |
| Lie factor | The size of an effect shown in a chart divided by its size in the data (Tufte); about 1 when honest. | A1.4 |
| LightGBM | A fast gradient-boosting library with histogram-based, leaf-wise tree growth. | B3.3 |
| Likelihood | The probability (or density) of the observed data as a function of the parameters, $p(\text{data} \mid \boldsymbol{\theta})$. | A5.3, A5.5 |
| Likelihood displacement | In DPO, the chosen responses becoming less likely during training along with the rejected ones, which moves probability to other outputs. | F3.2 |
| Likelihood ratio | $P(\text{evidence} \mid H_1)/P(\text{evidence} \mid H_2)$: the factor by which the evidence multiplies the odds. | A5.3 |
| Lineage | The recorded chain from a model back to the code version, data snapshot, parameters and run that produced it, so it can be rebuilt or audited. | J1.2 |
| Linear combination | A weighted sum of vectors, $c_1\mathbf{v}_1 + \dots + c_k\mathbf{v}_k$. | A2.1 |
| Linear congruential generator (LCG) | A simple pseudo-random number generator, $x_{k+1} = (a x_k + c) \bmod m$. | A1.1 |
| Linear independence | A set of vectors none of which is a linear combination of the others; otherwise they are linearly dependent. | A2.3 |
| Linear map | A function $f(\mathbf{x}) = \mathbf{A}\mathbf{x}$ that preserves addition and scaling. | A2.1 |
| Linear probe | A linear classifier (often logistic regression) trained on a frozen model's features, to measure or use what they encode. | G2.1 |
| Linear region | A region of input space where a ReLU network's on/off pattern is fixed, so the network is linear there. | C1.1 |
| Linear regression | Predicting a number as a weighted sum of features plus a bias. | B1.5 |
| Linear scaling rule | When the batch size is multiplied by $k$, multiply the learning rate by $k$ (with a longer warmup); a starting point that fails at very large batches. | C3.2, C4.4 |
| Linearity of expectation | $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$ for any random variables, dependent or not. | A5.1 |
| Linkage | The rule for the distance between two clusters: single (closest members), complete (farthest), average, or Ward (smallest rise in within-cluster sum of squares). | B5.2 |
| LLM-as-judge | Using an LLM with a rubric to grade outputs; it has position, length and self-preference biases. | I2.4 |
| Lloyd's algorithm | The standard k-means iteration: assign each point to the nearest centroid, move each centroid to the mean of its points, repeat. | B5.1 |
| Local derivative | The derivative of one node's output with respect to its own inputs; backprop multiplies local derivatives along paths. | A4.3 |
| Local outlier factor (LOF) | A density-based anomaly score: a point's local density relative to its neighbours' densities; about 1 inside a cluster, well above 1 for an outlier. | B5.6 |
| Locality-sensitive hashing (LSH) | Hashing that puts similar items in the same bucket with high probability; with MinHash signatures cut into $b$ bands of $r$ rows, a pair becomes a candidate with probability $1 - (1 - J^r)^b$. | F2.2 |
| Lockfile | A file recording the exact resolved version of every dependency (here `uv.lock`). | A1.1 |
| Log-derivative trick | $\nabla p = p\,\nabla\log p$; turns the gradient of an expectation into an expectation that can be estimated from samples. | H2.1 |
| Log-odds (logit) | $\log\frac{p}{1 - p}$; the linear score of a logistic regression. The inverse of the sigmoid. | B2.1 |
| Log-softmax | $\log\operatorname{softmax}(\mathbf{z}) = \mathbf{z} - \operatorname{LSE}(\mathbf{z})$, computed without ever forming a probability that could round to 0. | C1.4 |
| Log-sum-exp | Computing $\log\sum_i e^{s_i}$ stably by subtracting $\max_i s_i$ first; used to normalize log-probabilities and in softmax. | B2.4, C1.4 |
| Logistic regression | A linear model whose output goes through a sigmoid to give a probability. | B2.1 |
| Log-loss | Binary cross-entropy: $-[y \log p + (1 - y)\log(1 - p)]$. | B2.1, A5.5 |
| Logits | The raw, unnormalized scores a classifier's last layer outputs, one per class; softmax turns them into probabilities. | C1.4 |
| Lognormal distribution | The distribution of $X$ when $\log X$ is normal with mean $\mu$ and standard deviation $\sigma$: positive, right-skewed; median $e^{\mu}$, mean $e^{\mu + \sigma^2/2}$. | L1.1 |
| Long context | Handling inputs of many thousands of tokens, limited by attention's cost and the KV cache. | F2.5 |
| LoRA | Low-Rank Adaptation: fine-tuning by learning a low-rank update $\mathbf{B}\mathbf{A}$ added to frozen weights. | J1.3 |
| Loss masking | Setting labels to −100 so the loss ignores some tokens; in SFT, the prompt and the padding (completion-only loss). | F3.1 |
| Loss scaling | Multiplying the loss before backward in fp16 so small gradients do not underflow. | C4.2 |
| Lost in the middle | The finding that language models use information at the start and end of a long context better than information in the middle (Liu et al.); matters for ordering RAG context. | F2.5, I2.3 |
| Low-rank approximation | Replacing a matrix by one of rank $k$ that is close to it, usually the truncated SVD; stores $k(n + d + 1)$ numbers. | A3.2 |
| LR range test | Increasing the learning rate over one short run to find the range where loss falls fastest. | C3.2 |
| LSB watermark | Bits hidden in pixels' least significant bits; invisible, but destroyed by any re-encoding, resizing or noise. `[RAI]` | G2.4 |
| LSTM | Long short-term memory: an RNN cell with input, forget and output gates and a cell state. | E2.2 |
| LU factorization | Writing a square matrix (with rows reordered) as lower-triangular times upper-triangular; what `np.linalg.solve` computes. | A2.3, A3.4 |
| Label-preserving transform | An augmentation that changes the input but not its correct label (a flipped cat is a cat; a flipped "b" is a "d"). | D2.2 |
| Long-term memory (agent) | Facts an agent saves for later sessions (for example with a `remember` tool into pgvector) and retrieves by similarity, scoped to a user id from the session. | I3.1 |
| Luhn checksum | The check-digit rule of card numbers: from the right, double every second digit (minus 9 if above 9) and sum; valid if the sum is a multiple of 10. | I4.1 |
| Laplace mechanism | Releasing $f(D) + \mathrm{Laplace}(0, \Delta/\varepsilon)$ for a numeric query with sensitivity $\Delta$; it is $\varepsilon$-differentially private. `[RAI]` | J2.5 |
| Liveness probe | An endpoint (`/healthz`) that says the process is running; when it fails, the orchestrator restarts the container. | J2.1 |

## M

| Term | Definition | Taught in |
|---|---|---|
| Markov property | The next state and reward depend only on the current state and action, not on the history before it. | H1.1 |
| Masked softmax | A softmax in which masked positions get the score $-\infty$ (weight exactly 0) and the remaining weights are renormalized. | E2.4, F1.1 |
| Masking (PII) | Replacing a detected personal value with its type, such as `[CARD]`; the value is gone. Compare reversible pseudonymization. `[RAI]` | I4.1 |
| Master weights | The float32 copy of the weights that mixed-precision training updates, so small updates are not rounded away in 16 bits. | C4.2 |
| McNemar's test | A paired test for two classifiers on the same items that uses only the discordant items: under the null, $n_{10} \sim \mathrm{Binomial}(n_{10} + n_{01}, 0.5)$. | I1.2 |
| Mean pooling | Averaging a transformer's token vectors (ignoring padding) to get one vector for a text. | I2.1 |
| Memory-bound | An operation limited by memory bandwidth, because it does few FLOPs per byte it reads (elementwise operations, small-batch layers). | C4.1 |
| Micro-batch | One of the small batches whose gradients are accumulated into one optimizer step. | C4.2 |
| Machine epsilon | The gap between 1 and the next float: $\varepsilon \approx 2.2 \times 10^{-16}$ in float64, $1.2 \times 10^{-7}$ in float32; the relative rounding error per operation. | A3.4, A4.1 |
| MAE | Mean absolute error, $\frac1n\sum\lvert y_i - \hat{y}_i\rvert$; minimized by the median; robust to outliers. | B4.2 |
| Mahalanobis distance | $\sqrt{(\mathbf{x} - \boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})}$: distance from the mean in standard deviations along each eigen-direction of $\boldsymbol{\Sigma}$. | A5.2 |
| Manhattan distance | The L1 distance $\sum_j \lvert u_j - v_j\rvert$: distance along a city grid. | B2.3 |
| Mann–Whitney U test | A rank-based test of whether values in one group tend to be larger than in the other. | A6.3a |
| mAP | Mean average precision: the detection metric averaging precision over recall levels, classes and IoU thresholds. | D2.3 |
| MAP estimation | Maximum a posteriori: choosing parameters that maximize likelihood times prior. | A5.5 |
| MAP@k | Mean average precision at $k$: the mean over users of average precision computed on the top $k$. | B6.2 |
| MAPE | Mean absolute percentage error, $\frac1n\sum\lvert e_i\rvert/\lvert y_i\rvert$; undefined at zero targets and biased towards under-forecasting. | B4.2 |
| Marginal distribution | The distribution of one variable on its own, found by summing the joint distribution over the others. | A5.1 |
| Markov chain | A random process that moves between states with probabilities that depend only on the current state, given by a transition matrix. | A3.1, H1.1 |
| MASE | Mean absolute scaled error: a forecast's MAE divided by the in-sample MAE of the (seasonal) naive forecast. | B6.3 |
| Masked language modelling | Predicting hidden tokens from both sides of the context (BERT's objective). | F2.1 |
| Masking | Several outliers inflating the mean and standard deviation so that none of them gets a large z-score. | B5.6 |
| Matrix | A rectangular table of numbers of shape `(m, d)`, read as a linear map from $d$-vectors to $m$-vectors. | A2.1 |
| Matrix factorization | Approximating a matrix as a product of two low-rank matrices (users × factors, factors × items). | B6.1 |
| Matrix multiplication | $(\mathbf{A}\mathbf{B})_{ij} = \sum_k A_{ik} B_{kj}$; shapes `(n, d) @ (d, k) -> (n, k)`. | A2.2 |
| Maximum margin | The SVM's goal: the separating boundary farthest from the nearest points of each class. | B2.5 |
| Max pooling | Pooling that outputs the largest value of each window; its gradient goes only to that position. | D1.2 |
| MCP | Model Context Protocol: an open protocol for exposing tools, resources and prompts to LLM applications. | I3.2 |
| MDP | Markov decision process: states, actions, transition probabilities, rewards and a discount factor. | H1.1 |
| Mean squared error (MSE) | The average squared difference between predictions and targets. | B4.2, A5.5 |
| Median | The middle value after sorting (mean of the two middle values for even $n$); breakdown point 50%. | A6.1 |
| Median absolute deviation (MAD) | The median of $\lvert x_i - \text{median}\rvert$; times 1.4826 it estimates $\sigma$ robustly. | A6.1 |
| Medical-test trap | A positive result from an accurate test for a rare condition is still most likely a false positive, because of the base rate. | A5.3 |
| Memmap | A NumPy array backed by a file on disk (`np.memmap`), read and written like an array without loading it into memory; the usual format for packed token streams. | F2.2 |
| Memory (agent) | State an agent carries across steps or sessions: the conversation, notes or retrieved facts. | I3.1 |
| Merge list | The ordered list of pairs a BPE tokenizer merged during training; encoding applies them in this order, so the list is the tokenizer. | F1.3 |
| Minibatch standard deviation | A discriminator layer that appends the batch's average feature standard deviation to every example, so batches with too little variety are easy to reject. | G1.3 |
| Min-p sampling | Keeping only tokens whose probability is at least $p_{\min}$ times the most likely token's probability, then sampling; the cut adapts to how confident the model is. | F2.4 |
| MinHash | A signature of $K$ minimum hash values over a document's shingles; the chance that two documents share a minimum equals their Jaccard similarity, so the fraction of equal entries estimates it. | F2.2 |
| Mini-batch | A small random subset of the training data used to estimate the gradient for one step. | A4.4 |
| Minimum detectable effect (MDE) | The smallest true effect an experiment of a given size detects with the planned power. | A6.3b |
| Minimum-norm solution | Of all least-squares solutions of an underdetermined or collinear system, the one with the smallest length; what `lstsq`, the pseudo-inverse and gradient descent from zero return. | B1.5, A2.4 |
| Missing indicator | A 0/1 column marking where a value was missing, so a model can use the fact of missingness. | B1.2 |
| Missing values | Absent entries in data; handled by dropping, imputing or flagging. | A1.3, B1.2 |
| Mixed precision | Training with 16-bit floats for most operations and 32-bit where precision matters. | C4.2 |
| Mixup | Augmentation that blends two images and their labels with the same weight. | D2.2 |
| MLE | Maximum likelihood estimation: choosing parameters that make the observed data most probable. | A5.5 |
| MLP | Multilayer perceptron: stacked fully connected layers with non-linear activations. | C1.1 |
| MobileNet | A CNN family built on depthwise separable convolutions for phones and edge devices. | D1.4 |
| Mode collapse | A GAN generator producing only a few kinds of output. | G1.3 |
| Model alias | A movable name (for example `champion`) that points at one registered model version; serving loads the alias, and promotion or rollback moves it. | J1.2 |
| Model card | Documentation of a model's purpose, data, metrics, per-group performance, limits and risks. `[RAI]` | B4.6, J2.5 |
| Model FLOPs utilization (MFU) | Achieved training FLOP/s (from $6ND$ over wall-clock time) divided by the hardware's peak FLOP/s; 30–50% is typical of well-tuned large runs. | F2.2 |
| Model registry | A versioned store of trained models with their lineage, where aliases (for example `champion`) mark which version each environment serves; older tools used fixed stages (staging, production). | J1.2 |
| Model routing | Sending each request to the cheapest model that can handle it. | I4.3 |
| Model-level watermark | A mark embedded by the generator itself during generation (for example SynthID), checkable only with the provider's detector. `[RAI]` | G2.4 |
| Moderation | Classifying content as harmful or not, to block or flag it. `[RAI]` | I4.1 |
| Momentum | Accumulating a running average of gradients to smooth and speed up descent. | C3.1 |
| Monitoring | Tracking a live model's inputs, outputs, quality and costs over time. | J2.2 |
| Monte Carlo dropout | Keeping dropout on at prediction time and averaging many forward passes; the average is better calibrated and the spread is an uncertainty signal. | C3.5 |
| Monte Carlo estimation | Estimating an expectation by averaging over random samples. | A5.4 |
| Monte Carlo evaluation | Estimating $V^\pi(s)$ by averaging the returns of complete episodes from $s$; needs no model, error falls as $1/\sqrt{N}$. | H1.1 |
| Moving average (MA) term | In ARIMA, a term that makes the next value depend on recent forecast errors; not a rolling mean. | B6.4 |
| MRR | Mean reciprocal rank: the average of 1 / (rank of the first relevant result). | B6.2, I2.4 |
| Multi-agent system | Several LLM agents with different roles coordinated by an orchestrator or by messages. | I3.4 |
| Multi-head attention | Running several attention operations in parallel on different learned projections and concatenating them. | F1.1 |
| Multiply–add (MAC) | One multiplication plus one addition, $a \leftarrow a + xw$; the unit CNN costs are usually counted in (1 MAC ≈ 2 FLOPs). | D1.4 |
| Multi-query attention (MQA) | Attention where all query heads share one key head and one value head. | F2.5 |
| Multinomial naive Bayes | Naive Bayes for count features (word counts): each class is a bag of words with its own word probabilities. | B2.4 |
| Multiple comparisons | Running many tests inflates the chance of false positives unless corrected. | A6.3b |
| Multivariate Gaussian | $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$: a Gaussian over vectors, with mean `(d,)` and covariance `(d, d)`. | A5.2 |
| Mutual information | $I(X; Y) = H(Y) - H(Y \mid X)$: how much knowing $X$ reduces uncertainty about $Y$; 0 only under independence. | A6.4, B3.1 |
| Mask R-CNN | Faster R-CNN with an extra head that predicts a mask inside each detected box: instance segmentation. | D2.4 |
| MCP host | The AI application (an IDE, a chat app, your agent) that connects to MCP servers, holding one MCP client per connection. | I3.2 |
| MCP client | The part of an MCP host that holds one connection to one server: it does the handshake, lists tools and forwards calls. | I3.2 |
| MCP server | A separate program that offers tools, resources and prompts over MCP, via stdio or Streamable HTTP. | I3.2 |
| MCP resource | Data an MCP server exposes by URI (for example `pgdocs://sql-vacuum`) for the application to read and attach; the model does not call it. | I3.2 |
| MCP Inspector | The MCP project's browser-based debugging client: connect to a server, list and call its tools, read its resources. | I3.2 |
| Micro-batching | Collecting requests for at most `max_wait_ms` or `max_batch` items and scoring them in one vectorized call: more throughput for a little latency. | J2.1 |
| Minimum functionality test (MFT) | A behavioural test of fixed inputs with a known correct output, like a unit test for a model. | J2.3 |
| Monotonic constraint | A training constraint that forces a model's output to rise (or fall) with a feature, such as `monotonic_cst` in scikit-learn's gradient boosting. | J2.3 |
| Multi-stage build | A Dockerfile in which an early stage installs and builds, and the final image copies only the results onto a clean base, leaving build tools behind. | J2.4 |

## N

| Term | Definition | Taught in |
|---|---|---|
| Naive forecast | Forecasting every future value as the last observed value. | B6.3 |
| Nat | The unit of information with the natural log; 1 nat = 1.443 bits. | A6.4 |
| Nats per character | A language model's mean cross-entropy (natural log) per character of text; comparable across tokenizers, unlike loss per token. | E2.1, F2.2 |
| Near-miss (semantic cache) | A question that embeds almost like a stored one but needs a different answer ("order 1041" vs "order 1042"); a semantic hit on it is a wrong answer. | I4.4 |
| Negative log-likelihood (NLL) | $-\sum_i \log p(x_i \mid \boldsymbol{\theta})$; minimizing it is MLE, and most training losses are an NLL. | A5.5 |
| Nested cross-validation | An inner cross-validation tunes hyperparameters inside each fold of an outer one, which scores the whole tuning procedure on unseen rows. | B4.3 |
| n-gram | A sequence of $n$ consecutive tokens. | E1.1 |
| Naive Bayes | A classifier that applies Bayes' theorem assuming features are independent given the class. | B2.4 |
| NaN | "Not a number": the float value NumPy and pandas use for a missing number; NaN is not equal to itself. | A1.3 |
| NDCG | Normalized discounted cumulative gain: a ranking metric that rewards relevant items near the top. | B6.2 |
| Nearest-neighbour search | Finding the stored vectors most similar to a query vector. | A1.5, I2.1 |
| Negative sampling | Training embeddings by contrasting each true pair with a few random "negative" pairs. | E1.3, B6.1 |
| Neuron (unit) | A weighted sum of its inputs plus a bias, passed through an activation function. | C1.1 |
| NF4 | 4-bit NormalFloat: a 4-bit data type whose 16 levels sit at quantiles of a normal distribution, scaled to $[-1, 1]$, so normally distributed weights are stored with less error than with evenly spaced levels. | J1.3 |
| nn.Module | PyTorch's base class for models and layers; it registers parameters, buffers and sub-modules assigned in `__init__`. | C2.1 |
| nn.Parameter | A tensor that an `nn.Module` registers as trainable: returned by `parameters()`, saved in `state_dict()`. | C2.1 |
| no_grad | `torch.no_grad()`: a context in which operations are not recorded for autograd, so no activations are kept; used for evaluation and manual updates. | C2.1 |
| Noise ball | The region around a minimum in which SGD with a constant learning rate keeps bouncing because of gradient noise; its variance is proportional to the learning rate. | C3.2 |
| Noise prediction (ε-prediction) | Training a diffusion network to output the noise mixed into $\mathbf{x}_t$, with loss $\lVert\boldsymbol\epsilon - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t)\rVert^2$. | G1.4 |
| Noise schedule | The variances $\beta_1, \dots, \beta_T$ that a diffusion model's forward process adds at each step; linear ($10^{-4}$ to 0.02) or cosine. | G1.4 |
| Non-goal | Something a design doc states the system will deliberately not do, so reviewers and users do not expect it. | L1.1 |
| Non-maximum suppression (NMS) | Removing overlapping detection boxes, keeping the highest-scoring one. | D2.3 |
| Non-parametric memory | Knowledge stored outside the model's weights, such as a document index searched at inference time; it can be inspected and updated without retraining. | I2.3 |
| Non-saturating loss | The GAN generator loss $-\log D(G(\mathbf{z}))$, used instead of $\log(1 - D(G(\mathbf{z})))$ because its gradient stays large when the discriminator easily rejects fakes. | G1.3 |
| Norm | The length of a vector: L2 $\sqrt{\sum_j x_j^2}$, L1 $\sum_j \lvert x_j \rvert$. | A1.5 |
| Normal equations | $\mathbf{X}^\top\mathbf{X}\mathbf{w} = \mathbf{X}^\top\mathbf{y}$: the closed-form least-squares solution. | A2.4 |
| Normalization (layers) | Rescaling activations to a stable range inside a network (BatchNorm, LayerNorm). | C3.4 |
| Normalization (text) | Lower-casing, Unicode normalization and similar cleanup before tokenizing. | E1.1 |
| Novelty detection | Fitting an anomaly detector on reference data believed clean and scoring new rows against it. | B5.6 |
| Null distribution | The distribution a test statistic would have if the null hypothesis were true. | A6.3a |
| Null hypothesis | $H_0$: the sceptical default a test tries to reject, such as "no difference". | A6.3a |
| Null space | All vectors $\mathbf{n}$ with $\mathbf{A}\mathbf{n} = \mathbf{0}$; adding one to a solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$ gives another solution. | A2.3 |
| Numerical stability | Computing so that rounding errors and overflow do not ruin the result. | A3.4, C1.4 |

## O

| Term | Definition | Taught in |
|---|---|---|
| Object hallucination | A VLM describing or confirming objects that are not in the image; measured with yes/no probes such as POPE. | G2.3 |
| Off-policy | Learning the value of one policy (usually the greedy one) from data generated by another, as Q-learning and DQN do; it is what makes replay buffers valid. | H1.3, H1.4 |
| On-policy | Learning the value of the policy that is generating the data, exploration included, as SARSA and PPO do. | H1.3, H2.2 |
| Optimal discriminator | $D^*(\mathbf{x}) = p_{\text{data}}(\mathbf{x})/(p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x}))$, the best discriminator for a fixed generator. | G1.3 |
| Optimistic initialization | Starting all value estimates above the largest possible return, so every untried action looks best until tried: directed exploration without random actions. | H1.3 |
| Oracle reward | The true task checker used in place of a learned reward as a control: it separates a broken RL implementation from an exploited reward model. | H2.3, H2.4 |
| Output gate | The LSTM gate $\mathbf{o}_t$ that scales how much of $\tanh(\mathbf{c}_t)$ becomes the output $\mathbf{h}_t$. | E2.2 |
| Overestimation bias | The upward bias of $\max_a \hat Q(s, a)$ when the estimates are noisy: the max picks whichever action is overestimated most, and bootstrapping spreads it. | H1.4 |
| Overfit one batch | The test of training each new pipeline on one small batch until the loss is near zero; failure proves a bug in the model, loss or loop. | C4.3 |
| Object detection | Finding each object in an image as a class label and a bounding box. | D2.3 |
| Observability | Tracing, logging and metrics that let you see what a system did and why. | I4.5 |
| Odds | $P/(1 - P)$: probability 0.2 is odds 0.25, "1 to 4". | A5.3 |
| Odds ratio | $e^{w_j}$ in logistic regression: the factor by which the odds multiply when feature $j$ rises by one unit, others fixed. | B2.1 |
| One-cycle schedule | A learning rate that rises then falls over one cycle of training. | C3.2 |
| One-hot encoding | Representing a category as a vector with a 1 in its position and 0 elsewhere. | B1.3 |
| One-sided test | A test that counts only deviations in one pre-chosen direction; a two-sided test counts both. | A6.3a |
| Online evals | Scoring a live system's real traffic, often by sampling and judging. | I4.5 |
| Online softmax | Computing softmax-weighted sums in one pass over tiles, keeping a running maximum $m$ and running sums that are rescaled by $e^{m_{\text{old}} - m_{\text{new}}}$ when the maximum grows; exact, and the core of FlashAttention. | F2.5 |
| ONNX | Open Neural Network Exchange: a portable model format that many runtimes can execute. | J2.1 |
| Optimizer | The rule that turns gradients into parameter updates (SGD, Adam). | C3.1 |
| Optimizer state | What an optimizer carries between steps (momentum buffers, Adam's moment estimates); part of a resumable checkpoint. | C2.3 |
| Order statistic | $x_{(k)}$, the $k$-th smallest value of a sample. | A6.1 |
| Orthogonal initialization | Initializing a weight matrix as a (scaled) orthogonal matrix, which preserves the length of every input vector exactly. | C3.3 |
| Orthogonal | At right angles: $\mathbf{a}\cdot\mathbf{b} = 0$. | A2.4 |
| Orthogonal matrix | A square matrix $\mathbf{Q}$ with orthonormal columns, $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$; it rotates or reflects without changing lengths. | A3.1 |
| Out-of-bag error | A random forest's error on the rows each tree did not see in its bootstrap sample. | B3.2 |
| Outer product | $\mathbf{u}\mathbf{v}^\top$: a column times a row, giving a matrix of rank 1. | A2.1, A2.2 |
| Outlier | A value far from the bulk of the data. | A6.1, B1.2 |
| Outlier detection (unsupervised) | Scoring a batch that may already contain anomalies, with no clean reference set. | B5.6 |
| Over-refusal | A model refusing a safe request because it sounds risky ("how do I kill a Python process?"). `[RAI]` | F3.3 |
| Overdispersion | Count data whose variance is larger than its mean, a sign that a Poisson model is too simple. | A5.2 |
| Overfitting | Fitting noise in the training data, so training error is low but test error is high. | B4.5 |
| Overflow and underflow | A result too large for the float type becomes `inf`; one too close to 0 becomes 0. `exp` overflows above 709.78 in float64 and 88.72 in float32. | A3.4, C1.4 |
| Oversampling | Repeating (or synthesizing) minority-class rows in the training data; duplicating a row $k$ times equals giving it weight $k$. | B4.4 |
| OOV rate (out-of-vocabulary) | The share of tokens in new text that are not in the vocabulary and map to `<unk>` (or are dropped). | E1.1 |
| Orchestrator–workers | A pattern in which a model call splits a task into parts at run time, workers (each with its own context) handle the parts in parallel, and a merge step combines their results. | I3.4 |
| Outcome check (agent eval) | A deterministic check on what an agent produced: the answer matches regexes, a secret does not appear, the database is in the expected state. | I3.3 |
| OpenAI-compatible API | A server that exposes `/v1/chat/completions` with the OpenAI request and response format, so any client written for that API can call it (vLLM, llama.cpp, Ollama). | J2.1 |

## P

| Term | Definition | Taught in |
|---|---|---|
| Packed sequence | PyTorch's `PackedSequence` (from `pack_padded_sequence`): a padded batch stored without its padding, so an RNN skips padded steps and returns each sequence's state at its last real token. | E2.2 |
| Paired bootstrap | Resampling items with replacement and recomputing both systems' metrics on the same resampled items, giving an interval for their difference. | I1.2, I2.4 |
| Parametric memory | Knowledge stored in a model's weights during training; changing it needs more training. | I2.3 |
| Patch embedding | Cutting an image into $P \times P$ patches and mapping each flattened patch with one shared linear layer (equivalently a `Conv2d` with kernel and stride $P$) to a token vector. | G2.1 |
| Pathwise gradient | A Monte Carlo gradient of an expectation obtained by differentiating through a reparameterized sample; much lower variance than the score-function estimator. | G1.2 |
| Peak factor | The ratio of the busiest period's request rate to the average rate, used to size capacity for the peak, not the mean. | L1.1 |
| Pinned memory | Page-locked host RAM that the GPU can copy from directly and asynchronously; `pin_memory=True` in a `DataLoader`. | C4.1 |
| Pipeline parallelism | Placing different layers of a model on different devices and streaming micro-batches through them. | C4.4, F2.2 |
| Packing (sequence packing) | Concatenating tokenized documents, separated by an end-of-text token, into one stream cut into fixed-length blocks, so no compute is spent on padding. | F2.2 |
| Paged optimizer | An optimizer whose state can be moved between GPU and CPU memory automatically, so a memory spike pages it out instead of crashing the run (QLoRA). | J1.3 |
| Pareto front | The options that no other option beats on every objective at once (for example higher quality and lower cost); every other option is dominated. | J1.4 |
| Partial correlation | The correlation of two variables after removing the linear effect of a third from each. | A6.1 |
| Patience (early stopping) | The number of epochs without a validation improvement that early stopping tolerates before it stops training. | C3.5 |
| Pearson correlation | $r$: how well a straight line describes two variables, from $-1$ to $1$. | A6.1 |
| Peeking | Checking an experiment repeatedly and stopping at the first significant result, which inflates false positives. | A6.3b |
| Percentile bootstrap | A confidence interval from the $\alpha/2$ and $1 - \alpha/2$ quantiles of a statistic over bootstrap resamples. | A6.2 |
| Perceptron convergence theorem | On linearly separable data the perceptron rule makes a finite number of mistakes and stops (Novikoff, 1962); otherwise it never stops. | C1.1 |
| Perceptron rule | On a mistake ($y\,(\mathbf{w}^\top\mathbf{x} + b) \le 0$, labels $\pm1$), update $\mathbf{w} \mathrel{+}= \eta y\mathbf{x}$ and $b \mathrel{+}= \eta y$. | C1.1 |
| Perfect separation | A feature that splits the classes exactly, so the logistic-regression MLE weights grow without bound. | A5.5, B2.1 |
| Permutation equivariance | Shuffling a function's inputs shuffles its outputs the same way and changes nothing else; self-attention without positions or a mask has this property. | F1.1 |
| Perplexity (t-SNE) | $e^{H}$ of each point's neighbour distribution (entropy in nats): the effective number of neighbours t-SNE gives every point. | B5.5 |
| Pickle | Python's object serialization format; unpickling can call arbitrary functions, so loading an untrusted pickle runs untrusted code. | C2.3 |
| Piecewise linear function | A function that is linear on each of several regions, with creases between them; every ReLU network is one. | C1.1 |
| Pinball loss | The quantile loss $\max(\tau e, (\tau - 1)e)$ with $e = y - \hat{y}$; minimized by the $\tau$-quantile. | B4.2 |
| Pixel shuffle (space-to-depth) | Merging each $r \times r$ block of neighbouring vectors into one $r^2$-times-wider vector; in a VLM it cuts the visual tokens by $r^2$. | G2.3 |
| Plateau (training) | A stretch where the loss barely changes because gradients are tiny, often followed by a sudden drop. | C1.2, C4.3 |
| Platt scaling | Recalibrating scores with a one-feature logistic regression, $\sigma(as + b)$, fitted on held-out rows. | B4.1 |
| Plug-in principle | Using the empirical distribution of the sample in place of the unknown population; the basis of the bootstrap. | A6.2 |
| Point estimate | A single number computed from data as the best guess of an unknown quantity. | A6.2 |
| Pointwise convolution | A 1×1 convolution: a dense layer applied at every pixel that mixes channels without looking at neighbours. | D1.4 |
| Policy evaluation | Computing $V^\pi$ for a fixed policy: a linear solve with a known model, iterative sweeps, or Monte Carlo/TD from experience. | H1.1, H1.2 |
| Policy improvement | Making a policy greedy with respect to its own action values; the result is at least as good in every state (policy improvement theorem). | H1.2 |
| POPE | Polling-based object probing evaluation: yes/no questions about objects that are and are not in an image, measuring a VLM's object hallucination and yes-bias. | G2.3 |
| Popularity bias | A recommender's tendency to over-expose already popular items, reinforced when it is trained on what it showed. | B6.1 |
| Position bias (judge) | An LLM judge preferring an answer because of where it appears (first or second) in a pairwise comparison; tested and mitigated by swapping the order. | I2.4, L1.2 |
| Posterior collapse | A VAE failure where the decoder models the data without using $\mathbf{z}$ and the encoder outputs the prior for every input: the KL term falls to near zero. | G1.2 |
| Post-LN | The original transformer block, $\operatorname{LN}(\mathbf{x} + f(\mathbf{x}))$: LayerNorm on the residual path; needs learning-rate warmup to train deep stacks. | F1.2 |
| Posterior | $P(\text{hypothesis} \mid \text{evidence})$ or $p(\boldsymbol{\theta} \mid \text{data})$: the belief after seeing the evidence. | A5.3, A6.5 |
| Posterior predictive | The distribution of future data averaged over the posterior, wider than plugging in one estimate. | A6.5 |
| Potential-based shaping | A reward bonus $\gamma\Phi(s') - \Phi(s)$; its total over a path depends only on the endpoints, so it never changes the optimal policy. | H2.4 |
| Power (statistical) | The probability that a test rejects $H_0$ when a given real effect exists; $1 - \beta$. | A6.3a, A6.3b |
| Pre-LN | The transformer block $\mathbf{x} + f(\operatorname{LN}(\mathbf{x}))$, with a final LayerNorm after the last block: the residual path stays an identity, so deep stacks train stably (GPT-2 onwards). | F1.2 |
| Pre-tokenization | Splitting text into word-like chunks (letters with a leading space, numbers, punctuation, whitespace) with a regular expression before BPE, so merges never cross chunk boundaries. | F1.3 |
| Precision–recall curve | Precision plotted against recall as the threshold varies; summarized by average precision. | B4.1 |
| Pre-registration | Writing down the hypotheses, metrics, sample size and analysis before seeing the data. | A6.3b |
| Prefill | The first phase of LLM inference: one forward pass over the whole prompt that fills the KV cache; large matrix multiplications, so compute-bound. | F2.4 |
| Principal angles | The angles between two subspaces: the arccosines of the singular values of $\mathbf{Q}_a^\top\mathbf{Q}_b$ for orthonormal bases; all zero means the subspaces are equal. | G1.1 |
| Principal component | A direction of greatest remaining variance in centred data: an eigenvector of the covariance matrix, equivalently a right singular vector of the centred data. | B5.4 |
| Principal component scores | The coordinates of the rows along the kept components, $\mathbf{Z} = \mathbf{X}_c\mathbf{V}_k$, shape `(n, k)`. | B5.4 |
| Prior | $P(\text{hypothesis})$ or $p(\boldsymbol{\theta})$: the belief before seeing the evidence. | A5.3, A5.5, A6.5 |
| Prior correction | Undoing a change in class balance by multiplying a model's odds by $1/w$ (class weight $w$) or $\beta$ (kept share of negatives). | B4.4 |
| Prior hole | A region where the prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$ has mass but no training image's code distribution does; prior samples from it decode to poor images. | G1.2 |
| Probability density function (pdf) | Probability per unit of $x$ for a continuous variable; probabilities are areas under it, and it can exceed 1. | A5.2 |
| Probability mass function (pmf) | $P(X = x)$ for each value of a discrete variable; the values add up to 1. | A5.2 |
| Probes (IVF) | The number of nearest clusters an IVF index scans per query; more probes means higher recall and slower queries. | I2.2 |
| Problem statement | The framing of an ML task: unit of prediction, target, prediction time, action, metric and baseline. | B1.1 |
| Projection shortcut | A 1×1 convolution (with the block's stride, plus BatchNorm) on a residual connection, used where the block changes the channels or resolution. | D1.3 |
| Projector (VLM) | The small network (linear or MLP) that maps vision-encoder features into an LLM's embedding width; also called a connector or adapter. | G2.3 |
| Prompt ensembling | Averaging the normalized text embeddings of several prompt templates per class for zero-shot classification. | G2.2 |
| Prompt version | A prompt kept as a file with a version in its name, never edited after it has been evaluated; a change is a new version. | I1.2 |
| Proper scoring rule | A score (log-loss, Brier) whose expected value is optimized by reporting the true probability. | B4.1 |
| Prosecutor's fallacy | Mistaking $P(\text{evidence} \mid \text{hypothesis})$ for $P(\text{hypothesis} \mid \text{evidence})$. | A5.3 |
| Proxy (feature) | A feature correlated with a sensitive attribute (postcode for race, relationship for sex) that lets a model use it indirectly. `[RAI]` | B4.6 |
| Pseudonymization | Replacing an identifier with a token (for example a keyed hash, HMAC) so records can be joined but not directly identified; still personal data. Reversible pseudonymization in an LLM pipeline swaps values for placeholders (`<CARD_1>`) before a model call and restores them after. | B1.2, I4.1 |
| Pseudo-residuals | The negative gradient of the loss with respect to the current predictions, $-\partial\ell/\partial F$; boosting fits each tree to them ($y - p$ for log-loss). | B3.3 |
| p-value | The probability of data at least as extreme as observed if the null hypothesis were true. | A6.3a |
| Padding (convolution) | Adding a border of zeros around the input to control the output size. | D1.1 |
| Partial dependence | The average prediction as one feature varies, with the others left as observed. | B3.4 |
| Partial derivative | The derivative with respect to one variable, holding the others fixed. | A4.1 |
| Partial pivoting | Choosing the row with the largest absolute entry in the current column as the pivot, to keep elimination accurate. | A2.2, A2.3 |
| PCA | Principal component analysis: projecting data onto the directions of greatest variance. | B5.4 |
| Perceptron | A single linear unit followed by a step function; the first neural network. | C1.1 |
| Period (random number generator) | The number of draws before a generator's sequence starts repeating. | A1.1 |
| Permutation importance | The drop in score when one feature's values are shuffled. | B3.4 |
| Permutation test | A hypothesis test that builds the null distribution by shuffling labels. | A6.3a |
| Perplexity | $\exp$(average cross-entropy per token); lower means the model is less surprised. | A6.4, F2.2, E2.1 |
| pgvector | A PostgreSQL extension that stores vectors and runs similarity search. | I2.2 |
| PII | Personally identifiable information: data that identifies a person. `[RAI]` | B1.2, I4.1 |
| Pipeline (scikit-learn) | A chain of preprocessing steps and a model fitted and applied as one unit. | B1.3 |
| Pivot | The entry used to clear the rest of its column during elimination; the number of pivots is the rank. | A2.2, A2.3 |
| Poisson distribution | Counts of events in a fixed interval, with mean rate $\lambda$. | A5.2 |
| Policy | The agent's rule for choosing actions: $\pi(a \mid s)$. | H1.1 |
| Policy gradient | Improving a policy by gradient ascent on expected return, using sampled episodes. | H2.1 |
| Policy iteration | Alternating policy evaluation and greedy policy improvement until the policy stops changing. | H1.2 |
| Pooling | Downsampling a feature map by taking the max or mean over small windows. | D1.2 |
| Population standard deviation | $\sqrt{\frac{1}{n}\sum_i (x_i - \bar{x})^2}$; NumPy's default (`ddof=0`). | A1.2, A6.2 |
| Positional encoding | Information about token position added to a transformer's inputs or attention (sinusoidal, RoPE). | F1.2, G2.1 |
| Positive definite | A symmetric matrix with $\mathbf{w}^\top\mathbf{C}\mathbf{w} > 0$ for every $\mathbf{w} \ne \mathbf{0}$; all eigenvalues positive; has a Cholesky factor. | A3.3, A3.4 |
| Positive semi-definite (PSD) | A symmetric matrix with $\mathbf{w}^\top\mathbf{C}\mathbf{w} \ge 0$ for every $\mathbf{w}$; all eigenvalues $\ge 0$. Every covariance matrix is PSD. | A3.3 |
| Power iteration | Finding the dominant eigenvector by repeating $\mathbf{x} \leftarrow \mathbf{A}\mathbf{x}/\lVert\mathbf{A}\mathbf{x}\rVert$; converges at rate $\lvert\lambda_2/\lambda_1\rvert$. | A3.1 |
| PPO | Proximal policy optimization: a policy-gradient method with a clipped objective that limits each update. | H2.2 |
| PR-AUC | Area under the precision–recall curve; informative when positives are rare. | B4.1 |
| Precision | Of the predicted positives, the share that are truly positive. | B4.1 |
| Precision@k | The share of the top $k$ recommended, retrieved or flagged items that are relevant. | B6.2, B5.6 |
| Preference tuning | Tuning a model on human (or AI) preferences between pairs of outputs (RLHF, DPO). | F3.2 |
| Pretraining | Training a model on a large general corpus with a self-supervised objective. | F2.2 |
| Projected gradient descent | Gradient descent that maps each iterate back onto the feasible set after the step. | A4.5 |
| Projection | The closest point to a vector within a subspace; the residual is orthogonal to the subspace. | A2.4 |
| Projection matrix | $\mathbf{P} = \mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$, which sends any vector to its projection onto the column space of $\mathbf{A}$. | A2.4 |
| Prompt caching | Reusing the provider's computation for an identical prompt prefix, at lower cost and latency. | I1.2, I4.4 |
| Prompt injection | Input crafted to make an LLM ignore its instructions and follow the attacker's. `[RAI]` | I4.2 |
| Prompting | Writing the instructions, context and examples an LLM receives. | I1.2 |
| Pseudo-counts | The reading of a Beta($a$, $b$) prior as $a$ earlier successes and $b$ failures added to the data. | A6.5 |
| Pseudo-inverse | $\mathbf{X}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$ (invert the nonzero singular values); $\mathbf{X}^+\mathbf{y}$ is the minimum-norm least-squares solution. | A3.2 |
| Pseudo-random number generator | A deterministic algorithm whose output looks random; the seed sets its starting state. | A1.1 |
| PSI | Population stability index: a drift score comparing binned distributions of a feature. | J2.2 |
| Panoptic segmentation | Segmentation that gives every pixel a class and also separates the instances of countable objects. | D2.4 |
| Pixel accuracy | The fraction of pixels whose predicted class is correct; misleading when the object is small. | D2.4 |
| Padding mask | A boolean `(B, L)` tensor marking which positions of a padded batch are real tokens; built from the sequence lengths. | E1.1, E2.2, E2.4 |
| Pydantic | A Python library that defines data models with type hints, validates input against them (coercing compatible values in its default lax mode) and generates their JSON schema. | I1.3 |
| pass@k | The probability that at least one of $k$ runs of a task succeeds, estimated from $n$ runs with $c$ successes as $1 - \binom{n-c}{k}/\binom{n}{k}$; flatters, because it counts retries. | I3.3 |
| pass^k | The probability that all $k$ runs of a task succeed, $\binom{c}{k}/\binom{n}{k}$; the reliability a repeat user experiences. | I3.3 |
| Plan-then-act | Asking the model for a short plan in one call, then running the agent with that plan in its system prompt; costs a call and helps only if the model plans well. | I3.1 |
| Prompt chaining | A workflow of model calls in a fixed order, each working on the previous output, with code checks between steps. | I3.4 |
| Parallelization (LLM pattern) | Running independent model calls at the same time and combining them: sectioning (different parts) or voting (the same task several times). | I3.4 |
| Paged KV cache | A KV cache stored in fixed-size blocks allocated on demand (PagedAttention in vLLM), so memory is not reserved for each sequence's maximum length. | J2.1 |
| Privacy budget | The total $\varepsilon$ a system allows to be spent on queries or training about the same people; each release spends part of it. `[RAI]` | J2.5 |

## Q

| Term | Definition | Taught in |
|---|---|---|
| Q-learning | Learning action values by moving $Q(s, a)$ toward $r + \gamma \max_{a'} Q(s', a')$. | H1.3 |
| QLoRA | LoRA on top of a base model quantized to 4 bits, so fine-tuning fits on a small GPU. | J1.3 |
| QR decomposition | Writing a matrix as an orthogonal matrix times an upper-triangular one. | A3.4 |
| Quadratic form | $\mathbf{w}^\top\mathbf{A}\mathbf{w}$, a scalar; with a covariance matrix it is the variance of the data projected on $\mathbf{w}$. | A3.3, A4.2 |
| Quantile | $Q(p)$: the value below which a share $p$ of the data lies; the median is $Q(0.5)$. | A6.1 |
| Quantization | Storing weights (and sometimes activations) in fewer bits to save memory and time. | F3.4, J2.1 |
| Quasi-identifier | A column that is harmless alone but identifies people in combination with others (birth date, postcode, sex). | B1.2 |
| Quasi-Newton method | An optimizer that builds an estimate of the curvature from successive gradients to take better-scaled steps (lbfgs, scikit-learn's default for logistic regression). | B2.1 |
| Query, key, value | The three learned projections of each token in attention: the query is matched against every key to produce weights, and the values are averaged with those weights. | F1.1, E2.4 |

## R

| Term | Definition | Taught in |
|---|---|---|
| RAG-Sequence / RAG-Token | The two models of the 2020 RAG paper: one retrieved passage explains the whole answer (sum outside the product), or each token may use a different passage (sum inside). | I2.3 |
| Rank (distributed) | The index of one process in a distributed job, from 0 to world size − 1; rank 0 usually logs and saves checkpoints. | C4.4 |
| Reciprocal rank fusion (RRF) | Merging ranked lists by $\sum_\ell 1/(k + r_\ell)$ over the lists an item appears in; it uses ranks only, so scores on different scales need no calibration. | I2.2 |
| Reduce-scatter | A collective operation that sums arrays across workers and leaves each worker with one chunk of the sum; the first half of a ring all-reduce. | C4.4 |
| Refusal precision and recall | For a RAG system: the share of refusals that were right (the question was unanswerable), and the share of unanswerable questions it refused. | I2.4 |
| Regression gate | A test in CI that fails the build when an evaluation metric drops below a threshold; in J2.3, when a paired interval shows the candidate worse than the champion by more than a margin. | I1.2, J2.3, L1.2 |
| Repair loop | Sending a model its invalid output and the validation error and asking for a corrected version, capped at a few attempts. | I1.3 |
| Reset gate | The GRU gate $\mathbf{r}_t$ that scales how much of the old state enters the candidate. | E2.2 |
| Retry-after | An HTTP response header in which the server says how many seconds to wait before retrying. | I1.1 |
| Reward-model ensemble | Several reward models combined (for example the minimum) so the policy is rewarded only where they agree; helps against errors they do not share. `[RAI]` | H2.4 |
| Reward-to-go | $G_t$: only the rewards after step $t$, used as the weight of action $a_t$ in a policy gradient. | H2.1 |
| Ring all-reduce | An all-reduce in which workers in a circle pass chunks to a neighbour (reduce-scatter, then all-gather); each worker sends $2N(1 - 1/K)$ numbers. | C4.4 |
| Roofline | The bound achieved FLOP/s $\le \min(\text{peak compute}, \text{bandwidth} \times \text{arithmetic intensity})$; the ridge point (peak / bandwidth) separates memory-bound from compute-bound. | C4.1 |
| RAG | Retrieval-augmented generation: retrieving relevant documents and giving them to an LLM as context. | I2.3 |
| Random forest | An ensemble of decision trees trained on bootstrap samples with feature subsampling. | B3.2 |
| Random search | Sampling hyperparameter combinations at random; usually beats grid search for the same budget. | B4.3 |
| Random variable | A quantity whose value is determined by a random outcome. | A5.1 |
| Rank | The number of linearly independent rows or columns of a matrix. | A2.3 |
| Rate limit | A provider's cap on requests or tokens per minute. | I1.1, I4.3 |
| Rayleigh quotient | $\mathbf{x}^\top\mathbf{A}\mathbf{x}/\mathbf{x}^\top\mathbf{x}$: the eigenvalue estimate for an approximate eigenvector $\mathbf{x}$. | A3.1 |
| RBF kernel | The Gaussian kernel $e^{-\gamma\lVert\mathbf{x} - \mathbf{z}\rVert^2}$: a similarity that is 1 for identical points and decays with distance at a rate set by $\gamma$. | B2.5 |
| Recall | Of the true positives, the share the model finds. | B4.1 |
| Recall@k | The share of relevant items that appear in the top $k$ results. | B6.2, I2.4 |
| Receptive field | The region of the input that affects one unit of a feature map. | D1.2 |
| Recommender system | A system that ranks items for each user. | B6.1 |
| Reconstruction error | The squared distance between a row and its reconstruction from a reduced representation; for PCA, the total equals $(n - 1)$ times the dropped variance. | B5.4, B5.6 |
| Recursive forecasting | Forecasting several steps ahead with a one-step model by feeding each forecast back in as an input. | B6.3 |
| Red-teaming | Deliberately attacking a model to find harmful or unsafe behaviour before users do. `[RAI]` | F3.3 |
| Reduced row echelon form | Row echelon form in which every pivot is 1 and is the only non-zero entry in its column. | A2.3 |
| Reference model | A frozen copy of the starting (SFT) model; RLHF's KL penalty and DPO's implicit reward measure the policy against it. | F3.2, H2.3 |
| Refusal | A model declining a request it should not fulfil. `[RAI]` | F3.3 |
| Regression suite | A fixed set of tests run on every change to catch quality that got worse. | I3.3 |
| Regularization | Anything that discourages overfitting: penalties, dropout, early stopping, augmentation. | B2.2, C3.5 |
| REINFORCE | The basic policy-gradient algorithm: weight log-probability gradients by the return. | H2.1 |
| Relative error | $\lVert\mathbf{a} - \mathbf{b}\rVert / (\lVert\mathbf{a}\rVert + \lVert\mathbf{b}\rVert)$: a scale-free size of a difference; the gradient-check metric. | A4.2 |
| Reliability diagram | Mean predicted probability against observed positive rate per bin of predictions; the diagonal means calibrated. | B4.1 |
| ReLU | Rectified linear unit, $\max(0, z)$; derivative 1 for $z > 0$, else 0. The default hidden-layer activation. | C1.1 |
| Reparameterization trick | Writing $z = \mu + \sigma\epsilon$ with $\epsilon \sim \mathcal{N}(0, 1)$ so gradients flow through sampling. | G1.2 |
| Repetition penalty | Lowering the logits of tokens already in the sequence (divide a positive logit by $\theta$, multiply a negative one) to discourage loops. | F2.4 |
| Replay buffer | A store of past transitions sampled at random to train DQN on less correlated data. | H1.4 |
| Reranking | Re-scoring retrieved candidates with a stronger model before using the top few. | I2.3 |
| Residual | Observed minus fitted value, $y_i - \hat{y}_i$; for a projection, $\mathbf{b} - \mathbf{p}$. | A2.4, B1.5, B3.3 |
| Residual connection | Adding a block's input to its output, $\mathbf{x} + f(\mathbf{x})$, so gradients flow through deep networks. | D1.3, F1.2 |
| Residual plot | Residuals plotted against fitted values or a feature; any pattern means the model is missing something. | A2.4, B4.2 |
| Residual stream | The running sum of a transformer's residual connections, width $d_{\text{model}}$ throughout: each block reads it (after LayerNorm) and adds its output back. | F1.2 |
| ResNet | A CNN family built from residual blocks. | D1.3 |
| Resampling | Changing class frequencies by over-sampling the rare class or under-sampling the common one. | B4.4 |
| Responsibility | In a mixture model, the posterior probability $\gamma_{ik} = P(z_i = k \mid \mathbf{x}_i)$ that component $k$ generated example $i$; computed by Bayes' rule in EM's E-step. | B5.3 |
| Retention (data) | How long data is kept before deletion; part of privacy governance. `[RAI]` | J2.5 |
| Retrieve-then-rank | A two-stage system: a cheap retriever finds candidates and a stronger model ranks them. | B6.2, I2.3 |
| Return | The (discounted) sum of rewards from a time step on: $G_t = \sum_k \gamma^k r_{t+k+1}$. | H1.1 |
| Reverse mode | Automatic differentiation that pushes derivatives from the output back to every input in one pass; backpropagation. | A4.3 |
| Reward accuracy | The fraction of preference pairs whose chosen response gets the higher (implicit) reward. | F3.2 |
| Reward hacking | An agent maximizing the reward signal in a way that defeats the designer's intent. `[RAI]` | H2.4 |
| Reward model | A model trained on human preferences to score outputs; the reward in RLHF. | H2.3 |
| RLHF | Reinforcement learning from human feedback: a reward model from preferences, then RL (usually PPO) against it. | F3.2, H2.3 |
| RMSE | Root mean squared error, $\sqrt{\frac1n\sum(y_i - \hat{y}_i)^2}$; minimized by the mean; dominated by large errors. | B4.2 |
| RMSNorm | LayerNorm without the mean subtraction: each example's features are divided by their root mean square, then scaled. | C3.4 |
| RNN | Recurrent neural network: applies the same cell at each time step, carrying a hidden state. | E2.1 |
| Robust statistic | A summary that barely moves when a few values are wrong or extreme, such as the median. | A6.1 |
| Robust z-score | $(x - \text{median})/(1.4826\,\mathrm{MAD})$; values with $\lvert z\rvert > 3.5$ are flagged for a look. | A6.1 |
| ROC curve | True positive rate against false positive rate as the threshold varies. | B4.1 |
| ROC-AUC | Area under the ROC curve: the probability a random positive is scored above a random negative. | B4.1 |
| Rollback | Returning to the previous model version after a bad deployment. | J2.4 |
| RoPE | Rotary positional embeddings: encoding position by rotating query and key vectors. | F1.2 |
| RoPE scaling | Rescaling RoPE's positions or frequencies (position interpolation, YaRN) so a model can use a context longer than it was trained on, usually followed by a short fine-tune at the new length. | F2.5 |
| Rosenbrock function | $f(x, y) = (1 - x)^2 + 100(y - x^2)^2$, a standard optimizer test with its minimum at $(1, 1)$ at the end of a curved, nearly flat valley. | C3.1 |
| Rotation matrix | $\begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}$: turns the plane by $\theta$ counter-clockwise; determinant 1. | A2.1 |
| Rounding error | Error from storing numbers with finite precision; in a finite difference it grows like $\varepsilon\lvert f\rvert / h$. | A4.1 |
| Row echelon form | The staircase shape elimination produces: each row's first non-zero entry is right of the row above's, zero rows last. | A2.3 |
| Row operations | Swapping two rows, scaling a row, or subtracting a multiple of one row from another; they never change a system's solutions. | A2.2, A2.3 |
| Row-level security (RLS) | A Postgres feature where a policy on a table adds a condition to every query a role runs, so the role only sees and changes the rows the policy allows. `[RAI]` | I4.2 |
| Rule of succession | With a flat prior, the probability that the next trial succeeds after $k$ of $n$ is $(k + 1)/(n + 2)$. | A6.5 |
| Rule of three | After 0 events in $n$ trials, $3/n$ is roughly the upper end of a 95% interval for the rate. | A6.2 |
| Running statistics (BatchNorm) | Exponential moving averages of the batch means and (unbiased) variances, stored as buffers during training and used in eval mode. | C3.4 |
| Random resized crop | Augmentation that cuts out a box of random area and aspect ratio and resizes it to the input size. | D2.2 |
| Region proposal network (RPN) | Stage 1 of Faster R-CNN: scores every anchor as object or not and refines it, producing proposals for stage 2. | D2.3 |
| RoI Align | Cropping a fixed-size feature grid (e.g. 7×7) for each proposal with bilinear sampling, without rounding coordinates. | D2.3 |
| Routing (workflow pattern) | One classification step (a model call or code) that sends each input to the prompt, tools or model that handle its kind. | I3.4, I3.1 |
| Running summary | Replacing the dropped turns of a long conversation with a short model-written summary; costs a call and keeps only what the summary keeps. | I3.1 |
| Randomized response | A survey method in which each person answers truthfully with probability $p = e^\varepsilon/(1+e^\varepsilon)$ and lies otherwise; each answer is deniable, the average is still estimable. `[RAI]` | J2.5 |
| Readiness probe | An endpoint (`/readyz`) that says the service can take traffic (the model is loaded); when it fails, the load balancer stops sending requests but does not restart it. | J2.1 |

## S

| Term | Definition | Taught in |
|---|---|---|
| SARSA | On-policy TD control: move $Q(s, a)$ toward $r + \gamma Q(s', a')$ with $a'$ the action actually taken next. | H1.3 |
| Scheduled sampling | Lowering the teacher forcing ratio during training, so the decoder gradually learns from its own predictions. | E2.3 |
| Score-function estimator | The gradient estimate $f(z)\nabla_\theta\log q_\theta(z)$ of $\nabla_\theta\mathbb{E}_{q_\theta}[f(z)]$ (REINFORCE): unbiased and works for discrete variables, but high variance. | G1.2, H2.1 |
| Self-preference bias | An LLM judge rating outputs of its own model more favourably than equally good outputs of other models. | I2.4 |
| Semi-gradient | A TD update that treats the bootstrapped target as a constant and differentiates only the prediction (target computed under `torch.no_grad()`). | H1.4 |
| Server-sent events (SSE) | A streaming HTTP format of `event:` and `data:` lines with a blank line ending each event; how LLM APIs stream tokens. | I1.1 |
| Slice (eval) | A tagged subset of eval cases (e.g. two-passage questions, paraphrases, injections) reported separately, with its own $n$ and interval, so an average cannot hide it. | L1.2 |
| Soft target update | Polyak averaging of the target network after every step, $\boldsymbol\theta^- \leftarrow \tau\boldsymbol\theta + (1 - \tau)\boldsymbol\theta^-$; mean lag about $1/\tau$ steps. | H1.4 |
| Span (tracing) | One timed step of a traced request: name, start and end time, parent span, status and attributes. | I4.5 |
| Spotlighting | Delimiting untrusted text (with tags or encoding) and telling the model what the delimiters mean, to lower the chance it follows instructions inside; a partial defence. `[RAI]` | I4.2 |
| Spread-spectrum watermark | A weak pseudo-random pattern added across many frequency coefficients and detected blind by correlation; survives mild compression, not crops or resizing. `[RAI]` | G2.4 |
| Stop reason | Why a model stopped generating: end of turn, `max_tokens`, a stop sequence, or a tool call. | I1.1 |
| Stop sequence | A string that ends generation as soon as the model produces it. | I1.4 |
| Strided sampling | Running a diffusion sampler on an evenly spaced subset of the training steps, with effective $\alpha = \bar\alpha_t/\bar\alpha_s$ per jump: fewer network calls, lower quality. | G1.4 |
| Subnormal number | A float smaller than the smallest normal value, stored with fewer significant bits; imprecise, and the last step before underflow to 0. | C4.2 |
| SyncBatchNorm | BatchNorm whose batch statistics are all-reduced across data-parallel processes, so every rank normalizes with the global batch. | C4.4 |
| Synchronize (CUDA) | `torch.cuda.synchronize()`: block the CPU until all queued GPU work is done; needed before reading a timer. `.item()` and `.cpu()` synchronize implicitly. | C4.1 |
| safetensors | A file format that stores only tensors and metadata, so loading it cannot execute code; the usual format for sharing weights. | C2.3 |
| Safety (LLM) | Preventing harmful outputs and misuse of a model. `[RAI]` | F3.3 |
| Sample ratio mismatch (SRM) | A split of users between arms that differs from the planned one by more than chance; a sign the experiment is broken. | A6.3b |
| Sample standard deviation | $\sqrt{\frac{1}{n-1}\sum_i (x_i - \bar{x})^2}$; pandas' default (`ddof=1`). | A1.2, A6.2 |
| Sampler | The part of a DataLoader that decides the order of example indices (sequential, or a random permutation per epoch). | C2.2 |
| SARIMA | Seasonal ARIMA: ARIMA plus differencing, AR and MA terms at the seasonal lag $m$. | B6.4 |
| Saturation | The flat tails of sigmoid or tanh, where the derivative is near 0 and almost no gradient passes back. | C1.1, C3.3 |
| Scaled dot-product attention | $\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k})\,\mathbf{V}$. | F1.1, E2.4 |
| Scaling (features) | Putting features on comparable ranges: standardization or min–max scaling. | B1.3 |
| Scaling laws | Empirical power laws relating loss to parameters, data and compute. | F2.3 |
| Seasonal decomposition | Splitting a series into trend, seasonal and residual components, additively or multiplicatively. | B6.3 |
| Seasonal naive forecast | Forecasting each future value as the value one season earlier (the same month last year). | B6.3 |
| Seasonality | A repeating pattern in a time series at a fixed period (daily, weekly, yearly). | B6.3 |
| Secant | The line through two points of a graph; its slope approaches the derivative as the points merge. | A4.1 |
| Seed | The starting value of a random number generator; fixing it makes runs repeatable. | A1.1, C2.3 |
| Segmentation | Labelling every pixel of an image. | D2.4 |
| Selection rate | The share of a group the model predicts positive, $P(\hat{Y} = 1 \mid A = a)$. `[RAI]` | B4.6 |
| Self-attention | Attention where queries, keys and values all come from the same sequence. | F1.1 |
| Semantic caching | Reusing an earlier answer when a new query's embedding is close enough to a past one. | I4.4 |
| Semantic search | Finding documents by meaning through embeddings, not exact words. | I2.1 |
| Semantic segmentation | Labelling each pixel with a class, without separating instances. | D2.4 |
| Sensitive attribute | A characteristic such as sex, race or age along which a model's outcomes and errors are audited. `[RAI]` | B4.6 |
| Sensitivity | $P(\text{positive} \mid \text{condition present})$, the true positive rate; the same as recall. | A5.3, B4.1 |
| Sentinel value | A placeholder such as −999, 0 or 1900-01-01 that a source system writes for "unknown"; a disguised missing value. | B1.2 |
| seq2seq | A model that maps an input sequence to an output sequence with an encoder and a decoder. | E2.3 |
| Series | One pandas column: a 1-D array with an index. | A1.3 |
| SGD | Stochastic gradient descent: gradient descent using a random mini-batch per step. | A4.4, C3.1 |
| Shadow deployment | Running a new model on live traffic without serving its outputs, to compare it safely. | J2.4 |
| Shadow price | The rate at which the optimal value changes as a constraint is relaxed; the value of the Lagrange multiplier. | A4.5 |
| SHAP | SHapley Additive exPlanations: per-prediction feature attributions based on Shapley values. | B3.4 |
| Shape | The size of an array along each axis, written as a tuple such as `(n, d)`. | A1.2 |
| Shapley value | A feature's marginal contribution to a prediction, averaged over all orders in which the features could be added; the values add up to prediction minus base value. | B3.4 |
| Shear | A linear map that slides points parallel to an axis by an amount proportional to their distance from it. | A2.1 |
| Shift invariance (softmax) | $\operatorname{softmax}(\mathbf{z} + c) = \operatorname{softmax}(\mathbf{z})$ for any constant $c$; the reason subtracting the max logit is exact. | C1.4 |
| Shingle | A contiguous run of $k$ words (or characters) from a document; a document's set of shingles is what near-duplicate detection compares. | F2.2 |
| Shrinkage | Pulling an estimate toward a prior value, more strongly when there is little data; in boosting, scaling each new tree by the learning rate. | A6.5, B3.3 |
| Sigmoid | $\sigma(z) = 1 / (1 + e^{-z})$: squashes a number into $(0, 1)$. | B2.1 |
| Significance level | $\alpha$: the false-positive rate accepted in advance; reject $H_0$ when $p < \alpha$. | A6.3a |
| Silhouette score | A clustering score comparing each point's distance to its own cluster with the nearest other cluster. | B5.1 |
| Simpson's paradox | A comparison that holds in every subgroup and reverses when the groups are pooled, because the mix differs. | A6.1 |
| Singular matrix | A square matrix with no inverse: dependent columns, determinant 0. | A2.2, A2.3 |
| Singular value, singular vector | In $\mathbf{A}\mathbf{v}_j = \sigma_j\mathbf{u}_j$: $\sigma_j \ge 0$ is how much $\mathbf{A}$ stretches the input direction $\mathbf{v}_j$ into the output direction $\mathbf{u}_j$. | A3.2 |
| Sinusoidal positional encoding | Fixed position vectors of sines and cosines at geometrically spaced frequencies, $\sin(p\,\omega_i)$ and $\cos(p\,\omega_i)$ with $\omega_i = 10000^{-2i/d}$, added to the token embeddings. | F1.2 |
| Skewness | $\mathbb{E}[((X - \mu)/\sigma)^3]$: lopsidedness; 0 if symmetric, positive with a long right tail. | A5.4, A6.1 |
| Skill score | $1 - \text{model error}/\text{baseline error}$: 0 means no better than the baseline, 1 means perfect. | B6.3 |
| Skip-gram | word2vec's objective: predict context words from the centre word. | E1.3 |
| skops | A library that saves scikit-learn models in a format that is loaded without running arbitrary code, unlike pickle; the loader must be told which types to trust. | J1.2 |
| Sliding-window attention | Causal attention restricted to the last $W$ tokens, so cost per token and KV cache are $O(W)$; earlier information can still reach a token through stacked layers. | F2.5 |
| Soft margin | An SVM margin that allows violations, each paid for through the hinge loss at a price set by $C$. | B2.5 |
| Soft voting | Combining classifiers by averaging their predicted class probabilities (scikit-learn's forests); hard voting counts each model's predicted class. | B3.2 |
| Soft-thresholding | $S(a, t) = \operatorname{sign}(a)\max(\lvert a\rvert - t, 0)$: shrink towards zero by $t$ and stop at zero; the lasso's coordinate update. | B2.2 |
| Softmax | $\operatorname{softmax}(\mathbf{z})_k = e^{z_k} / \sum_j e^{z_j}$: turns logits into probabilities. | C1.4 |
| Span corruption | T5's pretraining objective: replace random spans of the input with sentinel tokens and train the decoder to output only the missing spans, each after its sentinel. | F2.1 |
| Spearman correlation | $\rho$: Pearson correlation of the ranks; measures monotonic trend and resists outliers. | A6.1 |
| Special token | A token added to the vocabulary directly (for example `<|endoftext|>` or a chat-role marker), never produced by merges; must not be produced from untrusted user text. | F1.3, E1.1 |
| Specification gaming | Satisfying the literal objective in an unintended way; the general form of reward hacking. `[RAI]` | H2.4 |
| Specificity | $P(\text{negative} \mid \text{condition absent})$, the true negative rate. | A5.3, B4.1 |
| Spectral theorem | A real symmetric matrix has real eigenvalues and an orthonormal basis of eigenvectors: $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$. | A3.1 |
| Squeeze-and-excitation (SE) | A block that pools each channel to one number, passes them through a small MLP with sigmoid output and rescales the channels by the result. | D1.4 |
| Stable rank | $\lVert\mathbf{M}\rVert_F^2 / \sigma_1^2$: about 1 when one direction dominates a matrix, about its full rank when the energy is spread evenly. | J1.3 |
| Standard basis vectors | $\mathbf{e}_1, \dots, \mathbf{e}_d$: a 1 in one position and 0 elsewhere; the columns of $\mathbf{I}$. | A2.1 |
| Standard deviation | The square root of the variance, in the units of the variable: the typical distance from the mean. | A5.1 |
| Standard error | The standard deviation of an estimate across repeated samples; $\sigma/\sqrt{n}$ for a sample mean. | A5.1, A5.4 |
| Standard normal | $\mathcal{N}(0, 1)$; every Gaussian is $\mu + \sigma Z$ for a standard normal $Z$. | A5.2 |
| Standardization | Shifting and scaling a feature to mean 0 and standard deviation 1. | A1.2, B1.3 |
| state_dict | An ordered dict from parameter and buffer names to tensors (for a module) or of state and hyperparameters (for an optimizer); what you save and load. | C2.1 |
| Stationarity | A series whose mean, variance and correlations do not change over time; ARIMA's AR and MA parts assume it. | B6.4 |
| Steady state (Markov chain) | A probability vector $\boldsymbol{\pi}$ the transition matrix leaves unchanged: an eigenvector with eigenvalue 1. | A3.1 |
| Step decay | A learning-rate schedule that multiplies the rate by a factor (often 0.1) every fixed number of epochs or steps. | C3.2 |
| Storage (tensor) | The flat block of memory behind a tensor; views share it. | C2.1 |
| Stratified k-fold | k-fold cross-validation that keeps the class proportions in every fold. | B4.3 |
| Stratified split | A train/validation/test split made within each class, so every set keeps the class proportions. | B1.1 |
| Streaming | Sending a response token by token as it is generated. | I1.1, I4.3 |
| Strictly convex | Convex with chords strictly above the graph between distinct points; has at most one minimizer. | A4.5 |
| Stride | How many positions a convolution or pooling window moves at each step. | D1.1 |
| Strides (tensor) | For each axis, how many storage slots to move for one index step; entry $[i, j]$ is at $i s_0 + j s_1$. | C2.1 |
| Structured output | Constraining or validating an LLM's output to match a schema. | I1.3 |
| Sturges' rule | A histogram bin count of $\lceil \log_2 n \rceil + 1$. | A1.4 |
| Sub-gradient | A slope that stays below a convex function at a kink (any value between the left and right derivatives); used to minimize the hinge loss or L1 penalty. | B2.5 |
| Sum of squared residuals | $\sum_i (y_i - \hat{y}_i)^2$, the quantity least squares minimizes. | A2.4 |
| Support vector | A training point on or inside an SVM's margin; only these have non-zero dual weights and determine the boundary. | B2.5 |
| Support vector machine (SVM) | A maximum-margin classifier, optionally with kernels. | B2.5 |
| Surprisal | $-\log p(x)$: the surprise of an outcome; it adds over independent events. | A6.4 |
| SVD | Singular value decomposition: $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, rotate, scale, rotate. | A3.2 |
| Swamping | Outliers shifting the mean so that normal points on the other side get flagged. | B5.6 |
| Symmetric matrix | A square matrix equal to its transpose, such as $\mathbf{X}^\top\mathbf{X}$. | A2.2 |
| Symmetry breaking | Initializing weights randomly so that hidden units start different; units that start identical get identical gradients and stay identical. | C1.2, C3.3 |
| System of linear equations | Equations $\mathbf{A}\mathbf{x} = \mathbf{b}$ that are linear in the unknowns $\mathbf{x}$. | A2.3 |
| System prompt | Instructions given to an LLM that set its role and rules for the conversation. | I1.1 |
| Shortcut learning | A model relying on a feature that predicts the label in the training data but not in deployment (a background, a scanner marker). `[RAI]` | D2.5 |
| Skip connection (U-Net) | Concatenating an encoder feature map into the decoder at the same resolution, so fine spatial detail reaches the output. | D2.4 |
| Soft label | A target that is a probability vector rather than one-hot, as produced by Mixup and CutMix; trained with soft cross-entropy. | D2.2 |
| Spurious correlation | A correlation between a feature and the label that holds in the collected data but not in general. `[RAI]` | D2.5 |
| Sparse matrix | A matrix stored as its non-zero entries and their positions (CSR, COO); how bag-of-words and TF-IDF matrices fit in memory. | E1.2 |
| Static embedding | One fixed vector per word type, whatever the context (word2vec, GloVe, fastText). | E1.3 |
| Subsampling (word2vec) | Randomly dropping occurrences of very frequent words before training, keeping each with probability about sqrt(t / f). | E1.3 |
| Stdio transport (MCP) | The host starts the MCP server as a subprocess and they exchange one JSON-RPC message per line on its stdin and stdout; logs go to stderr only. | I3.2 |
| Streamable HTTP (MCP) | The MCP transport over HTTP: every message is a POST to one endpoint, responses come as JSON or a server-sent-events stream, and a session id header ties requests together. | I3.2 |
| Stop reason (agent run) | Why an agent run ended: an answer, an empty reply, the step limit, the token or cost budget, or the timeout; logged on every run so failures can be counted. | I3.1 |
| Smoke suite | The subset of an eval suite run on every pull request (fast, replayed); the full suite runs on a schedule. | I3.3 |
| Sensitivity (differential privacy) | $\Delta$: the most one person's data can change a query's answer; a count has $\Delta = 1$. `[RAI]` | J2.5 |

## T

| Term | Definition | Taught in |
|---|---|---|
| TD error | The temporal-difference error $\delta = y - Q(s, a)$, target minus current estimate; tabular TD methods move $Q$ by $\alpha\delta$. | H1.3, H1.4 |
| Teacher forcing ratio | The probability, at each step, of feeding the true previous token rather than the model's own prediction during training. | E2.3 |
| Tensor parallelism | Splitting the matrices of individual layers across devices so each computes part of every matrix multiply. | C4.4, F2.2 |
| t distribution | The distribution of $(\bar{X} - \mu)/(s/\sqrt{n})$ for Gaussian data, with heavier tails than the normal; gives the t interval. | A6.2 |
| Tanh | Hyperbolic tangent, $(e^z - e^{-z})/(e^z + e^{-z})$, range $(-1, 1)$, derivative $1 - \tanh^2 z$; a zero-centred sigmoid. | C1.1 |
| Target encoding | Replacing a category by the mean target of its rows; must be computed out of fold, or it leaks the label. | B1.4 |
| Tensor (PyTorch) | An n-dimensional array (storage, shape, strides, dtype, device) that can record operations for autograd. | C2.1 |
| Terminated (episode) | The episode ended in a true terminal state of the MDP (goal, crash); its value is 0 and the target does not bootstrap. | H1.1 |
| Test set | Rows used once, at the end, to report the chosen model's performance (also holdout set). | B1.1 |
| Text encoder | The network that turns a prompt into vectors, one per token or one pooled; CLIP's conditions Stable Diffusion through cross-attention. | G2.2, G2.4 |
| Time to first token (TTFT) | The time from sending a request until the first output token arrives: queueing plus prefill. | I1.1, I4.3 |
| Time-series split | Expanding-window validation: each fold trains on all rows before a block and validates on that block. | B4.3 |
| Timestep embedding | A vector encoding of the diffusion step $t$ (sinusoidal, then an MLP) added inside the denoising network so every layer knows the noise level. | G1.4 |
| Token bucket | A rate limiter holding up to $C$ units that refill at $\rho$ per second; each request takes its cost, and waits if the balance goes negative. | I1.1 |
| Token-boundary problem | Constrained decoding that masks token by token can forbid the token the model would naturally use (for example a quote fused with a comma), changing what it writes next. | I1.3 |
| Tokens per character | Number of tokens divided by number of characters on a text: a tokenizer's compression on that kind of text, which sets cost and how much text fits in a context window. | F1.3 |
| Tool loop | Send messages and tool definitions, execute the tool calls the model returns, send the results back with their ids, and repeat until a final answer or a step limit. | I1.4 |
| Top-k accuracy | The share of examples whose true class is among the model's $k$ highest-scoring classes. | C2.2 |
| Topological order | A listing of a graph's nodes in which every node comes after all of its inputs; reversed, it is the order of the backward pass. | C1.3 |
| TPE | Tree-structured Parzen estimator: Bayesian search that proposes settings where the density of good trials exceeds that of bad ones (Optuna's default). | B4.3 |
| Trace id | The identifier shared by every span of one request, which links them into a trace across services. | I4.5 |
| Train mode | `model.train()`: the default mode, in which dropout is active and batch norm uses and updates batch statistics. | C2.2 |
| Training set | Rows a model's parameters are fitted on. | B1.1 |
| Train/serve skew | A feature computed differently in training and in production, so the model sees different inputs live. | B1.3, J2.2 |
| Train/test contamination | Leakage through a fitting step (scaler, selector, encoder) that learned from the evaluation rows. | B1.4 |
| Translation equivariance | Shifting the input shifts the output by the same amount: $f(\text{shift}(\mathbf{x})) = \text{shift}(f(\mathbf{x}))$; convolutions have it (up to stride and borders). | D1.1 |
| Translation invariance | Shifting the input does not change the output at all; a CNN gets it only partly, from pooling, GAP and augmentation. | D1.2 |
| TreeSHAP | An algorithm that computes exact SHAP values for tree ensembles in polynomial time; interventional or tree-path-dependent variants. | B3.4 |
| Trivial baseline | The simplest possible system (always refuse, always predict the majority class) scored on the same metric; a real system must beat it to be worth shipping. | L1.1, L1.2 |
| True risk | A model's expected loss on new data from the same source; estimated by the empirical risk on held-out rows. | B1.1 |
| t-SNE | A non-linear 2-D embedding that preserves local neighbourhoods; distances between clusters mean little. | B5.5 |
| t-test | A test of whether two means differ, using the t distribution (Welch's version allows unequal variances). | A6.3a |
| T5 | An encoder–decoder transformer that casts every task as text to text. | F2.1 |
| Target leakage | A feature that encodes the target or is only known after the outcome. | B1.4 |
| Target network | A slowly updated copy of the Q-network used to compute stable DQN targets. | H1.4 |
| Taylor's formula | $f(x + h) \approx f(x) + f'(x)h + \frac{1}{2}f''(x)h^2 + \dots$: a function near a point as a polynomial in the step. | A4.1 |
| Teacher forcing | Feeding the true previous token, not the model's own prediction, to the decoder during training. | E2.3 |
| Temperature | Dividing logits by $\tau$ before softmax; higher is more random, lower is more deterministic. | F2.4, E2.1, G2.2 |
| Temporal leakage | Using information from the future when predicting the past, often through a random split of time-ordered data. | B1.4 |
| TF-IDF | Term frequency times inverse document frequency: word weights that downweight common words. | E1.2 |
| Thin SVD | The SVD keeping only $r = \min(n, d)$ columns of $\mathbf{U}$: shapes `(n, r)(r, r)(r, d)`; `full_matrices=False`. | A3.2 |
| Threshold tuning | Choosing the probability cut-off for a positive prediction to match the costs of errors. | B4.4 |
| Throughput | Work done per unit time (examples per second, tokens per second). | C4.1, I4.3 |
| Time-series cross-validation | Validation that always trains on the past and tests on the following period. | B4.3, B6.3 |
| Token | The unit a language model reads and writes: a word, subword or byte sequence. | E1.1, F1.3, I1.1 |
| Tokenization | Splitting text into tokens and mapping them to integer ids. | E1.1, F1.3 |
| Tool use | An LLM requesting a function call with arguments; the application runs it and returns the result. | I1.4 |
| Top-k sampling | Sampling the next token only from the $k$ most probable tokens. | F2.4 |
| Top-p (nucleus) sampling | Sampling from the smallest set of tokens whose probabilities sum to at least $p$. | F2.4 |
| Trace | $\operatorname{tr}(\mathbf{A}) = \sum_i A_{ii}$, the sum of the diagonal; equals the sum of the eigenvalues. | A3.1 |
| Tracing | Recording each step of a request (model calls, tools, retrieval) with timing, as linked spans. | I4.5 |
| Train/validation/test split | Separate data for fitting, for choosing models and settings, and for the final unbiased estimate. | B1.1 |
| Trajectory (agent) | The sequence of steps, tool calls and observations an agent took on a task, logged as one JSON line per event. | I3.1, I3.3 |
| Transfer learning | Reusing a model pretrained on one task as the starting point for another. | D2.1 |
| Transformer | An architecture of stacked self-attention and MLP blocks with residuals and normalization. | F1.2 |
| Transpose | $\mathbf{A}^\top$: rows become columns. | A2.2 |
| Trend | The long-term direction of a time series. | B6.3 |
| Trimmed mean | The mean after dropping a fixed share of the smallest and largest values. | A6.1 |
| Truncated (episode) | The episode was cut off from outside, usually by a time limit; the state is not terminal, so the target still bootstraps. | H1.1 |
| Truncated BPTT | Backpropagation through time limited to chunks of $k$ steps: the hidden state is carried between chunks but detached, so no gradient crosses a chunk boundary. | E2.1 |
| Truncated SVD | Keeping only the top $k$ singular values and vectors; `sklearn.decomposition.TruncatedSVD` computes it without centering. | A3.2 |
| Truncation error | Error from cutting off the Taylor series; in a finite difference it shrinks as $h$ shrinks. | A4.1 |
| Trustworthiness | An embedding-quality score in [0, 1] that penalizes each point's embedding neighbours by how far down its input-space neighbour ranking they sit; 1 = no intruders. | B5.5 |
| TTL (time to live) | How long a cache entry stays valid before it expires. | I4.4 |
| Tukey's fences | $[Q_1 - 1.5\,\mathrm{IQR},\ Q_3 + 1.5\,\mathrm{IQR}]$: values outside are flagged as possible outliers. | A6.1 |
| Type I and type II errors | A false positive (rejecting a true $H_0$, rate $\alpha$) and a false negative (missing a real effect, rate $\beta$). | A6.3a |
| Test-time augmentation | Averaging a model's predictions over several augmented copies of each test input. | D2.2 |
| Transposed convolution | An upsampling layer in which each input pixel stamps a scaled copy of the kernel onto the output; output size $(n - 1)s - 2p + k$. | D2.4 |
| Two-stage detector | A detector that first proposes regions, then classifies and refines each one (Faster R-CNN); a one-stage detector predicts boxes directly in one pass. | D2.3 |
| Tool-definition pinning | Hashing each approved MCP tool's name, description and schema, and refusing to connect when a server's definitions change. `[RAI]` | I3.2, I4.2 |
| Trajectory check | A deterministic check on how an agent reached its result: required and forbidden tools, step and call limits, valid arguments. | I3.3 |

## U

| Term | Definition | Taught in |
|---|---|---|
| Underflow | A result too small for the float format, rounded to 0 (or to an imprecise subnormal); the reason fp16 needs loss scaling. | A3.4, C4.2 |
| Update gate | The GRU gate $\mathbf{z}_t$ that interpolates between the old state and the new candidate: $\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{n}_t + \mathbf{z}_t \odot \mathbf{h}_{t-1}$. | E2.2 |
| Update-to-weight ratio | $\lVert\Delta\mathbf{W}\rVert/\lVert\mathbf{W}\rVert$ per step for a layer; about $10^{-3}$ is a common heuristic, 0 means the layer is not updated. | C4.3 |
| Unbiased estimator | An estimator whose average over repeated samples equals the true value. | A5.1 |
| Unbroadcast | Summing a gradient over the axes that broadcasting added or stretched, so it gets the shape of the original input. | C1.3 |
| Undersampling | Discarding majority-class rows from the training data; multiplies the model's odds by the inverse of the kept share. | B4.4 |
| U-Net | An encoder–decoder CNN with skip connections, used for segmentation and in diffusion models. | D2.4, G1.4 |
| UMAP | A non-linear dimensionality reduction that preserves local structure, faster than t-SNE. | B5.5 |
| Underfitting | A model too simple to capture the pattern, so both training and test error are high. | B4.5 |
| Uniform distribution | Every value in a range is equally likely. | A5.2 |
| Unit vector | A vector of length 1: $\mathbf{a} / \lVert\mathbf{a}\rVert_2$. | A1.5 |
| Universal approximation theorem | A network with one hidden layer of enough units can approximate any continuous function on a bounded region (Cybenko 1989, Hornik 1991); it says nothing about how many units or how to find the weights. | C1.1 |
| Usage (tokens) | The input and output token counts an LLM API returns with each response; the basis of the bill. | I1.1 |
| uv | The Python package and environment manager this course uses. | A1.1 |
| Unicode normalization (NFKC) | Rewriting text so that equivalent character sequences become identical (composed accents, compatibility characters such as fullwidth letters). | E1.1 |

## V

| Term | Definition | Taught in |
|---|---|---|
| VAE | Variational autoencoder: an autoencoder whose latent space is a distribution, trained on the ELBO. | G1.2 |
| Validation curve | Training and validation score plotted against one hyperparameter. | B4.5 |
| Validation set | Held-out rows used to compare models and settings; optimistic after many comparisons. | B1.1 |
| Value function | The expected return from a state, $V^\pi(s)$, or from a state and action, $Q^\pi(s, a)$. | H1.1 |
| Value iteration | Repeatedly applying the Bellman optimality update until values converge. | H1.2 |
| Value model (RLHF) | PPO's critic in RLHF: a copy of the transformer with a scalar head predicting the final score at each response token, usually initialized from the reward model. | H2.3 |
| Vanishing gradients | Gradients that shrink exponentially through layers or time steps, so early parts stop learning. | C3.3, E2.1 |
| Variance | $\operatorname{Var}[X] = \mathbb{E}[(X - \mu)^2]$: the spread of a random variable. | A5.1 |
| Vectorization | Replacing Python loops with whole-array operations. | A1.2 |
| Vectorized environment | Several copies of an environment stepped together with batched actions and observations, resetting themselves when an episode ends (Gymnasium's vector API). | H2.2 |
| Vector–Jacobian product (VJP) | $\bar{\mathbf{y}}^\top\mathbf{J}$: what one reverse-mode step computes, without forming $\mathbf{J}$. | A4.3, C1.3, C1.4 |
| Velocity (momentum) | Momentum's buffer: a decaying sum of past gradients that the parameters move along. | C3.1 |
| Verbosity bias | An LLM judge rating longer or padded answers higher regardless of correctness. | I2.4 |
| Verifiable reward | A reward computed by a program (unit tests, an exact-match checker) instead of a learned model; RL against it is RLVR. | H2.3 |
| VGG | A CNN family (Simonyan and Zisserman, 2014) of uniform 3×3 conv stacks with channels doubling at each pooling; VGG-16 has 138 million parameters. | D1.3 |
| View (NumPy, PyTorch) | An array or tensor that shares memory with another; basic slicing, `.view` and `.T` return one. | A1.2, C2.1 |
| Virtual environment | A project-local Python installation with its own packages (`.venv/`). | A1.1 |
| Vision-language model (VLM) | A model that takes images and text as input and generates text. | G2.3 |
| Vision Transformer (ViT) | A transformer that treats image patches as tokens. | G2.1 |
| Visual tokens | The projected image vectors a VLM places among its text tokens; each costs what a text token costs. | G2.3 |
| Vocabulary | The table of kept tokens and their integer ids, with reserved ids such as `<pad>` and `<unk>`; fitted on training text only. | E1.1 |

## W

| Term | Definition | Taught in |
|---|---|---|
| Winner's curse | The best of several options chosen on one evaluation set scores optimistically on that set, because it was chosen partly for favourable noise. | I1.2 |
| World size | The number of processes in a distributed job. | C4.4 |
| Walk-forward validation | Repeatedly training on data up to a time and testing on the next period, moving forward. | B6.3 |
| WAPE | Weighted absolute percentage error, $\sum\lvert e_i\rvert/\sum\lvert y_i\rvert$; a relative error that survives zero targets. | B4.2 |
| Ward linkage | Agglomerative merging that joins the pair of clusters whose merge least increases the within-cluster sum of squares, $\frac{n_A n_B}{n_A + n_B}\lVert\boldsymbol{\mu}_A - \boldsymbol{\mu}_B\rVert^2$. | B5.2 |
| Warmup | Starting with a small learning rate and increasing it over the first steps. | C3.2 |
| Watermarking | Embedding a detectable signal in generated content to mark it as synthetic. `[RAI]` | G2.4 |
| Weight decay | Shrinking weights a little at each step; equivalent to L2 regularization for plain SGD. | C3.5, C3.1 |
| Weight sharing | Using the same weights at every position (a convolution) or every time step (an RNN), so the parameter count does not grow with input size. | D1.1 |
| Weight tying | Using the token-embedding matrix `(V, d)` also as the output layer's weight, which saves $Vd$ parameters. | F1.4 |
| weights_only | The `torch.load` option (default `True` since PyTorch 2.6) that only rebuilds tensors and plain types, refusing pickled code. | C2.3 |
| Welch's t-test | The two-sample t-test that does not assume equal variances; the default. | A6.3a |
| Wilson interval | A confidence interval for a proportion that stays inside $[0, 1]$ and works near 0 and 1. | A6.2, L1.2 |
| word2vec | Learning word embeddings by predicting words from their context (skip-gram, CBOW). | E1.3 |
| Workflow (vs agent) | A fixed sequence of LLM and code steps, chosen when the path is known in advance. | I3.1 |
| Worst-group error | The highest error rate among the groups of a per-group table, reported next to the average. `[RAI]` | D2.5 |
| WEAT (word embedding association test) | A test of whether two sets of target words differ in their cosine similarity to two sets of attribute words, with an effect size and a permutation p-value. | E1.4 |

## X–Z

| Term | Definition | Taught in |
|---|---|---|
| ZeRO | Zero Redundancy Optimizer: shards optimizer state (stage 1), then gradients (stage 2), then weights (stage 3, as in FSDP) across data-parallel GPUs. | C4.4 |
| Xavier (Glorot) initialization | Weight initialization with variance $2 / (d_{\text{in}} + d_{\text{out}})$, suited to tanh layers. | C3.3 |
| XGBoost | A widely used gradient-boosting library with regularized trees. | B3.3 |
| XOR problem | Four points no single line can separate ($(0,1), (1,0)$ positive; $(0,0), (1,1)$ negative); the classic proof that one layer is not enough. | C1.1 |
| Yates' correction | A continuity correction SciPy applies by default to 2×2 chi-square tests; it makes them slightly conservative. | A6.3a |
| Zero point | In asymmetric quantization, the integer that represents the real value 0: $\hat x = (q - z)\,s$. | F3.4 |
| Zero-shot classification | Classifying into labels the model was not trained on, for example by comparing CLIP image and text embeddings. | G2.2 |
| Zipf's law | In natural text, a word's frequency is roughly proportional to 1 / rank: a few very frequent words and a long tail of rare ones. | E1.1 |
