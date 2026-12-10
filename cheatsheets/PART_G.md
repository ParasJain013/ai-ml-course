# Part G cheat sheet: Generative models and multimodal

Two pages for the whole of Part G. Details, more code and more pitfalls are in the weekly sheets:
[G1 Generative models](w30_g1.md) · [G2 Multimodal](w31_g2.md).

## Formulas
| Name | Formula | Notes |
|---|---|---|
| Linear AE = PCA | best rank-$k$ error $= \sum_{i>k}\lambda_i$ | an AE is a learned lossy codec, not a generator |
| ELBO | $\mathbb{E}_q[\log p(\mathbf{x}\mid\mathbf{z})] - D_{\mathrm{KL}}(q(\mathbf{z}\mid\mathbf{x}) \,\|\, \mathcal{N}(\mathbf{0},\mathbf{I}))$ | KL $= \frac12\sum(\mu^2 + \sigma^2 - \log\sigma^2 - 1)$ |
| Reparameterization | $\mathbf{z} = \boldsymbol\mu + \boldsymbol\sigma\odot\boldsymbol\epsilon$ | $\sigma = e^{\frac12\log\sigma^2}$ |
| GAN | $\min_G\max_D \mathbb{E}\log D(\mathbf{x}) + \mathbb{E}\log(1 - D(G(\mathbf{z})))$; $D^* = \frac{p_{\text{data}}}{p_{\text{data}} + p_g}$ | non-saturating G loss |
| Forward jump | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon$ | unit-scale data; $\bar\alpha_{1000} \approx 4 \times 10^{-5}$ |
| DDPM loss / step | $\|\boldsymbol\epsilon - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t)\|^2$; $\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol\epsilon_\theta) + \sigma_t\mathbf{z}$ | strided: $\alpha = \bar\alpha_t/\bar\alpha_s$ |
| Fréchet distance | $\|\boldsymbol\mu_r - \boldsymbol\mu_g\|^2 + \mathrm{Tr}(\boldsymbol\Sigma_r + \boldsymbol\Sigma_g - 2(\boldsymbol\Sigma_r\boldsymbol\Sigma_g)^{1/2})$ | fixed sample size; on Inception features = FID |
| Patches | $N = HW/P^2$, vector $P^2C$, tokens $N + 1$; attention $(N+1)^2$ | 224/16: 196; linear = `Conv2d(k=P, s=P)` |
| CLIP | $\mathbf{S} = \hat{\mathbf{I}}\hat{\mathbf{T}}^\top/\tau$; loss $= \frac12(\mathrm{CE}_{\text{rows}} + \mathrm{CE}_{\text{cols}})$ | chance $\log B$; false-negative floor $\log(B/K)$ |
| VLM tokens | tiles × $N_p/r^2$ (+ global view) | cost = tokens × price |
| CFG | $\hat{\boldsymbol\epsilon} = \boldsymbol\epsilon_\theta(\varnothing) + w(\boldsymbol\epsilon_\theta(c) - \boldsymbol\epsilon_\theta(\varnothing))$ | ≈ sampling $p(\mathbf{x})p(c\mid\mathbf{x})^w$ |
| Latent diffusion | DDPM on $\mathcal{E}(\mathbf{x})/s$, decode $\mathcal{D}(s\hat{\mathbf{z}}_0)$ | SD 48× fewer values; cross-attn scores $(N, 77)$ |

## Code
```python
z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)                 # VAE sample, sigma not sigma^2
loss_d = bce(D(x), ones) + bce(D(G(z).detach()), zeros); loss_g = bce(D(G(z)), ones)
x_t = ab[t].sqrt() * x0 + (1 - ab[t]).sqrt() * eps; loss = F.mse_loss(net(x_t, t), eps)
p = x.reshape(B, C, H//P, P, W//P, P).permute(0, 2, 4, 1, 3, 5).reshape(B, -1, C*P*P)
logits = scale * F.normalize(i, dim=-1) @ F.normalize(t, dim=-1).T; y = torch.arange(B)
loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
c[torch.rand(B) < 0.1] = NULL; e_c, e_u = net(torch.cat([x, x]), tt, torch.cat([c, null])).chunk(2)
eps_hat = e_u + w * (e_c - e_u); imgs = vae.decode(z * z_scale)
```

## Defaults and rules of thumb
- Generators are judged by samples and a validated metric (a classifier's accuracy and entropy, a Fréchet distance on
  a fixed sample size), never by the training loss.
- VAE: BCE summed for [0, 1] pixels; watch KL and active units. GAN: DCGAN rules, Adam 2e-4 β₁ 0.5, several seeds.
- DDPM: [−1, 1] data, U-Net with timestep embeddings, EMA weights, 20–50 DDIM steps when speed matters.
- Vision backbones: pretrained, then probe, then fine-tune; ViTs need data or pretraining; watch tokens vs resolution.
- CLIP: normalize, ensemble prompts, probe once you have labels. VLMs: golden set, per-field accuracy, checks against
  the source, tokens and cost per image.
- CFG: null condition on 10% of examples, $w$ 1–3 for classes and ~7.5 for SD text prompts; it trades variety for
  obedience.
- Every generator ships with a misuse section, consent rules, filters, C2PA credentials and a watermark.

## Pitfalls
- Random codes in a plain AE; `exp(logvar)` as σ; posterior collapse unnoticed.
- GAN: no `.detach()`, label 0 in the G loss, judging by losses, one seed.
- DDPM: missing square roots, fresh noise as the target, ascending sampler, β range not adapted to $T$.
- Reshape without permute; CLIP labels all 0 or one direction; VLM example copied into "valid" JSON.
- CFG null id shared with a real class; latent scale not undone; "no watermark" read as "authentic".

## Interview one-liners
- **VAE / GAN / diffusion:** one call with a likelihood bound / one call, sharp, unstable / many calls, best quality.
- **Diffusion:** learn to remove a little noise; sample by doing it 20–1,000 times.
- **ViT:** images as patch tokens; weak inductive bias, strong with pretraining.
- **CLIP:** two encoders, one space, contrastive loss; zero-shot by nearest text prompt.
- **VLM:** vision encoder → projector → visual tokens in the LLM; an image costs tokens.
- **CFG:** train with the condition dropped sometimes; extrapolate from unconditional to conditional.
- **Latent diffusion:** diffuse in a VAE's space; the VAE caps the quality.
- **Watermarks and provenance:** evidence of origin when present, never proof of authenticity when absent.
