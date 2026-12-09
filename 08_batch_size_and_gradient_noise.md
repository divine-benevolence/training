---
title: "Batch Size & Gradient Noise"
description: "What the batch size actually controls: gradient noise and its scale, the steps-versus-examples trade-off and the critical batch size, the linear and square-root learning-rate scaling rules, measuring the noise scale for free in data-parallel training, batch-size warmup in LLM pre-training, and what small batches do to BatchNorm."
related:
  - { id: lm-pretrain, why: "Global batch sizes in tokens for frontier pre-training runs." }
  - { id: scaling, why: "Batch size enters the compute-optimal recipe." }
---

[← Back to Contents](./README.md)

# Batch Size & Gradient Noise

> **The one-sentence version:** A minibatch gradient is the true gradient plus noise whose variance falls as 1/B; up to a *critical batch size* doubling the batch halves the steps needed (so more GPUs mean faster training), beyond it extra examples per step are mostly wasted — and that critical size grows as the loss falls.

The batch size is usually chosen by the hardware: as many examples as fit, times the number of GPUs. This chapter is about what that choice does to optimisation, and how to tell when a bigger batch stops paying off.

## A gradient is an estimate

The gradient of the loss over a batch of $B$ examples is an average of per-example gradients $g_i$. Its expectation is the full-data gradient $G$; its covariance is $\Sigma/B$, where $\Sigma$ is the covariance of a single per-example gradient. A step with learning rate $\eta$ changes the loss by about

$$\Delta L \approx -\eta\,|G|^2 + \tfrac{\eta^2}{2}\Big(G^\top H G + \tfrac{\operatorname{tr}(H\Sigma)}{B}\Big),$$

where $H$ is the curvature. The first term is progress; the last is the cost of noise. Optimising over $\eta$ gives the result of McCandlish et al. (2018): the best achievable improvement per step is the noiseless one divided by $1 + B_\text{noise}/B$, with the **gradient noise scale**

$$B_\text{noise} \approx B_\text{simple} = \frac{\operatorname{tr}(\Sigma)}{|G|^2}.$$

It is a signal-to-noise ratio: how many examples you must average before the gradient's direction is reliable. Batches much smaller than $B_\text{noise}$ are noise-dominated; each doubling halves the steps. Batches much larger are curvature-dominated; doubling barely helps.

The time-to-result consequence is a hyperbola. With $S_\text{min}$ the fewest steps (infinite batch) and $E_\text{min}$ the fewest examples (batch 1), a run that reaches a given loss satisfies

$$\Big(\frac{S}{S_\text{min}} - 1\Big)\Big(\frac{E}{E_\text{min}} - 1\Big) = 1, \qquad B_\text{crit} = \frac{E_\text{min}}{S_\text{min}} \approx B_\text{noise}.$$

At $B = B_\text{crit}$ the run takes twice the minimum steps *and* twice the minimum examples — the balanced point.

## Watching it happen

Least-squares regression with label noise is simple enough to compute the noise scale exactly and to tune the learning rate separately at every batch size.

```python
import torch
torch.manual_seed(0)
n, d = 8192, 64
X = torch.randn(n, d) * torch.linspace(0.2, 2.0, d)       # feature scales 0.2 … 2: condition number 100
y = X @ torch.randn(d) + torch.randn(n)                    # unit label noise
w_opt = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze(1)
loss = lambda w: 0.5 * ((X @ w - y) ** 2).mean().item()
w0 = torch.zeros(d)
excess0 = loss(w0) - loss(w_opt)

def noise_scale(w):                                        # B_simple = tr(Σ) / |G|²
    per = X * (X @ w - y)[:, None]                         # per-example gradients
    G = per.mean(0)
    return (((per - G) ** 2).sum(1).mean() / (G @ G)).item()

print("gradient noise scale along the path to the optimum")
for a in (1.0, 0.3, 0.1, 0.03):
    w = w_opt + a * (w0 - w_opt)
    print(f"  excess loss {(loss(w) - loss(w_opt)) / excess0:7.2%} of initial:  B_noise ≈ {noise_scale(w):6.0f}")

def steps_to_target(B, lr, target=0.002 * excess0, max_steps=5000):
    g = torch.Generator().manual_seed(1); w = w0.clone()
    for s in range(1, max_steps + 1):
        i = torch.randint(0, n, (B,), generator=g)
        w -= lr * X[i].T @ (X[i] @ w - y[i]) / B
        e = loss(w) - loss(w_opt)
        if e < target: return s
        if not e < 10 * excess0: return None                # diverged
    return None

print("SGD to 0.2 % of the initial excess loss, learning rate tuned per batch size")
for B in (1, 4, 16, 64, 256, 1024):
    runs = [(steps_to_target(B, lr), lr) for lr in (0.0025 * 2 ** (k / 2) for k in range(15))]
    s, lr = min((r for r in runs if r[0]), key=lambda r: r[0])
    print(f"  B = {B:4d}: best lr {lr:.4f}   steps {s:5d}   examples {s * B:6d}")
```

```text
gradient noise scale along the path to the optimum
  excess loss 100.00% of initial:  B_noise ≈     41
  excess loss   9.00% of initial:  B_noise ≈     44
  excess loss   1.00% of initial:  B_noise ≈     77
  excess loss   0.09% of initial:  B_noise ≈    448
SGD to 0.2 % of the initial excess loss, learning rate tuned per batch size
  B =    1: best lr 0.0035   steps  3716   examples   3716
  B =    4: best lr 0.0141   steps   984   examples   3936
  B =   16: best lr 0.0400   steps   391   examples   6256
  B =   64: best lr 0.1600   steps   110   examples   7040
  B =  256: best lr 0.3200   steps    40   examples  10240
  B = 1024: best lr 0.3200   steps    29   examples  29696
```

Everything in this chapter is in those numbers:

- **Perfect scaling, then diminishing returns.** From batch 1 to 64 the steps fall 34× for a 64× larger batch while the examples consumed less than double. From 256 to 1024 the batch grows 4× and the steps fall only from 40 to 29, at almost three times the examples. Fitting the hyperbola gives $S_\text{min}$ ≈ 25 and $E_\text{min}$ ≈ 3,700, so $B_\text{crit}$ ≈ 150.
- **The learning rate scales with the batch, until it can't.** The best learning rate grows roughly in proportion to $B$ (0.0035 → 0.16 from 1 to 64) and then stops at 0.32, just under the stability edge $2/\lambda_\text{max} = 0.5$ of Chapter 4. Once the learning rate is pinned by curvature, a bigger batch only removes noise you no longer need removed.
- **The noise scale grows as the loss falls.** Near the start the gradient is large and consistent ($B_\text{noise}$ ≈ 40); near the optimum the mean gradient shrinks while the per-example spread does not, and $B_\text{noise}$ grows tenfold. Early training is wasted on a big batch; late training can use one.

Drag the noise scale and the batch in the lab to see where your own batch sits on the curve.

<div class="lab" data-lab="batch"></div>

{% include tech.html id="critical-batch" %}

## Measuring the noise scale for free

You rarely have per-example gradients, but data-parallel training gives you two batch sizes for nothing: each GPU's local gradient (batch $B_\text{small}$) and the all-reduced global gradient (batch $B_\text{big}$). Since $\mathbb{E}|g_B|^2 = |G|^2 + \operatorname{tr}(\Sigma)/B$, the two squared norms give unbiased estimates of both terms (McCandlish et al., 2018, Appendix A):

```python
import torch
torch.manual_seed(0)
n, d = 8192, 64
X = torch.randn(n, d) * torch.linspace(0.2, 2.0, d); y = X @ torch.randn(d) + torch.randn(n)
w = 0.3 * torch.randn(d)
per = X * (X @ w - y)[:, None]
G = per.mean(0); exact = (((per - G) ** 2).sum(1).mean() / (G @ G)).item()

world, local = 8, 32                                        # 8 "GPUs", 32 examples each
B_small, B_big = local, world * local
g = torch.Generator().manual_seed(1)
est_G2, est_S = [], []
for step in range(200):
    idx = torch.randint(0, n, (world, local), generator=g)
    g_local = per[idx].mean(1)                              # what each rank has before all-reduce
    g_global = g_local.mean(0)                              # what every rank has after it
    n_small = (g_local ** 2).sum(1).mean()                  # mean |g|² over ranks
    n_big = (g_global ** 2).sum()
    est_G2.append((B_big * n_big - B_small * n_small) / (B_big - B_small))
    est_S.append((n_small - n_big) / (1 / B_small - 1 / B_big))
ema = lambda v: torch.stack(v).mean().item()                # average the two estimates separately
print(f"exact B_simple {exact:.1f};  estimated from local vs global gradient norms: {ema(est_S) / ema(est_G2):.1f}")
```

```text
exact B_simple 40.7;  estimated from local vs global gradient norms: 40.3
```

Average the numerator and denominator *separately* over many steps (an EMA works) before dividing; a ratio of noisy estimates is biased. In a real run the cost is one extra squared norm per step.

## Scaling rules for the learning rate

When the batch grows by $k$, the gradient noise falls by $k$, and SGD can take a $k$-times larger step for the same trajectory — the **linear scaling rule**. Goyal et al. (2017) used it to train ResNet-50 on ImageNet at batch 8,192 in one hour, matching the batch-256 accuracy: learning rate $0.1 \times B/256$, with a five-epoch linear warmup because the rule fails while the network is changing fastest.

{% include tech.html id="linear-scaling" %}

{% include recipe.html id="imagenet-resnet50" %}

For adaptive optimizers the rule is different. Treating Adam as a stochastic differential equation, Malladi et al. (2022) derive a **square-root scaling rule**: multiply the learning rate by $\sqrt{k}$ (and adjust $\beta$s and $\epsilon$ for exactness). In practice, LLM recipes tune learning rate and batch size together rather than trusting either rule, and both rules break past the critical batch, as the experiment showed. Beyond it, layer-wise trust ratios (LARS for SGD, LAMB for Adam) pushed ResNet-50 to batch 32K and BERT to 64K, buying fewer steps at the price of more examples.

A historical note: the "generalisation gap" of large-batch training (Keskar et al., 2017) turned out to be mostly a matter of running too few steps with an untuned learning rate; with the scaling rules, warmup and enough updates, the gap largely closes (Hoffer et al., 2017; Shallue et al., 2019).

## Batch size in LLM pre-training

LLM batches are counted in **tokens**: sequences × sequence length. Typical values are 0.5–4 M tokens for models up to tens of billions of parameters and 8–16 M for the largest. Because the noise scale is small early and grows as the loss falls, large runs **ramp** the batch:

| Run | Batch schedule |
|---|---|
| GPT-3 175B | 32K tokens, ramped linearly to 3.2 M over the first 4–12 B tokens |
| Llama 3 405B | 4 M tokens (sequence 4,096) → 8 M (sequence 8,192) after 252 M tokens → 16 M after 2.87 T tokens |
| DeepSeek-V3 | 3,072 → 15,360 sequences over the first 469 B tokens |

Two recent findings refine the picture. The critical batch size in pre-training grows mainly with the amount of **data** trained on, not with model size (Zhang et al., 2024) — so a bigger model on the same token budget does not justify a bigger batch on its own. And small batches are better than their reputation: with Adam's $\beta_2$ adjusted so that its averaging horizon stays fixed in *tokens* rather than steps, batch sizes down to a handful of sequences train language models as well per token, and gradient accumulation to reach a "proper" batch is wasted work (Marek et al., 2025). On one GPU, use the batch that fits and scale $\beta_2$; across thousands, the critical batch is what limits how many GPUs a run can usefully use with data parallelism alone — which is why Part III exists.

## Batch statistics: BatchNorm and small batches

BatchNorm (Chapter 6) normalises with statistics computed over the batch, so its behaviour depends on the per-GPU batch, not the global one. Below roughly 16 examples per GPU the estimates get noisy and accuracy suffers. The fixes are **SyncBatchNorm** (all-reduce the statistics across GPUs, at the cost of a collective per layer), **GroupNorm** or LayerNorm (no batch dependence, standard in detection and segmentation where images are large and batches small), or simply a larger per-GPU batch with gradient accumulation turned off. Gradient accumulation does *not* help BatchNorm: each micro-batch still computes its own statistics.

## Key Takeaways

- The batch size sets the gradient's noise: variance $\operatorname{tr}(\Sigma)/B$. The noise scale $B_\text{noise} = \operatorname{tr}(\Sigma)/|G|^2$ tells you how big a batch is worth having.
- Below the critical batch, doubling the batch halves the steps; above it, steps barely fall and examples are wasted. At $B_\text{crit}$ you pay 2× minimum steps and 2× minimum examples.
- The noise scale grows as training progresses — the reason for batch-size ramps in LLM pre-training.
- Estimate the noise scale for free from local versus global gradient norms in data-parallel training.
- Linear learning-rate scaling for SGD, square-root for Adam, both with warmup and both breaking past the critical batch.
- BatchNorm sees the per-GPU batch; use SyncBN or GroupNorm when it is small.

## Check Yourself

<details class="check"><summary>You double the number of GPUs (and the global batch) and the run takes almost as many steps as before. What does this tell you?</summary><p>The batch is already above the critical batch size: the gradient was not noise-limited, so halving its variance does not buy larger useful steps. Spend the extra GPUs on a larger model, or use them for model parallelism instead of a bigger batch.</p></details>

<details class="check"><summary>Why do LLM recipes start with a small batch and increase it?</summary><p>Early in training the gradient is large and consistent, so the noise scale is small and a big batch wastes examples. As the loss falls the noise scale grows, and a larger batch becomes efficient — it also reduces the number of optimizer steps and communication rounds.</p></details>

<details class="check"><summary>A detection model trains with 2 images per GPU on 64 GPUs. Why might it underperform the same model at 16 images per GPU on 8 GPUs, with the same global batch?</summary><p>BatchNorm statistics are computed per GPU over 2 images, which is far too noisy. Use SyncBatchNorm, GroupNorm, or frozen BatchNorm statistics.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Empirical Model of Large-Batch Training | McCandlish et al. (OpenAI), 2018 | [arXiv:1812.06162](https://arxiv.org/abs/1812.06162) | Gradient noise scale, steps–examples hyperbola, two-batch estimator |
| Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour | Goyal et al., 2017 | [arXiv:1706.02677](https://arxiv.org/abs/1706.02677) | Linear scaling rule with warmup |
| Measuring the Effects of Data Parallelism on Neural Network Training | Shallue et al., 2019 | [arXiv:1811.03600](https://arxiv.org/abs/1811.03600) | Perfect, diminishing and maximal scaling regimes |
| On the SDEs and Scaling Rules for Adaptive Gradient Algorithms | Malladi et al., 2022 | [arXiv:2205.10287](https://arxiv.org/abs/2205.10287) | Square-root scaling for Adam |
| Large Batch Training of Convolutional Networks (LARS) | You et al., 2017 | [arXiv:1708.03888](https://arxiv.org/abs/1708.03888) | Layer-wise trust ratio |
| On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima | Keskar et al., 2017 | [arXiv:1609.04836](https://arxiv.org/abs/1609.04836) | The large-batch generalisation gap |
| Train longer, generalize better | Hoffer et al., 2017 | [arXiv:1705.08741](https://arxiv.org/abs/1705.08741) | Closing the gap with more updates |
| How Does Critical Batch Size Scale in Pre-training? | Zhang et al., 2024 | [arXiv:2410.21676](https://arxiv.org/abs/2410.21676) | Critical batch grows with data, not model size |
| Small Batch Size Training for Language Models | Marek et al., 2025 | [arXiv:2507.07101](https://arxiv.org/abs/2507.07101) | Small batches with β₂ scaled per token |
| Language Models are Few-Shot Learners | Brown et al. (OpenAI), 2020 | [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) | GPT-3 batch ramp |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | 405B batch schedule |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Batch-size schedule |
| Group Normalization | Wu & He, 2018 | [arXiv:1803.08494](https://arxiv.org/abs/1803.08494) | Batch-independent normalisation |

---

**Next:** [Chapter 9 — Training a CNN, End to End](09_cnn_end_to_end.md) — everything so far, applied to one real model on one GPU.

[← Back to Contents](./README.md)
