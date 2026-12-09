---
title: "Optimizers"
description: "From gradient descent to Muon: the stability edge, momentum and Nesterov, AdaGrad, RMSProp and Adam with bias correction, why AdamW decouples weight decay, LLM settings (β₂ = 0.95), memory per optimizer, Lion, Adafactor, LAMB, Shampoo and SOAP, Muon's orthogonalised updates, schedule-free methods and gradient clipping — with a live race on five loss surfaces."
related:
  - { id: lm-optim, why: "Optimizers and losses from the LLM side, including Muon at scale." }
  - { id: math, why: "Curvature, eigenvalues and the quadratic model behind step-size limits." }
  - { id: pytorch, why: "torch.optim, parameter groups and writing your own optimizer." }
---

[← Back to Contents](./README.md)

# Optimizers

> **The one-sentence version:** An optimizer turns noisy gradients into updates; momentum averages away the noise, adaptive methods like Adam give every parameter its own step size, AdamW keeps weight decay out of that normalisation, and the newest methods (Shampoo, SOAP, Muon) precondition whole matrices instead of single numbers.

The optimizer is the only part of training that touches the parameters. It decides how far each one moves, how quickly the run converges, how large a learning rate it tolerates, and — through its state — a large share of memory. For a decade the answer was "SGD with momentum for CNNs, Adam(W) for everything else". That is still a good default, but 2024–25 produced the first serious challenger for language models: Muon, which trained the 1-trillion-parameter Kimi K2.

## Gradient descent and its speed limit

Gradient descent steps against the gradient: $\theta \leftarrow \theta - \eta\,\nabla L(\theta)$. Near a minimum, any smooth loss looks like a quadratic $\tfrac12 \theta^\top H\theta$ with Hessian $H$, and along each eigenvector of $H$ with eigenvalue $\lambda$ gradient descent multiplies the error by $(1 - \eta\lambda)$ each step. That gives the **stability edge**: if $\eta > 2/\lambda_{\max}$, the steepest direction oscillates with growing amplitude and training diverges.

```python
lam = 10.0                                   # curvature of the steepest direction
for lr in (0.05, 0.19, 0.21):
    x = 1.0
    for _ in range(30):
        x -= lr * lam * x                    # gradient of 0.5 * lam * x^2 is lam * x
    print(f"lr = {lr:.2f}  (lr*lam = {lr * lam:.1f})  |x| after 30 steps = {abs(x):.3g}")
```

```text
lr = 0.05  (lr*lam = 0.5)  |x| after 30 steps = 9.31e-10
lr = 0.19  (lr*lam = 1.9)  |x| after 30 steps = 0.0424
lr = 0.21  (lr*lam = 2.1)  |x| after 30 steps = 17.4
```

The whole difficulty is that real losses are **ill-conditioned**: $\lambda_{\max}$ is huge in a few directions and tiny in many others. The step size must be small enough for the sharpest direction, so progress along the flat ones is painfully slow. Every optimizer below is, one way or another, a fix for ill-conditioning or for noise. (Neural networks also self-organise towards this edge: with a fixed learning rate, training drives $\lambda_{\max}$ up until it hovers around $2/\eta$ — the "edge of stability" of Cohen et al., 2021.)

**Stochastic** gradient descent uses a mini-batch gradient, an unbiased but noisy estimate of the full gradient. The noise is not only a nuisance: it lets the iterate escape sharp minima and saddle points, and its size — set by the batch size and learning rate together — is the subject of Chapter 8.

## Momentum

Momentum keeps a running sum of past gradients and steps along it:

$$m_t = \beta m_{t-1} + g_t,\qquad \theta_t = \theta_{t-1} - \eta\, m_t .$$

In a ravine, the gradient's component across the ravine flips sign every step and cancels in $m$, while the component along the floor is consistent and accumulates — up to $1/(1-\beta) = 10\times$ for $\beta = 0.9$. **Nesterov** momentum evaluates the gradient after the momentum step ("look ahead"), which damps overshoot; in PyTorch it is `nesterov=True`. SGD with Nesterov momentum 0.9 remains the standard for training CNNs from scratch on ImageNet-scale data, where it often generalises slightly better than Adam.

{% include tech.html id="sgd-momentum" %}

## Adaptive methods: AdaGrad → RMSProp → Adam

Adaptive methods divide each parameter's step by a running estimate of its gradient magnitude, so parameters with consistently small gradients (rare features, embeddings of rare tokens, deep layers) get larger steps. **AdaGrad** divides by the root of the *sum* of squared gradients — which only grows, so steps shrink forever. **RMSProp** uses an exponential moving *average* instead. **Adam** adds momentum on top and corrects both averages for their zero initialisation:

<figure class="algo" data-intro="One AdamW step for one parameter tensor. Everything is elementwise; the state is two tensors the size of the parameter.">
<figcaption><span class="algo-no">Algorithm 4.1</span><span class="algo-title">AdamW (Loshchilov &amp; Hutter, 2019)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>θ, gradient g, state (m, v, t), lr η, β₁, β₂, ε, weight decay λ</div>
<ol class="algo-lines">
<li data-note="Step counter, needed for bias correction.">t ← t + 1</li>
<li data-note="First moment: an exponential moving average of the gradient — momentum, but averaged rather than summed, so its scale matches g.">m ← β₁·m + (1 − β₁)·g</li>
<li data-note="Second moment: an EMA of the squared gradient, a per-parameter estimate of gradient magnitude. β₂ = 0.999 by default; LLMs use 0.95 so it reacts within ~20 steps to a sudden gradient spike.">v ← β₂·v + (1 − β₂)·g²</li>
<li data-note="Both EMAs start at zero and are biased towards it early on; dividing by (1 − βᵗ) removes the bias. Without it, the first steps would be far too large (see the code below).">m̂ ← m / (1 − β₁ᵗ);  v̂ ← v / (1 − β₂ᵗ)</li>
<li data-note="Decoupled weight decay: shrink θ directly, outside the adaptive normalisation. (Adam with L2 would add λθ to g, and the decay would then be divided by √v̂ — weaker for parameters with large gradients.)">θ ← θ − η·λ·θ</li>
<li data-note="The update: momentum direction divided by RMS gradient size. Its magnitude per element is about η regardless of the gradient's scale — Adam is invariant to rescaling the loss. ε (1e-8) only matters when v̂ is tiny.">θ ← θ − η · m̂ / (√v̂ + ε)</li>
</ol>
</div>
<div class="algo-note"></div>
</div>
</figure>

{% include tech.html id="adam" %}

Bias correction matters most at the start of training, exactly when it is least visible in the loss curve:

```python
import math
b1, b2, lr, g = 0.9, 0.999, 1e-3, 0.5            # a constant gradient of 0.5
m = v = 0.0
for t in range(1, 101):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    if t in (1, 2, 3, 10, 100):
        raw = lr * m / math.sqrt(v)
        corr = lr * (m / (1 - b1 ** t)) / math.sqrt(v / (1 - b2 ** t))
        print(f"step {t:3d}: update without correction {raw:.2e}   with correction {corr:.2e}")
```

```text
step   1: update without correction 3.16e-03   with correction 1.00e-03
step   2: update without correction 4.25e-03   with correction 1.00e-03
step   3: update without correction 4.95e-03   with correction 1.00e-03
step  10: update without correction 6.53e-03   with correction 1.00e-03
step 100: update without correction 3.24e-03   with correction 1.00e-03
```

Without correction the early updates are three to six and a half times the intended size, because the second moment starts near zero far more stubbornly than the first. Warmup (Chapter 5) exists partly to soften the same problem from the other side.

### AdamW: decay the weights, not the gradient

For SGD, L2 regularisation ($\tfrac{\lambda}{2}\|\theta\|^2$ in the loss) and weight decay ($\theta \leftarrow (1 - \eta\lambda)\theta$) are the same thing. For Adam they are not: an L2 term enters $g$ and is then divided by $\sqrt{\hat v}$, so parameters with large gradient history are barely regularised. Loshchilov and Hutter's fix is to apply the decay directly to $\theta$, outside the normalisation:

```python
import torch
torch.manual_seed(0)
# 1,000 parameters with tiny gradients, 1,000 with large ones; all start at 1
scale = torch.tensor([1e-3, 10.0]).repeat_interleave(1000)
print(f"{'':12s}{'small-grad mean':>16s}{'large-grad mean':>17s}")
# Adam's weight_decay adds λθ to the gradient (L2); AdamW decays θ directly
for name, cls in (("Adam + L2", torch.optim.Adam),
                  ("AdamW", torch.optim.AdamW)):
    p = torch.nn.Parameter(torch.ones(2000))
    opt = cls([p], lr=1e-2, weight_decay=0.1, betas=(0.9, 0.999))
    for _ in range(500):
        p.grad = torch.randn(2000) * scale        # zero-mean noise only
        opt.step()
    small, large = p.detach()[:1000].mean(), p.detach()[1000:].mean()
    print(f"{name:12s}{small:16.3f}{large:17.3f}")
```

```text
             small-grad mean  large-grad mean
Adam + L2              0.000            0.964
AdamW                  0.616            0.602
```

Under Adam + L2 the decay term dominates the small-gradient parameters' normalised update, so they are driven straight to zero. The large-gradient ones are barely decayed: their L2 term is a small bias on a noisy gradient that Adam then divides by the gradient's size, so the decay they feel is $\lambda$ divided by their gradient RMS — weaker the larger their gradients. AdamW applies the same multiplicative decay to every parameter, $(1-\eta\lambda)^{500} \approx 0.61$, and both groups land there on average; each parameter also wanders with Adam's normalised response to the noise, which is why the demo averages a thousand of each. This is why every modern recipe says AdamW.

{% include tech.html id="adamw" %}

<div class="callout practice"><span class="ct">AdamW settings that work</span>
<p><b>Transformers / LLMs:</b> β = (0.9, 0.95), ε = 1e-8, weight decay 0.1 on matrices only (not on norms, biases or, usually, embeddings), gradient clipping at 1.0, peak lr ~3e-4 for ~1 B parameters falling to ~1e-4 or below for 70 B+. <b>Vision transformers:</b> β = (0.9, 0.999), weight decay 0.05. <b>Fine-tuning:</b> lr 10–100× smaller than pre-training. The lower β₂ for LLMs makes the second moment react within tens of steps to a sudden rise in gradient size; with 0.999, a burst of large gradients meets a stale, small $\hat v$ and produces a huge update — a common source of loss spikes.</p>
</div>

## What the optimizer costs in memory

<div class="mapping">
<div class="m-h"><span>optimizer</span><span>state per parameter</span><span>bytes / param with FP32 master weights (+ 2 B weights, + 2 B grads)</span></div>
<div><span>SGD</span><span>none</span><span>4 (master) → 8 total</span></div>
<div><span>SGD + momentum, Lion</span><span>one tensor</span><span>4 + 4 → 12 total</span></div>
<div><span>Adam / AdamW</span><span>two tensors (m, v)</span><span>4 + 8 → <b>16 total</b></span></div>
<div><span>8-bit AdamW</span><span>m, v in 8 bits with block scales</span><span>4 + 2 → 10 total (Chapter 12)</span></div>
<div><span>Adafactor</span><span>row and column statistics of v; optional m</span><span>≈ 4 + small → ≈ 8–12 total</span></div>
<div><span>Muon</span><span>one momentum tensor (matrices)</span><span>4 + 4 → 12 total</span></div>
<div><span>Shampoo / SOAP</span><span>two preconditioner matrices per layer (+ Adam state for SOAP)</span><span>more; amortised by sharding</span></div>
</div>

For a 70 B model the difference between AdamW and SGD+momentum is 280 GB of optimizer state — which is why memory-lean optimizers and sharding (Chapter 17) matter as much as convergence speed.

## The wider family

**Lion** (found by program search, 2023) keeps only momentum and steps by its **sign**: every element moves by exactly ±η. That saves a state tensor and makes the update magnitude independent of gradient scale; it wants a 3–10× smaller learning rate and a correspondingly larger weight decay than AdamW.

{% include tech.html id="lion" %}

**Adafactor** stores only the row and column sums of the second moment for each weight matrix — $O(n+m)$ instead of $O(nm)$ — and reconstructs $v$ as their outer product. It trained T5 and is the classic answer to "Adam's state does not fit".

{% include tech.html id="adafactor" %}

**LARS** and **LAMB** rescale each layer's update by a trust ratio $\|\theta\|/\|u\|$, so every layer moves by a similar *relative* amount. They made ImageNet training with batches of 32k and BERT pre-training with 64k sequences possible; with good warmup and AdamW they are less needed today.

{% include tech.html id="lamb" %}

**Shampoo** and **SOAP** precondition each weight matrix with left and right curvature estimates ($L = \sum GG^\top$, $R = \sum G^\top G$) instead of a per-element scale — closer to a true second-order method. A distributed Shampoo won the external-tuning track of the 2024 AlgoPerf benchmark; SOAP runs Adam in Shampoo's eigenbasis and is easier to tune.

{% include tech.html id="shampoo" %}

## Muon: orthogonalised updates

For a weight matrix, Adam treats every element independently. **Muon** (MomentUm Orthogonalized by Newton–Schulz; Jordan et al., 2024) treats the update as a matrix: it takes the momentum $M = U\Sigma V^\top$ and replaces it with $UV^\top$ — the nearest orthogonal matrix — so the update moves equally in every direction the gradient spans, instead of being dominated by a few large singular directions. Computing $UV^\top$ with an SVD would be too slow; five iterations of a tuned quintic Newton–Schulz polynomial approximate it with a handful of matmuls:

```python
import torch
torch.manual_seed(0)

def newton_schulz5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315        # coefficients from Jordan et al. (2024)
    X = G / (G.norm() + 1e-7)                # scale so every singular value is <= 1
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X

G = torch.randn(256, 512) @ torch.diag(torch.logspace(-3, 0, 512))   # badly conditioned "momentum"
S = torch.linalg.svdvals(G)
O = newton_schulz5(G)
So = torch.linalg.svdvals(O)
print(f"singular values before: max/min = {S.max() / S.min():.0f}")
print(f"after 5 NS steps:      range {So.min():.2f} – {So.max():.2f}  (an orthogonal matrix would be exactly 1)")
```

```text
singular values before: max/min = 172
after 5 NS steps:      range 0.55 – 1.20  (an orthogonal matrix would be exactly 1)
```

The approximation is deliberately loose — singular values land in roughly 0.55–1.2 rather than exactly 1 — because the coefficients are tuned for speed of convergence from small values, and that is all the method needs. In practice Muon is applied only to the 2-D hidden weight matrices (attention and MLP); embeddings, the output head, norms and biases stay on AdamW. Moonshot AI's *Moonlight* work showed it needs weight decay and an update rescaling ($0.2\sqrt{\max(m,n)}$, matching AdamW's typical update RMS) to keep its advantage at scale, reporting about 2× compute efficiency over AdamW; Kimi K2 then trained a 1 T-parameter MoE on 15.5 T tokens with Muon plus **QK-Clip** (rescale a head's query and key weights whenever its maximum attention logit exceeds a threshold) without a single loss spike.

{% include tech.html id="muon" %}

On a small problem the differences between well-tuned optimizers are modest; the *best learning rate* differs by orders of magnitude between them. Training the same 3-layer MLP for 600 steps with a three-point learning-rate grid each:

<!-- check: rtol=1 -->
```python
import torch
torch.manual_seed(0)
d, h, n = 32, 256, 4096
X = torch.randn(n, d)
teacher = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.Tanh(), torch.nn.Linear(64, 10))
with torch.no_grad():
    Y = teacher(X).argmax(1)

def ns5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    Xn = G / (G.norm() + 1e-7)
    for _ in range(steps):
        A = Xn @ Xn.T
        Xn = a * Xn + (b * A + c * A @ A) @ Xn
    return Xn

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0.95, wd=0.1):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                u = ns5(p.grad + g["momentum"] * buf)             # Nesterov, then orthogonalise
                p.mul_(1 - g["lr"] * g["wd"]).add_(u, alpha=-g["lr"] * 0.2 * max(p.shape) ** 0.5)

def train(make, steps=600, B=128):
    torch.manual_seed(1)
    m = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Linear(h, h),
                            torch.nn.GELU(), torch.nn.Linear(h, 10))
    opts, gen = make(m), torch.Generator().manual_seed(1)
    for _ in range(steps):
        i = torch.randint(0, n, (B,), generator=gen)
        loss = torch.nn.functional.cross_entropy(m(X[i]), Y[i])
        for o in opts: o.zero_grad()
        loss.backward()
        for o in opts: o.step()
    with torch.no_grad():
        return torch.nn.functional.cross_entropy(m(X), Y).item()

def rest(m):   # everything except the hidden matrix
    return [m[0].weight, m[0].bias, m[2].bias, m[4].weight, m[4].bias]

runs = {
    "SGD":          ([0.3, 1.0, 3.0],    lambda lr: lambda m: [torch.optim.SGD(m.parameters(), lr=lr)]),
    "SGD+Nesterov": ([0.03, 0.1, 0.3],   lambda lr: lambda m: [torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, nesterov=True)]),
    "Adam":         ([1e-3, 3e-3, 1e-2], lambda lr: lambda m: [torch.optim.Adam(m.parameters(), lr=lr)]),
    "AdamW wd=0.1": ([1e-3, 3e-3, 1e-2], lambda lr: lambda m: [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)]),
    "Muon + AdamW": ([1e-3, 3e-3, 1e-2], lambda lr: lambda m: [Muon([m[2].weight], lr), torch.optim.AdamW(rest(m), lr=lr, weight_decay=0.1)]),
}
for name, (grid, mk) in runs.items():
    res = [(train(mk(lr)), lr) for lr in grid]
    best = min(res)
    print(f"{name:13s} " + "  ".join(f"lr {lr:<6g} {l:.4f}" for l, lr in res) + f"   best lr {best[1]:g}")
```

```text
SGD           lr 0.3    0.0570  lr 1      0.0042  lr 3      0.1825   best lr 1
SGD+Nesterov  lr 0.03   0.0511  lr 0.1    0.0113  lr 0.3    0.2163   best lr 0.1
Adam          lr 0.001  0.0517  lr 0.003  0.0048  lr 0.01   0.0772   best lr 0.003
AdamW wd=0.1  lr 0.001  0.0616  lr 0.003  0.0292  lr 0.01   0.0999   best lr 0.003
Muon + AdamW  lr 0.001  0.0381  lr 0.003  0.0010  lr 0.01   0.0491   best lr 0.003
```

The lesson is not "Muon wins" (on a toy, at one seed, measuring training loss — where weight decay only hurts) but how sharply each optimizer's result depends on its learning rate, and that the optimum sits in very different places. Comparing optimizers at a shared learning rate is the most common way to reach a wrong conclusion.

## The race

Seven optimizers on five classic two-dimensional surfaces, each at a learning rate tuned for that surface. The ravine is ill-conditioned, Rosenbrock's banana is curved and narrow, the saddle has a flat unstable direction, Beale has a vast plateau, and Himmelblau has four minima.

<div class="lab" data-lab="optrace"></div>

What to look for: on the **ravine**, SGD zig-zags (its learning rate is set by the steep direction) while momentum and Adam run along the floor. On **Rosenbrock**, AdaGrad's ever-growing denominator stalls it in the valley. On the **saddle**, every method must first notice the escape direction; noise helps. Adding **noise** and raising the **multiplier** shows which optimizers are robust to a mis-set learning rate — the property that most matters in practice.

## Schedule-free optimization

Most optimizers need a learning-rate *schedule* (Chapter 5), and the best schedule depends on the total number of steps, which must be fixed in advance. **Schedule-free** AdamW and SGD (Defazio et al., 2024) replace the schedule with a particular combination of iterate averaging and interpolation, so training can stop at any step and still be near-optimal; it won the self-tuning track of AlgoPerf 2024. Warmup-stable-decay schedules (Chapter 5) solve the same "unknown budget" problem differently, and are more common in LLM practice.

{% include tech.html id="schedule-free" %}

## Gradient clipping

A single bad batch can produce a gradient orders of magnitude larger than usual. **Clipping by global norm** rescales the whole gradient vector when its norm exceeds a threshold $c$: $g \leftarrow g \cdot \min(1, c/\|g\|)$. The direction is unchanged; only the step length is capped. It is nearly universal in transformer training ($c = 1.0$), and logging the pre-clip norm is one of the best health signals a run has (Chapter 14).

{% include tech.html id="grad-clip" %}

## Choosing

<div class="cards">
<div class="card c1"><span class="k">CNN from scratch</span><h4>SGD + Nesterov 0.9</h4><p>lr ≈ 0.1 × batch/256, weight decay 5e-5–1e-4, cosine or step decay. AdamW also works and needs less tuning.</p></div>
<div class="card c5"><span class="k">transformers, any size</span><h4>AdamW</h4><p>β = (0.9, 0.95), wd 0.1, clip 1.0, warmup then decay. The default every other method is compared against.</p></div>
<div class="card c2"><span class="k">LLM pre-training, 2025+</span><h4>Muon on hidden matrices</h4><p>AdamW for embeddings, head and norms. Match update RMS to AdamW so learning rates transfer; watch attention logits (QK-Clip / QK-norm).</p></div>
<div class="card c4"><span class="k">memory-bound</span><h4>8-bit AdamW, Adafactor, Lion</h4><p>Or shard the states (ZeRO/FSDP) before changing the optimizer at all.</p></div>
</div>

## Key Takeaways

- Gradient descent diverges when $\eta > 2/\lambda_{\max}$; ill-conditioning (large spread of curvatures) is what makes training slow, and every optimizer is a remedy for it or for gradient noise.
- Momentum averages out oscillating gradient components; Adam adds per-parameter step sizes from the second moment, with bias correction for the zero-initialised averages.
- AdamW decouples weight decay from the adaptive normalisation; L2 inside Adam under-regularises parameters with large gradients.
- For LLMs use β₂ = 0.95, weight decay 0.1 on matrices, clipping at 1.0. Adam costs 16 bytes per parameter with master weights.
- Muon orthogonalises the momentum of each hidden matrix with Newton–Schulz iterations; with weight decay and RMS matching it reported ≈ 2× efficiency over AdamW and trained Kimi K2.
- Compare optimizers only after tuning each one's learning rate; the optimum differs by orders of magnitude.

## Check Yourself

<details class="check"><summary>Why does Adam's update size not change if you multiply the loss by 100?</summary><p>Both m̂ and √v̂ scale by 100, so their ratio is unchanged (except for ε). The step is roughly η per element in the direction of the averaged gradient's sign — which is also why forgetting to divide by the accumulation count barely affects Adam.</p></details>

<details class="check"><summary>Why do LLM recipes use β₂ = 0.95 instead of 0.999?</summary><p>With 0.999 the second moment averages over ~1,000 steps, so a sudden rise in gradient magnitude meets a stale, small v̂ and produces a step far larger than intended — a classic trigger for loss spikes. 0.95 averages over ~20 steps and reacts quickly.</p></details>

<details class="check"><summary>What does Muon do differently from Adam for a weight matrix?</summary><p>Adam scales each element by its own RMS. Muon replaces the whole momentum matrix by (an approximation of) the nearest orthogonal matrix UVᵀ, equalising its singular values, so the update moves equally along all directions the gradient spans instead of being dominated by a few.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| On the importance of initialization and momentum in deep learning | Sutskever et al., 2013 | [PMLR](https://proceedings.mlr.press/v28/sutskever13.html) | Momentum and Nesterov for deep nets |
| Adam: A Method for Stochastic Optimization | Kingma & Ba, 2015 | [arXiv:1412.6980](https://arxiv.org/abs/1412.6980) | Adam, bias correction |
| Decoupled Weight Decay Regularization | Loshchilov & Hutter, 2019 | [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) | AdamW |
| Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability | Cohen et al., 2021 | [arXiv:2103.00065](https://arxiv.org/abs/2103.00065) | Sharpness hovers at 2/η |
| Symbolic Discovery of Optimization Algorithms (Lion) | Chen et al., 2023 | [arXiv:2302.06675](https://arxiv.org/abs/2302.06675) | Lion |
| Adafactor | Shazeer & Stern, 2018 | [arXiv:1804.04235](https://arxiv.org/abs/1804.04235) | Factored second moments |
| Large Batch Optimization for Deep Learning: Training BERT in 76 minutes (LAMB) | You et al., 2020 | [arXiv:1904.00962](https://arxiv.org/abs/1904.00962) | Layer-wise trust ratios |
| Shampoo: Preconditioned Stochastic Tensor Optimization | Gupta, Koren & Singer, 2018 | [arXiv:1802.09568](https://arxiv.org/abs/1802.09568) | Matrix preconditioning |
| SOAP: Improving and Stabilizing Shampoo using Adam | Vyas et al., 2024 | [arXiv:2409.11321](https://arxiv.org/abs/2409.11321) | Adam in Shampoo's eigenbasis |
| Muon: An optimizer for hidden layers in neural networks | Jordan et al., 2024 | [blog](https://kellerjordan.github.io/posts/muon/) | Newton–Schulz orthogonalisation, coefficients |
| Muon is Scalable for LLM Training (Moonlight) | Liu et al., 2025 | [arXiv:2502.16982](https://arxiv.org/abs/2502.16982) | Weight decay, update-RMS matching, ≈ 2× efficiency |
| Kimi K2: Open Agentic Intelligence | Kimi Team, 2025 | [arXiv:2507.20534](https://arxiv.org/abs/2507.20534) | MuonClip / QK-Clip at 1 T parameters |
| The Road Less Scheduled | Defazio et al., 2024 | [arXiv:2405.15682](https://arxiv.org/abs/2405.15682) | Schedule-free optimization |
| Benchmarking Neural Network Training Algorithms (AlgoPerf) | Dahl et al., 2023 | [arXiv:2306.07179](https://arxiv.org/abs/2306.07179) | Fair optimizer comparison |

---

**Next:** [Chapter 5 — Learning-Rate Schedules](05_learning_rate_schedules.md) — how the step size should change over a run.

[← Back to Contents](./README.md)
