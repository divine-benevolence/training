---
title: "Learning-Rate Schedules"
description: "Why the learning rate should change over a run: warmup and what it protects against, step, cosine, linear, inverse-square-root and one-cycle decay, warmup–stable–decay (WSD) with a 1−√ cooldown and why it lets one run serve many budgets, the LR range test, and the scheduler bugs that silently ruin runs."
related:
  - { id: lm-pretrain, why: "Schedules as used in large pre-training runs." }
  - { id: lm-mid, why: "Annealing and mid-training happen during the decay phase." }
  - { id: lm-scaling, why: "Scaling-law fits depend on the schedule's length." }
---

[← Back to Contents](./README.md)

# Learning-Rate Schedules

> **The one-sentence version:** Start small so the optimizer's statistics and the network's activations settle (warmup), stay large while there is ground to cover, and decay at the end to shrink the noise floor — the decay is where most of the final loss improvement shows up, which is why "warmup–stable–decay" schedules that postpone it have taken over LLM training.

Chapter 4 fixed the direction of each step; the learning rate sets its length, and the best length changes during a run. Early on, the network is far from any minimum and the optimizer's moment estimates are garbage; late in training, the iterate bounces around the bottom of a valley at a height set by the gradient noise times the learning rate. A schedule handles both ends.

## Why decay at all

With a constant learning rate, SGD does not converge to a point: each noisy step kicks the iterate, and it settles into a stationary cloud whose average excess loss is roughly proportional to $\eta \cdot \text{(gradient noise)}$. Decaying $\eta$ shrinks the cloud. Here is linear regression with noisy labels trained by mini-batch SGD for 4,000 steps under four schedules with the same peak:

```python
import math, torch
torch.manual_seed(0)
n, d = 8192, 64
X = torch.randn(n, d) * torch.logspace(0, -0.5, d)        # mildly ill-conditioned features
y = X @ torch.randn(d) + 0.5 * torch.randn(n)              # noisy labels -> a noise floor
w_opt = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze(1)
L_opt = ((X @ w_opt - y) ** 2).mean().item() / 2

def lr_at(kind, s, T, peak=0.05, warm=100, decay=0.2):
    if s < warm: return peak * (s + 1) / warm
    u = (s - warm) / (T - warm)
    if kind == "constant": return peak
    if kind == "linear":   return peak * (1 - u)
    if kind == "cosine":   return peak * 0.5 * (1 + math.cos(math.pi * u))
    if kind == "wsd":                                       # warmup-stable-decay, 1-sqrt cooldown
        d0 = T - int(decay * T)
        return peak if s < d0 else peak * (1 - math.sqrt((s - d0) / (T - d0)))

def sgd(kind, T, w=None, start=0, Tsched=None, B=32):
    g = torch.Generator().manual_seed(1)
    w = torch.zeros(d) if w is None else w.clone()
    for s in range(start, T):
        i = torch.randint(0, n, (B,), generator=g)
        w -= lr_at(kind, s, Tsched or T) * (X[i].T @ (X[i] @ w - y[i]) / B)
    return w

excess = lambda w: ((X @ w - y) ** 2).mean().item() / 2 - L_opt
for kind in ("constant", "linear", "cosine", "wsd"):
    print(f"{kind:9s} excess loss after 4,000 steps: {excess(sgd(kind, 4000)):.5f}")
```

```text
constant  excess loss after 4,000 steps: 0.00249
linear    excess loss after 4,000 steps: 0.00018
cosine    excess loss after 4,000 steps: 0.00017
wsd       excess loss after 4,000 steps: 0.00036
```

Any decay beats constant by an order of magnitude; the shapes of the decay differ by much less. That pattern holds at scale: the schedule's *shape* is worth a few percent, while having a decay at all — and its length matching the run — is worth much more.

## Warmup

Most schedules start with a **warmup**: the learning rate rises linearly from near zero over the first few hundred to few thousand steps. It protects against three things that are all worst at step 0:

- **Adam's second moment** is estimated from a handful of gradients and can be far too small for some parameters, producing huge normalised steps (bias correction fixes the expectation, not the variance).
- **Initial gradients** are large and change quickly; the loss surface near initialisation is sharp, so a step size that is stable later is above the stability edge now.
- **Normalisation layers and attention** start in regimes (post-LN transformers especially) where large updates cause activations or attention logits to blow up irrecoverably.

{% include tech.html id="warmup" %}

Typical settings: 1–5 epochs for vision, a few thousand steps (or ~1 % of training) for LLM pre-training — Llama 3 405B used 8,000 steps — and 3–10 % of a short fine-tuning run. Warmup length interacts with batch size: large-batch training needs longer warmup (Goyal et al. used 5 epochs to train ResNet-50 at batch 8k).

## The decay shapes

<div class="mapping">
<div class="m-h"><span>schedule</span><span>shape</span><span>where it is used</span></div>
<div><span>step</span><span>×0.1 at fixed epochs (e.g. 30, 60, 80 of 90)</span><span>classic ResNet/ImageNet recipes</span></div>
<div><span>cosine</span><span>½(1 + cos πu) from peak to a floor (0 or ~10 % of peak)</span><span>the default for most of 2017–2024, GPT-3, Llama 1–3</span></div>
<div><span>linear</span><span>straight line to 0</span><span>BERT, fine-tuning; matches or beats cosine in several studies</span></div>
<div><span>inverse √t</span><span>η ∝ 1/√step after warmup</span><span>the original Transformer; T5</span></div>
<div><span>one-cycle</span><span>up for 30 %, then down to ~0 (with momentum cycled inversely)</span><span>fast CNN training (super-convergence), small budgets</span></div>
<div><span>WSD</span><span>warmup, long constant plateau, short decay (10–20 %)</span><span>MiniCPM, DeepSeek-V3, many 2024–26 LLMs</span></div>
</div>

{% include tech.html id="cosine" %}

Cosine has one weakness that matters at scale: its shape depends on the total number of steps, fixed in advance. Stop a cosine run early and you are at a high learning rate with no decay benefit; extend it and you must restart the schedule. Hoffmann et al. (Chinchilla) found that a cosine cycle longer than the actual training run by more than ~25 % noticeably hurts the final loss — one of the corrections behind their revised scaling laws.

{% include tech.html id="onecycle" %}

## Warmup–stable–decay

**WSD** separates the run into a long constant phase and a short decay ("cooldown"). Because nothing about the constant phase depends on the total length, you can branch a cooldown off any checkpoint of the stable phase and get a finished model for that budget — one long run yields a family of models, and the run can be extended without restarting. Hägele et al. (2024) found that a cooldown over the last ~20 % with a **1 − √** shape matches cosine's final loss; DeepSeek-V3 held its peak until 10 T of its 14.8 T tokens, and Llama 3 annealed to zero over its final 40 M tokens while upweighting high-quality data (Chapter 26).

{% include tech.html id="wsd" %}

The branching property, on the same regression problem: train *one* WSD run at the peak learning rate, and at step 2,000 branch off a 20 % cooldown — then compare with a separate cosine run planned for 2,000 steps from the start.

```python
import math, torch
torch.manual_seed(0)
n, d = 8192, 64
X = torch.randn(n, d) * torch.logspace(0, -0.5, d)
y = X @ torch.randn(d) + 0.5 * torch.randn(n)
w_opt = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze(1)
L_opt = ((X @ w_opt - y) ** 2).mean().item() / 2
excess = lambda w: ((X @ w - y) ** 2).mean().item() / 2 - L_opt

def run(lr_fn, steps, w=None, seed=1, B=32):
    g = torch.Generator().manual_seed(seed)
    w = torch.zeros(d) if w is None else w.clone()
    for s in steps:
        i = torch.randint(0, n, (B,), generator=g)
        w -= lr_fn(s) * (X[i].T @ (X[i] @ w - y[i]) / B)
    return w

peak, warm = 0.05, 100
stable = lambda s: peak * min(1, (s + 1) / warm)
w_stable = run(stable, range(1600))                     # the long run's stable phase, up to step 1,600
for budget in (2000, 4000):
    d0 = int(0.8 * budget)
    w_s = run(stable, range(1600, d0), w=w_stable, seed=2) if d0 > 1600 else w_stable
    cool = lambda s: peak * (1 - math.sqrt((s - d0) / (budget - d0)))
    w_wsd = run(cool, range(d0, budget), w=w_s, seed=3)
    cos = lambda s: stable(s) if s < warm else peak * 0.5 * (1 + math.cos(math.pi * (s - warm) / (budget - warm)))
    w_cos = run(cos, range(budget), seed=4)
    print(f"budget {budget}: WSD branch {excess(w_wsd):.5f}   cosine planned for {budget}: {excess(w_cos):.5f}")
```

```text
budget 2000: WSD branch 0.00082   cosine planned for 2000: 0.00042
budget 4000: WSD branch 0.00043   cosine planned for 4000: 0.00019
```

On this toy the WSD branches end with about twice the excess loss of a cosine run planned for each budget — both an order of magnitude below the constant-rate floor (0.0025) — and both budgets came from one stable trajectory rather than two separate runs. A noisy quadratic is the setting least kind to short cooldowns; at LLM scale the gap closes: the published comparisons find WSD with a 1−√ cooldown matches cosine at equal compute, and its loss curve shows the characteristic sudden drop when the cooldown starts — a drop that is *not* evidence the model learned something new, only that the noise floor fell.

<div class="lab" data-lab="lrsched"></div>

## Finding the peak: the LR range test

The peak learning rate is the schedule's most important number. Smith's **range test** finds a starting point in one short run: increase the learning rate exponentially every step from tiny to huge, record the loss, and pick a value about an order of magnitude below where the loss starts to rise.

```python
import torch
torch.manual_seed(0)
X = torch.randn(2048, 20); Y = (X[:, :5].sum(1) > 0).long()
model = torch.nn.Sequential(torch.nn.Linear(20, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
opt = torch.optim.SGD(model.parameters(), lr=1e-5, momentum=0.9)
lrs = torch.logspace(-5, 1, 120)
smooth, best, history = None, float("inf"), []
for step, lr in enumerate(lrs):
    for gp in opt.param_groups: gp["lr"] = lr.item()
    i = torch.randint(0, 2048, (64,))
    loss = torch.nn.functional.cross_entropy(model(X[i]), Y[i])
    opt.zero_grad(); loss.backward(); opt.step()
    smooth = loss.item() if smooth is None else 0.9 * smooth + 0.1 * loss.item()
    history.append((lr.item(), smooth))
    best = min(best, smooth)
    if smooth > 4 * best: break
lr_min_loss = min(history, key=lambda t: t[1])[0]
print(f"stopped at lr {history[-1][0]:.2g} (loss exploded)")
print(f"lowest smoothed loss at lr {lr_min_loss:.2g}  ->  suggested peak about {lr_min_loss / 10:.2g}")
```

```text
stopped at lr 1.8 (loss exploded)
lowest smoothed loss at lr 0.55  ->  suggested peak about 0.055
```

{% include tech.html id="lr-range-test" %}

The range test is a starting point, not an answer: the best peak for a long run is usually lower than for a short one, and it depends on batch size (Chapter 8) and model width (µP, Chapter 36). For LLMs, published recipes at a nearby scale are a better prior than any range test.

## Schedules in PyTorch, and the bugs

```python
import math, torch
model = torch.nn.Linear(4, 4)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
warmup, total, floor = 100, 1000, 0.1

def lr_lambda(step):                       # multiplier on the base lr
    if step < warmup:
        return (step + 1) / warmup
    u = (step - warmup) / (total - warmup)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * u))

sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
seen = {}
for step in range(total):
    opt.step()                             # (after backward, in a real loop)
    if step in (0, 99, 100, 550, 999):
        seen[step] = opt.param_groups[0]["lr"]
    sched.step()                           # once per optimizer step
print({k: f"{v:.2e}" for k, v in seen.items()})
```

```text
{0: '3.00e-06', 99: '3.00e-04', 100: '3.00e-04', 550: '1.65e-04', 999: '3.00e-05'}
```

<div class="callout pitfall"><span class="ct">Scheduler bugs that do not crash</span>
<ul>
<li><b>Stepping per epoch</b> a schedule written in steps (or the reverse): the run stays in warmup forever, or decays in the first epoch.</li>
<li><b>Gradient accumulation:</b> count optimizer steps, not micro-batches, or the schedule runs <i>k</i> times too fast.</li>
<li><b>Resuming</b> without loading the scheduler's state dict restarts warmup from zero on a trained model — often a loss spike.</li>
<li><b>Multiple parameter groups</b> (no weight decay on norms, a lower lr for the backbone) each have their own lr; a <code>LambdaLR</code> multiplies each group's base lr, which is usually what you want.</li>
</ul>
</div>

## Key Takeaways

- Decay matters more than its shape: a constant learning rate leaves a noise floor proportional to η; linear, cosine and WSD all remove most of it.
- Warmup protects Adam's early statistics and the sharp early loss surface; use a few thousand steps for LLMs, a few epochs for vision, longer for larger batches.
- Cosine's length must match the run; WSD's constant phase does not depend on the total, so cooldowns (≈ 20 %, 1−√ shape) can be branched from any checkpoint.
- The final-loss drop at the start of a cooldown is the noise floor falling, not new learning.
- An LR range test gives a first guess for the peak; recipes at nearby scale and µP transfer are better priors for large runs.

## Check Yourself

<details class="check"><summary>Why does SGD with a constant learning rate not converge to the minimum?</summary><p>Each mini-batch gradient is the true gradient plus noise; at a constant η the iterate keeps being kicked by η × noise and settles into a stationary distribution around the minimum whose excess loss scales with η. Decaying η shrinks it.</p></details>

<details class="check"><summary>You plan a 100k-step cosine run but must stop at 60k. What state is the model in, and what would WSD have given you?</summary><p>At 60k, cosine is still at roughly 35 % of its peak learning rate with no final decay, so the loss is well above what a 60k-step schedule would reach. With WSD you could run a short cooldown from the 60k (or an earlier) checkpoint and get a properly annealed model for that budget.</p></details>

<details class="check"><summary>Your loss curve drops sharply at step 90k of 100k. Did the model just learn something new?</summary><p>Probably not: if the schedule's decay starts there (WSD cooldown, or a step decay), the drop is the noise floor falling as η shrinks. Compare against the learning-rate curve before interpreting it.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| SGDR: Stochastic Gradient Descent with Warm Restarts | Loshchilov & Hutter, 2017 | [arXiv:1608.03983](https://arxiv.org/abs/1608.03983) | Cosine decay |
| Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour | Goyal et al., 2017 | [arXiv:1706.02677](https://arxiv.org/abs/1706.02677) | Gradual warmup for large batches |
| Super-Convergence | Smith & Topin, 2017 | [arXiv:1708.07120](https://arxiv.org/abs/1708.07120) | One-cycle policy |
| Cyclical Learning Rates for Training Neural Networks | Smith, 2017 | [arXiv:1506.01186](https://arxiv.org/abs/1506.01186) | LR range test |
| On the Variance of the Adaptive Learning Rate and Beyond (RAdam) | Liu et al., 2020 | [arXiv:1908.03265](https://arxiv.org/abs/1908.03265) | Why Adam needs warmup |
| Training Compute-Optimal Large Language Models | Hoffmann et al., 2022 | [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | Cosine length must match the run |
| MiniCPM | Hu et al., 2024 | [arXiv:2404.06395](https://arxiv.org/abs/2404.06395) | WSD schedule |
| Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations | Hägele et al., 2024 | [arXiv:2405.18392](https://arxiv.org/abs/2405.18392) | WSD with 1−√ cooldown matches cosine |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | 8k warmup steps, cosine, final annealing |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Constant phase to 10 T tokens, then decay |

---

**Next:** [Chapter 6 — Initialization & Normalization](06_initialization_and_normalization.md) — making the signal survive depth so any of this works.

[← Back to Contents](./README.md)
