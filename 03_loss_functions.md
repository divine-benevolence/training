---
title: "Loss Functions"
description: "What the scalar at the end of the forward pass should be: MSE, Huber and their probabilistic meaning; cross-entropy done stably; label smoothing and focal loss; the language-model loss with masking and token-level averaging; z-loss for logit stability; contrastive InfoNCE; and auxiliary losses."
related:
  - { id: lm-optim, why: "The losses used for LLMs, from the model side." }
  - { id: metrics, why: "Perplexity, accuracy and the metrics losses stand in for." }
  - { id: math, why: "Maximum likelihood, KL divergence and entropy." }
---

[← Back to Contents](./README.md)

# Loss Functions

> **The one-sentence version:** A loss is a differentiable stand-in for what you actually want; most good losses are negative log-likelihoods of a probabilistic model of the targets, and the details — how logits are normalised, how tokens are averaged, what is masked — decide what the network learns as much as the architecture does.

The optimizer minimises exactly what you write, including the parts you did not mean. A loss averaged per sequence instead of per token rewards short answers; a classification loss without label smoothing pushes logits to infinity; a language-model loss that includes the prompt teaches the model to write prompts. This chapter covers the losses used in practice and the details that bite.

## Losses are likelihoods

Most standard losses are the negative log-likelihood of the data under a distribution the network parameterises:

<div class="mapping">
<div class="m-h"><span>task</span><span>model of the target</span><span>loss (PyTorch)</span></div>
<div><span>regression</span><span>Gaussian with mean ŷ</span><span>MSE — <code>nn.MSELoss</code></span></div>
<div><span>regression with outliers</span><span>Laplace, or Gaussian near 0 and Laplace in the tails</span><span>L1 / Huber — <code>nn.HuberLoss(delta)</code></span></div>
<div><span>single-label classification</span><span>categorical: softmax(z)</span><span>cross-entropy — <code>nn.CrossEntropyLoss</code> on logits</span></div>
<div><span>multi-label classification</span><span>independent Bernoullis: sigmoid(zᵢ)</span><span><code>nn.BCEWithLogitsLoss</code></span></div>
<div><span>language modelling</span><span>categorical over the vocabulary, per token</span><span>cross-entropy with <code>ignore_index</code> for masked tokens</span></div>
<div><span>representation learning</span><span>"which item in the batch is my positive?"</span><span>InfoNCE — cross-entropy over similarities</span></div>
<div><span>distillation</span><span>match a teacher's distribution</span><span>KL divergence — <code>F.kl_div</code> (Chapter 31)</span></div>
</div>

Minimising MSE is maximum likelihood under Gaussian noise with fixed variance; minimising cross-entropy is maximum likelihood for a categorical. That view says what each loss assumes: MSE assumes symmetric, light-tailed errors, so a few outliers dominate it (their squared error is huge), which is what Huber fixes by switching to a linear penalty beyond a threshold δ.

## Cross-entropy, computed stably

For logits $z \in \mathbb{R}^K$ and true class $y$,

$$\ell(z, y) = -\log \frac{e^{z_y}}{\sum_j e^{z_j}} = \underbrace{\log \textstyle\sum_j e^{z_j}}_{\text{log-sum-exp}} - z_y .$$

The right-hand form is how it must be computed: log-sum-exp subtracts $\max_j z_j$ before exponentiating, so nothing overflows. Computing `softmax` and then `log` separately overflows for large logits and loses precision for small probabilities:

```python
import torch
z = torch.tensor([[1000.0, 0.0, -1000.0]])
y = torch.tensor([1])
naive = -torch.log(torch.softmax(z, 1)[0, y])
stable = torch.nn.functional.cross_entropy(z, y)
print("naive log(softmax):", naive.item())
print("fused cross_entropy:", stable.item())

# the gradient w.r.t. logits is softmax(z) - onehot(y): bounded in [-1, 1]
z = torch.tensor([[2.0, 1.0, 0.1]], requires_grad=True)
torch.nn.functional.cross_entropy(z, torch.tensor([0])).backward()
print("dL/dz =", [round(v, 4) for v in z.grad[0].tolist()], " sum =", round(z.grad.sum().item(), 6))
```

```text
naive log(softmax): inf
fused cross_entropy: 1000.0
dL/dz = [-0.341, 0.2424, 0.0986]  sum = 0.0
```

Always pass **logits** to `CrossEntropyLoss` and `BCEWithLogitsLoss`, never probabilities. For large vocabularies the logits tensor itself becomes a memory problem — 8,192 tokens × 128k vocabulary in FP32 is 4 GB — which is why fused, chunked cross-entropy kernels exist (Chapter 12).

## Label smoothing

Cross-entropy with one-hot targets is minimised only as $z_y - z_j \to \infty$, so a network that already classifies correctly keeps growing its logits. **Label smoothing** replaces the one-hot target with $(1-\varepsilon)$ on the true class and $\varepsilon/K$ on every class, which makes a finite logit gap optimal:

{% include tech.html id="label-smoothing" %}

```python
import torch
torch.manual_seed(0)
X = torch.randn(512, 20); W_true = torch.randn(20, 5); y = (X @ W_true).argmax(1)
for eps in (0.0, 0.1):
    torch.manual_seed(1)
    m = torch.nn.Linear(20, 5)
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    for _ in range(2000):
        loss = torch.nn.functional.cross_entropy(m(X), y, label_smoothing=eps)
        opt.zero_grad(); loss.backward(); opt.step()
    z = m(X)
    gap = (z.max(1).values - z.topk(2, 1).values[:, 1]).mean().item()
    conf = torch.softmax(z, 1).max(1).values.mean().item()
    acc = (z.argmax(1) == y).float().mean().item()
    print(f"eps={eps}: accuracy {acc:.3f}  mean top-1 logit gap {gap:6.2f}  mean confidence {conf:.3f}")
```

```text
eps=0.0: accuracy 0.992  mean top-1 logit gap   6.19  mean confidence 0.931
eps=0.1: accuracy 0.967  mean top-1 logit gap   2.00  mean confidence 0.756
```

Without smoothing the gap is still widening when training stops — the longer you train, the more confident the model gets. With smoothing a finite gap is optimal, $\log\frac{1-\varepsilon+\varepsilon/K}{\varepsilon/K} \approx 3.8$ nats for $K=5$, $\varepsilon=0.1$, so the logits stop growing and confidences stay moderate. (These are training-set numbers on a toy problem; the point is the logits, not the accuracy.) It typically helps image classification by a few tenths of a point and is standard in ImageNet recipes (ε = 0.1). It is rarely used for LLM pre-training, and a smoothed teacher is a worse distillation teacher, because smoothing erases the information about *which* wrong classes are similar (Müller et al., 2019).

## Imbalance: weights and focal loss

When one class is rare, plain cross-entropy is dominated by the easy majority. Two fixes: **class weights** (`CrossEntropyLoss(weight=...)`, typically inverse frequency) rescale each class's contribution; **focal loss** multiplies the loss by $(1-p_y)^\gamma$, so confidently correct examples contribute almost nothing and the gradient concentrates on hard ones.

{% include tech.html id="focal-loss" %}

## The language-model loss

A causal language model predicts token $t+1$ from tokens $\le t$; its loss is the mean cross-entropy over predicted positions. Three details decide what it learns:

**Masking.** Positions that should not be learned get the label `-100` (PyTorch's default `ignore_index`): padding always, and in supervised fine-tuning the prompt, so the model learns to produce answers rather than to imitate users (Chapter 27).

**Averaging.** With sequences of different lengths, "mean per sequence, then mean over the batch" and "mean over all tokens in the batch" are different losses. The first gives every sequence equal weight, so each token in a short sequence counts more; the second gives every token equal weight.

```python
import torch
torch.manual_seed(0)
V = 10
logits = torch.randn(2, 6, V)
labels = torch.randint(0, V, (2, 6))
labels[0, 2:] = -100                       # sequence 0: 2 real tokens, then padding
tok = torch.nn.functional.cross_entropy(logits.reshape(-1, V), labels.reshape(-1), reduction="none").reshape(2, 6)
mask = (labels != -100).float()
per_token = (tok * mask).sum() / mask.sum()                       # every token weighs the same
per_seq = ((tok * mask).sum(1) / mask.sum(1)).mean()              # every sequence weighs the same
print(f"token-level mean: {per_token:.4f}   sequence-level mean: {per_seq:.4f}")
print("weight of one token in the short sequence vs the long one:",
      "token-level 1 : 1,", f"sequence-level {6 / 2:.0f} : 1")
```

```text
token-level mean: 2.8588   sequence-level mean: 2.7299
weight of one token in the short sequence vs the long one: token-level 1 : 1, sequence-level 3 : 1
```

Pre-training packs documents into full-length sequences, so the two coincide. They diverge in fine-tuning and especially in RL for reasoning, where per-sequence averaging was found to bias models towards long wrong answers — the motivation for DAPO's token-level loss and Dr. GRPO (Chapter 30). With gradient accumulation, normalise by the total number of loss tokens across all micro-batches, not per micro-batch.

**Perplexity** is $e^{\text{loss}}$ for the token-level mean loss in nats: a loss of 2.0 means the model is, on average, as uncertain as a uniform choice among $e^2 \approx 7.4$ tokens. Loss differences of 0.01–0.02 nats are meaningful at scale.

## z-loss: keeping logits in range

Large models trained in BF16 can drift into a regime where output logits grow without bound — the softmax is invariant to adding a constant, so nothing in the cross-entropy stops the normaliser $\log Z$ from wandering. PaLM added a small penalty on it:

{% include tech.html id="z-loss" %}

$$L = L_{CE} + 10^{-4}\,\big(\log Z\big)^2,\qquad \log Z = \log\textstyle\sum_j e^{z_j}.$$

It costs nothing and pins $\log Z$ near zero, keeping softmax inputs in the range where BF16 is accurate. The same idea, applied to the router logits of a mixture-of-experts model, is the router z-loss of ST-MoE (Chapter 20). A related fix acts inside attention: QK-norm normalises queries and keys so attention logits cannot explode (Chapter 6).

## Contrastive losses

Self-supervised and multimodal models often have no labels, only pairs that belong together — two augmentations of one image, an image and its caption. **InfoNCE** turns that into classification: for each anchor, which of the $N$ items in the batch is its positive?

{% include tech.html id="infonce" %}

$$\ell_i = -\log\frac{\exp(s_{i,i^+}/\tau)}{\sum_{j}\exp(s_{i,j}/\tau)}$$

with cosine similarities $s$ and a temperature $\tau$ (CLIP learns it; SimCLR uses ≈ 0.1). Every other item in the batch is a negative, so quality improves with batch size — CLIP used 32,768 — and distributed implementations all-gather embeddings across GPUs so every rank sees every negative (Chapter 15).

## Auxiliary losses

Real training objectives are sums. A mixture-of-experts model adds a **load-balancing loss** so tokens spread across experts (Chapter 20); DeepSeek-V3 adds a **multi-token prediction** loss weighted 0.3 then 0.1 (Chapter 24); distillation adds a **KL to a teacher** (Chapter 31); RLHF adds a **KL penalty to a reference model** (Chapter 29). Each weight is a hyperparameter, and the rule for setting it is the same: log each term separately, and make sure no auxiliary term dominates the gradient of the main one.

## Key Takeaways

- Losses are negative log-likelihoods: MSE ↔ Gaussian, L1 ↔ Laplace, cross-entropy ↔ categorical. Pick the one whose noise model fits your targets.
- Compute cross-entropy from logits with a fused, log-sum-exp kernel; its gradient is softmax − one-hot, bounded and stable.
- Label smoothing caps logit growth and helps classification; avoid it for teachers and usually for LLM pre-training.
- For language models, mask what should not be learned (padding, prompts) and decide deliberately between token-level and sequence-level averaging.
- z-loss keeps the softmax normaliser near zero for stable large-scale BF16 training; InfoNCE turns pairs into classification and wants big batches.

## Check Yourself

<details class="check"><summary>Why does cross-entropy with one-hot targets keep growing the logits even after the model is always right?</summary><p>The loss −log softmax(z)_y is only zero when the true class's probability is exactly 1, which needs an infinite logit gap. Gradient descent keeps widening the gap; label smoothing (or weight decay) makes a finite gap optimal.</p></details>

<details class="check"><summary>A fine-tuning batch has one 50-token answer and one 500-token answer. How much does each answer contribute under token-level vs sequence-level averaging?</summary><p>Token-level: proportional to length, 50 : 500 (each token weighs the same). Sequence-level: 1 : 1, so each token of the short answer weighs ten times as much as a token of the long one.</p></details>

<details class="check"><summary>What does z-loss penalise, and why does the softmax not penalise it already?</summary><p>The squared log-normaliser (log Σ e^z)². Softmax is invariant to adding a constant to all logits, so cross-entropy is indifferent to the absolute level of the logits; z-loss pins it near zero, keeping the logits in a numerically comfortable range.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Rethinking the Inception Architecture (label smoothing) | Szegedy et al., 2016 | [arXiv:1512.00567](https://arxiv.org/abs/1512.00567) | Label smoothing |
| When Does Label Smoothing Help? | Müller, Kornblith & Hinton, 2019 | [arXiv:1906.02629](https://arxiv.org/abs/1906.02629) | Calibration; smoothed teachers distil worse |
| Focal Loss for Dense Object Detection | Lin et al., 2017 | [arXiv:1708.02002](https://arxiv.org/abs/1708.02002) | Focal loss |
| PaLM: Scaling Language Modeling with Pathways | Chowdhery et al., 2022 | [arXiv:2204.02311](https://arxiv.org/abs/2204.02311) | z-loss |
| ST-MoE: Designing Stable and Transferable Sparse Expert Models | Zoph et al., 2022 | [arXiv:2202.08906](https://arxiv.org/abs/2202.08906) | Router z-loss |
| Representation Learning with Contrastive Predictive Coding | van den Oord et al., 2018 | [arXiv:1807.03748](https://arxiv.org/abs/1807.03748) | InfoNCE |
| Learning Transferable Visual Models From Natural Language Supervision (CLIP) | Radford et al., 2021 | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) | Batch-wide contrastive loss, learned temperature |
| DAPO | Yu et al., 2025 | [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) | Token-level loss averaging in RL |

---

**Next:** [Chapter 4 — Optimizers](04_optimizers.md) — turning the gradient of this loss into an update.

[← Back to Contents](./README.md)
