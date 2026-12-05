---
title: "Initialization & Normalization"
description: "Keeping the signal alive through depth: variance propagation and the Xavier and Kaiming rules, residual streams and why their branches are scaled or zero-initialised, BatchNorm and its train/eval split, LayerNorm and RMSNorm, pre-norm vs post-norm transformers, and QK-norm against attention-logit blow-ups."
related:
  - { id: lm, why: "Where normalisation sits in modern LLM architectures." }
  - { id: math, why: "Variance of sums and products of random variables." }
  - { id: vision, why: "BatchNorm and GroupNorm in convolutional networks." }
---

[← Back to Contents](./README.md)

# Initialization & Normalization

> **The one-sentence version:** Each layer multiplies the scale of its input by some factor; unless that factor is close to one, a deep network's activations and gradients explode or vanish exponentially — careful initialisation sets the factor at step 0, residual connections and normalisation layers keep it near one for the rest of training.

Optimizers assume the gradient carries information. In a badly initialised 50-layer network it does not: the activations at the top are numerically zero (or infinite), and so are the gradients at the bottom. This chapter is about the arithmetic of scale through depth and the two architectural ideas — residual streams and normalisation — that made very deep networks trainable at all.

## Variance through a layer

For a linear layer $y = Wx$ with $n_{in}$ inputs, independent zero-mean weights of variance $\sigma_w^2$ and inputs of variance $\sigma_x^2$,

$$\operatorname{Var}(y_j) = n_{in}\,\sigma_w^2\,\sigma_x^2 .$$

To keep $\operatorname{Var}(y) = \operatorname{Var}(x)$, set $\sigma_w^2 = 1/n_{in}$ — the **Xavier/Glorot** rule (which averages fan-in and fan-out to also preserve gradient variance). A ReLU zeroes half its inputs, halving the second moment, so ReLU networks need $\sigma_w^2 = 2/n_{in}$ — the **Kaiming/He** rule. After $L$ layers the scale is multiplied by $(n\sigma_w^2 \cdot c_{act})^{L/2}$, so a factor of 0.5 per layer is $2^{-25} \approx 3\times10^{-8}$ after 50 layers.

```python
import math, torch
torch.manual_seed(0)
width, depth = 512, 50
x0 = torch.randn(512, width)

def rms(init, act):            # root-mean-square: the second moment the init rules preserve
    x, out = x0, {}
    for l in range(1, depth + 1):
        std = {"N(0, 0.01)": 0.01, "Xavier 1/n": math.sqrt(1 / width), "Kaiming 2/n": math.sqrt(2 / width)}[init]
        x = act(x @ (torch.randn(width, width) * std))
        if l in (1, 10, 25, 50):
            out[l] = x.pow(2).mean().sqrt().item()
    return out

for init, act, name in (("N(0, 0.01)", torch.tanh, "tanh"), ("Xavier 1/n", torch.tanh, "tanh"),
                        ("Xavier 1/n", torch.relu, "relu"), ("Kaiming 2/n", torch.relu, "relu")):
    s = rms(init, act)
    print(f"{init:12s} + {name:4s}: " + "  ".join(f"layer {l:2d} {v:9.2e}" for l, v in s.items()))
```

```text
N(0, 0.01)   + tanh: layer  1  2.16e-01  layer 10  3.34e-07  layer 25  6.95e-17  layer 50  0.00e+00
Xavier 1/n   + tanh: layer  1  6.29e-01  layer 10  2.30e-01  layer 25  1.44e-01  layer 50  1.02e-01
Xavier 1/n   + relu: layer  1  7.07e-01  layer 10  2.72e-02  layer 25  1.75e-04  layer 50  2.07e-08
Kaiming 2/n  + relu: layer  1  9.99e-01  layer 10  1.02e+00  layer 25  9.25e-01  layer 50  9.56e-01
```

The small-std initialisation that was common before 2010 kills the signal within ten layers (by layer 50 it has underflowed FP32 to exactly zero). Xavier keeps tanh in a usable range — it still shrinks slowly, because tanh compresses large inputs — and is wrong for ReLU by exactly the factor of two that Kaiming fixes, which holds the RMS near 1 through all 50 layers. PyTorch's default for `nn.Linear` and `nn.Conv2d` is a Kaiming-uniform variant with a gain that, in effect, gives variance $1/(3n_{in})$ — fine for shallow networks and for those with normalisation, not a principled choice for deep plain stacks.

{% include tech.html id="kaiming-init" %}

<div class="lab" data-lab="init"></div>

## Residual streams

A residual block computes $x_{l+1} = x_l + f_l(x_l)$. The identity path carries the signal (and the gradient) through any depth unchanged, so even a badly scaled $f$ cannot make the network's output vanish. The catch is the opposite problem: if each branch adds variance $\sigma_f^2$, the residual stream's variance grows linearly with depth, $\operatorname{Var}(x_L) \approx \operatorname{Var}(x_0) + L\sigma_f^2$, and the last layers' contributions are drowned out by the sum of everything before them.

```python
import math, torch
torch.manual_seed(0)
width, L = 256, 48
x0 = torch.randn(256, width)

def stream_std(branch_scale, zero_last=False):
    x = x0
    for l in range(L):
        h = torch.nn.functional.layer_norm(x, (width,))                        # pre-norm: normalise the branch input
        h = torch.relu(h @ (torch.randn(width, width) * math.sqrt(2 / width)))
        W2 = torch.zeros(width, width) if zero_last else torch.randn(width, width) * math.sqrt(1 / width)
        x = x + branch_scale * (h @ W2)
    return x.std().item()

print(f"pre-norm, unscaled branches:          final std {stream_std(1.0):6.2f}")
print(f"pre-norm, branches scaled 1/sqrt(2L): final std {stream_std(1 / math.sqrt(2 * L)):6.2f}")
print(f"pre-norm, last layer of branch = 0:   final std {stream_std(1.0, zero_last=True):6.2f}")
```

```text
pre-norm, unscaled branches:          final std   6.82
pre-norm, branches scaled 1/sqrt(2L): final std   1.23
pre-norm, last layer of branch = 0:   final std   1.00
```

Three standard remedies appear in that output. GPT-2 scales the initialisation of each residual branch's output projection by $1/\sqrt{2L}$ (two branches — attention and MLP — per layer). Goyal et al. set the last BatchNorm's scale $\gamma$ to zero in each ResNet block, so every block starts as the identity; Fixup and ReZero do the same without normalisation. The idea is the same: begin training as a shallow network and let depth switch on gradually.

## Normalisation layers

Initialisation fixes the scale at step 0; training then changes the weights, and the scale drifts. Normalisation layers re-standardise activations at every step:

<div class="mapping">
<div class="m-h"><span>layer</span><span>statistics over</span><span>where it is used, and its quirk</span></div>
<div><span>BatchNorm</span><span>the batch (and spatial positions), per channel</span><span>CNNs. Different behaviour in train and eval; breaks with tiny or non-i.i.d. batches</span></div>
<div><span>LayerNorm</span><span>the features of one example</span><span>transformers until ~2023. Identical in train and eval; independent of batch size</span></div>
<div><span>RMSNorm</span><span>the features of one example, no mean subtraction</span><span>Llama, DeepSeek, Qwen — most current LLMs. Cheaper; same quality</span></div>
<div><span>GroupNorm</span><span>groups of channels of one example</span><span>detection/segmentation with small per-GPU batches; diffusion U-Nets</span></div>
</div>

{% include tech.html id="batchnorm" %}

BatchNorm's dependence on the batch is both its regulariser and its weakness. At training time it normalises with the current batch's mean and variance; at evaluation it uses running averages accumulated during training. With small batches the two disagree:

```python
import torch
torch.manual_seed(0)
bn = torch.nn.BatchNorm1d(8)
data = torch.randn(10_000, 8) * 3 + 5           # true mean 5, std 3
for bs in (2, 64):
    bn.reset_running_stats(); bn.train()
    for i in range(0, 10_000, bs):
        bn(data[i:i + bs])                       # updates running statistics
    x = data[:bs]
    bn.train(); y_train = bn(x)
    bn.eval();  y_eval = bn(x)
    print(f"batch {bs:2d}: running mean {bn.running_mean.mean():.2f}  running var {bn.running_var.mean():.2f}  "
          f"|train-mode out - eval-mode out| = {(y_train - y_eval).abs().mean():.3f}")
```

```text
batch  2: running mean 4.95  running var 7.35  |train-mode out - eval-mode out| = 0.661
batch 64: running mean 5.03  running var 8.89  |train-mode out - eval-mode out| = 0.152
```

With batches of two, every training-mode output is normalised by a wildly noisy two-sample mean and variance (and the running averages, an exponential average of those noisy statistics, are noisy too), so the network sees different numbers in training and evaluation. Remedies: larger per-GPU batches, **SyncBatchNorm** to compute statistics across GPUs (at the cost of a collective per BN layer), or a batch-independent norm (GroupNorm, LayerNorm). BatchNorm also complicates gradient accumulation and quantization (its statistics must be folded into the convolution before integer inference — Chapter 32).

{% include tech.html id="rmsnorm" %}

RMSNorm drops LayerNorm's mean subtraction and bias: $y = x / \sqrt{\operatorname{mean}(x^2) + \varepsilon} \cdot g$. It saves a reduction and is, empirically, as good:

```python
import torch
torch.manual_seed(0)
x = torch.randn(4, 16) * 3 + 1
g = torch.rand(16) + 0.5
manual = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g
rms = torch.nn.RMSNorm(16, eps=1e-6)
with torch.no_grad():
    rms.weight.copy_(g)
print("matches nn.RMSNorm:", torch.allclose(manual, rms(x), atol=1e-6))
print("output RMS per row:", [round(v, 3) for v in (manual / g).pow(2).mean(-1).sqrt().tolist()])
```

```text
matches nn.RMSNorm: True
output RMS per row: [1.0, 1.0, 1.0, 1.0]
```

## Pre-norm vs post-norm

The original Transformer put LayerNorm *after* each residual addition (**post-norm**: $x_{l+1} = \mathrm{LN}(x_l + f(x_l))$). That normalises the residual stream itself, so gradients to early layers pass through every LayerNorm and become badly scaled; post-norm transformers need careful warmup and still diverge at depth. **Pre-norm** ($x_{l+1} = x_l + f(\mathrm{LN}(x_l))$) leaves the residual stream untouched and normalises only each branch's input, so gradients flow straight down the identity path. It is far more stable and is what GPT-2 onwards use, with a final norm before the output head.

{% include tech.html id="prenorm" %}

Pre-norm has a cost — the stream's variance grows with depth, so late layers contribute relatively less — and variants try to recover post-norm's quality with pre-norm's stability: DeepNet's scaled post-norm, "sandwich" norms (normalise both input and output of each branch, as in Gemma 2 and OLMo 2's reordering), and branch-output scaling.

## QK-norm: keeping attention logits finite

The newest stability problem is inside attention. Attention logits are $q \cdot k / \sqrt{d}$; if the query and key projections grow during training, the logits grow quadratically, softmax saturates to one-hot, gradients through it vanish, and the loss spikes. Dehghani et al. hit this at 22 B parameters in ViTs; it recurs in LLMs trained with aggressive learning rates or Muon. **QK-norm** applies a LayerNorm or RMSNorm to queries and keys (per head) before the dot product, bounding the logits; Kimi K2's QK-Clip achieves a similar bound by rescaling the projection weights only when a head's maximum logit exceeds a threshold.

{% include tech.html id="qk-norm" %}

<div class="callout practice"><span class="ct">A stable default for transformers (2026)</span>
<p>Pre-RMSNorm residual blocks, a final RMSNorm before the head, QK-norm in attention, no biases, residual-branch output projections initialised with std scaled by $1/\sqrt{2L}$ (or µP's rules, Chapter 36), z-loss on the output logits (Chapter 3), no weight decay on norm gains. For CNNs: Kaiming init, BatchNorm with γ = 0 in the last norm of each residual block, SyncBN or GroupNorm when per-GPU batches are below ~16.</p>
</div>

## Key Takeaways

- A linear layer multiplies variance by $n_{in}\sigma_w^2$; set $\sigma_w^2 = 1/n_{in}$ (Xavier) for tanh/linear and $2/n_{in}$ (Kaiming) for ReLU, or the signal decays exponentially with depth.
- Residual streams carry signal and gradient through any depth, but their variance grows with the number of branches; scale or zero-initialise branch outputs so training starts close to the identity.
- BatchNorm behaves differently in train and eval mode and degrades with small or non-i.i.d. batches; LayerNorm and RMSNorm are per-example and batch-independent. RMSNorm is the LLM default.
- Pre-norm transformers are much more stable than post-norm; QK-norm (or QK-Clip) prevents attention-logit blow-ups at scale.

## Check Yourself

<details class="check"><summary>Why does Xavier initialisation make a deep ReLU network's activations shrink?</summary><p>Xavier preserves variance for a linear (or tanh near zero) activation. ReLU zeroes half its inputs, halving the second moment at every layer, so the scale falls by ≈ √2 per layer; Kaiming's extra factor of 2 compensates.</p></details>

<details class="check"><summary>Your detection model trains with 2 images per GPU and BatchNorm. Validation accuracy is much worse than training accuracy from the start. What is likely wrong?</summary><p>BatchNorm statistics from 2-image batches are very noisy, so training-mode normalisation differs from the running averages used in eval mode. Use SyncBatchNorm, freeze BN statistics (common when fine-tuning detectors), or switch to GroupNorm.</p></details>

<details class="check"><summary>What does QK-norm bound, and why does that stop loss spikes?</summary><p>It normalises queries and keys before their dot product, so attention logits cannot grow without bound as the projection weights grow. Unbounded logits saturate the softmax, kill its gradients and let a few heads dominate — a common root cause of late-training loss spikes.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Understanding the difficulty of training deep feedforward neural networks | Glorot & Bengio, 2010 | [PMLR](https://proceedings.mlr.press/v9/glorot10a.html) | Xavier initialisation |
| Delving Deep into Rectifiers | He et al., 2015 | [arXiv:1502.01852](https://arxiv.org/abs/1502.01852) | Kaiming initialisation |
| Deep Residual Learning for Image Recognition | He et al., 2016 | [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) | Residual connections |
| Batch Normalization | Ioffe & Szegedy, 2015 | [arXiv:1502.03167](https://arxiv.org/abs/1502.03167) | BatchNorm |
| Layer Normalization | Ba, Kiros & Hinton, 2016 | [arXiv:1607.06450](https://arxiv.org/abs/1607.06450) | LayerNorm |
| Root Mean Square Layer Normalization | Zhang & Sennrich, 2019 | [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) | RMSNorm |
| Group Normalization | Wu & He, 2018 | [arXiv:1803.08494](https://arxiv.org/abs/1803.08494) | GroupNorm for small batches |
| On Layer Normalization in the Transformer Architecture | Xiong et al., 2020 | [arXiv:2002.04745](https://arxiv.org/abs/2002.04745) | Pre-norm vs post-norm |
| Language Models are Unsupervised Multitask Learners (GPT-2) | Radford et al., 2019 | [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | 1/√N residual-projection scaling |
| Fixup Initialization | Zhang, Dauphin & Ma, 2019 | [arXiv:1901.09321](https://arxiv.org/abs/1901.09321) | Training residual nets without normalisation |
| Scaling Vision Transformers to 22 Billion Parameters | Dehghani et al., 2023 | [arXiv:2302.05442](https://arxiv.org/abs/2302.05442) | Attention-logit growth, QK-norm |
| DeepNet: Scaling Transformers to 1,000 Layers | Wang et al., 2022 | [arXiv:2203.00555](https://arxiv.org/abs/2203.00555) | Scaled post-norm |

---

**Next:** [Chapter 7 — Regularization & Generalization](07_regularization.md) — from fitting the training set to doing well on everything else.

[← Back to Contents](./README.md)
