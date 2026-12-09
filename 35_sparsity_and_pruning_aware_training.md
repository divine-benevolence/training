---
title: "Sparsity- & Pruning-Aware Training"
description: "Training networks that are mostly zeros: unstructured, N:M and structured sparsity and which ones actually run faster, magnitude, movement and second-order criteria, one-shot pruning versus gradual magnitude pruning versus 2:4 with retraining (run here), the lottery ticket and dynamic sparse training, SparseGPT and Wanda for LLMs, and combining sparsity with quantization and distillation."
related:
  - { id: mo-sparse, why: "Unstructured, N:M and block sparsity patterns in depth." }
  - { id: mo-prune, why: "Magnitude, movement, SparseGPT, Wanda and expert pruning." }
  - { id: lm-moe, why: "Conditional sparsity: mixture-of-experts." }
---

[← Back to Contents](./README.md)

# Sparsity- & Pruning-Aware Training

> **The one-sentence version:** Most weights of a trained network can be removed, but only if the network is given training time to adapt to their absence — and only some sparsity patterns make hardware faster: 2:4 for sparse tensor cores, whole channels, heads and layers for everything else; so pick the pattern for the hardware first, then prune gradually or retrain with the mask in place.

Neural networks are over-parameterised for inference: Han et al. (2015) removed about 90 % of AlexNet's and VGG-16's weights with no loss of accuracy. Sparsity therefore promises smaller and faster models. The catch is in both halves of that promise: removing weights hurts unless training repairs the damage, and zeros in a weight matrix save nothing unless the kernel can skip them.

## Which sparsity helps

| Pattern | What is removed | Speed-up comes from | Typical |
|---|---|---|---|
| **Unstructured** | Individual weights anywhere | Sparse kernels — on GPUs only at very high sparsity; CPUs and some accelerators do better | Compression; research |
| **N:M (2:4)** | 2 of every 4 consecutive weights along the reduction dimension | Sparse tensor cores (Ampere and later): 2× peak math; measured GEMM gains are smaller | 50 % sparsity with retraining |
| **Block** | Whole b×b tiles | Block-sparse kernels | Attention patterns, some accelerators |
| **Structured** | Channels, attention heads, experts, whole layers | Nothing special — the model is simply a smaller dense model | Minitron (Chapter 31), deployment everywhere |
| **Activation / conditional** | Computation for some inputs (MoE experts, ReLU zeros) | Routing; skip-zero kernels | MoE (Chapter 20) |

Unstructured sparsity has the best accuracy at a given number of zeros and the worst hardware story; structured pruning the reverse. 2:4 sits in between, which is why it is the pattern most "sparsity-aware training" targets on NVIDIA GPUs.

## What to remove

- **Magnitude**: remove the smallest |w|. Simple, surprisingly strong, the default for gradual pruning.
- **Movement** (Sanh et al., 2020): remove weights moving toward zero during fine-tuning (score ∝ −w·∂L/∂w accumulated). Better than magnitude when fine-tuning a pre-trained model, where magnitudes reflect pre-training rather than the task.
- **Second-order** (Optimal Brain Damage and Surgeon; SparseGPT): estimate the loss increase from removing each weight with the Hessian, and update the remaining weights to compensate. SparseGPT (Frantar & Alistarh, 2023) does this layer by layer for LLMs in a few hours.
- **Activation-aware** (Wanda; Sun et al., 2023): score = |w| × ‖x‖ of the input channel it multiplies — weights that see large activations matter more. No weight update, no retraining, competitive with SparseGPT for large LLMs.
- **Learned masks** (MaskLLM, 2024): learn the N:M mask itself with a differentiable relaxation during a short training run.

## One shot, gradual, or retrain with the mask

A dense four-class spiral classifier (Chapter 32's task) is pruned with per-layer magnitude pruning three ways: one shot with no retraining; one shot followed by fine-tuning with the mask fixed; and gradual magnitude pruning (GMP), which raises sparsity along a cubic schedule while training. The same 2:4 pattern a sparse tensor core needs is applied last:

<!-- check: rtol=0.25 -->
```python
import copy, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
def spirals(n):                                   # the 4-class spiral task of Chapter 32
    t = torch.rand(n) * 4 + 0.3
    c = torch.randint(0, 4, (n,))
    ang = t * 2.2 + c * (torch.pi / 2)
    return torch.stack([t * ang.cos(), t * ang.sin()], 1) + 0.15 * torch.randn(n, 2), c
xtr, ytr = spirals(4000); xte, yte = spirals(2000)

def acc(m):
    with torch.no_grad(): return (m(xte).argmax(1) == yte).float().mean().item()
def prunable(m): return [l for l in m if isinstance(l, nn.Linear) and l.in_features == 128]

def train(m, steps, lr, masks=None, schedule=None):
    """Adam with cosine decay. masks: fixed zero patterns. schedule: step -> sparsity for gradual pruning."""
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        if schedule and step % 25 == 0:
            masks = [magnitude_mask(l.weight, schedule(step)) for l in prunable(m)]
        if masks:
            with torch.no_grad():
                for l, mk in zip(prunable(m), masks): l.weight.mul_(mk)
        i = torch.randint(0, len(xtr), (256,))
        loss = F.cross_entropy(m(xtr[i]), ytr[i])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if masks:
        with torch.no_grad():
            for l, mk in zip(prunable(m), masks): l.weight.mul_(mk)
    return m

def magnitude_mask(w, sparsity):                  # keep the largest-|w| fraction (1 - sparsity) of the layer
    k = int(w.numel() * sparsity)
    if k == 0: return torch.ones_like(w)
    return (w.abs() > w.abs().flatten().kthvalue(k).values).float()
def mask_2of4(w):                                 # keep the 2 largest |w| in every group of 4 consecutive weights
    g = w.abs().reshape(-1, 4)
    keep = torch.zeros_like(g).scatter_(1, g.topk(2, dim=1).indices, 1.0)
    return keep.reshape(w.shape)

dense = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                      nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 4))
train(dense, 3000, 3e-3)
print(f"dense accuracy {acc(dense):.3f}")
print("sparsity   one-shot   one-shot + fine-tune   gradual (GMP)")
for s in (0.8, 0.9, 0.95):
    m = copy.deepcopy(dense); masks = [magnitude_mask(l.weight, s) for l in prunable(m)]
    with torch.no_grad():
        for l, mk in zip(prunable(m), masks): l.weight.mul_(mk)
    one_shot = acc(m)
    ft = acc(train(m, 1500, 3e-4, masks=masks))
    cubic = lambda step, s=s, T=500: s * (1 - (1 - min(step, T) / T) ** 3)    # Zhu & Gupta's cubic ramp
    gmp = acc(train(copy.deepcopy(dense), 1500, 3e-4, schedule=cubic))
    print(f"{s:7.0%}   {one_shot:8.3f}   {ft:20.3f}   {gmp:13.3f}")
m = copy.deepcopy(dense); masks = [mask_2of4(l.weight) for l in prunable(m)]
with torch.no_grad():
    for l, mk in zip(prunable(m), masks): l.weight.mul_(mk)
print(f"2:4 (50%)  {acc(m):8.3f}   {acc(train(m, 1000, 3e-4, masks=masks)):20.3f}")
print("every group of 4 has exactly 2 non-zeros:",
      all(bool(((l.weight.reshape(-1, 4) != 0).sum(1) == 2).all()) for l in prunable(m)))
```

```text
dense accuracy 0.974
sparsity   one-shot   one-shot + fine-tune   gradual (GMP)
    80%      0.563                  0.975           0.974
    90%      0.266                  0.935           0.959
    95%      0.277                  0.765           0.564
2:4 (50%)     0.819                  0.974
every group of 4 has exactly 2 non-zeros: True
```

Three lessons, each general:

1. **Pruning without retraining fails early.** At 80 % sparsity one-shot pruning drops accuracy from 97 % to 56 %; at 90 % the network is at chance (25 %). One-shot methods for LLMs (SparseGPT, Wanda) work only because very large models are so over-parameterised — and still need recovery training beyond about 50 %.
2. **Training with the mask in place recovers most of it.** 80 % and 2:4 recover fully; 90 % mostly. The weights that remain learn to do the work of those removed.
3. **Schedule matters at the edge.** At 90 % the gradual schedule is ahead; at 95 % it falls behind, because it spends a third of its budget reaching the target and has less time at final sparsity. Beyond some sparsity the network simply runs out of capacity, and no schedule rescues it — find that point for your model before committing to a target.

{% include tech.html id="gmp" %}

Zhu & Gupta's (2017) schedule raises sparsity from s_i to s_f over n pruning steps as s_t = s_f + (s_i − s_f)(1 − t/n)³: fast at first, while there are many redundant weights, then slowly as each removal starts to hurt. Masks are recomputed periodically (every 25 steps above; every few hundred in large runs), so a pruned weight whose updates make it large again can return.

## 2:4 sparsity in practice

NVIDIA's ASP workflow (Mishra et al., 2021): train dense; compute a 2:4 mask by magnitude in every group of four input weights; retrain with the mask fixed, with the original optimizer and schedule, for roughly as long as the original fine-tuning. For vision and language models of the BERT era this recovers dense accuracy across the board. For LLMs, 2:4 sparsity costs noticeably more — the one-shot perplexity hit is large for small models — and recovery takes continued pre-training on billions of tokens, often with distillation from the dense model as the loss.

{% include tech.html id="sparse24" %}

In PyTorch, `torch.sparse.to_sparse_semi_structured(w)` packs a 2:4 weight into the compressed format sparse tensor cores consume (values plus 2-bit indices), and matmuls with it dispatch to cuSPARSELt or CUTLASS kernels; torchao adds 2:4 sparse training kernels and sparse-plus-quantized layouts. Measure end-to-end: the matmul gets faster, but only the matmuls do, and small matrices gain little.

## Sparse from the start

- **The lottery ticket hypothesis** (Frankle & Carbin, 2019): a dense network contains sparse subnetworks that, reset to their original initialisation, train to full accuracy on their own. For larger networks, rewinding to an early-training checkpoint rather than initialisation is needed. A scientific finding more than a recipe — finding the ticket requires training the dense network first.
- **Dynamic sparse training** (RigL; Evci et al., 2020) trains a sparse network from scratch, periodically dropping the smallest-magnitude weights and regrowing the connections with the largest gradient magnitude. Training cost could in principle scale with the number of non-zeros; on GPUs the speed-up rarely materialises.

{% include tech.html id="rigl" %}

## Combining with quantization and distillation

Sparsity, quantization and distillation stack: a 2:4-sparse INT8 or FP8 model gets both sparse tensor-core and low-precision throughput. Order matters. Prune first and recover, then apply QAT or QAD (Chapters 32–33) with the mask held fixed — quantization noise on top of a still-adapting sparse network makes both harder to recover. Distillation from the dense model is the strongest recovery loss for both. Structured pruning plus distillation (Minitron, Chapter 31) is the most reliable way to get real speed-ups on any hardware, because the result is just a smaller dense model.

## Key Takeaways

- Choose the sparsity pattern for the hardware: unstructured compresses but rarely speeds up GPUs; 2:4 doubles peak math on sparse tensor cores; structured pruning makes a smaller dense model that is fast everywhere.
- Magnitude is the default criterion; movement for fine-tuning; second-order (SparseGPT) and activation-aware (Wanda) for one-shot LLM pruning.
- Pruning needs retraining: one-shot fails early; training with the mask fixed recovers most accuracy up to a capacity limit.
- Gradual magnitude pruning raises sparsity on a cubic schedule during training; give the network time at the final sparsity.
- 2:4 workflow: train dense, prune 2:4 by magnitude, retrain with the mask; LLMs need continued training, ideally with a distillation loss.
- Prune, recover, then quantize with the mask fixed; distillation helps both.

## Check Yourself

<details class="check"><summary>A model pruned to 90 % unstructured sparsity runs no faster on an H100. Why, and what would you do if speed is the goal?</summary><p>GPU dense GEMMs are so efficient that sparse kernels only win at very high sparsity, and irregular access patterns waste the tensor cores; the zeros are still stored and multiplied in a dense layout. For speed, use a hardware-supported pattern — 2:4 for sparse tensor cores — or structured pruning (channels, heads, layers) that yields a smaller dense model.</p></details>

<details class="check"><summary>Why does movement pruning beat magnitude pruning when fine-tuning a pre-trained model?</summary><p>In fine-tuning, weights change little from their pre-trained values, so magnitude reflects what mattered for pre-training, not for the task. Movement scores which weights the task gradient is pushing toward zero, identifying the weights the fine-tuned model does not need.</p></details>

<details class="check"><summary>You need a 2:4-sparse, FP8 version of a model. In which order do you apply pruning, quantization and recovery training?</summary><p>Prune to 2:4 first and recover (retrain with the fixed mask, ideally distilling from the dense model); then calibrate FP8 and run QAT or QAD with the mask held fixed. Doing both at once makes the network adapt to two moving perturbations, and quantizing before pruning wastes recovery effort on weights that will be removed.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Learning both Weights and Connections for Efficient Neural Networks | Han et al. (Stanford, NVIDIA), 2015 | [arXiv:1506.02626](https://arxiv.org/abs/1506.02626) | Magnitude pruning with retraining |
| To Prune, or Not to Prune | Zhu & Gupta (Google), 2017 | [arXiv:1710.01878](https://arxiv.org/abs/1710.01878) | Gradual magnitude pruning, cubic schedule |
| Movement Pruning | Sanh, Wolf & Rush (Hugging Face), 2020 | [arXiv:2005.07683](https://arxiv.org/abs/2005.07683) | Pruning during fine-tuning |
| Accelerating Sparse Deep Neural Networks | Mishra et al. (NVIDIA), 2021 | [arXiv:2104.08378](https://arxiv.org/abs/2104.08378) | 2:4 sparse tensor cores, ASP retraining recipe |
| The Lottery Ticket Hypothesis | Frankle & Carbin (MIT), 2019 | [arXiv:1803.03635](https://arxiv.org/abs/1803.03635) | Trainable sparse subnetworks |
| Linear Mode Connectivity and the Lottery Ticket Hypothesis | Frankle et al., 2020 | [arXiv:1912.05671](https://arxiv.org/abs/1912.05671) | Rewinding for larger networks |
| Rigging the Lottery: Making All Tickets Winners (RigL) | Evci et al. (Google), 2020 | [arXiv:1911.11134](https://arxiv.org/abs/1911.11134) | Dynamic sparse training |
| SparseGPT | Frantar & Alistarh (IST Austria), 2023 | [arXiv:2301.00774](https://arxiv.org/abs/2301.00774) | One-shot second-order LLM pruning |
| A Simple and Effective Pruning Approach for LLMs (Wanda) | Sun et al., 2023 | [arXiv:2306.11695](https://arxiv.org/abs/2306.11695) | Activation-aware magnitude pruning |
| MaskLLM: Learnable Semi-Structured Sparsity for LLMs | Fang et al. (NVIDIA), 2024 | [arXiv:2409.17481](https://arxiv.org/abs/2409.17481) | Learned N:M masks |
| Sparsity in Deep Learning (survey) | Hoefler et al., 2021 | [arXiv:2102.00554](https://arxiv.org/abs/2102.00554) | Taxonomy, schedules, hardware |
| Accelerating BERT with semi-structured (2:4) sparsity | PyTorch | [pytorch.org](https://pytorch.org/tutorials/advanced/semi_structured_sparse.html) | `to_sparse_semi_structured` |

---

**Next:** [Chapter 36 — Hyperparameters, µP & Reproducibility](36_hyperparameters_and_reproducibility.md) — choosing the numbers, transferring them across scale, and getting the same run twice.

[← Back to Contents](./README.md)
