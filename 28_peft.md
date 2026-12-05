---
title: "Parameter-Efficient Fine-Tuning"
description: "LoRA from first principles — a frozen weight plus a trained low-rank update, run and merged here — why rank, α and learning rate interact, where to put adapters, QLoRA's NF4 base with double quantization (computed here), DoRA, rsLoRA, LoRA+, PiSSA, GaLore, prompt and prefix tuning, what LoRA forgets and learns, and serving many adapters on one base."
related:
  - { id: lm-peft, why: "LoRA and its descendants from the language-modelling side." }
  - { id: mo-lora, why: "Adapters and quantized bases as model-optimization techniques." }
  - { id: q-qft, why: "QLoRA and fine-tuning quantized models in depth." }
---

[← Back to Contents](./README.md)

# Parameter-Efficient Fine-Tuning

> **The one-sentence version:** Freeze the pre-trained weights and train a small number of new ones — most often a low-rank update ΔW = BA on every linear layer — so the gradients and Adam states shrink from sixteen bytes per parameter to a fraction of a percent of that, a 70 B model fine-tunes on one GPU once the frozen base is stored in 4-bit NF4, and the result can be merged back into the weights at no inference cost.

Full fine-tuning updates every weight, and with mixed-precision Adam that costs about 16 bytes per parameter before any activation: BF16 weights and gradients, plus an FP32 master copy and two FP32 moments (Chapter 12). An 8 B model needs about 128 GB, a 70 B model over a terabyte — multi-GPU sharding (Chapter 17) for what is, in data terms, a small job. Parameter-efficient fine-tuning (PEFT) keeps the base frozen, so it needs no gradients or optimizer states, and trains a few million new parameters instead.

| Llama-3.1 | Full fine-tune (16 B/param) | LoRA r = 16, all linear (BF16 base) | QLoRA (NF4 base) |
|---|---|---|---|
| 8 B | ≈ 128 GB | ≈ 16 GB base + 42 M trainable (0.5 %) | ≈ 4.1 GB base |
| 70 B | ≈ 1.13 TB | ≈ 141 GB base + 207 M trainable (0.3 %) | ≈ 36 GB base |

Activations come on top of every column, and are the same for all three: gradients still flow back through the frozen layers to reach earlier adapters. Gradient checkpointing (Chapter 12) is the usual companion.

## LoRA: a low-rank update next to a frozen weight

Fine-tuning changes a pre-trained weight by ΔW. Aghajanyan et al. (2020) found that fine-tuning problems have a low *intrinsic dimension*, and Hu et al. (2021) bet that ΔW is close to low-rank: write it as the product of a d×r matrix B and an r×k matrix A with r ≪ d, k. The layer computes

  y = W x + (α / r) · B A x

with W frozen. A starts random and **B starts at zero**, so training begins exactly at the pre-trained model. The scale α/r keeps the update's magnitude roughly independent of r, so you can change rank without retuning everything. After training, W' = W + (α/r)·BA is an ordinary matrix: merge it and inference costs nothing extra.

Below, the "task" is a rank-4 change to a 512×512 weight; LoRA adapters of different ranks are trained to find it:

```python
import math, torch, torch.nn as nn

class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen and only A, B trained."""
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))      # zero, so step 0 is exactly the base model
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T
    def merged_weight(self):
        return self.base.weight + self.scale * self.B @ self.A

torch.manual_seed(0)
d = 512
base = nn.Linear(d, d, bias=False)
delta = 0.05 * torch.randn(d, 4) @ torch.randn(4, d)                  # the "task": a rank-4 change to W
W_task = base.weight.detach() + delta

for r in (1, 2, 4, 16):
    torch.manual_seed(1)
    layer = LoRALinear(base, r=r, alpha=2 * r)
    opt = torch.optim.Adam([layer.A, layer.B], lr=3e-3)
    for step in range(800):
        x = torch.randn(128, d)
        loss = (layer(x) - x @ W_task.T).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    n = layer.A.numel() + layer.B.numel()
    err = (layer.merged_weight() - W_task).norm() / delta.norm()
    print(f"r={r:<3} trainable {n:>6,} ({n / base.weight.numel():5.1%} of W)   update error {err.item():.3f}")

x = torch.randn(8, d)
print("merged W' x == adapter output:", torch.allclose(x @ layer.merged_weight().T, layer(x), atol=1e-4))
```

```text
r=1   trainable  1,024 ( 0.4% of W)   update error 0.848
r=2   trainable  2,048 ( 0.8% of W)   update error 0.682
r=4   trainable  4,096 ( 1.6% of W)   update error 0.000
r=16  trainable 16,384 ( 6.2% of W)   update error 0.000
merged W' x == adapter output: True
```

Below the rank of the true change, LoRA can only find its best low-rank approximation; at or above it, the change is recovered exactly with 1.6 % of the parameters. Real fine-tuning updates are not exactly low-rank, but most of their energy sits in a few directions — which is why r = 8–64 usually suffices for instruction tuning, and why tasks that inject a lot of new information (continued pre-training on a new domain, a new language) want higher rank or full fine-tuning.

{% include tech.html id="lora" %}

## Rank, α, learning rate and placement

- **Target every linear layer.** The original paper adapted only the attention query and value projections. Later work — QLoRA, and Thinking Machines' "LoRA Without Regret" (2025) — found that applying LoRA to all linear layers, especially the MLP (and MoE experts), is what closes the gap to full fine-tuning; attention-only LoRA underperforms even at matched parameter count.
- **Learning rate ≈ 10× full fine-tuning.** Because B starts at zero and the effective update is scaled by α/r, LoRA's best learning rate is about ten times the full-fine-tuning one — 1e-4 to 2e-4 for 7–70 B models — and largely independent of rank when α/r is held fixed.
- **α.** Common choices are α = 2r or a fixed α = 16–32. Changing r with α fixed changes the effective learning rate; rsLoRA (Kalajdzievski, 2023) scales by α/√r instead so that larger ranks keep learning.
- **Rank.** 8–64 for instruction tuning and preference training; RL with verifiable rewards works even at rank 1–8 because each episode carries few bits (Thinking Machines, 2025). Capacity, not rank per se, is the limit: a dataset with more information than the adapter can store makes LoRA fall behind full fine-tuning.
- **Batch size.** LoRA tolerates very large batches less well than full fine-tuning; keep batches moderate.
- **Dropout.** 0.05–0.1 on the adapter input for small datasets; zero for large ones.

Set rank and targets in the lab and watch trainable parameters and memory for full fine-tuning, LoRA and QLoRA:

<div class="lab" data-lab="lora"></div>

{% include recipe.html id="lora-sft" %}

## QLoRA: a 4-bit base under a BF16 adapter

With LoRA the frozen base dominates memory — 141 GB for a 70 B model in BF16. QLoRA (Dettmers et al., 2023) stores it in 4 bits and trains a BF16 LoRA on top. Three ideas make that work without losing quality:

1. **NF4**, a 4-bit data type whose sixteen levels sit at quantiles of a normal distribution. Pre-trained weights are roughly Gaussian, so spending levels where weights are dense beats spacing them evenly.
2. **Double quantization**: each block of 64 weights has an absmax scale; storing those scales in FP32 costs 0.5 bits per weight, so QLoRA quantizes the scales themselves to 8 bits in blocks of 256.
3. **Paged optimizers**: optimizer states live in unified memory and page to the CPU when a long sequence spikes activation memory, instead of crashing with out-of-memory.

```python
import torch
from torch.special import ndtri

# NF4: 16 levels at quantiles of N(0, 1), rescaled to [-1, 1], with an exact zero (QLoRA)
off = 0.9677083                                           # the outermost quantile used by the reference implementation
pos = ndtri(torch.linspace(off, 0.5, 9)[:-1])             # 8 positive levels
neg = -ndtri(torch.linspace(off, 0.5, 8)[:-1])            # 7 negative levels
nf4 = torch.sort(torch.cat([neg, torch.zeros(1), pos])).values
nf4 = nf4 / nf4.abs().max()
int4 = torch.arange(-7, 8) / 7.0                          # symmetric INT4: 15 evenly spaced levels
print("NF4 levels:", " ".join(f"{v:+.2f}" for v in nf4.tolist()))

def blockwise(W, levels, block=64):
    """Absmax-scale each block of 64 weights, snap to the nearest level, scale back."""
    Wb = W.view(-1, block)
    s = Wb.abs().amax(dim=1, keepdim=True)
    idx = (Wb / s).unsqueeze(-1).sub(levels).abs().argmin(dim=-1)
    return (levels[idx] * s).view_as(W)

torch.manual_seed(0)
W = 0.02 * torch.randn(4096, 1024)                        # pre-trained weights are close to Gaussian
for name, levels in (("INT4", int4), ("NF4 ", nf4)):
    err = (blockwise(W, levels) - W).pow(2).mean() / W.pow(2).mean()
    print(f"{name} relative error {err.item():.4f}")

# Storage per weight: the 4-bit code plus its share of the block's scale
print("bits/weight, FP32 scale per 64:", 4 + 32 / 64)
print("bits/weight, double-quantised scales:", round(4 + 8 / 64 + 32 / (64 * 256), 3))
```

```text
NF4 levels: -1.00 -0.70 -0.53 -0.39 -0.28 -0.18 -0.09 +0.00 +0.08 +0.16 +0.25 +0.34 +0.44 +0.56 +0.72 +1.00
INT4 relative error 0.0116
NF4  relative error 0.0085
bits/weight, FP32 scale per 64: 4.5
bits/weight, double-quantised scales: 4.127
```

The levels crowd towards zero, where most weights are, and NF4 has about 27 % less error than evenly spaced INT4 on Gaussian weights. At 4.127 bits a 70 B base is about 36 GB, leaving room on an 80 GB GPU for activations, the adapter and its optimizer state.

Each forward pass dequantizes a block of NF4 weights to BF16 just before the matmul, so QLoRA steps are slower than LoRA steps (roughly 30–40 % in the bitsandbytes kernels; fused kernels such as Unsloth's narrow the gap). Gradients flow through the dequantized weights to the activations but never update them.

**Merging a QLoRA adapter** needs care: the adapter learned to correct the *quantized* base. Merging it into the original BF16 weights gives a slightly different model from the one trained; merging into the dequantized NF4 weights and keeping BF16 is faithful; re-quantizing the merged weights to 4 bits adds a second rounding error the adapter never saw. LoftQ (Li et al., 2023) initialises A and B so that W_NF4 + BA approximates the original W from the start.

{% include tech.html id="qlora" %}

## DoRA and other variants

DoRA (Liu et al., 2024) separates every weight column into a magnitude and a direction, W = m · V/‖V‖, and trains the magnitude vector m directly while LoRA updates the direction: W' = m · (W₀ + BA)/‖W₀ + BA‖. Full fine-tuning tends to change magnitude and direction somewhat independently; LoRA couples them; DoRA restores the freedom and usually beats LoRA at the same rank, especially low ranks, at some extra cost per step.

{% include tech.html id="dora" %}

| Method | What it changes | Notes |
|---|---|---|
| Adapters (Houlsby et al., 2019) | Small bottleneck MLPs inserted after attention and MLP | The original PEFT; adds inference latency because it cannot be merged |
| Prefix / prompt tuning (Li & Liang, 2021; Lester et al., 2021) | Learned virtual tokens prepended to keys and values, or to the input | Tiny parameter count; weaker than LoRA on most tasks below ~10 B parameters |
| (IA)³ (Liu et al., 2022) | Learned per-channel scaling vectors on keys, values and MLP | Even fewer parameters than LoRA; good for few-shot |
| LoRA+ (Hayou et al., 2024) | LoRA with a larger learning rate for B than for A (ratio ≈ 16) | Faster convergence at the same cost |
| rsLoRA (Kalajdzievski, 2023) | Scales the update by α/√r instead of α/r | Higher ranks keep improving |
| PiSSA (Meng et al., 2024) | Initialises A, B from the top singular vectors of W and freezes the residual | Converges faster than zero-init B |
| VeRA (Kopiczko et al., 2023) | Shared frozen random A, B; trains only per-layer scaling vectors | 10× fewer parameters than LoRA |
| GaLore (Zhao et al., 2024) | Projects *gradients* to low rank for the optimizer states; all weights still update | Full-parameter learning with LoRA-like optimizer memory; pre-training-capable |

PEFT ships most of these behind one config (`LoraConfig(use_dora=True, use_rslora=True, init_lora_weights="pissa")`).

## What LoRA learns and forgets

Biderman et al. (2024) compared LoRA and full fine-tuning on code and maths at billions of tokens: **LoRA learns less** — it lags full fine-tuning when the data carry a lot of new information, as in continued pre-training — **and forgets less**: it preserves the base model's other abilities better. Full fine-tuning finds weight changes of rank 10–100× higher than typical LoRA ranks. For SFT and preference data at typical post-training scales, and for RL, a well-tuned all-layer LoRA is usually within noise of full fine-tuning (Thinking Machines, 2025).

A practical rule: LoRA for adaptation (style, format, a task, a domain's vocabulary of answers, RL), full fine-tuning — or high-rank LoRA plus more data — for knowledge injection.

## Serving many adapters

An adapter for a 7 B model at r = 16 is tens of megabytes, so one base model can serve hundreds of customers' fine-tunes. Unmerged LoRA costs two thin matmuls per layer; batching requests that use different adapters needs gathered kernels (Punica's SGMV, S-LoRA's unified paging), which vLLM, SGLang and TensorRT-LLM implement. Merge when only one adapter will be served; keep adapters separate when many will.

## Running it

Hugging Face PEFT wraps any `transformers` model (`get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"))`) and saves only the adapter; TRL's trainers accept a `peft_config`; bitsandbytes provides NF4 and paged optimizers (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)`); torchtune and Axolotl have LoRA/QLoRA recipes; Unsloth fuses LoRA and quantized kernels for single-GPU speed. With FSDP, wrap so that frozen and trainable parameters can be sharded together (FSDP2 handles mixed `requires_grad` per parameter).

Checks before a long run: the trainable-parameter count printed by `print_trainable_parameters()` matches what you intended; the loss at step 0 equals the base model's loss (B = 0); and the merged model's outputs match the adapter model's on a few prompts.

## Key Takeaways

- Full fine-tuning costs ~16 bytes per parameter; LoRA trains a low-rank ΔW = BA next to frozen weights, so gradients and optimizer states shrink to under 1 % of the model.
- B starts at zero (training starts at the base model); the update is scaled by α/r; merged after training, LoRA costs nothing at inference.
- Put LoRA on all linear layers, use a learning rate ~10× full fine-tuning, rank 8–64 (lower for RL), moderate batch sizes.
- QLoRA keeps the base in NF4 with double-quantized scales (4.127 bits per weight) and trains a BF16 adapter: a 70 B model fits on one 80 GB GPU.
- DoRA adds a learned magnitude vector; LoRA+, rsLoRA and PiSSA fix learning rate, scaling and initialisation; GaLore gives full-parameter training with low-rank optimizer memory.
- LoRA learns less and forgets less than full fine-tuning: ideal for adaptation and RL, weaker for injecting large amounts of new knowledge.

## Check Yourself

<details class="check"><summary>Why is B initialised to zero rather than both matrices randomly?</summary><p>With B = 0 the update BA is zero, so the adapted model starts exactly at the pre-trained model and the first steps move away from it smoothly. If both were random, BA would be a random perturbation of every layer at step 0, damaging the model before any learning. A is random so that the gradient on B is non-zero (if both were zero, neither would ever receive a gradient).</p></details>

<details class="check"><summary>You double LoRA rank from 16 to 32 with α fixed at 16 and the run learns more slowly. Why?</summary><p>The update is scaled by α/r, so doubling r halves the scale: the effective learning rate of the adapter drops. Either keep α/r constant (α = 2r), raise the learning rate, or use rsLoRA's α/√r scaling.</p></details>

<details class="check"><summary>A QLoRA adapter scores well during training, but after merging into the original BF16 weights the model is slightly worse. What happened?</summary><p>The adapter learned corrections relative to the NF4-quantized base, including compensation for its rounding errors. Adding it to the BF16 originals applies those corrections to different weights. Merge into the dequantized NF4 weights (keeping BF16 storage), or serve the adapter unmerged on the quantized base.</p></details>

<details class="check"><summary>Why does a LoRA fine-tune still need activation memory comparable to full fine-tuning?</summary><p>Adapters exist in every layer, so the gradient must flow back through all the frozen layers to reach the earliest adapters; the activations needed for that backward pass are stored just as in full fine-tuning. Only weight gradients and optimizer states for the frozen weights are saved. Gradient checkpointing reduces the activation cost.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al. (Microsoft), 2021 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | The method, initialisation, α/r scaling, merging |
| Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning | Aghajanyan et al. (Meta), 2020 | [arXiv:2012.13255](https://arxiv.org/abs/2012.13255) | Why low-rank updates suffice |
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4, double quantization, paged optimizers, all-linear targeting |
| DoRA: Weight-Decomposed Low-Rank Adaptation | Liu et al. (NVIDIA), 2024 | [arXiv:2402.09353](https://arxiv.org/abs/2402.09353) | Magnitude/direction decomposition |
| LoRA Without Regret | Schulman et al. (Thinking Machines), 2025 | [thinkingmachines.ai](https://thinkingmachines.ai/blog/lora/) | All-layer LoRA, 10× learning rate, low rank for RL, batch-size sensitivity |
| LoRA Learns Less and Forgets Less | Biderman et al., 2024 | [arXiv:2405.09673](https://arxiv.org/abs/2405.09673) | LoRA vs full fine-tuning at scale |
| A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA (rsLoRA) | Kalajdzievski, 2023 | [arXiv:2312.03732](https://arxiv.org/abs/2312.03732) | α/√r scaling |
| LoRA+: Efficient Low Rank Adaptation of Large Models | Hayou et al., 2024 | [arXiv:2402.12354](https://arxiv.org/abs/2402.12354) | Separate learning rates for A and B |
| PiSSA | Meng et al., 2024 | [arXiv:2404.02948](https://arxiv.org/abs/2404.02948) | Principal-singular-vector initialisation |
| LoftQ: LoRA-Fine-Tuning-Aware Quantization | Li et al., 2023 | [arXiv:2310.08659](https://arxiv.org/abs/2310.08659) | Initialising LoRA for a quantized base |
| GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection | Zhao et al., 2024 | [arXiv:2403.03507](https://arxiv.org/abs/2403.03507) | Low-rank optimizer states with full-parameter updates |
| VeRA: Vector-based Random Matrix Adaptation | Kopiczko et al., 2023 | [arXiv:2310.11454](https://arxiv.org/abs/2310.11454) | Shared random projections |
| Parameter-Efficient Transfer Learning for NLP | Houlsby et al. (Google), 2019 | [arXiv:1902.00751](https://arxiv.org/abs/1902.00751) | Bottleneck adapters |
| Prefix-Tuning / The Power of Scale for Parameter-Efficient Prompt Tuning | Li & Liang, 2021; Lester et al., 2021 | [arXiv:2101.00190](https://arxiv.org/abs/2101.00190), [arXiv:2104.08691](https://arxiv.org/abs/2104.08691) | Virtual-token methods |
| Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning ((IA)³) | Liu et al., 2022 | [arXiv:2205.05638](https://arxiv.org/abs/2205.05638) | Scaling-vector adaptation |
| S-LoRA: Serving Thousands of Concurrent LoRA Adapters | Sheng et al., 2023 | [arXiv:2311.03285](https://arxiv.org/abs/2311.03285) | Multi-adapter serving |
| PEFT documentation | Hugging Face | [huggingface.co](https://huggingface.co/docs/peft) | `LoraConfig` options |

---

**Next:** [Chapter 29 — Preference Optimization](29_preference_optimization.md) — learning from which of two answers is better.

[← Back to Contents](./README.md)
