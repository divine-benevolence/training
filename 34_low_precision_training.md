---
title: "Low-Precision Training: FP8 & FP4"
description: "Training with 8- and 4-bit matmuls: which GEMMs run in FP8 and which tensors stay in BF16, E4M3 versus E5M2, delayed, current and block scaling, DeepSeek-V3's fine-grained recipe, MXFP8 on Blackwell, why FP4 needs 16-element blocks (measured here), NVFP4 pre-training with Hadamard transforms and stochastic rounding (shown here to rescue tiny updates), late-training FP8 divergence, BitNet, and how to validate a low-precision run."
related:
  - { id: q-fp8, why: "FP8 and FP4 formats and their scaling, from the quantization side." }
  - { id: lm-dtypes, why: "FP32 to FP4 from the LLM side." }
  - { id: chips-fmt, why: "Floating point from the silicon side." }
  - { id: mo-formats, why: "Every number format from INT4 to posits." }
---

[← Back to Contents](./README.md)

# Low-Precision Training: FP8 & FP4

> **The one-sentence version:** Each halving of operand width doubles tensor-core throughput and halves memory traffic, so modern pre-training runs its large matmuls in FP8 — and now FP4 — while keeping master weights, optimizer states, reductions and sensitive layers in higher precision; what makes it work is scaling: a scale factor per tensor for FP8 on Hopper, per small block for MXFP8 and NVFP4 on Blackwell, chosen so that values neither overflow nor vanish.

Chapter 11 moved training from FP32 to BF16 with a master copy in FP32. This chapter goes two and four times further. Unlike QAT (Chapter 32), the goal here is not a cheaper model at inference but a cheaper *training run*: the low-precision values are in the forward and backward computation of every step.

## What runs in low precision

A linear layer y = xWᵀ costs three GEMMs per step: **fprop** (x·Wᵀ), **dgrad** (∂L/∂y·W, the gradient flowing to the previous layer) and **wgrad** (∂L/∂yᵀ·x, the weight gradient). Low-precision training casts the inputs of these GEMMs to FP8 or FP4 and accumulates in FP32 inside the tensor core; the output is written in BF16. Everything else stays where it was:

| Low precision (FP8 / FP4 inputs) | BF16 / FP32 |
|---|---|
| The GEMMs of attention projections and MLPs (and MoE experts) | Embeddings and the LM head |
| Optionally: FSDP all-gathers of weights, saved activations, MoE all-to-all dispatch | Norms, softmax, attention's core (usually), residual stream, router |
| | Master weights and optimizer states (FP32), gradient reductions |

Because the GEMMs are only part of the step, end-to-end gains are below the 2× peak ratio: the PyTorch team reported up to 1.5× throughput for float8 with FSDP2 on large Llama models, mostly from compute and partly from FP8 all-gathers; smaller models gain less.

## FP8: two formats and a scale

FP8 comes in two flavours (Micikevicius et al., 2022): **E4M3** (4 exponent bits, 3 mantissa bits, max 448) for weights and activations, and **E5M2** (max 57,344, two mantissa bits) for gradients, which span a wider range — the "hybrid" recipe. Even E5M2 cannot hold an unscaled tensor, so every tensor gets a scale factor s chosen so that amax/s lands near the format's maximum:

- **Delayed scaling** (Transformer Engine on Hopper): s comes from the maximum |x| seen over a window of recent steps. Cheap — no extra pass over the data — but a sudden spike overflows.
- **Current (just-in-time) scaling**: compute this step's amax first, then cast. Safer; costs an extra reduction per tensor.
- **Finer granularity**: one scale per row (per token for activations, per output channel for weights), per tile or per block, so one outlier no longer sets the scale for everything.

{% include tech.html id="fp8-train" %}

**DeepSeek-V3** (2024) trained a 671 B MoE in FP8 with fine-grained scaling: 1×128 tiles for activations, 128×128 blocks for weights, E4M3 for all tensors including gradients, and partial sums promoted to FP32 every 128 elements of the inner dimension (Hopper's FP8 tensor cores accumulate with limited precision). The relative loss error against BF16 stayed below 0.25 %. **MXFP8** (the Open Compute Project's microscaling format) makes block scaling native on Blackwell: 32-element blocks with a power-of-two E8M0 scale; NVIDIA's study found it matched BF16 in pre-training when the scale is rounded up (so no element saturates) and E4M3 is used for all tensors.

{% include tech.html id="fp8-block" %}

{% include recipe.html id="fp8-te" %}

## FP4 needs small blocks

FP4 E2M1 has eight magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6. With so few levels, range — not precision — is the problem: any value below 1/24 of its block's maximum rounds to zero. An activation matrix with three outlier channels 100× larger than the rest shows the difference between eight and four bits:

```python
import torch
torch.manual_seed(0)
# An activation matrix (tokens x channels) with a few outlier channels, as in real transformers
X = torch.randn(256, 1024)
X[:, torch.tensor([7, 300, 801])] *= 100
E4M3_MAX, E2M1_MAX = 448.0, 6.0
FP4_GRID = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])          # E2M1 magnitudes

def to_fp8(x):  return x.to(torch.float8_e4m3fn).float()        # round to nearest E4M3
def to_fp4(x):  # round to nearest E2M1 value, keep the sign
    idx = (x.abs().unsqueeze(-1) - FP4_GRID).abs().argmin(-1)
    return FP4_GRID[idx] * x.sign()

def quant(X, block, fmt, scale_kind):
    """Scale each block (rows x cols) so its max hits the format's max, round, scale back."""
    r, c = block
    Xb = X.reshape(X.shape[0] // r, r, X.shape[1] // c, c)
    amax = Xb.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12)
    fmax, cast = (E4M3_MAX, to_fp8) if fmt == "e4m3" else (E2M1_MAX, to_fp4)
    s = amax / fmax
    if scale_kind == "pow2":  s = 2.0 ** torch.ceil(torch.log2(s))       # MX: E8M0 scale, rounded up
    if scale_kind == "e4m3":  s = to_fp8(s * 448 / s.max()) * s.max() / 448   # NVFP4: FP8 block scale under a per-tensor FP32 scale
    return (cast(Xb / s) * s).reshape(X.shape)

normal = torch.ones(1024, dtype=torch.bool); normal[torch.tensor([7, 300, 801])] = False
def sqnr(Q, cols):
    return 10 * torch.log10(X[:, cols].pow(2).sum() / (X - Q)[:, cols].pow(2).sum()).item()
schemes = [
    ("FP8 E4M3, per tensor",            (256, 1024), "e4m3", "fp32"),
    ("FP8 E4M3, per row (token)",       (1, 1024),   "e4m3", "fp32"),
    ("FP8 E4M3, 1x128 tiles (DeepSeek)", (1, 128),   "e4m3", "fp32"),
    ("MXFP8, 1x32 blocks, 2^k scale",   (1, 32),     "e4m3", "pow2"),
    ("FP4 E2M1, per row",               (1, 1024),   "e2m1", "fp32"),
    ("MXFP4, 1x32 blocks, 2^k scale",   (1, 32),     "e2m1", "pow2"),
    ("NVFP4, 1x16 blocks, E4M3 scale",  (1, 16),     "e2m1", "e4m3"),
]
print(f"{'1021 ordinary channels:':<34} {'SQNR':>9} {'flushed to zero':>18}")
for name, block, fmt, sk in schemes:
    Q = quant(X, block, fmt, sk)
    zeros = (Q[:, normal] == 0).float().mean()
    print(f"{name:<34} {sqnr(Q, normal):6.1f} dB {zeros:18.0%}")
```

```text
1021 ordinary channels:                 SQNR    flushed to zero
FP8 E4M3, per tensor                 31.5 dB                 0%
FP8 E4M3, per row (token)            31.5 dB                 0%
FP8 E4M3, 1x128 tiles (DeepSeek)     31.7 dB                 0%
MXFP8, 1x32 blocks, 2^k scale        31.5 dB                 0%
FP4 E2M1, per row                     0.2 dB                98%
MXFP4, 1x32 blocks, 2^k scale        10.7 dB                18%
NVFP4, 1x16 blocks, E4M3 scale       13.9 dB                10%
```

FP8's four exponent bits (E4M3 spans about 2⁻⁹ to 448, some eighteen powers of two) absorb the outliers whatever the granularity: the ordinary channels keep about 31 dB under every scheme. FP4 has almost no dynamic range: scaled per row, the outliers set the scale and 98 % of the ordinary values vanish. Small blocks fix that — most blocks contain no outlier and get their own scale — and **NVFP4** beats MXFP4 twice over: its 16-element blocks are smaller than MX's 32, and its block scales are E4M3 numbers (under one FP32 scale per tensor) rather than powers of two, so each block's maximum lands near 6 instead of anywhere between 3 and 6. Try other outlier sizes and granularities in the lab:

<div class="lab" data-lab="fp8"></div>

## NVFP4 pre-training

NVIDIA (2025) pre-trained a 12 B hybrid Mamba-Transformer on 10 T tokens with NVFP4 GEMMs and reached accuracy close to an FP8 baseline (MMLU-Pro 62.58 % versus 62.62 %). The recipe has four parts, each addressing a failure of naive FP4:

1. **Random Hadamard transforms** on the inputs of the wgrad GEMM: multiplying by a random orthogonal (Hadamard) matrix spreads outliers across a block, so its scale is set by typical values; the transform cancels in the product.
2. **Two-dimensional 16×16 block scaling for weights**, so that the quantized weight used in fprop and its transpose used in dgrad are the same tensor — with 1×16 blocks the forward and backward passes would see different weights.
3. **Stochastic rounding for gradients**, so that rounding error averages to zero instead of biasing small gradients toward zero.
4. **A few layers kept in higher precision** — roughly the first and last blocks — and the option of switching to higher precision for the final part of training.

{% include tech.html id="nvfp4-train" %}

Nemotron 3 Super's 25 T-token pre-training then ran its linear layers in NVFP4:

{% include recipe.html id="nemotron3-nvfp4" %}

## Stochastic rounding

Round-to-nearest is biased for small increments: if an update is less than half the spacing between representable numbers, it is rounded away every time, however many times it is applied. Stochastic rounding rounds up with probability equal to the fractional distance, so the expected result is exact:

```python
import torch
torch.manual_seed(0)
def bf16_stochastic(x):
    """Round FP32 to BF16 stochastically: add random low bits, then truncate (BF16 = the top 16 bits of FP32)."""
    bits = x.view(torch.int32)
    noise = torch.randint(0, 1 << 16, x.shape, dtype=torch.int32)
    return ((bits + noise) & -65536).view(torch.float32)            # -65536 == 0xFFFF0000

n, update = 10_000, 1e-4                                            # 10,000 steps, each adding 1e-4 to a weight of 1.0
w32 = torch.ones(1000)
w_rn = torch.ones(1000, dtype=torch.bfloat16)
w_sr = torch.ones(1000)                                             # values kept exactly on the BF16 grid
for _ in range(n):
    w32 += update
    w_rn += update                                                  # BF16 round-to-nearest
    w_sr = bf16_stochastic(w_sr + update)
print(f"exact answer            {1 + n * update:.4f}")
print(f"FP32                    {w32.mean():.4f}")
print(f"BF16, round to nearest  {w_rn.float().mean():.4f}   (spacing of BF16 near 1.0: {2**-7:.4f})")
print(f"BF16, stochastic        {w_sr.mean():.4f} ± {w_sr.std():.4f} across 1000 weights")
```

```text
exact answer            2.0000
FP32                    2.0002
BF16, round to nearest  1.0000   (spacing of BF16 near 1.0: 0.0078)
BF16, stochastic        1.9950 ± 0.0909 across 1000 weights
```

Ten thousand updates of 1e-4 should double the weight. In BF16 with round-to-nearest, each update is less than half of BF16's spacing near 1.0 (0.0078), so the weight never moves. With stochastic rounding, the average over 1,000 weights lands within 0.3 % of the exact answer, each weight carrying some noise. This is why FP32 master weights exist (Chapter 11), and why stochastic rounding is required for FP4 gradients and lets some systems keep BF16 weights without an FP32 copy.

{% include tech.html id="stochastic-rounding" %}

## When low precision goes wrong — late

Problems with FP8 often appear only after hundreds of billions of tokens, long after a short A/B test has passed. Fishman et al. (2024) traced one such divergence to SwiGLU: as training progresses, weight alignment in the gated MLP produces activation outliers that grow until FP8 overflows, and they fixed it with a per-channel rescaled "Smooth-SwiGLU". The practical defences:

- **A/B test at meaningful length** — a BF16 reference run long enough to see the loss curves separate (losses within about 0.5 % is a common acceptance bar), and downstream evaluations on both.
- **Monitor amax histories, overflow and underflow counts** per layer; delayed scaling hides growing outliers until they saturate.
- **Keep an escape hatch**: the ability to resume a checkpoint in BF16 or MXFP8 if a late-stage instability appears, and to finish the decay phase in higher precision.

## Ternary training: BitNet b1.58

At the extreme, BitNet b1.58 (Ma et al., 2024) trains transformers from scratch with weights in {−1, 0, +1} — scaled by their absolute mean — and 8-bit activations, using full-precision latent weights and the STE: QAT from step zero. Microsoft's BitNet b1.58 2B4T, trained on 4 T tokens, is competitive with full-precision models of its size while needing no multiplications in its matmuls at inference. Training itself is no cheaper — the latent weights are full-precision — but the resulting models are tiny and fast on CPUs with bitnet.cpp.

{% include tech.html id="bitnet" %}

## Running it

- **Transformer Engine** (NVIDIA): `te.Linear`, `te.LayerNormMLP` and friends inside `with te.fp8_autocast(enabled=True, fp8_recipe=...)`, with recipes `DelayedScaling`, `Float8CurrentScaling`, `MXFP8BlockScaling` and `NVFP4BlockScaling`; used by Megatron-Core (`--fp8-format hybrid`, `--fp8-recipe`) and NeMo.
- **torchao float8**: `convert_to_float8_training(model)` swaps `nn.Linear` for float8 linears with tensorwise or rowwise scaling, composes with FSDP2 (including FP8 all-gathers) and `torch.compile`; torchtitan exposes it as a flag. torchao's MX support covers MXFP8 on Blackwell.
- **DeepGEMM** (DeepSeek): fine-grained FP8 GEMMs for dense and MoE layers.

Before relying on it: confirm the GPU has the format natively (FP8 needs Hopper or Ada or later; MXFP8 and NVFP4 need Blackwell), profile to see that GEMMs dominate your step (Chapter 13) — if they do not, FP8 will not help much — and run the A/B comparison above.

## Key Takeaways

- Low-precision training runs the three GEMMs of each linear layer (fprop, dgrad, wgrad) with FP8 or FP4 inputs and FP32 accumulation; weights, optimizer states, reductions, embeddings, head, norms and softmax stay in BF16/FP32.
- FP8 uses E4M3 for activations and weights and E5M2 (or E4M3 with fine scaling) for gradients, with per-tensor delayed or current scaling on Hopper and 32-element MXFP8 blocks on Blackwell.
- FP4 has almost no dynamic range, so it needs small blocks: NVFP4 uses 16-element blocks with E4M3 scales under a per-tensor FP32 scale.
- NVFP4 pre-training adds Hadamard transforms for wgrad, 2-D weight blocks, stochastic rounding for gradients and a few high-precision layers, and matched FP8 on a 12 B model over 10 T tokens.
- Stochastic rounding keeps tiny updates from being rounded away.
- Low-precision failures can appear late; validate against a BF16 run at meaningful length and monitor amax and overflow statistics.

## Check Yourself

<details class="check"><summary>Why are gradients traditionally cast to E5M2 rather than E4M3?</summary><p>Gradients span a much wider dynamic range than weights and activations (some tiny, some large, changing over training), and with a single per-tensor scale the extra exponent bit of E5M2 is needed to cover that range without underflow or overflow. With fine-grained (block) scaling each block's range is narrow, so E4M3's extra mantissa bit becomes the better trade, which is what DeepSeek-V3 and MXFP8 recipes use.</p></details>

<details class="check"><summary>In NVFP4 training, why are weights quantized in 16×16 blocks rather than 1×16 like activations?</summary><p>The weight matrix is used as W in the forward GEMM and as Wᵀ in the dgrad GEMM, and the quantization blocks run along the inner (reduction) dimension of each. With 1×16 blocks, W and Wᵀ would be blocked along different axes and quantized differently, so the backward pass would differentiate a different function from the one computed forward. A 16×16 block is the same block in both orientations, so both GEMMs use identical quantized weights.</p></details>

<details class="check"><summary>An FP8 run matched BF16 for the first 100 B tokens and diverged at 300 B. What would you check?</summary><p>Growing activation outliers that eventually overflow FP8 (per-layer amax histories, overflow counts), especially in gated MLPs (the SwiGLU outlier mechanism) and in layers whose scales were set by delayed scaling. Remedies: current or finer-grained scaling, keeping the offending layers in BF16, Smooth-SwiGLU-style rescaling, or resuming from a checkpoint before the divergence in higher precision.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| FP8 Formats for Deep Learning | Micikevicius et al. (NVIDIA, Arm, Intel), 2022 | [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) | E4M3 / E5M2, scaling, training results |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Fine-grained FP8, accumulation promotion, loss error < 0.25 % |
| Recipes for Pre-training LLMs with MXFP8 | Mishra et al. (NVIDIA), 2025 | [arXiv:2506.08027](https://arxiv.org/abs/2506.08027) | MXFP8 recipe, rounding scales up |
| OCP Microscaling Formats (MX) Specification v1.0 | Open Compute Project, 2023 | [opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | MXFP8, MXFP4, E8M0 block scales |
| Pretraining Large Language Models with NVFP4 | NVIDIA, 2025 | [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) | The NVFP4 recipe, 12 B / 10 T result |
| Scaling FP8 Training to Trillion-Token LLMs | Fishman et al. (Intel), 2024 | [arXiv:2409.12517](https://arxiv.org/abs/2409.12517) | Late divergence from SwiGLU outliers, Smooth-SwiGLU |
| Deep Learning with Limited Numerical Precision | Gupta et al. (IBM), 2015 | [arXiv:1502.02551](https://arxiv.org/abs/1502.02551) | Stochastic rounding |
| The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | Ma et al. (Microsoft), 2024 | [arXiv:2402.17764](https://arxiv.org/abs/2402.17764) | Ternary training |
| BitNet b1.58 2B4T Technical Report | Ma et al. (Microsoft), 2025 | [arXiv:2504.12285](https://arxiv.org/abs/2504.12285) | An open ternary model trained on 4 T tokens |
| Supercharging Training using float8 and FSDP2 | PyTorch & IBM, 2024 | [pytorch.org](https://pytorch.org/blog/training-using-float8-fsdp2/) | Up to 1.5× end-to-end speed-up |
| Transformer Engine documentation | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/index.html) | FP8, MXFP8 and NVFP4 recipes |
| Nemotron 3 Super pre-training recipe | NVIDIA, 2026 | [docs.nvidia.com](https://docs.nvidia.com/nemotron/0.1.0/nemotron/super3/pretrain.html) | NVFP4 at 25 T tokens |

---

**Next:** [Chapter 35 — Sparsity- & Pruning-Aware Training](35_sparsity_and_pruning_aware_training.md) — training networks that are mostly zeros.

[← Back to Contents](./README.md)
