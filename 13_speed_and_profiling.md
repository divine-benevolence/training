---
title: "Speed: Profiling, Compiling, MFU"
description: "How fast training should be and why it is not: counting FLOPs (6N per token plus attention), model FLOPs utilisation, the roofline and arithmetic intensity, profiling with torch.profiler and Nsight, host synchronisation and launch overhead, torch.compile and its graph breaks, CUDA graphs, FlashAttention's online softmax, fused optimizers and tensor-core-friendly shapes."
related:
  - { id: chips-roofline, why: "The roofline model and the hardware numbers behind it." }
  - { id: mo-compile, why: "Compilers and kernels in depth." }
  - { id: mo-attention, why: "FlashAttention and attention kernels." }
---

[← Back to Contents](./README.md)

# Speed: Profiling, Compiling, MFU

> **The one-sentence version:** Training a transformer costs about 6 FLOPs per parameter per token, so you can compute how fast a run *should* go; the ratio of what you get to what the hardware could do — model FLOPs utilisation, typically 35–55 % for large runs — is lost to memory-bound operations, kernel-launch overhead, host synchronisation and communication, and the profiler tells you which.

Speed is cost. A run at 30 % MFU costs twice as much as the same run at 60 %. This chapter is about knowing the target, measuring the gap and closing it on one GPU; communication overlap across GPUs is the subject of Part III.

## Counting FLOPs: 6N per token

A linear layer with weight matrix $W$ ($k \times n$) applied to $m$ tokens costs $2mkn$ FLOPs forward (a multiply and an add per weight per token). The backward pass needs two matrix products of the same size — one for the gradient with respect to the input, one for the gradient with respect to the weight — so it costs twice the forward. Summed over all weight matrices, training costs $2N + 4N = 6N$ FLOPs per token, where $N$ counts parameters in matrices. Attention adds the score and value products, which depend on the sequence length rather than on parameters: $12 \cdot L \cdot h \cdot s$ per token for forward plus backward (PaLM, Appendix B). PyTorch can count FLOPs for you:

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
torch.manual_seed(0)

class Block(nn.Module):
    def __init__(self, h, heads):
        super().__init__(); self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.qkv, self.o = nn.Linear(h, 3 * h, bias=False), nn.Linear(h, h, bias=False)
        self.up, self.down = nn.Linear(h, 4 * h, bias=False), nn.Linear(4 * h, h, bias=False)
    def forward(self, x):
        b, t, h = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, h // self.heads).transpose(1, 3).unbind(2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, h))
        return x + self.down(F.gelu(self.up(self.n2(x))))

b, s, h, L = 2, 512, 256, 4
model = nn.Sequential(*[Block(h, 4) for _ in range(L)])
N = sum(p.numel() for p in model.parameters() if p.ndim == 2)          # parameters in weight matrices
tokens = b * s
with FlopCounterMode(display=False) as counter:
    model(torch.randn(b, s, h)).sum().backward()
by_op = {str(k): v for k, v in counter.get_flop_counts()["Global"].items()}
attn = sum(v for k, v in by_op.items() if "attention" in k)
print(f"matrix multiplies : {by_op['aten.mm']:>14,}   6·N·tokens = {6 * N * tokens:>14,}")
print(f"attention         : {attn:>14,}   12·L·h·s·tokens = {12 * L * h * s * tokens:>14,}")
```

```text
matrix multiplies : 19,327,352,832   6·N·tokens = 19,327,352,832
attention         :  7,516,192,768   12·L·h·s·tokens =  6,442,450,944
```

The matrix multiplies match $6N$ per token exactly. The attention count is higher than the formula because FlashAttention's backward *recomputes* the score matrix (Chapter 12) — five products instead of four. By convention, MFU counts only the "useful" FLOPs of the formula, so recomputation (in attention or from activation checkpointing) lowers MFU even though the GPU is busy. **Hardware FLOPs utilisation** (HFU) counts everything executed. Conventions also differ on whether causal masking halves the attention FLOPs; state which you use.

## Model FLOPs utilisation

$$\text{MFU} = \frac{\text{tokens per second} \times \text{FLOPs per token}}{\text{number of GPUs} \times \text{peak FLOP/s}}$$

The peak is the dense tensor-core number for the precision you train in — 989 TFLOP/s for BF16 on an H100 SXM. Reported values for large runs:

| Run | Hardware | MFU |
|---|---|---|
| PaLM 540B (2022) | 6,144 TPU v4 | 46.2 % (57.8 % HFU) |
| MegaScale, 175B (2024) | 12,288 GPUs | 55.2 % |
| Llama 3 405B (2024) | 8,192–16,384 H100 | 38–43 % (BF16) |

For a single GPU and a mid-sized model, 40–60 % is a reasonable target; under 30 % means something is wrong. The lab turns a measured throughput into MFU, and a token budget into days of training.

<div class="lab" data-lab="mfu"></div>

## The roofline: compute-bound or memory-bound?

An operation is limited either by arithmetic or by moving bytes to and from HBM. Its **arithmetic intensity** — FLOPs per byte moved — decides which. The H100's ridge point is the ratio of its peak compute to its memory bandwidth; operations below it are memory-bound:

```python
peak, bw = 989e12, 3.35e12                                  # H100 SXM: BF16 dense FLOP/s, HBM bytes/s
print(f"ridge point: {peak / bw:.0f} FLOP per byte")
for name, m, k, n in [("1 token × (4096×4096) weight", 1, 4096, 4096),
                      ("16 tokens × (4096×4096)", 16, 4096, 4096),
                      ("8,192 tokens × (4096×4096)", 8192, 4096, 4096),
                      ("8,192 tokens × (4096×14336)", 8192, 4096, 14336)]:
    flops, nbytes = 2 * m * k * n, 2 * (m * k + k * n + m * n)          # BF16 inputs and output
    ai = flops / nbytes
    print(f"matmul {name:28s}: {ai:7.1f} FLOP/B -> at most {min(peak, ai * bw) / 1e12:4.0f} TFLOP/s")
e = 8192 * 4096                                             # GELU: ~8 FLOPs per element, read 2 B + write 2 B
print(f"GELU on 8,192 × 4,096 values        : {8 * e / (4 * e):7.1f} FLOP/B -> at most {min(peak, 2 * bw) / 1e12:4.0f} TFLOP/s")
```

```text
ridge point: 295 FLOP per byte
matmul 1 token × (4096×4096) weight:     1.0 FLOP/B -> at most    3 TFLOP/s
matmul 16 tokens × (4096×4096)     :    15.9 FLOP/B -> at most   53 TFLOP/s
matmul 8,192 tokens × (4096×4096)  :  1638.4 FLOP/B -> at most  989 TFLOP/s
matmul 8,192 tokens × (4096×14336) :  2293.8 FLOP/B -> at most  989 TFLOP/s
GELU on 8,192 × 4,096 values        :     2.0 FLOP/B -> at most    7 TFLOP/s
```

Training-sized matrix multiplications are far into the compute-bound region; everything elementwise — activations, norms, residual adds, dropout, the optimizer update — is deeply memory-bound and runs at a few TFLOP/s. They contribute few FLOPs but can take a large share of the time, because each one reads and writes whole tensors. **Fusion** — doing several elementwise steps in one kernel that reads the input once and writes the output once — is the cure, and what compilers do best.

## Profile before optimising

`torch.profiler` records CPU operations, CUDA kernels and memory, and exports a trace you can open in Perfetto or Chrome's trace viewer:

```python
# no-run: needs a CUDA GPU
from torch.profiler import profile, schedule, ProfilerActivity, tensorboard_trace_handler
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=5, warmup=2, active=3),          # skip start-up, record 3 steps
             on_trace_ready=tensorboard_trace_handler("./prof"),
             record_shapes=True, profile_memory=True, with_stack=True) as prof:
    for step, batch in zip(range(10), loader):
        train_step(batch)
        prof.step()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
```

What to look for in the trace:

- **Gaps on the GPU stream** — the GPU waiting for the CPU. Causes: the data loader (Chapter 10), a host synchronisation, or Python overhead launching many small kernels.
- **Host synchronisations.** `.item()`, `print(tensor)`, `.cpu()`, `torch.cuda.synchronize()`, and data-dependent shapes (`torch.nonzero`, boolean-mask indexing) all make the CPU wait until the GPU catches up, so it cannot queue the next kernels ahead of time. Keep them out of the step; `torch.cuda.set_sync_debug_mode("warn")` reports them.
- **Many tiny kernels** — launch overhead (several microseconds each) dominates when kernels run for only a few microseconds. Fuse them (compile) or replay them as a CUDA graph.
- **Long elementwise or normalisation kernels** — memory-bound work worth fusing.
- **Communication kernels** (NCCL) that do not overlap compute — Part III.

NVIDIA Nsight Systems gives the same timeline with more hardware detail (and for every process on the node); Nsight Compute analyses a single kernel against the roofline.

## torch.compile

`torch.compile(model)` captures the Python forward pass as a graph (TorchDynamo, by intercepting Python bytecode), derives the backward graph ahead of time (AOTAutograd), and generates fused kernels (TorchInductor, emitting Triton for GPUs). Matmuls still go to cuBLAS or generated templates; the gains come from fusing the memory-bound operations around them and removing Python overhead. Typical speed-ups for training are 1.3–2×.

{% include tech.html id="torch-compile" %}

Practical rules:

- **Graph breaks** split the graph wherever Dynamo meets something it cannot trace — a `.item()`, printing, unsupported Python, a data-dependent branch. Each break costs fusion opportunities and adds overhead. Run with `TORCH_LOGS="graph_breaks"` to list them, and fix the hot ones.
- **Recompilation**: a new input shape triggers a recompile; after a second shape, Dynamo marks the dimension dynamic. Pad to fixed shapes (sequence packing, `drop_last=True`), or mark dynamic dimensions explicitly with `torch._dynamo.mark_dynamic`.
- **Modes**: the default; `"reduce-overhead"` adds CUDA graphs; `"max-autotune"` also benchmarks kernel variants (long compile, best speed).
- **Regional compilation**: compiling each repeated transformer block (`block.compile()`) rather than the whole model gives nearly the same speed with a much shorter compile time, because identical blocks reuse one compiled artefact.
- Compile time is paid at start-up (and again on every restart); cache it (`TORCHINDUCTOR_CACHE_DIR`, mega-cache) for large jobs.

## CUDA graphs

A CUDA graph records a sequence of kernel launches once and replays the whole sequence with a single launch, removing per-kernel CPU overhead. The price is rigidity: the same shapes, the same memory addresses (inputs are copied into static buffers), no host synchronisation inside. It matters most when the GPU is fast and the kernels are small — small models, small per-GPU batches, and the many small kernels of MoE routing and optimizer steps.

{% include tech.html id="cuda-graphs" %}

## FlashAttention

Standard attention computes the $s \times s$ score matrix, writes it to HBM, reads it back for the softmax, writes the probabilities, and reads them again to multiply by $V$ — memory traffic quadratic in sequence length. FlashAttention (Dao et al., 2022) tiles the computation so that blocks of $Q$, $K$ and $V$ live in on-chip SRAM, and uses an **online softmax**: it keeps a running maximum and a running sum per query, and rescales what it has accumulated whenever a later block raises the maximum. The result is exact, not an approximation:

```python
import torch
torch.manual_seed(0)
s, d, blk = 1024, 64, 128
q, k, v = torch.randn(3, s, d, dtype=torch.float64).unbind(0)
reference = torch.softmax(q @ k.T / d ** 0.5, -1) @ v

m = torch.full((s, 1), float("-inf"), dtype=torch.float64)   # running max of scores, per query
l = torch.zeros(s, 1, dtype=torch.float64)                   # running sum of exp(score - max)
o = torch.zeros(s, d, dtype=torch.float64)                   # running (unnormalised) output
for j in range(0, s, blk):                                   # stream over key/value blocks
    S = q @ k[j:j + blk].T / d ** 0.5                        # s × blk scores: never s × s
    m_new = torch.maximum(m, S.max(-1, keepdim=True).values)
    p = torch.exp(S - m_new)
    correction = torch.exp(m - m_new)                        # rescale earlier blocks to the new max
    l = l * correction + p.sum(-1, keepdim=True)
    o = o * correction + p @ v[j:j + blk]
    m = m_new
print(f"max |difference| from full attention: {(o / l - reference).abs().max().item():.1e}")
print(f"score values held at once: {s * blk:,} instead of {s * s:,}")
```

```text
max |difference| from full attention: 4.3e-16
score values held at once: 131,072 instead of 1,048,576
```

The backward pass recomputes the scores block by block from $Q$, $K$ and the saved per-row log-sum-exp instead of storing them. FlashAttention-2 improved the work partitioning; FlashAttention-3 uses Hopper's asynchronous tensor-core instructions and FP8; newer versions target Blackwell. In PyTorch, `F.scaled_dot_product_attention` dispatches to a flash or memory-efficient kernel automatically; variable-length and document-masked attention for packed sequences use FlexAttention or the `flash_attn` varlen functions (Chapter 24).

{% include tech.html id="flash-attn" %}

## Small things that add up

- **Fused optimizers.** `torch.optim.AdamW(..., fused=True)` (or `foreach=True`, the default on CUDA) updates all parameters in a few kernels instead of several per tensor.
- **Tensor-core-friendly shapes.** Dimensions that are multiples of 64 or 128 (hidden sizes, head dimensions, vocabulary, batch × sequence) avoid padded tiles and slow kernel paths. Padding GPT-2's vocabulary from 50,257 to 50,304 (a multiple of 128) is a well-known free speed-up.
- **Avoid needless copies**: `.contiguous()` after a transpose, dtype conversions inside the loop, CPU tensors created every step.
- **`cudnn.benchmark = True`** for CNNs with fixed input shapes.
- **Warm up before timing**, and synchronise before reading a timer — CUDA calls return before the work is done.

## Key Takeaways

- Training costs 6N FLOPs per token plus 12·L·h·s for attention; knowing this gives the speed a run should reach.
- MFU = achieved model FLOPs / peak; 40–55 % is good at scale. Recomputation lowers MFU but not HFU.
- Matmuls at training sizes are compute-bound; everything elementwise is memory-bound — fuse it.
- Profile first: look for GPU idle gaps, host syncs, tiny kernels and unoverlapped communication.
- `torch.compile` fuses and removes overhead; watch graph breaks and recompiles; compile per block to save start-up time. CUDA graphs remove launch overhead for small kernels.
- FlashAttention computes exact attention with an online softmax in tiles, removing the s² memory traffic.

## Check Yourself

<details class="check"><summary>A 7B model trains at 3,000 tokens/s per H100 with sequence length 4,096 (L = 32, h = 4,096). Roughly what is its MFU?</summary><p>FLOPs per token ≈ 6 × 7e9 + 12 × 32 × 4096 × 4096 ≈ 4.2e10 + 6.4e9 ≈ 4.8e10. Achieved ≈ 3,000 × 4.8e10 = 1.45e14 FLOP/s = 145 TFLOP/s, so MFU ≈ 145 / 989 ≈ 15 % — low; profile it.</p></details>

<details class="check"><summary>Why does fusing LayerNorm, GELU and the residual add into one kernel speed things up although it does not reduce FLOPs?</summary><p>Each of those operations is memory-bound: its time is the time to read and write the tensor. Separately they read and write the activations three times; fused, once. The FLOPs were never the bottleneck.</p></details>

<details class="check"><summary>Your profiler trace shows the GPU idle for 20 ms at the end of every step, and the CPU stack shows `tensor.item()` in the logging code. What is happening and how do you fix it?</summary><p>`.item()` blocks the CPU until the GPU finishes all queued work, so the CPU cannot queue the next step's kernels in advance and the GPU idles while the CPU catches up. Log less often, accumulate metrics on the GPU and read them every N steps, or move the read after the next step has been queued.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| PaLM: Scaling Language Modeling with Pathways | Chowdhery et al. (Google), 2022 | [arXiv:2204.02311](https://arxiv.org/abs/2204.02311) | MFU definition, 6N + 12·L·h·s, 46.2 % MFU |
| Scaling Laws for Neural Language Models | Kaplan et al. (OpenAI), 2020 | [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | C ≈ 6ND |
| MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs | Jiang et al. (ByteDance), 2024 | [arXiv:2402.15627](https://arxiv.org/abs/2402.15627) | 55.2 % MFU at 12,288 GPUs |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | 38–43 % MFU on 16K H100s |
| Roofline: An Insightful Visual Performance Model | Williams, Waterman & Patterson, 2009 | [ACM](https://dl.acm.org/doi/10.1145/1498765.1498785) | Arithmetic intensity and ridge point |
| FlashAttention | Dao et al., 2022 | [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) | Tiling and online softmax |
| FlashAttention-2 | Dao, 2023 | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Better work partitioning |
| FlashAttention-3 | Shah et al., 2024 | [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | Hopper asynchrony and FP8 |
| Online normalizer calculation for softmax | Milakov & Gimelshein, 2018 | [arXiv:1805.02867](https://arxiv.org/abs/1805.02867) | The online softmax |
| PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation | Ansel et al., 2024 | [ACM](https://dl.acm.org/doi/10.1145/3620665.3640366) | TorchDynamo and TorchInductor |
| PyTorch profiler | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/profiler.html) | Profiling API |

---

**Next:** [Chapter 14 — Debugging a Training Run](14_debugging_training.md) — what to do when the loss does not go down, or goes up.

[← Back to Contents](./README.md)
