---
title: "Memory: Where the Bytes Go"
description: "An accounting of GPU memory during training: 16 bytes per parameter of model state under mixed-precision AdamW, activations measured tensor by tensor and the 34·s·b·h rule, the logits of large vocabularies, activation checkpointing (full and selective), gradient accumulation, 8-bit and factored optimizers, CPU offload, and the CUDA caching allocator — with a calculator for real model shapes."
related:
  - { id: chips-memory, why: "HBM capacity and bandwidth, generation by generation." }
  - { id: mo-memory, why: "Memory at inference time: KV cache and weights." }
  - { id: lm-architecture, why: "The transformer shapes that set activation size." }
---

[← Back to Contents](./README.md)

# Memory: Where the Bytes Go

> **The one-sentence version:** Mixed-precision AdamW needs 16 bytes per parameter before a single activation is stored, activations add about 34·s·b·h bytes per transformer layer and grow with batch and sequence length, and the main levers — checkpointing, accumulation, smaller optimizer states, offload and (in Part III) sharding — each trade memory for compute, communication or accuracy.

"CUDA out of memory" is the most common error in training. Fixing it well means knowing which of four buckets is full: model states (weights, gradients, optimizer moments), activations saved for the backward pass, temporary buffers (logits, workspace for kernels, communication buffers), and memory the allocator holds but cannot use (fragmentation).

## Model states: 16 bytes per parameter

<figure class="plate" data-plate="memstack"><div class="fig"></div><figcaption><span class="fg-no">Plate 12.1</span>Model-state bytes per parameter in mixed-precision AdamW training, as counted in the ZeRO paper. With FP32 parameters and autocast (PyTorch AMP) the split is different — 4 B weights, 4 B gradients, 8 B moments — but the total is the same 16 bytes.</figcaption></figure>

The total is independent of how you split it: a working copy of the weights and of the gradients (2 + 2 bytes in BF16), plus the optimizer's FP32 master weights and two Adam moments (4 + 4 + 4). An 8-billion-parameter model therefore needs 128 GB for model states alone — more than an 80 GB H100 has — before any activation. Inference needs only the 2-byte weights. This 8× gap between inference and training memory is why a model you can run on one GPU may need four or more to fine-tune.

| Optimizer | Bytes per parameter (with BF16 weights and grads, FP32 master) |
|---|---|
| AdamW | 16 |
| AdamW with 8-bit moments | 10 |
| SGD with momentum, Muon | 12 |
| Adafactor (factored second moment, no first moment) | ≈ 8 |
| Plain SGD | 8 |

## Activations

Every operation that needs its input to compute a gradient saves that input until the backward pass reaches it (Chapter 2). For a transformer block that is the input to each LayerNorm, the normalised input to each linear layer, Q, K and V for attention, the attention output, and both sides of the MLP's nonlinearity. You can see exactly what is saved by hooking autograd's pack function:

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
torch.manual_seed(0)

class Block(nn.Module):                                   # pre-norm transformer block, 4h MLP, no dropout
    def __init__(self, h, heads):
        super().__init__(); self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.qkv, self.o = nn.Linear(h, 3 * h), nn.Linear(h, h)
        self.up, self.down = nn.Linear(h, 4 * h), nn.Linear(4 * h, h)
    def forward(self, x):
        b, t, h = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, h // self.heads).transpose(1, 3).unbind(2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, h))
        return x + self.down(F.gelu(self.up(self.n2(x))))

b, s, h, L = 2, 256, 256, 4
blocks = nn.ModuleList(Block(h, 4) for _ in range(L))
param_storage = {p.untyped_storage().data_ptr() for p in blocks.parameters()}

def saved_activation_bytes(fn, x):
    seen = {}
    def pack(t):                                          # called for every tensor autograd saves
        st = t.untyped_storage()
        if st.data_ptr() not in param_storage:            # weights are saved too, but they exist anyway
            seen[st.data_ptr()] = st.nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn(x)
    return sum(seen.values())

def plain(x):
    for blk in blocks: x = blk(x)
    return x
def checkpointed(x):
    for blk in blocks: x = checkpoint(blk, x, use_reentrant=False)   # keep only each block's input
    return x

x = torch.randn(b, s, h, requires_grad=True)
for name, fn in (("no checkpointing", plain), ("checkpoint every block", checkpointed)):
    n = saved_activation_bytes(fn, x)
    print(f"{name:23s}: {n / 2**20:5.2f} MiB saved = {n / 4 / (b * s * h * L):4.1f} values per (token × hidden unit × layer)")
```

```text
no checkpointing       : 32.06 MiB saved = 16.0 values per (token × hidden unit × layer)
checkpoint every block :  2.00 MiB saved =  1.0 values per (token × hidden unit × layer)
```

Sixteen values per token per hidden unit per layer: in 16-bit precision that is 32·s·b·h bytes per layer. Korthikanti et al. (2022) count the same tensors and get **34·s·b·h + 5·a·s²·b** bytes per layer, the extra 2·s·b·h being dropout masks and the $s^2$ term the attention-score matrix ($a$ heads) that pre-FlashAttention implementations stored. With FlashAttention (Chapter 13) the $s^2$ term disappears — attention saves only its output and a per-row log-sum-exp — which is what made long-context training practical.

Two consequences follow. Activation memory grows **linearly with tokens per micro-batch** ($s \times b$), while model states do not depend on the batch at all. And activations are typically the bucket that overflows when you raise the sequence length.

## The logits

The last layer produces a score for every vocabulary entry at every position: $s \cdot b \cdot V$ values, usually in FP32 for the softmax. With Llama 3's 128,256-token vocabulary that is 4.2 GB for one 8,192-token sequence — plus the same again for its gradient — larger than a whole transformer layer's activations. Chunked or fused cross-entropy kernels compute the projection, the loss and its gradient a block of tokens (or of vocabulary) at a time and never materialise the full tensor (Liger Kernel; Wijmans et al., 2024).

{% include tech.html id="fused-ce" %}

## Putting it together

The memory lab computes all four buckets for real model shapes. The arithmetic for Llama 3.1 8B on one sequence of 8,192 tokens:

```python
GB = 1e9
N, L, h, V = 8.03e9, 32, 4096, 128_256                    # Llama 3.1 8B
s, b = 8192, 1
states = 16 * N                                            # BF16 weights + grads, FP32 master + Adam m, v
acts = 34 * s * b * h * L                                  # per-layer rule (standard 4h MLP, FlashAttention)
logits = 2 * 4 * s * b * V                                 # FP32 logits and their gradient
full_ckpt = 2 * s * b * h * L + 34 * s * b * h             # layer inputs (BF16) + one layer re-materialised
print(f"model states        {states / GB:6.1f} GB")
print(f"activations         {acts / GB:6.1f} GB   (with full checkpointing: {full_ckpt / GB:4.1f} GB)")
print(f"logits + their grad {logits / GB:6.1f} GB")
print(f"total               {(states + acts + logits) / GB:6.1f} GB   vs 80 GB on an H100")
```

```text
model states         128.5 GB
activations           36.5 GB   (with full checkpointing:  3.3 GB)
logits + their grad    8.4 GB
total                173.4 GB   vs 80 GB on an H100
```

Model states alone exceed one GPU, so full fine-tuning an 8B model needs either several GPUs with sharded states (ZeRO/FSDP, Chapter 17), CPU offload, or a parameter-efficient method that trains far fewer parameters (Chapter 28). Activations and logits are the levers within a GPU.

<div class="lab" data-lab="memory"></div>

## Activation checkpointing

Checkpointing (rematerialisation) stores only some activations — typically each block's input — and recomputes the rest during the backward pass, one block at a time. The demo above shows the effect: 16 values per element per layer become 1. The cost is a second forward pass for each checkpointed block: about 33 % more compute (forward is a third of forward-plus-backward). Chen et al. (2016) showed that checkpointing every $\sqrt{L}$ layers reduces memory from $O(L)$ to $O(\sqrt{L})$ for the same single recompute.

<figure class="plate" data-plate="ckpt"><div class="fig"></div><figcaption><span class="fg-no">Plate 12.2</span>Activation memory through one training step of a 12-layer network. Without checkpointing, memory climbs during the forward pass and is released during backward. With checkpointing, only each layer's input is kept; during backward each layer is recomputed, so memory peaks at the stored inputs plus one layer's full activations.</figcaption></figure>

**Selective** checkpointing recomputes only the cheap-to-recompute, expensive-to-store parts — classically the attention scores and softmax — and keeps the matmul outputs; combined with sequence parallelism (Chapter 18), Korthikanti et al. cut activation memory 5× while removing over 90 % of the recompute overhead of full checkpointing. With FlashAttention doing that recompute internally, modern selective policies choose per operation (`torch.utils.checkpoint` with a policy function in PyTorch, or recompute only the MLP's activation function, or only norms). Activations can also be **offloaded** to CPU memory during forward and fetched back during backward, overlapping the copies with compute.

{% include tech.html id="act-ckpt" %}

## Gradient accumulation

If one batch of the size you want does not fit, run several micro-batches forward and backward, letting gradients sum in `.grad`, and step the optimizer once (Chapter 1). Activation memory is set by the micro-batch; the optimizer sees the full batch. The cost is time — the micro-batches run sequentially — and BatchNorm statistics are still per micro-batch (Chapter 8).

{% include tech.html id="grad-accum" %}

## Smaller optimizer states

Adam's two moments are half the model-state bytes. Three ways to shrink them:

- **8-bit optimizers** (Dettmers et al., 2022) store the moments quantised in blocks of 2,048 values with a per-block scale and dynamic (non-linear) quantisation, dequantising on the fly in the update kernel. Accuracy matches 32-bit Adam on the benchmarks reported; memory drops from 8 to 2 bytes per parameter for the moments. A "paged" variant spills to CPU memory under pressure.
- **Factored second moments** (Adafactor) store row and column statistics of $v$ instead of the full matrix; **low-rank projections** of the gradient (GaLore) keep the moments in a small subspace that is refreshed periodically.
- **Optimizers with less state**: Muon and SGD-momentum keep one buffer, Lion one, Adafactor without momentum almost none (Chapter 4).

{% include tech.html id="optim-8bit" %}

## Offloading to CPU and NVMe

Host memory is larger and cheaper than HBM. **ZeRO-Offload** keeps FP32 master weights and optimizer states in CPU memory, runs the optimizer step on the CPU (with a vectorised Adam), and sends BF16 weights back; **ZeRO-Infinity** extends this to NVMe. The cost is PCIe traffic and CPU time every step — usually acceptable for fine-tuning on few GPUs, rarely for large pre-training runs, where sharding across GPUs is faster. On Grace Hopper and Grace Blackwell superchips, the fast CPU–GPU link (NVLink-C2C at 900 GB/s in total, against about 128 GB/s for a PCIe Gen5 x16 link) makes offload far cheaper.

{% include tech.html id="cpu-offload" %}

## The caching allocator

PyTorch does not return freed GPU memory to the driver; it keeps it in a cache for reuse, because `cudaMalloc` is slow and synchronising. Two numbers matter:

- `torch.cuda.memory_allocated()` — bytes in live tensors;
- `torch.cuda.memory_reserved()` — bytes the cache holds, including free blocks.

A large gap between the peak of the two is fragmentation: free memory exists, but not in a contiguous block of the size requested. Variable shapes (dynamic sequence lengths, the last ragged batch) make it worse. Setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` lets the allocator grow segments instead of allocating new ones and often removes the problem. To see what is using memory, record a snapshot and open it in the PyTorch memory visualiser:

```python
# no-run: needs a CUDA GPU
torch.cuda.memory._record_memory_history(max_entries=100_000)
for _ in range(3):
    train_step(next(batches))
torch.cuda.memory._dump_snapshot("snapshot.pickle")        # drag into https://pytorch.org/memory_viz
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak allocated")
```

The snapshot shows every allocation with its Python stack trace, over time — the forward-pass ramp, the backward release, and anything that never gets freed (a common bug: accumulating `loss` instead of `loss.item()` or `loss.detach()` across steps keeps every step's graph alive).

## Key Takeaways

- Model states cost 16 bytes per parameter with mixed-precision AdamW (8–12 with lighter optimizers); inference needs 2.
- Activations cost about 34·s·b·h bytes per layer (32 without dropout) with FlashAttention; they scale with tokens per micro-batch.
- Large-vocabulary logits are a separate, large buffer; chunked cross-entropy avoids materialising them.
- Checkpointing trades ~33 % compute (full) or a few percent (selective) for most of the activation memory; accumulation trades time for batch size.
- 8-bit and factored optimizers shrink the states; offload moves them to the host; sharding (Chapter 17) splits them across GPUs.
- Use memory snapshots, not guesswork; `expandable_segments` fixes much fragmentation.

## Check Yourself

<details class="check"><summary>Doubling the sequence length from 4K to 8K causes an out-of-memory error, but doubling the model's layer count from 16 to 32 at 4K did not. Which bucket is the problem and what are the first two fixes?</summary><p>Activations (and the logits), which scale with tokens per micro-batch; model states did not change with sequence length. Halve the micro-batch and use gradient accumulation, or turn on activation checkpointing (and chunked cross-entropy if the vocabulary is large). Doubling the layer count also doubled activations but evidently left enough headroom.</p></details>

<details class="check"><summary>Why does full activation checkpointing cost about 33 % more compute and not 100 %?</summary><p>It repeats only the forward pass. The backward pass costs about twice the forward, so forward + backward = 3 units and recomputation adds 1 unit — a third more.</p></details>

<details class="check"><summary>A training loop appends `loss` to a Python list every step for logging, and memory grows until it crashes. Why?</summary><p>Each loss tensor holds a reference to its autograd graph, which keeps that step's saved activations alive. Append `loss.item()` (or `loss.detach()`) instead.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| ZeRO: Memory Optimizations Toward Training Trillion Parameter Models | Rajbhandari et al. (Microsoft), 2020 | [arXiv:1910.02054](https://arxiv.org/abs/1910.02054) | 16 bytes per parameter accounting |
| Reducing Activation Recomputation in Large Transformer Models | Korthikanti et al. (NVIDIA), 2022 | [arXiv:2205.05198](https://arxiv.org/abs/2205.05198) | 34·s·b·h + 5·a·s²·b; selective recompute |
| Training Deep Nets with Sublinear Memory Cost | Chen et al., 2016 | [arXiv:1604.06174](https://arxiv.org/abs/1604.06174) | Checkpointing, O(√L) memory |
| 8-bit Optimizers via Block-wise Quantization | Dettmers et al., 2022 | [arXiv:2110.02861](https://arxiv.org/abs/2110.02861) | 8-bit Adam |
| ZeRO-Offload | Ren et al., 2021 | [arXiv:2101.06840](https://arxiv.org/abs/2101.06840) | Optimizer offload to CPU |
| ZeRO-Infinity | Rajbhandari et al., 2021 | [arXiv:2104.07857](https://arxiv.org/abs/2104.07857) | NVMe offload |
| GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection | Zhao et al., 2024 | [arXiv:2403.03507](https://arxiv.org/abs/2403.03507) | Low-rank optimizer states |
| Cut Your Losses in Large-Vocabulary Language Models | Wijmans et al. (Apple), 2024 | [arXiv:2411.09009](https://arxiv.org/abs/2411.09009) | Cross-entropy without materialised logits |
| Liger Kernel | LinkedIn, 2024 | [arXiv:2410.10989](https://arxiv.org/abs/2410.10989) | Fused linear cross-entropy and other kernels |
| Understanding CUDA Memory Usage | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html) | Memory snapshots and the visualiser |

---

**Next:** [Chapter 13 — Speed: Profiling, Compiling, MFU](13_speed_and_profiling.md) — measuring how close you are to the hardware, and closing the gap.

[← Back to Contents](./README.md)
