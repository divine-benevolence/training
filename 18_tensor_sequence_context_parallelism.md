---
title: "Tensor, Sequence & Context Parallelism"
description: "Splitting the layer and the sequence rather than the batch: Megatron tensor parallelism (column- then row-parallel matrices, the f and g operators) verified across four processes, its communication cost and why it stays inside NVLink, sequence parallelism for the norm and dropout regions, and context parallelism for long sequences — ring attention built from point-to-point messages, load balancing for causal masks, all-gather and Ulysses variants."
related:
  - { id: lm-architecture, why: "The attention and MLP blocks being split." }
  - { id: chips-interconnect, why: "Why tensor parallelism needs NVLink-class bandwidth." }
  - { id: mo-parallel-inference, why: "Tensor parallelism at inference time." }
---

[← Back to Contents](./README.md)

# Tensor, Sequence & Context Parallelism

> **The one-sentence version:** Tensor parallelism splits each weight matrix across GPUs so that a transformer block needs only one all-reduce in each direction, sequence parallelism shards the remaining activations along the sequence for free, and context parallelism splits very long sequences across GPUs by passing keys and values around a ring — all three trade heavy, frequent communication for memory and so live inside the fastest interconnect.

Data parallelism and FSDP give every GPU a whole layer to compute. When a single layer's activations — or its weights at inference — do not fit, or when the batch is already at the critical size and more GPUs must still help, the computation of each layer has to be split. This chapter covers the two ways to split within a layer: across the hidden dimension (tensor parallelism) and across the sequence (sequence and context parallelism).

## Splitting a matrix multiply

A linear layer $Y = XA$ can be split two ways across $t$ GPUs:

- **Column-parallel**: split $A$ by columns, $A = [A_1, \dots, A_t]$. Each GPU computes $XA_i$ — a slice of the output's columns — from the full input. No communication, but each GPU now holds only part of $Y$.
- **Row-parallel**: split $A$ by rows. Each GPU needs the matching slice of the input's columns and computes a *partial sum* of the full output: $Y = \sum_i X_i A_i$, which needs an all-reduce.

Megatron-LM (Shoeybi et al., 2019) chains the two so the communication cancels in between. In the MLP, the first matrix is column-parallel and the nonlinearity is elementwise, so it can be applied to each GPU's slice independently; the second matrix is row-parallel and consumes exactly those slices. One all-reduce at the end of the block in the forward pass, and — by symmetry — one at its start in the backward pass. Attention splits the same way, by heads: Q, K and V projections are column-parallel (each GPU owns $a/t$ heads, and attention is independent per head), the output projection row-parallel.

<figure class="plate" data-plate="tp"><div class="fig"></div><figcaption><span class="fg-no">Plate 18.1</span>A tensor-parallel MLP on two GPUs. The input is replicated; the first weight is split by columns and the second by rows, so the GeLU and the second matmul need no communication. The operator f is the identity in the forward pass and an all-reduce in the backward pass; g is the reverse.</figcaption></figure>

The two operators are tiny autograd functions. Four processes, each holding a quarter of an MLP, against the unsplit computation:

```python
import os, tempfile, torch, torch.nn.functional as F, torch.distributed as dist, torch.multiprocessing as mp

class CopyToTP(torch.autograd.Function):          # Megatron's f: identity forward, all-reduce backward
    @staticmethod
    def forward(ctx, x):
        return x
    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone(); dist.all_reduce(grad); return grad

class ReduceFromTP(torch.autograd.Function):      # Megatron's g: all-reduce forward, identity backward
    @staticmethod
    def forward(ctx, x):
        x = x.clone(); dist.all_reduce(x); return x
    @staticmethod
    def backward(ctx, grad):
        return grad

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    torch.manual_seed(0)
    h, ff = 32, 128
    A, B = torch.randn(h, ff) / h ** 0.5, torch.randn(ff, h) / ff ** 0.5   # the full weights (same everywhere)
    x = torch.randn(8, h, requires_grad=True)
    cols = slice(rank * ff // world, (rank + 1) * ff // world)
    A_r = A[:, cols].clone().requires_grad_()                             # column shard of the up projection
    B_r = B[cols, :].clone().requires_grad_()                             # matching row shard of the down projection
    y = ReduceFromTP.apply(F.gelu(CopyToTP.apply(x) @ A_r) @ B_r)        # one all-reduce forward, one backward
    y.square().sum().backward()

    xr, Ar, Br = x.detach().clone().requires_grad_(), A.clone().requires_grad_(), B.clone().requires_grad_()
    yr = F.gelu(xr @ Ar) @ Br; yr.square().sum().backward()              # unsplit reference
    errs = torch.stack([(y - yr).abs().max(), (x.grad - xr.grad).abs().max(),
                        (A_r.grad - Ar.grad[:, cols]).abs().max()]).detach()
    dist.all_reduce(errs, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f"TP={world}: max error in output {errs[0]:.1e}, input gradient {errs[1]:.1e}, weight gradient {errs[2]:.1e}")
        print(f"each rank stores {A_r.numel() + B_r.numel():,} of {A.numel() + B.numel():,} MLP weights")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4, os.path.join(tempfile.mkdtemp(), "store")), nprocs=4)
```

```text
TP=4: max error in output 7.2e-07, input gradient 1.9e-06, weight gradient 3.8e-06
each rank stores 2,048 of 8,192 MLP weights
```

{% include tech.html id="tensor-parallel" %}

## What tensor parallelism costs

Per transformer layer, the forward pass performs two all-reduces (after attention and after the MLP) of the full activation tensor, $s \cdot b \cdot h$ values, and the backward pass two more. Unlike data parallelism's gradient all-reduce, these sit *on the critical path*: the next operation needs the result. Two consequences:

- **TP needs NVLink-class bandwidth.** For a 70B-class layer ($h$ = 8,192) and 8,192 tokens per micro-batch, each all-reduce moves 128 MB in BF16; four per layer, 80 layers, every step. Within an 8-GPU NVLink node this is a modest fraction of step time; over a 50 GB/s network link it would dominate. TP degree is therefore usually at most the GPUs in one NVLink domain — 8 on HGX nodes, up to 72 on NVL72 racks.
- **Efficiency falls with degree.** Each GPU's matmuls shrink by $t$ while the communicated activations do not, so the compute-to-communication ratio worsens; very small per-GPU matrices also use tensor cores less efficiently.

What it buys: weights, gradients, optimizer states *and* most activations divided by $t$ per GPU, with no change in batch size — the reason it is used even when FSDP could fit the model, once the batch is at its critical size. Overlapping the communication with compute is possible by splitting the matmul into chunks and pipelining them with the collective ("collective matmul", async TP in PyTorch and Megatron); recent stacks get much of the exposed TP time back this way.

Two layers need special care: the **embedding** (split along the vocabulary, each GPU looks up the tokens in its range and an all-reduce combines them) and the **output layer with cross-entropy** (vocabulary-parallel logits; the softmax's max and sum are computed with all-reduces over the small per-token statistics, so the full logits are never gathered).

## Sequence parallelism

Tensor parallelism splits the matmuls, but the regions between them — LayerNorm or RMSNorm, dropout, the residual adds — still run on the full activation tensor on every GPU, and their activations are replicated $t$ times. Korthikanti et al. (2022) noticed that the all-reduce entering and leaving each tensor-parallel region can be replaced by its two halves: a **reduce-scatter** that leaves each GPU with $1/t$ of the *sequence*, on which the norm and dropout run, and an **all-gather** that rebuilds the full sequence before the next column-parallel matmul. Same communication volume, and now every activation in the layer is divided by $t$ — the $34\,s b h / t$ of the memory lab (Chapter 12). In practice sequence parallelism is always turned on with tensor parallelism.

{% include tech.html id="seq-parallel" %}

In PyTorch, both are expressed with DTensor placements:

```python
# no-run: tensor + sequence parallelism for one transformer block with DTensor
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel, SequenceParallel
from torch.distributed.tensor import Shard, Replicate
plan = {
    "attention_norm": SequenceParallel(),                              # norm runs on a sequence shard
    "attention.wq": ColwiseParallel(input_layouts=Shard(1)),           # all-gather the sequence, split heads
    "attention.wk": ColwiseParallel(input_layouts=Shard(1)),
    "attention.wv": ColwiseParallel(input_layouts=Shard(1)),
    "attention.wo": RowwiseParallel(output_layouts=Shard(1)),          # reduce-scatter back to a sequence shard
    "ffn_norm": SequenceParallel(),
    "feed_forward.w1": ColwiseParallel(input_layouts=Shard(1)),
    "feed_forward.w3": ColwiseParallel(input_layouts=Shard(1)),
    "feed_forward.w2": RowwiseParallel(output_layouts=Shard(1)),
}
for block in model.layers:
    parallelize_module(block, tp_mesh, plan)                           # tp_mesh: the GPUs of one node
```

## Context parallelism: splitting long sequences

At 128K tokens and beyond, even $1/t$ of a sequence's activations can exceed memory, and attention's cost grows quadratically. **Context parallelism** (CP) splits the sequence across GPUs for the *whole* layer, not just the norm regions. Every token-wise operation (projections, MLP, norms) is local to its chunk; only attention needs other chunks, because each query attends to keys and values from the whole (preceding) sequence.

**Ring attention** (Liu et al., 2023) passes the key/value chunks around a ring of GPUs. At each step, a GPU computes attention between its queries and the K/V block it currently holds, accumulating with the online softmax of Chapter 13, while it sends that block to its neighbour and receives the next — communication overlapped with compute:

```python
import os, tempfile, torch, torch.distributed as dist, torch.multiprocessing as mp

def ring_attention(q, k, v, rank, world):
    """Causal attention for this rank's contiguous chunk of the sequence; K/V travel around the ring."""
    c, d = q.shape
    m = torch.full((c, 1), float("-inf"), dtype=q.dtype)        # online-softmax running max, sum, output
    l = torch.zeros(c, 1, dtype=q.dtype); o = torch.zeros_like(q)
    blocks = 0
    for step in range(world):
        src = (rank - step) % world                             # whose K/V we hold at this step
        if src <= rank:                                         # causal: chunks after ours are fully masked
            S = q @ k.T / d ** 0.5
            if src == rank:                                     # the diagonal block needs the triangular mask
                S = S.masked_fill(torch.triu(torch.ones(c, c, dtype=torch.bool), 1), float("-inf"))
            m_new = torch.maximum(m, S.max(-1, keepdim=True).values)
            p, corr = torch.exp(S - m_new), torch.exp(m - m_new)
            l = l * corr + p.sum(-1, keepdim=True); o = o * corr + p @ v; m = m_new
            blocks += 1
        if step < world - 1:                                    # send K/V right, receive from the left
            kv = torch.stack([k, v]); buf = torch.empty_like(kv)
            ops = [dist.P2POp(dist.isend, kv, (rank + 1) % world), dist.P2POp(dist.irecv, buf, (rank - 1) % world)]
            for req in dist.batch_isend_irecv(ops):
                req.wait()
            k, v = buf[0], buf[1]
    return o / l, blocks

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    torch.manual_seed(0)
    s, d = 256, 32
    Q, K, V = torch.randn(3, s, d, dtype=torch.float64).unbind(0)   # full tensors only to build shards and check
    c = s // world; mine = slice(rank * c, (rank + 1) * c)
    out, blocks = ring_attention(Q[mine], K[mine], V[mine], rank, world)
    causal = torch.triu(torch.ones(s, s, dtype=torch.bool), 1)
    ref = torch.softmax((Q @ K.T / d ** 0.5).masked_fill(causal, float("-inf")), -1) @ V
    err = torch.tensor((out - ref[mine]).abs().max().item()); dist.all_reduce(err, op=dist.ReduceOp.MAX)
    work = [None] * world if rank == 0 else None
    dist.gather_object(blocks, work, dst=0)
    if rank == 0:
        print(f"ring attention, {world} ranks, sequence {s}: max error vs full causal attention {err:.1e}")
        print(f"attention blocks computed per rank with contiguous chunks: {work}")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4, os.path.join(tempfile.mkdtemp(), "store")), nprocs=4)
```

```text
ring attention, 4 ranks, sequence 256: max error vs full causal attention 6.7e-16
attention blocks computed per rank with contiguous chunks: [1, 2, 3, 4]
```

The result is exact. The second line shows the problem with causal masking: the rank holding the first chunk has almost nothing to do (its queries see only their own chunk), while the last rank attends to everything — one half-masked block of work against three full blocks and a half-masked one, and every step waits for the busiest rank. The standard fix is **load balancing**: split the sequence into $2 \times \text{CP}$ chunks and give rank $i$ chunks $i$ and $2\,\text{CP} - 1 - i$ (one early, one late), so every rank does the same amount of work. Megatron-LM's context parallelism and most ring implementations do this.

Variants trade differently:

- **All-gather CP.** Gather all keys and values for the layer (they are much smaller than queries with grouped-query attention), then compute local attention. Simpler, easy to combine with document masks; Llama 3 used it for its 128K-context training.
- **Ulysses** (DeepSpeed). Two all-to-alls per attention: re-shard from "each GPU has a slice of the sequence, all heads" to "each GPU has all of the sequence, a slice of the heads", run ordinary attention, and re-shard back. Communication volume is independent of the CP degree, but the degree is limited by the number of (KV) heads.
- Hybrids run Ulysses inside a node and ring across nodes.

{% include tech.html id="context-parallel" %}

## Choosing among them

| | Splits | Communication | Use when |
|---|---|---|---|
| Tensor parallel | weight matrices (hidden / heads) | 2 all-reduces per layer per direction, on the critical path | Weights or activations too large; batch at its critical size; inside NVLink |
| Sequence parallel | norm/dropout activations along sequence | same volume as TP | Always with TP |
| Context parallel | the whole sequence, for every layer | K/V blocks per layer (overlappable) | Sequences of 32K–1M tokens; long-context phases |
| Ulysses | heads ↔ sequence via all-to-all | 2 all-to-alls per attention | Many heads, fast all-to-all |

Typical large-model layouts use TP = 8 within a node with sequence parallelism, add CP only during long-context phases (Chapter 26), and put pipeline and data parallelism across nodes (Chapter 21).

## Key Takeaways

- Column-parallel then row-parallel matrices make a transformer block need one all-reduce forward and one backward per sub-block (f and g operators).
- TP communication is large and on the critical path, so TP stays within an NVLink domain (≤ 8, or up to 72 on NVL72 racks).
- Sequence parallelism replaces each all-reduce by reduce-scatter + all-gather, sharding the norm/dropout activations at no extra cost.
- Context parallelism splits long sequences across GPUs; ring attention streams K/V blocks with an online softmax and is exact.
- Causal masking unbalances ring attention; zig-zag chunk assignment fixes it. All-gather CP and Ulysses are alternatives.

## Check Yourself

<details class="check"><summary>Why can the GeLU between the two MLP matrices be applied without communication in tensor parallelism, but a LayerNorm between them could not?</summary><p>After the column-parallel matmul each GPU holds complete values for a subset of hidden units; GeLU is elementwise, so it applies to each unit independently. LayerNorm normalises across all hidden units of a token, so it would need statistics from every GPU's slice.</p></details>

<details class="check"><summary>A team runs TP = 16 across two 8-GPU nodes connected by 400 Gb/s InfiniBand. What will they observe, and what layout is better?</summary><p>Throughput collapses: the per-layer all-reduces now cross the inter-node network, an order of magnitude slower than NVLink, and they block compute. Keep TP = 8 within each node and use pipeline or (FS)DP parallelism across nodes.</p></details>

<details class="check"><summary>Why does ring attention with contiguous chunks and a causal mask leave GPUs idle, and how is it fixed?</summary><p>With contiguous chunks, the first rank's queries attend only to its own chunk while the last rank's attend to all chunks, so ranks have very different amounts of work and the step waits for the busiest. Splitting the sequence into twice as many chunks and pairing an early with a late chunk on each rank equalises the work.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism | Shoeybi et al. (NVIDIA), 2019 | [arXiv:1909.08053](https://arxiv.org/abs/1909.08053) | Column/row-parallel layers, f and g operators |
| Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM | Narayanan et al. (NVIDIA), 2021 | [arXiv:2104.04473](https://arxiv.org/abs/2104.04473) | TP within nodes, combining with PP and DP |
| Reducing Activation Recomputation in Large Transformer Models | Korthikanti et al. (NVIDIA), 2022 | [arXiv:2205.05198](https://arxiv.org/abs/2205.05198) | Sequence parallelism |
| Ring Attention with Blockwise Transformers for Near-Infinite Context | Liu, Zaharia & Abbeel, 2023 | [arXiv:2310.01889](https://arxiv.org/abs/2310.01889) | Ring attention |
| DeepSpeed Ulysses | Jacobs et al. (Microsoft), 2023 | [arXiv:2309.14509](https://arxiv.org/abs/2309.14509) | All-to-all sequence parallelism |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | All-gather context parallelism for 128K training |
| Overlap Communication with Dependent Computation via Decomposition in Large Deep Learning Models | Wang et al. (Google), 2023 | [ACM](https://dl.acm.org/doi/10.1145/3567955.3567959) | Collective matmul / async TP |
| PyTorch tensor parallelism (DTensor) | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html) | parallelize_module, Colwise/Rowwise/SequenceParallel |

---

**Next:** [Chapter 19 — Pipeline Parallelism](19_pipeline_parallelism.md) — splitting the model by layers, and keeping every stage busy.

[← Back to Contents](./README.md)
