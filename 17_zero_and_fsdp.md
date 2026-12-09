---
title: "ZeRO & FSDP"
description: "Data parallelism without redundant copies: the three ZeRO stages and their memory and communication costs, a sharded optimizer written by hand from reduce-scatter and all-gather, PyTorch FSDP2 (fully_shard) run for real across four processes, wrapping units, prefetching and resharding, mixed-precision policies, offload, hybrid sharding (HSDP), and when sharding beats or loses to model parallelism."
related:
  - { id: pytorch, why: "DTensor and torch.distributed building blocks." }
  - { id: chips-memory, why: "HBM capacity per GPU, the budget sharding works against." }
---

[← Back to Contents](./README.md)

# ZeRO & FSDP

> **The one-sentence version:** In plain data parallelism every GPU stores the same 16 bytes per parameter; ZeRO shards the optimizer states, then the gradients, then the parameters themselves across the data-parallel ranks, gathering each layer's weights just before it is needed — the same arithmetic as DDP with 1/N of the memory, for 1.5× the communication at stage 3.

Chapter 16 ended with the model that does not fit. ZeRO (Rajbhandari et al., 2020) observed that most of DDP's memory is redundant — every rank holds identical optimizer states, gradients and weights — and that removing the redundancy costs little extra communication. PyTorch's Fully Sharded Data Parallel (FSDP) is the same idea in PyTorch's native API, and today the default way to train models from a few billion to a few hundred billion parameters.

## The three stages

<figure class="plate" data-plate="zero" data-states="ZeRO-0 (DDP)|ZeRO-1|ZeRO-2|ZeRO-3 (FSDP)"><div class="fig"></div><figcaption><span class="fg-no">Plate 17.1</span>What each of four GPUs stores at each ZeRO stage. Stage 1 shards the optimizer states, stage 2 also the gradients, stage 3 also the parameters. A full copy of a layer's parameters exists only transiently, while that layer is computing.</figcaption></figure>

With $\Psi$ parameters and $N$ data-parallel ranks, model-state memory per GPU is:

| Stage | Sharded | Bytes per GPU | Communication per step (relative to DDP) |
|---|---|---|---|
| 0 (DDP) | nothing | $16\Psi$ | all-reduce gradients: 1× |
| 1 | optimizer states (FP32 master, $m$, $v$) | $4\Psi + 12\Psi/N$ | reduce-scatter grads + all-gather params: 1× |
| 2 | + gradients | $2\Psi + 14\Psi/N$ | same: 1× |
| 3 | + parameters | $16\Psi/N$ | all-gather params twice (forward, backward) + reduce-scatter grads: 1.5× |

Stages 1 and 2 are free in communication: an all-reduce *is* a reduce-scatter plus an all-gather (Chapter 15), and ZeRO just does the optimizer step between the two halves, each rank updating only its own shard. Stage 3 adds a second all-gather because the parameters gathered for the forward pass are freed and gathered again for the backward pass.

```python
GB = 1e9
def per_gpu(psi, n):
    return {"DDP": 16 * psi, "ZeRO-1": 4 * psi + 12 * psi / n, "ZeRO-2": 2 * psi + 14 * psi / n, "ZeRO-3": 16 * psi / n}
for name, psi in (("Llama 3.1 8B", 8.03e9), ("Llama 3.1 70B", 70.6e9)):
    for n in (8, 64):
        print(f"{name:13s} on {n:2d} GPUs: " + "   ".join(f"{k} {v / GB:6.1f} GB" for k, v in per_gpu(psi, n).items()))
```

```text
Llama 3.1 8B  on  8 GPUs: DDP  128.5 GB   ZeRO-1   44.2 GB   ZeRO-2   30.1 GB   ZeRO-3   16.1 GB
Llama 3.1 8B  on 64 GPUs: DDP  128.5 GB   ZeRO-1   33.6 GB   ZeRO-2   17.8 GB   ZeRO-3    2.0 GB
Llama 3.1 70B on  8 GPUs: DDP 1129.6 GB   ZeRO-1  388.3 GB   ZeRO-2  264.8 GB   ZeRO-3  141.2 GB
Llama 3.1 70B on 64 GPUs: DDP 1129.6 GB   ZeRO-1  295.6 GB   ZeRO-2  156.6 GB   ZeRO-3   17.6 GB
```

An 8B model fine-tunes on one 8-GPU node only with stage 2 or 3; a 70B model needs stage 3 across 64 GPUs before activations are even counted. Stage 3's per-GPU state memory falls in proportion to the number of GPUs — the property that lets FSDP scale to models far larger than one GPU.

{% include tech.html id="zero12" %}

## A sharded optimizer, by hand

The mechanism fits in a page. Each rank keeps only a shard of a flat parameter vector and the optimizer state for that shard. Before the forward pass it all-gathers the full parameters; after backward it reduce-scatters the gradients so that each rank receives the summed gradient for its own shard, and updates only that.

```python
import os, tempfile, torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist, torch.multiprocessing as mp

def build():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))

def data():
    g = torch.Generator().manual_seed(1)
    X = torch.randn(64, 64, generator=g)
    return X, 2 * X[:, :1]

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    model = build(); params = list(model.parameters())
    flat = torch.cat([p.detach().flatten() for p in params])
    pad = (-flat.numel()) % world
    size = (flat.numel() + pad) // world
    shard = F.pad(flat, (0, pad))[rank * size:(rank + 1) * size].clone().requires_grad_()  # my 1/N of the weights
    opt = torch.optim.AdamW([shard], lr=1e-2)                  # optimizer state for my shard only
    X, Y = data(); mine = slice(rank * 16, rank * 16 + 16)
    for step in range(5):
        full = torch.empty(size * world)
        dist.all_gather_into_tensor(full, shard.detach())      # 1. gather the full parameters
        offset = 0
        for p in params:                                       #    (real ZeRO-3 gathers one layer at a time)
            p.data.copy_(full[offset:offset + p.numel()].view_as(p)); offset += p.numel()
        loss = F.mse_loss(model(X[mine]), Y[mine])
        model.zero_grad(); loss.backward()                     # 2. ordinary forward and backward
        g = F.pad(torch.cat([p.grad.flatten() for p in params]), (0, pad))
        g_shard = torch.empty(size)
        dist.reduce_scatter_tensor(g_shard, g)                 # 3. each rank gets the summed grad of its shard
        shard.grad = g_shard / world
        opt.step(); opt.zero_grad()                            # 4. update my shard only
    final = torch.empty(size * world); dist.all_gather_into_tensor(final, shard.detach())
    if rank == 0:
        ref = build(); o = torch.optim.AdamW(ref.parameters(), lr=1e-2)
        for _ in range(5):
            l = F.mse_loss(ref(X), Y); o.zero_grad(); l.backward(); o.step()
        ref_flat = torch.cat([p.detach().flatten() for p in ref.parameters()])
        print(f"parameters {flat.numel():,}; each rank stores a shard of {size:,} and Adam state for it")
        print(f"max difference from single-process AdamW after 5 steps: {(final[:flat.numel()] - ref_flat).abs().max().item():.1e}")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4, os.path.join(tempfile.mkdtemp(), "store")), nprocs=4)
```

```text
parameters 82,689; each rank stores a shard of 20,673 and Adam state for it
max difference from single-process AdamW after 5 steps: 2.3e-06
```

This is ZeRO-2 in spirit: optimizer state and gradient shards are 1/N, and the full parameters exist only between the all-gather and the end of the step. Real implementations do the gathering per **unit** (typically one transformer block), free the gathered parameters as soon as the unit's forward or backward is done, and prefetch the next unit's parameters while the current one computes.

## FSDP

FSDP implements ZeRO-3 natively in PyTorch. The current version, **FSDP2** (`fully_shard`), shards each parameter along its first dimension as a `DTensor`, so each rank's parameters are ordinary tensors with a known sharding and the optimizer, checkpointing and gradient clipping work on them directly. You apply it bottom-up — each transformer block becomes a unit, then the root:

<figure class="algo" data-fig="fsdp" data-intro="The life of one FSDP unit (for example, one transformer block) during a training step. Step through the lines to follow the parameters and gradients.">
<figcaption><span class="algo-no">Algorithm 17.1</span><span class="algo-title">FSDP unit lifecycle (ZeRO-3)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>rank r of N; this unit's parameter shard θᵣ (1/N of the unit), its optimizer state</div>
<ol class="algo-lines">
<li data-s="0" data-note="Between steps each rank stores only its shard of the unit's parameters, gradients and optimizer state.">persistent: θᵣ, optimizer state for θᵣ</li>
<li data-s="1" data-note="Just before the unit's forward (prefetched during the previous unit's compute), all ranks all-gather their shards into the full parameters, usually cast to BF16.">θ ← all-gather(θ₁ … θ_N) <span class="cm">▷ prefetched</span></li>
<li data-s="2" data-note="The forward pass runs on the full parameters, then frees them (reshard_after_forward=True). Only the activations stay.">y ← unit(x; θ); free θ</li>
<li data-s="3" data-note="In the backward pass the parameters are needed again, so they are gathered a second time — the reason stage 3 costs 1.5× DDP's traffic.">θ ← all-gather again for backward</li>
<li data-s="4" data-note="The backward pass computes full-size gradients for this unit and frees the gathered parameters.">∇θ ← backward through unit; free θ</li>
<li data-s="5" data-note="A reduce-scatter sums the gradients across ranks and leaves each rank with only its shard. The full gradient is freed.">∇θᵣ ← reduce-scatter(∇θ)</li>
<li data-s="6" data-note="After all units are done, the optimizer updates each rank's own parameter shard with its own gradient shard and state.">θᵣ ← optimizer step(θᵣ, ∇θᵣ)</li>
</ol>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

FSDP2 runs on CPUs too, which makes it possible to check its behaviour here:

```python
import os, tempfile, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

def build():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    mesh = init_device_mesh("cpu", (world,))                    # on GPUs: init_device_mesh("cuda", (world,))
    model = build()
    for layer in model:
        if isinstance(layer, nn.Linear):
            fully_shard(layer, mesh=mesh)                       # each layer is a unit (a transformer block, in practice)
    fully_shard(model, mesh=mesh)                               # the root
    w = model[0].weight
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)        # plain optimizer, sharded state for free
    g = torch.Generator().manual_seed(1); X = torch.randn(64, 64, generator=g); Y = 2 * X[:, :1]
    mine = slice(rank * 16, rank * 16 + 16)
    for _ in range(5):
        loss = nn.functional.mse_loss(model(X[mine]), Y[mine])
        opt.zero_grad(); loss.backward(); opt.step()
    local = sum(p.to_local().numel() for p in model.parameters())
    counts = [None] * world if rank == 0 else None
    dist.gather_object(local, counts, dst=0)
    full = torch.cat([p.full_tensor().flatten() for p in model.parameters()])   # collective: all ranks call it
    if rank == 0:
        print(f"first weight: global shape {tuple(w.shape)}, type {type(w).__name__}, local shard {tuple(w.to_local().shape)}")
        print(f"Adam exp_avg for it is sharded the same way: {tuple(opt.state[w]['exp_avg'].to_local().shape)}")
        print(f"parameters stored per rank: {counts} of {full.numel():,}")
        ref = build(); o = torch.optim.AdamW(ref.parameters(), lr=1e-2)
        for _ in range(5):
            l = nn.functional.mse_loss(ref(X), Y); o.zero_grad(); l.backward(); o.step()
        print(f"max difference from single-process training: {(full - torch.cat([p.detach().flatten() for p in ref.parameters()])).abs().max().item():.1e}")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4, os.path.join(tempfile.mkdtemp(), "store")), nprocs=4)
```

```text
first weight: global shape (256, 64), type DTensor, local shard (64, 64)
Adam exp_avg for it is sharded the same way: (64, 64)
parameters stored per rank: [20865, 20608, 20608, 20608] of 82,689
max difference from single-process training: 2.3e-06
```

Each rank stores about a quarter of the parameters — rank 0 has 257 more, because FSDP2 shards along the first dimension and the last layer's 1 × 256 weight and single bias have a first dimension of 1 that cannot be split four ways — and a quarter of the Adam state, and training matches a single process to within floating-point reordering.

{% include tech.html id="fsdp" %}

## The knobs

```python
# no-run: a typical FSDP2 setup for a transformer on GPUs
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy, CPUOffloadPolicy
mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16,      # gathered params cast to BF16 for compute
                                 reduce_dtype=torch.float32)       # gradients reduce-scattered in FP32
for block in model.layers:
    fully_shard(block, mesh=mesh, mp_policy=mp_policy,
                reshard_after_forward=True)                        # False keeps params between fwd and bwd (ZeRO-2-like)
fully_shard(model, mesh=mesh, mp_policy=mp_policy)
model = torch.compile(model)                                       # compiles with the FSDP hooks in the graph
```

- **Wrapping granularity.** One unit per transformer block is the norm. Larger units mean fewer, larger collectives (better bandwidth) but a larger peak of gathered parameters; the embedding and output layers are often their own units.
- **Prefetching.** FSDP issues the next unit's all-gather while the current one computes, in forward and backward, so communication overlaps compute. This works when a unit's compute time exceeds its all-gather time — roughly, when there are enough tokens per GPU.
- **`reshard_after_forward=False`** keeps gathered parameters from forward to backward: no second all-gather (ZeRO-2 communication) at the cost of holding the full parameters of every unit during the step. Often used for the last unit, whose backward comes immediately.
- **Mixed precision.** Parameters are stored sharded in FP32 (the master copy), gathered and computed in BF16; gradients are reduced in FP32 (or BF16 to halve traffic, with some precision risk).
- **Offload.** `CPUOffloadPolicy` keeps the sharded parameters, gradients and optimizer step on the CPU — ZeRO-Offload in FSDP form (Chapter 12).
- **Gradient clipping** works on the sharded gradients: `clip_grad_norm_` computes the global norm with a collective.
- **Checkpointing.** Each rank saves its shards in parallel with Distributed Checkpoint (Chapter 22), and the checkpoint can be loaded on a different number of GPUs.

DeepSpeed provides the same stages through a JSON config (`"zero_optimization": {"stage": 3}`), with ZeRO++ adding quantised all-gathers (INT8 weights), hierarchical partitioning (a secondary copy of parameters within each node so backward all-gathers stay on NVLink) and quantised gradient reduction to cut cross-node traffic.

## Hybrid sharding

ZeRO-3 across thousands of GPUs means every all-gather spans the whole cluster, and its latency grows with the ring. **Hybrid sharding** (HSDP; ZeRO++'s hierarchical partitioning is a cousin) uses a 2D device mesh: shard within a group — typically a node or rack, over NVLink — and replicate across groups, with a DDP-style gradient all-reduce between replicas. Memory per GPU is set by the shard group size, and the expensive per-layer all-gathers stay on the fast links.

```python
# no-run: HSDP across nodes of 8 GPUs
mesh = init_device_mesh("cuda", (num_nodes, 8), mesh_dim_names=("replicate", "shard"))
fully_shard(block, mesh=mesh)          # a 2-D mesh means: replicate over dim 0, shard over dim 1
```

{% include tech.html id="hsdp" %}

## Sharding or model parallelism?

FSDP keeps the programming model of data parallelism — any model, no code changes, every GPU runs the whole network on its own data — and its communication volume per step is proportional to the parameter count, independent of the batch. Its limits:

- Each GPU still runs a whole layer and stores its full activations; a layer too large for one GPU, or a sequence too long, needs tensor or context parallelism (Chapter 18).
- Communication per GPU does not shrink as GPUs are added (each still gathers every parameter, 3 × 2Ψ bytes per step in BF16), while compute per GPU does; at large scale the all-gathers stop hiding behind compute unless each GPU processes enough tokens. That ties FSDP's efficiency to the global batch — and the critical batch size caps it (Chapter 8).
- At thousands of GPUs, latency of whole-cluster collectives dominates; HSDP or a combination with tensor and pipeline parallelism takes over (Chapter 21).

Up to a few hundred GPUs and a few tens of billions of parameters, FSDP alone is usually the simplest and fastest choice. Beyond that, it becomes the data-parallel dimension of an N-D layout.

## Key Takeaways

- ZeRO-1/2/3 shard optimizer states, gradients and parameters across data-parallel ranks; per-GPU model-state memory falls from 16Ψ to 16Ψ/N at stage 3.
- Stages 1–2 cost no extra communication (all-reduce = reduce-scatter + all-gather); stage 3 costs 1.5× DDP because parameters are gathered twice.
- FSDP2 (`fully_shard`) shards each parameter as a DTensor; wrap each block, then the root; plain optimizers and clipping work on the shards.
- Prefetching overlaps all-gathers with compute; `reshard_after_forward`, mixed-precision policy and offload trade memory, traffic and speed.
- HSDP shards within a fast domain and replicates across, keeping per-layer traffic on NVLink.
- FSDP is the default up to hundreds of GPUs; beyond, it becomes the data-parallel axis of an N-D layout.

## Check Yourself

<details class="check"><summary>Why does ZeRO-2 communicate the same number of bytes as DDP, although each rank now updates only a shard?</summary><p>DDP's all-reduce is internally a reduce-scatter and an all-gather. ZeRO-2 performs the reduce-scatter on gradients (each rank gets the summed gradient of its shard), updates its shard, and all-gathers the updated parameters — the same two halves, with the optimizer step moved between them.</p></details>

<details class="check"><summary>A 13B model trains with FSDP on 16 GPUs at 70 % of the speed of the same model with 4-way tensor parallelism × 4-way FSDP. When could FSDP alone still be the better choice?</summary><p>When simplicity, flexibility (any architecture, no model-parallel code) or robustness matter more than the last 30 %, or when the per-GPU batch can be increased so that all-gathers hide behind compute. At larger scale or longer sequences the gap usually widens and a combined layout wins.</p></details>

<details class="check"><summary>What happens to FSDP's peak memory if you wrap the whole model as a single unit?</summary><p>All parameters are gathered at once for the forward and backward passes, so the peak includes a full unsharded copy of the model — losing most of ZeRO-3's benefit. Wrapping per block keeps only one or two blocks' parameters unsharded at any time.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| ZeRO: Memory Optimizations Toward Training Trillion Parameter Models | Rajbhandari et al. (Microsoft), 2020 | [arXiv:1910.02054](https://arxiv.org/abs/1910.02054) | The three stages, memory and communication analysis |
| PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel | Zhao et al. (Meta), 2023 | [arXiv:2304.11277](https://arxiv.org/abs/2304.11277) | FSDP design, units, prefetching, hybrid sharding |
| ZeRO++: Extremely Efficient Collective Communication for Giant Model Training | Wang et al. (Microsoft), 2023 | [arXiv:2306.10209](https://arxiv.org/abs/2306.10209) | Quantised and hierarchical ZeRO communication |
| FSDP2 (fully_shard) documentation | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) | API, policies, DTensor sharding |
| TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training | Liang et al. (Meta), 2024 | [arXiv:2410.06511](https://arxiv.org/abs/2410.06511) | FSDP2 in an N-D training stack |
| DeepSpeed ZeRO documentation | Microsoft | [deepspeed.ai](https://www.deepspeed.ai/tutorials/zero/) | Configuration of ZeRO stages and offload |

---

**Next:** [Chapter 18 — Tensor, Sequence & Context Parallelism](18_tensor_sequence_context_parallelism.md) — splitting a single layer, and a single sequence, across GPUs.

[← Back to Contents](./README.md)
