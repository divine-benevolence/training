---
title: "Data Parallelism & DDP"
description: "The first way to use more GPUs: replicate the model, split the batch, average the gradients. Why it is mathematically the same as one big batch (verified across four processes), how PyTorch DDP overlaps bucketed all-reduces with the backward pass, no_sync for gradient accumulation, launching with torchrun on one or many nodes, communication hooks and compression, distributed evaluation, and where data parallelism stops scaling."
related:
  - { id: pytorch, why: "torch.distributed and DDP basics." }
  - { id: chips-interconnect, why: "The network that carries the gradient all-reduce." }
---

[← Back to Contents](./README.md)

# Data Parallelism & DDP

> **The one-sentence version:** Give every GPU a full copy of the model and a different slice of the batch, average the gradients with an all-reduce during the backward pass, and take the same optimizer step everywhere — the result is exactly one large-batch step, and with the communication hidden behind the backward pass it scales almost linearly until the batch or the model gets too big.

Data parallelism is the default way to train on more than one GPU, and every larger scheme in this part keeps a data-parallel dimension on the outside. It needs no change to the model, only to how gradients are combined.

## The idea

With $W$ GPUs and a global batch of $B$ examples, rank $r$ computes the gradient $g_r$ of the mean loss over its $B/W$ examples. The mean over the whole batch is the mean of the per-rank gradients:

$$g = \frac{1}{B}\sum_{i=1}^{B}\nabla \ell_i = \frac{1}{W}\sum_{r=1}^{W} g_r .$$

So one all-reduce (sum, then divide by $W$) gives every rank the full-batch gradient, and because every rank starts with the same weights and applies the same optimizer to the same gradient, the replicas stay identical without ever exchanging weights.

<figure class="algo" data-intro="One step of data-parallel training on W ranks. Only the gradient average is communicated; the optimizer state is replicated and evolves identically everywhere.">
<figcaption><span class="algo-no">Algorithm 16.1</span><span class="algo-title">Data-parallel training step (DDP semantics)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>rank r of W; replica θ identical on all ranks; this rank's shard (xᵣ, yᵣ) of the global batch</div>
<ol class="algo-lines">
<li data-note="At construction DDP broadcasts rank 0's parameters and buffers, so replicas start identical even if each rank initialised differently.">once: broadcast θ from rank 0</li>
<li data-note="Each rank runs the ordinary forward pass on its own micro-batch. Nothing is communicated.">L ← loss(f(xᵣ; θ), yᵣ)</li>
<li data-note="As backward produces gradients, DDP groups them into buckets (25 MiB by default, in reverse layer order). When every gradient in a bucket is ready, its all-reduce starts asynchronously — overlapping with the rest of backward.">backward; for each bucket when ready: async all-reduce</li>
<li data-note="Before the optimizer runs, DDP waits for all outstanding all-reduces and divides by W so the gradient is a mean over the global batch.">wait for all buckets; g ← g / W</li>
<li data-note="Every rank applies the same update to the same weights with the same optimizer state: the replicas remain bit-identical without exchanging weights.">θ ← optimizer step(θ, g) <span class="cm">▷ identical on every rank</span></li>
</ol>
</div>
<div class="algo-note"></div>
</div>
</figure>

## Verifying the equivalence

Four processes, each with its own random initialisation and a quarter of a 64-example batch, trained for five steps with SGD and momentum under DDP — compared with one process training on all 64 examples:

```python
import os, tempfile, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

def data():
    g = torch.Generator().manual_seed(42)
    X = torch.randn(64, 16, generator=g)
    return X, X.sum(1, keepdim=True).sin()

def single_process(steps=5):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9); X, Y = data()
    for _ in range(steps):
        loss = nn.functional.mse_loss(m(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    return torch.cat([p.detach().flatten() for p in m.parameters()])

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    torch.manual_seed(rank)                                    # a different init on every rank...
    model = DDP(nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 1)))   # ...replaced by rank 0's
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    X, Y = data()
    shard = slice(rank * 64 // world, (rank + 1) * 64 // world)  # this rank's 16 examples
    for _ in range(5):
        loss = nn.functional.mse_loss(model(X[shard]), Y[shard])
        opt.zero_grad(); loss.backward(); opt.step()           # backward averages gradients across ranks
    flat = torch.cat([p.detach().flatten() for p in model.parameters()])
    replicas = [torch.empty_like(flat) for _ in range(world)]; dist.all_gather(replicas, flat)
    if rank == 0:
        print(f"max difference between the 4 replicas after 5 steps: {max((p - flat).abs().max().item() for p in replicas):.1e}")
        print(f"max difference from one process on all 64 examples:   {(flat - single_process()).abs().max().item():.1e}")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4, os.path.join(tempfile.mkdtemp(), "store")), nprocs=4)
```

```text
max difference between the 4 replicas after 5 steps: 0.0e+00
max difference from one process on all 64 examples:   6.0e-08
```

The replicas are bit-identical, and the result matches single-process training up to floating-point summation order. Two consequences: data parallelism changes the *batch size*, so everything in Chapter 8 applies (learning-rate scaling, the critical batch); and anything computed per rank rather than over the global batch is *not* equivalent — BatchNorm statistics (use SyncBatchNorm if per-GPU batches are small), losses normalised per rank when ranks hold different numbers of tokens (normalise by the global token count instead, Chapter 3), and random augmentations, which should differ per rank.

## How DDP hides communication

A naive implementation would finish the backward pass and then all-reduce every gradient — leaving the GPU idle during communication. PyTorch's `DistributedDataParallel` (Li et al., 2020) instead registers a hook on every parameter. Gradients are grouped into **buckets** in reverse order of the parameters (roughly the order backward produces them), and as soon as every gradient in a bucket has been computed, an asynchronous all-reduce for that bucket starts while backward continues with earlier layers. Only the last bucket's communication is exposed.

```python
import os, tempfile, contextlib, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    torch.manual_seed(0)
    model = DDP(nn.Sequential(*[nn.Linear(512, 512) for _ in range(8)]), bucket_cap_mb=2)  # 8 × 1 MiB of weights
    calls = []
    def counting_hook(state, bucket):                          # a communication hook that logs, then all-reduces
        calls.append((bucket.index(), bucket.buffer().numel() * 4 / 2**20))
        return default_hooks.allreduce_hook(None, bucket)
    model.register_comm_hook(None, counting_hook)
    x = torch.randn(4, 512)
    model(x).sum().backward()                                  # buckets are re-ordered after the first iteration
    calls.clear(); model(x).sum().backward()
    if rank == 0:
        print("one backward pass:", ", ".join(f"bucket {i} ({mb:.1f} MiB)" for i, mb in calls))
    for use_no_sync in (False, True):
        calls.clear()
        for micro in range(4):                                 # gradient accumulation over 4 micro-batches
            skip = use_no_sync and micro < 3
            with model.no_sync() if skip else contextlib.nullcontext():
                model(x).sum().backward()
        if rank == 0:
            print(f"4 micro-batches {'with   ' if use_no_sync else 'without'} no_sync: {len(calls):2d} bucket all-reduces")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(2, os.path.join(tempfile.mkdtemp(), "store")), nprocs=2)
```

```text
one backward pass: bucket 0 (2.0 MiB), bucket 1 (2.0 MiB), bucket 2 (2.0 MiB), bucket 3 (2.0 MiB)
4 micro-batches without no_sync: 16 bucket all-reduces
4 micro-batches with    no_sync:  4 bucket all-reduces
```

Bucket 0 holds the *last* layers' gradients — the first ones backward produces — so its all-reduce starts while the earlier layers are still being differentiated. The bucket size is a trade-off: small buckets start communicating sooner but pay more per-message latency (Chapter 15); 25 MiB is the default.

**Gradient accumulation** with DDP needs care: by default every backward all-reduces. Wrapping all but the last micro-batch in `model.no_sync()` lets gradients accumulate locally and communicates once — a quarter of the traffic here. Without it, accumulation still gives the right answer, just slower.

{% include tech.html id="ddp" %}

## Launching: torchrun

A data-parallel job is one process per GPU. `torchrun` starts them and sets `RANK`, `LOCAL_RANK` and `WORLD_SIZE`; the script reads them:

```python
# no-run: train_ddp.py — launch with  torchrun --nproc_per_node=8 train_ddp.py
import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

dist.init_process_group("nccl")                                # reads RANK / WORLD_SIZE / MASTER_ADDR from env
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
torch.manual_seed(0)                                           # same init everywhere (DDP also broadcasts)

model = build_model().cuda()
model = DDP(model, device_ids=[local_rank])                    # optional: gradient_as_bucket_view=True saves memory
model = torch.compile(model)                                   # compile after wrapping
sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True)
loader = DataLoader(train_ds, batch_size=per_gpu_batch, sampler=sampler, num_workers=8, pin_memory=True)
opt = torch.optim.AdamW(model.parameters(), lr=base_lr * dist.get_world_size() ** 0.5)  # Ch 8 scaling rule

for epoch in range(epochs):
    sampler.set_epoch(epoch)                                   # different shuffle each epoch (Ch 10)
    for x, y in loader:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if dist.get_rank() == 0:                                   # one rank writes checkpoints and logs
        torch.save(model.module.state_dict(), f"ckpt_{epoch}.pt")
    dist.barrier()
dist.destroy_process_group()
```

For several nodes, run the same command on each with `--nnodes=N --rdzv-backend=c10d --rdzv-endpoint=host:port` (a cluster scheduler such as Slurm or Kubernetes usually does this). Seeds deserve thought: model initialisation should agree across ranks (or rely on DDP's broadcast), while data shuffling must agree (the sampler's shared seed) and augmentation randomness should differ.

## Making communication cheaper

- **Overlap** is the main tool, and it is automatic. What remains exposed is the last bucket plus any gap after backward.
- **BF16 gradients.** A communication hook (`default_hooks.bf16_compress_hook`) casts each bucket to BF16 before the all-reduce — half the bytes. Training in BF16 autocast with FP32 parameters otherwise all-reduces FP32 gradients.
- **Gradient compression.** PowerSGD (Vogels et al., 2019) all-reduces a low-rank approximation of each gradient matrix with error feedback; it saves a lot of bandwidth on slow networks but costs compute and some tuning. 1-bit Adam and similar schemes exist; most large runs on fast networks do not use them.
- **Hierarchical all-reduce** — reduce within the node over NVLink, all-reduce across nodes, broadcast within the node — is what NCCL already does for you.
- **Communicate less often**: local SGD and DiLoCo let replicas train independently for many steps and synchronise rarely (Chapter 39).

## Evaluation and logging

Evaluate on all ranks with a `DistributedSampler` over the validation set and all-reduce the *counts* (correct predictions, examples, summed loss), not the per-rank averages, so that ranks with different numbers of examples are weighted correctly — and remember that the sampler may pad the dataset by repeating a few samples. Log from rank 0 only; write checkpoints from rank 0 only (or use distributed checkpointing, Chapter 22).

## Where data parallelism stops

Data parallelism scales the batch, not the model, so it runs out in three ways:

1. **The model does not fit** on one GPU: each rank holds the full 16 bytes per parameter (Chapter 12). Sharding the states across ranks fixes this without changing the algorithm — ZeRO and FSDP, next chapter.
2. **The batch exceeds the critical batch size** (Chapter 8): more ranks means more examples per step but no fewer steps. Beyond this, more GPUs must split the model instead — tensor, pipeline and context parallelism (Chapters 18–19).
3. **Communication cannot be hidden**: when the per-GPU compute time of the backward pass is shorter than the gradient all-reduce — small models, slow networks — scaling efficiency drops. The ratio is roughly (6N × tokens per GPU / peak FLOP/s) against (2 × 2N bytes / network bandwidth): more tokens per GPU per step helps.

## Key Takeaways

- Data parallelism = replicate the model, shard the batch, average gradients, step identically. It is exactly a large-batch step (up to summation order).
- DDP buckets gradients in reverse order and all-reduces each bucket as soon as it is ready, overlapping communication with backward.
- Use `no_sync()` for all but the last micro-batch when accumulating gradients.
- Launch one process per GPU with `torchrun`; set the sampler's epoch; log and save on rank 0.
- Per-rank statistics (BatchNorm, per-rank loss normalisation, metrics) are not global: use SyncBN, global token counts and all-reduced counts.
- Data parallelism stops scaling at the critical batch size or when the model does not fit; the next chapters split the model.

## Check Yourself

<details class="check"><summary>Why does DDP not need to synchronise the weights after each step?</summary><p>All replicas start from identical weights (DDP broadcasts rank 0's at construction), receive the identical averaged gradient, and run the identical deterministic optimizer, so they compute identical updates. Only the gradients need to be communicated.</p></details>

<details class="check"><summary>A language model is trained with DDP on 8 GPUs; each rank's loss is the mean over its own non-padding tokens, and ranks hold different numbers of tokens. Is the averaged gradient the full-batch gradient?</summary><p>No. Averaging per-rank means weights each rank equally, so tokens on ranks with fewer tokens count more. Normalise each rank's summed loss by the global token count (all-reduce the count first), or equivalently weight each rank's mean by its share of tokens.</p></details>

<details class="check"><summary>DDP training of a 100M-parameter model on 64 GPUs across 8 nodes is only 40 % faster than on 8 GPUs in one node. Why, and what would help?</summary><p>With a small model each GPU's backward pass is short, so the gradient all-reduce over the slower inter-node network can no longer be hidden; the larger batch may also be past the critical batch size. More tokens per GPU per step (larger per-GPU batch), BF16 gradient compression or fewer synchronisations (gradient accumulation with no_sync, local SGD) help — or simply use fewer GPUs for longer.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| PyTorch Distributed: Experiences on Accelerating Data Parallel Training | Li et al. (Meta), 2020 | [arXiv:2006.15704](https://arxiv.org/abs/2006.15704) | DDP design: bucketing, overlap, no_sync |
| DistributedDataParallel documentation | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/notes/ddp.html) | DDP internals and options |
| torchrun (elastic launch) | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/elastic/run.html) | Launching single- and multi-node jobs |
| DDP communication hooks | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/ddp_comm_hooks.html) | BF16 compression, PowerSGD |
| PowerSGD: Practical Low-Rank Gradient Compression | Vogels et al., 2019 | [arXiv:1905.13727](https://arxiv.org/abs/1905.13727) | Low-rank gradient compression with error feedback |
| Horovod: fast and easy distributed deep learning in TensorFlow | Sergeev & Del Balso (Uber), 2018 | [arXiv:1802.05799](https://arxiv.org/abs/1802.05799) | Ring all-reduce for data-parallel training |
| Accurate, Large Minibatch SGD | Goyal et al., 2017 | [arXiv:1706.02677](https://arxiv.org/abs/1706.02677) | Data-parallel pitfalls: loss normalisation, BN, shuffling |

---

**Next:** [Chapter 17 — ZeRO & FSDP](17_zero_and_fsdp.md) — data parallelism without the redundant copies.

[← Back to Contents](./README.md)
