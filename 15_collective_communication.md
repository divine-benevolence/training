---
title: "Collective Communication"
description: "The communication primitives every multi-GPU technique is built from — broadcast, all-reduce, reduce-scatter, all-gather, all-to-all, send/recv — run for real across four processes; the ring all-reduce built by hand from point-to-point messages; the α–β cost model and bus bandwidth; NVLink, NVSwitch, InfiniBand and RoCE; and how NCCL picks rings, trees and in-network reduction."
related:
  - { id: chips-interconnect, why: "NVLink, NVSwitch, InfiniBand and scale-out networks in depth." }
  - { id: chips-systems, why: "How GPUs are wired into nodes, racks and clusters." }
---

[← Back to Contents](./README.md)

# Collective Communication

> **The one-sentence version:** Multi-GPU training is built from a handful of collective operations — all-reduce for data parallelism, reduce-scatter and all-gather for sharding, all-to-all for experts, send/recv for pipelines — and a bandwidth-optimal all-reduce moves about twice the buffer size per GPU no matter how many GPUs there are, which is why it scales.

Every parallelism strategy in Part III is a choice about what to split across GPUs and which collective stitches the pieces back together. This chapter is the vocabulary and the arithmetic: what each collective does, what it costs, and what the hardware underneath provides.

## The primitives

<figure class="plate" data-plate="collectives"><div class="fig"></div><figcaption><span class="fg-no">Plate 15.1</span>The collective operations on four ranks. Each coloured block is one rank's contribution; a stack means a sum. All-reduce is equivalent to a reduce-scatter followed by an all-gather — the decomposition that ZeRO and FSDP exploit.</figcaption></figure>

| Collective | Before → after | Bytes sent per rank (buffer M, n ranks) | Used by |
|---|---|---|---|
| Broadcast | one rank's tensor → all ranks | M (pipelined) | Initial weights, configs |
| All-reduce | each has a tensor → each has the sum | 2(n−1)/n · M | DDP gradients (Ch 16), tensor-parallel outputs (Ch 18) |
| Reduce-scatter | each has a tensor → each has 1/n of the sum | (n−1)/n · M | ZeRO/FSDP gradients (Ch 17), sequence parallelism |
| All-gather | each has 1/n → each has the whole | (n−1)/n · M | FSDP parameters, sequence parallelism |
| All-to-all | each has n chunks → chunk j goes to rank j | (n−1)/n · M | Expert parallelism (Ch 20), Ulysses context parallelism |
| Send / recv | point to point | M | Pipeline parallelism (Ch 19), ring attention |

These are real operations you can run on a laptop. PyTorch's `torch.distributed` provides them over NCCL (GPUs), Gloo (CPUs) and other backends with the same API. Four CPU processes, Gloo backend:

```python
import os, tempfile, torch, torch.distributed as dist, torch.multiprocessing as mp

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    x = torch.arange(4, dtype=torch.float32) + 10 * rank            # rank r holds [10r, 10r+1, 10r+2, 10r+3]
    results = {"input": x.tolist()}
    b = x.clone(); dist.broadcast(b, src=0); results["broadcast from 0"] = b.tolist()
    s = x.clone(); dist.all_reduce(s, op=dist.ReduceOp.SUM); results["all_reduce"] = s.tolist()
    rs = torch.empty(1); dist.reduce_scatter_tensor(rs, x); results["reduce_scatter"] = rs.tolist()
    ag = torch.empty(world); dist.all_gather_into_tensor(ag, x[rank:rank + 1].contiguous()); results["all_gather of x[rank]"] = ag.tolist()
    a2a = torch.empty(4); dist.all_to_all_single(a2a, x); results["all_to_all"] = a2a.tolist()
    table = [None] * world if rank == 0 else None
    dist.gather_object(results, table, dst=0)                       # collect everything on rank 0 to print in order
    if rank == 0:
        for key in table[0]:
            print(f"{key:22s}" + "  ".join(f"r{r}: {str([int(v) for v in table[r][key]]):18s}" for r in range(world)))
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4, os.path.join(tempfile.mkdtemp(), "store")), nprocs=4)
```

```text
input                 r0: [0, 1, 2, 3]        r1: [10, 11, 12, 13]    r2: [20, 21, 22, 23]    r3: [30, 31, 32, 33]  
broadcast from 0      r0: [0, 1, 2, 3]        r1: [0, 1, 2, 3]        r2: [0, 1, 2, 3]        r3: [0, 1, 2, 3]      
all_reduce            r0: [60, 64, 68, 72]    r1: [60, 64, 68, 72]    r2: [60, 64, 68, 72]    r3: [60, 64, 68, 72]  
reduce_scatter        r0: [60]                r1: [64]                r2: [68]                r3: [72]              
all_gather of x[rank] r0: [0, 11, 22, 33]     r1: [0, 11, 22, 33]     r2: [0, 11, 22, 33]     r3: [0, 11, 22, 33]   
all_to_all            r0: [0, 10, 20, 30]     r1: [1, 11, 21, 31]     r2: [2, 12, 22, 32]     r3: [3, 13, 23, 33]   
```

Read the rows as the plate: all-reduce gives everyone the elementwise sum; reduce-scatter gives rank $r$ only element $r$ of that sum; all-gather concatenates one element from each rank; all-to-all sends element $j$ of rank $r$ to position $r$ on rank $j$ — a transpose of the 4 × 4 matrix of (rank, element).

## The ring all-reduce

The naive all-reduce — everyone sends everything to rank 0, which sums and broadcasts — makes rank 0's link carry $2(n-1)M$ bytes. The **ring** algorithm (Patarasuk & Yuan, 2009; popularised for deep learning by Baidu in 2017) arranges the ranks in a ring and splits the buffer into $n$ chunks:

<figure class="algo" data-intro="Ring all-reduce on n ranks. Each step, every rank sends one chunk to its right neighbour and receives one from its left, so every link is busy and none is overloaded.">
<figcaption><span class="algo-no">Algorithm 15.1</span><span class="algo-title">Ring all-reduce (bandwidth-optimal)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>rank r of n in a ring, buffer x of M bytes</div>
<ol class="algo-lines">
<li data-note="The buffer is split into n equal chunks; chunk c will be fully reduced on one rank by the end of phase 1.">split x into chunks c₀ … c₍ₙ₋₁₎</li>
<li data-note="Phase 1 has n − 1 steps. All ranks act at once: each sends one chunk right and receives one from the left, so every link carries M/n bytes per step.">for k = 0 … n−2: <span class="cm">▷ reduce-scatter</span></li>
<li data-note="The chunk index moves backwards around the ring each step; the chunk a rank sends is the one it just added to (or its own, at k = 0).">  send c₍ᵣ₋ₖ₎ to rank r+1</li>
<li data-note="Adding the received partial sum to the local chunk extends the partial sum by one more rank's contribution. After n − 1 steps, rank r holds the complete sum of chunk r+1.">  receive into buf from rank r−1; c₍ᵣ₋ₖ₋₁₎ ← c₍ᵣ₋ₖ₋₁₎ + buf</li>
<li data-note="Phase 2 has another n − 1 steps that circulate the finished chunks, replacing instead of adding.">for k = 0 … n−2: <span class="cm">▷ all-gather</span></li>
<li data-note="After this phase every rank holds every fully reduced chunk.">  send c₍ᵣ₊₁₋ₖ₎ right; receive c₍ᵣ₋ₖ₎ from the left, replace</li>
<li data-note="Each rank sent 2(n − 1) chunks of M/n bytes: 2(n − 1)/n · M, which approaches 2M — independent of n.">return x <span class="cm">▷ sent 2(n−1)/n · M bytes per rank</span></li>
</ol>
</div>
<div class="algo-note"></div>
</div>
</figure>

<figure class="plate" data-plate="ring" data-states="start|RS 1|RS 2|RS 3|AG 1|AG 2|AG 3"><div class="fig"></div><figcaption><span class="fg-no">Plate 15.2</span>Ring all-reduce on four ranks, step by step. Each rank's chunks are coloured by which ranks' contributions they contain. After three reduce-scatter steps every rank owns one complete chunk; three all-gather steps copy the complete chunks everywhere.</figcaption></figure>

Built from nothing but sends and receives, it gives the same answer as the library call:

```python
import os, tempfile, torch, torch.distributed as dist, torch.multiprocessing as mp

def ring_all_reduce(t):
    r, n = dist.get_rank(), dist.get_world_size()
    chunks = list(t.chunk(n))                                       # views into t
    right, left = (r + 1) % n, (r - 1) % n
    def exchange(send_chunk, recv_like):
        buf = torch.empty_like(recv_like)
        ops = [dist.P2POp(dist.isend, send_chunk.clone(), right), dist.P2POp(dist.irecv, buf, left)]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        return buf
    for k in range(n - 1):                                          # reduce-scatter
        chunks[(r - k - 1) % n] += exchange(chunks[(r - k) % n], chunks[(r - k - 1) % n])
    for k in range(n - 1):                                          # all-gather
        chunks[(r - k) % n].copy_(exchange(chunks[(r + 1 - k) % n], chunks[(r - k) % n]))
    return t

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    g = torch.Generator().manual_seed(rank)
    x = torch.randn(1000, generator=g)                              # this rank's "gradient"
    mine = ring_all_reduce(x.clone())
    ref = x.clone(); dist.all_reduce(ref)
    ok = [None] * world if rank == 0 else None
    dist.gather_object(torch.allclose(mine, ref, atol=1e-5), ok, dst=0)
    if rank == 0:
        print(f"{world} ranks: hand-written ring matches dist.all_reduce on every rank: {all(ok)}")
        print(f"bytes sent per rank: {2 * (world - 1)} chunks × {x.numel() // world * 4} B = "
              f"{2 * (world - 1) * x.numel() // world * 4} B for a {x.numel() * 4} B buffer")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4, os.path.join(tempfile.mkdtemp(), "store")), nprocs=4)
```

```text
4 ranks: hand-written ring matches dist.all_reduce on every rank: True
bytes sent per rank: 6 chunks × 1000 B = 6000 B for a 4000 B buffer
```

{% include tech.html id="ring-allreduce" %}

## The cost model

The standard model charges each message a latency $\alpha$ plus its size divided by the link bandwidth $\beta$. For the ring all-reduce on $n$ ranks:

$$T_\text{ring} = 2(n-1)\Big(\alpha + \frac{M}{n\,\beta}\Big) \;\approx\; 2(n-1)\,\alpha + \frac{2M}{\beta}.$$

The bandwidth term barely depends on $n$ — the reason data parallelism scales. The latency term grows linearly with $n$, which hurts for small messages and very large rings. **Tree** algorithms (NCCL uses a double binary tree) need only $O(\log n)$ latency steps at the same asymptotic bandwidth, so NCCL picks trees for small messages and many nodes and rings for large messages within a node.

To compare measurements, NCCL's benchmarks report **bus bandwidth**: the algorithm bandwidth $M/T$ multiplied by the collective's traffic factor — $2(n-1)/n$ for all-reduce, $(n-1)/n$ for reduce-scatter and all-gather. Bus bandwidth is comparable to the hardware's link speed; a well-tuned 8-GPU H100 node reaches roughly 450 GB/s of all-reduce bus bandwidth over NVLink.

Drag the buffer size and rank count in the lab to see where latency or bandwidth dominates.

<div class="lab" data-lab="allreduce"></div>

## The hardware underneath

| Link | Bandwidth per GPU (each direction) | Scope |
|---|---|---|
| NVLink 4 + NVSwitch (H100, H200) | 450 GB/s | 8 GPUs in an HGX node |
| NVLink 5 + NVSwitch (B200, B300) | 900 GB/s | 8 GPUs per node; 72 in a GB200/GB300 NVL72 rack |
| AMD Infinity Fabric (MI300X, MI355X) | ~64 GB/s per peer link, fully connected 8 GPUs | node |
| PCIe Gen5 x16 | 64 GB/s | GPU ↔ CPU, NIC |
| InfiniBand NDR / RoCE 400G | 50 GB/s | node ↔ node, one NIC per GPU |
| InfiniBand XDR / 800G Ethernet | 100 GB/s | node ↔ node (Blackwell Ultra generation) |
| TPU ICI (v5p, Ironwood) | hundreds of GB/s per chip, 3D torus | thousands of chips per pod |

The structural fact is a cliff: inside an NVLink domain, bandwidth is roughly 10× what each GPU gets to the rest of the cluster. Parallelism layouts are designed around it (Chapter 21): put the most communication-hungry dimension — tensor parallelism — inside the NVLink domain, and send only gradient reductions and pipeline activations across the network. Rack-scale NVLink domains (72 GPUs in an NVL72) move the cliff outward, which is why they matter so much for large mixture-of-experts models.

Two hardware features change the arithmetic. **In-network reduction** (NVIDIA SHARP in InfiniBand switches, NVLink SHARP in NVSwitch) performs the sum inside the switch, so each GPU sends its data once instead of twice — up to twice the all-reduce bandwidth. And **GPUDirect RDMA** lets the NIC read and write GPU memory directly, without staging through host memory.

## NCCL in practice

NCCL (and AMD's RCCL) choose an algorithm (ring, tree, NVLS, CollNet/SHARP, PAT for large-scale all-gathers) and a protocol per call based on message size, topology and rank count. Things worth knowing:

- Communication runs on its own CUDA streams and uses some of the GPU's SMs — overlapping it with compute (Chapter 16) is not free.
- Many small collectives are latency-bound; frameworks **bucket** them into tens of megabytes.
- `NCCL_DEBUG=INFO` prints the topology and algorithm choices; `nccl-tests` (`all_reduce_perf`) measures achievable bus bandwidth on your cluster — run it before blaming your training code.
- Collectives are blocking in the sense that every rank must call them in the same order with matching shapes, or the job hangs (Chapter 14).

## Key Takeaways

- Six collectives cover all of multi-GPU training: broadcast, all-reduce, reduce-scatter, all-gather, all-to-all, send/recv.
- All-reduce = reduce-scatter + all-gather. The ring version sends 2(n−1)/n · M bytes per rank — about 2M regardless of n.
- Time ≈ latency × steps + bytes / bandwidth. Rings are bandwidth-optimal; trees cut latency for small messages.
- NVLink inside a node or rack is ~10× faster than the network between nodes; layouts are built around that cliff.
- Measure bus bandwidth with nccl-tests; bucket small messages; overlap communication with compute.

## Check Yourself

<details class="check"><summary>Doubling the number of GPUs from 64 to 128 for data-parallel training: does the time of the gradient all-reduce double?</summary><p>No. The ring all-reduce's bandwidth term is 2(n−1)/n · M / β, which is nearly constant (1.97 M/β versus 1.98 M/β). The latency term doubles, which matters for small buckets; trees and hierarchical algorithms keep it small at scale.</p></details>

<details class="check"><summary>Why can FSDP replace DDP's all-reduce by a reduce-scatter and an all-gather without sending more data?</summary><p>An all-reduce is a reduce-scatter followed by an all-gather, and costs the sum of their traffic. FSDP does the reduce-scatter on gradients (each rank keeps only its shard of the summed gradient) and the all-gather on parameters before they are needed — the same total bytes, rearranged in time.</p></details>

<details class="check"><summary>A collective benchmark shows 45 GB/s bus bandwidth for all-reduce across 16 nodes with 400 Gb/s NICs per GPU. Is that good?</summary><p>Yes, close to the line rate: 400 Gb/s is 50 GB/s per direction, so 45 GB/s bus bandwidth is about 90 % of the network's capability. Inside a node over NVLink you would expect roughly ten times more.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Bandwidth optimal all-reduce algorithms for clusters of workstations | Patarasuk & Yuan, 2009 | [JPDC](https://doi.org/10.1016/j.jpdc.2008.09.002) | The ring all-reduce |
| Optimization of Collective Communication Operations in MPICH | Thakur, Rabenseifner & Gropp, 2005 | [IJHPCA](https://doi.org/10.1177/1094342005051521) | α–β cost model, collective algorithms |
| NCCL documentation and nccl-tests | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) | Algorithms, bus bandwidth, environment variables |
| Demystifying NCCL | Hu et al., 2025 | [arXiv:2507.04786](https://arxiv.org/abs/2507.04786) | How NCCL selects protocols and algorithms |
| torch.distributed | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/distributed.html) | Collective API |
| NVIDIA NVLink and NVSwitch | NVIDIA | [nvidia.com](https://www.nvidia.com/en-us/data-center/nvlink/) | Link bandwidths |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | RoCE network for 24K-GPU training |

---

**Next:** [Chapter 16 — Data Parallelism & DDP](16_data_parallelism.md) — the first and simplest way to use more GPUs.

[← Back to Contents](./README.md)
