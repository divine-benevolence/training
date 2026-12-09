---
title: "Composing N-D Parallelism"
description: "Putting data, FSDP, tensor, sequence, context, pipeline and expert parallelism together: the device mesh and how rank order maps parallel dimensions onto NVLink and the network (run across eight processes), a step-by-step procedure for choosing a layout, the layouts of Llama 3 405B and DeepSeek-V3, and a planner that checks memory, bubbles and communication for real model shapes."
related:
  - { id: chips-systems, why: "Nodes, racks and network topology the layout maps onto." }
  - { id: lm-pretrain, why: "Parallel layouts of published pre-training runs." }
---

[← Back to Contents](./README.md)

# Composing N-D Parallelism

> **The one-sentence version:** Large runs combine several parallelisms on a multi-dimensional grid of GPUs — tensor (and sequence) parallelism innermost on NVLink, then context and expert parallelism, pipeline stages across nodes, and data parallelism (usually sharded) outermost — chosen so that each dimension's communication runs on links fast enough for it and the global batch stays below the critical size.

Each previous chapter solved one problem. Data parallelism scales throughput but not model size; FSDP scales model size but its communication does not shrink; tensor parallelism splits layers but needs NVLink; pipelines cross nodes but cost a bubble and need many micro-batches; context parallelism handles long sequences; expert parallelism handles MoE. A real 10,000-GPU run uses four or five of them at once. This chapter is about how they fit together.

## The device mesh

Arrange the $G$ GPUs as an n-dimensional grid with one axis per parallelism: $G = \text{DP} \times \text{PP} \times \text{CP} \times \text{TP}$ (with EP usually folded into the data-parallel axes for the expert layers). Each GPU has a coordinate; for each axis, the GPUs that differ only in that coordinate form a **process group**, and that parallelism's collectives run inside it. PyTorch's `DeviceMesh` builds the groups:

<figure class="plate" data-plate="mesh" data-states="TP groups|PP groups|DP groups"><div class="fig"></div><figcaption><span class="fg-no">Plate 21.1</span>32 GPUs in four 8-GPU nodes arranged as a (DP = 2) × (PP = 2) × (TP = 8) mesh. Tensor-parallel groups are the 8 GPUs of a node, so their per-layer all-reduces stay on NVLink. Pipeline groups pair the same TP position on two nodes; data-parallel groups pair whole pipeline replicas.</figcaption></figure>

```python
import os, tempfile, torch, torch.distributed as dist, torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("dp", "pp", "tp"))   # outermost → innermost
    coord = mesh.get_coordinate()
    groups = {d: mesh[d].mesh.tolist() for d in ("dp", "pp", "tp")}
    x = torch.tensor([float(rank)])
    dist.all_reduce(x, group=mesh["tp"].get_group())                # a collective over the TP group only
    rows = [None] * world if rank == 0 else None
    dist.gather_object((rank, coord, groups, x.item()), rows, dst=0)
    if rank == 0:
        for r, c, g, s in rows:
            print(f"rank {r}: (dp,pp,tp)={tuple(c)}  tp {g['tp']}  pp {g['pp']}  dp {g['dp']}  all-reduce over tp: {s:.0f}")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(8, os.path.join(tempfile.mkdtemp(), "store")), nprocs=8)
```

```text
rank 0: (dp,pp,tp)=(0, 0, 0)  tp [0, 1]  pp [0, 2]  dp [0, 4]  all-reduce over tp: 1
rank 1: (dp,pp,tp)=(0, 0, 1)  tp [0, 1]  pp [1, 3]  dp [1, 5]  all-reduce over tp: 1
rank 2: (dp,pp,tp)=(0, 1, 0)  tp [2, 3]  pp [0, 2]  dp [2, 6]  all-reduce over tp: 5
rank 3: (dp,pp,tp)=(0, 1, 1)  tp [2, 3]  pp [1, 3]  dp [3, 7]  all-reduce over tp: 5
rank 4: (dp,pp,tp)=(1, 0, 0)  tp [4, 5]  pp [4, 6]  dp [0, 4]  all-reduce over tp: 9
rank 5: (dp,pp,tp)=(1, 0, 1)  tp [4, 5]  pp [5, 7]  dp [1, 5]  all-reduce over tp: 9
rank 6: (dp,pp,tp)=(1, 1, 0)  tp [6, 7]  pp [4, 6]  dp [2, 6]  all-reduce over tp: 13
rank 7: (dp,pp,tp)=(1, 1, 1)  tp [6, 7]  pp [5, 7]  dp [3, 7]  all-reduce over tp: 13
```

The rule that makes it work: **the last (innermost) axis varies fastest across consecutive ranks**, and consecutive ranks are GPUs in the same node. Putting TP last keeps its groups inside a node — ranks 0 and 1, 2 and 3 here. Pipeline groups stride further, data-parallel groups furthest. The order is a statement about bandwidth: from innermost to outermost, each axis's communication can tolerate slower links than the one before.

{% include tech.html id="device-mesh" %}

## Which axis where

| Axis | Communication | Volume per step | Tolerates | Place |
|---|---|---|---|---|
| TP (+ SP) | all-reduce / RS + AG of activations, 4 per layer, blocking | very high | nothing slower than NVLink | innermost, ≤ NVLink domain |
| CP | K/V blocks per attention, overlappable | high for long sequences | NVLink, or fast network with overlap | next to TP |
| EP | 2 all-to-alls per MoE layer, overlappable with tricks | high | NVLink domain ideally; node-limited routing across | within node or rack |
| PP | point-to-point activations per micro-batch | low | the network | across nodes |
| DP / FSDP | gradient all-reduce or RS + AG of parameters, overlappable | proportional to parameters | the network, with overlap | outermost |

## A procedure for choosing a layout

1. **Start from the model and sequence length.** Compute model-state and activation memory (Chapter 12) for one micro-batch.
2. **If it fits on one GPU with FSDP** across a reasonable number of GPUs (states/N plus activations, with selective checkpointing), use FSDP alone. This covers most runs up to ~30B parameters on up to a few hundred GPUs.
3. **Add TP within the node** (2, 4 or 8) when activations or the unsharded working set of a layer do not fit, or when FSDP's communication cannot hide behind compute. TP shrinks the per-GPU working set, which allows larger micro-batches and fewer parameter gathers; always enable sequence parallelism with it.
4. **Add CP** for sequences beyond ~32K tokens (long-context phases).
5. **Add PP across nodes** when the model still does not fit, or when the cluster is so large that FSDP's all-gathers over thousands of GPUs become latency-bound. Choose micro-batches $m \geq 4 \times$ PP (or interleave) and balance the stages.
6. **For MoE, add EP** for the expert layers, within a node or rack where possible.
7. **Data parallelism takes the remaining factor** — and its degree times micro-batches times micro-batch size is the global batch. Check that against the critical batch size (Chapter 8). If the global batch is too large, increase model parallelism instead of DP; if too small for the pipeline's micro-batches, reduce PP.
8. **Measure.** Estimate, then profile a few steps of each candidate. Layouts within 10 % on paper often differ more in practice.

The planner applies these checks for real model shapes and GPUs: divisibility, memory per GPU, bubble, per-step communication per axis, and whether TP leaves the node.

<div class="lab" data-lab="planner"></div>

## Layouts of real runs

| Run | GPUs | Layout | Notes |
|---|---|---|---|
| Llama 3 405B, 8K context | 8,192 H100 | TP 8 × PP 16 × DP 64 (FSDP), CP 1 | 16 M-token batches, ~43 % MFU |
| Llama 3 405B, 8K context | 16,384 H100 | TP 8 × PP 16 × DP 128 | ~41 % MFU |
| Llama 3 405B, 128K context | 16,384 H100 | TP 8 × CP 16 × PP 16 × DP 8 | ~38 % MFU |
| DeepSeek-V3 (MoE) | 2,048 H800 | PP 16 (DualPipe) × EP 64 × ZeRO-1 DP; no TP | Custom all-to-all, FP8 |
| Typical 7–13B fine-tune | 8–64 GPUs | FSDP only (or HSDP) | Simplest; checkpointing as needed |
| Typical 70B fine-tune | 32–128 GPUs | TP 8 × FSDP | TP inside nodes |

Two patterns stand out. Dense frontier runs keep TP at the node size and use FSDP on the outside, with PP in between once the cluster reaches thousands of GPUs. And the MoE run drops TP entirely, because expert parallelism already splits most of the parameters and its all-to-all needs the intra-node bandwidth.

## Software that composes

- **Megatron-Core** (NVIDIA) implements TP, SP, PP (including interleaved and zero-bubble variants), CP, EP and distributed optimizers with fine control, and underlies NeMo and many other stacks.
- **TorchTitan** (PyTorch) composes FSDP2, TP/SP (DTensor), PP (`torch.distributed.pipelining`), CP and EP on one `DeviceMesh` in a compact, readable code base, with `torch.compile` and Float8 support (Liang et al., 2024).
- **DeepSpeed** focuses on ZeRO (with offload and ZeRO++), adding pipeline and Ulysses sequence parallelism.
- **JAX** expresses all of this as sharding annotations on a mesh (GSPMD / `shard_map`), and the XLA compiler inserts the collectives — the same ideas, with the compiler doing the bookkeeping.

The Hugging Face "Ultra-Scale Playbook" (2025) benchmarked thousands of layouts across these dimensions and is a good companion to this chapter.

## Key Takeaways

- A device mesh assigns every GPU a coordinate per parallel axis; each axis's collectives run in its own process groups.
- Order axes by bandwidth need: TP innermost (inside NVLink), then CP and EP, PP across nodes, DP/FSDP outermost.
- Start with FSDP; add TP in-node for activations and working-set size, CP for long sequences, PP across nodes for the largest models, EP for MoE.
- The DP degree times the micro-batches sets the global batch: keep it below the critical batch size and above what the pipeline needs.
- Llama 3 405B ran TP 8 × PP 16 × FSDP 64–128 (adding CP 16 for 128K context); DeepSeek-V3 ran PP × EP × ZeRO-1 without TP.

## Check Yourself

<details class="check"><summary>A mesh is built as (tp=8, dp=16) instead of (dp=16, tp=8) on 16 nodes of 8 GPUs. What goes wrong?</summary><p>With TP as the outer axis, consecutive ranks — the GPUs in one node — form data-parallel groups, and each TP group spans 8 different nodes. The latency-critical TP all-reduces then cross the inter-node network on every layer, and throughput collapses.</p></details>

<details class="check"><summary>A 405B dense model must train on 2,048 GPUs with a global batch of at most 4 M tokens at sequence length 8,192. With TP = 8 and PP = 16, what is the DP degree and how many micro-batches does each pipeline get with micro-batch size 1? Is the bubble acceptable?</summary><p>DP = 2048 / (8 × 16) = 16. 4 M tokens = 512 sequences, so each pipeline gets 512 / 16 = 32 micro-batches. Bubble = 15 / (32 + 15) ≈ 32 % — too high; use an interleaved schedule (v = 2–4) or zero-bubble scheduling, or reduce PP if memory allows.</p></details>

<details class="check"><summary>Why did DeepSeek-V3 not use tensor parallelism?</summary><p>Expert parallelism already spread the bulk of the parameters (the experts) across GPUs, and the remaining dense parts were small enough to replicate or shard with ZeRO-1; avoiding TP saved its blocking all-reduces and left the intra-node NVLink bandwidth for the expert all-to-all traffic, which they overlapped with computation through DualPipe.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM | Narayanan et al. (NVIDIA), 2021 | [arXiv:2104.04473](https://arxiv.org/abs/2104.04473) | PTD-P: combining TP, PP and DP; rank ordering |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | 4D layout for 405B, MFU per configuration |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | PP × EP × ZeRO-1 without TP |
| TorchTitan | Liang et al. (Meta), 2024 | [arXiv:2410.06511](https://arxiv.org/abs/2410.06511) | Composable 4D parallelism on DeviceMesh |
| The Ultra-Scale Playbook: Training LLMs on GPU Clusters | Hugging Face, 2025 | [huggingface.co](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Empirical comparison of layouts |
| GSPMD: General and Scalable Parallelization for ML Computation Graphs | Xu et al. (Google), 2021 | [arXiv:2105.04663](https://arxiv.org/abs/2105.04663) | Sharding annotations and compiler-inserted collectives |
| DeviceMesh documentation | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html) | init_device_mesh and process groups |

---

**Next:** [Chapter 22 — Checkpointing & Fault Tolerance](22_checkpointing_and_fault_tolerance.md) — surviving the failures that large runs guarantee.

[← Back to Contents](./README.md)
