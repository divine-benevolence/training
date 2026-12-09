---
title: "Expert Parallelism & MoE Training"
description: "Training sparse mixture-of-experts models: the router and top-k gating, total versus active parameters, load balancing with auxiliary losses, capacity factors and token dropping, DeepSeek's auxiliary-loss-free bias balancing (simulated), expert parallelism with all-to-all dispatch and combine run across four processes, grouped GEMMs, node-limited routing and communication overlap, and the instabilities particular to MoE."
related:
  - { id: lm-moe, why: "MoE architectures from the modelling side." }
  - { id: mo-moe-inference, why: "Serving MoE models: expert placement and routing at inference." }
  - { id: chips-interconnect, why: "All-to-all bandwidth and rack-scale NVLink." }
---

[← Back to Contents](./README.md)

# Expert Parallelism & MoE Training

> **The one-sentence version:** A mixture-of-experts layer replaces one MLP by many and lets a learned router send each token to only a few of them, so total parameters grow without growing the compute per token; training it well means keeping the experts evenly loaded and moving tokens to whichever GPU holds their experts with two all-to-alls per layer, hidden behind computation.

Since 2024 most frontier language models have been mixtures of experts: DeepSeek-V3 (671 B parameters, 37 B active per token), Qwen3-235B-A22B, Llama 4, gpt-oss and many more. They train as fast per token as a dense model the size of their *active* parameters while storing the knowledge capacity of their *total* parameters. That combination brings two training problems a dense model does not have: load balance and token routing across GPUs.

## The MoE layer

An MoE layer has $E$ expert MLPs and a router — a linear layer producing a score per expert for every token. The token goes to the top-$k$ experts by score, and the layer's output is the gate-weighted sum of their outputs:

$$y = \sum_{i \in \text{top-}k(s(x))} g_i(x)\, \text{Expert}_i(x).$$

| Model | Experts (routed + shared) | Active per token | Total / active parameters |
|---|---|---|---|
| Mixtral 8×7B | 8, top-2 | 2 | 47 B / 13 B |
| DeepSeek-V3 | 256 + 1 shared, top-8 | 9 | 671 B / 37 B |
| Qwen3-235B-A22B | 128, top-8 | 8 | 235 B / 22 B |
| gpt-oss-120b | 128, top-4 | 4 | 117 B / 5.1 B |

The trend is toward many small ("fine-grained") experts with a large $k$, plus one or more always-active **shared experts** that learn what every token needs, leaving the routed experts to specialise (DeepSeekMoE; Dai et al., 2024).

## The load-balance problem

Left alone, a router collapses: experts that happen to be chosen early get better, get chosen more, and the rest starve. Collapse wastes parameters and, in expert-parallel training, makes the GPU holding the popular expert the bottleneck for everyone. A router with a mild bias toward one expert, on 4,096 tokens:

```python
import torch, torch.nn as nn
torch.manual_seed(0)
T, h, E, k = 4096, 64, 8, 2
x = torch.randn(T, h)
router = nn.Linear(h, E, bias=False)
with torch.no_grad():
    router.weight[0] += 1.2 * x.mean(0) / x.mean(0).norm()        # expert 0 is a little too attractive
probs = router(x).softmax(-1)
top_p, top_i = probs.topk(k, -1)
gates = top_p / top_p.sum(-1, keepdim=True)                        # renormalised gate weights
load = torch.bincount(top_i.flatten(), minlength=E)
print(f"assignments per expert: {load.tolist()}   (balanced: {T * k // E} each)")

f = load.float() / (T * k)                                         # fraction of assignments per expert
P = probs.mean(0)                                                  # mean router probability per expert
print(f"Switch auxiliary loss E·Σ fᵢPᵢ = {(E * (f * P).sum()).item():.3f}   (1.0 when balanced)")

capacity = int(1.25 * T * k / E)                                   # capacity factor 1.25
dropped = (load - load.clamp(max=capacity)).sum().item()
print(f"capacity {capacity} per expert: {dropped} of {T * k} assignments dropped")

bias, speed = torch.zeros(E), 0.002                                # auxiliary-loss-free balancing (DeepSeek-V3)
for it in range(201):
    chosen = (probs + bias).topk(k, -1).indices                    # the bias steers selection only
    l = torch.bincount(chosen.flatten(), minlength=E).float()
    if it in (0, 10, 50, 200):
        print(f"bias step {it:3d}: busiest expert at {(l.max() / l.mean()).item():.2f}× the mean load")
    bias += speed * torch.sign(l.mean() - l)                       # under-loaded experts become more attractive
```

```text
assignments per expert: [1741, 879, 857, 1001, 909, 929, 1011, 865]   (balanced: 1024 each)
Switch auxiliary loss E·Σ fᵢPᵢ = 1.057   (1.0 when balanced)
capacity 1280 per expert: 461 of 8192 assignments dropped
bias step   0: busiest expert at 1.70× the mean load
bias step  10: busiest expert at 1.47× the mean load
bias step  50: busiest expert at 1.02× the mean load
bias step 200: busiest expert at 1.02× the mean load
```

Three tools appear here, and real training uses one or more of them:

- **Auxiliary loss.** Add $\alpha \cdot E \sum_i f_i P_i$ to the loss (Switch Transformer; Fedus et al., 2021), where $f_i$ is the fraction of tokens routed to expert $i$ and $P_i$ the mean router probability for it. Its gradient pushes probability away from over-used experts. The coefficient is a compromise: too large and it overrides what the router should learn, too small and it does not balance. Values around 0.01 (per layer) are common.
- **Capacity factor.** Give each expert a fixed buffer of $c \cdot Tk/E$ token slots; tokens beyond it are **dropped** (they skip the layer through the residual connection). Fixed shapes are easy to implement and fast, but dropped tokens are lost learning. **Dropless** MoE (MegaBlocks; Gale et al., 2023) uses block-sparse or grouped matrix multiplies that handle any number of tokens per expert, and is now the norm.
- **Auxiliary-loss-free balancing** (DeepSeek-V3; Wang et al., 2024). Add a per-expert bias to the routing scores *for selection only* — gate values still come from the unbiased scores — and after each step nudge it up for under-loaded experts and down for over-loaded ones. The simulation shows it flattening the load within tens of steps without touching the loss. DeepSeek-V3 kept a very small sequence-level auxiliary loss as a safeguard.

{% include tech.html id="load-balance" %}

## Expert parallelism

An MoE model's total parameters do not fit on one GPU, and replicating 256 experts everywhere would be wasteful. **Expert parallelism** (EP) places different experts on different GPUs — with 64-way EP, each GPU holds four of DeepSeek-V3's 256 routed experts per layer. Attention and the router run data-parallel as usual; at each MoE layer, every GPU sends each of its tokens to the GPU holding the chosen expert (**dispatch**, an all-to-all), the experts run on whatever tokens arrived, and a second all-to-all sends the results back (**combine**):

```python
import os, tempfile, torch, torch.distributed as dist, torch.multiprocessing as mp

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    E, h, T = 8, 16, 64                                        # 8 experts, 2 per rank; 64 tokens per rank
    per = E // world
    torch.manual_seed(0)
    W = torch.randn(E, h, h) / h ** 0.5                        # all experts (built everywhere only for checking)
    W_router = torch.randn(h, E)
    mine = W[rank * per:(rank + 1) * per]                      # the experts this rank owns
    x = torch.randn(T, h, generator=torch.Generator().manual_seed(100 + rank))   # this rank's tokens
    expert = (x @ W_router).argmax(-1)                         # top-1 routing for simplicity
    order = expert.argsort(stable=True)                        # group tokens by expert, i.e. by destination
    send = torch.bincount(expert[order] // per, minlength=world)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)                         # 1. tell every rank how many tokens to expect
    s, r = send.tolist(), recv.tolist()
    tokens = torch.empty(sum(r), h); dist.all_to_all_single(tokens, x[order], r, s)          # 2. dispatch
    ids = torch.empty(sum(r), dtype=torch.long); dist.all_to_all_single(ids, expert[order], r, s)
    out = torch.einsum("th,thk->tk", tokens, mine[ids - rank * per])                         # 3. run local experts
    back = torch.empty(T, h); dist.all_to_all_single(back, out, s, r)                        # 4. combine
    y = torch.empty_like(back); y[order] = back                # restore the original token order
    err = torch.tensor((y - torch.einsum("th,thk->tk", x, W[expert])).abs().max().item())
    dist.all_reduce(err, op=dist.ReduceOp.MAX)
    loads = [None] * world if rank == 0 else None
    dist.gather_object(sum(r), loads, dst=0)
    if rank == 0:
        print(f"tokens processed per rank: {loads} (64 each if balanced); max error vs dense computation {err:.1e}")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4, os.path.join(tempfile.mkdtemp(), "store")), nprocs=4)
```

```text
tokens processed per rank: [90, 64, 19, 83] (64 each if balanced); max error vs dense computation 0.0e+00
```

The answer is exact, and the per-rank token counts show why balance is a *systems* problem: the step waits for the busiest GPU, and with an untrained router one rank here does more than four times the work of another.

{% include tech.html id="expert-parallel" %}

## Making EP fast

The all-to-all moves every token's hidden vector twice per MoE layer in each direction — for fine-grained top-8 routing, that is eight copies of each token sent. Where it goes matters:

- **Inside an NVLink domain** all-to-all is fast. Rack-scale NVLink (NVL72) lets EP span 72 GPUs at NVLink speed, which is a major reason those systems exist.
- **Across nodes** it runs at network speed. DeepSeek-V3 limits each token to experts on at most 4 nodes (**node-limited routing**), sends each token once per node over InfiniBand and fans it out over NVLink inside the node, and wrote custom kernels (open-sourced as DeepEP) that use only a few SMs for communication.
- **Overlap.** With two micro-batches in flight, one's all-to-all can run while the other computes — DualPipe in DeepSeek-V3 (Chapter 19), and "1F1B overlap" schemes in Megatron. DeepSeek-V3 reported near-zero exposed all-to-all overhead this way.
- **Grouped GEMM.** Each expert receives a different number of tokens. Launching one matmul per expert wastes time on small kernels; a grouped GEMM runs all experts' matmuls in one kernel with per-expert sizes.
- **Combining with other parallelism.** EP is usually applied to the expert layers while attention uses data or tensor parallelism; the expert weights also need their optimizer states sharded (EP acts like sharding for experts). Typical layouts: EP within a node or rack, PP across nodes, ZeRO-1 data parallelism outside (DeepSeek-V3 used PP 16 × EP 64 × ZeRO-1, without tensor parallelism).

{% include recipe.html id="deepseek-v3" %}

## Stability and other MoE specifics

- **Router precision.** Compute router logits and softmax in FP32; small numerical differences flip top-k choices.
- **Router z-loss** (ST-MoE; Zoph et al., 2022) penalises large router logits, which otherwise grow and make routing brittle — the same idea as the output z-loss of Chapter 3.
- **Sigmoid versus softmax gating.** DeepSeek-V3 scores experts with a sigmoid per expert and normalises over the selected ones, decoupling experts' scores from each other.
- **Fine-tuning MoE models** is touchier than dense ones: small datasets can unbalance routing; freezing the router or keeping the balance loss on helps.
- **Batch size and tokens per expert.** Each expert sees roughly $Tk/E$ of the tokens, so expert matmuls are small unless the batch is large; MoE training favours large token batches per GPU.
- **Upcycling.** A dense checkpoint can initialise an MoE by copying its MLP into every expert and training a fresh router (sparse upcycling; Komatsuzaki et al., 2022) — a cheaper start than training from scratch.

## Key Takeaways

- MoE layers route each token to top-k of E experts: compute scales with active parameters, capacity with total parameters.
- Routers collapse without balancing: auxiliary loss (E·Σ fᵢPᵢ), capacity factors with dropping, dropless grouped GEMMs, or DeepSeek's bias-based auxiliary-loss-free balancing.
- Expert parallelism shards experts across GPUs; two all-to-alls per MoE layer dispatch tokens and combine results.
- Load imbalance is a speed problem as well as a quality problem: the step waits for the busiest expert's GPU.
- Keep EP inside NVLink domains where possible; across nodes, limit the nodes per token, deduplicate sends, use custom all-to-all kernels and overlap communication with another micro-batch's compute.
- Router in FP32, router z-loss, shared experts and fine-grained experts make MoE training stable and efficient.

## Check Yourself

<details class="check"><summary>A model has 64 experts with top-2 routing and an expert MLP of 50 M parameters per layer. How many expert parameters per layer does each token use, and how many must be stored?</summary><p>Each token uses 2 × 50 M = 100 M expert parameters per layer; all 64 × 50 M = 3.2 B must be stored (with gradients and optimizer states) — sharded across GPUs with expert parallelism.</p></details>

<details class="check"><summary>Why does DeepSeek's bias-based balancing add the bias only when selecting experts, not when computing gate values?</summary><p>So that the balancing does not distort what the layer computes: the bias changes which experts a token visits, but each selected expert's contribution is still weighted by the router's genuine affinity. An auxiliary loss, in contrast, changes the router's scores themselves through the gradient.</p></details>

<details class="check"><summary>MoE training at EP = 32 across 4 nodes shows 40 % of step time in all-to-all. Name three remedies.</summary><p>Keep EP within a node or NVLink rack and use other parallelism across nodes; limit routing to a few nodes per token and deduplicate inter-node sends; overlap the all-to-all of one micro-batch with the computation of another (DualPipe-style scheduling); use optimised all-to-all kernels (DeepEP) and check load balance, since an overloaded rank stalls everyone.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer | Shazeer et al. (Google), 2017 | [arXiv:1701.06538](https://arxiv.org/abs/1701.06538) | Top-k gating, load-balancing losses |
| GShard | Lepikhin et al. (Google), 2020 | [arXiv:2006.16668](https://arxiv.org/abs/2006.16668) | Expert parallelism with all-to-all, capacity |
| Switch Transformers | Fedus, Zoph & Shazeer, 2021 | [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) | Top-1 routing, auxiliary loss, capacity factor |
| ST-MoE: Designing Stable and Transferable Sparse Expert Models | Zoph et al., 2022 | [arXiv:2202.08906](https://arxiv.org/abs/2202.08906) | Router z-loss |
| MegaBlocks: Efficient Sparse Training with Mixture-of-Experts | Gale et al., 2023 | [arXiv:2211.15841](https://arxiv.org/abs/2211.15841) | Dropless MoE with block-sparse kernels |
| DeepSeekMoE | Dai et al., 2024 | [arXiv:2401.06066](https://arxiv.org/abs/2401.06066) | Fine-grained and shared experts |
| Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts | Wang et al. (DeepSeek), 2024 | [arXiv:2408.15664](https://arxiv.org/abs/2408.15664) | Bias-based balancing |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Node-limited routing, DualPipe, the full recipe |
| DeepEP | DeepSeek-AI, 2025 | [GitHub](https://github.com/deepseek-ai/DeepEP) | Expert-parallel all-to-all kernels |
| Sparse Upcycling | Komatsuzaki et al., 2022 | [arXiv:2212.05055](https://arxiv.org/abs/2212.05055) | Initialising MoE from dense checkpoints |
| Mixtral of Experts | Jiang et al. (Mistral AI), 2024 | [arXiv:2401.04088](https://arxiv.org/abs/2401.04088) | 8×7B, top-2 |
| Qwen3 Technical Report | Qwen Team, 2025 | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) | 235B-A22B configuration |
| gpt-oss-120b & gpt-oss-20b Model Card | OpenAI, 2025 | [arXiv:2508.10925](https://arxiv.org/abs/2508.10925) | 128 experts, top-4 |

---

**Next:** [Chapter 21 — Composing N-D Parallelism](21_composing_parallelism.md) — putting data, tensor, pipeline, context and expert parallelism together.

[← Back to Contents](./README.md)
