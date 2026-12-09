---
title: "Pipeline Parallelism"
description: "Splitting the model by layers into stages on different GPUs: the pipeline bubble and micro-batching, GPipe versus 1F1B schedules simulated side by side, a real 1F1B pipeline run with torch.distributed.pipelining, interleaved virtual stages, zero-bubble schedules that split the backward pass, DualPipe, stage balancing, and how pipelining couples to the batch size."
related:
  - { id: chips-interconnect, why: "Why pipeline parallelism suits slower inter-node links." }
  - { id: lm-pretrain, why: "Pipeline layouts used for large pre-training runs." }
---

[← Back to Contents](./README.md)

# Pipeline Parallelism

> **The one-sentence version:** Put consecutive layers on different GPUs and stream micro-batches through them, sending only activations forward and gradients backward between neighbours — cheap communication that crosses nodes easily, paid for with a "bubble" of idle time of (p−1)/(m+p−1) that more micro-batches, interleaved stages and zero-bubble schedules shrink.

Tensor parallelism splits every layer and communicates constantly, so it stays inside a node. Pipeline parallelism (PP) splits the *depth*: stage 1 holds layers 1–20, stage 2 layers 21–40, and so on. Between stages flows one activation tensor per micro-batch — $s \cdot b \cdot h$ values — which is small enough to send over the network between nodes. The difficulty is not communication but keeping every stage busy.

## The bubble

With one batch, stage 2 waits for stage 1's forward pass, stage 3 for stage 2's, and the backward pass runs back the other way: at any moment only one of $p$ stages is working. The fix (GPipe; Huang et al., 2019) is to split the batch into $m$ **micro-batches** and pipeline them: while stage 2 works on micro-batch 1, stage 1 starts micro-batch 2. Idle time remains only while the pipeline fills and drains — the **bubble**. With forward time $t_f$ and backward time $t_b$ per micro-batch per stage, a step takes $(m + p - 1)(t_f + t_b)$ while useful work is $m(t_f + t_b)$, so the idle fraction is

$$\text{bubble} = \frac{p-1}{m + p - 1}.$$

The order in which each stage runs its forward and backward passes is the **schedule**, and it decides memory. GPipe runs all $m$ forwards, then all $m$ backwards, so each stage holds the activations of all $m$ micro-batches. **1F1B** (PipeDream-Flush; Narayanan et al., 2019, 2021) runs a few warm-up forwards and then alternates one forward with one backward, releasing each micro-batch's activations as soon as possible — the same bubble, but stage $s$ never holds more than $p - s$ micro-batches. A small simulator shows both:

```python
def simulate(schedule, p, m, tf=1, tb=2):
    """Run each stage's op list in order, as soon as dependencies allow. Returns step time and peak in-flight."""
    done, orders = {}, [schedule(s, p, m) for s in range(p)]
    pos, free_at, inflight, peak = [0] * p, [0] * p, [0] * p, [0] * p
    while any(pos[s] < len(orders[s]) for s in range(p)):
        for s in range(p):
            if pos[s] == len(orders[s]):
                continue
            op, mb = orders[s][pos[s]]
            dep = ("F", mb, s - 1) if op == "F" and s > 0 else ("B", mb, s + 1) if op == "B" and s < p - 1 else None
            if dep and dep not in done:                       # wait for the neighbour's activation / gradient
                continue
            done[(op, mb, s)] = free_at[s] = max(free_at[s], done.get(dep, 0)) + (tf if op == "F" else tb)
            inflight[s] += 1 if op == "F" else -1
            peak[s] = max(peak[s], inflight[s]); pos[s] += 1
    return max(free_at), peak

gpipe = lambda s, p, m: [("F", i) for i in range(m)] + [("B", i) for i in range(m)]
def one_f_one_b(s, p, m):
    warmup = min(p - s - 1, m)
    ops, f = [("F", i) for i in range(warmup)], warmup
    for b in range(m):                                         # steady state: one forward, one backward
        if f < m:
            ops.append(("F", f)); f += 1
        ops.append(("B", b))
    return ops

p, m = 4, 8
for name, schedule in (("GPipe", gpipe), ("1F1B", one_f_one_b)):
    span, peak = simulate(schedule, p, m)
    print(f"{name:5s} p={p} m={m}: bubble {1 - m * 3 / span:.1%} (formula {(p - 1) / (m + p - 1):.1%}); "
          f"micro-batches of activations held per stage {peak}")
for m in (4, 8, 16, 32):
    span, _ = simulate(one_f_one_b, p, m)
    print(f"1F1B  p={p} m={m:2d}: bubble {1 - m * 3 / span:5.1%}")
```

```text
GPipe p=4 m=8: bubble 27.3% (formula 27.3%); micro-batches of activations held per stage [8, 8, 8, 8]
1F1B  p=4 m=8: bubble 27.3% (formula 27.3%); micro-batches of activations held per stage [4, 3, 2, 1]
1F1B  p=4 m= 4: bubble 42.9%
1F1B  p=4 m= 8: bubble 27.3%
1F1B  p=4 m=16: bubble 15.8%
1F1B  p=4 m=32: bubble  8.6%
```

The bubble shrinks only as the number of micro-batches grows relative to the number of stages: $m \geq 4p$ keeps it under 20 %. Step through a 1F1B schedule below, and vary stages and micro-batches in the lab.

<figure class="algo" data-fig="pp" data-intro="The 1F1B schedule on four stages and six micro-batches, with backward taking twice as long as forward. Step through to see the warm-up, the steady one-forward-one-backward phase, and the drain.">
<figcaption><span class="algo-no">Algorithm 19.1</span><span class="algo-title">1F1B schedule for stage s of p</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>stage s of p, m micro-batches; activations arrive from stage s−1, gradients from stage s+1</div>
<ol class="algo-lines">
<li data-s="0" data-note="At the start only stage 0 has work; the others wait for activations to arrive. This is the fill phase of the bubble.">t = 0: only stage 0 can start</li>
<li data-s="4" data-note="Each stage runs p − s − 1 warm-up forwards — stage 0 runs three, the last stage none — so that the pipeline fills before the first backward arrives.">warm-up: forward micro-batches 1 … p−s−1, send activations to s+1</li>
<li data-s="12" data-note="In the steady state every stage alternates one forward and one backward. A micro-batch's activations are freed as soon as its backward is done, so stage s holds at most p − s micro-batches.">steady: repeat { forward next micro-batch; backward oldest; send grad to s−1 }</li>
<li data-s="20" data-note="When no forwards remain, stages run their remaining backwards. The later stages finish first and go idle — the drain phase of the bubble.">drain: backward the remaining micro-batches</li>
<li data-s="27" data-note="All stages have finished all m backwards; gradients are complete and the optimizer step runs (after the data-parallel gradient reduction).">all done: optimizer step</li>
</ol>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

<div class="lab" data-lab="pipeline"></div>

{% include tech.html id="pp-1f1b" %}

## A real pipeline

PyTorch's `torch.distributed.pipelining` provides the stages and schedules. Two processes, each holding half of an MLP, run 1F1B over four micro-batches; the gradients match single-process training on the whole batch:

```python
import os, tempfile, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
from torch.distributed.pipelining import PipelineStage, Schedule1F1B

def build():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                         nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

def worker(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    halves = lambda model: [model[0:4], model[4:]]
    part = halves(build())[rank]                               # stage 0: first 4 modules, stage 1: the rest
    stage = PipelineStage(part, rank, world, torch.device("cpu"))
    schedule = Schedule1F1B(stage, n_microbatches=4, loss_fn=nn.functional.mse_loss)
    g = torch.Generator().manual_seed(1)
    X = torch.randn(32, 16, generator=g); Y = X.sum(1, keepdim=True).sin()
    losses = []
    if rank == 0:
        schedule.step(X)                                       # first stage feeds inputs
    else:
        schedule.step(target=Y, losses=losses)                 # last stage computes the loss
    ref = build()
    nn.functional.mse_loss(ref(X), Y).backward()               # single process, whole batch
    mine = torch.cat([p.grad.flatten() for p in part.parameters()])
    theirs = torch.cat([p.grad.flatten() for p in halves(ref)[rank].parameters()])
    err = torch.tensor((mine - theirs).abs().max().item()); dist.all_reduce(err, op=dist.ReduceOp.MAX)
    reports = [None] * world if rank == 0 else None
    dist.gather_object([round(l.item(), 4) for l in losses], reports, dst=0)    # print everything from rank 0
    if rank == 0:
        print(f"micro-batch losses on the last stage: {reports[1]}")
        print(f"max gradient difference vs single process: {err:.1e}")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(2, os.path.join(tempfile.mkdtemp(), "store")), nprocs=2)
```

```text
micro-batch losses on the last stage: [0.5313, 0.6048, 0.5917, 0.6438]
max gradient difference vs single process: 1.5e-08
```

The library takes care of splitting the batch into micro-batches, sending activations and gradients between stages with point-to-point operations, and scaling each micro-batch's loss so the accumulated gradient equals the full-batch mean.

## Shrinking the bubble

**More micro-batches.** The simplest lever, but $m$ micro-batches per pipeline times the data-parallel degree sets the global batch: with PP = 16 and $m$ = 64, a data-parallel degree of 32 and micro-batches of one 8K-token sequence, the global batch is already 16 M tokens. Pipelining therefore competes with the critical batch size (Chapter 8).

**Interleaved stages.** Give each GPU $v$ non-adjacent chunks of the model — GPU 0 holds layers 1–5 and 41–45, GPU 1 layers 6–10 and 46–50, and so on. Each micro-batch passes through each GPU $v$ times, in smaller pieces, and the bubble shrinks to $\frac{(p-1)/v}{m + (p-1)/v}$, at the cost of $v$ times more point-to-point messages (Narayanan et al., 2021).

{% include tech.html id="interleaved-pp" %}

**Zero-bubble schedules.** The backward pass of a layer computes two things: the gradient with respect to its input (needed *now* by the previous stage) and the gradient with respect to its weights (needed only at the optimizer step). Splitting them into separate B and W passes lets the scheduler run B immediately and use W to fill what would have been bubbles (Qi et al., 2023). Variants (ZB-H1, ZB-H2, ZB-V) reach nearly zero bubble at the cost of holding some state longer. DeepSeek-V3's **DualPipe** feeds micro-batches from both ends of the pipeline at once and overlaps the forward and backward computation of different micro-batches so that the expert-parallel all-to-all communication of one hides behind the computation of the other (Chapter 20).

{% include tech.html id="zero-bubble" %}

## Practical concerns

- **Balance the stages.** The step runs at the speed of the slowest stage. Transformer blocks are identical, but the first stage also has the embedding and the last the output layer and loss, which with a large vocabulary costs as much as several blocks. Llama 3 put one fewer transformer layer on the first and last stages for this reason; others give the output layer a stage of its own.
- **Memory is unbalanced too.** Under 1F1B stage 0 holds $p$ micro-batches of activations and the last stage one. Activation checkpointing or offload on the early stages evens it out.
- **Tied weights** (input embedding shared with the output layer) live on different stages and need an extra gradient all-reduce between them.
- **Communication** is point-to-point and small — one activation tensor per micro-batch per stage boundary — so PP is the dimension that crosses nodes most comfortably, and its sends overlap with compute in good schedules.
- **Complexity.** PP requires splitting the model into sequential stages, does not tolerate data-dependent control flow across stages, and interacts with every other feature (MoE routing, variable-length sequences, evaluation). Use it only when the model does not fit with FSDP and TP inside a node — typically for models above ~70B parameters or for very large clusters.

## Key Takeaways

- Pipeline parallelism splits the model by layers; neighbouring stages exchange only activations and gradients, so it crosses nodes well.
- The bubble is (p−1)/(m+p−1): keep micro-batches m ≥ 4p. GPipe and 1F1B have the same bubble; 1F1B caps in-flight activations at p.
- Interleaved virtual stages divide the bubble by v for more messages; zero-bubble schedules split backward into B and W to fill it; DualPipe also hides MoE communication.
- Balance stages for the embedding and output layer; expect stage 0 to need the most activation memory.
- Pipelining ties the bubble to the global batch size — and so to the critical batch size.

## Check Yourself

<details class="check"><summary>With p = 8 stages and m = 8 micro-batches, what fraction of the GPU time is idle? How many micro-batches are needed to get under 10 %?</summary><p>(8−1)/(8+8−1) = 7/15 ≈ 47 %. For under 10 %, need 7/(m+7) &lt; 0.1, so m &gt; 63: at least 64 micro-batches — or interleaving, or a zero-bubble schedule.</p></details>

<details class="check"><summary>Why does 1F1B use less activation memory than GPipe for the same bubble?</summary><p>GPipe runs all forwards before any backward, so every stage stores activations for all m micro-batches. 1F1B starts each micro-batch's backward as early as possible and frees its activations, so stage s holds at most p − s micro-batches, independent of m.</p></details>

<details class="check"><summary>A 4-stage pipeline's step time is 30 % longer than the bubble formula predicts. The profiler shows the last stage busy throughout and the others waiting. What is wrong?</summary><p>The stages are unbalanced: the last stage (with the output projection, softmax and loss over a large vocabulary) takes longer per micro-batch than the others, so the whole pipeline runs at its pace. Move a transformer layer or two off the last stage, give the output layer its own stage, or use a fused/chunked cross-entropy.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism | Huang et al. (Google), 2019 | [arXiv:1811.06965](https://arxiv.org/abs/1811.06965) | Micro-batching and the bubble |
| PipeDream: Generalized Pipeline Parallelism for DNN Training | Narayanan et al., 2019 | [ACM](https://dl.acm.org/doi/10.1145/3341301.3359646) | 1F1B scheduling |
| Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM | Narayanan et al. (NVIDIA), 2021 | [arXiv:2104.04473](https://arxiv.org/abs/2104.04473) | PipeDream-Flush, interleaved schedule |
| Zero Bubble Pipeline Parallelism | Qi et al. (Sea AI Lab), 2023 | [arXiv:2401.10241](https://arxiv.org/abs/2401.10241) | Splitting backward into B and W |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | DualPipe |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Stage balancing for embedding and output layers |
| torch.distributed.pipelining | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/distributed.pipelining.html) | PipelineStage and schedules |

---

**Next:** [Chapter 20 — Expert Parallelism & MoE Training](20_expert_parallelism_and_moe.md) — sparse models, routers and all-to-all.

[← Back to Contents](./README.md)
