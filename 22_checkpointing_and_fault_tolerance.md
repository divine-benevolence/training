---
title: "Checkpointing & Fault Tolerance"
description: "Surviving the failures that large runs guarantee: what a resumable checkpoint must contain (verified bit-exact), distributed checkpoints that every rank writes in parallel and that reload on a different number of GPUs (run for real), asynchronous and in-memory checkpointing, how often to checkpoint given the failure rate, elastic restarts, straggler and silent-corruption detection, and exporting weights for release."
related:
  - { id: chips-reliability, why: "Hardware failure rates at cluster scale." }
  - { id: lm-pretrain, why: "How long pre-training runs are operated." }
---

[← Back to Contents](./README.md)

# Checkpointing & Fault Tolerance

> **The one-sentence version:** At thousands of GPUs something fails every few hours, so a large run is a loop of train–checkpoint–fail–restart; make checkpoints complete enough to resume bit-exactly, write them from every rank in parallel and asynchronously, choose the interval from the failure rate, and automate detection and restart so that well over 90 % of the wall-clock time is spent training.

On one GPU, a checkpoint is a convenience. On 16,384 GPUs it is the core of operations: during a 54-day stretch of Llama 3 405B pre-training Meta recorded 419 unexpected interruptions — one every three hours — about 78 % of them attributed to hardware (GPUs, HBM, network, power), and still kept effective training time above 90 %. This chapter is about how.

## What a checkpoint must contain

Resuming means continuing *as if nothing happened*. That requires everything that influences future steps:

| State | Why |
|---|---|
| Model parameters (the FP32 master copy) | Obviously |
| Optimizer state (Adam moments, step count) | Without them the optimizer restarts with zero momentum and bias correction from scratch |
| Learning-rate scheduler state and global step | The schedule continues from the right place |
| Gradient scaler state (FP16) | The loss scale |
| Data-loader position (or the step, if batches are a function of it) | No repeated or skipped data (Chapter 10) |
| RNG states (CPU, CUDA, per rank) | Dropout masks, augmentation and sampling continue identically |
| Configuration and code version | So you know what you are resuming |

Leave one out and the run continues, but differently. A small test:

```python
import io, torch, torch.nn as nn

def make():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    return m, opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)

X = torch.randn(512, 8, generator=torch.Generator().manual_seed(1)); Y = X.sum(1, keepdim=True)
def run(m, opt, sched, steps):
    for _ in steps:
        i = torch.randint(0, 512, (32,))                       # sampling uses the global RNG...
        loss = nn.functional.mse_loss(m(X[i]), Y[i])            # ...and so does dropout
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return torch.cat([p.detach().flatten() for p in m.parameters()])

m, opt, sched = make(); uninterrupted = run(m, opt, sched, range(100))

m, opt, sched = make(); run(m, opt, sched, range(50))
buf = io.BytesIO()
torch.save({"model": m.state_dict(), "optim": opt.state_dict(), "sched": sched.state_dict(),
            "step": 50, "rng": torch.get_rng_state()}, buf)    # the "crash" happens here
for restore_rng in (True, False):
    buf.seek(0); ck = torch.load(buf, weights_only=False)
    m2, opt2, sched2 = make()
    m2.load_state_dict(ck["model"]); opt2.load_state_dict(ck["optim"]); sched2.load_state_dict(ck["sched"])
    if restore_rng:
        torch.set_rng_state(ck["rng"])
    resumed = run(m2, opt2, sched2, range(ck["step"], 100))
    print(f"RNG state restored: {restore_rng!s:5}  bit-identical to never stopping: {torch.equal(resumed, uninterrupted)!s:5}  "
          f"max difference {(resumed - uninterrupted).abs().max().item():.2g}")
```

```text
RNG state restored: True   bit-identical to never stopping: True   max difference 0
RNG state restored: False  bit-identical to never stopping: False  max difference 0.023
```

With every piece restored, the resumed run is bit-identical; without the RNG state it drifts. Bit-exact resumption is worth having: it turns "did the restart change anything?" from a question into a test, and it makes debugging a spike after a restart possible (Chapter 14). On GPUs it also needs deterministic kernels or at least the same ones (Chapter 36).

## Distributed checkpoints

With sharded training (FSDP, TP, PP), no rank holds the whole model, and gathering it to rank 0 to write one file is slow and needs a machine with enough memory for everything. **Distributed checkpointing** (PyTorch DCP, Megatron's distributed checkpoint format, Orbax in JAX) has every rank write its own shards in parallel, plus a small metadata file describing how the shards tile each global tensor. Because the metadata records global shapes and offsets, the checkpoint can be **loaded into a different layout**: other GPU counts, other parallelism degrees. Four ranks save an FSDP model and its optimizer; two ranks load it and continue:

```python
import os, tempfile, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

def setup(rank, world, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    mesh = init_device_mesh("cpu", (world,))
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 1))
    for layer in (model[0], model[2]):
        fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-2)

def train(model, opt, steps, rank, world):
    for step in steps:                                          # global batch of 32, split over the ranks
        g = torch.Generator().manual_seed(step); X = torch.randn(32, 32, generator=g)
        part = slice(rank * 32 // world, (rank + 1) * 32 // world)
        loss = nn.functional.mse_loss(model(X[part]), X[part, :1])
        opt.zero_grad(); loss.backward(); opt.step()

def first_job(rank, world, store, ckpt):                        # 4 ranks: train, checkpoint, keep training
    model, opt = setup(rank, world, store)
    train(model, opt, range(5), rank, world)
    msd, osd = get_state_dict(model, opt)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=ckpt)  # every rank writes its own shard
    train(model, opt, range(5, 10), rank, world)
    full = torch.cat([p.full_tensor().flatten() for p in model.parameters()])
    if rank == 0:
        torch.save(full, ckpt + ".reference.pt")
    dist.destroy_process_group()

def second_job(rank, world, store, ckpt):                       # 2 ranks: load the 4-rank checkpoint, continue
    model, opt = setup(rank, world, store)
    msd, osd = get_state_dict(model, opt)
    state = {"model": msd, "optim": osd}
    dcp.load(state, checkpoint_id=ckpt)                         # reads the slices this layout needs
    set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
    train(model, opt, range(5, 10), rank, world)
    full = torch.cat([p.full_tensor().flatten() for p in model.parameters()])
    if rank == 0:
        print(f"files written by the 4-rank job: {sorted(os.listdir(ckpt))}")
        diff = (full - torch.load(ckpt + ".reference.pt")).abs().max().item()
        print(f"resumed on 2 ranks; max difference after 5 more steps vs the 4-rank run: {diff:.1e}")
    dist.destroy_process_group()

if __name__ == "__main__":
    d = tempfile.mkdtemp(); ckpt = os.path.join(d, "step_5")
    mp.spawn(first_job, args=(4, os.path.join(d, "store1"), ckpt), nprocs=4)
    mp.spawn(second_job, args=(2, os.path.join(d, "store2"), ckpt), nprocs=2)
```

```text
files written by the 4-rank job: ['.metadata', '__0_0.distcp', '__1_0.distcp', '__2_0.distcp', '__3_0.distcp']
resumed on 2 ranks; max difference after 5 more steps vs the 4-rank run: 3.0e-08
```

The remaining difference is floating-point summation order — two ranks sum the gradient in a different order than four. Resharding on load is what lets a run continue after losing a node, move to a different cluster, or switch parallel layout between phases.

{% include tech.html id="dcp" %}

## Making checkpoints cheap

A 405B-parameter model's full training state (16 bytes per parameter) is about 6.5 TB. Written synchronously, even at 1 TB/s of aggregate storage bandwidth that stalls every GPU for several seconds; at more ordinary throughput, minutes. Three techniques reduce the cost:

- **Asynchronous checkpointing.** Copy the state from GPU to pinned CPU memory (a fraction of a second), resume training, and write to storage from a background thread or process. `dcp.async_save` does this; the stall is only the device-to-host copy.
- **In-memory and peer checkpoints.** Keep the most recent checkpoint in host RAM — your own and a copy on another node — so that recovery from a single-node failure reads from memory over the network instead of from storage (Gemini; Wang et al., 2023). Persist to durable storage less often.
- **Fewer bytes.** Save only what cannot be rebuilt. With ZeRO, each rank already holds a distinct shard, so there is no duplication; weights-only checkpoints in BF16 for evaluation are much smaller than full training state.

## How often to checkpoint

Checkpointing too rarely loses work on every failure; too often wastes time writing. With checkpoint cost $\delta$ (training time lost per checkpoint) and mean time between failures $M$, the classic first-order optimum (Young, 1974) is

$$\tau_\text{opt} \approx \sqrt{2\,\delta\, M}.$$

```python
import math
gpus, interruptions, days = 16_384, 419, 54                 # Llama 3 405B, unexpected interruptions only
mtbf = days * 24 * 3600 / interruptions
print(f"job MTBF ≈ {mtbf / 3600:.1f} h  (per GPU: one failure every {mtbf * gpus / 3600 / 24 / 365:.0f} years)")
restart = 10 * 60                                            # detect, reschedule, reload: 10 minutes
for name, delta in (("synchronous, 5 min stall", 300), ("asynchronous, 20 s stall", 20)):
    tau = math.sqrt(2 * delta * mtbf)
    waste = delta / tau + (tau / 2 + restart) / mtbf         # writing + expected lost work + restart, per unit time
    print(f"{name:25s}: checkpoint every {tau / 60:4.0f} min, time lost ≈ {waste:.1%}")
```

```text
job MTBF ≈ 3.1 h  (per GPU: one failure every 6 years)
synchronous, 5 min stall : checkpoint every   43 min, time lost ≈ 28.6%
asynchronous, 20 s stall : checkpoint every   11 min, time lost ≈ 11.4%
```

Per GPU the failure rate is low — counting every cause, about one interruption per GPU every six years — but a job needs *all* of its GPUs, so the job's mean time between failures falls in proportion to its size. Asynchronous checkpointing cuts the loss by more than half here; about half of what remains is the ten-minute restart, which is why fast recovery (in-memory checkpoints, hot spares, automatic restarts within minutes) matters as much as the checkpoint itself. Meta's >90 % effective training time on Llama 3 came from exactly these measures.

## Detecting and recovering from failures

A failure is only cheap if it is noticed quickly and handled without a human:

- **Hard failures** — a GPU falls off the bus, a node reboots, an NCCL error — crash the job. `torchrun` with `--max-restarts` (TorchElastic) or the cluster scheduler restarts it from the last checkpoint, excluding the bad node; spare nodes keep the GPU count constant.
- **Hangs** — a rank stuck in a collective — are detected by NCCL timeouts and watchdogs; set the collective timeout to minutes, not the default half hour, and dump flight-recorder traces on timeout (Chapter 14).
- **Stragglers** — a slow GPU (thermal throttling, a degraded link) slows every synchronous step. Per-rank step-time monitoring finds them; ByteDance's MegaScale and Meta both report routine straggler detection.
- **Silent data corruption** — wrong results without an error — shows up as loss spikes, NaNs on one replica, or gradient norms that differ between replicas that should agree. Checks include comparing gradients across data-parallel replicas and re-running suspicious steps on other hardware.
- **Fault-tolerant training without full restarts.** Elastic approaches keep the job running with fewer replicas: TorchFT (PyTorch) lets HSDP replica groups drop out and rejoin while the others continue; low-communication methods such as DiLoCo tolerate failures naturally (Chapter 39).

{% include tech.html id="elastic" %}

## Checkpoints as artefacts

Beyond fault tolerance, checkpoints are the run's outputs. Practical habits:

- Keep the last few checkpoints for recovery and a sparser set of milestones (every N billion tokens) for evaluation, ablations and branching (Chapter 26's annealing runs start from them).
- Test restoring a checkpoint early in the run, before you need it.
- Record the data position, configuration and code commit with each checkpoint.
- For release or inference, convert the sharded training checkpoint to a consolidated weights-only format (typically `safetensors` in the layout inference engines expect), in BF16. DCP provides utilities to convert to and from a single `torch.save` file.

## Key Takeaways

- Large jobs fail every few hours (Llama 3: one unexpected interruption per ~3 hours on 16K GPUs); the run is a train–checkpoint–restart loop.
- A resumable checkpoint has model, optimizer, scheduler, step, data position, RNG states and config; with all of them, resumption is bit-exact.
- Distributed checkpoints are written by every rank in parallel and can be reloaded on a different number of GPUs or layout.
- Asynchronous and in-memory checkpoints shrink the stall to a device-to-host copy and speed up recovery.
- Checkpoint about every √(2·δ·MTBF); fast detection and automated restart matter as much as the checkpoint.
- Watch for hangs, stragglers and silent data corruption, not just crashes.

## Check Yourself

<details class="check"><summary>A run resumes from a checkpoint that contains the model and optimizer states but not the data-loader position. What happens?</summary><p>The data loader starts from the beginning (or a new random order), so the model sees again data it has already trained on and may skip data it has not — a hidden epoch boundary. The loss usually dips briefly on repeated data. Save the step or sampler state so the data order resumes exactly.</p></details>

<details class="check"><summary>Why does the job's mean time between failures fall as the number of GPUs grows, even if each GPU is very reliable?</summary><p>A synchronous job stops when any one of its components fails. With n independent components each failing at rate λ, the job fails at rate nλ, so its MTBF is 1/(nλ) — 10,000 GPUs that each fail once in 50 years give a failure every ~1.8 days, and adding network, hosts and power brings it down to hours.</p></details>

<details class="check"><summary>Your 2,048-GPU job checkpoints every 30 minutes with a 4-minute synchronous write and fails about every 8 hours. Is the interval reasonable?</summary><p>Young's formula gives √(2 × 4 min × 480 min) ≈ 62 min, so checkpointing every 30 minutes spends more time writing (4/30 ≈ 13 %) than it saves. Better: checkpoint about hourly — or, much better, make the write asynchronous, which reduces the stall to seconds and makes frequent checkpoints cheap.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | 466 interruptions in 54 days, causes, >90 % effective training time |
| A first order approximation to the optimum checkpoint interval | Young, 1974 | [ACM](https://dl.acm.org/doi/10.1145/361147.361115) | τ ≈ √(2δM) |
| A higher order estimate of the optimum checkpoint interval for restart dumps | Daly, 2006 | [FGCS](https://doi.org/10.1016/j.future.2004.11.016) | Refined interval |
| Distributed Checkpoint (DCP) | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) | Sharded save/load, resharding, async_save |
| GEMINI: Fast Failure Recovery in Distributed Training with In-Memory Checkpoints | Wang et al., 2023 | [ACM](https://dl.acm.org/doi/10.1145/3600006.3613145) | In-memory and peer checkpoints |
| MegaScale | Jiang et al. (ByteDance), 2024 | [arXiv:2402.15627](https://arxiv.org/abs/2402.15627) | Fault detection, stragglers, fast recovery |
| TorchElastic / torchrun | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/elastic/run.html) | Automatic restarts |
| TorchFT | PyTorch | [GitHub](https://github.com/pytorch/torchft) | Fault-tolerant HSDP replicas |

---

**Next:** [Chapter 23 — The LLM Training Lifecycle](23_llm_training_lifecycle.md) — from random weights to a deployed assistant: the stages and what each one is for.

[← Back to Contents](./README.md)
