---
title: "Frameworks & the Training Stack"
description: "The layers between your model and the silicon — communication libraries, kernels, compilers, frameworks, distributed trainers, post-training and RL toolkits, data, orchestration and tracking — what each popular tool is for, which to pick for single-GPU CNNs, LLM fine-tuning, multi-node pre-training and RL, beyond-NVIDIA hardware, and a complete FSDP2 training-script template."
related:
  - { id: pytorch, why: "PyTorch itself, from the ground up." }
  - { id: lm-hf, why: "transformers, datasets, PEFT, TRL and accelerate." }
  - { id: lm-cuda, why: "Kernels, Triton and FlashAttention." }
  - { id: nvidia, why: "The NVIDIA software stack." }
---

[← Back to Contents](./README.md)

# Frameworks & the Training Stack

> **The one-sentence version:** A training run is a stack — collectives (NCCL) and kernels (cuBLAS, FlashAttention, Triton) at the bottom, a framework and compiler (PyTorch with torch.compile, or JAX with XLA) in the middle, a distributed trainer (FSDP2/torchtitan, Megatron-Core, DeepSpeed, MaxText) and a post-training toolkit (TRL, verl, NeMo) on top, wrapped in data loading, orchestration and tracking — and choosing well means choosing the highest layer that supports what you need and dropping down only when it does not.

Every technique in this site is implemented somewhere, usually in several places. This chapter is a map: what each layer does, the main tools at each layer in late 2026, and which combination fits which job.

## The layers

| Layer | What it does | Main tools |
|---|---|---|
| **Hardware & interconnect** | Tensor cores, HBM, NVLink / Infinity Fabric within a node, InfiniBand / RoCE between nodes | NVIDIA H100–B300 / GB200–GB300, AMD MI300X–MI355X, Google TPU v5p–v7, AWS Trainium, Intel Gaudi |
| **Communication** | Collectives (all-reduce, all-gather, reduce-scatter, all-to-all) and point-to-point | NCCL, RCCL (AMD), gloo (CPU), NVSHMEM; DeepEP for MoE all-to-all |
| **Kernels** | The math: GEMMs, attention, norms, fused losses | cuBLAS / cuBLASLt, cuDNN, CUTLASS / CuTe, FlashAttention 2–3, Transformer Engine, DeepGEMM, Liger Kernel, Triton for custom kernels |
| **Framework & compiler** | Tensors, autograd, optimizers; graph capture and fusion | PyTorch + `torch.compile` (Inductor generates Triton), JAX + XLA |
| **Distributed training** | Parallelism, mixed precision, checkpointing at scale | FSDP2 / DTensor, torchtitan, Megatron-Core / Megatron-LM, DeepSpeed, NeMo, MaxText (JAX), Nanotron |
| **Fine-tuning & post-training** | SFT, PEFT, preference optimization, distillation | Hugging Face TRL + PEFT, Axolotl, LLaMA-Factory, Unsloth, torchtune, NeMo / Megatron-Bridge, Model Optimizer (QAT / QAD) |
| **RL** | Rollout engines, rewards, trainers, weight sync | verl, OpenRLHF, TRL, NeMo-RL, slime, AReaL, prime-rl, SkyRL — each pairing vLLM or SGLang with FSDP or Megatron |
| **Data** | Streaming, sharding, tokenising, mixing, resuming | WebDataset, MosaicML Streaming, Hugging Face datasets, datatrove, `torchdata` StatefulDataLoader, Ray Data, NVIDIA DALI (images) |
| **Orchestration** | Getting jobs onto machines and restarting them | Slurm, Kubernetes with Kueue / Volcano / JobSet, Ray, SkyPilot; `torchrun` / torchelastic within a job |
| **Tracking & checkpoints** | Metrics, configs, artefacts; saving and resuming | Weights & Biases, MLflow, TensorBoard; PyTorch DCP, async checkpointing, TorchFT |

Two layers deserve a closer look because they change how you write code.

**Compilers.** `torch.compile` captures Python into graphs, fuses element-wise operations into Triton kernels and removes framework overhead; at launch PyTorch reported 43 % faster training on average across 163 open-source models on A100s, with larger gains where much of the step is spent outside GEMMs, and it is the base on which torchao's float8 and FSDP2's overlap optimisations are tuned. Compile the repeated block (each transformer layer) rather than the whole model, to keep compile times short and graphs reusable. JAX compiles everything by design: `jit` traces the whole step and XLA partitions it across a device mesh from sharding annotations, which is why the same JAX code scales from one TPU to thousands.

**Kernels.** Most of a step's time is in a handful of kernels: GEMMs from cuBLAS or CUTLASS, attention from FlashAttention or cuDNN, and the fused norms, rotary embeddings and cross-entropy that Liger Kernel and Transformer Engine provide. Fused cross-entropy alone avoids materialising a batch × sequence × vocabulary logit tensor, often the largest activation in an LLM. Write a custom kernel (Triton first, CUDA or CuTe if needed) only when profiling (Chapter 13) shows a hot spot that no library covers.

## Choosing, by job

| Job | Good default | Why |
|---|---|---|
| CNN or small transformer on one GPU | Plain PyTorch, AMP (BF16), `torch.compile`, channels-last for CNNs; optionally Lightning or Accelerate for boilerplate | Nothing to gain from heavier frameworks; you keep full control (Chapter 9) |
| Same, on several GPUs in one node | DDP, or FSDP2 if the model plus Adam no longer fits (Chapters 16–17) | DDP is simplest and fastest when memory allows |
| Fine-tuning a 7–70 B LLM | TRL + PEFT, Axolotl, LLaMA-Factory, or Unsloth on one GPU; NeMo or torchtune-style recipes on a node | Chat templates, packing, LoRA / QLoRA, DPO built in (Chapters 27–29) |
| Pre-training from scratch, up to thousands of GPUs | torchtitan (PyTorch-native, FSDP2 + TP + PP + CP, float8) or Megatron-Core / NeMo (most mature 3D/5D parallelism, Transformer Engine FP8/FP4, MoE) | Composable N-D parallelism, checkpointing and fault tolerance are already solved (Chapters 21–22, 24) |
| On TPUs | JAX with MaxText (or Levanter) | XLA's sharding is the native path to TPU pods |
| RL for reasoning or agents | verl or OpenRLHF; TRL's `GRPOTrainer` for smaller jobs; NeMo-RL in the NVIDIA stack | Rollout engines, weight sync and async pipelines (Chapter 30) |
| Quantization-aware training or distillation for deployment | torchao (`QATConfig`), NVIDIA Model Optimizer for NVFP4 / FP8 and QAD | Export paths to the inference engines (Chapters 32–33) |

Prefer tools whose recipes reproduce published results at your scale, and check that their checkpoints convert cleanly to Hugging Face format and to your inference engine — a framework that is fast to train in and hard to deploy from is a trap.

## Beyond NVIDIA

- **AMD Instinct** (MI300X, MI325X, MI355X): PyTorch runs on ROCm with RCCL replacing NCCL; Megatron-LM, torchtitan, DeepSpeed and vLLM have ROCm support, and the large HBM capacities (192–288 GB) suit memory-bound fine-tuning. Expect to verify kernel coverage (attention, FP8) for your exact model.
- **Google TPUs**: JAX/XLA first; PyTorch/XLA exists. Pods connect thousands of chips with inter-chip interconnect, and the compiler handles most parallelism from sharding annotations.
- **AWS Trainium** (Neuron SDK, with PyTorch and JAX front ends) and **Intel Gaudi** (PyTorch via the Habana bridge): viable for supported architectures; check the model zoo before committing.

Portability is best at the top of the stack: a model written against plain PyTorch modules and standard collectives moves between vendors far more easily than one that depends on vendor-specific kernels.

## A training-script template

Everything from Parts I–III in one place: process-group setup, a device mesh, FSDP2 with BF16 compute and FP32 reduction, per-block compilation, fused AdamW, warmup-plus-cosine schedule, gradient accumulation with correct token normalisation, clipping, a stateful sharded loader, and DCP checkpoints that resume exactly. It needs GPUs and a model, so it is not run here; the pieces were each run on CPU in earlier chapters.

```python
# no-run — needs GPUs; launch with:  torchrun --nnodes=$NODES --nproc_per_node=8 train.py
import math, os, torch, torch.distributed as dist, torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torchdata.stateful_dataloader import StatefulDataLoader

def main(cfg):
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("dp",))
    torch.manual_seed(cfg.seed)                                   # same init on every rank (or init on meta + load)

    model = build_model(cfg)                                      # a module with model.layers = [TransformerBlock, ...]
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.layers:
        block.compile()                                           # compile the repeated block (Chapter 13)
        fully_shard(block, mesh=mesh, mp_policy=mp)               # one FSDP unit per block (Chapter 17)
    fully_shard(model, mesh=mesh, mp_policy=mp)

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)       # Chapter 4
    def lr_at(step):                                              # linear warmup, cosine to 10 % (Chapter 5)
        if step < cfg.warmup: return (step + 1) / cfg.warmup
        t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    loader = StatefulDataLoader(make_dataset(cfg, rank=dist.get_rank(), world=dist.get_world_size()),
                                batch_size=cfg.micro_batch, num_workers=4, pin_memory=True)
    step = 0
    if os.path.exists(cfg.ckpt):                                  # exact resume (Chapters 22 and 36)
        msd, osd = get_state_dict(model, opt)
        state = {"model": msd, "opt": osd, "extra": {"step": 0, "sched": sched.state_dict(),
                 "loader": loader.state_dict(), "rng": torch.cuda.get_rng_state()}}
        dcp.load(state, checkpoint_id=cfg.ckpt)
        set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["opt"])
        step = state["extra"]["step"]; sched.load_state_dict(state["extra"]["sched"])
        loader.load_state_dict(state["extra"]["loader"]); torch.cuda.set_rng_state(state["extra"]["rng"])

    batches = iter(loader)
    while step < cfg.steps:
        micro = [next(batches) for _ in range(cfg.accum)]
        n_tokens = sum((b["labels"] != -100).sum() for b in micro).cuda()
        dist.all_reduce(n_tokens)                                 # normalise by global trained tokens (Chapter 27)
        for i, b in enumerate(micro):
            model.set_requires_gradient_sync(i == cfg.accum - 1)  # reduce-scatter only on the last micro-batch
            logits = model(b["input_ids"].cuda(non_blocking=True))
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), b["labels"].cuda().flatten(),
                                                     ignore_index=-100, reduction="sum")
            (loss * dist.get_world_size() / n_tokens).backward()  # FSDP averages over ranks; undo that, divide by tokens
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)          # Chapter 14
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % cfg.log_every == 0 and dist.get_rank() == 0:
            print(f"step {step} loss {loss.item() / max(1, (b['labels'] != -100).sum().item()):.4f} gnorm {gnorm:.2f}")
        if step % cfg.ckpt_every == 0:
            msd, osd = get_state_dict(model, opt)
            dcp.save({"model": msd, "opt": osd, "extra": {"step": step, "sched": sched.state_dict(),
                      "loader": loader.state_dict(), "rng": torch.cuda.get_rng_state()}}, checkpoint_id=cfg.ckpt)
    dist.destroy_process_group()
```

Production trainers add what this leaves out: tensor, pipeline and context parallelism on more mesh dimensions, float8, activation checkpointing, asynchronous checkpointing, straggler detection and automatic restarts, evaluation hooks, and logging to a tracker. That is exactly what torchtitan and Megatron-Core provide — read either one's training loop next to this template and every extra line will have a reason.

## Key Takeaways

- Think in layers: collectives and kernels, framework and compiler, distributed trainer, post-training and RL toolkits, data, orchestration, tracking.
- Use the highest layer that supports your job; drop down for a specific need found by profiling.
- One GPU: plain PyTorch with AMP and `torch.compile`. LLM fine-tuning: TRL/PEFT, Axolotl, LLaMA-Factory, Unsloth. Pre-training: torchtitan or Megatron-Core/NeMo (MaxText on TPUs). RL: verl, OpenRLHF, NeMo-RL.
- Compile repeated blocks; rely on fused kernels (FlashAttention, fused cross-entropy) before writing your own.
- Choose frameworks whose checkpoints convert cleanly to your inference stack; portability is best when models use standard modules and collectives.

## Check Yourself

<details class="check"><summary>Why compile each transformer block separately rather than the whole model?</summary><p>The blocks are identical in structure, so one compiled graph is reused for every layer, keeping compile time short and avoiding recompilation when the number of layers or the wrapping changes; it also composes cleanly with FSDP, which needs to insert communication (all-gather, reduce-scatter) at block boundaries. Whole-model graphs are larger, slower to compile and more prone to graph breaks.</p></details>

<details class="check"><summary>In the template, why is the per-micro-batch loss multiplied by the world size and divided by the global token count?</summary><p>The loss is summed over tokens, and the correct gradient is the sum over all trained tokens on all ranks divided by their total count. FSDP's gradient reduction averages over ranks (divides by world size), so multiplying by the world size cancels that, and dividing by the all-reduced token count gives the token-weighted average across every micro-batch and rank — independent of how tokens fall into micro-batches.</p></details>

<details class="check"><summary>You need to pre-train a 30 B MoE model on 512 GPUs with FP8. Which framework would you start from, and why not write your own on top of plain FSDP2?</summary><p>Megatron-Core/NeMo or torchtitan: both provide expert parallelism with efficient all-to-all, tensor/pipeline/context parallelism, FP8 recipes, distributed checkpointing and fault tolerance that have been validated at this scale. Building those on plain FSDP2 is months of work with many subtle failure modes (load balance, overlap, numerics, resumability) that the established frameworks have already found and fixed.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| PyTorch: An Imperative Style, High-Performance Deep Learning Library | Paszke et al., 2019 | [arXiv:1912.01703](https://arxiv.org/abs/1912.01703) | The framework |
| PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation | Ansel et al. (Meta), 2024 | [dl.acm.org](https://dl.acm.org/doi/10.1145/3620665.3640366) | `torch.compile`, Inductor |
| TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training | Liang et al. (Meta), 2024 | [arXiv:2410.06511](https://arxiv.org/abs/2410.06511) | FSDP2, N-D parallelism, float8 in one trainer |
| Megatron-LM / Megatron-Core | NVIDIA | [github.com](https://github.com/NVIDIA/Megatron-LM) | Production N-D parallelism, Transformer Engine integration |
| DeepSpeed | Microsoft / DeepSpeed project | [github.com](https://github.com/deepspeedai/DeepSpeed) | ZeRO and its ecosystem |
| JAX and MaxText | Google | [github.com](https://github.com/AI-Hypercomputer/maxtext) | JAX/XLA training on TPUs and GPUs |
| FlashAttention-3 | Shah et al., 2024 | [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | Attention kernels on Hopper |
| Triton | OpenAI / triton-lang | [github.com](https://github.com/triton-lang/triton) | Writing custom kernels in Python |
| Liger Kernel: Efficient Triton Kernels for LLM Training | Hsu et al. (LinkedIn), 2024 | [arXiv:2410.10989](https://arxiv.org/abs/2410.10989) | Fused norms, RoPE and cross-entropy |
| TRL | Hugging Face | [github.com](https://github.com/huggingface/trl) | SFT, DPO, GRPO trainers |
| verl | ByteDance / volcengine | [github.com](https://github.com/volcengine/verl) | RL post-training framework |
| NeMo Framework | NVIDIA | [github.com](https://github.com/NVIDIA/NeMo) | End-to-end NVIDIA training stack |
| Unsloth | Unsloth AI | [github.com](https://github.com/unslothai/unsloth) | Fast single-GPU fine-tuning |
| Distributed Checkpoint (DCP) | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) | Saving and loading sharded state |

---

**Next:** [Chapter 38 — Beyond Supervised Learning](38_beyond_supervised.md) — self-supervised, generative and federated training.

[← Back to Contents](./README.md)
