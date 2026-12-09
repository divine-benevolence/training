---
title: "The Frontier & What Comes Next"
description: "Where training is heading: low-communication training across data centres (DiLoCo simulated here against synchronous data parallelism), fault tolerance at 100,000-GPU scale, model merging and task arithmetic (run here), new optimizers, architectures and objectives, post-training and RL as a growing share of compute, the data wall and synthetic data, and the open problems worth watching."
related:
  - { id: lm, why: "The language-modelling companion's view of the frontier." }
  - { id: lm-dist, why: "Distributed training from the LLM side." }
  - { id: chips-icx, why: "The interconnects that set what can be synchronised." }
---

[← Back to Contents](./README.md)

# The Frontier & What Comes Next

> **The one-sentence version:** Training is outgrowing the single cluster and the single recipe — runs span data centres and must tolerate constant failures, models are combined by averaging weights as well as by training, optimizers, numerics and architectures are all changing at once, and an increasing share of compute goes into post-training and RL; the fundamentals in this site carry over, but the frontier is where they are being renegotiated.

This last chapter surveys what is changing as of late 2026, with two small experiments for the ideas most likely to reach ordinary training jobs soon. It ends with the open questions — the places to watch, and to look for the next chapters of this site.

## Training across data centres

A frontier run already needs more power than one site can supply — Gemini Ultra was trained on TPU pods in several data centres — and the bandwidth between sites is orders of magnitude lower than NVLink or InfiniBand within one. Synchronous data parallelism, which all-reduces gradients every step (Chapter 16), cannot span such links. **DiLoCo** (Douillard et al., 2023) synchronises rarely instead: each worker (a whole cluster, in practice) takes H inner AdamW steps on its own data; then the difference between the starting weights and the average of the workers' weights is treated as an *outer gradient*, applied by an outer Nesterov-momentum optimizer. Simulated with four workers:

<!-- check: rtol=0.1 -->
```python
import copy, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
D = 32
teacher = nn.Sequential(nn.Linear(D, 64), nn.Tanh(), nn.Linear(64, 1))
X = torch.randn(16384, D)
with torch.no_grad(): Y = teacher(X) + 0.05 * torch.randn(len(X), 1)
shards = X.chunk(4), Y.chunk(4)                                  # 4 workers, each with its own data shard
Xv = torch.randn(2048, D)
with torch.no_grad(): Yv = teacher(Xv)

def new_model():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
def val(m):
    with torch.no_grad(): return F.mse_loss(m(Xv), Yv).item()
def batch(w, g):
    i = torch.randint(0, len(shards[0][w]), (64,), generator=g)
    return shards[0][w][i], shards[1][w][i]

T = 2000                                                         # inner steps per worker in every method
def synchronous():                                               # data parallel: average gradients every step
    m = new_model(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    gens = [torch.Generator().manual_seed(10 + w) for w in range(4)]
    for _ in range(T):
        opt.zero_grad()
        for w in range(4):
            x, y = batch(w, gens[w]); (F.mse_loss(m(x), y) / 4).backward()
        opt.step()
    return val(m), T

def local_then_average(H, outer_lr, momentum):                   # DiLoCo when outer = Nesterov; plain averaging when lr 1, no momentum
    glob = new_model()
    outer = torch.optim.SGD(glob.parameters(), lr=outer_lr, momentum=momentum, nesterov=momentum > 0)
    workers = [copy.deepcopy(glob) for _ in range(4)]
    inner = [torch.optim.AdamW(w.parameters(), lr=1e-3, weight_decay=0.0) for w in workers]
    gens = [torch.Generator().manual_seed(10 + w) for w in range(4)]
    for r in range(T // H):
        for w, (m, opt) in enumerate(zip(workers, inner)):
            m.load_state_dict(glob.state_dict())                 # start the round from the global weights
            for _ in range(H):
                x, y = batch(w, gens[w]); loss = F.mse_loss(m(x), y)
                opt.zero_grad(); loss.backward(); opt.step()
        outer.zero_grad()
        for p, *ps in zip(glob.parameters(), *[m.parameters() for m in workers]):
            p.grad = p.data - torch.stack([q.data for q in ps]).mean(0)   # outer gradient = global - average(workers)
        outer.step()
    return val(glob), T // H

print("method                               communications   validation MSE")
for name, (loss, comms) in [("synchronous data parallel", synchronous()),
                            ("average every 100 steps", local_then_average(100, 1.0, 0.0)),
                            ("DiLoCo, every 100 steps", local_then_average(100, 0.7, 0.9)),
                            ("DiLoCo, every 500 steps", local_then_average(500, 0.7, 0.9))]:
    print(f"{name:<36} {comms:>14}   {loss:14.5f}")
```

```text
method                               communications   validation MSE
synchronous data parallel                      2000          0.00267
average every 100 steps                          20          0.00209
DiLoCo, every 100 steps                          20          0.00260
DiLoCo, every 500 steps                           4          0.00323
```

With 100 times fewer synchronisations, DiLoCo matches synchronous data parallelism (0.00260 against 0.00267); with 500 times fewer it is only modestly worse. On this small IID problem, plain averaging every 100 steps does even better — each worker takes four times as many optimizer steps as the synchronous run, on smaller batches, and nothing here punishes drift. The outer optimizer earns its place at language-model scale: Douillard et al. found Nesterov momentum on the outer gradient clearly better than plain averaging, and DiLoCo with eight workers synchronising every 500 steps matched fully synchronous training on C4 while communicating 500 times less.

{% include tech.html id="diloco" %}

Since then: **Streaming DiLoCo** (2025) synchronises different fragments of the model at different times, overlaps that communication with computation and quantizes the outer gradients, cutting peak bandwidth by orders of magnitude; **OpenDiLoCo** and Prime Intellect's **INTELLECT-1** trained a 10 B model on 1 T tokens with workers on three continents; DeMo (Nous Research) communicates only the fast-moving components of the momentum. Expect cross-site training to become a standard layer of the stack, just as hierarchical (HSDP) sharding did.

## Failure as a constant

At 100,000 GPUs, something fails every few minutes. Meta reported 419 unexpected interruptions in a 54-day Llama 3 405 B pre-training snapshot on 16,000 GPUs — about one every three hours, mostly GPU and HBM faults — and achieved over 90 % effective training time only through fast checkpointing, automated diagnosis and restart (Chapter 22). The frontier response is to stop treating failure as an exception: fault-tolerant data parallelism (TorchFT) lets replicas drop out and rejoin per step without restarting the job, in-memory checkpoints replicated to peers replace most writes to storage, and silent data corruption — GPUs that compute wrong numbers without crashing — is hunted with redundant computation and loss-spike forensics.

## Combining models by their weights

Fine-tuned descendants of the same pre-trained model usually sit in one connected low-loss basin, so their weights can be averaged — no data, no training. **Model soups** (Wortsman et al., 2022) average models fine-tuned with different hyperparameters for better accuracy and robustness than any single one; **task arithmetic** (Ilharco et al., 2022) adds "task vectors" (fine-tuned minus base weights) to combine skills. Here a weak base model is fine-tuned separately on two halves of an eight-class problem, and the two fine-tunes are merged:

```python
import copy, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
K, D = 8, 16
means = 0.6 * torch.randn(K, D)
def data(classes, n):
    y = torch.tensor(classes)[torch.randint(0, len(classes), (n,))]
    return means[y] + torch.randn(n, D), y
def fit(m, x, y, steps, lr):
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    g = torch.Generator().manual_seed(3)
    for _ in range(steps):
        i = torch.randint(0, len(y), (128,), generator=g)
        loss = F.cross_entropy(m(x[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
    return m
def acc(m, x, y):
    with torch.no_grad(): return (m(x).argmax(1) == y).float().mean().item()

A, B = [0, 1, 2, 3], [4, 5, 6, 7]
test_A, test_B = data(A, 4000), data(B, 4000)
torch.manual_seed(1)
base = fit(nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, K)), *data(A + B, 200), 300, 0.05)  # little data
ft_A = fit(copy.deepcopy(base), *data(A, 8000), 300, 0.02)       # fine-tuned on task A's classes only
ft_B = fit(copy.deepcopy(base), *data(B, 8000), 300, 0.02)       # ... and on task B's

def combine(lam):                                                # base + lam * (task vector A + task vector B)
    m = copy.deepcopy(base); sd = m.state_dict()
    for k in sd:
        sd[k] = sd[k] + lam * ((ft_A.state_dict()[k] - sd[k]) + (ft_B.state_dict()[k] - sd[k]))
    m.load_state_dict(sd); return m

print("model                         task A    task B")
for name, m in [("base", base), ("fine-tuned on A", ft_A), ("fine-tuned on B", ft_B),
                ("average of A and B (lam 0.5)", combine(0.5)), ("task arithmetic (lam 0.8)", combine(0.8))]:
    print(f"{name:<29} {acc(m, *test_A):6.3f}    {acc(m, *test_B):6.3f}")
```

```text
model                         task A    task B
base                           0.724     0.742
fine-tuned on A                0.882     0.165
fine-tuned on B                0.099     0.920
average of A and B (lam 0.5)   0.759     0.800
task arithmetic (lam 0.8)      0.765     0.814
```

Each fine-tune excels on its own task and forgets the other (task B accuracy falls from 0.742 to 0.165 after fine-tuning on A). The merged models keep both, and beat the base model on both tasks, with no extra data or training; adding the summed task vectors with a slightly larger coefficient (task arithmetic, λ = 0.8) does a little better than the plain average. They do not reach either specialist, because the two task vectors interfere — which is what more careful merging methods address.

{% include tech.html id="model-merging" %}

TIES-Merging and DARE reduce interference by trimming small task-vector entries and resolving sign conflicts before adding; SLERP interpolates along the sphere between two models; mergekit implements them all. Merging is now part of production pipelines: Llama 3 averaged models from runs with different data or hyperparameters at each post-training stage, and checkpoint averaging during pre-training (LAWA and its successors) gives most of a learning-rate decay's benefit without stopping the run.

## Optimizers, numerics and architectures in motion

- **Optimizers.** After a decade of AdamW, orthogonalised updates (Muon, Chapter 4) are being used at scale — Moonshot's Moonlight and Kimi K2 (with "MuonClip" to tame attention-logit growth) — alongside Shampoo and SOAP. Benchmarks such as AlgoPerf measure optimizers by time to a target, not loss at a fixed step.
- **Numerics.** FP8 is standard and FP4 has started (Chapter 34); the next steps are lower-precision communication, optimizer states and attention, and formats co-designed with hardware.
- **Architectures that change training.** Mixture-of-experts is the default for large models (Chapter 20); hybrid state-space–attention models (the Nemotron-H and Nemotron 3 families) change memory and parallelism trade-offs; multi-token prediction (Gloeckle et al., 2024; DeepSeek-V3) adds training signal per token; diffusion language models (LLaDA and successors) train with a masked-denoising objective instead of next-token prediction.

## Post-training eats the budget

Reasoning models made RL a large share of total training compute (Chapter 30), and agentic RL — multi-turn rollouts with tools, browsers, code execution and long horizons — makes environments, not data, the scarce resource. On-policy distillation (Chapter 31) and QAD (Chapter 33) are the same trend at smaller scale: the teacher, the verifier or the environment increasingly *is* the dataset. The engineering frontier is in rollout throughput, asynchronous pipelines, train–inference numerical consistency and reward hacking at scale.

## The data wall

High-quality human text is finite. Muennighoff et al. (2023) showed that repeating data for up to about four epochs is almost as good as fresh data, with returns falling quickly after that; beyond, the levers are better filtering (Chapter 24), other modalities, and synthetic data. Synthetic data is now most of post-training data and a growing part of pre-training — rephrased web text, generated textbooks and code, verified reasoning traces — but training recursively on a model's own unfiltered outputs loses the tails of the distribution (model collapse; Shumailov et al., 2024). Verification, filtering, diversity and mixing with real data are what make synthetic data work.

## Open problems worth watching

- **Why runs spike and diverge**, and a theory that predicts stability limits rather than discovering them by trial (Chapter 14).
- **Data mixtures**: choosing domain weights and curricula from first principles rather than ablations.
- **Hyperparameter transfer across everything** — width, depth, batch, duration, and sparsity at once (Chapter 36).
- **Scaling laws for post-training and RL**: how much RL compute, on which environments, buys how much capability (Chapter 30).
- **Continual learning**: updating deployed models with new knowledge without forgetting or full retraining.
- **Evaluation**: measuring what training actually changed, without contamination, at a cost compatible with frequent checkpoints.
- **Efficiency per joule**: energy and power, not GPUs, increasingly bound the largest runs.

## Key Takeaways

- Training is spreading across data centres; DiLoCo-style methods synchronise every hundreds of steps with an outer optimizer and lose little.
- At 100 K-GPU scale failure is constant; fault-tolerant parallelism and in-memory checkpoints replace stop-and-restart.
- Weight averaging — soups, task arithmetic, TIES, DARE, checkpoint averaging — combines models without training.
- Optimizers (Muon), numerics (FP4) and architectures (MoE, hybrids, multi-token prediction) are all changing; post-training and RL are a growing share of compute.
- Data is running out; repetition, filtering and verified synthetic data extend it, with model collapse as the risk.

## Check Yourself

<details class="check"><summary>Why does DiLoCo apply the averaged weight change through an outer optimizer instead of simply replacing the global weights with the average?</summary><p>Replacing with the average is the special case of an outer SGD step with learning rate 1 and no momentum. Treating the change as a pseudo-gradient lets an outer optimizer smooth it across rounds (momentum) and take larger or smaller steps; Douillard et al. found Nesterov momentum clearly better than plain averaging for language models at large H, where each round's averaged change is small and noisy relative to the progress needed.</p></details>

<details class="check"><summary>Two models fine-tuned from different pre-trained checkpoints are averaged and the result is useless. Why does merging usually work for models from the same base?</summary><p>Models fine-tuned from a common base stay close to it and, empirically, in a shared low-loss region where linear interpolation does not cross a barrier. Independently pre-trained models have permuted hidden units and sit in different basins, so averaging their weights mixes unrelated features; aligning them would require permutation matching first, and even then works only partially.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| DiLoCo: Distributed Low-Communication Training of Language Models | Douillard et al. (Google DeepMind), 2023 | [arXiv:2311.08105](https://arxiv.org/abs/2311.08105) | Inner/outer optimization, 500× less communication, outer-optimizer ablation |
| Streaming DiLoCo with Overlapping Communication | Douillard et al. (Google DeepMind), 2025 | [arXiv:2501.18512](https://arxiv.org/abs/2501.18512) | Fragmented, overlapped, quantized synchronisation |
| INTELLECT-1 Technical Report | Prime Intellect, 2024 | [arXiv:2412.01152](https://arxiv.org/abs/2412.01152) | Globally distributed 10 B training |
| DeMo: Decoupled Momentum Optimization | Peng, Quesnelle & Kingma (Nous Research), 2024 | [arXiv:2411.19870](https://arxiv.org/abs/2411.19870) | Communicating only fast momentum components |
| Gemini: A Family of Highly Capable Multimodal Models | Gemini Team (Google), 2023 | [arXiv:2312.11805](https://arxiv.org/abs/2312.11805) | Training across data centres |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Interruptions at 16 K GPUs; model averaging in post-training |
| Model Soups | Wortsman et al., 2022 | [arXiv:2203.05482](https://arxiv.org/abs/2203.05482) | Averaging fine-tuned models |
| Editing Models with Task Arithmetic | Ilharco et al., 2022 | [arXiv:2212.04089](https://arxiv.org/abs/2212.04089) | Task vectors |
| TIES-Merging | Yadav et al., 2023 | [arXiv:2306.01708](https://arxiv.org/abs/2306.01708) | Trimming and sign resolution |
| Language Models are Super Mario (DARE) | Yu et al., 2023 | [arXiv:2311.03099](https://arxiv.org/abs/2311.03099) | Drop-and-rescale task vectors |
| Stop Wasting My Time! (LAWA) | Kaddour, 2022 | [arXiv:2209.14981](https://arxiv.org/abs/2209.14981) | Checkpoint averaging during training |
| Muon is Scalable for LLM Training (Moonlight) | Liu et al. (Moonshot AI), 2025 | [arXiv:2502.16982](https://arxiv.org/abs/2502.16982) | Muon at scale |
| Kimi K2: Open Agentic Intelligence | Kimi Team, 2025 | [arXiv:2507.20534](https://arxiv.org/abs/2507.20534) | MuonClip |
| Better & Faster Large Language Models via Multi-token Prediction | Gloeckle et al. (Meta), 2024 | [arXiv:2404.19737](https://arxiv.org/abs/2404.19737) | Multi-token prediction |
| Large Language Diffusion Models (LLaDA) | Nie et al., 2025 | [arXiv:2502.09992](https://arxiv.org/abs/2502.09992) | Masked-diffusion language modelling |
| Scaling Data-Constrained Language Models | Muennighoff et al., 2023 | [arXiv:2305.16264](https://arxiv.org/abs/2305.16264) | Repeating data |
| AI models collapse when trained on recursively generated data | Shumailov et al., 2024 | [nature.com](https://www.nature.com/articles/s41586-024-07566-y) | Model collapse |

---

**That is the whole run.** Go back to the [Contents](./README.md), open the [Runbook](runbook.html) for recipes, or the [Techniques index](techniques.html) to find any method by name.

[← Back to Contents](./README.md)
