---
title: "Hyperparameters, µP & Reproducibility"
description: "Which hyperparameters matter and how to search them (random search, ASHA, PBT, the tuning playbook), how optimal learning rates move with width, batch and compute, µP measured here — the learning-rate optimum drifting under standard parametrization and staying put under µP — depth and other transfer rules, where non-determinism comes from (shown here), a bitwise-identical resume, seed variance, and keeping a lab notebook."
related:
  - { id: lm-scaling, why: "Scaling laws, including fits for optimal learning rate and batch size." }
  - { id: lm-optim, why: "Optimizers and their hyperparameters for LLMs." }
  - { id: evals, why: "How much evaluation noise to expect between runs." }
---

[← Back to Contents](./README.md)

# Hyperparameters, µP & Reproducibility

> **The one-sentence version:** Spend your tuning budget on the learning rate first, search randomly or with early stopping rather than on grids, use a parametrization (µP) or fitted scaling rules so that what you tune on a small model holds for the large one, and make every run resumable and re-runnable bit for bit — because you cannot interpret a 0.3 % difference without knowing how much two seeds of the same run differ.

Every earlier chapter introduced hyperparameters: learning rate and schedule (Chapter 5), initialisation (Chapter 6), regularisation (Chapter 7), batch size (Chapter 8), precision (Chapters 11 and 34). This chapter is about choosing them systematically, carrying them across scale, and making the results trustworthy.

## What matters, in order

For a fixed architecture and dataset, the rough order of importance is:

1. **Learning rate** (peak value) — routinely worth more than everything else combined.
2. **Schedule and warmup** (shape, warmup length, final value), and **batch size**, which interacts with the learning rate (Chapter 8).
3. **Weight decay** and other regularisation (dropout, augmentation, label smoothing for vision).
4. **Optimizer details**: Adam's β₂ and ε, gradient-clipping threshold.
5. **Initialisation scales** and output multipliers — rarely tuned directly, but µP below is a principled way to set them.

Google's *Deep Learning Tuning Playbook* (Godbole et al., 2023) adds a useful vocabulary: in each experiment, decide which hyperparameters are **scientific** (the ones whose effect you are measuring), which are **nuisance** (must be re-tuned for each value of the scientific ones for the comparison to be fair — the learning rate almost always is), and which are **fixed**. Comparing two architectures at one shared learning rate measures which one prefers that learning rate.

## Searching

- **Random beats grid** (Bergstra & Bengio, 2012): with a few important dimensions among many, a grid wastes most trials repeating values of the important ones; random search tries a new value of every dimension each time. Sample learning rates and weight decays log-uniformly.
- **Bayesian optimisation** (Optuna's TPE, Gaussian processes) models the response surface and proposes promising trials; most useful when trials are expensive and the space is small.
- **Early stopping of bad trials**: successive halving, Hyperband and its asynchronous version **ASHA** (Li et al., 2018) start many trials, keep the best fraction at each rung and give survivors more budget. Most bad configurations are visibly bad early.
- **Population-based training (PBT)** (Jaderberg et al., 2017): a population trains in parallel; periodically the worst copy the weights of the best and perturb their hyperparameters, producing a hyperparameter *schedule* in one run's wall-clock time.

{% include tech.html id="hp-search" %}

None of this is affordable at frontier scale, where one run is the whole budget. There the strategy is to tune small models and transfer.

## How the optimum moves with scale

The best learning rate is not a constant of nature. In the standard parametrization (SP) — PyTorch's default initialisation and one global learning rate — it moves with:

- **Width**: wider layers sum more terms, so the same per-weight update changes activations more; with Adam the optimal learning rate falls roughly as 1/width for hidden layers.
- **Batch size**: larger batches tolerate (and need) larger learning rates, linearly for SGD and roughly as the square root for Adam, up to the critical batch size (Chapter 8).
- **Training length and compute**: longer runs prefer lower peaks. DeepSeek LLM fitted power laws for the optimal learning rate (decreasing) and batch size (increasing) as functions of compute budget, and set its large runs from those fits; StepFun and others have published similar fits since.

Fitting such curves takes a grid of small runs at several scales, with every point re-tuned. µP removes the width dependence by construction.

## µP: make the optimum stop moving

The maximal update parametrization (Yang & Hu, 2021; Yang et al., 2022) chooses how initialisation, per-layer learning rates and output multipliers scale with width so that every layer's activations change by Θ(1) per step at any width — neither vanishing (lazy, kernel-like training) nor exploding. For Adam, relative to a base width with width multiplier m = width / base width:

| | Input layer and biases | Hidden (width × width) weights | Output layer |
|---|---|---|---|
| Initialisation std | 1/√fan_in | 1/√fan_in | 0 (or 1/fan_in) |
| Adam learning rate | η | **η / m** | η |
| Forward multiplier | 1 | 1 | **1 / m** on the logits |

The payoff is **µTransfer**: tune on a narrow proxy and use the same hyperparameters at full width. Below, a three-layer MLP is trained at three widths over a sweep of learning rates, in SP and in µP:

<!-- check: rtol=0.5 -->
```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(2048, 32)
teacher = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 10))
with torch.no_grad(): Y = teacher(X).argmax(1)                  # a fixed random classification task

BASE = 64
def make(width, mup):
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(32, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 10))
    mult = width / BASE
    if mup:
        nn.init.normal_(m[0].weight, std=1 / math.sqrt(32))
        nn.init.normal_(m[2].weight, std=1 / math.sqrt(width))
        nn.init.zeros_(m[4].weight)                                  # muP: zero (or 1/fan_in^2) output init
    return m, mult

def run(width, lr, mup, steps=200):
    m, mult = make(width, mup)
    if mup:   # Adam under muP: hidden (width x width) weights get lr / width multiplier; everything else keeps lr
        groups = [{"params": [m[0].weight, m[0].bias, m[2].bias, m[4].weight, m[4].bias], "lr": lr},
                  {"params": [m[2].weight], "lr": lr / mult}]
    else:
        groups = [{"params": m.parameters(), "lr": lr}]
    opt = torch.optim.Adam(groups)
    g, tail = torch.Generator().manual_seed(2), []
    for s in range(steps):
        i = torch.randint(0, len(X), (128,), generator=g)
        out = m(X[i]) / (mult if mup else 1)                         # muP: output multiplier 1 / width multiplier
        loss = F.cross_entropy(out, Y[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if s >= steps - 50:
            tail.append(loss.item())
    return sum(tail) / len(tail)        # mean over the last 50 steps: one reading at a high lr is mostly luck

lrs = [2.0 ** k for k in range(-13, -2)]
print("mean training loss over the last 50 of 200 steps")
print(f"{'lr = 2^k, k =':>27}" + " ".join(f"{k:>4}" for k in range(-13, -2)))
for mup in (False, True):
    print("muP" if mup else "standard parametrization")
    for width in (64, 256, 1024):
        losses = [run(width, lr, mup) for lr in lrs]
        best = min(range(len(lrs)), key=lambda k: losses[k])
        print(f"  width {width:4d}  best 2^{int(math.log2(lrs[best])):<4}  " + " ".join(f"{l:4.2f}" for l in losses))
```

```text
mean training loss over the last 50 of 200 steps
              lr = 2^k, k = -13  -12  -11  -10   -9   -8   -7   -6   -5   -4   -3
standard parametrization
  width   64  best 2^-6    2.08 1.82 1.28 0.65 0.35 0.20 0.13 0.12 0.15 0.41 1.25
  width  256  best 2^-8    1.41 0.81 0.41 0.20 0.08 0.04 0.07 0.17 0.25 0.75 2.09
  width 1024  best 2^-9    0.45 0.24 0.11 0.04 0.01 0.05 0.08 0.13 0.38 1.68 2.08
muP
  width   64  best 2^-6    2.01 1.80 1.30 0.71 0.37 0.20 0.10 0.09 0.25 0.42 1.25
  width  256  best 2^-6    2.00 1.76 1.15 0.57 0.29 0.13 0.05 0.04 0.13 0.22 0.47
  width 1024  best 2^-6    2.00 1.76 1.13 0.54 0.27 0.11 0.04 0.04 0.11 0.13 0.28
```

Read the rows as curves; each value is the training loss averaged over the last 50 steps, because at a high learning rate a single reading mostly records where an oscillation happened to stop. Under the standard parametrization the best learning rate falls as the model widens — 2⁻⁶ → 2⁻⁸ → 2⁻⁹, a factor of two to four for every 4× of width — and the whole curve slides left: 2⁻⁴, harmless at width 64 (0.41), is near divergence at 1024 (1.68), and a learning rate tuned on the narrow model would be wrong for the wide one. Under µP the curves for widths 256 and 1024 almost coincide value for value (2.00, 1.76, 1.15 against 2.00, 1.76, 1.13, …) and the optimum is 2⁻⁶ at every width — tuned on the small model, the learning rate is right for the large one. The drift in SP is gentle here because this MLP has a single width × width matrix; in a transformer, where nearly every matrix is width × width, it is larger. (Within this 200-step toy, the widest µP model is no better than the middle one; µP promises a stable optimum, and in real training wider µP models are reliably better at the transferred settings.)

{% include tech.html id="mup" %}

In practice:

- **Coordinate check.** Before trusting µP, train a few steps at several widths and plot the size of each layer's activations; under a correct implementation they stay flat with width. A missed multiplier shows up as a slope.
- **What transfers.** Width transfer is well established: Yang et al. tuned a 40 M-parameter proxy and transferred to GPT-3 6.7 B, beating the published model; Cerebras-GPT and MiniCPM used µP for their families. Depth needs its own rules (Depth-µP, residual-branch scaling of 1/√L; CompleteP extends transfer across depth); batch size and training length still need the scaling rules above.
- **Details that break it.** Weight decay (scale it so that η·λ behaves consistently), Adam's ε (must shrink with width or it dominates tiny hidden-layer updates), attention logits (µP scales them by 1/d_head instead of 1/√d_head), and any layer someone forgot to tag. u-µP (Blake et al., 2024) combines µP with unit scaling, which also helps low-precision training.

## Where non-determinism comes from

Two runs with the same code and seed can still differ, for reasons that range from avoidable to fundamental:

- **Unseeded randomness**: Python's `random`, NumPy, PyTorch CPU and CUDA generators, and each data-loader worker's generator (seed them via a `generator` and `worker_init_fn`).
- **Data order**: shuffling, sharding across ranks, and which worker delivers which batch first.
- **Kernel choices**: cuDNN's autotuner (`torch.backends.cudnn.benchmark = True`) may pick different algorithms run to run; some kernels use atomic additions whose order varies (scatter, index_add, embedding backward).
- **Floating-point non-associativity**: any change in reduction order — a different number of GPUs, a different tensor-parallel split, a different NCCL algorithm, a library upgrade — changes the low bits, and training amplifies low-bit differences into visibly different runs within thousands of steps.

The last point needs no GPU to demonstrate; the second half of this snippet shows what a bitwise-identical resume requires:

```python
import os, random, tempfile, torch, torch.nn as nn, torch.nn.functional as F
# 1. Floating-point addition is not associative: the same numbers summed in a different order differ.
torch.manual_seed(0)
x = torch.randn(1_000_000)
a, b = x.sum(), x[torch.randperm(len(x))].sum()
print(f"same numbers, two orders: {a.item():.6f} vs {b.item():.6f}  (equal: {bool(a == b)})")

# 2. A bitwise-identical resume: save model, optimizer, RNG streams and the data position.
data = torch.randn(512, 16); target = data @ torch.randn(16, 1)
def make():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 64), nn.Dropout(0.1), nn.ReLU(), nn.Linear(64, 1))
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3)
def train(model, opt, sampler, start, stop):
    for step in range(start, stop):
        idx = torch.randint(0, 512, (32,), generator=sampler)       # the data order has its own generator
        loss = F.mse_loss(model(data[idx]), target[idx])
        opt.zero_grad(); loss.backward(); opt.step()

model, opt = make(); sampler = torch.Generator().manual_seed(1)
train(model, opt, sampler, 0, 200)
uninterrupted = [p.detach().clone() for p in model.parameters()]

model, opt = make(); sampler = torch.Generator().manual_seed(1)
train(model, opt, sampler, 0, 100)
ckpt = {"model": model.state_dict(), "opt": opt.state_dict(), "step": 100,
        "torch_rng": torch.get_rng_state(), "sampler": sampler.get_state(), "py_rng": random.getstate()}
path = os.path.join(tempfile.mkdtemp(), "ckpt.pt")
torch.save(ckpt, path)
del model, opt, sampler                                             # ... the job is pre-empted ...

ckpt = torch.load(path, weights_only=False)
model, opt = make(); model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"])
torch.set_rng_state(ckpt["torch_rng"]); random.setstate(ckpt["py_rng"])   # dropout masks continue the same stream
sampler = torch.Generator(); sampler.set_state(ckpt["sampler"])           # the data order continues where it stopped
train(model, opt, sampler, ckpt["step"], 200)
print("resumed run bitwise identical:", all(torch.equal(p, q) for p, q in zip(model.parameters(), uninterrupted)))

model, opt = make(); model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"])
train(model, opt, torch.Generator().manual_seed(1), ckpt["step"], 200)     # forgot the RNG and data state
print("resume without RNG/data state identical:", all(torch.equal(p, q) for p, q in zip(model.parameters(), uninterrupted)))
```

```text
same numbers, two orders: -1561.453125 vs -1561.452637  (equal: False)
resumed run bitwise identical: True
resume without RNG/data state identical: False
```

Summing the same million numbers in a different order changes the seventh significant digit. And a resume is bitwise identical only if the checkpoint carries, besides weights and optimizer state, every random stream — here the dropout generator and the data sampler. Restore the weights alone and the run continues from the right place but on a different trajectory.

For bitwise reproducibility on one machine configuration: seed everything; `torch.use_deterministic_algorithms(True)` (raises an error on operations without a deterministic implementation) with `CUBLAS_WORKSPACE_CONFIG=:4096:8`; `cudnn.benchmark = False`; seeded data-loader workers; and a stateful data loader (`torchdata`'s `StatefulDataLoader`) whose position is checkpointed. Expect deterministic kernels to be somewhat slower, and do not expect identical bits across different GPU counts, parallel layouts or library versions.

{% include tech.html id="determinism" %}

## Seed variance and what counts as a result

Because runs are chaotic, the right question is not "is run B better than run A?" but "is the difference larger than seed-to-seed variance?". Picard (2021) trained the same small vision models with thousands of seeds and found spreads large enough to turn a typical published improvement into noise; Madaan et al. (2024) measured seed variance of LLM benchmark scores and found it substantial for small models and noisy benchmarks. Practical rules:

- Run the baseline with three or more seeds before believing small effects; report means and spreads.
- Change one thing at a time, re-tuning the learning rate (a nuisance parameter) for each candidate.
- Prefer smooth, low-variance metrics (validation loss, averaged benchmark suites) for decisions; check headline benchmarks afterwards.
- Compare at equal compute or tokens, not equal steps, when batch size differs.

## The lab notebook

The run you cannot reproduce is the one you will need. Log for every run: the full resolved config (not just the overrides), git commit and diff, container image or package lock, hardware and parallel layout, data versions and mixture, random seeds, and the command line; log metrics to an experiment tracker (Weights & Biases, MLflow, TensorBoard) and keep a short human-written note on why the run exists and what it showed. Name runs so that a list of them reads like the history of the project. The runbook page of this site collects the recipes; your notebook should collect your deviations from them.

## Key Takeaways

- Tune the learning rate first; then schedule, warmup and batch size; then weight decay; then optimizer details.
- Random search beats grids; ASHA stops bad trials early; PBT discovers schedules; treat the learning rate as a nuisance parameter in every comparison.
- Optimal learning rates move with width, batch size and compute; fitted scaling rules or µP carry tuning across scale.
- µP scales hidden-layer Adam learning rates by 1/m, zero-initialises the output layer and divides logits by m, so the best learning rate stops drifting with width; verify with coordinate checks.
- Floating-point non-associativity makes most large runs non-reproducible across configurations; bitwise resumes need every RNG stream and the data position in the checkpoint.
- Measure seed variance before interpreting small differences; log everything needed to rerun.

## Check Yourself

<details class="check"><summary>You compare two architectures at the learning rate tuned for the first one, and the second is 1 % worse. What can you conclude?</summary><p>Very little. The learning rate is a nuisance hyperparameter: the second architecture may have a different optimum, so the comparison partly measures which model prefers the first one's learning rate. Re-tune the learning rate (at least a coarse sweep) for each architecture, and repeat with several seeds to know whether 1 % exceeds seed variance.</p></details>

<details class="check"><summary>Under µP, why is the output layer initialised at zero and its logits divided by the width multiplier?</summary><p>The output layer sums over a hidden dimension that grows with width. With standard initialisation its output would grow with width at initialisation, and its updates would change logits faster in wider models. Dividing by m keeps each update's effect on the logits width-independent, and zero initialisation keeps the starting logits at zero rather than at a width-dependent random value, so the same learning rate is right at every width.</p></details>

<details class="check"><summary>A pre-empted job resumes from its checkpoint and its loss curve continues smoothly, but not on exactly the same values as a reference run that was never interrupted. Is something wrong?</summary><p>Not necessarily wrong, but the checkpoint is incomplete if bitwise resumes are expected: it probably lacks RNG states (dropout, sampling) or the data loader's position, so the resumed run sees different batches or masks. It could also be a change in the number of GPUs or parallel layout on restart, which changes reduction order. For debugging and exact ablations, save and restore all RNG and data-loader state and resume on the same configuration.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Deep Learning Tuning Playbook | Godbole et al. (Google), 2023 | [github.com](https://github.com/google-research/tuning_playbook) | Scientific, nuisance and fixed hyperparameters; incremental tuning |
| Random Search for Hyper-Parameter Optimization | Bergstra & Bengio, 2012 | [jmlr.org](https://www.jmlr.org/papers/v13/bergstra12a.html) | Random versus grid search |
| A System for Massively Parallel Hyperparameter Tuning (ASHA) | Li et al., 2018 | [arXiv:1810.05934](https://arxiv.org/abs/1810.05934) | Asynchronous successive halving |
| Population Based Training of Neural Networks | Jaderberg et al. (DeepMind), 2017 | [arXiv:1711.09846](https://arxiv.org/abs/1711.09846) | PBT |
| Feature Learning in Infinite-Width Neural Networks (Tensor Programs IV) | Yang & Hu, 2021 | [arXiv:2011.14522](https://arxiv.org/abs/2011.14522) | The maximal update parametrization |
| Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer | Yang et al. (Microsoft, OpenAI), 2022 | [arXiv:2203.03466](https://arxiv.org/abs/2203.03466) | µTransfer, the Adam table, GPT-3 6.7 B transfer, coordinate checks |
| Tensor Programs VI: Feature Learning in Infinite-Depth Neural Networks (Depth-µP) | Yang et al., 2023 | [arXiv:2310.02244](https://arxiv.org/abs/2310.02244) | Transfer across depth |
| Don't be lazy: CompleteP enables compute-efficient deep transformers | Dey et al. (Cerebras), 2025 | [arXiv:2505.01618](https://arxiv.org/abs/2505.01618) | Depth-wise transfer |
| u-µP: The Unit-Scaled Maximal Update Parametrization | Blake et al. (Graphcore), 2024 | [arXiv:2407.17465](https://arxiv.org/abs/2407.17465) | µP with unit scaling |
| Cerebras-GPT | Dey et al. (Cerebras), 2023 | [arXiv:2304.03208](https://arxiv.org/abs/2304.03208) | µP for a model family |
| DeepSeek LLM: Scaling Open-Source Language Models with Longtermism | DeepSeek-AI, 2024 | [arXiv:2401.02954](https://arxiv.org/abs/2401.02954) | Scaling laws for learning rate and batch size |
| torch.manual_seed(3407) is all you need | Picard, 2021 | [arXiv:2109.08203](https://arxiv.org/abs/2109.08203) | Seed variance |
| Quantifying Variance in Evaluation Benchmarks | Madaan et al. (Meta), 2024 | [arXiv:2406.10229](https://arxiv.org/abs/2406.10229) | Seed variance of LLM benchmarks |
| Reproducibility | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/notes/randomness.html) | Seeds, deterministic algorithms, data-loader workers |

---

**Next:** [Chapter 37 — Frameworks & the Training Stack](37_frameworks_and_the_stack.md) — what to run all of this with.

[← Back to Contents](./README.md)
