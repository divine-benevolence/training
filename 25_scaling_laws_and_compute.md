---
title: "Scaling Laws & Compute Planning"
description: "Planning a run before spending the compute: loss as a power law in parameters and tokens, the Kaplan and Chinchilla results and the 20-tokens-per-parameter rule, the parametric fit and its replication, compute-optimal allocation computed for real budgets, the isoFLOP method reproduced on synthetic runs, over-training for inference, data-constrained scaling, predicting downstream performance, and scaling hyperparameters."
related:
  - { id: lm-scaling, why: "Scaling laws from the modelling side." }
  - { id: chips-economics, why: "What a FLOP costs on different hardware." }
---

[← Back to Contents](./README.md)

# Scaling Laws & Compute Planning

> **The one-sentence version:** Pre-training loss falls as a predictable power law in model size and training tokens, so small experiments can tell you how to spend a large budget — about 20 tokens per parameter minimises loss for a fixed training compute, and models meant to be served at scale are deliberately trained far longer than that because a smaller model is cheaper to run.

A frontier pre-training run cannot be tuned by trial and error. Scaling laws are the reason it does not need to be: the loss of models trained with the same recipe follows smooth power laws over many orders of magnitude, so a family of runs costing a fraction of a percent of the budget predicts what the big one will reach, and how to split the compute between parameters and data.

## Power laws in N and D

Kaplan et al. (2020) found that loss scales as a power of each resource when the others are not limiting: $L(N) \propto N^{-0.076}$ in parameters, $L(D) \propto D^{-0.095}$ in tokens. Training compute is $C \approx 6ND$ (Chapter 13), so for a fixed $C$ a bigger model sees fewer tokens. Kaplan concluded that parameters should grow much faster than data ($N_\text{opt} \propto C^{0.73}$) — which is why GPT-3 had 175B parameters but only 300B tokens.

Hoffmann et al. (2022) revisited the question with learning-rate schedules matched to each run's length (Kaplan's runs used one schedule length, which penalised short runs) and found that parameters and tokens should grow **equally**: $N_\text{opt} \propto C^{0.5}$, $D_\text{opt} \propto C^{0.5}$, at about 20 tokens per parameter. Their 70B **Chinchilla**, trained on 1.4 T tokens with the compute of the 280B Gopher, outperformed it across the board. They fit a parametric form:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},$$

where $E$ is the irreducible loss (the entropy of text), and the two power-law terms are the penalties for a finite model and finite data. Minimising $L$ subject to $6ND = C$ gives the compute-optimal allocation. A careful replication (Besiroglu et al., 2024) found the published coefficients inconsistent with the paper's own results and refit them; the refit agrees with the 20-tokens-per-parameter rule:

```python
import numpy as np
E, A, B, a, b = 1.8172, 482.01, 2085.43, 0.3478, 0.3658     # refit of Chinchilla's parametric law (Besiroglu et al., 2024)
loss = lambda N, D: E + A / N ** a + B / D ** b
G = (a * A / (b * B)) ** (1 / (a + b))
def optimal(C):                                              # minimise loss subject to C = 6 N D
    N = G * (C / 6) ** (b / (a + b))
    return N, C / 6 / N

print("compute-optimal allocation:")
for C in (1e21, 1e22, 1e23, 5.76e23, 1e24, 3.8e25):
    N, D = optimal(C)
    print(f"  C = {C:7.1e} FLOPs: N = {N / 1e9:6.1f} B, D = {D / 1e12:5.2f} T tokens, D/N = {D / N:3.0f}, loss {loss(N, D):.3f}")

N8, D8 = 8e9, 15e12
No, Do = optimal(6 * N8 * D8)
print(f"8B on 15T tokens: loss {loss(N8, D8):.3f};  same compute spent optimally: {No / 1e9:.0f}B on {Do / 1e12:.1f}T, loss {loss(No, Do):.3f}")
print(f"an 8B model's loss with unlimited data: {E + A / N8 ** a:.3f}")
```

```text
compute-optimal allocation:
  C = 1.0e+21 FLOPs: N =    2.8 B, D =  0.06 T tokens, D/N =  22, loss 2.306
  C = 1.0e+22 FLOPs: N =    9.0 B, D =  0.18 T tokens, D/N =  20, loss 2.141
  C = 1.0e+23 FLOPs: N =   29.4 B, D =  0.57 T tokens, D/N =  19, loss 2.032
  C = 5.8e+23 FLOPs: N =   72.2 B, D =  1.33 T tokens, D/N =  18, loss 1.974
  C = 1.0e+24 FLOPs: N =   95.9 B, D =  1.74 T tokens, D/N =  18, loss 1.960
  C = 3.8e+25 FLOPs: N =  618.7 B, D = 10.24 T tokens, D/N =  17, loss 1.892
8B on 15T tokens: loss 2.022;  same compute spent optimally: 81B on 1.5T, loss 1.968
an 8B model's loss with unlimited data: 1.990
```

The 5.8e23 row is Chinchilla's own budget (5.76 × 10²³ FLOPs), and the law puts the optimum close to the 70B/1.4T model they trained. Do not read the absolute loss values too literally — they depend on the dataset and tokeniser of the original study — but the *allocation* transfers well across recipes. Explore the trade-off in the lab: move along an iso-compute curve and watch the loss go through its minimum.

<div class="lab" data-lab="scaling"></div>

{% include tech.html id="chinchilla" %}

## Fitting your own law: the isoFLOP method

Published coefficients are for someone else's data and architecture; serious runs fit their own. The most robust method (Hoffmann et al.'s "approach 2") trains several model sizes at each of a few fixed compute budgets, fits a parabola to loss versus log model size for each budget to find its minimum, and then fits a power law through the minima. On synthetic "runs" generated from the law above with measurement noise:

```python
import numpy as np
E, A, B, a, b = 1.8172, 482.01, 2085.43, 0.3478, 0.3658
loss = lambda N, D: E + A / N ** a + B / D ** b
true_opt = lambda C: (a * A / (b * B)) ** (1 / (a + b)) * (C / 6) ** (b / (a + b))
rng = np.random.default_rng(0)
minima = []
for C in (1e18, 1e19, 1e20, 1e21):                            # four compute budgets
    Ns = np.logspace(np.log10(true_opt(C)) - 1, np.log10(true_opt(C)) + 1, 9)   # nine model sizes each
    Ls = np.array([loss(N, C / 6 / N) for N in Ns]) + rng.normal(0, 0.005, Ns.size)   # "measured" final losses
    c2, c1, _ = np.polyfit(np.log(Ns), Ls, 2)                 # parabola in log N
    minima.append((C, np.exp(-c1 / (2 * c2))))
    print(f"budget {C:.0e}: fitted N_opt = {minima[-1][1] / 1e6:7.1f} M   (true {true_opt(C) / 1e6:7.1f} M)")
slope, _ = np.polyfit(np.log([c for c, _ in minima]), np.log([n for _, n in minima]), 1)
print(f"fitted N_opt ∝ C^{slope:.3f}   (true exponent {b / (a + b):.3f})")
```

```text
budget 1e+18: fitted N_opt =    79.5 M   (true    80.5 M)
budget 1e+19: fitted N_opt =   258.2 M   (true   262.2 M)
budget 1e+20: fitted N_opt =   851.4 M   (true   853.5 M)
budget 1e+21: fitted N_opt =  2694.5 M   (true  2778.5 M)
fitted N_opt ∝ C^0.511   (true exponent 0.513)
```

Thirty-six small runs recover the exponent to within a percent. In practice the runs span 10¹⁸–10²² FLOPs, each with its own tuned learning rate and a schedule matching its length, and the fit is extrapolated two to four orders of magnitude. Llama 3's team did exactly this, found the compute-optimal model for their 3.8 × 10²⁵ FLOP budget to be about 402B parameters on 16.55 T tokens, and trained 405B on about 15.6 T. The law fitted on Chinchilla's data would have said about 620B on 10 T (the last row of the first table) — a reminder that the optimum depends on the data, tokeniser and architecture, and why large runs fit their own.

## Training past the optimum

"Compute-optimal" minimises *training* compute for a given loss. A model that will serve trillions of tokens should minimise training *plus inference* cost, and inference cost scales with parameter count. The output above makes the trade-off concrete: training an 8B model on 15 T tokens (Llama 3 8B) reaches a loss only a few percent worse than the compute-optimal 81B model for the same budget — and that 81B model would cost ten times more per generated token, forever. The flip side is the last line: an 8B model can never reach the larger model's loss however much data it sees, because its finite-size term does not go away. Sardana et al. (2023) formalise the trade-off; in practice small open models are now trained at 1,000+ tokens per parameter (Llama 3 8B: ~1,900; Qwen3 small models on 36 T tokens).

## When data runs out

The supply of high-quality text is finite. Muennighoff et al. (2023) measured what repetition costs: up to about **four epochs** of the same data are nearly as good as fresh data; beyond that the value of repeated tokens decays quickly, and past ~16 epochs extra compute is almost wasted. Their data-constrained law adds an "effective data" term that saturates with repetition. Responses in practice: up-weight and repeat the best sources a few times, add code and maths (which help reasoning), generate synthetic data with stronger models, and spend more compute per token (larger models, longer training of smaller ones on the same data).

## Predicting what matters

Loss is not what users experience; benchmark accuracy is. Downstream metrics often look "emergent" — flat, then rising sharply — when plotted against scale, but much of that is the metric (exact-match accuracy is a hard threshold on a smoothly improving probability). Two-step prediction works better: predict the loss (or the log-likelihood of correct answers) on a task from compute with a scaling law, then map that to accuracy with a sigmoid fitted on smaller models. Llama 3 used this to forecast the 405B model's ARC-Challenge score from runs four orders of magnitude cheaper.

## Scaling the hyperparameters too

A law fitted across model sizes is only valid if every run is well tuned, and the best learning rate and batch size change with scale. Two strategies:

- **Fit them.** DeepSeek's LLM report fitted the optimal batch size and learning rate as power laws of compute from small sweeps, then used the extrapolated values for its large runs. The critical batch size grows with the amount of data (Chapter 8).
- **Parameterise them away.** μP (maximal update parameterisation) and its successors choose initialisation and per-layer learning rates so that the optimal values stay constant as width grows; tune on a small proxy and transfer (Chapter 36).

Scaling laws have also been fitted for mixture-of-experts sparsity, for training precision (lower precision acts like fewer effective parameters; Kumar et al., 2024), for distillation, and for RL compute — the method is general.

## Key Takeaways

- Loss follows L = E + A/N^α + B/D^β; with C ≈ 6ND, compute-optimal training uses about 20 tokens per parameter and grows N and D equally with compute.
- Kaplan's N-heavy prescription came from mismatched schedules; Chinchilla corrected it; a replication refit the coefficients and kept the 20× rule.
- Fit your own law with isoFLOP sweeps on small, well-tuned runs, and extrapolate a few orders of magnitude.
- Over-train small models for inference: a slightly worse loss buys a much cheaper model to serve — but a small model has a loss floor no data can break.
- Up to ~4 epochs of repetition are nearly free; beyond, returns fall quickly.
- Predict benchmarks in two steps (compute → loss → accuracy) and scale hyperparameters with fitted laws or μP.

## Check Yourself

<details class="check"><summary>You have 1e23 FLOPs. Roughly what model size and token count are compute-optimal?</summary><p>With D ≈ 20N and C = 6ND = 120N², N ≈ √(1e23/120) ≈ 29 B parameters and D ≈ 580 B tokens — matching the fitted law's 29B / 0.57T.</p></details>

<details class="check"><summary>Why might a company train a 7B model on 10 T tokens instead of the compute-optimal ~100B-scale model for the same compute?</summary><p>Because inference dominates lifetime cost: a 7B model costs a small fraction per token to serve, fits on smaller hardware and runs with lower latency. The loss penalty for over-training is modest, while serving savings scale with usage.</p></details>

<details class="check"><summary>A team fits a scaling law on small runs that all used the same learning rate and a cosine schedule set for 100 B tokens, even for runs that stopped at 10 B tokens. What bias does this introduce?</summary><p>The short runs stop before their learning rate has decayed, so their losses are worse than they should be; the fit then undervalues additional data relative to parameters — exactly the error in Kaplan et al. that Chinchilla corrected. Each run needs a schedule matched to its own length (or a WSD schedule with a proper cooldown).</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Scaling Laws for Neural Language Models | Kaplan et al. (OpenAI), 2020 | [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | Power laws in N, D, C |
| Training Compute-Optimal Large Language Models (Chinchilla) | Hoffmann et al. (DeepMind), 2022 | [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | 20 tokens per parameter, isoFLOP method, parametric law |
| Chinchilla Scaling: A replication attempt | Besiroglu et al. (Epoch AI), 2024 | [arXiv:2404.10102](https://arxiv.org/abs/2404.10102) | Refit coefficients used here |
| Scaling Data-Constrained Language Models | Muennighoff et al., 2023 | [arXiv:2305.16264](https://arxiv.org/abs/2305.16264) | Value of repeated data |
| Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws | Sardana et al., 2023 | [arXiv:2401.00448](https://arxiv.org/abs/2401.00448) | Inference-aware allocation |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | IsoFLOP fit for 405B, two-step benchmark prediction |
| DeepSeek LLM: Scaling Open-Source Language Models with Longtermism | DeepSeek-AI, 2024 | [arXiv:2401.02954](https://arxiv.org/abs/2401.02954) | Scaling laws for batch size and learning rate |
| Are Emergent Abilities of Large Language Models a Mirage? | Schaeffer et al., 2023 | [arXiv:2304.15004](https://arxiv.org/abs/2304.15004) | Emergence as a metric artefact |
| Scaling Laws for Precision | Kumar et al., 2024 | [arXiv:2411.04330](https://arxiv.org/abs/2411.04330) | Precision in scaling laws |

---

**Next:** [Chapter 26 — Mid-Training & Long Context](26_mid_training_and_long_context.md) — annealing on the best data and stretching the context window.

[← Back to Contents](./README.md)
