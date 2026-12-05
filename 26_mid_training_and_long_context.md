---
title: "Mid-Training & Long Context"
description: "The phase between pre-training and post-training: annealing on curated data while the learning rate decays, using annealing to measure data value, checkpoint averaging; then extending the context window — why models are trained short first, how RoPE encodes position (verified), what breaks beyond the training length, position interpolation, NTK-aware scaling, YaRN and base-frequency changes compared dimension by dimension, long-context data, systems and evaluation."
related:
  - { id: lm-long-context, why: "Long-context architectures and evaluation from the modelling side." }
  - { id: lm-data, why: "Curating the high-quality mixes used for annealing." }
  - { id: mo-attention, why: "Attention kernels that make long sequences affordable." }
---

[← Back to Contents](./README.md)

# Mid-Training & Long Context

> **The one-sentence version:** The last part of pre-training is now its own phase: while the learning rate decays, the data mix shifts toward the highest-quality, maths, code and instruction-like sources (annealing), and the context window is stretched from a few thousand to over a hundred thousand tokens by rescaling the rotary position frequencies and training briefly on long documents.

"Mid-training" names what happens between bulk pre-training and post-training: the model is still trained with next-token prediction on raw-ish text, but on a deliberately different distribution and with different goals. Two jobs dominate — make the most of the learning-rate decay, and extend the context length.

## Annealing on high-quality data

Chapter 5 showed that much of a run's final loss improvement happens during the learning-rate decay, when the noise floor falls. Mid-training exploits that: whatever data the model sees while the learning rate goes to zero has outsized influence on the final model. So the mix changes for the decay phase — more curated web text, mathematics, code, textbooks, synthetic question-answer data, instruction-like data — typically for a few hundred billion tokens.

- **OLMo 2** split training into a pre-training stage and a mid-training stage on the "Dolmino" mix (high-quality web, maths, encyclopaedic and synthetic data) with the learning rate annealed to zero, and averaged ("souped") several mid-training runs with different data orders.
- **Llama 3** annealed on the final 40 M tokens with up-weighted high-quality sources and averaged the checkpoints of the annealing phase.
- WSD schedules (Chapter 5) make this convenient: the long stable phase is shared, and several decay branches with different mixes can be run from the same checkpoint and compared.

{% include tech.html id="annealing" %}

Annealing doubles as a **measurement tool**. Because a small decay on a candidate dataset moves benchmark scores measurably, Llama 3 and others estimate the value of a new data source by annealing a mid-sized model on a mixture containing it (for example 30 % of the decay tokens) and comparing against a control — far cheaper than a full pre-training ablation.

## Why context is extended late

Training at 128K tokens from the start would be wasteful: attention costs grow with sequence length (quadratically for the score computation), activations per sequence grow linearly, and most documents are short, so most long rows would be packed short documents anyway. Instead, models pre-train at 4K–8K and extend at the end, in one or several stages. Llama 3 extended 8K → 128K in six stages over about 800 B tokens, moving to the next length only when short-context performance had recovered and needle-in-a-haystack retrieval at the current length was solved. DeepSeek-V3 used two stages (32K, then 128K) with YaRN.

## How RoPE encodes position

Rotary position embedding (Su et al., 2021) rotates each pair of query and key dimensions by an angle proportional to the token's position, with a different frequency per pair: $\theta_i = b^{-2i/d}$ for base $b$ (10,000 originally; 500,000 in Llama 3). Because rotating the query by $m\theta$ and the key by $n\theta$ leaves an angle of $(m-n)\theta$ between them, attention scores depend only on relative position:

```python
import math, torch
torch.manual_seed(0)
def rope(x, pos, base=10_000.0, freq_scale=None):
    d = x.shape[-1]
    inv_freq = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)     # θ_i, one per pair of dimensions
    if freq_scale is not None:
        inv_freq = inv_freq * freq_scale
    angle = pos * inv_freq
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * torch.cos(angle) - x2 * torch.sin(angle),
                        x1 * torch.sin(angle) + x2 * torch.cos(angle)], -1).flatten(-2)

d = 128
q, k = torch.randn(2, d, dtype=torch.float64).unbind(0)
print(f"score(query at 10, key at 3) = {rope(q, 10) @ rope(k, 3):.6f}   "
      f"score(query at 1007, key at 1000) = {rope(q, 1007) @ rope(k, 1000):.6f}")
for base in (1e4, 5e5):
    wavelength = 2 * math.pi * base ** (torch.arange(0, d, 2, dtype=torch.float64) / d)
    print(f"base {base:>9,.0f}: wavelengths {wavelength[0]:.1f} … {wavelength[-1]:,.0f} tokens; "
          f"pairs that never complete a turn within 8K tokens: {(wavelength > 8192).sum().item()} of {d // 2}")
```

```text
score(query at 10, key at 3) = -13.385519   score(query at 1007, key at 1000) = -13.385519
base    10,000: wavelengths 6.3 … 54,410 tokens; pairs that never complete a turn within 8K tokens: 14 of 64
base   500,000: wavelengths 6.3 … 2,559,196 tokens; pairs that never complete a turn within 8K tokens: 29 of 64
```

The high-frequency pairs rotate every few tokens and encode fine local order; the low-frequency pairs rotate so slowly that within the training length they never complete a full turn. Those are the problem. At positions beyond the training length, the slow pairs reach angles the model has never seen, attention patterns break, and quality collapses — RoPE models do not extrapolate. A larger base makes more pairs slow (29 of 64 at base 500,000), which is part of why Llama 3 chose it: more dimensions behave smoothly with distance.

## Rescaling the frequencies

Every extension method changes the frequencies so that positions up to the new length $sL$ map onto angles similar to those seen in training, then fine-tunes briefly:

- **Position interpolation** (PI; Chen et al., 2023) divides every frequency by $s$: position $sL$ looks like position $L$. Simple, but the high-frequency pairs lose resolution — neighbouring tokens become hard to distinguish.
- **NTK-aware scaling** increases the base instead, which barely changes high frequencies and interpolates low ones by up to $s$. Changing the base (with fine-tuning) is also called adjusted base frequency.
- **YaRN** (Peng et al., 2023) interpolates per pair by wavelength: pairs that complete many turns within the training length are left alone, pairs that complete fewer than one are fully interpolated, with a linear ramp between; it also sharpens attention slightly (queries and keys multiplied by $0.1 \ln s + 1$) to compensate for the flatter attention distribution at long range. Llama 3.1's scaling is a similar wavelength-dependent scheme.

For an 8K → 128K extension ($s$ = 16) with base 500,000:

```python
import math, torch
d, s, L, base = 128, 16, 8192, 5e5
idx = torch.arange(0, d, 2, dtype=torch.float64)
inv_freq = base ** (-idx / d)
wavelength = 2 * math.pi / inv_freq
pi = torch.full_like(inv_freq, 1 / s)                                     # position interpolation
ntk = (base * s ** (d / (d - 2))) ** (-idx / d) / inv_freq               # raise the base
rotations = L / wavelength                                               # turns completed within the training length
ramp = ((rotations - 1) / (32 - 1)).clamp(0, 1)                         # YaRN: α = 1, β = 32
yarn = (1 - ramp) / s + ramp
print("frequency multipliers per dimension pair (1 = unchanged, 1/16 = fully interpolated):")
for i in (0, 16, 32, 48, 63):
    print(f"  pair {i:2d}, wavelength {wavelength[i]:>11,.0f} tokens:  PI ×{pi[i]:.3f}   NTK ×{ntk[i]:.3f}   YaRN ×{yarn[i]:.3f}")
print(f"YaRN query/key scale: {0.1 * math.log(s) + 1:.3f}")
```

```text
frequency multipliers per dimension pair (1 = unchanged, 1/16 = fully interpolated):
  pair  0, wavelength           6 tokens:  PI ×0.062   NTK ×1.000   YaRN ×1.000
  pair 16, wavelength         167 tokens:  PI ×0.062   NTK ×0.495   YaRN ×1.000
  pair 32, wavelength       4,443 tokens:  PI ×0.062   NTK ×0.245   YaRN ×0.088
  pair 48, wavelength     118,143 tokens:  PI ×0.062   NTK ×0.121   YaRN ×0.062
  pair 63, wavelength   2,559,196 tokens:  PI ×0.062   NTK ×0.063   YaRN ×0.062
YaRN query/key scale: 1.277
```

PI squeezes everything; NTK leaves the fastest pair alone and squeezes progressively; YaRN keeps all pairs that rotate many times within 8K exactly as trained and interpolates only those that do not. Compare them on the full spectrum in the lab.

<div class="lab" data-lab="rope"></div>

{% include tech.html id="rope-scaling" %}

All of these need **fine-tuning** at the new length to work well — typically a few billion to a few hundred billion tokens, a small fraction of pre-training. Without it, YaRN and NTK scaling give some extrapolation for free; PI does not.

## Long-context data and training

- **Data.** Genuinely long documents — books, long-form articles, code repositories concatenated by dependency, long transcripts — up-sampled, mixed with ordinary short data so that short-context ability does not regress. Synthetic long tasks (retrieval, multi-document QA, summarising long inputs) are added in some recipes and in post-training.
- **Progressive lengths.** Several stages with growing length, each until loss and retrieval at that length recover.
- **Batch in tokens.** Keep tokens per batch roughly constant, so the number of sequences per batch falls as length grows.
- **Systems.** Activation memory per sequence grows linearly: context parallelism (Chapter 18) — Llama 3 used CP 16 at 128K — activation checkpointing, document masking, FlashAttention with variable-length support.
- **Post-training must keep it.** If SFT and RL data are all short, long-context ability degrades; Llama 3 included long-context SFT examples (synthetic QA over long documents) to keep it.

## Evaluating long context

**Needle-in-a-haystack** (retrieve a planted fact from a long distractor text) is necessary but easy; most extended models pass it. Harder suites — RULER (multi-key retrieval, variable tracking, aggregation), HELMET, and long-document QA — reveal that effective context is often much shorter than the advertised window. Positional biases ("lost in the middle": information in the middle of the context is used worse than at the start or end) also show up. Evaluate at several lengths, and check that short-context benchmarks did not regress.

## Key Takeaways

- Mid-training anneals the learning rate on curated, high-quality, maths, code and instruction-like data; what the model sees during the decay matters most. Annealing runs also measure the value of data cheaply.
- Models pre-train at 4K–8K and extend to 128K+ at the end, in stages, with a small fraction of the compute.
- RoPE encodes relative position by rotating dimension pairs at different frequencies; low-frequency pairs that never complete a turn within the training length break beyond it.
- PI scales all frequencies, NTK-aware scaling raises the base, YaRN interpolates by wavelength and sharpens attention; all need some fine-tuning at the new length.
- Long-context training needs long documents mixed with short data, context parallelism and document masking; post-training must preserve it; evaluate with RULER-style tasks, not only needles.

## Check Yourself

<details class="check"><summary>Why do the high-frequency RoPE dimensions not need interpolation when extending the context?</summary><p>They complete many full rotations within the original training length, so the model has already seen every angle they can take; positions beyond the training length produce angles that are familiar. Only the low-frequency dimensions reach new angles, and interpolating the high-frequency ones would only blur fine-grained local order.</p></details>

<details class="check"><summary>A team extends a model from 8K to 128K using only long books, and short-context benchmarks drop by several points. What went wrong?</summary><p>The extension data distribution was too different from pre-training: training only on long books shifts the model away from its general mix. Mix long documents with ordinary short pre-training data (and ideally high-quality data), extend in stages, and monitor short-context benchmarks.</p></details>

<details class="check"><summary>Why can annealing a model on a candidate dataset estimate that dataset's value more cheaply than a pre-training ablation?</summary><p>During the learning-rate decay, data has outsized and fast-acting influence on the model's final capabilities, so a short anneal (billions of tokens) on a mixture containing the candidate data moves benchmarks measurably, whereas mixing it into a full pre-training run requires training to completion for each variant.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| RoFormer: Enhanced Transformer with Rotary Position Embedding | Su et al., 2021 | [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | RoPE |
| Extending Context Window of Large Language Models via Positional Interpolation | Chen et al. (Meta), 2023 | [arXiv:2306.15595](https://arxiv.org/abs/2306.15595) | Position interpolation |
| YaRN: Efficient Context Window Extension of Large Language Models | Peng et al., 2023 | [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) | NTK-by-parts interpolation and temperature |
| Effective Long-Context Scaling of Foundation Models | Xiong et al. (Meta), 2023 | [arXiv:2309.16039](https://arxiv.org/abs/2309.16039) | Adjusted base frequency, long-context continual training |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Six-stage extension, annealing, data-value annealing |
| 2 OLMo 2 Furious | OLMo Team (AI2), 2024 | [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | Mid-training on Dolmino, model souping |
| MiniCPM: Unveiling the Potential of Small Language Models | Hu et al., 2024 | [arXiv:2404.06395](https://arxiv.org/abs/2404.06395) | WSD with high-quality decay data |
| RULER: What's the Real Context Size of Your Long-Context Language Models? | Hsieh et al. (NVIDIA), 2024 | [arXiv:2404.06654](https://arxiv.org/abs/2404.06654) | Long-context evaluation |
| Lost in the Middle | Liu et al., 2023 | [arXiv:2307.03172](https://arxiv.org/abs/2307.03172) | Positional bias in long contexts |

---

**Next:** [Chapter 27 — Supervised Fine-Tuning](27_supervised_fine_tuning.md) — teaching a base model to be an assistant.

[← Back to Contents](./README.md)
