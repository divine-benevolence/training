---
title: "Training Multimodal Models"
description: "How vision–language models are trained and evaluated: the encoder–projector–LLM recipe, cross-attention adapters and native early fusion; the stage sequence from projector alignment through interleaved multimodal pre-training to SFT and RL, and what each stage freezes; visual token budgets for fixed, native and tiled resolution and video, computed here; packing variable-length images across GPUs (measured); keeping the text model intact; and evaluating without being fooled — blind baselines, hallucination probes, harness and resolution settings, contamination."
related:
  - { id: lm-data, why: "Corpora, filtering and mixtures for LLMs and VLMs." }
  - { id: vision, why: "The vision encoders these models build on." }
  - { id: evals, why: "MMMU, RealWorldQA and the other multimodal evals, card by card." }
  - { id: models, why: "Multimodal architectures across generations." }
---

[← Back to Contents](./README.md)

# Training Multimodal Models

> **The one-sentence version:** Most multimodal models are a language model taught to read a second kind of token: a pretrained vision encoder turns pixels into vectors, a small projector maps them into the LLM's embedding space, and a sequence of stages — align the projector with everything else frozen, pre-train on interleaved image–text data, fine-tune on instructions, then RL — teaches the whole to see without forgetting how to write; the hard parts are the token budget, which images dominate, and evaluation, where a model can score well without looking.

Everything in Parts I–IV still applies: the loss is next-token cross-entropy on text, the optimizer is AdamW, the parallelism is the same. What changes is that a sample is no longer a run of text tokens. It carries images, frames or audio whose token counts vary by two orders of magnitude, pass through a second network, and carry no loss of their own. This chapter covers vision–language models (VLMs), the case with the most published recipes; audio follows the same pattern with a speech encoder in place of the vision tower.

## Three ways to connect a vision model

| Design | How images enter | Examples | Training consequence |
|---|---|---|---|
| **Encoder + projector** (late fusion) | A pretrained ViT encodes the image; an MLP projects each patch feature into the LLM's embedding space; the visual tokens are spliced into the text sequence | LLaVA (2023), Qwen2-VL and Qwen2.5-VL, InternVL, Molmo | Cheap to build from existing parts; images lengthen every sequence |
| **Cross-attention adapters** | New gated cross-attention layers inside the LLM attend to the image features; the text sequence does not grow | Flamingo (2022), Llama 3.2 Vision | The LLM can stay frozen, so text ability is exactly preserved; many new parameters |
| **Early fusion** (native) | Images become discrete tokens (or patches) in one shared vocabulary; one transformer is trained on mixed sequences from scratch | Chameleon (2024), Gemini, Llama 4 | No separate encoder to align; a full pre-training run, with new stability problems |

Llama 3's vision models insert a cross-attention layer after every fourth self-attention layer (Meta, 2024); for Llama 3.2 Meta trained the adapters and the image encoder but did not update the language model, so the vision models are drop-in replacements for the text ones. Chameleon trained 7 B and 34 B early-fusion models on interleaved text and image tokens and needed QK-norm, z-loss (Chapter 3) and, at 34 B, a changed norm placement to stop the slow logit growth and divergences that competing modalities caused late in training. The encoder + projector design dominates open models because it reuses a strong LLM and a strong encoder, and it is the one the rest of this chapter follows.

<figure class="plate" data-plate="vlm" data-states="stage 1 · align|stage 2 · pre-train|stage 3 · SFT|stage 4 · RL"><div class="fig"></div><figcaption><span class="fg-no">Plate 40.1</span>An encoder + projector VLM and what each training stage updates. Highlighted modules are trained in that stage; dimmed ones are frozen. Stage 1 trains only the projector, so a randomly initialised layer cannot push noise into the pretrained towers. Stage 2 unfreezes everything on large multimodal data. Many recipes freeze the encoder again for instruction tuning and RL. Loss is computed only on text tokens.</figcaption></figure>

{% include tech.html id="cross-attn-adapter" %}

{% include tech.html id="early-fusion" %}

## The stages

The vision encoder itself usually arrives pretrained: a CLIP or SigLIP ViT trained contrastively on billions of image–text pairs (Chapter 3's InfoNCE, Chapter 38). SigLIP's sigmoid loss scores each image–text pair independently, so it needs no batch-wide softmax and trains well at smaller batch sizes. From there:

| Stage | Data | Trained | Typical learning rate | Why |
|---|---|---|---|---|
| **1 · Projector alignment** | Image–caption pairs (10⁵–10⁷) | Projector only | ~1e-3 | Teach the projector to map visual features into the LLM's input space while both towers are frozen |
| **2 · Multimodal pre-training** | Interleaved web documents, dense captions, OCR, documents, charts, grounding, video, plus text-only data (10¹¹–10¹² tokens) | Everything (encoder often at a lower LR) | LLM ~1e-5 – 1e-4; encoder lower | Perception at scale: reading text in images, layouts, counting, localisation |
| **3 · Instruction tuning (SFT)** | Visual question answering, chart and document QA, multi-image and video conversations, text-only SFT | Projector + LLM (encoder often frozen) | ~1e-5 – 2e-5 | Follow instructions about images; answer formats |
| **4 · Preference and RL** | Preference pairs that target hallucination; prompts with checkable answers | LLM (± projector) | ~1e-6 | Fewer hallucinated details; verifiable visual reasoning |

LLaVA-1.5 is the minimal version: stage 1 on 558 K captions and stage 3 on a 665 K instruction mix, about a day on one 8-GPU A100 node. Qwen2-VL is the large version: it trains the ViT first on image–text pairs, then unfreezes everything for a second pre-training phase of about 800 B image-related tokens, then freezes the ViT and instruction-tunes the LLM; Qwen2.5-VL grew pre-training to about 4 T tokens.

{% include recipe.html id="llava15" %}

{% include tech.html id="projector-align" %}

**What the ablations say.** Apple's MM1 study (McKinzie et al., 2024) varied one design choice at a time. Image resolution, the encoder's capacity and the encoder's pre-training data mattered most; the design of the vision–language connector mattered comparatively little. In the data, captions drove zero-shot performance, interleaved image–text documents drove few-shot (in-context) performance, and text-only data was needed to keep language ability. Most later recipes follow these conclusions: spend on resolution and data, keep the projector simple — a two-layer MLP.

**Data is the dominant lever** after resolution. Alt-text scraped with images is short and noisy, so most recipes re-caption images with dense, long captions — written by a strong model, or, in Molmo's PixMo, spoken by human annotators and transcribed. OCR-heavy data (documents, slides, screenshots, charts with their underlying tables) teaches reading; grounding data (boxes or points tied to phrases) teaches localisation; interleaved documents (OBELICS, MMC4) teach the model to reason across several images and the text between them.

## The token budget

A ViT cuts the image into square patches — 14 or 16 pixels on a side — and produces one feature per patch. An LLM pays for every token it is given, so the question for training is how many tokens one image becomes:

```python
import math
# How many tokens one image becomes: square patches, then merge×merge neighbours folded into one token.
def grid_tokens(h, w, patch, merge=1):
    return math.ceil(h / (patch * merge)) * math.ceil(w / (patch * merge))

def tiled_tokens(h, w, tile, patch, merge, max_tiles=12):
    cols, rows = max(1, round(w / tile)), max(1, round(h / tile))
    while cols * rows > max_tiles:                     # shrink the tile grid until it fits the budget
        cols, rows = (cols - 1, rows) if cols >= rows else (cols, rows - 1)
    return (cols * rows + 1) * grid_tokens(tile, tile, patch, merge)   # + 1 global thumbnail

cases = [
    ("fixed 336 px, patch 14 (LLaVA-1.5)", "336x336",   grid_tokens(336, 336, 14)),
    ("native res, patch 14, 2x2 merge",    "448x448",   grid_tokens(448, 448, 14, 2)),
    ("native res, patch 14, 2x2 merge",    "1344x1008", grid_tokens(1008, 1344, 14, 2)),
    ("native res, patch 14, 2x2 merge",    "1920x1080", grid_tokens(1080, 1920, 14, 2)),
    ("448 tiles + thumbnail, 2x2 merge",   "1344x1008", tiled_tokens(1008, 1344, 448, 14, 2)),
    ("video: 64 frames, 2 merged in time", "448x448",   64 // 2 * grid_tokens(448, 448, 14, 2)),
]
print(f"{'front end':37s} {'input':>10s} {'visual tokens':>14s}")
for name, size, n in cases:
    print(f"{name:37s} {size:>10s} {n:14,d}")

# Where the compute goes for one SFT sample: a 1344x1008 photo, a 60-token question, a 150-token answer.
N_llm, N_vit = 8e9, 0.6e9                              # an 8 B language model, a 0.6 B vision encoder
vis, q, a = grid_tokens(1008, 1344, 14, 2), 60, 150
patches = 4 * vis                                      # the encoder runs on patches before the 2x2 merge
f_llm, f_vit = 6 * N_llm * (vis + q + a), 6 * N_vit * patches
print(f"\nsequence {vis + q + a:,} tokens, {vis / (vis + q + a):.0%} of them visual")
print(f"vision encoder share of training FLOPs: {f_vit / (f_llm + f_vit):.0%}")
print(f"tokens that carry loss: {a} of {vis + q + a:,} ({a / (vis + q + a):.1%})")
```

```text
front end                                  input  visual tokens
fixed 336 px, patch 14 (LLaVA-1.5)       336x336            576
native res, patch 14, 2x2 merge          448x448            256
native res, patch 14, 2x2 merge        1344x1008          1,728
native res, patch 14, 2x2 merge        1920x1080          2,691
448 tiles + thumbnail, 2x2 merge       1344x1008          1,792
video: 64 frames, 2 merged in time       448x448          8,192

sequence 1,938 tokens, 89% of them visual
vision encoder share of training FLOPs: 21%
tokens that carry loss: 150 of 1,938 (7.7%)
```

Three things follow. First, **images dominate sequences**: one ordinary photo at native resolution is 1,728 tokens, 89 % of this sample, and a minute of video is thousands more. Second, the encoder is not free: running on four patches per merged token, it is a fifth of this sample's training FLOPs when it is being trained (frozen, it needs only its forward pass). Third, only 7.7 % of the tokens carry loss, so tokens per second overstates learning; count supervised tokens when comparing runs.

The front ends trade detail for tokens:

- **Fixed resolution** resizes everything to one square (336 px: 576 tokens). Simple, but small text in documents becomes unreadable and wide images are distorted.
- **Token merging** concatenates each 2 × 2 block of patch features into one vector before the projector — InternVL's pixel shuffle, Qwen2-VL's MLP merger — for 4× fewer tokens at little cost in accuracy. Resamplers (BLIP-2's Q-Former, Flamingo's Perceiver) compress further to a fixed 32–64 tokens, at a cost in fine detail.
- **Native (dynamic) resolution** keeps the aspect ratio and lets the token count follow the pixel count, with 2-D position encodings in the ViT (Qwen2-VL; NaViT's patch-and-pack). A `max_pixels` setting caps the cost and is a hyperparameter of both training and evaluation.
- **Tiling** (any-res) cuts a large image into encoder-sized crops plus a low-resolution thumbnail (LLaVA-NeXT, InternVL), so a fixed-resolution encoder can read a document page.
- **Video** samples frames at a fixed rate or count and merges adjacent frames in time (Qwen2-VL merges pairs of frames); the frame count is the main cost knob and must be reported with any video result.

Change the resolution, patch size, merge and frame count, and see what it does to the sequence and the FLOPs:

<div class="lab" data-lab="vistok"></div>

{% include tech.html id="token-merge" %}

{% include tech.html id="dynamic-res" %}

## Training mechanics that differ

**Loss masking.** Visual placeholder tokens never carry loss: their "targets" are not text. In SFT, as in Chapter 27, the prompt and the user's turns are masked too, so loss falls only on the assistant's answers. In captioning stages, the caption carries loss.

**What to freeze, and at what learning rate.** A randomly initialised projector sends large, meaningless gradients into whatever is behind it; that is why stage 1 trains it alone. Once everything is unfrozen, recipes give the encoder a learning rate several times lower than the LLM's (or layer-wise decay), because a contrastively trained ViT is easily damaged and its features are what the LLM has just learned to read. Freezing the encoder again for SFT and RL is common and saves its backward pass.

**Keeping the language model.** Multimodal training on narrow data degrades text ability like any narrow fine-tuning (Chapter 27). The remedies are the ones MM1 measured — keep text-only data in every stage — and the cross-attention route, which leaves the LLM untouched. Track a text-only benchmark suite alongside the multimodal one from the first step.

**Packing and load balance.** With images of 256 to 2,560 tokens, some samples text-only and some carrying a dozen video frames, a fixed number of samples per GPU leaves most GPUs waiting for the one that drew the video. Packing by tokens (Chapter 24) fixes the language model's share, but not the encoder's, whose work follows the number of images:

```python
import numpy as np
rng = np.random.default_rng(0)
# A multimodal SFT mix: 30 % text-only, 50 % one image, 15 % two to four images, 5 % short videos.
def sample():                                        # -> (text tokens, visual tokens)
    kind = rng.choice(4, p=[0.3, 0.5, 0.15, 0.05])
    n_img = [0, 1, int(rng.integers(2, 5)), int(rng.integers(8, 33))][kind]
    per = 256 if kind == 3 else int(rng.choice([256, 576, 1024, 1728, 2560]))   # dynamic resolution
    return int(rng.lognormal(5.8, 0.8)) + 1, n_img * per

ranks, cap = 64, 16384                               # 64 data-parallel ranks, 16K-token packed rows
def step(scheme):
    tok, vis = np.zeros(ranks), np.zeros(ranks)      # LLM work ∝ all tokens; encoder work ∝ visual tokens
    if scheme == "8 samples per rank":
        for r in range(ranks):
            for _ in range(8):
                t, v = sample(); tok[r] += t + v; vis[r] += v
    else:                                            # first-fit decreasing into the emptiest rank with room
        for t, v in sorted((sample() for _ in range(ranks * 12)), key=lambda s: -(s[0] + s[1])):
            for r in np.argsort(tok):
                if tok[r] + t + v <= cap:
                    tok[r] += t + v; vis[r] += v; break
    return tok.mean() / tok.max(), vis.mean() / vis.max()   # each part waits for its slowest rank

print(f"{'batching':20s} {'LLM busy':>9s} {'encoder busy':>13s}")
for scheme in ["8 samples per rank", "pack by tokens"]:
    llm, enc = np.mean([step(scheme) for _ in range(100)], axis=0)
    print(f"{scheme:20s} {llm:9.2f} {enc:13.2f}")
```

```text
batching              LLM busy  encoder busy
8 samples per rank        0.48          0.42
pack by tokens            1.00          0.89
```

Averaged over 100 steps on 64 ranks, eight samples per rank keeps the language model busy only 48 % of the step: the slowest rank sets the pace. Packing into 16K-token rows brings it to 100 %, but the encoder's work is still uneven (89 %), because a row of text and a row of one large image have the same length and very different numbers of patches. That residue matters when the encoder is large, or when it sits in its own pipeline stage, where its slowest rank stalls the pipe. Llama 3's vision training reported the same kind of heterogeneity — some tokens cost far more computation than others — and gave every pipeline stage the same mix of four self-attention layers and one cross-attention layer; it also had to accumulate gradients in FP32 once the image path was added, because BF16 accumulation was unstable (Meta, 2024).

**Parallelism.** The encoder is small next to the LLM, so it is usually replicated or sharded with FSDP while the LLM uses the full N-D layout of Chapter 21; pipelined setups often place it on the first stage, with fewer LLM layers there to compensate. Context parallelism (Chapter 18) arrives earlier than for text: a long video exceeds a single GPU's sequence length long before a document does.

## Post-training: SFT, hallucination and RL

Visual SFT follows Chapter 27: chat templates with image placeholders, assistant-only loss, broad coverage (charts, documents, screenshots, natural images, multi-image, video, text-only) to avoid forgetting. Two problems are specific.

**Object hallucination.** VLMs describe things that are not there, because the language prior ("a kitchen usually has a refrigerator") outweighs weak visual evidence. Preference optimisation on pairs that differ only in hallucinated details — RLHF-V's fine-grained corrections, and many DPO variants (Chapter 29) — is the standard fix, and reduces hallucination rates measurably on the probes below.

**Visual RL with checkable rewards.** Chapter 30's recipe carries over wherever the answer can be checked: multiple-choice and numeric answers to chart, geometry and science questions; intersection-over-union between a predicted and a reference box; whether a predicted point falls inside an object's mask; exact match on a document field. Reasoning VLMs trained this way think in text about the image; the reward hacks are the usual ones plus a visual one — answering from the question's wording without using the image, which the blind baseline below detects.

## Evaluating multimodal models

| Family | Benchmarks | What it measures | Watch for |
|---|---|---|---|
| Expert reasoning | MMMU, MMMU-Pro, MathVista | College-level questions over diagrams, charts and figures | Many questions answerable from the text alone |
| Documents, charts, OCR | DocVQA, ChartQA, InfoVQA, OCRBench, AI2D | Reading text, tables and layouts | Resolution caps at eval; train splits in SFT mixes |
| General perception | MMBench, MMStar, RealWorldQA | Recognition, counting, spatial relations | Option-order and prompt sensitivity |
| Hallucination | POPE, HallusionBench, CHAIR (captions) | Claiming objects or facts the image does not show | Yes-bias inflates recall-style scores |
| Video | Video-MME, MVBench, long-video suites | Temporal understanding over seconds to an hour | Frame count and subtitles change scores |
| Open-ended | MM-Vet, arena-style pairwise votes | Free-form answers | LLM-judge version and length bias |

The pitfalls, roughly in order of how often they mislead:

1. **The model did not need the image.** MMStar (Chen et al., 2024) found that many questions in popular benchmarks can be answered with no image at all — GeminiPro scored 42.9 % on MMMU with the image removed — and that some VLMs beat their own text backbones on such questions, a sign of leaked benchmark data in multimodal training. Always run a **blind baseline**: the same model and prompts with the image blank or removed. The gap between the two scores is the part that measures vision. MMMU-Pro rebuilt MMMU by filtering out text-answerable questions and adding a setting where the question is part of the image; scores fell sharply.
2. **Resolution and frame settings.** A model trained at native resolution and evaluated with a low `max_pixels` loses document and chart accuracy for reasons unrelated to its weights. Report pixels per image and frames per video with every number.
3. **Harness and answer extraction.** Prompt templates, option formatting, and how a free-form answer is parsed into "B" or "3.5" move scores by points. Compare models in one harness (VLMEvalKit and lmms-eval are the shared ones) and publish its configuration.
4. **Contamination.** Benchmark images live on the web, and many SFT mixtures include the *training* splits of DocVQA, ChartQA and others. Training on a benchmark's train split is legitimate if stated; a score that rises sharply after it is in-distribution performance, not transfer.
5. **Hallucination needs its own measure.** POPE asks balanced yes/no questions ("Is there a dog in the image?") with negatives sampled at random, by frequency and adversarially by co-occurrence; a model that says "yes" too often scores high recall and low precision, so read both, and the yes-ratio.
6. **Text-only regression.** Evaluate the text suite of Chapter 24 at every checkpoint; a multimodal win that costs five points of maths is a regression.

During training, the cheapest signals are a held-out multimodal loss per data source (captions, OCR, interleaved, video, text-only), a small blind-baseline gap tracked over checkpoints, and a hallucination probe; full benchmark suites on a few checkpoints confirm them.

## Key Takeaways

- Most VLMs are a pretrained vision encoder, a small projector and an LLM; cross-attention adapters keep the LLM frozen; early fusion trains one model on mixed tokens from scratch and needs extra stability measures.
- Train in stages: align the projector with both towers frozen, pre-train on interleaved, captioned, OCR and grounding data with everything unfrozen (encoder at a lower LR), then SFT and RL, often with the encoder frozen again.
- Resolution and data matter more than the connector design; dense re-captions and text-only data in every stage are standard.
- Images dominate sequences — a photo at native resolution is over a thousand tokens — so token merging, resolution caps and frame counts are first-order cost knobs, and only the text answer carries loss.
- Pack by tokens to balance the LLM; the encoder's load follows the number of images and stays uneven.
- Evaluate with a blind baseline, fixed resolution and frame settings, one harness, a hallucination probe read as precision and recall, and the text suite alongside.

## Check Yourself

<details class="check"><summary>A team starts VLM training with everything unfrozen and a freshly initialised projector, and the model's text benchmarks drop several points in the first few hundred steps. What happened, and what is the standard fix?</summary><p>The random projector feeds meaningless vectors into the LLM, and the large loss on image-conditioned text sends large gradients into the pretrained LLM (and encoder), damaging them before the projector has learned anything useful. Train the projector alone first (stage 1, both towers frozen, a higher learning rate such as 1e-3), then unfreeze with a lower LR for the encoder and keep text-only data in the mix.</p></details>

<details class="check"><summary>Your VLM scores 61 % on a chart benchmark. With the images removed, it scores 48 %. What do you report, and what does the 48 % tell you?</summary><p>Report both. The 48 % is what the model gets from the question text, answer options and priors alone — possibly from memorised benchmark items. Only the 13-point gap is evidence of reading the chart. If the blind score is far above chance, check for contamination and for questions that are answerable without the image, and prefer filtered versions such as MMMU-Pro.</p></details>

<details class="check"><summary>Tokens per second doubled after switching from fixed 336-px images to native resolution with 2 × 2 merging, but training is no faster to reach the same validation loss. Why might that be?</summary><p>Throughput counts all tokens, and most are visual tokens that carry no loss. Native resolution changes how many visual tokens each image produces and therefore the number of supervised tokens per second, which is what drives learning; it also changes the mix (more tokens on large images, fewer on small ones). Compare supervised tokens per second, and check that packing keeps both the LLM and the encoder balanced.</p></details>

<details class="check"><summary>Why does POPE sample negatives by co-occurrence, and what does a model with a strong yes-bias look like on it?</summary><p>Adversarial negatives ask about objects that often appear with what is in the image ("a fork" for a picture of a plate), which is exactly where the language prior produces hallucinations. A yes-biased model answers "yes" to most questions: high recall, low precision, a yes-ratio well above 50 % on a balanced set, and an accuracy that looks acceptable only on the random split.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Visual Instruction Tuning (LLaVA) | Liu et al., 2023 | [arXiv:2304.08485](https://arxiv.org/abs/2304.08485) | Encoder + projector + LLM; two-stage training |
| Improved Baselines with Visual Instruction Tuning (LLaVA-1.5) | Liu et al., 2023 | [arXiv:2310.03744](https://arxiv.org/abs/2310.03744) | MLP projector, 558 K + 665 K data, hyperparameters, one day on 8 A100s |
| Flamingo: a Visual Language Model for Few-Shot Learning | Alayrac et al. (DeepMind), 2022 | [arXiv:2204.14198](https://arxiv.org/abs/2204.14198) | Gated cross-attention into a frozen LM; Perceiver resampler |
| BLIP-2 | Li et al. (Salesforce), 2023 | [arXiv:2301.12597](https://arxiv.org/abs/2301.12597) | Q-Former with 32 learned queries |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Cross-attention every fourth layer; heterogeneous pipeline stages; FP32 gradient accumulation |
| Llama 3.2: Revolutionizing edge AI and vision | Meta, 2024 | [ai.meta.com](https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/) | Adapters trained with the language model frozen |
| Chameleon: Mixed-Modal Early-Fusion Foundation Models | Chameleon Team (Meta), 2024 | [arXiv:2405.09818](https://arxiv.org/abs/2405.09818) | Early fusion; QK-norm, z-loss and norm placement for stability |
| Qwen2-VL | Wang et al. (Qwen), 2024 | [arXiv:2409.12191](https://arxiv.org/abs/2409.12191) | Native dynamic resolution, 2 × 2 merger, three-stage schedule |
| Qwen2.5-VL Technical Report | Bai et al. (Qwen), 2025 | [arXiv:2502.13923](https://arxiv.org/abs/2502.13923) | Pre-training grown to about 4 T tokens |
| How Far Are We to GPT-4V? (InternVL 1.5) | Chen et al., 2024 | [arXiv:2404.16821](https://arxiv.org/abs/2404.16821) | Dynamic 448-px tiling with a thumbnail; pixel shuffle to 256 tokens per tile |
| MM1: Methods, Analysis & Insights from Multimodal LLM Pre-training | McKinzie et al. (Apple), 2024 | [arXiv:2403.09611](https://arxiv.org/abs/2403.09611) | Resolution and encoder over connector; roles of caption, interleaved and text data |
| Patch n' Pack: NaViT | Dehghani et al. (Google), 2023 | [arXiv:2307.06304](https://arxiv.org/abs/2307.06304) | Native-resolution ViT with sequence packing |
| Sigmoid Loss for Language Image Pre-Training (SigLIP) | Zhai et al. (Google), 2023 | [arXiv:2303.15343](https://arxiv.org/abs/2303.15343) | Pairwise sigmoid contrastive loss |
| Molmo and PixMo | Deitke et al. (AI2), 2024 | [arXiv:2409.17146](https://arxiv.org/abs/2409.17146) | Spoken dense captions; pointing data |
| OBELICS | Laurençon et al. (Hugging Face), 2023 | [arXiv:2306.16527](https://arxiv.org/abs/2306.16527) | Interleaved image–text web documents |
| RLHF-V | Yu et al., 2023 | [arXiv:2312.00849](https://arxiv.org/abs/2312.00849) | Fine-grained corrective preferences against hallucination |
| Are We on the Right Way for Evaluating Large Vision-Language Models? (MMStar) | Chen et al., 2024 | [arXiv:2403.20330](https://arxiv.org/abs/2403.20330) | Questions answerable without images; 42.9 % on MMMU blind |
| MMMU | Yue et al., 2023 | [arXiv:2311.16502](https://arxiv.org/abs/2311.16502) | Expert multimodal reasoning benchmark |
| MMMU-Pro | Yue et al., 2024 | [arXiv:2409.02813](https://arxiv.org/abs/2409.02813) | Filtering text-answerable questions; vision-only setting |
| Evaluating Object Hallucination in Large Vision-Language Models (POPE) | Li et al., 2023 | [arXiv:2305.10355](https://arxiv.org/abs/2305.10355) | Polling with random, popular and adversarial negatives |
| VLMEvalKit | Duan et al., 2024 | [arXiv:2407.11691](https://arxiv.org/abs/2407.11691) | A shared evaluation harness |

---

**Next:** [Chapter 41 — Training & Evaluating Agents](41_agentic_training.md) — from one answer to many steps: trajectories, environments and multi-turn RL.

[← Back to Contents](./README.md)
