---
title: "The Runbook"
description: "Plan and run a training job: checklists for before launch, the first hour, the long middle and the end of a run; the memory, parallelism, compute-optimal and MFU planners; and every recipe in the book with the hyperparameters real runs used — CIFAR-10 to DeepSeek-V3, SFT, LoRA, DPO, DAPO, distillation, QAT, QAD, FP8 and NVFP4."
wide: true
---

# The Runbook

> **The one-sentence version:** Everything you need open while you plan and babysit a training run — checklists that encode the failure modes of the previous forty-two chapters, four planners that turn a model and a cluster into memory, layout, token budget and days, and {{ site.data.recipes | size }} recipes with the hyperparameters published runs actually used.

Recipes marked **reported** reproduce what a paper or model card states; those marked **starting point** are defaults distilled from several sources, meant to be tuned. Every recipe links to its source and to the chapter that explains it.

## Checklists

<div class="cards">
<div class="card c1"><span class="k">before launch</span><h4>Plan on paper</h4>
<ul>
<li>Name the job and its loss (<a href="23_llm_training_lifecycle.html">Ch 23</a>); pick the closest recipe below.</li>
<li>Memory per GPU: weights + grads + optimizer + activations (<a href="12_memory.html">Ch 12</a>); if it does not fit, checkpoint → FSDP → TP/CP → PP (<a href="21_composing_parallelism.html">Ch 21</a>).</li>
<li>Compute: 6 · N · D FLOPs ÷ (GPUs · peak · MFU) = days (<a href="13_speed_and_profiling.html">Ch 13</a>, <a href="25_scaling_laws_and_compute.html">Ch 25</a>).</li>
<li>Tune on a small proxy (µP if you can) and fix the seed policy (<a href="36_hyperparameters_and_reproducibility.html">Ch 36</a>).</li>
</ul></div>
<div class="card c4"><span class="k">before launch</span><h4>Check the plumbing</h4>
<ul>
<li>Decode one batch: tokens, chat template, label mask, document masks (<a href="27_supervised_fine_tuning.html">Ch 27</a>).</li>
<li>Overfit one batch to near-zero loss; loss at step 0 ≈ ln(vocab) or ln(classes) (<a href="14_debugging_training.html">Ch 14</a>).</li>
<li>Save, kill and resume a checkpoint; compare against an uninterrupted run (<a href="22_checkpointing_and_fault_tolerance.html">Ch 22</a>).</li>
<li>Profile ten steps: data stalls, communication exposed, GEMM share (<a href="13_speed_and_profiling.html">Ch 13</a>).</li>
</ul></div>
<div class="card c2"><span class="k">first hour</span><h4>Watch closely</h4>
<ul>
<li>Loss falls on the expected curve; gradient norm settles after warmup (<a href="14_debugging_training.html">Ch 14</a>).</li>
<li>Throughput and MFU match the profile; no rank is slower than the rest.</li>
<li>For RL: reward rising, entropy not collapsing, response length sane, groups with signal (<a href="30_rl_for_reasoning.html">Ch 30</a>).</li>
<li>For FP8/FP4: loss within ~0.5 % of a BF16 reference (<a href="34_low_precision_training.html">Ch 34</a>).</li>
</ul></div>
<div class="card c5"><span class="k">long middle</span><h4>Keep it alive</h4>
<ul>
<li>Spikes: skip the batch, rewind, lower LR; log which data caused it (<a href="14_debugging_training.html">Ch 14</a>).</li>
<li>Failures: automatic restart from the latest checkpoint; checkpoint interval matched to failure rate (<a href="22_checkpointing_and_fault_tolerance.html">Ch 22</a>).</li>
<li>Evaluate checkpoints on a fixed suite; compare at equal tokens.</li>
<li>Write down every intervention in the run's notebook (<a href="36_hyperparameters_and_reproducibility.html">Ch 36</a>).</li>
</ul></div>
<div class="card c3"><span class="k">end of run</span><h4>Finish and ship</h4>
<ul>
<li>Decay (or anneal on curated data) and keep the final checkpoints (<a href="26_mid_training_and_long_context.html">Ch 26</a>).</li>
<li>Post-train: SFT → preferences → RL as needed (<a href="27_supervised_fine_tuning.html">Ch 27–30</a>).</li>
<li>For deployment: PTQ first; QAT/QAD if the gap is too large (<a href="32_quantization_aware_training.html">Ch 32</a>, <a href="33_quantization_aware_distillation.html">Ch 33</a>).</li>
<li>Evaluate the exported artefact, not the training checkpoint.</li>
</ul></div>
</div>

## Planners

Model and cluster in; memory, layout, token budget and wall-clock out. The same labs live in their chapters, where the reasoning behind each number is explained.

<div class="lab" data-lab="memory"></div>

<div class="lab" data-lab="planner"></div>

<div class="lab" data-lab="scaling"></div>

<div class="lab" data-lab="mfu"></div>

## Recipes

<div class="rb-toc">
{%- for r in site.data.recipes -%}
<a href="#r-{{ r.id }}">{{ r.name }}</a>
{%- endfor -%}
</div>

### Vision

<div class="recipes-grid">
{%- assign ids = "cifar10-resnet,imagenet-resnet50,deit-b" | split: "," -%}
{%- for id in ids -%}{% include recipe.html id=id nolink=true %}{%- endfor -%}
</div>

### LLM pre-training

<div class="recipes-grid">
{%- assign ids = "gpt2-124m,muon-lm,llama3-405b,deepseek-v3" | split: "," -%}
{%- for id in ids -%}{% include recipe.html id=id nolink=true %}{%- endfor -%}
</div>

### Post-training and distillation

<div class="recipes-grid">
{%- assign ids = "sft-full,lora-sft,dpo,dapo,kd-classic" | split: "," -%}
{%- for id in ids -%}{% include recipe.html id=id nolink=true %}{%- endfor -%}
</div>

### Multimodal and agents

<div class="recipes-grid">
{%- assign ids = "llava15,agentic-rl" | split: "," -%}
{%- for id in ids -%}{% include recipe.html id=id nolink=true %}{%- endfor -%}
</div>

### Training for deployment and low precision

<div class="recipes-grid">
{%- assign ids = "qat-cnn,qad-llm,fp8-te,nemotron3-nvfp4" | split: "," -%}
{%- for id in ids -%}{% include recipe.html id=id nolink=true %}{%- endfor -%}
</div>

Missing a recipe you rely on? Recipes live in `_data/recipes.yml`; each needs a name, hardware, the hyperparameters as reported, and a primary source.
