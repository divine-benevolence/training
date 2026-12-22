---
title: "The Lab Bench"
description: "All the interactive labs in one place: train a network in the browser, race optimizers, design schedules, push signals through depth, find the critical batch size, slide the FP16 window, size memory and MFU, step through ring all-reduce and pipeline schedules, plan N-D parallelism and compute-optimal runs, and explore RoPE, LoRA, DPO, GRPO, distillation, the STE, QAD and FP8/FP4 scaling, visual token budgets and pass@k for agents."
wide: true
---

# The Lab Bench

> **The one-sentence version:** {{ site.data.labs | size }} labs, each running the same equations as its chapter (tested against them), so you can change a number and see what training does before you spend GPU hours finding out.

Every lab runs in your browser from pure functions in `assets/js/tr-core.js`, which `tools/test_labs.js` checks against known values. Pick one from the shelf, or scroll down the bench.

<div class="cards">
{%- for lab in site.data.labs -%}
<a class="card {{ lab.k }}" href="#lab-{{ lab.id }}"><span class="k">ch {{ lab.ch | slice: 0, 2 }} · lab</span><h4>{{ lab.name }}</h4><p>{{ lab.what }}</p></a>
{%- endfor -%}
</div>

## Part I — the loop

<div class="lab" data-lab="playground"></div>

<div class="lab" data-lab="optrace"></div>

<div class="lab" data-lab="lrsched"></div>

<div class="lab" data-lab="init"></div>

<div class="lab" data-lab="batch"></div>

## Part II — one GPU

<div class="lab" data-lab="precision"></div>

<div class="lab" data-lab="memory"></div>

<div class="lab" data-lab="mfu"></div>

## Part III — many GPUs

<div class="lab" data-lab="allreduce"></div>

<div class="lab" data-lab="pipeline"></div>

<div class="lab" data-lab="planner"></div>

## Part IV — LLMs

<div class="lab" data-lab="scaling"></div>

<div class="lab" data-lab="rope"></div>

<div class="lab" data-lab="lora"></div>

<div class="lab" data-lab="dpo"></div>

<div class="lab" data-lab="grpo"></div>

<div class="lab" data-lab="kdtemp"></div>

## Part V — training for deployment

<div class="lab" data-lab="ste"></div>

<div class="lab" data-lab="qad"></div>

<div class="lab" data-lab="fp8"></div>

## Part VII — multimodal & agents

<div class="lab" data-lab="vistok"></div>

<div class="lab" data-lab="passk"></div>
