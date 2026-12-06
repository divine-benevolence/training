---
title: "Technique Index"
description: "Every training technique in the book on one page — optimizers, schedules, stability, regularization, data, precision, memory, parallelism, LLM training, post-training and RL, QAT, QAD, low-precision and sparse training — filterable by family and searchable by name, tool or idea, each linked to its chapter and primary source."
wide: true
---

# Technique Index

> **The one-sentence version:** {{ site.data.techniques | size }} techniques, each a card in its chapter with what it does, when to reach for it, what it costs, where it is implemented and its primary source; filter by family or type a name, a tool or an idea.

Each tile opens the full card in its chapter. Maturity: **production** — standard in released models and mainstream frameworks; **emerging** — used in some major runs, still being refined; **research** — published and reproducible, not yet common practice. The same data is available as [techniques.json](assets/data/techniques.json) for agents.

<div class="tix-ctl" id="tixCtl">
<input type="search" id="tixQ" placeholder="Filter: fsdp, nvfp4, distill…" aria-label="Filter techniques">
<button class="tix-chip" type="button" data-fam="" aria-pressed="true"><i></i>all</button>
{%- for f in site.data.families -%}
<button class="tix-chip {{ f.k }}" type="button" data-fam="{{ f.id }}" aria-pressed="false"><i></i>{{ f.name }}</button>
{%- endfor -%}
<span class="tix-count" id="tixCount" aria-live="polite"></span>
</div>

<div class="tix-grid" id="tixGrid">
{%- for t in site.data.techniques -%}
{%- assign f = site.data.families | where: "id", t.fam | first -%}
{%- capture mat -%}{%- if t.mat == 3 -%}production{%- elsif t.mat == 2 -%}emerging{%- else -%}research{%- endif -%}{%- endcapture -%}
{%- capture q -%}{{ t.name }} {{ t.id }} {{ t.sym }} {{ t.what }} {{ t.when }} {{ t.tools | join: " " }} {{ f.name }} {{ mat }} {{ t.scale }}{%- endcapture -%}
<a class="tix {{ f.k }}" id="t-{{ t.id }}" href="{{ t.ch }}.html#t-{{ t.id }}" data-fam="{{ t.fam }}" data-q="{{ q | downcase | escape }}"><span class="tx-top"><span class="tx-fam">{{ f.name }}</span><span class="tx-y">{{ t.year }}</span></span><b>{{ t.name }}</b><span>{{ t.what }}</span><span class="tx-meta"><span>ch {{ t.ch | slice: 0, 2 }}</span><span>{{ t.scale }}</span><span>{{ mat }}</span></span></a>
{%- endfor -%}
</div>
