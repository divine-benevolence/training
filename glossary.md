---
title: "Glossary"
description: "Short, self-contained definitions of the terms used in the book — from activation checkpointing, all-reduce and AdamW to WSD schedules, ZeRO and z-loss — each linked to the chapter that explains it."
wide: true
---

# Glossary

> **The one-sentence version:** {{ site.data.glossary | size }} terms in one or two sentences each, with a link to the chapter where the idea is built up properly; press <kbd>/</kbd> anywhere to search them together with chapters, techniques, recipes and labs.

{%- assign terms = site.data.glossary | sort_natural: "t" -%}
{%- assign groups = terms | group_by_exp: "g", "g.t | slice: 0 | upcase" %}

<nav class="rb-toc gl-toc" aria-label="Jump to letter">
{%- for grp in groups -%}
{%- if grp.name < "A" -%}{%- assign L = "0–9" -%}{%- assign A = "num" -%}{%- else -%}{%- assign L = grp.name -%}{%- assign A = grp.name | downcase -%}{%- endif -%}
<a href="#gl-{{ A }}">{{ L }}</a>
{%- endfor -%}
</nav>

<div class="gloss">
{%- for grp in groups -%}
{%- if grp.name < "A" -%}{%- assign L = "0–9" -%}{%- assign A = "num" -%}{%- else -%}{%- assign L = grp.name -%}{%- assign A = grp.name | downcase -%}{%- endif -%}
<section class="gl-sec" id="gl-{{ A }}" aria-label="{{ L }}"><h2 class="gl-L">{{ L }}</h2>
<dl>
{%- for g in grp.items -%}
{%- assign cu = "/" | append: g.ch -%}{%- assign c = site.navigation | where: "url", cu | first -%}
<div class="gl" id="g-{{ g.id }}"><dt>{{ g.t }}</dt><dd>{{ g.d }} <a class="gl-ch" href="{{ g.ch }}.html">Ch {{ g.ch | slice: 0, 2 }}{% if c %} · {{ c.title }}{% endif %} →</a></dd></div>
{%- endfor -%}
</dl>
</section>
{%- endfor -%}
</div>
