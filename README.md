---
title: "Home"
description: "How neural networks are actually trained, from one GPU to thousands: the loop, optimizers and schedules, a CNN end to end, mixed precision, memory and speed, DDP, FSDP, tensor, pipeline, context and expert parallelism, the LLM lifecycle from pre-training to RL, training for deployment — QAT, QAD, FP8/FP4 — and training and evaluating multimodal models and agents. Edition of December 2026."
website: https://divine-benevolence.github.io/training/
---

# Training 101 — How Networks Learn

<div class="home-hero">
<div class="hh-left">
<div class="hh-kicker">A field guide to training · <b>edition of December 2026</b></div>
<h1 class="hh-title">How networks <span class="hl">learn</span><br><span class="thin">— from one GPU to ten thousand</span></h1>
<p class="hh-dek">The training loop taken apart and put back together: what one step does, why the optimizer and schedule matter, a CNN trained end to end, every way to spread a model across GPUs, the whole LLM lifecycle from pre-training to RL, how models are trained to survive 8-bit and 4-bit deployment, and how multimodal models and agents are trained and evaluated.</p>
<div class="hh-cta"><a class="primary" href="big_picture.html">See the big picture →</a><a href="00_the_whole_run.html">Start at step 00</a><a href="runbook.html">Open the Runbook</a><a href="labs.html">The Lab Bench</a></div>
<div class="hh-stats">
<div class="hh-stat"><b>42</b><span>chapters</span></div>
<div class="hh-stat"><b>{{ site.data.techniques | size }}</b><span>techniques</span></div>
<div class="hh-stat"><b>{{ site.data.labs | size }}</b><span>live labs</span></div>
<div class="hh-stat"><b>{{ site.data.recipes | size }}</b><span>recipes</span></div>
</div>
</div>
<div class="hero-race" id="heroRace">
<div class="hr-top"><span>live · <b>optimizer race</b> on a loss surface</span><span id="hrStep">step 0</span></div>
<div class="hr-stage"><canvas id="hrCanvas" aria-label="Seven optimizers descending a two-dimensional loss surface" role="img"></canvas></div>
<div class="hr-ctl" id="hrCtl"></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="three-ways-in">Three ways in</h2><p>read it in order, plan a run, or look something up</p></div>
<div class="ways">
<a class="way" href="00_the_whole_run.html"><span class="wk">learn</span><b>Read it as a course</b><span>Forty-two chapters in seven parts, each with algorithm plates you can step through, labs you can drive, executed code and a self-check. The course itself is drawn as a training run below — the dots fill as you read.</span><span class="wgo">Begin with the whole run on one page →</span></a>
<a class="way" href="runbook.html"><span class="wk">plan</span><b>Plan a training run</b><span>Recipes with the hyperparameters real runs used, from CIFAR-10 to Llama 3 405B and DeepSeek-V3, plus the memory calculator, the parallelism planner and the compute-optimal planner.</span><span class="wgo">Open the Runbook →</span></a>
<a class="way" href="techniques.html"><span class="wk">look up</span><b>Find a technique</b><span>{{ site.data.techniques | size }} techniques — optimizers, schedules, precision, parallelism, post-training, QAT and QAD — each with what it does, when to use it, what it costs and its primary source. Press <kbd>/</kbd> to search everything.</span><span class="wgo">Browse the index →</span></a>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-course-as-a-run">The course as a training run</h2><p>warmup through the loop · plateau across one GPU and many · cosine decay into LLMs and deployment</p></div>
<div class="course"><div id="courseCurve"></div><div class="course-tip" id="courseTip">Hover a point to see its chapter; filled points are chapters you have read.</div></div>
<script>window.TR_PARTS = [
  { first: "/00_the_whole_run", last: "/00_the_whole_run", label: "0" },
  { first: "/01_anatomy_of_a_training_step", last: "/08_batch_size_and_gradient_noise", label: "I · the loop" },
  { first: "/09_cnn_end_to_end", last: "/14_debugging_training", label: "II · one GPU" },
  { first: "/15_collective_communication", last: "/22_checkpointing_and_fault_tolerance", label: "III · many GPUs" },
  { first: "/23_llm_training_lifecycle", last: "/31_distillation_for_llms", label: "IV · LLMs" },
  { first: "/32_quantization_aware_training", last: "/35_sparsity_and_pruning_aware_training", label: "V · deploy" },
  { first: "/36_hyperparameters_and_reproducibility", last: "/39_frontier", label: "VI · beyond" },
  { first: "/40_multimodal_training", last: "/41_agentic_training", label: "VII" }
];</script>
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-chapters">The chapters</h2><p>four bars per chapter fill as you read · reset from the run log or the appearance menu</p></div>
<div class="curr">
{%- assign open = false -%}
{%- for item in site.navigation -%}
{%- if item.url == "" -%}
{%- if open %}</ol></div>{% endif -%}{%- assign open = true %}
<div class="cpart"><div class="cpart-h">{% if item.title contains " · " %}<b>{{ item.title | split: " · " | first }}</b><span>{{ item.title | split: " · " | last }}</span>{% else %}<b>+</b><span>{{ item.title }}</span>{% endif %}</div><ol>
{%- elsif item.url != "/" -%}
<li><a href="{{ item.url | relative_url }}.html" data-path="{{ item.url }}"><span class="rl-n">{{ item.n }}</span><span>{{ item.title }}</span>{% if item.ch %}<span class="rl-meter" aria-hidden="true"><i></i><i></i><i></i><i></i></span>{% endif %}</a></li>
{%- endif -%}
{%- endfor %}
</ol></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="what-changed">What changed in 2025–26</h2><p>the shifts this edition is built around</p></div>
<div class="cards trio">
<div class="card c1"><span class="k">optimizers</span><h4>Muon left the speed-runs</h4><p>Orthogonalised updates for hidden matrices, first a nanoGPT speed-run trick, trained Moonlight and then the 1-trillion-parameter Kimi K2 (with QK-Clip) — the first serious challenger to AdamW for LLMs. <a href="04_optimizers.html">Ch 4</a></p></div>
<div class="card c6"><span class="k">schedules</span><h4>Warmup–stable–decay</h4><p>A constant learning rate with a short cooldown matches cosine and lets one run serve many token budgets; DeepSeek-V3, Llama 3’s annealing and Nemotron 3 all decay late. <a href="05_learning_rate_schedules.html">Ch 5</a></p></div>
<div class="card c5"><span class="k">precision</span><h4>FP8 is standard; FP4 has started</h4><p>DeepSeek-V3 trained in FP8 with fine-grained scaling, Blackwell made MXFP8 native, and NVIDIA pre-trained Nemotron 3 with NVFP4 linear layers. <a href="34_low_precision_training.html">Ch 34</a></p></div>
<div class="card c2"><span class="k">post-training</span><h4>RL became a training stage</h4><p>Reinforcement learning with verifiable rewards — GRPO, then DAPO, Dr. GRPO and GSPO — turned base models into reasoning models; post-training compute is now a real share of the total. <a href="30_rl_for_reasoning.html">Ch 30</a></p></div>
<div class="card c3"><span class="k">deployment</span><h4>Distil the quantized model</h4><p>Quantization-aware distillation — KL to the frozen BF16 teacher — recovers NVFP4 models after SFT and RL, where task-loss QAT struggles. <a href="33_quantization_aware_distillation.html">Ch 33</a></p></div>
<div class="card c4"><span class="k">systems</span><h4>N-D parallelism in a few lines</h4><p>FSDP2, DTensor and device meshes made 4-D and 5-D parallel training composable in plain PyTorch (torchtitan); DualPipe and zero-bubble schedules hid pipeline bubbles and MoE all-to-alls. <a href="21_composing_parallelism.html">Ch 21</a></p></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="for-agents">For agents</h2><p>everything here is also machine-readable</p></div>
<div class="agentbox">
<div>
<p>An agent helping someone plan or debug a training run can read <a href="llms.txt">llms.txt</a> for the map of this book and a planning procedure, and <a href="assets/data/techniques.json">techniques.json</a> for every technique (mechanism, when, cost, scale, maturity, tools, primary source), every recipe (hyperparameters, marked as <em>reported</em> by a source or a <em>starting point</em>) and every lab.</p>
<p>Numbers in the chapters come from executed code or a cited source with a date. Where a figure is a rule of thumb, the text says so.</p>
</div>
<div>
<dl class="spec"><dt>map</dt><dd><a href="llms.txt">/llms.txt</a></dd><dt>data</dt><dd><a href="assets/data/techniques.json">/assets/data/techniques.json</a></dd><dt>search</dt><dd><a href="assets/data/search.json">/assets/data/search.json</a></dd><dt>source</dt><dd><a href="{{ site.repo }}">{{ site.repo | remove: "https://" }}</a></dd></dl>
</div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="companions">Companion guides</h2><p>the same author on the neighbouring subjects</p></div>
<div class="rel-grid home">
{%- assign hs = "lm,q,mo,chips,pytorch,inference" | split: "," -%}
{%- for id in hs -%}{%- assign g = site.data.related[id] %}
<a class="rel-card" href="{{ g.url }}" rel="noopener"><span class="rel-k">guide</span><span class="rel-n">{{ g.name }}</span><span class="rel-d">{{ g.about }}</span><span class="rel-u">{{ g.url | remove: "https://" }} ↗</span></a>
{%- endfor %}
</div>
</div>
