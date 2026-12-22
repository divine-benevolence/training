---
title: "The Whole Run on One Page"
description: "A training run from end to end before the details: the five-line loop, the knobs that matter, how the same loop scales from one GPU to thousands, the stages an LLM goes through, and a map of where each question is answered in this book."
related:
  - { id: pytorch, why: "The PyTorch basics — tensors, modules, autograd — this book assumes." }
  - { id: lm, why: "The models themselves: architectures, data and evaluation for LLMs." }
  - { id: math, why: "Gradients, expectations and the linear algebra underneath every chapter." }
---

[← Back to Contents](./README.md)

# The Whole Run on One Page

> **The one-sentence version:** Training is a loop — take a batch, compute a loss, differentiate it, nudge every parameter downhill — repeated millions of times; everything else in this book is about making that loop converge (Part I), run fast on one GPU (Part II), spread across many (Part III), produce a useful language model (Part IV), and survive deployment in fewer bits (Part V).

Every model in production — a ResNet classifying parts on a factory line, a 405-billion-parameter language model, a 4-bit model on a phone — was produced by the same loop. The loop is short. What makes training hard is that each of its four lines hides decisions that interact: the batch decides the gradient noise, the loss decides what is learned, the backward pass decides the memory, and the update rule decides whether any of it converges. This chapter runs the loop once, end to end, then names every decision so you know where to look.

## The loop

Here is a complete training run: a small network learning to classify points from two interleaved spirals, on the CPU, in a few seconds. Every training run in this book — up to DeepSeek-V3 on 2,048 GPUs — is this loop with more machinery around it.

```python
import math, torch
torch.manual_seed(0)

# data: two interleaved spirals, 1,000 points
n = 500
t = torch.linspace(0.25, 3.5, n)
a = torch.cat([t * 2.4, t * 2.4 + math.pi])
r = torch.cat([t, t]) / 3.5
X = torch.stack([r * torch.cos(a), r * torch.sin(a)], 1) + 0.02 * torch.randn(2 * n, 2)
y = torch.cat([torch.zeros(n), torch.ones(n)]).long()

model = torch.nn.Sequential(
    torch.nn.Linear(2, 64), torch.nn.Tanh(),
    torch.nn.Linear(64, 64), torch.nn.Tanh(),
    torch.nn.Linear(64, 2))
opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(1, 201):
    perm = torch.randperm(2 * n)                     # shuffle once per epoch
    for i in range(0, 2 * n, 100):                   # mini-batches of 100
        idx = perm[i:i + 100]
        loss = loss_fn(model(X[idx]), y[idx])        # 1. forward + loss
        opt.zero_grad(set_to_none=True)              # 2. clear old gradients
        loss.backward()                              # 3. backward: d loss / d θ
        opt.step()                                   # 4. update θ
    if epoch in (1, 10, 50, 200):
        with torch.no_grad():
            acc = (model(X).argmax(1) == y).float().mean().item()
        print(f"epoch {epoch:3d}  last-batch loss {loss.item():.4f}  accuracy {acc:.3f}")
```

```text
epoch   1  last-batch loss 0.6581  accuracy 0.533
epoch  10  last-batch loss 0.6194  accuracy 0.577
epoch  50  last-batch loss 0.0029  accuracy 1.000
epoch 200  last-batch loss 0.0001  accuracy 1.000
```

Four lines inside the inner loop do all the work. The rest is bookkeeping — and almost every chapter of this book is about one of those four lines under a harder constraint: the batch no longer fits, the gradient no longer fits, the parameters no longer fit, or the loss is not a label but a reward.

<figure class="plate" data-plate="step"><div class="fig"></div><figcaption><span class="fg-no">Plate 0.1</span>One training step. The forward pass stores activations that the backward pass consumes; the optimizer turns gradients into an update; gradients are cleared before the next step. Chapter 1 takes it apart.</figcaption></figure>

<div class="callout note"><span class="ct">The code in this book</span>
<p>Every Python block that is followed by its output runs on an ordinary CPU, most in a few seconds, and the output shown is what it printed when this site was built (Python 3.13, PyTorch 2.15, NumPy 2.5). Run it yourself and the last digits may differ: processors add floating-point numbers in different orders, and a training loop amplifies the difference. The conclusions drawn from each output hold either way. Blocks that need a GPU, several processes or a download are shown without output.</p>
</div>

## The knobs that matter

A training run has dozens of settings. A handful decide most outcomes, and they are worth memorising in order of how often they are the problem:

<div class="mapping">
<div class="m-h"><span>knob</span><span>what it controls</span><span>first move when unsure</span></div>
<div><span>learning rate (and its schedule)</span><span>step size; too high diverges, too low wastes compute</span><span>sweep ×3 apart; warm up, then decay (Ch 5)</span></div>
<div><span>batch size</span><span>gradient noise vs steps; memory</span><span>largest that fits below the critical batch (Ch 8)</span></div>
<div><span>optimizer</span><span>how gradients become updates</span><span>AdamW β=(0.9, 0.95), wd 0.1 for transformers; SGD+momentum for CNNs (Ch 4)</span></div>
<div><span>initialisation and normalisation</span><span>whether signal survives depth</span><span>framework defaults + pre-norm residuals (Ch 6)</span></div>
<div><span>precision</span><span>speed and memory vs numerical range</span><span>BF16 autocast with FP32 master weights (Ch 11)</span></div>
<div><span>data and its order</span><span>what can be learned at all</span><span>shuffle, deduplicate, hold out a clean validation set (Ch 10)</span></div>
<div><span>regularisation</span><span>train/validation gap</span><span>weight decay, augmentation, early stopping (Ch 7)</span></div>
</div>

The learning rate is first for a reason. With everything else fixed, the loss after a fixed budget is a U-shaped function of the learning rate with a narrow bottom; most failed runs are on one of its walls. Part I explains why, and gives the tools — warmup, schedules, clipping, µP transfer — that make the bottom wider and easier to find.

## From one GPU to ten thousand

The loop does not change when it scales; where its tensors live does. Each step up the ladder exists because something stopped fitting or stopped being fast enough:

<div class="flow">
<div class="fn c4"><span class="k">1 GPU</span><b>the loop as written</b>Mixed precision, compile, checkpointing (Part II)</div><span class="fa">→</span>
<div class="fn c1"><span class="k">data parallel</span><b>copy the model</b>Each GPU gets different data; all-reduce the gradients (Ch 16)</div><span class="fa">→</span>
<div class="fn c6"><span class="k">sharded</span><b>split the states</b>ZeRO / FSDP: parameters, gradients and optimizer states sharded (Ch 17)</div><span class="fa">→</span>
<div class="fn c5"><span class="k">model parallel</span><b>split the layers</b>Tensor, pipeline, context and expert parallelism (Ch 18–20)</div><span class="fa">→</span>
<div class="fn c2"><span class="k">N-D</span><b>compose them</b>A device mesh with one axis per kind of parallelism (Ch 21)</div>
</div>

A rule of thumb sets where each step is needed. Mixed-precision Adam needs about 16 bytes per parameter before any activations (Chapter 12), so a 1 B model's training state already takes 16 GB, an 8 B model's 128 GB — more than any single GPU of 2024 — and a 405 B model's 6.5 TB. Data parallelism alone cannot help, because it copies those states to every GPU; sharding them (ZeRO/FSDP) is the first fix, and splitting individual layers across GPUs (tensor parallelism) is the next. Time is the other constraint: training compute is about $6ND$ FLOPs for $N$ parameters and $D$ tokens (Chapter 13), so Llama 3 405B's 15.6 T tokens are about $3.8\times10^{25}$ FLOPs — roughly 3,000 GPU-years at 40 % utilisation of an H100's BF16 peak (Meta reports 30.8 M H100-hours in total), which is why it ran on 16,384 of them.

## Training a language model is several trainings

For an LLM, "training" is a pipeline of different training runs, each with its own data, loss and failure modes. Part IV follows it stage by stage.

<figure class="plate" data-plate="lifecycle"><div class="fig"></div><figcaption><span class="fg-no">Plate 0.2</span>The LLM training lifecycle. Pre-training on trillions of tokens produces a base model; a mid-training phase anneals on high-quality and long-context data; post-training — supervised fine-tuning, preference optimisation and reinforcement learning — shapes behaviour with far less data. Distillation and quantization-aware training prepare smaller and cheaper variants.</figcaption></figure>

<div class="stack">
<div class="c1"><b>pre-training</b><span>next-token prediction on 10–40 T tokens; > 90 % of the compute; the hard systems problem (Ch 24–25)</span></div>
<div class="c2"><b>mid-training</b><span>annealing on curated, math, code and long-context data while the learning rate decays (Ch 26)</span></div>
<div class="c4"><b>supervised fine-tuning</b><span>imitate good responses; loss on the assistant's tokens only (Ch 27), often with LoRA (Ch 28)</span></div>
<div class="c5"><b>preference optimisation</b><span>learn from comparisons: RLHF with PPO, or DPO and its relatives without a reward model (Ch 29)</span></div>
<div class="c6"><b>RL for reasoning</b><span>reward checkable answers — maths, code, tests — with GRPO-family algorithms (Ch 30)</span></div>
<div class="c3"><b>distillation, QAT and QAD</b><span>teach a smaller or lower-precision model to match the big one (Ch 31–34)</span></div>
</div>

## Training for deployment

A model is trained once and run billions of times, so more and more training is spent preparing for inference. Quantization-aware training (QAT, Chapter 32) inserts the deployed rounding into the forward pass and lets the weights adapt to it; quantization-aware distillation (QAD, Chapter 33) uses the full-precision model as a teacher for its own quantized copy, which works even when the original training data and recipe are unavailable. Low-precision training (Chapter 34) goes the other way — it trains in FP8 or FP4 to make training itself cheaper — and sparsity-aware training (Chapter 35) teaches a model to work with half its weights zero. These are the "esoteric" corners of training that matter most for what ships.

## Models that see and act

Two kinds of model now take much of the post-training effort, and Part VII covers both. A vision–language model is usually a language model taught to read image tokens: a pretrained vision encoder and a small projector feed it, and staged training — align the projector, pre-train on interleaved image–text data, fine-tune, then RL — adds sight without losing language (Chapter 40). An agent is a model trained to act in a loop of tool calls and observations: fine-tuned on good trajectories, then trained with multi-turn RL against environments whose end state a program checks, and evaluated over many trials with error bars, because agents and their environments are noisy (Chapter 41).

## Where to look

<div class="cards">
<div class="card c1"><span class="k">my loss is NaN / spiking</span><h4>Debugging (Ch 14)</h4><p>Symptom → cause → fix tables, gradient-norm monitoring, the overfit-one-batch test. Then precision (Ch 11) and stability tricks (Ch 6).</p></div>
<div class="card c4"><span class="k">out of memory</span><h4>Memory (Ch 12)</h4><p>Where every byte goes and the order to apply fixes: micro-batch, checkpointing, 8-bit states, ZeRO/FSDP, then model parallelism.</p></div>
<div class="card c6"><span class="k">too slow</span><h4>Speed (Ch 13)</h4><p>Profiling, MFU, data-loader stalls, torch.compile, overlap of communication and compute.</p></div>
<div class="card c2"><span class="k">which parallelism?</span><h4>Composing (Ch 21)</h4><p>The planner lab and the rules: TP inside a node, PP across, FSDP over the rest, CP for long sequences, EP for MoE.</p></div>
<div class="card c5"><span class="k">fine-tune an LLM</span><h4>SFT → PEFT → DPO → RL</h4><p>Chapters 27–30, with recipes in the Runbook for full SFT, LoRA/QLoRA, DPO and DAPO.</p></div>
<div class="card c3"><span class="k">ship it in 4 bits</span><h4>QAT, QAD, FP4 (Ch 32–34)</h4><p>Fake quantization and the STE, distilling the quantized model from its BF16 self, NVFP4 recipes.</p></div>
</div>

<div class="callout practice"><span class="ct">How to use this book</span>
<p>Read Parts I and II in order if you train models but have never had to debug one. Read Part III when one GPU stops being enough, Part IV before your first LLM fine-tune, and Part VII before training a model to see or to act. Use <a href="runbook.html">the Runbook</a> when planning a run, <a href="techniques.html">the Technique Index</a> to look something up, and press <kbd>/</kbd> anywhere to search.</p>
</div>

## Key Takeaways

- Training is one loop: forward, loss, backward, update. Every technique in this book changes how one of those four lines runs.
- The learning rate (with its schedule) is the most important knob; batch size, optimizer, initialisation and precision follow.
- Scaling from one GPU to thousands happens because training state (≈16 bytes per parameter with Adam) and compute (≈6 FLOPs per parameter per token) stop fitting.
- An LLM is the product of several training runs — pre-training, mid-training, SFT, preference optimisation, RL — each with different data, losses and failure modes.
- Training for deployment (QAT, QAD, FP8/FP4, sparsity) is now a routine part of producing a model.

## Check Yourself

<details class="check"><summary>In the loop above, what happens if you delete <code>opt.zero_grad()</code>?</summary><p>PyTorch accumulates gradients into <code>.grad</code>, so each step would use the sum of all past gradients. The effective step grows every iteration and training soon diverges. (Deliberate accumulation over a few micro-batches before one <code>step()</code> is exactly how gradient accumulation works — Chapter 8.)</p></details>

<details class="check"><summary>Roughly how much memory does training an 8 B-parameter model with mixed-precision AdamW need before activations?</summary><p>About 16 bytes per parameter: 2 (BF16 weights) + 2 (BF16 gradients) + 4 (FP32 master) + 8 (Adam's two FP32 moments) ≈ 128 GB. That exceeds an 80 GB GPU, so the states must be sharded across GPUs (ZeRO/FSDP) or reduced (8-bit optimizers, LoRA).</p></details>

<details class="check"><summary>Why is "training an LLM" not one training run?</summary><p>Pre-training learns from raw text with next-token prediction; post-training changes behaviour with very different data and objectives — imitation (SFT), comparisons (DPO/RLHF), checkable rewards (RL), a teacher (distillation, QAD). Each stage has its own learning rates, data sizes and failure modes.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Learning representations by back-propagating errors | Rumelhart, Hinton & Williams, 1986 | [Nature](https://www.nature.com/articles/323533a0) | The training loop's backward pass |
| Decoupled Weight Decay Regularization (AdamW) | Loshchilov & Hutter, 2019 | [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) | The optimizer in the example |
| ZeRO: Memory Optimizations Toward Training Trillion Parameter Models | Rajbhandari et al., 2020 | [arXiv:1910.02054](https://arxiv.org/abs/1910.02054) | 16 bytes per parameter for mixed-precision Adam |
| Scaling Laws for Neural Language Models | Kaplan et al., 2020 | [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | ≈ 6N FLOPs per training token |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | 405 B, 15.6 T tokens, 16,384 H100s |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | A frontier MoE run on 2,048 GPUs |
| PyTorch documentation: torch.optim | PyTorch | [docs](https://docs.pytorch.org/docs/stable/optim.html) | The loop's API |

---

**Next:** [Chapter 1 — Anatomy of a Training Step](01_anatomy_of_a_training_step.md) — what each of the four lines really does, and the playground to try it.

[← Back to Contents](./README.md)
