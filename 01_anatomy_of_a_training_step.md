---
title: "Anatomy of a Training Step"
description: "What forward, loss, backward, step and zero_grad actually do; train vs eval mode; what lives in memory during a step; epochs, steps and gradient accumulation; the validation loop; and a real network to train in your browser."
related:
  - { id: pytorch, why: "nn.Module, autograd and optimizers from first principles." }
  - { id: math, why: "The chain rule and the calculus behind the backward pass." }
  - { id: code, why: "Writing clean training loops and the bugs they usually contain." }
---

[← Back to Contents](./README.md)

# Anatomy of a Training Step

> **The one-sentence version:** A step runs the model forward on a mini-batch while recording what it did, turns the predictions into one number (the loss), replays the recording backwards to get the gradient of that number with respect to every parameter, and lets the optimizer move each parameter a little against its gradient.

Chapter 0 ran the loop. This chapter slows it down to one iteration and looks at what each line does to the tensors in memory, because almost every training bug — silent or loud — lives in one of these lines. At the end there is a real network to train in your browser, with the knobs exposed.

## The step, line by line

<figure class="algo" data-fig="step" data-intro="One iteration of the training loop. Step through the lines to see which part of the step is active.">
<figcaption><span class="algo-no">Algorithm 1.1</span><span class="algo-title">One training step (PyTorch semantics)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>model f(·; θ) in train mode, optimizer with state, loss ℓ, mini-batch (x, y)</div>
<ol class="algo-lines">
<li data-s="0" data-note="The data loader hands over a mini-batch, already shuffled, augmented and collated into tensors; it is copied to the GPU (ideally asynchronously from pinned memory — Chapter 10).">x, y ← next(loader); move to device</li>
<li data-s="1" data-note="The forward pass computes predictions. Autograd records every operation on tensors that require gradients and keeps the inputs each operation will need for its backward — these saved activations are most of training's memory.">ŷ ← f(x; θ) <span class="cm">▷ records the graph, saves activations</span></li>
<li data-s="2" data-note="The loss reduces the whole batch to one scalar — usually the mean over examples, so the gradient's scale does not depend on batch size.">L ← mean over batch of ℓ(ŷᵢ, yᵢ)</li>
<li data-s="5" data-note="Gradients accumulate in each parameter's .grad, so the previous step's gradients must be cleared. set_to_none=True frees the memory instead of writing zeros. It can sit anywhere before backward.">θ.grad ← None <span class="kw">for</span> every parameter</li>
<li data-s="3" data-note="Reverse-mode autodiff walks the recorded graph from L back to the parameters, applying the chain rule. The saved activations are consumed and freed as it goes. Cost: about twice the forward pass.">θ.grad ← ∂L/∂θ <span class="cm">▷ backward</span></li>
<li data-s="3" data-note="Optional but common: rescale the whole gradient if its global norm exceeds a threshold, so one bad batch cannot throw the parameters far away (Chapter 14).">clip ‖θ.grad‖ to c</li>
<li data-s="4" data-note="The optimizer turns gradients into an update using its own state (momentum, second moments) and the current learning rate. This is the only line that changes θ.">θ ← θ − η · update(θ.grad, state)</li>
<li data-s="6" data-note="The learning-rate scheduler moves η for the next step (warmup, decay — Chapter 5). Stepping it per batch or per epoch is a frequent source of silent bugs.">η ← schedule(step + 1)</li>
</ol>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

In code, with the parts that are usually left out made explicit:

```python
# no-run
model.train()                                  # dropout on, BatchNorm uses batch statistics
for step, (x, y) in enumerate(loader):
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):   # Chapter 11
        loss = loss_fn(model(x), y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()                           # per optimizer step, not per epoch, for most LLM schedules
```

### Forward: computing and remembering

The forward pass does two things at once. It computes the output, and — because some parameters have `requires_grad=True` — it records a graph of the operations and **saves the tensors each operation's backward will need**: the input to a linear layer (to compute the weight gradient), the output of a ReLU or its mask, the normalised values inside LayerNorm, the attention probabilities. Those saved activations scale with batch size × sequence length × depth, and for most real models they, not the parameters, are what fills the GPU. Chapter 12 counts them; activation checkpointing trades them for recomputation.

`model.train()` and `model.eval()` change what some layers do in the forward pass. Dropout zeroes activations only in train mode. BatchNorm normalises with the current batch's statistics and updates its running averages in train mode, and uses the stored running averages in eval mode. Forgetting `model.eval()` before validation gives noisy, batch-size-dependent metrics; forgetting `model.train()` after it silently disables dropout for the rest of training.

### Loss: one number

The loss collapses the batch to a scalar. Almost every loss in PyTorch defaults to `reduction="mean"`, which divides by the batch size, so the gradient is an *average* over examples and its scale does not change when the batch grows. That is why a learning rate tuned at one batch size is roughly transferable to another, and why the "linear scaling rule" (Chapter 8) talks about raising the learning rate rather than the loss. For token-level language-model losses the mean is over tokens, and how you average over sequences of different lengths matters more than it looks (Chapters 27 and 30).

### Backward: the chain rule, backwards

`loss.backward()` walks the recorded graph from the loss to the leaves, multiplying local derivatives (Chapter 2). Two consequences shape practice. First, the backward pass costs about **twice** the forward pass in FLOPs — each matmul in the forward becomes two in the backward (one for the input gradient, one for the weight gradient) — so a training step is about three forward passes, the origin of the $6N$ FLOPs per token rule (2 forward + 4 backward). Second, gradients are **added** into `.grad`, not assigned. That is a feature: it is how gradient accumulation works.

### Step and zero_grad

`optimizer.step()` is the only line that changes the parameters. Everything the optimizer knows is in `param.grad`, its own state (momentum buffers, Adam's moments) and its hyperparameters (learning rate, betas, weight decay) in `optimizer.param_groups`. `zero_grad(set_to_none=True)` — the default since PyTorch 2.0 — sets `.grad` to `None` rather than filling it with zeros, which saves a memory write and lets the next backward allocate fresh.

## What lives in memory during a step

<div class="stack">
<div class="c1"><b>parameters θ</b><span>the model; read by forward and backward, written by the optimizer</span></div>
<div class="c6"><b>gradients θ.grad</b><span>same size as θ; created by backward, read by the optimizer</span></div>
<div class="c5"><b>optimizer state</b><span>momentum: 1 × θ; Adam: 2 × θ (in FP32) — usually the largest persistent cost</span></div>
<div class="c4"><b>activations</b><span>saved during forward, freed during backward; ∝ batch × sequence × layers × width</span></div>
<div class="c2"><b>temporaries</b><span>workspace for kernels, communication buffers, the allocator's fragmentation</span></div>
</div>

The first three persist across steps ("model states"); activations rise during the forward pass and fall during the backward pass. Peak memory is reached at the start of the backward pass, when every layer's activations are alive and gradients start to appear. That shape is the whole basis of activation checkpointing and of ZeRO.

## Epochs, steps and accumulation

A **step** is one optimizer update. An **epoch** is one pass over the dataset. With $N$ examples and batch $B$ there are $\lceil N/B\rceil$ steps per epoch; LLM pre-training rarely completes even one epoch of its corpus, so it counts tokens and steps instead.

When the batch you want does not fit, **gradient accumulation** runs $k$ smaller micro-batches, calls `backward()` on each (gradients add up in `.grad`), and steps once. To match one big batch exactly, each micro-batch's mean loss is divided by $k$:

```python
import torch
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4))
x, y = torch.randn(32, 16), torch.randint(0, 4, (32,))
loss_fn = torch.nn.CrossEntropyLoss()

# one batch of 32
model.zero_grad()
loss_fn(model(x), y).backward()
g_full = [p.grad.clone() for p in model.parameters()]

# four micro-batches of 8, loss divided by 4
model.zero_grad()
for i in range(4):
    sl = slice(8 * i, 8 * i + 8)
    (loss_fn(model(x[sl]), y[sl]) / 4).backward()
g_acc = [p.grad for p in model.parameters()]

print("max |difference|:", max((a - b).abs().max().item() for a, b in zip(g_full, g_acc)))

# forgetting the division gives a gradient 4x too large
model.zero_grad()
for i in range(4):
    sl = slice(8 * i, 8 * i + 8)
    loss_fn(model(x[sl]), y[sl]).backward()
print("ratio without /4:", round((model[0].weight.grad.norm() / g_full[0].norm()).item(), 3))
```

```text
max |difference|: 2.2351741790771484e-08
ratio without /4: 4.0
```

The match is exact up to floating-point rounding — for this model. Two things break it in general: **BatchNorm**, whose statistics are computed per micro-batch (so accumulation is not the same as a bigger batch), and **token-level losses with padding**, where dividing each micro-batch's mean by $k$ weights short and long micro-batches differently (normalise by the total token count across all micro-batches instead — Chapter 27).

## The validation loop

```python
# no-run
@torch.inference_mode()                 # no graph, no saved activations, faster than no_grad
def evaluate(model, loader):
    model.eval()                        # dropout off, BatchNorm uses running stats
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        total += loss_fn(model(x), y).item() * len(y)   # weight by batch size: the last batch may be short
        n += len(y)
    model.train()
    return total / n
```

Evaluate on data the optimizer never sees, often enough to catch overfitting and divergence, but not so often that it costs a noticeable share of training time. Weight by batch size (or token count) when averaging, because the last batch is usually smaller — an easy way to report a validation loss that moves when only the batch size changed.

## Train one yourself

The lab below is a real network — two hidden layers of tanh units, a sigmoid output, binary cross-entropy — with forward, backward and three optimizers written by hand in JavaScript (and checked against numerical gradients by this site's test suite). Each frame runs four steps on random mini-batches.

<div class="lab" data-lab="playground"></div>

Things to try, and what they teach:

- **SGD with learning rate above ~1**: the loss jumps and turns to NaN — the learning rate is past the stability edge for this curvature (Chapter 4). Adam tolerates a wider range because it normalises step sizes per parameter.
- **Batch 1**: each step's gradient is one example's; the loss curve is noisy but the model still learns. Batch 240 (the whole dataset) is smooth but takes as many steps — each step simply costs more (Chapter 8).
- **Width 2 on the spiral**: the model cannot represent the boundary however long it trains — underfitting caused by capacity, not optimisation.
- **Clipping off, large learning rate**: watch the gradient norm spike before the loss does. Gradient-norm curves are often the earliest warning of trouble (Chapter 14).

## Key Takeaways

- A step is forward (compute and save activations), loss (one scalar, usually a mean), backward (≈ 2× forward cost, gradients add into `.grad`), optimizer step (the only line that changes θ), and clearing gradients.
- `model.train()`/`model.eval()` change dropout and BatchNorm; mixing them up is a classic silent bug.
- Peak memory occurs at the start of the backward pass, when all activations are alive — the target of checkpointing and sharding.
- Gradient accumulation reproduces a larger batch by summing micro-batch gradients with the loss divided by the number of micro-batches — except with BatchNorm or unnormalised token counts.
- Validate in eval mode under `inference_mode`, weighting by batch or token count.

## Check Yourself

<details class="check"><summary>Why is one training step roughly three times the FLOPs of a forward pass?</summary><p>Each matrix multiply in the forward pass becomes two in the backward: one to propagate the gradient to the layer's input and one to compute the gradient for its weight. Forward (1) + backward (2) = 3, which is where 6N FLOPs per token (2N forward + 4N backward) comes from.</p></details>

<details class="check"><summary>You accumulate gradients over 4 micro-batches but forget to divide the loss by 4. What happens, and which optimizer hides it?</summary><p>The gradient is 4× too large, equivalent to a 4× larger learning rate for SGD (often enough to diverge). Adam largely hides it, because its update divides the first moment by the square root of the second, so a constant rescaling of the gradient cancels (apart from ε).</p></details>

<details class="check"><summary>Where in the step is GPU memory highest, and why?</summary><p>At the start of the backward pass: all saved activations from the forward pass are still alive and gradient buffers begin to be allocated. Activations are freed layer by layer as the backward pass consumes them.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Learning representations by back-propagating errors | Rumelhart, Hinton & Williams, 1986 | [Nature](https://www.nature.com/articles/323533a0) | Backpropagation |
| PyTorch: An Imperative Style, High-Performance Deep Learning Library | Paszke et al., 2019 | [arXiv:1912.01703](https://arxiv.org/abs/1912.01703) | Eager execution and autograd design |
| torch.optim.Optimizer.zero_grad | PyTorch docs | [docs](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html) | `set_to_none` semantics |
| Autograd mechanics | PyTorch docs | [docs](https://docs.pytorch.org/docs/stable/notes/autograd.html) | Saved tensors, gradient accumulation, inference mode |
| Scaling Laws for Neural Language Models | Kaplan et al., 2020 | [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | Forward + backward ≈ 6N FLOPs per token |
| Batch Normalization | Ioffe & Szegedy, 2015 | [arXiv:1502.03167](https://arxiv.org/abs/1502.03167) | Train vs eval behaviour of BatchNorm |

---

**Next:** [Chapter 2 — Backpropagation & Autograd](02_backpropagation_and_autograd.md) — how `loss.backward()` actually computes every gradient.

[← Back to Contents](./README.md)
