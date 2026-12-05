---
title: "Backpropagation & Autograd"
description: "How loss.backward() computes every gradient: the chain rule on a computation graph, why reverse mode, the matrix-calculus of a linear layer done by hand and checked against autograd, saved tensors and in-place errors, custom autograd functions, gradient checking, and per-sample gradients with torch.func."
related:
  - { id: pytorch, why: "Tensors, autograd and nn.Module in depth." }
  - { id: math, why: "Derivatives, the chain rule and Jacobians." }
  - { id: lm-cuda, why: "How backward kernels are written and fused on the GPU." }
---

[← Back to Contents](./README.md)

# Backpropagation & Autograd

> **The one-sentence version:** Backpropagation is the chain rule applied from the loss backwards through a recorded graph of operations; because the loss is a single number, one backward pass — costing about twice the forward — yields the gradient for every parameter at once.

Every optimizer, every parallelism scheme and every memory trick in this book manipulates the gradient that autograd produces. Knowing how it is produced explains three practical facts: why training needs so much more memory than inference (saved activations), why the backward pass costs twice the forward (two matmuls per matmul), and why some operations — rounding, argmax, sampling — need special treatment before they can be trained through.

## The chain rule on a graph

A network is a composition of simple functions. For a scalar loss $L$ computed through intermediate values $z_1 \to z_2 \to \dots \to z_k \to L$, the chain rule says

$$\frac{\partial L}{\partial z_1} = \frac{\partial L}{\partial z_k}\,\frac{\partial z_k}{\partial z_{k-1}}\cdots\frac{\partial z_2}{\partial z_1}.$$

The product can be evaluated in either order. **Forward mode** starts at the input and multiplies towards the output; it gives the derivative of *every output* with respect to *one input* per pass. **Reverse mode** starts at the output and multiplies backwards; it gives the derivative of *one output* with respect to *every input* per pass. Training has one output (the loss) and up to trillions of inputs (the parameters), so reverse mode wins by a factor of the parameter count. That is backpropagation.

The price of reverse mode is memory: multiplying backwards needs each local Jacobian evaluated at the forward pass's values, so the forward pass must **save** the inputs to every operation until the backward pass reaches it.

<figure class="algo" data-intro="Reverse-mode automatic differentiation over a recorded graph. This is what loss.backward() runs.">
<figcaption><span class="algo-no">Algorithm 2.1</span><span class="algo-title">Reverse-mode autodiff</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>graph of ops recorded during forward, each with saved inputs; scalar output L</div>
<ol class="algo-lines">
<li data-note="Seed the backward pass: the derivative of L with respect to itself is 1. (For a non-scalar output you must pass this 'grad_output' yourself.)">ḡ[L] ← 1</li>
<li data-note="Visit operations in reverse topological order, so each node's output gradient is complete before it is used."><span class="kw">for</span> op <span class="kw">in</span> reverse_topological(graph):</li>
<li class="i1" data-note="Each op implements a vector–Jacobian product: given ∂L/∂output, return ∂L/∂input for each input, using the tensors it saved in the forward pass. No Jacobian matrix is ever formed.">ḡ_in ← op.vjp(ḡ[op.out], op.saved)</li>
<li class="i1" data-note="A value used by several ops receives several contributions; they add. This is why .grad accumulates."><span class="kw">for</span> each input u: ḡ[u] += ḡ_in[u]</li>
<li class="i1" data-note="Saved tensors are no longer needed once the op's backward has run, so they are freed here — activation memory falls during the backward pass.">free op.saved</li>
<li data-note="Leaves that require gradients (the parameters) receive their accumulated gradient in .grad.">θ.grad += ḡ[θ] <span class="kw">for</span> every leaf θ</li>
</ol>
</div>
<div class="algo-note"></div>
</div>
</figure>

{% include tech.html id="autograd" %}

## A linear layer by hand

The workhorse of every network is $Y = XW + b$ with $X \in \mathbb{R}^{B\times d_{in}}$, $W \in \mathbb{R}^{d_{in}\times d_{out}}$. Given the upstream gradient $G = \partial L/\partial Y$ (same shape as $Y$), the three gradients are:

<div class="eq">

$$\frac{\partial L}{\partial X} = G\,W^{\top},\qquad \frac{\partial L}{\partial W} = X^{\top} G,\qquad \frac{\partial L}{\partial b} = \textstyle\sum_{\text{batch}} G.$$

<div class="eq-terms"><span><b>G W⊤</b> passes the gradient to the previous layer — one matmul</span><span><b>X⊤ G</b> the weight gradient — a second matmul, needing the saved input X</span><span><b>Σ G</b> bias gradient sums over the batch</span></div>
</div>

Two matmuls of the same size as the forward one: that is the "backward ≈ 2× forward" rule, and the reason $X$ must be saved. Here is a two-layer network differentiated by hand and checked against autograd:

```python
import torch
torch.manual_seed(0)
B, d, h, k = 8, 5, 16, 3
X = torch.randn(B, d, dtype=torch.float64)
y = torch.randint(0, k, (B,))
W1 = torch.randn(d, h, dtype=torch.float64, requires_grad=True)
W2 = torch.randn(h, k, dtype=torch.float64, requires_grad=True)

# forward, keeping what the backward needs
Z1 = X @ W1                  # save X
A1 = torch.relu(Z1)          # save the mask Z1 > 0
Z2 = A1 @ W2                 # save A1
loss = torch.nn.functional.cross_entropy(Z2, y)
loss.backward()

# backward by hand
with torch.no_grad():
    P = torch.softmax(Z2, 1)
    G2 = (P - torch.nn.functional.one_hot(y, k)) / B   # dL/dZ2 for mean cross-entropy
    dW2 = A1.T @ G2                                      # X^T G
    G1 = (G2 @ W2.T) * (Z1 > 0)                          # G W^T, then the ReLU mask
    dW1 = X.T @ G1

print("dW2 matches autograd:", torch.allclose(dW2, W2.grad))
print("dW1 matches autograd:", torch.allclose(dW1, W1.grad))
print("max abs error:", max((dW1 - W1.grad).abs().max().item(), (dW2 - W2.grad).abs().max().item()))
```

```text
dW2 matches autograd: True
dW1 matches autograd: True
max abs error: 5.551115123125783e-17
```

The softmax-plus-cross-entropy gradient $(P - Y_{\text{onehot}})/B$ is worth remembering: it is bounded, cheap and numerically stable, which is why frameworks fuse the two into one operation and why you should never compute `log(softmax(z))` in two steps.

## What autograd records

Every tensor produced by an operation on a tensor that requires gradients carries a `grad_fn` — the node that knows how to run that operation's backward. Parameters are **leaves**: created by you, `requires_grad=True`, no `grad_fn`, and the only tensors whose `.grad` is filled by default.

```python
import torch
w = torch.tensor([2.0, -1.0], requires_grad=True)
x = torch.tensor([3.0, 4.0])
y = (w * x).sum()
print(type(y.grad_fn).__name__, "->", [type(f).__name__ for f, _ in y.grad_fn.next_functions])
print("saved by mul:", [t.tolist() for t in (y.grad_fn.next_functions[0][0]._saved_other,)])
y.backward()
print("w.grad =", w.grad.tolist(), "(= x)")

# in-place modification of a saved tensor is caught by the version counter
a = torch.tensor([1.0, 2.0], requires_grad=True)
b = a.sigmoid()            # sigmoid saves its *output* for the backward
b.mul_(2)                  # ... which we now overwrite in place
try:
    b.sum().backward()
except RuntimeError as e:
    print("RuntimeError:", str(e).split(";")[0][:90])
```

```text
SumBackward0 -> ['MulBackward0']
saved by mul: [[3.0, 4.0]]
w.grad = [3.0, 4.0] (= x)
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace opera
```

The in-place error is autograd protecting you: each tensor has a version counter, and backward checks that every saved tensor still has the version it had when it was saved. The fix is to make the operation out-of-place (`b = b * 2`) or to restructure so the overwritten tensor is not one that backward needs.

<div class="mapping">
<div class="m-h"><span>tool</span><span>what it does</span><span>use it for</span></div>
<div><span><code>torch.no_grad()</code></span><span>stop recording; outputs do not require grad</span><span>parameter updates by hand, EMA weights, logging</span></div>
<div><span><code>torch.inference_mode()</code></span><span>like no_grad, and skips version tracking</span><span>evaluation and serving (faster)</span></div>
<div><span><code>t.detach()</code></span><span>same storage, cut from the graph</span><span>targets that must not receive gradient (teacher logits, value baselines, EMA targets)</span></div>
<div><span><code>retain_graph=True</code></span><span>keep saved tensors after backward</span><span>a second backward through the same graph (rarely needed; costs memory)</span></div>
<div><span><code>register_hook</code></span><span>call a function on a gradient as it is computed</span><span>gradient inspection, clipping per tensor, overlapping communication (DDP does this)</span></div>
</div>

## Non-differentiable operations

Rounding, `argmax`, sampling and comparisons have zero or undefined derivatives, so gradients cannot flow through them. Training through them requires a **surrogate gradient** — a backward that is not the true derivative but points in a useful direction. The most important surrogate in this book is the **straight-through estimator** (STE) used by quantization-aware training (Chapter 32): use `round` in the forward pass, pretend it was the identity in the backward pass. A custom `autograd.Function` makes that explicit:

```python
import torch

class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)            # what the forward pass computes

    @staticmethod
    def backward(ctx, g):
        return g                          # what the backward pass pretends: d round(x)/dx = 1

x = torch.tensor([0.2, 0.7, 1.4, 2.6], requires_grad=True)
torch.round(x).sum().backward()
print("true gradient of round:", x.grad.tolist())
x.grad = None
RoundSTE.apply(x).sum().backward()
print("straight-through:      ", x.grad.tolist())

# the same trick written without a Function: forward value of round, gradient of identity
x.grad = None
(x + (torch.round(x) - x).detach()).sum().backward()
print("detach trick:          ", x.grad.tolist())
```

```text
true gradient of round: [0.0, 0.0, 0.0, 0.0]
straight-through:       [1.0, 1.0, 1.0, 1.0]
detach trick:           [1.0, 1.0, 1.0, 1.0]
```

The `x + (f(x) − x).detach()` idiom appears all over training code: Gumbel-softmax with hard samples, vector quantisation (VQ-VAE), fake quantization. Its forward value is `f(x)`; its gradient is the identity.

## Checking gradients

When you write a backward by hand — a custom kernel, a fused op, a custom `Function` — check it against finite differences in double precision before trusting it:

```python
import torch

class MySoftplus(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.log1p(torch.exp(x))
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * torch.sigmoid(x)       # d/dx log(1 + e^x) = sigmoid(x)

class BuggySoftplus(MySoftplus):
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * torch.sigmoid(2 * x)   # wrong

x = torch.randn(6, dtype=torch.float64, requires_grad=True)
print("correct:", torch.autograd.gradcheck(MySoftplus.apply, (x,)))
try:
    torch.autograd.gradcheck(BuggySoftplus.apply, (x,))
except Exception as e:
    print("buggy:", type(e).__name__, "—", str(e).splitlines()[0])
```

```text
correct: True
buggy: GradcheckError — Jacobian mismatch for output 0 with respect to input 0,
```

Use float64: in float32, finite-difference error swamps real bugs. The same check works at the network level — the playground in Chapter 1 is tested this way.

## Beyond `.backward()`: torch.func

`loss.backward()` returns the gradient of the *mean* loss. Some methods need more: **per-example gradients** for differentially private SGD (clip each example's gradient before averaging) or for data attribution, **Jacobian–vector products** for second-order methods, **Hessian-vector products** for curvature estimates. `torch.func` composes `grad`, `vmap`, `jvp` and `jacrev` functionally:

```python
import torch
from torch.func import functional_call, grad, vmap
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
params = {k: v.detach() for k, v in model.named_parameters()}
X, y = torch.randn(5, 4), torch.randn(5, 1)

def loss_one(p, x, t):                      # loss for a single example
    out = functional_call(model, p, (x.unsqueeze(0),))
    return ((out - t) ** 2).mean()

per_example = vmap(grad(loss_one), in_dims=(None, 0, 0))(params, X, y)
norms = torch.stack([g.flatten(1).norm(dim=1) for g in per_example.values()]).norm(dim=0)
print("per-example gradient norms:", [round(v, 3) for v in norms.tolist()])

# the mean of per-example gradients equals the ordinary batch gradient
model.zero_grad(); ((model(X) - y) ** 2).mean().backward()
g_batch = model[0].weight.grad
print("mean of per-example == batch gradient:", torch.allclose(per_example["0.weight"].mean(0), g_batch, atol=1e-6))
```

```text
per-example gradient norms: [1.06, 2.711, 1.436, 1.309, 4.913]
mean of per-example == batch gradient: True
```

The spread of those per-example norms — here almost a factor of five between examples of the same batch — is the gradient noise that Chapter 8 turns into a rule for choosing the batch size.

## Memory is the price of reverse mode

Everything saved for the backward pass sits in memory from the moment the forward pass creates it until the backward pass consumes it. For a transformer layer that is roughly $34\,sbh$ bytes in 16-bit precision with FlashAttention (Chapter 12) — for a 4,096-token sequence at width 4,096 that is about 570 MB *per layer per sequence*. Three families of tricks reduce it, all of them visible in this algorithm: save less (activation checkpointing recomputes instead of saving), save smaller (store activations in FP8, or recompute cheap elementwise ops), or save elsewhere (CPU offload). Chapter 12 does the accounting.

## Key Takeaways

- Reverse-mode autodiff computes the gradient of one scalar with respect to all parameters in one pass, at about twice the forward cost; that asymmetry is why training uses it.
- Each op implements a vector–Jacobian product using tensors it saved in the forward pass. Saved tensors are training's dominant memory cost.
- A linear layer's backward is two matmuls: $GW^\top$ (to the input) and $X^\top G$ (to the weight). Softmax + cross-entropy has the clean gradient $P - Y$.
- In-place errors come from overwriting a saved tensor; `no_grad`, `inference_mode`, `detach` and hooks control what is recorded.
- Non-differentiable steps (rounding, argmax) need surrogate gradients such as the straight-through estimator — the basis of QAT.
- Check hand-written backwards with `gradcheck` in float64; use `torch.func` for per-example gradients, JVPs and Hessian-vector products.

## Check Yourself

<details class="check"><summary>Why does training use reverse mode rather than forward mode?</summary><p>Forward mode costs one pass per input (parameter); reverse mode costs one pass per output. Training has one scalar output and millions to trillions of parameters, so reverse mode is cheaper by roughly the parameter count.</p></details>

<details class="check"><summary>Which tensor must a linear layer save for its backward, and why?</summary><p>Its input X: the weight gradient is X⊤G, which needs X. (The input gradient GW⊤ needs only W, which is a parameter and is kept anyway.)</p></details>

<details class="check"><summary>What does <code>x + (torch.round(x) - x).detach()</code> compute in the forward and backward passes?</summary><p>Forward: round(x), because the x terms cancel. Backward: the detached term contributes no gradient, so the gradient is that of x alone — the identity. It is the straight-through estimator in one line.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Learning representations by back-propagating errors | Rumelhart, Hinton & Williams, 1986 | [Nature](https://www.nature.com/articles/323533a0) | Backpropagation |
| Automatic differentiation in machine learning: a survey | Baydin et al., 2018 | [arXiv:1502.05767](https://arxiv.org/abs/1502.05767) | Forward vs reverse mode, VJPs |
| PyTorch: An Imperative Style, High-Performance Deep Learning Library | Paszke et al., 2019 | [arXiv:1912.01703](https://arxiv.org/abs/1912.01703) | Tape-based autograd design |
| Estimating or Propagating Gradients Through Stochastic Neurons | Bengio, Léonard & Courville, 2013 | [arXiv:1308.3432](https://arxiv.org/abs/1308.3432) | Straight-through estimator |
| Deep Learning with Differential Privacy | Abadi et al., 2016 | [arXiv:1607.00133](https://arxiv.org/abs/1607.00133) | Per-example gradient clipping |
| Autograd mechanics; torch.func | PyTorch docs | [docs](https://docs.pytorch.org/docs/stable/notes/autograd.html) | Saved tensors, version counters, functional transforms |
| Reducing Activation Recomputation in Large Transformer Models | Korthikanti et al., 2022 | [arXiv:2205.05198](https://arxiv.org/abs/2205.05198) | 34·sbh activation bytes per layer |

---

**Next:** [Chapter 3 — Loss Functions](03_loss_functions.md) — what the single number at the end of the forward pass should be.

[← Back to Contents](./README.md)
