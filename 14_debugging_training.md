---
title: "Debugging a Training Run"
description: "A systematic way to find out why a model does not train: sanity checks before the first real run (initial loss, overfitting one batch, looking at the data), the silent bugs that do not crash (broadcasting, eval mode, label shift, leaked gradients), what to log, reading loss curves, hunting NaNs to their source, loss spikes in large runs and how to recover, and debugging hangs in distributed jobs."
related:
  - { id: evals, why: "When the loss is fine but the model is not." }
  - { id: lm-pretrain, why: "Loss spikes and instabilities in pre-training." }
---

[← Back to Contents](./README.md)

# Debugging a Training Run

> **The one-sentence version:** Most training bugs do not crash — they make the model train slightly worse — so check the cheap invariants first (initial loss ≈ ln K, one batch can be memorised, the data looks right), log gradient norms and update sizes alongside the loss, find NaNs by hooking modules, and for large runs plan for loss spikes with checkpoints and a rollback procedure.

A neural network with a bug usually still learns *something*. A wrong normalisation, a label off by one position, a frozen layer or a broadcasting error costs a few points of accuracy and looks like a hyperparameter problem. Karpathy's "recipe for training neural networks" (2019) starts from that observation: the way to avoid weeks of hyperparameter search on a broken pipeline is to verify the pipeline in small, cheap steps.

## Before the real run

**1. Look at the data**, as the model will see it — after decoding, augmentation, tokenisation and collation. Decode a batch of tokens back to text; plot a batch of images with their labels. Check that the targets are what you think (shifted by one for language modelling; the right class indices; masks covering the prompt in fine-tuning).

**2. Check the initial loss.** With a correctly initialised classifier, predictions start near uniform and the cross-entropy is about $\ln K$ for $K$ classes (10.8 for a 50K vocabulary). Much higher means the output layer is too large at initialisation; much lower means the model is cheating (label leakage, e.g. the target visible in the input).

**3. Overfit a single batch.** A correct model and loss can drive the loss on one small batch to nearly zero. If it cannot, the problem is in the model, the loss or the optimizer — not in the data or the hyperparameters.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
K = 10
model = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, K))
x, y = torch.randn(16, 32), torch.randint(0, K, (16,))
with torch.no_grad():
    print(f"initial loss {F.cross_entropy(model(x), y).item():.3f}   expected ≈ ln K = {math.log(K):.3f}")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for step in range(1, 301):
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (1, 25, 100, 300):
        print(f"step {step:3d}: loss on the single batch {loss.item():.4f}")
```

```text
initial loss 2.407   expected ≈ ln K = 2.303
step   1: loss on the single batch 2.4074
step  25: loss on the single batch 1.2199
step 100: loss on the single batch 0.0488
step 300: loss on the single batch 0.0051
```

{% include tech.html id="overfit-batch" %}

**4. Verify gradients** for any custom autograd function with `torch.autograd.gradcheck` (Chapter 2), and check that every parameter you expect to train has a non-`None` gradient after one backward pass — a frozen or disconnected layer is invisible otherwise.

**5. Start small and scale.** Train a small model for a short time and confirm the loss goes where it should; then make one change at a time. Increase the model, the data and the number of GPUs in separate steps so that a regression points at its cause.

## Silent bugs

The common bugs that leave training running:

| Bug | Symptom | Check |
|---|---|---|
| Broadcasting: prediction shape (B, 1) against target (B,) | Loss plateaus high; model predicts the mean | Assert shapes before the loss |
| `model.train()` / `model.eval()` mixed up | Evaluation far worse than training (BatchNorm, dropout) | Evaluate the training set in eval mode |
| Targets not shifted by one (language models) | Loss collapses to near zero — the model copies its input | Decode inputs and targets side by side |
| Loss averaged over padding tokens | Loss depends on padding; fine-tuning underweights long examples | Mask, and average over real tokens (Chapter 3) |
| `zero_grad` missing or misplaced | Gradients grow every step; training diverges or crawls | Check gradient norm over steps |
| Augmentation applied to validation data | Validation accuracy is noisy and low | Separate transforms |
| Scheduler stepped per epoch when defined per step | Learning rate never moves | Log the learning rate |
| Weight decay on norms and biases | Slightly worse results | Inspect parameter groups |
| Wrong normalisation statistics or channel order | A few points worse, or much worse with a pretrained model | Plot inputs; compare to the pretraining pipeline |

The broadcasting bug is worth seeing once, because nothing about it looks wrong:

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(256, 4)
t = X @ torch.tensor([1.0, -2.0, 0.5, 3.0])               # target, shape (256,)
for name, fixed in (("pred (256, 1) vs target (256,)", False), ("pred squeezed to (256,)     ", True)):
    torch.manual_seed(1)
    m = nn.Linear(4, 1); opt = torch.optim.Adam(m.parameters(), lr=0.05)
    for _ in range(300):
        pred = m(X)                                          # shape (256, 1)
        if fixed:
            pred = pred.squeeze(-1)
        loss = ((pred - t) ** 2).mean()                      # buggy case: (256,1) - (256,) -> (256, 256)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        mse = ((m(X).squeeze(-1) - t) ** 2).mean().item()
    print(f"{name}: true MSE {mse:7.4f}   learned weights {[round(w, 2) + 0.0 for w in m.weight[0].tolist()]}")
```

```text
pred (256, 1) vs target (256,): true MSE 14.3953   learned weights [0.0, 0.0, 0.0, 0.0]
pred squeezed to (256,)     : true MSE  0.0000   learned weights [1.0, -2.0, 0.5, 3.0]
```

The buggy version compares every prediction with every target, and the best it can do is predict the mean of all targets for every input: the weights go to zero. `F.mse_loss` warns about mismatched shapes; a hand-written loss does not.

## What to log

The loss alone is a lagging, aggregate signal. These catch problems earlier:

- **Learning rate** — confirms the schedule does what you think.
- **Global gradient norm**, before clipping, and how often clipping triggers. A steadily rising gradient norm, or spikes, precede loss spikes.
- **Update-to-weight ratio** per layer, $\|\Delta\theta\| / \|\theta\|$ — around $10^{-3}$ per step is typical for Adam-family training; far above means the learning rate is too high for that layer, far below means it is barely training.
- **Per-layer gradient and activation norms**, at least occasionally — they localise a problem to a layer.
- **For transformers**: the maximum attention logit and the output logit norm (both grow before divergence — Chapter 6's QK-norm and Chapter 3's z-loss exist for this), and the loss broken down by data source.
- **Throughput** (tokens or images per second) and memory — a sudden drop points at a straggler GPU or a data problem.
- **Validation loss** at a fixed interval, on a fixed set.

## Reading the loss curve

<figure class="plate" data-plate="losscurve"><div class="fig"></div><figcaption><span class="fg-no">Plate 14.1</span>The anatomy of a pre-training loss curve: a fast initial drop as the easy statistics are learned, a long slow decline where most of the compute is spent, an occasional spike, and the drop when the learning rate decays at the end.</figcaption></figure>

| Shape | Usual cause |
|---|---|
| Flat from the start | Learning rate far too low, frozen parameters, a data/label bug, or dead activations |
| Falls, then flat at a high value | Learning rate too high to settle (noise floor), or a capacity/data limit — check with a decay |
| Diverges (NaN) within the first steps | Learning rate too high without warmup, bad initialisation, FP16 overflow |
| Slow oscillation or waves | Data not shuffled at the scale of the waves (Chapter 10) |
| Training falls, validation rises | Overfitting (Chapter 7), or a train/validation preprocessing difference |
| Sudden spike that recovers | A bad batch or a transient instability; investigate if frequent |
| Sudden spike that does not recover | Divergence; roll back |
| Plateau then sudden drop | A capability being learned (grokking-like transitions, in-context learning), or the learning-rate decay |

## Hunting NaNs

A NaN or infinity in the loss usually originates in one operation — `log` of zero, `sqrt` of a negative, a division by a zero norm, an FP16 overflow, an exponential of a large logit — and then spreads. Find the first module whose output is not finite:

```python
import torch, torch.nn as nn
torch.manual_seed(0)

class LogFeatures(nn.Module):                               # a bug waiting for a negative input
    def forward(self, x):
        return torch.log(x)

net = nn.Sequential(nn.Linear(8, 8), LogFeatures(), nn.Linear(8, 2))

def install_nan_hooks(model):
    for name, mod in model.named_modules():
        if not name:
            continue
        def hook(mod, inputs, out, name=name):
            if isinstance(out, torch.Tensor) and not torch.isfinite(out).all():
                ok = all(torch.isfinite(i).all().item() for i in inputs if isinstance(i, torch.Tensor))
                raise RuntimeError(f"first non-finite output: module '{name}' ({type(mod).__name__}); inputs finite: {ok}")
        mod.register_forward_hook(hook)

install_nan_hooks(net)
try:
    net(torch.randn(4, 8))
except RuntimeError as e:
    print(e)
```

```text
first non-finite output: module '1' (LogFeatures); inputs finite: True
```

"Inputs finite, output not" pins the operation. For the backward pass, `torch.autograd.set_detect_anomaly(True)` reports the forward operation whose gradient produced the first NaN (it is slow — use it only while hunting). Under FP16, a few skipped steps from the loss scaler are normal; under BF16 there is no scaler, so a NaN is always a real problem.

## Loss spikes in large runs

Large language-model runs show occasional loss spikes: the loss jumps, sometimes recovers within a few hundred steps, sometimes diverges. Causes identified in published runs include large Adam updates for parameters whose gradients were tiny for a long time (the second moment $v$ decays, so a sudden gradient produces a huge step — one reason LLMs use $\beta_2 = 0.95$ rather than 0.999), growth of attention logits until the softmax saturates, output-logit drift, and genuinely bad data.

Prevention is architectural and cheap: QK-norm (or logit soft-capping), z-loss, $\beta_2 = 0.95$, gradient clipping at 1.0, warmup, removing biases, and careful initialisation (Chapters 3–6). Recovery is procedural. PaLM's approach: on a spike, restart from a checkpoint about 100 steps before it and skip roughly 200–500 batches around it; the spikes did not recur, suggesting they came from the interaction of specific batches with a specific parameter state rather than from bad data alone. OLMo 2 and others report that most of their spikes disappeared after architectural changes (QK-norm, RMSNorm placement, no weight decay on embeddings) and a cleaned data mix.

{% include tech.html id="spike-recovery" %}

Two failure modes look like spikes and are not:

- **Hardware faults.** At thousands of GPUs, silent data corruption — a GPU that computes wrong results without erroring — happens. Symptoms: a spike or NaN on one replica, or a loss that differs between runs that should be bit-identical. Megascale and Llama 3 report detecting faulty nodes with checksums of results, by replaying steps, and by comparing gradient norms across data-parallel ranks.
- **Data-loader faults** — a corrupted shard, an empty document repeated, a tokeniser change. Log the data source and indices of each batch so you can look at the batch that caused a spike.

## Debugging distributed jobs

The distinctive failure of multi-GPU training is the **hang**: one rank waits forever in a collective that another rank never calls, because of a branch that depends on rank-local data (a different number of batches, a conditional `all_reduce`, an exception on one rank). Tools:

- `TORCH_DISTRIBUTED_DEBUG=DETAIL` checks that ranks call collectives with matching shapes and order.
- `NCCL_DEBUG=INFO` logs NCCL's initialisation and topology choices.
- The NCCL **flight recorder** (`TORCH_NCCL_TRACE_BUFFER_SIZE`) keeps the last collectives of each rank and dumps them on timeout, showing which rank fell behind.
- `py-spy dump --pid` on a hung process shows the Python stack of every thread without stopping it.
- Set the process group timeout low enough (minutes, not the default half hour) that a hang fails fast and the job restarts from a checkpoint (Chapter 22).

## Key Takeaways

- Most bugs train quietly. Look at the data as the model sees it, check the initial loss ≈ ln K, and overfit one batch before anything else.
- Assert shapes before losses; evaluate in eval mode; mask padding; log the learning rate.
- Log gradient norms, update-to-weight ratios and, for transformers, attention and output logit sizes — they move before the loss does.
- Find NaNs with forward hooks (first non-finite module) and anomaly mode for backward.
- Prevent loss spikes with QK-norm, z-loss, β₂ = 0.95, clipping and warmup; recover by rolling back and skipping data.
- Distributed hangs are mismatched collectives: use the flight recorder, `TORCH_DISTRIBUTED_DEBUG` and short timeouts.

## Check Yourself

<details class="check"><summary>A language model's training loss drops to 0.05 within a few hundred steps. Good news?</summary><p>Almost certainly a bug: real text cannot be predicted that well. The usual cause is that targets are not shifted relative to inputs (the model sees the token it must predict), or that attention is not causal.</p></details>

<details class="check"><summary>Your model cannot overfit a single batch of 16 examples. Where is the bug not?</summary><p>Not in the amount of data, the regularisation or the generalisation behaviour — a correct model, loss and optimizer can memorise 16 examples. Look at the model's forward pass, the loss (shapes, masks, target format), the optimizer (are all parameters registered? is the learning rate zero?) and whether gradients reach every layer.</p></details>

<details class="check"><summary>A 1,000-GPU run hangs at a random step with no error. What are the first things to collect?</summary><p>The NCCL flight-recorder dumps (which collective each rank was in), Python stacks of all ranks via py-spy, and which rank is behind. Then look for rank-dependent control flow — a data loader that yields a different number of batches on one rank, a conditional collective, or an exception swallowed on one rank — or a failing node.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| A Recipe for Training Neural Networks | Karpathy, 2019 | [karpathy.github.io](https://karpathy.github.io/2019/04/25/recipe/) | Sanity checks, overfit one batch |
| PaLM | Chowdhery et al. (Google), 2022 | [arXiv:2204.02311](https://arxiv.org/abs/2204.02311) | Rollback-and-skip spike recovery |
| A Theory on Adam Instability in Large-Scale Machine Learning | Molybog et al. (Meta), 2023 | [arXiv:2304.09871](https://arxiv.org/abs/2304.09871) | Why Adam produces loss spikes |
| Small-scale proxies for large-scale Transformer training instabilities | Wortsman et al. (Google DeepMind), 2023 | [arXiv:2309.14322](https://arxiv.org/abs/2309.14322) | Attention-logit growth, output drift, monitoring |
| 2 OLMo 2 Furious | OLMo Team (AI2), 2024 | [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | Removing spikes through architecture and data |
| MegaScale | Jiang et al. (ByteDance), 2024 | [arXiv:2402.15627](https://arxiv.org/abs/2402.15627) | Fault and straggler detection at scale |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Interruptions and silent data corruption |
| Distributed communication package (debugging) | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/distributed.html) | TORCH_DISTRIBUTED_DEBUG, NCCL environment variables |

---

**Next:** [Chapter 15 — Collective Communication](15_collective_communication.md) — the primitives every multi-GPU technique is built from.

[← Back to Contents](./README.md)
