---
title: "Mixed Precision Training"
description: "Training in 16-bit arithmetic without losing accuracy: floating-point formats (range versus precision), why the master weights stay in FP32, swamping in long sums, gradient underflow and loss scaling with a dynamic scaler, what autocast runs in low precision and what it keeps in FP32, BF16 versus FP16, TF32, and what mixed precision buys in speed and memory."
related:
  - { id: q-formats, why: "The same number formats, from the inference side." }
  - { id: chips-numerics, why: "Tensor-core throughput by format, generation by generation." }
  - { id: mo-precision, why: "Precision choices once training is over." }
---

[← Back to Contents](./README.md)

# Mixed Precision Training

> **The one-sentence version:** Run the matrix multiplications in 16-bit (BF16, or FP16 with loss scaling) for twice the tensor-core throughput and half the activation memory, but keep a 32-bit master copy of the weights, accumulate sums in 32 bits, and leave numerically sensitive operations — softmax, norms, losses, the optimizer — in FP32.

Every modern GPU and TPU computes matrix products several times faster in 16-bit than in 32-bit, and 16-bit tensors take half the memory and bandwidth. Training entirely in 16 bits fails, though, in two specific ways: small updates vanish when added to large weights, and small gradients underflow to zero. Mixed precision is the set of tricks that avoids both (Micikevicius et al., 2018). Chapter 34 takes the same ideas down to 8 and 4 bits.

## Range and precision

A floating-point number is a sign, an exponent and a mantissa. The exponent bits set the **range** (how large and how small a number can be); the mantissa bits set the **precision** (the relative gap between neighbouring numbers, *machine epsilon*).

<figure class="plate" data-plate="formats"><div class="fig"></div><figcaption><span class="fg-no">Plate 11.1</span>Bit layouts of the formats used in training: sign, exponent, mantissa. BF16 keeps FP32's eight exponent bits and so its range; FP16 trades range for three more mantissa bits. The FP8 and FP4 formats of Chapter 34 need per-tensor or per-block scale factors to be usable at all.</figcaption></figure>

```python
import torch
for dt in (torch.float32, torch.bfloat16, torch.float16):
    fi = torch.finfo(dt)
    print(f"{str(dt)[6:]:9s}: epsilon {fi.eps:.3g}   smallest normal {fi.tiny:.3g}   max {fi.max:.3g}")
```

```text
float32  : epsilon 1.19e-07   smallest normal 1.18e-38   max 3.4e+38
bfloat16 : epsilon 0.00781   smallest normal 1.18e-38   max 3.39e+38
float16  : epsilon 0.000977   smallest normal 6.1e-05   max 6.55e+04
```

BF16 has FP32's range but only three significant decimal digits; FP16 has nearly four digits but cannot represent anything above 65,504 or (as a normal number) below 6 × 10⁻⁵. Those two facts explain everything else in this chapter.

## Failure 1: updates that vanish

A weight of 1.0 stored in BF16 has neighbours 0.0078 apart. An update smaller than half that gap rounds away — every time:

```python
import torch
for dt in (torch.float32, torch.bfloat16, torch.float16):
    w = torch.tensor(1.0, dtype=dt)
    for _ in range(1000):
        w = w + torch.tensor(1e-3, dtype=dt)              # 1,000 updates of 0.001 should add 1.0
    print(f"{str(dt)[6:]:9s}: 1.0 + 1000 × 0.001 = {w.item():.5f}")

for dt in (torch.bfloat16, torch.float16, torch.float32):
    s = torch.zeros((), dtype=dt)
    for _ in range(10_000):
        s = s + torch.tensor(0.01, dtype=dt)               # should reach 100
    print(f"{str(dt)[6:]:9s}: running sum of 10,000 × 0.01 = {s.item():.4f}")
```

```text
float32  : 1.0 + 1000 × 0.001 = 2.00005
bfloat16 : 1.0 + 1000 × 0.001 = 1.00000
float16  : 1.0 + 1000 × 0.001 = 1.97656
bfloat16 : running sum of 10,000 × 0.01 = 4.0000
float16  : running sum of 10,000 × 0.01 = 32.0000
float32  : running sum of 10,000 × 0.01 = 100.0030
```

In BF16 the weight never moves, and FP16 loses 2 % of the total to rounding; the learning-rate-times-gradient products of a real optimizer are often this small relative to the weights. The running sum shows the same effect, *swamping*: the BF16 sum stops at 4 and the FP16 sum at 32, because past those totals 0.01 is less than half the gap between neighbouring numbers and every addition rounds back to where it started. That is why mixed precision keeps an **FP32 master copy** of the weights for the optimizer to update, casts it to 16 bits for the forward and backward passes, and why matrix-multiply hardware **accumulates in FP32** even when its inputs are 16-bit.

<figure class="plate" data-plate="mp"><div class="fig"></div><figcaption><span class="fg-no">Plate 11.2</span>One mixed-precision step. The optimizer owns FP32 weights; the forward and backward passes see 16-bit copies; the loss is scaled up before backward (FP16 only), and gradients are scaled back down and checked for overflow before the FP32 update.</figcaption></figure>

## Failure 2: gradients that underflow

Gradients of deep networks spread over many powers of two, and a large fraction of them can be smaller than FP16's smallest normal number. Below it, FP16 has subnormals (with fewer and fewer significant bits) down to 6 × 10⁻⁸, and below that, zero:

```python
import torch
g = torch.tensor([1e-3, 1e-5, 1e-7, 1e-8, 1e-9])
print("FP16 as is        :", [f"{v:.3g}" for v in g.half().float().tolist()])
S = 2.0 ** 16
print("FP16 scaled by 2^16:", [f"{v:.3g}" for v in (g * S).half().float().div(S).tolist()])
```

```text
FP16 as is        : ['0.001', '1e-05', '1.19e-07', '0', '0']
FP16 scaled by 2^16: ['0.001', '1e-05', '1e-07', '1e-08', '1e-09']
```

Unscaled, 1e-7 survives only as a subnormal 1.19e-7 — a 19 % error — and 1e-8 and 1e-9 become zero. **Loss scaling** fixes this: multiply the loss by a factor $S$ before `backward()`, so every gradient is multiplied by $S$ by the chain rule and moves up into representable range, then divide the gradients by $S$ (in FP32) before the optimizer uses them. A **dynamic** scaler finds $S$ automatically: start large (2¹⁶), and if any gradient is infinite or NaN, skip the step and halve $S$; after a long run of good steps (2,000 by default), double it. A few skipped steps early in training are normal.

Slide the scale in the lab and watch the gradient distribution move through the representable window of each format.

<div class="lab" data-lab="precision"></div>

{% include tech.html id="fp16-amp" %}

**BF16 needs no loss scaling**: its smallest normal number is the same as FP32's. That is the main reason BF16 replaced FP16 for training on every accelerator that supports it (TPUs since v2, NVIDIA since A100, AMD since MI200).

{% include tech.html id="bf16-mixed" %}

## Autocast: which ops run in 16 bits

You do not cast tensors by hand. `torch.autocast` intercepts each operation and decides: operations that are fast and safe in low precision (matrix multiplications, convolutions, linear layers) run in 16 bits; operations that are sensitive to rounding or range — exponentials and logarithms, softmax, normalisation layers, losses, large reductions — run in FP32 on CUDA. The policy is per device, so check what you get:

```python
import torch
torch.manual_seed(0)
lin, ln = torch.nn.Linear(16, 16), torch.nn.LayerNorm(16)
x = torch.randn(4, 16)
with torch.autocast("cpu", dtype=torch.bfloat16):
    h = lin(x)
    out = {"linear": h, "softmax": torch.softmax(h, -1), "layer_norm": ln(h),
           "cross_entropy": torch.nn.functional.cross_entropy(h, torch.zeros(4, dtype=torch.long))}
print({k: str(v.dtype)[6:] for k, v in out.items()}, "| weights stay", str(lin.weight.dtype)[6:])
```

```text
{'linear': 'bfloat16', 'softmax': 'bfloat16', 'layer_norm': 'bfloat16', 'cross_entropy': 'float32'} | weights stay float32
```

On CPU, autocast keeps the loss in FP32 but runs softmax and LayerNorm in BF16. On CUDA, softmax, log-softmax, LayerNorm, GroupNorm, `exp`, `log`, `sum` and the losses all autocast to FP32 — the CPU policy is tuned for different hardware. In both cases the parameters themselves stay FP32; autocast casts them on the fly and caches the casts within the forward pass.

The canonical loops, BF16 and FP16:

```python
# no-run: needs a CUDA GPU
# BF16: no scaler needed
for x, y in loader:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model(x), y)            # forward in autocast; backward follows the same casts
    loss.backward()                            # gradients land in FP32 .grad (parameters are FP32)
    opt.step(); opt.zero_grad(set_to_none=True)

# FP16: dynamic loss scaling
scaler = torch.amp.GradScaler("cuda")
for x, y in loader:
    with torch.autocast("cuda", dtype=torch.float16):
        loss = loss_fn(model(x), y)
    scaler.scale(loss).backward()              # backward on loss × S
    scaler.unscale_(opt)                       # divide grads by S in place, so clipping sees true values
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)                           # skips the step if any grad is inf/NaN
    scaler.update()                            # halve S after an overflow, double after 2,000 clean steps
    opt.zero_grad(set_to_none=True)
```

Do not run `backward()` inside the autocast block — it is unnecessary and some ops then get the wrong policy — and do the unscale before gradient clipping, or the clipping threshold is applied to scaled gradients.

## What stays in FP32

Large-scale frameworks do not use autocast; they cast explicitly, and the rules are the same:

| Tensor | Precision in BF16 mixed precision | Why |
|---|---|---|
| Matmul inputs (weights, activations) | BF16 | Tensor-core throughput |
| Matmul accumulation | FP32 (in hardware) | Swamping |
| Master weights | FP32 | Small updates |
| Adam moments | FP32 (BF16 possible with care) | $v$ spans many orders of magnitude; see 8-bit optimizers in Chapter 12 |
| Gradients for the optimizer | FP32 (accumulated across micro-batches in FP32) | Accumulating many micro-batches in BF16 swamps |
| Gradient all-reduce | FP32 or BF16 | BF16 halves communication; summing many ranks in BF16 loses precision |
| Softmax, norms, loss, logits' log-sum-exp | FP32 | Range and cancellation |
| Saved activations | BF16 | Half the activation memory |

FSDP exposes these choices directly as `param_dtype`, `reduce_dtype` and the dtype of its sharded FP32 parameters (Chapter 17). Some recipes go further and keep weights in BF16 too, compensating for lost updates with **stochastic rounding** or **Kahan summation** in the optimizer; Chapter 34 explains how.

## TF32: the free upgrade

If a code base runs in FP32 and cannot change, Ampere and later GPUs can still use tensor cores: **TF32** takes FP32 inputs, rounds them internally to a 10-bit mantissa, and accumulates in FP32. PyTorch leaves it off for matmuls by default; one line turns it on:

```python
# no-run: GPU setting
torch.backends.cuda.matmul.allow_tf32 = True     # or: torch.set_float32_matmul_precision("high")
torch.backends.cudnn.allow_tf32 = True           # convolutions (on by default)
```

{% include tech.html id="tf32" %}

## What it buys

On an H100 SXM, dense tensor-core throughput is about 67 TFLOP/s in FP32 (non-tensor-core), about 495 in TF32 and about 989 in BF16 or FP16; FP8 doubles it again. In practice, moving an FP32 model to BF16 autocast gives 2–3× speed on matmul-heavy models and roughly halves activation memory. Weights and optimizer state do not shrink — the FP32 master copy and Adam's two FP32 moments are still there (16 bytes per parameter with the BF16 copy and FP32 gradients; Chapter 12) — which is why the memory techniques of the next chapter are needed for large models.

Mixed precision is a safe default: with BF16 the loss curve should be indistinguishable from FP32. If it is not, look for an operation running in low precision that should not — a custom attention implementation computing softmax in BF16, a loss written by hand, or gradients accumulated in BF16.

## Key Takeaways

- BF16 has FP32's range and 3 significant digits; FP16 has nearly 4 digits but a range of ±65,504 and needs loss scaling.
- Keep FP32 master weights: updates smaller than half a 16-bit ulp vanish. Accumulate sums in FP32: long low-precision sums swamp.
- Loss scaling (FP16) shifts gradients into range; the dynamic scaler skips overflowed steps and adjusts the scale.
- `torch.autocast` runs matmuls and convolutions in 16 bits and keeps sensitive ops in FP32; the policy differs by device.
- Unscale before clipping; do not put `backward()` inside autocast.
- TF32 is a one-line speed-up for FP32 code; BF16 is the default for training on modern hardware.

## Check Yourself

<details class="check"><summary>Your BF16 training loss plateaus higher than the FP32 run. The model keeps its weights in BF16 and uses AdamW with lr 1e-5. What is happening?</summary><p>Updates of order lr × (normalised gradient) ≈ 1e-5 are far below half a BF16 ulp for weights of order 0.01–1, so most updates round away. Keep FP32 master weights (or use stochastic rounding / Kahan summation for BF16 weights).</p></details>

<details class="check"><summary>Why does BF16 training not need a loss scaler while FP16 does?</summary><p>Loss scaling exists to move small gradients above the format's smallest representable number. BF16 has eight exponent bits — the same range as FP32, down to about 1e-38 — so gradients do not underflow; FP16's five exponent bits stop at about 6e-5 (6e-8 with subnormals).</p></details>

<details class="check"><summary>The FP16 GradScaler log shows the scale halving every few steps for the whole run. What does that mean?</summary><p>Gradients keep overflowing FP16's maximum even at small scales — a sign of a genuine instability (exploding activations or loss) or of an op producing infinities, not a scaling problem. Debug the model (Chapter 14), or switch to BF16.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Mixed Precision Training | Micikevicius et al. (NVIDIA, Baidu), 2018 | [arXiv:1710.03740](https://arxiv.org/abs/1710.03740) | Master weights, loss scaling, FP32 accumulation |
| A Study of BFLOAT16 for Deep Learning Training | Kalamkar et al. (Intel), 2019 | [arXiv:1905.12322](https://arxiv.org/abs/1905.12322) | BF16 matches FP32 without loss scaling |
| Automatic Mixed Precision package (torch.amp) | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/amp.html) | Autocast op lists, GradScaler |
| NVIDIA H100 Tensor Core GPU datasheet | NVIDIA | [nvidia.com](https://www.nvidia.com/en-us/data-center/h100/) | Throughput by format |
| Revisiting BFloat16 Training | Zamirai et al., 2020 | [arXiv:2010.06192](https://arxiv.org/abs/2010.06192) | Pure-BF16 training with stochastic rounding / Kahan summation |
| What Every Computer Scientist Should Know About Floating-Point Arithmetic | Goldberg, 1991 | [ACM](https://dl.acm.org/doi/10.1145/103162.103163) | Rounding, swamping, ulps |

---

**Next:** [Chapter 12 — Memory: Where the Bytes Go](12_memory.md) — weights, gradients, optimizer states and activations, and how to fit more of them.

[← Back to Contents](./README.md)
