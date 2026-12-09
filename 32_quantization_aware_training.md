---
title: "Quantization-Aware Training"
description: "Training a network to survive low-bit inference: fake quantization and the straight-through estimator (run here), the QAT forward pass stepped through, PTQ versus QAT from 8 down to 2 bits on a trained network, learned step sizes (LSQ) and clipping (PACT), BatchNorm folding (verified here) and the freeze schedule, oscillations, QAT for LLMs, and the PyTorch, torchao and Model Optimizer workflows."
related:
  - { id: q-qat, why: "Fake quantization, STE, LSQ and PACT in depth." }
  - { id: q-cnnqat, why: "QAT recipes for convolutional networks." }
  - { id: q-handsqat, why: "QAT from scratch, end to end." }
  - { id: mo-qat, why: "QAT as one technique among 99." }
---

[← Back to Contents](./README.md)

# Quantization-Aware Training

> **The one-sentence version:** Insert "quantise, then dequantise" into the forward pass so the network computes with exactly the rounded weights and activations it will have at inference, pass gradients straight through the rounding as if it were the identity, and fine-tune briefly — the weights move to places where rounding hurts less, recovering most of the accuracy that post-training quantization loses at 4 bits and below.

Integer and low-bit floating-point inference is two to eight times cheaper in memory and energy than BF16. Post-training quantization (PTQ) — calibrate ranges on a few hundred samples and round — is enough for most large models at 8 bits. It breaks down for small and efficient networks (MobileNets, with their depthwise convolutions and wide weight ranges), at 4 bits and below, and when activations must be quantized too. Quantization-aware training (QAT) treats quantization as part of the model during training so the network can adapt to it. This chapter covers the training side; the [Quantization 101](https://divine-benevolence.github.io/quantization/) companion covers formats, calibration and kernels.

## Fake quantization and the straight-through estimator

Uniform quantization maps a real value x to an integer q = clamp(round(x/s) + z, q_min, q_max) with scale s and zero-point z; dequantization maps back to x̂ = (q − z)·s. QAT keeps everything in floating point but replaces x with x̂ — **fake quantization** — so the forward pass sees exactly the rounding and clipping errors that integer inference will produce.

The problem is the backward pass: round() has zero gradient almost everywhere, so nothing would learn. The **straight-through estimator** (STE; Bengio et al., 2013) pretends the rounding is the identity in the backward pass, and the clipped STE zeroes the gradient for values outside the representable range, where the clamp really is flat:

```python
import torch
x = torch.tensor([-1.30, -0.62, -0.05, 0.20, 0.49, 0.81, 1.70], requires_grad=True)
scale, zero_point, qmin, qmax = 0.25, 0, -4, 3          # a 3-bit signed grid: -1.00, -0.75, ..., +0.75
y = torch.fake_quantize_per_tensor_affine(x, scale, zero_point, qmin, qmax)
y.sum().backward()
for xi, yi, gi in zip(x.tolist(), y.tolist(), x.grad.tolist()):
    print(f"x {xi:+.2f}  ->  {yi:+.2f}   dy/dx = {gi:.0f}")
```

```text
x -1.30  ->  -1.00   dy/dx = 0
x -0.62  ->  -0.50   dy/dx = 1
x -0.05  ->  +0.00   dy/dx = 1
x +0.20  ->  +0.25   dy/dx = 1
x +0.49  ->  +0.50   dy/dx = 1
x +0.81  ->  +0.75   dy/dx = 1
x +1.70  ->  +0.75   dy/dx = 0
```

Inside the range the forward value snaps to the grid and the gradient passes through as 1; outside it, the value saturates and the gradient is 0. In your own code the same trick is one line: `w + (w_q - w).detach()` — forward value w_q, gradient of w. The STE is biased, and many smoother alternatives have been proposed, but none has displaced it in practice: with small learning rates the latent full-precision weights accumulate many small updates until one crosses a rounding boundary.

<figure class="algo" data-fig="qat" data-intro="The forward and backward pass of one quantized layer during QAT. Step through the lines to follow weights and activations through fake quantization.">
<figcaption><span class="algo-no">Algorithm 32.1</span><span class="algo-title">A QAT layer (weights and activations fake-quantized)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>latent FP32 weights W (BN folded in for conv layers); input activations X; weight scales s_w (per channel); activation scale s_a</div>
<ol class="algo-lines">
<li data-s="0" data-note="The optimizer owns full-precision weights. They are never used directly in the forward pass; they accumulate small updates that would be lost to rounding.">latent weights W in FP32</li>
<li data-s="1" data-note="Weights are quantized per output channel with symmetric scales, then immediately dequantized, so the layer computes with exactly the values an integer kernel would.">Ŵ ← s_w · clamp(round(W / s_w), −2^(b−1), 2^(b−1) − 1)</li>
<li data-s="2" data-note="Activations are fake-quantized per tensor with a scale from an observer (running min/max) or learned by LSQ / PACT. Asymmetric ranges suit post-ReLU activations.">X̂ ← fake-quant(X; s_a, z_a) <span class="cm">▷ observer or LSQ</span></li>
<li data-s="3" data-note="The matmul or convolution runs in floating point on the fake-quantized inputs: numerically what the integer kernel will produce, up to accumulation order.">Y ← conv(X̂, Ŵ) + b</li>
<li data-s="4" data-note="In the backward pass the STE treats both fake-quant nodes as identity inside their ranges and zero outside. W receives the gradient; LSQ also updates the scales. The next layer sees Y.">backward: ∂L/∂W ≈ ∂L/∂Ŵ · 1[in range]; update W (and s)</li>
</ol>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

{% include tech.html id="fake-quant" %}

## PTQ versus QAT, bit by bit

A four-class spiral classifier, trained to convergence in FP32, then quantized to fewer and fewer weight bits (symmetric, per output channel) — first by rounding alone, then with 600 steps of QAT from the same checkpoint:

<!-- check: rtol=0.05 -->
```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
# Data: 2-D points in 4 classes arranged as interleaved spirals (hard enough to need the whole MLP)
def spirals(n):
    t = torch.rand(n) * 4 + 0.3
    c = torch.randint(0, 4, (n,))
    ang = t * 2.2 + c * (torch.pi / 2)
    x = torch.stack([t * ang.cos(), t * ang.sin()], 1) + 0.15 * torch.randn(n, 2)
    return x, c
xtr, ytr = spirals(4000); xte, yte = spirals(2000)

def fake_quant(w, bits):
    """Symmetric per-output-channel fake quantization with a straight-through estimator."""
    qmax = 2 ** (bits - 1) - 1
    s = w.detach().abs().amax(dim=1, keepdim=True) / qmax
    wq = (w / s).round().clamp(-qmax - 1, qmax) * s
    return w + (wq - w).detach()               # forward: wq; backward: identity (STE)

class QLinear(nn.Linear):
    bits = None                                # None = full precision
    def forward(self, x):
        w = self.weight if self.bits is None else fake_quant(self.weight, self.bits)
        return F.linear(x, w, self.bias)

model = nn.Sequential(QLinear(2, 128), nn.ReLU(), QLinear(128, 128), nn.ReLU(), QLinear(128, 128), nn.ReLU(), QLinear(128, 4))
def set_bits(b):
    for m in model:
        if isinstance(m, QLinear): m.bits = b
def acc():
    with torch.no_grad(): return (model(xte).argmax(1) == yte).float().mean().item()
def train(steps, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(xtr), (256,))
        loss = F.cross_entropy(model(xtr[i]), ytr[i])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

train(3000, 3e-3)
fp32 = acc(); state = {k: v.clone() for k, v in model.state_dict().items()}
print(f"FP32 accuracy {fp32:.3f}")
for bits in (8, 4, 3, 2):
    model.load_state_dict(state); set_bits(bits); ptq = acc()
    train(600, 3e-4); qat = acc()                 # QAT: short fine-tune with fake quant in the forward pass
    print(f"INT{bits} weights   PTQ {ptq:.3f}   QAT {qat:.3f}")
```

```text
FP32 accuracy 0.974
INT8 weights   PTQ 0.974   QAT 0.974
INT4 weights   PTQ 0.957   QAT 0.975
INT3 weights   PTQ 0.894   QAT 0.976
INT2 weights   PTQ 0.275   QAT 0.910
```

The pattern is the general one. At 8 bits rounding is noise and PTQ is free. At 4 and 3 bits PTQ loses 2–8 points and a short QAT run — a fifth of the original step count, at a tenth of the learning rate — recovers all of it. At 2 bits (four levels), PTQ destroys the network and QAT brings it back to within a few points. The only change between the PTQ and QAT columns is that the network trained with the quantizer in the loop.

## Learning the quantizer: LSQ and PACT

The demo set each scale from the current max |w|. That wastes range on outliers: a single large weight stretches the grid for everyone else. Better ranges can be learned:

- **LSQ** (Esser et al., 2020) makes the step size s a trainable parameter. Its gradient through x̂ = s·round(clamp(x/s, −Q_N, Q_P)) is round(x/s) − x/s inside the range and −Q_N or Q_P outside, so s grows when clipping hurts and shrinks when rounding hurts. The gradient is scaled by 1/√(N·Q_P) (N the number of elements) to keep it balanced with the weights'. LSQ+ adds a learned offset for asymmetric activations.
- **PACT** (Choi et al., 2018) learns the clipping value α of ReLU activations: y = clamp(x, 0, α), with ∂y/∂α = 1 where x ≥ α.

In the lab, see the staircase, the gradient the STE pretends it has, LSQ's step-size gradient, and how the error trades off as the clipping range moves:

<div class="lab" data-lab="ste"></div>

{% include tech.html id="lsq" %}

## BatchNorm folding and the freeze schedule

At inference a convolution followed by BatchNorm is fused into one convolution with weights W' = γW/σ and bias b' = β − γμ/σ, and it is W', not W, that gets quantized. Folding rescales each output channel by a different factor, so quantizing W and folding afterwards would give different, worse results:

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
conv, bn = nn.Conv2d(3, 8, 3, bias=False), nn.BatchNorm2d(8)
with torch.no_grad():                                   # give BN some learned affine parameters and running statistics
    bn.weight.uniform_(0.2, 3.0); bn.bias.uniform_(-1, 1)
    for _ in range(20): bn(conv(torch.randn(16, 3, 8, 8)) * 2 + 1)
bn.eval()
std = (bn.running_var + bn.eps).sqrt()
w_fold = conv.weight * (bn.weight / std)[:, None, None, None]     # W' = gamma * W / sigma
b_fold = bn.bias - bn.weight * bn.running_mean / std              # b' = beta - gamma * mu / sigma
x = torch.randn(2, 3, 8, 8)
with torch.no_grad():
    print("conv -> BN equals folded conv:", torch.allclose(bn(conv(x)), F.conv2d(x, w_fold, b_fold), atol=1e-5))
    ratio = w_fold.abs().amax(dim=(1, 2, 3)) / conv.weight.abs().amax(dim=(1, 2, 3))
print("folding rescales each output channel's range by", " ".join(f"{r:.2f}" for r in ratio.tolist()))
```

```text
conv -> BN equals folded conv: True
folding rescales each output channel's range by 0.48 0.72 2.29 0.38 1.47 2.58 1.82 1.60
```

QAT for CNNs therefore simulates the fold inside training (Jacob et al., 2018; Krishnamoorthi, 2018): the fused QAT module computes batch statistics, folds them into the weights, fake-quantizes the folded weights and corrects the output so that training still sees batch-normalised activations. Two late-training switches make the end of QAT match deployment:

1. **Freeze BatchNorm statistics** — switch to running mean and variance — so the folded weights stop jittering with each batch's statistics.
2. **Freeze the observers** — stop updating activation ranges — so the weights spend the final epochs adapting to fixed quantization grids.

{% include tech.html id="bn-fold-qat" %}

{% include recipe.html id="qat-cnn" %}

## Practical rules

- **Start from a converged FP32 (or BF16) model**, and usually from PTQ-calibrated scales. QAT from scratch works but costs a full run.
- **Fine-tune for a fraction of the original schedule** — often 1–10 % of the epochs — at a learning rate around the end of the original schedule (≈ 1 % of the peak).
- **Granularity**: weights symmetric per output channel (per group of 32–128 for LLMs); activations per tensor (or per token for LLMs), asymmetric after ReLU.
- **Keep sensitive layers wider.** The first convolution, the classifier or LM head, and embeddings are commonly left at 8 bits or BF16.
- **Watch for oscillations.** Near the end of QAT, latent weights sitting close to a rounding boundary flip back and forth between two levels every step, which corrupts BN statistics and makes the final checkpoint unstable. Lower the learning rate, freeze weights that oscillate, or add a dampening loss pulling latent weights toward their grid points (Nagel et al., 2022).
- **Evaluate the real quantized model**, exported and run with integer kernels, not just the fake-quant model: small differences in rounding modes, fused operations and accumulation width show up here.

## QAT for LLMs

For large language models, PTQ methods — GPTQ, AWQ, SmoothQuant, and rotations such as QuaRot and SpinQuant — handle 8-bit and many 4-bit weight-only cases without training. QAT earns its cost where they fall short: 4-bit weights *and* 8-bit activations, 4-bit KV caches, NVFP4, and anything below 4 bits.

- **Data.** LLM-QAT (Liu et al., 2023) fine-tuned on text the model itself generated, so no access to the original training data was needed. Other recipes use a slice of the pre-training mix (torchtune trained Llama 3 8B on C4 for a few thousand steps) or the post-training data.
- **Loss.** Next-token cross-entropy works, but distillation from the unquantized model usually works better and preserves post-training behaviour — Gemma 3's QAT checkpoints were trained against the full-precision model's probabilities — which is the subject of Chapter 33.
- **Results.** The PyTorch team reported that QAT with int8 per-token activations and int4 grouped weights recovered up to 96 % of PTQ's accuracy loss on HellaSwag (and 68 % of the perplexity loss on WikiText) for Llama 3 8B. ParetoQ (Liu et al., 2025) compared bit widths at equal model size and found a transition between 2 and 3 bits: at 3 bits and above QAT models stay close to full precision, while ternary and 2-bit models learn noticeably different representations — and at matched memory, 2–3-bit models can beat 4-bit ones.
- **Cost.** Fake-quant layers make steps around 30 % slower than plain BF16 fine-tuning. QAT combines with LoRA (train adapters on a fake-quantized base) to reduce memory further.

{% include tech.html id="llm-qat" %}

## Tooling

- **PyTorch / torchao.** For LLMs: `quantize_(model, QATConfig(base_config, step="prepare"))` swaps `nn.Linear` for fake-quantized linears, you train normally, then `step="convert"` produces the real quantized model with the matching base config (for example int8 dynamic activations with int4 weights); torchtune ships QAT recipes on top. For CNNs and edge targets, PT2E export: `prepare_qat_pt2e(exported_model, quantizer)`, train, `convert_pt2e`, with backend quantizers from ExecuTorch. The old eager-mode `torch.ao.quantization.prepare_qat` is being retired in favour of these.
- **NVIDIA Model Optimizer (ModelOpt).** `mtq.quantize(model, config, forward_loop)` inserts quantizers and calibrates them (PTQ); keep training the returned model and it becomes QAT, for INT8, INT4, FP8 and NVFP4, with export to TensorRT-LLM, vLLM and SGLang.
- **Others.** Brevitas (AMD) for FPGA and custom bit widths, AIMET (Qualcomm) for Snapdragon NPUs, and Hugging Face integrations through `transformers` quantization configs.

## Key Takeaways

- QAT fake-quantizes weights and activations in the forward pass and uses the straight-through estimator (identity inside the range, zero outside) in the backward pass.
- PTQ is enough at 8 bits; at 4 bits and below, and with quantized activations, a short QAT fine-tune recovers most or all of the loss.
- Learn the quantizer: LSQ learns step sizes, PACT learns activation clips.
- For CNNs, fold BatchNorm into the weights before quantizing, simulate the fold during QAT, and freeze BN statistics and observers near the end.
- Start from a converged model, train for a few percent of the original schedule at a low learning rate, keep sensitive layers at higher precision, and evaluate the truly quantized export.
- For LLMs, QAT pays off for W4A8, KV-cache quantization, FP4 and below 4 bits; a distillation loss usually beats next-token loss.

## Check Yourself

<details class="check"><summary>Why does QAT keep full-precision latent weights instead of training the quantized integers directly?</summary><p>Gradient updates are much smaller than one quantization step. Applied to integers, they would round to zero and nothing would change. Latent FP32 weights accumulate many small updates until one crosses a rounding boundary, at which point the quantized value changes. The forward pass uses the quantized value; the optimizer updates the latent one.</p></details>

<details class="check"><summary>In a QAT run, accuracy is good until the last epochs, when it starts to fluctuate from checkpoint to checkpoint even though the learning rate is small. What is happening and how do you fix it?</summary><p>Weight oscillation: latent weights near rounding boundaries flip between adjacent levels every step, changing the quantized network and (in CNNs) disturbing BatchNorm statistics. Freeze BN statistics and observers, decay the learning rate further, freeze oscillating weights, or add an oscillation-dampening regulariser; also average or select checkpoints on the quantized model's validation accuracy.</p></details>

<details class="check"><summary>Why must BatchNorm be folded before the weights are quantized, rather than after?</summary><p>At inference the integer kernel runs the folded weights γW/σ, and folding rescales each output channel by a different factor γ/σ. Quantizing W first and then folding would multiply each channel's rounding error by its factor and produce weights that are not on the grid the integer kernel uses. The quantizer must see the weights that will actually be deployed.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Estimating or Propagating Gradients Through Stochastic Neurons | Bengio, Léonard & Courville, 2013 | [arXiv:1308.3432](https://arxiv.org/abs/1308.3432) | The straight-through estimator |
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al. (Google), 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | Fake quantization, BN folding in QAT |
| Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper | Krishnamoorthi (Google), 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | Per-channel weights, freeze schedule |
| Learned Step Size Quantization | Esser et al. (IBM), 2020 | [arXiv:1902.08153](https://arxiv.org/abs/1902.08153) | Trainable step size and its gradient scale |
| PACT: Parameterized Clipping Activation | Choi et al. (IBM), 2018 | [arXiv:1805.06085](https://arxiv.org/abs/1805.06085) | Learned activation clipping |
| A White Paper on Neural Network Quantization | Nagel et al. (Qualcomm), 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | PTQ vs QAT practice |
| Overcoming Oscillations in Quantization-Aware Training | Nagel et al. (Qualcomm), 2022 | [arXiv:2203.11086](https://arxiv.org/abs/2203.11086) | Weight oscillation and its fixes |
| LLM-QAT: Data-Free Quantization Aware Training for LLMs | Liu et al. (Meta), 2023 | [arXiv:2305.17888](https://arxiv.org/abs/2305.17888) | QAT on self-generated data, KV-cache quantization |
| ParetoQ: Scaling Laws in Extremely Low-bit LLM Quantization | Liu et al. (Meta), 2025 | [arXiv:2502.02631](https://arxiv.org/abs/2502.02631) | The 2-to-3-bit transition |
| Gemma 3 Technical Report | Gemma Team (Google), 2025 | [arXiv:2503.19786](https://arxiv.org/abs/2503.19786) | QAT checkpoints trained against full-precision probabilities |
| Quantization-Aware Training for Large Language Models with PyTorch | PyTorch team, 2024 | [pytorch.org](https://pytorch.org/blog/quantization-aware-training/) | W4A8 QAT results for Llama 3 |
| torchao QAT workflow | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/ao/stable/workflows/qat.html) | `QATConfig` prepare / convert |
| NVIDIA Model Optimizer | NVIDIA | [github.com](https://github.com/NVIDIA/Model-Optimizer) | QAT for INT4, FP8, NVFP4 |

---

**Next:** [Chapter 33 — Quantization-Aware Distillation](33_quantization_aware_distillation.md) — the full-precision model teaching its own quantized copy.

[← Back to Contents](./README.md)
