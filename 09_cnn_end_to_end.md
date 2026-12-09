---
title: "Training a CNN, End to End"
description: "One convolutional network trained properly on one GPU: the residual CNN and its inductive biases, a complete CIFAR-10 ResNet script with data loading, augmentation, weight-decay groups, OneCycle, label smoothing, BF16 autocast, channels-last, torch.compile, evaluation and checkpointing; a miniature that runs on a CPU in seconds; what makes single-GPU vision training fast; and fine-tuning a pretrained backbone."
related:
  - { id: vision, why: "Architectures and data for computer vision." }
  - { id: pytorch, why: "nn.Module, DataLoader and the PyTorch building blocks used here." }
  - { id: mo-compile, why: "What torch.compile does to the model." }
---

[← Back to Contents](./README.md)

# Training a CNN, End to End

> **The one-sentence version:** A ResNet on CIFAR-10 is the "hello world" of serious training — normalised inputs, crop-and-flip augmentation, SGD with Nesterov momentum, a one-cycle schedule, weight decay on weights only, label smoothing, BF16 autocast with channels-last, and evaluation in `eval()` mode get it to about 94–95 % in minutes on one GPU.

Part I built the pieces one at a time. This chapter assembles them into a run you can copy, explaining each choice by pointing back to where it came from. It is the template for every single-GPU vision job; the multi-GPU chapters change how the step is distributed, not what it does.

## The network: a residual CNN

A convolution applies the same small filter at every position of the image. That builds in two assumptions that hold for natural images — **locality** (nearby pixels matter together) and **translation equivariance** (a cat is a cat wherever it is) — and makes CNNs far more data-efficient than a plain MLP or a ViT without heavy augmentation. A ResNet stacks convolutions in stages; each stage halves the resolution and doubles the channels, and every block adds its output to its input:

| Stage | Output (CIFAR, 32×32 input) | Blocks (ResNet-18) | Each block |
|---|---|---|---|
| stem | 64 × 32 × 32 | 3×3 conv, BN, ReLU | — (no max-pool on CIFAR) |
| 1 | 64 × 32 × 32 | 2 | conv3×3-BN-ReLU-conv3×3-BN, + skip, ReLU |
| 2 | 128 × 16 × 16 | 2 | first block strides 2; skip uses a 1×1 conv |
| 3 | 256 × 8 × 8 | 2 | same |
| 4 | 512 × 4 × 4 | 2 | same |
| head | 10 | global average pool → linear | — |

The skip connections are why the network is trainable at depth (Chapter 6): the gradient reaches early layers through the identity path. Zero-initialising the last BatchNorm gain in each block makes every block start as the identity, a small but reliable improvement (Goyal et al., 2017).

## The complete script

This is a full CIFAR-10 ResNet-18 trainer for one CUDA GPU. Every hyperparameter is the starting point from the recipe below; the comments point at the chapter that explains it.

```python
# no-run: needs a CUDA GPU, torchvision and the CIFAR-10 download
import math, time, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

torch.backends.cudnn.benchmark = True                       # pick the fastest conv algorithms for these shapes (Ch 13)
torch.backends.cuda.matmul.allow_tf32 = True                # TF32 for any FP32 matmuls left (Ch 11)
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"

# ---------------------------------------------------------------- data (Ch 10)
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)   # per-channel stats of the training set
train_tf = v2.Compose([v2.ToImage(), v2.RandomCrop(32, padding=4, padding_mode="reflect"), v2.RandomHorizontalFlip(),
                       v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
test_tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
train_ds = datasets.CIFAR10("data", train=True, download=True, transform=train_tf)
test_ds = datasets.CIFAR10("data", train=False, download=True, transform=test_tf)
train_dl = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=8, pin_memory=True,
                      persistent_workers=True, drop_last=True)              # drop_last: no tiny final batch for BN
test_dl = DataLoader(test_ds, batch_size=1024, num_workers=4, pin_memory=True)

# ---------------------------------------------------------------- model (Ch 6)
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        nn.init.zeros_(self.b2.weight)                                       # each block starts as the identity
        self.skip = nn.Sequential()
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(out)) + self.skip(x))

def resnet18(num_classes=10):
    layers, cin = [nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU()], 64
    for cout, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
        layers += [Block(cin, cout, stride), Block(cout, cout, 1)]; cin = cout
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, num_classes)]
    return nn.Sequential(*layers)

model = resnet18().to(dev, memory_format=torch.channels_last)              # NHWC for tensor-core convs (this chapter)
cmodel = torch.compile(model)                                               # keep `model` for state_dict (Ch 13)

# ---------------------------------------------------------------- optimisation (Ch 4, 5, 7)
EPOCHS = 40
steps = EPOCHS * len(train_dl)
decay = [p for p in model.parameters() if p.ndim > 1]                      # conv and linear weights
no_decay = [p for p in model.parameters() if p.ndim <= 1]                  # BN gains/shifts and biases
opt = torch.optim.SGD([{"params": decay, "weight_decay": 5e-4}, {"params": no_decay, "weight_decay": 0.0}],
                      lr=0.2, momentum=0.9, nesterov=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.2, total_steps=steps, pct_start=0.15,
                                            anneal_strategy="linear", div_factor=10, final_div_factor=100)
crit = nn.CrossEntropyLoss(label_smoothing=0.1)                            # Ch 3

def evaluate():
    cmodel.eval(); correct = n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y in test_dl:
            x = x.to(dev, non_blocking=True, memory_format=torch.channels_last); y = y.to(dev, non_blocking=True)
            logits = cmodel(x) + cmodel(x.flip(3))                          # flip test-time augmentation
            correct += (logits.argmax(1) == y).sum().item(); n += y.numel()
    return correct / n

# ---------------------------------------------------------------- the loop (Ch 1)
for epoch in range(EPOCHS):
    cmodel.train(); t0 = time.time(); run_loss = torch.zeros((), device=dev)
    for x, y in train_dl:
        x = x.to(dev, non_blocking=True, memory_format=torch.channels_last); y = y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):                  # BF16 compute, FP32 weights (Ch 11)
            loss = crit(cmodel(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        run_loss += loss.detach()                                           # no .item() in the loop: no sync (Ch 13)
    torch.cuda.synchronize()
    print(f"epoch {epoch + 1:2d}  loss {run_loss.item() / len(train_dl):.3f}  "
          f"test acc {evaluate():.4f}  {time.time() - t0:.1f}s")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "epoch": epoch + 1}, "ckpt.pt")                             # resumable checkpoint (Ch 22)
```

Things that are easy to get wrong, and which this script gets right:

- **Normalisation statistics come from the training set** and are applied identically to the test set.
- **Weight decay skips BatchNorm parameters and biases** (Chapter 7); decaying BN gains fights the normalisation.
- **The scheduler steps every iteration**, not every epoch — OneCycle is defined in steps.
- **`model.eval()` before evaluation** switches BatchNorm to its running statistics (Chapter 6). Forgetting it is the most common reason test accuracy is mysteriously low.
- **The test set is used for reporting, not for choosing hyperparameters.** For tuning, hold out 5,000 training images as a validation set; once the recipe is fixed, train on all 50,000 and report test accuracy once.
- **`.item()` is called once per epoch.** Each call forces the CPU to wait for the GPU (Chapter 13).
- **The checkpoint saves the uncompiled module's `state_dict`.** `torch.compile` wraps the module and prefixes its keys with `_orig_mod.`; saving the original keeps checkpoints loadable without compiling.

{% include recipe.html id="cifar10-resnet" %}

## The same loop, small enough to run here

The script above needs a GPU and a download. The miniature below has every ingredient — normalisation from training statistics, crop-and-flip augmentation, BatchNorm, decay groups, Nesterov SGD, OneCycle, label smoothing, `eval()` for evaluation — on a synthetic four-class shape dataset (discs, squares, rings and crosses in random colours on noisy backgrounds) that trains on a CPU in seconds.

<!-- check: rtol=0.5 -->
```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

def shapes(n, seed):
    """32×32 RGB images of four shape classes at random positions, sizes and colours, on a noisy background."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(32.), torch.arange(32.), indexing="ij")
    y = torch.randint(0, 4, (n,), generator=g)
    cx, cy = (torch.rand(2, n, generator=g) * 12 + 10)
    r = torch.rand(n, generator=g) * 5 + 5
    dx, dy = xx - cx[:, None, None], yy - cy[:, None, None]
    R = r[:, None, None]
    masks = torch.stack([
        (dx**2 + dy**2 <= R**2),                                            # disc
        (dx.abs() <= R * 0.8) & (dy.abs() <= R * 0.8),                      # square
        ((dx**2 + dy**2 <= R**2) & (dx**2 + dy**2 >= (R * 0.55)**2)),       # ring
        ((dx.abs() <= R * 0.25) | (dy.abs() <= R * 0.25)) & (dx.abs() <= R) & (dy.abs() <= R),  # cross
    ], 1)[torch.arange(n), y].float()
    bg = torch.rand(n, 3, 1, 1, generator=g)
    fg = (bg + 0.4 + 0.4 * torch.rand(n, 3, 1, 1, generator=g)) % 1.0      # foreground differs from background
    x = bg + (fg - bg) * masks[:, None] + 0.2 * torch.randn(n, 3, 32, 32, generator=g)
    return x, y

Xtr, ytr = shapes(6000, 1); Xva, yva = shapes(2000, 2)
mean, std = Xtr.mean((0, 2, 3), keepdim=True), Xtr.std((0, 2, 3), keepdim=True)   # stats from TRAIN only
Xtr, Xva = (Xtr - mean) / std, (Xva - mean) / std

def augment(x, g):                    # random crop with 4-pixel padding + horizontal flip, on the batch
    n = x.shape[0]
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = torch.randint(0, 9, (2,), generator=g).tolist()
    x = x[:, :, i:i + 32, j:j + 32]
    flip = torch.rand(n, generator=g) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)

def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
model = nn.Sequential(block(3, 16), nn.MaxPool2d(2), block(16, 32), nn.MaxPool2d(2), block(32, 64),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 4))
print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

epochs, B = 5, 64
steps = epochs * math.ceil(len(Xtr) / B)
decay = [p for p in model.parameters() if p.ndim > 1]                   # conv/linear weights
no_decay = [p for p in model.parameters() if p.ndim <= 1]               # BN gains/shifts, biases
opt = torch.optim.SGD([{"params": decay, "weight_decay": 5e-4}, {"params": no_decay, "weight_decay": 0}],
                      lr=0.1, momentum=0.9, nesterov=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.2, total_steps=steps, pct_start=0.25)
crit = nn.CrossEntropyLoss(label_smoothing=0.1)

def evaluate():
    model.eval()
    with torch.no_grad():
        return (model(Xva).argmax(1) == yva).float().mean().item()

g = torch.Generator().manual_seed(3)
print(f"before training: val acc {evaluate():.3f}")
for ep in range(1, epochs + 1):
    model.train(); tot = correct = 0; loss_sum = 0.0
    perm = torch.randperm(len(Xtr), generator=g)
    for k in range(0, len(Xtr), B):
        idx = perm[k:k + B]
        x, y = augment(Xtr[idx], g), ytr[idx]
        out = model(x); loss = crit(out, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        loss_sum += loss.item() * len(idx); correct += (out.argmax(1) == y).sum().item(); tot += len(idx)
    print(f"epoch {ep}: train loss {loss_sum / tot:.3f}  train acc {correct / tot:.3f}  "
          f"val acc {evaluate():.3f}  lr now {sched.get_last_lr()[0]:.4f}")
```

```text
parameters: 23,956
before training: val acc 0.251
epoch 1: train loss 1.320  train acc 0.350  val acc 0.351  lr now 0.1829
epoch 2: train loss 0.967  train acc 0.644  val acc 0.471  lr now 0.1804
epoch 3: train loss 0.786  train acc 0.796  val acc 0.811  lr now 0.1096
epoch 4: train loss 0.667  train acc 0.886  val acc 0.837  lr now 0.0324
epoch 5: train loss 0.599  train acc 0.934  val acc 0.930  lr now 0.0000
```

Read the log the way you would read a real one. The learning rate rises during the first quarter and falls to zero at the end. Validation accuracy goes from chance (0.25) to 0.93. While the learning rate is high it trails training accuracy and jumps around — 0.47 against 0.64 in epoch 2 here — because BatchNorm's running statistics chase weights that are still moving fast; run the script on another CPU and these early epochs are the numbers that move most. It catches up and steadies as the rate anneals, which is the payoff of the decay phase seen in Chapter 5. Training accuracy is measured on augmented batches with the weights changing during the epoch, so it is a rough guide only. With label smoothing at 0.1 the training loss cannot go below about 0.35 nats for four classes (the entropy of the smoothed target), so a loss that plateaus near there is finished, not stuck.

## Making it fast on one GPU

On a modern GPU a small CNN is rarely compute-bound out of the box. The usual order of fixes, with the chapter that explains each:

1. **Feed the GPU.** Enough `num_workers`, `pin_memory=True`, `non_blocking=True` copies, `persistent_workers`; if the CPU still cannot decode and augment fast enough, move augmentation to the GPU or pre-decode the dataset into memory (Chapter 10). For CIFAR-sized data, the whole dataset fits in GPU memory and the data loader can disappear entirely.
2. **Lower precision.** BF16 autocast (FP16 with a gradient scaler on older GPUs) roughly doubles convolution throughput and halves activation memory (Chapter 11).
3. **Channels-last.** Tensor-core convolutions want NHWC; with NCHW tensors cuDNN inserts transposes (below).
4. **Compile.** `torch.compile` fuses BatchNorm, ReLU and residual adds into fewer kernels; `mode="max-autotune"` also tries kernel variants and CUDA graphs, which matters when kernels are small (Chapter 13).
5. **Bigger batch, if the critical batch allows it** — and scale the learning rate with it (Chapter 8).

{% include tech.html id="channels-last" %}

How far this goes: Keller Jordan's `airbench` reaches 94 % on CIFAR-10 in about 3.3 seconds on one A100, by combining a small purpose-built network, data kept on the GPU, a frozen whitening first layer initialised from the data's patch statistics, label smoothing, Nesterov SGD with a tuned schedule, a lookahead-style weight average, and flip test-time augmentation. Each trick is from this book; the craft is in combining them.

For larger images, **progressive resizing** trains at low resolution first (cheap, with the network learning coarse features) and finishes at full resolution; because CNNs are trained on random crops that make objects look larger than they do in centred test images, testing at a slightly *higher* resolution than training improves accuracy (Touvron et al., 2019).

{% include tech.html id="progressive-resize" %}

## Fine-tuning a pretrained network

Most real vision models are not trained from scratch: you start from a backbone pretrained on ImageNet or on billions of images (Chapter 38) and adapt it. The rules differ from training from scratch:

- **Replace the head** with a freshly initialised linear layer for the new classes. Optionally train only the head for an epoch first (linear probing), so the random head's large gradients do not wreck the backbone; then unfreeze everything (Kumar et al., 2022).
- **Use a learning rate 10–100× smaller** than from scratch, with warmup; layer-wise decay (smaller rates for earlier layers) helps ViTs.
- **Small per-GPU batches?** Put BatchNorm layers in eval mode (frozen statistics) or replace them, rather than estimating statistics from 2–8 images (Chapter 8).
- **Match the pretraining preprocessing** — the same normalisation constants and resolution, or the features shift.
- **Few epochs.** Overfitting and forgetting arrive quickly on small datasets; watch validation accuracy and keep the best checkpoint (Chapter 7).

## Key Takeaways

- The single-GPU CNN recipe: normalised inputs, crop-and-flip augmentation, Nesterov SGD, OneCycle (or warmup + cosine), weight decay on weights only, label smoothing, BF16 autocast, channels-last, `torch.compile`.
- Step the scheduler every iteration; evaluate in `eval()` mode; tune on a validation split, report on the test set once.
- Avoid `.item()` inside the loop; save the uncompiled module's `state_dict` along with optimizer and scheduler state.
- Speed comes from feeding the GPU first, then precision, layout and compilation; the CIFAR-10 speed records combine a dozen small tricks from Part I.
- Fine-tuning a pretrained backbone wants a new head, a much smaller learning rate, frozen BatchNorm statistics for small batches, and early stopping.

## Check Yourself

<details class="check"><summary>Your test accuracy is 10 % on CIFAR-10 although training accuracy is 95 %. Name the two most likely bugs.</summary><p>The model is still in train mode at evaluation (BatchNorm uses batch statistics — catastrophic with a single small or unshuffled test batch), or the test images are preprocessed differently from training (missing or different normalisation, wrong channel order). Also check that the labels are aligned.</p></details>

<details class="check"><summary>Why is weight decay not applied to BatchNorm parameters?</summary><p>BN gains and shifts are a few parameters that set the scale and offset after normalisation; shrinking them toward zero does not regularise the function in a useful way and can collapse the scale of each channel, fighting the normalisation. Weight matrices before BN are scale-invariant, so decaying them adjusts the effective learning rate instead (Chapter 7).</p></details>

<details class="check"><summary>OneCycleLR is configured with total_steps = 40 × len(train_dl), but you call sched.step() once per epoch. What happens?</summary><p>The schedule advances only 40 of its thousands of steps: the learning rate stays near its initial value for the whole run and never reaches the peak or anneals. Step the scheduler every iteration, or define it in epochs.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Deep Residual Learning for Image Recognition | He et al., 2016 | [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) | ResNet and the CIFAR variant |
| Bag of Tricks for Image Classification with CNNs | He et al., 2019 | [arXiv:1812.01187](https://arxiv.org/abs/1812.01187) | Zero-γ init, no-bias-decay, label smoothing, cosine |
| Accurate, Large Minibatch SGD | Goyal et al., 2017 | [arXiv:1706.02677](https://arxiv.org/abs/1706.02677) | Zero-initialised residual BN gain |
| Super-Convergence (one-cycle) | Smith & Topin, 2019 | [arXiv:1708.07120](https://arxiv.org/abs/1708.07120) | OneCycle schedule |
| 94% on CIFAR-10 in 3.29 Seconds on a Single GPU | Jordan, 2024 | [arXiv:2404.00498](https://arxiv.org/abs/2404.00498) | The airbench speed recipe |
| Fixing the train-test resolution discrepancy | Touvron et al., 2019 | [arXiv:1906.06423](https://arxiv.org/abs/1906.06423) | Test at higher resolution than training |
| Fine-Tuning can Distort Pretrained Features | Kumar et al., 2022 | [arXiv:2202.10054](https://arxiv.org/abs/2202.10054) | Linear probe, then fine-tune |
| PyTorch channels-last and AMP documentation | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html) | Memory format and autocast usage |
| torchvision transforms v2 | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/vision/stable/transforms.html) | Data augmentation API |

---

**Next:** [Chapter 10 — The Input Pipeline](10_input_pipeline.md) — keeping the GPU fed, from JPEGs on disk to token shards in object storage.

[← Back to Contents](./README.md)
