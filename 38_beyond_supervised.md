---
title: "Beyond Supervised Learning"
description: "Training without labels or without central data: contrastive, masked and self-distillation pre-training and how they avoid collapse, image–text contrastive training (CLIP, SigLIP), diffusion and flow-matching training with a flow model trained and sampled here, classifier-free guidance and few-step distillation, federated averaging with client drift shown here, FedProx, SCAFFOLD and DP-SGD, and GANs and continual learning in brief."
related:
  - { id: vision, why: "Computer vision models these objectives produce." }
  - { id: models, why: "Architectures across generations, including diffusion transformers." }
  - { id: math, why: "The probability behind diffusion and contrastive losses." }
---

[← Back to Contents](./README.md)

# Beyond Supervised Learning

> **The one-sentence version:** The training loop does not care where the loss comes from — two views of the same image, a masked patch, noise added to data, or weights averaged from devices that never share their data — so self-supervised, generative and federated training reuse everything in this site, and differ in what they must guard against: collapse, slow sampling and client drift.

Most of this site has been about predicting a label or the next token. Three other families account for a large share of today's training compute and practice: self-supervised representation learning (vision backbones, image–text encoders), generative models of continuous data (image, video and audio diffusion), and federated learning (training where data cannot be centralised).

## Self-supervised representation learning

Without labels, the network needs a pretext task whose solution requires understanding the data. Three families dominate:

- **Contrastive** (SimCLR, MoCo; CLIP across modalities): embed two augmented views of the same image close together and views of different images far apart with the InfoNCE loss (Chapter 3). Needs many negatives — SimCLR used batches of 4,096, MoCo a queue of past embeddings from a momentum encoder.
- **Masked modelling** (BERT for text, MAE for images): hide part of the input and reconstruct it. MAE masks 75 % of image patches, encodes only the visible quarter (so pre-training is cheap) and reconstructs pixels with a light decoder.
- **Self-distillation** (BYOL, DINO, DINOv2): a student matches the outputs of a teacher that is an exponential moving average of the student, on different views. No negatives at all.

The failure mode common to all of them is **collapse**: the trivial solution of mapping every input to the same embedding satisfies "make views agree". Negatives prevent it in contrastive learning; masking makes it impossible in reconstruction; self-distillation relies on asymmetry — a predictor head and stop-gradient in BYOL, centring and sharpening of the teacher's outputs in DINO. Monitor the standard deviation of embeddings across a batch and their effective rank; a fall toward zero is collapse.

{% include tech.html id="ssl-joint" %}

Training characteristics differ from supervised runs: long schedules (hundreds of epochs on ImageNet-scale data), large batches with LARS or LAMB optimizers in the contrastive era (AdamW for ViTs), heavy augmentation as the main design choice, and EMA momentum schedules for teachers (for example 0.996 → 1 over training). The result is evaluated by **linear probing** (a linear classifier on frozen features) and fine-tuning on downstream tasks.

**Image–text contrastive training** (CLIP) pairs an image encoder with a text encoder and applies InfoNCE across a batch of image–caption pairs; CLIP trained on 400 M pairs with batches of 32,768. Because the softmax normalises over the whole batch, its cost and quality depend on batch size and on all-gathering embeddings across GPUs. SigLIP replaces the softmax with an independent sigmoid per pair, which removes the global normalisation, works well at smaller batches and shards more simply.

## Diffusion and flow matching

Diffusion models learn to reverse a gradual noising of the data. Training is supervised regression on synthetic targets: pick a data sample x₁, a noise sample x₀ and a random time t; mix them; ask the network to predict the noise (DDPM), the clean data, or a velocity. **Flow matching** and **rectified flow** take the straight line x_t = (1 − t)x₀ + t·x₁ and regress the constant velocity x₁ − x₀. Sampling integrates the learned velocity field from noise to data. Here a small network learns to turn a 2-D Gaussian into a ring of eight blobs:

```python
import math, torch, torch.nn as nn
torch.manual_seed(0)
centres = torch.tensor([[math.cos(a), math.sin(a)] for a in torch.arange(8) * math.pi / 4]) * 4
def data(n):                                                    # 8 Gaussian blobs on a ring of radius 4
    return centres[torch.randint(0, 8, (n,))] + 0.15 * torch.randn(n, 2)

net = nn.Sequential(nn.Linear(3, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for step in range(3000):                                        # flow matching: regress the straight-line velocity
    x1 = data(512)                                              # data
    x0 = torch.randn(512, 2)                                    # noise
    t = torch.rand(512, 1)
    xt = (1 - t) * x0 + t * x1                                  # a point on the line from noise to data
    loss = (net(torch.cat([xt, t], 1)) - (x1 - x0)).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

@torch.no_grad()
def sample(n, steps):                                           # integrate dx/dt = v(x, t) with Euler steps
    x = torch.randn(n, 2)
    for k in range(steps):
        t = torch.full((n, 1), k / steps)
        x = x + net(torch.cat([x, t], 1)) / steps
    return x
print("Euler steps   on a blob   modes covered")
for steps in (1, 2, 4, 16, 64):
    x = sample(4000, steps)
    d = torch.cdist(x, centres)
    near = d.min(1).values < 0.5
    modes = d.argmin(1)[near].unique().numel()
    print(f"{steps:>11}   {near.float().mean():9.0%}   {modes:>13}")
```

```text
Euler steps   on a blob   modes covered
          1          0%               0
          2         21%               8
          4         56%               8
         16         84%               8
         64         87%               8
```

At t = 0 the best velocity guess from any noise point is "toward the average of the data", so a single Euler step sends every sample to the centre of the ring, where there is no data at all. Straight lines from noise to the eight blobs cross each other, so the learned field is an average over directions and its trajectories are curved; following them takes several steps. With 16 steps, 84 % of samples land within 0.5 of a blob centre and all eight modes are covered. This is why diffusion models sample in tens of steps — and why reflow and consistency distillation, which straighten or shortcut the trajectories, are worth a training run of their own.

{% include tech.html id="diffusion-train" %}

What makes diffusion training work at scale:

- **The time (noise-level) distribution** matters as much as the architecture: uniform t wastes effort at levels that are trivial; EDM (Karras et al., 2022) samples log-normal noise levels, Stable Diffusion 3 a logit-normal t.
- **Latent diffusion**: train in the latent space of a pre-trained autoencoder (8× downsampled), not on pixels, for a large saving in compute.
- **Architecture**: U-Nets gave way to diffusion transformers (DiT) for large image and video models, bringing in all of the LLM scaling machinery of Parts III–IV.
- **Classifier-free guidance**: drop the conditioning (the caption) for about 10 % of training examples, so the same network learns conditional and unconditional velocities; at sampling time, extrapolate from the unconditional toward the conditional prediction for sharper, more prompt-faithful samples.
- **EMA of the weights** for evaluation and release, with a long averaging horizon; the raw weights sample visibly worse.
- **Few-step sampling** is a training problem: progressive distillation, consistency models and rectified-flow "reflow" train students that sample in one to four steps.

## Federated learning

When data cannot leave the devices or institutions that hold it — keyboards, phones, hospitals — training goes to the data. **Federated averaging** (McMahan et al., 2017) sends the current model to a set of clients, each trains locally for several steps on its own data, and the server averages the resulting weights. More local steps mean fewer communication rounds, which are the scarce resource. The catch appears when clients' data differ:

```python
import copy, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
K, D = 8, 20                                                    # 8 classes in 20 dimensions
means = 0.5 * torch.randn(K, D)
def make(n):
    y = torch.randint(0, K, (n,))
    return means[y] + torch.randn(n, D), y
X, Y = make(8000); Xte, Yte = make(4000)

def partition(iid, clients=8):
    if iid:
        return list(torch.randperm(len(Y)).chunk(clients))
    order = torch.argsort(Y * 10_000 + torch.randperm(len(Y)))  # sort by class: each client gets ~one class
    return list(order.chunk(clients))

def accuracy(m):
    with torch.no_grad(): return (m(Xte).argmax(1) == Yte).float().mean().item()

def fedavg(iid, local_steps, rounds=10):
    torch.manual_seed(1)
    server = nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, K))
    parts = partition(iid)
    for r in range(rounds):
        states = []
        for idx in parts:                                       # every client starts from the server's weights
            local = copy.deepcopy(server)
            opt = torch.optim.SGD(local.parameters(), lr=0.2)
            for _ in range(local_steps):
                b = idx[torch.randint(0, len(idx), (64,))]
                loss = F.cross_entropy(local(X[b]), Y[b])
                opt.zero_grad(); loss.backward(); opt.step()
            states.append(local.state_dict())
        avg = {k: torch.stack([s[k] for s in states]).mean(0) for k in states[0]}   # the server averages weights
        server.load_state_dict(avg)
    return accuracy(server)

print("local steps per round    IID clients    one-class clients")
for E in (1, 10, 50, 200):
    print(f"{E:>21}    {fedavg(True, E):11.3f}    {fedavg(False, E):17.3f}")
```

```text
local steps per round    IID clients    one-class clients
                    1          0.566                0.559
                   10          0.740                0.687
                   50          0.738                0.683
                  200          0.724                0.666
```

With one local step per round the split hardly matters (0.566 against 0.559, within sampling noise): averaging one step taken from the same weights is one step of SGD on the union of the clients' batches. With more local steps, IID clients reach about 0.74 in ten rounds, while clients holding one class each plateau about five points lower and get worse as local training lengthens. Each client's model drifts toward predicting its own class, and the average of drifted models is not the model the pooled data would have produced. Local steps save communication only while the drift stays small.

{% include tech.html id="fedavg" %}

Remedies for client drift and for the federated setting's other constraints:

- **FedProx** adds a proximal term μ/2·‖w − w_server‖² to each client's loss, limiting how far it drifts; **SCAFFOLD** corrects each client's updates with control variates estimating the difference between its gradient and the global one.
- **Server optimizers** (FedAdam, FedYogi; Reddi et al., 2020) treat the averaged update as a pseudo-gradient and apply momentum or Adam on the server — the same idea as DiLoCo's outer optimizer in Chapter 39.
- **Privacy**: secure aggregation lets the server see only the sum of client updates; differential privacy bounds what any single example can reveal. DP-SGD (Abadi et al., 2016) clips each example's gradient to a fixed norm and adds Gaussian noise before the update, with a privacy accountant tracking the budget ε; Opacus implements it for PyTorch with per-sample gradients.
- **Systems**: clients drop out, have different hardware and data sizes, and participate rarely; cross-device FL samples a small fraction of millions of devices per round, cross-silo FL involves a few reliable institutions (Flower, NVIDIA FLARE).

## Other regimes in brief

| Regime | What is different about training it |
|---|---|
| **GANs** | Two networks in a minimax game; stability tricks — spectral normalisation, two-timescale learning rates, R1 gradient penalties — matter more than the loss. Largely replaced by diffusion for image generation, still used as adversarial losses in tokenizers, super-resolution and one-step distillation. |
| **Continual learning** | Training on a stream of tasks without forgetting earlier ones: replay buffers of old data, regularisers such as EWC that penalise moving important weights, or parameter isolation (adapters per task). The same forgetting appears in LLM fine-tuning (Chapter 27). |
| **Classical RL** | PPO, SAC and world-model agents for robotics and games: the data distribution depends on the policy, environment simulation is the bottleneck, and seed variance is large. Chapter 30's systems problems first appeared here. |

## Key Takeaways

- Self-supervised learning replaces labels with pretext tasks — contrastive views, masked reconstruction, self-distillation — and must prevent representational collapse.
- CLIP-style image–text training is contrastive across a batch; SigLIP's sigmoid loss removes the global softmax.
- Diffusion and flow-matching training is regression to noise or velocity targets at random noise levels; sampling integrates the learned field, and quality depends on the number of steps unless a few-step student is distilled.
- Train diffusion with a good noise-level distribution, in a latent space, with condition dropout for guidance and EMA weights for release.
- FedAvg averages locally trained models; with non-IID clients, more local steps cause client drift — FedProx, SCAFFOLD and server optimizers correct it; secure aggregation and DP-SGD provide privacy.

## Check Yourself

<details class="check"><summary>Why can BYOL and DINO learn without negative examples when contrastive methods need them?</summary><p>Contrastive losses need negatives to make the trivial constant embedding costly. BYOL and DINO avoid collapse through asymmetry instead: the teacher is a slowly moving average of the student and receives no gradient, BYOL adds a predictor head on the student side, and DINO centres and sharpens the teacher's outputs so that neither a constant nor a uniform output is a stable solution. Collapse is still possible with bad settings, which is why embedding statistics are monitored.</p></details>

<details class="check"><summary>What does dropping the caption for 10 % of training examples buy a text-to-image diffusion model?</summary><p>The same network learns both the conditional and the unconditional velocity (or noise prediction). At sampling time, classifier-free guidance combines them, moving further in the direction the condition adds, which trades diversity for fidelity to the prompt without training a separate classifier.</p></details>

<details class="check"><summary>In FedAvg with one local step per round, IID and non-IID clients reach almost the same accuracy. Why?</summary><p>One SGD step from the same starting weights on each client, then averaging, is exactly one step of SGD on the union of the clients' mini-batches (averaging the updates equals averaging the gradients), so how the data are split does not matter beyond which examples happen to be sampled. Differences appear only with several local steps, when each client's trajectory curves towards its own local optimum before averaging.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| A Simple Framework for Contrastive Learning of Visual Representations (SimCLR) | Chen et al. (Google), 2020 | [arXiv:2002.05709](https://arxiv.org/abs/2002.05709) | Contrastive pre-training, large batches |
| Momentum Contrast (MoCo) | He et al. (Meta), 2019 | [arXiv:1911.05722](https://arxiv.org/abs/1911.05722) | Queue of negatives, momentum encoder |
| Bootstrap Your Own Latent (BYOL) | Grill et al. (DeepMind), 2020 | [arXiv:2006.07733](https://arxiv.org/abs/2006.07733) | Self-distillation without negatives |
| Emerging Properties in Self-Supervised Vision Transformers (DINO) | Caron et al. (Meta), 2021 | [arXiv:2104.14294](https://arxiv.org/abs/2104.14294) | Centring and sharpening |
| DINOv2 | Oquab et al. (Meta), 2023 | [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) | Self-supervised features at scale |
| Masked Autoencoders Are Scalable Vision Learners (MAE) | He et al. (Meta), 2021 | [arXiv:2111.06377](https://arxiv.org/abs/2111.06377) | 75 % masking, encoder on visible patches |
| Learning Transferable Visual Models From Natural Language Supervision (CLIP) | Radford et al. (OpenAI), 2021 | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) | Image–text contrastive training |
| Sigmoid Loss for Language Image Pre-Training (SigLIP) | Zhai et al. (Google), 2023 | [arXiv:2303.15343](https://arxiv.org/abs/2303.15343) | Pairwise sigmoid loss |
| Denoising Diffusion Probabilistic Models | Ho, Jain & Abbeel, 2020 | [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) | Noise-prediction training |
| Elucidating the Design Space of Diffusion-Based Generative Models (EDM) | Karras et al. (NVIDIA), 2022 | [arXiv:2206.00364](https://arxiv.org/abs/2206.00364) | Noise-level distribution, preconditioning |
| Flow Matching for Generative Modeling | Lipman et al. (Meta), 2022 | [arXiv:2210.02747](https://arxiv.org/abs/2210.02747) | Velocity regression |
| Flow Straight and Fast: Rectified Flow | Liu, Gong & Liu, 2022 | [arXiv:2209.03003](https://arxiv.org/abs/2209.03003) | Straight paths, reflow |
| High-Resolution Image Synthesis with Latent Diffusion Models | Rombach et al., 2021 | [arXiv:2112.10752](https://arxiv.org/abs/2112.10752) | Training in a latent space |
| Scalable Diffusion Models with Transformers (DiT) | Peebles & Xie, 2022 | [arXiv:2212.09748](https://arxiv.org/abs/2212.09748) | Transformer backbones for diffusion |
| Scaling Rectified Flow Transformers (Stable Diffusion 3) | Esser et al. (Stability AI), 2024 | [arXiv:2403.03206](https://arxiv.org/abs/2403.03206) | Logit-normal timestep sampling |
| Classifier-Free Diffusion Guidance | Ho & Salimans (Google), 2022 | [arXiv:2207.12598](https://arxiv.org/abs/2207.12598) | Condition dropout |
| Consistency Models | Song et al. (OpenAI), 2023 | [arXiv:2303.01469](https://arxiv.org/abs/2303.01469) | Few-step generation |
| Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg) | McMahan et al. (Google), 2017 | [arXiv:1602.05629](https://arxiv.org/abs/1602.05629) | Federated averaging |
| Federated Optimization in Heterogeneous Networks (FedProx) | Li et al., 2018 | [arXiv:1812.06127](https://arxiv.org/abs/1812.06127) | Proximal term against drift |
| SCAFFOLD | Karimireddy et al., 2019 | [arXiv:1910.06378](https://arxiv.org/abs/1910.06378) | Control variates for client drift |
| Adaptive Federated Optimization | Reddi et al. (Google), 2020 | [arXiv:2003.00295](https://arxiv.org/abs/2003.00295) | Server-side Adam |
| Deep Learning with Differential Privacy (DP-SGD) | Abadi et al. (Google), 2016 | [arXiv:1607.00133](https://arxiv.org/abs/1607.00133) | Per-example clipping and noise |
| Generative Adversarial Networks | Goodfellow et al., 2014 | [arXiv:1406.2661](https://arxiv.org/abs/1406.2661) | Adversarial training |
| Overcoming Catastrophic Forgetting in Neural Networks (EWC) | Kirkpatrick et al. (DeepMind), 2017 | [arXiv:1612.00796](https://arxiv.org/abs/1612.00796) | Continual learning |

---

**Next:** [Chapter 39 — The Frontier & What Comes Next](39_frontier.md) — training across data centres, merging models, and the open problems.

[← Back to Contents](./README.md)
