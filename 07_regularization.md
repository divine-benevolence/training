---
title: "Regularization & Generalization"
description: "Why a network that can memorise anything still generalises, and how to help it: the memorisation timeline under label noise and early stopping, weight decay and what it really does to normalised layers, dropout and stochastic depth, data augmentation from crops to RandAugment, Mixup and CutMix, weight averaging (EMA), and why LLM pre-training needs almost none of this."
related:
  - { id: vision, why: "Augmentation pipelines for vision models." }
  - { id: evals, why: "Measuring generalisation without fooling yourself." }
  - { id: lm-data, why: "For LLMs, data quality and deduplication do the regularising." }
---

[← Back to Contents](./README.md)

# Regularization & Generalization

> **The one-sentence version:** Over-parameterised networks can memorise any training set, even random labels, yet they learn the simple, general patterns first and the idiosyncratic ones later — regularisation (weight decay, dropout, augmentation, averaging) slows the memorisation and early stopping catches the model before it finishes.

The goal of training is low loss on data the model has not seen. A ResNet-50 has 25 M parameters and ImageNet 1.28 M images; Zhang et al. (2017) showed such networks reach zero training error on ImageNet with the labels *randomly shuffled*. Capacity is not what prevents overfitting. What does is a mix of the optimizer's implicit preferences, explicit regularisers, more (or augmented) data, and stopping at the right time.

## The memorisation timeline

Train a wide MLP on a small dataset where 20 % of the training labels have been flipped, and watch three numbers: accuracy on the training examples whose labels are correct, how many of the *wrong* labels the network has learned to reproduce, and accuracy on a clean validation set.

```python
import torch
torch.manual_seed(0)
d, n = 10, 500
def make(m, seed, noise):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(m, d, generator=g)
    y = ((X[:, 0] + X[:, 1] - 0.5 * X[:, 2] ** 2 + 0.3) > 0).long()
    flip = torch.rand(m, generator=g) < noise
    return X, torch.where(flip, 1 - y, y), flip
Xtr, ytr, noisy = make(n, 1, 0.2)            # 20 % of training labels are wrong
Xva, yva, _ = make(5000, 2, 0.0)              # clean validation set

def run(wd=0.0, p=0.0):
    torch.manual_seed(3)
    m = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Dropout(p),
                            torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(p), torch.nn.Linear(256, 2))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
    g = torch.Generator().manual_seed(4)
    for s in range(1, 3001):
        m.train(); i = torch.randint(0, n, (50,), generator=g)
        loss = torch.nn.functional.cross_entropy(m(Xtr[i]), ytr[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if s in (100, 300, 1000, 3000):
            m.eval()
            with torch.no_grad():
                pr = m(Xtr).argmax(1)
                clean = (pr[~noisy] == ytr[~noisy]).float().mean().item()
                memo = (pr[noisy] == ytr[noisy]).float().mean().item()
                val = (m(Xva).argmax(1) == yva).float().mean().item()
            print(f"  step {s:4d}: clean-label train acc {clean:.3f}   wrong labels memorised {memo:.3f}   val acc {val:.3f}")

print("no regularisation"); run()
print("dropout 0.5 + weight decay 1.0"); run(wd=1.0, p=0.5)
```

```text
no regularisation
  step  100: clean-label train acc 0.942   wrong labels memorised 0.281   val acc 0.846
  step  300: clean-label train acc 0.981   wrong labels memorised 0.798   val acc 0.808
  step 1000: clean-label train acc 1.000   wrong labels memorised 1.000   val acc 0.793
  step 3000: clean-label train acc 1.000   wrong labels memorised 1.000   val acc 0.786
dropout 0.5 + weight decay 1.0
  step  100: clean-label train acc 0.920   wrong labels memorised 0.247   val acc 0.850
  step  300: clean-label train acc 0.927   wrong labels memorised 0.292   val acc 0.866
  step 1000: clean-label train acc 0.978   wrong labels memorised 0.483   val acc 0.834
  step 3000: clean-label train acc 0.993   wrong labels memorised 0.831   val acc 0.817
```

Three lessons, all of which hold for large models:

1. **Simple patterns are learned first.** By step 100 the network gets 94 % of the clean labels right while reproducing only 28 % of the wrong ones — it is fitting the rule, not the examples (Arpit et al., 2017).
2. **Memorisation comes later and costs validation accuracy.** Without regularisation the wrong labels go from 28 % to 80 % memorised between steps 100 and 300, and validation accuracy drops from 0.846 to 0.808; by step 1000 every wrong label is reproduced.
3. **Regularisation slows memorisation; it does not stop it.** With dropout and weight decay only 48 % of the wrong labels are memorised at step 1000, and the best validation accuracy is higher (0.866 at step 300 against 0.846) — but memorisation keeps climbing (83 % by step 3000) and validation accuracy slides with it. **Early stopping** on a validation metric is the regulariser that captures the peak; keep the best checkpoint, not the last.

## Weight decay

Weight decay shrinks every weight by a factor $(1-\eta\lambda)$ each step (decoupled, as in AdamW — Chapter 4). For a plain network it penalises large weights and so prefers smoother functions. In a network with normalisation layers, its main effect is subtler: a weight matrix followed by BatchNorm or LayerNorm is **scale-invariant** — multiplying it by 10 changes nothing downstream — so decay cannot change the function directly. What it changes is the *effective learning rate*: the gradient of a scale-invariant weight is orthogonal to the weight and inversely proportional to its norm, so smaller weights take relatively larger steps. Weight decay and the learning rate together set an equilibrium weight norm, and with it the effective step size (van Laarhoven, 2017; Kosson et al., 2024).

{% include tech.html id="weight-decay" %}

Practical rules: apply decay to weight matrices and convolution kernels, not to biases, normalisation gains or (usually) embeddings; AdamW values are 0.05–0.1 for transformers; SGD values for CNNs are 1e-4 to 5e-4. Because $\eta\lambda$ is what matters, changing the learning rate changes the effective regularisation — another reason to sweep them together.

## Dropout and stochastic depth

**Dropout** zeroes each activation with probability $p$ during training and scales the survivors by $1/(1-p)$, so the network cannot rely on any single unit; at evaluation it is switched off. It was essential for AlexNet-era networks and early transformers (0.1 in the original Transformer and BERT). **Stochastic depth** (DropPath) drops whole residual branches per example, which regularises very deep networks and shortens the expected depth during training; DeiT and most ViT recipes use 0.1–0.4.

{% include tech.html id="dropout" %}

Modern LLM pre-training uses **no dropout**: with a single pass over trillions of tokens there is nothing to overfit, and dropout only slows learning. It reappears in fine-tuning on small datasets (LoRA dropout, Chapter 28).

## Data augmentation

The most effective regulariser for vision is more data, and augmentation manufactures it: random resized crops, horizontal flips, colour jitter, and for stronger regularisation automatic policies. **RandAugment** applies $N$ random operations from a fixed list at magnitude $M$ — two hyperparameters instead of a searched policy. **Mixup** trains on convex combinations of pairs of images *and* their labels; **CutMix** pastes a patch of one image into another and mixes the labels by area.

{% include tech.html id="randaugment" %}

{% include tech.html id="mixup" %}

```python
import torch
torch.manual_seed(0)
x = torch.randn(8, 3, 32, 32); y = torch.randint(0, 10, (8,))
lam = torch.distributions.Beta(0.8, 0.8).sample().item()   # DeiT uses alpha = 0.8 for Mixup
perm = torch.randperm(8)
x_mix = lam * x + (1 - lam) * x[perm]
y_soft = lam * torch.nn.functional.one_hot(y, 10) + (1 - lam) * torch.nn.functional.one_hot(y[perm], 10)
logits = torch.randn(8, 10)                                   # stand-in for model(x_mix)
loss = torch.nn.functional.cross_entropy(logits, y_soft)      # cross_entropy accepts soft targets
print(f"lambda = {lam:.3f}; example soft target: {[round(v, 3) for v in y_soft[0].tolist() if v > 0]}")
print(f"loss with soft targets: {loss.item():.4f}")
```

```text
lambda = 0.269; example soft target: [0.731, 0.269]
loss with soft targets: 2.5968
```

Augmentation changes what "an epoch" means — with strong augmentation the network rarely sees the same input twice — so recipes with heavy augmentation train for longer (DeiT: 300 epochs). It also has to happen somewhere: CPU-side augmentation is a classic data-loader bottleneck (Chapter 10).

## Averaging weights

The iterates of SGD bounce around a valley floor; their **average** sits closer to the bottom. An exponential moving average of the weights (EMA, $\bar\theta \leftarrow \beta\bar\theta + (1-\beta)\theta$ with $\beta$ ≈ 0.999–0.9999) is evaluated instead of the raw weights. It is standard in diffusion models, semi-supervised learning, many vision recipes and self-supervised methods (where the EMA network is the teacher, Chapter 38). Stochastic Weight Averaging (SWA) takes a uniform average of checkpoints from the end of training; Llama 3 averaged checkpoints from its final annealing phase.

{% include tech.html id="ema" %}

```python
import torch
torch.manual_seed(0)
n, d = 4096, 32
X = torch.randn(n, d); y = X @ torch.randn(d) + 0.5 * torch.randn(n)
w_opt = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze(1)
excess = lambda w: ((X @ w - y) ** 2).mean().item() / 2 - ((X @ w_opt - y) ** 2).mean().item() / 2
w = torch.zeros(d); ema = w.clone()
g = torch.Generator().manual_seed(1)
for step in range(1, 3001):
    i = torch.randint(0, n, (16,), generator=g)
    w -= 0.05 * X[i].T @ (X[i] @ w - y[i]) / 16          # constant learning rate: a noisy cloud
    ema.mul_(0.995).add_(w, alpha=0.005)                 # EMA of the iterates
    if step in (500, 3000):
        print(f"step {step}: raw weights excess loss {excess(w):.5f}   EMA weights {excess(ema):.5f}")
```

```text
step 500: raw weights excess loss 0.00446   EMA weights 0.17850
step 3000: raw weights excess loss 0.00791   EMA weights 0.00056
```

Two things show. At step 500 the EMA is *worse*: with $\beta = 0.995$ it averages over roughly $1/(1-\beta) = 200$ steps and is still dragged toward its zero initialisation — the same bias Adam corrects in its moments (Chapter 4), which is why EMA implementations warm $\beta$ up or start the average late. By step 3000 the raw iterate is still bouncing in its noise cloud while the EMA is 14× closer to the optimum. That is the same noise floor a learning-rate decay removes (Chapter 5) — averaging and annealing are two routes to the same place, and can be combined.

## Generalisation at scale

For LLM pre-training, the picture inverts. The corpus is so large that most tokens are seen once; training loss and validation loss are almost identical, and the levers are data quality, deduplication and mixture (the "regularisation" happens in the data pipeline). When unique data runs out, repeating it is nearly as good as fresh data for up to about four epochs, after which returns diminish quickly (Muennighoff et al., 2023). Overfitting returns in **fine-tuning**, where datasets are thousands rather than trillions of examples: there it shows up as memorised responses and as **forgetting** of pre-trained abilities, and the regularisers are a small learning rate, few epochs, LoRA's low rank (Chapter 28) and a KL penalty to the reference model in RL (Chapter 29).

## Key Takeaways

- Networks can memorise anything, but they learn general patterns first; validation accuracy peaks before memorisation completes. Early stopping (keep the best checkpoint) captures that peak.
- Weight decay prefers small weights; with normalisation layers its main effect is on the effective learning rate. Decay matrices, not norms or biases.
- Dropout and stochastic depth regularise small-data and very deep models; LLM pre-training uses none.
- Augmentation is the strongest vision regulariser — crops and flips, RandAugment, Mixup, CutMix — and needs longer training.
- Averaging weights (EMA, SWA, checkpoint averaging) removes much of the SGD noise floor at no training cost.
- At LLM scale, data quality and repetition limits replace classic regularisation; overfitting returns in fine-tuning.

## Check Yourself

<details class="check"><summary>Why can't weight decay change the function computed by a linear layer followed by LayerNorm, and what does it change instead?</summary><p>LayerNorm removes the scale of its input, so scaling the weights leaves the output unchanged. Decay shrinks the weight norm, and since the gradient of a scale-invariant weight is inversely proportional to its norm, the relative size of each update — the effective learning rate — grows.</p></details>

<details class="check"><summary>Your validation loss rises after epoch 12 of 50 while training loss keeps falling. Name two things to do.</summary><p>Keep the epoch-12 checkpoint (early stopping), and add or strengthen regularisation — augmentation, weight decay, dropout — or get more data; also check the learning-rate schedule, since a decay that starts late can postpone the peak.</p></details>

<details class="check"><summary>Why is an EMA of the weights better than the final weights at a constant learning rate?</summary><p>At a constant learning rate the iterate wanders in a noise cloud around the minimum; averaging many correlated-but-different iterates cancels much of that noise, landing closer to the cloud's centre.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Understanding deep learning requires rethinking generalization | Zhang et al., 2017 | [arXiv:1611.03530](https://arxiv.org/abs/1611.03530) | Networks memorise random labels |
| A Closer Look at Memorization in Deep Networks | Arpit et al., 2017 | [arXiv:1706.05394](https://arxiv.org/abs/1706.05394) | Simple patterns learned before noise |
| Dropout | Srivastava et al., 2014 | [JMLR](https://jmlr.org/papers/v15/srivastava14a.html) | Dropout |
| Deep Networks with Stochastic Depth | Huang et al., 2016 | [arXiv:1603.09382](https://arxiv.org/abs/1603.09382) | Stochastic depth |
| L2 Regularization versus Batch and Weight Normalization | van Laarhoven, 2017 | [arXiv:1706.05350](https://arxiv.org/abs/1706.05350) | Decay and scale-invariant weights |
| Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks | Kosson et al., 2024 | [arXiv:2305.17212](https://arxiv.org/abs/2305.17212) | Effective learning rate under weight decay |
| mixup: Beyond Empirical Risk Minimization | Zhang et al., 2018 | [arXiv:1710.09412](https://arxiv.org/abs/1710.09412) | Mixup |
| CutMix | Yun et al., 2019 | [arXiv:1905.04899](https://arxiv.org/abs/1905.04899) | CutMix |
| RandAugment | Cubuk et al., 2020 | [arXiv:1909.13719](https://arxiv.org/abs/1909.13719) | Two-parameter augmentation policy |
| Averaging Weights Leads to Wider Optima and Better Generalization (SWA) | Izmailov et al., 2018 | [arXiv:1803.05407](https://arxiv.org/abs/1803.05407) | Weight averaging |
| Training data-efficient image transformers (DeiT) | Touvron et al., 2020 | [arXiv:2012.12877](https://arxiv.org/abs/2012.12877) | Heavy augmentation recipe for ViTs |
| Scaling Data-Constrained Language Models | Muennighoff et al., 2023 | [arXiv:2305.16264](https://arxiv.org/abs/2305.16264) | Up to ~4 epochs of repetition is nearly free |

---

**Next:** [Chapter 8 — Batch Size & Gradient Noise](08_batch_size_and_gradient_noise.md) — how big a batch should be, and what changes when it grows.

[← Back to Contents](./README.md)
