---
title: "Pre-Training at Scale"
description: "The stage that takes most of the compute: a tiny GPT pre-trained from scratch on a CPU with the real recipe, the architecture defaults that make large runs stable and fast, published hyperparameters from GPT-2 to Llama 3 405B, sequence packing with document masking, multi-token prediction, data and tokens per parameter, and what to watch while a pre-training run is in flight."
related:
  - { id: lm-pretrain, why: "Pre-training objectives and data from the modelling side." }
  - { id: lm-data, why: "Building the trillion-token corpus." }
  - { id: lm-architecture, why: "The transformer variants referred to here." }
---

[← Back to Contents](./README.md)

# Pre-Training at Scale

> **The one-sentence version:** Pre-training is next-token prediction on trillions of tokens with a well-worn recipe — a pre-norm decoder-only transformer with RMSNorm, SwiGLU, RoPE and grouped-query attention, AdamW with β₂ = 0.95 and weight decay 0.1, warmup then cosine or WSD decay, gradient clipping at 1.0, BF16 with packed full-length sequences — run on thousands of GPUs for months, where most of the work is keeping it stable, fast and fed.

Nothing in pre-training is exotic. Its difficulty is scale: a 405B-parameter model trained on 15.6 T tokens costs about $6 \times 405\text{B} \times 15.6\text{T} \approx 3.8 \times 10^{25}$ FLOPs — months on 16,000 GPUs — so the recipe must work the first time, and small inefficiencies cost millions.

## A pre-training run you can watch

The whole recipe, shrunk until it runs on a CPU: a decoder-only transformer with RMSNorm and causal attention, trained on a stream of text (here, sums written as `a+b=c` with the answer digits reversed, so that the model produces the least significant digit first) by sampling random windows, with AdamW (β₂ = 0.95), decay on matrices only, linear warmup, cosine decay to 10 % and clipping at 1.0. Accuracy is measured on 100 sums the model has never seen.

<!-- check: rtol=0.5 -->
```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
line = lambda a, b: f"{a}+{b}={str(a + b)[::-1]}\n"            # answers reversed: low digit first
pairs = [(a, b) for a in range(100) for b in range(100)]
perm = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(0)).tolist()
test, train = [pairs[i] for i in perm[:500]], [pairs[i] for i in perm[500:]]
text = "".join(line(a, b) for a, b in train)                    # the "corpus": one long stream
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
V, T, d, L, H = len(chars), 24, 128, 2, 4

class Block(nn.Module):                                         # pre-norm block: RMSNorm → attention / MLP → residual
    def __init__(self):
        super().__init__(); self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)
    def forward(self, x):
        B_, T_, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B_, T_, 3, H, d // H).transpose(1, 3).unbind(2)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B_, T_, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))

class GPT(nn.Module):
    def __init__(self):
        super().__init__(); self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.ModuleList(Block() for _ in range(L))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, V, bias=False)
    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))

model = GPT()
print(f"{sum(p.numel() for p in model.parameters()):,} parameters, vocabulary {V}, {len(data):,} training characters")
steps, B, peak = 1200, 64, 3e-3
groups = [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.1},
          {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}]
opt = torch.optim.AdamW(groups, lr=peak, betas=(0.9, 0.95))
lr_at = lambda s: peak * min(1, (s + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))

def held_out_accuracy(problems):
    model.eval(); right = 0
    with torch.no_grad():
        for a, b in problems:
            ctx = [stoi[c] for c in f"{a}+{b}="]
            for _ in range(4):                                  # greedy decoding
                ctx.append(model(torch.tensor([ctx[-T:]]))[0, -1].argmax().item())
                if chars[ctx[-1]] == "\n":
                    break
            right += "".join(chars[i] for i in ctx).split("=")[1].strip() == str(a + b)[::-1]
    model.train(); return right / len(problems)

g = torch.Generator().manual_seed(1)
for s in range(steps + 1):
    if s % 200 == 0:
        print(f"step {s:4d}  lr {lr_at(s):.2e}  unseen sums correct {held_out_accuracy(test[:100]):4.0%}"
              + (f"  train loss {loss.item():.3f}" if s else ""))
    if s == steps:
        break
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=g)         # random windows of the stream
    x = torch.stack([data[i:i + T] for i in ix]); y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    for group in opt.param_groups:
        group["lr"] = lr_at(s)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
```

```text
400,256 parameters, vocabulary 13, 88,248 training characters
step    0  lr 3.00e-05  unseen sums correct   0%
step  200  lr 2.82e-03  unseen sums correct   0%  train loss 1.572
step  400  lr 2.33e-03  unseen sums correct  11%  train loss 1.422
step  600  lr 1.65e-03  unseen sums correct  65%  train loss 1.213
step  800  lr 9.75e-04  unseen sums correct  86%  train loss 1.164
step 1000  lr 4.81e-04  unseen sums correct  86%  train loss 1.172
step 1200  lr 3.00e-04  unseen sums correct  90%  train loss 1.165
```

The loss barely moves for the first few hundred steps, then drops as the model discovers how to add — and accuracy on sums it has never seen jumps from almost nothing to most of them. The loss cannot go much lower than this: the operands are random and unpredictable, so only the answer digits carry learnable signal. The same three phases appear in real pre-training: fast early learning of easy statistics, plateaus, and abrupt acquisition of particular skills (in-context learning appears in a similarly sudden "induction head" phase change; Olsson et al., 2022).

## Architecture defaults

Large runs converge on a small set of choices, mostly for stability and efficiency rather than quality:

| Choice | Default | Why it matters for training |
|---|---|---|
| Normalisation | Pre-norm RMSNorm (sometimes extra norms on attention/MLP outputs) | Stable gradients at depth (Chapter 6) |
| MLP | SwiGLU, hidden ≈ 8/3 × d (rounded to a multiple of 128–256) | Better quality per FLOP |
| Positions | RoPE, large base (500K–1M) | Extensible to long context (Chapter 26) |
| Attention | Grouped-query attention (8 KV heads) or multi-head latent attention | Smaller KV cache, cheaper long context |
| Biases | None | Fewer parameters, fewer instabilities |
| Logit stability | QK-norm and/or z-loss; logit soft-capping in some | Prevents attention/output logit growth (Chapters 3, 6) |
| Embeddings | Tied for small models, untied for large; vocabulary 128K–256K | Large vocabularies compress text better but add logits memory |
| Precision | BF16 compute with FP32 master weights; FP8 matmuls increasingly (Chapter 34) | Speed |

## Hyperparameters that have worked

| Run | Peak LR | Schedule | Batch | Other |
|---|---|---|---|---|
| GPT-2 124M (llm.c reproduction) | 6e-4 | 700-step warmup, cosine | 0.5 M tokens | wd 0.1, β₂ 0.95, clip 1.0 |
| GPT-3 175B | 0.6e-4 | Warmup over 375 M tokens, cosine to 10 % | Ramp 32 K → 3.2 M tokens | wd 0.1, β₂ 0.95, clip 1.0 |
| Llama 3 405B | 8e-5 | 8,000-step warmup, cosine to 8e-7 over 1.2 M steps | 4 M → 8 M → 16 M tokens | Annealing on final 40 M tokens |
| DeepSeek-V3 671B (MoE) | 2.2e-4 | Warmup 2 K steps, constant to 10 T tokens, cosine down to 2.2e-5, then lower | 3,072 → 15,360 sequences | wd 0.1, β₂ 0.95, MTP |

Peak learning rate falls with model size (μP and its descendants predict how — Chapter 36); AdamW's $\beta_2 = 0.95$ and clipping at 1.0 are nearly universal for LLMs, because the slow second-moment estimate of $\beta_2 = 0.999$ makes rare-token gradients produce destabilising updates (Chapter 14). The schedule has been shifting from cosine to **warmup–stable–decay** (Chapter 5), which allows extending a run, reusing the stable phase for several decay branches, and annealing on special data.

{% include recipe.html id="gpt2-124m" %}

## Sequence packing

Documents vary from a few tokens to hundreds of thousands. Padding each to the sequence length wastes compute; instead, documents are concatenated with end-of-document tokens and cut into full-length rows. Two refinements decide whether tokens from one document can see another's:

```python
import torch
docs = [[11, 12, 13, 1], [21, 22, 1], [31, 32, 33, 34, 35, 1], [41, 1], [51, 52, 53, 1]]   # token 1 = end of document
T, rows, cur = 8, [], []
for doc in docs:                                   # concatenate and cut into rows of T tokens
    for tok in doc:
        cur.append(tok)
        if len(cur) == T:
            rows.append(cur); cur = []
rows.append(cur + [0] * (T - len(cur)))           # only the final row needs padding
print("packed rows:", rows)

row = torch.tensor(rows[0])
doc_id = torch.cat([torch.tensor([0]), (row[:-1] == 1).long()]).cumsum(0)   # a new document after each EOD
starts = torch.cat([torch.tensor([0]), (row[:-1] == 1).nonzero().flatten() + 1])
positions = torch.arange(T) - starts[doc_id]                                # restart positions per document
mask = (doc_id[:, None] == doc_id[None, :]) & torch.ones(T, T, dtype=torch.bool).tril()
print("row 0 document ids:", doc_id.tolist(), "  positions:", positions.tolist())
print("document-causal mask (■ = may attend):")
for r in mask.tolist():
    print("   " + "".join("■" if m else "·" for m in r))
```

```text
packed rows: [[11, 12, 13, 1, 21, 22, 1, 31], [32, 33, 34, 35, 1, 41, 1, 51], [52, 53, 1, 0, 0, 0, 0, 0]]
row 0 document ids: [0, 0, 0, 0, 1, 1, 1, 2]   positions: [0, 1, 2, 3, 0, 1, 2, 0]
document-causal mask (■ = may attend):
   ■·······
   ■■······
   ■■■·····
   ■■■■····
   ····■···
   ····■■··
   ····■■■·
   ·······■
```

Without the mask, attention is causal across the whole row and later documents attend to unrelated earlier ones. With a block-diagonal **document mask** and positions that restart at each document, every token sees only its own document. Llama 3 uses document masking; it matters more at long sequence lengths, where many short documents share a row, and FlexAttention or variable-length FlashAttention kernels make it free in compute. Splitting long documents across rows is fine for pre-training; some recipes instead pack with a bin-packing heuristic that avoids splitting.

{% include tech.html id="seq-packing" %}

## Multi-token prediction

Next-token prediction gives one learning signal per position. **Multi-token prediction** (MTP) adds heads that predict tokens 2, 3, … positions ahead from the same hidden state (Gloeckle et al., 2024), or — in DeepSeek-V3 — small sequential modules that predict the next-next token while keeping the causal chain. The extra loss (weighted 0.1–0.3) densifies the training signal and improved benchmark scores in both reports; at inference the MTP modules can be dropped or used as a draft model for speculative decoding.

{% include tech.html id="mtp" %}

## Data and the number of tokens

Data quality dominates. Filtering (classifier-based quality scores, heuristics), deduplication (exact and fuzzy, at document and line level), decontamination against benchmarks, and the mixture of web, code, maths, books and multilingual data decide what a given compute budget buys; the language-modelling companion covers them in depth. The quantity of data is a planning decision covered by scaling laws (Chapter 25): compute-optimal training uses about 20 tokens per parameter, but models intended for heavy inference are trained far beyond that — Llama 3 8B on 15 T tokens, nearly 1,900 per parameter — because a smaller model trained longer is cheaper to serve.

## Watching a pre-training run

- **Training loss**, overall and per data source; spikes (Chapter 14).
- **Validation loss** on held-out data from each source, and on fixed reference sets (for example, curated web text and code) that do not change when the mixture does.
- **Downstream evaluations** on intermediate checkpoints — few-shot benchmarks chosen to be informative early (multiple-choice by log-likelihood rather than generation, which only becomes meaningful later).
- **Gradient norm, update norms, attention and output logit statistics** for early warning.
- **Throughput and MFU**, per-rank step times (stragglers), and the interruption log (Chapter 22).

{% include recipe.html id="llama3-405b" %}

## Key Takeaways

- Pre-training is next-token cross-entropy on a packed stream; the recipe is AdamW (β₂ 0.95, wd 0.1), warmup + cosine or WSD, clipping 1.0, BF16, and a pre-norm RMSNorm/SwiGLU/RoPE/GQA transformer without biases.
- Capabilities can appear abruptly after plateaus, even in a toy run.
- Peak learning rate falls with model size; batch sizes ramp up; schedules are moving to WSD.
- Pack documents into full rows with document masks and restarted positions; only the last row is padded.
- Multi-token prediction adds denser supervision and a free speculative-decoding draft.
- Data quality and quantity are planning decisions; inference-heavy models train far past 20 tokens per parameter.

## Check Yourself

<details class="check"><summary>Why do LLM recipes use β₂ = 0.95 instead of Adam's default 0.999?</summary><p>With β₂ = 0.999 the second-moment estimate averages over ~1,000 steps. A parameter whose gradient was tiny for a long time (a rare token's embedding) has a small v, so when a large gradient finally arrives the normalised update is huge — a source of loss spikes. β₂ = 0.95 adapts within ~20 steps.</p></details>

<details class="check"><summary>A run packs documents without a document mask. What does the model learn that it should not, and when does it matter most?</summary><p>Tokens attend to unrelated preceding documents in the same row, so the model learns to use (or ignore) irrelevant context and to predict a document's start from another document. It matters most with long sequences and many short documents, and for long-context evaluations where cross-document attention patterns would be a distraction.</p></details>

<details class="check"><summary>Estimate the training compute for a 70B dense model trained on 15 T tokens, and the time on 8,192 H100s at 40 % MFU.</summary><p>C ≈ 6 × 70e9 × 15e12 = 6.3e24 FLOPs. Throughput = 8,192 × 989e12 × 0.4 ≈ 3.24e18 FLOP/s, so 6.3e24 / 3.24e18 ≈ 1.9e6 s ≈ 22 days, plus attention FLOPs and downtime.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Language Models are Unsupervised Multitask Learners (GPT-2) | Radford et al. (OpenAI), 2019 | [openai.com](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | The 124M configuration |
| Language Models are Few-Shot Learners (GPT-3) | Brown et al. (OpenAI), 2020 | [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) | Hyperparameters and batch ramp |
| llm.c — reproducing GPT-2 | Karpathy, 2024 | [GitHub](https://github.com/karpathy/llm.c/discussions/481) | 124M recipe on FineWeb |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | 405B recipe, document masking, annealing |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | MTP, MoE pre-training hyperparameters |
| Better & Faster Large Language Models via Multi-token Prediction | Gloeckle et al. (Meta), 2024 | [arXiv:2404.19737](https://arxiv.org/abs/2404.19737) | Multi-token prediction |
| In-context Learning and Induction Heads | Olsson et al. (Anthropic), 2022 | [arXiv:2209.11895](https://arxiv.org/abs/2209.11895) | Abrupt capability formation during training |
| Analysing The Impact of Sequence Composition on Language Model Pre-Training | Zhao et al., 2024 | [arXiv:2402.13991](https://arxiv.org/abs/2402.13991) | Document masking in packed sequences |
| GLU Variants Improve Transformer | Shazeer, 2020 | [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) | SwiGLU |
| GQA: Training Generalized Multi-Query Transformer Models | Ainslie et al. (Google), 2023 | [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) | Grouped-query attention |

---

**Next:** [Chapter 25 — Scaling Laws & Compute Planning](25_scaling_laws_and_compute.md) — how big a model, how many tokens, and what loss to expect.

[← Back to Contents](./README.md)
