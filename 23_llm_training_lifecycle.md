---
title: "The LLM Training Lifecycle"
description: "The map of Part IV: how a language model goes from random weights to a deployed assistant — pre-training, mid-training and long-context extension, supervised fine-tuning, preference optimisation, reinforcement learning, distillation and quantisation-aware training — what each stage is for, its data, objective, learning rate and share of compute, how every objective is built from the same per-token log-probabilities, and the pipelines of Llama 3, DeepSeek-V3/R1 and Tülu 3."
related:
  - { id: lm-overview, why: "The language-modelling companion book's map of the same territory." }
  - { id: lm-pretrain, why: "Pre-training from the modelling side." }
  - { id: lm-posttrain, why: "Post-training from the modelling side." }
---

[← Back to Contents](./README.md)

# The LLM Training Lifecycle

> **The one-sentence version:** A modern language model is trained in stages — pre-training on trillions of tokens for knowledge and skill (over 90 % of compute), a mid-training phase that anneals on high-quality and long-context data, then post-training (supervised fine-tuning, preference optimisation and reinforcement learning) that shapes behaviour with a tiny fraction of the compute — and every stage optimises a variant of the same quantity: the log-probability of tokens.

Parts I–III treated training as one loop. For LLMs it is a pipeline of loops with different data, objectives and hyperparameters, each starting from the previous stage's checkpoint. This chapter is the map; Chapters 24–31 cover each stage, and Part V the stages that prepare a model for deployment.

<figure class="plate" data-plate="lifecycle"><div class="fig"></div><figcaption><span class="fg-no">Plate 23.1</span>The LLM training lifecycle. Pre-training builds a base model; mid-training anneals it on curated and long-context data; post-training turns it into an assistant with supervised examples, preferences and rewards. Distillation and quantisation-aware training produce smaller and cheaper variants for deployment.</figcaption></figure>

## The stages at a glance

| Stage | Data | Scale | Objective | Typical peak LR | Share of compute |
|---|---|---|---|---|---|
| Pre-training (Ch 24–25) | Filtered, deduplicated web, code, maths, books, multilingual | 2–40 T tokens | Next-token cross-entropy on everything | 1e-4 – 3e-4 (large models), higher for small | > 90 % |
| Mid-training / annealing (Ch 26) | Up-weighted high-quality, maths, code, synthetic, instruction-like data; long documents | 0.1–1 T tokens | Next-token cross-entropy, LR decaying to ~0 | decays from pre-training LR | a few % |
| Long-context extension (Ch 26) | Long documents, synthetic long tasks | 10–800 B tokens | Same, with longer sequences and adjusted RoPE | low | a few % |
| Supervised fine-tuning (Ch 27–28) | Prompt–response pairs, multi-turn chats, tool use | 10 K – 10 M examples | Cross-entropy on response tokens only | 1e-5 – 2e-5 full; 1e-4 – 2e-4 LoRA | < 1 % |
| Preference optimisation (Ch 29) | Chosen/rejected response pairs | 10 K – 1 M pairs | DPO-family losses, or a reward model + RL | 5e-7 – 5e-6 | < 1 % |
| Reinforcement learning (Ch 30) | Prompts with verifiable answers or reward models | 10 K – millions of rollouts | Policy gradient (PPO, GRPO and descendants) | ~1e-6 | small, but growing fast for reasoning models |
| Distillation (Ch 31) | Teacher outputs or logits | varies | KL to the teacher, or SFT on its samples | stage-dependent | varies |
| QAT / QAD (Ch 32–33) | A slice of pre- or post-training data | 1–100 B tokens | Task or distillation loss through fake quantisation | low | small |

Two contrasts run through the table. Pre-training is about **what the model knows**: it is where compute goes, and its data mix and scale decide capability. Post-training is about **how the model behaves** — following instructions, a chat format, refusing harmful requests, reasoning step by step — and changes the weights only slightly, which is why it needs small learning rates and is prone to undoing pre-training if pushed too hard ("alignment tax", forgetting).

The DeepSeek-V3 technical report gives the split concretely: 2,664 K H800 GPU-hours for pre-training, 119 K for context extension and 5 K for post-training — 95.5 %, 4.3 % and 0.2 %. Reasoning models change that balance: reinforcement learning with long rollouts now consumes a much larger share at the frontier, and several labs have said they expect RL compute to approach pre-training compute.

## One quantity, many objectives

Every stage computes, with a forward pass, the log-probability the model assigns to each token given the tokens before it, $\log \pi_\theta(x_t \mid x_{<t})$. The stages differ only in *which* tokens count and *how they are weighted*:

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
V, P = 50, 3                                                   # vocabulary size, prompt length
W = torch.randn(V, V) * 0.5                                    # a toy language model: next-token logits = W[token]
W_ref = W + 0.05 * torch.randn(V, V)                           # a frozen reference copy (used by DPO and RL)

def token_logps(W, seq):                                       # log p(x_t | x_<t) for t = 1 .. n-1
    return F.log_softmax(W[seq[:-1]], -1).gather(1, seq[1:, None]).squeeze(1)
def response_logp(W, seq):                                     # summed over the response tokens only
    return token_logps(W, seq)[P - 1:].sum()

prompt = torch.tensor([3, 17, 8])
chosen = torch.cat([prompt, torch.tensor([42, 5, 29, 11, 2])])
rejected = torch.cat([prompt, torch.tensor([7, 7, 7, 7, 2])])

lp = token_logps(W, chosen)
print(f"pre-training: mean NLL over all {len(lp)} predicted tokens     = {-lp.mean():.3f}")
print(f"SFT:          mean NLL over the {len(lp) - (P - 1)} response tokens only    = {-lp[P - 1:].mean():.3f}")
beta = 0.1
margin = (response_logp(W, chosen) - response_logp(W_ref, chosen)) - (response_logp(W, rejected) - response_logp(W_ref, rejected))
print(f"DPO:          -log σ(β · implicit reward margin)         = {-F.logsigmoid(beta * margin):.3f}")
group, rewards = [chosen, rejected, chosen, rejected], torch.tensor([1.0, 0.0, 1.0, 0.0])
adv = (rewards - rewards.mean()) / rewards.std()               # group-normalised advantages
pg = -sum(a * token_logps(W, s)[P - 1:].mean() for a, s in zip(adv, group)) / len(group)
print(f"RL (GRPO-style): -mean(advantage × response log-probs)  = {pg:.3f}")
```

```text
pre-training: mean NLL over all 7 predicted tokens     = 4.210
SFT:          mean NLL over the 5 response tokens only    = 4.241
DPO:          -log σ(β · implicit reward margin)         = 0.686
RL (GRPO-style): -mean(advantage × response log-probs)  = 0.194
```

- **Pre-training** maximises the log-probability of every token in the corpus.
- **SFT** does the same on curated responses, masking out the prompt.
- **DPO** raises the log-probability of a preferred response *relative to a reference model* and lowers that of a rejected one.
- **RL** weights each sampled response's log-probability by how much better than average its reward was — maximum likelihood on the model's own good samples, minus its bad ones.

Distillation (KL to a teacher's distribution) and QAD (the same, through a quantised student) are further weightings of the same quantity. Seeing them this way explains much of the engineering: the same model code, the same parallelism and the same kernels serve every stage, and what changes is the data pipeline, the masking, the reference models held in memory, and — for RL — a generation engine in the loop.

## What each stage needs from the infrastructure

| Stage | Models in memory | Distinctive systems problem |
|---|---|---|
| Pre-training | 1 | Scale: thousands of GPUs, N-D parallelism, fault tolerance (Part III) |
| Long-context | 1 | Activation memory: context parallelism, checkpointing |
| SFT | 1 | Packing variable-length conversations; loss masking |
| DPO | 2 (policy + frozen reference, or precomputed reference log-probs) | Paired batches |
| PPO | up to 4 (policy, reference, reward model, value model) | Generation inside the training loop |
| GRPO / RLVR | 2–3 (policy, reference, optional reward model) + inference engine | Fast rollouts, weight sync to the generator, long-tail generation lengths |
| Distillation | 2 (student + teacher) | Teacher inference cost; logit storage or on-the-fly teacher |

## Published pipelines

**Llama 3 (Meta, 2024).** Pre-training on about 15.6 T tokens at 8K context; long-context extension in six stages to 128K over about 800 B tokens; a final annealing on the last 40 M tokens with the learning rate decayed to zero and high-quality data up-weighted, with checkpoint averaging. Post-training in six rounds, each consisting of a reward model, rejection sampling (best of several samples from the current model, judged by the reward model), SFT on the selected samples, and DPO.

**DeepSeek-V3 and R1 (DeepSeek, 2024–25).** V3: 14.8 T tokens of pre-training with an MoE architecture and FP8 training, two context-extension stages (32K, then 128K), SFT on 1.5 M examples, and RL. R1-Zero applied GRPO with rule-based rewards (answer correctness and format) directly to the base model, and reasoning behaviour — long chains of thought, self-verification — emerged from RL alone. R1 added a small "cold-start" SFT set for readability, then reasoning RL, then rejection sampling to build a ~800 K-sample SFT set, then a final RL stage for all scenarios; smaller models were distilled from R1's outputs.

**Tülu 3 (AI2, 2024).** A fully open recipe for post-training: SFT on a curated mix of about 940 K examples, DPO on on-policy preference pairs, and **RLVR** — reinforcement learning with verifiable rewards on maths and instruction-following prompts. OLMo 2 and OLMo 3 publish the matching pre- and mid-training stages, data and checkpoints, which makes them the best reference for reproducing a complete lifecycle.

## Key Takeaways

- Pre-training (knowledge) takes > 90 % of compute; mid-training anneals on curated and long-context data; post-training (behaviour) uses < 1 % classically, more for RL-trained reasoning models.
- Every objective is a weighting of the same per-token log-probabilities: all tokens (pre-training), response tokens (SFT), relative to a reference (DPO), weighted by advantage (RL), matched to a teacher (distillation).
- Learning rates fall by orders of magnitude from pre-training to RL; post-training changes weights slightly and can easily undo pre-training if pushed.
- Each stage brings its own systems problem: scale, sequence length, packing, multiple models in memory, and generation inside the training loop.
- Llama 3, DeepSeek-V3/R1 and Tülu 3/OLMo publish complete pipelines worth studying.

## Check Yourself

<details class="check"><summary>Why does SFT use a learning rate about ten times smaller than pre-training?</summary><p>SFT starts from a model that already knows most of what it needs and trains on a small dataset; large updates would overfit the small data and overwrite pre-trained knowledge (forgetting). It only needs to shift behaviour — format, style, instruction following — which small updates achieve.</p></details>

<details class="check"><summary>What makes RL training of language models a different systems problem from SFT?</summary><p>The training data is generated by the model being trained, inside the loop: every step needs fast autoregressive generation of many long responses (an inference engine), reward computation, and synchronisation of updated weights back to the generator. Generation dominates the time, and response lengths vary widely.</p></details>

<details class="check"><summary>DeepSeek-V3 spent 0.2 % of its GPU-hours on post-training. Why can such a small stage change the model's behaviour so much?</summary><p>Post-training does not have to teach knowledge — pre-training did that. It selects and reinforces behaviours the base model can already produce (following an instruction, using a format, reasoning step by step), which requires only small, targeted changes to the weights and relatively few examples.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Complete pre- and post-training pipeline |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | GPU-hours by stage, MoE + FP8 pipeline |
| DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | DeepSeek-AI, 2025 | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | R1-Zero, cold start, multi-stage RL, distillation |
| Tülu 3: Pushing Frontiers in Open Language Model Post-Training | Lambert et al. (AI2), 2024 | [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) | SFT → DPO → RLVR |
| 2 OLMo 2 Furious | OLMo Team (AI2), 2024 | [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | Open pre-training and mid-training |
| Training language models to follow instructions with human feedback (InstructGPT) | Ouyang et al. (OpenAI), 2022 | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | The SFT → reward model → PPO template |
| Qwen3 Technical Report | Qwen Team, 2025 | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) | 36 T-token pre-training, thinking/non-thinking post-training |

---

**Next:** [Chapter 24 — Pre-Training at Scale](24_pretraining_at_scale.md) — the recipe for the stage that takes most of the compute.

[← Back to Contents](./README.md)
