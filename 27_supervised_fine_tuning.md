---
title: "Supervised Fine-Tuning"
description: "Turning a base model into an assistant with demonstrations: chat templates and special tokens, training only on assistant tokens (shown token by token), loss normalisation across packed conversations, data — quality over quantity, synthetic data and rejection sampling — conservative hyperparameters, forgetting, the end-of-turn token, the Tülu 3 recipe, and the tools that run it."
related:
  - { id: lm-posttrain, why: "Instruction tuning from the modelling side." }
  - { id: lm-tokenization, why: "Special tokens and chat templates." }
  - { id: evals, why: "Measuring whether fine-tuning helped." }
---

[← Back to Contents](./README.md)

# Supervised Fine-Tuning

> **The one-sentence version:** SFT continues next-token training on curated conversations, formatted with a chat template and with the loss restricted to the assistant's tokens, at a learning rate ten times below pre-training for one to three epochs — and its outcome is decided far more by the quality and coverage of the examples than by any hyperparameter.

A base model continues text; it does not answer questions, follow formats or stop when it is done. Supervised fine-tuning (also called instruction tuning) teaches it to behave as an assistant by showing it examples of the behaviour. Mechanically it is the simplest post-training stage — the same loss as pre-training — which makes the details that differ the ones that matter.

## Chat templates and loss masking

A conversation is serialised into one token sequence with role markers and an end-of-turn token. The exact template (Llama 3's `<|start_header_id|>…<|eot_id|>`, ChatML's `<|im_start|>…<|im_end|>`, …) is part of the model: it must be identical in training and at inference, which is why tokenizers ship a `chat_template`. Then a label mask decides which tokens the loss counts:

```python
import torch, torch.nn.functional as F
conversation = [
    {"role": "system", "content": "You are concise."},
    {"role": "user", "content": "Capital of France?"},
    {"role": "assistant", "content": "Paris."},
    {"role": "user", "content": "And of Italy?"},
    {"role": "assistant", "content": "Rome."},
]
def render(messages):
    """A minimal chat template: a role header, the content, an end-of-turn marker."""
    pieces, trainable = [], []
    for m in messages:
        header = [f"<|{m['role']}|>"]
        body = m["content"].replace("?", " ?").replace(".", " .").split() + ["<|end|>"]
        pieces += header + body
        trainable += [False] * len(header) + [m["role"] == "assistant"] * len(body)   # assistant words + its end marker
    return pieces, trainable

pieces, trainable = render(conversation)
vocab = {t: i for i, t in enumerate(sorted(set(pieces)))}
ids = torch.tensor([vocab[t] for t in pieces])
labels = torch.where(torch.tensor(trainable), ids, torch.tensor(-100))   # -100 is cross_entropy's ignore_index
print(" ".join(f"[{t}]" if keep else t for t, keep in zip(pieces, trainable)))
torch.manual_seed(0)
logits = torch.randn(len(ids), len(vocab))                               # stand-in for model(ids)
loss = F.cross_entropy(logits[:-1], labels[1:], ignore_index=-100)      # position t predicts token t+1
print(f"{len(ids)} tokens in the sequence; the loss counts {(labels[1:] != -100).sum().item()} of them: {loss:.3f}")
```

```text
<|system|> You are concise . <|end|> <|user|> Capital of France ? <|end|> <|assistant|> [Paris] [.] [<|end|>] <|user|> And of Italy ? <|end|> <|assistant|> [Rome] [.] [<|end|>]
26 tokens in the sequence; the loss counts 6 of them: 2.988
```

The bracketed tokens are trained; everything else is context. Masking the prompt is the default because the goal is to model responses, not to learn to write user questions or system prompts (training on prompts too makes little difference for some data and hurts for others; Shi et al., 2024). Two details matter more than they look:

- **The end-of-turn token is trained.** It is how the model learns to stop. A template that forgets it, or a tokenizer whose end-of-sequence token is never in the labels, produces a model that rambles on into the next turn.
- **Multi-turn conversations train every assistant turn** in one pass, with all earlier turns as context.

{% include tech.html id="sft" %}

## Normalising the loss over packed conversations

SFT examples range from ten tokens to tens of thousands. They are packed into rows (Chapter 24, with document masks) or batched by length, and then the loss must be averaged. Averaging per sequence first, then over sequences, gives a short answer the same weight as a long one — each token of the short answer counts many times more. Summing over all trained tokens in the global batch and dividing by their count weights every token equally, which is what Tülu 3 found better; with gradient accumulation and data parallelism, divide by the *global* number of trained tokens, not the per-micro-batch count (Chapter 3). Hugging Face fixed exactly this bug in its gradient-accumulation path in 2024.

## Data decides

- **Quality over quantity.** LIMA (Zhou et al., 2023) fine-tuned a 65B model on 1,000 carefully written examples and got a capable assistant: the base model already has the knowledge, and SFT mostly teaches format and style. More data helps for skills (maths, code, tool use, other languages) — Tülu 3 used about 940 K examples, Llama 3 several million across rounds — but low-quality examples teach low-quality behaviour.
- **Coverage.** The mix should span the capabilities you want: general chat, instruction following with constraints, reasoning, maths, code, tool calls, multilingual, safety (refusing harmful requests while not over-refusing), and long-context examples if long context should survive.
- **Synthetic data.** Most SFT data is now generated by stronger models (distillation in data form, Chapter 31) and filtered — by verifiers for maths and code, by reward models or LLM judges for open-ended answers.
- **Rejection sampling.** Generate several responses per prompt from the current model, keep the best by a reward model or verifier, and train on them — the core of Llama 3's iterative post-training and of the step between R1's RL stages.
- **Decontamination.** Remove examples overlapping evaluation benchmarks; synthetic generators often reproduce them.

## Hyperparameters

Conservative settings work because SFT only nudges the model:

{% include recipe.html id="sft-full" %}

General ranges: full fine-tuning learning rate 1e-6 to 2e-5 (lower for larger models), linear or cosine decay with a short warmup, 1–3 epochs, batch of 64–512 sequences, no dropout, weight decay 0–0.1. LoRA uses 10× higher learning rates (Chapter 28). Watch validation loss on held-out conversations — it typically bottoms out within one to three epochs — but choose checkpoints on downstream evaluations, because a lower SFT loss does not always mean a better assistant.

## Forgetting and how to limit it

Fine-tuning on a narrow distribution degrades abilities not represented in it: maths drops after chat-only SFT, long-context ability after short-only SFT, multilingual ability after English-only data. Remedies: include data for every capability you care about; mix in a small fraction of pre-training-style data; keep learning rates low and epochs few; use parameter-efficient methods that change fewer weights (Chapter 28); and evaluate broadly after every run.

## Running it

SFT runs on the same infrastructure as everything else — FSDP or ZeRO-3 for a full fine-tune of 7–70B models on one to a few nodes. Common tools: Hugging Face TRL (`SFTTrainer`, with packing and assistant-only loss), torchtune, Axolotl, LLaMA-Factory, and NVIDIA NeMo; Open-Instruct publishes Tülu 3's exact code. Whatever the tool, check three things on a decoded batch before the run: the chat template matches the one used at inference, the label mask covers exactly the assistant tokens including end-of-turn, and packing does not let examples attend to each other.

## Key Takeaways

- SFT is next-token training on conversations formatted with the model's chat template; the loss counts assistant tokens only, including the end-of-turn token.
- Normalise by the number of trained tokens in the global batch; per-sequence averaging overweights short answers.
- Data quality and coverage dominate: a few thousand excellent examples teach format; skills need more; most data is now synthetic and filtered, often by rejection sampling.
- Conservative hyperparameters: LR ~1e-5 or lower, 1–3 epochs, short warmup, linear/cosine decay.
- Narrow SFT causes forgetting; cover all capabilities and evaluate broadly.

## Check Yourself

<details class="check"><summary>A fine-tuned model answers correctly but then continues with "User: …" and invents the next question. What is the likely cause?</summary><p>The end-of-turn token was not trained (masked out, missing from the template, or not mapped to the tokenizer's EOS), so the model never learned to stop; it continues the conversation pattern it saw. Make sure the assistant's end-of-turn token is in the labels and that inference stops on it.</p></details>

<details class="check"><summary>Why does SFT use the base model's knowledge rather than teach new knowledge?</summary><p>SFT runs on orders of magnitude fewer tokens than pre-training at a small learning rate; it can shift behaviour (format, style, which existing abilities to use) but cannot instil large amounts of new knowledge reliably — trying tends to increase hallucination about the new facts. Knowledge comes from pre-training and mid-training.</p></details>

<details class="check"><summary>With gradient accumulation of 8 micro-batches, each micro-batch's loss is averaged over its own trained tokens and the 8 losses are averaged. What goes wrong?</summary><p>Micro-batches with few trained tokens get the same weight as those with many, so tokens in short micro-batches count more — the result differs from training on the whole batch at once and depends on how examples fall into micro-batches. Sum token losses and divide by the total number of trained tokens across all micro-batches (and ranks).</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| Training language models to follow instructions with human feedback (InstructGPT) | Ouyang et al. (OpenAI), 2022 | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | SFT as the first post-training stage |
| LIMA: Less Is More for Alignment | Zhou et al. (Meta), 2023 | [arXiv:2305.11206](https://arxiv.org/abs/2305.11206) | 1,000 curated examples |
| Tülu 3 | Lambert et al. (AI2), 2024 | [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) | SFT mix, sum-over-tokens loss, hyperparameters |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Rejection sampling, iterative rounds, long-context SFT |
| Instruction Tuning With Loss Over Instructions | Shi et al., 2024 | [arXiv:2405.14394](https://arxiv.org/abs/2405.14394) | When to mask the prompt |
| Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations? | Gekhman et al. (Google), 2024 | [arXiv:2405.05904](https://arxiv.org/abs/2405.05904) | SFT and new knowledge |
| Fixing gradient accumulation | Hugging Face, 2024 | [huggingface.co](https://huggingface.co/blog/gradient_accumulation) | Loss normalisation across micro-batches |
| TRL documentation (SFTTrainer) | Hugging Face | [huggingface.co](https://huggingface.co/docs/trl/sft_trainer) | Packing, assistant-only loss |

---

**Next:** [Chapter 28 — Parameter-Efficient Fine-Tuning](28_peft.md) — training a few million parameters instead of billions.

[← Back to Contents](./README.md)
