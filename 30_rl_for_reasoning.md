---
title: "RL for Reasoning"
description: "Reinforcement learning with verifiable rewards: what makes a reward checkable, the rollout–reward–update loop stepped through, GRPO's group-normalised advantages trained here on a toy task (and why groups with no signal appear at both ends of training), DAPO's clip-higher, dynamic sampling and token-level loss, Dr. GRPO's length bias, GSPO for MoE models, asynchronous rollouts and train–inference mismatch, the frameworks, and the debate over what RL adds."
related:
  - { id: lm-reason, why: "Reasoning models from the modelling side: what RL produces." }
  - { id: lm-align, why: "RLHF and RL with verifiable rewards in the alignment story." }
  - { id: evals, why: "pass@k and evaluating reasoning without fooling yourself." }
---

[← Back to Contents](./README.md)

# RL for Reasoning

> **The one-sentence version:** Give the model problems whose answers a program can check, sample several attempts per problem, reward the correct ones, and push up the probability of attempts that beat their group's average — repeated for thousands of steps, this teaches models to think longer and check their own work, and it turns post-training into a distributed-systems problem dominated by generation.

Preference optimization (Chapter 29) learns from judgements, which can be gamed. For maths, code and many puzzles there is something better: a **verifier**. The answer either matches the reference or it does not; the code passes the tests or it fails. Reinforcement learning with verifiable rewards (RLVR) optimises against such checks directly. OpenAI's o1 (2024) showed what it could do; DeepSeek-R1 (2025) published how, including R1-Zero, trained with RL from a base model with no SFT, in which long chains of thought, self-verification and backtracking emerged from a reward for correct final answers alone.

## Rewards that can be checked

- **Maths**: extract the final answer (for example, from `\boxed{}`) and test equivalence symbolically, not by string match — `0.5`, `1/2` and `\frac{1}{2}` are the same answer. Libraries such as Math-Verify do this.
- **Code**: run the program against unit tests in a sandbox; reward the fraction passed or all-or-nothing.
- **Instruction following**: check constraints programmatically ("exactly three bullet points", "no commas") — Tülu 3's RLVR used these.
- **Format**: a small reward for well-formed thinking and answer tags, mostly needed early in R1-Zero-style runs.
- **Everything else**: rubric-guided LLM judges and generative reward models extend the approach to tasks without exact answers, at the cost of reintroducing exploitable judgement.

Verifiers can be hacked too: tests that do not cover the specification, answer extractors that accept the first number in a rambling response, sandboxes that let code read the expected output. Most RL "breakthroughs" in a training log that look too good are verifier bugs.

## The loop

<figure class="algo" data-fig="rlloop" data-intro="One step of RL with verifiable rewards. Step through the lines to follow a batch of prompts around the loop.">
<figcaption><span class="algo-no">Algorithm 30.1</span><span class="algo-title">RLVR training step (GRPO-style)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>policy π_θ (trainer copy and inference-engine copy); prompts with reference answers or tests; group size G; clip ε</div>
<ol class="algo-lines">
<li data-s="0" data-note="Pick a batch of prompts — typically 128–512 — usually filtered so that the current model sometimes, but not always, solves them.">draw prompts q₁ … q_P with answers / tests</li>
<li data-s="1" data-note="The inference engine (vLLM, SGLang) samples G responses per prompt at temperature ≈ 1. With long chains of thought this is most of the wall-clock time.">o_{p,1..G} ← sample G responses per prompt from π_old</li>
<li data-s="2" data-note="The verifier scores every response: answer equivalence, unit tests, constraint checks. No reward model is involved.">r_{p,i} ← verify(o_{p,i})</li>
<li data-s="3" data-note="Each response's advantage is its reward relative to the others for the same prompt. No value network is needed — the group mean is the baseline.">Â_{p,i} ← (r_{p,i} − mean_p) / std_p</li>
<li data-s="4" data-note="The trainer recomputes log-probabilities and takes one or a few clipped policy-gradient steps on these rollouts, split into mini-batches.">θ ← θ − η ∇ clipped surrogate(ρ, Â)</li>
<li data-s="5" data-note="The updated weights are sent to the inference engine — by NCCL broadcast, shared memory or a checkpoint — so the next rollouts come from the new policy.">copy θ → inference engine</li>
<li data-s="6" data-note="Repeat. A reasoning run takes thousands of such steps, and response length usually grows as it goes.">next step</li>
</ol>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

## GRPO: the group is the baseline

PPO (Chapter 29) needs a value network as large as the policy to estimate advantages. Group Relative Policy Optimization (Shao et al., 2024, introduced in DeepSeekMath) removes it: sample G answers to the same prompt, and use each answer's reward standardised within its group as the advantage of every token in it:

  Â_i = (r_i − mean(r₁…r_G)) / std(r₁…r_G)

  J = (1/G) Σ_i (1/|o_i|) Σ_t min(ρ_{i,t} Â_i, clip(ρ_{i,t}, 1 − ε, 1 + ε) Â_i) − β · KL(π_θ ‖ π_ref)

Correct answers in a group that mostly fails get large positive advantages; wrong answers in a group that mostly succeeds get large negative ones. Here is GRPO end to end on a task with a verifiable reward — a small network must output (a + b) mod 10 and is rewarded only for the right digit:

<!-- check: rtol=0.1 -->
```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
# Task with a verifiable reward: given digits (a, b), answer (a + b) mod 10. Reward 1 if right, else 0.
policy = nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
G, n_prompts, eps = 8, 64, 0.2                     # G samples per prompt; PPO clip range

def encode(a, b):
    return torch.cat([F.one_hot(a, 10), F.one_hot(b, 10)], dim=-1).float()

A, B = torch.meshgrid(torch.arange(10), torch.arange(10), indexing="ij")
all_x, all_y = encode(A.flatten(), B.flatten()), (A + B).flatten() % 10

print(" step  greedy acc  mean reward  groups with no signal")
for step in range(301):
    a, b = torch.randint(0, 10, (n_prompts,)), torch.randint(0, 10, (n_prompts,))
    x, answer = encode(a, b), (a + b) % 10
    with torch.no_grad():                                          # 1. rollouts from the current policy
        old_logp_all = F.log_softmax(policy(x), dim=-1)
        samples = torch.multinomial(old_logp_all.exp(), G, replacement=True)    # (prompts, G)
        old_logp = old_logp_all.gather(1, samples)
        reward = (samples == answer[:, None]).float()              # 2. verifier
        std = reward.std(dim=1, keepdim=True)
        adv = (reward - reward.mean(dim=1, keepdim=True)) / (std + 1e-4)       # 3. group-normalised advantage
    for _ in range(2):                                             # 4. a few clipped updates on the same rollouts
        ratio = (F.log_softmax(policy(x), dim=-1).gather(1, samples) - old_logp).exp()
        loss = -torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        with torch.no_grad():
            acc = (policy(all_x).argmax(-1) == all_y).float().mean()
        print(f"{step:5d}  {acc:10.2f}  {reward.mean():11.2f}  {(std == 0).float().mean():21.0%}")
```

```text
 step  greedy acc  mean reward  groups with no signal
    0        0.11         0.09                    47%
   50        0.33         0.15                    42%
  100        0.78         0.58                    28%
  150        0.92         0.92                    73%
  200        0.98         0.95                    86%
  250        0.98         0.98                    98%
  300        0.98         0.96                    95%
```

The policy learns the task from a 0/1 reward alone. The last column is the catch: a group in which every answer gets the same reward has zero advantage everywhere and contributes no gradient. Early in training that is groups where all eight attempts fail (47 % at step 0); late in training, groups where all succeed (95 % at the end). Both waste the generation that produced them, and generation is the expensive part. This is why RL prompt sets are filtered by difficulty and why DAPO adds dynamic sampling.

{% include tech.html id="grpo" %}

The KL term in GRPO uses the k3 estimator π_ref/π_θ − log(π_ref/π_θ) − 1 per token, added to the loss rather than the reward. Many recent recipes, DAPO's included, drop it (β = 0) for reasoning RL: the clip already limits each step, and the policy is supposed to move far from the base.

## What goes wrong, and the fixes

Long chain-of-thought runs expose problems that short RLHF runs never did. Each fix below is now standard in verl, TRL and other frameworks:

| Symptom | Cause | Fix |
|---|---|---|
| Entropy collapses; the model stops exploring | The upper clip at 1 + ε caps how fast unlikely-but-good tokens can grow | **Clip-higher**: decouple ε_low = 0.2 from ε_high = 0.28 (DAPO) |
| Many batches carry little gradient | Groups with all-equal rewards (shown above) | **Dynamic sampling**: over-generate and drop groups with accuracy 0 or 1 until the batch is full (DAPO) |
| Wrong answers grow long; long answers learn slowly | Averaging per response, then over responses, gives each token of a long response a smaller weight — less penalty for long wrong answers | **Token-level loss**: average over all tokens in the group (DAPO), or a constant normaliser (Dr. GRPO) |
| Easy and hard prompts are weighted differently | Dividing by the group's std up-weights prompts with low variance | Drop the std normalisation (Dr. GRPO) |
| Truncated responses get reward 0 although partly right | A hard length limit cuts reasoning mid-way | **Overlong shaping**: a soft penalty over the last stretch before the limit, or mask truncated samples from the loss (DAPO) |
| MoE runs collapse | Token-level ratios fluctuate wildly as routing changes between rollout and update | **GSPO**: one length-normalised importance ratio per sequence, clipped at the sequence level (Qwen3) |
| Rewards drift although the code is "on-policy" | The inference engine's kernels and precision give slightly different log-probabilities from the trainer's | **Truncated importance sampling**: weight each token by min(π_trainer/π_engine, C) |

Sample rewards, compute GRPO and Dr. GRPO advantages, and see how loss aggregation weights short and long answers and where the clip is active:

<div class="lab" data-lab="grpo"></div>

{% include tech.html id="dapo" %}

{% include recipe.html id="dapo" %}

## The systems problem

In an RL step, generation — thousands of samples of up to tens of thousands of tokens each — usually takes most of the time, and the tail matters: the step waits for the longest response. Frameworks differ in how they arrange the two workloads:

- **Colocated (hybrid engine).** Trainer and inference engine share the same GPUs and take turns, swapping weights and KV-cache memory in and out (verl's HybridFlow, OpenRLHF). Simple and efficient at small scale; GPUs idle in whichever phase is not running.
- **Disaggregated.** Separate GPU pools for generation and training, with weights broadcast after each update. Each pool can be sized and parallelised for its job.
- **Asynchronous.** Generation never stops: rollouts are produced by a policy one or a few versions old, while the trainer consumes them. This removes idle time and the long-tail wait, at the cost of off-policy samples that need importance-ratio corrections and a bound on staleness (AReaL, PipelineRL-style in-flight updates, slime, prime-rl).

{% include tech.html id="async-rl" %}

Other recurring engineering: partial rollouts (pause long generations and resume them next step), weight sync of hundreds of gigabytes in seconds, sandboxes that run thousands of code tests in parallel, and multi-turn rollouts with tool calls for agentic RL, where the environment — a shell, a browser, a code interpreter — is part of the loop and tool outputs are masked from the loss like prompts in SFT.

Frameworks: verl (ByteDance; HybridFlow), OpenRLHF, TRL (`GRPOTrainer`), NeMo-RL, slime (used for GLM-4.5), AReaL, prime-rl, SkyRL. Each wraps a training backend (FSDP or Megatron) and an inference engine (vLLM or SGLang).

## Running a reasoning RL job

1. **Start from a model that can already reason a little.** R1-Zero worked from a strong base; R1 itself added a "cold start" SFT on a few thousand long chain-of-thought examples first, for readability and stability. For small models, distilling from a stronger reasoner (Chapter 31) beats RL from scratch — DeepSeek reported exactly that.
2. **Curate prompts by difficulty.** Estimate each prompt's pass rate with the starting model and keep those strictly between 0 and 1; refresh as the model improves.
3. **Sample at temperature ≈ 1**, G = 8–64, with a maximum length that may grow in stages.
4. **Watch:** mean reward and its distribution over difficulty buckets; policy entropy (a collapse to near zero is a warning); response length (growth is expected, explosive growth on wrong answers is not); the fraction of clipped tokens; the train–inference log-prob gap; and held-out accuracy measured as pass@1 averaged over several samples per problem.
5. **Expect it to be slow and noisy.** Gains accumulate over hundreds to thousands of steps; compare checkpoints on held-out problems, not training reward.

## What does RL add?

Yue et al. (2025) found that RL-trained models beat their base models at pass@1 but that the base models catch up and pass them at large k (hundreds of samples): on their benchmarks RL mostly *sharpens* the distribution toward solutions the base model could already find, while distillation from a stronger model introduced genuinely new ones. NVIDIA's ProRL (Liu et al., 2025) argued that prolonged, stabilised RL — with KL control and periodic resets of the reference model — does expand what the model can solve, including problems where the base fails at every k. Both effects are probably real: sharpening dominates short runs; long runs on diverse tasks can go further. In practice, RL is the step that turns latent ability into reliable pass@1 behaviour and long, self-checking reasoning.

## Key Takeaways

- RLVR rewards answers a program can check — maths equivalence, unit tests, constraints — which are much harder to game than learned rewards (but verifiers have bugs too).
- GRPO drops PPO's value network: the advantage is the reward standardised within a group of samples for the same prompt.
- Groups with identical rewards give no gradient — early when all fail, late when all succeed — so filter prompts by difficulty and use dynamic sampling.
- DAPO (clip-higher, dynamic sampling, token-level loss, overlong shaping), Dr. GRPO (no length or std normalisation) and GSPO (sequence-level ratios) fix GRPO's failure modes on long reasoning.
- Generation dominates the step; colocated, disaggregated and asynchronous designs trade simplicity against idle GPUs and off-policy corrections.
- RL mostly sharpens what the base model can do; prolonged RL can extend it. Distillation is the cheaper route for small models.

## Check Yourself

<details class="check"><summary>In a GRPO batch, a prompt's eight responses all score 1. What does this prompt contribute to the gradient, and what should you do about it?</summary><p>Nothing: every advantage is (1 − 1)/std = 0 (and the std is zero). The generation was wasted. Drop such prompts from the training set as the model masters them, filter by estimated pass rate, or use dynamic sampling to replace zero-signal groups with others before the update.</p></details>

<details class="check"><summary>Why does per-response averaging in the original GRPO loss let wrong answers grow longer?</summary><p>Each response's token losses are averaged over its own length before averaging over responses, so every token of a long response gets weight 1/|o| — smaller than a short response's tokens. A long wrong answer with negative advantage is therefore penalised less per token than a short wrong one, and the model drifts towards long wrong answers. A token-level average over the whole group (DAPO) or a constant normaliser (Dr. GRPO) removes the bias.</p></details>

<details class="check"><summary>Training reward rises steadily but held-out accuracy is flat. Name two likely causes.</summary><p>A verifier that can be gamed (the model found outputs that pass the check without being correct — for example, an extractor that accepts several answers, or tests that are too weak), and overfitting to a small prompt set (the model memorises answers to training problems). Also check for train/test contamination in the other direction, and evaluate with pass@1 averaged over samples, not a single greedy decode.</p></details>

<details class="check"><summary>Your RL run uses vLLM for rollouts and FSDP for training, synchronously, yet the importance ratios π_θ/π_old at the first mini-batch are not all 1. Why?</summary><p>The old log-probabilities come from the inference engine, whose kernels, precision and batching differ from the trainer's, so the same weights give slightly different probabilities. Recompute old log-probabilities with the trainer, or correct with truncated importance sampling between engine and trainer probabilities; ignoring the gap makes "on-policy" training subtly off-policy and can destabilise long runs.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| DeepSeekMath | Shao et al. (DeepSeek), 2024 | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) | GRPO, its objective and KL estimator |
| DeepSeek-R1 | DeepSeek-AI, 2025 | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | R1-Zero, cold start, rule-based rewards, distillation to small models |
| Learning to Reason with LLMs (o1) | OpenAI, 2024 | [openai.com](https://openai.com/index/learning-to-reason-with-llms/) | RL-trained reasoning at scale |
| DAPO: An Open-Source LLM Reinforcement Learning System at Scale | Yu et al. (ByteDance Seed), 2025 | [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) | Clip-higher, dynamic sampling, token-level loss, overlong shaping |
| Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO) | Liu et al., 2025 | [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) | Length and difficulty biases in GRPO |
| Group Sequence Policy Optimization | Zheng et al. (Qwen), 2025 | [arXiv:2507.18071](https://arxiv.org/abs/2507.18071) | Sequence-level ratios for MoE stability |
| Tülu 3 | Lambert et al. (AI2), 2024 | [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) | RLVR with constraint checks |
| Kimi k1.5: Scaling Reinforcement Learning with LLMs | Kimi Team, 2025 | [arXiv:2501.12599](https://arxiv.org/abs/2501.12599) | Long-context RL, partial rollouts |
| HybridFlow: A Flexible and Efficient RLHF Framework (verl) | Sheng et al. (ByteDance), 2024 | [arXiv:2409.19256](https://arxiv.org/abs/2409.19256) | Colocated hybrid engine |
| Asynchronous RLHF | Noukhovitch et al., 2024 | [arXiv:2410.18252](https://arxiv.org/abs/2410.18252) | Off-policy asynchronous training |
| AReaL: A Large-Scale Asynchronous Reinforcement Learning System | Fu et al., 2025 | [arXiv:2505.24298](https://arxiv.org/abs/2505.24298) | Fully asynchronous RL with staleness control |
| Your Efficient RL Framework Secretly Brings You Off-Policy RL Training | Yao, Liu et al., 2025 | [liyuanlucasliu.github.io](https://liyuanlucasliu.github.io/publication/feng-off-2025) | Train–inference mismatch, truncated importance sampling |
| Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? | Yue et al., 2025 | [arXiv:2504.13837](https://arxiv.org/abs/2504.13837) | pass@k: RL sharpens |
| ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries | Liu et al. (NVIDIA), 2025 | [arXiv:2505.24864](https://arxiv.org/abs/2505.24864) | Long RL with reference resets extends capability |

---

**Next:** [Chapter 31 — Distillation for LLMs](31_distillation_for_llms.md) — transferring a large model's behaviour into a small one.

[← Back to Contents](./README.md)
