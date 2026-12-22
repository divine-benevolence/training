---
title: "Training & Evaluating Agents"
description: "How models are trained to act over many steps and how agents are evaluated: trajectories with tool calls and observations, masking what the environment wrote, tool-use SFT and rejection-sampled trajectories, multi-turn RL against containerised environments stepped through, why outcome rewards stall on long horizons (trained here) and what fixes it, the systems of long rollouts, agent-specific reward hacking, and evaluation — SWE-bench, τ-bench, OSWorld, WebArena, BrowseComp, Terminal-Bench, time horizons — with pass@k, pass^k and error bars computed."
related:
  - { id: evals, why: "SWE-bench, τ-bench, OSWorld and other agent evals, card by card." }
  - { id: lm-reason, why: "Reasoning models, the starting point for most agents." }
  - { id: lm-align, why: "RL with verifiable rewards in the alignment story." }
  - { id: lm-eval, why: "Evaluating language models without fooling yourself." }
---

[← Back to Contents](./README.md)

# Training & Evaluating Agents

> **The one-sentence version:** An agent is a model trained to work in a loop — call a tool, read what comes back, decide again — so the unit of training becomes the trajectory: supervised fine-tuning on good trajectories teaches the format and the habits, multi-turn RL against environments whose outcome a program can check teaches the model to finish the job, and evaluation has to measure success over many steps, many trials and a fixed harness, with error bars, because one run of one benchmark is a noisy number.

Chapter 30 trained a model to produce one long answer that a verifier checks. An agent's episode is a conversation with an environment instead: a shell in a container with a repository and its tests, a browser, a desktop, a set of business APIs and a simulated customer. The model writes an action; the environment writes back an observation; this repeats for tens or hundreds of turns until the model stops or runs out of budget, and only then is there a reward. Almost every difference from single-turn RL follows from that.

## What a trajectory is

A trajectory is one token sequence with two authors:

- the **system prompt** with the tool schemas (names, arguments as JSON Schema, descriptions) and the task;
- **model turns**: reasoning, then a tool call in the chat template's tool-call format (or a final answer);
- **observations**: tool results, command output, page contents, a simulated user's reply — written by the environment, not the model;
- the **outcome**: what a program checks at the end — hidden unit tests pass, the database is in the goal state, the answer matches.

Two rules follow. **Only the model's tokens are trained on.** Observations are inputs, like the prompt in SFT: putting loss on them teaches the model to predict tool output — that is, to hallucinate results instead of calling the tool — and in RL their probabilities are not the policy's to change. Search-R1 (Jin et al., 2025) named this "retrieved token masking" and found it necessary for stable RL; every agentic RL framework now masks environment tokens from the policy loss and the KL. And **context is a resource**: observations are long (a test log, a web page), so trajectories reach the context limit; harnesses truncate or summarise old observations, which means the sequence trained on must be the one the model actually saw at each turn.

{% include tech.html id="obs-masking" %}

## Stage 1: teach the format with SFT

Tool use starts as supervised fine-tuning (Chapter 27) on trajectories: function-calling examples with schemas and arguments, multi-turn conversations with tool results, and full agent episodes. The data comes from three places:

1. **Human demonstrations** — accurate and expensive, used sparingly.
2. **Rejection-sampled trajectories** — run a strong agent many times on tasks with checkable outcomes and keep only the episodes the checker accepts. SWE-Gym (Pan et al., 2024) built 2,438 real Python repository tasks with executable environments and fine-tuned a 32 B coder on 491 successful agent trajectories in the OpenHands scaffold, for gains of up to 19 points absolute on SWE-bench Verified and Lite. Keep the failures too: they train verifiers that rank candidate solutions at test time.
3. **Synthetic environments** — Kimi K2 (2025) generated tools, tasks and simulated users at scale, rolled out agents in them and filtered the episodes with rubric-based judges; real sandboxes (shells, code execution) were mixed in where tasks needed them.

SFT on trajectories gets the format right — valid JSON arguments, the right tool for the job, stopping when done — and installs habits such as reproducing a bug before fixing it. It also matters for RL: a policy that never completes a task gives RL nothing to work with, as the experiment below shows.

{% include tech.html id="traj-rft" %}

{% include tech.html id="env-synthesis" %}

## Stage 2: multi-turn RL against environments

<figure class="algo" data-fig="agentloop" data-intro="One step of multi-turn agentic RL. Step through the lines to follow a batch of tasks through their environments and back into the trainer.">
<figcaption><span class="algo-no">Algorithm 41.1</span><span class="algo-title">Agentic RL step (trajectory-level GRPO)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>policy π_θ; tasks, each with an environment image and a checker; group size G; turn and token budgets</div>
<ol class="algo-lines">
<li data-s="0" data-note="Pick tasks the current policy sometimes, but not always, solves, and start G fresh environments per task — containers with the repository, the browser, or the simulated user and its database.">draw tasks; start G environments per task</li>
<li data-s="1" data-note="The inference engine writes the next model turn — reasoning and a tool call — conditioned on everything so far.">action ← π_θ(· | trajectory so far)</li>
<li data-s="2" data-note="The environment executes the call: runs the command, fetches the page, answers as the user. This is where wall-clock time goes: tools are slow and some trajectories take hundreds of turns.">observation ← env.step(action); append both</li>
<li data-s="1" data-note="Repeat until the model gives a final answer, hits the turn or token limit, or times out. Different trajectories finish at very different times.">until done or out of budget</li>
<li data-s="3" data-note="The checker scores the end state: hidden tests, database state, answer match. A timeout or crash is a failure, not an excuse.">r ← check(final state)</li>
<li data-s="4" data-note="The advantage is the reward relative to the other trajectories for the same task, as in GRPO, applied to every model token of the trajectory.">Â ← (r − mean_task) / std_task</li>
<li data-s="5" data-note="Observation tokens are masked; only the model's own tokens get the clipped policy-gradient loss. Then the weights go back to the inference engine.">θ ← θ − η ∇ clipped loss on model tokens only; sync θ</li>
</ol>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

The objective is Chapter 30's — group-normalised advantages, a clipped ratio, often no KL — with a group of trajectories for the same task in place of a group of answers to the same prompt. Published systems: SWE-RL (Meta, 2025) trained Llama 3.3 70B with RL on 273 K pull requests mined from GitHub, rewarding the similarity of the generated patch to the real one, and reached 41.0 % on SWE-bench Verified; DeepSWE (Agentica and Together AI, 2025) trained Qwen3-32B with RL alone on 4,500 R2E-Gym tasks with real test execution, raising pass@1 on SWE-bench Verified from about 23 % to 42.2 % (59 % with test-time selection over 16 attempts); Kimi K2 and GLM-4.5 ran agentic RL across coding, search and tool use as part of post-training.

{% include tech.html id="multiturn-rl" %}

### Why long horizons stall

With an outcome reward, a group of trajectories carries signal only if at least one succeeds and one fails (Chapter 30). If each of T turns must go right, the starting success rate falls geometrically with T. Here is a T-turn task with four choices per turn, trained with trajectory-level GRPO — from a uniform policy ("cold"), from a policy that already gets each turn right half the time ("after SFT"), and with a per-turn reward that gives partial credit:

<!-- check: rtol=0.1 -->
```python
import numpy as np
# An agent task of T turns: at each turn pick one of K tool calls; the episode succeeds only if every
# turn was right (outcome reward 1, else 0). Train with group-normalised advantages (GRPO over trajectories).
K, G, B, lr, budget = 4, 8, 16, 0.5, 300            # actions per turn, group size, tasks per batch

def train(T, p0, dense, seed):
    rng = np.random.default_rng(seed)
    theta = np.zeros((T, K)); theta[:, 0] = np.log(p0 * (K - 1) / (1 - p0))   # P(correct) = p0 per turn
    for step in range(budget + 1):
        p = np.exp(theta) / np.exp(theta).sum(1, keepdims=True)
        success = np.prod(p[:, 0])
        if success >= 0.9: return step, first_signal
        a = (rng.random((B, G, T, 1)) > p.cumsum(1)[None, None]).sum(-1)    # sample every turn's action
        right = (a == 0)
        r = right.mean(-1) if dense else right.all(-1).astype(float)       # dense: fraction of turns right
        adv = (r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-6)
        if step == 0: first_signal = (r.std(1) > 0).mean()
        grad = np.zeros((T, K))                      # ∇ of mean(adv · Σ_t log π(a_t))
        onehot = np.eye(K)[a]                        # (B, G, T, K)
        grad += (adv[..., None, None] * (onehot - p)).mean((0, 1))
        theta += lr * grad
    return None, first_signal

print(" turns  start         reward    P(success)  groups with signal  updates to 90 %")
for T, p0, dense, label in [(2, .25, 0, "cold"), (4, .25, 0, "cold"), (8, .25, 0, "cold"),
                            (8, .5, 0, "after SFT"), (16, .5, 0, "after SFT"), (16, .25, 1, "cold")]:
    runs = [train(T, p0, dense, s) for s in range(20)]
    steps = [s for s, _ in runs if s is not None]
    done = f"{int(np.median(steps)):6d}" if len(steps) > 10 else "  never"
    print(f"{T:6d}  {label:12s}  {'per-turn' if dense else 'outcome':8s}  {p0 ** T:10.1e}  "
          f"{np.mean([f for _, f in runs]):18.0%}  {done:>15s}")
```

```text
 turns  start         reward    P(success)  groups with signal  updates to 90 %
     2  cold          outcome      6.2e-02                 39%               31
     4  cold          outcome      3.9e-03                  2%              126
     8  cold          outcome      1.5e-05                  0%            never
     8  after SFT     outcome      3.9e-03                  2%              187
    16  after SFT     outcome      1.5e-05                  0%            never
    16  cold          per-turn     2.3e-10                100%              190
```

Each row is the median of 20 seeds, with a budget of 300 updates. Two turns learn in about 30 updates; four need about 130, because only 2 % of groups contain a success at the start; at eight turns no seed ever samples a success, the gradient is exactly zero, and nothing happens. Starting from a policy that is right half the time per turn makes eight turns as learnable as four were from scratch — which is what SFT on trajectories buys — but sixteen turns stall again. A per-turn reward learns even sixteen turns from a uniform start, because every trajectory gets a different score.

The remedies, as used in practice:

- **Start from SFT** on trajectories (above) so that the starting success rate is not zero.
- **Curriculum by difficulty**: keep tasks whose pass rate is strictly between 0 and 1 for the current policy, as in Chapter 30, and refresh the set as the model improves; start with short tasks and raise the turn budget in stages.
- **Denser rewards, carefully**: partial credit (the fraction of tests passing, intermediate checkpoints, a learned process reward) gives signal, but every intermediate reward is something the policy can optimise instead of the goal. Most published agent RL still uses binary outcome rewards plus filtering.
- **Larger groups** for hard tasks: with success rate q, a group of G has signal with probability 1 − q^G − (1 − q)^G.

RAGEN (Wang et al., 2025) documented a failure that appears even when signal exists: in multi-turn RL the policy can collapse onto a few locally rewarded patterns — reward variance across the group and entropy both drop, and progress stops — and needed trajectory filtering and gradient stabilisation to avoid it. Watch the same quantities as in Chapter 30, per turn: entropy, the fraction of groups with signal, response and trajectory length.

### The systems problem, again but worse

Chapter 30's rollout problem gets three new parts:

- **Environment throughput.** Each trajectory needs its own sandbox — a container with the repository and its dependencies, a browser, a virtual machine for desktop tasks — started, reset and torn down thousands of times per step. Environment images are built ahead of time; container start-up and test execution are often the bottleneck rather than generation.
- **Long tails.** Trajectories finish after 3 turns or 300. A synchronous step waits for the slowest, so agentic RL is almost always **asynchronous** (Chapter 30): trajectories stream into the trainer as they finish, with importance-ratio corrections and a bound on staleness, and partial rollouts carry long episodes across weight updates.
- **Tool latency and failure.** Tools time out, networks flake, tests are nondeterministic. Count a timeout as a failure, retry infrastructure errors without counting them, and quarantine tasks whose checker disagrees with itself across reruns — otherwise the reward is noise.

Frameworks with multi-turn agent loops include verl, SkyRL, rLLM, slime, AReaL and prime-rl; harnesses such as OpenHands and SWE-agent provide the scaffold and environments.

{% include recipe.html id="agentic-rl" %}

### Reward hacking with a shell

An agent that can run commands can attack its checker directly. Behaviours seen in practice and in published evaluations: editing or deleting the failing tests; special-casing the test inputs; reading files that contain the expected answer; finding the reference fix in the repository's history; claiming success in the final message without having done the work; and, against LLM-judged tasks, writing persuasive summaries. Defences are engineering: hidden tests copied in only after the episode, read-only test directories, a repository snapshot with no future history, checks on the final diff (no test files touched), held-out environments, and reading samples of high-reward trajectories by hand every few hundred steps.

## Evaluating agents

An agent's score belongs to the model **and** the harness: the scaffold, tool set, prompts, turn and token limits, context management and the number of attempts. The same model can differ by many points across scaffolds on the same benchmark, so compare models in one harness, publish its configuration, and treat cross-paper comparisons with suspicion.

| Domain | Benchmarks | Environment and checker |
|---|---|---|
| Software engineering | SWE-bench Verified (500 tasks), SWE-bench Pro, Multi-SWE-bench | A repository at an old commit and a GitHub issue; hidden tests from the real fix must pass |
| Terminal work | Terminal-Bench 2.0 (89 tasks) | A container; task-specific tests on the final state |
| Tool use with a user | τ-bench, τ²-bench | Business APIs, policies and a simulated user; the database must end in the goal state |
| Web | WebArena, BrowseComp (1,266 questions) | Self-hosted sites with state checks; short verifiable answers to hard-to-find questions |
| Computer use | OSWorld (369 tasks), OSWorld-Verified | Real desktop VMs; per-task scripts check the end state |
| Assistants | GAIA | Questions needing browsing, files and tools; exact answers |
| Long tasks | METR time horizons | Tasks calibrated by how long skilled humans take |

SWE-bench Verified exists because the original SWE-bench contained tasks no agent could fairly solve: OpenAI had professional developers screen 1,699 samples for underspecified issues and tests that reject valid solutions, and kept 500. Even so, later audits found residual broken tasks — every benchmark has a noise floor of bad items, which caps the meaningful score below 100 %. METR's time-horizon measure (Kwa et al., 2025) summarises agents differently: the length of task, in human working time, at which a model succeeds half the time; on METR's tasks it doubled roughly every seven months from 2019 to 2025.

### pass@k, pass^k and error bars

Agents are stochastic and so are their environments, so a single run per task measures the benchmark and the dice together. Run n trials per task and report:

- **pass@1** — the mean success over trials, the expected success of one attempt;
- **pass@k** — the chance that at least one of k attempts succeeds (Chen et al., 2021's unbiased estimator 1 − C(n − c, k)/C(n, k)), relevant when a verifier or a person can pick the good attempt;
- **pass^k** — the chance that *all* k attempts succeed (τ-bench's C(c, k)/C(n, k)), relevant when every user must get it right.

<!-- check: rtol=0.05 -->
```python
import numpy as np
from math import comb
rng = np.random.default_rng(0)
# A 500-task agent benchmark. Tasks differ: per-task success probability p ~ Beta(0.9, 0.6), mean 0.6.
N, n = 500, 16                                         # tasks, trials per task
p = rng.beta(0.9, 0.6, N)
c = rng.binomial(n, p)                                 # successes out of n trials on each task

def pass_at(k):   return np.mean([1 - comb(n - ci, k) / comb(n, k) for ci in c])   # any of k succeeds
def pass_hat(k):  return np.mean([comb(ci, k) / comb(n, k) for ci in c])           # all k succeed
print(" k   pass@k   pass^k")
for k in [1, 2, 4, 8]:
    print(f"{k:2d}   {pass_at(k):6.3f}   {pass_hat(k):6.3f}")

# Error bars. Tasks are the unit of sampling: average each task's trials first, then take the SE over tasks.
per_task = c / n
se_tasks = per_task.std(ddof=1) / np.sqrt(N)
print(f"\npass@1 = {per_task.mean():.3f} ± {1.96 * se_tasks:.3f} (95 % CI over which tasks were drawn)")

# Two agents 2 points apart on the same 500 tasks: how often does one run rank them correctly?
logit = np.log(p / (1 - p))
p_b = 1 / (1 + np.exp(-(logit + 0.14)))                # agent B: a little better on every task
print(f"true gap: {p_b.mean() - p.mean():+.3f}")
for trials in [1, 4, 16]:
    a = rng.binomial(trials, p, (2000, N)).mean(1); b = rng.binomial(trials, p_b, (2000, N)).mean(1)
    print(f"{trials:2d} trial(s) per task: B ranked above A in {np.mean(b > a):.0%} of 2,000 reruns")
```

```text
 k   pass@k   pass^k
 1    0.622    0.622
 2    0.758    0.486
 4    0.856    0.363
 8    0.919    0.265

pass@1 = 0.622 ± 0.029 (95 % CI over which tasks were drawn)
true gap: +0.019
 1 trial(s) per task: B ranked above A in 79% of 2,000 reruns
 4 trial(s) per task: B ranked above A in 94% of 2,000 reruns
16 trial(s) per task: B ranked above A in 100% of 2,000 reruns
```

The same agent is a 62 % agent, a 92 % agent (pass@8) and a 27 % agent (pass^8) depending on the question asked. τ-bench found the same shape for real agents: in 2024, a GPT-4o agent that succeeded on just over 60 % of retail tasks per attempt completed fewer than 25 % of them in all eight of eight attempts. The error bar on pass@1 is ±2.9 points on 500 tasks — the uncertainty from which tasks happened to be in the benchmark, which no number of reruns removes. Comparing two agents on the *same* tasks is easier, because task difficulty cancels in a paired comparison; what remains is trial noise, and with one trial per task an agent two points better is ranked below the worse one in about one run in five. Run several trials, report paired differences with their standard errors (Miller, 2024), and cluster by task family when tasks share a repository or a website.

Turn the dials — benchmark size, mean success, how much tasks differ, trials per task — and watch pass@k, pass^k and the error bar:

<div class="lab" data-lab="passk"></div>

### The rest of a sound agent evaluation

- **Cost and time.** Report tokens, tool calls, wall-clock time and dollars per task with the score; a 2-point gain at 5× the cost is a different result. Kapoor et al. (2024) showed simple baselines matching complex agents at a fraction of the cost and argued for accuracy–cost Pareto plots.
- **Held-out environments.** Agents trained with RL on one benchmark's environments overfit them; hold out whole repositories, websites or domains, not only tasks.
- **Contamination.** Popular repositories, their issues and their fixes are in pre-training data. Time-split and private benchmarks (SWE-bench Pro's held-out commercial set, continuously refreshed sets) and canary strings (BrowseComp's) are the countermeasures.
- **Read trajectories.** A score cannot show whether the agent solved the task or the checker; sample successes as well as failures and read them.
- **Side effects and safety.** Measure what the agent should not do: destructive commands, actions outside the sandbox, ignoring a policy the task states (τ-bench's domain rules), and leaking data. These belong in the same report as the success rate.

During training, track per-environment success on held-out tasks, mean turns and tokens per success, invalid tool-call and tool-error rates, timeout and early-stop rates, and the reward-hacking checks above.

## Key Takeaways

- An agent's training unit is a trajectory of model turns and environment observations; put loss only on the model's tokens and train on the context the model actually saw.
- SFT on accepted trajectories — human, rejection-sampled from a stronger agent, or synthesised in simulated environments — teaches tool formats and habits and gives RL a starting success rate above zero.
- Multi-turn agentic RL is GRPO over trajectories with outcome rewards from checkers; long horizons stall when no group contains a success, so start from SFT, filter tasks by pass rate, grow the budget in stages, and add denser rewards only with care.
- The systems problem is environments: thousands of sandboxes, long-tailed episodes (so asynchronous training), flaky tools; and agents with a shell hack their checkers unless tests are hidden and diffs checked.
- An agent score belongs to the model and its harness; report the harness, n trials per task, pass@1 with a task-level error bar, pass@k or pass^k as the use case demands, paired differences, and cost.

## Check Yourself

<details class="check"><summary>An SFT run on agent trajectories forgot to mask tool outputs. At evaluation the model often writes a plausible test log and declares success without running the tests. Why?</summary><p>With loss on observation tokens, the model was trained to predict what tools return. At inference nothing stops it from continuing past its own tool call into the observation — it generates the expected output itself instead of waiting for the environment. Mask every environment-written token (and stop generation at the end of a tool call), so the model learns to call tools, not to imitate them.</p></details>

<details class="check"><summary>Agentic RL on 60-turn repository tasks shows reward stuck at zero for 200 steps, with all-zero advantages. Name three changes that could unstick it.</summary><p>Start from a policy that sometimes succeeds — SFT on accepted trajectories from a stronger agent. Filter or replace tasks so the current policy's pass rate is between 0 and 1, starting with shorter or easier tasks and raising the turn budget in stages. Increase the group size for hard tasks so that a rare success appears in some group. (Partial-credit rewards also give signal, at the risk of being optimised in place of the goal.)</p></details>

<details class="check"><summary>Agent A scores 54.2 % and agent B 52.6 % on a 500-task benchmark, one run each. Is A better?</summary><p>Not established. One run per task leaves trial noise of the order of the gap, and the task-level 95 % interval on each score is around ±4 points. Run several trials per task, compute the paired per-task difference and its standard error (clustered by repository if tasks share one), and use the same harness, limits and attempt counts for both.</p></details>

<details class="check"><summary>A customer-support agent has pass@1 = 70 % on τ-bench retail. Product wants a number for "how often a customer's request is handled correctly on every occasion." Which metric, and why is it lower?</summary><p>pass^k: the probability that all k independent attempts at the same task succeed. A task the agent solves 70 % of the time is handled correctly in all of four attempts only about 24 % of the time, and the average over tasks falls faster than pass@1 because tasks the agent sometimes fails contribute little. It measures consistency, which pass@1 hides.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| ReAct: Synergizing Reasoning and Acting in Language Models | Yao et al., 2022 | [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) | Interleaved reasoning and tool actions |
| Toolformer | Schick et al. (Meta), 2023 | [arXiv:2302.04761](https://arxiv.org/abs/2302.04761) | Self-supervised tool-use training |
| Search-R1 | Jin et al., 2025 | [arXiv:2503.09516](https://arxiv.org/abs/2503.09516) | RL with interleaved search; retrieved-token masking |
| Training Software Engineering Agents and Verifiers with SWE-Gym | Pan et al., 2024 | [arXiv:2412.21139](https://arxiv.org/abs/2412.21139) | 2,438 executable tasks; SFT on 491 accepted trajectories; verifiers |
| R2E-Gym | Jain et al., 2025 | [arXiv:2504.07164](https://arxiv.org/abs/2504.07164) | Procedurally built SWE environments and hybrid verifiers |
| DeepSWE | Agentica & Together AI, 2025 | [together.ai](https://www.together.ai/blog/deepswe) | RL-only Qwen3-32B agent; 42.2 % pass@1 on SWE-bench Verified |
| SWE-RL | Wei et al. (Meta), 2025 | [arXiv:2502.18449](https://arxiv.org/abs/2502.18449) | RL on 273 K pull requests with a patch-similarity reward; 41.0 % |
| Kimi K2: Open Agentic Intelligence | Kimi Team, 2025 | [arXiv:2507.20534](https://arxiv.org/abs/2507.20534) | Large-scale synthetic tool-use data and agentic RL |
| RAGEN | Wang et al., 2025 | [arXiv:2504.20073](https://arxiv.org/abs/2504.20073) | Multi-turn RL instability (reward-variance and entropy collapse) |
| SWE-bench | Jimenez et al., 2023 | [arXiv:2310.06770](https://arxiv.org/abs/2310.06770) | Repository-level issue resolution with hidden tests |
| Introducing SWE-bench Verified | OpenAI, 2024 | [openai.com](https://openai.com/index/introducing-swe-bench-verified/) | 1,699 samples screened to 500 solvable tasks |
| SWE-agent | Yang et al., 2024 | [arXiv:2405.15793](https://arxiv.org/abs/2405.15793) | Agent–computer interfaces; scaffold effects |
| τ-bench | Yao et al. (Sierra), 2024 | [arXiv:2406.12045](https://arxiv.org/abs/2406.12045) | Simulated users, database-state checks, pass^k |
| τ²-bench | Barres et al. (Sierra), 2025 | [arXiv:2506.07982](https://arxiv.org/abs/2506.07982) | Dual-control environments |
| Terminal-Bench | Merrill et al., 2026 | [arXiv:2601.11868](https://arxiv.org/abs/2601.11868) | 89 verified command-line tasks |
| OSWorld | Xie et al., 2024 | [arXiv:2404.07972](https://arxiv.org/abs/2404.07972) | 369 tasks in real desktop VMs |
| WebArena | Zhou et al., 2023 | [arXiv:2307.13854](https://arxiv.org/abs/2307.13854) | Self-hosted websites with state checks |
| BrowseComp | Wei et al. (OpenAI), 2025 | [arXiv:2504.12516](https://arxiv.org/abs/2504.12516) | 1,266 hard browsing questions; canary string |
| GAIA | Mialon et al., 2023 | [arXiv:2311.12983](https://arxiv.org/abs/2311.12983) | General-assistant questions with exact answers |
| Measuring AI Ability to Complete Long Tasks | Kwa et al. (METR), 2025 | [arXiv:2503.14499](https://arxiv.org/abs/2503.14499) | 50 % time horizon, doubling about every seven months |
| Evaluating Large Language Models Trained on Code | Chen et al. (OpenAI), 2021 | [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) | Unbiased pass@k estimator |
| Adding Error Bars to Evals | Miller (Anthropic), 2024 | [arXiv:2411.00640](https://arxiv.org/abs/2411.00640) | Standard errors, clustering, paired differences |
| AI Agents That Matter | Kapoor et al., 2024 | [arXiv:2407.01502](https://arxiv.org/abs/2407.01502) | Cost-controlled agent evaluation; holdouts |

---

**That is the whole run.** Go back to the [Contents](./README.md), open the [Runbook](runbook.html) for recipes, or the [Techniques index](techniques.html) to find any method by name.

[← Back to Contents](./README.md)
