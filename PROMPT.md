# Maintaining *Training* — conventions for humans and agents

This file is excluded from the site build. Read it before adding or changing a chapter, a technique, a recipe, a lab or a glossary term.

## What the book is

Forty-two chapters (`00`–`41`) in seven parts plus four instrument pages:

| Page | Source | Data |
|---|---|---|
| Contents (home) | `README.md` | `_config.yml` → `navigation` |
| The Runbook | `runbook.md` | `_data/recipes.yml` |
| Technique Index | `techniques.md` | `_data/techniques.yml`, `_data/families.yml` |
| The Lab Bench | `labs.md` | `_data/labs.yml` |
| Glossary | `glossary.md` | `_data/glossary.yml` |

`assets/data/search.json` (the <kbd>/</kbd> palette) and `assets/data/techniques.json` (for agents) are Liquid templates over the same data, so they update when the data does. `llms.txt` is generated the same way from `navigation` and the data files.

## Chapter format

```markdown
---
title: "Chapter title"
description: "One or two sentences used for the meta description and the search palette."
related:
  - { id: lm-pretrain, why: "What the reader will find in the companion guide." }   # ids from _data/related.yml
---

[← Back to Contents](./README.md)

# Chapter Title

> **The one-sentence version:** …

## Sections …

## Key Takeaways
## Check Yourself      <details class="check"><summary>Question</summary><p>Answer</p></details>
## References          | Source | Author / Org, Year | Link | What this chapter takes from it |

**Next:** [Chapter NN+1 — Title](NN+1_slug.md) — one line on why.

[← Back to Contents](./README.md)
```

Rules:

- **No inline `style=`** anywhere. Use the classes in `assets/css/descent.css`: `.callout` (`note`, `pitfall`, `ponder`, `hw`), `.cards`/`.card`, `.chip`, `.c1`–`.c6` (colour slots that set `--k`).
- **Numbers carry a source and a date**, and the date appears in the prose when a figure can go stale (hardware prices, benchmark results, framework support).
- **Prefer a measured toy over an asserted claim.** If the chapter says "X beats Y", try to show it with a small runnable experiment.
- Link to chapters with `NN_slug.md` in Markdown (Jekyll rewrites to `.html`) and to instrument pages with `runbook.html`, `techniques.html#t-ID`, `glossary.html#g-ID`.
- A new chapter also needs an entry in `_config.yml` → `navigation` (with `n:` and `ch: true`); the sidebar, pager, search and `llms.txt` follow from it.

## Figures, algorithm plates and labs

- **Plate** (static SVG drawn by `assets/js/tr-figs.js`):
  `<figure class="plate" data-plate="NAME"><div class="fig"></div><figcaption><span class="fg-no">Plate N.M</span> Caption.</figcaption></figure>`
- **Algorithm plate** (step-through pseudo-code bound to a figure):
  `<figure class="algo" data-fig="NAME" data-intro="…">` with `<li data-s="k" data-note="…">` lines; `k` indexes the figure's `states` array in `TRFIG`.
- **Lab**: `<div class="lab" data-lab="ID"></div>`. The builder lives in `assets/js/tr-labs.js`; its maths must be a pure function in `assets/js/tr-core.js` with a check in `tools/test_labs.js`. Register it in `_data/labs.yml` (`id, name, ch, k, what`) and add it to `labs.md`.

## Techniques, recipes, glossary

- **Technique card** — add a record to `_data/techniques.yml` (fields documented at the top of that file: `id, name, sym, fam, ch, year, mat, scale, what, when, cost, tools, ref, url`) and place `{% include tech.html id="ID" %}` in its chapter. The Index picks it up automatically; the anchor is `#t-ID`.
- **Recipe** — add a record to `_data/recipes.yml` (`id, name, kind, status` = `reported` or `starting point`, `model, hw, hp, notes, src, url, k`), place `{% include recipe.html id="ID" %}` in the chapter, and add the id to the right group in `runbook.md`. Only mark a recipe *reported* if every hyperparameter is in the cited source.
- **Glossary term** — add `{ id, t, ch, d }` to `_data/glossary.yml`; the definition must stand alone in one or two sentences. The page sorts and groups terms itself.

## Code blocks

A ` ```python ` block followed by a ` ```text ` block is executed by `tools/run_snippets.py`, which **rewrites the text block with the real output**. Write the prose after running it, and quote numbers from the output, not from a draft.

- Keep blocks CPU-only, under a minute, seeded and `OMP_NUM_THREADS=1`-friendly.
- Mark blocks that need a GPU, several processes, a download or a cluster with `# no-run` as the first line; those have no `text` block.
- `--check` lets another CPU move low-order digits and nothing else: words, booleans, line counts and whole numbers must match exactly; decimals may move 2 % (or two units in the last printed digit); numbers below 1e-5 on both sides count as rounding error.
- A training-loop demo amplifies that noise. If its point survives but its digits do not, put `<!-- check: rtol=R -->` on the line before its code fence (readers never see it): every number in the block may then move by that fraction. Use the smallest R that a run on different hardware needs (the CI log prints how far each block moved), and write the prose so its claims hold across that spread — quote a number as what this run printed, never as exact. Never widen R to hide a real change: re-run without `--check` and update the prose instead.
- A demo that only shows its point for a lucky seed is a bug: average over many parameters, seeds or trials until the printed result is stable.

## Checks before you push

```bash
python3 tools/run_snippets.py --check [0-9]*.md     # every printed output is current
node tools/test_labs.js                             # lab maths against known values
LC_ALL=C.UTF-8 bundle exec jekyll build --baseurl /training
grep -n 'style="' [0-9]*.md README.md runbook.md techniques.md labs.md glossary.md   # must print nothing
```

`.github/workflows/check.yml` runs the same checks on every push (the snippet job pins Python, NumPy and PyTorch to the versions the outputs were made with; it reports drift without blocking, because GitHub's runners do not all share one CPU).

Then open the built site and look at the pages you touched in light and dark themes and at phone width; the browser console must stay clean.
