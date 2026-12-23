# CLAUDE.md: Training 101

Instructions for any assistant (or person) editing this repository. PROMPT.md is the authoring spec.

## Standing rules from the owner

1. **The last page is always the references page.** `sources.md` stays the final entry of `_config.yml` → `navigation`. It
   is generated from the `## References` table of every page and `tools/sources_extra.yml`: add the source there and run
   `python3 tools/build_sources.py`.
2. **The appearance selector is a paint-palette icon, icon only** (`#prefsOpen`). Never a label, never "Aa".
3. **Be creative and visual.** Every chapter has figures or a live lab, and ends with a summary for a ten-year-old with
   something to try (`_data/ten.yml`, printed by `_includes/ten.html`).
4. **Nothing appears out of nowhere.** The Big Picture comes first.
5. **Numbers are honest.** Computed, printed by code that ran, or cited with a date. A lab that simplifies says so.
6. **Plain words** in everything new. No hype, no emoji. No inline `style=` in Markdown.

## Build and check

```bash
bundle exec jekyll build --baseurl /training          # LC_ALL=C.UTF-8
node tools/test_labs.js                               # lab arithmetic
node tools/test_bigpic.js                             # the drawing, and every number in its text (bigpic.facts.js)
python3 tools/build_sources.py --check                # sources.md matches the References tables
python3 tools/check_reader.py _site /training         # the rules above, and every internal link
python3 tools/run_snippets.py --check [0-9]*.md       # code blocks print what the chapters say
```

## Layout

- The Big Picture is one real training run. `tools/make_run.py` trains a model of 619,904 numbers on the text of this guide
  (about ten minutes on four processor cores, PyTorch) and writes `assets/js/run.js`. The run depends on the text of the
  chapters, so a new run gives new numbers: then change `_data/bigpic.yml` where `test_bigpic.js` says so.
- Drawing in `assets/js/bigpic.js`, camera in `tour.js` and `tour.css` (shared with sibling guides; the `--t-*` colours at the
  end of `tour.css` are this guide's).
- `assets/js/tr-core.js`: pure functions of the labs, `tr-labs.js`: the labs, `_data/labs.yml` lists them.
- `footbar.js` (star, bookmark, share, cite, visitor count) is the same file in every guide: change it everywhere at once.
  `_includes/seo.html` writes the preview card and citation tags.
