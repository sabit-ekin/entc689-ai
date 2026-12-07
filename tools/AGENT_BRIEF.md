# Brief for writing course sections (shared by all section authors)

You are writing sections of the interactive course notes for **ENTC 689 · From Classical Machine Learning to Modern (Generative) AI** (a graduate course for engineering-technology students: they know Python and basic calculus, linear algebra and probability; many are new to ML). The notes are a public website where every section is both readable notes and a slide deck, with simulations, runnable Python and auto-graded exercises.

## Read first (in this order)
1. `CLAUDE.md` — the authoring rules. Follow them exactly.
2. `site/lectures/_template.html` — the section skeleton.
3. `site/lectures/ch04/02-gradient-descent.html` and `site/lectures/ch07/02-minibatch-sgd.html` — two finished sections. Match their quality, tone and markup.
4. `site/js/widgets-gd.js` — how simulations are written (see `W.gdbench` and `W.sgd`), and `site/js/gd-lib.js` for the `GD.*` helpers.
5. `site/py/course.py` — datasets and plotting helpers available to Python cells.
6. The `<style>` blocks in `site/index.html` — the CSS classes and color tokens you may use.

## What a good section looks like
- 8 to 14 units. Starts with the section-head unit (intro + goals), ends with "Check your understanding" (a poll) and "Take-aways".
- Intuition and a concrete example before the formula. Every symbol defined. Worked numbers where they help.
- The notes read like a clear textbook section (use `.notes-only` paragraphs for depth); the slide view of each unit is uncluttered and fits 16:9.
- At least one simulation that answers a "what happens if…" question, one runnable NumPy cell, one auto-graded exercise, one predict-then-reveal or poll, and at least two references.
- Figures are redrawn as inline SVG or simulations. Never `<img>`.
- Glossary entries for every new term (`<dfn>`), symbol hovers for the key symbols.

## The old slide decks
`slides/extracted/*.md` holds the text of the instructor's old decks: slide titles, bullet text and notes only (no equations, no figures). Use them as an outline of what the instructor covers and in what order. They may contain typos and mistakes. Do not copy their wording; write fresh prose. Leave out anything that is course logistics, quizzes, project guidelines, names of people or organizations, or marketing-style claims. The instructor explicitly said you may restructure and improve.

## Hard rules
- Create ONLY the files named in your assignment. Do not edit `site/index.html`, `site/js/app.js`, `site/js/course-plan.js`, `site/js/code.js`, `site/py/course.py`, `CLAUDE.md`, or any other chapter's files. If you need something those files lack, work around it and say so in your report.
- Do not use the browser, do not start servers, do not run git commands, do not install anything globally.
- Other authors are working at the same time and share the scratchpad. Put ALL your temporary files in your own subfolder named after your chapter (for example `<scratchpad>/ch08/`), give them distinctive names, and never write test output to a path inside `site/`. One author's test script has already overwritten another's widget file.
- Ids: units `cNN-sMM-name`, cells `cNN-sMM-name`, exercises `cNN-sMM-exK`, polls `cNN-sMM-qK` (NN = chapter, MM = section, two digits). Element `id` attributes inside widgets must be generated with a counter.
- Widget names start with your chapter prefix (given in the assignment) and live only in your widget file.
- In-browser Python has numpy 1.26, matplotlib 3.5, scipy 1.12, scikit-learn 1.4 and nothing else. Keep matplotlib usage basic (figure/subplots, plot, scatter, bar, hist, imshow, contour/contourf, legend, labels, titles). scikit-learn cells: at most one or two per section, `class="cell notes-only"`, and the text says the first run downloads about 75 MB. PyTorch code is allowed only as `data-static` listings.
- Every number you state (a worked example, a table value, an "about 0.156", an answer key) must come from a calculation you actually ran. Poll and predict answers count from 0.
- No emoji. No em-dash asides. Plain, direct sentences.
- Do not number definitions, theorems, figures, simulations or exercises (write `Definition · Gradient descent`, `Figure.`, `Exercise · auto-graded`): section and subsection numbers are added automatically and other numbers go stale.

## How to check your work (required before you report)
1. `node --check site/js/<your widget file>` — must pass.
2. Test the pure logic of your simulations (the math, not the DOM) with a short throwaway `node -e` script: keep algorithm code in plain functions so this is possible, and say in your report what you tested.
3. `uv run tools/check_lecture.py <each of your section files>` — must end with 0 errors. It runs every Python cell and runs each exercise against its starter (must fail a test) and its solution (must pass all). Fix warnings too unless you explain why not.
4. Verify numbers with `uv run --no-project --python 3.12 --with numpy==1.26.4 python -c "…"` (add `--with scikit-learn==1.4.2 --with scipy==1.12.0` if needed).
5. Re-read each unit as a slide: is everything that is not `.notes-only` small enough for one 16:9 slide? Is a simulation alone in its unit (heading + optional one-line prompt + widget)?

## Your report (keep it factual, under 400 words)
- Files written, with unit counts per section.
- Widget names defined, and which existing widgets you reused.
- Exercise ids and what each tests.
- What you verified and how (commands), and anything you could NOT verify (you cannot see the rendered page: say so, and list the things most worth a visual check).
- References you cited that have URLs.
- Anything you were unsure about or deliberately left out.
