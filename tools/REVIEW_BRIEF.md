# Brief for an independent correctness review of course sections

You are reviewing sections of a public graduate course website (ENTC 689 · From Classical Machine Learning to Modern (Generative) AI). Each section is one HTML file under `site/lectures/chNN/`. Students will trust every number, formula and answer key, so your job is to find what is **wrong**, by recomputing it yourself. You did not write these sections and you have no reason to believe they are right.

## Rules
- **Report only. Do not edit any file under `site/` or `tools/`.** Do not run git, do not start servers, do not use a browser.
- Put every temporary file in your own subfolder of the scratchpad, named `review-<your chapter>/`.
- Recompute with `uv run --no-project --python 3.12 --with numpy==1.26.4 python -c "…"` (add `--with scipy==1.12.0 --with scikit-learn==1.4.2` when needed). The shared module is `site/py/course.py`; to import it, add `site/py` to `sys.path`.
- A claim you could not recompute is "unverified", not "ok". Say so.

## What to check, in every assigned file
1. **Numbers in prose, worked examples and tables.** Every stated value ("about 0.156", "after three steps the loss is…", a table row, a confusion-matrix metric, a probability). Recompute each one from the setup the text gives.
2. **Polls and predict widgets.** `data-answer` counts options from 0. Work out the correct option yourself first, then compare. Check that `data-why` (and any explanation after it) argues for the same option and is itself correct.
3. **Exercises.** Each has `script.starter`, `script.tests` and `script.solution`. The tests contain a reference implementation in `_`-prefixed names, written by the same author as the solution, so "solution passes" proves only that they agree. Check the reference against the mathematics in the section. Also flag tests so weak that a clearly wrong answer would pass, and hints that name the wrong mistake.
4. **Formulas against code.** Where a formula in the text sits next to a Python cell (or the text describes what a simulation computes), check they are the same thing: signs, factors of 1/2 or 1/n, n vs n−1, log base, axis conventions, index ranges.
5. **Statements of fact.** Definitions, theorem statements, "always/never" claims, complexity claims, historical dates and attributions, descriptions of what a library function does by default (scikit-learn 1.4, NumPy 1.26). Flag anything false, or true only under conditions the text does not state.
6. **Printed output the text relies on.** If the prose says "the cell prints 0.93" or "you should see three clusters", run the cell's code and check.
7. **Internal consistency.** The same quantity given two different values, symbols used with two meanings, a glossary definition that contradicts the section.

Do not report style, wording, layout or pedagogy preferences. Do not report things that are merely simplified for teaching unless the simplification makes the statement false.

## Your report
For each problem, one entry:
- `file` and the unit's `data-id` (or cell / exercise / poll id)
- the claim as written (short quote)
- what is actually true, with the recomputed value
- the command or reasoning that shows it
- severity: **wrong** (a student would learn something false or get a wrong answer key), **misleading**, or **nit**
- the smallest correction you would make

End with: how many numeric claims, polls/predicts and exercises you checked per file, and a list of anything left unverified. If a file is clean, say so in one line. Keep the report factual and under 700 words.
