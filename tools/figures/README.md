# Figure generators

Scripts that compute the inline SVG figures of the section files, so every number in a figure is computed, not typed.
Each `figNN.py` writes `figNN.json` (one SVG string per figure) in the current folder; the SVG was then pasted
into `site/lectures/chNN/…`. `svgkit.py` holds the shared helpers (palette classes only, no fixed colors).

    cd tools/figures && uv run --with numpy python fig23.py

- `fig21.py`, `fig21b.py`: Section 2.1 (dot product, angle and projection, matrix roles, Ax two ways, determinant)
- `fig22.py`: Section 2.2 (eigenvector idea, covariance eigenvectors of the 40 course points)
- `fig23.py`: Section 2.3 (secants, partial derivatives, gradient, Jacobian, Hessian, finite-difference error)
- `fig24.py`: Section 2.4 (die mean and spread, joint table, five distributions)
- `fig25.py`: Section 2.5 (likelihood, log-likelihood, mean of a normal, KL split)
- `slide_layout.py`: helper used to give Chapter 2 slides the Chapter 1 layout (heading, one line, big figure; the rest to notes-only)
- `fig21c.py`: Section 2.1 norms (formula, value for x = (3, −4) and unit shape per column)
- `texify.py`: turns formula labels in figures into typeset math (MathJax in a foreignObject); run it on a section after pasting a generated figure
- `fig23b.py`: Section 2.3 Jacobian figure (fits the frame; block sizes follow the matrix shapes)
- `fig21m.py`: Section 2.1 matrix slides on one running example A = [[2, 1], [0, 3]], x = (1, 2): roles, rows, columns, determinant, inverse, order of products
- `fig24b.py`: Section 2.4 extra visuals (same mean different spread, independence area diagrams, 68–95–99.7, central limit theorem histograms)
- `fig24c.py`: the first, hand-placed 2.4 mind map (superseded by `secmaps.py`; kept for reference)
- `secmaps.py` + `secmap_specs.py`: "The section at a glance" mind map of every section (`svg.secmap`), the unit right after the section head. The spec lists 4 or 5 parts per section (color, title, mini picture from `PICS`, branch label, entries as unit ids); the script lays them out, checks ids and length budgets, and replaces the `…-glance` unit in place (`python3 secmaps.py` or `python3 secmaps.py ch04`). After a section gains or loses units, update its spec and re-run.
- `fig31.py` … `fig35.py` + `layout31.py` … `layout35.py`: Chapter 3 in the Chapter 1 layout. Each `fig3N.py` computes the section's figures into `fig3N.json`; each `layout3N.py` (run from `site/`: `python3 ../tools/figures/layout3N.py`) rewrites the section's units in place from that JSON, idempotently. `units.py` holds the shared `Units` helper, the `IC` line-icon set and `card()` for `.ccard` icon cards. Chapter 3 animations live in `site/js/widgets-ch03b.js` (c3sweep), `-ch03c.js` (c3rlloop), `-ch03d.js` (c3drift) and `-ch03e.js` (c3complexity).
  The layout scripts were brought up to the restructured numbering on Dec 1, 2026: re-running any of `layout31.py` … `layout35.py` leaves the current section files unchanged. When you edit a Chapter 3 section's text by hand, make the same edit in its `layout3N.py`, or a later re-run will undo it.
- `fig41.py` + `layout41.py`: Section 4.1 in the Chapter 1 layout (visual-first redo of Chapter 4 against the instructor's "Supervised Machine Learning" deck). `fig41.py` computes every figure into `fig41.json` (recipe, the chapter's models, anatomy of a line, residual squares, Gaussian noise, closed form vs. gradient descent on the 40 course points, centroid and covariance, derivation flow, design matrix, plane in 3-D, projection, R²) and prints the numbers quoted in the text; `layout41.py` (run from `site/`) rewrites every teaching unit of 4.1 in place, keeping the glance and Python units. The animation `c4squares` lives in `site/js/widgets-ch04d.js`. Edit 4.1's teaching text in `layout41.py`, not in the HTML, or a re-run will undo it.
- `fig42.py` + `layout42.py`: Section 4.2 extended with the deck's gradient-descent slides (42-59). `fig42.py` computes `fig42.json` (gradient descent in one picture, the algorithm flow chart, learning curves for four step sizes, the worked example's three steps, least squares vs. gradient descent, the three variants) and prints the quoted numbers and the data of the `c4gdsync` animation (`site/js/widgets-ch04d.js`). `layout42.py` (run from `site/`) keeps 4.2's own units and shared widgets and inserts the new units; edit the new units' text there.
