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
- `fig111.py`: Section 11.1 toy word embeddings for the c11embed widget (PPMI + SVD on a synthetic corpus, a t-SNE map with each cluster spread for legibility, analogy and cosine checks); writes `fig111.json`, whose numbers are pasted into `site/js/widgets-ch11a.js`
- `fig112.py`: Section 11.2 self-attention numbers: the hand-built attention head on "The animal didn't cross the street because it was too tired/wide" (c11attn widget and the "it" figure SVG), the worked example, the √d_k scaling data (c11scale), the T² cost table, n-gram context counts and the permutation check; writes `fig112.json`, whose numbers are in `site/js/widgets-ch11b.js` and the section file
- `fig113.py`: Section 11.3 multi-head attention numbers: the three toy heads (meaning, previous word, next word) on the 11.2 sentence (c11mha widget and the arcs figure), the one-head blur example, the two-head worked example, the random split-head data for h = 1…12 (c11split), the parameter counts for BERT-base and GPT-3, and the key-value cache table; writes `fig113.json`, whose numbers are in `site/js/widgets-ch11c.js` and the section file
- `fig114.py`: Section 11.4 positional encoding numbers: the word-order demo ("the dog bit the man" vs "the man bit the dog" through one seeded attention layer), the d = 4 worked example, the d = 32 facts used by the c11pe widget and the predict question (length 4, p10·p13 = p40·p43, distances), the rotation check, the RoPE worked example, the ALiBi bias and the learned-table sizes; also draws the order, binary-counter, waves, dot-vs-offset, rotation and ALiBi figures (kept in `fig114.json`) and pastes them into `site/lectures/ch11/04-positional-encoding.html`
- `fig115.py`: Section 11.5 transformer block numbers: the tiny feed-forward worked example (d = 2, d_ff = 4), layer norm and RMSNorm of (2, 4, 6, 8) with the scale and shift checks, GELU and Swish values and minima, the SwiGLU hidden size for LLaMA 7B (11,008), exact parameter counts for GPT-2 small, BERT-base, LLaMA 7B and GPT-3 (the same rule as the c11params widget), and the depth experiment (residual only, post-norm, pre-norm; the same code as the `c11-s05-depth` cell); also draws the two-jobs, FFN, key-value, activations, SwiGLU, residual-stream, post/pre-norm and parameter figures (kept in `fig115.json`) and pastes them into `site/lectures/ch11/05-transformer-block.html`
- `fig21m.py`: Section 2.1 matrix slides on one running example A = [[2, 1], [0, 3]], x = (1, 2): roles, rows, columns, determinant, inverse, order of products
- `fig24b.py`: Section 2.4 extra visuals (same mean different spread, independence area diagrams, 68–95–99.7, central limit theorem histograms)
- `fig24c.py`: the first, hand-placed 2.4 mind map (superseded by `secmaps.py`; kept for reference)
- `secmaps.py` + `secmap_specs.py`: "The section at a glance" mind map of every section (`svg.secmap`), the unit right after the section head. The spec lists 4 or 5 parts per section (color, title, mini picture from `PICS`, branch label, entries as unit ids); the script lays them out, checks ids and length budgets, and replaces the `…-glance` unit in place (`python3 secmaps.py` or `python3 secmaps.py ch04`). After a section gains or loses units, update its spec and re-run.
- `fig31.py` … `fig35.py` + `layout31.py` … `layout35.py`: Chapter 3 in the Chapter 1 layout. Each `fig3N.py` computes the section's figures into `fig3N.json`; each `layout3N.py` (run from `site/`: `python3 ../tools/figures/layout3N.py`) rewrites the section's units in place from that JSON, idempotently. `units.py` holds the shared `Units` helper, the `IC` line-icon set and `card()` for `.ccard` icon cards. Chapter 3 animations live in `site/js/widgets-ch03b.js` (c3sweep), `-ch03c.js` (c3rlloop), `-ch03d.js` (c3drift) and `-ch03e.js` (c3complexity).
  The layout scripts were brought up to the restructured numbering on Dec 1, 2026: re-running any of `layout31.py` … `layout35.py` leaves the current section files unchanged. When you edit a Chapter 3 section's text by hand, make the same edit in its `layout3N.py`, or a later re-run will undo it.
