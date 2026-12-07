# ENTC 689 · From Classical Machine Learning to Modern (Generative) AI — interactive course notes

Static course website: course hub, chapters split into **sections** that each work as **notes** and as **slides** from one source, simulations, runnable and auto-graded **Python** (Pyodide), pen annotations, class polls, presenter view, student questions, print/save.

## Fixed decisions (do not change without asking)
- **Python only.** No MATLAB anywhere.
- **TAMU look:** Aggie maroon `#500000` (`--maroon`), Oswald capitals for section titles and labels, subsection headings in the notes in Open Sans bold in normal case (instructor, Nov 2026); on slides every title has the same size and position, a thin maroon rule under it (style H1) and Oswald small capitals in which the real capitals are taller (style L2) (instructor, Nov 2026), so write titles in sentence case and capitalize names (AI, NumPy) as usual, Open Sans UI, Source Serif 4 reading text, JetBrains Mono code. Light and dark themes; every color is a CSS token in `site/index.html`. The only institutional logo is the Texas A&M (Engineering) logo, in the header and in the slide corner next to the course logo (instructor, Nov 2026; files `site/img/tamu-*.png` from the instructor's slide master). Do not add other institutional logos.
- **Maroon is the brand accent, not the only color** (instructor, Nov 2026). Headings, buttons and links stay maroon; figures, diagrams, cards and simulations should use the figure palette `--p-blue --p-teal --p-gold --p-green --p-purple --p-orange --p-rose --p-slate` (each with a `-soft` fill) so visuals are colorful and easy to tell apart.
- **One look per kind of block** (instructor, Nov 2026): simulations, animations and other interactive figures (`.bench`) get the blue frame with an "Interactive" tab; Python cells and read-only listings (`.cell`) get the Python-blue edge and Python logo; graded exercises stay maroon. These come from `site/index.html` automatically: never restyle a single block or widget frame, and use `.btn.primary`, `.ctl output` and range inputs as usual (they turn blue inside a bench).
- **Visual-rich sections** (instructor, Nov 2026): many figures, animations, tool logos and links. The instructor's decks are full of visuals: use the deck's own image or photo when the instructor asks for it (as with the zebra/crosswalk photo in 1.4), otherwise recreate it as SVG or a widget. Never swap a real image the instructor asked for back to a drawing.
- **Public on GitHub:** repo `sabit-ekin/entc689-ai`, live at https://sabit-ekin.github.io/entc689-ai/. Everything under `site/` is public. Never put there: graded homework/exam content, copied third-party text, uncited third-party figures, student information, the instructor's email/phone/office. `slides/` and `syllabus/` are git-ignored private reference material.
- **Publishing: standing go-ahead for checked work** (instructor, Dec 3, 2026: "publish when checked"). Merge into `main` and publish once the checks below pass (checker, `node --check`, browser), then tell the instructor what went live and the version. `main` is what `publish-site.sh` publishes; do content work on a branch and merge only finished, checked work. Ask first for anything not checked, or not something the instructor asked for.
- One of 4–5 courses; each course is its own folder under `Dropbox/TAMU/Claude/Courses/` and its own repo (see the `interactive-lecture` skill).

## Course facts (Spring 2027 syllabus)
Mon/Wed 10:20–11:35 AM · AIEN M113 · first class Jan 20, 2027 · 16 weeks; exams after Weeks 4, 11, 14; project proposal Week 8; final project Weeks 15–16. Recommended books: Watt/Borhani/Katsaggelos *Machine Learning Refined* (2nd ed.); Bishop & Bishop *Deep Learning: Foundations and Concepts* (2024); Goodfellow/Bengio/Courville *Deep Learning* (2016); Foster *Generative Deep Learning* (2nd ed.).

## Outline: chapter → section → subsection (three levels, numbered automatically)
- The plan lives in **`site/js/course-plan.js`**: chapters (numbered in order, with the syllabus weeks they cover) and each chapter's sections. Supervised ML and Unsupervised ML are ONE chapter each (never "I/II"). Chapter 2 is self-paced review.
- A **section** is one file `site/lectures/chNN/MM-slug.html`, one web page (`#lecture-N-M`) and one slide deck (`#lecture-N-M-slides`). Its number N.M comes from its position in the plan; subsections are N.M.1, N.M.2… **Never type heading numbers.**
- `python3 tools/update_ready.py` rewrites the plan's `ready` list from the files that exist. A section not in `ready` shows as "coming soon".

## Layout
```
site/                      the website (deployed as-is)
  index.html               shell: CSS tokens + all views
  js/course-plan.js        THE course plan (chapters, sections, ready list)
  js/app.js                router, section loading, notes/slides engine, class tools, search, print/save
  js/gd-lib.js             GD.* canvas helpers + the 40-point dataset
  js/widgets-gd.js         gdstory, gdmult, gdbench, sgd, predict, poll
  js/sims.js               logreg, overfit, kmeans, nnplay, pca
  js/widgets-chNN[a|b].js  each chapter's own simulations (loaded only when that chapter opens)
  js/code.js               Python editor/runner, exercises, read-only listings
  js/resources-data.js     the Resources page (#resources): links by topic, rendered by app.js; checked by tools/check_links.py
  js/ink.js, js/feedback.js
  py/course.py             datasets + plotting helpers shared by browser, checks and students
  lectures/chNN/MM-slug.html   section files;  lectures/_template.html = starting point
  pyodide/                 in-browser Python 3.12: numpy 1.26, matplotlib 3.5, scipy 1.12, scikit-learn 1.4
tools/check_lecture.py     structure + Python checks (run with `uv run`)
tools/update_ready.py      refresh the ready list
tools/update_rankings.py   refresh site/data/rankings.json, the saved fallback for the live rankings figure in 1.7 (widget c1ranks fetches Arena on Hugging Face and SWE-bench live in the browser; run this before publishing)
tools/serve.py             local preview without caching (port 8770)
slides/extracted/*.md      text of the instructor's old decks (private; outlines only, no equations/figures)
```

## Writing a section
Start from `site/lectures/_template.html`; `ch04/02-gradient-descent.html` and `ch07/02-minibatch-sgd.html` are complete worked examples.

**Units.** A file is a `lecture-meta` JSON block followed by `<section class="unit" data-id="cNN-sMM-name" data-title="Short slide title">` blocks. Each unit is one block of notes AND one slide.
- First unit: `class="unit section-head"` with the only `<h2>` (the section title from the plan), a 2–3 sentence intro and a `.goals` list. Every other unit has exactly one `<h3 class="sub">`.
- `.f` = revealed one at a time in slides · `.notes-only` = hidden in slides · `<aside class="aside">` = margin note (notes only) · `<div class="speaker">` = speaker notes (never shown to students in notes).
- **A unit must fit a 16:9 slide** (what is not `.notes-only`): a heading plus about five short lines, OR a heading plus one figure and two lines, OR a heading plus one simulation and nothing else. Put the longer explanation in `.notes-only` paragraphs: the notes should read like a good textbook section, the slides like a clean deck.
- The unit right after the section head is "The section at a glance", a clickable mind map of the section (instructor, Nov 2026). Do not write it by hand: add the section to `tools/figures/secmap_specs.py` and run `python3 tools/figures/secmaps.py chNN` from `tools/figures/`; re-run it whenever the section's units change.
- End the teaching part of each section with a "Check your understanding" unit (poll) and a "Take-aways" unit, then a "Practice" unit (see Practice below). **All Python comes after the Practice unit, as ONE subsection** (instructor, Nov 2026): every unit after the Practice unit carries `class="unit py"`; the app numbers them together as "N.M.k Python (self-study)" and lists them once in the contents. That is the title of every Python slide and the heading where the Python starts in the notes; each unit's own `<h3 class="sub">` becomes a smaller subtitle under it (instructor, Nov 2026, for the whole course). the "In Python" units, read-only listings and exercises, in their original order. A teaching unit does not hold code: refer to it as "the code at the end of this section". Notes-only cells that belong to a teaching unit go in a "More Python for this section" unit whose slide lists what it holds.

**Math.** `\( … \)` inline, `$$ … $$` display inside `<div class="eq">`. Define every symbol. Hover explanations: `\class{sym-KEY}{\eta}` plus `"symbols": {"KEY": "…"}`. Terms: `<dfn>term</dfn>` plus a `"glossary"` entry with the same text.

**Figures.** Redraw as inline SVG (`<svg class="fig" viewBox=…>`; classes `.axis .curve .tan .step .lbl`) or as a simulation. Color with the palette: put `class="p-blue"` (etc.) on a `<g>` and use `.pf` (soft fill + colored stroke), `.ps` (colored stroke), `.pd` (solid fill), `text.pt` (colored text), `text.h` (bold label), `text.sm` (small). `svg.fig.big` for a figure that is the main thing on its slide, `svg.fig.big.xl` for one that is the whole slide (heading plus figure only). No hard-coded colors that only work in one theme.
- **Animations** are widgets (`whenSeen` + Replay + reduced-motion end state, see `site/js/widgets-ch01b.js`), never CSS animations inside section HTML (those start when the HTML is inserted, not when seen).
- **Tool logos and links:** `<div class="logo-grid" data-widget="logos"><a href="https://official.site/" data-logo="slug"><b>Name</b><span>one line</span></a>…</div>` (`compact` class for name-only tiles). Logo shapes come from `site/js/logo-data.js`, generated by `tools/make_logo_data.py` from Simple Icons (the collection is CC0; an icon with its own license is marked in the data). **A tool missing there uses its real, official logo** (instructor, Nov 2026, a standing rule for every company and tool logo): take it from the tool's own site (its SVG logo or icon, else its favicon or touch icon), save it as `site/img/logos/<slug>.svg|png` with editor metadata and scripts removed and a fixed fill that reads on white, add it to `IMG` in `site/js/logos.js`, and list it in `site/img/CREDITS.md`. A lettered badge is only the last resort when no logo file can be found. Logos only identify the tool next to them. Link to the tool's official site; `tools/check_links.py` checks every link.
- **Colored cards:** `<div class="ccards"><div class="ccard p-teal"><b>Title</b>text</div>…</div>`. **Chat transcripts:** `<div class="chat"><div class="u">…</div><div class="a bad">…</div></div>`. **Prompt anatomy:** `.prompt-anat` with `<span class="part p-blue"><i>role</i>…</span>`.
- **Images from other sources** are allowed, cited (instructor, Nov 2026): figures from research papers, photos from the instructor's decks, openly licensed photos. Prefer the paper's own figure file (arXiv source) over a screenshot, and pick one figure or panel that reads on a 16:9 slide. Every such image is cited three ways: (1) a caption credit, `<figure class="photo"><img src="img/x.jpg" alt="…" width="…" height="…"><figcaption>… <span class="credit">Figure 1 of Author et al., Year, license</span></figcaption></figure>` (wrap text and photo in `<div class="media"><div>…text…</div><figure class="photo">…</figure></div>` to set them side by side); (2) the work in the section's `"references"`; (3) a row in `site/img/CREDITS.md` (file, source URL, author, license as stated on the source page: CC BY, CC BY-NC-ND, or "all rights reserved; used for teaching with citation"). Use a CC BY-NC-ND figure whole and unmodified (no crop, recolor or composite). Store images in `site/img/` and commit them by explicit path so they cannot go missing. Company and tool logos: use the official logo (see Tool logos above).

**Worked examples.** `<div class="example" data-title="Short title"><div class="ex-prob">…the problem, with its numbers…</div><div class="ex-sol"><ol class="ex-steps"><li><span>…</span></li></ol><p class="ex-ans">…the answer…</p></div></div>`. The app numbers them per section ("Example 3.2.1"), hides the solution behind a "Show solution" button in the notes, and makes it the next click in slides. Add `f` or `notes-only` to the outer div as usual. Every number in an example is computed, not asserted.

**Boxes.** `<div class="box def">`, `box thm`, `box pit` with a leading `<b>Label</b>`. **Tables.** `<div class="tw"><table class="tbl">…</table></div>` (styled in `index.html`; scrolls sideways on phones).

**Python cells.** `<div class="cell" data-cell="cNN-sMM-x"><script type="text/x-python">…</script></div>`
- Runs in the browser: Python 3.12, **numpy 1.26, matplotlib 3.5, scipy 1.12, scikit-learn 1.4** only. No pandas, seaborn, torch, tensorflow, internet access or file downloads. Use plain matplotlib calls that exist in 3.5.
- Prefer from-scratch NumPy (instant). A scikit-learn cell makes the student's browser download ~75 MB once, so use at most one or two per section, say so in the text, and mark them `class="cell notes-only"`.
- Keep each cell under ~3 seconds and ~40 lines, seeded and deterministic, with printed output or a figure worth looking at.
- `from course import …` (see `site/py/course.py`): `x, y` (40 points), `linear_data, blobs, two_classes, moons, circles, xor, spiral, shapes_image, train_test_split, standardize, accuracy, plot_points, plot_decision_boundary, COLORS`. Do not edit `course.py`; define any other data inside the cell.
- Code that cannot run in a browser (PyTorch, Hugging Face): add `data-static` and a `data-note`; it becomes a read-only listing with a Copy button.

**Exercises.** `<div class="exercise" data-ex="cNN-sMM-ex1" data-title="Exercise · auto-graded">` with `.ex-q`, `script.starter` (runs without error, clear `# TODO`), `script.tests` (several `check("what", condition, "hint that names the mistake")`, with a reference implementation in `_`-prefixed names), `script.solution` (only the corrected function; it is run after the starter). The starter must fail at least one test and the solution must pass all.

**Practice** (instructor, Dec 2026). Every section has one Practice unit right after the Take-aways and before the Python: `<section class="unit practice" data-id="cNN-sMM-practice" data-title="Practice">` with `<h3 class="sub">Practice</h3>` and ONE `<div class="practice" data-widget="practice">` holding 10 `<div class="pq" data-type="…">` items (instructor, Dec 2026; add new ones after the existing items, never reorder them) (engine `site/js/practice.js`; `_template.html` has an example of every type). Types: `choice` (optional `data-confidence`), `twotier` (answer + reason), `tf` (false statements name the wrong word in `data-fix` and the replacements in `data-alts`), `cloze` (gaps + word bank), `num` (`data-answer`, `data-tol`), `estimate` (range), `order` (Parsons lines with one trap), `bug`, `sort` (bins), `critique` (a made-up chatbot answer with wrong sentences), `explain` (model answer + idea checklist). Every option gets a `.why`; a `.hint` for retries. Students see one card at a time, retry (full credit first try, half after), and get a summary with "Retry missed". Under every section's stack, "Make new problems with your own chatbot" opens a panel with steps, choices (how many, what kind, level, one at a time or all at once with answers at the end) and an editable prompt built from the section (goals, subsections, take-aways, two of its questions as examples of the style, a link to the section file on the live site) to paste into any chatbot. **Computational items (`num`, `estimate`, any choice whose answer is a computed number) carry a detailed worked solution `.sol` and a key script** `<script type="text/x-python" class="key">` that sets `answer`; `check_lecture.py` runs it and compares with `data-answer`. Practice is ungraded self-study: no graded homework or exam questions. Each part of the course gets a "Mixed review" page (`#review-N`, linked in the side menu) that draws shuffled questions from the Practice units of that part's ready sections. Add `('practice','Practice')` to the section's map in `secmap_specs.py`. Where the section already has a unit `cNN-sMM-practice` (a teaching unit "… in practice"), the Practice unit is `cNN-sMM-selfcheck` and its map entry `('selfcheck','Practice')`.

**Interactions.** `data-widget="predict"` (+ `data-answer`, counted from 0, + `data-why`, followed by a `.reveal-target` in the same unit, or at the top of the next unit when prediction and simulation do not fit on one slide), `data-widget="poll"` (+ `data-poll` id, `data-answer`), and simulations `<div class="bench" data-widget="NAME" data-title="Playground · …"></div>`. Add interactivity where it teaches something ("what happens if…"), not as decoration.
- **Playground or Explainer** (instructor, Dec 2026): every widget title starts with its kind, while the frame keeps its "Interactive" tab. `Playground · …` when the student sets things up and runs them (sliders, dragging, typing, choosing values or data, training something); `Explainer · …` when the widget leads through one idea in order (Next/Previous, Step, Replay, or a switch between a few fixed views). An animation is an Explainer. Quizzes stay `Practice · …`; `Chart` and `Live data` stay. Add each new widget to `KIND` in `tools/widget_kinds.py` and run it (it also fixes the generators in `tools/figures`). The same split names outside tools on the Resources page.

**References.** `"references": [{"text": "Author, Title, publisher/venue, year. Chapter/section.", "url": "https://…"}]` in the meta block; they render at the end of the section and on the References page. Anchor on the four course books. Only cite works you are certain exist; give a URL only for stable official pages (scikit-learn.org, numpy.org, pytorch.org, huggingface.co, distill.pub, arxiv.org/abs/…, playground.tensorflow.org, and a tool's own official site), and every URL is checked before publishing.

**Acronyms.** Spell out every acronym at its first use in each section, in the notes and on the slides: "principal component analysis (PCA)", or for a name "BERT (Bidirectional Encoder Representations from Transformers)" (instructor, Nov 2026). `python3 tools/define_acronyms.py` reports any that are not; `--write` inserts them.

**Voice.** Plain, direct, second person where natural; short sentences; one idea per paragraph; concrete examples before formulas. Write fresh prose: the old decks are outlines to draw topics from, not text to copy. No emoji.

## Writing a simulation (`site/js/widgets-chNN.js`)
```js
(function () {
  const W = (window.Widgets = window.Widgets || {});
  W.c4knn = function (el, ctx) { /* build DOM inside el */ return { redraw() {}, onSlide() {}, play() {}, destroy() {} }; };
})();
```
- Name widgets `cN…` (chapter prefix) so names never collide. Build all inner DOM yourself using host classes: `.bench-h` (header; put `<b>` + `el.dataset.title`), `.bench-b` (two-column body: visual left, controls right), `.panel`, `.ctl` > `.r` (`<label for>` + `<output>`) + `<input type=range>`, `.btns`, `.btn`/`.btn.primary`, `.metrics` (three stat tiles), `.mini`, `.chk`. Extra CSS goes in ONE injected `<style>` with classes prefixed `.cN-`, sized in `em`.
- Helpers on `window.GD`: `GD.fit(canvas, aspect)` → `{ctx, w, h, dpr}` (handles devicePixelRatio; call at the start of every draw), `GD.css('--token')`, `GD.reducedMotion()`, `GD.onTheme(cb)`.
- Read colors from tokens at draw time (`--ink --ink-2 --line --sunk --surface --maroon-ink --ink-blue --good --warn --c-low --c-high`). Light and dark must both work.
- Draw a complete initial state immediately (seeded data); `redraw()` re-measures and repaints and must return quietly when the canvas is hidden (`!canvas.offsetParent`). Stop timers when hidden and in `destroy()`. Respect reduced motion (no autoplay; Play jumps to the end). Unique input ids (use a counter). Pointer events for dragging, `touch-action:none` only on draggable canvases. Keep canvases ≤ ~19em tall so the widget fits a slide.

## Checks before calling a section done
1. `node --check site/js/*.js`
2. `uv run tools/check_lecture.py site/lectures/chNN` — zero errors (it runs every cell, and each exercise on starter and solution).
3. Browser (`python3 tools/serve.py`, http://localhost:8770): notes and slides for each section; no console errors; math renders (no red MathJax errors); every simulation draws and responds; each Python cell runs **in the browser** (the harness uses a newer matplotlib); slides do not overflow at 1280×800; no horizontal scroll at 375 px; dark mode readable.
4. Every numeric claim, worked example and answer key is computed, not asserted.

## Publishing
- GitHub Pages serves the `gh-pages` branch, generated from `site/` by `sh publish-site.sh` (stamps a version so browsers fetch fresh files, pushes `main`, updates `gh-pages`). Standing go-ahead once checked (see Fixed decisions); report what went live and check the live site afterward.
- claude.ai Artifact copies (older, secondary): course site `https://claude.ai/artifact/Vxng77AN8gZYLnDvEXkGSY`, design gallery `https://claude.ai/artifact/6JGtusPW9XVgKQDPP1gSnd`. The Claude host rejects `.zip/.whl/.py`, so Python cannot run there. Do not republish them unless asked.

## Known gotchas
- Standalone HTML needs `[hidden]{display:none!important}`; canvases in grid cells need `width:100%`.
- Lecture fragments are inserted with `innerHTML`; their `<script>` blocks never execute (they hold Python/JSON).
- Duplicate element ids silently break controls. The harness checks ids across the whole site.
- `git add -A` can be blocked when the tree holds files this session did not write; stage explicit paths.
- The app's `.claude/launch.json` preview may serve a stale folder; use `tools/serve.py`.
