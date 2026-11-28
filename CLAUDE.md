# ENTC 689 · AI & Machine Learning — interactive course notes

Static course website: course hub, lectures that work as both **notes** and **slides** from one source, simulations, runnable/auto-graded **Python** (Pyodide), pen annotations, class polls, presenter view, student questions & comments, print/save.

## Fixed decisions (do not change without asking)
- **Python only.** No MATLAB anywhere (removed by request).
- **TAMU look:** Aggie maroon `#500000` (`--maroon`), Oswald headings, Open Sans UI, Source Serif 4 reading text, JetBrains Mono code. Light and dark themes; every color is a CSS token in `site/index.html`.
- No institutional logos; the mark is a ∇ in a square.
- **Public on GitHub** (instructor's decision): repo `sabit-ekin/entc689-ai`, live at https://sabit-ekin.github.io/entc689-ai/. Never put graded homework/exam solutions, copyrighted third-party figures, or any student information in this repo; everything here is public.
- This is one of 4–5 courses. Each course is its own folder under `Dropbox/TAMU/Claude/Courses/` and its own repo/Pages site; start new ones with the `interactive-lecture` skill.

## Publishing to GitHub Pages
Pages serves the `gh-pages` branch, which is generated from `site/` (the token cannot push workflow files, so no GitHub Actions). After committing on `main`, run `sh publish-site.sh` (pushes `main`, then splits `site/` into `gh-pages`). Ask before pushing; pushing publishes publicly.

## Layout
```
site/                     the website (deploy this folder as-is)
  index.html              shell: CSS tokens + all views (home, lecture, lab, glossary, feedback, guide, presenter, vote)
  js/app.js               LECTURES list, router, notes/slides engine, class tools, search, print/save, pen dock
  js/widgets-gd.js        gdstory, gdmult, gdbench, sgd, predict, poll widgets
  js/sims.js              logreg, overfit, kmeans, nnplay, pca widgets
  js/code.js              Python editor, runner (Pyodide + numpy + matplotlib), auto-graded exercises
  js/ink.js               pen / highlighter / eraser layers per section
  js/feedback.js          student questions & comments (shared db on claude.ai, localStorage elsewhere)
  js/gd-lib.js            shared math/drawing helpers + the 40-point dataset (`course` module data)
  lectures/lN.html        one fragment per lecture; lectures/_template.html is the starting point
  pyodide/                self-hosted Python runtime + wheels (numpy, matplotlib and deps)
design-concepts/          the four early design options (reference only)
```

## Course facts (from the Spring 2027 syllabus, kept privately in `syllabus/`, git-ignored)
Title: *From Machine Learning to Modern AI: Fundamentals, Tools, and Applications* · Spring 2027 · Mon/Wed 10:20–11:35 AM · AIEN M113 · first class Jan 20, 2027 · 16 weeks; exams after Weeks 4, 11, 14; project proposal Week 8; final project Weeks 15–16. Content is organized in **chapters numbered in order** (`n` in `LECTURES`; `#lecture-4` = Chapter 4); each chapter lists the syllabus weeks it covers in `w: [first, last]`. Supervised ML (Weeks 3–4) and Unsupervised ML (Weeks 5–6) are each ONE chapter, never "I/II". Chapter 2, Linear algebra and probability refreshers, is self-paced review (`review: true`, no class week). Figure, definition, theorem and exercise labels use the chapter number (Figure 4.1, Exercise 4.1); heading numbers are automatic. The schedule lives in `LECTURES` in `site/js/app.js`. Never publish the instructor's email, phone or office, or the syllabus PDF, on the public site.

## Adding a lecture
1. Copy `site/lectures/_template.html` → `site/lectures/lN.html`.
2. Add one entry to `LECTURES` at the top of `site/js/app.js` (`file`, `desc`; move `current: true` to the week's lecture).
3. Outline is at most **three levels**: chapter (title unit with `<h1>`) → section (unit with `<h2>`, optionally `class="unit section-head"` as an opener slide) → subsection (unit with `<h3 class="sub">`). Leave `<span class="no"></span>` empty: `numberHeadings()` in app.js fills 4.1 / 4.1.1 automatically and the sidebar nests them. Each `<section class="unit" data-id="lN-..." data-title="...">` = one notes block and one slide. Unit ids must be unique across the site (prefix with `lN-`).
4. Markup vocabulary (full table in the Authoring guide view, `#guide`):
   - `.f` revealed step-by-step in slides · `.notes-only` · `.aside` margin note · `.speaker` speaker notes
   - math `\( \)` / `$$ $$`; symbol hover `\class{sym-KEY}{...}` + `"symbols"` in the `lecture-meta` JSON; `<dfn>` + `"glossary"` entry
   - boxes `.box.def|thm|pit`
   - `<div class="cell" data-cell="id"><script type="text/x-python">…</script></div>` (add `data-plot="gd"` to draw `ws`/`bs` paths)
   - `<div class="exercise" data-ex="id">` with `script.starter`, `script.tests` (use `check(name, cond, hint)`), `script.solution`; add new exercise ids to `exIds` in `renderHome()` in app.js
   - widgets: `<div class="bench" data-widget="gdbench|sgd|logreg|overfit|kmeans|nnplay|pca">`, `data-widget="predict"` (+ a following `.reveal-target`), `data-widget="poll"`
5. Keep each unit small enough to fit a 16:9 slide; long explanations go in `.notes-only`.

## Checks before calling something done
- `node --check site/js/*.js`
- Preview: `python3 -m http.server 8766 --directory site` (run in the background) and open `http://localhost:8766/#lecture-N` and `#lecture-N-slides`. After edits, force-refresh: the browser caches the JS and lecture files.
- In each new lecture: math renders; every widget draws; each exercise **fails on the starter and passes on the solution**; Python cells run; slides fit (no clipped bottoms) at 1280×800; no horizontal scroll at 375px; dark mode readable.
- No duplicate element ids (a past bug: a duplicate `id` silently broke a slider).

## Publishing to claude.ai (Artifact)
- Course site: `https://claude.ai/artifact/Vxng77AN8gZYLnDvEXkGSY` — publish `site/index.html` with `root` = `site`, `files` = every `js/*.js` and `lectures/*.html`, and `url` = that link. **Do not include `pyodide/`**: the host rejects `.zip`/`.whl`, so Python cannot run there (the cell says so). Do not rename or re-encode those files to get around it.
- Capabilities (keep on republish by omitting `capabilities`, or restate exactly):
  `db` rules `feedback` read view / write admin, `feedback/{self}` write interact, `answers` read view / write admin; `user` scopes `["profile"]`; `downloads: true`.
- Students need **Contributor** access to post questions. Printing is blocked on the Claude host.
- Design gallery: `https://claude.ai/artifact/6JGtusPW9XVgKQDPP1gSnd` (source now `design-concepts/index.html`; pass the `url` when republishing).

## Known gotchas
- Standalone HTML needs `[hidden]{display:none!important}` or elements with `display:grid/flex` ignore `hidden`.
- Canvases inside grid cells need `width:100%` or they stay at 300px.
- matplotlib in Pyodide needs `six` loaded explicitly (done in `code.js`); every wheel listed in `pyodide-lock.json` for matplotlib must exist in `site/pyodide/`.
- MathJax `\class{}` needs the `[tex]/html` extension (configured in `index.html`).
- Lecture fragments are fetched and inserted with `innerHTML`; their `<script>` blocks never execute (they hold Python/JSON data).
