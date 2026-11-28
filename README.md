# ENTC 689 · AI & Machine Learning — course notes

Interactive lecture notes and slides with simulations, runnable Python, pen annotations, polls and student Q&A.

## Open it on your computer

From this folder, run:

```bash
python3 -m http.server 8765 --directory site
```

Then open <http://localhost:8765/>. (Opening `site/index.html` by double-clicking will not work: the lectures and Python need a web server.)

## Present a lecture

Open a lecture, click **Slides**, and use the arrow keys or a clicker. **Presenter view** opens a second window with notes and a timer. Keys: P pen, H highlighter, E eraser, Z undo, B blank screen, L spotlight, T timer, F fullscreen.

## Put it online

Upload the `site` folder to any static web host (GitHub Pages, a department server). Keep `site/pyodide` so Python runs without depending on an outside service.

## Write a new lecture

See the **Authoring guide** page in the site, or `CLAUDE.md`. Start from `site/lectures/_template.html`.
