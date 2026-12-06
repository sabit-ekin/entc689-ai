# Playgrounds: how a lab is built

The Playgrounds tab (`#playgrounds`) lists full-page labs. Each lab (`#play-<slug>`) compares several methods
on the same data, and has an **Inspector**: click anything in the picture and it explains why it came out that
way, with the formula and the current numbers. `classify.js` is the reference lab: read it first.

## Files of one lab
| file | what it holds |
|---|---|
| `js/play/catalog.js` | the gallery card (title, blurb, methods, notes sections, thumbnail). `ready: true` shows it. |
| `js/play/<slug>-algo.js` | the algorithms, **pure** (no DOM, no `window`), UMD like `classify-algo.js`: in node `module.exports`, in the browser `window.PGA.<slug>`. Builds on `pgmath.js` (`window.PGM`). |
| `js/play/<slug>.js` | the page: `PG.register('<slug>', (body, api) => { …; return { destroy() {} }; })` |
| `tools/play_tests/test_<slug>.py` | checks of the algorithms against closed forms, NumPy, SciPy or scikit-learn; run with `uv run tools/check_playgrounds.py <slug>` |

app.js loads `pgmath.js`, `core.js`, `<slug>-algo.js`, `<slug>.js` in that order, then calls the mount function.
`body` is the empty working area inside the blue "Interactive" frame. `api.params` holds the settings from the link
(`#play-slug?k=v&…`); `api.save(obj)` writes them back (keep links shareable); `api.about(html)` sets the text under
the lab ("How to use this lab", "Things to try"; MathJax `\( \)` works there). `destroy()` must stop every timer,
animation frame, observer and listener on `window`/`document`.

## The kit (`core.js`, `window.PG`)
- `PG.layout(body)` → `{ rail, stage, insp }`: controls on the left, the picture in the middle, the Inspector on the right.
  The lab area has a **fixed height**; the rail and the Inspector scroll inside. Nothing may change the height when you
  step, play, hover or pin. Inside `stage` lay out one or more `PG.canvas(stage, {label, caption, drag})` (they fill
  the grid cells; give `L.stage` a class and style grid columns/rows in one injected `<style>` with a lab prefix).
- `PG.canvas(parent, o).fit()` → `{ ctx, w, h }` in CSS pixels (device pixel ratio handled). Call at the start of every
  draw. `visible()` is false when hidden: return early.
- `PG.view(box, w, h, {equal, pad})` maps data ↔ pixels (`X, Y, ix, iy, sx, sy`).
- Drawing helpers: `PG.field`, `PG.contour`, `PG.marker` (circle/square/triangle: shape as well as color),
  `PG.ellipse` (covariance ellipse), `PG.arrow`, `PG.text` (with `halo`), `PG.seq(t)` (sequential color).
- `PG.col()` → colors read from the CSS tokens **at draw time** (`cls` = class colors, `P` = the eight palette colors,
  `ink ink2 line surface sunk maroon good warn font mono dark`). Never hard-code a color. Redraw on `PG.onTheme(cb)`.
- `PG.pointer(canvas, { down, drag, up, click, hover, leave })` in canvas CSS pixels. Return `true` from `down` to
  capture a drag. Set `touch-action: none` (`drag: true` on the canvas) only on canvases you drag on.
- Controls: `PG.ui.group(rail, title)`, `slider` (`map/unmap` for log scales, `onInput`, `onChange`), `select`, `seg`
  (segmented buttons), `check`, `buttons`, `metrics` (stat tiles), `legend`, `note`. `PG.runner(parent, {step, reset,
  draw, toEnd, speeds, visible})` gives Play/Pause, Step, Reset and speed; it stops when hidden and, under reduced motion,
  Play jumps to the end (`toEnd`).
- `PG.inspector(L.insp, { explain(sel), idle(), same(a, b), onPin })`. A selection is any object `{ kind, id, … }`
  naming a thing in the picture. Call `insp.hover(sel)` on hover, `insp.toggle(sel)` on click, `insp.refresh()`
  after **every** state change (step, refit, slider). The Inspector re-explains the pinned thing from the current
  state, so the math always matches the picture. `explain` returns a card:
  `{ kicker, title, color, body (HTML, may hold \( \)), tex (display formula or list), steps ([HTML]), rows ([[name,
  value]]), mini(ctx, w, h) (a small drawing), foot }`. `idle()` explains the current method when nothing is selected.
  Draw the selected thing highlighted (ring, path, receptive field…) using `insp.active()`.
- Numbers: `PG.fmt(x, d)` for text, `PG.tex.n / vec / row / mat` for MathJax.

## Rules
- **Correct first.** Every formula in the Inspector is filled from the same fitted/stepped object the canvas draws.
  The algorithm file is tested in node: compare to scikit-learn/NumPy/SciPy or to a closed form. A lab is not
  ready until `uv run tools/check_playgrounds.py <slug>` passes.
- **Look:** palette colors for figures (`--p-blue …`), maroon only for the brand; light and dark both readable; the
  frame comes from the host (`.bench`), never restyle it. Extra CSS: one injected `<style id="<slug>-style">` with
  classes prefixed by the lab (`.cl-…` in classify), sized in `em`.
- **Ids:** only through `PG.id()`; the site checks for duplicate ids.
- **Text:** plain, short sentences, second person; spell out every acronym the first time in the lab (Inspector idle
  text and about text); no emoji. Python is not used here (vanilla JavaScript only, no libraries, no network).
- **Performance:** a draw under ~16 ms while dragging; cache expensive fields; coarser grids while dragging; long
  training runs a few steps per animation frame.
- **Phones:** at 375 px the stage, then the rail, then the Inspector stack; no horizontal scroll.
- **Accessibility:** canvases have `aria-label`s; the Inspector is `aria-live`; keyboard: canvases are focusable, give
  Enter/arrows a sensible meaning where it fits.
