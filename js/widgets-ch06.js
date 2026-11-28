/* Chapter 6 simulations: neural network fundamentals.
     Widgets.c6perceptron  the perceptron learning rule on draggable 2-D points
     Widgets.c6xor         a fixed 2-2-1 step network that solves XOR (input space and hidden space)
     Widgets.c6act         activation explorer: f(z) and f'(z) on shared axes
     Widgets.c6loss        loss explorer: regression (MSE, MAE, Huber) and classification (cross-entropy)
     Widgets.c6forward     step-through forward pass on a 2-3-1 network
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }.
   The math lives in plain functions on window.C6 so it can be tested without a DOM
   (in node: set global.window = {} and require this file).
   The injected <style> also carries table.c6-tbl, which the Chapter 6 section files use. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const HAS_DOM = typeof document !== 'undefined';
  const W = (root.Widgets = root.Widgets || {});
  const C6 = (root.C6 = {});

  /* =====================================================================
     Pure logic (no DOM)
     ===================================================================== */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  // error function, Abramowitz & Stegun 7.1.26 (absolute error below 1.5e-7)
  function erf(x) {
    const s = x < 0 ? -1 : 1, a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
    const p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return s * (1 - p * Math.exp(-a * a));
  }
  const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));              // standard normal CDF
  const phi = z => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI); // standard normal density
  Object.assign(C6, { mulberry32, mean, sigmoid, erf, Phi, phi });

  /* ---------- perceptron ----------
     Points are { x, y, c } with label c = +1 or -1. Score s = w·(x, y) + b.
     A point is a mistake when c·s <= 0 (a point exactly on the boundary counts as a mistake).
     One update: w <- w + c·(x, y), b <- b + c. Points are visited in cyclic order. */
  const pt = a => ({ x: a[0], y: a[1], c: a[2] });
  C6.PRESETS = {
    separable: [
      [1.27, 1.42, 1], [1.56, 0.97, 1], [0.98, 1.21, 1], [1.45, 1.6, 1], [1.12, 0.86, 1], [1.68, 1.31, 1],
      [-0.11, 0.21, -1], [0.24, -0.32, -1], [-0.42, -0.14, -1], [0.08, 0.46, -1], [0.41, 0.05, -1], [-0.27, -0.51, -1]
    ],
    and: [[0, 0, -1], [0, 1, -1], [1, 0, -1], [1, 1, 1]],
    or: [[0, 0, -1], [0, 1, 1], [1, 0, 1], [1, 1, 1]],
    xor: [[0, 0, -1], [0, 1, 1], [1, 0, 1], [1, 1, -1]]
  };
  C6.percPoints = name => (C6.PRESETS[name] || C6.PRESETS.separable).map(pt);
  C6.percNew = () => ({ w: [0, 0], b: 0, i: 0, updates: 0, last: -1 });
  C6.percScore = (S, p) => S.w[0] * p.x + S.w[1] * p.y + S.b;
  C6.percMistakes = (S, pts) => pts.filter(p => p.c * C6.percScore(S, p) <= 0).length;
  // Apply the next update (if any). Returns the index of the point used, or -1 when no point is a mistake.
  C6.percStep = function (S, pts) {
    const n = pts.length;
    for (let k = 0; k < n; k++) {
      const j = (S.i + k) % n, p = pts[j];
      if (p.c * C6.percScore(S, p) <= 0) {
        S.w[0] += p.c * p.x; S.w[1] += p.c * p.y; S.b += p.c;
        S.updates++; S.last = j; S.i = (j + 1) % n;
        return j;
      }
    }
    S.last = -1;
    return -1;
  };
  C6.percRun = function (pts, cap) {
    const S = C6.percNew();
    while (S.updates < cap && C6.percStep(S, pts) >= 0) { /* keep updating */ }
    return { S, converged: C6.percMistakes(S, pts) === 0 };
  };

  /* ---------- XOR network (2 inputs, 2 step hidden units, 1 step output) ----------
     h1 = step(x1 + w·x2 - 0.5)      (w = 1: fires for "x1 OR x2")
     h2 = step(x1 + x2 + b2)         (b2 = -1.5: fires for "x1 AND x2")
     y  = step(h1 + v2·h2 - 0.5)     (v2 = -1: "h1 and not h2") */
  const step = z => (z >= 0 ? 1 : 0);
  C6.step = step;
  C6.XOR_DEFAULT = { w: 1, b2: -1.5, v2: -1 };
  C6.xorHidden = (P, x1, x2) => [step(x1 + P.w * x2 - 0.5), step(x1 + x2 + P.b2)];
  C6.xorOut = (P, h) => step(h[0] + P.v2 * h[1] - 0.5);
  C6.xorTable = P => [[0, 0], [0, 1], [1, 0], [1, 1]].map(x => {
    const h = C6.xorHidden(P, x[0], x[1]), y = C6.xorOut(P, h), t = x[0] ^ x[1];
    return { x, h, y, t, ok: y === t };
  });

  /* ---------- activation functions: value f and derivative d ---------- */
  C6.ACTS = {
    step: { name: 'Step', f: z => step(z), d: () => 0, fdisc: true,
      note: '<b>Range {0, 1}.</b> The slope is 0 everywhere except at the jump, so gradient descent gets no signal. This is the activation of the original perceptron.' },
    sigmoid: { name: 'Sigmoid', f: sigmoid, d: z => sigmoid(z) * (1 - sigmoid(z)),
      note: '<b>Range (0, 1).</b> The slope peaks at 0.25 (z = 0) and falls below 0.05 once |z| is above about 2.9. Use it at the output when you need a probability.' },
    tanh: { name: 'Tanh', f: Math.tanh, d: z => 1 - Math.tanh(z) ** 2,
      note: '<b>Range (−1, 1), centered at zero.</b> The slope peaks at 1 (z = 0) and falls below 0.05 once |z| is above about 2.2.' },
    relu: { name: 'ReLU', f: z => Math.max(0, z), d: z => (z > 0 ? 1 : 0), ddisc: true,
      note: '<b>Range [0, ∞).</b> The slope is exactly 1 for every z > 0, so it never saturates on that side. For z < 0 the slope is 0: a unit that stays there stops learning.' },
    leaky: { name: 'Leaky ReLU (α = 0.1)', f: z => (z > 0 ? z : 0.1 * z), d: z => (z > 0 ? 1 : 0.1), ddisc: true,
      note: '<b>ReLU with a small slope α for z < 0.</b> Drawn with α = 0.1 so you can see it; 0.01 is the usual value. The gradient is never exactly zero.' },
    elu: { name: 'ELU (α = 1)', f: z => (z > 0 ? z : Math.exp(z) - 1), d: z => (z > 0 ? 1 : Math.exp(z)),
      note: '<b>Range (−α, ∞).</b> Linear for z > 0, and a smooth curve that levels off at −α for z < 0. Its outputs average closer to zero than those of ReLU.' },
    gelu: { name: 'GELU', f: z => z * Phi(z), d: z => Phi(z) + z * phi(z),
      note: '<b>z·Φ(z), with Φ the standard normal CDF.</b> A smooth ReLU that dips to about −0.17 near z = −0.75. The usual choice in transformers.' },
    swish: { name: 'Swish / SiLU', f: z => z * sigmoid(z), d: z => sigmoid(z) * (1 + z * (1 - sigmoid(z))),
      note: '<b>z·σ(z).</b> Almost the same shape as GELU, with a slightly deeper dip (about −0.28 near z = −1.28).' }
  };
  C6.SAT = 0.05; // a region counts as saturated when |f'(z)| is below this
  // Contiguous z-intervals of [z0, z1] where |f'| < C6.SAT. Intervals narrower than 0.5 are dropped:
  // they are places where the slope only crosses zero (the dip of GELU and Swish), not flat regions.
  C6.satBands = function (act, z0, z1, n) {
    const out = []; let start = null;
    n = n || 400;
    for (let i = 0; i <= n; i++) {
      const z = z0 + (z1 - z0) * i / n, sat = Math.abs(act.d(z)) < C6.SAT;
      if (sat && start === null) start = z;
      if (!sat && start !== null) { out.push([start, z]); start = null; }
    }
    if (start !== null) out.push([start, z1]);
    return out.filter(b => b[1] - b[0] >= 0.5);
  };

  /* ---------- losses ---------- */
  C6.LOSS_Y = [2.0, 2.4, 2.7, 3.0, 3.2, 3.6, 4.1]; // seven targets; mean 3.0, median 3.0
  C6.LOSS_OUT = 9;                                   // the optional outlier
  C6.HUBER_D = 1;
  C6.mse = (ys, p) => mean(ys.map(y => (p - y) ** 2));
  C6.mae = (ys, p) => mean(ys.map(y => Math.abs(p - y)));
  C6.huber1 = (r, d) => (Math.abs(r) <= d ? 0.5 * r * r : d * (Math.abs(r) - 0.5 * d));
  C6.huber = (ys, p, d) => mean(ys.map(y => C6.huber1(p - y, d)));
  C6.median = ys => { const s = ys.slice().sort((a, b) => a - b), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  // minimizer of a convex 1-D function on [lo, hi] by ternary search
  C6.argmin = function (f, lo, hi) {
    for (let i = 0; i < 200; i++) { const a = lo + (hi - lo) / 3, b = hi - (hi - lo) / 3; if (f(a) < f(b)) hi = b; else lo = a; }
    return (lo + hi) / 2;
  };
  C6.bce = (p, y) => -(y ? Math.log(p) : Math.log(1 - p));

  /* ---------- forward pass on a 2-3-1 network ---------- */
  C6.FWD_DEFAULT = { W1: [[1, -1], [0.5, 0.5], [-1, 2]], b1: [0.5, -1, -1], W2: [1, -2, 3], b2: 0.5 };
  C6.FWD_ACTS = { relu: z => Math.max(0, z), tanh: Math.tanh, sigmoid };
  // seeded random weights, rounded to one decimal in [-2, 2] so they can be checked by hand
  C6.fwdRandom = function (seed) {
    const r = mulberry32(seed * 7919 + 13), v = () => Math.round((4 * r() - 2) * 10) / 10 || 0.5;
    return { W1: [[v(), v()], [v(), v()], [v(), v()]], b1: [v(), v(), v()], W2: [v(), v(), v()], b2: v() };
  };
  C6.fwd = function (net, x, act) {
    const g = C6.FWD_ACTS[act] || C6.FWD_ACTS.relu;
    const z1 = net.W1.map((w, j) => w[0] * x[0] + w[1] * x[1] + net.b1[j]);
    const a1 = z1.map(g);
    const z2 = net.W2.reduce((s, w, j) => s + w * a1[j], net.b2);
    return { z1, a1, z2, a2: sigmoid(z2) };
  };

  if (!HAS_DOM) { if (typeof module !== 'undefined' && module.exports) module.exports = C6; return; }

  /* =====================================================================
     DOM helpers
     ===================================================================== */
  const G = root.GD;
  const CSS = `
.c6 .bench-h b { flex: 0 1 auto; min-width: 0; }
.c6-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c6 canvas { outline: 1px solid var(--line); outline-offset: -1px; background: var(--surface); }
.c6 canvas.c6-drag { touch-action: none; }
.c6 .metrics b { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.c6-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 2.9em; }
.c6-note b { color: var(--ink); }
.c6-select { font: 600 1em var(--ui); width: 100%; padding: .4em .5em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c6-pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .6em; }
.c6-seg .btn { flex: 1; }
.c6-seg .btn[aria-pressed="true"] { background: var(--maroon); border-color: var(--maroon); color: var(--on-maroon); }
.c6-check { display: flex; gap: .5em; align-items: center; font: 600 .82em var(--ui); cursor: pointer; }
.c6-check input { accent-color: var(--maroon); width: 1.1em; height: 1.1em; margin: 0; }
table.c6-tt { width: 100%; border-collapse: collapse; font: 600 .78em/1.3 var(--mono); font-variant-numeric: tabular-nums; }
table.c6-tt th, table.c6-tt td { padding: .22em .3em; border-bottom: 1px solid var(--line); text-align: center; }
table.c6-tt th { font: 700 .85em var(--ui); color: var(--ink-2); }
.c6-ok { color: var(--good); } .c6-no { color: var(--warn); }
table.c6-tbl { width: 100%; border-collapse: collapse; margin: .3em 0 1em; font: 400 .92em/1.45 var(--ui); }
table.c6-tbl th { text-align: left; font: 600 .82em var(--head); letter-spacing: .08em; text-transform: uppercase; color: var(--maroon-ink); border-bottom: 2px solid var(--line); padding: .3em .6em; }
table.c6-tbl td { border-bottom: 1px solid var(--line); padding: .35em .6em; vertical-align: top; }
html.slides table.c6-tbl { font-size: 1.08em; }
`;
  if (!document.getElementById('c6-css')) {
    const s = document.createElement('style');
    s.id = 'c6-css'; s.textContent = CSS;
    document.head.appendChild(s);
  }

  const mk = (tag, cls, html) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  };
  const reduced = () => !!(G && G.reducedMotion && G.reducedMotion());
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  function rgb(c) {
    c = (c || '').trim();
    if (c[0] === '#') {
      if (c.length === 4) c = '#' + c.slice(1).split('').map(ch => ch + ch).join('');
      const n = parseInt(c.slice(1, 7), 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    const m = c.match(/[\d.]+/g);
    return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }
  const rgba = (c, a) => { const v = rgb(c); return `rgba(${v[0] | 0},${v[1] | 0},${v[2] | 0},${a})`; };
  // theme colors, read at draw time so both themes work
  const theme = () => ({
    ink: css('--ink'), ink2: css('--ink-2'), line: css('--line'), sunk: css('--sunk'), surface: css('--surface'),
    a: css('--maroon-ink'), b: css('--ink-blue'), good: css('--good'), warn: css('--warn'),
    font: css('--ui') || 'sans-serif', mono: css('--mono') || 'monospace'
  });
  const num = (v, d) => (isFinite(v) ? (Object.is(+v.toFixed(d), -0) ? 0 : v).toFixed(d).replace('-', '−') : '∞');

  let uid = 0, seq = 0;
  // header + two-column body; returns the visual column, the control panel and an id generator
  function shell(el, key, title, hint) {
    el.textContent = '';
    el.classList.add('c6');
    const n = ++uid, id = s => `c6${key}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    head.append(b, mk('span', 'c6-hint', hint));
    const body = mk('div', 'bench-b'), vis = mk('div'), panel = mk('div', 'panel');
    body.append(vis, panel);
    el.append(head, body);
    return { id, vis, panel };
  }
  function canvas(label, drag) {
    const cv = mk('canvas', drag ? 'c6-drag' : null);
    cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', label);
    return cv;
  }
  function slider(ui, key, label, o, onInput) {
    const box = mk('div', 'ctl'), r = mk('div', 'r'), lab = mk('label', null, label), out = mk('output'), inp = mk('input');
    inp.type = 'range'; inp.id = ui.id(key);
    lab.htmlFor = inp.id; out.setAttribute('for', inp.id);
    inp.min = o.min; inp.max = o.max; inp.step = o.step; inp.value = o.value;
    const show = () => { out.textContent = o.fmt(+inp.value); };
    inp.addEventListener('input', () => { show(); onInput(+inp.value); });
    show();
    r.append(lab, out); box.append(r, inp); (o.into || ui.panel).append(box);
    return { inp, box, set(v) { inp.value = v; show(); } };
  }
  function select(ui, key, label, options, value, onChange) {
    const box = mk('div', 'ctl'), lab = mk('label', null, label), sel = mk('select', 'c6-select');
    sel.id = ui.id(key); lab.htmlFor = sel.id;
    options.forEach(([v, text]) => { const o = mk('option'); o.value = v; o.textContent = text; sel.append(o); });
    sel.value = value;
    sel.addEventListener('change', () => onChange(sel.value));
    box.append(lab, sel); ui.panel.append(box);
    return sel;
  }
  function buttons(ui, list, cls) {
    const row = mk('div', 'btns' + (cls ? ' ' + cls : ''));
    const out = list.map(([text, primary, fn]) => {
      const b = mk('button', 'btn' + (primary ? ' primary' : ''));
      b.type = 'button'; b.textContent = text; b.id = ui.id('b' + (++seq));
      b.addEventListener('click', fn);
      row.append(b);
      return b;
    });
    ui.panel.append(row);
    return out;
  }
  function metrics(ui, labels) {
    const box = mk('div', 'metrics');
    const out = labels.map(l => {
      const d = mk('div'), b = mk('b', null, '–'), s = mk('span');
      s.textContent = l; d.append(s, b); box.append(d);
      return b;
    });
    ui.panel.append(box);
    return out;
  }
  function checkbox(ui, key, label, checked, onChange, into) {
    const lab = mk('label', 'c6-check'), inp = mk('input');
    inp.type = 'checkbox'; inp.id = ui.id(key); inp.checked = checked;
    inp.addEventListener('change', () => onChange(inp.checked));
    lab.append(inp, document.createTextNode(label));
    (into || ui.panel).append(lab);
    return inp;
  }
  // Size a canvas (height = width / ratio, capped so it fits a slide) and clear it.
  // Returns null when the canvas is not laid out, so callers skip drawing.
  function fit(cv, ratio, capEm) {
    if (!cv.offsetParent) return null;
    const w = cv.clientWidth;
    if (!w) return null;
    const fs = parseFloat(getComputedStyle(cv).fontSize) || 16;
    const h = Math.max(40, Math.round(Math.min(w / ratio, fs * (capEm || 19))));
    cv.style.height = h + 'px';
    const dpr = Math.min(2, root.devicePixelRatio || 1);
    const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
    const c = cv.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    return { c, w, h, fs };
  }
  // isotropic world -> pixel map; box = [x0, x1, y0, y1] is fitted inside the canvas
  function isoMap(w, h, b) {
    const s = Math.min(w / (b[1] - b[0]), h / (b[3] - b[2]));
    const cx = (b[0] + b[1]) / 2, cy = (b[2] + b[3]) / 2;
    return {
      s, X: x => w / 2 + (x - cx) * s, Y: y => h / 2 - (y - cy) * s,
      inv: (px, py) => [cx + (px - w / 2) / s, cy - (py - h / 2) / s],
      box: [cx - w / 2 / s, cx + w / 2 / s, cy - h / 2 / s, cy + h / 2 / s]
    };
  }
  // keep the part of a convex polygon where a·x + b·y + c >= 0
  function clipHalf(poly, a, b, c) {
    const out = [], n = poly.length;
    for (let i = 0; i < n; i++) {
      const p = poly[i], q = poly[(i + 1) % n], fp = a * p[0] + b * p[1] + c, fq = a * q[0] + b * q[1] + c;
      if (fp >= 0) out.push(p);
      if ((fp >= 0) !== (fq >= 0)) { const t = fp / (fp - fq); out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]); }
    }
    return out;
  }
  function fillPoly(c, m, poly, color) {
    if (poly.length < 3) return;
    c.beginPath();
    poly.forEach((p, i) => (i ? c.lineTo(m.X(p[0]), m.Y(p[1])) : c.moveTo(m.X(p[0]), m.Y(p[1]))));
    c.closePath(); c.fillStyle = color; c.fill();
  }
  const rectOf = m => [[m.box[0], m.box[2]], [m.box[1], m.box[2]], [m.box[1], m.box[3]], [m.box[0], m.box[3]]];
  // the line a·x + b·y + c = 0 across the whole view
  function drawLine(c, m, a, b, c0, color, width, dash) {
    const n2 = a * a + b * b;
    if (!n2) return null;
    const cx = (m.box[0] + m.box[1]) / 2, cy = (m.box[2] + m.box[3]) / 2, d = (a * cx + b * cy + c0) / n2;
    const px = cx - d * a, py = cy - d * b, L = 20 / Math.sqrt(n2);
    c.save();
    c.strokeStyle = color; c.lineWidth = width; c.setLineDash(dash || []);
    c.beginPath(); c.moveTo(m.X(px + b * L), m.Y(py - a * L)); c.lineTo(m.X(px - b * L), m.Y(py + a * L)); c.stroke();
    c.restore();
    return [px, py]; // the point of the line closest to the middle of the view
  }
  function arrow(c, x0, y0, x1, y1, color, width, head) {
    const a = Math.atan2(y1 - y0, x1 - x0);
    c.save();
    c.strokeStyle = color; c.fillStyle = color; c.lineWidth = width; c.lineCap = 'round';
    c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1 - Math.cos(a) * head * 0.6, y1 - Math.sin(a) * head * 0.6); c.stroke();
    c.beginPath(); c.moveTo(x1, y1);
    c.lineTo(x1 - head * Math.cos(a - 0.4), y1 - head * Math.sin(a - 0.4));
    c.lineTo(x1 - head * Math.cos(a + 0.4), y1 - head * Math.sin(a + 0.4));
    c.closePath(); c.fill();
    c.restore();
  }
  // class marker: a disc for the positive class, a square for the negative class
  function marker(c, x, y, r, positive, t) {
    c.beginPath();
    if (positive) c.arc(x, y, r, 0, 2 * Math.PI); else c.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8);
    c.fillStyle = positive ? t.a : t.b; c.fill();
    c.lineWidth = 1.5; c.strokeStyle = t.surface; c.stroke();
  }
  // text with a soft halo so it reads over shading
  function label(A, t, text, x, y, color, align, size, weight) {
    const c = A.c;
    c.save();
    c.font = `${weight || 600} ${Math.round(A.fs * (size || 0.72))}px ${t.font}`;
    c.textAlign = align || 'left'; c.textBaseline = 'middle';
    c.lineWidth = 3; c.lineJoin = 'round'; c.strokeStyle = rgba(t.surface, 0.85); c.strokeText(text, x, y);
    c.fillStyle = color; c.fillText(text, x, y);
    c.restore();
  }
  function axes(A, m, t, ticks) {
    const c = A.c;
    c.save();
    c.strokeStyle = rgba(t.ink2, 0.35); c.lineWidth = 1;
    c.beginPath();
    c.moveTo(0, Math.round(m.Y(0)) + 0.5); c.lineTo(A.w, Math.round(m.Y(0)) + 0.5);
    c.moveTo(Math.round(m.X(0)) + 0.5, 0); c.lineTo(Math.round(m.X(0)) + 0.5, A.h);
    c.stroke();
    c.restore();
    (ticks || []).forEach(v => {
      if (v) { label(A, t, String(v), m.X(v), m.Y(0) + A.fs * 0.6, t.ink2, 'center', 0.62, 500); label(A, t, String(v), m.X(0) - A.fs * 0.45, m.Y(v), t.ink2, 'right', 0.62, 500); }
    });
  }
  // Pointer dragging (mouse, pen, touch). o.hit(px, py, tol) -> index or -1; o.move(i, px, py); o.tap(i); o.at(px, py)
  function bindDrag(cv, o) {
    let st = null;
    const pos = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    cv.addEventListener('pointerdown', e => {
      if (e.button > 0 || (root.Ink && root.Ink.tool)) return;
      const p = pos(e);
      st = { p, moved: false, i: o.hit ? o.hit(p[0], p[1], e.pointerType === 'touch' ? 20 : 11) : 0 };
      try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      if (o.at) o.at(p[0], p[1]);
      e.preventDefault();
    });
    cv.addEventListener('pointermove', e => {
      const p = pos(e);
      if (!st) { if (o.hit) cv.style.cursor = o.hit(p[0], p[1], 11) >= 0 ? 'grab' : 'default'; return; }
      if (!st.moved && Math.hypot(p[0] - st.p[0], p[1] - st.p[1]) > 4) st.moved = true;
      if (o.at) o.at(p[0], p[1]);
      else if (st.i >= 0 && st.moved) { cv.style.cursor = 'grabbing'; o.move(st.i, p[0], p[1]); }
    });
    cv.addEventListener('pointerup', () => {
      if (!st) return;
      const s = st; st = null;
      if (s.i >= 0 && !s.moved && o.tap) o.tap(s.i);
    });
    cv.addEventListener('pointercancel', () => { st = null; });
  }
  function onWidth(el, fn) {
    if (!root.ResizeObserver) return { disconnect() {} };
    let last = -1;
    const ro = new ResizeObserver(() => { const w = el.clientWidth; if (w !== last) { last = w; fn(); } });
    ro.observe(el);
    return ro;
  }
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  /* =====================================================================
     1. Perceptron learning rule
     ===================================================================== */
  W.c6perceptron = function (el) {
    const ui = shell(el, 'perc', 'The perceptron learning rule',
      'Press Step for one update. Drag a point to move it; click a point to flip its label.');
    const cv = canvas('Labeled points in the plane with the current perceptron boundary and weight vector', true);
    ui.vis.append(cv);
    const BOX = [-1, 2, -1, 2], CAP = 200;
    let preset = C6.PRESETS[el.dataset.preset] ? el.dataset.preset : 'separable';
    let pts = C6.percPoints(preset), S = C6.percNew(), timer = 0, capped = false, touched = false, dead = false;
    let lastUpd = null; // { c, x, y } of the point used by the most recent update

    const sel = select(ui, 'data', 'Data', [['separable', 'Separable clusters'], ['and', 'AND'], ['or', 'OR'], ['xor', 'XOR']], preset,
      v => { stop(); preset = v; pts = C6.percPoints(v); touched = false; resetW(); });
    const [bStep, bPlay] = buttons(ui, [
      ['Step', true, () => { stop(); doStep(); draw(); }],
      ['Play', false, () => (timer ? stop() : play())],
      ['Reset weights', false, () => { stop(); resetW(); }],
      ['Restore points', false, () => { stop(); pts = C6.percPoints(preset); touched = false; resetW(); }]
    ]);
    const M = metrics(ui, ['Updates', 'Misclassified', 'Converged']);
    const eq = mk('div', 'liveeq'); eq.setAttribute('aria-live', 'polite'); ui.panel.append(eq);
    const note = mk('div', 'c6-note'); note.setAttribute('aria-live', 'polite'); ui.panel.append(note);

    function resetW() { S = C6.percNew(); capped = false; lastUpd = null; draw(); }
    function doStep() {
      if (capped) return false;
      const j = C6.percStep(S, pts);
      if (j < 0) return false;
      lastUpd = { c: pts[j].c, x: pts[j].x, y: pts[j].y };
      if (S.updates >= CAP && C6.percMistakes(S, pts) > 0) { capped = true; return false; }
      return C6.percMistakes(S, pts) > 0;
    }
    function stop() { clearTimeout(timer); timer = 0; bPlay.textContent = 'Play'; }
    function play() {
      if (capped || C6.percMistakes(S, pts) === 0) { resetW(); }
      if (reduced()) { while (doStep()) { /* run to the end */ } return draw(); }
      bPlay.textContent = 'Pause';
      const tick = () => {
        timer = 0;
        if (dead || !el.offsetParent) return stop();
        const more = doStep();
        draw();
        if (!more) return stop();
        timer = setTimeout(tick, S.updates < 12 ? 280 : 45);
      };
      timer = setTimeout(tick, 120);
    }
    function draw() {
      const mis = C6.percMistakes(S, pts), done = mis === 0;
      M[0].textContent = S.updates; M[1].textContent = mis + ' of ' + pts.length; M[2].textContent = done ? 'yes' : 'no';
      eq.innerHTML = `w = (<b>${num(S.w[0], 2)}</b>, <b>${num(S.w[1], 2)}</b>) &nbsp; b = <b>${num(S.b, 2)}</b><br>` +
        (lastUpd ? `last update: w ← w ${lastUpd.c > 0 ? '+' : '−'} (${num(lastUpd.x, 2)}, ${num(lastUpd.y, 2)}), b ← b ${lastUpd.c > 0 ? '+' : '−'} 1` : 'no update yet');
      note.innerHTML = capped
        ? (preset === 'xor' && !touched
          ? `<b>Stopped after ${CAP} updates.</b> XOR is not linearly separable: no line puts all four points on the correct side, so the rule cycles forever.`
          : `<b>Stopped after ${CAP} updates without converging.</b> Either no separating line exists or the margin is very small. Move a point or reset the weights.`)
        : done ? `<b>Converged after ${S.updates} update${S.updates === 1 ? '' : 's'}.</b> Every point is on the correct side, so the rule has nothing left to fix.`
          : S.updates === 0 ? '<b>Start: w = (0, 0), b = 0.</b> Every score is zero, and a point on the boundary counts as a mistake.'
            : `<b>${mis} point${mis === 1 ? '' : 's'} still misclassified</b> (ringed). The next update uses the next ringed point in order.`;
      bStep.disabled = capped || done;
      const A = fit(cv, 1.3);
      if (!A) return;
      const t = theme(), c = A.c, m = isoMap(A.w, A.h, BOX), R = rectOf(m);
      const hasW = S.w[0] !== 0 || S.w[1] !== 0;
      if (hasW) {
        fillPoly(c, m, clipHalf(R, S.w[0], S.w[1], S.b), rgba(t.a, 0.1));
        fillPoly(c, m, clipHalf(R, -S.w[0], -S.w[1], -S.b), rgba(t.b, 0.1));
      }
      axes(A, m, t, [1]);
      if (hasW) {
        const p0 = drawLine(c, m, S.w[0], S.w[1], S.b, t.ink, 2.2), n = Math.hypot(S.w[0], S.w[1]);
        const x0 = m.X(p0[0]), y0 = m.Y(p0[1]), len = A.fs * 2.6;
        if (x0 > 0 && x0 < A.w && y0 > 0 && y0 < A.h) {
          const x1 = x0 + S.w[0] / n * len, y1 = y0 - S.w[1] / n * len;
          arrow(c, x0, y0, x1, y1, t.ink, 2.2, A.fs * 0.55);
          label(A, t, 'w', x1 + S.w[0] / n * A.fs * 0.6, y1 - S.w[1] / n * A.fs * 0.6, t.ink, 'center', 0.8, 700);
        }
      } else {
        label(A, t, 'w = 0: no boundary', A.w / 2, A.fs * 0.9, t.ink2, 'center');
      }
      const r = Math.max(4, A.fs * 0.36);
      pts.forEach((p, i) => {
        const x = m.X(p.x), y = m.Y(p.y), bad = p.c * C6.percScore(S, p) <= 0;
        if (bad) { c.beginPath(); c.arc(x, y, r * 1.9, 0, 2 * Math.PI); c.strokeStyle = t.warn; c.lineWidth = 2; c.setLineDash([4, 3]); c.stroke(); c.setLineDash([]); }
        if (i === S.last) { c.beginPath(); c.arc(x, y, r * 1.9, 0, 2 * Math.PI); c.strokeStyle = t.ink; c.lineWidth = 2.4; c.stroke(); }
        marker(c, x, y, r, p.c > 0, t);
      });
      marker(c, A.fs * 0.8, A.h - A.fs * 0.8, r * 0.85, true, t); label(A, t, 'y = +1', A.fs * 1.5, A.h - A.fs * 0.8, t.ink2, 'left', 0.66);
      marker(c, A.fs * 5.2, A.h - A.fs * 0.8, r * 0.85, false, t); label(A, t, 'y = −1', A.fs * 5.9, A.h - A.fs * 0.8, t.ink2, 'left', 0.66);
    }
    const mapNow = () => { const r = cv.getBoundingClientRect(); return isoMap(r.width, r.height, BOX); };
    bindDrag(cv, {
      hit(px, py, tol) {
        const m = mapNow(); let best = -1, bd = tol;
        pts.forEach((p, i) => { const d = Math.hypot(m.X(p.x) - px, m.Y(p.y) - py); if (d < bd) { bd = d; best = i; } });
        return best;
      },
      move(i, px, py) {
        const m = mapNow(), q = m.inv(px, py);
        pts[i].x = Math.round(clamp(q[0], m.box[0] + 0.05, m.box[1] - 0.05) * 100) / 100;
        pts[i].y = Math.round(clamp(q[1], m.box[2] + 0.05, m.box[3] - 0.05) * 100) / 100;
        stop(); touched = true; capped = false; draw();
      },
      tap(i) { stop(); pts[i].c = -pts[i].c; touched = true; capped = false; draw(); }
    });
    const ro = onWidth(el, draw);
    sel.value = preset;
    draw();
    return { redraw: draw, onSlide: draw, play, destroy() { dead = true; stop(); ro.disconnect(); } };
  };

  /* =====================================================================
     2. A 2-2-1 network that solves XOR
     ===================================================================== */
  W.c6xor = function (el) {
    const ui = shell(el, 'xor', 'A 2-2-1 network that solves XOR',
      'Left: the two hidden units cut the input plane. Right: the same four points as the output neuron sees them.');
    const pair = mk('div', 'c6-pair'), colA = mk('div'), colB = mk('div');
    const cvA = canvas('Input plane with the four XOR points and the two hidden-unit boundaries');
    const cvB = canvas('Hidden space: the four points after the hidden layer, with the output boundary');
    colA.append(mk('div', 'mini', 'Input space (x₁, x₂)'), cvA);
    colB.append(mk('div', 'mini', 'Hidden space (h₁, h₂)'), cvB);
    pair.append(colA, colB); ui.vis.append(pair);
    const BOX = [-0.6, 1.6, -0.6, 1.6];
    let P = Object.assign({}, C6.XOR_DEFAULT);
    const f1 = v => num(v, 1);
    const sW = slider(ui, 'w', 'Weight x₂ → h₁', { min: -1, max: 2, step: 0.1, value: P.w, fmt: f1 }, v => { P.w = v; draw(); });
    const sB = slider(ui, 'b2', 'Bias of h₂', { min: -2.5, max: 0.5, step: 0.1, value: P.b2, fmt: f1 }, v => { P.b2 = v; draw(); });
    const sV = slider(ui, 'v2', 'Weight h₂ → output', { min: -2, max: 1, step: 0.1, value: P.v2, fmt: f1 }, v => { P.v2 = v; draw(); });
    const tt = mk('table', 'c6-tt'); ui.panel.append(tt);
    buttons(ui, [['Reset weights', false, () => { P = Object.assign({}, C6.XOR_DEFAULT); sW.set(P.w); sB.set(P.b2); sV.set(P.v2); draw(); }]]);
    const note = mk('div', 'c6-note'); note.setAttribute('aria-live', 'polite'); ui.panel.append(note);

    function draw() {
      const rows = C6.xorTable(P), good = rows.filter(r => r.ok).length;
      tt.innerHTML = '<tr><th>x₁ x₂</th><th>h₁ h₂</th><th>ŷ</th><th>target</th><th></th></tr>' + rows.map(r =>
        `<tr><td>${r.x[0]} ${r.x[1]}</td><td>${r.h[0]} ${r.h[1]}</td><td>${r.y}</td><td>${r.t}</td><td class="${r.ok ? 'c6-ok' : 'c6-no'}">${r.ok ? '✓' : '✗ wrong'}</td></tr>`).join('');
      note.innerHTML = good === 4
        ? '<b>4 of 4 correct.</b> No line separates the classes in input space, but in hidden space one line does.'
        : `<b>${good} of 4 correct.</b> With these weights at least one point lands on the wrong side of the output line. Compare the two pictures to see which neuron is responsible.`;
      const t = theme();
      const A = fit(cvA, 1, 17);
      if (A) {
        const c = A.c, m = isoMap(A.w, A.h, BOX), R = rectOf(m);
        // four cells of the plane, one per (h1, h2) pattern, shaded by the network output there
        [[0, 0], [0, 1], [1, 0], [1, 1]].forEach(h => {
          let poly = clipHalf(R, h[0] ? 1 : -1, h[0] ? P.w : -P.w, h[0] ? -0.5 : 0.5);
          poly = clipHalf(poly, h[1] ? 1 : -1, h[1] ? 1 : -1, h[1] ? P.b2 : -P.b2);
          fillPoly(c, m, poly, rgba(C6.xorOut(P, h) ? t.a : t.b, 0.13));
        });
        axes(A, m, t, [1]);
        const p1 = drawLine(c, m, 1, P.w, -0.5, t.ink, 2), p2 = drawLine(c, m, 1, 1, P.b2, t.ink, 2, [6, 4]);
        const tag = (p, a, b, text) => {
          if (!p) return;
          const n = Math.hypot(a, b), x = m.X(p[0]), y = m.Y(p[1]), L = A.fs * 1.5;
          if (x < 0 || x > A.w || y < 0 || y > A.h) return;
          arrow(c, x, y, x + a / n * L, y - b / n * L, t.ink, 1.6, A.fs * 0.45);
          label(A, t, text, x + a / n * (L + A.fs * 0.9), y - b / n * (L + A.fs * 0.9), t.ink, 'center', 0.68);
        };
        tag(p1, 1, P.w, 'h₁ = 1'); tag(p2, 1, 1, 'h₂ = 1');
        const r = Math.max(4, A.fs * 0.4);
        rows.forEach(q => {
          const x = m.X(q.x[0]), y = m.Y(q.x[1]);
          if (!q.ok) { c.beginPath(); c.arc(x, y, r * 1.9, 0, 2 * Math.PI); c.strokeStyle = t.warn; c.lineWidth = 2; c.setLineDash([4, 3]); c.stroke(); c.setLineDash([]); }
          marker(c, x, y, r, q.t === 1, t);
          label(A, t, `(${q.x[0]},${q.x[1]})`, x - r * 1.4, y + r * 2.1, t.ink2, 'right', 0.6, 500);
        });
      }
      const B = fit(cvB, 1, 17);
      if (B) {
        const c = B.c, m = isoMap(B.w, B.h, BOX), R = rectOf(m);
        fillPoly(c, m, clipHalf(R, 1, P.v2, -0.5), rgba(t.a, 0.13));
        fillPoly(c, m, clipHalf(R, -1, -P.v2, 0.5), rgba(t.b, 0.13));
        axes(B, m, t, [1]);
        drawLine(c, m, 1, P.v2, -0.5, t.ink, 2.2);
        // inputs that land on the same hidden point are drawn side by side and share one label
        const r = Math.max(4, B.fs * 0.4), spots = {};
        rows.forEach(q => { (spots[q.h.join()] = spots[q.h.join()] || []).push(q); });
        Object.keys(spots).forEach(key => {
          const list = spots[key], h = list[0].h, x0 = m.X(h[0]), y0 = m.Y(h[1]);
          list.forEach((q, k) => {
            const x = x0 + k * r * 1.5, y = y0 - k * r * 1.5;
            if (!q.ok) { c.beginPath(); c.arc(x, y, r * 1.9, 0, 2 * Math.PI); c.strokeStyle = t.warn; c.lineWidth = 2; c.setLineDash([4, 3]); c.stroke(); c.setLineDash([]); }
            marker(c, x, y, r, q.t === 1, t);
          });
          label(B, t, list.map(q => `(${q.x[0]},${q.x[1]})`).join(' '), h[0] ? x0 + r : x0 - r, y0 + r * 2.3, t.ink2, h[0] ? 'right' : 'left', 0.6, 500);
        });
        label(B, t, 'output line', B.w - B.fs * 0.4, B.fs * 0.8, t.ink, 'right', 0.66);
      }
    }
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { ro.disconnect(); } };
  };

  /* =====================================================================
     3. Activation explorer
     ===================================================================== */
  W.c6act = function (el) {
    const ui = shell(el, 'act', 'Activation explorer',
      'Solid: f(z). Dashed: its slope f′(z). Shaded: |f′(z)| below 0.05. Drag the marker.');
    const cv = canvas('Plot of the chosen activation function and its derivative against z', true);
    ui.vis.append(cv);
    const V = { z0: -5, z1: 5, y0: -1.25, y1: 3.25 };
    let key = C6.ACTS[el.dataset.act] ? el.dataset.act : 'sigmoid', z = 1;
    select(ui, 'fn', 'Activation', Object.keys(C6.ACTS).map(k => [k, C6.ACTS[k].name]), key, v => { key = v; draw(); });
    const sZ = slider(ui, 'z', 'Input z', { min: V.z0, max: V.z1, step: 0.1, value: z, fmt: v => num(v, 1) }, v => { z = v; draw(); });
    const M = metrics(ui, ['z', 'f(z)', 'f′(z)']);
    const note = mk('div', 'c6-note'); note.setAttribute('aria-live', 'polite'); ui.panel.append(note);
    const pads = fs => ({ l: fs * 2.1, r: fs * 0.6, t: fs * 0.6, b: fs * 1.5 });

    function draw() {
      const act = C6.ACTS[key], fz = act.f(z), dz = act.d(z);
      M[0].textContent = num(z, 1); M[1].textContent = num(fz, 3); M[2].textContent = num(dz, 3);
      const bands = C6.satBands(act, V.z0, V.z1);
      note.innerHTML = act.note + (bands.some(b => z >= b[0] && z <= b[1]) ? ' <b>At this z the unit is saturated.</b>' : '');
      const A = fit(cv, 1.45);
      if (!A) return;
      const t = theme(), c = A.c, p = pads(A.fs);
      const X = v => p.l + (v - V.z0) / (V.z1 - V.z0) * (A.w - p.l - p.r), Y = v => A.h - p.b - (v - V.y0) / (V.y1 - V.y0) * (A.h - p.t - p.b);
      // saturated bands
      c.fillStyle = rgba(t.warn, 0.14);
      bands.forEach(b => c.fillRect(X(b[0]), p.t, X(b[1]) - X(b[0]), A.h - p.t - p.b));
      // grid and axes
      c.lineWidth = 1;
      for (let v = -1; v <= 3; v++) {
        c.strokeStyle = v === 0 ? rgba(t.ink2, 0.7) : rgba(t.ink2, 0.18);
        c.beginPath(); c.moveTo(p.l, Math.round(Y(v)) + 0.5); c.lineTo(A.w - p.r, Math.round(Y(v)) + 0.5); c.stroke();
        label(A, t, String(v).replace('-', '−'), p.l - A.fs * 0.4, Y(v), t.ink2, 'right', 0.62, 500);
      }
      for (let v = -4; v <= 4; v += 2) {
        c.strokeStyle = v === 0 ? rgba(t.ink2, 0.7) : rgba(t.ink2, 0.18);
        c.beginPath(); c.moveTo(Math.round(X(v)) + 0.5, p.t); c.lineTo(Math.round(X(v)) + 0.5, A.h - p.b); c.stroke();
        label(A, t, String(v).replace('-', '−'), X(v), A.h - p.b + A.fs * 0.6, t.ink2, 'center', 0.62, 500);
      }
      label(A, t, 'z', A.w - p.r - A.fs * 0.3, A.h - p.b + A.fs * 0.6, t.ink2, 'right', 0.66);
      // curves (clipped to the plot area)
      c.save();
      c.beginPath(); c.rect(p.l, p.t, A.w - p.l - p.r, A.h - p.t - p.b); c.clip();
      const curve = (fn, color, width, dash, disc) => {
        const N = 400; let pen = false, prev = V.z0;
        c.strokeStyle = color; c.lineWidth = width; c.setLineDash(dash); c.lineJoin = 'round';
        c.beginPath();
        for (let i = 0; i <= N; i++) {
          const v = V.z0 + (V.z1 - V.z0) * i / N;
          if (disc && prev < 0 && v >= 0) pen = false; // break the line at the jump
          pen ? c.lineTo(X(v), Y(fn(v))) : c.moveTo(X(v), Y(fn(v)));
          pen = true; prev = v;
        }
        c.stroke(); c.setLineDash([]);
      };
      curve(act.d, t.b, 2, [6, 4], act.ddisc || act.fdisc);
      curve(act.f, t.a, 2.6, [], act.fdisc);
      // marker
      c.strokeStyle = t.ink2; c.lineWidth = 1.2; c.setLineDash([3, 3]);
      c.beginPath(); c.moveTo(X(z), p.t); c.lineTo(X(z), A.h - p.b); c.stroke(); c.setLineDash([]);
      [[fz, t.a], [dz, t.b]].forEach(q => { c.beginPath(); c.arc(X(z), Y(q[0]), A.fs * 0.3, 0, 2 * Math.PI); c.fillStyle = q[1]; c.fill(); c.strokeStyle = t.surface; c.lineWidth = 1.5; c.stroke(); });
      c.restore();
      // legend
      const lx = p.l + A.fs * 0.6, ly = p.t + A.fs * 0.8;
      c.strokeStyle = t.a; c.lineWidth = 2.6; c.beginPath(); c.moveTo(lx, ly); c.lineTo(lx + A.fs * 1.6, ly); c.stroke();
      label(A, t, 'f(z)', lx + A.fs * 1.9, ly, t.a, 'left', 0.7, 700);
      c.strokeStyle = t.b; c.lineWidth = 2; c.setLineDash([6, 4]); c.beginPath(); c.moveTo(lx, ly + A.fs * 1.1); c.lineTo(lx + A.fs * 1.6, ly + A.fs * 1.1); c.stroke(); c.setLineDash([]);
      label(A, t, 'f′(z)', lx + A.fs * 1.9, ly + A.fs * 1.1, t.b, 'left', 0.7, 700);
      if (bands.length) label(A, t, 'saturated', X((bands[0][0] + bands[0][1]) / 2), A.h - p.b - A.fs * 0.7, t.warn, 'center', 0.64, 700);
    }
    bindDrag(cv, {
      at(px) {
        const r = cv.getBoundingClientRect(), fs = parseFloat(getComputedStyle(cv).fontSize) || 16, p = pads(fs);
        z = Math.round(clamp(V.z0 + (px - p.l) / (r.width - p.l - p.r) * (V.z1 - V.z0), V.z0, V.z1) * 10) / 10;
        sZ.set(z); draw();
      }
    });
    cv.style.cursor = 'ew-resize';
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { ro.disconnect(); } };
  };

  /* =====================================================================
     4. Loss explorer: regression and classification
     ===================================================================== */
  W.c6loss = function (el) {
    const ui = shell(el, 'loss', 'Loss explorer', 'Move the prediction and watch how each loss scores it.');
    const cv = canvas('Loss curves as a function of the prediction, with the current prediction marked', true);
    ui.vis.append(cv);
    let mode = el.dataset.mode === 'class' ? 'class' : 'reg';
    let pred = 5, outlier = false, prob = 0.7, yTrue = 1;
    const RV = { x0: 0, x1: 10, y0: 0, y1: 8 }, CV = { x0: 0, x1: 1, y0: 0, y1: 5 };
    const [bReg, bCls] = buttons(ui, [
      ['Regression', false, () => setMode('reg')],
      ['Classification', false, () => setMode('class')]
    ], 'c6-seg');
    const boxR = mk('div', 'panel'), boxC = mk('div', 'panel');
    ui.panel.append(boxR, boxC);
    const sP = slider(ui, 'pred', 'Prediction ŷ (one number for every point)', { min: RV.x0, max: RV.x1, step: 0.05, value: pred, fmt: v => num(v, 2), into: boxR }, v => { pred = v; draw(); });
    checkbox(ui, 'out', 'Add an outlier at y = ' + C6.LOSS_OUT, outlier, v => { outlier = v; draw(); }, boxR);
    const sQ = slider(ui, 'prob', 'Predicted probability p of class 1', { min: 0.01, max: 0.99, step: 0.01, value: prob, fmt: v => num(v, 2), into: boxC }, v => { prob = v; draw(); });
    checkbox(ui, 'lab', 'True label is y = 1 (clear it for y = 0)', true, v => { yTrue = v ? 1 : 0; draw(); }, boxC);
    const mBox = mk('div'); ui.panel.append(mBox);
    let M = [];
    const note = mk('div', 'c6-note'); note.setAttribute('aria-live', 'polite'); ui.panel.append(note);
    function setMode(mo) {
      mode = mo;
      bReg.setAttribute('aria-pressed', String(mo === 'reg')); bCls.setAttribute('aria-pressed', String(mo === 'class'));
      boxR.hidden = mo !== 'reg'; boxC.hidden = mo !== 'class';
      mBox.textContent = '';
      M = metrics({ panel: mBox }, mo === 'reg' ? ['MSE', 'MAE', 'Huber (δ = 1)'] : ['p', 'Cross-entropy', 'Squared error']);
      draw();
    }
    const pads = fs => ({ l: fs * 2.2, r: fs * 0.7, t: fs * 0.6, b: fs * 1.6 });
    const ys = () => (outlier ? C6.LOSS_Y.concat([C6.LOSS_OUT]) : C6.LOSS_Y);

    function frame(A, t, V, xt, yt, xl, yl) {
      const c = A.c, p = pads(A.fs);
      const X = v => p.l + (v - V.x0) / (V.x1 - V.x0) * (A.w - p.l - p.r), Y = v => A.h - p.b - (v - V.y0) / (V.y1 - V.y0) * (A.h - p.t - p.b);
      c.lineWidth = 1;
      yt.forEach(v => {
        c.strokeStyle = v === 0 ? rgba(t.ink2, 0.7) : rgba(t.ink2, 0.18);
        c.beginPath(); c.moveTo(p.l, Math.round(Y(v)) + 0.5); c.lineTo(A.w - p.r, Math.round(Y(v)) + 0.5); c.stroke();
        label(A, t, String(v), p.l - A.fs * 0.4, Y(v), t.ink2, 'right', 0.62, 500);
      });
      xt.forEach(v => label(A, t, String(v), X(v), A.h - p.b + A.fs * 0.6, t.ink2, 'center', 0.62, 500));
      c.strokeStyle = rgba(t.ink2, 0.7); c.beginPath(); c.moveTo(p.l + 0.5, p.t); c.lineTo(p.l + 0.5, A.h - p.b); c.stroke();
      label(A, t, xl, A.w - p.r, A.h - A.fs * 0.35, t.ink2, 'right', 0.64);
      label(A, t, yl, p.l + A.fs * 0.4, p.t + A.fs * 0.5, t.ink2, 'left', 0.64);
      return { X, Y, p };
    }
    function plot(A, F, V, fn, color, width, dash) {
      const c = A.c, N = 300;
      c.save();
      c.beginPath(); c.rect(F.p.l, F.p.t, A.w - F.p.l - F.p.r, A.h - F.p.t - F.p.b); c.clip();
      c.strokeStyle = color; c.lineWidth = width; c.setLineDash(dash || []); c.lineJoin = 'round';
      c.beginPath();
      for (let i = 0; i <= N; i++) { const v = V.x0 + (V.x1 - V.x0) * i / N, y = fn(v); i ? c.lineTo(F.X(v), F.Y(y)) : c.moveTo(F.X(v), F.Y(y)); }
      c.stroke();
      c.restore();
    }
    function draw() {
      const t = theme();
      if (mode === 'reg') {
        const Y = ys(), d = C6.HUBER_D, lo = Math.min(...Y), hi = Math.max(...Y);
        const best = { mse: mean(Y), mae: C6.median(Y), hub: C6.argmin(v => C6.huber(Y, v, d), lo, hi) };
        M[0].textContent = num(C6.mse(Y, pred), 2); M[1].textContent = num(C6.mae(Y, pred), 2); M[2].textContent = num(C6.huber(Y, pred, d), 2);
        note.innerHTML = `<b>Best single prediction:</b> MSE ${num(best.mse, 2)} (the mean) · MAE ${num(best.mae, 2)} (the median) · Huber ${num(best.hub, 2)}.` +
          (outlier ? ' One outlier moved the mean a lot and the other two very little.' : '');
        const A = fit(cv, 1.45);
        if (!A) return;
        const c = A.c, F = frame(A, t, RV, [0, 2, 4, 6, 8, 10], [0, 2, 4, 6, 8], 'prediction ŷ', 'average loss');
        plot(A, F, RV, v => C6.mse(Y, v), t.a, 2.6);
        plot(A, F, RV, v => C6.mae(Y, v), t.b, 2.2, [7, 4]);
        plot(A, F, RV, v => C6.huber(Y, v, d), t.good, 2.2, [2, 3]);
        // the targets, on the horizontal axis
        const base = F.Y(0), r = Math.max(3, A.fs * 0.26);
        Y.forEach((y, i) => { c.beginPath(); c.arc(F.X(y), base, r, 0, 2 * Math.PI); c.fillStyle = i >= C6.LOSS_Y.length ? t.warn : t.ink; c.fill(); c.strokeStyle = t.surface; c.lineWidth = 1.2; c.stroke(); });
        if (outlier) label(A, t, 'outlier', F.X(C6.LOSS_OUT), base - A.fs * 0.8, t.warn, 'center', 0.62, 700);
        // minimizers
        [[best.mse, t.a], [best.mae, t.b], [best.hub, t.good]].forEach(q => {
          const x = F.X(q[0]), y = base + A.fs * 0.25;
          c.beginPath(); c.moveTo(x, y - A.fs * 0.1); c.lineTo(x - A.fs * 0.3, y + A.fs * 0.5); c.lineTo(x + A.fs * 0.3, y + A.fs * 0.5); c.closePath();
          c.fillStyle = rgba(q[1], 0.85); c.fill();
        });
        // current prediction
        c.strokeStyle = t.ink2; c.lineWidth = 1.2; c.setLineDash([3, 3]);
        c.beginPath(); c.moveTo(F.X(pred), F.p.t); c.lineTo(F.X(pred), base); c.stroke(); c.setLineDash([]);
        [[C6.mse(Y, pred), t.a], [C6.mae(Y, pred), t.b], [C6.huber(Y, pred, d), t.good]].forEach(q => {
          if (q[0] > RV.y1) return;
          c.beginPath(); c.arc(F.X(pred), F.Y(q[0]), A.fs * 0.28, 0, 2 * Math.PI); c.fillStyle = q[1]; c.fill(); c.strokeStyle = t.surface; c.lineWidth = 1.5; c.stroke();
        });
        // legend
        const lx = A.w - F.p.r - A.fs * 6.2, ly = F.p.t + A.fs * 0.7;
        [['MSE', t.a, [], 2.6], ['MAE', t.b, [7, 4], 2.2], ['Huber', t.good, [2, 3], 2.2]].forEach((q, k) => {
          const y = ly + k * A.fs * 1.05;
          c.strokeStyle = q[1]; c.lineWidth = q[3]; c.setLineDash(q[2]); c.beginPath(); c.moveTo(lx, y); c.lineTo(lx + A.fs * 1.8, y); c.stroke(); c.setLineDash([]);
          label(A, t, q[0], lx + A.fs * 2.1, y, q[1], 'left', 0.7, 700);
        });
      } else {
        const ce = C6.bce(prob, yTrue), se = (prob - yTrue) ** 2, pOK = yTrue ? prob : 1 - prob;
        M[0].textContent = num(prob, 2); M[1].textContent = num(ce, 3); M[2].textContent = num(se, 3);
        note.innerHTML = pOK < 0.1 ? '<b>Confident and wrong.</b> Cross-entropy grows without limit as the probability of the true class goes to 0. Squared error can never exceed 1.'
          : pOK > 0.9 ? '<b>Confident and right.</b> The loss is close to 0 and there is little left to gain.'
            : `<b>The model gives the true class probability ${num(pOK, 2)}.</b> Cross-entropy is −ln of that number.`;
        const A = fit(cv, 1.45);
        if (!A) return;
        const c = A.c, F = frame(A, t, CV, [0, 0.2, 0.4, 0.6, 0.8, 1], [0, 1, 2, 3, 4, 5], 'predicted probability p', 'loss');
        const eps = 1e-4;
        plot(A, F, CV, v => (v - yTrue) ** 2, t.b, 2.2, [7, 4]);
        plot(A, F, CV, v => C6.bce(clamp(v, eps, 1 - eps), yTrue), t.a, 2.6);
        c.strokeStyle = t.ink2; c.lineWidth = 1.2; c.setLineDash([3, 3]);
        c.beginPath(); c.moveTo(F.X(prob), F.p.t); c.lineTo(F.X(prob), F.Y(0)); c.stroke(); c.setLineDash([]);
        [[ce, t.a], [se, t.b]].forEach(q => {
          if (q[0] > CV.y1) return;
          c.beginPath(); c.arc(F.X(prob), F.Y(q[0]), A.fs * 0.3, 0, 2 * Math.PI); c.fillStyle = q[1]; c.fill(); c.strokeStyle = t.surface; c.lineWidth = 1.5; c.stroke();
        });
        const lx = F.p.l + (A.w - F.p.l - F.p.r) * 0.32, ly = F.p.t + A.fs * 0.7;
        [['cross-entropy, y = ' + yTrue, t.a, [], 2.6], ['squared error', t.b, [7, 4], 2.2]].forEach((q, k) => {
          const y = ly + k * A.fs * 1.05;
          c.strokeStyle = q[1]; c.lineWidth = q[3]; c.setLineDash(q[2]); c.beginPath(); c.moveTo(lx, y); c.lineTo(lx + A.fs * 1.8, y); c.stroke(); c.setLineDash([]);
          label(A, t, q[0], lx + A.fs * 2.1, y, q[1], 'left', 0.7, 700);
        });
      }
    }
    bindDrag(cv, {
      at(px) {
        const r = cv.getBoundingClientRect(), fs = parseFloat(getComputedStyle(cv).fontSize) || 16, p = pads(fs);
        const u = clamp((px - p.l) / (r.width - p.l - p.r), 0, 1);
        if (mode === 'reg') { pred = Math.round((RV.x0 + u * (RV.x1 - RV.x0)) * 20) / 20; sP.set(pred); }
        else { prob = clamp(Math.round(u * 100) / 100, 0.01, 0.99); sQ.set(prob); }
        draw();
      }
    });
    cv.style.cursor = 'ew-resize';
    const ro = onWidth(el, draw);
    setMode(mode);
    return { redraw: draw, onSlide: draw, destroy() { ro.disconnect(); } };
  };

  /* =====================================================================
     5. Step-through forward pass (2 inputs, 3 hidden units, 1 sigmoid output)
     ===================================================================== */
  W.c6forward = function (el) {
    const ui = shell(el, 'fwd', 'Forward pass, one computation at a time',
      'Each Step computes one number: first a weighted sum z, then its activation a.');
    const cv = canvas('Diagram of a network with two inputs, three hidden units and one output, showing the numbers computed so far');
    ui.vis.append(cv);
    const TOTAL = 8;
    let net = C6.FWD_DEFAULT, x = [2, 1], act = 'relu', k = 0, seed = 0, timer = 0, dead = false;
    const f1 = v => num(v, 1);
    slider(ui, 'x1', 'Input x₁', { min: -3, max: 3, step: 0.5, value: x[0], fmt: f1 }, v => { x[0] = v; draw(); });
    slider(ui, 'x2', 'Input x₂', { min: -3, max: 3, step: 0.5, value: x[1], fmt: f1 }, v => { x[1] = v; draw(); });
    select(ui, 'act', 'Hidden activation (the output is a sigmoid)', [['relu', 'ReLU'], ['tanh', 'tanh'], ['sigmoid', 'sigmoid']], act, v => { act = v; draw(); });
    const [bStep, bRun] = buttons(ui, [
      ['Step', true, () => { stop(); if (k < TOTAL) k++; draw(); }],
      ['Run all', false, () => (timer ? stop() : run())],
      ['Reset', false, () => { stop(); k = 0; draw(); }],
      ['Randomize weights', false, () => { stop(); seed++; net = C6.fwdRandom(seed); k = 0; draw(); }]
    ]);
    const M = metrics(ui, ['Step', 'Output z', 'Prediction ŷ']);
    const eq = mk('div', 'liveeq'); eq.setAttribute('aria-live', 'polite'); ui.panel.append(eq);

    function stop() { clearInterval(timer); timer = 0; bRun.textContent = 'Run all'; }
    function run() {
      if (k >= TOTAL) k = 0;
      if (reduced()) { k = TOTAL; return draw(); }
      bRun.textContent = 'Pause';
      draw();
      timer = setInterval(() => { if (dead || !el.offsetParent) return stop(); k++; draw(); if (k >= TOTAL) stop(); }, 650);
    }
    const sgn = (v, d) => (v < 0 ? '(' + num(v, d || 1) + ')' : num(v, d || 1)); // negative numbers in parentheses
    function explain(r) {
      if (k === 0) return 'Inputs are set. Press <b>Step</b> to compute the first weighted sum.';
      const s = k - 1, name = { relu: 'ReLU', tanh: 'tanh', sigmoid: 'σ' }[act];
      if (s < 6) {
        const j = s >> 1, w = net.W1[j], sub = '₁₂₃'[j];
        return s % 2 === 0
          ? `z${sub} = ${sgn(w[0])}·${sgn(x[0])} + ${sgn(w[1])}·${sgn(x[1])} + ${sgn(net.b1[j])} = <b>${num(r.z1[j], 3)}</b>`
          : `a${sub} = ${name}(${num(r.z1[j], 3)}) = <b>${num(r.a1[j], 3)}</b>`;
      }
      return s === 6
        ? `z = ${net.W2.map((w, j) => sgn(w) + '·' + sgn(r.a1[j], 3)).join(' + ')} + ${sgn(net.b2)} = <b>${num(r.z2, 3)}</b>`
        : `ŷ = σ(${num(r.z2, 3)}) = <b>${num(r.a2, 3)}</b>. As a classifier: class ${r.a2 >= 0.5 ? 1 : 0}.`;
    }
    function draw() {
      const r = C6.fwd(net, x, act);
      M[0].textContent = k + ' / ' + TOTAL; M[1].textContent = k >= 7 ? num(r.z2, 3) : '?'; M[2].textContent = k >= 8 ? num(r.a2, 3) : '?';
      eq.innerHTML = explain(r);
      bStep.disabled = k >= TOTAL;
      const A = fit(cv, 1.45);
      if (!A) return;
      const t = theme(), c = A.c, R = Math.min(A.fs * 1.55, A.h * 0.105);
      const IN = [[A.w * 0.12, A.h * 0.3], [A.w * 0.12, A.h * 0.7]];
      const HID = [[A.w * 0.52, A.h * 0.17], [A.w * 0.52, A.h * 0.5], [A.w * 0.52, A.h * 0.83]];
      const OUT = [A.w * 0.88, A.h * 0.5];
      const s = k - 1;                                   // index of the step just completed (-1: none)
      const hj = s >= 0 && s < 6 ? s >> 1 : -1;          // hidden unit in focus
      const edge = (p, q, w, on, tpos) => {
        c.save();
        c.strokeStyle = on ? t.a : rgba(t.ink2, 0.45); c.lineWidth = on ? 2.6 : 1.2;
        if (w < 0) c.setLineDash([5, 4]);
        c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); c.stroke();
        c.restore();
        label(A, t, num(w, 1), p[0] + (q[0] - p[0]) * tpos, p[1] + (q[1] - p[1]) * tpos, on ? t.a : t.ink2, 'center', on ? 0.72 : 0.62, on ? 700 : 500);
      };
      HID.forEach((h, j) => IN.forEach((p, i) => edge(p, h, net.W1[j][i], hj === j && s % 2 === 0, 0.3)));
      HID.forEach((h, j) => edge(h, OUT, net.W2[j], s === 6, 0.5));
      const node = (p, text, done, focus, top, bottom) => {
        c.beginPath(); c.arc(p[0], p[1], R, 0, 2 * Math.PI);
        c.fillStyle = done ? rgba(t.a, 0.14) : t.sunk; c.fill();
        c.lineWidth = focus ? 3 : 1.5; c.strokeStyle = focus ? t.a : (done ? t.ink : t.ink2); c.stroke();
        label(A, t, text, p[0], p[1], done ? t.ink : t.ink2, 'center', 0.74, 700);
        if (top) label(A, t, top, p[0], p[1] - R - A.fs * 0.55, t.ink2, 'center', 0.62, 600);
        if (bottom) label(A, t, bottom, p[0], p[1] + R + A.fs * 0.55, t.ink2, 'center', 0.6, 500);
      };
      IN.forEach((p, i) => node(p, num(x[i], 1), true, false, 'x' + '₁₂'[i]));
      HID.forEach((p, j) => {
        const zDone = k >= 2 * j + 1, aDone = k >= 2 * j + 2;
        node(p, aDone ? num(r.a1[j], 2) : '?', aDone, hj === j, zDone ? 'z' + '₁₂₃'[j] + ' = ' + num(r.z1[j], 2) : 'z' + '₁₂₃'[j] + ' = ?', 'bias ' + num(net.b1[j], 1));
      });
      node(OUT, k >= 8 ? num(r.a2, 2) : '?', k >= 8, s >= 6, k >= 7 ? 'z = ' + num(r.z2, 2) : 'z = ?', 'bias ' + num(net.b2, 1));
      label(A, t, 'inputs', IN[0][0], A.fs * 0.7, t.ink2, 'center', 0.62);
      label(A, t, 'output', OUT[0], A.fs * 0.7, t.ink2, 'center', 0.62);
      label(A, t, 'dashed line: negative weight', A.w - A.fs * 0.4, A.h - A.fs * 0.6, t.ink2, 'right', 0.58, 500);
    }
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, play: run, destroy() { dead = true; stop(); ro.disconnect(); } };
  };
})();
