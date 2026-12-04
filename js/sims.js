/* Interactive machine-learning simulations for the lecture notes.
   Each factory builds its own DOM inside an empty <div class="bench" data-widget="NAME">
   and returns { redraw(), destroy() }:
     Widgets.logreg   logistic regression trained by batch gradient descent
     Widgets.overfit  polynomial degree, ridge lambda, train vs. test error
     Widgets.kmeans   k-means (Lloyd's algorithm) step by step
     Widgets.nnplay   one-hidden-layer neural network on 2-D toy datasets
     Widgets.pca      principal component analysis of draggable 2-D points
   Plain JS, no dependencies. Colors come from the page's CSS custom properties at
   draw time, so both themes work; text sizes are in em so slide mode can scale them. */
(function () {
  'use strict';
  const Widgets = window.Widgets = window.Widgets || {};

  /* ======================= utilities ======================= */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  // standard normal samples from a uniform generator (Box-Muller)
  const gaussFrom = r => () => {
    const u = 1 - r(), v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  const reduced = () => document.documentElement.classList.contains('printing') || !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);   // nothing starts to animate while printing
  // compact number format: fixed decimals, or exponent when very large / very small
  function fmt(v, d) {
    if (!isFinite(v)) return '∞';
    const a = Math.abs(v);
    if (a >= 1e4 || (a > 0 && a < Math.pow(10, -d))) return v.toExponential(1);
    return v.toFixed(d);
  }

  /* ======================= theme ======================= */
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  let probe = null;
  // any CSS color string -> [r, g, b]
  function rgb(c) {
    c = (c || '').trim();
    if (c[0] === '#') {
      if (c.length === 4) c = '#' + c.slice(1).split('').map(ch => ch + ch).join('');
      const n = parseInt(c.slice(1, 7), 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    if (c && !/^rgba?\(/.test(c)) { // named or other color syntax: let canvas normalize it
      probe = probe || document.createElement('canvas').getContext('2d');
      probe.fillStyle = '#808080'; probe.fillStyle = c;
      if (probe.fillStyle[0] === '#') return rgb(probe.fillStyle);
      c = probe.fillStyle;
    }
    const m = c.match(/[\d.]+/g);
    return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }
  const rgba = (c, a) => {
    const v = Array.isArray(c) ? c : rgb(c);
    return `rgba(${v[0] | 0},${v[1] | 0},${v[2] | 0},${a})`;
  };
  const mix = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
  // current theme colors; re-read on every draw so theme switches just need redraw()
  function theme() {
    const t = {
      ink: css('--ink'), ink2: css('--ink-2'), line: css('--line'), sunk: css('--sunk'),
      surface: css('--surface'), a: css('--maroon-ink'), b: css('--ink-blue'),
      good: css('--good'), warn: css('--warn'), low: css('--c-low'), high: css('--c-high'),
      font: css('--ui') || 'sans-serif', mono: css('--mono') || 'monospace'
    };
    t.A = rgb(t.a); t.B = rgb(t.b); t.S = rgb(t.surface);
    // categorical palette: four tokens plus two mixes of them
    const G = rgb(t.good), W = rgb(t.warn);
    t.pal = [t.A, t.B, G, W, mix(t.B, G, 0.5), mix(mix(t.A, t.B, 0.5), t.S, 0.25)];
    return t;
  }

  /* ======================= DOM scaffolding ======================= */
  const CSS = `
.sim .bench-h b { flex: none; }
.sim-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.sim canvas { outline: 1px solid var(--line); outline-offset: -1px; background: var(--surface); }
.sim canvas.sim-drag { touch-action: none; }
.sim .metrics b { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sim-check { display: flex; gap: .5em; align-items: center; font: 600 .82em var(--ui); cursor: pointer; }
.sim-check input { accent-color: var(--maroon); width: 1.1em; height: 1.1em; margin: 0; }
.sim-select { font: 600 1em var(--ui); width: 100%; padding: .4em .5em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.sim-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 2.9em; }
.sim-note b { color: var(--ink); }
.sim-key { font: 700 .95em var(--ui); text-transform: none; letter-spacing: 0; color: var(--k); margin-left: .6em; }
.sim-key::before { content: ""; display: inline-block; width: 1em; height: .2em; margin-right: .3em; vertical-align: middle; background: var(--k); border-radius: 1px; }
.sim-key.sim-dash::before { background: repeating-linear-gradient(90deg, var(--k) 0 .3em, transparent .3em .5em); }
.sim-key.sim-dot::before { width: .55em; height: .55em; border-radius: 50%; }
.sim-key { white-space: nowrap; display: inline-block; }
`;
  function injectCSS() {
    if (document.getElementById('sims-css')) return;
    const s = document.createElement('style');
    s.id = 'sims-css'; s.textContent = CSS;
    document.head.appendChild(s);
  }
  const mk = (tag, cls, html) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  };
  let uid = 0, btnSeq = 0;
  // Header + two-column body; returns the panel, the main canvas and an id generator.
  function shell(el, name, title, hint) {
    injectCSS();
    el.textContent = '';
    el.classList.add('sim');
    const n = ++uid, id = s => `${name}${n}-${s}`;
    const head = mk('div', 'bench-h');
    head.append(mk('b', null, title), mk('span', 'sim-hint', hint));
    const body = mk('div', 'bench-b'), vis = mk('div', 'sim-vis'), panel = mk('div', 'panel');
    const cv = mk('canvas');
    cv.id = id('cv');
    vis.append(cv);
    body.append(vis, panel);
    el.append(head, body);
    return { id, vis, panel, cv };
  }
  // <div class="ctl"><div class="r"><label/><output/></div><input type=range/></div>
  function slider(ui, key, label, o, onInput) {
    const box = mk('div', 'ctl'), r = mk('div', 'r'), lab = mk('label', null, label), out = mk('output'), inp = mk('input');
    inp.type = 'range'; inp.id = ui.id(key);
    lab.htmlFor = inp.id; out.setAttribute('for', inp.id);
    inp.min = o.min; inp.max = o.max; inp.step = o.step; inp.value = o.value;
    const show = () => { out.textContent = o.fmt(+inp.value); };
    inp.addEventListener('input', () => { show(); onInput(+inp.value); });
    show();
    r.append(lab, out); box.append(r, inp); ui.panel.append(box);
    return inp;
  }
  function checkbox(ui, key, label, checked, onChange) {
    const lab = mk('label', 'sim-check'), inp = mk('input');
    inp.type = 'checkbox'; inp.id = ui.id(key); inp.checked = checked;
    inp.addEventListener('change', () => onChange(inp.checked));
    lab.append(inp, document.createTextNode(label));
    ui.panel.append(lab);
    return inp;
  }
  // list of [text, isPrimary, onClick] -> button elements in one .btns row
  function buttons(ui, list) {
    const row = mk('div', 'btns');
    const out = list.map(([text, primary, fn]) => {
      const b = mk('button', 'btn' + (primary ? ' primary' : ''), text);
      b.type = 'button'; b.id = ui.id('btn' + (++btnSeq));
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
      const d = mk('div'), b = mk('b', null, '–');
      d.append(mk('span', null, l), b);
      box.append(d);
      return b;
    });
    ui.panel.append(box);
    return out;
  }

  /* ======================= canvas helpers ======================= */
  // Size a canvas: CSS width 100%, height = width / ratio (capped at capEm em so it fits a slide).
  // Returns null when the canvas is not laid out (display:none), so callers skip drawing.
  function fit(cv, ratio, capEm) {
    const w = cv.clientWidth;
    if (!w) return null;
    const fs = parseFloat(getComputedStyle(cv).fontSize) || 16;
    const h = Math.max(40, Math.round(Math.min(w / ratio, fs * (capEm || 19))));
    cv.style.height = h + 'px';
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.round(w * dpr), H = Math.round(h * dpr);
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h, dpr, fs };
  }
  // Isotropic world->pixel map: the world box b = [x0, x1, y0, y1] is fitted inside the canvas
  // and the shorter direction is extended, so circles stay circles and right angles stay right.
  function isoMap(w, h, b) {
    const s = Math.min(w / (b[1] - b[0]), h / (b[3] - b[2]));
    const cx = (b[0] + b[1]) / 2, cy = (b[2] + b[3]) / 2;
    return {
      s,
      X: x => w / 2 + (x - cx) * s,
      Y: y => h / 2 - (y - cy) * s,
      inv: (px, py) => [cx + (px - w / 2) / s, cy - (py - h / 2) / s],
      box: [cx - w / 2 / s, cx + w / 2 / s, cy - h / 2 / s, cy + h / 2 / s]
    };
  }
  // Paint fn(x, y) -> [r, g, b] on a coarse nx-column grid, then scale it up to the canvas.
  function heat(A, m, nx, fn, cache) {
    const ny = Math.max(2, Math.round(nx * A.h / A.w));
    const off = cache.off || (cache.off = document.createElement('canvas'));
    if (off.width !== nx || off.height !== ny) { off.width = nx; off.height = ny; }
    const o = off.getContext('2d'), img = o.createImageData(nx, ny), d = img.data;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const p = m.inv((i + 0.5) * A.w / nx, (j + 0.5) * A.h / ny), c = fn(p[0], p[1]), k = (j * nx + i) * 4;
        d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2]; d[k + 3] = 255;
      }
    }
    o.putImageData(img, 0, 0);
    A.ctx.save();
    A.ctx.imageSmoothingEnabled = true;
    A.ctx.drawImage(off, 0, 0, A.w, A.h);
    A.ctx.restore();
  }
  // thin axes through the world origin
  function axes(A, m, t) {
    const c = A.ctx;
    c.strokeStyle = rgba(t.ink2, 0.35); c.lineWidth = 1;
    c.beginPath();
    c.moveTo(0, Math.round(m.Y(0)) + 0.5); c.lineTo(A.w, Math.round(m.Y(0)) + 0.5);
    c.moveTo(Math.round(m.X(0)) + 0.5, 0); c.lineTo(Math.round(m.X(0)) + 0.5, A.h);
    c.stroke();
  }
  function dot(c, x, y, r, fill, stroke) {
    c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI);
    c.fillStyle = fill; c.fill();
    if (stroke) { c.lineWidth = 1.5; c.strokeStyle = stroke; c.stroke(); }
  }
  function arrow(c, x0, y0, x1, y1, color, width, head) {
    const a = Math.atan2(y1 - y0, x1 - x0);
    c.strokeStyle = color; c.fillStyle = color; c.lineWidth = width; c.lineCap = 'round';
    c.beginPath(); c.moveTo(x0, y0);
    c.lineTo(x1 - Math.cos(a) * head * 0.6, y1 - Math.sin(a) * head * 0.6); c.stroke();
    c.beginPath(); c.moveTo(x1, y1);
    c.lineTo(x1 - head * Math.cos(a - 0.4), y1 - head * Math.sin(a - 0.4));
    c.lineTo(x1 - head * Math.cos(a + 0.4), y1 - head * Math.sin(a + 0.4));
    c.closePath(); c.fill();
  }
  // Text label with a soft background so it reads over any shading.
  function label(A, t, text, x, y, color, align) {
    const c = A.ctx;
    c.font = `600 ${Math.round(A.fs * 0.72)}px ${t.font}`;
    c.textAlign = align || 'left'; c.textBaseline = 'middle';
    c.lineWidth = 3; c.strokeStyle = rgba(t.S, 0.85); c.strokeText(text, x, y);
    c.fillStyle = color; c.fillText(text, x, y);
    c.textAlign = 'left';
  }

  /* ======================= behavior helpers ======================= */
  // requestAnimationFrame loop that stops itself when the widget is hidden
  // (offsetParent === null) or when tick() returns false.
  function makeLoop(el, tick, onStop) {
    let raf = 0;
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; if (onStop) onStop(); };
    const frame = now => {
      raf = 0;
      if (el.offsetParent === null || tick(now) === false) return stop();
      raf = requestAnimationFrame(frame);
    };
    return {
      start() { if (!raf) raf = requestAnimationFrame(frame); },
      stop,
      get running() { return raf !== 0; }
    };
  }
  // Pointer dragging of points (mouse, pen and touch).
  //   o.hit(px, py, tolerance) -> index or -1;  o.move(i, px, py);  o.click(px, py) for taps on empty space
  function bindDrag(cv, o) {
    let st = null;
    const pos = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    cv.addEventListener('pointerdown', e => {
      if (e.button > 0 || (window.Ink && window.Ink.tool)) return;
      const p = pos(e);
      st = { p, moved: false, i: o.hit(p[0], p[1], e.pointerType === 'touch' ? 18 : 10) };
      try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      e.preventDefault();
    });
    cv.addEventListener('pointermove', e => {
      const p = pos(e);
      if (!st) { cv.style.cursor = o.hit(p[0], p[1], 10) >= 0 ? 'grab' : (o.click ? 'crosshair' : 'default'); return; }
      if (!st.moved && Math.hypot(p[0] - st.p[0], p[1] - st.p[1]) > 4) st.moved = true;
      if (st.i >= 0 && st.moved) { cv.style.cursor = 'grabbing'; o.move(st.i, p[0], p[1]); }
    });
    cv.addEventListener('pointerup', e => {
      if (!st) return;
      const s = st; st = null;
      if (s.i < 0 && !s.moved && o.click) { const p = pos(e); o.click(p[0], p[1]); }
    });
    cv.addEventListener('pointercancel', () => { st = null; });
  }
  // Redraw when the container width changes (the host also calls redraw on resize).
  function onWidth(el, fn) {
    if (!window.ResizeObserver) return { disconnect() {} };
    let last = -1;
    const ro = new ResizeObserver(() => { const w = el.clientWidth; if (w !== last) { last = w; fn(); } });
    ro.observe(el);
    return ro;
  }
  // nearest point (in pixels) within tol, or -1
  function hitPoint(pts, m, px, py, tol) {
    let best = -1, bd = tol * tol;
    pts.forEach((p, i) => {
      const dx = m.X(p.x) - px, dy = m.Y(p.y) - py, d = dx * dx + dy * dy;
      if (d <= bd) { bd = d; best = i; }
    });
    return best;
  }

  /* ======================= 1. logistic regression ======================= */
  Widgets.logreg = function (el) {
    const ui = shell(el, 'logreg', 'Logistic regression',
      'Drag points across the boundary or click empty space to add one, then press Play and watch gradient descent re-fit the line.');
    const cv = ui.cv, BOUNDS = [-3.2, 3.2, -2.4, 2.4], W0 = [0.6, -0.9, 0.4];
    cv.classList.add('sim-drag');
    cv.setAttribute('aria-label', 'Two classes of points with the logistic regression decision boundary; drag points or click to add');
    const g = gaussFrom(mulberry32(11)), pts = [];
    for (let i = 0; i < 40; i++) { // class 1 = "A" (maroon), class 0 = "B" (blue)
      const c = i % 2;
      pts.push({ x: (c ? 0.9 : -0.9) + 0.85 * g(), y: (c ? 0.6 : -0.5) + 0.75 * g(), c });
    }
    let w = W0.slice(), it = 0, eta = 0.5, adding = 1, m = null, dead = false;
    const cache = {}, prob = (x, y) => sigmoid(w[0] * x + w[1] * y + w[2]);

    // one batch gradient-descent step on the mean cross-entropy, n times
    function train(n) {
      const N = pts.length || 1;
      for (let k = 0; k < n; k++) {
        let g0 = 0, g1 = 0, g2 = 0;
        for (const p of pts) { const e = prob(p.x, p.y) - p.c; g0 += e * p.x; g1 += e * p.y; g2 += e; }
        w[0] -= eta * g0 / N; w[1] -= eta * g1 / N; w[2] -= eta * g2 / N;
        it++;
      }
    }
    function stats() {
      let L = 0, ok = 0;
      for (const p of pts) {
        const q = prob(p.x, p.y);
        L -= p.c ? Math.log(Math.max(q, 1e-12)) : Math.log(Math.max(1 - q, 1e-12));
        if ((q >= 0.5) === (p.c === 1)) ok++;
      }
      return { L: L / pts.length, acc: ok / pts.length };
    }
    // the line w0 x + w1 y + w2 = z, drawn across the visible box
    function zLine(c, z, box) {
      const [a, b] = w, cc = w[2] - z;
      if (Math.abs(a) < 1e-9 && Math.abs(b) < 1e-9) return false;
      c.beginPath();
      if (Math.abs(b) > Math.abs(a)) {
        c.moveTo(m.X(box[0]), m.Y(-(cc + a * box[0]) / b)); c.lineTo(m.X(box[1]), m.Y(-(cc + a * box[1]) / b));
      } else {
        c.moveTo(m.X(-(cc + b * box[2]) / a), m.Y(box[2])); c.lineTo(m.X(-(cc + b * box[3]) / a), m.Y(box[3]));
      }
      c.stroke();
      return true;
    }
    function draw() {
      if (dead) return;
      const A = fit(cv, 1.32);
      if (!A) return;
      const t = theme(), c = A.ctx;
      m = isoMap(A.w, A.h, BOUNDS);
      // background: predicted P(class A), blended blue -> maroon at low alpha
      heat(A, m, 90, (x, y) => {
        const q = prob(x, y);
        return mix(t.S, mix(t.B, t.A, q), 0.1 + 0.2 * Math.abs(2 * q - 1));
      }, cache);
      axes(A, m, t);
      c.save();
      c.strokeStyle = rgba(t.ink2, 0.7); c.lineWidth = 1; c.setLineDash([5, 5]);
      zLine(c, Math.log(3), m.box); zLine(c, -Math.log(3), m.box); // p = 0.75 and p = 0.25
      c.setLineDash([]); c.strokeStyle = t.ink; c.lineWidth = 2.4;
      zLine(c, 0, m.box);                                          // decision boundary p = 0.5
      c.restore();
      const r = Math.max(4, A.fs * 0.33);
      for (const p of pts) dot(c, m.X(p.x), m.Y(p.y), r, p.c ? t.a : t.b, t.surface);
      label(A, t, 'dashed: p = 0.25 / 0.75', 8, A.h - A.fs * 0.6, t.ink2);
      const s = stats();
      M[0].textContent = it; M[1].textContent = fmt(s.L, 3); M[2].textContent = Math.round(100 * s.acc) + '%';
    }

    slider(ui, 'eta', 'Learning rate η', { min: 0.05, max: 3, step: 0.05, value: eta, fmt: v => v.toFixed(2) }, v => { eta = v; });
    const loop = makeLoop(el, () => { train(3); draw(); return it < 50000; }, () => { bPlay.textContent = 'Play'; });
    const [bPlay] = buttons(ui, [
      ['Play', true, () => {
        if (loop.running) return loop.stop();
        if (reduced()) { train(500); return draw(); } // no animation: jump ahead in one chunk
        bPlay.textContent = 'Pause'; loop.start();
      }],
      ['Step', false, () => { loop.stop(); train(1); draw(); }],
      ['Reset weights', false, () => { loop.stop(); w = W0.slice(); it = 0; draw(); }]
    ]);
    const [bAdd] = buttons(ui, [['Adding: class A', false, () => {
      adding = 1 - adding; bAdd.textContent = 'Adding: class ' + (adding ? 'A' : 'B');
    }]]);
    bAdd.setAttribute('aria-live', 'polite');
    const M = metrics(ui, ['Iteration', 'Loss (CE)', 'Accuracy']);
    ui.panel.append(mk('div', 'sim-note', 'Class <b>A</b> = maroon, <b>B</b> = blue. Shading is the predicted probability of A; the solid line is p = 0.5.'));

    bindDrag(cv, {
      hit: (px, py, tol) => m ? hitPoint(pts, m, px, py, tol) : -1,
      move(i, px, py) {
        const q = m.inv(px, py), b = m.box;
        pts[i].x = clamp(q[0], b[0], b[1]); pts[i].y = clamp(q[1], b[2], b[3]);
        if (!loop.running) draw();
      },
      click(px, py) {
        if (!m) return;
        const q = m.inv(px, py);
        pts.push({ x: q[0], y: q[1], c: adding });
        if (!loop.running) draw();
      }
    });
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, destroy() { dead = true; loop.stop(); ro.disconnect(); } };
  };

  /* ======================= 2. overfitting ======================= */
  Widgets.overfit = function (el) {
    const ui = shell(el, 'overfit', 'Overfitting and polynomial degree',
      'Raise the degree until the curve chases the noise and test error shoots up, then add ridge λ to tame it.');
    const cv = ui.cv, f = x => Math.sin(2 * Math.PI * x), SD = 0.25, YR = 1.8;
    ui.vis.prepend(mk('div', 'mini', 'Fit<span class="sim-key" style="--k:var(--ink-blue)">polynomial</span>' +
      '<span class="sim-key sim-dash" style="--k:var(--ink-2)">true sin(2πx)</span><span class="sim-key sim-dot" style="--k:var(--p-teal)">training samples</span>'));
    cv.setAttribute('aria-label', 'Training samples, the true sine curve and the fitted polynomial');
    const rnd = mulberry32(5), g = gaussFrom(rnd);
    const tr = mulberry32(99), tg = gaussFrom(tr);
    const test = Array.from({ length: 100 }, () => { const x = tr(); return [x, f(x) + SD * tg()]; });
    let train = [], deg = 3, lamI = 0, coef = [], curves = { tr: [], te: [] }, dead = false;
    const LAMS = [0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10];
    // 15 samples, stratified in x so the whole interval is covered
    function sample() {
      train = Array.from({ length: 15 }, (_, i) => { const x = (i + 0.1 + 0.8 * rnd()) / 15; return [x, f(x) + SD * g()]; });
    }
    // Solve M a = v by Gaussian elimination with partial pivoting (M is small and dense).
    function solve(M, v) {
      const n = v.length, A = M.map((r, i) => r.concat([v[i]]));
      for (let col = 0; col < n; col++) {
        let p = col;
        for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[p][col])) p = r;
        [A[col], A[p]] = [A[p], A[col]];
        const piv = A[col][col];
        if (Math.abs(piv) < 1e-300) continue;
        for (let r = col + 1; r < n; r++) {
          const fct = A[r][col] / piv;
          if (fct) for (let k = col; k <= n; k++) A[r][k] -= fct * A[col][k];
        }
      }
      const x = new Array(n).fill(0);
      for (let i = n - 1; i >= 0; i--) {
        let s = A[i][n];
        for (let k = i + 1; k < n; k++) s -= A[i][k] * x[k];
        x[i] = Math.abs(A[i][i]) < 1e-300 ? 0 : s / A[i][i];
      }
      return x;
    }
    // Least squares (ridge when lam > 0) on powers of t = 2x - 1, via the normal equations.
    function fitPoly(d, lam) {
      const n = d + 1, M = Array.from({ length: n }, () => new Array(n).fill(0)), v = new Array(n).fill(0);
      for (const [x, y] of train) {
        const t = 2 * x - 1, p = [1];
        for (let i = 1; i < n; i++) p.push(p[i - 1] * t);
        for (let i = 0; i < n; i++) { v[i] += p[i] * y; for (let j = 0; j < n; j++) M[i][j] += p[i] * p[j]; }
      }
      for (let i = 0; i < n; i++) M[i][i] += 1e-10 + (i > 0 ? lam : 0); // jitter; intercept not penalized
      return solve(M, v);
    }
    const evalP = (c, x) => { const t = 2 * x - 1; let s = 0; for (let i = c.length - 1; i >= 0; i--) s = s * t + c[i]; return s; };
    const mse = (c, set) => set.reduce((s, [x, y]) => s + (evalP(c, x) - y) ** 2, 0) / set.length;
    function refit() {
      const lam = LAMS[lamI];
      curves = { tr: [], te: [] };
      for (let d = 0; d <= 15; d++) {
        const c = fitPoly(d, lam);
        curves.tr.push(mse(c, train)); curves.te.push(mse(c, test));
        if (d === deg) coef = c;
      }
    }

    function drawMain(t) {
      const A = fit(cv, 1.32);
      if (!A) return;
      const c = A.ctx, pad = A.fs * 0.6;
      const X = x => pad + x * (A.w - 2 * pad), Y = y => A.h / 2 - y * (A.h / 2 - pad) / YR;
      c.strokeStyle = rgba(t.ink2, 0.3); c.lineWidth = 1;
      c.beginPath();
      [-1, 0, 1].forEach(y => { c.moveTo(0, Math.round(Y(y)) + 0.5); c.lineTo(A.w, Math.round(Y(y)) + 0.5); });
      c.stroke();
      const curve = (fn, color, wd, dash) => {
        c.strokeStyle = color; c.lineWidth = wd; c.setLineDash(dash || []);
        c.beginPath();
        for (let i = 0; i <= 300; i++) {
          const x = i / 300, y = clamp(fn(x), -50, 50);
          i ? c.lineTo(X(x), Y(y)) : c.moveTo(X(x), Y(y));
        }
        c.stroke(); c.setLineDash([]);
      };
      curve(f, t.ink2, 1.6, [6, 5]);
      c.save(); c.beginPath(); c.rect(0, 0, A.w, A.h); c.clip();
      curve(x => evalP(coef, x), t.b, 2.6);
      c.restore();
      const r = Math.max(4, A.fs * 0.33);
      for (const [x, y] of train) dot(c, X(x), Y(y), r, css('--p-teal'), t.surface);
    }
    // train / test MSE vs degree on a log axis
    function drawCurves(t) {
      const A = fit(cv2, 2.1, 8);
      if (!A) return;
      const c = A.ctx, padL = A.fs * 2.3, padR = A.fs * 0.6, padT = A.fs * 0.5, padB = A.fs * 1.3;
      const all = curves.tr.concat(curves.te).filter(v => isFinite(v) && v > 0);
      const lo = Math.max(-4, Math.floor(Math.log10(Math.min.apply(null, all)))), hi = Math.min(3, Math.max(lo + 1, Math.ceil(Math.log10(Math.max.apply(null, all)))));
      const X = d => padL + d / 15 * (A.w - padL - padR);
      const Y = v => { const l = clamp(Math.log10(Math.max(v, 1e-12)), lo, hi); return padT + (hi - l) / (hi - lo) * (A.h - padT - padB); };
      c.font = `600 ${Math.round(A.fs * 0.62)}px ${t.font}`; c.fillStyle = t.ink2; c.lineWidth = 1;
      c.textAlign = 'right'; c.textBaseline = 'middle';
      const stepE = hi - lo > 4 ? 2 : 1;
      for (let e = lo; e <= hi; e += stepE) {
        const y = Math.round(Y(Math.pow(10, e))) + 0.5;
        c.strokeStyle = rgba(t.ink2, 0.22); c.beginPath(); c.moveTo(padL, y); c.lineTo(A.w - padR, y); c.stroke();
        c.fillText('1e' + e, padL - 4, y);
      }
      c.textAlign = 'center'; c.textBaseline = 'top';
      [0, 5, 10, 15].forEach(d => { c.textAlign = d ? 'center' : 'left'; c.fillText(String(d), X(d), A.h - padB + 3); });
      c.strokeStyle = t.ink; c.setLineDash([3, 3]);
      c.beginPath(); c.moveTo(X(deg), padT); c.lineTo(X(deg), A.h - padB); c.stroke(); c.setLineDash([]);
      [[curves.tr, css('--p-teal')], [curves.te, css('--p-rose')]].forEach(([arr, col]) => {
        c.strokeStyle = col; c.lineWidth = 2; c.beginPath();
        arr.forEach((v, d) => d ? c.lineTo(X(d), Y(v)) : c.moveTo(X(d), Y(v)));
        c.stroke();
        arr.forEach((v, d) => dot(c, X(d), Y(v), d === deg ? 4 : 2.2, col));
      });
      c.textAlign = 'left'; c.textBaseline = 'alphabetic';
    }
    function draw() {
      if (dead) return;
      const t = theme();
      drawMain(t); drawCurves(t);
      M[0].textContent = fmt(curves.tr[deg], 3); M[1].textContent = fmt(curves.te[deg], 3); M[2].textContent = deg + 1;
    }

    slider(ui, 'deg', 'Polynomial degree', { min: 0, max: 15, step: 1, value: deg, fmt: v => String(v) }, v => { deg = v; refit(); draw(); });
    slider(ui, 'lam', 'Ridge λ', { min: 0, max: LAMS.length - 1, step: 1, value: 0, fmt: i => i ? '1e' + Math.round(Math.log10(LAMS[i])) : 'off' },
      i => { lamI = i; refit(); draw(); });
    buttons(ui, [['New sample', false, () => { sample(); refit(); draw(); }]]);
    const M = metrics(ui, ['Train MSE', 'Test MSE', '# Params']);
    const cap = mk('div', 'mini', 'MSE vs. degree (log)<span class="sim-key" style="--k:var(--p-teal)">train</span><span class="sim-key" style="--k:var(--p-rose)">test</span>');
    const cv2 = mk('canvas');
    cv2.id = ui.id('mse'); cv2.setAttribute('aria-label', 'Training and test mean squared error versus polynomial degree');
    const box = mk('div'); box.append(cap, cv2); ui.panel.append(box);

    sample(); refit();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, destroy() { dead = true; ro.disconnect(); } };
  };

  /* ======================= 3. k-means ======================= */
  Widgets.kmeans = function (el) {
    const ui = shell(el, 'kmeans', 'k-means clustering',
      'Press Step to alternate assigning points and moving centroids; re-initialize a few times (with and without k-means++) to see different local optima.');
    const cv = ui.cv, BOUNDS = [-4.2, 4.2, -3.2, 3.2];
    cv.setAttribute('aria-label', 'Points, k-means centroids and their regions');
    const g = gaussFrom(mulberry32(21)), pts = [];
    [[-2.2, 1.4, 0.75], [1.9, 1.7, 0.6], [-1.4, -1.7, 0.7], [2.3, -1.3, 0.65]].forEach(([cx, cy, s], b) => {
      const n = b % 2 ? 37 : 38;
      for (let i = 0; i < n; i++) pts.push({ x: cx + s * g(), y: cy + s * g() });
    });
    const initR = mulberry32(3), cache = {};
    let k = 4, pp = false, cents = [], trails = [], asg = null, iter = 0, phase = 'init', next = 'assign', done = false, lastT = 0, dead = false;
    const d2 = (p, c) => (p.x - c[0]) ** 2 + (p.y - c[1]) ** 2;
    function nearest(p) {
      let b = 0, bd = Infinity;
      cents.forEach((c, j) => { const d = d2(p, c); if (d < bd) { bd = d; b = j; } });
      return b;
    }
    // random init (k distinct data points) or k-means++ (next center drawn with prob. ∝ D²)
    function init() {
      cents = [];
      if (pp) {
        const p0 = pts[Math.floor(initR() * pts.length)];
        cents.push([p0.x, p0.y]);
        while (cents.length < k) {
          const D = pts.map(p => Math.min.apply(null, cents.map(c => d2(p, c))));
          let r = initR() * D.reduce((s, v) => s + v, 0), i = 0;
          while (i < pts.length - 1 && (r -= D[i]) > 0) i++;
          cents.push([pts[i].x, pts[i].y]);
        }
      } else {
        const used = new Set();
        while (cents.length < k) {
          const i = Math.floor(initR() * pts.length);
          if (!used.has(i)) { used.add(i); cents.push([pts[i].x, pts[i].y]); }
        }
      }
      trails = cents.map(c => [c.slice()]);
      asg = null; iter = 0; phase = 'init'; next = 'assign'; done = false;
    }
    function step() {
      if (done) return;
      if (next === 'assign') {
        const a = pts.map(nearest);
        const changed = asg ? a.filter((v, i) => v !== asg[i]).length : a.length;
        asg = a; iter++; next = 'update';
        if (changed === 0) { done = true; phase = 'converged'; } else phase = 'assign';
      } else {
        const sx = new Array(k).fill(0), sy = new Array(k).fill(0), n = new Array(k).fill(0);
        pts.forEach((p, i) => { sx[asg[i]] += p.x; sy[asg[i]] += p.y; n[asg[i]]++; });
        cents = cents.map((c, j) => n[j] ? [sx[j] / n[j], sy[j] / n[j]] : c); // empty cluster keeps its centroid
        cents.forEach((c, j) => trails[j].push(c.slice()));
        phase = 'update'; next = 'assign';
      }
    }
    const inertia = () => pts.reduce((s, p, i) => s + d2(p, cents[asg ? asg[i] : nearest(p)]), 0);
    const NOTES = {
      init: 'Centroids placed. <b>Next:</b> assign every point to its nearest centroid.',
      assign: 'Points were assigned to the nearest centroid. <b>Next:</b> move each centroid to the mean of its points.',
      update: 'Centroids moved to their cluster means (trails show the path). <b>Next:</b> re-assign points.',
      converged: 'No point changed cluster: <b>converged</b> to a local optimum. Re-initialize to try another start.'
    };
    function draw() {
      if (dead) return;
      const A = fit(cv, 1.32);
      if (!A) return;
      const t = theme(), c = A.ctx, m = isoMap(A.w, A.h, BOUNDS), P = t.pal;
      heat(A, m, Math.min(240, Math.round(A.w / 3)), (x, y) => mix(t.S, P[nearest({ x, y })], 0.17), cache);
      const r = Math.max(3.5, A.fs * 0.27);
      pts.forEach((p, i) => dot(c, m.X(p.x), m.Y(p.y), r, asg ? rgba(P[asg[i]], 1) : t.ink2, t.surface));
      const s = A.fs * 0.55;
      cents.forEach((cc, j) => {
        const col = rgba(P[j], 1), tr = trails[j];
        c.strokeStyle = col; c.lineWidth = 1.6; c.setLineDash([4, 3]);
        c.beginPath(); tr.forEach((q, i) => i ? c.lineTo(m.X(q[0]), m.Y(q[1])) : c.moveTo(m.X(q[0]), m.Y(q[1]))); c.stroke();
        c.setLineDash([]);
        tr.slice(0, -1).forEach(q => dot(c, m.X(q[0]), m.Y(q[1]), 2.5, col));
        const x = m.X(cc[0]), y = m.Y(cc[1]);
        c.lineCap = 'round';
        [[6, t.surface], [3, col]].forEach(([lw, sc]) => {
          c.lineWidth = lw; c.strokeStyle = sc;
          c.beginPath(); c.moveTo(x - s, y - s); c.lineTo(x + s, y + s); c.moveTo(x + s, y - s); c.lineTo(x - s, y + s); c.stroke();
        });
      });
      M[0].textContent = iter; M[1].textContent = fmt(inertia(), 1); M[2].textContent = phase;
      note.innerHTML = NOTES[phase];
    }

    slider(ui, 'k', 'Number of clusters k', { min: 2, max: 6, step: 1, value: k, fmt: v => String(v) }, v => { k = v; loop.stop(); init(); draw(); });
    checkbox(ui, 'pp', 'k-means++ initialization', pp, v => { pp = v; loop.stop(); init(); draw(); });
    const loop = makeLoop(el, now => {
      if (now - lastT > 260) { lastT = now; step(); draw(); }
      return !done;
    }, () => { bRun.textContent = 'Run to convergence'; });
    const [, bRun] = buttons(ui, [
      ['Step', false, () => { loop.stop(); step(); draw(); }],
      ['Run to convergence', true, () => {
        if (loop.running) return loop.stop();
        if (done) return;
        if (reduced()) { for (let i = 0; i < 500 && !done; i++) step(); return draw(); }
        bRun.textContent = 'Pause'; lastT = 0; loop.start();
      }],
      ['Re-initialize', false, () => { loop.stop(); init(); draw(); }]
    ]);
    const M = metrics(ui, ['Iteration', 'Inertia', 'Phase']);
    const note = mk('div', 'sim-note');
    note.setAttribute('aria-live', 'polite');
    ui.panel.append(note);

    init();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, destroy() { dead = true; loop.stop(); ro.disconnect(); } };
  };

  /* ======================= 4. neural network playground ======================= */
  Widgets.nnplay = function (el) {
    const ui = shell(el, 'nnplay', 'Neural network playground',
      'Pick a dataset and press Play; then try the spiral with only 2 hidden units, and again with 12.');
    const cv = ui.cv, BOUNDS = [-1.25, 1.25, -1.25, 1.25], N = 200, MAXH = 16, EPF = 8; // EPF = epochs per animation frame
    cv.setAttribute('aria-label', 'Two-class dataset with the network decision heat map');
    const LRS = [0.01, 0.03, 0.1, 0.3, 1, 3];
    let data = 'circles', pts = [], H = 8, eta = 1, epoch = 0, last = { L: NaN, acc: NaN }, dead = false;
    const W1 = new Float64Array(2 * MAXH), b1 = new Float64Array(MAXH), W2 = new Float64Array(MAXH);
    const gW1 = new Float64Array(2 * MAXH), gb1 = new Float64Array(MAXH), gW2 = new Float64Array(MAXH), hid = new Float64Array(MAXH);
    let b2 = 0;
    const cache = {};

    // datasets: 200 points in roughly [-1.1, 1.1]², class 1 / 0
    function gen(name) {
      const r = mulberry32({ circles: 1, xor: 2, moons: 3, spiral: 4 }[name] * 7919), g = gaussFrom(r), out = [];
      for (let i = 0; i < N; i++) {
        const c = i % 2;
        let x, y;
        if (name === 'circles') {
          const a = 2 * Math.PI * r(), rad = c ? 0.45 * Math.sqrt(r()) : 0.75 + 0.3 * r();
          x = rad * Math.cos(a) + 0.04 * g(); y = rad * Math.sin(a) + 0.04 * g();
        } else if (name === 'xor') {
          x = (0.08 + 0.92 * r()) * (r() < 0.5 ? -1 : 1); y = (0.08 + 0.92 * r()) * (r() < 0.5 ? -1 : 1);
          if ((x * y > 0) !== (c === 1)) x = -x; // class 1 in quadrants I and III
        } else if (name === 'moons') {
          const a = Math.PI * r();
          x = c ? Math.cos(a) : 1 - Math.cos(a); y = c ? Math.sin(a) : 0.5 - Math.sin(a);
          x = (x - 0.5) * 0.72 + 0.07 * g(); y = (y - 0.25) * 0.72 + 0.07 * g();
        } else { // spiral: two interleaved arms, about 1.25 turns
          const s = r(), rad = 0.12 + 0.9 * s, a = 2.5 * Math.PI * s + c * Math.PI;
          x = rad * Math.cos(a) + 0.035 * g(); y = rad * Math.sin(a) + 0.035 * g();
        }
        out.push({ x, y, c });
      }
      return out;
    }
    // seeded weight init (the same configuration always starts from the same weights)
    function initNet() {
      const g = gaussFrom(mulberry32(1234 + 17 * H));
      for (let h = 0; h < H; h++) { W1[2 * h] = 1.5 * g(); W1[2 * h + 1] = 1.5 * g(); b1[h] = 0.3 * g(); W2[h] = g(); }
      b2 = 0; epoch = 0; last = evalAll();
    }
    function forward(x, y) {
      let z = b2;
      for (let h = 0; h < H; h++) { const a = Math.tanh(W1[2 * h] * x + W1[2 * h + 1] * y + b1[h]); hid[h] = a; z += W2[h] * a; }
      return sigmoid(z);
    }
    function evalAll() {
      let L = 0, ok = 0;
      for (const p of pts) {
        const q = forward(p.x, p.y);
        L -= p.c ? Math.log(Math.max(q, 1e-12)) : Math.log(Math.max(1 - q, 1e-12));
        if ((q >= 0.5) === (p.c === 1)) ok++;
      }
      return { L: L / pts.length, acc: ok / pts.length };
    }
    // one epoch of full-batch gradient descent; backprop written out by hand
    function epochGD() {
      gW1.fill(0); gb1.fill(0); gW2.fill(0);
      let gb2 = 0;
      for (const p of pts) {
        const q = forward(p.x, p.y), dz = q - p.c;    // d(cross-entropy)/dz for a sigmoid output
        gb2 += dz;
        for (let h = 0; h < H; h++) {
          const a = hid[h], dh = dz * W2[h] * (1 - a * a); // back through tanh
          gW2[h] += dz * a;
          gW1[2 * h] += dh * p.x; gW1[2 * h + 1] += dh * p.y; gb1[h] += dh;
        }
      }
      const s = eta / pts.length;
      for (let h = 0; h < H; h++) {
        W1[2 * h] -= s * gW1[2 * h]; W1[2 * h + 1] -= s * gW1[2 * h + 1]; b1[h] -= s * gb1[h]; W2[h] -= s * gW2[h];
      }
      b2 -= s * gb2;
      epoch++;
    }
    function train(n) { for (let i = 0; i < n; i++) epochGD(); last = evalAll(); }
    function draw() {
      if (dead) return;
      const A = fit(cv, 1.32);
      if (!A) return;
      const t = theme(), c = A.ctx, m = isoMap(A.w, A.h, BOUNDS);
      heat(A, m, 60, (x, y) => {
        const q = forward(x, y);
        return mix(t.S, mix(t.B, t.A, q), 0.12 + 0.33 * Math.abs(2 * q - 1));
      }, cache);
      axes(A, m, t);
      const r = Math.max(3, A.fs * 0.26);
      for (const p of pts) dot(c, m.X(p.x), m.Y(p.y), r, p.c ? t.a : t.b, t.surface);
      M[0].textContent = epoch; M[1].textContent = fmt(last.L, 3); M[2].textContent = Math.round(100 * last.acc) + '%';
    }

    // dataset picker
    const box = mk('div', 'ctl'), lab = mk('label', null, 'Dataset'), sel = mk('select', 'sim-select');
    sel.id = ui.id('data'); lab.htmlFor = sel.id;
    [['circles', 'Circles'], ['xor', 'XOR'], ['moons', 'Two moons'], ['spiral', 'Spiral']].forEach(([v, txt]) => {
      const o = mk('option', null, txt); o.value = v; sel.append(o);
    });
    sel.addEventListener('change', () => { loop.stop(); data = sel.value; pts = gen(data); initNet(); draw(); });
    box.append(lab, sel); ui.panel.append(box);
    slider(ui, 'h', 'Hidden units (tanh)', { min: 1, max: MAXH, step: 1, value: H, fmt: v => String(v) }, v => { H = v; initNet(); draw(); });
    slider(ui, 'eta', 'Learning rate η', { min: 0, max: LRS.length - 1, step: 1, value: LRS.indexOf(eta), fmt: i => String(LRS[i]) }, i => { eta = LRS[i]; });
    const loop = makeLoop(el, () => { train(EPF); draw(); return epoch < 30000 && isFinite(last.L); }, () => { bPlay.textContent = 'Play'; });
    const [bPlay] = buttons(ui, [
      ['Play', true, () => {
        if (loop.running) return loop.stop();
        if (reduced()) { train(1000); return draw(); } // no animation: train a chunk instantly
        bPlay.textContent = 'Pause'; loop.start();
      }],
      ['Reset', false, () => { loop.stop(); initNet(); draw(); }]
    ]);
    const M = metrics(ui, ['Epoch', 'Loss (CE)', 'Accuracy']);
    ui.panel.append(mk('div', 'sim-note', '2 inputs → <b>tanh</b> hidden layer → <b>sigmoid</b> output, full-batch gradient descent on cross-entropy.'));

    pts = gen(data); initNet();
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, destroy() { dead = true; loop.stop(); ro.disconnect(); } };
  };

  /* ======================= 5. PCA ======================= */
  Widgets.pca = function (el) {
    const ui = shell(el, 'pca', 'Principal component analysis',
      'Drag points to stretch or rotate the cloud and watch the principal axes and the variance explained follow.');
    const cv = ui.cv, BOUNDS = [-4, 4, -3, 3];
    cv.classList.add('sim-drag');
    cv.setAttribute('aria-label', 'Draggable points with their mean and principal component axes');
    const g = gaussFrom(mulberry32(8)), ang = 0.5, start = [];
    for (let i = 0; i < 40; i++) {
      const u = 1.5 * g(), v = 0.45 * g();
      start.push({ x: 0.2 + u * Math.cos(ang) - v * Math.sin(ang), y: 0.1 + u * Math.sin(ang) + v * Math.cos(ang) });
    }
    let pts = start.map(p => ({ x: p.x, y: p.y })), proj = false, m = null, dead = false;

    // mean, 2×2 sample covariance and its closed-form eigen decomposition
    function pca() {
      const n = pts.length, mx = pts.reduce((s, p) => s + p.x, 0) / n, my = pts.reduce((s, p) => s + p.y, 0) / n;
      let a = 0, b = 0, c = 0;
      for (const p of pts) { const dx = p.x - mx, dy = p.y - my; a += dx * dx; b += dx * dy; c += dy * dy; }
      a /= n - 1; b /= n - 1; c /= n - 1;
      const h = (a + c) / 2, r = Math.sqrt(((a - c) / 2) ** 2 + b * b), l1 = h + r, l2 = Math.max(0, h - r);
      let v = Math.abs(b) > 1e-12 ? [l1 - c, b] : (a >= c ? [1, 0] : [0, 1]);
      const len = Math.hypot(v[0], v[1]) || 1;
      v = [v[0] / len, v[1] / len];
      if (v[0] < 0 || (Math.abs(v[0]) < 1e-12 && v[1] < 0)) v = [-v[0], -v[1]]; // stable sign while dragging
      return { mx, my, l1, l2, v, u: [-v[1], v[0]] };
    }
    function draw() {
      if (dead) return;
      const A = fit(cv, 1.32);
      if (!A) return;
      const t = theme(), c = A.ctx, P = pca();
      m = isoMap(A.w, A.h, BOUNDS);
      axes(A, m, t);
      const ox = m.X(P.mx), oy = m.Y(P.my);
      // 2σ covariance ellipse
      c.save();
      c.strokeStyle = rgba(t.ink2, 0.5); c.lineWidth = 1; c.setLineDash([4, 4]);
      c.beginPath();
      c.ellipse(ox, oy, 2 * Math.sqrt(P.l1) * m.s, Math.max(0.5, 2 * Math.sqrt(P.l2) * m.s), -Math.atan2(P.v[1], P.v[0]), 0, 2 * Math.PI);
      c.stroke(); c.restore();
      const r = Math.max(4, A.fs * 0.3);
      if (proj) {
        const L = 20; // PC1 line across the view
        c.strokeStyle = rgba(t.A, 0.45); c.lineWidth = 1.2;
        c.beginPath(); c.moveTo(m.X(P.mx - L * P.v[0]), m.Y(P.my - L * P.v[1])); c.lineTo(m.X(P.mx + L * P.v[0]), m.Y(P.my + L * P.v[1])); c.stroke();
        c.strokeStyle = rgba(t.ink2, 0.75); c.lineWidth = 1;
        const feet = pts.map(p => {
          const s = (p.x - P.mx) * P.v[0] + (p.y - P.my) * P.v[1], fx = P.mx + s * P.v[0], fy = P.my + s * P.v[1];
          c.beginPath(); c.moveTo(m.X(p.x), m.Y(p.y)); c.lineTo(m.X(fx), m.Y(fy)); c.stroke();
          return [fx, fy];
        });
        feet.forEach(([fx, fy]) => dot(c, m.X(fx), m.Y(fy), r * 0.6, t.surface, t.a));
      }
      for (const p of pts) dot(c, m.X(p.x), m.Y(p.y), r, t.ink2, t.surface);
      // principal axes: arrows from the mean, length 2·sqrt(λ)
      const head = A.fs * 0.7;
      [[P.v, P.l1, t.a, 'PC1'], [P.u, P.l2, t.b, 'PC2']].forEach(([d, l, col, name]) => {
        const len = 2 * Math.sqrt(l), x1 = m.X(P.mx + len * d[0]), y1 = m.Y(P.my + len * d[1]);
        if (len * m.s > head) arrow(c, ox, oy, x1, y1, col, 3, head);
        label(A, t, name, x1 + d[0] * A.fs * 1.2, y1 - d[1] * A.fs * 1.2, col, 'center');
      });
      dot(c, ox, oy, r * 1.1, t.ink, t.surface);
      label(A, t, 'mean', ox + A.fs * 0.6, oy + A.fs * 0.8, t.ink);
      label(A, t, 'arrow length = 2√λ', 8, A.h - A.fs * 0.6, t.ink2);
      const tot = P.l1 + P.l2;
      M[0].textContent = tot > 0 ? (100 * P.l1 / tot).toFixed(1) + '%' : '–';
      M[1].textContent = fmt(P.l1, 3); M[2].textContent = fmt(P.l2, 3);
    }

    checkbox(ui, 'proj', 'Show projections onto PC1', proj, v => { proj = v; draw(); });
    buttons(ui, [['Reset points', false, () => { pts = start.map(p => ({ x: p.x, y: p.y })); draw(); }]]);
    const M = metrics(ui, ['PC1 var.', 'λ1', 'λ2']);
    ui.panel.append(mk('div', 'sim-note', 'PC1 is the direction of greatest variance; PC2 is perpendicular to it. λ1 and λ2 are the variances along each axis.'));

    bindDrag(cv, {
      hit: (px, py, tol) => m ? hitPoint(pts, m, px, py, tol) : -1,
      move(i, px, py) {
        const q = m.inv(px, py), b = m.box;
        pts[i].x = clamp(q[0], b[0], b[1]); pts[i].y = clamp(q[1], b[2], b[3]);
        draw();
      }
    });
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, destroy() { dead = true; ro.disconnect(); } };
  };
})();
